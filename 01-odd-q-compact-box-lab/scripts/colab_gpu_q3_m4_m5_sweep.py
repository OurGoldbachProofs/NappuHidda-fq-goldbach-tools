#!/usr/bin/env python3
"""
colab_gpu_q3_m4_m5_sweep.py
Author: nap

Odd-q Compact-Box Lab -- Colab GPU (A100 / L4 / T4) & CPU Fallback Accelerator:
Exact Fixed q = 3 Global M_glob((A_1, A_2), y) & W_avg / T_avg Sweep for m = 1..5 (n = 5..17).

Features:
  - Auto-detects compute backend in priority order:
      1) PyTorch + CUDA C++ extension (JIT compiled via nvcc on Google Colab)
      2) Local C + OpenMP shared library via gcc (CPU multi-core fallback)
      3) Pure NumPy / PyTorch vectorized fallback (for m = 1..3 self-tests)
  - Built-in m = 1, 2, 3 exact checkpoints matching exp19 / exp21 / exp23 (0 mismatches),
    plus m = 4 checkpoints matching exp28.
  - Computes for m = 1..4 (and m = 5 on GPU with >= 18 GB VRAM; plus T_avg/W_avg on any GPU):
      * ||M_glob||_op, top eigenvalue gap12, Cauchy-Schwarz CS / 3^{3m}, slopes vs MP 2.5000
      * Tr(G^2), Tr2 / MP_Tr2
      * Tr(G^3) (`ALL`, `PieceA`, `PieceB`, `R=1`, `Strip`), Tr3 / MP_Tr3, (Tr3)^{1/6},
        slopes vs 17/6 = 2.8333, and exact O(N_y^2) 4-way decomposition (Diag/2-Eq/Conj/PureTriple)
      * W_avg(y_0, A_1) & T_avg(S', A_1) (`ALL`, `PieceA`, `PieceB_ALL`, `PieceB_P1P2R`)

Usage in Google Colab:
  !python colab_gpu_q3_m4_m5_sweep.py --max-m 5
  !python colab_gpu_q3_m4_m5_sweep.py --max-m 4 --selftest-only
"""

from __future__ import annotations

import argparse
import cmath
import ctypes
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore

try:
    import torch
except ImportError:
    torch = None  # type: ignore

try:
    import cupy as cp  # type: ignore
except ImportError:
    cp = None  # type: ignore


# ---------------------------------------------------------------------------
# Section 0: Pure-Python F_3[T] Reference Arithmetic & Exact Self-Tests
# ---------------------------------------------------------------------------

Poly = tuple[int, ...]
W3 = cmath.exp(2j * math.pi / 3.0)


def poly_trim(coeffs: list[int] | tuple[int, ...]) -> Poly:
    i = len(coeffs) - 1
    while i >= 0 and coeffs[i] % 3 == 0:
        i -= 1
    return () if i < 0 else tuple(c % 3 for c in coeffs[: i + 1])


def poly_add(a: Poly, b: Poly) -> Poly:
    la, lb = len(a), len(b)
    n = la if la >= lb else lb
    return poly_trim([((a[i] if i < la else 0) + (b[i] if i < lb else 0)) % 3 for i in range(n)])


def poly_sub(a: Poly, b: Poly) -> Poly:
    la, lb = len(a), len(b)
    n = la if la >= lb else lb
    return poly_trim([((a[i] if i < la else 0) - (b[i] if i < lb else 0)) % 3 for i in range(n)])


def poly_mul(a: Poly, b: Poly) -> Poly:
    if not a or not b:
        return ()
    res = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                if bj:
                    res[i + j] += ai * bj
    return poly_trim([c % 3 for c in res])


def poly_divmod(a: Poly, b: Poly) -> tuple[Poly, Poly]:
    da, db = len(a) - 1, len(b) - 1
    if da < db:
        return (), a
    rem = list(a)
    q = [0] * (da - db + 1)
    inv_lc = b[db]
    for k in range(da - db, -1, -1):
        rc = rem[k + db] % 3
        if rc:
            c = (rc * inv_lc) % 3
            q[k] = c
            for j, bj in enumerate(b):
                if bj:
                    rem[k + j] = (rem[k + j] - c * bj) % 3
    return poly_trim(q), poly_trim(rem)


def poly_mod(a: Poly, b: Poly) -> Poly:
    return poly_divmod(a, b)[1]


def poly_monic(a: Poly) -> Poly:
    if not a:
        return ()
    lc = a[-1]
    return a if lc == 1 else tuple((c * lc) % 3 for c in a)


def poly_gcd(a: Poly, b: Poly) -> Poly:
    while b:
        a, b = b, poly_mod(a, b)
    return poly_monic(a)


def poly_inv_mod(a: Poly, m: Poly) -> Poly | None:
    or_, r = poly_mod(a, m), m
    os_, s = (1,), ()
    while r:
        q, rem = poly_divmod(or_, r)
        or_, r = r, rem
        os_, s = s, poly_sub(os_, poly_mul(q, s))
    if len(or_) != 1:
        return None
    inv_c = or_[0]
    return poly_mod(tuple((c * inv_c) % 3 for c in os_), m)


def poly_cube(a: Poly) -> Poly:
    if not a:
        return ()
    res = [0] * (3 * (len(a) - 1) + 1)
    for i, c in enumerate(a):
        res[3 * i] = c
    return tuple(res)


def itop(idx: int) -> Poly:
    if idx == 0:
        return ()
    c: list[int] = []
    while idx > 0:
        c.append(idx % 3)
        idx //= 3
    return tuple(c)


def ptoi(p: Poly) -> int:
    v = 0
    for c in reversed(p):
        v = v * 3 + c
    return v


def res_inf_coeff(r: Poly, G: Poly) -> int:
    dG = len(G) - 1
    if dG <= 0:
        return 0
    rm = poly_mod(r, G)
    return rm[dG - 1] if len(rm) == dG else 0


def chi3_poly(u: Poly, p: Poly) -> int:
    u = poly_mod(u, p)
    v = 1
    while len(p) > 1:
        if not u:
            return 0
        if (len(p) - 1) & 1:
            uc = 1 if (u[-1] % 3) == 1 else -1
            v *= uc * ((-1) ** (len(u) - 1))
        u_mon = poly_monic(u)
        u, p = poly_mod(p, u_mon), u_mon
    return v


def kl_res_direct(a: Poly, M: Poly) -> int:
    dM = len(M) - 1
    if dM == 0:
        return 1
    s = 0j
    for idx in range(1, 3 ** dM):
        u = itop(idx)
        iu = poly_inv_mod(u, M)
        if iu is None:
            continue
        num = poly_mod(poly_add(poly_mul(a, u), iu), M)
        c = num[dM - 1] if len(num) == dM else 0
        s += W3 ** c
    assert abs(s.imag) < 1e-7
    return round(s.real)


def mp_tr2(sig2: float, m4: float, nr: int, nc: int) -> float:
    return (sig2 * sig2) * nr * nc * max(0, nr + nc - 2) + m4 * nr * nc


def mp_tr3(sig2: float, m4: float, m6: float, nr: int, nc: int) -> float:
    rc = nr * nc
    return (
        rc * m6
        + 3.0 * rc * max(0, nr + nc - 2) * m4 * sig2
        + rc * (nr * nr + 3 * nr * nc + nc * nc - 6 * (nr + nc) + 7) * (sig2 ** 3)
    )


def poly_to_swar(p: Poly) -> int:
    v = 0
    for i, c in enumerate(p):
        v |= c << (3 * i)
    return v


def swar_to_poly(v: int) -> Poly:
    c: list[int] = []
    while v > 0:
        c.append(v & 7)
        v >>= 3
    return tuple(c)


# ---------------------------------------------------------------------------
# Section 1: Exact CUDA C++ Extension (For Google Colab PyTorch CUDA GPUs)
# ---------------------------------------------------------------------------

CUDA_CPP_SOURCE = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>

__constant__ uint8_t d_ADD4[81 * 81];
__constant__ uint8_t d_SUB4[81 * 81];
__constant__ uint8_t d_NEG4[81];
__constant__ int32_t d_POW3[18];

__device__ __forceinline__ int d_add16(int a, int b) {
    int a0 = a % 81, t = a / 81;
    int a1 = t % 81; t /= 81;
    int a2 = t % 81, a3 = t / 81;
    int b0 = b % 81; t = b / 81;
    int b1 = t % 81; t /= 81;
    int b2 = t % 81, b3 = t / 81;
    return (int)d_ADD4[a0 * 81 + b0]
         + 81 * (int)d_ADD4[a1 * 81 + b1]
         + 6561 * (int)d_ADD4[a2 * 81 + b2]
         + 531441 * (int)d_ADD4[a3 * 81 + b3];
}

__device__ __forceinline__ int d_sub16(int a, int b) {
    int a0 = a % 81, t = a / 81;
    int a1 = t % 81; t /= 81;
    int a2 = t % 81, a3 = t / 81;
    int b0 = b % 81; t = b / 81;
    int b1 = t % 81; t /= 81;
    int b2 = t % 81, b3 = t / 81;
    return (int)d_SUB4[a0 * 81 + b0]
         + 81 * (int)d_SUB4[a1 * 81 + b1]
         + 6561 * (int)d_SUB4[a2 * 81 + b2]
         + 531441 * (int)d_SUB4[a3 * 81 + b3];
}

__device__ __forceinline__ int d_neg16(int a) {
    int a0 = a % 81, t = a / 81;
    int a1 = t % 81; t /= 81;
    int a2 = t % 81, a3 = t / 81;
    return (int)d_NEG4[a0]
         + 81 * (int)d_NEG4[a1]
         + 6561 * (int)d_NEG4[a2]
         + 531441 * (int)d_NEG4[a3];
}

__device__ __forceinline__ uint16_t d_add_ny10(uint16_t a, uint16_t b) {
    int a0 = a % 81, t = a / 81;
    int a1 = t % 81, a2 = t / 81;
    int b0 = b % 81; t = b / 81;
    int b1 = t % 81, b2 = t / 81;
    return (uint16_t)((int)d_ADD4[a0 * 81 + b0] + 81 * (int)d_ADD4[a1 * 81 + b1] + 6561 * (int)d_ADD4[a2 * 81 + b2]);
}

__global__ void k_build_mulT(int N3, int p_neg, int p_pos, int32_t * __restrict__ mulT) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < N3) {
        int v = 3 * r;
        mulT[r] = v;
        mulT[N3 + r] = d_add16(v, p_neg);
        mulT[2 * N3 + r] = d_add16(v, p_pos);
    }
}

__global__ void k_get_t2k(int k, const int32_t * __restrict__ mulT, int32_t * __restrict__ out_vals) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int Tk = 1;
        for (int j = 0; j < k; j++) Tk = mulT[Tk];
        int T2k = Tk;
        for (int j = 0; j < k; j++) T2k = mulT[T2k];
        int T2kp1 = mulT[T2k];
        out_vals[0] = T2k;
        out_vals[1] = T2kp1;
        out_vals[2] = d_neg16(T2kp1);
    }
}

__global__ void k_sq_step(int pk, const int32_t * __restrict__ t_vals, int32_t * __restrict__ sq, const int32_t * __restrict__ cur) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < pk) {
        int T2k = t_vals[0];
        int sr = sq[r], tr = cur[r];
        sq[r + pk] = d_add16(d_sub16(sr, tr), T2k);
        sq[r + 2 * pk] = d_add16(d_add16(sr, tr), T2k);
    }
}

__global__ void k_cur_step(int pk, const int32_t * __restrict__ t_vals, const int32_t * __restrict__ mulT, const int32_t * __restrict__ cur, int32_t * __restrict__ nxt) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < pk) {
        int t1 = t_vals[1], t2 = t_vals[2];
        int bv = mulT[cur[r]];
        nxt[r] = bv;
        nxt[r + pk] = d_add16(bv, t1);
        nxt[r + 2 * pk] = d_add16(bv, t2);
    }
}

__global__ void k_mark_sq(int N, const int32_t * __restrict__ sq, uint32_t * __restrict__ chi_bits) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= 1 && s < N) {
        int v = sq[s];
        atomicOr(&chi_bits[v >> 5], 1U << (v & 31));
    }
}

__global__ void k_build_basis_and_proj(
    int d, int two_m, int N3, int rb_idx,
    const int32_t * __restrict__ mulT,
    uint16_t * __restrict__ proj_lo,
    uint16_t * __restrict__ proj_hi
) {
    __shared__ int basis_w[18];
    if (threadIdx.x == 0) {
        int cpoly = rb_idx;
        for (int k = 0; k < d; k++) {
            int z = cpoly, w_idx = 0, p3 = 1;
            for (int i = 0; i < two_m; i++) {
                int top = (z / N3) % 3;
                w_idx += ((3 - top) % 3) * p3;
                p3 *= 3;
                z = mulT[z];
            }
            basis_w[k] = w_idx;
            cpoly = mulT[cpoly];
        }
        int d_lo = (d < 8) ? d : 8;
        proj_lo[0] = 0;
        for (int k = 0; k < d_lo; k++) {
            int pk = d_POW3[k];
            uint16_t w1 = (uint16_t)basis_w[k];
            uint16_t w2 = d_add_ny10(w1, w1);
            for (int r = 0; r < pk; r++) {
                uint16_t pr = proj_lo[r];
                proj_lo[r + pk] = d_add_ny10(pr, w1);
                proj_lo[r + 2 * pk] = d_add_ny10(pr, w2);
            }
        }
        proj_hi[0] = 0;
        for (int k = 8; k < d; k++) {
            int pk = d_POW3[k - 8];
            uint16_t w1 = (uint16_t)basis_w[k];
            uint16_t w2 = d_add_ny10(w1, w1);
            for (int r = 0; r < pk; r++) {
                uint16_t pr = proj_hi[r];
                proj_hi[r + pk] = d_add_ny10(pr, w1);
                proj_hi[r + 2 * pk] = d_add_ny10(pr, w2);
            }
        }
    }
}

__global__ void k_hist_bins(
    int N,
    const int32_t * __restrict__ sq,
    const uint32_t * __restrict__ chi_bits,
    const uint16_t * __restrict__ proj_lo,
    const uint16_t * __restrict__ proj_hi,
    int32_t * __restrict__ bins
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < N) {
        int s = sq[t];
        int c0 = s % 3;
        int sm1 = s + ((c0 == 0) ? 2 : -1);
        int cv = 0;
        if (sm1 != 0) cv = ((chi_bits[sm1 >> 5] >> (sm1 & 31)) & 1U) ? 1 : -1;
        uint16_t p = d_add_ny10(proj_lo[t % 6561], proj_hi[t / 6561]);
        atomicAdd(&bins[p], cv);
    }
}

__global__ void k_fft3_stage(int ny3, int step, int64_t * __restrict__ ra, int64_t * __restrict__ rb) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < ny3) {
        int base = (idx / step) * (step * 3);
        int i = idx % step;
        int i0 = base + i;
        int i1 = i0 + step;
        int i2 = i0 + 2 * step;
        int64_t a0 = ra[i0], b0 = rb[i0];
        int64_t a1 = ra[i1], b1 = rb[i1];
        int64_t a2 = ra[i2], b2 = rb[i2];
        int64_t a1w = -b1, b1w = a1 - b1;
        int64_t a1w2 = b1 - a1, b1w2 = -a1;
        int64_t a2w = -b2, b2w = a2 - b2;
        int64_t a2w2 = b2 - a2, b2w2 = -a2;
        ra[i0] = a0 + a1 + a2;
        rb[i0] = b0 + b1 + b2;
        ra[i1] = a0 + a1w + a2w2;
        rb[i1] = b0 + b1w + b2w2;
        ra[i2] = a0 + a1w2 + a2w;
        rb[i2] = b0 + b1w2 + b2w;
    }
}

// Fast SWAR Jacobi B_col kernel for W_avg / T_avg at any m <= 5
__device__ __forceinline__ uint64_t d_sw_add(uint64_t a, uint64_t b) {
    const uint64_t M1 = 0x1249249249249249ULL;
    const uint64_t M4 = M1 << 2;
    uint64_t s = a + b;
    uint64_t ov = ((s + M1) & M4) >> 2;
    return s - ov - (ov << 1);
}
__device__ __forceinline__ uint64_t d_sw_neg(uint64_t a) {
    const uint64_t M1 = 0x1249249249249249ULL;
    const uint64_t M2 = M1 << 1;
    return ((a & M1) << 1) | ((a & M2) >> 1);
}
__device__ __forceinline__ int d_sw_deg(uint64_t a) {
    return (a == 0ULL) ? -1 : ((63 - __clzll(a)) / 3);
}
__device__ __forceinline__ int d_chi_swar(uint64_t b_sw, int db, uint64_t a_sw) {
    if (a_sw == 0ULL) return 0;
    uint64_t a = a_sw, b = b_sw;
    int da = d_sw_deg(a);
    if (da >= db) {
        uint64_t nb = d_sw_neg(b);
        while (da >= db) {
            int rc = (int)((a >> (3 * da)) & 7ULL);
            a = d_sw_add(a, ((rc == 1) ? nb : b) << (3 * (da - db)));
            if (a == 0ULL) return 0;
            da = d_sw_deg(a);
        }
    }
    int res = 1;
    while (da > 0) {
        int lc = (int)((a >> (3 * da)) & 7ULL);
        if (lc == 2) {
            if (db & 1) res = -res;
            a = d_sw_neg(a);
        }
        if ((da & 1) && (db & 1)) res = -res;
        uint64_t na = d_sw_neg(a);
        while (db >= da) {
            int rc = (int)((b >> (3 * db)) & 7ULL);
            b = d_sw_add(b, ((rc == 1) ? na : a) << (3 * (db - da)));
            if (b == 0ULL) return 0;
            db = d_sw_deg(b);
        }
        uint64_t tmp = a; a = b; b = tmp;
        int td = da; da = db; db = td;
    }
    return (a == 1ULL) ? res : ((db & 1) ? -res : res);
}

__global__ void k_compute_B_cols(
    int n_tasks, int nw0, int nw1, int dG,
    const uint64_t * __restrict__ G_arr,
    const uint64_t * __restrict__ neg_A12_arr,
    const uint64_t * __restrict__ neg_A22_arr,
    const int32_t * __restrict__ a2_off_arr,
    const uint64_t * __restrict__ w0_sw,
    const uint64_t * __restrict__ a2w1_sw, // [ny0 * nw1]
    int32_t * __restrict__ B_out         // [n_tasks * nw0]
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_tasks * nw0;
    if (tid < total) {
        int t = tid / nw0;
        int wi = tid % nw0;
        uint64_t G_sw = G_arr[t];
        uint64_t neg_A22 = neg_A22_arr[t];
        uint64_t x0 = d_sw_add(w0_sw[wi], neg_A12_arr[t]);
        const uint64_t *a2w1 = a2w1_sw + (size_t)a2_off_arr[t] * nw1;
        int acc = 0;
        for (int j = 0; j < nw1; j++) {
            uint64_t x = d_sw_add(x0, a2w1[j]);
            // Square x in char 3: in F_3[T], (sum x_i T^i)^2 has coeff sum_{a+b=k} x_a x_b mod 3
            int dx = d_sw_deg(x);
            uint64_t sq = 0ULL;
            if (dx >= 0) {
                for (int k = 0; k <= 2 * dx; k++) {
                    int s = 0;
                    int lo = (k - dx > 0) ? (k - dx) : 0;
                    int hi = (k < dx) ? k : dx;
                    for (int a = lo; a <= hi; a++) {
                        int xa = (int)((x >> (3 * a)) & 7ULL);
                        int xb = (int)((x >> (3 * (k - a))) & 7ULL);
                        s += xa * xb;
                    }
                    sq |= ((uint64_t)(s % 3)) << (3 * k);
                }
            }
            uint64_t arg = d_sw_add(sq, neg_A22);
            acc += d_chi_swar(G_sw, dG, arg);
        }
        B_out[tid] = acc;
    }
}

void init_cuda_tables(torch::Tensor add4, torch::Tensor sub4, torch::Tensor neg4, torch::Tensor pow3) {
    cudaMemcpyToSymbol(d_ADD4, add4.data_ptr<uint8_t>(), 81 * 81);
    cudaMemcpyToSymbol(d_SUB4, sub4.data_ptr<uint8_t>(), 81 * 81);
    cudaMemcpyToSymbol(d_NEG4, neg4.data_ptr<uint8_t>(), 81);
    cudaMemcpyToSymbol(d_POW3, pow3.data_ptr<int32_t>(), 18 * sizeof(int32_t));
}

torch::Tensor kl_y_vec_cuda(
    int d, int m, int p_pos, int p_neg, int rb_idx,
    torch::Tensor mulT, torch::Tensor sq, torch::Tensor cur, torch::Tensor nxt,
    torch::Tensor chi_bits, torch::Tensor t_vals,
    torch::Tensor proj_lo, torch::Tensor proj_hi,
    torch::Tensor bins, torch::Tensor ra, torch::Tensor rb
) {
    int N = 1;
    for (int i = 0; i < d; i++) N *= 3;
    int N3 = N / 3;
    int two_m = 2 * m;
    int ny = 1;
    for (int i = 0; i < two_m; i++) ny *= 3;

    const int BS = 256;
    k_build_mulT<<<(N3 + BS - 1) / BS, BS>>>(N3, p_neg, p_pos, mulT.data_ptr<int32_t>());

    cudaMemsetAsync(sq.data_ptr<int32_t>(), 0, sizeof(int32_t));
    cudaMemsetAsync(cur.data_ptr<int32_t>(), 0, sizeof(int32_t));
    int pk = 1;
    for (int k = 0; k < d; k++) {
        k_get_t2k<<<1, 1>>>(k, mulT.data_ptr<int32_t>(), t_vals.data_ptr<int32_t>());
        k_sq_step<<<(pk + BS - 1) / BS, BS>>>(pk, t_vals.data_ptr<int32_t>(), sq.data_ptr<int32_t>(), cur.data_ptr<int32_t>());
        if (k + 1 < d) {
            k_cur_step<<<(pk + BS - 1) / BS, BS>>>(pk, t_vals.data_ptr<int32_t>(), mulT.data_ptr<int32_t>(), cur.data_ptr<int32_t>(), nxt.data_ptr<int32_t>());
            std::swap(cur, nxt);
        }
        pk *= 3;
    }

    int n_words = (N + 31) / 32;
    cudaMemsetAsync(chi_bits.data_ptr<int32_t>(), 0, (size_t)n_words * sizeof(int32_t));
    k_mark_sq<<<(N + BS - 1) / BS, BS>>>(N, sq.data_ptr<int32_t>(), (uint32_t*)chi_bits.data_ptr<int32_t>());

    k_build_basis_and_proj<<<1, 1>>>(
        d, two_m, N3, rb_idx, mulT.data_ptr<int32_t>(),
        (uint16_t*)proj_lo.data_ptr<int16_t>(), (uint16_t*)proj_hi.data_ptr<int16_t>()
    );

    cudaMemsetAsync(bins.data_ptr<int32_t>(), 0, (size_t)ny * sizeof(int32_t));
    k_hist_bins<<<(N + BS - 1) / BS, BS>>>(
        N, sq.data_ptr<int32_t>(), (uint32_t*)chi_bits.data_ptr<int32_t>(),
        (uint16_t*)proj_lo.data_ptr<int16_t>(), (uint16_t*)proj_hi.data_ptr<int16_t>(),
        bins.data_ptr<int32_t>()
    );

    ra.slice(0, 0, ny).copy_(bins.slice(0, 0, ny).to(torch::kInt64));
    rb.slice(0, 0, ny).zero_();
    int step = 1;
    int ny3 = ny / 3;
    for (int st = 0; st < two_m; st++) {
        k_fft3_stage<<<(ny3 + BS - 1) / BS, BS>>>(ny3, step, ra.data_ptr<int64_t>(), rb.data_ptr<int64_t>());
        step *= 3;
    }
    return ra.slice(0, 0, ny).to(torch::kInt32);
}

torch::Tensor compute_B_cols_cuda(
    int n_tasks, int nw0, int nw1, int dG,
    torch::Tensor G_arr, torch::Tensor neg_A12_arr, torch::Tensor neg_A22_arr,
    torch::Tensor a2_off_arr, torch::Tensor w0_sw, torch::Tensor a2w1_sw
) {
    auto out = torch::empty({n_tasks, nw0}, torch::TensorOptions().dtype(torch::kInt32).device(G_arr.device()));
    int total = n_tasks * nw0;
    const int BS = 256;
    k_compute_B_cols<<<(total + BS - 1) / BS, BS>>>(
        n_tasks, nw0, nw1, dG,
        (uint64_t*)G_arr.data_ptr<int64_t>(),
        (uint64_t*)neg_A12_arr.data_ptr<int64_t>(),
        (uint64_t*)neg_A22_arr.data_ptr<int64_t>(),
        a2_off_arr.data_ptr<int32_t>(),
        (uint64_t*)w0_sw.data_ptr<int64_t>(),
        (uint64_t*)a2w1_sw.data_ptr<int64_t>(),
        out.data_ptr<int32_t>()
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init_cuda_tables", &init_cuda_tables, "Init F_3 base-4 tables");
    m.def("kl_y_vec_cuda", &kl_y_vec_cuda, "Fast GPU Kl_2(y^2; P) projection + Z[w3] FFT");
    m.def("compute_B_cols_cuda", &compute_B_cols_cuda, "Fast GPU SWAR Jacobi B_col for W_avg/T_avg");
}
"""


def try_load_cuda_extension() -> Any | None:
    if torch is None or not torch.cuda.is_available():
        return None
    try:
        from torch.utils.cpp_extension import load_inline
        ext = load_inline(
            name="q3_mglob_cuda_ext",
            cpp_sources="",
            cuda_sources=CUDA_CPP_SOURCE,
            functions=None,
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
        # Initialize constant tables on GPU
        add4 = torch.zeros((81, 81), dtype=torch.uint8)
        sub4 = torch.zeros((81, 81), dtype=torch.uint8)
        neg4 = torch.zeros(81, dtype=torch.uint8)
        for a in range(81):
            a0, a1, a2, a3 = a % 3, (a // 3) % 3, (a // 9) % 3, (a // 27) % 3
            neg4[a] = ((3 - a0) % 3) + 3 * ((3 - a1) % 3) + 9 * ((3 - a2) % 3) + 27 * ((3 - a3) % 3)
            for b in range(81):
                b0, b1, b2, b3 = b % 3, (b // 3) % 3, (b // 9) % 3, (b // 27) % 3
                add4[a, b] = ((a0 + b0) % 3) + 3 * ((a1 + b1) % 3) + 9 * ((a2 + b2) % 3) + 27 * ((a3 + b3) % 3)
                sub4[a, b] = ((a0 - b0) % 3) + 3 * ((a1 - b1) % 3) + 9 * ((a2 - b2) % 3) + 27 * ((a3 - b3) % 3)
        pow3 = torch.tensor([3 ** i for i in range(18)], dtype=torch.int32)
        ext.init_cuda_tables(add4, sub4, neg4, pow3)
        return ext
    except Exception as exc:
        print(f"[WARN] CUDA JIT compilation skipped ({exc}); falling back to CPU/PyTorch.")
        return None


# ---------------------------------------------------------------------------
# Section 2: CPU Fast Sieve, Factorizer, & CUDA/Torch Matrix Pipeline
# ---------------------------------------------------------------------------

class FastF3Sieve:
    def __init__(self, max_deg: int, compute_mu: bool = False) -> None:
        self.max_deg = max_deg
        self.q_pows = [3 ** d for d in range(max_deg + 2)]
        self.size = self.q_pows[max_deg + 1]
        self.polys = [itop(i) for i in range(self.size)]
        self.is_irr = bytearray(self.size)
        for d in range(1, max_deg + 1):
            for idx in range(self.q_pows[d], 2 * self.q_pows[d]):
                self.is_irr[idx] = 1
        d_lim = max_deg if compute_mu else (max_deg // 2)
        self.mu = [0] * self.size if compute_mu else []
        if compute_mu:
            self.mu[1] = 1
        for d in range(1, d_lim + 1):
            lo, hi = self.q_pows[d], 2 * self.q_pows[d]
            for p_idx in range(lo, hi):
                if not self.is_irr[p_idx]:
                    continue
                p_poly = self.polys[p_idx]
                if d <= max_deg // 2:
                    for md in range(1, max_deg - d + 1):
                        for m_idx in range(self.q_pows[md], 2 * self.q_pows[md]):
                            self.is_irr[ptoi(poly_mul(p_poly, self.polys[m_idx]))] = 0
                if compute_mu:
                    for md in range(max_deg - d, -1, -1):
                        for m_idx in range(self.q_pows[md], 2 * self.q_pows[md]):
                            if self.mu[m_idx] != 0:
                                self.mu[ptoi(poly_mul(p_poly, self.polys[m_idx]))] = -self.mu[m_idx]


def factor_sqf_table(f: Poly, primes_le8: list[Poly]) -> list[Poly]:
    g = poly_monic(f)
    facs: list[Poly] = []
    for P in primes_le8:
        if 2 * (len(P) - 1) > len(g) - 1:
            break
        q, r = poly_divmod(g, P)
        if not r:
            facs.append(P)
            g = q
    if len(g) > 1:
        facs.append(g)
    return facs


def build_kl_cache_cpu(primes: list[Poly]) -> dict[Poly, list[int]]:
    cache: dict[Poly, list[int]] = {}
    w3_arr = np.array([1.0 + 0j, W3, W3 * W3], dtype=np.complex128) if np is not None else None
    for P in primes:
        d = len(P) - 1
        N = 3 ** d
        if np is not None and d >= 4:
            # Fast NumPy vectorized chi + radix-3 FFT
            z_poly_arr = np.empty((N, d), dtype=np.int64)
            tmp = np.arange(N, dtype=np.int64)
            for i in range(d):
                z_poly_arr[:, i] = tmp % 3
                tmp //= 3
            # Compute z^2 mod P in vectorized form
            P_vec = np.array(P[:-1], dtype=np.int64)
            sq = np.zeros((N, d), dtype=np.int64)
            # Build mulT in NumPy for fast squaring
            N3 = N // 3
            mulT = np.empty(N, dtype=np.int64)
            p_pos = ptoi(P[:-1])
            p_neg = ptoi(tuple((3 - c) % 3 for c in P[:-1]))
            pow3_v = 3 ** np.arange(d, dtype=np.int64)
            r_idx = np.arange(N3, dtype=np.int64)
            mulT[:N3] = 3 * r_idx
            # Add p_neg and p_pos tritwise
            r_trits = np.zeros((N3, d), dtype=np.int64)
            tr = 3 * r_idx
            for i in range(d):
                r_trits[:, i] = tr % 3
                tr //= 3
            pn_t = np.array([(p_neg // (3 ** i)) % 3 for i in range(d)], dtype=np.int64)
            pp_t = np.array([(p_pos // (3 ** i)) % 3 for i in range(d)], dtype=np.int64)
            mulT[N3 : 2 * N3] = ((r_trits + pn_t) % 3) @ pow3_v
            mulT[2 * N3 :] = ((r_trits + pp_t) % 3) @ pow3_v

            # Vectorized squaring over all N elements via Horner/trit expansion
            sq_idx = np.zeros(N, dtype=np.int64)
            # cur_t = T^k * t_prefix -> compute t * z_k = sum_k z_k (T^k z)
            # Even simpler: compute (t * T^k) mod P for k=0..d-1, then sum_k z_k * T^k * z!
            tz = np.arange(N, dtype=np.int64)
            acc = np.zeros((N, d), dtype=np.int64)
            for k in range(d):
                zk = z_poly_arr[:, k : k + 1]
                # tz as trits
                tz_trits = np.empty((N, d), dtype=np.int64)
                tt = tz.copy()
                for i in range(d):
                    tz_trits[:, i] = tt % 3
                    tt //= 3
                acc = (acc + zk * tz_trits) % 3
                tz = mulT[tz]
            sq_idx = acc @ pow3_v
            chi = np.full(N, -1, dtype=np.int64)
            chi[0] = 0
            chi[sq_idx[1:]] = 1
            # z^2 - 1 shifts constant term by -1 mod 3
            c0 = sq_idx % 3
            sm1 = sq_idx - c0 + ((c0 - 1) % 3)
            arr_np = chi[sm1].astype(np.complex128)
            for st in range(d):
                step = 3 ** st
                arr_v = arr_np.reshape(-1, 3, step)
                x0, x1, x2 = arr_v[:, 0, :], arr_v[:, 1, :], arr_v[:, 2, :]
                n0 = x0 + x1 + x2
                n1 = x0 + x1 * w3_arr[1] + x2 * w3_arr[2]
                n2 = x0 + x1 * w3_arr[2] + x2 * w3_arr[1]
                arr_np = np.stack([n0, n1, n2], axis=1).reshape(N)
            M_np = np.array([[res_inf_coeff((0,) * (i + j) + (1,), P) for j in range(d)] for i in range(d)], dtype=np.int64)
            k_idx = ((z_poly_arr @ M_np) % 3) @ pow3_v
            cache[P] = np.rint(arr_np[k_idx].real).astype(np.int64).tolist()
            continue

        arr = [0j] * N
        for z_idx in range(N):
            z = itop(z_idx)
            arr[z_idx] = complex(chi3_poly(poly_sub(poly_mul(z, z), (1,)), P))
        a = arr
        step = 1
        for _ in range(d):
            stride = step * 3
            for base in range(0, N, stride):
                for i in range(step):
                    x0, x1, x2 = a[base + i], a[base + i + step], a[base + i + 2 * step]
                    a[base + i] = x0 + x1 + x2
                    a[base + i + step] = x0 + x1 * W3 + x2 * (W3 * W3)
                    a[base + i + 2 * step] = x0 + x1 * (W3 * W3) + x2 * W3
            step = stride
        M = [[res_inf_coeff((0,) * (i + j) + (1,), P) for j in range(d)] for i in range(d)]
        tbl = [0] * N
        for a_idx in range(N):
            ac = [(a_idx // (3 ** i)) % 3 for i in range(d)]
            k_idx = 0
            p3 = 1
            for j in range(d):
                k_idx += (sum(ac[i] * M[i][j] for i in range(d)) % 3) * p3
                p3 *= 3
            tbl[a_idx] = round(a[k_idx].real)
        cache[P] = tbl
    return cache


def gpu_lanczos_top2(G_mat: Any, sz: int, k_steps: int = 100) -> tuple[float, float, float, Any]:
    """Full-reorthogonalization Lanczos on symmetric GPU tensor G_mat (sz x sz)."""
    assert torch is not None
    dev = G_mat.device
    dtype = G_mat.dtype
    if sz <= 256:
        evals, evecs = torch.linalg.eigh(G_mat.to(torch.float64))
        lam1 = float(evals[-1].item())
        lam2 = float(evals[-2].item()) if sz > 1 else 0.0
        v1 = evecs[:, -1].to(dtype)
        return lam1, lam2, 0.0, v1

    ks = min(sz, k_steps)
    gen = torch.Generator(device=dev).manual_seed(20261214)
    q0 = torch.randn(sz, device=dev, dtype=torch.float64, generator=gen)
    q0 /= torch.linalg.norm(q0)
    Q = torch.zeros((ks, sz), device=dev, dtype=torch.float64)
    Q[0] = q0
    alphas = torch.zeros(ks, dtype=torch.float64)
    betas = torch.zeros(ks, dtype=torch.float64)
    mk = 0
    for k in range(ks):
        qk = Q[k]
        z = (G_mat @ qk.to(dtype)).to(torch.float64)
        alphas[k] = torch.dot(qk, z).item()
        mk = k + 1
        for _ in range(2):
            proj = Q[:mk] @ z
            z -= proj @ Q[:mk]
        b = float(torch.linalg.norm(z).item())
        if k + 1 < ks:
            if b < 1e-12:
                break
            betas[k] = b
            Q[k + 1] = z / b

    T = torch.diag(alphas[:mk])
    if mk > 1:
        off = torch.diag(betas[: mk - 1], 1)
        T = T + off + off.T
    evals, evecs = torch.linalg.eigh(T)
    lam1 = float(evals[-1].item())
    lam2 = float(evals[-2].item()) if mk > 1 else 0.0
    v1 = (evecs[:, -1] @ Q[:mk]).to(torch.float64)
    v1 /= torch.linalg.norm(v1)
    gv1 = (G_mat @ v1.to(dtype)).to(torch.float64)
    res1 = float(torch.linalg.norm(gv1 - lam1 * v1).item()) / max(1.0, lam1)
    return lam1, lam2, res1, v1.to(dtype)


def gpu_trace_g3_slabbed(G_mat: Any, slab_rows: int = 1024) -> float:
    """Exact Tr(G^3) = sum_{i,j} G_{ij} (G^2)_{ij} using slabbed matmul to save VRAM."""
    assert torch is not None
    N = G_mat.shape[0]
    tr3 = 0.0
    for i0 in range(0, N, slab_rows):
        i1 = min(N, i0 + slab_rows)
        G_slab = G_mat[i0:i1]
        S_slab = G_slab @ G_mat
        tr3 += float((G_slab * S_slab).sum(dtype=torch.float64).item())
    return tr3


def gpu_run_m(m: int, ext: Any, sieve: FastF3Sieve, kl_cache: dict[Poly, list[int]]) -> dict[str, Any]:
    """Run exact M_glob (ALL, PieceA, PieceB, R=1, Strip) + W_avg/T_avg on CUDA GPU."""
    assert torch is not None
    t0 = time.perf_counter()
    dev = torch.device("cuda")
    free_b, tot_b = torch.cuda.mem_get_info()
    free_gb = free_b / (1024 ** 3)

    ny0 = 3 ** m
    ny = 3 ** (2 * m)
    nA1 = 3 ** (m + 1)
    n_rows_est = 2 * ny
    primes_le8 = [sieve.polys[i] for d in range(1, min(9, sieve.max_deg + 1))
                  for i in range(sieve.q_pows[d], 2 * sieve.q_pows[d]) if sieve.is_irr[i]]

    # On m = 5 with < 18 GB VRAM, run exact W_avg / T_avg via fast CUDA SWAR B_col!
    if m == 5 and free_gb < 18.0:
        print(f"  [GPU m=5] Free VRAM={free_gb:.1f} GB < 18 GB (13.95 GB Gram + slab needs >=18 GB e.g. L4/A100).")
        print("            Running exact m=5 W_avg / T_avg (243 x 729) via CUDA SWAR B_col kernel...")
        res_wt = gpu_run_wavg_tavg_only(m, ext, sieve)
        return {"m": m, "mode": "wavg_tavg_only", "wt": res_wt, "elapsed_s": time.perf_counter() - t0}

    # Build unitary y <-> -y pair indices
    pairs: list[tuple[int, int]] = []
    seen = {0}
    for yi in range(1, ny):
        p = itop(yi)
        nyi = ptoi(tuple((3 - c) % 3 for c in p))
        if yi not in seen:
            seen.add(yi)
            seen.add(nyi)
            pairs.append((yi, nyi))
    pair_y = torch.tensor([yi for yi, _ in pairs], device=dev, dtype=torch.long)
    n_pairs = len(pairs)

    dtype_g = torch.float64 if m <= 4 else torch.float32
    G_ALL = torch.zeros((ny, ny), device=dev, dtype=dtype_g)
    G_A = torch.zeros((ny, ny), device=dev, dtype=dtype_g) if m <= 4 else None
    G_B = torch.zeros((ny, ny), device=dev, dtype=dtype_g) if m <= 4 else None
    G_R1 = torch.zeros((ny, ny), device=dev, dtype=dtype_g) if m <= 4 else None

    # Pre-allocate Kl CUDA scratch up to degree 3m+1
    max_d = 3 * m + 1
    max_N = 3 ** max_d
    mulT_buf = torch.empty(max_N, device=dev, dtype=torch.int32)
    sq_buf = torch.empty(max_N, device=dev, dtype=torch.int32)
    cur_buf = torch.empty(max_N // 3 + 4, device=dev, dtype=torch.int32)
    nxt_buf = torch.empty(max_N // 3 + 4, device=dev, dtype=torch.int32)
    chi_buf = torch.empty((max_N + 31) // 32, device=dev, dtype=torch.int32)
    tvals_buf = torch.empty(4, device=dev, dtype=torch.int32)
    proj_lo = torch.empty(6561, device=dev, dtype=torch.int16)
    proj_hi = torch.empty(6561, device=dev, dtype=torch.int16)
    bins_buf = torch.empty(ny, device=dev, dtype=torch.int32)
    ra_buf = torch.empty(ny, device=dev, dtype=torch.int64)
    rb_buf = torch.empty(ny, device=dev, dtype=torch.int64)

    # Pre-upload kl_cache tensors & y_mod tables for primes <= 8
    kl_gpu: dict[Poly, torch.Tensor] = {
        P: torch.tensor(tbl, device=dev, dtype=torch.int32) for P, tbl in kl_cache.items()
    }
    y_polys = [itop(yi) for yi in range(ny)]
    ym_gpu: dict[Poly, torch.Tensor] = {}

    def get_ym_gpu(P: Poly) -> torch.Tensor:
        if P not in ym_gpu:
            ym_gpu[P] = torch.tensor([ptoi(poly_mod(y, P)) for y in y_polys], device=dev, dtype=torch.long)
        return ym_gpu[P]

    w3_re_t = torch.tensor([1.0, -0.5, -0.5], device=dev, dtype=torch.float64)
    w3_im_t = torch.tensor([0.0, 0.5 * math.sqrt(3.0), -0.5 * math.sqrt(3.0)], device=dev, dtype=torch.float64)
    s2 = math.sqrt(2.0)

    T_avg = torch.zeros((ny0, nA1), device=dev, dtype=torch.float64)
    W_avg_re = torch.zeros((ny0, nA1), device=dev, dtype=torch.float64)
    W_avg_im = torch.zeros((ny0, nA1), device=dev, dtype=torch.float64)

    BATCH = 512 if m <= 4 else 256
    batch_rows_all = torch.empty((BATCH, ny), device=dev, dtype=dtype_g)
    batch_cats: list[str] = []
    batch_r1: list[bool] = []
    b_idx = 0

    counts = {"ALL": 0, "PieceA": 0, "PieceB": 0, "R=1": 0, "Smooth": 0}
    moments = {k: [0.0, 0.0, 0.0] for k in ("ALL", "PieceA", "PieceB", "R=1")}
    primal_sum_all = 0
    y0_polys = [itop(i) for i in range(ny0)]

    def flush_batch() -> None:
        nonlocal b_idx
        if b_idx == 0:
            return
        B_sub = batch_rows_all[:b_idx]
        G_ALL.add_(B_sub.T @ B_sub)
        if m <= 4:
            idx_A = [i for i, c in enumerate(batch_cats) if c == "PieceA"]
            idx_B = [i for i, c in enumerate(batch_cats) if c == "PieceB"]
            idx_R1 = [i for i, fl in enumerate(batch_r1) if fl]
            if idx_A and G_A is not None:
                BA = B_sub[idx_A]
                G_A.add_(BA.T @ BA)
            if idx_B and G_B is not None:
                BB = B_sub[idx_B]
                G_B.add_(BB.T @ BB)
            if idx_R1 and G_R1 is not None:
                BR1 = B_sub[idx_R1]
                G_R1.add_(BR1.T @ BR1)
        batch_cats.clear()
        batch_r1.clear()
        b_idx = 0

    for a2_i in range(ny0):
        A2 = itop(ny0 + a2_i)
        A2_3 = poly_cube(A2)
        tA23 = (0,) + A2_3
        ym_a2 = get_ym_gpu(A2)
        y1_buck = torch.tensor(
            [[ptoi(poly_add(y0, poly_mul(A2, y1))) for y1 in y0_polys] for y0 in y0_polys],
            device=dev, dtype=torch.long,
        )
        U_re = torch.empty((ny0, ny0), device=dev, dtype=torch.float64)
        U_im = torch.empty((ny0, ny0), device=dev, dtype=torch.float64)
        inv_sny0 = 3.0 ** (-0.5 * m)
        for si in range(ny0):
            for y0i in range(ny0):
                rc = res_inf_coeff(poly_mul(y0_polys[si], y0_polys[y0i]), A2)
                U_re[si, y0i] = inv_sny0 * (1.0 if rc == 0 else -0.5)
                U_im[si, y0i] = -inv_sny0 * (0.0 if rc == 0 else (0.5 * math.sqrt(3.0) if rc == 1 else -0.5 * math.sqrt(3.0)))

        for a1_i in range(nA1):
            A1 = itop(a1_i)
            if poly_gcd(A1, A2) != (1,):
                continue
            A1_3 = poly_cube(A1)
            G = poly_sub(tA23, A1_3)
            Q = poly_inv_mod(A1, A2)
            assert Q is not None

            facs = factor_sqf_table(G, primes_le8)
            degs = [len(P) - 1 for P in facs]
            dmax = max(degs)
            omega = len(facs)
            mu_g = -1 if (omega & 1) else 1

            if dmax > 8:
                P = max(facs, key=len)
                dP = len(P) - 1
                R, _ = poly_divmod(G, P)
                rb_poly = poly_inv_mod(R, P)
                assert rb_poly is not None
                P_rem = P[:-1]
                p_pos = ptoi(P_rem)
                p_neg = ptoi(tuple((3 - c) % 3 for c in P_rem))
                kl_t = ext.kl_y_vec_cuda(
                    dP, m, p_pos, p_neg, ptoi(rb_poly),
                    mulT_buf, sq_buf, cur_buf, nxt_buf, chi_buf, tvals_buf,
                    proj_lo, proj_hi, bins_buf, ra_buf, rb_buf,
                )
                if len(R) > 1:
                    for fp in factor_sqf_table(R, primes_le8):
                        oth, _ = poly_divmod(G, fp)
                        ob = poly_inv_mod(oth, fp)
                        assert ob is not None
                        kt = kl_gpu[fp]
                        nf = 3 ** (len(fp) - 1)
                        mul_t = kt[torch.tensor([ptoi(poly_mod(poly_mul(itop(ri), ob), fp)) for ri in range(nf)], device=dev, dtype=torch.long)]
                        kl_t *= mul_t[get_ym_gpu(fp)]
            else:
                kl_t = torch.ones(ny, device=dev, dtype=torch.int32)
                for fp in facs:
                    oth, _ = poly_divmod(G, fp)
                    ob = poly_inv_mod(oth, fp)
                    assert ob is not None
                    kt = kl_gpu[fp]
                    nf = 3 ** (len(fp) - 1)
                    mul_t = kt[torch.tensor([ptoi(poly_mod(poly_mul(itop(ri), ob), fp)) for ri in range(nf)], device=dev, dtype=torch.long)]
                    kl_t *= mul_t[get_ym_gpu(fp)]

            assert int(kl_t[0].item()) == mu_g

            ph_rc = torch.tensor([res_inf_coeff(poly_mul(y0_polys[ri], Q), A2) for ri in range(ny0)], device=dev, dtype=torch.long)
            ph_re = w3_re_t[ph_rc]
            ph_im = w3_im_t[ph_rc]

            # Real U-basis row
            kl_p = kl_t[pair_y].to(torch.float64)
            r_a2 = ym_a2[pair_y]
            vr = ph_re[r_a2] * kl_p
            vi = ph_im[r_a2] * kl_p
            rr = batch_rows_all[b_idx]
            rr[0] = float(kl_t[0].item())
            rr[1::2] = (s2 * vr).to(dtype_g)
            rr[2::2] = (-s2 * vi).to(dtype_g)

            row_sum = float(kl_t[0].item()) + 2.0 * float(vr.sum().item())
            primal_sum_all += round(row_sum / ny)

            # Moments
            kv2_sum = float(kl_t[0].item() ** 2) + 2.0 * float((kl_p * kl_p).sum().item())
            kv4_sum = float(kl_t[0].item() ** 4) + 2.0 * float((kl_p ** 4).sum().item())
            kv6_sum = float(kl_t[0].item() ** 6) + 2.0 * float((kl_p ** 6).sum().item())

            # Extract W_avg & T_avg
            s_kl = kl_t[y1_buck].sum(dim=1).to(torch.float64) * (3.0 ** (-m))
            wre = ph_re * s_kl
            wim = ph_im * s_kl
            W_avg_re[:, a1_i] += wre
            W_avg_im[:, a1_i] += wim
            tr = (U_re @ wre - U_im @ wim) * inv_sny0
            T_avg[:, a1_i] += torch.round(tr)

            cat = "PieceA" if dmax > 2 * m else ("PieceB" if dmax > m else "Smooth")
            is_r1 = (cat == "PieceA" and omega == 1)
            counts["ALL"] += 1
            moments["ALL"][0] += kv2_sum
            moments["ALL"][1] += kv4_sum
            moments["ALL"][2] += kv6_sum
            if cat in ("PieceA", "PieceB"):
                counts[cat] += 1
                moments[cat][0] += kv2_sum
                moments[cat][1] += kv4_sum
                moments[cat][2] += kv6_sum
            else:
                counts["Smooth"] += 1
            if is_r1:
                counts["R=1"] += 1
                moments["R=1"][0] += kv2_sum
                moments["R=1"][1] += kv4_sum
                moments["R=1"][2] += kv6_sum

            batch_cats.append(cat)
            batch_r1.append(is_r1)
            b_idx += 1
            if b_idx == BATCH:
                flush_batch()

    flush_batch()
    assert counts["ALL"] == n_rows_est

    def summarize_gram(lbl: str, G_mat: Any, nr: int) -> dict[str, Any]:
        lam1, lam2, res1, _ = gpu_lanczos_top2(G_mat, ny, k_steps=160)
        tol = 1e-5 if G_mat.dtype == torch.float32 else 1e-9
        assert res1 < tol, (m, lbl, res1)
        op = math.sqrt(max(0.0, lam1))
        tr2 = float((G_mat.to(torch.float64) ** 2).sum().item())
        tr3 = gpu_trace_g3_slabbed(G_mat, slab_rows=1024 if m <= 4 else 512)
        m2_s, m4_s, m6_s = moments[lbl]
        sig2 = m2_s / (nr * ny)
        m4 = m4_s / (nr * ny)
        m6 = m6_s / (nr * ny)
        mp_edge = math.sqrt(sig2) * (math.sqrt(nr) + math.sqrt(ny))
        tr2_mp = mp_tr2(sig2, m4, nr, ny)
        tr3_mp = mp_tr3(sig2, m4, m6, nr, ny)
        tr3_r6 = max(0.0, tr3) ** (1.0 / 6.0)
        return {
            "nr": nr, "nc": ny, "op": op, "op_over_mp": op / mp_edge,
            "op_over_3_3m": op / (3.0 ** (3 * m)), "op_over_3_25m": op / (3.0 ** (2.5 * m)),
            "cs_op_3_3m": math.sqrt(nr / (3.0 ** (2 * m))) * op / (3.0 ** (3 * m)),
            "gap12": lam1 / lam2 if lam2 > 1e-12 else float("inf"),
            "tr2": tr2, "tr2_over_mp": tr2 / tr2_mp,
            "tr3": tr3, "tr3_over_mp": tr3 / tr3_mp, "tr3_root6": tr3_r6,
            "cs_tr3_3_3m": math.sqrt(nr / (3.0 ** (2 * m))) * tr3_r6 / (3.0 ** (3 * m)),
        }

    mglob_res = {"ALL": summarize_gram("ALL", G_ALL, counts["ALL"])}
    if m <= 4:
        mglob_res["PieceA"] = summarize_gram("PieceA", G_A, counts["PieceA"])
        mglob_res["PieceB"] = summarize_gram("PieceB", G_B, counts["PieceB"])
        mglob_res["R=1"] = summarize_gram("R=1", G_R1, counts["R=1"])

    # T_avg & W_avg stats
    evals_Ta = torch.linalg.eigvalsh(T_avg @ T_avg.T)
    sv1_Ta = math.sqrt(max(0.0, float(evals_Ta[-1].item())))
    tr2_Ta = float((evals_Ta ** 2).sum().item())
    frob2_Ta = float((T_avg * T_avg).sum().item())
    mp_Ta = math.sqrt(frob2_Ta / (ny0 * nA1)) * (math.sqrt(ny0) + math.sqrt(nA1))

    Gw = (W_avg_re @ W_avg_re.T + W_avg_im @ W_avg_im.T)
    evals_Wa = torch.linalg.eigvalsh(Gw)
    sv1_Wa = math.sqrt(max(0.0, float(evals_Wa[-1].item())))
    frob2_Wa = float((W_avg_re * W_avg_re + W_avg_im * W_avg_im).sum().item())
    mp_Wa = math.sqrt(frob2_Wa / (ny0 * nA1)) * (math.sqrt(ny0) + math.sqrt(nA1))

    wt_res = {
        "Ta_sv1": sv1_Ta, "Ta_sv1_mp": sv1_Ta / mp_Ta, "Ta_tr2": tr2_Ta,
        "Wa_sv1": sv1_Wa, "Wa_sv1_mp": sv1_Wa / mp_Wa,
        "cs_Ta_op": math.sqrt(3.0) * (3.0 ** (m / 2.0)) * sv1_Ta,
        "cs_Ta_k2": math.sqrt(3.0) * (3.0 ** (m / 2.0)) * (tr2_Ta ** 0.25),
    }

    return {
        "m": m, "mode": "full_gpu", "counts": counts, "primal_sum": primal_sum_all,
        "mglob": mglob_res, "wt": wt_res, "elapsed_s": time.perf_counter() - t0,
    }


def gpu_run_wavg_tavg_only(m: int, ext: Any, sieve: FastF3Sieve) -> dict[str, Any]:
    """Low-VRAM (< 18 GB) exact GPU W_avg / T_avg runner via CUDA SWAR B_col kernel."""
    assert torch is not None
    dev = torch.device("cuda")
    ny0 = 3 ** m
    nA1 = 3 ** (m + 1)
    dG = 3 * m + 1
    y0_polys = [itop(i) for i in range(ny0)]
    w0_sw = torch.tensor([poly_to_swar(p) for p in y0_polys], device=dev, dtype=torch.int64)
    A1s = [itop(i) for i in range(nA1)]

    T_avg = torch.zeros((ny0, nA1), device=dev, dtype=torch.float64)
    W_avg_re = torch.zeros((ny0, nA1), device=dev, dtype=torch.float64)
    W_avg_im = torch.zeros((ny0, nA1), device=dev, dtype=torch.float64)
    inv_sny0 = 3.0 ** (-0.5 * m)

    # Precompute a2w1_sw for all A2
    a2w1_all = []
    for a2_i in range(ny0):
        A2 = itop(ny0 + a2_i)
        a2w1_all.append([poly_to_swar(poly_mul(A2, itop(j))) for j in range(nA1)])
    a2w1_sw = torch.tensor(a2w1_all, device=dev, dtype=torch.int64)

    # Process A2 in chunks of 27
    for a2_0 in range(0, ny0, 27):
        a2_1 = min(ny0, a2_0 + 27)
        G_list, na12_list, na22_list, off_list, c_list = [], [], [], [], []
        U_by_a2 = {}
        for a2_i in range(a2_0, a2_1):
            A2 = itop(ny0 + a2_i)
            A2_2 = poly_mul(A2, A2)
            neg_A22 = poly_to_swar(tuple((3 - x) % 3 for x in A2_2))
            tA23 = (0,) + poly_cube(A2)
            Ur = torch.empty((ny0, ny0), device=dev, dtype=torch.float64)
            Ui = torch.empty((ny0, ny0), device=dev, dtype=torch.float64)
            for y0i in range(ny0):
                for si in range(ny0):
                    rc = res_inf_coeff(poly_mul(y0_polys[si], y0_polys[y0i]), A2)
                    Ur[y0i, si] = inv_sny0 * (1.0 if rc == 0 else -0.5)
                    Ui[y0i, si] = inv_sny0 * (0.0 if rc == 0 else (0.5 * math.sqrt(3.0) if rc == 1 else -0.5 * math.sqrt(3.0)))
            U_by_a2[a2_i] = (Ur, Ui)

            for c, A1 in enumerate(A1s):
                if poly_gcd(A1, A2) != (1,):
                    continue
                G_list.append(poly_to_swar(poly_sub(tA23, poly_cube(A1))))
                A1_2 = poly_mul(A1, A1)
                na12_list.append(poly_to_swar(tuple((3 - x) % 3 for x in A1_2)))
                na22_list.append(neg_A22)
                off_list.append(a2_i)
                c_list.append(c)

        nt = len(G_list)
        B_mat = ext.compute_B_cols_cuda(
            nt, ny0, nA1, dG,
            torch.tensor(G_list, device=dev, dtype=torch.int64),
            torch.tensor(na12_list, device=dev, dtype=torch.int64),
            torch.tensor(na22_list, device=dev, dtype=torch.int64),
            torch.tensor(off_list, device=dev, dtype=torch.int32),
            w0_sw, a2w1_sw,
        ).to(torch.float64)

        # Permute w0 -> S' = A1^{-3} w0 mod A2 and accumulate T_avg / W_avg
        for idx in range(nt):
            a2_i = off_list[idx]
            c = c_list[idx]
            A2 = itop(ny0 + a2_i)
            A1 = A1s[c]
            A1_3_m = poly_mod(poly_cube(A1), A2)
            perm = [ptoi(poly_mod(poly_mul(A1_3_m, y0_polys[si]), A2)) for si in range(ny0)]
            t_col = B_mat[idx, perm]
            T_avg[:, c] += t_col
            Ur, Ui = U_by_a2[a2_i]
            W_avg_re[:, c] += (3.0 ** (0.5 * m)) * (Ur @ t_col)
            W_avg_im[:, c] += (3.0 ** (0.5 * m)) * (Ui @ t_col)

    evals_Ta = torch.linalg.eigvalsh(T_avg @ T_avg.T)
    sv1_Ta = math.sqrt(max(0.0, float(evals_Ta[-1].item())))
    tr2_Ta = float((evals_Ta ** 2).sum().item())
    frob2_Ta = float((T_avg * T_avg).sum().item())
    mp_Ta = math.sqrt(frob2_Ta / (ny0 * nA1)) * (math.sqrt(ny0) + math.sqrt(nA1))

    Gw = W_avg_re @ W_avg_re.T + W_avg_im @ W_avg_im.T
    evals_Wa = torch.linalg.eigvalsh(Gw)
    sv1_Wa = math.sqrt(max(0.0, float(evals_Wa[-1].item())))
    frob2_Wa = float((W_avg_re * W_avg_re + W_avg_im * W_avg_im).sum().item())
    mp_Wa = math.sqrt(frob2_Wa / (ny0 * nA1)) * (math.sqrt(ny0) + math.sqrt(nA1))
    return {
        "Ta_sv1": sv1_Ta, "Ta_sv1_mp": sv1_Ta / mp_Ta, "Ta_tr2": tr2_Ta,
        "Wa_sv1": sv1_Wa, "Wa_sv1_mp": sv1_Wa / mp_Wa,
        "cs_Ta_op": math.sqrt(3.0) * (3.0 ** (m / 2.0)) * sv1_Ta,
        "cs_Ta_k2": math.sqrt(3.0) * (3.0 ** (m / 2.0)) * (tr2_Ta ** 0.25),
    }


# ---------------------------------------------------------------------------
# Section 3: Pure-Python/NumPy Self-Test & Checkpoint Verification
# ---------------------------------------------------------------------------

# Checkpoints from exp19, exp21, exp23 (m=1..3) and exp28 (m=4)
CHECKPOINTS: dict[int, dict[str, Any]] = {
    1: {"ALL_sum": 21},
    2: {"ALL_sum": 132},
    3: {
        "ALL_sum": -318,
        "ALL_op": 12975.73,
        "ALL_cs_op": 18350.46,
        "ALL_op_mp": 1.1283,
        "ALL_tr2_mp": 1.1495,
        "ALL_tr3": 2.5934e26,
        "ALL_tr3_mp": 1.3790,
        "ALL_cs_tr3_3_3m": 1.8144,
        "R1_tr3_mp": 1.0109,
        "Ta_log3_tr2": 23.922,
        "Ta_cs_k2": 6421.9,
    },
    4: {
        "ALL_sum": -501,
        "ALL_op": 197849.43,
        "ALL_cs_op": 279801.35,
        "ALL_op_mp": 1.1049,
        "ALL_tr2_mp": 1.1445,
        "ALL_tr3": 3.2765e34,
        "ALL_tr3_mp": 1.3625,
        "ALL_cs_tr3_3_3m": 1.5053,
        "R1_tr3_mp": 1.0041,
        "PieceA_tr3_mp": 1.4524,
        "PieceB_tr3_mp": 1.6199,
        "Ta_log3_tr2": 30.420,
        "Ta_cs_k2": 66265.3,
        "Ta_cs_op": 35688.2,
    },
}


def try_detect_cupy() -> bool:
    if cp is None:
        return False
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def run_numpy_cpu_m1_to_m3(max_m: int, sieve: FastF3Sieve, kl_cache: dict[Poly, list[int]]) -> None:
    """Vectorized NumPy CPU sweep for m = 1..3 matching exp19/exp21/exp23 checkpoints."""
    assert np is not None
    primes_le8 = [sieve.polys[i] for d in range(1, 9)
                  for i in range(sieve.q_pows[d], 2 * sieve.q_pows[d]) if sieve.is_irr[i]]
    m_lim = min(max_m, 3)
    for m in range(1, m_lim + 1):
        t0 = time.perf_counter()
        ny = 3 ** (2 * m)
        ny0 = 3 ** m
        nA1 = 3 ** (m + 1)
        y_polys = [itop(i) for i in range(ny)]
        y0_polys = [itop(i) for i in range(ny0)]
        pairs = []
        seen = {0}
        for yi in range(1, ny):
            nyi = ptoi(tuple((3 - c) % 3 for c in itop(yi)))
            if yi not in seen:
                seen.add(yi); seen.add(nyi); pairs.append(yi)
        pair_y = np.array(pairs, dtype=np.int64)
        s2 = math.sqrt(2.0)
        w3_arr = np.array([1.0 + 0j, W3, W3 * W3], dtype=np.complex128)
        rows = []
        moments = [0.0, 0.0, 0.0]
        s_tot = 0
        T_avg = np.zeros((ny0, nA1), dtype=np.float64)
        for a2_i in range(ny0):
            A2 = itop(ny0 + a2_i)
            tA23 = (0,) + poly_cube(A2)
            ym_a2 = np.array([ptoi(poly_mod(y, A2)) for y in y_polys], dtype=np.int64)
            y1_buck = np.array([[ptoi(poly_add(y0, poly_mul(A2, y1))) for y1 in y0_polys] for y0 in y0_polys], dtype=np.int64)
            U_star = np.empty((ny0, ny0), dtype=np.complex128)
            inv_sny0 = 3.0 ** (-0.5 * m)
            for si in range(ny0):
                for y0i in range(ny0):
                    U_star[si, y0i] = inv_sny0 * np.conj(w3_arr[res_inf_coeff(poly_mul(y0_polys[si], y0_polys[y0i]), A2)])
            for a1_i in range(nA1):
                A1 = itop(a1_i)
                if poly_gcd(A1, A2) != (1,):
                    continue
                G = poly_sub(tA23, poly_cube(A1))
                Q = poly_inv_mod(A1, A2)
                assert Q is not None
                facs = factor_sqf_table(G, primes_le8)
                kl_vec = np.ones(ny, dtype=np.int64)
                for fp in facs:
                    if len(fp) - 1 <= 8:
                        oth, _ = poly_divmod(G, fp)
                        ob = poly_inv_mod(oth, fp)
                        assert ob is not None
                        kt = np.array(kl_cache[fp], dtype=np.int64)
                        nf = 3 ** (len(fp) - 1)
                        mul_t = kt[np.array([ptoi(poly_mod(poly_mul(itop(ri), ob), fp)) for ri in range(nf)], dtype=np.int64)]
                        ym_fp = np.array([ptoi(poly_mod(y, fp)) for y in y_polys], dtype=np.int64)
                        kl_vec *= mul_t[ym_fp]
                    else:
                        # Fallback to direct for deg >= 9 at m=3 (only occurs at m=3 deg 9,10 -> handled by exact CPU FFT)
                        P_d = len(fp) - 1
                        R, _ = poly_divmod(G, fp)
                        rb = poly_inv_mod(R, fp)
                        assert rb is not None
                        # Reuse build_kl_cache_cpu? No, compute via kl_y_vec_np
                        N_p = 3 ** P_d
                        N3_p = N_p // 3
                        mulT = np.empty(N_p, dtype=np.int64)
                        p_pos = ptoi(fp[:-1]); p_neg = ptoi(tuple((3 - c) % 3 for c in fp[:-1]))
                        pow3_v = 3 ** np.arange(P_d, dtype=np.int64)
                        r_idx = np.arange(N3_p, dtype=np.int64)
                        mulT[:N3_p] = 3 * r_idx
                        r_trits = np.zeros((N3_p, P_d), dtype=np.int64); tr = 3 * r_idx
                        for i in range(P_d): r_trits[:, i] = tr % 3; tr //= 3
                        pn_t = np.array([(p_neg // (3 ** i)) % 3 for i in range(P_d)], dtype=np.int64)
                        pp_t = np.array([(p_pos // (3 ** i)) % 3 for i in range(P_d)], dtype=np.int64)
                        mulT[N3_p : 2 * N3_p] = ((r_trits + pn_t) % 3) @ pow3_v
                        mulT[2 * N3_p :] = ((r_trits + pp_t) % 3) @ pow3_v
                        sq = np.zeros(N_p, dtype=np.int64); cur = np.zeros(N3_p, dtype=np.int64)
                        for k in range(P_d):
                            pk = 3 ** k; Tk = 1
                            for _ in range(k): Tk = int(mulT[Tk])
                            T2k = Tk
                            for _ in range(k): T2k = int(mulT[T2k])
                            # Use base-3 vector add
                            sr_t = np.empty((pk, P_d), dtype=np.int64); st_v = sq[:pk].copy()
                            tr_t = np.empty((pk, P_d), dtype=np.int64); ct_v = cur[:pk].copy()
                            for i in range(P_d): sr_t[:, i] = st_v % 3; st_v //= 3; tr_t[:, i] = ct_v % 3; ct_v //= 3
                            t2_t = np.array([(T2k // (3 ** i)) % 3 for i in range(P_d)], dtype=np.int64)
                            sq[pk : 2 * pk] = ((sr_t - tr_t + t2_t) % 3) @ pow3_v
                            sq[2 * pk : 3 * pk] = ((sr_t + tr_t + t2_t) % 3) @ pow3_v
                            if k + 1 < P_d:
                                t1 = int(mulT[T2k])
                                t1_t = np.array([(t1 // (3 ** i)) % 3 for i in range(P_d)], dtype=np.int64)
                                bv = mulT[cur[:pk]]
                                b_t = np.empty((pk, P_d), dtype=np.int64); bt = bv.copy()
                                for i in range(P_d): b_t[:, i] = bt % 3; bt //= 3
                                cur[:pk] = bv
                                cur[pk : 2 * pk] = ((b_t + t1_t) % 3) @ pow3_v
                                cur[2 * pk : 3 * pk] = ((b_t + 2 * t1_t) % 3) @ pow3_v
                        chi = np.full(N_p, -1, dtype=np.int64); chi[0] = 0; chi[sq[1:]] = 1
                        cpoly = ptoi(rb); basis_w = np.zeros((P_d, 2 * m), dtype=np.int64)
                        for k in range(P_d):
                            z = cpoly
                            for i in range(2 * m):
                                basis_w[k, i] = (3 - ((z // N3_p) % 3)) % 3
                                z = int(mulT[z])
                            cpoly = int(mulT[cpoly])
                        z_t = np.empty((N_p, P_d), dtype=np.int64); tz = np.arange(N_p, dtype=np.int64)
                        for i in range(P_d): z_t[:, i] = tz % 3; tz //= 3
                        proj_y = ((z_t @ basis_w) % 3) @ (3 ** np.arange(2 * m, dtype=np.int64))
                        c0 = sq % 3
                        bins = np.bincount(proj_y, weights=chi[sq - c0 + ((c0 - 1) % 3)], minlength=ny).astype(np.complex128)
                        for st in range(2 * m):
                            step = 3 ** st; bv = bins.reshape(-1, 3, step)
                            x0, x1, x2 = bv[:, 0, :], bv[:, 1, :], bv[:, 2, :]
                            bins = np.stack([x0 + x1 + x2, x0 + x1 * w3_arr[1] + x2 * w3_arr[2], x0 + x1 * w3_arr[2] + x2 * w3_arr[1]], axis=1).reshape(ny)
                        kl_vec *= np.rint(bins.real).astype(np.int64)

                ph = np.array([w3_arr[res_inf_coeff(poly_mul(y0_polys[ri], Q), A2)] for ri in range(ny0)], dtype=np.complex128)
                v = ph[ym_a2[pair_y]] * kl_vec[pair_y]
                rr = np.empty(ny, dtype=np.float64)
                rr[0] = float(kl_vec[0])
                rr[1::2] = s2 * v.real
                rr[2::2] = -s2 * v.imag
                rows.append(rr)
                s_tot += round((float(kl_vec[0]) + 2.0 * float(v.real.sum())) / ny)
                moments[0] += float(kl_vec[0] ** 2) + 2.0 * float((kl_vec[pair_y] ** 2).sum())
                moments[1] += float(kl_vec[0] ** 4) + 2.0 * float((kl_vec[pair_y] ** 4).sum())
                moments[2] += float(kl_vec[0] ** 6) + 2.0 * float((kl_vec[pair_y] ** 6).sum())
                w_col = ph * (kl_vec[y1_buck].sum(axis=1) * (3.0 ** (-m)))
                T_avg[:, a1_i] += np.rint((U_star @ w_col).real * inv_sny0)

        M = np.stack(rows, axis=0)
        G = M.T @ M
        evals = np.linalg.eigvalsh(G)
        op = math.sqrt(max(0.0, float(evals[-1])))
        tr3 = float((evals ** 3).sum())
        nr = M.shape[0]
        sig2, m4, m6 = [x / (nr * ny) for x in moments]
        mp_edge = math.sqrt(sig2) * (math.sqrt(nr) + math.sqrt(ny))
        tr2_mp = mp_tr2(sig2, m4, nr, ny)
        tr3_mp = mp_tr3(sig2, m4, m6, nr, ny)
        evals_Ta = np.linalg.eigvalsh(T_avg @ T_avg.T)
        tr2_Ta = float((evals_Ta ** 2).sum())
        cs_Ta_k2 = math.sqrt(3.0) * (3.0 ** (m / 2.0)) * (tr2_Ta ** 0.25)
        cp = CHECKPOINTS[m]
        assert s_tot == cp["ALL_sum"]
        if m == 3:
            assert abs(math.sqrt(2.0) * op - cp["ALL_cs_op"]) / cp["ALL_cs_op"] < 1e-3
            assert abs(tr3 / tr3_mp - cp["ALL_tr3_mp"]) < 2e-3
            assert abs(math.log(tr2_Ta, 3) - cp["Ta_log3_tr2"]) < 2e-3
        print(f"  [NumPy CPU m={m}] ({time.perf_counter()-t0:.2f}s) sum={s_tot}, ||M||op={op:.2f}, "
              f"op/MP={op/mp_edge:.4f}, Tr2/MP={(evals**2).sum()/tr2_mp:.4f}, Tr3/MP={tr3/tr3_mp:.4f}, "
              f"T_avg CS(k2)={cs_Ta_k2:.1f}")


def kl_y_vec_py(P: Poly, rb: Poly, m: int) -> list[int]:
    """Pure-Python fast Kl_2((y*rb)^2; P) for small degree P (used in selftest)."""
    d = len(P) - 1
    N = 3 ** d
    N3 = N // 3
    ny = 3 ** (2 * m)
    mulT = [ptoi(poly_mod((0,) + itop(t), P)) for t in range(N)]
    sq = [0] * N
    cur = [0]
    for k in range(d):
        pk = 3 ** k
        Tk = 1
        for _ in range(k):
            Tk = mulT[Tk]
        T2k = Tk
        for _ in range(k):
            T2k = mulT[T2k]
        p_t2 = itop(T2k)
        for r in range(pk):
            p_sr = itop(sq[r])
            p_tr = itop(cur[r])
            sq[r + pk] = ptoi(poly_add(poly_sub(p_sr, p_tr), p_t2))
            sq[r + 2 * pk] = ptoi(poly_add(poly_add(p_sr, p_tr), p_t2))
        if k + 1 < d:
            t1 = itop(mulT[T2k])
            t2 = tuple((3 - c) % 3 for c in t1)
            nxt = [0] * (3 * pk)
            for r in range(pk):
                bv = itop(mulT[cur[r]])
                nxt[r] = mulT[cur[r]]
                nxt[r + pk] = ptoi(poly_add(bv, t1))
                nxt[r + 2 * pk] = ptoi(poly_add(bv, t2))
            cur = nxt
    chi = [-1] * N
    chi[0] = 0
    for s in range(1, N):
        chi[sq[s]] = 1
    cpoly = ptoi(rb)
    basis_w: list[int] = []
    for _ in range(d):
        z = cpoly
        w_idx = 0
        p3 = 1
        for _i in range(2 * m):
            top = (z // N3) % 3
            w_idx += ((3 - top) % 3) * p3
            p3 *= 3
            z = mulT[z]
        basis_w.append(w_idx)
        cpoly = mulT[cpoly]
    proj = [0] * N
    for k in range(d):
        pk = 3 ** k
        w1 = itop(basis_w[k])
        w2 = poly_add(w1, w1)
        for r in range(pk):
            pr = itop(proj[r])
            proj[r + pk] = ptoi(poly_add(pr, w1))
            proj[r + 2 * pk] = ptoi(poly_add(pr, w2))
    bins = [0] * ny
    for t in range(N):
        s = sq[t]
        c0 = s % 3
        bins[proj[t]] += chi[s - c0 + ((c0 - 1) % 3)]
    arr = [complex(v, 0.0) for v in bins]
    step = 1
    for _ in range(2 * m):
        stride = step * 3
        nxt_a = [0j] * ny
        for base in range(0, ny, stride):
            for i in range(step):
                x0, x1, x2 = arr[base + i], arr[base + i + step], arr[base + i + 2 * step]
                nxt_a[base + i] = x0 + x1 + x2
                nxt_a[base + i + step] = x0 + x1 * W3 + x2 * (W3 * W3)
                nxt_a[base + i + 2 * step] = x0 + x1 * (W3 * W3) + x2 * W3
        arr = nxt_a
        step = stride
    assert max(abs(v.imag) for v in arr) < 1e-6
    return [round(v.real) for v in arr]


def cpu_selftest_m1_m2(sieve: FastF3Sieve, kl_cache: dict[Poly, list[int]]) -> None:
    """Fast pure-Python exact verification on m=1 (18x9) and m=2 (162x81) against CHECKPOINTS."""
    primes_le6 = [sieve.polys[i] for d in range(1, 7)
                  for i in range(sieve.q_pows[d], 2 * sieve.q_pows[d]) if sieve.is_irr[i]]
    direct_checks = 0
    for m in (1, 2):
        ny = 3 ** (2 * m)
        ny0 = 3 ** m
        y_polys = [itop(i) for i in range(ny)]
        s_tot = 0
        for a2_i in range(ny0):
            A2 = itop(ny0 + a2_i)
            tA23 = (0,) + poly_cube(A2)
            for a1_i in range(3 ** (m + 1)):
                A1 = itop(a1_i)
                if poly_gcd(A1, A2) != (1,):
                    continue
                G = poly_sub(tA23, poly_cube(A1))
                Q = poly_inv_mod(A1, A2)
                assert Q is not None
                facs = factor_sqf_table(G, primes_le6)
                if max(len(P) - 1 for P in facs) <= 6:
                    kl_vec = [1] * ny
                    for fp in facs:
                        oth, _ = poly_divmod(G, fp)
                        ob = poly_inv_mod(oth, fp)
                        assert ob is not None
                        kt = kl_cache[fp]
                        for yi in range(ny):
                            kl_vec[yi] *= kt[ptoi(poly_mod(poly_mul(y_polys[yi], ob), fp))]
                else:
                    P = max(facs, key=len)
                    kl_vec = kl_y_vec_py(P, (1,), m)
                    if direct_checks < 6:
                        for yi in (0, 1, 7, 40):
                            assert kl_vec[yi] == kl_res_direct(poly_mod(poly_mul(y_polys[yi], y_polys[yi]), G), G)
                            direct_checks += 1
                ph_tbl = [W3 ** res_inf_coeff(poly_mul(itop(ri), Q), A2) for ri in range(ny0)]
                row_s = sum(ph_tbl[ptoi(poly_mod(y_polys[yi], A2))] * kl_vec[yi] for yi in range(ny))
                assert abs(row_s.imag) < 1e-6
                s_tot += round(row_s.real / ny)
        assert s_tot == CHECKPOINTS[m]["ALL_sum"], (m, s_tot)
    print(f"[SELFTEST PASS] Pure-Python m=1 (sum=21), m=2 (sum=132), & {direct_checks} direct Kl_2 checks verified (0 mismatches).")


def run_cpu_exp28_fallback(max_m: int) -> bool:
    """If running locally alongside exp28_q3_multicore_m4_mglob_and_colab_pack.py with gcc, invoke it."""
    exp28_path = Path(__file__).with_name("exp28_q3_multicore_m4_mglob_and_colab_pack.py")
    if exp28_path.exists() and shutil.which("gcc") and max_m <= 4:
        print(f"[CPU-ACCEL] No CUDA GPU active; delegating exact m=1..{max_m} to local C/OpenMP exp28 engine...")
        res = subprocess.run([sys.executable, "-B", "-I", str(exp28_path)], check=False)
        return res.returncode == 0
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab GPU q=3 M_glob & W_avg/T_avg Accelerator (m=1..5)")
    parser.add_argument("--max-m", type=int, default=5, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--selftest-only", action="store_true")
    args = parser.parse_args()

    print("Odd-q Compact-Box Lab -- Colab GPU / CPU Sweep for q=3 M_glob & W_avg/T_avg")
    sieve = FastF3Sieve(8)
    ext = try_load_cuda_extension()
    has_cupy = (ext is None) and try_detect_cupy()

    if ext is None and not has_cupy:
        if args.selftest_only and np is None:
            primes_le6 = [sieve.polys[i] for d in range(1, 7)
                          for i in range(sieve.q_pows[d], 2 * sieve.q_pows[d]) if sieve.is_irr[i]]
            kl_cache_6 = build_kl_cache_cpu(primes_le6)
            print(f"[INIT] Sieve(deg<=8) & kl_cache({len(primes_le6)} primes deg<=6) built cleanly.")
            cpu_selftest_m1_m2(sieve, kl_cache_6)
            print("[SELFTEST-ONLY] CPU self-tests passed cleanly. EXIT=0")
            return
        if run_cpu_exp28_fallback(args.max_m):
            return
        if np is not None:
            primes_le8 = [sieve.polys[i] for d in range(1, 9)
                          for i in range(sieve.q_pows[d], 2 * sieve.q_pows[d]) if sieve.is_irr[i]]
            kl_cache = build_kl_cache_cpu(primes_le8)
            print(f"[INIT] Sieve(deg<=8) & kl_cache({len(primes_le8)} primes) built cleanly.")
            cpu_selftest_m1_m2(sieve, kl_cache)
            if args.selftest_only:
                print("[SELFTEST-ONLY] NumPy CPU self-tests passed cleanly. EXIT=0")
                return
            print("[CPU-NUMPY] Running vectorized NumPy CPU fallback for m=1..3 (use Colab GPU or gcc C/OpenMP for m=4,5)...")
            run_numpy_cpu_m1_to_m3(args.max_m, sieve, kl_cache)
            return
        primes_le6 = [sieve.polys[i] for d in range(1, 7)
                      for i in range(sieve.q_pows[d], 2 * sieve.q_pows[d]) if sieve.is_irr[i]]
        kl_cache_6 = build_kl_cache_cpu(primes_le6)
        cpu_selftest_m1_m2(sieve, kl_cache_6)
        print("[INFO] CUDA GPU (PyTorch/CuPy) and NumPy/gcc not available on this host. Run on Google Colab GPU for m=4,5.")
        return

    if ext is None and has_cupy:
        print("[INFO] CuPy GPU detected without PyTorch CUDA; please run with PyTorch CUDA enabled (standard on Google Colab).")
        return

    primes_le8 = [sieve.polys[i] for d in range(1, 9)
                  for i in range(sieve.q_pows[d], 2 * sieve.q_pows[d]) if sieve.is_irr[i]]
    kl_cache = build_kl_cache_cpu(primes_le8)
    print(f"[INIT] Sieve(deg<=8) & kl_cache({len(primes_le8)} primes) built cleanly.")
    cpu_selftest_m1_m2(sieve, kl_cache)

    print(f"[GPU] CUDA Device: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.mem_get_info()[1] / 1024**3:.1f} GB")
    m_lim = 3 if args.selftest_only else args.max_m
    results: dict[int, dict[str, Any]] = {}
    for m in range(1, m_lim + 1):
        print(f"\n--- Running GPU m = {m} (n = {3*m+2}) ---")
        res = gpu_run_m(m, ext, sieve, kl_cache)
        results[m] = res
        if res["mode"] == "full_gpu":
            r = res["mglob"]["ALL"]
            wt = res["wt"]
            print(f"  m={m} ({res['elapsed_s']:.2f}s): sum={res['primal_sum']} | "
                  f"||M||op={r['op']:.2f} (CS/3^3m={r['cs_op_3_3m']:.4f}, op/MP={r['op_over_mp']:.4f}, gap12={r['gap12']:.3f}) | "
                  f"Tr2/MP={r['tr2_over_mp']:.4f} | Tr3={r['tr3']:.4e} (Tr3/MP={r['tr3_over_mp']:.4f}, CS_Tr3/3^3m={r['cs_tr3_3_3m']:.4f})")
            print(f"    T_avg: sv1/MP={wt['Ta_sv1_mp']:.4f}, log3(Tr2)={math.log(wt['Ta_tr2'],3):.3f}, CS(k2)={wt['cs_Ta_k2']:.1f} | "
                  f"W_avg sv1/MP={wt['Wa_sv1_mp']:.4f}")
        else:
            wt = res["wt"]
            print(f"  m={m} W_avg/T_avg ({res['elapsed_s']:.2f}s): T_avg sv1/MP={wt['Ta_sv1_mp']:.4f}, "
                  f"log3(Tr2)={math.log(wt['Ta_tr2'],3):.3f}, CS(k2)={wt['cs_Ta_k2']:.1f}")

    # Verify m = 1..3 (and m = 4 if present) checkpoints
    for m_chk, cp in CHECKPOINTS.items():
        if m_chk not in results or results[m_chk]["mode"] != "full_gpu":
            continue
        rm = results[m_chk]
        assert rm["primal_sum"] == cp["ALL_sum"], (m_chk, rm["primal_sum"], cp["ALL_sum"])
        if m_chk >= 3:
            ra = rm["mglob"]["ALL"]
            wt = rm["wt"]
            assert abs(math.sqrt(2.0) * ra["op"] - cp["ALL_cs_op"]) / cp["ALL_cs_op"] < 1e-3
            assert abs(ra["tr3"] - cp["ALL_tr3"]) / cp["ALL_tr3"] < 1e-3
            assert abs(ra["tr3_over_mp"] - cp["ALL_tr3_mp"]) < 2e-3
            assert abs(math.log(wt["Ta_tr2"], 3) - cp["Ta_log3_tr2"]) < 3e-3
            assert abs(wt["cs_Ta_k2"] - cp["Ta_cs_k2"]) / cp["Ta_cs_k2"] < 2e-3
            if "R1_tr3_mp" in cp:
                assert abs(rm["mglob"]["R=1"]["tr3_over_mp"] - cp["R1_tr3_mp"]) < 5e-3
            if "PieceA_tr3_mp" in cp:
                assert abs(rm["mglob"]["PieceA"]["tr3_over_mp"] - cp["PieceA_tr3_mp"]) < 5e-3
            if "PieceB_tr3_mp" in cp:
                assert abs(rm["mglob"]["PieceB"]["tr3_over_mp"] - cp["PieceB_tr3_mp"]) < 5e-3

    # Print incremental slopes across computed m
    full_ms = sorted(m_k for m_k, r in results.items() if r["mode"] == "full_gpu")
    for m_a, m_b in zip(full_ms, full_ms[1:]):
        op_a, op_b = results[m_a]["mglob"]["ALL"]["op"], results[m_b]["mglob"]["ALL"]["op"]
        t_a, t_b = results[m_a]["mglob"]["ALL"]["tr3_root6"], results[m_b]["mglob"]["ALL"]["tr3_root6"]
        print(f"  Slope {m_a}->{m_b}: ||M||_op={math.log(op_b/op_a, 3):.4f} (MP=2.5000), "
              f"(Tr3)^1/6={math.log(t_b/t_a, 3):.4f} (17/6=2.8333)")

    print("\n[CHECKPOINT PASS] All GPU results verified against exact checkpoints (0 mismatches). EXIT=0")


if __name__ == "__main__":
    main()
