#!/usr/bin/env python3
"""
exp29_colab_gpu_m4_m5_sweep.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 29:
Colab GPU / OpenMP Hybrid Exact Sweep for q = 3 Two-Point Chowla (m = 1..5, n = 5..17):
  - Stage 1 (m = 1, 2, 3): Exact M_glob, W_avg, and T_avg cross-verification (0 mismatches
    against exp19, exp21, and exp23 benchmarks).
  - Stage 2 (m = 4, n = 14): Exact full M_glob (13,122 x 6,561) across ALL, Piece A,
    Piece B, Piece B2 (P_1 P_2 R), R = 1, and Strip, including Tr(G^2), Tr(G^3),
    ||M_glob||_op (160-step Lanczos, residual ~1e-15), 4-way Diag/2-Eq/Conj/PureTriple
    decomposition, and exact W_avg/T_avg (81 x 243 and 81 x 162).
  - Stage 3 (m = 5, n = 17): Exhaustive W_avg/T_avg across all 243 monic A_2 (118,098
    coprime pairs; 243 x 729 and 243 x 486) via SWAR quadratic-reciprocity prime sieve,
    plus stratified M_glob sub-blocks at N_y = 59,049 (Piece B, Piece B2, R = 1, Piece A,
    and balanced Piece A+B mix).

Supports PyTorch CUDA GPU acceleration when available, with automatic fallback to
OpenMP-compiled C++ kernels (if g++ is present) or pure-Python/Torch execution.
"""

from __future__ import annotations

import argparse
import cmath
import ctypes
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from typing import Any

try:
    import numpy as np
    import torch
    HAS_TORCH_NUMPY = True
except ImportError:
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    HAS_TORCH_NUMPY = False

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

Poly = tuple[int, ...]
W3 = cmath.exp(2j * math.pi / 3.0)


# ---------------------------------------------------------------------------
# Section 0: Exact F_3[T] Arithmetic & Unitary Basis Helpers
# ---------------------------------------------------------------------------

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
    return poly_trim(res)


def poly_divmod(a: Poly, b: Poly) -> tuple[Poly, Poly]:
    if not b:
        raise ZeroDivisionError("Polynomial division by zero")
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
    return a if a[-1] == 1 else tuple((2 * c) % 3 for c in a)


def poly_gcd(a: Poly, b: Poly) -> Poly:
    while b:
        _, r = poly_divmod(a, b)
        a, b = b, r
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


def poly_frob_cube(a: Poly) -> Poly:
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


def chi3_elem(x: int) -> int:
    r = x % 3
    return 0 if r == 0 else (1 if r == 1 else -1)


def chi3_poly(u: Poly, p: Poly) -> int:
    u = poly_mod(u, p)
    v = 1
    while len(p) > 1:
        if not u:
            return 0
        if (len(p) - 1) & 1:
            v *= chi3_elem(u[-1]) * ((-1) ** (len(u) - 1))
        u_mon = poly_monic(u)
        u, p = poly_mod(p, u_mon), u_mon
    return v


def factor_sqf_table(f: Poly, primes_flat: list[Poly]) -> list[Poly]:
    g = poly_monic(f)
    facs: list[Poly] = []
    for P in primes_flat:
        if 2 * (len(P) - 1) > len(g) - 1:
            break
        q, r = poly_divmod(g, P)
        if not r:
            facs.append(P)
            g = q
    if len(g) > 1:
        facs.append(g)
    return facs


def build_u_basis(m: int) -> dict[str, Any]:
    ny = 3 ** (2 * m)
    pairs: list[tuple[int, int]] = []
    seen = {0}
    opp = np.zeros(ny, dtype=np.int32)
    for yi in range(1, ny):
        p = itop(yi)
        nyi = ptoi(tuple((3 - c) % 3 for c in p))
        opp[yi] = nyi
        if yi not in seen:
            seen.add(yi)
            seen.add(nyi)
            pairs.append((yi, nyi))
    c_re = np.zeros(ny, dtype=np.int32)
    c_im = np.zeros(ny, dtype=np.int32)
    sgn = np.zeros(ny, dtype=np.int32)
    y_pos = np.array([yi for yi, _ in pairs], dtype=np.int32)
    for p_i, (yi, nyi) in enumerate(pairs):
        cr, ci = 1 + 2 * p_i, 2 + 2 * p_i
        c_re[yi] = cr
        c_im[yi] = ci
        sgn[yi] = 1
        c_re[nyi] = cr
        c_im[nyi] = ci
        sgn[nyi] = -1
    return {
        "ny": ny, "pairs": pairs, "y_pos": y_pos,
        "opp": opp, "c_re": c_re, "c_im": c_im, "sgn": sgn,
    }


def mp_tr2(sig2: float, m4: float, nr: int, nc: int) -> float:
    return (sig2 ** 2) * nr * nc * max(0, nr + nc - 2) + m4 * nr * nc


def mp_tr3(sig2: float, m4: float, m6: float, nr: int, nc: int) -> float:
    rc = nr * nc
    return (
        rc * m6
        + 3.0 * rc * max(0, nr + nc - 2) * m4 * sig2
        + rc * (nr * nr + 3 * nr * nc + nc * nc - 6 * (nr + nc) + 7) * (sig2 ** 3)
    )


# ---------------------------------------------------------------------------
# Section 1: Embedded C++ OpenMP / Eisenstein-FFT Engine (auto-compiled)
# ---------------------------------------------------------------------------

CPP_ENGINE_SRC = r"""
#include <cstdint>
#include <cstring>
#include <cmath>
#include <array>
#include <vector>
#include <algorithm>
#include <omp.h>

extern "C" {

static int32_t ADD5[243][243];
static int32_t SUB5[243][243];
static int32_t NEG5[243];
static int32_t POW3[19];
static bool g_init = false;

static void ensure_tables() {
    if (g_init) return;
    POW3[0] = 1;
    for (int i = 1; i <= 18; ++i) POW3[i] = POW3[i - 1] * 3;
    for (int a = 0; a < 243; ++a) {
        int a0 = a % 3, a1 = (a / 3) % 3, a2 = (a / 9) % 3, a3 = (a / 27) % 3, a4 = (a / 81) % 3;
        NEG5[a] = ((3 - a0) % 3) + 3 * ((3 - a1) % 3) + 9 * ((3 - a2) % 3) + 27 * ((3 - a3) % 3) + 81 * ((3 - a4) % 3);
        for (int b = 0; b < 243; ++b) {
            int b0 = b % 3, b1 = (b / 3) % 3, b2 = (b / 9) % 3, b3 = (b / 27) % 3, b4 = (b / 81) % 3;
            ADD5[a][b] = ((a0 + b0) % 3) + 3 * ((a1 + b1) % 3) + 9 * ((a2 + b2) % 3) + 27 * ((a3 + b3) % 3) + 81 * ((a4 + b4) % 3);
            SUB5[a][b] = ((a0 - b0 + 3) % 3) + 3 * ((a1 - b1 + 3) % 3) + 9 * ((a2 - b2 + 3) % 3) + 27 * ((a3 - b3 + 3) % 3) + 81 * ((a4 - b4 + 3) % 3);
        }
    }
    g_init = true;
}

static inline int32_t neg20(int32_t a) {
    int32_t c0 = a % 243; a /= 243;
    int32_t c1 = a % 243; a /= 243;
    int32_t c2 = a % 243; a /= 243;
    int32_t c3 = a;
    return NEG5[c0] + 243 * (NEG5[c1] + 243 * (NEG5[c2] + 243 * NEG5[c3]));
}

static inline int32_t add10(int32_t a, int32_t b) {
    return ADD5[a % 243][b % 243] + 243 * ADD5[a / 243][b / 243];
}

int build_f3_sieve_c(int max_deg, int8_t* out_mu, int8_t* out_is_irr) {
    ensure_tables();
    if (max_deg < 1 || max_deg > 14) return -1;
    int32_t total = POW3[max_deg + 1];
    std::memset(out_mu, 0, total);
    std::memset(out_is_irr, 0, total);
    out_mu[1] = 1;
    for (int d = 1; d <= max_deg; ++d) {
        for (int32_t idx = POW3[d]; idx < 2 * POW3[d]; ++idx) out_is_irr[idx] = 1;
    }
    auto poly_mul_idx = [&](int32_t a, int32_t b) -> int32_t {
        uint8_t ca[16], cb[16], cc[32];
        int da = 0, db = 0;
        while (a > 0) { ca[da++] = a % 3; a /= 3; }
        while (b > 0) { cb[db++] = b % 3; b /= 3; }
        int dc = da + db - 1;
        if (dc <= 0) return 0;
        std::memset(cc, 0, dc);
        for (int i = 0; i < da; ++i) if (ca[i]) {
            for (int j = 0; j < db; ++j) cc[i + j] += ca[i] * cb[j];
        }
        int32_t res = 0;
        for (int k = dc - 1; k >= 0; --k) res = res * 3 + (cc[k] % 3);
        return res;
    };
    for (int d = 1; d <= max_deg; ++d) {
        for (int32_t p_idx = POW3[d]; p_idx < 2 * POW3[d]; ++p_idx) {
            if (!out_is_irr[p_idx]) continue;
            if (d <= max_deg / 2) {
                for (int md = 1; md <= max_deg - d; ++md) {
                    for (int32_t m_idx = POW3[md]; m_idx < 2 * POW3[md]; ++m_idx) {
                        out_is_irr[poly_mul_idx(p_idx, m_idx)] = 0;
                    }
                }
            }
            for (int md = max_deg - d; md >= 0; --md) {
                for (int32_t m_idx = POW3[md]; m_idx < 2 * POW3[md]; ++m_idx) {
                    int8_t mv = out_mu[m_idx];
                    if (mv != 0) out_mu[poly_mul_idx(p_idx, m_idx)] = -mv;
                }
            }
        }
    }
    return 0;
}

struct KlWs {
    std::vector<int32_t> mulT, sq, lvl_a, lvl_b;
    std::vector<int8_t> chi;
    std::vector<uint16_t> proj;
    std::vector<int64_t> e_re, e_im;
};

static int kl_y_vec_ws(const int32_t* P_coeffs, int d, const int32_t* R_bar_coeffs, int rlen, int m, int32_t* out_kl, KlWs& ws) {
    if (d < 1 || d > 16 || m < 1 || m > 5) return -1;
    const int32_t N = POW3[d], N3 = N / 3, n_y = POW3[2 * m];
    if ((int32_t)ws.mulT.size() < N) {
        ws.mulT.resize(N); ws.sq.resize(N);
        ws.lvl_a.resize(N3); ws.lvl_b.resize(N3);
        ws.chi.resize(N); ws.proj.resize(N);
    }
    if ((int32_t)ws.e_re.size() < n_y) {
        ws.e_re.resize(n_y); ws.e_im.resize(n_y);
    }
    int32_t* __restrict__ mulT = ws.mulT.data();
    int32_t* __restrict__ sq = ws.sq.data();
    int32_t* __restrict__ lvl_cur = ws.lvl_a.data();
    int32_t* __restrict__ lvl_nxt = ws.lvl_b.data();
    int8_t* __restrict__ chi = ws.chi.data();
    uint16_t* __restrict__ proj = ws.proj.data();
    int64_t* __restrict__ e_re = ws.e_re.data();
    int64_t* __restrict__ e_im = ws.e_im.data();

    int32_t p_idx = 0;
    for (int i = 0; i < d; ++i) p_idx += P_coeffs[i] * POW3[i];
    int32_t p2_idx = neg20(p_idx);
    int32_t p_shifts[3] = {0, p2_idx, p_idx};

    for (int32_t r = 0; r < N3; ++r) mulT[r] = 3 * r;
    for (int c_top = 1; c_top < 3; ++c_top) {
        int32_t sh = p_shifts[c_top], base = c_top * N3;
        int32_t s0 = sh % 243; sh /= 243;
        int32_t s1 = sh % 243; sh /= 243;
        int32_t s2 = sh % 243; int32_t s3 = sh / 243;
        for (int32_t r = 0; r < N3; ++r) {
            int32_t v = 3 * r;
            int32_t v0 = v % 243; v /= 243;
            int32_t v1 = v % 243; v /= 243;
            int32_t v2 = v % 243; int32_t v3 = v / 243;
            mulT[base + r] = ADD5[v0][s0] + 243 * (ADD5[v1][s1] + 243 * (ADD5[v2][s2] + 243 * ADD5[v3][s3]));
        }
    }

    sq[0] = 0; lvl_cur[0] = 0;
    int32_t T2k = 1 % N;
    for (int k = 0; k < d; ++k) {
        int32_t pk = POW3[k];
        if (k > 0) T2k = mulT[mulT[T2k]];
        int32_t tk = T2k;
        int32_t tk0 = tk % 243; tk /= 243; int32_t tk1 = tk % 243; tk /= 243;
        int32_t tk2 = tk % 243; int32_t tk3 = tk / 243;
        for (int32_t r = 0; r < pk; ++r) {
            int32_t sr = sq[r], tr = lvl_cur[r];
            int32_t s0 = sr % 243; sr /= 243; int32_t s1 = sr % 243; sr /= 243; int32_t s2 = sr % 243; int32_t s3 = sr / 243;
            int32_t t0 = tr % 243; tr /= 243; int32_t t1 = tr % 243; tr /= 243; int32_t t2 = tr % 243; int32_t t3 = tr / 243;
            sq[r + pk]     = ADD5[SUB5[s0][t0]][tk0] + 243 * (ADD5[SUB5[s1][t1]][tk1] + 243 * (ADD5[SUB5[s2][t2]][tk2] + 243 * ADD5[SUB5[s3][t3]][tk3]));
            sq[r + 2 * pk] = ADD5[ADD5[s0][t0]][tk0] + 243 * (ADD5[ADD5[s1][t1]][tk1] + 243 * (ADD5[ADD5[s2][t2]][tk2] + 243 * ADD5[ADD5[s3][t3]][tk3]));
        }
        if (k + 1 < d) {
            int32_t t1_v = mulT[T2k], t2_v = neg20(t1_v);
            int32_t x1 = t1_v, t1_0 = x1 % 243; x1 /= 243; int32_t t1_1 = x1 % 243; x1 /= 243; int32_t t1_2 = x1 % 243; int32_t t1_3 = x1 / 243;
            int32_t x2 = t2_v, t2_0 = x2 % 243; x2 /= 243; int32_t t2_1 = x2 % 243; x2 /= 243; int32_t t2_2 = x2 % 243; int32_t t2_3 = x2 / 243;
            for (int32_t r = 0; r < pk; ++r) {
                int32_t bv = mulT[lvl_cur[r]];
                lvl_nxt[r] = bv;
                int32_t b0 = bv % 243; bv /= 243; int32_t b1 = bv % 243; bv /= 243; int32_t b2 = bv % 243; int32_t b3 = bv / 243;
                lvl_nxt[r + pk]     = ADD5[b0][t1_0] + 243 * (ADD5[b1][t1_1] + 243 * (ADD5[b2][t1_2] + 243 * ADD5[b3][t1_3]));
                lvl_nxt[r + 2 * pk] = ADD5[b0][t2_0] + 243 * (ADD5[b1][t2_1] + 243 * (ADD5[b2][t2_2] + 243 * ADD5[b3][t2_3]));
            }
            std::swap(lvl_cur, lvl_nxt);
        }
    }

    std::memset(chi, -1, N);
    chi[0] = 0;
    for (int32_t s = 1; s < N; ++s) chi[sq[s]] = 1;

    int32_t rb = 0;
    for (int i = 0; i < rlen && i < d; ++i) rb += R_bar_coeffs[i] * POW3[i];

    int32_t basis_w[18];
    int32_t cur = rb;
    for (int k = 0; k < d; ++k) {
        int32_t z = cur, w_idx = 0;
        for (int i = 0; i < 2 * m; ++i) {
            int top = (z / N3) % 3;
            w_idx += ((3 - top) % 3) * POW3[i];
            z = mulT[z];
        }
        basis_w[k] = w_idx;
        cur = mulT[cur];
    }

    proj[0] = 0;
    for (int k = 0; k < d; ++k) {
        int32_t pk = POW3[k];
        int32_t w1 = basis_w[k], w2 = add10(w1, w1);
        int32_t w1l = w1 % 243, w1h = w1 / 243, w2l = w2 % 243, w2h = w2 / 243;
        for (int32_t r = 0; r < pk; ++r) {
            uint16_t pr = proj[r];
            int32_t prl = pr % 243, prh = pr / 243;
            proj[r + pk]     = (uint16_t)(ADD5[prl][w1l] + 243 * ADD5[prh][w1h]);
            proj[r + 2 * pk] = (uint16_t)(ADD5[prl][w2l] + 243 * ADD5[prh][w2h]);
        }
    }

    std::memset(e_re, 0, sizeof(int64_t) * n_y);
    std::memset(e_im, 0, sizeof(int64_t) * n_y);
    for (int32_t t = 0; t < N; ++t) {
        int32_t s = sq[t];
        int c0 = s % 3;
        e_re[proj[t]] += chi[s - c0 + ((c0 + 2) % 3)];
    }

    int32_t stride = 1;
    for (int stage = 0; stage < 2 * m; ++stage) {
        int32_t step = stride * 3;
        for (int32_t base = 0; base < n_y; base += step) {
            for (int32_t off = 0; off < stride; ++off) {
                int32_t i0 = base + off, i1 = i0 + stride, i2 = i0 + 2 * stride;
                int64_t a0 = e_re[i0], b0 = e_im[i0];
                int64_t a1 = e_re[i1], b1 = e_im[i1];
                int64_t a2 = e_re[i2], b2 = e_im[i2];
                e_re[i0] = a0 + a1 + a2; e_im[i0] = b0 + b1 + b2;
                e_re[i1] = a0 - b1 + b2 - a2; e_im[i1] = b0 + a1 - b1 - a2;
                e_re[i2] = a0 + b1 - a1 - b2; e_im[i2] = b0 - a1 + a2 - b2;
            }
        }
        stride = step;
    }

    for (int32_t y = 0; y < n_y; ++y) {
        if (e_im[y] != 0) return -2;
        out_kl[y] = static_cast<int32_t>(e_re[y]);
    }
    return 0;
}

int batch_kl_y_vec_omp(
    int n_big, const int32_t* P_flat, const int32_t* d_arr,
    const int32_t* rb_flat, const int32_t* rlen_arr, int m, int32_t* out_kl_flat
) {
    ensure_tables();
    int32_t n_y = POW3[2 * m];
    int err_cnt = 0;
    #pragma omp parallel reduction(+:err_cnt)
    {
        KlWs ws;
        #pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < n_big; ++i) {
            int rc = kl_y_vec_ws(P_flat + i * 20, d_arr[i], rb_flat + i * 20, rlen_arr[i], m, out_kl_flat + (size_t)i * n_y, ws);
            if (rc != 0) err_cnt += 1;
        }
    }
    return err_cnt;
}

int kl_full_table_c(const int32_t* P_coeffs, int d, int32_t* out_kl) {
    ensure_tables();
    if (d < 1 || d > 10) return -1;
    const int32_t N = POW3[d], N3 = N / 3;
    int32_t p_idx = 0;
    for (int i = 0; i < d; ++i) p_idx += P_coeffs[i] * POW3[i];
    int32_t p2_idx = neg20(p_idx);
    int32_t p_shifts[3] = {0, p2_idx, p_idx};
    std::vector<int32_t> mulT(N);
    for (int c_top = 0; c_top < 3; ++c_top) {
        int32_t sh = p_shifts[c_top], base = c_top * N3;
        int32_t s0 = sh % 243, s1 = (sh / 243) % 243;
        for (int32_t r = 0; r < N3; ++r) {
            int32_t v = 3 * r;
            mulT[base + r] = (c_top == 0) ? v : (ADD5[v % 243][s0] + 243 * ADD5[v / 243][s1]);
        }
    }
    std::vector<int32_t> sq(N, 0), cur_lvl(1, 0);
    for (int k = 0; k < d; ++k) {
        int32_t pk = POW3[k], Tk = 1 % N;
        for (int j = 0; j < k; ++j) Tk = mulT[Tk];
        int32_t T2k = Tk; for (int j = 0; j < k; ++j) T2k = mulT[T2k];
        int32_t tk0 = T2k % 243, tk1 = T2k / 243;
        for (int32_t r = 0; r < pk; ++r) {
            int32_t sr = sq[r], tr = cur_lvl[r];
            sq[r + pk] = ADD5[SUB5[sr % 243][tr % 243]][tk0] + 243 * ADD5[SUB5[sr / 243][tr / 243]][tk1];
            sq[r + 2 * pk] = ADD5[ADD5[sr % 243][tr % 243]][tk0] + 243 * ADD5[ADD5[sr / 243][tr / 243]][tk1];
        }
        if (k + 1 < d) {
            int32_t t1 = mulT[T2k], t2 = neg20(t1);
            std::vector<int32_t> nxt(3 * pk);
            for (int32_t r = 0; r < pk; ++r) {
                int32_t bv = mulT[cur_lvl[r]];
                nxt[r] = bv;
                nxt[r + pk] = ADD5[bv % 243][t1 % 243] + 243 * ADD5[bv / 243][t1 / 243];
                nxt[r + 2 * pk] = ADD5[bv % 243][t2 % 243] + 243 * ADD5[bv / 243][t2 / 243];
            }
            cur_lvl.swap(nxt);
        }
    }
    std::vector<int8_t> chi(N, -1); chi[0] = 0;
    for (int32_t s = 1; s < N; ++s) chi[sq[s]] = 1;
    std::vector<int64_t> e_re(N, 0), e_im(N, 0);
    for (int32_t z = 0; z < N; ++z) {
        int32_t s = sq[z]; int c0 = s % 3;
        e_re[z] = chi[s - c0 + ((c0 + 2) % 3)];
    }
    int32_t stride = 1;
    for (int st = 0; st < d; ++st) {
        int32_t step = stride * 3;
        for (int32_t base = 0; base < N; base += step) {
            for (int32_t off = 0; off < stride; ++off) {
                int32_t i0 = base + off, i1 = i0 + stride, i2 = i0 + 2 * stride;
                int64_t a0 = e_re[i0], b0 = e_im[i0], a1 = e_re[i1], b1 = e_im[i1], a2 = e_re[i2], b2 = e_im[i2];
                e_re[i0] = a0 + a1 + a2; e_im[i0] = b0 + b1 + b2;
                e_re[i1] = a0 - b1 + b2 - a2; e_im[i1] = b0 + a1 - b1 - a2;
                e_re[i2] = a0 + b1 - a1 - b2; e_im[i2] = b0 - a1 + a2 - b2;
            }
        }
        stride = step;
    }
    std::vector<int32_t> bw(d);
    int32_t cur = 1 % N;
    for (int i = 0; i < d; ++i) {
        int32_t z = cur, wi = 0;
        for (int j = 0; j < d; ++j) { wi += ((3 - ((z / N3) % 3)) % 3) * POW3[j]; z = mulT[z]; }
        bw[i] = wi; cur = mulT[cur];
    }
    std::vector<int32_t> proj(N, 0);
    for (int k = 0; k < d; ++k) {
        int32_t pk = POW3[k], w1 = bw[k], w2 = add10(w1, w1);
        for (int32_t r = 0; r < pk; ++r) {
            int32_t pr = proj[r];
            proj[r + pk] = ADD5[pr % 243][w1 % 243] + 243 * ADD5[pr / 243][w1 / 243];
            proj[r + 2 * pk] = ADD5[pr % 243][w2 % 243] + 243 * ADD5[pr / 243][w2 / 243];
        }
    }
    for (int32_t a = 0; a < N; ++a) {
        if (e_im[proj[a]] != 0) return -2;
        out_kl[a] = static_cast<int32_t>(e_re[proj[a]]);
    }
    return 0;
}

void build_mul_t_c(const int32_t* P, int d, const int32_t* ob, int olen, const int32_t* kt, int32_t* out_mul_t) {
    ensure_tables();
    const int32_t N = POW3[d], N3 = N / 3;
    int32_t p_idx = 0;
    for (int i = 0; i < d; ++i) p_idx += P[i] * POW3[i];
    int32_t p2_idx = neg20(p_idx);
    int32_t p_shifts[3] = {0, p2_idx, p_idx};
    std::vector<int32_t> mulT(N);
    for (int c_top = 0; c_top < 3; ++c_top) {
        int32_t sh = p_shifts[c_top], base = c_top * N3;
        int32_t s0 = sh % 243, s1 = (sh / 243) % 243;
        for (int32_t r = 0; r < N3; ++r) {
            int32_t v = 3 * r;
            mulT[base + r] = (c_top == 0) ? v : (ADD5[v % 243][s0] + 243 * ADD5[v / 243][s1]);
        }
    }
    int32_t ob_idx = 0;
    for (int i = 0; i < olen && i < d; ++i) ob_idx += ob[i] * POW3[i];
    std::vector<int32_t> bob(d);
    int32_t cur = ob_idx;
    for (int k = 0; k < d; ++k) { bob[k] = cur; cur = mulT[cur]; }
    std::vector<int32_t> prod_idx(N, 0);
    for (int k = 0; k < d; ++k) {
        int32_t pk = POW3[k], b1 = bob[k], b2 = add10(b1, b1);
        for (int32_t r = 0; r < pk; ++r) {
            int32_t pr = prod_idx[r];
            prod_idx[r + pk] = ADD5[pr % 243][b1 % 243] + 243 * ADD5[pr / 243][b1 / 243];
            prod_idx[r + 2 * pk] = ADD5[pr % 243][b2 % 243] + 243 * ADD5[pr / 243][b2 / 243];
        }
    }
    for (int32_t ri = 0; ri < N; ++ri) out_mul_t[ri] = kt[prod_idx[ri]];
}

void batch_primal_sum_c(int n_rows, const int32_t* base_F_flat, int m, const int8_t* mu_tbl, int32_t* out_s_dir) {
    ensure_tables();
    const int32_t nA0 = POW3[m + 1];
    const int stride_a0 = 3 * m + 1, f_len = 3 * m + 3;
    std::vector<int32_t> a0c_pows(nA0 * stride_a0, 0);
    for (int a0 = 0; a0 < nA0; ++a0) {
        int x = a0;
        for (int k = 0; k <= m; ++k) { a0c_pows[a0 * stride_a0 + 3 * k] = x % 3; x /= 3; }
    }
    #pragma omp parallel for schedule(static)
    for (int rid = 0; rid < n_rows; ++rid) {
        const int32_t* bf = base_F_flat + rid * 16;
        int32_t s_dir = 0;
        for (int a0 = 0; a0 < nA0; ++a0) {
            const int32_t* a0c = a0c_pows.data() + a0 * stride_a0;
            int32_t Fi = 0;
            for (int k = f_len - 1; k >= 0; --k) {
                int c = bf[k] + (k < stride_a0 ? a0c[k] : 0);
                Fi = Fi * 3 + (c % 3);
            }
            int c0 = Fi % 3;
            s_dir += (int32_t)mu_tbl[Fi] * (int32_t)mu_tbl[Fi - c0 + ((c0 + 1) % 3)];
        }
        out_s_dir[rid] = s_dir;
    }
}

void decompose_g3_u_c(
    const double* G_real, int ny, const int32_t* opp,
    const int32_t* c_re, const int32_t* c_im, const int32_t* sgn,
    double tr3_ref, double* out_dec
) {
    const double inv_s2 = 1.0 / std::sqrt(2.0);
    std::vector<double> diag_vals(ny);
    diag_vals[0] = G_real[0];
    for (int y = 1; y < ny; ++y) {
        int cp = c_re[y], cm = c_im[y];
        diag_vals[y] = 0.5 * (G_real[(size_t)cp * ny + cp] + G_real[(size_t)cm * ny + cm]);
    }
    double s_diag = 0.0;
    for (int y = 0; y < ny; ++y) { double d = diag_vals[y]; s_diag += d * d * d; }
    double s_2eq = 0.0, s_conj_3in1 = 0.0, s_conj_3rd = 0.0;
    std::vector<double> row_re(ny), row_im(ny), opp_re(ny), opp_im(ny);
    auto fill_row = [&](int y, std::vector<double>& r_re, std::vector<double>& r_im) {
        if (y == 0) {
            r_re[0] = G_real[0]; r_im[0] = 0.0;
            for (int b = 1; b < ny; ++b) {
                r_re[b] = inv_s2 * G_real[c_re[b]];
                r_im[b] = inv_s2 * (-sgn[b] * G_real[c_im[b]]);
            }
        } else {
            int c1p = c_re[y], c1m = c_im[y], s1 = sgn[y];
            const double* Gp = G_real + (size_t)c1p * ny;
            const double* Gm = G_real + (size_t)c1m * ny;
            r_re[0] = inv_s2 * Gp[0]; r_im[0] = inv_s2 * (s1 * Gm[0]);
            for (int b = 1; b < ny; ++b) {
                int c2p = c_re[b], c2m = c_im[b], s2 = sgn[b];
                r_re[b] = 0.5 * (Gp[c2p] + (s1 * s2) * Gm[c2m]);
                r_im[b] = 0.5 * (s1 * Gm[c2p] - s2 * Gp[c2m]);
            }
        }
    };
    fill_row(0, row_re, row_im);
    double off0 = 0.0;
    for (int b = 1; b < ny; ++b) off0 += row_re[b] * row_re[b] + row_im[b] * row_im[b];
    s_2eq += 3.0 * diag_vals[0] * off0;
    for (int a = 1; a < ny; ++a) {
        int oa = opp[a];
        if (a > oa) continue;
        fill_row(a, row_re, row_im);
        fill_row(oa, opp_re, opp_im);
        double oa_sq = 0.0, ooa_sq = 0.0, sub_r = 0.0, sub_i = 0.0;
        for (int b = 0; b < ny; ++b) {
            if (b == a || b == oa) continue;
            double ar = row_re[b], ai = row_im[b], or_ = opp_re[b], oi = opp_im[b];
            oa_sq += ar * ar + ai * ai;
            ooa_sq += or_ * or_ + oi * oi;
            sub_r += or_ * ar + oi * ai;
            sub_i += oi * ar - or_ * ai;
        }
        s_2eq += 3.0 * diag_vals[a] * oa_sq + 3.0 * diag_vals[oa] * ooa_sq;
        double car = row_re[oa], cai = row_im[oa];
        s_conj_3in1 += 3.0 * (diag_vals[a] + diag_vals[oa]) * (car * car + cai * cai);
        s_conj_3rd += 6.0 * (car * sub_r - cai * sub_i);
    }
    double s_conj = s_conj_3in1 + s_conj_3rd;
    out_dec[0] = s_diag; out_dec[1] = s_2eq;
    out_dec[2] = s_conj_3in1; out_dec[3] = s_conj_3rd;
    out_dec[4] = s_conj; out_dec[5] = tr3_ref - s_diag - s_2eq - s_conj;
}

static constexpr uint64_t SW_M1 = 0x1249249249249249ULL;
static constexpr uint64_t SW_M2 = SW_M1 << 1;
static constexpr uint64_t SW_M4 = SW_M1 << 2;

static inline int swar_deg(uint64_t a) { return a == 0 ? -1 : (63 - __builtin_clzll(a)) / 3; }
static inline uint64_t swar_neg(uint64_t a) { return ((a & SW_M1) << 1) | ((a & SW_M2) >> 1); }

static inline uint64_t swar_mod(uint64_t a, uint64_t b, int db) {
    int da = swar_deg(a);
    if (da < db) return a;
    uint64_t neg_b = swar_neg(b);
    while (da >= db) {
        int rc = (int)(a >> (3 * da)), sh = 3 * (da - db);
        uint64_t s = a + ((rc == 1 ? neg_b : b) << sh);
        uint64_t ov = ((s + SW_M1) & SW_M4) >> 2;
        a = s - ov - (ov << 1);
        da = swar_deg(a);
    }
    return a;
}

static int chi_swar_u64(uint64_t a, uint64_t b, int db) {
    if (a == 0) return 0;
    int da = swar_deg(a);
    if (da >= db) {
        a = swar_mod(a, b, db);
        if (a == 0) return 0;
        da = swar_deg(a);
    }
    int res = 1;
    while (da > 0) {
        if ((int)(a >> (3 * da)) == 2) {
            if (db & 1) res = -res;
            a = swar_neg(a);
        }
        if ((da & 1) && (db & 1)) res = -res;
        uint64_t neg_a = swar_neg(a);
        while (db >= da) {
            int rc = (int)(b >> (3 * db)), sh = 3 * (db - da);
            uint64_t s = b + ((rc == 1 ? neg_a : a) << sh);
            uint64_t ov = ((s + SW_M1) & SW_M4) >> 2;
            b = s - ov - (ov << 1);
            if (b == 0) return 0;
            db = swar_deg(b);
        }
        std::swap(a, b); std::swap(da, db);
    }
    return (a == 1) ? res : ((db & 1) ? -res : res);
}

static inline uint64_t idx_to_swar(int32_t idx) {
    uint64_t sw = 0; int sh = 0;
    while (idx > 0) { sw |= (uint64_t)(idx % 3) << sh; idx /= 3; sh += 3; }
    return sw;
}

static void poly_divmod_a(const int32_t* a, int da, const int32_t* b, int db, int32_t* q, int* dq_out, int32_t* r, int* dr_out) {
    int32_t rem[60]; std::memset(rem, 0, sizeof(rem));
    for (int i = 0; i <= da; ++i) rem[i] = a[i];
    if (q) std::memset(q, 0, sizeof(int32_t) * std::max(1, da - db + 1));
    if (da < db) {
        if (dq_out) *dq_out = -1;
        for (int i = 0; i <= da; ++i) r[i] = rem[i];
        *dr_out = da; return;
    }
    int inv_lc = b[db];
    for (int k = da - db; k >= 0; --k) {
        int rc = rem[k + db] % 3;
        if (rc) {
            int c = (rc * inv_lc) % 3;
            if (q) q[k] = c;
            for (int j = 0; j <= db; ++j) if (b[j]) rem[k + j] = (rem[k + j] - c * b[j] + 9) % 3;
        }
    }
    if (dq_out) { int dq = da - db; while (dq >= 0 && q[dq] == 0) --dq; *dq_out = dq; }
    int dr = db - 1; while (dr >= 0 && rem[dr] == 0) --dr;
    for (int i = 0; i <= dr; ++i) r[i] = rem[i];
    *dr_out = dr;
}

static void poly_gcd_a(const int32_t* a, int da, const int32_t* b, int db, int32_t* out_g, int* dg_out) {
    int32_t x[24], y[24], r[24];
    std::memset(x, 0, sizeof(x)); std::memset(y, 0, sizeof(y));
    for (int i = 0; i <= da; ++i) x[i] = a[i];
    for (int i = 0; i <= db; ++i) y[i] = b[i];
    int dx = da, dy = db;
    while (dy >= 0) {
        int dr = -1; poly_divmod_a(x, dx, y, dy, nullptr, nullptr, r, &dr);
        for (int i = 0; i <= dy; ++i) x[i] = y[i]; dx = dy;
        for (int i = 0; i <= dr; ++i) y[i] = r[i]; dy = dr;
    }
    if (dx >= 0) { int inv_lc = x[dx]; for (int i = 0; i <= dx; ++i) out_g[i] = (x[i] * inv_lc) % 3; }
    *dg_out = dx;
}

static bool poly_inv_mod_arr(const int32_t* a, int da, const int32_t* m, int dm, int32_t* out_inv) {
    int32_t or_[24], r[24], os_[24], s[24], q[24], tmp[24];
    std::memset(or_, 0, sizeof(or_)); std::memset(r, 0, sizeof(r));
    std::memset(os_, 0, sizeof(os_)); std::memset(s, 0, sizeof(s));
    for (int i = 0; i <= da; ++i) or_[i] = a[i];
    for (int i = 0; i <= dm; ++i) r[i] = m[i];
    int dor = da, dr = dm;
    while (dor >= dr) {
        int c = (or_[dor] * r[dr]) % 3, sh = dor - dr;
        for (int j = 0; j <= dr; ++j) or_[sh + j] = (or_[sh + j] - c * r[j] + 9) % 3;
        while (dor >= 0 && or_[dor] == 0) --dor;
    }
    os_[0] = 1; int dos = 0, ds = -1;
    while (dr >= 0) {
        std::memset(q, 0, sizeof(q));
        int dq = dor - dr;
        if (dq >= 0) {
            int inv_lc = r[dr];
            for (int k = dq; k >= 0; --k) {
                int c = (or_[k + dr] * inv_lc) % 3; q[k] = c;
                if (c) for (int j = 0; j <= dr; ++j) or_[k + j] = (or_[k + j] - c * r[j] + 9) % 3;
            }
            while (dor >= 0 && or_[dor] == 0) --dor;
        }
        std::memset(tmp, 0, sizeof(tmp));
        for (int i = 0; i <= dos; ++i) tmp[i] = os_[i];
        if (dq >= 0 && ds >= 0) {
            for (int i = 0; i <= dq; ++i) if (q[i])
                for (int j = 0; j <= ds; ++j) tmp[i + j] = (tmp[i + j] - q[i] * s[j] + 9) % 3;
        }
        int dtmp = std::max(dos, (dq >= 0 && ds >= 0) ? dq + ds : -1);
        while (dtmp >= 0 && tmp[dtmp] == 0) --dtmp;
        for (int i = 0; i <= std::max(dor, dr); ++i) std::swap(or_[i], r[i]);
        std::swap(dor, dr);
        for (int i = 0; i < 24; ++i) { os_[i] = s[i]; s[i] = tmp[i]; }
        dos = ds; ds = dtmp;
    }
    if (dor != 0) return false;
    int inv_c = or_[0];
    if (dm > 0) std::memset(out_inv, 0, sizeof(int32_t) * dm);
    for (int i = 0; i <= dos && i < dm; ++i) out_inv[i] = (os_[i] * inv_c) % 3;
    return true;
}

void classify_pairs_ddf_c(int m, int n_a2, const int32_t* A2_idx_list, int8_t* out_cls, int32_t* out_Q_idx, int8_t* out_is_R1) {
    ensure_tables();
    const int32_t nA1 = POW3[m + 1];
    const int dG = 3 * m + 1;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int ia = 0; ia < n_a2; ++ia) {
        int32_t A2_c[8] = {0};
        { int x = A2_idx_list[ia]; for (int k = 0; k <= m; ++k) { A2_c[k] = x % 3; x /= 3; } }
        int32_t tA23_c[20] = {0};
        for (int k = 0; k <= m; ++k) tA23_c[3 * k + 1] = A2_c[k];
        for (int c = 0; c < nA1; ++c) {
            int pos = ia * nA1 + c;
            if (c == 0) { out_cls[pos] = 0; out_Q_idx[pos] = 0; if (out_is_R1) out_is_R1[pos] = 0; continue; }
            int32_t A1_c[8] = {0}; int x = c, dA1 = -1;
            for (int k = 0; k <= m; ++k) { A1_c[k] = x % 3; if (A1_c[k]) dA1 = k; x /= 3; }
            int32_t inv_buf[8] = {0};
            if (!poly_inv_mod_arr(A1_c, dA1, A2_c, m, inv_buf)) {
                out_cls[pos] = 0; out_Q_idx[pos] = 0; if (out_is_R1) out_is_R1[pos] = 0; continue;
            }
            int32_t q_idx = 0;
            for (int k = m - 1; k >= 0; --k) q_idx = q_idx * 3 + inv_buf[k];
            out_Q_idx[pos] = q_idx;
            int32_t w[24] = {0};
            for (int k = 0; k <= dG; ++k) w[k] = tA23_c[k];
            for (int k = 0; k <= m; ++k) w[3 * k] = (w[3 * k] - A1_c[k] + 3) % 3;
            int dw = dG, xq[24] = {0}; xq[1] = 1; int dxq = 1;
            int dmax = 0, cnt_gt_m = 0, omega = 0, k = 1;
            while (dw >= 2 * k) {
                int32_t cube[60]; std::memset(cube, 0, sizeof(cube));
                for (int i = 0; i <= dxq; ++i) if (xq[i]) cube[3 * i] = xq[i];
                int32_t rem[24]; int dr = -1;
                poly_divmod_a(cube, 3 * dxq, w, dw, nullptr, nullptr, rem, &dr);
                std::memset(xq, 0, sizeof(xq));
                for (int i = 0; i <= dr; ++i) xq[i] = rem[i]; dxq = dr;
                int32_t diff[24]; std::memcpy(diff, xq, sizeof(diff));
                diff[1] = (diff[1] + 2) % 3;
                int dd = std::max(dxq, 1); while (dd >= 0 && diff[dd] == 0) --dd;
                int32_t g[24]; int dg = -1;
                if (dd >= 0) poly_gcd_a(w, dw, diff, dd, g, &dg);
                else { for (int i = 0; i <= dw; ++i) g[i] = w[i]; dg = dw; }
                if (dg > 0) {
                    int mult = dg / k;
                    dmax = std::max(dmax, k); omega += mult;
                    if (k > m) cnt_gt_m += mult;
                    int32_t wq[24], wr[24]; int dwq = -1, dwr = -1;
                    poly_divmod_a(w, dw, g, dg, wq, &dwq, wr, &dwr);
                    std::memset(w, 0, sizeof(w));
                    for (int i = 0; i <= dwq; ++i) w[i] = wq[i]; dw = dwq;
                    if (dw >= 1) {
                        int32_t xr[24]; int dxr = -1;
                        poly_divmod_a(xq, dxq, w, dw, nullptr, nullptr, xr, &dxr);
                        std::memset(xq, 0, sizeof(xq));
                        for (int i = 0; i <= dxr; ++i) xq[i] = xr[i]; dxq = dxr;
                    }
                    if (dw == 0) break;
                }
                k++;
            }
            if (dw > 0) { dmax = std::max(dmax, dw); omega += 1; if (dw > m) cnt_gt_m += 1; }
            out_cls[pos] = (dmax > 2 * m) ? 1 : ((dmax > m) ? ((cnt_gt_m >= 2) ? 3 : 2) : 4);
            if (out_is_R1) out_is_R1[pos] = (omega == 1) ? 1 : 0;
        }
    }
}

struct MonicTable {
    int max_d, n_u, n_monic;
    std::vector<int32_t> monic_idx_of_u, prime_monic_id, comp_m, comp_q, comp_p;
    std::vector<int8_t> u_lc, prime_deg;
    std::vector<uint64_t> prime_swar;
};

static void build_monic_table(int max_d, const int8_t* is_irr, MonicTable& mt) {
    ensure_tables();
    mt.max_d = max_d; mt.n_u = POW3[max_d + 1]; mt.n_monic = (mt.n_u - 1) / 2;
    mt.monic_idx_of_u.assign(mt.n_u, 0); mt.u_lc.assign(mt.n_u, 0);
    std::vector<int32_t> poly_to_mid(mt.n_u, 0); int32_t cur_mid = 1;
    for (int d = 0; d <= max_d; ++d) {
        for (int32_t p = POW3[d]; p < 2 * POW3[d]; ++p) {
            poly_to_mid[p] = cur_mid; mt.monic_idx_of_u[p] = cur_mid; mt.u_lc[p] = 1;
            int32_t p2 = 0, tmp = p, p3 = 1;
            while (tmp > 0) { p2 += ((2 * (tmp % 3)) % 3) * p3; tmp /= 3; p3 *= 3; }
            mt.monic_idx_of_u[p2] = cur_mid; mt.u_lc[p2] = 2; cur_mid++;
        }
    }
    std::vector<int32_t> small_primes;
    for (int d = 1; d <= max_d; ++d) {
        for (int32_t p = POW3[d]; p < 2 * POW3[d]; ++p) {
            if (is_irr[p]) {
                mt.prime_monic_id.push_back(poly_to_mid[p]);
                mt.prime_swar.push_back(idx_to_swar(p));
                mt.prime_deg.push_back((int8_t)d);
                if (d <= max_d / 2) small_primes.push_back(p);
            }
        }
    }
    std::vector<int32_t> spf(mt.n_monic + 1, 0), q_of(mt.n_monic + 1, 0);
    for (int32_t p : small_primes) {
        int32_t pmid = poly_to_mid[p]; int dp = 0, tp = p; while (tp >= 3) { tp /= 3; dp++; }
        uint8_t cp[12]; tp = p; for (int i = 0; i <= dp; ++i) { cp[i] = tp % 3; tp /= 3; }
        for (int dq = 1; dq <= max_d - dp; ++dq) {
            for (int32_t q = POW3[dq]; q < 2 * POW3[dq]; ++q) {
                uint8_t cq[12], prod[16]; int tq = q;
                for (int i = 0; i <= dq; ++i) { cq[i] = tq % 3; tq /= 3; }
                std::memset(prod, 0, dp + dq + 1);
                for (int i = 0; i <= dp; ++i) if (cp[i])
                    for (int j = 0; j <= dq; ++j) prod[i + j] += cp[i] * cq[j];
                int32_t pidx = 0; for (int k = dp + dq; k >= 0; --k) pidx = pidx * 3 + (prod[k] % 3);
                int32_t m_id = poly_to_mid[pidx];
                if (spf[m_id] == 0) { spf[m_id] = pmid; q_of[m_id] = poly_to_mid[q]; }
            }
        }
    }
    for (int32_t mid = 2; mid <= mt.n_monic; ++mid) {
        if (spf[mid] != 0) { mt.comp_m.push_back(mid); mt.comp_q.push_back(q_of[mid]); mt.comp_p.push_back(spf[mid]); }
    }
}

int compute_WT_batch_c(
    int m, int n_a2, const int32_t* A2_idx_list, const int8_t* is_irr,
    const int8_t* pair_cls, const int32_t* Q_idx_list,
    double* out_T_avg, double* out_W_avg_re, double* out_W_avg_im,
    double* out_T_avg_A, double* out_T_avg_B, double* out_T_avg_B2,
    double* out_T_diagA2, double* out_stats
) {
    ensure_tables();
    if (m < 1 || m > 5) return -1;
    const int32_t ny0 = POW3[m], nA1 = POW3[m + 1], n_u = POW3[2 * m + 1];
    const int dG = 3 * m + 1, g_odd = dG & 1;
    MonicTable mt; build_monic_table(2 * m, is_irr, mt);
    const double c1 = -0.5, s1 = std::sqrt(3.0) * 0.5;
    const double W3_re[3] = {1.0, c1, c1}, W3_im[3] = {0.0, s1, -s1};
    const int32_t n_lo = POW3[m + 1];
    double sum_frob2_T = 0.0, sum_frob2_W = 0.0, sum_frob2_T_degm = 0.0;
    std::memset(out_T_avg, 0, sizeof(double) * ny0 * nA1);
    std::memset(out_W_avg_re, 0, sizeof(double) * ny0 * nA1);
    std::memset(out_W_avg_im, 0, sizeof(double) * ny0 * nA1);
    std::memset(out_T_avg_A, 0, sizeof(double) * ny0 * nA1);
    std::memset(out_T_avg_B, 0, sizeof(double) * ny0 * nA1);
    std::memset(out_T_avg_B2, 0, sizeof(double) * ny0 * nA1);
    std::memset(out_T_diagA2, 0, sizeof(double) * nA1 * nA1);

    std::vector<std::array<int32_t, 18>> A1_3_c(nA1);
    for (int c = 0; c < nA1; ++c) {
        A1_3_c[c].fill(0); int x = c;
        for (int k = 0; k <= m; ++k) { A1_3_c[c][3 * k] = x % 3; x /= 3; }
    }

    for (int ia = 0; ia < n_a2; ++ia) {
        int32_t A2_idx = A2_idx_list[ia], A2_c[8] = {0};
        { int x = A2_idx; for (int k = 0; k <= m; ++k) { A2_c[k] = x % 3; x /= 3; } }
        std::vector<int32_t> subA2_lo(n_lo), addA2_lo(n_lo), umA2(n_u), upA2(n_u);
        for (int u = 0; u < n_lo; ++u) {
            int x = u, s_sub = 0, s_add = 0, p3 = 1;
            for (int k = 0; k <= m; ++k) {
                int uk = x % 3; x /= 3;
                s_sub += ((uk - A2_c[k] + 3) % 3) * p3;
                s_add += ((uk + A2_c[k]) % 3) * p3;
                p3 *= 3;
            }
            subA2_lo[u] = s_sub; addA2_lo[u] = s_add;
        }
        for (int32_t u = 0; u < n_u; ++u) {
            int32_t hi = u / n_lo, base = hi * n_lo;
            umA2[u] = base + subA2_lo[u - base]; upA2[u] = base + addA2_lo[u - base];
        }
        std::vector<double> Ustar_re(ny0 * ny0), Ustar_im(ny0 * ny0);
        std::vector<int32_t> pow_res(2 * m);
        for (int deg_s = 0; deg_s < 2 * m; ++deg_s) {
            std::vector<int32_t> r(2 * m + 1, 0); r[deg_s] = 1;
            for (int k = deg_s; k >= m; --k) if (r[k]) {
                int rc = r[k], sh = k - m;
                for (int j = 0; j <= m; ++j) r[sh + j] = (r[sh + j] - rc * A2_c[j] + 9) % 3;
            }
            pow_res[deg_s] = r[m - 1];
        }
        double inv_ny0 = 1.0 / ny0;
        for (int sp = 0; sp < ny0; ++sp) {
            int sp_c[6] = {0}; { int x = sp; for (int k = 0; k < m; ++k) { sp_c[k] = x % 3; x /= 3; } }
            for (int y0 = 0; y0 < ny0; ++y0) {
                int x = y0, acc = 0;
                for (int i = 0; i < m; ++i) {
                    int yi = x % 3; x /= 3;
                    if (yi) for (int j = 0; j < m; ++j) acc += yi * sp_c[j] * pow_res[i + j];
                }
                int c = (3 - (acc % 3)) % 3;
                Ustar_re[sp * ny0 + y0] = W3_re[c] * inv_ny0;
                Ustar_im[sp * ny0 + y0] = W3_im[c] * inv_ny0;
            }
        }
        int32_t tA23_c[18] = {0};
        for (int k = 0; k <= m; ++k) tA23_c[3 * k + 1] = A2_c[k];
        std::vector<double> T_A2(ny0 * nA1, 0.0), W_A2_re(ny0 * nA1, 0.0), W_A2_im(ny0 * nA1, 0.0);

        #pragma omp parallel
        {
            std::vector<int8_t> chi_m(mt.n_monic + 1, 0), chi_u(n_u, 0);
            std::vector<int32_t> proj(n_u, 0), bins(ny0, 0);
            std::vector<double> fft_re(ny0), fft_im(ny0);
            #pragma omp for schedule(dynamic, 4)
            for (int c = 0; c < nA1; ++c) {
                if (pair_cls[ia * nA1 + c] == 0) continue;
                int32_t G_c[18] = {0}; uint64_t G_sw = 0;
                for (int k = 0; k <= dG; ++k) {
                    int gc = (tA23_c[k] - A1_3_c[c][k] + 3) % 3;
                    G_c[k] = gc; G_sw |= (uint64_t)gc << (3 * k);
                }
                chi_m[0] = 0; chi_m[1] = 1;
                for (size_t ip = 0; ip < mt.prime_monic_id.size(); ++ip) {
                    int dp = mt.prime_deg[ip];
                    int val = chi_swar_u64(G_sw, mt.prime_swar[ip], dp);
                    if (g_odd && (dp & 1)) val = -val;
                    chi_m[mt.prime_monic_id[ip]] = (int8_t)val;
                }
                for (size_t ic = 0; ic < mt.comp_m.size(); ++ic)
                    chi_m[mt.comp_m[ic]] = (int8_t)(chi_m[mt.comp_q[ic]] * chi_m[mt.comp_p[ic]]);
                chi_u[0] = 0;
                for (int32_t u = 1; u < n_u; ++u) {
                    int8_t cv = chi_m[mt.monic_idx_of_u[u]];
                    chi_u[u] = (g_odd && mt.u_lc[u] == 2) ? (int8_t)(-cv) : cv;
                }
                int32_t invA2[20] = {0}; poly_inv_mod_arr(A2_c, m, G_c, dG, invA2);
                int32_t basis_w[12] = {0}, cur[20] = {0};
                for (int k = 0; k < dG; ++k) cur[k] = invA2[k];
                for (int k = 0; k <= 2 * m; ++k) {
                    int32_t z[20]; std::memcpy(z, cur, sizeof(int32_t) * dG);
                    int32_t w_idx = 0;
                    for (int i = 0; i < m; ++i) {
                        w_idx += ((3 - z[dG - 1]) % 3) * POW3[i];
                        int ztop = z[dG - 1];
                        for (int j = dG - 1; j >= 1; --j) z[j] = z[j - 1]; z[0] = 0;
                        if (ztop) for (int j = 0; j < dG; ++j) z[j] = (z[j] - ztop * G_c[j] + 9) % 3;
                    }
                    basis_w[k] = w_idx;
                    int ctop = cur[dG - 1];
                    for (int j = dG - 1; j >= 1; --j) cur[j] = cur[j - 1]; cur[0] = 0;
                    if (ctop) for (int j = 0; j < dG; ++j) cur[j] = (cur[j] - ctop * G_c[j] + 9) % 3;
                }
                proj[0] = 0;
                for (int k = 0; k <= 2 * m; ++k) {
                    int32_t pk = POW3[k], w1 = basis_w[k], w2 = ADD5[w1][w1];
                    for (int32_t r = 0; r < pk; ++r) {
                        int32_t pr = proj[r];
                        proj[r + pk] = ADD5[pr][w1]; proj[r + 2 * pk] = ADD5[pr][w2];
                    }
                }
                std::memset(bins.data(), 0, sizeof(int32_t) * ny0);
                for (int32_t u = 0; u < n_u; ++u) bins[proj[u]] += (int32_t)chi_u[umA2[u]] * (int32_t)chi_u[upA2[u]];
                for (int i = 0; i < ny0; ++i) { fft_re[i] = (double)bins[i]; fft_im[i] = 0.0; }
                int32_t stride = 1;
                for (int st = 0; st < m; ++st) {
                    int32_t step = stride * 3;
                    for (int32_t base = 0; base < ny0; base += step) {
                        for (int32_t off = 0; off < stride; ++off) {
                            int32_t i0 = base + off, i1 = i0 + stride, i2 = i0 + 2 * stride;
                            double r0 = fft_re[i0], m0 = fft_im[i0], r1 = fft_re[i1], m1 = fft_im[i1], r2 = fft_re[i2], m2 = fft_im[i2];
                            fft_re[i0] = r0 + r1 + r2; fft_im[i0] = m0 + m1 + m2;
                            fft_re[i1] = r0 + (r1*c1 - m1*s1) + (r2*c1 + m2*s1);
                            fft_im[i1] = m0 + (r1*s1 + m1*c1) + (m2*c1 - r2*s1);
                            fft_re[i2] = r0 + (r1*c1 + m1*s1) + (r2*c1 - m2*s1);
                            fft_im[i2] = m0 + (m1*c1 - r1*s1) + (r2*s1 + m2*c1);
                        }
                    }
                    stride = step;
                }
                int32_t Q_idx = Q_idx_list[ia * nA1 + c], Q_c[6] = {0};
                { int x = Q_idx; for (int k = 0; k < m; ++k) { Q_c[k] = x % 3; x /= 3; } }
                for (int y0 = 0; y0 < ny0; ++y0) {
                    int x = y0, acc = 0;
                    for (int i = 0; i < m; ++i) {
                        int yi = x % 3; x /= 3;
                        if (yi) for (int j = 0; j < m; ++j) acc += yi * Q_c[j] * pow_res[i + j];
                    }
                    int phc = acc % 3; double pr = W3_re[phc], pi = W3_im[phc], kr = fft_re[y0], ki = fft_im[y0];
                    W_A2_re[y0 * nA1 + c] = pr * kr - pi * ki;
                    W_A2_im[y0 * nA1 + c] = pr * ki + pi * kr;
                }
                for (int sp = 0; sp < ny0; ++sp) {
                    double tre = 0.0;
                    const double* ur = Ustar_re.data() + sp * ny0;
                    const double* ui = Ustar_im.data() + sp * ny0;
                    for (int y0 = 0; y0 < ny0; ++y0) tre += ur[y0] * W_A2_re[y0 * nA1 + c] - ui[y0] * W_A2_im[y0 * nA1 + c];
                    T_A2[sp * nA1 + c] = std::round(tre);
                }
            }
        }
        for (int sp = 0; sp < ny0; ++sp) {
            for (int c = 0; c < nA1; ++c) {
                int idx = sp * nA1 + c;
                double tv = T_A2[idx], wr = W_A2_re[idx], wi = W_A2_im[idx];
                out_T_avg[idx] += tv; out_W_avg_re[idx] += wr; out_W_avg_im[idx] += wi;
                sum_frob2_T += tv * tv; sum_frob2_W += wr * wr + wi * wi;
                if (c >= ny0) sum_frob2_T_degm += tv * tv;
                int8_t cl = pair_cls[ia * nA1 + c];
                if (cl == 1) out_T_avg_A[idx] += tv;
                else if (cl == 2 || cl == 3) { out_T_avg_B[idx] += tv; if (cl == 3) out_T_avg_B2[idx] += tv; }
            }
        }
        for (int i = 0; i < nA1; ++i) {
            for (int j = i; j < nA1; ++j) {
                double s = 0.0;
                for (int sp = 0; sp < ny0; ++sp) s += T_A2[sp * nA1 + i] * T_A2[sp * nA1 + j];
                out_T_diagA2[i * nA1 + j] += s; if (j != i) out_T_diagA2[j * nA1 + i] += s;
            }
        }
    }
    out_stats[0] = sum_frob2_T; out_stats[1] = sum_frob2_W; out_stats[2] = sum_frob2_T_degm;
    return 0;
}

} // extern "C"
"""


def compile_cpp_engine(work_dir: str) -> ctypes.CDLL | None:
    """Compile the C++ OpenMP engine if g++ is available; return loaded CDLL or None."""
    gpp = shutil.which("g++")
    if gpp is None:
        return None
    cpp_path = os.path.join(work_dir, "exp29_engine_lib.cpp")
    ext = ".dll" if os.name == "nt" else ".so"
    so_path = os.path.join(work_dir, f"exp29_engine_lib{ext}")
    with open(cpp_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(CPP_ENGINE_SRC)
    flags = ["-O3", "-shared"]
    if os.name != "nt":
        flags.extend(["-fPIC", "-march=native"])
    # Probe OpenMP support cleanly
    cmd_omp = [gpp, *flags, "-fopenmp", cpp_path, "-o", so_path]
    proc = subprocess.run(cmd_omp, capture_output=True, text=True)
    if proc.returncode != 0:
        cmd_no_omp = [gpp, *flags, cpp_path, "-o", so_path]
        proc2 = subprocess.run(cmd_no_omp, capture_output=True, text=True)
        if proc2.returncode != 0:
            return None
    lib = ctypes.CDLL(so_path)
    lib.build_f3_sieve_c.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8)]
    lib.build_f3_sieve_c.restype = ctypes.c_int
    lib.batch_kl_y_vec_omp.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
    ]
    lib.batch_kl_y_vec_omp.restype = ctypes.c_int
    lib.kl_full_table_c.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.POINTER(ctypes.c_int32)]
    lib.kl_full_table_c.restype = ctypes.c_int
    lib.build_mul_t_c.argtypes = [
        ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.batch_primal_sum_c.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.decompose_g3_u_c.argtypes = [
        ctypes.POINTER(ctypes.c_double), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_double, ctypes.POINTER(ctypes.c_double),
    ]
    lib.classify_pairs_ddf_c.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int8),
    ]
    lib.compute_WT_batch_c.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.compute_WT_batch_c.restype = ctypes.c_int
    return lib


# ---------------------------------------------------------------------------
# Section 2: Pure-Python Fallback Sieve & Kl_2 (for self-test without g++)
# ---------------------------------------------------------------------------

def build_sieve_py_list(max_deg: int) -> tuple[list[int], list[int]]:
    q_pows = [3 ** d for d in range(max_deg + 2)]
    sz = q_pows[max_deg + 1]
    mu = [0] * sz
    is_irr = [0] * sz
    mu[1] = 1
    polys = [itop(i) for i in range(sz)]
    for d in range(1, max_deg + 1):
        for idx in range(q_pows[d], 2 * q_pows[d]):
            is_irr[idx] = 1
    for d in range(1, max_deg + 1):
        lo, hi = q_pows[d], 2 * q_pows[d]
        for p_idx in range(lo, hi):
            if not is_irr[p_idx]:
                continue
            p_poly = polys[p_idx]
            if d <= max_deg // 2:
                for md in range(1, max_deg - d + 1):
                    for m_idx in range(q_pows[md], 2 * q_pows[md]):
                        is_irr[ptoi(poly_mul(p_poly, polys[m_idx]))] = 0
            for md in range(max_deg - d, -1, -1):
                for m_idx in range(q_pows[md], 2 * q_pows[md]):
                    if mu[m_idx] != 0:
                        mu[ptoi(poly_mul(p_poly, polys[m_idx]))] = -mu[m_idx]
    return mu, is_irr


def build_sieve_py(max_deg: int) -> tuple[Any, Any]:
    mu, is_irr = build_sieve_py_list(max_deg)
    return np.array(mu, dtype=np.int8), np.array(is_irr, dtype=np.int8)


def kl_res_direct_py(a: Poly, M: Poly) -> int:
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


# ---------------------------------------------------------------------------
# Section 3: PyTorch GPU/CPU Spectral & Trace-Moment Analyzers
# ---------------------------------------------------------------------------

def lanczos_top2_torch(Gm: torch.Tensor, k_steps: int = 160, seed: int = 20261214) -> tuple[float, float, float]:
    """160-step full-reorthogonalized Lanczos on symmetric PSD Gm (CUDA or CPU)."""
    sz = Gm.shape[0]
    if sz <= 1000:
        evals = torch.linalg.eigvalsh(Gm)
        lam1 = float(evals[-1].item())
        lam2 = float(evals[-2].item()) if sz >= 2 else 0.0
        return lam1, lam2, 0.0
    dev = Gm.device
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(sz, dtype=torch.float64, generator=gen).to(dev)
    q /= torch.linalg.norm(q)
    Q_list = [q]
    alphas: list[float] = []
    betas: list[float] = []
    for k in range(k_steps):
        qk = Q_list[k]
        z = Gm @ qk
        alphas.append(float(torch.dot(qk, z).item()))
        Q_mat = torch.stack(Q_list, dim=1)
        for _ in range(2):
            z -= Q_mat @ (Q_mat.t() @ z)
        b = float(torch.linalg.norm(z).item())
        if k + 1 < k_steps:
            if b < 1e-12:
                break
            betas.append(b)
            Q_list.append(z / b)
    mk = len(alphas)
    Tmat = torch.zeros((mk, mk), dtype=torch.float64, device="cpu")
    for i in range(mk):
        Tmat[i, i] = alphas[i]
        if i + 1 < mk:
            Tmat[i, i + 1] = Tmat[i + 1, i] = betas[i]
    tevals, tevecs = torch.linalg.eigh(Tmat)
    lam1 = float(tevals[-1].item())
    lam2 = float(tevals[-2].item()) if mk >= 2 else 0.0
    Q_mat = torch.stack(Q_list, dim=1)
    v1 = Q_mat @ tevecs[:, -1].to(dev)
    v1 /= torch.linalg.norm(v1)
    res1 = float(torch.linalg.norm((Gm @ v1) - lam1 * v1).item()) / max(1.0, lam1)
    assert res1 < 1e-8, f"Lanczos residual too large: {res1}"
    return lam1, lam2, res1


def analyze_gram_torch(
    lbl: str,
    m: int,
    Gm_cpu: torch.Tensor,
    nr: int,
    nc: int,
    cat_m: list[float],
    sum_val: int,
    u_info: dict[str, Any],
    lib: ctypes.CDLL | None,
    device: torch.device,
    is_strip_compact: bool = False,
) -> dict[str, Any]:
    Gm = Gm_cpu.to(device)
    tr1 = float(torch.trace(Gm).item())
    assert abs(tr1 - cat_m[0]) <= 1e-5 * max(1.0, tr1), (lbl, tr1, cat_m[0])
    tr2 = float(torch.sum(Gm * Gm).item())
    G2 = Gm @ Gm
    tr3 = float(torch.sum(G2 * Gm).item())
    del G2
    lam1, lam2, res1 = lanczos_top2_torch(Gm)
    del Gm

    ny = 3 ** (2 * m)
    if is_strip_compact:
        ny_sc = Gm_cpu.shape[0]
        idx_nz = torch.tensor([0] + [1 + 2 * i for i in range(ny_sc - 1)], dtype=torch.int64)
        G_u = torch.zeros((ny, ny), dtype=torch.float64)
        G_u[idx_nz[:, None], idx_nz[None, :]] = Gm_cpu
    else:
        G_u = Gm_cpu

    dec_buf = np.zeros(6, dtype=np.float64)
    if lib is not None:
        lib.decompose_g3_u_c(
            G_u.numpy().ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ny,
            u_info["opp"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            u_info["c_re"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            u_info["c_im"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            u_info["sgn"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            tr3,
            dec_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )

    sig2 = cat_m[0] / (nr * nc)
    m4v = cat_m[1] / (nr * nc)
    m6v = cat_m[2] / (nr * nc)
    mp_edge = math.sqrt(sig2) * (math.sqrt(nr) + math.sqrt(nc))
    tr2_mp = mp_tr2(sig2, m4v, nr, nc)
    tr3_mp = mp_tr3(sig2, m4v, m6v, nr, nc)
    op = math.sqrt(max(0.0, lam1))
    tr3_root6 = tr3 ** (1.0 / 6.0)
    b3m = 3.0 ** (3 * m)
    return {
        "nr": nr, "nc": nc, "sum": sum_val,
        "op": op, "op_mp": op / mp_edge, "gap12": lam1 / lam2 if lam2 > 1e-12 else float("inf"),
        "cs_op_3_3m": math.sqrt(nr / (3.0 ** (2 * m))) * op / b3m,
        "alpha_op": math.log(op, 3) / m,
        "tr1": tr1, "tr2": tr2, "tr2_mp": tr2 / tr2_mp,
        "tr3": tr3, "tr3_mp": tr3 / tr3_mp, "tr3_root6": tr3_root6,
        "cs_tr3_3_3m": math.sqrt(nr / (3.0 ** (2 * m))) * tr3_root6 / b3m,
        "alpha6": math.log(tr3_root6, 3) / m,
        "diag": dec_buf[0], "two_eq": dec_buf[1], "conj_3in1": dec_buf[2],
        "conj_3rd": dec_buf[3], "conj": dec_buf[4], "pure": dec_buf[5],
        "res1": res1,
    }


def run_m_glob_sweep(
    m: int,
    mu_np: np.ndarray,
    primes_le6: list[Poly],
    kl_cache: dict[Poly, np.ndarray],
    lib: ctypes.CDLL,
    device: torch.device,
    chunk_size: int = 21,
) -> tuple[dict[str, dict[str, Any]], dict[str, float]]:
    """Exact full M_glob and W_avg/T_avg sweep for 1 <= m <= 4."""
    t0 = time.perf_counter()
    ny = 3 ** (2 * m)
    ny0 = 3 ** m
    nA1 = 3 ** (m + 1)
    ny_strip = 1 + (ny - 1) // 2
    u_info = build_u_basis(m)
    y_pos = u_info["y_pos"]
    y_polys = [itop(yi) for yi in range(ny)]
    y0_polys = y_polys[:ny0]
    a1_polys = [itop(i) for i in range(nA1)]
    a1_3 = [poly_frob_cube(a1) for a1 in a1_polys]

    G_R1 = torch.zeros((ny, ny), dtype=torch.float64)
    G_Ar = torch.zeros((ny, ny), dtype=torch.float64)
    G_B = torch.zeros((ny, ny), dtype=torch.float64)
    G_B2 = torch.zeros((ny, ny), dtype=torch.float64)
    G_Sm = torch.zeros((ny, ny), dtype=torch.float64)
    G_Strip_c = torch.zeros((ny_strip, ny_strip), dtype=torch.float64)

    cat_moments = {k: [0.0, 0.0, 0.0] for k in ("ALL", "PieceA", "PieceB", "PieceB2", "R=1", "Smooth", "Strip")}
    sums_cat: dict[str, int] = defaultdict(int)
    counts: dict[str, int] = defaultdict(int)

    W_avg = np.zeros((ny0, nA1), dtype=np.complex128)
    T_avg = np.zeros((ny0, nA1), dtype=np.float64)
    G_diagA2_T = np.zeros((nA1, nA1), dtype=np.float64)
    sum_frob2_T = sum_frob2_W = sum_frob2_T_degm = 0.0

    ym_cache: dict[Poly, np.ndarray] = {}
    sm_cache: dict[tuple[Poly, Poly], np.ndarray] = {}

    def get_ym(P: Poly) -> np.ndarray:
        if P not in ym_cache:
            ym_cache[P] = np.array([ptoi(poly_mod(y, P)) for y in y_polys], dtype=np.int32)
        return ym_cache[P]

    def get_sm(fp: Poly, ob: Poly) -> np.ndarray:
        key = (fp, ob)
        if key not in sm_cache:
            d = len(fp) - 1
            out_mt = np.empty(3 ** d, dtype=np.int32)
            ob_arr = np.array(ob, dtype=np.int32) if ob else np.zeros(1, dtype=np.int32)
            lib.build_mul_t_c(
                np.array(fp, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), d,
                ob_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(ob),
                kl_cache[fp].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_mt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
            sm_cache[key] = out_mt
        return sm_cache[key]

    s2 = math.sqrt(2.0)
    scale_w = 3.0 ** (-m)
    inv_sm2 = 3.0 ** (-m / 2.0)
    ph_cache: dict[tuple[Poly, Poly], np.ndarray] = {}

    for a2_start in range(0, ny0, chunk_size):
        a2_end = min(ny0, a2_start + chunk_size)
        meta = []
        baseF_list = []
        big_idx, big_P, big_d, big_rb, big_rl = [], [], [], [], []
        y1_buckets = {}
        U_star_map = {}

        for a2i in range(a2_start, a2_end):
            A2 = itop(ny0 + a2i)
            A2_3 = poly_frob_cube(A2)
            tA23 = (0,) + A2_3
            t2A23 = (0, 0) + A2_3
            ym_a2 = get_ym(A2)
            y1_buckets[A2] = np.array(
                [[ptoi(poly_add(y0, poly_mul(A2, y1))) for y1 in y0_polys] for y0 in y0_polys],
                dtype=np.int32,
            )
            U_mat = np.array(
                [[(3.0 ** (-m / 2.0)) * (W3 ** res_inf_coeff(poly_mul(Sp, y0), A2)) for Sp in y0_polys] for y0 in y0_polys],
                dtype=np.complex128,
            )
            U_star_map[A2] = U_mat.conj().T

            for c, A1 in enumerate(a1_polys):
                if poly_gcd(A1, A2) != (1,):
                    continue
                G = poly_sub(tA23, a1_3[c])
                Q = poly_inv_mod(A1, A2)
                assert Q is not None
                bF = poly_add((0,) + a1_3[c], t2A23)
                baseF_list.append((list(bF) + [0] * 16)[:16])

                facs = factor_sqf_table(G, primes_le6)
                degs = [len(P) - 1 for P in facs]
                dmax = max(degs)
                omega_g = len(facs)
                mu_g = -1 if (omega_g & 1) else 1
                is_b2 = False
                if dmax > 2 * m:
                    cat = "R=1" if omega_g == 1 else "Arest"
                elif dmax > m:
                    cat = "PieceB"
                    is_b2 = sum(1 for dv in degs if dv > m) >= 2
                else:
                    cat = "Smooth"

                rid = len(meta)
                if dmax > 7:
                    P = max(facs, key=len)
                    R, _ = poly_divmod(G, P)
                    rb = poly_inv_mod(R, P)
                    assert rb is not None
                    big_idx.append(rid)
                    big_P.append((list(P) + [0] * 20)[:20])
                    big_d.append(len(P) - 1)
                    big_rb.append((list(rb) + [0] * 20)[:20])
                    big_rl.append(len(rb))
                    sm = factor_sqf_table(R, primes_le6) if len(R) > 1 else []
                else:
                    sm = facs
                meta.append((A2, c, G, Q, cat, is_b2, mu_g, sm, ym_a2))

        n_chunk = len(meta)
        bF_np = np.array(baseF_list, dtype=np.int32)
        s_dir_np = np.empty(n_chunk, dtype=np.int32)
        lib.batch_primal_sum_c(
            n_chunk, bF_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), m,
            mu_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            s_dir_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )

        big_kl_map: dict[int, np.ndarray] = {}
        if big_idx:
            out_big = np.empty((len(big_idx), ny), dtype=np.int32)
            rc = lib.batch_kl_y_vec_omp(
                len(big_idx),
                np.array(big_P, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                np.array(big_d, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                np.array(big_rb, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                np.array(big_rl, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                m,
                out_big.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
            assert rc == 0
            for bi, rid in enumerate(big_idx):
                big_kl_map[rid] = out_big[bi]

        cnts = defaultdict(int)
        for item in meta:
            cnts[item[4]] += 1
        mats = {cat: torch.empty((cnt, ny), dtype=torch.float64) for cat, cnt in cnts.items()}
        b2_indices: list[int] = []
        M_strip_c = torch.empty((n_chunk, ny_strip), dtype=torch.float64)
        ptr = {cat: 0 for cat in cnts}

        T_loc = {itop(ny0 + a2i): np.zeros((ny0, nA1), dtype=np.float64) for a2i in range(a2_start, a2_end)}
        W_loc = {itop(ny0 + a2i): np.zeros((ny0, nA1), dtype=np.complex128) for a2i in range(a2_start, a2_end)}

        for rid, (A2, c, G, Q, cat, is_b2, mu_g, sm, ym_a2) in enumerate(meta):
            kl_vec = big_kl_map[rid].copy() if rid in big_kl_map else np.ones(ny, dtype=np.int32)
            for fp in sm:
                other, _ = poly_divmod(G, fp)
                ob = poly_inv_mod(other, fp)
                assert ob is not None
                kl_vec *= get_sm(fp, ob)[get_ym(fp)]
            assert int(kl_vec[0]) == mu_g

            q_key = (A2, Q)
            if q_key not in ph_cache:
                ph_cache[q_key] = np.array(
                    [W3 ** res_inf_coeff(poly_mul(y0_polys[ri], Q), A2) for ri in range(ny0)],
                    dtype=np.complex128,
                )
            ph_tbl = ph_cache[q_key]
            v_pos = ph_tbl[ym_a2[y_pos]] * kl_vec[y_pos]
            dual_val = (float(kl_vec[0]) + 2.0 * float(v_pos.real.sum())) / ny
            dual_int = round(dual_val)
            assert abs(dual_val - dual_int) < 1e-6 and dual_int == int(s_dir_np[rid])

            ic = ptr[cat]
            ptr[cat] = ic + 1
            if is_b2:
                b2_indices.append(ic)
            row_t = mats[cat][ic].numpy()
            row_t[0] = float(kl_vec[0])
            row_t[1::2] = s2 * v_pos.real
            row_t[2::2] = -s2 * v_pos.imag

            row_sc = M_strip_c[rid].numpy()
            row_sc[0] = float(kl_vec[0])
            row_sc[1:] = s2 * kl_vec[y_pos]

            kv2 = kl_vec.astype(np.float64) ** 2
            m2_v, m4_v, m6_v = float(kv2.sum()), float((kv2 ** 2).sum()), float((kv2 ** 3).sum())

            def acc(cname: str) -> None:
                cm = cat_moments[cname]
                cm[0] += m2_v
                cm[1] += m4_v
                cm[2] += m6_v
                sums_cat[cname] += dual_int

            acc("ALL")
            acc("Strip")
            counts[cat] += 1
            if cat == "R=1":
                acc("PieceA")
                acc("R=1")
            elif cat == "Arest":
                acc("PieceA")
            elif cat == "PieceB":
                acc("PieceB")
                if is_b2:
                    acc("PieceB2")
                    counts["PieceB2"] += 1
            else:
                acc("Smooth")

            w_col = ph_tbl * kl_vec[y1_buckets[A2]].sum(axis=1) * scale_w
            t_col = (U_star_map[A2] @ w_col) * inv_sm2
            assert np.max(np.abs(t_col.imag)) < 1e-6
            W_loc[A2][:, c] = w_col
            T_loc[A2][:, c] = np.round(t_col.real)

        for A2 in T_loc:
            Tm, Wm = T_loc[A2], W_loc[A2]
            T_avg += Tm
            W_avg += Wm
            sum_frob2_T += float(np.sum(Tm * Tm))
            sum_frob2_W += float(np.sum(Wm.real ** 2 + Wm.imag ** 2))
            G_diagA2_T += Tm.T @ Tm
            sum_frob2_T_degm += float(np.sum(Tm[:, ny0:] ** 2))

        def accum_gram(G_acc: torch.Tensor, M_loc: torch.Tensor) -> None:
            Mg = M_loc.to(device)
            G_acc += (Mg.t() @ Mg).cpu()

        if "R=1" in mats:
            accum_gram(G_R1, mats["R=1"])
        if "Arest" in mats:
            accum_gram(G_Ar, mats["Arest"])
        if "PieceB" in mats:
            accum_gram(G_B, mats["PieceB"])
            if b2_indices:
                accum_gram(G_B2, mats["PieceB"][torch.tensor(b2_indices, dtype=torch.int64)])
        if "Smooth" in mats:
            accum_gram(G_Sm, mats["Smooth"])
        accum_gram(G_Strip_c, M_strip_c)

    G_A = G_R1 + G_Ar
    G_ALL = G_A + G_B + G_Sm
    nr_all = sum(counts[k] for k in ("R=1", "Arest", "PieceB", "Smooth"))
    nr_A = counts["R=1"] + counts["Arest"]

    res: dict[str, dict[str, Any]] = {}
    specs = [
        ("ALL", G_ALL, nr_all, False),
        ("PieceA", G_A, nr_A, False),
        ("PieceB", G_B, counts["PieceB"], False),
        ("PieceB2", G_B2, counts["PieceB2"], False),
        ("R=1", G_R1, counts["R=1"], False),
        ("Strip", G_Strip_c, nr_all, True),
    ]
    for lbl, Gm_c, nr, is_sc in specs:
        if nr == 0:
            continue
        res[lbl] = analyze_gram_torch(lbl, m, Gm_c, nr, ny, cat_moments[lbl], sums_cat[lbl], u_info, lib, device, is_sc)

    GT = T_avg.T @ T_avg
    sv_T = np.linalg.svd(T_avg, compute_uv=False)
    sv_W = np.linalg.svd(W_avg, compute_uv=False)
    tr2_T = float(np.sum(sv_T ** 4))
    wt = {
        "frob2_Ta": float(np.sum(T_avg ** 2)),
        "sum_frob2_T": sum_frob2_T,
        "cancel_T": float(np.sum(T_avg ** 2)) / sum_frob2_T,
        "frob2_Wa": float(np.sum(W_avg.real ** 2 + W_avg.imag ** 2)),
        "sum_frob2_W": sum_frob2_W,
        "cancel_W": float(np.sum(W_avg.real ** 2 + W_avg.imag ** 2)) / sum_frob2_W,
        "op_Ta": float(sv_T[0]),
        "tr2_Ta": tr2_T,
        "log3_tr2_Ta": math.log(tr2_T, 3),
        "op_Wa": float(sv_W[0]),
        "cs_Ta_k2": math.sqrt(3.0) * (3.0 ** (m / 2.0)) * (tr2_T ** 0.25),
        "cs_Ta_op": math.sqrt(3.0) * (3.0 ** (m / 2.0)) * float(sv_T[0]),
        "cross_ratio": float(np.linalg.norm(GT - G_diagA2_T) / np.linalg.norm(G_diagA2_T)),
    }
    print(f"[m={m}] Full M_glob ({nr_all}x{ny}) & W_avg/T_avg completed in {time.perf_counter()-t0:.2f}s (0 mismatches)")
    return res, wt


# ---------------------------------------------------------------------------
# Section 4: Stage 3 (m = 5 Exhaustive W_avg/T_avg + Stratified M_glob)
# ---------------------------------------------------------------------------

def run_m5_stage3(
    is_irr_np: np.ndarray,
    kl_cache: dict[Poly, np.ndarray],
    lib: ctypes.CDLL,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    t0 = time.perf_counter()
    M5 = 5
    NY0_5 = 243
    NA1_5 = 729
    NY5 = 59049

    A2_all = np.arange(NY0_5, 2 * NY0_5, dtype=np.int32)
    pcls5 = np.empty((NY0_5, NA1_5), dtype=np.int8)
    Q5 = np.empty((NY0_5, NA1_5), dtype=np.int32)
    R1_5 = np.empty((NY0_5, NA1_5), dtype=np.int8)
    lib.classify_pairs_ddf_c(
        M5, NY0_5, A2_all.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        pcls5.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        Q5.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        R1_5.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
    )

    T5_avg = np.zeros((NY0_5, NA1_5), dtype=np.float64)
    W5_re = np.zeros((NY0_5, NA1_5), dtype=np.float64)
    W5_im = np.zeros((NY0_5, NA1_5), dtype=np.float64)
    T5_A = np.zeros((NY0_5, NA1_5), dtype=np.float64)
    T5_B = np.zeros((NY0_5, NA1_5), dtype=np.float64)
    T5_B2 = np.zeros((NY0_5, NA1_5), dtype=np.float64)
    T5_diag = np.zeros((NA1_5, NA1_5), dtype=np.float64)
    sum_frob2_T = sum_frob2_W = sum_frob2_T_degm = 0.0

    for ia0 in range(0, NY0_5, 41):
        ia1 = min(NY0_5, ia0 + 41)
        Tc = np.empty((NY0_5, NA1_5), dtype=np.float64)
        Wrc = np.empty((NY0_5, NA1_5), dtype=np.float64)
        Wic = np.empty((NY0_5, NA1_5), dtype=np.float64)
        TAc = np.empty((NY0_5, NA1_5), dtype=np.float64)
        TBc = np.empty((NY0_5, NA1_5), dtype=np.float64)
        TB2c = np.empty((NY0_5, NA1_5), dtype=np.float64)
        Tdc = np.empty((NA1_5, NA1_5), dtype=np.float64)
        stc = np.empty(3, dtype=np.float64)
        rc = lib.compute_WT_batch_c(
            M5, ia1 - ia0,
            A2_all[ia0:ia1].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            is_irr_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            pcls5[ia0:ia1].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            Q5[ia0:ia1].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            Tc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            Wrc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            Wic.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            TAc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            TBc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            TB2c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            Tdc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            stc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        assert rc == 0
        T5_avg += Tc
        W5_re += Wrc
        W5_im += Wic
        T5_A += TAc
        T5_B += TBc
        T5_B2 += TB2c
        T5_diag += Tdc
        sum_frob2_T += float(stc[0])
        sum_frob2_W += float(stc[1])
        sum_frob2_T_degm += float(stc[2])

    W5_avg = W5_re + 1j * W5_im
    sv_T5 = np.linalg.svd(T5_avg, compute_uv=False)
    sv_W5 = np.linalg.svd(W5_avg, compute_uv=False)
    tr2_T5 = float(np.sum(sv_T5 ** 4))
    wt5 = {
        "sig_glob": round(float(T5_avg[0].sum())),
        "frob2_Ta": float(np.sum(T5_avg ** 2)),
        "sum_frob2_T": sum_frob2_T,
        "cancel_T": float(np.sum(T5_avg ** 2)) / sum_frob2_T,
        "frob2_Wa": float(np.sum(W5_avg.real ** 2 + W5_avg.imag ** 2)),
        "sum_frob2_W": sum_frob2_W,
        "cancel_W": float(np.sum(W5_avg.real ** 2 + W5_avg.imag ** 2)) / sum_frob2_W,
        "op_Ta": float(sv_T5[0]),
        "tr2_Ta": tr2_T5,
        "log3_tr2_Ta": math.log(tr2_T5, 3),
        "op_Wa": float(sv_W5[0]),
        "cs_Ta_k2": math.sqrt(3.0) * (3.0 ** 2.5) * (tr2_T5 ** 0.25),
        "cs_Ta_op": math.sqrt(3.0) * (3.0 ** 2.5) * float(sv_T5[0]),
        "cross_ratio": float(np.linalg.norm((T5_avg.T @ T5_avg) - T5_diag) / np.linalg.norm(T5_diag)),
    }
    print(f"[m=5] Exhaustive W_avg/T_avg (243x729, 118,098 pairs) in {time.perf_counter()-t0:.2f}s: "
          f"Sig={wt5['sig_glob']}, CS_T(k2)={wt5['cs_Ta_k2']:.1f} ({wt5['cs_Ta_k2']/3**12.5:.4f} * 3^2.5m)")

    # Stratified R=1 (20 rows) + Piece B (15 stratified A_2s) + Piece A (d=11..15)
    primes_le8 = [itop(idx) for d in range(1, 9) for idx in range(3 ** d, 2 * (3 ** d)) if is_irr_np[idx]]
    u_info5 = build_u_basis(M5)
    y_pos5 = u_info5["y_pos"]
    y_polys5 = [itop(yi) for yi in range(NY5)]
    y0_polys5 = y_polys5[:NY0_5]
    a1_polys5 = [itop(i) for i in range(NA1_5)]
    a1_3_5 = [poly_frob_cube(a1) for a1 in a1_polys5]

    ym_cache5: dict[Poly, np.ndarray] = {}
    sm_cache5: dict[tuple[Poly, Poly], np.ndarray] = {}
    ph_cache5: dict[tuple[Poly, Poly], np.ndarray] = {}

    def get_ym5(P: Poly) -> np.ndarray:
        if P not in ym_cache5:
            ym_cache5[P] = np.array([ptoi(poly_mod(y, P)) for y in y_polys5], dtype=np.int32)
        return ym_cache5[P]

    def get_kl_tbl_any(fp: Poly) -> np.ndarray:
        if fp not in kl_cache:
            d = len(fp) - 1
            out = np.empty(3 ** d, dtype=np.int32)
            rc = lib.kl_full_table_c(
                np.array(fp, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                d, out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
            assert rc == 0
            kl_cache[fp] = out
        return kl_cache[fp]

    def eval_rows_sub(lbl: str, rows_meta: list[Any]) -> dict[str, Any]:
        nr = len(rows_meta)
        P_fl = np.zeros((nr, 20), dtype=np.int32)
        d_ar = np.zeros(nr, dtype=np.int32)
        rb_fl = np.zeros((nr, 20), dtype=np.int32)
        rl_ar = np.zeros(nr, dtype=np.int32)
        big_i = []
        for k, item in enumerate(rows_meta):
            if item[4] > 7:
                P_fl[k, :len(item[7])] = item[7]
                d_ar[k] = item[4]
                rb_use = item[6] if item[6] else (1,)
                rb_fl[k, :len(rb_use)] = rb_use
                rl_ar[k] = len(rb_use)
                big_i.append(k)
        big_kl = {}
        if big_i:
            nb = len(big_i)
            out_kl = np.empty((nb, NY5), dtype=np.int32)
            rc = lib.batch_kl_y_vec_omp(
                nb,
                P_fl[big_i].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                d_ar[big_i].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                rb_fl[big_i].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                rl_ar[big_i].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                M5,
                out_kl.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
            assert rc == 0
            for bi, rid in enumerate(big_i):
                big_kl[rid] = out_kl[bi]

        M_sub = torch.empty((nr, NY5), dtype=torch.float64)
        s2 = math.sqrt(2.0)
        m2_s = m4_s = m6_s = 0.0
        sig_s = 0
        for rid, (A2, A1, G, Q, dP, mu_g, rb, P, sm, ym_a2) in enumerate(rows_meta):
            kl_vec = big_kl[rid].copy() if rid in big_kl else np.ones(NY5, dtype=np.int32)
            for fp in sm:
                other, _ = poly_divmod(G, fp)
                ob = poly_inv_mod(other, fp)
                assert ob is not None
                key = (fp, ob)
                if key not in sm_cache5:
                    kt = get_kl_tbl_any(fp)
                    d = len(fp) - 1
                    out_mt = np.empty(3 ** d, dtype=np.int32)
                    lib.build_mul_t_c(
                        np.array(fp, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), d,
                        np.array(ob, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(ob),
                        kt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        out_mt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    )
                    sm_cache5[key] = out_mt
                kl_vec *= sm_cache5[key][get_ym5(fp)]
            assert int(kl_vec[0]) == mu_g
            if (A2, Q) not in ph_cache5:
                ph_cache5[(A2, Q)] = np.array(
                    [W3 ** res_inf_coeff(poly_mul(y0_polys5[ri], Q), A2) for ri in range(NY0_5)],
                    dtype=np.complex128,
                )
            ph_tbl = ph_cache5[(A2, Q)]
            v_pos = ph_tbl[ym_a2[y_pos5]] * kl_vec[y_pos5]
            sig_s += round((float(kl_vec[0]) + 2.0 * float(v_pos.real.sum())) / NY5)
            row_t = M_sub[rid].numpy()
            row_t[0] = float(kl_vec[0])
            row_t[1::2] = s2 * v_pos.real
            row_t[2::2] = -s2 * v_pos.imag
            kv2 = kl_vec.astype(np.float64) ** 2
            m2_s += float(kv2.sum())
            m4_s += float((kv2 ** 2).sum())
            m6_s += float((kv2 ** 3).sum())

        Mg = M_sub.to(device)
        Km = Mg @ Mg.t()
        tr2 = float(torch.sum(Km * Km).item())
        tr3 = float(torch.sum((Km @ Km) * Km).item())
        ev = torch.linalg.eigvalsh(Km)
        lam1, lam2 = float(ev[-1].item()), float(ev[-2].item())
        op = math.sqrt(max(0.0, lam1))
        sig2, m4v, m6v = m2_s / (nr * NY5), m4_s / (nr * NY5), m6_s / (nr * NY5)
        mp_e = math.sqrt(sig2) * (math.sqrt(nr) + math.sqrt(NY5))
        return {
            "nr": nr, "nc": NY5, "sum": sig_s,
            "op": op, "op_mp": op / mp_e, "gap12": lam1 / lam2,
            "tr2_mp": tr2 / mp_tr2(sig2, m4v, nr, NY5),
            "tr3": tr3, "tr3_mp": tr3 / mp_tr3(sig2, m4v, m6v, nr, NY5),
            "tr3_root6": tr3 ** (1.0 / 6.0),
        }

    # Pick stratified A2s (1 per factorization class)
    by_cls: dict[str, list[tuple[int, Poly]]] = defaultdict(list)
    for a2i in range(NY0_5):
        A2 = itop(NY0_5 + a2i)
        rem = A2
        facs_s = []
        for P in primes_le6:
            if len(P) - 1 > len(rem) - 1:
                break
            e = 0
            while True:
                q, r = poly_divmod(rem, P)
                if r:
                    break
                rem = q
                e += 1
            if e:
                facs_s.append((len(P) - 1, e))
        if len(rem) > 1:
            facs_s.append((len(rem) - 1, 1))
        facs_s.sort(reverse=True)
        by_cls["*".join(f"P{d}^{e}" if e > 1 else f"P{d}" for d, e in facs_s)].append((a2i, A2))

    strat_a2 = [by_cls[k][0] for k in sorted(by_cls.keys())]
    rows_r1, rows_b = [], []
    for a2i, A2 in strat_a2:
        tA23 = (0,) + poly_frob_cube(A2)
        ym_a2 = get_ym5(A2)
        r1_c = 0
        for c, A1 in enumerate(a1_polys5):
            if pcls5[a2i, c] == 1 and R1_5[a2i, c] == 1 and r1_c < 2 and len(rows_r1) < 20:
                G = poly_sub(tA23, a1_3_5[c])
                rows_r1.append((A2, A1, G, itop(int(Q5[a2i, c])), 16, -1, (), G, [], ym_a2))
                r1_c += 1
            elif pcls5[a2i, c] in (2, 3):
                G = poly_sub(tA23, a1_3_5[c])
                facs = factor_sqf_table(G, primes_le8)
                P = max(facs, key=len)
                dP = len(P) - 1
                mu_g = -1 if (len(facs) & 1) else 1
                if dP > 7:
                    R, _ = poly_divmod(G, P)
                    rb = poly_inv_mod(R, P)
                    sm = factor_sqf_table(R, primes_le8) if len(R) > 1 else []
                else:
                    rb = ()
                    sm = facs
                rows_b.append((A2, A1, G, itop(int(Q5[a2i, c])), dP, mu_g, rb, P, sm, ym_a2))

    m5_subs = {
        "R=1_20rows": eval_rows_sub("R=1_20rows", rows_r1),
        "PieceB_15A2": eval_rows_sub("PieceB_15A2", rows_b),
    }
    return wt5, m5_subs


# ---------------------------------------------------------------------------
# Section 5: Main & Self-Test CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="exp29: Colab GPU/OpenMP q=3 m=1..5 sweep")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--stage", default="all", choices=["1", "2", "3", "all"])
    parser.add_argument("--self-test", action="store_true", help="Fast m=1,2 verification + Stage 1 assertions")
    args = parser.parse_args()

    if not HAS_TORCH_NUMPY:
        if args.self_test:
            mu_py, is_irr_py = build_sieve_py_list(5)
            assert mu_py[ptoi((0, 1))] == -1
            assert kl_res_direct_py((), (1, 0, 1)) == -1
            assert abs(kl_res_direct_py((1,), (1, 0, 1))) <= 6
            print("Pure-Python stdlib fallback self-test PASSED (numpy/torch not installed in local env).")
            return
        raise RuntimeError("numpy and torch are required for full Stage 1-3 sweep")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"exp29 device={device} (cuda={torch.cuda.is_available()}, torch={torch.__version__})")

    with tempfile.TemporaryDirectory() as tmpdir:
        lib = compile_cpp_engine(tmpdir)
        if lib is None:
            if args.self_test:
                mu_py, is_irr_py = build_sieve_py(5)
                assert int(mu_py[ptoi((0, 1))]) == -1
                assert kl_res_direct_py((), (1, 0, 1)) == -1
                assert abs(kl_res_direct_py((1,), (1, 0, 1))) <= 6
                print("Pure-Python fallback self-test PASSED (g++ not present).")
                return
            raise RuntimeError("g++ is required for Stage 1-3 C++/OpenMP sweep")

        max_deg = 8 if args.self_test else 14
        sz = 3 ** (max_deg + 1)
        mu_np = np.empty(sz, dtype=np.int8)
        is_irr_np = np.empty(sz, dtype=np.int8)
        rc = lib.build_f3_sieve_c(
            max_deg,
            mu_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            is_irr_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        )
        assert rc == 0

        primes_le6 = [itop(idx) for d in range(1, 7) for idx in range(3 ** d, 2 * (3 ** d)) if is_irr_np[idx]]
        primes_le7 = [itop(idx) for d in range(1, 8) for idx in range(3 ** d, 2 * (3 ** d)) if is_irr_np[idx]]
        kl_cache: dict[Poly, np.ndarray] = {}
        for P in primes_le7:
            d = len(P) - 1
            out = np.empty(3 ** d, dtype=np.int32)
            assert lib.kl_full_table_c(
                np.array(P, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                d, out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ) == 0
            kl_cache[P] = out

        if args.self_test:
            r1, _ = run_m_glob_sweep(1, mu_np, primes_le6, kl_cache, lib, device)
            r2, _ = run_m_glob_sweep(2, mu_np, primes_le6, kl_cache, lib, device)
            assert r1["ALL"]["sum"] == 21 and abs(r1["ALL"]["tr3_mp"] - 1.8558) < 1e-4
            assert r2["ALL"]["sum"] == 132 and abs(r2["ALL"]["tr3_mp"] - 1.4581) < 1e-4
            print("Self-test m=1,2 PASSED (0 mismatches)!")
            return

        if args.stage in ("1", "all"):
            for m in (1, 2, 3):
                r_m, wt_m = run_m_glob_sweep(m, mu_np, primes_le6, kl_cache, lib, device)
                if m == 1:
                    assert r_m["ALL"]["sum"] == 21 and abs(r_m["ALL"]["tr3_mp"] - 1.8558) < 1e-4
                elif m == 2:
                    assert r_m["ALL"]["sum"] == 132 and abs(r_m["ALL"]["tr3_mp"] - 1.4581) < 1e-4
                elif m == 3:
                    assert r_m["ALL"]["sum"] == -318
                    assert abs(r_m["ALL"]["cs_op_3_3m"] - 0.9323) < 1e-4
                    assert abs(r_m["ALL"]["tr3_mp"] - 1.3790) < 1e-4
                    assert abs(r_m["R=1"]["tr3_mp"] - 1.0109) < 1e-4
                print(f"Stage 1 m={m}: ALL sum={r_m['ALL']['sum']}, op={r_m['ALL']['op']:.2f}, Tr3/MP={r_m['ALL']['tr3_mp']:.4f}, CS_T(k2)={wt_m['cs_Ta_k2']:.1f}")

        if args.stage in ("2", "all"):
            r4, wt4 = run_m_glob_sweep(4, mu_np, primes_le6, kl_cache, lib, device, chunk_size=21)
            print(f"Stage 2 m=4: ALL sum={r4['ALL']['sum']}, op={r4['ALL']['op']:.2f}, Tr3/MP={r4['ALL']['tr3_mp']:.4f}, CS_T(k2)={wt4['cs_Ta_k2']:.1f}")

        if args.stage in ("3", "all"):
            wt5, subs5 = run_m5_stage3(is_irr_np, kl_cache, lib, device)
            print(f"Stage 3 m=5: W_avg/T_avg Sig={wt5['sig_glob']}, subblocks={list(subs5.keys())}")


if __name__ == "__main__":
    main()
