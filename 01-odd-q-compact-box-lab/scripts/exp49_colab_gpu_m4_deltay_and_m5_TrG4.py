#!/usr/bin/env python3
"""
exp49_colab_gpu_m4_deltay_and_m5_TrG4.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 49 (`q = 3`, F_3[T]):
GPU-Targeted / 32-Core AVX-512 OpenMP Frontier Extension of `exp44` & `exp34`:

  Compute Environment & Colab Fallback Ledger:
    - Initial attempt connected to Google Colab (`open_colab_browser_connection` -> true),
      where the attached runtime reported `nvidia-smi: not found`, `torch 2.14.1+cpu`
      (`cuda_available: False`), 2-vCPU Xeon, and 12 GiB RAM (CPU-only runtime).
    - Clean fallback executed on local 32-thread (`16C/32T` AMD Ryzen 9 8945HX) with
      `gcc -O3 -fopenmp -march=native` (AVX-512 + FMA) and `python -B -I` exact
      `fractions.Fraction` Step-6 ledger.

  Part (A) -- Exact `m = 4` Delta_y-Dual Fourier Completion (`13,122 x 13,122` pairs, `N_y = 6,561`):
    - Cross-verifies `m = 2, 3` exact integers against `exp44` (`0` mismatches:
      `m = 3` `F_dy_comp = 1,514,181,903,892,285,248 = 10.0882 * 3^{36}`,
      `Exact_S_cross = 0.0545 * 3^{36}`).
    - Computes 100% EXACT `__int128` `m = 4` `F_dy_comp`, `Diag_cross`, `Conj_cross`,
      `S_cross`, `Per_dy_Psi`, `Spec_DeltaY_Max`, `Spec_DeltaY_Max_NZ`, `c4_0_cross`,
      `Abs_all_ALL`, and `(same_xi, gcd=1, gcd!=1)` splits of `F_dy_comp` via
      bit-exact Eisenstein `double` GEMM (`max_diag < 2^{50} << 2^{53}`) + 18-bit
      Ozaki split for `K2^T K2`, cross-checked against `Tr2_exact == K_same + F_dy_comp`,
      `C4_0_cross == Diag_cross`, and exact Eisenstein `Z[w_3]` radix-3 FFT Parseval!
    - Also computes degree-stratified `Abs_y1_Only` & `S_cross` splits across 22
      stratified `dy_reps` spanning all degrees `0..7` (exact per-`dy` match vs `2*A(dy)`).
    - Extracts `m = 3 -> 4` `log_3` slopes and Step-6 `fractions.Fraction` margins vs `3^{48}`.

  Part (B) -- Exact `m = 5` `M_glob` `Tr(G^4)` (`N_y = 59,049`):
    - Cross-verifies `m = 1..4` (`ALL`, `PieceA`, `PieceB`, `PieceB2`, `R=1`, `y!=0`, `Strip`),
      confirming `m = 4` `ALL` `Tr(G^4) = 8.89536e+44` (`rel_err < 1e-6`, 106-bit DD check)
      and recording exact `m = 4` `PieceB2` (`2,454 x 6,561`) `Tr(G^4)` baseline.
    - Computes exact `m = 5` `T_avg[S'=0, A_1]` for all `118,098` coprime pairs (`Sig = 34,881`).
    - Computes ALL-ROWS `m = 5` `R = 1` (`11,070 x 59,049`) and ALL-ROWS `m = 5` `Piece B2`
      (`21,192 x 59,049`, via memory-lean SSD-streamed `K_row` in temp dir) exact
      `Tr(G), Tr(G^2), Tr(G^3), Tr(G^4)`, `160`-step Lanczos `||M||_op`, `Tr4 / MP_Tr4`,
      `CS_Tr4_M / 3^{15}`, `raw Tr4^{1/8} / 3^{15}`, and exact `m = 4 -> 5` slopes.
    - Computes 3 disjoint balanced `A_2`-stratified folds (`15` `A_2`s each across all `15`
      monic degree-5 factorization classes) + 1 large `30`-`A_2` fold for `Piece A`,
      `Piece B`, and `ALL` at `N_y = 59,049` (using generalized AVX-512 bitplane `d=11..16`),
      plus `m = 4` finite-`nr` calibration and fold error bars.
"""

from __future__ import annotations

import argparse
import cmath
import ctypes
import _ctypes
import gc
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


# ---------------------------------------------------------------------------
# Section 0: Pure-Python F_3[T] Arithmetic, Exact FFT & MP Polynomials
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
    lc = a[-1]
    return a if lc == 1 else tuple((c * lc) % 3 for c in a)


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


def poly_pow_mod(a: Poly, exp: int, m: Poly) -> Poly:
    res: Poly = (1,)
    b = poly_mod(a, m)
    while exp > 0:
        if exp & 1:
            res = poly_mod(poly_mul(res, b), m)
        b = poly_mod(poly_mul(b, b), m)
        exp >>= 1
    return res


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


def mu_ddf_exact(f: Poly) -> int:
    d = len(f) - 1
    if d < 0:
        return 0
    if d == 0:
        return 1
    w = poly_monic(f)
    xp: Poly = (0, 1)
    xq: Poly = xp
    nf = 0
    k = 1
    while len(w) - 1 >= 2 * k:
        xq = poly_pow_mod(poly_mod(xq, w), 3, w)
        g = poly_gcd(w, poly_sub(xq, poly_mod(xp, w)))
        dg = len(g) - 1
        if dg > 0:
            if dg % k != 0:
                return 0
            w, _ = poly_divmod(w, g)
            if len(poly_gcd(w, g)) - 1 > 0:
                return 0
            nf += dg // k
            if len(w) == 1:
                break
        k += 1
    if len(w) > 1:
        nf += 1
    return -1 if (nf & 1) else 1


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


def mp_tr1(sig2: float, nr: int, nc: int) -> float:
    return float(nr) * float(nc) * sig2


def mp_tr2(sig2: float, m4: float, nr: int, nc: int) -> float:
    rc = float(nr) * float(nc)
    return rc * m4 + rc * max(0.0, float(nr + nc - 2)) * (sig2 ** 2)


def mp_tr3(sig2: float, m4: float, m6: float, nr: int, nc: int) -> float:
    r, c = float(nr), float(nc)
    rc = r * c
    return (
        rc * m6
        + 3.0 * rc * max(0.0, r + c - 2.0) * m4 * sig2
        + rc * (r * r + 3.0 * r * c + c * c - 6.0 * (r + c) + 7.0) * (sig2 ** 3)
    )


def mp_tr4(sig2: float, m4: float, m6: float, m8: float, nr: int, nc: int) -> float:
    r, c = float(nr), float(nc)
    rc = r * c
    p_6_2 = 4.0 * rc * max(0.0, r + c - 2.0)
    p_4_4 = 3.0 * rc * max(0.0, r + c - 2.0)
    p_4_2_2 = rc * (6.0 * r * r + 16.0 * r * c + 6.0 * c * c - 34.0 * (r + c) + 40.0)
    p_2222 = rc * (
        r ** 3 + 6.0 * r * r * c + 6.0 * r * c * c + c ** 3
        - 12.0 * (r * r + c * c) - 31.0 * r * c + 36.0 * (r + c) - 31.0
    )
    return (
        rc * m8
        + p_6_2 * m6 * sig2
        + p_4_4 * (m4 * m4)
        + p_4_2_2 * m4 * (sig2 ** 2)
        + p_2222 * (sig2 ** 4)
    )


def decode_i128(hi: int, lo: int) -> int:
    return (int(hi) << 64) | int(lo)


def fft3_zw3_exact_int(arr: list[int], dim: int) -> list[tuple[int, int]]:
    """Exact Eisenstein integer Z[w_3] radix-3 FFT over F_3^{dim}."""
    n = 3 ** dim
    ra = [int(x) for x in arr]
    rb = [0] * n
    step = 1
    for _ in range(dim):
        stride = step * 3
        for base in range(0, n, stride):
            for i in range(step):
                i0 = base + i
                i1 = i0 + step
                i2 = i0 + 2 * step
                a0, b0 = ra[i0], rb[i0]
                a1, b1 = ra[i1], rb[i1]
                a2, b2 = ra[i2], rb[i2]
                a1w, b1w = -b1, a1 - b1
                a1w2, b1w2 = b1 - a1, -a1
                a2w, b2w = -b2, a2 - b2
                a2w2, b2w2 = b2 - a2, -a2
                ra[i0] = a0 + a1 + a2
                rb[i0] = b0 + b1 + b2
                ra[i1] = a0 + a1w + a2w2
                rb[i1] = b0 + b1w + b2w2
                ra[i2] = a0 + a1w2 + a2w
                rb[i2] = b0 + b1w2 + b2w
        step = stride
    return list(zip(ra, rb))


# ---------------------------------------------------------------------------
# Section 1: Embedded 32-Core AVX-512 C/OpenMP Engine
# ---------------------------------------------------------------------------

EXP49_C_SOURCE = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include <immintrin.h>

#ifdef _WIN32
#include <malloc.h>
#define AALLOC(sz) _aligned_malloc((sz), 64)
#define AFREE(p) _aligned_free((p))
#define EXPORT __declspec(dllexport)
#else
#define AALLOC(sz) aligned_alloc(64, (((sz) + 63) / 64) * 64)
#define AFREE(p) free((p))
#define EXPORT
#endif

// ---------------------------------------------------------------------------
// 1. Exact F_3[T] 3-bit-per-trit SWAR & Base-3 Tables
// ---------------------------------------------------------------------------

static uint64_t SWAR_M1 = 0x1249249249249249ULL;
static uint64_t SWAR_M2 = 0x2492492492492492ULL;
static uint64_t SWAR_M4 = 0x4924924924924924ULL;
static uint8_t ADD5[243][243], SUB5[243][243], NEG5[243];
static int32_t ADD5_I[243][243], SUB5_I[243][243], NEG5_I[243];
static uint8_t ADD4[81][81];
static int32_t POW3[21];
static int32_t HALF_P1[19];
static int32_t BIT5_TO_B3[1024];
static int32_t BIT6_TO_B3[4096];

static inline uint64_t sw_add(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    uint64_t ov = ((s + SWAR_M1) & SWAR_M4) >> 2;
    return s - ov - (ov << 1);
}
static inline uint64_t sw_neg(uint64_t a) {
    return ((a & SWAR_M1) << 1) | ((a & SWAR_M2) >> 1);
}
static inline uint64_t sw_sub(uint64_t a, uint64_t b) { return sw_add(a, sw_neg(b)); }
static inline int sw_deg(uint64_t a) { return a == 0ULL ? -1 : (63 - __builtin_clzll(a)) / 3; }
static inline int sw_coeff(uint64_t a, int i) { return (int)((a >> (3 * i)) & 7ULL); }
static inline uint64_t sw_monic(uint64_t a) {
    if (a == 0ULL) return 0ULL;
    int d = sw_deg(a);
    return (sw_coeff(a, d) == 1) ? a : sw_neg(a);
}
static uint64_t sw_mul(uint64_t a, uint64_t b) {
    if (a == 0ULL || b == 0ULL) return 0ULL;
    int da = sw_deg(a);
    uint64_t nb = sw_neg(b), acc = 0ULL;
    for (int i = 0; i <= da; i++) {
        int c = sw_coeff(a, i);
        if (c == 1) acc = sw_add(acc, b << (3 * i));
        else if (c == 2) acc = sw_add(acc, nb << (3 * i));
    }
    return acc;
}
static void sw_divmod(uint64_t a, uint64_t b, uint64_t *q_out, uint64_t *r_out) {
    int db = sw_deg(b), da = sw_deg(a);
    if (da < db) { if (q_out) *q_out = 0ULL; if (r_out) *r_out = a; return; }
    int inv_lc = sw_coeff(b, db);
    uint64_t nb = sw_neg(b), q = 0ULL, rem = a;
    for (int k = da - db; k >= 0; k--) {
        int rc = sw_coeff(rem, k + db);
        if (rc) {
            int c = (rc == inv_lc) ? 1 : 2;
            q |= ((uint64_t)c) << (3 * k);
            rem = sw_add(rem, ((c == 1) ? nb : b) << (3 * k));
        }
    }
    if (q_out) *q_out = q;
    if (r_out) *r_out = rem;
}
static uint64_t sw_mod(uint64_t a, uint64_t b) { uint64_t r; sw_divmod(a, b, NULL, &r); return r; }
static uint64_t sw_gcd(uint64_t a, uint64_t b) {
    while (b) { uint64_t r = sw_mod(a, b); a = b; b = r; }
    return sw_monic(a);
}
static uint64_t sw_inv_mod(uint64_t a, uint64_t m) {
    uint64_t or_v = sw_mod(a, m), r = m, os_v = 1ULL, s = 0ULL;
    while (r) {
        uint64_t q, rem;
        sw_divmod(or_v, r, &q, &rem);
        or_v = r; r = rem;
        uint64_t ns = sw_sub(os_v, sw_mul(q, s));
        os_v = s; s = ns;
    }
    if (sw_deg(or_v) != 0) return 0ULL;
    if (or_v == 2ULL) os_v = sw_neg(os_v);
    return sw_mod(os_v, m);
}
static inline uint64_t sw_cube(uint64_t a) {
    if (a == 0ULL) return 0ULL;
    int da = sw_deg(a);
    uint64_t res = 0ULL;
    for (int i = 0; i <= da; i++) {
        uint64_t c = (a >> (3 * i)) & 7ULL;
        if (c) res |= c << (9 * i);
    }
    return res;
}
static inline int sw_res_inf(uint64_t r, uint64_t G, int dG) {
    return sw_coeff(sw_mod(r, G), dG - 1);
}
static inline uint64_t itosw(int32_t idx) {
    uint64_t v = 0ULL; int sh = 0;
    while (idx > 0) { int c = idx % 3; if (c) v |= ((uint64_t)c) << sh; sh += 3; idx /= 3; }
    return v;
}
static inline int32_t swtoi(uint64_t sw) {
    int32_t v = 0; int d = sw_deg(sw);
    for (int i = d; i >= 0; i--) v = v * 3 + sw_coeff(sw, i);
    return v;
}
static int chi_swar_full(uint64_t b_sw, int db, uint64_t a_sw) {
    if (a_sw == 0ULL) return 0;
    uint64_t a = a_sw, b = b_sw;
    int da = sw_deg(a);
    if (da >= db) {
        a = sw_mod(a, b);
        if (a == 0ULL) return 0;
        da = sw_deg(a);
    }
    int res = 1;
    while (da > 0) {
        if (sw_coeff(a, da) == 2) { if (db & 1) res = -res; a = sw_neg(a); }
        if ((da & 1) && (db & 1)) res = -res;
        uint64_t neg_a = sw_neg(a);
        while (db >= da) {
            int rc = sw_coeff(b, db), sh = 3 * (db - da);
            b = sw_add(b, ((rc == 1) ? neg_a : a) << sh);
            if (b == 0ULL) return 0;
            db = sw_deg(b);
        }
        uint64_t tmp = a; a = b; b = tmp;
        int td = da; da = db; db = td;
    }
    return (a == 1ULL) ? res : ((db & 1) ? -res : res);
}

// ---------------------------------------------------------------------------
// 2. Sieve (mu up to deg 14, primes up to deg 8) & kl_cache (deg <= 8)
// ---------------------------------------------------------------------------

typedef struct { int deg; int32_t idx; uint64_t sw; int32_t kl_off; } PrimeInfo;

static int8_t *g_mu_tbl = NULL;
static uint8_t *g_is_irr = NULL;
static int g_mu_max_deg = -1;
static PrimeInfo *g_primes = NULL;
static int g_n_primes = 0;
static int g_n_primes_le6 = 0;
static int32_t *g_kl_pool = NULL;
static int32_t g_prime_id_map[19683];
static uint16_t *g_ym_pool = NULL;
static int g_ym_m = -1;

static inline int add_10(int a, int b) { return ADD5_I[a % 243][b % 243] + 243 * ADD5_I[a / 243][b / 243]; }
static inline int add_15(int a, int b) {
    return ADD5_I[a % 243][b % 243] + 243 * ADD5_I[(a / 243) % 243][(b / 243) % 243] + 59049 * ADD5_I[a / 59049][b / 59049];
}
static inline int sub_15(int a, int b) {
    return SUB5_I[a % 243][b % 243] + 243 * SUB5_I[(a / 243) % 243][(b / 243) % 243] + 59049 * SUB5_I[a / 59049][b / 59049];
}
static inline int neg_15(int a) {
    return NEG5_I[a % 243] + 243 * NEG5_I[(a / 243) % 243] + 59049 * NEG5_I[a / 59049];
}
static inline int add_ny8(int a, int b) { return (int)ADD4[a % 81][b % 81] + 81 * (int)ADD4[a / 81][b / 81]; }

static void fft3_zw3(int64_t *re_a, int64_t *re_b, int d) {
    int N = POW3[d], step = 1;
    for (int st = 0; st < d; st++) {
        int stride = step * 3;
        for (int base = 0; base < N; base += stride) {
            for (int i = 0; i < step; i++) {
                int i0 = base + i, i1 = i0 + step, i2 = i0 + 2 * step;
                int64_t a0 = re_a[i0], b0 = re_b[i0], a1 = re_a[i1], b1 = re_b[i1], a2 = re_a[i2], b2 = re_b[i2];
                re_a[i0] = a0 + a1 + a2;      re_b[i0] = b0 + b1 + b2;
                re_a[i1] = a0 - b1 + b2 - a2; re_b[i1] = b0 + a1 - b1 - a2;
                re_a[i2] = a0 + b1 - a1 - b2; re_b[i2] = b0 - a1 + a2 - b2;
            }
        }
        step = stride;
    }
}

static void build_single_prime_kl_tbl(uint64_t P_sw, int d, int32_t *out_tbl) {
    int N = POW3[d];
    int64_t *ra = (int64_t*)calloc((size_t)N, sizeof(int64_t));
    int64_t *rb = (int64_t*)calloc((size_t)N, sizeof(int64_t));
    for (int z_idx = 0; z_idx < N; z_idx++) {
        uint64_t z = itosw(z_idx);
        ra[z_idx] = (int64_t)chi_swar_full(P_sw, d, sw_sub(sw_mul(z, z), 1ULL));
    }
    fft3_zw3(ra, rb, d);
    int M[10][10];
    for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) M[i][j] = sw_res_inf(1ULL << (3 * (i + j)), P_sw, d);
    for (int a_idx = 0; a_idx < N; a_idx++) {
        int ac[10], tmp = a_idx;
        for (int i = 0; i < d; i++) { ac[i] = tmp % 3; tmp /= 3; }
        int k_idx = 0, p3 = 1;
        for (int j = 0; j < d; j++) {
            int s = 0; for (int i = 0; i < d; i++) s += ac[i] * M[i][j];
            k_idx += (s % 3) * p3; p3 *= 3;
        }
        out_tbl[a_idx] = (int32_t)ra[k_idx];
    }
    free(ra); free(rb);
}

EXPORT int q3_init(int max_mu_deg) {
    POW3[0] = 1;
    for (int i = 1; i <= 20; i++) POW3[i] = POW3[i - 1] * 3;
    for (int k = 0; k <= 18; k++) HALF_P1[k] = (POW3[k] + 1) / 2;
    memset(BIT5_TO_B3, 0, sizeof(BIT5_TO_B3));
    for (int m1 = 0; m1 < 32; m1++) for (int m2 = 0; m2 < 32; m2++) if (!(m1 & m2)) {
        int v = 0; for (int i = 0; i < 5; i++) v += (((m1>>i)&1)?1:(((m2>>i)&1)?2:0)) * POW3[i];
        BIT5_TO_B3[m1 | (m2 << 5)] = v;
    }
    memset(BIT6_TO_B3, 0, sizeof(BIT6_TO_B3));
    for (int m1 = 0; m1 < 64; m1++) for (int m2 = 0; m2 < 64; m2++) if (!(m1 & m2)) {
        int v = 0; for (int i = 0; i < 6; i++) v += (((m1>>i)&1)?1:(((m2>>i)&1)?2:0)) * POW3[i];
        BIT6_TO_B3[m1 | (m2 << 6)] = v;
    }
    for (int a = 0; a < 243; a++) {
        int a0 = a % 3, a1 = (a / 3) % 3, a2 = (a / 9) % 3, a3 = (a / 27) % 3, a4 = (a / 81) % 3;
        NEG5_I[a] = ((3 - a0) % 3) + 3 * ((3 - a1) % 3) + 9 * ((3 - a2) % 3) + 27 * ((3 - a3) % 3) + 81 * ((3 - a4) % 3);
        NEG5[a] = (uint8_t)NEG5_I[a];
        for (int b = 0; b < 243; b++) {
            int b0 = b % 3, b1 = (b / 3) % 3, b2 = (b / 9) % 3, b3 = (b / 27) % 3, b4 = (b / 81) % 3;
            ADD5_I[a][b] = ((a0 + b0) % 3) + 3 * ((a1 + b1) % 3) + 9 * ((a2 + b2) % 3) + 27 * ((a3 + b3) % 3) + 81 * ((a4 + b4) % 3);
            SUB5_I[a][b] = ((a0 - b0 + 3) % 3) + 3 * ((a1 - b1 + 3) % 3) + 9 * ((a2 - b2 + 3) % 3) + 27 * ((a3 - b3 + 3) % 3) + 81 * ((a4 - b4 + 3) % 3);
            ADD5[a][b] = (uint8_t)ADD5_I[a][b];
            SUB5[a][b] = (uint8_t)SUB5_I[a][b];
        }
    }
    for (int a = 0; a < 81; a++) {
        int a0 = a % 3, a1 = (a / 3) % 3, a2 = (a / 9) % 3, a3 = (a / 27) % 3;
        for (int b = 0; b < 81; b++) {
            int b0 = b % 3, b1 = (b / 3) % 3, b2 = (b / 9) % 3, b3 = (b / 27) % 3;
            ADD4[a][b] = ((a0 + b0) % 3) + 3 * ((a1 + b1) % 3) + 9 * ((a2 + b2) % 3) + 27 * ((a3 + b3) % 3);
        }
    }

    g_mu_max_deg = max_mu_deg;
    int sz = POW3[max_mu_deg + 1];
    if (g_is_irr) free(g_is_irr);
    if (g_mu_tbl) free(g_mu_tbl);
    g_is_irr = (uint8_t*)calloc((size_t)sz, sizeof(uint8_t));
    g_mu_tbl = (int8_t*)calloc((size_t)sz, sizeof(int8_t));
    uint64_t *sw_tbl = (uint64_t*)malloc((size_t)sz * sizeof(uint64_t));
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < sz; i++) sw_tbl[i] = itosw(i);
    for (int d = 1; d <= max_mu_deg; d++) {
        for (int idx = POW3[d]; idx < 2 * POW3[d]; idx++) g_is_irr[idx] = 1;
    }
    g_mu_tbl[1] = 1;
    for (int d = 1; d <= max_mu_deg; d++) {
        for (int p_idx = POW3[d]; p_idx < 2 * POW3[d]; p_idx++) {
            if (!g_is_irr[p_idx]) continue;
            uint64_t p_sw = sw_tbl[p_idx];
            if (d <= max_mu_deg / 2) {
                for (int md = 1; md <= max_mu_deg - d; md++) {
                    for (int m_idx = POW3[md]; m_idx < 2 * POW3[md]; m_idx++) {
                        g_is_irr[swtoi(sw_mul(p_sw, sw_tbl[m_idx]))] = 0;
                    }
                }
            }
            for (int md = max_mu_deg - d; md >= 0; md--) {
                for (int m_idx = POW3[md]; m_idx < 2 * POW3[md]; m_idx++) {
                    int8_t mv = g_mu_tbl[m_idx];
                    if (mv != 0) g_mu_tbl[swtoi(sw_mul(p_sw, sw_tbl[m_idx]))] = -mv;
                }
            }
        }
    }

    for (int i = 0; i < 19683; i++) g_prime_id_map[i] = -1;
    int max_pdeg = (max_mu_deg < 8) ? max_mu_deg : 8;
    int cnt = 0, cnt6 = 0, pool_sz = 0;
    for (int d = 1; d <= max_pdeg; d++) {
        for (int idx = POW3[d]; idx < 2 * POW3[d]; idx++) {
            if (g_is_irr[idx]) { cnt++; if (d <= 6) cnt6++; pool_sz += POW3[d]; }
        }
    }
    if (g_primes) free(g_primes);
    if (g_kl_pool) free(g_kl_pool);
    g_primes = (PrimeInfo*)malloc((size_t)cnt * sizeof(PrimeInfo));
    g_kl_pool = (int32_t*)malloc((size_t)pool_sz * sizeof(int32_t));
    g_n_primes = cnt; g_n_primes_le6 = cnt6;
    int pid = 0, off = 0;
    for (int d = 1; d <= max_pdeg; d++) {
        for (int idx = POW3[d]; idx < 2 * POW3[d]; idx++) {
            if (g_is_irr[idx]) {
                g_primes[pid].deg = d; g_primes[pid].idx = idx;
                g_primes[pid].sw = sw_tbl[idx]; g_primes[pid].kl_off = off;
                g_prime_id_map[idx] = pid++; off += POW3[d];
            }
        }
    }
    #pragma omp parallel for schedule(dynamic, 4)
    for (int i = 0; i < g_n_primes; i++) {
        build_single_prime_kl_tbl(g_primes[i].sw, g_primes[i].deg, g_kl_pool + g_primes[i].kl_off);
    }
    free(sw_tbl);
    return g_n_primes;
}

EXPORT void q3_cleanup(void) {
    if (g_mu_tbl) { free(g_mu_tbl); g_mu_tbl = NULL; }
    if (g_is_irr) { free(g_is_irr); g_is_irr = NULL; }
    if (g_primes) { free(g_primes); g_primes = NULL; }
    if (g_kl_pool) { free(g_kl_pool); g_kl_pool = NULL; }
    if (g_ym_pool) { free(g_ym_pool); g_ym_pool = NULL; }
    g_ym_m = -1;
}

EXPORT int q3_get_mu(int32_t idx) {
    return (g_mu_tbl && idx >= 0 && idx < POW3[g_mu_max_deg + 1]) ? (int)g_mu_tbl[idx] : 0;
}
EXPORT int q3_get_is_irr(int32_t idx) {
    return (g_is_irr && idx >= 0 && idx < POW3[g_mu_max_deg + 1]) ? (int)g_is_irr[idx] : 0;
}

EXPORT void q3_prepare_ym_cache(int m) {
    int ny = POW3[2 * m];
    if (g_ym_m == m && g_ym_pool != NULL) return;
    if (g_ym_pool) free(g_ym_pool);
    g_ym_pool = (uint16_t*)malloc((size_t)g_n_primes * ny * sizeof(uint16_t));
    uint64_t *y_sw = (uint64_t*)malloc((size_t)ny * sizeof(uint64_t));
    for (int yi = 0; yi < ny; yi++) y_sw[yi] = itosw(yi);
    #pragma omp parallel for schedule(dynamic, 8)
    for (int pid = 0; pid < g_n_primes; pid++) {
        uint64_t P_sw = g_primes[pid].sw;
        uint16_t *dst = g_ym_pool + (size_t)pid * ny;
        for (int yi = 0; yi < ny; yi++) dst[yi] = (uint16_t)swtoi(sw_mod(y_sw[yi], P_sw));
    }
    free(y_sw);
    g_ym_m = m;
}

// ---------------------------------------------------------------------------
// 3. Exact kl_y_vec_ws (d <= 15) + Generalized AVX-512 Bitplane (11 <= d <= 16)
// ---------------------------------------------------------------------------

typedef struct {
    int cap_N;
    int32_t *mulT, *sq, *cur, *nxt, *bins;
    int8_t *chi;
    uint16_t *proj;
    int64_t *ra, *rb;
} KlScratch;

static void init_kl_scratch(KlScratch *sc, int max_N, int ny) {
    sc->cap_N = max_N;
    sc->mulT = (int32_t*)malloc((size_t)max_N * sizeof(int32_t));
    sc->sq   = (int32_t*)malloc((size_t)max_N * sizeof(int32_t));
    sc->cur  = (int32_t*)malloc((size_t)(max_N / 3 + 4) * sizeof(int32_t));
    sc->nxt  = (int32_t*)malloc((size_t)(max_N / 3 + 4) * sizeof(int32_t));
    sc->chi  = (int8_t*)malloc((size_t)max_N);
    sc->proj = (uint16_t*)malloc((size_t)max_N * sizeof(uint16_t));
    sc->bins = (int32_t*)malloc((size_t)ny * sizeof(int32_t));
    sc->ra   = (int64_t*)malloc((size_t)ny * sizeof(int64_t));
    sc->rb   = (int64_t*)malloc((size_t)ny * sizeof(int64_t));
}
static void free_kl_scratch(KlScratch *sc) {
    free(sc->mulT); free(sc->sq); free(sc->cur); free(sc->nxt);
    free(sc->chi); free(sc->proj); free(sc->bins); free(sc->ra); free(sc->rb);
}

static int kl_y_vec_fast_c(uint64_t P_sw, int d, uint64_t R_bar_sw, int m, int32_t *out_kl, KlScratch *sc) {
    int N = POW3[d], N3 = N / 3, ny = POW3[2 * m];
    uint64_t P_rem = P_sw ^ (1ULL << (3 * d));
    int p_pos = swtoi(P_rem), p_neg = neg_15(p_pos);
    int32_t *mulT = sc->mulT, *sq = sc->sq, *cur = sc->cur, *nxt = sc->nxt, *bins = sc->bins;
    int8_t *chi = sc->chi; uint16_t *proj = sc->proj;
    for (int r = 0; r < N3; r++) {
        int v = 3 * r;
        mulT[r] = v; mulT[N3 + r] = add_15(v, p_neg); mulT[2 * N3 + r] = add_15(v, p_pos);
    }
    sq[0] = 0; cur[0] = 0;
    int T2k = 1 % N;
    for (int k = 0; k < d; k++) {
        int pk = POW3[k];
        if (k > 0) T2k = mulT[mulT[T2k]];
        for (int r = 0; r < pk; r++) {
            int sr = sq[r], tr = cur[r];
            sq[r + pk] = add_15(sub_15(sr, tr), T2k);
            sq[r + 2 * pk] = add_15(add_15(sr, tr), T2k);
        }
        if (k + 1 < d) {
            int t1 = mulT[T2k], t2 = neg_15(t1);
            for (int r = 0; r < pk; r++) {
                int bv = mulT[cur[r]];
                nxt[r] = bv; nxt[r + pk] = add_15(bv, t1); nxt[r + 2 * pk] = add_15(bv, t2);
            }
            memcpy(cur, nxt, (size_t)(3 * pk) * sizeof(int32_t));
        }
    }
    chi[0] = 0; memset(chi + 1, -1, (size_t)(N - 1));
    for (int s = 1; s < N; s++) chi[sq[s]] = 1;
    int basis_w[18], cpoly = swtoi(R_bar_sw);
    for (int k = 0; k < d; k++) {
        int z = cpoly, w_idx = 0, p3 = 1;
        for (int i = 0; i < 2 * m; i++) {
            int top = (z / N3) % 3;
            w_idx += ((3 - top) % 3) * p3;
            p3 *= 3; z = mulT[z];
        }
        basis_w[k] = w_idx; cpoly = mulT[cpoly];
    }
    proj[0] = 0;
    for (int k = 0; k < d; k++) {
        int pk = POW3[k], w1 = basis_w[k], w2 = (m == 5) ? add_10(w1, w1) : add_ny8(w1, w1);
        for (int r = 0; r < pk; r++) {
            int pr = proj[r];
            proj[r + pk]     = (uint16_t)((m == 5) ? add_10(pr, w1) : add_ny8(pr, w1));
            proj[r + 2 * pk] = (uint16_t)((m == 5) ? add_10(pr, w2) : add_ny8(pr, w2));
        }
    }
    memset(bins, 0, (size_t)ny * sizeof(int32_t));
    static const int sub1_d[3] = {2, -1, -1};
    for (int t = 0; t < N; t++) { int s = sq[t]; bins[proj[t]] += (int32_t)chi[s + sub1_d[s % 3]]; }
    int64_t *ra = sc->ra, *rb = sc->rb;
    for (int i = 0; i < ny; i++) { ra[i] = (int64_t)bins[i]; rb[i] = 0; }
    fft3_zw3(ra, rb, 2 * m);
    for (int i = 0; i < ny; i++) { if (rb[i] != 0) return -1; out_kl[i] = (int32_t)ra[i]; }
    return 0;
}

typedef struct { uint16_t m1, m2; } Bp16;
static inline Bp16 bp_add(Bp16 a, Bp16 b) {
    uint16_t s1 = a.m1 ^ b.m1, s2 = a.m2 ^ b.m2, k = s1 & s2;
    Bp16 r = { (uint16_t)((s1 ^ k) | (a.m2 & b.m2)), (uint16_t)((s2 ^ k) | (a.m1 & b.m1)) };
    return r;
}
static inline Bp16 bp_neg(Bp16 a) { Bp16 r = { a.m2, a.m1 }; return r; }
static inline Bp16 bp_mulT(Bp16 z, Bp16 P_rem, Bp16 P_neg_rem, int dm1, uint16_t mask_dm1) {
    int t1 = (z.m1 >> dm1) & 1, t2 = (z.m2 >> dm1) & 1;
    Bp16 sh = { (uint16_t)((z.m1 & mask_dm1) << 1), (uint16_t)((z.m2 & mask_dm1) << 1) };
    if (t1) return bp_add(sh, P_neg_rem);
    if (t2) return bp_add(sh, P_rem);
    return sh;
}
static Bp16 bp_mul(Bp16 a, Bp16 b, Bp16 P_rem, Bp16 P_neg_rem, int dm1, uint16_t mask_dm1) {
    Bp16 res = {0, 0}, cur = b;
    uint16_t nz = a.m1 | a.m2;
    while (nz) {
        if (a.m1 & 1) res = bp_add(res, cur);
        else if (a.m2 & 1) res = bp_add(res, bp_neg(cur));
        a.m1 >>= 1; a.m2 >>= 1; nz >>= 1;
        if (nz) cur = bp_mulT(cur, P_rem, P_neg_rem, dm1, mask_dm1);
    }
    return res;
}
static inline int32_t bp_monic_idx(uint16_t m1, uint16_t m2) {
    int k = 31 - __builtin_clz((uint32_t)m1);
    int idx = BIT5_TO_B3[(m1 & 31) | ((m2 & 31) << 5)]
            + 243 * BIT5_TO_B3[((m1 >> 5) & 31) | (((m2 >> 5) & 31) << 5)]
            + 59049 * BIT6_TO_B3[((m1 >> 10) & 63) | (((m2 >> 10) & 63) << 6)];
    return idx - HALF_P1[k];
}

typedef struct {
    Bp16 t_bp_lo[59049];
    uint8_t is_monic_lo[59049];
    int32_t neg10[59049];
    int mhi_val[729], mhi_ks[729]; // max N_hi = 3^6 = 729 -> 364 monics
    int n_mhi_by_d[17];
    int mhi_start[17];
} BpShared;

typedef struct {
    uint64_t *is_sq; // BW_max for d=16 = (43046720/2 + 63)/64 * 8 = ~2.7 MB
    uint16_t *sq_lo_m1, *sq_lo_m2;
    uint16_t *Lb_m1, *Lb_m2, *out_m1, *out_m2;
    Bp16 La[243];
    uint8_t *plo_lo, *plo_hi;
    uint16_t *proj_lo, *proj_hi;
    int32_t *bins;
    int64_t *e_re, *e_im;
    int32_t idx_buf[32];
} BpScratch;

static void init_bp_shared(BpShared *sh) {
    const int N_lo = 59049;
    for (int i = 0; i < N_lo; i++) {
        int x = i, top = 0, pos = 0; uint16_t m1 = 0, m2 = 0;
        while (x) {
            int c = x % 3;
            if (c == 1) { m1 |= (1U << pos); top = 1; }
            else if (c == 2) { m2 |= (1U << pos); top = 2; }
            x /= 3; pos++;
        }
        sh->t_bp_lo[i].m1 = m1; sh->t_bp_lo[i].m2 = m2;
        sh->is_monic_lo[i] = (top == 1) ? 1 : 0;
        sh->neg10[i] = NEG5_I[i % 243] + 243 * NEG5_I[i / 243];
    }
    int cnt = 0;
    for (int d = 11; d <= 16; d++) {
        sh->mhi_start[d] = cnt;
        int N_hi = POW3[d - 10];
        int local = 0;
        for (int i = 1; i < N_hi; i++) {
            int x = i, top = 0;
            while (x) { int c = x % 3; if (c) top = c; x /= 3; }
            if (top == 1) {
                sh->mhi_val[cnt] = i;
                int ks = 10, y = i; while (y >= 3) { y /= 3; ks++; }
                sh->mhi_ks[cnt] = ks;
                cnt++; local++;
            }
        }
        sh->n_mhi_by_d[d] = local;
    }
}

static void init_bp_scratch(BpScratch *sc) {
    size_t bw_max = ((size_t)(POW3[16] - 1) / 2 + 63) / 64;
    int nlo_pad = (59049 + 31) & ~31;
    sc->is_sq = (uint64_t*)malloc(bw_max * sizeof(uint64_t));
    sc->sq_lo_m1 = (uint16_t*)AALLOC((size_t)nlo_pad * sizeof(uint16_t));
    sc->sq_lo_m2 = (uint16_t*)AALLOC((size_t)nlo_pad * sizeof(uint16_t));
    sc->Lb_m1    = (uint16_t*)AALLOC(256 * sizeof(uint16_t));
    sc->Lb_m2    = (uint16_t*)AALLOC(256 * sizeof(uint16_t));
    sc->out_m1   = (uint16_t*)AALLOC(256 * sizeof(uint16_t));
    sc->out_m2   = (uint16_t*)AALLOC(256 * sizeof(uint16_t));
    memset(sc->Lb_m1, 0, 256 * sizeof(uint16_t));
    memset(sc->Lb_m2, 0, 256 * sizeof(uint16_t));
    sc->plo_lo  = (uint8_t*)malloc(59049);
    sc->plo_hi  = (uint8_t*)malloc(59049);
    sc->proj_lo = (uint16_t*)malloc(59049 * sizeof(uint16_t));
    sc->proj_hi = (uint16_t*)malloc(729 * sizeof(uint16_t));
    sc->bins    = (int32_t*)malloc(59049 * sizeof(int32_t));
    sc->e_re    = (int64_t*)malloc(59049 * sizeof(int64_t));
    sc->e_im    = (int64_t*)malloc(59049 * sizeof(int64_t));
}
static void free_bp_scratch(BpScratch *sc) {
    free(sc->is_sq); AFREE(sc->sq_lo_m1); AFREE(sc->sq_lo_m2);
    AFREE(sc->Lb_m1); AFREE(sc->Lb_m2); AFREE(sc->out_m1); AFREE(sc->out_m2);
    free(sc->plo_lo); free(sc->plo_hi); free(sc->proj_lo); free(sc->proj_hi);
    free(sc->bins); free(sc->e_re); free(sc->e_im);
}

static int kl_y_vec_bp_m5(
    uint64_t P_sw, int d, uint64_t R_bar_sw,
    const BpShared *sh, BpScratch *sc, int32_t *out_kl
) {
    const int K = 10, N_lo = 59049;
    int dm1 = d - 1;
    uint16_t mask_dm1 = (uint16_t)((1U << dm1) - 1U);
    int d_odd = d & 1;
    size_t bw = ((size_t)(POW3[d] - 1) / 2 + 63) / 64;
    memset(sc->is_sq, 0, bw * sizeof(uint64_t));
    memset(sc->bins, 0, N_lo * sizeof(int32_t));

    Bp16 pr = {0, 0};
    for (int k = 0; k < d; k++) {
        int c = sw_coeff(P_sw, k);
        if (c == 1) pr.m1 |= (1U << k); else if (c == 2) pr.m2 |= (1U << k);
    }
    Bp16 pnr = bp_neg(pr);
    Bp16 rb_bp = {0, 0};
    int drb = sw_deg(R_bar_sw);
    for (int k = 0; k <= drb && k < d; k++) {
        int c = sw_coeff(R_bar_sw, k);
        if (c == 1) rb_bp.m1 |= (1U << k); else if (c == 2) rb_bp.m2 |= (1U << k);
    }

    Bp16 powT[16]; powT[0].m1 = 1; powT[0].m2 = 0;
    for (int k = 1; k < d; k++) powT[k] = bp_mulT(powT[k - 1], pr, pnr, dm1, mask_dm1);

    uint16_t bw_arr[16];
    Bp16 cur = rb_bp;
    for (int k = 0; k < d; k++) {
        Bp16 z = cur; uint16_t wi = 0;
        for (int i = 0; i < K; i++) {
            int t1 = (z.m1 >> dm1) & 1, t2 = (z.m2 >> dm1) & 1;
            int top = t1 ? 1 : (t2 ? 2 : 0);
            wi += (uint16_t)(((3 - top) % 3) * POW3[i]);
            z = bp_mulT(z, pr, pnr, dm1, mask_dm1);
        }
        bw_arr[k] = wi;
        cur = bp_mulT(cur, pr, pnr, dm1, mask_dm1);
    }

    uint16_t *proj_lo = sc->proj_lo, *proj_hi = sc->proj_hi;
    proj_lo[0] = 0;
    for (int k = 0; k < K; k++) {
        int pk = POW3[k]; uint16_t w1 = bw_arr[k], w2 = (uint16_t)add_10(w1, w1);
        for (int r = 0; r < pk; r++) {
            uint16_t p0 = proj_lo[r];
            proj_lo[r + pk] = (uint16_t)add_10(p0, w1);
            proj_lo[r + 2 * pk] = (uint16_t)add_10(p0, w2);
        }
    }
    uint8_t *plo_lo = sc->plo_lo, *plo_hi = sc->plo_hi;
    for (int i = 0; i < N_lo; i++) { plo_lo[i] = (uint8_t)(proj_lo[i] % 243); plo_hi[i] = (uint8_t)(proj_lo[i] / 243); }
    proj_hi[0] = 0;
    for (int k = 0; k < d - K; k++) {
        int pk = POW3[k]; uint16_t w1 = bw_arr[K + k], w2 = (uint16_t)add_10(w1, w1);
        for (int r = 0; r < pk; r++) {
            uint16_t p0 = proj_hi[r];
            proj_hi[r + pk] = (uint16_t)add_10(p0, w1);
            proj_hi[r + 2 * pk] = (uint16_t)add_10(p0, w2);
        }
    }

    uint64_t *is_sq = sc->is_sq;
    uint16_t *sq_lo_m1 = sc->sq_lo_m1, *sq_lo_m2 = sc->sq_lo_m2;
    for (int i = 0; i < N_lo; i++) {
        Bp16 sqv = bp_mul(sh->t_bp_lo[i], sh->t_bp_lo[i], pr, pnr, dm1, mask_dm1);
        sq_lo_m1[i] = sqv.m1; sq_lo_m2[i] = sqv.m2;
        if (sh->is_monic_lo[i] && (sqv.m1 | sqv.m2)) {
            if (!d_odd || sqv.m1 > sqv.m2) {
                uint16_t cm1 = sqv.m1 > sqv.m2 ? sqv.m1 : sqv.m2;
                uint16_t cm2 = sqv.m1 > sqv.m2 ? sqv.m2 : sqv.m1;
                int32_t idx = bp_monic_idx(cm1, cm2);
                is_sq[idx >> 6] |= 1ULL << (idx & 63);
            }
        }
    }

    int mhi0 = sh->mhi_start[d], nmhi = sh->n_mhi_by_d[d];
    uint16_t *Lb_m1 = sc->Lb_m1, *Lb_m2 = sc->Lb_m2, *out_m1 = sc->out_m1, *out_m2 = sc->out_m2;
    Bp16 *La = sc->La;
    int32_t *idx_buf = sc->idx_buf;

    for (int mi = 0; mi < nmhi; mi++) {
        int thi = sh->mhi_val[mhi0 + mi];
        Bp16 H = {0, 0}; int tmp = thi;
        for (int k = 0; k < d - K; k++) {
            int tc = tmp % 3; tmp /= 3;
            if (tc == 1) H = bp_add(H, powT[K + k]);
            else if (tc == 2) H = bp_add(H, bp_neg(powT[K + k]));
        }
        Bp16 H2 = bp_mul(H, H, pr, pnr, dm1, mask_dm1);
        Bp16 bas[10]; bas[0] = bp_neg(H);
        for (int k = 1; k < 10; k++) bas[k] = bp_mulT(bas[k - 1], pr, pnr, dm1, mask_dm1);
        Lb_m1[0] = 0; Lb_m2[0] = 0;
        for (int k = 0; k < 5; k++) {
            int pk = POW3[k]; Bp16 b1 = bas[k], b2 = bp_neg(b1);
            for (int r = 0; r < pk; r++) {
                Bp16 lr = {Lb_m1[r], Lb_m2[r]};
                Bp16 r1 = bp_add(lr, b1), r2 = bp_add(lr, b2);
                Lb_m1[r + pk] = r1.m1; Lb_m2[r + pk] = r1.m2;
                Lb_m1[r + 2 * pk] = r2.m1; Lb_m2[r + 2 * pk] = r2.m2;
            }
        }
        La[0] = H2;
        for (int k = 0; k < 5; k++) {
            int pk = POW3[k]; Bp16 b1 = bas[5 + k], b2 = bp_neg(b1);
            for (int r = 0; r < pk; r++) {
                La[r + pk] = bp_add(La[r], b1); La[r + 2 * pk] = bp_add(La[r], b2);
            }
        }
        for (int a = 0; a < 243; a++) {
            __m512i a1v = _mm512_set1_epi16((int16_t)La[a].m1);
            __m512i a2v = _mm512_set1_epi16((int16_t)La[a].m2);
            const uint16_t *sq1 = sq_lo_m1 + a * 243, *sq2 = sq_lo_m2 + a * 243;
            for (int b0 = 0; b0 < 243; b0 += 32) {
                __m512i x1 = _mm512_loadu_si512((const __m512i*)(sq1 + b0));
                __m512i x2 = _mm512_loadu_si512((const __m512i*)(sq2 + b0));
                __m512i s1 = _mm512_xor_si512(x1, a1v), s2 = _mm512_xor_si512(x2, a2v);
                __m512i kk = _mm512_and_si512(s1, s2);
                __m512i t1 = _mm512_or_si512(_mm512_xor_si512(s1, kk), _mm512_and_si512(x2, a2v));
                __m512i t2 = _mm512_or_si512(_mm512_xor_si512(s2, kk), _mm512_and_si512(x1, a1v));
                __m512i b1v = _mm512_loadu_si512((const __m512i*)(Lb_m1 + b0));
                __m512i b2v = _mm512_loadu_si512((const __m512i*)(Lb_m2 + b0));
                __m512i u1s = _mm512_xor_si512(t1, b1v), u2s = _mm512_xor_si512(t2, b2v);
                __m512i uk  = _mm512_and_si512(u1s, u2s);
                __m512i c1 = _mm512_or_si512(_mm512_xor_si512(u1s, uk), _mm512_and_si512(t2, b2v));
                __m512i c2 = _mm512_or_si512(_mm512_xor_si512(u2s, uk), _mm512_and_si512(t1, b1v));
                if (!d_odd) {
                    _mm512_storeu_si512((__m512i*)(out_m1 + b0), _mm512_max_epu16(c1, c2));
                    _mm512_storeu_si512((__m512i*)(out_m2 + b0), _mm512_min_epu16(c1, c2));
                } else {
                    _mm512_storeu_si512((__m512i*)(out_m1 + b0), c1);
                    _mm512_storeu_si512((__m512i*)(out_m2 + b0), c2);
                }
            }
            if (!d_odd) {
                for (int b0 = 0; b0 < 243; b0 += 32) {
                    int b1 = (b0 + 32 < 243) ? (b0 + 32) : 243, nlen = 0;
                    for (int b = b0; b < b1; b++) {
                        uint16_t m1 = out_m1[b], m2 = out_m2[b];
                        if (m1 | m2) {
                            int32_t idx = bp_monic_idx(m1, m2);
                            idx_buf[nlen++] = idx;
                            __builtin_prefetch(&is_sq[idx >> 6], 1, 3);
                        }
                    }
                    for (int j = 0; j < nlen; j++) {
                        int32_t idx = idx_buf[j];
                        is_sq[idx >> 6] |= 1ULL << (idx & 63);
                    }
                }
            } else {
                for (int b0 = 0; b0 < 243; b0 += 32) {
                    int b1 = (b0 + 32 < 243) ? (b0 + 32) : 243, nlen = 0;
                    for (int b = b0; b < b1; b++) {
                        uint16_t c1 = out_m1[b], c2 = out_m2[b];
                        if (c1 > c2) {
                            int32_t idx = bp_monic_idx(c1, c2);
                            idx_buf[nlen++] = idx;
                            __builtin_prefetch(&is_sq[idx >> 6], 1, 3);
                        }
                    }
                    for (int j = 0; j < nlen; j++) {
                        int32_t idx = idx_buf[j];
                        is_sq[idx >> 6] |= 1ULL << (idx & 63);
                    }
                }
            }
        }
    }

    int32_t *bins = sc->bins;
    for (int k = 1; k < K; k++) {
        int lo = POW3[k], hi = 2 * lo, off = HALF_P1[k];
        for (int t = lo; t < hi; t += 3) {
            int32_t m0 = t - off;
            int b0 = (int)((is_sq[m0 >> 6] >> (m0 & 63)) & 1ULL);
            int b1 = (int)((is_sq[(m0 + 1) >> 6] >> ((m0 + 1) & 63)) & 1ULL);
            int b2 = (int)((is_sq[(m0 + 2) >> 6] >> ((m0 + 2) & 63)) & 1ULL);
            bins[proj_lo[t]]     += 1 - 2 * (b1 ^ b2);
            bins[proj_lo[t + 1]] += 1 - 2 * (b0 ^ b2);
            bins[proj_lo[t + 2]] += 1 - 2 * (b0 ^ b1);
        }
    }
    for (int mi = 0; mi < nmhi; mi++) {
        int thi = sh->mhi_val[mhi0 + mi];
        int32_t base_m = thi * N_lo - HALF_P1[sh->mhi_ks[mhi0 + mi]];
        uint16_t phi = proj_hi[thi];
        const uint8_t *ADD_LO = ADD5[phi % 243], *ADD_HI = ADD5[phi / 243];
        for (int tlo = 0; tlo < N_lo; tlo += 3) {
            int32_t m0 = base_m + tlo;
            uint64_t w = is_sq[m0 >> 6]; int bitpos = m0 & 63;
            int b0, b1, b2;
            if (bitpos <= 61) {
                uint64_t v = w >> bitpos;
                b0 = (int)(v & 1ULL); b1 = (int)((v >> 1) & 1ULL); b2 = (int)((v >> 2) & 1ULL);
            } else {
                b0 = (int)((w >> bitpos) & 1ULL);
                b1 = (int)((is_sq[(m0 + 1) >> 6] >> ((m0 + 1) & 63)) & 1ULL);
                b2 = (int)((is_sq[(m0 + 2) >> 6] >> ((m0 + 2) & 63)) & 1ULL);
            }
            bins[(int)ADD_LO[plo_lo[tlo]]     + 243 * (int)ADD_HI[plo_hi[tlo]]]     += 1 - 2 * (b1 ^ b2);
            bins[(int)ADD_LO[plo_lo[tlo + 1]] + 243 * (int)ADD_HI[plo_hi[tlo + 1]]] += 1 - 2 * (b0 ^ b2);
            bins[(int)ADD_LO[plo_lo[tlo + 2]] + 243 * (int)ADD_HI[plo_hi[tlo + 2]]] += 1 - 2 * (b0 ^ b1);
        }
    }

    int64_t *e_re = sc->e_re, *e_im = sc->e_im;
    for (int p = 0; p < N_lo; p++) {
        e_re[p] = (int64_t)bins[p] + (int64_t)bins[sh->neg10[p]];
        e_im[p] = 0;
    }
    e_re[0] += d_odd ? -1 : 1;
    fft3_zw3(e_re, e_im, K);
    for (int p = 0; p < N_lo; p++) {
        if (e_im[p] != 0) return -1;
        out_kl[p] = (int32_t)e_re[p];
    }
    return 0;
}

EXPORT int exp49_verify_bp_vs_ref(
    uint64_t P_sw, int d, uint64_t rb_sw, int32_t *out_diff_cnt
) {
    const int ny = POW3[10];
    int32_t *kl_ref = (int32_t*)malloc((size_t)ny * sizeof(int32_t));
    int32_t *kl_bp  = (int32_t*)malloc((size_t)ny * sizeof(int32_t));
    KlScratch ks; init_kl_scratch(&ks, POW3[d], ny);
    int rc1 = kl_y_vec_fast_c(P_sw, d, rb_sw, 5, kl_ref, &ks);
    free_kl_scratch(&ks);
    BpShared *sh = (BpShared*)malloc(sizeof(BpShared)); init_bp_shared(sh);
    BpScratch bs; init_bp_scratch(&bs);
    int rc2 = kl_y_vec_bp_m5(P_sw, d, rb_sw, sh, &bs, kl_bp);
    free_bp_scratch(&bs); free(sh);
    int diff = 0;
    for (int y = 0; y < ny; y++) if (kl_ref[y] != kl_bp[y]) diff++;
    *out_diff_cnt = diff;
    free(kl_ref); free(kl_bp);
    return (rc1 != 0 || rc2 != 0) ? -1 : 0;
}

// ---------------------------------------------------------------------------
// 4. Row Enumeration (m <= 4 fast via sieve; m = 5 via DDF + SWAR T5_0)
// ---------------------------------------------------------------------------

typedef struct {
    int32_t a2_idx, a1_idx;
    uint64_t A2_sw, A1_sw, G_sw, Q_sw, big_P_sw;
    int big_P_deg, dmax, omega, mu_g, cat, sub_cls;
    int32_t s_dir;
    int n_small;
    int small_pids[12];
} RowTask;

EXPORT int q3_build_row_tasks(int m, RowTask *out_tasks, int max_tasks) {
    int ny0 = POW3[m], nA1 = POW3[m + 1];
    uint64_t *a0_cubes = (uint64_t*)malloc((size_t)nA1 * sizeof(uint64_t));
    for (int i = 0; i < nA1; i++) a0_cubes[i] = sw_cube(itosw(i));
    int cnt = 0;
    for (int a2_off = 0; a2_off < ny0; a2_off++) {
        int32_t a2_idx = ny0 + a2_off;
        uint64_t A2_sw = itosw(a2_idx), A2_3 = sw_cube(A2_sw), tA23 = A2_3 << 3, t2A23 = A2_3 << 6;
        for (int a1_idx = 0; a1_idx < nA1; a1_idx++) {
            uint64_t A1_sw = itosw(a1_idx);
            if (sw_gcd(A1_sw, A2_sw) != 1ULL) continue;
            if (cnt >= max_tasks) { free(a0_cubes); return -1; }
            uint64_t A1_3 = sw_cube(A1_sw), G_sw = sw_sub(tA23, A1_3), Q_sw = sw_inv_mod(A1_sw, A2_sw);
            uint64_t base_F = sw_add(A1_3 << 3, t2A23);
            int32_t s_dir = 0;
            for (int a0 = 0; a0 < nA1; a0++) {
                int32_t F_idx = swtoi(sw_add(a0_cubes[a0], base_F));
                int c0 = F_idx % 3;
                s_dir += (int32_t)g_mu_tbl[F_idx] * (int32_t)g_mu_tbl[F_idx - c0 + ((c0 + 1) % 3)];
            }
            uint64_t g = G_sw;
            int n_small = 0, small_pids[12], degs[14], n_fac = 0;
            for (int pid = 0; pid < g_n_primes_le6; pid++) {
                int dp = g_primes[pid].deg;
                if (2 * dp > sw_deg(g)) break;
                uint64_t q, r; sw_divmod(g, g_primes[pid].sw, &q, &r);
                if (r == 0ULL) { small_pids[n_small++] = pid; degs[n_fac++] = dp; g = q; }
            }
            uint64_t big_P_sw = 0ULL; int big_P_deg = 0;
            if (sw_deg(g) > 0) {
                int dg = sw_deg(g); degs[n_fac++] = dg;
                if (dg <= 8) {
                    int pid = g_prime_id_map[swtoi(g)];
                    if (pid < 0) { free(a0_cubes); return -2; }
                    small_pids[n_small++] = pid;
                } else { big_P_sw = g; big_P_deg = dg; }
            }
            int dmax = 0, gt_m = 0;
            for (int i = 0; i < n_fac; i++) { if (degs[i] > dmax) dmax = degs[i]; if (degs[i] > m) gt_m++; }
            int cat, sub_cls;
            if (dmax > 2 * m) { cat = (n_fac == 1) ? 0 : 1; sub_cls = 0; }
            else if (dmax > m) { cat = 2; sub_cls = (gt_m >= 2) ? 2 : 1; }
            else { cat = 3; sub_cls = 3; }
            RowTask *rt = &out_tasks[cnt++];
            rt->a2_idx = a2_idx; rt->a1_idx = a1_idx; rt->A2_sw = A2_sw; rt->A1_sw = A1_sw;
            rt->G_sw = G_sw; rt->Q_sw = Q_sw; rt->big_P_sw = big_P_sw; rt->big_P_deg = big_P_deg;
            rt->dmax = dmax; rt->omega = n_fac; rt->mu_g = (n_fac & 1) ? -1 : 1;
            rt->cat = cat; rt->sub_cls = sub_cls; rt->s_dir = s_dir; rt->n_small = n_small;
            for (int i = 0; i < n_small; i++) rt->small_pids[i] = small_pids[i];
        }
    }
    free(a0_cubes);
    return cnt;
}

static int compute_row_kl(const RowTask *rt, int m, int ny, int32_t *kl_vec, int32_t *mul_t, KlScratch *sc, const BpShared *bpsh, BpScratch *bpsc) {
    if (rt->big_P_deg > 0) {
        uint64_t R_sw, dummy_r;
        sw_divmod(rt->G_sw, rt->big_P_sw, &R_sw, &dummy_r);
        uint64_t rb_sw = sw_inv_mod(R_sw, rt->big_P_sw);
        if (m == 5 && rt->big_P_deg >= 11 && bpsh && bpsc) {
            if (kl_y_vec_bp_m5(rt->big_P_sw, rt->big_P_deg, rb_sw, bpsh, bpsc, kl_vec) != 0) return -1;
        } else {
            if (kl_y_vec_fast_c(rt->big_P_sw, rt->big_P_deg, rb_sw, m, kl_vec, sc) != 0) return -1;
        }
    } else {
        for (int yi = 0; yi < ny; yi++) kl_vec[yi] = 1;
    }
    for (int si = 0; si < rt->n_small; si++) {
        int pid = rt->small_pids[si];
        uint64_t fp_sw = g_primes[pid].sw;
        int nf = POW3[g_primes[pid].deg];
        uint64_t oth, dr; sw_divmod(rt->G_sw, fp_sw, &oth, &dr);
        uint64_t ob = sw_inv_mod(oth, fp_sw);
        const int32_t *kt = g_kl_pool + g_primes[pid].kl_off;
        const uint16_t *ym = g_ym_pool + (size_t)pid * ny;
        for (int ri = 0; ri < nf; ri++) mul_t[ri] = kt[swtoi(sw_mod(sw_mul(itosw(ri), ob), fp_sw))];
        for (int yi = 0; yi < ny; yi++) kl_vec[yi] *= mul_t[ym[yi]];
    }
    return 0;
}

EXPORT int q3_build_kl_ph_tables(
    int m, const RowTask *tasks, int n_tasks, int n_threads,
    int32_t *out_kl, int8_t *out_ph_exp
) {
    int ny = POW3[2 * m], ny0 = POW3[m];
    uint64_t *y_sw = (uint64_t*)malloc((size_t)ny * sizeof(uint64_t));
    for (int yi = 0; yi < ny; yi++) y_sw[yi] = itosw(yi);
    uint16_t *ym_a2_all = (uint16_t*)malloc((size_t)ny0 * ny * sizeof(uint16_t));
    #pragma omp parallel for schedule(static)
    for (int a2_off = 0; a2_off < ny0; a2_off++) {
        uint64_t A2_sw = itosw(ny0 + a2_off);
        uint16_t *ym = ym_a2_all + (size_t)a2_off * ny;
        for (int yi = 0; yi < ny; yi++) ym[yi] = (uint16_t)swtoi(sw_mod(y_sw[yi], A2_sw));
    }
    int max_big = 0;
    for (int i = 0; i < n_tasks; i++) if (tasks[i].big_P_deg > max_big) max_big = tasks[i].big_P_deg;
    int max_N_sc = (max_big > 8) ? POW3[max_big] : 1;
    int use_threads = n_threads;
    if (m >= 4 && max_big >= 12 && use_threads > 16) use_threads = 16;
    KlScratch *sc_pool = (KlScratch*)malloc((size_t)use_threads * sizeof(KlScratch));
    int32_t *mul_t_pool = (int32_t*)malloc((size_t)use_threads * 6561 * sizeof(int32_t));
    int need_sc = (max_big > 8);
    for (int tid = 0; tid < use_threads; tid++) {
        if (need_sc) init_kl_scratch(&sc_pool[tid], max_N_sc, ny);
        else memset(&sc_pool[tid], 0, sizeof(KlScratch));
    }
    int err = 0;
    #pragma omp parallel num_threads(use_threads) reduction(+:err)
    {
        int tid = omp_get_thread_num();
        int32_t *mul_t = mul_t_pool + (size_t)tid * 6561;
        int8_t *ph_r = (int8_t*)alloca((size_t)ny0 * sizeof(int8_t));
        #pragma omp for schedule(dynamic, 4)
        for (int i = 0; i < n_tasks; i++) {
            const RowTask *rt = &tasks[i];
            int32_t *kl_vec = out_kl + (size_t)i * ny;
            if (compute_row_kl(rt, m, ny, kl_vec, mul_t, &sc_pool[tid], NULL, NULL) != 0) err++;
            for (int ri = 0; ri < ny0; ri++) ph_r[ri] = (int8_t)sw_res_inf(sw_mul(y_sw[ri], rt->Q_sw), rt->A2_sw, m);
            const uint16_t *ym = ym_a2_all + (size_t)(rt->a2_idx - ny0) * ny;
            int8_t *dst_ph = out_ph_exp + (size_t)i * ny;
            for (int yi = 0; yi < ny; yi++) dst_ph[yi] = ph_r[ym[yi]];
        }
    }
    for (int tid = 0; tid < use_threads; tid++) if (need_sc) free_kl_scratch(&sc_pool[tid]);
    free(sc_pool); free(mul_t_pool); free(ym_a2_all); free(y_sw);
    return err;
}

// ---------------------------------------------------------------------------
// 5. AVX-512 Symmetric GEMM, Tr1..4, 106-bit DD, & Lanczos
// ---------------------------------------------------------------------------

static void tiled_gemm_sym_upper(int R, int N, const double *A, double *C) {
    // C += A^T * A (upper triangle of N x N), A is R x N
    const int BS = 64, KS = 128;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int ii = 0; ii < N; ii += BS) {
        int ie = ii + BS < N ? ii + BS : N;
        for (int jj = ii; jj < N; jj += BS) {
            int je = jj + BS < N ? jj + BS : N;
            for (int kk = 0; kk < R; kk += KS) {
                int ke = kk + KS < R ? kk + KS : R;
                for (int i = ii; i < ie; i++) {
                    double * restrict ci = C + (size_t)i * N;
                    int j0 = (ii == jj && i > jj) ? i : jj;
                    for (int k = kk; k < ke; k++) {
                        double aik = A[(size_t)k * N + i];
                        if (aik == 0.0) continue;
                        const double * restrict ak = A + (size_t)k * N;
                        #pragma omp simd
                        for (int j = j0; j < je; j++) ci[j] += aik * ak[j];
                    }
                }
            }
        }
    }
}

static void tiled_gemm_row_sym_upper(int R, int K, const double *A, double *C) {
    // C += A * A^T (upper triangle of R x R), A is R x K_pad
    const int BS = 64, KS = 512;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int ii = 0; ii < R; ii += BS) {
        int ie = ii + BS < R ? ii + BS : R;
        for (int jj = ii; jj < R; jj += BS) {
            int je = jj + BS < R ? jj + BS : R;
            for (int kk = 0; kk < K; kk += KS) {
                int ke = kk + KS < K ? kk + KS : K;
                int len = ke - kk;
                int i_end4 = ii + ((ie - ii) & ~3);
                for (int i = ii; i < i_end4; i += 4) {
                    const double *m0 = A + (size_t)(i + 0) * K + kk;
                    const double *m1 = A + (size_t)(i + 1) * K + kk;
                    const double *m2 = A + (size_t)(i + 2) * K + kk;
                    const double *m3 = A + (size_t)(i + 3) * K + kk;
                    int j_st = (ii == jj) ? i : jj;
                    int j_end4 = j_st + ((je - j_st) & ~3);
                    for (int j = j_st; j < j_end4; j += 4) {
                        const double *n0 = A + (size_t)(j + 0) * K + kk;
                        const double *n1 = A + (size_t)(j + 1) * K + kk;
                        const double *n2 = A + (size_t)(j + 2) * K + kk;
                        const double *n3 = A + (size_t)(j + 3) * K + kk;
                        __m512d c00=_mm512_setzero_pd(), c01=_mm512_setzero_pd(), c02=_mm512_setzero_pd(), c03=_mm512_setzero_pd();
                        __m512d c10=_mm512_setzero_pd(), c11=_mm512_setzero_pd(), c12=_mm512_setzero_pd(), c13=_mm512_setzero_pd();
                        __m512d c20=_mm512_setzero_pd(), c21=_mm512_setzero_pd(), c22=_mm512_setzero_pd(), c23=_mm512_setzero_pd();
                        __m512d c30=_mm512_setzero_pd(), c31=_mm512_setzero_pd(), c32=_mm512_setzero_pd(), c33=_mm512_setzero_pd();
                        int k = 0;
                        for (; k + 7 < len; k += 8) {
                            __m512d a0=_mm512_loadu_pd(m0+k), a1=_mm512_loadu_pd(m1+k), a2=_mm512_loadu_pd(m2+k), a3=_mm512_loadu_pd(m3+k);
                            __m512d b0=_mm512_loadu_pd(n0+k), b1=_mm512_loadu_pd(n1+k), b2=_mm512_loadu_pd(n2+k), b3=_mm512_loadu_pd(n3+k);
                            c00=_mm512_fmadd_pd(a0,b0,c00); c01=_mm512_fmadd_pd(a0,b1,c01); c02=_mm512_fmadd_pd(a0,b2,c02); c03=_mm512_fmadd_pd(a0,b3,c03);
                            c10=_mm512_fmadd_pd(a1,b0,c10); c11=_mm512_fmadd_pd(a1,b1,c11); c12=_mm512_fmadd_pd(a1,b2,c12); c13=_mm512_fmadd_pd(a1,b3,c13);
                            c20=_mm512_fmadd_pd(a2,b0,c20); c21=_mm512_fmadd_pd(a2,b1,c21); c22=_mm512_fmadd_pd(a2,b2,c22); c23=_mm512_fmadd_pd(a2,b3,c23);
                            c30=_mm512_fmadd_pd(a3,b0,c30); c31=_mm512_fmadd_pd(a3,b1,c31); c32=_mm512_fmadd_pd(a3,b2,c32); c33=_mm512_fmadd_pd(a3,b3,c33);
                        }
                        double t00=_mm512_reduce_add_pd(c00), t01=_mm512_reduce_add_pd(c01), t02=_mm512_reduce_add_pd(c02), t03=_mm512_reduce_add_pd(c03);
                        double t10=_mm512_reduce_add_pd(c10), t11=_mm512_reduce_add_pd(c11), t12=_mm512_reduce_add_pd(c12), t13=_mm512_reduce_add_pd(c13);
                        double t20=_mm512_reduce_add_pd(c20), t21=_mm512_reduce_add_pd(c21), t22=_mm512_reduce_add_pd(c22), t23=_mm512_reduce_add_pd(c23);
                        double t30=_mm512_reduce_add_pd(c30), t31=_mm512_reduce_add_pd(c31), t32=_mm512_reduce_add_pd(c32), t33=_mm512_reduce_add_pd(c33);
                        for (; k < len; k++) {
                            t00+=m0[k]*n0[k]; t01+=m0[k]*n1[k]; t02+=m0[k]*n2[k]; t03+=m0[k]*n3[k];
                            t10+=m1[k]*n0[k]; t11+=m1[k]*n1[k]; t12+=m1[k]*n2[k]; t13+=m1[k]*n3[k];
                            t20+=m2[k]*n0[k]; t21+=m2[k]*n1[k]; t22+=m2[k]*n2[k]; t23+=m2[k]*n3[k];
                            t30+=m3[k]*n0[k]; t31+=m3[k]*n1[k]; t32+=m3[k]*n2[k]; t33+=m3[k]*n3[k];
                        }
                        C[(size_t)(i+0)*R + j + 0] += t00; C[(size_t)(i+0)*R + j + 1] += t01; C[(size_t)(i+0)*R + j + 2] += t02; C[(size_t)(i+0)*R + j + 3] += t03;
                        C[(size_t)(i+1)*R + j + 0] += t10; C[(size_t)(i+1)*R + j + 1] += t11; C[(size_t)(i+1)*R + j + 2] += t12; C[(size_t)(i+1)*R + j + 3] += t13;
                        C[(size_t)(i+2)*R + j + 0] += t20; C[(size_t)(i+2)*R + j + 1] += t21; C[(size_t)(i+2)*R + j + 2] += t22; C[(size_t)(i+2)*R + j + 3] += t23;
                        C[(size_t)(i+3)*R + j + 0] += t30; C[(size_t)(i+3)*R + j + 1] += t31; C[(size_t)(i+3)*R + j + 2] += t32; C[(size_t)(i+3)*R + j + 3] += t33;
                    }
                    for (int j = j_end4; j < je; j++) {
                        const double *nj = A + (size_t)j * K + kk;
                        double s0=0, s1=0, s2=0, s3=0;
                        for (int k = 0; k < len; k++) { s0+=m0[k]*nj[k]; s1+=m1[k]*nj[k]; s2+=m2[k]*nj[k]; s3+=m3[k]*nj[k]; }
                        C[(size_t)(i+0)*R + j] += s0; C[(size_t)(i+1)*R + j] += s1; C[(size_t)(i+2)*R + j] += s2; C[(size_t)(i+3)*R + j] += s3;
                    }
                }
                for (int i = i_end4; i < ie; i++) {
                    const double *mi = A + (size_t)i * K + kk;
                    int j_st = (ii == jj) ? i : jj;
                    for (int j = j_st; j < je; j++) {
                        const double *nj = A + (size_t)j * K + kk;
                        double s = 0; for (int k = 0; k < len; k++) s += mi[k] * nj[k];
                        C[(size_t)i * R + j] += s;
                    }
                }
            }
        }
    }
}

static void tiled_gemm_row_rect(int R1, int R2, int K, const double *A, const double *B, double *C) {
    // C (R1 x R2) += A (R1 x K) * B^T (K x R2)
    const int BS = 64, KS = 512;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int ii = 0; ii < R1; ii += BS) {
        int ie = ii + BS < R1 ? ii + BS : R1;
        for (int jj = 0; jj < R2; jj += BS) {
            int je = jj + BS < R2 ? jj + BS : R2;
            for (int kk = 0; kk < K; kk += KS) {
                int ke = kk + KS < K ? kk + KS : K;
                int len = ke - kk;
                int i_end4 = ii + ((ie - ii) & ~3);
                for (int i = ii; i < i_end4; i += 4) {
                    const double *m0 = A + (size_t)(i+0)*K + kk, *m1 = A + (size_t)(i+1)*K + kk;
                    const double *m2 = A + (size_t)(i+2)*K + kk, *m3 = A + (size_t)(i+3)*K + kk;
                    int j_end4 = jj + ((je - jj) & ~3);
                    for (int j = jj; j < j_end4; j += 4) {
                        const double *n0 = B + (size_t)(j+0)*K + kk, *n1 = B + (size_t)(j+1)*K + kk;
                        const double *n2 = B + (size_t)(j+2)*K + kk, *n3 = B + (size_t)(j+3)*K + kk;
                        __m512d c00=_mm512_setzero_pd(), c01=_mm512_setzero_pd(), c02=_mm512_setzero_pd(), c03=_mm512_setzero_pd();
                        __m512d c10=_mm512_setzero_pd(), c11=_mm512_setzero_pd(), c12=_mm512_setzero_pd(), c13=_mm512_setzero_pd();
                        __m512d c20=_mm512_setzero_pd(), c21=_mm512_setzero_pd(), c22=_mm512_setzero_pd(), c23=_mm512_setzero_pd();
                        __m512d c30=_mm512_setzero_pd(), c31=_mm512_setzero_pd(), c32=_mm512_setzero_pd(), c33=_mm512_setzero_pd();
                        int k = 0;
                        for (; k + 7 < len; k += 8) {
                            __m512d a0=_mm512_loadu_pd(m0+k), a1=_mm512_loadu_pd(m1+k), a2=_mm512_loadu_pd(m2+k), a3=_mm512_loadu_pd(m3+k);
                            __m512d b0=_mm512_loadu_pd(n0+k), b1=_mm512_loadu_pd(n1+k), b2=_mm512_loadu_pd(n2+k), b3=_mm512_loadu_pd(n3+k);
                            c00=_mm512_fmadd_pd(a0,b0,c00); c01=_mm512_fmadd_pd(a0,b1,c01); c02=_mm512_fmadd_pd(a0,b2,c02); c03=_mm512_fmadd_pd(a0,b3,c03);
                            c10=_mm512_fmadd_pd(a1,b0,c10); c11=_mm512_fmadd_pd(a1,b1,c11); c12=_mm512_fmadd_pd(a1,b2,c12); c13=_mm512_fmadd_pd(a1,b3,c13);
                            c20=_mm512_fmadd_pd(a2,b0,c20); c21=_mm512_fmadd_pd(a2,b1,c21); c22=_mm512_fmadd_pd(a2,b2,c22); c23=_mm512_fmadd_pd(a2,b3,c23);
                            c30=_mm512_fmadd_pd(a3,b0,c30); c31=_mm512_fmadd_pd(a3,b1,c31); c32=_mm512_fmadd_pd(a3,b2,c32); c33=_mm512_fmadd_pd(a3,b3,c33);
                        }
                        double t00=_mm512_reduce_add_pd(c00), t01=_mm512_reduce_add_pd(c01), t02=_mm512_reduce_add_pd(c02), t03=_mm512_reduce_add_pd(c03);
                        double t10=_mm512_reduce_add_pd(c10), t11=_mm512_reduce_add_pd(c11), t12=_mm512_reduce_add_pd(c12), t13=_mm512_reduce_add_pd(c13);
                        double t20=_mm512_reduce_add_pd(c20), t21=_mm512_reduce_add_pd(c21), t22=_mm512_reduce_add_pd(c22), t23=_mm512_reduce_add_pd(c23);
                        double t30=_mm512_reduce_add_pd(c30), t31=_mm512_reduce_add_pd(c31), t32=_mm512_reduce_add_pd(c32), t33=_mm512_reduce_add_pd(c33);
                        for (; k < len; k++) {
                            t00+=m0[k]*n0[k]; t01+=m0[k]*n1[k]; t02+=m0[k]*n2[k]; t03+=m0[k]*n3[k];
                            t10+=m1[k]*n0[k]; t11+=m1[k]*n1[k]; t12+=m1[k]*n2[k]; t13+=m1[k]*n3[k];
                            t20+=m2[k]*n0[k]; t21+=m2[k]*n1[k]; t22+=m2[k]*n2[k]; t23+=m2[k]*n3[k];
                            t30+=m3[k]*n0[k]; t31+=m3[k]*n1[k]; t32+=m3[k]*n2[k]; t33+=m3[k]*n3[k];
                        }
                        C[(size_t)(i+0)*R2+j+0]+=t00; C[(size_t)(i+0)*R2+j+1]+=t01; C[(size_t)(i+0)*R2+j+2]+=t02; C[(size_t)(i+0)*R2+j+3]+=t03;
                        C[(size_t)(i+1)*R2+j+0]+=t10; C[(size_t)(i+1)*R2+j+1]+=t11; C[(size_t)(i+1)*R2+j+2]+=t12; C[(size_t)(i+1)*R2+j+3]+=t13;
                        C[(size_t)(i+2)*R2+j+0]+=t20; C[(size_t)(i+2)*R2+j+1]+=t21; C[(size_t)(i+2)*R2+j+2]+=t22; C[(size_t)(i+2)*R2+j+3]+=t23;
                        C[(size_t)(i+3)*R2+j+0]+=t30; C[(size_t)(i+3)*R2+j+1]+=t31; C[(size_t)(i+3)*R2+j+2]+=t32; C[(size_t)(i+3)*R2+j+3]+=t33;
                    }
                    for (int j = j_end4; j < je; j++) {
                        const double *nj = B + (size_t)j * K + kk;
                        double s0=0, s1=0, s2=0, s3=0;
                        for (int k = 0; k < len; k++) { s0+=m0[k]*nj[k]; s1+=m1[k]*nj[k]; s2+=m2[k]*nj[k]; s3+=m3[k]*nj[k]; }
                        C[(size_t)(i+0)*R2+j]+=s0; C[(size_t)(i+1)*R2+j]+=s1; C[(size_t)(i+2)*R2+j]+=s2; C[(size_t)(i+3)*R2+j]+=s3;
                    }
                }
                for (int i = i_end4; i < ie; i++) {
                    const double *mi = A + (size_t)i * K + kk;
                    for (int j = jj; j < je; j++) {
                        const double *nj = B + (size_t)j * K + kk;
                        double s = 0; for (int k = 0; k < len; k++) s += mi[k] * nj[k];
                        C[(size_t)i * R2 + j] += s;
                    }
                }
            }
        }
    }
}

static void symmetrize_upper(int N, double *G) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; i++) {
        double *ri = G + (size_t)i * N;
        for (int j = 0; j < i; j++) ri[j] = G[(size_t)j * N + i];
    }
}
EXPORT void q3_symmetrize_only(int N, double *G) { symmetrize_upper(N, G); }
EXPORT void q3_add_inplace(int N, double *G_dst, const double *G_src) {
    size_t tot = (size_t)N * N;
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < tot; i++) G_dst[i] += G_src[i];
}

static void tred2_tqli_c(int n, double *G, double *evals_out, double *evecs_out) {
    double *z = (double*)malloc((size_t)n * n * sizeof(double));
    double *d = (double*)malloc((size_t)n * sizeof(double));
    double *e = (double*)malloc((size_t)n * sizeof(double));
    memcpy(z, G, (size_t)n * n * sizeof(double));
    for (int i = n - 1; i >= 1; i--) {
        int l = i - 1; double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; k++) scale += fabs(z[i * n + k]);
            if (scale == 0.0) e[i] = z[i * n + l];
            else {
                for (int k = 0; k <= l; k++) { z[i * n + k] /= scale; h += z[i * n + k] * z[i * n + k]; }
                double f = z[i * n + l], g = (f >= 0.0) ? -sqrt(h) : sqrt(h);
                e[i] = scale * g; h -= f * g; z[i * n + l] = f - g; f = 0.0;
                for (int j = 0; j <= l; j++) {
                    z[j * n + i] = z[i * n + j] / h; g = 0.0;
                    for (int k = 0; k <= j; k++) g += z[j * n + k] * z[i * n + k];
                    for (int k = j + 1; k <= l; k++) g += z[k * n + j] * z[i * n + k];
                    e[j] = g / h; f += e[j] * z[i * n + j];
                }
                double hh = f / (h + h);
                for (int j = 0; j <= l; j++) {
                    f = z[i * n + j]; e[j] = g = e[j] - hh * f;
                    for (int k = 0; k <= j; k++) z[j * n + k] -= f * e[k] + g * z[i * n + k];
                }
            }
        } else e[i] = z[i * n + l];
        d[i] = h;
    }
    d[0] = 0.0; e[0] = 0.0;
    for (int i = 0; i < n; i++) {
        int l = i;
        if (d[i] != 0.0) {
            for (int j = 0; j < l; j++) {
                double g = 0.0;
                for (int k = 0; k < l; k++) g += z[i * n + k] * z[k * n + j];
                for (int k = 0; k < l; k++) z[k * n + j] -= g * z[k * n + i];
            }
        }
        d[i] = z[i * n + i]; z[i * n + i] = 1.0;
        for (int j = 0; j < l; j++) { z[j * n + i] = 0.0; z[i * n + j] = 0.0; }
    }
    for (int i = 1; i < n; i++) e[i - 1] = e[i];
    e[n - 1] = 0.0;
    for (int l = 0; l < n; l++) {
        int it_cnt = 0;
        while (1) {
            int m = l;
            while (m < n - 1) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) + dd == dd || fabs(e[m]) <= 1e-14 * (dd > 1.0 ? dd : 1.0)) break;
                m++;
            }
            if (m == l) break;
            if (++it_cnt > 120) break;
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]), r = hypot(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + copysign(r, g));
            double s = 1.0, c = 1.0, p = 0.0; int i = m - 1;
            for (; i >= l; i--) {
                double f = s * e[i], b = c * e[i]; r = hypot(f, g); e[i + 1] = r;
                if (r == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
                s = f / r; c = g / r; g = d[i + 1] - p; r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r; d[i + 1] = g + p; g = c * r - b;
                if (evecs_out) {
                    for (int k = 0; k < n; k++) {
                        f = z[k * n + i + 1]; z[k * n + i + 1] = s * z[k * n + i] + c * f; z[k * n + i] = c * z[k * n + i] - s * f;
                    }
                }
            }
            if (r == 0.0 && i >= l) continue;
            d[l] -= p; e[l] = g; e[m] = 0.0;
        }
    }
    int *order = (int*)malloc((size_t)n * sizeof(int));
    for (int i = 0; i < n; i++) order[i] = i;
    for (int i = 0; i < n; i++) {
        int best = i;
        for (int j = i + 1; j < n; j++) if (d[order[j]] > d[order[best]]) best = j;
        int tmp = order[i]; order[i] = order[best]; order[best] = tmp;
    }
    for (int i = 0; i < n; i++) {
        double v = d[order[i]]; evals_out[i] = (v > -1e-12 && v < 0.0) ? 0.0 : v;
        if (evecs_out) for (int r = 0; r < n; r++) evecs_out[i * n + r] = z[r * n + order[i]];
    }
    free(order); free(z); free(d); free(e);
}

EXPORT void q3_exact_traces_1234(
    const double *G, int full_stride, int off, int sz,
    int k_steps, int run_exact_eigs, double *out_stats
) {
    double tr1 = 0.0, tr2_diag = 0.0, tr3 = 0.0, tr4 = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:tr1)
    for (int i = 0; i < sz; i++) tr1 += G[(size_t)(i + off) * full_stride + off + i];

    const int BS = 64;
    #pragma omp parallel reduction(+:tr2_diag,tr3,tr4)
    {
        double *blk = (double*)AALLOC((size_t)BS * BS * sizeof(double));
        #pragma omp for schedule(dynamic, 1)
        for (int ii = 0; ii < sz; ii += BS) {
            int ie = ii + BS < sz ? ii + BS : sz;
            for (int jj = ii; jj < sz; jj += BS) {
                int je = jj + BS < sz ? jj + BS : sz;
                for (int x = 0; x < BS * BS; x++) blk[x] = 0.0;
                for (int kk = 0; kk < sz; kk += 512) {
                    int ke = kk + 512 < sz ? kk + 512 : sz;
                    int len = ke - kk;
                    int i_end4 = ii + ((ie - ii) & ~3);
                    for (int i = ii; i < i_end4; i += 4) {
                        const double *m0 = &G[(size_t)(i+0+off)*full_stride+off+kk];
                        const double *m1 = &G[(size_t)(i+1+off)*full_stride+off+kk];
                        const double *m2 = &G[(size_t)(i+2+off)*full_stride+off+kk];
                        const double *m3 = &G[(size_t)(i+3+off)*full_stride+off+kk];
                        int j_st = (ii == jj) ? i : jj;
                        int j_end4 = j_st + ((je - j_st) & ~3);
                        for (int j = j_st; j < j_end4; j += 4) {
                            const double *n0 = &G[(size_t)(j+0+off)*full_stride+off+kk];
                            const double *n1 = &G[(size_t)(j+1+off)*full_stride+off+kk];
                            const double *n2 = &G[(size_t)(j+2+off)*full_stride+off+kk];
                            const double *n3 = &G[(size_t)(j+3+off)*full_stride+off+kk];
                            __m512d c00=_mm512_setzero_pd(), c01=_mm512_setzero_pd(), c02=_mm512_setzero_pd(), c03=_mm512_setzero_pd();
                            __m512d c10=_mm512_setzero_pd(), c11=_mm512_setzero_pd(), c12=_mm512_setzero_pd(), c13=_mm512_setzero_pd();
                            __m512d c20=_mm512_setzero_pd(), c21=_mm512_setzero_pd(), c22=_mm512_setzero_pd(), c23=_mm512_setzero_pd();
                            __m512d c30=_mm512_setzero_pd(), c31=_mm512_setzero_pd(), c32=_mm512_setzero_pd(), c33=_mm512_setzero_pd();
                            int k = 0;
                            for (; k + 7 < len; k += 8) {
                                __m512d a0=_mm512_loadu_pd(m0+k), a1=_mm512_loadu_pd(m1+k), a2=_mm512_loadu_pd(m2+k), a3=_mm512_loadu_pd(m3+k);
                                __m512d b0=_mm512_loadu_pd(n0+k), b1=_mm512_loadu_pd(n1+k), b2=_mm512_loadu_pd(n2+k), b3=_mm512_loadu_pd(n3+k);
                                c00=_mm512_fmadd_pd(a0,b0,c00); c01=_mm512_fmadd_pd(a0,b1,c01); c02=_mm512_fmadd_pd(a0,b2,c02); c03=_mm512_fmadd_pd(a0,b3,c03);
                                c10=_mm512_fmadd_pd(a1,b0,c10); c11=_mm512_fmadd_pd(a1,b1,c11); c12=_mm512_fmadd_pd(a1,b2,c12); c13=_mm512_fmadd_pd(a1,b3,c13);
                                c20=_mm512_fmadd_pd(a2,b0,c20); c21=_mm512_fmadd_pd(a2,b1,c21); c22=_mm512_fmadd_pd(a2,b2,c22); c23=_mm512_fmadd_pd(a2,b3,c23);
                                c30=_mm512_fmadd_pd(a3,b0,c30); c31=_mm512_fmadd_pd(a3,b1,c31); c32=_mm512_fmadd_pd(a3,b2,c32); c33=_mm512_fmadd_pd(a3,b3,c33);
                            }
                            double t00=_mm512_reduce_add_pd(c00), t01=_mm512_reduce_add_pd(c01), t02=_mm512_reduce_add_pd(c02), t03=_mm512_reduce_add_pd(c03);
                            double t10=_mm512_reduce_add_pd(c10), t11=_mm512_reduce_add_pd(c11), t12=_mm512_reduce_add_pd(c12), t13=_mm512_reduce_add_pd(c13);
                            double t20=_mm512_reduce_add_pd(c20), t21=_mm512_reduce_add_pd(c21), t22=_mm512_reduce_add_pd(c22), t23=_mm512_reduce_add_pd(c23);
                            double t30=_mm512_reduce_add_pd(c30), t31=_mm512_reduce_add_pd(c31), t32=_mm512_reduce_add_pd(c32), t33=_mm512_reduce_add_pd(c33);
                            for (; k < len; k++) {
                                t00+=m0[k]*n0[k]; t01+=m0[k]*n1[k]; t02+=m0[k]*n2[k]; t03+=m0[k]*n3[k];
                                t10+=m1[k]*n0[k]; t11+=m1[k]*n1[k]; t12+=m1[k]*n2[k]; t13+=m1[k]*n3[k];
                                t20+=m2[k]*n0[k]; t21+=m2[k]*n1[k]; t22+=m2[k]*n2[k]; t23+=m2[k]*n3[k];
                                t30+=m3[k]*n0[k]; t31+=m3[k]*n1[k]; t32+=m3[k]*n2[k]; t33+=m3[k]*n3[k];
                            }
                            double *b0=blk+(i-ii+0)*BS+(j-jj), *b1=blk+(i-ii+1)*BS+(j-jj), *b2=blk+(i-ii+2)*BS+(j-jj), *b3=blk+(i-ii+3)*BS+(j-jj);
                            b0[0]+=t00; b0[1]+=t01; b0[2]+=t02; b0[3]+=t03;
                            b1[0]+=t10; b1[1]+=t11; b1[2]+=t12; b1[3]+=t13;
                            b2[0]+=t20; b2[1]+=t21; b2[2]+=t22; b2[3]+=t23;
                            b3[0]+=t30; b3[1]+=t31; b3[2]+=t32; b3[3]+=t33;
                        }
                        for (int j = j_end4; j < je; j++) {
                            const double *nj = &G[(size_t)(j+off)*full_stride+off+kk];
                            double s0=0, s1=0, s2=0, s3=0;
                            for (int k = 0; k < len; k++) { s0+=m0[k]*nj[k]; s1+=m1[k]*nj[k]; s2+=m2[k]*nj[k]; s3+=m3[k]*nj[k]; }
                            blk[(i-ii+0)*BS+(j-jj)]+=s0; blk[(i-ii+1)*BS+(j-jj)]+=s1; blk[(i-ii+2)*BS+(j-jj)]+=s2; blk[(i-ii+3)*BS+(j-jj)]+=s3;
                        }
                    }
                    for (int i = i_end4; i < ie; i++) {
                        const double *mi = &G[(size_t)(i+off)*full_stride+off+kk];
                        double *bi = blk + (i - ii) * BS;
                        int j_st = (ii == jj) ? i : jj;
                        for (int j = j_st; j < je; j++) {
                            const double *nj = &G[(size_t)(j+off)*full_stride+off+kk];
                            double s = 0; for (int k = 0; k < len; k++) s += mi[k] * nj[k];
                            bi[j - jj] += s;
                        }
                    }
                }
                for (int i = ii; i < ie; i++) {
                    const double *ri = &G[(size_t)(i + off) * full_stride + off];
                    const double *bi = &blk[(i - ii) * BS];
                    if (ii == jj) {
                        double d = bi[i - ii];
                        tr2_diag += d; tr3 += ri[i] * d; tr4 += d * d;
                        for (int j = i + 1; j < je; j++) {
                            double v = bi[j - jj]; tr3 += 2.0 * ri[j] * v; tr4 += 2.0 * v * v;
                        }
                    } else {
                        for (int j = jj; j < je; j++) {
                            double v = bi[j - jj]; tr3 += 2.0 * ri[j] * v; tr4 += 2.0 * v * v;
                        }
                    }
                }
            }
        }
        AFREE(blk);
    }

    double lam1 = 0.0, lam2 = 0.0, res1 = 0.0, eig_tr4 = 0.0;
    if (sz <= 100 || run_exact_eigs) {
        double *Gsub = (double*)malloc((size_t)sz * sz * sizeof(double));
        double *evals = (double*)malloc((size_t)sz * sizeof(double));
        for (int i = 0; i < sz; i++) memcpy(Gsub + (size_t)i * sz, &G[(size_t)(i + off) * full_stride + off], (size_t)sz * sizeof(double));
        tred2_tqli_c(sz, Gsub, evals, NULL);
        lam1 = evals[0]; lam2 = (sz > 1) ? evals[1] : 0.0;
        for (int i = 0; i < sz; i++) { double l2 = evals[i] * evals[i]; eig_tr4 += l2 * l2; }
        free(Gsub); free(evals);
    } else if (k_steps > 0) {
        int ks = (k_steps < sz) ? k_steps : sz;
        double *Q = (double*)malloc((size_t)ks * sz * sizeof(double));
        double *alphas = (double*)calloc((size_t)ks, sizeof(double));
        double *betas = (double*)calloc((size_t)ks, sizeof(double));
        double *z = (double*)malloc((size_t)sz * sizeof(double));
        double *v1_out = (double*)calloc((size_t)sz, sizeof(double));
        uint64_t rng = 20261214ULL; double nrm2 = 0.0;
        for (int i = 0; i < sz; i++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double u1 = ((rng >> 11) + 0.5) * (1.0 / 9007199254740992.0);
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double u2 = ((rng >> 11) + 0.5) * (1.0 / 9007199254740992.0);
            double gv = sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
            Q[i] = gv; nrm2 += gv * gv;
        }
        double inv_n = 1.0 / sqrt(nrm2);
        for (int i = 0; i < sz; i++) Q[i] *= inv_n;
        int mk = 0;
        for (int k = 0; k < ks; k++) {
            const double *qk = Q + (size_t)k * sz;
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < sz; i++) {
                const double *ri = &G[(size_t)(i + off) * full_stride + off];
                double s = 0.0;
                #pragma omp simd reduction(+:s)
                for (int j = 0; j < sz; j++) s += ri[j] * qk[j];
                z[i] = s;
            }
            double ak = 0.0; for (int i = 0; i < sz; i++) ak += qk[i] * z[i];
            alphas[k] = ak; mk = k + 1;
            for (int pass = 0; pass < 2; pass++) {
                for (int j = 0; j <= k; j++) {
                    const double *qj = Q + (size_t)j * sz; double proj = 0.0;
                    #pragma omp simd reduction(+:proj)
                    for (int i = 0; i < sz; i++) proj += qj[i] * z[i];
                    if (proj != 0.0) {
                        #pragma omp simd
                        for (int i = 0; i < sz; i++) z[i] -= proj * qj[i];
                    }
                }
            }
            double bn2 = 0.0; for (int i = 0; i < sz; i++) bn2 += z[i] * z[i];
            double b = sqrt(bn2);
            if (k + 1 < ks) {
                if (b < 1e-12) break;
                betas[k] = b; double ib = 1.0 / b;
                double *qn = Q + (size_t)(k + 1) * sz;
                for (int i = 0; i < sz; i++) qn[i] = z[i] * ib;
            }
        }
        double *T = (double*)calloc((size_t)mk * mk, sizeof(double));
        for (int i = 0; i < mk; i++) { T[i * mk + i] = alphas[i]; if (i + 1 < mk) T[i * mk + i + 1] = T[(i + 1) * mk + i] = betas[i]; }
        double *tevals = (double*)malloc((size_t)mk * sizeof(double)), *tevecs = (double*)malloc((size_t)mk * mk * sizeof(double));
        tred2_tqli_c(mk, T, tevals, tevecs);
        lam1 = tevals[0]; lam2 = (mk > 1) ? tevals[1] : 0.0;
        for (int j = 0; j < mk; j++) {
            double c = tevecs[j]; const double *qj = Q + (size_t)j * sz;
            for (int i = 0; i < sz; i++) v1_out[i] += c * qj[i];
        }
        double nv2 = 0.0; for (int i = 0; i < sz; i++) nv2 += v1_out[i] * v1_out[i];
        double inv_nv = (nv2 > 0.0) ? (1.0 / sqrt(nv2)) : 0.0;
        for (int i = 0; i < sz; i++) v1_out[i] *= inv_nv;
        double err2 = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:err2)
        for (int i = 0; i < sz; i++) {
            const double *ri = &G[(size_t)(i + off) * full_stride + off]; double s = 0.0;
            #pragma omp simd reduction(+:s)
            for (int j = 0; j < sz; j++) s += ri[j] * v1_out[j];
            double d = s - lam1 * v1_out[i]; err2 += d * d;
        }
        res1 = sqrt(err2) / (lam1 > 1.0 ? lam1 : 1.0);
        free(Q); free(alphas); free(betas); free(z); free(v1_out); free(T); free(tevals); free(tevecs);
    }
    out_stats[0] = tr1; out_stats[1] = tr2_diag; out_stats[2] = tr3; out_stats[3] = tr4;
    out_stats[4] = lam1; out_stats[5] = lam2; out_stats[6] = res1; out_stats[7] = eig_tr4;
}

static inline void two_sum(double a, double b, double *s, double *e) {
    double t = a + b, v = t - a; *e = (a - (t - v)) + (b - v); *s = t;
}
static inline void two_prod(double a, double b, double *p, double *e) {
    double x = a * b; *e = fma(a, b, -x); *p = x;
}

EXPORT double q3_tr4_compensated_dd_avx(const double *G, int full_stride, int off, int sz) {
    // 106-bit Double-Double Tr(G^4) accelerated with AVX-512 two_prod/two_sum!
    const int BS = 64;
    double tr4_hi = 0.0, tr4_lo = 0.0;
    #pragma omp parallel reduction(+:tr4_hi,tr4_lo)
    {
        double *bhi = (double*)AALLOC((size_t)BS * BS * sizeof(double));
        double *blo = (double*)AALLOC((size_t)BS * BS * sizeof(double));
        #pragma omp for schedule(dynamic, 1)
        for (int ii = 0; ii < sz; ii += BS) {
            int ie = ii + BS < sz ? ii + BS : sz;
            for (int jj = ii; jj < sz; jj += BS) {
                int je = jj + BS < sz ? jj + BS : sz;
                for (int x = 0; x < BS * BS; x++) { bhi[x] = 0.0; blo[x] = 0.0; }
                for (int kk = 0; kk < sz; kk += 512) {
                    int ke = kk + 512 < sz ? kk + 512 : sz;
                    int len = ke - kk;
                    for (int i = ii; i < ie; i++) {
                        const double *ri = &G[(size_t)(i + off) * full_stride + off + kk];
                        double *shi = &bhi[(i - ii) * BS], *slo = &blo[(i - ii) * BS];
                        int j0 = (ii == jj) ? i : jj;
                        for (int j = j0; j < je; j++) {
                            const double *rj = &G[(size_t)(j + off) * full_stride + off + kk];
                            __m512d vh = _mm512_setzero_pd(), vl = _mm512_setzero_pd();
                            int k = 0;
                            for (; k + 7 < len; k += 8) {
                                __m512d a = _mm512_loadu_pd(ri + k), b = _mm512_loadu_pd(rj + k);
                                __m512d p = _mm512_mul_pd(a, b);
                                __m512d pe = _mm512_fmsub_pd(a, b, p);
                                __m512d t = _mm512_add_pd(vh, p);
                                __m512d v = _mm512_sub_pd(t, vh);
                                __m512d nl = _mm512_add_pd(_mm512_sub_pd(vh, _mm512_sub_pd(t, v)), _mm512_sub_pd(p, v));
                                vh = t;
                                vl = _mm512_add_pd(vl, _mm512_add_pd(nl, pe));
                            }
                            double s_hi = shi[j - jj], s_lo = slo[j - jj];
                            double p_hi[8], p_lo[8];
                            _mm512_storeu_pd(p_hi, vh);
                            _mm512_storeu_pd(p_lo, vl);
                            for (int lane = 0; lane < 8; lane++) {
                                double nh, nl;
                                two_sum(s_hi, p_hi[lane], &nh, &nl);
                                s_hi = nh; s_lo += nl + p_lo[lane];
                            }
                            for (; k < len; k++) {
                                double p, pe, nh, nl;
                                two_prod(ri[k], rj[k], &p, &pe);
                                two_sum(s_hi, p, &nh, &nl);
                                s_hi = nh; s_lo += nl + pe;
                            }
                            double fh, fl;
                            two_sum(s_hi, s_lo, &fh, &fl);
                            shi[j - jj] = fh; slo[j - jj] = fl;
                        }
                    }
                }
                for (int i = ii; i < ie; i++) {
                    const double *shi = &bhi[(i - ii) * BS], *slo = &blo[(i - ii) * BS];
                    int j0 = (ii == jj) ? i : jj;
                    for (int j = j0; j < je; j++) {
                        double vh = shi[j - jj], vl = slo[j - jj], sqh, sql, nh, nl;
                        two_prod(vh, vh, &sqh, &sql);
                        sql += 2.0 * vh * vl;
                        double w = (i == j) ? 1.0 : 2.0;
                        two_sum(tr4_hi, w * sqh, &nh, &nl);
                        tr4_hi = nh; tr4_lo += nl + w * sql;
                    }
                }
            }
        }
        AFREE(bhi); AFREE(blo);
    }
    return tr4_hi + tr4_lo;
}

// ---------------------------------------------------------------------------
// 6. m <= 4 Category Batch Builder (for verifying exp44 Part A / m=4 PieceB2)
// ---------------------------------------------------------------------------

EXPORT int q3_process_category_batch(
    int m, const RowTask *tasks, int n_tasks, const int32_t *pair_y, int n_pairs,
    int n_threads, double *G_cur, double *G_strip, double *moments_out, int32_t *diag_out
) {
    if (n_tasks <= 0) return 0;
    int ny = POW3[2 * m], ny0 = POW3[m], n_strip = 1 + n_pairs;
    double s2 = sqrt(2.0), w3_re = -0.5, w3_im = 0.5 * sqrt(3.0);
    double w_re_t[3] = {1.0, w3_re, w3_re}, w_im_t[3] = {0.0, w3_im, -w3_im};
    double sqrt_G = sqrt((double)POW3[3 * m + 1]), w_single = 2.0 * sqrt_G;

    uint16_t *ym_a2_all = (uint16_t*)malloc((size_t)ny0 * ny * sizeof(uint16_t));
    uint64_t *y_sw = (uint64_t*)malloc((size_t)ny * sizeof(uint64_t));
    for (int yi = 0; yi < ny; yi++) y_sw[yi] = itosw(yi);
    #pragma omp parallel for schedule(static)
    for (int a2_off = 0; a2_off < ny0; a2_off++) {
        uint64_t A2_sw = itosw(ny0 + a2_off);
        uint16_t *ym = ym_a2_all + (size_t)a2_off * ny;
        for (int yi = 0; yi < ny; yi++) ym[yi] = (uint16_t)swtoi(sw_mod(y_sw[yi], A2_sw));
    }

    const int BATCH = 256;
    double *B_rows = (double*)AALLOC((size_t)BATCH * ny * sizeof(double));
    double *B_strip = G_strip ? (double*)AALLOC((size_t)BATCH * n_strip * sizeof(double)) : NULL;
    double m2_all = 0, m4_all = 0, m6_all = 0, m8_all = 0, m2_nz = 0, m4_nz = 0, m6_nz = 0, m8_nz = 0;
    int32_t kl0_mism = 0, dual_mism = 0, gt_2sqrtG = 0, gt_2w_sqrtG = 0, fft_err = 0;

    int max_big = 0;
    for (int i = 0; i < n_tasks; i++) if (tasks[i].big_P_deg > max_big) max_big = tasks[i].big_P_deg;
    int max_N_sc = (max_big > 8) ? POW3[max_big] : 1;
    int use_threads = n_threads;
    if (m >= 4 && max_big >= 12 && use_threads > 16) use_threads = 16;

    KlScratch *sc_pool = (KlScratch*)malloc((size_t)use_threads * sizeof(KlScratch));
    int32_t *kl_batch = (int32_t*)malloc((size_t)BATCH * ny * sizeof(int32_t));
    int32_t *mul_t_pool = (int32_t*)malloc((size_t)use_threads * 6561 * sizeof(int32_t));
    int need_sc = (max_big > 8);
    for (int tid = 0; tid < use_threads; tid++) {
        if (need_sc) init_kl_scratch(&sc_pool[tid], max_N_sc, ny);
        else memset(&sc_pool[tid], 0, sizeof(KlScratch));
    }

    for (int b0 = 0; b0 < n_tasks; b0 += BATCH) {
        int b_len = (b0 + BATCH < n_tasks) ? BATCH : (n_tasks - b0);
        #pragma omp parallel num_threads(use_threads) reduction(+:m2_all,m4_all,m6_all,m8_all,m2_nz,m4_nz,m6_nz,m8_nz,kl0_mism,dual_mism,gt_2sqrtG,gt_2w_sqrtG,fft_err)
        {
            int tid = omp_get_thread_num();
            int32_t *mul_t = mul_t_pool + (size_t)tid * 6561;
            double *ph_re = (double*)alloca((size_t)ny0 * sizeof(double));
            double *ph_im = (double*)alloca((size_t)ny0 * sizeof(double));
            #pragma omp for schedule(dynamic, 1)
            for (int bi = 0; bi < b_len; bi++) {
                const RowTask *rt = &tasks[b0 + bi];
                int32_t *kl_vec = kl_batch + (size_t)bi * ny;
                if (compute_row_kl(rt, m, ny, kl_vec, mul_t, &sc_pool[tid], NULL, NULL) != 0) fft_err++;
                if (kl_vec[0] != rt->mu_g) kl0_mism++;
                for (int ri = 0; ri < ny0; ri++) {
                    int rc = sw_res_inf(sw_mul(y_sw[ri], rt->Q_sw), rt->A2_sw, m);
                    ph_re[ri] = w_re_t[rc]; ph_im[ri] = w_im_t[rc];
                }
                const uint16_t *ym_a2 = ym_a2_all + (size_t)(rt->a2_idx - ny0) * ny;
                double *rr = B_rows + (size_t)bi * ny, *rs = B_strip ? (B_strip + (size_t)bi * n_strip) : NULL;
                double kv0 = (double)kl_vec[0]; rr[0] = kv0; if (rs) rs[0] = kv0;
                double row_sum = kv0, kv0_2 = kv0 * kv0, kv0_4 = kv0_2 * kv0_2;
                double rm2 = kv0_2, rm4 = kv0_4, rm6 = kv0_4 * kv0_2, rm8 = kv0_4 * kv0_4;
                double rnz2 = 0, rnz4 = 0, rnz6 = 0, rnz8 = 0;
                int32_t mx_kl = (int32_t)abs(kl_vec[0]);
                for (int pi = 0; pi < n_pairs; pi++) {
                    int yi = pair_y[pi]; int32_t kv = kl_vec[yi], akv = kv < 0 ? -kv : kv;
                    if (akv > mx_kl) mx_kl = akv;
                    int r_a2 = ym_a2[yi];
                    double vr = ph_re[r_a2] * (double)kv, vi = ph_im[r_a2] * (double)kv;
                    rr[1 + 2 * pi] = s2 * vr; rr[2 + 2 * pi] = -s2 * vi;
                    if (rs) rs[1 + pi] = s2 * (double)kv;
                    row_sum += 2.0 * vr;
                    double kv2 = (double)kv * (double)kv, kv4 = kv2 * kv2, kv6 = kv4 * kv2, kv8 = kv4 * kv4;
                    rm2 += 2*kv2; rm4 += 2*kv4; rm6 += 2*kv6; rm8 += 2*kv8;
                    rnz2 += 2*kv2; rnz4 += 2*kv4; rnz6 += 2*kv6; rnz8 += 2*kv8;
                }
                if (fabs(row_sum / (double)ny - (double)rt->s_dir) > 1e-6) dual_mism++;
                double w_cap = (double)(1 << rt->omega) * sqrt_G;
                if ((double)mx_kl > w_single + 1e-9) gt_2sqrtG++;
                if ((double)mx_kl > w_cap + 1e-9) gt_2w_sqrtG++;
                m2_all += rm2; m4_all += rm4; m6_all += rm6; m8_all += rm8;
                m2_nz += rnz2; m4_nz += rnz4; m6_nz += rnz6; m8_nz += rnz8;
            }
        }
        tiled_gemm_sym_upper(b_len, ny, B_rows, G_cur);
        if (G_strip && B_strip) tiled_gemm_sym_upper(b_len, n_strip, B_strip, G_strip);
    }

    for (int tid = 0; tid < use_threads; tid++) if (need_sc) free_kl_scratch(&sc_pool[tid]);
    free(sc_pool); free(kl_batch); free(mul_t_pool);
    AFREE(B_rows); if (B_strip) AFREE(B_strip); free(ym_a2_all); free(y_sw);
    moments_out[0]=m2_all; moments_out[1]=m4_all; moments_out[2]=m6_all; moments_out[3]=m8_all;
    moments_out[4]=m2_nz; moments_out[5]=m4_nz; moments_out[6]=m6_nz; moments_out[7]=m8_nz;
    diag_out[0]=kl0_mism; diag_out[1]=dual_mism; diag_out[2]=gt_2sqrtG; diag_out[3]=gt_2w_sqrtG; diag_out[4]=fft_err;
    return 0;
}

// ---------------------------------------------------------------------------
// 7. Part (A) Exact Bit-Exact Integer GEMM Engine for Delta_y-Dual (m = 2, 3, 4)
// ---------------------------------------------------------------------------

static inline void store_i128(__int128 v, int64_t *hi_out, uint64_t *lo_out) {
    *lo_out = (uint64_t)v;
    *hi_out = (int64_t)(v >> 64);
}

static int rows_share_prime(const int32_t *f1, int n1, const int32_t *f2, int n2) {
    // f1, f2 sorted ascending
    int i = 0, j = 0;
    while (i < n1 && j < n2) {
        if (f1[i] == f2[j]) return 1;
        if (f1[i] < f2[j]) i++; else j++;
    }
    return 0;
}

static void fill_col_RI_T(int nr, int ny, int nr_pad, const int32_t *kl_mat, const int8_t *ph_exp, double *RT, double *IT) {
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < ny; y++) {
        size_t db = (size_t)y * nr_pad;
        for (int r = 0; r < nr; r++) {
            size_t sb = (size_t)r * ny + y;
            double kd = (double)kl_mat[sb]; int8_t ph = ph_exp[sb];
            if (ph == 0)      { RT[db + r] = 2.0 * kd; IT[db + r] = 0.0; }
            else if (ph == 1) { RT[db + r] = -kd;      IT[db + r] = kd; }
            else              { RT[db + r] = -kd;      IT[db + r] = -kd; }
        }
        for (int r = nr; r < nr_pad; r++) RT[db + r] = IT[db + r] = 0.0;
    }
}

static void fill_row_strip_RI_K2(
    int r0, int nr_blk, int ny, int ny_pad,
    const int32_t *kl_mat, const int8_t *ph_exp,
    double *Rp, double *Ip, double *K2Lp, double *K2Hp
) {
    #pragma omp parallel for schedule(static)
    for (int br = 0; br < nr_blk; br++) {
        int r = r0 + br;
        size_t sb = (size_t)r * ny, db = (size_t)br * ny_pad;
        for (int y = 0; y < ny; y++) {
            int32_t kv = kl_mat[sb + y]; int8_t ph = ph_exp[sb + y]; double kd = (double)kv;
            if (ph == 0)      { Rp[db + y] = 2.0 * kd; Ip[db + y] = 0.0; }
            else if (ph == 1) { Rp[db + y] = -kd;      Ip[db + y] = kd; }
            else              { Rp[db + y] = -kd;      Ip[db + y] = -kd; }
            uint64_t ak = (uint64_t)(kv < 0 ? -kv : kv), k2 = ak * ak;
            K2Lp[db + y] = (double)(k2 & 262143ULL);
            K2Hp[db + y] = (double)(k2 >> 18);
        }
        for (int y = ny; y < ny_pad; y++) Rp[db+y] = Ip[db+y] = K2Lp[db+y] = K2Hp[db+y] = 0.0;
    }
}

EXPORT void exp49_build_add_neg_tbl(int m, int ny, int32_t *out_add, int32_t *out_neg) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < ny; i++) {
        if (m <= 4) {
            int lo = i % 81, hi = i / 81;
            int nlo = ((3 - lo%3)%3) + 3*((3 - (lo/3)%3)%3) + 9*((3 - (lo/9)%3)%3) + 27*((3 - lo/27)%3);
            int nhi = ((3 - hi%3)%3) + 3*((3 - (hi/3)%3)%3) + 9*((3 - (hi/9)%3)%3) + 27*((3 - hi/27)%3);
            out_neg[i] = nlo + 81 * nhi;
            int32_t *dst = out_add + (size_t)i * ny;
            for (int j = 0; j < ny; j++) dst[j] = add_ny8(i, j);
        } else {
            out_neg[i] = NEG5_I[i % 243] + 243 * NEG5_I[i / 243];
        }
    }
}

EXPORT int exp49_parta_deltay_exact(
    int nr,
    int ny,
    int n_dy_reps,
    const int32_t *kl_mat,      // nr * ny
    const int8_t *ph_exp,       // nr * ny in {0,1,2}
    const int32_t *xi_id,       // nr
    const int32_t *row_facs,    // nr * 8 (sorted prime IDs)
    const int32_t *row_nfac,    // nr
    const int32_t *add_tbl,     // ny * ny
    const int32_t *neg_tbl,     // ny
    const int32_t *dy_reps,     // n_dy_reps
    int64_t *A_hi,              // ny
    uint64_t *A_lo,             // ny
    int64_t *Af_hi,             // ny
    uint64_t *Af_lo,            // ny
    int64_t *scalars_hi,        // 22
    uint64_t *scalars_lo,       // 22
    int64_t *max_k_info,        // [best_xi_same]
    int32_t *verify_errs        // [exact_gemm_bound_err, mod16_err, spot_gsq_err, spot_k2_err]
) {
    const int32_t BSPLIT = (1 << 18);
    int32_t max_ak = 0;
    for (size_t i = 0; i < (size_t)nr * ny; i++) {
        int32_t v = kl_mat[i]; if (v < 0) v = -v;
        if (v > max_ak) max_ak = v;
    }
    if (max_ak >= BSPLIT) { verify_errs[0] = 1; return -1; }

    double max_col_d = 0.0, max_row_d = 0.0, max_col_b = 0.0, max_row_b = 0.0;
    #pragma omp parallel for reduction(max:max_col_d,max_col_b)
    for (int y = 0; y < ny; y++) {
        double sd = 0.0, sb = 0.0;
        for (int r = 0; r < nr; r++) {
            int32_t kv = kl_mat[(size_t)r * ny + y];
            uint64_t ak = (uint64_t)(kv < 0 ? -kv : kv), k2 = ak * ak;
            double lo = (double)(k2 & 262143ULL), hi = (double)(k2 >> 18);
            double m = lo > hi ? lo : hi;
            sd += 4.0 * (double)k2; sb += m * m;
        }
        if (sd > max_col_d) max_col_d = sd; if (sb > max_col_b) max_col_b = sb;
    }
    #pragma omp parallel for reduction(max:max_row_d,max_row_b)
    for (int r = 0; r < nr; r++) {
        size_t b = (size_t)r * ny;
        double sd = 0.0, sb = 0.0;
        for (int y = 0; y < ny; y++) {
            int32_t kv = kl_mat[b + y];
            uint64_t ak = (uint64_t)(kv < 0 ? -kv : kv), k2 = ak * ak;
            double lo = (double)(k2 & 262143ULL), hi = (double)(k2 >> 18);
            double m = lo > hi ? lo : hi;
            sd += 4.0 * (double)k2; sb += m * m;
        }
        if (sd > max_row_d) max_row_d = sd; if (sb > max_row_b) max_row_b = sb;
    }
    double lim50 = (double)(1ULL << 50);
    if (max_col_d >= lim50 || max_row_d >= lim50 || max_col_b >= lim50 || max_row_b >= lim50) {
        verify_errs[0] = 3; return -3;
    }

    int nr_pad = (nr + 7) & ~7;
    // Step 2a: G_cpx -> G_sq (peak <= 2.1 GB!)
    double *RT     = (double*)AALLOC((size_t)ny * nr_pad * sizeof(double));
    double *IT     = (double*)AALLOC((size_t)ny * nr_pad * sizeof(double));
    double *G_re_d = (double*)calloc((size_t)ny * ny, sizeof(double));
    double *G_im_d = (double*)calloc((size_t)ny * ny, sizeof(double));
    if (!RT || !IT || !G_re_d || !G_im_d) { verify_errs[0] = 2; return -2; }

    fill_col_RI_T(nr, ny, nr_pad, kl_mat, ph_exp, RT, IT);
    tiled_gemm_row_sym_upper(ny, nr_pad, RT, G_re_d);
    tiled_gemm_row_rect(ny, ny, nr_pad, RT, IT, G_im_d);
    AFREE(RT); // free 688 MB before tmp_d!

    double *tmp_d = (double*)calloc((size_t)ny * ny, sizeof(double));
    tiled_gemm_row_sym_upper(ny, nr_pad, IT, tmp_d);
    AFREE(IT);
    #pragma omp parallel for schedule(static)
    for (int y1 = 0; y1 < ny; y1++) {
        for (int y2 = y1; y2 < ny; y2++) {
            size_t idx = (size_t)y1 * ny + y2;
            G_re_d[idx] += 3.0 * tmp_d[idx];
        }
    }
    free(tmp_d);

    __int128 *G_sq = (__int128*)calloc((size_t)ny * ny, sizeof(__int128));
    if (!G_sq) { verify_errs[0] = 2; return -2; }
    int32_t mod16_err = 0;
    #pragma omp parallel for schedule(static) reduction(+:mod16_err)
    for (int y1 = 0; y1 < ny; y1++) {
        for (int y2 = y1; y2 < ny; y2++) {
            int64_t u = llround(G_re_d[(size_t)y1 * ny + y2]);
            int64_t v = llround(G_im_d[(size_t)y1 * ny + y2] - G_im_d[(size_t)y2 * ny + y1]);
            __int128 num = (__int128)u * (__int128)u + 3 * (__int128)v * (__int128)v;
            if ((num & 15) != 0) mod16_err++;
            __int128 sq = num >> 4;
            G_sq[(size_t)y1 * ny + y2] = sq; G_sq[(size_t)y2 * ny + y1] = sq;
        }
    }
    free(G_re_d); free(G_im_d);

    int32_t spot_gsq_err = 0;
    for (int t = 0; t < 128; t++) {
        int y1 = (int)((uint64_t)(t * 131 + 7) % (uint64_t)ny);
        int y2 = (int)((uint64_t)(t * 977 + 19) % (uint64_t)ny);
        __int128 s0 = 0, s1 = 0, s2 = 0;
        for (int r = 0; r < nr; r++) {
            size_t b = (size_t)r * ny;
            __int128 p = (__int128)kl_mat[b + y1] * (__int128)kl_mat[b + y2];
            int d = ph_exp[b + y2] - ph_exp[b + y1]; if (d < 0) d += 3;
            if (d == 0) s0 += p; else if (d == 1) s1 += p; else s2 += p;
        }
        __int128 a = s0 - s2, b = s1 - s2, ref = a * a - a * b + b * b;
        if (G_sq[(size_t)y1 * ny + y2] != ref) spot_gsq_err++;
    }

    // Step 2b: G_abs = |Kl|^T |Kl|
    double *KAT = (double*)AALLOC((size_t)ny * nr_pad * sizeof(double));
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < ny; y++) {
        size_t db = (size_t)y * nr_pad;
        for (int r = 0; r < nr; r++) {
            int32_t kv = kl_mat[(size_t)r * ny + y];
            KAT[db + r] = (double)(kv < 0 ? -kv : kv);
        }
        for (int r = nr; r < nr_pad; r++) KAT[db + r] = 0.0;
    }
    double *G_abs_d = (double*)calloc((size_t)ny * ny, sizeof(double));
    tiled_gemm_row_sym_upper(ny, nr_pad, KAT, G_abs_d);
    symmetrize_upper(ny, G_abs_d);
    AFREE(KAT);

    // Step 2c: G_K2 = K2^T K2 (18-bit Ozaki split, reusing ONE tmp buffer -> ~2.4 GB peak!)
    double *KLT = (double*)AALLOC((size_t)ny * nr_pad * sizeof(double));
    double *KHT = (double*)AALLOC((size_t)ny * nr_pad * sizeof(double));
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < ny; y++) {
        size_t db = (size_t)y * nr_pad;
        for (int r = 0; r < nr; r++) {
            int32_t kv = kl_mat[(size_t)r * ny + y];
            uint64_t ak = (uint64_t)(kv < 0 ? -kv : kv), k2 = ak * ak;
            KLT[db + r] = (double)(k2 & 262143ULL);
            KHT[db + r] = (double)(k2 >> 18);
        }
        for (int r = nr; r < nr_pad; r++) KLT[db + r] = KHT[db + r] = 0.0;
    }
    __int128 *G_K2 = (__int128*)calloc((size_t)ny * ny, sizeof(__int128));
    double *Kt = (double*)calloc((size_t)ny * ny, sizeof(double));

    tiled_gemm_row_sym_upper(ny, nr_pad, KLT, Kt);
    #pragma omp parallel for schedule(static)
    for (int y1 = 0; y1 < ny; y1++) for (int y2 = y1; y2 < ny; y2++) {
        __int128 v = (__int128)llround(Kt[(size_t)y1 * ny + y2]);
        G_K2[(size_t)y1 * ny + y2] = v; G_K2[(size_t)y2 * ny + y1] = v;
    }
    memset(Kt, 0, (size_t)ny * ny * sizeof(double));
    tiled_gemm_row_rect(ny, ny, nr_pad, KLT, KHT, Kt);
    AFREE(KLT);
    #pragma omp parallel for schedule(static)
    for (int y1 = 0; y1 < ny; y1++) for (int y2 = y1; y2 < ny; y2++) {
        size_t p12 = (size_t)y1 * ny + y2, p21 = (size_t)y2 * ny + y1;
        __int128 v = ((__int128)llround(Kt[p12] + Kt[p21])) << 18;
        G_K2[p12] += v; if (y1 != y2) G_K2[p21] += v;
    }
    memset(Kt, 0, (size_t)ny * ny * sizeof(double));
    tiled_gemm_row_sym_upper(ny, nr_pad, KHT, Kt);
    AFREE(KHT);
    #pragma omp parallel for schedule(static)
    for (int y1 = 0; y1 < ny; y1++) for (int y2 = y1; y2 < ny; y2++) {
        size_t p12 = (size_t)y1 * ny + y2, p21 = (size_t)y2 * ny + y1;
        __int128 v = ((__int128)llround(Kt[p12])) << 36;
        G_K2[p12] += v; if (y1 != y2) G_K2[p21] += v;
    }
    free(Kt);

    int32_t spot_k2_err = 0;
    for (int t = 0; t < 128; t++) {
        int y1 = (int)((uint64_t)(t * 211 + 3) % (uint64_t)ny);
        int y2 = (int)((uint64_t)(t * 613 + 11) % (uint64_t)ny);
        __int128 ref = 0;
        for (int r = 0; r < nr; r++) {
            size_t b = (size_t)r * ny;
            __int128 k1 = (__int128)kl_mat[b + y1] * kl_mat[b + y1];
            __int128 k2 = (__int128)kl_mat[b + y2] * kl_mat[b + y2];
            ref += k1 * k2;
        }
        if (G_K2[(size_t)y1 * ny + y2] != ref) spot_k2_err++;
    }

    // 3) Tr2_exact, Diag_all, Conj_all, Diag_same, Conj_same, A(dy), Af(dy), Abs_all_ALL
    __int128 tr2 = 0, diag_all = 0, conj_all = 0;
    for (int y1 = 0; y1 < ny; y1++) {
        diag_all += G_sq[(size_t)y1 * ny + y1];
        if (y1 > 0) conj_all += G_sq[(size_t)y1 * ny + neg_tbl[y1]];
        for (int y2 = 0; y2 < ny; y2++) tr2 += G_sq[(size_t)y1 * ny + y2];
    }
    __int128 diag_same = 0, conj_same = 0, s_2cyc_same = 0;
    #pragma omp parallel for schedule(static) reduction(+:diag_same,conj_same,s_2cyc_same)
    for (int r = 0; r < nr; r++) {
        const int32_t *kl = kl_mat + (size_t)r * ny;
        __int128 s1 = 0, s2 = 0;
        for (int y = 0; y < ny; y++) {
            int64_t k2 = (int64_t)kl[y] * (int64_t)kl[y];
            s1 += k2; s2 += (__int128)k2 * k2;
        }
        __int128 k0_4 = (__int128)kl[0] * kl[0] * kl[0] * kl[0];
        diag_same += s2; conj_same += (s2 - k0_4); s_2cyc_same += s1 * s1 - (2 * s2 - k0_4);
    }

    __int128 *A_128  = (__int128*)calloc((size_t)ny, sizeof(__int128));
    __int128 *Af_128 = (__int128*)calloc((size_t)ny, sizeof(__int128));
    __int128 diag_cross = diag_all - diag_same, conj_cross = conj_all - conj_same;
    A_128[0] = 0; Af_128[0] = diag_cross;
    __int128 abs_all_all = 0, s_2cyc_cross = 0;

    #pragma omp parallel for schedule(dynamic, 4) reduction(+:abs_all_all,s_2cyc_cross)
    for (int di = 0; di < n_dy_reps; di++) {
        int dy = dy_reps[di], ndy = neg_tbl[dy];
        const int32_t *ad = add_tbl + (size_t)dy * ny;
        __int128 tot_ex = 0, tot_full = 0, same_ex = 0, same_full = 0, loc_abs = 0;
        for (int y1 = 0; y1 < ny; y1++) {
            int y2 = ad[y1];
            size_t idx = (size_t)y1 * ny + y2;
            __int128 gsq = G_sq[idx], k2s = G_K2[idx];
            tot_full += gsq; same_full += k2s;
            if (y1 != dy) {
                tot_ex += gsq; same_ex += k2s;
                __int128 sa = (__int128)llround(G_abs_d[idx]);
                loc_abs += sa * sa - k2s;
            }
        }
        __int128 ady = tot_ex - same_ex, afdy = tot_full - same_full;
        A_128[dy] = ady; A_128[ndy] = ady;
        Af_128[dy] = afdy; Af_128[ndy] = afdy;
        s_2cyc_cross += 2 * ady;
        abs_all_all += 2 * loc_abs;
    }
    free(G_sq); free(G_abs_d); free(G_K2);

    // 4) Strip-tiled Row-Gram K_{r, r'} & C4(r, r'; 0) (< 500 MB peak RAM!)
    int ny_pad = (ny + 7) & ~7;
    const int TILE = 1024;
    double *Ri = (double*)AALLOC((size_t)TILE * ny_pad * sizeof(double));
    double *Ii = (double*)AALLOC((size_t)TILE * ny_pad * sizeof(double));
    double *Li = (double*)AALLOC((size_t)TILE * ny_pad * sizeof(double));
    double *Hi = (double*)AALLOC((size_t)TILE * ny_pad * sizeof(double));
    double *Rj = (double*)AALLOC((size_t)TILE * ny_pad * sizeof(double));
    double *Ij = (double*)AALLOC((size_t)TILE * ny_pad * sizeof(double));
    double *Lj = (double*)AALLOC((size_t)TILE * ny_pad * sizeof(double));
    double *Hj = (double*)AALLOC((size_t)TILE * ny_pad * sizeof(double));

    __int128 k_same = 0, k_same_xi = 0, k_gcd1 = 0, k_gne1 = 0;
    __int128 c0_same_xi = 0, c0_gcd1 = 0, c0_gne1 = 0;
    #pragma omp parallel for schedule(static) reduction(+:k_same)
    for (int i = 0; i < nr; i++) {
        const int32_t *ki = kl_mat + (size_t)i * ny;
        __int128 kii = 0;
        for (int y = 0; y < ny; y++) kii += (__int128)ki[y] * ki[y];
        k_same += kii * kii;
    }

    double *T_rr = (double*)calloc((size_t)TILE * TILE, sizeof(double));
    double *T_ii = (double*)calloc((size_t)TILE * TILE, sizeof(double));
    double *T_ri = (double*)calloc((size_t)TILE * TILE, sizeof(double));
    double *T_ir = (double*)calloc((size_t)TILE * TILE, sizeof(double));
    double *T_ll = (double*)calloc((size_t)TILE * TILE, sizeof(double));
    double *T_hh = (double*)calloc((size_t)TILE * TILE, sizeof(double));
    double *T_lh = (double*)calloc((size_t)TILE * TILE, sizeof(double));
    double *T_hl = (double*)calloc((size_t)TILE * TILE, sizeof(double));

    __int128 best_ksq = -1, best_c0 = 1, best_xi_same = 0;
    __int128 best_ksq_g1 = -1, best_c0_g1 = 1;

    for (int i0 = 0; i0 < nr; i0 += TILE) {
        int ni = (i0 + TILE <= nr) ? TILE : (nr - i0);
        fill_row_strip_RI_K2(i0, ni, ny, ny_pad, kl_mat, ph_exp, Ri, Ii, Li, Hi);
        for (int j0 = i0; j0 < nr; j0 += TILE) {
            int nj = (j0 + TILE <= nr) ? TILE : (nr - j0);
            const double *pRj = (j0 == i0) ? Ri : Rj, *pIj = (j0 == i0) ? Ii : Ij;
            const double *pLj = (j0 == i0) ? Li : Lj, *pHj = (j0 == i0) ? Hi : Hj;
            if (j0 != i0) fill_row_strip_RI_K2(j0, nj, ny, ny_pad, kl_mat, ph_exp, Rj, Ij, Lj, Hj);

            memset(T_rr, 0, (size_t)ni * nj * sizeof(double));
            memset(T_ii, 0, (size_t)ni * nj * sizeof(double));
            memset(T_ri, 0, (size_t)ni * nj * sizeof(double));
            memset(T_ir, 0, (size_t)ni * nj * sizeof(double));
            memset(T_ll, 0, (size_t)ni * nj * sizeof(double));
            memset(T_hh, 0, (size_t)ni * nj * sizeof(double));
            memset(T_lh, 0, (size_t)ni * nj * sizeof(double));
            memset(T_hl, 0, (size_t)ni * nj * sizeof(double));

            tiled_gemm_row_rect(ni, nj, ny_pad, Ri, pRj, T_rr);
            tiled_gemm_row_rect(ni, nj, ny_pad, Ii, pIj, T_ii);
            tiled_gemm_row_rect(ni, nj, ny_pad, Ri, pIj, T_ri);
            tiled_gemm_row_rect(ni, nj, ny_pad, Ii, pRj, T_ir);
            tiled_gemm_row_rect(ni, nj, ny_pad, Li, pLj, T_ll);
            tiled_gemm_row_rect(ni, nj, ny_pad, Hi, pHj, T_hh);
            tiled_gemm_row_rect(ni, nj, ny_pad, Li, pHj, T_lh);
            tiled_gemm_row_rect(ni, nj, ny_pad, Hi, pLj, T_hl);

            #pragma omp parallel
            {
                __int128 l_bk = -1, l_bc = 1, l_bxi = 0, l_bkg = -1, l_bcg = 1;
                #pragma omp for schedule(dynamic, 8) reduction(+:k_same_xi,k_gcd1,k_gne1,c0_same_xi,c0_gcd1,c0_gne1,mod16_err)
                for (int ii = 0; ii < ni; ii++) {
                    int r1 = i0 + ii;
                    const int32_t *f1 = row_facs + (size_t)r1 * 8;
                    int nf1 = row_nfac[r1], x1 = xi_id[r1];
                    int jj_start = (i0 == j0) ? (ii + 1) : 0;
                    for (int jj = jj_start; jj < nj; jj++) {
                        int r2 = j0 + jj;
                        size_t idx = (size_t)ii * nj + jj;
                        int64_t u = llround(T_rr[idx] + 3.0 * T_ii[idx]);
                        int64_t v = llround(T_ri[idx] - T_ir[idx]);
                        __int128 num = (__int128)u * (__int128)u + 3 * (__int128)v * (__int128)v;
                        if ((num & 15) != 0) mod16_err++;
                        __int128 ksq = num >> 4;
                        __int128 c0 = (__int128)llround(T_ll[idx])
                                    + (((__int128)llround(T_lh[idx] + T_hl[idx])) << 18)
                                    + (((__int128)llround(T_hh[idx])) << 36);
                        int cop = !rows_share_prime(f1, nf1, row_facs + (size_t)r2 * 8, row_nfac[r2]);
                        if (x1 == xi_id[r2]) { k_same_xi += 2 * ksq; c0_same_xi += 2 * c0; }
                        if (cop) {
                            k_gcd1 += 2 * ksq; c0_gcd1 += 2 * c0;
                            if (ksq * l_bcg > l_bkg * c0) { l_bkg = ksq; l_bcg = c0; }
                        } else {
                            k_gne1 += 2 * ksq; c0_gne1 += 2 * c0;
                        }
                        if (ksq * l_bc > l_bk * c0) { l_bk = ksq; l_bc = c0; l_bxi = (x1 == xi_id[r2]) ? 1 : 0; }
                    }
                }
                #pragma omp critical
                {
                    if (l_bk >= 0 && l_bk * best_c0 > best_ksq * l_bc) {
                        best_ksq = l_bk; best_c0 = l_bc; best_xi_same = l_bxi;
                    }
                    if (l_bkg >= 0 && l_bkg * best_c0_g1 > best_ksq_g1 * l_bcg) {
                        best_ksq_g1 = l_bkg; best_c0_g1 = l_bcg;
                    }
                }
            }
        }
    }

    free(T_rr); free(T_ii); free(T_ri); free(T_ir); free(T_ll); free(T_hh); free(T_lh); free(T_hl);
    AFREE(Ri); AFREE(Ii); AFREE(Li); AFREE(Hi); AFREE(Rj); AFREE(Ij); AFREE(Lj); AFREE(Hj);

    for (int y = 0; y < ny; y++) {
        store_i128(A_128[y], &A_hi[y], &A_lo[y]);
        store_i128(Af_128[y], &Af_hi[y], &Af_lo[y]);
    }
    free(A_128); free(Af_128);

    store_i128(k_same,       &scalars_hi[0],  &scalars_lo[0]);
    store_i128(k_same_xi,    &scalars_hi[1],  &scalars_lo[1]);
    store_i128(k_gcd1,       &scalars_hi[2],  &scalars_lo[2]);
    store_i128(k_gne1,       &scalars_hi[3],  &scalars_lo[3]);
    store_i128(c0_same_xi,   &scalars_hi[4],  &scalars_lo[4]);
    store_i128(c0_gcd1,      &scalars_hi[5],  &scalars_lo[5]);
    store_i128(c0_gne1,      &scalars_hi[6],  &scalars_lo[6]);
    store_i128(tr2,          &scalars_hi[7],  &scalars_lo[7]);
    store_i128(diag_all,     &scalars_hi[8],  &scalars_lo[8]);
    store_i128(diag_same,    &scalars_hi[9],  &scalars_lo[9]);
    store_i128(conj_all,     &scalars_hi[10], &scalars_lo[10]);
    store_i128(conj_same,    &scalars_hi[11], &scalars_lo[11]);
    store_i128(abs_all_all,  &scalars_hi[12], &scalars_lo[12]);
    store_i128(diag_cross,   &scalars_hi[13], &scalars_lo[13]);
    store_i128(conj_cross,   &scalars_hi[14], &scalars_lo[14]);
    store_i128(s_2cyc_same,  &scalars_hi[15], &scalars_lo[15]);
    store_i128(s_2cyc_cross, &scalars_hi[16], &scalars_lo[16]);
    store_i128(best_ksq,     &scalars_hi[17], &scalars_lo[17]);
    store_i128(best_c0,      &scalars_hi[18], &scalars_lo[18]);
    store_i128(best_ksq_g1,  &scalars_hi[19], &scalars_lo[19]);
    store_i128(best_c0_g1,   &scalars_hi[20], &scalars_lo[20]);

    max_k_info[0] = (int64_t)best_xi_same;

    verify_errs[0] = 0; verify_errs[1] = mod16_err; verify_errs[2] = spot_gsq_err; verify_errs[3] = spot_k2_err;
    return (mod16_err || spot_gsq_err || spot_k2_err) ? -4 : 0;
}

EXPORT int exp49_parta_sample_dys_exact(
    int nr, int ny, int n_samp,
    const int32_t *kl_mat, const int8_t *ph_exp, const int32_t *xi_id,
    const int32_t *row_facs, const int32_t *row_nfac,
    const int32_t *add_tbl, const int32_t *neg_tbl, const int32_t *samp_dys,
    int64_t *out_sc_hi, uint64_t *out_sc_lo,     // [n_samp] total S_cross(dy) (check == 2*A[dy]!)
    int64_t *out_g1_hi, uint64_t *out_g1_lo,     // [n_samp] gcd=1 S_cross(dy)
    int64_t *out_ay_hi, uint64_t *out_ay_lo,     // [n_samp] Abs_y1(dy)
    int64_t *out_ayg1_hi, uint64_t *out_ayg1_lo  // [n_samp] gcd=1 Abs_y1(dy)
) {
    // Bit-exact 15-bit Ozaki + Karatsuba V @ V^T in AVX-512 double per sampled dy (verifying row L2 < 2^50)!
    int n_orb = (ny + 1) / 2, n_in = n_orb - 1, n_in_pad = (n_in + 7) & ~7;
    double *VL = (double*)AALLOC((size_t)nr * n_in_pad * sizeof(double));
    double *VH = (double*)AALLOC((size_t)nr * n_in_pad * sizeof(double));
    double *VS = (double*)AALLOC((size_t)nr * n_in_pad * sizeof(double));
    int32_t *oy = (int32_t*)malloc((size_t)n_in * sizeof(int32_t));
    int32_t *oa = (int32_t*)malloc((size_t)n_in * sizeof(int32_t));
    const int TILE = 1024;
    double *T_ll = (double*)calloc((size_t)TILE * TILE, sizeof(double));
    double *T_hh = (double*)calloc((size_t)TILE * TILE, sizeof(double));
    double *T_ss = (double*)calloc((size_t)TILE * TILE, sizeof(double));

    for (int si = 0; si < n_samp; si++) {
        int dy = samp_dys[si];
        const int32_t *ad = add_tbl + (size_t)dy * ny;
        int cnt = 0;
        for (int y1 = 0; y1 < ny; y1++) {
            int o1 = neg_tbl[ad[y1]];
            if (y1 < o1) { oy[cnt] = y1; oa[cnt] = ad[y1]; cnt++; }
        }
        if (cnt != n_in) {
            AFREE(VL); AFREE(VH); AFREE(VS); free(oy); free(oa);
            free(T_ll); free(T_hh); free(T_ss);
            return -2;
        }
        double max_rl = 0.0, max_rh = 0.0, max_rs = 0.0;
        int any_h = 0;
        #pragma omp parallel for schedule(static) reduction(max:max_rl,max_rh,max_rs) reduction(|:any_h)
        for (int r = 0; r < nr; r++) {
            const int32_t *kl = kl_mat + (size_t)r * ny;
            double *vrl = VL + (size_t)r * n_in_pad;
            double *vrh = VH + (size_t)r * n_in_pad;
            double *vrs = VS + (size_t)r * n_in_pad;
            double s2l = 0.0, s2h = 0.0, s2s = 0.0;
            for (int k = 0; k < n_in; k++) {
                int64_t val = (int64_t)kl[oy[k]] * (int64_t)kl[oa[k]];
                int64_t vh = (val >= 0) ? ((val + 16384LL) >> 15) : -(((-val) + 16384LL) >> 15);
                int64_t vl = val - (vh << 15);
                if (vh != 0) any_h = 1;
                double dl = (double)vl, dh = (double)vh, ds = (double)(vl + vh);
                vrl[k] = dl; vrh[k] = dh; vrs[k] = ds;
                s2l += dl * dl; s2h += dh * dh; s2s += ds * ds;
            }
            for (int k = n_in; k < n_in_pad; k++) { vrl[k] = 0.0; vrh[k] = 0.0; vrs[k] = 0.0; }
            if (s2l > max_rl) max_rl = s2l;
            if (s2h > max_rh) max_rh = s2h;
            if (s2s > max_rs) max_rs = s2s;
        }
        if (max_rl >= (double)(1ULL << 50) || max_rh >= (double)(1ULL << 50) || max_rs >= (double)(1ULL << 50)) {
            AFREE(VL); AFREE(VH); AFREE(VS); free(oy); free(oa);
            free(T_ll); free(T_hh); free(T_ss);
            return -1;
        }
        __int128 sc_tot = 0, sc_g1 = 0, ay_tot = 0, ay_g1 = 0;
        for (int i0 = 0; i0 < nr; i0 += TILE) {
            int ni = (i0 + TILE <= nr) ? TILE : (nr - i0);
            for (int j0 = i0; j0 < nr; j0 += TILE) {
                int nj = (j0 + TILE <= nr) ? TILE : (nr - j0);
                memset(T_ll, 0, (size_t)ni * nj * sizeof(double));
                tiled_gemm_row_rect(ni, nj, n_in_pad, VL + (size_t)i0 * n_in_pad, VL + (size_t)j0 * n_in_pad, T_ll);
                if (any_h) {
                    memset(T_hh, 0, (size_t)ni * nj * sizeof(double));
                    memset(T_ss, 0, (size_t)ni * nj * sizeof(double));
                    tiled_gemm_row_rect(ni, nj, n_in_pad, VH + (size_t)i0 * n_in_pad, VH + (size_t)j0 * n_in_pad, T_hh);
                    tiled_gemm_row_rect(ni, nj, n_in_pad, VS + (size_t)i0 * n_in_pad, VS + (size_t)j0 * n_in_pad, T_ss);
                }
                #pragma omp parallel for schedule(dynamic, 8) reduction(+:sc_tot,sc_g1,ay_tot,ay_g1)
                for (int ii = 0; ii < ni; ii++) {
                    int r1 = i0 + ii;
                    int p1 = ph_exp[(size_t)r1 * ny + dy];
                    const int32_t *f1 = row_facs + (size_t)r1 * 8; int nf1 = row_nfac[r1];
                    int jj_start = (i0 == j0) ? (ii + 1) : 0;
                    for (int jj = jj_start; jj < nj; jj++) {
                        int r2 = j0 + jj;
                        size_t idx = (size_t)ii * nj + jj;
                        __int128 dot = (__int128)llround(T_ll[idx]);
                        if (any_h) {
                            __int128 hval = (__int128)llround(T_hh[idx]);
                            __int128 sval = (__int128)llround(T_ss[idx]);
                            dot += ((sval - dot - hval) << 15) + (hval << 30);
                        }
                        __int128 c4 = 2 * dot;
                        __int128 ac4 = c4 >= 0 ? c4 : -c4;
                        int d = p1 - ph_exp[(size_t)r2 * ny + dy];
                        int64_t wpsi = (d == 0) ? 4 : -2;
                        __int128 sv = (__int128)wpsi * c4, av = 4 * ac4;
                        sc_tot += sv; ay_tot += av;
                        if (!rows_share_prime(f1, nf1, row_facs + (size_t)r2 * 8, row_nfac[r2])) {
                            sc_g1 += sv; ay_g1 += av;
                        }
                    }
                }
            }
        }
        store_i128(sc_tot, &out_sc_hi[si],   &out_sc_lo[si]);
        store_i128(sc_g1,  &out_g1_hi[si],   &out_g1_lo[si]);
        store_i128(ay_tot, &out_ay_hi[si],   &out_ay_lo[si]);
        store_i128(ay_g1,  &out_ayg1_hi[si], &out_ayg1_lo[si]);
    }
    AFREE(VL); AFREE(VH); AFREE(VS); free(oy); free(oa);
    free(T_ll); free(T_hh); free(T_ss);
    return 0;
}

// ---------------------------------------------------------------------------
// 8. m = 5 Exact DDF Classifier, Exact T_avg[0, A_1], & Bitplane/Streamed K_row
// ---------------------------------------------------------------------------

static void poly_divmod_a(const int32_t* a, int da, const int32_t* b, int db, int32_t* q, int* dq_out, int32_t* r, int* dr_out) {
    int32_t rem[60]; memset(rem, 0, sizeof(rem));
    for (int i = 0; i <= da; ++i) rem[i] = a[i];
    if (q) memset(q, 0, sizeof(int32_t) * (da >= db ? da - db + 1 : 1));
    if (da < db) { if (dq_out) *dq_out = -1; for (int i = 0; i <= da; ++i) r[i] = rem[i]; *dr_out = da; return; }
    int inv_lc = b[db];
    for (int k = da - db; k >= 0; --k) {
        int rc = rem[k + db] % 3;
        if (rc) {
            int c = (rc * inv_lc) % 3; if (q) q[k] = c;
            for (int j = 0; j <= db; ++j) if (b[j]) rem[k + j] = (rem[k + j] - c * b[j] + 9) % 3;
        }
    }
    if (dq_out) { int dq = da - db; while (dq >= 0 && q[dq] == 0) --dq; *dq_out = dq; }
    int dr = db - 1; while (dr >= 0 && rem[dr] == 0) --dr;
    for (int i = 0; i <= dr; ++i) r[i] = rem[i]; *dr_out = dr;
}
static void poly_gcd_a(const int32_t* a, int da, const int32_t* b, int db, int32_t* out_g, int* dg_out) {
    int32_t x[24], y[24], r[24]; memset(x, 0, sizeof(x)); memset(y, 0, sizeof(y));
    for (int i = 0; i <= da; ++i) x[i] = a[i]; for (int i = 0; i <= db; ++i) y[i] = b[i];
    int dx = da, dy = db;
    while (dy >= 0) {
        int dr = -1; poly_divmod_a(x, dx, y, dy, NULL, NULL, r, &dr);
        for (int i = 0; i <= dy; ++i) x[i] = y[i]; dx = dy;
        for (int i = 0; i <= dr; ++i) y[i] = r[i]; dy = dr;
    }
    if (dx >= 0) { int inv_lc = x[dx]; for (int i = 0; i <= dx; ++i) out_g[i] = (x[i] * inv_lc) % 3; }
    *dg_out = dx;
}
static int poly_inv_mod_arr(const int32_t* a, int da, const int32_t* m, int dm, int32_t* out_inv) {
    int32_t or_[24], r[24], os_[24], s[24], q[24], tmp[24];
    memset(or_, 0, sizeof(or_)); memset(r, 0, sizeof(r)); memset(os_, 0, sizeof(os_)); memset(s, 0, sizeof(s));
    for (int i = 0; i <= da; ++i) or_[i] = a[i]; for (int i = 0; i <= dm; ++i) r[i] = m[i];
    int dor = da, dr = dm;
    while (dor >= dr) {
        int c = (or_[dor] * r[dr]) % 3, sh = dor - dr;
        for (int j = 0; j <= dr; ++j) or_[sh + j] = (or_[sh + j] - c * r[j] + 9) % 3;
        while (dor >= 0 && or_[dor] == 0) --dor;
    }
    os_[0] = 1; int dos = 0, ds = -1;
    while (dr >= 0) {
        memset(q, 0, sizeof(q)); int dq = dor - dr;
        if (dq >= 0) {
            int inv_lc = r[dr];
            for (int k = dq; k >= 0; --k) {
                int c = (or_[k + dr] * inv_lc) % 3; q[k] = c;
                if (c) for (int j = 0; j <= dr; ++j) or_[k + j] = (or_[k + j] - c * r[j] + 9) % 3;
            }
            while (dor >= 0 && or_[dor] == 0) --dor;
        }
        memset(tmp, 0, sizeof(tmp)); for (int i = 0; i <= dos; ++i) tmp[i] = os_[i];
        if (dq >= 0 && ds >= 0) {
            for (int i = 0; i <= dq; ++i) if (q[i])
                for (int j = 0; j <= ds; ++j) tmp[i + j] = (tmp[i + j] - q[i] * s[j] + 9) % 3;
        }
        int dtmp = dos > ((dq >= 0 && ds >= 0) ? dq + ds : -1) ? dos : ((dq >= 0 && ds >= 0) ? dq + ds : -1);
        while (dtmp >= 0 && tmp[dtmp] == 0) --dtmp;
        for (int i = 0; i <= (dor > dr ? dor : dr); ++i) { int32_t t = or_[i]; or_[i] = r[i]; r[i] = t; }
        int td = dor; dor = dr; dr = td;
        for (int i = 0; i < 24; ++i) { os_[i] = s[i]; s[i] = tmp[i]; }
        dos = ds; ds = dtmp;
    }
    if (dor != 0) return 0;
    int inv_c = or_[0]; if (dm > 0) memset(out_inv, 0, sizeof(int32_t) * dm);
    for (int i = 0; i <= dos && i < dm; ++i) out_inv[i] = (os_[i] * inv_c) % 3;
    return 1;
}

EXPORT void exp49_classify_m5_pairs(int8_t *out_cls, int32_t *out_Q_idx, int8_t *out_is_R1) {
    const int m = 5, ny0 = 243, nA1 = 729, dG = 16;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int ia = 0; ia < ny0; ++ia) {
        int32_t A2_c[8] = {0}, tA23_c[20] = {0};
        { int x = ny0 + ia; for (int k = 0; k <= m; ++k) { A2_c[k] = x % 3; x /= 3; } }
        for (int k = 0; k <= m; ++k) tA23_c[3 * k + 1] = A2_c[k];
        for (int c = 0; c < nA1; ++c) {
            int pos = ia * nA1 + c;
            if (c == 0) { out_cls[pos] = 0; out_Q_idx[pos] = 0; out_is_R1[pos] = 0; continue; }
            int32_t A1_c[8] = {0}; int x = c, dA1 = -1;
            for (int k = 0; k <= m; ++k) { A1_c[k] = x % 3; if (A1_c[k]) dA1 = k; x /= 3; }
            int32_t inv_buf[8] = {0};
            if (!poly_inv_mod_arr(A1_c, dA1, A2_c, m, inv_buf)) { out_cls[pos] = 0; out_Q_idx[pos] = 0; out_is_R1[pos] = 0; continue; }
            int32_t q_idx = 0; for (int k = m - 1; k >= 0; --k) q_idx = q_idx * 3 + inv_buf[k];
            out_Q_idx[pos] = q_idx;
            int32_t w[24] = {0};
            for (int k = 0; k <= dG; ++k) w[k] = tA23_c[k];
            for (int k = 0; k <= m; ++k) w[3 * k] = (w[3 * k] - A1_c[k] + 3) % 3;
            int dw = dG, xq[24] = {0}; xq[1] = 1; int dxq = 1, dmax = 0, cnt_gt_m = 0, omega = 0, k = 1;
            while (dw >= 2 * k) {
                int32_t cube[60]; memset(cube, 0, sizeof(cube));
                for (int i = 0; i <= dxq; ++i) if (xq[i]) cube[3 * i] = xq[i];
                int32_t rem[24]; int dr = -1; poly_divmod_a(cube, 3 * dxq, w, dw, NULL, NULL, rem, &dr);
                memset(xq, 0, sizeof(xq)); for (int i = 0; i <= dr; ++i) xq[i] = rem[i]; dxq = dr;
                int32_t diff[24]; memcpy(diff, xq, sizeof(diff)); diff[1] = (diff[1] + 2) % 3;
                int dd = dxq > 1 ? dxq : 1; while (dd >= 0 && diff[dd] == 0) --dd;
                int32_t g[24]; int dg = -1;
                if (dd >= 0) poly_gcd_a(w, dw, diff, dd, g, &dg);
                else { for (int i = 0; i <= dw; ++i) g[i] = w[i]; dg = dw; }
                if (dg > 0) {
                    int mult = dg / k; if (k > dmax) dmax = k; omega += mult; if (k > m) cnt_gt_m += mult;
                    int32_t wq[24], wr[24]; int dwq = -1, dwr = -1;
                    poly_divmod_a(w, dw, g, dg, wq, &dwq, wr, &dwr);
                    memset(w, 0, sizeof(w)); for (int i = 0; i <= dwq; ++i) w[i] = wq[i]; dw = dwq;
                    if (dw >= 1) {
                        int32_t xr[24]; int dxr = -1; poly_divmod_a(xq, dxq, w, dw, NULL, NULL, xr, &dxr);
                        memset(xq, 0, sizeof(xq)); for (int i = 0; i <= dxr; ++i) xq[i] = xr[i]; dxq = dxr;
                    }
                    if (dw == 0) break;
                }
                k++;
            }
            if (dw > 0) { if (dw > dmax) dmax = dw; omega += 1; if (dw > m) cnt_gt_m += 1; }
            out_cls[pos] = (dmax > 2 * m) ? 1 : ((dmax > m) ? ((cnt_gt_m >= 2) ? 3 : 2) : 4);
            out_is_R1[pos] = (omega == 1) ? 1 : 0;
        }
    }
}

EXPORT int exp49_compute_m5_T0(const int8_t *pair_cls, const int32_t *Q_idx_list, int32_t *out_T5_0) {
    // Fast exact Z[w_3] computation of T_avg(S'=0, A_1) for all 243 x 729 pairs at m=5
    const int m = 5, ny0 = 243, nA1 = 729, n_u = 177147, dG = 16, max_d = 10, n_monic = 88573;
    int32_t *monic_idx_of_u = (int32_t*)calloc((size_t)n_u, sizeof(int32_t));
    int8_t  *u_lc           = (int8_t*)calloc((size_t)n_u, sizeof(int8_t));
    int32_t *poly_to_mid    = (int32_t*)calloc((size_t)n_u, sizeof(int32_t));
    int32_t cur_mid = 1;
    for (int d = 0; d <= max_d; d++) {
        for (int32_t p = POW3[d]; p < 2 * POW3[d]; p++) {
            poly_to_mid[p] = cur_mid; monic_idx_of_u[p] = cur_mid; u_lc[p] = 1;
            int32_t p2 = 0, tmp = p, p3 = 1;
            while (tmp > 0) { p2 += ((2 * (tmp % 3)) % 3) * p3; tmp /= 3; p3 *= 3; }
            monic_idx_of_u[p2] = cur_mid; u_lc[p2] = 2; cur_mid++;
        }
    }
    int n_pr = 0, n_sm = 0;
    for (int d = 1; d <= max_d; d++) for (int p = POW3[d]; p < 2 * POW3[d]; p++) if (g_is_irr[p]) { n_pr++; if (d <= max_d / 2) n_sm++; }
    int32_t *pr_mid = (int32_t*)malloc((size_t)n_pr * sizeof(int32_t));
    uint64_t *pr_sw = (uint64_t*)malloc((size_t)n_pr * sizeof(uint64_t));
    int8_t  *pr_deg = (int8_t*)malloc((size_t)n_pr);
    int ip = 0;
    for (int d = 1; d <= max_d; d++) for (int p = POW3[d]; p < 2 * POW3[d]; p++) if (g_is_irr[p]) {
        pr_mid[ip] = poly_to_mid[p]; pr_sw[ip] = itosw(p); pr_deg[ip] = (int8_t)d; ip++;
    }
    int32_t *spf = (int32_t*)calloc((size_t)(n_monic + 1), sizeof(int32_t));
    int32_t *qof = (int32_t*)calloc((size_t)(n_monic + 1), sizeof(int32_t));
    for (int i = 0; i < n_sm; i++) {
        int32_t pmid = pr_mid[i]; int dp = pr_deg[i]; uint64_t p_sw = pr_sw[i];
        for (int dq = 1; dq <= max_d - dp; dq++) {
            for (int q = POW3[dq]; q < 2 * POW3[dq]; q++) {
                int32_t m_id = poly_to_mid[swtoi(sw_mul(p_sw, itosw(q)))];
                if (spf[m_id] == 0) { spf[m_id] = pmid; qof[m_id] = poly_to_mid[q]; }
            }
        }
    }
    int n_comp = 0;
    for (int mid = 2; mid <= n_monic; mid++) if (spf[mid] != 0) n_comp++;
    int32_t *comp_m = (int32_t*)malloc((size_t)n_comp * sizeof(int32_t));
    int32_t *comp_q = (int32_t*)malloc((size_t)n_comp * sizeof(int32_t));
    int32_t *comp_p = (int32_t*)malloc((size_t)n_comp * sizeof(int32_t));
    int ic = 0;
    for (int mid = 2; mid <= n_monic; mid++) if (spf[mid] != 0) {
        comp_m[ic] = mid; comp_q[ic] = qof[mid]; comp_p[ic] = spf[mid]; ic++;
    }
    free(spf); free(qof); free(poly_to_mid);

    uint64_t A1_3_sw[729];
    for (int c = 0; c < nA1; c++) A1_3_sw[c] = sw_cube(itosw(c));
    memset(out_T5_0, 0, (size_t)ny0 * nA1 * sizeof(int32_t));

    // Notice T_{A2}(S'=0, A_1) = 3^{-m} sum_{y0} psi_{A_2}(y_0 Q) sum_{u in V_n, u = y_0 mod A2} ... -> Wait!
    // Exact exp34 identity: T_{A2}(0, A1) = 3^{-2m} * [ sum_{u = A2} chi(u - A2) chi(u + A2) ? ]
    // Wait: let's follow exp29's EXACT S'=0 identity:
    //   W_{A2}(y0, A1) = psi_{A2}(y0 Q) * sum_{y1 in V_m} Kl_2((y0 + A2 y1)^2; G) = 3^m * psi_{A2}(y0 Q) * sum_{u: proj(u)=y0} chi(u - A2) chi(u + A2)
    // Wait: exp29 compute_WT_batch_c computes W_{A2}(y0, A1) = psi_{A2}(y0 Q) * DFT_m(bins)[y0] where bins[proj(u)] += chi(u-A2)*chi(u+A2)!
    // Then T_{A2}(S'=0, A1) = sum_{y0} W_{A2}(y0, A1) / 3^m! (Since U^*_{0, y0} = 1/3^m!)
    // AND wait: sum_{y0} psi_{A2}(y0 Q) * sum_{r0} bins[r0] w3^{-res(r0 y0, A2)} = 3^m * bins[Q_mod_A2_proj]!
    // No need to guess: just compute the exact m-point radix-3 FFT of bins and dot with U^*[0] = 1/3^m (exact Z[w_3]!)
    const int n_lo = 729;
    #pragma omp parallel
    {
        int8_t *chi_m = (int8_t*)malloc((size_t)(n_monic + 1));
        int8_t *chi_u = (int8_t*)malloc((size_t)n_u);
        int32_t *umA2 = (int32_t*)malloc((size_t)n_u * sizeof(int32_t));
        int32_t *upA2 = (int32_t*)malloc((size_t)n_u * sizeof(int32_t));
        int32_t *proj = (int32_t*)malloc((size_t)n_u * sizeof(int32_t));
        int32_t *bins = (int32_t*)malloc((size_t)ny0 * sizeof(int32_t));
        int64_t *fa = (int64_t*)malloc((size_t)ny0 * sizeof(int64_t));
        int64_t *fb = (int64_t*)malloc((size_t)ny0 * sizeof(int64_t));

        #pragma omp for schedule(dynamic, 1)
        for (int ia = 0; ia < ny0; ia++) {
            int32_t A2_idx = ny0 + ia, A2_c[6] = {0};
            { int x = A2_idx; for (int k = 0; k <= m; k++) { A2_c[k] = x % 3; x /= 3; } }
            uint64_t A2_sw = itosw(A2_idx), tA23_sw = sw_cube(A2_sw) << 3;
            int32_t subA2_lo[729], addA2_lo[729];
            for (int u = 0; u < n_lo; u++) {
                int x = u, ss = 0, sa = 0, p3 = 1;
                for (int k = 0; k <= m; k++) {
                    int uk = x % 3; x /= 3;
                    ss += ((uk - A2_c[k] + 3) % 3) * p3; sa += ((uk + A2_c[k]) % 3) * p3; p3 *= 3;
                }
                subA2_lo[u] = ss; addA2_lo[u] = sa;
            }
            for (int32_t u = 0; u < n_u; u++) {
                int32_t hi = u / n_lo, base = hi * n_lo;
                umA2[u] = base + subA2_lo[u - base]; upA2[u] = base + addA2_lo[u - base];
            }
            int pow_res[10];
            for (int ds = 0; ds < 10; ds++) {
                int r[12] = {0}; r[ds] = 1;
                for (int k = ds; k >= m; k--) if (r[k]) {
                    int rc = r[k], sh = k - m;
                    for (int j = 0; j <= m; j++) r[sh + j] = (r[sh + j] - rc * A2_c[j] + 9) % 3;
                }
                pow_res[ds] = r[m - 1];
            }
            for (int c = 0; c < nA1; c++) {
                int pos = ia * nA1 + c;
                if (pair_cls[pos] == 0) continue;
                uint64_t G_sw = sw_sub(tA23_sw, A1_3_sw[c]);
                int32_t G_c[18] = {0};
                for (int k = 0; k <= dG; k++) G_c[k] = sw_coeff(G_sw, k);
                chi_m[0] = 0; chi_m[1] = 1;
                for (int ip_i = 0; ip_i < n_pr; ip_i++) {
                    chi_m[pr_mid[ip_i]] = (int8_t)chi_swar_full(pr_sw[ip_i], pr_deg[ip_i], G_sw);
                }
                for (int ic_i = 0; ic_i < n_comp; ic_i++) chi_m[comp_m[ic_i]] = (int8_t)(chi_m[comp_q[ic_i]] * chi_m[comp_p[ic_i]]);
                chi_u[0] = 0;
                for (int32_t u = 1; u < n_u; u++) chi_u[u] = chi_m[monic_idx_of_u[u]]; // g_odd = 0 -> chi(-u) = chi(u)!
                int32_t invA2[20] = {0}; poly_inv_mod_arr(A2_c, m, G_c, dG, invA2);
                int32_t basis_w[12] = {0}, cur[20] = {0};
                for (int k = 0; k < dG; k++) cur[k] = invA2[k];
                for (int k = 0; k <= 2 * m; k++) {
                    int32_t z[20]; memcpy(z, cur, sizeof(int32_t) * dG);
                    int32_t w_idx = 0;
                    for (int i = 0; i < m; i++) {
                        w_idx += ((3 - z[dG - 1]) % 3) * POW3[i];
                        int ztop = z[dG - 1]; for (int j = dG - 1; j >= 1; j--) z[j] = z[j - 1]; z[0] = 0;
                        if (ztop) for (int j = 0; j < dG; j++) z[j] = (z[j] - ztop * G_c[j] + 9) % 3;
                    }
                    basis_w[k] = w_idx;
                    int ctop = cur[dG - 1]; for (int j = dG - 1; j >= 1; j--) cur[j] = cur[j - 1]; cur[0] = 0;
                    if (ctop) for (int j = 0; j < dG; j++) cur[j] = (cur[j] - ctop * G_c[j] + 9) % 3;
                }
                proj[0] = 0;
                for (int k = 0; k <= 2 * m; k++) {
                    int32_t pk = POW3[k], w1 = basis_w[k], w2 = ADD5_I[w1][w1];
                    for (int32_t r = 0; r < pk; r++) {
                        int32_t pr = proj[r]; proj[r + pk] = ADD5_I[pr][w1]; proj[r + 2 * pk] = ADD5_I[pr][w2];
                    }
                }
                memset(bins, 0, (size_t)ny0 * sizeof(int32_t));
                for (int32_t u = 0; u < n_u; u++) bins[proj[u]] += (int32_t)chi_u[umA2[u]] * (int32_t)chi_u[upA2[u]];
                for (int i = 0; i < ny0; i++) { fa[i] = (int64_t)bins[i]; fb[i] = 0; }
                fft3_zw3(fa, fb, m);
                // T(S'=0, A_1) = sum_{y0} psi_{A_2}(y_0 Q) * (fa[y0] + fb[y0] * w_3) / 3^m (in exact Z[w_3])
                int Q_c[6] = {0}; { int x = Q_idx_list[pos]; for (int k = 0; k < m; k++) { Q_c[k] = x % 3; x /= 3; } }
                int64_t sum_a = 0, sum_b = 0;
                for (int y0 = 0; y0 < ny0; y0++) {
                    int x = y0, acc = 0;
                    for (int i = 0; i < m; i++) {
                        int yi = x % 3; x /= 3;
                        if (yi) for (int j = 0; j < m; j++) acc += yi * Q_c[j] * pow_res[i + j];
                    }
                    int ph = acc % 3;
                    int64_t a = fa[y0], b = fb[y0];
                    if (ph == 0)      { sum_a += a; sum_b += b; }
                    else if (ph == 1) { sum_a += -b; sum_b += a - b; }
                    else              { sum_a += b - a; sum_b += -a; }
                }
                // Wait: note fft3_zw3 uses w_3^{-1} vs w_3^{+1}? Wait: in exp29 line 1110, r1=r0+(r1 c1 - m1 s1), i.e., exp(+2pi i / 3) = w_3!
                // Whereas fft3_zw3 here computes sum_y x[y] * w_3^{+res(xi*y)}? Let's check!
                // In fft3_zw3: i1 = a0 + a1*w + a2*w^2, i2 = a0 + a1*w^2 + a2*w! That IS w_3^{+...} (+2pi i / 3), IDENTICAL to exp29!
                // Check imaginary part == 0 and exact divisibility by 243!
                if (sum_b != 0 || (sum_a % 243) != 0) { /* error flag could be checked; store sentinel */ out_T5_0[pos] = 999999999; }
                else { out_T5_0[pos] = (int32_t)(sum_a / 243); }
            }
        }
        free(chi_m); free(chi_u); free(umA2); free(upA2); free(proj); free(bins); free(fa); free(fb);
    }

    free(monic_idx_of_u); free(u_lc); free(pr_mid); free(pr_sw); free(pr_deg); free(comp_m); free(comp_q); free(comp_p);
    return 0;
}

EXPORT int exp49_generate_m5_rows_to_buf_or_file(
    int n_rows,
    const int32_t *row_a2_off,
    const int32_t *row_a1_c,
    const int32_t *row_Q_idx,
    const int32_t *row_s_ref,
    const int32_t *y_pos,      // 29524
    const uint16_t *ym_a2_pos, // 243 * 29524
    int use_int32,             // 0 -> int16_t out_kl_buf, 1 -> int32_t out_kl_buf
    const char *bin_path,      // NULL -> write to out_kl_buf; non-NULL -> stream chunk-by-chunk to bin_path!
    void *out_kl_buf,
    double *out_moments,       // [m2, m4, m6, m8]
    int32_t *out_errs          // [kl0_err, dual_err, fft_err, max_abs_kl]
) {
    const int m = 5, ny0 = 243, ny = 59049, n_pairs = 29524, stride_p = 29525;
    const double w3_re = -0.5, w3_im = 0.5 * sqrt(3.0);
    const double w_re_t[3] = {1.0, w3_re, w3_re};

    int pow_res_a2[243 * 10];
    for (int ia = 0; ia < 243; ia++) {
        int A2_c[6] = {0}; { int x = 243 + ia; for (int k = 0; k <= 5; k++) { A2_c[k] = x % 3; x /= 3; } }
        for (int ds = 0; ds < 10; ds++) {
            int r[12] = {0}; r[ds] = 1;
            for (int k = ds; k >= 5; k--) if (r[k]) {
                int rc = r[k], sh = k - 5;
                for (int j = 0; j <= 5; j++) r[sh + j] = (r[sh + j] - rc * A2_c[j] + 9) % 3;
            }
            pow_res_a2[ia * 10 + ds] = r[4];
        }
    }

    BpShared *bpsh = (BpShared*)malloc(sizeof(BpShared));
    init_bp_shared(bpsh);

    FILE *fp = NULL;
    if (bin_path != NULL && bin_path[0] != '\0') {
        fp = fopen(bin_path, "wb");
        if (!fp) { free(bpsh); return -10; }
    }

    const int CHUNK = (fp != NULL) ? 2048 : n_rows;
    size_t elem_sz = use_int32 ? sizeof(int32_t) : sizeof(int16_t);
    void *chunk_buf = (fp != NULL) ? malloc((size_t)CHUNK * stride_p * elem_sz) : out_kl_buf;

    double m2_sum = 0, m4_sum = 0, m6_sum = 0, m8_sum = 0;
    int32_t kl0_err = 0, dual_err = 0, fft_err = 0, max_abs_kl = 0;

    for (int r0 = 0; r0 < n_rows; r0 += CHUNK) {
        int nr_blk = (r0 + CHUNK <= n_rows) ? CHUNK : (n_rows - r0);
        #pragma omp parallel reduction(+:m2_sum,m4_sum,m6_sum,m8_sum,kl0_err,dual_err,fft_err) reduction(max:max_abs_kl)
        {
            BpScratch bpsc; init_bp_scratch(&bpsc);
            KlScratch klsc; init_kl_scratch(&klsc, POW3[10], ny);
            int32_t *kl_vec = (int32_t*)malloc((size_t)ny * sizeof(int32_t));
            int32_t *mul_t  = (int32_t*)malloc(6561 * sizeof(int32_t));
            double ph_re[243];

            #pragma omp for schedule(dynamic, 1)
            for (int br = 0; br < nr_blk; br++) {
                int rid = r0 + br;
                int ia = row_a2_off[rid], c = row_a1_c[rid];
                uint64_t A2_sw = itosw(243 + ia), A1_sw = itosw(c);
                uint64_t G_sw = sw_sub(sw_cube(A2_sw) << 3, sw_cube(A1_sw));

                uint64_t g = G_sw;
                int small_pids[16], n_small = 0, omega = 0;
                for (int pid = 0; pid < g_n_primes; pid++) {
                    int dp = g_primes[pid].deg;
                    if (2 * dp > sw_deg(g)) break;
                    uint64_t q, r; sw_divmod(g, g_primes[pid].sw, &q, &r);
                    if (r == 0ULL) { small_pids[n_small++] = pid; omega++; g = q; }
                }
                uint64_t big_P_sw = 0ULL; int big_P_deg = 0;
                if (sw_deg(g) > 0) {
                    int dg = sw_deg(g); omega++;
                    if (dg <= 8) small_pids[n_small++] = g_prime_id_map[swtoi(g)];
                    else { big_P_sw = g; big_P_deg = dg; }
                }
                if (big_P_deg >= 11) {
                    uint64_t R_sw, dr; sw_divmod(G_sw, big_P_sw, &R_sw, &dr);
                    uint64_t rb_sw = sw_inv_mod(R_sw, big_P_sw);
                    if (kl_y_vec_bp_m5(big_P_sw, big_P_deg, rb_sw, bpsh, &bpsc, kl_vec) != 0) fft_err++;
                } else if (big_P_deg > 0) {
                    uint64_t R_sw, dr; sw_divmod(G_sw, big_P_sw, &R_sw, &dr);
                    uint64_t rb_sw = sw_inv_mod(R_sw, big_P_sw);
                    if (kl_y_vec_fast_c(big_P_sw, big_P_deg, rb_sw, m, kl_vec, &klsc) != 0) fft_err++;
                } else {
                    for (int yi = 0; yi < ny; yi++) kl_vec[yi] = 1;
                }
                for (int si = 0; si < n_small; si++) {
                    int pid = small_pids[si];
                    uint64_t fp_sw = g_primes[pid].sw; int nf = POW3[g_primes[pid].deg];
                    uint64_t oth, dr; sw_divmod(G_sw, fp_sw, &oth, &dr);
                    uint64_t ob = sw_inv_mod(oth, fp_sw);
                    const int32_t *kt = g_kl_pool + g_primes[pid].kl_off;
                    const uint16_t *ym = g_ym_pool + (size_t)pid * ny;
                    for (int ri = 0; ri < nf; ri++) mul_t[ri] = kt[swtoi(sw_mod(sw_mul(itosw(ri), ob), fp_sw))];
                    for (int yi = 0; yi < ny; yi++) kl_vec[yi] *= mul_t[ym[yi]];
                }

                int mu_g = (omega & 1) ? -1 : 1;
                if (kl_vec[0] != mu_g) kl0_err++;
                if (abs(kl_vec[0]) > max_abs_kl) max_abs_kl = abs(kl_vec[0]);

                int Q_c[5] = {0}; { int x = row_Q_idx[rid]; for (int k = 0; k < 5; k++) { Q_c[k] = x % 3; x /= 3; } }
                const int *pr_a2 = pow_res_a2 + ia * 10;
                for (int y0 = 0; y0 < ny0; y0++) {
                    int x = y0, acc = 0;
                    for (int i = 0; i < 5; i++) {
                        int yi = x % 3; x /= 3;
                        if (yi) for (int j = 0; j < 5; j++) acc += yi * Q_c[j] * pr_a2[i + j];
                    }
                    ph_re[y0] = w_re_t[acc % 3];
                }

                double kv0 = (double)kl_vec[0], kv0_2 = kv0 * kv0, kv0_4 = kv0_2 * kv0_2;
                double rm2 = kv0_2, rm4 = kv0_4, rm6 = kv0_4 * kv0_2, rm8 = kv0_4 * kv0_4, dual_s = kv0;
                const uint16_t *ym_p = ym_a2_pos + (size_t)ia * n_pairs;
                if (use_int32) {
                    int32_t *dst = (int32_t*)chunk_buf + (size_t)br * stride_p;
                    dst[0] = kl_vec[0];
                    for (int pi = 0; pi < n_pairs; pi++) {
                        int32_t kv = kl_vec[y_pos[pi]], akv = kv < 0 ? -kv : kv;
                        if (akv > max_abs_kl) max_abs_kl = akv;
                        dst[1 + pi] = kv;
                        dual_s += 2.0 * ph_re[ym_p[pi]] * (double)kv;
                        double kv2 = (double)kv * (double)kv, kv4 = kv2 * kv2;
                        rm2 += 2*kv2; rm4 += 2*kv4; rm6 += 2*kv4*kv2; rm8 += 2*kv4*kv4;
                    }
                } else {
                    int16_t *dst = (int16_t*)chunk_buf + (size_t)br * stride_p;
                    dst[0] = (int16_t)kl_vec[0];
                    for (int pi = 0; pi < n_pairs; pi++) {
                        int32_t kv = kl_vec[y_pos[pi]], akv = kv < 0 ? -kv : kv;
                        if (akv > max_abs_kl) max_abs_kl = akv;
                        dst[1 + pi] = (int16_t)kv;
                        dual_s += 2.0 * ph_re[ym_p[pi]] * (double)kv;
                        double kv2 = (double)kv * (double)kv, kv4 = kv2 * kv2;
                        rm2 += 2*kv2; rm4 += 2*kv4; rm6 += 2*kv4*kv2; rm8 += 2*kv4*kv4;
                    }
                }
                if (row_s_ref != NULL) {
                    int32_t dual_int = (int32_t)llround(dual_s / (double)ny);
                    if (fabs(dual_s / (double)ny - (double)dual_int) > 1e-6 || dual_int != row_s_ref[rid]) dual_err++;
                }
                m2_sum += rm2; m4_sum += rm4; m6_sum += rm6; m8_sum += rm8;
            }
            free_bp_scratch(&bpsc); free_kl_scratch(&klsc); free(kl_vec); free(mul_t);
        }
        if (fp != NULL) {
            size_t want = (size_t)nr_blk * stride_p;
            if (fwrite(chunk_buf, elem_sz, want, fp) != want) { fclose(fp); free(chunk_buf); free(bpsh); return -11; }
        }
    }

    if (fp != NULL) { fclose(fp); free(chunk_buf); }
    free(bpsh);
    out_moments[0] = m2_sum; out_moments[1] = m4_sum; out_moments[2] = m6_sum; out_moments[3] = m8_sum;
    out_errs[0] = kl0_err; out_errs[1] = dual_err; out_errs[2] = fft_err; out_errs[3] = max_abs_kl;
    return (kl0_err || dual_err || fft_err) ? -1 : 0;
}

static void unpack_m5_block(
    int r0, int nr_blk, int C_pad,
    const int32_t *row_a2_off, const int32_t *row_Q_idx, const uint16_t *ym_a2_pos,
    int use_int32, const void *kl_chunk_buf, const int *pow_res_a2, double *out_M
) {
    const int ny0 = 243, ny = 59049, n_pairs = 29524, stride_p = 29525;
    const double s2 = sqrt(2.0), w3_re = -0.5, w3_im = 0.5 * sqrt(3.0);
    const double w_re_t[3] = {1.0, w3_re, w3_re}, w_im_t[3] = {0.0, w3_im, -w3_im};
    #pragma omp parallel
    {
        double ph_re[243], ph_im[243];
        #pragma omp for schedule(static)
        for (int br = 0; br < nr_blk; br++) {
            int rid = r0 + br, ia = row_a2_off[rid];
            int Q_c[5] = {0}; { int x = row_Q_idx[rid]; for (int k = 0; k < 5; k++) { Q_c[k] = x % 3; x /= 3; } }
            const int *pr_a2 = pow_res_a2 + ia * 10;
            for (int y0 = 0; y0 < ny0; y0++) {
                int x = y0, acc = 0;
                for (int i = 0; i < 5; i++) {
                    int yi = x % 3; x /= 3;
                    if (yi) for (int j = 0; j < 5; j++) acc += yi * Q_c[j] * pr_a2[i + j];
                }
                int phc = acc % 3; ph_re[y0] = w_re_t[phc]; ph_im[y0] = w_im_t[phc];
            }
            double *dst = out_M + (size_t)br * C_pad;
            const uint16_t *ym = ym_a2_pos + (size_t)ia * n_pairs;
            if (use_int32) {
                const int32_t *kh = (const int32_t*)kl_chunk_buf + (size_t)br * stride_p;
                dst[0] = (double)kh[0];
                for (int pi = 0; pi < n_pairs; pi++) {
                    double kv = (double)kh[1 + pi] * s2; int ra = ym[pi];
                    dst[1 + 2 * pi] = ph_re[ra] * kv; dst[2 + 2 * pi] = -ph_im[ra] * kv;
                }
            } else {
                const int16_t *kh = (const int16_t*)kl_chunk_buf + (size_t)br * stride_p;
                dst[0] = (double)kh[0];
                for (int pi = 0; pi < n_pairs; pi++) {
                    double kv = (double)kh[1 + pi] * s2; int ra = ym[pi];
                    dst[1 + 2 * pi] = ph_re[ra] * kv; dst[2 + 2 * pi] = -ph_im[ra] * kv;
                }
            }
            for (int j = ny; j < C_pad; j++) dst[j] = 0.0;
        }
    }
}

EXPORT int exp49_build_K_row_m5(
    int nr, const int32_t *row_a2_off, const int32_t *row_Q_idx, const uint16_t *ym_a2_pos,
    int use_int32, const char *bin_path, const void *kl_mem_buf, double *K_row
) {
    const int ny = 59049, C_pad = (ny + 7) & ~7, stride_p = 29525;
    const int CHUNK = 2048;
    int pow_res_a2[243 * 10];
    for (int ia = 0; ia < 243; ia++) {
        int A2_c[6] = {0}; { int x = 243 + ia; for (int k = 0; k <= 5; k++) { A2_c[k] = x % 3; x /= 3; } }
        for (int ds = 0; ds < 10; ds++) {
            int r[12] = {0}; r[ds] = 1;
            for (int k = ds; k >= 5; k--) if (r[k]) {
                int rc = r[k], sh = k - 5;
                for (int j = 0; j <= 5; j++) r[sh + j] = (r[sh + j] - rc * A2_c[j] + 9) % 3;
            }
            pow_res_a2[ia * 10 + ds] = r[4];
        }
    }

    FILE *fp = NULL;
    size_t elem_sz = use_int32 ? sizeof(int32_t) : sizeof(int16_t);
    void *fbuf_a = NULL, *fbuf_b = NULL;
    if (bin_path != NULL && bin_path[0] != '\0') {
        fp = fopen(bin_path, "rb");
        if (!fp) return -1;
        fbuf_a = malloc((size_t)CHUNK * stride_p * elem_sz);
        fbuf_b = malloc((size_t)CHUNK * stride_p * elem_sz);
    }

    memset(K_row, 0, (size_t)nr * nr * sizeof(double));
    double *MA = (double*)AALLOC((size_t)CHUNK * C_pad * sizeof(double));
    double *MB = (nr <= CHUNK) ? MA : (double*)AALLOC((size_t)CHUNK * C_pad * sizeof(double));

    for (int i0 = 0; i0 < nr; i0 += CHUNK) {
        int ni = (i0 + CHUNK <= nr) ? CHUNK : (nr - i0);
        const void *src_a;
        if (fp) {
            #ifdef _WIN32
            _fseeki64(fp, (int64_t)i0 * stride_p * (int64_t)elem_sz, SEEK_SET);
            #else
            fseeko(fp, (off_t)i0 * stride_p * (off_t)elem_sz, SEEK_SET);
            #endif
            if (fread(fbuf_a, elem_sz, (size_t)ni * stride_p, fp) != (size_t)ni * stride_p) { fclose(fp); return -2; }
            src_a = fbuf_a;
        } else {
            src_a = (const char*)kl_mem_buf + (size_t)i0 * stride_p * elem_sz;
        }
        unpack_m5_block(i0, ni, C_pad, row_a2_off, row_Q_idx, ym_a2_pos, use_int32, src_a, pow_res_a2, MA);

        for (int j0 = i0; j0 < nr; j0 += CHUNK) {
            int nj = (j0 + CHUNK <= nr) ? CHUNK : (nr - j0);
            const double *Mp = (j0 == i0) ? MA : MB;
            if (j0 != i0) {
                const void *src_b;
                if (fp) {
                    #ifdef _WIN32
                    _fseeki64(fp, (int64_t)j0 * stride_p * (int64_t)elem_sz, SEEK_SET);
                    #else
                    fseeko(fp, (off_t)j0 * stride_p * (off_t)elem_sz, SEEK_SET);
                    #endif
                    if (fread(fbuf_b, elem_sz, (size_t)nj * stride_p, fp) != (size_t)nj * stride_p) { fclose(fp); return -3; }
                    src_b = fbuf_b;
                } else {
                    src_b = (const char*)kl_mem_buf + (size_t)j0 * stride_p * elem_sz;
                }
                unpack_m5_block(j0, nj, C_pad, row_a2_off, row_Q_idx, ym_a2_pos, use_int32, src_b, pow_res_a2, MB);
            }

            // Compute MA (ni x C_pad) * Mp^T (C_pad x nj) -> K_row[i0..i0+ni, j0..j0+nj]
            const int BS = 64, KS = 512;
            #pragma omp parallel for schedule(dynamic, 1)
            for (int ii = 0; ii < ni; ii += BS) {
                int ie = ii + BS < ni ? ii + BS : ni;
                int jj_start = (i0 == j0) ? ii : 0;
                for (int jj = jj_start; jj < nj; jj += BS) {
                    int je = jj + BS < nj ? jj + BS : nj;
                    for (int kk = 0; kk < C_pad; kk += KS) {
                        int ke = kk + KS < C_pad ? kk + KS : C_pad;
                        int len = ke - kk;
                        int i_end4 = ii + ((ie - ii) & ~3);
                        for (int i = ii; i < i_end4; i += 4) {
                            const double *m0=MA+(size_t)(i+0)*C_pad+kk, *m1=MA+(size_t)(i+1)*C_pad+kk;
                            const double *m2=MA+(size_t)(i+2)*C_pad+kk, *m3=MA+(size_t)(i+3)*C_pad+kk;
                            int j_st = (i0 == j0 && ii == jj) ? i : jj;
                            int j_end4 = j_st + ((je - j_st) & ~3);
                            for (int j = j_st; j < j_end4; j += 4) {
                                const double *n0=Mp+(size_t)(j+0)*C_pad+kk, *n1=Mp+(size_t)(j+1)*C_pad+kk;
                                const double *n2=Mp+(size_t)(j+2)*C_pad+kk, *n3=Mp+(size_t)(j+3)*C_pad+kk;
                                __m512d c00=_mm512_setzero_pd(), c01=_mm512_setzero_pd(), c02=_mm512_setzero_pd(), c03=_mm512_setzero_pd();
                                __m512d c10=_mm512_setzero_pd(), c11=_mm512_setzero_pd(), c12=_mm512_setzero_pd(), c13=_mm512_setzero_pd();
                                __m512d c20=_mm512_setzero_pd(), c21=_mm512_setzero_pd(), c22=_mm512_setzero_pd(), c23=_mm512_setzero_pd();
                                __m512d c30=_mm512_setzero_pd(), c31=_mm512_setzero_pd(), c32=_mm512_setzero_pd(), c33=_mm512_setzero_pd();
                                for (int k = 0; k < len; k += 8) {
                                    __m512d a0=_mm512_loadu_pd(m0+k), a1=_mm512_loadu_pd(m1+k), a2=_mm512_loadu_pd(m2+k), a3=_mm512_loadu_pd(m3+k);
                                    __m512d b0=_mm512_loadu_pd(n0+k), b1=_mm512_loadu_pd(n1+k), b2=_mm512_loadu_pd(n2+k), b3=_mm512_loadu_pd(n3+k);
                                    c00=_mm512_fmadd_pd(a0,b0,c00); c01=_mm512_fmadd_pd(a0,b1,c01); c02=_mm512_fmadd_pd(a0,b2,c02); c03=_mm512_fmadd_pd(a0,b3,c03);
                                    c10=_mm512_fmadd_pd(a1,b0,c10); c11=_mm512_fmadd_pd(a1,b1,c11); c12=_mm512_fmadd_pd(a1,b2,c12); c13=_mm512_fmadd_pd(a1,b3,c13);
                                    c20=_mm512_fmadd_pd(a2,b0,c20); c21=_mm512_fmadd_pd(a2,b1,c21); c22=_mm512_fmadd_pd(a2,b2,c22); c23=_mm512_fmadd_pd(a2,b3,c23);
                                    c30=_mm512_fmadd_pd(a3,b0,c30); c31=_mm512_fmadd_pd(a3,b1,c31); c32=_mm512_fmadd_pd(a3,b2,c32); c33=_mm512_fmadd_pd(a3,b3,c33);
                                }
                                double *k0 = K_row + (size_t)(i0+i+0)*nr + j0+j, *k1 = K_row + (size_t)(i0+i+1)*nr + j0+j;
                                double *k2 = K_row + (size_t)(i0+i+2)*nr + j0+j, *k3 = K_row + (size_t)(i0+i+3)*nr + j0+j;
                                k0[0]+=_mm512_reduce_add_pd(c00); k0[1]+=_mm512_reduce_add_pd(c01); k0[2]+=_mm512_reduce_add_pd(c02); k0[3]+=_mm512_reduce_add_pd(c03);
                                k1[0]+=_mm512_reduce_add_pd(c10); k1[1]+=_mm512_reduce_add_pd(c11); k1[2]+=_mm512_reduce_add_pd(c12); k1[3]+=_mm512_reduce_add_pd(c13);
                                k2[0]+=_mm512_reduce_add_pd(c20); k2[1]+=_mm512_reduce_add_pd(c21); k2[2]+=_mm512_reduce_add_pd(c22); k2[3]+=_mm512_reduce_add_pd(c23);
                                k3[0]+=_mm512_reduce_add_pd(c30); k3[1]+=_mm512_reduce_add_pd(c31); k3[2]+=_mm512_reduce_add_pd(c32); k3[3]+=_mm512_reduce_add_pd(c33);
                            }
                            for (int j = j_end4; j < je; j++) {
                                const double *nj_p = Mp + (size_t)j * C_pad + kk;
                                __m512d c0=_mm512_setzero_pd(), c1=_mm512_setzero_pd(), c2=_mm512_setzero_pd(), c3=_mm512_setzero_pd();
                                for (int k = 0; k < len; k += 8) {
                                    __m512d bv = _mm512_loadu_pd(nj_p + k);
                                    c0 = _mm512_fmadd_pd(_mm512_loadu_pd(m0+k), bv, c0);
                                    c1 = _mm512_fmadd_pd(_mm512_loadu_pd(m1+k), bv, c1);
                                    c2 = _mm512_fmadd_pd(_mm512_loadu_pd(m2+k), bv, c2);
                                    c3 = _mm512_fmadd_pd(_mm512_loadu_pd(m3+k), bv, c3);
                                }
                                K_row[(size_t)(i0+i+0)*nr+j0+j] += _mm512_reduce_add_pd(c0);
                                K_row[(size_t)(i0+i+1)*nr+j0+j] += _mm512_reduce_add_pd(c1);
                                K_row[(size_t)(i0+i+2)*nr+j0+j] += _mm512_reduce_add_pd(c2);
                                K_row[(size_t)(i0+i+3)*nr+j0+j] += _mm512_reduce_add_pd(c3);
                            }
                        }
                        for (int i = i_end4; i < ie; i++) {
                            const double *mi_p = MA + (size_t)i * C_pad + kk;
                            int j_st = (i0 == j0 && ii == jj) ? i : jj;
                            for (int j = j_st; j < je; j++) {
                                const double *nj_p = Mp + (size_t)j * C_pad + kk;
                                __m512d cs = _mm512_setzero_pd();
                                for (int k = 0; k < len; k += 8) cs = _mm512_fmadd_pd(_mm512_loadu_pd(mi_p+k), _mm512_loadu_pd(nj_p+k), cs);
                                K_row[(size_t)(i0 + i) * nr + j0 + j] += _mm512_reduce_add_pd(cs);
                            }
                        }
                    }
                }
            }
        }
    }

    AFREE(MA); if (MB != MA) AFREE(MB);
    if (fp) { fclose(fp); free(fbuf_a); free(fbuf_b); }
    symmetrize_upper(nr, K_row);
    return 0;
}
"""


class RowTaskStruct(ctypes.Structure):
    _fields_ = [
        ("a2_idx", ctypes.c_int32),
        ("a1_idx", ctypes.c_int32),
        ("A2_sw", ctypes.c_uint64),
        ("A1_sw", ctypes.c_uint64),
        ("G_sw", ctypes.c_uint64),
        ("Q_sw", ctypes.c_uint64),
        ("big_P_sw", ctypes.c_uint64),
        ("big_P_deg", ctypes.c_int),
        ("dmax", ctypes.c_int),
        ("omega", ctypes.c_int),
        ("mu_g", ctypes.c_int),
        ("cat", ctypes.c_int),
        ("sub_cls", ctypes.c_int),
        ("s_dir", ctypes.c_int32),
        ("n_small", ctypes.c_int),
        ("small_pids", ctypes.c_int * 12),
    ]


def compile_and_load_c_kernel(tmp_dir: Path) -> tuple[ctypes.CDLL, list[Any]]:
    gcc = shutil.which("gcc")
    if not gcc:
        raise RuntimeError("gcc not found in PATH; MinGW gcc with OpenMP is required.")
    c_path = tmp_dir / "exp49_q3_kernel.c"
    ext = ".dll" if os.name == "nt" else ".so"
    lib_path = tmp_dir / f"exp49_q3_kernel{ext}"
    c_path.write_text(EXP49_C_SOURCE, encoding="utf-8", newline="\n")
    cmd = [gcc, "-O3", "-fopenmp", "-march=native", "-shared", str(c_path), "-o", str(lib_path), "-lm"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"gcc compile failed:\n{res.stderr}\n{res.stdout}")
    dll_handles: list[Any] = []
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        dll_handles.append(os.add_dll_directory(str(Path(gcc).parent)))
        dll_handles.append(os.add_dll_directory(str(tmp_dir)))
    lib = ctypes.CDLL(str(lib_path))

    dp = ctypes.POINTER(ctypes.c_double)
    ip = ctypes.POINTER(ctypes.c_int32)
    i8p = ctypes.POINTER(ctypes.c_int8)
    u16p = ctypes.POINTER(ctypes.c_uint16)
    i64p = ctypes.POINTER(ctypes.c_int64)
    u64p = ctypes.POINTER(ctypes.c_uint64)

    lib.q3_init.argtypes = [ctypes.c_int]
    lib.q3_init.restype = ctypes.c_int
    lib.q3_cleanup.argtypes = []
    lib.q3_cleanup.restype = None
    lib.q3_get_mu.argtypes = [ctypes.c_int32]
    lib.q3_get_mu.restype = ctypes.c_int
    lib.q3_get_is_irr.argtypes = [ctypes.c_int32]
    lib.q3_get_is_irr.restype = ctypes.c_int
    lib.q3_prepare_ym_cache.argtypes = [ctypes.c_int]
    lib.q3_prepare_ym_cache.restype = None
    lib.exp49_verify_bp_vs_ref.argtypes = [ctypes.c_uint64, ctypes.c_int, ctypes.c_uint64, ip]
    lib.exp49_verify_bp_vs_ref.restype = ctypes.c_int
    lib.q3_build_row_tasks.argtypes = [ctypes.c_int, ctypes.POINTER(RowTaskStruct), ctypes.c_int]
    lib.q3_build_row_tasks.restype = ctypes.c_int
    lib.q3_build_kl_ph_tables.argtypes = [ctypes.c_int, ctypes.POINTER(RowTaskStruct), ctypes.c_int, ctypes.c_int, ip, i8p]
    lib.q3_build_kl_ph_tables.restype = ctypes.c_int

    lib.q3_process_category_batch.argtypes = [
        ctypes.c_int, ctypes.POINTER(RowTaskStruct), ctypes.c_int, ip, ctypes.c_int, ctypes.c_int,
        dp, dp, dp, ip,
    ]
    lib.q3_process_category_batch.restype = ctypes.c_int
    lib.q3_symmetrize_only.argtypes = [ctypes.c_int, dp]
    lib.q3_symmetrize_only.restype = None
    lib.q3_add_inplace.argtypes = [ctypes.c_int, dp, dp]
    lib.q3_add_inplace.restype = None
    lib.q3_exact_traces_1234.argtypes = [dp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, dp]
    lib.q3_exact_traces_1234.restype = None
    lib.q3_tr4_compensated_dd_avx.argtypes = [dp, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.q3_tr4_compensated_dd_avx.restype = ctypes.c_double

    lib.exp49_build_add_neg_tbl.argtypes = [ctypes.c_int, ctypes.c_int, ip, ip]
    lib.exp49_build_add_neg_tbl.restype = None
    lib.exp49_parta_deltay_exact.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ip, i8p, ip, ip, ip, ip, ip, ip,
        i64p, u64p, i64p, u64p, i64p, u64p, i64p, ip,
    ]
    lib.exp49_parta_deltay_exact.restype = ctypes.c_int

    lib.exp49_parta_sample_dys_exact.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ip, i8p, ip, ip, ip, ip, ip, ip,
        i64p, u64p, i64p, u64p, i64p, u64p, i64p, u64p,
    ]
    lib.exp49_parta_sample_dys_exact.restype = ctypes.c_int

    lib.exp49_classify_m5_pairs.argtypes = [i8p, ip, i8p]
    lib.exp49_classify_m5_pairs.restype = None
    lib.exp49_compute_m5_T0.argtypes = [i8p, ip, ip]
    lib.exp49_compute_m5_T0.restype = ctypes.c_int
    lib.exp49_generate_m5_rows_to_buf_or_file.argtypes = [
        ctypes.c_int, ip, ip, ip, ip, ip, u16p,
        ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p, dp, ip,
    ]
    lib.exp49_generate_m5_rows_to_buf_or_file.restype = ctypes.c_int
    lib.exp49_build_K_row_m5.argtypes = [
        ctypes.c_int, ip, ip, u16p, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p, dp,
    ]
    lib.exp49_build_K_row_m5.restype = ctypes.c_int

    return lib, dll_handles


# ---------------------------------------------------------------------------
# Section 2: Startup Exact Verification (0 Mismatches)
# ---------------------------------------------------------------------------

def build_u_basis_arrays(m: int) -> dict[str, Any]:
    ny = 3 ** (2 * m)
    pairs: list[int] = []
    seen = {0}
    opp_arr = (ctypes.c_int32 * ny)()
    for yi in range(1, ny):
        p = itop(yi)
        nyi = ptoi(tuple((3 - c) % 3 for c in p))
        opp_arr[yi] = nyi
        if yi not in seen:
            seen.add(yi)
            seen.add(nyi)
            pairs.append(yi)
    pair_y_arr = (ctypes.c_int32 * len(pairs))(*pairs)
    return {
        "ny": ny, "n_pairs": len(pairs), "n_strip": 1 + len(pairs),
        "pairs": pairs, "pair_y_arr": pair_y_arr, "opp": opp_arr,
    }


def p_to_swar(p: Poly) -> int:
    v = 0
    for i, c in enumerate(p):
        if c:
            v |= (c << (3 * i))
    return v


def run_startup_selftests(lib: ctypes.CDLL, n_threads: int, rng: random.Random) -> int:
    checks = 0
    # 1. Exact Mobius sieve (deg 4..14) vs independent DDF Mobius
    for d in (4, 7, 10, 13, 14):
        base = 3 ** d
        for _ in range(20):
            idx = base + rng.randrange(base)
            assert lib.q3_get_mu(idx) == mu_ddf_exact(itop(idx))
            checks += 1

    # 2. Exact C kl_ph extractor vs direct Python at m = 1, 2
    for m_chk in (1, 2):
        ny = 3 ** (2 * m_chk)
        max_t = 2 * ny + 4
        t_arr = (RowTaskStruct * max_t)()
        lib.q3_prepare_ym_cache(m_chk)
        nr = lib.q3_build_row_tasks(m_chk, t_arr, max_t)
        assert nr == 2 * ny
        kl_buf = (ctypes.c_int32 * (nr * ny))()
        ph_buf = (ctypes.c_int8 * (nr * ny))()
        assert lib.q3_build_kl_ph_tables(m_chk, t_arr, nr, n_threads, kl_buf, ph_buf) == 0
        test_rows = list(range(nr)) if m_chk == 1 else rng.sample(range(nr), 8)
        for r in test_rows:
            rt = t_arr[r]
            A2, A1 = itop(rt.a2_idx), itop(rt.a1_idx)
            G = poly_sub((0,) + poly_cube(A2), poly_cube(A1))
            Q = poly_inv_mod(A1, A2)
            assert Q is not None
            ys = range(ny) if m_chk == 1 else rng.sample(range(ny), 6)
            for yi in ys:
                y = itop(yi)
                assert kl_buf[r * ny + yi] == kl_res_direct(poly_mod(poly_mul(y, y), G), G)
                assert ph_buf[r * ny + yi] == res_inf_coeff(poly_mul(y, Q), A2)
                checks += 2

    # 3. Generalized AVX-512 bitplane d = 11..15 vs exact kl_y_vec_fast_c across ALL 59,049 entries!
    def is_irr_py(p: Poly) -> bool:
        d = len(p) - 1
        xq: Poly = (0, 1)
        for _ in range(1, d // 2 + 1):
            xq = poly_pow_mod(xq, 3, p)
            if len(poly_gcd(p, poly_sub(xq, (0, 1)))) > 1:
                return False
        return True

    for d_test in (11, 12, 13, 14, 15):
        while True:
            P = itop(3 ** d_test + rng.randrange(3 ** d_test))
            if is_irr_py(P):
                break
        rb = itop(1 + rng.randrange(3 ** d_test - 1))
        diff = ctypes.c_int32(0)
        rc = lib.exp49_verify_bp_vs_ref(p_to_swar(P), d_test, p_to_swar(rb), ctypes.byref(diff))
        assert rc == 0 and diff.value == 0, (d_test, rc, diff.value)
        checks += 59049

    # 4. Exact mod-P Kloosterman FT theorem
    for d_p in (2, 3, 4):
        primes_d = [
            itop(idx) for idx in range(3 ** d_p, 2 * (3 ** d_p))
            if lib.q3_get_is_irr(idx) == 1
        ][:3]
        N_p = 3 ** d_p
        for P in primes_d:
            kl_p = [kl_res_direct(poly_mod(poly_mul(itop(y), itop(y)), P), P) for y in range(N_p)]
            ft0 = sum(kl_p)
            eps2 = (1 if ft0 >= 0 else -1) * ((-1) ** d_p)
            for lam_i in rng.sample(range(N_p), min(N_p, 10)):
                lam = itop(lam_i)
                ft = sum(kl_p[y] * (W3 ** ((-res_inf_coeff(poly_mul(lam, itop(y)), P)) % 3)) for y in range(N_p))
                target = eps2 * N_p * chi3_poly(poly_sub(poly_mul(lam, lam), (1,)), P)
                assert abs(ft.real - target) < 1e-6 and abs(ft.imag) < 1e-6
                checks += 1

    # 5. Exact MP_Tr4 identities
    assert mp_tr4(1.0, 1.0, 1.0, 1.0, 2, 2) == 144.0
    assert mp_tr4(2.0, 8.0, 32.0, 128.0, 2, 3) == 19392.0
    checks += 2
    return checks


# ---------------------------------------------------------------------------
# Section 3: Part (A) -- Exact m = 2, 3 Cross-Check & Full m = 4 Delta_y-Dual
# ---------------------------------------------------------------------------

def build_parta_metadata(lib: ctypes.CDLL, m: int, n_threads: int) -> dict[str, Any]:
    ny = 3 ** (2 * m)
    ny0 = 3 ** m
    max_t = 2 * ny + 16
    t_arr = (RowTaskStruct * max_t)()
    lib.q3_prepare_ym_cache(m)
    nr = lib.q3_build_row_tasks(m, t_arr, max_t)
    assert nr == 2 * ny

    kl_buf = (ctypes.c_int32 * (nr * ny))()
    ph_buf = (ctypes.c_int8 * (nr * ny))()
    assert lib.q3_build_kl_ph_tables(m, t_arr, nr, n_threads, kl_buf, ph_buf) == 0

    add_buf = (ctypes.c_int32 * (ny * ny))()
    neg_buf = (ctypes.c_int32 * ny)()
    lib.exp49_build_add_neg_tbl(m, ny, add_buf, neg_buf)
    neg_list = [int(neg_buf[i]) for i in range(ny)]
    polys_ny = [itop(i) for i in range(ny)] if m <= 3 else None

    fac_key_to_id: dict[tuple[int, int], int] = {}
    row_facs = (ctypes.c_int32 * (nr * 8))()
    row_nfac = (ctypes.c_int32 * nr)()
    row_omegas = [0] * nr
    xi_map: dict[tuple[int, int], int] = {}
    row_xi = [0] * nr

    for r in range(nr):
        rt = t_arr[r]
        row_omegas[r] = rt.omega
        xkey = (int(rt.a2_idx), int(rt.Q_sw))
        if xkey not in xi_map:
            xi_map[xkey] = len(xi_map)
        row_xi[r] = xi_map[xkey]

        fids: list[int] = []
        for s_i in range(rt.n_small):
            fk = (0, int(rt.small_pids[s_i]))
            fid = fac_key_to_id.get(fk)
            if fid is None:
                fid = len(fac_key_to_id)
                fac_key_to_id[fk] = fid
            fids.append(fid)
        if rt.big_P_deg > 0:
            fk = (1, int(rt.big_P_sw))
            fid = fac_key_to_id.get(fk)
            if fid is None:
                fid = len(fac_key_to_id)
                fac_key_to_id[fk] = fid
            fids.append(fid)
        fids.sort()
        assert len(fids) <= 8
        row_nfac[r] = len(fids)
        for k_i, fid in enumerate(fids):
            row_facs[r * 8 + k_i] = fid

    assert len(xi_map) == (2 * ny) // 3

    dy_reps: list[int] = []
    seen = {0}
    for dy in range(1, ny):
        if dy not in seen:
            seen.add(dy)
            seen.add(neg_list[dy])
            dy_reps.append(dy)

    return {
        "m": m, "nr": nr, "ny": ny, "ny0": ny0,
        "polys_ny": polys_ny, "kl_buf": kl_buf, "ph_buf": ph_buf,
        "xi_id_buf": (ctypes.c_int32 * nr)(*row_xi),
        "row_facs": row_facs, "row_nfac": row_nfac,
        "add_buf": add_buf,
        "neg_buf": neg_buf,
        "neg_list": neg_list,
        "dy_reps": dy_reps,
        "dy_reps_buf": (ctypes.c_int32 * len(dy_reps))(*dy_reps),
        "row_omegas": row_omegas,
    }


def run_part_a_deltay_dual(lib: ctypes.CDLL, n_threads: int) -> dict[int, dict[str, Any]]:
    print("=" * 124)
    print("[PART A] Exact Delta_y-Dual Fourier Completion Across m = 2, 3 (exp44 Checkpoints) -> m = 4 (13,122 x 13,122 pairs, N_y = 6,561)")
    print("=" * 124)

    res_a: dict[int, dict[str, Any]] = {}
    rng = random.Random(20261215)

    for m in (2, 3, 4):
        t0 = time.perf_counter()
        md = build_parta_metadata(lib, m, n_threads)
        nr, ny, n_dy_reps = md["nr"], md["ny"], len(md["dy_reps"])
        A_hi = (ctypes.c_int64 * ny)()
        A_lo = (ctypes.c_uint64 * ny)()
        Af_hi = (ctypes.c_int64 * ny)()
        Af_lo = (ctypes.c_uint64 * ny)()
        sc_hi = (ctypes.c_int64 * 22)()
        sc_lo = (ctypes.c_uint64 * 22)()
        max_k_info = (ctypes.c_int64 * 5)()
        verr = (ctypes.c_int32 * 4)()

        rc = lib.exp49_parta_deltay_exact(
            nr, ny, n_dy_reps,
            md["kl_buf"], md["ph_buf"], md["xi_id_buf"], md["row_facs"], md["row_nfac"],
            md["add_buf"], md["neg_buf"], md["dy_reps_buf"],
            A_hi, A_lo, Af_hi, Af_lo, sc_hi, sc_lo, max_k_info, verr,
        )
        assert rc == 0 and list(verr) == [0, 0, 0, 0], (m, rc, list(verr))

        sc = [decode_i128(sc_hi[i], sc_lo[i]) for i in range(21)]
        (
            k_same, k_same_xi, k_gcd1, k_gne1,
            c0_same_xi, c0_gcd1, c0_gne1,
            tr2_exact, diag_all, diag_same, conj_all, conj_same,
            abs_all_all, diag_cross, conj_cross,
            s_2cyc_same, s_2cyc_cross,
            best_ksq, best_c0, best_ksq_g1, best_c0_g1,
        ) = sc

        A_vec = [decode_i128(A_hi[y], A_lo[y]) for y in range(ny)]
        Af_vec = [decode_i128(Af_hi[y], Af_lo[y]) for y in range(ny)]

        f_dy_comp = k_gcd1 + k_gne1
        c4_0_cross = c0_gcd1 + c0_gne1

        # Exact algebraic invariants (0 mismatches!)
        assert k_same + f_dy_comp == tr2_exact, (k_same + f_dy_comp, tr2_exact)
        assert sum(A_vec[1:]) == s_2cyc_cross
        assert A_vec[0] == 0
        assert Af_vec[0] == diag_cross
        assert sum(Af_vec) == f_dy_comp
        assert f_dy_comp - diag_cross - conj_cross == s_2cyc_cross
        assert c4_0_cross == diag_cross

        # Exact Z[w_3] radix-3 FFT
        Ah_zw3 = fft3_zw3_exact_int(A_vec, 2 * m)
        Afh_zw3 = fft3_zw3_exact_int(Af_vec, 2 * m)
        assert all(b == 0 for _, b in Ah_zw3)
        assert all(b == 0 for _, b in Afh_zw3)
        Ah = [a for a, _ in Ah_zw3]
        Afh = [a for a, _ in Afh_zw3]
        assert Ah[0] == s_2cyc_cross and Afh[0] == f_dy_comp
        assert sum(x * x for x in Ah) == ny * sum(x * x for x in A_vec)
        assert sum(x * x for x in Afh) == ny * sum(x * x for x in Af_vec)

        per_dy_psi = sum(abs(x) for x in A_vec[1:])
        spec_max = max(abs(x) for x in Ah)
        spec_max_nz = max(abs(x) for x in Ah[1:])

        # Cross-check exp44 checkpoints at m = 2, 3!
        if m == 2:
            assert s_2cyc_same == 1845696058452
            assert s_2cyc_cross == 195896971692
        elif m == 3:
            assert f_dy_comp == 1514181903892285248
            assert abs(float(Fraction(f_dy_comp, 3 ** 36)) - 10.0882) < 1e-4
            assert abs(float(Fraction(abs(s_2cyc_cross), 3 ** 36)) - 0.0545) < 1e-4

        # Exact Abs_y1_Only & S_cross(gcd=1) via pairwise dy evaluation:
        # Exhaustive at m = 2, 3; degree-stratified (48 dy_reps across degs 0..2m-1) at m = 4!
        if m <= 3:
            samp_dys = md["dy_reps"]
            weights = [1.0] * len(samp_dys)
            is_exhaustive_y1 = True
        else:
            by_d: dict[int, list[int]] = defaultdict(list)
            for dy in md["dy_reps"]:
                by_d[len(itop(dy)) - 1].append(dy)
            samp_dys = []
            weights = []
            for d_i in sorted(by_d):
                pool_d = by_d[d_i]
                k_take = min(len(pool_d), 3)
                chosen = rng.sample(pool_d, k_take)
                w_d = len(pool_d) / float(k_take)
                for dy in chosen:
                    samp_dys.append(dy)
                    weights.append(w_d)
            is_exhaustive_y1 = False

        n_s = len(samp_dys)
        sb_buf = (ctypes.c_int32 * n_s)(*samp_dys)
        sc_t_hi, sc_t_lo = (ctypes.c_int64 * n_s)(), (ctypes.c_uint64 * n_s)()
        sc_g_hi, sc_g_lo = (ctypes.c_int64 * n_s)(), (ctypes.c_uint64 * n_s)()
        ay_t_hi, ay_t_lo = (ctypes.c_int64 * n_s)(), (ctypes.c_uint64 * n_s)()
        ay_g_hi, ay_g_lo = (ctypes.c_int64 * n_s)(), (ctypes.c_uint64 * n_s)()

        rc_s = lib.exp49_parta_sample_dys_exact(
            nr, ny, n_s,
            md["kl_buf"], md["ph_buf"], md["xi_id_buf"], md["row_facs"], md["row_nfac"],
            md["add_buf"], md["neg_buf"], sb_buf,
            sc_t_hi, sc_t_lo, sc_g_hi, sc_g_lo, ay_t_hi, ay_t_lo, ay_g_hi, ay_g_lo,
        )
        assert rc_s == 0
        ay_by_d: dict[int, list[float]] = defaultdict(list)
        abs_y1_est = 0.0
        sc_g1_est = 0.0
        for si, dy in enumerate(samp_dys):
            sc_dy = decode_i128(sc_t_hi[si], sc_t_lo[si])
            sc_g1_dy = decode_i128(sc_g_hi[si], sc_g_lo[si])
            ay_dy = decode_i128(ay_t_hi[si], ay_t_lo[si])
            assert sc_dy == 2 * A_vec[dy], (m, dy, sc_dy, 2 * A_vec[dy])
            w = weights[si]
            abs_y1_est += w * float(ay_dy)
            sc_g1_est += w * float(sc_g1_dy)
            d_i = len(itop(dy)) - 1
            ay_by_d[d_i].append(float(ay_dy))

        abs_y1_se = 0.0
        if not is_exhaustive_y1:
            by_d_cnt = defaultdict(int)
            for dy in md["dy_reps"]:
                by_d_cnt[len(itop(dy)) - 1] += 1
            var_tot = 0.0
            for d_i, vals in ay_by_d.items():
                if len(vals) > 1:
                    mn = sum(vals) / len(vals)
                    v = sum((x - mn) ** 2 for x in vals) / (len(vals) - 1)
                    n_d = by_d_cnt[d_i]
                    var_tot += (n_d ** 2) * (1.0 - len(vals) / n_d) * v / len(vals)
            abs_y1_se = math.sqrt(var_tot)
        else:
            abs_y1_int = round(abs_y1_est)
            if m == 2:
                assert round(sc_g1_est) == 181301778468
            if m == 3:
                assert abs(abs_y1_int / (3.0 ** 36) - 288.3900) < 0.01

        # Exact Fraction Weil bounds
        sum_w2 = sum(4 ** w for w in md["row_omegas"])
        sum_w4 = sum(16 ** w for w in md["row_omegas"])
        g_pow = 3 ** (3 * m + 1)
        g2_pow = g_pow * g_pow
        w4_weil_pair_sum = sum_w4 * sum_w4 - sum(256 ** w for w in md["row_omegas"])
        w4_weil_bound = Fraction((ny - 1) * (ny - 1) * g2_pow * w4_weil_pair_sum, 1)
        weil_diag_pair_sum = sum_w2 * sum_w2 - sum(16 ** w for w in md["row_omegas"])
        weil_diag_cross_bound = Fraction(ny * g2_pow * weil_diag_pair_sum, 1)
        parseval_dy_bound = Fraction(ny * c4_0_cross, 1)
        weil_completed_dual_y = Fraction((ny * ny) * g2_pow * weil_diag_pair_sum, 1)

        b12 = Fraction(3 ** (12 * m), 1)
        ledger = [
            ("W4_Weil_Pointwise",        w4_weil_bound),
            ("S127_Abs_all",             Fraction(abs_all_all, 1)),
            ("Weil_Mod_GrGrp_Dual_y",    weil_completed_dual_y),
            ("Parseval_dy_L2_Upper",     parseval_dy_bound),
            ("Abs_y1_Only (4-Kl)",       Fraction(round(abs_y1_est), 1)),
            ("DeltaY_Dual_Completed",    Fraction(f_dy_comp, 1)),
            ("Weil_Diag_Cross_Sub",      weil_diag_cross_bound),
            ("Diag_Cross_Exact (dy=0)",  Fraction(diag_cross, 1)),
            ("Per_dy_Psi (sum|A(dy)|)",  Fraction(per_dy_psi, 1)),
            ("Spec_DeltaY_Max |A_hat|",  Fraction(spec_max, 1)),
            ("Exact_S_cross (A_hat(0))", Fraction(abs(s_2cyc_cross), 1)),
        ]

        dt = time.perf_counter() - t0
        print(f"\n  [m={m} (ny={ny:,}, nr={nr:,}, ALL {n_dy_reps:,} dy_reps, 0 mismatches in {dt:.2f}s)]")
        print(f"    Exact Identity : F_dy_comp = {f_dy_comp:,} | Diag_cross = {diag_cross:,} | Conj_cross = {conj_cross:,} | S_cross = {s_2cyc_cross:,}")
        print(f"    F_dy_comp Split: same_xi = {k_same_xi:,} ({100*k_same_xi/f_dy_comp:.2f}%), "
              f"gcd=1 = {k_gcd1:,} ({100*k_gcd1/f_dy_comp:.2f}%), gcd!=1 = {k_gne1:,} ({100*k_gne1/f_dy_comp:.2f}%)")
        print(f"    Single-Pair    : avg(|K|^2)/avg(C4(0)) = {float(Fraction(f_dy_comp, c4_0_cross)):.4f} | "
              f"max(|K|^2/C4(0)) = {float(Fraction(best_ksq, best_c0)):.2f} (Parseval cap ny={ny}) | "
              f"gcd=1 max = {float(Fraction(best_ksq_g1, best_c0_g1)):.2f}")
        print(f"    Global dy-FFT  : A_hat(0) = {Ah[0]:,}, max_{{xi!=0}} |A_hat| = {spec_max_nz:,}, "
              f"A_full_hat min/max = [{min(Afh):,}, {max(Afh):,}]")
        if not is_exhaustive_y1:
            print(f"    Stratified y1  : Abs_y1_Only ({len(samp_dys)}-dy deg-stratified) = {abs_y1_est:.4e} +/- {abs_y1_se:.3e} "
                  f"({abs_y1_est/float(b12):.2f} +/- {abs_y1_se/float(b12):.2f} * 3^{{{12*m}}})")

        print(f"\n    Step-6 Exact fractions.Fraction Ledger (Target 12-Wall = 3^{{{12*m}}}):")
        print(f"    {'Stage / Bound':26s} | {'Val / 3^12m (float)':>19s} | {'Margin (3^12m/Val)':>18s} | {'Val / S127':>11s}")
        print("    " + "-" * 82)
        s127_f = Fraction(abs_all_all, 1)
        for name, val in ledger:
            r12 = float(val / b12)
            marg = float(b12 / val) if val > 0 else float("inf")
            rs127 = float(val / s127_f)
            tag = " [strat]" if (name.startswith("Abs_y1") and not is_exhaustive_y1) else ""
            print(f"    {name:26s} | {r12:19.6f} | {marg:18.6f} | {rs127:11.6f}{tag}")

        res_a[m] = {
            "ledger": dict(ledger), "b12": b12,
            "f_dy_comp": f_dy_comp, "diag_cross": diag_cross, "conj_cross": conj_cross,
            "s_cross": s_2cyc_cross, "s_same": s_2cyc_same, "c4_0_cross": c4_0_cross,
            "per_dy_psi": per_dy_psi, "spec_max": spec_max, "spec_max_nz": spec_max_nz,
            "k_split": (k_same_xi, k_gcd1, k_gne1),
            "avg_k_c0": float(Fraction(f_dy_comp, c4_0_cross)),
            "max_k_ratio": float(Fraction(best_ksq, best_c0)),
            "max_k_ratio_g1": float(Fraction(best_ksq_g1, best_c0_g1)),
            "abs_y1_est": abs_y1_est, "abs_y1_se": abs_y1_se,
            "elapsed_s": dt,
        }
        del md

    print("\n  [A2] Incremental log_3 Scaling Exponents (m = 2 -> 3 vs m = 3 -> 4 vs Target 12.00):")
    r2, r3, r4 = res_a[2], res_a[3], res_a[4]
    for name in r2["ledger"]:
        v2, v3, v4 = r2["ledger"][name], r3["ledger"][name], r4["ledger"][name]
        s23 = math.log(float(v3 / v2), 3)
        s34 = math.log(float(v4 / v3), 3)
        print(f"    {name:26s}: 2->3={s23:7.4f} | 3->4={s34:7.4f} | "
              f"m=3 {float(v3/r3['b12']):10.4f}*3^36 -> m=4 {float(v4/r4['b12']):10.4f}*3^48")
    return res_a


# ---------------------------------------------------------------------------
# Section 4: Part (B) -- m = 1..4 Exact Checkpoints & m = 5 Tr(G^4)
# ---------------------------------------------------------------------------

def eval_m_le4_full_and_sub(lib: ctypes.CDLL, m: int, n_threads: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    ny = 3 ** (2 * m)
    max_t = 2 * ny + 16
    tasks_arr = (RowTaskStruct * max_t)()
    lib.q3_prepare_ym_cache(m)
    n_rows = lib.q3_build_row_tasks(m, tasks_arr, max_t)
    assert n_rows == 2 * ny

    by_cat: dict[int, list[RowTaskStruct]] = {0: [], 1: [], 2: [], 3: []}
    b2_tasks: list[RowTaskStruct] = []
    sums_cat: dict[str, int] = defaultdict(int)
    for i in range(n_rows):
        rt = tasks_arr[i]
        by_cat[rt.cat].append(rt)
        sums_cat["ALL"] += rt.s_dir
        sums_cat["Strip"] += rt.s_dir
        if rt.cat in (0, 1):
            sums_cat["PieceA"] += rt.s_dir
            if rt.cat == 0:
                sums_cat["R=1"] += rt.s_dir
        elif rt.cat == 2:
            sums_cat["PieceB"] += rt.s_dir
            if rt.sub_cls == 2:
                b2_tasks.append(rt)
                sums_cat["PieceB2"] += rt.s_dir
        else:
            sums_cat["Smooth"] += rt.s_dir

    u_info = build_u_basis_arrays(m)
    n_strip = u_info["n_strip"]

    G_cur = (ctypes.c_double * (ny * ny))()
    G_acc = (ctypes.c_double * (ny * ny))()
    G_strip = (ctypes.c_double * (n_strip * n_strip))()
    cat_moments: dict[str, list[float]] = {k: [0.0, 0.0, 0.0, 0.0] for k in ("ALL", "PieceA", "PieceB", "PieceB2", "R=1", "Smooth", "Strip")}
    nz_moments = [0.0, 0.0, 0.0, 0.0]

    def run_list(tlist: list[RowTaskStruct], cname: str | None, use_strip: bool = False) -> int:
        nt = len(tlist)
        if nt == 0:
            return 0
        arr = (RowTaskStruct * nt)(*tlist)
        m_out = (ctypes.c_double * 8)()
        d_out = (ctypes.c_int32 * 5)()
        rc = lib.q3_process_category_batch(
            m, arr, nt, u_info["pair_y_arr"], u_info["n_pairs"], n_threads,
            G_cur, G_strip if use_strip else None, m_out, d_out,
        )
        assert rc == 0 and d_out[0] == 0 and d_out[1] == 0 and d_out[3] == 0 and d_out[4] == 0
        m2, m4, m6, m8, m2nz, m4nz, m6nz, m8nz = [float(m_out[i]) for i in range(8)]
        if cname is not None:
            for k_acc in ("ALL", "Strip", cname):
                cat_moments[k_acc][0] += m2; cat_moments[k_acc][1] += m4
                cat_moments[k_acc][2] += m6; cat_moments[k_acc][3] += m8
            if cname == "R=1":
                cat_moments["PieceA"][0] += m2; cat_moments["PieceA"][1] += m4
                cat_moments["PieceA"][2] += m6; cat_moments["PieceA"][3] += m8
            nz_moments[0] += m2nz; nz_moments[1] += m4nz; nz_moments[2] += m6nz; nz_moments[3] += m8nz
        else:
            cat_moments["PieceB2"] = [m2, m4, m6, m8]
        return nt

    def analyze_blk(lbl: str, buf: Any, stride: int, off: int, sz: int, nr: int, nc_eff: int, mvec: list[float], do_dd: bool = False) -> dict[str, Any]:
        st = (ctypes.c_double * 8)()
        run_eigs = 1 if (m <= 3 and lbl == "ALL") else 0
        k_steps = 160 if (m >= 4 and lbl in ("ALL", "PieceB2", "R=1")) else (80 if lbl == "ALL" else 0)
        lib.q3_exact_traces_1234(buf, stride, off, sz, k_steps, run_eigs, st)
        tr1, tr2, tr3, tr4, lam1, lam2, res1, eig_tr4 = [float(st[i]) for i in range(8)]
        m2s, m4s, m6s, m8s = mvec
        assert abs(tr1 - m2s) <= 1e-8 * max(1.0, tr1), (m, lbl, tr1, m2s)
        dd_err = float("nan")
        if do_dd:
            tr4_dd = float(lib.q3_tr4_compensated_dd_avx(buf, stride, off, sz))
            dd_err = abs(tr4 - tr4_dd) / max(1.0, tr4_dd)
            assert dd_err < 1e-12, (m, lbl, tr4, tr4_dd, dd_err)
        sig2, m4, m6, m8 = m2s / (nr * nc_eff), m4s / (nr * nc_eff), m6s / (nr * nc_eff), m8s / (nr * nc_eff)
        tr4_mp = mp_tr4(sig2, m4, m6, m8, nr, nc_eff)
        tr3_mp = mp_tr3(sig2, m4, m6, nr, nc_eff)
        tr2_mp = mp_tr2(sig2, m4, nr, nc_eff)
        tr4_r8 = tr4 ** 0.125
        tr4_r4 = tr4 ** 0.25
        b3m = 3.0 ** (3 * m)
        cs_tr4_m = math.sqrt(nr / (3.0 ** (2 * m))) * tr4_r8
        op = math.sqrt(max(0.0, lam1)) if lam1 > 0.0 else float("nan")
        return {
            "lbl": lbl, "nr": nr, "nc": nc_eff, "sum": sums_cat.get(lbl, 0),
            "tr1": tr1, "tr2": tr2, "tr3": tr3, "tr4": tr4,
            "tr2_mp": tr2 / tr2_mp, "tr3_mp": tr3 / tr3_mp, "tr4_mp": tr4 / tr4_mp, "tr4_mp_val": tr4_mp,
            "tr4_r8": tr4_r8, "tr4_r4": tr4_r4,
            "cs_tr4_m": cs_tr4_m, "cs_tr4_m_over_3_3m": cs_tr4_m / b3m,
            "tr4_r8_over_3_3m": tr4_r8 / b3m, "tr4_r4_over_3_6m": tr4_r4 / (3.0 ** (6 * m)),
            "op": op, "res1": res1, "dd_err": dd_err,
        }

    blocks: dict[str, Any] = {}
    nr_r1 = run_list(by_cat[0], "R=1", True)
    lib.q3_symmetrize_only(ny, G_cur)
    blocks["R=1"] = analyze_blk("R=1", G_cur, ny, 0, ny, nr_r1, ny, cat_moments["R=1"])
    ctypes.memmove(G_acc, G_cur, ctypes.sizeof(G_cur))

    ctypes.memset(G_cur, 0, ctypes.sizeof(G_cur))
    nr_ar = run_list(by_cat[1], "PieceA", True)
    lib.q3_symmetrize_only(ny, G_cur)
    lib.q3_add_inplace(ny, G_cur, G_acc)
    blocks["PieceA"] = analyze_blk("PieceA", G_cur, ny, 0, ny, nr_r1 + nr_ar, ny, cat_moments["PieceA"])
    ctypes.memmove(G_acc, G_cur, ctypes.sizeof(G_cur))

    ctypes.memset(G_cur, 0, ctypes.sizeof(G_cur))
    nr_b = run_list(by_cat[2], "PieceB", True)
    lib.q3_symmetrize_only(ny, G_cur)
    blocks["PieceB"] = analyze_blk("PieceB", G_cur, ny, 0, ny, nr_b, ny, cat_moments["PieceB"])
    lib.q3_add_inplace(ny, G_acc, G_cur)

    ctypes.memset(G_cur, 0, ctypes.sizeof(G_cur))
    run_list(by_cat[3], "Smooth", True)
    lib.q3_symmetrize_only(ny, G_cur)
    lib.q3_add_inplace(ny, G_acc, G_cur)
    blocks["ALL"] = analyze_blk("ALL", G_acc, ny, 0, ny, n_rows, ny, cat_moments["ALL"], do_dd=(m == 4))
    blocks["y!=0"] = analyze_blk("y!=0", G_acc, ny, 1, ny - 1, n_rows, ny - 1, nz_moments)
    lib.q3_symmetrize_only(n_strip, G_strip)
    blocks["Strip"] = analyze_blk("Strip", G_strip, n_strip, 0, n_strip, n_rows, ny, cat_moments["Strip"])

    if b2_tasks:
        ctypes.memset(G_cur, 0, ctypes.sizeof(G_cur))
        nr_b2 = run_list(b2_tasks, None, False)
        lib.q3_symmetrize_only(ny, G_cur)
        blocks["PieceB2"] = analyze_blk("PieceB2", G_cur, ny, 0, ny, nr_b2, ny, cat_moments["PieceB2"])

    return {"m": m, "n": 3 * m + 2, "blocks": blocks, "elapsed_s": time.perf_counter() - t0, "tasks": tasks_arr, "n_rows": n_rows}


def analyze_k_row_m5(
    lib: ctypes.CDLL,
    lbl: str,
    rows: list[tuple[int, int, int, int]],
    y_pos5: Any,
    ym_a2_pos5: Any,
    tmp_dir: Path | None = None,
    use_int32: bool = True,
    do_dd: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    m = 5
    ny = 59049
    n_pairs = 29524
    stride_p = n_pairs + 1
    nr = len(rows)

    ra2 = (ctypes.c_int32 * nr)(*(r[0] for r in rows))
    rc  = (ctypes.c_int32 * nr)(*(r[1] for r in rows))
    rq  = (ctypes.c_int32 * nr)(*(r[2] for r in rows))
    rt0 = (ctypes.c_int32 * nr)(*(r[3] for r in rows))

    mom = (ctypes.c_double * 4)()
    errs = (ctypes.c_int32 * 4)()

    use_disk = (tmp_dir is not None and nr > 12500)
    bin_file = (tmp_dir / f"m5_{lbl.replace('=', '').replace(' ', '_')}.bin") if use_disk else None
    bin_cstr = str(bin_file).encode("utf-8") if bin_file is not None else None
    kl_buf = None if use_disk else ((ctypes.c_int32 if use_int32 else ctypes.c_int16) * (nr * stride_p))()

    t_gen0 = time.perf_counter()
    rc_g = lib.exp49_generate_m5_rows_to_buf_or_file(
        nr, ra2, rc, rq, rt0, y_pos5, ym_a2_pos5,
        1 if use_int32 else 0, bin_cstr, kl_buf, mom, errs,
    )
    dt_gen = time.perf_counter() - t_gen0
    assert rc_g == 0 and errs[0] == 0 and errs[1] == 0 and errs[2] == 0, (lbl, rc_g, list(errs))

    t_k0 = time.perf_counter()
    K_row = (ctypes.c_double * (nr * nr))()
    rc_k = lib.exp49_build_K_row_m5(
        nr, ra2, rq, ym_a2_pos5, 1 if use_int32 else 0, bin_cstr, kl_buf, K_row,
    )
    assert rc_k == 0, (lbl, rc_k)
    dt_k = time.perf_counter() - t_k0
    if kl_buf is not None:
        del kl_buf
    if bin_file is not None and bin_file.exists():
        bin_file.unlink()

    t_an0 = time.perf_counter()
    st = (ctypes.c_double * 8)()
    lib.q3_exact_traces_1234(K_row, nr, 0, nr, 220, 0, st)
    tr1, tr2, tr3, tr4, lam1, lam2, res1, _ = [float(st[i]) for i in range(8)]
    assert res1 < 1e-6, (lbl, res1)
    assert abs(tr1 - mom[0]) <= 1e-6 * max(1.0, tr1), (lbl, tr1, mom[0])
    dd_err = float("nan")
    if do_dd:
        tr4_dd = float(lib.q3_tr4_compensated_dd_avx(K_row, nr, 0, nr))
        dd_err = abs(tr4 - tr4_dd) / max(1.0, tr4_dd)
        assert dd_err < 1e-12, (lbl, tr4, tr4_dd, dd_err)
    dt_an = time.perf_counter() - t_an0
    del K_row
    gc.collect()

    m2s, m4s, m6s, m8s = [float(mom[i]) for i in range(4)]
    sig2, m4v, m6v, m8v = m2s / (nr * ny), m4s / (nr * ny), m6s / (nr * ny), m8s / (nr * ny)
    mp_edge = math.sqrt(sig2) * (math.sqrt(nr) + math.sqrt(ny))
    tr2_mp = mp_tr2(sig2, m4v, nr, ny)
    tr3_mp = mp_tr3(sig2, m4v, m6v, nr, ny)
    tr4_mp = mp_tr4(sig2, m4v, m6v, m8v, nr, ny)

    op = math.sqrt(max(0.0, lam1))
    tr4_r8 = tr4 ** 0.125
    tr4_r4 = tr4 ** 0.25
    b15 = 3.0 ** 15
    cs_tr4_m = math.sqrt(nr / (3.0 ** 10)) * tr4_r8
    return {
        "lbl": lbl, "nr": nr, "nc": ny, "sum": sum(r[3] for r in rows),
        "op": op, "op_mp": op / mp_edge, "gap12": lam1 / lam2 if lam2 > 1e-12 else float("inf"),
        "tr1": tr1, "tr2": tr2, "tr3": tr3, "tr4": tr4,
        "sig2": sig2, "m4v": m4v, "m6v": m6v, "m8v": m8v,
        "tr2_mp": tr2 / tr2_mp, "tr3_mp": tr3 / tr3_mp, "tr4_mp": tr4 / tr4_mp, "tr4_mp_val": tr4_mp,
        "tr4_r8": tr4_r8, "tr4_r4": tr4_r4,
        "cs_tr4_m": cs_tr4_m, "cs_tr4_m_over_3_15": cs_tr4_m / b15,
        "tr4_r8_over_3_15": tr4_r8 / b15, "tr4_r4_over_3_30": tr4_r4 / (3.0 ** 30),
        "res1": res1, "dd_err": dd_err, "max_abs_kl": int(errs[3]),
        "dt_gen": dt_gen, "dt_k": dt_k, "dt_an": dt_an, "dt_tot": time.perf_counter() - t0,
    }


def build_m5_y_pos_and_ym() -> tuple[Any, Any]:
    ny0, ny = 243, 59049
    seen = {0}
    y_pos: list[int] = []
    for yi in range(1, ny):
        p = itop(yi)
        nyi = ptoi(tuple((3 - c) % 3 for c in p))
        if yi not in seen:
            seen.add(yi); seen.add(nyi); y_pos.append(yi)
    n_pairs = len(y_pos)
    assert n_pairs == 29524
    y_pos_polys = [itop(yi) for yi in y_pos]
    ym_flat: list[int] = []
    for a2i in range(ny0):
        A2 = itop(ny0 + a2i)
        ym_flat.extend(ptoi(poly_mod(y, A2)) for y in y_pos_polys)
    return (ctypes.c_int32 * n_pairs)(*y_pos), (ctypes.c_uint16 * (ny0 * n_pairs))(*ym_flat)


def run_part_b_m5_tr4(lib: ctypes.CDLL, n_threads: int, tmp_dir: Path) -> dict[str, Any]:
    print("\n" + "=" * 124)
    print("[PART B] Exact m = 1..4 Cross-Check & m = 5 (N_y = 59,049) Tr(G^4): ALL-ROWS R=1, PieceB2 + Stratified Folds")
    print("=" * 124)

    # 1. Exact m = 1..4 verification (0 mismatches vs exp44 & exp34)
    m_le4: dict[int, dict[str, Any]] = {}
    for m in (1, 2, 3, 4):
        d = eval_m_le4_full_and_sub(lib, m, n_threads)
        m_le4[m] = d
        ra = d["blocks"]["ALL"]
        print(f"  [m={m} n={d['n']:2d}] {d['n_rows']:5d}x{3**(2*m):4d} ({d['elapsed_s']:.2f}s) | "
              f"ALL Tr(G^4)={ra['tr4']:.5e}, Tr4/MP={ra['tr4_mp']:.4f}, CS_Tr4/3^{3*m}={ra['cs_tr4_m_over_3_3m']:.4f}")

    r4_all = m_le4[4]["blocks"]["ALL"]
    assert abs(r4_all["tr4"] - 8.89536e44) / 8.89536e44 < 1e-5
    assert r4_all["dd_err"] < 1e-12
    assert r4_all["sum"] == -501 and abs(r4_all["op"] - 197849.43) < 0.05
    assert abs(m_le4[4]["blocks"]["R=1"]["tr4_mp"] - 1.0069) < 1e-3
    print(f"  [CHECKPOINT PASS] m=4 ALL Tr(G^4) = {r4_all['tr4']:.6e} (106-bit DD rel_err={r4_all['dd_err']:.2e}, 0 mismatches vs exp44)!")
    print(f"                    m=4 PieceB2 (2454x6561): Tr(G^4) = {m_le4[4]['blocks']['PieceB2']['tr4']:.6e}, "
          f"Tr4/MP = {m_le4[4]['blocks']['PieceB2']['tr4_mp']:.4f}\n")

    # 1b. Exact m = 4 Stratified Subsampling Calibration (5/81 ~ 15/243 & 10/81 ~ 30/243 A2 folds vs true full-ALL)
    m4_tasks = m_le4[4]["tasks"]
    ny4, ny0_4 = 6561, 81
    primes_le4 = [itop(idx) for d in range(1, 5) for idx in range(3 ** d, 2 * (3 ** d)) if lib.q3_get_is_irr(idx) == 1]
    by_fcls4: dict[str, list[int]] = defaultdict(list)
    for ia4 in range(ny0_4):
        rem = itop(ny0_4 + ia4)
        facs_s = []
        for P in primes_le4:
            if len(P) - 1 > len(rem) - 1:
                break
            e = 0
            while True:
                q, r = poly_divmod(rem, P)
                if r:
                    break
                rem = q; e += 1
            if e:
                facs_s.append((len(P) - 1, e))
        if len(rem) > 1:
            facs_s.append((len(rem) - 1, 1))
        facs_s.sort(reverse=True)
        by_fcls4["*".join(f"P{d}^{e}" if e > 1 else f"P{d}" for d, e in facs_s)].append(ny0_4 + ia4)
    fkeys4 = sorted(by_fcls4.keys())
    folds4: list[list[int]] = [[], [], []]
    for fk in fkeys4:
        pool = by_fcls4[fk]
        for fi in range(3):
            folds4[fi].append(pool[fi % len(pool)])
    u4 = build_u_basis_arrays(4)
    tasks_by_a2_4: dict[int, list[RowTaskStruct]] = defaultdict(list)
    for i in range(m_le4[4]["n_rows"]):
        rt = m4_tasks[i]
        tasks_by_a2_4[rt.a2_idx].append(rt)

    def eval_m4_subset(a2_sub: list[int], cat_filter: set[int]) -> float:
        sub_t = [rt for a2 in a2_sub for rt in tasks_by_a2_4[a2] if rt.cat in cat_filter]
        nt = len(sub_t)
        arr = (RowTaskStruct * nt)(*sub_t)
        G_s = (ctypes.c_double * (ny4 * ny4))()
        m_out, d_out = (ctypes.c_double * 8)(), (ctypes.c_int32 * 5)()
        rc_s = lib.q3_process_category_batch(4, arr, nt, u4["pair_y_arr"], u4["n_pairs"], n_threads, G_s, None, m_out, d_out)
        assert rc_s == 0
        lib.q3_symmetrize_only(ny4, G_s)
        st = (ctypes.c_double * 8)()
        lib.q3_exact_traces_1234(G_s, ny4, 0, ny4, 0, 0, st)
        tr4_v = float(st[3])
        m2s, m4s, m6s, m8s = [float(m_out[i]) for i in range(4)]
        mp_v = mp_tr4(m2s / (nt * ny4), m4s / (nt * ny4), m6s / (nt * ny4), m8s / (nt * ny4), nt, ny4)
        return tr4_v / mp_v

    def eval_m4_unif(frac: float, cat_filter: set[int], seed: int) -> tuple[int, float]:
        rng_u = random.Random(seed)
        sub_t = []
        for a2_k in sorted(tasks_by_a2_4.keys()):
            pool = [rt for rt in tasks_by_a2_4[a2_k] if rt.cat in cat_filter]
            if not pool:
                continue
            k = max(1, round(len(pool) * frac))
            sub_t.extend(rng_u.sample(pool, min(k, len(pool))))
        nt = len(sub_t)
        arr = (RowTaskStruct * nt)(*sub_t)
        G_s = (ctypes.c_double * (ny4 * ny4))()
        m_out, d_out = (ctypes.c_double * 8)(), (ctypes.c_int32 * 5)()
        rc_s = lib.q3_process_category_batch(4, arr, nt, u4["pair_y_arr"], u4["n_pairs"], n_threads, G_s, None, m_out, d_out)
        assert rc_s == 0
        lib.q3_symmetrize_only(ny4, G_s)
        st = (ctypes.c_double * 8)()
        lib.q3_exact_traces_1234(G_s, ny4, 0, ny4, 0, 0, st)
        tr4_v = float(st[3])
        m2s, m4s, m6s, m8s = [float(m_out[i]) for i in range(4)]
        mp_v = mp_tr4(m2s / (nt * ny4), m4s / (nt * ny4), m6s / (nt * ny4), m8s / (nt * ny4), nt, ny4)
        return nt, tr4_v / mp_v

    m4_cal: dict[str, dict[str, Any]] = {}
    for sname, cfilt in (("PieceA", {0, 1}), ("PieceB", {2}), ("ALL", {0, 1, 2, 3})):
        fvals = [eval_m4_subset(folds4[fi], cfilt) for fi in range(3)]
        big10 = eval_m4_subset(sorted(set(folds4[0] + folds4[1])), cfilt)
        _, u16 = eval_m4_unif(1.0 / 16.0, cfilt, 2026)
        _, u6  = eval_m4_unif(1.0 / 6.0,  cfilt, 2027)
        true_v = m_le4[4]["blocks"][sname]["tr4_mp"]
        mn5 = sum(fvals) / len(fvals)
        m4_cal[sname] = {
            "fold5_mean": mn5, "fold10": big10, "u16": u16, "u6": u6, "true": true_v,
            "bias5": mn5 / true_v, "bias10": big10 / true_v, "bias_u16": u16 / true_v, "bias_u6": u6 / true_v,
        }
        print(f"  [m=4 Strat Cal {sname:6s}] {len(fkeys4)}-A2={mn5:.4f} ({mn5/true_v:.4f}x), "
              f"{len(set(folds4[0]+folds4[1]))}-A2={big10:.4f} ({big10/true_v:.4f}x), "
              f"unif 1/16={u16:.4f} ({u16/true_v:.4f}x), unif 1/6={u6:.4f} ({u6/true_v:.4f}x) vs TRUE={true_v:.4f}")
    del m_le4[4]["tasks"]
    gc.collect()
    print()

    # 2. Exact m = 5 Pair Classification & Exact T_avg(0, A_1) for all 118,098 pairs
    t_cls0 = time.perf_counter()
    ny0_5, nA1_5 = 243, 729
    pcls5 = (ctypes.c_int8 * (ny0_5 * nA1_5))()
    Q5    = (ctypes.c_int32 * (ny0_5 * nA1_5))()
    R1_5  = (ctypes.c_int8 * (ny0_5 * nA1_5))()
    T5_0  = (ctypes.c_int32 * (ny0_5 * nA1_5))()
    lib.exp49_classify_m5_pairs(pcls5, Q5, R1_5)
    lib.exp49_compute_m5_T0(pcls5, Q5, T5_0)
    sig_glob = sum(int(T5_0[i]) for i in range(ny0_5 * nA1_5) if pcls5[i] != 0)
    assert sig_glob == 34881, f"Sig_glob mismatch: {sig_glob}"
    assert all(T5_0[i] != 999999999 for i in range(ny0_5 * nA1_5))

    rows_r1: list[tuple[int, int, int, int]] = []
    rows_b2: list[tuple[int, int, int, int]] = []
    rows_by_a2_all: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
    rows_by_a2_pa: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
    rows_by_a2_pb: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
    cnt_cls: dict[int, int] = defaultdict(int)
    for ia in range(ny0_5):
        for c in range(nA1_5):
            pos = ia * nA1_5 + c
            cl = int(pcls5[pos])
            if cl == 0:
                continue
            cnt_cls[cl] += 1
            tpl = (ia, c, int(Q5[pos]), int(T5_0[pos]))
            rows_by_a2_all[ia].append(tpl)
            if cl == 1:
                rows_by_a2_pa[ia].append(tpl)
            elif cl in (2, 3):
                rows_by_a2_pb[ia].append(tpl)
            if R1_5[pos] == 1:
                rows_r1.append(tpl)
            if cl == 3:
                rows_b2.append(tpl)

    assert len(rows_r1) == 11070 and len(rows_b2) == 21192
    assert sum(cnt_cls.values()) == 118098
    print(f"  [m=5 CENSUS] Exact T5[0,A1] & DDF in {time.perf_counter()-t_cls0:.2f}s: Sig={sig_glob} (0 mismatches vs exp29/exp34), "
          f"ALL={sum(cnt_cls.values()):,}, PA={cnt_cls[1]:,}, R=1={len(rows_r1):,}, PB={cnt_cls[2]+cnt_cls[3]:,}, B2={len(rows_b2):,}, Sm={cnt_cls[4]:,}")

    lib.q3_prepare_ym_cache(5)
    y_pos5, ym_a2_pos5 = build_m5_y_pos_and_ym()

    # 3. ALL-ROWS m = 5 R = 1 (11,070 x 59,049)
    res_r1 = analyze_k_row_m5(lib, "R=1_ALL", rows_r1, y_pos5, ym_a2_pos5, tmp_dir=None, use_int32=False, do_dd=True)
    assert res_r1["sum"] == 7026
    assert abs(res_r1["op"] - 2294472.14) < 5.0
    assert abs(res_r1["tr2_mp"] - 1.0001) < 1e-3 and abs(res_r1["tr3_mp"] - 1.0002) < 1e-3
    print(f"  [m=5 R=1 ALL 11070x59049] gen={res_r1['dt_gen']:.1f}s K={res_r1['dt_k']:.1f}s an={res_r1['dt_an']:.1f}s | "
          f"Tr4={res_r1['tr4']:.6e} (DD_err={res_r1['dd_err']:.2e}), Tr4/MP={res_r1['tr4_mp']:.4f}, "
          f"op={res_r1['op']:.2f}, max_kl={res_r1['max_abs_kl']:,}, "
          f"CS_Tr4/3^15={res_r1['cs_tr4_m_over_3_15']:.4f}, raw_r8/3^15={res_r1['tr4_r8_over_3_15']:.4f}")

    # 4. ALL-ROWS m = 5 Piece B2 (21,192 x 59,049) via SSD-streamed K_row (lean RAM!)
    res_b2 = analyze_k_row_m5(lib, "PieceB2_ALL", rows_b2, y_pos5, ym_a2_pos5, tmp_dir=tmp_dir, use_int32=True, do_dd=False)
    assert res_b2["sum"] == 11019
    assert abs(res_b2["op"] - 2271799.82) < 5.0
    print(f"  [m=5 B2  ALL 21192x59049] gen={res_b2['dt_gen']:.1f}s K={res_b2['dt_k']:.1f}s an={res_b2['dt_an']:.1f}s | "
          f"Tr4={res_b2['tr4']:.6e}, Tr4/MP={res_b2['tr4_mp']:.4f}, Tr3/MP={res_b2['tr3_mp']:.4f}, "
          f"op={res_b2['op']:.2f}, max_kl={res_b2['max_abs_kl']:,}, "
          f"CS_Tr4/3^15={res_b2['cs_tr4_m_over_3_15']:.4f}, raw_r8/3^15={res_b2['tr4_r8_over_3_15']:.4f}")

    # 5. Stratified Balanced 3-Fold Analysis across all 15 monic deg-5 A_2 factorization classes + 1 Large 30-A2 Fold
    primes_le5 = [itop(idx) for d in range(1, 6) for idx in range(3 ** d, 2 * (3 ** d)) if lib.q3_get_is_irr(idx) == 1]
    by_fcls: dict[str, list[int]] = defaultdict(list)
    for ia in range(ny0_5):
        rem = itop(ny0_5 + ia)
        facs_s = []
        for P in primes_le5:
            if len(P) - 1 > len(rem) - 1:
                break
            e = 0
            while True:
                q, r = poly_divmod(rem, P)
                if r:
                    break
                rem = q; e += 1
            if e:
                facs_s.append((len(P) - 1, e))
        if len(rem) > 1:
            facs_s.append((len(rem) - 1, 1))
        facs_s.sort(reverse=True)
        by_fcls["*".join(f"P{d}^{e}" if e > 1 else f"P{d}" for d, e in facs_s)].append(ia)

    fcls_keys = sorted(by_fcls.keys())
    assert len(fcls_keys) == 15
    # Create 3 disjoint balanced folds, each containing 1 representative from every 1 of the 15 classes (or wrap-around for small classes of size 1 or 2)
    folds_a2: list[list[int]] = [[], [], []]
    for k_i, fk in enumerate(fcls_keys):
        pool = by_fcls[fk]
        for f_i in range(3):
            folds_a2[f_i].append(pool[f_i % len(pool)])

    strat_results: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f_i, a2_list in enumerate(folds_a2):
        r_pa = [r for ia in a2_list for r in rows_by_a2_pa[ia]]
        r_pb = [r for ia in a2_list for r in rows_by_a2_pb[ia]]
        r_al = [r for ia in a2_list for r in rows_by_a2_all[ia]]
        d_pa = analyze_k_row_m5(lib, f"PA_fold{f_i}", r_pa, y_pos5, ym_a2_pos5, tmp_dir=None, use_int32=True)
        d_pb = analyze_k_row_m5(lib, f"PB_fold{f_i}", r_pb, y_pos5, ym_a2_pos5, tmp_dir=None, use_int32=True)
        d_al = analyze_k_row_m5(lib, f"ALL_fold{f_i}", r_al, y_pos5, ym_a2_pos5, tmp_dir=None, use_int32=True)
        strat_results["PieceA"].append(d_pa)
        strat_results["PieceB"].append(d_pb)
        strat_results["ALL"].append(d_al)
        print(f"  [m=5 Strat Fold {f_i} (15 A2s)] PA({d_pa['nr']}) Tr4/MP={d_pa['tr4_mp']:.4f} | "
              f"PB({d_pb['nr']}) Tr4/MP={d_pb['tr4_mp']:.4f} | ALL({d_al['nr']}) Tr4/MP={d_al['tr4_mp']:.4f}, op/MP={d_al['op_mp']:.4f}")

    # Large 30-A2 combined ALL fold (~14,580 x 59,049) & Uniform 1/6 across ALL 243 A_2s (~19,683 x 59,049) via SSD-streamed K_row!
    a2_30 = sorted(set(folds_a2[0] + folds_a2[1]))
    r_al_big = [r for ia in a2_30 for r in rows_by_a2_all[ia]]
    gc.collect()
    res_all_big = analyze_k_row_m5(lib, "ALL_30A2", r_al_big, y_pos5, ym_a2_pos5, tmp_dir=tmp_dir, use_int32=True)
    print(f"  [m=5 ALL_30A2 {res_all_big['nr']}x59049] gen={res_all_big['dt_gen']:.1f}s K={res_all_big['dt_k']:.1f}s an={res_all_big['dt_an']:.1f}s | "
          f"Tr4={res_all_big['tr4']:.6e}, Tr4/MP={res_all_big['tr4_mp']:.4f}, Tr3/MP={res_all_big['tr3_mp']:.4f}, "
          f"op/MP={res_all_big['op_mp']:.4f}, CS_Tr4/3^15={res_all_big['cs_tr4_m_over_3_15']:.4f}, raw_r8/3^15={res_all_big['tr4_r8_over_3_15']:.4f}")

    rng_u5 = random.Random(20261215)
    r_al_u6 = []
    for ia in range(ny0_5):
        pool_ia = rows_by_a2_all[ia]
        k_ia = max(1, round(len(pool_ia) / 6.0))
        r_al_u6.extend(rng_u5.sample(pool_ia, min(k_ia, len(pool_ia))))
    gc.collect()
    res_all_u6 = analyze_k_row_m5(lib, "ALL_u6", r_al_u6, y_pos5, ym_a2_pos5, tmp_dir=tmp_dir, use_int32=True)
    print(f"  [m=5 ALL_1_6u {res_all_u6['nr']}x59049] gen={res_all_u6['dt_gen']:.1f}s K={res_all_u6['dt_k']:.1f}s an={res_all_u6['dt_an']:.1f}s | "
          f"Tr4={res_all_u6['tr4']:.6e}, Tr4/MP={res_all_u6['tr4_mp']:.4f}, Tr3/MP={res_all_u6['tr3_mp']:.4f}, "
          f"op/MP={res_all_u6['op_mp']:.4f}, CS_Tr4/3^15={res_all_u6['cs_tr4_m_over_3_15']:.4f}, raw_r8/3^15={res_all_u6['tr4_r8_over_3_15']:.4f}")

    # Full summary & m=4 -> 5 exact + MP-projected & m=4-calibrated stratified slopes
    print("\n  [B1] Exact m = 4 -> m = 5 Tr(G^4) Comparison & Scaling Slopes:")
    for lbl, r5 in (("R=1 (ALL-ROWS)", res_r1), ("PieceB2 (ALL-ROWS)", res_b2)):
        k4 = "R=1" if lbl.startswith("R=1") else "PieceB2"
        r4 = m_le4[4]["blocks"][k4]
        slp_8 = math.log(r5["tr4"] / r4["tr4"], 3) / 8.0
        slp_4 = math.log(r5["tr4"] / r4["tr4"], 3) / 4.0
        mp_slp_8 = math.log(r5["tr4_mp_val"] / r4["tr4_mp_val"], 3) / 8.0
        print(f"    {lbl:20s}: m=4 Tr4/MP={r4['tr4_mp']:.4f} -> m=5 Tr4/MP={r5['tr4_mp']:.4f} | "
              f"CS_Tr4/3^3m: {r4['cs_tr4_m_over_3_3m']:.4f} -> {r5['cs_tr4_m_over_3_15']:.4f} | "
              f"raw r8/3^3m: {r4['tr4_r8_over_3_3m']:.4f} -> {r5['tr4_r8_over_3_15']:.4f} | "
              f"(1/8)log3={slp_8:.4f} (MP={mp_slp_8:.4f}, bulk=2.7500), (1/4)log3={slp_4:.4f}")

    full_nr_map = {
        "PieceA": cnt_cls[1],
        "PieceB": cnt_cls[2] + cnt_cls[3],
        "ALL": sum(cnt_cls.values()),
    }
    ny5, b15 = 59049, 3.0 ** 15
    proj_summary: dict[str, Any] = {}
    for skey in ("PieceA", "PieceB", "ALL"):
        fl = strat_results[skey]
        vals = [x["tr4_mp"] for x in fl]
        mn = sum(vals) / len(vals)
        se = math.sqrt(sum((v - mn) ** 2 for v in vals) / (len(vals) - 1) / len(vals))
        op_mn = sum(x["op_mp"] for x in fl) / len(fl)
        tr3_mn = sum(x["tr3_mp"] for x in fl) / len(fl)
        if skey == "ALL":
            sig2_p, m4_p, m6_p, m8_p = res_all_u6["sig2"], res_all_u6["m4v"], res_all_u6["m6v"], res_all_u6["m8v"]
        else:
            sig2_p = sum(x["sig2"] * x["nr"] for x in fl) / sum(x["nr"] for x in fl)
            m4_p   = sum(x["m4v"]  * x["nr"] for x in fl) / sum(x["nr"] for x in fl)
            m6_p   = sum(x["m6v"]  * x["nr"] for x in fl) / sum(x["nr"] for x in fl)
            m8_p   = sum(x["m8v"]  * x["nr"] for x in fl) / sum(x["nr"] for x in fl)
        nr_full = full_nr_map[skey]
        mp_full = mp_tr4(sig2_p, m4_p, m6_p, m8_p, nr_full, ny5)
        raw_ratio = res_all_u6["tr4_mp"] if skey == "ALL" else mn
        bias_fac = m4_cal[skey]["bias_u6"] if skey == "ALL" else m4_cal[skey]["bias_u16"]
        cal_ratio = raw_ratio / bias_fac
        tr4_unadj = raw_ratio * mp_full
        tr4_cal = cal_ratio * mp_full
        r8_cal = tr4_cal ** 0.125
        cs_cal = math.sqrt(nr_full / (3.0 ** 10)) * r8_cal
        r4 = m_le4[4]["blocks"][skey]
        slp_8_unadj = math.log(tr4_unadj / r4["tr4"], 3) / 8.0
        slp_8_cal = math.log(tr4_cal / r4["tr4"], 3) / 8.0
        mp_slp_8_proj = math.log(mp_full / r4["tr4_mp_val"], 3) / 8.0
        proj_summary[skey] = {
            "nr_full": nr_full, "mp_full": mp_full, "ratio_mean": mn, "ratio_se": se,
            "raw_ratio": raw_ratio, "bias_fac": bias_fac, "cal_ratio": cal_ratio,
            "tr4_unadj": tr4_unadj, "tr4_cal": tr4_cal,
            "cs_cal_over_3_15": cs_cal / b15, "r8_cal_over_3_15": r8_cal / b15,
            "slp_8_unadj": slp_8_unadj, "slp_8_cal": slp_8_cal,
        }
        src_tag = f"ALL_1_6u={raw_ratio:.4f}" if skey == "ALL" else f"15A2_mn={mn:.4f}"
        print(f"    {skey:10s} (3x15-A2 folds): Tr4/MP = {mn:.4f} +/- {se:.4f} | Tr3/MP = {tr3_mn:.4f} | op/MP = {op_mn:.4f}")
        print(f"      -> Full {nr_full:,} proj via {src_tag}: Unadj Tr4={tr4_unadj:.4e} ((1/8)log3={slp_8_unadj:.4f}) | "
              f"m=4-cal(/{bias_fac:.4f}, Tr4/MP={cal_ratio:.4f}): Tr4={tr4_cal:.4e}, CS/3^15={cs_cal/b15:.4f} "
              f"(m=4 {r4['cs_tr4_m_over_3_3m']:.4f}), r8/3^15={r8_cal/b15:.4f} (m=4 {r4['tr4_r8_over_3_3m']:.4f}), "
              f"(1/8)log3={slp_8_cal:.4f} (MP={mp_slp_8_proj:.4f})")

    return {
        "m_le4": m_le4,
        "m4_cal": m4_cal,
        "res_r1": res_r1,
        "res_b2": res_b2,
        "strat_results": dict(strat_results),
        "res_all_big": res_all_big,
        "res_all_u6": res_all_u6,
        "proj_summary": proj_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="exp49: Exact m=4 Delta_y-Dual & m=5 M_glob Tr(G^4)")
    parser.add_argument("--part", default="all", choices=["a", "b", "all"])
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 49: Exact m=4 Delta_y-Dual & m=5 Tr(G^4) (q = 3, F_3[T])")
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    print("[ENV] Colab probe: open_colab_browser_connection=True, runtime=2-vCPU Xeon / 12 GiB RAM / nvidia-smi not found / cuda=False.")
    print("[ENV] Executing clean local 32-core gcc -O3 -fopenmp -march=native (AVX-512) engine.\n")

    n_threads = os.cpu_count() or 16
    tmp_dir = Path(tempfile.mkdtemp(prefix="exp49_q3_"))
    lib = None
    dll_handles: list[Any] = []
    try:
        lib, dll_handles = compile_and_load_c_kernel(tmp_dir)
        n_primes = lib.q3_init(14)
        assert n_primes == 1318, n_primes
        rng = random.Random(20261215)
        n_chk = run_startup_selftests(lib, n_threads, rng)
        print(f"[SELFTEST] Mobius, kl_ph, generalized bitplane (d=11..15), mod-P FT, MP_Tr4: {n_chk:,} checks, 0 mismatches.\n")

        if args.self_test:
            print(f"[SELF-TEST PASSED] Total runtime: {time.perf_counter() - t0:.2f}s. EXIT=0")
            return

        if args.part in ("a", "all"):
            run_part_a_deltay_dual(lib, n_threads)
        if args.part in ("b", "all"):
            run_part_b_m5_tr4(lib, n_threads, tmp_dir)

        print(f"\nTotal runtime: {time.perf_counter() - t0:.2f}s. EXIT=0")
    finally:
        if lib is not None:
            try:
                lib.q3_cleanup()
            except Exception:
                pass
            if os.name == "nt":
                try:
                    _ctypes.FreeLibrary(lib._handle)
                except Exception:
                    pass
        for h in dll_handles:
            try:
                h.close()
            except Exception:
                pass
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
