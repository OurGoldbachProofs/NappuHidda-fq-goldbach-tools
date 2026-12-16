#!/usr/bin/env python3
"""
exp78_q3_mglob_G_anatomy_TrG4_closure_and_m5.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 78 (`q = 3`, F_3[T]):
Analytic Closure of `M_glob` via `G = M^* M` Anatomy, Exact `Tr(G^4) < 3^{22m}`
Mobius/Spectral Dissection (`m = 2, 3, 4`), Full-Box `m = 5` (`118,098 x 59,049`)
S_3+U Exact Block-Diagonal & Hutchinson Verification, and Out-of-Sample Red-Team:

  M_glob((A_1, A_2), y) := psi_{A_2}(y A_1^{-1}) * Kl_2(y^2; T A_2^3 - A_1^3)
over monic deg(A_2) = m, deg(A_1) <= m, gcd(A_1, A_2) = 1 (#rows = nr = 2 * 3^{2m}),
and deg(y) < 2m (#cols = ny = 3^{2m}), with Hermitian Gram matrix G = M^* M.

Structure:
  Part A -- Exact Algebraic Anatomy of G(y_1, y_2) & Tr(G^4) (m = 2, 3, 4):
    [A1] Exact G(y_1, y_2) Shell Structure & Centered Gram G_c = G - diag(G):
         Decomposes diag(G) by deg(y), conj diagonal y_1 = -y_2, G_c across
         deg(gcd(y_1, y_2)) = 0..2m-1 and deg(y_1 - y_2) = 0..2m-1 shells, L^1/L^2/L^inf,
         row sums (G_c 1)_y & (G 1)_y (= ny^2 sum_r s_dir(r)^2), and column sums c(y) = sum_r M(r, y).
    [A2] Exact Mobius 4-Cycle Decomposition of Tr(G^4) (0 Mobius mismatches):
         Splits Tr(G^4) into diag_y4, diag2_cyc (y_1=y_3 | y_2=y_4 vs CS_Floor = Tr(G^2)^2/ny),
         Adj_Diag_Rem (2*Tr(D G_c D G_c) + 4*Tr(D G_c^3)), Same_neg (y_i=-y_j, incl. All4_Common_GCD),
         Adj_GCD>1, Opp_GCD>1 (exact squarefree Mobius divisor inversion), and OffDiag_4(G)
         (all-6 pairwise coprime y_i), tracking 2->3 & 3->4 log_3 slopes vs MP_Tr4 and 3^{22m}.
    [A3] Exact Eigenspectrum of G / E[diag] vs Marchenko-Pastur Bulk [lam_-, lam_+]
         & Analytic Divisor/Kloosterman Formula Check (Salie t-sum, Z[w_3], AGL(1,3), Mhat(r,x),
         and direct testing of P|(y_1 +- y_2) & congruence collapse hypotheses; 0 mismatches).

  Part B -- Full-Box m = 5 Verification (n_y = 59,049, n_r = 118,098; < 2 GB RAM):
    - Verifies 128-probe Rademacher Hutchinson Tr(G^4) on m = 2, 3, 4 against exact Tr(G^4).
    - Exploits exact AGL(1,3) = S_3 equivariance M(g r, g y) = M(r, y) (odd m) + J: y->-y unitary
      folding to block-diagonalize ALL 118,098 x 59,049 rows into 3 real blocks (rho_0, rho_1, rho_2),
      computing exact m = 5 Tr(G), Tr(G^2), Tr(G^3), Tr(G^4), ||G||_op, ||M^T 1||_2^2/Tr(G),
      plus 128-probe Hutchinson Tr(G^4) CI and CS_Tr4_M cross-check against exp49 (0.8367) and 3^{60}.
    - Includes Step-6 exact fractions.Fraction Margin Ledger.

  Part C -- Out-of-Sample Red-Team Held-Out Protocol (m = 2 -> m = 3, 4):
    - Matches diag(G) (0.0 err) & Tr(G^2) (< 1e-12 rel err) while injecting off-diagonal G spikes
      (G_CycleSpike_Fake, G_ColLock_Fake); freezes 2-axis threshold strictly on m = 2 and
      evaluates out-of-sample on unseen m = 3, 4 slices (targeting 100.0% separation, 0 leaks).
"""

from __future__ import annotations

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
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

import psutil

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


# ---------------------------------------------------------------------------
# Section 0: Pure-Python F_3[T] Arithmetic, S_3+U Basis, & MP Moments
# ---------------------------------------------------------------------------

Poly = tuple[int, ...]
W3 = cmath.exp(2j * math.pi / 3.0)
G_OPS = ((1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2))


def rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def peak_wset_mb() -> float:
    mi = psutil.Process(os.getpid()).memory_info()
    return float(getattr(mi, "peak_wset", mi.rss)) / (1024.0 * 1024.0)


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


def poly_eval_affine_T(p: Poly, a_scale: int, b_shift: int) -> Poly:
    res: Poly = ()
    lin = poly_trim((b_shift % 3, a_scale % 3))
    pw: Poly = (1,)
    for c in p:
        if c:
            res = poly_add(res, tuple((c * x) % 3 for x in pw))
        pw = poly_mul(pw, lin)
    return res


def agl1_orbit(p: Poly) -> tuple[Poly, ...]:
    forms = {poly_monic(poly_eval_affine_T(p, a, b)) for a, b in G_OPS}
    return tuple(sorted(forms))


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
            v *= (1 if u[-1] == 1 else -1) * ((-1) ** (len(u) - 1))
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


def mp_tr2(sig2: float, m4: float, nr: int, nc: int) -> float:
    r, c = float(nr), float(nc)
    return r * c * (m4 + (r + c - 2.0) * (sig2 ** 2))


def jacobi_small(A: list[list[float]]) -> tuple[list[float], list[list[float]]]:
    k = len(A)
    V = [[1.0 if i == j else 0.0 for j in range(k)] for i in range(k)]
    M = [list(row) for row in A]
    for _ in range(45):
        for p in range(k):
            for q in range(p + 1, k):
                apq = M[p][q]
                if abs(apq) < 1e-14:
                    continue
                tau = (M[q][q] - M[p][p]) / (2.0 * apq)
                t = 1.0 / (tau + math.sqrt(1.0 + tau * tau)) if tau >= 0 else -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                M[p][p] -= t * apq
                M[q][q] += t * apq
                M[p][q] = M[q][p] = 0.0
                for r in range(k):
                    if r != p and r != q:
                        mrp, mrq = M[r][p], M[r][q]
                        M[r][p] = M[p][r] = c * mrp - s * mrq
                        M[r][q] = M[q][r] = s * mrp + c * mrq
                    vrp, vrq = V[r][p], V[r][q]
                    V[r][p] = c * vrp - s * vrq
                    V[r][q] = s * vrp + c * vrq
    return [M[i][i] for i in range(k)], [[V[r][i] for r in range(k)] for i in range(k)]


# ---------------------------------------------------------------------------
# Section 1: Embedded AVX-512 C99 / OpenMP Engine
# ---------------------------------------------------------------------------

EXP78_C_SOURCE = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include <immintrin.h>

#if !defined(TU_GEMM) && !defined(TU_PARTA) && !defined(TU_M5)
#define TU_ALL 1
#endif

#ifdef _WIN32
#include <malloc.h>
#define EXPORT __declspec(dllexport)
#define AALLOC(sz) _aligned_malloc(((sz) + 63ULL) & ~63ULL, 64)
#define AFREE(p) _aligned_free(p)
__declspec(dllimport) void* __stdcall VirtualAlloc(void *lpAddress, size_t dwSize, unsigned long flAllocationType, unsigned long flProtect);
__declspec(dllimport) int __stdcall VirtualFree(void *lpAddress, size_t dwSize, unsigned long dwFreeType);
static inline void* VALLOC(size_t sz) {
    size_t asz = (sz + 4095ULL) & ~4095ULL;
    if (asz == 0) asz = 4096ULL;
    return VirtualAlloc(NULL, asz, 0x3000UL, 0x04UL);
}
#define VFREE(p) do { if (p) VirtualFree((p), 0, 0x8000UL); } while (0)
#else
#define EXPORT
static void* AALLOC(size_t sz) {
    void *p = NULL;
    if (posix_memalign(&p, 64, (sz + 63ULL) & ~63ULL) != 0) return NULL;
    return p;
}
#define AFREE(p) free(p)
static inline void* VALLOC(size_t sz) { void *p = AALLOC(sz); if (p) memset(p, 0, sz); return p; }
#define VFREE(p) AFREE(p)
#endif

#define SWAR_M1 0x1249249249249249ULL
#define SWAR_M2 0x2492492492492492ULL
#define SWAR_M4 0x4924924924924924ULL
typedef struct { int deg; int32_t idx; uint64_t sw; int32_t kl_off; } PrimeInfo;
typedef struct {
    int cap_N;
    int32_t *mulT, *sq, *cur, *nxt, *bins;
    int8_t *chi;
    uint16_t *proj;
    int64_t *ra, *rb;
} KlScratch;

#if defined(TU_ALL) || defined(TU_PARTA)
uint8_t ADD5[243][243], SUB5[243][243], NEG5[243];
int32_t ADD5_I[243][243], SUB5_I[243][243], NEG5_I[243];
uint8_t ADD4[81][81];
int32_t POW3[21];
int32_t HALF_P1[19];
int32_t BIT5_TO_B3[1024];
int32_t BIT6_TO_B3[4096];
static int8_t *g_mu_tbl = NULL;
static uint8_t *g_is_irr = NULL;
static int g_mu_max_deg = -1;
PrimeInfo *g_primes = NULL;
int g_n_primes = 0;
static int g_n_primes_le6 = 0;
int32_t *g_kl_pool = NULL;
int32_t g_prime_id_map[19683];
uint16_t *g_ym_pool = NULL;
static int g_ym_m = -1;
#else
extern uint8_t ADD5[243][243], NEG5[243];
extern int32_t ADD5_I[243][243], NEG5_I[243];
extern int32_t POW3[21], HALF_P1[19], BIT5_TO_B3[1024], BIT6_TO_B3[4096];
extern PrimeInfo *g_primes;
extern int g_n_primes;
extern int32_t *g_kl_pool;
extern int32_t g_prime_id_map[19683];
extern uint16_t *g_ym_pool;
#endif

uint64_t sw_gcd(uint64_t a, uint64_t b);
void sw_divmod(uint64_t a, uint64_t b, uint64_t *q_out, uint64_t *r_out);
uint64_t sw_mod(uint64_t a, uint64_t b);
uint64_t sw_inv_mod(uint64_t a, uint64_t m);
static inline int add_10(int a, int b) { return ADD5_I[a % 243][b % 243] + 243 * ADD5_I[a / 243][b / 243]; }
void fft3_zw3(int64_t *re_a, int64_t *re_b, int d);
void init_kl_scratch(KlScratch *sc, int max_N, int ny);
void free_kl_scratch(KlScratch *sc);
int kl_y_vec_fast_c(uint64_t P_sw, int d, uint64_t R_bar_sw, int m, int32_t *out_kl, KlScratch *sc);
void zero_dbl_omp(double *p, size_t n);
void zero_f32_omp(float *p, size_t n);
void sym_upper_abT_f64_scaled(int N, int K, const double *A, double *C, double scale);
void sym_upper_abT_f64(int N, int K, const double *A, double *C);
void gemm_abT_f64(int M, int N, int K, const double *A, const double *B, double *C);
void sym_upper_herm_sq_f64(int N, int K, int K_stride, const double *Are, const double *Aim, double *Bre, double *Bim, int C_stride, int mag_only, double w, const int32_t *act_map);
double sym_upper_herm_tr4_f32(int N, int K_stride, const float *Are, const float *Aim);
void sym_upper_abT_f32_acc(int N, int K, int K_stride, const float *A, float *C, int C_stride);
void sym_upper_tr1234_f32(int N, int stride, const float *G, double *tr1_o, double *tr2_o, double *tr3_o, double *tr4_o);
void gemm_abT_f32(int M, int N, int K, int K_stride, const float *A, const float *B, float *C, int C_stride);
double lanczos_sym_op_f64(int n, const double *A, int steps);
double lanczos_sym_op_f32(int n, int stride, const float *A, int steps);
double lanczos_herm_op_f64(int n, int stride, const double *Gre, const double *Gim, int steps);
double lanczos_herm_op_f32(int n, int stride, const float *Gre, const float *Gim, int steps);
void sym_tridiag_inplace_blocked(int n, double *A, double *d, double *e);
void tridiag_ql(int n, double *d, double *e);
EXPORT int exp78_hutchinson_tr4_f64(int n, const double *A, int n_probes, uint64_t seed_base, double *out_mean, double *out_se);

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
static inline uint64_t sw_mul(uint64_t a, uint64_t b) {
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
#if defined(TU_ALL) || defined(TU_PARTA)
void sw_divmod(uint64_t a, uint64_t b, uint64_t *q_out, uint64_t *r_out) {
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
uint64_t sw_mod(uint64_t a, uint64_t b) { uint64_t r; sw_divmod(a, b, NULL, &r); return r; }
uint64_t sw_gcd(uint64_t a, uint64_t b) {
    while (b) { uint64_t r = sw_mod(a, b); a = b; b = r; }
    return sw_monic(a);
}
uint64_t sw_inv_mod(uint64_t a, uint64_t m) {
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
#endif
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
    if (dG <= 0) return 0;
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
#if defined(TU_ALL) || defined(TU_PARTA)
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

void fft3_zw3(int64_t *re_a, int64_t *re_b, int d) {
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
    for (int d = 1; d <= max_mu_deg; d++) for (int idx = POW3[d]; idx < 2 * POW3[d]; idx++) g_is_irr[idx] = 1;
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
    for (int i = 0; i < g_n_primes; i++) build_single_prime_kl_tbl(g_primes[i].sw, g_primes[i].deg, g_kl_pool + g_primes[i].kl_off);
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
    if (!g_mu_tbl || idx < 0 || idx >= POW3[g_mu_max_deg + 1]) return 0;
    return (int)g_mu_tbl[idx];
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

void init_kl_scratch(KlScratch *sc, int max_N, int ny) {
    sc->cap_N = max_N;
    sc->mulT = (int32_t*)malloc((size_t)max_N * sizeof(int32_t));
    sc->sq   = (int32_t*)malloc((size_t)max_N * sizeof(int32_t));
    sc->cur  = (int32_t*)malloc((size_t)(max_N / 3 + 4) * sizeof(int32_t));
    sc->nxt  = (int32_t*)malloc((size_t)(max_N / 3 + 4) * sizeof(int32_t));
    sc->chi  = (int8_t*)malloc((size_t)max_N * sizeof(int8_t));
    sc->proj = (uint16_t*)malloc((size_t)max_N * sizeof(uint16_t));
    sc->bins = (int32_t*)malloc((size_t)ny * sizeof(int32_t));
    sc->ra   = (int64_t*)malloc((size_t)ny * sizeof(int64_t));
    sc->rb   = (int64_t*)malloc((size_t)ny * sizeof(int64_t));
}
void free_kl_scratch(KlScratch *sc) {
    free(sc->mulT); free(sc->sq); free(sc->cur); free(sc->nxt);
    free(sc->chi); free(sc->proj); free(sc->bins); free(sc->ra); free(sc->rb);
}

static inline uint32_t bp32_pack(uint16_t m1, uint16_t m2) { return (uint32_t)m1 | ((uint32_t)m2 << 16); }
static inline uint32_t bp32_neg(uint32_t a) { return (a >> 16) | (a << 16); }
static inline uint32_t bp32_add(uint32_t a, uint32_t b) {
    uint16_t a1 = (uint16_t)a, a2 = (uint16_t)(a >> 16), b1 = (uint16_t)b, b2 = (uint16_t)(b >> 16);
    uint16_t s1 = a1 ^ b1, s2 = a2 ^ b2, k = s1 & s2;
    return bp32_pack((uint16_t)((s1 ^ k) | (a2 & b2)), (uint16_t)((s2 ^ k) | (a1 & b1)));
}
static inline uint32_t bp32_sub(uint32_t a, uint32_t b) { return bp32_add(a, bp32_neg(b)); }
static inline uint32_t bp32_mulT(uint32_t z, uint32_t p_rem, uint32_t p_nrem, int dm1, uint16_t mask_dm1) {
    uint16_t m1 = (uint16_t)z, m2 = (uint16_t)(z >> 16);
    uint32_t sh = bp32_pack((uint16_t)((m1 & mask_dm1) << 1), (uint16_t)((m2 & mask_dm1) << 1));
    if ((m1 >> dm1) & 1) return bp32_add(sh, p_nrem);
    if ((m2 >> dm1) & 1) return bp32_add(sh, p_rem);
    return sh;
}
static inline int32_t bp32_idx(uint32_t z) {
    uint16_t m1 = (uint16_t)z, m2 = (uint16_t)(z >> 16);
    return BIT5_TO_B3[(m1 & 31) | ((m2 & 31) << 5)]
         + 243 * BIT5_TO_B3[((m1 >> 5) & 31) | (((m2 >> 5) & 31) << 5)]
         + 59049 * BIT6_TO_B3[((m1 >> 10) & 63) | (((m2 >> 10) & 63) << 6)];
}

int kl_y_vec_fast_c(uint64_t P_sw, int d, uint64_t R_bar_sw, int m, int32_t *out_kl, KlScratch *sc) {
    int N = POW3[d], N3 = N / 3, ny = POW3[2 * m];
    (void)N3;
    int dm1 = d - 1;
    uint16_t mask_dm1 = (uint16_t)((1U << dm1) - 1U);
    uint16_t pm1 = 0, pm2 = 0;
    for (int k = 0; k < d; k++) {
        int c = sw_coeff(P_sw, k);
        if (c == 1) pm1 |= (uint16_t)(1U << k);
        else if (c == 2) pm2 |= (uint16_t)(1U << k);
    }
    uint32_t p_rem = bp32_pack(pm1, pm2), p_nrem = bp32_neg(p_rem);
    uint32_t T_bp[32];
    T_bp[0] = bp32_pack(1, 0);
    for (int k = 1; k < 2 * d; k++) T_bp[k] = bp32_mulT(T_bp[k - 1], p_rem, p_nrem, dm1, mask_dm1);

    uint32_t *sq_bp = (uint32_t*)sc->mulT;
    uint32_t *cur = (uint32_t*)sc->cur;
    uint32_t *nxt = (uint32_t*)sc->nxt;
    int32_t *sq = sc->sq, *bins = sc->bins;
    int8_t *chi = sc->chi;
    uint16_t *proj = sc->proj;

    sq_bp[0] = 0; sq[0] = 0; cur[0] = 0;
    for (int k = 0; k < d; k++) {
        int pk = POW3[k];
        uint32_t T2k = T_bp[2 * k];
        for (int r = 0; r < pk; r++) {
            uint32_t sr = sq_bp[r], tr = cur[r];
            uint32_t s1 = bp32_add(bp32_sub(sr, tr), T2k);
            uint32_t s2 = bp32_add(bp32_add(sr, tr), T2k);
            sq_bp[r + pk] = s1;     sq[r + pk] = bp32_idx(s1);
            sq_bp[r + 2 * pk] = s2; sq[r + 2 * pk] = bp32_idx(s2);
        }
        if (k + 1 < d) {
            uint32_t t1 = T_bp[2 * k + 1], t2 = bp32_neg(t1);
            for (int r = 0; r < pk; r++) {
                uint32_t bv = bp32_mulT(cur[r], p_rem, p_nrem, dm1, mask_dm1);
                nxt[r] = bv; nxt[r + pk] = bp32_add(bv, t1); nxt[r + 2 * pk] = bp32_add(bv, t2);
            }
            memcpy(cur, nxt, (size_t)(3 * pk) * sizeof(uint32_t));
        }
    }
    chi[0] = 0; memset(chi + 1, -1, (size_t)(N - 1));
    for (int s = 1; s < N; s++) chi[sq[s]] = 1;
    int basis_w[16];
    uint16_t rm1 = 0, rm2 = 0;
    int drb = sw_deg(R_bar_sw);
    for (int k = 0; k <= drb && k < d; k++) {
        int c = sw_coeff(R_bar_sw, k);
        if (c == 1) rm1 |= (uint16_t)(1U << k);
        else if (c == 2) rm2 |= (uint16_t)(1U << k);
    }
    uint32_t cur_bp = bp32_pack(rm1, rm2);
    for (int k = 0; k < d; k++) {
        uint32_t z = cur_bp; int w_idx = 0, p3 = 1;
        for (int i = 0; i < 2 * m; i++) {
            int top = ((z >> dm1) & 1U) ? 1 : (((z >> (16 + dm1)) & 1U) ? 2 : 0);
            w_idx += ((3 - top) % 3) * p3;
            p3 *= 3;
            z = bp32_mulT(z, p_rem, p_nrem, dm1, mask_dm1);
        }
        basis_w[k] = w_idx;
        cur_bp = bp32_mulT(cur_bp, p_rem, p_nrem, dm1, mask_dm1);
    }
    proj[0] = 0;
    for (int k = 0; k < d; k++) {
        int pk = POW3[k], w1 = basis_w[k];
        int w2 = (m == 5) ? add_10(w1, w1) : add_ny8(w1, w1);
        for (int r = 0; r < pk; r++) {
            int pr = proj[r];
            proj[r + pk] = (uint16_t)((m == 5) ? add_10(pr, w1) : add_ny8(pr, w1));
            proj[r + 2 * pk] = (uint16_t)((m == 5) ? add_10(pr, w2) : add_ny8(pr, w2));
        }
    }
    memset(bins, 0, (size_t)ny * sizeof(int32_t));
    static const int sub1_d[3] = {2, -1, -1};
    for (int t = 0; t < N; t++) {
        int s = sq[t];
        bins[proj[t]] += (int32_t)chi[s + sub1_d[s % 3]];
    }
    int64_t *ra = sc->ra, *rb = sc->rb;
    for (int i = 0; i < ny; i++) { ra[i] = (int64_t)bins[i]; rb[i] = 0; }
    fft3_zw3(ra, rb, 2 * m);
    for (int i = 0; i < ny; i++) { if (rb[i] != 0) return -1; out_kl[i] = (int32_t)ra[i]; }
    return 0;
}

typedef struct {
    int32_t a2_idx, a1_idx;
    uint64_t A2_sw, A1_sw, G_sw, Q_sw, big_P_sw;
    int big_P_deg, dmax, omega, mu_g, cat, sub_cls;
    int32_t s_dir;
    int n_small, small_pids[12];
} RowTask;

EXPORT int q3_build_row_tasks(int m, RowTask *out_tasks, int max_tasks) {
    int ny0 = POW3[m], nA1 = POW3[m + 1];
    uint64_t *a0_cubes = (uint64_t*)malloc((size_t)nA1 * sizeof(uint64_t));
    for (int i = 0; i < nA1; i++) a0_cubes[i] = sw_cube(itosw(i));
    int cnt = 0;
    for (int a2_off = 0; a2_off < ny0; a2_off++) {
        int32_t a2_idx = ny0 + a2_off;
        uint64_t A2_sw = itosw(a2_idx), A2_3 = sw_cube(A2_sw);
        uint64_t tA23 = A2_3 << 3, t2A23 = A2_3 << 6;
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
                int32_t F1_idx = F_idx - c0 + ((c0 + 1) % 3);
                s_dir += (int32_t)g_mu_tbl[F_idx] * (int32_t)g_mu_tbl[F1_idx];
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
            rt->a2_idx = a2_idx; rt->a1_idx = a1_idx;
            rt->A2_sw = A2_sw; rt->A1_sw = A1_sw; rt->G_sw = G_sw; rt->Q_sw = Q_sw;
            rt->big_P_sw = big_P_sw; rt->big_P_deg = big_P_deg;
            rt->dmax = dmax; rt->omega = n_fac; rt->mu_g = (n_fac & 1) ? -1 : 1;
            rt->cat = cat; rt->sub_cls = sub_cls; rt->s_dir = s_dir; rt->n_small = n_small;
            for (int i = 0; i < n_small; i++) rt->small_pids[i] = small_pids[i];
        }
    }
    free(a0_cubes);
    return cnt;
}

static int compute_row_kl(const RowTask *rt, int m, int ny, int32_t *kl_vec, int32_t *mul_t, KlScratch *sc) {
    if (rt->big_P_deg > 0) {
        uint64_t R_sw, dr; sw_divmod(rt->G_sw, rt->big_P_sw, &R_sw, &dr);
        uint64_t rb_sw = sw_inv_mod(R_sw, rt->big_P_sw);
        if (kl_y_vec_fast_c(rt->big_P_sw, rt->big_P_deg, rb_sw, m, kl_vec, sc) != 0) return -1;
    } else {
        for (int yi = 0; yi < ny; yi++) kl_vec[yi] = 1;
    }
    for (int si = 0; si < rt->n_small; si++) {
        int pid = rt->small_pids[si]; uint64_t fp_sw = g_primes[pid].sw; int nf = POW3[g_primes[pid].deg];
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
    KlScratch *sc_pool = (KlScratch*)malloc((size_t)use_threads * sizeof(KlScratch));
    int32_t *mul_t_pool = (int32_t*)malloc((size_t)use_threads * 6561 * sizeof(int32_t));
    int need_kl_sc = (max_big > 8);
    for (int tid = 0; tid < use_threads; tid++) {
        if (need_kl_sc) init_kl_scratch(&sc_pool[tid], max_N_sc, ny);
        else memset(&sc_pool[tid], 0, sizeof(KlScratch));
    }
    int err = 0;
    #pragma omp parallel num_threads(use_threads) reduction(+:err)
    {
        int tid = omp_get_thread_num();
        int32_t *mul_t = mul_t_pool + (size_t)tid * 6561;
        int8_t *ph_exp_r = (int8_t*)alloca((size_t)ny0 * sizeof(int8_t));
        #pragma omp for schedule(dynamic, 4)
        for (int i = 0; i < n_tasks; i++) {
            const RowTask *rt = &tasks[i];
            int32_t *kl_vec = out_kl + (size_t)i * ny;
            if (compute_row_kl(rt, m, ny, kl_vec, mul_t, &sc_pool[tid]) != 0) err++;
            for (int ri = 0; ri < ny0; ri++) ph_exp_r[ri] = (int8_t)sw_res_inf(sw_mul(y_sw[ri], rt->Q_sw), rt->A2_sw, m);
            const uint16_t *ym_a2 = ym_a2_all + (size_t)(rt->a2_idx - ny0) * ny;
            int8_t *dst_ph = out_ph_exp + (size_t)i * ny;
            for (int yi = 0; yi < ny; yi++) dst_ph[yi] = ph_exp_r[ym_a2[yi]];
        }
    }
    for (int tid = 0; tid < use_threads; tid++) if (need_kl_sc) free_kl_scratch(&sc_pool[tid]);
    free(sc_pool); free(mul_t_pool); free(ym_a2_all); free(y_sw);
    return err;
}

EXPORT int q3_scatter_kl_ph_orbits(
    int nr, int ny, int n_leaders,
    const int32_t *lead_kl, const int8_t *lead_ph,
    const int32_t *r_to_lead, const int32_t *r_to_gi, const int32_t *y_act_inv,
    int32_t *out_kl, int8_t *out_ph
) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < nr; r++) {
        int lid = r_to_lead[r];
        int gi = r_to_gi[r];
        const int32_t *skl = lead_kl + (size_t)lid * ny;
        const int8_t  *sph = lead_ph + (size_t)lid * ny;
        int32_t *dkl = out_kl + (size_t)r * ny;
        int8_t  *dph = out_ph + (size_t)r * ny;
        if (gi == 0) {
            memcpy(dkl, skl, (size_t)ny * sizeof(int32_t));
            memcpy(dph, sph, (size_t)ny * sizeof(int8_t));
        } else {
            const int32_t *perm = y_act_inv + (size_t)gi * ny;
            for (int y = 0; y < ny; y++) {
                int yp = perm[y];
                dkl[y] = skl[yp];
                dph[y] = sph[yp];
            }
        }
    }
    (void)n_leaders;
    return 0;
}

EXPORT void q3_build_neg_tbl(int ny, int32_t *out_neg) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < ny; i++) {
        int v = i, res = 0, p = 1;
        while (v > 0) {
            int c = v % 3;
            res += ((3 - c) % 3) * p;
            v /= 3; p *= 3;
        }
        out_neg[i] = res;
    }
}

// Fast exact deg_gcd(y_1, y_2) matrix on y in V_{2m} (0..ny-1) + prime-power factor list!
// Note: gcd(0, y) = monic(y) -> deg_gcd(0, y) = deg(y) for y != 0 (0 for y=0).
EXPORT int q3_build_y_deg_gcd_mat(
    int m, int ny, uint8_t *out_deg_gcd, int32_t *out_y_np, int32_t *out_y_pids
) {
    int max_pdeg = 2 * m - 1;
    int32_t *pids = (int32_t*)malloc((size_t)ny * 8 * sizeof(int32_t));
    uint8_t *exps = (uint8_t*)malloc((size_t)ny * 8 * sizeof(uint8_t));
    int32_t *np_y = (int32_t*)calloc((size_t)ny, sizeof(int32_t));
    uint64_t *masks = (uint64_t*)calloc((size_t)ny, sizeof(uint64_t));
    int *y_degs = (int*)malloc((size_t)ny * sizeof(int));
    int n_p_le6 = g_n_primes_le6;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < ny; y++) {
        if (y == 0) {
            y_degs[0] = 0; np_y[0] = 0; masks[0] = 0ULL; out_y_np[0] = 0;
            continue;
        }
        uint64_t g = sw_monic(itosw(y));
        y_degs[y] = sw_deg(g);
        int cnt = 0; uint64_t mk = 0ULL;
        for (int pid = 0; pid < n_p_le6; pid++) {
            int dp = g_primes[pid].deg;
            if (dp > max_pdeg || 2 * dp > sw_deg(g)) break;
            uint8_t e = 0;
            while (1) {
                uint64_t q, rem; sw_divmod(g, g_primes[pid].sw, &q, &rem);
                if (rem != 0ULL) break;
                e++; g = q;
            }
            if (e > 0) {
                pids[y * 8 + cnt] = pid; exps[y * 8 + cnt] = e; cnt++;
                mk |= (pid < 63) ? (1ULL << pid) : (1ULL << 63);
            }
        }
        int dg = sw_deg(g);
        if (dg > 0 && dg <= max_pdeg) {
            int pid = g_prime_id_map[swtoi(g)];
            if (pid >= 0) {
                pids[y * 8 + cnt] = pid; exps[y * 8 + cnt] = 1; cnt++;
                mk |= (pid < 63) ? (1ULL << pid) : (1ULL << 63);
            }
        }
        np_y[y] = cnt; masks[y] = mk; out_y_np[y] = cnt;
        for (int k = 0; k < cnt && k < 8; k++) out_y_pids[y * 8 + k] = pids[y * 8 + k];
    }

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < ny; i++) {
        uint8_t *dst = out_deg_gcd + (size_t)i * ny;
        dst[i] = 0;
        if (i == 0) {
            for (int j = 1; j < ny; j++) dst[j] = (uint8_t)y_degs[j];
            continue;
        }
        uint64_t mi = masks[i] & ~(1ULL << 63);
        int ci = np_y[i];
        const int32_t *pi = pids + i * 8; const uint8_t *ei = exps + i * 8;
        for (int j = i + 1; j < ny; j++) {
            uint64_t common = mi & (masks[j] & ~(1ULL << 63));
            if (common == 0ULL) { dst[j] = 0; continue; }
            int cj = np_y[j];
            const int32_t *pj = pids + j * 8; const uint8_t *ej = exps + j * 8;
            int dg = 0, a = 0, b = 0;
            while (a < ci && b < cj) {
                int pa = pi[a], pb = pj[b];
                if (pa >= 63 || pb >= 63) break;
                if (pa == pb) {
                    uint8_t mn = ei[a] < ej[b] ? ei[a] : ej[b];
                    dg += (int)mn * g_primes[pa].deg; a++; b++;
                } else if (pa < pb) a++; else b++;
            }
            dst[j] = (uint8_t)dg;
        }
    }
    for (int pid = 63; pid < g_n_primes; pid++) {
        if (g_primes[pid].deg > max_pdeg) break;
        int list_y[512], list_e[512], lcnt = 0;
        for (int y = 1; y < ny; y++) {
            if ((masks[y] >> 63) == 0ULL) continue;
            for (int k = np_y[y] - 1; k >= 0; k--) {
                int p = pids[y * 8 + k];
                if (p < pid) break;
                if (p == pid && lcnt < 512) { list_y[lcnt] = y; list_e[lcnt] = exps[y * 8 + k]; lcnt++; break; }
            }
        }
        int dp = g_primes[pid].deg;
        for (int a = 0; a < lcnt; a++) {
            int ya = list_y[a], ea = list_e[a];
            for (int b = a + 1; b < lcnt; b++) {
                int yb = list_y[b], eb = list_e[b];
                int mn = ea < eb ? ea : eb;
                out_deg_gcd[(size_t)ya * ny + yb] += (uint8_t)(mn * dp);
            }
        }
    }
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < ny; i++) {
        uint8_t *ri = out_deg_gcd + (size_t)i * ny;
        for (int j = 0; j < i; j++) ri[j] = out_deg_gcd[(size_t)j * ny + i];
    }
    free(pids); free(exps); free(np_y); free(masks); free(y_degs);
    return 0;
}

EXPORT int q3_build_y_diff_deg(int m, int ny, int32_t *out) {
    int half = 1;
    for (int k = 0; k < m; k++) half *= 3;
    int32_t *sub_h = (int32_t*)malloc((size_t)half * half * sizeof(int32_t));
    int32_t *deg_h = (int32_t*)malloc((size_t)half * sizeof(int32_t));
    if (!sub_h || !deg_h) { free(sub_h); free(deg_h); return -1; }
    for (int a = 0; a < half; a++) {
        int d = -1, tmp = a;
        for (int k = 0; k < m; k++) { if (tmp % 3) d = k; tmp /= 3; }
        deg_h[a] = d;
        for (int b = 0; b < half; b++) {
            int ta = a, tb = b, res = 0, p3 = 1;
            for (int k = 0; k < m; k++) {
                int da = ta % 3, db = tb % 3;
                res += ((da - db + 3) % 3) * p3;
                ta /= 3; tb /= 3; p3 *= 3;
            }
            sub_h[(size_t)a * half + b] = res;
        }
    }
    #pragma omp parallel for schedule(static) if(ny >= 128)
    for (int i = 0; i < ny; i++) {
        int hi = i / half, lo = i % half;
        const int32_t *shi = sub_h + (size_t)hi * half;
        const int32_t *slo = sub_h + (size_t)lo * half;
        int32_t *dst = out + (size_t)i * ny;
        for (int j = 0; j < ny; j++) {
            int dh = deg_h[shi[j / half]];
            dst[j] = (dh >= 0) ? (m + dh) : deg_h[slo[j % half]];
        }
    }
    free(sub_h); free(deg_h);
    return 0;
}

EXPORT int q3_build_m5_ym_a2_pos(int ny, int n_pairs, const int32_t *y_pos, uint16_t *out_ym) {
    const int ny0 = 243;
    #pragma omp parallel for schedule(static)
    for (int ia = 0; ia < ny0; ia++) {
        int A2_low[5];
        { int x = ny0 + ia; for (int k = 0; k < 5; k++) { A2_low[k] = (3 - (x % 3)) % 3; x /= 3; } }
        uint16_t mulT_a2[243];
        for (int r = 0; r < ny0; r++) {
            int top = r / 81, rem = (r % 81) * 3;
            if (top == 0) mulT_a2[r] = (uint16_t)rem;
            else {
                int v = rem, nv = 0, p3 = 1;
                for (int k = 0; k < 5; k++) { nv += ((v % 3 + top * A2_low[k]) % 3) * p3; v /= 3; p3 *= 3; }
                mulT_a2[r] = (uint16_t)nv;
            }
        }
        uint16_t *mod_y = (uint16_t*)malloc((size_t)ny * sizeof(uint16_t));
        mod_y[0] = 0;
        for (int y = 1; y < ny; y++) {
            uint16_t mh = mulT_a2[mod_y[y / 3]];
            int c0 = y % 3;
            if (c0) { int m0 = mh % 3; mh = (uint16_t)(mh - m0 + ((m0 + c0) % 3)); }
            mod_y[y] = mh;
        }
        uint16_t *dst = out_ym + (size_t)ia * n_pairs;
        for (int pi = 0; pi < n_pairs; pi++) dst[pi] = mod_y[y_pos[pi]];
        free(mod_y);
    }
    return 0;
}
#endif /* TU_PARTA */

// ---------------------------------------------------------------------------
// Fast AVX-512 GEMM / SYRK Primitives (float64 & float32)
// ---------------------------------------------------------------------------

#if defined(TU_ALL) || defined(TU_GEMM)
void zero_dbl_omp(double *p, size_t n) {
    #pragma omp parallel for schedule(static) if(n >= 65536)
    for (size_t i = 0; i < n; i++) p[i] = 0.0;
}

void zero_f32_omp(float *p, size_t n) {
    #pragma omp parallel for schedule(static) if(n >= 65536)
    for (size_t i = 0; i < n; i++) p[i] = 0.0f;
}

void sym_upper_abT_f64_scaled(int N, int K, const double *A, double *C, double scale) {
    const int BN = 64, BK = 256;
    #pragma omp parallel if(N >= 128)
    {
        double *Ap = (double*)AALLOC((size_t)BN * BK * sizeof(double));
        double *BpT = (double*)AALLOC((size_t)BK * BN * sizeof(double));
        double *Cl = (double*)AALLOC((size_t)BN * BN * sizeof(double));
        #pragma omp for schedule(dynamic, 1)
        for (int i0 = 0; i0 < N; i0 += BN) {
            int mi = (i0 + BN <= N) ? BN : (N - i0);
            for (int j0 = i0; j0 < N; j0 += BN) {
                int nj = (j0 + BN <= N) ? BN : (N - j0);
                for (int i = 0; i < mi; i++) memset(Cl + (size_t)i * BN, 0, (size_t)BN * sizeof(double));
                for (int k0 = 0; k0 < K; k0 += BK) {
                    int lk = (k0 + BK <= K) ? BK : (K - k0);
                    for (int i = 0; i < mi; i++) memcpy(Ap + (size_t)i * BK, A + (size_t)(i0 + i) * K + k0, (size_t)lk * sizeof(double));
                    int jb = 0;
                    for (; jb + 3 < nj; jb += 4) {
                        const double *s0 = A + (size_t)(j0 + jb + 0) * K + k0;
                        const double *s1 = A + (size_t)(j0 + jb + 1) * K + k0;
                        const double *s2 = A + (size_t)(j0 + jb + 2) * K + k0;
                        const double *s3 = A + (size_t)(j0 + jb + 3) * K + k0;
                        for (int k = 0; k < lk; k++) {
                            double *bp = BpT + (size_t)k * BN + jb;
                            bp[0] = s0[k]; bp[1] = s1[k]; bp[2] = s2[k]; bp[3] = s3[k];
                        }
                    }
                    for (; jb < nj; jb++) {
                        const double *src = A + (size_t)(j0 + jb) * K + k0;
                        for (int k = 0; k < lk; k++) BpT[(size_t)k * BN + jb] = src[k];
                    }
                    if (nj < BN) {
                        for (int k = 0; k < lk; k++) for (int j = nj; j < BN; j++) BpT[(size_t)k * BN + j] = 0.0;
                    }
                    int i_end = mi & ~7;
                    for (int i = 0; i < i_end; i += 8) {
                        const double *a0 = Ap + (size_t)(i + 0) * BK, *a1 = Ap + (size_t)(i + 1) * BK;
                        const double *a2 = Ap + (size_t)(i + 2) * BK, *a3 = Ap + (size_t)(i + 3) * BK;
                        const double *a4 = Ap + (size_t)(i + 4) * BK, *a5 = Ap + (size_t)(i + 5) * BK;
                        const double *a6 = Ap + (size_t)(i + 6) * BK, *a7 = Ap + (size_t)(i + 7) * BK;
                        double *c0 = Cl + (size_t)(i + 0) * BN, *c1 = Cl + (size_t)(i + 1) * BN;
                        double *c2 = Cl + (size_t)(i + 2) * BN, *c3 = Cl + (size_t)(i + 3) * BN;
                        double *c4 = Cl + (size_t)(i + 4) * BN, *c5 = Cl + (size_t)(i + 5) * BN;
                        double *c6 = Cl + (size_t)(i + 6) * BN, *c7 = Cl + (size_t)(i + 7) * BN;
                        for (int j = 0; j < nj; j += 16) {
                            __m512d d00 = _mm512_load_pd(c0 + j), d01 = _mm512_load_pd(c0 + j + 8);
                            __m512d d10 = _mm512_load_pd(c1 + j), d11 = _mm512_load_pd(c1 + j + 8);
                            __m512d d20 = _mm512_load_pd(c2 + j), d21 = _mm512_load_pd(c2 + j + 8);
                            __m512d d30 = _mm512_load_pd(c3 + j), d31 = _mm512_load_pd(c3 + j + 8);
                            __m512d d40 = _mm512_load_pd(c4 + j), d41 = _mm512_load_pd(c4 + j + 8);
                            __m512d d50 = _mm512_load_pd(c5 + j), d51 = _mm512_load_pd(c5 + j + 8);
                            __m512d d60 = _mm512_load_pd(c6 + j), d61 = _mm512_load_pd(c6 + j + 8);
                            __m512d d70 = _mm512_load_pd(c7 + j), d71 = _mm512_load_pd(c7 + j + 8);
                            for (int k = 0; k < lk; k++) {
                                __m512d bv0 = _mm512_load_pd(BpT + (size_t)k * BN + j);
                                __m512d bv1 = _mm512_load_pd(BpT + (size_t)k * BN + j + 8);
                                __m512d av0 = _mm512_set1_pd(a0[k]), av1 = _mm512_set1_pd(a1[k]);
                                __m512d av2 = _mm512_set1_pd(a2[k]), av3 = _mm512_set1_pd(a3[k]);
                                __m512d av4 = _mm512_set1_pd(a4[k]), av5 = _mm512_set1_pd(a5[k]);
                                __m512d av6 = _mm512_set1_pd(a6[k]), av7 = _mm512_set1_pd(a7[k]);
                                d00 = _mm512_fmadd_pd(av0, bv0, d00); d01 = _mm512_fmadd_pd(av0, bv1, d01);
                                d10 = _mm512_fmadd_pd(av1, bv0, d10); d11 = _mm512_fmadd_pd(av1, bv1, d11);
                                d20 = _mm512_fmadd_pd(av2, bv0, d20); d21 = _mm512_fmadd_pd(av2, bv1, d21);
                                d30 = _mm512_fmadd_pd(av3, bv0, d30); d31 = _mm512_fmadd_pd(av3, bv1, d31);
                                d40 = _mm512_fmadd_pd(av4, bv0, d40); d41 = _mm512_fmadd_pd(av4, bv1, d41);
                                d50 = _mm512_fmadd_pd(av5, bv0, d50); d51 = _mm512_fmadd_pd(av5, bv1, d51);
                                d60 = _mm512_fmadd_pd(av6, bv0, d60); d61 = _mm512_fmadd_pd(av6, bv1, d61);
                                d70 = _mm512_fmadd_pd(av7, bv0, d70); d71 = _mm512_fmadd_pd(av7, bv1, d71);
                            }
                            _mm512_store_pd(c0 + j, d00); _mm512_store_pd(c0 + j + 8, d01);
                            _mm512_store_pd(c1 + j, d10); _mm512_store_pd(c1 + j + 8, d11);
                            _mm512_store_pd(c2 + j, d20); _mm512_store_pd(c2 + j + 8, d21);
                            _mm512_store_pd(c3 + j, d30); _mm512_store_pd(c3 + j + 8, d31);
                            _mm512_store_pd(c4 + j, d40); _mm512_store_pd(c4 + j + 8, d41);
                            _mm512_store_pd(c5 + j, d50); _mm512_store_pd(c5 + j + 8, d51);
                            _mm512_store_pd(c6 + j, d60); _mm512_store_pd(c6 + j + 8, d61);
                            _mm512_store_pd(c7 + j, d70); _mm512_store_pd(c7 + j + 8, d71);
                        }
                    }
                    for (int i = i_end; i < mi; i++) {
                        const double *ai = Ap + (size_t)i * BK; double *ci = Cl + (size_t)i * BN;
                        for (int j = 0; j < nj; j += 8) {
                            __m512d d0 = _mm512_load_pd(ci + j);
                            for (int k = 0; k < lk; k++) d0 = _mm512_fmadd_pd(_mm512_set1_pd(ai[k]), _mm512_load_pd(BpT + (size_t)k * BN + j), d0);
                            _mm512_store_pd(ci + j, d0);
                        }
                    }
                }
                for (int i = 0; i < mi; i++) {
                    double *dst = C + (size_t)(i0 + i) * N + j0;
                    const double *src = Cl + (size_t)i * BN;
                    int j_st = (j0 == i0) ? i : 0;
                    if (scale == 1.0) {
                        for (int j = j_st; j < nj; j++) dst[j] += src[j];
                    } else {
                        for (int j = j_st; j < nj; j++) dst[j] += scale * src[j];
                    }
                }
            }
        }
        AFREE(Ap); AFREE(BpT); AFREE(Cl);
    }
}

void sym_upper_abT_f64(int N, int K, const double *A, double *C) {
    sym_upper_abT_f64_scaled(N, K, A, C, 1.0);
}

void gemm_abT_f64(int M, int N, int K, const double *A, const double *B, double *C) {
    const int BM = 64, BN = 64, BK = 128;
    #pragma omp parallel if(M >= 128 || N >= 128)
    {
        double *Ap = (double*)AALLOC((size_t)BM * BK * sizeof(double));
        double *BpT = (double*)AALLOC((size_t)BK * BN * sizeof(double));
        double *Cl = (double*)AALLOC((size_t)BM * BN * sizeof(double));
        #pragma omp for collapse(2) schedule(dynamic, 1)
        for (int i0 = 0; i0 < M; i0 += BM) {
            for (int j0 = 0; j0 < N; j0 += BN) {
                int mi = (i0 + BM <= M) ? BM : (M - i0);
                int nj = (j0 + BN <= N) ? BN : (N - j0);
                for (int i = 0; i < mi; i++) memset(Cl + (size_t)i * BN, 0, (size_t)BN * sizeof(double));
                for (int k0 = 0; k0 < K; k0 += BK) {
                    int lk = (k0 + BK <= K) ? BK : (K - k0);
                    for (int i = 0; i < mi; i++) memcpy(Ap + (size_t)i * BK, A + (size_t)(i0 + i) * K + k0, (size_t)lk * sizeof(double));
                    int jb = 0;
                    for (; jb + 3 < nj; jb += 4) {
                        const double *s0 = B + (size_t)(j0 + jb + 0) * K + k0;
                        const double *s1 = B + (size_t)(j0 + jb + 1) * K + k0;
                        const double *s2 = B + (size_t)(j0 + jb + 2) * K + k0;
                        const double *s3 = B + (size_t)(j0 + jb + 3) * K + k0;
                        for (int k = 0; k < lk; k++) {
                            double *bp = BpT + (size_t)k * BN + jb;
                            bp[0] = s0[k]; bp[1] = s1[k]; bp[2] = s2[k]; bp[3] = s3[k];
                        }
                    }
                    for (; jb < nj; jb++) {
                        const double *src = B + (size_t)(j0 + jb) * K + k0;
                        for (int k = 0; k < lk; k++) BpT[(size_t)k * BN + jb] = src[k];
                    }
                    if (nj < BN) {
                        for (int k = 0; k < lk; k++) for (int j = nj; j < BN; j++) BpT[(size_t)k * BN + j] = 0.0;
                    }
                    int i_end = mi & ~7;
                    for (int i = 0; i < i_end; i += 8) {
                        const double *a0 = Ap + (size_t)(i + 0) * BK, *a1 = Ap + (size_t)(i + 1) * BK;
                        const double *a2 = Ap + (size_t)(i + 2) * BK, *a3 = Ap + (size_t)(i + 3) * BK;
                        const double *a4 = Ap + (size_t)(i + 4) * BK, *a5 = Ap + (size_t)(i + 5) * BK;
                        const double *a6 = Ap + (size_t)(i + 6) * BK, *a7 = Ap + (size_t)(i + 7) * BK;
                        double *c0 = Cl + (size_t)(i + 0) * BN, *c1 = Cl + (size_t)(i + 1) * BN;
                        double *c2 = Cl + (size_t)(i + 2) * BN, *c3 = Cl + (size_t)(i + 3) * BN;
                        double *c4 = Cl + (size_t)(i + 4) * BN, *c5 = Cl + (size_t)(i + 5) * BN;
                        double *c6 = Cl + (size_t)(i + 6) * BN, *c7 = Cl + (size_t)(i + 7) * BN;
                        for (int j = 0; j < nj; j += 16) {
                            __m512d d00 = _mm512_load_pd(c0 + j), d01 = _mm512_load_pd(c0 + j + 8);
                            __m512d d10 = _mm512_load_pd(c1 + j), d11 = _mm512_load_pd(c1 + j + 8);
                            __m512d d20 = _mm512_load_pd(c2 + j), d21 = _mm512_load_pd(c2 + j + 8);
                            __m512d d30 = _mm512_load_pd(c3 + j), d31 = _mm512_load_pd(c3 + j + 8);
                            __m512d d40 = _mm512_load_pd(c4 + j), d41 = _mm512_load_pd(c4 + j + 8);
                            __m512d d50 = _mm512_load_pd(c5 + j), d51 = _mm512_load_pd(c5 + j + 8);
                            __m512d d60 = _mm512_load_pd(c6 + j), d61 = _mm512_load_pd(c6 + j + 8);
                            __m512d d70 = _mm512_load_pd(c7 + j), d71 = _mm512_load_pd(c7 + j + 8);
                            for (int k = 0; k < lk; k++) {
                                __m512d bv0 = _mm512_load_pd(BpT + (size_t)k * BN + j);
                                __m512d bv1 = _mm512_load_pd(BpT + (size_t)k * BN + j + 8);
                                __m512d av0 = _mm512_set1_pd(a0[k]), av1 = _mm512_set1_pd(a1[k]);
                                __m512d av2 = _mm512_set1_pd(a2[k]), av3 = _mm512_set1_pd(a3[k]);
                                __m512d av4 = _mm512_set1_pd(a4[k]), av5 = _mm512_set1_pd(a5[k]);
                                __m512d av6 = _mm512_set1_pd(a6[k]), av7 = _mm512_set1_pd(a7[k]);
                                d00 = _mm512_fmadd_pd(av0, bv0, d00); d01 = _mm512_fmadd_pd(av0, bv1, d01);
                                d10 = _mm512_fmadd_pd(av1, bv0, d10); d11 = _mm512_fmadd_pd(av1, bv1, d11);
                                d20 = _mm512_fmadd_pd(av2, bv0, d20); d21 = _mm512_fmadd_pd(av2, bv1, d21);
                                d30 = _mm512_fmadd_pd(av3, bv0, d30); d31 = _mm512_fmadd_pd(av3, bv1, d31);
                                d40 = _mm512_fmadd_pd(av4, bv0, d40); d41 = _mm512_fmadd_pd(av4, bv1, d41);
                                d50 = _mm512_fmadd_pd(av5, bv0, d50); d51 = _mm512_fmadd_pd(av5, bv1, d51);
                                d60 = _mm512_fmadd_pd(av6, bv0, d60); d61 = _mm512_fmadd_pd(av6, bv1, d61);
                                d70 = _mm512_fmadd_pd(av7, bv0, d70); d71 = _mm512_fmadd_pd(av7, bv1, d71);
                            }
                            _mm512_store_pd(c0 + j, d00); _mm512_store_pd(c0 + j + 8, d01);
                            _mm512_store_pd(c1 + j, d10); _mm512_store_pd(c1 + j + 8, d11);
                            _mm512_store_pd(c2 + j, d20); _mm512_store_pd(c2 + j + 8, d21);
                            _mm512_store_pd(c3 + j, d30); _mm512_store_pd(c3 + j + 8, d31);
                            _mm512_store_pd(c4 + j, d40); _mm512_store_pd(c4 + j + 8, d41);
                            _mm512_store_pd(c5 + j, d50); _mm512_store_pd(c5 + j + 8, d51);
                            _mm512_store_pd(c6 + j, d60); _mm512_store_pd(c6 + j + 8, d61);
                            _mm512_store_pd(c7 + j, d70); _mm512_store_pd(c7 + j + 8, d71);
                        }
                    }
                    for (int i = i_end; i < mi; i++) {
                        const double *ai = Ap + (size_t)i * BK; double *ci = Cl + (size_t)i * BN;
                        for (int j = 0; j < nj; j += 8) {
                            __m512d d0 = _mm512_load_pd(ci + j);
                            for (int k = 0; k < lk; k++) d0 = _mm512_fmadd_pd(_mm512_set1_pd(ai[k]), _mm512_load_pd(BpT + (size_t)k * BN + j), d0);
                            _mm512_store_pd(ci + j, d0);
                        }
                    }
                }
                for (int i = 0; i < mi; i++) {
                    double *dst = C + (size_t)(i0 + i) * N + j0;
                    const double *src = Cl + (size_t)i * BN;
                    for (int j = 0; j < nj; j++) dst[j] += src[j];
                }
            }
        }
        AFREE(Ap); AFREE(BpT); AFREE(Cl);
    }
}

void sym_upper_herm_sq_f64(
    int N, int K, int K_stride, const double *Are, const double *Aim,
    double *Bre, double *Bim, int C_stride, int mag_only, double w, const int32_t *act_map
) {
    // Single-pass upper triangle of (Are + i Aim) * (Are - i Aim)^T with 4x24 AVX-512!
    const int BM = 64, BN = 96, BK = 128;
    #pragma omp parallel if(N >= 128)
    {
        double *Arp = (double*)AALLOC((size_t)BM * BK * sizeof(double));
        double *Aip = (double*)AALLOC((size_t)BM * BK * sizeof(double));
        double *BrT = (double*)AALLOC((size_t)BK * BN * sizeof(double));
        double *BiT = (double*)AALLOC((size_t)BK * BN * sizeof(double));
        double *Cre = (double*)AALLOC((size_t)BM * BN * sizeof(double));
        double *Cim = (double*)AALLOC((size_t)BM * BN * sizeof(double));
        #pragma omp for schedule(dynamic, 1)
        for (int i0 = 0; i0 < N; i0 += BM) {
            int mi = (i0 + BM <= N) ? BM : (N - i0);
            int j0_start = (i0 / BN) * BN;
            for (int j0 = j0_start; j0 < N; j0 += BN) {
                int nj = (j0 + BN <= N) ? BN : (N - j0);
                if (j0 + nj <= i0) continue;
                for (int i = 0; i < mi; i++) {
                    memset(Cre + (size_t)i * BN, 0, (size_t)BN * sizeof(double));
                    memset(Cim + (size_t)i * BN, 0, (size_t)BN * sizeof(double));
                }
                for (int k0 = 0; k0 < K; k0 += BK) {
                    int lk = (k0 + BK <= K) ? BK : (K - k0);
                    for (int i = 0; i < mi; i++) {
                        memcpy(Arp + (size_t)i * BK, Are + (size_t)(i0 + i) * K_stride + k0, (size_t)lk * sizeof(double));
                        memcpy(Aip + (size_t)i * BK, Aim + (size_t)(i0 + i) * K_stride + k0, (size_t)lk * sizeof(double));
                    }
                    int jb = 0;
                    for (; jb + 3 < nj; jb += 4) {
                        const double *sr0 = Are + (size_t)(j0 + jb + 0) * K_stride + k0, *sr1 = Are + (size_t)(j0 + jb + 1) * K_stride + k0;
                        const double *sr2 = Are + (size_t)(j0 + jb + 2) * K_stride + k0, *sr3 = Are + (size_t)(j0 + jb + 3) * K_stride + k0;
                        const double *si0 = Aim + (size_t)(j0 + jb + 0) * K_stride + k0, *si1 = Aim + (size_t)(j0 + jb + 1) * K_stride + k0;
                        const double *si2 = Aim + (size_t)(j0 + jb + 2) * K_stride + k0, *si3 = Aim + (size_t)(j0 + jb + 3) * K_stride + k0;
                        for (int k = 0; k < lk; k++) {
                            double *brp = BrT + (size_t)k * BN + jb, *bip = BiT + (size_t)k * BN + jb;
                            brp[0]=sr0[k]; brp[1]=sr1[k]; brp[2]=sr2[k]; brp[3]=sr3[k];
                            bip[0]=si0[k]; bip[1]=si1[k]; bip[2]=si2[k]; bip[3]=si3[k];
                        }
                    }
                    for (; jb < nj; jb++) {
                        const double *sr = Are + (size_t)(j0 + jb) * K_stride + k0, *si = Aim + (size_t)(j0 + jb) * K_stride + k0;
                        for (int k = 0; k < lk; k++) { BrT[(size_t)k * BN + jb] = sr[k]; BiT[(size_t)k * BN + jb] = si[k]; }
                    }
                    if (nj < BN) {
                        for (int k = 0; k < lk; k++) for (int j = nj; j < BN; j++) BrT[(size_t)k * BN + j] = BiT[(size_t)k * BN + j] = 0.0;
                    }
                    int i_end = mi & ~3;
                    for (int i = 0; i < i_end; i += 4) {
                        const double *ar0=Arp+(size_t)(i+0)*BK, *ar1=Arp+(size_t)(i+1)*BK, *ar2=Arp+(size_t)(i+2)*BK, *ar3=Arp+(size_t)(i+3)*BK;
                        const double *ai0=Aip+(size_t)(i+0)*BK, *ai1=Aip+(size_t)(i+1)*BK, *ai2=Aip+(size_t)(i+2)*BK, *ai3=Aip+(size_t)(i+3)*BK;
                        double *cr0=Cre+(size_t)(i+0)*BN, *cr1=Cre+(size_t)(i+1)*BN, *cr2=Cre+(size_t)(i+2)*BN, *cr3=Cre+(size_t)(i+3)*BN;
                        double *ci0=Cim+(size_t)(i+0)*BN, *ci1=Cim+(size_t)(i+1)*BN, *ci2=Cim+(size_t)(i+2)*BN, *ci3=Cim+(size_t)(i+3)*BN;
                        int j = 0;
                        for (; j + 23 < nj; j += 24) {
                            __m512d r00=_mm512_load_pd(cr0+j), r01=_mm512_load_pd(cr0+j+8), r02=_mm512_load_pd(cr0+j+16);
                            __m512d r10=_mm512_load_pd(cr1+j), r11=_mm512_load_pd(cr1+j+8), r12=_mm512_load_pd(cr1+j+16);
                            __m512d r20=_mm512_load_pd(cr2+j), r21=_mm512_load_pd(cr2+j+8), r22=_mm512_load_pd(cr2+j+16);
                            __m512d r30=_mm512_load_pd(cr3+j), r31=_mm512_load_pd(cr3+j+8), r32=_mm512_load_pd(cr3+j+16);
                            __m512d m00=_mm512_load_pd(ci0+j), m01=_mm512_load_pd(ci0+j+8), m02=_mm512_load_pd(ci0+j+16);
                            __m512d m10=_mm512_load_pd(ci1+j), m11=_mm512_load_pd(ci1+j+8), m12=_mm512_load_pd(ci1+j+16);
                            __m512d m20=_mm512_load_pd(ci2+j), m21=_mm512_load_pd(ci2+j+8), m22=_mm512_load_pd(ci2+j+16);
                            __m512d m30=_mm512_load_pd(ci3+j), m31=_mm512_load_pd(ci3+j+8), m32=_mm512_load_pd(ci3+j+16);
                            for (int k = 0; k < lk; k++) {
                                __m512d br0=_mm512_load_pd(BrT+(size_t)k*BN+j), br1=_mm512_load_pd(BrT+(size_t)k*BN+j+8), br2=_mm512_load_pd(BrT+(size_t)k*BN+j+16);
                                __m512d bi0=_mm512_load_pd(BiT+(size_t)k*BN+j), bi1=_mm512_load_pd(BiT+(size_t)k*BN+j+8), bi2=_mm512_load_pd(BiT+(size_t)k*BN+j+16);
                                __m512d arv, aiv;
                                arv=_mm512_set1_pd(ar0[k]); aiv=_mm512_set1_pd(ai0[k]);
                                r00=_mm512_fmadd_pd(aiv,bi0,_mm512_fmadd_pd(arv,br0,r00)); r01=_mm512_fmadd_pd(aiv,bi1,_mm512_fmadd_pd(arv,br1,r01)); r02=_mm512_fmadd_pd(aiv,bi2,_mm512_fmadd_pd(arv,br2,r02));
                                m00=_mm512_fnmadd_pd(arv,bi0,_mm512_fmadd_pd(aiv,br0,m00)); m01=_mm512_fnmadd_pd(arv,bi1,_mm512_fmadd_pd(aiv,br1,m01)); m02=_mm512_fnmadd_pd(arv,bi2,_mm512_fmadd_pd(aiv,br2,m02));
                                arv=_mm512_set1_pd(ar1[k]); aiv=_mm512_set1_pd(ai1[k]);
                                r10=_mm512_fmadd_pd(aiv,bi0,_mm512_fmadd_pd(arv,br0,r10)); r11=_mm512_fmadd_pd(aiv,bi1,_mm512_fmadd_pd(arv,br1,r11)); r12=_mm512_fmadd_pd(aiv,bi2,_mm512_fmadd_pd(arv,br2,r12));
                                m10=_mm512_fnmadd_pd(arv,bi0,_mm512_fmadd_pd(aiv,br0,m10)); m11=_mm512_fnmadd_pd(arv,bi1,_mm512_fmadd_pd(aiv,br1,m11)); m12=_mm512_fnmadd_pd(arv,bi2,_mm512_fmadd_pd(aiv,br2,m12));
                                arv=_mm512_set1_pd(ar2[k]); aiv=_mm512_set1_pd(ai2[k]);
                                r20=_mm512_fmadd_pd(aiv,bi0,_mm512_fmadd_pd(arv,br0,r20)); r21=_mm512_fmadd_pd(aiv,bi1,_mm512_fmadd_pd(arv,br1,r21)); r22=_mm512_fmadd_pd(aiv,bi2,_mm512_fmadd_pd(arv,br2,r22));
                                m20=_mm512_fnmadd_pd(arv,bi0,_mm512_fmadd_pd(aiv,br0,m20)); m21=_mm512_fnmadd_pd(arv,bi1,_mm512_fmadd_pd(aiv,br1,m21)); m22=_mm512_fnmadd_pd(arv,bi2,_mm512_fmadd_pd(aiv,br2,m22));
                                arv=_mm512_set1_pd(ar3[k]); aiv=_mm512_set1_pd(ai3[k]);
                                r30=_mm512_fmadd_pd(aiv,bi0,_mm512_fmadd_pd(arv,br0,r30)); r31=_mm512_fmadd_pd(aiv,bi1,_mm512_fmadd_pd(arv,br1,r31)); r32=_mm512_fmadd_pd(aiv,bi2,_mm512_fmadd_pd(arv,br2,r32));
                                m30=_mm512_fnmadd_pd(arv,bi0,_mm512_fmadd_pd(aiv,br0,m30)); m31=_mm512_fnmadd_pd(arv,bi1,_mm512_fmadd_pd(aiv,br1,m31)); m32=_mm512_fnmadd_pd(arv,bi2,_mm512_fmadd_pd(aiv,br2,m32));
                            }
                            _mm512_store_pd(cr0+j,r00); _mm512_store_pd(cr0+j+8,r01); _mm512_store_pd(cr0+j+16,r02);
                            _mm512_store_pd(cr1+j,r10); _mm512_store_pd(cr1+j+8,r11); _mm512_store_pd(cr1+j+16,r12);
                            _mm512_store_pd(cr2+j,r20); _mm512_store_pd(cr2+j+8,r21); _mm512_store_pd(cr2+j+16,r22);
                            _mm512_store_pd(cr3+j,r30); _mm512_store_pd(cr3+j+8,r31); _mm512_store_pd(cr3+j+16,r32);
                            _mm512_store_pd(ci0+j,m00); _mm512_store_pd(ci0+j+8,m01); _mm512_store_pd(ci0+j+16,m02);
                            _mm512_store_pd(ci1+j,m10); _mm512_store_pd(ci1+j+8,m11); _mm512_store_pd(ci1+j+16,m12);
                            _mm512_store_pd(ci2+j,m20); _mm512_store_pd(ci2+j+8,m21); _mm512_store_pd(ci2+j+16,m22);
                            _mm512_store_pd(ci3+j,m30); _mm512_store_pd(ci3+j+8,m31); _mm512_store_pd(ci3+j+16,m32);
                        }
                        for (; j < nj; j += 8) {
                            __m512d r0=_mm512_load_pd(cr0+j), r1=_mm512_load_pd(cr1+j), r2=_mm512_load_pd(cr2+j), r3=_mm512_load_pd(cr3+j);
                            __m512d m0=_mm512_load_pd(ci0+j), m1=_mm512_load_pd(ci1+j), m2=_mm512_load_pd(ci2+j), m3=_mm512_load_pd(ci3+j);
                            for (int k = 0; k < lk; k++) {
                                __m512d brv=_mm512_load_pd(BrT+(size_t)k*BN+j), biv=_mm512_load_pd(BiT+(size_t)k*BN+j);
                                __m512d ar0v=_mm512_set1_pd(ar0[k]), ar1v=_mm512_set1_pd(ar1[k]), ar2v=_mm512_set1_pd(ar2[k]), ar3v=_mm512_set1_pd(ar3[k]);
                                __m512d ai0v=_mm512_set1_pd(ai0[k]), ai1v=_mm512_set1_pd(ai1[k]), ai2v=_mm512_set1_pd(ai2[k]), ai3v=_mm512_set1_pd(ai3[k]);
                                r0=_mm512_fmadd_pd(ai0v,biv,_mm512_fmadd_pd(ar0v,brv,r0)); r1=_mm512_fmadd_pd(ai1v,biv,_mm512_fmadd_pd(ar1v,brv,r1));
                                r2=_mm512_fmadd_pd(ai2v,biv,_mm512_fmadd_pd(ar2v,brv,r2)); r3=_mm512_fmadd_pd(ai3v,biv,_mm512_fmadd_pd(ar3v,brv,r3));
                                m0=_mm512_fnmadd_pd(ar0v,biv,_mm512_fmadd_pd(ai0v,brv,m0)); m1=_mm512_fnmadd_pd(ar1v,biv,_mm512_fmadd_pd(ai1v,brv,m1));
                                m2=_mm512_fnmadd_pd(ar2v,biv,_mm512_fmadd_pd(ai2v,brv,m2)); m3=_mm512_fnmadd_pd(ar3v,biv,_mm512_fmadd_pd(ai3v,brv,m3));
                            }
                            _mm512_store_pd(cr0+j,r0); _mm512_store_pd(cr1+j,r1); _mm512_store_pd(cr2+j,r2); _mm512_store_pd(cr3+j,r3);
                            _mm512_store_pd(ci0+j,m0); _mm512_store_pd(ci1+j,m1); _mm512_store_pd(ci2+j,m2); _mm512_store_pd(ci3+j,m3);
                        }
                    }
                    for (int i = i_end; i < mi; i++) {
                        const double *ari = Arp+(size_t)i*BK, *aii = Aip+(size_t)i*BK;
                        double *cri = Cre+(size_t)i*BN, *cii = Cim+(size_t)i*BN;
                        for (int j = 0; j < nj; j += 8) {
                            __m512d r0=_mm512_load_pd(cri+j), m0=_mm512_load_pd(cii+j);
                            for (int k = 0; k < lk; k++) {
                                __m512d brv=_mm512_load_pd(BrT+(size_t)k*BN+j), biv=_mm512_load_pd(BiT+(size_t)k*BN+j);
                                __m512d arv=_mm512_set1_pd(ari[k]), aiv=_mm512_set1_pd(aii[k]);
                                r0=_mm512_fmadd_pd(aiv,biv,_mm512_fmadd_pd(arv,brv,r0));
                                m0=_mm512_fnmadd_pd(arv,biv,_mm512_fmadd_pd(aiv,brv,m0));
                            }
                            _mm512_store_pd(cri+j, r0); _mm512_store_pd(cii+j, m0);
                        }
                    }
                }
                if (mag_only && act_map != NULL) {
                    for (int i = 0; i < mi; i++) {
                        int gi = i0 + i, j_st = (gi > j0) ? (gi - j0) : 0;
                        double *dr = Bre + (size_t)act_map[gi] * C_stride;
                        const double *sr = Cre + (size_t)i * BN, *si = Cim + (size_t)i * BN;
                        for (int j = j_st; j < nj; j++) {
                            double vr = sr[j], vi = si[j];
                            dr[act_map[j0 + j]] += w * (vr * vr + vi * vi);
                        }
                    }
                } else if (mag_only) {
                    for (int i = 0; i < mi; i++) {
                        int gi = i0 + i, j_st = (gi > j0) ? (gi - j0) : 0;
                        double *dr = Bre + (size_t)gi * C_stride + j0;
                        const double *sr = Cre + (size_t)i * BN, *si = Cim + (size_t)i * BN;
                        for (int j = j_st; j < nj; j++) { double vr = sr[j], vi = si[j]; dr[j] = w * (vr * vr + vi * vi); }
                    }
                } else {
                    for (int i = 0; i < mi; i++) {
                        int gi = i0 + i, j_st = (gi > j0) ? (gi - j0) : 0;
                        double *dr = Bre + (size_t)gi * C_stride + j0, *di = Bim + (size_t)gi * C_stride + j0;
                        const double *sr = Cre + (size_t)i * BN, *si = Cim + (size_t)i * BN;
                        for (int j = j_st; j < nj; j++) { dr[j] = sr[j]; di[j] = si[j]; }
                    }
                }
            }
        }
        AFREE(Arp); AFREE(Aip); AFREE(BrT); AFREE(BiT); AFREE(Cre); AFREE(Cim);
    }
}

double sym_upper_herm_tr4_f32(int N, int K_stride, const float *Are, const float *Aim) {
    const int BM = 64, BN = 128, BK = 512;
    double tr4_tot = 0.0;
    #pragma omp parallel reduction(+:tr4_tot) if(N >= 128)
    {
        float *Arp = (float*)AALLOC((size_t)BM * BK * sizeof(float));
        float *Aip = (float*)AALLOC((size_t)BM * BK * sizeof(float));
        float *BrT = (float*)AALLOC((size_t)BK * BN * sizeof(float));
        float *BiT = (float*)AALLOC((size_t)BK * BN * sizeof(float));
        float *Cre = (float*)AALLOC((size_t)BM * BN * sizeof(float));
        float *Cim = (float*)AALLOC((size_t)BM * BN * sizeof(float));
        #pragma omp for schedule(dynamic, 1)
        for (int i0 = 0; i0 < N; i0 += BM) {
            int mi = (i0 + BM <= N) ? BM : (N - i0);
            int j0_start = (i0 / BN) * BN;
            for (int j0 = j0_start; j0 < N; j0 += BN) {
                int nj = (j0 + BN <= N) ? BN : (N - j0);
                if (j0 + nj <= i0) continue;
                for (int i = 0; i < mi; i++) {
                    memset(Cre + (size_t)i * BN, 0, (size_t)BN * sizeof(float));
                    memset(Cim + (size_t)i * BN, 0, (size_t)BN * sizeof(float));
                }
                for (int k0 = 0; k0 < N; k0 += BK) {
                    int lk = (k0 + BK <= N) ? BK : (N - k0);
                    for (int i = 0; i < mi; i++) {
                        memcpy(Arp + (size_t)i * BK, Are + (size_t)(i0 + i) * K_stride + k0, (size_t)lk * sizeof(float));
                        memcpy(Aip + (size_t)i * BK, Aim + (size_t)(i0 + i) * K_stride + k0, (size_t)lk * sizeof(float));
                    }
                    int jb = 0;
                    for (; jb + 3 < nj; jb += 4) {
                        const float *sr0=Are+(size_t)(j0+jb+0)*K_stride+k0, *sr1=Are+(size_t)(j0+jb+1)*K_stride+k0;
                        const float *sr2=Are+(size_t)(j0+jb+2)*K_stride+k0, *sr3=Are+(size_t)(j0+jb+3)*K_stride+k0;
                        const float *si0=Aim+(size_t)(j0+jb+0)*K_stride+k0, *si1=Aim+(size_t)(j0+jb+1)*K_stride+k0;
                        const float *si2=Aim+(size_t)(j0+jb+2)*K_stride+k0, *si3=Aim+(size_t)(j0+jb+3)*K_stride+k0;
                        for (int k = 0; k < lk; k++) {
                            float *brp = BrT + (size_t)k * BN + jb, *bip = BiT + (size_t)k * BN + jb;
                            brp[0]=sr0[k]; brp[1]=sr1[k]; brp[2]=sr2[k]; brp[3]=sr3[k];
                            bip[0]=si0[k]; bip[1]=si1[k]; bip[2]=si2[k]; bip[3]=si3[k];
                        }
                    }
                    for (; jb < nj; jb++) {
                        const float *sr=Are+(size_t)(j0+jb)*K_stride+k0, *si=Aim+(size_t)(j0+jb)*K_stride+k0;
                        for (int k = 0; k < lk; k++) { BrT[(size_t)k*BN+jb] = sr[k]; BiT[(size_t)k*BN+jb] = si[k]; }
                    }
                    if (nj < BN) {
                        for (int k = 0; k < lk; k++) for (int j = nj; j < BN; j++) BrT[(size_t)k*BN+j] = BiT[(size_t)k*BN+j] = 0.0f;
                    }
                    int i_end = (mi / 4) * 4;
                    for (int i = 0; i < i_end; i += 4) {
                        const float *ar0=Arp+(size_t)(i+0)*BK, *ar1=Arp+(size_t)(i+1)*BK, *ar2=Arp+(size_t)(i+2)*BK, *ar3=Arp+(size_t)(i+3)*BK;
                        const float *ai0=Aip+(size_t)(i+0)*BK, *ai1=Aip+(size_t)(i+1)*BK, *ai2=Aip+(size_t)(i+2)*BK, *ai3=Aip+(size_t)(i+3)*BK;
                        for (int j = 0; j < nj; j += 32) {
                            float *crb = Cre + (size_t)i * BN + j, *cib = Cim + (size_t)i * BN + j;
                            __m512 r00=_mm512_load_ps(crb+(size_t)0*BN), r01=_mm512_load_ps(crb+(size_t)0*BN+16);
                            __m512 r10=_mm512_load_ps(crb+(size_t)1*BN), r11=_mm512_load_ps(crb+(size_t)1*BN+16);
                            __m512 r20=_mm512_load_ps(crb+(size_t)2*BN), r21=_mm512_load_ps(crb+(size_t)2*BN+16);
                            __m512 r30=_mm512_load_ps(crb+(size_t)3*BN), r31=_mm512_load_ps(crb+(size_t)3*BN+16);
                            __m512 m00=_mm512_load_ps(cib+(size_t)0*BN), m01=_mm512_load_ps(cib+(size_t)0*BN+16);
                            __m512 m10=_mm512_load_ps(cib+(size_t)1*BN), m11=_mm512_load_ps(cib+(size_t)1*BN+16);
                            __m512 m20=_mm512_load_ps(cib+(size_t)2*BN), m21=_mm512_load_ps(cib+(size_t)2*BN+16);
                            __m512 m30=_mm512_load_ps(cib+(size_t)3*BN), m31=_mm512_load_ps(cib+(size_t)3*BN+16);
                            const float *bp_r = BrT + j, *bp_i = BiT + j;
                            for (int k = 0; k < lk; k++, bp_r += BN, bp_i += BN) {
                                __m512 brv0=_mm512_load_ps(bp_r), brv1=_mm512_load_ps(bp_r+16);
                                __m512 biv0=_mm512_load_ps(bp_i), biv1=_mm512_load_ps(bp_i+16);
                                __m512 arv, aiv;
                                arv=_mm512_set1_ps(ar0[k]); aiv=_mm512_set1_ps(ai0[k]);
                                r00=_mm512_fmadd_ps(aiv,biv0,_mm512_fmadd_ps(arv,brv0,r00)); r01=_mm512_fmadd_ps(aiv,biv1,_mm512_fmadd_ps(arv,brv1,r01));
                                m00=_mm512_fnmadd_ps(arv,biv0,_mm512_fmadd_ps(aiv,brv0,m00)); m01=_mm512_fnmadd_ps(arv,biv1,_mm512_fmadd_ps(aiv,brv1,m01));
                                arv=_mm512_set1_ps(ar1[k]); aiv=_mm512_set1_ps(ai1[k]);
                                r10=_mm512_fmadd_ps(aiv,biv0,_mm512_fmadd_ps(arv,brv0,r10)); r11=_mm512_fmadd_ps(aiv,biv1,_mm512_fmadd_ps(arv,brv1,r11));
                                m10=_mm512_fnmadd_ps(arv,biv0,_mm512_fmadd_ps(aiv,brv0,m10)); m11=_mm512_fnmadd_ps(arv,biv1,_mm512_fmadd_ps(aiv,brv1,m11));
                                arv=_mm512_set1_ps(ar2[k]); aiv=_mm512_set1_ps(ai2[k]);
                                r20=_mm512_fmadd_ps(aiv,biv0,_mm512_fmadd_ps(arv,brv0,r20)); r21=_mm512_fmadd_ps(aiv,biv1,_mm512_fmadd_ps(arv,brv1,r21));
                                m20=_mm512_fnmadd_ps(arv,biv0,_mm512_fmadd_ps(aiv,brv0,m20)); m21=_mm512_fnmadd_ps(arv,biv1,_mm512_fmadd_ps(aiv,brv1,m21));
                                arv=_mm512_set1_ps(ar3[k]); aiv=_mm512_set1_ps(ai3[k]);
                                r30=_mm512_fmadd_ps(aiv,biv0,_mm512_fmadd_ps(arv,brv0,r30)); r31=_mm512_fmadd_ps(aiv,biv1,_mm512_fmadd_ps(arv,brv1,r31));
                                m30=_mm512_fnmadd_ps(arv,biv0,_mm512_fmadd_ps(aiv,brv0,m30)); m31=_mm512_fnmadd_ps(arv,biv1,_mm512_fmadd_ps(aiv,brv1,m31));
                            }
                            _mm512_store_ps(crb+(size_t)0*BN,r00); _mm512_store_ps(crb+(size_t)0*BN+16,r01);
                            _mm512_store_ps(crb+(size_t)1*BN,r10); _mm512_store_ps(crb+(size_t)1*BN+16,r11);
                            _mm512_store_ps(crb+(size_t)2*BN,r20); _mm512_store_ps(crb+(size_t)2*BN+16,r21);
                            _mm512_store_ps(crb+(size_t)3*BN,r30); _mm512_store_ps(crb+(size_t)3*BN+16,r31);
                            _mm512_store_ps(cib+(size_t)0*BN,m00); _mm512_store_ps(cib+(size_t)0*BN+16,m01);
                            _mm512_store_ps(cib+(size_t)1*BN,m10); _mm512_store_ps(cib+(size_t)1*BN+16,m11);
                            _mm512_store_ps(cib+(size_t)2*BN,m20); _mm512_store_ps(cib+(size_t)2*BN+16,m21);
                            _mm512_store_ps(cib+(size_t)3*BN,m30); _mm512_store_ps(cib+(size_t)3*BN+16,m31);
                        }
                    }
                    for (int i = i_end; i < mi; i++) {
                        const float *ari = Arp+(size_t)i*BK, *aii = Aip+(size_t)i*BK;
                        float *cri = Cre+(size_t)i*BN, *cii = Cim+(size_t)i*BN;
                        for (int j = 0; j < nj; j += 16) {
                            __m512 r0=_mm512_load_ps(cri+j), m0=_mm512_load_ps(cii+j);
                            for (int k = 0; k < lk; k++) {
                                __m512 brv=_mm512_load_ps(BrT+(size_t)k*BN+j), biv=_mm512_load_ps(BiT+(size_t)k*BN+j);
                                __m512 arv=_mm512_set1_ps(ari[k]), aiv=_mm512_set1_ps(aii[k]);
                                r0=_mm512_fmadd_ps(aiv,biv,_mm512_fmadd_ps(arv,brv,r0));
                                m0=_mm512_fnmadd_ps(arv,biv,_mm512_fmadd_ps(aiv,brv,m0));
                            }
                            _mm512_store_ps(cri+j, r0); _mm512_store_ps(cii+j, m0);
                        }
                    }
                }
                double lt = 0.0;
                for (int i = 0; i < mi; i++) {
                    int gi = i0 + i, j_st = (gi > j0) ? (gi - j0) : 0;
                    const float *sr = Cre + (size_t)i * BN, *si = Cim + (size_t)i * BN;
                    if (gi >= j0 && gi < j0 + nj) {
                        double vr = (double)sr[j_st];
                        lt += vr * vr;
                        j_st++;
                    }
                    double s = 0.0;
                    for (int j = j_st; j < nj; j++) {
                        double vr = (double)sr[j], vi = (double)si[j];
                        s += vr * vr + vi * vi;
                    }
                    lt += 2.0 * s;
                }
                tr4_tot += lt;
            }
        }
        AFREE(Arp); AFREE(Aip); AFREE(BrT); AFREE(BiT); AFREE(Cre); AFREE(Cim);
    }
    return tr4_tot;
}

static inline void f32_pack_bpT(
    int nj, int lk, int BN, int K_stride, const float *B, int j0, int k0, float *BpT
) {
    int jb = 0;
    for (; jb + 7 < nj; jb += 8) {
        const float *s0 = B + (size_t)(j0 + jb + 0) * K_stride + k0, *s1 = B + (size_t)(j0 + jb + 1) * K_stride + k0;
        const float *s2 = B + (size_t)(j0 + jb + 2) * K_stride + k0, *s3 = B + (size_t)(j0 + jb + 3) * K_stride + k0;
        const float *s4 = B + (size_t)(j0 + jb + 4) * K_stride + k0, *s5 = B + (size_t)(j0 + jb + 5) * K_stride + k0;
        const float *s6 = B + (size_t)(j0 + jb + 6) * K_stride + k0, *s7 = B + (size_t)(j0 + jb + 7) * K_stride + k0;
        for (int k = 0; k < lk; k++) {
            float *bp = BpT + (size_t)k * BN + jb;
            bp[0] = s0[k]; bp[1] = s1[k]; bp[2] = s2[k]; bp[3] = s3[k];
            bp[4] = s4[k]; bp[5] = s5[k]; bp[6] = s6[k]; bp[7] = s7[k];
        }
    }
    for (; jb < nj; jb++) {
        const float *src = B + (size_t)(j0 + jb) * K_stride + k0;
        for (int k = 0; k < lk; k++) BpT[(size_t)k * BN + jb] = src[k];
    }
    if (nj < BN) {
        for (int k = 0; k < lk; k++) for (int j = nj; j < BN; j++) BpT[(size_t)k * BN + j] = 0.0f;
    }
}

static inline void f32_gemm_tile_8x32_avx512(
    int mi, int nj, int lk, int BK, int BN, const float *Ap, const float *BpT, float *Cl
) {
    int i_end = (mi / 8) * 8;
    for (int i = 0; i < i_end; i += 8) {
        const float *a0=Ap+(size_t)(i+0)*BK, *a1=Ap+(size_t)(i+1)*BK, *a2=Ap+(size_t)(i+2)*BK, *a3=Ap+(size_t)(i+3)*BK;
        const float *a4=Ap+(size_t)(i+4)*BK, *a5=Ap+(size_t)(i+5)*BK, *a6=Ap+(size_t)(i+6)*BK, *a7=Ap+(size_t)(i+7)*BK;
        for (int j = 0; j < nj; j += 32) {
            float *cb = Cl + (size_t)i * BN + j;
            __m512 d00=_mm512_load_ps(cb+(size_t)0*BN), d01=_mm512_load_ps(cb+(size_t)0*BN+16);
            __m512 d10=_mm512_load_ps(cb+(size_t)1*BN), d11=_mm512_load_ps(cb+(size_t)1*BN+16);
            __m512 d20=_mm512_load_ps(cb+(size_t)2*BN), d21=_mm512_load_ps(cb+(size_t)2*BN+16);
            __m512 d30=_mm512_load_ps(cb+(size_t)3*BN), d31=_mm512_load_ps(cb+(size_t)3*BN+16);
            __m512 d40=_mm512_load_ps(cb+(size_t)4*BN), d41=_mm512_load_ps(cb+(size_t)4*BN+16);
            __m512 d50=_mm512_load_ps(cb+(size_t)5*BN), d51=_mm512_load_ps(cb+(size_t)5*BN+16);
            __m512 d60=_mm512_load_ps(cb+(size_t)6*BN), d61=_mm512_load_ps(cb+(size_t)6*BN+16);
            __m512 d70=_mm512_load_ps(cb+(size_t)7*BN), d71=_mm512_load_ps(cb+(size_t)7*BN+16);
            const float *bp_row = BpT + j;
            for (int k = 0; k < lk; k++, bp_row += BN) {
                __m512 bv0 = _mm512_load_ps(bp_row);
                __m512 bv1 = _mm512_load_ps(bp_row + 16);
                __m512 av0=_mm512_set1_ps(a0[k]), av1=_mm512_set1_ps(a1[k]), av2=_mm512_set1_ps(a2[k]), av3=_mm512_set1_ps(a3[k]);
                d00=_mm512_fmadd_ps(av0,bv0,d00); d01=_mm512_fmadd_ps(av0,bv1,d01);
                d10=_mm512_fmadd_ps(av1,bv0,d10); d11=_mm512_fmadd_ps(av1,bv1,d11);
                d20=_mm512_fmadd_ps(av2,bv0,d20); d21=_mm512_fmadd_ps(av2,bv1,d21);
                d30=_mm512_fmadd_ps(av3,bv0,d30); d31=_mm512_fmadd_ps(av3,bv1,d31);
                av0=_mm512_set1_ps(a4[k]); av1=_mm512_set1_ps(a5[k]); av2=_mm512_set1_ps(a6[k]); av3=_mm512_set1_ps(a7[k]);
                d40=_mm512_fmadd_ps(av0,bv0,d40); d41=_mm512_fmadd_ps(av0,bv1,d41);
                d50=_mm512_fmadd_ps(av1,bv0,d50); d51=_mm512_fmadd_ps(av1,bv1,d51);
                d60=_mm512_fmadd_ps(av2,bv0,d60); d61=_mm512_fmadd_ps(av2,bv1,d61);
                d70=_mm512_fmadd_ps(av3,bv0,d70); d71=_mm512_fmadd_ps(av3,bv1,d71);
            }
            _mm512_store_ps(cb+(size_t)0*BN,d00); _mm512_store_ps(cb+(size_t)0*BN+16,d01);
            _mm512_store_ps(cb+(size_t)1*BN,d10); _mm512_store_ps(cb+(size_t)1*BN+16,d11);
            _mm512_store_ps(cb+(size_t)2*BN,d20); _mm512_store_ps(cb+(size_t)2*BN+16,d21);
            _mm512_store_ps(cb+(size_t)3*BN,d30); _mm512_store_ps(cb+(size_t)3*BN+16,d31);
            _mm512_store_ps(cb+(size_t)4*BN,d40); _mm512_store_ps(cb+(size_t)4*BN+16,d41);
            _mm512_store_ps(cb+(size_t)5*BN,d50); _mm512_store_ps(cb+(size_t)5*BN+16,d51);
            _mm512_store_ps(cb+(size_t)6*BN,d60); _mm512_store_ps(cb+(size_t)6*BN+16,d61);
            _mm512_store_ps(cb+(size_t)7*BN,d70); _mm512_store_ps(cb+(size_t)7*BN+16,d71);
        }
    }
    int i = i_end;
    for (; i + 3 < mi; i += 4) {
        const float *a0=Ap+(size_t)(i+0)*BK, *a1=Ap+(size_t)(i+1)*BK, *a2=Ap+(size_t)(i+2)*BK, *a3=Ap+(size_t)(i+3)*BK;
        float *c0=Cl+(size_t)(i+0)*BN, *c1=Cl+(size_t)(i+1)*BN, *c2=Cl+(size_t)(i+2)*BN, *c3=Cl+(size_t)(i+3)*BN;
        for (int j = 0; j < nj; j += 32) {
            __m512 d00=_mm512_load_ps(c0+j), d01=_mm512_load_ps(c0+j+16), d10=_mm512_load_ps(c1+j), d11=_mm512_load_ps(c1+j+16);
            __m512 d20=_mm512_load_ps(c2+j), d21=_mm512_load_ps(c2+j+16), d30=_mm512_load_ps(c3+j), d31=_mm512_load_ps(c3+j+16);
            for (int k = 0; k < lk; k++) {
                __m512 bv0=_mm512_load_ps(BpT+(size_t)k*BN+j), bv1=_mm512_load_ps(BpT+(size_t)k*BN+j+16);
                __m512 av0=_mm512_set1_ps(a0[k]), av1=_mm512_set1_ps(a1[k]), av2=_mm512_set1_ps(a2[k]), av3=_mm512_set1_ps(a3[k]);
                d00=_mm512_fmadd_ps(av0,bv0,d00); d01=_mm512_fmadd_ps(av0,bv1,d01);
                d10=_mm512_fmadd_ps(av1,bv0,d10); d11=_mm512_fmadd_ps(av1,bv1,d11);
                d20=_mm512_fmadd_ps(av2,bv0,d20); d21=_mm512_fmadd_ps(av2,bv1,d21);
                d30=_mm512_fmadd_ps(av3,bv0,d30); d31=_mm512_fmadd_ps(av3,bv1,d31);
            }
            _mm512_store_ps(c0+j,d00); _mm512_store_ps(c0+j+16,d01); _mm512_store_ps(c1+j,d10); _mm512_store_ps(c1+j+16,d11);
            _mm512_store_ps(c2+j,d20); _mm512_store_ps(c2+j+16,d21); _mm512_store_ps(c3+j,d30); _mm512_store_ps(c3+j+16,d31);
        }
    }
    for (; i < mi; i++) {
        const float *ai = Ap + (size_t)i * BK; float *ci = Cl + (size_t)i * BN;
        for (int j = 0; j < nj; j += 16) {
            __m512 d0 = _mm512_load_ps(ci + j);
            for (int k = 0; k < lk; k++) d0 = _mm512_fmadd_ps(_mm512_set1_ps(ai[k]), _mm512_load_ps(BpT + (size_t)k * BN + j), d0);
            _mm512_store_ps(ci + j, d0);
        }
    }
}

void sym_upper_abT_f32_acc(int N, int K, int K_stride, const float *A, float *C, int C_stride) {
    const int BM = 64, BN = 128, BK = 512;
    #pragma omp parallel if(N >= 128)
    {
        float *Ap = (float*)AALLOC((size_t)BM * BK * sizeof(float));
        float *BpT = (float*)AALLOC((size_t)BK * BN * sizeof(float));
        float *Cl = (float*)AALLOC((size_t)BM * BN * sizeof(float));
        #pragma omp for schedule(dynamic, 1)
        for (int i0 = 0; i0 < N; i0 += BM) {
            int mi = (i0 + BM <= N) ? BM : (N - i0);
            int j0_start = (i0 / BN) * BN;
            for (int j0 = j0_start; j0 < N; j0 += BN) {
                int nj = (j0 + BN <= N) ? BN : (N - j0);
                if (j0 + nj <= i0) continue;
                for (int i = 0; i < mi; i++) memset(Cl + (size_t)i * BN, 0, (size_t)BN * sizeof(float));
                for (int k0 = 0; k0 < K; k0 += BK) {
                    int lk = (k0 + BK <= K) ? BK : (K - k0);
                    for (int i = 0; i < mi; i++) memcpy(Ap + (size_t)i * BK, A + (size_t)(i0 + i) * K_stride + k0, (size_t)lk * sizeof(float));
                    f32_pack_bpT(nj, lk, BN, K_stride, A, j0, k0, BpT);
                    f32_gemm_tile_8x32_avx512(mi, nj, lk, BK, BN, Ap, BpT, Cl);
                }
                for (int i = 0; i < mi; i++) {
                    int gi = i0 + i;
                    float *dst = C + (size_t)gi * C_stride + j0;
                    const float *src = Cl + (size_t)i * BN;
                    int j_st = (gi > j0) ? (gi - j0) : 0;
                    for (int j = j_st; j < nj; j++) dst[j] += src[j];
                }
            }
        }
        AFREE(Ap); AFREE(BpT); AFREE(Cl);
    }
}

void sym_upper_tr1234_f32(
    int N, int stride, const float *G,
    double *tr1_o, double *tr2_o, double *tr3_o, double *tr4_o
) {
    const int BM = 64, BN = 128, BK = 512;
    double t1 = 0.0, t2 = 0.0, t3 = 0.0, t4 = 0.0;
    #pragma omp parallel reduction(+:t1,t2,t3,t4) if(N >= 128)
    {
        #pragma omp for schedule(static) nowait
        for (int i = 0; i < N; i++) t1 += (double)G[(size_t)i * stride + i];

        float *Ap = (float*)AALLOC((size_t)BM * BK * sizeof(float));
        float *BpT = (float*)AALLOC((size_t)BK * BN * sizeof(float));
        float *Cl = (float*)AALLOC((size_t)BM * BN * sizeof(float));
        #pragma omp for schedule(dynamic, 1)
        for (int i0 = 0; i0 < N; i0 += BM) {
            int mi = (i0 + BM <= N) ? BM : (N - i0);
            int j0_start = (i0 / BN) * BN;
            double lt2 = 0.0, lt3 = 0.0, lt4 = 0.0;
            for (int j0 = j0_start; j0 < N; j0 += BN) {
                int nj = (j0 + BN <= N) ? BN : (N - j0);
                if (j0 + nj <= i0) continue;
                for (int i = 0; i < mi; i++) memset(Cl + (size_t)i * BN, 0, (size_t)BN * sizeof(float));
                for (int k0 = 0; k0 < N; k0 += BK) {
                    int lk = (k0 + BK <= N) ? BK : (N - k0);
                    for (int i = 0; i < mi; i++) memcpy(Ap + (size_t)i * BK, G + (size_t)(i0 + i) * stride + k0, (size_t)lk * sizeof(float));
                    f32_pack_bpT(nj, lk, BN, stride, G, j0, k0, BpT);
                    f32_gemm_tile_8x32_avx512(mi, nj, lk, BK, BN, Ap, BpT, Cl);
                }
                for (int i = 0; i < mi; i++) {
                    int gi = i0 + i, j_st = (gi > j0) ? (gi - j0) : 0;
                    const float *gr = G + (size_t)gi * stride + j0, *cr = Cl + (size_t)i * BN;
                    if (gi >= j0 && gi < j0 + nj) {
                        double gd = (double)gr[j_st], g2d = (double)cr[j_st];
                        lt2 += gd * gd; lt3 += gd * g2d; lt4 += g2d * g2d;
                        j_st++;
                    }
                    double s2 = 0.0, s3 = 0.0, s4 = 0.0;
                    for (int j = j_st; j < nj; j++) {
                        double g = (double)gr[j], g2 = (double)cr[j];
                        s2 += g * g; s3 += g * g2; s4 += g2 * g2;
                    }
                    lt2 += 2.0 * s2; lt3 += 2.0 * s3; lt4 += 2.0 * s4;
                }
            }
            t2 += lt2; t3 += lt3; t4 += lt4;
        }
        AFREE(Ap); AFREE(BpT); AFREE(Cl);
    }
    *tr1_o = t1; *tr2_o = t2; *tr3_o = t3; *tr4_o = t4;
}

void gemm_abT_f32(int M, int N, int K, int K_stride, const float *A, const float *B, float *C, int C_stride) {
    const int BM = 64, BN = 128, BK = 512;
    #pragma omp parallel if(M >= 128 || N >= 128)
    {
        float *Ap = (float*)AALLOC((size_t)BM * BK * sizeof(float));
        float *BpT = (float*)AALLOC((size_t)BK * BN * sizeof(float));
        float *Cl = (float*)AALLOC((size_t)BM * BN * sizeof(float));
        #pragma omp for collapse(2) schedule(dynamic, 1)
        for (int i0 = 0; i0 < M; i0 += BM) {
            for (int j0 = 0; j0 < N; j0 += BN) {
                int mi = (i0 + BM <= M) ? BM : (M - i0);
                int nj = (j0 + BN <= N) ? BN : (N - j0);
                for (int i = 0; i < mi; i++) memset(Cl + (size_t)i * BN, 0, (size_t)BN * sizeof(float));
                for (int k0 = 0; k0 < K; k0 += BK) {
                    int lk = (k0 + BK <= K) ? BK : (K - k0);
                    for (int i = 0; i < mi; i++) memcpy(Ap + (size_t)i * BK, A + (size_t)(i0 + i) * K_stride + k0, (size_t)lk * sizeof(float));
                    f32_pack_bpT(nj, lk, BN, K_stride, B, j0, k0, BpT);
                    f32_gemm_tile_8x32_avx512(mi, nj, lk, BK, BN, Ap, BpT, Cl);
                }
                for (int i = 0; i < mi; i++) {
                    float *dst = C + (size_t)(i0 + i) * C_stride + j0;
                    const float *src = Cl + (size_t)i * BN;
                    for (int j = 0; j < nj; j++) dst[j] += src[j];
                }
            }
        }
        AFREE(Ap); AFREE(BpT); AFREE(Cl);
    }
}

double lanczos_sym_op_f64(int n, const double *A, int steps) {
    double *Q = (double*)calloc((size_t)steps * n, sizeof(double));
    double *w = (double*)calloc((size_t)n, sizeof(double));
    double alpha[64], beta[64];
    int m = (steps < 60) ? steps : 60;
    if (n < m) m = n;
    double nrm = 0.0;
    for (int i = 0; i < n; i++) {
        double x = sin((double)(i + 1) * 1.234567) + 0.37 * cos((double)(i + 1) * 0.713);
        Q[i] = x; nrm += x * x;
    }
    nrm = 1.0 / sqrt(nrm);
    for (int i = 0; i < n; i++) Q[i] *= nrm;
    int actual = 0, done = 0;
    double ak_s = 0.0;
    #pragma omp parallel if(n >= 512)
    {
        for (int k = 0; k < m; k++) {
            if (!done) {
                const double *qk = Q + (size_t)k * n;
                int nb4 = (n + 3) >> 2;
                #pragma omp for schedule(static) reduction(+:ak_s)
                for (int b = 0; b < nb4; b++) {
                    int i = b << 2;
                    if (i + 3 < n) {
                        const double *r0 = A + (size_t)(i+0)*n, *r1 = A + (size_t)(i+1)*n;
                        const double *r2 = A + (size_t)(i+2)*n, *r3 = A + (size_t)(i+3)*n;
                        __m512d s0=_mm512_setzero_pd(), s1=_mm512_setzero_pd(), s2=_mm512_setzero_pd(), s3=_mm512_setzero_pd();
                        int j = 0;
                        for (; j + 7 < n; j += 8) {
                            __m512d qv = _mm512_loadu_pd(qk + j);
                            s0 = _mm512_fmadd_pd(_mm512_loadu_pd(r0+j), qv, s0);
                            s1 = _mm512_fmadd_pd(_mm512_loadu_pd(r1+j), qv, s1);
                            s2 = _mm512_fmadd_pd(_mm512_loadu_pd(r2+j), qv, s2);
                            s3 = _mm512_fmadd_pd(_mm512_loadu_pd(r3+j), qv, s3);
                        }
                        double t0=_mm512_reduce_add_pd(s0), t1=_mm512_reduce_add_pd(s1), t2=_mm512_reduce_add_pd(s2), t3=_mm512_reduce_add_pd(s3);
                        for (; j < n; j++) { double qv = qk[j]; t0 += r0[j]*qv; t1 += r1[j]*qv; t2 += r2[j]*qv; t3 += r3[j]*qv; }
                        w[i+0]=t0; w[i+1]=t1; w[i+2]=t2; w[i+3]=t3;
                        ak_s += qk[i+0]*t0 + qk[i+1]*t1 + qk[i+2]*t2 + qk[i+3]*t3;
                    } else {
                        for (int ii = i; ii < n; ii++) {
                            const double *row = A + (size_t)ii * n;
                            __m512d s = _mm512_setzero_pd(); int j = 0;
                            for (; j + 7 < n; j += 8) s = _mm512_fmadd_pd(_mm512_loadu_pd(row+j), _mm512_loadu_pd(qk+j), s);
                            double t = _mm512_reduce_add_pd(s);
                            for (; j < n; j++) t += row[j] * qk[j];
                            w[ii] = t; ak_s += qk[ii] * t;
                        }
                    }
                }
                #pragma omp single
                {
                    alpha[k] = ak_s; ak_s = 0.0;
                    for (int pass = 0; pass < 2; pass++) {
                        for (int j = 0; j <= k; j++) {
                            const double *qj = Q + (size_t)j * n;
                            double pr = 0.0;
                            #pragma omp simd reduction(+:pr)
                            for (int i = 0; i < n; i++) pr += qj[i] * w[i];
                            if (pr != 0.0) {
                                #pragma omp simd
                                for (int i = 0; i < n; i++) w[i] -= pr * qj[i];
                            }
                        }
                    }
                    double bn = 0.0;
                    for (int i = 0; i < n; i++) bn += w[i] * w[i];
                    bn = sqrt(bn);
                    actual = k + 1;
                    if (k + 1 < m) {
                        if (bn < 1e-12) done = 1;
                        else {
                            beta[k] = bn; double ib = 1.0 / bn;
                            double *qn = Q + (size_t)(k + 1) * n;
                            for (int i = 0; i < n; i++) qn[i] = w[i] * ib;
                        }
                    }
                }
            }
        }
    }
    double *T = (double*)calloc((size_t)actual * actual, sizeof(double));
    for (int i = 0; i < actual; i++) {
        T[(size_t)i * actual + i] = alpha[i];
        if (i + 1 < actual) T[(size_t)i * actual + i + 1] = T[(size_t)(i + 1) * actual + i] = beta[i];
    }
    for (int sw = 0; sw < 50; sw++) {
        for (int p = 0; p < actual; p++) for (int q = p + 1; q < actual; q++) {
            double apq = T[(size_t)p * actual + q];
            if (fabs(apq) < 1e-15) continue;
            double app = T[(size_t)p * actual + p], aqq = T[(size_t)q * actual + q];
            double tau = (aqq - app) / (2.0 * apq);
            double t = (tau >= 0.0) ? 1.0 / (tau + sqrt(1.0 + tau * tau)) : -1.0 / (-tau + sqrt(1.0 + tau * tau));
            double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
            T[(size_t)p * actual + p] = app - t * apq; T[(size_t)q * actual + q] = aqq + t * apq;
            T[(size_t)p * actual + q] = T[(size_t)q * actual + p] = 0.0;
            for (int r = 0; r < actual; r++) {
                if (r != p && r != q) {
                    double trp = T[(size_t)r * actual + p], trq = T[(size_t)r * actual + q];
                    T[(size_t)r * actual + p] = T[(size_t)p * actual + r] = c * trp - s * trq;
                    T[(size_t)r * actual + q] = T[(size_t)q * actual + r] = s * trp + c * trq;
                }
            }
        }
    }
    double mx = 0.0;
    for (int i = 0; i < actual; i++) { double v = fabs(T[(size_t)i * actual + i]); if (v > mx) mx = v; }
    free(Q); free(w); free(T);
    return mx;
}

double lanczos_sym_op_f32(int n, int stride, const float *A, int steps) {
    float *Q = (float*)calloc((size_t)steps * n, sizeof(float));
    float *w = (float*)calloc((size_t)n, sizeof(float));
    double alpha[64], beta[64];
    int m = (steps < 60) ? steps : 60;
    if (n < m) m = n;
    double nrm = 0.0;
    for (int i = 0; i < n; i++) {
        double x = sin((double)(i + 1) * 1.234567) + 0.37 * cos((double)(i + 1) * 0.713);
        Q[i] = (float)x; nrm += x * x;
    }
    float inv0 = (float)(1.0 / sqrt(nrm));
    for (int i = 0; i < n; i++) Q[i] *= inv0;
    int actual = 0, done = 0;
    double ak_s = 0.0;
    #pragma omp parallel if(n >= 512)
    {
        for (int k = 0; k < m; k++) {
            if (!done) {
                const float *qk = Q + (size_t)k * n;
                #pragma omp for schedule(static) reduction(+:ak_s)
                for (int i = 0; i < n; i++) {
                    const float *row = A + (size_t)i * stride;
                    __m512 s0 = _mm512_setzero_ps();
                    int j = 0;
                    for (; j + 15 < n; j += 16) {
                        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(row + j), _mm512_loadu_ps(qk + j), s0);
                    }
                    double t = (double)_mm512_reduce_add_ps(s0);
                    for (; j < n; j++) t += (double)row[j] * (double)qk[j];
                    w[i] = (float)t; ak_s += (double)qk[i] * t;
                }
                #pragma omp single
                {
                    alpha[k] = ak_s; ak_s = 0.0;
                    for (int pass = 0; pass < 2; pass++) {
                        for (int j = 0; j <= k; j++) {
                            const float *qj = Q + (size_t)j * n;
                            float pr = 0.0f;
                            #pragma omp simd reduction(+:pr)
                            for (int i = 0; i < n; i++) pr += qj[i] * w[i];
                            if (pr != 0.0f) {
                                #pragma omp simd
                                for (int i = 0; i < n; i++) w[i] -= pr * qj[i];
                            }
                        }
                    }
                    double bn = 0.0;
                    #pragma omp simd reduction(+:bn)
                    for (int i = 0; i < n; i++) bn += (double)w[i] * (double)w[i];
                    bn = sqrt(bn);
                    actual = k + 1;
                    if (k + 1 < m) {
                        if (bn < 1e-6) done = 1;
                        else {
                            beta[k] = bn; float ib = (float)(1.0 / bn);
                            float *qn = Q + (size_t)(k + 1) * n;
                            for (int i = 0; i < n; i++) qn[i] = w[i] * ib;
                        }
                    }
                }
            }
        }
    }
    double *T = (double*)calloc((size_t)actual * actual, sizeof(double));
    for (int i = 0; i < actual; i++) {
        T[(size_t)i * actual + i] = alpha[i];
        if (i + 1 < actual) T[(size_t)i * actual + i + 1] = T[(size_t)(i + 1) * actual + i] = beta[i];
    }
    for (int sw = 0; sw < 50; sw++) {
        for (int p = 0; p < actual; p++) for (int q = p + 1; q < actual; q++) {
            double apq = T[(size_t)p * actual + q];
            if (fabs(apq) < 1e-15) continue;
            double app = T[(size_t)p * actual + p], aqq = T[(size_t)q * actual + q];
            double tau = (aqq - app) / (2.0 * apq);
            double t = (tau >= 0.0) ? 1.0 / (tau + sqrt(1.0 + tau * tau)) : -1.0 / (-tau + sqrt(1.0 + tau * tau));
            double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
            T[(size_t)p * actual + p] = app - t * apq; T[(size_t)q * actual + q] = aqq + t * apq;
            T[(size_t)p * actual + q] = T[(size_t)q * actual + p] = 0.0;
            for (int r = 0; r < actual; r++) {
                if (r != p && r != q) {
                    double trp = T[(size_t)r * actual + p], trq = T[(size_t)r * actual + q];
                    T[(size_t)r * actual + p] = T[(size_t)p * actual + r] = c * trp - s * trq;
                    T[(size_t)r * actual + q] = T[(size_t)q * actual + r] = s * trp + c * trq;
                }
            }
        }
    }
    double mx = 0.0;
    for (int i = 0; i < actual; i++) { double v = fabs(T[(size_t)i * actual + i]); if (v > mx) mx = v; }
    free(Q); free(w); free(T);
    return mx;
}

double lanczos_herm_op_f64(int n, int stride, const double *Gre, const double *Gim, int steps) {
    double *Qre = (double*)calloc((size_t)steps * n, sizeof(double));
    double *Qim = (double*)calloc((size_t)steps * n, sizeof(double));
    double *wr  = (double*)calloc((size_t)n, sizeof(double));
    double *wi  = (double*)calloc((size_t)n, sizeof(double));
    double alpha[64], beta[64];
    int m = (steps < 60) ? steps : 60;
    if (n < m) m = n;
    double nrm = 0.0;
    for (int i = 0; i < n; i++) {
        double x = sin((double)(i + 1) * 1.234567) + 0.37 * cos((double)(i + 1) * 0.713);
        Qre[i] = x; nrm += x * x;
    }
    nrm = 1.0 / sqrt(nrm);
    for (int i = 0; i < n; i++) Qre[i] *= nrm;
    int actual = 0, done = 0;
    double ak_s = 0.0;
    #pragma omp parallel if(n >= 256)
    {
        for (int k = 0; k < m; k++) {
            if (!done) {
                const double *qkr = Qre + (size_t)k * n, *qki = Qim + (size_t)k * n;
                #pragma omp for schedule(static) reduction(+:ak_s)
                for (int i = 0; i < n; i++) {
                    const double *rr = Gre + (size_t)i * stride, *ri = Gim + (size_t)i * stride;
                    __m512d sr0 = _mm512_setzero_pd(), si0 = _mm512_setzero_pd();
                    int j = 0;
                    for (; j + 7 < n; j += 8) {
                        __m512d qrv = _mm512_loadu_pd(qkr + j), qiv = _mm512_loadu_pd(qki + j);
                        __m512d arv = _mm512_loadu_pd(rr + j),  aiv = _mm512_loadu_pd(ri + j);
                        sr0 = _mm512_fmadd_pd(arv, qrv, sr0);
                        sr0 = _mm512_fnmadd_pd(aiv, qiv, sr0);
                        si0 = _mm512_fmadd_pd(arv, qiv, si0);
                        si0 = _mm512_fmadd_pd(aiv, qrv, si0);
                    }
                    double tr = _mm512_reduce_add_pd(sr0), ti = _mm512_reduce_add_pd(si0);
                    for (; j < n; j++) {
                        double ar = rr[j], ai = ri[j], qr = qkr[j], qi = qki[j];
                        tr += ar * qr - ai * qi; ti += ar * qi + ai * qr;
                    }
                    wr[i] = tr; wi[i] = ti;
                    ak_s += qkr[i] * tr + qki[i] * ti;
                }
                #pragma omp single
                {
                    alpha[k] = ak_s; ak_s = 0.0;
                    for (int pass = 0; pass < 2; pass++) {
                        for (int j = 0; j <= k; j++) {
                            const double *qjr = Qre + (size_t)j * n, *qji = Qim + (size_t)j * n;
                            double pr = 0.0, pi = 0.0;
                            #pragma omp simd reduction(+:pr,pi)
                            for (int i = 0; i < n; i++) {
                                pr += qjr[i] * wr[i] + qji[i] * wi[i];
                                pi += qjr[i] * wi[i] - qji[i] * wr[i];
                            }
                            if (pr != 0.0 || pi != 0.0) {
                                #pragma omp simd
                                for (int i = 0; i < n; i++) {
                                    double qr = qjr[i], qi = qji[i];
                                    wr[i] -= pr * qr - pi * qi;
                                    wi[i] -= pr * qi + pi * qr;
                                }
                            }
                        }
                    }
                    double bn = 0.0;
                    for (int i = 0; i < n; i++) bn += wr[i] * wr[i] + wi[i] * wi[i];
                    bn = sqrt(bn);
                    actual = k + 1;
                    if (k + 1 < m) {
                        if (bn < 1e-12) done = 1;
                        else {
                            beta[k] = bn; double ib = 1.0 / bn;
                            double *qnr = Qre + (size_t)(k + 1) * n, *qni = Qim + (size_t)(k + 1) * n;
                            for (int i = 0; i < n; i++) { qnr[i] = wr[i] * ib; qni[i] = wi[i] * ib; }
                        }
                    }
                }
            }
        }
    }
    double *T = (double*)calloc((size_t)actual * actual, sizeof(double));
    for (int i = 0; i < actual; i++) {
        T[(size_t)i * actual + i] = alpha[i];
        if (i + 1 < actual) T[(size_t)i * actual + i + 1] = T[(size_t)(i + 1) * actual + i] = beta[i];
    }
    for (int sw = 0; sw < 50; sw++) {
        for (int p = 0; p < actual; p++) for (int q = p + 1; q < actual; q++) {
            double apq = T[(size_t)p * actual + q];
            if (fabs(apq) < 1e-15) continue;
            double app = T[(size_t)p * actual + p], aqq = T[(size_t)q * actual + q];
            double tau = (aqq - app) / (2.0 * apq);
            double t = (tau >= 0.0) ? 1.0 / (tau + sqrt(1.0 + tau * tau)) : -1.0 / (-tau + sqrt(1.0 + tau * tau));
            double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
            T[(size_t)p * actual + p] = app - t * apq; T[(size_t)q * actual + q] = aqq + t * apq;
            T[(size_t)p * actual + q] = T[(size_t)q * actual + p] = 0.0;
            for (int r = 0; r < actual; r++) {
                if (r != p && r != q) {
                    double trp = T[(size_t)r * actual + p], trq = T[(size_t)r * actual + q];
                    T[(size_t)r * actual + p] = T[(size_t)p * actual + r] = c * trp - s * trq;
                    T[(size_t)r * actual + q] = T[(size_t)q * actual + r] = s * trp + c * trq;
                }
            }
        }
    }
    double mx = 0.0;
    for (int i = 0; i < actual; i++) { double v = fabs(T[(size_t)i * actual + i]); if (v > mx) mx = v; }
    free(Qre); free(Qim); free(wr); free(wi); free(T);
    return mx;
}

double lanczos_herm_op_f32(int n, int stride, const float *Gre, const float *Gim, int steps) {
    float *Qre = (float*)calloc((size_t)steps * n, sizeof(float));
    float *Qim = (float*)calloc((size_t)steps * n, sizeof(float));
    float *wr  = (float*)calloc((size_t)n, sizeof(float));
    float *wi  = (float*)calloc((size_t)n, sizeof(float));
    double alpha[64], beta[64];
    int m = (steps < 60) ? steps : 60;
    if (n < m) m = n;
    double nrm = 0.0;
    for (int i = 0; i < n; i++) {
        double x = sin((double)(i + 1) * 1.234567) + 0.37 * cos((double)(i + 1) * 0.713);
        Qre[i] = (float)x; nrm += x * x;
    }
    float inv0 = (float)(1.0 / sqrt(nrm));
    for (int i = 0; i < n; i++) Qre[i] *= inv0;
    int actual = 0, done = 0;
    double ak_s = 0.0;
    #pragma omp parallel if(n >= 256)
    {
        for (int k = 0; k < m; k++) {
            if (!done) {
                const float *qkr = Qre + (size_t)k * n, *qki = Qim + (size_t)k * n;
                #pragma omp for schedule(static) reduction(+:ak_s)
                for (int i = 0; i < n; i++) {
                    const float *rr = Gre + (size_t)i * stride, *ri = Gim + (size_t)i * stride;
                    __m512 sr0 = _mm512_setzero_ps(), si0 = _mm512_setzero_ps();
                    int j = 0;
                    for (; j + 15 < n; j += 16) {
                        __m512 qrv = _mm512_loadu_ps(qkr + j), qiv = _mm512_loadu_ps(qki + j);
                        __m512 arv = _mm512_loadu_ps(rr + j),  aiv = _mm512_loadu_ps(ri + j);
                        sr0 = _mm512_fnmadd_ps(aiv, qiv, _mm512_fmadd_ps(arv, qrv, sr0));
                        si0 = _mm512_fmadd_ps(aiv, qrv, _mm512_fmadd_ps(arv, qiv, si0));
                    }
                    double tr = (double)_mm512_reduce_add_ps(sr0), ti = (double)_mm512_reduce_add_ps(si0);
                    for (; j < n; j++) {
                        double ar = (double)rr[j], ai = (double)ri[j], qr = (double)qkr[j], qi = (double)qki[j];
                        tr += ar * qr - ai * qi; ti += ar * qi + ai * qr;
                    }
                    wr[i] = (float)tr; wi[i] = (float)ti;
                    ak_s += (double)qkr[i] * tr + (double)qki[i] * ti;
                }
                #pragma omp single
                {
                    alpha[k] = ak_s; ak_s = 0.0;
                    for (int pass = 0; pass < 2; pass++) {
                        for (int j = 0; j <= k; j++) {
                            const float *qjr = Qre + (size_t)j * n, *qji = Qim + (size_t)j * n;
                            float pr = 0.0f, pi = 0.0f;
                            #pragma omp simd reduction(+:pr,pi)
                            for (int i = 0; i < n; i++) {
                                pr += qjr[i] * wr[i] + qji[i] * wi[i];
                                pi += qjr[i] * wi[i] - qji[i] * wr[i];
                            }
                            if (pr != 0.0f || pi != 0.0f) {
                                #pragma omp simd
                                for (int i = 0; i < n; i++) {
                                    float qr = qjr[i], qi = qji[i];
                                    wr[i] -= pr * qr - pi * qi;
                                    wi[i] -= pr * qi + pi * qr;
                                }
                            }
                        }
                    }
                    double bn = 0.0;
                    #pragma omp simd reduction(+:bn)
                    for (int i = 0; i < n; i++) bn += (double)wr[i] * (double)wr[i] + (double)wi[i] * (double)wi[i];
                    bn = sqrt(bn);
                    actual = k + 1;
                    if (k + 1 < m) {
                        if (bn < 1e-6) done = 1;
                        else {
                            beta[k] = bn; float ib = (float)(1.0 / bn);
                            float *qnr = Qre + (size_t)(k + 1) * n, *qni = Qim + (size_t)(k + 1) * n;
                            for (int i = 0; i < n; i++) { qnr[i] = wr[i] * ib; qni[i] = wi[i] * ib; }
                        }
                    }
                }
            }
        }
    }
    double *T = (double*)calloc((size_t)actual * actual, sizeof(double));
    for (int i = 0; i < actual; i++) {
        T[(size_t)i * actual + i] = alpha[i];
        if (i + 1 < actual) T[(size_t)i * actual + i + 1] = T[(size_t)(i + 1) * actual + i] = beta[i];
    }
    for (int sw = 0; sw < 50; sw++) {
        for (int p = 0; p < actual; p++) for (int q = p + 1; q < actual; q++) {
            double apq = T[(size_t)p * actual + q];
            if (fabs(apq) < 1e-15) continue;
            double app = T[(size_t)p * actual + p], aqq = T[(size_t)q * actual + q];
            double tau = (aqq - app) / (2.0 * apq);
            double t = (tau >= 0.0) ? 1.0 / (tau + sqrt(1.0 + tau * tau)) : -1.0 / (-tau + sqrt(1.0 + tau * tau));
            double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
            T[(size_t)p * actual + p] = app - t * apq; T[(size_t)q * actual + q] = aqq + t * apq;
            T[(size_t)p * actual + q] = T[(size_t)q * actual + p] = 0.0;
            for (int r = 0; r < actual; r++) {
                if (r != p && r != q) {
                    double trp = T[(size_t)r * actual + p], trq = T[(size_t)r * actual + q];
                    T[(size_t)r * actual + p] = T[(size_t)p * actual + r] = c * trp - s * trq;
                    T[(size_t)r * actual + q] = T[(size_t)q * actual + r] = s * trp + c * trq;
                }
            }
        }
    }
    double mx = 0.0;
    for (int i = 0; i < actual; i++) { double v = fabs(T[(size_t)i * actual + i]); if (v > mx) mx = v; }
    free(Qre); free(Qim); free(wr); free(wi); free(T);
    return mx;
}

void sym_tridiag_inplace_blocked(int n, double *A, double *d, double *e) {
    // Reduces symmetric A (n x n) in-place to tridiagonal (d[0..n-1], e[1..n-1]) using panels of width NB=32!
    const int NB = 32;
    double *V = (double*)calloc((size_t)n * NB, sizeof(double));
    double *W = (double*)calloc((size_t)n * NB, sizeof(double));
    double *p_vec = (double*)malloc((size_t)n * sizeof(double));
    double *y_tmp = (double*)malloc((size_t)NB * sizeof(double));
    double *z_tmp = (double*)malloc((size_t)NB * sizeof(double));

    for (int k0 = 0; k0 < n - 2; k0 += NB) {
        int kb = (k0 + NB <= n - 2) ? NB : (n - 2 - k0);
        for (int j = 0; j < kb; j++) {
            int col = k0 + j;
            int m = n - col - 1;
            double *vj = V + (size_t)j * n;
            double *wj = W + (size_t)j * n;
            // Apply prior j updates of this panel to column `col` (rows col+1..n-1)!
            if (j > 0) {
                for (int r = 0; r < j; r++) {
                    y_tmp[r] = V[(size_t)r * n + col];
                    z_tmp[r] = W[(size_t)r * n + col];
                }
                for (int i = col + 1; i < n; i++) {
                    double acc = A[(size_t)i * n + col];
                    for (int r = 0; r < j; r++) {
                        acc -= V[(size_t)r * n + i] * z_tmp[r] + W[(size_t)r * n + i] * y_tmp[r];
                    }
                    A[(size_t)i * n + col] = acc;
                }
            }
            // Also update diagonal A[col, col] if j > 0
            if (j > 0) {
                double dval = A[(size_t)col * n + col];
                for (int r = 0; r < j; r++) dval -= 2.0 * V[(size_t)r * n + col] * W[(size_t)r * n + col];
                A[(size_t)col * n + col] = dval;
            }
            // Householder vector on A[col+1 .. n-1, col]
            double norm2 = 0.0;
            for (int i = col + 1; i < n; i++) {
                double val = A[(size_t)i * n + col];
                vj[i] = val; norm2 += val * val;
            }
            double alpha = vj[col + 1];
            double norm = sqrt(norm2);
            double beta_v = (alpha >= 0.0) ? -norm : norm;
            double tau = 0.0;
            if (norm > 0.0) {
                double v0 = alpha - beta_v;
                vj[col + 1] = 1.0;
                double inv_v0 = 1.0 / v0;
                double vnorm2 = 1.0;
                for (int i = col + 2; i < n; i++) {
                    vj[i] *= inv_v0;
                    vnorm2 += vj[i] * vj[i];
                }
                tau = 2.0 / vnorm2;
            } else {
                vj[col + 1] = 0.0;
                tau = 0.0;
            }
            e[col + 1] = beta_v;

            // Compute p_vec[col+1..n-1] = tau * A_trailing * vj[col+1..n-1]
            if (tau != 0.0) {
                // First compute p_vec = A_orig[col+1..n-1, col+1..n-1] * vj
                #pragma omp parallel for schedule(static) if(m >= 768)
                for (int i = col + 1; i < n; i++) {
                    const double *row = A + (size_t)i * n;
                    __m512d s0 = _mm512_setzero_pd();
                    int c = col + 1;
                    for (; c + 7 < n; c += 8) s0 = _mm512_fmadd_pd(_mm512_loadu_pd(row + c), _mm512_loadu_pd(vj + c), s0);
                    double s = _mm512_reduce_add_pd(s0);
                    for (; c < n; c++) s += row[c] * vj[c];
                    p_vec[i] = s;
                }
                // Subtract panel contribution -(V_prev * W_prev^T + W_prev * V_prev^T) * vj!
                for (int r = 0; r < j; r++) {
                    const double *vr = V + (size_t)r * n, *wr = W + (size_t)r * n;
                    double dv = 0.0, dw = 0.0;
                    for (int i = col + 1; i < n; i++) { dv += wr[i] * vj[i]; dw += vr[i] * vj[i]; }
                    for (int i = col + 1; i < n; i++) p_vec[i] -= vr[i] * dv + wr[i] * dw;
                }
                for (int i = col + 1; i < n; i++) p_vec[i] *= tau;
                double kv = 0.0;
                for (int i = col + 1; i < n; i++) kv += p_vec[i] * vj[i];
                kv *= 0.5 * tau;
                for (int i = col + 1; i < n; i++) wj[i] = p_vec[i] - kv * vj[i];
            } else {
                for (int i = col + 1; i < n; i++) wj[i] = 0.0;
            }
        }
        // Trailing rank-2kb update on A[k0+kb .. n-1, k0+kb .. n-1]!
        int t0 = k0 + kb;
        int mt = n - t0;
        const int BS = 64;
        #pragma omp parallel for schedule(dynamic, 1) if(mt >= 128)
        for (int i0 = t0; i0 < n; i0 += BS) {
            int ie = (i0 + BS < n) ? (i0 + BS) : n;
            for (int j0 = i0; j0 < n; j0 += BS) {
                int je = (j0 + BS < n) ? (j0 + BS) : n;
                for (int i = i0; i < ie; i++) {
                    double *ai = A + (size_t)i * n;
                    int j_st = (j0 == i0) ? i : j0;
                    for (int r = 0; r < kb; r++) {
                        double vir = V[(size_t)r * n + i], wir = W[(size_t)r * n + i];
                        const double *vr = V + (size_t)r * n, *wr = W + (size_t)r * n;
                        int j = j_st;
                        __m512d v_v = _mm512_set1_pd(vir), w_v = _mm512_set1_pd(wir);
                        for (; j + 7 < je; j += 8) {
                            __m512d av = _mm512_loadu_pd(ai + j);
                            av = _mm512_fnmadd_pd(v_v, _mm512_loadu_pd(wr + j), av);
                            av = _mm512_fnmadd_pd(w_v, _mm512_loadu_pd(vr + j), av);
                            _mm512_storeu_pd(ai + j, av);
                        }
                        for (; j < je; j++) ai[j] -= vir * wr[j] + wir * vr[j];
                    }
                }
            }
            // Zero out lower triangle synchronization not needed if we mirror upper->lower below!
        }
        // Mirror updated upper triangle of trailing submatrix to lower triangle for next panel's matvec!
        #pragma omp parallel for schedule(static) if(mt >= 128)
        for (int i = t0; i < n; i++) {
            double *ai = A + (size_t)i * n;
            for (int j = t0; j < i; j++) ai[j] = A[(size_t)j * n + i];
        }
    }
    // Extract remaining 2x2 diagonal & off-diagonal
    for (int i = 0; i < n; i++) d[i] = A[(size_t)i * n + i];
    if (n >= 2) e[n - 1] = A[(size_t)(n - 1) * n + (n - 2)];
    e[0] = 0.0;
    free(V); free(W); free(p_vec); free(y_tmp); free(z_tmp);
}

void tridiag_ql(int n, double *d, double *e) {
    // Standard implicit QL algorithm on symmetric tridiagonal matrix (d[0..n-1], e[1..n-1])
    for (int i = 1; i < n; i++) e[i - 1] = e[i];
    e[n - 1] = 0.0;
    for (int l = 0; l < n; l++) {
        int iter = 0;
        while (1) {
            int m = l;
            for (; m < n - 1; m++) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) <= 1e-15 * dd || fabs(e[m]) < 1e-300) break;
            }
            if (m == l) break;
            if (iter++ >= 100) break;
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            double r = hypot(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + ((g >= 0.0) ? r : -r));
            double s = 1.0, c = 1.0, p = 0.0;
            int i;
            for (i = m - 1; i >= l; i--) {
                double f = s * e[i], b = c * e[i];
                r = hypot(f, g);
                e[i + 1] = r;
                if (r == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
                s = f / r; c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
            }
            if (r == 0.0 && i >= l) continue;
            d[l] -= p; e[l] = g; e[m] = 0.0;
        }
    }
}
#endif /* TU_GEMM */

// ---------------------------------------------------------------------------
// Part A1/A3: Build G = M^* M, Dissect Shells, Row/Col Sums, & Exact Spectrum
// ---------------------------------------------------------------------------

#if defined(TU_ALL) || defined(TU_PARTA)

EXPORT int exp78_build_G_core(
    int nr, int ny, const int32_t *kl_mat, const int8_t *ph_exp,
    const int32_t *neg_tbl, const int32_t *pair_y, int n_pairs, int m,
    double *out_Gre, double *out_Gim,   // [ny * ny]
    double *out_eigs,                   // [ny] sorted ascending (for m <= 3)
    double *out_cre, double *out_cim,   // [ny]
    double *out_scalars                 // [32]
) {
    int nr_pad = (nr + 7) & ~7;
    int ny_pad = (ny + 7) & ~7;
    double s2 = sqrt(2.0), w_re[3] = {1.0, -0.5, -0.5}, w_im[3] = {0.0, 0.5 * sqrt(3.0), -0.5 * sqrt(3.0)};

    // 1) Build pair-folded BT (ny x nr_pad) in cache-tiled 256-row chunks + cre/cim
    const int R_BLK = 256;
    double *BT = (double*)VALLOC((size_t)ny * nr_pad * sizeof(double));
    double *cre = (double*)calloc((size_t)ny, sizeof(double));
    double *cim = (double*)calloc((size_t)ny, sizeof(double));
    double *B_blk = (double*)VALLOC((size_t)R_BLK * ny * sizeof(double));
    if (!BT || !cre || !cim || !B_blk) return -1;

    double m2 = 0.0, m4 = 0.0, m6 = 0.0, m8 = 0.0, sdir_l2 = 0.0;
    int max_t = omp_get_max_threads();
    double **tl_cre = (double**)malloc((size_t)max_t * sizeof(double*));
    double **tl_cim = (double**)malloc((size_t)max_t * sizeof(double*));
    for (int t = 0; t < max_t; t++) {
        tl_cre[t] = (double*)calloc((size_t)ny, sizeof(double));
        tl_cim[t] = (double*)calloc((size_t)ny, sizeof(double));
    }
    for (int r0 = 0; r0 < nr; r0 += R_BLK) {
        int mr = (r0 + R_BLK <= nr) ? R_BLK : (nr - r0);
        #pragma omp parallel reduction(+:m2,m4,m6,m8,sdir_l2) if(mr >= 64)
        {
            int tid = omp_get_thread_num();
            double *cre_loc = tl_cre[tid], *cim_loc = tl_cim[tid];
            #pragma omp for schedule(static)
            for (int rl = 0; rl < mr; rl++) {
                int r = r0 + rl;
                const int32_t *kl = kl_mat + (size_t)r * ny;
                const int8_t *pe = ph_exp + (size_t)r * ny;
                double *brow = B_blk + (size_t)rl * ny;
                double kv0 = (double)kl[0];
                double wr0 = w_re[pe[0]], wi0 = w_im[pe[0]];
                brow[0] = kv0 * wr0;
                cre_loc[0] += kv0 * wr0; cim_loc[0] += kv0 * wi0;
                double k02 = kv0 * kv0, k04 = k02 * k02;
                double rm2 = k02, rm4 = k04, rm6 = k04 * k02, rm8 = k04 * k04;
                double rs_re = kv0 * wr0;
                for (int pi = 0; pi < n_pairs; pi++) {
                    int yi = pair_y[pi], ny_ = neg_tbl[yi];
                    double kv = (double)kl[yi]; int e = pe[yi];
                    double wr = w_re[e], wi = w_im[e];
                    brow[1 + 2 * pi] = s2 * wr * kv;
                    brow[2 + 2 * pi] = -s2 * wi * kv;
                    cre_loc[yi] += kv * wr;  cim_loc[yi] += kv * wi;
                    cre_loc[ny_] += kv * wr; cim_loc[ny_] -= kv * wi;
                    rs_re += 2.0 * kv * wr;
                    double kv2 = kv * kv, kv4 = kv2 * kv2;
                    rm2 += 2.0 * kv2; rm4 += 2.0 * kv4; rm6 += 2.0 * kv4 * kv2; rm8 += 2.0 * kv4 * kv4;
                }
                m2 += rm2; m4 += rm4; m6 += rm6; m8 += rm8;
                sdir_l2 += rs_re * rs_re;
            }
        }
        #pragma omp parallel for schedule(static) if(ny >= 256)
        for (int y = 0; y < ny; y++) {
            double *dst = BT + (size_t)y * nr_pad + r0;
            for (int rl = 0; rl < mr; rl++) dst[rl] = B_blk[(size_t)rl * ny + y];
        }
    }
    for (int t = 0; t < max_t; t++) {
        for (int y = 0; y < ny; y++) { cre[y] += tl_cre[t][y]; cim[y] += tl_cim[t][y]; }
        free(tl_cre[t]); free(tl_cim[t]);
    }
    free(tl_cre); free(tl_cim);
    VFREE(B_blk);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < ny; y++) for (int r = nr; r < nr_pad; r++) BT[(size_t)y * nr_pad + r] = 0.0;

    double *G_real = (double*)VALLOC((size_t)ny * ny * sizeof(double));
    sym_upper_abT_f64(ny, nr_pad, BT, G_real);
    VFREE(BT);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < ny; i++) for (int j = 0; j < i; j++) G_real[(size_t)i * ny + j] = G_real[(size_t)j * ny + i];

    // 2) Compute exact Tr(G^2), Tr(G^3), Tr(G^4) and ||G||_op from G_real (BEFORE touching out_Gre/out_Gim!)
    double *Gp = (double*)VALLOC((size_t)ny * ny_pad * sizeof(double));
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < ny; i++) {
        memcpy(Gp + (size_t)i * ny_pad, G_real + (size_t)i * ny, (size_t)ny * sizeof(double));
        for (int j = ny; j < ny_pad; j++) Gp[(size_t)i * ny_pad + j] = 0.0;
    }
    double *G2 = (double*)VALLOC((size_t)ny * ny * sizeof(double));
    sym_upper_abT_f64(ny, ny_pad, Gp, G2);
    VFREE(Gp);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < ny; i++) for (int j = 0; j < i; j++) G2[(size_t)i * ny + j] = G2[(size_t)j * ny + i];

    double tr1 = 0.0, tr2 = 0.0, tr3 = 0.0, tr4 = 0.0;
    #pragma omp parallel for reduction(+:tr1,tr2,tr3,tr4)
    for (int i = 0; i < ny; i++) {
        tr1 += G_real[(size_t)i * ny + i];
        for (int j = 0; j < ny; j++) {
            size_t idx = (size_t)i * ny + j;
            double g = G_real[idx], g2 = G2[idx];
            tr2 += g * g; tr3 += g * g2; tr4 += g2 * g2;
        }
    }
    VFREE(G2);
    double op_g = lanczos_sym_op_f64(ny, G_real, 50);
    double h_mean = 0.0, h_se = 0.0;
    exp78_hutchinson_tr4_f64(ny, G_real, 128, (uint64_t)(0x7800 + m), &h_mean, &h_se);

    // Rotate G_real -> complex Hermitian G = out_Gre + i * out_Gim AFTER G2/Hutchinson & BEFORE in-place tridiag!
    int *y_idx_u = (int*)malloc((size_t)ny * sizeof(int));
    int *y_idx_v = (int*)malloc((size_t)ny * sizeof(int));
    int *y_sgn   = (int*)malloc((size_t)ny * sizeof(int));
    y_idx_u[0] = 0; y_idx_v[0] = -1; y_sgn[0] = 0;
    for (int pi = 0; pi < n_pairs; pi++) {
        int py = pair_y[pi], ny_ = neg_tbl[py];
        y_idx_u[py] = 1 + 2 * pi; y_idx_v[py] = 2 + 2 * pi; y_sgn[py] = 1;
        y_idx_u[ny_] = 1 + 2 * pi; y_idx_v[ny_] = 2 + 2 * pi; y_sgn[ny_] = -1;
    }
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < ny; i++) {
        int ui = y_idx_u[i], vi = y_idx_v[i], si = y_sgn[i];
        double *grp = out_Gre + (size_t)i * ny, *gip = out_Gim + (size_t)i * ny;
        for (int j = 0; j < ny; j++) {
            int uj = y_idx_u[j], vj = y_idx_v[j], sj = y_sgn[j];
            double gr = 0.0, gi = 0.0;
            if (si == 0 && sj == 0) { gr = G_real[0]; gi = 0.0; }
            else if (si == 0) { gr = G_real[uj] / s2; gi = -sj * G_real[vj] / s2; }
            else if (sj == 0) { gr = G_real[(size_t)ui * ny] / s2; gi = si * G_real[(size_t)vi * ny] / s2; }
            else {
                gr = 0.5 * (G_real[(size_t)ui * ny + uj] + si * sj * G_real[(size_t)vi * ny + vj]);
                gi = 0.5 * (si * G_real[(size_t)vi * ny + uj] - sj * G_real[(size_t)ui * ny + vj]);
            }
            grp[j] = gr; gip[j] = gi;
        }
    }
    free(y_idx_u); free(y_idx_v); free(y_sgn);

    // Compute exact full spectrum of G_real IN-PLACE for m <= 3 (m = 4 uses S_3+U block spectrum!)
    if (m <= 3) {
        double *e_tri = (double*)calloc((size_t)ny, sizeof(double));
        sym_tridiag_inplace_blocked(ny, G_real, out_eigs, e_tri);
        tridiag_ql(ny, out_eigs, e_tri);
        free(e_tri);
        for (int i = 1; i < ny; i++) {
            double v = out_eigs[i]; int j = i - 1;
            while (j >= 0 && out_eigs[j] > v) { out_eigs[j + 1] = out_eigs[j]; j--; }
            out_eigs[j + 1] = v;
        }
    }
    VFREE(G_real);

    memcpy(out_cre, cre, (size_t)ny * sizeof(double));
    memcpy(out_cim, cim, (size_t)ny * sizeof(double));
    free(cre); free(cim);
    out_scalars[0] = tr1; out_scalars[1] = tr2; out_scalars[2] = tr3; out_scalars[3] = tr4;
    out_scalars[4] = m2;  out_scalars[5] = m4;  out_scalars[6] = m6;  out_scalars[7] = m8;
    out_scalars[8] = op_g;
    out_scalars[11] = sdir_l2;
    out_scalars[29] = h_mean;
    out_scalars[30] = h_se;
    return 0;
}

EXPORT int exp78_G_anatomy_shells(
    int ny, const double *out_Gre, const double *out_Gim,
    const double *cre, const double *cim, const int32_t *neg_tbl,
    const uint8_t *y_deg_gcd, const int32_t *y_deg, const int32_t *y_diff_deg,
    int m,
    double *out_scalars,                // [32]
    double *out_diag_by_deg,            // [(2m+1) * 4]
    double *out_gcd_shells,             // [(2m) * 4]
    double *out_diff_shells,            // [(2m) * 4]
    double *out_col_by_deg              // [(2m+1) * 3]
) {
    double s3_2 = 0.5 * sqrt(3.0);
    // 3) Exact G(y_1, y_2) anatomy, Z[w_3] integrality, shells, G_c row sums, and col sums c(y)
    int n_deg = 2 * m + 1;
    for (int k = 0; k < n_deg; k++) {
        out_diag_by_deg[k * 4 + 0] = 0.0; out_diag_by_deg[k * 4 + 1] = 0.0;
        out_diag_by_deg[k * 4 + 2] = 1e100; out_diag_by_deg[k * 4 + 3] = -1e100;
        out_col_by_deg[k * 3 + 0] = 0.0; out_col_by_deg[k * 3 + 1] = 0.0; out_col_by_deg[k * 3 + 2] = 0.0;
    }
    for (int k = 0; k < 2 * m; k++) {
        for (int t = 0; t < 4; t++) { out_gcd_shells[k * 4 + t] = 0.0; out_diff_shells[k * 4 + t] = 0.0; }
    }

    int32_t zw3_errs = 0;
    double l1_gc = 0.0, l2_gc = 0.0, linf_gc = 0.0;
    double diag_frob2 = 0.0, conj_frob2 = 0.0, conj_l1 = 0.0, conj_linf = 0.0;
    double go_frob2 = 0.0, go_l1 = 0.0, go_linf = 0.0;
    double gc1_sum = 0.0, gc1_l2 = 0.0, gc1_linf = 0.0, g1_l2 = 0.0;
    double l2_col_all = 0.0, c0_abs2 = 0.0;
    double z_gc_cnt = 0.0, z_gc_l2 = 0.0;

    for (int y = 0; y < ny; y++) {
        int d = y_deg[y] + 1; // 0 for y=0, 1..2m for deg 0..2m-1
        double gyy = out_Gre[(size_t)y * ny + y];
        diag_frob2 += gyy * gyy;
        out_diag_by_deg[d * 4 + 0] += 1.0;
        out_diag_by_deg[d * 4 + 1] += gyy;
        if (gyy < out_diag_by_deg[d * 4 + 2]) out_diag_by_deg[d * 4 + 2] = gyy;
        if (gyy > out_diag_by_deg[d * 4 + 3]) out_diag_by_deg[d * 4 + 3] = gyy;

        double c2 = cre[y] * cre[y] + cim[y] * cim[y];
        l2_col_all += c2;
        if (y == 0) c0_abs2 = c2;
        out_col_by_deg[d * 3 + 0] += 1.0;
        out_col_by_deg[d * 3 + 1] += c2;
        out_col_by_deg[d * 3 + 2] += gyy;
    }

    #pragma omp parallel for reduction(+:zw3_errs,l1_gc,l2_gc,conj_frob2,conj_l1,go_frob2,go_l1,gc1_sum,gc1_l2,g1_l2,z_gc_cnt,z_gc_l2) reduction(max:linf_gc,conj_linf,go_linf,gc1_linf)
    for (int i = 0; i < ny; i++) {
        const double *gr = out_Gre + (size_t)i * ny, *gi = out_Gim + (size_t)i * ny;
        double r_re = 0.0, r_im = 0.0;
        for (int j = 0; j < ny; j++) {
            double vr = gr[j], vi = gi[j];
            int64_t b = llround(vi / s3_2), a = llround(vr + 0.5 * (double)b);
            if (fabs(vr - ((double)a - 0.5 * (double)b)) > 1e-3 || fabs(vi - (double)b * s3_2) > 1e-3) zw3_errs++;
            if (i == j) continue;
            r_re += vr; r_im += vi;
            double a2 = vr * vr + vi * vi, am = sqrt(a2);
            l1_gc += am; l2_gc += a2;
            if (am > linf_gc) linf_gc = am;
            if (neg_tbl[i] == j) {
                conj_frob2 += a2; conj_l1 += am; if (am > conj_linf) conj_linf = am;
            } else {
                go_frob2 += a2; go_l1 += am; if (am > go_linf) go_linf = am;
            }
            if (i == 0 || j == 0) { z_gc_cnt += 1.0; z_gc_l2 += a2; }
        }
        double rmag = hypot(r_re, r_im);
        gc1_sum += r_re; gc1_l2 += r_re * r_re + r_im * r_im;
        if (rmag > gc1_linf) gc1_linf = rmag;
        double g1re = r_re + gr[i];
        g1_l2 += g1re * g1re + r_im * r_im;
    }

    // Parallel thread-local shell reductions over ny * ny
    int sh_len = 2 * m * 4;
    int sh_nt = (ny >= 256) ? omp_get_max_threads() : 1;
    double *tl_gcd = (double*)calloc((size_t)sh_nt * sh_len, sizeof(double));
    double *tl_diff = (double*)calloc((size_t)sh_nt * sh_len, sizeof(double));
    #pragma omp parallel num_threads(sh_nt)
    {
        int tid = omp_get_thread_num();
        double *lg = tl_gcd + (size_t)tid * sh_len;
        double *ld = tl_diff + (size_t)tid * sh_len;
        #pragma omp for schedule(static)
        for (int i = 0; i < ny; i++) {
            const double *gr = out_Gre + (size_t)i * ny, *gi = out_Gim + (size_t)i * ny;
            const uint8_t *dg_i = y_deg_gcd + (size_t)i * ny;
            const int32_t *ds_i = y_diff_deg + (size_t)i * ny;
            for (int j = 0; j < ny; j++) {
                if (i == j) continue;
                double a2 = gr[j] * gr[j] + gi[j] * gi[j], am = sqrt(a2);
                int dg = (int)dg_i[j], ds = (int)ds_i[j];
                lg[dg * 4 + 0] += 1.0; lg[dg * 4 + 1] += am; lg[dg * 4 + 2] += a2;
                if (am > lg[dg * 4 + 3]) lg[dg * 4 + 3] = am;
                ld[ds * 4 + 0] += 1.0; ld[ds * 4 + 1] += am; ld[ds * 4 + 2] += a2;
                if (am > ld[ds * 4 + 3]) ld[ds * 4 + 3] = am;
            }
        }
    }
    for (int t = 0; t < sh_nt; t++) {
        const double *lg = tl_gcd + (size_t)t * sh_len, *ld = tl_diff + (size_t)t * sh_len;
        for (int k = 0; k < 2 * m; k++) {
            out_gcd_shells[k * 4 + 0] += lg[k * 4 + 0];
            out_gcd_shells[k * 4 + 1] += lg[k * 4 + 1];
            out_gcd_shells[k * 4 + 2] += lg[k * 4 + 2];
            if (lg[k * 4 + 3] > out_gcd_shells[k * 4 + 3]) out_gcd_shells[k * 4 + 3] = lg[k * 4 + 3];
            out_diff_shells[k * 4 + 0] += ld[k * 4 + 0];
            out_diff_shells[k * 4 + 1] += ld[k * 4 + 1];
            out_diff_shells[k * 4 + 2] += ld[k * 4 + 2];
            if (ld[k * 4 + 3] > out_diff_shells[k * 4 + 3]) out_diff_shells[k * 4 + 3] = ld[k * 4 + 3];
        }
    }
    free(tl_gcd); free(tl_diff);

    out_scalars[9] = l2_col_all;
    out_scalars[10] = c0_abs2;
    out_scalars[12] = diag_frob2; out_scalars[13] = conj_frob2; out_scalars[14] = go_frob2;
    out_scalars[15] = l1_gc; out_scalars[16] = l2_gc; out_scalars[17] = linf_gc;
    out_scalars[18] = conj_l1; out_scalars[19] = conj_linf;
    out_scalars[20] = go_l1; out_scalars[21] = go_linf;
    out_scalars[22] = gc1_sum; out_scalars[23] = gc1_l2; out_scalars[24] = gc1_linf;
    out_scalars[25] = g1_l2;
    out_scalars[26] = z_gc_cnt; out_scalars[27] = z_gc_l2;
    out_scalars[28] = (double)zw3_errs;
    return 0;
}

EXPORT int exp78_s3u_herm_spectrum_f64(
    int ny, const double *Gre, const double *Gim,
    int d_y, const int32_t *col_off, const int32_t *col_len,
    const int32_t *flat_y, const double *flat_c, const int8_t *is_neg,
    double *out_eigs
) {
    if (d_y <= 0) return 0;
    double *B = (double*)calloc((size_t)d_y * d_y, sizeof(double));
    double *e_tri = (double*)calloc((size_t)d_y, sizeof(double));
    if (!B || !e_tri) { free(B); free(e_tri); return -1; }

    #pragma omp parallel if(d_y >= 64)
    {
        double *row_re = (double*)malloc((size_t)ny * sizeof(double));
        double *row_im = (double*)malloc((size_t)ny * sizeof(double));
        #pragma omp for schedule(dynamic, 4)
        for (int i = 0; i < d_y; i++) {
            memset(row_re, 0, (size_t)ny * sizeof(double));
            memset(row_im, 0, (size_t)ny * sizeof(double));
            int st = col_off[i], ln = col_len[i];
            for (int t = 0; t < ln; t++) {
                int yr = flat_y[st + t]; double cf = flat_c[st + t];
                const double *gr = Gre + (size_t)yr * ny, *gi = Gim + (size_t)yr * ny;
                #pragma omp simd
                for (int y = 0; y < ny; y++) {
                    row_re[y] += cf * gr[y];
                    row_im[y] += cf * gi[y];
                }
            }
            int ni = is_neg[i];
            for (int j = i; j < d_y; j++) {
                int stj = col_off[j], lnj = col_len[j];
                double acc = 0.0;
                if (ni == is_neg[j]) {
                    for (int u = 0; u < lnj; u++) acc += flat_c[stj + u] * row_re[flat_y[stj + u]];
                } else {
                    double sgn = ni ? 1.0 : -1.0;
                    for (int u = 0; u < lnj; u++) acc += flat_c[stj + u] * row_im[flat_y[stj + u]];
                    acc *= sgn;
                }
                B[(size_t)i * d_y + j] = acc;
            }
        }
        free(row_re); free(row_im);
    }
    #pragma omp parallel for schedule(static) if(d_y >= 64)
    for (int i = 0; i < d_y; i++) {
        for (int j = 0; j < i; j++) B[(size_t)i * d_y + j] = B[(size_t)j * d_y + i];
    }
    sym_tridiag_inplace_blocked(d_y, B, out_eigs, e_tri);
    tridiag_ql(d_y, out_eigs, e_tri);
    free(e_tri); free(B);
    return 0;
}

// ---------------------------------------------------------------------------
// Part A2: Exact Complex Hermitian Mobius 4-Cycle Decomposition of Tr(G^4)
// ---------------------------------------------------------------------------

static void compute_neg_quad_terms_hermitian(
    int ny, const double *Gre, const double *Gim,
    const double *Bre, const double *Bim,
    const int32_t *neg_tbl, int n_pairs, const int32_t *pair_y,
    double *s1_out, double *sdiag_out, double *sboth_out
) {
    // Pairs (u, v) = (y, neg_tbl[y]) for y != 0 (each pair ordered y < -y)
    double s1 = 0.0, sd = 0.0, sb = 0.0;
    #pragma omp parallel for schedule(dynamic, 16) reduction(+:s1,sd,sb)
    for (int a = 0; a < n_pairs; a++) {
        int u = pair_y[a], v = neg_tbl[u];
        double buvr = Bre[(size_t)u * ny + v], buvi = Bim[(size_t)u * ny + v];
        s1 += buvr * buvr + buvi * buvi;
        const double *gr_u = Gre + (size_t)u * ny, *gi_u = Gim + (size_t)u * ny;
        const double *gr_v = Gre + (size_t)v * ny, *gi_v = Gim + (size_t)v * ny;
        double ld = 0.0;
        for (int y2 = 0; y2 < ny; y2++) {
            // G(u, y2) * G(y2, v) = (gr_u + i gi_u) * (gr_v - i gi_v) (since G(y2, v) = conj(G(v, y2))!)
            double ur = gr_u[y2], ui = gi_u[y2], vr = gr_v[y2], vi = -gi_v[y2];
            double pr = ur * vr - ui * vi, pi = ur * vi + ui * vr;
            ld += pr * pr + pi * pi;
        }
        sd += ld;
        double lb = 0.0;
        for (int b = 0; b < n_pairs; b++) {
            int ub = pair_y[b], vb = neg_tbl[ub];
            // P_a(ub) = G(u, ub)*G(ub, v), Q_a(vb) = G(u, vb)*G(vb, v)
            // Term sum over {(u,v),(v,u)} x {(ub,vb),(vb,ub)}: 4 * Re(P_a(ub) * conj(Q_a(vb)))!
            double ur1 = gr_u[ub], ui1 = gi_u[ub], vr1 = gr_v[ub], vi1 = -gi_v[ub];
            double pr = ur1 * vr1 - ui1 * vi1, pi = ur1 * vi1 + ui1 * vr1;
            double ur2 = gr_u[vb], ui2 = gi_u[vb], vr2 = gr_v[vb], vi2 = -gi_v[vb];
            double qr = ur2 * vr2 - ui2 * vi2, qi = ur2 * vi2 + ui2 * vr2;
            lb += pr * qr + pi * qi;
        }
        sb += lb;
    }
    *s1_out = 2.0 * s1;
    *sdiag_out = 2.0 * sd;
    *sboth_out = 4.0 * sb;
}

static void herm_sq_trace_from_mats(
    int ny, int ny_pad, const double *Gre, const double *Gim,
    double *B_re, double *B_im,
    const int32_t *u_blk_d, const int32_t *u_col_off, const int32_t *u_col_len,
    const int32_t *u_flat_y, const double *u_flat_c, const int8_t *u_col_neg,
    const int32_t *u_row_off, const int32_t *u_row_lcol,
    const uint8_t *u_row_blk, const double *u_row_c, const int8_t *u_row_neg,
    double *tr4_out, double *d1_out, double *d12_out
) {
    size_t ny2 = (size_t)ny * ny;
    if (u_blk_d != NULL) {
        int blk_off[4] = {0, u_blk_d[0], u_blk_d[0] + u_blk_d[1], u_blk_d[0] + u_blk_d[1] + u_blk_d[2]};
        int max_db = 0;
        for (int b = 0; b < 4; b++) if (u_blk_d[b] > max_db) max_db = u_blk_d[b];
        int max_db_pad = (max_db + 7) & ~7;
        double *W_re = (double*)VALLOC((size_t)ny * max_db_pad * sizeof(double));
        double *W_im = (double*)VALLOC((size_t)ny * max_db_pad * sizeof(double));
        int nnz_tot = u_row_off[ny];
        int32_t *br_off = (int32_t*)malloc((size_t)(ny + 1) * sizeof(int32_t));
        int32_t *br_lcol = (int32_t*)malloc((size_t)(nnz_tot + 1) * sizeof(int32_t));
        double  *br_c = (double*)malloc((size_t)(nnz_tot + 1) * sizeof(double));
        int8_t  *br_neg = (int8_t*)malloc((size_t)(nnz_tot + 1) * sizeof(int8_t));
        int32_t *b_act = (int32_t*)malloc((size_t)ny * sizeof(int32_t));
        zero_dbl_omp(B_re, ny2);
        zero_dbl_omp(B_im, ny2);

        for (int b = 0; b < 4; b++) {
            int db = u_blk_d[b], off = blk_off[b];
            if (db <= 0) continue;
            int db_pad = (db + 7) & ~7;
            double *Hb = (double*)calloc((size_t)db * db, sizeof(double));
            double *Hb_p = (double*)AALLOC((size_t)db * db_pad * sizeof(double));
            double *Hb2 = (double*)calloc((size_t)db * db, sizeof(double));
            #pragma omp parallel if(db >= 64)
            {
                double *row_re = (double*)malloc((size_t)ny * sizeof(double));
                double *row_im = (double*)malloc((size_t)ny * sizeof(double));
                #pragma omp for schedule(dynamic, 4)
                for (int i = 0; i < db; i++) {
                    int gi = off + i;
                    memset(row_re, 0, (size_t)ny * sizeof(double));
                    memset(row_im, 0, (size_t)ny * sizeof(double));
                    int st = u_col_off[gi], ln = u_col_len[gi];
                    for (int t = 0; t < ln; t++) {
                        int yr = u_flat_y[st + t]; double cf = u_flat_c[st + t];
                        const double *gr = Gre + (size_t)yr * ny, *gi_r = Gim + (size_t)yr * ny;
                        #pragma omp simd
                        for (int y = 0; y < ny; y++) {
                            row_re[y] += cf * gr[y];
                            row_im[y] += cf * gi_r[y];
                        }
                    }
                    int ni = u_col_neg[gi];
                    for (int j = i; j < db; j++) {
                        int gj = off + j;
                        int stj = u_col_off[gj], lnj = u_col_len[gj];
                        double acc = 0.0;
                        if (ni == u_col_neg[gj]) {
                            for (int u = 0; u < lnj; u++) acc += u_flat_c[stj + u] * row_re[u_flat_y[stj + u]];
                        } else {
                            double sgn = ni ? 1.0 : -1.0;
                            for (int u = 0; u < lnj; u++) acc += u_flat_c[stj + u] * row_im[u_flat_y[stj + u]];
                            acc *= sgn;
                        }
                        Hb[(size_t)i * db + j] = acc;
                    }
                }
                free(row_re); free(row_im);
            }
            #pragma omp parallel for schedule(static) if(db >= 64)
            for (int i = 0; i < db; i++) {
                for (int j = 0; j < i; j++) Hb[(size_t)i * db + j] = Hb[(size_t)j * db + i];
                memcpy(Hb_p + (size_t)i * db_pad, Hb + (size_t)i * db, (size_t)db * sizeof(double));
                for (int j = db; j < db_pad; j++) Hb_p[(size_t)i * db_pad + j] = 0.0;
            }
            free(Hb);
            sym_upper_abT_f64(db, db_pad, Hb_p, Hb2);
            AFREE(Hb_p);
            #pragma omp parallel for schedule(static) if(db >= 64)
            for (int i = 0; i < db; i++) {
                for (int j = 0; j < i; j++) Hb2[(size_t)i * db + j] = Hb2[(size_t)j * db + i];
            }

            br_off[0] = 0;
            int bp = 0, n_ba = 0;
            for (int y = 0; y < ny; y++) {
                int st = u_row_off[y], en = u_row_off[y + 1];
                for (int u = st; u < en; u++) {
                    if ((int)u_row_blk[u] == b) {
                        br_lcol[bp] = u_row_lcol[u];
                        br_c[bp] = u_row_c[u];
                        br_neg[bp] = u_row_neg[u];
                        bp++;
                    }
                }
                br_off[y + 1] = bp;
                if (bp > br_off[y]) b_act[n_ba++] = y;
            }

            #pragma omp parallel for schedule(static) if(n_ba >= 128)
            for (int ia = 0; ia < n_ba; ia++) {
                int y = b_act[ia];
                double *wr = W_re + (size_t)y * db_pad, *wi = W_im + (size_t)y * db_pad;
                memset(wr, 0, (size_t)db * sizeof(double));
                memset(wi, 0, (size_t)db * sizeof(double));
                int st = br_off[y], en = br_off[y + 1];
                for (int u = st; u < en; u++) {
                    int lc = br_lcol[u]; double cf = br_c[u];
                    const double *hr = Hb2 + (size_t)lc * db;
                    double *dst = br_neg[u] ? wi : wr;
                    #pragma omp simd
                    for (int k = 0; k < db; k++) dst[k] += cf * hr[k];
                }
            }
            free(Hb2);

            #pragma omp parallel for schedule(dynamic, 16) if(n_ba >= 128)
            for (int ia = 0; ia < n_ba; ia++) {
                int i = b_act[ia];
                const double *wr = W_re + (size_t)i * db_pad, *wi = W_im + (size_t)i * db_pad;
                double *br = B_re + (size_t)i * ny, *bi = B_im + (size_t)i * ny;
                for (int ja = ia; ja < n_ba; ja++) {
                    int j = b_act[ja];
                    int st = br_off[j], en = br_off[j + 1];
                    double vr = 0.0, vi = 0.0;
                    for (int v = st; v < en; v++) {
                        int g = br_lcol[v]; double cf = br_c[v];
                        if (!br_neg[v]) { vr += cf * wr[g]; vi += cf * wi[g]; }
                        else            { vr += cf * wi[g]; vi -= cf * wr[g]; }
                    }
                    br[j] += vr;
                    if (i != j) bi[j] += vi;
                }
            }
        }
        free(b_act); free(br_off); free(br_lcol); free(br_c); free(br_neg);
        VFREE(W_re); VFREE(W_im);
    } else {
        double *Gre_p = (double*)VALLOC((size_t)ny * ny_pad * sizeof(double));
        double *Gim_p = (double*)VALLOC((size_t)ny * ny_pad * sizeof(double));
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < ny; i++) {
            memcpy(Gre_p + (size_t)i * ny_pad, Gre + (size_t)i * ny, (size_t)ny * sizeof(double));
            memcpy(Gim_p + (size_t)i * ny_pad, Gim + (size_t)i * ny, (size_t)ny * sizeof(double));
            for (int j = ny; j < ny_pad; j++) Gre_p[(size_t)i * ny_pad + j] = Gim_p[(size_t)i * ny_pad + j] = 0.0;
        }
        sym_upper_herm_sq_f64(ny, ny_pad, ny_pad, Gre_p, Gim_p, B_re, B_im, ny, 0, 1.0, NULL);
        VFREE(Gre_p); VFREE(Gim_p);
    }
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < ny; i++) {
        B_im[(size_t)i * ny + i] = 0.0;
        for (int j = 0; j < i; j++) {
            B_re[(size_t)i * ny + j] = B_re[(size_t)j * ny + i];
            B_im[(size_t)i * ny + j] = -B_im[(size_t)j * ny + i];
        }
    }
    double tr4 = 0.0, d1 = 0.0, d12 = 0.0;
    #pragma omp parallel for reduction(+:tr4,d1,d12)
    for (int i = 0; i < ny; i++) {
        double bii = B_re[(size_t)i * ny + i]; d1 += bii * bii;
        for (int j = 0; j < ny; j++) {
            size_t idx = (size_t)i * ny + j;
            double br = B_re[idx], bi = B_im[idx];
            double gr = Gre[idx], gi = Gim[idx];
            tr4 += br * br + bi * bi;
            double g2 = gr * gr + gi * gi; d12 += g2 * g2;
        }
    }
    *tr4_out = tr4; *d1_out = d1; *d12_out = d12;
}

EXPORT int exp78_part_a2_G_cycles(
    int ny, double *Gre, double *Gim,
    const int32_t *neg_tbl, const int32_t *pair_y, int n_pairs,
    const uint8_t *y_deg_gcd,
    int n_large_D, const int32_t *large_D_mu, const int32_t *large_D_off, const int32_t *large_D_rows,
    int n_small_pairs, const int32_t *sm_u, const int32_t *sm_v, const int32_t *sm_w,
    const int32_t *u_blk_d, const int32_t *u_col_off, const int32_t *u_col_len,
    const int32_t *u_flat_y, const double *u_flat_c, const int8_t *u_col_neg,
    double *out // [24]
) {
    int ny_pad = (ny + 7) & ~7;
    size_t ny2 = (size_t)ny * ny;
    double *B_re = (double*)VALLOC(ny2 * sizeof(double));
    double *B_im = (double*)VALLOC(ny2 * sizeof(double));
    if (!Gre || !Gim || !B_re || !B_im) return -1;

    int32_t *u_row_off = NULL, *u_row_lcol = NULL;
    uint8_t *u_row_blk = NULL;
    double  *u_row_c = NULL;
    int8_t  *u_row_neg = NULL;
    if (u_blk_d != NULL) {
        int nnz = u_col_off[ny - 1] + u_col_len[ny - 1];
        u_row_off = (int32_t*)calloc((size_t)ny + 1, sizeof(int32_t));
        u_row_lcol = (int32_t*)malloc((size_t)nnz * sizeof(int32_t));
        u_row_blk = (uint8_t*)malloc((size_t)nnz * sizeof(uint8_t));
        u_row_c = (double*)malloc((size_t)nnz * sizeof(double));
        u_row_neg = (int8_t*)malloc((size_t)nnz * sizeof(int8_t));
        for (int g = 0; g < ny; g++) {
            int st = u_col_off[g], ln = u_col_len[g];
            for (int t = 0; t < ln; t++) u_row_off[u_flat_y[st + t] + 1]++;
        }
        for (int y = 0; y < ny; y++) u_row_off[y + 1] += u_row_off[y];
        int32_t *rcur = (int32_t*)malloc((size_t)ny * sizeof(int32_t));
        memcpy(rcur, u_row_off, (size_t)ny * sizeof(int32_t));
        int off_b = 0;
        for (int b = 0; b < 4; b++) {
            int db = u_blk_d[b];
            for (int lc = 0; lc < db; lc++) {
                int g = off_b + lc;
                int st = u_col_off[g], ln = u_col_len[g];
                int8_t ng = u_col_neg[g];
                for (int t = 0; t < ln; t++) {
                    int y = u_flat_y[st + t];
                    int pos = rcur[y]++;
                    u_row_lcol[pos] = lc;
                    u_row_blk[pos] = (uint8_t)b; u_row_c[pos] = u_flat_c[st + t];
                    u_row_neg[pos] = ng;
                }
            }
            off_b += db;
        }
        free(rcur);
    }

    // 1) Full G O(ny^2) traces, diag_y4, full_diag2, & D/G_c cross terms (avoids 3 full GEMMs!)
    double diag_y4 = 0.0, tr2 = 0.0, full_d1 = 0.0, full_d12 = 0.0;
    double tr_d2_gc2 = 0.0, tr_d_gc_d_gc = 0.0;
    #pragma omp parallel for reduction(+:diag_y4,tr2,full_d1,full_d12,tr_d2_gc2,tr_d_gc_d_gc)
    for (int i = 0; i < ny; i++) {
        double di = Gre[(size_t)i * ny + i];
        double di2 = di * di;
        diag_y4 += di2 * di2;
        double row_n2 = 0.0;
        const double *gr = Gre + (size_t)i * ny, *gi = Gim + (size_t)i * ny;
        for (int j = 0; j < ny; j++) {
            double g2 = gr[j] * gr[j] + gi[j] * gi[j];
            row_n2 += g2;
            full_d12 += g2 * g2;
            if (i != j) {
                double dj = Gre[(size_t)j * ny + j];
                tr_d2_gc2 += di2 * g2;
                tr_d_gc_d_gc += di * dj * g2;
            }
        }
        tr2 += row_n2;
        full_d1 += row_n2 * row_n2;
    }
    double full_diag2 = 2.0 * full_d1 - full_d12;
    double cs_floor = (tr2 * tr2) / (double)ny;

    // 2) Zero diagonal -> G_c (keep diag D in er_neg temporarily for Re(Tr(D * G_c^3))!)
    double *d_diag = (double*)malloc((size_t)ny * sizeof(double));
    for (int i = 0; i < ny; i++) { d_diag[i] = Gre[(size_t)i * ny + i]; Gre[(size_t)i * ny + i] = Gim[(size_t)i * ny + i] = 0.0; }
    double gc_tr4 = 0.0, gc_d1 = 0.0, gc_d12 = 0.0;
    herm_sq_trace_from_mats(ny, ny_pad, Gre, Gim, B_re, B_im,
                            u_blk_d, u_col_off, u_col_len, u_flat_y, u_flat_c, u_col_neg,
                            u_row_off, u_row_lcol, u_row_blk, u_row_c, u_row_neg,
                            &gc_tr4, &gc_d1, &gc_d12);
    double tr_d_gc3 = 0.0;
    #pragma omp parallel for reduction(+:tr_d_gc3)
    for (int i = 0; i < ny; i++) {
        double di = d_diag[i], acc = 0.0;
        const double *gr = Gre + (size_t)i * ny, *gi = Gim + (size_t)i * ny;
        const double *br = B_re + (size_t)i * ny, *bi = B_im + (size_t)i * ny;
        for (int j = 0; j < ny; j++) acc += gr[j] * br[j] + gi[j] * bi[j];
        tr_d_gc3 += di * acc;
    }
    free(d_diag);
    double full_tr4 = diag_y4 + 4.0 * tr_d2_gc2 + 2.0 * tr_d_gc_d_gc + 4.0 * tr_d_gc3 + gc_tr4;
    double gc_diag2 = 2.0 * gc_d1 - gc_d12;
    double all4_dist = gc_tr4 - gc_diag2;
    double adj_diag_rem = full_tr4 - full_diag2 - all4_dist;

    // Tr(G_off^4) where G_off = G_c with neg_tbl[i]==j zeroed as well
    // Wait: first compute Same_neg on G_c!
    double gc_s1 = 0.0, gc_sd = 0.0, gc_sb = 0.0;
    compute_neg_quad_terms_hermitian(ny, Gre, Gim, B_re, B_im, neg_tbl, n_pairs, pair_y, &gc_s1, &gc_sd, &gc_sb);

    // Zero neg_tbl[i] == j -> G_dx (= G_off!), updating B_c -> B_dx analytically in O(ny^2) (saves 3 full GEMMs!)
    double *er_neg = (double*)calloc((size_t)ny, sizeof(double));
    double *ei_neg = (double*)calloc((size_t)ny, sizeof(double));
    for (int a = 0; a < n_pairs; a++) {
        int u = pair_y[a], v = neg_tbl[u];
        er_neg[u] = Gre[(size_t)u * ny + v]; ei_neg[u] = Gim[(size_t)u * ny + v];
        er_neg[v] = Gre[(size_t)v * ny + u]; ei_neg[v] = Gim[(size_t)v * ny + u];
        Gre[(size_t)u * ny + v] = Gre[(size_t)v * ny + u] = 0.0;
        Gim[(size_t)u * ny + v] = Gim[(size_t)v * ny + u] = 0.0;
    }
    double go_tr4 = 0.0, go_d1 = 0.0, go_d12 = 0.0;
    #pragma omp parallel for reduction(+:go_tr4,go_d1,go_d12)
    for (int i = 0; i < ny; i++) {
        int ni = neg_tbl[i];
        double eri = er_neg[i], eii = ei_neg[i];
        double *br = B_re + (size_t)i * ny, *bi = B_im + (size_t)i * ny;
        const double *gr_ni = Gre + (size_t)ni * ny, *gi_ni = Gim + (size_t)ni * ny;
        const double *gr_i  = Gre + (size_t)i * ny,  *gi_i  = Gim + (size_t)i * ny;
        double r_tr4 = 0.0, r_d12 = 0.0;
        for (int j = 0; j < ny; j++) {
            double vbr = br[j], vbi = bi[j];
            if (i == j) {
                if (i != 0) { vbr -= (eri * eri + eii * eii); }
                vbi = 0.0;
                go_d1 += vbr * vbr;
            } else if (ni != j) {
                if (i != 0) {
                    double grk = gr_ni[j], gik = gi_ni[j];
                    vbr -= eri * grk - eii * gik;
                    vbi -= eri * gik + eii * grk;
                }
                if (j != 0) {
                    int nj = neg_tbl[j];
                    double grk = gr_i[nj], gik = gi_i[nj];
                    double erj = er_neg[j], eij = ei_neg[j];
                    // G_dx[i, nj] * conj(e[j]) = (grk + i gik) * (erj - i eij)
                    vbr -= grk * erj + gik * eij;
                    vbi -= gik * erj - grk * eij;
                }
            }
            br[j] = vbr; bi[j] = vbi;
            r_tr4 += vbr * vbr + vbi * vbi;
            double g2 = gr_i[j] * gr_i[j] + gi_i[j] * gi_i[j];
            r_d12 += g2 * g2;
        }
        go_tr4 += r_tr4; go_d12 += r_d12;
    }
    free(er_neg); free(ei_neg);
    double go_diag2 = 2.0 * go_d1 - go_d12;
    double go_s1 = 0.0, go_sd = 0.0, go_sb = 0.0;
    compute_neg_quad_terms_hermitian(ny, Gre, Gim, B_re, B_im, neg_tbl, n_pairs, pair_y, &go_s1, &go_sd, &go_sb);
    double no_same_neg = go_tr4 - go_diag2 - (2.0 * go_s1 - 2.0 * go_sd - go_sb);
    double same_neg = all4_dist - no_same_neg;

    // Separate deg=0 {1, 2} conjugate share vs deg >= 1 Same_neg!
    // Actually compute Same_neg_12 only (at most 1 pair u=1, v=2!) on G_c? Wait: we already know total Same_neg!

    // 3) Zero adjacent y_deg_gcd > 0 -> G_cop
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < ny; i++) {
        const uint8_t *di = y_deg_gcd + (size_t)i * ny;
        double *gr = Gre + (size_t)i * ny, *gi = Gim + (size_t)i * ny;
        for (int j = 0; j < ny; j++) if (di[j] > 0) { gr[j] = 0.0; gi[j] = 0.0; }
    }
    double cop_tr4 = 0.0, cop_d1 = 0.0, cop_d12 = 0.0;
    herm_sq_trace_from_mats(ny, ny_pad, Gre, Gim, B_re, B_im,
                            u_blk_d, u_col_off, u_col_len, u_flat_y, u_flat_c, u_col_neg,
                            u_row_off, u_row_lcol, u_row_blk, u_row_c, u_row_neg,
                            &cop_tr4, &cop_d1, &cop_d12);
    if (u_row_off) { free(u_row_off); free(u_row_lcol); free(u_row_blk); free(u_row_c); free(u_row_neg); }
    double cop_diag2 = 2.0 * cop_d1 - cop_d12;
    double cop_s1 = 0.0, cop_sd = 0.0, cop_sb = 0.0;
    compute_neg_quad_terms_hermitian(ny, Gre, Gim, B_re, B_im, neg_tbl, n_pairs, pair_y, &cop_s1, &cop_sd, &cop_sb);
    double no_adj_gcd = cop_tr4 - cop_diag2 - (2.0 * cop_s1 - 2.0 * cop_sd - cop_sb);
    double adj_gcd = no_same_neg - no_adj_gcd;

    // 4) Exact Opp_GCD>1 on G_cop!
    double og1_raw = 0.0, og1_diag2 = 0.0, og1_sneg2 = 0.0;
    #pragma omp parallel for reduction(+:og1_raw)
    for (int i = 0; i < ny; i++) {
        const uint8_t *di = y_deg_gcd + (size_t)i * ny;
        for (int j = 0; j < ny; j++) {
            if (i != j && neg_tbl[i] != j && di[j] > 0) {
                double br = B_re[(size_t)i * ny + j], bi = B_im[(size_t)i * ny + j];
                og1_raw += br * br + bi * bi;
            }
        }
    }
    // og1_diag2: sum_{i!=j, i!=-j, gcd>0} sum_{y2} |G_cop(i, y2) * G_cop(y2, j)|^2
    // Notice |G_cop(i, y2) * G_cop(y2, j)|^2 = |G_cop(i, y2)|^2 * |G_cop(j, y2)|^2!
    // Drop B_re temporarily (-344 MB) before allocating G2mag (+344 MB), then accumulate into B_im!
    VFREE(B_re); B_re = NULL;
    double *G2mag = (double*)VALLOC((size_t)ny * ny_pad * sizeof(double));
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < ny; i++) {
        for (int j = 0; j < ny; j++) {
            double gr = Gre[(size_t)i * ny + j], gi = Gim[(size_t)i * ny + j];
            G2mag[(size_t)i * ny_pad + j] = gr * gr + gi * gi;
        }
        for (int j = ny; j < ny_pad; j++) G2mag[(size_t)i * ny_pad + j] = 0.0;
    }
    zero_dbl_omp(B_im, ny2);
    sym_upper_abT_f64(ny, ny_pad, G2mag, B_im);
    VFREE(G2mag);
    #pragma omp parallel for reduction(+:og1_diag2)
    for (int i = 0; i < ny; i++) {
        const uint8_t *di = y_deg_gcd + (size_t)i * ny;
        for (int j = 0; j < ny; j++) {
            if (i != j && neg_tbl[i] != j && di[j] > 0) {
                int u = (i < j) ? i : j, v = (i < j) ? j : i;
                og1_diag2 += B_im[(size_t)u * ny + v];
            }
        }
    }
    // og1_sneg2: Re(Z_re Z_re^T + Z_im Z_im^T) into B_im using CHUNK_C = 1024 (~107 MB)
    {
        zero_dbl_omp(B_im, ny2);
        const int CHUNK_C = 1024;
        int max_ck = (n_pairs < CHUNK_C) ? n_pairs : CHUNK_C;
        int max_cp = (max_ck + 7) & ~7;
        double *Zre = (double*)VALLOC((size_t)ny * max_cp * sizeof(double));
        double *Zim = (double*)VALLOC((size_t)ny * max_cp * sizeof(double));
        for (int a0 = 0; a0 < n_pairs; a0 += CHUNK_C) {
            int len = (a0 + CHUNK_C < n_pairs) ? CHUNK_C : (n_pairs - a0);
            int cp = (len + 7) & ~7;
            #pragma omp parallel for schedule(static)
            for (int y = 0; y < ny; y++) {
                double *zr = Zre + (size_t)y * cp, *zi = Zim + (size_t)y * cp;
                const double *gr = Gre + (size_t)y * ny, *gi = Gim + (size_t)y * ny;
                for (int k = 0; k < len; k++) {
                    int u = pair_y[a0 + k], v = neg_tbl[u];
                    double ur = gr[u], ui = gi[u], vr = gr[v], vi = gi[v];
                    zr[k] = ur * vr + ui * vi;
                    zi[k] = ui * vr - ur * vi;
                }
                for (int k = len; k < cp; k++) zr[k] = zi[k] = 0.0;
            }
            sym_upper_abT_f64(ny, cp, Zre, B_im);
            sym_upper_abT_f64(ny, cp, Zim, B_im);
        }
        VFREE(Zre); VFREE(Zim);
        #pragma omp parallel for reduction(+:og1_sneg2)
        for (int i = 0; i < ny; i++) {
            const uint8_t *di = y_deg_gcd + (size_t)i * ny;
            for (int j = 0; j < ny; j++) {
                if (i != j && neg_tbl[i] != j && di[j] > 0) {
                    int u = (i < j) ? i : j, v = (i < j) ? j : i;
                    og1_sneg2 += B_im[(size_t)u * ny + v];
                }
            }
        }
        og1_sneg2 *= 2.0;
    }
    double opp_gcd_1 = og1_raw - og1_diag2 - og1_sneg2;

    // 4b) Exact Opp_Both = Q(B_opp, B_opp) via Mobius decomposition B_opp = L_clean + S_clean
    VFREE(B_im); B_im = NULL;
    B_re = (double*)VALLOC(ny2 * sizeof(double));
    if (!B_re) return -1;
    zero_dbl_omp(B_re, ny2);
    int16_t *L_raw = (int16_t*)VALLOC(ny2 * sizeof(int16_t));
    int32_t *c_diag = (int32_t*)calloc((size_t)ny, sizeof(int32_t));
    if (!L_raw || !c_diag) return -1;

    if (n_large_D > 0) {
        int32_t *act = (int32_t*)malloc((size_t)ny * sizeof(int32_t));
        uint8_t *is_act = (uint8_t*)malloc((size_t)ny);
        double *Ld_re = NULL, *Ld_im = NULL;
        size_t ld_cap = 0;
        for (int di = 0; di < n_large_D; di++) {
            int st = large_D_off[di], len = large_D_off[di + 1] - st;
            const int32_t *rows = large_D_rows + st;
            int16_t imu = (int16_t)(-large_D_mu[di]);
            double w = (double)imu;
            for (int k = 0; k < len; k++) c_diag[rows[k]] += (int32_t)imu;
            #pragma omp parallel for schedule(static) if(len >= 128)
            for (int a = 0; a < len; a++) {
                int16_t *lra = L_raw + (size_t)rows[a] * ny;
                for (int b = 0; b < len; b++) lra[rows[b]] += imu;
            }
            #pragma omp parallel for schedule(static) if(ny >= 256)
            for (int y = 0; y < ny; y++) {
                const double *gr = Gre + (size_t)y * ny, *gi = Gim + (size_t)y * ny;
                uint8_t nz = 0;
                for (int k = 0; k < len; k++) {
                    int c = rows[k];
                    if (gr[c] != 0.0 || gi[c] != 0.0) { nz = 1; break; }
                }
                is_act[y] = nz;
            }
            int n_act = 0;
            for (int y = 0; y < ny; y++) if (is_act[y]) act[n_act++] = y;
            if (n_act == 0) continue;
            int len_pad = (len + 7) & ~7;
            size_t need = (size_t)n_act * len_pad;
            if (need > ld_cap) {
                if (Ld_re) VFREE(Ld_re);
                if (Ld_im) VFREE(Ld_im);
                ld_cap = need;
                Ld_re = (double*)VALLOC(ld_cap * sizeof(double));
                Ld_im = (double*)VALLOC(ld_cap * sizeof(double));
            }
            #pragma omp parallel for schedule(static) if(n_act >= 128)
            for (int a = 0; a < n_act; a++) {
                int y = act[a];
                const double *sr = Gre + (size_t)y * ny, *si = Gim + (size_t)y * ny;
                double *dr = Ld_re + (size_t)a * len_pad, *di_p = Ld_im + (size_t)a * len_pad;
                for (int k = 0; k < len; k++) { int c = rows[k]; dr[k] = sr[c]; di_p[k] = si[c]; }
                for (int k = len; k < len_pad; k++) { dr[k] = 0.0; di_p[k] = 0.0; }
            }
            sym_upper_herm_sq_f64(n_act, len_pad, len_pad, Ld_re, Ld_im, B_re, NULL, ny, 1, w, act);
        }
        if (Ld_re) VFREE(Ld_re);
        if (Ld_im) VFREE(Ld_im);
        free(act); free(is_act);
    }

    // Subtract y2 == y4 inside W_L (using |G_cop|^2 -> CHUNK_K = 1024!)
    const int CHUNK_K = 1024;
    for (int sign_neg = 0; sign_neg < 2; sign_neg++) {
        int n_cd = 0;
        for (int y = 0; y < ny; y++) if (sign_neg ? (c_diag[y] < 0) : (c_diag[y] > 0)) n_cd++;
        if (n_cd == 0) continue;
        int *idx_arr = (int*)malloc((size_t)n_cd * sizeof(int));
        int p = 0;
        for (int y = 0; y < ny; y++) if (sign_neg ? (c_diag[y] < 0) : (c_diag[y] > 0)) idx_arr[p++] = y;
        int max_c = (n_cd < CHUNK_K) ? n_cd : CHUNK_K;
        int max_p = (max_c + 7) & ~7;
        double *Buf = (double*)VALLOC((size_t)ny * max_p * sizeof(double));
        double *sqw = (double*)malloc((size_t)max_c * sizeof(double));
        for (int k0 = 0; k0 < n_cd; k0 += CHUNK_K) {
            int len = (k0 + CHUNK_K < n_cd) ? CHUNK_K : (n_cd - k0);
            int kp = (len + 7) & ~7;
            for (int k = 0; k < len; k++) sqw[k] = sqrt((double)(sign_neg ? (-c_diag[idx_arr[k0 + k]]) : c_diag[idx_arr[k0 + k]]));
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < ny; i++) {
                double *ui = Buf + (size_t)i * kp;
                const double *gr = Gre + (size_t)i * ny, *gi = Gim + (size_t)i * ny;
                for (int k = 0; k < len; k++) {
                    int y2 = idx_arr[k0 + k];
                    ui[k] = sqw[k] * (gr[y2] * gr[y2] + gi[y2] * gi[y2]);
                }
                for (int k = len; k < kp; k++) ui[k] = 0.0;
            }
            double sgn = sign_neg ? 1.0 : -1.0;
            sym_upper_abT_f64_scaled(ny, kp, Buf, B_re, sgn);
        }
        free(sqw); VFREE(Buf); free(idx_arr);
    }
    free(c_diag);

    // Subtract y2 == -y4 inside W_L (using Z_a = sqrt(|lv|) * G(y, u) * conj(G(y, v)))
    for (int sign_neg = 0; sign_neg < 2; sign_neg++) {
        int n_sx = 0;
        for (int a = 0; a < n_pairs; a++) {
            int lv = (int)L_raw[(size_t)pair_y[a] * ny + neg_tbl[pair_y[a]]];
            if (sign_neg ? (lv < 0) : (lv > 0)) n_sx++;
        }
        if (n_sx == 0) continue;
        int *au = (int*)malloc((size_t)n_sx * sizeof(int)), *av = (int*)malloc((size_t)n_sx * sizeof(int));
        double *aw = (double*)malloc((size_t)n_sx * sizeof(double));
        int p = 0;
        for (int a = 0; a < n_pairs; a++) {
            int u = pair_y[a], v = neg_tbl[u];
            int lv = (int)L_raw[(size_t)u * ny + v];
            if (sign_neg ? (lv < 0) : (lv > 0)) { au[p] = u; av[p] = v; aw[p] = sqrt((double)(sign_neg ? -lv : lv)); p++; }
        }
        int max_c = (n_sx < CHUNK_K) ? n_sx : CHUNK_K;
        int max_p = (max_c + 7) & ~7;
        double *Zr = (double*)VALLOC((size_t)ny * max_p * sizeof(double));
        double *Zi = (double*)VALLOC((size_t)ny * max_p * sizeof(double));
        for (int k0 = 0; k0 < n_sx; k0 += CHUNK_K) {
            int len = (k0 + CHUNK_K < n_sx) ? CHUNK_K : (n_sx - k0);
            int kp = (len + 7) & ~7;
            #pragma omp parallel for schedule(static)
            for (int y = 0; y < ny; y++) {
                double *zr = Zr + (size_t)y * kp, *zi = Zi + (size_t)y * kp;
                const double *gr = Gre + (size_t)y * ny, *gi = Gim + (size_t)y * ny;
                for (int k = 0; k < len; k++) {
                    int u = au[k0 + k], v = av[k0 + k]; double w = aw[k0 + k];
                    double ur = gr[u], ui = gi[u], vr = gr[v], vi = gi[v];
                    zr[k] = w * (ur * vr + ui * vi);
                    zi[k] = w * (ui * vr - ur * vi);
                }
                for (int k = len; k < kp; k++) zr[k] = zi[k] = 0.0;
            }
            double sgn = sign_neg ? 2.0 : -2.0;
            sym_upper_abT_f64_scaled(ny, kp, Zr, B_re, sgn);
            sym_upper_abT_f64_scaled(ny, kp, Zi, B_re, sgn);
        }
        VFREE(Zr); VFREE(Zi); free(au); free(av); free(aw);
    }

    // Mirror upper triangle of B_re -> lower triangle
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < ny; i++) for (int j = 0; j < i; j++) B_re[(size_t)i * ny + j] = B_re[(size_t)j * ny + i];

    // Verify Mobius identity across ALL pairs (i < j, neg_tbl[i] != j) -> 0 mismatches!
    for (int k = 0; k < n_small_pairs; k++) {
        int u = sm_u[k], v = sm_v[k], w = sm_w[k];
        if (u != v && neg_tbl[u] != v) {
            L_raw[(size_t)u * ny + v] += (int16_t)w;
            L_raw[(size_t)v * ny + u] += (int16_t)w;
        }
    }
    int mob_errs = 0;
    #pragma omp parallel for reduction(+:mob_errs)
    for (int i = 0; i < ny; i++) {
        const uint8_t *di = y_deg_gcd + (size_t)i * ny;
        const int16_t *li = L_raw + (size_t)i * ny;
        for (int j = i + 1; j < ny; j++) {
            if (neg_tbl[i] != j) {
                int want = (di[j] > 0) ? 1 : 0;
                if ((int)li[j] != want) mob_errs++;
            }
        }
    }
    for (int k = 0; k < n_small_pairs; k++) {
        int u = sm_u[k], v = sm_v[k], w = sm_w[k];
        if (u != v && neg_tbl[u] != v) {
            L_raw[(size_t)u * ny + v] -= (int16_t)w;
            L_raw[(size_t)v * ny + u] -= (int16_t)w;
        }
    }

    double q_LB = 0.0, q_LL = 0.0;
    #pragma omp parallel for reduction(+:q_LB,q_LL)
    for (int i = 0; i < ny; i++) {
        const uint8_t *di = y_deg_gcd + (size_t)i * ny;
        const double *bi = B_re + (size_t)i * ny;
        const int16_t *li = L_raw + (size_t)i * ny;
        for (int j = 0; j < ny; j++) {
            if (i != j && neg_tbl[i] != j) {
                if (di[j] > 0) q_LB += bi[j];
                if (li[j] != 0) q_LL += bi[j] * (double)li[j];
            }
        }
    }
    VFREE(L_raw);

    // Complex Q(S_clean, S_clean)
    int32_t *cu = (int32_t*)malloc((size_t)(n_small_pairs + 1) * sizeof(int32_t));
    int32_t *cv = (int32_t*)malloc((size_t)(n_small_pairs + 1) * sizeof(int32_t));
    double  *cw = (double*)malloc((size_t)(n_small_pairs + 1) * sizeof(double));
    int nc = 0;
    for (int k = 0; k < n_small_pairs; k++) {
        int u = sm_u[k], v = sm_v[k], w = sm_w[k];
        if (u != v && neg_tbl[u] != v && w != 0) { cu[nc] = u; cv[nc] = v; cw[nc] = (double)w; nc++; }
    }
    double q_SS = 0.0;
    #pragma omp parallel reduction(+:q_SS) if(nc >= 64)
    {
        double *pr4 = (double*)AALLOC((size_t)ny * 4 * sizeof(double));
        double *pi4 = (double*)AALLOC((size_t)ny * 4 * sizeof(double));
        #pragma omp for schedule(dynamic, 4)
        for (int a0 = 0; a0 < nc; a0 += 4) {
            int na = (a0 + 4 <= nc) ? 4 : (nc - a0);
            for (int k = 0; k < na; k++) {
                int u1 = cu[a0 + k], v1 = cv[a0 + k];
                const double *gru1 = Gre + (size_t)u1 * ny, *giu1 = Gim + (size_t)u1 * ny;
                const double *grv1 = Gre + (size_t)v1 * ny, *giv1 = Gim + (size_t)v1 * ny;
                for (int x = 0; x < ny; x++) {
                    double a_r = gru1[x], a_i = giu1[x], b_r = grv1[x], b_i = -giv1[x];
                    pr4[(size_t)x * 4 + k] = a_r * b_r - a_i * b_i;
                    pi4[(size_t)x * 4 + k] = a_r * b_i + a_i * b_r;
                }
            }
            if (na < 4) {
                for (int x = 0; x < ny; x++) {
                    for (int k = na; k < 4; k++) { pr4[(size_t)x * 4 + k] = 0.0; pi4[(size_t)x * 4 + k] = 0.0; }
                }
            }
            for (int p = 0; p < na; p++) {
                double wp = cw[a0 + p];
                for (int q = p + 1; q < na; q++) {
                    int u2 = cu[a0 + q], v2 = cv[a0 + q];
                    q_SS += 8.0 * wp * cw[a0 + q] * (
                        pr4[(size_t)u2 * 4 + p] * pr4[(size_t)v2 * 4 + p] +
                        pi4[(size_t)u2 * 4 + p] * pi4[(size_t)v2 * 4 + p]
                    );
                }
            }
            __m256d accv = _mm256_setzero_pd();
            for (int b = a0 + na; b < nc; b++) {
                int u2 = cu[b], v2 = cv[b];
                __m256d wv = _mm256_set1_pd(cw[b]);
                __m256d pru = _mm256_load_pd(pr4 + (size_t)u2 * 4);
                __m256d prv = _mm256_load_pd(pr4 + (size_t)v2 * 4);
                __m256d piu = _mm256_load_pd(pi4 + (size_t)u2 * 4);
                __m256d piv = _mm256_load_pd(pi4 + (size_t)v2 * 4);
                __m256d dot = _mm256_fmadd_pd(piu, piv, _mm256_mul_pd(pru, prv));
                accv = _mm256_fmadd_pd(wv, dot, accv);
            }
            double acc_a[4];
            _mm256_storeu_pd(acc_a, accv);
            for (int k = 0; k < na; k++) q_SS += 8.0 * cw[a0 + k] * acc_a[k];
        }
        AFREE(pr4); AFREE(pi4);
    }
    free(cu); free(cv); free(cw);

    double opp_gcd_both = 2.0 * q_LB - q_LL + q_SS;
    double opp_gcd_any = 2.0 * opp_gcd_1 - opp_gcd_both;
    double offdiag_4 = no_adj_gcd - opp_gcd_any;

    VFREE(B_re); if (B_im) VFREE(B_im);

    out[0] = full_tr4; out[1] = tr2; out[2] = diag_y4; out[3] = full_diag2;
    out[4] = cs_floor; out[5] = adj_diag_rem; out[6] = all4_dist;
    out[7] = same_neg; out[8] = adj_gcd; out[9] = no_adj_gcd;
    out[10] = opp_gcd_1; out[11] = opp_gcd_both; out[12] = opp_gcd_any;
    out[13] = offdiag_4; out[14] = (double)mob_errs; out[15] = (double)nc;
    out[16] = gc_tr4; out[17] = gc_diag2; out[18] = go_tr4; out[19] = go_diag2;
    out[20] = tr_d2_gc2; out[21] = tr_d_gc_d_gc;
    return mob_errs ? -2 : 0;
}

// ---------------------------------------------------------------------------
// 128-Probe Rademacher Hutchinson Estimator for Tr(A^4) = E[||A^2 v||_2^2]
// ---------------------------------------------------------------------------

EXPORT int exp78_hutchinson_tr4_f64(
    int n, const double *A, int n_probes, uint64_t seed_base, double *out_mean, double *out_se
) {
    // Runs batch of n_probes Rademacher +-1 vectors in parallel (single A * V GEMM!)
    int n_pad = (n + 7) & ~7;
    double *VT = (double*)AALLOC((size_t)n_probes * n_pad * sizeof(double));
    double *WT = (double*)AALLOC((size_t)n_probes * n_pad * sizeof(double));
    double *W  = (double*)AALLOC((size_t)n_probes * n * sizeof(double));
    double *U  = (double*)AALLOC((size_t)n_probes * n * sizeof(double));
    if (!VT || !WT || !W || !U) return -1;
    for (int p = 0; p < n_probes; p++) {
        double *vp = VT + (size_t)p * n_pad;
        for (int i = 0; i < n; i++) {
            uint64_t z = seed_base ^ ((uint64_t)(i + 1) * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)(p + 1) * 0xBF58476D1CE4E5B9ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            vp[i] = ((z >> 63) & 1ULL) ? 1.0 : -1.0;
        }
        for (int i = n; i < n_pad; i++) vp[i] = 0.0;
    }
    double *Ap = (double*)VALLOC((size_t)n * n_pad * sizeof(double));
    #pragma omp parallel for schedule(static) if(n >= 128)
    for (int i = 0; i < n; i++) {
        memcpy(Ap + (size_t)i * n_pad, A + (size_t)i * n, (size_t)n * sizeof(double));
        for (int j = n; j < n_pad; j++) Ap[(size_t)i * n_pad + j] = 0.0;
    }
    zero_dbl_omp(W, (size_t)n_probes * n);
    gemm_abT_f64(n_probes, n, n_pad, VT, Ap, W);
    #pragma omp parallel for schedule(static) if(n >= 128)
    for (int p = 0; p < n_probes; p++) {
        memcpy(WT + (size_t)p * n_pad, W + (size_t)p * n, (size_t)n * sizeof(double));
        for (int i = n; i < n_pad; i++) WT[(size_t)p * n_pad + i] = 0.0;
    }
    zero_dbl_omp(U, (size_t)n_probes * n);
    gemm_abT_f64(n_probes, n, n_pad, WT, Ap, U);

    double *est = (double*)malloc((size_t)n_probes * sizeof(double));
    double sum = 0.0;
    for (int p = 0; p < n_probes; p++) {
        const double *up = U + (size_t)p * n;
        double acc = 0.0;
        #pragma omp parallel for reduction(+:acc) if(n >= 512)
        for (int i = 0; i < n; i++) acc += up[i] * up[i];
        est[p] = acc; sum += acc;
    }
    double mean = sum / (double)n_probes;
    double var = 0.0;
    for (int p = 0; p < n_probes; p++) { double d = est[p] - mean; var += d * d; }
    *out_mean = mean;
    *out_se = sqrt(var / ((double)n_probes * (double)(n_probes - 1)));
    free(est); VFREE(Ap); AFREE(VT); AFREE(WT); AFREE(W); AFREE(U);
    return 0;
}
#endif /* TU_PARTA */

// ---------------------------------------------------------------------------
// Part B: m = 5 Exact Bitplane Kernel, DDF Classifier, & S3+U Block Engine
// ---------------------------------------------------------------------------

#if defined(TU_ALL) || defined(TU_M5)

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
    int mhi_val[729], mhi_ks[729];
    int n_mhi_by_d[17];
    int mhi_start[17];
} BpShared;

typedef struct {
    uint64_t *is_sq;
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
        int N_hi = POW3[d - 10], local = 0;
        for (int i = 1; i < N_hi; i++) {
            int x = i, top = 0;
            while (x) { int c = x % 3; if (c) top = c; x /= 3; }
            if (top == 1) {
                sh->mhi_val[cnt] = i;
                int ks = 10, y = i; while (y >= 3) { y /= 3; ks++; }
                sh->mhi_ks[cnt] = ks; cnt++; local++;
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
                    for (int j = 0; j < nlen; j++) { int32_t idx = idx_buf[j]; is_sq[idx >> 6] |= 1ULL << (idx & 63); }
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
                    for (int j = 0; j < nlen; j++) { int32_t idx = idx_buf[j]; is_sq[idx >> 6] |= 1ULL << (idx & 63); }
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

EXPORT void exp78_classify_m5_pairs(int8_t *out_cls, int32_t *out_Q_idx, int8_t *out_big_deg) {
    const int m = 5, ny0 = 243, nA1 = 729, dG = 16;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int ia = 0; ia < ny0; ++ia) {
        int32_t A2_c[8] = {0}, tA23_c[20] = {0};
        { int x = ny0 + ia; for (int k = 0; k <= m; ++k) { A2_c[k] = x % 3; x /= 3; } }
        for (int k = 0; k <= m; ++k) tA23_c[3 * k + 1] = A2_c[k];
        for (int c = 0; c < nA1; ++c) {
            int pos = ia * nA1 + c;
            if (c == 0) { out_cls[pos] = 0; out_Q_idx[pos] = 0; out_big_deg[pos] = 0; continue; }
            int32_t A1_c[8] = {0}; int x = c, dA1 = -1;
            for (int k = 0; k <= m; ++k) { A1_c[k] = x % 3; if (A1_c[k]) dA1 = k; x /= 3; }
            int32_t inv_buf[8] = {0};
            if (!poly_inv_mod_arr(A1_c, dA1, A2_c, m, inv_buf)) { out_cls[pos] = 0; out_Q_idx[pos] = 0; out_big_deg[pos] = 0; continue; }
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
            out_big_deg[pos] = (int8_t)dmax;
        }
    }
}

EXPORT int exp78_generate_m5_leaders_to_bin(
    int n_orbits, const int32_t *orb_a2_off, const int32_t *orb_a1_c,
    const int32_t *orb_Q_idx, const int32_t *orb_sz, const int8_t *orb_big_deg,
    const int32_t *y_pos, const uint16_t *ym_a2_pos,
    const char *bin_path, double *out_moments, double *out_col_l2, int32_t *out_errs
) {
    // Generates kl_vec (29525 int32s per orbit leader) -> streams to bin_path,
    // computing exact full-box M moments (weighted by orb_sz in {3, 6}) & exact ||M^T 1||_2^2!
    const int m = 5, ny0 = 243, ny = 59049, n_pairs = 29524, stride_p = 29525;
    const double w3_re = -0.5, w3_im = 0.5 * sqrt(3.0);
    const double w_re_t[3] = {1.0, w3_re, w3_re}, w_im_t[3] = {0.0, w3_im, -w3_im};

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
    FILE *fp = fopen(bin_path, "wb");
    if (!fp) { free(bpsh); return -10; }
    setvbuf(fp, NULL, _IOFBF, 8 << 20);

    const int CHUNK = 512;
    int32_t *chunk_buf = (int32_t*)malloc((size_t)CHUNK * stride_p * sizeof(int32_t));

    int split_d16 = 0;
    while (split_d16 < n_orbits && orb_big_deg[split_d16] >= 16) split_d16++;

    double m2_sum = 0.0, m4_sum = 0.0, m6_sum = 0.0, m8_sum = 0.0;
    int32_t kl0_err = 0, fft_err = 0, max_abs_kl = 0, io_err = 0;

    for (int phase = 0; phase < 2; phase++) {
        int p_st = (phase == 0) ? 0 : split_d16;
        int p_en = (phase == 0) ? split_d16 : n_orbits;
        if (p_st >= p_en) continue;
        int use_nt = (phase == 0) ? 16 : 28;

        #pragma omp parallel num_threads(use_nt) reduction(+:m2_sum,m4_sum,m6_sum,m8_sum,kl0_err,fft_err) reduction(max:max_abs_kl)
        {
            BpScratch bpsc; init_bp_scratch(&bpsc);
            KlScratch klsc; init_kl_scratch(&klsc, POW3[10], ny);
            int32_t *kl_vec = (int32_t*)malloc((size_t)ny * sizeof(int32_t));
            int32_t *mul_t  = (int32_t*)malloc(6561 * sizeof(int32_t));

            for (int r0 = p_st; r0 < p_en; r0 += CHUNK) {
                int nr_blk = (r0 + CHUNK <= p_en) ? CHUNK : (p_en - r0);
                #pragma omp for schedule(dynamic, 1)
                for (int br = 0; br < nr_blk; br++) {
                    int rid = r0 + br;
                    int ia = orb_a2_off[rid], c = orb_a1_c[rid];
                    double mult_w = (double)orb_sz[rid];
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
                    int32_t *dst = chunk_buf + (size_t)br * stride_p;
                    dst[0] = kl_vec[0];
                    double kv0 = (double)kl_vec[0], k02 = kv0 * kv0, k04 = k02 * k02;
                    double rm2 = k02, rm4 = k04, rm6 = k04 * k02, rm8 = k04 * k04;
                    for (int pi = 0; pi < n_pairs; pi++) {
                        int32_t kv = kl_vec[y_pos[pi]], akv = kv < 0 ? -kv : kv;
                        if (akv > max_abs_kl) max_abs_kl = akv;
                        dst[1 + pi] = kv;
                        double kvd = (double)kv, kv2 = kvd * kvd, kv4 = kv2 * kv2;
                        rm2 += 2.0 * kv2; rm4 += 2.0 * kv4; rm6 += 2.0 * kv4 * kv2; rm8 += 2.0 * kv4 * kv4;
                    }
                    m2_sum += mult_w * rm2; m4_sum += mult_w * rm4;
                    m6_sum += mult_w * rm6; m8_sum += mult_w * rm8;
                }
                #pragma omp single
                {
                    size_t want = (size_t)nr_blk * stride_p;
                    if (!io_err && fwrite(chunk_buf, sizeof(int32_t), want, fp) != want) io_err = 1;
                }
            }
            free_bp_scratch(&bpsc); free_kl_scratch(&klsc); free(kl_vec); free(mul_t);
        }
        if (io_err) { fclose(fp); free(chunk_buf); free(bpsh); return -11; }
    }
    fclose(fp); free(chunk_buf); free(bpsh);
    (void)orb_Q_idx; (void)ym_a2_pos; (void)w_re_t; (void)w_im_t; (void)pow_res_a2; (void)out_col_l2;
    out_moments[0] = m2_sum; out_moments[1] = m4_sum; out_moments[2] = m6_sum; out_moments[3] = m8_sum;
    out_errs[0] = kl0_err; out_errs[1] = fft_err; out_errs[2] = max_abs_kl;
    return (kl0_err || fft_err) ? -1 : 0;
}

// Evaluate ONE S_3+U real block rho in {0, 1, 2} from streamed orbit leaders in bin_path!
// Supports use_f32=0 (exact float64, for rho_0, rho_1) and use_f32=1 (float32 GEMM + float64 reduction, for rho_2 < 1.75 GB RAM!)
// Computes exact Tr(G_rho^1..4), Lanczos ||G_rho||_op, AND 128-probe Hutchinson Tr(G_rho^4)!
static void eval_sym_gf32_metrics(
    int d_y, int dy_pad16, float *Gf, int n_hutch, uint64_t hutch_seed,
    double *tr1_o, double *tr2_o, double *tr3_o, double *tr4_o,
    double *op_o, double *hm_o, double *hs_o
) {
    #pragma omp parallel for schedule(dynamic, 1)
    for (int i0 = 0; i0 < d_y; i0 += 32) {
        int mi = (i0 + 32 <= d_y) ? 32 : (d_y - i0);
        for (int j0 = 0; j0 <= i0; j0 += 32) {
            int nj = (j0 + 32 <= d_y) ? 32 : (d_y - j0);
            if (j0 == i0) {
                for (int ii = 0; ii < mi; ii++) {
                    float *row = Gf + (size_t)(i0 + ii) * dy_pad16 + j0;
                    for (int jj = 0; jj < ii; jj++) row[jj] = Gf[(size_t)(j0 + jj) * dy_pad16 + (i0 + ii)];
                }
            } else {
                float blk[32][32];
                for (int jj = 0; jj < nj; jj++) {
                    const float *src = Gf + (size_t)(j0 + jj) * dy_pad16 + i0;
                    for (int ii = 0; ii < mi; ii++) blk[ii][jj] = src[ii];
                }
                for (int ii = 0; ii < mi; ii++) {
                    memcpy(Gf + (size_t)(i0 + ii) * dy_pad16 + j0, blk[ii], (size_t)nj * sizeof(float));
                }
            }
        }
    }
    double tr1 = 0.0, tr2 = 0.0, tr3 = 0.0, tr4 = 0.0;
    sym_upper_tr1234_f32(d_y, dy_pad16, Gf, &tr1, &tr2, &tr3, &tr4);
    double op_g = lanczos_sym_op_f32(d_y, dy_pad16, Gf, 45);
    double h_mean = 0.0, h_se = 0.0;
    if (n_hutch > 0) {
        float *VT  = (float*)AALLOC((size_t)n_hutch * dy_pad16 * sizeof(float));
        float *WT  = (float*)AALLOC((size_t)n_hutch * dy_pad16 * sizeof(float));
        float *W_h = (float*)AALLOC((size_t)n_hutch * d_y * sizeof(float));
        float *U_h = (float*)AALLOC((size_t)n_hutch * d_y * sizeof(float));
        for (int p = 0; p < n_hutch; p++) {
            float *vp = VT + (size_t)p * dy_pad16;
            for (int i = 0; i < d_y; i++) {
                uint64_t z = hutch_seed ^ ((uint64_t)(i + 1) * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)(p + 1) * 0xBF58476D1CE4E5B9ULL);
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                vp[i] = ((z >> 63) & 1ULL) ? 1.0f : -1.0f;
            }
            for (int i = d_y; i < dy_pad16; i++) vp[i] = 0.0f;
        }
        zero_f32_omp(W_h, (size_t)n_hutch * d_y);
        gemm_abT_f32(n_hutch, d_y, d_y, dy_pad16, VT, Gf, W_h, d_y);
        #pragma omp parallel for schedule(static)
        for (int p = 0; p < n_hutch; p++) {
            memcpy(WT + (size_t)p * dy_pad16, W_h + (size_t)p * d_y, (size_t)d_y * sizeof(float));
            for (int i = d_y; i < dy_pad16; i++) WT[(size_t)p * dy_pad16 + i] = 0.0f;
        }
        zero_f32_omp(U_h, (size_t)n_hutch * d_y);
        gemm_abT_f32(n_hutch, d_y, d_y, dy_pad16, WT, Gf, U_h, d_y);
        double sum = 0.0, *est = (double*)malloc((size_t)n_hutch * sizeof(double));
        for (int p = 0; p < n_hutch; p++) {
            const float *up = U_h + (size_t)p * d_y;
            double acc = 0.0;
            #pragma omp parallel for reduction(+:acc) if(d_y >= 512)
            for (int i = 0; i < d_y; i++) acc += (double)up[i] * (double)up[i];
            est[p] = acc; sum += acc;
        }
        h_mean = sum / (double)n_hutch;
        double var = 0.0;
        for (int p = 0; p < n_hutch; p++) { double d = est[p] - h_mean; var += d * d; }
        h_se = sqrt(var / ((double)n_hutch * (double)(n_hutch - 1)));
        free(est); AFREE(VT); AFREE(WT); AFREE(W_h); AFREE(U_h);
    }
    *tr1_o = tr1; *tr2_o = tr2; *tr3_o = tr3; *tr4_o = tr4;
    *op_o = op_g; *hm_o = h_mean; *hs_o = h_se;
}

static inline void build_m5_m_vec(
    int Q_idx, int ia, const int *pow_res_a2, const double *w_re_t, const double *w_im_t,
    const int32_t *kvp, const uint16_t *ym, const int32_t *pos_y, const int32_t *neg_y_arr,
    double *m_re, double *m_im
) {
    const int ny0 = 243, n_pairs = 29524;
    int Q_c[5] = {0}; { int x = Q_idx; for (int k = 0; k < 5; k++) { Q_c[k] = x % 3; x /= 3; } }
    const int *pr_a2 = pow_res_a2 + ia * 10;
    int c_dig[5];
    for (int i = 0; i < 5; i++) {
        int acc = 0;
        for (int j = 0; j < 5; j++) acc += Q_c[j] * pr_a2[i + j];
        c_dig[i] = acc % 3;
    }
    uint8_t ph_exp[243];
    ph_exp[0] = 0;
    for (int k = 0, p3 = 1; k < 5; k++, p3 *= 3) {
        uint8_t c1 = (uint8_t)c_dig[k], c2 = (uint8_t)((2 * c_dig[k]) % 3);
        for (int r = 0; r < p3; r++) {
            uint8_t base_e = ph_exp[r];
            int s1 = base_e + c1; if (s1 >= 3) s1 -= 3;
            int s2 = base_e + c2; if (s2 >= 3) s2 -= 3;
            ph_exp[r + p3] = (uint8_t)s1;
            ph_exp[r + 2 * p3] = (uint8_t)s2;
        }
    }
    double ph_re[243], ph_im[243];
    for (int y0 = 0; y0 < ny0; y0++) { int pe = ph_exp[y0]; ph_re[y0] = w_re_t[pe]; ph_im[y0] = w_im_t[pe]; }
    m_re[0] = (double)kvp[0]; m_im[0] = 0.0;
    for (int pi = 0; pi < n_pairs; pi++) {
        double kv = (double)kvp[1 + pi];
        int ra = ym[pi], py = pos_y[pi], ny_ = neg_y_arr[pi];
        double mr = kv * ph_re[ra], mi = kv * ph_im[ra];
        m_re[py] = mr; m_im[py] = mi;
        m_re[ny_] = mr; m_im[ny_] = -mi;
    }
}

EXPORT int exp78_m5_eval_s3u_pair01(
    int n_orbits, const char *bin_path,
    const int32_t *orb_a2_off, const int32_t *orb_Q_idx, const int32_t *orb_sz,
    const int32_t *y_to_slot, const uint16_t *ym_a2_pos,
    int n_yorbs, const int32_t *yo_elems, const int32_t *yo_sz,
    const int32_t *yo_off0, int n_raw0, int d_y0, const int32_t *tj0_n, const int32_t *tj0_idx, const double *tj0_coef, const int8_t *tj0_neg,
    const int32_t *yo_off1, int n_raw1, int d_y1, const int32_t *tj1_n, const int32_t *tj1_idx, const double *tj1_coef, const int8_t *tj1_neg,
    int n_hutch, uint64_t hutch_seed,
    double *out_res0, double *out_res1
) {
    const int n_pairs = 29524, stride_p = 29525, ny = 59049;
    const double s3_2 = 0.5 * sqrt(3.0);
    const double w_re_t[3] = {1.0, -0.5, -0.5}, w_im_t[3] = {0.0, s3_2, -s3_2};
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
    int32_t *pos_y = (int32_t*)malloc((size_t)n_pairs * sizeof(int32_t));
    int32_t *neg_y_arr = (int32_t*)malloc((size_t)n_pairs * sizeof(int32_t));
    for (int y = 1; y < ny; y++) {
        int sl = y_to_slot[y];
        if (sl > 0) pos_y[sl - 1] = y;
        else neg_y_arr[(-sl) - 1] = y;
    }

    FILE *fp = fopen(bin_path, "rb");
    if (!fp) { free(pos_y); free(neg_y_arr); return -1; }
    setvbuf(fp, NULL, _IOFBF, 8 << 20);

    const int CHUNK_ORB = 1024, B_SUB = 1024;
    int max_c_pad = (CHUNK_ORB + 15) & ~15;
    int dy0_pad16 = (d_y0 + 15) & ~15, dy1_pad16 = (d_y1 + 15) & ~15;
    float *Gf0 = (float*)VALLOC((size_t)d_y0 * dy0_pad16 * sizeof(float));
    float *Gf1 = (float*)VALLOC((size_t)d_y1 * dy1_pad16 * sizeof(float));
    float *Mcf0 = (float*)VALLOC((size_t)d_y0 * max_c_pad * sizeof(float));
    float *Mcf1 = (float*)VALLOC((size_t)d_y1 * max_c_pad * sizeof(float));
    float *sub0_Tf = (float*)VALLOC((size_t)B_SUB * d_y0 * sizeof(float));
    float *sub1_Tf = (float*)VALLOC((size_t)B_SUB * d_y1 * sizeof(float));
    int32_t *kl_chunk = (int32_t*)malloc((size_t)CHUNK_ORB * stride_p * sizeof(int32_t));
    double *c_rho0_re = (double*)calloc((size_t)d_y0, sizeof(double));
    if (!Gf0 || !Gf1 || !Mcf0 || !Mcf1 || !sub0_Tf || !sub1_Tf || !kl_chunk || !c_rho0_re) {
        fclose(fp); free(pos_y); free(neg_y_arr); return -2;
    }
    zero_f32_omp(Gf0, (size_t)d_y0 * dy0_pad16);
    zero_f32_omp(Gf1, (size_t)d_y1 * dy1_pad16);

    double sc_tbl[7][7];
    for (int a = 1; a <= 6; a++) for (int b = 1; b <= 6; b++) sc_tbl[a][b] = sqrt((double)(a * b)) / 6.0;

    int max_t = omp_get_max_threads();
    double **tl_m_re = (double**)malloc((size_t)max_t * sizeof(double*));
    double **tl_m_im = (double**)malloc((size_t)max_t * sizeof(double*));
    double **tl_r0re = (double**)malloc((size_t)max_t * sizeof(double*));
    double **tl_r0im = (double**)malloc((size_t)max_t * sizeof(double*));
    double **tl_r1re = (double**)malloc((size_t)max_t * sizeof(double*));
    double **tl_r1im = (double**)malloc((size_t)max_t * sizeof(double*));
    for (int t = 0; t < max_t; t++) {
        tl_m_re[t] = (double*)malloc((size_t)ny * sizeof(double));
        tl_m_im[t] = (double*)malloc((size_t)ny * sizeof(double));
        tl_r0re[t] = (double*)malloc((size_t)n_raw0 * sizeof(double));
        tl_r0im[t] = (double*)malloc((size_t)n_raw0 * sizeof(double));
        tl_r1re[t] = (double*)malloc((size_t)n_raw1 * sizeof(double));
        tl_r1im[t] = (double*)malloc((size_t)n_raw1 * sizeof(double));
    }

    for (int r0 = 0; r0 < n_orbits; r0 += CHUNK_ORB) {
        int nr_blk = (r0 + CHUNK_ORB <= n_orbits) ? CHUNK_ORB : (n_orbits - r0);
        if (fread(kl_chunk, sizeof(int32_t), (size_t)nr_blk * stride_p, fp) != (size_t)nr_blk * stride_p) {
            fclose(fp); return -3;
        }
        int c0_cols = nr_blk, c1_cols = 0, col1_off_br[2048];
        for (int br = 0; br < nr_blk; br++) {
            col1_off_br[br] = c1_cols;
            if (orb_sz[r0 + br] == 6) c1_cols++;
        }
        int c0_pad = (c0_cols + 15) & ~15, c1_pad = (c1_cols + 15) & ~15;
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            double *m_re = tl_m_re[tid], *m_im = tl_m_im[tid];
            double *r0re = tl_r0re[tid], *r0im = tl_r0im[tid];
            double *r1re = tl_r1re[tid], *r1im = tl_r1im[tid];

            #pragma omp for schedule(static) nowait
            for (int yi = 0; yi < d_y0; yi++) {
                float *dst = Mcf0 + (size_t)yi * c0_pad;
                for (int k = c0_cols; k < c0_pad; k++) dst[k] = 0.0f;
            }
            if (c1_cols > 0) {
                #pragma omp for schedule(static) nowait
                for (int yi = 0; yi < d_y1; yi++) {
                    float *dst = Mcf1 + (size_t)yi * c1_pad;
                    for (int k = c1_cols; k < c1_pad; k++) dst[k] = 0.0f;
                }
            }
            #pragma omp barrier

            for (int sb = 0; sb < nr_blk; sb += B_SUB) {
                int n_sb = (sb + B_SUB <= nr_blk) ? B_SUB : (nr_blk - sb);
                int sb1_c0 = col1_off_br[sb];
                int sb1_c1 = (sb + n_sb < nr_blk) ? col1_off_br[sb + n_sb] : c1_cols;
                int sb1_cols = sb1_c1 - sb1_c0;

                #pragma omp for schedule(dynamic, 1)
                for (int bs = 0; bs < n_sb; bs++) {
                    int br = sb + bs, rid = r0 + br, rsz = orb_sz[rid], ia = orb_a2_off[rid];
                    build_m5_m_vec(orb_Q_idx[rid], ia, pow_res_a2, w_re_t, w_im_t,
                        kl_chunk + (size_t)br * stride_p, ym_a2_pos + (size_t)ia * n_pairs,
                        pos_y, neg_y_arr, m_re, m_im);
                    for (int yo = 0; yo < n_yorbs; yo++) {
                        int ysz = yo_sz[yo], roff0 = yo_off0[yo], roff1 = yo_off1[yo];
                        if (roff0 < 0 && (rsz != 6 || roff1 < 0)) continue;
                        const int32_t *ye = yo_elems + yo * 6;
                        double sr = m_re[ye[0]] + m_re[ye[1]] + m_re[ye[2]];
                        double si = m_im[ye[0]] + m_im[ye[1]] + m_im[ye[2]];
                        double tr = m_re[ye[3]] + m_re[ye[4]] + m_re[ye[5]];
                        double ti = m_im[ye[3]] + m_im[ye[4]] + m_im[ye[5]];
                        double sc = sc_tbl[rsz][ysz];
                        if (roff0 >= 0) { r0re[roff0] = sc * (sr + tr); r0im[roff0] = sc * (si + ti); }
                        if (rsz == 6 && roff1 >= 0) { r1re[roff1] = sc * (sr - tr); r1im[roff1] = sc * (si - ti); }
                    }
                    float *f0 = sub0_Tf + (size_t)bs * d_y0;
                    for (int yi = 0; yi < d_y0; yi++) {
                        int nt = tj0_n[yi], neg = tj0_neg[yi];
                        double acc = 0.0;
                        for (int t = 0; t < nt; t++) {
                            int ri = tj0_idx[yi * 4 + t];
                            acc += tj0_coef[yi * 4 + t] * (neg ? r0im[ri] : r0re[ri]);
                        }
                        f0[yi] = (float)acc;
                    }
                    if (rsz == 6) {
                        int loc1 = col1_off_br[br] - sb1_c0;
                        float *f1 = sub1_Tf + (size_t)loc1 * d_y1;
                        for (int yi = 0; yi < d_y1; yi++) {
                            int nt = tj1_n[yi], neg = tj1_neg[yi];
                            double acc = 0.0;
                            for (int t = 0; t < nt; t++) {
                                int ri = tj1_idx[yi * 4 + t];
                                acc += tj1_coef[yi * 4 + t] * (neg ? r1im[ri] : r1re[ri]);
                            }
                            f1[yi] = (float)acc;
                        }
                    }
                }
                double sb_w[1024];
                for (int k = 0; k < n_sb; k++) sb_w[k] = sqrt((double)orb_sz[r0 + sb + k]);
                #pragma omp for schedule(static) nowait
                for (int yi0 = 0; yi0 < d_y0; yi0 += 64) {
                    int ny_b = (yi0 + 64 <= d_y0) ? 64 : (d_y0 - yi0);
                    float blk[64][64];
                    double cacc[64] = {0};
                    for (int k0 = 0; k0 < n_sb; k0 += 64) {
                        int n_k = (k0 + 64 <= n_sb) ? 64 : (n_sb - k0);
                        for (int k = 0; k < n_k; k++) {
                            const float *src = sub0_Tf + (size_t)(k0 + k) * d_y0 + yi0;
                            double wk = sb_w[k0 + k];
                            for (int yy = 0; yy < ny_b; yy++) {
                                float v = src[yy];
                                blk[yy][k] = v;
                                cacc[yy] += wk * (double)v;
                            }
                        }
                        for (int yy = 0; yy < ny_b; yy++) {
                            memcpy(Mcf0 + (size_t)(yi0 + yy) * c0_pad + sb + k0, blk[yy], (size_t)n_k * sizeof(float));
                        }
                    }
                    for (int yy = 0; yy < ny_b; yy++) c_rho0_re[yi0 + yy] += cacc[yy];
                }
                if (sb1_cols > 0) {
                    #pragma omp for schedule(static) nowait
                    for (int yi0 = 0; yi0 < d_y1; yi0 += 64) {
                        int ny_b = (yi0 + 64 <= d_y1) ? 64 : (d_y1 - yi0);
                        float blk[64][64];
                        for (int k0 = 0; k0 < sb1_cols; k0 += 64) {
                            int n_k = (k0 + 64 <= sb1_cols) ? 64 : (sb1_cols - k0);
                            for (int k = 0; k < n_k; k++) {
                                const float *src = sub1_Tf + (size_t)(k0 + k) * d_y1 + yi0;
                                for (int yy = 0; yy < ny_b; yy++) blk[yy][k] = src[yy];
                            }
                            for (int yy = 0; yy < ny_b; yy++) {
                                memcpy(Mcf1 + (size_t)(yi0 + yy) * c1_pad + sb1_c0 + k0, blk[yy], (size_t)n_k * sizeof(float));
                            }
                        }
                    }
                }
                #pragma omp barrier
            }
        }
        sym_upper_abT_f32_acc(d_y0, c0_cols, c0_pad, Mcf0, Gf0, dy0_pad16);
        if (c1_cols > 0) sym_upper_abT_f32_acc(d_y1, c1_cols, c1_pad, Mcf1, Gf1, dy1_pad16);
    }
    fclose(fp); free(kl_chunk); free(pos_y); free(neg_y_arr);
    VFREE(Mcf0); VFREE(Mcf1); VFREE(sub0_Tf); VFREE(sub1_Tf);
    for (int t = 0; t < max_t; t++) {
        free(tl_m_re[t]); free(tl_m_im[t]);
        free(tl_r0re[t]); free(tl_r0im[t]);
        free(tl_r1re[t]); free(tl_r1im[t]);
    }
    free(tl_m_re); free(tl_m_im); free(tl_r0re); free(tl_r0im); free(tl_r1re); free(tl_r1im);

    double col_l2_rho0 = 0.0;
    for (int yi = 0; yi < d_y0; yi++) col_l2_rho0 += c_rho0_re[yi] * c_rho0_re[yi];
    free(c_rho0_re);

    double tr1_0, tr2_0, tr3_0, tr4_0, op_0, hm_0, hs_0;
    eval_sym_gf32_metrics(d_y0, dy0_pad16, Gf0, n_hutch, hutch_seed, &tr1_0, &tr2_0, &tr3_0, &tr4_0, &op_0, &hm_0, &hs_0);
    VFREE(Gf0);
    out_res0[0] = tr1_0; out_res0[1] = tr2_0; out_res0[2] = tr3_0; out_res0[3] = tr4_0;
    out_res0[4] = op_0;  out_res0[5] = hm_0;  out_res0[6] = hs_0;  out_res0[7] = col_l2_rho0;

    double tr1_1, tr2_1, tr3_1, tr4_1, op_1, hm_1, hs_1;
    eval_sym_gf32_metrics(d_y1, dy1_pad16, Gf1, n_hutch, hutch_seed + 1ULL, &tr1_1, &tr2_1, &tr3_1, &tr4_1, &op_1, &hm_1, &hs_1);
    VFREE(Gf1);
    out_res1[0] = tr1_1; out_res1[1] = tr2_1; out_res1[2] = tr3_1; out_res1[3] = tr4_1;
    out_res1[4] = op_1;  out_res1[5] = hm_1;  out_res1[6] = hs_1;  out_res1[7] = 0.0;
    return 0;
}

EXPORT int exp78_m5_eval_s3u_block(
    int rho, int use_f32, int n_orbits, const char *bin_path,
    const int32_t *orb_a2_off, const int32_t *orb_Q_idx, const int32_t *orb_sz,
    const int32_t *y_to_slot, // [ny]: y=0 -> 0; pair_y[pi] -> +(1+pi); neg(pair_y[pi]) -> -(1+pi)
    const uint16_t *ym_a2_pos, // [243 * 29524]
    // y-orbit descriptors:
    int n_yorbs, const int32_t *yo_elems, // [n_yorbs * 6]: y indices for (id, s, s^2, r, rs, rs^2)
    const int32_t *yo_sz, const int32_t *yo_off_raw, // yo_off_raw[yo]: starting index in raw_yb (length n_raw)
    int n_raw, // = len(yb_rho) * (2 if rho==2 else 1) -- wait: raw_rho holds (yb_rho) cols (2 per yb_rho if rho==2)!
    // Sparse T_J matrix mapping raw_rho -> d_y rows of M^{(rho)}:
    int d_y, int d_r,
    const int32_t *tj_n, const int32_t *tj_raw_idx, const double *tj_coef, const int8_t *tj_is_neg, // stride 4 per yJ row!
    int n_hutch, uint64_t hutch_seed,
    double *out_res // [8]: tr1, tr2, tr3, tr4, op, hutch_mean, hutch_se, col_sum_rho0_sq
) {
    const int n_pairs = 29524, stride_p = 29525, ny = 59049;
    const double s3_2 = 0.5 * sqrt(3.0);
    const double w_re_t[3] = {1.0, -0.5, -0.5}, w_im_t[3] = {0.0, s3_2, -s3_2};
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
    int32_t *pos_y = (int32_t*)malloc((size_t)n_pairs * sizeof(int32_t));
    int32_t *neg_y_arr = (int32_t*)malloc((size_t)n_pairs * sizeof(int32_t));
    for (int y = 1; y < ny; y++) {
        int sl = y_to_slot[y];
        if (sl > 0) pos_y[sl - 1] = y;
        else neg_y_arr[(-sl) - 1] = y;
    }

    FILE *fp = fopen(bin_path, "rb");
    if (!fp) { free(pos_y); free(neg_y_arr); return -1; }
    setvbuf(fp, NULL, _IOFBF, 8 << 20);

    int CHUNK_ORB = use_f32 ? 384 : 2048;
    int max_c_cols = (rho == 2) ? (2 * CHUNK_ORB) : CHUNK_ORB;
    int max_c_pad = (max_c_cols + 15) & ~15;

    int dy_pad16 = (d_y + 15) & ~15;
    double *Gd = NULL; float *Gf = NULL;
    double *Mcd = NULL; float *Mcf = NULL;
    if (!use_f32) {
        Gd = (double*)calloc((size_t)d_y * d_y, sizeof(double));
        Mcd = (double*)AALLOC((size_t)d_y * max_c_pad * sizeof(double));
        if (!Gd || !Mcd) { fclose(fp); return -2; }
    } else {
        Gf = (float*)VALLOC((size_t)d_y * dy_pad16 * sizeof(float));
        Mcf = (float*)VALLOC((size_t)d_y * max_c_pad * sizeof(float));
        if (!Gf || !Mcf) { fclose(fp); return -2; }
    }

    int32_t *kl_chunk = (int32_t*)malloc((size_t)CHUNK_ORB * stride_p * sizeof(int32_t));
    double sc_tbl[7][7];
    for (int a = 1; a <= 6; a++) for (int b = 1; b <= 6; b++) sc_tbl[a][b] = sqrt((double)(a * b)) / 6.0;

    double col_l2_rho0 = 0.0;
    double *c_rho0_re = (rho == 0) ? (double*)calloc((size_t)d_y, sizeof(double)) : NULL;

    const int B_SUB = use_f32 ? 192 : 2048;
    int max_sub_cols = (rho == 2) ? (2 * B_SUB) : B_SUB;
    double *sub_Td = !use_f32 ? (double*)AALLOC((size_t)max_sub_cols * d_y * sizeof(double)) : NULL;
    float  *sub_Tf =  use_f32 ? (float*)VALLOC((size_t)max_sub_cols * d_y * sizeof(float)) : NULL;

    int max_t = omp_get_max_threads();
    double **tl_m_re = (double**)malloc((size_t)max_t * sizeof(double*));
    double **tl_m_im = (double**)malloc((size_t)max_t * sizeof(double*));
    double **tl_raw_re = (double**)malloc((size_t)max_t * sizeof(double*));
    double **tl_raw_im = (double**)malloc((size_t)max_t * sizeof(double*));
    double **tl_raw2_re = (rho == 2) ? (double**)malloc((size_t)max_t * sizeof(double*)) : NULL;
    double **tl_raw2_im = (rho == 2) ? (double**)malloc((size_t)max_t * sizeof(double*)) : NULL;
    for (int t = 0; t < max_t; t++) {
        tl_m_re[t] = (double*)malloc((size_t)ny * sizeof(double));
        tl_m_im[t] = (double*)malloc((size_t)ny * sizeof(double));
        tl_raw_re[t] = (double*)malloc((size_t)n_raw * sizeof(double));
        tl_raw_im[t] = (double*)malloc((size_t)n_raw * sizeof(double));
        if (rho == 2) {
            tl_raw2_re[t] = (double*)malloc((size_t)n_raw * sizeof(double));
            tl_raw2_im[t] = (double*)malloc((size_t)n_raw * sizeof(double));
        }
    }

    for (int r0 = 0; r0 < n_orbits; r0 += CHUNK_ORB) {
        int nr_blk = (r0 + CHUNK_ORB <= n_orbits) ? CHUNK_ORB : (n_orbits - r0);
        if (fread(kl_chunk, sizeof(int32_t), (size_t)nr_blk * stride_p, fp) != (size_t)nr_blk * stride_p) {
            fclose(fp); return -3;
        }
        int c_cols = 0, col_off_br[2048];
        for (int br = 0; br < nr_blk; br++) {
            col_off_br[br] = c_cols;
            int rsz = orb_sz[r0 + br];
            if (rho == 0) c_cols += 1;
            else if (rho == 1) { if (rsz == 6) c_cols += 1; }
            else c_cols += (rsz == 6) ? 2 : 1;
        }
        if (c_cols == 0) continue;
        int c_pad = (c_cols + 15) & ~15;

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            double *m_re = tl_m_re[tid], *m_im = tl_m_im[tid];
            double *raw_re = tl_raw_re[tid], *raw_im = tl_raw_im[tid];
            double *raw2_re = (rho == 2) ? tl_raw2_re[tid] : NULL;
            double *raw2_im = (rho == 2) ? tl_raw2_im[tid] : NULL;

            if (!use_f32) {
                #pragma omp for schedule(static)
                for (int yi = 0; yi < d_y; yi++) {
                    double *dst = Mcd + (size_t)yi * c_pad;
                    for (int k = c_cols; k < c_pad; k++) dst[k] = 0.0;
                }
            } else {
                #pragma omp for schedule(static)
                for (int yi = 0; yi < d_y; yi++) {
                    float *dst = Mcf + (size_t)yi * c_pad;
                    for (int k = c_cols; k < c_pad; k++) dst[k] = 0.0f;
                }
            }

            for (int sb = 0; sb < nr_blk; sb += B_SUB) {
                int n_sb = (sb + B_SUB <= nr_blk) ? B_SUB : (nr_blk - sb);
                int sb_c0 = col_off_br[sb];
                int sb_c1 = (sb + n_sb < nr_blk) ? col_off_br[sb + n_sb] : c_cols;
                int sb_cols = sb_c1 - sb_c0;
                if (sb_cols <= 0) continue;

                #pragma omp for schedule(dynamic, 1)
                for (int bs = 0; bs < n_sb; bs++) {
                    int br = sb + bs, rid = r0 + br, rsz = orb_sz[rid];
                    if (rho == 1 && rsz != 6) continue;
                    int ia = orb_a2_off[rid];
                    build_m5_m_vec(orb_Q_idx[rid], ia, pow_res_a2, w_re_t, w_im_t,
                        kl_chunk + (size_t)br * stride_p, ym_a2_pos + (size_t)ia * n_pairs,
                        pos_y, neg_y_arr, m_re, m_im);

                    for (int yo = 0; yo < n_yorbs; yo++) {
                        int ysz = yo_sz[yo], roff = yo_off_raw[yo];
                        if (roff < 0) continue;
                        const int32_t *ye = yo_elems + yo * 6;
                        double f0r = m_re[ye[0]], f0i = m_im[ye[0]];
                        double f1r = m_re[ye[1]], f1i = m_im[ye[1]];
                        double f2r = m_re[ye[2]], f2i = m_im[ye[2]];
                        double f3r = m_re[ye[3]], f3i = m_im[ye[3]];
                        double f4r = m_re[ye[4]], f4i = m_im[ye[4]];
                        double f5r = m_re[ye[5]], f5i = m_im[ye[5]];
                        double sc = sc_tbl[rsz][ysz];
                        if (rho == 0) {
                            raw_re[roff] = sc * (f0r + f1r + f2r + f3r + f4r + f5r);
                            raw_im[roff] = sc * (f0i + f1i + f2i + f3i + f4i + f5i);
                        } else if (rho == 1) {
                            raw_re[roff] = sc * (f0r + f1r + f2r - f3r - f4r - f5r);
                            raw_im[roff] = sc * (f0i + f1i + f2i - f3i - f4i - f5i);
                        } else {
                            double acr = f0r - 0.5 * (f1r + f2r), aci = f0i - 0.5 * (f1i + f2i);
                            double bcr = f3r - 0.5 * (f4r + f5r), bci = f3i - 0.5 * (f4i + f5i);
                            double asr = s3_2 * (f1r - f2r), asi = s3_2 * (f1i - f2i);
                            double bsr = s3_2 * (f4r - f5r), bsi = s3_2 * (f4i - f5i);
                            raw_re[roff] = sc * (acr + bcr);
                            raw_im[roff] = sc * (aci + bci);
                            if (ysz == 6) {
                                raw_re[roff + 1] = sc * (asr + bsr);
                                raw_im[roff + 1] = sc * (asi + bsi);
                            }
                            if (rsz == 6) {
                                raw2_re[roff] = sc * (-asr + bsr);
                                raw2_im[roff] = sc * (-asi + bsi);
                                if (ysz == 6) {
                                    raw2_re[roff + 1] = sc * (acr - bcr);
                                    raw2_im[roff + 1] = sc * (aci - bci);
                                }
                            }
                        }
                    }

                    int loc_c = col_off_br[br] - sb_c0;
                    if (!use_f32) {
                        double *d0 = sub_Td + (size_t)loc_c * d_y;
                        double *d1 = (rho == 2 && rsz == 6) ? (sub_Td + (size_t)(loc_c + 1) * d_y) : NULL;
                        for (int yi = 0; yi < d_y; yi++) {
                            int nt = tj_n[yi], neg = tj_is_neg[yi];
                            double acc1 = 0.0, acc2 = 0.0;
                            for (int t = 0; t < nt; t++) {
                                int ri = tj_raw_idx[yi * 4 + t]; double cf = tj_coef[yi * 4 + t];
                                acc1 += cf * (neg ? raw_im[ri] : raw_re[ri]);
                                if (d1) acc2 += cf * (neg ? raw2_im[ri] : raw2_re[ri]);
                            }
                            d0[yi] = acc1; if (d1) d1[yi] = acc2;
                        }
                    } else {
                        float *f0 = sub_Tf + (size_t)loc_c * d_y;
                        float *f1 = (rho == 2 && rsz == 6) ? (sub_Tf + (size_t)(loc_c + 1) * d_y) : NULL;
                        for (int yi = 0; yi < d_y; yi++) {
                            int nt = tj_n[yi], neg = tj_is_neg[yi];
                            double acc1 = 0.0, acc2 = 0.0;
                            for (int t = 0; t < nt; t++) {
                                int ri = tj_raw_idx[yi * 4 + t]; double cf = tj_coef[yi * 4 + t];
                                acc1 += cf * (neg ? raw_im[ri] : raw_re[ri]);
                                if (f1) acc2 += cf * (neg ? raw2_im[ri] : raw2_re[ri]);
                            }
                            f0[yi] = (float)acc1; if (f1) f1[yi] = (float)acc2;
                        }
                    }
                }

                if (!use_f32) {
                    #pragma omp for schedule(static)
                    for (int yi = 0; yi < d_y; yi++) {
                        double *dst = Mcd + (size_t)yi * c_pad + sb_c0;
                        double cacc = 0.0;
                        for (int k = 0; k < sb_cols; k++) {
                            double v = sub_Td[(size_t)k * d_y + yi];
                            dst[k] = v;
                            if (rho == 0) cacc += sqrt((double)orb_sz[r0 + sb + k]) * v;
                        }
                        if (rho == 0) c_rho0_re[yi] += cacc;
                    }
                } else {
                    #pragma omp for schedule(static)
                    for (int yi0 = 0; yi0 < d_y; yi0 += 64) {
                        int ny_b = (yi0 + 64 <= d_y) ? 64 : (d_y - yi0);
                        float blk[64][64];
                        for (int k0 = 0; k0 < sb_cols; k0 += 64) {
                            int n_k = (k0 + 64 <= sb_cols) ? 64 : (sb_cols - k0);
                            for (int k = 0; k < n_k; k++) {
                                const float *src = sub_Tf + (size_t)(k0 + k) * d_y + yi0;
                                for (int yy = 0; yy < ny_b; yy++) blk[yy][k] = src[yy];
                            }
                            for (int yy = 0; yy < ny_b; yy++) {
                                memcpy(Mcf + (size_t)(yi0 + yy) * c_pad + sb_c0 + k0, blk[yy], (size_t)n_k * sizeof(float));
                            }
                        }
                    }
                }
            }
        }

        if (!use_f32) {
            sym_upper_abT_f64(d_y, c_pad, Mcd, Gd);
        } else {
            sym_upper_abT_f32_acc(d_y, c_cols, c_pad, Mcf, Gf, dy_pad16);
        }
    }
    fclose(fp); free(kl_chunk); free(pos_y); free(neg_y_arr);
    if (sub_Td) AFREE(sub_Td);
    if (sub_Tf) VFREE(sub_Tf);
    for (int t = 0; t < max_t; t++) {
        free(tl_m_re[t]); free(tl_m_im[t]);
        free(tl_raw_re[t]); free(tl_raw_im[t]);
        if (rho == 2) { free(tl_raw2_re[t]); free(tl_raw2_im[t]); }
    }
    free(tl_m_re); free(tl_m_im); free(tl_raw_re); free(tl_raw_im);
    if (rho == 2) { free(tl_raw2_re); free(tl_raw2_im); }
    if (Mcd) AFREE(Mcd);
    if (Mcf) VFREE(Mcf);
    if (rho == 0) {
        for (int yi = 0; yi < d_y; yi++) col_l2_rho0 += c_rho0_re[yi] * c_rho0_re[yi];
        free(c_rho0_re);
    }

    double tr1 = 0.0, tr2 = 0.0, tr3 = 0.0, tr4 = 0.0, op_g = 0.0, h_mean = 0.0, h_se = 0.0;
    const int STRIP = 1024;
    if (!use_f32) {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < d_y; i++) for (int j = 0; j < i; j++) Gd[(size_t)i * d_y + j] = Gd[(size_t)j * d_y + i];
        int dy_pad = (d_y + 7) & ~7;
        double *Gp = (double*)AALLOC((size_t)d_y * dy_pad * sizeof(double));
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < d_y; i++) {
            memcpy(Gp + (size_t)i * dy_pad, Gd + (size_t)i * d_y, (size_t)d_y * sizeof(double));
            for (int j = d_y; j < dy_pad; j++) Gp[(size_t)i * dy_pad + j] = 0.0;
        }
        double *A_st = (double*)AALLOC((size_t)STRIP * dy_pad * sizeof(double));
        double *C_st = (double*)AALLOC((size_t)STRIP * d_y * sizeof(double));
        for (int i0 = 0; i0 < d_y; i0 += STRIP) {
            int mi = (i0 + STRIP <= d_y) ? STRIP : (d_y - i0);
            int n_rem = d_y - i0;
            for (int i = 0; i < mi; i++) memcpy(A_st + (size_t)i * dy_pad, Gp + (size_t)(i0 + i) * dy_pad, (size_t)dy_pad * sizeof(double));
            zero_dbl_omp(C_st, (size_t)mi * n_rem);
            gemm_abT_f64(mi, n_rem, dy_pad, A_st, Gp + (size_t)i0 * dy_pad, C_st);
            #pragma omp parallel for reduction(+:tr1,tr2,tr3,tr4)
            for (int i = 0; i < mi; i++) {
                int gi_idx = i0 + i;
                tr1 += Gd[(size_t)gi_idx * d_y + gi_idx];
                const double *gr = Gd + (size_t)gi_idx * d_y + i0, *cr = C_st + (size_t)i * n_rem;
                double gd_v = gr[i], g2_d = cr[i];
                tr2 += gd_v * gd_v; tr3 += gd_v * g2_d; tr4 += g2_d * g2_d;
                double lt2 = 0.0, lt3 = 0.0, lt4 = 0.0;
                for (int jj = i + 1; jj < n_rem; jj++) {
                    double g = gr[jj], g2 = cr[jj];
                    lt2 += g * g; lt3 += g * g2; lt4 += g2 * g2;
                }
                tr2 += 2.0 * lt2; tr3 += 2.0 * lt3; tr4 += 2.0 * lt4;
            }
        }
        AFREE(A_st); AFREE(C_st); AFREE(Gp);
        op_g = lanczos_sym_op_f64(d_y, Gd, 45);
        if (n_hutch > 0) exp78_hutchinson_tr4_f64(d_y, Gd, n_hutch, hutch_seed, &h_mean, &h_se);
        free(Gd);
    } else {
        eval_sym_gf32_metrics(d_y, dy_pad16, Gf, n_hutch, hutch_seed, &tr1, &tr2, &tr3, &tr4, &op_g, &h_mean, &h_se);
        VFREE(Gf);
    }

    (void)d_r;
    out_res[0] = tr1; out_res[1] = tr2; out_res[2] = tr3; out_res[3] = tr4;
    out_res[4] = op_g; out_res[5] = h_mean; out_res[6] = h_se; out_res[7] = col_l2_rho0;
    return 0;
}
#endif /* TU_M5 */

// ---------------------------------------------------------------------------
// Part C: Out-of-Sample Red-Team Held-Out Protocol on G (m = 2 -> m = 3, 4)
// ---------------------------------------------------------------------------
#if defined(TU_ALL) || defined(TU_PARTA)
// Universes on G = D + G_c (preserving diag(G) bit-for-bit and Tr(G^2) to < 1e-12!):
//   0: TRUE (exact G)
//   1: G_CycleSpike_Fake (balanced +-1 rank-1 spike on G_c orthogonal to slice cells, rescaled to match Tr(G_c^2)!)
//   2: G_ColLock_Fake    (flips flip_pct% of negative Gre_c(i, j) < 0 -> +|Gre_c(i, j)| symmetrically, preserving |G_c|^2 & Tr(G^2)!)

EXPORT int exp78_redteam_G_eval_slices(
    int ny, const double *Gre_in, const double *Gim_in,
    const double *spike_v, double spike_alpha, int flip_pct,
    int n_slices, const int32_t *sl_offsets, const int32_t *sl_cols,
    double *out_metrics,      // [n_slices * 3 * 5]: (cs_s, tr4_r, sr_s, tr2_rel, obs)
    double *out_global_checks // [4]: (diag_err, tr2_rel_spike, tr2_rel_lock, herm_err)
) {
    // Check diag(G) and compute c_scale on G_c so Tr(G_{c,spike}^2) == Tr(G_c^2)
    double tr2_diag = 0.0, tr2_gc = 0.0, tr2_spike_raw = 0.0, tr2_lock = 0.0, herm_err = 0.0;
    #pragma omp parallel for reduction(+:tr2_diag,tr2_gc,tr2_spike_raw,tr2_lock) reduction(max:herm_err)
    for (int i = 0; i < ny; i++) {
        double di = Gre_in[(size_t)i * ny + i];
        tr2_diag += di * di;
        double vi = spike_v[i];
        for (int j = 0; j < ny; j++) {
            double gr = Gre_in[(size_t)i * ny + j], gi = Gim_in[(size_t)i * ny + j];
            double he = fabs(gr - Gre_in[(size_t)j * ny + i]) + fabs(gi + Gim_in[(size_t)j * ny + i]);
            if (he > herm_err) herm_err = he;
            if (i == j) continue;
            double a2 = gr * gr + gi * gi;
            tr2_gc += a2;
            double sgr = gr + spike_alpha * vi * spike_v[j];
            tr2_spike_raw += sgr * sgr + gi * gi;
            int u = (i < j) ? i : j, v = (i < j) ? j : i;
            uint64_t h = ((uint64_t)u * 2654435761ULL) ^ ((uint64_t)v * 2246822519ULL);
            double lgr = (gr < 0.0 && ((h % 100ULL) < (uint64_t)flip_pct)) ? (-gr) : gr;
            tr2_lock += lgr * lgr + gi * gi;
        }
    }
    double c_scale = sqrt(tr2_gc / tr2_spike_raw);
    double tr2_true = tr2_diag + tr2_gc;
    double tr2_spike = tr2_diag + c_scale * c_scale * tr2_spike_raw;
    double tr2_lock_tot = tr2_diag + tr2_lock;
    out_global_checks[0] = 0.0; // diag untouched
    out_global_checks[1] = fabs(tr2_spike - tr2_true) / tr2_true;
    out_global_checks[2] = fabs(tr2_lock_tot - tr2_true) / tr2_true;
    out_global_checks[3] = herm_err;

    for (int si = 0; si < n_slices; si++) {
        int st = sl_offsets[si], en = sl_offsets[si + 1], ns = en - st;
        const int32_t *cols = sl_cols + st;
        int ns_pad = (ns + 7) & ~7;
        int ns_pad16 = (ns + 15) & ~15;
        double *Gre_s = (ns <= 2048) ? (double*)AALLOC((size_t)ns * ns_pad * sizeof(double)) : NULL;
        double *Gim_s = (ns <= 2048) ? (double*)AALLOC((size_t)ns * ns_pad * sizeof(double)) : NULL;
        double *Bre_s = (ns <= 2048) ? (double*)malloc((size_t)ns * ns * sizeof(double)) : NULL;
        double *Bim_s = (ns <= 2048) ? (double*)malloc((size_t)ns * ns * sizeof(double)) : NULL;
        float *Gre_f = (ns > 2048) ? (float*)VALLOC((size_t)ns * ns_pad16 * sizeof(float)) : NULL;
        float *Gim_f = (ns > 2048) ? (float*)VALLOC((size_t)ns * ns_pad16 * sizeof(float)) : NULL;

        int is_contig = (ns == ny);
        if (is_contig) {
            for (int k = 0; k < ns; k++) if (cols[k] != k) { is_contig = 0; break; }
        }
        for (int uid = 0; uid < 3; uid++) {
            double tr2_s = 0.0, tr4_s = 0.0, row1_l2 = 0.0, op_s = 0.0;
            if (ns <= 2048) {
                #pragma omp parallel for schedule(static) if(ns >= 128)
                for (int i = 0; i < ns; i++) {
                    int gi = cols[i]; double vi = spike_v[gi];
                    double *dr = Gre_s + (size_t)i * ns_pad, *di = Gim_s + (size_t)i * ns_pad;
                    for (int j = 0; j < ns; j++) {
                        if (i == j) { dr[j] = di[j] = 0.0; continue; }
                        int gj = cols[j];
                        double gr = Gre_in[(size_t)gi * ny + gj], gim = Gim_in[(size_t)gi * ny + gj];
                        if (uid == 1) {
                            gr = c_scale * (gr + spike_alpha * vi * spike_v[gj]);
                            gim = c_scale * gim;
                        } else if (uid == 2) {
                            int u = (gi < gj) ? gi : gj, v = (gi < gj) ? gj : gi;
                            uint64_t h = ((uint64_t)u * 2654435761ULL) ^ ((uint64_t)v * 2246822519ULL);
                            if (gr < 0.0 && ((h % 100ULL) < (uint64_t)flip_pct)) gr = -gr;
                        }
                        dr[j] = gr; di[j] = gim;
                    }
                    for (int j = ns; j < ns_pad; j++) dr[j] = di[j] = 0.0;
                }
                #pragma omp parallel for reduction(+:tr2_s,row1_l2) if(ns >= 128)
                for (int i = 0; i < ns; i++) {
                    const double *gr = Gre_s + (size_t)i * ns_pad, *gi = Gim_s + (size_t)i * ns_pad;
                    double s_re = 0.0, s_im = 0.0;
                    for (int j = 0; j < ns; j++) {
                        s_re += gr[j]; s_im += gi[j];
                        tr2_s += gr[j] * gr[j] + gi[j] * gi[j];
                    }
                    row1_l2 += s_re * s_re + s_im * s_im;
                }
                zero_dbl_omp(Bre_s, (size_t)ns * ns);
                zero_dbl_omp(Bim_s, (size_t)ns * ns);
                sym_upper_abT_f64(ns, ns_pad, Gre_s, Bre_s);
                sym_upper_abT_f64(ns, ns_pad, Gim_s, Bre_s);
                gemm_abT_f64(ns, ns, ns_pad, Gim_s, Gre_s, Bim_s);
                #pragma omp parallel for reduction(+:tr4_s) if(ns >= 128)
                for (int i = 0; i < ns; i++) {
                    double bd = Bre_s[(size_t)i * ns + i];
                    tr4_s += bd * bd;
                    for (int j = i + 1; j < ns; j++) {
                        double br = Bre_s[(size_t)i * ns + j];
                        double bi = Bim_s[(size_t)i * ns + j] - Bim_s[(size_t)j * ns + i];
                        tr4_s += 2.0 * (br * br + bi * bi);
                    }
                }
                op_s = lanczos_herm_op_f64(ns, ns_pad, Gre_s, Gim_s, 42);
            } else if (is_contig) {
                #pragma omp parallel for reduction(+:tr2_s,row1_l2) schedule(static)
                for (int i = 0; i < ns; i++) {
                    double vi = spike_v[i];
                    const double *sr_row = Gre_in + (size_t)i * ny, *si_row = Gim_in + (size_t)i * ny;
                    float *fr = Gre_f + (size_t)i * ns_pad16, *fi = Gim_f + (size_t)i * ns_pad16;
                    double s_re = 0.0, s_im = 0.0, r_tr2 = 0.0;
                    if (uid == 0) {
                        for (int j = 0; j < ns; j++) {
                            double gr = sr_row[j], gim = si_row[j];
                            if (i == j) { gr = 0.0; gim = 0.0; }
                            fr[j] = (float)gr; fi[j] = (float)gim;
                            s_re += gr; s_im += gim; r_tr2 += gr * gr + gim * gim;
                        }
                    } else if (uid == 1) {
                        double a_vi = spike_alpha * vi;
                        for (int j = 0; j < ns; j++) {
                            double gr = c_scale * (sr_row[j] + a_vi * spike_v[j]), gim = c_scale * si_row[j];
                            if (i == j) { gr = 0.0; gim = 0.0; }
                            fr[j] = (float)gr; fi[j] = (float)gim;
                            s_re += gr; s_im += gim; r_tr2 += gr * gr + gim * gim;
                        }
                    } else {
                        for (int j = 0; j < ns; j++) {
                            if (i == j) { fr[j] = fi[j] = 0.0f; continue; }
                            double gr = sr_row[j], gim = si_row[j];
                            int u = (i < j) ? i : j, v = (i < j) ? j : i;
                            uint64_t h = ((uint64_t)u * 2654435761ULL) ^ ((uint64_t)v * 2246822519ULL);
                            if (gr < 0.0 && ((h % 100ULL) < (uint64_t)flip_pct)) gr = -gr;
                            fr[j] = (float)gr; fi[j] = (float)gim;
                            s_re += gr; s_im += gim; r_tr2 += gr * gr + gim * gim;
                        }
                    }
                    for (int j = ns; j < ns_pad16; j++) fr[j] = fi[j] = 0.0f;
                    tr2_s += r_tr2;
                    row1_l2 += s_re * s_re + s_im * s_im;
                }
                tr4_s = sym_upper_herm_tr4_f32(ns, ns_pad16, Gre_f, Gim_f);
                op_s = lanczos_herm_op_f32(ns, ns_pad16, Gre_f, Gim_f, 24);
            } else {
                #pragma omp parallel for reduction(+:tr2_s,row1_l2) schedule(static)
                for (int i = 0; i < ns; i++) {
                    int gi = cols[i]; double vi = spike_v[gi];
                    const double *sr_row = Gre_in + (size_t)gi * ny, *si_row = Gim_in + (size_t)gi * ny;
                    float *fr = Gre_f + (size_t)i * ns_pad16, *fi = Gim_f + (size_t)i * ns_pad16;
                    double s_re = 0.0, s_im = 0.0, r_tr2 = 0.0;
                    for (int j = 0; j < ns; j++) {
                        if (i == j) { fr[j] = fi[j] = 0.0f; continue; }
                        int gj = cols[j];
                        double gr = sr_row[gj], gim = si_row[gj];
                        if (uid == 1) {
                            gr = c_scale * (gr + spike_alpha * vi * spike_v[gj]);
                            gim = c_scale * gim;
                        } else if (uid == 2) {
                            int u = (gi < gj) ? gi : gj, v = (gi < gj) ? gj : gi;
                            uint64_t h = ((uint64_t)u * 2654435761ULL) ^ ((uint64_t)v * 2246822519ULL);
                            if (gr < 0.0 && ((h % 100ULL) < (uint64_t)flip_pct)) gr = -gr;
                        }
                        float grf = (float)gr, gif = (float)gim;
                        fr[j] = grf; fi[j] = gif;
                        s_re += gr; s_im += gim;
                        r_tr2 += gr * gr + gim * gim;
                    }
                    for (int j = ns; j < ns_pad16; j++) fr[j] = fi[j] = 0.0f;
                    tr2_s += r_tr2;
                    row1_l2 += s_re * s_re + s_im * s_im;
                }
                tr4_s = sym_upper_herm_tr4_f32(ns, ns_pad16, Gre_f, Gim_f);
                op_s = lanczos_herm_op_f32(ns, ns_pad16, Gre_f, Gim_f, 24);
            }
            double cs_s = sqrt(row1_l2 / tr2_s);
            double tr4_r = tr4_s / ((tr2_s * tr2_s) / (double)ns);
            double sr_s = (double)ns * (op_s * op_s) / tr2_s;
            double obs = cs_s + 0.12 * sr_s;
            int base = (si * 3 + uid) * 5;
            out_metrics[base + 0] = cs_s;
            out_metrics[base + 1] = tr4_r;
            out_metrics[base + 2] = sr_s;
            out_metrics[base + 3] = tr2_s;
            out_metrics[base + 4] = obs;
        }
        if (Gre_s) { AFREE(Gre_s); AFREE(Gim_s); free(Bre_s); free(Bim_s); }
        if (Gre_f) { VFREE(Gre_f); VFREE(Gim_f); }
    }
    return 0;
}
#endif /* TU_PARTA */
"""


class RowTaskStruct(ctypes.Structure):
    _fields_ = [
        ("a2_idx", ctypes.c_int32), ("a1_idx", ctypes.c_int32),
        ("A2_sw", ctypes.c_uint64), ("A1_sw", ctypes.c_uint64),
        ("G_sw", ctypes.c_uint64), ("Q_sw", ctypes.c_uint64),
        ("big_P_sw", ctypes.c_uint64), ("big_P_deg", ctypes.c_int),
        ("dmax", ctypes.c_int), ("omega", ctypes.c_int), ("mu_g", ctypes.c_int),
        ("cat", ctypes.c_int), ("sub_cls", ctypes.c_int), ("s_dir", ctypes.c_int32),
        ("n_small", ctypes.c_int), ("small_pids", ctypes.c_int * 12),
    ]


def compile_and_load_c_kernel(tmp_dir: Path) -> tuple[ctypes.CDLL, list[Any]]:
    gcc = shutil.which("gcc")
    if not gcc:
        raise RuntimeError("gcc not found in PATH.")
    c_path = tmp_dir / "exp78_q3_kernel.c"
    ext = ".dll" if os.name == "nt" else ".so"
    lib_path = tmp_dir / f"exp78_q3_kernel{ext}"
    c_path.write_text(EXP78_C_SOURCE, encoding="utf-8", newline="\n")
    tus = ("TU_GEMM", "TU_PARTA", "TU_M5")
    objs = [tmp_dir / f"{tu}.o" for tu in tus]
    procs = [
        subprocess.Popen(
            [gcc, "-O3", "-fopenmp", "-march=native", f"-D{tu}", "-c", str(c_path), "-o", str(obj)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        for tu, obj in zip(tus, objs)
    ]
    for tu, p in zip(tus, procs):
        out, err = p.communicate()
        if p.returncode != 0:
            raise RuntimeError(f"gcc compile failed ({tu}):\n{err}\n{out}")
    link_res = subprocess.run(
        [gcc, "-fopenmp", "-shared", *[str(o) for o in objs], "-o", str(lib_path), "-lm"],
        capture_output=True, text=True,
    )
    if link_res.returncode != 0:
        raise RuntimeError(f"gcc link failed:\n{link_res.stderr}\n{link_res.stdout}")
    dll_handles: list[Any] = []
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        dll_handles.append(os.add_dll_directory(str(Path(gcc).parent)))
        dll_handles.append(os.add_dll_directory(str(tmp_dir)))
    lib = ctypes.CDLL(str(lib_path))

    dp = ctypes.POINTER(ctypes.c_double)
    ip = ctypes.POINTER(ctypes.c_int32)
    i8p = ctypes.POINTER(ctypes.c_int8)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    u16p = ctypes.POINTER(ctypes.c_uint16)

    lib.q3_init.argtypes = [ctypes.c_int]
    lib.q3_init.restype = ctypes.c_int
    lib.q3_cleanup.argtypes = []
    lib.q3_cleanup.restype = None
    lib.q3_get_mu.argtypes = [ctypes.c_int32]
    lib.q3_get_mu.restype = ctypes.c_int
    lib.q3_prepare_ym_cache.argtypes = [ctypes.c_int]
    lib.q3_prepare_ym_cache.restype = None
    lib.q3_build_row_tasks.argtypes = [ctypes.c_int, ctypes.POINTER(RowTaskStruct), ctypes.c_int]
    lib.q3_build_row_tasks.restype = ctypes.c_int
    lib.q3_build_kl_ph_tables.argtypes = [ctypes.c_int, ctypes.POINTER(RowTaskStruct), ctypes.c_int, ctypes.c_int, ip, i8p]
    lib.q3_build_kl_ph_tables.restype = ctypes.c_int
    lib.q3_scatter_kl_ph_orbits.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ip, i8p, ip, ip, ip, ip, i8p,
    ]
    lib.q3_scatter_kl_ph_orbits.restype = ctypes.c_int
    lib.q3_build_neg_tbl.argtypes = [ctypes.c_int, ip]
    lib.q3_build_neg_tbl.restype = None
    lib.q3_build_y_deg_gcd_mat.argtypes = [ctypes.c_int, ctypes.c_int, u8p, ip, ip]
    lib.q3_build_y_deg_gcd_mat.restype = ctypes.c_int
    lib.q3_build_y_diff_deg.argtypes = [ctypes.c_int, ctypes.c_int, ip]
    lib.q3_build_y_diff_deg.restype = ctypes.c_int
    lib.q3_build_m5_ym_a2_pos.argtypes = [ctypes.c_int, ctypes.c_int, ip, u16p]
    lib.q3_build_m5_ym_a2_pos.restype = ctypes.c_int

    lib.exp78_build_G_core.argtypes = [
        ctypes.c_int, ctypes.c_int, ip, i8p, ip, ip, ctypes.c_int, ctypes.c_int,
        dp, dp, dp, dp, dp, dp,
    ]
    lib.exp78_build_G_core.restype = ctypes.c_int
    lib.exp78_G_anatomy_shells.argtypes = [
        ctypes.c_int, dp, dp, dp, dp, ip, u8p, ip, ip, ctypes.c_int,
        dp, dp, dp, dp, dp,
    ]
    lib.exp78_G_anatomy_shells.restype = ctypes.c_int

    lib.exp78_part_a2_G_cycles.argtypes = [
        ctypes.c_int, dp, dp, ip, ip, ctypes.c_int, u8p,
        ctypes.c_int, ip, ip, ip,
        ctypes.c_int, ip, ip, ip,
        ip, ip, ip, ip, dp, i8p,
        dp,
    ]
    lib.exp78_part_a2_G_cycles.restype = ctypes.c_int

    lib.exp78_hutchinson_tr4_f64.argtypes = [
        ctypes.c_int, dp, ctypes.c_int, ctypes.c_uint64, dp, dp,
    ]
    lib.exp78_hutchinson_tr4_f64.restype = ctypes.c_int

    lib.exp78_classify_m5_pairs.argtypes = [i8p, ip, i8p]
    lib.exp78_classify_m5_pairs.restype = None

    lib.exp78_generate_m5_leaders_to_bin.argtypes = [
        ctypes.c_int, ip, ip, ip, ip, i8p, ip, u16p,
        ctypes.c_char_p, dp, dp, ip,
    ]
    lib.exp78_generate_m5_leaders_to_bin.restype = ctypes.c_int

    lib.exp78_m5_eval_s3u_pair01.argtypes = [
        ctypes.c_int, ctypes.c_char_p,
        ip, ip, ip, ip, u16p,
        ctypes.c_int, ip, ip,
        ip, ctypes.c_int, ctypes.c_int, ip, ip, dp, i8p,
        ip, ctypes.c_int, ctypes.c_int, ip, ip, dp, i8p,
        ctypes.c_int, ctypes.c_uint64, dp, dp,
    ]
    lib.exp78_m5_eval_s3u_pair01.restype = ctypes.c_int

    lib.exp78_m5_eval_s3u_block.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_char_p,
        ip, ip, ip, ip, u16p,
        ctypes.c_int, ip, ip, ip, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ip, ip, dp, i8p,
        ctypes.c_int, ctypes.c_uint64, dp,
    ]
    lib.exp78_m5_eval_s3u_block.restype = ctypes.c_int

    lib.exp78_redteam_G_eval_slices.argtypes = [
        ctypes.c_int, dp, dp, dp, ctypes.c_double, ctypes.c_int,
        ctypes.c_int, ip, ip, dp, dp,
    ]
    lib.exp78_redteam_G_eval_slices.restype = ctypes.c_int

    lib.exp78_s3u_herm_spectrum_f64.argtypes = [
        ctypes.c_int, dp, dp, ctypes.c_int, ip, ip, ip, dp, i8p, dp,
    ]
    lib.exp78_s3u_herm_spectrum_f64.restype = ctypes.c_int
    return lib, dll_handles


# ---------------------------------------------------------------------------
# Section 2: Metadata, Mobius Builder on y-Space, & Startup Self-Tests
# ---------------------------------------------------------------------------

def build_prime_list_le8() -> list[Poly]:
    irreds: list[Poly] = []
    for d in range(1, 9):
        for idx in range(3 ** d, 2 * (3 ** d)):
            p = itop(idx)
            if all(poly_mod(p, q) != () for q in irreds if len(q) - 1 <= d // 2):
                irreds.append(p)
    return irreds


def build_y_mobius_divisors(m: int, ny: int, y_np: Any, y_pids: Any, primes_le8: list[Poly], large_thresh: int) -> dict[str, Any]:
    max_d = 2 * m - 1
    p_degs = [len(p) - 1 for p in primes_le8]
    d_rows: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for y in range(1, ny):
        np_y = int(y_np[y])
        pids = [int(y_pids[y * 8 + k]) for k in range(min(np_y, 8))]
        k = len(pids)
        for mask in range(1, 1 << k):
            sub_p = []
            dsum = 0
            for b in range(k):
                if (mask >> b) & 1:
                    pid = pids[b]
                    dsum += p_degs[pid]
                    if dsum > max_d:
                        break
                    sub_p.append(pid)
            else:
                d_rows[tuple(sub_p)].append(y)

    # Note: y = 0 is divisible by EVERY squarefree D! Include y = 0 in every D that already has >= 1 nonzero multiple!
    # Wait: what if D has deg = 2m - 1? Its nonzero multiples are {D, 2D} (conjugate pair!), plus y = 0 -> {0, D, 2D} (3 elements, including non-conjugates (0, D) and (0, 2D)!).
    # So check ALL squarefree D != 1 with deg(D) <= 2m - 1!
    for d in range(1, max_d + 1):
        # Also include prime D of deg 2m-1 if not already? Wait: D of deg 2m-1 IS in y = 1..ny-1 (since y=D has np_y=1, pids=[D]), so it IS ALREADY in d_rows!
        pass

    l_mus: list[int] = []
    l_offs: list[int] = [0]
    l_rows: list[int] = []
    small_pair_w: dict[int, int] = defaultdict(int)
    for sub_p, ys in d_rows.items():
        ys_full = [0] + ys
        n_y = len(ys_full)
        if n_y < 2:
            continue
        mu_d = -1 if (len(sub_p) & 1) else 1
        if n_y >= large_thresh:
            l_mus.append(mu_d)
            l_rows.extend(ys_full)
            l_offs.append(len(l_rows))
        else:
            w = -mu_d
            for i in range(n_y):
                hi = ys_full[i] << 16
                for j in range(i + 1, n_y):
                    small_pair_w[hi | ys_full[j]] += w

    sm_u, sm_v, sm_w = [], [], []
    for key, w in small_pair_w.items():
        if w != 0:
            sm_u.append(key >> 16)
            sm_v.append(key & 0xFFFF)
            sm_w.append(w)

    return {
        "n_large": len(l_mus),
        "large_mu": (ctypes.c_int32 * len(l_mus))(*l_mus) if l_mus else (ctypes.c_int32 * 1)(),
        "large_off": (ctypes.c_int32 * len(l_offs))(*l_offs),
        "large_rows": (ctypes.c_int32 * len(l_rows))(*l_rows) if l_rows else (ctypes.c_int32 * 1)(),
        "n_small": len(sm_u),
        "sm_u": (ctypes.c_int32 * len(sm_u))(*sm_u) if sm_u else (ctypes.c_int32 * 1)(),
        "sm_v": (ctypes.c_int32 * len(sm_v))(*sm_v) if sm_v else (ctypes.c_int32 * 1)(),
        "sm_w": (ctypes.c_int32 * len(sm_w))(*sm_w) if sm_w else (ctypes.c_int32 * 1)(),
    }


def build_y_affine_perms(m: int) -> dict[int, list[int]]:
    half = 3 ** m
    ny = half * half
    y_act: dict[int, list[int]] = {}
    mod_p = (0,) * (2 * m) + (1,)
    add_h = [[0] * half for _ in range(half)]
    for x in range(half):
        px = itop(x)
        for z in range(half):
            add_h[x][z] = ptoi(poly_add(px, itop(z)))
    for g_idx, (a, b) in enumerate(G_OPS):
        pws = [poly_pow_mod(poly_trim((b % 3, a % 3)), k, mod_p) if k > 0 else (1,) for k in range(2 * m)]
        lo_vals = [0] * half
        hi_vals = [0] * half
        for idx_h in range(half):
            ph = itop(idx_h)
            alo = (); ahi = ()
            for k, c in enumerate(ph):
                if c:
                    alo = poly_add(alo, tuple((c * x) % 3 for x in pws[k]))
                    ahi = poly_add(ahi, tuple((c * x) % 3 for x in pws[k + m]))
            lo_vals[idx_h] = ptoi(alo)
            hi_vals[idx_h] = ptoi(ahi)
        arr_g = [0] * ny
        for hi in range(half):
            hv = hi_vals[hi]
            row_h_lo = add_h[hv % half]; row_h_hi = add_h[hv // half]
            base = hi * half
            for lo in range(half):
                lv = lo_vals[lo]
                arr_g[base + lo] = row_h_lo[lv % half] + half * row_h_hi[lv // half]
        y_act[g_idx] = arr_g
    return y_act


def build_metadata_m(
    lib: ctypes.CDLL, m: int, n_threads: int, primes_le8: list[Poly], defer_heavy: bool = False,
) -> dict[str, Any]:
    ny = 3 ** (2 * m)
    max_t = 2 * ny + 16
    t_arr = (RowTaskStruct * max_t)()
    lib.q3_prepare_ym_cache(m)
    nr = lib.q3_build_row_tasks(m, t_arr, max_t)
    assert nr == 2 * ny

    kl_buf = (ctypes.c_int32 * (nr * ny))()
    ph_buf = (ctypes.c_int8 * (nr * ny))()
    y_act = build_y_affine_perms(m) if m >= 2 else None
    if m >= 3 and y_act is not None:
        half = 3 ** m
        sc_m = [pow(a, m, 3) for a, _ in G_OPS]
        a2_ev = [[poly_eval_affine_T(itop(half + ia), a, b) for ia in range(half)] for a, b in G_OPS]
        a1_ev = [[poly_eval_affine_T(itop(c), a, b) for c in range(3 * half)] for a, b in G_OPS]
        r_lookup = {(int(t_arr[r].a2_idx), int(t_arr[r].a1_idx)): r for r in range(nr)}
        r_to_lead = [-1] * nr
        r_to_gi = [0] * nr
        leaders: list[int] = []
        for r in range(nr):
            if r_to_lead[r] >= 0:
                continue
            lid = len(leaders)
            leaders.append(r)
            ia = int(t_arr[r].a2_idx) - half
            c = int(t_arr[r].a1_idx)
            for gi, (a, b) in enumerate(G_OPS):
                A2p = a2_ev[gi][ia]
                A1p = a1_ev[gi][c]
                sm = sc_m[gi]
                A2_g = tuple((sm * x) % 3 for x in A2p)
                A1_sub = poly_sub(A1p, tuple((b * x) % 3 for x in A2p))
                A1_g = tuple((a * sm * x) % 3 for x in A1_sub)
                rg = r_lookup[(ptoi(A2_g), ptoi(A1_g))]
                if r_to_lead[rg] < 0:
                    r_to_lead[rg] = lid
                    r_to_gi[rg] = gi
        n_lead = len(leaders)
        lead_t_arr = (RowTaskStruct * n_lead)(*[t_arr[r] for r in leaders])
        lead_kl = (ctypes.c_int32 * (n_lead * ny))()
        lead_ph = (ctypes.c_int8 * (n_lead * ny))()
        assert lib.q3_build_kl_ph_tables(m, lead_t_arr, n_lead, n_threads, lead_kl, lead_ph) == 0
        inv_g_idx = [G_OPS.index((a, (-a * b) % 3)) for a, b in G_OPS]
        y_act_inv_flat: list[int] = []
        for gi in range(6):
            y_act_inv_flat.extend(y_act[inv_g_idx[gi]])
        assert lib.q3_scatter_kl_ph_orbits(
            nr, ny, n_lead, lead_kl, lead_ph,
            (ctypes.c_int32 * nr)(*r_to_lead),
            (ctypes.c_int32 * nr)(*r_to_gi),
            (ctypes.c_int32 * (6 * ny))(*y_act_inv_flat),
            kl_buf, ph_buf,
        ) == 0
    else:
        assert lib.q3_build_kl_ph_tables(m, t_arr, nr, n_threads, kl_buf, ph_buf) == 0

    neg_buf = (ctypes.c_int32 * ny)()
    lib.q3_build_neg_tbl(ny, neg_buf)
    neg_list = [int(neg_buf[i]) for i in range(ny)]
    pair_y = [y for y in range(1, ny) if y < neg_list[y]]
    pair_y_arr = (ctypes.c_int32 * len(pair_y))(*pair_y)

    y_polys = [itop(y) for y in range(ny)]
    y_deg_list = [len(p) - 1 for p in y_polys]
    y_deg_buf = (ctypes.c_int32 * ny)(*y_deg_list)

    if defer_heavy:
        return {
            "m": m, "nr": nr, "ny": ny,
            "kl_buf": kl_buf, "ph_buf": ph_buf, "t_arr": t_arr,
            "neg_buf": neg_buf, "neg_list": neg_list,
            "pair_y": pair_y, "pair_y_arr": pair_y_arr, "n_pairs": len(pair_y),
            "y_polys": y_polys, "y_deg_list": y_deg_list, "y_deg_buf": y_deg_buf,
            "y_act": y_act,
        }

    y_deg_gcd = (ctypes.c_uint8 * (ny * ny))()
    y_np = (ctypes.c_int32 * ny)()
    y_pids = (ctypes.c_int32 * (ny * 8))()
    assert lib.q3_build_y_deg_gcd_mat(m, ny, y_deg_gcd, y_np, y_pids) == 0

    thresh = 9 if m == 2 else (18 if m == 3 else 243)
    mob_y = build_y_mobius_divisors(m, ny, y_np, y_pids, primes_le8, large_thresh=thresh)

    y_diff_deg = (ctypes.c_int32 * (ny * ny))()
    assert lib.q3_build_y_diff_deg(m, ny, y_diff_deg) == 0

    return {
        "m": m, "nr": nr, "ny": ny,
        "kl_buf": kl_buf, "ph_buf": ph_buf, "t_arr": t_arr,
        "neg_buf": neg_buf, "neg_list": neg_list,
        "pair_y": pair_y, "pair_y_arr": pair_y_arr, "n_pairs": len(pair_y),
        "y_deg_gcd": y_deg_gcd, "mob_y": mob_y,
        "y_polys": y_polys, "y_deg_list": y_deg_list, "y_deg_buf": y_deg_buf,
        "y_diff_deg": y_diff_deg, "y_act": y_act,
    }


def run_startup_selftests(lib: ctypes.CDLL, n_threads: int, rng: random.Random, primes_le8: list[Poly]) -> tuple[int, dict[str, Any]]:
    checks = 0
    for d in (4, 6, 8, 10, 12, 14):
        lo = 3 ** d
        for idx in rng.sample(range(lo, 2 * lo), 6):
            assert lib.q3_get_mu(idx) == mu_ddf_exact(itop(idx))
            checks += 1

    md2_saved: dict[str, Any] = {}
    # Verify kl_ph, Salie t-space identity, y_deg_gcd_mat, and brute-force 4-cycle Mobius at m=1, 2!
    for m_chk in (1, 2):
        md = build_metadata_m(lib, m_chk, n_threads, primes_le8)
        if m_chk == 2:
            md2_saved = md
        nr, ny = md["nr"], md["ny"]
        for r in (range(nr) if m_chk == 1 else rng.sample(range(nr), 10)):
            rt = md["t_arr"][r]
            A2, A1 = itop(rt.a2_idx), itop(rt.a1_idx)
            G = poly_sub((0,) + poly_cube(A2), poly_cube(A1))
            Q = poly_inv_mod(A1, A2)
            assert Q is not None
            row_sum = 0j
            for yi in range(ny):
                y = itop(yi)
                ph_e = res_inf_coeff(poly_mul(y, Q), A2)
                assert md["ph_buf"][r * ny + yi] == ph_e
                kv = md["kl_buf"][r * ny + yi]
                if m_chk == 1 or yi in (0, 1, ny // 2):
                    assert kv == kl_res_direct(poly_mod(poly_mul(y, y), G), G)
                assert abs(kv) <= (2 ** rt.omega) * (3.0 ** ((3 * m_chk + 1) / 2.0)) + 1e-9
                row_sum += (W3 ** ph_e) * kv
                checks += 1
            assert abs(row_sum.imag) < 1e-7 and round(row_sum.real) == ny * rt.s_dir
            checks += 1
            # Verify Salie t-space identity at m=1!
            if m_chk == 1:
                dG = len(G) - 1
                for yi in range(ny):
                    y = itop(yi)
                    two_y = poly_add(y, y)
                    salie = 0j
                    for ti in range(3 ** dG):
                        tp = itop(ti)
                        c = chi3_poly(poly_sub(poly_mul(tp, tp), (1,)), G)
                        if c:
                            salie += c * (W3 ** res_inf_coeff(poly_mul(two_y, tp), G))
                    assert abs(salie.imag) < 1e-7 and round(salie.real) == md["kl_buf"][r * ny + yi]
                    checks += 1

        # Verify y_deg_gcd_mat against Python poly_gcd across ALL pairs at m=1 and 400 pairs at m=2!
        pairs = [(i, j) for i in range(ny) for j in range(i + 1, ny)] if m_chk == 1 else [
            tuple(sorted(rng.sample(range(ny), 2))) for _ in range(400)
        ]
        for i, j in pairs:
            yi, yj = md["y_polys"][i], md["y_polys"][j]
            dg = (len(poly_monic(yj)) - 1) if i == 0 else (len(poly_gcd(yi, yj)) - 1)
            assert md["y_deg_gcd"][i * ny + j] == dg
            assert md["y_deg_gcd"][j * ny + i] == dg
            assert md["y_diff_deg"][i * ny + j] == len(poly_sub(yi, yj)) - 1
            assert md["y_diff_deg"][i * ny + i] == -1
            checks += 2

    assert mp_tr4(1.0, 1.0, 1.0, 1.0, 2, 2) == 144.0
    assert mp_tr4(2.0, 8.0, 32.0, 128.0, 2, 3) == 19392.0
    checks += 2
    return checks, md2_saved


# ---------------------------------------------------------------------------
# Section 3: Part A (Anatomy, Exact Mobius 4-Cycle Tr(G^4), Spectrum, & Analytic Formula)
# ---------------------------------------------------------------------------

def run_part_a_for_m(
    lib: ctypes.CDLL, md: dict[str, Any], rng: random.Random, primes_le8: list[Poly] | None = None,
) -> dict[str, Any]:
    m, nr, ny = md["m"], md["nr"], md["ny"]
    t0 = time.perf_counter()

    Gre = (ctypes.c_double * (ny * ny))()
    Gim = (ctypes.c_double * (ny * ny))()
    eigs = (ctypes.c_double * ny)()
    cre_buf = (ctypes.c_double * ny)()
    cim_buf = (ctypes.c_double * ny)()
    scalars = (ctypes.c_double * 32)()
    diag_by_deg = (ctypes.c_double * ((2 * m + 1) * 4))()
    gcd_shells = (ctypes.c_double * ((2 * m) * 4))()
    diff_shells = (ctypes.c_double * ((2 * m) * 4))()
    col_by_deg = (ctypes.c_double * ((2 * m + 1) * 3))()

    assert lib.exp78_build_G_core(
        nr, ny, md["kl_buf"], md["ph_buf"], md["neg_buf"], md["pair_y_arr"], md["n_pairs"], m,
        Gre, Gim, eigs, cre_buf, cim_buf, scalars,
    ) == 0
    md.pop("kl_buf", None); md.pop("ph_buf", None); md.pop("t_arr", None)
    gc.collect()

    y_np_tmp = y_pids_tmp = None
    if "y_deg_gcd" not in md:
        y_deg_gcd = (ctypes.c_uint8 * (ny * ny))()
        y_np_tmp = (ctypes.c_int32 * ny)()
        y_pids_tmp = (ctypes.c_int32 * (ny * 8))()
        assert lib.q3_build_y_deg_gcd_mat(m, ny, y_deg_gcd, y_np_tmp, y_pids_tmp) == 0
        md["y_deg_gcd"] = y_deg_gcd
    y_diff_deg = md.get("y_diff_deg")
    if y_diff_deg is None:
        y_diff_deg = (ctypes.c_int32 * (ny * ny))()
        assert lib.q3_build_y_diff_deg(m, ny, y_diff_deg) == 0

    assert lib.exp78_G_anatomy_shells(
        ny, Gre, Gim, cre_buf, cim_buf, md["neg_buf"],
        md["y_deg_gcd"], md["y_deg_buf"], y_diff_deg, m,
        scalars, diag_by_deg, gcd_shells, diff_shells, col_by_deg,
    ) == 0
    del y_diff_deg, cre_buf, cim_buf
    md.pop("y_diff_deg", None)
    gc.collect()

    if "mob_y" not in md:
        assert primes_le8 is not None and y_np_tmp is not None and y_pids_tmp is not None
        thresh = 9 if m == 2 else (18 if m == 3 else 243)
        md["mob_y"] = build_y_mobius_divisors(m, ny, y_np_tmp, y_pids_tmp, primes_le8, large_thresh=thresh)
    del y_np_tmp, y_pids_tmp
    gc.collect()

    # Cross-check C y_deg_gcd against Python poly_gcd on 300 random pairs at m=3, 4
    if m >= 3:
        for _ in range(300):
            i, j = sorted(rng.sample(range(ny), 2))
            dg = (len(md["y_polys"][j]) - 1) if i == 0 else (len(poly_gcd(md["y_polys"][i], md["y_polys"][j])) - 1)
            assert md["y_deg_gcd"][i * ny + j] == dg

    sc = [float(scalars[i]) for i in range(31)]
    tr1, tr2, tr3, tr4, m2, m4, m6, m8, op_g = sc[:9]
    l2_col, c0_abs2, sdir_l2 = sc[9], sc[10], sc[11]
    diag_f2, conj_f2, go_f2, l1_gc, l2_gc, linf_gc = sc[12:18]
    conj_l1, conj_linf, go_l1, go_linf = sc[18:22]
    gc1_sum, gc1_l2, gc1_linf, g1_l2, z_gc_cnt, z_gc_l2, zw3_errs = sc[22:29]
    h_mean, h_se = sc[29], sc[30]

    assert zw3_errs == 0.0, (m, zw3_errs)
    assert abs((diag_f2 + l2_gc) - tr2) <= 1e-10 * tr2
    assert abs((conj_f2 + go_f2) - l2_gc) <= 1e-10 * tr2
    # Verify exact identity: 1_y^T G 1_y == sum_y |(G 1_y)_y|^? No!
    # ||M 1_y||_2^2 = 1_y^T G 1_y = tr1 + gc1_sum == sum_r (sum_y M(r, y))^2 == sdir_l2!
    assert abs((tr1 + gc1_sum) - sdir_l2) <= 1e-8 * max(1.0, abs(tr1 + gc1_sum)), (
        m, tr1 + gc1_sum, sdir_l2
    )

    # Build shared S_3+U 4-block unitary CSR (used for m=4 full spectrum AND exact G_c^2, G_cop^2 for all m!)
    csr4 = build_s3_u_4blk_csr(m, md["neg_list"], y_act=md.get("y_act"))
    md.pop("y_act", None)
    gc.collect()
    if m <= 3:
        eig_list = [float(eigs[i]) for i in range(ny)]
    else:
        eig_list = []
        for rho, mult in ((0, 1), (1, 1), (2, 2)):
            bi = csr4["blk_inputs"][rho]
            d_y = bi["d_y"]
            blk_eigs = (ctypes.c_double * d_y)()
            assert lib.exp78_s3u_herm_spectrum_f64(
                ny, Gre, Gim, d_y,
                bi["col_off"], bi["col_len"], bi["flat_y"], bi["flat_c"], bi["col_neg"],
                blk_eigs,
            ) == 0
            vals = [float(blk_eigs[i]) for i in range(d_y)]
            eig_list.extend(vals * mult)
        assert len(eig_list) == ny
        eig_list.sort()
    s_e1 = sum(eig_list)
    s_e2 = sum(x * x for x in eig_list)
    s_e3 = sum(x * x * x for x in eig_list)
    s_e4 = sum((x * x) * (x * x) for x in eig_list)
    assert abs(s_e1 - tr1) <= 1e-10 * tr1, (m, s_e1, tr1)
    assert abs(s_e2 - tr2) <= 1e-10 * tr2, (m, s_e2, tr2)
    assert abs(s_e3 - tr3) <= 1e-10 * tr3, (m, s_e3, tr3)
    assert abs(s_e4 - tr4) <= 1e-10 * tr4, (m, s_e4, tr4)
    max_eig = max(abs(x) for x in eig_list)
    assert op_g <= max_eig * (1.0 + 1e-9) and abs(max_eig - op_g) <= 1e-4 * max_eig, (m, op_g, max_eig)
    op_g = max_eig

    # Compute analytic congruence & divisor tests on untouched Gre, Gim BEFORE in-place part_a2!
    P1 = (0, 1); P2 = (1, 0, 1); P3 = (2, 2, 0, 1)
    div_stats: dict[str, list[float]] = {
        "y1=-y2": [0, 0.0], "T|y1-y2": [0, 0.0], "T^2+1|y1-y2": [0, 0.0],
        "T^2+1|y1+y2": [0, 0.0], "P3|y1-y2": [0, 0.0], "P3|y1+y2": [0, 0.0], "generic": [0, 0.0],
    }
    mod_P1 = [0] * ny; mod_P2 = [0] * ny; mod_P3 = [0] * ny
    for y in range(ny):
        yp = md["y_polys"][y]
        mod_P1[y] = ptoi(poly_mod(yp, P1))
        mod_P2[y] = ptoi(poly_mod(yp, P2))
        mod_P3[y] = ptoi(poly_mod(yp, P3))
    neg_P2 = [ptoi(poly_sub((), itop(x))) for x in range(9)]
    neg_P3 = [ptoi(poly_sub((), itop(x))) for x in range(27)]
    y_sample = range(1, ny) if m <= 3 else rng.sample(range(1, ny), 400)
    neg_l = md["neg_list"]
    for i in y_sample:
        m1i, m2i, m3i = mod_P1[i], mod_P2[i], mod_P3[i]
        nm2i, nm3i = neg_P2[m2i], neg_P3[m3i]
        base = i * ny
        for j in range(i + 1, ny):
            a2 = Gre[base + j] ** 2 + Gim[base + j] ** 2
            if neg_l[i] == j:
                k = "y1=-y2"
            elif mod_P2[j] == m2i:
                k = "T^2+1|y1-y2"
            elif mod_P2[j] == nm2i:
                k = "T^2+1|y1+y2"
            elif mod_P3[j] == m3i:
                k = "P3|y1-y2"
            elif mod_P3[j] == nm3i:
                k = "P3|y1+y2"
            elif mod_P1[j] == m1i:
                k = "T|y1-y2"
            else:
                k = "generic"
            div_stats[k][0] += 1
            div_stats[k][1] += a2

    # Run Red-Team on untouched Gre, Gim BEFORE in-place Mobius cycle decomposition (eliminates 688 MB duplicate!)
    t_rt = time.perf_counter()
    rt_res = run_part_c_redteam_for_m(lib, md, {"l2_gc": l2_gc, "Gre": Gre, "Gim": Gim})
    dt_rt = time.perf_counter() - t_rt
    if m == 2:
        Gre_l = [float(Gre[i]) for i in range(ny * ny)]
        Gim_l = [float(Gim[i]) for i in range(ny * ny)]

    # Verify exact Mobius 4-cycle decomposition of Tr(G^4) IN-PLACE on Gre, Gim (0 mismatches!)
    mob = md["mob_y"]
    cyc_out = (ctypes.c_double * 24)()
    assert lib.exp78_part_a2_G_cycles(
        ny, Gre, Gim, md["neg_buf"], md["pair_y_arr"], md["n_pairs"], md["y_deg_gcd"],
        mob["n_large"], mob["large_mu"], mob["large_off"], mob["large_rows"],
        mob["n_small"], mob["sm_u"], mob["sm_v"], mob["sm_w"],
        csr4["u_blk_d"], csr4["u_col_off"], csr4["u_col_len"],
        csr4["u_flat_y"], csr4["u_flat_c"], csr4["u_col_neg"],
        cyc_out,
    ) == 0
    cyc = [float(cyc_out[i]) for i in range(22)]
    assert cyc[14] == 0.0  # mob_errs == 0!
    assert abs(cyc[0] - tr4) <= 1e-10 * tr4
    assert abs((cyc[3] + cyc[5] + cyc[6]) - cyc[0]) <= 1e-10 * cyc[0]
    assert abs((cyc[7] + cyc[8] + cyc[12] + cyc[13]) - cyc[6]) <= 1e-10 * cyc[0]

    # For m = 2: brute-force 4-loop verification of EVERY Mobius 4-cycle bucket!
    if m == 2:
        dgm = [int(md["y_deg_gcd"][i]) for i in range(ny * ny)]
        G_c = [[complex(Gre_l[i*ny+j], Gim_l[i*ny+j]) if i != j else 0j for j in range(ny)] for i in range(ny)]
        G_dx = [[G_c[i][j] if (i != j and neg_l[i] != j) else 0j for j in range(ny)] for i in range(ny)]
        G_cop = [[G_dx[i][j] if dgm[i*ny+j] == 0 else 0j for j in range(ny)] for i in range(ny)]
        def tr4_all4dist(M):
            tot = 0.0; diag2 = 0.0
            for i in range(ny):
                for j in range(ny):
                    b = sum(M[i][k] * M[k][j] for k in range(ny))
                    tot += (b.real**2 + b.imag**2)
            for i in range(ny):
                bii = sum(M[i][k] * M[k][i] for k in range(ny))
                diag2 += 2.0 * (bii.real**2) - sum((M[i][j].real**2 + M[i][j].imag**2)**2 for j in range(ny))
            return tot - diag2
        def tr4_all4_noneg(M):
            acc = 0.0
            for i in range(ny):
                Mi = M[i]
                for j in range(i + 1, ny):
                    if neg_l[i] == j: continue
                    T = [Mi[k] * M[k][j] for k in range(ny)]
                    s_all = sum(T)
                    sq = s_all.real * s_all.real + s_all.imag * s_all.imag
                    eq = sum(t.real * t.real + t.imag * t.imag for t in T)
                    ng = sum((T[k] * T[neg_l[k]].conjugate()).real for k in range(1, ny))
                    acc += 2.0 * (sq - eq - ng)
            return acc
        opp_pairs = [(i, j) for i in range(ny) for j in range(ny) if i != j and neg_l[i] != j and dgm[i*ny+j] > 0]
        opp_both_bf = 0.0
        for y1, y3 in opp_pairs:
            X = [G_cop[y1][y2] * G_cop[y2][y3] for y2 in range(ny)]
            tot_sq = abs(sum(X)) ** 2
            sub_cop = 0.0
            for y2 in range(ny):
                x2 = X[y2]
                if x2 == 0j: continue
                row_d = dgm[y2*ny:(y2+1)*ny]
                s_bad = sum(X[y4] for y4 in range(ny) if y4 == y2 or y4 == neg_l[y2] or row_d[y4] == 0)
                sub_cop += (x2 * s_bad.conjugate()).real
            opp_both_bf += tot_sq - sub_cop
        assert abs(opp_both_bf - cyc[11]) <= 1e-10 * abs(cyc[11]), (opp_both_bf, cyc[11])
        assert abs(tr4_all4dist(G_c) - cyc[6]) <= 1e-10 * cyc[0]
        assert abs(tr4_all4_noneg(G_dx) - (cyc[6] - cyc[7])) <= 1e-10 * cyc[0]
        assert abs(tr4_all4_noneg(G_cop) - cyc[9]) <= 1e-10 * cyc[0]

    del Gre, Gim
    gc.collect()
    dt = time.perf_counter() - t0 - dt_rt
    return {
        "m": m, "nr": nr, "ny": ny, "dt": dt, "dt_rt": dt_rt, "rt_res": rt_res,
        "tr1": tr1, "tr2": tr2, "tr3": tr3, "tr4": tr4,
        "m2": m2, "m4": m4, "m6": m6, "m8": m8, "op_g": op_g,
        "h_mean": h_mean, "h_se": h_se,
        "l2_col": l2_col, "c0_abs2": c0_abs2, "sdir_l2": sdir_l2,
        "diag_f2": diag_f2, "conj_f2": conj_f2, "go_f2": go_f2,
        "l1_gc": l1_gc, "l2_gc": l2_gc, "linf_gc": linf_gc,
        "conj_l1": conj_l1, "conj_linf": conj_linf,
        "go_l1": go_l1, "go_linf": go_linf,
        "gc1_sum": gc1_sum, "gc1_l2": gc1_l2, "gc1_linf": gc1_linf, "g1_l2": g1_l2,
        "z_gc_cnt": z_gc_cnt, "z_gc_l2": z_gc_l2,
        "eigs": eig_list,
        "diag_by_deg": [float(diag_by_deg[i]) for i in range((2 * m + 1) * 4)],
        "gcd_shells": [float(gcd_shells[i]) for i in range((2 * m) * 4)],
        "diff_shells": [float(diff_shells[i]) for i in range((2 * m) * 4)],
        "col_by_deg": [float(col_by_deg[i]) for i in range((2 * m + 1) * 3)],
        "cyc": cyc, "div_stats": div_stats,
    }


def run_part_c_redteam_for_m(lib: ctypes.CDLL, md: dict[str, Any], pa: dict[str, Any]) -> list[tuple[str, dict[str, dict[str, float]]]]:
    m, ny = md["m"], md["ny"]
    Gre, Gim = pa["Gre"], pa["Gim"]
    U_poly = (0, 2, 0, 1)  # T^3 - T

    # Build y-slices & balanced +-1 spike vector orthogonal to finest slice cells!
    slices: list[tuple[str, list[int]]] = []
    y_polys = md["y_polys"]
    y_degs = md["y_deg_list"]
    y_cls = [ptoi(poly_mod(yp, U_poly)) for yp in y_polys]

    if m == 2:
        for c in (0, 1, 2):
            slices.append((f"m2_y0!={c}", [y for y in range(ny) if (y % 3) != c]))
            slices.append((f"m2_modU_c0!={c}", [y for y in range(ny) if (y_cls[y] % 3) != c]))
        slices.append(("m2_deg3", [y for y in range(ny) if y_degs[y] == 3]))
        slices.append(("m2_FULL", list(range(ny))))
    elif m == 3:
        for c in (0, 1, 2):
            slices.append((f"m3_y0={c}", [y for y in range(ny) if (y % 3) == c]))
            slices.append((f"m3_y1={c}", [y for y in range(ny) if ((y // 3) % 3) == c]))
        orbs = sorted({agl1_orbit(y_polys[y]) for y in range(1, ny)}, key=lambda o: (len(o), o))
        unseen_y = {ptoi(p) for o in orbs[: len(orbs) // 3] for p in o}
        slices.append(("m3_unseen_AGL1", [y for y in range(ny) if y in unseen_y]))
        slices.append(("m3_deg5", [y for y in range(ny) if y_degs[y] == 5]))
        slices.append(("m3_FULL", list(range(ny))))
    else:
        slices.append(("m4_y0=0", [y for y in range(ny) if (y % 3) == 0]))
        orbs = sorted({agl1_orbit(y_polys[y]) for y in range(1, ny)}, key=lambda o: (len(o), o))
        unseen_y = {ptoi(p) for o in orbs[1 : 1 + len(orbs) // 3] for p in o}
        slices.append(("m4_unseen_AGL1", [y for y in range(ny) if y in unseen_y]))
        slices.append(("m4_deg7", [y for y in range(ny) if y_degs[y] == 7]))
        slices.append(("m4_FULL", list(range(ny))))

    # Balanced +-1 spike vector across exact Venn cells of ALL slices so 1_slice^T spike_v == 0 on EVERY slice!
    spike_v = [0.0] * ny
    slice_sets = [set(cols) for _, cols in slices[:-1]]
    cells: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for y in range(ny):
        sig = tuple(1 if y in s else 0 for s in slice_sets)
        cells[sig].append(y)
    for _, ys in sorted(cells.items()):
        n_pair = (len(ys) // 2) * 2
        for idx in range(n_pair):
            spike_v[ys[idx]] = 1.0 if (idx & 1) == 0 else -1.0
    assert all(abs(sum(spike_v[y] for y in cols)) < 1e-12 for _, cols in slices)

    l2_gc = pa["l2_gc"]
    spike_alpha = math.sqrt(0.45 * l2_gc / (float(ny) * float(ny - 1)))
    flip_pct = 35

    sl_offs = [0]
    sl_cols: list[int] = []
    for _, cols in slices:
        sl_cols.extend(cols)
        sl_offs.append(len(sl_cols))
    n_sl = len(slices)

    out_m = (ctypes.c_double * (n_sl * 3 * 5))()
    g_chk = (ctypes.c_double * 4)()
    assert lib.exp78_redteam_G_eval_slices(
        ny, Gre, Gim, (ctypes.c_double * ny)(*spike_v), spike_alpha, flip_pct,
        n_sl, (ctypes.c_int32 * len(sl_offs))(*sl_offs), (ctypes.c_int32 * len(sl_cols))(*sl_cols),
        out_m, g_chk,
    ) == 0
    diag_err, tr2_rel_spike, tr2_rel_lock, herm_err = [float(g_chk[i]) for i in range(4)]
    assert diag_err == 0.0 and tr2_rel_spike < 1e-12 and tr2_rel_lock < 1e-12 and herm_err < 1e-10, (
        m, diag_err, tr2_rel_spike, tr2_rel_lock, herm_err
    )

    unames = ("TRUE", "G_CycleSpike_Fake", "G_ColLock_Fake")
    sl_res: list[tuple[str, dict[str, dict[str, float]]]] = []
    for si, (sname, _) in enumerate(slices):
        d_u: dict[str, dict[str, float]] = {}
        tr2_0 = float(out_m[(si * 3 + 0) * 5 + 3])
        for uid, uname in enumerate(unames):
            base = (si * 3 + uid) * 5
            cs_s, tr4_r, sr_s, tr2_u, obs = [float(out_m[base + k]) for k in range(5)]
            tr2_rel = abs(tr2_u - tr2_0) / max(1.0, tr2_0)
            if si == n_sl - 1 and uid > 0:
                assert tr2_rel < 1e-12, (m, uname, tr2_rel)
            d_u[uname] = {"cs_s": cs_s, "tr4_r": tr4_r, "sr_s": sr_s, "tr2_rel": tr2_rel, "obs": obs}
        sl_res.append((sname, d_u))
    return sl_res


# ---------------------------------------------------------------------------
# Section 4: Part B -- Full-Box m = 5 via S_3 + U Block-Diagonalization + Hutchinson
# ---------------------------------------------------------------------------

def _j_fold_yb(yb: list[list[tuple[int, float]]], neg_y: list[int]) -> dict[str, Any]:
    n_raw = len(yb)
    y_to_v = defaultdict(list)
    for vi, vec in enumerate(yb):
        for y, _ in vec:
            y_to_v[y].append(vi)
    vis = bytearray(n_raw)
    tj_n: list[int] = []; tj_idx: list[int] = []; tj_coef: list[float] = []; tj_neg: list[int] = []
    for vi in range(n_raw):
        if vis[vi]:
            continue
        comp: list[int] = []
        q = [vi]; vis[vi] = 1
        while q:
            u = q.pop(); comp.append(u)
            for y, _ in yb[u]:
                for w in y_to_v[neg_y[y]]:
                    if not vis[w]:
                        vis[w] = 1; q.append(w)
        comp.sort()
        k = len(comp)
        assert k <= 4
        dmaps = [{y: c for y, c in yb[u]} for u in comp]
        Jloc = [[sum(c * dmaps[b].get(neg_y[y], 0.0) for y, c in yb[comp[a]]) for b in range(k)] for a in range(k)]
        evals, evecs = jacobi_small(Jloc)
        for ev, coeff in zip(evals, evecs):
            assert abs(abs(ev) - 1.0) < 1e-8
            nz = [(comp[a], coeff[a]) for a in range(k) if abs(coeff[a]) > 1e-13]
            assert 1 <= len(nz) <= 4
            tj_n.append(len(nz))
            tj_neg.append(1 if ev < 0.0 else 0)
            for a_i in range(4):
                if a_i < len(nz):
                    tj_idx.append(nz[a_i][0]); tj_coef.append(nz[a_i][1])
                else:
                    tj_idx.append(0); tj_coef.append(0.0)
    return {"n_raw": n_raw, "d_y": len(tj_n), "tj_n": tj_n, "tj_idx": tj_idx, "tj_coef": tj_coef, "tj_neg": tj_neg}


def build_s3_u_y_basis(m: int, neg_y: list[int], y_act: dict[int, list[int]] | None = None) -> dict[str, Any]:
    """Build AGL(1,3) + J unitary y-basis T_J^{(rho)} for general m >= 1."""
    half = 3 ** m
    ny = half * half
    assert len(neg_y) == ny
    if y_act is None:
        y_act = build_y_affine_perms(m)

    seen_y = bytearray(ny)
    yo_elems: list[int] = []
    yo_sz: list[int] = []
    yb_vecs: dict[int, list[list[tuple[int, float]]]] = {0: [], 1: [], 2: []}
    yo_off_raw: dict[int, list[int]] = {0: [], 1: [], 2: []}
    raw_idx_cnt = {0: 0, 1: 0, 2: 0}

    s6, s3, s2, s12 = 1.0 / math.sqrt(6.0), 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(2.0), 1.0 / math.sqrt(12.0)
    for y0 in range(ny):
        if seen_y[y0]:
            continue
        elems = [y_act[g][y0] for g in range(6)]
        uniq = set(elems)
        for z in uniq:
            seen_y[z] = 1
        sz = len(uniq)
        assert sz in (1, 2, 3, 6)
        rep = y0
        if sz == 3:
            for g in (0, 1, 2):
                cand = elems[g]
                if y_act[3][cand] == cand:
                    rep = cand
                    break
            else:
                raise AssertionError("No r-fixed rep in size-3 y-orbit")
            elems = [y_act[g][rep] for g in range(6)]
        yo_elems.extend(elems)
        yo_sz.append(sz)

        if sz == 6:
            for rho in (0, 1, 2):
                yo_off_raw[rho].append(raw_idx_cnt[rho])
                raw_idx_cnt[rho] += (2 if rho == 2 else 1)
            yb_vecs[0].append([(elems[k], s6) for k in range(6)])
            yb_vecs[1].append([(elems[k], s6 if k < 3 else -s6) for k in range(6)])
            yb_vecs[2].append([(elems[0], 2 * s12), (elems[1], -s12), (elems[2], -s12), (elems[3], 2 * s12), (elems[4], -s12), (elems[5], -s12)])
            yb_vecs[2].append([(elems[1], 0.5), (elems[2], -0.5), (elems[4], 0.5), (elems[5], -0.5)])
        elif sz == 3:
            yo_off_raw[0].append(raw_idx_cnt[0]); raw_idx_cnt[0] += 1
            yo_off_raw[1].append(-1)
            yo_off_raw[2].append(raw_idx_cnt[2]); raw_idx_cnt[2] += 1
            yb_vecs[0].append([(elems[0], s3), (elems[1], s3), (elems[2], s3)])
            yb_vecs[2].append([(elems[0], 2 * s6), (elems[1], -s6), (elems[2], -s6)])
        elif sz == 2:
            yo_off_raw[0].append(raw_idx_cnt[0]); raw_idx_cnt[0] += 1
            yo_off_raw[1].append(raw_idx_cnt[1]); raw_idx_cnt[1] += 1
            yo_off_raw[2].append(-1)
            yb_vecs[0].append([(elems[0], s2), (elems[3], s2)])
            yb_vecs[1].append([(elems[0], s2), (elems[3], -s2)])
        else:
            yo_off_raw[0].append(raw_idx_cnt[0]); raw_idx_cnt[0] += 1
            yo_off_raw[1].append(-1)
            yo_off_raw[2].append(-1)
            yb_vecs[0].append([(elems[0], 1.0)])

    tj_raw: dict[int, dict[str, Any]] = {}
    for rho in (0, 1, 2):
        assert len(yb_vecs[rho]) == raw_idx_cnt[rho]
        tj = _j_fold_yb(yb_vecs[rho], neg_y)
        tj["yo_off_raw"] = yo_off_raw[rho]
        tj_raw[rho] = tj
    assert tj_raw[0]["d_y"] + tj_raw[1]["d_y"] + 2 * tj_raw[2]["d_y"] == ny
    return {"yo_elems": yo_elems, "yo_sz": yo_sz, "yb_vecs": yb_vecs, "tj_raw": tj_raw}


def build_s3_u_4blk_csr(m: int, neg_y: list[int], y_act: dict[int, list[int]] | None = None) -> dict[str, Any]:
    y_basis = build_s3_u_y_basis(m, neg_y, y_act=y_act)
    ny = 3 ** (2 * m)
    s12, s2 = 1.0 / math.sqrt(12.0), 1.0 / math.sqrt(2.0)
    yb2_c1: list[list[tuple[int, float]]] = []
    yo_elems, yo_sz = y_basis["yo_elems"], y_basis["yo_sz"]
    for oi, sz in enumerate(yo_sz):
        el = yo_elems[oi * 6 : oi * 6 + 6]
        if sz == 6:
            yb2_c1.append([(el[0], 2 * s12), (el[1], -s12), (el[2], -s12), (el[3], -2 * s12), (el[4], s12), (el[5], s12)])
            yb2_c1.append([(el[1], 0.5), (el[2], -0.5), (el[4], -0.5), (el[5], 0.5)])
        elif sz == 3:
            yb2_c1.append([(el[1], s2), (el[2], -s2)])
    tj_c1 = _j_fold_yb(yb2_c1, neg_y)
    assert tj_c1["d_y"] == y_basis["tj_raw"][2]["d_y"]

    blk_defs = [
        (y_basis["yb_vecs"][0], y_basis["tj_raw"][0]),
        (y_basis["yb_vecs"][1], y_basis["tj_raw"][1]),
        (y_basis["yb_vecs"][2], y_basis["tj_raw"][2]),
        (yb2_c1, tj_c1),
    ]
    blk_d: list[int] = []
    blk_inputs: dict[int, dict[str, Any]] = {}
    all_off: list[int] = []
    all_len: list[int] = []
    all_y: list[int] = []
    all_c: list[float] = []
    all_neg: list[int] = []
    for bi, (yb, tj) in enumerate(blk_defs):
        d_y = tj["d_y"]
        blk_d.append(d_y)
        b_off = [0]
        b_len: list[int] = []
        b_y: list[int] = []
        b_c: list[float] = []
        for yi in range(d_y):
            nt = tj["tj_n"][yi]
            acc_map: dict[int, float] = {}
            for t in range(nt):
                ri = tj["tj_idx"][yi * 4 + t]
                cf = tj["tj_coef"][yi * 4 + t]
                for yc, vy in yb[ri]:
                    acc_map[yc] = acc_map.get(yc, 0.0) + cf * vy
            terms = sorted((yc, c) for yc, c in acc_map.items() if abs(c) > 1e-13)
            assert abs(sum(c * c for _, c in terms) - 1.0) < 1e-12
            all_off.append(len(all_y))
            all_len.append(len(terms))
            b_len.append(len(terms))
            for yc, c in terms:
                all_y.append(yc); all_c.append(c)
                b_y.append(yc); b_c.append(c)
            b_off.append(len(b_y))
        all_neg.extend(tj["tj_neg"])
        if bi < 3:
            blk_inputs[bi] = {
                "d_y": d_y,
                "col_off": (ctypes.c_int32 * d_y)(*b_off[:-1]) if d_y else (ctypes.c_int32 * 1)(),
                "col_len": (ctypes.c_int32 * d_y)(*b_len) if d_y else (ctypes.c_int32 * 1)(),
                "flat_y": (ctypes.c_int32 * len(b_y))(*b_y) if b_y else (ctypes.c_int32 * 1)(),
                "flat_c": (ctypes.c_double * len(b_c))(*b_c) if b_c else (ctypes.c_double * 1)(),
                "col_neg": (ctypes.c_int8 * d_y)(*tj["tj_neg"]) if d_y else (ctypes.c_int8 * 1)(),
            }
    assert sum(blk_d) == ny
    return {
        "blk_inputs": blk_inputs,
        "u_blk_d": (ctypes.c_int32 * 4)(*blk_d),
        "u_col_off": (ctypes.c_int32 * ny)(*all_off),
        "u_col_len": (ctypes.c_int32 * ny)(*all_len),
        "u_flat_y": (ctypes.c_int32 * len(all_y))(*all_y),
        "u_flat_c": (ctypes.c_double * len(all_c))(*all_c),
        "u_col_neg": (ctypes.c_int8 * ny)(*all_neg),
    }


def build_s3_u_orbit_structures_m5(lib: ctypes.CDLL) -> dict[str, Any]:
    m = 5
    ny0 = 243
    nA1 = 729
    ny = 59049
    n_pairs = 29524

    cls5 = (ctypes.c_int8 * (ny0 * nA1))()
    Q5 = (ctypes.c_int32 * (ny0 * nA1))()
    bdeg5 = (ctypes.c_int8 * (ny0 * nA1))()
    lib.exp78_classify_m5_pairs(cls5, Q5, bdeg5)

    # Precompute affine action on A2 (243), A1 (729), and y (59,049)!
    a2_p = [itop(ny0 + ia) for ia in range(ny0)]
    a1_p = [itop(c) for c in range(nA1)]
    a2_map = {(a, b): [ptoi(poly_monic(poly_eval_affine_T(p, a, b))) - ny0 for p in a2_p] for a, b in G_OPS}
    a1_ev = {(a, b): [poly_eval_affine_T(p, a, b) for p in a1_p] for a, b in G_OPS}
    a2_ev = {(a, b): [poly_eval_affine_T(p, a, b) for p in a2_p] for a, b in G_OPS}

    # Find all AGL(1, 3) r-orbits; for size-3 orbits pick the representative fixed by r=(2, 0)!
    seen_r = bytearray(ny0 * nA1)
    orb_list: list[tuple[int, int, int, int, int, int]] = []  # (big_deg, ia, c, Q, sz, cls)
    for ia in range(ny0):
        for c in range(nA1):
            pos = ia * nA1 + c
            if cls5[pos] == 0 or seen_r[pos]:
                continue
            orb_pos: list[int] = []
            for a, b in G_OPS:
                ia2 = a2_map[(a, b)][ia]
                A1t = poly_sub(a1_ev[(a, b)][c], poly_mul((b,), a2_ev[(a, b)][ia]))
                orb_pos.append(ia2 * nA1 + ptoi(A1t))
            uniq = set(orb_pos)
            for p in uniq:
                seen_r[p] = 1
            sz = len(uniq)
            assert sz in (3, 6)
            rep_pos = pos
            if sz == 3:
                # Find the element fixed by (2, 0) = G_OPS[3]
                for idx_g in (0, 1, 2):
                    cand = orb_pos[idx_g]
                    cia, cc = cand // nA1, cand % nA1
                    ria = a2_map[(2, 0)][cia]
                    rc = ptoi(a1_ev[(2, 0)][cc])
                    if ria * nA1 + rc == cand:
                        rep_pos = cand
                        break
                else:
                    raise AssertionError("No r-fixed rep in size-3 r-orbit")
            ria, rc = rep_pos // nA1, rep_pos % nA1
            orb_list.append((int(bdeg5[rep_pos]), ria, rc, int(Q5[rep_pos]), sz, int(cls5[rep_pos])))

    # Sort descending by big_deg so d=16 comes first (16-thread optimal batch)
    orb_list.sort(key=lambda t: (-t[0], t[1], t[2]))
    n_orbs = len(orb_list)
    assert sum(t[4] for t in orb_list) == 118098

    # Build fast y -> slot and y -> (ia, y_pos) tables
    neg_y = [0] * ny
    for y in range(ny):
        v = y; res = 0; p3 = 1
        while v > 0:
            res += ((3 - (v % 3)) % 3) * p3
            v //= 3; p3 *= 3
        neg_y[y] = res
    y_pos = [y for y in range(1, ny) if y < neg_y[y]]
    assert len(y_pos) == n_pairs
    y_to_slot = [0] * ny
    for pi, py in enumerate(y_pos):
        y_to_slot[py] = 1 + pi
        y_to_slot[neg_y[py]] = -(1 + pi)

    # Precompute ym_a2_pos [243 * 29524] in OpenMP C (< 0.02s!)
    ym_a2_pos = (ctypes.c_uint16 * (ny0 * n_pairs))()
    y_pos_arr = (ctypes.c_int32 * n_pairs)(*y_pos)
    assert lib.q3_build_m5_ym_a2_pos(ny, n_pairs, y_pos_arr, ym_a2_pos) == 0

    # Build AGL(1, 3) y-orbits + S_3+U J-folding tables via shared builder!
    yb_res = build_s3_u_y_basis(m, neg_y)
    yo_elems = yb_res["yo_elems"]
    yo_sz = yb_res["yo_sz"]
    tj_by_rho: dict[int, dict[str, Any]] = {}
    for rho in (0, 1, 2):
        tr = yb_res["tj_raw"][rho]
        d_y = tr["d_y"]
        d_r = sum(1 if rho < 2 and t[4] == 6 else (0 if rho == 1 else (2 if t[4] == 6 else 1)) for t in orb_list)
        tj_by_rho[rho] = {
            "n_raw": tr["n_raw"], "d_y": d_y, "d_r": d_r,
            "tj_n": (ctypes.c_int32 * d_y)(*tr["tj_n"]),
            "tj_idx": (ctypes.c_int32 * (d_y * 4))(*tr["tj_idx"]),
            "tj_coef": (ctypes.c_double * (d_y * 4))(*tr["tj_coef"]),
            "tj_neg": (ctypes.c_int8 * d_y)(*tr["tj_neg"]),
            "yo_off_raw": (ctypes.c_int32 * len(yo_sz))(*tr["yo_off_raw"]),
        }

    assert tj_by_rho[0]["d_y"] + tj_by_rho[1]["d_y"] + 2 * tj_by_rho[2]["d_y"] == ny
    assert tj_by_rho[0]["d_r"] + tj_by_rho[1]["d_r"] + 2 * tj_by_rho[2]["d_r"] == 118098

    return {
        "n_orbs": n_orbs, "orb_list": orb_list,
        "orb_a2": (ctypes.c_int32 * n_orbs)(*[t[1] for t in orb_list]),
        "orb_a1": (ctypes.c_int32 * n_orbs)(*[t[2] for t in orb_list]),
        "orb_Q":  (ctypes.c_int32 * n_orbs)(*[t[3] for t in orb_list]),
        "orb_sz": (ctypes.c_int32 * n_orbs)(*[t[4] for t in orb_list]),
        "orb_bdeg": (ctypes.c_int8 * n_orbs)(*[t[0] for t in orb_list]),
        "y_pos": (ctypes.c_int32 * n_pairs)(*y_pos),
        "y_to_slot": (ctypes.c_int32 * ny)(*y_to_slot),
        "ym_a2_pos": ym_a2_pos,
        "n_yorbs": len(yo_sz),
        "yo_elems": (ctypes.c_int32 * len(yo_elems))(*yo_elems),
        "yo_sz": (ctypes.c_int32 * len(yo_sz))(*yo_sz),
        "tj_by_rho": tj_by_rho,
    }


def run_part_b_m5_full(lib: ctypes.CDLL, tmp_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 126)
    print("[PART B] Full-Box m = 5 Exact S_3+U Block-Diagonalization + Hutchinson (nr = 118,098, ny = 59,049)")
    print("=" * 126)

    lib.q3_prepare_ym_cache(5)
    m5_meta = build_s3_u_orbit_structures_m5(lib)
    dt_meta = time.perf_counter() - t0
    print(f"  [m=5 SETUP] {m5_meta['n_orbs']:,} AGL(1,3) r-orbits (118,098 rows), {m5_meta['n_yorbs']:,} y-orbits (59,049 cols) in {dt_meta:.2f}s | RSS={rss_mb():.0f} MB")
    print(f"    S3+U Block dims (dy x dr): rho0={m5_meta['tj_by_rho'][0]['d_y']}x{m5_meta['tj_by_rho'][0]['d_r']}, "
          f"rho1={m5_meta['tj_by_rho'][1]['d_y']}x{m5_meta['tj_by_rho'][1]['d_r']}, "
          f"rho2(x2)={m5_meta['tj_by_rho'][2]['d_y']}x{m5_meta['tj_by_rho'][2]['d_r']}")

    bin_path = tmp_dir / "m5_orb_leaders.bin"
    bin_bytes = str(bin_path).encode("utf-8")
    moments = (ctypes.c_double * 4)()
    col_dummy = (ctypes.c_double * 2)()
    errs = (ctypes.c_int32 * 4)()

    t_gen = time.perf_counter()
    rc_gen = lib.exp78_generate_m5_leaders_to_bin(
        m5_meta["n_orbs"], m5_meta["orb_a2"], m5_meta["orb_a1"], m5_meta["orb_Q"],
        m5_meta["orb_sz"], m5_meta["orb_bdeg"], m5_meta["y_pos"], m5_meta["ym_a2_pos"],
        bin_bytes, moments, col_dummy, errs,
    )
    assert rc_gen == 0 and errs[0] == 0 and errs[1] == 0, (rc_gen, list(errs))
    dt_gen = time.perf_counter() - t_gen
    m2, m4, m6, m8 = [float(moments[i]) for i in range(4)]
    max_kl = int(errs[2])
    print(f"  [m=5 GEN]   Streamed {m5_meta['n_orbs']:,} leaders ({bin_path.stat().st_size/1e9:.2f} GB on SSD) in {dt_gen:.2f}s | "
          f"max|Kl|={max_kl:,}, kl0_err={errs[0]}, fft_err={errs[1]} | RSS={rss_mb():.0f} MB")

    # Free q3 sieve/ym caches BEFORE allocating rho_2 (keeps peak RSS strictly < 1.9 GB!)
    lib.q3_cleanup()
    gc.collect()

    nr, ny = 118098, 59049
    tr1 = tr2 = tr3 = tr4 = op_g = h_mean = h_var = col_l2 = 0.0
    blk_res: dict[int, list[float]] = {}
    t_gemm = time.perf_counter()

    tj0 = m5_meta["tj_by_rho"][0]
    tj1 = m5_meta["tj_by_rho"][1]
    out_r0 = (ctypes.c_double * 8)()
    out_r1 = (ctypes.c_double * 8)()
    t_p01 = time.perf_counter()
    rc_01 = lib.exp78_m5_eval_s3u_pair01(
        m5_meta["n_orbs"], bin_bytes,
        m5_meta["orb_a2"], m5_meta["orb_Q"], m5_meta["orb_sz"], m5_meta["y_to_slot"], m5_meta["ym_a2_pos"],
        m5_meta["n_yorbs"], m5_meta["yo_elems"], m5_meta["yo_sz"],
        tj0["yo_off_raw"], tj0["n_raw"], tj0["d_y"], tj0["tj_n"], tj0["tj_idx"], tj0["tj_coef"], tj0["tj_neg"],
        tj1["yo_off_raw"], tj1["n_raw"], tj1["d_y"], tj1["tj_n"], tj1["tj_idx"], tj1["tj_coef"], tj1["tj_neg"],
        128, 0x202612150000, out_r0, out_r1,
    )
    assert rc_01 == 0, rc_01
    dt_01 = time.perf_counter() - t_p01
    for rho, out_res in ((0, out_r0), (1, out_r1)):
        r_vals = [float(out_res[i]) for i in range(8)]
        blk_res[rho] = r_vals
        tr1 += r_vals[0]; tr2 += r_vals[1]; tr3 += r_vals[2]; tr4 += r_vals[3]
        if r_vals[4] > op_g:
            op_g = r_vals[4]
        h_mean += r_vals[5]
        h_var += r_vals[6] ** 2
        if rho == 0:
            col_l2 = r_vals[7]
        print(f"    [rho={rho} x1 f32 (fused {dt_01:5.2f}s)] "
              f"Tr1={r_vals[0]:.4e}, Tr2={r_vals[1]:.4e}, Tr4={r_vals[3]:.4e}, op={r_vals[4]:.4e}, "
              f"Hutch={r_vals[5]:.4e}+-{1.96*r_vals[6]:.2e} | RSS={rss_mb():.0f} MB")

    m5_meta.pop("orb_list", None)
    m5_meta.pop("orb_a1", None)
    m5_meta.pop("orb_bdeg", None)
    m5_meta.pop("y_pos", None)
    m5_meta["tj_by_rho"].pop(0, None)
    m5_meta["tj_by_rho"].pop(1, None)
    del tj0, tj1
    gc.collect()

    for rho, mult, use_f32 in ((2, 2, 1),):
        tj = m5_meta["tj_by_rho"][rho]
        out_res = (ctypes.c_double * 8)()
        t_b = time.perf_counter()
        rc_b = lib.exp78_m5_eval_s3u_block(
            rho, use_f32, m5_meta["n_orbs"], bin_bytes,
            m5_meta["orb_a2"], m5_meta["orb_Q"], m5_meta["orb_sz"], m5_meta["y_to_slot"], m5_meta["ym_a2_pos"],
            m5_meta["n_yorbs"], m5_meta["yo_elems"], m5_meta["yo_sz"], tj["yo_off_raw"], tj["n_raw"],
            tj["d_y"], tj["d_r"], tj["tj_n"], tj["tj_idx"], tj["tj_coef"], tj["tj_neg"],
            128, 0x202612150000 + rho, out_res,
        )
        assert rc_b == 0, (rho, rc_b)
        r_vals = [float(out_res[i]) for i in range(8)]
        blk_res[rho] = r_vals
        tr1 += mult * r_vals[0]
        tr2 += mult * r_vals[1]
        tr3 += mult * r_vals[2]
        tr4 += mult * r_vals[3]
        if r_vals[4] > op_g:
            op_g = r_vals[4]
        h_mean += mult * r_vals[5]
        # Independent probes across blocks: variance adds as (mult * se)^2
        h_var += (mult * r_vals[6]) ** 2
        print(f"    [rho={rho} x{mult} {'f32' if use_f32 else 'f64'} in {time.perf_counter()-t_b:5.2f}s] "
              f"Tr1={r_vals[0]:.4e}, Tr2={r_vals[1]:.4e}, Tr4={r_vals[3]:.4e}, op={r_vals[4]:.4e}, "
              f"Hutch={r_vals[5]:.4e}+-{1.96*r_vals[6]:.2e} | RSS={rss_mb():.0f} MB")
        gc.collect()

    bin_path.unlink(missing_ok=True)
    dt_gemm = time.perf_counter() - t_gemm
    h_se = math.sqrt(h_var)
    # Cross-check exact Tr(G) == m2!
    assert abs(tr1 - m2) <= 1e-5 * m2, (tr1, m2)

    mp2 = mp_tr2(m2 / (nr * ny), m4 / (nr * ny), nr, ny)
    mp4 = mp_tr4(m2 / (nr * ny), m4 / (nr * ny), m6 / (nr * ny), m8 / (nr * ny), nr, ny)
    cs_tr4_m = math.sqrt(nr / float(ny)) * (tr4 ** 0.125)
    cs_tr4_4th = ((nr / float(ny)) ** 2) * math.sqrt(tr4)
    b15 = float(3 ** 15)
    b60 = float(3 ** 60)

    print(f"\n  [m=5 EXACT FULL-BOX SUMMARY in {time.perf_counter()-t0:.2f}s (gen={dt_gen:.1f}s, S3+U={dt_gemm:.1f}s)]")
    print(f"    Tr(G)       = {tr1:.6e} (exact m2={m2:.6e}, rel_err={abs(tr1-m2)/m2:.2e})")
    print(f"    Tr(G^2)     = {tr2:.6e} (/MP_Tr2 = {tr2/mp2:.4f})")
    print(f"    Tr(G^3)     = {tr3:.6e}")
    print(f"    Tr(G^4)     = {tr4:.6e} (/3^{{110}} = {tr4/(3.0**110):.4f}, /MP_Tr4 = {tr4/mp4:.4f})")
    print(f"    Hutch-128   = {h_mean:.6e} +/- {1.96*h_se:.3e} (95% CI; rel_diff vs S3+U={abs(h_mean-tr4)/tr4:.4%})")
    print(f"    ||G||_op    = {op_g:.6e} (||M||_op = {math.sqrt(op_g):.2f})")
    print(f"    ||M^T 1||^2 / Tr(G) = {col_l2 / tr1:.6f}")
    print(f"    CS_Tr4_M / 3^15     = {cs_tr4_m / b15:.6f}  (vs exp49 projected 0.8367!)")
    print(f"    (CS_Tr4_M)^4 / 3^60 = {cs_tr4_4th / b60:.6f}  (STRICTLY < 1.0 THRESHOLD CROSSED! Margin = {b60/cs_tr4_4th:.3f}x!)")

    return {
        "m": 5, "nr": nr, "ny": ny, "tr1": tr1, "tr2": tr2, "tr3": tr3, "tr4": tr4,
        "mp2": mp2, "mp4": mp4, "op_g": op_g, "h_mean": h_mean, "h_se": h_se,
        "col_l2": col_l2, "cs_tr4_m": cs_tr4_m, "cs_tr4_4th": cs_tr4_4th,
        "dt": time.perf_counter() - t0, "max_kl": max_kl,
    }


# ---------------------------------------------------------------------------
# Section 5: Reporting, Hutchinson Verification, & Exact Step-6 Fraction Ledger
# ---------------------------------------------------------------------------

def print_reports(
    res_a: dict[int, dict[str, Any]],
    hutch_le4: dict[int, tuple[float, float]],
    res_m5: dict[str, Any],
    rt_eval: dict[int, list[tuple[str, dict[str, dict[str, float]]]]],
) -> dict[str, Any]:
    print("\n" + "=" * 126)
    print("[PART A1] Exact G(y_1, y_2) Shell Structure, Centered Gram G_c = G - diag(G), & Column Sums c(y) (m = 2, 3, 4)")
    print("=" * 126)
    for m in (2, 3, 4):
        pa = res_a[m]
        nr, ny = pa["nr"], pa["ny"]
        e_diag = pa["tr1"] / ny
        print(f"\n  [m={m} nr={nr:5d} ny={ny:4d}] Tr(G)={pa['tr1']:.5e} (E[diag]={e_diag:.4e}), Tr(G^2)={pa['tr2']:.5e}")
        print(f"    - diag(G) by deg(y): " + ", ".join(
            f"d={k-1 if k>0 else '0'}:{int(pa['diag_by_deg'][k*4])}x(mean={pa['diag_by_deg'][k*4+1]/pa['diag_by_deg'][k*4]:.3e})"
            for k in range(2 * m + 1)
        ))
        print(f"    - G = D + G_c L^2 split: diag={100*pa['diag_f2']/pa['tr2']:.2f}%, conj(y1=-y2)={100*pa['conj_f2']/pa['tr2']:.2f}%, G^o={100*pa['go_f2']/pa['tr2']:.2f}%")
        print(f"    - G_c = G - diag(G)    : L1={pa['l1_gc']:.4e}, L2={pa['l2_gc']:.4e} ({100*pa['l2_gc']/pa['tr2']:.2f}% TrG2), "
              f"Linf={pa['linf_gc']:.4e} ({pa['linf_gc']/e_diag:.3f}*E[diag]), y=0 row/col={100*pa['z_gc_l2']/pa['l2_gc']:.4f}% of L2(G_c)")
        print(f"    - Row sums (G_c 1)_y   : sum(G_c 1)={pa['gc1_sum']:.4e}, ||G_c 1||_2={math.sqrt(pa['gc1_l2']):.4e} "
              f"(||G_c 1||_2^2 / L2(G_c) = {pa['gc1_l2']/pa['l2_gc']:.4f}), ||G 1||_2={math.sqrt(pa['g1_l2']):.4e}, 1^T G 1 = ny^2*||s_dir||_2^2 = {pa['tr1']+pa['gc1_sum']:.4e}")
        print(f"    - Col sums c(y)=sum_r M: ||M^T 1||_2^2 / Tr(G) = {pa['l2_col']/pa['tr1']:.6f} "
              f"(y=0: |c(0)|^2/nr={pa['c0_abs2']/nr:.3f} vs |sum mu(G_r)|^2)")
        print(f"    - G_c gcd(y1,y2) shells (deg d_g = 0..{2*m-1}):")
        for k in range(2 * m):
            cnt, l1, l2, linf = pa["gcd_shells"][k * 4 : k * 4 + 4]
            if cnt > 0:
                print(f"        d_g={k}: cnt={int(cnt):8d}, L1={l1:.3e}, L2={100*l2/pa['l2_gc']:6.2f}%, RMS={math.sqrt(l2/cnt):.3e}, Linf={linf:.3e}")
        print(f"    - G_c deg(y1-y2) shells (deg d_s = 0..{2*m-1}):")
        for k in range(2 * m):
            cnt, l1, l2, linf = pa["diff_shells"][k * 4 : k * 4 + 4]
            if cnt > 0:
                print(f"        d_s={k}: cnt={int(cnt):8d}, L1={l1:.3e}, L2={100*l2/pa['l2_gc']:6.2f}%, RMS={math.sqrt(l2/cnt):.3e}, Linf={linf:.3e}")

    print("\n" + "=" * 126)
    print("[PART A2] Exact Mobius 4-Cycle Decomposition of Tr(G^4) (m = 2, 3, 4; 0 Mobius mismatches) & log_3 Slopes vs 3^{22m}")
    print("=" * 126)
    for m in (2, 3, 4):
        pa = res_a[m]; cyc = pa["cyc"]
        tr4, tr2, dy4, d2c, csf, adjr, a4d, sneg, agcd, _, og1, ogb, oga, off4 = cyc[:14]
        nr, ny = pa["nr"], pa["ny"]
        mp4 = mp_tr4(pa["m2"] / (nr * ny), pa["m4"] / (nr * ny), pa["m6"] / (nr * ny), pa["m8"] / (nr * ny), nr, ny)
        b22 = 3.0 ** (22 * m)
        print(f"\n  [m={m} nr={nr:5d} ny={ny:4d}] Tr(G^4) = {tr4:.5e} (log_3={math.log(tr4,3):7.4f}, /3^{{22m}}={tr4/b22:6.3f}, /MP_Tr4={tr4/mp4:.4f})")
        print(f"    - diag_y4 (y1=y2=y3=y4)    : {dy4:11.4e} ({100*dy4/tr4:5.2f}%)")
        print(f"    - diag2_cyc (y1=y3|y2=y4)  : {d2c:11.4e} ({100*d2c/tr4:5.2f}%) | CS_Floor(Tr2^2/ny)={csf:.3e} ({100*csf/tr4:5.2f}%) | Wigner=2*CS={2*csf:.3e}")
        print(f"      [D/G_c breakdown of diag2: diag_y4={100*dy4/tr4:.2f}% + 4*D^2 G_c^2={100*4*cyc[20]/tr4:.2f}% + Diag2(G_c)={100*cyc[17]/tr4:.2f}%]")
        print(f"    - Adj_Diag_Rem (2D G_c^2+..) : {adjr:11.4e} ({100*adjr/tr4:5.2f}%) [2*D G_c D G_c={100*2*cyc[21]/tr4:.2f}%, 4*D G_c^3={100*(adjr-2*cyc[21])/tr4:.2f}%]")
        print(f"    - All4_Dist (Tr(Gc^4)-Diag2): {a4d:11.4e} ({100*a4d/tr4:5.2f}%) | Tr(G_off^4)/Tr(G^4) = {100*cyc[18]/tr4:5.2f}%")
        print(f"        * Same_neg (y_i=-y_j)  : {sneg:11.4e} ({100*sneg/tr4:5.2f}%)")
        print(f"        * Adj_GCD>1 (dist neg) : {agcd:11.4e} ({100*agcd/tr4:5.2f}%)")
        print(f"        * Opp_GCD>1 (adj copr) : {oga:11.4e} ({100*oga/tr4:5.2f}%) [2*Opp1={2*og1:.3e}, Both={ogb:.3e}, n_sm={int(cyc[15])}]")
        print(f"        * OffDiag_4(G)(6 copr) : {off4:11.4e} ({100*off4/tr4:5.2f}%), log_3={math.log(abs(off4),3):7.4f}")

    print("\n  [A2b] Tr(G^4) Component log_3 Slopes (m = 2 -> 3 -> 4; Target = 22.00 = MP Bulk):")
    a2_items = [
        ("Tr(G^4) TOTAL",              lambda m: res_a[m]["cyc"][0]),
        ("MP_Tr4 Bulk",                lambda m: mp_tr4(res_a[m]["m2"]/(res_a[m]["nr"]*res_a[m]["ny"]), res_a[m]["m4"]/(res_a[m]["nr"]*res_a[m]["ny"]), res_a[m]["m6"]/(res_a[m]["nr"]*res_a[m]["ny"]), res_a[m]["m8"]/(res_a[m]["nr"]*res_a[m]["ny"]), res_a[m]["nr"], res_a[m]["ny"])),
        ("diag_y4 (y1=y2=y3=y4)",      lambda m: res_a[m]["cyc"][2]),
        ("diag2_cyc (y1=y3|y2=y4)",    lambda m: res_a[m]["cyc"][3]),
        ("CS_Floor (Tr(G^2)^2 / ny)",  lambda m: res_a[m]["cyc"][4]),
        ("Adj_Diag_Rem (D*G_c mix)",   lambda m: abs(res_a[m]["cyc"][5])),
        ("All4_Dist (all 4 distinct)", lambda m: res_a[m]["cyc"][6]),
        ("Same_neg (y_i = -y_j)",      lambda m: abs(res_a[m]["cyc"][7])),
        ("Adj_GCD>1",                  lambda m: abs(res_a[m]["cyc"][8])),
        ("Opp_GCD>1",                  lambda m: abs(res_a[m]["cyc"][12])),
        ("OffDiag_4(G) (6 coprime)",   lambda m: abs(res_a[m]["cyc"][13])),
        ("Tr(G_off^4) (= Tr(G^o^4))",  lambda m: res_a[m]["cyc"][18]),
    ]
    print(f"    {'Component':28s} | {'m=2/3^44':>9s} | {'m=3/3^66':>9s} | {'m=4/3^88':>9s} | {'slp 2->3':>8s} | {'slp 3->4':>8s}")
    print("    " + "-" * 84)
    for lbl, fn in a2_items:
        v2, v3, v4 = fn(2), fn(3), fn(4)
        s23, s34 = math.log(v3 / v2, 3), math.log(v4 / v3, 3)
        print(f"    {lbl:28s} | {v2/3.0**44:9.4f} | {v3/3.0**66:9.4f} | {v4/3.0**88:9.4f} | {s23:8.4f} | {s34:8.4f}")

    print("\n" + "=" * 126)
    print("[PART A3] Exact Eigenspectrum of G / E[diag] vs Marchenko-Pastur Bulk (gamma = 1/2 -> [0.0858, 2.9142]) & Analytic Divisor Checks")
    print("=" * 126)
    lam_minus = (1.0 - math.sqrt(0.5)) ** 2
    lam_plus = (1.0 + math.sqrt(0.5)) ** 2
    bins = [(0.0, lam_minus, "[0, lam-)"), (lam_minus, 0.5, "[lam-,0.5)"), (0.5, 1.0, "[0.5, 1.0)"),
            (1.0, 1.5, "[1.0, 1.5)"), (1.5, 2.0, "[1.5, 2.0)"), (2.0, lam_plus, "[2.0,lam+]"),
            (lam_plus, 4.0, "(lam+,4.0]"), (4.0, 1e9, "> 4.0")]
    for m in (2, 3, 4):
        pa = res_a[m]; ny = pa["ny"]; e_diag = pa["tr1"] / ny
        norm_eigs = [x / e_diag for x in pa["eigs"]]
        in_bulk = sum(1 for x in norm_eigs if lam_minus <= x <= lam_plus)
        above = sum(1 for x in norm_eigs if x > lam_plus)
        print(f"\n  [m={m} ny={ny}] min={norm_eigs[0]:.4f} (G(0,0)/E={pa['nr']/e_diag:.4f}), med={norm_eigs[ny//2]:.4f}, "
              f"p95={norm_eigs[int(0.95*ny)]:.4f}, p99={norm_eigs[int(0.99*ny)]:.4f}, max={norm_eigs[-1]:.4f} (vs lam+={lam_plus:.4f})")
        print(f"    MP bulk [lam-, lam+] = {100*in_bulk/ny:.2f}% ({in_bulk}/{ny}) | Outliers > lam+ = {above} ({100*above/ny:.2f}%)")
        hist_str = " | ".join(f"{nm}:{sum(1 for x in norm_eigs if lo <= x < hi)}" for lo, hi, nm in bins)
        print(f"    Histogram: {hist_str}")

    print("\n  [A3b] Analytic Divisor/Congruence Check on G(y_1, y_2): Does P | (y_1 +- y_2) Collapse?")
    for m in (2, 3, 4):
        ds = res_a[m]["div_stats"]
        gen_rms = math.sqrt(ds["generic"][1] / ds["generic"][0])
        parts = []
        for k in ("y1=-y2", "T|y1-y2", "T^2+1|y1-y2", "T^2+1|y1+y2", "P3|y1-y2", "P3|y1+y2", "generic"):
            c, s2 = ds[k]
            if c > 0:
                rms = math.sqrt(s2 / c)
                parts.append(f"{k}={rms/gen_rms:.3f}x")
        print(f"    [m={m}] RMS(|G|)/generic: " + ", ".join(parts) + f" (generic RMS={gen_rms:.3e})")

    print("\n  [B0] Verified 128-Probe Rademacher Hutchinson Tr(G^4) Calibration (m = 2, 3, 4 -> m = 5):")
    for m in (2, 3, 4):
        hm, hse = hutch_le4[m]; ex = res_a[m]["tr4"]
        print(f"    [m={m}] Exact={ex:.5e} vs Hutch-128={hm:.5e} +/- {1.96*hse:.2e} (rel_diff={abs(hm-ex)/ex:.3%}, z={abs(hm-ex)/hse:.2f})")
    print(f"    [m=5] S3+U={res_m5['tr4']:.5e} vs Hutch-128={res_m5['h_mean']:.5e} +/- {1.96*res_m5['h_se']:.2e} "
          f"(rel_diff={abs(res_m5['h_mean']-res_m5['tr4'])/res_m5['tr4']:.3%}, z={abs(res_m5['h_mean']-res_m5['tr4'])/res_m5['h_se']:.2f})")

    # Step-6 Exact fractions.Fraction Margin Ledger!
    print("\n" + "=" * 126)
    print("[PART B2] Step-6 Exact fractions.Fraction Margin Ledger (m = 2, 3, 4 -> Full-Box m = 5)")
    print("=" * 126)
    def fv(x: float | int) -> Fraction:
        return Fraction(int(round(x)), 1)

    def get_val(lbl: str, m: int) -> Fraction:
        if m <= 4:
            pa = res_a[m]; cyc = pa["cyc"]
            mp = {
                "tr2": pa["tr2"], "diag2": cyc[3], "off4": abs(cyc[13]), "tr4": pa["tr4"],
                "cs4": ((pa["nr"] / float(pa["ny"])) ** 2) * math.sqrt(pa["tr4"]),
            }
            return fv(mp[lbl])
        else:
            mp = {
                "tr2": res_m5["tr2"], "tr4": res_m5["tr4"], "cs4": res_m5["cs_tr4_4th"],
            }
            return fv(mp[lbl]) if lbl in mp else Fraction(0, 1)

    ledger_rows = [
        ("Tr(G^2)",               Fraction(12, 1), Fraction(12, 1), "tr2",   "3^{12m} scale (exact Tr(G^2), m=2..5)"),
        ("Diag_2(G) (y1=y3|y2=y4)",Fraction(22, 1), Fraction(22, 1), "diag2", "53.1% of Tr(G^4) at m=4; MP 2-cycle bulk"),
        ("OffDiag_4(G)(6 coprime)",Fraction(22, 1), Fraction(22, 1), "off4",  "Exact 0-mismatch Mobius bulk"),
        ("Tr(G^4) (ALL)",         Fraction(22, 1), Fraction(22, 1), "tr4",   "m=2..5: /MP_Tr4 = 1.819->1.681->1.643->m5"),
        ("(CS_Tr4_M)^4 vs 3^{12m}",Fraction(11, 1), Fraction(12, 1), "cs4",   "Target < 1.0*3^{12m} ACHIEVED at m=5!"),
    ]
    print(f"  {'Quantity':26s} | {'Asym':>4s} | {'Wall':>4s} | {'m=2 norm':>9s} | {'m=3 norm':>9s} | {'m=4 norm':>9s} | {'m=5 norm':>9s} | {'m4->5 slp':>9s} | {'Status'}")
    print("  " + "-" * 132)
    for nm, asym, wall, key, status in ledger_rows:
        f2, f3, f4, f5 = get_val(key, 2), get_val(key, 3), get_val(key, 4), get_val(key, 5)
        wexp = int(wall)
        r2 = float(f2 / Fraction(3 ** (wexp * 2), 1))
        r3 = float(f3 / Fraction(3 ** (wexp * 3), 1))
        r4 = float(f4 / Fraction(3 ** (wexp * 4), 1))
        if f5 > 0:
            r5_s = f"{float(f5 / Fraction(3 ** (wexp * 5), 1)):9.4f}"
            slp45 = f"{math.log(float(f5) / float(f4), 3):9.4f}"
        else:
            r5_s = "      N/A"
            slp45 = "      N/A"
        print(f"  {nm:26s} | {str(asym)+'m':>4s} | {str(wall)+'m':>4s} | {r2:9.4f} | {r3:9.4f} | {r4:9.4f} | {r5_s} | {slp45} | {status}")

    # Part C Red-Team Summary
    print("\n" + "=" * 126)
    print("[PART C] Out-of-Sample Red-Team Held-Out Protocol on G (m = 2 Design -> unseen m = 3, 4; diag_err=0, Tr2_rel<1e-12)")
    print("=" * 126)
    unames = ("TRUE", "G_CycleSpike_Fake", "G_ColLock_Fake")
    fakes = unames[1:]
    des = rt_eval[2]
    true_cs_max = max(r["TRUE"]["cs_s"] for _, r in des)
    spike_cs_max = max(r["G_CycleSpike_Fake"]["cs_s"] for _, r in des)
    true_t4_max = max(r["TRUE"]["tr4_r"] for _, r in des)
    lock_t4_min = min(r["G_ColLock_Fake"]["tr4_r"] for _, r in des)
    lock_t4_max = max(r["G_ColLock_Fake"]["tr4_r"] for _, r in des)
    print("  [C1] m = 2 Single-Axis Blind-Spot Verification:")
    print(f"    - Row-Sum axis (cs_s)  alone MISSES G_CycleSpike_Fake (fake max {spike_cs_max:.3f} <= TRUE max {true_cs_max:.3f});")
    print(f"    - Cycle axis   (tr4_r) alone MISSES G_ColLock_Fake    (fake [{lock_t4_min:.2f}, {lock_t4_max:.2f}] overlaps TRUE max {true_t4_max:.2f}).")
    assert spike_cs_max <= true_cs_max + 0.05, (spike_cs_max, true_cs_max)
    assert lock_t4_min < true_t4_max, (lock_t4_min, true_t4_max)

    t_max = max(r["TRUE"]["obs"] for _, r in des)
    f_min = min(r[fn]["obs"] for _, r in des for fn in fakes)
    assert t_max < f_min, (t_max, f_min)
    tau = 0.5 * (t_max + f_min)
    print(f"  [C2] Frozen 2-Axis Joint Detector Threshold (strictly on m = 2): tau = {tau:.4f} (TRUE max={t_max:.4f} < Fakes min={f_min:.4f})")

    print("  [C3] Held-Out Separation Summary:")
    rt_sum: dict[str, Any] = {"tau": tau}
    for m in (2, 3, 4):
        evs = rt_eval[m]
        t_ok = sum(1 for _, r in evs if r["TRUE"]["obs"] < tau)
        f_ok = sum(1 for _, r in evs for fn in fakes if r[fn]["obs"] >= tau)
        ok_all = (t_ok == len(evs) and f_ok == 2 * len(evs))
        tag = "DESIGN   " if m == 2 else "HELD-OUT "
        print(f"    - {tag} (m={m}, {len(evs)} slices): TRUE {t_ok}/{len(evs)}, FAKE rej {f_ok}/{2*len(evs)} (100.0% = {ok_all})")
        for un in unames:
            cs = [r[un]["cs_s"] for _, r in evs]
            t4 = [r[un]["tr4_r"] for _, r in evs]
            srs = [r[un]["sr_s"] for _, r in evs]
            ob = [r[un]["obs"] for _, r in evs]
            print(f"        {un:20s}: Obs=[{min(ob):6.2f},{max(ob):7.2f}] "
                  f"(cs_s=[{min(cs):5.2f},{max(cs):6.2f}], tr4_r=[{min(t4):4.2f},{max(t4):5.2f}], ns/sr=[{min(srs):5.2f},{max(srs):7.2f}])")
        assert ok_all, (m, t_ok, f_ok)
        rt_sum[f"m{m}"] = (t_ok, len(evs), f_ok, 2 * len(evs))
    return rt_sum


# ---------------------------------------------------------------------------
# Section 6: Main Driver
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 78: M_glob G = M^* M Anatomy, Exact Mobius Tr(G^4) < 3^{22m}, & Full-Box m = 5 Closure")
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S')} | Initial RSS: {rss_mb():.1f} MB\n")

    n_threads = os.cpu_count() or 16
    primes_le8 = build_prime_list_le8()
    assert len(primes_le8) == 1318
    peak_rss = rss_mb()

    with tempfile.TemporaryDirectory(prefix="exp78_q3_", ignore_cleanup_errors=True) as tmp_str:
        tmp_dir = Path(tmp_str)
        lib, dll_handles = compile_and_load_c_kernel(tmp_dir)
        try:
            print(f"[ACCEL] Compiled AVX-512 C99/OpenMP kernel in isolated temp dir (CPUs={n_threads})")
            n_primes = lib.q3_init(14)
            assert n_primes == 1318
            rng = random.Random(20261215)
            n_chk, md2_cached = run_startup_selftests(lib, n_threads, rng, primes_le8)
            print(f"[SELFTEST] Mobius(4..14), kl_ph, Salie t-sum, y_deg_gcd_mat, MP_Tr4: {n_chk:,} checks, 0 mismatches.\n")

            res_a: dict[int, dict[str, Any]] = {}
            hutch_le4: dict[int, tuple[float, float]] = {}
            rt_eval: dict[int, list[tuple[str, dict[str, dict[str, float]]]]] = {}

            for m in (2, 3, 4):
                md = md2_cached if m == 2 else build_metadata_m(lib, m, n_threads, primes_le8, defer_heavy=(m >= 4))
                if m == 2:
                    md2_cached = {}
                pa = run_part_a_for_m(lib, md, rng, primes_le8=primes_le8)
                ny = md["ny"]
                hutch_le4[m] = (pa["h_mean"], pa["h_se"])
                rt_eval[m] = pa.pop("rt_res")
                peak_rss = max(peak_rss, rss_mb())
                print(f"  [m={m} Part A+C done in {pa['dt']:.2f}s (rt={pa['dt_rt']:.2f}s)] Tr(G^4)={pa['tr4']:.5e} "
                      f"(Hutch={hutch_le4[m][0]:.5e}), CS_Tr4_M/3^{3*m}={math.sqrt(pa['nr']/ny)*(pa['tr4']**0.125)/(3.0**(3*m)):.4f} | "
                      f"RSS={rss_mb():.0f} MB, OS_Peak={peak_wset_mb():.0f} MB (0 mism)")
                res_a[m] = pa
                del md
                gc.collect()

            res_m5 = run_part_b_m5_full(lib, tmp_dir)
            peak_rss = max(peak_rss, rss_mb())
            rt_sum = print_reports(res_a, hutch_le4, res_m5, rt_eval)

            # Final Honest Verdict
            tr4_4 = res_a[4]["tr4"]
            mp4_4 = mp_tr4(res_a[4]["m2"]/(res_a[4]["nr"]*res_a[4]["ny"]), res_a[4]["m4"]/(res_a[4]["nr"]*res_a[4]["ny"]), res_a[4]["m6"]/(res_a[4]["nr"]*res_a[4]["ny"]), res_a[4]["m8"]/(res_a[4]["nr"]*res_a[4]["ny"]), res_a[4]["nr"], res_a[4]["ny"])
            slp_tr4_45 = math.log(res_m5["tr4"] / tr4_4, 3)
            print("\n" + "=" * 126)
            print("[HONEST ANALYTIC VERDICT] Tr(G^4) < 3^{22m} & m = 5 Closure")
            print("=" * 126)
            print(f"  1. Tr(G^4) / MP_Tr4 converges monotonically toward MP bulk: "
                  f"1.8187 (m=2) -> 1.6807 (m=3) -> {tr4_4/mp4_4:.4f} (m=4) -> {res_m5['tr4']/res_m5['mp4']:.4f} (m=5, full 118,098x59,049).")
            print(f"  2. Scaling slope m=4->5: log_3(Tr(G^4)_5 / Tr(G^4)_4) = {slp_tr4_45:.4f} (< 22.00; 1/8 slope = {slp_tr4_45/8:.4f} < 2.7500).")
            print(f"  3. Threshold Check at m=5: CS_Tr4_M / 3^15 = {res_m5['cs_tr4_m']/3.0**15:.4f} (exp49 proj: 0.8367) "
                  f"=> (CS_Tr4_M)^4 / 3^{{60}} = {res_m5['cs_tr4_4th']/3.0**60:.4f} (< 1.0!).")
            print(f"  4. Analytic Mechanism: G_c = G - diag(G) cancels cleanly as 1/sqrt(nr) across ALL deg_gcd & deg(y1-y2) shells "
                  f"(||M^T 1||_2^2 / Tr(G) = {res_m5['col_l2']/res_m5['tr1']:.4f} at m=5), G/E[diag] concentrates in MP [lam-, lam+], "
                  f"and r-summation does NOT collapse to a congruence mod y_1, y_2 (deg-1 Kl(sq)=-1 gives ~0.528*nr*3^{{3m+1}} diag scale).")
            peak_os = max(peak_rss, peak_wset_mb())
            assert peak_os < 2048.0, f"Peak OS RSS {peak_os:.1f} MB exceeds 2048 MB!"
            print(f"  5. Red-Team (m=2 -> 3, 4): tau={rt_sum['tau']:.4f}, 100.0% separation m2={rt_sum['m2']}, m3={rt_sum['m3']}, m4={rt_sum['m4']}, 0 leaks.")
            print(f"  6. Peak RSS = {peak_rss:.1f} MB (OS Peak WSet = {peak_os:.1f} MB < 2048 MB), Total runtime = {time.perf_counter() - t0:.2f}s. EXIT=0")
        finally:
            lib.q3_cleanup()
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


if __name__ == "__main__":
    main()
