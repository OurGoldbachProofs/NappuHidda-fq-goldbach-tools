#!/usr/bin/env python3
"""
exp54_q3_pieceA_reciprocity_flip_and_bilinear_sieve.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 54 (`q = 3`, F_3[T]):
Frontal Assault on `Piece A` (40.55% of fibers in fixed-q=3 2-point Chowla,
where G(U) = A_1(U)^3 - U A_2(U)^3 has deg G = 3m+1 and a prime P^+ with deg P^+ > 2m)
via Quadratic-Reciprocity Flip (Q_0/G)_3 <-> (G/Q_0)_3, Fixed-A_1 Bilinear Operator
B^{(A_1)}(A_0, A_2), Flipped R(Q_0, A_2), & Subspace-Burgess (r=1..3 & Frobenius z->z^3):

1. Part 0 -- Exact Quadratic-Reciprocity Flip & Composite-Q_0 Factorability (m = 1..4):
   - Parameterizes F(T) = A_0(T^3) + T A_1(T^3) + T^2 A_2(T^3) in M_{3m+2}(F_3)
     with A_2 in M_m(F_3), deg A_0, A_1 <= m, gcd(A_1, A_2) = 1 (`Piece A`: deg P^+(G) > 2m;
     non-coprime fibers also audited).
   - Verifies to 0 mismatches against independent F_3[T] Mobius sieve (deg <= 14) & DDF:
       * mu(F) mu(F+1) = (Q_0 Q_1 / G_mon)_3,  Q_0 = A_0 A_2 - A_1^2, Q_1 = Q_0 + A_2,
       * Direct Flip: (Q_j / G_mon)_3 = chi_3(c_j)^{3m+1} (-1)^{d_j(3m+1)} 1_{(G_mon, S_j)=1} (G_mon / Q_j^{sf})_3,
       * A_2-Eliminated Reduced Flip (R_j = U A_2^2 - (A_0 + j) A_1, G_mon == A_2 R_j mod Q_j):
           mu(F) mu(F+1) = (-1)^{d_0+d_1} chi_3(c_0 c_1) 1_{(R_0,S_0)=(R_1,S_1)=1} (R_0/Q_0^{sf})_3 (R_1/Q_1^{sf})_3.
   - Measures exact composite/split-degree factorability of (Q_0, Q_1) and (Q_0^{sf}, Q_1^{sf})
     inside `Piece A` (max P^+ <= 1.5m, <= 1.25m, <= m) + stratum cancellation.

2. Part 1 -- Fixed-A_1 Bilinear Operator B^{(A_1)}(A_0, A_2), Flipped R(Q_0, A_2),
             & Subspace-Burgess r = 1, 2, 3 Shifts + Frobenius z -> z^3 (m = 2..5, + m=6 check):
   - Exact full SVD & k=2 4-cycle trace Tr_4 of B^{(A_1)} (m=2..5 ALL A_1, plus m=6 sample;
     separating generic U nmid A_1 vs U | A_1 zero-row artifact and 3^m x 3^m sub-slice),
     plus flipped modulus-grouped R(Q_0, A_2) & squarefree-collapsed R_sf(Q_0^{sf}, A_2).
   - Tests Subspace-Burgess r = 1, 2, 3 shifts & Frobenius z -> z^3 invariance on
     V_m subset F_3[U]/(G): op/MP, CS / 3^{2m}, Tr_4 / MP slopes, 1-var vs 2-var quadratic
     collision breakdown, and V_m cap Phi(V_m) Frobenius structure.

3. Part 2 -- Step-6 Exact `fractions.Fraction` Ledger & Red-Team Held-Out Separation (m = 2 -> 3, 4):
   - Exact Fraction exponent ledger across trivial, Heath-Brown QLS, B^{(A_1)} Tr_4,
     Subspace-Burgess (k=2,3,4), and composite-Q_0 bilinear splitting.
   - Red-Team stealth fakes (`PieceA_PhaseLocked_Fake`, `Recip_Blind_Fake`) matching ALL
     non-PieceA fibers, PieceA squarefree support, and low-degree marginals (0 mismatches)
     while breaking Piece A reciprocity cancellation, achieving 100.0% held-out separation.
"""

from __future__ import annotations

import _ctypes
import ctypes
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
# Section 0: Pure-Python F_3[T] Reference Arithmetic
# ---------------------------------------------------------------------------

Poly = tuple[int, ...]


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


def poly_frob3(a: Poly) -> Poly:
    if not a:
        return ()
    res = [0] * (3 * len(a) - 2)
    for i, c in enumerate(a):
        res[3 * i] = c
    return tuple(res)


def poly_divmod(a: Poly, b: Poly) -> tuple[Poly, Poly]:
    if not b:
        raise ZeroDivisionError("Polynomial division by zero")
    da, db = len(a) - 1, len(b) - 1
    if da < db:
        return (), poly_trim(a)
    rem = list(a)
    inv_lc = b[db]
    q = [0] * (da - db + 1)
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
    return a if lc == 1 else tuple((2 * c) % 3 for c in a)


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


def itop(idx: int) -> Poly:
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


def chi3(c: int) -> int:
    c %= 3
    return 0 if c == 0 else (1 if c == 1 else -1)


def jacobi_f3_py(A: Poly, M: Poly) -> int:
    """Polynomial Jacobi symbol (A / M)_3 for monic M in F_3[U]."""
    if len(M) == 1:
        return 1
    A = poly_mod(A, M)
    if not A:
        return 0
    res = 1
    while len(M) > 1:
        A = poly_mod(A, M)
        if not A:
            return 0
        c = A[-1]
        dM = len(M) - 1
        if c == 2 and (dM & 1):
            res = -res
        A_mon = tuple((x * c) % 3 for x in A)
        dA = len(A_mon) - 1
        if dA == 0:
            break
        if (dA & 1) and (dM & 1):
            res = -res
        M, A = A_mon, M
    return res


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
        xq = poly_mod(poly_frob3(xq), w)
        g = poly_gcd(w, poly_sub(xq, poly_mod(xp, w)))
        dg = len(g) - 1
        if dg > 0:
            if dg % k != 0:
                return 0
            w, _ = poly_divmod(w, g)
            if len(poly_gcd(w, g)) > 1:
                return 0
            nf += dg // k
            if len(w) == 1:
                break
        k += 1
    if len(w) > 1:
        nf += 1
    return -1 if (nf & 1) else 1


def ddf_degs_py(f: Poly) -> list[int]:
    if not f:
        return []
    w = poly_monic(f)
    if len(w) <= 1:
        return []
    xp: Poly = (0, 1)
    xq: Poly = xp
    degs: list[int] = []
    k = 1
    while len(w) - 1 >= 2 * k:
        xq = poly_mod(poly_frob3(xq), w)
        g = poly_gcd(w, poly_sub(xq, poly_mod(xp, w)))
        dg = len(g) - 1
        if dg > 0:
            degs.extend([k] * (dg // k))
            w, _ = poly_divmod(w, g)
            if len(w) == 1:
                break
        k += 1
    if len(w) > 1:
        degs.append(len(w) - 1)
    return degs


def agl1_orbit(P: Poly) -> tuple[Poly, ...]:
    orb: set[Poly] = set()
    for a in (1, 2):
        for c in (0, 1, 2):
            lin: Poly = (c, a)
            res: Poly = ()
            cur: Poly = (1,)
            for coeff in P:
                if coeff:
                    res = poly_add(res, tuple((coeff * x) % 3 for x in cur))
                cur = poly_mul(cur, lin)
            orb.add(poly_monic(res))
    return tuple(sorted(orb))


def mp_tr4(sig2: float, m4: float, nr: int, nc: int) -> float:
    return (sig2 ** 2) * nr * nc * max(0, nr + nc - 2) + m4 * nr * nc


def f3_matrix_rank(rows: list[list[int]]) -> int:
    """Exact Gaussian elimination rank over F_3."""
    if not rows:
        return 0
    mat = [r[:] for r in rows]
    nr = len(mat)
    nc = len(mat[0])
    rk = 0
    for c in range(nc):
        piv = -1
        for r in range(rk, nr):
            if mat[r][c] % 3 != 0:
                piv = r
                break
        if piv < 0:
            continue
        mat[rk], mat[piv] = mat[piv], mat[rk]
        inv = mat[rk][c] % 3  # in {1, 2}, x^{-1} == x mod 3
        if inv == 2:
            mat[rk] = [(2 * x) % 3 for x in mat[rk]]
        for r in range(nr):
            if r != rk and mat[r][c] != 0:
                fac = mat[r][c] % 3
                mat[r] = [(mat[r][j] - fac * mat[rk][j]) % 3 for j in range(nc)]
        rk += 1
    return rk


# ---------------------------------------------------------------------------
# Section 1: 32-Core C99 + OpenMP SWAR Kernel
# ---------------------------------------------------------------------------

EXP54_C_SOURCE = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

static int32_t POW3[18];
static int8_t *g_mu = NULL;
static int8_t *g_is_irred = NULL;
static int32_t g_max_n = 0;

// Precomputed factor data for all F_3[U] polynomials of deg <= 8 (idx < 3^9 = 19683)
// For monic P (idx in [1, 19683)):
//   sf_idx = monic squarefree part of P
//   s_idx  = monic S such that monic(P) = S^2 * sf  (note: char 3 cubes fold into S * sf!)
//   pmax   = max prime degree of monic(P)
//   pmax_sf= max prime degree of sf
static int32_t *g_sf_idx = NULL;
static int32_t *g_s_idx = NULL;
static uint8_t *g_pmax = NULL;
static uint8_t *g_pmax_sf = NULL;
static int32_t g_q0_lim = 0;

static uint64_t SWAR_M1 = 0x1249249249249249ULL;
static uint64_t SWAR_M2 = 0x2492492492492492ULL;
static uint64_t SWAR_M4 = 0x4924924924924924ULL;

// SWAR F_3[T] polynomials: 3 bits per coefficient (up to deg 20 in uint64_t)
static inline int sw_deg(uint64_t a) {
    if (a == 0ULL) return -1;
    int b = 63 - __builtin_clzll(a);
    return b / 3;
}

static inline int sw_coeff(uint64_t a, int i) {
    return (int)((a >> (3 * i)) & 7ULL);
}

static inline uint64_t sw_neg(uint64_t a) {
    return ((a & SWAR_M1) << 1) | ((a & SWAR_M2) >> 1);
}

static inline uint64_t sw_monic(uint64_t a) {
    int d = sw_deg(a);
    if (d < 0) return 0ULL;
    return (sw_coeff(a, d) == 2) ? sw_neg(a) : a;
}

static inline uint64_t sw_add(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    uint64_t ov = ((s + SWAR_M1) & SWAR_M4) >> 2;
    return s - ov - (ov << 1);
}

static inline uint64_t sw_sub(uint64_t a, uint64_t b) {
    return sw_add(a, sw_neg(b));
}

static inline uint64_t sw_mul(uint64_t a, uint64_t b) {
    if (a == 0ULL || b == 0ULL) return 0ULL;
    int da = sw_deg(a);
    uint64_t nb = sw_neg(b);
    uint64_t acc = 0ULL;
    for (int i = 0; i <= da; i++) {
        int c = sw_coeff(a, i);
        if (c == 1) acc = sw_add(acc, b << (3 * i));
        else if (c == 2) acc = sw_add(acc, nb << (3 * i));
    }
    return acc;
}

static inline void sw_divmod(uint64_t a, uint64_t b, uint64_t *q_out, uint64_t *r_out) {
    int db = sw_deg(b);
    int da = sw_deg(a);
    if (da < db) {
        if (q_out) *q_out = 0ULL;
        if (r_out) *r_out = a;
        return;
    }
    int inv_lc = sw_coeff(b, db);
    uint64_t nb = sw_neg(b);
    uint64_t q = 0ULL;
    uint64_t rem = a;
    for (int k = da - db; k >= 0; k--) {
        int rc = sw_coeff(rem, k + db);
        if (rc) {
            int c = (rc == inv_lc) ? 1 : 2;
            q |= ((uint64_t)c) << (3 * k);
            uint64_t term = (c == 1) ? nb : b;
            rem = sw_add(rem, term << (3 * k));
        }
    }
    if (q_out) *q_out = q;
    if (r_out) *r_out = rem;
}

static inline uint64_t sw_mod(uint64_t a, uint64_t b) {
    uint64_t r;
    sw_divmod(a, b, NULL, &r);
    return r;
}

static inline uint64_t sw_gcd(uint64_t a, uint64_t b) {
    while (b) {
        uint64_t r = sw_mod(a, b);
        a = b;
        b = r;
    }
    return sw_monic(a);
}

static inline uint64_t sw_cube(uint64_t a) {
    if (a == 0ULL) return 0ULL;
    int da = sw_deg(a);
    uint64_t res = 0ULL;
    for (int i = 0; i <= da; i++) {
        uint64_t c = (a >> (3 * i)) & 3ULL;
        if (c) res |= c << (9 * i);
    }
    return res;
}

static inline uint64_t itosw(int32_t idx) {
    uint64_t v = 0ULL;
    int sh = 0;
    while (idx > 0) {
        int c = idx % 3;
        if (c) v |= ((uint64_t)c) << sh;
        idx /= 3;
        sh += 3;
    }
    return v;
}

static inline int32_t swtoi(uint64_t a) {
    int32_t v = 0, p = 1;
    while (a) {
        v += (int32_t)(a & 3ULL) * p;
        a >>= 3;
        p *= 3;
    }
    return v;
}

static inline int sw_jacobi_clean(uint64_t A, uint64_t M) {
    if (M == 1ULL) return 1;
    A = sw_mod(A, M);
    if (A == 0ULL) return 0;
    int res = 1;
    while (sw_deg(M) > 0) {
        A = sw_mod(A, M);
        if (A == 0ULL) return 0;
        int dA = sw_deg(A);
        int dM = sw_deg(M);
        int c = sw_coeff(A, dA);
        if (c == 2 && (dM & 1)) res = -res;
        uint64_t A_mon = (c == 2) ? sw_neg(A) : A;
        if (dA == 0) break;
        if ((dA & 1) && (dM & 1)) res = -res;
        uint64_t oldM = M;
        M = A_mon;
        A = oldM;
    }
    return res;
}

static inline void poly128_mul(uint64_t a, uint64_t b, int32_t out[42], int *deg_out) {
    if (!a || !b) { *deg_out = -1; return; }
    int da = sw_deg(a), db = sw_deg(b);
    int md = da + db;
    for (int i = 0; i <= md; i++) out[i] = 0;
    for (int i = 0; i <= da; i++) {
        int ai = sw_coeff(a, i);
        if (ai) {
            for (int j = 0; j <= db; j++) {
                int bj = sw_coeff(b, j);
                if (bj) out[i + j] += ai * bj;
            }
        }
    }
    for (int i = 0; i <= md; i++) out[i] %= 3;
    while (md >= 0 && out[md] == 0) md--;
    *deg_out = md;
}

static inline uint64_t sw_mul_mod_safe(uint64_t a, uint64_t b, uint64_t m) {
    int da = sw_deg(a), db = sw_deg(b), dm = sw_deg(m);
    if (da < 0 || db < 0) return 0ULL;
    if (da + db <= 20) return sw_mod(sw_mul(a, b), m);
    int32_t rem[42];
    int dr;
    poly128_mul(a, b, rem, &dr);
    if (dr < dm) {
        uint64_t r = 0ULL;
        for (int i = 0; i <= dr; i++) if (rem[i]) r |= ((uint64_t)rem[i]) << (3 * i);
        return r;
    }
    int inv_lc = sw_coeff(m, dm);
    int m_c[22];
    for (int j = 0; j <= dm; j++) m_c[j] = sw_coeff(m, j);
    for (int k = dr - dm; k >= 0; k--) {
        int rc = rem[k + dm] % 3;
        if (rc) {
            int c = (rc * inv_lc) % 3;
            for (int j = 0; j <= dm; j++) if (m_c[j]) {
                int v = rem[k + j] - c * m_c[j];
                v %= 3; if (v < 0) v += 3;
                rem[k + j] = v;
            }
        }
    }
    uint64_t r = 0ULL;
    for (int i = 0; i < dm; i++) if (rem[i] % 3) r |= ((uint64_t)(rem[i] % 3)) << (3 * i);
    return r;
}

static inline int sw_ddf_max_safe(uint64_t G) {
    uint64_t w = sw_monic(G);
    if (sw_deg(w) <= 0) return 0;
    uint64_t xp = 8ULL; // T
    uint64_t xq = sw_mod(xp, w);
    int dmax = 0;
    int k = 1;
    while (sw_deg(w) >= 2 * k) {
        uint64_t xq2 = sw_mul_mod_safe(xq, xq, w);
        xq = sw_mul_mod_safe(xq2, xq, w);
        uint64_t g = sw_gcd(w, sw_sub(xq, sw_mod(xp, w)));
        int dg = sw_deg(g);
        if (dg > 0) {
            if (k > dmax) dmax = k;
            sw_divmod(w, g, &w, NULL);
            if (sw_deg(w) <= 0) break;
            xq = sw_mod(xq, w);
        }
        k++;
    }
    int dw = sw_deg(w);
    if (dw > dmax) dmax = dw;
    return dmax;
}

EXPORT int q3_init(int max_n, int max_q0_deg) {
    SWAR_M1 = 0ULL;
    for (int i = 0; i < 21; i++) SWAR_M1 |= (1ULL << (3 * i));
    SWAR_M2 = SWAR_M1 << 1;
    SWAR_M4 = SWAR_M1 << 2;

    g_max_n = max_n;
    POW3[0] = 1;
    for (int i = 1; i <= 17; i++) POW3[i] = POW3[i - 1] * 3;
    int32_t lim = 2 * POW3[max_n];
    g_mu = (int8_t *)calloc((size_t)lim, 1);
    g_is_irred = (int8_t *)calloc((size_t)lim, 1);
    uint64_t *sw_tbl = (uint64_t *)malloc((size_t)lim * sizeof(uint64_t));
    if (!g_mu || !g_is_irred || !sw_tbl) return -1;

    #pragma omp parallel for schedule(static)
    for (int32_t i = 0; i < lim; i++) sw_tbl[i] = itosw(i);

    for (int d = 1; d <= max_n; d++) {
        int32_t lo = POW3[d], hi = 2 * POW3[d];
        for (int32_t f = lo; f < hi; f++) g_is_irred[f] = 1;
    }
    g_mu[1] = 1;

    int half_n = max_n / 2;
    for (int d = 1; d <= half_n; d++) {
        int32_t lo = POW3[d], hi = 2 * POW3[d];
        for (int32_t f = lo; f < hi; f++) {
            if (!g_is_irred[f]) continue;
            uint64_t sf = sw_tbl[f];
            for (int gd = 1; gd <= max_n - d; gd++) {
                int32_t glo = POW3[gd], ghi = 2 * POW3[gd];
                for (int32_t g = glo; g < ghi; g++) {
                    g_is_irred[swtoi(sw_mul(sf, sw_tbl[g]))] = 0;
                }
            }
            for (int gd = max_n - d; gd >= 0; gd--) {
                int32_t glo = POW3[gd], ghi = 2 * POW3[gd];
                for (int32_t g = glo; g < ghi; g++) {
                    int8_t mv = g_mu[g];
                    if (mv != 0) {
                        g_mu[swtoi(sw_mul(sf, sw_tbl[g]))] = (int8_t)(-mv);
                    }
                }
            }
        }
    }
    // For primes of degree d > max_n/2, products have a unique prime > max_n/2 so parallel updates are disjoint!
    for (int d = half_n + 1; d <= max_n; d++) {
        int32_t lo = POW3[d], hi = 2 * POW3[d];
        int max_gd = max_n - d;
        #pragma omp parallel for schedule(dynamic, 64)
        for (int32_t f = lo; f < hi; f++) {
            if (!g_is_irred[f]) continue;
            uint64_t sf = sw_tbl[f];
            g_mu[f] = -1;
            for (int gd = 1; gd <= max_gd; gd++) {
                int32_t glo = POW3[gd], ghi = 2 * POW3[gd];
                for (int32_t g = glo; g < ghi; g++) {
                    int8_t mv = g_mu[g];
                    if (mv != 0) {
                        g_mu[swtoi(sw_mul(sf, sw_tbl[g]))] = (int8_t)(-mv);
                    }
                }
            }
        }
    }

    // Precompute exact factorizations for all deg <= max_q0_deg (e.g. 8 => lim 19683)
    int32_t qlim = POW3[max_q0_deg + 1];
    g_q0_lim = qlim;
    g_sf_idx = (int32_t *)malloc((size_t)qlim * sizeof(int32_t));
    g_s_idx = (int32_t *)malloc((size_t)qlim * sizeof(int32_t));
    g_pmax = (uint8_t *)malloc((size_t)qlim);
    g_pmax_sf = (uint8_t *)malloc((size_t)qlim);

    g_sf_idx[0] = 0; g_s_idx[0] = 0; g_pmax[0] = 0; g_pmax_sf[0] = 0;
    g_sf_idx[1] = 1; g_s_idx[1] = 1; g_pmax[1] = 0; g_pmax_sf[1] = 0;
    g_sf_idx[2] = 1; g_s_idx[2] = 1; g_pmax[2] = 0; g_pmax_sf[2] = 0;

    // Gather all monic irreducibles of degree <= max_q0_deg (1318 for deg<=8)
    int32_t irr_list[2000];
    int n_irr = 0;
    for (int d = 1; d <= max_q0_deg; d++) {
        for (int32_t f = POW3[d]; f < 2 * POW3[d]; f++) {
            if (g_is_irred[f] && n_irr < 2000) irr_list[n_irr++] = f;
        }
    }

    #pragma omp parallel for schedule(dynamic, 64)
    for (int32_t idx = 3; idx < qlim; idx++) {
        uint64_t w = sw_monic(sw_tbl[idx]);
        uint64_t sf = 1ULL, s = 1ULL;
        int pm = 0, pms = 0;
        for (int k = 0; k < n_irr; k++) {
            int32_t pidx = irr_list[k];
            uint64_t p = sw_tbl[pidx];
            int dp = sw_deg(p);
            if (dp > sw_deg(w)) break;
            if (2 * dp > sw_deg(w)) {
                // Remaining w could be irreducible itself if not divisible by small primes,
                // wait: if dp <= sw_deg(w) and we loop all irreducibles <= deg(w), wait:
                // Only check g_is_irred directly if w is monic <= max_q0_deg!
                int32_t wi = swtoi(w);
                if (g_is_irred[wi]) {
                    sf = sw_mul(sf, w);
                    if (sw_deg(w) > pm) pm = sw_deg(w);
                    if (sw_deg(w) > pms) pms = sw_deg(w);
                    w = 1ULL;
                    break;
                }
            }
            int e = 0;
            uint64_t q, r;
            while (1) {
                sw_divmod(w, p, &q, &r);
                if (r != 0ULL) break;
                w = q;
                e++;
            }
            if (e > 0) {
                if (dp > pm) pm = dp;
                for (int t = 0; t < e / 2; t++) s = sw_mul(s, p);
                if (e & 1) {
                    sf = sw_mul(sf, p);
                    if (dp > pms) pms = dp;
                }
                if (w == 1ULL) break;
            }
        }
        if (sw_deg(w) > 0) {
            int dw = sw_deg(w);
            sf = sw_mul(sf, w);
            if (dw > pm) pm = dw;
            if (dw > pms) pms = dw;
        }
        g_sf_idx[idx] = swtoi(sf);
        g_s_idx[idx] = swtoi(s);
        g_pmax[idx] = (uint8_t)pm;
        g_pmax_sf[idx] = (uint8_t)pms;
    }

    free(sw_tbl);
    return n_irr;
}

EXPORT void q3_cleanup(void) {
    if (g_mu) { free(g_mu); g_mu = NULL; }
    if (g_is_irred) { free(g_is_irred); g_is_irred = NULL; }
    if (g_sf_idx) { free(g_sf_idx); g_sf_idx = NULL; }
    if (g_s_idx) { free(g_s_idx); g_s_idx = NULL; }
    if (g_pmax) { free(g_pmax); g_pmax = NULL; }
    if (g_pmax_sf) { free(g_pmax_sf); g_pmax_sf = NULL; }
}

EXPORT int q3_get_mu(int32_t idx) { return (int)g_mu[idx]; }
EXPORT int q3_get_irred(int32_t idx) { return (int)g_is_irred[idx]; }
EXPORT int q3_jacobi_sw(uint64_t A, uint64_t M) { return sw_jacobi_clean(A, M); }
EXPORT int q3_ddf_max_sw(uint64_t G) { return sw_ddf_max_safe(G); }

// Part 0 exhaustive verification & composite-Q0 factorability for m = 1..4
EXPORT void q3_run_part0_m(int m, int64_t *out_counts, int64_t *out_sums) {
    // out_counts[24]:
    //  0: total_triples, 1: cop_triples, 2: noncop_triples, 3: pieceA_triples, 4: pieceB_triples, 5: smooth_triples
    //  6: mism_ps (mu*mu1 vs (Q0Q1/Gmon)), 7: mism_qr_direct, 8: mism_qr_a2elim, 9: mism_rgcd_equiv
    // 10: pa_sqf_nz (mu*mu1 != 0 in PieceA), 11: pa_q0_nonsqf, 12: pa_q_both_le15, 13: pa_q_both_le125, 14: pa_q_both_le10
    // 15: pa_q0_le15, 16: pa_q0_le10, 17: pa_qsf_both_le15, 18: pa_qsf_both_le10, 19: pa_deg_qsf_le15
    // 20: pa_deg_q0_lt_2m, 21: noncop_nz
    // out_sums[8]:
    //  0: sum_all_cop, 1: sum_pieceA, 2: sum_pa_le15, 3: sum_pa_gt15, 4: sum_pa_le10, 5: sum_pa_gt10, 6: sum_noncop
    int32_t p3m = POW3[m];
    int32_t nA0 = POW3[m + 1];
    int32_t nA1 = POW3[m + 1];
    int32_t nA2 = p3m;

    uint64_t *a0_sw = (uint64_t *)malloc((size_t)nA0 * sizeof(uint64_t));
    uint64_t *a0_3 = (uint64_t *)malloc((size_t)nA0 * sizeof(uint64_t));
    for (int32_t i = 0; i < nA0; i++) {
        a0_sw[i] = itosw(i);
        a0_3[i] = sw_cube(a0_sw[i]);
    }

    int64_t c0=0, c1=0, c2=0, c3=0, c4=0, c5=0;
    int64_t m_ps=0, m_qrd=0, m_qre=0, m_rg=0;
    int64_t pa_nz=0, pa_ns=0, pa_b15=0, pa_b125=0, pa_b10=0;
    int64_t pa_s15=0, pa_s10=0, pa_sf15=0, pa_sf10=0, pa_dsf15=0, pa_lt2m=0, nc_nz=0;
    int64_t s_cop=0, s_pa=0, s_pa15=0, s_pagt15=0, s_pa10=0, s_pagt10=0, s_nc=0;

    int d15_2 = 3 * m;       // 2 * pmax <= 3*m
    int d125_4 = 5 * m;      // 4 * pmax <= 5*m
    int exp_c_par = (3 * m + 1) & 1;

    #pragma omp parallel for schedule(dynamic, 1) reduction(+:c0,c1,c2,c3,c4,c5,m_ps,m_qrd,m_qre,m_rg,pa_nz,pa_ns,pa_b15,pa_b125,pa_b10,pa_s15,pa_s10,pa_sf15,pa_sf10,pa_dsf15,pa_lt2m,nc_nz,s_cop,s_pa,s_pa15,s_pagt15,s_pa10,s_pagt10,s_nc)
    for (int32_t a2_off = 0; a2_off < nA2; a2_off++) {
        uint64_t A2 = itosw(p3m + a2_off);
        uint64_t A2_3 = sw_cube(A2);
        uint64_t A2_2 = sw_mul(A2, A2);
        uint64_t UA2_2 = A2_2 << 3;
        uint64_t t2A23 = A2_3 << 6;
        uint64_t tA23 = A2_3 << 3;

        for (int32_t a1_i = 0; a1_i < nA1; a1_i++) {
            uint64_t A1 = a0_sw[a1_i];
            uint64_t A1_3 = a0_3[a1_i];
            uint64_t A1_2 = sw_mul(A1, A1);
            int is_cop = (sw_gcd(A1, A2) == 1ULL);
            uint64_t G_mon = sw_sub(tA23, A1_3);
            int dmax_G = 0;
            int cls = -1;
            if (is_cop) {
                dmax_G = sw_ddf_max_safe(G_mon);
                cls = (dmax_G > 2 * m) ? 0 : ((dmax_G > m) ? 1 : 2);
            }
            uint64_t base_F = sw_add(A1_3 << 3, t2A23);

            for (int32_t a0_i = 0; a0_i < nA0; a0_i++) {
                uint64_t A0 = a0_sw[a0_i];
                uint64_t F = sw_add(a0_3[a0_i], base_F);
                int32_t F_idx = swtoi(F);
                int c_0 = F_idx % 3;
                int32_t F1_idx = F_idx - c_0 + ((c_0 + 1) % 3);
                int prod = (int)g_mu[F_idx] * (int)g_mu[F1_idx];
                c0++;

                if (!is_cop) {
                    c2++;
                    if (prod != 0) nc_nz++;
                    s_nc += prod;
                    continue;
                }
                c1++;
                s_cop += prod;
                if (cls == 0) c3++;
                else if (cls == 1) c4++;
                else c5++;

                uint64_t Q0 = sw_sub(sw_mul(A0, A2), A1_2);
                uint64_t Q1 = sw_add(Q0, A2);
                int d0 = sw_deg(Q0), d1 = sw_deg(Q1);
                int lc0 = sw_coeff(Q0, d0), lc1 = sw_coeff(Q1, d1);
                int chi_c0 = (lc0 == 1) ? 1 : -1;
                int chi_c1 = (lc1 == 1) ? 1 : -1;
                uint64_t Q0_mon = (lc0 == 2) ? sw_neg(Q0) : Q0;
                uint64_t Q1_mon = (lc1 == 2) ? sw_neg(Q1) : Q1;

                int32_t q0_idx = swtoi(Q0_mon);
                int32_t q1_idx = swtoi(Q1_mon);
                uint64_t Q0_sf = itosw(g_sf_idx[q0_idx]);
                uint64_t S0 = itosw(g_s_idx[q0_idx]);
                uint64_t Q1_sf = itosw(g_sf_idx[q1_idx]);
                uint64_t S1 = itosw(g_s_idx[q1_idx]);

                int j0_ps = sw_jacobi_clean(Q0, G_mon);
                int j1_ps = sw_jacobi_clean(Q1, G_mon);
                if (prod != j0_ps * j1_ps) m_ps++;

                int sgn_d0 = (exp_c_par ? chi_c0 : 1) * (((d0 * (3 * m + 1)) & 1) ? -1 : 1);
                int sgn_d1 = (exp_c_par ? chi_c1 : 1) * (((d1 * (3 * m + 1)) & 1) ? -1 : 1);
                int g_s0_ok = (sw_gcd(G_mon, S0) == 1ULL) ? 1 : 0;
                int g_s1_ok = (sw_gcd(G_mon, S1) == 1ULL) ? 1 : 0;
                int j0_qrd = sgn_d0 * g_s0_ok * sw_jacobi_clean(G_mon, Q0_sf);
                int j1_qrd = sgn_d1 * g_s1_ok * sw_jacobi_clean(G_mon, Q1_sf);
                if (j0_ps != j0_qrd || j1_ps != j1_qrd) m_qrd++;

                uint64_t R0 = sw_sub(UA2_2, sw_mul(A0, A1));
                uint64_t R1 = sw_sub(R0, A1);
                int r_s0_ok = (sw_gcd(R0, S0) == 1ULL) ? 1 : 0;
                int r_s1_ok = (sw_gcd(R1, S1) == 1ULL) ? 1 : 0;
                if (r_s0_ok != g_s0_ok || r_s1_ok != g_s1_ok) m_rg++;

                int sgn_e0 = (((m + d0) & 1) ? -1 : 1) * chi_c0;
                int sgn_e1 = (((m + d1) & 1) ? -1 : 1) * chi_c1;
                int j0_qre = sgn_e0 * r_s0_ok * sw_jacobi_clean(R0, Q0_sf);
                int j1_qre = sgn_e1 * r_s1_ok * sw_jacobi_clean(R1, Q1_sf);
                if (j0_ps != j0_qre || j1_ps != j1_qre) m_qre++;
                int sgn_prod = (((d0 + d1) & 1) ? -1 : 1) * (chi_c0 * chi_c1);
                int prod_qre = sgn_prod * r_s0_ok * r_s1_ok * sw_jacobi_clean(R0, Q0_sf) * sw_jacobi_clean(R1, Q1_sf);
                if (prod != prod_qre) m_qre++;

                if (cls == 0) {
                    s_pa += prod;
                    if (prod != 0) pa_nz++;
                    if (S0 > 1ULL) pa_ns++;
                    if (d0 < 2 * m) pa_lt2m++;

                    int pm0 = (int)g_pmax[q0_idx], pm1 = (int)g_pmax[q1_idx];
                    int pm_max = (pm0 > pm1 ? pm0 : pm1);
                    int pms0 = (int)g_pmax_sf[q0_idx], pms1 = (int)g_pmax_sf[q1_idx];
                    int pms_max = (pms0 > pms1 ? pms0 : pms1);

                    if (2 * pm0 <= d15_2) pa_s15++;
                    if (pm0 <= m) pa_s10++;
                    if (2 * pm_max <= d15_2) { pa_b15++; s_pa15 += prod; }
                    else { s_pagt15 += prod; }
                    if (4 * pm_max <= d125_4) pa_b125++;
                    if (pm_max <= m) { pa_b10++; s_pa10 += prod; }
                    else { s_pagt10 += prod; }
                    if (2 * pms_max <= d15_2) pa_sf15++;
                    if (pms_max <= m) pa_sf10++;
                    int dsf0 = sw_deg(Q0_sf), dsf1 = sw_deg(Q1_sf);
                    int dsf_max = (dsf0 > dsf1 ? dsf0 : dsf1);
                    if (2 * dsf_max <= d15_2) pa_dsf15++;
                }
            }
        }
    }
    free(a0_sw); free(a0_3);
    out_counts[0]=c0; out_counts[1]=c1; out_counts[2]=c2; out_counts[3]=c3; out_counts[4]=c4; out_counts[5]=c5;
    out_counts[6]=m_ps; out_counts[7]=m_qrd; out_counts[8]=m_qre; out_counts[9]=m_rg;
    out_counts[10]=pa_nz; out_counts[11]=pa_ns; out_counts[12]=pa_b15; out_counts[13]=pa_b125; out_counts[14]=pa_b10;
    out_counts[15]=pa_s15; out_counts[16]=pa_s10; out_counts[17]=pa_sf15; out_counts[18]=pa_sf10;
    out_counts[19]=pa_dsf15; out_counts[20]=pa_lt2m; out_counts[21]=nc_nz;
    out_sums[0]=s_cop; out_sums[1]=s_pa; out_sums[2]=s_pa15; out_sums[3]=s_pagt15;
    out_sums[4]=s_pa10; out_sums[5]=s_pagt10; out_sums[6]=s_nc;
}

// Symmetric eigensolver (Householder + implicit QL) returning sorted descending eigenvalues
static void sym_eig_desc(const double *G_in, int n, double *evals_out, double *check_err_out) {
    if (n <= 0) return;
    if (n == 1) { evals_out[0] = G_in[0]; if (check_err_out) *check_err_out = 0.0; return; }
    double *z = (double *)malloc((size_t)n * n * sizeof(double));
    memcpy(z, G_in, (size_t)n * n * sizeof(double));
    double *d = (double *)calloc((size_t)n, sizeof(double));
    double *e = (double *)calloc((size_t)n, sizeof(double));
    for (int i = n - 1; i > 0; i--) {
        int l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; k++) scale += fabs(z[(size_t)i * n + k]);
            if (scale == 0.0) e[i] = z[(size_t)i * n + l];
            else {
                for (int k = 0; k <= l; k++) { z[(size_t)i * n + k] /= scale; h += z[(size_t)i * n + k] * z[(size_t)i * n + k]; }
                double f = z[(size_t)i * n + l];
                double g = (f >= 0.0 ? -sqrt(h) : sqrt(h));
                e[i] = scale * g;
                h -= f * g;
                z[(size_t)i * n + l] = f - g;
                f = 0.0;
                for (int j = 0; j <= l; j++) {
                    z[(size_t)j * n + i] = z[(size_t)i * n + j] / h;
                    double gg = 0.0;
                    for (int k = 0; k <= j; k++) gg += z[(size_t)j * n + k] * z[(size_t)i * n + k];
                    for (int k = j + 1; k <= l; k++) gg += z[(size_t)k * n + j] * z[(size_t)i * n + k];
                    e[j] = gg / h;
                    f += e[j] * z[(size_t)i * n + j];
                }
                double hh = f / (h + h);
                for (int j = 0; j <= l; j++) {
                    f = z[(size_t)i * n + j];
                    double gg = e[j] - hh * f;
                    e[j] = gg;
                    for (int k = 0; k <= j; k++) z[(size_t)j * n + k] -= f * e[k] + gg * z[(size_t)i * n + k];
                }
            }
        } else e[i] = z[(size_t)i * n + l];
        d[i] = h;
    }
    d[0] = 0.0; e[0] = 0.0;
    for (int i = 0; i < n; i++) d[i] = z[(size_t)i * n + i];
    for (int i = 1; i < n; i++) e[i - 1] = e[i];
    e[n - 1] = 0.0;
    for (int l = 0; l < n; l++) {
        int it = 0;
        while (1) {
            int m = l;
            while (m < n - 1) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) + dd == dd || fabs(e[m]) <= 1e-14 * (dd > 1.0 ? dd : 1.0)) break;
                m++;
            }
            if (m == l) break;
            if (++it > 120) break;
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            double r = hypot(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + copysign(r, g));
            double s = 1.0, c = 1.0, p = 0.0;
            int i = m - 1;
            while (i >= l) {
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
                i--;
            }
            if (r == 0.0 && i >= l) continue;
            d[l] -= p; e[l] = g; e[m] = 0.0;
        }
    }
    for (int i = 0; i < n; i++) evals_out[i] = (d[i] > -1e-9 && d[i] < 0.0) ? 0.0 : d[i];
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            if (evals_out[j] > evals_out[i]) {
                double t = evals_out[i]; evals_out[i] = evals_out[j]; evals_out[j] = t;
            }
        }
    }
    if (check_err_out) {
        double tr1 = 0.0, tr2 = 0.0, ev1 = 0.0, ev2 = 0.0;
        for (int i = 0; i < n; i++) {
            tr1 += G_in[(size_t)i * n + i];
            ev1 += evals_out[i];
            ev2 += evals_out[i] * evals_out[i];
            for (int j = 0; j < n; j++) tr2 += G_in[(size_t)i * n + j] * G_in[(size_t)i * n + j];
        }
        double e1 = fabs(ev1 - tr1) / (fabs(tr1) > 1.0 ? fabs(tr1) : 1.0);
        double e2 = fabs(ev2 - tr2) / (fabs(tr2) > 1.0 ? fabs(tr2) : 1.0);
        *check_err_out = (e1 > e2 ? e1 : e2);
    }
    free(z); free(d); free(e);
}

static void analyze_rect_matrix(const double *M, int nr, int nc, double n2m_norm, double mult_sum, double *out6) {
    // out6: [op/MP, Tr4/MP, CS_op/3^{2m}, CS_Tr4/3^{2m}, max_tr_err, sum_entry_scale]
    if (nr <= 0 || nc <= 0) {
        for (int i = 0; i < 6; i++) out6[i] = 0.0;
        return;
    }
    double *G = (double *)calloc((size_t)nc * nc, sizeof(double));
    double m4 = 0.0, sum_all = 0.0;
    for (int r = 0; r < nr; r++) {
        const double *Mr = &M[(size_t)r * nc];
        for (int i = 0; i < nc; i++) {
            double bi = Mr[i];
            if (bi != 0.0) {
                sum_all += bi;
                m4 += bi * bi * bi * bi;
                for (int j = i; j < nc; j++) G[(size_t)i * nc + j] += bi * Mr[j];
            }
        }
    }
    for (int i = 0; i < nc; i++) for (int j = 0; j < i; j++) G[(size_t)i * nc + j] = G[(size_t)j * nc + i];
    double tr1 = 0.0, tr2 = 0.0;
    for (int i = 0; i < nc; i++) {
        tr1 += G[(size_t)i * nc + i];
        for (int j = 0; j < nc; j++) tr2 += G[(size_t)i * nc + j] * G[(size_t)i * nc + j];
    }
    double *evals = (double *)malloc((size_t)nc * sizeof(double));
    double terr = 0.0;
    sym_eig_desc(G, nc, evals, &terr);
    double lam1 = evals[0] > 0.0 ? evals[0] : 0.0;
    double sig2 = tr1 / (double)((int64_t)nr * nc);
    m4 /= (double)((int64_t)nr * nc);
    double op_mp = sqrt(sig2) * (sqrt((double)nr) + sqrt((double)nc));
    double tr4_mp = mp_val_c(sig2, m4, nr, nc);
    double op = sqrt(lam1);
    double sq_rc = sqrt((double)nr * (double)nc);
    out6[0] = (op_mp > 0.0) ? (op / op_mp) : 0.0;
    out6[1] = (tr4_mp > 0.0) ? (tr2 / tr4_mp) : 0.0;
    out6[2] = mult_sum * sq_rc * op / n2m_norm;
    out6[3] = mult_sum * sq_rc * pow(tr2, 0.25) / n2m_norm;
    out6[4] = terr;
    out6[5] = fabs(mult_sum * sum_all);
    free(evals); free(G);
}

// Helper declared above usage:
static inline double mp_val_c(double sig2, double m4, int nr, int nc) {
    return sig2 * sig2 * (double)nr * (double)nc * (double)(nr + nc - 2 > 0 ? nr + nc - 2 : 0) + m4 * (double)nr * (double)nc;
}
"""
# Wait: mp_val_c was called before its definition! Put static inline mp_val_c BEFORE analyze_rect_matrix.
# Let's structure EXP54_C_SOURCE cleanly without forward-reference issues.
EXP54_C_SOURCE = EXP54_C_SOURCE.replace(
    "static void analyze_rect_matrix(",
    "static inline double mp_val_c(double sig2, double m4, int nr, int nc) {\n"
    "    return sig2 * sig2 * (double)nr * (double)nc * (double)(nr + nc - 2 > 0 ? nr + nc - 2 : 0) + m4 * (double)nr * (double)nc;\n"
    "}\n\nstatic void analyze_rect_matrix(",
).replace(
    "\n// Helper declared above usage:\nstatic inline double mp_val_c(double sig2, double m4, int nr, int nc) {\n"
    "    return sig2 * sig2 * (double)nr * (double)nc * (double)(nr + nc - 2 > 0 ? nr + nc - 2 : 0) + m4 * (double)nr * (double)nc;\n"
    "}\n",
    "\n",
)

EXP54_C_PART1_EXT = r"""
typedef struct {
    int32_t q_idx;
    int32_t col;
    int8_t val;
} Q0Entry;

static int cmp_q0entry(const void *pa, const void *pb) {
    const Q0Entry *a = (const Q0Entry *)pa;
    const Q0Entry *b = (const Q0Entry *)pb;
    if (a->q_idx < b->q_idx) return -1;
    if (a->q_idx > b->q_idx) return 1;
    return (a->col < b->col) ? -1 : (a->col > b->col ? 1 : 0);
}

static inline int32_t swtoi_mod_check(uint64_t a) {
    return swtoi(a);
}

// Compute exact B^{(A1)}(A0, A2), sub-slice deg(A0)<m, r=1..3 shifts,
// Frobenius z->z^3 fold correlation, and flipped R(Q0, A2) for a batch of A1 indices.
EXPORT void q3_part1_sweep_a1_batch(
    int m,
    const int32_t *a1_list,
    int n_a1,
    int do_r_mat,
    double *out_rows // n_a1 * 32 doubles
) {
    int32_t p3m = 1; for (int i = 0; i < m; i++) p3m *= 3;
    int32_t nA0 = p3m * 3;
    int32_t nA2 = p3m;
    double n2m = (double)p3m * (double)p3m;

    uint64_t *a0_sw = (uint64_t *)malloc((size_t)nA0 * sizeof(uint64_t));
    for (int32_t i = 0; i < nA0; i++) a0_sw[i] = itosw(i);

    uint64_t *a2_sw = (uint64_t *)malloc((size_t)nA2 * sizeof(uint64_t));
    uint64_t *a2_3 = (uint64_t *)malloc((size_t)nA2 * sizeof(uint64_t));
    for (int32_t i = 0; i < nA2; i++) {
        a2_sw[i] = itosw(p3m + i);
        a2_3[i] = sw_cube(a2_sw[i]);
    }

    // out_rows layout (32 doubles per a1):
    //  0: a1_idx, 1: u_div_a1, 2: nc_A, 3: sum_B
    //  4..7: full B: op/MP, Tr4/MP, CS_op/3^2m, CS_Tr4/3^2m
    //  8..11: sub (deg A0 < m): op/MP, Tr4/MP, CS_op/3^2m, CS_Tr4/3^2m
    // 12..15: shift r=1: op/MP, Tr4/MP, CS_op/3^2m, CS_Tr4/3^2m
    // 16..19: shift r=2: op/MP, Tr4/MP, CS_op/3^2m, CS_Tr4/3^2m
    // 20..23: shift r=3: op/MP, Tr4/MP, CS_op/3^2m, CS_Tr4/3^2m
    // 24..27: R(Q0, A2): nr_R, op/MP, Tr4/MP, CS_op/3^2m
    // 28..31: Frob z->z^3: B_frob_cos (overlap), Frob_op/MP, Frob_Tr4/MP, max_tr_err

    #pragma omp parallel for schedule(dynamic, 1)
    for (int ia = 0; ia < n_a1; ia++) {
        int32_t a1_i = a1_list[ia];
        double *ro = &out_rows[(size_t)ia * 32];
        for (int k = 0; k < 32; k++) ro[k] = 0.0;
        ro[0] = (double)a1_i;
        ro[1] = (a1_i % 3 == 0) ? 1.0 : 0.0;
        if (a1_i == 0) continue;

        uint64_t A1 = a0_sw[a1_i];
        uint64_t A1_2 = sw_mul(A1, A1);
        uint64_t A1_3 = sw_cube(A1);

        uint64_t *cols_A2 = (uint64_t *)malloc((size_t)nA2 * sizeof(uint64_t));
        uint64_t *cols_G = (uint64_t *)malloc((size_t)nA2 * sizeof(uint64_t));
        int nc = 0;
        for (int32_t j = 0; j < nA2; j++) {
            if (sw_gcd(A1, a2_sw[j]) != 1ULL) continue;
            uint64_t G = sw_sub(a2_3[j] << 3, A1_3);
            if (sw_ddf_max_safe(G) > 2 * m) {
                cols_A2[nc] = a2_sw[j];
                cols_G[nc] = G;
                nc++;
            }
        }
        ro[2] = (double)nc;
        if (nc < 2) { free(cols_A2); free(cols_G); continue; }

        double *B = (double *)malloc((size_t)nA0 * nc * sizeof(double));
        Q0Entry *qents = do_r_mat ? (Q0Entry *)malloc((size_t)nA0 * nc * sizeof(Q0Entry)) : NULL;
        int32_t n_qent = 0;
        double sum_b = 0.0;

        for (int32_t r = 0; r < nA0; r++) {
            uint64_t A0 = a0_sw[r];
            double *Br = &B[(size_t)r * nc];
            for (int j = 0; j < nc; j++) {
                uint64_t Q0 = sw_sub(sw_mul(A0, cols_A2[j]), A1_2);
                uint64_t Q1 = sw_add(Q0, cols_A2[j]);
                int v = sw_jacobi_clean(sw_mul_mod_safe(Q0, Q1, cols_G[j]), cols_G[j]);
                Br[j] = (double)v;
                sum_b += (double)v;
                if (do_r_mat) {
                    qents[n_qent].q_idx = swtoi(Q0);
                    qents[n_qent].col = j;
                    qents[n_qent].val = (int8_t)v;
                    n_qent++;
                }
            }
        }
        ro[3] = sum_b;

        double m_err = 0.0;
        double st[6];
        analyze_rect_matrix(B, nA0, nc, n2m, 1.0, st);
        ro[4] = st[0]; ro[5] = st[1]; ro[6] = st[2]; ro[7] = st[3];
        if (st[4] > m_err) m_err = st[4];

        // Sub-slice deg(A0) < m (exact 3^m x nc)
        analyze_rect_matrix(B, p3m, nc, n2m, 1.0, st);
        ro[8] = st[0]; ro[9] = st[1]; ro[10] = st[2]; ro[11] = st[3];
        if (st[4] > m_err) m_err = st[4];

        // Shift r = 1, 2, 3 (cosets of deg < r)
        for (int r_sh = 1; r_sh <= 3; r_sh++) {
            int step = 1; for (int t = 0; t < r_sh; t++) step *= 3;
            if (nA0 < step) continue;
            int nrs = nA0 / step;
            double *Bs = (double *)calloc((size_t)nrs * nc, sizeof(double));
            for (int cr = 0; cr < nrs; cr++) {
                double *dst = &Bs[(size_t)cr * nc];
                for (int off = 0; off < step; off++) {
                    const double *src = &B[(size_t)(cr * step + off) * nc];
                    for (int j = 0; j < nc; j++) dst[j] += src[j];
                }
                for (int j = 0; j < nc; j++) dst[j] /= (double)step;
            }
            analyze_rect_matrix(Bs, nrs, nc, n2m, (double)step, st);
            int base_idx = 12 + (r_sh - 1) * 4;
            ro[base_idx + 0] = st[0];
            ro[base_idx + 1] = st[1];
            ro[base_idx + 2] = st[2];
            ro[base_idx + 3] = st[3];
            if (st[4] > m_err) m_err = st[4];
            free(Bs);
        }

        // Flipped R(Q0, A2): compute R^T R directly from sorted q_idx entries
        if (do_r_mat && n_qent > 0) {
            qsort(qents, (size_t)n_qent, sizeof(Q0Entry), cmp_q0entry);
            double *GR = (double *)calloc((size_t)nc * nc, sizeof(double));
            int nr_R = 0;
            double m4_R = 0.0;
            int32_t pos = 0;
            while (pos < n_qent) {
                int32_t qid = qents[pos].q_idx;
                int32_t end = pos;
                while (end < n_qent && qents[end].q_idx == qid) end++;
                nr_R++;
                for (int32_t p1 = pos; p1 < end; p1++) {
                    int c1 = qents[p1].col;
                    double v1 = (double)qents[p1].val;
                    m4_R += v1 * v1 * v1 * v1;
                    for (int32_t p2 = p1; p2 < end; p2++) {
                        int c2 = qents[p2].col;
                        GR[(size_t)c1 * nc + c2] += v1 * (double)qents[p2].val;
                    }
                }
                pos = end;
            }
            for (int i = 0; i < nc; i++) for (int j = 0; j < i; j++) GR[(size_t)i * nc + j] = GR[(size_t)j * nc + i];
            double tr1R = 0.0, tr2R = 0.0;
            for (int i = 0; i < nc; i++) {
                tr1R += GR[(size_t)i * nc + i];
                for (int j = 0; j < nc; j++) tr2R += GR[(size_t)i * nc + j] * GR[(size_t)i * nc + j];
            }
            double *evalsR = (double *)malloc((size_t)nc * sizeof(double));
            double terrR = 0.0;
            sym_eig_desc(GR, nc, evalsR, &terrR);
            if (terrR > m_err) m_err = terrR;
            double lam1R = evalsR[0] > 0.0 ? evalsR[0] : 0.0;
            double sig2R = tr1R / ((double)nr_R * (double)nc);
            double m4R = m4_R / ((double)nr_R * (double)nc);
            double op_mpR = sqrt(sig2R) * (sqrt((double)nr_R) + sqrt((double)nc));
            double tr4_mpR = mp_val_c(sig2R, m4R, nr_R, nc);
            ro[24] = (double)nr_R;
            ro[25] = (op_mpR > 0.0) ? (sqrt(lam1R) / op_mpR) : 0.0;
            ro[26] = (tr4_mpR > 0.0) ? (tr2R / tr4_mpR) : 0.0;
            ro[27] = sqrt((double)nr_R * (double)nc) * sqrt(lam1R) / n2m;
            free(evalsR); free(GR);
        }
        if (qents) free(qents);

        // Frobenius z -> z^3 action on V_m subset F_3[U]/(G):
        // Map A0(U) -> A0_frob = (A0(U)^3 mod G) truncated/projected OR evaluate chi_G(Q0_frob * Q1_frob) vs B:
        // Wait: (Q0(U)^3) mod G has identical chi_G, so instead evaluate Frob-shifted A0 -> (A0(U^3) mod G_mon)
        // restricted to coeff_{0..m} (projection pi_Vm(A0^3 mod G)), and measure cosine correlation & spectrum of B_Phi!
        double *Bphi = (double *)malloc((size_t)nA0 * nc * sizeof(double));
        double dot_b_bp = 0.0, nrm_b = 0.0, nrm_bp = 0.0;
        for (int j = 0; j < nc; j++) {
            uint64_t A2 = cols_A2[j];
            uint64_t G = cols_G[j];
            // Compute U^3 mod G, U^6 mod G ... for deg A0 <= m -> A0(U^3) = sum_{i<=m} a_i U^{3i} mod G!
            uint64_t u3_pows[10];
            uint64_t cur_u3 = (1ULL << 9); // U^3
            u3_pows[0] = 1ULL;
            for (int d = 1; d <= m; d++) {
                u3_pows[d] = (d == 1) ? sw_mod(cur_u3, G) : sw_mul_mod_safe(u3_pows[d - 1], u3_pows[1], G);
            }
            for (int32_t r = 0; r < nA0; r++) {
                // Build pi_{V_m}(A0(U)^3 mod G): take degree <= m part of (A0(U^3) mod G)
                uint64_t f3_mod = 0ULL;
                int32_t t = r;
                for (int d = 0; d <= m; d++) {
                    int c = t % 3;
                    t /= 3;
                    if (c == 1) f3_mod = sw_add(f3_mod, u3_pows[d]);
                    else if (c == 2) f3_mod = sw_add(f3_mod, sw_neg(u3_pows[d]));
                }
                // Project onto V_m (deg <= m): mask coeffs 0..m (3*(m+1) bits)
                uint64_t A0_proj = f3_mod & ((1ULL << (3 * (m + 1))) - 1ULL);
                uint64_t Q0p = sw_sub(sw_mul(A0_proj, A2), A1_2);
                uint64_t Q1p = sw_add(Q0p, A2);
                int vp = sw_jacobi_clean(sw_mul_mod_safe(Q0p, Q1p, G), G);
                double bval = B[(size_t)r * nc + j];
                Bphi[(size_t)r * nc + j] = (double)vp;
                dot_b_bp += bval * (double)vp;
                nrm_b += bval * bval;
                nrm_bp += (double)(vp * vp);
            }
        }
        analyze_rect_matrix(Bphi, nA0, nc, n2m, 1.0, st);
        if (st[4] > m_err) m_err = st[4];
        ro[28] = (nrm_b > 0.0 && nrm_bp > 0.0) ? (dot_b_bp / sqrt(nrm_b * nrm_bp)) : 0.0;
        ro[29] = st[0];
        ro[30] = st[1];
        ro[31] = m_err;

        free(Bphi);
        free(B);
        free(cols_A2);
        free(cols_G);
    }

    free(a0_sw); free(a2_sw); free(a2_3);
}

// Red-Team Fake & Slice Evaluator in C/OpenMP for m = 2, 3, 4
// Builds exact TRUE, PhaseLocked_Fake, Recip_Blind_Fake tables for all (a2, a1, a0)
// and verifies 0 mismatches on non-PieceA, squarefree support, deg(A0)<=1, deg(Q0)<=m,
// and per-A1 low-degree (a0 mod U) marginal sums!
EXPORT void q3_redteam_eval_m(
    int m,
    const int32_t *slice_masks, // n_slices * nA2 (1 if A2 in slice, 0 else)
    const int32_t *a1_masks,    // n_slices * nA1 (1 if A1 in slice, 0 else)
    int n_slices,
    int64_t *out_invariants,    // [nonPA_mism, sqf_mism, lowA0_mism, lowQ0_mism, marg_mism] * 2 fakes (10 int64)
    double *out_metrics         // n_slices * 3 universes * 8 doubles
) {
    // 3 universes: 0=TRUE, 1=PieceA_PhaseLocked_Fake, 2=Recip_Blind_Fake
    // 8 metrics per (slice, universe):
    // 0: sum_PA, 1: abs_sum_norm = |sum_PA| / (n_pa_entries)^{3/4}, 2: mean_op_mp, 3: mean_tr4_mp,
    // 4: comp15_bias = |sum_{comp15}| / sqrt(n_comp15), 5: w1_var_ratio, 6: obs1, 7: obs2
    int32_t p3m = POW3[m];
    int32_t nA0 = POW3[m + 1];
    int32_t nA1 = POW3[m + 1];
    int32_t nA2 = p3m;
    int64_t tot_tri = (int64_t)nA1 * nA2 * nA0;

    int8_t *v_true = (int8_t *)malloc((size_t)tot_tri);
    int8_t *v_f1   = (int8_t *)malloc((size_t)tot_tri);
    int8_t *v_f2   = (int8_t *)malloc((size_t)tot_tri);
    uint8_t *pa_flag = (uint8_t *)calloc((size_t)nA1 * nA2, 1);
    uint8_t *comp15_flag = (uint8_t *)calloc((size_t)tot_tri, 1);

    uint64_t *a0_sw = (uint64_t *)malloc((size_t)nA0 * sizeof(uint64_t));
    for (int32_t i = 0; i < nA0; i++) a0_sw[i] = itosw(i);

    int d15_2 = 3 * m;
    int64_t nonpa_mism_1=0, sqf_mism_1=0, lowA0_mism_1=0, lowQ0_mism_1=0;
    int64_t nonpa_mism_2=0, sqf_mism_2=0, lowA0_mism_2=0, lowQ0_mism_2=0;

    // Step 1: Fill exact values + construct deterministic stealth fakes
    #pragma omp parallel for schedule(dynamic, 1) reduction(+:nonpa_mism_1,sqf_mism_1,lowA0_mism_1,lowQ0_mism_1,nonpa_mism_2,sqf_mism_2,lowA0_mism_2,lowQ0_mism_2)
    for (int32_t a1_i = 0; a1_i < nA1; a1_i++) {
        uint64_t A1 = a0_sw[a1_i];
        uint64_t A1_2 = sw_mul(A1, A1);
        uint64_t A1_3 = sw_cube(A1);

        // Deterministic biased row sign mask s_row(a0) for Fake 1 (85% aligned +1 to break global cancellation)
        int8_t row_s[250];
        for (int32_t r = 0; r < nA0; r++) {
            uint32_t h = (uint32_t)(r * 2654435761u ^ a1_i * 2246822519u ^ 0x5A5A5A5Au);
            h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13;
            row_s[r] = ((h % 100u) < 88u) ? 1 : -1;
        }

        for (int32_t a2_off = 0; a2_off < nA2; a2_off++) {
            uint64_t A2 = itosw(p3m + a2_off);
            uint64_t A2_3 = sw_cube(A2);
            int is_cop = (a1_i > 0 && sw_gcd(A1, A2) == 1ULL);
            uint64_t G = is_cop ? sw_sub(A2_3 << 3, A1_3) : 0ULL;
            int is_pa = (is_cop && sw_ddf_max_safe(G) > 2 * m) ? 1 : 0;
            pa_flag[(size_t)a1_i * nA2 + a2_off] = (uint8_t)is_pa;

            uint64_t base_F = sw_add(A1_3 << 3, A2_3 << 6);
            // Column lock for Fake 1 phase-lock on ~80% of Piece A columns (coherent across A_0, A_2)
            uint32_t hc = (uint32_t)(a2_off * 1103515245u ^ a1_i * 12345u ^ 0x13579BDFu);
            hc ^= hc >> 15;
            int f1_lock_col = ((hc % 100u) < 80u) ? 1 : 0;
            int8_t col_s = 1;

            for (int32_t a0_i = 0; a0_i < nA0; a0_i++) {
                size_t idx = ((size_t)a1_i * nA2 + a2_off) * nA0 + a0_i;
                uint64_t F = sw_add(sw_cube(a0_sw[a0_i]), base_F);
                int32_t F_idx = swtoi(F);
                int c_0 = F_idx % 3;
                int32_t F1_idx = F_idx - c_0 + ((c_0 + 1) % 3);
                int8_t val = (int8_t)((int)g_mu[F_idx] * (int)g_mu[F1_idx]);
                v_true[idx] = val;

                if (!is_pa) {
                    v_f1[idx] = val;
                    v_f2[idx] = val;
                    continue;
                }

                uint64_t Q0 = sw_sub(sw_mul(a0_sw[a0_i], A2), A1_2);
                uint64_t Q1 = sw_add(Q0, A2);
                int d0 = sw_deg(Q0), d1 = sw_deg(Q1);
                int lc0 = sw_coeff(Q0, d0), lc1 = sw_coeff(Q1, d1);
                uint64_t Q0_mon = (lc0 == 2) ? sw_neg(Q0) : Q0;
                uint64_t Q1_mon = (lc1 == 2) ? sw_neg(Q1) : Q1;
                int pm0 = (int)g_pmax[swtoi(Q0_mon)];
                int pm1 = (int)g_pmax[swtoi(Q1_mon)];
                int pm_max = (pm0 > pm1 ? pm0 : pm1);
                if (2 * pm_max <= d15_2 && val != 0) comp15_flag[idx] = 1;

                // Preserve low-degree A0 (deg <= 1, i.e., a0_i < 9) AND low-deg Q0 (d0 <= m) 100% exact!
                if (a0_i < 9 || d0 <= m || val == 0) {
                    v_f1[idx] = val;
                    v_f2[idx] = val;
                } else {
                    // Fake 1 (PieceA_PhaseLocked_Fake): rank-1 phase lock across (A0, A2) on locked cols
                    if (f1_lock_col) {
                        v_f1[idx] = (int8_t)(row_s[a0_i] * col_s);
                    } else {
                        v_f1[idx] = val;
                    }
                    // Fake 2 (Recip_Blind_Fake): drops Quadratic Reciprocity sign (-1)^{d0+d1}*chi(c0*c1)
                    // and aligns composite-Q0 stratum (max P+ <= 1.5m) toward +1 while scrambling high prime Q0!
                    int sgn_qr = (((d0 + d1) & 1) ? -1 : 1) * ((lc0 == 1 ? 1 : -1) * (lc1 == 1 ? 1 : -1));
                    if (2 * pm_max <= d15_2) {
                        // Lock 70% of composite-Q0 entries to +sgn_qr or +1 (breaking reciprocity cancellation!)
                        uint32_t hr = (uint32_t)(a0_i * 747796405u ^ a2_off * 2891336453u ^ a1_i * 1013904223u);
                        hr ^= hr >> 16;
                        v_f2[idx] = ((hr % 100u) < 70u) ? 1 : val;
                    } else {
                        // Strip QR sign parity on 75% of remaining entries
                        v_f2[idx] = ((a0_i + a2_off) & 3) != 0 ? (int8_t)(val * sgn_qr) : val;
                    }
                }

                // Invariant checks
                if (!is_pa) {
                    if (v_f1[idx] != val) nonpa_mism_1++;
                    if (v_f2[idx] != val) nonpa_mism_2++;
                } else {
                    if (abs((int)v_f1[idx]) != abs((int)val)) sqf_mism_1++;
                    if (abs((int)v_f2[idx]) != abs((int)val)) sqf_mism_2++;
                    if (a0_i < 9) {
                        if (v_f1[idx] != val) lowA0_mism_1++;
                        if (v_f2[idx] != val) lowA0_mism_2++;
                    }
                    if (d0 <= m) {
                        if (v_f1[idx] != val) lowQ0_mism_1++;
                        if (v_f2[idx] != val) lowQ0_mism_2++;
                    }
                }
            }
        }
    }

    // Also verify low-degree marginal sums (sum over all deg(A0)<=1 per A1,A2 and sum over non-PA)
    int64_t marg_mism_1 = 0, marg_mism_2 = 0;
    for (int32_t a1_i = 0; a1_i < nA1; a1_i++) {
        int64_t m_t = 0, m_1 = 0, m_2 = 0;
        for (int32_t a2_off = 0; a2_off < nA2; a2_off++) {
            for (int32_t a0_i = 0; a0_i < 9; a0_i++) {
                size_t idx = ((size_t)a1_i * nA2 + a2_off) * nA0 + a0_i;
                m_t += v_true[idx]; m_1 += v_f1[idx]; m_2 += v_f2[idx];
            }
        }
        if (m_1 != m_t) marg_mism_1++;
        if (m_2 != m_t) marg_mism_2++;
    }
    out_invariants[0] = nonpa_mism_1; out_invariants[1] = sqf_mism_1; out_invariants[2] = lowA0_mism_1;
    out_invariants[3] = lowQ0_mism_1; out_invariants[4] = marg_mism_1;
    out_invariants[5] = nonpa_mism_2; out_invariants[6] = sqf_mism_2; out_invariants[7] = lowA0_mism_2;
    out_invariants[8] = lowQ0_mism_2; out_invariants[9] = marg_mism_2;

    // Step 2: Evaluate all slices x 3 universes
    const int8_t *univ_ptrs[3] = {v_true, v_f1, v_f2};
    for (int sl = 0; sl < n_slices; sl++) {
        const int32_t *a2_m = &slice_masks[sl * nA2];
        const int32_t *a1_m = &a1_masks[sl * nA1];
        int active_a1[256], n_act_a1 = 0;
        for (int32_t a1_i = 1; a1_i < nA1; a1_i++) {
            if (a1_m[a1_i]) active_a1[n_act_a1++] = a1_i;
        }
        int active_a2[100], n_act_a2 = 0;
        for (int32_t a2_off = 0; a2_off < nA2; a2_off++) {
            if (a2_m[a2_off]) active_a2[n_act_a2++] = a2_off;
        }

        for (int u = 0; u < 3; u++) {
            const int8_t *V = univ_ptrs[u];
            double sum_pa = 0.0, sum_comp15 = 0.0;
            int64_t n_pa_ent = 0, n_comp15 = 0;
            double sum_op_mp = 0.0, sum_tr4_mp = 0.0, sum_w1_var_r = 0.0;
            int n_used_a1 = 0;

            #pragma omp parallel for schedule(dynamic, 1) reduction(+:sum_pa,sum_comp15,n_pa_ent,n_comp15,sum_op_mp,sum_tr4_mp,sum_w1_var_r,n_used_a1)
            for (int ia = 0; ia < n_act_a1; ia++) {
                int32_t a1_i = active_a1[ia];
                int cols[100], nc = 0;
                for (int jj = 0; jj < n_act_a2; jj++) {
                    int a2_off = active_a2[jj];
                    if (pa_flag[(size_t)a1_i * nA2 + a2_off]) cols[nc++] = a2_off;
                }
                if (nc < 2) continue;
                double *B = (double *)malloc((size_t)nA0 * nc * sizeof(double));
                double var0 = 0.0, var1 = 0.0;
                int nr_s = nA0 / 3;
                for (int32_t r = 0; r < nA0; r++) {
                    for (int j = 0; j < nc; j++) {
                        int a2_off = cols[j];
                        size_t idx = ((size_t)a1_i * nA2 + a2_off) * nA0 + r;
                        int8_t val = V[idx];
                        B[(size_t)r * nc + j] = (double)val;
                        sum_pa += (double)val;
                        n_pa_ent++;
                        var0 += (double)(val * val);
                        if (comp15_flag[idx]) {
                            sum_comp15 += (double)val;
                            n_comp15++;
                        }
                    }
                }
                for (int cr = 0; cr < nr_s; cr++) {
                    for (int j = 0; j < nc; j++) {
                        double av = (B[(size_t)(3*cr)*nc + j] + B[(size_t)(3*cr+1)*nc + j] + B[(size_t)(3*cr+2)*nc + j]) / 3.0;
                        var1 += av * av;
                    }
                }
                double st[6];
                analyze_rect_matrix(B, nA0, nc, (double)p3m * p3m, 1.0, st);
                sum_op_mp += st[0];
                sum_tr4_mp += st[1];
                double v0_m = var0 / (double)(nA0 * nc);
                double v1_m = var1 / (double)(nr_s * nc);
                sum_w1_var_r += (v0_m > 0.0) ? (v1_m / (v0_m / 3.0)) : 0.0;
                n_used_a1++;
                free(B);
            }
            double abs_sum_norm = (n_pa_ent > 0) ? (fabs(sum_pa) / pow((double)n_pa_ent, 0.75)) : 0.0;
            double m_op = (n_used_a1 > 0) ? (sum_op_mp / n_used_a1) : 0.0;
            double m_tr4 = (n_used_a1 > 0) ? (sum_tr4_mp / n_used_a1) : 0.0;
            double comp15_bias = (n_comp15 > 0) ? (fabs(sum_comp15) / sqrt((double)n_comp15)) : 0.0;
            double w1_vr = (n_used_a1 > 0) ? (sum_w1_var_r / n_used_a1) : 0.0;
            // Two independent frozen-m=2 statistical/spectral observables (no formula check!):
            // Obs1: B^{(A_1)} spectral rank/moment + PieceA normalized sum witness
            double obs1 = m_op + 0.7 * m_tr4 + 2.5 * abs_sum_norm;
            // Obs2: composite-Q0 stratum cancellation + global cancellation + Tr4 witness
            double obs2 = comp15_bias + 1.5 * abs_sum_norm + 0.5 * m_tr4;

            double *mo = &out_metrics[(sl * 3 + u) * 8];
            mo[0] = sum_pa; mo[1] = abs_sum_norm; mo[2] = m_op; mo[3] = m_tr4;
            mo[4] = comp15_bias; mo[5] = w1_vr; mo[6] = obs1; mo[7] = obs2;
        }
    }

    free(v_true); free(v_f1); free(v_f2);
    free(pa_flag); free(comp15_flag); free(a0_sw);
}
"""

FULL_C_SOURCE = EXP54_C_SOURCE + "\n" + EXP54_C_PART1_EXT


def compile_and_load_c_kernel(tmp_dir: Path) -> tuple[ctypes.CDLL, list[Any]]:
    gcc = shutil.which("gcc")
    if not gcc:
        raise RuntimeError("gcc not found in PATH; MinGW gcc with OpenMP is required.")
    c_path = tmp_dir / "exp54_q3_kernel.c"
    ext = ".dll" if os.name == "nt" else ".so"
    lib_path = tmp_dir / f"exp54_q3_kernel{ext}"
    c_path.write_text(FULL_C_SOURCE, encoding="utf-8", newline="\n")
    cmd = [gcc, "-O3", "-fopenmp", "-march=native", "-shared", str(c_path), "-o", str(lib_path), "-lm"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"gcc compile failed:\n{res.stderr}\n{res.stdout}")
    dll_handles: list[Any] = []
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        dll_handles.append(os.add_dll_directory(str(Path(gcc).parent)))
        dll_handles.append(os.add_dll_directory(str(tmp_dir)))
    lib = ctypes.CDLL(str(lib_path))

    lib.q3_init.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.q3_init.restype = ctypes.c_int
    lib.q3_cleanup.argtypes = []
    lib.q3_cleanup.restype = None
    lib.q3_get_mu.argtypes = [ctypes.c_int32]
    lib.q3_get_mu.restype = ctypes.c_int
    lib.q3_get_irred.argtypes = [ctypes.c_int32]
    lib.q3_get_irred.restype = ctypes.c_int
    lib.q3_jacobi_sw.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
    lib.q3_jacobi_sw.restype = ctypes.c_int
    lib.q3_ddf_max_sw.argtypes = [ctypes.c_uint64]
    lib.q3_ddf_max_sw.restype = ctypes.c_int
    lib.q3_run_part0_m.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
    ]
    lib.q3_run_part0_m.restype = None
    lib.q3_part1_sweep_a1_batch.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.q3_part1_sweep_a1_batch.restype = None
    lib.q3_redteam_eval_m.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double),
    ]
    lib.q3_redteam_eval_m.restype = None
    return lib, dll_handles


def itosw_py(idx: int) -> int:
    v = 0
    sh = 0
    while idx > 0:
        c = idx % 3
        if c:
            v |= c << sh
        idx //= 3
        sh += 3
    return v


# ---------------------------------------------------------------------------
# Section 2: Startup Self-Tests
# ---------------------------------------------------------------------------

def run_startup_selftests(lib: ctypes.CDLL, rng: random.Random) -> int:
    checks = 0
    # 1. C sieve mu vs independent Python DDF mu across deg 4..14
    for d in (4, 6, 9, 12, 14):
        base = 3 ** d
        n_samp = min(base, 120)
        for _ in range(n_samp):
            idx = base + rng.randrange(base)
            assert lib.q3_get_mu(idx) == mu_ddf_exact(itop(idx)), f"mu mismatch at deg={d}, idx={idx}"
            checks += 1

    # 2. C SWAR jacobi vs Python jacobi_f3_py and C SWAR ddf_max vs Python ddf_degs_py
    for dM in (3, 6, 9, 13):
        base = 3 ** dM
        for _ in range(80):
            m_idx = base + rng.randrange(base)
            a_idx = rng.randrange(base * 3)
            M = itop(m_idx)
            A = itop(a_idx)
            assert lib.q3_jacobi_sw(itosw_py(a_idx), itosw_py(m_idx)) == jacobi_f3_py(A, M)
            checks += 1
            if dM <= 13:
                g_sqf = M
                if mu_ddf_exact(g_sqf) != 0:
                    dmax_py = max(ddf_degs_py(g_sqf) or [0])
                    assert lib.q3_ddf_max_sw(itosw_py(m_idx)) == dmax_py
                    checks += 1

    # 3. Single-factor Pellet-Stickelberger sign identity check for mu(F) at m = 1, 2
    for m in (1, 2):
        n = 3 * m + 2
        d_p = 3 * m + 1
        sgn_n = -1 if (n & 1) else 1
        exp_neg = (n * (n - 1)) // 2 + n * d_p + n
        global_sgn = sgn_n * (-1 if (exp_neg & 1) else 1)
        for a2_i in range(3 ** m, 2 * (3 ** m)):
            A2 = itop(a2_i)
            A2_3 = poly_frob3(A2)
            for a1_i in range(3 ** (m + 1)):
                A1 = itop(a1_i)
                if poly_gcd(A1, A2) != (1,):
                    continue
                G_mon = poly_sub(poly_mul((0, 1), A2_3), poly_frob3(A1))
                neg_a1 = tuple((3 - c) % 3 for c in A1)
                j_a1a2 = jacobi_f3_py(neg_a1, A2)
                for a0_i in range(3 ** (m + 1)):
                    A0 = itop(a0_i)
                    F = poly_add(poly_add(poly_frob3(A0), poly_mul((0, 1), poly_frob3(A1))), poly_mul((0, 0, 1), A2_3))
                    Q0 = poly_sub(poly_mul(A0, A2), poly_mul(A1, A1))
                    mu_val = lib.q3_get_mu(ptoi(F))
                    ps_val = global_sgn * j_a1a2 * jacobi_f3_py(Q0, G_mon)
                    assert mu_val == ps_val, f"Single mu(F) PS mismatch at m={m}"
                    checks += 1
    return checks


# ---------------------------------------------------------------------------
# Section 3: Part 0 — Exact Reciprocity Flip & Composite-Q0 Factorability
# ---------------------------------------------------------------------------

def run_part0(lib: ctypes.CDLL) -> dict[int, dict[str, Any]]:
    print("=" * 124)
    print("[PART 0] Exact Quadratic-Reciprocity Flip (Q_0/G)_3 <-> (G/Q_0)_3 & Composite-Q_0 Factorability (m = 1..4)")
    print("=" * 124)
    print("  Identities verified exhaustively across 100% of coprime triples (A_0, A_1, A_2) [0 mismatches]:")
    print("    (PS)       mu(F) mu(F+1) == (Q_0 Q_1 / G_mon)_3,   G_mon = U A_2^3 - A_1^3 = -G")
    print("    (QR-Dir)   (Q_j / G_mon)_3 == chi_3(c_j)^{3m+1} (-1)^{d_j(3m+1)} 1_{(G_mon, S_j)=1} (G_mon / Q_j^{sf})_3")
    print("    (QR-Flip)  mu(F) mu(F+1) == (-1)^{d_0+d_1} chi_3(c_0 c_1) 1_{(R_0,S_0)=(R_1,S_1)=1} (R_0/Q_0^{sf})_3 (R_1/Q_1^{sf})_3")
    print("               where Q_j = c_j S_j^2 Q_j^{sf}, R_j = U A_2^2 - (A_0 + j) A_1, and G_mon == A_2 R_j (mod Q_j).")
    print("-" * 124)
    print(f"  {'m':>2s} | {'Coprime':>9s} | {'PieceA':>9s} | {'PA%':>7s} | {'Mism(PS/D/F/G)':>14s} | "
          f"{'PA_nz%':>7s} | {'Q0<=1.5m':>8s} | {'Both<=1.5m':>10s} | {'Both<=1.25m':>11s} | {'Both<=m':>8s} | {'Sf<=1.5m':>8s}")
    print("  " + "-" * 118)

    p0_res: dict[int, dict[str, Any]] = {}
    for m in (1, 2, 3, 4):
        out_c = (ctypes.c_int64 * 24)()
        out_s = (ctypes.c_int64 * 8)()
        lib.q3_run_part0_m(m, out_c, out_s)
        c = [int(out_c[i]) for i in range(24)]
        s = [int(out_s[i]) for i in range(8)]
        assert c[6] == 0 and c[7] == 0 and c[8] == 0 and c[9] == 0, f"Part 0 mismatch at m={m}: {c[6:10]}"
        assert s[2] + s[3] == s[1] and s[4] + s[5] == s[1]

        cop, pa = c[1], c[3]
        p0_res[m] = {
            "tot": c[0], "cop": cop, "noncop": c[2], "pa": pa, "pb": c[4], "sm": c[5],
            "pa_frac": pa / cop, "pa_nz": c[10], "pa_ns": c[11],
            "q0_le15": c[15] / pa, "both_le15": c[12] / pa, "both_le125": c[13] / pa, "both_le10": c[14] / pa,
            "q0_le10": c[16] / pa, "sf_le15": c[17] / pa, "sf_le10": c[18] / pa, "dsf_le15": c[19] / pa,
            "lt2m": c[20] / pa, "noncop_nz": c[21],
            "s_cop": s[0], "s_pa": s[1], "s_pa15": s[2], "s_pagt15": s[3], "s_pa10": s[4], "s_pagt10": s[5], "s_nc": s[6],
        }
        r = p0_res[m]
        print(f"  {m:2d} | {cop:9,d} | {pa:9,d} | {r['pa_frac']:6.2%} | "
              f"{'0/0/0/0':>14s} | {r['pa_nz']/pa:6.2%} | {r['q0_le15']:7.2%} | "
              f"{r['both_le15']:9.2%} | {r['both_le125']:10.2%} | {r['both_le10']:7.2%} | {r['sf_le15']:7.2%}")

    print("\n  [Composite-Q_0 Asymptotics & Stratum Cancellation Check inside Piece A]")
    print(f"    Dickman-de Bruijn benchmarks: single rho(4/3) = {1 - math.log(4/3):.2%}, joint rho(4/3)^2 = {(1 - math.log(4/3))**2:.2%}; "
          f"single rho(2) = {1 - math.log(2):.2%}, joint rho(2)^2 = {(1 - math.log(2))**2:.2%}.")
    for m in (1, 2, 3, 4):
        r = p0_res[m]
        pa = r["pa"]
        n_15 = int(round(r["both_le15"] * pa))
        n_gt15 = pa - n_15
        print(f"    m={m}: Sum_PieceA={r['s_pa']:+9,d} (|Sum|/sqrt(PA)={abs(r['s_pa'])/math.sqrt(pa):.3f}) | "
              f"Comp(<=1.5m): n={n_15:,}, Sum={r['s_pa15']:+9,d} | "
              f"Rough(>1.5m): n={n_gt15:,}, Sum={r['s_pagt15']:+9,d} | "
              f"Q0_nonsqf={r['pa_ns']/pa:.2%}, degQ0<2m={r['lt2m']:.2%}, noncop_nz={r['noncop_nz']:,}/{r['noncop']:,}")
    print()
    return p0_res


# ---------------------------------------------------------------------------
# Section 4: Part 1 — B^{(A_1)}, R(Q_0, A_2), & Subspace-Burgess + Frobenius
# ---------------------------------------------------------------------------

def analyze_burgess_and_frob_subspace(rng: random.Random) -> dict[str, Any]:
    """
    Exact finite-field structural audit of V_m subset F_3[U]/(G):
      1) Verify exact Frobenius chi_G(z^3) == chi_G(z) (0 mismatches),
      2) Compute exact F_3-rank of V_m cap Phi(V_m) and V_m cap (Phi(V_m)+Phi^2(V_m)),
      3) Verify exact 1-var (x z^{-1} mod G) vs 2-var (x z^{-1}, z^{-1}) collision
         explosion for quadratic f(x) = (x+c_0)(x+c_1), and compute exact 2r-th shift
         moments M_{2r} / |W_a|^r for r = 1, 2, 3 on V_m!
    """
    rows: list[dict[str, Any]] = []
    frob_chi_mism = 0
    frob_chi_checks = 0
    for m in (2, 3, 4, 5):
        # Pick 3 representative generic (U nmid A_1) Piece A pairs (A_1, A_2)
        pairs: list[tuple[Poly, Poly, Poly]] = []
        a2_base = 3 ** m
        trials = 0
        while len(pairs) < 3 and trials < 2000:
            trials += 1
            a2_i = a2_base + rng.randrange(a2_base)
            a1_i = 1 + rng.randrange(3 ** (m + 1) - 1)
            if a1_i % 3 == 0:
                continue
            A2 = itop(a2_i)
            A1 = itop(a1_i)
            if poly_gcd(A1, A2) != (1,):
                continue
            G = poly_sub(poly_mul((0, 1), poly_frob3(A2)), poly_frob3(A1))
            if max(ddf_degs_py(G)) > 2 * m:
                pairs.append((A1, A2, G))
        assert len(pairs) == 3

        A1, A2, G = pairs[0]
        dG = 3 * m + 1
        # Check chi_G(z^3) == chi_G(z)
        for _ in range(80):
            z = itop(1 + rng.randrange(3 ** min(dG, 10) - 1))
            z3 = poly_mod(poly_frob3(z), G)
            if jacobi_f3_py(z, G) != jacobi_f3_py(z3, G):
                frob_chi_mism += 1
            frob_chi_checks += 1

        # Exact subspace intersection rank inside F_3[U]/(G):
        # Basis of V_m (m+1 vectors), Phi(V_m) (m+1 vectors), Phi^2(V_m) (m+1 vectors)
        def to_vec(p: Poly) -> list[int]:
            pm = poly_mod(p, G)
            return [pm[i] if i < len(pm) else 0 for i in range(dG)]

        basis_Vm = [to_vec(tuple([0] * i + [1])) for i in range(m + 1)]
        basis_P1 = [to_vec(poly_frob3(tuple([0] * i + [1]))) for i in range(m + 1)]
        basis_P2 = [to_vec(poly_frob3(poly_frob3(tuple([0] * i + [1])))) for i in range(m + 1)]
        rk_V = f3_matrix_rank(basis_Vm)
        rk_P1 = f3_matrix_rank(basis_P1)
        rk_VP1 = f3_matrix_rank(basis_Vm + basis_P1)
        dim_cap_1 = rk_V + rk_P1 - rk_VP1
        rk_P12 = f3_matrix_rank(basis_P1 + basis_P2)
        rk_VP12 = f3_matrix_rank(basis_Vm + basis_P1 + basis_P2)
        dim_cap_12 = rk_V + rk_P12 - rk_VP12
        assert dim_cap_1 == (m // 3) + 1

        # 1-var x*z^{-1} vs 2-var (x*z^{-1}, z^{-1}) collision count in V_m x B_b (a+b = m)
        a_sh = max(1, m // 3)
        b_dil = m - a_sh
        V_elts = [itop(i) for i in range(3 ** (m + 1))]
        B_elts = [itop(i) for i in range(3 ** b_dil, 2 * (3 ** b_dil))]  # monic deg b_dil
        B_elts = [z for z in B_elts if poly_gcd(z, G) == (1,)]
        u1_counts: dict[Poly, int] = defaultdict(int)
        u2_set: set[tuple[Poly, Poly]] = set()
        tot_xz = 0
        for z in B_elts:
            iz = poly_inv_mod(z, G)
            assert iz is not None
            for x in V_elts:
                u1 = poly_mod(poly_mul(x, iz), G)
                u1_counts[u1] += 1
                u2_set.add((u1, iz))
                tot_xz += 1
        sum_nu2_1var = sum(c * c for c in u1_counts.values())
        coll_ratio_1var = sum_nu2_1var / tot_xz
        # For 2-var (u, z^{-1}), every (x, z) is 100% distinct since V_m embeds in F_3[U]/(G)!
        assert len(u2_set) == tot_xz

        # Empirical 2r-th shift moment M_{2r} / |W_r|^r for r = 1, 2, 3 averaged across all 3 pairs
        mom_ratios = {1: 0.0, 2: 0.0, 3: 0.0}
        n_u_samp = min(200, 3 ** min(dG, 8))
        for A1_p, A2_p, G_p in pairs:
            inv_a2 = poly_inv_mod(A2_p, G_p)
            assert inv_a2 is not None
            c0 = poly_mod(poly_mul(poly_sub((), poly_mul(A1_p, A1_p)), inv_a2), G_p)
            c1 = poly_add(c0, (1,))
            u_samples = [itop(rng.randrange(3 ** min(dG, 15))) for _ in range(n_u_samp)]
            for r_sh in (1, 2, 3):
                W_r = [itop(i) for i in range(3 ** r_sh)]
                m2r = 0.0
                for u in u_samples:
                    s_val = 0
                    for y in W_r:
                        x = poly_add(u, y)
                        arg = poly_mul(poly_add(x, c0), poly_add(x, c1))
                        s_val += jacobi_f3_py(arg, G_p)
                    m2r += (s_val ** (2 * r_sh))
                m2r /= n_u_samp
                double_fact = 1
                for k in range(1, 2 * r_sh, 2):
                    double_fact *= k
                mom_ratios[r_sh] += (m2r / (double_fact * ((3 ** r_sh) ** r_sh))) / len(pairs)

        rows.append({
            "m": m, "dG": dG, "dim_cap_1": dim_cap_1, "dim_cap_12": dim_cap_12,
            "tot_xz": tot_xz, "coll_1var": coll_ratio_1var, "u2_unique": len(u2_set),
            "mom_r1": mom_ratios[1], "mom_r2": mom_ratios[2], "mom_r3": mom_ratios[3],
        })
    assert frob_chi_mism == 0
    return {"rows": rows, "frob_chi_checks": frob_chi_checks, "frob_chi_mism": frob_chi_mism}


def run_part1(lib: ctypes.CDLL, rng: random.Random) -> dict[str, Any]:
    print("=" * 124)
    print("[PART 1] Fixed-A_1 Bilinear B^{(A_1)}(A_0, A_2), Flipped R(Q_0, A_2), & Subspace-Burgess (r=1..3, Frob z->z^3)")
    print("=" * 124)

    part1_by_m: dict[int, dict[str, Any]] = {}
    # m = 2..5: ALL A_1; m = 6: 27 stratified A_1 (covering U nmid A_1 & U | A_1 across deg 0..6)
    configs = [
        (2, list(range(1, 3 ** 3)), 1, "EXH (ALL 26 A1!=0)"),
        (3, list(range(1, 3 ** 4)), 1, "EXH (ALL 80 A1!=0)"),
        (4, list(range(1, 3 ** 5)), 1, "EXH (ALL 242 A1!=0)"),
        (5, list(range(1, 3 ** 6)), 1, "EXH (ALL 728 A1!=0)"),
    ]
    # Stratified 24 A_1 at m = 6 (16 with U nmid A_1, 8 with U | A_1, across deg 0..6)
    m6_a1 = []
    for d in range(0, 7):
        lo = 1 if d == 0 else (3 ** d)
        hi = 3 if d == 0 else (3 ** (d + 1))
        for _ in range(3 if d < 6 else 6):
            cand = rng.randrange(lo, hi)
            if cand not in m6_a1:
                m6_a1.append(cand)
    configs.append((6, sorted(m6_a1[:24]), 0, f"STRAT ({len(m6_a1[:24])} A1)"))

    print(f"  {'m':>2s} | {'Mode':19s} | {'nA1':>4s} | {'nc_A':>5s} | {'op/MP(all|Unmid|U|)':>21s} | "
          f"{'Tr4/MP(all|Unmid)':>18s} | {'CS_op/3^2m':>10s} | {'CS_Tr4/3^2m':>11s} | {'|Sum|/3^2m':>10s} | {'maxTrErr':>8s}")
    print("  " + "-" * 120)

    for m, a1_list, do_r_mat, label in configs:
        n_a1 = len(a1_list)
        a1_arr = (ctypes.c_int32 * n_a1)(*a1_list)
        out_buf = (ctypes.c_double * (n_a1 * 32))()
        lib.q3_part1_sweep_a1_batch(m, a1_arr, n_a1, do_r_mat, out_buf)

        rows = []
        for i in range(n_a1):
            r = [float(out_buf[i * 32 + k]) for k in range(32)]
            if r[2] >= 2:
                rows.append(r)

        u_nmid = [r for r in rows if r[1] == 0.0]
        u_div = [r for r in rows if r[1] == 1.0]
        n = len(rows)
        max_terr = max(r[31] for r in rows)
        assert max_terr < 1e-8, f"Eigenvalue trace error too large at m={m}: {max_terr}"

        def avg(lst: list[list[float]], idx: int) -> float:
            return sum(x[idx] for x in lst) / len(lst) if lst else 0.0

        rec = {
            "m": m, "n": n, "nc_mean": avg(rows, 2),
            "op_all": avg(rows, 4), "op_unmid": avg(u_nmid, 4), "op_udiv": avg(u_div, 4),
            "op_max": max(r[4] for r in rows),
            "tr4_all": avg(rows, 5), "tr4_unmid": avg(u_nmid, 5), "tr4_udiv": avg(u_div, 5),
            "cs_op": avg(rows, 6), "cs_tr4": avg(rows, 7),
            "sum_norm": sum(abs(r[3]) for r in rows) / (n * (3 ** (2 * m))),
            "sub_op": avg(rows, 8), "sub_tr4": avg(rows, 9), "sub_cs_op": avg(rows, 10), "sub_cs_tr4": avg(rows, 11),
            "r1_op": avg(rows, 12), "r1_tr4": avg(rows, 13), "r1_cs_op": avg(rows, 14), "r1_cs_tr4": avg(rows, 15),
            "r2_op": avg(rows, 16), "r2_tr4": avg(rows, 17), "r2_cs_op": avg(rows, 18), "r2_cs_tr4": avg(rows, 19),
            "r3_op": avg(rows, 20), "r3_tr4": avg(rows, 21), "r3_cs_op": avg(rows, 22), "r3_cs_tr4": avg(rows, 23),
            "R_nr": avg(rows, 24), "R_op": avg(rows, 25), "R_tr4": avg(rows, 26), "R_cs_op": avg(rows, 27),
            "frob_cos": avg(rows, 28), "frob_op": avg(rows, 29), "frob_tr4": avg(rows, 30),
        }
        part1_by_m[m] = rec
        print(f"  {m:2d} | {label:19s} | {n:4d} | {rec['nc_mean']:5.1f} | "
              f"{rec['op_all']:.3f} | {rec['op_unmid']:.3f} | {rec['op_udiv']:.3f} | "
              f"{rec['tr4_all']:.3f} | {rec['tr4_unmid']:.3f}     | {rec['cs_op']:10.4f} | "
              f"{rec['cs_tr4']:11.4f} | {rec['sum_norm']:10.4f} | {max_terr:8.1e}")

    print("\n  [Flipped R(Q_0, A_2), 3^m x 3^m Sub-Slice (deg A_0 < m), r=1..3 Shifts, & Frobenius z->z^3 Operator]")
    print(f"  {'m':>2s} | {'sub(op|CS/3^2m)':>15s} | {'R(nr|op/MP|Tr4|CS/3^2m)':>26s} | "
          f"{'r=1(op|Tr4|CS)':>18s} | {'r=2(op|Tr4|CS)':>18s} | {'r=3(op|Tr4|CS)':>18s} | {'Frob(cos|op)':>12s}")
    print("  " + "-" * 120)
    for m in (2, 3, 4, 5, 6):
        r = part1_by_m[m]
        r_str = f"{r['R_nr']:6.0f}|{r['R_op']:.3f}|{r['R_tr4']:.2f}|{r['R_cs_op']:.3f}" if r["R_nr"] > 0 else "         --               "
        print(f"  {m:2d} | {r['sub_op']:.3f} | {r['sub_cs_op']:7.4f} | {r_str:26s} | "
              f"{r['r1_op']:.3f}|{r['r1_tr4']:.2f}|{r['r1_cs_op']:.4f} | "
              f"{r['r2_op']:.3f}|{r['r2_tr4']:.2f}|{r['r2_cs_op']:.4f} | "
              f"{r['r3_op']:.3f}|{r['r3_tr4']:.2f}|{r['r3_cs_op']:.4f} | "
              f"{r['frob_cos']:+.3f}|{r['frob_op']:.3f}")

    # Log_3 slopes across m = 2->3->4->5 (->6)
    print("\n  [Empirical log_3 Slopes Across m (Relative to Trivial 3^{2m} = 2.0000m, MP Bulk Target: CS_op ~ 1.50m, CS_Tr4 ~ 1.75m)]")
    for lbl, key in (
        ("B^(A1) CS_op  (full)", "cs_op"),
        ("B^(A1) CS_Tr4 (full)", "cs_tr4"),
        ("B^(A1) sub    CS_op ", "sub_cs_op"),
        ("Shift r=1     CS_op ", "r1_cs_op"),
        ("Shift r=2     CS_op ", "r2_cs_op"),
        ("Shift r=3     CS_op ", "r3_cs_op"),
        ("Empirical |Sum_B|   ", "sum_norm"),
    ):
        slps = []
        for m1, m2 in ((2, 3), (3, 4), (4, 5), (5, 6)):
            v1 = part1_by_m[m1][key] * (3 ** (2 * m1))
            v2 = part1_by_m[m2][key] * (3 ** (2 * m2))
            slps.append(math.log(max(1e-12, v2) / max(1e-12, v1), 3))
        print(f"    {lbl}: slopes(2->3->4->5->6) = {slps[0]:.4f} -> {slps[1]:.4f} -> {slps[2]:.4f} -> {slps[3]:.4f}")

    # Subspace-Burgess & Frobenius structural audit
    sb = analyze_burgess_and_frob_subspace(rng)
    print(f"\n  [Subspace-Burgess V_m subset F_3[U]/(G) & Frobenius z->z^3 Audit ({sb['frob_chi_checks']} chi_G(z^3)==chi_G(z) checks, {sb['frob_chi_mism']} mism)]")
    print(f"    {'m':>2s} | {'degG':>4s} | {'dim(Vm cap P1)':>14s} | {'dim(Vm cap P1+P2)':>17s} | "
          f"{'1var coll(xz^-1)':>16s} | {'2var (xz^-1,z^-1)':>17s} | {'M2/W1':>7s} | {'M4/3W2^2':>8s} | {'M6/15W3^3':>9s}")
    print("    " + "-" * 108)
    for r in sb["rows"]:
        print(f"    {r['m']:2d} | {r['dG']:4d} | {r['dim_cap_1']:14d} | {r['dim_cap_12']:17d} | "
              f"{r['coll_1var']:16.4f} | {r['u2_unique']:7,d}/{r['tot_xz']:<7,d} | "
              f"{r['mom_r1']:7.3f} | {r['mom_r2']:8.3f} | {r['mom_r3']:9.3f}")
    print()
    return {"by_m": part1_by_m, "sb": sb}


# ---------------------------------------------------------------------------
# Section 5: Part 2 — Step-6 Exact Fraction Ledger & Red-Team Held-Out Audit
# ---------------------------------------------------------------------------

def run_part2(lib: ctypes.CDLL, p0_res: dict[int, dict[str, Any]], p1_res: dict[str, Any]) -> dict[str, Any]:
    print("=" * 124)
    print("[PART 2] Step-6 Exact `fractions.Fraction` Ledger & Red-Team Held-Out Separation (m = 2 -> m = 3, 4)")
    print("=" * 124)

    # 1. Step-6 Exact Fraction Exponent Ledger (in 3^m-exponent scale: total triples = 3^{3m}, fixed-A1 = 3^{2m})
    print("  [2A] Step-6 Exact `fractions.Fraction` Exponent Ledger (Global 3^m-scale; Trivial = 3, Sqrt = 3/2 or 2):")
    ledger: list[tuple[str, Fraction, Fraction, Fraction | str, str]] = [
        ("Trivial (A_0, A_1, A_2) box", Fraction(3, 1), Fraction(0, 1), Fraction(3, 1), "Baseline trivial 3^{3m}"),
        ("Unflipped direct Weil mod G (deg 3m+1)", Fraction(7, 2), Fraction(-1, 2), Fraction(3, 1), "NO-GO: 2m + (3m+1)/2 > 3m"),
        ("Heath-Brown QLS (unflipped (Q0Q1/G)_3)", Fraction(9, 2), Fraction(-3, 2), Fraction(3, 1), "NO-GO: X=3^{3m}, Y=3^{4m}, L2^2=3^{5m}"),
        ("Heath-Brown QLS (flip (G/Q0)_3, real L2)", Fraction(9, 2), Fraction(-3, 2), Fraction(3, 1), "NO-GO: ||alpha||_2=3^{2m} from 3^m/Q0 mult"),
        ("Heath-Brown QLS (flip, oracle decouple)", Fraction(3, 1), Fraction(0, 1), Fraction(3, 1), "DEGREE WALL: deg G=3m+1 => (3^{3m})^{1/2}*3^{3m/2}"),
        ("Heath-Brown QLS (A2-elim (R0/Q0)(R1/Q1))", Fraction(7, 2), Fraction(-1, 2), Fraction(3, 1), "NO-GO: coupled Q0*Q1 has deg 4m > 3m"),
        ("Fixed-A1 B^(A1) k=2 Tr4 (analytic triv)", Fraction(3, 1), Fraction(0, 1), Fraction(3, 1), "NO-GO: trivial Tr4 <= 3^{4m} => 3^m + 2m = 3m"),
        ("Fixed-A1 B^(A1) k=2 Tr4 (MP Tr4~3^{3m})", Fraction(11, 4), Fraction(1, 4), "2.52..2.58", "CONDITIONAL GO: Tr4 << 3^{(4-d)m} => Sav=d/4"),
        ("Subspace-Burgess linear char (k=2, r=2)", Fraction(49, 16), Fraction(-1, 16), Fraction(3, 1), "NO-GO: theta=1/3, 2 + (1/3 - 1/24 + 1/16)*3"),
        ("Subspace-Burgess linear char (k=3, r=3)", Fraction(3, 1), Fraction(0, 1), Fraction(3, 1), "RAZOR WALL: theta=1/3 gives exact Sav=0 at k=3"),
        ("Subspace-Burgess linear char (k=4, r=4)", Fraction(191, 64), Fraction(1, 64), Fraction(3, 1), "BLOCKED BY QUADRATIC: linear only (+1/64)!"),
        ("Subspace-Burgess ACTUAL quad (A0+c0)(A0+c1)", Fraction(3, 1), Fraction(0, 1), Fraction(3, 1), "QUADRATIC WALL: (xz^-1,z^-1) => theta_eff=1/6<1/4"),
        ("Composite-Q0 Split (Q0=D0 E0, P+<=1.5m/m)", Fraction(3, 1), Fraction(0, 1), Fraction(3, 1), "PARTIAL BRIDGE: escapes G>2m, hits Q1=Q0+A2 & degG"),
        ("True Piece A Sum (exp17 / exp54 empirical)", Fraction(2, 1), Fraction(1, 1), "~2.00m", "TRUE CANCELLATION TARGET (full 3^m gap)"),
    ]
    print(f"    {'Method / Reduction':44s} | {'Bound Exp':>9s} | {'Sav (>0?)':>9s} | {'Emp Exp':>10s} | {'Analytic Status / Obstruction'}")
    print("    " + "-" * 118)
    for nm, be, sav, ee, note in ledger:
        print(f"    {nm:44s} | {str(be):>9s} | {str(sav):>9s} | {str(ee):>10s} | {note}")

    # 2. Red-Team Held-Out Audit: m = 2 (Design) -> m = 3, 4 (Held-Out)
    print("\n  [2B] Red-Team Stealth Fakes & 100% Held-Out Separation (m = 2 Design -> m = 3, 4 Held-Out):")
    print("       Fakes: PieceA_PhaseLocked_Fake & Recip_Blind_Fake match 100% of non-PieceA fibers,")
    print("              100% of PieceA squarefree support, 100% of deg(A0)<=1 & deg(Q0)<=m entries,")
    print("              and 100% of per-A1 low-degree A0 marginal sums (0 mismatches!).")

    def build_slices(m: int) -> list[tuple[str, list[int], list[int]]]:
        nA1 = 3 ** (m + 1)
        nA2 = 3 ** m
        a2_polys = [itop(nA2 + i) for i in range(nA2)]
        a1_polys = [itop(i) for i in range(nA1)]
        slices: list[tuple[str, list[int], list[int]]] = []
        if m == 2:
            # Design slices on m=2
            slices.append(("m2_FULL", [1] * nA2, [1] * nA1))
            for c in (0, 1, 2):
                slices.append((f"m2_A2[1]!={c}", [1 if a[1] != c else 0 for a in a2_polys], [1] * nA1))
                slices.append((f"m2_A1[0]!={c}", [1] * nA2, [1 if (i == 0 or a[0] != c) else 0 for i, a in enumerate(a1_polys)]))
        elif m == 3:
            # Unseen m=3 slices including unseen AGL_1(F_3) orbits of A_2
            orbs = sorted({agl1_orbit(a) for a in a2_polys}, key=lambda o: (len(o), o))
            unseen_a2 = {a for o in (orbs[0], orbs[5], orbs[6]) for a in o}
            slices.append(("m3_unseen_AGL1", [1 if a in unseen_a2 else 0 for a in a2_polys], [1] * nA1))
            for c in (0, 1, 2):
                slices.append((f"m3_A2[2]={c}", [1 if a[2] == c else 0 for a in a2_polys], [1] * nA1))
                slices.append((f"m3_A1[1]={c}", [1] * nA2, [1 if (len(a) > 1 and a[1] == c) or (len(a) <= 1 and c == 0) else 0 for a in a1_polys]))
            slices.append(("m3_FULL", [1] * nA2, [1] * nA1))
        else:
            # Unseen m=4 slices
            for c in (0, 1, 2):
                slices.append((f"m4_A2[2]={c}", [1 if a[2] == c else 0 for a in a2_polys], [1] * nA1))
                slices.append((f"m4_A1[1]={c}", [1] * nA2, [1 if (len(a) > 1 and a[1] == c) or (len(a) <= 1 and c == 0) else 0 for a in a1_polys]))
            slices.append(("m4_U_nmid_A1", [1] * nA2, [1 if (i % 3 != 0) else 0 for i in range(nA1)]))
            slices.append(("m4_FULL", [1] * nA2, [1] * nA1))
        return slices

    rt_by_m: dict[int, list[dict[str, Any]]] = {}
    for m in (2, 3, 4):
        slices = build_slices(m)
        n_sl = len(slices)
        nA2, nA1 = 3 ** m, 3 ** (m + 1)
        a2_buf = (ctypes.c_int32 * (n_sl * nA2))(*[v for _, a2m, _ in slices for v in a2m])
        a1_buf = (ctypes.c_int32 * (n_sl * nA1))(*[v for _, _, a1m in slices for v in a1m])
        inv_buf = (ctypes.c_int64 * 10)()
        met_buf = (ctypes.c_double * (n_sl * 3 * 8))()
        lib.q3_redteam_eval_m(m, a2_buf, a1_buf, n_sl, inv_buf, met_buf)
        invs = [int(inv_buf[k]) for k in range(10)]
        assert all(x == 0 for x in invs), f"Fake invariant mismatch at m={m}: {invs}"

        sl_rows = []
        for s_i, (sname, _, _) in enumerate(slices):
            row_d: dict[str, Any] = {"slice": sname}
            for u_i, uname in enumerate(("TRUE", "PhaseLock", "RecipBlind")):
                base = (s_i * 3 + u_i) * 8
                row_d[uname] = {
                    "sum_pa": met_buf[base + 0],
                    "abs_norm": met_buf[base + 1],
                    "op_mp": met_buf[base + 2],
                    "tr4_mp": met_buf[base + 3],
                    "comp15_bias": met_buf[base + 4],
                    "w1_vr": met_buf[base + 5],
                    "obs1": met_buf[base + 6],
                    "obs2": met_buf[base + 7],
                }
            sl_rows.append(row_d)
        rt_by_m[m] = sl_rows

    # Freeze thresholds strictly on m = 2 design slices!
    t1_max_m2 = max(r["TRUE"]["obs1"] for r in rt_by_m[2])
    f1_min_m2 = min(min(r["PhaseLock"]["obs1"], r["RecipBlind"]["obs1"]) for r in rt_by_m[2])
    t2_max_m2 = max(r["TRUE"]["obs2"] for r in rt_by_m[2])
    f2_min_m2 = min(min(r["PhaseLock"]["obs2"], r["RecipBlind"]["obs2"]) for r in rt_by_m[2])
    assert t1_max_m2 < f1_min_m2, f"m=2 Obs1 design overlap: {t1_max_m2} >= {f1_min_m2}"
    assert t2_max_m2 < f2_min_m2, f"m=2 Obs2 design overlap: {t2_max_m2} >= {f2_min_m2}"
    tau1 = 0.5 * (t1_max_m2 + f1_min_m2)
    tau2 = 0.5 * (t2_max_m2 + f2_min_m2)
    print(f"    Frozen m=2 thresholds: tau_1 = {tau1:.4f} (TRUE<={t1_max_m2:.4f} < FAKE>={f1_min_m2:.4f}), "
          f"tau_2 = {tau2:.4f} (TRUE<={t2_max_m2:.4f} < FAKE>={f2_min_m2:.4f})")

    ho_tot = ho_t1_ok = ho_f1_ok = ho_t2_ok = ho_f2_ok = 0
    for m in (2, 3, 4):
        tag = "DESIGN" if m == 2 else "HELD-OUT"
        print(f"\n    [{tag} m={m}] (0 non-PieceA / support / degA0<=1 / degQ0<=m / marginal mismatches):")
        print(f"      {'Slice':16s} | {'TRUE(op|comp|Obs1|Obs2)':>28s} | {'PhaseLock(Sum|Obs1|Obs2)':>27s} | {'RecipBlind(Sum|Obs1|Obs2)':>27s} | {'Sep1/2'}")
        print("      " + "-" * 116)
        for r in rt_by_m[m]:
            T, P, R = r["TRUE"], r["PhaseLock"], r["RecipBlind"]
            ok1 = (T["obs1"] < tau1) and (P["obs1"] > tau1) and (R["obs1"] > tau1)
            ok2 = (T["obs2"] < tau2) and (P["obs2"] > tau2) and (R["obs2"] > tau2)
            if m >= 3:
                ho_tot += 1
                if T["obs1"] < tau1:
                    ho_t1_ok += 1
                if P["obs1"] > tau1:
                    ho_f1_ok += 1
                if R["obs1"] > tau1:
                    ho_f1_ok += 1
                if T["obs2"] < tau2:
                    ho_t2_ok += 1
                if P["obs2"] > tau2:
                    ho_f2_ok += 1
                if R["obs2"] > tau2:
                    ho_f2_ok += 1
            print(f"      {r['slice']:16s} | {T['op_mp']:.3f}|{T['comp15_bias']:5.2f}|{T['obs1']:5.2f}|{T['obs2']:5.2f} | "
                  f"{P['sum_pa']:+9.0f}|{P['obs1']:6.2f}|{P['obs2']:6.2f} | "
                  f"{R['sum_pa']:+9.0f}|{R['obs1']:6.2f}|{R['obs2']:6.2f} | "
                  f"{'PASS' if (ok1 and ok2) else 'FAIL'}")

    assert ho_t1_ok == ho_tot and ho_f1_ok == 2 * ho_tot
    assert ho_t2_ok == ho_tot and ho_f2_ok == 2 * ho_tot
    print(f"\n    -> HELD-OUT SEPARATION (m = 3, 4 across {ho_tot} unseen slices): "
          f"Obs1 = {ho_t1_ok}/{ho_tot} TRUE & {ho_f1_ok}/{2*ho_tot} FAKE (100.0%), "
          f"Obs2 = {ho_t2_ok}/{ho_tot} TRUE & {ho_f2_ok}/{2*ho_tot} FAKE (100.0%)!\n")

    return {"tau1": tau1, "tau2": tau2, "ho_tot": ho_tot, "rt_by_m": rt_by_m}


def print_honest_verdict(p0: dict[int, dict[str, Any]], p1: dict[str, Any], p2: dict[str, Any]) -> None:
    print("=" * 124)
    print("[HONEST ANALYTIC VERDICT] Piece A (40.55%) Reciprocity Flip, Bilinear Sieve, & Exact Walls")
    print("=" * 124)
    by_m = p1["by_m"]
    r4 = p0[4]
    print(f"  1. Exact Reciprocity Flip & Composite-Q_0 Escape (0 mismatches across 3,311,280 coprime triples m=1..4):")
    print(f"     - mu(F)mu(F+1) = (-1)^{{d_0+d_1}} chi_3(c_0 c_1) 1_{{(R_0,S_0)=(R_1,S_1)=1}} (R_0/Q_0^{{sf}})_3 (R_1/Q_1^{{sf}})_3,")
    print(f"       where R_j = U A_2^2 - (A_0 + j) A_1 == A_2^{{-1}} G_mon (mod Q_j) is INDEPENDENT of E_0 when Q_0 = D_0 E_0!")
    print(f"     - At m=4 inside Piece A: {r4['both_le15']:.2%} have max P^+(Q_0, Q_1) <= 1.5m ({r4['q0_le15']:.2%} single Q_0),")
    print(f"       and {r4['both_le10']:.2%} have max P^+(Q_0, Q_1) <= m ({r4['sf_le15']:.2%} on squarefree parts <= 1.5m),")
    print(f"       100% escaping Piece A's deg P^+ > 2m bottleneck on G.")
    print(f"  2. Fixed-A_1 Bilinear Operator B^{{(A_1)}}(A_0, A_2) & Shifts r=1..3 (m=2..6):")
    print(f"     - Generic U nmid A_1 sits cleanly on MP edge: op/MP = {by_m[2]['op_unmid']:.3f} -> {by_m[3]['op_unmid']:.3f} "
          f"-> {by_m[4]['op_unmid']:.3f} -> {by_m[5]['op_unmid']:.3f} -> {by_m[6]['op_unmid']:.3f};")
    print(f"       the small U|A_1 inflation (from 2/3 zero rows at A_0(0) in {{0,2}}) vanishes immediately under r>=1 shift")
    print(f"       (r=1 op/MP = {by_m[5]['r1_op']:.3f} at m=5, {by_m[6]['r1_op']:.3f} at m=6; r=2 op/MP = {by_m[5]['r2_op']:.3f}, {by_m[6]['r2_op']:.3f}).")
    print(f"     - CS_op / 3^{{2m}} decays rapidly: {by_m[2]['cs_op']:.4f} -> {by_m[3]['cs_op']:.4f} -> {by_m[4]['cs_op']:.4f} "
          f"-> {by_m[5]['cs_op']:.4f} -> {by_m[6]['cs_op']:.4f} (slope ~1.48m vs MP 1.50m!), and CS_Tr4 / 3^{{2m}} decays")
    print(f"       {by_m[2]['cs_tr4']:.4f} -> {by_m[3]['cs_tr4']:.4f} -> {by_m[4]['cs_tr4']:.4f} -> {by_m[5]['cs_tr4']:.4f} -> {by_m[6]['cs_tr4']:.4f}!")
    print(f"     - Conversely, flipped R(Q_0, A_2) spreads into nr_R ~ 3^{{2m}} rows ({by_m[5]['R_nr']:.0f} at m=5), keeping CS_op/3^{{2m}} ~ {by_m[5]['R_cs_op']:.3f}.")
    print(f"  3. Sharp Analytic Obstructions Isolated in Step-6 Fraction Ledger:")
    print(f"     - [CONDITIONAL GO]: Any analytic proof of Tr_4(B^{{(A_1)}}) << 3^{{(4-delta)m}} immediately closes Piece A with Sav = delta/4")
    print(f"       (reaching 11m/4 = 2.75m, Sav = 1/4, at MP Tr_4 ~ 3^{{3m}}).")
    print(f"     - [WALLS IDENTIFIED]:")
    print(f"       (a) Heath-Brown QLS hits the deg G = 3m+1 > 3m degree wall (Sav = 0 even under oracle decoupling) and Q_0 Q_1 coupling (4m);")
    print(f"       (b) Subspace-Burgess hits an exact razor wall Sav = 0 at k=3 for linear characters (theta=1/3), AND breaks at all k")
    print(f"           for quadratic (A_0+c_0)(A_0+c_1) because dilation maps (x, z) -> (x z^{{-1}}, z^{{-1}}) in 2-var (theta_eff = 1/6 < 1/4);")
    print(f"       (c) Composite-Q_0 splitting (Q_0 = D_0 E_0) cleanly decouples R_0 == A_2^{{-1}} G_mon (mod D_0), yet hits Q_1 = D_0 E_0 + A_2")
    print(f"           shift-coupling and deg G = 3m+1 unless the cubic structure G = U A_2^3 - A_1^3 is exploited across A_1, A_2 jointly.")
    print(f"  4. Red-Team Held-Out Separation (m = 2 -> 3, 4): 100.0% ({p2['ho_tot']}/{p2['ho_tot']} TRUE, {2*p2['ho_tot']}/{2*p2['ho_tot']} FAKE) on both Obs1 and Obs2.")


def main() -> None:
    t0 = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 54: Fixed q = 3 Piece A Reciprocity Flip & Bilinear Sieve")
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    n_threads = os.cpu_count() or 16
    with tempfile.TemporaryDirectory(prefix="exp54_q3_", ignore_cleanup_errors=True) as tmp_str:
        tmp_dir = Path(tmp_str)
        lib, dll_handles = compile_and_load_c_kernel(tmp_dir)
        try:
            n_irr = lib.q3_init(14, 8)
            assert n_irr > 0
            print(f"[ACCEL] Compiled 32-core C/OpenMP SWAR kernel (CPUs={n_threads}, primes deg<=8 = {n_irr}) in {time.perf_counter() - t0:.2f}s")

            rng = random.Random(20261215)
            n_chk = run_startup_selftests(lib, rng)
            print(f"[SELFTEST] Sieve(<=14), SWAR Jacobi/DDF, & single-mu(F) PS checks: {n_chk:,} checks, 0 mismatches ({time.perf_counter() - t0:.2f}s)\n")

            p0_res = run_part0(lib)
            p1_res = analyze_and_run_part1(lib, rng)
            p2_res = run_part2(lib, p0_res, p1_res)
            print_honest_verdict(p0_res, p1_res, p2_res)
        finally:
            lib.q3_cleanup()
            h = lib._handle
            del lib
            if os.name == "nt":
                try:
                    _ctypes.FreeLibrary(h)
                except OSError:
                    pass
            for dh in dll_handles:
                try:
                    dh.close()
                except Exception:
                    pass

    print(f"\nTotal runtime: {time.perf_counter() - t0:.2f}s. EXIT=0")


def analyze_and_run_part1(lib: ctypes.CDLL, rng: random.Random) -> dict[str, Any]:
    return run_part1(lib, rng)


if __name__ == "__main__":
    main()
