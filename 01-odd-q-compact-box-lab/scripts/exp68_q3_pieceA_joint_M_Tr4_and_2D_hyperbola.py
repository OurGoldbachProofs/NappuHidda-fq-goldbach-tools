#!/usr/bin/env python3
"""
exp68_q3_pieceA_joint_M_Tr4_and_2D_hyperbola.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 68 (`q = 3`, F_3[T]):
Direct Analytic Follow-Up to exp66 on 2-Point Chowla `Piece A` (40.55%):
Attacking `Tr_4(M) < 3^{6m}` on the Joint `(A_0, A_1)` Matrix `M[(A_0, A_1), A_2]` (`3^{2m} x 3^m`)
via Higher Gram Moments `Tr(J^k)`, Sub-Diagonal & Inner-Sum Anatomy, Joint `A_1`-Poisson,
and 2-Variable `(A_1, B_0)` `D_0`-Hyperbola Factorization (`m = 2..5`).

Structure:
  Part 0 -- Exact Ground-Truth Reproduction (`m = 2..5`, `0` mismatches vs exp66):
    - Verifies `0` mismatches vs F_3[T] Mobius sieve (`m = 2..4`) & flipped reciprocity (`m = 2..5`).
    - Builds `M[(A_0, A_1), A_2]` and Gram matrix `J = M^T M` (`nA2 x nA2`), verifying exact
      equality with `sum_{A_1} S(A_1; A_2, A_2')` and reproducing exp66's `Tr_4(M)/3^{5m}`
      (`4.9115, 4.5705, 3.3697, 3.0968`), `|sum S|/sum|S|`, and `(A_0, A_1)`-outside `k=1` CS.

  Part A -- Four Analytic Attacks on `J = M^T M` & Joint `(A_1, B_0)` Hyperbola (`m = 2..5`):
    [A1] Higher Gram Moments `Tr(J^k)` (`k = 2..5`, exact `__int128` + full spectrum `m = 2..5`):
         Measures `lambda_max(J)/3^{2m}`, `(lambda_max - 3^{2m})/3^{1.5m}`, MP edge ratio,
         `||J_off||_op`, and `Tr(J^k)/3^{(2k+1)m}` (`k = 2..5`) & `Sav_k` slopes.
    [A2] Anatomy of `J(A_2, A_2')` (`m = 2..5` stratification, `m = 2..4` inner sums & duals):
         Stratifies `J` by `deg(A_2 - A_2')`, `U | (A_2 - A_2')`, `gcd(A_2, A_2')`, sign-twist
         `(-1)^m A_2(-U)`, and `AGL_1`; compares inner `A_1`-sum `S_1(A_0)` vs `A_0`-sum `S_0(A_1)`;
         audits 2D `(A_0, A_1)` box FFT and `A_1`-averaged `A_0`-Poisson mod `lcm(G_1, G_2)`.
    [A3] Joint `(A_1, B_0)` 2-Var `D_0`-Hyperbola (`3^{2m+1-d}`, `m = 2..4`, `0` mismatches):
         Verifies exact `Phi_{D_0}(A_1, A_2) * Psi_{D_0}(A_1, B_0, A_2)` factorization, tests
         inner `B_0`-sum, inner `A_1`-sum, and 2D `(A_1, B_0)` sum across `deg D_0 = 0..1.5m`
         (raw `D_0 | Q_0`, `c_0`-split, coprime vs Piece A, canonical non-overlapping `Canon_m`
         and `Canon_Pmin`, plus `J_joint_D0(A_2, A_2', D_0)` `L^1`/`L^2` against `Tr_4(M) < 3^{6m}`).
    [A4] Step-6 Exact `fractions.Fraction` Margin Ledger & Unambiguous `[GO]` vs `[EXACT WALL]`.

  Part B -- Red-Team Counter-Universe Held-Out Audit (`m = 2 -> m = 3, 4`, `0` leaks):
    - Marginal-matched stealth fakes (`max IPF/marginal/Tr_2 err < 1e-12`):
      `JointM_Rank1A2Spike_Fake` and `JointM_2DHyperbolaLock_Fake`, preserving zero support,
      `D_0` counts, 1-pt `(A_1, A_2)` & `A_0` marginals, `deg D_0 = 1` slices, `F mod (T^3-T)`,
      and `Tr_2(M)`. Thresholds frozen strictly on `m = 2`; `100.0%` held-out separation (`m = 3, 4`).
"""

from __future__ import annotations

import _ctypes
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
from fractions import Fraction
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


# ---------------------------------------------------------------------------
# Section 0: Pure-Python F_3[U] Reference Arithmetic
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


def chi3(c: int) -> int:
    c %= 3
    return 0 if c == 0 else (1 if c == 1 else -1)


def jacobi_f3_py(A: Poly, M: Poly) -> int:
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
        while len(w) - 1 >= 2 * k:
            g = poly_gcd(w, poly_sub(xq, poly_mod(xp, w)))
            dg = len(g) - 1
            if dg <= 0:
                break
            degs.extend([k] * (dg // k))
            w, _ = poly_divmod(w, g)
            if len(w) <= 1:
                break
            xq = poly_mod(xq, w)
        k += 1
    if len(w) > 1:
        degs.append(len(w) - 1)
    return degs


def factor_monic_prime_powers_py(f: Poly) -> list[tuple[Poly, int]]:
    """Exact prime-power factorization sorted by (deg P, ptoi(P))."""
    w = poly_monic(f)
    if len(w) <= 1:
        return []
    out: list[tuple[Poly, int]] = []
    # Trial divide by monic irreducibles of deg <= deg(w)//2
    max_d = (len(w) - 1) // 2
    for d in range(1, max_d + 1):
        if len(w) - 1 < 2 * d:
            break
        for idx in range(3 ** d, 2 * (3 ** d)):
            P = itop(idx)
            if mu_ddf_exact(P) != -1 and len(ddf_degs_py(P)) != 1:
                continue
            if len(ddf_degs_py(P)) != 1:
                continue
            e = 0
            while len(w) >= len(P):
                q, r = poly_divmod(w, P)
                if r:
                    break
                w = q
                e += 1
            if e > 0:
                out.append((P, e))
                if len(w) <= 1:
                    return out
    if len(w) > 1:
        out.append((w, 1))
    out.sort(key=lambda pe: (len(pe[0]) - 1, ptoi(pe[0])))
    return out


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


def log3_slope(v2: float, v1: float) -> float:
    return math.log(max(1e-18, v2) / max(1e-18, v1), 3.0)


# ---------------------------------------------------------------------------
# Section 1: 32-Core C99 + OpenMP SWAR Kernel
# ---------------------------------------------------------------------------

EXP68_C_SOURCE = r"""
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

__extension__ typedef __int128 i128;

static int32_t POW3[18];
static int8_t *g_mu = NULL;
static int8_t *g_is_irred = NULL;
static int32_t g_max_n = 0;

static int32_t *g_sf_idx = NULL;
static int32_t *g_s_idx = NULL;
static uint8_t *g_pmax = NULL;
static uint8_t *g_pmax_sf = NULL;
static uint8_t *g_pmin = NULL;
static int32_t *g_pmin_idx = NULL;
static int32_t *g_pmin_pp_idx = NULL; // smallest prime-power factor P_1^{e_1}
static int32_t g_q0_lim = 0;
static int32_t g_max_q0_deg = 0;

static int32_t g_sw5_lut[32768];
static uint64_t SWAR_M1 = 0ULL;
static uint64_t SWAR_M2 = 0ULL;
static uint64_t SWAR_M4 = 0ULL;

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

static inline uint64_t sw_inv_mod(uint64_t a, uint64_t m) {
    uint64_t or_ = sw_mod(a, m), r = m;
    uint64_t os_ = 1ULL, s = 0ULL;
    while (r) {
        uint64_t q, rem;
        sw_divmod(or_, r, &q, &rem);
        or_ = r; r = rem;
        uint64_t ns = sw_sub(os_, sw_mul(q, s));
        os_ = s; s = ns;
    }
    if (sw_deg(or_) != 0) return 0ULL;
    int inv_c = sw_coeff(or_, 0);
    uint64_t scaled = (inv_c == 2) ? sw_neg(os_) : os_;
    return sw_mod(scaled, m);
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

static inline int32_t swtoi_fast15(uint64_t a) {
    return g_sw5_lut[a & 0x7FFFULL]
         + 243 * g_sw5_lut[(a >> 15) & 0x7FFFULL]
         + 59049 * g_sw5_lut[(a >> 30) & 0x7FFFULL];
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
    uint64_t xp = 8ULL;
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
            if (++it > 140) break;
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

EXPORT int q3_init(int max_n, int max_q0_deg) {
    SWAR_M1 = 0ULL;
    for (int i = 0; i < 21; i++) SWAR_M1 |= (1ULL << (3 * i));
    SWAR_M2 = SWAR_M1 << 1;
    SWAR_M4 = SWAR_M1 << 2;

    for (int m5 = 0; m5 < 32768; m5++) {
        int32_t v = 0, p = 1, tmp = m5;
        for (int k = 0; k < 5; k++) {
            int c = tmp & 7;
            if (c < 3) v += c * p;
            tmp >>= 3;
            p *= 3;
        }
        g_sw5_lut[m5] = v;
    }

    g_max_n = max_n;
    g_max_q0_deg = max_q0_deg;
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
        for (int32_t f = POW3[d]; f < 2 * POW3[d]; f++) g_is_irred[f] = 1;
    }
    g_mu[1] = 1;

    int half_n = max_n / 2;
    for (int d = 1; d <= half_n; d++) {
        for (int32_t f = POW3[d]; f < 2 * POW3[d]; f++) {
            if (!g_is_irred[f]) continue;
            uint64_t sf = sw_tbl[f];
            for (int gd = 1; gd <= max_n - d; gd++) {
                for (int32_t g = POW3[gd]; g < 2 * POW3[gd]; g++) {
                    g_is_irred[swtoi(sw_mul(sf, sw_tbl[g]))] = 0;
                }
            }
            for (int gd = max_n - d; gd >= 0; gd--) {
                for (int32_t g = POW3[gd]; g < 2 * POW3[gd]; g++) {
                    int8_t mv = g_mu[g];
                    if (mv != 0) g_mu[swtoi(sw_mul(sf, sw_tbl[g]))] = (int8_t)(-mv);
                }
            }
        }
    }
    for (int d = half_n + 1; d <= max_n; d++) {
        int max_gd = max_n - d;
        #pragma omp parallel for schedule(dynamic, 64)
        for (int32_t f = POW3[d]; f < 2 * POW3[d]; f++) {
            if (!g_is_irred[f]) continue;
            uint64_t sf = sw_tbl[f];
            g_mu[f] = -1;
            for (int gd = 1; gd <= max_gd; gd++) {
                for (int32_t g = POW3[gd]; g < 2 * POW3[gd]; g++) {
                    int8_t mv = g_mu[g];
                    if (mv != 0) g_mu[swtoi(sw_mul(sf, sw_tbl[g]))] = (int8_t)(-mv);
                }
            }
        }
    }

    int32_t qlim = POW3[max_q0_deg + 1];
    g_q0_lim = qlim;
    g_sf_idx = (int32_t *)malloc((size_t)qlim * sizeof(int32_t));
    g_s_idx = (int32_t *)malloc((size_t)qlim * sizeof(int32_t));
    g_pmax = (uint8_t *)malloc((size_t)qlim);
    g_pmax_sf = (uint8_t *)malloc((size_t)qlim);
    g_pmin = (uint8_t *)malloc((size_t)qlim);
    g_pmin_idx = (int32_t *)malloc((size_t)qlim * sizeof(int32_t));
    g_pmin_pp_idx = (int32_t *)malloc((size_t)qlim * sizeof(int32_t));

    for (int i = 0; i < 3; i++) {
        g_sf_idx[i] = (i > 0) ? 1 : 0;
        g_s_idx[i]  = (i > 0) ? 1 : 0;
        g_pmax[i] = 0; g_pmax_sf[i] = 0; g_pmin[i] = 0;
        g_pmin_idx[i] = (i > 0) ? 1 : 0;
        g_pmin_pp_idx[i] = (i > 0) ? 1 : 0;
    }

    int half_q = max_q0_deg / 2;
    int32_t *irr_list = (int32_t *)malloc((size_t)POW3[half_q + 1] * sizeof(int32_t));
    uint8_t *irr_deg = (uint8_t *)malloc((size_t)POW3[half_q + 1]);
    int n_irr_half = 0;
    for (int d = 1; d <= half_q; d++) {
        for (int32_t f = POW3[d]; f < 2 * POW3[d]; f++) {
            if (g_is_irred[f]) {
                irr_list[n_irr_half] = f;
                irr_deg[n_irr_half] = (uint8_t)d;
                n_irr_half++;
            }
        }
    }
    int n_irr_all = n_irr_half;
    for (int d = half_q + 1; d <= max_q0_deg; d++) {
        for (int32_t f = POW3[d]; f < 2 * POW3[d]; f++) {
            if (g_is_irred[f]) n_irr_all++;
        }
    }

    #pragma omp parallel for schedule(dynamic, 128)
    for (int32_t idx = 3; idx < qlim; idx++) {
        uint64_t w = sw_monic(sw_tbl[idx]);
        if (sw_deg(w) == 0) {
            g_sf_idx[idx]=1; g_s_idx[idx]=1; g_pmax[idx]=0; g_pmax_sf[idx]=0;
            g_pmin[idx]=0; g_pmin_idx[idx]=1; g_pmin_pp_idx[idx]=1;
            continue;
        }
        uint64_t sf = 1ULL, s = 1ULL;
        int pm = 0, pms = 0, pmin = 99;
        int32_t pmin_i = 0;
        uint64_t pmin_pp = 1ULL;
        for (int k = 0; k < n_irr_half; k++) {
            int dp = (int)irr_deg[k];
            if (2 * dp > sw_deg(w)) break;
            uint64_t p = sw_tbl[irr_list[k]];
            int e = 0;
            uint64_t q, r;
            uint64_t pe = 1ULL;
            while (1) {
                sw_divmod(w, p, &q, &r);
                if (r != 0ULL) break;
                w = q;
                pe = sw_mul(pe, p);
                e++;
            }
            if (e > 0) {
                if (dp < pmin || (dp == pmin && irr_list[k] < pmin_i)) {
                    pmin = dp; pmin_i = irr_list[k]; pmin_pp = pe;
                }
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
            int32_t wi = swtoi_fast15(w);
            if (dw < pmin || (dw == pmin && wi < pmin_i)) {
                pmin = dw; pmin_i = wi; pmin_pp = w;
            }
            sf = sw_mul(sf, w);
            if (dw > pm) pm = dw;
            if (dw > pms) pms = dw;
        }
        g_sf_idx[idx] = swtoi_fast15(sf);
        g_s_idx[idx] = swtoi_fast15(s);
        g_pmax[idx] = (uint8_t)pm;
        g_pmax_sf[idx] = (uint8_t)pms;
        g_pmin[idx] = (uint8_t)(pmin == 99 ? 0 : pmin);
        g_pmin_idx[idx] = pmin_i;
        g_pmin_pp_idx[idx] = swtoi_fast15(pmin_pp);
    }

    free(irr_list); free(irr_deg); free(sw_tbl);
    return n_irr_all;
}

EXPORT void q3_cleanup(void) {
    if (g_mu) { free(g_mu); g_mu = NULL; }
    if (g_is_irred) { free(g_is_irred); g_is_irred = NULL; }
    if (g_sf_idx) { free(g_sf_idx); g_sf_idx = NULL; }
    if (g_s_idx) { free(g_s_idx); g_s_idx = NULL; }
    if (g_pmax) { free(g_pmax); g_pmax = NULL; }
    if (g_pmax_sf) { free(g_pmax_sf); g_pmax_sf = NULL; }
    if (g_pmin) { free(g_pmin); g_pmin = NULL; }
    if (g_pmin_idx) { free(g_pmin_idx); g_pmin_idx = NULL; }
    if (g_pmin_pp_idx) { free(g_pmin_pp_idx); g_pmin_pp_idx = NULL; }
}

EXPORT int q3_get_mu(int32_t idx) { return (int)g_mu[idx]; }
EXPORT int q3_get_irred(int32_t idx) { return (int)g_is_irred[idx]; }
EXPORT int q3_jacobi_sw(uint64_t A, uint64_t M) { return sw_jacobi_clean(A, M); }
EXPORT int q3_ddf_max_sw(uint64_t G) { return sw_ddf_max_safe(G); }
EXPORT uint64_t q3_inv_mod_sw(uint64_t a, uint64_t m) { return sw_inv_mod(a, m); }
EXPORT void q3_get_q0_info(int32_t idx, int32_t *out6) {
    out6[0] = g_sf_idx[idx]; out6[1] = g_s_idx[idx];
    out6[2] = g_pmax[idx]; out6[3] = g_pmax_sf[idx];
    out6[4] = g_pmin[idx]; out6[5] = g_pmin_pp_idx[idx];
}

// ---------------------------------------------------------------------------
// Part 0: Build Piece A Tensor T_pa, verify PS/Flip (0 mism), & compute J = M^T M
// ---------------------------------------------------------------------------
EXPORT void q3_part0_build_and_J(
    int m,
    int verify_mu,
    int8_t *out_T,        // nA1 * nA2 * nA0
    uint8_t *out_pa_mask, // nA1 * nA2
    int64_t *out_J,       // nA2 * nA2
    int64_t *out_col_sum, // nA2 (sum_{a0, a1} M[(a0, a1), a2])
    int64_t *out_counts,  // 16 int64s
    double *out_metrics   // 16 doubles
) {
    int32_t p3m = POW3[m];
    int32_t nA0 = p3m * 3;
    int32_t nA1 = p3m * 3;
    int32_t nA2 = p3m;

    uint64_t *a0_sw = (uint64_t *)malloc((size_t)nA0 * sizeof(uint64_t));
    uint64_t *a0_3  = (uint64_t *)malloc((size_t)nA0 * sizeof(uint64_t));
    for (int32_t i = 0; i < nA0; i++) { a0_sw[i] = itosw(i); a0_3[i] = sw_cube(a0_sw[i]); }
    uint64_t *a2_sw = (uint64_t *)malloc((size_t)nA2 * sizeof(uint64_t));
    uint64_t *a2_3  = (uint64_t *)malloc((size_t)nA2 * sizeof(uint64_t));
    for (int32_t j = 0; j < nA2; j++) { a2_sw[j] = itosw(p3m + j); a2_3[j] = sw_cube(a2_sw[j]); }

    int64_t cop = 0, pa = 0, pa_nz = 0, mism_ps = 0, mism_flip = 0, mism_q0z = 0, sum_pa = 0;

    #pragma omp parallel for schedule(dynamic, 1) reduction(+:cop,pa,pa_nz,mism_ps,mism_flip,mism_q0z,sum_pa)
    for (int32_t a1_i = 0; a1_i < nA1; a1_i++) {
        uint64_t A1 = a0_sw[a1_i];
        uint64_t A1_2 = sw_mul(A1, A1);
        uint64_t A1_3 = a0_3[a1_i];
        uint64_t A1_3_sh = A1_3 << 3;

        for (int32_t a2_off = 0; a2_off < nA2; a2_off++) {
            size_t m_idx = (size_t)a1_i * nA2 + a2_off;
            size_t base_t = m_idx * nA0;
            uint64_t A2 = a2_sw[a2_off];

            if (a1_i == 0 || sw_gcd(A1, A2) != 1ULL) {
                out_pa_mask[m_idx] = 0;
                memset(&out_T[base_t], 0, (size_t)nA0);
                continue;
            }
            cop += nA0;
            uint64_t G_mon = sw_sub(a2_3[a2_off] << 3, A1_3);
            if (sw_ddf_max_safe(G_mon) <= 2 * m) {
                out_pa_mask[m_idx] = 0;
                memset(&out_T[base_t], 0, (size_t)nA0);
                continue;
            }
            out_pa_mask[m_idx] = 1;
            pa += nA0;

            uint64_t A2_2 = sw_mul(A2, A2);
            uint64_t UA2_2 = A2_2 << 3;
            uint64_t base_F = sw_add(A1_3_sh, a2_3[a2_off] << 6);

            for (int32_t a0_i = 0; a0_i < nA0; a0_i++) {
                uint64_t A0 = a0_sw[a0_i];
                uint64_t Q0 = sw_sub(sw_mul(A0, A2), A1_2);
                uint64_t Q1 = sw_add(Q0, A2);
                if (Q0 == 0ULL || Q1 == 0ULL) mism_q0z++;
                int j_ps = sw_jacobi_clean(sw_mul_mod_safe(Q0, Q1, G_mon), G_mon);
                out_T[base_t + a0_i] = (int8_t)j_ps;
                sum_pa += j_ps;
                if (j_ps != 0) pa_nz++;

                if (verify_mu) {
                    uint64_t F = sw_add(a0_3[a0_i], base_F);
                    int32_t F_idx = swtoi(F);
                    int c_0 = F_idx % 3;
                    int32_t F1_idx = F_idx - c_0 + ((c_0 + 1) % 3);
                    if ((int)g_mu[F_idx] * (int)g_mu[F1_idx] != j_ps) mism_ps++;
                }

                int d0 = sw_deg(Q0), d1 = sw_deg(Q1);
                int lc0 = sw_coeff(Q0, d0), lc1 = sw_coeff(Q1, d1);
                uint64_t Q0_mon = (lc0 == 2) ? sw_neg(Q0) : Q0;
                uint64_t Q1_mon = (lc1 == 2) ? sw_neg(Q1) : Q1;
                int32_t q0_idx = swtoi_fast15(Q0_mon);
                int32_t q1_idx = swtoi_fast15(Q1_mon);
                uint64_t Q0_sf = itosw(g_sf_idx[q0_idx]);
                uint64_t S0    = itosw(g_s_idx[q0_idx]);
                uint64_t Q1_sf = itosw(g_sf_idx[q1_idx]);
                uint64_t S1    = itosw(g_s_idx[q1_idx]);
                uint64_t R0 = sw_sub(UA2_2, sw_mul(A0, A1));
                uint64_t R1 = sw_sub(R0, A1);
                int r_ok = (sw_gcd(R0, S0) == 1ULL && sw_gcd(R1, S1) == 1ULL) ? 1 : 0;
                int sgn_prod = (((d0 + d1) & 1) ? -1 : 1) * ((lc0 == 1 ? 1 : -1) * (lc1 == 1 ? 1 : -1));
                int j_flip = sgn_prod * r_ok * sw_jacobi_clean(R0, Q0_sf) * sw_jacobi_clean(R1, Q1_sf);
                if (j_flip != j_ps) mism_flip++;
            }
        }
    }

    // Compute exact J = M^T M via sum_{a1} S(a1; j1, j2), plus cross-check vs flat M^T M
    memset(out_J, 0, (size_t)nA2 * nA2 * sizeof(int64_t));
    memset(out_col_sum, 0, (size_t)nA2 * sizeof(int64_t));
    int64_t *joint_abs = (int64_t *)calloc((size_t)nA2 * nA2, sizeof(int64_t));
    int64_t *joint_cnt = (int64_t *)calloc((size_t)nA2 * nA2, sizeof(int64_t));

    #pragma omp parallel
    {
        int64_t *loc_J = (int64_t *)calloc((size_t)nA2 * nA2, sizeof(int64_t));
        int64_t *loc_abs = (int64_t *)calloc((size_t)nA2 * nA2, sizeof(int64_t));
        int64_t *loc_cnt = (int64_t *)calloc((size_t)nA2 * nA2, sizeof(int64_t));
        int64_t *loc_cs = (int64_t *)calloc((size_t)nA2, sizeof(int64_t));

        #pragma omp for schedule(dynamic, 1)
        for (int32_t a1_i = 1; a1_i < nA1; a1_i++) {
            int cols[300], nc = 0;
            for (int32_t j = 0; j < nA2; j++) {
                if (out_pa_mask[(size_t)a1_i * nA2 + j]) cols[nc++] = j;
            }
            for (int i = 0; i < nc; i++) {
                int j1 = cols[i];
                const int8_t *p1 = &out_T[((size_t)a1_i * nA2 + j1) * nA0];
                int32_t c1_s = 0, sd = 0;
                for (int r = 0; r < nA0; r++) {
                    int32_t v = (int32_t)p1[r];
                    c1_s += v;
                    sd += v * v;
                }
                loc_cs[j1] += c1_s;
                loc_J[(size_t)j1 * nA2 + j1] += sd;
                loc_abs[(size_t)j1 * nA2 + j1] += sd;
                loc_cnt[(size_t)j1 * nA2 + j1] += 1;

                for (int k = i + 1; k < nc; k++) {
                    int j2 = cols[k];
                    const int8_t *p2 = &out_T[((size_t)a1_i * nA2 + j2) * nA0];
                    int32_t s = 0;
                    for (int r = 0; r < nA0; r++) s += (int32_t)p1[r] * (int32_t)p2[r];
                    int64_t as = (s < 0) ? -(int64_t)s : (int64_t)s;
                    loc_J[(size_t)j1 * nA2 + j2] += s;
                    loc_J[(size_t)j2 * nA2 + j1] += s;
                    loc_abs[(size_t)j1 * nA2 + j2] += as;
                    loc_abs[(size_t)j2 * nA2 + j1] += as;
                    loc_cnt[(size_t)j1 * nA2 + j2] += 1;
                    loc_cnt[(size_t)j2 * nA2 + j1] += 1;
                }
            }
        }
        #pragma omp critical
        {
            for (size_t idx = 0; idx < (size_t)nA2 * nA2; idx++) {
                out_J[idx] += loc_J[idx];
                joint_abs[idx] += loc_abs[idx];
                joint_cnt[idx] += loc_cnt[idx];
            }
            for (int j = 0; j < nA2; j++) out_col_sum[j] += loc_cs[j];
        }
        free(loc_J); free(loc_abs); free(loc_cnt); free(loc_cs);
    }

    // Independent verification of J == M^T M & sum(col_sum) == sum_pa
    int64_t mism_j = 0, sum_cs = 0;
    #pragma omp parallel for schedule(dynamic, 1) reduction(+:mism_j)
    for (int j1 = 0; j1 < nA2; j1++) {
        for (int j2 = j1; j2 < nA2; j2++) {
            int64_t acc = 0;
            for (int32_t a1_i = 1; a1_i < nA1; a1_i++) {
                const int8_t *p1 = &out_T[((size_t)a1_i * nA2 + j1) * nA0];
                const int8_t *p2 = &out_T[((size_t)a1_i * nA2 + j2) * nA0];
                int32_t s = 0;
                for (int r = 0; r < nA0; r++) s += (int32_t)p1[r] * (int32_t)p2[r];
                acc += s;
            }
            if (acc != out_J[(size_t)j1 * nA2 + j2]) mism_j++;
        }
    }
    for (int j = 0; j < nA2; j++) sum_cs += out_col_sum[j];
    if (sum_cs != sum_pa) mism_j++;

    double j_diag_sum = 0.0, j_off_l1 = 0.0, j_off_l2 = 0.0, j_off_sgn = 0.0, j_abs_off = 0.0;
    double j_tr4 = 0.0, j_off_max = 0.0;
    int64_t j_off_n = 0;
    for (int i = 0; i < nA2; i++) {
        for (int k = 0; k < nA2; k++) {
            double v = (double)out_J[(size_t)i * nA2 + k];
            j_tr4 += v * v;
            if (i == k) j_diag_sum += v;
            else if (joint_cnt[(size_t)i * nA2 + k] > 0) {
                double av = fabs(v);
                if (av > j_off_max) j_off_max = av;
                j_off_l1 += av;
                j_off_l2 += v * v;
                j_off_sgn += v;
                j_abs_off += (double)joint_abs[(size_t)i * nA2 + k];
                j_off_n++;
            }
        }
    }
    double col_l2 = 0.0, col_l1 = 0.0, col_max = 0.0;
    for (int j = 0; j < nA2; j++) {
        double c = fabs((double)out_col_sum[j]);
        col_l1 += c;
        col_l2 += c * c;
        if (c > col_max) col_max = c;
    }

    double p3m_d = (double)p3m;
    double p3_2m = p3m_d * p3m_d;
    double p3_3m = p3_2m * p3m_d;
    double p3_5m = p3_2m * p3_3m;

    out_counts[0] = cop; out_counts[1] = pa; out_counts[2] = pa_nz;
    out_counts[3] = mism_ps; out_counts[4] = mism_flip; out_counts[5] = mism_q0z;
    out_counts[6] = mism_j; out_counts[7] = sum_pa;

    out_metrics[0] = (j_diag_sum / p3m_d) / p3_2m;
    out_metrics[1] = j_off_max / p3m_d;
    out_metrics[2] = sqrt(j_off_l2 / (double)(j_off_n > 0 ? j_off_n : 1)) / p3m_d;
    out_metrics[3] = j_off_l1 / p3_3m;
    out_metrics[4] = j_off_sgn / p3_3m;
    out_metrics[5] = j_off_l1 / (j_abs_off > 0.0 ? j_abs_off : 1.0); // a1_cancel
    out_metrics[6] = j_tr4 / p3_5m;                                   // Tr4(M)/3^{5m}
    out_metrics[7] = sqrt((double)nA0 * (double)(nA1 - 1) * (j_diag_sum + j_off_l1)) / p3_3m;  // k=1 CS L1
    out_metrics[8] = sqrt((double)nA0 * (double)(nA1 - 1) * (j_diag_sum + j_off_sgn)) / p3_3m; // k=1 CS Sgn
    out_metrics[9] = sqrt(col_l2 / p3m_d) / p3m_d;                    // RMS |C(A2)| / 3^m
    out_metrics[10] = col_max / p3m_d;                                // max |C(A2)| / 3^m
    out_metrics[11] = col_l1 / p3_2m;                                 // sum |C(A2)| / 3^{2m}
    out_metrics[12] = sqrt(p3m_d * col_l2) / p3_3m;                   // A2-outside k=1 CS / 3^{3m}

    free(joint_abs); free(joint_cnt);
    free(a0_sw); free(a0_3); free(a2_sw); free(a2_3);
}

// ---------------------------------------------------------------------------
// Part A [A1]: Exact __int128 Tr(J^k) (k=1..5) & Full Spectrum of J (m=2..5)
// ---------------------------------------------------------------------------
static double i128_to_double(i128 x) {
    if (x == 0) return 0.0;
    int neg = 0;
    unsigned __int128 ux;
    if (x < 0) { neg = 1; ux = (unsigned __int128)(-x); }
    else ux = (unsigned __int128)x;
    double hi = (double)(uint64_t)(ux >> 64);
    double lo = (double)(uint64_t)(ux & 0xFFFFFFFFFFFFFFFFULL);
    double val = ldexp(hi, 64) + lo;
    return neg ? -val : val;
}

EXPORT void q3_partA1_gram_moments(
    int m,
    const int64_t *J_in, // nA2 x nA2
    double *out_evals,   // nA2 doubles
    double *out_stats    // 40 doubles
) {
    int n = POW3[m];
    int64_t nA0 = (int64_t)POW3[m + 1];
    int64_t nA1 = (int64_t)POW3[m + 1];
    double nr_all = (double)(nA0 * nA1);
    double nr_act = (double)(nA0 * (nA1 - 1));

    double *Jd = (double *)malloc((size_t)n * n * sizeof(double));
    double *Joff_d = (double *)malloc((size_t)n * n * sizeof(double));
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            double v = (double)J_in[(size_t)i * n + j];
            Jd[(size_t)i * n + j] = v;
            Joff_d[(size_t)i * n + j] = (i == j) ? 0.0 : v;
        }
    }
    double eig_err = 0.0, off_err = 0.0;
    sym_eig_desc(Jd, n, out_evals, &eig_err);
    double *off_evals = (double *)malloc((size_t)n * sizeof(double));
    sym_eig_desc(Joff_d, n, off_evals, &off_err);
    double op_joff = fabs(off_evals[0]) > fabs(off_evals[n - 1]) ? fabs(off_evals[0]) : fabs(off_evals[n - 1]);
    free(Jd); free(Joff_d); free(off_evals);

    // Exact i128 matrix powers J^2, J^3 and J_off^2, J_off^3
    i128 *J2 = (i128 *)calloc((size_t)n * n, sizeof(i128));
    i128 *J3 = (i128 *)calloc((size_t)n * n, sizeof(i128));
    i128 *O2 = (i128 *)calloc((size_t)n * n, sizeof(i128));
    i128 *O3 = (i128 *)calloc((size_t)n * n, sizeof(i128));

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        for (int j = i; j < n; j++) {
            i128 s = 0, so = 0;
            for (int k = 0; k < n; k++) {
                i128 a = (i128)J_in[(size_t)i * n + k];
                i128 b = (i128)J_in[(size_t)k * n + j];
                s += a * b;
                if (i != k && k != j) so += a * b;
            }
            J2[(size_t)i * n + j] = s; J2[(size_t)j * n + i] = s;
            O2[(size_t)i * n + j] = so; O2[(size_t)j * n + i] = so;
        }
    }
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        for (int j = i; j < n; j++) {
            i128 s = 0, so = 0;
            for (int k = 0; k < n; k++) {
                s += J2[(size_t)i * n + k] * (i128)J_in[(size_t)k * n + j];
                if (k != j) so += O2[(size_t)i * n + k] * (i128)J_in[(size_t)k * n + j];
            }
            J3[(size_t)i * n + j] = s; J3[(size_t)j * n + i] = s;
            O3[(size_t)i * n + j] = so; O3[(size_t)j * n + i] = so;
        }
    }

    i128 tr[6] = {0, 0, 0, 0, 0, 0};
    i128 tr_o[6] = {0, 0, 0, 0, 0, 0};
    i128 tr_diag[6] = {0, 0, 0, 0, 0, 0};
    i128 quad1[6] = {0, 0, 0, 0, 0, 0};

    for (int i = 0; i < n; i++) {
        i128 d = (i128)J_in[(size_t)i * n + i];
        i128 dp = 1;
        tr[1] += d;
        for (int p = 1; p <= 5; p++) { dp *= d; tr_diag[p] += dp; }
        for (int j = 0; j < n; j++) {
            i128 v1 = (i128)J_in[(size_t)i * n + j];
            i128 v2 = J2[(size_t)i * n + j];
            i128 v3 = J3[(size_t)i * n + j];
            tr[2] += v1 * v1;
            tr[3] += v2 * v1;
            tr[4] += v2 * v2;
            tr[5] += v2 * v3;
            quad1[1] += v1;
            quad1[2] += v2;
            quad1[3] += v3;

            i128 ov1 = (i == j) ? 0 : v1;
            i128 ov2 = O2[(size_t)i * n + j];
            i128 ov3 = O3[(size_t)i * n + j];
            tr_o[2] += ov1 * ov1;
            tr_o[3] += ov2 * ov1;
            tr_o[4] += ov2 * ov2;
            tr_o[5] += ov2 * ov3;
        }
    }

    double max_k_err = eig_err > off_err ? eig_err : off_err;
    double tr_d[6], tr_o_d[6], tr_diag_d[6];
    for (int k = 1; k <= 5; k++) {
        tr_d[k] = i128_to_double(tr[k]);
        tr_o_d[k] = i128_to_double(tr_o[k]);
        tr_diag_d[k] = i128_to_double(tr_diag[k]);
        double ev_sum = 0.0;
        for (int i = 0; i < n; i++) ev_sum += pow(out_evals[i], (double)k);
        double rel = fabs(ev_sum - tr_d[k]) / (fabs(tr_d[k]) > 1.0 ? fabs(tr_d[k]) : 1.0);
        if (rel > max_k_err) max_k_err = rel;
    }

    // Diagonal fluctuation std
    double mu_diag = tr_d[1] / (double)n;
    double var_diag = 0.0;
    for (int i = 0; i < n; i++) {
        double d = (double)J_in[(size_t)i * n + i] - mu_diag;
        var_diag += d * d;
    }
    double std_diag = sqrt(var_diag / (double)n);

    double sig2 = tr_d[1] / (nr_all * (double)n);
    double lam_mp_plus = sig2 * pow(sqrt(nr_all) + sqrt((double)n), 2.0);
    double lam_mp_minus = sig2 * pow(sqrt(nr_all) - sqrt((double)n), 2.0);
    double sig2_act = tr_d[1] / (nr_act * (double)n);
    double lam_mp_plus_act = sig2_act * pow(sqrt(nr_act) + sqrt((double)n), 2.0);

    out_stats[0] = max_k_err;
    out_stats[1] = mu_diag;
    out_stats[2] = std_diag;
    out_stats[3] = op_joff;
    out_stats[4] = lam_mp_plus;
    out_stats[5] = lam_mp_minus;
    out_stats[6] = lam_mp_plus_act;
    out_stats[7] = i128_to_double(quad1[1]);
    out_stats[8] = i128_to_double(quad1[2]);
    out_stats[9] = i128_to_double(quad1[3]);
    for (int k = 1; k <= 5; k++) {
        out_stats[10 + k] = tr_d[k];
        out_stats[16 + k] = tr_diag_d[k];
        out_stats[22 + k] = tr_o_d[k];
    }

    free(J2); free(J3); free(O2); free(O3);
}

// ---------------------------------------------------------------------------
// Part A [A2]: Stratification of J, Inner S_1(A_0) vs S_0(A_1), & 2D Box FFT
// ---------------------------------------------------------------------------
static void radix3_fft_c(double *re, double *im, int d) {
    int32_t N = POW3[d];
    const double wr = -0.5;
    const double wi = 0.86602540378443864676372317;
    int32_t stride = 1;
    for (int stage = 0; stage < d; stage++) {
        int32_t step = stride * 3;
        for (int32_t base = 0; base < N; base += step) {
            for (int32_t off = 0; off < stride; off++) {
                int32_t i0 = base + off, i1 = i0 + stride, i2 = i1 + stride;
                double a0r = re[i0], a0i = im[i0];
                double a1r = re[i1], a1i = im[i1];
                double a2r = re[i2], a2i = im[i2];
                double s12r = a1r + a2r, s12i = a1i + a2i;
                double d12r = a1r - a2r, d12i = a1i - a2i;
                re[i0] = a0r + s12r; im[i0] = a0i + s12i;
                double cr = a0r + wr * s12r, ci = a0i + wr * s12i;
                double rr = -wi * d12i, ri = wi * d12r;
                re[i1] = cr + rr; im[i1] = ci + ri;
                re[i2] = cr - rr; im[i2] = ci - ri;
            }
        }
        stride = step;
    }
}

EXPORT void q3_partA2_anatomy(
    int m,
    int do_inner_and_fft, // 1 for m<=4, 0 for m=5 (J-strat only)
    const int8_t *T_pa,
    const uint8_t *pa_mask,
    const int64_t *J_in,
    int64_t *out_mism,     // 4 int64s
    double *out_strata,    // 16 strata * 6 doubles [cnt, rms/3^m, max/3^m, mean/3^m, l2_share, l1/3^{3m}]
    double *out_top5,      // 5 * 5 doubles [j1, j2, J, deg_diff, deg_gcd]
    double *out_inner,     // 16 doubles
    double *out_fft2d      // 8 doubles
) {
    int32_t p3m = POW3[m];
    int32_t nA0 = p3m * 3;
    int32_t nA1 = p3m * 3;
    int32_t nA2 = p3m;
    double p3m_d = (double)p3m;
    double p3_3m = p3m_d * p3m_d * p3m_d;

    uint64_t *a2_sw = (uint64_t *)malloc((size_t)nA2 * sizeof(uint64_t));
    for (int j = 0; j < nA2; j++) a2_sw[j] = itosw(p3m + j);

    // Precompute sign-twist partner (-1)^m A_2(-U) and AGL_1 partners
    int32_t *negU_partner = (int32_t *)malloc((size_t)nA2 * sizeof(int32_t));
    uint8_t *is_agl1_pair = (uint8_t *)calloc((size_t)nA2 * nA2, 1);
    for (int j = 0; j < nA2; j++) {
        uint64_t A = a2_sw[j];
        // A(-U): negate odd powers
        uint64_t Am = 0ULL;
        for (int k = 0; k <= m; k++) {
            int c = sw_coeff(A, k);
            if (c) {
                int nc = (k & 1) ? (3 - c) : c;
                if (m & 1) nc = (3 - nc) % 3;
                Am |= ((uint64_t)nc) << (3 * k);
            }
        }
        negU_partner[j] = swtoi_fast15(Am) - p3m;

        // AGL_1(A): A(aU + c) monic
        for (int a = 1; a <= 2; a++) {
            for (int c = 0; c <= 2; c++) {
                uint64_t lin = ((uint64_t)a << 3) | (uint64_t)c;
                uint64_t cur = 1ULL, res = 0ULL;
                for (int k = 0; k <= m; k++) {
                    int ck = sw_coeff(A, k);
                    if (ck == 1) res = sw_add(res, cur);
                    else if (ck == 2) res = sw_add(res, sw_neg(cur));
                    cur = sw_mul(cur, lin);
                }
                int jp = swtoi_fast15(sw_monic(res)) - p3m;
                if (jp >= 0 && jp < nA2 && jp != j) {
                    is_agl1_pair[(size_t)j * nA2 + jp] = 1;
                }
            }
        }
    }

    // Strata layout (max 16 slots):
    // 0..m-1: deg(A2-A2') == d
    // m: U | (A2-A2')
    // m+1: U nmid (A2-A2')
    // m+2: deg(gcd) == 0
    // m+3: deg(gcd) > 0
    // m+4: deg(gcd) >= m - 1
    // m+5: sign-twist A2' == (-1)^m A2(-U)
    // m+6: AGL_1 pair
    double st_cnt[16]={0}, st_l2[16]={0}, st_max[16]={0}, st_sgn[16]={0}, st_l1[16]={0};
    double tot_tr4 = 0.0;
    for (size_t k = 0; k < (size_t)nA2 * nA2; k++) {
        double v = (double)J_in[k];
        tot_tr4 += v * v;
    }

    double top5_val[5] = {-1, -1, -1, -1, -1};
    double top5_info[25] = {0};

    for (int j1 = 0; j1 < nA2; j1++) {
        for (int j2 = j1 + 1; j2 < nA2; j2++) {
            int64_t jv = J_in[(size_t)j1 * nA2 + j2];
            double dv = (double)jv;
            double av = fabs(dv);
            uint64_t diff = sw_sub(a2_sw[j1], a2_sw[j2]);
            int dd = sw_deg(diff);
            int u_div = (sw_coeff(diff, 0) == 0) ? 1 : 0;
            int dg = sw_deg(sw_gcd(a2_sw[j1], a2_sw[j2]));

            int cats[10], nc = 0;
            if (dd >= 0 && dd < m) cats[nc++] = dd;
            cats[nc++] = u_div ? m : (m + 1);
            cats[nc++] = (dg == 0) ? (m + 2) : (m + 3);
            if (dg >= m - 1) cats[nc++] = m + 4;
            if (negU_partner[j1] == j2) cats[nc++] = m + 5;
            if (is_agl1_pair[(size_t)j1 * nA2 + j2]) cats[nc++] = m + 6;

            for (int ci = 0; ci < nc; ci++) {
                int s = cats[ci];
                st_cnt[s] += 2.0;
                st_l2[s] += 2.0 * dv * dv;
                st_sgn[s] += 2.0 * dv;
                st_l1[s] += 2.0 * av;
                if (av > st_max[s]) st_max[s] = av;
            }

            if (av > top5_val[4]) {
                int pos = 4;
                while (pos > 0 && av > top5_val[pos - 1]) {
                    top5_val[pos] = top5_val[pos - 1];
                    for (int t = 0; t < 5; t++) top5_info[pos * 5 + t] = top5_info[(pos - 1) * 5 + t];
                    pos--;
                }
                top5_val[pos] = av;
                top5_info[pos * 5 + 0] = (double)j1;
                top5_info[pos * 5 + 1] = (double)j2;
                top5_info[pos * 5 + 2] = dv;
                top5_info[pos * 5 + 3] = (double)dd;
                top5_info[pos * 5 + 4] = (double)dg;
            }
        }
    }
    for (int s = 0; s < 16; s++) {
        double c = st_cnt[s] > 0.0 ? st_cnt[s] : 1.0;
        out_strata[s * 6 + 0] = st_cnt[s];
        out_strata[s * 6 + 1] = (st_cnt[s] > 0.0) ? (sqrt(st_l2[s] / c) / p3m_d) : 0.0;
        out_strata[s * 6 + 2] = st_max[s] / p3m_d;
        out_strata[s * 6 + 3] = (st_cnt[s] > 0.0) ? ((st_sgn[s] / c) / p3m_d) : 0.0;
        out_strata[s * 6 + 4] = (tot_tr4 > 0.0) ? (st_l2[s] / tot_tr4) : 0.0;
        out_strata[s * 6 + 5] = st_l1[s] / p3_3m;
    }
    for (int i = 0; i < 25; i++) out_top5[i] = top5_info[i];

    int64_t mism_s0 = 0, mism_s1 = 0, mism_fft = 0;

    if (do_inner_and_fft) {
        // S_0(A1; A2, A2') vs S_1(A0; A2, A2')
        int64_t *S0_acc_J = (int64_t *)calloc((size_t)nA2 * nA2, sizeof(int64_t));
        int64_t *S1_acc_J = (int64_t *)calloc((size_t)nA2 * nA2, sizeof(int64_t));

        double s0_l2=0, s0_max=0, s0_abs_tot=0, s0_u_l2=0, s0_nu_l2=0;
        int64_t s0_n=0, s0_un=0, s0_nun=0;

        #pragma omp parallel reduction(+:s0_l2,s0_abs_tot,s0_u_l2,s0_nu_l2,s0_n,s0_un,s0_nun) reduction(max:s0_max)
        {
            int64_t *loc_J = (int64_t *)calloc((size_t)nA2 * nA2, sizeof(int64_t));
            #pragma omp for schedule(dynamic, 1)
            for (int32_t a1_i = 1; a1_i < nA1; a1_i++) {
                int u_div = (a1_i % 3 == 0) ? 1 : 0;
                for (int j1 = 0; j1 < nA2; j1++) {
                    if (!pa_mask[(size_t)a1_i * nA2 + j1]) continue;
                    const int8_t *p1 = &T_pa[((size_t)a1_i * nA2 + j1) * nA0];
                    for (int j2 = j1 + 1; j2 < nA2; j2++) {
                        if (!pa_mask[(size_t)a1_i * nA2 + j2]) continue;
                        const int8_t *p2 = &T_pa[((size_t)a1_i * nA2 + j2) * nA0];
                        int32_t s = 0;
                        for (int r = 0; r < nA0; r++) s += (int32_t)p1[r] * (int32_t)p2[r];
                        double ds = (double)s;
                        double ads = fabs(ds);
                        loc_J[(size_t)j1 * nA2 + j2] += s;
                        loc_J[(size_t)j2 * nA2 + j1] += s;
                        s0_l2 += 2.0 * ds * ds;
                        s0_abs_tot += 2.0 * ads;
                        s0_n += 2;
                        if (ads > s0_max) s0_max = ads;
                        if (u_div) { s0_u_l2 += 2.0 * ds * ds; s0_un += 2; }
                        else { s0_nu_l2 += 2.0 * ds * ds; s0_nun += 2; }
                    }
                }
            }
            #pragma omp critical
            {
                for (size_t k = 0; k < (size_t)nA2 * nA2; k++) S0_acc_J[k] += loc_J[k];
            }
            free(loc_J);
        }

        double s1_l2=0, s1_max=0, s1_abs_tot=0, s1_z_l2=0, s1_u_l2=0, s1_nu_l2=0;
        int64_t s1_n=0, s1_zn=0, s1_un=0, s1_nun=0;

        #pragma omp parallel reduction(+:s1_l2,s1_abs_tot,s1_z_l2,s1_u_l2,s1_nu_l2,s1_n,s1_zn,s1_un,s1_nun) reduction(max:s1_max)
        {
            int64_t *loc_J = (int64_t *)calloc((size_t)nA2 * nA2, sizeof(int64_t));
            #pragma omp for schedule(dynamic, 1)
            for (int32_t r = 0; r < nA0; r++) {
                int is_z = (r == 0) ? 1 : 0;
                int is_u = (r != 0 && r % 3 == 0) ? 1 : 0;
                for (int j1 = 0; j1 < nA2; j1++) {
                    for (int j2 = j1 + 1; j2 < nA2; j2++) {
                        int32_t s = 0;
                        for (int32_t a1_i = 1; a1_i < nA1; a1_i++) {
                            if (pa_mask[(size_t)a1_i * nA2 + j1] && pa_mask[(size_t)a1_i * nA2 + j2]) {
                                s += (int32_t)T_pa[((size_t)a1_i * nA2 + j1) * nA0 + r] *
                                     (int32_t)T_pa[((size_t)a1_i * nA2 + j2) * nA0 + r];
                            }
                        }
                        double ds = (double)s;
                        double ads = fabs(ds);
                        loc_J[(size_t)j1 * nA2 + j2] += s;
                        loc_J[(size_t)j2 * nA2 + j1] += s;
                        s1_l2 += 2.0 * ds * ds;
                        s1_abs_tot += 2.0 * ads;
                        s1_n += 2;
                        if (ads > s1_max) s1_max = ads;
                        if (is_z) { s1_z_l2 += 2.0 * ds * ds; s1_zn += 2; }
                        else if (is_u) { s1_u_l2 += 2.0 * ds * ds; s1_un += 2; }
                        else { s1_nu_l2 += 2.0 * ds * ds; s1_nun += 2; }
                    }
                }
            }
            #pragma omp critical
            {
                for (size_t k = 0; k < (size_t)nA2 * nA2; k++) S1_acc_J[k] += loc_J[k];
            }
            free(loc_J);
        }

        double j_off_l1 = 0.0;
        for (int j1 = 0; j1 < nA2; j1++) {
            for (int j2 = 0; j2 < nA2; j2++) {
                if (j1 != j2) {
                    if (S0_acc_J[(size_t)j1 * nA2 + j2] != J_in[(size_t)j1 * nA2 + j2]) mism_s0++;
                    if (S1_acc_J[(size_t)j1 * nA2 + j2] != J_in[(size_t)j1 * nA2 + j2]) mism_s1++;
                    j_off_l1 += fabs((double)J_in[(size_t)j1 * nA2 + j2]);
                }
            }
        }
        double sq3m = sqrt(p3m_d);
        out_inner[0] = sqrt(s0_l2 / (double)s0_n) / sq3m;
        out_inner[1] = s0_max / sq3m;
        out_inner[2] = j_off_l1 / (s0_abs_tot > 0.0 ? s0_abs_tot : 1.0); // A1_cancel
        out_inner[3] = sqrt(s0_u_l2 / (double)(s0_un > 0 ? s0_un : 1)) / sq3m;
        out_inner[4] = sqrt(s0_nu_l2 / (double)(s0_nun > 0 ? s0_nun : 1)) / sq3m;

        out_inner[5] = sqrt(s1_l2 / (double)s1_n) / sq3m;
        out_inner[6] = s1_max / sq3m;
        out_inner[7] = j_off_l1 / (s1_abs_tot > 0.0 ? s1_abs_tot : 1.0); // A0_cancel
        out_inner[8] = sqrt(s1_z_l2 / (double)(s1_zn > 0 ? s1_zn : 1)) / sq3m;
        out_inner[9] = sqrt(s1_u_l2 / (double)(s1_un > 0 ? s1_un : 1)) / sq3m;
        out_inner[10] = sqrt(s1_nu_l2 / (double)(s1_nun > 0 ? s1_nun : 1)) / sq3m;

        free(S0_acc_J); free(S1_acc_J);

        // 2D (A0, A1) Box Radix-3 FFT of M[:, j] (size N = 3^{2m+2})
        int dim2 = 2 * m + 2;
        int32_t N2 = POW3[dim2];
        double norm_box = sqrt((double)N2); // 3^{m+1}
        double max_pars_e = 0.0, max_zero_e = 0.0;
        double sum_max_hat = 0.0, sum_l1_hat = 0.0, sum_l2_hat = 0.0, sum_l4_hat = 0.0;

        #pragma omp parallel reduction(+:mism_fft,sum_max_hat,sum_l1_hat,sum_l2_hat,sum_l4_hat) reduction(max:max_pars_e,max_zero_e)
        {
            double *re = (double *)malloc((size_t)N2 * sizeof(double));
            double *im = (double *)malloc((size_t)N2 * sizeof(double));
            #pragma omp for schedule(dynamic, 1)
            for (int j = 0; j < nA2; j++) {
                double l2_in = 0.0;
                int64_t col_s = 0;
                for (int32_t a1_i = 0; a1_i < nA1; a1_i++) {
                    for (int32_t a0_i = 0; a0_i < nA0; a0_i++) {
                        double v = (double)T_pa[((size_t)a1_i * nA2 + j) * nA0 + a0_i];
                        int32_t idx = a1_i * nA0 + a0_i;
                        re[idx] = v; im[idx] = 0.0;
                        l2_in += v * v;
                        col_s += (int64_t)v;
                    }
                }
                radix3_fft_c(re, im, dim2);
                double ze = hypot(re[0] - (double)col_s, im[0]);
                if (ze > max_zero_e) max_zero_e = ze;
                if (ze > 1e-8) mism_fft++;

                double l2_out = 0.0, l1_out = 0.0, l4_out = 0.0, mx = 0.0;
                for (int32_t k = 0; k < N2; k++) {
                    double m2 = re[k] * re[k] + im[k] * im[k];
                    double mg = sqrt(m2);
                    if (mg > mx) mx = mg;
                    l1_out += mg;
                    l2_out += m2;
                    l4_out += m2 * m2;
                }
                l2_out /= (double)N2;
                double pe = fabs(l2_in - l2_out) / (l2_in > 1.0 ? l2_in : 1.0);
                if (pe > max_pars_e) max_pars_e = pe;
                if (pe > 1e-10) mism_fft++;

                double sig_col = sqrt(l2_in / (double)N2);
                double rms_hat = sig_col * norm_box;
                sum_max_hat += mx / rms_hat;
                sum_l1_hat += (l1_out / (double)N2) / rms_hat;
                sum_l2_hat += l2_in / (double)N2;
                sum_l4_hat += (l4_out / (double)N2) / (rms_hat * rms_hat * rms_hat * rms_hat);
            }
            free(re); free(im);
        }
        out_fft2d[0] = max_pars_e;
        out_fft2d[1] = max_zero_e;
        out_fft2d[2] = sum_max_hat / p3m_d;
        out_fft2d[3] = sum_l1_hat / p3m_d;
        out_fft2d[4] = sum_l2_hat / p3m_d;
        out_fft2d[5] = sum_l4_hat / p3m_d;
    }

    out_mism[0] = mism_s0; out_mism[1] = mism_s1; out_mism[2] = mism_fft;
    free(a2_sw); free(negU_partner); free(is_agl1_pair);
}

// ---------------------------------------------------------------------------
// Part A [A2](dual): A_1-Averaged A_0-Poisson mod lcm(G_1, G_2)
// ---------------------------------------------------------------------------
static void compute_poly_fft_table(
    uint64_t P, int dP,
    const double *f_re,
    double *out_re, double *out_im,
    double *max_parseval_err
) {
    int32_t N = POW3[dP];
    double *tmp_re = (double *)malloc((size_t)N * sizeof(double));
    double *tmp_im = (double *)calloc((size_t)N, sizeof(double));
    double l2_in = 0.0;
    for (int32_t i = 0; i < N; i++) { tmp_re[i] = f_re[i]; l2_in += f_re[i] * f_re[i]; }
    radix3_fft_c(tmp_re, tmp_im, dP);

    double l2_out = 0.0;
    for (int32_t i = 0; i < N; i++) l2_out += tmp_re[i] * tmp_re[i] + tmp_im[i] * tmp_im[i];
    l2_out /= (double)N;
    double perr = fabs(l2_in - l2_out) / (l2_in > 1.0 ? l2_in : 1.0);
    if (perr > *max_parseval_err) *max_parseval_err = perr;

    uint64_t basis_sw[16];
    for (int r = 0; r < dP; r++) {
        uint64_t vec = 0ULL;
        uint64_t cur = 1ULL << (3 * r);
        for (int j = 0; j < dP; j++) {
            uint64_t rem = sw_mod(cur, P);
            int c = sw_coeff(rem, dP - 1);
            if (c) vec |= ((uint64_t)c) << (3 * j);
            cur = sw_mod(cur << 3, P);
        }
        basis_sw[r] = vec;
    }
    uint64_t *k_sw = (uint64_t *)malloc((size_t)N * sizeof(uint64_t));
    k_sw[0] = 0ULL;
    for (int r = 0; r < dP; r++) {
        int32_t step = POW3[r];
        uint64_t b1 = basis_sw[r], b2 = sw_neg(b1);
        for (int32_t i = 0; i < step; i++) {
            k_sw[i + step] = sw_add(k_sw[i], b1);
            k_sw[i + 2 * step] = sw_add(k_sw[i], b2);
        }
    }
    for (int32_t K = 0; K < N; K++) {
        int32_t tK = swtoi_fast15(k_sw[K]);
        out_re[K] = tmp_re[tK];
        out_im[K] = tmp_im[tK];
    }
    free(k_sw); free(tmp_re); free(tmp_im);
}

EXPORT void q3_partA2_poisson_A1avg(
    int m,
    int n_pairs,
    const int32_t *pair_j1,
    const int32_t *pair_j2,
    const uint8_t *pa_mask,
    const int64_t *J_in,
    double *out_stats // 12 doubles
) {
    int32_t p3m = POW3[m];
    int32_t nA0 = p3m * 3;
    int32_t nA1 = p3m * 3;
    int32_t nA2 = p3m;
    int32_t L_max = 5 * m + 1; // 6m+2 - (m+1)
    int32_t N_K_max = POW3[L_max];

    float *acc_re = (float *)malloc((size_t)N_K_max * sizeof(float));
    float *acc_im = (float *)malloc((size_t)N_K_max * sizeof(float));

    double max_pois_err = 0.0, max_pars_err = 0.0, max_j_err = 0.0;
    double sum_abs_S = 0.0, sum_L1_single = 0.0, sum_L1_a1avg = 0.0, sum_abs_J = 0.0;
    int64_t tot_a1_terms = 0;

    for (int pi = 0; pi < n_pairs; pi++) {
        int j1 = pair_j1[pi], j2 = pair_j2[pi];
        uint64_t A2_1 = itosw(p3m + j1), A2_2 = itosw(p3m + j2);
        uint64_t A2_1_3_sh = sw_cube(A2_1) << 3;
        uint64_t A2_2_3_sh = sw_cube(A2_2) << 3;
        memset(acc_re, 0, (size_t)N_K_max * sizeof(float));
        memset(acc_im, 0, (size_t)N_K_max * sizeof(float));

        for (int32_t a1_i = 1; a1_i < nA1; a1_i++) {
            if (!pa_mask[(size_t)a1_i * nA2 + j1] || !pa_mask[(size_t)a1_i * nA2 + j2]) continue;
            tot_a1_terms++;
            uint64_t A1 = itosw(a1_i);
            uint64_t A1_2 = sw_mul(A1, A1);
            uint64_t A1_3 = sw_cube(A1);
            uint64_t G1 = sw_sub(A2_1_3_sh, A1_3);
            uint64_t G2 = sw_sub(A2_2_3_sh, A1_3);

            uint64_t H = sw_gcd(G1, G2);
            uint64_t G1s, G2s;
            sw_divmod(G1, H, &G1s, NULL);
            sw_divmod(G2, H, &G2s, NULL);
            int dH = sw_deg(H), d1 = sw_deg(G1s), d2 = sw_deg(G2s);
            int D = dH + d1 + d2;
            int L_K = D - (m + 1);
            int32_t NK = POW3[L_K];
            int32_t k_mul = POW3[dH]; // K_glob = K * U^{dH} keeps Res_inf invariant!

            int32_t S_dir_int = 0;
            for (int32_t r = 0; r < nA0; r++) {
                uint64_t A0 = itosw(r);
                uint64_t Q0a = sw_sub(sw_mul(A0, A2_1), A1_2);
                int v1 = sw_jacobi_clean(sw_mul_mod_safe(Q0a, sw_add(Q0a, A2_1), G1), G1);
                uint64_t Q0b = sw_sub(sw_mul(A0, A2_2), A1_2);
                int v2 = sw_jacobi_clean(sw_mul_mod_safe(Q0b, sw_add(Q0b, A2_2), G2), G2);
                S_dir_int += v1 * v2;
            }

            int32_t N1 = POW3[d1], N2 = POW3[d2], NH = POW3[dH];
            double *f1 = (double *)malloc((size_t)N1 * sizeof(double));
            double *h1_re = (double *)malloc((size_t)N1 * sizeof(double));
            double *h1_im = (double *)malloc((size_t)N1 * sizeof(double));
            #pragma omp parallel for schedule(static) if(N1 >= 2187)
            for (int32_t x = 0; x < N1; x++) {
                uint64_t X = itosw(x), Q0 = sw_sub(sw_mul(X, A2_1), A1_2);
                f1[x] = (double)sw_jacobi_clean(sw_mul_mod_safe(Q0, sw_add(Q0, A2_1), G1s), G1s);
            }
            compute_poly_fft_table(G1s, d1, f1, h1_re, h1_im, &max_pars_err);
            free(f1);

            double *f2 = (double *)malloc((size_t)N2 * sizeof(double));
            double *h2_re = (double *)malloc((size_t)N2 * sizeof(double));
            double *h2_im = (double *)malloc((size_t)N2 * sizeof(double));
            #pragma omp parallel for schedule(static) if(N2 >= 2187)
            for (int32_t x = 0; x < N2; x++) {
                uint64_t X = itosw(x), Q0 = sw_sub(sw_mul(X, A2_2), A1_2);
                f2[x] = (double)sw_jacobi_clean(sw_mul_mod_safe(Q0, sw_add(Q0, A2_2), G2s), G2s);
            }
            compute_poly_fft_table(G2s, d2, f2, h2_re, h2_im, &max_pars_err);
            free(f2);

            double *hH_re = (double *)malloc((size_t)NH * sizeof(double));
            double *hH_im = (double *)malloc((size_t)NH * sizeof(double));
            if (dH == 0) { hH_re[0] = 1.0; hH_im[0] = 0.0; }
            else {
                double *fH = (double *)malloc((size_t)NH * sizeof(double));
                for (int32_t x = 0; x < NH; x++) {
                    uint64_t X = itosw(x);
                    uint64_t Q0a = sw_sub(sw_mul(X, A2_1), A1_2);
                    int v1 = sw_jacobi_clean(sw_mul_mod_safe(Q0a, sw_add(Q0a, A2_1), H), H);
                    uint64_t Q0b = sw_sub(sw_mul(X, A2_2), A1_2);
                    int v2 = sw_jacobi_clean(sw_mul_mod_safe(Q0b, sw_add(Q0b, A2_2), H), H);
                    fH[x] = (double)(v1 * v2);
                }
                compute_poly_fft_table(H, dH, fH, hH_re, hH_im, &max_pars_err);
                free(fH);
            }

            uint64_t inv1 = sw_inv_mod(sw_mul(G2s, H), G1s);
            uint64_t inv2 = sw_inv_mod(sw_mul(G1s, H), G2s);
            uint64_t invH = (dH > 0) ? sw_inv_mod(sw_mul(G1s, G2s), H) : 0ULL;
            uint64_t e1_sw[22], e2_sw[22], eH_sw[22];
            for (int j = 0; j < L_K; j++) {
                uint64_t Uj = (1ULL << (3 * j));
                e1_sw[j] = sw_mul_mod_safe(Uj, inv1, G1s);
                e2_sw[j] = sw_mul_mod_safe(Uj, inv2, G2s);
                eH_sw[j] = (dH > 0) ? sw_mul_mod_safe(Uj, invH, H) : 0ULL;
            }
            int L_lo = (L_K < 8) ? L_K : 8;
            int L_hi = L_K - L_lo;
            int32_t N_lo = POW3[L_lo], N_hi = POW3[L_hi];
            uint64_t *lo1 = (uint64_t *)malloc((size_t)N_lo * sizeof(uint64_t));
            uint64_t *lo2 = (uint64_t *)malloc((size_t)N_lo * sizeof(uint64_t));
            uint64_t *loH = (uint64_t *)malloc((size_t)N_lo * sizeof(uint64_t));
            lo1[0] = 0ULL; lo2[0] = 0ULL; loH[0] = 0ULL;
            for (int j = 0; j < L_lo; j++) {
                int32_t step = POW3[j];
                uint64_t a1=e1_sw[j], n1=sw_neg(a1), a2=e2_sw[j], n2=sw_neg(a2), aH=eH_sw[j], nH=sw_neg(aH);
                for (int32_t q = 0; q < step; q++) {
                    lo1[q+step]=sw_add(lo1[q],a1); lo1[q+2*step]=sw_add(lo1[q],n1);
                    lo2[q+step]=sw_add(lo2[q],a2); lo2[q+2*step]=sw_add(lo2[q],n2);
                    loH[q+step]=sw_add(loH[q],aH); loH[q+2*step]=sw_add(loH[q],nH);
                }
            }
            uint64_t *hi1 = (uint64_t *)malloc((size_t)N_hi * sizeof(uint64_t));
            uint64_t *hi2 = (uint64_t *)malloc((size_t)N_hi * sizeof(uint64_t));
            uint64_t *hiH = (uint64_t *)malloc((size_t)N_hi * sizeof(uint64_t));
            hi1[0] = 0ULL; hi2[0] = 0ULL; hiH[0] = 0ULL;
            for (int j = 0; j < L_hi; j++) {
                int32_t step = POW3[j];
                uint64_t a1=e1_sw[L_lo+j], n1=sw_neg(a1), a2=e2_sw[L_lo+j], n2=sw_neg(a2), aH=eH_sw[L_lo+j], nH=sw_neg(aH);
                for (int32_t q = 0; q < step; q++) {
                    hi1[q+step]=sw_add(hi1[q],a1); hi1[q+2*step]=sw_add(hi1[q],n1);
                    hi2[q+step]=sw_add(hi2[q],a2); hi2[q+2*step]=sw_add(hi2[q],n2);
                    hiH[q+step]=sw_add(hiH[q],aH); hiH[q+2*step]=sw_add(hiH[q],nH);
                }
            }

            double scale = (double)nA0 / pow(3.0, (double)D);
            double sum_re = 0.0, sum_im = 0.0, pair_L1 = 0.0;

            #pragma omp parallel for schedule(static) reduction(+:sum_re,sum_im,pair_L1) if(NK >= 6561)
            for (int32_t hi = 0; hi < N_hi; hi++) {
                uint64_t b1 = hi1[hi], b2 = hi2[hi], bH = hiH[hi];
                int32_t base_k = hi * N_lo;
                for (int32_t lo = 0; lo < N_lo; lo++) {
                    int32_t k1 = swtoi_fast15(sw_add(b1, lo1[lo]));
                    int32_t k2 = swtoi_fast15(sw_add(b2, lo2[lo]));
                    double r1 = h1_re[k1], i1v = h1_im[k1];
                    double r2 = h2_re[k2], i2v = h2_im[k2];
                    double pr = r1 * r2 - i1v * i2v;
                    double pi = r1 * i2v + i1v * r2;
                    if (dH > 0) {
                        int32_t kH = swtoi_fast15(sw_add(bH, loH[lo]));
                        double rH = hH_re[kH], iHv = hH_im[kH];
                        double nr = pr * rH - pi * iHv;
                        double ni = pr * iHv + pi * rH;
                        pr = nr; pi = ni;
                    }
                    double tr = scale * pr, ti = scale * pi;
                    sum_re += tr; sum_im += ti;
                    pair_L1 += hypot(tr, ti);
                    int32_t Kglob = (base_k + lo) * k_mul;
                    acc_re[Kglob] += (float)tr;
                    acc_im[Kglob] += (float)ti;
                }
            }
            double perr = hypot(sum_re - (double)S_dir_int, sum_im);
            if (perr > max_pois_err) max_pois_err = perr;
            sum_abs_S += fabs((double)S_dir_int);
            sum_L1_single += pair_L1;

            free(lo1); free(lo2); free(loH); free(hi1); free(hi2); free(hiH);
            free(h1_re); free(h1_im); free(h2_re); free(h2_im); free(hH_re); free(hH_im);
        }

        double p_re = 0.0, p_im = 0.0, p_l1_avg = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:p_re,p_im,p_l1_avg)
        for (int32_t K = 0; K < N_K_max; K++) {
            double xr = (double)acc_re[K], xi = (double)acc_im[K];
            p_re += xr; p_im += xi;
            p_l1_avg += hypot(xr, xi);
        }
        double j_true = (double)J_in[(size_t)j1 * nA2 + j2];
        double j_err = hypot(p_re - j_true, p_im);
        if (j_err > max_j_err) max_j_err = j_err;
        sum_L1_a1avg += p_l1_avg;
        sum_abs_J += fabs(j_true);
    }

    free(acc_re); free(acc_im);
    out_stats[0] = (double)n_pairs;
    out_stats[1] = (double)tot_a1_terms;
    out_stats[2] = max_pois_err;
    out_stats[3] = max_pars_err;
    out_stats[4] = max_j_err;
    out_stats[5] = sum_L1_single / (sum_abs_S > 0.0 ? sum_abs_S : 1.0);
    out_stats[6] = sum_L1_a1avg / (sum_L1_single > 0.0 ? sum_L1_single : 1.0);
    out_stats[7] = sum_L1_a1avg / (sum_abs_J > 0.0 ? sum_abs_J : 1.0);
    out_stats[8] = sum_abs_J / (double)n_pairs;
    out_stats[9] = sum_L1_a1avg / (double)n_pairs;
}

// ---------------------------------------------------------------------------
// Part A [A3]: Joint (A_1, B_0) 2-Var D_0-Hyperbola (3^{2m+1-d}, m = 2..4)
// ---------------------------------------------------------------------------
EXPORT void q3_partA3_hyperbola_2D(
    int m,
    const int8_t *T_pa,
    const uint8_t *pa_mask,
    const int64_t *J_in,
    const int64_t *col_sum_in,
    int64_t *out_mism,     // 8 int64s
    double *out_raw_tbl,   // (d15_max + 1) * 16 doubles
    double *out_canon_tbl, // (m + 2) * 10 doubles (d=0..m + PP_gt_m)
    double *out_pmin_tbl,  // (m + 2) * 10 doubles (d=0..m + PP_gt_m)
    double *out_j_tbl,     // (d15_max + 1) * 10 doubles (raw + canon J_D0 stats)
    double *out_summary    // 16 doubles
) {
    int32_t p3m = POW3[m];
    int32_t nA0 = p3m * 3;
    int32_t nA1 = p3m * 3;
    int32_t nA2 = p3m;
    int d15_max = (3 * m) / 2;

    uint64_t *a0_sw = (uint64_t *)malloc((size_t)nA0 * sizeof(uint64_t));
    for (int i = 0; i < nA0; i++) a0_sw[i] = itosw(i);
    uint64_t *a2_sw = (uint64_t *)malloc((size_t)nA2 * sizeof(uint64_t));
    for (int j = 0; j < nA2; j++) a2_sw[j] = itosw(p3m + j);

    // Precompute Canon_m(q0_mon) & Canon_Pmin(q0_mon) for all deg <= 2m
    int32_t q_lim = POW3[2 * m + 1];
    int32_t *canon_m = (int32_t *)calloc((size_t)q_lim, sizeof(int32_t));
    int32_t *canon_pmin = (int32_t *)calloc((size_t)q_lim, sizeof(int32_t));
    int32_t irr_list[500], irr_n = 0;
    for (int d = 1; d <= m; d++) {
        for (int32_t f = POW3[d]; f < 2 * POW3[d]; f++) if (g_is_irred[f]) irr_list[irr_n++] = f;
    }
    for (int32_t q = 1; q < q_lim; q++) {
        uint64_t w = sw_monic(itosw(q));
        if (sw_deg(w) == 0) { canon_m[q] = 1; canon_pmin[q] = 1; continue; }
        uint64_t w_orig = w;
        uint64_t d_greedy = 1ULL, pmin_pp = 0ULL;
        for (int k = 0; k < irr_n; k++) {
            uint64_t p = itosw(irr_list[k]);
            if (sw_deg(p) > sw_deg(w)) break;
            uint64_t pe = 1ULL, qv, rv;
            int e = 0;
            while (1) {
                sw_divmod(w, p, &qv, &rv);
                if (rv != 0ULL) break;
                w = qv; pe = sw_mul(pe, p); e++;
            }
            if (e > 0) {
                if (pmin_pp == 0ULL) pmin_pp = pe;
                if (sw_deg(d_greedy) + sw_deg(pe) <= m) d_greedy = sw_mul(d_greedy, pe);
                if (w == 1ULL) break;
            }
        }
        if (pmin_pp == 0ULL) {
            // w is prime of deg > m -> PP(>m) sentinel = 0
            canon_m[q] = 0; canon_pmin[q] = 0;
        } else {
            canon_pmin[q] = (sw_deg(pmin_pp) <= m) ? swtoi_fast15(pmin_pp) : 0;
            canon_m[q] = (sw_deg(d_greedy) > 0) ? swtoi_fast15(d_greedy) : 0;
        }
        (void)w_orig;
    }

    int64_t mism_q0=0, mism_r0=0, mism_r1=0, mism_fac=0;

    // Raw D_0 | Q_0 across d = 0..d15_max:
    // Collect: 1-var B_0-sum, 1-var A_1-sum, 2D (A_1, B_0)-sum (pooled, c0=1, c0=2, and coprime-no-PA!)
    for (int d = 0; d <= d15_max; d++) {
        int32_t d_lo = POW3[d], d_hi = 2 * POW3[d];
        int32_t nB0 = (d <= m) ? POW3[m + 1 - d] : 1;

        double b_l2=0, b_l1=0, a1_l2=0, a1_l1=0;
        double s2_pool=0, sl1_pool=0, sl1_c1=0, sl1_c2=0, s2_c1=0, s2_c2=0, s2_cop=0, sl1_cop=0;
        double cnt_pts_tot=0, cnt_b=0, cnt_a1=0, cnt_2d=0, cnt_c1=0, cnt_c2=0, cnt_cop=0;

        #pragma omp parallel for schedule(dynamic, 1) reduction(+:mism_q0,mism_r0,mism_r1,mism_fac,b_l2,b_l1,a1_l2,a1_l1,s2_pool,sl1_pool,sl1_c1,sl1_c2,s2_c1,s2_c2,s2_cop,sl1_cop,cnt_pts_tot,cnt_b,cnt_a1,cnt_2d,cnt_c1,cnt_c2,cnt_cop)
        for (int32_t d_idx = d_lo; d_idx < d_hi; d_idx++) {
            uint64_t D0 = itosw(d_idx);
            int32_t d0_info[6]; (void)d0_info;
            uint64_t D0_sf = itosw(g_sf_idx[d_idx]);
            uint64_t S_D0  = itosw(g_s_idx[d_idx]);

            for (int32_t a2_off = 0; a2_off < nA2; a2_off++) {
                uint64_t A2 = a2_sw[a2_off];
                if (d > 0 && sw_gcd(D0, A2) != 1ULL) continue;
                uint64_t inv_a2 = (d == 0) ? 1ULL : sw_inv_mod(A2, D0);
                uint64_t A2_2 = sw_mul(A2, A2), UA2_2 = A2_2 << 3, A2_3_sh = sw_cube(A2) << 3;

                double sum_2d = 0.0, sum_c1 = 0.0, sum_c2 = 0.0, sum_cop = 0.0;
                int64_t pts_2d = 0, pts_c1 = 0, pts_c2 = 0, pts_cop = 0;
                double *a1_b_acc = (d <= m) ? (double *)calloc((size_t)nB0, sizeof(double)) : NULL;
                int64_t *a1_b_cnt = (d <= m) ? (int64_t *)calloc((size_t)nB0, sizeof(int64_t)) : NULL;

                for (int32_t a1_i = 1; a1_i < nA1; a1_i++) {
                    uint64_t A1 = a0_sw[a1_i];
                    if (sw_gcd(A1, A2) != 1ULL) continue;
                    int is_pa = pa_mask[(size_t)a1_i * nA2 + a2_off] ? 1 : 0;
                    uint64_t A1_2 = sw_mul(A1, A1);
                    uint64_t G_mon = sw_sub(A2_3_sh, sw_cube(A1));
                    uint64_t a0_star = (d == 0) ? 0ULL : sw_mod(sw_mul(A1_2, inv_a2), D0);
                    if (d > m && sw_deg(a0_star) > m) continue;

                    uint64_t r0_t = (d == 0) ? 0ULL : sw_mul_mod_safe(inv_a2, G_mon, D0);
                    int phi_d0 = (d == 0) ? 1 : ((sw_gcd(r0_t, S_D0) == 1ULL ? 1 : 0) * sw_jacobi_clean(r0_t, D0_sf));

                    double sum_b = 0.0;
                    int64_t pts_b = 0;
                    for (int32_t b0_i = 0; b0_i < nB0; b0_i++) {
                        uint64_t B0 = (d <= m) ? a0_sw[b0_i] : 0ULL;
                        uint64_t A0 = sw_add(a0_star, sw_mul(D0, B0));
                        int32_t a0_idx = swtoi_fast15(A0);
                        uint64_t Q0 = sw_sub(sw_mul(A0, A2), A1_2);
                        uint64_t Q1 = sw_add(Q0, A2);
                        int v_all = sw_jacobi_clean(sw_mul_mod_safe(Q0, Q1, G_mon), G_mon);
                        sum_cop += (double)v_all; pts_cop++;

                        if (!is_pa) continue;
                        int8_t v = T_pa[((size_t)a1_i * nA2 + a2_off) * nA0 + a0_idx];
                        if (d > 0 && sw_mod(Q0, D0) != 0ULL) mism_q0++;
                        uint64_t R0 = sw_sub(UA2_2, sw_mul(A0, A1));
                        uint64_t R1 = sw_sub(R0, A1);
                        if (d > 0 && sw_mod(R0, D0) != r0_t) mism_r0++;
                        if (sw_mod(R1, sw_monic(Q1)) != sw_mul_mod_safe(sw_inv_mod(A2, sw_monic(Q1)), G_mon, sw_monic(Q1))) mism_r1++;

                        int d0 = sw_deg(Q0), d1 = sw_deg(Q1);
                        int lc0 = sw_coeff(Q0, d0), lc1 = sw_coeff(Q1, d1);
                        uint64_t Q0_mon = (lc0 == 2) ? sw_neg(Q0) : Q0;
                        uint64_t E0;
                        sw_divmod(Q0_mon, D0, &E0, NULL);
                        if (d > 0 && sw_gcd(D0, E0) == 1ULL) {
                            int32_t e0_idx = swtoi_fast15(E0);
                            int32_t q1_idx = swtoi_fast15((lc1 == 2) ? sw_neg(Q1) : Q1);
                            uint64_t E0_sf = itosw(g_sf_idx[e0_idx]), SE0 = itosw(g_s_idx[e0_idx]);
                            uint64_t Q1_sf = itosw(g_sf_idx[q1_idx]), S1 = itosw(g_s_idx[q1_idx]);
                            int ok_psi = (sw_gcd(R0, SE0) == 1ULL && sw_gcd(R1, S1) == 1ULL) ? 1 : 0;
                            int sgn = (((d0 + d1) & 1) ? -1 : 1) * ((lc0 == 1 ? 1 : -1) * (lc1 == 1 ? 1 : -1));
                            int psi = sgn * ok_psi * sw_jacobi_clean(R0, E0_sf) * sw_jacobi_clean(R1, Q1_sf);
                            if (phi_d0 * psi != (int)v) mism_fac++;
                        }

                        double dv = (double)v;
                        sum_b += dv; pts_b++;
                        sum_2d += dv; pts_2d++;
                        if (lc0 == 1) { sum_c1 += dv; pts_c1++; }
                        else { sum_c2 += dv; pts_c2++; }
                        if (d <= m) { a1_b_acc[b0_i] += dv; a1_b_cnt[b0_i]++; }
                    }
                    if (d <= m && pts_b > 0) {
                        b_l2 += sum_b * sum_b;
                        b_l1 += fabs(sum_b);
                        cnt_b += 1.0;
                    }
                }
                if (d <= m) {
                    for (int32_t b0_i = 0; b0_i < nB0; b0_i++) {
                        if (a1_b_cnt[b0_i] > 0) {
                            double v = a1_b_acc[b0_i];
                            a1_l2 += v * v; a1_l1 += fabs(v); cnt_a1 += 1.0;
                        }
                    }
                    free(a1_b_acc); free(a1_b_cnt);
                }
                if (pts_2d > 0) {
                    s2_pool += sum_2d * sum_2d; sl1_pool += fabs(sum_2d);
                    cnt_pts_tot += (double)pts_2d; cnt_2d += 1.0;
                }
                if (pts_c1 > 0) { s2_c1 += sum_c1 * sum_c1; sl1_c1 += fabs(sum_c1); cnt_c1 += 1.0; }
                if (pts_c2 > 0) { s2_c2 += sum_c2 * sum_c2; sl1_c2 += fabs(sum_c2); cnt_c2 += 1.0; }
                if (pts_cop > 0) { s2_cop += sum_cop * sum_cop; sl1_cop += fabs(sum_cop); cnt_cop += 1.0; }
            }
        }
        double p3m_d = (double)p3m, p3_2m = p3m_d * p3m_d, p3_3m = p3_2m * p3m_d;
        double mean_pts_2d = cnt_pts_tot / (cnt_2d > 0 ? cnt_2d : 1.0);
        double *row = &out_raw_tbl[d * 16];
        row[0] = (double)d;
        row[1] = cnt_2d;
        row[2] = mean_pts_2d;
        row[3] = (cnt_b > 0) ? (sqrt(b_l2 / cnt_b) / sqrt((double)nB0)) : 0.0;
        row[4] = (cnt_b > 0) ? (b_l1 / p3_3m) : 0.0;
        row[5] = (cnt_a1 > 0) ? (sqrt(a1_l2 / cnt_a1) / sqrt(p3m_d * 1.2)) : 0.0;
        row[6] = (cnt_a1 > 0) ? (a1_l1 / p3_3m) : 0.0;
        row[7] = (cnt_2d > 0) ? (sqrt(s2_pool / cnt_2d) / sqrt(mean_pts_2d)) : 0.0;
        row[8] = sl1_pool / p3_3m;
        row[9] = s2_pool / (p3_3m * p3m_d);
        row[10] = (cnt_c1 > 0) ? (sqrt(s2_c1 / cnt_c1) / sqrt(0.5 * mean_pts_2d)) : 0.0;
        row[11] = (cnt_c2 > 0) ? (sqrt(s2_c2 / cnt_c2) / sqrt(0.5 * mean_pts_2d)) : 0.0;
        row[12] = (sl1_c1 + sl1_c2) / p3_3m;
        row[13] = (cnt_cop > 0) ? (sqrt(s2_cop / cnt_cop) / sqrt(pow(3.0, 2.0 * m + 1.0 - d))) : 0.0;
        row[14] = sl1_cop / p3_3m;
    }

    // Canonical non-overlapping partitions: Canon_m and Canon_Pmin (0 double-counting!)
    // Group by (A_2, D_0), verify sum_{D_0} Sigma(A_2, D_0) == C(A_2)!
    int32_t d_lim_m = 2 * POW3[m]; // max idx for deg <= m
    double *sig_cm = (double *)calloc((size_t)nA2 * d_lim_m, sizeof(double));
    int64_t *cnt_cm = (int64_t *)calloc((size_t)nA2 * d_lim_m, sizeof(int64_t));
    double *sig_pm = (double *)calloc((size_t)nA2 * d_lim_m, sizeof(double));
    int64_t *cnt_pm = (int64_t *)calloc((size_t)nA2 * d_lim_m, sizeof(int64_t));

    #pragma omp parallel
    {
        double *l_cm = (double *)calloc((size_t)nA2 * d_lim_m, sizeof(double));
        int64_t *l_cnt_cm = (int64_t *)calloc((size_t)nA2 * d_lim_m, sizeof(int64_t));
        double *l_pm = (double *)calloc((size_t)nA2 * d_lim_m, sizeof(double));
        int64_t *l_cnt_pm = (int64_t *)calloc((size_t)nA2 * d_lim_m, sizeof(int64_t));

        #pragma omp for schedule(dynamic, 1)
        for (int32_t a1_i = 1; a1_i < nA1; a1_i++) {
            uint64_t A1_2 = sw_mul(a0_sw[a1_i], a0_sw[a1_i]);
            for (int32_t j = 0; j < nA2; j++) {
                if (!pa_mask[(size_t)a1_i * nA2 + j]) continue;
                uint64_t A2 = a2_sw[j];
                const int8_t *p = &T_pa[((size_t)a1_i * nA2 + j) * nA0];
                for (int32_t r = 0; r < nA0; r++) {
                    int8_t v = p[r];
                    uint64_t Q0_mon = sw_monic(sw_sub(sw_mul(a0_sw[r], A2), A1_2));
                    int32_t q0i = swtoi_fast15(Q0_mon);
                    int32_t dc = canon_m[q0i];
                    int32_t dp = canon_pmin[q0i];
                    l_cm[(size_t)j * d_lim_m + dc] += (double)v;
                    l_cnt_cm[(size_t)j * d_lim_m + dc] += 1;
                    l_pm[(size_t)j * d_lim_m + dp] += (double)v;
                    l_cnt_pm[(size_t)j * d_lim_m + dp] += 1;
                }
            }
        }
        #pragma omp critical
        {
            for (size_t k = 0; k < (size_t)nA2 * d_lim_m; k++) {
                sig_cm[k] += l_cm[k]; cnt_cm[k] += l_cnt_cm[k];
                sig_pm[k] += l_pm[k]; cnt_pm[k] += l_cnt_pm[k];
            }
        }
        free(l_cm); free(l_cnt_cm); free(l_pm); free(l_cnt_pm);
    }

    int64_t mism_cm = 0, mism_pm = 0;
    for (int j = 0; j < nA2; j++) {
        double s_cm = 0.0, s_pm = 0.0;
        for (int32_t d0 = 0; d0 < d_lim_m; d0++) {
            s_cm += sig_cm[(size_t)j * d_lim_m + d0];
            s_pm += sig_pm[(size_t)j * d_lim_m + d0];
        }
        if (fabs(s_cm - (double)col_sum_in[j]) > 0.5) mism_cm++;
        if (fabs(s_pm - (double)col_sum_in[j]) > 0.5) mism_pm++;
    }

    // Tabulate Canon_m and Canon_Pmin by degree d = 0..m and PP(>m) slot (d_idx==0)
    double p3m_d = (double)p3m, p3_2m = p3m_d * p3m_d, p3_3m = p3_2m * p3m_d;
    double tot_l1_cm = 0.0, tot_l1_pm = 0.0, tot_l2_cm = 0.0, tot_l2_pm = 0.0;
    for (int slot = 0; slot <= m + 1; slot++) {
        int32_t lo, hi;
        if (slot == m + 1) { lo = 0; hi = 1; } // PP(>m)
        else { lo = POW3[slot]; hi = 2 * POW3[slot]; }
        for (int which = 0; which < 2; which++) {
            double *arr_s = (which == 0) ? sig_cm : sig_pm;
            int64_t *arr_c = (which == 0) ? cnt_cm : cnt_pm;
            double *out_t = (which == 0) ? out_canon_tbl : out_pmin_tbl;
            double sl1=0, sl2=0, spts=0, snorm2=0; int64_t nact=0;
            for (int j = 0; j < nA2; j++) {
                for (int32_t d0 = lo; d0 < hi; d0++) {
                    int64_t c = arr_c[(size_t)j * d_lim_m + d0];
                    if (c == 0) continue;
                    double v = arr_s[(size_t)j * d_lim_m + d0];
                    sl1 += fabs(v); sl2 += v * v; spts += (double)c;
                    snorm2 += (v * v) / (double)c;
                    nact++;
                }
            }
            if (which == 0) { tot_l1_cm += sl1; tot_l2_cm += sl2; }
            else { tot_l1_pm += sl1; tot_l2_pm += sl2; }
            double *row = &out_t[slot * 10];
            row[0] = (double)(slot == m + 1 ? -1 : slot);
            row[1] = (double)nact;
            row[2] = spts / (double)(nact > 0 ? nact : 1);
            row[3] = (nact > 0) ? sqrt(snorm2 / (double)nact) : 0.0; // RMS(|Sig|/sqrt(pts))
            row[4] = sl1 / p3_3m;                                    // L1 / 3^{3m} (mean_A2 / 3^{2m})
            row[5] = sl2 / (p3_3m * p3m_d);
            row[6] = spts / p3_3m;
        }
    }
    free(sig_cm); free(cnt_cm); free(sig_pm); free(cnt_pm);

    // Joint (A_2, A_2', D_0) 2D Hyperbola Decomposition of J(A_2, A_2') (Canon_m + Raw D_0 | Q_0)
    // For Canon_m(Q_0(A_2)) = D_0: sum_{A_2 != A_2'} (sum_{D_0} |J_canon(A2, A2', D0)|)^2 vs Tr_4(M)!
    int64_t *j_cm_off_l1_sum = (int64_t *)calloc((size_t)nA2 * nA2, sizeof(int64_t));
    int64_t *j_cm_pp = (int64_t *)calloc((size_t)nA2 * nA2, sizeof(int64_t));
    int64_t *j_cm_chk = (int64_t *)calloc((size_t)nA2 * nA2, sizeof(int64_t));

    // Loop over D_0 in Canon_m (0 and 1..d_lim_m-1)
    double j_d_l2[10] = {0}, j_d_l1[10] = {0}, j_d_pts[10] = {0}, j_d_norm2[10] = {0};
    int64_t j_d_cnt[10] = {0};

    // Fast slice over D_0 using a2-first or a1-a2-a0 buckets:
    // Notice total nonzero entries in T_pa is <= 3^{3m+1} (at m=4, ~1.5M!).
    // Group per A_2 by canon_m[Q_0] using dynamic-free two-pass bucket per A_2!
    int64_t *buf_j_cm = (int64_t *)malloc((size_t)d_lim_m * nA2 * sizeof(int64_t));
    int64_t *buf_j_cnt = (int64_t *)malloc((size_t)d_lim_m * sizeof(int64_t));

    for (int j1 = 0; j1 < nA2; j1++) {
        uint64_t A2_1 = a2_sw[j1];
        memset(buf_j_cm, 0, (size_t)d_lim_m * nA2 * sizeof(int64_t));
        memset(buf_j_cnt, 0, (size_t)d_lim_m * sizeof(int64_t));

        #pragma omp parallel
        {
            int64_t *l_j = (int64_t *)calloc((size_t)d_lim_m * nA2, sizeof(int64_t));
            int64_t *l_c = (int64_t *)calloc((size_t)d_lim_m, sizeof(int64_t));
            #pragma omp for schedule(dynamic, 1)
            for (int32_t a1_i = 1; a1_i < nA1; a1_i++) {
                if (!pa_mask[(size_t)a1_i * nA2 + j1]) continue;
                uint64_t A1_2 = sw_mul(a0_sw[a1_i], a0_sw[a1_i]);
                const int8_t *p1 = &T_pa[((size_t)a1_i * nA2 + j1) * nA0];
                for (int32_t r = 0; r < nA0; r++) {
                    int32_t v1 = (int32_t)p1[r];
                    uint64_t Q0_mon = sw_monic(sw_sub(sw_mul(a0_sw[r], A2_1), A1_2));
                    int32_t dc = canon_m[swtoi_fast15(Q0_mon)];
                    l_c[dc]++;
                    for (int j2 = 0; j2 < nA2; j2++) {
                        if (pa_mask[(size_t)a1_i * nA2 + j2]) {
                            int32_t v2 = (int32_t)T_pa[((size_t)a1_i * nA2 + j2) * nA0 + r];
                            l_j[(size_t)dc * nA2 + j2] += v1 * v2;
                        }
                    }
                }
            }
            #pragma omp critical
            {
                for (int32_t dc = 0; dc < d_lim_m; dc++) {
                    buf_j_cnt[dc] += l_c[dc];
                    for (int j2 = 0; j2 < nA2; j2++) {
                        buf_j_cm[(size_t)dc * nA2 + j2] += l_j[(size_t)dc * nA2 + j2];
                    }
                }
            }
            free(l_j); free(l_c);
        }

        for (int32_t dc = 0; dc < d_lim_m; dc++) {
            if (buf_j_cnt[dc] == 0) continue;
            int deg_d = (dc == 0) ? (m + 1) : sw_deg(itosw(dc));
            for (int j2 = 0; j2 < nA2; j2++) {
                int64_t val = buf_j_cm[(size_t)dc * nA2 + j2];
                int64_t aval = val < 0 ? -val : val;
                j_cm_chk[(size_t)j1 * nA2 + j2] += val;
                j_cm_off_l1_sum[(size_t)j1 * nA2 + j2] += aval;
                if (dc == 0) j_cm_pp[(size_t)j1 * nA2 + j2] = val;
                if (j1 != j2) {
                    j_d_l1[deg_d] += (double)aval;
                    j_d_l2[deg_d] += (double)val * (double)val;
                    j_d_pts[deg_d] += (double)buf_j_cnt[dc];
                    j_d_norm2[deg_d] += ((double)val * (double)val) / (double)buf_j_cnt[dc];
                    j_d_cnt[deg_d]++;
                }
            }
        }
    }
    free(buf_j_cm); free(buf_j_cnt);

    int64_t mism_jcm = 0;
    double tr4_cm_l1_off = 0.0, tr4_cm_pp_off = 0.0, tr4_true_off = 0.0, tr4_true_all = 0.0;
    for (int j1 = 0; j1 < nA2; j1++) {
        for (int j2 = 0; j2 < nA2; j2++) {
            size_t idx = (size_t)j1 * nA2 + j2;
            if (j_cm_chk[idx] != J_in[idx]) mism_jcm++;
            double jv = (double)J_in[idx];
            tr4_true_all += jv * jv;
            if (j1 != j2) {
                tr4_true_off += jv * jv;
                double l1v = (double)j_cm_off_l1_sum[idx];
                double ppv = (double)j_cm_pp[idx];
                tr4_cm_l1_off += l1v * l1v;
                tr4_cm_pp_off += ppv * ppv;
            }
        }
    }
    free(j_cm_off_l1_sum); free(j_cm_pp); free(j_cm_chk);

    for (int s = 0; s <= m + 1; s++) {
        double *row = &out_j_tbl[s * 10];
        int64_t cnt = j_d_cnt[s];
        row[0] = (double)(s == m + 1 ? -1 : s);
        row[1] = (double)cnt;
        row[2] = (cnt > 0) ? (j_d_pts[s] / (double)cnt) : 0.0;
        row[3] = (cnt > 0) ? sqrt(j_d_norm2[s] / (double)cnt) : 0.0;
        row[4] = j_d_l1[s] / (p3_3m * p3m_d); // mean_{A2!=A2'} sum_{deg D0=s} |J_D0| / 3^{2m}
        row[5] = j_d_l2[s] / (p3_3m * p3_3m);
    }

    double p3_6m = p3_3m * p3_3m;
    out_summary[0] = tot_l1_cm / p3_3m;
    out_summary[1] = tot_l1_pm / p3_3m;
    out_summary[2] = tot_l2_cm / (p3_3m * p3m_d);
    out_summary[3] = tot_l2_pm / (p3_3m * p3m_d);
    out_summary[4] = tr4_true_all / p3_6m;
    out_summary[5] = tr4_true_off / p3_6m;
    out_summary[6] = tr4_cm_l1_off / p3_6m; // sum_{off} (sum_{D0} |J_D0|)^2 / 3^{6m}
    out_summary[7] = tr4_cm_pp_off / p3_6m; // sum_{off} |J_PP|^2 / 3^{6m}

    out_mism[0] = mism_q0; out_mism[1] = mism_r0; out_mism[2] = mism_r1;
    out_mism[3] = mism_fac; out_mism[4] = mism_cm; out_mism[5] = mism_pm;
    out_mism[6] = mism_jcm;

    free(canon_m); free(canon_pmin);
    free(a0_sw); free(a2_sw);
}

// ---------------------------------------------------------------------------
// Part B: Red-Team Stealth Fakes via Alternating Projection + Tr_2 Match
// ---------------------------------------------------------------------------
EXPORT void q3_partB_redteam_m(
    int m,
    const int8_t *T_pa,
    const uint8_t *pa_mask,
    const int32_t *a2_masks, // n_sl * nA2
    const int32_t *a1_masks, // n_sl * nA1
    int n_sl,
    double *out_invariants,  // 16 doubles
    double *out_metrics      // n_sl * 3 * 8 doubles
) {
    int32_t p3m = POW3[m];
    int32_t nA0 = p3m * 3;
    int32_t nA1 = p3m * 3;
    int32_t nA2 = p3m;
    size_t tot = (size_t)nA1 * nA2 * nA0;

    uint64_t *a0_sw = (uint64_t *)malloc((size_t)nA0 * sizeof(uint64_t));
    for (int i = 0; i < nA0; i++) a0_sw[i] = itosw(i);
    uint64_t *a2_sw = (uint64_t *)malloc((size_t)nA2 * sizeof(uint64_t));
    for (int j = 0; j < nA2; j++) a2_sw[j] = itosw(p3m + j);

    int *a0_mod_cls = (int *)malloc((size_t)nA0 * sizeof(int));
    for (int i = 0; i < nA0; i++) {
        int c0 = i % 3, s_odd = 0, s_even = 0, tmp = i / 3, k = 1;
        while (tmp > 0) {
            int c = tmp % 3;
            if (k & 1) s_odd += c; else s_even += c;
            tmp /= 3; k++;
        }
        a0_mod_cls[i] = c0 + 3 * (s_odd % 3) + 9 * (s_even % 3);
    }

    uint8_t *d1_mask = (uint8_t *)calloc(tot, 1);
    int32_t *pmin_pp_arr = (int32_t *)calloc(tot, sizeof(int32_t));
    uint8_t *pmin_deg_arr = (uint8_t *)calloc(tot, 1);

    #pragma omp parallel for schedule(dynamic, 1)
    for (int32_t a1_i = 1; a1_i < nA1; a1_i++) {
        uint64_t A1_2 = sw_mul(a0_sw[a1_i], a0_sw[a1_i]);
        for (int32_t a2_off = 0; a2_off < nA2; a2_off++) {
            size_t m_idx = (size_t)a1_i * nA2 + a2_off;
            if (!pa_mask[m_idx]) continue;
            uint64_t A2 = a2_sw[a2_off];
            size_t base_t = m_idx * nA0;
            for (int r = 0; r < nA0; r++) {
                if (T_pa[base_t + r] == 0) continue;
                uint64_t Q0 = sw_sub(sw_mul(a0_sw[r], A2), A1_2);
                uint8_t bm = 0;
                for (int c = 0; c < 3; c++) {
                    uint64_t D1 = 8ULL | (uint64_t)c;
                    if (sw_gcd(D1, A2) == 1ULL && sw_mod(Q0, D1) == 0ULL) bm |= (1 << c);
                }
                d1_mask[base_t + r] = bm;
                int32_t q0i = swtoi_fast15(sw_monic(Q0));
                pmin_pp_arr[base_t + r] = g_pmin_pp_idx[q0i];
                pmin_deg_arr[base_t + r] = g_pmin[q0i];
            }
        }
    }

    uint8_t *f_mod_cls = (uint8_t *)malloc(tot);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int32_t a1_i = 0; a1_i < nA1; a1_i++) {
        int c1 = a0_mod_cls[a1_i];
        int p1_0 = c1 % 3, p1_1 = (c1 / 3) % 3, p1_2 = c1 / 9;
        for (int32_t a2_off = 0; a2_off < nA2; a2_off++) {
            int c2 = a0_mod_cls[p3m + a2_off];
            int p2_0 = c2 % 3, p2_1 = (c2 / 3) % 3, p2_2 = c2 / 9;
            size_t base_t = ((size_t)a1_i * nA2 + a2_off) * nA0;
            for (int r = 0; r < nA0; r++) {
                int c0 = a0_mod_cls[r];
                int p0_0 = c0 % 3, p0_1 = (c0 / 3) % 3, p0_2 = c0 / 9;
                int s0 = (p0_0 + p1_2 + p2_1) % 3;
                int s1 = (p0_1 + p1_0 + p2_2) % 3;
                int s2 = (p0_2 + p1_1 + p2_0) % 3;
                f_mod_cls[base_t + r] = (uint8_t)(s0 + 3 * s1 + 9 * s2);
            }
        }
    }

    double *V_true = (double *)calloc(tot, sizeof(double));
    double *V_f1   = (double *)calloc(tot, sizeof(double)); // JointM_Rank1A2Spike_Fake
    double *V_f2   = (double *)calloc(tot, sizeof(double)); // JointM_2DHyperbolaLock_Fake
    double *V_min  = (double *)calloc(tot, sizeof(double));

    size_t n_fib = (size_t)nA1 * nA2;
    double *tgt_col = (double *)calloc(n_fib, sizeof(double));
    int32_t *cnt_col = (int32_t *)calloc(n_fib, sizeof(int32_t));
    double *tgt_d1 = (double *)calloc(n_fib * 3, sizeof(double));
    int32_t *cnt_d1 = (int32_t *)calloc(n_fib * 3, sizeof(int32_t));
    double *tgt_a0 = (double *)calloc((size_t)nA0, sizeof(double));
    int64_t *cnt_a0 = (int64_t *)calloc((size_t)nA0, sizeof(int64_t));
    double *tgt_a2 = (double *)calloc((size_t)nA2, sizeof(double));
    double tgt_mod[27] = {0};
    int64_t cnt_mod[27] = {0};
    double true_tr2 = 0.0;

    for (size_t idx = 0; idx < tot; idx++) {
        double v = (double)T_pa[idx];
        V_true[idx] = v;
        if (v != 0.0) {
            true_tr2 += v * v;
            size_t fid = idx / nA0;
            int r = (int)(idx % nA0);
            int j = (int)(fid % nA2);
            tgt_col[fid] += v; cnt_col[fid]++;
            tgt_a0[r] += v; cnt_a0[r]++;
            tgt_a2[j] += v;
            uint8_t fm = f_mod_cls[idx];
            tgt_mod[fm] += v; cnt_mod[fm]++;
            uint8_t bm = d1_mask[idx];
            for (int c = 0; c < 3; c++) {
                if (bm & (1 << c)) { tgt_d1[fid * 3 + c] += v; cnt_d1[fid * 3 + c]++; }
            }
        }
    }

    // Adversarial seeds:
    // Fake 1 (JointM_Rank1A2Spike_Fake): coherent rank-1 phase u(a0, a1) * v(a2) across M[(a0, a1), a2]
    //        preserving per-(a1,a2), a0, d1, mod(T^3-T) & Tr_2, while spiking lambda_max(J) & Tr_4(M)!
    // Fake 2 (JointM_2DHyperbolaLock_Fake): coherent phase locked to (A_2, P_min(Q_0)) for deg(P_min) >= 2
    //        (orthogonal to deg=1 D0 slices & 1-pt marginals, locking 2D (A1, B0) hyperbola strata!)
    #pragma omp parallel for schedule(dynamic, 1)
    for (int32_t a1_i = 1; a1_i < nA1; a1_i++) {
        for (int32_t a2_off = 0; a2_off < nA2; a2_off++) {
            size_t fid = (size_t)a1_i * nA2 + a2_off;
            if (!pa_mask[fid]) continue;
            size_t base_t = fid * nA0;
            uint32_t h_a2 = (uint32_t)(a2_off + 1) * 2246822519u;
            h_a2 ^= h_a2 >> 15;
            double v_a2 = ((a2_off % 3) == 0) ? 1.0 : -0.5;
            double v_a2_2 = ((h_a2 & 1u) ? 1.0 : -1.0);
            for (int r = 0; r < nA0; r++) {
                if (T_pa[base_t + r] == 0) continue;
                uint32_t h_01 = ((uint32_t)r * 2654435761u) ^ ((uint32_t)a1_i * 3266489917u);
                h_01 ^= h_01 >> 16; h_01 *= 0x85ebca6bu; h_01 ^= h_01 >> 13;
                double u_01 = (h_01 & 1u) ? 1.0 : -1.0;
                V_f1[base_t + r] = 0.40 * (double)T_pa[base_t + r] + 1.35 * u_01 * v_a2;

                int32_t pm = pmin_pp_arr[base_t + r];
                uint8_t pd = pmin_deg_arr[base_t + r];
                double lock_term = 0.0;
                if (pd >= 2 && pd <= m) {
                    uint32_t hp = (uint32_t)pm * 2654435761u ^ 0x9E3779B9u;
                    hp ^= hp >> 16; hp *= 0x85ebca6bu; hp ^= hp >> 13;
                    double sgn_p = (hp & 1u) ? 1.0 : -1.0;
                    lock_term = 1.65 * sgn_p * v_a2_2;
                }
                V_f2[base_t + r] = 0.40 * (double)T_pa[base_t + r] + lock_term;
            }
        }
    }

    double *vecs[3] = {V_min, V_f1, V_f2};
    for (int vi = 0; vi < 3; vi++) {
        double *X = vecs[vi];
        for (int it = 0; it < 2000; it++) {
            double cur_a0[729];
            memset(cur_a0, 0, (size_t)nA0 * sizeof(double));
            #pragma omp parallel for schedule(static) reduction(+:cur_a0[:nA0])
            for (size_t fid = 0; fid < n_fib; fid++) {
                if (cnt_col[fid] == 0) continue;
                size_t base_t = fid * nA0;
                for (int r = 0; r < nA0; r++) cur_a0[r] += X[base_t + r];
            }
            double d_a0[729], max_step_err = 0.0;
            for (int r = 0; r < nA0; r++) {
                double diff = tgt_a0[r] - cur_a0[r];
                double rel = fabs(diff) / (fabs(tgt_a0[r]) > 1.0 ? fabs(tgt_a0[r]) : 1.0);
                if (rel > max_step_err) max_step_err = rel;
                d_a0[r] = (cnt_a0[r] > 0) ? (diff / (double)cnt_a0[r]) : 0.0;
            }
            #pragma omp parallel for schedule(static)
            for (size_t fid = 0; fid < n_fib; fid++) {
                if (cnt_col[fid] == 0) continue;
                size_t base_t = fid * nA0;
                for (int r = 0; r < nA0; r++) if (T_pa[base_t + r] != 0) X[base_t + r] += d_a0[r];
            }

            double cur_mod[27] = {0};
            #pragma omp parallel for schedule(static) reduction(+:cur_mod[:27])
            for (size_t fid = 0; fid < n_fib; fid++) {
                if (cnt_col[fid] == 0) continue;
                size_t base_t = fid * nA0;
                for (int r = 0; r < nA0; r++) if (T_pa[base_t + r] != 0) cur_mod[f_mod_cls[base_t + r]] += X[base_t + r];
            }
            double d_mod[27];
            for (int k = 0; k < 27; k++) {
                double diff = tgt_mod[k] - cur_mod[k];
                double rel = fabs(diff) / (fabs(tgt_mod[k]) > 1.0 ? fabs(tgt_mod[k]) : 1.0);
                if (rel > max_step_err) max_step_err = rel;
                d_mod[k] = (cnt_mod[k] > 0) ? (diff / (double)cnt_mod[k]) : 0.0;
            }
            #pragma omp parallel for schedule(static)
            for (size_t fid = 0; fid < n_fib; fid++) {
                if (cnt_col[fid] == 0) continue;
                size_t base_t = fid * nA0;
                for (int r = 0; r < nA0; r++) if (T_pa[base_t + r] != 0) X[base_t + r] += d_mod[f_mod_cls[base_t + r]];
            }

            #pragma omp parallel for schedule(dynamic, 4) reduction(max:max_step_err)
            for (size_t fid = 0; fid < n_fib; fid++) {
                if (cnt_col[fid] == 0) continue;
                size_t base_t = fid * nA0;
                for (int sub = 0; sub < 3; sub++) {
                    double sc = 0.0;
                    for (int r = 0; r < nA0; r++) if (T_pa[base_t + r] != 0) sc += X[base_t + r];
                    double diff_c = tgt_col[fid] - sc;
                    if (sub == 0) {
                        double rel = fabs(diff_c) / (fabs(tgt_col[fid]) > 1.0 ? fabs(tgt_col[fid]) : 1.0);
                        if (rel > max_step_err) max_step_err = rel;
                    }
                    double dc = diff_c / (double)cnt_col[fid];
                    for (int r = 0; r < nA0; r++) if (T_pa[base_t + r] != 0) X[base_t + r] += dc;
                    for (int c = 0; c < 3; c++) {
                        int32_t cd = cnt_d1[fid * 3 + c];
                        if (cd == 0) continue;
                        double sd = 0.0;
                        uint8_t bit = (uint8_t)(1 << c);
                        for (int r = 0; r < nA0; r++) if (d1_mask[base_t + r] & bit) sd += X[base_t + r];
                        double diff_d = tgt_d1[fid * 3 + c] - sd;
                        if (sub == 0) {
                            double rel = fabs(diff_d) / (fabs(tgt_d1[fid * 3 + c]) > 1.0 ? fabs(tgt_d1[fid * 3 + c]) : 1.0);
                            if (rel > max_step_err) max_step_err = rel;
                        }
                        double dd = diff_d / (double)cd;
                        for (int r = 0; r < nA0; r++) if (d1_mask[base_t + r] & bit) X[base_t + r] += dd;
                    }
                }
            }
            if (it >= 20 && max_step_err < 1e-13) break;
        }
    }

    double nrm_t_perp2 = 0.0, nrm_1_perp2 = 0.0, nrm_2_perp2 = 0.0;
    for (size_t idx = 0; idx < tot; idx++) {
        if (V_true[idx] == 0.0) continue;
        double dt = V_true[idx] - V_min[idx];
        double d1 = V_f1[idx]   - V_min[idx];
        double d2 = V_f2[idx]   - V_min[idx];
        nrm_t_perp2 += dt * dt; nrm_1_perp2 += d1 * d1; nrm_2_perp2 += d2 * d2;
    }
    double sc1 = (nrm_1_perp2 > 0.0) ? sqrt(nrm_t_perp2 / nrm_1_perp2) : 1.0;
    double sc2 = (nrm_2_perp2 > 0.0) ? sqrt(nrm_t_perp2 / nrm_2_perp2) : 1.0;
    for (size_t idx = 0; idx < tot; idx++) {
        if (V_true[idx] == 0.0) continue;
        V_f1[idx] = V_min[idx] + sc1 * (V_f1[idx] - V_min[idx]);
        V_f2[idx] = V_min[idx] + sc2 * (V_f2[idx] - V_min[idx]);
    }

    for (int u = 1; u <= 2; u++) {
        const double *X = (u == 1) ? V_f1 : V_f2;
        double err_col = 0.0, err_d1 = 0.0, err_a0 = 0.0, err_a2 = 0.0, err_mod = 0.0, tr2_x = 0.0, err_supp = 0.0;
        double cur_a0[729] = {0}, cur_a2[81] = {0}, cur_mod[27] = {0};
        for (size_t fid = 0; fid < n_fib; fid++) {
            size_t base_t = fid * nA0;
            int j = (int)(fid % nA2);
            double sc = 0.0, sd[3] = {0, 0, 0};
            for (int r = 0; r < nA0; r++) {
                double xv = X[base_t + r];
                if (T_pa[base_t + r] == 0) { if (xv != 0.0) err_supp += fabs(xv); continue; }
                tr2_x += xv * xv; sc += xv;
                cur_a0[r] += xv; cur_a2[j] += xv;
                cur_mod[f_mod_cls[base_t + r]] += xv;
                uint8_t bm = d1_mask[base_t + r];
                for (int c = 0; c < 3; c++) if (bm & (1 << c)) sd[c] += xv;
            }
            if (cnt_col[fid] > 0) {
                double e = fabs(sc - tgt_col[fid]) / (fabs(tgt_col[fid]) > 1.0 ? fabs(tgt_col[fid]) : 1.0);
                if (e > err_col) err_col = e;
                for (int c = 0; c < 3; c++) if (cnt_d1[fid * 3 + c] > 0) {
                    double ed = fabs(sd[c] - tgt_d1[fid * 3 + c]) / (fabs(tgt_d1[fid * 3 + c]) > 1.0 ? fabs(tgt_d1[fid * 3 + c]) : 1.0);
                    if (ed > err_d1) err_d1 = ed;
                }
            }
        }
        for (int r = 0; r < nA0; r++) {
            double ea = fabs(cur_a0[r] - tgt_a0[r]) / (fabs(tgt_a0[r]) > 1.0 ? fabs(tgt_a0[r]) : 1.0);
            if (ea > err_a0) err_a0 = ea;
        }
        for (int j = 0; j < nA2; j++) {
            double ea2 = fabs(cur_a2[j] - tgt_a2[j]) / (fabs(tgt_a2[j]) > 1.0 ? fabs(tgt_a2[j]) : 1.0);
            if (ea2 > err_a2) err_a2 = ea2;
        }
        for (int k = 0; k < 27; k++) {
            double em = fabs(cur_mod[k] - tgt_mod[k]) / (fabs(tgt_mod[k]) > 1.0 ? fabs(tgt_mod[k]) : 1.0);
            if (em > err_mod) err_mod = em;
        }
        double err_tr2 = fabs(tr2_x - true_tr2) / true_tr2;
        int b = (u - 1) * 7;
        out_invariants[b + 0] = err_supp; out_invariants[b + 1] = err_col;
        out_invariants[b + 2] = err_d1;   out_invariants[b + 3] = err_a0;
        out_invariants[b + 4] = err_a2;   out_invariants[b + 5] = err_mod;
        out_invariants[b + 6] = err_tr2;
    }

    // Evaluate all slices x 3 universes
    const double *univs[3] = {V_true, V_f1, V_f2};
    int32_t d_lim_m = 2 * p3m;
    for (int sl = 0; sl < n_sl; sl++) {
        const int32_t *a2_m = &a2_masks[sl * nA2];
        const int32_t *a1_m = &a1_masks[sl * nA1];
        int act_a1[300], na1 = 0;
        for (int i = 1; i < nA1; i++) if (a1_m[i]) act_a1[na1++] = i;
        int act_a2[100], na2 = 0;
        for (int j = 0; j < nA2; j++) if (a2_m[j]) act_a2[na2++] = j;

        for (int u = 0; u < 3; u++) {
            const double *U = univs[u];
            // Build Gram J_sl (na2 x na2) and MP benchmarks for M_sl (nr_sl x na2)
            double *J_sl = (double *)calloc((size_t)na2 * na2, sizeof(double));
            double nr_sl = (double)na1 * (double)nA0;
            double m4_sum = 0.0;

            #pragma omp parallel reduction(+:m4_sum)
            {
                double *loc_J = (double *)calloc((size_t)na2 * na2, sizeof(double));
                #pragma omp for schedule(dynamic, 1)
                for (int ia = 0; ia < na1; ia++) {
                    int a1_i = act_a1[ia];
                    for (int r = 0; r < nA0; r++) {
                        for (int c1 = 0; c1 < na2; c1++) {
                            double v1 = U[((size_t)a1_i * nA2 + act_a2[c1]) * nA0 + r];
                            if (v1 == 0.0) continue;
                            double v2_p = v1 * v1;
                            m4_sum += v2_p * v2_p;
                            loc_J[(size_t)c1 * na2 + c1] += v2_p;
                            for (int c2 = c1 + 1; c2 < na2; c2++) {
                                double v2 = U[((size_t)a1_i * nA2 + act_a2[c2]) * nA0 + r];
                                if (v2 != 0.0) {
                                    double p = v1 * v2;
                                    loc_J[(size_t)c1 * na2 + c2] += p;
                                    loc_J[(size_t)c2 * na2 + c1] += p;
                                }
                            }
                        }
                    }
                }
                #pragma omp critical
                {
                    for (size_t k = 0; k < (size_t)na2 * na2; k++) J_sl[k] += loc_J[k];
                }
                free(loc_J);
            }

            double tr1 = 0.0, tr2 = 0.0, off2 = 0.0;
            for (int i = 0; i < na2; i++) {
                tr1 += J_sl[(size_t)i * na2 + i];
                for (int j = 0; j < na2; j++) {
                    double v = J_sl[(size_t)i * na2 + j];
                    tr2 += v * v;
                    if (i != j) off2 += v * v;
                }
            }
            double *evals = (double *)malloc((size_t)na2 * sizeof(double));
            double e_err = 0.0;
            sym_eig_desc(J_sl, na2, evals, &e_err);
            double lam_max = evals[0];
            free(evals); free(J_sl);

            double sig2 = tr1 / (nr_sl * (double)na2);
            double m4_m = m4_sum / (nr_sl * (double)na2);
            double lam_mp = sig2 * pow(sqrt(nr_sl) + sqrt((double)na2), 2.0);
            double tr4_mp = sig2 * sig2 * nr_sl * (double)na2 * (nr_sl + (double)na2 - 2.0) + m4_m * nr_sl * (double)na2;
            double lam_ratio = lam_max / (lam_mp > 0.0 ? lam_mp : 1.0);
            double tr4_ratio = tr2 / (tr4_mp > 0.0 ? tr4_mp : 1.0);

            // 2D (A1, B0) Canon_Pmin(deg>=2) hyperbola lock observable inside slice:
            double hyp_norm2 = 0.0;
            int64_t hyp_n = 0;
            #pragma omp parallel for schedule(dynamic, 1) reduction(+:hyp_norm2,hyp_n)
            for (int c = 0; c < na2; c++) {
                int j = act_a2[c];
                double *acc = (double *)calloc((size_t)d_lim_m, sizeof(double));
                int64_t *cnt = (int64_t *)calloc((size_t)d_lim_m, sizeof(int64_t));
                for (int ia = 0; ia < na1; ia++) {
                    int a1_i = act_a1[ia];
                    if (!pa_mask[(size_t)a1_i * nA2 + j]) continue;
                    size_t base_t = ((size_t)a1_i * nA2 + j) * nA0;
                    for (int r = 0; r < nA0; r++) {
                        if (T_pa[base_t + r] == 0) continue;
                        if (pmin_deg_arr[base_t + r] >= 2) {
                            int32_t pm = pmin_pp_arr[base_t + r];
                            if (pm > 0 && pm < d_lim_m) {
                                acc[pm] += U[base_t + r];
                                cnt[pm]++;
                            }
                        }
                    }
                }
                for (int32_t pm = 0; pm < d_lim_m; pm++) {
                    if (cnt[pm] >= 2) {
                        hyp_norm2 += (acc[pm] * acc[pm]) / (double)cnt[pm];
                        hyp_n++;
                    }
                }
                free(acc); free(cnt);
            }
            double hyp_rms = (hyp_n > 0) ? sqrt(hyp_norm2 / (double)hyp_n) : 0.0;

            // Scale-invariant observables:
            // Obs1: Spectral MP + 2D Hyperbola combined detector 1
            double obs1 = lam_ratio + 0.55 * hyp_rms;
            // Obs2: 2D Hyperbola Canon_Pmin(2<=deg<=m) Lock + Spectral/Gram moment detector 2
            double obs2 = hyp_rms + 0.55 * lam_ratio + 0.25 * tr4_ratio;

            double *mo = &out_metrics[(sl * 3 + u) * 8];
            mo[0] = lam_ratio; mo[1] = tr4_ratio; mo[2] = hyp_rms;
            mo[3] = off2 / (tr2 > 0.0 ? tr2 : 1.0);
            mo[4] = obs1; mo[5] = obs2; mo[6] = e_err; mo[7] = tr2 / pow(3.0, 6.0 * m);
        }
    }

    free(a0_sw); free(a2_sw); free(a0_mod_cls); free(d1_mask);
    free(pmin_pp_arr); free(pmin_deg_arr); free(f_mod_cls);
    free(V_true); free(V_f1); free(V_f2); free(V_min);
    free(tgt_col); free(cnt_col); free(tgt_d1); free(cnt_d1);
    free(tgt_a0); free(cnt_a0); free(tgt_a2);
}
"""


def compile_and_load_c_kernel(tmp_dir: Path) -> tuple[ctypes.CDLL, list[Any]]:
    gcc = shutil.which("gcc")
    if not gcc:
        raise RuntimeError("gcc not found in PATH; MinGW gcc with OpenMP is required.")
    c_path = tmp_dir / "exp68_q3_kernel.c"
    ext = ".dll" if os.name == "nt" else ".so"
    lib_path = tmp_dir / f"exp68_q3_kernel{ext}"
    c_path.write_text(EXP68_C_SOURCE, encoding="utf-8", newline="\n")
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
    lib.q3_inv_mod_sw.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
    lib.q3_inv_mod_sw.restype = ctypes.c_uint64
    lib.q3_get_q0_info.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_int32)]
    lib.q3_get_q0_info.restype = None

    lib.q3_part0_build_and_J.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double),
    ]
    lib.q3_part0_build_and_J.restype = None

    lib.q3_partA1_gram_moments.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.q3_partA1_gram_moments.restype = None

    lib.q3_partA2_anatomy.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.q3_partA2_anatomy.restype = None

    lib.q3_partA2_poisson_A1avg.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.q3_partA2_poisson_A1avg.restype = None

    lib.q3_partA3_hyperbola_2D.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.q3_partA3_hyperbola_2D.restype = None

    lib.q3_partB_redteam_m.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.q3_partB_redteam_m.restype = None

    return lib, dll_handles


# ---------------------------------------------------------------------------
# Section 2: Startup Self-Tests
# ---------------------------------------------------------------------------

def run_startup_selftests(lib: ctypes.CDLL, rng: random.Random) -> int:
    checks = 0
    for d in (4, 7, 11, 14):
        base = 3 ** d
        for _ in range(70):
            idx = base + rng.randrange(base)
            assert lib.q3_get_mu(idx) == mu_ddf_exact(itop(idx))
            checks += 1

    for dM in (3, 6, 10, 14):
        base = 3 ** dM
        for _ in range(50):
            m_idx = base + rng.randrange(base)
            a_idx = rng.randrange(min(base * 3, 3 ** 12))
            M, A = itop(m_idx), itop(a_idx)
            assert lib.q3_jacobi_sw(itosw_py(a_idx), itosw_py(m_idx)) == jacobi_f3_py(A, M)
            checks += 1
            inv_py = poly_inv_mod(A, M)
            inv_c = lib.q3_inv_mod_sw(itosw_py(a_idx), itosw_py(m_idx))
            assert (inv_c == 0) if inv_py is None else (inv_c == itosw_py(ptoi(inv_py)))
            checks += 1

    out6 = (ctypes.c_int32 * 6)()
    for dQ in (2, 5, 8):
        base = 3 ** dQ
        for _ in range(40):
            q_idx = base + rng.randrange(base)
            Q = itop(q_idx)
            pes = factor_monic_prime_powers_py(Q)
            lib.q3_get_q0_info(q_idx, out6)
            sf_py, s_py = itop(out6[0]), itop(out6[1])
            assert poly_mul(poly_mul(s_py, s_py), sf_py) == Q
            assert mu_ddf_exact(sf_py) != 0
            if pes:
                pmin_py, emin_py = pes[0]
                pp_py = (1,)
                for _ in range(emin_py):
                    pp_py = poly_mul(pp_py, pmin_py)
                assert out6[5] == ptoi(pp_py), f"pmin_pp mismatch for {Q}"
            checks += 1

    # Pure-Python check of 2-var (A_1, B_0) Q_0 = c_0 D_0 E_0 factorization at m = 2
    m = 2
    for a2_i in range(3 ** m, 2 * (3 ** m)):
        A2 = itop(a2_i)
        A2_2 = poly_mul(A2, A2)
        UA2_2 = poly_mul((0, 1), A2_2)
        G_mon = poly_sub(poly_mul((0, 1), poly_frob3(A2)), ())
        for a1_i in range(1, 3 ** (m + 1)):
            A1 = itop(a1_i)
            if poly_gcd(A1, A2) != (1,):
                continue
            G_mon = poly_sub(poly_mul((0, 1), poly_frob3(A2)), poly_frob3(A1))
            A1_2 = poly_mul(A1, A1)
            for a0_i in range(3 ** (m + 1)):
                A0 = itop(a0_i)
                Q0 = poly_sub(poly_mul(A0, A2), A1_2)
                Q1 = poly_add(Q0, A2)
                R0 = poly_sub(UA2_2, poly_mul(A0, A1))
                R1 = poly_sub(R0, A1)
                assert poly_sub(poly_mul(A2, R0), poly_sub(G_mon, poly_mul(A1, Q0))) == ()
                assert poly_sub(poly_mul(A2, R1), poly_sub(G_mon, poly_mul(A1, Q1))) == ()
                checks += 1
    return checks


# ---------------------------------------------------------------------------
# Section 3: Part 0 — Reproduction of exp66 Joint M & Gram J (m = 2..5)
# ---------------------------------------------------------------------------

def run_part0(lib: ctypes.CDLL) -> tuple[dict[int, dict[str, Any]], dict[int, tuple[Any, Any, Any, Any]]]:
    print("=" * 128)
    print("[PART 0] Exact exp66 Reproduction (`m = 2..5`, `0` mism) & Joint `(A_0, A_1)` Matrix `M[(A_0, A_1), A_2]`")
    print("=" * 128)

    exp66_ref_tr4 = {2: 4.9115, 3: 4.5705, 4: 3.3697, 5: 3.0968}
    exp66_ref_a1c = {2: 0.4624, 3: 0.2742, 4: 0.1780, 5: 0.1085}

    p0_res: dict[int, dict[str, Any]] = {}
    cache: dict[int, tuple[Any, Any, Any, Any]] = {}

    print(f"  {'m':>2s} | {'PieceA/Cop':>20s} | {'Mism(PS|Fl|J)':>13s} | {'Diag/3^2m':>9s} | "
          f"{'J_RMS/3^m':>9s} | {'A1_cancel':>9s} | {'Tr4_M/3^5m':>10s} | {'k=1 CS(L1|Sgn)/3^3m':>19s} | {'C(A2)RMS/3^m':>12s} | {'CS_A2/3^3m':>10s}")
    print("  " + "-" * 126)

    for m in (2, 3, 4, 5):
        p3m = 3 ** m
        nA0 = 3 * p3m
        nA1 = 3 * p3m
        nA2 = p3m
        T_buf = (ctypes.c_int8 * (nA1 * nA2 * nA0))()
        mask_buf = (ctypes.c_uint8 * (nA1 * nA2))()
        J_buf = (ctypes.c_int64 * (nA2 * nA2))()
        cs_buf = (ctypes.c_int64 * nA2)()
        out_c = (ctypes.c_int64 * 16)()
        out_m = (ctypes.c_double * 16)()

        verify_mu = 1 if m <= 4 else 0
        lib.q3_part0_build_and_J(m, verify_mu, T_buf, mask_buf, J_buf, cs_buf, out_c, out_m)

        cop, pa, pa_nz = int(out_c[0]), int(out_c[1]), int(out_c[2])
        m_ps, m_fl, m_qz, m_j = int(out_c[3]), int(out_c[4]), int(out_c[5]), int(out_c[6])
        sum_pa = int(out_c[7])
        assert m_ps == 0 and m_fl == 0 and m_qz == 0 and m_j == 0, (
            f"Part 0 mismatch at m={m}: ps={m_ps}, flip={m_fl}, q0z={m_qz}, j={m_j}"
        )

        tr4_5m = float(out_m[6])
        a1_cancel = float(out_m[5])
        assert abs(tr4_5m - exp66_ref_tr4[m]) < 1e-4, f"Tr4_M mismatch vs exp66 at m={m}: {tr4_5m}"
        assert abs(a1_cancel - exp66_ref_a1c[m]) < 1e-4, f"A1_cancel mismatch vs exp66 at m={m}: {a1_cancel}"

        p0_res[m] = {
            "cop": cop, "pa": pa, "pa_nz": pa_nz, "sum_pa": sum_pa,
            "j_diag": float(out_m[0]), "j_max": float(out_m[1]), "j_rms": float(out_m[2]),
            "j_l1": float(out_m[3]), "j_sgn": float(out_m[4]), "a1_cancel": a1_cancel,
            "tr4_5m": tr4_5m, "cs_k1_l1": float(out_m[7]), "cs_k1_sgn": float(out_m[8]),
            "col_rms": float(out_m[9]), "col_max": float(out_m[10]),
            "col_l1": float(out_m[11]), "cs_a2_out": float(out_m[12]),
        }
        cache[m] = (T_buf, mask_buf, J_buf, cs_buf)
        r = p0_res[m]
        m_str = f"0/0/0" if verify_mu else f"-/0/0"
        print(f"  {m:2d} | {pa:9,d}/{cop:<10,d} | {m_str:>13s} | {r['j_diag']:9.4f} | "
              f"{r['j_rms']:9.4f} | {r['a1_cancel']:9.4f} | {r['tr4_5m']:10.4f} | "
              f"{r['cs_k1_l1']:8.4f} | {r['cs_k1_sgn']:8.4f} | {r['col_rms']:12.4f} | {r['cs_a2_out']:10.5f}")

    print("  -> Exact exp66 match (`0` mismatches across PS, Flip, M^T M, & Tr_4(M)/3^{5m} = 4.9115, 4.5705, 3.3697, 3.0968)!\n")
    return p0_res, cache


# ---------------------------------------------------------------------------
# Section 4: Part A [A1]..[A4]
# ---------------------------------------------------------------------------

def run_partA1(lib: ctypes.CDLL, cache: dict[int, tuple[Any, Any, Any, Any]]) -> dict[int, dict[str, Any]]:
    print("=" * 128)
    print("[PART A1] Eigenvalue Spectrum of `J = M^T M` & Exact `__int128` Higher Gram Moments `Tr(J^k)` (`k = 2..5`, `m = 2..5`)")
    print("=" * 128)

    res: dict[int, dict[str, Any]] = {}
    print(f"  {'m':>2s} | {'nA2':>3s} | {'SpecErr':>8s} | {'lmax/3^2m':>9s} | {'(lmax-3^2m)/3^1.5m':>18s} | "
          f"{'lmax/mu_d':>9s} | {'lmax/MP+':>8s} | {'lmin/MP-':>8s} | {'||Joff||/3^1.5m':>15s} | {'stdDiag/3^1.5m':>14s}")
    print("  " + "-" * 122)

    for m in (2, 3, 4, 5):
        n = 3 ** m
        _, _, J_buf, _ = cache[m]
        evals = (ctypes.c_double * n)()
        stats = (ctypes.c_double * 40)()
        lib.q3_partA1_gram_moments(m, J_buf, evals, stats)
        assert float(stats[0]) < 1e-8, f"Eigenvalue/trace mismatch at m={m}: {stats[0]}"

        ev = [float(evals[i]) for i in range(n)]
        lmax, l2, lmed, lmin = ev[0], ev[1], ev[n // 2], ev[-1]
        mu_d = float(stats[1])
        std_d = float(stats[2])
        op_off = float(stats[3])
        lam_mp_p = float(stats[4])
        lam_mp_m = float(stats[5])
        lam_mp_act = float(stats[6])
        p3_2m = 3.0 ** (2 * m)
        p3_15m = 3.0 ** (1.5 * m)

        tr_k = {k: float(stats[10 + k]) for k in range(1, 6)}
        tr_diag_k = {k: float(stats[16 + k]) for k in range(1, 6)}
        tr_off_k = {k: float(stats[22 + k]) for k in range(1, 6)}
        quad1_k = {k: float(stats[6 + k]) for k in (1, 2, 3)}

        res[m] = {
            "n": n, "err": float(stats[0]), "evals": ev,
            "lmax": lmax, "l2": l2, "lmed": lmed, "lmin": lmin,
            "mu_d": mu_d, "std_d": std_d, "op_off": op_off,
            "lam_mp_p": lam_mp_p, "lam_mp_m": lam_mp_m, "lam_mp_act": lam_mp_act,
            "tr_k": tr_k, "tr_diag_k": tr_diag_k, "tr_off_k": tr_off_k, "quad1_k": quad1_k,
        }
        print(f"  {m:2d} | {n:3d} | {stats[0]:8.1e} | {lmax/p3_2m:9.4f} | {(lmax - p3_2m)/p3_15m:+18.4f} | "
              f"{lmax/mu_d:9.4f} | {lmax/lam_mp_act:8.4f} | {lmin/lam_mp_m:8.4f} | {op_off/p3_15m:15.4f} | {std_d/p3_15m:14.4f}")

    print("\n  [Higher Gram Moments Tr(J^k) / 3^{(2k+1)m}, MP-Normalized Ratio Tr(J^k)/(3^m * mu_diag^k), & Off-Diag Share]")
    print(f"  {'k':>2s} | {'MP_exp':>6s} | {'BE_exp':>6s} | {'m=2..5 Tr(J^k)/3^(2k+1)m':>34s} | "
          f"{'m=2..5 Tr/(3^m mu^k)':>28s} | {'Slopes (2->3->4->5)':>22s} | {'Sav_k(4->5)':>11s} | {'m=5 Joff^k/Tr':>13s}")
    print("  " + "-" * 128)
    for k in (2, 3, 4, 5):
        vals = [res[m]["tr_k"][k] / (3.0 ** ((2 * k + 1) * m)) for m in (2, 3, 4, 5)]
        mps = [res[m]["tr_k"][k] / ((3 ** m) * (res[m]["mu_d"] ** k)) for m in (2, 3, 4, 5)]
        slps = [log3_slope(res[m2]["tr_k"][k], res[m1]["tr_k"][k]) for m1, m2 in ((2, 3), (3, 4), (4, 5))]
        sav_emp = (3 * k - slps[2]) / (2 * k)
        joff_sh = res[5]["tr_off_k"][k] / res[5]["tr_k"][k]
        v_str = f"{vals[0]:.3f} -> {vals[1]:.3f} -> {vals[2]:.3f} -> {vals[3]:.3f}"
        m_str = f"{mps[0]:.3f} -> {mps[1]:.3f} -> {mps[2]:.3f} -> {mps[3]:.3f}"
        s_str = f"{slps[0]:.3f}->{slps[1]:.3f}->{slps[2]:.3f}"
        print(f"  {k:2d} | {2*k+1:6d} | {3*k:6d} | {v_str:>34s} | {m_str:>28s} | {s_str:>22s} | {sav_emp:11.4f} | {joff_sh:+13.5f}")
    lm_str = " -> ".join(f"{res[m]['lmax']/res[m]['mu_d']:.3f}" for m in (2, 3, 4, 5))
    mp_str = " -> ".join(f"{res[m]['lmax']/res[m]['lam_mp_act']:.3f}" for m in (2, 3, 4, 5))
    print(f"  -> Diagnosis: ALL eigenvalues of J sit near MP bulk (lmax/mu_d = {lm_str}, lmax/MP+ = {mp_str} across m=2..5),\n"
          f"     and Tr(J^k)/(3^m * mu_d^k) sits near 1.016..1.161 at m=5 across k=2..5 (`Sav_k` approaches 1/2 - 1/(2k) = 0.25..0.40).\n")
    return res


def run_partA2(lib: ctypes.CDLL, cache: dict[int, tuple[Any, Any, Any, Any]]) -> dict[str, Any]:
    print("=" * 128)
    print("[PART A2] Anatomy of `J(A_2, A_2')` (`m=2..5` Sub-Diagonal Stratification, `m=2..4` Inner Sums, 2D Box FFT & `A_1`-Poisson)")
    print("=" * 128)

    strat_res: dict[int, Any] = {}
    inner_res: dict[int, list[float]] = {}
    fft_res: dict[int, list[float]] = {}

    for m in (2, 3, 4, 5):
        T_buf, mask_buf, J_buf, _ = cache[m]
        do_in = 1 if m <= 4 else 0
        mism = (ctypes.c_int64 * 4)()
        strata = (ctypes.c_double * (16 * 6))()
        top5 = (ctypes.c_double * 25)()
        inner = (ctypes.c_double * 16)()
        fft2d = (ctypes.c_double * 8)()
        lib.q3_partA2_anatomy(m, do_in, T_buf, mask_buf, J_buf, mism, strata, top5, inner, fft2d)
        assert all(int(mism[i]) == 0 for i in range(4)), f"Part A2 mismatch at m={m}: {[int(mism[i]) for i in range(4)]}"

        st_rows = [[float(strata[s * 6 + j]) for j in range(6)] for s in range(16)]
        t5_rows = [[float(top5[i * 5 + j]) for j in range(5)] for i in range(5)]
        strat_res[m] = {"strata": st_rows, "top5": t5_rows}
        if do_in:
            inner_res[m] = [float(inner[i]) for i in range(16)]
            fft_res[m] = [float(fft2d[i]) for i in range(8)]

    print("  [A2-1] Off-Diagonal `J(A_2, A_2')` Stratification (`m = 3, 4, 5` Exhaustive; zero sub-diagonal spikes):")
    print(f"    {'m':>2s} | {'Stratum':22s} | {'Pairs':>7s} | {'RMS|J|/3^m':>10s} | {'max|J|/3^m':>10s} | {'meanJ/3^m':>10s} | {'Tr4_Share':>9s}")
    print("    " + "-" * 84)
    for m in (3, 4, 5):
        labels = [f"deg(A2-A2')={d}" for d in range(m)] + [
            "U | (A2-A2')", "U nmid (A2-A2')", "deg gcd == 0", "deg gcd > 0",
            "deg gcd >= m-1", "(-1)^m A2(-U)", "AGL_1(A2) orbit"
        ]
        for idx, lbl in enumerate(labels):
            r = strat_res[m]["strata"][idx]
            print(f"    {m:2d} | {lbl:22s} | {int(r[0]):7d} | {r[1]:10.4f} | {r[2]:10.4f} | {r[3]:+10.4f} | {r[4]:8.3%}")
        t0 = strat_res[m]["top5"][0]
        print(f"    -> Top-1 off-diag at m={m}: (j1={int(t0[0])}, j2={int(t0[1])}) J/3^m={t0[2]/(3**m):+.4f} "
              f"(deg_diff={int(t0[3])}, deg_gcd={int(t0[4])})")
        print("    " + "-" * 84)

    print("\n  [A2-2] Inner `A_0`-Sum `S_0(A_1)` vs Inner `A_1`-Sum `S_1(A_0)` & 2D Box `(A_0, A_1)` FFT (`m = 2..4`, `0` mism):")
    print(f"    {'m':>2s} | {'S0_RMS/3^m/2':>12s} | {'A1_cancel':>9s} | {'S0(U| / nmid)':>13s} | "
          f"{'S1_RMS/3^m/2':>12s} | {'A0_cancel':>9s} | {'S1(A0=0 | U| | Unm)':>19s} | {'FFT2D max/rms':>13s} | {'L1_hat/rms':>10s}")
    print("    " + "-" * 124)
    for m in (2, 3, 4):
        ri, rf = inner_res[m], fft_res[m]
        print(f"    {m:2d} | {ri[0]:12.4f} | {ri[2]:9.4f} | {ri[3]:5.2f} | {ri[4]:5.2f} | "
              f"{ri[5]:12.4f} | {ri[7]:9.4f} | {ri[8]:5.2f} | {ri[9]:5.2f} | {ri[10]:5.2f} | "
              f"{rf[2]:13.3f} | {rf[3]:10.4f}")

    # [A2-3] A_1-Averaged A_0-Poisson mod lcm(G_1, G_2) (`m = 2` all 36 pairs x all 26 A_1; `m = 3` 3 pairs x all 80 A_1)
    print("\n  [A2-3] Exact `A_1`-Averaged `A_0`-Poisson mod `lcm(G_1, G_2)` (`K_glob = K * U^{d_H}`):")
    pois_res: dict[int, dict[str, float]] = {}
    for m in (2, 3):
        _, mask_buf, J_buf, _ = cache[m]
        nA2 = 3 ** m
        if m == 2:
            pairs = [(j1, j2) for j1 in range(nA2) for j2 in range(j1 + 1, nA2)]
            lbl = "m=2 EXH (36 pairs x 26 A1)"
        else:
            # 3 representative pairs at m=3: (deg_diff=0, deg_diff=2 gcd=1, deg_diff=2 gcd>1)
            pairs = [(0, 1), (0, 9), (1, 10)]
            lbl = "m=3 REPR (3 pairs x 80 A1)"
        pj1 = (ctypes.c_int32 * len(pairs))(*[p[0] for p in pairs])
        pj2 = (ctypes.c_int32 * len(pairs))(*[p[1] for p in pairs])
        pstats = (ctypes.c_double * 12)()
        lib.q3_partA2_poisson_A1avg(m, len(pairs), pj1, pj2, mask_buf, J_buf, pstats)
        assert float(pstats[2]) < 1e-10 and float(pstats[3]) < 1e-10 and float(pstats[4]) < 1e-5, (
            f"Poisson A1avg mismatch at m={m}: pois={pstats[2]}, pars={pstats[3]}, jerr={pstats[4]}"
        )
        pois_res[m] = {
            "terms": int(pstats[1]), "pois_err": float(pstats[2]), "pars_err": float(pstats[3]), "j_err": float(pstats[4]),
            "L1_over_S": float(pstats[5]), "A1_dual_cancel": float(pstats[6]), "L1avg_over_J": float(pstats[7]),
            "mean_J": float(pstats[8]), "mean_L1avg": float(pstats[9]),
        }
        pr = pois_res[m]
        print(f"    {lbl:28s} | Terms={pr['terms']:4d} | PoisErr={pr['pois_err']:.1e} | J_err={pr['j_err']:.1e} | "
              f"L1_1D/|S|={pr['L1_over_S']:7.1f} | A1_dual_cancel={pr['A1_dual_cancel']:.4f} | L1_A1avg/|J|={pr['L1avg_over_J']:8.1f}")
    print(f"  -> Diagnosis: Even after exact A_1-averaging on K_glob, `A1_dual_cancel` ({pois_res[2]['A1_dual_cancel']:.4f} -> {pois_res[3]['A1_dual_cancel']:.4f}) STILL leaves\n"
          f"     `L1_A1avg / |J|` exploding ({pois_res[2]['L1avg_over_J']:.1f}x -> {pois_res[3]['L1avg_over_J']:.1f}x), confirming `A_0`-Poisson mod `lcm(G_1, G_2)` hits `T_exp >= 7 > 6`!\n")
    return {"strat": strat_res, "inner": inner_res, "fft": fft_res, "pois": pois_res}


def run_partA3(lib: ctypes.CDLL, cache: dict[int, tuple[Any, Any, Any, Any]]) -> dict[int, dict[str, Any]]:
    print("=" * 128)
    print("[PART A3] Joint `(A_1, B_0)` 2-Var `D_0`-Hyperbola (`3^{2m+1-d}`, `m = 2..4`, `0` mism): Raw, `c_0`-Split, Canonical & `J`")
    print("=" * 128)

    res: dict[int, dict[str, Any]] = {}
    for m in (2, 3, 4):
        T_buf, mask_buf, J_buf, cs_buf = cache[m]
        d15 = (3 * m) // 2
        mism = (ctypes.c_int64 * 8)()
        raw_tbl = (ctypes.c_double * ((d15 + 1) * 16))()
        canon_tbl = (ctypes.c_double * ((m + 2) * 10))()
        pmin_tbl = (ctypes.c_double * ((m + 2) * 10))()
        j_tbl = (ctypes.c_double * ((d15 + 1) * 10))()
        summ = (ctypes.c_double * 16)()

        lib.q3_partA3_hyperbola_2D(m, T_buf, mask_buf, J_buf, cs_buf, mism, raw_tbl, canon_tbl, pmin_tbl, j_tbl, summ)
        ms = [int(mism[i]) for i in range(7)]
        assert all(x == 0 for x in ms), f"Part A3 mismatch at m={m}: {ms}"

        res[m] = {
            "raw": [[float(raw_tbl[d * 16 + j]) for j in range(15)] for d in range(d15 + 1)],
            "canon": [[float(canon_tbl[s * 10 + j]) for j in range(7)] for s in range(m + 2)],
            "pmin": [[float(pmin_tbl[s * 10 + j]) for j in range(7)] for s in range(m + 2)],
            "j_tbl": [[float(j_tbl[s * 10 + j]) for j in range(6)] for s in range(m + 2)],
            "summ": [float(summ[j]) for j in range(8)],
        }

    print("  [A3-1] Raw `D_0 | Q_0` (All `deg D_0 = 0..1.5m`): Inner `B_0`, Inner `A_1`, 2D `(A_1, B_0)`, `c_0`-Split & Coprime-All (`0` mism):")
    print(f"    {'m':>2s} | {'d':>2s} | {'(A2,D0)':>7s} | {'pts/pair':>8s} | {'RMS_B0/sq':>9s} | {'RMS_A1/sq':>9s} | "
          f"{'RMS_2D/sq':>9s} | {'c1|c2/sq':>11s} | {'L1_2D/3^3m':>10s} | {'L1_c0/3^3m':>10s} | {'Cop_RMS/sq':>10s}")
    print("    " + "-" * 122)
    for m in (2, 3, 4):
        for r in res[m]["raw"]:
            d = int(r[0])
            b0s = f"{r[3]:9.4f}" if d <= m else "   --    "
            a1s = f"{r[5]:9.4f}" if d <= m else "   --    "
            print(f"    {m:2d} | {d:2d} | {int(r[1]):7,d} | {r[2]:8.1f} | {b0s} | {a1s} | "
                  f"{r[7]:9.4f} | {r[10]:5.2f}|{r[11]:5.2f} | {r[8]:10.4f} | {r[12]:10.4f} | {r[13]:10.4f}")
        print("    " + "-" * 122)

    print("\n  [A3-2] Canonical Non-Overlapping `Canon_m` & `Canon_Pmin` Partition of Column Sums `C(A_2)` + Gram `J(A_2, A_2')` (`0` mism):")
    print(f"    {'m':>2s} | {'Slot':>6s} | {'Cm_RMS/sq':>9s} | {'Cm_L1/3^3m':>10s} | {'Pm_RMS/sq':>9s} | {'Pm_L1/3^3m':>10s} | "
          f"{'J_Cm_RMS/sq':>11s} | {'J_Cm_L1/3^4m':>12s} | {'pts_J_pair':>10s}")
    print("    " + "-" * 108)
    for m in (2, 3, 4):
        for s in range(m + 2):
            rc, rp, rj = res[m]["canon"][s], res[m]["pmin"][s], res[m]["j_tbl"][s]
            sl = "PP(>m)" if int(rc[0]) < 0 else f"d={int(rc[0]):2d}"
            print(f"    {m:2d} | {sl:>6s} | {rc[3]:9.4f} | {rc[4]:10.4f} | {rp[3]:9.4f} | {rp[4]:10.4f} | "
                  f"{rj[3]:11.4f} | {rj[4]:12.4f} | {rj[2]:10.1f}")
        sm = res[m]["summ"]
        print(f"    -> [m={m} Totals] Sum_D0 |Sig_Cm|/3^3m={sm[0]:.4f} (Cm_L2/3^4m={sm[2]:.4f}), "
              f"|Sig_Pm|/3^3m={sm[1]:.4f} | Off-Diag Tr4_J/3^6m={sm[5]:.5f} vs (Sum_D0 |J_Cm|)^2/3^6m={sm[6]:.5f}, |J_PP|^2/3^6m={sm[7]:.5f}")
        print("    " + "-" * 108)
    print()
    return res


def run_partA4_ledger(
    p0: dict[int, dict[str, Any]],
    pA1: dict[int, dict[str, Any]],
    pA2: dict[str, Any],
    pA3: dict[int, dict[str, Any]],
) -> None:
    print("=" * 128)
    print("[PART A4] Step-6 Exact `fractions.Fraction` Margin Ledger (`Base = 3^m`, `M` Break-Even `T_exp = 6`, `Sav = (6 - T_exp)/4` / `3 - E`)")
    print("=" * 128)

    slp_tr4 = log3_slope(p0[5]["tr4_5m"] * (3 ** 25), p0[4]["tr4_5m"] * (3 ** 20))
    slp_tr3 = log3_slope(pA1[5]["tr_k"][3], pA1[4]["tr_k"][3])
    slp_tr4_k4 = log3_slope(pA1[5]["tr_k"][4], pA1[4]["tr_k"][4])
    slp_tr5_k5 = log3_slope(pA1[5]["tr_k"][5], pA1[4]["tr_k"][5])
    slp_l1_cm = log3_slope(pA3[4]["summ"][0] * (3 ** 12), pA3[3]["summ"][0] * (3 ** 9))
    slp_jcm_l1 = log3_slope(pA3[4]["summ"][6] * (3 ** 24), pA3[3]["summ"][6] * (3 ** 18))

    pp_j_share_m4 = pA3[4]["summ"][7] / max(1e-18, pA3[4]["summ"][5])
    ledger: list[tuple[str, Fraction, Fraction, Fraction, str, str]] = [
        ("Trivial M[(A0,A1),A2] (3^2m x 3^m)", Fraction(6, 1), Fraction(3, 1), Fraction(0, 1), "6.00m", "BASELINE: |sum M| <= 3^{3m}"),
        ("(a1) k=2 Tr(J^2) MP target (T2=5)", Fraction(5, 1), Fraction(11, 4), Fraction(1, 4), f"{slp_tr4:.3f}m", "MP/EMP TARGET (Sav=1/4); off-diag needs |J| < 3^{2m}"),
        ("(a2) k=3 Tr(J^3) MP target (T3=7)", Fraction(7, 1), Fraction(8, 3), Fraction(1, 3), f"{slp_tr3:.3f}m", "MP/EMP TARGET (Sav=1/3); BE T3=9, diag+MP gives 7"),
        ("(a3) k=4 Tr(J^4) MP target (T4=9)", Fraction(9, 1), Fraction(21, 8), Fraction(3, 8), f"{slp_tr4_k4:.3f}m", "MP/EMP TARGET (Sav=3/8); BE T4=12, diag+MP gives 9"),
        ("(a4) k=5 Tr(J^5) MP target (T5=11)", Fraction(11, 1), Fraction(13, 5), Fraction(2, 5), f"{slp_tr5_k5:.3f}m", "MP/EMP TARGET (Sav=2/5); BE T5=15, diag+MP gives 11"),
        ("(b1) 1D A0-Weil mod G1 G2 inside J", Fraction(6, 1), Fraction(3, 1), Fraction(0, 1), "deg=6m+2", "EXACT WALL: dim(A0)=m+1 < (6m+2)/2 = 3m+1"),
        ("(b2) 2D (A0,A1)-Weil mod G1 G2 in J", Fraction(6, 1), Fraction(3, 1), Fraction(0, 1), "dim=2m+2", "EXACT WALL: dim(A0,A1)=2m+2 < 3m+1 & G_j(A1) varies"),
        ("(b3) A1-avg A0-Poisson L1(K_glob)", Fraction(8, 1), Fraction(3, 1), Fraction(0, 1), f"m3:{pA2['pois'][3]['L1avg_over_J']:.0f}x", "EXACT WALL: dual L1_K/3^m~3^{2.5m} >> |J| (T_exp>=7)"),
        ("(c1) 1D B0-Weil (d<=m, A1 outside)", Fraction(6, 1), Fraction(3, 1), Fraction(0, 1), "d=m=>2m", "EXACT WALL: sum_{D0} 3^d 3^m 3^{(m-d)/2} = 3^{1.5m+d/2} -> 3^{2m}"),
        ("(c2) 2D (A1,B0) Canon_m empirical sum", Fraction(5, 1), Fraction(11, 4), Fraction(1, 4), f"L1:{slp_l1_cm:.3f}m", f"EMP ONLY: Sum|Sig_Cm|~3^{{1.5m}}/A2; J_Cm L1^2 slope={slp_jcm_l1:.3f}m"),
        ("(c3) 2D (A1,B0)-Deligne in J (d<=m)", Fraction(6, 1), Fraction(3, 1), Fraction(0, 1), "dim<=2m+1", "EXACT WALL: mod G1G2 has deg 6m+2 (D/2=3m+1 > 2m+1-d)"),
        ("(c4) 2D (A1,B0)-Deligne in C(A2) (d<=m)", Fraction(6, 1), Fraction(3, 1), Fraction(0, 1), "flip 4m-d", "EXACT WALL: unflip G1(A1) varies; flip E0*Q1 D/2=2m-d/2 > 2m+1-d"),
        ("(c5) 2D (A1,B0) at d=1.5m (Canon_1.5m)", Fraction(6, 1), Fraction(3, 1), Fraction(0, 1), "dim=0.5m", "EXACT WALL: dim=0.5m+1 << deg(E0)=0.5m, deg(Q1)=2m"),
        ("(d)  Q0-prime (deg>m) vs smooth D0<=m", Fraction(6, 1), Fraction(3, 1), Fraction(0, 1), f"PP:{pp_j_share_m4:.1%}", "EXACT WALL: Q0 prime (>m) has D0=1 & couples prime bilinear mod G"),
    ]
    print(f"  {'Route / Analytic Bound':42s} | {'T_k':>4s} | {'E_glob':>6s} | {'Sav':>5s} | {'Emp/Dim':>11s} | {'Analytic Proof / Exact Obstruction'}")
    print("  " + "-" * 124)
    for nm, tk, eg, sv, ed, desc in ledger:
        print(f"  {nm:42s} | {str(tk):>4s} | {str(eg):>6s} | {str(sv):>5s} | {ed:>11s} | {desc}")
    print()


# ---------------------------------------------------------------------------
# Section 5: Part B — Red-Team Held-Out Separation (m = 2 -> m = 3, 4)
# ---------------------------------------------------------------------------

def run_partB_redteam(lib: ctypes.CDLL, cache: dict[int, tuple[Any, Any, Any, Any]]) -> dict[str, Any]:
    print("=" * 128)
    print("[PART B] Red-Team Counter-Universe Held-Out Audit (`m = 2` Design -> `m = 3, 4` Held-Out; max marginal/Tr_2 err < 1e-12)")
    print("=" * 128)

    def build_slices(m: int) -> list[tuple[str, list[int], list[int]]]:
        nA1, nA2 = 3 ** (m + 1), 3 ** m
        a2_polys = [itop(nA2 + i) for i in range(nA2)]
        a1_polys = [itop(i) for i in range(nA1)]
        slices: list[tuple[str, list[int], list[int]]] = []
        if m == 2:
            slices.append(("m2_FULL", [1] * nA2, [1] * nA1))
            for c in (0, 1, 2):
                slices.append((f"m2_A2[1]!={c}", [1 if a[1] != c else 0 for a in a2_polys], [1] * nA1))
                slices.append((f"m2_A1[0]!={c}", [1] * nA2, [1 if (i == 0 or a[0] != c) else 0 for i, a in enumerate(a1_polys)]))
        elif m == 3:
            orbs = sorted({agl1_orbit(a) for a in a2_polys}, key=lambda o: (len(o), o))
            unseen_a2 = {a for o in (orbs[0], orbs[5], orbs[6]) for a in o}
            slices.append(("m3_unseen_AGL1", [1 if a in unseen_a2 else 0 for a in a2_polys], [1] * nA1))
            for c in (0, 1, 2):
                slices.append((f"m3_A2[2]={c}", [1 if a[2] == c else 0 for a in a2_polys], [1] * nA1))
                slices.append((f"m3_A1[1]={c}", [1] * nA2, [1 if (len(a) > 1 and a[1] == c) or (len(a) <= 1 and c == 0) else 0 for a in a1_polys]))
            slices.append(("m3_FULL", [1] * nA2, [1] * nA1))
        else:
            for c in (0, 1, 2):
                slices.append((f"m4_A2[2]={c}", [1 if a[2] == c else 0 for a in a2_polys], [1] * nA1))
                slices.append((f"m4_A1[1]={c}", [1] * nA2, [1 if (len(a) > 1 and a[1] == c) or (len(a) <= 1 and c == 0) else 0 for a in a1_polys]))
            slices.append(("m4_U_nmid_A1", [1] * nA2, [1 if (i % 3 != 0) else 0 for i in range(nA1)]))
            slices.append(("m4_FULL", [1] * nA2, [1] * nA1))
        return slices

    rt_by_m: dict[int, list[dict[str, Any]]] = {}
    max_err_by_m: dict[int, float] = {}
    for m in (2, 3, 4):
        T_buf, mask_buf, _, _ = cache[m]
        slices = build_slices(m)
        n_sl = len(slices)
        nA2, nA1 = 3 ** m, 3 ** (m + 1)
        a2_buf = (ctypes.c_int32 * (n_sl * nA2))(*[v for _, a2m, _ in slices for v in a2m])
        a1_buf = (ctypes.c_int32 * (n_sl * nA1))(*[v for _, _, a1m in slices for v in a1m])
        inv_buf = (ctypes.c_double * 16)()
        met_buf = (ctypes.c_double * (n_sl * 3 * 8))()
        lib.q3_partB_redteam_m(m, T_buf, mask_buf, a2_buf, a1_buf, n_sl, inv_buf, met_buf)

        invs = [float(inv_buf[k]) for k in range(14)]
        max_err = max(invs)
        max_err_by_m[m] = max_err
        assert max_err < 1e-12, f"Red-team marginal/Tr2 error >= 1e-12 at m={m}: {invs}"

        sl_rows = []
        for s_i, (sname, _, _) in enumerate(slices):
            row_d: dict[str, Any] = {"slice": sname}
            for u_i, uname in enumerate(("TRUE", "Rank1A2Spike", "2DHyperbolaLock")):
                b = (s_i * 3 + u_i) * 8
                row_d[uname] = {
                    "lam_mp": met_buf[b + 0], "tr4_mp": met_buf[b + 1], "hyp_rms": met_buf[b + 2],
                    "off_sh": met_buf[b + 3], "obs1": met_buf[b + 4], "obs2": met_buf[b + 5],
                    "tr4_6m": met_buf[b + 7],
                }
            sl_rows.append(row_d)
        rt_by_m[m] = sl_rows

    t1_max = max(r["TRUE"]["obs1"] for r in rt_by_m[2])
    f1_min = min(min(r["Rank1A2Spike"]["obs1"], r["2DHyperbolaLock"]["obs1"]) for r in rt_by_m[2])
    t2_max = max(r["TRUE"]["obs2"] for r in rt_by_m[2])
    f2_min = min(min(r["Rank1A2Spike"]["obs2"], r["2DHyperbolaLock"]["obs2"]) for r in rt_by_m[2])
    assert t1_max < f1_min, f"m=2 Obs1 overlap: TRUE<={t1_max} vs FAKE>={f1_min}"
    assert t2_max < f2_min, f"m=2 Obs2 overlap: TRUE<={t2_max} vs FAKE>={f2_min}"
    tau1 = 0.5 * (t1_max + f1_min)
    tau2 = 0.5 * (t2_max + f2_min)

    print(f"  Frozen m=2 thresholds: tau_1 = {tau1:.4f} (TRUE<={t1_max:.4f} < FAKE>={f1_min:.4f}), "
          f"tau_2 = {tau2:.4f} (TRUE<={t2_max:.4f} < FAKE>={f2_min:.4f})")

    ho_tot = ho_t1_ok = ho_f1_ok = ho_t2_ok = ho_f2_ok = 0
    for m in (2, 3, 4):
        tag = "DESIGN" if m == 2 else "HELD-OUT"
        print(f"\n  [{tag} m={m}] (max support/1pt/A0/A2/d1/mod/Tr2 err = {max_err_by_m[m]:.2e} < 1e-12):")
        print(f"    {'Slice':16s} | {'TRUE(lam|hyp|Ob1|Ob2)':>23s} | {'Rank1A2Spike(lam|Ob1|Ob2)':>25s} | {'2DHypLock(hyp|Ob1|Ob2)':>24s} | {'Sep1/2'}")
        print("    " + "-" * 108)
        for r in rt_by_m[m]:
            T, R, H = r["TRUE"], r["Rank1A2Spike"], r["2DHyperbolaLock"]
            ok1 = (T["obs1"] < tau1) and (R["obs1"] > tau1) and (H["obs1"] > tau1)
            ok2 = (T["obs2"] < tau2) and (R["obs2"] > tau2) and (H["obs2"] > tau2)
            if m >= 3:
                ho_tot += 1
                if T["obs1"] < tau1: ho_t1_ok += 1
                if R["obs1"] > tau1: ho_f1_ok += 1
                if H["obs1"] > tau1: ho_f1_ok += 1
                if T["obs2"] < tau2: ho_t2_ok += 1
                if R["obs2"] > tau2: ho_f2_ok += 1
                if H["obs2"] > tau2: ho_f2_ok += 1
            print(f"    {r['slice']:16s} | {T['lam_mp']:4.2f}|{T['hyp_rms']:4.2f}|{T['obs1']:5.2f}|{T['obs2']:5.2f} | "
                  f"{R['lam_mp']:6.2f}|{R['obs1']:7.2f}|{R['obs2']:7.2f} | "
                  f"{H['hyp_rms']:6.2f}|{H['obs1']:6.2f}|{H['obs2']:6.2f} | {'PASS' if (ok1 and ok2) else 'FAIL'}")

    assert ho_t1_ok == ho_tot and ho_f1_ok == 2 * ho_tot
    assert ho_t2_ok == ho_tot and ho_f2_ok == 2 * ho_tot
    full_tr4_6m = {}
    for m in (2, 3, 4):
        full_row = [r for r in rt_by_m[m] if r["slice"].endswith("_FULL")][0]
        full_tr4_6m[m] = (full_row["TRUE"]["tr4_6m"], full_row["Rank1A2Spike"]["tr4_6m"], full_row["2DHyperbolaLock"]["tr4_6m"])
    print(f"  -> FULL-slice Tr_4(M)/3^{{6m}} check (TRUE vs Rank1A2Spike vs 2DHypLock): " +
          ", ".join(f"m={m}: {full_tr4_6m[m][0]:.4f} vs {full_tr4_6m[m][1]:.4f} vs {full_tr4_6m[m][2]:.4f}" for m in (2, 3, 4)))
    print(f"\n  -> HELD-OUT SEPARATION (m = 3, 4 across {ho_tot} unseen slices): "
          f"Obs1 = {ho_t1_ok}/{ho_tot} TRUE & {ho_f1_ok}/{2*ho_tot} FAKE (100.0%), "
          f"Obs2 = {ho_t2_ok}/{ho_tot} TRUE & {ho_f2_ok}/{2*ho_tot} FAKE (100.0%)!\n")
    return {"tau1": tau1, "tau2": tau2, "ho_tot": ho_tot, "max_errs": max_err_by_m, "full_tr4_6m": full_tr4_6m}


def print_honest_verdict(p0: dict[int, dict[str, Any]], pA1: dict[int, dict[str, Any]], pA2: dict[str, Any], pA3: dict[int, dict[str, Any]], pB: dict[str, Any]) -> None:
    print("=" * 128)
    print("[HONEST VERDICT] Joint `(A_0, A_1)` Matrix `M[(A_0, A_1), A_2]`, `Tr(J^k)`, & 2D `(A_1, B_0)` Hyperbola (`[CONDITIONAL GO / EXACT ANALYTIC WALL]`)")
    print("=" * 128)
    print(f"  1. Ground Truth & Spectral MP Dominance (m = 2..5, 0 mismatches vs exp66):")
    print(f"     - Tr_4(M)/3^{{5m}} = {p0[2]['tr4_5m']:.4f} -> {p0[3]['tr4_5m']:.4f} -> {p0[4]['tr4_5m']:.4f} -> {p0[5]['tr4_5m']:.4f} "
          f"({(3.0**5)/p0[5]['tr4_5m']:.1f}x below break-even 3^{{6m}} at m=5!).")
    print(f"     - [A1] ALL eigenvalues of J = M^T M sit near MP bulk: lambda_max(J)/lam_MP+ = "
          f"{pA1[2]['lmax']/pA1[2]['lam_mp_act']:.3f} -> {pA1[3]['lmax']/pA1[3]['lam_mp_act']:.3f} -> "
          f"{pA1[4]['lmax']/pA1[4]['lam_mp_act']:.3f} -> {pA1[5]['lmax']/pA1[5]['lam_mp_act']:.3f}; "
          f"higher moments Tr(J^k)/(3^m * mu_d^k) at m=5 sit at {pA1[5]['tr_k'][2]/((3**5)*pA1[5]['mu_d']**2):.3f}..{pA1[5]['tr_k'][5]/((3**5)*pA1[5]['mu_d']**5):.3f} (k=2..5).")
    print(f"  2. [A2] Anatomy & Symmetries of J(A_2, A_2'):")
    print(f"     - Off-diagonal J(A_2, A_2') is flat across deg(A_2-A_2'), U|(A_2-A_2'), gcd(A_2,A_2'), sign-twist, and AGL_1 (RMS/3^m={p0[5]['j_rms']:.4f} at m=5, 0 spikes!).")
    print(f"     - Inner sums S_0(A_1) ({pA2['inner'][4][0]:.3f}*3^{{m/2}}) and S_1(A_0) ({pA2['inner'][4][5]:.3f}*3^{{m/2}}) both cancel before outer sum adds A1_cancel={pA2['inner'][4][2]:.4f} / A0_cancel={pA2['inner'][4][7]:.4f} (m=4).")
    print(f"     - Yet exact A_1-averaged A_0-Poisson mod lcm(G_1, G_2) STILL explodes in L^1(K_glob) ({pA2['pois'][2]['L1avg_over_J']:.1f}x -> {pA2['pois'][3]['L1avg_over_J']:.1f}x above |J| -> T_exp >= 7 wall).")
    pp_sh = pA3[4]["summ"][7] / max(1e-18, pA3[4]["summ"][5])
    print(f"  3. [A3] & [A4] 2D `(A_1, B_0)` Hyperbola (`3^{{2m+1-d}}`) & Unambiguous `[EXACT WALL]` Verdict:")
    print(f"     - Empirically, canonical non-overlapping Canon_m (`d<=m`) + Canon_Pmin sums cancel at exact 2D sqrt(3^{{2m+1-d}}): ")
    print(f"       Sum_{{D0}} |Sig_Cm|/3^{{3m}} = {pA3[2]['summ'][0]:.4f} -> {pA3[3]['summ'][0]:.4f} -> {pA3[4]['summ'][0]:.4f}, and off-diag sum (Sum_{{D0}} |J_Cm|)^2 / 3^{{6m}} = "
          f"{pA3[2]['summ'][6]:.5f} -> {pA3[3]['summ'][6]:.5f} -> {pA3[4]['summ'][6]:.5f} << 1.")
    print(f"     - HOWEVER, analytically (`Step-6 Fraction Ledger`), EVERY classical Weil/Deligne/Poisson bound on (A_1, B_0) hits an [EXACT WALL]:")
    print(f"       (i) Unflipped mod G_1 G_2 has deg 6m+2 (D/2 = 3m+1 > dim 2m+1-d); (ii) Flipped E_0*Q_1 varies with (A_1, B_0) and has D/2 = 2m-d/2 > 2m+1-d;")
    print(f"       (iii) 1D B_0-Weil loses sum_{{D0}} 3^d = 3^{{1.5m+d/2}} -> 3^{{2m}} at d=m; (iv) Q_0 prime (deg > m) carries {pp_sh:.1%} of off-diag Tr_4 at m=4 with D_0 = 1.")
    print(f"     - [VERDICT]: Empirical/Spectral [CONDITIONAL GO] (MP-clean across k=2..5 giving Sav -> 1/2 - 1/(2k)),")
    print(f"       paired with [EXACT ANALYTIC WALL] for standard Weil/Deligne/hyperbola methods (requires genuinely new bilinear A_1-averaging over G=UA_2^3-A_1^3!).")
    print(f"  4. Red-Team Held-Out (m = 2 -> 3, 4): 100.0% ({pB['ho_tot']}/{pB['ho_tot']} TRUE, {2*pB['ho_tot']}/{2*pB['ho_tot']} FAKE), max err < 1e-12.")


def main() -> None:
    t0 = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 68: Fixed q = 3 Piece A Joint M[(A_0,A_1),A_2], Tr(J^k), & 2D (A_1, B_0) Hyperbola")
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    n_threads = os.cpu_count() or 16
    with tempfile.TemporaryDirectory(prefix="exp68_q3_", ignore_cleanup_errors=True) as tmp_str:
        tmp_dir = Path(tmp_str)
        lib, dll_handles = compile_and_load_c_kernel(tmp_dir)
        try:
            n_irr = lib.q3_init(14, 10)
            assert n_irr > 0
            print(f"[ACCEL] Compiled C99/OpenMP SWAR kernel (CPUs={n_threads}, primes deg<=10 = {n_irr}) in {time.perf_counter() - t0:.2f}s")

            rng = random.Random(20261215)
            n_chk = run_startup_selftests(lib, rng)
            print(f"[SELFTEST] Sieve(<=14), SWAR Jacobi/InvMod, Q0<=8 Pmin_pp, & 2-var R_0/R_1 identities: {n_chk:,} checks, 0 mism ({time.perf_counter() - t0:.2f}s)\n")

            p0_res, cache = run_part0(lib)
            pA1_res = run_partA1(lib, cache)
            pA2_res = run_partA2(lib, cache)
            # Free m=5 large tensor buffer before Part A3 & Part B (which run on m=2..4)
            del cache[5]
            pA3_res = run_partA3(lib, cache)
            run_partA4_ledger(p0_res, pA1_res, pA2_res, pA3_res)
            pB_res = run_partB_redteam(lib, cache)
            print_honest_verdict(p0_res, pA1_res, pA2_res, pA3_res, pB_res)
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


if __name__ == "__main__":
    main()
