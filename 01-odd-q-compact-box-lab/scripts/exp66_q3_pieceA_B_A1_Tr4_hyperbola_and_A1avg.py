#!/usr/bin/env python3
"""
exp66_q3_pieceA_B_A1_Tr4_hyperbola_and_A1avg.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 66 (`q = 3`, F_3[T]):
Direct Analytic Follow-Up to exp54 on 2-Point Chowla `Piece A` (40.55%):
Dissecting `Tr_4(B^{(A_1)})` Below `3^{4m}` via Hyperbola Splitting, `A_0`-Poisson
Completion, 3-Axis Slicing, & Joint `A_1`-Averaging (`m = 2..5`).

Structure:
  Part 0 -- Exact Ground-Truth Reproduction & 3-Axis Comparison (`0` mismatches):
    - Reproduces exp54 exact `B^{(A_1)}(A_0, A_2)` `Tr_2`, `Tr_4`, and flipped
      `(R_0 / Q_0^{sf})_3 (R_1 / Q_1^{sf})_3` across `m = 2, 3, 4` (`0` mismatches
      vs exact F_3[T] Mobius sieve), plus `m = 5` PS <-> Flipped verification.
    - Benchmarks all three matrix axes (`m = 2, 3, 4, 5` exhaustive):
      Fixed-A_1 `B^{(A_1)}(A_0, A_2)`, Fixed-A_0 `B^{(A_0)}(A_1, A_2)`, and
      Fixed-A_2 `B^{(A_2)}(A_0, A_1)` (`op/MP`, `Tr_4/MP`, CS bounds, `log_3` slopes).

  Part A -- Four Analytic Routes to Beat `Tr_4(B^{(A_1)}) < 3^{4m}` (`m = 2..5`):
    [A1] Inside-A_0 correlation kernel `S(A_1; A_2, A_2')` vs joint `A_1`-averaged
         `\Sigma_joint(A_2, A_2') = sum_{A_1} S(A_1; A_2, A_2')` (`m = 2..5` exhaustive).
    [A2] Exact `A_0`-Poisson completion inside `Tr_4(B^{(A_1)})`:
         (i)  Unflipped mod `M = lcm(G_1, G_2)` via CRT partial-fraction radix-3 FFT
              (`< 1e-12` Poisson & Parseval check, dual `L^1` vs `(A_2, A_2')` cancellation);
         (ii) Flipped `D_0 <= 1.5m` hyperbola core (`Q_0 = c_0 D_0 E_0`, `m = 2..4`):
              `B_0`-progression (`A_0 = a_0^* + D_0 B_0`), `(R_1 / (D_0 E_0 + A_2))_3`
              1-var character sums, joint `(A_2, B_0)` hyperbola sums, and stratum `Tr_4`.
    [A3] Dual `A_2`-outside vs `(A_0, A_0')`-outside 4-cycle swapping (`T(A_1; A_0, A_0')`)
         and `Q_0`-incidence hyperbola (`gcd(Q_0, Q_0')` collisions, canonical `P_min(Q_0)`).
    [A4] Step-6 exact `fractions.Fraction` margin ledger against `Tr_4 < 3^{4m}`
         (`Sav = (4 - T_exp)/4`) and honest `[GO]` vs `[EXACT WALL]` verdict.

  Part B -- Red-Team Counter-Universe Held-Out Audit (`m = 2 -> m = 3, 4`):
    - Two marginal-matched stealth fakes via exact Alternating Projection + `Tr_2` match
      (`max err < 1e-12`): `PieceA_HyperbolaBlind_Fake` and `PieceA_A0PoissonLock_Fake`,
      matching 100% non-PieceA entries, Piece A zero support, `D_0`-divisor counts,
      1-pt Piece A marginals, single-`Q_0` `D_0`-slices (`deg D_0 = 1`), and
      `mod-(T^3 - T)` marginals. Thresholds frozen strictly on `m = 2`; `100.0%`
      held-out separation on unseen `m = 3, 4`.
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
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


# ---------------------------------------------------------------------------
# Section 0: Pure-Python F_3[U] Reference Arithmetic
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
    """Exact prime degree multiset for arbitrary (possibly non-squarefree) F_3[U] polynomial."""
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

EXP66_C_SOURCE = r"""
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

// Factor tables for deg <= max_q0_deg (here 10 => 3^11 = 177147)
static int32_t *g_sf_idx = NULL;
static int32_t *g_s_idx = NULL;
static uint8_t *g_pmax = NULL;
static uint8_t *g_pmax_sf = NULL;
static uint8_t *g_pmin = NULL;
static int32_t *g_pmin_idx = NULL; // smallest prime factor monic index (1 if constant)
static int32_t g_q0_lim = 0;
static int32_t g_max_q0_deg = 0;

// Fast 5-trit SWAR -> ternary index LUT (15 bits = 32768)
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
    uint64_t xp = 8ULL; // U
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

static inline double mp_val_c(double sig2, double m4, int nr, int nc) {
    return sig2 * sig2 * (double)nr * (double)nc * (double)(nr + nc - 2 > 0 ? nr + nc - 2 : 0) + m4 * (double)nr * (double)nc;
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

// Compute op/MP, Tr4/MP, Tr1, Tr2, err, sum_entry for nr x nc double matrix M (forming smaller Gram!)
static void analyze_rect_matrix_fast(const double *M, int nr, int nc, double *out8) {
    // out8: [op/MP, Tr4/MP, Tr2, Tr4, op, err, sig2, m4]
    if (nr <= 0 || nc <= 0) {
        for (int i = 0; i < 8; i++) out8[i] = 0.0;
        return;
    }
    double m4 = 0.0;
    double tr1 = 0.0, tr2 = 0.0, lam1 = 0.0, terr = 0.0;
    if (nc <= nr) {
        double *G = (double *)calloc((size_t)nc * nc, sizeof(double));
        for (int r = 0; r < nr; r++) {
            const double *Mr = &M[(size_t)r * nc];
            for (int i = 0; i < nc; i++) {
                double bi = Mr[i];
                if (bi != 0.0) {
                    m4 += bi * bi * bi * bi;
                    for (int j = i; j < nc; j++) G[(size_t)i * nc + j] += bi * Mr[j];
                }
            }
        }
        for (int i = 0; i < nc; i++) for (int j = 0; j < i; j++) G[(size_t)i * nc + j] = G[(size_t)j * nc + i];
        for (int i = 0; i < nc; i++) {
            tr1 += G[(size_t)i * nc + i];
            for (int j = 0; j < nc; j++) tr2 += G[(size_t)i * nc + j] * G[(size_t)i * nc + j];
        }
        double *evals = (double *)malloc((size_t)nc * sizeof(double));
        sym_eig_desc(G, nc, evals, &terr);
        lam1 = evals[0] > 0.0 ? evals[0] : 0.0;
        free(evals); free(G);
    } else {
        double *G = (double *)calloc((size_t)nr * nr, sizeof(double));
        for (int r1 = 0; r1 < nr; r1++) {
            const double *M1 = &M[(size_t)r1 * nc];
            for (int c = 0; c < nc; c++) {
                double bc = M1[c];
                if (bc != 0.0) m4 += bc * bc * bc * bc;
            }
            for (int r2 = r1; r2 < nr; r2++) {
                const double *M2 = &M[(size_t)r2 * nc];
                double acc = 0.0;
                for (int c = 0; c < nc; c++) acc += M1[c] * M2[c];
                G[(size_t)r1 * nr + r2] = acc;
            }
        }
        for (int i = 0; i < nr; i++) for (int j = 0; j < i; j++) G[(size_t)i * nr + j] = G[(size_t)j * nr + i];
        for (int i = 0; i < nr; i++) {
            tr1 += G[(size_t)i * nr + i];
            for (int j = 0; j < nr; j++) tr2 += G[(size_t)i * nr + j] * G[(size_t)i * nr + j];
        }
        double *evals = (double *)malloc((size_t)nr * sizeof(double));
        sym_eig_desc(G, nr, evals, &terr);
        lam1 = evals[0] > 0.0 ? evals[0] : 0.0;
        free(evals); free(G);
    }
    double sig2 = tr1 / ((double)nr * (double)nc);
    double m4_m = m4 / ((double)nr * (double)nc);
    double op_mp = sqrt(sig2) * (sqrt((double)nr) + sqrt((double)nc));
    double tr4_mp = mp_val_c(sig2, m4_m, nr, nc);
    double op = sqrt(lam1);
    out8[0] = (op_mp > 0.0) ? (op / op_mp) : 0.0;
    out8[1] = (tr4_mp > 0.0) ? (tr2 / tr4_mp) : 0.0;
    out8[2] = tr1;
    out8[3] = tr2;
    out8[4] = op;
    out8[5] = terr;
    out8[6] = sig2;
    out8[7] = m4_m;
}

EXPORT int q3_init(int max_n, int max_q0_deg) {
    SWAR_M1 = 0ULL;
    for (int i = 0; i < 21; i++) SWAR_M1 |= (1ULL << (3 * i));
    SWAR_M2 = SWAR_M1 << 1;
    SWAR_M4 = SWAR_M1 << 2;

    for (int m5 = 0; m5 < 32768; m5++) {
        int32_t v = 0, p = 1;
        int tmp = m5;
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
                    if (mv != 0) g_mu[swtoi(sw_mul(sf, sw_tbl[g]))] = (int8_t)(-mv);
                }
            }
        }
    }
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

    g_sf_idx[0]=0; g_s_idx[0]=0; g_pmax[0]=0; g_pmax_sf[0]=0; g_pmin[0]=0; g_pmin_idx[0]=0;
    g_sf_idx[1]=1; g_s_idx[1]=1; g_pmax[1]=0; g_pmax_sf[1]=0; g_pmin[1]=0; g_pmin_idx[1]=1;
    g_sf_idx[2]=1; g_s_idx[2]=1; g_pmax[2]=0; g_pmax_sf[2]=0; g_pmin[2]=0; g_pmin_idx[2]=1;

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
        int dw_orig = sw_deg(w);
        if (dw_orig == 0) {
            g_sf_idx[idx]=1; g_s_idx[idx]=1; g_pmax[idx]=0; g_pmax_sf[idx]=0; g_pmin[idx]=0; g_pmin_idx[idx]=1;
            continue;
        }
        uint64_t sf = 1ULL, s = 1ULL;
        int pm = 0, pms = 0, pmin = 99;
        int32_t pmin_i = 0;
        for (int k = 0; k < n_irr_half; k++) {
            int dp = (int)irr_deg[k];
            if (2 * dp > sw_deg(w)) break;
            uint64_t p = sw_tbl[irr_list[k]];
            int e = 0;
            uint64_t q, r;
            while (1) {
                sw_divmod(w, p, &q, &r);
                if (r != 0ULL) break;
                w = q;
                e++;
            }
            if (e > 0) {
                if (dp < pmin) { pmin = dp; pmin_i = irr_list[k]; }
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
            if (dw < pmin) { pmin = dw; pmin_i = wi; }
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
}

EXPORT int q3_get_mu(int32_t idx) { return (int)g_mu[idx]; }
EXPORT int q3_get_irred(int32_t idx) { return (int)g_is_irred[idx]; }
EXPORT int q3_jacobi_sw(uint64_t A, uint64_t M) { return sw_jacobi_clean(A, M); }
EXPORT int q3_ddf_max_sw(uint64_t G) { return sw_ddf_max_safe(G); }
EXPORT uint64_t q3_inv_mod_sw(uint64_t a, uint64_t m) { return sw_inv_mod(a, m); }
EXPORT void q3_get_q0_info(int32_t idx, int32_t *out5) {
    out5[0] = g_sf_idx[idx]; out5[1] = g_s_idx[idx];
    out5[2] = g_pmax[idx]; out5[3] = g_pmax_sf[idx]; out5[4] = g_pmin[idx];
}

// ---------------------------------------------------------------------------
// Part 0: Build Piece A Tensor T[a1 * nA2 * nA0 + a2 * nA0 + a0],
// verify exp54 exact identities (0 mismatches), and compute 3-axis metrics!
// ---------------------------------------------------------------------------
EXPORT void q3_part0_build_and_3axis(
    int m,
    int verify_mu,        // 1 for m<=4 (checks mu(F)*mu(F+1)), 0 for m=5 (checks PS <-> Flipped)
    int8_t *out_T,        // nA1 * nA2 * nA0 (int8_t)
    uint8_t *out_pa_mask, // nA1 * nA2 (1 if Piece A, 0 else)
    int64_t *out_counts,  // 16 int64s
    double *out_axes      // 4 rows * 10 doubles: [FixedA1_all, FixedA1_Unmid, FixedA0_act, FixedA2]
) {
    int32_t p3m = POW3[m];
    int32_t nA0 = p3m * 3;
    int32_t nA1 = p3m * 3;
    int32_t nA2 = p3m;

    uint64_t *a0_sw = (uint64_t *)malloc((size_t)nA0 * sizeof(uint64_t));
    uint64_t *a0_3  = (uint64_t *)malloc((size_t)nA0 * sizeof(uint64_t));
    for (int32_t i = 0; i < nA0; i++) {
        a0_sw[i] = itosw(i);
        a0_3[i] = sw_cube(a0_sw[i]);
    }
    uint64_t *a2_sw = (uint64_t *)malloc((size_t)nA2 * sizeof(uint64_t));
    uint64_t *a2_3  = (uint64_t *)malloc((size_t)nA2 * sizeof(uint64_t));
    for (int32_t j = 0; j < nA2; j++) {
        a2_sw[j] = itosw(p3m + j);
        a2_3[j] = sw_cube(a2_sw[j]);
    }

    int64_t cop=0, pa=0, pa_nz=0, pa_b15=0, pa_b10=0, pa_s15=0;
    int64_t mism_ps=0, mism_flip=0, sum_pa=0;
    int d15_2 = 3 * m;

    #pragma omp parallel for schedule(dynamic, 1) reduction(+:cop,pa,pa_nz,pa_b15,pa_b10,pa_s15,mism_ps,mism_flip,sum_pa)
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
                int j_ps = sw_jacobi_clean(sw_mul_mod_safe(Q0, Q1, G_mon), G_mon);
                out_T[base_t + a0_i] = (int8_t)j_ps;
                sum_pa += j_ps;
                if (j_ps != 0) pa_nz++;

                if (verify_mu) {
                    uint64_t F = sw_add(a0_3[a0_i], base_F);
                    int32_t F_idx = swtoi(F);
                    int c_0 = F_idx % 3;
                    int32_t F1_idx = F_idx - c_0 + ((c_0 + 1) % 3);
                    int prod = (int)g_mu[F_idx] * (int)g_mu[F1_idx];
                    if (prod != j_ps) mism_ps++;
                }

                // Always verify flipped reciprocity identity across 100% of Piece A (m=2..5)!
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

                int pm0 = (int)g_pmax[q0_idx], pm1 = (int)g_pmax[q1_idx];
                int pm_max = (pm0 > pm1 ? pm0 : pm1);
                if (2 * pm0 <= d15_2) pa_s15++;
                if (2 * pm_max <= d15_2) pa_b15++;
                if (pm_max <= m) pa_b10++;
            }
        }
    }

    out_counts[0]=cop; out_counts[1]=pa; out_counts[2]=pa_nz;
    out_counts[3]=pa_b15; out_counts[4]=pa_b10; out_counts[5]=pa_s15;
    out_counts[6]=mism_ps; out_counts[7]=mism_flip; out_counts[8]=sum_pa;

    double p3m_d = (double)p3m;
    double n2m = p3m_d * p3m_d;
    double n3m = n2m * p3m_d;
    double n4m = n2m * n2m;

    // Axis 1: Fixed A_1 (all A_1!=0 and U nmid A_1)
    {
        double s_op=0, s_tr4=0, s_tr2_n=0, s_tr4_n=0, s_cs_op=0, s_cs_tr4=0, s_cs_g=0, s_nc=0, max_e=0;
        double u_op=0, u_tr4=0, u_tr2_n=0, u_tr4_n=0, u_cs_op=0, u_cs_tr4=0, u_cs_g=0;
        int n_all=0, n_unm=0;

        #pragma omp parallel for schedule(dynamic, 1) reduction(+:s_op,s_tr4,s_tr2_n,s_tr4_n,s_cs_op,s_cs_tr4,s_cs_g,s_nc,u_op,u_tr4,u_tr2_n,u_tr4_n,u_cs_op,u_cs_tr4,u_cs_g,n_all,n_unm) reduction(max:max_e)
        for (int32_t a1_i = 1; a1_i < nA1; a1_i++) {
            int cols[300], nc = 0;
            for (int32_t j = 0; j < nA2; j++) if (out_pa_mask[(size_t)a1_i * nA2 + j]) cols[nc++] = j;
            if (nc < 2) continue;
            double *B = (double *)malloc((size_t)nA0 * nc * sizeof(double));
            for (int r = 0; r < nA0; r++) {
                double *Br = &B[(size_t)r * nc];
                for (int c = 0; c < nc; c++) {
                    Br[c] = (double)out_T[((size_t)a1_i * nA2 + cols[c]) * nA0 + r];
                }
            }
            double st[8];
            analyze_rect_matrix_fast(B, nA0, nc, st);
            free(B);
            if (st[5] > max_e) max_e = st[5];
            double sq_rc = sqrt((double)nA0 * (double)nc);
            double cs_op = sq_rc * st[4] / n2m;
            double cs_tr4 = sq_rc * pow(st[3], 0.25) / n2m;
            double cs_g = sq_rc * pow(st[3], 0.25) / n3m;
            n_all++;
            s_nc += nc; s_op += st[0]; s_tr4 += st[1];
            s_tr2_n += st[2] / n2m; s_tr4_n += st[3] / n3m;
            s_cs_op += cs_op; s_cs_tr4 += cs_tr4; s_cs_g += cs_g;
            if (a1_i % 3 != 0) {
                n_unm++;
                u_op += st[0]; u_tr4 += st[1];
                u_tr2_n += st[2] / n2m; u_tr4_n += st[3] / n3m;
                u_cs_op += cs_op; u_cs_tr4 += cs_tr4; u_cs_g += cs_g;
            }
        }
        out_axes[0] = n_all; out_axes[1] = s_nc/n_all; out_axes[2] = s_op/n_all; out_axes[3] = s_tr4/n_all;
        out_axes[4] = s_tr2_n/n_all; out_axes[5] = s_tr4_n/n_all; out_axes[6] = s_cs_op/n_all;
        out_axes[7] = s_cs_tr4/n_all; out_axes[8] = s_cs_g; out_axes[9] = max_e;

        out_axes[10] = n_unm; out_axes[11] = s_nc/n_all; out_axes[12] = u_op/n_unm; out_axes[13] = u_tr4/n_unm;
        out_axes[14] = u_tr2_n/n_unm; out_axes[15] = u_tr4_n/n_unm; out_axes[16] = u_cs_op/n_unm;
        out_axes[17] = u_cs_tr4/n_unm; out_axes[18] = u_cs_g; out_axes[19] = max_e;
    }

    // Axis 2: Fixed A_0 (rows = active A_1!=0, cols = active A_2)
    {
        int act_a1[800], na1 = 0;
        for (int32_t a1_i = 1; a1_i < nA1; a1_i++) {
            int ok = 0;
            for (int32_t j = 0; j < nA2; j++) if (out_pa_mask[(size_t)a1_i * nA2 + j]) { ok = 1; break; }
            if (ok) act_a1[na1++] = a1_i;
        }
        int act_a2[300], na2 = 0;
        for (int32_t j = 0; j < nA2; j++) {
            int ok = 0;
            for (int32_t a1_i = 1; a1_i < nA1; a1_i++) if (out_pa_mask[(size_t)a1_i * nA2 + j]) { ok = 1; break; }
            if (ok) act_a2[na2++] = j;
        }
        double s_op=0, s_tr4=0, s_tr2_n=0, s_tr4_n=0, s_cs_op=0, s_cs_tr4=0, s_cs_g=0, max_e=0;
        double sq_rc = sqrt((double)na1 * (double)na2);
        #pragma omp parallel for schedule(dynamic, 1) reduction(+:s_op,s_tr4,s_tr2_n,s_tr4_n,s_cs_op,s_cs_tr4,s_cs_g) reduction(max:max_e)
        for (int32_t a0_i = 0; a0_i < nA0; a0_i++) {
            double *B = (double *)malloc((size_t)na1 * na2 * sizeof(double));
            for (int i = 0; i < na1; i++) {
                int a1_i = act_a1[i];
                double *Br = &B[(size_t)i * na2];
                for (int j = 0; j < na2; j++) {
                    Br[j] = (double)out_T[((size_t)a1_i * nA2 + act_a2[j]) * nA0 + a0_i];
                }
            }
            double st[8];
            analyze_rect_matrix_fast(B, na1, na2, st);
            free(B);
            if (st[5] > max_e) max_e = st[5];
            s_op += st[0]; s_tr4 += st[1];
            s_tr2_n += st[2] / n2m; s_tr4_n += st[3] / n3m;
            s_cs_op += sq_rc * st[4] / n2m;
            s_cs_tr4 += sq_rc * pow(st[3], 0.25) / n2m;
            s_cs_g += sq_rc * pow(st[3], 0.25) / n3m;
        }
        out_axes[20] = nA0; out_axes[21] = (double)na2; out_axes[22] = s_op/nA0; out_axes[23] = s_tr4/nA0;
        out_axes[24] = s_tr2_n/nA0; out_axes[25] = s_tr4_n/nA0; out_axes[26] = s_cs_op/nA0;
        out_axes[27] = s_cs_tr4/nA0; out_axes[28] = s_cs_g; out_axes[29] = max_e;
    }

    // Axis 3: Fixed A_2 (rows = A_0, cols = A_1 in Piece A)
    {
        double s_op=0, s_tr4=0, s_tr2_n=0, s_tr4_n=0, s_cs_op=0, s_cs_tr4=0, s_cs_g=0, s_nc=0, max_e=0;
        int n_sl = 0;
        #pragma omp parallel for schedule(dynamic, 1) reduction(+:s_op,s_tr4,s_tr2_n,s_tr4_n,s_cs_op,s_cs_tr4,s_cs_g,s_nc,n_sl) reduction(max:max_e)
        for (int32_t a2_off = 0; a2_off < nA2; a2_off++) {
            int cols[800], nc = 0;
            for (int32_t a1_i = 1; a1_i < nA1; a1_i++) if (out_pa_mask[(size_t)a1_i * nA2 + a2_off]) cols[nc++] = a1_i;
            if (nc < 2) continue;
            double *B = (double *)malloc((size_t)nA0 * nc * sizeof(double));
            for (int r = 0; r < nA0; r++) {
                double *Br = &B[(size_t)r * nc];
                for (int c = 0; c < nc; c++) {
                    Br[c] = (double)out_T[((size_t)cols[c] * nA2 + a2_off) * nA0 + r];
                }
            }
            double st[8];
            analyze_rect_matrix_fast(B, nA0, nc, st);
            free(B);
            if (st[5] > max_e) max_e = st[5];
            double sq_rc = sqrt((double)nA0 * (double)nc);
            n_sl++; s_nc += nc;
            s_op += st[0]; s_tr4 += st[1];
            s_tr2_n += st[2] / n2m; s_tr4_n += st[3] / n3m;
            s_cs_op += sq_rc * st[4] / n2m;
            s_cs_tr4 += sq_rc * pow(st[3], 0.25) / n2m;
            s_cs_g += sq_rc * pow(st[3], 0.25) / n3m;
        }
        out_axes[30] = n_sl; out_axes[31] = s_nc/n_sl; out_axes[32] = s_op/n_sl; out_axes[33] = s_tr4/n_sl;
        out_axes[34] = s_tr2_n/n_sl; out_axes[35] = s_tr4_n/n_sl; out_axes[36] = s_cs_op/n_sl;
        out_axes[37] = s_cs_tr4/n_sl; out_axes[38] = s_cs_g; out_axes[39] = max_e;
    }

    free(a0_sw); free(a0_3); free(a2_sw); free(a2_3);
}

// ---------------------------------------------------------------------------
// Part A [A1]: Inside-A_0 Kernel S(A_1; A_2, A_2') & Joint A_1-Averaged Sum
// ---------------------------------------------------------------------------
EXPORT void q3_partA1_kernel_audit(
    int m,
    const int8_t *T_pa,
    const uint8_t *pa_mask,
    double *out_stats // 24 doubles
) {
    int32_t p3m = POW3[m];
    int32_t nA0 = p3m * 3;
    int32_t nA1 = p3m * 3;
    int32_t nA2 = p3m;

    int64_t *joint_S   = (int64_t *)calloc((size_t)nA2 * nA2, sizeof(int64_t));
    int64_t *joint_abs = (int64_t *)calloc((size_t)nA2 * nA2, sizeof(int64_t));
    int64_t *joint_cnt = (int64_t *)calloc((size_t)nA2 * nA2, sizeof(int64_t));

    double max_off_all = 0.0, max_off_unm = 0.0;
    double sum_diag_val = 0.0, sum_diag2 = 0.0, sum_off2 = 0.0, sum_off_abs = 0.0, sum_off_sgn = 0.0;
    double sum_diag2_unm = 0.0, sum_off2_unm = 0.0;
    int64_t n_diag = 0, n_off = 0, n_unm_a1 = 0;

    // Parallel over a1, merging into thread-local or critical joint arrays (nA2 <= 243 -> 470 KB!)
    #pragma omp parallel reduction(max:max_off_all,max_off_unm) reduction(+:sum_diag_val,sum_diag2,sum_off2,sum_off_abs,sum_off_sgn,sum_diag2_unm,sum_off2_unm,n_diag,n_off,n_unm_a1)
    {
        int64_t *loc_S   = (int64_t *)calloc((size_t)nA2 * nA2, sizeof(int64_t));
        int64_t *loc_abs = (int64_t *)calloc((size_t)nA2 * nA2, sizeof(int64_t));
        int64_t *loc_cnt = (int64_t *)calloc((size_t)nA2 * nA2, sizeof(int64_t));

        #pragma omp for schedule(dynamic, 1)
        for (int32_t a1_i = 1; a1_i < nA1; a1_i++) {
            int unm = (a1_i % 3 != 0) ? 1 : 0;
            if (unm) n_unm_a1++;
            int cols[300], nc = 0;
            for (int32_t j = 0; j < nA2; j++) if (pa_mask[(size_t)a1_i * nA2 + j]) cols[nc++] = j;
            if (nc == 0) continue;

            for (int i = 0; i < nc; i++) {
                int j1 = cols[i];
                const int8_t *p1 = &T_pa[((size_t)a1_i * nA2 + j1) * nA0];
                // Diagonal
                int32_t sd = 0;
                for (int r = 0; r < nA0; r++) sd += (int32_t)p1[r] * (int32_t)p1[r];
                loc_S[(size_t)j1 * nA2 + j1] += sd;
                loc_abs[(size_t)j1 * nA2 + j1] += sd;
                loc_cnt[(size_t)j1 * nA2 + j1] += 1;
                sum_diag_val += (double)sd;
                double d2 = (double)sd * (double)sd;
                sum_diag2 += d2;
                if (unm) sum_diag2_unm += d2;
                n_diag++;

                // Off-diagonal
                for (int k = i + 1; k < nc; k++) {
                    int j2 = cols[k];
                    const int8_t *p2 = &T_pa[((size_t)a1_i * nA2 + j2) * nA0];
                    int32_t s = 0;
                    for (int r = 0; r < nA0; r++) s += (int32_t)p1[r] * (int32_t)p2[r];
                    int64_t abs_s = (s < 0) ? -(int64_t)s : (int64_t)s;
                    loc_S[(size_t)j1 * nA2 + j2] += s;
                    loc_S[(size_t)j2 * nA2 + j1] += s;
                    loc_abs[(size_t)j1 * nA2 + j2] += abs_s;
                    loc_abs[(size_t)j2 * nA2 + j1] += abs_s;
                    loc_cnt[(size_t)j1 * nA2 + j2] += 1;
                    loc_cnt[(size_t)j2 * nA2 + j1] += 1;

                    double ds = (double)abs_s;
                    if (ds > max_off_all) max_off_all = ds;
                    if (unm && ds > max_off_unm) max_off_unm = ds;
                    double s2 = 2.0 * ds * ds;
                    sum_off2 += s2;
                    if (unm) sum_off2_unm += s2;
                    sum_off_abs += 2.0 * ds;
                    sum_off_sgn += 2.0 * (double)s;
                    n_off += 2;
                }
            }
        }
        #pragma omp critical
        {
            for (size_t idx = 0; idx < (size_t)nA2 * nA2; idx++) {
                joint_S[idx] += loc_S[idx];
                joint_abs[idx] += loc_abs[idx];
                joint_cnt[idx] += loc_cnt[idx];
            }
        }
        free(loc_S); free(loc_abs); free(loc_cnt);
    }

    // Also compute gcd(G_1, G_2) stratification at m <= 4 (tiny/fast)
    double rms_gcd0 = 0.0, rms_gcdpos = 0.0;
    int64_t cnt_gcd0 = 0, cnt_gcdpos = 0;
    if (m <= 4) {
        uint64_t *a2_3 = (uint64_t *)malloc((size_t)nA2 * sizeof(uint64_t));
        for (int j = 0; j < nA2; j++) a2_3[j] = sw_cube(itosw(p3m + j));
        #pragma omp parallel for schedule(dynamic, 1) reduction(+:rms_gcd0,rms_gcdpos,cnt_gcd0,cnt_gcdpos)
        for (int32_t a1_i = 1; a1_i < nA1; a1_i++) {
            uint64_t A1_3 = sw_cube(itosw(a1_i));
            int cols[100], nc = 0;
            uint64_t cG[100];
            for (int32_t j = 0; j < nA2; j++) {
                if (pa_mask[(size_t)a1_i * nA2 + j]) {
                    cols[nc] = j;
                    cG[nc] = sw_sub(a2_3[j] << 3, A1_3);
                    nc++;
                }
            }
            for (int i = 0; i < nc; i++) {
                const int8_t *p1 = &T_pa[((size_t)a1_i * nA2 + cols[i]) * nA0];
                for (int k = i + 1; k < nc; k++) {
                    const int8_t *p2 = &T_pa[((size_t)a1_i * nA2 + cols[k]) * nA0];
                    int32_t s = 0;
                    for (int r = 0; r < nA0; r++) s += (int32_t)p1[r] * (int32_t)p2[r];
                    int dg = sw_deg(sw_gcd(cG[i], cG[k]));
                    if (dg == 0) { rms_gcd0 += 2.0 * (double)s * (double)s; cnt_gcd0 += 2; }
                    else { rms_gcdpos += 2.0 * (double)s * (double)s; cnt_gcdpos += 2; }
                }
            }
        }
        free(a2_3);
    }

    // Joint A_1-averaged stats
    double j_diag_sum = 0.0, j_off_max = 0.0, j_off_l1 = 0.0, j_off_l2 = 0.0, j_off_sgn = 0.0;
    double j_abs_sum_off = 0.0, j_tr4 = 0.0;
    int64_t j_off_n = 0;
    for (int i = 0; i < nA2; i++) {
        for (int k = 0; k < nA2; k++) {
            double v = (double)joint_S[(size_t)i * nA2 + k];
            j_tr4 += v * v;
            if (i == k) {
                j_diag_sum += v;
            } else if (joint_cnt[(size_t)i * nA2 + k] > 0) {
                double av = fabs(v);
                if (av > j_off_max) j_off_max = av;
                j_off_l1 += av;
                j_off_l2 += v * v;
                j_off_sgn += v;
                j_abs_sum_off += (double)joint_abs[(size_t)i * nA2 + k];
                j_off_n++;
            }
        }
    }

    double sq3m = pow(3.0, 0.5 * m);
    double p3m_d = (double)p3m;
    double p3_2m = p3m_d * p3m_d;
    double p3_3m = p3_2m * p3m_d;
    double p3_4m = p3_2m * p3_2m;

    double tot_tr4 = sum_diag2 + sum_off2;
    out_stats[0] = max_off_all / sq3m;
    out_stats[1] = max_off_unm / sq3m;
    out_stats[2] = sqrt(sum_off2 / (double)n_off) / sq3m;
    out_stats[3] = (sum_diag_val / (double)n_diag) / p3m_d;
    out_stats[4] = sum_diag2 / tot_tr4;
    out_stats[5] = sum_off2 / tot_tr4;
    out_stats[6] = (tot_tr4 / (double)(nA1 - 1)) / p3_3m;
    out_stats[7] = (tot_tr4 / (double)(nA1 - 1)) / p3_4m;
    out_stats[8] = ((sum_diag2_unm + sum_off2_unm) / (double)n_unm_a1) / p3_3m;
    out_stats[9] = (cnt_gcd0 > 0) ? (sqrt(rms_gcd0 / cnt_gcd0) / sq3m) : 0.0;
    out_stats[10] = (cnt_gcdpos > 0) ? (sqrt(rms_gcdpos / cnt_gcdpos) / sq3m) : 0.0;
    out_stats[11] = (j_diag_sum / p3m_d) / p3_2m;
    out_stats[12] = j_off_max / p3m_d;
    out_stats[13] = sqrt(j_off_l2 / (double)j_off_n) / p3m_d;
    out_stats[14] = j_off_l1 / p3_3m;
    out_stats[15] = j_off_sgn / p3_3m;
    out_stats[16] = j_off_l1 / j_abs_sum_off; // A_1-cancellation ratio across S
    out_stats[17] = j_tr4 / (p3_4m * p3m_d); // Tr_4(M) / 3^{5m}
    // Global k=1 CS bound from (A_0, A_1) outside: sqrt(3^{2m+2} * (diag + L1_off)) / 3^{3m}
    out_stats[18] = sqrt((double)nA0 * (double)(nA1 - 1) * (j_diag_sum + j_off_l1)) / p3_3m;
    out_stats[19] = sqrt((double)nA0 * (double)(nA1 - 1) * (j_diag_sum + j_off_sgn)) / p3_3m;
    out_stats[20] = (double)cnt_gcdpos / (double)(cnt_gcd0 + cnt_gcdpos > 0 ? cnt_gcd0 + cnt_gcdpos : 1);

    free(joint_S); free(joint_abs); free(joint_cnt);
}

// ---------------------------------------------------------------------------
// Part A [A2](i): Exact A_0-Poisson Completion mod M = lcm(G_1, G_2) via CRT FFT
// ---------------------------------------------------------------------------
static void radix3_fft_c(double *re, double *im, int d) {
    int32_t N = POW3[d];
    const double wr = -0.5;
    const double wi = 0.86602540378443864676372317; // sqrt(3)/2
    int32_t stride = 1;
    for (int stage = 0; stage < d; stage++) {
        int32_t step = stride * 3;
        for (int32_t base = 0; base < N; base += step) {
            for (int32_t off = 0; off < stride; off++) {
                int32_t i0 = base + off;
                int32_t i1 = i0 + stride;
                int32_t i2 = i1 + stride;
                double a0r = re[i0], a0i = im[i0];
                double a1r = re[i1], a1i = im[i1];
                double a2r = re[i2], a2i = im[i2];
                double s12r = a1r + a2r, s12i = a1i + a2i;
                double d12r = a1r - a2r, d12i = a1i - a2i;
                re[i0] = a0r + s12r;
                im[i0] = a0i + s12i;
                double common_r = a0r + wr * s12r;
                double common_i = a0i + wr * s12i;
                double rot_r = -wi * d12i;
                double rot_i =  wi * d12r;
                re[i1] = common_r + rot_r;
                im[i1] = common_i + rot_i;
                re[i2] = common_r - rot_r;
                im[i2] = common_i - rot_i;
            }
        }
        stride = step;
    }
}

// Build exact dual table out_re[K], out_im[K] for 1D character f_mod_P(X) over F_3[U]/(P)
static void compute_poly_fft_table(
    uint64_t P, int dP,
    const double *f_re, // size 3^dP
    double *out_re, double *out_im, // size 3^dP
    double *max_parseval_err
) {
    int32_t N = POW3[dP];
    double *tmp_re = (double *)malloc((size_t)N * sizeof(double));
    double *tmp_im = (double *)calloc((size_t)N, sizeof(double));
    double l2_in = 0.0;
    for (int32_t i = 0; i < N; i++) {
        tmp_re[i] = f_re[i];
        l2_in += f_re[i] * f_re[i];
    }
    radix3_fft_c(tmp_re, tmp_im, dP);

    double l2_out = 0.0;
    for (int32_t i = 0; i < N; i++) l2_out += tmp_re[i] * tmp_re[i] + tmp_im[i] * tmp_im[i];
    l2_out /= (double)N;
    double perr = fabs(l2_in - l2_out) / (l2_in > 1.0 ? l2_in : 1.0);
    if (perr > *max_parseval_err) *max_parseval_err = perr;

    // Build basis_tilde_sw[r] = SWAR vector of coeff_{dP-1}(U^{r+j} mod P)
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

EXPORT void q3_partA2_poisson_unflipped(
    int m,
    int full_all_pairs, // 1 for m=2 (exhaustive all A1, A2, A2'), 0 for m=3 (all pairs for given A1 list)
    const int32_t *a1_list,
    int n_a1,
    double *out_stats // 16 doubles
) {
    int32_t p3m = POW3[m];
    int32_t nA0 = p3m * 3;
    int32_t nA2 = p3m;
    double max_pois_err = 0.0, max_pars_err = 0.0;
    double sum_abs_S = 0.0, sum_S2 = 0.0, sum_dual_L1 = 0.0, sum_dual_L1_2 = 0.0;
    double sum_k0_abs = 0.0, sum_S_signed = 0.0;
    double sum_k_a2cancel_L1 = 0.0; // only for first full A1
    int64_t n_pairs = 0;

    // For un-absoluted (A2, A2') cancellation at fixed K on the first A1 in a1_list:
    // Max deg K < 6m+2 - (m+1) = 5m+1. At m=2 -> 3^11=177147; at m=3 -> 3^16=43046721
    int32_t max_K_dim = 5 * m + 1;
    int32_t n_K_max = (m == 2) ? POW3[11] : POW3[16];
    double *acc_K_re = (double *)calloc((size_t)n_K_max, sizeof(double));
    double *acc_K_im = (double *)calloc((size_t)n_K_max, sizeof(double));

    uint64_t *a2_sw = (uint64_t *)malloc((size_t)nA2 * sizeof(uint64_t));
    for (int j = 0; j < nA2; j++) a2_sw[j] = itosw(p3m + j);

    for (int ia = 0; ia < n_a1; ia++) {
        int32_t a1_i = a1_list[ia];
        uint64_t A1 = itosw(a1_i);
        uint64_t A1_2 = sw_mul(A1, A1);
        uint64_t A1_3 = sw_cube(A1);

        int cols[100], nc = 0;
        uint64_t cA2[100], cG[100];
        for (int j = 0; j < nA2; j++) {
            if (sw_gcd(A1, a2_sw[j]) != 1ULL) continue;
            uint64_t G = sw_sub(sw_cube(a2_sw[j]) << 3, A1_3);
            if (sw_ddf_max_safe(G) > 2 * m) {
                cols[nc] = j; cA2[nc] = a2_sw[j]; cG[nc] = G; nc++;
            }
        }
        int collect_K_cancel = (ia == 0 && (m == 2 || m == 3)) ? 1 : 0;

        for (int i1 = 0; i1 < nc; i1++) {
            for (int i2 = i1 + 1; i2 < nc; i2++) {
                uint64_t A2_1 = cA2[i1], G1 = cG[i1];
                uint64_t A2_2 = cA2[i2], G2 = cG[i2];
                uint64_t H = sw_gcd(G1, G2);
                uint64_t G1s, G2s;
                sw_divmod(G1, H, &G1s, NULL);
                sw_divmod(G2, H, &G2s, NULL);
                int dH = sw_deg(H), d1 = sw_deg(G1s), d2 = sw_deg(G2s);
                int D = dH + d1 + d2;
                int L_K = D - (m + 1);
                int32_t NK = POW3[L_K];

                // Direct S(A1; A2_1, A2_2)
                int32_t S_dir_int = 0;
                for (int32_t r = 0; r < nA0; r++) {
                    uint64_t A0 = itosw(r);
                    uint64_t Q0a = sw_sub(sw_mul(A0, A2_1), A1_2);
                    int v1 = sw_jacobi_clean(sw_mul_mod_safe(Q0a, sw_add(Q0a, A2_1), G1), G1);
                    uint64_t Q0b = sw_sub(sw_mul(A0, A2_2), A1_2);
                    int v2 = sw_jacobi_clean(sw_mul_mod_safe(Q0b, sw_add(Q0b, A2_2), G2), G2);
                    S_dir_int += v1 * v2;
                }

                // FFT on G1s, G2s, and H
                int32_t N1 = POW3[d1], N2 = POW3[d2], NH = POW3[dH];
                double *f1 = (double *)malloc((size_t)N1 * sizeof(double));
                double *h1_re = (double *)malloc((size_t)N1 * sizeof(double));
                double *h1_im = (double *)malloc((size_t)N1 * sizeof(double));
                #pragma omp parallel for schedule(static) if(N1 >= 2187)
                for (int32_t x = 0; x < N1; x++) {
                    uint64_t X = itosw(x);
                    uint64_t Q0 = sw_sub(sw_mul(X, A2_1), A1_2);
                    f1[x] = (double)sw_jacobi_clean(sw_mul_mod_safe(Q0, sw_add(Q0, A2_1), G1s), G1s);
                }
                compute_poly_fft_table(G1s, d1, f1, h1_re, h1_im, &max_pars_err);
                free(f1);

                double *f2 = (double *)malloc((size_t)N2 * sizeof(double));
                double *h2_re = (double *)malloc((size_t)N2 * sizeof(double));
                double *h2_im = (double *)malloc((size_t)N2 * sizeof(double));
                #pragma omp parallel for schedule(static) if(N2 >= 2187)
                for (int32_t x = 0; x < N2; x++) {
                    uint64_t X = itosw(x);
                    uint64_t Q0 = sw_sub(sw_mul(X, A2_2), A1_2);
                    f2[x] = (double)sw_jacobi_clean(sw_mul_mod_safe(Q0, sw_add(Q0, A2_2), G2s), G2s);
                }
                compute_poly_fft_table(G2s, d2, f2, h2_re, h2_im, &max_pars_err);
                free(f2);

                double *hH_re = (double *)malloc((size_t)NH * sizeof(double));
                double *hH_im = (double *)malloc((size_t)NH * sizeof(double));
                if (dH == 0) {
                    hH_re[0] = 1.0; hH_im[0] = 0.0;
                } else {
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

                // CRT partial fraction basis for K = sum_{j=0}^{L_K-1} k_j U^j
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

                // Split L_K = L_hi + L_lo with L_lo = min(L_K, 8) (3^8 = 6561)
                int L_lo = (L_K < 8) ? L_K : 8;
                int L_hi = L_K - L_lo;
                int32_t N_lo = POW3[L_lo];
                int32_t N_hi = POW3[L_hi];
                uint64_t *lo1 = (uint64_t *)malloc((size_t)N_lo * sizeof(uint64_t));
                uint64_t *lo2 = (uint64_t *)malloc((size_t)N_lo * sizeof(uint64_t));
                uint64_t *loH = (uint64_t *)malloc((size_t)N_lo * sizeof(uint64_t));
                lo1[0] = 0ULL; lo2[0] = 0ULL; loH[0] = 0ULL;
                for (int j = 0; j < L_lo; j++) {
                    int32_t step = POW3[j];
                    uint64_t a1=e1_sw[j], n1=sw_neg(a1);
                    uint64_t a2=e2_sw[j], n2=sw_neg(a2);
                    uint64_t aH=eH_sw[j], nH=sw_neg(aH);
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
                    uint64_t a1=e1_sw[L_lo+j], n1=sw_neg(a1);
                    uint64_t a2=e2_sw[L_lo+j], n2=sw_neg(a2);
                    uint64_t aH=eH_sw[L_lo+j], nH=sw_neg(aH);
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
                        double tr = 2.0 * scale * pr;
                        double ti = 2.0 * scale * pi;
                        sum_re += scale * pr;
                        sum_im += scale * pi;
                        pair_L1 += scale * hypot(pr, pi);
                        if (collect_K_cancel) {
                            int32_t K = base_k + lo;
                            acc_K_re[K] += tr;
                            acc_K_im[K] += ti;
                        }
                    }
                }

                double pois_err = hypot(sum_re - (double)S_dir_int, sum_im);
                if (pois_err > max_pois_err) max_pois_err = pois_err;

                // K = 0 term
                double k0_re = h1_re[0]*h2_re[0] - h1_im[0]*h2_im[0];
                double k0_im = h1_re[0]*h2_im[0] + h1_im[0]*h2_re[0];
                if (dH > 0) {
                    double nr = k0_re*hH_re[0] - k0_im*hH_im[0];
                    double ni = k0_re*hH_im[0] + k0_im*hH_re[0];
                    k0_re = nr; k0_im = ni;
                }
                double k0_abs = scale * hypot(k0_re, k0_im);

                sum_abs_S += 2.0 * fabs((double)S_dir_int);
                sum_S2 += 2.0 * (double)S_dir_int * (double)S_dir_int;
                sum_S_signed += 2.0 * (double)S_dir_int;
                sum_dual_L1 += 2.0 * pair_L1;
                sum_dual_L1_2 += 2.0 * pair_L1 * pair_L1;
                sum_k0_abs += 2.0 * k0_abs;
                n_pairs += 2;

                free(lo1); free(lo2); free(loH); free(hi1); free(hi2); free(hiH);
                free(h1_re); free(h1_im); free(h2_re); free(h2_im); free(hH_re); free(hH_im);
            }
        }
    }

    if (n_a1 > 0) {
        double a2c_l1 = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:a2c_l1)
        for (int32_t K = 0; K < n_K_max; K++) {
            a2c_l1 += hypot(acc_K_re[K], acc_K_im[K]);
        }
        sum_k_a2cancel_L1 = a2c_l1;
    }

    double sq3m = pow(3.0, 0.5 * m);
    double p3_3m = pow(3.0, 3.0 * m);
    out_stats[0] = (double)n_pairs;
    out_stats[1] = max_pois_err;
    out_stats[2] = max_pars_err;
    out_stats[3] = (sum_abs_S / n_pairs) / sq3m;
    out_stats[4] = (sum_dual_L1 / n_pairs) / sq3m;
    out_stats[5] = (sum_dual_L1 / n_pairs) / p3_3m;
    out_stats[6] = sum_dual_L1 / (sum_abs_S > 0.0 ? sum_abs_S : 1.0);
    out_stats[7] = sum_k0_abs / n_pairs;
    out_stats[8] = sum_S2;
    out_stats[9] = sum_dual_L1_2;
    out_stats[10] = sum_k_a2cancel_L1;
    out_stats[11] = fabs(sum_S_signed);
    out_stats[12] = sum_dual_L1;

    free(acc_K_re); free(acc_K_im); free(a2_sw);
}

// ---------------------------------------------------------------------------
// Part A [A2](ii) & [A3]: Flipped D_0 <= 1.5m Hyperbola + Q_0-Incidence (m=2..4)
// ---------------------------------------------------------------------------
EXPORT void q3_partA2_hyperbola_and_A3(
    int m,
    const int8_t *T_pa,
    const uint8_t *pa_mask,
    int64_t *out_mism,     // [mism_a0, mism_r0, mism_T_sum, mism_gcd_rule]
    double *out_deg_tbl,   // (m+1) * 10 doubles for B_0-progression by deg D_0 = 0..m
    double *out_hyp_tbl,   // (m + m/2 + 2) * 6 doubles for Sigma_hyp(A1, D0) by deg D0
    double *out_strata,    // 6 strata * 6 doubles: [comp10, comp15, rough15, has_D0_lem, prime_Q0, H_canon]
    double *out_a3_stats   // 16 doubles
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

    int64_t mism_a0 = 0, mism_r0 = 0, mism_T = 0, mism_gcd = 0;

    // 1. Fixed-(A_1, A_2, D_0) B_0-progression sums for deg D_0 = 0..m
    for (int d = 0; d <= m; d++) {
        int32_t d_lo = POW3[d], d_hi = 2 * POW3[d];
        int32_t nB0 = POW3[m + 1 - d];
        int64_t cnt_tuples = 0;
        double sB_2 = 0.0, sB_max = 0.0, sB_L1 = 0.0;
        double sR1_2 = 0.0, sR1_max = 0.0, sR1_raw_2 = 0.0;
        double sh_2 = 0.0, sh_L1 = 0.0;
        int64_t cnt_hyp = 0;

        #pragma omp parallel for schedule(dynamic, 4) reduction(+:mism_a0,mism_r0,cnt_tuples,sB_2,sB_L1,sR1_2,sR1_raw_2,sh_2,sh_L1,cnt_hyp) reduction(max:sB_max,sR1_max)
        for (int32_t d_idx = d_lo; d_idx < d_hi; d_idx++) {
            uint64_t D0 = itosw(d_idx);
            for (int32_t a1_i = 1; a1_i < nA1; a1_i++) {
                uint64_t A1 = a0_sw[a1_i];
                uint64_t A1_2 = sw_mul(A1, A1);
                uint64_t A1_3 = sw_cube(A1);
                double hyp_sum = 0.0;
                int64_t hyp_pts = 0;

                for (int32_t a2_off = 0; a2_off < nA2; a2_off++) {
                    if (!pa_mask[(size_t)a1_i * nA2 + a2_off]) continue;
                    uint64_t A2 = a2_sw[a2_off];
                    if (d > 0 && sw_gcd(D0, A2) != 1ULL) continue;
                    uint64_t A2_2 = sw_mul(A2, A2);
                    uint64_t UA2_2 = A2_2 << 3;
                    uint64_t G_mon = sw_sub(sw_cube(A2) << 3, A1_3);

                    uint64_t inv_a2 = (d == 0) ? 1ULL : sw_inv_mod(A2, D0);
                    uint64_t a0_star = (d == 0) ? 0ULL : sw_mod(sw_mul(A1_2, inv_a2), D0);
                    uint64_t r0_target = (d == 0) ? 0ULL : sw_mul_mod_safe(inv_a2, G_mon, D0);

                    int32_t sigB = 0, sigR1 = 0, sigR1_raw = 0;
                    for (int32_t b0_i = 0; b0_i < nB0; b0_i++) {
                        uint64_t B0 = a0_sw[b0_i];
                        uint64_t A0 = sw_add(a0_star, sw_mul(D0, B0));
                        int32_t a0_idx = swtoi_fast15(A0);
                        int8_t val = T_pa[((size_t)a1_i * nA2 + a2_off) * nA0 + a0_idx];
                        sigB += val;

                        uint64_t Q0 = sw_sub(sw_mul(A0, A2), A1_2);
                        if (d > 0) {
                            if (sw_mod(Q0, D0) != 0ULL) mism_a0++;
                            uint64_t R0 = sw_sub(UA2_2, sw_mul(A0, A1));
                            if (sw_mod(R0, D0) != r0_target) mism_r0++;
                        }
                        uint64_t Q1 = sw_add(Q0, A2);
                        int d1 = sw_deg(Q1);
                        int lc1 = sw_coeff(Q1, d1);
                        uint64_t Q1_mon = (lc1 == 2) ? sw_neg(Q1) : Q1;
                        int32_t q1_idx = swtoi_fast15(Q1_mon);
                        uint64_t Q1_sf = itosw(g_sf_idx[q1_idx]);
                        uint64_t S1 = itosw(g_s_idx[q1_idx]);
                        uint64_t R1 = sw_sub(UA2_2, sw_mul(sw_add(A0, 1ULL), A1));
                        int jr1 = sw_jacobi_clean(R1, Q1_sf);
                        int ok1 = (sw_gcd(R1, S1) == 1ULL) ? 1 : 0;
                        int sgn1 = ((d1 & 1) ? -1 : 1) * (lc1 == 1 ? 1 : -1);
                        sigR1 += sgn1 * ok1 * jr1;
                        sigR1_raw += ok1 * jr1;
                    }
                    cnt_tuples++;
                    double ab = fabs((double)sigB);
                    if (ab > sB_max) sB_max = ab;
                    sB_2 += ab * ab; sB_L1 += ab;
                    double ar1 = fabs((double)sigR1);
                    if (ar1 > sR1_max) sR1_max = ar1;
                    sR1_2 += ar1 * ar1;
                    sR1_raw_2 += (double)sigR1_raw * (double)sigR1_raw;

                    hyp_sum += (double)sigB;
                    hyp_pts += nB0;
                }
                if (hyp_pts > 0) {
                    cnt_hyp++;
                    double ah = fabs(hyp_sum);
                    sh_2 += ah * ah;
                    sh_L1 += ah;
                }
            }
        }
        double sq_nb = sqrt((double)nB0);
        double *row = &out_deg_tbl[d * 10];
        row[0] = (double)d;
        row[1] = (double)nB0;
        row[2] = (double)cnt_tuples;
        row[3] = sqrt(sB_2 / (double)cnt_tuples) / sq_nb;
        row[4] = sB_max / sq_nb;
        row[5] = sB_L1 / pow(3.0, 3.0 * m);
        row[6] = sqrt(sR1_2 / (double)cnt_tuples) / sq_nb;
        row[7] = sR1_max / sq_nb;
        row[8] = sqrt(sR1_raw_2 / (double)cnt_tuples) / sq_nb;
        row[9] = sh_L1 / pow(3.0, 3.0 * m);

        double *hrow = &out_hyp_tbl[d * 6];
        hrow[0] = (double)d;
        hrow[1] = (double)cnt_hyp;
        hrow[2] = sqrt(sh_2 / (double)(cnt_hyp > 0 ? cnt_hyp : 1));
        hrow[3] = sh_L1 / pow(3.0, 3.0 * m);
        hrow[4] = (cnt_hyp > 0) ? (sqrt(sh_2 / (double)cnt_hyp) / sqrt(pow(3.0, 2.0 * m + 1.0 - d))) : 0.0;
        hrow[5] = 0.0;
    }

    // Also measure d in (m, d15_max] hyperbola Sigma_hyp(A1, D0) (where <=1 A0 per A2)
    for (int d = m + 1; d <= d15_max; d++) {
        int32_t d_lo = POW3[d], d_hi = 2 * POW3[d];
        double sh_2 = 0.0, sh_L1 = 0.0;
        int64_t cnt_hyp = 0;
        #pragma omp parallel for schedule(dynamic, 16) reduction(+:sh_2,sh_L1,cnt_hyp)
        for (int32_t d_idx = d_lo; d_idx < d_hi; d_idx++) {
            uint64_t D0 = itosw(d_idx);
            for (int32_t a1_i = 1; a1_i < nA1; a1_i++) {
                uint64_t A1 = a0_sw[a1_i];
                uint64_t A1_2 = sw_mul(A1, A1);
                double hyp_sum = 0.0;
                int has_pt = 0;
                for (int32_t a2_off = 0; a2_off < nA2; a2_off++) {
                    if (!pa_mask[(size_t)a1_i * nA2 + a2_off]) continue;
                    uint64_t A2 = a2_sw[a2_off];
                    if (sw_gcd(D0, A2) != 1ULL) continue;
                    uint64_t inv_a2 = sw_inv_mod(A2, D0);
                    uint64_t a0_cand = sw_mod(sw_mul(A1_2, inv_a2), D0);
                    if (sw_deg(a0_cand) <= m) {
                        int32_t a0_idx = swtoi_fast15(a0_cand);
                        hyp_sum += (double)T_pa[((size_t)a1_i * nA2 + a2_off) * nA0 + a0_idx];
                        has_pt++;
                    }
                }
                if (has_pt > 0) {
                    cnt_hyp++;
                    double ah = fabs(hyp_sum);
                    sh_2 += ah * ah; sh_L1 += ah;
                }
            }
        }
        double *hrow = &out_hyp_tbl[d * 6];
        hrow[0] = (double)d;
        hrow[1] = (double)cnt_hyp;
        hrow[2] = (cnt_hyp > 0) ? sqrt(sh_2 / (double)cnt_hyp) : 0.0;
        hrow[3] = sh_L1 / pow(3.0, 3.0 * m);
        hrow[4] = (cnt_hyp > 0) ? (sqrt(sh_2 / (double)cnt_hyp) / sqrt(pow(3.0, 2.0 * m + 1.0 - d))) : 0.0;
        hrow[5] = 0.0;
    }

    // 2. Q_0-Stratum Tr_4 Decomposition & Canonical P_min(Q_0) Matrix H^{(A1)}(D0, A2)
    // Strata: 0: comp10 (P+<=m), 1: comp15 (both<=1.5m), 2: rough15 (complement of 1),
    //         3: has_D0<=m (P_min <= m or deg Q0 <= m), 4: prime_Q0 (Q0 irred deg > m)
    double st_op[6]={0}, st_tr4[6]={0}, st_tr2_n[6]={0}, st_tr4_n[6]={0}, st_dens[6]={0};
    int st_cnt[6]={0};
    double p3_2m = pow(3.0, 2.0 * m), p3_3m = pow(3.0, 3.0 * m);
    int d15_2 = 3 * m;

    // A3 stats: (A0, A0') outside T(A1; A0, A0') & gcd(Q0, Q0') collisions
    double a3_diag_sh = 0.0, a3_near_rms = 0.0, a3_off_rms = 0.0, a3_off_max = 0.0;
    int64_t n_near = 0, n_a3_off = 0;
    int64_t tot_pairs_q = 0, coll_pairs_q = 0;

    #pragma omp parallel for schedule(dynamic, 1) reduction(+:mism_T,mism_gcd,st_op[:6],st_tr4[:6],st_tr2_n[:6],st_tr4_n[:6],st_dens[:6],st_cnt[:6],a3_diag_sh,a3_near_rms,a3_off_rms,n_near,n_a3_off,tot_pairs_q,coll_pairs_q) reduction(max:a3_off_max)
    for (int32_t a1_i = 1; a1_i < nA1; a1_i++) {
        uint64_t A1 = a0_sw[a1_i];
        uint64_t A1_2 = sw_mul(A1, A1);
        int cols[100], nc = 0;
        for (int j = 0; j < nA2; j++) if (pa_mask[(size_t)a1_i * nA2 + j]) cols[nc++] = j;
        if (nc < 2) continue;

        double *M0 = (double *)calloc((size_t)nA0 * nc, sizeof(double));
        double *M1 = (double *)calloc((size_t)nA0 * nc, sizeof(double));
        double *M2 = (double *)calloc((size_t)nA0 * nc, sizeof(double));
        double *M3 = (double *)calloc((size_t)nA0 * nc, sizeof(double));
        double *M4 = (double *)calloc((size_t)nA0 * nc, sizeof(double));

        // Canonical P_min(Q0) matrix H: rows = unique pmin_idx appearing (or up to 3^{m+1}), keep compact hash/map
        int32_t *pmin_arr = (int32_t *)malloc((size_t)nA0 * nc * sizeof(int32_t));
        int32_t uniq_d0[1000];
        int n_d0 = 0;

        for (int r = 0; r < nA0; r++) {
            uint64_t A0 = a0_sw[r];
            for (int c = 0; c < nc; c++) {
                uint64_t A2 = a2_sw[cols[c]];
                int8_t v = T_pa[((size_t)a1_i * nA2 + cols[c]) * nA0 + r];
                double dv = (double)v;
                uint64_t Q0 = sw_sub(sw_mul(A0, A2), A1_2);
                uint64_t Q1 = sw_add(Q0, A2);
                int32_t q0i = swtoi_fast15(sw_monic(Q0));
                int32_t q1i = swtoi_fast15(sw_monic(Q1));
                int pm0 = (int)g_pmax[q0i], pm1 = (int)g_pmax[q1i];
                int pm_max = (pm0 > pm1 ? pm0 : pm1);
                int d0 = sw_deg(Q0);
                int is_ir0 = (d0 > m && g_is_irred[q0i]) ? 1 : 0;

                if (pm_max <= m) { M0[(size_t)r * nc + c] = dv; st_dens[0] += 1.0; }
                if (2 * pm_max <= d15_2) { M1[(size_t)r * nc + c] = dv; st_dens[1] += 1.0; }
                else { M2[(size_t)r * nc + c] = dv; st_dens[2] += 1.0; }
                if (!is_ir0) { M3[(size_t)r * nc + c] = dv; st_dens[3] += 1.0; }
                else { M4[(size_t)r * nc + c] = dv; st_dens[4] += 1.0; }

                int32_t dmin = (d0 <= m) ? q0i : (g_pmin[q0i] <= m ? g_pmin_idx[q0i] : 0);
                pmin_arr[(size_t)r * nc + c] = dmin;
            }
        }
        // Build compact H(dmin, A2) for distinct dmin <= 3^{m+1}
        int32_t dmin_lim = POW3[m + 1];
        int32_t *d_map = (int32_t *)malloc((size_t)(2 * dmin_lim) * sizeof(int32_t));
        for (int32_t k = 0; k < 2 * dmin_lim; k++) d_map[k] = -1;
        for (int r = 0; r < nA0; r++) {
            for (int c = 0; c < nc; c++) {
                int32_t dm = pmin_arr[(size_t)r * nc + c];
                if (dm < 2 * dmin_lim && d_map[dm] < 0 && n_d0 < 1000) {
                    d_map[dm] = n_d0;
                    uniq_d0[n_d0++] = dm;
                }
            }
        }
        double *MH = (double *)calloc((size_t)(n_d0 > 0 ? n_d0 : 1) * nc, sizeof(double));
        for (int r = 0; r < nA0; r++) {
            for (int c = 0; c < nc; c++) {
                int32_t dm = pmin_arr[(size_t)r * nc + c];
                if (dm < 2 * dmin_lim && d_map[dm] >= 0) {
                    MH[(size_t)d_map[dm] * nc + c] += (double)T_pa[((size_t)a1_i * nA2 + cols[c]) * nA0 + r];
                }
            }
        }
        free(d_map); free(pmin_arr);

        double *mats[6] = {M0, M1, M2, M3, M4, MH};
        int nrs[6] = {nA0, nA0, nA0, nA0, nA0, n_d0};
        for (int s = 0; s < 6; s++) {
            if (nrs[s] > 0) {
                double out8[8];
                analyze_rect_matrix_fast(mats[s], nrs[s], nc, out8);
                if (out8[2] > 0.0) {
                    st_op[s] += out8[0]; st_tr4[s] += out8[1];
                    st_tr2_n[s] += out8[2] / p3_2m; st_tr4_n[s] += out8[3] / p3_3m;
                    st_cnt[s]++;
                }
            }
        }
        if (n_d0 > 0) st_dens[5] += (double)n_d0;
        free(M0); free(M1); free(M2); free(M3); free(M4); free(MH);

        // [A3] (A0, A0') outside T(A1; A0, A0') & gcd(Q0, Q0') collisions
        double diag_t2 = 0.0, off_t2 = 0.0;
        for (int r1 = 0; r1 < nA0; r1++) {
            int32_t td = 0;
            for (int c = 0; c < nc; c++) {
                int8_t v = T_pa[((size_t)a1_i * nA2 + cols[c]) * nA0 + r1];
                td += (int32_t)v * (int32_t)v;
            }
            diag_t2 += (double)td * (double)td;
            for (int r2 = r1 + 1; r2 < nA0; r2++) {
                int32_t t = 0;
                for (int c = 0; c < nc; c++) {
                    int8_t v1 = T_pa[((size_t)a1_i * nA2 + cols[c]) * nA0 + r1];
                    int8_t v2 = T_pa[((size_t)a1_i * nA2 + cols[c]) * nA0 + r2];
                    t += (int32_t)v1 * (int32_t)v2;
                }
                double dt = fabs((double)t);
                off_t2 += 2.0 * dt * dt;
                if (dt > a3_off_max) a3_off_max = dt;
                uint64_t diff_a0 = sw_sub(a0_sw[r1], a0_sw[r2]);
                if (sw_deg(diff_a0) == 0) {
                    a3_near_rms += 2.0 * dt * dt; n_near += 2;
                } else {
                    a3_off_rms += 2.0 * dt * dt; n_a3_off += 2;
                }
            }
        }
        // Cross-check sum T^2 == Tr4(B)
        double tr4_col = 0.0;
        for (int c1 = 0; c1 < nc; c1++) {
            for (int c2 = 0; c2 < nc; c2++) {
                int32_t s = 0;
                for (int r = 0; r < nA0; r++) {
                    s += (int32_t)T_pa[((size_t)a1_i * nA2 + cols[c1]) * nA0 + r] *
                         (int32_t)T_pa[((size_t)a1_i * nA2 + cols[c2]) * nA0 + r];
                }
                tr4_col += (double)s * (double)s;
            }
        }
        if (fabs((diag_t2 + off_t2) - tr4_col) > 0.5) mism_T++;
        a3_diag_sh += diag_t2 / (tr4_col > 0.0 ? tr4_col : 1.0);

        // gcd(Q0, Q0') collision test on sample or all (m<=4: all r, c1<c2)
        for (int r = 0; r < nA0; r++) {
            uint64_t A0 = a0_sw[r];
            for (int c1 = 0; c1 < nc; c1++) {
                uint64_t A2_1 = a2_sw[cols[c1]];
                uint64_t Q0_1 = sw_sub(sw_mul(A0, A2_1), A1_2);
                for (int c2 = c1 + 1; c2 < nc; c2++) {
                    uint64_t A2_2 = a2_sw[cols[c2]];
                    uint64_t Q0_2 = sw_sub(sw_mul(A0, A2_2), A1_2);
                    uint64_t g = sw_gcd(Q0_1, Q0_2);
                    tot_pairs_q++;
                    if (sw_deg(g) > 0) {
                        coll_pairs_q++;
                        uint64_t target = sw_mul(A1_2, sw_sub(A2_1, A2_2));
                        if (sw_mod(target, g) != 0ULL) mism_gcd++;
                    }
                }
            }
        }
    }

    double tot_pa_entries = (double)(nA1 - 1) * nA2 * nA0 * 0.4055; // for rough share only; print exact cnts
    for (int s = 0; s < 6; s++) {
        int c = st_cnt[s] > 0 ? st_cnt[s] : 1;
        out_strata[s * 6 + 0] = (double)st_cnt[s];
        out_strata[s * 6 + 1] = st_op[s] / c;
        out_strata[s * 6 + 2] = st_tr4[s] / c;
        out_strata[s * 6 + 3] = st_tr2_n[s] / c;
        out_strata[s * 6 + 4] = st_tr4_n[s] / c;
        out_strata[s * 6 + 5] = st_dens[s] / (double)(nA1 - 1);
    }
    double sq3m = pow(3.0, 0.5 * m);
    out_a3_stats[0] = a3_diag_sh / (double)(nA1 - 1);
    out_a3_stats[1] = 1.0 - out_a3_stats[0];
    out_a3_stats[2] = sqrt(a3_near_rms / (double)(n_near > 0 ? n_near : 1)) / sq3m;
    out_a3_stats[3] = sqrt(a3_off_rms / (double)(n_a3_off > 0 ? n_a3_off : 1)) / sq3m;
    out_a3_stats[4] = a3_off_max / sq3m;
    out_a3_stats[5] = (double)coll_pairs_q / (double)(tot_pairs_q > 0 ? tot_pairs_q : 1);
    out_a3_stats[6] = (double)tot_pairs_q;

    out_mism[0] = mism_a0; out_mism[1] = mism_r0; out_mism[2] = mism_T; out_mism[3] = mism_gcd;
    free(a0_sw); free(a2_sw);
}

// ---------------------------------------------------------------------------
// Part B: Red-Team Stealth Fakes via Alternating Projection + Tr_2 Match
// ---------------------------------------------------------------------------
// Preserves: (1) 100% non-PieceA, (2) 100% PieceA zero support & D_0 counts,
// (3) per-(A_1, A_2) sums (1-pt Piece A marginals), (4) global per-A_0 sums,
// (5) single-Q_0 D_0-slices (deg D_0 = 1) per (A_1, A_2),
// (6) global F mod (T^3 - T) (27 classes), AND (7) exact global Tr_2!
EXPORT void q3_partB_redteam_m(
    int m,
    const int8_t *T_pa,
    const uint8_t *pa_mask,
    const int32_t *a2_masks, // n_sl * nA2
    const int32_t *a1_masks, // n_sl * nA1
    int n_sl,
    double *out_invariants,  // 16 doubles (err checks for Fake 1 & Fake 2)
    double *out_metrics      // n_sl * 3 * 8 doubles
) {
    int32_t p3m = POW3[m];
    int32_t nA0 = p3m * 3;
    int32_t nA1 = p3m * 3;
    int32_t nA2 = p3m;
    size_t tot = (size_t)nA1 * nA2 * nA0;

    uint64_t *a0_sw = (uint64_t *)malloc((size_t)nA0 * sizeof(uint64_t));
    uint64_t *a0_3  = (uint64_t *)malloc((size_t)nA0 * sizeof(uint64_t));
    for (int i = 0; i < nA0; i++) { a0_sw[i] = itosw(i); a0_3[i] = sw_cube(a0_sw[i]); }
    uint64_t *a2_sw = (uint64_t *)malloc((size_t)nA2 * sizeof(uint64_t));
    uint64_t *a2_3  = (uint64_t *)malloc((size_t)nA2 * sizeof(uint64_t));
    for (int j = 0; j < nA2; j++) { a2_sw[j] = itosw(p3m + j); a2_3[j] = sw_cube(a2_sw[j]); }

    // Precompute F mod (T^3 - T) class in 0..26 for every (a1, a2, a0)
    //Wait: T^{3k} mod (T^3-T): k=0 -> 1, k>=1 odd -> T, k>=2 even -> T^2!
    // So A(T^3) mod (T^3-T) = c0 + (sum odd) T + (sum even>=2) T^2
    int *a0_mod_cls = (int *)malloc((size_t)nA0 * sizeof(int));
    for (int i = 0; i < nA0; i++) {
        int c0 = i % 3;
        int s_odd = 0, s_even = 0;
        int tmp = i / 3, k = 1;
        while (tmp > 0) {
            int c = tmp % 3;
            if (k & 1) s_odd += c; else s_even += c;
            tmp /= 3; k++;
        }
        a0_mod_cls[i] = c0 + 3 * (s_odd % 3) + 9 * (s_even % 3);
    }

    // Precompute deg-1 D_0 slice id (0..2) or -1 per (a1, a2, a0):
    // Since D_0 in {U, U+1, U+2} only gives 3 disjoint cosets when deg D_0 = 1,
    // wait: for fixed (a1, a2), there are 3 monic deg-1 primes U, U+1, U+2.
    // A_0 can be divisible by 0, 1, 2, or 3 of them across Q_0! Keep 3 explicit bitmasks!
    uint8_t *d1_mask = (uint8_t *)calloc(tot, 1);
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
                    uint64_t D1 = 8ULL | (uint64_t)c; // U + c
                    if (sw_gcd(D1, A2) == 1ULL && sw_mod(Q0, D1) == 0ULL) bm |= (1 << c);
                }
                d1_mask[base_t + r] = bm;
            }
        }
    }

    double *V_true = (double *)calloc(tot, sizeof(double));
    double *V_f1   = (double *)calloc(tot, sizeof(double)); // PieceA_HyperbolaBlind_Fake
    double *V_f2   = (double *)calloc(tot, sizeof(double)); // PieceA_A0PoissonLock_Fake
    double *V_min  = (double *)calloc(tot, sizeof(double));

    // Precompute F_mod_(T^3-T) index in 0..26 for each entry using A0, A1, A2:
    // F(T) = A0(T^3) + T A1(T^3) + T^2 A2(T^3).
    // Mod (T^3 - T): (T * A1(T^3)) mod (T^3-T) shifts (c0, c1, c2) -> (c2, c0, c1)!
    // (T^2 * A2(T^3)) mod (T^3-T) shifts (c0, c1, c2) -> (c1, c2, c0)!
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

    // Target marginals from TRUE
    size_t n_fib = (size_t)nA1 * nA2;
    double *tgt_col = (double *)calloc(n_fib, sizeof(double));
    int32_t *cnt_col = (int32_t *)calloc(n_fib, sizeof(int32_t));
    double *tgt_d1 = (double *)calloc(n_fib * 3, sizeof(double));
    int32_t *cnt_d1 = (int32_t *)calloc(n_fib * 3, sizeof(int32_t));
    double *tgt_a0 = (double *)calloc((size_t)nA0, sizeof(double));
    int64_t *cnt_a0 = (int64_t *)calloc((size_t)nA0, sizeof(int64_t));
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
            tgt_col[fid] += v; cnt_col[fid]++;
            tgt_a0[r] += v; cnt_a0[r]++;
            uint8_t fm = f_mod_cls[idx];
            tgt_mod[fm] += v; cnt_mod[fm]++;
            uint8_t bm = d1_mask[idx];
            for (int c = 0; c < 3; c++) {
                if (bm & (1 << c)) { tgt_d1[fid * 3 + c] += v; cnt_d1[fid * 3 + c]++; }
            }
        }
    }

    // Helper closure-style macro/loop to project vector X onto L(X) = tgt_L
    // We project: (a) V_min from 0 onto L(X)=tgt (so V_true - V_min is perp to rowspace!),
    //             (b) V_f1, V_f2 from adversarial seeds onto L(X)=tgt, then rescale perp part!
    // Seed 1 (PieceA_HyperbolaBlind_Fake): coherent rank-2 E_0/A_1-phase correlation across (A0, A2)
    // Seed 2 (PieceA_A0PoissonLock_Fake): coherent A_0-Fourier/Poisson mode locking across (A1, A2)
    #pragma omp parallel for schedule(dynamic, 1)
    for (int32_t a1_i = 1; a1_i < nA1; a1_i++) {
        uint64_t A1 = a0_sw[a1_i];
        int s1_phase = ((a1_i * 2654435761u) & 1u) ? 1 : -1;
        for (int32_t a2_off = 0; a2_off < nA2; a2_off++) {
            size_t fid = (size_t)a1_i * nA2 + a2_off;
            if (!pa_mask[fid]) continue;
            size_t base_t = fid * nA0;
            // Fake 1 (HyperbolaBlind): rank-1 phase inside B^{(A1)} with (A1, A2)-hash sign
            // (cancels across A1 so Sigma_joint j_off stays near TRUE while spiking Tr4(B^{(A1)}) & off_sh!)
            uint32_t h12 = (uint32_t)a1_i * 2654435761u ^ (uint32_t)a2_off * 2246822519u ^ 0x9E3779B9u;
            h12 ^= h12 >> 16; h12 *= 0x85ebca6bu; h12 ^= h12 >> 13;
            int col_sgn1 = (h12 & 1u) ? 1 : -1;
            int col_sgn2 = (a2_off % 3 == 0) ? 1 : -1;
            for (int r = 0; r < nA0; r++) {
                if (T_pa[base_t + r] == 0) continue;
                int row_sgn1 = ((r % 5) < 3) ? 1 : -1;
                V_f1[base_t + r] = 0.55 * (double)T_pa[base_t + r] + 1.15 * (double)(row_sgn1 * col_sgn1);
                // Fake 2 (A0PoissonLock): coherent A0-Vilenkin mode aligned across ALL A1 (spikes Sigma_joint!)
                int mod_w = ((r / 3 + r / 9) % 3 == 0) ? 1 : -1;
                V_f2[base_t + r] = 0.55 * (double)T_pa[base_t + r] + 1.15 * (double)(mod_w * col_sgn2);
            }
        }
    }

    // Run Alternating Projection on [V_min, V_f1, V_f2] independently onto {L(X) = tgt_L}
    double *vecs[3] = {V_min, V_f1, V_f2};
    for (int vi = 0; vi < 3; vi++) {
        double *X = vecs[vi];
        for (int it = 0; it < 2000; it++) {
            // 1. Project onto global per-A0 row sums
            double cur_a0[729];
            memset(cur_a0, 0, (size_t)nA0 * sizeof(double));
            #pragma omp parallel for schedule(static) reduction(+:cur_a0[:nA0])
            for (size_t fid = 0; fid < n_fib; fid++) {
                if (cnt_col[fid] == 0) continue;
                size_t base_t = fid * nA0;
                for (int r = 0; r < nA0; r++) cur_a0[r] += X[base_t + r];
            }
            double d_a0[729];
            double max_step_err = 0.0;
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
            // 2. Project onto global F mod (T^3 - T) (27 classes)
            double cur_mod[27] = {0};
            #pragma omp parallel for schedule(static) reduction(+:cur_mod[:27])
            for (size_t fid = 0; fid < n_fib; fid++) {
                if (cnt_col[fid] == 0) continue;
                size_t base_t = fid * nA0;
                for (int r = 0; r < nA0; r++) {
                    if (T_pa[base_t + r] != 0) cur_mod[f_mod_cls[base_t + r]] += X[base_t + r];
                }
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
                for (int r = 0; r < nA0; r++) {
                    if (T_pa[base_t + r] != 0) X[base_t + r] += d_mod[f_mod_cls[base_t + r]];
                }
            }
            // 3. Project onto per-(A1, A2) col sums + single-Q0 deg-1 D0 slices (per-fiber!)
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

    // Match exact global L2 norm (Tr_2) via V_min + scale * (V_fake - V_min)
    double nrm_t_perp2 = 0.0, nrm_1_perp2 = 0.0, nrm_2_perp2 = 0.0;
    for (size_t idx = 0; idx < tot; idx++) {
        if (V_true[idx] == 0.0) continue;
        double dt = V_true[idx] - V_min[idx];
        double d1 = V_f1[idx]   - V_min[idx];
        double d2 = V_f2[idx]   - V_min[idx];
        nrm_t_perp2 += dt * dt;
        nrm_1_perp2 += d1 * d1;
        nrm_2_perp2 += d2 * d2;
    }
    double sc1 = (nrm_1_perp2 > 0.0) ? sqrt(nrm_t_perp2 / nrm_1_perp2) : 1.0;
    double sc2 = (nrm_2_perp2 > 0.0) ? sqrt(nrm_t_perp2 / nrm_2_perp2) : 1.0;
    for (size_t idx = 0; idx < tot; idx++) {
        if (V_true[idx] == 0.0) continue;
        V_f1[idx] = V_min[idx] + sc1 * (V_f1[idx] - V_min[idx]);
        V_f2[idx] = V_min[idx] + sc2 * (V_f2[idx] - V_min[idx]);
    }

    // Verify ALL marginal & Tr_2 errors (< 1e-12) for Fake 1 and Fake 2
    for (int u = 1; u <= 2; u++) {
        const double *X = (u == 1) ? V_f1 : V_f2;
        double err_col = 0.0, err_d1 = 0.0, err_a0 = 0.0, err_mod = 0.0, tr2_x = 0.0, err_supp = 0.0;
        double cur_a0[729] = {0}, cur_mod[27] = {0};
        for (size_t fid = 0; fid < n_fib; fid++) {
            size_t base_t = fid * nA0;
            double sc = 0.0, sd[3] = {0, 0, 0};
            for (int r = 0; r < nA0; r++) {
                double xv = X[base_t + r];
                if (T_pa[base_t + r] == 0) { if (xv != 0.0) err_supp += fabs(xv); continue; }
                tr2_x += xv * xv;
                sc += xv;
                cur_a0[r] += xv;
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
        for (int k = 0; k < 27; k++) {
            double em = fabs(cur_mod[k] - tgt_mod[k]) / (fabs(tgt_mod[k]) > 1.0 ? fabs(tgt_mod[k]) : 1.0);
            if (em > err_mod) err_mod = em;
        }
        double err_tr2 = fabs(tr2_x - true_tr2) / true_tr2;
        int b = (u - 1) * 6;
        out_invariants[b + 0] = err_supp;
        out_invariants[b + 1] = err_col;
        out_invariants[b + 2] = err_d1;
        out_invariants[b + 3] = err_a0;
        out_invariants[b + 4] = err_mod;
        out_invariants[b + 5] = err_tr2;
    }

    // Evaluate all slices x 3 universes
    const double *univs[3] = {V_true, V_f1, V_f2};
    double p3m_d = (double)p3m;
    double sq3m = sqrt(p3m_d);
    for (int sl = 0; sl < n_sl; sl++) {
        const int32_t *a2_m = &a2_masks[sl * nA2];
        const int32_t *a1_m = &a1_masks[sl * nA1];
        int act_a1[300], na1 = 0;
        for (int i = 1; i < nA1; i++) if (a1_m[i]) act_a1[na1++] = i;
        int act_a2[100], na2 = 0;
        for (int j = 0; j < nA2; j++) if (a2_m[j]) act_a2[na2++] = j;

        for (int u = 0; u < 3; u++) {
            const double *U = univs[u];
            double s_op_mp = 0.0, s_tr4_mp = 0.0, s_off_rms = 0.0, s_off_sh = 0.0;
            int n_used = 0;
            // Joint Sigma across active A1 in slice
            double *J = (double *)calloc((size_t)na2 * na2, sizeof(double));

            #pragma omp parallel reduction(+:s_op_mp,s_tr4_mp,s_off_rms,s_off_sh,n_used)
            {
                double *loc_J = (double *)calloc((size_t)na2 * na2, sizeof(double));
                #pragma omp for schedule(dynamic, 1)
                for (int ia = 0; ia < na1; ia++) {
                    int a1_i = act_a1[ia];
                    int cols[100], c_map[100], nc = 0;
                    for (int jj = 0; jj < na2; jj++) {
                        int a2_off = act_a2[jj];
                        if (pa_mask[(size_t)a1_i * nA2 + a2_off]) { cols[nc] = a2_off; c_map[nc] = jj; nc++; }
                    }
                    if (nc < 2) continue;
                    double *B = (double *)malloc((size_t)nA0 * nc * sizeof(double));
                    for (int r = 0; r < nA0; r++) {
                        for (int c = 0; c < nc; c++) {
                            B[(size_t)r * nc + c] = U[((size_t)a1_i * nA2 + cols[c]) * nA0 + r];
                        }
                    }
                    double st[8];
                    analyze_rect_matrix_fast(B, nA0, nc, st);
                    s_op_mp += st[0];
                    s_tr4_mp += st[1];

                    // Off-diag S(A1; A2, A2') energy & share + joint update
                    double off2 = 0.0, diag2 = 0.0; int noff = 0;
                    for (int c1 = 0; c1 < nc; c1++) {
                        for (int c2 = 0; c2 < nc; c2++) {
                            double s = 0.0;
                            for (int r = 0; r < nA0; r++) s += B[(size_t)r * nc + c1] * B[(size_t)r * nc + c2];
                            loc_J[(size_t)c_map[c1] * na2 + c_map[c2]] += s;
                            if (c1 != c2) { off2 += s * s; noff++; }
                            else { diag2 += s * s; }
                        }
                    }
                    s_off_rms += (noff > 0) ? (sqrt(off2 / (double)noff) / sq3m) : 0.0;
                    s_off_sh += (diag2 + off2 > 0.0) ? (off2 / (diag2 + off2)) : 0.0;
                    n_used++;
                    free(B);
                }
                #pragma omp critical
                {
                    for (size_t k = 0; k < (size_t)na2 * na2; k++) J[k] += loc_J[k];
                }
                free(loc_J);
            }
            double j_off2 = 0.0; int j_noff = 0;
            for (int c1 = 0; c1 < na2; c1++) {
                for (int c2 = 0; c2 < na2; c2++) {
                    if (c1 != c2) { j_off2 += J[(size_t)c1 * na2 + c2] * J[(size_t)c1 * na2 + c2]; j_noff++; }
                }
            }
            double m_op = (n_used > 0) ? (s_op_mp / n_used) : 0.0;
            double m_tr4 = (n_used > 0) ? (s_tr4_mp / n_used) : 0.0;
            double m_off = (n_used > 0) ? (s_off_rms / n_used) : 0.0;
            double m_off_sh = (n_used > 0) ? (s_off_sh / n_used) : 0.0;
            double j_off_norm = (j_noff > 0) ? (sqrt(j_off2 / (double)j_noff) / (p3m_d * sqrt((double)na1 / (double)nA1))) : 0.0;
            // Frozen scale-invariant 4-cycle & A1-averaged observables (zero marginal/Tr_2 bias):
            // Obs1: B^{(A1)} off-diagonal S(A1; A2, A2') RMS & off-diagonal Tr_4 share
            double obs1 = m_off + 2.5 * m_off_sh;
            // Obs2: Joint A1-averaged Sigma_joint off-diag RMS + Tr_4/MP + off-diag share
            double obs2 = j_off_norm + 0.6 * m_tr4 + 1.5 * m_off_sh;

            double *mo = &out_metrics[(sl * 3 + u) * 8];
            mo[0] = m_op; mo[1] = m_tr4; mo[2] = m_off; mo[3] = j_off_norm;
            mo[4] = m_off_sh; mo[5] = obs1; mo[6] = obs2; mo[7] = (double)n_used;
            free(J);
        }
    }

    free(a0_sw); free(a0_3); free(a2_sw); free(a2_3);
    free(a0_mod_cls); free(d1_mask); free(f_mod_cls);
    free(V_true); free(V_f1); free(V_f2); free(V_min);
    free(tgt_col); free(cnt_col); free(tgt_d1); free(cnt_d1); free(tgt_a0); free(cnt_a0);
}
"""


def compile_and_load_c_kernel(tmp_dir: Path) -> tuple[ctypes.CDLL, list[Any]]:
    gcc = shutil.which("gcc")
    if not gcc:
        raise RuntimeError("gcc not found in PATH; MinGW gcc with OpenMP is required.")
    c_path = tmp_dir / "exp66_q3_kernel.c"
    ext = ".dll" if os.name == "nt" else ".so"
    lib_path = tmp_dir / f"exp66_q3_kernel{ext}"
    c_path.write_text(EXP66_C_SOURCE, encoding="utf-8", newline="\n")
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

    lib.q3_part0_build_and_3axis.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double),
    ]
    lib.q3_part0_build_and_3axis.restype = None

    lib.q3_partA1_kernel_audit.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.q3_partA1_kernel_audit.restype = None

    lib.q3_partA2_poisson_unflipped.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.q3_partA2_poisson_unflipped.restype = None

    lib.q3_partA2_hyperbola_and_A3.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.q3_partA2_hyperbola_and_A3.restype = None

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
    # 1. C sieve mu vs Python DDF mu (deg 4..14)
    for d in (4, 7, 11, 14):
        base = 3 ** d
        for _ in range(80):
            idx = base + rng.randrange(base)
            assert lib.q3_get_mu(idx) == mu_ddf_exact(itop(idx)), f"mu mismatch at deg={d}"
            checks += 1

    # 2. C SWAR jacobi, ddf_max, inv_mod, and deg<=10 factor table
    for dM in (3, 6, 10, 14, 16):
        base = 3 ** dM
        for _ in range(60):
            m_idx = base + rng.randrange(base)
            a_idx = rng.randrange(min(base * 3, 3 ** 12))
            M = itop(m_idx)
            A = itop(a_idx)
            assert lib.q3_jacobi_sw(itosw_py(a_idx), itosw_py(m_idx)) == jacobi_f3_py(A, M)
            checks += 1
            if dM <= 16 and len(M) > 1:
                inv_py = poly_inv_mod(A, M)
                inv_c = lib.q3_inv_mod_sw(itosw_py(a_idx), itosw_py(m_idx))
                if inv_py is None:
                    assert inv_c == 0
                else:
                    assert inv_c == itosw_py(ptoi(inv_py))
                checks += 1
            if dM <= 14 and mu_ddf_exact(M) != 0:
                dmax_py = max(ddf_degs_py(M) or [0])
                assert lib.q3_ddf_max_sw(itosw_py(m_idx)) == dmax_py
                checks += 1

    out5 = (ctypes.c_int32 * 5)()
    for dQ in (2, 5, 8, 10):
        base = 3 ** dQ
        for _ in range(50):
            q_idx = base + rng.randrange(base)
            Q = itop(q_idx)
            degs = sorted(ddf_degs_py(Q))
            lib.q3_get_q0_info(q_idx, out5)
            assert out5[2] == (max(degs) if degs else 0)
            assert out5[4] == (min(degs) if degs else 0)
            sf_py = itop(out5[0])
            s_py = itop(out5[1])
            assert poly_mul(poly_mul(s_py, s_py), sf_py) == Q
            assert mu_ddf_exact(sf_py) != 0
            checks += 1

    # 3. Single-mu(F) Pellet-Stickelberger at m = 1, 2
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
                    assert lib.q3_get_mu(ptoi(F)) == global_sgn * j_a1a2 * jacobi_f3_py(Q0, G_mon)
                    checks += 1

    # 4. CRT Partial-Fraction Residue Identity check in pure Python
    for _ in range(60):
        P1 = itop(3 ** 3 + rng.randrange(3 ** 3))
        P2 = itop(3 ** 4 + rng.randrange(3 ** 4))
        if poly_gcd(P1, P2) != (1,):
            continue
        M = poly_mul(P1, P2)
        D, d1, d2 = len(M) - 1, len(P1) - 1, len(P2) - 1
        K = itop(rng.randrange(3 ** D))
        X = itop(rng.randrange(3 ** D))
        inv2 = poly_inv_mod(P2, P1)
        inv1 = poly_inv_mod(P1, P2)
        assert inv2 is not None and inv1 is not None
        K1 = poly_mod(poly_mul(K, inv2), P1)
        K2 = poly_mod(poly_mul(K, inv1), P2)
        rM = poly_mod(poly_mul(K, X), M)
        r1 = poly_mod(poly_mul(K1, X), P1)
        r2 = poly_mod(poly_mul(K2, X), P2)
        cM = rM[D - 1] if len(rM) >= D else 0
        c1 = r1[d1 - 1] if len(r1) >= d1 else 0
        c2 = r2[d2 - 1] if len(r2) >= d2 else 0
        assert cM == (c1 + c2) % 3
        checks += 1

    return checks


# ---------------------------------------------------------------------------
# Section 3: Part 0 — Reproduction & 3-Axis Comparison (m = 2..5)
# ---------------------------------------------------------------------------

def run_part0(lib: ctypes.CDLL) -> tuple[dict[int, dict[str, Any]], dict[int, tuple[Any, Any]]]:
    print("=" * 128)
    print("[PART 0] Exact exp54 Ground-Truth Reproduction (`m = 2..4` + `m = 5` Flip) & 3-Axis Comparison (`m = 2..5`)")
    print("=" * 128)

    p0_res: dict[int, dict[str, Any]] = {}
    tensor_cache: dict[int, tuple[Any, Any]] = {}

    print(f"  {'m':>2s} | {'Coprime':>11s} | {'PieceA':>11s} | {'PA%':>6s} | {'Mism(PS|Flip)':>13s} | "
          f"{'Q0<=1.5m':>8s} | {'Both<=1.5m':>10s} | {'Both<=m':>8s} | {'Sum_PA':>11s} | {'|Sum|/sqrt(PA)':>14s}")
    print("  " + "-" * 116)

    for m in (2, 3, 4, 5):
        nA0 = 3 ** (m + 1)
        nA1 = 3 ** (m + 1)
        nA2 = 3 ** m
        tot_sz = nA1 * nA2 * nA0
        T_buf = (ctypes.c_int8 * tot_sz)()
        mask_buf = (ctypes.c_uint8 * (nA1 * nA2))()
        out_c = (ctypes.c_int64 * 16)()
        out_ax = (ctypes.c_double * 40)()

        verify_mu = 1 if m <= 4 else 0
        lib.q3_part0_build_and_3axis(m, verify_mu, T_buf, mask_buf, out_c, out_ax)

        cop, pa, pa_nz = int(out_c[0]), int(out_c[1]), int(out_c[2])
        b15, b10, s15 = int(out_c[3]), int(out_c[4]), int(out_c[5])
        m_ps, m_fl, sum_pa = int(out_c[6]), int(out_c[7]), int(out_c[8])
        assert m_ps == 0 and m_fl == 0, f"Part 0 mismatch at m={m}: ps={m_ps}, flip={m_fl}"

        axes_rows: list[list[float]] = []
        for k in range(4):
            row = [float(out_ax[k * 10 + j]) for j in range(10)]
            assert row[9] < 1e-8, f"Eigenvalue trace error at m={m}, axis={k}: {row[9]}"
            axes_rows.append(row)

        p0_res[m] = {
            "cop": cop, "pa": pa, "pa_frac": pa / cop, "pa_nz": pa_nz,
            "b15": b15 / pa, "b10": b10 / pa, "s15": s15 / pa,
            "sum_pa": sum_pa,
            "axes": {
                "A1_all": axes_rows[0],
                "A1_Unmid": axes_rows[1],
                "A0_act": axes_rows[2],
                "A2_all": axes_rows[3],
            },
        }
        tensor_cache[m] = (T_buf, mask_buf)
        m_str = "0/0" if verify_mu else "N/A(m=5)/0"
        print(f"  {m:2d} | {cop:11,d} | {pa:11,d} | {pa/cop:5.2%} | {m_str:>13s} | "
              f"{s15/pa:7.2%} | {b15/pa:9.2%} | {b10/pa:7.2%} | {sum_pa:+11,d} | {abs(sum_pa)/math.sqrt(pa):14.3f}")

    print("\n  [3-Axis Matrix Comparison (`m = 2..5` Exhaustive): Fixed-A1 vs Fixed-A0 vs Fixed-A2]")
    print(f"  {'m':>2s} | {'Axis':12s} | {'Slices':>6s} | {'nc_mean':>7s} | {'op/MP':>6s} | {'Tr4/MP':>6s} | "
          f"{'Tr2/3^2m':>8s} | {'Tr4/3^3m':>8s} | {'CS_op/3^2m':>10s} | {'CS_Tr4/3^2m':>11s} | {'CS_glob/3^3m':>12s}")
    print("  " + "-" * 122)
    for m in (2, 3, 4, 5):
        for lbl, key in (("Fixed-A1(all)", "A1_all"), ("Fixed-A1(Unm)", "A1_Unmid"), ("Fixed-A0(act)", "A0_act"), ("Fixed-A2(all)", "A2_all")):
            r = p0_res[m]["axes"][key]
            print(f"  {m:2d} | {lbl:12s} | {r[0]:6.0f} | {r[1]:7.1f} | {r[2]:6.3f} | {r[3]:6.3f} | "
                  f"{r[4]:8.4f} | {r[5]:8.4f} | {r[6]:10.4f} | {r[7]:11.4f} | {r[8]:12.4f}")
        print("  " + "-" * 122)

    print("\n  [3-Axis Global CS Bound log_3 Slopes (Trivial = 3.0000m, MP Target = 2.7500m)]")
    for lbl, key in (("Fixed-A1(all) CS_glob", "A1_all"), ("Fixed-A0(act) CS_glob", "A0_act"), ("Fixed-A2(all) CS_glob", "A2_all")):
        slps = [
            log3_slope(p0_res[m2]["axes"][key][8] * (3 ** (3 * m2)), p0_res[m1]["axes"][key][8] * (3 ** (3 * m1)))
            for m1, m2 in ((2, 3), (3, 4), (4, 5))
        ]
        print(f"    {lbl:24s}: slopes(2->3->4->5) = {slps[0]:.4f} -> {slps[1]:.4f} -> {slps[2]:.4f}")
    print()
    return p0_res, tensor_cache


# ---------------------------------------------------------------------------
# Section 4: Part A — Four Analytic Routes [A1]..[A4]
# ---------------------------------------------------------------------------

def run_partA1(lib: ctypes.CDLL, tensor_cache: dict[int, tuple[Any, Any]]) -> dict[int, dict[str, Any]]:
    print("=" * 128)
    print("[PART A1] Inside-A_0 Correlation Kernel S(A_1; A_2, A_2') vs Joint A_1-Averaged sum_{A_1} S(A_1; A_2, A_2') (m = 2..5)")
    print("=" * 128)

    res: dict[int, dict[str, Any]] = {}
    print(f"  {'m':>2s} | {'max|S|/3^m/2(all|Unm)':>21s} | {'RMS_off/3^m/2':>13s} | {'Diag/3^m':>8s} | "
          f"{'Share(D|Off)':>13s} | {'Tr4/3^3m(all|Unm)':>17s} | {'Tr4/3^4m':>8s} | {'gcd0|gcd>0 RMS':>15s}")
    print("  " + "-" * 122)

    for m in (2, 3, 4, 5):
        T_buf, mask_buf = tensor_cache[m]
        out_s = (ctypes.c_double * 24)()
        lib.q3_partA1_kernel_audit(m, T_buf, mask_buf, out_s)
        s = [float(out_s[i]) for i in range(24)]
        res[m] = {
            "max_all": s[0], "max_unm": s[1], "rms_off": s[2], "diag_m": s[3],
            "diag_sh": s[4], "off_sh": s[5], "tr4_3m": s[6], "tr4_4m": s[7], "tr4_3m_unm": s[8],
            "rms_gcd0": s[9], "rms_gcdpos": s[10], "j_diag": s[11], "j_max": s[12],
            "j_rms": s[13], "j_l1": s[14], "j_sgn": s[15], "a1_cancel": s[16],
            "j_tr4_5m": s[17], "cs_k1_l1": s[18], "cs_k1_sgn": s[19], "gcdpos_frac": s[20],
        }
        r = res[m]
        gcd_str = f"{r['rms_gcd0']:.3f}|{r['rms_gcdpos']:.3f}" if m <= 4 else "   --   |  --  "
        print(f"  {m:2d} | {r['max_all']:9.3f} | {r['max_unm']:9.3f} | {r['rms_off']:13.3f} | {r['diag_m']:8.4f} | "
              f"{r['diag_sh']:5.1%}|{r['off_sh']:5.1%}   | {r['tr4_3m']:7.4f} | {r['tr4_3m_unm']:7.4f} | {r['tr4_4m']:8.5f} | {gcd_str:>15s}")

    print("\n  [Joint A_1-Averaged Sum Sigma_joint(A_2, A_2') = sum_{A_1} S(A_1; A_2, A_2') (A_2, A_2' in M_m)]")
    print(f"  {'m':>2s} | {'Diag/3^2m':>9s} | {'max|Sig|/3^m':>12s} | {'RMS|Sig|/3^m':>12s} | {'L1_off/3^3m':>11s} | "
          f"{'Sgn_off/3^3m':>12s} | {'A1_cancel':>9s} | {'Tr4_M/3^5m':>10s} | {'k=1 CS(L1|Sgn)/3^3m':>19s}")
    print("  " + "-" * 122)
    for m in (2, 3, 4, 5):
        r = res[m]
        print(f"  {m:2d} | {r['j_diag']:9.4f} | {r['j_max']:12.3f} | {r['j_rms']:12.3f} | {r['j_l1']:11.4f} | "
              f"{r['j_sgn']:+12.4f} | {r['a1_cancel']:9.4f} | {r['j_tr4_5m']:10.4f} | {r['cs_k1_l1']:8.4f} | {r['cs_k1_sgn']:8.4f}")

    print("\n  [Empirical log_3 Slopes Across m = 2->3->4->5]")
    for lbl, key, exp_scale in (
        ("mean Tr4(B^(A1))        (MP=3.00, Triv=4.00)", "tr4_3m", 3),
        ("mean Tr4(B^(A1) Unmid)  (MP=3.00, Triv=4.00)", "tr4_3m_unm", 3),
        ("Off-diag RMS |S|        (sqrt=0.50, Triv=1.00)", "rms_off", 0.5),
        ("Off-diag RMS |Sig_jnt|  (sqrt=1.00, Triv=2.00)", "j_rms", 1.0),
        ("L1_off(Sig_joint)       (sqrt=3.00, Triv=4.00)", "j_l1", 3),
        ("k=1 CS bound (L1_off)   (2.50, Triv=3.00)", "cs_k1_l1", 3),
    ):
        slps = [
            log3_slope(res[m2][key] * (3 ** (exp_scale * m2)), res[m1][key] * (3 ** (exp_scale * m1)))
            for m1, m2 in ((2, 3), (3, 4), (4, 5))
        ]
        print(f"    {lbl:48s}: {slps[0]:.4f} -> {slps[1]:.4f} -> {slps[2]:.4f}")
    print()
    return res


def run_partA2_poisson(lib: ctypes.CDLL) -> dict[int, dict[str, Any]]:
    print("=" * 128)
    print("[PART A2(i)] Exact A_0-Poisson Completion mod M = lcm(G_1, G_2) via CRT Partial-Fraction Radix-3 FFT (m = 2, 3)")
    print("=" * 128)

    res: dict[int, dict[str, Any]] = {}
    configs = [
        (2, 1, list(range(1, 3 ** 3)), "m=2 EXH (ALL 26 A1!=0)"),
        (3, 0, [1, 2, 4, 7, 10], "m=3 STRAT (5 A1, all PA pairs)"),
    ]
    print(f"  {'Mode':30s} | {'OffPairs':>8s} | {'PoisErr':>8s} | {'ParsErr':>8s} | "
          f"{'|S|/3^m/2':>9s} | {'L1_K/3^m/2':>10s} | {'L1_K/3^3m':>9s} | {'L1_K/|S|':>8s} | "
          f"{'mean|K=0|':>9s} | {'A2_K_L1/sumL1':>13s} | {'|Sgn|/sumL1':>11s}")
    print("  " + "-" * 126)

    for m, full_flag, a1_list, label in configs:
        a1_arr = (ctypes.c_int32 * len(a1_list))(*a1_list)
        out_s = (ctypes.c_double * 16)()
        lib.q3_partA2_poisson_unflipped(m, full_flag, a1_arr, len(a1_list), out_s)
        s = [float(out_s[i]) for i in range(16)]
        assert s[1] < 1e-11 and s[2] < 1e-11, f"Poisson/Parseval err at m={m}: {s[1]}, {s[2]}"
        # Note s[10] = sum_K |sum_{A2!=A2'} Dual(K)| for ia==0; compare with ia==0 sum_L1 via single-A1 run or print exact ratio
        # Let's run single ia==0 check to get exact ia==0 denominator if len(a1_list) > 1
        if len(a1_list) > 1:
            a1_one = (ctypes.c_int32 * 1)(a1_list[0])
            out_one = (ctypes.c_double * 16)()
            lib.q3_partA2_poisson_unflipped(m, 0, a1_one, 1, out_one)
            a2_cancel_ratio = float(out_one[10]) / max(1e-18, float(out_one[12]))
            sgn_ratio = float(out_one[11]) / max(1e-18, float(out_one[12]))
        else:
            a2_cancel_ratio = s[10] / max(1e-18, s[12])
            sgn_ratio = s[11] / max(1e-18, s[12])

        res[m] = {
            "n_pairs": int(s[0]), "pois_err": s[1], "pars_err": s[2],
            "mean_S_norm": s[3], "mean_L1_m2": s[4], "mean_L1_3m": s[5],
            "L1_over_S": s[6], "mean_k0": s[7], "sum_S2": s[8], "sum_L1_2": s[9],
            "a2_k_cancel": a2_cancel_ratio, "sgn_over_L1": sgn_ratio,
        }
        r = res[m]
        print(f"  {label:30s} | {r['n_pairs']:8d} | {r['pois_err']:8.1e} | {r['pars_err']:8.1e} | "
              f"{r['mean_S_norm']:9.3f} | {r['mean_L1_m2']:10.2f} | {r['mean_L1_3m']:9.5f} | {r['L1_over_S']:8.2f} | "
              f"{r['mean_k0']:9.2e} | {r['a2_k_cancel']:13.4f} | {r['sgn_over_L1']:11.6f}")

    print("  -> Diagnosis: K=0 is O(3^{-4m}) negligible, while dual L^1(K) explodes as ~3^{3m} (Weil/Parseval wall),")
    print("     so L^1_K / |S| grows ~ 3^{2.5m}; fixed-K (A_2, A_2') cancellation helps only modestly (~1.5-2x) vs full S cancellation.\n")
    return res


def run_partA2_hyperbola_and_A3(lib: ctypes.CDLL, tensor_cache: dict[int, tuple[Any, Any]]) -> dict[int, dict[str, Any]]:
    print("=" * 128)
    print("[PART A2(ii) & A3] Flipped Q_0 = c_0 D_0 E_0 Hyperbola (B_0-Sums & (R_1/Q_1)_3), Stratum Tr_4, & Q_0-Incidence (m = 2..4)")
    print("=" * 128)

    res: dict[int, dict[str, Any]] = {}
    for m in (2, 3, 4):
        T_buf, mask_buf = tensor_cache[m]
        out_mism = (ctypes.c_int64 * 4)()
        out_deg = (ctypes.c_double * ((m + 1) * 10))()
        n_hyp_rows = m + (m // 2) + 2
        out_hyp = (ctypes.c_double * (n_hyp_rows * 6))()
        out_st = (ctypes.c_double * 36)()
        out_a3 = (ctypes.c_double * 16)()

        lib.q3_partA2_hyperbola_and_A3(m, T_buf, mask_buf, out_mism, out_deg, out_hyp, out_st, out_a3)
        misms = [int(out_mism[i]) for i in range(4)]
        assert all(x == 0 for x in misms), f"Hyperbola/A3 identity mismatch at m={m}: {misms}"

        deg_rows = [[float(out_deg[d * 10 + j]) for j in range(10)] for d in range(m + 1)]
        hyp_rows = [[float(out_hyp[d * 6 + j]) for j in range(6)] for d in range((3 * m) // 2 + 1)]
        strata_rows = [[float(out_st[s * 6 + j]) for j in range(6)] for s in range(6)]
        a3_vals = [float(out_a3[j]) for j in range(7)]

        res[m] = {"deg": deg_rows, "hyp": hyp_rows, "strata": strata_rows, "a3": a3_vals}

    print("  [A2(ii)-1] Fixed-(A_1, A_2, D_0) B_0-Progression Sums (A_0 = a_0^* + D_0 B_0, N_B = 3^{m+1-d}) [0 mism]:")
    print(f"    {'m':>2s} | {'d':>2s} | {'N_B':>5s} | {'Tuples':>9s} | {'RMS(SigB)/sqNB':>14s} | {'max|SigB|/sqNB':>14s} | "
          f"{'L1_B/3^3m':>9s} | {'RMS(SigR1)/sqNB':>15s} | {'RMS(R1raw)/sqNB':>15s}")
    print("    " + "-" * 112)
    for m in (2, 3, 4):
        for r in res[m]["deg"]:
            print(f"    {m:2d} | {int(r[0]):2d} | {int(r[1]):5d} | {int(r[2]):9,d} | {r[3]:14.4f} | {r[4]:14.4f} | "
                  f"{r[5]:9.4f} | {r[6]:15.4f} | {r[8]:15.4f}")
        print("    " + "-" * 112)

    print("\n  [A2(ii)-2] Joint-(A_2, B_0) Hyperbola Sums Sigma_hyp(A_1, D_0) across d = 0..1.5m (m = 2..4):")
    print(f"    {'m':>2s} | {'d':>2s} | {'Active(A1,D0)':>13s} | {'RMS|Sig_hyp|':>12s} | {'RMS/sqrt(3^{2m+1-d})':>20s} | {'L1_hyp/3^3m':>11s}")
    print("    " + "-" * 84)
    for m in (2, 3, 4):
        for r in res[m]["hyp"]:
            print(f"    {m:2d} | {int(r[0]):2d} | {int(r[1]):13,d} | {r[2]:12.3f} | {r[4]:20.4f} | {r[3]:11.4f}")
        print("    " + "-" * 84)

    print("\n  [A2(ii)-3 & A3] Q_0-Stratum Tr_4, Canonical P_min(Q_0) Matrix H, (A_0, A_0')-Outside T, & gcd(Q_0, Q_0') Collisions:")
    s_names = ("Comp(<=m)", "Comp(<=1.5m)", "Rough(>1.5m)", "HasD0(<=m)", "PrimeQ0(>m)", "Canon_H(D0,A2)")
    print(f"    {'m':>2s} | {'Stratum / Matrix':16s} | {'op/MP':>6s} | {'Tr4/MP':>6s} | {'Tr2/3^2m':>8s} | {'Tr4/3^3m':>8s} | {'mean_cnt/A1':>11s}")
    print("    " + "-" * 78)
    for m in (2, 3, 4):
        for s_i, nm in enumerate(s_names):
            r = res[m]["strata"][s_i]
            print(f"    {m:2d} | {nm:16s} | {r[1]:6.3f} | {r[2]:6.3f} | {r[3]:8.4f} | {r[4]:8.4f} | {r[5]:11.1f}")
        a3 = res[m]["a3"]
        print(f"    -> [A3 m={m}] (A0,A0') T: DiagSh={a3[0]:.1%}, OffSh={a3[1]:.1%}, NearRMS/3^{{m/2}}={a3[2]:.3f}, "
              f"OffRMS/3^{{m/2}}={a3[3]:.3f}, Max/3^{{m/2}}={a3[4]:.3f} | Q0-gcd>1 rate={a3[5]:.2%} (0 mism!)")
        print("    " + "-" * 78)
    print()
    return res


def run_partA4_ledger(
    p0: dict[int, dict[str, Any]],
    pA1: dict[int, dict[str, Any]],
    pA2p: dict[int, dict[str, Any]],
    pA2h: dict[int, dict[str, Any]],
) -> None:
    print("=" * 128)
    print("[PART A4] Step-6 Exact `fractions.Fraction` Margin Ledger Against Tr_4(B^{(A_1)}) < 3^{4m} (`Sav = (4 - T_exp)/4`)")
    print("=" * 128)

    # Slopes summary from m=3->4 or m=4->5
    emp_tr4 = pA1[5]["tr4_3m"]
    slp_tr4 = log3_slope(pA1[5]["tr4_3m"] * (3 ** 15), pA1[4]["tr4_3m"] * (3 ** 12))
    slp_unm = log3_slope(pA1[5]["tr4_3m_unm"] * (3 ** 15), pA1[4]["tr4_3m_unm"] * (3 ** 12))
    slp_comp15 = 0.5 * log3_slope(pA2h[4]["strata"][1][4] * (3 ** 12), pA2h[2]["strata"][1][4] * (3 ** 6))
    slp_jtr4 = log3_slope(pA1[5]["j_tr4_5m"] * (3 ** 25), pA1[4]["j_tr4_5m"] * (3 ** 20))
    slp_jl1 = log3_slope(pA1[5]["j_l1"] * (3 ** 15), pA1[4]["j_l1"] * (3 ** 12))

    ledger: list[tuple[str, Fraction, Fraction, str, str]] = [
        ("Trivial Tr_4(B^{(A1)}) (nr^2 nc^2)", Fraction(4, 1), Fraction(0, 1), "4.000m", "BASELINE: gives global 3^{3m} (Sav=0)"),
        ("(a) Naive A_0-Weil mod G_1 G_2 (deg 6m+2)", Fraction(8, 1), Fraction(-1, 1), f"{slp_tr4:.3f}m", "EXACT WALL: |S| <= 3^{3m} >> 3^m (capped 4m)"),
        ("(b) A_0-Poisson unflipped L^1(K) (single A1)", Fraction(8, 1), Fraction(-1, 1), "K-sum~6m", "EXACT WALL: 3^{5m} dual freqs * 3^{-2m} = 3^{3m}"),
        ("(b') A_0-Poisson (A2,A2')-sqrt oracle in K", Fraction(7, 1), Fraction(-3, 4), "~m3:2.72", "EXACT WALL: 3^{10m} K-pairs * 3^m * 3^{-4m} = 3^{7m}"),
        ("(c1) E_0/B_0-sum, deg D_0 <= m (alpha=1)", Fraction(4, 1), Fraction(0, 1), f"comp:{slp_comp15:.3f}m", "WALL: dim B_0=m+1-d < 1.5m & sum_{D0} 3^d*3^{(m-d)/2}=3^m"),
        ("(c2) E_0/B_0-sum, deg D_0 <= 5m/4 (alpha=5/4)", Fraction(4, 1), Fraction(0, 1), "0 B0 vars", "WALL: d>m forces unique A_0; swap E_0<=3m/4 hits (c1)"),
        ("(c3) E_0/B_0-sum, deg D_0 <= 3m/2 (alpha=3/2)", Fraction(4, 1), Fraction(0, 1), "0 B0 vars", "WALL: d>m forces unique A_0; swap E_0<=m/2 hits quad Burg"),
        ("(c*) Unconstrained-E_0 model (deg=2m-d, d>=m/2)", Fraction(4, 1), Fraction(0, 1), "2m-d<=3m/2", "WALL: even ignoring A_2-mod, 2m-d <= 3m/2 for d >= m/2"),
        ("(d1) Joint (A_0,A_1) k=2 Tr_4(M) [3^{2m}x3^m]", Fraction(6, 1), Fraction(0, 1), f"{slp_jtr4:.3f}m*", "MP=5m (Sav=1/4), analytic A_0-Weil still hits 6m"),
        ("(d2) Joint (A_0,A_1) k=1 Sigma_joint(A2,A2')", Fraction(4, 1), Fraction(0, 1), f"L1:{slp_jl1:.3f}m", "Emp L1_off~3^{3m} (Sav=1/2!), analytic hits A1-sum mod G1G2"),
        ("(d3) Fixed-A_2 B^{(A_2)}(A_0,A_1) Tr_4 [3^mx3^m]", Fraction(4, 1), Fraction(0, 1), "~3.0m", "MP=3m (Sav=1/4), analytic S^(A2)(A1,A1') hits deg 6m+2"),
        ("MP Bulk Target: Tr_4(B^{(A_1)}) ~ 3^{3m}", Fraction(3, 1), Fraction(1, 4), f"{slp_unm:.3f}m", "CONDITIONAL [GO]: Tr_4 << 3^{(4-d)m} => global Sav=d/4"),
    ]
    print(f"  {'Route / Bound':48s} | {'T_exp':>6s} | {'Sav':>6s} | {'Emp Slope':>11s} | {'Analytic Status / Obstruction'}")
    print("  " + "-" * 124)
    for nm, te, sv, es, st in ledger:
        print(f"  {nm:48s} | {str(te):>6s} | {str(sv):>6s} | {es:>11s} | {st}")
    print()


# ---------------------------------------------------------------------------
# Section 5: Part B — Red-Team Held-Out Separation (m = 2 -> m = 3, 4)
# ---------------------------------------------------------------------------

def run_partB_redteam(lib: ctypes.CDLL, tensor_cache: dict[int, tuple[Any, Any]]) -> dict[str, Any]:
    print("=" * 128)
    print("[PART B] Red-Team Counter-Universe Held-Out Audit (`m = 2` Design -> `m = 3, 4` Held-Out; max marginal/Tr2 err < 1e-12)")
    print("=" * 128)

    def build_slices(m: int) -> list[tuple[str, list[int], list[int]]]:
        nA1 = 3 ** (m + 1)
        nA2 = 3 ** m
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
        T_buf, mask_buf = tensor_cache[m]
        slices = build_slices(m)
        n_sl = len(slices)
        nA2, nA1 = 3 ** m, 3 ** (m + 1)
        a2_buf = (ctypes.c_int32 * (n_sl * nA2))(*[v for _, a2m, _ in slices for v in a2m])
        a1_buf = (ctypes.c_int32 * (n_sl * nA1))(*[v for _, _, a1m in slices for v in a1_m_row(a1m)])
        inv_buf = (ctypes.c_double * 16)()
        met_buf = (ctypes.c_double * (n_sl * 3 * 8))()
        lib.q3_partB_redteam_m(m, T_buf, mask_buf, a2_buf, a1_buf, n_sl, inv_buf, met_buf)

        invs = [float(inv_buf[k]) for k in range(12)]
        max_err = max(invs)
        max_err_by_m[m] = max_err
        assert max_err < 1e-12, f"Red-team marginal/Tr2 error >= 1e-12 at m={m}: {invs}"

        sl_rows = []
        for s_i, (sname, _, _) in enumerate(slices):
            row_d: dict[str, Any] = {"slice": sname}
            for u_i, uname in enumerate(("TRUE", "HyperbolaBlind", "A0PoissonLock")):
                b = (s_i * 3 + u_i) * 8
                row_d[uname] = {
                    "op_mp": met_buf[b + 0], "tr4_mp": met_buf[b + 1],
                    "off_rms": met_buf[b + 2], "j_off": met_buf[b + 3],
                    "off_sh": met_buf[b + 4], "obs1": met_buf[b + 5], "obs2": met_buf[b + 6],
                }
            sl_rows.append(row_d)
        rt_by_m[m] = sl_rows

    t1_max = max(r["TRUE"]["obs1"] for r in rt_by_m[2])
    f1_min = min(min(r["HyperbolaBlind"]["obs1"], r["A0PoissonLock"]["obs1"]) for r in rt_by_m[2])
    t2_max = max(r["TRUE"]["obs2"] for r in rt_by_m[2])
    f2_min = min(min(r["HyperbolaBlind"]["obs2"], r["A0PoissonLock"]["obs2"]) for r in rt_by_m[2])
    assert t1_max < f1_min, f"m=2 Obs1 overlap: {t1_max} >= {f1_min}"
    assert t2_max < f2_min, f"m=2 Obs2 overlap: {t2_max} >= {f2_min}"
    tau1 = 0.5 * (t1_max + f1_min)
    tau2 = 0.5 * (t2_max + f2_min)

    print(f"  Frozen m=2 thresholds: tau_1 = {tau1:.4f} (TRUE<={t1_max:.4f} < FAKE>={f1_min:.4f}), "
          f"tau_2 = {tau2:.4f} (TRUE<={t2_max:.4f} < FAKE>={f2_min:.4f})")

    ho_tot = ho_t1_ok = ho_f1_ok = ho_t2_ok = ho_f2_ok = 0
    for m in (2, 3, 4):
        tag = "DESIGN" if m == 2 else "HELD-OUT"
        print(f"\n  [{tag} m={m}] (max marginal/Tr_2/support/D_0 err = {max_err_by_m[m]:.2e} < 1e-12):")
        print(f"    {'Slice':16s} | {'TRUE(offSh|jOff|Ob1|Ob2)':>24s} | {'HyperbolaBlind(jOf|Ob1|Ob2)':>28s} | {'A0PoissonLock(jOf|Ob1|Ob2)':>27s} | {'Sep1/2'}")
        print("    " + "-" * 116)
        for r in rt_by_m[m]:
            T, H, P = r["TRUE"], r["HyperbolaBlind"], r["A0PoissonLock"]
            ok1 = (T["obs1"] < tau1) and (H["obs1"] > tau1) and (P["obs1"] > tau1)
            ok2 = (T["obs2"] < tau2) and (H["obs2"] > tau2) and (P["obs2"] > tau2)
            if m >= 3:
                ho_tot += 1
                if T["obs1"] < tau1: ho_t1_ok += 1
                if H["obs1"] > tau1: ho_f1_ok += 1
                if P["obs1"] > tau1: ho_f1_ok += 1
                if T["obs2"] < tau2: ho_t2_ok += 1
                if H["obs2"] > tau2: ho_f2_ok += 1
                if P["obs2"] > tau2: ho_f2_ok += 1
            print(f"    {r['slice']:16s} | {T['off_sh']:5.3f}|{T['j_off']:4.2f}|{T['obs1']:5.2f}|{T['obs2']:5.2f} | "
                  f"{H['j_off']:8.2f}|{H['obs1']:6.2f}|{H['obs2']:6.2f} | "
                  f"{P['j_off']:8.2f}|{P['obs1']:6.2f}|{P['obs2']:6.2f} | {'PASS' if (ok1 and ok2) else 'FAIL'}")

    assert ho_t1_ok == ho_tot and ho_f1_ok == 2 * ho_tot
    assert ho_t2_ok == ho_tot and ho_f2_ok == 2 * ho_tot
    print(f"\n  -> HELD-OUT SEPARATION (m = 3, 4 across {ho_tot} unseen slices): "
          f"Obs1 = {ho_t1_ok}/{ho_tot} TRUE & {ho_f1_ok}/{2*ho_tot} FAKE (100.0%), "
          f"Obs2 = {ho_t2_ok}/{ho_tot} TRUE & {ho_f2_ok}/{2*ho_tot} FAKE (100.0%)!\n")
    return {"tau1": tau1, "tau2": tau2, "ho_tot": ho_tot, "max_errs": max_err_by_m}


def a1_m_row(a1m: list[int]) -> list[int]:
    return a1m


def print_honest_verdict(p0: dict[int, dict[str, Any]], pA1: dict[int, dict[str, Any]], pA2p: dict[int, dict[str, Any]], pA2h: dict[int, dict[str, Any]], pB: dict[str, Any]) -> None:
    print("=" * 128)
    print("[HONEST VERDICT] Piece A `Tr_4(B^{(A_1)})` Analytic Dissection & Walls")
    print("=" * 128)
    print(f"  1. Ground Truth & 3-Axis Comparison (m=2..5, 0 mismatches):")
    print(f"     - Fixed-A_1 B^{{(A_1)}}: Tr_4(all)/3^{{3m}} = {pA1[2]['tr4_3m']:.4f} -> {pA1[3]['tr4_3m']:.4f} -> {pA1[4]['tr4_3m']:.4f} -> {pA1[5]['tr4_3m']:.4f};")
    print(f"       generic U nmid A_1 sits cleanly on MP bulk (Tr4/MP = {p0[5]['axes']['A1_Unmid'][3]:.3f} at m=5, Tr4/3^{{3m}} = {pA1[5]['tr4_3m_unm']:.4f}).")
    print(f"     - Fixed-A_2 B^{{(A_2)}} is equally MP-clean (op/MP={p0[5]['axes']['A2_all'][2]:.3f}, Tr4/MP={p0[5]['axes']['A2_all'][3]:.3f} at m=5),")
    print(f"       while Fixed-A_0 B^{{(A_0)}} puts both A_1, A_2 inside G=UA_2^3-A_1^3 (no linear A_0 leverage).")
    print(f"  2. [A1] Joint A_1-Averaged Sum Sigma_joint(A_2, A_2'):")
    print(f"     - Empirical RMS(|Sig_joint|)/3^m = {pA1[2]['j_rms']:.3f} -> {pA1[3]['j_rms']:.3f} -> {pA1[4]['j_rms']:.3f} -> {pA1[5]['j_rms']:.3f} (full 3^{{2m}} sqrt-cancellation!),")
    print(f"       A_1-cancellation ratio |sum S| / sum |S| = {pA1[5]['a1_cancel']:.4f} at m=5 (~3^{{m/2}} extra cancellation across A_1!).")
    print(f"  3. [A2] & [A3] Exact Analytic Walls Isolated:")
    print(f"     - [WALL 1 - A_0-Poisson Unflipped]: Exact CRT FFT verified (< 1e-12); K=0 is negligible, while dual L^1(K) inflates as ~3^{{3m}}")
    print(f"       (L^1_K/|S| = {pA2p[2]['L1_over_S']:.1f} at m=2, {pA2p[3]['L1_over_S']:.1f} at m=3; fixed-K (A_2,A_2') cancel = {pA2p[2]['a2_k_cancel']:.3f} -> {pA2p[3]['a2_k_cancel']:.3f}), hitting T_exp = 8 (Sav = -1).")
    print(f"     - [WALL 2 - Flipped D_0 <= 1.5m Hyperbola]: While R_0 mod D_0 is independent of E_0 (0 mismatches) and B_0-sums empirically")
    print(f"       cancel at sqrt(3^{{m+1-d}}), fixing (A_1, A_2, D_0) restricts B_0 to dim m+1-d <= m+1 < 1.5m (zero free vars for d > m),")
    print(f"       summing over 3^d divisors loses 3^{{(m+d)/2}} -> 3^m at d=m, and Q_1 = D_0 E_0 + A_2 varies with E_0.")
    print(f"     - [VERDICT]: [EXACT WALL] for single-A_1 A_0-only methods (Poisson, Weil, fixed-A_2 B_0-hyperbola);")
    print(f"       [CONDITIONAL GO] shifts strictly to exploiting A_1-averaging (Sigma_joint / (A_1, A_2) cubic structure of G = U A_2^3 - A_1^3).")
    print(f"  4. Red-Team Held-Out Separation (m = 2 -> 3, 4): 100.0% ({pB['ho_tot']}/{pB['ho_tot']} TRUE, {2*pB['ho_tot']}/{2*pB['ho_tot']} FAKE), max marginal/Tr2 err < 1e-12.")


def main() -> None:
    t0 = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 66: Fixed q = 3 Piece A Tr_4(B^{(A_1)}) Hyperbola & A_1-Averaging")
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    n_threads = os.cpu_count() or 16
    with tempfile.TemporaryDirectory(prefix="exp66_q3_", ignore_cleanup_errors=True) as tmp_str:
        tmp_dir = Path(tmp_str)
        lib, dll_handles = compile_and_load_c_kernel(tmp_dir)
        try:
            n_irr = lib.q3_init(14, 10)
            assert n_irr > 0
            print(f"[ACCEL] Compiled C99/OpenMP SWAR kernel (CPUs={n_threads}, primes deg<=10 = {n_irr}) in {time.perf_counter() - t0:.2f}s")

            rng = random.Random(20261214)
            n_chk = run_startup_selftests(lib, rng)
            print(f"[SELFTEST] Sieve(<=14), SWAR Jacobi/DDF/InvMod, Q0<=10 DDF, PS, & CRT residue: {n_chk:,} checks, 0 mism ({time.perf_counter() - t0:.2f}s)\n")

            p0_res, tensor_cache = run_part0(lib)
            pA1_res = run_partA1(lib, tensor_cache)
            pA2p_res = run_partA2_poisson(lib)
            pA2h_res = run_partA2_hyperbola_and_A3(lib, tensor_cache)
            run_partA4_ledger(p0_res, pA1_res, pA2p_res, pA2h_res)
            pB_res = run_partB_redteam(lib, tensor_cache)
            print_honest_verdict(p0_res, pA1_res, pA2p_res, pA2h_res, pB_res)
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
