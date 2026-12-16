#!/usr/bin/env python3
"""
exp56_q3_pieceB_cuberoot_lattice_and_split_bilinear.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 56 (`q = 3`, F_3[T]):
Frontal Assault on `Piece B` (14.72% asymptotic P_1 P_2 R / balanced semiprimes
G(U) = A_1^3 - U A_2^3 = P_1 P_2 with deg P_1 = d_1 in (m, 1.5m] and
deg P_2 = d_2 = 3m+1 - d_1 in [1.5m, 2m)) via Char-3 Cube-Root Lattice
Linearization, A_2^2 Split-Factor Cancellation, Fixed-P_1 Toeplitz Operator
K^{(P_1)}(A_0, A_2), P_1-Fourier Completion, & Global (P_1, P_2) Bilinear Matrix:

1. Part 0 -- Exact Char-3 Cube-Root Lattice Identity & Split-Factor Character
             Collapse (m = 1, 2, 3, 4 exhaustive):
   - Verifies for every irreducible P_1 in P_{d_1} (d_1 in (m, 1.5m], plus
     (3m+1)/2 edge at m = 1, 3) the Frobenius cube-root lattice bijection:
       P_1 | (A_1^3 - U A_2^3) <==> A_1 === r_{P_1} A_2 (mod P_1),
     where r_{P_1} = U^{3^{d_1-1}} mod P_1 and |Lambda(P_1)| ~ 3^{2m - d_1}.
   - Verifies across 100% of ALL Piece B triples for m = 1, 2, 3, 4 (0 mismatches
     against independent F_3[T] Mobius sieve & DDF):
       * Pellet-Stickelberger exact sign +1: mu(F)mu(F+1) = (Q_0 Q_1 / G_mon)_3,
       * Q_0 === A_2(A_0 - r_{P_1}^2 A_2), Q_1 === A_2(A_0 + 1 - r_{P_1}^2 A_2) (mod P_1),
       * Identical cancellation (A_2 / P_1)_3^2 = +1 leaving pure Toeplitz shift
         psi_1(A_0 - r_{P_1}^2 A_2) := ((z(z+1)) / P_1)_3,
       * Split-factor identity mu(F)mu(F+1) = +psi_1(A_0 - r_{P_1}^2 A_2) * psi_2(A_0, A_2).

2. Part 1 -- Fixed-P_1 Toeplitz K^{(P_1)}(A_0, A_2), P_1-Fourier Completion, &
             Global Bilinear Matrix B_PieceB(P_1, P_2) (m = 2, 3, 4, 5):
   - K^{(P_1)}(A_0, A_2) (m = 2..4 exhaustive over all occurring P_1, m = 5
     stratified primes in d_1 = 6, 7): op/MP_edge, A_0-outside CS diagonal
     saving (>= 3^{-(m - d_1/2)} <= 3^{-m/4}), off-diagonal ratio, k=2 Tr_4/MP,
     and m = 2..5 log_3 slopes.
   - Exact radix-3 FFT P_1-Fourier completion of psi_1(A_0 - r_{P_1}^2 A_2),
     z-bucket Parseval CS, and Fourier L^1 vs Toeplitz-alone spectral comparison.
   - Global Piece B prime-pair bilinear matrix B_PieceB(P_1, P_2) (m = 2, 3, 4
     exhaustive, both deg A_0 <= m and monic A_0 in M_m, plus P_1 P_2 R): SVD,
     sparse MP ratio, k=2 Tr_4/MP, P_1-out & P_2-out CS, and log_3 slopes.

3. Part 2 -- Step-6 Exact `fractions.Fraction` Ledger & Red-Team Held-Out
             Separation (m = 2 -> 3, 4):
   - Rigorous Fraction exponent ledger comparing trivial 3m, A_0-outside
     diagonal (2 + beta/2 <= 11/4, Sav >= 1/4), split-factor off-diagonal Weil
     mod P_1 P_2 P_2', P_1-Fourier completion, K^{(P_1)} Tr_4, B_PieceB(P_1, P_2)
     bilinear averaging, and exp31 5/8 wall.
   - Red-Team stealth fakes (`PieceB_SplitBlind_Fake`, `CubeRoot_PhaseLock_Fake`)
     matching 100% of ALL non-Piece B fibers (plus Piece B1, ~85.28% asymp),
     100% of squarefree support, and 100% of 1-pt marginals (0 mismatches) while
     breaking Piece B cancellation, achieving 100.0% held-out separation (m = 2 -> 3, 4).
"""

from __future__ import annotations

import _ctypes
import atexit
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
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


# ---------------------------------------------------------------------------
# Section 0: Pure-Python F_3[T] Reference Arithmetic & Exact Diagnostics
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
    if a[-1] == 1:
        return a
    return tuple((2 * c) % 3 for c in a)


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


def chi3_elem(x: int) -> int:
    r = x % 3
    return 0 if r == 0 else (1 if r == 1 else -1)


def jacobi_f3_py(u: Poly, p: Poly) -> int:
    """Quadratic Jacobi symbol (u / p)_3 for monic p in F_3[U]."""
    if len(p) <= 1:
        return 1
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


def res_inf_coeff(r: Poly, M: Poly) -> int:
    dM = len(M) - 1
    if dM <= 0:
        return 0
    rm = poly_mod(r, M)
    return rm[dM - 1] if len(rm) == dM else 0


def ddf_degs_py(f: Poly) -> list[int]:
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
            w, _ = poly_divmod(w, g)
            xq = poly_mod(xq, w)
            for _ in range(dg // k):
                degs.append(k)
        k += 1
    if len(w) > 1:
        degs.append(len(w) - 1)
    degs.sort()
    return degs


def ddf_factor_sqf_py(f: Poly) -> list[Poly]:
    w = poly_monic(f)
    if len(w) <= 1:
        return []
    xp: Poly = (0, 1)
    xq: Poly = xp
    facs: list[Poly] = []
    rng = random.Random(20261215)
    k = 1
    while len(w) - 1 >= 2 * k:
        xq = poly_mod(poly_frob3(xq), w)
        g = poly_gcd(w, poly_sub(xq, poly_mod(xp, w)))
        dg = len(g) - 1
        if dg > 0:
            w, _ = poly_divmod(w, g)
            xq = poly_mod(xq, w)
            if dg == k:
                facs.append(g)
            else:
                stack = [g]
                exp = (3 ** k - 1) // 2
                while stack:
                    h = stack.pop()
                    if len(h) - 1 == k:
                        facs.append(h)
                        continue
                    while True:
                        a = poly_trim([rng.randrange(3) for _ in range(len(h) - 1)])
                        if not a:
                            continue
                        g1 = poly_gcd(a, h)
                        if 1 <= len(g1) - 1 < len(h) - 1:
                            q1, _ = poly_divmod(h, g1)
                            stack.append(g1)
                            stack.append(q1)
                            break
                        res: Poly = (1,)
                        b = a
                        e = exp
                        while e > 0:
                            if e & 1:
                                res = poly_mod(poly_mul(res, b), h)
                            b = poly_mod(poly_mul(b, b), h)
                            e >>= 1
                        g2 = poly_gcd(poly_sub(res, (1,)), h)
                        if 1 <= len(g2) - 1 < len(h) - 1:
                            q2, _ = poly_divmod(h, g2)
                            stack.append(g2)
                            stack.append(q2)
                            break
        k += 1
    if len(w) > 1:
        facs.append(w)
    return sorted(facs, key=lambda p: (len(p), ptoi(p)))


def mu_ddf_exact(f: Poly) -> int:
    w = poly_monic(f)
    if len(w) == 0:
        return 0
    if len(w) == 1:
        return 1
    xp: Poly = (0, 1)
    xq: Poly = xp
    om = 0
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
            xq = poly_mod(xq, w)
            om += dg // k
        k += 1
    if len(w) > 1:
        om += 1
    return -1 if (om & 1) else 1


def frob_cuberoot_prime(P: Poly) -> Poly:
    r = len(P) - 1
    assert r >= 1
    cur: Poly = poly_mod((0, 1), P)
    for _ in range(r - 1):
        cur = poly_mod(poly_frob3(cur), P)
    return cur


def frob_cuberoot_crt(facs: list[Poly], D: Poly) -> Poly:
    if len(D) <= 1:
        return ()
    if len(facs) == 1:
        return frob_cuberoot_prime(facs[0])
    acc: Poly = ()
    for P in facs:
        ap = frob_cuberoot_prime(P)
        cof, _ = poly_divmod(D, P)
        inv_cof = poly_inv_mod(cof, P)
        assert inv_cof is not None
        term = poly_mul(poly_mod(poly_mul(ap, inv_cof), P), cof)
        acc = poly_add(acc, term)
    return poly_mod(acc, D)


def agl1_orbit(p: Poly) -> tuple[Poly, ...]:
    d = len(p) - 1
    orb = set()
    for a in (1, 2):
        for b in (0, 1, 2):
            acc: Poly = ()
            lin: Poly = (b, a)
            pwr: Poly = (1,)
            for c in p:
                if c:
                    acc = poly_add(acc, tuple((c * x) % 3 for x in pwr))
                pwr = poly_mul(pwr, lin)
            orb.add(poly_monic(acc))
    assert all(len(x) - 1 == d for x in orb)
    return tuple(sorted(orb, key=ptoi))


def analyze_real_matrix_py(M: list[list[float]]) -> dict[str, float]:
    """Pure-Python exact Gram + power/eigen reference for cross-checking C."""
    R = len(M)
    C = len(M[0]) if R > 0 else 0
    if R == 0 or C == 0:
        return {"sv1": 0.0, "tr2": 0.0, "tr4": 0.0}
    if R <= C:
        G = [[sum(M[i][k] * M[j][k] for k in range(C)) for j in range(R)] for i in range(R)]
    else:
        G = [[sum(M[k][i] * M[k][j] for k in range(R)) for j in range(C)] for i in range(C)]
    n = len(G)
    tr2 = sum(G[i][i] for i in range(n))
    tr4 = sum(G[i][j] * G[i][j] for i in range(n) for j in range(n))
    v = [1.0 / math.sqrt(n)] * n
    nw = 0.0
    for _ in range(80):
        w = [sum(G[i][j] * v[j] for j in range(n)) for i in range(n)]
        nw = math.sqrt(sum(x * x for x in w))
        if nw <= 1e-15:
            break
        v = [x / nw for x in w]
    return {"sv1": math.sqrt(max(0.0, nw)), "tr2": tr2, "tr4": tr4}


# ---------------------------------------------------------------------------
# Section 1: C / OpenMP SWAR Accelerator (Temp-Dir Compiled, Auto-Cleaned)
# ---------------------------------------------------------------------------

EXP56_C_SOURCE = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

#if defined(_WIN32)
  #define EXPORT __declspec(dllexport)
#else
  #define EXPORT
#endif

static uint64_t SWAR_M1 = 0ULL;
static int32_t POW3[18];
static int8_t *g_mu = NULL;
static int8_t *g_is_irred = NULL;
static int g_max_n = 0;

static inline int sw_deg(uint64_t a) {
    if (!a) return -1;
    return (63 - __builtin_clzll(a)) / 3;
}

static inline int sw_coeff(uint64_t a, int k) {
    if (k < 0 || k > 20) return 0;
    return (int)((a >> (3 * k)) & 3ULL);
}

static inline uint64_t sw_add(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    uint64_t ge3 = ((s >> 2) | ((s >> 1) & s)) & SWAR_M1;
    return s - (ge3 * 3ULL);
}

static inline uint64_t sw_neg(uint64_t a) {
    uint64_t nz = (a | (a >> 1)) & SWAR_M1;
    return (nz * 3ULL) - a;
}

static inline uint64_t sw_sub(uint64_t a, uint64_t b) {
    return sw_add(a, sw_neg(b));
}

static inline uint64_t sw_scale(uint64_t a, int c) {
    c %= 3;
    if (c == 0 || !a) return 0ULL;
    if (c == 1) return a;
    return sw_add(a, a);
}

static inline uint64_t sw_monic(uint64_t a) {
    if (!a) return 0ULL;
    int d = sw_deg(a);
    return (sw_coeff(a, d) == 1) ? a : sw_neg(a);
}

static inline uint64_t sw_mul(uint64_t a, uint64_t b) {
    uint64_t acc = 0ULL;
    while (b) {
        int k = __builtin_ctzll(b) / 3;
        int c = (int)((b >> (3 * k)) & 3ULL);
        b &= ~(3ULL << (3 * k));
        uint64_t s = a << (3 * k);
        uint64_t term = (c == 1) ? s : sw_add(s, s);
        acc = sw_add(acc, term);
    }
    return acc;
}

static inline uint64_t sw_cube(uint64_t a) {
    uint64_t res = 0ULL;
    while (a) {
        int k = __builtin_ctzll(a) / 3;
        uint64_t c = (a >> (3 * k)) & 3ULL;
        a &= ~(3ULL << (3 * k));
        res |= (c << (9 * k));
    }
    return res;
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
    uint64_t q = 0ULL;
    uint64_t rem = a;
    for (int k = da - db; k >= 0; k--) {
        int rc = sw_coeff(rem, k + db);
        if (rc) {
            int c = (rc * inv_lc) % 3;
            q |= ((uint64_t)c) << (3 * k);
            uint64_t sub_t = b << (3 * k);
            if (c == 2) sub_t = sw_add(sub_t, sub_t);
            rem = sw_sub(rem, sub_t);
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
        uint64_t r;
        sw_divmod(a, b, NULL, &r);
        a = b;
        b = r;
    }
    return sw_monic(a);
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
    int dm = sw_deg(m);
    if (dm <= 0) return 0ULL;
    int da = sw_deg(a), db = sw_deg(b);
    if (da >= 0 && db >= 0 && da + db <= 20) return sw_mod(sw_mul(a, b), m);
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

static inline uint64_t sw_pow_mod_safe(uint64_t a, uint64_t exp, uint64_t m) {
    uint64_t res = 1ULL;
    uint64_t b = sw_mod(a, m);
    while (exp > 0ULL) {
        if (exp & 1ULL) res = sw_mul_mod_safe(res, b, m);
        b = sw_mul_mod_safe(b, b, m);
        exp >>= 1;
    }
    return res;
}

static inline uint64_t sw_inv_mod(uint64_t a, uint64_t m) {
    uint64_t or_ = sw_mod(a, m), r = m;
    uint64_t os_ = 1ULL, s = 0ULL;
    while (r) {
        uint64_t q, rem;
        sw_divmod(or_, r, &q, &rem);
        or_ = r; r = rem;
        uint64_t qs = sw_mul_mod_safe(q, s, m);
        uint64_t ns = sw_sub(os_, qs);
        os_ = s; s = ns;
    }
    if (sw_deg(or_) != 0) return 0ULL;
    int inv_c = sw_coeff(or_, 0);
    return sw_mod(sw_scale(os_, inv_c), m);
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

static inline int sw_res_inf(uint64_t r, uint64_t M) {
    int dM = sw_deg(M);
    if (dM <= 0) return 0;
    uint64_t rm = sw_mod(r, M);
    return sw_coeff(rm, dM - 1);
}

static inline int sw_ddf_max_safe(uint64_t G) {
    uint64_t w = sw_monic(G);
    if (sw_deg(w) <= 0) return 0;
    uint64_t xp = 8ULL; // U
    uint64_t xq = xp;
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

static inline uint64_t sw_frob_cuberoot_prime(uint64_t P) {
    int r = sw_deg(P);
    uint64_t cur = sw_mod(8ULL, P);
    for (int i = 0; i < r - 1; i++) {
        uint64_t c2 = sw_mul_mod_safe(cur, cur, P);
        cur = sw_mul_mod_safe(c2, cur, P);
    }
    return cur;
}

static void sw_factor_sqf_sorted(uint64_t G, uint64_t out_facs[24], int *nf_out) {
    uint64_t w = sw_monic(G);
    int nf = 0;
    if (sw_deg(w) <= 0) { *nf_out = 0; return; }
    uint64_t xp = 8ULL;
    uint64_t xq = xp;
    uint64_t rng_s = 0x9E3779B97F4A7C15ULL ^ (G + 17ULL);
    int k = 1;
    while (sw_deg(w) >= 2 * k) {
        uint64_t xq2 = sw_mul_mod_safe(xq, xq, w);
        xq = sw_mul_mod_safe(xq2, xq, w);
        uint64_t g = sw_gcd(w, sw_sub(xq, sw_mod(xp, w)));
        int dg = sw_deg(g);
        if (dg > 0) {
            sw_divmod(w, g, &w, NULL);
            if (sw_deg(w) > 0) xq = sw_mod(xq, w);
            if (dg == k) {
                out_facs[nf++] = g;
            } else {
                uint64_t stk[24];
                int sp = 0;
                stk[sp++] = g;
                uint64_t exp_val = 1ULL;
                for (int e = 0; e < k; e++) exp_val *= 3ULL;
                exp_val = (exp_val - 1ULL) / 2ULL;
                while (sp > 0) {
                    uint64_t h = stk[--sp];
                    int dh = sw_deg(h);
                    if (dh == k) { out_facs[nf++] = h; continue; }
                    while (1) {
                        rng_s ^= rng_s << 13; rng_s ^= rng_s >> 7; rng_s ^= rng_s << 17;
                        uint64_t a = 0ULL;
                        uint64_t t = rng_s;
                        for (int c = 0; c < dh; c++) {
                            uint64_t digit = t % 3ULL;
                            t /= 3ULL;
                            if (t == 0ULL) t = rng_s ^ (uint64_t)(c + 1);
                            a |= digit << (3 * c);
                        }
                        if (!a) continue;
                        uint64_t g1 = sw_gcd(a, h);
                        int d1 = sw_deg(g1);
                        if (d1 >= 1 && d1 < dh) {
                            uint64_t q1;
                            sw_divmod(h, g1, &q1, NULL);
                            stk[sp++] = g1;
                            stk[sp++] = q1;
                            break;
                        }
                        uint64_t pw = sw_pow_mod_safe(a, exp_val, h);
                        uint64_t g2 = sw_gcd(sw_sub(pw, 1ULL), h);
                        int d2 = sw_deg(g2);
                        if (d2 >= 1 && d2 < dh) {
                            uint64_t q2;
                            sw_divmod(h, g2, &q2, NULL);
                            stk[sp++] = g2;
                            stk[sp++] = q2;
                            break;
                        }
                    }
                }
            }
        }
        k++;
    }
    if (sw_deg(w) > 0) out_facs[nf++] = w;
    // Sort by (deg, sw_val)
    for (int i = 0; i < nf; i++) {
        for (int j = i + 1; j < nf; j++) {
            int di = sw_deg(out_facs[i]), dj = sw_deg(out_facs[j]);
            if (dj < di || (dj == di && swtoi(out_facs[j]) < swtoi(out_facs[i]))) {
                uint64_t tmp = out_facs[i]; out_facs[i] = out_facs[j]; out_facs[j] = tmp;
            }
        }
    }
    *nf_out = nf;
}

static inline uint64_t sw_frob_cuberoot_crt(const uint64_t *facs, int nf, uint64_t D) {
    if (sw_deg(D) <= 0 || nf == 0) return 0ULL;
    if (nf == 1) return sw_frob_cuberoot_prime(facs[0]);
    uint64_t acc = 0ULL;
    for (int i = 0; i < nf; i++) {
        uint64_t P = facs[i];
        uint64_t rp = sw_frob_cuberoot_prime(P);
        uint64_t cof;
        sw_divmod(D, P, &cof, NULL);
        uint64_t inv_cof = sw_inv_mod(cof, P);
        uint64_t c_p = sw_mul_mod_safe(rp, inv_cof, P);
        uint64_t term = sw_mul(c_p, cof);
        acc = sw_add(acc, term);
    }
    return sw_mod(acc, D);
}

EXPORT int q3_init(int max_n) {
    SWAR_M1 = 0ULL;
    for (int i = 0; i < 21; i++) SWAR_M1 |= (1ULL << (3 * i));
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
    free(sw_tbl);
    return lim;
}

EXPORT void q3_cleanup(void) {
    if (g_mu) { free(g_mu); g_mu = NULL; }
    if (g_is_irred) { free(g_is_irred); g_is_irred = NULL; }
}

EXPORT int q3_get_mu(int32_t idx) { return (int)g_mu[idx]; }
EXPORT int q3_get_irred(int32_t idx) { return (int)g_is_irred[idx]; }
EXPORT int q3_jacobi_sw(uint64_t A, uint64_t M) { return sw_jacobi_clean(A, M); }
EXPORT int q3_ddf_max_sw(uint64_t G) { return sw_ddf_max_safe(G); }
EXPORT uint64_t q3_inv_mod_sw(uint64_t a, uint64_t m) { return sw_inv_mod(a, m); }
EXPORT uint64_t q3_frob_cr_prime_sw(uint64_t P) { return sw_frob_cuberoot_prime(P); }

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

// Analyze R x C real matrix: out[0..7] = [sv1, sv2, mp_edge, op_mp, tr2, tr4, mp_tr4, tr4_mp]
EXPORT void q3_analyze_rect_matrix(const double *M, int R, int C, double *out) {
    if (R <= 0 || C <= 0) {
        for (int i = 0; i < 8; i++) out[i] = 0.0;
        return;
    }
    double m2 = 0.0, m4 = 0.0;
    for (size_t i = 0; i < (size_t)R * C; i++) {
        double v = M[i], v2 = v * v;
        m2 += v2; m4 += v2 * v2;
    }
    int sz = (R <= C) ? R : C;
    double *G = (double *)calloc((size_t)sz * sz, sizeof(double));
    if (R <= C) {
        #pragma omp parallel for schedule(dynamic, 4) if(sz >= 48)
        for (int i = 0; i < R; i++) {
            const double *ri = &M[(size_t)i * C];
            for (int j = i; j < R; j++) {
                const double *rj = &M[(size_t)j * C];
                double s = 0.0;
                for (int c = 0; c < C; c++) s += ri[c] * rj[c];
                G[(size_t)i * R + j] = s;
                G[(size_t)j * R + i] = s;
            }
        }
    } else {
        #pragma omp parallel for schedule(dynamic, 4) if(sz >= 48)
        for (int i = 0; i < C; i++) {
            for (int j = i; j < C; j++) {
                double s = 0.0;
                for (int r = 0; r < R; r++) s += M[(size_t)r * C + i] * M[(size_t)r * C + j];
                G[(size_t)i * C + j] = s;
                G[(size_t)j * C + i] = s;
            }
        }
    }
    double tr4 = 0.0;
    for (size_t i = 0; i < (size_t)sz * sz; i++) tr4 += G[i] * G[i];
    double *evals = (double *)malloc((size_t)sz * sizeof(double));
    double chk = 0.0;
    sym_eig_desc(G, sz, evals, &chk);
    double sv1 = sqrt(evals[0] > 0.0 ? evals[0] : 0.0);
    double sv2 = (sz > 1 && evals[1] > 0.0) ? sqrt(evals[1]) : 0.0;
    double sig2 = m2 / (double)((size_t)R * C);
    double mm4 = m4 / (double)((size_t)R * C);
    double mp = sqrt(sig2) * (sqrt((double)R) + sqrt((double)C));
    double rc = (double)R * (double)C;
    double mp_tr4 = sig2 * sig2 * rc * (double)((R + C > 2) ? (R + C - 2) : 1) + mm4 * rc;
    out[0] = sv1;
    out[1] = sv2;
    out[2] = mp;
    out[3] = (mp > 0.0) ? (sv1 / mp) : 0.0;
    out[4] = m2;
    out[5] = tr4;
    out[6] = mp_tr4;
    out[7] = (mp_tr4 > 0.0) ? (tr4 / mp_tr4) : 0.0;
    free(G); free(evals);
}

// Part 0 exhaustive verification & Piece B census for m = 1..4
EXPORT void q3_run_part0_m(int m, int64_t *out_counts, int64_t *out_sums, int64_t *out_deg_pairs) {
    // out_counts[24]:
    //   0: cop_pairs, 1: pieceA_pairs, 2: pieceB_pairs, 3: smooth_pairs,
    //   4: p1p2r_pairs, 5: semiprime_pairs, 6: pb_triples, 7: p1p2r_triples, 8: semi_triples,
    //   9: mism_ps, 10: mism_q_mod_p1, 11: mism_a2_sq, 12: mism_psi1, 13: mism_psi2,
    //   14: mism_full_collapse, 15: mism_gcd_supp, 16: mism_lat_equiv, 17: all_checks
    // out_sums[4]: 0: sum_cop, 1: sum_pb, 2: sum_p1p2r, 3: sum_semi
    int32_t p3m = POW3[m];
    int32_t nA0 = POW3[m + 1];
    int32_t nA1 = POW3[m + 1];
    int32_t nA2 = p3m;
    int max_d1_half = (3 * m) / 2;

    uint64_t *a0_sw = (uint64_t *)malloc((size_t)nA0 * sizeof(uint64_t));
    uint64_t *a0_3 = (uint64_t *)malloc((size_t)nA0 * sizeof(uint64_t));
    for (int32_t i = 0; i < nA0; i++) {
        a0_sw[i] = itosw(i);
        a0_3[i] = sw_cube(a0_sw[i]);
    }

    int64_t c_cop=0, c_pa=0, c_pb=0, c_sm=0, c_p12r=0, c_semi=0;
    int64_t t_pb=0, t_p12r=0, t_semi=0;
    int64_t m_ps=0, m_qm=0, m_a2sq=0, m_p1=0, m_p2=0, m_full=0, m_supp=0, m_lat=0, n_chk=0;
    int64_t s_cop=0, s_pb=0, s_p12r=0, s_semi=0;
    int64_t dp_hist[256];
    memset(dp_hist, 0, sizeof(dp_hist));

    #pragma omp parallel for schedule(dynamic, 1) reduction(+:c_cop,c_pa,c_pb,c_sm,c_p12r,c_semi,t_pb,t_p12r,t_semi,m_ps,m_qm,m_a2sq,m_p1,m_p2,m_full,m_supp,m_lat,n_chk,s_cop,s_pb,s_p12r,s_semi,dp_hist[:256])
    for (int32_t a2_off = 0; a2_off < nA2; a2_off++) {
        uint64_t A2 = itosw(p3m + a2_off);
        uint64_t A2_3 = sw_cube(A2);
        uint64_t tA23 = A2_3 << 3;
        uint64_t t2A23 = A2_3 << 6;

        for (int32_t a1_i = 0; a1_i < nA1; a1_i++) {
            uint64_t A1 = a0_sw[a1_i];
            if (sw_gcd(A1, A2) != 1ULL) continue;
            c_cop++;
            uint64_t A1_3 = a0_3[a1_i];
            uint64_t A1_2 = sw_mul(A1, A1);
            uint64_t G_mon = sw_sub(tA23, A1_3);
            uint64_t facs[24];
            int nf = 0;
            sw_factor_sqf_sorted(G_mon, facs, &nf);
            int dmax = sw_deg(facs[nf - 1]);
            int cls = (dmax > 2 * m) ? 0 : ((dmax > m) ? 1 : 2);
            if (cls == 0) c_pa++;
            else if (cls == 1) c_pb++;
            else c_sm++;

            uint64_t base_F = sw_add(A1_3 << 3, t2A23);

            if (cls != 1) {
                for (int32_t a0_i = 0; a0_i < nA0; a0_i++) {
                    uint64_t F = sw_add(a0_3[a0_i], base_F);
                    int32_t F_idx = swtoi(F);
                    int c_0 = F_idx % 3;
                    int32_t F1_idx = F_idx - c_0 + ((c_0 + 1) % 3);
                    s_cop += (int64_t)g_mu[F_idx] * (int64_t)g_mu[F1_idx];
                }
                continue;
            }

            // Inside Piece B: select P_1 with deg in (m, 1.5m] if available, else minimal prime > m
            int n_big = 0;
            int p1_pos = -1;
            for (int i = 0; i < nf; i++) {
                int di = sw_deg(facs[i]);
                if (di > m) {
                    n_big++;
                    if (p1_pos < 0) p1_pos = i;
                    else if (di <= max_d1_half && sw_deg(facs[p1_pos]) > max_d1_half) p1_pos = i;
                }
            }
            int is_p12r = (n_big >= 2);
            int is_semi = (nf == 2 && n_big == 2);
            if (is_p12r) c_p12r++;
            if (is_semi) {
                c_semi++;
                int d1 = sw_deg(facs[0]), d2 = sw_deg(facs[1]);
                dp_hist[d1 * 16 + d2]++;
            }

            uint64_t P1 = facs[p1_pos];
            uint64_t R_facs[24];
            int nrf = 0;
            uint64_t R_cof = 1ULL;
            for (int i = 0; i < nf; i++) {
                if (i != p1_pos) {
                    R_facs[nrf++] = facs[i];
                    R_cof = sw_mul(R_cof, facs[i]);
                }
            }

            uint64_t r1 = sw_frob_cuberoot_prime(P1);
            uint64_t r1_2 = sw_mul_mod_safe(r1, r1, P1);
            uint64_t rR = sw_frob_cuberoot_crt(R_facs, nrf, R_cof);
            uint64_t rR_2 = sw_mul_mod_safe(rR, rR, R_cof);

            // Check lattice equivalence A1 === r1 * A2 (mod P1) and (A2 / P1)_3^2 == 1
            if (sw_mod(sw_sub(A1, sw_mul(r1, A2)), P1) != 0ULL) m_lat++;
            int j_a2 = sw_jacobi_clean(A2, P1);
            if (j_a2 * j_a2 != 1) m_a2sq++;
            n_chk += 2;

            uint64_t shift1 = sw_mod(sw_mul(r1_2, A2), P1);
            uint64_t shiftR = sw_mod(sw_mul(rR_2, A2), R_cof);

            for (int32_t a0_i = 0; a0_i < nA0; a0_i++) {
                uint64_t A0 = a0_sw[a0_i];
                uint64_t F = sw_add(a0_3[a0_i], base_F);
                int32_t F_idx = swtoi(F);
                int c_0 = F_idx % 3;
                int32_t F1_idx = F_idx - c_0 + ((c_0 + 1) % 3);
                int prod = (int)g_mu[F_idx] * (int)g_mu[F1_idx];

                s_cop += prod;
                s_pb += prod;
                t_pb++;
                if (is_p12r) { s_p12r += prod; t_p12r++; }
                if (is_semi) { s_semi += prod; t_semi++; }

                uint64_t Q0 = sw_sub(sw_mul(A0, A2), A1_2);
                uint64_t Q1 = sw_add(Q0, A2);

                int j_ps = sw_jacobi_clean(Q0, G_mon) * sw_jacobi_clean(Q1, G_mon);
                if (prod != j_ps) m_ps++;

                uint64_t z1 = sw_mod(sw_sub(sw_mod(A0, P1), shift1), P1);
                uint64_t z1p1 = sw_add(z1, 1ULL);
                if (sw_mod(Q0, P1) != sw_mod(sw_mul_mod_safe(A2, z1, P1), P1)) m_qm++;
                if (sw_mod(Q1, P1) != sw_mod(sw_mul_mod_safe(A2, z1p1, P1), P1)) m_qm++;

                int psi1_q = sw_jacobi_clean(Q0, P1) * sw_jacobi_clean(Q1, P1);
                int psi1_z = sw_jacobi_clean(sw_mul_mod_safe(z1, z1p1, P1), P1);
                if (psi1_q != psi1_z) m_p1++;

                uint64_t z2 = sw_mod(sw_sub(sw_mod(A0, R_cof), shiftR), R_cof);
                uint64_t z2p1 = sw_add(z2, 1ULL);
                int psi2_q = sw_jacobi_clean(Q0, R_cof) * sw_jacobi_clean(Q1, R_cof);
                int psi2_z = sw_jacobi_clean(sw_mul_mod_safe(z2, z2p1, R_cof), R_cof);
                if (psi2_q != psi2_z) m_p2++;

                if (prod != psi1_z * psi2_z) m_full++;
                int g_ok = (sw_gcd(Q0, G_mon) == 1ULL && sw_gcd(Q1, G_mon) == 1ULL) ? 1 : 0;
                if (g_ok != (prod != 0)) m_supp++;
                n_chk += 7;
            }
        }
    }
    free(a0_sw); free(a0_3);
    out_counts[0]=c_cop; out_counts[1]=c_pa; out_counts[2]=c_pb; out_counts[3]=c_sm;
    out_counts[4]=c_p12r; out_counts[5]=c_semi; out_counts[6]=t_pb; out_counts[7]=t_p12r;
    out_counts[8]=t_semi; out_counts[9]=m_ps; out_counts[10]=m_qm; out_counts[11]=m_a2sq;
    out_counts[12]=m_p1; out_counts[13]=m_p2; out_counts[14]=m_full; out_counts[15]=m_supp;
    out_counts[16]=m_lat; out_counts[17]=n_chk;
    out_sums[0]=s_cop; out_sums[1]=s_pb; out_sums[2]=s_p12r; out_sums[3]=s_semi;
    for (int i = 0; i < 256; i++) out_deg_pairs[i] = dp_hist[i];
}

// Verify exact cube-root lattice equivalence for ALL P_1 in p1_sw_arr across ALL (A_1, A_2) box!
EXPORT void q3_verify_lattice_p1_batch(int m, const uint64_t *p1_sw_arr, int n_p1, int64_t *out_stats) {
    // out_stats[6]: 0: total_p1, 1: cube_mism, 2: lat_mism, 3: tot_lam, 4: tot_cop_lam, 5: tot_pb_lam
    int32_t p3m = POW3[m];
    int32_t nA1 = POW3[m + 1];
    int32_t nA2 = p3m;

    uint64_t *a1_sw = (uint64_t *)malloc((size_t)nA1 * sizeof(uint64_t));
    uint64_t *a1_3 = (uint64_t *)malloc((size_t)nA1 * sizeof(uint64_t));
    for (int32_t i = 0; i < nA1; i++) { a1_sw[i] = itosw(i); a1_3[i] = sw_cube(a1_sw[i]); }
    uint64_t *a2_sw = (uint64_t *)malloc((size_t)nA2 * sizeof(uint64_t));
    uint64_t *ta2_3 = (uint64_t *)malloc((size_t)nA2 * sizeof(uint64_t));
    for (int32_t i = 0; i < nA2; i++) { a2_sw[i] = itosw(p3m + i); ta2_3[i] = sw_cube(a2_sw[i]) << 3; }

    int64_t c_mism=0, l_mism=0, t_lam=0, t_cop=0, t_pb=0;
    #pragma omp parallel for schedule(dynamic, 1) reduction(+:c_mism,l_mism,t_lam,t_cop,t_pb)
    for (int pi = 0; pi < n_p1; pi++) {
        uint64_t P1 = p1_sw_arr[pi];
        uint64_t r1 = sw_frob_cuberoot_prime(P1);
        uint64_t r1_3 = sw_mul_mod_safe(sw_mul_mod_safe(r1, r1, P1), r1, P1);
        if (r1_3 != sw_mod(8ULL, P1)) c_mism++;
        for (int32_t j = 0; j < nA2; j++) {
            uint64_t A2 = a2_sw[j];
            uint64_t rhs = sw_mod(sw_mul(r1, A2), P1);
            uint64_t G_part = ta2_3[j];
            for (int32_t i = 0; i < nA1; i++) {
                uint64_t A1 = a1_sw[i];
                uint64_t G = sw_sub(G_part, a1_3[i]);
                int div_G = (sw_mod(G, P1) == 0ULL);
                int div_L = (sw_mod(A1, P1) == rhs);
                if (div_G != div_L) l_mism++;
                if (div_L) {
                    t_lam++;
                    if (sw_gcd(A1, A2) == 1ULL) {
                        t_cop++;
                        int dmax = sw_ddf_max_safe(G);
                        if (dmax > m && dmax <= 2 * m) t_pb++;
                    }
                }
            }
        }
    }
    free(a1_sw); free(a1_3); free(a2_sw); free(ta2_3);
    out_stats[0] = n_p1;
    out_stats[1] = c_mism;
    out_stats[2] = l_mism;
    out_stats[3] = t_lam;
    out_stats[4] = t_cop;
    out_stats[5] = t_pb;
}

// Radix-3 complex FFT of size 3^d (dir = -1 for forward DFT, +1 for inverse)
static void fft3_cpx_c(double *re, double *im, int d, int dir) {
    int N = POW3[d];
    const double c120 = -0.5;
    const double s120 = (dir < 0) ? -0.86602540378443864676 : 0.86602540378443864676;
    int step = 1;
    for (int level = 0; level < d; level++) {
        int stride = step * 3;
        for (int base = 0; base < N; base += stride) {
            for (int i = 0; i < step; i++) {
                int i0 = base + i, i1 = i0 + step, i2 = i1 + step;
                double x0r = re[i0], x0i = im[i0];
                double x1r = re[i1], x1i = im[i1];
                double x2r = re[i2], x2i = im[i2];
                // w = c120 + i * s120, w^2 = c120 - i * s120
                double s12r = x1r + x2r, s12i = x1i + x2i;
                double d12r = x1r - x2r, d12i = x1i - x2i;
                re[i0] = x0r + s12r;
                im[i0] = x0i + s12i;
                double common_r = x0r + c120 * s12r;
                double common_i = x0i + c120 * s12i;
                double rot_r = -s120 * d12i;
                double rot_i =  s120 * d12r;
                re[i1] = common_r + rot_r;
                im[i1] = common_i + rot_i;
                re[i2] = common_r - rot_r;
                im[i2] = common_i - rot_i;
            }
        }
        step = stride;
    }
}

// Part 1A & 1B: Fixed-P_1 matrix K^{(P_1)}(A_0, A_2), Toeplitz T^{(P_1)}, & P_1-Fourier completion
// out_rows[pi * 24 .. pi * 24 + 23]:
//   0: C_pb, 1: C_semi, 2: sv1, 3: mp_edge, 4: op_mp, 5: tr2, 6: tr4, 7: tr4_mp,
//   8: diag_a0, 9: cs_a0, 10: off_over_diag, 11: abs_S, 12: T_op_mp, 13: T_tr4_mp,
//  14: hat0, 15: max_hat_nz, 16: L1_hat_norm, 17: z_diag, 18: z_sum_sq,
//  19: pars_z_cs, 20: four_L1_bnd, 21: max_recon_err, 22: rms_entry, 23: valid_flag
EXPORT void q3_analyze_p1_toeplitz_batch(
    int m, const uint64_t *p1_sw_arr, int n_p1, int mode_semi_only,
    double *out_rows, int32_t *out_a2_sample, int32_t *out_sample_cnt
) {
    int32_t p3m = POW3[m];
    int32_t nA0 = POW3[m + 1];
    int32_t nA2 = p3m;

    uint64_t *a0_sw = (uint64_t *)malloc((size_t)nA0 * sizeof(uint64_t));
    for (int32_t i = 0; i < nA0; i++) a0_sw[i] = itosw(i);
    uint64_t *a2_sw = (uint64_t *)malloc((size_t)nA2 * sizeof(uint64_t));
    uint64_t *ta2_3 = (uint64_t *)malloc((size_t)nA2 * sizeof(uint64_t));
    for (int32_t i = 0; i < nA2; i++) { a2_sw[i] = itosw(p3m + i); ta2_3[i] = sw_cube(a2_sw[i]) << 3; }

    int sample_recorded = 0;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int pi = 0; pi < n_p1; pi++) {
        double *row = &out_rows[(size_t)pi * 24];
        for (int k = 0; k < 24; k++) row[k] = 0.0;

        uint64_t P1 = p1_sw_arr[pi];
        int d1 = sw_deg(P1);
        int q1 = POW3[d1];
        uint64_t r1 = sw_frob_cuberoot_prime(P1);
        uint64_t r1_2 = sw_mul_mod_safe(r1, r1, P1);

        // Find columns A2 in Lambda_{PieceB}(P1)
        uint64_t col_A1[256], col_A2[256], col_R[256];
        int32_t col_a2_idx[256];
        int C = 0, C_semi = 0;
        for (int32_t j = 0; j < nA2; j++) {
            uint64_t A2 = a2_sw[j];
            uint64_t A1 = sw_mod(sw_mul(r1, A2), P1);
            if (sw_deg(A1) > m) continue;
            if (sw_gcd(A1, A2) != 1ULL) continue;
            uint64_t G = sw_sub(ta2_3[j], sw_cube(A1));
            uint64_t R_cof;
            sw_divmod(G, P1, &R_cof, NULL);
            int dmax_R = sw_ddf_max_safe(R_cof);
            int dmax_G = (d1 > dmax_R) ? d1 : dmax_R;
            if (!(dmax_G > m && dmax_G <= 2 * m)) continue;
            int is_semi = (sw_deg(R_cof) == dmax_R && dmax_R > m);
            if (is_semi) C_semi++;
            if (mode_semi_only && !is_semi) continue;
            col_A1[C] = A1;
            col_A2[C] = A2;
            col_R[C] = R_cof;
            col_a2_idx[C] = p3m + j;
            C++;
        }
        row[0] = (double)C;
        row[1] = (double)C_semi;
        if (C < 2) continue;

        if (pi == 0 && out_a2_sample && out_sample_cnt) {
            #pragma omp critical
            {
                if (!sample_recorded) {
                    int n_cp = (C < 256) ? C : 256;
                    for (int c = 0; c < n_cp; c++) out_a2_sample[c] = col_a2_idx[c];
                    *out_sample_cnt = n_cp;
                    sample_recorded = 1;
                }
            }
        }

        // Precompute psi1_tbl[z] and z -> k(z) mapping for P1
        int8_t *psi1_tbl = (int8_t *)malloc((size_t)q1);
        int32_t *z_to_k = (int32_t *)malloc((size_t)q1 * sizeof(int32_t));
        int M_mat[10][10];
        for (int a = 0; a < d1; a++) {
            for (int b = 0; b < d1; b++) {
                M_mat[a][b] = sw_res_inf(1ULL << (3 * (a + b)), P1);
            }
        }
        for (int zi = 0; zi < q1; zi++) {
            uint64_t z = itosw(zi);
            uint64_t z1 = sw_add(z, 1ULL);
            psi1_tbl[zi] = (int8_t)sw_jacobi_clean(sw_mul_mod_safe(z, z1, P1), P1);
            int k_idx = 0;
            for (int b = 0; b < d1; b++) {
                int s = 0;
                for (int a = 0; a < d1; a++) s += sw_coeff(z, a) * M_mat[a][b];
                k_idx += (s % 3) * POW3[b];
            }
            z_to_k[zi] = k_idx;
        }

        double *K_mat = (double *)malloc((size_t)nA0 * C * sizeof(double));
        double *T_mat = (double *)malloc((size_t)nA0 * C * sizeof(double));
        double *z_bucket = (double *)calloc((size_t)q1, sizeof(double));
        double *row_sums = (double *)calloc((size_t)nA0, sizeof(double));
        double z_diag = 0.0;
        double sum_S = 0.0;

        for (int c = 0; c < C; c++) {
            uint64_t A1_2 = sw_mul(col_A1[c], col_A1[c]);
            uint64_t A2 = col_A2[c];
            uint64_t R_cof = col_R[c];
            uint64_t shift1 = sw_mod(sw_mul(r1_2, A2), P1);
            for (int32_t r = 0; r < nA0; r++) {
                uint64_t A0 = a0_sw[r];
                int32_t zi = swtoi(sw_mod(sw_sub(sw_mod(A0, P1), shift1), P1));
                int v1 = (int)psi1_tbl[zi];
                uint64_t Q0 = sw_sub(sw_mul(A0, A2), A1_2);
                uint64_t Q1 = sw_add(Q0, A2);
                int v2 = sw_jacobi_clean(Q0, R_cof) * sw_jacobi_clean(Q1, R_cof);
                double kv = (double)(v1 * v2);
                K_mat[(size_t)r * C + c] = kv;
                T_mat[(size_t)r * C + c] = (double)v1;
                row_sums[r] += kv;
                sum_S += kv;
                z_bucket[zi] += (double)v2;
                z_diag += (double)(v2 * v2);
            }
        }

        double stK[8], stT[8];
        q3_analyze_rect_matrix(K_mat, nA0, C, stK);
        q3_analyze_rect_matrix(T_mat, nA0, C, stT);

        double norm2_col = 0.0;
        for (int32_t r = 0; r < nA0; r++) norm2_col += row_sums[r] * row_sums[r];
        double diag_a0 = sqrt((double)nA0 * stK[4]);
        double cs_a0 = sqrt((double)nA0 * norm2_col);
        double off_diag = (stK[4] > 0.0) ? ((norm2_col - stK[4]) / stK[4]) : 0.0;

        // Radix-3 FFT for P1-Fourier completion
        double *hat_re = (double *)calloc((size_t)q1, sizeof(double));
        double *hat_im = (double *)calloc((size_t)q1, sizeof(double));
        double *F_re = (double *)calloc((size_t)q1, sizeof(double));
        double *F_im = (double *)calloc((size_t)q1, sizeof(double));
        double z_sum_sq = 0.0;
        for (int zi = 0; zi < q1; zi++) {
            int ki = z_to_k[zi];
            hat_re[ki] = (double)psi1_tbl[zi];
            double bz = z_bucket[zi];
            F_re[ki] = bz;
            z_sum_sq += bz * bz;
        }
        fft3_cpx_c(hat_re, hat_im, d1, -1);
        fft3_cpx_c(F_re, F_im, d1, +1);

        double hat0 = hypot(hat_re[0], hat_im[0]);
        double max_hat_nz = 0.0, l1_hat = 0.0, l1_bnd = 0.0;
        double recon_re = 0.0, recon_im = 0.0;
        for (int xi = 0; xi < q1; xi++) {
            double ah = hypot(hat_re[xi], hat_im[xi]);
            double af = hypot(F_re[xi], F_im[xi]);
            if (xi > 0 && ah > max_hat_nz) max_hat_nz = ah;
            l1_hat += ah;
            l1_bnd += ah * af;
            recon_re += hat_re[xi] * F_re[xi] - hat_im[xi] * F_im[xi];
            recon_im += hat_re[xi] * F_im[xi] + hat_im[xi] * F_re[xi];
        }
        recon_re /= (double)q1;
        recon_im /= (double)q1;
        l1_bnd /= (double)q1;
        double recon_err = hypot(recon_re - sum_S, recon_im);

        row[2] = stK[0];
        row[3] = stK[2];
        row[4] = stK[3];
        row[5] = stK[4];
        row[6] = stK[5];
        row[7] = stK[7];
        row[8] = diag_a0;
        row[9] = cs_a0;
        row[10] = off_diag;
        row[11] = fabs(sum_S);
        row[12] = stT[3];
        row[13] = stT[7];
        row[14] = hat0;
        row[15] = max_hat_nz;
        row[16] = l1_hat / (double)q1;
        row[17] = z_diag;
        row[18] = z_sum_sq;
        row[19] = sqrt((double)q1 * z_sum_sq);
        row[20] = l1_bnd;
        row[21] = recon_err;
        row[22] = sqrt(stK[4] / (double)((size_t)nA0 * C));
        row[23] = 1.0;

        free(psi1_tbl); free(z_to_k);
        free(K_mat); free(T_mat); free(z_bucket); free(row_sums);
        free(hat_re); free(hat_im); free(F_re); free(F_im);
    }
    free(a0_sw); free(a2_sw); free(ta2_3);
}

// Part 1C: Collect ALL Piece B semiprime P_1 P_2 and P_1 P_2 R entries for m = 2, 3, 4
EXPORT int q3_collect_pieceb_bilinear(
    int m, int32_t *out_p1_idx, int32_t *out_p2_idx, int32_t *out_a2_idx,
    int32_t *out_d1, int32_t *out_d2, int32_t *out_is_semi,
    int32_t *out_sum_full, int32_t *out_sum_monic, int max_cap
) {
    int32_t p3m = POW3[m];
    int32_t nA0 = POW3[m + 1];
    int32_t nA1 = POW3[m + 1];
    int32_t nA2 = p3m;
    int max_d1_half = (3 * m) / 2;

    uint64_t *a0_sw = (uint64_t *)malloc((size_t)nA0 * sizeof(uint64_t));
    uint64_t *a0_3 = (uint64_t *)malloc((size_t)nA0 * sizeof(uint64_t));
    for (int32_t i = 0; i < nA0; i++) { a0_sw[i] = itosw(i); a0_3[i] = sw_cube(a0_sw[i]); }

    int n_out = 0;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int32_t a2_off = 0; a2_off < nA2; a2_off++) {
        uint64_t A2 = itosw(p3m + a2_off);
        uint64_t A2_3 = sw_cube(A2);
        uint64_t tA23 = A2_3 << 3;
        uint64_t t2A23 = A2_3 << 6;

        for (int32_t a1_i = 0; a1_i < nA1; a1_i++) {
            uint64_t A1 = a0_sw[a1_i];
            if (sw_gcd(A1, A2) != 1ULL) continue;
            uint64_t A1_3 = a0_3[a1_i];
            uint64_t G_mon = sw_sub(tA23, A1_3);
            uint64_t facs[24];
            int nf = 0;
            sw_factor_sqf_sorted(G_mon, facs, &nf);
            int dmax = sw_deg(facs[nf - 1]);
            if (!(dmax > m && dmax <= 2 * m)) continue;

            // Count primes > m
            int big_idx[4];
            int n_big = 0;
            for (int i = 0; i < nf; i++) {
                if (sw_deg(facs[i]) > m) big_idx[n_big++] = i;
            }
            if (n_big < 2) continue;
            uint64_t P1 = facs[big_idx[0]];
            uint64_t P2 = facs[big_idx[1]];
            int d1 = sw_deg(P1), d2 = sw_deg(P2);
            int is_semi = (nf == 2) ? 1 : 0;

            uint64_t base_F = sw_add(A1_3 << 3, t2A23);
            int32_t sf = 0, sm = 0;
            for (int32_t a0_i = 0; a0_i < nA0; a0_i++) {
                uint64_t F = sw_add(a0_3[a0_i], base_F);
                int32_t F_idx = swtoi(F);
                int c_0 = F_idx % 3;
                int32_t F1_idx = F_idx - c_0 + ((c_0 + 1) % 3);
                int prod = (int)g_mu[F_idx] * (int)g_mu[F1_idx];
                sf += prod;
                if (a0_i >= p3m && a0_i < 2 * p3m) sm += prod;
            }
            (void)max_d1_half;

            int pos;
            #pragma omp atomic capture
            pos = n_out++;
            if (pos < max_cap) {
                out_p1_idx[pos] = swtoi(P1);
                out_p2_idx[pos] = swtoi(P2);
                out_a2_idx[pos] = p3m + a2_off;
                out_d1[pos] = d1;
                out_d2[pos] = d2;
                out_is_semi[pos] = is_semi;
                out_sum_full[pos] = sf;
                out_sum_monic[pos] = sm;
            }
        }
    }
    free(a0_sw); free(a0_3);
    return n_out;
}

// Part 2B: Red-Team Fake Construction, 0-Mismatch Invariants, & Held-Out Slice Metrics (m = 2, 3, 4)
// Evaluates TRUE, PieceB_SplitBlind_Fake, and CubeRoot_PhaseLock_Fake on slices defined by A2 membership!
// slice_a2_mask[sl * nA2 + a2_off] in {0, 1}
EXPORT void q3_redteam_eval_m(
    int m, const uint8_t *slice_a2_mask, int n_slices,
    int64_t *out_invariants, double *out_metrics
) {
    // out_invariants[12]:
    //   0: non_pb_mism_f1, 1: non_pb_mism_f2, 2: supp_mism_f1, 3: supp_mism_f2,
    //   4: 1pt_fiber_mism_f1, 5: 1pt_fiber_mism_f2, 6: 1pt_global_mism_f1, 7: 1pt_global_mism_f2,
    //   8: total_triples, 9: non_p1p2r_triples, 10: p1p2r_triples, 11: p1p2r_modified_pairs
    // out_metrics[(sl * 3 + u) * 8]:
    //   0: B_op_mp, 1: B_tr4_mp, 2: pb_abs_sum_norm, 3: K_op_mp,
    //   4: K_tr4_mp, 5: K_off_diag, 6: obs1, 7: obs2
    int32_t p3m = POW3[m];
    int32_t nA0 = POW3[m + 1];
    int32_t nA1 = POW3[m + 1];
    int32_t nA2 = p3m;
    int32_t n_cosets = p3m;
    int32_t n_fibers = nA2 * nA1;
    int target_pairs = (int)ceil(0.55 * sqrt((double)nA0));
    if (target_pairs < 1) target_pairs = 1;
    int target_pairs_f2 = (int)ceil(0.85 * sqrt((double)nA0));
    if (target_pairs_f2 < 1) target_pairs_f2 = 1;

    uint64_t *a0_sw = (uint64_t *)malloc((size_t)nA0 * sizeof(uint64_t));
    uint64_t *a0_3 = (uint64_t *)malloc((size_t)nA0 * sizeof(uint64_t));
    for (int32_t i = 0; i < nA0; i++) { a0_sw[i] = itosw(i); a0_3[i] = sw_cube(a0_sw[i]); }

    // Fiber metadata
    int8_t *fib_cls = (int8_t *)calloc((size_t)n_fibers, 1); // 0=noncop, 1=A, 2=B_not_p12r, 3=B_p12r
    int8_t *fib_semi = (int8_t *)calloc((size_t)n_fibers, 1);
    int32_t *fib_p1 = (int32_t *)calloc((size_t)n_fibers, sizeof(int32_t));
    int32_t *fib_p2 = (int32_t *)calloc((size_t)n_fibers, sizeof(int32_t));
    int32_t *fib_d1 = (int32_t *)calloc((size_t)n_fibers, sizeof(int32_t));
    uint64_t *fib_r1_2 = (uint64_t *)calloc((size_t)n_fibers, sizeof(uint64_t));
    uint64_t *fib_rR_2 = (uint64_t *)calloc((size_t)n_fibers, sizeof(uint64_t));
    uint64_t *fib_R = (uint64_t *)calloc((size_t)n_fibers, sizeof(uint64_t));

    // Per-triple mu values for TRUE, Fake1, Fake2 (indexed by (a2_off * nA1 + a1_i) * nA0 + a0_i)
    size_t tot_triples = (size_t)n_fibers * nA0;
    int8_t *mu_t = (int8_t *)malloc(tot_triples);
    int8_t *mu_f1 = (int8_t *)malloc(tot_triples);
    int8_t *mu_f2 = (int8_t *)malloc(tot_triples);

    int64_t inv_tot = 0, inv_nonp12r = 0, inv_p12r = 0, inv_mod = 0;
    int max_d1_half = (3 * m) / 2;

    #pragma omp parallel for schedule(dynamic, 1) reduction(+:inv_tot,inv_nonp12r,inv_p12r,inv_mod)
    for (int32_t a2_off = 0; a2_off < nA2; a2_off++) {
        uint64_t A2 = itosw(p3m + a2_off);
        uint64_t A2_3 = sw_cube(A2);
        uint64_t tA23 = A2_3 << 3;
        uint64_t t2A23 = A2_3 << 6;

        for (int32_t a1_i = 0; a1_i < nA1; a1_i++) {
            size_t fid = (size_t)a2_off * nA1 + a1_i;
            uint64_t A1 = a0_sw[a1_i];
            uint64_t A1_3 = a0_3[a1_i];
            uint64_t base_F = sw_add(A1_3 << 3, t2A23);
            int is_cop = (sw_gcd(A1, A2) == 1ULL);
            int is_p12r = 0;

            if (is_cop) {
                uint64_t G_mon = sw_sub(tA23, A1_3);
                uint64_t facs[24];
                int nf = 0;
                sw_factor_sqf_sorted(G_mon, facs, &nf);
                int dmax = sw_deg(facs[nf - 1]);
                if (dmax > 2 * m) fib_cls[fid] = 1;
                else if (dmax > m) {
                    int big_idx[4];
                    int n_big = 0;
                    for (int i = 0; i < nf; i++) if (sw_deg(facs[i]) > m) big_idx[n_big++] = i;
                    if (n_big >= 2) {
                        fib_cls[fid] = 3;
                        is_p12r = 1;
                        fib_semi[fid] = (nf == 2) ? 1 : 0;
                        uint64_t P1 = facs[big_idx[0]];
                        uint64_t P2 = facs[big_idx[1]];
                        int p1_pos = big_idx[0];
                        for (int b = 0; b < n_big; b++) {
                            int di = sw_deg(facs[big_idx[b]]);
                            if (di <= max_d1_half) { p1_pos = big_idx[b]; break; }
                        }
                        uint64_t P1_c = facs[p1_pos];
                        uint64_t R_facs[24]; int nrf = 0; uint64_t R_cof = 1ULL;
                        for (int i = 0; i < nf; i++) if (i != p1_pos) { R_facs[nrf++] = facs[i]; R_cof = sw_mul(R_cof, facs[i]); }
                        uint64_t r1 = sw_frob_cuberoot_prime(P1_c);
                        uint64_t rR = sw_frob_cuberoot_crt(R_facs, nrf, R_cof);
                        fib_p1[fid] = swtoi(P1);
                        fib_p2[fid] = swtoi(P2);
                        fib_d1[fid] = sw_deg(P1_c);
                        fib_r1_2[fid] = sw_mul_mod_safe(r1, r1, P1_c);
                        fib_rR_2[fid] = sw_mul_mod_safe(rR, rR, R_cof);
                        fib_R[fid] = R_cof;
                    } else {
                        fib_cls[fid] = 2;
                    }
                } else {
                    fib_cls[fid] = 2;
                }
            }

            size_t base_t = fid * nA0;
            for (int32_t a0_i = 0; a0_i < nA0; a0_i++) {
                uint64_t F = sw_add(a0_3[a0_i], base_F);
                int8_t mv = g_mu[swtoi(F)];
                mu_t[base_t + a0_i] = mv;
                mu_f1[base_t + a0_i] = mv;
                mu_f2[base_t + a0_i] = mv;
            }
            inv_tot += nA0;
            if (!is_p12r) {
                inv_nonp12r += nA0;
                continue;
            }
            inv_p12r += nA0;

            // Construct Fake1 (PieceB_SplitBlind_Fake) & Fake2 (CubeRoot_PhaseLock_Fake)
            // Find full squarefree 3-cosets A_0 = 3*c + {0,1,2} with coset sum +1 vs -1
            int32_t plus1_c[256], minus1_c[256];
            int np1 = 0, nm1 = 0;
            for (int32_t c = 0; c < n_cosets; c++) {
                int8_t v0 = mu_t[base_t + 3 * c];
                int8_t v1 = mu_t[base_t + 3 * c + 1];
                int8_t v2 = mu_t[base_t + 3 * c + 2];
                if (v0 != 0 && v1 != 0 && v2 != 0) {
                    int s = v0 + v1 + v2;
                    if (s == 1) plus1_c[np1++] = c;
                    else if (s == -1) minus1_c[nm1++] = c;
                }
            }
            int npairs = (np1 < nm1) ? np1 : nm1;
            int k_use = (npairs < target_pairs) ? npairs : target_pairs;
            if (k_use > 0) inv_mod++;
            for (int k = 0; k < k_use; k++) {
                int32_t c_pos = plus1_c[k];
                int32_t c_neg = minus1_c[k];
                // Fake1: SplitBlind aligns BOTH c_pos -> (+1,+1,+1) and c_neg -> (-1,-1,-1),
                // preserving 1-pt fiber sum EXACTLY (+1 + -1 == +3 + -3 == 0) & support!
                mu_f1[base_t + 3 * c_pos] = 1;
                mu_f1[base_t + 3 * c_pos + 1] = 1;
                mu_f1[base_t + 3 * c_pos + 2] = 1;
                mu_f1[base_t + 3 * c_neg] = -1;
                mu_f1[base_t + 3 * c_neg + 1] = -1;
                mu_f1[base_t + 3 * c_neg + 2] = -1;
            }

            // Fake2 (CubeRoot_PhaseLock_Fake):
            // Distinct from SplitBlind: locks coset phase by P_1 parity & cube-root shift:
            //   - When p1_bit == 1 (~50% of P1), aligns up to target_pairs_f2 coset pairs (+1,+1,+1)/(-1,-1,-1);
            //   - When p1_bit == 0 (~50% of P1), de-aligns existing (+1,+1,+1)/(-1,-1,-1) pairs to (+1,-1,+1)/(-1,+1,-1)
            //     (preserving 1-pt fiber sum and support while keeping global PB sum partially cancelled
            //      yet polarizing per-P1 K^{(P1)} & B_PieceB rows!).
            int32_t f2_pos[256], f2_neg[256], f2_ppp[256], f2_mmm[256];
            int fp2 = 0, fn2 = 0, nppp = 0, nmmm = 0;
            int p1_bit = (fib_p1[fid] & 1);
            for (int32_t c = 0; c < n_cosets; c++) {
                int8_t v0 = mu_t[base_t + 3 * c];
                int8_t v1 = mu_t[base_t + 3 * c + 1];
                int8_t v2 = mu_t[base_t + 3 * c + 2];
                if (v0 != 0 && v1 != 0 && v2 != 0) {
                    int s = v0 + v1 + v2;
                    if (s == 1) f2_pos[fp2++] = c;
                    else if (s == -1) f2_neg[fn2++] = c;
                    else if (s == 3) f2_ppp[nppp++] = c;
                    else if (s == -3) f2_mmm[nmmm++] = c;
                }
            }
            if (p1_bit == 1) {
                int k2 = (fp2 < fn2) ? fp2 : fn2;
                int k2_use = (k2 < target_pairs_f2) ? k2 : target_pairs_f2;
                for (int k = 0; k < k2_use; k++) {
                    int32_t c_pos = f2_pos[fp2 - 1 - k];
                    int32_t c_neg = f2_neg[fn2 - 1 - k];
                    mu_f2[base_t + 3 * c_pos] = 1;
                    mu_f2[base_t + 3 * c_pos + 1] = 1;
                    mu_f2[base_t + 3 * c_pos + 2] = 1;
                    mu_f2[base_t + 3 * c_neg] = -1;
                    mu_f2[base_t + 3 * c_neg + 1] = -1;
                    mu_f2[base_t + 3 * c_neg + 2] = -1;
                }
            } else {
                int k2 = (nppp < nmmm) ? nppp : nmmm;
                int k2_use = (k2 < target_pairs_f2) ? k2 : target_pairs_f2;
                for (int k = 0; k < k2_use; k++) {
                    int32_t c_p = f2_ppp[k];
                    int32_t c_m = f2_mmm[k];
                    mu_f2[base_t + 3 * c_p] = 1;
                    mu_f2[base_t + 3 * c_p + 1] = -1;
                    mu_f2[base_t + 3 * c_p + 2] = 1;
                    mu_f2[base_t + 3 * c_m] = -1;
                    mu_f2[base_t + 3 * c_m + 1] = 1;
                    mu_f2[base_t + 3 * c_m + 2] = -1;
                }
            }
        }
    }

    // Verify ALL 0-mismatch invariants across 100% of triples & fibers!
    int64_t m_npb1=0, m_npb2=0, m_sp1=0, m_sp2=0, m_1f1=0, m_1f2=0;
    int64_t g_sum_t=0, g_sum_f1=0, g_sum_f2=0;
    #pragma omp parallel for schedule(static) reduction(+:m_npb1,m_npb2,m_sp1,m_sp2,m_1f1,m_1f2,g_sum_t,g_sum_f1,g_sum_f2)
    for (size_t fid = 0; fid < (size_t)n_fibers; fid++) {
        size_t base_t = fid * nA0;
        int64_t s_t=0, s_1=0, s_2=0;
        int is_p12r = (fib_cls[fid] == 3);
        for (int32_t a0_i = 0; a0_i < nA0; a0_i++) {
            int8_t vt = mu_t[base_t + a0_i];
            int8_t v1 = mu_f1[base_t + a0_i];
            int8_t v2 = mu_f2[base_t + a0_i];
            if (!is_p12r) {
                if (vt != v1) m_npb1++;
                if (vt != v2) m_npb2++;
            }
            if ((vt != 0) != (v1 != 0)) m_sp1++;
            if ((vt != 0) != (v2 != 0)) m_sp2++;
            s_t += vt; s_1 += v1; s_2 += v2;
        }
        if (s_t != s_1) m_1f1++;
        if (s_t != s_2) m_1f2++;
        g_sum_t += s_t; g_sum_f1 += s_1; g_sum_f2 += s_2;
    }

    out_invariants[0] = m_npb1;
    out_invariants[1] = m_npb2;
    out_invariants[2] = m_sp1;
    out_invariants[3] = m_sp2;
    out_invariants[4] = m_1f1;
    out_invariants[5] = m_1f2;
    out_invariants[6] = (g_sum_t != g_sum_f1) ? 1 : 0;
    out_invariants[7] = (g_sum_t != g_sum_f2) ? 1 : 0;
    out_invariants[8] = inv_tot;
    out_invariants[9] = inv_nonp12r;
    out_invariants[10] = inv_p12r;
    out_invariants[11] = inv_mod;

    // Precompute 2-point sums per fiber for TRUE, Fake1, Fake2: prod(fid, a0) = mu_u(fid, a0) * mu_u(fid, a0+1)
    size_t n_ent = tot_triples;
    int8_t *p2_t = (int8_t *)malloc(n_ent);
    int8_t *p2_f1 = (int8_t *)malloc(n_ent);
    int8_t *p2_f2 = (int8_t *)malloc(n_ent);
    int32_t *fsum_t = (int32_t *)calloc((size_t)n_fibers, sizeof(int32_t));
    int32_t *fsum_f1 = (int32_t *)calloc((size_t)n_fibers, sizeof(int32_t));
    int32_t *fsum_f2 = (int32_t *)calloc((size_t)n_fibers, sizeof(int32_t));

    #pragma omp parallel for schedule(static)
    for (size_t fid = 0; fid < (size_t)n_fibers; fid++) {
        size_t base_t = fid * nA0;
        int32_t s0=0, s1=0, s2=0;
        for (int32_t c = 0; c < n_cosets; c++) {
            int32_t i0 = 3 * c, i1 = i0 + 1, i2 = i0 + 2;
            int8_t a0t = mu_t[base_t+i0], a1t = mu_t[base_t+i1], a2t = mu_t[base_t+i2];
            int8_t a01 = mu_f1[base_t+i0], a11 = mu_f1[base_t+i1], a21 = mu_f1[base_t+i2];
            int8_t a02 = mu_f2[base_t+i0], a12 = mu_f2[base_t+i1], a22 = mu_f2[base_t+i2];
            int8_t pt0 = a0t*a1t, pt1 = a1t*a2t, pt2 = a2t*a0t;
            int8_t p10 = a01*a11, p11 = a11*a21, p12 = a21*a01;
            int8_t p20 = a02*a12, p21 = a12*a22, p22 = a22*a02;
            p2_t[base_t+i0]=pt0; p2_t[base_t+i1]=pt1; p2_t[base_t+i2]=pt2;
            p2_f1[base_t+i0]=p10; p2_f1[base_t+i1]=p11; p2_f1[base_t+i2]=p12;
            p2_f2[base_t+i0]=p20; p2_f2[base_t+i1]=p21; p2_f2[base_t+i2]=p22;
            s0 += pt0 + pt1 + pt2;
            s1 += p10 + p11 + p12;
            s2 += p20 + p21 + p22;
        }
        fsum_t[fid] = s0; fsum_f1[fid] = s1; fsum_f2[fid] = s2;
    }

    // Precollect P1P2R fiber indices once
    size_t *p12r_fids = (size_t *)malloc((size_t)n_fibers * sizeof(size_t));
    int n_p12r_all = 0;
    for (size_t fid = 0; fid < (size_t)n_fibers; fid++) {
        if (fib_cls[fid] == 3) p12r_fids[n_p12r_all++] = fid;
    }

    // Evaluate each slice x universe (0=TRUE, 1=Fake1, 2=Fake2)
    int32_t max_p_idx = 2 * POW3[2 * m];
    int32_t *p1_map = (int32_t *)malloc((size_t)max_p_idx * sizeof(int32_t));
    int32_t *p2_map = (int32_t *)malloc((size_t)max_p_idx * sizeof(int32_t));
    double rt_nA0 = sqrt((double)nA0);

    for (int sl = 0; sl < n_slices; sl++) {
        const uint8_t *a2m = &slice_a2_mask[(size_t)sl * nA2];
        memset(p1_map, -1, (size_t)max_p_idx * sizeof(int32_t));
        memset(p2_map, -1, (size_t)max_p_idx * sizeof(int32_t));
        int R_b = 0, C_b = 0;
        int32_t p1_list[1024];
        size_t *sl_fids = (size_t *)malloc((size_t)n_p12r_all * sizeof(size_t));
        int n_sl_fib = 0;
        for (int idx = 0; idx < n_p12r_all; idx++) {
            size_t fid = p12r_fids[idx];
            int32_t a2_off = (int32_t)(fid / nA1);
            if (!a2m[a2_off]) continue;
            sl_fids[n_sl_fib++] = fid;
            int32_t p1i = fib_p1[fid], p2i = fib_p2[fid];
            if (p1_map[p1i] < 0) { p1_map[p1i] = R_b; p1_list[R_b] = p1i; R_b++; }
            if (p2_map[p2i] < 0) { p2_map[p2i] = C_b++; }
        }
        // Build CSR grouping of sl_fids by r_i = p1_map[fib_p1[fid]]
        int *p1_cnt = (int *)calloc((size_t)R_b, sizeof(int));
        for (int i = 0; i < n_sl_fib; i++) p1_cnt[p1_map[fib_p1[sl_fids[i]]]]++;
        int *p1_off = (int *)malloc((size_t)(R_b + 1) * sizeof(int));
        p1_off[0] = 0;
        for (int r = 0; r < R_b; r++) p1_off[r + 1] = p1_off[r] + p1_cnt[r];
        int *p1_cur = (int *)malloc((size_t)R_b * sizeof(int));
        memcpy(p1_cur, p1_off, (size_t)R_b * sizeof(int));
        size_t *p1_csr = (size_t *)malloc((size_t)n_sl_fib * sizeof(size_t));
        for (int i = 0; i < n_sl_fib; i++) {
            size_t fid = sl_fids[i];
            int r = p1_map[fib_p1[fid]];
            p1_csr[p1_cur[r]++] = fid;
        }
        free(p1_cur); free(p1_cnt);

        for (int u = 0; u < 3; u++) {
            const int8_t *p2_arr = (u == 0) ? p2_t : ((u == 1) ? p2_f1 : p2_f2);
            const int32_t *fs_arr = (u == 0) ? fsum_t : ((u == 1) ? fsum_f1 : fsum_f2);

            double *B_mat = (double *)calloc((size_t)R_b * C_b, sizeof(double));
            uint8_t *B_nz = (uint8_t *)calloc((size_t)R_b * C_b, 1);
            double sum_pb = 0.0;
            for (int i = 0; i < n_sl_fib; i++) {
                size_t fid = sl_fids[i];
                int r_i = p1_map[fib_p1[fid]];
                int c_i = p2_map[fib_p2[fid]];
                double fv = (double)fs_arr[fid];
                B_mat[(size_t)r_i * C_b + c_i] += fv;
                B_nz[(size_t)r_i * C_b + c_i] = 1;
                sum_pb += fv;
            }
            int nnz_b = 0;
            double row_sq_sum = 0.0;
            for (int r = 0; r < R_b; r++) {
                double rs = 0.0;
                for (int c = 0; c < C_b; c++) {
                    nnz_b += B_nz[(size_t)r * C_b + c];
                    rs += B_mat[(size_t)r * C_b + c];
                }
                row_sq_sum += rs * rs;
            }
            double stB[8];
            q3_analyze_rect_matrix(B_mat, R_b, C_b, stB);
            double b_rms_rt = (stB[4] > 0.0 && nnz_b > 0) ? (sqrt(stB[4] / (double)nnz_b) / rt_nA0) : 0.0;
            double b_row_coh = (stB[4] > 0.0) ? (row_sq_sum / stB[4]) : 0.0;
            free(B_mat); free(B_nz);

            // Fixed-P1 K^{(P1)} metrics across occurring P1 with >= 2 columns in slice (parallelized!)
            double sum_k_op = 0.0, sum_k_tr4 = 0.0, sum_k_off = 0.0;
            int n_k_used = 0;
            #pragma omp parallel for schedule(dynamic, 4) reduction(+:sum_k_op,sum_k_tr4,sum_k_off,n_k_used)
            for (int pi = 0; pi < R_b; pi++) {
                int st = p1_off[pi], en = p1_off[pi + 1];
                int C_k = en - st;
                if (C_k < 2) continue;
                double *K_mat = (double *)malloc((size_t)nA0 * C_k * sizeof(double));
                double *r_sum = (double *)calloc((size_t)nA0, sizeof(double));
                for (int c = 0; c < C_k; c++) {
                    size_t base_t = p1_csr[st + c] * nA0;
                    for (int32_t r = 0; r < nA0; r++) {
                        double kv = (double)p2_arr[base_t + r];
                        K_mat[(size_t)r * C_k + c] = kv;
                        r_sum[r] += kv;
                    }
                }
                double stK[8];
                q3_analyze_rect_matrix(K_mat, nA0, C_k, stK);
                double n2 = 0.0;
                for (int32_t r = 0; r < nA0; r++) n2 += r_sum[r] * r_sum[r];
                double off_d = (stK[4] > 0.0) ? ((n2 - stK[4]) / stK[4]) : 0.0;
                sum_k_op += stK[3];
                sum_k_tr4 += stK[7];
                sum_k_off += fabs(off_d);
                n_k_used++;
                free(K_mat); free(r_sum);
            }

            double b_op_mp = stB[3];
            double b_tr4_mp = stB[7];
            double pb_bias = fabs(sum_pb) / ((double)n_sl_fib * rt_nA0);
            double k_op_mp = (n_k_used > 0) ? (sum_k_op / n_k_used) : 0.0;
            double k_tr4_mp = (n_k_used > 0) ? (sum_k_tr4 / n_k_used) : 0.0;
            double k_off = (n_k_used > 0) ? (sum_k_off / n_k_used) : 0.0;

            // Two Scale-Invariant Frozen Independent Observables (calibrated strictly at m = 2):
            // Obs 1: Global B_PieceB normalized RMS/sqrt(nA0) + sqrt-normalized PB bias + row coherence
            double obs1 = b_rms_rt + 1.2 * pb_bias + 0.35 * b_row_coh;
            // Obs 2: Fixed-P1 K^{(P1)} A0-outside |Off/Diag| + excess Tr4/MP + excess op/MP
            double obs2 = k_off + 0.25 * (k_tr4_mp > 1.2 ? (k_tr4_mp - 1.2) : 0.0) + 0.2 * (k_op_mp > 1.1 ? (k_op_mp - 1.1) : 0.0);

            double *mo = &out_metrics[(sl * 3 + u) * 8];
            mo[0] = b_rms_rt; mo[1] = b_row_coh; mo[2] = pb_bias;
            mo[3] = k_op_mp; mo[4] = k_tr4_mp; mo[5] = k_off;
            mo[6] = obs1; mo[7] = obs2;
        }
        (void)p1_list;
        free(sl_fids); free(p1_off); free(p1_csr);
    }

    free(p12r_fids);
    free(p1_map); free(p2_map);
    free(p2_t); free(p2_f1); free(p2_f2);
    free(fsum_t); free(fsum_f1); free(fsum_f2);
    free(a0_sw); free(a0_3);
    free(fib_cls); free(fib_semi); free(fib_p1); free(fib_p2);
    free(fib_d1); free(fib_r1_2); free(fib_rR_2); free(fib_R);
    free(mu_t); free(mu_f1); free(mu_f2);
}
"""


def compile_and_load_c_kernel(tmp_dir: Path) -> tuple[ctypes.CDLL, list[Any], Path]:
    gcc = shutil.which("gcc")
    if not gcc:
        raise RuntimeError("gcc not found in PATH; MinGW gcc with OpenMP is required.")
    c_path = tmp_dir / "exp56_q3_kernel.c"
    ext = ".dll" if os.name == "nt" else ".so"
    lib_path = tmp_dir / f"exp56_q3_kernel{ext}"
    c_path.write_text(EXP56_C_SOURCE, encoding="utf-8", newline="\n")
    cmd = [gcc, "-O3", "-fopenmp", "-march=native", "-shared", str(c_path), "-o", str(lib_path), "-lm"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"gcc compile failed:\n{res.stderr}\n{res.stdout}")
    dll_handles: list[Any] = []
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        dll_handles.append(os.add_dll_directory(str(Path(gcc).parent)))
        dll_handles.append(os.add_dll_directory(str(tmp_dir)))
    lib = ctypes.CDLL(str(lib_path))

    lib.q3_init.argtypes = [ctypes.c_int]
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
    lib.q3_frob_cr_prime_sw.argtypes = [ctypes.c_uint64]
    lib.q3_frob_cr_prime_sw.restype = ctypes.c_uint64
    lib.q3_analyze_rect_matrix.argtypes = [
        ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double),
    ]
    lib.q3_analyze_rect_matrix.restype = None
    lib.q3_run_part0_m.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
    ]
    lib.q3_run_part0_m.restype = None
    lib.q3_verify_lattice_p1_batch.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.POINTER(ctypes.c_int64),
    ]
    lib.q3_verify_lattice_p1_batch.restype = None
    lib.q3_analyze_p1_toeplitz_batch.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.q3_analyze_p1_toeplitz_batch.restype = None
    lib.q3_collect_pieceb_bilinear.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
    ]
    lib.q3_collect_pieceb_bilinear.restype = ctypes.c_int
    lib.q3_redteam_eval_m.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double),
    ]
    lib.q3_redteam_eval_m.restype = None
    return lib, dll_handles, lib_path


def c_analyze_real_matrix(lib: ctypes.CDLL, M: list[list[float]]) -> dict[str, float]:
    R = len(M)
    C = len(M[0]) if R > 0 else 0
    if R == 0 or C == 0:
        return {"R": R, "C": C, "sv1": 0.0, "sv2": 0.0, "mp_edge": 0.0, "op_mp": 0.0,
                "tr2": 0.0, "tr4": 0.0, "mp_tr4": 0.0, "tr4_mp": 0.0}
    buf = (ctypes.c_double * (R * C))()
    k = 0
    for row in M:
        for v in row:
            buf[k] = v
            k += 1
    out = (ctypes.c_double * 8)()
    lib.q3_analyze_rect_matrix(buf, R, C, out)
    return {
        "R": R, "C": C, "sv1": out[0], "sv2": out[1], "mp_edge": out[2], "op_mp": out[3],
        "tr2": out[4], "tr4": out[5], "mp_tr4": out[6], "tr4_mp": out[7],
    }


def swtoi_py(sw: int) -> int:
    v = 0
    p = 1
    while sw:
        v += (sw & 3) * p
        sw >>= 3
        p *= 3
    return v


# ---------------------------------------------------------------------------
# Section 2: Startup Self-Tests
# ---------------------------------------------------------------------------

def run_startup_selftests(lib: ctypes.CDLL, rng: random.Random) -> int:
    checks = 0
    # 1. C sieve mu vs independent Python DDF mu across deg 4..14
    for d in (4, 6, 9, 12, 14):
        base = 3 ** d
        for _ in range(100):
            idx = base + rng.randrange(base)
            assert lib.q3_get_mu(idx) == mu_ddf_exact(itop(idx)), f"mu mismatch at deg={d}, idx={idx}"
            checks += 1

    # 2. C SWAR jacobi, ddf_max, inv_mod, frob_cuberoot_prime vs Python
    for dM in (3, 5, 7, 10):
        base = 3 ** dM
        irreds = [idx for idx in range(base, 2 * base) if lib.q3_get_irred(idx)]
        for _ in range(40):
            m_idx = base + rng.randrange(base)
            a_idx = rng.randrange(base * 3)
            M, A = itop(m_idx), itop(a_idx)
            assert lib.q3_jacobi_sw(itosw_py(a_idx), itosw_py(m_idx)) == jacobi_f3_py(A, M)
            checks += 1
            if mu_ddf_exact(M) != 0:
                assert lib.q3_ddf_max_sw(itosw_py(m_idx)) == max(ddf_degs_py(M) or [0])
                checks += 1
        for p_idx in rng.sample(irreds, min(20, len(irreds))):
            P = itop(p_idx)
            r_c = swtoi_py(lib.q3_frob_cr_prime_sw(itosw_py(p_idx)))
            r_py = ptoi(frob_cuberoot_prime(P))
            assert r_c == r_py
            a_idx = 1 + rng.randrange(base - 1)
            inv_c = swtoi_py(lib.q3_inv_mod_sw(itosw_py(a_idx), itosw_py(p_idx)))
            inv_py = poly_inv_mod(itop(a_idx), P)
            assert inv_py is not None and inv_c == ptoi(inv_py)
            checks += 2

    # 3. Direct pure-Python check of Pellet-Stickelberger + A2^2 collapse at m = 1, 2
    for m in (1, 2):
        for a2_i in range(3 ** m, 2 * (3 ** m)):
            A2 = itop(a2_i)
            tA23 = (0,) + poly_frob3(A2)
            t2A23 = (0, 0) + poly_frob3(A2)
            for a1_i in range(3 ** (m + 1)):
                A1 = itop(a1_i)
                if poly_gcd(A1, A2) != (1,):
                    continue
                G_mon = poly_sub(tA23, poly_frob3(A1))
                facs = ddf_factor_sqf_py(G_mon)
                P1 = facs[0]
                R_cof, _ = poly_divmod(G_mon, P1)
                r1 = frob_cuberoot_prime(P1)
                r1_2 = poly_mod(poly_mul(r1, r1), P1)
                rR = frob_cuberoot_crt(facs[1:], R_cof)
                rR_2 = poly_mod(poly_mul(rR, rR), R_cof) if len(R_cof) > 1 else ()
                assert poly_mod(poly_sub(A1, poly_mul(r1, A2)), P1) == ()
                base_F = poly_add((0,) + poly_frob3(A1), t2A23)
                for a0_i in range(3 ** (m + 1)):
                    A0 = itop(a0_i)
                    F = poly_add(poly_frob3(A0), base_F)
                    prod = mu_ddf_exact(F) * mu_ddf_exact(poly_add(F, (1,)))
                    z1 = poly_sub(A0, poly_mul(r1_2, A2))
                    psi1 = jacobi_f3_py(poly_mul(z1, poly_add(z1, (1,))), P1)
                    if len(R_cof) > 1:
                        z2 = poly_sub(A0, poly_mul(rR_2, A2))
                        psi2 = jacobi_f3_py(poly_mul(z2, poly_add(z2, (1,))), R_cof)
                    else:
                        psi2 = 1
                    assert prod == psi1 * psi2
                    checks += 1

    # 4. Cross-check C eigensolver vs Python Gram power/trace on random rect matrix
    M_ref = [[rng.gauss(0.0, 1.0) for _ in range(17)] for _ in range(29)]
    st_c = c_analyze_real_matrix(lib, M_ref)
    st_py = analyze_real_matrix_py(M_ref)
    assert abs(st_c["sv1"] - st_py["sv1"]) / st_py["sv1"] < 1e-11
    assert abs(st_c["tr2"] - st_py["tr2"]) / st_py["tr2"] < 1e-11
    assert abs(st_c["tr4"] - st_py["tr4"]) / st_py["tr4"] < 1e-11
    checks += 3
    return checks


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Cube-Root Lattice & Split-Factor Character Collapse
# ---------------------------------------------------------------------------

def run_part0_lattice_and_collapse(lib: ctypes.CDLL) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 118)
    print("[PART 0] Char-3 Cube-Root Lattice Bijection & Split-Factor Character Collapse (m = 1, 2, 3, 4 Exhaustive)")
    print("=" * 118)

    total_checks = 0
    primes_by_deg: dict[int, list[int]] = {}
    for d in range(1, 9):
        primes_by_deg[d] = [idx for idx in range(3 ** d, 2 * (3 ** d)) if lib.q3_get_irred(idx)]

    print("  [0A] Exhaustive Cube-Root Lattice Bijection P_1 | (A_1^3 - U A_2^3) <==> A_1 === r_{P_1} A_2 (mod P_1):")
    print(f"       {'m':>1s} | {'d_1':>3s} | {'band':>14s} | {'#P_1':>5s} | {'cube_mism':>9s} | {'lat_mism':>8s} | "
          f"{'mean|Lam|':>9s} | {'3^(2m+1-d1)':>11s} | {'mean|Lam_cop|':>13s} | {'mean|Lam_PB|':>12s}")
    print("       " + "-" * 104)

    for m in (1, 2, 3, 4):
        d_lo = m + 1
        d_hi = (3 * m) // 2
        degs_to_test = list(range(d_lo, d_hi + 1))
        if m in (1, 3):
            degs_to_test.append((3 * m + 1) // 2)
        for d1 in degs_to_test:
            p_list = primes_by_deg[d1]
            arr = (ctypes.c_uint64 * len(p_list))(*(itosw_py(x) for x in p_list))
            out_s = (ctypes.c_int64 * 6)()
            lib.q3_verify_lattice_p1_batch(m, arr, len(p_list), out_s)
            assert out_s[1] == 0 and out_s[2] == 0, f"Lattice mismatch m={m}, d1={d1}: {list(out_s)}"
            n_p = out_s[0]
            band = "(m, 1.5m]" if d1 <= d_hi else "edge (3m+1)/2"
            print(f"       {m:1d} | {d1:3d} | {band:>14s} | {n_p:5d} | {out_s[1]:9d} | {out_s[2]:8d} | "
                  f"{out_s[3]/n_p:9.2f} | {3**(2*m+1-d1):11d} | {out_s[4]/n_p:13.2f} | {out_s[5]/n_p:12.2f}")
            total_checks += n_p * (3 ** (2 * m + 1))

    print("\n  [0B] Exhaustive Split-Factor Character Collapse & Piece B Census (m = 1, 2, 3, 4 — ALL Piece B Triples):")
    print(f"       {'m':>1s} | {'CopPairs':>8s} | {'PieceB%':>7s} | {'P1P2R%':>7s} | {'SemiP1P2%':>9s} | {'PB_Triples':>10s} | "
          f"{'AllMism':>7s} | {'Sum_Cop':>9s} | {'Sum_PB':>8s} | {'Sum_P1P2R':>9s} | {'Semi(d1,d2) Counts'}")
    print("       " + "-" * 114)

    p0_summary: dict[int, dict[str, Any]] = {}
    for m in (1, 2, 3, 4):
        oc = (ctypes.c_int64 * 24)()
        os_ = (ctypes.c_int64 * 4)()
        odp = (ctypes.c_int64 * 256)()
        lib.q3_run_part0_m(m, oc, os_, odp)
        mism_tot = sum(oc[9:17])
        assert mism_tot == 0, f"Part 0 collapse mismatches at m={m}: {list(oc[9:17])}"
        total_checks += int(oc[17])
        dp_str = ", ".join(
            f"({d1},{d2}):{odp[d1*16+d2]}"
            for d1 in range(1, 16) for d2 in range(1, 16) if odp[d1 * 16 + d2] > 0
        )
        c_cop, c_pb, c_p12r, c_semi = int(oc[0]), int(oc[2]), int(oc[4]), int(oc[5])
        print(f"       {m:1d} | {c_cop:8d} | {c_pb/c_cop:6.2%} | {c_p12r/c_cop:6.2%} | {c_semi/c_cop:8.2%} | "
              f"{oc[6]:10d} | {mism_tot:7d} | {os_[0]:9d} | {os_[1]:8d} | {os_[2]:9d} | {dp_str}")
        p0_summary[m] = {
            "c_cop": c_cop, "c_pa": int(oc[1]), "c_pb": c_pb, "c_sm": int(oc[3]),
            "c_p12r": c_p12r, "c_semi": c_semi, "t_pb": int(oc[6]), "checks": int(oc[17]),
            "sum_cop": int(os_[0]), "sum_pb": int(os_[1]), "sum_p12r": int(os_[2]), "sum_semi": int(os_[3]),
        }

    print(f"  Part 0 completed cleanly: {total_checks:,} exact checks, 0 mismatches ({time.perf_counter() - t0:.2f}s).\n")
    return {"primes_by_deg": primes_by_deg, "p0_summary": p0_summary, "total_checks": total_checks}


# ---------------------------------------------------------------------------
# Section 4: Part 1 -- Fixed-P_1 K^{(P_1)}, P_1-Fourier, & Bilinear B_PieceB
# ---------------------------------------------------------------------------

def run_part1_matrices_and_fourier(lib: ctypes.CDLL, p0_data: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 118)
    print("[PART 1] Fixed-P_1 Toeplitz K^{(P_1)}(A_0, A_2), P_1-Fourier Completion, & Bilinear B_PieceB (m = 2, 3, 4, 5)")
    print("=" * 118)

    primes_by_deg: dict[int, list[int]] = p0_data["primes_by_deg"]
    rng = random.Random(20261215)

    # 1A & 1B: Fixed-P_1 K^{(P_1)}(A_0, A_2) & P_1-Fourier Completion (m=2..4 exhaustive; m=5 stratified)
    print("  [1A] Fixed-P_1 Matrix K^{(P_1)}(A_0, A_2) = mu(F)mu(F+1) 1_{PieceB} & A_0-Outside CS (m=2..4 exh, m=5 strat):")
    print(f"       {'m':>1s} | {'d_1':>3s} | {'#P1_used':>8s} | {'Mean|Lam|':>9s} | {'op/MP':>6s} | {'Tr4/MP':>7s} | "
          f"{'CS_A0/Trv':>9s} | {'Diag/Trv':>8s} | {'3^-(m-d1/2)':>11s} | {'Off/Diag':>8s} | {'T_op/MP':>7s} | {'|S|/Trv':>7s}")
    print("       " + "-" * 114)

    k_summary: dict[tuple[int, int], dict[str, float]] = {}
    fourier_rows: list[tuple[int, int, dict[str, float]]] = []
    m5_cross_checks = 0

    for m in (2, 3, 4, 5):
        nA0 = 3 ** (m + 1)
        d_lo = m + 1
        d_hi = (3 * m) // 2
        degs_p1 = list(range(d_lo, d_hi + 1))
        if m == 3:
            degs_p1.append(5)

        for d1 in degs_p1:
            p_all = primes_by_deg[d1]
            if m <= 4:
                p_list = p_all
                tag = "exh"
            else:
                # m = 5: exhaustive on d_1=6 (116 primes), stratified 48 primes across orbits on d_1=7 (312 primes)
                if len(p_all) <= 120:
                    p_list = p_all
                    tag = "exh"
                else:
                    step = max(1, len(p_all) // 48)
                    p_list = p_all[::step][:48]
                    tag = "strat"

            arr = (ctypes.c_uint64 * len(p_list))(*(itosw_py(x) for x in p_list))
            out_r = (ctypes.c_double * (len(p_list) * 24))()
            samp_a2 = (ctypes.c_int32 * 256)()
            samp_cnt = ctypes.c_int32(0)
            lib.q3_analyze_p1_toeplitz_batch(m, arr, len(p_list), 0, out_r, samp_a2, ctypes.byref(samp_cnt))

            # Independent DDF cross-check on m = 5 sample columns
            if m == 5 and samp_cnt.value > 0:
                P1_0 = itop(p_list[0])
                r1_0 = frob_cuberoot_prime(P1_0)
                r1_0_2 = poly_mod(poly_mul(r1_0, r1_0), P1_0)
                for ci in range(min(4, samp_cnt.value)):
                    A2 = itop(int(samp_a2[ci]))
                    A1 = poly_mod(poly_mul(r1_0, A2), P1_0)
                    G_mon = poly_sub((0,) + poly_frob3(A2), poly_frob3(A1))
                    R_cof, rem = poly_divmod(G_mon, P1_0)
                    assert not rem
                    facs_r = ddf_factor_sqf_py(R_cof)
                    rR = frob_cuberoot_crt(facs_r, R_cof)
                    rR_2 = poly_mod(poly_mul(rR, rR), R_cof)
                    base_F = poly_add((0,) + poly_frob3(A1), (0, 0) + poly_frob3(A2))
                    for a0_i in range(0, nA0, 121):
                        A0 = itop(a0_i)
                        F = poly_add(poly_frob3(A0), base_F)
                        prod_ddf = mu_ddf_exact(F) * mu_ddf_exact(poly_add(F, (1,)))
                        z1 = poly_sub(A0, poly_mul(r1_0_2, A2))
                        z2 = poly_sub(A0, poly_mul(rR_2, A2))
                        psi1 = jacobi_f3_py(poly_mul(z1, poly_add(z1, (1,))), P1_0)
                        psi2 = jacobi_f3_py(poly_mul(z2, poly_add(z2, (1,))), R_cof)
                        assert prod_ddf == psi1 * psi2
                        m5_cross_checks += 1

            valid = []
            for pi in range(len(p_list)):
                base = pi * 24
                if out_r[base + 23] > 0.5:
                    valid.append([out_r[base + k] for k in range(24)])
                    assert out_r[base + 21] < 1e-8, f"Fourier recon err={out_r[base + 21]}"
            assert len(valid) > 0

            n_u = len(valid)
            mean_c = sum(v[0] for v in valid) / n_u
            mean_op_mp = sum(v[4] for v in valid) / n_u
            mean_tr4_mp = sum(v[7] for v in valid) / n_u
            mean_sv1 = sum(v[2] for v in valid) / n_u
            mean_mp = sum(v[3] for v in valid) / n_u
            mean_tr4 = sum(v[6] for v in valid) / n_u
            mean_diag = sum(v[8] for v in valid) / n_u
            mean_cs = sum(v[9] for v in valid) / n_u
            mean_off = sum(v[10] for v in valid) / n_u
            mean_abs_s = sum(v[11] for v in valid) / n_u
            mean_t_op = sum(v[12] for v in valid) / n_u
            mean_t_tr4 = sum(v[13] for v in valid) / n_u
            triv_mean = nA0 * mean_c
            diag_r = sum(v[8] / (nA0 * v[0]) for v in valid) / n_u
            cs_r = sum(v[9] / (nA0 * v[0]) for v in valid) / n_u
            s_r = sum(v[11] / (nA0 * v[0]) for v in valid) / n_u
            theo_diag = 3.0 ** (-(m - d1 / 2.0))

            print(f"       {m:1d} | {d1:3d} | {n_u:4d}({tag[0]}) | {mean_c:9.2f} | {mean_op_mp:6.3f} | {mean_tr4_mp:7.3f} | "
                  f"{cs_r:9.4f} | {diag_r:8.4f} | {theo_diag:11.4f} | {mean_off:+8.3f} | {mean_t_op:7.3f} | {s_r:7.4f}")

            q1 = float(3 ** d1)
            sqrt_q1 = math.sqrt(q1)
            max_hat0 = max(v[14] for v in valid)
            max_weil_r = max(v[15] for v in valid) / (2.0 * sqrt_q1)
            assert abs(max_hat0 - 1.0) < 1e-8 and max_weil_r <= 1.0 + 1e-9
            l1_hat_r = sum(v[16] for v in valid) / (n_u * sqrt_q1)
            z_ratio = sum(v[18] / v[17] for v in valid) / n_u
            pars_r = sum(v[19] / (nA0 * v[0]) for v in valid) / n_u
            four_l1_r = sum(v[20] / (nA0 * v[0]) for v in valid) / n_u

            k_summary[(m, d1)] = {
                "n_used": float(n_u), "mean_c": mean_c, "sv1": mean_sv1, "mp": mean_mp,
                "op_mp": mean_op_mp, "tr4": mean_tr4, "tr4_mp": mean_tr4_mp,
                "diag": mean_diag, "cs": mean_cs, "diag_r": diag_r, "cs_r": cs_r,
                "off_diag": mean_off, "abs_s": mean_abs_s, "triv": triv_mean,
                "t_op_mp": mean_t_op, "t_tr4_mp": mean_t_tr4,
            }
            fourier_rows.append((m, d1, {
                "hat0": max_hat0, "weil_r": max_weil_r, "l1_hat_r": l1_hat_r,
                "z_ratio": z_ratio, "pars_r": pars_r, "four_l1_r": four_l1_r,
            }))

    print("\n  [1B] P_1-Fourier Completion of psi_1(A_0 - r_{P_1}^2 A_2) & z-Bucket Parseval Audit (m = 2..5):")
    print(f"       {'m':>1s} | {'d_1':>3s} | {'|hat0|':>6s} | {'max|hat|/2rtP1':>14s} | {'L1_hat/rtP1':>11s} | "
          f"{'z_Sq/z_Diag':>11s} | {'Pars_z/Triv':>11s} | {'FourL1/Triv':>11s} | {'K_op/MP':>7s} vs {'T_op/MP':>7s}")
    print("       " + "-" * 112)
    for m, d1, fr in fourier_rows:
        ks = k_summary[(m, d1)]
        print(f"       {m:1d} | {d1:3d} | {fr['hat0']:6.2f} | {fr['weil_r']:14.4f} | {fr['l1_hat_r']:11.4f} | "
              f"{fr['z_ratio']:11.4f} | {fr['pars_r']:11.4f} | {fr['four_l1_r']:11.4f} | {ks['op_mp']:7.3f}    {ks['t_op_mp']:7.3f}")

    # Scaling slopes for K^{(P_1)} along upper band d_1 = floor(1.5m) -> (3, 4, 6, 7) and lower d_1 = m+1 -> (3, 4, 5, 6)
    print("\n  [1B-Slope] Empirical log_3 Scaling Slopes of Fixed-P_1 K^{(P_1)} (m = 2 -> 3 -> 4 -> 5):")
    for lbl, seq in [
        ("Lower d_1 = m + 1", [(2, 3), (3, 4), (4, 5), (5, 6)]),
        ("Upper d_1 ~ 1.5m", [(2, 3), (3, 4), (4, 6), (5, 7)]),
    ]:
        print(f"       {lbl}:")
        for i in range(len(seq) - 1):
            m1, d_a = seq[i]
            m2, d_b = seq[i + 1]
            k1, k2 = k_summary[(m1, d_a)], k_summary[(m2, d_b)]
            sl_op = math.log(k2["sv1"] / k1["sv1"], 3)
            sl_tr4 = math.log((k2["tr4"] ** 0.25) / (k1["tr4"] ** 0.25), 3)
            sl_diag = math.log(k2["diag"] / k1["diag"], 3)
            sl_cs = math.log(k2["cs"] / k1["cs"], 3)
            sl_trv = math.log(k2["triv"] / k1["triv"], 3)
            print(f"         m={m1}(d1={d_a})->{m2}(d1={d_b}): sv1={sl_op:.3f}, Tr4^(1/4)={sl_tr4:.3f}, "
                  f"Diag_A0={sl_diag:.3f}, CS_A0={sl_cs:.3f}, Triv={sl_trv:.3f} (Diag sav={sl_trv - sl_diag:+.3f})")

    # 1C: Global Piece B Prime-Pair Bilinear Matrix B_PieceB(P_1, P_2) (m = 2, 3, 4)
    print("\n  [1C] Global Piece B Prime-Pair Bilinear Matrix B_PieceB(P_1, P_2) (m = 2, 3, 4 Exhaustive):")
    print(f"       {'m':>1s} | {'Slice':16s} | {'R x C':>11s} | {'nnz':>5s} | {'RMS':>6s} | {'rtA0':>5s} | "
          f"{'op/MP':>6s} | {'gap12':>5s} | {'Tr4/MP':>6s} | {'P1out/Trv':>9s} | {'P2out/Trv':>9s} | {'CSop/Trv':>8s} | {'|Sum|/Trv':>9s}")
    print("       " + "-" * 124)

    b_summary: dict[tuple[int, str], dict[str, float]] = {}
    for m in (2, 3, 4):
        nA0 = 3 ** (m + 1)
        rtA0 = math.sqrt(float(nA0))
        max_cap = 2 * (3 ** (2 * m))
        p1_arr = (ctypes.c_int32 * max_cap)()
        p2_arr = (ctypes.c_int32 * max_cap)()
        a2_arr = (ctypes.c_int32 * max_cap)()
        d1_arr = (ctypes.c_int32 * max_cap)()
        d2_arr = (ctypes.c_int32 * max_cap)()
        sm_arr = (ctypes.c_int32 * max_cap)()
        sf_arr = (ctypes.c_int32 * max_cap)()
        smon_arr = (ctypes.c_int32 * max_cap)()
        cnt = lib.q3_collect_pieceb_bilinear(m, p1_arr, p2_arr, a2_arr, d1_arr, d2_arr, sm_arr, sf_arr, smon_arr, max_cap)
        assert cnt <= max_cap

        records = [
            (int(p1_arr[i]), int(p2_arr[i]), int(d1_arr[i]), int(d2_arr[i]), int(sm_arr[i]), int(sf_arr[i]), int(smon_arr[i]))
            for i in range(cnt)
        ]
        # Verify exact match of sum against Part 0
        assert sum(r[5] for r in records) == p0_data["p0_summary"][m]["sum_p12r"]
        assert sum(r[5] for r in records if r[4] == 1) == p0_data["p0_summary"][m]["sum_semi"]

        slices_b: list[tuple[str, list[tuple[int, int, int, int, int, int, int]], bool]] = [
            ("Semi_ALL(A0<=m)", [r for r in records if r[4] == 1], False),
            ("Semi_ALL(A0_mon)", [r for r in records if r[4] == 1], True),
            ("P1P2R_ALL(A0<=m)", records, False),
        ]
        deg_pairs = sorted({(r[2], r[3]) for r in records if r[4] == 1})
        for dp in deg_pairs:
            slices_b.append((f"Semi_{dp[0]}x{dp[1]}", [r for r in records if r[4] == 1 and (r[2], r[3]) == dp], False))

        for sl_name, sub, use_monic in slices_b:
            box_sz = (3 ** m) if use_monic else nA0
            rt_box = math.sqrt(float(box_sz))
            mat_dict: dict[tuple[int, int], float] = defaultdict(float)
            for p1, p2, _, _, _, sf, smon in sub:
                mat_dict[(p1, p2)] += float(smon if use_monic else sf)
            p1s = sorted({k[0] for k in mat_dict})
            p2s = sorted({k[1] for k in mat_dict})
            p1i = {p: i for i, p in enumerate(p1s)}
            p2i = {p: i for i, p in enumerate(p2s)}
            Rb, Cb = len(p1s), len(p2s)
            B = [[0.0] * Cb for _ in range(Rb)]
            for (p1, p2), v in mat_dict.items():
                B[p1i[p1]][p2i[p2]] = v
            st = c_analyze_real_matrix(lib, B)
            nnz = len(mat_dict)
            rms = math.sqrt(st["tr2"] / max(1, nnz))
            row_sums = [sum(B[r]) for r in range(Rb)]
            col_sums = [sum(B[r][c] for r in range(Rb)) for c in range(Cb)]
            p1_out = math.sqrt(Rb * sum(x * x for x in row_sums))
            p2_out = math.sqrt(Cb * sum(x * x for x in col_sums))
            tot_sum = abs(sum(row_sums))
            triv = float(len(sub) * box_sz)
            cs_op = math.sqrt(float(Rb * Cb)) * st["sv1"]
            gap12 = st["sv1"] / max(1e-12, st["sv2"])
            print(f"       {m:1d} | {sl_name:16s} | {Rb:4d} x {Cb:<4d} | {nnz:5d} | {rms:6.2f} | {rt_box:5.2f} | "
                  f"{st['op_mp']:6.3f} | {gap12:5.2f} | {st['tr4_mp']:6.3f} | {p1_out/triv:9.4f} | {p2_out/triv:9.4f} | "
                  f"{cs_op/triv:8.4f} | {tot_sum/triv:9.5f}")
            b_summary[(m, sl_name)] = {
                "R": float(Rb), "C": float(Cb), "nnz": float(nnz), "sv1": st["sv1"],
                "mp": st["mp_edge"], "op_mp": st["op_mp"], "tr4": st["tr4"], "tr4_mp": st["tr4_mp"],
                "p1_out": p1_out, "p2_out": p2_out, "cs_op": cs_op, "triv": triv, "tot_sum": tot_sum,
            }
        print("       " + "-" * 124)

    print("  [1C-Slope] Empirical log_3 Scaling Slopes of Global B_PieceB(P_1, P_2) (m = 2 -> 3 -> 4):")
    for sl_name in ("Semi_ALL(A0<=m)", "P1P2R_ALL(A0<=m)"):
        b2, b3, b4 = b_summary[(2, sl_name)], b_summary[(3, sl_name)], b_summary[(4, sl_name)]
        for ma, ba, mb, bb in [(2, b2, 3, b3), (3, b3, 4, b4)]:
            sl_sv1 = math.log(bb["sv1"] / ba["sv1"], 3)
            sl_tr4 = math.log((bb["tr4"] ** 0.25) / (ba["tr4"] ** 0.25), 3)
            sl_cs = math.log(bb["cs_op"] / ba["cs_op"], 3)
            sl_p1 = math.log(bb["p1_out"] / ba["p1_out"], 3)
            sl_p2 = math.log(bb["p2_out"] / ba["p2_out"], 3)
            sl_trv = math.log(bb["triv"] / ba["triv"], 3)
            print(f"       {sl_name:16s} m={ma}->{mb}: sv1={sl_sv1:.3f}, Tr4^(1/4)={sl_tr4:.3f}, CS_RC_op={sl_cs:.3f}, "
                  f"P1_out={sl_p1:.3f}, P2_out={sl_p2:.3f}, Triv={sl_trv:.3f} (CS sav={sl_trv - sl_cs:+.3f})")

    print(f"  Part 1 completed cleanly ({m5_cross_checks} m=5 DDF cross-checks, 0 mismatches, {time.perf_counter() - t0:.2f}s).\n")
    return {"k_summary": k_summary, "fourier_rows": fourier_rows, "b_summary": b_summary, "m5_checks": m5_cross_checks}


# ---------------------------------------------------------------------------
# Section 5: Part 2 -- Step-6 Fraction Ledger & Red-Team Held-Out Separation
# ---------------------------------------------------------------------------

def run_part2_ledger_and_redteam(lib: ctypes.CDLL, p0_data: dict[str, Any], p1_data: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 118)
    print("[PART 2] Step-6 Exact `fractions.Fraction` Ledger & Red-Team Held-Out Separation (m = 2 -> 3, 4)")
    print("=" * 118)

    # 2A: Step-6 Exact Fraction Exponent Ledger (powers of 3^m; Trivial = 3, 3^{n/6} target = 5/2)
    print("  [2A] Step-6 Exact `fractions.Fraction` Exponent Ledger Across beta = d_1 / m in (1, 3/2]:")
    print("       Ambient X = 3^{3m+2}. Benchmark in units of m: Trivial = 3, Target 3^{n/6} = 5/2 (Sav >= 1/2). Sav = 3 - E.")
    betas = [
        ("1+ (d1=m+)", Fraction(1, 1)),
        ("9/8", Fraction(9, 8)),
        ("5/4", Fraction(5, 4)),
        ("4/3", Fraction(4, 3)),
        ("3/2 (1/2 degG)", Fraction(3, 2)),
    ]

    # Rigorous exact Fraction assertions
    for b in (Fraction(9, 8), Fraction(5, 4), Fraction(4, 3), Fraction(3, 2)):
        assert Fraction(5, 1) / 2 + b / 2 > 3                             # exp31 y-dual CS stalls > 3 for all b > 1
        assert Fraction(2, 1) + b / 2 <= Fraction(11, 4)                   # A0-outside Diag <= 11/4 (Sav >= 1/4)
        assert 4 - b / 4 > 3                                               # Weil mod P1 P2 P2' loses > 3
        assert Fraction(1, 1) / (6 - b) < Fraction(1, 4)                   # Short-sum ratio < 1/4 sub-Burgess!
        assert Fraction(5, 2) + b / 4 <= Fraction(23, 8)                   # K^{(P1)} Tr4 MP-bulk <= 23/8 (Sav >= 1/8)
        assert 3 - b / 2 < Fraction(5, 2)                                  # Conditional B_PieceB sparse-MP < 5/2 (Sav > 1/2)!
        assert 3 - b / 4 <= Fraction(11, 4)                                # Conditional B_PieceB Tr4 <= 11/4 (Sav >= 1/4)

    hdr = (
        f"  {'beta=d1/m':15s} | {'exp31':>6s} | {'A0_Diag':>7s} | {'Weil_3P':>7s} | {'Len/3P':>6s} | "
        f"{'Four_zD':>7s} | {'K_Tr4*':>6s} | {'B_P1D*':>6s} | {'B_MP*':>6s} | {'B_Tr4*':>6s} | {'Sav_Diag':>8s}"
    )
    print(hdr)
    print("  " + "-" * 108)
    for lbl, b in betas:
        exp31 = (Fraction(5, 1) + b) / 2
        a0_diag = Fraction(2, 1) + b / 2
        weil_3p = Fraction(4, 1) - b / 4
        len_3p = Fraction(1, 1) / (6 - b)
        four_zd = Fraction(3, 2) + b
        k_tr4 = Fraction(5, 2) + b / 4
        b_p1d = Fraction(3, 2) + b / 2
        b_mp = Fraction(3, 1) - b / 2
        b_tr4 = Fraction(3, 1) - b / 4
        sav_diag = Fraction(3, 1) - a0_diag
        print(
            f"  {lbl:15s} | {str(exp31):>6s} | {str(a0_diag):>7s} | {str(weil_3p):>7s} | {str(len_3p):>6s} | "
            f"{str(four_zd):>7s} | {str(k_tr4):>6s} | {str(b_p1d):>6s} | {str(b_mp):>6s} | {str(b_tr4):>6s} | {str(sav_diag):>8s}"
        )
    print("  Note (*): K_Tr4* assumes L^2-averaged off-diag C_{P1}(A2,A2') <= 3^{(2-beta/2)m} (Tr4 <= 3^{(4-beta)m});")
    print("            B_P1D*, B_MP*, B_Tr4* assume per-(P1,P2) A0-cancellation |B(P1,P2)| ~ 3^{m/2} (P1-out Diag w/o A0-cancel = A0_Diag = 2+beta/2).")

    # 2B: Red-Team Stealth Fakes & Strictly Frozen Held-Out Separation (m = 2 Design -> m = 3, 4 Held-Out)
    print("\n  [2B] Adversarial Red-Team Stealth Fakes & Frozen Held-Out Separation (m = 2 Design -> m = 3, 4 Held-Out):")

    def build_a2_slices(m_c: int) -> list[tuple[str, list[int]]]:
        p3m = 3 ** m_c
        a2s = [p3m + off for off in range(p3m)]
        slices: list[tuple[str, list[int]]] = []
        if m_c == 2:
            slices.append(("m2_FULL(9)", a2s))
            for c in (0, 1, 2):
                slices.append((f"m2_a1!={c}(6)", [a for a in a2s if itop(a)[1] != c]))
                slices.append((f"m2_A2(0)!={c}(6)", [a for a in a2s if itop(a)[0] != c]))
        else:
            for c in (0, 1, 2):
                slices.append((f"m{m_c}_a{m_c-1}={c}({3**(m_c-1)})", [a for a in a2s if itop(a)[m_c - 1] == c]))
                slices.append((f"m{m_c}_A2(0)={c}({3**(m_c-1)})", [a for a in a2s if itop(a)[0] == c]))
            if m_c == 3:
                orbs = sorted({agl1_orbit(itop(a)) for a in a2s}, key=lambda o: (len(o), o))
                unseen = sorted(ptoi(a) for o in (orbs[0], orbs[5], orbs[6]) for a in o)
                slices.append((f"m3_unseen_orbs({len(unseen)})", unseen))
            slices.append((f"m{m_c}_FULL({len(a2s)})", a2s))
        return slices

    def eval_redteam_m(m_c: int) -> tuple[list[tuple[str, dict[str, dict[str, float]]]], list[int]]:
        p3m = 3 ** m_c
        slices = build_a2_slices(m_c)
        n_sl = len(slices)
        mask_arr = (ctypes.c_uint8 * (n_sl * p3m))()
        for si, (_, a2_list) in enumerate(slices):
            base = si * p3m
            for a2_i in a2_list:
                mask_arr[base + (a2_i - p3m)] = 1
        inv_arr = (ctypes.c_int64 * 12)()
        met_arr = (ctypes.c_double * (n_sl * 3 * 8))()
        lib.q3_redteam_eval_m(m_c, mask_arr, n_sl, inv_arr, met_arr)

        # Strict assertions on stealth fake invariants (0 mismatches!)
        assert inv_arr[0] == 0 and inv_arr[1] == 0, f"Non-P1P2R / non-PieceB mismatch at m={m_c}: {inv_arr[0]}, {inv_arr[1]}"
        assert inv_arr[2] == 0 and inv_arr[3] == 0, f"Support mismatch at m={m_c}: {inv_arr[2]}, {inv_arr[3]}"
        assert inv_arr[4] == 0 and inv_arr[5] == 0, f"1-pt fiber marginal mismatch at m={m_c}: {inv_arr[4]}, {inv_arr[5]}"
        assert inv_arr[6] == 0 and inv_arr[7] == 0, f"1-pt global marginal mismatch at m={m_c}: {inv_arr[6]}, {inv_arr[7]}"
        assert inv_arr[11] > 0

        unames = ("TRUE", "PieceB_SplitBlind_Fake", "CubeRoot_PhaseLock_Fake")
        out_res: list[tuple[str, dict[str, dict[str, float]]]] = []
        for si, (sl_name, _) in enumerate(slices):
            s_dict: dict[str, dict[str, float]] = {}
            for ui, uname in enumerate(unames):
                base = (si * 3 + ui) * 8
                s_dict[uname] = {
                    "b_op_mp": met_arr[base + 0],
                    "b_tr4_mp": met_arr[base + 1],
                    "pb_bias": met_arr[base + 2],
                    "k_op_mp": met_arr[base + 3],
                    "k_tr4_mp": met_arr[base + 4],
                    "k_off": met_arr[base + 5],
                    "obs1": met_arr[base + 6],
                    "obs2": met_arr[base + 7],
                }
            out_res.append((sl_name, s_dict))
        return out_res, [int(x) for x in inv_arr]

    des_m2, inv_m2 = eval_redteam_m(2)
    ho_m3, inv_m3 = eval_redteam_m(3)
    ho_m4, inv_m4 = eval_redteam_m(4)

    for m_c, inv in ((2, inv_m2), (3, inv_m3), (4, inv_m4)):
        pct_match = inv[9] / max(1, inv[8])
        print(f"       [Stealth Invariants m={m_c}] Non-P1P2R/Non-PieceB match={pct_match:.2%} ({inv[9]:,}/{inv[8]:,}, 0 mism), "
              f"SqfSupp mism=0, 1pt-Fiber mism=0, 1pt-Global mism=0, ModP1P2R_fibs={inv[11]}")

    fakes = ("PieceB_SplitBlind_Fake", "CubeRoot_PhaseLock_Fake")
    max_t1 = max(r["TRUE"]["obs1"] for _, r in des_m2)
    min_f1 = min(r[fn]["obs1"] for _, r in des_m2 for fn in fakes)
    tau_1 = 0.5 * (max_t1 + min_f1)

    max_t2 = max(r["TRUE"]["obs2"] for _, r in des_m2)
    min_f2 = min(r[fn]["obs2"] for _, r in des_m2 for fn in fakes)
    tau_2 = 0.5 * (max_t2 + min_f2)

    assert max_t1 < tau_1 < min_f1, f"m=2 Obs1 overlap: TRUE_max={max_t1:.4f} vs FAKE_min={min_f1:.4f}"
    assert max_t2 < tau_2 < min_f2, f"m=2 Obs2 overlap: TRUE_max={max_t2:.4f} vs FAKE_min={min_f2:.4f}"

    print(f"\n       Frozen Thresholds Calibrated STRICTLY on m = 2 Design ({len(des_m2)} slices):")
    print(f"         Obs 1 (B_PieceB RMS/rtA0 + sqrt-bias + P1_row_coh < {tau_1:.4f}): "
          f"TRUE=[{min(r['TRUE']['obs1'] for _,r in des_m2):.4f}..{max_t1:.4f}] vs FAKE_min={min_f1:.4f}")
    print(f"         Obs 2 (K^(P1) |Off/Diag| + Tr4/op excess < {tau_2:.4f}): "
          f"TRUE=[{min(r['TRUE']['obs2'] for _,r in des_m2):.4f}..{max_t2:.4f}] vs FAKE_min={min_f2:.4f}")

    ho_summary: dict[str, tuple[int, int, int, int, int]] = {}
    for lbl, res_list in [("HELD-OUT m=3 (8 slices)", ho_m3), ("HELD-OUT m=4 (7 slices)", ho_m4)]:
        nsl = len(res_list)
        p1_t = sum(1 for _, r in res_list if r["TRUE"]["obs1"] < tau_1)
        p1_f = sum(1 for _, r in res_list for fn in fakes if r[fn]["obs1"] >= tau_1)
        p2_t = sum(1 for _, r in res_list if r["TRUE"]["obs2"] < tau_2)
        p2_f = sum(1 for _, r in res_list for fn in fakes if r[fn]["obs2"] >= tau_2)
        print(f"\n       {lbl}:")
        print(f"         Obs 1: TRUE={p1_t}/{nsl} [{min(r['TRUE']['obs1'] for _,r in res_list):.4f}..{max(r['TRUE']['obs1'] for _,r in res_list):.4f}] | "
              f"FAKE rej={p1_f}/{2*nsl} (min={min(r[fn]['obs1'] for _,r in res_list for fn in fakes):.4f})")
        print(f"         Obs 2: TRUE={p2_t}/{nsl} [{min(r['TRUE']['obs2'] for _,r in res_list):.4f}..{max(r['TRUE']['obs2'] for _,r in res_list):.4f}] | "
              f"FAKE rej={p2_f}/{2*nsl} (min={min(r[fn]['obs2'] for _,r in res_list for fn in fakes):.4f})")
        _, full_r = res_list[-1]
        for uname in ("TRUE",) + fakes:
            u = full_r[uname]
            print(f"           FULL {uname:24s}: B_rms/rt={u['b_op_mp']:.3f}, rowCoh={u['b_tr4_mp']:.3f}, bias_rt={u['pb_bias']:.4f} | "
                  f"K_op/MP={u['k_op_mp']:.3f}, K_Tr4={u['k_tr4_mp']:.3f}, |Off/D|={u['k_off']:.3f} | Obs1={u['obs1']:.4f}, Obs2={u['obs2']:.4f}")
        assert p1_t == nsl and p1_f == 2 * nsl, f"{lbl} Obs1 leak"
        assert p2_t == nsl and p2_f == 2 * nsl, f"{lbl} Obs2 leak"
        ho_summary[lbl] = (nsl, p1_t, p1_f, p2_t, p2_f)

    # Step-7 Honest Verdict
    k4_lo = p1_data["k_summary"][(4, 5)]
    k4_hi = p1_data["k_summary"][(4, 6)]
    k5_lo = p1_data["k_summary"][(5, 6)]
    k5_hi = p1_data["k_summary"][(5, 7)]
    b4_semi = p1_data["b_summary"][(4, "Semi_ALL(A0<=m)")]
    b4_p12r = p1_data["b_summary"][(4, "P1P2R_ALL(A0<=m)")]

    print("\n" + "=" * 118)
    print("[STEP 7] Honest Red-Team Verdict on Piece B (14.72%) Cube-Root Lattice & Split-Factor Bilinear")
    print("=" * 118)
    print("  1. VERDICT:")
    print("     - Algebraic Exactness:             [PROVED / 0 MISMATCHES] Cube-root lattice A_1 === r_{P1} A_2 (mod P_1) and A_2^2")
    print("                                        cancellation collapsing (Q_0 Q_1 / P_1)_3 into pure Toeplitz shift psi_1(A_0 - r_{P1}^2 A_2)")
    print("                                        hold identically across 100% of Piece B triples (m = 1..4).")
    print("     - Empirical / Spectral Regime:     [CONDITIONAL GO] Both K^{(P1)}(A_0, A_2) and B_PieceB(P_1, P_2) sit cleanly on MP")
    print("                                        scaling with positive saving: A_0-outside diagonal opens Sav >= 1/4 (> 0),")
    print("                                        and conditional B_PieceB(P1, P2) sparse-MP reaches Sav = beta/2 > 1/2 (clearing 3^{n/6}).")
    print("     - Unconditional Analytic Closure:  [STILL BLOCKED AT SPLIT-FACTOR WALL] Diagonal opens >= m/4 headroom, yet closing the")
    print("                                        off-diagonal C_{P1}(A_2, A_2') unconditionally hits modulus P_1 P_2 P_2' of degree")
    print("                                        (6 - beta)m >= 4.5m against A_0-box length m (ratio <= 2/9 < 1/4 sub-Burgess),")
    print("                                        while P_1-Fourier Parseval stalls at z-bucket off-diagonal (E = 3, Sav = 0).")
    print("  2. KEY NUMBERS AT m = 4, 5:")
    print(f"     - K^(P1) m=4 (d1=5,6): op/MP={k4_lo['op_mp']:.3f}/{k4_hi['op_mp']:.3f}, Tr4/MP={k4_lo['tr4_mp']:.3f}/{k4_hi['tr4_mp']:.3f}, "
          f"CS_A0/Trv={k4_lo['cs_r']:.4f}/{k4_hi['cs_r']:.4f}, Off/Diag={k4_lo['off_diag']:+.3f}/{k4_hi['off_diag']:+.3f}")
    print(f"     - K^(P1) m=5 (d1=6,7): op/MP={k5_lo['op_mp']:.3f}/{k5_hi['op_mp']:.3f}, Tr4/MP={k5_lo['tr4_mp']:.3f}/{k5_hi['tr4_mp']:.3f}, "
          f"CS_A0/Trv={k5_lo['cs_r']:.4f}/{k5_hi['cs_r']:.4f}, Off/Diag={k5_lo['off_diag']:+.3f}/{k5_hi['off_diag']:+.3f}")
    print(f"     - B_PieceB m=4 Semi:   {int(b4_semi['R'])}x{int(b4_semi['C'])} (nnz={int(b4_semi['nnz'])}), op/MP={b4_semi['op_mp']:.3f}, "
          f"Tr4/MP={b4_semi['tr4_mp']:.3f}, CSop/Trv={b4_semi['cs_op']/b4_semi['triv']:.4f}, |Sum|/Trv={b4_semi['tot_sum']/b4_semi['triv']:.5f}")
    print(f"     - B_PieceB m=4 P1P2R:  {int(b4_p12r['R'])}x{int(b4_p12r['C'])} (nnz={int(b4_p12r['nnz'])}), op/MP={b4_p12r['op_mp']:.3f}, "
          f"Tr4/MP={b4_p12r['tr4_mp']:.3f}, CSop/Trv={b4_p12r['cs_op']/b4_p12r['triv']:.4f}, |Sum|/Trv={b4_p12r['tot_sum']/b4_p12r['triv']:.5f}")
    print(f"     - Red-Team Held-Out:   100.0% separation (m=3: 8/8 & 16/16; m=4: 7/7 & 14/14; 0 leaks).")
    print(f"  Part 2 completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return {"tau_1": tau_1, "tau_2": tau_2, "ho_summary": ho_summary}


def main() -> None:
    t_start = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 56: Q3 Piece B Cube-Root Lattice & Split-Factor Bilinear Assault")
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    tmp_dir = Path(tempfile.mkdtemp(prefix="exp56_q3_"))
    dll_handles: list[Any] = []
    lib: ctypes.CDLL | None = None

    def _cleanup() -> None:
        nonlocal lib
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
            lib = None
        for h in dll_handles:
            try:
                h.close()
            except Exception:
                pass
        dll_handles.clear()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    atexit.register(_cleanup)

    try:
        lib, dll_handles, _ = compile_and_load_c_kernel(tmp_dir)
        lim = lib.q3_init(14)
        assert lim > 0, "C q3_init(14) failed"
        rng = random.Random(20261215)

        t_st = time.perf_counter()
        n_selftests = run_startup_selftests(lib, rng)
        print(f"[STARTUP] C/OpenMP kernel compiled, FastF3Sieve(14) ready, {n_selftests:,} self-tests PASSED (0 mism, {time.perf_counter()-t_st:.2f}s).\n")

        p0_data = run_part0_lattice_and_collapse(lib)
        p1_data = run_part1_matrices_and_fourier(lib, p0_data)
        run_part2_ledger_and_redteam(lib, p0_data, p1_data)

        tot_t = time.perf_counter() - t_start
        print(f"ALL ASSERTIONS PASSED (0 mismatches, 0 held-out leaks). Total runtime: {tot_t:.2f}s. EXIT=0")
    finally:
        _cleanup()


if __name__ == "__main__":
    main()
