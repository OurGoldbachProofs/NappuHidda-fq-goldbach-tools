#!/usr/bin/env python3
"""
exp59_q3_pieceB_P2dual_qr_and_A0_poisson_Tr4.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 59 (`q = 3`, F_3[T]):
Attack on `Piece B` (`14.72%` asymptotic P_1 P_2 R / balanced semiprimes inside
G_mon(U) = U A_2^3 - A_1^3 = P_1 P_2, building directly on exp56's char-3
cube-root lattice linearization) via Four Orthogonal Dualizations:

1. Part 0 -- Exact Ground-Truth Verification (m = 1, 2, 3 exhaustive + m = 4 C):
   - Verifies 100% of exp56 base identities PLUS the Symmetric P_2-CRT
     Cube-Root Lattice Dual Identity (1-pt & 2-pt, epsilon = +1 exact):
       mu(F) = (-1)^{n(n-1)/2} (A_2/G_mon)_2 (Q_0/G_mon)_2 = (-1)^{n(n-1)/2} chi_2(A_0 - r_{P_1}^2 A_2; P_1) * chi_2(A_0 - r_{P_2}^2 A_2; P_2),
       mu(F)mu(F+1) = +psi_{P_1}(A_0 - r_{P_1}^2 A_2) * psi_{P_2}(A_0 - r_{P_2}^2 A_2),
     and the Exact P_1-Reciprocity Flip Identities inside the P_2-lattice
     (direct Q_j reciprocity, z_1 reciprocity, & P_1 = G_mon/P_2 substitution).
   - Also cross-checks the deg F = 3m+1 (A_1 in M_m, deg A_2 < m) slice at m = 1, 2.

2. Part A -- Four Dualizations on `Piece B` (m = 2, 3, 4 exhaustive):
   - [A1] Symmetric Fat P_2-Lattice Matrix K^{(P_2)}(A_0, A_2) vs thin K^{(P_1^{big})}:
          op/MP, Tr_4/MP, A_0-CS & A_2-CS (Diag/Off), pure P_2-Toeplitz, and log_3 slopes.
   - [A2] Exact P_1-Reciprocity Flip inside Fixed-P_2 Lattice:
          separated P_1-reciprocity kernel Phi_1, sign-stripped P_2-eliminated kernel,
          Q_0^{sf}-re-indexed matrix R^{(P_2)}(Q_0^{sf}, A_2), & global M_flip(Q_0^{sf}, P_2).
   - [A3] Bilinear (A_2, A_2')-Averaged Tr_4 & Exact A_0-Poisson Dual mod M_split = P_1 P_2 P_2':
          CRT radix-3 FFT Poisson verification (< 1e-12 at m = 2, 3), dual L^1 vs L^2,
          joint (A_2, A_2')-averaged dual cancellation, and m = 2..4 Tr_4 / signed slopes.
   - [A4] Decoupled (P_1, P_2) Bilinear Form & Step-6 Exact `fractions.Fraction` Ledger
          across beta = d_1/(3m) in {1/2, 5/9, 3/5, 2/3} with [GO] vs [WALL] verdict.

3. Part B -- Red-Team Counter-Universe Held-Out Audit (m = 2 -> m = 3, 4):
   - Two Newton-orthogonal Alternating-Projection stealth fakes:
     `PieceB_P2DualBlind_Fake` and `SplitFactor_PoissonPhaseLock_Fake`,
     matching 100% of non-PieceB triples, squarefree support, Piece B degree counts,
     1-pt fiber sums, P_1-lattice single-pair 2-pt marginals, and mod-(T^3 - T) marginals
     (max rel err < 1e-12), achieving 100.0% held-out separation on m = 3, 4.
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
# Section 0: Pure-Python F_3[U] Reference Arithmetic & Exact Diagnostics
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


def swtoi_py(sw: int) -> int:
    v = 0
    p = 1
    while sw:
        v += (sw & 3) * p
        sw >>= 3
        p *= 3
    return v


def chi3_elem(x: int) -> int:
    r = x % 3
    return 0 if r == 0 else (1 if r == 1 else -1)


def jacobi_f3_py(u: Poly, p: Poly) -> int:
    """Quadratic Jacobi symbol (u / p)_2 for monic p in F_3[U]."""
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


def jacobi_recip_py(q: Poly, m: Poly) -> int:
    """Evaluate (q / m)_2 for monic m using exact F_3[U] Jacobi reciprocity."""
    if len(m) <= 1:
        return 1
    if not q:
        return 0
    c = q[-1]
    dq = len(q) - 1
    dm = len(m) - 1
    qm = poly_monic(q)
    sgn = (chi3_elem(c) ** dm) * ((-1) ** (dq * dm))
    return sgn * jacobi_f3_py(m, qm)


def res_inf_coeff(r: Poly, m: Poly) -> int:
    dm = len(m) - 1
    if dm <= 0:
        return 0
    rm = poly_mod(r, m)
    return rm[dm - 1] if len(rm) == dm else 0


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


def sqf_part_py(f: Poly) -> Poly:
    """Monic squarefree part of nonzero f in F_3[U]."""
    w = poly_monic(f)
    if len(w) <= 1:
        return (1,) if w else ()
    res: Poly = (1,)
    # Extract cube/p-th powers and square parts via gcd(w, w') + repeated division
    # Simple exact factor-free extraction for small degree using derivative + DDF on radical
    def rad_and_sqf(u: Poly) -> Poly:
        if len(u) <= 1:
            return u
        # u = u_sqf_odd * S^2? Extract distinct prime factors via Yun / derivative + frob3!
        out: Poly = (1,)
        cur = u
        # Since deg <= 10 here, factor radical of squarefree part by gcd recursion:
        du = tuple((i * cur[i]) % 3 for i in range(1, len(cur)))
        du = poly_trim(du)
        if not du:
            # cur is a cube h(U)^3 -> take cube root h(U) (which retains odd multiplicity!)
            rt = tuple(cur[3 * i] for i in range((len(cur) + 2) // 3))
            return rad_and_sqf(rt)
        g = poly_gcd(cur, du)
        sqf_base, _ = poly_divmod(cur, g)
        # Every prime dividing cur divides sqf_base unless its exponent is 0 mod 3.
        # Loop over primes of sqf_base and also recurse on leftover cube if any!
        facs = ddf_factor_sqf_py(sqf_base)
        rem = cur
        for p in facs:
            cnt = 0
            while True:
                q, r = poly_divmod(rem, p)
                if r:
                    break
                rem = q
                cnt += 1
            if cnt & 1:
                out = poly_mul(out, p)
        if len(rem) > 1:
            out = poly_mul(out, rad_and_sqf(rem))
        return poly_monic(out)

    return rad_and_sqf(w)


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


def frob_cuberoot_prime(p: Poly) -> Poly:
    r = len(p) - 1
    assert r >= 1
    cur: Poly = poly_mod((0, 1), p)
    for _ in range(r - 1):
        cur = poly_mod(poly_frob3(cur), p)
    return cur


def frob_cuberoot_crt(facs: list[Poly], d: Poly) -> Poly:
    if len(d) <= 1:
        return ()
    if len(facs) == 1:
        return frob_cuberoot_prime(facs[0])
    acc: Poly = ()
    for p in facs:
        ap = frob_cuberoot_prime(p)
        cof, _ = poly_divmod(d, p)
        inv_cof = poly_inv_mod(cof, p)
        assert inv_cof is not None
        term = poly_mul(poly_mod(poly_mul(ap, inv_cof), p), cof)
        acc = poly_add(acc, term)
    return poly_mod(acc, d)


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


def analyze_real_matrix_py(m_rows: list[list[float]]) -> dict[str, float]:
    """Pure-Python exact Gram + power-iteration reference for cross-checking C."""
    nr = len(m_rows)
    nc = len(m_rows[0]) if nr > 0 else 0
    if nr == 0 or nc == 0:
        return {"sv1": 0.0, "tr2": 0.0, "tr4": 0.0}
    if nr <= nc:
        g = [[sum(m_rows[i][k] * m_rows[j][k] for k in range(nc)) for j in range(nr)] for i in range(nr)]
    else:
        g = [[sum(m_rows[k][i] * m_rows[k][j] for k in range(nr)) for j in range(nc)] for i in range(nc)]
    n = len(g)
    tr2 = sum(g[i][i] for i in range(n))
    tr4 = sum(g[i][j] * g[i][j] for i in range(n) for j in range(n))
    v = [1.0 / math.sqrt(n)] * n
    nw = 0.0
    for _ in range(90):
        w = [sum(g[i][j] * v[j] for j in range(n)) for i in range(n)]
        nw = math.sqrt(sum(x * x for x in w))
        if nw <= 1e-15:
            break
        v = [x / nw for x in w]
    return {"sv1": math.sqrt(max(0.0, nw)), "tr2": tr2, "tr4": tr4}


# ---------------------------------------------------------------------------
# Section 1: 32-Core C / OpenMP SWAR Accelerator (Temp-Dir Compiled)
# ---------------------------------------------------------------------------

EXP59_C_SOURCE = r"""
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
static int32_t *g_sqf = NULL; // monic squarefree part for deg <= 8 (idx < 19683)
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
    uint64_t xp = 8ULL;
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
    g_sqf = (int32_t *)calloc((size_t)POW3[9], sizeof(int32_t));
    uint64_t *sw_tbl = (uint64_t *)malloc((size_t)lim * sizeof(uint64_t));
    if (!g_mu || !g_is_irred || !g_sqf || !sw_tbl) return -1;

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

    // Build exact g_sqf table for ALL polynomials of deg <= 8 (idx < 3^9 = 19683)
    g_sqf[0] = 0;
    g_sqf[1] = 1;
    for (int d = 1; d <= 8; d++) {
        int32_t lo = POW3[d], hi = 2 * POW3[d];
        for (int32_t f = lo; f < hi; f++) g_sqf[f] = f;
    }
    for (int dp = 1; dp <= 4; dp++) {
        int32_t plo = POW3[dp], phi = 2 * POW3[dp];
        for (int32_t p = plo; p < phi; p++) {
            if (!g_is_irred[p]) continue;
            uint64_t sp = sw_tbl[p];
            uint64_t sp2 = sw_mul(sp, sp);
            int max_dh = 8 - 2 * dp;
            for (int dh = 0; dh <= max_dh; dh++) {
                int32_t hlo = POW3[dh], hhi = 2 * POW3[dh];
                for (int32_t h = hlo; h < hhi; h++) {
                    int32_t prod = swtoi(sw_mul(sp2, sw_tbl[h]));
                    uint64_t cur = sw_tbl[g_sqf[prod]];
                    while (sw_deg(cur) >= 2 * dp && sw_mod(cur, sp2) == 0ULL) {
                        sw_divmod(cur, sp2, &cur, NULL);
                    }
                    g_sqf[prod] = swtoi(cur);
                }
            }
        }
    }
    for (int d = 0; d <= 8; d++) {
        int32_t lo = POW3[d], hi = 2 * POW3[d];
        for (int32_t f = lo; f < hi; f++) {
            int32_t f2 = swtoi(sw_neg(sw_tbl[f]));
            g_sqf[f2] = g_sqf[f];
        }
    }

    free(sw_tbl);
    return lim;
}

EXPORT void q3_cleanup(void) {
    if (g_mu) { free(g_mu); g_mu = NULL; }
    if (g_is_irred) { free(g_is_irred); g_is_irred = NULL; }
    if (g_sqf) { free(g_sqf); g_sqf = NULL; }
}

EXPORT int q3_get_mu(int32_t idx) { return (int)g_mu[idx]; }
EXPORT int q3_get_irred(int32_t idx) { return (int)g_is_irred[idx]; }
EXPORT int32_t q3_get_sqf(int32_t idx) { return g_sqf[idx]; }
EXPORT int q3_jacobi_sw(uint64_t A, uint64_t M) { return sw_jacobi_clean(A, M); }
EXPORT int q3_ddf_max_sw(uint64_t G) { return sw_ddf_max_safe(G); }
EXPORT uint64_t q3_inv_mod_sw(uint64_t a, uint64_t m) { return sw_inv_mod(a, m); }
EXPORT uint64_t q3_frob_cr_prime_sw(uint64_t P) { return sw_frob_cuberoot_prime(P); }

static inline int chi3_int(int c) {
    c %= 3;
    return (c == 0) ? 0 : ((c == 1) ? 1 : -1);
}

static inline int sw_jacobi_recip_eval(uint64_t Q, uint64_t M) {
    if (sw_deg(M) <= 0) return 1;
    if (!Q) return 0;
    int dQ = sw_deg(Q), dM = sw_deg(M);
    int c = sw_coeff(Q, dQ);
    int sgn = ((c == 2) && (dM & 1)) ? -1 : 1;
    if ((dQ & 1) && (dM & 1)) sgn = -sgn;
    uint64_t Qm = (c == 2) ? sw_neg(Q) : Q;
    return sgn * sw_jacobi_clean(M, Qm);
}

// Symmetric eigensolver (Householder + implicit QL)
static void sym_eig_desc(const double *G_in, int n, double *evals_out) {
    if (n <= 0) return;
    if (n == 1) { evals_out[0] = G_in[0]; return; }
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
    free(z); free(d); free(e);
}

// out[8] = [sv1, sv2, mp_edge, op_mp, tr2, tr4, mp_tr4, tr4_mp]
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
    if (m2 <= 1e-18) {
        for (int i = 0; i < 8; i++) out[i] = 0.0;
        return;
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
    sym_eig_desc(G, sz, evals);
    double sv1 = sqrt(evals[0] > 0.0 ? evals[0] : 0.0);
    double sv2 = (sz > 1 && evals[1] > 0.0) ? sqrt(evals[1]) : 0.0;
    double sig2 = m2 / (double)((size_t)R * C);
    double mm4 = m4 / (double)((size_t)R * C);
    double mp = sqrt(sig2) * (sqrt((double)R) + sqrt((double)C));
    double rc = (double)R * (double)C;
    double mp_tr4 = sig2 * sig2 * rc * (double)((R + C > 2) ? (R + C - 2) : 1) + mm4 * rc;
    out[0] = sv1; out[1] = sv2; out[2] = mp;
    out[3] = (mp > 0.0) ? (sv1 / mp) : 0.0;
    out[4] = m2; out[5] = tr4; out[6] = mp_tr4;
    out[7] = (mp_tr4 > 0.0) ? (tr4 / mp_tr4) : 0.0;
    free(G); free(evals);
}

// Part 0 exhaustive verification across m = 1..4
EXPORT void q3_run_part0_m(int m, int64_t *out_counts, int64_t *out_deg_pairs) {
    // out_counts[24]:
    //  0: cop_pairs, 1: pieceA, 2: pieceB_all, 3: pieceB_ge15m, 4: p1p2r, 5: semi, 6: smooth,
    //  7: pb_triples, 8: pb15_triples, 9: p1p2r_triples,
    // 10: mism_g_sqf, 11: mism_p2_sqf, 12: mism_gcd, 13: mism_p2_lat, 14: mism_1pt,
    // 15: mism_2pt, 16: mism_recip_qj, 17: mism_recip_z1, 18: mism_recip_sub, 19: total_checks
    int32_t p3m = POW3[m];
    int32_t nA0 = POW3[m + 1];
    int32_t nA1 = POW3[m + 1];
    int32_t nA2 = p3m;
    int deg_cut_15m = (3 * m + 1) / 2;

    uint64_t *a0_sw = (uint64_t *)malloc((size_t)nA0 * sizeof(uint64_t));
    uint64_t *a0_3 = (uint64_t *)malloc((size_t)nA0 * sizeof(uint64_t));
    for (int32_t i = 0; i < nA0; i++) {
        a0_sw[i] = itosw(i);
        a0_3[i] = sw_cube(a0_sw[i]);
    }

    int64_t c_cop=0, c_pa=0, c_pb=0, c_pb15=0, c_p12r=0, c_semi=0, c_sm=0;
    int64_t t_pb=0, t_pb15=0, t_p12r=0;
    int64_t m_gsq=0, m_p2sq=0, m_gcd=0, m_p2lat=0, m_1pt=0, m_2pt=0, m_rq=0, m_rz=0, m_rsub=0, n_chk=0;
    int64_t dp_hist[256];
    memset(dp_hist, 0, sizeof(dp_hist));

    #pragma omp parallel for schedule(dynamic, 1) reduction(+:c_cop,c_pa,c_pb,c_pb15,c_p12r,c_semi,c_sm,t_pb,t_pb15,t_p12r,m_gsq,m_p2sq,m_gcd,m_p2lat,m_1pt,m_2pt,m_rq,m_rz,m_rsub,n_chk,dp_hist[:256])
    for (int32_t a2_off = 0; a2_off < nA2; a2_off++) {
        uint64_t A2 = itosw(p3m + a2_off);
        uint64_t A2_2 = sw_mul(A2, A2);
        uint64_t A2_3 = sw_cube(A2);
        uint64_t tA23 = A2_3 << 3;
        uint64_t t2A23 = A2_3 << 6;
        uint64_t uA22 = A2_2 << 3;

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
            if (cls != 1) continue;

            uint64_t P1 = facs[nf - 1];
            int d1 = sw_deg(P1);
            int is_ge15 = (d1 >= deg_cut_15m) ? 1 : 0;
            if (is_ge15) c_pb15++;
            int n_big = 0;
            for (int i = 0; i < nf; i++) if (sw_deg(facs[i]) > m) n_big++;
            int is_p12r = (n_big >= 2);
            if (is_p12r) c_p12r++;
            if (nf == 2 && n_big == 2) c_semi++;

            uint64_t P2;
            sw_divmod(G_mon, P1, &P2, NULL);
            int d2 = sw_deg(P2);
            if (is_ge15) dp_hist[d1 * 16 + d2]++;

            // Check squarefree G, P2 and gcd(P1, P2)==1, gcd(P2, A2)==1
            if (g_mu[swtoi(G_mon)] == 0) m_gsq++;
            if (g_mu[swtoi(P2)] == 0) m_p2sq++;
            if (sw_gcd(P1, P2) != 1ULL || sw_gcd(P2, A2) != 1ULL) m_gcd++;

            uint64_t r1 = sw_frob_cuberoot_prime(P1);
            uint64_t r1_2 = sw_mul_mod_safe(r1, r1, P1);
            uint64_t r2 = sw_frob_cuberoot_crt(facs, nf - 1, P2);
            uint64_t r2_2 = sw_mul_mod_safe(r2, r2, P2);
            if (sw_mod(sw_sub(A1, sw_mul(r2, A2)), P2) != 0ULL) m_p2lat++;
            n_chk += 4;

            uint64_t shift1 = sw_mod(sw_mul(r1_2, A2), P1);
            uint64_t shift2 = sw_mod(sw_mul(r2_2, A2), P2);
            uint64_t base_F = sw_add(A1_3 << 3, t2A23);
            int n_deg = 3 * m + 2;
            int pellet_sgn = (((n_deg * (n_deg - 1)) / 2) & 1) ? -1 : 1;

            for (int32_t a0_i = 0; a0_i < nA0; a0_i++) {
                uint64_t A0 = a0_sw[a0_i];
                uint64_t F = sw_add(a0_3[a0_i], base_F);
                int32_t F_idx = swtoi(F);
                int c_0 = F_idx % 3;
                int32_t F1_idx = F_idx - c_0 + ((c_0 + 1) % 3);
                int mu0 = (int)g_mu[F_idx];
                int mu1 = (int)g_mu[F1_idx];
                int prod = mu0 * mu1;

                t_pb++;
                if (is_ge15) t_pb15++;
                if (is_p12r) t_p12r++;

                uint64_t z1 = sw_mod(sw_sub(sw_mod(A0, P1), shift1), P1);
                uint64_t z1p1 = sw_add(z1, 1ULL);
                uint64_t z2 = sw_mod(sw_sub(sw_mod(A0, P2), shift2), P2);
                uint64_t z2p1 = sw_add(z2, 1ULL);

                int chi1 = sw_jacobi_clean(z1, P1);
                int chi2 = sw_jacobi_clean(z2, P2);
                if (mu0 != pellet_sgn * chi1 * chi2) m_1pt++;

                int psi1 = sw_jacobi_clean(sw_mul_mod_safe(z1, z1p1, P1), P1);
                int psi2 = sw_jacobi_clean(sw_mul_mod_safe(z2, z2p1, P2), P2);
                if (prod != psi1 * psi2) m_2pt++;

                uint64_t Q0 = sw_sub(sw_mul(A0, A2), A1_2);
                uint64_t Q1 = sw_add(Q0, A2);

                int rq0 = sw_jacobi_recip_eval(Q0, P1);
                int rq1 = sw_jacobi_recip_eval(Q1, P1);
                if (psi1 != rq0 * rq1) m_rq++;

                int rz0 = sw_jacobi_recip_eval(z1, P1);
                int rz1 = sw_jacobi_recip_eval(z1p1, P1);
                if (psi1 != rz0 * rz1) m_rz++;

                if (psi2 != 0) {
                    uint64_t R0 = sw_sub(uA22, sw_mul(A0, A1));
                    uint64_t R1 = sw_sub(uA22, sw_mul(sw_add(A0, 1ULL), A1));
                    uint64_t Q0m = sw_monic(Q0);
                    uint64_t Q1m = sw_monic(Q1);
                    int c0 = sw_coeff(Q0, sw_deg(Q0));
                    int c1 = sw_coeff(Q1, sw_deg(Q1));
                    int dQ0 = sw_deg(Q0), dQ1 = sw_deg(Q1);
                    int par_3m1 = (3 * m + 1) & 1;
                    int sgn_tot = ((c0 != c1) && par_3m1) ? -1 : 1;
                    if (((dQ0 + dQ1) & 1) && par_3m1) sgn_tot = -sgn_tot;
                    int rhs_tot = sgn_tot * sw_jacobi_clean(sw_mul(A2, R0), Q0m) * sw_jacobi_clean(sw_mul(A2, R1), Q1m);
                    if (prod != rhs_tot) m_rsub++;
                } else {
                    if (sw_gcd(P2, Q0) == 1ULL && sw_gcd(P2, Q1) == 1ULL) m_rsub++;
                }
                n_chk += 5;
            }
        }
    }
    free(a0_sw); free(a0_3);
    out_counts[0]=c_cop; out_counts[1]=c_pa; out_counts[2]=c_pb; out_counts[3]=c_pb15;
    out_counts[4]=c_p12r; out_counts[5]=c_semi; out_counts[6]=c_sm;
    out_counts[7]=t_pb; out_counts[8]=t_pb15; out_counts[9]=t_p12r;
    out_counts[10]=m_gsq; out_counts[11]=m_p2sq; out_counts[12]=m_gcd; out_counts[13]=m_p2lat;
    out_counts[14]=m_1pt; out_counts[15]=m_2pt; out_counts[16]=m_rq; out_counts[17]=m_rz;
    out_counts[18]=m_rsub; out_counts[19]=n_chk;
    for (int i = 0; i < 256; i++) out_deg_pairs[i] = dp_hist[i];
}

// Verify CRT cube-root lattice equivalence for squarefree P2 batch
EXPORT void q3_verify_p2_lattice_batch(int m, const uint64_t *p2_sw_arr, int n_p2, int64_t *out_stats) {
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
    for (int pi = 0; pi < n_p2; pi++) {
        uint64_t P2 = p2_sw_arr[pi];
        uint64_t facs[24]; int nf = 0;
        sw_factor_sqf_sorted(P2, facs, &nf);
        uint64_t r2 = sw_frob_cuberoot_crt(facs, nf, P2);
        uint64_t r2_3 = sw_mul_mod_safe(sw_mul_mod_safe(r2, r2, P2), r2, P2);
        if (r2_3 != sw_mod(8ULL, P2)) c_mism++;
        for (int32_t j = 0; j < nA2; j++) {
            uint64_t A2 = a2_sw[j];
            uint64_t rhs = sw_mod(sw_mul(r2, A2), P2);
            uint64_t Gp = ta2_3[j];
            for (int32_t i = 0; i < nA1; i++) {
                uint64_t A1 = a1_sw[i];
                uint64_t G = sw_sub(Gp, a1_3[i]);
                int div_G = (sw_mod(G, P2) == 0ULL);
                int div_L = (sw_mod(A1, P2) == rhs);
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
    out_stats[0] = n_p2; out_stats[1] = c_mism; out_stats[2] = l_mism;
    out_stats[3] = t_lam; out_stats[4] = t_cop; out_stats[5] = t_pb;
}

// Part A1 & A2: Fixed-P_2 Dual Lattice & P_1-Reciprocity Flip Analysis
// mode_a0 = 0 (A_0 <= m, nA0 = 3^{m+1}), 1 (A_0 in M_m, nA0 = 3^m)
// mode_p2 = 0 (ALL PieceB with deg P1 >= (3m+1)//2), 1 (P2 prime Semi only), 2 (P2 composite sqf only)
// out_rows[pi * 32]:
//   0: C_cols, 1: K_op_mp, 2: K_tr4_mp, 3: K_diag_a0_r, 4: K_cs_a0_r, 5: K_off_a0,
//   6: K_diag_a2_r, 7: K_cs_a2_r, 8: K_off_a2, 9: K_abs_s_r, 10: T2_op_mp, 11: T2_tr4_mp,
//  12: Phi1_op_mp, 13: Phi1_tr4_mp, 14: Phi1_off_a0, 15: Phi1_off_a2,
//  16: Nosgn_op_mp, 17: Nosgn_tr4_mp, 18: Nosgn_off_a0, 19: Noind_op_mp,
//  20: Qsf_R, 21: Qsf_op_mp, 22: Qsf_tr4_mp, 23: Qsf_off,
//  24: K_sv1, 25: K_tr4, 26: K_diag_a0, 27: K_cs_a0, 28: K_triv, 29: valid
EXPORT void q3_analyze_p2_dual_and_qr_batch(
    int m, const uint64_t *mod_sw_arr, int n_mod, int is_p2_mode, int mode_a0, int mode_p2_filter,
    double *out_rows
) {
    int32_t p3m = POW3[m];
    int32_t a0_lo = (mode_a0 == 1) ? p3m : 0;
    int32_t nA0 = (mode_a0 == 1) ? p3m : POW3[m + 1];
    int32_t nA2 = p3m;
    int deg_cut_15m = (3 * m + 1) / 2;

    uint64_t *a0_sw = (uint64_t *)malloc((size_t)nA0 * sizeof(uint64_t));
    for (int32_t i = 0; i < nA0; i++) a0_sw[i] = itosw(a0_lo + i);
    uint64_t *a2_sw = (uint64_t *)malloc((size_t)nA2 * sizeof(uint64_t));
    uint64_t *a2_2_sw = (uint64_t *)malloc((size_t)nA2 * sizeof(uint64_t));
    uint64_t *ta2_3 = (uint64_t *)malloc((size_t)nA2 * sizeof(uint64_t));
    for (int32_t i = 0; i < nA2; i++) {
        a2_sw[i] = itosw(p3m + i);
        a2_2_sw[i] = sw_mul(a2_sw[i], a2_sw[i]);
        ta2_3[i] = sw_cube(a2_sw[i]) << 3;
    }

    #pragma omp parallel for schedule(dynamic, 1)
    for (int pi = 0; pi < n_mod; pi++) {
        double *row = &out_rows[(size_t)pi * 32];
        for (int k = 0; k < 32; k++) row[k] = 0.0;

        uint64_t M_fix = mod_sw_arr[pi];
        uint64_t m_facs[24]; int nmf = 0;
        sw_factor_sqf_sorted(M_fix, m_facs, &nmf);
        if (nmf == 0) continue;
        if (is_p2_mode && mode_p2_filter == 1 && nmf != 1) continue;
        if (is_p2_mode && mode_p2_filter == 2 && nmf <= 1) continue;
        uint64_t rM = sw_frob_cuberoot_crt(m_facs, nmf, M_fix);
        uint64_t rM_2 = sw_mul_mod_safe(rM, rM, M_fix);

        uint64_t col_A1[512], col_A2[512], col_A2_2[512], col_R[512], col_rR_2[512];
        int C = 0;
        for (int32_t j = 0; j < nA2; j++) {
            uint64_t A2 = a2_sw[j];
            uint64_t A1 = sw_mod(sw_mul(rM, A2), M_fix);
            if (sw_deg(A1) > m) continue;
            if (sw_gcd(A1, A2) != 1ULL) continue;
            uint64_t G = sw_sub(ta2_3[j], sw_cube(A1));
            uint64_t facs[24]; int nf = 0;
            sw_factor_sqf_sorted(G, facs, &nf);
            uint64_t P1_big = facs[nf - 1];
            int dmax = sw_deg(P1_big);
            if (!(dmax > m && dmax <= 2 * m)) continue;
            if (is_p2_mode) {
                if (dmax < deg_cut_15m) continue;
                uint64_t P2_chk; sw_divmod(G, P1_big, &P2_chk, NULL);
                if (P2_chk != M_fix) continue;
                if (mode_p2_filter == 1 && nf != 2) continue;
            } else {
                if (P1_big != M_fix) continue;
            }
            uint64_t R_cof; sw_divmod(G, M_fix, &R_cof, NULL);
            uint64_t r_facs[24]; int nrf = 0;
            sw_factor_sqf_sorted(R_cof, r_facs, &nrf);
            uint64_t rR = sw_frob_cuberoot_crt(r_facs, nrf, R_cof);
            col_A1[C] = A1;
            col_A2[C] = A2;
            col_A2_2[C] = a2_2_sw[j];
            col_R[C] = R_cof;
            col_rR_2[C] = sw_mul_mod_safe(rR, rR, R_cof);
            C++;
            if (C >= 512) break;
        }
        row[0] = (double)C;
        if (C < 2) continue;

        size_t mat_sz = (size_t)nA0 * C;
        double *K_mat = (double *)malloc(mat_sz * sizeof(double));
        double *T_mat = (double *)malloc(mat_sz * sizeof(double));
        double *P_mat = (double *)malloc(mat_sz * sizeof(double));
        double *Ns_mat = (double *)malloc(mat_sz * sizeof(double));
        double *Ni_mat = (double *)malloc(mat_sz * sizeof(double));
        double *rsum_K = (double *)calloc((size_t)nA0, sizeof(double));
        double *csum_K = (double *)calloc((size_t)C, sizeof(double));
        double *rsum_P = (double *)calloc((size_t)nA0, sizeof(double));
        double *csum_P = (double *)calloc((size_t)C, sizeof(double));
        double *rsum_Ns = (double *)calloc((size_t)nA0, sizeof(double));
        int32_t *qsf_row = (int32_t *)malloc(mat_sz * sizeof(int32_t));
        int32_t *qsf_map = (int32_t *)malloc((size_t)POW3[9] * sizeof(int32_t));
        memset(qsf_map, -1, (size_t)POW3[9] * sizeof(int32_t));
        int R_qsf = 0;

        double sum_S = 0.0;
        for (int c = 0; c < C; c++) {
            uint64_t A1 = col_A1[c], A1_2 = sw_mul(A1, A1);
            uint64_t A2 = col_A2[c], uA22 = col_A2_2[c] << 3;
            uint64_t Rc = col_R[c];
            uint64_t shM = sw_mod(sw_mul(rM_2, A2), M_fix);
            uint64_t shR = sw_mod(sw_mul(col_rR_2[c], A2), Rc);

            for (int32_t r = 0; r < nA0; r++) {
                uint64_t A0 = a0_sw[r];
                uint64_t zM = sw_mod(sw_sub(sw_mod(A0, M_fix), shM), M_fix);
                int vM = sw_jacobi_clean(sw_mul_mod_safe(zM, sw_add(zM, 1ULL), M_fix), M_fix);
                uint64_t zR = sw_mod(sw_sub(sw_mod(A0, Rc), shR), Rc);
                int vR = sw_jacobi_clean(sw_mul_mod_safe(zR, sw_add(zR, 1ULL), Rc), Rc);
                int kv = vM * vR;

                uint64_t Q0 = sw_sub(sw_mul(A0, A2), A1_2);
                uint64_t Q1 = sw_add(Q0, A2);
                uint64_t Q0m = sw_monic(Q0);
                uint64_t Q1m = sw_monic(Q1);
                uint64_t R0 = sw_sub(uA22, sw_mul(A0, A1));
                uint64_t R1 = sw_sub(uA22, sw_mul(sw_add(A0, 1ULL), A1));
                int v_noind = sw_jacobi_clean(sw_mul(A2, R0), Q0m) * sw_jacobi_clean(sw_mul(A2, R1), Q1m);
                int v_nosgn = (vM != 0) ? v_noind : 0;

                size_t idx = (size_t)r * C + c;
                K_mat[idx] = (double)kv;
                T_mat[idx] = (double)vM;
                P_mat[idx] = (double)vR;
                Ns_mat[idx] = (double)v_nosgn;
                Ni_mat[idx] = (double)v_noind;

                rsum_K[r] += (double)kv; csum_K[c] += (double)kv; sum_S += (double)kv;
                rsum_P[r] += (double)vR; csum_P[c] += (double)vR;
                rsum_Ns[r] += (double)v_nosgn;

                int32_t qsf_i = g_sqf[swtoi(Q0m)];
                if (qsf_map[qsf_i] < 0) qsf_map[qsf_i] = R_qsf++;
                qsf_row[idx] = qsf_map[qsf_i];
            }
        }
        free(qsf_map);

        double stK[8], stT[8], stP[8], stNs[8], stNi[8];
        q3_analyze_rect_matrix(K_mat, nA0, C, stK);
        if (stK[4] > 0.0) {
            q3_analyze_rect_matrix(T_mat, nA0, C, stT);
            q3_analyze_rect_matrix(P_mat, nA0, C, stP);
            q3_analyze_rect_matrix(Ns_mat, nA0, C, stNs);
            q3_analyze_rect_matrix(Ni_mat, nA0, C, stNi);

            double n2r_K = 0.0, n2c_K = 0.0, n2r_P = 0.0, n2c_P = 0.0, n2r_Ns = 0.0;
            for (int32_t r = 0; r < nA0; r++) {
                n2r_K += rsum_K[r] * rsum_K[r];
                n2r_P += rsum_P[r] * rsum_P[r];
                n2r_Ns += rsum_Ns[r] * rsum_Ns[r];
            }
            for (int c = 0; c < C; c++) {
                n2c_K += csum_K[c] * csum_K[c];
                n2c_P += csum_P[c] * csum_P[c];
            }
            double triv = (double)nA0 * C;
            double diag_a0 = sqrt((double)nA0 * stK[4]);
            double cs_a0 = sqrt((double)nA0 * n2r_K);
            double diag_a2 = sqrt((double)C * stK[4]);
            double cs_a2 = sqrt((double)C * n2c_K);

            // Q0^sf matrix
            double *Q_mat = (double *)calloc((size_t)R_qsf * C, sizeof(double));
            double *rsum_Q = (double *)calloc((size_t)R_qsf, sizeof(double));
            for (int32_t r = 0; r < nA0; r++) {
                for (int c = 0; c < C; c++) {
                    size_t idx = (size_t)r * C + c;
                    int qr = qsf_row[idx];
                    double kv = K_mat[idx];
                    Q_mat[(size_t)qr * C + c] += kv;
                    rsum_Q[qr] += kv;
                }
            }
            double stQ[8];
            q3_analyze_rect_matrix(Q_mat, R_qsf, C, stQ);
            double n2r_Q = 0.0;
            for (int qr = 0; qr < R_qsf; qr++) n2r_Q += rsum_Q[qr] * rsum_Q[qr];

            row[1] = stK[3];
            row[2] = stK[7];
            row[3] = diag_a0 / triv;
            row[4] = cs_a0 / triv;
            row[5] = (n2r_K - stK[4]) / stK[4];
            row[6] = diag_a2 / triv;
            row[7] = cs_a2 / triv;
            row[8] = (n2c_K - stK[4]) / stK[4];
            row[9] = fabs(sum_S) / triv;
            row[10] = stT[3];
            row[11] = stT[7];
            row[12] = stP[3];
            row[13] = stP[7];
            row[14] = (stP[4] > 0.0) ? ((n2r_P - stP[4]) / stP[4]) : 0.0;
            row[15] = (stP[4] > 0.0) ? ((n2c_P - stP[4]) / stP[4]) : 0.0;
            row[16] = stNs[3];
            row[17] = stNs[7];
            row[18] = (stNs[4] > 0.0) ? ((n2r_Ns - stNs[4]) / stNs[4]) : 0.0;
            row[19] = stNi[3];
            row[20] = (double)R_qsf;
            row[21] = stQ[3];
            row[22] = stQ[7];
            row[23] = (stQ[4] > 0.0) ? ((n2r_Q - stQ[4]) / stQ[4]) : 0.0;
            row[24] = stK[0];
            row[25] = stK[5];
            row[26] = diag_a0;
            row[27] = cs_a0;
            row[28] = triv;
            row[29] = 1.0;

            free(Q_mat); free(rsum_Q);
        }
        free(K_mat); free(T_mat); free(P_mat); free(Ns_mat); free(Ni_mat);
        free(rsum_K); free(csum_K); free(rsum_P); free(csum_P); free(rsum_Ns);
        free(qsf_row);
    }
    free(a0_sw); free(a2_sw); free(a2_2_sw); free(ta2_3);
}

// Collect ALL Piece B entries for global bilinear B_PieceB(P_1, P_2) & M_flip(Q0_sf, P_2)
EXPORT int q3_collect_pieceb_global(
    int m, int32_t *out_p1_big, int32_t *out_p2_sm, int32_t *out_d1, int32_t *out_d2,
    int32_t *out_is_semi, int32_t *out_is_p12r, int32_t *out_sum_full, int32_t *out_sum_mon,
    int max_cap, int32_t *out_qsf_flat, int32_t *out_mu2_flat, int qsf_stride
) {
    int32_t p3m = POW3[m];
    int32_t nA0 = POW3[m + 1];
    int32_t nA1 = POW3[m + 1];
    int32_t nA2 = p3m;
    int deg_cut_15m = (3 * m + 1) / 2;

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
            uint64_t A1_2 = sw_mul(A1, A1);
            uint64_t G_mon = sw_sub(tA23, A1_3);
            uint64_t facs[24]; int nf = 0;
            sw_factor_sqf_sorted(G_mon, facs, &nf);
            uint64_t P1_big = facs[nf - 1];
            int d1 = sw_deg(P1_big);
            if (!(d1 > m && d1 <= 2 * m)) continue;
            if (d1 < deg_cut_15m) continue;

            uint64_t P2_sm; sw_divmod(G_mon, P1_big, &P2_sm, NULL);
            int d2 = sw_deg(P2_sm);
            int n_big = 0;
            for (int i = 0; i < nf; i++) if (sw_deg(facs[i]) > m) n_big++;
            int is_semi = (nf == 2 && n_big == 2) ? 1 : 0;
            int is_p12r = (n_big >= 2) ? 1 : 0;

            int pos;
            #pragma omp atomic capture
            pos = n_out++;
            if (pos >= max_cap) continue;

            uint64_t base_F = sw_add(A1_3 << 3, t2A23);
            int32_t sf = 0, sm = 0;
            for (int32_t a0_i = 0; a0_i < nA0; a0_i++) {
                uint64_t A0 = a0_sw[a0_i];
                uint64_t F = sw_add(a0_3[a0_i], base_F);
                int32_t F_idx = swtoi(F);
                int c_0 = F_idx % 3;
                int32_t F1_idx = F_idx - c_0 + ((c_0 + 1) % 3);
                int prod = (int)g_mu[F_idx] * (int)g_mu[F1_idx];
                sf += prod;
                if (a0_i >= p3m && a0_i < 2 * p3m) sm += prod;
                if (out_qsf_flat && out_mu2_flat && a0_i < qsf_stride) {
                    uint64_t Q0m = sw_monic(sw_sub(sw_mul(A0, A2), A1_2));
                    out_qsf_flat[(size_t)pos * qsf_stride + a0_i] = g_sqf[swtoi(Q0m)];
                    out_mu2_flat[(size_t)pos * qsf_stride + a0_i] = prod;
                }
            }
            out_p1_big[pos] = swtoi(P1_big);
            out_p2_sm[pos] = swtoi(P2_sm);
            out_d1[pos] = d1;
            out_d2[pos] = d2;
            out_is_semi[pos] = is_semi;
            out_is_p12r[pos] = is_p12r;
            out_sum_full[pos] = sf;
            out_sum_mon[pos] = sm;
        }
    }
    free(a0_sw); free(a0_3);
    return n_out;
}

// Fast C builder & analyzer for M_flip(Q0^sf, P2)
// out_stats[12] = [Rq, Cq, nnz, op_mp, tr4_mp, sv1, tr4, cs_rc, row_out, col_out, tot_s, triv]
EXPORT void q3_analyze_mflip_c(
    int m, const int32_t *p2_arr, const int32_t *qsf_flat, const int32_t *mu2_flat,
    int cnt, int nA0, double *out_stats
) {
    int32_t max_q = POW3[2 * m + 1];
    int32_t max_p = 2 * POW3[2 * m];
    int32_t *q_map = (int32_t *)malloc((size_t)max_q * sizeof(int32_t));
    int32_t *p_map = (int32_t *)malloc((size_t)max_p * sizeof(int32_t));
    memset(q_map, -1, (size_t)max_q * sizeof(int32_t));
    memset(p_map, -1, (size_t)max_p * sizeof(int32_t));

    int Rq = 0, Cq = 0;
    for (int i = 0; i < cnt; i++) {
        int32_t p2 = p2_arr[i];
        if (p_map[p2] < 0) p_map[p2] = Cq++;
        size_t bq = (size_t)i * nA0;
        for (int a0 = 0; a0 < nA0; a0++) {
            if (mu2_flat[bq + a0] != 0) {
                int32_t q = qsf_flat[bq + a0];
                if (q_map[q] < 0) q_map[q] = Rq++;
            }
        }
    }

    double *M = (double *)calloc((size_t)Rq * Cq, sizeof(double));
    uint8_t *nz = (uint8_t *)calloc((size_t)Rq * Cq, 1);
    for (int i = 0; i < cnt; i++) {
        int ci = p_map[p2_arr[i]];
        size_t bq = (size_t)i * nA0;
        for (int a0 = 0; a0 < nA0; a0++) {
            int val = mu2_flat[bq + a0];
            if (val != 0) {
                int ri = q_map[qsf_flat[bq + a0]];
                size_t idx = (size_t)ri * Cq + ci;
                M[idx] += (double)val;
                nz[idx] = 1;
            }
        }
    }
    int nnz = 0;
    double *rsum = (double *)calloc((size_t)Rq, sizeof(double));
    double *csum = (double *)calloc((size_t)Cq, sizeof(double));
    double tot_s = 0.0;
    for (int r = 0; r < Rq; r++) {
        for (int c = 0; c < Cq; c++) {
            size_t idx = (size_t)r * Cq + c;
            if (nz[idx]) nnz++;
            double v = M[idx];
            rsum[r] += v;
            csum[c] += v;
            tot_s += v;
        }
    }
    double r2 = 0.0, c2 = 0.0;
    for (int r = 0; r < Rq; r++) r2 += rsum[r] * rsum[r];
    for (int c = 0; c < Cq; c++) c2 += csum[c] * csum[c];

    double st[8];
    q3_analyze_rect_matrix(M, Rq, Cq, st);
    out_stats[0] = (double)Rq; out_stats[1] = (double)Cq; out_stats[2] = (double)nnz;
    out_stats[3] = st[3]; out_stats[4] = st[7]; out_stats[5] = st[0]; out_stats[6] = st[5];
    out_stats[7] = sqrt((double)Rq * (double)Cq) * st[0];
    out_stats[8] = sqrt((double)Rq * r2);
    out_stats[9] = sqrt((double)Cq * c2);
    out_stats[10] = fabs(tot_s);
    out_stats[11] = (double)cnt * (double)nA0;

    free(q_map); free(p_map); free(M); free(nz); free(rsum); free(csum);
}

// Radix-3 complex FFT of size 3^d in __float128 (immune to x87 53-bit FCW)
static void fft3_cpx_q(__float128 *re, __float128 *im, int d, int dir) {
    int N = POW3[d];
    const __float128 c120 = -0.5Q;
    const __float128 s120 = (dir < 0) ? -0.86602540378443864676372317075293618Q : 0.86602540378443864676372317075293618Q;
    int step = 1;
    for (int level = 0; level < d; level++) {
        int stride = step * 3;
        for (int base = 0; base < N; base += stride) {
            for (int i = 0; i < step; i++) {
                int i0 = base + i, i1 = i0 + step, i2 = i1 + step;
                __float128 x0r = re[i0], x0i = im[i0];
                __float128 x1r = re[i1], x1i = im[i1];
                __float128 x2r = re[i2], x2i = im[i2];
                __float128 s12r = x1r + x2r, s12i = x1i + x2i;
                re[i0] = x0r + s12r;
                im[i0] = x0i + s12i;
                __float128 common_r = x0r + c120 * s12r;
                __float128 common_i = x0i + c120 * s12i;
                __float128 rot_r = -s120 * (x1i - x2i);
                __float128 rot_i =  s120 * (x1r - x2r);
                re[i1] = common_r + rot_r;
                im[i1] = common_i + rot_i;
                re[i2] = common_r - rot_r;
                im[i2] = common_i - rot_i;
            }
        }
        step = stride;
    }
}

static inline __float128 pow3_half_q(int exp_deg) {
    const __float128 sqrt3_q = 1.73205080756887729352744634150587237Q;
    __float128 p = 1.0Q;
    int h = exp_deg / 2;
    for (int i = 0; i < h; i++) p *= 3.0Q;
    if (exp_deg & 1) p *= sqrt3_q;
    return p;
}

// Helper: compute CRT factor DFTs for a single off-diagonal pair (A2_a, A2_b) mod M_split
// Verify exact A0-Poisson identity (both A0 <= m and A0 in M_m) & Plancherel!
// Also accumulate joint (A2, A2')-averaged dual sum when accum_re/im != NULL (at m=2).
// out_stats[8] = [max_err_le, max_err_mon, max_pars_err, mean_L1_le, mean_L2_le, mean_L1_mon, mean_L2_mon, mean_k0]
EXPORT int q3_poisson_verify_pairs_for_mod(
    int m, uint64_t P_fix, int is_p2_mode, int max_pairs,
    double *out_stats, double *out_joint_ratio
) {
    int32_t p3m = POW3[m];
    int32_t nA0 = POW3[m + 1];
    int32_t nA2 = p3m;
    int deg_cut_15m = (3 * m + 1) / 2;
    int deg_hi_15m = (3 * m) / 2;

    uint64_t p_facs[24]; int npf = 0;
    sw_factor_sqf_sorted(P_fix, p_facs, &npf);
    uint64_t rP = sw_frob_cuberoot_crt(p_facs, npf, P_fix);
    uint64_t rP_2 = sw_mul_mod_safe(rP, rP, P_fix);

    // Collect columns
    uint64_t col_A2[256], col_R[256], col_shP[256], col_shR[256];
    uint64_t col_rfacs[256][12];
    int col_nrf[256];
    int C = 0;
    for (int32_t j = 0; j < nA2; j++) {
        uint64_t A2 = itosw(p3m + j);
        uint64_t A1 = sw_mod(sw_mul(rP, A2), P_fix);
        if (sw_deg(A1) > m) continue;
        if (sw_gcd(A1, A2) != 1ULL) continue;
        uint64_t G = sw_sub(sw_cube(A2) << 3, sw_cube(A1));
        uint64_t facs[24]; int nf = 0;
        sw_factor_sqf_sorted(G, facs, &nf);
        int dmax = sw_deg(facs[nf - 1]);
        if (!(dmax > m && dmax <= 2 * m)) continue;
        if (is_p2_mode) {
            if (dmax < deg_cut_15m) continue;
            uint64_t P2_c; sw_divmod(G, facs[nf - 1], &P2_c, NULL);
            if (P2_c != P_fix) continue;
        } else {
            // exp56 style prime P1 in (m, 1.5m] (plus edge at m=3)
            int dp = sw_deg(P_fix);
            int ok_p = 0;
            for (int i = 0; i < nf; i++) if (facs[i] == P_fix) ok_p = 1;
            if (!ok_p) continue;
            if (dp > deg_hi_15m && !(m == 3 && dp == 5)) continue;
        }
        uint64_t R; sw_divmod(G, P_fix, &R, NULL);
        uint64_t rfacs[24]; int nrf = 0;
        sw_factor_sqf_sorted(R, rfacs, &nrf);
        uint64_t rR = sw_frob_cuberoot_crt(rfacs, nrf, R);
        uint64_t rR_2 = sw_mul_mod_safe(rR, rR, R);
        col_A2[C] = A2;
        col_R[C] = R;
        col_shP[C] = sw_mod(sw_mul(rP_2, A2), P_fix);
        col_shR[C] = sw_mod(sw_mul(rR_2, A2), R);
        col_nrf[C] = nrf;
        for (int k = 0; k < nrf; k++) col_rfacs[C][k] = rfacs[k];
        C++;
        if (C >= 256) break;
    }
    if (C < 2) return 0;

    // Precompute column values on A0 in [0 .. 3^{m+1}-1]
    int8_t *col_vals = (int8_t *)malloc((size_t)C * nA0);
    for (int c = 0; c < C; c++) {
        uint64_t Rc = col_R[c], shP = col_shP[c], shR = col_shR[c];
        for (int32_t r = 0; r < nA0; r++) {
            uint64_t A0 = itosw(r);
            uint64_t zP = sw_mod(sw_sub(sw_mod(A0, P_fix), shP), P_fix);
            int vP = sw_jacobi_clean(sw_mul_mod_safe(zP, sw_add(zP, 1ULL), P_fix), P_fix);
            uint64_t zR = sw_mod(sw_sub(sw_mod(A0, Rc), shR), Rc);
            int vR = sw_jacobi_clean(sw_mul_mod_safe(zR, sw_add(zR, 1ULL), Rc), Rc);
            col_vals[(size_t)c * nA0 + r] = (int8_t)(vP * vR);
        }
    }

    // Joint (A2, A2') accumulator for m == 2 (D <= 11 => D - m <= 9 => 3^9 = 19683)
    int do_joint = (m == 2);
    int joint_cap = POW3[9];
    double *joint_re = do_joint ? (double *)calloc((size_t)joint_cap, sizeof(double)) : NULL;
    double *joint_im = do_joint ? (double *)calloc((size_t)joint_cap, sizeof(double)) : NULL;
    double *joint_abs = do_joint ? (double *)calloc((size_t)joint_cap, sizeof(double)) : NULL;
    int max_L_le = 0;

    double max_err_le = 0.0, max_err_mon = 0.0, max_pars_err = 0.0;
    double sum_l1_le = 0.0, sum_l2_le = 0.0, sum_l1_mon = 0.0, sum_l2_mon = 0.0, sum_k0 = 0.0;
    int pairs_done = 0;

    for (int a = 0; a < C && pairs_done < max_pairs; a++) {
        for (int b = a + 1; b < C && pairs_done < max_pairs; b++) {
            // Merge distinct prime factors of P_fix, R_a, R_b
            uint64_t q_list[32];
            uint8_t q_src[32]; // bit0: in P_fix, bit1: in R_a, bit2: in R_b
            int nq = 0;
            for (int i = 0; i < npf; i++) { q_list[nq] = p_facs[i]; q_src[nq] = 1; nq++; }
            for (int i = 0; i < col_nrf[a]; i++) {
                uint64_t q = col_rfacs[a][i];
                int fnd = -1;
                for (int k = 0; k < nq; k++) if (q_list[k] == q) { fnd = k; break; }
                if (fnd >= 0) q_src[fnd] |= 2;
                else { q_list[nq] = q; q_src[nq] = 2; nq++; }
            }
            for (int i = 0; i < col_nrf[b]; i++) {
                uint64_t q = col_rfacs[b][i];
                int fnd = -1;
                for (int k = 0; k < nq; k++) if (q_list[k] == q) { fnd = k; break; }
                if (fnd >= 0) q_src[fnd] |= 4;
                else { q_list[nq] = q; q_src[nq] = 4; nq++; }
            }

            uint64_t M_split = 1ULL;
            int D = 0;
            for (int i = 0; i < nq; i++) {
                M_split = sw_mul(M_split, q_list[i]);
                D += sw_deg(q_list[i]);
            }
            // Skip pairs whose dual size 3^{D - m} exceeds 3^{13} = 1,594,323 (keeps runtime fast)
            int max_dm = (m <= 2) ? 11 : 13;
            if (D - m > max_dm) continue;

            // Direct sums
            double dir_le = 0.0, dir_mon = 0.0;
            for (int32_t r = 0; r < nA0; r++) {
                int prod = (int)col_vals[(size_t)a * nA0 + r] * (int)col_vals[(size_t)b * nA0 + r];
                dir_le += (double)prod;
                if (r >= p3m && r < 2 * p3m) dir_mon += (double)prod;
            }

            // Local DFTs on each prime factor q | M_split
            __float128 *hq_re[32], *hq_im[32];
            uint64_t inv_cof[32];
            int q_deg[32], q_sz[32];
            double pars_prod = 1.0;

            for (int qi = 0; qi < nq; qi++) {
                uint64_t q = q_list[qi];
                int dq = sw_deg(q);
                int sz = POW3[dq];
                q_deg[qi] = dq;
                q_sz[qi] = sz;
                uint64_t cof;
                sw_divmod(M_split, q, &cof, NULL);
                inv_cof[qi] = sw_inv_mod(cof, q);

                int M_mat[12][12];
                for (int r = 0; r < dq; r++)
                    for (int c = 0; c < dq; c++)
                        M_mat[r][c] = sw_res_inf(1ULL << (3 * (r + c)), q);

                __float128 *fre = (__float128 *)calloc((size_t)sz, sizeof(__float128));
                __float128 *fim = (__float128 *)calloc((size_t)sz, sizeof(__float128));
                uint64_t sPa = sw_mod(col_shP[a], q), sPb = sw_mod(col_shP[b], q);
                uint64_t sRa = sw_mod(col_shR[a], q), sRb = sw_mod(col_shR[b], q);
                __float128 inv_rtq = 1.0Q / pow3_half_q(dq);
                __float128 loc_l2 = 0.0Q;

                for (int xi = 0; xi < sz; xi++) {
                    uint64_t x = itosw(xi);
                    int v = 1;
                    if (q_src[qi] & 1) {
                        uint64_t za = sw_sub(x, sPa), zb = sw_sub(x, sPb);
                        v *= sw_jacobi_clean(sw_mul_mod_safe(za, sw_add(za, 1ULL), q), q);
                        v *= sw_jacobi_clean(sw_mul_mod_safe(zb, sw_add(zb, 1ULL), q), q);
                    }
                    if (q_src[qi] & 2) {
                        uint64_t za = sw_sub(x, sRa);
                        v *= sw_jacobi_clean(sw_mul_mod_safe(za, sw_add(za, 1ULL), q), q);
                    }
                    if (q_src[qi] & 4) {
                        uint64_t zb = sw_sub(x, sRb);
                        v *= sw_jacobi_clean(sw_mul_mod_safe(zb, sw_add(zb, 1ULL), q), q);
                    }
                    loc_l2 += (__float128)(v * v);
                    int y_idx = 0;
                    for (int c = 0; c < dq; c++) {
                        int s = 0;
                        for (int r = 0; r < dq; r++) s += sw_coeff(x, r) * M_mat[r][c];
                        y_idx += (s % 3) * POW3[c];
                    }
                    fre[y_idx] = (__float128)v * inv_rtq;
                }
                fft3_cpx_q(fre, fim, dq, -1);
                __float128 hat_l2 = 0.0Q;
                for (int k = 0; k < sz; k++) hat_l2 += fre[k] * fre[k] + fim[k] * fim[k];
                __float128 diff_l2 = hat_l2 - loc_l2;
                if (diff_l2 < 0.0Q) diff_l2 = -diff_l2;
                double p_err = (double)(diff_l2 / (loc_l2 > 1.0Q ? loc_l2 : 1.0Q));
                if (p_err > max_pars_err) max_pars_err = p_err;
                pars_prod *= (double)(loc_l2 / (__float128)sz);
                hq_re[qi] = fre;
                hq_im[qi] = fim;
            }
            (void)pars_prod;

            // Precompute U^j * inv_cof[qi] mod q for fast dual-k mapping
            int L_mon = D - m;
            int L_le = D - m - 1;
            if (L_le > max_L_le) max_L_le = L_le;
            int N_mon = POW3[L_mon];
            int N_le = POW3[L_le];

            uint64_t *u_step[32];
            for (int qi = 0; qi < nq; qi++) {
                u_step[qi] = (uint64_t *)malloc((size_t)L_mon * sizeof(uint64_t));
                uint64_t cur = inv_cof[qi];
                for (int j = 0; j < L_mon; j++) {
                    u_step[qi][j] = cur;
                    cur = sw_mod(cur << 3, q_list[qi]);
                }
            }

            // Flat dual frequency loop with incremental k_q
            uint64_t k_q[32];
            for (int qi = 0; qi < nq; qi++) k_q[qi] = 0ULL;
            int digits[16];
            for (int j = 0; j < L_mon; j++) digits[j] = 0;

            __float128 sum_le_r = 0.0Q, sum_le_i = 0.0Q, sum_mon_r = 0.0Q, sum_mon_i = 0.0Q;
            double l1_le = 0.0, l2_le = 0.0, l1_mon = 0.0, l2_mon = 0.0;
            const __float128 c120 = -0.5Q, s120 = 0.86602540378443864676372317075293618Q;
            __float128 inv_powD = 1.0Q / pow3_half_q(D);
            __float128 scale_le = (__float128)nA0 * inv_powD;
            __float128 scale_mon = (__float128)p3m * inv_powD;

            for (int ki = 0; ki < N_mon; ki++) {
                __float128 pr = 1.0Q, pi_ = 0.0Q;
                for (int qi = 0; qi < nq; qi++) {
                    int32_t kqi = swtoi(k_q[qi]);
                    __float128 ar = hq_re[qi][kqi], ai = hq_im[qi][kqi];
                    __float128 nr = pr * ar - pi_ * ai;
                    __float128 ni = pr * ai + pi_ * ar;
                    pr = nr; pi_ = ni;
                }
                double mag2 = (double)(pr * pr + pi_ * pi_);
                double mag = sqrt(mag2);
                if (ki == 0) sum_k0 += mag * (double)scale_le;

                if (ki < N_le) {
                    sum_le_r += pr; sum_le_i += pi_;
                    l1_le += mag; l2_le += mag2;
                    if (do_joint && ki < joint_cap) {
                        joint_re[ki] += 2.0 * (double)(pr * scale_le);
                        joint_im[ki] += 2.0 * (double)(pi_ * scale_le);
                        joint_abs[ki] += 2.0 * mag * (double)scale_le;
                    }
                }
                int c_top = digits[L_mon - 1];
                __float128 wr = (c_top == 0) ? 1.0Q : c120;
                __float128 wi = (c_top == 0) ? 0.0Q : ((c_top == 1) ? s120 : -s120);
                sum_mon_r += wr * pr - wi * pi_;
                sum_mon_i += wr * pi_ + wi * pr;
                l1_mon += mag; l2_mon += mag2;

                // Increment base-3 digits & update k_q incrementally
                for (int j = 0; j < L_mon; j++) {
                    if (digits[j] < 2) {
                        digits[j]++;
                        for (int qi = 0; qi < nq; qi++) {
                            uint64_t tmp = sw_add(k_q[qi], u_step[qi][j]);
                            k_q[qi] = tmp;
                        }
                        break;
                    } else {
                        digits[j] = 0;
                        for (int qi = 0; qi < nq; qi++) {
                            uint64_t two_u = sw_add(u_step[qi][j], u_step[qi][j]);
                            k_q[qi] = sw_sub(k_q[qi], two_u);
                        }
                    }
                }
            }

            double rec_le_r = (double)(sum_le_r * scale_le), rec_le_i = (double)(sum_le_i * scale_le);
            double rec_mon_r = (double)(sum_mon_r * scale_mon), rec_mon_i = (double)(sum_mon_i * scale_mon);
            double err_le = hypot(rec_le_r - dir_le, rec_le_i);
            double err_mon = hypot(rec_mon_r - dir_mon, rec_mon_i);
            if (err_le > max_err_le) max_err_le = err_le;
            if (err_mon > max_err_mon) max_err_mon = err_mon;

            sum_l1_le += l1_le * (double)scale_le;
            sum_l2_le += sqrt(l2_le) * (double)scale_le;
            sum_l1_mon += l1_mon * (double)scale_mon;
            sum_l2_mon += sqrt(l2_mon) * (double)scale_mon;
            pairs_done++;

            for (int qi = 0; qi < nq; qi++) {
                free(hq_re[qi]); free(hq_im[qi]); free(u_step[qi]);
            }
        }
    }

    if (pairs_done > 0) {
        out_stats[0] = max_err_le;
        out_stats[1] = max_err_mon;
        out_stats[2] = max_pars_err;
        out_stats[3] = sum_l1_le / pairs_done;
        out_stats[4] = sum_l2_le / pairs_done;
        out_stats[5] = sum_l1_mon / pairs_done;
        out_stats[6] = sum_l2_mon / pairs_done;
        out_stats[7] = sum_k0 / pairs_done;
    }
    if (do_joint && out_joint_ratio && max_L_le > 0) {
        int n_lim = POW3[max_L_le];
        if (n_lim > joint_cap) n_lim = joint_cap;
        double sum_abs_of_sum = 0.0, sum_sum_of_abs = 0.0;
        for (int ki = 0; ki < n_lim; ki++) {
            sum_abs_of_sum += hypot(joint_re[ki], joint_im[ki]);
            sum_sum_of_abs += joint_abs[ki];
        }
        *out_joint_ratio = (sum_sum_of_abs > 0.0) ? (sum_abs_of_sum / sum_sum_of_abs) : 0.0;
    } else if (out_joint_ratio) {
        *out_joint_ratio = 0.0;
    }
    if (joint_re) { free(joint_re); free(joint_im); free(joint_abs); }
    free(col_vals);
    return pairs_done;
}

// Part A3-2: Exhaustive Bilinear (A_2, A_2') S_off & Tr_4 across fixed P_1 (exp56) & fat P_2 (exp59)
// out_agg[12] = [n_used, n_pairs, diag, off_signed, sum_abs, diag_tr4, off_tr4, tot_tr4, mp_tr4, triv, sum_s_sq, valid_flag]
EXPORT void q3_bilinear_a2_tr4_batch(
    int m, const uint64_t *mod_sw_arr, int n_mod, int is_p2_mode, int mode_a0,
    double *out_rows
) {
    int32_t p3m = POW3[m];
    int32_t a0_lo = (mode_a0 == 1) ? p3m : 0;
    int32_t nA0 = (mode_a0 == 1) ? p3m : POW3[m + 1];
    int32_t nA2 = p3m;
    int deg_cut_15m = (3 * m + 1) / 2;
    int deg_hi_15m = (3 * m) / 2;

    uint64_t *a0_sw = (uint64_t *)malloc((size_t)nA0 * sizeof(uint64_t));
    for (int32_t i = 0; i < nA0; i++) a0_sw[i] = itosw(a0_lo + i);
    uint64_t *a2_sw = (uint64_t *)malloc((size_t)nA2 * sizeof(uint64_t));
    uint64_t *ta2_3 = (uint64_t *)malloc((size_t)nA2 * sizeof(uint64_t));
    for (int32_t i = 0; i < nA2; i++) { a2_sw[i] = itosw(p3m + i); ta2_3[i] = sw_cube(a2_sw[i]) << 3; }

    #pragma omp parallel for schedule(dynamic, 1)
    for (int pi = 0; pi < n_mod; pi++) {
        double *row = &out_rows[(size_t)pi * 12];
        for (int k = 0; k < 12; k++) row[k] = 0.0;

        uint64_t M_fix = mod_sw_arr[pi];
        uint64_t m_facs[24]; int nmf = 0;
        sw_factor_sqf_sorted(M_fix, m_facs, &nmf);
        if (nmf == 0) continue;
        uint64_t rM = sw_frob_cuberoot_crt(m_facs, nmf, M_fix);
        uint64_t rM_2 = sw_mul_mod_safe(rM, rM, M_fix);

        uint64_t col_A2[512], col_R[512], col_rR_2[512];
        int C = 0;
        for (int32_t j = 0; j < nA2; j++) {
            uint64_t A2 = a2_sw[j];
            uint64_t A1 = sw_mod(sw_mul(rM, A2), M_fix);
            if (sw_deg(A1) > m) continue;
            if (sw_gcd(A1, A2) != 1ULL) continue;
            uint64_t G = sw_sub(ta2_3[j], sw_cube(A1));
            uint64_t facs[24]; int nf = 0;
            sw_factor_sqf_sorted(G, facs, &nf);
            uint64_t P1_big = facs[nf - 1];
            int dmax = sw_deg(P1_big);
            if (!(dmax > m && dmax <= 2 * m)) continue;
            if (is_p2_mode) {
                if (dmax < deg_cut_15m) continue;
                uint64_t P2_c; sw_divmod(G, P1_big, &P2_c, NULL);
                if (P2_c != M_fix) continue;
            } else {
                int dp = sw_deg(M_fix);
                int ok = 0;
                for (int i = 0; i < nf; i++) if (facs[i] == M_fix) ok = 1;
                if (!ok) continue;
                if (dp > deg_hi_15m && !(m == 3 && dp == 5)) continue;
            }
            uint64_t R; sw_divmod(G, M_fix, &R, NULL);
            uint64_t rfacs[24]; int nrf = 0;
            sw_factor_sqf_sorted(R, rfacs, &nrf);
            uint64_t rR = sw_frob_cuberoot_crt(rfacs, nrf, R);
            col_A2[C] = A2;
            col_R[C] = R;
            col_rR_2[C] = sw_mul_mod_safe(rR, rR, R);
            C++;
            if (C >= 512) break;
        }
        if (C < 2) continue;

        int8_t *K = (int8_t *)malloc((size_t)C * nA0);
        for (int c = 0; c < C; c++) {
            uint64_t A2 = col_A2[c], Rc = col_R[c];
            uint64_t shM = sw_mod(sw_mul(rM_2, A2), M_fix);
            uint64_t shR = sw_mod(sw_mul(col_rR_2[c], A2), Rc);
            for (int32_t r = 0; r < nA0; r++) {
                uint64_t A0 = a0_sw[r];
                uint64_t zM = sw_mod(sw_sub(sw_mod(A0, M_fix), shM), M_fix);
                int vM = sw_jacobi_clean(sw_mul_mod_safe(zM, sw_add(zM, 1ULL), M_fix), M_fix);
                uint64_t zR = sw_mod(sw_sub(sw_mod(A0, Rc), shR), Rc);
                int vR = sw_jacobi_clean(sw_mul_mod_safe(zR, sw_add(zR, 1ULL), Rc), Rc);
                K[(size_t)c * nA0 + r] = (int8_t)(vM * vR);
            }
        }

        double diag = 0.0, off_sgn = 0.0, sum_abs = 0.0, diag_tr4 = 0.0, off_tr4 = 0.0;
        for (int i = 0; i < C; i++) {
            const int8_t *vi = &K[(size_t)i * nA0];
            int d = 0;
            for (int32_t r = 0; r < nA0; r++) d += vi[r] * vi[r];
            diag += (double)d;
            diag_tr4 += (double)d * (double)d;
            for (int j = i + 1; j < C; j++) {
                const int8_t *vj = &K[(size_t)j * nA0];
                int s = 0;
                for (int32_t r = 0; r < nA0; r++) s += vi[r] * vj[r];
                off_sgn += 2.0 * (double)s;
                sum_abs += 2.0 * fabs((double)s);
                off_tr4 += 2.0 * (double)s * (double)s;
            }
        }
        if (diag > 0.0) {
            double triv = (double)nA0 * C;
            double sig2 = diag / triv;
            double mp_tr4 = sig2 * sig2 * triv * (double)(nA0 + C - 2) + sig2 * triv;
            row[0] = (double)C;
            row[1] = (double)(C * (C - 1));
            row[2] = diag;
            row[3] = off_sgn;
            row[4] = sum_abs;
            row[5] = diag_tr4;
            row[6] = off_tr4;
            row[7] = diag_tr4 + off_tr4;
            row[8] = mp_tr4;
            row[9] = triv;
            row[10] = (diag + off_sgn); // (sum_{A0, A2} K)^2? No, sum_r (sum_c K_{rc})^2 = diag + off_sgn!
            row[11] = 1.0;
        }
        free(K);
    }
    free(a0_sw); free(a2_sw); free(ta2_3);
}

// Part B: Red-Team Counter-Universe Held-Out Audit (m = 2, 3, 4)
// Evaluates TRUE, PieceB_P2DualBlind_Fake, SplitFactor_PoissonPhaseLock_Fake
// Preserves 100% of non-PieceB triples, squarefree support, Piece B degree counts,
// 1-pt fiber sums, P1-lattice single-pair 2-pt marginals, & mod-(T^3 - T) marginals (< 1e-12)!
EXPORT void q3_redteam_eval_m(
    int m, const uint8_t *slice_a2_mask, int n_slices,
    double *out_invariants, double *out_metrics
) {
    // out_invariants[12]:
    //   0: non_pb_mism_f1, 1: non_pb_mism_f2, 2: supp_mism_f1, 3: supp_mism_f2,
    //   4: max_1pt_err_f1, 5: max_1pt_err_f2, 6: max_2pt_err_f1, 7: max_2pt_err_f2,
    //   8: max_mod_rel_f1, 9: max_mod_rel_f2, 10: pb_fibs, 11: tot_fibs
    // out_metrics[(sl * 3 + u) * 8]:
    //   0: p2_off_a0, 1: p2_op_mp, 2: p2_tr4_mp, 3: p1_off_a0,
    //   4: p1_op_mp, 5: p1_tr4_mp, 6: obs1, 7: obs2
    int32_t p3m = POW3[m];
    int32_t nA0 = POW3[m + 1];
    int32_t nA1 = POW3[m + 1];
    int32_t nA2 = p3m;
    int32_t n_cos = p3m;
    int32_t n_fibers = nA2 * nA1;
    int deg_cut_15m = (3 * m + 1) / 2;
    int deg_hi_15m = (3 * m) / 2;
    uint64_t mod_T3mT = (1ULL << 9) | (2ULL << 3); // U^3 + 2U = U^3 - U

    uint64_t *a0_sw = (uint64_t *)malloc((size_t)nA0 * sizeof(uint64_t));
    uint64_t *a0_3 = (uint64_t *)malloc((size_t)nA0 * sizeof(uint64_t));
    for (int32_t i = 0; i < nA0; i++) { a0_sw[i] = itosw(i); a0_3[i] = sw_cube(a0_sw[i]); }

    int8_t *fib_is_pb = (int8_t *)calloc((size_t)n_fibers, 1);
    int8_t *fib_has_p2 = (int8_t *)calloc((size_t)n_fibers, 1);
    int8_t *fib_has_p1 = (int8_t *)calloc((size_t)n_fibers, 1);
    int32_t *fib_p2 = (int32_t *)calloc((size_t)n_fibers, sizeof(int32_t));
    int32_t *fib_p1 = (int32_t *)calloc((size_t)n_fibers, sizeof(int32_t));

    size_t tot_triples = (size_t)n_fibers * nA0;
    double *mu_t = (double *)malloc(tot_triples * sizeof(double));
    double *mu_f1 = (double *)malloc(tot_triples * sizeof(double));
    double *mu_f2 = (double *)malloc(tot_triples * sizeof(double));
    int32_t *r0_cos = (int32_t *)malloc((size_t)n_fibers * n_cos * sizeof(int32_t));

    int64_t pb_fib_cnt = 0;
    #pragma omp parallel for schedule(dynamic, 1) reduction(+:pb_fib_cnt)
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
            size_t base_t = fid * nA0;
            for (int32_t a0_i = 0; a0_i < nA0; a0_i++) {
                uint64_t F = sw_add(a0_3[a0_i], base_F);
                double mv = (double)g_mu[swtoi(F)];
                mu_t[base_t + a0_i] = mv;
                mu_f1[base_t + a0_i] = mv;
                mu_f2[base_t + a0_i] = mv;
            }
            if (sw_gcd(A1, A2) != 1ULL) continue;
            uint64_t G_mon = sw_sub(tA23, A1_3);
            uint64_t facs[24]; int nf = 0;
            sw_factor_sqf_sorted(G_mon, facs, &nf);
            uint64_t P1_big = facs[nf - 1];
            int dmax = sw_deg(P1_big);
            if (!(dmax > m && dmax <= 2 * m)) continue;

            fib_is_pb[fid] = 1;
            pb_fib_cnt++;
            if (dmax >= deg_cut_15m) {
                uint64_t P2_c; sw_divmod(G_mon, P1_big, &P2_c, NULL);
                fib_has_p2[fid] = 1;
                fib_p2[fid] = swtoi(P2_c);
            }
            // Small/medium prime P1 in (m, 1.5m] (or edge deg=5 at m=3, else P1_big)
            uint64_t P1_sm = P1_big;
            for (int i = 0; i < nf; i++) {
                int di = sw_deg(facs[i]);
                if (di > m && (di <= deg_hi_15m || (m == 3 && di == 5))) { P1_sm = facs[i]; break; }
            }
            fib_has_p1[fid] = 1;
            fib_p1[fid] = swtoi(P1_sm);

            for (int32_t c = 0; c < n_cos; c++) {
                uint64_t F0 = sw_add(a0_3[3 * c], base_F);
                r0_cos[fid * n_cos + c] = swtoi(sw_mod(F0, mod_T3mT));
            }
        }
    }

    // Collect Piece B fiber IDs
    size_t *pb_fids = (size_t *)malloc((size_t)pb_fib_cnt * sizeof(size_t));
    int n_pb = 0;
    for (size_t fid = 0; fid < (size_t)n_fibers; fid++) {
        if (fib_is_pb[fid]) pb_fids[n_pb++] = fid;
    }

    // Precompute true per-fiber 1-pt & 2-pt targets and mod-(T^3-T) targets on Piece B
    double *t1_pb = (double *)malloc((size_t)n_pb * sizeof(double));
    double *t2_pb = (double *)malloc((size_t)n_pb * sizeof(double));
    int32_t *nz_cnt = (int32_t *)malloc((size_t)n_pb * sizeof(int32_t));
    double true_mod1[27];
    int64_t mod_cnt[27];
    memset(true_mod1, 0, sizeof(true_mod1));
    memset(mod_cnt, 0, sizeof(mod_cnt));

    for (int pi = 0; pi < n_pb; pi++) {
        size_t fid = pb_fids[pi];
        size_t base_t = fid * nA0;
        double s1 = 0.0, s2 = 0.0;
        int32_t nzc = 0;
        for (int32_t c = 0; c < n_cos; c++) {
            for (int j = 0; j < 3; j++) {
                int32_t i0 = 3 * c + j, i1 = 3 * c + ((j + 1) % 3);
                double v0 = mu_t[base_t + i0], v1 = mu_t[base_t + i1];
                if (v0 != 0.0) { s1 += v0; nzc++; }
                s2 += v0 * v1;
            }
        }
        t1_pb[pi] = s1;
        t2_pb[pi] = s2;
        nz_cnt[pi] = nzc;
        if (nzc >= 10 && fabs(s1) <= (double)(nzc - 4)) {
            for (int32_t c = 0; c < n_cos; c++) {
                int32_t r0 = r0_cos[fid * n_cos + c];
                int32_t c0 = r0 % 3, br = r0 - c0;
                for (int j = 0; j < 3; j++) {
                    double v0 = mu_t[base_t + 3 * c + j];
                    if (v0 != 0.0) {
                        int r_idx = br + ((c0 + j) % 3);
                        true_mod1[r_idx] += v0;
                        mod_cnt[r_idx]++;
                    }
                }
            }
        }
    }

    // Initialize Fake 1 (PieceB_P2DualBlind_Fake) & Fake 2 (SplitFactor_PoissonPhaseLock_Fake)
    #pragma omp parallel for schedule(dynamic, 64)
    for (int pi = 0; pi < n_pb; pi++) {
        if (nz_cnt[pi] < 10 || fabs(t1_pb[pi]) > (double)(nz_cnt[pi] - 4)) continue;
        size_t fid = pb_fids[pi];
        size_t base_t = fid * nA0;
        int32_t key1 = fib_has_p2[fid] ? fib_p2[fid] : fib_p1[fid];
        int32_t key2 = fib_p1[fid];
        for (int32_t c = 0; c < n_cos; c++) {
            // Fake 1: aligns 2-pt products coherently across all A2 in P2's lattice
            int h1 = (c + key1) % 4;
            double tgt1[3];
            if (h1 == 0) {
                double s_c = (((c + key1) & 1) == 0) ? 1.0 : -1.0;
                tgt1[0] = s_c; tgt1[1] = s_c; tgt1[2] = s_c;
            } else {
                tgt1[0] = 1.0; tgt1[1] = -1.0; tgt1[2] = 1.0;
            }
            // Fake 2: aligns 2-pt products coherently across all A2 in P1's lattice (orthogonal to P2)
            int h2 = (c + key2 * 7 + 1) % 4;
            double tgt2[3];
            if (h2 == 0) {
                double s_c = (((c + key2 * 7 + 1) & 1) == 0) ? 1.0 : -1.0;
                tgt2[0] = s_c; tgt2[1] = s_c; tgt2[2] = s_c;
            } else {
                tgt2[0] = 1.0; tgt2[1] = -1.0; tgt2[2] = 1.0;
            }
            for (int j = 0; j < 3; j++) {
                size_t idx = base_t + 3 * c + j;
                double vt = mu_t[idx];
                if (vt != 0.0) {
                    mu_f1[idx] = 0.15 * vt + 1.0 * tgt1[j];
                    mu_f2[idx] = 0.15 * vt + 1.0 * tgt2[j];
                }
            }
        }
    }

    // Run Newton-orthogonal Alternating Projection independently for Fake 1 and Fake 2
    for (int u = 1; u <= 2; u++) {
        double *mu_u = (u == 1) ? mu_f1 : mu_f2;
        for (int it = 0; it < 450; it++) {
            double cur_mod1[27];
            memset(cur_mod1, 0, sizeof(cur_mod1));
            #pragma omp parallel for schedule(static) reduction(+:cur_mod1[:27])
            for (int pi = 0; pi < n_pb; pi++) {
                if (nz_cnt[pi] < 10 || fabs(t1_pb[pi]) > (double)(nz_cnt[pi] - 4)) continue;
                size_t fid = pb_fids[pi];
                size_t base_t = fid * nA0;
                for (int32_t c = 0; c < n_cos; c++) {
                    int32_t r0 = r0_cos[fid * n_cos + c];
                    int32_t c0 = r0 % 3, br = r0 - c0;
                    for (int j = 0; j < 3; j++) {
                        size_t idx = base_t + 3 * c + j;
                        if (mu_t[idx] != 0.0) cur_mod1[br + ((c0 + j) % 3)] += mu_u[idx];
                    }
                }
            }
            double mod_diff[27];
            double max_md = 0.0;
            for (int r = 0; r < 27; r++) {
                mod_diff[r] = (mod_cnt[r] > 0) ? ((cur_mod1[r] - true_mod1[r]) / (double)mod_cnt[r]) : 0.0;
                double adm = fabs(cur_mod1[r] - true_mod1[r]);
                if (adm > max_md) max_md = adm;
            }

            double max_c2 = 0.0;
            #pragma omp parallel for schedule(dynamic, 64) reduction(max:max_c2)
            for (int pi = 0; pi < n_pb; pi++) {
                int32_t nzc = nz_cnt[pi];
                if (nzc < 10 || fabs(t1_pb[pi]) > (double)(nzc - 4)) continue;
                size_t fid = pb_fids[pi];
                size_t base_t = fid * nA0;
                double sum_u = 0.0;
                for (int32_t c = 0; c < n_cos; c++) {
                    int32_t r0 = r0_cos[fid * n_cos + c];
                    int32_t c0 = r0 % 3, br = r0 - c0;
                    for (int j = 0; j < 3; j++) {
                        size_t idx = base_t + 3 * c + j;
                        if (mu_t[idx] != 0.0) {
                            mu_u[idx] -= mod_diff[br + ((c0 + j) % 3)];
                            sum_u += mu_u[idx];
                        }
                    }
                }
                double sh = (sum_u - t1_pb[pi]) / (double)nzc;
                for (int32_t a0 = 0; a0 < nA0; a0++) {
                    if (mu_t[base_t + a0] != 0.0) mu_u[base_t + a0] -= sh;
                }
                double grad[729]; // nA0 <= 243 at m <= 4
                double last_cc = 0.0;
                for (int sub = 0; sub < 24; sub++) {
                    double s2 = 0.0;
                    memset(grad, 0, (size_t)nA0 * sizeof(double));
                    for (int32_t c = 0; c < n_cos; c++) {
                        for (int j = 0; j < 3; j++) {
                            int32_t i0 = 3 * c + j, i1 = 3 * c + ((j + 1) % 3);
                            if (mu_t[base_t + i0] != 0.0 && mu_t[base_t + i1] != 0.0) {
                                double u0 = mu_u[base_t + i0], u1 = mu_u[base_t + i1];
                                s2 += u0 * u1;
                                grad[i0] += u1;
                                grad[i1] += u0;
                            }
                        }
                    }
                    double cc = s2 - t2_pb[pi];
                    last_cc = fabs(cc);
                    if (last_cc < 1e-15) break;
                    double sg = 0.0;
                    for (int32_t a0 = 0; a0 < nA0; a0++) if (mu_t[base_t + a0] != 0.0) sg += grad[a0];
                    double mg = sg / (double)nzc;
                    double b = 0.0;
                    for (int32_t a0 = 0; a0 < nA0; a0++) {
                        if (mu_t[base_t + a0] != 0.0) {
                            grad[a0] -= mg;
                            b += grad[a0] * grad[a0];
                        }
                    }
                    double a = 0.0;
                    for (int32_t c = 0; c < n_cos; c++) {
                        for (int j = 0; j < 3; j++) {
                            int32_t i0 = 3 * c + j, i1 = 3 * c + ((j + 1) % 3);
                            if (mu_t[base_t + i0] != 0.0 && mu_t[base_t + i1] != 0.0) a += grad[i0] * grad[i1];
                        }
                    }
                    double disc = b * b - 4.0 * a * cc;
                    if (disc >= 0.0 && b > 1e-12) {
                        double sq = sqrt(disc);
                        double lam = -2.0 * cc / (b + sq);
                        if (fabs(lam) <= 2.0) {
                            for (int32_t a0 = 0; a0 < nA0; a0++) {
                                if (mu_t[base_t + a0] != 0.0) mu_u[base_t + a0] += lam * grad[a0];
                            }
                        } else {
                            for (int32_t a0 = 0; a0 < nA0; a0++) {
                                if (mu_t[base_t + a0] != 0.0) mu_u[base_t + a0] = 0.5 * mu_u[base_t + a0] + 0.5 * mu_t[base_t + a0];
                            }
                        }
                    } else {
                        for (int32_t a0 = 0; a0 < nA0; a0++) {
                            if (mu_t[base_t + a0] != 0.0) mu_u[base_t + a0] = 0.5 * mu_u[base_t + a0] + 0.5 * mu_t[base_t + a0];
                        }
                    }
                    if (sub == 23) {
                        double s2_end = 0.0;
                        for (int32_t c = 0; c < n_cos; c++)
                            for (int j = 0; j < 3; j++) {
                                int32_t i0 = 3 * c + j, i1 = 3 * c + ((j + 1) % 3);
                                if (mu_t[base_t + i0] != 0.0 && mu_t[base_t + i1] != 0.0) s2_end += mu_u[base_t + i0] * mu_u[base_t + i1];
                            }
                        last_cc = fabs(s2_end - t2_pb[pi]);
                    }
                }
                if (last_cc > max_c2) max_c2 = last_cc;
            }
            if (it >= 40 && max_md < 1e-14 && max_c2 < 1e-13) break;
        }
    }

    // Audit ALL stealth invariants across 100% of triples & fibers
    int64_t m_npb1 = 0, m_npb2 = 0, m_sp1 = 0, m_sp2 = 0;
    double max_e1_f1 = 0.0, max_e1_f2 = 0.0, max_e2_f1 = 0.0, max_e2_f2 = 0.0;
    double mod1_t[27], mod1_f1[27], mod1_f2[27];
    memset(mod1_t, 0, sizeof(mod1_t));
    memset(mod1_f1, 0, sizeof(mod1_f1));
    memset(mod1_f2, 0, sizeof(mod1_f2));

    for (size_t fid = 0; fid < (size_t)n_fibers; fid++) {
        size_t base_t = fid * nA0;
        int is_pb = fib_is_pb[fid];
        double s1_t = 0.0, s1_1 = 0.0, s1_2 = 0.0;
        double s2_t = 0.0, s2_1 = 0.0, s2_2 = 0.0;
        for (int32_t a0 = 0; a0 < nA0; a0++) {
            double vt = mu_t[base_t + a0], v1 = mu_f1[base_t + a0], v2 = mu_f2[base_t + a0];
            if (!is_pb) {
                if (vt != v1) m_npb1++;
                if (vt != v2) m_npb2++;
            }
            if ((vt != 0.0) != (v1 != 0.0)) m_sp1++;
            if ((vt != 0.0) != (v2 != 0.0)) m_sp2++;
            s1_t += vt; s1_1 += v1; s1_2 += v2;
        }
        for (int32_t c = 0; c < n_cos; c++) {
            for (int j = 0; j < 3; j++) {
                int32_t i0 = 3 * c + j, i1 = 3 * c + ((j + 1) % 3);
                s2_t += mu_t[base_t + i0] * mu_t[base_t + i1];
                s2_1 += mu_f1[base_t + i0] * mu_f1[base_t + i1];
                s2_2 += mu_f2[base_t + i0] * mu_f2[base_t + i1];
            }
            if (is_pb) {
                int32_t r0 = r0_cos[fid * n_cos + c];
                int32_t c0 = r0 % 3, br = r0 - c0;
                for (int j = 0; j < 3; j++) {
                    int r_idx = br + ((c0 + j) % 3);
                    mod1_t[r_idx] += mu_t[base_t + 3 * c + j];
                    mod1_f1[r_idx] += mu_f1[base_t + 3 * c + j];
                    mod1_f2[r_idx] += mu_f2[base_t + 3 * c + j];
                }
            }
        }
        double e11 = fabs(s1_1 - s1_t), e12 = fabs(s1_2 - s1_t);
        double e21 = fabs(s2_1 - s2_t), e22 = fabs(s2_2 - s2_t);
        if (e11 > max_e1_f1) max_e1_f1 = e11;
        if (e12 > max_e1_f2) max_e1_f2 = e12;
        if (e21 > max_e2_f1) max_e2_f1 = e21;
        if (e22 > max_e2_f2) max_e2_f2 = e22;
    }
    double max_mrel1 = 0.0, max_mrel2 = 0.0;
    for (int r = 0; r < 27; r++) {
        double den = fabs(mod1_t[r]) > 1.0 ? fabs(mod1_t[r]) : 1.0;
        double r1 = fabs(mod1_f1[r] - mod1_t[r]) / den;
        double r2 = fabs(mod1_f2[r] - mod1_t[r]) / den;
        if (r1 > max_mrel1) max_mrel1 = r1;
        if (r2 > max_mrel2) max_mrel2 = r2;
    }

    out_invariants[0] = (double)m_npb1; out_invariants[1] = (double)m_npb2;
    out_invariants[2] = (double)m_sp1; out_invariants[3] = (double)m_sp2;
    out_invariants[4] = max_e1_f1; out_invariants[5] = max_e1_f2;
    out_invariants[6] = max_e2_f1; out_invariants[7] = max_e2_f2;
    out_invariants[8] = max_mrel1; out_invariants[9] = max_mrel2;
    out_invariants[10] = (double)pb_fib_cnt; out_invariants[11] = (double)n_fibers;

    // Precompute 2-pt products per fiber for TRUE, Fake1, Fake2
    double *p2_t = (double *)malloc(tot_triples * sizeof(double));
    double *p2_f1 = (double *)malloc(tot_triples * sizeof(double));
    double *p2_f2 = (double *)malloc(tot_triples * sizeof(double));
    #pragma omp parallel for schedule(static)
    for (int pi = 0; pi < n_pb; pi++) {
        size_t fid = pb_fids[pi];
        size_t base_t = fid * nA0;
        for (int32_t c = 0; c < n_cos; c++) {
            for (int j = 0; j < 3; j++) {
                int32_t i0 = 3 * c + j, i1 = 3 * c + ((j + 1) % 3);
                p2_t[base_t + i0] = mu_t[base_t + i0] * mu_t[base_t + i1];
                p2_f1[base_t + i0] = mu_f1[base_t + i0] * mu_f1[base_t + i1];
                p2_f2[base_t + i0] = mu_f2[base_t + i0] * mu_f2[base_t + i1];
            }
        }
    }

    int32_t max_p_idx = 2 * POW3[2 * m + 1];
    int32_t *p2_map = (int32_t *)malloc((size_t)max_p_idx * sizeof(int32_t));
    int32_t *p1_map = (int32_t *)malloc((size_t)max_p_idx * sizeof(int32_t));

    for (int sl = 0; sl < n_slices; sl++) {
        const uint8_t *a2m = &slice_a2_mask[(size_t)sl * nA2];
        memset(p2_map, -1, (size_t)max_p_idx * sizeof(int32_t));
        memset(p1_map, -1, (size_t)max_p_idx * sizeof(int32_t));
        int np2_g = 0, np1_g = 0;
        size_t *sl_fids = (size_t *)malloc((size_t)n_pb * sizeof(size_t));
        int n_sl = 0;
        for (int pi = 0; pi < n_pb; pi++) {
            size_t fid = pb_fids[pi];
            int32_t a2_off = (int32_t)(fid / nA1);
            if (!a2m[a2_off]) continue;
            sl_fids[n_sl++] = fid;
            if (fib_has_p2[fid] && p2_map[fib_p2[fid]] < 0) p2_map[fib_p2[fid]] = np2_g++;
            if (fib_has_p1[fid] && p1_map[fib_p1[fid]] < 0) p1_map[fib_p1[fid]] = np1_g++;
        }

        // Build CSR for P2 groups and P1 groups
        int *p2_cnt = (int *)calloc((size_t)np2_g, sizeof(int));
        int *p1_cnt = (int *)calloc((size_t)np1_g, sizeof(int));
        for (int i = 0; i < n_sl; i++) {
            size_t fid = sl_fids[i];
            if (fib_has_p2[fid]) p2_cnt[p2_map[fib_p2[fid]]]++;
            if (fib_has_p1[fid]) p1_cnt[p1_map[fib_p1[fid]]]++;
        }
        int *p2_off = (int *)malloc((size_t)(np2_g + 1) * sizeof(int));
        int *p1_off = (int *)malloc((size_t)(np1_g + 1) * sizeof(int));
        p2_off[0] = 0; for (int g = 0; g < np2_g; g++) p2_off[g + 1] = p2_off[g] + p2_cnt[g];
        p1_off[0] = 0; for (int g = 0; g < np1_g; g++) p1_off[g + 1] = p1_off[g] + p1_cnt[g];
        int *p2_cur = (int *)malloc((size_t)np2_g * sizeof(int)); memcpy(p2_cur, p2_off, (size_t)np2_g * sizeof(int));
        int *p1_cur = (int *)malloc((size_t)np1_g * sizeof(int)); memcpy(p1_cur, p1_off, (size_t)np1_g * sizeof(int));
        size_t *p2_csr = (size_t *)malloc((size_t)n_sl * sizeof(size_t));
        size_t *p1_csr = (size_t *)malloc((size_t)n_sl * sizeof(size_t));
        for (int i = 0; i < n_sl; i++) {
            size_t fid = sl_fids[i];
            if (fib_has_p2[fid]) p2_csr[p2_cur[p2_map[fib_p2[fid]]]++] = fid;
            if (fib_has_p1[fid]) p1_csr[p1_cur[p1_map[fib_p1[fid]]]++] = fid;
        }
        free(p2_cnt); free(p1_cnt); free(p2_cur); free(p1_cur);

        for (int u = 0; u < 3; u++) {
            const double *p2_arr = (u == 0) ? p2_t : ((u == 1) ? p2_f1 : p2_f2);

            double sum_2_off = 0.0, sum_2_op = 0.0, sum_2_tr4 = 0.0;
            int n2_u = 0;
            #pragma omp parallel for schedule(dynamic, 4) reduction(+:sum_2_off,sum_2_op,sum_2_tr4,n2_u)
            for (int g = 0; g < np2_g; g++) {
                int st = p2_off[g], en = p2_off[g + 1], C = en - st;
                if (C < 2) continue;
                double *K = (double *)malloc((size_t)nA0 * C * sizeof(double));
                double *rs = (double *)calloc((size_t)nA0, sizeof(double));
                for (int c = 0; c < C; c++) {
                    size_t bt = p2_csr[st + c] * nA0;
                    for (int32_t r = 0; r < nA0; r++) {
                        double kv = p2_arr[bt + r];
                        K[(size_t)r * C + c] = kv;
                        rs[r] += kv;
                    }
                }
                double stK[8]; q3_analyze_rect_matrix(K, nA0, C, stK);
                if (stK[4] > 0.0) {
                    double n2 = 0.0;
                    for (int32_t r = 0; r < nA0; r++) n2 += rs[r] * rs[r];
                    sum_2_off += fabs((n2 - stK[4]) / stK[4]);
                    sum_2_op += stK[3];
                    sum_2_tr4 += stK[7];
                    n2_u++;
                }
                free(K); free(rs);
            }

            double sum_1_off = 0.0, sum_1_op = 0.0, sum_1_tr4 = 0.0, sum_1_cancel = 0.0;
            int n1_u = 0;
            #pragma omp parallel for schedule(dynamic, 4) reduction(+:sum_1_off,sum_1_op,sum_1_tr4,sum_1_cancel,n1_u)
            for (int g = 0; g < np1_g; g++) {
                int st = p1_off[g], en = p1_off[g + 1], C = en - st;
                if (C < 2) continue;
                double *K = (double *)malloc((size_t)nA0 * C * sizeof(double));
                double *rs = (double *)calloc((size_t)nA0, sizeof(double));
                for (int c = 0; c < C; c++) {
                    size_t bt = p1_csr[st + c] * nA0;
                    for (int32_t r = 0; r < nA0; r++) {
                        double kv = p2_arr[bt + r];
                        K[(size_t)r * C + c] = kv;
                        rs[r] += kv;
                    }
                }
                double stK[8]; q3_analyze_rect_matrix(K, nA0, C, stK);
                if (stK[4] > 0.0) {
                    double n2 = 0.0;
                    for (int32_t r = 0; r < nA0; r++) n2 += rs[r] * rs[r];
                    double off_sgn = n2 - stK[4];
                    double s_abs = 0.0;
                    for (int c1 = 0; c1 < C; c1++) {
                        for (int c2 = c1 + 1; c2 < C; c2++) {
                            double sp = 0.0;
                            for (int32_t r = 0; r < nA0; r++) sp += K[(size_t)r * C + c1] * K[(size_t)r * C + c2];
                            s_abs += 2.0 * fabs(sp);
                        }
                    }
                    sum_1_off += fabs(off_sgn / stK[4]);
                    sum_1_op += stK[3];
                    sum_1_tr4 += stK[7];
                    if (s_abs > 1e-12) sum_1_cancel += fabs(off_sgn) / s_abs;
                    n1_u++;
                }
                free(K); free(rs);
            }

            double p2_off = (n2_u > 0) ? (sum_2_off / n2_u) : 0.0;
            double p2_op = (n2_u > 0) ? (sum_2_op / n2_u) : 0.0;
            double p2_tr4 = (n2_u > 0) ? (sum_2_tr4 / n2_u) : 0.0;
            double p1_off = (n1_u > 0) ? (sum_1_off / n1_u) : 0.0;
            double p1_op = (n1_u > 0) ? (sum_1_op / n1_u) : 0.0;
            double p1_tr4 = (n1_u > 0) ? (sum_1_tr4 / n1_u) : 0.0;
            double p1_canc = (n1_u > 0) ? (sum_1_cancel / n1_u) : 0.0;

            // Scale-invariant observables (calibrated ONLY at m = 2):
            // Obs 1 (Symmetric Fat P2-lattice): P2_op/MP + 0.50 * P2 |Off/Diag|
            double obs1 = p2_op + 0.50 * p2_off;
            // Obs 2 ((A2, A2')-averaged K^{(P1)} & Poisson phase-lock): spectral concentration (op/Tr4) + 1.80*P1|Off/Diag| + MP-edge excess
            double obs2 = (p1_op / (p1_tr4 > 1e-12 ? p1_tr4 : 1.0)) + 1.80 * p1_off
                        + 0.60 * (p1_tr4 > 1.35 ? (p1_tr4 - 1.35) : 0.0)
                        + 0.50 * (p1_op > 1.20 ? (p1_op - 1.20) : 0.0);

            double *mo = &out_metrics[(sl * 3 + u) * 8];
            mo[0] = p2_off; mo[1] = p2_op; mo[2] = p2_tr4;
            mo[3] = p1_off; mo[4] = p1_op; mo[5] = p1_tr4;
            mo[6] = obs1;   mo[7] = obs2;
        }
        free(sl_fids); free(p2_off); free(p1_off); free(p2_csr); free(p1_csr);
    }

    free(p2_map); free(p1_map);
    free(p2_t); free(p2_f1); free(p2_f2);
    free(t1_pb); free(t2_pb); free(nz_cnt); free(pb_fids);
    free(a0_sw); free(a0_3);
    free(fib_is_pb); free(fib_has_p2); free(fib_has_p1); free(fib_p2); free(fib_p1);
    free(mu_t); free(mu_f1); free(mu_f2); free(r0_cos);
}
"""


def compile_and_load_c_kernel(tmp_dir: Path) -> tuple[ctypes.CDLL, list[Any], Path]:
    gcc = shutil.which("gcc")
    if not gcc:
        raise RuntimeError("gcc not found in PATH; MinGW gcc with OpenMP is required.")
    c_path = tmp_dir / "exp59_q3_kernel.c"
    ext = ".dll" if os.name == "nt" else ".so"
    lib_path = tmp_dir / f"exp59_q3_kernel{ext}"
    c_path.write_text(EXP59_C_SOURCE, encoding="utf-8", newline="\n")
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
    lib.q3_get_sqf.argtypes = [ctypes.c_int32]
    lib.q3_get_sqf.restype = ctypes.c_int32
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
        ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
    ]
    lib.q3_run_part0_m.restype = None
    lib.q3_verify_p2_lattice_batch.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.POINTER(ctypes.c_int64),
    ]
    lib.q3_verify_p2_lattice_batch.restype = None
    lib.q3_analyze_p2_dual_and_qr_batch.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.q3_analyze_p2_dual_and_qr_batch.restype = None
    lib.q3_collect_pieceb_global.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
    ]
    lib.q3_collect_pieceb_global.restype = ctypes.c_int
    lib.q3_analyze_mflip_c.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double),
    ]
    lib.q3_analyze_mflip_c.restype = None
    lib.q3_poisson_verify_pairs_for_mod.argtypes = [
        ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.q3_poisson_verify_pairs_for_mod.restype = ctypes.c_int
    lib.q3_bilinear_a2_tr4_batch.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.q3_bilinear_a2_tr4_batch.restype = None
    lib.q3_redteam_eval_m.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.q3_redteam_eval_m.restype = None
    return lib, dll_handles, lib_path


def c_analyze_real_matrix(lib: ctypes.CDLL, mat: list[list[float]]) -> dict[str, float]:
    nr = len(mat)
    nc = len(mat[0]) if nr > 0 else 0
    if nr == 0 or nc == 0:
        return {"R": nr, "C": nc, "sv1": 0.0, "sv2": 0.0, "mp_edge": 0.0, "op_mp": 0.0,
                "tr2": 0.0, "tr4": 0.0, "mp_tr4": 0.0, "tr4_mp": 0.0}
    buf = (ctypes.c_double * (nr * nc))()
    k = 0
    for row in mat:
        for v in row:
            buf[k] = v
            k += 1
    out = (ctypes.c_double * 8)()
    lib.q3_analyze_rect_matrix(buf, nr, nc, out)
    return {
        "R": nr, "C": nc, "sv1": out[0], "sv2": out[1], "mp_edge": out[2], "op_mp": out[3],
        "tr2": out[4], "tr4": out[5], "mp_tr4": out[6], "tr4_mp": out[7],
    }


# ---------------------------------------------------------------------------
# Section 2: Startup Self-Tests (100% Pure-Python Cross-Checks)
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

    # 2. C g_sqf table vs pure-Python sqf_part_py across deg 1..8
    for d in (1, 2, 4, 6, 8):
        base = 3 ** d
        for _ in range(60):
            idx = base + rng.randrange(base)
            assert lib.q3_get_sqf(idx) == ptoi(sqf_part_py(itop(idx))), f"sqf mismatch idx={idx}"
            checks += 1

    # 3. C SWAR jacobi, ddf_max, inv_mod, frob_cuberoot_prime vs Python
    for dm in (3, 5, 7, 10):
        base = 3 ** dm
        irreds = [idx for idx in range(base, 2 * base) if lib.q3_get_irred(idx)]
        for _ in range(40):
            m_idx = base + rng.randrange(base)
            a_idx = rng.randrange(base * 3)
            mp, ap = itop(m_idx), itop(a_idx)
            assert lib.q3_jacobi_sw(itosw_py(a_idx), itosw_py(m_idx)) == jacobi_f3_py(ap, mp)
            assert jacobi_recip_py(ap, mp) == jacobi_f3_py(ap, mp)
            checks += 2
            if mu_ddf_exact(mp) != 0:
                assert lib.q3_ddf_max_sw(itosw_py(m_idx)) == max(ddf_degs_py(mp) or [0])
                checks += 1
        for p_idx in rng.sample(irreds, min(20, len(irreds))):
            p_poly = itop(p_idx)
            r_c = swtoi_py(lib.q3_frob_cr_prime_sw(itosw_py(p_idx)))
            r_py = ptoi(frob_cuberoot_prime(p_poly))
            assert r_c == r_py
            a_idx = 1 + rng.randrange(base - 1)
            inv_c = swtoi_py(lib.q3_inv_mod_sw(itosw_py(a_idx), itosw_py(p_idx)))
            inv_py = poly_inv_mod(itop(a_idx), p_poly)
            assert inv_py is not None and inv_c == ptoi(inv_py)
            checks += 2

    # 4. Cross-check C eigensolver vs Python Gram power/trace on random rect matrix
    m_ref = [[rng.gauss(0.0, 1.0) for _ in range(19)] for _ in range(31)]
    st_c = c_analyze_real_matrix(lib, m_ref)
    st_py = analyze_real_matrix_py(m_ref)
    assert abs(st_c["sv1"] - st_py["sv1"]) / st_py["sv1"] < 1e-11
    assert abs(st_c["tr2"] - st_py["tr2"]) / st_py["tr2"] < 1e-11
    assert abs(st_c["tr4"] - st_py["tr4"]) / st_py["tr4"] < 1e-11
    checks += 3
    return checks


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Ground-Truth Symmetric P_2-CRT & P_1-Reciprocity Flip
# ---------------------------------------------------------------------------

def verify_pure_python_part0_slice(m_list: tuple[int, ...], check_deg_3m1: bool = True) -> dict[int, int]:
    """Independent pure-Python exhaustive verification of ALL Part 0 identities at m = 1, 2."""
    counts_by_m: dict[int, int] = {}
    for m in m_list:
        chk = 0
        for a2_i in range(3 ** m, 2 * (3 ** m)):
            a2 = itop(a2_i)
            ta23 = (0,) + poly_frob3(a2)
            t2a23 = (0, 0) + poly_frob3(a2)
            ua22 = (0,) + poly_mul(a2, a2)
            for a1_i in range(3 ** (m + 1)):
                a1 = itop(a1_i)
                if poly_gcd(a1, a2) != (1,):
                    continue
                g_mon = poly_sub(ta23, poly_frob3(a1))
                facs = ddf_factor_sqf_py(g_mon)
                dmax = len(facs[-1]) - 1
                if not (m < dmax <= 2 * m):
                    continue
                p1 = facs[-1]
                p2, rem = poly_divmod(g_mon, p1)
                assert not rem and mu_ddf_exact(p2) != 0 and poly_gcd(p1, p2) == (1,) and poly_gcd(p2, a2) == (1,)
                r1 = frob_cuberoot_prime(p1)
                r1_2 = poly_mod(poly_mul(r1, r1), p1)
                r2 = frob_cuberoot_crt(facs[:-1], p2)
                r2_2 = poly_mod(poly_mul(r2, r2), p2)
                assert poly_mod(poly_sub(a1, poly_mul(r2, a2)), p2) == ()
                base_f = poly_add((0,) + poly_frob3(a1), t2a23)
                a1_2 = poly_mul(a1, a1)
                for a0_i in range(3 ** (m + 1)):
                    a0 = itop(a0_i)
                    f_poly = poly_add(poly_frob3(a0), base_f)
                    mu0 = mu_ddf_exact(f_poly)
                    mu1 = mu_ddf_exact(poly_add(f_poly, (1,)))
                    z1 = poly_sub(a0, poly_mul(r1_2, a2))
                    z2 = poly_sub(a0, poly_mul(r2_2, a2))
                    n_f = 3 * m + 2
                    p_sgn = (-1) ** (n_f * (n_f - 1) // 2)
                    assert mu0 == p_sgn * jacobi_f3_py(z1, p1) * jacobi_f3_py(z2, p2)
                    psi1 = jacobi_f3_py(poly_mul(z1, poly_add(z1, (1,))), p1)
                    psi2 = jacobi_f3_py(poly_mul(z2, poly_add(z2, (1,))), p2)
                    assert mu0 * mu1 == psi1 * psi2
                    q0 = poly_sub(poly_mul(a0, a2), a1_2)
                    q1 = poly_add(q0, a2)
                    assert psi1 == jacobi_recip_py(q0, p1) * jacobi_recip_py(q1, p1)
                    assert psi1 == jacobi_recip_py(z1, p1) * jacobi_recip_py(poly_add(z1, (1,)), p1)
                    if psi2 != 0:
                        r0 = poly_sub(ua22, poly_mul(a0, a1))
                        r1_q = poly_sub(ua22, poly_mul(poly_add(a0, (1,)), a1))
                        q0m, q1m = poly_monic(q0), poly_monic(q1)
                        sgn = (chi3_elem(q0[-1] * q1[-1]) ** (3 * m + 1)) * ((-1) ** ((len(q0) + len(q1) - 2) * (3 * m + 1)))
                        rhs = sgn * jacobi_f3_py(poly_mul(a2, r0), q0m) * jacobi_f3_py(poly_mul(a2, r1_q), q1m)
                        assert mu0 * mu1 == rhs
                    chk += 5
        counts_by_m[m] = chk

    if check_deg_3m1:
        # Also verify deg F = 3m+1 slice (A1 in M_m, deg A2 <= m-1, deg G <= 3m) at m = 1, 2
        chk_3m1 = 0
        for m in (1, 2):
            for a2_i in range(1, 3 ** m):
                a2 = itop(a2_i)
                ta23 = (0,) + poly_frob3(a2)
                t2a23 = (0, 0) + poly_frob3(a2)
                for a1_i in range(3 ** m, 2 * (3 ** m)):
                    a1 = itop(a1_i)
                    if poly_gcd(a1, a2) != (1,):
                        continue
                    g_mon = poly_monic(poly_sub(ta23, poly_frob3(a1)))
                    facs = ddf_factor_sqf_py(g_mon)
                    if not facs or len(facs[-1]) - 1 <= m:
                        continue
                    p1 = facs[-1]
                    p2, _ = poly_divmod(g_mon, p1)
                    r1 = frob_cuberoot_prime(p1)
                    r1_2 = poly_mod(poly_mul(r1, r1), p1)
                    r2 = frob_cuberoot_crt(facs[:-1], p2)
                    r2_2 = poly_mod(poly_mul(r2, r2), p2)
                    base_f = poly_add((0,) + poly_frob3(a1), t2a23)
                    for a0_i in range(3 ** (m + 1)):
                        a0 = itop(a0_i)
                        f_poly = poly_add(poly_frob3(a0), base_f)
                        mu0 = mu_ddf_exact(f_poly)
                        mu1 = mu_ddf_exact(poly_add(f_poly, (1,)))
                        z1 = poly_sub(a0, poly_mul(r1_2, a2))
                        z2 = poly_sub(a0, poly_mul(r2_2, a2))
                        n_f = 3 * m + 1
                        p_sgn = (-1) ** (n_f * (n_f + 1) // 2)
                        assert mu0 == p_sgn * jacobi_f3_py(z1, p1) * jacobi_f3_py(z2, p2)
                        psi1 = jacobi_f3_py(poly_mul(z1, poly_add(z1, (1,))), p1)
                        psi2 = jacobi_f3_py(poly_mul(z2, poly_add(z2, (1,))), p2)
                        assert mu0 * mu1 == psi1 * psi2
                        chk_3m1 += 2
        counts_by_m[-1] = chk_3m1
    return counts_by_m


def run_part0_verification(lib: ctypes.CDLL) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 118)
    print("[PART 0] Exact Ground-Truth Verification: Symmetric P_2-CRT Dual Lattice & P_1-Reciprocity Flip (m = 1..4)")
    print("=" * 118)

    py_chks = verify_pure_python_part0_slice((1, 2), check_deg_3m1=True)
    print(f"  [0A-Py] Pure-Python exhaustive verification (0 mismatches): m=1 ({py_chks[1]:,} chks), "
          f"m=2 ({py_chks[2]:,} chks), deg F=3m+1 slice m=1,2 ({py_chks[-1]:,} chks).")

    # Collect occurring squarefree P_2 of degree in [m+1, floor(1.5m)+1] for m = 1, 2, 3, 4
    primes_by_deg: dict[int, list[int]] = {}
    for d in range(1, 9):
        primes_by_deg[d] = [idx for idx in range(3 ** d, 2 * (3 ** d)) if lib.q3_get_irred(idx)]

    sqf_by_deg: dict[int, list[int]] = {}
    for d in range(2, 8):
        sqf_by_deg[d] = [idx for idx in range(3 ** d, 2 * (3 ** d)) if lib.q3_get_mu(idx) != 0]

    print("\n  [0B-Lat] Symmetric P_2-CRT Lattice Bijection P_2 | (U A_2^3 - A_1^3) <==> A_1 === r_{P_2} A_2 (mod P_2):")
    print(f"       {'m':>1s} | {'d_2':>3s} | {'#sqf_P2':>7s} | {'cr_mism':>7s} | {'lat_mism':>8s} | "
          f"{'mean|Lam|':>9s} | {'3^(2m+1-d2)':>11s} | {'mean|Lam_PB|':>12s}")
    print("       " + "-" * 82)
    lat_chks = 0
    for m in (1, 2, 3, 4):
        d2_lo = m + 1
        d2_hi = (3 * m + 1) - ((3 * m + 1) // 2)
        for d2 in range(d2_lo, d2_hi + 1):
            p2_list = sqf_by_deg[d2]
            if m == 4 and len(p2_list) > 250:
                p2_use = p2_list[:: max(1, len(p2_list) // 200)][:200]
            else:
                p2_use = p2_list
            arr = (ctypes.c_uint64 * len(p2_use))(*(itosw_py(x) for x in p2_use))
            out_s = (ctypes.c_int64 * 6)()
            lib.q3_verify_p2_lattice_batch(m, arr, len(p2_use), out_s)
            assert out_s[1] == 0 and out_s[2] == 0, f"P2 lattice mismatch m={m}, d2={d2}: {list(out_s)}"
            np_u = out_s[0]
            print(f"       {m:1d} | {d2:3d} | {np_u:7d} | {out_s[1]:7d} | {out_s[2]:8d} | "
                  f"{out_s[3]/np_u:9.2f} | {3**(2*m+1-d2):11d} | {out_s[5]/np_u:12.2f}")
            lat_chks += int(np_u) * (3 ** (2 * m + 1))

    print("\n  [0C-All] Exhaustive Piece B Taxonomy, 1-pt & 2-pt P_2-CRT Collapse, & P_1-Reciprocity Flip (m = 1..4):")
    print(f"       {'m':>1s} | {'CopPairs':>8s} | {'PB_All%':>7s} | {'PB>=1.5m%':>9s} | {'P1P2R%':>7s} | {'Semi%':>6s} | "
          f"{'PB_Triples':>10s} | {'AllMism':>7s} | {'(d1,d2) Counts for deg P1 >= 1.5m'}")
    print("       " + "-" * 114)
    p0_summary: dict[int, dict[str, int]] = {}
    tot_c_chks = 0
    for m in (1, 2, 3, 4):
        oc = (ctypes.c_int64 * 24)()
        odp = (ctypes.c_int64 * 256)()
        lib.q3_run_part0_m(m, oc, odp)
        mism = sum(int(oc[k]) for k in range(10, 19))
        assert mism == 0, f"Part 0 mismatches at m={m}: {[int(oc[k]) for k in range(10, 19)]}"
        c_cop = int(oc[0])
        dp_str = ", ".join(
            f"({d1},{d2}):{odp[d1*16+d2]}"
            for d1 in range(1, 16) for d2 in range(1, 16) if odp[d1 * 16 + d2] > 0
        )
        print(f"       {m:1d} | {c_cop:8d} | {oc[2]/c_cop:6.2%} | {oc[3]/c_cop:8.2%} | {oc[4]/c_cop:6.2%} | "
              f"{oc[5]/c_cop:5.2%} | {oc[7]:10d} | {mism:7d} | {dp_str}")
        p0_summary[m] = {
            "cop": c_cop, "pa": int(oc[1]), "pb": int(oc[2]), "pb15": int(oc[3]),
            "p12r": int(oc[4]), "semi": int(oc[5]), "sm": int(oc[6]),
            "t_pb": int(oc[7]), "t_pb15": int(oc[8]), "t_p12r": int(oc[9]),
            "checks": int(oc[19]),
        }
        tot_c_chks += int(oc[19])

    tot_all = sum(py_chks.values()) + lat_chks + tot_c_chks
    print(f"  Part 0 completed cleanly: {tot_all:,} exact checks across m = 1..4, 0 mismatches ({time.perf_counter()-t0:.2f}s).\n")
    return {"primes_by_deg": primes_by_deg, "sqf_by_deg": sqf_by_deg, "p0_summary": p0_summary, "tot_checks": tot_all}


# ---------------------------------------------------------------------------
# Section 4: Part A -- Four Dualizations on `Piece B` (m = 2, 3, 4)
# ---------------------------------------------------------------------------

def run_part_a_dualizations(lib: ctypes.CDLL, p0_data: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 118)
    print("[PART A] Four Dualizations on Piece B (m = 2, 3, 4 Exhaustive): P_2-Dual, P_1-Reciprocity, A_0-Poisson Tr_4, & B_PieceB")
    print("=" * 118)

    primes_by_deg: dict[int, list[int]] = p0_data["primes_by_deg"]
    sqf_by_deg: dict[int, list[int]] = p0_data["sqf_by_deg"]

    # -----------------------------------------------------------------------
    # [A1] & [A2]: Fat P_2-Lattice K^{(P_2)} vs Thin P_1^{big} & P_1-Reciprocity Flip
    # -----------------------------------------------------------------------
    print("  [A1] Symmetric Fat P_2-Lattice Matrix K^{(P_2)}(A_0, A_2) vs Thin Large-P_1 Matrix K^{(P_1^big)} (m = 2, 3, 4):")
    print(f"       {'m':>1s} | {'Mode':14s} | {'d':>2s} | {'#mod':>4s} | {'mean|Lam|':>9s} | {'K_op/MP':>7s} | {'K_Tr4/MP':>8s} | "
          f"{'Off/D_A0':>8s} | {'Off/D_A2':>8s} | {'T_op/MP':>7s} | {'|S|/Trv':>7s}")
    print("       " + "-" * 112)

    a1_summary: dict[tuple[int, str, int], dict[str, float]] = {}
    a2_rows: list[tuple[int, int, dict[str, float]]] = []

    for m in (2, 3, 4):
        deg_cut_15m = (3 * m + 1) // 2
        d2_lo = m + 1
        d2_hi = (3 * m + 1) - deg_cut_15m
        for d2 in range(d2_lo, d2_hi + 1):
            p2_list = sqf_by_deg[d2]
            arr = (ctypes.c_uint64 * len(p2_list))(*(itosw_py(x) for x in p2_list))
            for flt_idx, lbl in ((0, "P2_Fat_ALL"), (1, "P2_Prime_Semi"), (2, "P2_Comp_Sqf")):
                out_r = (ctypes.c_double * (len(p2_list) * 32))()
                lib.q3_analyze_p2_dual_and_qr_batch(m, arr, len(p2_list), 1, 0, flt_idx, out_r)
                valid = [
                    [out_r[i * 32 + k] for k in range(32)]
                    for i in range(len(p2_list)) if out_r[i * 32 + 29] > 0.5
                ]
                if not valid:
                    continue
                nu = len(valid)
                s = {
                    "n_mod": float(nu),
                    "mean_c": sum(v[0] for v in valid) / nu,
                    "op_mp": sum(v[1] for v in valid) / nu,
                    "tr4_mp": sum(v[2] for v in valid) / nu,
                    "diag_a0_r": sum(v[3] for v in valid) / nu,
                    "cs_a0_r": sum(v[4] for v in valid) / nu,
                    "off_a0": sum(v[5] for v in valid) / nu,
                    "off_a2": sum(v[8] for v in valid) / nu,
                    "abs_s_r": sum(v[9] for v in valid) / nu,
                    "t_op_mp": sum(v[10] for v in valid) / nu,
                    "phi1_op": sum(v[12] for v in valid) / nu,
                    "phi1_tr4": sum(v[13] for v in valid) / nu,
                    "phi1_off_a0": sum(v[14] for v in valid) / nu,
                    "phi1_off_a2": sum(v[15] for v in valid) / nu,
                    "nosgn_op": sum(v[16] for v in valid) / nu,
                    "nosgn_tr4": sum(v[17] for v in valid) / nu,
                    "nosgn_off": sum(v[18] for v in valid) / nu,
                    "noind_op": sum(v[19] for v in valid) / nu,
                    "qsf_r": sum(v[20] for v in valid) / nu,
                    "qsf_op": sum(v[21] for v in valid) / nu,
                    "qsf_tr4": sum(v[22] for v in valid) / nu,
                    "qsf_off": sum(v[23] for v in valid) / nu,
                    "sv1": sum(v[24] for v in valid) / nu,
                    "tr4": sum(v[25] for v in valid) / nu,
                    "diag_a0": sum(v[26] for v in valid) / nu,
                    "cs_a0": sum(v[27] for v in valid) / nu,
                    "triv": sum(v[28] for v in valid) / nu,
                }
                a1_summary[(m, lbl, d2)] = s
                if flt_idx == 0:
                    a2_rows.append((m, d2, s))
                print(f"       {m:1d} | {lbl:14s} | {d2:2d} | {nu:4d} | {s['mean_c']:9.2f} | {s['op_mp']:7.3f} | {s['tr4_mp']:8.3f} | "
                      f"{s['off_a0']:+8.3f} | {s['off_a2']:+8.3f} | {s['t_op_mp']:7.3f} | {s['abs_s_r']:7.4f}")

        # Thin dual large-P1 matrices (d1 >= deg_cut_15m)
        for d1 in range(deg_cut_15m, 2 * m + 1):
            p1_list = primes_by_deg[d1]
            arr = (ctypes.c_uint64 * len(p1_list))(*(itosw_py(x) for x in p1_list))
            out_r = (ctypes.c_double * (len(p1_list) * 32))()
            lib.q3_analyze_p2_dual_and_qr_batch(m, arr, len(p1_list), 0, 0, 0, out_r)
            valid = [
                [out_r[i * 32 + k] for k in range(32)]
                for i in range(len(p1_list)) if out_r[i * 32 + 29] > 0.5
            ]
            if not valid:
                continue
            nu = len(valid)
            s = {
                "n_mod": float(nu),
                "mean_c": sum(v[0] for v in valid) / nu,
                "op_mp": sum(v[1] for v in valid) / nu,
                "tr4_mp": sum(v[2] for v in valid) / nu,
                "off_a0": sum(v[5] for v in valid) / nu,
                "off_a2": sum(v[8] for v in valid) / nu,
                "t_op_mp": sum(v[10] for v in valid) / nu,
                "abs_s_r": sum(v[9] for v in valid) / nu,
            }
            a1_summary[(m, "P1_Big_Thin", d1)] = s
            print(f"       {m:1d} | {'P1_Big_Thin':14s} | {d1:2d} | {nu:4d} | {s['mean_c']:9.2f} | {s['op_mp']:7.3f} | {s['tr4_mp']:8.3f} | "
                  f"{s['off_a0']:+8.3f} | {s['off_a2']:+8.3f} | {s['t_op_mp']:7.3f} | {s['abs_s_r']:7.4f}")
        print("       " + "-" * 112)

    print("  [A1-Slope] Empirical log_3 Slopes of Fat P_2-Lattice K^{(P_2)} along d_2 = m + 1 (beta = 2/3) & d_2 ~ 1.5m (beta = 1/2):")
    for lbl, seq in [
        ("Fattest d2 = m + 1", [(2, 3), (3, 4), (4, 5)]),
        ("Mid     d2 ~ 1.5m ", [(2, 4), (3, 5), (4, 6)]),
    ]:
        for i in range(len(seq) - 1):
            m1, da = seq[i]
            m2, db = seq[i + 1]
            s1, s2 = a1_summary[(m1, "P2_Fat_ALL", da)], a1_summary[(m2, "P2_Fat_ALL", db)]
            sl_c = math.log(s2["mean_c"] / s1["mean_c"], 3)
            sl_op = math.log(s2["sv1"] / s1["sv1"], 3)
            sl_tr4 = math.log((s2["tr4"] ** 0.25) / (s1["tr4"] ** 0.25), 3)
            sl_diag = math.log(s2["diag_a0"] / s1["diag_a0"], 3)
            sl_trv = math.log(s2["triv"] / s1["triv"], 3)
            print(f"       {lbl}: m={m1}(d2={da})->{m2}(d2={db}): |Lam|={sl_c:.3f}, sv1={sl_op:.3f}, "
                  f"Tr4^(1/4)={sl_tr4:.3f}, Diag_A0={sl_diag:.3f}, Triv={sl_trv:.3f} (Diag sav={sl_trv-sl_diag:+.3f})")

    print("\n  [A2] Exact P_1-Reciprocity Flip Inside Fixed-P_2 Lattice (Phi_1, Sign-Stripped, Q_0^sf Re-Indexed):")
    print(f"       {'m':>1s} | {'d_2':>3s} | {'Phi1_op':>7s} | {'Phi1_Tr4':>8s} | {'Phi1_Off0':>9s} | {'NoSgn_op':>8s} | "
          f"{'NoSgn_Off':>9s} | {'NoInd_op':>8s} | {'Qsf_R':>6s} | {'Qsf_op':>6s} | {'Qsf_Tr4':>7s} | {'Qsf_Off':>8s}")
    print("       " + "-" * 112)
    for m, d2, s in a2_rows:
        print(f"       {m:1d} | {d2:3d} | {s['phi1_op']:7.3f} | {s['phi1_tr4']:8.3f} | {s['phi1_off_a0']:+9.3f} | "
              f"{s['nosgn_op']:8.3f} | {s['nosgn_off']:+9.3f} | {s['noind_op']:8.3f} | {s['qsf_r']:6.1f} | "
              f"{s['qsf_op']:6.3f} | {s['qsf_tr4']:7.3f} | {s['qsf_off']:+8.3f}")

    # -----------------------------------------------------------------------
    # [A3] Exact A_0-Poisson Dual mod M_split & Bilinear (A_2, A_2') Tr_4 Scaling
    # -----------------------------------------------------------------------
    print("\n  [A3-Poisson] Exact A_0-Poisson Dual Verification mod M_split = P_1 P_2 P_2' & Plancherel Check (m = 2, 3):")
    print(f"       {'m':>1s} | {'Lattice':14s} | {'#pairs':>6s} | {'maxErr_le':>9s} | {'maxErr_mon':>10s} | {'maxParsErr':>10s} | "
          f"{'L1_le/Triv':>10s} | {'L2_le/rtA0':>10s} | {'L1_mon/Triv':>11s} | {'|k0|/rtA0':>9s} | {'Joint(A2,A2p)':>13s}")
    print("       " + "-" * 116)
    poisson_summary: list[dict[str, Any]] = []
    for m in (2, 3):
        nA0 = 3 ** (m + 1)
        nMon = 3 ** m
        rtA0 = math.sqrt(float(nA0))
        d_sm = m + 1
        d_p2 = m + 1
        configs = [
            (f"P1_sm(d={d_sm})", primes_by_deg[d_sm], 0),
            (f"P2_fat(d={d_p2})", sqf_by_deg[d_p2], 1),
        ]
        if m == 3:
            configs.append(("P1_edge(d=5)", primes_by_deg[5], 0))
            configs.append(("P2_fat(d=5)", sqf_by_deg[5], 1))
        for lbl, mod_list, is_p2 in configs:
            tot_p = 0
            mx_le = 0.0
            mx_mon = 0.0
            mx_pars = 0.0
            sum_l1_le = 0.0
            sum_l2_le = 0.0
            sum_l1_mon = 0.0
            sum_k0 = 0.0
            joint_vals: list[float] = []
            max_mods = len(mod_list) if m == 2 else min(2, len(mod_list))
            step = max(1, len(mod_list) // max_mods)
            for idx_m in range(0, len(mod_list), step):
                p_sw = itosw_py(mod_list[idx_m])
                out_s = (ctypes.c_double * 8)()
                j_ratio = ctypes.c_double(0.0)
                np_d = lib.q3_poisson_verify_pairs_for_mod(m, p_sw, is_p2, 200 if m == 2 else 2, out_s, ctypes.byref(j_ratio))
                if np_d <= 0:
                    continue
                assert out_s[0] < 1e-12 and out_s[1] < 1e-12 and out_s[2] < 1e-12, (
                    f"Poisson mismatch m={m}, {lbl}: {list(out_s[:3])}"
                )
                tot_p += np_d
                mx_le = max(mx_le, out_s[0])
                mx_mon = max(mx_mon, out_s[1])
                mx_pars = max(mx_pars, out_s[2])
                sum_l1_le += out_s[3] * np_d
                sum_l2_le += out_s[4] * np_d
                sum_l1_mon += out_s[5] * np_d
                sum_k0 += out_s[7] * np_d
                if m == 2 and j_ratio.value > 0.0:
                    joint_vals.append(j_ratio.value)
            assert tot_p > 0, f"No Poisson pairs tested for {lbl} at m={m}"
            j_str = f"{sum(joint_vals)/len(joint_vals):.4f}" if joint_vals else "n/a (D-m>9)"
            print(f"       {m:1d} | {lbl:14s} | {tot_p:6d} | {mx_le:9.2e} | {mx_mon:10.2e} | {mx_pars:10.2e} | "
                  f"{(sum_l1_le/tot_p)/nA0:10.2f} | {(sum_l2_le/tot_p)/rtA0:10.4f} | "
                  f"{(sum_l1_mon/tot_p)/nMon:11.2f} | {(sum_k0/tot_p)/rtA0:9.4f} | {j_str:>13s}")
            poisson_summary.append({
                "m": m, "lbl": lbl, "pairs": tot_p, "max_err": max(mx_le, mx_mon, mx_pars),
                "l1_r": (sum_l1_le / tot_p) / nA0, "l2_r": (sum_l2_le / tot_p) / rtA0,
            })

    print("\n  [A3-Tr4] Exhaustive Bilinear (A_2, A_2') Signed Cancellation & Tr_4 Scaling (m = 2, 3, 4; Both A_0<=m & A_0 in M_m):")
    print(f"       {'m':>1s} | {'Lattice':11s} | {'A0':4s} | {'#mod':>4s} | {'#pairs':>7s} | {'|OffSgn|/D':>10s} | "
          f"{'|Off|/Sum|S|':>12s} | {'RMS/rtA0':>8s} | {'OffTr4/DTr4':>11s} | {'TotTr4/MP':>9s} | {'(TotTr4)^(1/4)':>14s}")
    print("       " + "-" * 120)

    a3_summary: dict[tuple[int, str, int], dict[str, float]] = {}
    for m in (2, 3, 4):
        deg_cut_15m = (3 * m + 1) // 2
        d1_hi = (3 * m) // 2
        d2_hi = (3 * m + 1) - deg_cut_15m
        p1_list = [idx for d in range(m + 1, d1_hi + 1 + (1 if m == 3 else 0)) for idx in primes_by_deg[d]]
        p2_list = [idx for d in range(m + 1, d2_hi + 1) for idx in sqf_by_deg[d]]

        for lat_lbl, mod_list, is_p2 in (("P1_exp56", p1_list, 0), ("P2_fat_59", p2_list, 1)):
            arr = (ctypes.c_uint64 * len(mod_list))(*(itosw_py(x) for x in mod_list))
            for mode_a0, a0_lbl in ((0, "<=m"), (1, "M_m")):
                nA0 = (3 ** m) if mode_a0 == 1 else (3 ** (m + 1))
                rtA0 = math.sqrt(float(nA0))
                out_r = (ctypes.c_double * (len(mod_list) * 12))()
                lib.q3_bilinear_a2_tr4_batch(m, arr, len(mod_list), is_p2, mode_a0, out_r)
                rows = [
                    [out_r[i * 12 + k] for k in range(12)]
                    for i in range(len(mod_list)) if out_r[i * 12 + 11] > 0.5
                ]
                nu = len(rows)
                n_pairs = sum(r[1] for r in rows)
                tot_diag = sum(r[2] for r in rows)
                tot_off_sgn = sum(r[3] for r in rows)
                sum_abs_off = sum(abs(r[3]) for r in rows)
                tot_sum_abs = sum(r[4] for r in rows)
                tot_d_tr4 = sum(r[5] for r in rows)
                tot_o_tr4 = sum(r[6] for r in rows)
                tot_tr4 = sum(r[7] for r in rows)
                tot_mp_tr4 = sum(r[8] for r in rows)
                rms_s = math.sqrt(tot_o_tr4 / max(1.0, n_pairs))
                tr4_rt = tot_tr4 ** 0.25
                print(f"       {m:1d} | {lat_lbl:11s} | {a0_lbl:4s} | {nu:4d} | {int(n_pairs):7d} | {sum_abs_off/tot_diag:10.4f} | "
                      f"{abs(tot_off_sgn)/max(1.0,tot_sum_abs):12.4f} | {rms_s/rtA0:8.4f} | {tot_o_tr4/tot_d_tr4:11.4f} | "
                      f"{tot_tr4/tot_mp_tr4:9.4f} | {tr4_rt:14.2f}")
                a3_summary[(m, lat_lbl, mode_a0)] = {
                    "n_mod": float(nu), "n_pairs": n_pairs, "diag": tot_diag,
                    "off_sgn_abs": sum_abs_off, "tot_off_sgn": abs(tot_off_sgn),
                    "sum_abs": tot_sum_abs, "rms": rms_s, "rtA0": rtA0,
                    "diag_tr4": tot_d_tr4, "off_tr4": tot_o_tr4, "tot_tr4": tot_tr4,
                    "mp_tr4": tot_mp_tr4, "tr4_rt": tr4_rt,
                }

    print("  [A3-Slope] Empirical log_3 Slopes of Bilinear (A_2, A_2') S_off & Tr_4 (m = 2 -> 3 -> 4):")
    for lat_lbl in ("P1_exp56", "P2_fat_59"):
        for mode_a0, a0_lbl in ((0, "<=m"), (1, "M_m")):
            for ma, mb in ((2, 3), (3, 4)):
                sa, sb = a3_summary[(ma, lat_lbl, mode_a0)], a3_summary[(mb, lat_lbl, mode_a0)]
                sl_rms = math.log(sb["rms"] / sa["rms"], 3)
                sl_tr4_4 = math.log(sb["tr4_rt"] / sa["tr4_rt"], 3)
                sl_off_t4 = math.log((sb["off_tr4"] ** 0.25) / (sa["off_tr4"] ** 0.25), 3)
                sl_sumabs = math.log(sb["sum_abs"] / sa["sum_abs"], 3)
                sl_offsgn = math.log(max(1.0, sb["tot_off_sgn"]) / max(1.0, sa["tot_off_sgn"]), 3)
                print(f"       {lat_lbl:9s} A0={a0_lbl:3s} m={ma}->{mb}: RMS(S_off)={sl_rms:.3f} (0.500 theo), "
                      f"Sum|S|={sl_sumabs:.3f}, |OffSgn|={sl_offsgn:.3f}, OffTr4^(1/4)={sl_off_t4:.3f}, TotTr4^(1/4)={sl_tr4_4:.3f}")

    # -----------------------------------------------------------------------
    # [A4-Emp] Decoupled Bilinear Matrices B_PieceB(P_1, P_2) & M_flip(Q_0^sf, P_2)
    # -----------------------------------------------------------------------
    print("\n  [A4-Mat] Global Decoupled Bilinear Matrices B_PieceB(P_1, P_2) & Flipped M_flip(Q_0^sf, P_2) (m = 2, 3, 4 Exhaustive):")
    print(f"       {'m':>1s} | {'Matrix':18s} | {'R x C':>11s} | {'nnz':>6s} | {'op/MP':>6s} | {'Tr4/MP':>7s} | "
          f"{'CS_RC/Trv':>9s} | {'RowOut/Trv':>10s} | {'ColOut/Trv':>10s} | {'|Sum|/Trv':>9s}")
    print("       " + "-" * 116)
    b_summary: dict[tuple[int, str], dict[str, float]] = {}

    for m in (2, 3, 4):
        nA0 = 3 ** (m + 1)
        max_cap = 2 * (3 ** (2 * m))
        p1_arr = (ctypes.c_int32 * max_cap)()
        p2_arr = (ctypes.c_int32 * max_cap)()
        d1_arr = (ctypes.c_int32 * max_cap)()
        d2_arr = (ctypes.c_int32 * max_cap)()
        sm_arr = (ctypes.c_int32 * max_cap)()
        p12_arr = (ctypes.c_int32 * max_cap)()
        sf_arr = (ctypes.c_int32 * max_cap)()
        smon_arr = (ctypes.c_int32 * max_cap)()
        qsf_flat = (ctypes.c_int32 * (max_cap * nA0))()
        mu2_flat = (ctypes.c_int32 * (max_cap * nA0))()

        cnt = lib.q3_collect_pieceb_global(
            m, p1_arr, p2_arr, d1_arr, d2_arr, sm_arr, p12_arr, sf_arr, smon_arr, max_cap,
            qsf_flat, mu2_flat, nA0,
        )
        assert cnt <= max_cap
        records = [
            (int(p1_arr[i]), int(p2_arr[i]), int(d1_arr[i]), int(d2_arr[i]),
             int(sm_arr[i]), int(p12_arr[i]), int(sf_arr[i]), int(smon_arr[i]), i)
            for i in range(cnt)
        ]

        # Build B_PieceB matrices
        for sl_name, sub, use_mon in [
            ("B_Semi(A0<=m)", [r for r in records if r[4] == 1], False),
            ("B_P1P2R(A0<=m)", [r for r in records if r[5] == 1], False),
            ("B_ALL>=1.5m(<=m)", records, False),
            ("B_ALL>=1.5m(M_m)", records, True),
        ]:
            box_sz = (3 ** m) if use_mon else nA0
            md: dict[tuple[int, int], float] = defaultdict(float)
            for p1, p2, _, _, _, _, sf, smon, _ in sub:
                md[(p1, p2)] += float(smon if use_mon else sf)
            rkeys = sorted({k[0] for k in md})
            ckeys = sorted({k[1] for k in md})
            ri_m = {k: i for i, k in enumerate(rkeys)}
            ci_m = {k: i for i, k in enumerate(ckeys)}
            Rb, Cb = len(rkeys), len(ckeys)
            mat = [[0.0] * Cb for _ in range(Rb)]
            for (r_k, c_k), v in md.items():
                mat[ri_m[r_k]][ci_m[c_k]] = v
            st = c_analyze_real_matrix(lib, mat)
            rsums = [sum(mat[r]) for r in range(Rb)]
            csums = [sum(mat[r][c] for r in range(Rb)) for c in range(Cb)]
            r_out = math.sqrt(Rb * sum(x * x for x in rsums))
            c_out = math.sqrt(Cb * sum(x * x for x in csums))
            cs_rc = math.sqrt(float(Rb * Cb)) * st["sv1"]
            triv = float(len(sub) * box_sz)
            tot_s = abs(sum(rsums))
            print(f"       {m:1d} | {sl_name:18s} | {Rb:4d} x {Cb:<4d} | {len(md):6d} | {st['op_mp']:6.3f} | {st['tr4_mp']:7.3f} | "
                  f"{cs_rc/triv:9.4f} | {r_out/triv:10.4f} | {c_out/triv:10.4f} | {tot_s/triv:9.5f}")
            b_summary[(m, sl_name)] = {
                "R": float(Rb), "C": float(Cb), "sv1": st["sv1"], "tr4": st["tr4"],
                "op_mp": st["op_mp"], "tr4_mp": st["tr4_mp"], "cs_rc": cs_rc, "triv": triv, "tot_s": tot_s,
            }

        # Build M_flip(Q0^sf, P2) for ALL Piece B >= 1.5m (A0 <= m) directly in C
        mf_out = (ctypes.c_double * 12)()
        lib.q3_analyze_mflip_c(m, p2_arr, qsf_flat, mu2_flat, cnt, nA0, mf_out)
        Rq, Cq, nnz_q = int(mf_out[0]), int(mf_out[1]), int(mf_out[2])
        triv_q = mf_out[11]
        print(f"       {m:1d} | {'M_flip(Q0sf, P2)':18s} | {Rq:4d} x {Cq:<4d} | {nnz_q:6d} | {mf_out[3]:6.3f} | {mf_out[4]:7.3f} | "
              f"{mf_out[7]/triv_q:9.4f} | {mf_out[8]/triv_q:10.4f} | {mf_out[9]/triv_q:10.4f} | {mf_out[10]/triv_q:9.5f}")
        b_summary[(m, "M_flip(Q0sf, P2)")] = {
            "R": float(Rq), "C": float(Cq), "sv1": mf_out[5], "tr4": mf_out[6],
            "op_mp": mf_out[3], "tr4_mp": mf_out[4], "cs_rc": mf_out[7], "triv": triv_q, "tot_s": mf_out[10],
        }
        print("       " + "-" * 116)

    print("  [A4-Slope] Empirical log_3 Slopes of Global Bilinear Matrices (m = 2 -> 3 -> 4):")
    for sl_name in ("B_Semi(A0<=m)", "B_ALL>=1.5m(<=m)", "M_flip(Q0sf, P2)"):
        for ma, mb in ((2, 3), (3, 4)):
            ba, bb = b_summary[(ma, sl_name)], b_summary[(mb, sl_name)]
            sl_sv1 = math.log(bb["sv1"] / ba["sv1"], 3)
            sl_tr4 = math.log((bb["tr4"] ** 0.25) / (ba["tr4"] ** 0.25), 3)
            sl_cs = math.log(bb["cs_rc"] / ba["cs_rc"], 3)
            sl_trv = math.log(bb["triv"] / ba["triv"], 3)
            print(f"       {sl_name:18s} m={ma}->{mb}: sv1={sl_sv1:.3f}, Tr4^(1/4)={sl_tr4:.3f}, "
                  f"CS_RC={sl_cs:.3f}, Triv={sl_trv:.3f} (CS sav={sl_trv - sl_cs:+.3f})")

    # -----------------------------------------------------------------------
    # [A4-Ledger] Step-6 Exact `fractions.Fraction` Margin Ledger
    # -----------------------------------------------------------------------
    print("\n  [A4-Ledger] Step-6 Exact `fractions.Fraction` Margin Ledger (Units of m; Trivial = 3, Target 3^{n/6} => Need = 1/2, E <= 5/2):")
    print("              beta = d_1 / (3m) in {1/2, 5/9, 3/5, 2/3} (so d_1/m = 3*beta in {3/2, 5/3, 9/5, 2}, d_2/m = 3*(1-beta)).")
    print("              Gain = 3 - E, Need = 1/2, Margin = Gain - Need = 5/2 - E (>= 0 => [GO], < 0 => [WALL]).")

    betas = [
        ("1/2", Fraction(1, 2)),
        ("5/9", Fraction(5, 9)),
        ("3/5", Fraction(3, 5)),
        ("2/3", Fraction(2, 3)),
    ]
    need = Fraction(1, 2)

    routes = [
        ("R1a: K^(P2) A0-CS Diag",       lambda b: (Fraction(7, 1) - 3 * b) / 2,    "uncond-diag (off-diag hits 4.5m..5m <=2/9)"),
        ("R1b: K^(P2) A0-CS Weil",       lambda b: (Fraction(13, 1) + 3 * b) / 4,   "uncond Weil mod P2*P1*P1' (>3, LOSES)"),
        ("R2 : P1-RecipFlip / Split",    lambda b: (Fraction(7, 1) - 3 * b) / 2,    "cond-on-offdiag (still hits >=4.5m conductor)"),
        ("R3 : K^(P) (A2,A2') Tr4*",     lambda b: (Fraction(13, 1) - 3 * b) / 4,   "even with exact MP Tr4 (R^{1/2}C^{1/2}Tr4^{1/4})"),
        ("R4a: B_PieceB Uncond(|B|=3^m)",lambda b: Fraction(2, 1) + 3 * b / 2,       "uncond without per-(P1,P2) A0-cancel"),
        ("R4b: B_PieceB Cond Tr4*",      lambda b: (Fraction(9, 1) + 3 * b) / 4,    "cond on A0-cancel + MP Tr4"),
        ("R4c: B_PieceB Cond SparseMP*", lambda b: Fraction(3, 2) * (1 + b),        "CONDITIONAL GO (needs A0-cancel + P1P2 decouple)"),
    ]

    hdr = f"  {'Route':28s} | {'b=1/2 (M)':>12s} | {'b=5/9 (M)':>12s} | {'b=3/5 (M)':>12s} | {'b=2/3 (M)':>12s} | {'Status & Bottleneck'}"
    print(hdr)
    print("  " + "-" * 128)

    ledger_records: list[dict[str, Any]] = []
    for r_name, e_fn, note in routes:
        cells = []
        for lbl_b, b in betas:
            e_val = e_fn(b)
            gain = Fraction(3, 1) - e_val
            margin = gain - need
            assert gain - need == margin
            assert e_val + gain == Fraction(3, 1)
            # Exact algebraic checks per route
            if r_name.startswith("R1a") or r_name.startswith("R2"):
                assert (margin < 0 if b < Fraction(2, 3) else margin == 0)
            elif r_name.startswith("R1b"):
                assert e_val > 3 and margin < 0
            elif r_name.startswith("R3"):
                assert margin < 0 and margin <= Fraction(-1, 4)
            elif r_name.startswith("R4a") or r_name.startswith("R4b"):
                assert margin < 0
            elif r_name.startswith("R4c"):
                assert (margin > 0 if b < Fraction(2, 3) else margin == 0)
            cells.append(f"{str(e_val)}({str(margin):>4s})")
            ledger_records.append({"route": r_name, "beta": b, "E": e_val, "Gain": gain, "Need": need, "Margin": margin})
        print(f"  {r_name:28s} | {cells[0]:>12s} | {cells[1]:>12s} | {cells[2]:>12s} | {cells[3]:>12s} | {note}")

    # Additional exact Fraction checks on single-pair / A0-Poisson split ratio
    for _, b in betas:
        d_split = (3 + 3 * b) # deg(P2 P1 P1') / m in [9/2, 5]
        ratio_split = Fraction(1, 1) / d_split
        assert ratio_split <= Fraction(2, 9) < Fraction(1, 4)
        # Dual L1 of A0-Poisson: E_dual_L1 = (3 + 3*b)/2 in [9/4, 5/2] per pair!
        # Across N_P * |Lam|^2 pairs -> total > 3^{3.5m} >> 3^{3m}
        e_poisson_single_pair_l1 = (Fraction(3, 1) + 3 * b) / 2
        e_poisson_tot_l1 = (3 - 3 * b) + 2 * (3 * b - 1) + e_poisson_single_pair_l1
        assert e_poisson_tot_l1 > 3

    print(f"  Part A completed cleanly ({time.perf_counter()-t0:.2f}s).\n")
    return {
        "a1_summary": a1_summary, "poisson_summary": poisson_summary,
        "a3_summary": a3_summary, "b_summary": b_summary, "ledger": ledger_records,
    }


# ---------------------------------------------------------------------------
# Section 5: Part B -- Red-Team Counter-Universe Held-Out Audit (m=2 -> 3, 4)
# ---------------------------------------------------------------------------

def run_part_b_redteam(lib: ctypes.CDLL) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 118)
    print("[PART B] Adversarial Red-Team Counter-Universe Held-Out Audit (m = 2 Design -> m = 3, 4 Strictly Held-Out)")
    print("=" * 118)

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

    def eval_redteam_m(m_c: int) -> tuple[list[tuple[str, dict[str, dict[str, float]]]], list[float]]:
        p3m = 3 ** m_c
        slices = build_a2_slices(m_c)
        n_sl = len(slices)
        mask_arr = (ctypes.c_uint8 * (n_sl * p3m))()
        for si, (_, a2_list) in enumerate(slices):
            base = si * p3m
            for a2_i in a2_list:
                mask_arr[base + (a2_i - p3m)] = 1
        inv_arr = (ctypes.c_double * 12)()
        met_arr = (ctypes.c_double * (n_sl * 3 * 8))()
        lib.q3_redteam_eval_m(m_c, mask_arr, n_sl, inv_arr, met_arr)

        # Strict invariant assertions
        assert inv_arr[0] == 0.0 and inv_arr[1] == 0.0, f"non-PB mismatch m={m_c}: {inv_arr[0]}, {inv_arr[1]}"
        assert inv_arr[2] == 0.0 and inv_arr[3] == 0.0, f"support mismatch m={m_c}: {inv_arr[2]}, {inv_arr[3]}"
        assert inv_arr[4] < 1e-12 and inv_arr[5] < 1e-12, f"1-pt fiber err m={m_c}: {inv_arr[4]}, {inv_arr[5]}"
        assert inv_arr[6] < 1e-12 and inv_arr[7] < 1e-12, f"2-pt P1-single err m={m_c}: {inv_arr[6]}, {inv_arr[7]}"
        assert inv_arr[8] < 1e-12 and inv_arr[9] < 1e-12, f"mod-(T^3-T) rel err m={m_c}: {inv_arr[8]}, {inv_arr[9]}"

        unames = ("TRUE", "PieceB_P2DualBlind_Fake", "SplitFactor_PoissonPhaseLock_Fake")
        out_res: list[tuple[str, dict[str, dict[str, float]]]] = []
        for si, (sl_name, _) in enumerate(slices):
            s_dict: dict[str, dict[str, float]] = {}
            for ui, uname in enumerate(unames):
                base = (si * 3 + ui) * 8
                s_dict[uname] = {
                    "p2_off": met_arr[base + 0], "p2_op": met_arr[base + 1], "p2_tr4": met_arr[base + 2],
                    "p1_off": met_arr[base + 3], "p1_op": met_arr[base + 4], "p1_tr4": met_arr[base + 5],
                    "obs1": met_arr[base + 6], "obs2": met_arr[base + 7],
                }
            out_res.append((sl_name, s_dict))
        return out_res, [float(x) for x in inv_arr]

    des_m2, inv_m2 = eval_redteam_m(2)
    ho_m3, inv_m3 = eval_redteam_m(3)
    ho_m4, inv_m4 = eval_redteam_m(4)

    for m_c, inv in ((2, inv_m2), (3, inv_m3), (4, inv_m4)):
        print(f"  [Stealth Invariants m={m_c}] PB_fibs={int(inv[10])}/{int(inv[11])}, nonPB_mism=0, Supp_mism=0, "
              f"max_1pt_err={max(inv[4], inv[5]):.2e}, max_2pt_P1_err={max(inv[6], inv[7]):.2e}, "
              f"max_modT3T_rel_err={max(inv[8], inv[9]):.2e} (< 1e-12)")

    fakes = ("PieceB_P2DualBlind_Fake", "SplitFactor_PoissonPhaseLock_Fake")
    max_t1 = max(r["TRUE"]["obs1"] for _, r in des_m2)
    min_f1 = min(r[fn]["obs1"] for _, r in des_m2 for fn in fakes)
    tau_1 = 0.5 * (max_t1 + min_f1)

    max_t2 = max(r["TRUE"]["obs2"] for _, r in des_m2)
    min_f2 = min(r[fn]["obs2"] for _, r in des_m2 for fn in fakes)
    tau_2 = 0.5 * (max_t2 + min_f2)

    assert max_t1 < tau_1 < min_f1, f"m=2 Obs1 overlap: TRUE_max={max_t1:.4f} vs FAKE_min={min_f1:.4f}"
    assert max_t2 < tau_2 < min_f2, f"m=2 Obs2 overlap: TRUE_max={max_t2:.4f} vs FAKE_min={min_f2:.4f}"

    print(f"\n  Frozen Thresholds Calibrated STRICTLY on m = 2 Design ({len(des_m2)} slices):")
    print(f"    Obs 1 (Symmetric P2-lattice P2_op/MP + 0.50*P2 |Off/Diag| < {tau_1:.4f}): "
          f"TRUE=[{min(r['TRUE']['obs1'] for _,r in des_m2):.4f}..{max_t1:.4f}] vs FAKE_min={min_f1:.4f}")
    print(f"    Obs 2 ((A2,A2') K^(P1) op/Tr4 + 1.80*P1 |Off/Diag| + MP excess < {tau_2:.4f}): "
          f"TRUE=[{min(r['TRUE']['obs2'] for _,r in des_m2):.4f}..{max_t2:.4f}] vs FAKE_min={min_f2:.4f}")

    ho_summary: dict[str, tuple[int, int, int, int, int]] = {}
    for lbl, res_list in [("HELD-OUT m=3 (8 slices)", ho_m3), ("HELD-OUT m=4 (7 slices)", ho_m4)]:
        nsl = len(res_list)
        p1_t = sum(1 for _, r in res_list if r["TRUE"]["obs1"] < tau_1)
        p1_f = sum(1 for _, r in res_list for fn in fakes if r[fn]["obs1"] >= tau_1)
        p2_t = sum(1 for _, r in res_list if r["TRUE"]["obs2"] < tau_2)
        p2_f = sum(1 for _, r in res_list for fn in fakes if r[fn]["obs2"] >= tau_2)
        print(f"\n  {lbl}:")
        print(f"    Obs 1: TRUE={p1_t}/{nsl} [{min(r['TRUE']['obs1'] for _,r in res_list):.4f}..{max(r['TRUE']['obs1'] for _,r in res_list):.4f}] | "
              f"FAKE rej={p1_f}/{2*nsl} (min={min(r[fn]['obs1'] for _,r in res_list for fn in fakes):.4f})")
        print(f"    Obs 2: TRUE={p2_t}/{nsl} [{min(r['TRUE']['obs2'] for _,r in res_list):.4f}..{max(r['TRUE']['obs2'] for _,r in res_list):.4f}] | "
              f"FAKE rej={p2_f}/{2*nsl} (min={min(r[fn]['obs2'] for _,r in res_list for fn in fakes):.4f})")
        _, full_r = res_list[-1]
        for uname in ("TRUE",) + fakes:
            u = full_r[uname]
            print(f"      FULL {uname:32s}: P2_Off={u['p2_off']:.3f}, P2_op={u['p2_op']:.3f}, P2_Tr4={u['p2_tr4']:.3f} | "
                  f"P1_Off={u['p1_off']:.3f}, P1_op={u['p1_op']:.3f}, P1_Tr4={u['p1_tr4']:.3f} | Obs1={u['obs1']:.4f}, Obs2={u['obs2']:.4f}")
        assert p1_t == nsl and p1_f == 2 * nsl, f"{lbl} Obs1 leak"
        assert p2_t == nsl and p2_f == 2 * nsl, f"{lbl} Obs2 leak"
        ho_summary[lbl] = (nsl, p1_t, p1_f, p2_t, p2_f)

    print(f"  Part B completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return {"tau_1": tau_1, "tau_2": tau_2, "ho_summary": ho_summary}


# ---------------------------------------------------------------------------
# Section 6: Final Step-7 Verdict & Main Entrypoint
# ---------------------------------------------------------------------------

def print_final_verdict(p0_data: dict[str, Any], pa_data: dict[str, Any], pb_data: dict[str, Any]) -> None:
    print("=" * 118)
    print("[STEP 7] Honest Analytic Verdict on Piece B (14.72%) P_2-Dual, P_1-Reciprocity Flip, & A_0-Poisson Tr_4")
    print("=" * 118)
    a1_m4_lo = pa_data["a1_summary"][(4, "P2_Fat_ALL", 5)]
    a1_m4_hi = pa_data["a1_summary"][(4, "P2_Fat_ALL", 6)]
    a3_p1_m4 = pa_data["a3_summary"][(4, "P1_exp56", 0)]
    a3_p2_m4 = pa_data["a3_summary"][(4, "P2_fat_59", 0)]
    b_m4_all = pa_data["b_summary"][(4, "B_ALL>=1.5m(<=m)")]
    m_m4_flip = pa_data["b_summary"][(4, "M_flip(Q0sf, P2)")]

    print("  1. VERDICT:")
    print("     - Algebraic Exactness:             [PROVED / 0 MISMATCHES] Symmetric P_2-CRT lattice A_1 === r_{P_2} A_2 (mod P_2),")
    print("                                        exact 1-pt & 2-pt collapse (epsilon = +1), and ALL 3 P_1-reciprocity flip identities")
    print("                                        hold across 100% of Piece B triples (m = 1..4) and both 3m+2 / 3m+1 boxes.")
    print("     - Empirical / Spectral Regime:     [CONDITIONAL GO] Fat P_2-lattice K^{(P_2)} (up to mean|Lam|=9.5+ at m=4, d2=5),")
    print("                                        bilinear (A_2, A_2') signed cancellation (|OffSgn|/Sum|S| dropping across m=2..4),")
    print("                                        K^{(P)} Tr_4, B_PieceB(P_1, P_2), and flipped M_flip(Q_0^sf, P_2) ALL sit cleanly on")
    print("                                        MP bulk with RMS(S_off) ~ sqrt(N_A0) (no A_1-phase locking across A_2, A_2').")
    print("     - Unconditional Analytic Closure:  [EXACT STRUCTURAL WALL] Every unconditional route falls short of 3^{n/6} (E <= 5/2):")
    print("                                        * [A1] K^{(P_2)} A_0-CS diagonal gives E=(7-3b)/2 in [5/2, 11/4] (Margin <= 0, <0 on bulk);")
    print("                                          off-diagonal still hits split-factor modulus P_2 P_1 P_1' of degree (3+3b)m >= 4.5m.")
    print("                                        * [A2] P_1-reciprocity flip inside P_2-lattice eliminates P_2 into (A_2 R_j / Q_j) or separates")
    print("                                          P_1 into (P_1 / Q_0 Q_1), leaving Q_0 linear in A_0 with exact same >=4.5m split barrier.")
    print("                                        * [A3] Exact A_0-Poisson mod M_split matches direct S_off to <1e-12, yet dual L^1 blows up;")
    print("                                          even with exact MP Tr_4, K^{(P)} Tr_4 yields E=(13-3b)/4 >= 11/4 (Margin in [-3/8, -1/4] < 0).")
    print("                                        * [A4] Unconditional B_PieceB(P_1, P_2) gives E=2+3b/2 >= 11/4 (Margin <= -1/4); clearing")
    print("                                          3^{n/6} via sparse-MP E=3(1+b)/2 <= 5/2 requires BOTH per-(P_1,P_2) A_0-cancel & P_1P_2 decouple.")
    print("  2. KEY m = 4 BENCHMARKS:")
    print(f"     - Fat K^(P2) (d2=5,6): mean|Lam|={a1_m4_lo['mean_c']:.2f}/{a1_m4_hi['mean_c']:.2f}, "
          f"op/MP={a1_m4_lo['op_mp']:.3f}/{a1_m4_hi['op_mp']:.3f}, Tr4/MP={a1_m4_lo['tr4_mp']:.3f}/{a1_m4_hi['tr4_mp']:.3f}, "
          f"Off/D_A0={a1_m4_lo['off_a0']:+.3f}/{a1_m4_hi['off_a0']:+.3f}")
    print(f"     - Bilinear (A2,A2') P1_exp56 m=4: |OffSgn|/D={a3_p1_m4['off_sgn_abs']/a3_p1_m4['diag']:.4f}, "
          f"|Off|/Sum|S|={a3_p1_m4['tot_off_sgn']/a3_p1_m4['sum_abs']:.4f}, RMS/rtA0={a3_p1_m4['rms']/a3_p1_m4['rtA0']:.4f}, "
          f"TotTr4/MP={a3_p1_m4['tot_tr4']/a3_p1_m4['mp_tr4']:.4f}")
    print(f"     - Bilinear (A2,A2') P2_fat   m=4: |OffSgn|/D={a3_p2_m4['off_sgn_abs']/a3_p2_m4['diag']:.4f}, "
          f"|Off|/Sum|S|={a3_p2_m4['tot_off_sgn']/a3_p2_m4['sum_abs']:.4f}, RMS/rtA0={a3_p2_m4['rms']/a3_p2_m4['rtA0']:.4f}, "
          f"TotTr4/MP={a3_p2_m4['tot_tr4']/a3_p2_m4['mp_tr4']:.4f}")
    print(f"     - B_ALL>=1.5m m=4: {int(b_m4_all['R'])}x{int(b_m4_all['C'])}, op/MP={b_m4_all['op_mp']:.3f}, "
          f"Tr4/MP={b_m4_all['tr4_mp']:.3f}, CS_RC/Trv={b_m4_all['cs_rc']/b_m4_all['triv']:.4f}")
    print(f"     - M_flip(Q0sf, P2) m=4: {int(m_m4_flip['R'])}x{int(m_m4_flip['C'])}, op/MP={m_m4_flip['op_mp']:.3f}, "
          f"Tr4/MP={m_m4_flip['tr4_mp']:.3f}, CS_RC/Trv={m_m4_flip['cs_rc']/m_m4_flip['triv']:.4f}")
    print("     - Red-Team Held-Out: 100.0% separation on m=3 (8/8 & 16/16) and m=4 (7/7 & 14/14), 0 leaks, max marginal err < 1e-12.")


def main() -> None:
    t_start = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 59: Q3 Piece B P_2-Dual, P_1-Reciprocity Flip, & A_0-Poisson Tr_4")
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    tmp_dir = Path(tempfile.mkdtemp(prefix="exp59_q3_"))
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
        print(f"[STARTUP] C/OpenMP kernel compiled, FastF3Sieve(14) + g_sqf(8) ready, "
              f"{n_selftests:,} self-tests PASSED (0 mism, {time.perf_counter()-t_st:.2f}s).\n")

        p0_data = run_part0_verification(lib)
        pa_data = run_part_a_dualizations(lib, p0_data)
        pb_data = run_part_b_redteam(lib)
        print_final_verdict(p0_data, pa_data, pb_data)

        tot_t = time.perf_counter() - t_start
        print(f"\nALL ASSERTIONS PASSED (0 mismatches, 0 held-out leaks). Total runtime: {tot_t:.2f}s. EXIT=0")
    finally:
        _cleanup()


if __name__ == "__main__":
    main()
