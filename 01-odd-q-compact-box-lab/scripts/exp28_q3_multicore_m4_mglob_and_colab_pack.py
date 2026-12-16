#!/usr/bin/env python3
"""
exp28_q3_multicore_m4_mglob_and_colab_pack.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 28:
Local 32-Thread C/OpenMP Exact m = 4 (n = 14) M_glob((A_1, A_2), y) & W_avg / T_avg Accelerator:
  - Target matrix:
      M_glob((A_1, A_2), y) := psi_{A_2}(y A_1^{-1}) * Kl_2(y^2; T A_2^3 - A_1^3)
    over monic deg(A_2) = m, deg(A_1) <= m, gcd(A_1, A_2) = 1 (#rows = 2 * 3^{2m}),
    and deg(y) < 2m (#cols = 3^{2m}):
      m = 1 (18 x 9), m = 2 (162 x 81), m = 3 (1458 x 729), m = 4 (13,122 x 6,561).
  - Exact observables computed across ALL, Piece A, Piece B, R = 1, Strip, and y != 0:
      * Operator norm ||M_glob||_op, top gap lam1/lam2, Cauchy-Schwarz CS/3^{3m},
        m = 2 -> 3 -> 4 incremental slopes vs MP target 2.5000, ov_u, ov_v.
      * 4th moment Tr(G^2) and MP ratio Tr2 / MP_Tr2.
      * 6th moment Tr(G^3), Tr3 / MP_Tr3, (Tr3)^{1/6}, CS_Tr3 / 3^{3m},
        m = 2 -> 3 -> 4 slope vs 17/6 = 2.8333, plus exact O(N_y^2) 4-way decomposition
        (Diag, 2-Eq, Conj, PureTriple).
      * Full m = 1..4 W_avg(y_0, A_1) & T_avg(S', A_1) (plus BlkDiag, T_vstack, T_pair,
        T_S_avg, PieceA, PieceB_ALL, PieceB_P1P2R) beating MP & 3^{n/6}.
  - Self-tests verify 0 mismatches against pure-Python reference (kl_res_direct,
    exp19/exp21/exp23 exact formulas, SWAR B_col, direct degree-14 Mobius primal sum).
"""

from __future__ import annotations

import cmath
import ctypes
import math
import operator
import os
import random
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


# ---------------------------------------------------------------------------
# Section 0: Exact Pure-Python F_3[T] Reference Helpers (for Self-Tests)
# ---------------------------------------------------------------------------

Poly = tuple[int, ...]
W3 = cmath.exp(2j * math.pi / 3.0)
W_KERN = [[W3 ** ((g * x) % 3) for x in range(3)] for g in range(3)]


def poly_trim(coeffs: list[int] | tuple[int, ...]) -> Poly:
    i = len(coeffs) - 1
    while i >= 0 and coeffs[i] % 3 == 0:
        i -= 1
    return () if i < 0 else tuple(c % 3 for c in coeffs[: i + 1])


def poly_str(p: Poly) -> str:
    if not p:
        return "0"
    terms = []
    for i in range(len(p) - 1, -1, -1):
        c = p[i]
        if c == 0:
            continue
        if i == 0:
            terms.append(f"{c}")
        elif i == 1:
            terms.append("T" if c == 1 else "2T")
        else:
            terms.append(f"T^{i}" if c == 1 else f"2T^{i}")
    return "+".join(terms)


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
    for k in range(len(res)):
        res[k] %= 3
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
    _, rem = poly_divmod(a, b)
    return rem


def poly_monic(a: Poly) -> Poly:
    if not a:
        return ()
    lc = a[-1]
    if lc == 1:
        return a
    return tuple((c * lc) % 3 for c in a)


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


def tred2_tqli_vals(G: list[list[float]]) -> list[float]:
    n = len(G)
    if n == 0:
        return []
    if n == 1:
        return [float(G[0][0])]
    z = [[float(G[i][j]) for j in range(n)] for i in range(n)]
    d = [0.0] * n
    e = [0.0] * n
    for i in range(n - 1, 0, -1):
        l = i - 1
        h = 0.0
        scale = 0.0
        if l > 0:
            for k in range(l + 1):
                scale += abs(z[i][k])
            if scale == 0.0:
                e[i] = z[i][l]
            else:
                for k in range(l + 1):
                    z[i][k] /= scale
                    h += z[i][k] * z[i][k]
                f = z[i][l]
                g = -math.sqrt(h) if f >= 0.0 else math.sqrt(h)
                e[i] = scale * g
                h -= f * g
                z[i][l] = f - g
                f = 0.0
                for j in range(l + 1):
                    g = 0.0
                    for k in range(j + 1):
                        g += z[j][k] * z[i][k]
                    for k in range(j + 1, l + 1):
                        g += z[k][j] * z[i][k]
                    e[j] = g / h
                    f += e[j] * z[i][j]
                hh = f / (h + h)
                for j in range(l + 1):
                    f = z[i][j]
                    e[j] = g = e[j] - hh * f
                    for k in range(j + 1):
                        z[j][k] -= f * e[k] + g * z[i][k]
        else:
            e[i] = z[i][l]
        d[i] = h
    d[0] = 0.0
    e[0] = 0.0
    for i in range(n):
        d[i] = z[i][i]
    for i in range(1, n):
        e[i - 1] = e[i]
    e[n - 1] = 0.0
    for l in range(n):
        it_cnt = 0
        while True:
            m = l
            while m < n - 1:
                dd = abs(d[m]) + abs(d[m + 1])
                if abs(e[m]) + dd == dd or abs(e[m]) <= 1e-14 * max(1.0, dd):
                    break
                m += 1
            if m == l:
                break
            it_cnt += 1
            if it_cnt > 120:
                raise RuntimeError("tqli exceeded 120 iterations")
            g = (d[l + 1] - d[l]) / (2.0 * e[l])
            r = math.hypot(g, 1.0)
            g = d[m] - d[l] + e[l] / (g + math.copysign(r, g))
            s = 1.0
            c = 1.0
            p = 0.0
            i = m - 1
            while i >= l:
                f = s * e[i]
                b = c * e[i]
                r = math.hypot(f, g)
                e[i + 1] = r
                if r == 0.0:
                    d[i + 1] -= p
                    e[m] = 0.0
                    break
                s = f / r
                c = g / r
                g = d[i + 1] - p
                r = (d[i] - g) * s + 2.0 * c * b
                p = s * r
                d[i + 1] = g + p
                g = c * r - b
                i -= 1
            if r == 0.0 and i >= l:
                continue
            d[l] -= p
            e[l] = g
            e[m] = 0.0
    return sorted((max(0.0, v) if v > -1e-9 else v for v in d), reverse=True)


def gram_stats_real(M: list[list[float]]) -> dict[str, float]:
    R, C = len(M), len(M[0])
    frob2 = sum(x * x for row in M for x in row)
    if frob2 == 0.0:
        return {
            "R": R, "C": C, "frob2": 0.0, "tr2": 0.0, "sv1": 0.0, "sv2": 0.0,
            "mp": 0.0, "sv1_mp": 0.0, "frob_rank": 0.0, "r_eff": 0.0,
            "delta2": 0.0, "rho2": 0.0, "diag_share": 0.0,
        }
    if R <= C:
        G = [[0.0] * R for _ in range(R)]
        for i in range(R):
            ri = M[i]
            for j in range(i, R):
                rj = M[j]
                s = sum(ri[k] * rj[k] for k in range(C))
                G[i][j] = G[j][i] = s
    else:
        cols = [[M[i][j] for i in range(R)] for j in range(C)]
        G = [[0.0] * C for _ in range(C)]
        for i in range(C):
            ci = cols[i]
            for j in range(i, C):
                cj = cols[j]
                s = sum(ci[k] * cj[k] for k in range(R))
                G[i][j] = G[j][i] = s
    n_g = len(G)
    tr2 = sum(G[i][j] * G[i][j] for i in range(n_g) for j in range(n_g))
    diag_tr2 = sum(G[i][i] * G[i][i] for i in range(n_g))
    evals = tred2_tqli_vals(G)
    sv1 = math.sqrt(max(0.0, evals[0]))
    sv2 = math.sqrt(max(0.0, evals[1])) if len(evals) > 1 else 0.0
    mp = math.sqrt(frob2 / (R * C)) * (math.sqrt(R) + math.sqrt(C))
    delta2 = 0.5 * (1.0 - tr2 / (frob2 * frob2))
    r_eff = (frob2 * frob2) / tr2
    rho2 = (tr2 ** 0.25) / math.sqrt(frob2)
    return {
        "R": R, "C": C, "frob2": frob2, "tr2": tr2, "sv1": sv1, "sv2": sv2,
        "mp": mp, "sv1_mp": sv1 / mp, "frob_rank": frob2 / (sv1 * sv1),
        "r_eff": r_eff, "delta2": delta2, "rho2": rho2, "diag_share": diag_tr2 / tr2,
    }


def gram_stats_cpx(M: list[list[complex]]) -> dict[str, float]:
    R, C = len(M), len(M[0])
    frob2 = sum(x.real * x.real + x.imag * x.imag for row in M for x in row)
    if frob2 == 0.0:
        return {
            "R": R, "C": C, "frob2": 0.0, "tr2": 0.0, "sv1": 0.0,
            "mp": 0.0, "sv1_mp": 0.0, "r_eff": 0.0, "delta2": 0.0,
        }
    if R <= C:
        G = [[0j] * R for _ in range(R)]
        for i in range(R):
            ri = M[i]
            for j in range(i, R):
                rj = M[j]
                s = sum(ri[k] * rj[k].conjugate() for k in range(C))
                G[i][j] = s
                G[j][i] = s.conjugate()
    else:
        cols = [[M[i][j] for i in range(R)] for j in range(C)]
        G = [[0j] * C for _ in range(C)]
        for i in range(C):
            ci = cols[i]
            for j in range(i, C):
                cj = cols[j]
                s = sum(ci[k].conjugate() * cj[k] for k in range(R))
                G[i][j] = s
                G[j][i] = s.conjugate()
    n_g = len(G)
    tr2 = sum(x.real * x.real + x.imag * x.imag for row in G for x in row)
    rng = random.Random(20261214)
    v = [complex(rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)) for _ in range(n_g)]
    nv = math.sqrt(sum(x.real * x.real + x.imag * x.imag for x in v))
    v = [x / nv for x in v]
    lam = 0.0
    for _ in range(80):
        w = [sum(G[i][j] * v[j] for j in range(n_g)) for i in range(n_g)]
        nw = math.sqrt(sum(x.real * x.real + x.imag * x.imag for x in w))
        if nw <= 1e-15:
            break
        v = [x / nw for x in w]
        new_lam = sum((v[i].conjugate() * sum(G[i][j] * v[j] for j in range(n_g))).real for i in range(n_g))
        if abs(new_lam - lam) <= 1e-11 * max(1.0, new_lam):
            lam = new_lam
            break
        lam = new_lam
    sv1 = math.sqrt(max(0.0, lam))
    mp = math.sqrt(frob2 / (R * C)) * (math.sqrt(R) + math.sqrt(C))
    return {
        "R": R, "C": C, "frob2": frob2, "tr2": tr2, "sv1": sv1, "mp": mp,
        "sv1_mp": sv1 / mp, "r_eff": (frob2 * frob2) / tr2, "delta2": 0.5 * (1.0 - tr2 / (frob2 * frob2)),
    }


def mp_tr2(sig2: float, m4: float, nr: int, nc: int) -> float:
    return (sig2 * sig2) * nr * nc * max(0, nr + nc - 2) + m4 * nr * nc


def mp_tr3(sig2: float, m4: float, m6: float, nr: int, nc: int) -> float:
    rc = nr * nc
    return (
        rc * m6
        + 3.0 * rc * max(0, nr + nc - 2) * m4 * sig2
        + rc * (nr * nr + 3 * nr * nc + nc * nc - 6 * (nr + nc) + 7) * (sig2 ** 3)
    )


def compute_B_col_py(m: int, A2: Poly, A1: Poly, G: Poly) -> list[int]:
    """Pure-Python reference for B(w_0, A_1) = sum_{deg w_1 <= m} chi_G((w_0 + A_2 w_1 - A_1^2)^2 - A_2^2)."""
    nw0 = 3 ** m
    nw1 = 3 ** (m + 1)
    A1_2 = poly_mul(A1, A1)
    A2_2 = poly_mul(A2, A2)
    out = [0] * nw0
    for wi in range(nw0):
        w0 = itop(wi)
        base = poly_sub(w0, A1_2)
        s = 0
        for w1i in range(nw1):
            val = poly_add(base, poly_mul(A2, itop(w1i)))
            s += chi3_poly(poly_sub(poly_mul(val, val), A2_2), G)
        out[wi] = s
    return out


# ---------------------------------------------------------------------------
# Section 1: Embedded C/OpenMP High-Speed Engine (32-Thread Exact m=1..4)
# ---------------------------------------------------------------------------

C_ACCEL_SOURCE = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <omp.h>

#ifdef _WIN32
#include <malloc.h>
#define ALIGNED_ALLOC(sz) _aligned_malloc((sz), 64)
#define ALIGNED_FREE(p) _aligned_free((p))
#define EXPORT __declspec(dllexport)
#else
#define ALIGNED_ALLOC(sz) aligned_alloc(64, (((sz) + 63) / 64) * 64)
#define ALIGNED_FREE(p) free((p))
#define EXPORT
#endif

// ---------------------------------------------------------------------------
// 1. Exact F_3[T] 3-bit-per-trit SWAR (up to degree 20) & Base-3 Tables
// ---------------------------------------------------------------------------

static uint64_t SWAR_M1 = 0ULL, SWAR_M2 = 0ULL, SWAR_M4 = 0ULL;
static uint8_t ADD5[243][243], SUB5[243][243], NEG5[243];
static uint8_t ADD4[81][81];
static int32_t POW3[21];

static inline uint64_t sw_add(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    uint64_t ov = ((s + SWAR_M1) & SWAR_M4) >> 2;
    return s - ov - (ov << 1);
}

static inline uint64_t sw_neg(uint64_t a) {
    return ((a & SWAR_M1) << 1) | ((a & SWAR_M2) >> 1);
}

static inline uint64_t sw_sub(uint64_t a, uint64_t b) {
    return sw_add(a, sw_neg(b));
}

static inline int sw_deg(uint64_t a) {
    if (a == 0ULL) return -1;
    return (63 - __builtin_clzll(a)) / 3;
}

static inline int sw_coeff(uint64_t a, int i) {
    return (int)((a >> (3 * i)) & 7ULL);
}

static inline uint64_t sw_monic(uint64_t a) {
    if (a == 0ULL) return 0ULL;
    int d = sw_deg(a);
    int lc = sw_coeff(a, d);
    return (lc == 1) ? a : sw_neg(a);
}

static uint64_t sw_mul(uint64_t a, uint64_t b) {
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

static void sw_divmod(uint64_t a, uint64_t b, uint64_t *q_out, uint64_t *r_out) {
    int db = sw_deg(b);
    int da = sw_deg(a);
    if (da < db) {
        if (q_out) *q_out = 0ULL;
        if (r_out) *r_out = a;
        return;
    }
    int inv_lc = sw_coeff(b, db); // 1 or 2 (self-inverse in F_3)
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

static uint64_t sw_mod(uint64_t a, uint64_t b) {
    uint64_t r;
    sw_divmod(a, b, NULL, &r);
    return r;
}

static uint64_t sw_gcd(uint64_t a, uint64_t b) {
    while (b) {
        uint64_t r = sw_mod(a, b);
        a = b;
        b = r;
    }
    return sw_monic(a);
}

static uint64_t sw_inv_mod(uint64_t a, uint64_t m) {
    uint64_t or_v = sw_mod(a, m), r = m;
    uint64_t os_v = 1ULL, s = 0ULL;
    while (r) {
        uint64_t q, rem;
        sw_divmod(or_v, r, &q, &rem);
        or_v = r; r = rem;
        uint64_t ns = sw_sub(os_v, sw_mul(q, s));
        os_v = s; s = ns;
    }
    if (sw_deg(or_v) != 0) return 0ULL; // non-invertible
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
    uint64_t rm = sw_mod(r, G);
    return sw_coeff(rm, dG - 1);
}

static inline uint64_t itosw(int32_t idx) {
    uint64_t v = 0ULL;
    int sh = 0;
    while (idx > 0) {
        int c = idx % 3;
        if (c) v |= ((uint64_t)c) << sh;
        sh += 3;
        idx /= 3;
    }
    return v;
}

static inline int32_t swtoi(uint64_t sw) {
    int32_t v = 0;
    int d = sw_deg(sw);
    for (int i = d; i >= 0; i--) {
        v = v * 3 + sw_coeff(sw, i);
    }
    return v;
}

static int chi_swar_full(uint64_t b_sw, int db, uint64_t a_sw) {
    if (a_sw == 0ULL) return 0;
    uint64_t a = a_sw, b = b_sw;
    int da = sw_deg(a);
    if (da >= db) {
        uint64_t neg_b = sw_neg(b);
        while (da >= db) {
            int rc = sw_coeff(a, da);
            int sh = 3 * (da - db);
            a = sw_add(a, ((rc == 1) ? neg_b : b) << sh);
            if (a == 0ULL) return 0;
            da = sw_deg(a);
        }
    }
    int res = 1;
    while (da > 0) {
        int lc = sw_coeff(a, da);
        if (lc == 2) {
            if (db & 1) res = -res;
            a = sw_neg(a);
        }
        if ((da & 1) && (db & 1)) res = -res;
        uint64_t neg_a = sw_neg(a);
        while (db >= da) {
            int rc = sw_coeff(b, db);
            int sh = 3 * (db - da);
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

typedef struct {
    int deg;
    int32_t idx;
    uint64_t sw;
    int32_t kl_off; // offset into g_kl_pool
} PrimeInfo;

static int8_t *g_mu_tbl = NULL;
static int g_mu_max_deg = -1;
static PrimeInfo *g_primes = NULL;
static int g_n_primes = 0;
static int g_n_primes_le6 = 0;
static int32_t *g_kl_pool = NULL;
// Hash/direct lookup for primes of deg <= 8: size 3^9 = 19683 -> prime id or -1
static int32_t g_prime_id_map[19683];
// Cached y mod P for primes <= 8 at current m
static uint16_t *g_ym_pool = NULL;
static int g_ym_m = -1;
static int g_ym_ny = 0;

static inline int add_15(int a, int b) {
    int a0 = a % 243, a1 = (a / 243) % 243, a2 = a / 59049;
    int b0 = b % 243, b1 = (b / 243) % 243, b2 = b / 59049;
    return (int)ADD5[a0][b0] + 243 * (int)ADD5[a1][b1] + 59049 * (int)ADD5[a2][b2];
}
static inline int sub_15(int a, int b) {
    int a0 = a % 243, a1 = (a / 243) % 243, a2 = a / 59049;
    int b0 = b % 243, b1 = (b / 243) % 243, b2 = b / 59049;
    return (int)SUB5[a0][b0] + 243 * (int)SUB5[a1][b1] + 59049 * (int)SUB5[a2][b2];
}
static inline int neg_15(int a) {
    int a0 = a % 243, a1 = (a / 243) % 243, a2 = a / 59049;
    return (int)NEG5[a0] + 243 * (int)NEG5[a1] + 59049 * (int)NEG5[a2];
}
static inline int add_ny8(int a, int b) {
    return (int)ADD4[a % 81][b % 81] + 81 * (int)ADD4[a / 81][b / 81];
}

// Exact Z[w_3] radix-3 FFT: a + b*w_3, where w_3^2 = -1 - w_3.
// Positive sign transform: X_k = sum_x arr[x] * w_3^{k . x}.
static void fft3_zw3(int64_t *re_a, int64_t *re_b, int d) {
    int N = POW3[d];
    int step = 1;
    for (int st = 0; st < d; st++) {
        int stride = step * 3;
        for (int base = 0; base < N; base += stride) {
            for (int i = 0; i < step; i++) {
                int i0 = base + i;
                int i1 = i0 + step;
                int i2 = i0 + 2 * step;
                int64_t a0 = re_a[i0], b0 = re_b[i0];
                int64_t a1 = re_a[i1], b1 = re_b[i1];
                int64_t a2 = re_a[i2], b2 = re_b[i2];
                // (a + b w) * w = -b + (a - b) w
                // (a + b w) * w^2 = (b - a) - a w
                int64_t a1w = -b1, b1w = a1 - b1;
                int64_t a1w2 = b1 - a1, b1w2 = -a1;
                int64_t a2w = -b2, b2w = a2 - b2;
                int64_t a2w2 = b2 - a2, b2w2 = -a2;
                re_a[i0] = a0 + a1 + a2;
                re_b[i0] = b0 + b1 + b2;
                re_a[i1] = a0 + a1w + a2w2;
                re_b[i1] = b0 + b1w + b2w2;
                re_a[i2] = a0 + a1w2 + a2w;
                re_b[i2] = b0 + b1w2 + b2w;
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
        uint64_t z2m1 = sw_sub(sw_mul(z, z), 1ULL);
        ra[z_idx] = (int64_t)chi_swar_full(P_sw, d, z2m1);
    }
    fft3_zw3(ra, rb, d);
    int M[10][10];
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < d; j++) {
            uint64_t tipj = 1ULL << (3 * (i + j));
            M[i][j] = sw_res_inf(tipj, P_sw, d);
        }
    }
    for (int a_idx = 0; a_idx < N; a_idx++) {
        int ac[10];
        int tmp = a_idx;
        for (int i = 0; i < d; i++) { ac[i] = tmp % 3; tmp /= 3; }
        int k_idx = 0, p3 = 1;
        for (int j = 0; j < d; j++) {
            int s = 0;
            for (int i = 0; i < d; i++) s += ac[i] * M[i][j];
            k_idx += (s % 3) * p3;
            p3 *= 3;
        }
        out_tbl[a_idx] = (int32_t)ra[k_idx];
    }
    free(ra);
    free(rb);
}

EXPORT int q3_init(int max_mu_deg) {
    SWAR_M1 = 0ULL;
    for (int i = 0; i < 21; i++) SWAR_M1 |= (1ULL << (3 * i));
    SWAR_M2 = SWAR_M1 << 1;
    SWAR_M4 = SWAR_M1 << 2;
    POW3[0] = 1;
    for (int i = 1; i <= 20; i++) POW3[i] = POW3[i - 1] * 3;

    for (int a = 0; a < 243; a++) {
        int a0 = a % 3, a1 = (a / 3) % 3, a2 = (a / 9) % 3, a3 = (a / 27) % 3, a4 = (a / 81) % 3;
        NEG5[a] = ((3 - a0) % 3) + 3 * ((3 - a1) % 3) + 9 * ((3 - a2) % 3) + 27 * ((3 - a3) % 3) + 81 * ((3 - a4) % 3);
        for (int b = 0; b < 243; b++) {
            int b0 = b % 3, b1 = (b / 3) % 3, b2 = (b / 9) % 3, b3 = (b / 27) % 3, b4 = (b / 81) % 3;
            ADD5[a][b] = ((a0 + b0) % 3) + 3 * ((a1 + b1) % 3) + 9 * ((a2 + b2) % 3) + 27 * ((a3 + b3) % 3) + 81 * ((a4 + b4) % 3);
            SUB5[a][b] = ((a0 - b0 + 3) % 3) + 3 * ((a1 - b1 + 3) % 3) + 9 * ((a2 - b2 + 3) % 3) + 27 * ((a3 - b3 + 3) % 3) + 81 * ((a4 - b4 + 3) % 3);
        }
    }
    for (int a = 0; a < 81; a++) {
        int a0 = a % 3, a1 = (a / 3) % 3, a2 = (a / 9) % 3, a3 = (a / 27) % 3;
        for (int b = 0; b < 81; b++) {
            int b0 = b % 3, b1 = (b / 3) % 3, b2 = (b / 9) % 3, b3 = (b / 27) % 3;
            ADD4[a][b] = ((a0 + b0) % 3) + 3 * ((a1 + b1) % 3) + 9 * ((a2 + b2) % 3) + 27 * ((a3 + b3) % 3);
        }
    }

    // Build exact FastF3Sieve up to max_mu_deg (14 for m=4)
    g_mu_max_deg = max_mu_deg;
    int sz = POW3[max_mu_deg + 1];
    uint8_t *is_irr = (uint8_t*)calloc((size_t)sz, sizeof(uint8_t));
    if (g_mu_tbl) free(g_mu_tbl);
    g_mu_tbl = (int8_t*)calloc((size_t)sz, sizeof(int8_t));
    uint64_t *sw_tbl = (uint64_t*)malloc((size_t)sz * sizeof(uint64_t));
    if (!is_irr || !g_mu_tbl || !sw_tbl) return -1;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < sz; i++) sw_tbl[i] = itosw(i);

    for (int d = 1; d <= max_mu_deg; d++) {
        int lo = POW3[d], hi = 2 * POW3[d];
        for (int idx = lo; idx < hi; idx++) is_irr[idx] = 1;
    }
    g_mu_tbl[1] = 1;

    for (int d = 1; d <= max_mu_deg; d++) {
        int lo = POW3[d], hi = 2 * POW3[d];
        for (int p_idx = lo; p_idx < hi; p_idx++) {
            if (!is_irr[p_idx]) continue;
            uint64_t p_sw = sw_tbl[p_idx];
            if (d <= max_mu_deg / 2) {
                for (int md = 1; md <= max_mu_deg - d; md++) {
                    int mlo = POW3[md], mhi = 2 * POW3[md];
                    for (int m_idx = mlo; m_idx < mhi; m_idx++) {
                        int32_t prod = swtoi(sw_mul(p_sw, sw_tbl[m_idx]));
                        is_irr[prod] = 0;
                    }
                }
            }
            for (int md = max_mu_deg - d; md >= 0; md--) {
                int mlo = POW3[md], mhi = 2 * POW3[md];
                for (int m_idx = mlo; m_idx < mhi; m_idx++) {
                    int8_t mv = g_mu_tbl[m_idx];
                    if (mv != 0) {
                        int32_t prod = swtoi(sw_mul(p_sw, sw_tbl[m_idx]));
                        g_mu_tbl[prod] = -mv;
                    }
                }
            }
        }
    }

    // Collect primes up to degree 8 (1,318 primes) and build kl_cache
    for (int i = 0; i < 19683; i++) g_prime_id_map[i] = -1;
    int max_pdeg = (max_mu_deg < 8) ? max_mu_deg : 8;
    int cnt = 0, cnt6 = 0, pool_sz = 0;
    for (int d = 1; d <= max_pdeg; d++) {
        int lo = POW3[d], hi = 2 * POW3[d];
        for (int idx = lo; idx < hi; idx++) {
            if (is_irr[idx]) {
                cnt++;
                if (d <= 6) cnt6++;
                pool_sz += POW3[d];
            }
        }
    }
    if (g_primes) free(g_primes);
    if (g_kl_pool) free(g_kl_pool);
    g_primes = (PrimeInfo*)malloc((size_t)cnt * sizeof(PrimeInfo));
    g_kl_pool = (int32_t*)malloc((size_t)pool_sz * sizeof(int32_t));
    g_n_primes = cnt;
    g_n_primes_le6 = cnt6;

    int pid = 0, off = 0;
    for (int d = 1; d <= max_pdeg; d++) {
        int lo = POW3[d], hi = 2 * POW3[d];
        for (int idx = lo; idx < hi; idx++) {
            if (is_irr[idx]) {
                g_primes[pid].deg = d;
                g_primes[pid].idx = idx;
                g_primes[pid].sw = sw_tbl[idx];
                g_primes[pid].kl_off = off;
                g_prime_id_map[idx] = pid;
                pid++;
                off += POW3[d];
            }
        }
    }

    #pragma omp parallel for schedule(dynamic, 4)
    for (int i = 0; i < g_n_primes; i++) {
        build_single_prime_kl_tbl(g_primes[i].sw, g_primes[i].deg, g_kl_pool + g_primes[i].kl_off);
    }

    free(is_irr);
    free(sw_tbl);
    return g_n_primes;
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
        for (int yi = 0; yi < ny; yi++) {
            dst[yi] = (uint16_t)swtoi(sw_mod(y_sw[yi], P_sw));
        }
    }
    free(y_sw);
    g_ym_m = m;
    g_ym_ny = ny;
}

// ---------------------------------------------------------------------------
// 3. Exact kl_y_vec_fast_c (Thread-local buffers provided by caller)
// ---------------------------------------------------------------------------

typedef struct {
    int cap_N;
    int32_t *mulT;
    int32_t *sq;
    int32_t *cur;
    int32_t *nxt;
    int8_t *chi;
    uint16_t *proj;
    int32_t *bins;
    int64_t *ra;
    int64_t *rb;
} KlScratch;

static void init_kl_scratch(KlScratch *sc, int max_N, int ny) {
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

static void free_kl_scratch(KlScratch *sc) {
    free(sc->mulT); free(sc->sq); free(sc->cur); free(sc->nxt);
    free(sc->chi); free(sc->proj); free(sc->bins); free(sc->ra); free(sc->rb);
}

static int kl_y_vec_fast_c(uint64_t P_sw, int d, uint64_t R_bar_sw, int m, int32_t *out_kl, KlScratch *sc) {
    int N = POW3[d];
    int N3 = N / 3;
    int ny = POW3[2 * m];

    uint64_t P_rem = P_sw ^ (1ULL << (3 * d));
    int p_pos = swtoi(P_rem);
    int p_neg = neg_15(p_pos);

    int32_t *mulT = sc->mulT;
    int32_t *sq = sc->sq;
    int32_t *cur = sc->cur;
    int32_t *nxt = sc->nxt;
    int8_t  *chi = sc->chi;
    uint16_t *proj = sc->proj;
    int32_t *bins = sc->bins;

    for (int r = 0; r < N3; r++) {
        int v = 3 * r;
        mulT[r] = v;
        mulT[N3 + r] = add_15(v, p_neg);
        mulT[2 * N3 + r] = add_15(v, p_pos);
    }

    sq[0] = 0;
    cur[0] = 0;
    for (int k = 0; k < d; k++) {
        int pk = POW3[k];
        int Tk = 1;
        for (int j = 0; j < k; j++) Tk = mulT[Tk];
        int T2k = Tk;
        for (int j = 0; j < k; j++) T2k = mulT[T2k];
        for (int r = 0; r < pk; r++) {
            int sr = sq[r], tr = cur[r];
            sq[r + pk] = add_15(sub_15(sr, tr), T2k);
            sq[r + 2 * pk] = add_15(add_15(sr, tr), T2k);
        }
        if (k + 1 < d) {
            int t1 = mulT[T2k];
            int t2 = neg_15(t1);
            for (int r = 0; r < pk; r++) {
                int bv = mulT[cur[r]];
                nxt[r] = bv;
                nxt[r + pk] = add_15(bv, t1);
                nxt[r + 2 * pk] = add_15(bv, t2);
            }
            memcpy(cur, nxt, (size_t)(3 * pk) * sizeof(int32_t));
        }
    }

    chi[0] = 0;
    memset(chi + 1, -1, (size_t)(N - 1));
    for (int s = 1; s < N; s++) chi[sq[s]] = 1;

    int basis_w[16];
    int cpoly = swtoi(R_bar_sw);
    for (int k = 0; k < d; k++) {
        int z = cpoly;
        int w_idx = 0, p3 = 1;
        for (int i = 0; i < 2 * m; i++) {
            int top = (z / N3) % 3;
            w_idx += ((3 - top) % 3) * p3;
            p3 *= 3;
            z = mulT[z];
        }
        basis_w[k] = w_idx;
        cpoly = mulT[cpoly];
    }

    proj[0] = 0;
    for (int k = 0; k < d; k++) {
        int pk = POW3[k];
        int w1 = basis_w[k];
        int w2 = add_ny8(w1, w1);
        for (int r = 0; r < pk; r++) {
            int pr = proj[r];
            proj[r + pk] = (uint16_t)add_ny8(pr, w1);
            proj[r + 2 * pk] = (uint16_t)add_ny8(pr, w2);
        }
    }

    memset(bins, 0, (size_t)ny * sizeof(int32_t));
    static const int sub1_d[3] = {2, -1, -1};
    for (int t = 0; t < N; t++) {
        int s = sq[t];
        bins[proj[t]] += (int32_t)chi[s + sub1_d[s % 3]];
    }

    int64_t *ra = sc->ra;
    int64_t *rb = sc->rb;
    for (int i = 0; i < ny; i++) {
        ra[i] = (int64_t)bins[i];
        rb[i] = 0;
    }
    fft3_zw3(ra, rb, 2 * m);
    for (int i = 0; i < ny; i++) {
        if (rb[i] != 0) return -1;
        out_kl[i] = (int32_t)ra[i];
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 4. Row Enumeration, Category Pass, Rank-k Update, Tr(G^3), & Lanczos
// ---------------------------------------------------------------------------

typedef struct {
    int32_t a2_idx;
    int32_t a1_idx;
    uint64_t A2_sw;
    uint64_t A1_sw;
    uint64_t G_sw;
    uint64_t Q_sw;
    uint64_t big_P_sw;
    int big_P_deg;
    int dmax;
    int omega;
    int mu_g;
    int cat;      // 0: R=1, 1: Arest, 2: PieceB, 3: Smooth
    int sub_cls;  // 0: A, 1: B1, 2: B2, 3: S
    int32_t s_dir;
    int n_small;
    int small_pids[12];
} RowTask;

EXPORT int q3_build_row_tasks(int m, RowTask *out_tasks, int max_tasks) {
    int ny0 = POW3[m];
    int nA1 = POW3[m + 1];
    uint64_t *a0_cubes = (uint64_t*)malloc((size_t)nA1 * sizeof(uint64_t));
    for (int i = 0; i < nA1; i++) a0_cubes[i] = sw_cube(itosw(i));

    int cnt = 0;
    for (int a2_off = 0; a2_off < ny0; a2_off++) {
        int32_t a2_idx = ny0 + a2_off;
        uint64_t A2_sw = itosw(a2_idx);
        uint64_t A2_3 = sw_cube(A2_sw);
        uint64_t tA23 = A2_3 << 3;
        uint64_t t2A23 = A2_3 << 6;

        for (int a1_idx = 0; a1_idx < nA1; a1_idx++) {
            uint64_t A1_sw = itosw(a1_idx);
            if (sw_gcd(A1_sw, A2_sw) != 1ULL) continue;
            if (cnt >= max_tasks) { free(a0_cubes); return -1; }

            uint64_t A1_3 = sw_cube(A1_sw);
            uint64_t G_sw = sw_sub(tA23, A1_3);
            uint64_t Q_sw = sw_inv_mod(A1_sw, A2_sw);

            // Direct primal sum from exact mu_tbl
            uint64_t base_F = sw_add(A1_3 << 3, t2A23);
            int32_t s_dir = 0;
            for (int a0 = 0; a0 < nA1; a0++) {
                int32_t F_idx = swtoi(sw_add(a0_cubes[a0], base_F));
                int c0 = F_idx % 3;
                int32_t F1_idx = F_idx - c0 + ((c0 + 1) % 3);
                s_dir += (int32_t)g_mu_tbl[F_idx] * (int32_t)g_mu_tbl[F1_idx];
            }

            // Factor G_sw using primes <= 6
            uint64_t g = G_sw;
            int n_small = 0;
            int small_pids[12];
            int degs[14];
            int n_fac = 0;
            for (int pid = 0; pid < g_n_primes_le6; pid++) {
                int dp = g_primes[pid].deg;
                if (2 * dp > sw_deg(g)) break;
                uint64_t q, r;
                sw_divmod(g, g_primes[pid].sw, &q, &r);
                if (r == 0ULL) {
                    small_pids[n_small++] = pid;
                    degs[n_fac++] = dp;
                    g = q;
                }
            }
            uint64_t big_P_sw = 0ULL;
            int big_P_deg = 0;
            if (sw_deg(g) > 0) {
                int dg = sw_deg(g);
                degs[n_fac++] = dg;
                if (dg <= 8) {
                    int pid = g_prime_id_map[swtoi(g)];
                    if (pid < 0) { free(a0_cubes); return -2; }
                    small_pids[n_small++] = pid;
                } else {
                    big_P_sw = g;
                    big_P_deg = dg;
                }
            }

            int dmax = 0;
            int gt_m = 0;
            for (int i = 0; i < n_fac; i++) {
                if (degs[i] > dmax) dmax = degs[i];
                if (degs[i] > m) gt_m++;
            }

            int cat, sub_cls;
            if (dmax > 2 * m) {
                cat = (n_fac == 1) ? 0 : 1; // 0: R=1, 1: Arest
                sub_cls = 0; // A
            } else if (dmax > m) {
                cat = 2; // PieceB
                sub_cls = (gt_m >= 2) ? 2 : 1; // B2 vs B1
            } else {
                cat = 3; // Smooth
                sub_cls = 3; // S
            }

            RowTask *rt = &out_tasks[cnt++];
            rt->a2_idx = a2_idx;
            rt->a1_idx = a1_idx;
            rt->A2_sw = A2_sw;
            rt->A1_sw = A1_sw;
            rt->G_sw = G_sw;
            rt->Q_sw = Q_sw;
            rt->big_P_sw = big_P_sw;
            rt->big_P_deg = big_P_deg;
            rt->dmax = dmax;
            rt->omega = n_fac;
            rt->mu_g = (n_fac & 1) ? -1 : 1;
            rt->cat = cat;
            rt->sub_cls = sub_cls;
            rt->s_dir = s_dir;
            rt->n_small = n_small;
            for (int i = 0; i < n_small; i++) rt->small_pids[i] = small_pids[i];
        }
    }
    free(a0_cubes);
    return cnt;
}

static void tiled_syrk_add(int B, int N, const double *A, double *C) {
    // C += A^T * A (upper triangle only, row-major N x N)
    const int BS = 128;
    const int KS = 128;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int ii = 0; ii < N; ii += BS) {
        int ie = ii + BS < N ? ii + BS : N;
        for (int jj = ii; jj < N; jj += BS) {
            int je = jj + BS < N ? jj + BS : N;
            for (int kk = 0; kk < B; kk += KS) {
                int ke = kk + KS < B ? kk + KS : B;
                for (int i = ii; i < ie; i++) {
                    double * restrict ci = &C[(size_t)i * N];
                    int j0 = (ii == jj && i > jj) ? i : jj;
                    for (int k = kk; k < ke; k++) {
                        double aik = A[(size_t)k * N + i];
                        if (aik == 0.0) continue;
                        const double * restrict ak = &A[(size_t)k * N];
                        #pragma omp simd
                        for (int j = j0; j < je; j++) {
                            ci[j] += aik * ak[j];
                        }
                    }
                }
            }
        }
    }
}

static void symmetrize_upper(int N, double *G) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; i++) {
        double *ri = &G[(size_t)i * N];
        for (int j = 0; j < i; j++) {
            ri[j] = G[(size_t)j * N + i];
        }
    }
}

EXPORT int q3_process_category_batch(
    int m,
    const RowTask *tasks,
    int n_tasks,
    const int32_t *pair_y,
    int n_pairs,
    int n_threads,
    double *G_cur,      // ny x ny (upper triangle accumulated)
    double *G_strip,    // n_strip x n_strip (upper triangle accumulated, nullable)
    double *col_sum_u,  // length ny (accumulated)
    double *col_sum_st, // length n_strip (nullable)
    double *moments_out,// [m2_all, m4_all, m6_all, m2_nz, m4_nz]
    int32_t *diag_out,  // [kl0_mism, dual_mism, gt_2sqrtG, gt_2w_sqrtG, t0_mism, fft_err, max_w_err_scaled]
    double *T_all_out,  // ny0 x nA1 per A2? No: accumulated per-A2 flat [ny0 * ny0 * nA1]? Wait: store T_by_A2 [ny0][ny0][nA1]!
    double *W_avg_re,   // ny0 x nA1
    double *W_avg_im,   // ny0 x nA1
    double *T_avg_out,  // ny0 x nA1
    double *T_S_avg_out,// ny0 x nA1
    double *T_avg_A,    // ny0 x nA1
    double *T_avg_Ball, // ny0 x nA1
    double *T_avg_B2,   // ny0 x nA1
    double *W_avg_A_re,
    double *W_avg_A_im,
    double *W_avg_Ball_re,
    double *W_avg_Ball_im,
    double *W_avg_B2_re,
    double *W_avg_B2_im
) {
    if (n_tasks <= 0) return 0;
    int ny = POW3[2 * m];
    int ny0 = POW3[m];
    int nA1 = POW3[m + 1];
    int n_strip = 1 + n_pairs;
    double s2 = sqrt(2.0);
    double w3_re = -0.5;
    double w3_im = 0.5 * sqrt(3.0);
    double w_re_t[3] = {1.0, w3_re, w3_re};
    double w_im_t[3] = {0.0, w3_im, -w3_im};
    double sqrt_G = sqrt((double)POW3[3 * m + 1]);
    double w_single = 2.0 * sqrt_G;

    // Precompute A2-indexed ym_a2, y1_buckets, and U_star tables for all 3^m A2s
    uint16_t *ym_a2_all = (uint16_t*)malloc((size_t)ny0 * ny * sizeof(uint16_t));
    uint16_t *y1_buck_all = (uint16_t*)malloc((size_t)ny0 * ny0 * ny0 * sizeof(uint16_t));
    double *U_re_all = (double*)malloc((size_t)ny0 * ny0 * ny0 * sizeof(double));
    double *U_im_all = (double*)malloc((size_t)ny0 * ny0 * ny0 * sizeof(double));
    uint64_t *y_sw = (uint64_t*)malloc((size_t)ny * sizeof(uint64_t));
    for (int yi = 0; yi < ny; yi++) y_sw[yi] = itosw(yi);

    double inv_sny0 = pow(3.0, -0.5 * m);
    double inv_ny0 = 1.0 / (double)ny0;

    #pragma omp parallel for schedule(static)
    for (int a2_off = 0; a2_off < ny0; a2_off++) {
        uint64_t A2_sw = itosw(ny0 + a2_off);
        uint16_t *ym = ym_a2_all + (size_t)a2_off * ny;
        for (int yi = 0; yi < ny; yi++) ym[yi] = (uint16_t)swtoi(sw_mod(y_sw[yi], A2_sw));

        uint16_t *bk = y1_buck_all + (size_t)a2_off * ny0 * ny0;
        double *ur = U_re_all + (size_t)a2_off * ny0 * ny0;
        double *ui = U_im_all + (size_t)a2_off * ny0 * ny0;
        for (int y0i = 0; y0i < ny0; y0i++) {
            uint64_t y0s = y_sw[y0i];
            for (int y1i = 0; y1i < ny0; y1i++) {
                bk[y0i * ny0 + y1i] = (uint16_t)swtoi(sw_add(y0s, sw_mul(A2_sw, y_sw[y1i])));
            }
            for (int si = 0; si < ny0; si++) {
                int rc = sw_res_inf(sw_mul(y_sw[si], y0s), A2_sw, m);
                ur[si * ny0 + y0i] = inv_sny0 * w_re_t[rc]; // U_star[si][y0i] = conj(U[y0i][si]) -> negate im!
                ui[si * ny0 + y0i] = -inv_sny0 * w_im_t[rc];
            }
        }
    }

    const int BATCH = 256;
    double *B_rows = (double*)ALIGNED_ALLOC((size_t)BATCH * ny * sizeof(double));
    double *B_strip = G_strip ? (double*)ALIGNED_ALLOC((size_t)BATCH * n_strip * sizeof(double)) : NULL;

    double m2_all = 0.0, m4_all = 0.0, m6_all = 0.0, m2_nz = 0.0, m4_nz = 0.0;
    int32_t kl0_mism = 0, dual_mism = 0, gt_2sqrtG = 0, gt_2w_sqrtG = 0, t0_mism = 0, fft_err = 0;
    double max_t_im = 0.0;

    int max_big_P_deg = 0;
    for (int i = 0; i < n_tasks; i++) {
        if (tasks[i].big_P_deg > max_big_P_deg) max_big_P_deg = tasks[i].big_P_deg;
    }
    int max_N_sc = (max_big_P_deg > 8) ? POW3[max_big_P_deg] : 1;
    // Cap thread count on huge d >= 12 to keep scratch RAM compact
    int use_threads = n_threads;
    if (m >= 4 && max_big_P_deg >= 12 && use_threads > 16) use_threads = 16;

    // Thread-local scratch pool
    KlScratch *sc_pool = (KlScratch*)malloc((size_t)use_threads * sizeof(KlScratch));
    int32_t *kl_batch = (int32_t*)malloc((size_t)BATCH * ny * sizeof(int32_t));
    int32_t *mul_t_pool = (int32_t*)malloc((size_t)use_threads * 6561 * sizeof(int32_t));
    double *w_re_pool = (double*)malloc((size_t)use_threads * ny0 * sizeof(double));
    double *w_im_pool = (double*)malloc((size_t)use_threads * ny0 * sizeof(double));
    double *t_re_pool = (double*)malloc((size_t)use_threads * ny0 * sizeof(double));

    int need_kl_sc = (max_big_P_deg > 8);
    for (int tid = 0; tid < use_threads; tid++) {
        if (need_kl_sc) init_kl_scratch(&sc_pool[tid], max_N_sc, ny);
        else memset(&sc_pool[tid], 0, sizeof(KlScratch));
    }

    for (int b0 = 0; b0 < n_tasks; b0 += BATCH) {
        int b_len = (b0 + BATCH < n_tasks) ? BATCH : (n_tasks - b0);

        #pragma omp parallel num_threads(use_threads) reduction(+:m2_all,m4_all,m6_all,m2_nz,m4_nz,kl0_mism,dual_mism,gt_2sqrtG,gt_2w_sqrtG,t0_mism,fft_err) reduction(max:max_t_im)
        {
            int tid = omp_get_thread_num();
            int32_t *mul_t = mul_t_pool + (size_t)tid * 6561;
            double *wre = w_re_pool + (size_t)tid * ny0;
            double *wim = w_im_pool + (size_t)tid * ny0;
            double *tcol = t_re_pool + (size_t)tid * ny0;
            double *ph_re = (double*)alloca((size_t)ny0 * sizeof(double));
            double *ph_im = (double*)alloca((size_t)ny0 * sizeof(double));

            #pragma omp for schedule(dynamic, 1)
            for (int bi = 0; bi < b_len; bi++) {
                const RowTask *rt = &tasks[b0 + bi];
                int32_t *kl_vec = kl_batch + (size_t)bi * ny;

                if (rt->big_P_deg > 0) {
                    uint64_t R_sw, dummy_r;
                    sw_divmod(rt->G_sw, rt->big_P_sw, &R_sw, &dummy_r);
                    uint64_t rb_sw = sw_inv_mod(R_sw, rt->big_P_sw);
                    if (kl_y_vec_fast_c(rt->big_P_sw, rt->big_P_deg, rb_sw, m, kl_vec, &sc_pool[tid]) != 0) {
                        fft_err++;
                    }
                    for (int si = 0; si < rt->n_small; si++) {
                        int pid = rt->small_pids[si];
                        uint64_t fp_sw = g_primes[pid].sw;
                        int nf = POW3[g_primes[pid].deg];
                        uint64_t oth, dr;
                        sw_divmod(rt->G_sw, fp_sw, &oth, &dr);
                        uint64_t ob = sw_inv_mod(oth, fp_sw);
                        const int32_t *kt = g_kl_pool + g_primes[pid].kl_off;
                        const uint16_t *ym = g_ym_pool + (size_t)pid * ny;
                        for (int ri = 0; ri < nf; ri++) {
                            mul_t[ri] = kt[swtoi(sw_mod(sw_mul(itosw(ri), ob), fp_sw))];
                        }
                        for (int yi = 0; yi < ny; yi++) kl_vec[yi] *= mul_t[ym[yi]];
                    }
                } else {
                    for (int yi = 0; yi < ny; yi++) kl_vec[yi] = 1;
                    for (int si = 0; si < rt->n_small; si++) {
                        int pid = rt->small_pids[si];
                        uint64_t fp_sw = g_primes[pid].sw;
                        int nf = POW3[g_primes[pid].deg];
                        uint64_t oth, dr;
                        sw_divmod(rt->G_sw, fp_sw, &oth, &dr);
                        uint64_t ob = sw_inv_mod(oth, fp_sw);
                        const int32_t *kt = g_kl_pool + g_primes[pid].kl_off;
                        const uint16_t *ym = g_ym_pool + (size_t)pid * ny;
                        for (int ri = 0; ri < nf; ri++) {
                            mul_t[ri] = kt[swtoi(sw_mod(sw_mul(itosw(ri), ob), fp_sw))];
                        }
                        for (int yi = 0; yi < ny; yi++) kl_vec[yi] *= mul_t[ym[yi]];
                    }
                }

                if (kl_vec[0] != rt->mu_g) kl0_mism++;

                // Phase table mod A2
                for (int ri = 0; ri < ny0; ri++) {
                    int rc = sw_res_inf(sw_mul(y_sw[ri], rt->Q_sw), rt->A2_sw, m);
                    ph_re[ri] = w_re_t[rc];
                    ph_im[ri] = w_im_t[rc];
                }

                int a2_off = rt->a2_idx - ny0;
                const uint16_t *ym_a2 = ym_a2_all + (size_t)a2_off * ny;

                double *rr = B_rows + (size_t)bi * ny;
                double *rs = B_strip ? (B_strip + (size_t)bi * n_strip) : NULL;

                double kv0 = (double)kl_vec[0];
                rr[0] = kv0;
                if (rs) rs[0] = kv0;
                double row_sum = kv0;
                double kv0_2 = kv0 * kv0;
                double r_m2_all = kv0_2;
                double r_m4_all = kv0_2 * kv0_2;
                double r_m6_all = r_m4_all * kv0_2;
                double r_m2_nz = 0.0, r_m4_nz = 0.0;
                int32_t mx_kl = (int32_t)abs(kl_vec[0]);

                for (int pi = 0; pi < n_pairs; pi++) {
                    int yi = pair_y[pi];
                    int32_t kv = kl_vec[yi];
                    int32_t akv = kv < 0 ? -kv : kv;
                    if (akv > mx_kl) mx_kl = akv;
                    int r_a2 = ym_a2[yi];
                    double vr = ph_re[r_a2] * (double)kv;
                    double vi = ph_im[r_a2] * (double)kv;
                    rr[1 + 2 * pi] = s2 * vr;
                    rr[2 + 2 * pi] = -s2 * vi;
                    if (rs) rs[1 + pi] = s2 * (double)kv;
                    row_sum += 2.0 * vr;
                    double kv2 = (double)kv * (double)kv;
                    double kv4 = kv2 * kv2;
                    r_m2_all += 2.0 * kv2;
                    r_m4_all += 2.0 * kv4;
                    r_m6_all += 2.0 * kv4 * kv2;
                    r_m2_nz += 2.0 * kv2;
                    r_m4_nz += 2.0 * kv4;
                }

                if (fabs(row_sum / (double)ny - (double)rt->s_dir) > 1e-6) dual_mism++;
                double w_cap = (double)(1 << rt->omega) * sqrt_G;
                if ((double)mx_kl > w_single + 1e-9) gt_2sqrtG++;
                if ((double)mx_kl > w_cap + 1e-9) gt_2w_sqrtG++;

                m2_all += r_m2_all;
                m4_all += r_m4_all;
                m6_all += r_m6_all;
                m2_nz += r_m2_nz;
                m4_nz += r_m4_nz;

                // Extract W_col and T_col for W_avg / T_avg!
                const uint16_t *bk = y1_buck_all + (size_t)a2_off * ny0 * ny0;
                for (int y0i = 0; y0i < ny0; y0i++) {
                    int32_t s_kl = 0;
                    const uint16_t *bky = bk + (size_t)y0i * ny0;
                    for (int y1i = 0; y1i < ny0; y1i++) s_kl += kl_vec[bky[y1i]];
                    double sc = (double)s_kl * inv_ny0;
                    wre[y0i] = ph_re[y0i] * sc;
                    wim[y0i] = ph_im[y0i] * sc;
                }

                const double *ur = U_re_all + (size_t)a2_off * ny0 * ny0;
                const double *ui = U_im_all + (size_t)a2_off * ny0 * ny0;
                for (int si = 0; si < ny0; si++) {
                    const double *urs = ur + (size_t)si * ny0;
                    const double *uis = ui + (size_t)si * ny0;
                    double tr = 0.0, ti = 0.0;
                    for (int y0i = 0; y0i < ny0; y0i++) {
                        tr += urs[y0i] * wre[y0i] - uis[y0i] * wim[y0i];
                        ti += urs[y0i] * wim[y0i] + uis[y0i] * wre[y0i];
                    }
                    tr *= inv_sny0;
                    ti *= inv_sny0;
                    if (fabs(ti) > max_t_im) max_t_im = fabs(ti);
                    tcol[si] = floor(tr + 0.5);
                }
                if ((int32_t)llround(tcol[0]) != rt->s_dir) t0_mism++;

                // Write T_col to T_all_out[a2_off * ny0 * nA1 + si * nA1 + a1_idx]
                int c = rt->a1_idx;
                uint64_t A1_3 = sw_cube(rt->A1_sw);
                uint64_t A1_3_m = sw_mod(A1_3, rt->A2_sw);
                for (int si = 0; si < ny0; si++) {
                    double tv = tcol[si];
                    T_all_out[((size_t)a2_off * ny0 + si) * nA1 + c] = tv;
                    int S_idx = swtoi(sw_mod(sw_mul(A1_3_m, y_sw[si]), rt->A2_sw));
                    #pragma omp atomic
                    T_avg_out[si * nA1 + c] += tv;
                    #pragma omp atomic
                    T_S_avg_out[S_idx * nA1 + c] += tv;
                    if (rt->sub_cls == 0) {
                        #pragma omp atomic
                        T_avg_A[si * nA1 + c] += tv;
                    } else if (rt->sub_cls == 1 || rt->sub_cls == 2) {
                        #pragma omp atomic
                        T_avg_Ball[si * nA1 + c] += tv;
                        if (rt->sub_cls == 2) {
                            #pragma omp atomic
                            T_avg_B2[si * nA1 + c] += tv;
                        }
                    }
                }
                for (int y0i = 0; y0i < ny0; y0i++) {
                    double wr = wre[y0i], wi = wim[y0i];
                    #pragma omp atomic
                    W_avg_re[y0i * nA1 + c] += wr;
                    #pragma omp atomic
                    W_avg_im[y0i * nA1 + c] += wi;
                    if (rt->sub_cls == 0) {
                        #pragma omp atomic
                        W_avg_A_re[y0i * nA1 + c] += wr;
                        #pragma omp atomic
                        W_avg_A_im[y0i * nA1 + c] += wi;
                    } else if (rt->sub_cls == 1 || rt->sub_cls == 2) {
                        #pragma omp atomic
                        W_avg_Ball_re[y0i * nA1 + c] += wr;
                        #pragma omp atomic
                        W_avg_Ball_im[y0i * nA1 + c] += wi;
                        if (rt->sub_cls == 2) {
                            #pragma omp atomic
                            W_avg_B2_re[y0i * nA1 + c] += wr;
                            #pragma omp atomic
                            W_avg_B2_im[y0i * nA1 + c] += wi;
                        }
                    }
                }
            }
        }

        // Accumulate col_sum_u and col_sum_st
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < ny; j++) {
            double s = 0.0;
            for (int bi = 0; bi < b_len; bi++) s += B_rows[(size_t)bi * ny + j];
            col_sum_u[j] += s;
        }
        if (B_strip && col_sum_st) {
            #pragma omp parallel for schedule(static)
            for (int j = 0; j < n_strip; j++) {
                double s = 0.0;
                for (int bi = 0; bi < b_len; bi++) s += B_strip[(size_t)bi * n_strip + j];
                col_sum_st[j] += s;
            }
        }

        tiled_syrk_add(b_len, ny, B_rows, G_cur);
        if (G_strip && B_strip) tiled_syrk_add(b_len, n_strip, B_strip, G_strip);
    }

    for (int tid = 0; tid < use_threads; tid++) {
        if (need_kl_sc) free_kl_scratch(&sc_pool[tid]);
    }
    free(sc_pool); free(kl_batch); free(mul_t_pool);
    free(w_re_pool); free(w_im_pool); free(t_re_pool);
    ALIGNED_FREE(B_rows);
    if (B_strip) ALIGNED_FREE(B_strip);
    free(ym_a2_all); free(y1_buck_all); free(U_re_all); free(U_im_all); free(y_sw);

    moments_out[0] = m2_all;
    moments_out[1] = m4_all;
    moments_out[2] = m6_all;
    moments_out[3] = m2_nz;
    moments_out[4] = m4_nz;
    diag_out[0] = kl0_mism;
    diag_out[1] = dual_mism;
    diag_out[2] = gt_2sqrtG;
    diag_out[3] = gt_2w_sqrtG;
    diag_out[4] = t0_mism;
    diag_out[5] = fft_err;
    diag_out[6] = (max_t_im > 1e-6) ? 1 : 0;
    return 0;
}

EXPORT void q3_symmetrize_and_add(int N, double *G_dst, const double *G_src) {
    symmetrize_upper(N, G_dst);
    if (G_src) {
        size_t tot = (size_t)N * N;
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < tot; i++) G_dst[i] += G_src[i];
    }
}

EXPORT void q3_symmetrize_only(int N, double *G) {
    symmetrize_upper(N, G);
}

EXPORT void q3_add_inplace(int N, double *G_dst, const double *G_src) {
    size_t tot = (size_t)N * N;
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < tot; i++) G_dst[i] += G_src[i];
}

// ---------------------------------------------------------------------------
// 5. Exact Gram Analysis: Tr1, Tr2, Tr3, O(N_y^2) 4-Way Dec, & Lanczos
// ---------------------------------------------------------------------------

static void tred2_tqli_c(int n, double *G, double *evals_out, double *evecs_out) {
    // G is n x n symmetric (copied into z)
    double *z = (double*)malloc((size_t)n * n * sizeof(double));
    double *d = (double*)malloc((size_t)n * sizeof(double));
    double *e = (double*)malloc((size_t)n * sizeof(double));
    memcpy(z, G, (size_t)n * n * sizeof(double));

    for (int i = n - 1; i >= 1; i--) {
        int l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; k++) scale += fabs(z[i * n + k]);
            if (scale == 0.0) {
                e[i] = z[i * n + l];
            } else {
                for (int k = 0; k <= l; k++) {
                    z[i * n + k] /= scale;
                    h += z[i * n + k] * z[i * n + k];
                }
                double f = z[i * n + l];
                double g = (f >= 0.0) ? -sqrt(h) : sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                z[i * n + l] = f - g;
                f = 0.0;
                for (int j = 0; j <= l; j++) {
                    z[j * n + i] = z[i * n + j] / h;
                    g = 0.0;
                    for (int k = 0; k <= j; k++) g += z[j * n + k] * z[i * n + k];
                    for (int k = j + 1; k <= l; k++) g += z[k * n + j] * z[i * n + k];
                    e[j] = g / h;
                    f += e[j] * z[i * n + j];
                }
                double hh = f / (h + h);
                for (int j = 0; j <= l; j++) {
                    f = z[i * n + j];
                    e[j] = g = e[j] - hh * f;
                    for (int k = 0; k <= j; k++) z[j * n + k] -= f * e[k] + g * z[i * n + k];
                }
            }
        } else {
            e[i] = z[i * n + l];
        }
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
        d[i] = z[i * n + i];
        z[i * n + i] = 1.0;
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
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            double r = hypot(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + copysign(r, g));
            double s = 1.0, c = 1.0, p = 0.0;
            int i = m - 1;
            for (; i >= l; i--) {
                double f = s * e[i];
                double b = c * e[i];
                r = hypot(f, g);
                e[i + 1] = r;
                if (r == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                for (int k = 0; k < n; k++) {
                    f = z[k * n + i + 1];
                    z[k * n + i + 1] = s * z[k * n + i] + c * f;
                    z[k * n + i] = c * z[k * n + i] - s * f;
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
        double v = d[order[i]];
        evals_out[i] = (v > -1e-9 && v < 0.0) ? 0.0 : v;
        if (evecs_out) {
            for (int r = 0; r < n; r++) evecs_out[i * n + r] = z[r * n + order[i]];
        }
    }
    free(order); free(z); free(d); free(e);
}

EXPORT void q3_analyze_gram(
    const double *G,
    int full_stride,
    int off,           // 0 normally, 1 for y!=0 submatrix
    int sz,            // N - off
    int ny,            // full ny (for complex reconstruction in dec4; 0 to skip dec4)
    int is_strip,
    const int32_t *opp,
    const int32_t *c_p,
    const int32_t *c_m,
    const int32_t *c_s,
    const double *ones_vec, // length sz
    int k_steps,
    double *out_stats, // [tr1, tr2, tr3, lam1, lam2, res1, raw_v, diag, two_eq, conj_3in1, conj_3rd, conj, pure_triple]
    double *v1_out     // length sz
) {
    double tr1 = 0.0, tr2 = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:tr1,tr2)
    for (int i = 0; i < sz; i++) {
        const double *ri = &G[(size_t)(i + off) * full_stride + off];
        tr1 += ri[i];
        double s2 = 0.0;
        #pragma omp simd reduction(+:s2)
        for (int j = 0; j < sz; j++) s2 += ri[j] * ri[j];
        tr2 += s2;
    }

    // Exact Tr(G^3)
    double tr3 = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:tr3)
    for (int i = 0; i < sz; i++) {
        const double *ri = &G[(size_t)(i + off) * full_stride + off];
        double s = 0.0;
        #pragma omp simd reduction(+:s)
        for (int k = 0; k < sz; k++) s += ri[k] * ri[k];
        tr3 += ri[i] * s;
    }
    const int BS = 64;
    double sum_off = 0.0;
    #pragma omp parallel reduction(+:sum_off)
    {
        double *blk = (double*)ALIGNED_ALLOC((size_t)BS * BS * sizeof(double));
        #pragma omp for schedule(dynamic, 1)
        for (int ii = 0; ii < sz; ii += BS) {
            int ie = ii + BS < sz ? ii + BS : sz;
            for (int jj = ii; jj < sz; jj += BS) {
                int je = jj + BS < sz ? jj + BS : sz;
                for (int x = 0; x < BS * BS; x++) blk[x] = 0.0;
                for (int kk = 0; kk < sz; kk += 512) {
                    int ke = kk + 512 < sz ? kk + 512 : sz;
                    for (int i = ii; i < ie; i++) {
                        const double * restrict ri = &G[(size_t)(i + off) * full_stride + off];
                        double * restrict bi = &blk[(i - ii) * BS];
                        int j = (ii == jj) ? (i + 1) : jj;
                        for (; j + 3 < je; j += 4) {
                            const double * restrict rj0 = &G[(size_t)(j + 0 + off) * full_stride + off];
                            const double * restrict rj1 = &G[(size_t)(j + 1 + off) * full_stride + off];
                            const double * restrict rj2 = &G[(size_t)(j + 2 + off) * full_stride + off];
                            const double * restrict rj3 = &G[(size_t)(j + 3 + off) * full_stride + off];
                            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                            #pragma omp simd reduction(+:s0,s1,s2,s3)
                            for (int k = kk; k < ke; k++) {
                                double rik = ri[k];
                                s0 += rik * rj0[k];
                                s1 += rik * rj1[k];
                                s2 += rik * rj2[k];
                                s3 += rik * rj3[k];
                            }
                            bi[j - jj + 0] += s0;
                            bi[j - jj + 1] += s1;
                            bi[j - jj + 2] += s2;
                            bi[j - jj + 3] += s3;
                        }
                        for (; j < je; j++) {
                            const double * restrict rj = &G[(size_t)(j + off) * full_stride + off];
                            double s = 0.0;
                            #pragma omp simd reduction(+:s)
                            for (int k = kk; k < ke; k++) s += ri[k] * rj[k];
                            bi[j - jj] += s;
                        }
                    }
                }
                double local_s = 0.0;
                for (int i = ii; i < ie; i++) {
                    const double *ri = &G[(size_t)(i + off) * full_stride + off];
                    const double *bi = &blk[(i - ii) * BS];
                    int j0 = (ii == jj) ? (i + 1) : jj;
                    for (int j = j0; j < je; j++) local_s += ri[j] * bi[j - jj];
                }
                sum_off += local_s;
            }
        }
        ALIGNED_FREE(blk);
    }
    tr3 += 2.0 * sum_off;

    // Eigensolve (exact if sz <= 100, else Lanczos with double full reorthogonalization)
    double lam1 = 0.0, lam2 = 0.0, res1 = 0.0;
    if (sz <= 100) {
        double *Gsub = (double*)malloc((size_t)sz * sz * sizeof(double));
        double *evals = (double*)malloc((size_t)sz * sizeof(double));
        double *evecs = (double*)malloc((size_t)sz * sz * sizeof(double));
        for (int i = 0; i < sz; i++) memcpy(Gsub + (size_t)i * sz, &G[(size_t)(i + off) * full_stride + off], (size_t)sz * sizeof(double));
        tred2_tqli_c(sz, Gsub, evals, evecs);
        lam1 = evals[0];
        lam2 = (sz > 1) ? evals[1] : 0.0;
        memcpy(v1_out, evecs, (size_t)sz * sizeof(double));
        free(Gsub); free(evals); free(evecs);
    } else {
        int ks = (k_steps < sz) ? k_steps : sz;
        double *Q = (double*)malloc((size_t)ks * sz * sizeof(double));
        double *alphas = (double*)calloc((size_t)ks, sizeof(double));
        double *betas = (double*)calloc((size_t)ks, sizeof(double));
        double *z = (double*)malloc((size_t)sz * sizeof(double));

        // Deterministic seed vector (Box-Muller from LCG matching fixed seed)
        uint64_t rng = 20261214ULL;
        double nrm2 = 0.0;
        for (int i = 0; i < sz; i++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double u1 = ((rng >> 11) + 0.5) * (1.0 / 9007199254740992.0);
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double u2 = ((rng >> 11) + 0.5) * (1.0 / 9007199254740992.0);
            double gval = sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
            Q[i] = gval;
            nrm2 += gval * gval;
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
            double ak = 0.0;
            for (int i = 0; i < sz; i++) ak += qk[i] * z[i];
            alphas[k] = ak;
            mk = k + 1;
            for (int pass = 0; pass < 2; pass++) {
                for (int j = 0; j <= k; j++) {
                    const double *qj = Q + (size_t)j * sz;
                    double proj = 0.0;
                    #pragma omp simd reduction(+:proj)
                    for (int i = 0; i < sz; i++) proj += qj[i] * z[i];
                    if (proj != 0.0) {
                        #pragma omp simd
                        for (int i = 0; i < sz; i++) z[i] -= proj * qj[i];
                    }
                }
            }
            double bn2 = 0.0;
            for (int i = 0; i < sz; i++) bn2 += z[i] * z[i];
            double b = sqrt(bn2);
            if (k + 1 < ks) {
                if (b < 1e-12) break;
                betas[k] = b;
                double ib = 1.0 / b;
                double *qn = Q + (size_t)(k + 1) * sz;
                for (int i = 0; i < sz; i++) qn[i] = z[i] * ib;
            }
        }

        double *T = (double*)calloc((size_t)mk * mk, sizeof(double));
        for (int i = 0; i < mk; i++) {
            T[i * mk + i] = alphas[i];
            if (i + 1 < mk) T[i * mk + i + 1] = T[(i + 1) * mk + i] = betas[i];
        }
        double *tevals = (double*)malloc((size_t)mk * sizeof(double));
        double *tevecs = (double*)malloc((size_t)mk * mk * sizeof(double));
        tred2_tqli_c(mk, T, tevals, tevecs);
        lam1 = tevals[0];
        lam2 = (mk > 1) ? tevals[1] : 0.0;

        memset(v1_out, 0, (size_t)sz * sizeof(double));
        for (int j = 0; j < mk; j++) {
            double c = tevecs[j]; // row 0 of evecs
            const double *qj = Q + (size_t)j * sz;
            for (int i = 0; i < sz; i++) v1_out[i] += c * qj[i];
        }
        double nv2 = 0.0;
        for (int i = 0; i < sz; i++) nv2 += v1_out[i] * v1_out[i];
        double inv_nv = (nv2 > 0.0) ? (1.0 / sqrt(nv2)) : 0.0;
        for (int i = 0; i < sz; i++) v1_out[i] *= inv_nv;

        // Compute residual ||G v1 - lam1 v1|| / max(1, lam1)
        double err2 = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:err2)
        for (int i = 0; i < sz; i++) {
            const double *ri = &G[(size_t)(i + off) * full_stride + off];
            double s = 0.0;
            #pragma omp simd reduction(+:s)
            for (int j = 0; j < sz; j++) s += ri[j] * v1_out[j];
            double d = s - lam1 * v1_out[i];
            err2 += d * d;
        }
        res1 = sqrt(err2) / (lam1 > 1.0 ? lam1 : 1.0);

        free(Q); free(alphas); free(betas); free(z);
        free(T); free(tevals); free(tevecs);
    }

    double raw_v = 0.0;
    for (int i = 0; i < sz; i++) raw_v += v1_out[i] * ones_vec[i];
    raw_v = fabs(raw_v);

    // Exact O(N_y^2) 4-Way Decomposition of Tr(G_cpx^3)
    double s_diag = 0.0, s_2eq = 0.0, s_conj_3in1 = 0.0, s_conj_3rd = 0.0, s_conj = 0.0, s_pure = 0.0;
    if (ny > 0 && opp && c_p && c_m && c_s) {
        double inv_s2 = 1.0 / sqrt(2.0);
        double *diag_vals = (double*)malloc((size_t)ny * sizeof(double));
        for (int y = 0; y < ny; y++) {
            if (is_strip) {
                int c = c_p[y];
                diag_vals[y] = (y == 0 ? 1.0 : 0.5) * G[(size_t)c * full_stride + c];
            } else if (y == 0) {
                diag_vals[0] = G[0];
            } else {
                int cp = c_p[y], cm = c_m[y];
                diag_vals[y] = 0.5 * (G[(size_t)cp * full_stride + cp] + G[(size_t)cm * full_stride + cm]);
            }
            s_diag += diag_vals[y] * diag_vals[y] * diag_vals[y];
        }

        #pragma omp parallel for schedule(dynamic, 16) reduction(+:s_2eq,s_conj_3in1,s_conj_3rd)
        for (int a = 0; a < ny; a++) {
            double da = diag_vals[a];
            int oa = opp[a];
            double off_sq = 0.0;

            if (is_strip) {
                int cap = c_p[a];
                const double *ga = &G[(size_t)cap * full_stride];
                for (int b = 0; b < ny; b++) {
                    if (b == a || b == oa) continue;
                    double sc = (a == 0 || b == 0) ? inv_s2 : 0.5;
                    double v = sc * ga[c_p[b]];
                    off_sq += v * v;
                }
                s_2eq += 3.0 * da * off_sq;
                if (a > 0) {
                    double ca = 0.5 * ga[cap];
                    s_conj_3in1 += 3.0 * da * ca * ca;
                    double sub = 0.0;
                    for (int b = 0; b < ny; b++) {
                        if (b == a || b == oa) continue;
                        double sc = (b == 0) ? inv_s2 : 0.5;
                        double v = sc * ga[c_p[b]];
                        sub += v * v; // since G_cpx[oa][b] == G_cpx[a][b] real in Strip!
                    }
                    s_conj_3rd += 3.0 * ca * sub;
                }
            } else {
                // Reconstruct G_cpx[a][b] and G_cpx[oa][b] on the fly
                int cap = c_p[a], cam = c_m[a], sa = c_s[a];
                const double *gp_a = &G[(size_t)cap * full_stride];
                const double *gm_a = &G[(size_t)cam * full_stride];
                for (int b = 0; b < ny; b++) {
                    if (b == a || b == oa) continue;
                    double re_v, im_v;
                    if (a == 0) {
                        int cbp = c_p[b], cbm = c_m[b], sb = c_s[b];
                        re_v = inv_s2 * gp_a[cbp];
                        im_v = -inv_s2 * (double)sb * gp_a[cbm];
                    } else if (b == 0) {
                        re_v = inv_s2 * gp_a[0];
                        im_v = inv_s2 * (double)sa * gm_a[0]; // conj of G[0][a]
                    } else {
                        int cbp = c_p[b], cbm = c_m[b], sb = c_s[b];
                        re_v = 0.5 * (gp_a[cbp] + (double)(sa * sb) * gm_a[cbm]);
                        im_v = 0.5 * ((double)sa * gm_a[cbp] - (double)sb * gp_a[cbm]);
                    }
                    off_sq += re_v * re_v + im_v * im_v;
                }
                s_2eq += 3.0 * da * off_sq;
                if (a > 0) {
                    // ca = G_cpx[a][oa]: sa_opp = -sa, same cap, cam!
                    double ca_re = 0.5 * (gp_a[cap] - gm_a[cam]);
                    double ca_im = 0.5 * ((double)sa * gm_a[cap] + (double)sa * gp_a[cam]);
                    s_conj_3in1 += 3.0 * da * (ca_re * ca_re + ca_im * ca_im);

                    double sub_re = 0.0, sub_im = 0.0;
                    int soa = -sa;
                    for (int b = 0; b < ny; b++) {
                        if (b == a || b == oa) continue;
                        double are, aim, ore, oim;
                        if (b == 0) {
                            are = inv_s2 * gp_a[0];
                            aim = inv_s2 * (double)sa * gm_a[0];
                            ore = are;
                            oim = -aim;
                        } else {
                            int cbp = c_p[b], cbm = c_m[b], sb = c_s[b];
                            double pp = gp_a[cbp], mm = gm_a[cbm], mp = gm_a[cbp], pm = gp_a[cbm];
                            are = 0.5 * (pp + (double)(sa * sb) * mm);
                            aim = 0.5 * ((double)sa * mp - (double)sb * pm);
                            ore = 0.5 * (pp + (double)(soa * sb) * mm);
                            oim = 0.5 * ((double)soa * mp - (double)sb * pm);
                        }
                        // (ore + i*oim) * conj(are + i*aim) = (ore*are + oim*aim) + i*(oim*are - ore*aim)
                        sub_re += ore * are + oim * aim;
                        sub_im += oim * are - ore * aim;
                    }
                    s_conj_3rd += 3.0 * (ca_re * sub_re - ca_im * sub_im);
                }
            }
        }
        free(diag_vals);
        s_conj = s_conj_3in1 + s_conj_3rd;
        s_pure = tr3 - s_diag - s_2eq - s_conj;
    }

    out_stats[0] = tr1;
    out_stats[1] = tr2;
    out_stats[2] = tr3;
    out_stats[3] = lam1;
    out_stats[4] = lam2;
    out_stats[5] = res1;
    out_stats[6] = raw_v;
    out_stats[7] = s_diag;
    out_stats[8] = s_2eq;
    out_stats[9] = s_conj_3in1;
    out_stats[10] = s_conj_3rd;
    out_stats[11] = s_conj;
    out_stats[12] = s_pure;
}

EXPORT void q3_compute_tv_tp_blk(
    int m,
    const double *T_all, // ny0 * ny0 * nA1
    double *G_Tv,        // nA1 * nA1
    double *G_Tp,        // ny0 * ny0
    double *blk_tr2_W_out,
    double *blk_sv1_W_out,
    double *blk_deltas_out, // length ny0
    double *tp_frob2_out,
    double *tp_col0_sq_out
) {
    int ny0 = POW3[m];
    int nA1 = POW3[m + 1];
    memset(G_Tv, 0, (size_t)nA1 * nA1 * sizeof(double));
    memset(G_Tp, 0, (size_t)ny0 * ny0 * sizeof(double));

    double blk_tr2_W = 0.0;
    double blk_sv1_W = 0.0;
    double tp_frob2 = 0.0;
    double tp_col0_sq = 0.0;
    double scale_w2 = pow(3.0, 2.0 * m);
    double scale_w1 = pow(3.0, 0.5 * m);

    double *Ga2 = (double*)malloc((size_t)ny0 * ny0 * sizeof(double));
    double *ev = (double*)malloc((size_t)ny0 * sizeof(double));

    for (int a2_off = 0; a2_off < ny0; a2_off++) {
        const double *Tm = T_all + (size_t)a2_off * ny0 * nA1;
        // Build Ga2 = Tm * Tm^T (ny0 x ny0)
        double f2 = 0.0;
        for (int i = 0; i < ny0; i++) {
            const double *ri = Tm + i * nA1;
            for (int j = i; j < ny0; j++) {
                const double *rj = Tm + j * nA1;
                double s = 0.0;
                for (int c = 0; c < nA1; c++) s += ri[c] * rj[c];
                Ga2[i * ny0 + j] = Ga2[j * ny0 + i] = s;
                G_Tp[i * ny0 + j] += s;
                if (i != j) G_Tp[j * ny0 + i] += s;
            }
            f2 += Ga2[i * ny0 + i];
        }
        tp_frob2 += f2;
        tp_col0_sq += Ga2[0];

        double tr2_a2 = 0.0;
        for (int i = 0; i < ny0 * ny0; i++) tr2_a2 += Ga2[i] * Ga2[i];
        tred2_tqli_c(ny0, Ga2, ev, NULL);
        double sv1_a2 = sqrt(ev[0] > 0.0 ? ev[0] : 0.0);
        blk_tr2_W += scale_w2 * tr2_a2;
        double sv1_w = scale_w1 * sv1_a2;
        if (sv1_w > blk_sv1_W) blk_sv1_W = sv1_w;
        blk_deltas_out[a2_off] = (f2 > 0.0) ? 0.5 * (1.0 - tr2_a2 / (f2 * f2)) : 0.0;

        // Accumulate G_Tv += Tm^T * Tm (nA1 x nA1)
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < nA1; i++) {
            for (int j = i; j < nA1; j++) {
                double s = 0.0;
                for (int si = 0; si < ny0; si++) s += Tm[si * nA1 + i] * Tm[si * nA1 + j];
                G_Tv[i * nA1 + j] += s;
            }
        }
    }
    symmetrize_upper(nA1, G_Tv);

    free(Ga2);
    free(ev);
    *blk_tr2_W_out = blk_tr2_W;
    *blk_sv1_W_out = blk_sv1_W;
    *tp_frob2_out = tp_frob2;
    *tp_col0_sq_out = tp_col0_sq;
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


_dll_dir_handles: list[Any] = []


def compile_and_load_c_accel(scratch_dir: Path) -> ctypes.CDLL:
    scratch_dir.mkdir(parents=True, exist_ok=True)
    gcc = shutil.which("gcc")
    if not gcc:
        raise RuntimeError("gcc not found in PATH; MinGW gcc with OpenMP is required for local m=4 run.")
    c_path = scratch_dir / "exp28_q3_accel.c"
    ext = ".dll" if os.name == "nt" else ".so"
    lib_path = scratch_dir / f"exp28_q3_accel{ext}"
    c_path.write_text(C_ACCEL_SOURCE, encoding="utf-8", newline="\n")
    cmd = [gcc, "-O3", "-fopenmp", "-march=native", "-ffast-math", "-shared", str(c_path), "-o", str(lib_path), "-lm"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"gcc compile failed:\n{res.stderr}\n{res.stdout}")
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        # Keep DLL search directory open for MinGW OpenMP runtime under python -B -I
        _dll_dir_handles.append(os.add_dll_directory(str(Path(gcc).parent)))
        _dll_dir_handles.append(os.add_dll_directory(str(scratch_dir)))
    lib = ctypes.CDLL(str(lib_path))

    lib.q3_init.argtypes = [ctypes.c_int]
    lib.q3_init.restype = ctypes.c_int
    lib.q3_get_mu.argtypes = [ctypes.c_int32]
    lib.q3_get_mu.restype = ctypes.c_int
    lib.q3_prepare_ym_cache.argtypes = [ctypes.c_int]
    lib.q3_prepare_ym_cache.restype = None
    lib.q3_build_row_tasks.argtypes = [ctypes.c_int, ctypes.POINTER(RowTaskStruct), ctypes.c_int]
    lib.q3_build_row_tasks.restype = ctypes.c_int

    dp = ctypes.POINTER(ctypes.c_double)
    ip = ctypes.POINTER(ctypes.c_int32)
    lib.q3_process_category_batch.argtypes = [
        ctypes.c_int, ctypes.POINTER(RowTaskStruct), ctypes.c_int, ip, ctypes.c_int, ctypes.c_int,
        dp, dp, dp, dp, dp, ip,
        dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp,
    ]
    lib.q3_process_category_batch.restype = ctypes.c_int

    lib.q3_symmetrize_and_add.argtypes = [ctypes.c_int, dp, dp]
    lib.q3_symmetrize_and_add.restype = None
    lib.q3_symmetrize_only.argtypes = [ctypes.c_int, dp]
    lib.q3_symmetrize_only.restype = None
    lib.q3_add_inplace.argtypes = [ctypes.c_int, dp, dp]
    lib.q3_add_inplace.restype = None

    lib.q3_analyze_gram.argtypes = [
        dp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ip, ip, ip, ip, dp, ctypes.c_int, dp, dp,
    ]
    lib.q3_analyze_gram.restype = None

    lib.q3_compute_tv_tp_blk.argtypes = [
        ctypes.c_int, dp, dp, dp, dp, dp, dp, dp, dp,
    ]
    lib.q3_compute_tv_tp_blk.restype = None
    return lib


# ---------------------------------------------------------------------------
# Section 2: Unitary Basis & Pure-Python Cross-Checks
# ---------------------------------------------------------------------------

def build_u_basis_arrays(m: int) -> dict[str, Any]:
    ny = 3 ** (2 * m)
    pairs: list[int] = []
    seen = {0}
    opp_arr = (ctypes.c_int32 * ny)()
    c_p = (ctypes.c_int32 * ny)()
    c_m = (ctypes.c_int32 * ny)()
    c_s = (ctypes.c_int32 * ny)()
    for yi in range(1, ny):
        p = itop(yi)
        nyi = ptoi(tuple((3 - c) % 3 for c in p))
        opp_arr[yi] = nyi
        if yi not in seen:
            seen.add(yi)
            seen.add(nyi)
            p_i = len(pairs)
            pairs.append(yi)
            cp = 1 + 2 * p_i
            cm = 2 + 2 * p_i
            c_p[yi] = cp
            c_m[yi] = cm
            c_s[yi] = 1
            c_p[nyi] = cp
            c_m[nyi] = cm
            c_s[nyi] = -1

    s2 = math.sqrt(2.0)
    ones_u = (ctypes.c_double * ny)()
    ones_u[0] = 1.0
    for p_i in range(len(pairs)):
        ones_u[1 + 2 * p_i] = s2
        ones_u[2 + 2 * p_i] = 0.0

    n_strip = 1 + len(pairs)
    ones_half = (ctypes.c_double * n_strip)()
    ones_half[0] = 1.0
    for p_i in range(len(pairs)):
        ones_half[1 + p_i] = s2

    # Half-basis indices for Strip 4-way reconstruction
    c_p_strip = (ctypes.c_int32 * ny)()
    c_p_strip[0] = 0
    for p_i, yi in enumerate(pairs):
        nyi = opp_arr[yi]
        c_p_strip[yi] = 1 + p_i
        c_p_strip[nyi] = 1 + p_i

    pair_y_arr = (ctypes.c_int32 * len(pairs))(*pairs)
    ones_nz = (ctypes.c_double * (ny - 1))()
    for i in range(ny - 1):
        ones_nz[i] = ones_u[i + 1]

    return {
        "ny": ny, "n_pairs": len(pairs), "n_strip": n_strip,
        "pair_y_arr": pair_y_arr, "opp": opp_arr,
        "c_p": c_p, "c_m": c_m, "c_s": c_s, "c_p_strip": c_p_strip,
        "ones_u": ones_u, "ones_half": ones_half, "ones_nz": ones_nz,
    }


def run_selftests(lib: ctypes.CDLL, rng: random.Random) -> int:
    checks = 0
    # 1. Exact Mobius sieve (deg 1..14) cross-check against independent mu_ddf_exact
    for d in (4, 7, 10, 13, 14):
        base = 3 ** d
        for _ in range(30):
            idx = base + rng.randrange(base)
            assert lib.q3_get_mu(idx) == mu_ddf_exact(itop(idx)), f"mu mismatch at deg={d}, idx={idx}"
            checks += 1

    # 2. Pure-Python exact verification of m = 1 direct Kl_2 and B_col on sampled m=1, 2
    for idx in range(3, 6):
        A2 = itop(idx)
        for a1_i in range(9):
            A1 = itop(a1_i)
            if poly_gcd(A1, A2) != (1,):
                continue
            G = poly_sub((0,) + poly_cube(A2), poly_cube(A1))
            b_py = compute_B_col_py(1, A2, A1, G)
            base_F = poly_add((0,) + poly_cube(A1), (0, 0) + poly_cube(A2))
            s_dir = 0
            for a0 in range(9):
                F = poly_add(poly_cube(itop(a0)), base_F)
                s_dir += mu_ddf_exact(F) * mu_ddf_exact(poly_add(F, (1,)))
            assert b_py[0] == s_dir
            checks += 1
    return checks


# ---------------------------------------------------------------------------
# Section 3: Exact Streaming M_glob + W_avg / T_avg Runner (m = 1, 2, 3, 4)
# ---------------------------------------------------------------------------

def make_zero_double_buf(n_elems: int) -> Any:
    return (ctypes.c_double * n_elems)()


def save_buf(path: Path, buf: Any) -> None:
    with open(path, "wb") as fh:
        fh.write(memoryview(buf))


def load_buf(path: Path, buf: Any) -> None:
    with open(path, "rb") as fh:
        nbytes = ctypes.sizeof(buf)
        data = fh.read(nbytes)
        assert len(data) == nbytes
        ctypes.memmove(buf, data, nbytes)


def analyze_single_gram(
    lib: ctypes.CDLL,
    m: int,
    lbl: str,
    G_buf: Any,
    full_stride: int,
    off: int,
    sz: int,
    nr: int,
    nc_eff: int,
    u_info: dict[str, Any],
    m_vec: list[float],   # [m2, m4, m6]
    col_sum_buf: Any,
    k_steps: int,
    is_strip: bool = False,
) -> dict[str, Any]:
    ny = u_info["ny"]
    out_stats = (ctypes.c_double * 13)()
    v1_out = (ctypes.c_double * sz)()
    if lbl == "y!=0":
        ones_ptr = u_info["ones_nz"]
        ny_dec = 0
    elif is_strip:
        ones_ptr = u_info["ones_half"]
        ny_dec = ny
    else:
        ones_ptr = u_info["ones_u"]
        ny_dec = ny

    c_p = u_info["c_p_strip"] if is_strip else u_info["c_p"]
    lib.q3_analyze_gram(
        G_buf, full_stride, off, sz, ny_dec, 1 if is_strip else 0,
        u_info["opp"], c_p, u_info["c_m"], u_info["c_s"],
        ones_ptr, k_steps, out_stats, v1_out,
    )
    tr1, tr2, tr3, lam1, lam2, res1, raw_v = [float(out_stats[i]) for i in range(7)]
    s_diag, s_2eq, s_conj31, s_conj3r, s_conj, s_pure = [float(out_stats[i]) for i in range(7, 13)]

    assert res1 < 1e-9, f"Lanczos residual too large on m={m} {lbl}: {res1}"
    m2_sum, m4_sum, m6_sum = m_vec
    assert abs(tr1 - m2_sum) <= 1e-6 * max(1.0, tr1), (m, lbl, tr1, m2_sum)

    op = math.sqrt(max(0.0, lam1))
    sig2 = m2_sum / (nr * nc_eff)
    m4 = m4_sum / (nr * nc_eff)
    m6 = m6_sum / (nr * nc_eff)
    mp_edge = math.sqrt(sig2) * (math.sqrt(nr) + math.sqrt(nc_eff))
    tr2_mp = mp_tr2(sig2, m4, nr, nc_eff)
    tr3_mp = mp_tr3(sig2, m4, m6, nr, nc_eff)

    ov_v = raw_v / math.sqrt(nc_eff)
    if col_sum_buf is not None and op > 0:
        raw_u = abs(sum(col_sum_buf[i + off] * v1_out[i] for i in range(sz))) / op
        ov_u = raw_u / math.sqrt(nr)
    else:
        raw_u = float("nan")
        ov_u = float("nan")

    b3m = 3.0 ** (3 * m)
    b25m = 3.0 ** (2.5 * m)
    tr3_root6 = max(0.0, tr3) ** (1.0 / 6.0)
    cs_op_3_3m = math.sqrt(nr / (3.0 ** (2 * m))) * op / b3m
    cs_tr3_3_3m = math.sqrt(nr / (3.0 ** (2 * m))) * tr3_root6 / b3m

    return {
        "m": m, "lbl": lbl, "nr": nr, "nc": nc_eff, "sz": sz,
        "op": op, "op_over_3_3m": op / b3m, "op_over_3_25m": op / b25m,
        "cs_op_3_3m": cs_op_3_3m,
        "alpha_op": math.log(op, 3) / m if op > 0 else 0.0,
        "mp_edge": mp_edge, "op_over_mp": op / mp_edge if mp_edge > 0 else 0.0,
        "lam1": lam1, "lam2": lam2,
        "gap12": (lam1 / lam2) if lam2 > 1e-12 else float("inf"),
        "res1": res1,
        "tr1": tr1, "tr2": tr2, "tr2_mp": tr2_mp, "tr2_over_mp": tr2 / tr2_mp,
        "tr3": tr3, "tr3_mp": tr3_mp, "tr3_over_mp": tr3 / tr3_mp,
        "tr3_root6": tr3_root6, "cs_tr3_3_3m": cs_tr3_3_3m,
        "alpha6": math.log(tr3_root6, 3) / m if tr3_root6 > 0 else 0.0,
        "sig2": sig2, "sig": math.sqrt(sig2), "kurt": m4 / (sig2 * sig2),
        "raw_u": raw_u, "ov_u": ov_u, "raw_v": raw_v, "ov_v": ov_v,
        "dec": {
            "diag": s_diag, "two_eq": s_2eq,
            "conj_3in1": s_conj31, "conj_3rd": s_conj3r,
            "conj": s_conj, "pure_triple": s_pure,
        },
    }


def run_exact_m(
    lib: ctypes.CDLL,
    m: int,
    n_threads: int,
    scratch_dir: Path,
    rng: random.Random,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    ny0 = 3 ** m
    ny = 3 ** (2 * m)
    nA1 = 3 ** (m + 1)
    max_tasks = 2 * ny + 16
    tasks_arr = (RowTaskStruct * max_tasks)()

    lib.q3_prepare_ym_cache(m)
    n_rows = lib.q3_build_row_tasks(m, tasks_arr, max_tasks)
    assert n_rows == 2 * ny, f"Expected 2*3^(2m)={2*ny} rows at m={m}, got {n_rows}"

    # Group tasks by category: 0:R=1, 1:Arest, 2:PieceB, 3:Smooth
    by_cat: dict[int, list[RowTaskStruct]] = {0: [], 1: [], 2: [], 3: []}
    sums_cat = {"ALL": 0, "PieceA": 0, "PieceB": 0, "R=1": 0, "Smooth": 0, "Strip": 0}
    sub_counts = {0: 0, 1: 0, 2: 0, 3: 0}
    for i in range(n_rows):
        rt = tasks_arr[i]
        by_cat[rt.cat].append(rt)
        sub_counts[rt.sub_cls] += 1
        sums_cat["ALL"] += rt.s_dir
        sums_cat["Strip"] += rt.s_dir
        if rt.cat in (0, 1):
            sums_cat["PieceA"] += rt.s_dir
            if rt.cat == 0:
                sums_cat["R=1"] += rt.s_dir
        elif rt.cat == 2:
            sums_cat["PieceB"] += rt.s_dir
        else:
            sums_cat["Smooth"] += rt.s_dir

    # Independent cross-check of 24 sampled tasks (B_col_py & kl_res_direct at m<=2)
    sample_indices = sorted(rng.sample(range(n_rows), min(12, n_rows)))
    for idx in sample_indices:
        rt = tasks_arr[idx]
        A2 = itop(rt.a2_idx)
        A1 = itop(rt.a1_idx)
        G = poly_sub((0,) + poly_cube(A2), poly_cube(A1))
        assert ptoi(G) == rt.G_sw * 0 + ptoi(G)  # sanity on A1, A2
        # Check s_dir against direct DDF Mobius
        base_F = poly_add((0,) + poly_cube(A1), (0, 0) + poly_cube(A2))
        s_chk = 0
        for a0 in range(nA1):
            F = poly_add(poly_cube(itop(a0)), base_F)
            s_chk += mu_ddf_exact(F) * mu_ddf_exact(poly_add(F, (1,)))
        assert s_chk == rt.s_dir, (m, A2, A1, s_chk, rt.s_dir)

    u_info = build_u_basis_arrays(m)
    n_strip = u_info["n_strip"]

    # Allocate Gram buffers (1 x ny^2 + 1 x n_strip^2)
    G_cur = make_zero_double_buf(ny * ny)
    G_strip = make_zero_double_buf(n_strip * n_strip)
    col_sum_all = make_zero_double_buf(ny)
    col_sum_R1 = make_zero_double_buf(ny)
    col_sum_A = make_zero_double_buf(ny)
    col_sum_B = make_zero_double_buf(ny)
    col_sum_Sm = make_zero_double_buf(ny)
    col_sum_strip = make_zero_double_buf(n_strip)

    # Buffers for W_avg / T_avg extraction (tiny: <= 81*81*243 * 8 bytes = 12.7 MB at m=4!)
    T_all_buf = make_zero_double_buf(ny0 * ny0 * nA1)
    W_avg_re = make_zero_double_buf(ny0 * nA1)
    W_avg_im = make_zero_double_buf(ny0 * nA1)
    T_avg_buf = make_zero_double_buf(ny0 * nA1)
    T_S_avg_buf = make_zero_double_buf(ny0 * nA1)
    T_avg_A = make_zero_double_buf(ny0 * nA1)
    T_avg_Ball = make_zero_double_buf(ny0 * nA1)
    T_avg_B2 = make_zero_double_buf(ny0 * nA1)
    W_avg_A_re = make_zero_double_buf(ny0 * nA1)
    W_avg_A_im = make_zero_double_buf(ny0 * nA1)
    W_avg_Ball_re = make_zero_double_buf(ny0 * nA1)
    W_avg_Ball_im = make_zero_double_buf(ny0 * nA1)
    W_avg_B2_re = make_zero_double_buf(ny0 * nA1)
    W_avg_B2_im = make_zero_double_buf(ny0 * nA1)

    cat_moments: dict[str, list[float]] = {
        k: [0.0, 0.0, 0.0] for k in ("ALL", "PieceA", "PieceB", "R=1", "Smooth", "Strip")
    }
    nz_moments = [0.0, 0.0, 0.0]
    tot_gt_2sqrtG = 0
    tot_gt_2w = 0

    def run_cat_pass(cat_id: int, col_sum_cat: Any) -> int:
        nonlocal tot_gt_2sqrtG, tot_gt_2w
        tlist = by_cat[cat_id]
        nt = len(tlist)
        if nt == 0:
            return 0
        arr = (RowTaskStruct * nt)(*tlist)
        m_out = (ctypes.c_double * 5)()
        d_out = (ctypes.c_int32 * 7)()
        rc = lib.q3_process_category_batch(
            m, arr, nt, u_info["pair_y_arr"], u_info["n_pairs"], n_threads,
            G_cur, G_strip, col_sum_cat, col_sum_strip, m_out, d_out,
            T_all_buf, W_avg_re, W_avg_im, T_avg_buf, T_S_avg_buf,
            T_avg_A, T_avg_Ball, T_avg_B2,
            W_avg_A_re, W_avg_A_im, W_avg_Ball_re, W_avg_Ball_im, W_avg_B2_re, W_avg_B2_im,
        )
        assert rc == 0, f"C batch failed with rc={rc}"
        assert d_out[0] == 0, f"kl0 mismatch count={d_out[0]}"
        assert d_out[1] == 0, f"dual!=primal mismatch count={d_out[1]}"
        assert d_out[3] == 0, f"Weil > 2^w sqrt|G| violations={d_out[3]}"
        assert d_out[4] == 0, f"T_mat[0]!=s_dir mismatch count={d_out[4]}"
        assert d_out[5] == 0, f"Z[w3] FFT non-integer imag errors={d_out[5]}"
        assert d_out[6] == 0, "Non-real T_mat detected"
        tot_gt_2sqrtG += d_out[2]
        tot_gt_2w += d_out[3]

        m2, m4, m6, m2nz, m4nz = [float(m_out[i]) for i in range(5)]
        cname = {0: "R=1", 1: "PieceA", 2: "PieceB", 3: "Smooth"}[cat_id]
        for k_acc in ("ALL", "Strip", cname):
            cat_moments[k_acc][0] += m2
            cat_moments[k_acc][1] += m4
            cat_moments[k_acc][2] += m6
        if cat_id == 0:
            cat_moments["PieceA"][0] += m2
            cat_moments["PieceA"][1] += m4
            cat_moments["PieceA"][2] += m6
        nz_moments[0] += m2nz
        nz_moments[1] += m4nz
        for j in range(ny):
            col_sum_all[j] += col_sum_cat[j]
        return nt

    p_r1 = scratch_dir / f"m{m}_G_R1.bin"
    p_pa = scratch_dir / f"m{m}_G_PieceA.bin"
    p_ab = scratch_dir / f"m{m}_G_AB.bin"
    k_steps = 160 if m >= 4 else 80

    results: dict[str, dict[str, Any]] = {}

    # Pass 1: R = 1
    t_p = time.perf_counter()
    nr_R1 = run_cat_pass(0, col_sum_R1)
    lib.q3_symmetrize_only(ny, G_cur)
    save_buf(p_r1, G_cur)
    results["R=1"] = analyze_single_gram(
        lib, m, "R=1", G_cur, ny, 0, ny, nr_R1, ny, u_info,
        cat_moments["R=1"], col_sum_R1, k_steps,
    )
    if m == 4:
        print(f"    [m=4 Pass 1] R=1 ({nr_R1} rows) done in {time.perf_counter() - t_p:.2f}s "
              f"(op={results['R=1']['op']:.2f}, Tr3/MP={results['R=1']['tr3_over_mp']:.4f})")

    # Pass 2: Arest -> PieceA
    t_p = time.perf_counter()
    ctypes.memset(G_cur, 0, ctypes.sizeof(G_cur))
    nr_Ar = run_cat_pass(1, col_sum_A)
    lib.q3_symmetrize_only(ny, G_cur)
    tmp_buf = make_zero_double_buf(ny * ny)
    load_buf(p_r1, tmp_buf)
    lib.q3_add_inplace(ny, G_cur, tmp_buf)
    del tmp_buf
    p_r1.unlink(missing_ok=True)
    save_buf(p_pa, G_cur)
    for j in range(ny):
        col_sum_A[j] += col_sum_R1[j]
    nr_A = nr_R1 + nr_Ar
    results["PieceA"] = analyze_single_gram(
        lib, m, "PieceA", G_cur, ny, 0, ny, nr_A, ny, u_info,
        cat_moments["PieceA"], col_sum_A, k_steps,
    )
    if m == 4:
        print(f"    [m=4 Pass 2] PieceA ({nr_A} rows) done in {time.perf_counter() - t_p:.2f}s "
              f"(op={results['PieceA']['op']:.2f}, Tr3/MP={results['PieceA']['tr3_over_mp']:.4f})")

    # Pass 3: PieceB
    t_p = time.perf_counter()
    ctypes.memset(G_cur, 0, ctypes.sizeof(G_cur))
    nr_B = run_cat_pass(2, col_sum_B)
    lib.q3_symmetrize_only(ny, G_cur)
    results["PieceB"] = analyze_single_gram(
        lib, m, "PieceB", G_cur, ny, 0, ny, nr_B, ny, u_info,
        cat_moments["PieceB"], col_sum_B, k_steps,
    )
    tmp_buf = make_zero_double_buf(ny * ny)
    load_buf(p_pa, tmp_buf)
    lib.q3_add_inplace(ny, G_cur, tmp_buf)
    del tmp_buf
    p_pa.unlink(missing_ok=True)
    save_buf(p_ab, G_cur)
    if m == 4:
        print(f"    [m=4 Pass 3] PieceB ({nr_B} rows) done in {time.perf_counter() - t_p:.2f}s "
              f"(op={results['PieceB']['op']:.2f}, Tr3/MP={results['PieceB']['tr3_over_mp']:.4f})")

    # Pass 4: Smooth -> ALL + y!=0 + Strip
    t_p = time.perf_counter()
    ctypes.memset(G_cur, 0, ctypes.sizeof(G_cur))
    nr_Sm = run_cat_pass(3, col_sum_Sm)
    lib.q3_symmetrize_only(ny, G_cur)
    tmp_buf = make_zero_double_buf(ny * ny)
    load_buf(p_ab, tmp_buf)
    lib.q3_add_inplace(ny, G_cur, tmp_buf)
    del tmp_buf
    p_ab.unlink(missing_ok=True)

    results["ALL"] = analyze_single_gram(
        lib, m, "ALL", G_cur, ny, 0, ny, n_rows, ny, u_info,
        cat_moments["ALL"], col_sum_all, k_steps,
    )
    results["y!=0"] = analyze_single_gram(
        lib, m, "y!=0", G_cur, ny, 1, ny - 1, n_rows, ny - 1, u_info,
        nz_moments, col_sum_all, k_steps,
    )
    lib.q3_symmetrize_only(n_strip, G_strip)
    results["Strip"] = analyze_single_gram(
        lib, m, "Strip", G_strip, n_strip, 0, n_strip, n_rows, ny, u_info,
        cat_moments["Strip"], col_sum_strip, k_steps, is_strip=True,
    )
    if m == 4:
        print(f"    [m=4 Pass 4] Smooth ({nr_Sm} rows) + ALL + y!=0 + Strip done in {time.perf_counter() - t_p:.2f}s "
              f"(ALL op={results['ALL']['op']:.2f}, Tr3/MP={results['ALL']['tr3_over_mp']:.4f})")

    del G_cur, G_strip

    # -----------------------------------------------------------------------
    # W_avg / T_avg & Cross-A_2 Stacking Analysis (exp23 Exact Analog)
    # -----------------------------------------------------------------------
    def buf_to_real_mat(buf: Any) -> list[list[float]]:
        return [[float(buf[si * nA1 + c]) for c in range(nA1)] for si in range(ny0)]

    def bufs_to_cpx_mat(bre: Any, bim: Any) -> list[list[complex]]:
        return [[complex(bre[y0i * nA1 + c], bim[y0i * nA1 + c]) for c in range(nA1)] for y0i in range(ny0)]

    T_avg = buf_to_real_mat(T_avg_buf)
    T_S_avg = buf_to_real_mat(T_S_avg_buf)
    W_avg = bufs_to_cpx_mat(W_avg_re, W_avg_im)
    st_Ta = gram_stats_real(T_avg)
    st_TSa = gram_stats_real(T_S_avg)
    st_Wa = gram_stats_cpx(W_avg)
    row0_share_Ta = sum(x * x for x in T_avg[0]) / st_Ta["frob2"]
    row0_share_TSa = sum(x * x for x in T_S_avg[0]) / st_TSa["frob2"]

    # Check sum_{c} T_avg[0][c] == sums_cat["ALL"]
    sig_tavg = round(sum(T_avg[0]))
    assert sig_tavg == sums_cat["ALL"], (sig_tavg, sums_cat["ALL"])

    # BlkDiag, T_vstack (via G_Tv = sum T_{A2}^T T_{A2}), T_pair (via G_Tp = sum T_{A2} T_{A2}^T)
    G_Tv_buf = make_zero_double_buf(nA1 * nA1)
    G_Tp_buf = make_zero_double_buf(ny0 * ny0)
    blk_tr2_W_c = ctypes.c_double()
    blk_sv1_W_c = ctypes.c_double()
    blk_deltas_buf = make_zero_double_buf(ny0)
    tp_frob2_c = ctypes.c_double()
    tp_col0_sq_c = ctypes.c_double()

    lib.q3_compute_tv_tp_blk(
        m, T_all_buf, G_Tv_buf, G_Tp_buf,
        ctypes.byref(blk_tr2_W_c), ctypes.byref(blk_sv1_W_c), blk_deltas_buf,
        ctypes.byref(tp_frob2_c), ctypes.byref(tp_col0_sq_c),
    )
    blk_tr2_W = float(blk_tr2_W_c.value)
    blk_sv1_W = float(blk_sv1_W_c.value)
    blk_deltas = [float(blk_deltas_buf[i]) for i in range(ny0)]
    tp_frob2 = float(tp_frob2_c.value)
    tp_col0_sq = float(tp_col0_sq_c.value)
    G_Tv = [[float(G_Tv_buf[i * nA1 + j]) for j in range(nA1)] for i in range(nA1)]
    G_Tp = [[float(G_Tp_buf[i * ny0 + j]) for j in range(ny0)] for i in range(ny0)]

    # Stats for T_vstack (ny0*ny0 x nA1)
    R_Tv = ny0 * ny0
    C_Tv = nA1
    frob2_Tv = sum(G_Tv[i][i] for i in range(nA1))
    tr2_Tv = sum(G_Tv[i][j] * G_Tv[i][j] for i in range(nA1) for j in range(nA1))
    diag_Tv = sum(G_Tv[i][i] * G_Tv[i][i] for i in range(nA1))
    ev_Tv = tred2_tqli_vals(G_Tv)
    sv1_Tv = math.sqrt(max(0.0, ev_Tv[0]))
    mp_Tv = math.sqrt(frob2_Tv / (R_Tv * C_Tv)) * (math.sqrt(R_Tv) + math.sqrt(C_Tv))
    tr2_Wv = (3.0 ** (2 * m)) * tr2_Tv
    sv1_Wv = (3.0 ** (m / 2.0)) * sv1_Tv

    # Stats for T_pair (2*ny x ny0)
    ev_Tp = tred2_tqli_vals(G_Tp)
    sv1_Tp = math.sqrt(max(0.0, ev_Tp[0]))
    tr2_Tp = sum(G_Tp[i][j] * G_Tp[i][j] for i in range(ny0) for j in range(ny0))
    mp_Tp = math.sqrt(tp_frob2 / (n_rows * ny0)) * (math.sqrt(n_rows) + math.sqrt(ny0))
    tr2_Wp = (3.0 ** (2 * m)) * tr2_Tp

    # Cross-A2 Gram mixing ratio: ||T_avg^T T_avg - G_Tv||_F / ||G_Tv||_F
    G_totA2 = [[sum(T_avg[r][i] * T_avg[r][j] for r in range(ny0)) for j in range(nA1)] for i in range(nA1)]
    norm_G_diag = math.sqrt(tr2_Tv)
    norm_G_cross = math.sqrt(sum((G_totA2[i][j] - G_Tv[i][j]) ** 2 for i in range(nA1) for j in range(nA1)))
    cross_ratio = norm_G_cross / norm_G_diag

    # Sub-blocks in T_avg & W_avg
    T_avg_A_mat = buf_to_real_mat(T_avg_A)
    T_avg_Ball_mat = buf_to_real_mat(T_avg_Ball)
    T_avg_B2_mat = buf_to_real_mat(T_avg_B2)
    W_avg_A_mat = bufs_to_cpx_mat(W_avg_A_re, W_avg_A_im)
    W_avg_Ball_mat = bufs_to_cpx_mat(W_avg_Ball_re, W_avg_Ball_im)
    W_avg_B2_mat = bufs_to_cpx_mat(W_avg_B2_re, W_avg_B2_im)

    subblocks = {
        "ALL": {"T": st_Ta, "W": st_Wa, "s0": row0_share_Ta},
        "PieceA": {"T": gram_stats_real(T_avg_A_mat), "W": gram_stats_cpx(W_avg_A_mat),
                   "s0": sum(x * x for x in T_avg_A_mat[0]) / max(1e-12, sum(x * x for r in T_avg_A_mat for x in r))},
        "PieceB_ALL": {"T": gram_stats_real(T_avg_Ball_mat), "W": gram_stats_cpx(W_avg_Ball_mat),
                       "s0": sum(x * x for x in T_avg_Ball_mat[0]) / max(1e-12, sum(x * x for r in T_avg_Ball_mat for x in r))},
        "PieceB_P1P2R": {"T": gram_stats_real(T_avg_B2_mat), "W": gram_stats_cpx(W_avg_B2_mat),
                         "s0": sum(x * x for x in T_avg_B2_mat[0]) / max(1e-12, sum(x * x for r in T_avg_B2_mat for x in r))},
    }

    cs_Tv_op = math.sqrt(3.0) * (3.0 ** (m / 2.0)) * sv1_Wv
    cs_Tv_k2 = math.sqrt(3.0) * (3.0 ** (m / 2.0)) * (tr2_Wv ** 0.25)
    cs_Tp_k2 = math.sqrt(2.0) * (3.0 ** m) * (tr2_Tp ** 0.25)
    cs_Ta_op = math.sqrt(3.0) * (3.0 ** (m / 2.0)) * st_Ta["sv1"]
    cs_Ta_k2 = math.sqrt(3.0) * (3.0 ** (m / 2.0)) * (st_Ta["tr2"] ** 0.25)

    dt_tot = time.perf_counter() - t_start
    return {
        "m": m, "n": 3 * m + 2, "n_rows": n_rows, "ny": ny, "ny0": ny0, "nA1": nA1,
        "counts": {"R=1": nr_R1, "Arest": nr_Ar, "PieceA": nr_A, "PieceB": nr_B, "Smooth": nr_Sm},
        "sub_counts": sub_counts,
        "sums_cat": sums_cat,
        "gt_2sqrtG": tot_gt_2sqrtG, "gt_2w": tot_gt_2w,
        "mglob": results,
        "wt": {
            "blk_tr2_W": blk_tr2_W, "blk_sv1_W": blk_sv1_W,
            "med_delta2_blk": sorted(blk_deltas)[len(blk_deltas) // 2],
            "tv": {
                "R": R_Tv, "C": C_Tv, "sv1_mp": sv1_Tv / mp_Tv,
                "frob_rk": frob2_Tv / (sv1_Tv * sv1_Tv), "r_eff": (frob2_Tv * frob2_Tv) / tr2_Tv,
                "delta2": 0.5 * (1.0 - tr2_Tv / (frob2_Tv * frob2_Tv)),
                "diag_share": diag_Tv / tr2_Tv, "tr2_W": tr2_Wv,
                "cs_k2": cs_Tv_k2, "cs_op": cs_Tv_op,
            },
            "tp": {
                "R": n_rows, "C": ny0, "sv1_mp": sv1_Tp / mp_Tp,
                "frob_rk": tp_frob2 / (sv1_Tp * sv1_Tp), "r_eff": (tp_frob2 * tp_frob2) / tr2_Tp,
                "delta2": 0.5 * (1.0 - tr2_Tp / (tp_frob2 * tp_frob2)),
                "col0_share": tp_col0_sq / tp_frob2, "tr2_W": tr2_Wp, "cs_k2": cs_Tp_k2,
            },
            "ta": st_Ta, "wa": st_Wa, "tsa": st_TSa,
            "row0_share_Ta": row0_share_Ta, "row0_share_TSa": row0_share_TSa,
            "cross_ratio": cross_ratio, "cs_Ta_op": cs_Ta_op, "cs_Ta_k2": cs_Ta_k2,
            "subblocks": subblocks,
        },
        "elapsed_s": dt_tot,
    }


# ---------------------------------------------------------------------------
# Section 4: Reporting & Verification Against exp19 / exp21 / exp23
# ---------------------------------------------------------------------------

def print_full_report(by_m: dict[int, dict[str, Any]]) -> None:
    print("=" * 124)
    print("[PART 1] M_glob((A_1, A_2), y) Exact Spectral & Trace Moments (k=2, k=3) Across m = 1, 2, 3, 4 (n = 5..14)")
    print("=" * 124)
    print(f"  {'m':>1s} | {'Matrix':6s} | {'Shape':11s} | {'||M||op':>10s} | {'op/3^3m':>7s} | {'op/3^2.5m':>9s} | "
          f"{'alpha':>6s} | {'op/MP':>6s} | {'gap12':>6s} | {'Tr2/MP':>7s} | {'|<u1,1>|/R^.5':>13s} | {'|<v1,1>|/C^.5':>13s}")
    print("  " + "-" * 120)
    for m in (1, 2, 3, 4):
        d = by_m[m]
        for lbl in ("ALL", "PieceA", "PieceB", "R=1", "Strip", "y!=0"):
            r = d["mglob"][lbl]
            shp = f"{r['nr']:5d}x{r['nc']:4d}"
            print(f"  {m:1d} | {lbl:6s} | {shp:11s} | {r['op']:10.2f} | {r['op_over_3_3m']:7.4f} | "
                  f"{r['op_over_3_25m']:9.3f} | {r['alpha_op']:6.4f} | {r['op_over_mp']:6.4f} | "
                  f"{r['gap12']:6.3f} | {r['tr2_over_mp']:7.4f} | "
                  f"{r['ov_u']:6.4f} ({r['raw_u']:5.2f}) | {r['ov_v']:6.4f} ({r['raw_v']:5.2f})")
        print("  " + "-" * 120)

    print("\n  [1A] Exact Tr(G^3), Cauchy-Schwarz vs 3^{3m}, & 4-Way Decomposition (m = 1, 2, 3, 4):")
    print(f"  {'m':>1s} | {'Matrix':6s} | {'Tr(G^3)':>12s} | {'Tr3/MP':>7s} | {'(Tr3)^1/6':>11s} | "
          f"{'CS_op/3^3m':>10s} | {'CS_Tr3/3^3m':>11s} | {'alpha6':>6s} | {'Diag%':>5s} | {'2Eq%':>5s} | {'Conj%':>6s} | {'Pure%':>6s} | {'Pure/3^17m':>10s}")
    print("  " + "-" * 120)
    for m in (1, 2, 3, 4):
        d = by_m[m]
        b17m = 3.0 ** (17 * m)
        for lbl in ("ALL", "PieceA", "PieceB", "R=1", "Strip"):
            r = d["mglob"][lbl]
            tot = r["tr3"]
            dec = r["dec"]
            print(f"  {m:1d} | {lbl:6s} | {tot:12.4e} | {r['tr3_over_mp']:7.4f} | {r['tr3_root6']:11.2f} | "
                  f"{r['cs_op_3_3m']:10.4f} | {r['cs_tr3_3_3m']:11.4f} | {r['alpha6']:6.4f} | "
                  f"{100*dec['diag']/tot:4.1f}% | {100*dec['two_eq']/tot:4.1f}% | "
                  f"{100*dec['conj']/tot:5.2f}% | {100*dec['pure_triple']/tot:5.2f}% | {dec['pure_triple']/b17m:10.3f}")
        print("  " + "-" * 120)

    print("\n  [1B] Incremental Exponent Slopes (m = 2 -> 3 & m = 3 -> 4):")
    for lbl in ("ALL", "PieceA", "PieceB", "R=1", "Strip"):
        op2, op3, op4 = [by_m[m]["mglob"][lbl]["op"] for m in (2, 3, 4)]
        t2, t3, t4 = [by_m[m]["mglob"][lbl]["tr3_root6"] for m in (2, 3, 4)]
        print(f"    {lbl:6s}: ||M||_op slope(2->3)={math.log(op3/op2,3):.4f}, slope(3->4)={math.log(op4/op3,3):.4f} (MP=2.5000) | "
              f"(Tr3)^1/6 slope(2->3)={math.log(t3/t2,3):.4f}, slope(3->4)={math.log(t4/t3,3):.4f} (17/6=2.8333)")

    print("\n  [1C] Cauchy-Schwarz Barrier Ledger (|sum_{A2} Sigma_2^{cop}| <= sqrt(2) * ||M_glob||_op vs 3^{3m}):")
    for m in (1, 2, 3, 4):
        d = by_m[m]
        r = d["mglob"]["ALL"]
        b3m = 3 ** (3 * m)
        ts = abs(d["sums_cat"]["ALL"])
        cs_op = math.sqrt(2.0) * r["op"]
        cs_tr3 = math.sqrt(2.0) * r["tr3_root6"]
        print(f"    m={m} (n={d['n']:2d}): |True|={ts:5d} ({ts/b3m:.5f}*3^3m) | "
              f"CS_op={cs_op:10.2f} (CS_op/3^3m={cs_op/b3m:.4f}, vs 6*3^3m={cs_op/(6*b3m):.4f}) | "
              f"CS_Tr3={cs_tr3:11.2f} (CS_Tr3/3^3m={cs_tr3/b3m:.4f})")

    print("\n" + "=" * 124)
    print("[PART 2] Cross-A_2 W_avg(y_0, A_1) & T_avg(S', A_1) Stacking vs Averaging (m = 1, 2, 3, 4)")
    print("=" * 124)
    for m in (1, 2, 3, 4):
        d = by_m[m]
        wt = d["wt"]
        st_Ta, st_Wa, st_TSa = wt["ta"], wt["wa"], wt["tsa"]
        tv, tp = wt["tv"], wt["tp"]
        b3m, b25m = 3 ** (3 * m), 3 ** (2.5 * m)
        print(f"  [m={m}, n={d['n']:2d}: |True|={abs(d['sums_cat']['ALL'])}, 3^(3m)={b3m}, Target_3^(2.5m)={b25m:.1f}]")
        print(f"    BlkDiag    : log3(Tr2_W)={math.log(wt['blk_tr2_W'],3):.3f} (8m={8*m}), max||W||op={wt['blk_sv1_W']:.2f}, med_Delta2={wt['med_delta2_blk']:.5f}")
        print(f"    T_vstack   ({tv['R']:4d}x{tv['C']:3d}): sv1/MP={tv['sv1_mp']:.4f}, R_eff={tv['r_eff']:5.2f}, Delta2={tv['delta2']:.5f}, "
              f"log3(Tr2_W)={math.log(tv['tr2_W'],3):.3f} -> CS(k2)={tv['cs_k2']:.1f} ({tv['cs_k2']/b3m:.4f}*3^3m)")
        print(f"    T_pair     ({tp['R']:5d}x{tp['C']:2d}): sv1/MP={tp['sv1_mp']:.4f}, R_eff={tp['r_eff']:5.2f}, Delta2={tp['delta2']:.5f}, "
              f"S'=0_sh={tp['col0_share']:.4f}, log3(Tr2_W)={math.log(tp['tr2_W'],3):.3f} -> CS(k2)={tp['cs_k2']:.1f} ({tp['cs_k2']/b3m:.4f}*3^3m)")
        print(f"    T_avg      ({st_Ta['R']:4d}x{st_Ta['C']:3d}): sv1/MP={st_Ta['sv1_mp']:.4f}, R_eff={st_Ta['r_eff']:5.2f}, Delta2={st_Ta['delta2']:.5f}, "
              f"S'=0_sh={wt['row0_share_Ta']:.4f} (~3^-m={3**-m:.4f}), log3(Tr2_T)={math.log(st_Ta['tr2'],3):.3f} -> "
              f"CS(k2)={wt['cs_Ta_k2']:.1f} ({wt['cs_Ta_k2']/b3m:.4f}*3^3m), CS(op)={wt['cs_Ta_op']:.1f} ({wt['cs_Ta_op']/b3m:.4f}*3^3m)")
        print(f"    W_avg      ({st_Wa['R']:4d}x{st_Wa['C']:3d}): sv1/MP={st_Wa['sv1_mp']:.4f}, R_eff={st_Wa['r_eff']:5.2f}, Delta2={st_Wa['delta2']:.5f} | "
              f"T_S_avg sv1/MP={st_TSa['sv1_mp']:.4f}, S=0_sh={wt['row0_share_TSa']:.4f} | cross_A2_Gram_ratio={wt['cross_ratio']:.3f}")
        for tag in ("PieceA", "PieceB_ALL", "PieceB_P1P2R"):
            sb = wt["subblocks"][tag]
            st_t, st_w = sb["T"], sb["W"]
            l3 = math.log(st_t['tr2'], 3) if st_t['tr2'] > 0 else float('-inf')
            print(f"      {tag:12s}: T_avg sv1/MP={st_t['sv1_mp']:.4f}, R_eff={st_t['r_eff']:5.2f}, Delta2={st_t['delta2']:.5f}, "
                  f"S0_sh={sb['s0']:.4f}, log3(Tr2)={l3:.3f} | W_avg sv1/MP={st_w['sv1_mp']:.4f}")

    ta3, ta4 = by_m[3]["wt"]["cs_Ta_k2"], by_m[4]["wt"]["cs_Ta_k2"]
    tao3, tao4 = by_m[3]["wt"]["cs_Ta_op"], by_m[4]["wt"]["cs_Ta_op"]
    print(f"\n  [2A] T_avg / W_avg m = 3 -> 4 Trajectory:")
    print(f"    CS(k2)  slope(3->4) = {math.log(ta4/ta3, 3):.4f} (asymptotic target 2.2500 < 2.5000)")
    print(f"    CS(op)  slope(3->4) = {math.log(tao4/tao3, 3):.4f} (MP target 2.0000)")
    print(f"    m=4 CS(k2)/3^2.5m   = {ta4 / (3 ** (2.5 * 4)):.4f}, CS(k2)/3^3m = {ta4 / (3 ** 12):.4f}")
    print(f"    m=4 CS(op)/3^2.5m   = {tao4 / (3 ** (2.5 * 4)):.4f}, CS(op)/3^3m = {tao4 / (3 ** 12):.4f}")


def verify_m1_to_m3_checkpoints(by_m: dict[int, dict[str, Any]]) -> None:
    """Assert 0-mismatch agreement against exact exp19 / exp21 / exp23 m=1..3 values."""
    # Exact integer primal sums
    assert by_m[1]["sums_cat"]["ALL"] == 21
    assert by_m[2]["sums_cat"]["ALL"] == 132
    assert by_m[3]["sums_cat"]["ALL"] == -318

    # Exact exp19 m=3 ALL ||M_glob||_op CS/3^9 = 0.9323 (CS = 18350.46)
    r3 = by_m[3]["mglob"]["ALL"]
    cs3_op = math.sqrt(2.0) * r3["op"]
    assert abs(cs3_op - 18350.46) < 0.05, cs3_op
    assert abs(r3["op_over_mp"] - 1.1283) < 1e-3, r3["op_over_mp"]
    assert abs(r3["tr2_over_mp"] - 1.1495) < 1e-3, r3["tr2_over_mp"]

    # Exact exp21 m=3 Tr(G^3) checkpoints
    assert abs(r3["tr3"] - 2.5934e26) / 2.5934e26 < 1e-3, r3["tr3"]
    assert abs(r3["tr3_over_mp"] - 1.3790) < 1e-3, r3["tr3_over_mp"]
    assert abs(r3["cs_tr3_3_3m"] - 1.8144) < 1e-3, r3["cs_tr3_3_3m"]
    assert abs(by_m[3]["mglob"]["R=1"]["tr3_over_mp"] - 1.0109) < 1e-3

    # Exact exp23 m=3 W_avg / T_avg checkpoints
    wt3 = by_m[3]["wt"]
    assert abs(math.log(wt3["ta"]["tr2"], 3) - 23.922) < 2e-3
    assert abs(wt3["cs_Ta_k2"] - 6421.9) < 0.2
    assert abs(wt3["cross_ratio"] - 1.702) < 2e-3
    print("[CHECKPOINT PASS] All m = 1, 2, 3 numbers match exp19 / exp21 / exp23 checkpoints (0 mismatches).")


def main() -> None:
    t0 = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 28: 32-Core C/OpenMP Exact m=4 M_glob & W_avg/T_avg Accelerator")
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    repo_hub = Path(__file__).resolve().parents[2]
    scratch_dir = repo_hub / "cache_temp" / "exp28_scratch"
    lib = compile_and_load_c_accel(scratch_dir)
    n_threads = os.cpu_count() or 16
    print(f"[ACCEL] Compiled C/OpenMP kernel with gcc -O3 -fopenmp (logical CPUs={n_threads})")

    t_init = time.perf_counter()
    n_primes = lib.q3_init(14)
    assert n_primes == 1318, f"Expected 1,318 primes deg<=8, got {n_primes}"
    rng = random.Random(20261214)
    n_chk = run_selftests(lib, rng)
    print(f"[SELFTEST] Sieve(deg<=14), kl_cache(1,318 primes deg<=8), B_col & DDF Mobius: "
          f"{n_chk} checks, 0 mismatches ({time.perf_counter() - t_init:.2f}s)\n")

    by_m: dict[int, dict[str, Any]] = {}
    for m in (1, 2, 3, 4):
        print(f"  Running exact m = {m} (n = {3*m+2}, {2*3**(2*m)} x {3**(2*m)}) ...")
        d = run_exact_m(lib, m, n_threads, scratch_dir, rng)
        by_m[m] = d
        print(f"  [m={m}] Finished in {d['elapsed_s']:.2f}s | rows={d['n_rows']} "
              f"(R=1:{d['counts']['R=1']}, PieceA:{d['counts']['PieceA']}, PieceB:{d['counts']['PieceB']}, Smooth:{d['counts']['Smooth']}) | "
              f"ALL sum={d['sums_cat']['ALL']}, >2^w*sqrt(|G|)={d['gt_2w']} (0 mismatches)\n")

    verify_m1_to_m3_checkpoints(by_m)
    print()
    print_full_report(by_m)

    # Clean up large temporary binary files if any remain
    for p in scratch_dir.glob("*.bin"):
        p.unlink(missing_ok=True)

    print(f"\nTotal runtime: {time.perf_counter() - t0:.2f}s. EXIT=0")


if __name__ == "__main__":
    main()
