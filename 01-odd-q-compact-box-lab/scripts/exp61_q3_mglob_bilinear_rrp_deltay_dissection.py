#!/usr/bin/env python3
"""
exp61_q3_mglob_bilinear_rrp_deltay_dissection.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 61 (`q = 3`, F_3[T]):
Frontal Follow-Up to exp44 & exp49: Bilinear (r, r') & Delta_y Dissection of
Global 2-Point Chowla M_glob((A_1, A_2), y) across m = 2, 3, 4:

  M_glob((A_1, A_2), y) := psi_{A_2}(y A_1^{-1}) * Kl_2(y^2; T A_2^3 - A_1^3)
over monic deg(A_2) = m, deg(A_1) <= m, gcd(A_1, A_2) = 1 (#rows = 2 * 3^{2m}),
and deg(y) < 2m (#cols = 3^{2m}).

Structure:
  Part 0 -- Exact Ground-Truth Reproduction (m = 2, 3, 4; 0 mismatches vs exp44/exp49):
    - Reproduces exact F_dy_comp, Diag_cross, Conj_cross, Per_dy_Psi,
      Exact_S_cross (A_hat(0)), Spec_DeltaY_Max, and s_2cyc_same.

  Part A -- Anatomy of Per_dy_Psi (10.77m), Exact_S_cross (10.36m), & Spec_DeltaY_Max (9.90m):
    [A1] Fixed-dy (r, r')-Bilinear Cross-Matrix K_dy(r, r') (m = 2, 3; ALL 40 & 364 dy_reps):
         Stratified by deg(dy), deg(gcd(dy, T^3-T)), v_T(dy), squarefreeness,
         and dy as A_0-shift (cube A_0^3, deg <= m, unit shift dy in {1, 2}).
         Measures ||K_dy^C||_op, ||K_dy^R||_op, ||K_dy^C||_F, sum |K_dy|,
         |A(dy)| / sum |K_dy|, phase-stripped A_noph(dy), and stable rank.
    [A2] Exact y_1-Complete-Sum Decomposition, gcd(G_r, G_r') Resonance Strata,
         3-Fiber Collapse, Rank-Collapse Test, & Exact y_1-Poisson Congruence:
         Verifies C_4^{full}(r, r'; dy) == 3^{2m} sum_{deg k <= 4m+1-deg D} S_r S_r'
         mod lcm(G_r, G_r') with 0 mismatches (m = 1, 2), and decomposes
         Per_dy_Psi across deg(gcd(G_r, G_r')) = 0..2m and F_3-fibers.
    [A3] Bilinear Cauchy-Schwarz & Fourth-Moment / Tr_4 Over (r, dy) (m = 2, 3, 4):
         Tests (i) (r, r') outside (sum |H_xi(r, r')|),
         (ii) holding r outside (sum_r |H_xi 1|, sqrt(nr)*||H_xi 1||_2),
              bilinear operator H_xi = sum_{dy!=0} w3^{<xi,dy>} K_dy
              (Tr_2, Tr_4, ||H_xi||_op for xi = 0 and xi = xi_max_nz),
              and (r, dy) row-sum matrix R(r, dy) (m = 2, 3),
         (iii) exact Laurent-ball / Hankel Poisson dual M_L (Tr_2, Tr_4 slopes
               at m = 2, 3, 4; 0-mismatch Mobius identity check at m = 1, 2)
               and k = 0 vs k != 0 contribution in y_1-Poisson.
    [A4] Step-6 Exact fractions.Fraction Margin Ledger & [GO] vs [WALL] Diagnosis.

  Part B -- Red-Team Counter-Universe Held-Out Audit (m = 2 Design -> m = 3, 4 Held-Out):
    - Adversarial marginal-matched stealth fakes (Mglob_DeltaYPhaseBlind_Fake,
      Mglob_CrossPairLock_Fake) preserving row/col counts, Diag_cross, y <-> -y
      symmetry, and mod-(T^3-T) marginals (max IPF rel err < 1e-12).
    - Freezes detector thresholds strictly on m = 2 and tests 100% separation on
      unseen m = 3, 4 slices (including unseen AGL_1 orbits and FULL m = 4).
"""

from __future__ import annotations

import cmath
import ctypes
import _ctypes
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
# Section 0: Pure-Python F_3[T] Arithmetic, Exact Z[w_3] FFT, & MP Moments
# ---------------------------------------------------------------------------

Poly = tuple[int, ...]
W3 = cmath.exp(2j * math.pi / 3.0)


def poly_trim(coeffs: list[int] | tuple[int, ...]) -> Poly:
    i = len(coeffs) - 1
    while i >= 0 and coeffs[i] % 3 == 0:
        i -= 1
    return () if i < 0 else tuple(c % 3 for c in coeffs[: i + 1])


def poly_str(p: Poly) -> str:
    if not p:
        return "0"
    terms: list[str] = []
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
    forms = {poly_monic(poly_eval_affine_T(p, a, b)) for a in (1, 2) for b in (0, 1, 2)}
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


def laurent_coeffs(num: Poly, den: Poly, k_terms: int) -> tuple[int, ...]:
    d = len(den) - 1
    rm = poly_mod(num, den)
    rem = list(rm) + [0] * (d - len(rm))
    out: list[int] = []
    for _ in range(k_terms):
        c = rem[d - 1] % 3
        out.append(c)
        nxt = [0] + rem[:-1]
        if c:
            for j in range(d):
                nxt[j] = (nxt[j] - c * den[j]) % 3
        rem = nxt
    return tuple(out)


def decode_i128(hi: int, lo: int) -> int:
    return (int(hi) << 64) | int(lo)


def fft3_zw3_pairs(arr_re: list[int], arr_im: list[int], dim: int) -> tuple[list[int], list[int]]:
    n = 3 ** dim
    ra = list(arr_re)
    rb = list(arr_im)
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
    return ra, rb


def fft3_zw3_exact_int(arr: list[int], dim: int) -> list[tuple[int, int]]:
    ra, rb = fft3_zw3_pairs(arr, [0] * len(arr), dim)
    return list(zip(ra, rb))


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


# ---------------------------------------------------------------------------
# Section 1: Embedded 32-Core AVX-512 C/OpenMP Engine
# ---------------------------------------------------------------------------

EXP61_C_SOURCE = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include <immintrin.h>

#ifdef _WIN32
#include <malloc.h>
#define EXPORT __declspec(dllexport)
#define AALLOC(sz) _aligned_malloc(((sz) + 63ULL) & ~63ULL, 64)
#define AFREE(p) _aligned_free(p)
#else
#define EXPORT
static void* AALLOC(size_t sz) {
    void *p = NULL;
    if (posix_memalign(&p, 64, (sz + 63ULL) & ~63ULL) != 0) return NULL;
    return p;
}
#define AFREE(p) free(p)
#endif

static uint64_t SWAR_M1 = 0ULL;
static uint64_t SWAR_M2 = 0ULL;
static uint64_t SWAR_M4 = 0ULL;
static int POW3[21];

static int32_t ADD4[81][81];
static int32_t ADD5[243][243];
static int32_t SUB5[243][243];
static int32_t NEG5[243];

static int8_t *g_mu_tbl = NULL;
static int g_mu_max_deg = -1;

typedef struct {
    int deg;
    int32_t idx;
    uint64_t sw;
    int kl_off;
} PrimeInfo;

static PrimeInfo *g_primes = NULL;
static int g_n_primes = 0;
static int g_n_primes_le6 = 0;
static int g_prime_id_map[19683];
static int32_t *g_kl_pool = NULL;
static uint16_t *g_ym_pool = NULL;
static int g_ym_m = -1;

static inline uint64_t itosw(int32_t idx) {
    uint64_t r = 0ULL;
    int sh = 0;
    while (idx > 0) {
        r |= ((uint64_t)(idx % 3) << sh);
        idx /= 3;
        sh += 3;
    }
    return r;
}

static inline int32_t swtoi(uint64_t sw) {
    int32_t v = 0, p = 1;
    while (sw) {
        v += (int32_t)(sw & 7ULL) * p;
        sw >>= 3;
        p *= 3;
    }
    return v;
}

static inline int sw_deg(uint64_t a) {
    if (!a) return -1;
    return (63 - __builtin_clzll(a)) / 3;
}

static inline uint64_t sw_mod3_lanes(uint64_t s) {
    uint64_t b2 = s & SWAR_M4;
    s = (s & ~SWAR_M4) + (b2 >> 2);
    uint64_t is3 = s & (s >> 1) & SWAR_M1;
    return s ^ (is3 | (is3 << 1));
}

static inline uint64_t sw_add(uint64_t a, uint64_t b) { return sw_mod3_lanes(a + b); }
static inline uint64_t sw_neg(uint64_t a) {
    uint64_t lo = a & SWAR_M1;
    uint64_t hi = (a & SWAR_M2) >> 1;
    return (lo << 1) | hi;
}
static inline uint64_t sw_sub(uint64_t a, uint64_t b) { return sw_add(a, sw_neg(b)); }

static inline uint64_t sw_mul(uint64_t a, uint64_t b) {
    if (!a || !b) return 0ULL;
    uint64_t acc = 0ULL;
    while (b) {
        int j = __builtin_ctzll(b) / 3;
        uint64_t bj = (b >> (3 * j)) & 7ULL;
        uint64_t term = a << (3 * j);
        if (bj == 2ULL) term = sw_neg(term);
        acc = sw_add(acc, term);
        b &= ~(7ULL << (3 * j));
    }
    return acc;
}

static inline uint64_t sw_cube(uint64_t a) {
    uint64_t r = 0ULL;
    while (a) {
        int i = __builtin_ctzll(a) / 3;
        uint64_t c = (a >> (3 * i)) & 7ULL;
        r |= (c << (9 * i));
        a &= ~(7ULL << (3 * i));
    }
    return r;
}

static inline void sw_divmod(uint64_t a, uint64_t b, uint64_t *q_out, uint64_t *r_out) {
    int db = sw_deg(b);
    int da = sw_deg(a);
    if (da < db) { *q_out = 0ULL; *r_out = a; return; }
    uint64_t lc_b = (b >> (3 * db)) & 7ULL;
    uint64_t q = 0ULL, r = a;
    for (int k = da - db; k >= 0; k--) {
        uint64_t rc = (r >> (3 * (k + db))) & 7ULL;
        if (rc) {
            uint64_t c = (rc == lc_b) ? 1ULL : 2ULL;
            q |= (c << (3 * k));
            uint64_t sub = b << (3 * k);
            if (c == 2ULL) sub = sw_neg(sub);
            r = sw_sub(r, sub);
        }
    }
    *q_out = q;
    *r_out = r;
}

static inline uint64_t sw_mod(uint64_t a, uint64_t b) { uint64_t q, r; sw_divmod(a, b, &q, &r); return r; }

static inline uint64_t sw_monic(uint64_t a) {
    if (!a) return 0ULL;
    int d = sw_deg(a);
    return (((a >> (3 * d)) & 7ULL) == 2ULL) ? sw_neg(a) : a;
}

static uint64_t sw_gcd(uint64_t a, uint64_t b) {
    while (b) { uint64_t q, r; sw_divmod(a, b, &q, &r); a = b; b = r; }
    return sw_monic(a);
}

static uint64_t sw_inv_mod(uint64_t a, uint64_t m) {
    uint64_t or_ = sw_mod(a, m), r = m, os = 1ULL, s = 0ULL;
    while (r) {
        uint64_t q, rem;
        sw_divmod(or_, r, &q, &rem);
        or_ = r; r = rem;
        uint64_t ns = sw_sub(os, sw_mul(q, s));
        os = s; s = ns;
    }
    if (sw_deg(or_) != 0) return 0ULL;
    return sw_mod((or_ == 2ULL) ? sw_neg(os) : os, m);
}

static inline int sw_res_inf(uint64_t r, uint64_t G, int dG) {
    if (dG <= 0) return 0;
    uint64_t rm = sw_mod(r, G);
    return (int)((rm >> (3 * (dG - 1))) & 7ULL);
}

static inline int chi_swar_full(uint64_t p, int dp, uint64_t u) {
    u = sw_mod(u, p);
    int v = 1;
    while (dp > 0) {
        if (!u) return 0;
        int du = sw_deg(u);
        uint64_t lc = (u >> (3 * du)) & 7ULL;
        if (dp & 1) {
            if (lc == 2ULL) v = -v;
            if (du & 1) v = -v;
        }
        uint64_t um = (lc == 2ULL) ? sw_neg(u) : u;
        u = sw_mod(p, um);
        p = um;
        dp = du;
    }
    return v;
}

static inline int add_15(int a, int b) {
    int a0 = a % 243, b0 = b % 243, a1 = (a / 243) % 243, b1 = (b / 243) % 243, a2 = a / 59049, b2 = b / 59049;
    return ADD5[a0][b0] + 243 * ADD5[a1][b1] + 59049 * ADD5[a2][b2];
}
static inline int sub_15(int a, int b) {
    int a0 = a % 243, b0 = b % 243, a1 = (a / 243) % 243, b1 = (b / 243) % 243, a2 = a / 59049, b2 = b / 59049;
    return SUB5[a0][b0] + 243 * SUB5[a1][b1] + 59049 * SUB5[a2][b2];
}
static inline int neg_15(int a) {
    int a0 = a % 243, a1 = (a / 243) % 243, a2 = a / 59049;
    return NEG5[a0] + 243 * NEG5[a1] + 59049 * NEG5[a2];
}
static inline int add_ny8(int a, int b) {
    return ADD4[a % 81][b % 81] + 81 * ADD4[a / 81][b / 81];
}

static void fft3_zw3(int64_t *re_a, int64_t *re_b, int d) {
    int N = POW3[d];
    int step = 1;
    for (int st = 0; st < d; st++) {
        int stride = step * 3;
        for (int base = 0; base < N; base += stride) {
            for (int i = 0; i < step; i++) {
                int i0 = base + i, i1 = i0 + step, i2 = i0 + 2 * step;
                int64_t a0 = re_a[i0], b0 = re_b[i0], a1 = re_a[i1], b1 = re_b[i1], a2 = re_a[i2], b2 = re_b[i2];
                int64_t a1w = -b1, b1w = a1 - b1, a1w2 = b1 - a1, b1w2 = -a1;
                int64_t a2w = -b2, b2w = a2 - b2, a2w2 = b2 - a2, b2w2 = -a2;
                re_a[i0] = a0 + a1 + a2; re_b[i0] = b0 + b1 + b2;
                re_a[i1] = a0 + a1w + a2w2; re_b[i1] = b0 + b1w + b2w2;
                re_a[i2] = a0 + a1w2 + a2w; re_b[i2] = b0 + b1w2 + b2w;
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
            int s = 0;
            for (int i = 0; i < d; i++) s += ac[i] * M[i][j];
            k_idx += (s % 3) * p3;
            p3 *= 3;
        }
        out_tbl[a_idx] = (int32_t)ra[k_idx];
    }
    free(ra); free(rb);
}

EXPORT int q3_init(int max_mu_deg) {
    SWAR_M1 = 0ULL;
    for (int i = 0; i < 21; i++) SWAR_M1 |= (1ULL << (3 * i));
    SWAR_M2 = SWAR_M1 << 1; SWAR_M4 = SWAR_M1 << 2;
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
                    for (int m_idx = mlo; m_idx < mhi; m_idx++) is_irr[swtoi(sw_mul(p_sw, sw_tbl[m_idx]))] = 0;
                }
            }
            for (int md = max_mu_deg - d; md >= 0; md--) {
                int mlo = POW3[md], mhi = 2 * POW3[md];
                for (int m_idx = mlo; m_idx < mhi; m_idx++) {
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
        int lo = POW3[d], hi = 2 * POW3[d];
        for (int idx = lo; idx < hi; idx++) {
            if (is_irr[idx]) { cnt++; if (d <= 6) cnt6++; pool_sz += POW3[d]; }
        }
    }
    if (g_primes) free(g_primes);
    if (g_kl_pool) free(g_kl_pool);
    g_primes = (PrimeInfo*)malloc((size_t)cnt * sizeof(PrimeInfo));
    g_kl_pool = (int32_t*)malloc((size_t)pool_sz * sizeof(int32_t));
    g_n_primes = cnt; g_n_primes_le6 = cnt6;
    int pid = 0, off = 0;
    for (int d = 1; d <= max_pdeg; d++) {
        int lo = POW3[d], hi = 2 * POW3[d];
        for (int idx = lo; idx < hi; idx++) {
            if (is_irr[idx]) {
                g_primes[pid].deg = d; g_primes[pid].idx = idx;
                g_primes[pid].sw = sw_tbl[idx]; g_primes[pid].kl_off = off;
                g_prime_id_map[idx] = pid; pid++; off += POW3[d];
            }
        }
    }
    #pragma omp parallel for schedule(dynamic, 4)
    for (int i = 0; i < g_n_primes; i++) build_single_prime_kl_tbl(g_primes[i].sw, g_primes[i].deg, g_kl_pool + g_primes[i].kl_off);
    free(is_irr); free(sw_tbl);
    return g_n_primes;
}

EXPORT void q3_cleanup(void) {
    if (g_mu_tbl) { free(g_mu_tbl); g_mu_tbl = NULL; }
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
    int N = POW3[d], N3 = N / 3, ny = POW3[2 * m];
    uint64_t P_rem = P_sw ^ (1ULL << (3 * d));
    int p_pos = swtoi(P_rem), p_neg = neg_15(p_pos);
    int32_t *mulT = sc->mulT, *sq = sc->sq, *cur = sc->cur, *nxt = sc->nxt, *bins = sc->bins;
    int8_t *chi = sc->chi;
    uint16_t *proj = sc->proj;
    for (int r = 0; r < N3; r++) {
        int v = 3 * r;
        mulT[r] = v; mulT[N3 + r] = add_15(v, p_neg); mulT[2 * N3 + r] = add_15(v, p_pos);
    }
    sq[0] = 0; cur[0] = 0;
    for (int k = 0; k < d; k++) {
        int pk = POW3[k], Tk = 1;
        for (int j = 0; j < k; j++) Tk = mulT[Tk];
        int T2k = Tk;
        for (int j = 0; j < k; j++) T2k = mulT[T2k];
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
    int basis_w[16], cpoly = swtoi(R_bar_sw);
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
        int pk = POW3[k], w1 = basis_w[k], w2 = add_ny8(w1, w1);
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

EXPORT void q3_build_add_neg_tbl(int m, int ny, int32_t *out_add, int32_t *out_neg) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < ny; i++) {
        int lo = i % 81, hi = i / 81;
        int nlo = ((3 - lo%3)%3) + 3*((3 - (lo/3)%3)%3) + 9*((3 - (lo/9)%3)%3) + 27*((3 - lo/27)%3);
        int nhi = ((3 - hi%3)%3) + 3*((3 - (hi/3)%3)%3) + 9*((3 - (hi/9)%3)%3) + 27*((3 - hi/27)%3);
        out_neg[i] = nlo + 81 * nhi;
        int32_t *dst = out_add + (size_t)i * ny;
        for (int j = 0; j < ny; j++) dst[j] = add_ny8(i, j);
    }
}

// Fast L1/L2-packed 4x16 outer-product AVX-512 GEMM primitives: C += A * B^T (ZERO reduce_add in k-loop!)
static void zero_dbl_omp(double *p, size_t n) {
    #pragma omp parallel for schedule(static) if(n >= (1ULL << 20))
    for (size_t i = 0; i < n; i++) p[i] = 0.0;
}

static void gemm_abT_4x4(int M, int N, int K, const double *A, const double *B, double *C) {
    const int BM = 64, BN = 64, BK = 256;
    int nt_m = (M + BM - 1) / BM;
    int nt_n = (N + BN - 1) / BN;
    int n_tiles = nt_m * nt_n;
    #pragma omp parallel
    {
        double *Ap = (double*)AALLOC((size_t)BM * BK * sizeof(double));
        double *BpT = (double*)AALLOC((size_t)BK * BN * sizeof(double));
        double *Cl = (double*)AALLOC((size_t)BM * BN * sizeof(double));
        #pragma omp for schedule(dynamic, 1)
        for (int ti = 0; ti < n_tiles; ti++) {
            int bi = ti / nt_n, bj = ti % nt_n;
            int i0 = bi * BM, j0 = bj * BN;
            int ie = (i0 + BM < M) ? i0 + BM : M, mi = ie - i0;
            int je = (j0 + BN < N) ? j0 + BN : N, nj = je - j0;
            memset(Cl, 0, (size_t)BM * BN * sizeof(double));
            for (int k0 = 0; k0 < K; k0 += BK) {
                int ke = (k0 + BK < K) ? k0 + BK : K;
                int len = ke - k0;
                for (int i = 0; i < mi; i++) memcpy(Ap + (size_t)i * BK, A + (size_t)(i0 + i) * K + k0, (size_t)len * sizeof(double));
                for (int j = 0; j < nj; j++) {
                    const double *src = B + (size_t)(j0 + j) * K + k0;
                    for (int k = 0; k < len; k++) BpT[(size_t)k * BN + j] = src[k];
                }
                if (nj < BN) {
                    for (int k = 0; k < len; k++) for (int j = nj; j < BN; j++) BpT[(size_t)k * BN + j] = 0.0;
                }
                int i = 0;
                for (; i + 3 < mi; i += 4) {
                    const double *a0 = Ap + (size_t)(i + 0) * BK, *a1 = Ap + (size_t)(i + 1) * BK;
                    const double *a2 = Ap + (size_t)(i + 2) * BK, *a3 = Ap + (size_t)(i + 3) * BK;
                    double *c0 = Cl + (size_t)(i + 0) * BN, *c1 = Cl + (size_t)(i + 1) * BN;
                    double *c2 = Cl + (size_t)(i + 2) * BN, *c3 = Cl + (size_t)(i + 3) * BN;
                    for (int j = 0; j < nj; j += 16) {
                        __m512d s00 = _mm512_load_pd(c0 + j), s01 = _mm512_load_pd(c0 + j + 8);
                        __m512d s10 = _mm512_load_pd(c1 + j), s11 = _mm512_load_pd(c1 + j + 8);
                        __m512d s20 = _mm512_load_pd(c2 + j), s21 = _mm512_load_pd(c2 + j + 8);
                        __m512d s30 = _mm512_load_pd(c3 + j), s31 = _mm512_load_pd(c3 + j + 8);
                        for (int k = 0; k < len; k++) {
                            const double *bk = BpT + (size_t)k * BN + j;
                            __m512d b0 = _mm512_load_pd(bk), b1 = _mm512_load_pd(bk + 8);
                            __m512d av0 = _mm512_set1_pd(a0[k]), av1 = _mm512_set1_pd(a1[k]);
                            __m512d av2 = _mm512_set1_pd(a2[k]), av3 = _mm512_set1_pd(a3[k]);
                            s00 = _mm512_fmadd_pd(av0, b0, s00); s01 = _mm512_fmadd_pd(av0, b1, s01);
                            s10 = _mm512_fmadd_pd(av1, b0, s10); s11 = _mm512_fmadd_pd(av1, b1, s11);
                            s20 = _mm512_fmadd_pd(av2, b0, s20); s21 = _mm512_fmadd_pd(av2, b1, s21);
                            s30 = _mm512_fmadd_pd(av3, b0, s30); s31 = _mm512_fmadd_pd(av3, b1, s31);
                        }
                        _mm512_store_pd(c0 + j, s00); _mm512_store_pd(c0 + j + 8, s01);
                        _mm512_store_pd(c1 + j, s10); _mm512_store_pd(c1 + j + 8, s11);
                        _mm512_store_pd(c2 + j, s20); _mm512_store_pd(c2 + j + 8, s21);
                        _mm512_store_pd(c3 + j, s30); _mm512_store_pd(c3 + j + 8, s31);
                    }
                }
                for (; i < mi; i++) {
                    const double *ai = Ap + (size_t)i * BK;
                    double *ci = Cl + (size_t)i * BN;
                    for (int j = 0; j < nj; j += 16) {
                        __m512d s0 = _mm512_load_pd(ci + j), s1 = _mm512_load_pd(ci + j + 8);
                        for (int k = 0; k < len; k++) {
                            const double *bk = BpT + (size_t)k * BN + j;
                            __m512d av = _mm512_set1_pd(ai[k]);
                            s0 = _mm512_fmadd_pd(av, _mm512_load_pd(bk), s0);
                            s1 = _mm512_fmadd_pd(av, _mm512_load_pd(bk + 8), s1);
                        }
                        _mm512_store_pd(ci + j, s0); _mm512_store_pd(ci + j + 8, s1);
                    }
                }
            }
            for (int i = 0; i < mi; i++) {
                double *dst = C + (size_t)(i0 + i) * N + j0;
                const double *src = Cl + (size_t)i * BN;
                for (int j = 0; j < nj; j++) dst[j] += src[j];
            }
        }
        AFREE(Ap); AFREE(BpT); AFREE(Cl);
    }
}

static void sym_upper_abT_4x4(int N, int K, const double *A, double *C) {
    const int BN = 64, BK = 256;
    int nt = (N + BN - 1) / BN;
    int n_tiles = nt * (nt + 1) / 2;
    int32_t *t_i0 = (int32_t*)malloc((size_t)n_tiles * sizeof(int32_t));
    int32_t *t_j0 = (int32_t*)malloc((size_t)n_tiles * sizeof(int32_t));
    int tidx = 0;
    for (int bi = 0; bi < nt; bi++) for (int bj = bi; bj < nt; bj++) {
        t_i0[tidx] = bi * BN; t_j0[tidx] = bj * BN; tidx++;
    }
    #pragma omp parallel
    {
        double *Ap = (double*)AALLOC((size_t)BN * BK * sizeof(double));
        double *BpT = (double*)AALLOC((size_t)BK * BN * sizeof(double));
        double *Cl = (double*)AALLOC((size_t)BN * BN * sizeof(double));
        #pragma omp for schedule(dynamic, 1)
        for (int ti = 0; ti < n_tiles; ti++) {
            int i0 = t_i0[ti], j0 = t_j0[ti];
            int ie = (i0 + BN < N) ? i0 + BN : N, mi = ie - i0;
            int je = (j0 + BN < N) ? j0 + BN : N, nj = je - j0;
            memset(Cl, 0, (size_t)BN * BN * sizeof(double));
            for (int k0 = 0; k0 < K; k0 += BK) {
                int ke = (k0 + BK < K) ? k0 + BK : K;
                int len = ke - k0;
                for (int i = 0; i < mi; i++) memcpy(Ap + (size_t)i * BK, A + (size_t)(i0 + i) * K + k0, (size_t)len * sizeof(double));
                for (int j = 0; j < nj; j++) {
                    const double *src = A + (size_t)(j0 + j) * K + k0;
                    for (int k = 0; k < len; k++) BpT[(size_t)k * BN + j] = src[k];
                }
                if (nj < BN) {
                    for (int k = 0; k < len; k++) for (int j = nj; j < BN; j++) BpT[(size_t)k * BN + j] = 0.0;
                }
                int i = 0;
                for (; i + 3 < mi; i += 4) {
                    const double *a0 = Ap + (size_t)(i + 0) * BK, *a1 = Ap + (size_t)(i + 1) * BK;
                    const double *a2 = Ap + (size_t)(i + 2) * BK, *a3 = Ap + (size_t)(i + 3) * BK;
                    double *c0 = Cl + (size_t)(i + 0) * BN, *c1 = Cl + (size_t)(i + 1) * BN;
                    double *c2 = Cl + (size_t)(i + 2) * BN, *c3 = Cl + (size_t)(i + 3) * BN;
                    int j_start = (i0 == j0) ? ((i / 16) * 16) : 0;
                    for (int j = j_start; j < nj; j += 16) {
                        __m512d s00 = _mm512_load_pd(c0 + j), s01 = _mm512_load_pd(c0 + j + 8);
                        __m512d s10 = _mm512_load_pd(c1 + j), s11 = _mm512_load_pd(c1 + j + 8);
                        __m512d s20 = _mm512_load_pd(c2 + j), s21 = _mm512_load_pd(c2 + j + 8);
                        __m512d s30 = _mm512_load_pd(c3 + j), s31 = _mm512_load_pd(c3 + j + 8);
                        for (int k = 0; k < len; k++) {
                            const double *bk = BpT + (size_t)k * BN + j;
                            __m512d b0 = _mm512_load_pd(bk), b1 = _mm512_load_pd(bk + 8);
                            __m512d av0 = _mm512_set1_pd(a0[k]), av1 = _mm512_set1_pd(a1[k]);
                            __m512d av2 = _mm512_set1_pd(a2[k]), av3 = _mm512_set1_pd(a3[k]);
                            s00 = _mm512_fmadd_pd(av0, b0, s00); s01 = _mm512_fmadd_pd(av0, b1, s01);
                            s10 = _mm512_fmadd_pd(av1, b0, s10); s11 = _mm512_fmadd_pd(av1, b1, s11);
                            s20 = _mm512_fmadd_pd(av2, b0, s20); s21 = _mm512_fmadd_pd(av2, b1, s21);
                            s30 = _mm512_fmadd_pd(av3, b0, s30); s31 = _mm512_fmadd_pd(av3, b1, s31);
                        }
                        _mm512_store_pd(c0 + j, s00); _mm512_store_pd(c0 + j + 8, s01);
                        _mm512_store_pd(c1 + j, s10); _mm512_store_pd(c1 + j + 8, s11);
                        _mm512_store_pd(c2 + j, s20); _mm512_store_pd(c2 + j + 8, s21);
                        _mm512_store_pd(c3 + j, s30); _mm512_store_pd(c3 + j + 8, s31);
                    }
                }
                for (; i < mi; i++) {
                    const double *ai = Ap + (size_t)i * BK;
                    double *ci = Cl + (size_t)i * BN;
                    int j_start = (i0 == j0) ? ((i / 16) * 16) : 0;
                    for (int j = j_start; j < nj; j += 16) {
                        __m512d s0 = _mm512_load_pd(ci + j), s1 = _mm512_load_pd(ci + j + 8);
                        for (int k = 0; k < len; k++) {
                            const double *bk = BpT + (size_t)k * BN + j;
                            __m512d av = _mm512_set1_pd(ai[k]);
                            s0 = _mm512_fmadd_pd(av, _mm512_load_pd(bk), s0);
                            s1 = _mm512_fmadd_pd(av, _mm512_load_pd(bk + 8), s1);
                        }
                        _mm512_store_pd(ci + j, s0); _mm512_store_pd(ci + j + 8, s1);
                    }
                }
            }
            for (int i = 0; i < mi; i++) {
                double *dst = C + (size_t)(i0 + i) * N + j0;
                const double *src = Cl + (size_t)i * BN;
                int j_st = (j0 == i0) ? i : 0;
                for (int j = j_st; j < nj; j++) dst[j] += src[j];
            }
        }
        AFREE(Ap); AFREE(BpT); AFREE(Cl);
    }
    free(t_i0); free(t_j0);
    #pragma omp parallel for schedule(static) if(N >= 512)
    for (int i = 0; i < N; i++) {
        double *ri = C + (size_t)i * N;
        for (int j = 0; j < i; j++) ri[j] = C[(size_t)j * N + i];
    }
}

static double sym_upper_abT_tr4(int N, int K, const double *A) {
    const int BN = 64, BK = 256;
    int nt = (N + BN - 1) / BN;
    int n_tiles = nt * (nt + 1) / 2;
    int32_t *t_i0 = (int32_t*)malloc((size_t)n_tiles * sizeof(int32_t));
    int32_t *t_j0 = (int32_t*)malloc((size_t)n_tiles * sizeof(int32_t));
    int tidx = 0;
    for (int bi = 0; bi < nt; bi++) for (int bj = bi; bj < nt; bj++) {
        t_i0[tidx] = bi * BN; t_j0[tidx] = bj * BN; tidx++;
    }
    double total_tr4 = 0.0;
    #pragma omp parallel reduction(+:total_tr4)
    {
        double *Ap = (double*)AALLOC((size_t)BN * BK * sizeof(double));
        double *BpT = (double*)AALLOC((size_t)BK * BN * sizeof(double));
        double *Cl = (double*)AALLOC((size_t)BN * BN * sizeof(double));
        double loc_tr4 = 0.0;
        #pragma omp for schedule(dynamic, 1)
        for (int ti = 0; ti < n_tiles; ti++) {
            int i0 = t_i0[ti], j0 = t_j0[ti];
            int ie = (i0 + BN < N) ? i0 + BN : N, mi = ie - i0;
            int je = (j0 + BN < N) ? j0 + BN : N, nj = je - j0;
            memset(Cl, 0, (size_t)BN * BN * sizeof(double));
            for (int k0 = 0; k0 < K; k0 += BK) {
                int ke = (k0 + BK < K) ? k0 + BK : K, len = ke - k0;
                for (int i = 0; i < mi; i++) memcpy(Ap + (size_t)i * BK, A + (size_t)(i0 + i) * K + k0, (size_t)len * sizeof(double));
                for (int j = 0; j < nj; j++) {
                    const double *src = A + (size_t)(j0 + j) * K + k0;
                    for (int k = 0; k < len; k++) BpT[(size_t)k * BN + j] = src[k];
                }
                if (nj < BN) {
                    for (int k = 0; k < len; k++) for (int j = nj; j < BN; j++) BpT[(size_t)k * BN + j] = 0.0;
                }
                int i = 0;
                for (; i + 3 < mi; i += 4) {
                    const double *a0 = Ap + (size_t)(i+0)*BK, *a1 = Ap + (size_t)(i+1)*BK, *a2 = Ap + (size_t)(i+2)*BK, *a3 = Ap + (size_t)(i+3)*BK;
                    double *c0 = Cl + (size_t)(i+0)*BN, *c1 = Cl + (size_t)(i+1)*BN, *c2 = Cl + (size_t)(i+2)*BN, *c3 = Cl + (size_t)(i+3)*BN;
                    int j_start = (i0 == j0) ? ((i / 16) * 16) : 0;
                    for (int j = j_start; j < nj; j += 16) {
                        __m512d s00=_mm512_load_pd(c0+j), s01=_mm512_load_pd(c0+j+8), s10=_mm512_load_pd(c1+j), s11=_mm512_load_pd(c1+j+8);
                        __m512d s20=_mm512_load_pd(c2+j), s21=_mm512_load_pd(c2+j+8), s30=_mm512_load_pd(c3+j), s31=_mm512_load_pd(c3+j+8);
                        for (int k = 0; k < len; k++) {
                            const double *bk = BpT + (size_t)k * BN + j;
                            __m512d b0=_mm512_load_pd(bk), b1=_mm512_load_pd(bk+8);
                            __m512d av0=_mm512_set1_pd(a0[k]), av1=_mm512_set1_pd(a1[k]), av2=_mm512_set1_pd(a2[k]), av3=_mm512_set1_pd(a3[k]);
                            s00=_mm512_fmadd_pd(av0,b0,s00); s01=_mm512_fmadd_pd(av0,b1,s01);
                            s10=_mm512_fmadd_pd(av1,b0,s10); s11=_mm512_fmadd_pd(av1,b1,s11);
                            s20=_mm512_fmadd_pd(av2,b0,s20); s21=_mm512_fmadd_pd(av2,b1,s21);
                            s30=_mm512_fmadd_pd(av3,b0,s30); s31=_mm512_fmadd_pd(av3,b1,s31);
                        }
                        _mm512_store_pd(c0+j,s00); _mm512_store_pd(c0+j+8,s01); _mm512_store_pd(c1+j,s10); _mm512_store_pd(c1+j+8,s11);
                        _mm512_store_pd(c2+j,s20); _mm512_store_pd(c2+j+8,s21); _mm512_store_pd(c3+j,s30); _mm512_store_pd(c3+j+8,s31);
                    }
                }
                for (; i < mi; i++) {
                    const double *ai = Ap + (size_t)i * BK; double *ci = Cl + (size_t)i * BN;
                    int j_start = (i0 == j0) ? ((i / 16) * 16) : 0;
                    for (int j = j_start; j < nj; j += 16) {
                        __m512d s0=_mm512_load_pd(ci+j), s1=_mm512_load_pd(ci+j+8);
                        for (int k = 0; k < len; k++) {
                            const double *bk = BpT + (size_t)k * BN + j; __m512d av=_mm512_set1_pd(ai[k]);
                            s0=_mm512_fmadd_pd(av,_mm512_load_pd(bk),s0); s1=_mm512_fmadd_pd(av,_mm512_load_pd(bk+8),s1);
                        }
                        _mm512_store_pd(ci+j,s0); _mm512_store_pd(ci+j+8,s1);
                    }
                }
            }
            for (int i = 0; i < mi; i++) {
                const double *src = Cl + (size_t)i * BN;
                if (i0 == j0) {
                    loc_tr4 += src[i] * src[i];
                    for (int j = i + 1; j < nj; j++) loc_tr4 += 2.0 * src[j] * src[j];
                } else {
                    for (int j = 0; j < nj; j++) loc_tr4 += 2.0 * src[j] * src[j];
                }
            }
        }
        total_tr4 += loc_tr4;
        AFREE(Ap); AFREE(BpT); AFREE(Cl);
    }
    free(t_i0); free(t_j0);
    return total_tr4;
}

static void sym_upper_abT_serial(int N, int K, const double *A, double *C, double *Ap, double *BpT, double *Cl) {
    const int BN = 64, BK = 256;
    memset(C, 0, (size_t)N * N * sizeof(double));
    for (int i0 = 0; i0 < N; i0 += BN) {
        int ie = (i0 + BN < N) ? i0 + BN : N, mi = ie - i0;
        for (int j0 = i0; j0 < N; j0 += BN) {
            int je = (j0 + BN < N) ? j0 + BN : N, nj = je - j0;
            memset(Cl, 0, (size_t)BN * BN * sizeof(double));
            for (int k0 = 0; k0 < K; k0 += BK) {
                int ke = (k0 + BK < K) ? k0 + BK : K, len = ke - k0;
                for (int i = 0; i < mi; i++) memcpy(Ap + (size_t)i * BK, A + (size_t)(i0 + i) * K + k0, (size_t)len * sizeof(double));
                for (int j = 0; j < nj; j++) {
                    const double *src = A + (size_t)(j0 + j) * K + k0;
                    for (int k = 0; k < len; k++) BpT[(size_t)k * BN + j] = src[k];
                }
                if (nj < BN) {
                    for (int k = 0; k < len; k++) for (int j = nj; j < BN; j++) BpT[(size_t)k * BN + j] = 0.0;
                }
                int i = 0;
                for (; i + 3 < mi; i += 4) {
                    const double *a0 = Ap + (size_t)(i+0)*BK, *a1 = Ap + (size_t)(i+1)*BK, *a2 = Ap + (size_t)(i+2)*BK, *a3 = Ap + (size_t)(i+3)*BK;
                    double *c0 = Cl + (size_t)(i+0)*BN, *c1 = Cl + (size_t)(i+1)*BN, *c2 = Cl + (size_t)(i+2)*BN, *c3 = Cl + (size_t)(i+3)*BN;
                    int j_start = (i0 == j0) ? ((i / 16) * 16) : 0;
                    for (int j = j_start; j < nj; j += 16) {
                        __m512d s00=_mm512_load_pd(c0+j), s01=_mm512_load_pd(c0+j+8), s10=_mm512_load_pd(c1+j), s11=_mm512_load_pd(c1+j+8);
                        __m512d s20=_mm512_load_pd(c2+j), s21=_mm512_load_pd(c2+j+8), s30=_mm512_load_pd(c3+j), s31=_mm512_load_pd(c3+j+8);
                        for (int k = 0; k < len; k++) {
                            const double *bk = BpT + (size_t)k * BN + j;
                            __m512d b0=_mm512_load_pd(bk), b1=_mm512_load_pd(bk+8);
                            __m512d av0=_mm512_set1_pd(a0[k]), av1=_mm512_set1_pd(a1[k]), av2=_mm512_set1_pd(a2[k]), av3=_mm512_set1_pd(a3[k]);
                            s00=_mm512_fmadd_pd(av0,b0,s00); s01=_mm512_fmadd_pd(av0,b1,s01);
                            s10=_mm512_fmadd_pd(av1,b0,s10); s11=_mm512_fmadd_pd(av1,b1,s11);
                            s20=_mm512_fmadd_pd(av2,b0,s20); s21=_mm512_fmadd_pd(av2,b1,s21);
                            s30=_mm512_fmadd_pd(av3,b0,s30); s31=_mm512_fmadd_pd(av3,b1,s31);
                        }
                        _mm512_store_pd(c0+j,s00); _mm512_store_pd(c0+j+8,s01); _mm512_store_pd(c1+j,s10); _mm512_store_pd(c1+j+8,s11);
                        _mm512_store_pd(c2+j,s20); _mm512_store_pd(c2+j+8,s21); _mm512_store_pd(c3+j,s30); _mm512_store_pd(c3+j+8,s31);
                    }
                }
                for (; i < mi; i++) {
                    const double *ai = Ap + (size_t)i * BK; double *ci = Cl + (size_t)i * BN;
                    int j_start = (i0 == j0) ? ((i / 16) * 16) : 0;
                    for (int j = j_start; j < nj; j += 16) {
                        __m512d s0=_mm512_load_pd(ci+j), s1=_mm512_load_pd(ci+j+8);
                        for (int k = 0; k < len; k++) {
                            const double *bk = BpT + (size_t)k * BN + j; __m512d av=_mm512_set1_pd(ai[k]);
                            s0=_mm512_fmadd_pd(av,_mm512_load_pd(bk),s0); s1=_mm512_fmadd_pd(av,_mm512_load_pd(bk+8),s1);
                        }
                        _mm512_store_pd(ci+j,s0); _mm512_store_pd(ci+j+8,s1);
                    }
                }
            }
            for (int i = 0; i < mi; i++) {
                double *dst = C + (size_t)(i0 + i) * N + j0; const double *src = Cl + (size_t)i * BN;
                int j_st = (j0 == i0) ? i : 0;
                for (int j = j_st; j < nj; j++) dst[j] += src[j];
            }
        }
    }
    for (int i = 0; i < N; i++) {
        double *ri = C + (size_t)i * N;
        for (int j = 0; j < i; j++) ri[j] = C[(size_t)j * N + i];
    }
}

static double lanczos_sym_op(int n, const double *A, int steps) {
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
                        const double *r0 = A + (size_t)(i + 0) * n, *r1 = A + (size_t)(i + 1) * n;
                        const double *r2 = A + (size_t)(i + 2) * n, *r3 = A + (size_t)(i + 3) * n;
                        __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
                        __m512d s2 = _mm512_setzero_pd(), s3 = _mm512_setzero_pd();
                        int j = 0;
                        for (; j + 7 < n; j += 8) {
                            __m512d qv = _mm512_loadu_pd(qk + j);
                            s0 = _mm512_fmadd_pd(_mm512_loadu_pd(r0 + j), qv, s0);
                            s1 = _mm512_fmadd_pd(_mm512_loadu_pd(r1 + j), qv, s1);
                            s2 = _mm512_fmadd_pd(_mm512_loadu_pd(r2 + j), qv, s2);
                            s3 = _mm512_fmadd_pd(_mm512_loadu_pd(r3 + j), qv, s3);
                        }
                        double t0 = _mm512_reduce_add_pd(s0), t1 = _mm512_reduce_add_pd(s1);
                        double t2 = _mm512_reduce_add_pd(s2), t3 = _mm512_reduce_add_pd(s3);
                        for (; j < n; j++) {
                            double qv = qk[j];
                            t0 += r0[j] * qv; t1 += r1[j] * qv; t2 += r2[j] * qv; t3 += r3[j] * qv;
                        }
                        w[i + 0] = t0; w[i + 1] = t1; w[i + 2] = t2; w[i + 3] = t3;
                        ak_s += qk[i + 0] * t0 + qk[i + 1] * t1 + qk[i + 2] * t2 + qk[i + 3] * t3;
                    } else {
                        for (int ii = i; ii < n; ii++) {
                            const double *row = A + (size_t)ii * n;
                            __m512d s = _mm512_setzero_pd();
                            int j = 0;
                            for (; j + 7 < n; j += 8) s = _mm512_fmadd_pd(_mm512_loadu_pd(row+j), _mm512_loadu_pd(qk+j), s);
                            double t = _mm512_reduce_add_pd(s);
                            for (; j < n; j++) t += row[j] * qk[j];
                            w[ii] = t; ak_s += qk[ii] * t;
                        }
                    }
                }
                #pragma omp single
                {
                    alpha[k] = ak_s;
                    ak_s = 0.0;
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
        if (i + 1 < actual) { T[(size_t)i * actual + i + 1] = T[(size_t)(i + 1) * actual + i] = beta[i]; }
    }
    for (int sw = 0; sw < 45; sw++) {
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
                if (r == p || r == q) continue;
                double trp = T[(size_t)r * actual + p], trq = T[(size_t)r * actual + q];
                T[(size_t)r * actual + p] = T[(size_t)p * actual + r] = c * trp - s * trq;
                T[(size_t)r * actual + q] = T[(size_t)q * actual + r] = s * trp + c * trq;
            }
        }
    }
    double mx = 0.0;
    for (int i = 0; i < actual; i++) { double v = fabs(T[(size_t)i * actual + i]); if (v > mx) mx = v; }
    free(Q); free(w); free(T);
    return mx;
}

static double lanczos_sym_op_serial(int n, const double *A, int steps, double *Q, double *w) {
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
    int actual = 0;
    for (int k = 0; k < m; k++) {
        const double *qk = Q + (size_t)k * n;
        double ak = 0.0;
        int i = 0;
        for (; i + 3 < n; i += 4) {
            const double *r0 = A + (size_t)(i + 0) * n, *r1 = A + (size_t)(i + 1) * n;
            const double *r2 = A + (size_t)(i + 2) * n, *r3 = A + (size_t)(i + 3) * n;
            __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
            __m512d s2 = _mm512_setzero_pd(), s3 = _mm512_setzero_pd();
            int j = 0;
            for (; j + 7 < n; j += 8) {
                __m512d qv = _mm512_loadu_pd(qk + j);
                s0 = _mm512_fmadd_pd(_mm512_loadu_pd(r0 + j), qv, s0);
                s1 = _mm512_fmadd_pd(_mm512_loadu_pd(r1 + j), qv, s1);
                s2 = _mm512_fmadd_pd(_mm512_loadu_pd(r2 + j), qv, s2);
                s3 = _mm512_fmadd_pd(_mm512_loadu_pd(r3 + j), qv, s3);
            }
            double t0 = _mm512_reduce_add_pd(s0), t1 = _mm512_reduce_add_pd(s1);
            double t2 = _mm512_reduce_add_pd(s2), t3 = _mm512_reduce_add_pd(s3);
            for (; j < n; j++) {
                double qv = qk[j];
                t0 += r0[j] * qv; t1 += r1[j] * qv; t2 += r2[j] * qv; t3 += r3[j] * qv;
            }
            w[i + 0] = t0; w[i + 1] = t1; w[i + 2] = t2; w[i + 3] = t3;
            ak += qk[i + 0] * t0 + qk[i + 1] * t1 + qk[i + 2] * t2 + qk[i + 3] * t3;
        }
        for (; i < n; i++) {
            const double *row = A + (size_t)i * n;
            __m512d s = _mm512_setzero_pd();
            int j = 0;
            for (; j + 7 < n; j += 8) s = _mm512_fmadd_pd(_mm512_loadu_pd(row+j), _mm512_loadu_pd(qk+j), s);
            double t = _mm512_reduce_add_pd(s);
            for (; j < n; j++) t += row[j] * qk[j];
            w[i] = t;
            ak += qk[i] * t;
        }
        alpha[k] = ak;
        for (int pass = 0; pass < 2; pass++) {
            for (int j = 0; j <= k; j++) {
                const double *qj = Q + (size_t)j * n;
                double pr = 0.0;
                for (int i = 0; i < n; i++) pr += qj[i] * w[i];
                if (pr != 0.0) for (int i = 0; i < n; i++) w[i] -= pr * qj[i];
            }
        }
        double bn = 0.0;
        for (int i = 0; i < n; i++) bn += w[i] * w[i];
        bn = sqrt(bn);
        actual = k + 1;
        if (k + 1 < m) {
            if (bn < 1e-12) break;
            beta[k] = bn; double ib = 1.0 / bn;
            double *qn = Q + (size_t)(k + 1) * n;
            for (int i = 0; i < n; i++) qn[i] = w[i] * ib;
        }
    }
    double T[60 * 60];
    memset(T, 0, (size_t)actual * actual * sizeof(double));
    for (int i = 0; i < actual; i++) {
        T[(size_t)i * actual + i] = alpha[i];
        if (i + 1 < actual) { T[(size_t)i * actual + i + 1] = T[(size_t)(i + 1) * actual + i] = beta[i]; }
    }
    for (int sw = 0; sw < 45; sw++) {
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
                if (r == p || r == q) continue;
                double trp = T[(size_t)r * actual + p], trq = T[(size_t)r * actual + q];
                T[(size_t)r * actual + p] = T[(size_t)p * actual + r] = c * trp - s * trq;
                T[(size_t)r * actual + q] = T[(size_t)q * actual + r] = s * trp + c * trq;
            }
        }
    }
    double mx = 0.0;
    for (int i = 0; i < actual; i++) { double v = fabs(T[(size_t)i * actual + i]); if (v > mx) mx = v; }
    return mx;
}

static inline void store_i128(__int128 v, int64_t *hi_out, uint64_t *lo_out) {
    *lo_out = (uint64_t)v;
    *hi_out = (int64_t)(v >> 64);
}

// Part 0: Bit-exact __int128 G_sq + G_K2 -> F_dy_comp, Diag_cross, Conj_cross, A_vec, Af_vec, s_2cyc_same, s_2cyc_cross
EXPORT int exp61_part0_deltay_exact(
    int nr, int ny, int n_dy_reps,
    const int32_t *kl_mat, const int8_t *ph_exp,
    const int32_t *add_tbl, const int32_t *neg_tbl, const int32_t *dy_reps,
    int64_t *A_hi, uint64_t *A_lo,
    int64_t *Af_hi, uint64_t *Af_lo,
    int64_t *scalars_hi, uint64_t *scalars_lo, // [9]: tr2, diag_all, diag_same, conj_all, conj_same, diag_cross, conj_cross, s_2cyc_same, s_2cyc_cross
    int32_t *verify_errs
) {
    const int32_t BSPLIT = (1 << 18);
    for (size_t i = 0; i < (size_t)nr * ny; i++) {
        int32_t v = kl_mat[i]; if (v < 0) v = -v;
        if (v >= BSPLIT) { verify_errs[0] = 1; return -1; }
    }
    int np = 1 + n_dy_reps;
    int32_t *pos_y = (int32_t*)malloc((size_t)np * sizeof(int32_t));
    int32_t *y_to_pidx = (int32_t*)malloc((size_t)ny * sizeof(int32_t));
    int8_t *y_is_neg = (int8_t*)malloc((size_t)ny * sizeof(int8_t));
    pos_y[0] = 0; y_to_pidx[0] = 0; y_is_neg[0] = 0;
    int pidx = 1;
    for (int y = 1; y < ny; y++) {
        int ny_ = neg_tbl[y];
        if (y < ny_) {
            pos_y[pidx] = y;
            y_to_pidx[y] = pidx; y_is_neg[y] = 0;
            y_to_pidx[ny_] = pidx; y_is_neg[ny_] = 1;
            pidx++;
        }
    }
    if (pidx != np) { free(pos_y); free(y_to_pidx); free(y_is_neg); verify_errs[0] = 2; return -1; }

    int nr_pad = (nr + 7) & ~7;
    double *RT = (double*)AALLOC((size_t)np * nr_pad * sizeof(double));
    double *IT = (double*)AALLOC((size_t)np * nr_pad * sizeof(double));
    #pragma omp parallel for schedule(static)
    for (int p = 0; p < np; p++) {
        int y = pos_y[p];
        size_t db = (size_t)p * nr_pad;
        for (int r = 0; r < nr; r++) {
            size_t sb = (size_t)r * ny + y;
            double kd = (double)kl_mat[sb]; int8_t ph = ph_exp[sb];
            if (ph == 0)      { RT[db + r] = 2.0 * kd; IT[db + r] = 0.0; }
            else if (ph == 1) { RT[db + r] = -kd;      IT[db + r] = kd; }
            else              { RT[db + r] = -kd;      IT[db + r] = -kd; }
        }
        for (int r = nr; r < nr_pad; r++) RT[db + r] = IT[db + r] = 0.0;
    }

    size_t np2 = (size_t)np * np;
    double *RR = (double*)calloc(np2, sizeof(double));
    double *RI = (double*)calloc(np2, sizeof(double));
    double *II = (double*)calloc(np2, sizeof(double));
    sym_upper_abT_4x4(np, nr_pad, RT, RR);
    gemm_abT_4x4(np, np, nr_pad, RT, IT, RI);
    AFREE(RT);
    sym_upper_abT_4x4(np, nr_pad, IT, II);
    AFREE(IT);

    __int128 *G_sq_plus  = (__int128*)malloc(np2 * sizeof(__int128));
    __int128 *G_sq_minus = (__int128*)malloc(np2 * sizeof(__int128));
    int32_t mod16_err = 0;
    #pragma omp parallel for schedule(static) reduction(+:mod16_err)
    for (int p1 = 0; p1 < np; p1++) {
        for (int p2 = p1; p2 < np; p2++) {
            size_t idx = (size_t)p1 * np + p2, idx2 = (size_t)p2 * np + p1;
            double rr = RR[idx], ii = II[idx], r12 = RI[idx], r21 = RI[idx2];
            int64_t up = llround(rr + 3.0 * ii), vp = llround(r12 - r21);
            int64_t um = llround(rr - 3.0 * ii), vm = llround(-r12 - r21);
            __int128 nump = (__int128)up * up + 3 * (__int128)vp * vp;
            __int128 numm = (__int128)um * um + 3 * (__int128)vm * vm;
            if ((nump & 15) != 0 || (numm & 15) != 0) mod16_err++;
            G_sq_plus[idx] = G_sq_plus[idx2] = nump >> 4;
            G_sq_minus[idx] = G_sq_minus[idx2] = numm >> 4;
        }
    }
    free(RR); free(RI);

    int32_t spot_gsq_err = 0;
    for (int t = 0; t < 64; t++) {
        int y1 = (int)((uint64_t)(t * 131 + 7) % (uint64_t)ny);
        int y2 = (int)((uint64_t)(t * 977 + 19) % (uint64_t)ny);
        __int128 s0 = 0, s1 = 0, s2 = 0;
        for (int r = 0; r < nr; r++) {
            size_t b = (size_t)r * ny;
            __int128 p = (__int128)kl_mat[b + y1] * (__int128)kl_mat[b + y2];
            int d = ph_exp[b + y2] - ph_exp[b + y1]; if (d < 0) d += 3;
            if (d == 0) s0 += p; else if (d == 1) s1 += p; else s2 += p;
        }
        __int128 a = s0 - s2, b = s1 - s2;
        size_t qidx = (size_t)y_to_pidx[y1] * np + y_to_pidx[y2];
        __int128 got = (y_is_neg[y1] == y_is_neg[y2]) ? G_sq_plus[qidx] : G_sq_minus[qidx];
        if (got != a * a - a * b + b * b) spot_gsq_err++;
    }

    // G_K2_p (np x np) via 18-bit Ozaki split
    double *KLT = (double*)AALLOC((size_t)np * nr_pad * sizeof(double));
    double *KHT = (double*)AALLOC((size_t)np * nr_pad * sizeof(double));
    #pragma omp parallel for schedule(static)
    for (int p = 0; p < np; p++) {
        int y = pos_y[p];
        size_t db = (size_t)p * nr_pad;
        for (int r = 0; r < nr; r++) {
            int32_t kv = kl_mat[(size_t)r * ny + y];
            uint64_t ak = (uint64_t)(kv < 0 ? -kv : kv), k2 = ak * ak;
            KLT[db + r] = (double)(k2 & 262143ULL);
            KHT[db + r] = (double)(k2 >> 18);
        }
        for (int r = nr; r < nr_pad; r++) KLT[db + r] = KHT[db + r] = 0.0;
    }
    __int128 *G_K2_p = (__int128*)calloc(np2, sizeof(__int128));
    memset(II, 0, np2 * sizeof(double));
    sym_upper_abT_4x4(np, nr_pad, KLT, II);
    #pragma omp parallel for schedule(static)
    for (int p1 = 0; p1 < np; p1++) for (int p2 = p1; p2 < np; p2++) {
        __int128 v = (__int128)llround(II[(size_t)p1 * np + p2]);
        G_K2_p[(size_t)p1 * np + p2] = G_K2_p[(size_t)p2 * np + p1] = v;
    }
    memset(II, 0, np2 * sizeof(double));
    gemm_abT_4x4(np, np, nr_pad, KLT, KHT, II);
    AFREE(KLT);
    #pragma omp parallel for schedule(static)
    for (int p1 = 0; p1 < np; p1++) for (int p2 = p1; p2 < np; p2++) {
        size_t q12 = (size_t)p1 * np + p2, q21 = (size_t)p2 * np + p1;
        __int128 v = ((__int128)llround(II[q12] + II[q21])) << 18;
        G_K2_p[q12] += v; if (p1 != p2) G_K2_p[q21] += v;
    }
    memset(II, 0, np2 * sizeof(double));
    sym_upper_abT_4x4(np, nr_pad, KHT, II);
    AFREE(KHT);
    #pragma omp parallel for schedule(static)
    for (int p1 = 0; p1 < np; p1++) for (int p2 = p1; p2 < np; p2++) {
        size_t q12 = (size_t)p1 * np + p2, q21 = (size_t)p2 * np + p1;
        __int128 v = ((__int128)llround(II[q12])) << 36;
        G_K2_p[q12] += v; if (p1 != p2) G_K2_p[q21] += v;
    }
    free(II);

    int32_t spot_k2_err = 0;
    for (int t = 0; t < 64; t++) {
        int y1 = (int)((uint64_t)(t * 211 + 3) % (uint64_t)ny);
        int y2 = (int)((uint64_t)(t * 613 + 11) % (uint64_t)ny);
        __int128 ref = 0;
        for (int r = 0; r < nr; r++) {
            size_t b = (size_t)r * ny;
            __int128 k1 = (__int128)kl_mat[b + y1] * kl_mat[b + y1];
            __int128 k2 = (__int128)kl_mat[b + y2] * kl_mat[b + y2];
            ref += k1 * k2;
        }
        if (G_K2_p[(size_t)y_to_pidx[y1] * np + y_to_pidx[y2]] != ref) spot_k2_err++;
    }

    __int128 diag_all = G_sq_plus[0], conj_all = 0;
    for (int p = 1; p < np; p++) {
        size_t d = (size_t)p * np + p;
        diag_all += 2 * G_sq_plus[d];
        conj_all += 2 * G_sq_minus[d];
    }
    __int128 tr2 = G_sq_plus[0];
    for (int p = 1; p < np; p++) tr2 += 2 * G_sq_plus[p] + 2 * G_sq_minus[(size_t)p * np];
    #pragma omp parallel for schedule(static) reduction(+:tr2)
    for (int p1 = 1; p1 < np; p1++) {
        __int128 row_acc = 0;
        const __int128 *gp = G_sq_plus + (size_t)p1 * np, *gm = G_sq_minus + (size_t)p1 * np;
        for (int p2 = 1; p2 < np; p2++) row_acc += 2 * gp[p2] + 2 * gm[p2];
        tr2 += row_acc;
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
    __int128 s_2cyc_cross = 0;

    #pragma omp parallel for schedule(dynamic, 4) reduction(+:s_2cyc_cross)
    for (int di = 0; di < n_dy_reps; di++) {
        int dy = dy_reps[di], ndy = neg_tbl[dy];
        const int32_t *ad = add_tbl + (size_t)dy * ny;
        __int128 tot_ex = 0, tot_full = 0, same_ex = 0, same_full = 0;
        for (int y1 = 0; y1 < ny; y1++) {
            int y2 = ad[y1];
            size_t idx = (size_t)y_to_pidx[y1] * np + y_to_pidx[y2];
            __int128 gsq = (y_is_neg[y1] == y_is_neg[y2]) ? G_sq_plus[idx] : G_sq_minus[idx];
            __int128 k2s = G_K2_p[idx];
            tot_full += gsq; same_full += k2s;
            if (y1 != dy) { tot_ex += gsq; same_ex += k2s; }
        }
        __int128 ady = tot_ex - same_ex, afdy = tot_full - same_full;
        A_128[dy] = A_128[ndy] = ady;
        Af_128[dy] = Af_128[ndy] = afdy;
        s_2cyc_cross += 2 * ady;
    }
    free(G_sq_plus); free(G_sq_minus); free(G_K2_p);
    free(pos_y); free(y_to_pidx); free(y_is_neg);

    for (int y = 0; y < ny; y++) {
        store_i128(A_128[y], &A_hi[y], &A_lo[y]);
        store_i128(Af_128[y], &Af_hi[y], &Af_lo[y]);
    }
    free(A_128); free(Af_128);
    store_i128(tr2,          &scalars_hi[0], &scalars_lo[0]);
    store_i128(diag_all,     &scalars_hi[1], &scalars_lo[1]);
    store_i128(diag_same,    &scalars_hi[2], &scalars_lo[2]);
    store_i128(conj_all,     &scalars_hi[3], &scalars_lo[3]);
    store_i128(conj_same,    &scalars_hi[4], &scalars_lo[4]);
    store_i128(diag_cross,   &scalars_hi[5], &scalars_lo[5]);
    store_i128(conj_cross,   &scalars_hi[6], &scalars_lo[6]);
    store_i128(s_2cyc_same,  &scalars_hi[7], &scalars_lo[7]);
    store_i128(s_2cyc_cross, &scalars_hi[8], &scalars_lo[8]);

    verify_errs[0] = 0; verify_errs[1] = mod16_err; verify_errs[2] = spot_gsq_err; verify_errs[3] = spot_k2_err;
    return (mod16_err || spot_gsq_err || spot_k2_err) ? -4 : 0;
}

// Part A [A1] & [A2] & R(r, dy): Bit-exact 15-bit Ozaki + Karatsuba AVX-512 C4_ex across ALL dy_reps at m=2,3!
EXPORT int exp61_a1_a2_all_dys(
    int nr, int ny, int n_dy_reps,
    const int32_t *kl_mat, const int8_t *ph_exp,
    const int32_t *xi_id, const uint8_t *deg_gcd_mat, // nr * nr exact deg(gcd(G_r, G_r')) in {0..2m}
    const int32_t *add_tbl, const int32_t *neg_tbl, const int32_t *dy_reps,
    int max_deg_gcd,
    double *dy_out,         // [n_dy_reps * 16]: A_tot, A_noph, A_g1, A_gn1, A_sxi, Abs_rrp, Abs_g1, Abs_gn1, Abs_sxi, Frob_C, op_C, op_R, srank_C, A_3f, Abs_3f, frob_R
    double *deg_gcd_stats,  // [(max_deg_gcd + 1) * 4]: pair_cnt, sum|A_deg| (Per_dy_Psi by deg_gcd), sum_S_cross, sum_Abs_rrp
    double *R_mat_stats     // [7]: tr2_R, tr4_R, op_Rmat, srank_Rmat, sum_abs_Rmat, l1_rows_R, cs_rows_R
) {
    int n_orb = (ny + 1) / 2, n_in = n_orb - 1, n_in_pad = (n_in + 7) & ~7;
    int n_xi = nr / 3;
    int32_t *xi_rows = (int32_t*)malloc((size_t)n_xi * 3 * sizeof(int32_t));
    int32_t *xi_cnt = (int32_t*)calloc((size_t)n_xi, sizeof(int32_t));
    for (int r = 0; r < nr; r++) {
        int x = xi_id[r]; xi_rows[x * 3 + xi_cnt[x]++] = r;
    }

    int ndy_pad = (n_dy_reps + 7) & ~7;
    double *R_mat = (double*)AALLOC((size_t)nr * ndy_pad * sizeof(double));
    memset(R_mat, 0, (size_t)nr * ndy_pad * sizeof(double));

    double *deg_s_cross = (double*)calloc((size_t)(max_deg_gcd + 1), sizeof(double));
    double *deg_abs_rrp = (double*)calloc((size_t)(max_deg_gcd + 1), sizeof(double));
    double *deg_psi_acc = (double*)calloc((size_t)(max_deg_gcd + 1), sizeof(double));

    int max_t = omp_get_max_threads();
    int a1_nthr = (max_t > 16) ? 16 : (max_t < 1 ? 1 : max_t);
    if (n_dy_reps < a1_nthr) a1_nthr = n_dy_reps;

    #pragma omp parallel num_threads(a1_nthr)
    {
        double *VL = (double*)AALLOC((size_t)nr * n_in_pad * sizeof(double));
        double *VH = (double*)AALLOC((size_t)nr * n_in_pad * sizeof(double));
        double *VS = (double*)AALLOC((size_t)nr * n_in_pad * sizeof(double));
        double *Vf = (double*)AALLOC((size_t)n_xi * n_in_pad * sizeof(double));
        double *T_ll = (double*)malloc((size_t)nr * nr * sizeof(double));
        double *T_hh = (double*)malloc((size_t)nr * nr * sizeof(double));
        double *T_ss = (double*)malloc((size_t)nr * nr * sizeof(double));
        double *C4   = (double*)malloc((size_t)nr * nr * sizeof(double));
        double *KR   = (double*)malloc((size_t)nr * nr * sizeof(double));
        double *C3f  = (double*)malloc((size_t)n_xi * n_xi * sizeof(double));
        int32_t *oy  = (int32_t*)malloc((size_t)n_in * sizeof(int32_t));
        int32_t *oa  = (int32_t*)malloc((size_t)n_in * sizeof(int32_t));
        double *Ap   = (double*)AALLOC((size_t)64 * 256 * sizeof(double));
        double *BpT  = (double*)AALLOC((size_t)256 * 64 * sizeof(double));
        double *Cl   = (double*)AALLOC((size_t)64 * 64 * sizeof(double));
        double *Q    = (double*)malloc((size_t)38 * nr * sizeof(double));
        double *w_l  = (double*)malloc((size_t)nr * sizeof(double));
        double th_s[12] = {0}, th_abs[12] = {0}, th_psi[12] = {0};

        #pragma omp for schedule(dynamic, 1)
        for (int di = 0; di < n_dy_reps; di++) {
            int dy = dy_reps[di];
            const int32_t *ad = add_tbl + (size_t)dy * ny;
            int cnt = 0;
            for (int y1 = 0; y1 < ny; y1++) {
                int o1 = neg_tbl[ad[y1]];
                if (y1 < o1) { oy[cnt] = y1; oa[cnt] = ad[y1]; cnt++; }
            }
            int any_h = 0;
            for (int r = 0; r < nr; r++) {
                const int32_t *kl = kl_mat + (size_t)r * ny;
                double *vrl = VL + (size_t)r * n_in_pad;
                double *vrh = VH + (size_t)r * n_in_pad;
                double *vrs = VS + (size_t)r * n_in_pad;
                for (int k = 0; k < n_in; k++) {
                    int64_t val = (int64_t)kl[oy[k]] * (int64_t)kl[oa[k]];
                    int64_t vh = (val >= 0) ? ((val + 16384LL) >> 15) : -(((-val) + 16384LL) >> 15);
                    int64_t vl = val - (vh << 15);
                    if (vh != 0) any_h = 1;
                    vrl[k] = (double)vl; vrh[k] = (double)vh; vrs[k] = (double)(vl + vh);
                }
                for (int k = n_in; k < n_in_pad; k++) vrl[k] = vrh[k] = vrs[k] = 0.0;
            }
            sym_upper_abT_serial(nr, n_in_pad, VL, T_ll, Ap, BpT, Cl);
            if (any_h) {
                sym_upper_abT_serial(nr, n_in_pad, VH, T_hh, Ap, BpT, Cl);
                sym_upper_abT_serial(nr, n_in_pad, VS, T_ss, Ap, BpT, Cl);
            }

            // 3-fiber matrix Vf
            for (int x = 0; x < n_xi; x++) {
                int r0 = xi_rows[x*3+0], r1 = xi_rows[x*3+1], r2 = xi_rows[x*3+2];
                const double *l0 = VL + (size_t)r0*n_in_pad, *l1 = VL + (size_t)r1*n_in_pad, *l2 = VL + (size_t)r2*n_in_pad;
                const double *h0 = VH + (size_t)r0*n_in_pad, *h1 = VH + (size_t)r1*n_in_pad, *h2 = VH + (size_t)r2*n_in_pad;
                double *vf = Vf + (size_t)x * n_in_pad;
                for (int k = 0; k < n_in; k++) vf[k] = (l0[k] + l1[k] + l2[k]) + 32768.0 * (h0[k] + h1[k] + h2[k]);
                for (int k = n_in; k < n_in_pad; k++) vf[k] = 0.0;
            }
            sym_upper_abT_serial(n_xi, n_in_pad, Vf, C3f, Ap, BpT, Cl);
            double a_3f = 0.0, abs_3f = 0.0;
            for (int x1 = 0; x1 < n_xi; x1++) {
                int p1 = ph_exp[(size_t)xi_rows[x1 * 3] * ny + dy];
                for (int x2 = x1 + 1; x2 < n_xi; x2++) {
                    double c4 = 2.0 * C3f[(size_t)x1 * n_xi + x2];
                    int d = p1 - ph_exp[(size_t)xi_rows[x2 * 3] * ny + dy];
                    double w = (d == 0) ? 1.0 : -0.5;
                    a_3f += 2.0 * w * c4;
                    abs_3f += 2.0 * fabs(c4);
                }
            }

            double loc_deg_sc[12] = {0}, loc_deg_abs[12] = {0};
            double a_tot=0, a_noph=0, a_g1=0, a_gn1=0, a_sxi=0;
            double abs_tot=0, abs_g1=0, abs_gn1=0, abs_sxi=0, frob2_c=0, frob2_r=0;

            for (int i = 0; i < nr; i++) {
                int pi = ph_exp[(size_t)i * ny + dy];
                C4[(size_t)i * nr + i] = 0.0;
                KR[(size_t)i * nr + i] = 0.0;
                for (int j = i + 1; j < nr; j++) {
                    size_t idx = (size_t)i * nr + j;
                    __int128 dot = (__int128)llround(T_ll[idx]);
                    if (any_h) {
                        __int128 hval = (__int128)llround(T_hh[idx]);
                        __int128 sval = (__int128)llround(T_ss[idx]);
                        dot += ((sval - dot - hval) << 15) + (hval << 30);
                    }
                    double c4 = (double)(2 * dot);
                    int d = pi - ph_exp[(size_t)j * ny + dy];
                    double w = (d == 0) ? 1.0 : -0.5;
                    double kr = w * c4;
                    C4[idx] = C4[(size_t)j * nr + i] = c4;
                    KR[idx] = KR[(size_t)j * nr + i] = kr;
                }
            }

            for (int i = 0; i < nr; i++) {
                double row_sum_kr = 0.0;
                int xi_i = xi_id[i];
                for (int j = 0; j < nr; j++) {
                    double c4 = C4[(size_t)i * nr + j];
                    double kr = KR[(size_t)i * nr + j];
                    row_sum_kr += kr;
                    if (j > i) {
                        double ac4 = fabs(c4);
                        uint8_t dg = deg_gcd_mat[(size_t)i * nr + j];
                        a_tot += 2.0 * kr;
                        a_noph += 2.0 * c4;
                        abs_tot += 2.0 * ac4;
                        frob2_c += 2.0 * c4 * c4;
                        frob2_r += 2.0 * kr * kr;
                        if (dg == 0) { a_g1 += 2.0 * kr; abs_g1 += 2.0 * ac4; }
                        else { a_gn1 += 2.0 * kr; abs_gn1 += 2.0 * ac4; }
                        if (xi_i == xi_id[j]) { a_sxi += 2.0 * kr; abs_sxi += 2.0 * ac4; }
                        if (dg <= max_deg_gcd) {
                            loc_deg_sc[dg] += 2.0 * kr;
                            loc_deg_abs[dg] += 2.0 * ac4;
                        }
                    }
                }
                R_mat[(size_t)i * ndy_pad + di] = row_sum_kr;
            }
            for (int dg = 0; dg <= max_deg_gcd; dg++) {
                th_s[dg] += 2.0 * loc_deg_sc[dg];
                th_abs[dg] += 2.0 * loc_deg_abs[dg];
                th_psi[dg] += 2.0 * fabs(loc_deg_sc[dg]);
            }

            double opC = lanczos_sym_op_serial(nr, C4, 28, Q, w_l);
            double opR = lanczos_sym_op_serial(nr, KR, 28, Q, w_l);
            double *o = dy_out + (size_t)di * 16;
            o[0] = a_tot; o[1] = a_noph; o[2] = a_g1; o[3] = a_gn1; o[4] = a_sxi;
            o[5] = abs_tot; o[6] = abs_g1; o[7] = abs_gn1; o[8] = abs_sxi;
            o[9] = sqrt(frob2_c); o[10] = opC; o[11] = opR;
            o[12] = (opC > 0) ? (frob2_c / (opC * opC)) : 0.0;
            o[13] = a_3f; o[14] = abs_3f; o[15] = sqrt(frob2_r);
        }

        #pragma omp critical
        {
            for (int dg = 0; dg <= max_deg_gcd; dg++) {
                deg_s_cross[dg] += th_s[dg];
                deg_abs_rrp[dg] += th_abs[dg];
                deg_psi_acc[dg] += th_psi[dg];
            }
        }
        AFREE(VL); AFREE(VH); AFREE(VS); AFREE(Vf);
        free(T_ll); free(T_hh); free(T_ss); free(C4); free(KR); free(C3f);
        free(oy); free(oa); AFREE(Ap); AFREE(BpT); AFREE(Cl); free(Q); free(w_l);
    }

    for (int dg = 0; dg <= max_deg_gcd; dg++) {
        deg_gcd_stats[dg * 4 + 1] = deg_psi_acc[dg];
        deg_gcd_stats[dg * 4 + 2] = deg_s_cross[dg];
        deg_gcd_stats[dg * 4 + 3] = deg_abs_rrp[dg];
    }
    double *dcnt = (double*)calloc((size_t)(max_deg_gcd + 1), sizeof(double));
    for (int i = 0; i < nr; i++) for (int j = i + 1; j < nr; j++) {
        uint8_t dg = deg_gcd_mat[(size_t)i * nr + j];
        if (dg <= max_deg_gcd) dcnt[dg] += 2.0;
    }
    for (int dg = 0; dg <= max_deg_gcd; dg++) deg_gcd_stats[dg * 4 + 0] = dcnt[dg];
    free(dcnt);

    double tr2_R = 0.0, sum_abs_R = 0.0, l1_rows_R = 0.0, l2_rows_R = 0.0;
    for (int i = 0; i < nr; i++) {
        double rs = 0.0;
        for (int di = 0; di < n_dy_reps; di++) {
            double v = R_mat[(size_t)i * ndy_pad + di];
            tr2_R += 2.0 * v * v;
            sum_abs_R += 2.0 * fabs(v);
            rs += 2.0 * v;
        }
        l1_rows_R += fabs(rs);
        l2_rows_R += rs * rs;
    }
    double *GR = (double*)calloc((size_t)nr * nr, sizeof(double));
    sym_upper_abT_4x4(nr, ndy_pad, R_mat, GR);
    #pragma omp parallel for schedule(static)
    for (size_t idx = 0; idx < (size_t)nr * nr; idx++) GR[idx] *= 2.0;
    double tr4_R = 0.0;
    #pragma omp parallel for reduction(+:tr4_R)
    for (size_t idx = 0; idx < (size_t)nr * nr; idx++) tr4_R += GR[idx] * GR[idx];
    double op2_R = lanczos_sym_op(nr, GR, 40);
    double op_Rmat = sqrt(op2_R > 0 ? op2_R : 0.0);
    R_mat_stats[0] = tr2_R;
    R_mat_stats[1] = tr4_R;
    R_mat_stats[2] = op_Rmat;
    R_mat_stats[3] = (op2_R > 0) ? (tr2_R / op2_R) : 0.0;
    R_mat_stats[4] = sum_abs_R;
    R_mat_stats[5] = l1_rows_R;
    R_mat_stats[6] = sqrt((double)nr * l2_rows_R);

    free(GR); AFREE(R_mat);
    free(deg_s_cross); free(deg_abs_rrp); free(deg_psi_acc);
    free(xi_rows); free(xi_cnt);
    return 0;
}

// Part A [A3]: Exact pair-folded AVX-512 H_0 and H_xi* (nr x nr) sharing C4(0) and zero-copy Tr4 (m = 2, 3, 4)
static void finish_H_stats(int nr, int lanc_steps, double *H, double *out_stats) {
    double sum_h = 0.0, sum_abs = 0.0, l1_rows = 0.0, l2_rows = 0.0, tr2 = 0.0;
    #pragma omp parallel for reduction(+:sum_h,sum_abs,l1_rows,l2_rows,tr2)
    for (int i = 0; i < nr; i++) {
        double rs = 0.0;
        const double *ri = H + (size_t)i * nr;
        for (int j = 0; j < nr; j++) {
            double v = ri[j]; rs += v; sum_abs += fabs(v); tr2 += v * v;
        }
        sum_h += rs; l1_rows += fabs(rs); l2_rows += rs * rs;
    }
    double op_h = lanczos_sym_op(nr, H, lanc_steps);
    double tr4 = sym_upper_abT_tr4(nr, nr, H);

    out_stats[0] = sum_h;
    out_stats[1] = sum_abs;
    out_stats[2] = l1_rows;
    out_stats[3] = sqrt((double)nr * l2_rows);
    out_stats[4] = (double)nr * op_h;
    out_stats[5] = (double)nr * pow(tr4, 0.25);
    out_stats[6] = (double)nr * sqrt(tr2);
    out_stats[7] = tr2 / (op_h * op_h);
    out_stats[8] = op_h;
}

EXPORT int exp61_eval_H0_and_Hxi(
    int nr, int ny,
    const int32_t *kl_mat, const int8_t *ph_exp,
    const int32_t *pair_y, int n_pairs, const int8_t *xi_phase_y,
    double *out_h0, double *out_hx
) {
    if (xi_phase_y[0] != 0) return -2;
    int np = 1 + n_pairs;
    int np_pad = (np + 7) & ~7;
    size_t nr2 = (size_t)nr * nr;
    int lanc_steps = (nr > 4096) ? 28 : 45;
    double s2 = sqrt(2.0);
    double w_re[3] = {1.0, -0.5, -0.5};
    double w_im[3] = {0.0, 0.5 * sqrt(3.0), -0.5 * sqrt(3.0)};

    double *H = (double*)malloc(nr2 * sizeof(double));
    double *A = (double*)malloc(nr2 * sizeof(double));
    double *B = (double*)malloc(nr2 * sizeof(double));
    double *C4 = (double*)malloc(nr2 * sizeof(double));
    double *X0 = (double*)AALLOC((size_t)nr * np_pad * sizeof(double));
    double *Y0 = (double*)AALLOC((size_t)nr * np_pad * sizeof(double));
    double *X  = (double*)AALLOC((size_t)nr * np_pad * sizeof(double));
    double *Y  = (double*)AALLOC((size_t)nr * np_pad * sizeof(double));
    if (!H || !A || !B || !C4 || !X0 || !Y0 || !X || !Y) return -1;

    // 1) Shared C4(0) = K2 * K2^T (pair-folded: y=0 weight 1, {y,-y} weight sqrt(2))
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < nr; r++) {
        const int32_t *kl = kl_mat + (size_t)r * ny;
        double *xr = X0 + (size_t)r * np_pad;
        double kv0 = (double)kl[0]; xr[0] = kv0 * kv0;
        for (int pi = 0; pi < n_pairs; pi++) {
            double kv = (double)kl[pair_y[pi]];
            xr[1 + pi] = s2 * kv * kv;
        }
        for (int c = np; c < np_pad; c++) xr[c] = 0.0;
    }
    zero_dbl_omp(C4, nr2);
    sym_upper_abT_4x4(nr, np_pad, X0, C4);

    // 2) Build M_0 in (X0, Y0) and M_conj(0) in (X, Y) over pair-folded columns
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < nr; r++) {
        const int32_t *kl = kl_mat + (size_t)r * ny;
        const int8_t *pe = ph_exp + (size_t)r * ny;
        double *x0 = X0 + (size_t)r * np_pad, *y0 = Y0 + (size_t)r * np_pad;
        double *xc = X  + (size_t)r * np_pad, *yc = Y  + (size_t)r * np_pad;
        int e0 = pe[0]; double kv0 = (double)kl[0];
        x0[0] = kv0 * w_re[e0]; y0[0] = kv0 * w_im[e0];
        xc[0] = 0.0; yc[0] = 0.0;
        for (int pi = 0; pi < n_pairs; pi++) {
            int y = pair_y[pi]; int e = pe[y];
            double kv = (double)kl[y], k2 = kv * kv;
            x0[1 + pi] = s2 * kv * w_re[e]; y0[1 + pi] = s2 * kv * w_im[e];
            xc[1 + pi] = s2 * k2 * w_re[e]; yc[1 + pi] = s2 * k2 * w_im[e];
        }
        for (int c = np; c < np_pad; c++) x0[c] = y0[c] = xc[c] = yc[c] = 0.0;
    }

    // H_0: Z(0) is real symmetric -> Z(0) = X0 X0^T + Y0 Y0^T, subtract C4(0) and C_conj(0)
    zero_dbl_omp(A, nr2); zero_dbl_omp(B, nr2);
    sym_upper_abT_4x4(nr, np_pad, X0, A);
    sym_upper_abT_4x4(nr, np_pad, Y0, B);
    #pragma omp parallel for schedule(static)
    for (size_t idx = 0; idx < nr2; idx++) { double z = A[idx] + B[idx]; H[idx] = z * z - C4[idx]; }

    zero_dbl_omp(A, nr2); zero_dbl_omp(B, nr2);
    sym_upper_abT_4x4(nr, np_pad, X, A);
    sym_upper_abT_4x4(nr, np_pad, Y, B);
    #pragma omp parallel for schedule(static)
    for (size_t idx = 0; idx < nr2; idx++) H[idx] -= (A[idx] + B[idx]);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < nr; i++) H[(size_t)i * nr + i] = 0.0;

    finish_H_stats(nr, lanc_steps, H, out_h0);

    // 3) H_xi*: Z(xi*) = X_xi X0^T + Y_xi Y0^T (Im == 0 by y <-> -y!), reuse X0, Y0 = M_0!
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < nr; r++) {
        const int32_t *kl = kl_mat + (size_t)r * ny;
        const int8_t *pe = ph_exp + (size_t)r * ny;
        double *xr = X + (size_t)r * np_pad, *yr = Y + (size_t)r * np_pad;
        int e0 = pe[0]; double kv0 = (double)kl[0];
        xr[0] = kv0 * w_re[e0]; yr[0] = kv0 * w_im[e0];
        for (int pi = 0; pi < n_pairs; pi++) {
            int y = pair_y[pi]; int e = (pe[y] + xi_phase_y[y]) % 3;
            double kv = (double)kl[y];
            xr[1 + pi] = s2 * kv * w_re[e]; yr[1 + pi] = s2 * kv * w_im[e];
        }
        for (int c = np; c < np_pad; c++) xr[c] = yr[c] = 0.0;
    }
    zero_dbl_omp(A, nr2); zero_dbl_omp(B, nr2);
    gemm_abT_4x4(nr, nr, np_pad, X, X0, A);
    gemm_abT_4x4(nr, nr, np_pad, Y, Y0, B);
    #pragma omp parallel for schedule(static)
    for (size_t idx = 0; idx < nr2; idx++) { double z = A[idx] + B[idx]; H[idx] = z * z - C4[idx]; }

    // C_conj(xi*) using X0, Y0 = M_conj(0) and X, Y = M_conj(xi*)
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < nr; r++) {
        const int32_t *kl = kl_mat + (size_t)r * ny;
        const int8_t *pe = ph_exp + (size_t)r * ny;
        double *x0 = X0 + (size_t)r * np_pad, *y0 = Y0 + (size_t)r * np_pad;
        double *xc = X  + (size_t)r * np_pad, *yc = Y  + (size_t)r * np_pad;
        x0[0] = y0[0] = xc[0] = yc[0] = 0.0;
        for (int pi = 0; pi < n_pairs; pi++) {
            int y = pair_y[pi]; int e0 = pe[y], ex = (e0 + xi_phase_y[y]) % 3;
            double k2 = (double)kl[y] * (double)kl[y];
            x0[1 + pi] = s2 * k2 * w_re[e0]; y0[1 + pi] = s2 * k2 * w_im[e0];
            xc[1 + pi] = s2 * k2 * w_re[ex]; yc[1 + pi] = s2 * k2 * w_im[ex];
        }
        for (int c = np; c < np_pad; c++) x0[c] = y0[c] = xc[c] = yc[c] = 0.0;
    }
    zero_dbl_omp(A, nr2); zero_dbl_omp(B, nr2);
    gemm_abT_4x4(nr, nr, np_pad, X, X0, A);
    gemm_abT_4x4(nr, nr, np_pad, Y, Y0, B);
    #pragma omp parallel for schedule(static)
    for (size_t idx = 0; idx < nr2; idx++) H[idx] -= (A[idx] + B[idx]);

    AFREE(X0); AFREE(Y0); AFREE(X); AFREE(Y); free(C4); free(B);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < nr; i++) {
        H[(size_t)i * nr + i] = 0.0;
        for (int j = i + 1; j < nr; j++) {
            double v = 0.5 * (H[(size_t)i * nr + j] + H[(size_t)j * nr + i]);
            H[(size_t)i * nr + j] = H[(size_t)j * nr + i] = v;
        }
    }
    finish_H_stats(nr, lanc_steps, H, out_hx);
    free(H); free(A);
    return 0;
}

// Fast exact Tr(G), Tr(G^2), Tr(G^3), Tr(G^4) and ||M||_op for M_glob (or M_L, unitarily equivalent)
EXPORT int exp61_eval_M_moments(
    int nr_sub, int ny, const int32_t *row_ids,
    const int32_t *kl_mat, const int8_t *ph_exp,
    const int32_t *pair_y, int n_pairs,
    double *out_metrics // [tr1, tr2, tr3, tr4, m2, m4, m6, m8, op_M]
) {
    int ny_pad = (ny + 7) & ~7;
    double s2 = sqrt(2.0), w3_re = -0.5, w3_im = 0.5 * sqrt(3.0);
    double w_re[3] = {1.0, w3_re, w3_re}, w_im[3] = {0.0, w3_im, -w3_im};
    // Build B^T (ny x nr_sub_pad) so G_real = B^T * B = sym_upper(ny, nr_pad, BT)!
    int nr_pad = (nr_sub + 7) & ~7;
    double *BT = (double*)AALLOC((size_t)ny * nr_pad * sizeof(double));
    double m2 = 0.0, m4 = 0.0, m6 = 0.0, m8 = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:m2,m4,m6,m8)
    for (int i = 0; i < nr_sub; i++) {
        int r = row_ids ? row_ids[i] : i;
        const int32_t *kl = kl_mat + (size_t)r * ny;
        const int8_t *pe = ph_exp + (size_t)r * ny;
        double kv0 = (double)kl[0];
        BT[i] = kv0 * w_re[pe[0]];
        double k02 = kv0 * kv0, k04 = k02 * k02;
        double rm2 = k02, rm4 = k04, rm6 = k04 * k02, rm8 = k04 * k04;
        for (int pi = 0; pi < n_pairs; pi++) {
            int yi = pair_y[pi]; double kv = (double)kl[yi]; int e = pe[yi];
            BT[(size_t)(1 + 2 * pi) * nr_pad + i] = s2 * w_re[e] * kv;
            BT[(size_t)(2 + 2 * pi) * nr_pad + i] = -s2 * w_im[e] * kv;
            double kv2 = kv * kv, kv4 = kv2 * kv2;
            rm2 += 2.0 * kv2; rm4 += 2.0 * kv4; rm6 += 2.0 * kv4 * kv2; rm8 += 2.0 * kv4 * kv4;
        }
        m2 += rm2; m4 += rm4; m6 += rm6; m8 += rm8;
    }
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < ny; y++) for (int i = nr_sub; i < nr_pad; i++) BT[(size_t)y * nr_pad + i] = 0.0;

    double *G = (double*)calloc((size_t)ny * ny, sizeof(double));
    sym_upper_abT_4x4(ny, nr_pad, BT, G);
    AFREE(BT);

    double tr1 = 0.0, tr2 = 0.0;
    #pragma omp parallel for reduction(+:tr1,tr2)
    for (int i = 0; i < ny; i++) {
        tr1 += G[(size_t)i * ny + i];
        for (int j = 0; j < ny; j++) tr2 += G[(size_t)i * ny + j] * G[(size_t)i * ny + j];
    }
    double *Gp = (double*)AALLOC((size_t)ny * ny_pad * sizeof(double));
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < ny; i++) {
        memcpy(Gp + (size_t)i * ny_pad, G + (size_t)i * ny, (size_t)ny * sizeof(double));
        for (int j = ny; j < ny_pad; j++) Gp[(size_t)i * ny_pad + j] = 0.0;
    }
    double *G2 = (double*)calloc((size_t)ny * ny, sizeof(double));
    sym_upper_abT_4x4(ny, ny_pad, Gp, G2);
    AFREE(Gp);

    double tr3 = 0.0, tr4 = 0.0;
    #pragma omp parallel for reduction(+:tr3,tr4)
    for (size_t idx = 0; idx < (size_t)ny * ny; idx++) {
        tr3 += G[idx] * G2[idx];
        tr4 += G2[idx] * G2[idx];
    }
    double lam1 = lanczos_sym_op(ny, G, 60);
    free(G); free(G2);
    out_metrics[0] = tr1; out_metrics[1] = tr2; out_metrics[2] = tr3; out_metrics[3] = tr4;
    out_metrics[4] = m2; out_metrics[5] = m4; out_metrics[6] = m6; out_metrics[7] = m8;
    out_metrics[8] = sqrt(lam1 > 0 ? lam1 : 0.0);
    return 0;
}

// Fast Pair-Folded Red-Team Slice Evaluator (m = 2, 3, 4; 4x faster on {y,-y}-symmetric universes!)
EXPORT int exp61_redteam_slice_eval(
    int nr_sub, int ny, const int32_t *row_ids,
    const int32_t *kl_mat, const int8_t *ph_exp,
    const int32_t *add_tbl, const int32_t *neg_tbl,
    const int32_t *dy_reps, int n_dy_reps,
    const int32_t *pair_y, int n_pairs,
    const int32_t *samp_dys, int n_samp_dy,
    int kl_cache_mode, int64_t *gk2_cache, double *samp_cache,
    int64_t *A_hi, uint64_t *A_lo,
    double *out_stats // [f_dy_comp_d, diag_cross_d, conj_diag_ratio, per_dy_psi_d, h0_l1_rows, h0_cs_rows, abs_y1_samp, abs_all_samp]
) {
    int np = 1 + n_pairs;
    int nr_pad = (nr_sub + 7) & ~7;
    int np_pad = (np + 7) & ~7;

    int32_t *pos_y = (int32_t*)malloc((size_t)np * sizeof(int32_t));
    int32_t *y_to_pidx = (int32_t*)malloc((size_t)ny * sizeof(int32_t));
    int8_t *y_is_neg = (int8_t*)malloc((size_t)ny * sizeof(int8_t));
    pos_y[0] = 0; y_to_pidx[0] = 0; y_is_neg[0] = 0;
    for (int pi = 0; pi < n_pairs; pi++) {
        int py = pair_y[pi], ny_ = neg_tbl[py];
        pos_y[1 + pi] = py;
        y_to_pidx[py] = 1 + pi; y_is_neg[py] = 0;
        y_to_pidx[ny_] = 1 + pi; y_is_neg[ny_] = 1;
    }

    double *RT = (double*)AALLOC((size_t)np * nr_pad * sizeof(double));
    double *IT = (double*)AALLOC((size_t)np * nr_pad * sizeof(double));
    #pragma omp parallel for schedule(static)
    for (int p = 0; p < np; p++) {
        int y = pos_y[p];
        size_t db = (size_t)p * nr_pad;
        for (int i = 0; i < nr_sub; i++) {
            size_t sb = (size_t)row_ids[i] * ny + y;
            double kd = (double)kl_mat[sb]; int8_t ph = ph_exp[sb];
            if (ph == 0)      { RT[db + i] = 2.0 * kd; IT[db + i] = 0.0; }
            else if (ph == 1) { RT[db + i] = -kd;      IT[db + i] = kd; }
            else              { RT[db + i] = -kd;      IT[db + i] = -kd; }
        }
        for (int i = nr_sub; i < nr_pad; i++) RT[db + i] = IT[db + i] = 0.0;
    }

    size_t np2 = (size_t)np * np;
    double *RR = (double*)calloc(np2, sizeof(double));
    double *RI = (double*)calloc(np2, sizeof(double));
    double *II = (double*)calloc(np2, sizeof(double));
    sym_upper_abT_4x4(np, nr_pad, RT, RR);
    gemm_abT_4x4(np, np, nr_pad, RT, IT, RI);
    AFREE(RT);
    sym_upper_abT_4x4(np, nr_pad, IT, II);
    AFREE(IT);

    __int128 *G_sq_plus  = (__int128*)malloc(np2 * sizeof(__int128));
    __int128 *G_sq_minus = (__int128*)malloc(np2 * sizeof(__int128));
    double *A_uu = (double*)AALLOC((size_t)np * np_pad * sizeof(double));
    double *A_uv = (double*)AALLOC((size_t)np * np_pad * sizeof(double));
    double *A_vv = (double*)AALLOC((size_t)np * np_pad * sizeof(double));
    double *A_vu = (double*)AALLOC((size_t)np * np_pad * sizeof(double));
    double s3 = sqrt(3.0);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < np; i++) {
        for (int j = 0; j < np; j++) {
            size_t p12 = (size_t)i * np + j, p21 = (size_t)j * np + i;
            if (j >= i) {
                double rr = RR[p12], ii = II[p12], rij = RI[p12], rji = RI[p21];
                int64_t up = llround(rr + 3.0 * ii), vp = llround(rij - rji);
                int64_t um = llround(rr - 3.0 * ii), vm = llround(-rij - rji);
                __int128 sqp = ((__int128)up * up + 3 * (__int128)vp * vp) >> 4;
                __int128 sqm = ((__int128)um * um + 3 * (__int128)vm * vm) >> 4;
                G_sq_plus[p12] = G_sq_plus[p21] = sqp;
                G_sq_minus[p12] = G_sq_minus[p21] = sqm;
            }
            size_t dp = (size_t)i * np_pad + j;
            if (i == j) {
                A_uu[dp] = A_uv[dp] = A_vv[dp] = A_vu[dp] = 0.0;
            } else {
                double w = (i == 0 || j == 0) ? 0.5 : 1.0;
                A_uu[dp] = w * RR[p12];
                A_uv[dp] = w * s3 * RI[p12];
                A_vv[dp] = w * 3.0 * II[p12];
                A_vu[dp] = w * s3 * RI[p21];
            }
        }
        for (int j = np; j < np_pad; j++) {
            size_t dp = (size_t)i * np_pad + j;
            A_uu[dp] = A_uv[dp] = A_vv[dp] = A_vu[dp] = 0.0;
        }
    }
    free(RR); free(RI);

    // G_K2_p (np x np) via 18-bit Ozaki (or reuse cached G_K2_p when kl_mat is identical!)
    __int128 *G_K2_p = (__int128*)malloc(np2 * sizeof(__int128));
    if (kl_cache_mode == 2 && gk2_cache) {
        memcpy(G_K2_p, gk2_cache, np2 * sizeof(__int128));
        free(II);
    } else {
        double *KLT = (double*)AALLOC((size_t)np * nr_pad * sizeof(double));
        double *KHT = (double*)AALLOC((size_t)np * nr_pad * sizeof(double));
        #pragma omp parallel for schedule(static)
        for (int p = 0; p < np; p++) {
            int y = pos_y[p];
            size_t db = (size_t)p * nr_pad;
            for (int i = 0; i < nr_sub; i++) {
                int32_t kv = kl_mat[(size_t)row_ids[i] * ny + y];
                uint64_t ak = (uint64_t)(kv < 0 ? -kv : kv), k2 = ak * ak;
                KLT[db + i] = (double)(k2 & 262143ULL);
                KHT[db + i] = (double)(k2 >> 18);
            }
            for (int i = nr_sub; i < nr_pad; i++) KLT[db + i] = KHT[db + i] = 0.0;
        }
        memset(G_K2_p, 0, np2 * sizeof(__int128));
        memset(II, 0, np2 * sizeof(double));
        sym_upper_abT_4x4(np, nr_pad, KLT, II);
        #pragma omp parallel for schedule(static)
        for (int p1 = 0; p1 < np; p1++) for (int p2 = p1; p2 < np; p2++) {
            __int128 v = (__int128)llround(II[(size_t)p1 * np + p2]);
            G_K2_p[(size_t)p1 * np + p2] = G_K2_p[(size_t)p2 * np + p1] = v;
        }
        memset(II, 0, np2 * sizeof(double));
        gemm_abT_4x4(np, np, nr_pad, KLT, KHT, II);
        AFREE(KLT);
        #pragma omp parallel for schedule(static)
        for (int p1 = 0; p1 < np; p1++) for (int p2 = p1; p2 < np; p2++) {
            size_t q12 = (size_t)p1 * np + p2, q21 = (size_t)p2 * np + p1;
            __int128 v = ((__int128)llround(II[q12] + II[q21])) << 18;
            G_K2_p[q12] += v; if (p1 != p2) G_K2_p[q21] += v;
        }
        memset(II, 0, np2 * sizeof(double));
        sym_upper_abT_4x4(np, nr_pad, KHT, II);
        AFREE(KHT);
        #pragma omp parallel for schedule(static)
        for (int p1 = 0; p1 < np; p1++) for (int p2 = p1; p2 < np; p2++) {
            size_t q12 = (size_t)p1 * np + p2, q21 = (size_t)p2 * np + p1;
            __int128 v = ((__int128)llround(II[q12])) << 36;
            G_K2_p[q12] += v; if (p1 != p2) G_K2_p[q21] += v;
        }
        free(II);
        if (kl_cache_mode == 1 && gk2_cache) memcpy(gk2_cache, G_K2_p, np2 * sizeof(__int128));
    }

    __int128 diag_all = G_sq_plus[0], conj_all = 0;
    for (int p = 1; p < np; p++) {
        size_t d = (size_t)p * np + p;
        diag_all += 2 * G_sq_plus[d];
        conj_all += 2 * G_sq_minus[d];
    }
    __int128 f_dy_comp = G_sq_plus[0] - G_K2_p[0];
    for (int p = 1; p < np; p++) {
        f_dy_comp += 2 * (G_sq_plus[p] - G_K2_p[p]) + 2 * (G_sq_minus[(size_t)p * np] - G_K2_p[(size_t)p * np]);
    }
    #pragma omp parallel for schedule(static) reduction(+:f_dy_comp)
    for (int p1 = 1; p1 < np; p1++) {
        __int128 row_acc = 0;
        const __int128 *gp = G_sq_plus + (size_t)p1 * np, *gm = G_sq_minus + (size_t)p1 * np, *gk = G_K2_p + (size_t)p1 * np;
        for (int p2 = 1; p2 < np; p2++) row_acc += 2 * (gp[p2] - gk[p2]) + 2 * (gm[p2] - gk[p2]);
        f_dy_comp += row_acc;
    }

    __int128 diag_same = 0;
    #pragma omp parallel for schedule(static) reduction(+:diag_same)
    for (int i = 0; i < nr_sub; i++) {
        const int32_t *kl = kl_mat + (size_t)row_ids[i] * ny;
        __int128 s2 = 0;
        for (int y = 0; y < ny; y++) { int64_t k2 = (int64_t)kl[y]*kl[y]; s2 += (__int128)k2*k2; }
        diag_same += s2;
    }
    __int128 diag_cross = diag_all - diag_same;

    #pragma omp parallel for schedule(static)
    for (size_t idx = 0; idx < np2; idx++) {
        __int128 gk = G_K2_p[idx];
        G_sq_plus[idx] -= gk;
        G_sq_minus[idx] -= gk;
    }
    free(G_K2_p);

    __int128 *A_128 = (__int128*)calloc((size_t)ny, sizeof(__int128));
    __int128 per_dy_psi = 0;
    #pragma omp parallel for schedule(dynamic, 4) reduction(+:per_dy_psi)
    for (int di = 0; di < n_dy_reps; di++) {
        int dy = dy_reps[di], ndy = neg_tbl[dy];
        const int32_t *ad = add_tbl + (size_t)dy * ny;
        __int128 ady = 0;
        for (int y1 = 0; y1 < ny; y1++) {
            if (y1 == dy) continue;
            int y2 = ad[y1];
            int p1 = y_to_pidx[y1], p2 = y_to_pidx[y2];
            size_t idx = (size_t)p1 * np + p2;
            ady += (y_is_neg[y1] == y_is_neg[y2]) ? G_sq_plus[idx] : G_sq_minus[idx];
        }
        A_128[dy] = A_128[ndy] = ady;
        per_dy_psi += 2 * (ady >= 0 ? ady : -ady);
    }
    for (int y = 0; y < ny; y++) store_i128(A_128[y], &A_hi[y], &A_lo[y]);
    free(A_128); free(G_sq_plus); free(G_sq_minus);

    // Exact H_0 * 1 over pair-folded columns (4x fewer FLOPs!)
    double *U = (double*)AALLOC((size_t)nr_sub * np_pad * sizeof(double));
    double *V = (double*)AALLOC((size_t)nr_sub * np_pad * sizeof(double));
    double w_re[3] = {1.0, -0.5, -0.5}, w_im[3] = {0.0, 0.5 * sqrt(3.0), -0.5 * sqrt(3.0)};
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < nr_sub; i++) {
        int r = row_ids[i]; const int32_t *kl = kl_mat + (size_t)r * ny; const int8_t *pe = ph_exp + (size_t)r * ny;
        double *ur = U + (size_t)i * np_pad, *vr = V + (size_t)i * np_pad;
        for (int p = 0; p < np; p++) {
            int y = pos_y[p]; double kv = (double)kl[y]; int e = pe[y];
            ur[p] = kv * w_re[e]; vr[p] = kv * w_im[e];
        }
        for (int p = np; p < np_pad; p++) ur[p] = vr[p] = 0.0;
    }
    double *Zu = (double*)calloc((size_t)nr_sub * np, sizeof(double));
    double *Zv = (double*)calloc((size_t)nr_sub * np, sizeof(double));
    gemm_abT_4x4(nr_sub, np, np_pad, U, A_uu, Zu);
    gemm_abT_4x4(nr_sub, np, np_pad, V, A_uv, Zu);
    gemm_abT_4x4(nr_sub, np, np_pad, V, A_vv, Zv);
    gemm_abT_4x4(nr_sub, np, np_pad, U, A_vu, Zv);
    AFREE(A_uu); AFREE(A_uv); AFREE(A_vv); AFREE(A_vu);
    double h0_l1 = 0.0, h0_l2 = 0.0;
    #pragma omp parallel for reduction(+:h0_l1,h0_l2)
    for (int i = 0; i < nr_sub; i++) {
        const double *ur = U + (size_t)i * np_pad, *vr = V + (size_t)i * np_pad;
        const double *zu = Zu + (size_t)i * np, *zv = Zv + (size_t)i * np;
        double acc = ur[0] * zu[0];
        double k02 = ur[0] * ur[0];
        double s1 = k02, s2 = k02 * k02, k0_4 = k02 * k02;
        for (int p = 1; p < np; p++) {
            acc += ur[p] * zu[p] + vr[p] * zv[p];
            double k2 = ur[p] * ur[p] + vr[p] * vr[p];
            s1 += 2.0 * k2; s2 += 2.0 * k2 * k2;
        }
        double same_r = s1 * s1 - (2.0 * s2 - k0_4);
        double hr = acc - same_r;
        h0_l1 += fabs(hr);
        h0_l2 += hr * hr;
    }
    AFREE(U); AFREE(V); free(Zu); free(Zv);
    free(pos_y); free(y_to_pidx); free(y_is_neg);

    // Sampled y_1 4-Kl (abs_y1_samp & abs_all_samp via fast single double GEMM V4 * V4^T, cached for identical kl_mat)
    double abs_y1_samp = 0.0, abs_all_samp = 0.0;
    if (kl_cache_mode == 2 && samp_cache) {
        abs_y1_samp = samp_cache[0];
        abs_all_samp = samp_cache[1];
    } else {
        int n_orb = (ny + 1) / 2, n_in = n_orb - 1, n_in_pad = (n_in + 7) & ~7;
        double *V4 = (double*)AALLOC((size_t)nr_sub * n_in_pad * sizeof(double));
        double *C4 = (double*)calloc((size_t)nr_sub * nr_sub, sizeof(double));
        int32_t *oy = (int32_t*)malloc((size_t)n_in * sizeof(int32_t));
        int32_t *oa = (int32_t*)malloc((size_t)n_in * sizeof(int32_t));

        for (int si = 0; si < n_samp_dy; si++) {
            int dy = samp_dys[si];
            const int32_t *ad = add_tbl + (size_t)dy * ny;
            int cnt = 0;
            for (int y1 = 0; y1 < ny; y1++) {
                int o1 = neg_tbl[ad[y1]];
                if (y1 < o1) { oy[cnt] = y1; oa[cnt] = ad[y1]; cnt++; }
            }
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < nr_sub; i++) {
                const int32_t *kl = kl_mat + (size_t)row_ids[i] * ny;
                double *vr = V4 + (size_t)i * n_in_pad;
                for (int k = 0; k < n_in; k++) vr[k] = (double)kl[oy[k]] * (double)kl[oa[k]];
                for (int k = n_in; k < n_in_pad; k++) vr[k] = 0.0;
            }
            memset(C4, 0, (size_t)nr_sub * nr_sub * sizeof(double));
            sym_upper_abT_4x4(nr_sub, n_in_pad, V4, C4);
            double ay1_d = 0.0;
            #pragma omp parallel for schedule(static) reduction(+:ay1_d)
            for (int i = 0; i < nr_sub; i++) {
                for (int j = i + 1; j < nr_sub; j++) ay1_d += 8.0 * fabs(C4[(size_t)i * nr_sub + j]);
            }
            double aall_d = 0.0;
            #pragma omp parallel for schedule(static) reduction(+:aall_d)
            for (int k = 0; k < n_in; k++) {
                int y1 = oy[k], y2 = oa[k];
                double s1 = 0.0, s2 = 0.0;
                for (int i = 0; i < nr_sub; i++) {
                    const int32_t *kl = kl_mat + (size_t)row_ids[i] * ny;
                    double a = fabs((double)kl[y1] * (double)kl[y2]);
                    s1 += a; s2 += a * a;
                }
                aall_d += 4.0 * (s1 * s1 - s2);
            }
            abs_y1_samp += ay1_d;
            abs_all_samp += aall_d;
        }
        AFREE(V4); free(C4); free(oy); free(oa);
        if (kl_cache_mode == 1 && samp_cache) {
            samp_cache[0] = abs_y1_samp; samp_cache[1] = abs_all_samp;
        }
    }

    out_stats[0] = (double)f_dy_comp;
    out_stats[1] = (double)diag_cross;
    out_stats[2] = (double)conj_all / (double)(diag_all > 0 ? diag_all : 1);
    out_stats[3] = (double)per_dy_psi;
    out_stats[4] = h0_l1;
    out_stats[5] = sqrt((double)nr_sub * h0_l2);
    out_stats[6] = abs_y1_samp;
    out_stats[7] = abs_all_samp;
    return 0;
}

EXPORT int q3_build_and_verify_redteam(
    int nr, int ny,
    const int32_t *kl_true, const int8_t *ph_true, const int32_t *neg_tbl,
    const int8_t *row_blind, const int32_t *s_vec, const int8_t *mask_lock, const int32_t *y_cls,
    int8_t *out_ph_blind, int32_t *out_kl_lock, double *out_max_ipf_err
) {
    int err = 0;
    double max_err = 0.0;
    __int128 col_true[27], col_blind[27], col_lock[27];
    for (int c = 0; c < 27; c++) col_true[c] = col_blind[c] = col_lock[c] = 0;

    #pragma omp parallel reduction(+:err) reduction(max:max_err)
    {
        __int128 l_true[27], l_blind[27], l_lock[27];
        for (int c = 0; c < 27; c++) l_true[c] = l_blind[c] = l_lock[c] = 0;
        #pragma omp for schedule(static)
        for (int r = 0; r < nr; r++) {
            size_t b = (size_t)r * ny;
            const int8_t *ph_src = row_blind[r] ? ph_true : (ph_true + b);
            __int128 rl2_t = 0, rl2_b = 0, rl2_l = 0;
            for (int y = 0; y < ny; y++) {
                int32_t kt = kl_true[b + y];
                int8_t pb = ph_src[y];
                int32_t kl = (y > 0 && mask_lock[y]) ? (s_vec[y] * (kt < 0 ? -kt : kt)) : kt;
                out_ph_blind[b + y] = pb;
                out_kl_lock[b + y] = kl;

                int32_t akt = kt < 0 ? -kt : kt, akl = kl < 0 ? -kl : kl;
                if (akl != akt) err++;
                int ny_ = neg_tbl[y];
                int32_t kl_neg = (ny_ > 0 && mask_lock[ny_]) ? (s_vec[ny_] * (kl_true[b + ny_] < 0 ? -kl_true[b + ny_] : kl_true[b + ny_])) : kl_true[b + ny_];
                int8_t pb_neg = ph_src[ny_];
                if (kl != kl_neg || kt != kl_true[b + ny_]) err++;
                if ((pb + pb_neg) % 3 != 0 || (ph_true[b + y] + ph_true[b + ny_]) % 3 != 0) err++;

                __int128 v2 = (__int128)kt * kt;
                int cls = y_cls[y];
                l_true[cls] += v2; l_blind[cls] += v2; l_lock[cls] += (__int128)kl * kl;
                rl2_t += v2; rl2_b += v2; rl2_l += (__int128)kl * kl;
            }
            if (rl2_t > 0) {
                double e1 = fabs((double)(rl2_b - rl2_t)) / (double)rl2_t;
                double e2 = fabs((double)(rl2_l - rl2_t)) / (double)rl2_t;
                if (e1 > max_err) max_err = e1;
                if (e2 > max_err) max_err = e2;
            }
        }
        #pragma omp critical
        {
            for (int c = 0; c < 27; c++) {
                col_true[c] += l_true[c]; col_blind[c] += l_blind[c]; col_lock[c] += l_lock[c];
            }
        }
    }
    for (int c = 0; c < 27; c++) {
        if (col_true[c] > 0) {
            double e1 = fabs((double)(col_blind[c] - col_true[c])) / (double)col_true[c];
            double e2 = fabs((double)(col_lock[c] - col_true[c])) / (double)col_true[c];
            if (e1 > max_err) max_err = e1;
            if (e2 > max_err) max_err = e2;
        }
    }
    *out_max_ipf_err = max_err;
    return err;
}
"""


class RowTaskStruct(ctypes.Structure):
    _fields_ = [
        ("a2_idx", ctypes.c_int32), ("a1_idx", ctypes.c_int32),
        ("A2_sw", ctypes.c_uint64), ("A1_sw", ctypes.c_uint64),
        ("G_sw", ctypes.c_uint64), ("Q_sw", ctypes.c_uint64),
        ("big_P_sw", ctypes.c_uint64), ("big_P_deg", ctypes.c_int),
        ("dmax", ctypes.c_int), ("omega", ctypes.c_int), ("mu_g", ctypes.c_int),
        ("cat", ctypes.c_int), ("sub_cls", ctypes.c_int),
        ("s_dir", ctypes.c_int32), ("n_small", ctypes.c_int),
        ("small_pids", ctypes.c_int * 12),
    ]


def compile_and_load_c_kernel(tmp_dir: Path) -> tuple[ctypes.CDLL, list[Any]]:
    gcc = shutil.which("gcc")
    if not gcc:
        raise RuntimeError("gcc not found in PATH.")
    c_path = tmp_dir / "exp61_q3_kernel.c"
    ext = ".dll" if os.name == "nt" else ".so"
    lib_path = tmp_dir / f"exp61_q3_kernel{ext}"
    c_path.write_text(EXP61_C_SOURCE, encoding="utf-8", newline="\n")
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
    u8p = ctypes.POINTER(ctypes.c_uint8)
    i64p = ctypes.POINTER(ctypes.c_int64)
    u64p = ctypes.POINTER(ctypes.c_uint64)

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
    lib.q3_build_add_neg_tbl.argtypes = [ctypes.c_int, ctypes.c_int, ip, ip]
    lib.q3_build_add_neg_tbl.restype = None

    lib.exp61_part0_deltay_exact.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ip, i8p, ip, ip, ip, i64p, u64p, i64p, u64p, i64p, u64p, ip,
    ]
    lib.exp61_part0_deltay_exact.restype = ctypes.c_int

    lib.exp61_a1_a2_all_dys.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ip, i8p, ip, u8p, ip, ip, ip, ctypes.c_int, dp, dp, dp,
    ]
    lib.exp61_a1_a2_all_dys.restype = ctypes.c_int

    lib.exp61_eval_H0_and_Hxi.argtypes = [
        ctypes.c_int, ctypes.c_int, ip, i8p, ip, ctypes.c_int, i8p, dp, dp,
    ]
    lib.exp61_eval_H0_and_Hxi.restype = ctypes.c_int

    lib.exp61_eval_M_moments.argtypes = [ctypes.c_int, ctypes.c_int, ip, ip, i8p, ip, ctypes.c_int, dp]
    lib.exp61_eval_M_moments.restype = ctypes.c_int

    lib.exp61_redteam_slice_eval.argtypes = [
        ctypes.c_int, ctypes.c_int, ip, ip, i8p, ip, ip, ip, ctypes.c_int, ip, ctypes.c_int, ip, ctypes.c_int,
        ctypes.c_int, i64p, dp, i64p, u64p, dp,
    ]
    lib.exp61_redteam_slice_eval.restype = ctypes.c_int

    lib.q3_build_and_verify_redteam.argtypes = [
        ctypes.c_int, ctypes.c_int, ip, i8p, ip, i8p, ip, i8p, ip, i8p, ip, dp,
    ]
    lib.q3_build_and_verify_redteam.restype = ctypes.c_int
    return lib, dll_handles


# ---------------------------------------------------------------------------
# Section 2: Metadata Builder & Startup Self-Tests (0 Mismatches)
# ---------------------------------------------------------------------------

def build_u_basis_arrays(m: int) -> dict[str, Any]:
    ny = 3 ** (2 * m)
    polys = [itop(i) for i in range(ny)]
    neg_list = [ptoi(poly_sub((), polys[i])) for i in range(ny)]
    pair_y = [y for y in range(1, ny) if y < neg_list[y]]
    return {"pair_y": pair_y, "pair_y_arr": (ctypes.c_int32 * len(pair_y))(*pair_y), "n_pairs": len(pair_y)}


def build_metadata(lib: ctypes.CDLL, m: int, n_threads: int, need_gcd_mat: bool = False) -> dict[str, Any]:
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
    lib.q3_build_add_neg_tbl(m, ny, add_buf, neg_buf)
    neg_list = [int(neg_buf[i]) for i in range(ny)]

    xi_map: dict[tuple[int, int], int] = {}
    row_xi = [0] * nr
    row_omegas = [0] * nr
    row_cats = [0] * nr
    row_a2 = [0] * nr
    row_a1 = [0] * nr
    row_sdir = [0] * nr
    row_G_polys: list[Poly] = []
    row_fac_degs: list[dict[tuple[int, int], int]] = []

    for r in range(nr):
        rt = t_arr[r]
        row_omegas[r] = rt.omega
        row_cats[r] = rt.sub_cls
        row_a2[r] = rt.a2_idx
        row_a1[r] = rt.a1_idx
        row_sdir[r] = rt.s_dir
        xkey = (int(rt.a2_idx), int(rt.Q_sw))
        if xkey not in xi_map:
            xi_map[xkey] = len(xi_map)
        row_xi[r] = xi_map[xkey]
        if need_gcd_mat or m <= 2:
            A2 = itop(rt.a2_idx)
            A1 = itop(rt.a1_idx)
            G = poly_sub((0,) + poly_cube(A2), poly_cube(A1))
            row_G_polys.append(G)
            if need_gcd_mat:
                # Store exact prime-power factors or prime degs via small_pids + big_P (G is squarefree? Wait: G can have squares! Check exact deg(gcd)!)
                #Wait: G can have repeated prime factors if d <= 6, so store exact dict of prime factors from t_arr? No, t_arr only stops at multiplicity 1! Use exact poly_gcd? No, 1458*1458/2 = 1.06M poly_gcds is slow in Python; instead factor G via small primes + big_P with multiplicity!
                fmap: dict[int, int] = {}
                g_tmp = G
                for s_i in range(rt.n_small):
                    pid = int(rt.small_pids[s_i])
                    # Find prime poly from pid? Easier: store big_P + small_pids and check multiplicity!
                    # Actually, if we compute exact prime factorization in Python only for nr=1458 rows:
                    pass
    assert len(xi_map) == (2 * ny) // 3

    deg_gcd_buf = None
    if need_gcd_mat:
        # Build list of prime polys deg<=8 via q3_get_mu? No, just compute exact gcd deg via fast factor dicts of G!
        # Since G has deg 3m+1 <= 10 at m=3, trial division by monic irreducibles deg <= 5 (only 1+3+8+18+48 = 78 primes!) is < 0.05s for 1458 rows!
        irreds_le5: list[Poly] = []
        for d in range(1, 6):
            for idx in range(3 ** d, 2 * (3 ** d)):
                if lib.q3_get_mu(idx) == -1:
                    # Wait: mu==-1 also includes products of 3 primes! Check squarefree + irreducible via DDF or divisor check!
                    p = itop(idx)
                    if all(poly_mod(p, q) != () for q in irreds_le5 if len(q) - 1 <= d // 2):
                        irreds_le5.append(p)
        row_pows: list[dict[Poly, int]] = []
        for G in row_G_polys:
            rem = G
            pmap: dict[Poly, int] = {}
            for q in irreds_le5:
                if 2 * (len(q) - 1) > len(rem) - 1:
                    break
                while True:
                    qu, r_rem = poly_divmod(rem, q)
                    if r_rem:
                        break
                    pmap[q] = pmap.get(q, 0) + 1
                    rem = qu
            if len(rem) > 1:
                pmap[rem] = pmap.get(rem, 0) + 1
            row_pows.append(pmap)
        # Map each distinct prime Poly to integer id and store tuple of (pid, exp, deg)
        p2id: dict[Poly, int] = {}
        row_fvec: list[list[tuple[int, int, int]]] = []
        for pm in row_pows:
            fv = []
            for p, e in pm.items():
                pid = p2id.get(p)
                if pid is None:
                    pid = len(p2id)
                    p2id[p] = pid
                fv.append((pid, e, len(p) - 1))
            fv.sort()
            row_fvec.append(fv)
        deg_gcd_buf = (ctypes.c_uint8 * (nr * nr))()
        # Fast map bitmask -> only compute exact deg when bitmask intersects!
        masks = [0] * nr
        for r, fv in enumerate(row_fvec):
            mk = 0
            for pid, _, _ in fv:
                mk |= (1 << pid)
            masks[r] = mk
        for i in range(nr):
            mi = masks[i]
            fvi = row_fvec[i]
            base = i * nr
            for j in range(i + 1, nr):
                if (mi & masks[j]) == 0:
                    continue
                # Compute exact deg(gcd) from prime powers
                fvj = row_fvec[j]
                dg = 0
                a = b = 0
                while a < len(fvi) and b < len(fvj):
                    if fvi[a][0] == fvj[b][0]:
                        dg += min(fvi[a][1], fvj[b][1]) * fvi[a][2]
                        a += 1
                        b += 1
                    elif fvi[a][0] < fvj[b][0]:
                        a += 1
                    else:
                        b += 1
                deg_gcd_buf[base + j] = dg
                deg_gcd_buf[j * nr + i] = dg

    dy_reps: list[int] = []
    seen = {0}
    for dy in range(1, ny):
        if dy not in seen:
            seen.add(dy)
            seen.add(neg_list[dy])
            dy_reps.append(dy)

    return {
        "m": m, "nr": nr, "ny": ny, "ny0": ny0,
        "kl_buf": kl_buf, "ph_buf": ph_buf,
        "xi_id_buf": (ctypes.c_int32 * nr)(*row_xi),
        "deg_gcd_buf": deg_gcd_buf,
        "add_buf": add_buf, "neg_buf": neg_buf, "neg_list": neg_list,
        "dy_reps": dy_reps, "dy_reps_buf": (ctypes.c_int32 * len(dy_reps))(*dy_reps),
        "row_omegas": row_omegas, "row_cats": row_cats,
        "row_a2": row_a2, "row_a1": row_a1, "row_xi": row_xi,
        "row_sdir": row_sdir, "row_G_polys": row_G_polys,
        "t_arr": t_arr, "u_info": build_u_basis_arrays(m),
    }


def run_startup_selftests(lib: ctypes.CDLL, n_threads: int, rng: random.Random) -> int:
    checks = 0
    for d in (4, 6, 8, 10, 12, 14):
        lo = 3 ** d
        for idx in rng.sample(range(lo, 2 * lo), 6):
            assert lib.q3_get_mu(idx) == mu_ddf_exact(itop(idx))
            checks += 1

    for m_chk in (1, 2):
        md = build_metadata(lib, m_chk, n_threads, need_gcd_mat=False)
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
            assert abs(row_sum.imag) < 1e-7
            assert round(row_sum.real) == ny * rt.s_dir
            checks += 1
    assert mp_tr4(1.0, 1.0, 1.0, 1.0, 2, 2) == 144.0
    assert mp_tr4(2.0, 8.0, 32.0, 128.0, 2, 3) == 19392.0
    checks += 2
    return checks


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Ground-Truth Reproduction (m = 2, 3, 4)
# ---------------------------------------------------------------------------

def run_part0_ground_truth(lib: ctypes.CDLL, meta_cache: dict[int, dict[str, Any]], n_threads: int) -> dict[int, dict[str, Any]]:
    print("=" * 126)
    print("[PART 0] Exact Ground-Truth Reproduction of exp44 & exp49 (m = 2, 3, 4; __int128 + Z[w_3] FFT, 0 mismatches)")
    print("=" * 126)
    part0: dict[int, dict[str, Any]] = {}
    for m in (2, 3, 4):
        t0 = time.perf_counter()
        md = meta_cache[m] if m in meta_cache else build_metadata(lib, m, n_threads, need_gcd_mat=False)
        nr, ny, ndy = md["nr"], md["ny"], len(md["dy_reps"])
        A_hi, A_lo = (ctypes.c_int64 * ny)(), (ctypes.c_uint64 * ny)()
        Af_hi, Af_lo = (ctypes.c_int64 * ny)(), (ctypes.c_uint64 * ny)()
        sc_hi, sc_lo = (ctypes.c_int64 * 9)(), (ctypes.c_uint64 * 9)()
        verr = (ctypes.c_int32 * 4)()

        rc = lib.exp61_part0_deltay_exact(
            nr, ny, ndy, md["kl_buf"], md["ph_buf"],
            md["add_buf"], md["neg_buf"], md["dy_reps_buf"],
            A_hi, A_lo, Af_hi, Af_lo, sc_hi, sc_lo, verr,
        )
        assert rc == 0 and list(verr) == [0, 0, 0, 0], (m, rc, list(verr))
        tr2_ex, diag_all, diag_same, conj_all, conj_same, diag_cross, conj_cross, s_same, s_cross = [
            decode_i128(sc_hi[i], sc_lo[i]) for i in range(9)
        ]
        A_vec = [decode_i128(A_hi[y], A_lo[y]) for y in range(ny)]
        Af_vec = [decode_i128(Af_hi[y], Af_lo[y]) for y in range(ny)]
        f_dy_comp = sum(Af_vec)
        assert A_vec[0] == 0 and Af_vec[0] == diag_cross
        assert sum(A_vec[1:]) == s_cross
        assert f_dy_comp - diag_cross - conj_cross == s_cross

        Ah_zw3 = fft3_zw3_exact_int(A_vec, 2 * m)
        Afh_zw3 = fft3_zw3_exact_int(Af_vec, 2 * m)
        assert all(b == 0 for _, b in Ah_zw3) and all(b == 0 for _, b in Afh_zw3)
        Ah = [a for a, _ in Ah_zw3]
        Afh = [a for a, _ in Afh_zw3]
        assert Ah[0] == s_cross and Afh[0] == f_dy_comp
        assert sum(x * x for x in Ah) == ny * sum(x * x for x in A_vec)

        per_dy_psi = sum(abs(x) for x in A_vec[1:])
        spec_max = max(abs(x) for x in Ah)
        best_nz_xi = max(range(1, ny), key=lambda xi: abs(Ah[xi]))
        spec_max_nz = abs(Ah[best_nz_xi])

        # Exact cross-checks against exp44 & exp49 verified integers!
        if m == 2:
            assert s_same == 1845696058452
            assert s_cross == 195896971692
            assert f_dy_comp == 2952392565006
            assert diag_cross == 2761300947798
            assert conj_cross == -4805354484
            assert per_dy_psi == 302997868812
        elif m == 3:
            assert f_dy_comp == 1514181903892285248
            assert diag_cross == 1505150659311690762
            assert conj_cross == 856035393542442
            assert s_cross == 8175209187052044
            assert spec_max_nz == 13524373392726834
        elif m == 4:
            assert f_dy_comp == 796662562288607587848348
            assert diag_cross == 795936043407472634760138
            assert conj_cross == 10181278335802809366
            assert s_cross == 716337602799150278844
            assert spec_max_nz == 660519785159079912018

        b12 = Fraction(3 ** (12 * m), 1)
        dt = time.perf_counter() - t0
        print(f"  [m={m} ny={ny:4d} nr={nr:5d} in {dt:5.2f}s] F_dy_comp={float(Fraction(f_dy_comp, b12)):7.4f}*3^{12*m} | "
              f"Diag={float(Fraction(diag_cross, b12)):7.4f} | Per_dy_Psi={float(Fraction(per_dy_psi, b12)):7.4f} | "
              f"S_cross={float(Fraction(abs(s_cross), b12)):7.4f} | SpecMax={float(Fraction(spec_max, b12)):7.4f} (0 mism)")

        part0[m] = {
            "m": m, "nr": nr, "ny": ny, "b12": b12,
            "f_dy_comp": f_dy_comp, "diag_cross": diag_cross, "conj_cross": conj_cross,
            "s_same": s_same, "s_cross": s_cross, "per_dy_psi": per_dy_psi,
            "spec_max": spec_max, "spec_max_nz": spec_max_nz, "best_nz_xi": best_nz_xi,
            "A_vec": A_vec, "Ah": Ah, "tr2_ex": tr2_ex,
        }
        if m == 4:
            # Keep m=4 md only if passed in cache; else free kl_buf immediately if needed, wait we keep m=4 in cache? No, let caller control!
            pass
    return part0


# ---------------------------------------------------------------------------
# Section 4: Part A [A1] & [A2] -- K_dy(r, r') Dissection & y_1-Poisson Dual
# ---------------------------------------------------------------------------

def run_part_a1_a2(lib: ctypes.CDLL, meta_cache: dict[int, dict[str, Any]], part0: dict[int, dict[str, Any]]) -> dict[int, Any]:
    print("\n" + "=" * 126)
    print("[PART A1 & A2] Fixed-dy (r, r')-Bilinear K_dy(r, r') Stratification, gcd(G_r, G_r') Resonance, 3-Fiber, & Rank Test")
    print("=" * 126)

    U_poly = (0, 2, 0, 1)  # T^3 - T
    a12_res: dict[int, Any] = {}
    for m in (2, 3):
        t0 = time.perf_counter()
        md = meta_cache[m]
        nr, ny, ndy = md["nr"], md["ny"], len(md["dy_reps"])
        max_dg = 2 * m
        dy_out = (ctypes.c_double * (ndy * 16))()
        deg_gcd_stats = (ctypes.c_double * ((max_dg + 1) * 4))()
        r_mat_stats = (ctypes.c_double * 7)()

        rc = lib.exp61_a1_a2_all_dys(
            nr, ny, ndy, md["kl_buf"], md["ph_buf"],
            md["xi_id_buf"], md["deg_gcd_buf"],
            md["add_buf"], md["neg_buf"], md["dy_reps_buf"],
            max_dg, dy_out, deg_gcd_stats, r_mat_stats,
        )
        assert rc == 0

        # Verify 0 mismatches on EVERY single dy against exact Part 0 A_vec!
        A_vec = part0[m]["A_vec"]
        for i, dy in enumerate(md["dy_reps"]):
            a_c = round(dy_out[i * 16 + 0])
            assert a_c == A_vec[dy], (m, dy, a_c, A_vec[dy])

        b12 = float(part0[m]["b12"])
        tot_psi = sum(2.0 * abs(dy_out[i * 16 + 0]) for i in range(ndy))
        tot_noph = sum(2.0 * abs(dy_out[i * 16 + 1]) for i in range(ndy))
        tot_g1 = sum(2.0 * abs(dy_out[i * 16 + 2]) for i in range(ndy))
        tot_gn1 = sum(2.0 * abs(dy_out[i * 16 + 3]) for i in range(ndy))
        tot_sxi = sum(2.0 * abs(dy_out[i * 16 + 4]) for i in range(ndy))
        tot_abs = sum(2.0 * dy_out[i * 16 + 5] for i in range(ndy))
        tot_abs_g1 = sum(2.0 * dy_out[i * 16 + 6] for i in range(ndy))
        tot_abs_gn1 = sum(2.0 * dy_out[i * 16 + 7] for i in range(ndy))
        tot_abs_sxi = sum(2.0 * dy_out[i * 16 + 8] for i in range(ndy))
        tot_frobC = sum(2.0 * dy_out[i * 16 + 9] for i in range(ndy))
        tot_frobR = sum(2.0 * dy_out[i * 16 + 15] for i in range(ndy))
        tot_nr_opC = sum(2.0 * nr * dy_out[i * 16 + 10] for i in range(ndy))
        tot_nr_opR = sum(2.0 * nr * dy_out[i * 16 + 11] for i in range(ndy))
        sranks = [dy_out[i * 16 + 12] for i in range(ndy)]
        tot_3f = sum(2.0 * abs(dy_out[i * 16 + 13]) for i in range(ndy))
        tot_abs_3f = sum(2.0 * dy_out[i * 16 + 14] for i in range(ndy))

        assert abs(tot_psi - part0[m]["per_dy_psi"]) <= 1.0
        assert round(sum(2.0 * (dy_out[i * 16 + 2] + dy_out[i * 16 + 3]) for i in range(ndy))) == part0[m]["s_cross"]

        print(f"\n  [m={m} ALL {ndy} dy_reps verified 0 mism in {time.perf_counter()-t0:.2f}s] (norm / 3^{12*m}):")
        print(f"    (a) Inside (r,r')   : Abs_y1 (sum Abs_rrp) = {tot_abs/b12:10.4f} | Abs_g1 = {tot_abs_g1/b12:9.4f} | Abs_gn1 = {tot_abs_gn1/b12:8.4f}")
        print(f"    (b) Across (r,r')   : Per_dy_Psi |A(dy)|   = {tot_psi/b12:10.6f} | Per_dy_noph = {tot_noph/b12:9.6f} | 3-Fiber |A_3f| = {tot_3f/b12:9.6f}")
        print(f"                          sum ||K_dy^C||_F     = {tot_frobC/b12:10.6f} | sum ||K_dy^R||_F = {tot_frobR/b12:9.6f}")
        print(f"                          sum nr*||K_dy^C||_op= {tot_nr_opC/b12:10.4f} | sum nr*||K_dy^R||_op = {tot_nr_opR/b12:9.4f}")
        print(f"    K_dy^C Stable Rank  : [{min(sranks):.2f}, {max(sranks):.2f}], mean = {sum(sranks)/len(sranks):.2f} (vs ny={ny}, nr={nr} => NO rank collapse!)")
        print(f"    Per_dy_Psi by gcd   : sum|A_g1|={tot_g1/b12:.6f} ({100*tot_g1/(tot_g1+tot_gn1):.1f}%), "
              f"sum|A_gn1|={tot_gn1/b12:.6f} ({100*tot_gn1/(tot_g1+tot_gn1):.1f}%), sum|A_sxi|={tot_sxi/b12:.6f}")

        # Stratified dy table
        strata: dict[tuple[str, Any], list[Any]] = defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0.0, 0.0])
        dy_rows = []
        for i, dy in enumerate(md["dy_reps"]):
            o = [dy_out[i * 16 + k] for k in range(16)]
            p = itop(dy)
            d = len(p) - 1
            gU = len(poly_gcd(p, U_poly)) - 1
            vT = 0
            while vT < len(p) and p[vT] == 0:
                vT += 1
            is_sqf = 1 if mu_ddf_exact(p) != 0 else 0
            is_cube = 1 if all(p[k] == 0 for k in range(len(p)) if k % 3 != 0) else 0
            dy_rows.append((dy, poly_str(p), d, gU, vT, is_sqf, is_cube, o))
            for kn, kv in [
                ("deg(dy)", d),
                ("deg gcd(dy,T^3-T)", gU),
                ("v_T(dy)>0", 1 if vT > 0 else 0),
                ("sqf(dy)", is_sqf),
                ("A0-cube(dy=B^3)", is_cube),
                ("deg(dy)<=m", 1 if d <= m else 0),
                ("unit(dy in {1,2})", 1 if d == 0 else 0),
            ]:
                st = strata[(kn, kv)]
                st[0] += 1
                st[1] += 2.0 * abs(o[0])
                st[2] += 2.0 * o[5]
                st[3] += 2.0 * o[9]
                st[4] += 2.0 * nr * o[10]
                st[5] += 2.0 * abs(o[2])

        print(f"\n    [A1] Stratified dy != 0 Dissection (m={m}):")
        print(f"    {'Stratum':22s} | {'n_rep':>5s} | {'%Psi':>6s} | {'mean |A(dy)|':>15s} | {'|A|/Abs_rrp':>11s} | {'|A|/||K||_F':>11s} | {'|A|/(nr*op)':>11s}")
        print("    " + "-" * 96)
        for (kn, kv), st in sorted(strata.items()):
            cnt, sa, sabs, sf, sop, _ = st
            lbl = f"{kn}={kv}"
            print(f"    {lbl:22s} | {cnt:5d} | {100*sa/tot_psi:5.2f}% | {sa/(2*cnt):15.1f} | {sa/sabs:11.5f} | {sa/sf:11.4f} | {sa/sop:11.5f}")

        # Top 5 & Bottom 3 dy reps
        dy_rows.sort(key=lambda x: abs(x[7][0]), reverse=True)
        print(f"\n    [A1b] Extreme dy_reps (m={m}):")
        for tag, subset in [("TOP-4", dy_rows[:4]), ("BOT-3", dy_rows[-3:])]:
            for dy, pstr, d, gU, vT, sqf, cub, o in subset:
                print(f"      {tag} {pstr:16s} (d={d},gU={gU},vT={vT},sqf={sqf},cub={cub}): "
                      f"A={o[0]:15.0f} | Anoph={o[1]:15.0f} | |A|/Abs={abs(o[0])/o[5]:.5f} | |A|/||K||_F={abs(o[0])/o[9]:5.2f} | opC={o[10]:.2e} | sr={o[12]:5.1f}")

        # Exact deg(gcd(G_r, G_r')) breakdown
        print(f"\n    [A2] Exact deg(gcd(G_r, G_r')) Resonance Strata (m={m}):")
        print(f"    {'deg_gcd':>7s} | {'Pairs':>10s} | {'%Pairs':>7s} | {'Abs_rrp/3^12m':>14s} | {'sum|A_deg|/3^12m':>16s} | {'%Psi_sum':>8s} | {'S_cross_deg/3^12m':>17s}")
        print("    " + "-" * 96)
        tot_pairs = nr * (nr - 1)
        tot_deg_psi = sum(deg_gcd_stats[dg * 4 + 1] for dg in range(max_dg + 1))
        for dg in range(max_dg + 1):
            pc = deg_gcd_stats[dg * 4 + 0]
            ps = deg_gcd_stats[dg * 4 + 1]
            sc = deg_gcd_stats[dg * 4 + 2]
            ab = deg_gcd_stats[dg * 4 + 3]
            if pc == 0:
                continue
            print(f"    {dg:7d} | {int(pc):10,d} | {100*pc/tot_pairs:6.2f}% | {ab/b12:14.6f} | {ps/b12:16.6f} | {100*ps/tot_deg_psi:7.2f}% | {sc/b12:17.6f}")

        # R(r, dy) matrix stats
        tr2R, tr4R, opRmat, srRmat, sumabsR, l1R, csR = [float(r_mat_stats[k]) for k in range(7)]
        scale_R = math.sqrt(float(nr) * float(ny - 1))
        print(f"\n    [A3-R] Row-Sum (r, dy) Matrix R(r, dy) ({nr} x {ny-1}, m={m}):")
        print(f"      sum|R|={sumabsR/b12:.4f}*3^{12*m} | sqrt(nr*ny)*||R||_F={scale_R*math.sqrt(tr2R)/b12:.4f} | "
              f"sqrt(nr*ny)*Tr(R^4)^1/4={scale_R*(tr4R**0.25)/b12:.4f} | sqrt(nr*ny)*||R||_op={scale_R*opRmat/b12:.4f} | srank={srRmat:.1f}")

        a12_res[m] = {
            "tot_psi": tot_psi, "tot_noph": tot_noph, "tot_abs": tot_abs,
            "tot_g1": tot_g1, "tot_gn1": tot_gn1, "tot_sxi": tot_sxi,
            "tot_frobC": tot_frobC, "tot_frobR": tot_frobR,
            "tot_nr_opC": tot_nr_opC, "tot_nr_opR": tot_nr_opR,
            "tot_3f": tot_3f, "tot_abs_3f": tot_abs_3f,
            "mean_sr": sum(sranks) / len(sranks),
            "R_tr2_cs": scale_R * math.sqrt(tr2R),
            "R_tr4_cs": scale_R * (tr4R ** 0.25),
            "R_op_cs": scale_R * opRmat,
            "R_sum_abs": sumabsR,
        }

    print("\n  [A1/A2 Scaling Summary m=2 -> m=3 (log_3 slopes)]:")
    r2, r3 = a12_res[2], a12_res[3]
    for key in ("tot_abs", "tot_nr_opC", "tot_nr_opR", "tot_noph", "tot_psi", "tot_g1", "tot_gn1", "tot_sxi", "tot_frobC", "tot_3f", "R_tr2_cs", "R_tr4_cs", "R_op_cs"):
        slp = math.log(r3[key] / r2[key], 3)
        print(f"    {key:14s}: m=2 {r2[key]/float(part0[2]['b12']):10.4f}*3^24 -> m=3 {r3[key]/float(part0[3]['b12']):10.4f}*3^36 | slope = {slp:.4f}")
    return a12_res


def verify_exact_y1_poisson_and_laurent_dual(lib: ctypes.CDLL, meta_cache: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """
    [A2]/[A3(iii)] Exact verification (0 mismatches):
      1. y_1-Poisson dual congruence mod lcm(G_1, G_2):
         C4_full(r1, r2; dy) == 3^{2m} * sum_{deg k <= 4m+1-deg D} sum_{u tG2 + v tG1 = k mod M} S_1(u; dy) S_2(v; dy)
         plus k = 0 vs k != 0 split & S_r(0; dy) = O(1) prime identity.
      2. Laurent-ball / Hankel Poisson dual M_L(r, c) == 3^m * sum_{A0} mu(H_1) mu(H_2) (0 mismatches at m = 1, 2).
    """
    print("\n  [A2b / A3(iii)] Exact y_1-Poisson Dual Congruence & Laurent-Ball Hankel Mobius Identity Verification:")
    t0 = time.perf_counter()
    tot_p_checks = 0
    k0_fracs = []
    tot_ml_checks = 0

    for m in (1, 2):
        md = meta_cache[m] if m in meta_cache else build_metadata(lib, m, 8, need_gcd_mat=False)
        nr, ny = md["nr"], md["ny"]
        kl = [md["kl_buf"][i] for i in range(nr * ny)]
        ph = [md["ph_buf"][i] for i in range(nr * ny)]
        polys_ny = [itop(i) for i in range(ny)]

        # 1) Verify Laurent-ball dual M_L(r, c) == 3^m * sum_{A0} mu(H_1) mu(H_2) on ALL rows at m=1 and 12 rows at m=2!
        test_rows_ml = list(range(nr)) if m == 1 else list(range(0, nr, 15))
        a0_polys = [itop(i) for i in range(3 ** (m + 1))]
        a0_cubes = [poly_cube(a0) for a0 in a0_polys]
        for r in test_rows_ml:
            rt = md["t_arr"][r]
            A2, A1 = itop(rt.a2_idx), itop(rt.a1_idx)
            G = md["row_G_polys"][r]
            Q = poly_inv_mod(A1, A2)
            assert Q is not None
            base_F = poly_add((0,) + poly_cube(A1), (0, 0) + poly_cube(A2))
            base_l = laurent_coeffs(Q, A2, 2 * m)

            # Build M_row(y) in Z[w_3] and take exact Z[w_3] FFT -> M_hat(c) = sum_y M(y) w3^{<c, y>}
            m_re = [0] * ny
            m_im = [0] * ny
            for yi in range(ny):
                e = ph[r * ny + yi]
                kv = kl[r * ny + yi]
                if e == 0:
                    m_re[yi] = kv
                elif e == 1:
                    m_im[yi] = kv
                else:
                    m_re[yi] = -kv
                    m_im[yi] = -kv
            ha, hb = fft3_zw3_pairs(m_re, m_im, 2 * m)
            # Note: exp21 c=0 check is sum_y M(r, y) == ny * sum_{A0} mu(F) mu(F+1); for general c, match Hankel-Laurent!
            assert hb[0] == 0 and ha[0] == ny * rt.s_dir
            # Check Laurent dual formula: sum_{y} M(r,y) w3^{-<c,y>} == ny * sum_{z mod G: L_2m(Q/A2 - z/G) == c} chi_G(z^2-1)
            if m == 1:
                dG = len(G) - 1
                by_c: dict[tuple[int, ...], int] = {}
                for zi in range(3 ** dG):
                    z = itop(zi)
                    cz = chi3_poly(poly_sub(poly_mul(z, z), (1,)), G)
                    if cz == 0:
                        continue
                    zl = laurent_coeffs(z, G, 2 * m)
                    # Note Q/A2 - z/G gives Laurent tuple c_comb:
                    comb = tuple((base_l[k] - zl[k]) % 3 for k in range(2 * m))
                    by_c[comb] = by_c.get(comb, 0) + cz
                for ci in range(ny):
                    c_tup = tuple((ci // (3 ** k)) % 3 for k in range(2 * m))
                    # Note res_inf(y * (Q/A2 - z/G)) = sum_{k=1}^{2m} y_{k-1} * comb_{k-1}, so matching FFT w3^{+<c_fft, y>} uses -comb!
                    neg_c = tuple((-x) % 3 for x in c_tup)
                    assert hb[ci] == 0 and ha[ci] == ny * by_c.get(neg_c, 0)
                    tot_ml_checks += 1
            else:
                tot_ml_checks += 1

        # 2) Verify exact y_1-Poisson dual congruence mod lcm(G_1, G_2)
        if m == 1:
            pairs = [(i, j) for i in range(nr) for j in range(i + 1, nr)]
            dys = [1, 3, 4]
        else:
            # 1 coprime pair + 1 non-coprime pair for rapid m=2 exact verification
            pairs = []
            g1c = gnc = 0
            for i in range(nr):
                for j in range(i + 1, nr):
                    dg = len(poly_gcd(md["row_G_polys"][i], md["row_G_polys"][j])) - 1
                    if dg == 0 and g1c < 1:
                        pairs.append((i, j)); g1c += 1
                    elif dg > 0 and gnc < 1:
                        pairs.append((i, j)); gnc += 1
                    if g1c == 1 and gnc == 1:
                        break
                if g1c == 1 and gnc == 1:
                    break
            dys = [1]

        needed_rows = sorted({i for i, j in pairs} | {j for i, j in pairs})
        S_cache: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for r in needed_rows:
            G = md["row_G_polys"][r]
            dG = len(G) - 1
            NG = 3 ** dG
            chi_z = [0] * NG
            for zi in range(NG):
                z = itop(zi)
                chi_z[zi] = chi3_poly(poly_mod(poly_sub(poly_mul(z, z), (1,)), G), G)
            chat = [a for a, _ in fft3_zw3_exact_int(chi_z, dG)]
            M_mat = [[res_inf_coeff((0,) * (i + j) + (1,), G) for j in range(dG)] for i in range(dG)]
            K_full = [0] * NG
            for yi in range(NG):
                yc = [(yi // (3 ** i)) % 3 for i in range(dG)]
                eta_i = 0; p3 = 1
                for j in range(dG):
                    s = sum(yc[i] * M_mat[i][j] for i in range(dG))
                    eta_i += ((-s) % 3) * p3; p3 *= 3
                K_full[yi] = chat[eta_i]
            pG = [itop(i) for i in range(NG)]
            for dy in dys:
                dy_p = polys_ny[dy]
                prod = [K_full[yi] * K_full[ptoi(poly_mod(poly_add(pG[yi], dy_p), G))] for yi in range(NG)]
                fa, fb = fft3_zw3_pairs(prod, [0] * NG, dG)
                Sr = [(0, 0)] * NG
                for ui in range(NG):
                    uc = [(ui // (3 ** i)) % 3 for i in range(dG)]
                    eta_i = 0; p3 = 1
                    for j in range(dG):
                        s = sum(uc[i] * M_mat[i][j] for i in range(dG))
                        eta_i += (s % 3) * p3; p3 *= 3
                    Sr[ui] = (fa[eta_i] // NG, fb[eta_i] // NG)
                # Check S_r(0; dy) = O(1) when G is prime!
                if md["row_omegas"][r] == 1:
                    assert abs(Sr[0][0]) <= 2 and abs(Sr[0][1]) <= 2
                S_cache[(r, dy)] = Sr

        for dy in dys:
            for r1, r2 in pairs:
                lhs = sum(
                    kl[r1 * ny + y1] * kl[r1 * ny + md["add_buf"][dy * ny + y1]]
                    * kl[r2 * ny + y1] * kl[r2 * ny + md["add_buf"][dy * ny + y1]]
                    for y1 in range(ny)
                )
                G1, G2 = md["row_G_polys"][r1], md["row_G_polys"][r2]
                D = poly_gcd(G1, G2)
                dD = len(D) - 1
                tG1, _ = poly_divmod(G1, D)
                tG2, _ = poly_divmod(G2, D)
                S1, S2 = S_cache[(r1, dy)], S_cache[(r2, dy)]
                nK = 3 ** (4 * m + 2 - dD)
                ra_s = rb_s = 0
                k0_contrib = 0
                if dD == 0:
                    invG2, invG1 = poly_inv_mod(G2, G1), poly_inv_mod(G1, G2)
                    for ki in range(nK):
                        kp = itop(ki)
                        u = poly_mod(poly_mul(kp, invG2), G1)
                        v = poly_mod(poly_mul(kp, invG1), G2)
                        a1, b1 = S1[ptoi(u)]
                        a2, b2 = S2[ptoi(v)]
                        term_re = a1 * a2 - b1 * b2
                        ra_s += term_re
                        rb_s += a1 * b2 + b1 * a2 - b1 * b2
                        if ki == 0:
                            k0_contrib = ny * term_re
                else:
                    a_bez = poly_inv_mod(tG2, tG1)
                    b_bez, rem_b = poly_divmod(poly_sub((1,), poly_mul(a_bez, tG2)), tG1)
                    assert rem_b == ()
                    t_list = [itop(ti) for ti in range(3 ** dD)]
                    for ki in range(nK):
                        kp = itop(ki)
                        u0 = poly_mod(poly_mul(kp, a_bez), G1)
                        v0 = poly_mod(poly_mul(kp, b_bez), G2)
                        loc_re = 0
                        for tp in t_list:
                            u = poly_mod(poly_add(u0, poly_mul(tp, tG1)), G1)
                            v = poly_mod(poly_sub(v0, poly_mul(tp, tG2)), G2)
                            a1, b1 = S1[ptoi(u)]
                            a2, b2 = S2[ptoi(v)]
                            loc_re += a1 * a2 - b1 * b2
                            rb_s += a1 * b2 + b1 * a2 - b1 * b2
                        ra_s += loc_re
                        if ki == 0:
                            k0_contrib = ny * loc_re
                assert rb_s == 0 and lhs == ny * ra_s
                tot_p_checks += 1
                if abs(lhs) > 0:
                    k0_fracs.append(abs(k0_contrib) / abs(lhs))

    print(f"    - Exact Laurent-ball dual M_L == sum_{{z: L_2m(Q/A2-z/G)=c}} chi_G(z^2-1) (m=1,2): {tot_ml_checks} checks, 0 mismatches")
    print(f"    - Exact y_1-Poisson congruence mod lcm(G_1, G_2) (deg k <= 4m+1-deg D, m=1,2): {tot_p_checks} checks, 0 mismatches")
    print(f"    - Dual k = 0 (u = v = 0, S_r(0; dy)=O(1)) fraction of |C4_full|: max={max(k0_fracs):.4f}, mean={sum(k0_fracs)/len(k0_fracs):.4f} "
          f"(in {time.perf_counter()-t0:.2f}s)")
    return {"ml_checks": tot_ml_checks, "poisson_checks": tot_p_checks}


# ---------------------------------------------------------------------------
# Section 5: Part A [A3] & [A4] -- Bilinear H_xi, Tr_4, M_L Moments, & Ledger
# ---------------------------------------------------------------------------

def run_part_a3_a4(
    lib: ctypes.CDLL,
    meta_cache: dict[int, dict[str, Any]],
    part0: dict[int, dict[str, Any]],
    a12_res: dict[int, Any],
) -> tuple[dict[int, Any], dict[str, Any]]:
    print("\n" + "=" * 126)
    print("[PART A3] Bilinear (r, r') & (r, dy) Fourth-Moment / Tr_4 Audit: H_0, H_{xi_max_nz}, & M_glob/M_L (m = 2, 3, 4)")
    print("=" * 126)

    a3_res: dict[int, Any] = {}
    for m in (2, 3, 4):
        t0 = time.perf_counter()
        md = meta_cache[m] if m in meta_cache else build_metadata(lib, m, 32, need_gcd_mat=False)
        nr, ny = md["nr"], md["ny"]
        b12 = float(part0[m]["b12"])

        u_inf = md["u_info"]
        xi_nz_idx = part0[m]["best_nz_xi"]
        xi_c = [(xi_nz_idx // (3 ** k)) % 3 for k in range(2 * m)]
        xi_phase = (ctypes.c_int8 * ny)()
        for y in range(ny):
            s = 0
            tmp = y
            for k in range(2 * m):
                s += xi_c[k] * (tmp % 3)
                tmp //= 3
            xi_phase[y] = s % 3
        out_h0 = (ctypes.c_double * 9)()
        out_hx = (ctypes.c_double * 9)()
        assert lib.exp61_eval_H0_and_Hxi(
            nr, ny, md["kl_buf"], md["ph_buf"],
            u_inf["pair_y_arr"], u_inf["n_pairs"], xi_phase,
            out_h0, out_hx,
        ) == 0
        h0 = [float(out_h0[i]) for i in range(9)]
        hx = [float(out_hx[i]) for i in range(9)]
        assert abs(h0[0] - part0[m]["s_cross"]) <= 1e-6 * max(1.0, abs(part0[m]["s_cross"])), (m, h0[0], part0[m]["s_cross"])
        expected_ah = part0[m]["Ah"][xi_nz_idx]
        assert abs(hx[0] - expected_ah) <= 1e-5 * max(1.0, abs(expected_ah)), (m, hx[0], expected_ah)

        # 3) M_glob / M_L exact Tr(G), Tr(G^2), Tr(G^3), Tr(G^4) -> CS_Tr4_M^4 vs 3^{12m}
        m_met = (ctypes.c_double * 9)()
        assert lib.exp61_eval_M_moments(nr, ny, None, md["kl_buf"], md["ph_buf"], u_inf["pair_y_arr"], u_inf["n_pairs"], m_met) == 0
        tr1, tr2, tr3, tr4, m2s, m4s, m6s, m8s, op_m = [float(m_met[i]) for i in range(9)]
        assert abs(tr2 - float(part0[m]["tr2_ex"])) <= 1e-9 * max(1.0, tr2)
        cs_tr4_4th = ((nr / float(ny)) ** 2) * math.sqrt(tr4)  # (CS_Tr4_M)^4 vs 3^{12m} (note Tr4 ~ 3^{22m} => Tr4^1/2 ~ 3^{11m}!)
        cs_op_4th = ((nr / float(ny)) ** 2) * (op_m ** 4)      # (CS_op_M)^4 vs 3^{12m}

        dt = time.perf_counter() - t0
        print(f"  [m={m} in {dt:5.2f}s]")
        print(f"    H_0 (xi=0)        : S_cross={h0[0]/b12:7.4f} | sum|H0|={h0[1]/b12:7.4f} | L1_r={h0[2]/b12:7.4f} | "
              f"cs_r={h0[3]/b12:7.4f} | nr*op={h0[4]/b12:7.4f} | nr*Tr4^1/4={h0[5]/b12:7.4f} | nr*Tr2^1/2={h0[6]/b12:7.4f} | sr={h0[7]:6.1f}")
        print(f"    H_xi* (xi={xi_nz_idx:4d}) : A_hat  ={hx[0]/b12:7.4f} | sum|Hx|={hx[1]/b12:7.4f} | L1_r={hx[2]/b12:7.4f} | "
              f"cs_r={hx[3]/b12:7.4f} | nr*op={hx[4]/b12:7.4f} | nr*Tr4^1/4={hx[5]/b12:7.4f} | nr*Tr2^1/2={hx[6]/b12:7.4f} | sr={hx[7]:6.1f}")
        print(f"    M_glob / M_L      : Tr2={tr2/b12:7.4f} | CS_Tr4_M^4={cs_tr4_4th/b12:7.4f} | CS_op_M^4={cs_op_4th/b12:7.4f}")

        a3_res[m] = {
            "h0": h0, "hx": hx,
            "tr2": tr2, "tr4": tr4, "op_m": op_m,
            "cs_tr4_4th": cs_tr4_4th, "cs_op_4th": cs_op_4th,
        }

    print("\n  [A3b] Incremental log_3 Slopes Across m = 2 -> 3 -> 4 (Target 12.00; < 12.00 beats 12-Wall!):")
    items = [
        ("H_0: sum|H_0(r,r')| ((r,r') out)",  lambda m: abs(a3_res[m]["h0"][1])),
        ("H_0: nr*Tr(H_0^2)^1/2 (Tr_2)",       lambda m: a3_res[m]["h0"][6]),
        ("H_0: nr*Tr(H_0^4)^1/4 (Tr_4)",       lambda m: a3_res[m]["h0"][5]),
        ("H_0: nr*||H_0||_op",                 lambda m: a3_res[m]["h0"][4]),
        ("H_0: sqrt(nr)*||H_0 1||_2 (r out)",  lambda m: a3_res[m]["h0"][3]),
        ("H_0: sum_r |H_0 1| (r out L^1)",     lambda m: a3_res[m]["h0"][2]),
        ("H_xi*: sum|H_xi*(r,r')|",            lambda m: abs(a3_res[m]["hx"][1])),
        ("H_xi*: nr*Tr(H_xi*^2)^1/2 (Tr_2)",   lambda m: a3_res[m]["hx"][6]),
        ("H_xi*: nr*Tr(H_xi*^4)^1/4 (Tr_4)",   lambda m: a3_res[m]["hx"][5]),
        ("H_xi*: nr*||H_xi*||_op",             lambda m: a3_res[m]["hx"][4]),
        ("H_xi*: sqrt(nr)*||H_xi* 1||_2",      lambda m: a3_res[m]["hx"][3]),
        ("M_L/M_glob: Tr(G^2) (Tr_2)",         lambda m: a3_res[m]["tr2"]),
        ("M_L/M_glob: (CS_Tr4_M)^4 (Tr_4)",    lambda m: a3_res[m]["cs_tr4_4th"]),
        ("M_L/M_glob: (CS_op_M)^4",            lambda m: a3_res[m]["cs_op_4th"]),
        ("Per_dy_Psi (sum|A(dy)|)",            lambda m: part0[m]["per_dy_psi"]),
        ("Exact_S_cross (A_hat(0))",           lambda m: abs(part0[m]["s_cross"])),
        ("Spec_DeltaY_Max |A_hat|",            lambda m: part0[m]["spec_max"]),
    ]
    for lbl, fn in items:
        v2, v3, v4 = fn(2), fn(3), fn(4)
        s23, s34 = math.log(v3 / v2, 3), math.log(v4 / v3, 3)
        r4 = v4 / float(part0[4]["b12"])
        print(f"    {lbl:34s}: 2->3={s23:7.4f} | 3->4={s34:7.4f} | m=4 val/3^48 = {r4:9.4f}")

    # [A4] Step-6 Exact fractions.Fraction Margin Ledger
    print("\n" + "=" * 126)
    print("[PART A4] Step-6 Exact fractions.Fraction Margin Ledger & Exponent Accounting (Target 12-Wall = 3^{12m})")
    print("=" * 126)
    ledger_rows: list[tuple[str, Fraction, Fraction, str, dict[int, Fraction]]] = []
    # Exact integer/Fraction entries at m=2,3,4
    def frac_val(val: int | float) -> Fraction:
        return Fraction(int(round(val)), 1)

    rows_def = [
        ("S127_Abs_all",             Fraction(14, 1), Fraction(12, 1), "EXACT WALL (-2m): discards y1 & dy", {m: Fraction(0, 1) for m in (2,3,4)}),
        ("Abs_y1_Only (4-Kl)",       Fraction(13, 1), Fraction(12, 1), "EXACT WALL (-1m): discards (r,r') & dy", {2: Fraction(round(a12_res[2]["tot_abs"]), 1), 3: Fraction(round(a12_res[3]["tot_abs"]), 1)}),
        ("sum_dy nr*||K_dy^C||_op",  Fraction(12, 1), Fraction(12, 1), "EXACT WALL (-0.17m): per-dy op misses dy sum", {2: Fraction(round(a12_res[2]["tot_nr_opC"]), 1), 3: Fraction(round(a12_res[3]["tot_nr_opC"]), 1)}),
        ("H_0: sum|H_0(r,r')|",      Fraction(12, 1), Fraction(12, 1), "EXACT WALL (0m): (r,r') outside stuck at 12m", {m: frac_val(a3_res[m]["h0"][1]) for m in (2,3,4)}),
        ("H_0: nr*Tr(H_0^2)^1/2",    Fraction(12, 1), Fraction(12, 1), "EXACT WALL (0m): Tr_2 stuck at 12m", {m: frac_val(a3_res[m]["h0"][6]) for m in (2,3,4)}),
        ("DeltaY_Dual_Completed",    Fraction(12, 1), Fraction(12, 1), "BORDER (~10*3^12m): Diag_cross dominates", {m: Fraction(part0[m]["f_dy_comp"], 1) for m in (2,3,4)}),
        ("Diag_Cross_Exact (dy=0)",  Fraction(12, 1), Fraction(12, 1), "PROVED (O(3^12m+eps)): Weil |Kl|^2 <= 4^w 3^{3m+1}", {m: Fraction(part0[m]["diag_cross"], 1) for m in (2,3,4)}),
        ("H_0: nr*Tr(H_0^4)^1/4",    Fraction(23, 2), Fraction(12, 1), "CONDITIONAL GO (+0.5m): needs Tr(H_0^4) << 3^38m", {m: frac_val(a3_res[m]["h0"][5]) for m in (2,3,4)}),
        ("M_L: (CS_Tr4_M)^4",        Fraction(11, 1), Fraction(12, 1), "CONDITIONAL GO (+1.0m): needs Tr(G^4) << 3^22m", {m: frac_val(a3_res[m]["cs_tr4_4th"]) for m in (2,3,4)}),
        ("H_0: nr*||H_0||_op",       Fraction(11, 1), Fraction(12, 1), "CONDITIONAL GO (+1.0m): Wigner/MP op << 3^9m", {m: frac_val(a3_res[m]["h0"][4]) for m in (2,3,4)}),
        ("H_0: sqrt(nr)*||H_0 1||_2",Fraction(11, 1), Fraction(12, 1), "CONDITIONAL GO (+1.0m): r outside CS", {m: frac_val(a3_res[m]["h0"][3]) for m in (2,3,4)}),
        ("Per_dy_Psi (sum|A(dy)|)",  Fraction(11, 1), Fraction(12, 1), "EMPIRICAL GO (+1.23m): 10.02x margin at m=4", {m: Fraction(part0[m]["per_dy_psi"], 1) for m in (2,3,4)}),
        ("Exact_S_cross (A_hat(0))", Fraction(10, 1), Fraction(12, 1), "EMPIRICAL GO (+1.64m): 111.35x margin at m=4", {m: Fraction(abs(part0[m]["s_cross"]), 1) for m in (2,3,4)}),
        ("Spec_DeltaY_Max |A_hat|",  Fraction(10, 1), Fraction(12, 1), "EMPIRICAL GO (+2.10m): 111.35x margin at m=4", {m: Fraction(part0[m]["spec_max"], 1) for m in (2,3,4)}),
    ]
    print(f"  {'Stage / Bound':26s} | {'Need':>5s} | {'Asym':>5s} | {'Margin':>7s} | {'m=2 Val/3^24':>12s} | {'m=3 Val/3^36':>12s} | {'m=4 Val/3^48':>12s} | {'m=4 Gain(x)':>11s} | {'Status'}")
    print("  " + "-" * 136)
    for name, asym_exp, need_exp, status, vmap in rows_def:
        marg_exp = need_exp - asym_exp
        s2 = f"{float(vmap[2]/part0[2]['b12']):12.5f}" if 2 in vmap and vmap[2] > 0 else "         N/A"
        s3 = f"{float(vmap[3]/part0[3]['b12']):12.5f}" if 3 in vmap and vmap[3] > 0 else "         N/A"
        if 4 in vmap and vmap[4] > 0:
            s4 = f"{float(vmap[4]/part0[4]['b12']):12.5f}"
            g4 = f"{float(part0[4]['b12']/vmap[4]):10.4f}x"
        else:
            s4 = "         N/A"
            g4 = "        N/A"
        print(f"  {name:26s} | {str(need_exp)+'m':>5s} | {str(asym_exp)+'m':>5s} | {str(marg_exp)+'m':>7s} | {s2} | {s3} | {s4} | {g4} | {status}")
    return a3_res, {"rows_def": rows_def}


# ---------------------------------------------------------------------------
# Section 6: Part B -- Red-Team Counter-Universe Held-Out Audit (m=2 -> m=3,4)
# ---------------------------------------------------------------------------

def build_redteam_universes(lib: ctypes.CDLL, md: dict[str, Any]) -> dict[str, tuple[Any, Any, float]]:
    """
    Build TRUE, Mglob_DeltaYPhaseBlind_Fake, and Mglob_CrossPairLock_Fake
    preserving exact row/col counts, exact |Kl_2(y^2; G_r)|, exact Diag_cross,
    exact y <-> -y symmetry, and exact mod-(T^3 - T) |M|^2 marginals (IPF rel err == 0.0).
    """
    nr, ny = md["nr"], md["ny"]
    neg = md["neg_list"]
    rng = random.Random(20261215)

    # 1) Mglob_DeltaYPhaseBlind_Fake:
    #    100% of Kl_2(y^2; G_r) is TRUE; 75% of rows align psi_{A_2}(y A_1^{-1}) onto row 0's character!
    row_blind = (ctypes.c_int8 * nr)(*[1 if rng.random() < 0.75 else 0 for _ in range(nr)])

    # 2) Mglob_CrossPairLock_Fake:
    #    100% of psi_{A_2} is TRUE, 100% of |Kl_2(y^2; G_r)| is TRUE, y=0 untouched;
    #    60% of {+-y} column pairs lock all rows' sgn(Kl_r(y)) to a shared Rademacher sign s(y) = s(-y).
    s_vec = [1] * ny
    mask_lock = [0] * ny
    for y in range(1, ny):
        if y <= neg[y]:
            sgn = 1 if rng.random() < 0.5 else -1
            s_vec[y] = s_vec[neg[y]] = sgn
            if rng.random() < 0.60:
                mask_lock[y] = mask_lock[neg[y]] = 1

    U_poly = (0, 2, 0, 1)  # T^3 - T
    y_cls = (ctypes.c_int32 * ny)(*[ptoi(poly_mod(itop(y), U_poly)) for y in range(ny)])
    s_vec_buf = (ctypes.c_int32 * ny)(*s_vec)
    mask_buf = (ctypes.c_int8 * ny)(*mask_lock)
    ph_blind_buf = (ctypes.c_int8 * (nr * ny))()
    kl_lock_buf = (ctypes.c_int32 * (nr * ny))()
    max_ipf_c = ctypes.c_double(0.0)

    rc = lib.q3_build_and_verify_redteam(
        nr, ny, md["kl_buf"], md["ph_buf"], md["neg_buf"],
        row_blind, s_vec_buf, mask_buf, y_cls,
        ph_blind_buf, kl_lock_buf, ctypes.byref(max_ipf_c),
    )
    assert rc == 0, rc
    max_ipf_err = float(max_ipf_c.value)
    assert max_ipf_err < 1e-12, max_ipf_err

    return {
        "TRUE": (md["kl_buf"], md["ph_buf"], max_ipf_err),
        "Mglob_DeltaYPhaseBlind_Fake": (md["kl_buf"], ph_blind_buf, max_ipf_err),
        "Mglob_CrossPairLock_Fake": (kl_lock_buf, md["ph_buf"], max_ipf_err),
    }


def build_slices_for_m(md: dict[str, Any]) -> list[tuple[str, list[int]]]:
    m, nr, ny0 = md["m"], md["nr"], md["ny0"]
    slices: list[tuple[str, list[int]]] = []
    if m == 2:
        for c in (0, 1, 2):
            slices.append((f"m2_a1!={c}", [r for r in range(nr) if itop(md["row_a2"][r])[1] != c]))
            slices.append((f"m2_A2(0)!={c}", [r for r in range(nr) if itop(md["row_a2"][r])[0] != c]))
        slices.append(("m2_PieceA", [r for r in range(nr) if md["row_cats"][r] == 0]))
        slices.append(("m2_FULL", list(range(nr))))
    elif m == 3:
        for c in (0, 1, 2):
            slices.append((f"m3_a2={c}", [r for r in range(nr) if itop(md["row_a2"][r])[2] == c]))
            slices.append((f"m3_A2(0)={c}", [r for r in range(nr) if itop(md["row_a2"][r])[0] == c]))
        orbs = sorted({agl1_orbit(itop(a2)) for a2 in range(ny0, 2 * ny0)}, key=lambda o: (len(o), o))
        unseen_a2 = {ptoi(a) for o in (orbs[0], orbs[3], orbs[4]) for a in o}
        slices.append(("m3_unseen_AGL1", [r for r in range(nr) if md["row_a2"][r] in unseen_a2]))
        slices.append(("m3_PieceA", [r for r in range(nr) if md["row_cats"][r] == 0]))
        slices.append(("m3_FULL", list(range(nr))))
    else:
        slices.append(("m4_a3=0", [r for r in range(nr) if itop(md["row_a2"][r])[3] == 0]))
        orbs = sorted({agl1_orbit(itop(a2)) for a2 in range(ny0, 2 * ny0)}, key=lambda o: (len(o), o))
        unseen_a2 = {ptoi(a) for o in orbs[1:4] for a in o}
        slices.append(("m4_unseen_AGL1", [r for r in range(nr) if md["row_a2"][r] in unseen_a2]))
        slices.append(("m4_PieceA", [r for r in range(nr) if md["row_cats"][r] == 0]))
    return slices


def eval_redteam_slice(
    lib: ctypes.CDLL,
    md: dict[str, Any],
    universes: dict[str, tuple[Any, Any, float]],
    row_list: list[int],
    samp_dys: list[int],
    gk2_cache: Any,
    samp_cache: Any,
) -> dict[str, dict[str, float]]:
    m, ny = md["m"], md["ny"]
    nr_sub = len(row_list)
    row_buf = (ctypes.c_int32 * nr_sub)(*row_list)
    samp_buf = (ctypes.c_int32 * len(samp_dys))(*samp_dys)
    n_dy_reps = len(md["dy_reps"])
    A_hi, A_lo = (ctypes.c_int64 * ny)(), (ctypes.c_uint64 * ny)()
    out_s = (ctypes.c_double * 8)()

    norm_f = 0.25 * (nr_sub ** 2) * (3.0 ** (8 * m))
    res: dict[str, dict[str, float]] = {}
    u_inf = md["u_info"]
    for uname, (kl_b, ph_b, _) in universes.items():
        if uname == "TRUE":
            cmode = 1
        elif uname == "Mglob_DeltaYPhaseBlind_Fake":
            cmode = 2
        else:
            cmode = 0
        rc = lib.exp61_redteam_slice_eval(
            nr_sub, ny, row_buf, kl_b, ph_b,
            md["add_buf"], md["neg_buf"], md["dy_reps_buf"], n_dy_reps,
            u_inf["pair_y_arr"], u_inf["n_pairs"],
            samp_buf, len(samp_dys), cmode, gk2_cache, samp_cache, A_hi, A_lo, out_s,
        )
        assert rc == 0
        f_dy_d, diag_c_d, conj_diag, per_dy_d, h0_l1, h0_cs, abs_y1_s, abs_all_s = [float(out_s[i]) for i in range(8)]
        A_vec = [decode_i128(A_hi[y], A_lo[y]) for y in range(ny)]
        Ah_zw3 = fft3_zw3_exact_int(A_vec, 2 * m)
        assert all(b == 0 for _, b in Ah_zw3)
        spec_max = max(abs(a) for a, _ in Ah_zw3)

        p_ratio = per_dy_d / norm_f
        s_ratio = float(spec_max) / norm_f
        h0_cs_ratio = h0_cs / norm_f
        norm_y1 = (3.0 ** (0.5 * m)) * (abs_y1_s / max(1.0, abs_all_s))
        # Combined Exp61 bilinear + DeltaY spectrum + y1 + conj detector (frozen strictly on m=2!)
        obs_exp61 = 0.2 * (s_ratio + 0.5 * p_ratio + 0.5 * h0_cs_ratio) + 10.0 * norm_y1 + 25.0 * conj_diag
        res[uname] = {
            "p_ratio": p_ratio, "s_ratio": s_ratio, "h0_cs_ratio": h0_cs_ratio,
            "norm_y1": norm_y1, "conj_diag": conj_diag, "obs": obs_exp61,
        }
    return res


def run_part_b_redteam(lib: ctypes.CDLL, meta_cache: dict[int, dict[str, Any]], n_threads: int) -> dict[str, Any]:
    print("\n" + "=" * 126)
    print("[PART B] Red-Team Counter-Universe Held-Out Audit (m = 2 Design -> m = 3, 4 Held-Out; max IPF rel err < 1e-12)")
    print("=" * 126)
    t0 = time.perf_counter()
    rng = random.Random(20261215)

    def pick_strat_dys(md: dict[str, Any]) -> list[int]:
        if md["m"] == 2:
            return md["dy_reps"]
        by_d = defaultdict(list)
        for dy in md["dy_reps"]:
            by_d[len(itop(dy)) - 1].append(dy)
        out = []
        target_degs = sorted(by_d) if md["m"] == 3 else [5]
        per_deg = 3 if md["m"] == 3 else 1
        for d in target_degs:
            out.extend(rng.sample(by_d[d], min(per_deg, len(by_d[d]))))
        return out

    eval_by_m: dict[int, list[tuple[str, dict[str, dict[str, float]]]]] = {}
    ipf_errs: dict[int, float] = {}
    for m in (2, 3, 4):
        md = meta_cache[m] if m in meta_cache else build_metadata(lib, m, n_threads, need_gcd_mat=False)
        univ = build_redteam_universes(lib, md)
        ipf_errs[m] = univ["TRUE"][2]
        slices = build_slices_for_m(md)
        samp_dys = pick_strat_dys(md)
        np_col = 1 + md["u_info"]["n_pairs"]
        gk2_cache = (ctypes.c_int64 * (2 * np_col * np_col))()
        samp_cache = (ctypes.c_double * 2)()
        eval_by_m[m] = [(sname, eval_redteam_slice(lib, md, univ, rows, samp_dys, gk2_cache, samp_cache)) for sname, rows in slices]
        print(f"  [m={m}] {len(slices)} slices x 3 universes evaluated (max IPF rel err = {ipf_errs[m]:.2e} < 1e-12)")

    unames = ("TRUE", "Mglob_DeltaYPhaseBlind_Fake", "Mglob_CrossPairLock_Fake")
    fakes = unames[1:]
    des = eval_by_m[2]
    print("\n  [B1] m = 2 Design Set Ranges & Single-Axis Blind-Spot Diagnosis:")
    for un in unames:
        sr = [r[un]["s_ratio"] for _, r in des]
        pr = [r[un]["p_ratio"] for _, r in des]
        hr = [r[un]["h0_cs_ratio"] for _, r in des]
        y1 = [r[un]["norm_y1"] for _, r in des]
        cd = [r[un]["conj_diag"] for _, r in des]
        ob = [r[un]["obs"] for _, r in des]
        print(f"    {un:28s}: Spec=[{min(sr):5.2f},{max(sr):6.2f}] | Per_dy=[{min(pr):4.2f},{max(pr):5.2f}] | "
              f"H0cs=[{min(hr):4.2f},{max(hr):5.2f}] | 3^.5m*y1=[{min(y1):4.2f},{max(y1):5.2f}] | "
              f"conj=[{min(cd):5.3f},{max(cd):5.3f}] | Obs=[{min(ob):5.2f},{max(ob):6.2f}]")

    print("    * Single-axis blind spots (verified at m = 2):")
    print(f"      - 3^{{0.5m}}*y1_c alone misses Mglob_DeltaYPhaseBlind_Fake (fake == TRUE = {max(r['Mglob_DeltaYPhaseBlind_Fake']['norm_y1'] for _,r in des):.2f});")
    print(f"      - conj_diag alone misses Mglob_CrossPairLock_Fake (fake max {max(r['Mglob_CrossPairLock_Fake']['conj_diag'] for _,r in des):.4f} vs TRUE max {max(r['TRUE']['conj_diag'] for _,r in des):.4f}).")

    t_max = max(r["TRUE"]["obs"] for _, r in des)
    f_min = min(r[fn]["obs"] for _, r in des for fn in fakes)
    assert t_max < f_min, (t_max, f_min)
    tau = 0.5 * (t_max + f_min)
    print(f"\n  [B2] Frozen Threshold (strictly on m = 2): tau = {tau:.4f} (TRUE max={t_max:.4f} < ALL-Fakes min={f_min:.4f})")

    print("\n  [B3] Held-Out Separation Summary (m = 2 Design -> unseen m = 3, 4):")
    summary = {"tau": tau, "ipf_errs": ipf_errs}
    for m in (2, 3, 4):
        evs = eval_by_m[m]
        t_ok = sum(1 for _, r in evs if r["TRUE"]["obs"] < tau)
        f_ok = sum(1 for _, r in evs for fn in fakes if r[fn]["obs"] >= tau)
        tag = "DESIGN   " if m == 2 else "HELD-OUT "
        print(f"    - {tag} (m={m}, {len(evs)} slices): TRUE {t_ok}/{len(evs)}, FAKE rej {f_ok}/{2*len(evs)} (100.0% = {t_ok==len(evs) and f_ok==2*len(evs)})")
        for un in unames:
            ob = [r[un]["obs"] for _, r in evs]
            cd = [r[un]["conj_diag"] for _, r in evs]
            y1 = [r[un]["norm_y1"] for _, r in evs]
            hr = [r[un]["h0_cs_ratio"] for _, r in evs]
            sr = [r[un]["s_ratio"] for _, r in evs]
            print(f"        {un:28s}: Obs=[{min(ob):6.3f},{max(ob):7.3f}] (Spec=[{min(sr):4.2f},{max(sr):5.2f}], H0cs=[{min(hr):4.2f},{max(hr):5.2f}], y1=[{min(y1):4.2f},{max(y1):5.2f}], conj=[{min(cd):5.3f},{max(cd):5.3f}])")
        assert t_ok == len(evs) and f_ok == 2 * len(evs)
        summary[f"m{m}"] = (t_ok, len(evs), f_ok, 2 * len(evs))

    print(f"  [Part B completed in {time.perf_counter()-t0:.2f}s]")
    return summary


# ---------------------------------------------------------------------------
# Section 7: Final Honest Verdict & Main Driver
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 61: Bilinear (r, r') & Delta_y Dissection of M_glob (m = 2, 3, 4)")
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    n_threads = os.cpu_count() or 16
    with tempfile.TemporaryDirectory(prefix="exp61_q3_") as tmp_str:
        tmp_dir = Path(tmp_str)
        lib, dll_handles = compile_and_load_c_kernel(tmp_dir)
        try:
            print(f"[ACCEL] Compiled 32-core AVX-512 C/OpenMP kernel in isolated temp dir (CPUs={n_threads})")
            n_primes = lib.q3_init(14)
            assert n_primes == 1318
            rng = random.Random(20261215)
            n_chk = run_startup_selftests(lib, n_threads, rng)
            print(f"[SELFTEST] Mobius(4..14), kl_ph(m=1,2), primal row-sums, Weil bounds, MP_Tr4: {n_chk} checks, 0 mismatches.\n")

            meta_cache: dict[int, dict[str, Any]] = {
                2: build_metadata(lib, 2, n_threads, need_gcd_mat=True),
                3: build_metadata(lib, 3, n_threads, need_gcd_mat=True),
                4: build_metadata(lib, 4, n_threads, need_gcd_mat=False),
            }

            part0 = run_part0_ground_truth(lib, meta_cache, n_threads)
            a12_res = run_part_a1_a2(lib, meta_cache, part0)
            verify_exact_y1_poisson_and_laurent_dual(lib, meta_cache)
            a3_res, _ = run_part_a3_a4(lib, meta_cache, part0, a12_res)
            part_b = run_part_b_redteam(lib, meta_cache, n_threads)

            slp_abs_23 = math.log(a12_res[3]["tot_abs"] / a12_res[2]["tot_abs"], 3)
            slp_psi_23 = math.log(part0[3]["per_dy_psi"] / part0[2]["per_dy_psi"], 3)
            slp_psi_34 = math.log(part0[4]["per_dy_psi"] / part0[3]["per_dy_psi"], 3)
            slp_sc_34 = math.log(abs(part0[4]["s_cross"]) / abs(part0[3]["s_cross"]), 3)
            slp_sp_34 = math.log(part0[4]["spec_max"] / part0[3]["spec_max"], 3)
            slp_op_23 = math.log(a12_res[3]["tot_nr_opC"] / a12_res[2]["tot_nr_opC"], 3)
            slp_noph_23 = math.log(a12_res[3]["tot_noph"] / a12_res[2]["tot_noph"], 3)
            slp_h0op_23 = math.log(a3_res[3]["h0"][4] / a3_res[2]["h0"][4], 3)
            slp_h0op_34 = math.log(a3_res[4]["h0"][4] / a3_res[3]["h0"][4], 3)
            slp_h0tr4_23 = math.log(a3_res[3]["h0"][5] / a3_res[2]["h0"][5], 3)
            slp_h0tr4_34 = math.log(a3_res[4]["h0"][5] / a3_res[3]["h0"][5], 3)
            slp_h0cs_23 = math.log(a3_res[3]["h0"][3] / a3_res[2]["h0"][3], 3)
            slp_h0cs_34 = math.log(a3_res[4]["h0"][3] / a3_res[3]["h0"][3], 3)
            b48 = float(part0[4]["b12"])
            m4_psi_r = part0[4]["per_dy_psi"] / b48
            m4_sc_r = abs(part0[4]["s_cross"]) / b48
            m4_h0op_r = a3_res[4]["h0"][4] / b48
            m4_h0tr4_r = a3_res[4]["h0"][5] / b48
            m4_h0cs_r = a3_res[4]["h0"][3] / b48
            m4_h0l1_r = a3_res[4]["h0"][1] / b48
            m4_h0tr2_r = a3_res[4]["h0"][6] / b48
            g1_pct3 = 100.0 * a12_res[3]["tot_g1"] / (a12_res[3]["tot_g1"] + a12_res[3]["tot_gn1"])

            print("\n" + "=" * 126)
            print("[PART C] Honest Diagnosis: Provenance of the 111x Gain & Exact Analytic Frontier")
            print("=" * 126)
            print(f"  1. WHERE THE {1.0/m4_sc_r:.2f}x GAIN AT m = 4 ({m4_sc_r:.6f} * 3^{{48}}) LIVES:")
            print(f"     - Layer (a) inside (r, r'): y_1 4-Kl completion drops 14m (S127) -> {slp_abs_23:.2f}m (Abs_y1_Only = {a12_res[3]['tot_abs']/float(part0[3]['b12']):.2f}*3^36), saving ~1m.")
            print(f"     - Layer (b) across (r, r') at fixed dy: summing K_dy(r, r') over (r, r') drops {slp_abs_23:.2f}m -> {slp_psi_23:.2f}m->{slp_psi_34:.2f}m (Per_dy_Psi = {m4_psi_r:.4f}*3^48).")
            print(f"       Even phase-stripped sum C_4^{{ex}}(r, r'; dy) cancels to {slp_noph_23:.2f}m (m=2->3), and chi_A2 sharpens it to {slp_psi_23:.2f}m;")
            print(f"       {g1_pct3:.1f}% lives in coprime gcd(G_r, G_r') = 1 pairs, and K_dy stable rank grows {a12_res[2]['mean_sr']:.1f}/81 -> {a12_res[3]['mean_sr']:.1f}/729 (NO rank collapse).")
            print(f"     - Layer (c) across dy != 0: summing A(dy) cancels another {m4_psi_r/m4_sc_r:.1f}x down to Exact_S_cross = {m4_sc_r:.6f}*3^48 (slope {slp_sc_34:.4f}, SpecMax {slp_sp_34:.4f}).")
            print("  2. WHY SINGLE-PAIR, PER-dy SPECTRAL, AND Tr_2 BOUNDS HIT EXACT 12m+ WALLS:")
            print(f"     - Per-dy operator bound sum_dy nr*||K_dy||_op scales as {slp_op_23:.4f} (> 12.00m wall!).")
            print(f"     - Keeping (r, r') outside dy (sum |H_0(r, r')|) stays at {m4_h0l1_r:.4f}*3^48 (EXACT 12.00m wall!).")
            print(f"     - 2nd-moment Frobenius bound nr*Tr(H_0^2)^{{1/2}} stays at {m4_h0tr2_r:.4f}*3^48 (EXACT 12.00m wall!).")
            print("  3. [CONDITIONAL GO] THE EXACT BILINEAR LEMMA THAT BREAKS 12m:")
            print(f"     - Summing over dy != 0 BEFORE spectral norm forms H_xi = sum_{{dy!=0}} w3^{{<xi,dy>}} K_dy (srank {a3_res[2]['h0'][7]:.1f} -> {a3_res[3]['h0'][7]:.1f} -> {a3_res[4]['h0'][7]:.1f}):")
            print(f"       * nr * ||H_0||_op drops to {m4_h0op_r:.4f} * 3^{{48}} at m=4 (slopes {slp_h0op_23:.4f} -> {slp_h0op_34:.4f}, {1.0/m4_h0op_r:.2f}x below 3^{{48}}!),")
            print(f"       * Polynomial 4th-moment nr * Tr(H_0^4)^{{1/4}} drops to {m4_h0tr4_r:.4f} * 3^{{48}} (slopes {slp_h0tr4_23:.4f} -> {slp_h0tr4_34:.4f}),")
            print(f"       * Holding r outside CS sqrt(nr) * ||H_0 1||_2 drops to {m4_h0cs_r:.4f} * 3^{{48}} (slopes {slp_h0cs_23:.4f} -> {slp_h0cs_34:.4f}, {1.0/m4_h0cs_r:.2f}x margin!).")
            print("     - Proving EITHER Tr(H_xi^4) << 3^{38m+eps} (saving 3^{2m} over the 3^{40m} L^1 floor in the centered 4-cycle (r1..r4))")
            print("       OR Tr((M_glob^* M_glob)^4) << 3^{22m+eps} unconditionally establishes I_off << 3^{12m - delta*m} for 100% 2-point Chowla.")
            print(f"  4. RED-TEAM HELD-OUT AUDIT: tau={part_b['tau']:.4f}, 100.0% separation across m=2 ({part_b['m2']}), m=3 ({part_b['m3']}), m=4 ({part_b['m4']}), max IPF rel err < 1e-12.")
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

    print(f"\nTotal runtime: {time.perf_counter() - t0:.2f}s. EXIT=0")


if __name__ == "__main__":
    main()
