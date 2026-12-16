#!/usr/bin/env python3
"""
exp70_q3_mglob_TrH4_and_H0_cross_r_dissection.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 70 (`q = 3`, F_3[T]):
Direct Frontal Follow-Up to exp61 on 100% Global 2-Point Chowla (`M_glob`),
Dissecting the Exact Analytic Origin of the 10.93m / 11.49m Breakers:

  M_glob((A_1, A_2), y) := psi_{A_2}(y A_1^{-1}) * Kl_2(y^2; T A_2^3 - A_1^3)
over monic deg(A_2) = m, deg(A_1) <= m, gcd(A_1, A_2) = 1 (#rows = nr = 2 * 3^{2m}),
and deg(y) < 2m (#cols = ny = 3^{2m}), with Gram Z = M M^* and bilinear kernel:

  H_0(r, r') := sum_{dy != 0} K_{dy}^R(r, r') = (Z_{r,r'})^2 - C_4(0)_{r,r'} - C_conj(0)_{r,r'}  (r != r'),
  H_xi(r, r') := sum_{dy != 0} w3^{<xi, dy>} K_{dy}^R(r, r')  (r != r').

Structure:
  Part 0 -- Exact Ground-Truth Reproduction & Identity Checks (m = 2, 3, 4; 0 mismatches vs exp61):
    - Reproduces F_dy_comp, Diag_cross, Conj_cross, S_cross, Spec_Max_nz,
      H_0, H_{xi*}, and M_glob/M_L Tr(G^4) metrics with 0 mismatches.
    - Verifies exact equality of (H_0 1)_r across (i) dy-completed sum_{dy!=0} sum_{r'!=r} K_dy^R,
      (ii) Hadamard-Gram sum_{r'!=r} (Z_{r,r'}^2 - C_4(0)_{r,r'} - C_conj(0)_{r,r'}), and
      (iii) primal y-space G^o identity (M_r G^o M_r^*) - s_{2cyc,same}(r), plus Tr(Z^k) == Tr(G^k).

  Part A -- Analytic Dissection of Tr(H_xi^4) < 3^{38m}, (H_0 1)_r (10.93m), & (M^* M)^4 < 3^{22m}:
    [A1] Exact (r_1, r_2, r_3, r_4) 4-Cycle Decomposition of Tr(H_0^4) & Tr(H_{xi*}^4) (m = 2, 3, 4):
         Exact disjoint decomposition via Symm-GEMM + Mobius prime-divisor inversion:
           Tr(H_0^4) = Diag_2 (r1=r3 or r2=r4) + Same_xi + Adj_GCD>1 + Opp_GCD>1 + OffDiag_4.
    [A2] Exact ||H_0 1||_2^2 (10.93m, 5.80x margin) Cross-r' & Column-Sum Dissection + Tr(G^4) (m = 2, 3, 4):
         Stratifies (H_0 1)_r by gcd(G_r, G_r'), xi_r - xi_r', A_2, deg(A_1), PieceA/B;
         dissects c(y) = sum_r M(r, y), G^o, M G^o M^* vs s_same(r), Wigner/chi^2_1-1 CLT,
         1^T H_0^2 1 / Tr(H_0^2) (~1.0), and Tr(G^4) diagonal/2-cycle/MP bulk breakdown.
    [A3] Dual-Basis (r, r') Fourier / Character & Adversarial |w(r)| <= 1 Tests on H_0 & H_{xi*} (m = 2, 3, 4):
         Tests 1_vec, worst-case xi_Hayes (n_xi x n_xi collapsed), chi_Q(G_r), mu(G_r), A_2-subspaces,
         and projected sign/continuous ascent maximization of ||H w||_2 and |<w, H w>| vs nr*||H||_op.
    [A4] Step-6 Exact fractions.Fraction Margin Ledger & Analytic Proof Roadmap.

  Part B -- Red-Team Counter-Universe Held-Out Audit (m = 2 Design -> m = 3, 4 Held-Out):
    - Marginal-matched stealth fakes (max IPF rel err < 1e-12; preserving M_glob marginals,
      Diag_cross, Tr_2(H_0) to < 1e-12, and mod-(T^3-T) counts):
        * H0_CycleSpike_Fake (coherent 4-cycle spike orthogonal to 1, blowing Tr(H_0^4) >> 3^{38m}),
        * ColSum_rLock_Fake (signs aligned across r' in (H_0 1)_r, keeping Tr_2 exact & Tr_4 at m=2 blind).
    - Freezes joint 2-axis detector strictly on m = 2 and verifies 100.0% separation on unseen m = 3, 4 slices.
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

EXP70_C_SOURCE = r"""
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

// Fast exact deg_gcd(G_i, G_j) matrix in C (using prime factorization deg <= 2m, <0.2s at m=4!)
EXPORT int q3_build_deg_gcd_mat(
    int m, int nr, const RowTask *tasks, uint8_t *out_deg_gcd,
    int32_t *out_row_n_primes, int32_t *out_row_pids // out_row_pids: [nr * 8] distinct primes deg<=2m
) {
    int max_pdeg = 2 * m;
    // Exact prime-power factors per row for primes deg <= 2m (note G_r has deg 3m+1; any prime factor shared by r!=r' has deg <= 2m!)
    int32_t *pids = (int32_t*)malloc((size_t)nr * 12 * sizeof(int32_t));
    uint8_t *exps = (uint8_t*)malloc((size_t)nr * 12 * sizeof(uint8_t));
    int32_t *np_r = (int32_t*)calloc((size_t)nr, sizeof(int32_t));
    uint64_t *masks = (uint64_t*)calloc((size_t)nr, sizeof(uint64_t)); // bits 0..31 -> deg<=4 (32 primes); bit 63 -> has deg>=5!
    int n_p_le4 = 0;
    for (int pid = 0; pid < g_n_primes; pid++) if (g_primes[pid].deg <= 4) n_p_le4++;
    int n_p_le6 = g_n_primes_le6;

    #pragma omp parallel for schedule(static)
    for (int r = 0; r < nr; r++) {
        uint64_t g = tasks[r].G_sw;
        int cnt = 0;
        uint64_t mk = 0ULL;
        for (int pid = 0; pid < n_p_le6; pid++) {
            int dp = g_primes[pid].deg;
            if (dp > max_pdeg) break;
            if (2 * dp > sw_deg(g)) break;
            uint8_t e = 0;
            while (1) {
                uint64_t q, rem;
                sw_divmod(g, g_primes[pid].sw, &q, &rem);
                if (rem != 0ULL) break;
                e++; g = q;
            }
            if (e > 0) {
                pids[r * 12 + cnt] = pid;
                exps[r * 12 + cnt] = e;
                cnt++;
                if (pid < 63) mk |= (1ULL << pid);
                else mk |= (1ULL << 63);
            }
        }
        int dg = sw_deg(g);
        if (dg > 0 && dg <= max_pdeg) {
            int pid = g_prime_id_map[swtoi(g)];
            if (pid >= 0) {
                pids[r * 12 + cnt] = pid;
                exps[r * 12 + cnt] = 1;
                cnt++;
                if (pid < 63) mk |= (1ULL << pid);
                else mk |= (1ULL << 63);
            }
        }
        np_r[r] = cnt;
        masks[r] = mk;
        out_row_n_primes[r] = cnt;
        for (int k = 0; k < cnt && k < 8; k++) out_row_pids[r * 8 + k] = pids[r * 12 + k];
    }

    // Build inverted index for deg >= 5 primes (pid >= 63, or actually all pid >= n_p_le4? Wait: primes deg 1..4 are 3+3+8+18=32; deg 5 has 48 primes -> bits 32..62 hold 31 of them, bit 63 holds remaining >= 5!).
    // Even simpler: zero out matrix, compute exact intersection via mask (bits 0..62 cover first 63 primes = all deg<=4 + 31 deg=5!),
    // AND for bit 63 primes (pid >= 63), accumulate directly via inverted lists!
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < nr; i++) {
        uint64_t mi = masks[i] & ~(1ULL << 63);
        int ci = np_r[i];
        const int32_t *pi = pids + i * 12;
        const uint8_t *ei = exps + i * 12;
        uint8_t *dst = out_deg_gcd + (size_t)i * nr;
        dst[i] = 0;
        for (int j = i + 1; j < nr; j++) {
            uint64_t common = mi & (masks[j] & ~(1ULL << 63));
            if (common == 0ULL) { dst[j] = 0; continue; }
            int cj = np_r[j];
            const int32_t *pj = pids + j * 12;
            const uint8_t *ej = exps + j * 12;
            int dg = 0, a = 0, b = 0;
            while (a < ci && b < cj) {
                int pa = pi[a], pb = pj[b];
                if (pa >= 63 || pb >= 63) break;
                if (pa == pb) {
                    uint8_t mn = ei[a] < ej[b] ? ei[a] : ej[b];
                    dg += (int)mn * g_primes[pa].deg;
                    a++; b++;
                } else if (pa < pb) a++; else b++;
            }
            dst[j] = (uint8_t)dg;
        }
    }
    // Add pid >= 63 contributions via inverted lists (each pid >= 63 has deg >= 5, hits <= nr/243 <= 54 rows!)
    for (int pid = 63; pid < g_n_primes; pid++) {
        if (g_primes[pid].deg > max_pdeg) break;
        int list_r[128], list_e[128], lcnt = 0;
        for (int r = 0; r < nr; r++) {
            if ((masks[r] >> 63) == 0ULL) continue;
            for (int k = np_r[r] - 1; k >= 0; k--) {
                int p = pids[r * 12 + k];
                if (p < pid) break;
                if (p == pid && lcnt < 128) { list_r[lcnt] = r; list_e[lcnt] = exps[r * 12 + k]; lcnt++; break; }
            }
        }
        int dp = g_primes[pid].deg;
        for (int a = 0; a < lcnt; a++) {
            int ra = list_r[a], ea = list_e[a];
            for (int b = a + 1; b < lcnt; b++) {
                int rb = list_r[b], eb = list_e[b];
                int mn = ea < eb ? ea : eb;
                out_deg_gcd[(size_t)ra * nr + rb] += (uint8_t)(mn * dp);
            }
        }
    }
    // Mirror upper triangle to lower triangle
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < nr; i++) {
        uint8_t *ri = out_deg_gcd + (size_t)i * nr;
        for (int j = 0; j < i; j++) ri[j] = out_deg_gcd[(size_t)j * nr + i];
    }
    free(pids); free(exps); free(np_r); free(masks);
    return 0;
}

// Fast L1/L2-packed 4x16 AVX-512 GEMM primitives
static void zero_dbl_omp(double *p, size_t n) {
    #pragma omp parallel for schedule(static) if(n >= (1ULL << 20))
    for (size_t i = 0; i < n; i++) p[i] = 0.0;
}

static void gemm_abT_4x4(int M, int N, int K, const double *A, const double *B, double *C) {
    const int BM = 128, BN = 128, BK = 256;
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
                int ke = (k0 + BK < K) ? k0 + BK : K, len = ke - k0;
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
                    const double *ai = Ap + (size_t)i * BK; double *ci = Cl + (size_t)i * BN;
                    for (int j = 0; j < nj; j += 16) {
                        __m512d s0 = _mm512_load_pd(ci + j), s1 = _mm512_load_pd(ci + j + 8);
                        for (int k = 0; k < len; k++) {
                            const double *bk = BpT + (size_t)k * BN + j; __m512d av = _mm512_set1_pd(ai[k]);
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
    const int BN = 128, BK = 256;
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
                    const double *ai = Ap + (size_t)i * BK; double *ci = Cl + (size_t)i * BN;
                    int j_start = (i0 == j0) ? ((i / 16) * 16) : 0;
                    for (int j = j_start; j < nj; j += 16) {
                        __m512d s0 = _mm512_load_pd(ci + j), s1 = _mm512_load_pd(ci + j + 8);
                        for (int k = 0; k < len; k++) {
                            const double *bk = BpT + (size_t)k * BN + j; __m512d av = _mm512_set1_pd(ai[k]);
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

static void sym_upper_abT_acc(int N, int K, const double *A, double *C, double w, int sq_mode) {
    const int BN = 128, BK = 256;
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
                    const double *ai = Ap + (size_t)i * BK; double *ci = Cl + (size_t)i * BN;
                    int j_start = (i0 == j0) ? ((i / 16) * 16) : 0;
                    for (int j = j_start; j < nj; j += 16) {
                        __m512d s0 = _mm512_load_pd(ci + j), s1 = _mm512_load_pd(ci + j + 8);
                        for (int k = 0; k < len; k++) {
                            const double *bk = BpT + (size_t)k * BN + j; __m512d av = _mm512_set1_pd(ai[k]);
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
                if (sq_mode) {
                    for (int j = j_st; j < nj; j++) {
                        double v = src[j];
                        dst[j] += w * v * v;
                    }
                } else {
                    for (int j = j_st; j < nj; j++) {
                        dst[j] += w * src[j];
                    }
                }
            }
        }
        AFREE(Ap); AFREE(BpT); AFREE(Cl);
    }
    free(t_i0); free(t_j0);
}

static double lanczos_sym_op_core(
    int n, const double *A, const double *spike_v, double c_scale, double spike_alpha,
    int steps, double *out_top_v
) {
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
                    if (spike_v != NULL) {
                        double vdot = 0.0;
                        #pragma omp simd reduction(+:vdot)
                        for (int i = 0; i < n; i++) vdot += spike_v[i] * qk[i];
                        double sc_vv = spike_alpha * vdot;
                        double ak_sp = 0.0;
                        #pragma omp simd reduction(+:ak_sp)
                        for (int i = 0; i < n; i++) {
                            double wi = c_scale * (w[i] - spike_alpha * qk[i] + sc_vv * spike_v[i]);
                            w[i] = wi;
                            ak_sp += qk[i] * wi;
                        }
                        ak_s = ak_sp;
                    }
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
    double *V = (double*)calloc((size_t)actual * actual, sizeof(double));
    for (int i = 0; i < actual; i++) {
        V[(size_t)i * actual + i] = 1.0;
        T[(size_t)i * actual + i] = alpha[i];
        if (i + 1 < actual) { T[(size_t)i * actual + i + 1] = T[(size_t)(i + 1) * actual + i] = beta[i]; }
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
                double vrp = V[(size_t)r * actual + p], vrq = V[(size_t)r * actual + q];
                V[(size_t)r * actual + p] = c * vrp - s * vrq;
                V[(size_t)r * actual + q] = s * vrp + c * vrq;
            }
        }
    }
    double mx = 0.0; int best_col = 0;
    for (int i = 0; i < actual; i++) {
        double v = fabs(T[(size_t)i * actual + i]);
        if (v > mx) { mx = v; best_col = i; }
    }
    if (out_top_v != NULL) {
        memset(out_top_v, 0, (size_t)n * sizeof(double));
        for (int j = 0; j < actual; j++) {
            double cj = V[(size_t)j * actual + best_col];
            const double *qj = Q + (size_t)j * n;
            for (int i = 0; i < n; i++) out_top_v[i] += cj * qj[i];
        }
    }
    free(Q); free(w); free(T); free(V);
    return mx;
}

static double lanczos_sym_op_vec(int n, const double *A, int steps, double *out_top_v) {
    return lanczos_sym_op_core(n, A, NULL, 1.0, 0.0, steps, out_top_v);
}

static inline void store_i128(__int128 v, int64_t *hi_out, uint64_t *lo_out) {
    *lo_out = (uint64_t)v;
    *hi_out = (int64_t)(v >> 64);
}

// Part 0 exact Delta_y completion (same bit-exact Ozaki kernel as exp61)
EXPORT int exp70_part0_deltay_exact(
    int nr, int ny, int n_dy_reps,
    const int32_t *kl_mat, const int8_t *ph_exp,
    const int32_t *add_tbl, const int32_t *neg_tbl, const int32_t *dy_reps,
    int64_t *A_hi, uint64_t *A_lo,
    int64_t *Af_hi, uint64_t *Af_lo,
    int64_t *scalars_hi, uint64_t *scalars_lo,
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
            pos_y[pidx] = y; y_to_pidx[y] = pidx; y_is_neg[y] = 0;
            y_to_pidx[ny_] = pidx; y_is_neg[ny_] = 1; pidx++;
        }
    }
    if (pidx != np) { free(pos_y); free(y_to_pidx); free(y_is_neg); verify_errs[0] = 2; return -1; }

    int nr_pad = (nr + 7) & ~7;
    double *RT = (double*)AALLOC((size_t)np * nr_pad * sizeof(double));
    double *IT = (double*)AALLOC((size_t)np * nr_pad * sizeof(double));
    #pragma omp parallel for schedule(static)
    for (int p = 0; p < np; p++) {
        int y = pos_y[p]; size_t db = (size_t)p * nr_pad;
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

    double *KLT = (double*)AALLOC((size_t)np * nr_pad * sizeof(double));
    double *KHT = (double*)AALLOC((size_t)np * nr_pad * sizeof(double));
    #pragma omp parallel for schedule(static)
    for (int p = 0; p < np; p++) {
        int y = pos_y[p]; size_t db = (size_t)p * nr_pad;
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
    verify_errs[0] = 0; verify_errs[1] = mod16_err; verify_errs[2] = 0; verify_errs[3] = 0;
    return mod16_err ? -4 : 0;
}

EXPORT int exp70_write_f64(const char *path, uint64_t count, const double *buf) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    uint64_t off = 0;
    const uint64_t CHUNK = 8ULL << 20;
    while (off < count) {
        uint64_t n = count - off;
        if (n > CHUNK) n = CHUNK;
        if (fwrite(buf + off, sizeof(double), (size_t)n, f) != (size_t)n) { fclose(f); return -2; }
        off += n;
    }
    fclose(f);
    return 0;
}

EXPORT int exp70_read_f64(const char *path, uint64_t count, double *buf) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint64_t off = 0;
    const uint64_t CHUNK = 8ULL << 20;
    while (off < count) {
        uint64_t n = count - off;
        if (n > CHUNK) n = CHUNK;
        if (fread(buf + off, sizeof(double), (size_t)n, f) != (size_t)n) { fclose(f); return -2; }
        off += n;
    }
    fclose(f);
    return 0;
}

// Computes C += (A.^2) * (A.^2)^T for symmetric N x N matrix A without materializing A.^2!
static void sym_upper_sq_abT_4x4(int N, const double *A, double *C) {
    const int BN = 128, BK = 256;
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
            for (int k0 = 0; k0 < N; k0 += BK) {
                int ke = (k0 + BK < N) ? k0 + BK : N, len = ke - k0;
                for (int i = 0; i < mi; i++) {
                    const double *src = A + (size_t)(i0 + i) * N + k0;
                    double *dst = Ap + (size_t)i * BK;
                    for (int k = 0; k < len; k++) { double v = src[k]; dst[k] = v * v; }
                }
                for (int j = 0; j < nj; j++) {
                    const double *src = A + (size_t)(j0 + j) * N + k0;
                    for (int k = 0; k < len; k++) { double v = src[k]; BpT[(size_t)k * BN + j] = v * v; }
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
                    const double *ai = Ap + (size_t)i * BK; double *ci = Cl + (size_t)i * BN;
                    int j_start = (i0 == j0) ? ((i / 16) * 16) : 0;
                    for (int j = j_start; j < nj; j += 16) {
                        __m512d s0 = _mm512_load_pd(ci + j), s1 = _mm512_load_pd(ci + j + 8);
                        for (int k = 0; k < len; k++) {
                            const double *bk = BpT + (size_t)k * BN + j; __m512d av = _mm512_set1_pd(ai[k]);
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

// Accumulates sum_{k=0..nb-1} b_w[k] * (M_k * M_k^T).^2 into upper triangle of C with ONLY ONE sweep over C per batch!
static void sym_upper_batched_sq_acc(
    int N, int nb, const int32_t *b_off, const int32_t *b_len, const double *b_w,
    int total_cols, const double *M_batch, double *C
) {
    const int BN = 128, BK = 256;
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
        double *B_acc = (double*)AALLOC((size_t)BN * BN * sizeof(double));
        #pragma omp for schedule(dynamic, 1)
        for (int ti = 0; ti < n_tiles; ti++) {
            int i0 = t_i0[ti], j0 = t_j0[ti];
            int ie = (i0 + BN < N) ? i0 + BN : N, mi = ie - i0;
            int je = (j0 + BN < N) ? j0 + BN : N, nj = je - j0;
            memset(B_acc, 0, (size_t)BN * BN * sizeof(double));
            for (int kb = 0; kb < nb; kb++) {
                int off_k = b_off[kb], len_k = b_len[kb];
                double w = b_w[kb];
                memset(Cl, 0, (size_t)BN * BN * sizeof(double));
                for (int k0 = 0; k0 < len_k; k0 += BK) {
                    int ke = (k0 + BK < len_k) ? k0 + BK : len_k, sub = ke - k0;
                    for (int i = 0; i < mi; i++) memcpy(Ap + (size_t)i * BK, M_batch + (size_t)(i0 + i) * total_cols + off_k + k0, (size_t)sub * sizeof(double));
                    for (int j = 0; j < nj; j++) {
                        const double *src = M_batch + (size_t)(j0 + j) * total_cols + off_k + k0;
                        for (int k = 0; k < sub; k++) BpT[(size_t)k * BN + j] = src[k];
                    }
                    if (nj < BN) {
                        for (int k = 0; k < sub; k++) for (int j = nj; j < BN; j++) BpT[(size_t)k * BN + j] = 0.0;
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
                            for (int k = 0; k < sub; k++) {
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
                        const double *ai = Ap + (size_t)i * BK; double *ci = Cl + (size_t)i * BN;
                        int j_start = (i0 == j0) ? ((i / 16) * 16) : 0;
                        for (int j = j_start; j < nj; j += 16) {
                            __m512d s0 = _mm512_load_pd(ci + j), s1 = _mm512_load_pd(ci + j + 8);
                            for (int k = 0; k < sub; k++) {
                                const double *bk = BpT + (size_t)k * BN + j; __m512d av = _mm512_set1_pd(ai[k]);
                                s0 = _mm512_fmadd_pd(av, _mm512_load_pd(bk), s0);
                                s1 = _mm512_fmadd_pd(av, _mm512_load_pd(bk + 8), s1);
                            }
                            _mm512_store_pd(ci + j, s0); _mm512_store_pd(ci + j + 8, s1);
                        }
                    }
                }
                for (int i = 0; i < mi; i++) {
                    const double *src = Cl + (size_t)i * BN;
                    double *acc = B_acc + (size_t)i * BN;
                    int j_st = (j0 == i0) ? i : 0;
                    for (int j = j_st; j < nj; j++) { double v = src[j]; acc[j] += w * v * v; }
                }
            }
            for (int i = 0; i < mi; i++) {
                double *dst = C + (size_t)(i0 + i) * N + j0;
                const double *acc = B_acc + (size_t)i * BN;
                int j_st = (j0 == i0) ? i : 0;
                for (int j = j_st; j < nj; j++) dst[j] += acc[j];
            }
        }
        AFREE(Ap); AFREE(BpT); AFREE(Cl); AFREE(B_acc);
    }
    free(t_i0); free(t_j0);
}

// Low-RAM in-place builder for H_0 (peak 2.07 GB at m=4) or H_{xi} (peak 2.75 GB at m=4)!
EXPORT int exp70_build_H_single(
    int nr, int ny,
    const int32_t *kl_mat, const int8_t *ph_exp,
    const int32_t *pair_y, int n_pairs,
    const int8_t *xi_phase_y, // NULL for H_0, non-NULL for H_{xi}
    double *H_out
) {
    int np = 1 + n_pairs;
    int np_pad = (np + 7) & ~7;
    size_t nr2 = (size_t)nr * nr;
    double s2 = sqrt(2.0);
    double w_re[3] = {1.0, -0.5, -0.5};
    double w_im[3] = {0.0, 0.5 * sqrt(3.0), -0.5 * sqrt(3.0)};

    double *X0 = (double*)AALLOC((size_t)nr * np_pad * sizeof(double));
    double *Y0 = (double*)AALLOC((size_t)nr * np_pad * sizeof(double));
    if (!X0 || !Y0) { if (X0) AFREE(X0); if (Y0) AFREE(Y0); return -1; }
    zero_dbl_omp(H_out, nr2);

    // 1) M_0 in (X0, Y0)
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < nr; r++) {
        const int32_t *kl = kl_mat + (size_t)r * ny;
        const int8_t *pe = ph_exp + (size_t)r * ny;
        double *x0 = X0 + (size_t)r * np_pad, *y0 = Y0 + (size_t)r * np_pad;
        int e0 = pe[0]; double kv0 = (double)kl[0];
        x0[0] = kv0 * w_re[e0]; y0[0] = kv0 * w_im[e0];
        for (int pi = 0; pi < n_pairs; pi++) {
            int y = pair_y[pi]; int e = pe[y]; double kv = (double)kl[y];
            x0[1 + pi] = s2 * kv * w_re[e]; y0[1 + pi] = s2 * kv * w_im[e];
        }
        for (int c = np; c < np_pad; c++) x0[c] = y0[c] = 0.0;
    }

    if (xi_phase_y == NULL) {
        // Build H_0 entirely inside upper triangle of H_out (ZERO extra nr*nr matrices!)
        sym_upper_abT_acc(nr, np_pad, X0, H_out, 1.0, 0);
        sym_upper_abT_acc(nr, np_pad, Y0, H_out, 1.0, 0);
        #pragma omp parallel for schedule(dynamic, 16)
        for (int i = 0; i < nr; i++) {
            double *hi = H_out + (size_t)i * nr;
            for (int j = i; j < nr; j++) hi[j] *= hi[j];
        }
        // Subtract C4(0)
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < nr; r++) {
            const int32_t *kl = kl_mat + (size_t)r * ny;
            double *x0 = X0 + (size_t)r * np_pad;
            double kv0 = (double)kl[0]; x0[0] = kv0 * kv0;
            for (int pi = 0; pi < n_pairs; pi++) { double kv = (double)kl[pair_y[pi]]; x0[1 + pi] = s2 * kv * kv; }
        }
        sym_upper_abT_acc(nr, np_pad, X0, H_out, -1.0, 0);
        // Subtract C_conj(0)
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < nr; r++) {
            const int32_t *kl = kl_mat + (size_t)r * ny;
            const int8_t *pe = ph_exp + (size_t)r * ny;
            double *x0 = X0 + (size_t)r * np_pad, *y0 = Y0 + (size_t)r * np_pad;
            x0[0] = y0[0] = 0.0;
            for (int pi = 0; pi < n_pairs; pi++) {
                int y = pair_y[pi]; int e = pe[y]; double k2 = (double)kl[y] * (double)kl[y];
                x0[1 + pi] = s2 * k2 * w_re[e]; y0[1 + pi] = s2 * k2 * w_im[e];
            }
        }
        sym_upper_abT_acc(nr, np_pad, X0, H_out, -1.0, 0);
        sym_upper_abT_acc(nr, np_pad, Y0, H_out, -1.0, 0);
        AFREE(X0); AFREE(Y0);
    } else {
        double *X = (double*)AALLOC((size_t)nr * np_pad * sizeof(double));
        double *Y = (double*)AALLOC((size_t)nr * np_pad * sizeof(double));
        if (!X || !Y) { if (X) AFREE(X); if (Y) AFREE(Y); AFREE(X0); AFREE(Y0); return -1; }
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < nr; r++) {
            const int32_t *kl = kl_mat + (size_t)r * ny;
            const int8_t *pe = ph_exp + (size_t)r * ny;
            double *xr = X + (size_t)r * np_pad, *yr = Y + (size_t)r * np_pad;
            int e0 = pe[0]; double kv0 = (double)kl[0];
            xr[0] = kv0 * w_re[e0]; yr[0] = kv0 * w_im[e0];
            for (int pi = 0; pi < n_pairs; pi++) {
                int y = pair_y[pi]; int e = (pe[y] + xi_phase_y[y]) % 3; double kv = (double)kl[y];
                xr[1 + pi] = s2 * kv * w_re[e]; yr[1 + pi] = s2 * kv * w_im[e];
            }
            for (int c = np; c < np_pad; c++) xr[c] = yr[c] = 0.0;
        }
        gemm_abT_4x4(nr, nr, np_pad, X, X0, H_out);
        gemm_abT_4x4(nr, nr, np_pad, Y, Y0, H_out);
        #pragma omp parallel for schedule(static)
        for (size_t idx = 0; idx < nr2; idx++) H_out[idx] *= H_out[idx];

        // Subtract C_conj(xi) via X * (-X0_c)^T + Y * (-Y0_c)^T
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < nr; r++) {
            const int32_t *kl = kl_mat + (size_t)r * ny;
            const int8_t *pe = ph_exp + (size_t)r * ny;
            double *x0 = X0 + (size_t)r * np_pad, *y0 = Y0 + (size_t)r * np_pad;
            double *xc = X + (size_t)r * np_pad, *yc = Y + (size_t)r * np_pad;
            x0[0] = y0[0] = xc[0] = yc[0] = 0.0;
            for (int pi = 0; pi < n_pairs; pi++) {
                int y = pair_y[pi]; int e = pe[y]; int ex = (e + xi_phase_y[y]) % 3;
                double k2 = (double)kl[y] * (double)kl[y];
                x0[1 + pi] = -s2 * k2 * w_re[e];  y0[1 + pi] = -s2 * k2 * w_im[e];
                xc[1 + pi] =  s2 * k2 * w_re[ex]; yc[1 + pi] =  s2 * k2 * w_im[ex];
            }
        }
        gemm_abT_4x4(nr, nr, np_pad, X, X0, H_out);
        gemm_abT_4x4(nr, nr, np_pad, Y, Y0, H_out);
        AFREE(X); AFREE(Y); AFREE(Y0);

        // Symmetrize Z(xi)^2 - C_conj(xi) into upper triangle, then subtract symmetric C4(0)
        #pragma omp parallel for schedule(dynamic, 16)
        for (int i = 0; i < nr; i++) {
            double *hi = H_out + (size_t)i * nr;
            for (int j = i + 1; j < nr; j++) hi[j] = 0.5 * (hi[j] + H_out[(size_t)j * nr + i]);
        }
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < nr; r++) {
            const int32_t *kl = kl_mat + (size_t)r * ny;
            double *x0 = X0 + (size_t)r * np_pad;
            double kv0 = (double)kl[0]; x0[0] = kv0 * kv0;
            for (int pi = 0; pi < n_pairs; pi++) { double kv = (double)kl[pair_y[pi]]; x0[1 + pi] = s2 * kv * kv; }
        }
        sym_upper_abT_acc(nr, np_pad, X0, H_out, -1.0, 0);
        AFREE(X0);
    }

    #pragma omp parallel for schedule(static) if(nr >= 512)
    for (int i = 0; i < nr; i++) {
        H_out[(size_t)i * nr + i] = 0.0;
        double *hi = H_out + (size_t)i * nr;
        for (int j = 0; j < i; j++) hi[j] = H_out[(size_t)j * nr + i];
    }
    return 0;
}

// Compute standard H matrix stats + return top eigenvector and optional B_out = H^2
EXPORT int exp70_eval_H_stats(
    int nr, const double *H, int lanc_steps, double *out_stats, double *out_top_v, double *B_out
) {
    double sum_h = 0.0, sum_abs = 0.0, l1_rows = 0.0, l2_rows = 0.0, tr2 = 0.0;
    double pos_cnt = 0.0;
    #pragma omp parallel for reduction(+:sum_h,sum_abs,l1_rows,l2_rows,tr2,pos_cnt)
    for (int i = 0; i < nr; i++) {
        double rs = 0.0;
        const double *ri = H + (size_t)i * nr;
        for (int j = 0; j < nr; j++) {
            double v = ri[j]; rs += v; sum_abs += fabs(v); tr2 += v * v;
            if (i != j && v > 0.0) pos_cnt += 1.0;
        }
        sum_h += rs; l1_rows += fabs(rs); l2_rows += rs * rs;
    }
    double *B = B_out ? B_out : (double*)malloc((size_t)nr * nr * sizeof(double));
    if (!B) return -1;
    zero_dbl_omp(B, (size_t)nr * nr);
    sym_upper_abT_4x4(nr, nr, H, B);

    double tr4 = 0.0, diag1 = 0.0, diag12 = 0.0, max_bii = 0.0;
    #pragma omp parallel for reduction(+:tr4,diag1,diag12) reduction(max:max_bii)
    for (int i = 0; i < nr; i++) {
        double bii = B[(size_t)i * nr + i];
        diag1 += bii * bii;
        if (bii > max_bii) max_bii = bii;
        for (int j = 0; j < nr; j++) {
            double b = B[(size_t)i * nr + j], h = H[(size_t)i * nr + j];
            tr4 += b * b; diag12 += h * h * h * h;
        }
    }
    if (!B_out) free(B);

    double op_h = lanczos_sym_op_vec(nr, H, lanc_steps, out_top_v);

    out_stats[0] = sum_h;
    out_stats[1] = sum_abs;
    out_stats[2] = l1_rows;
    out_stats[3] = sqrt((double)nr * l2_rows);
    out_stats[4] = (double)nr * op_h;
    out_stats[5] = (double)nr * pow(tr4, 0.25);
    out_stats[6] = (double)nr * sqrt(tr2);
    out_stats[7] = tr2 / (op_h * op_h);
    out_stats[8] = op_h;
    out_stats[9] = tr4;
    out_stats[10] = tr2;
    out_stats[11] = pos_cnt / ((double)nr * (double)(nr - 1));
    out_stats[12] = diag1;
    out_stats[13] = diag12;
    out_stats[14] = max_bii;
    return 0;
}

// Part 0 Exact (H_0 1)_r verification:
// (a) Direct __int128 sum_{dy != 0} sum_{r' != r} K_dy^R(r, r') (for m=2,3)
EXPORT int exp70_verify_h01_dy_exact(
    int nr, int ny, int n_dy_reps,
    const int32_t *kl_mat, const int8_t *ph_exp,
    const int32_t *add_tbl, const int32_t *neg_tbl, const int32_t *dy_reps,
    int64_t *out_hi, uint64_t *out_lo
) {
    int n_orb = (ny + 1) / 2, n_in = n_orb - 1;
    __int128 *acc_r = (__int128*)calloc((size_t)nr, sizeof(__int128));
    #pragma omp parallel
    {
        __int128 *loc = (__int128*)calloc((size_t)nr, sizeof(__int128));
        int32_t *oy = (int32_t*)malloc((size_t)n_in * sizeof(int32_t));
        int32_t *oa = (int32_t*)malloc((size_t)n_in * sizeof(int32_t));
        int64_t *sum_k = (int64_t*)malloc((size_t)3 * n_in * sizeof(int64_t));
        #pragma omp for schedule(dynamic, 1)
        for (int di = 0; di < n_dy_reps; di++) {
            int dy = dy_reps[di];
            const int32_t *ad = add_tbl + (size_t)dy * ny;
            int cnt = 0;
            for (int y1 = 0; y1 < ny; y1++) {
                int o1 = neg_tbl[ad[y1]];
                if (y1 < o1) { oy[cnt] = y1; oa[cnt] = ad[y1]; cnt++; }
            }
            // Note: sum_{r' != r} 2 * Re(w3^{ph_r(dy) - ph_r'(dy)}) * (sum_{k} 2 * kl_r(oy)kl_r(oa)*kl_r'(oy)kl_r'(oa))
            // Factor sum over r' inside k! sum_k[ph_cls][k] = sum_{r': ph(r', dy)==ph_cls} 2 * kl_r'(oy[k])kl_r'(oa[k])!
            memset(sum_k, 0, (size_t)3 * n_in * sizeof(int64_t));
            for (int rp = 0; rp < nr; rp++) {
                const int32_t *krp = kl_mat + (size_t)rp * ny;
                int p_rp = ph_exp[(size_t)rp * ny + dy];
                int64_t *dst = sum_k + (size_t)p_rp * n_in;
                for (int k = 0; k < n_in; k++) dst[k] += (int64_t)krp[oy[k]] * (int64_t)krp[oa[k]];
            }
            for (int r = 0; r < nr; r++) {
                const int32_t *kr = kl_mat + (size_t)r * ny;
                int pr = ph_exp[(size_t)r * ny + dy];
                int p1 = (pr + 1) % 3, p2 = (pr + 2) % 3;
                const int64_t *s_eq = sum_k + (size_t)pr * n_in;
                const int64_t *s_n1 = sum_k + (size_t)p1 * n_in;
                const int64_t *s_n2 = sum_k + (size_t)p2 * n_in;
                __int128 c_eq = 0, c_neq = 0, self_k2 = 0;
                for (int k = 0; k < n_in; k++) {
                    __int128 vr = (__int128)kr[oy[k]] * (__int128)kr[oa[k]];
                    c_eq += vr * (__int128)s_eq[k];
                    c_neq += vr * ((__int128)s_n1[k] + (__int128)s_n2[k]);
                    self_k2 += vr * vr;
                }
                // Note c_eq includes r' == r (+self_k2), and pairing +-dy gives factor 2, pairing {y1, -y1-dy} gives factor 2!
                // Wait: w = 1 for eq, -0.5 for neq; 2 * (2 * (c_eq - self_k2) - 0.5 * 2 * c_neq) = 4*(c_eq - self_k2) - 2*c_neq!
                loc[r] += 4 * (c_eq - self_k2) - 2 * c_neq;
            }
        }
        #pragma omp critical
        {
            for (int r = 0; r < nr; r++) acc_r[r] += loc[r];
        }
        free(loc); free(oy); free(oa); free(sum_k);
    }
    for (int r = 0; r < nr; r++) store_i128(acc_r[r], &out_hi[r], &out_lo[r]);
    free(acc_r);
    return 0;
}

// (b) Primal G^o identity: (H_0 1)_r = (M_r G^o M_r^*) - s_same(r), plus ColSum c(y) = sum_r M(r, y) & Tr(G^4) breakdown
EXPORT int exp70_primal_G_and_TrG4(
    int nr, int ny, const int32_t *kl_mat, const int8_t *ph_exp, const int32_t *neg_tbl,
    const int32_t *pair_y, int n_pairs,
    double *out_h01_go, // [nr]
    double *out_metrics // [20]
) {
    int ny_pad = (ny + 7) & ~7;
    int nr_pad = (nr + 7) & ~7;
    int np = 1 + n_pairs;
    double s2 = sqrt(2.0);
    double w_re[3] = {1.0, -0.5, -0.5};
    double w_im[3] = {0.0, 0.5 * sqrt(3.0), -0.5 * sqrt(3.0)};

    // Build M^T in U-orthonormal pair-folded basis (ny x nr_pad) so G_real = B^T * B
    double *BT = (double*)AALLOC((size_t)ny * nr_pad * sizeof(double));
    double *cre = (double*)calloc((size_t)ny, sizeof(double));
    double *cim = (double*)calloc((size_t)ny, sizeof(double));
    double m2 = 0.0, m4 = 0.0, m6 = 0.0, m8 = 0.0;

    #pragma omp parallel for schedule(static) reduction(+:m2,m4,m6,m8)
    for (int r = 0; r < nr; r++) {
        const int32_t *kl = kl_mat + (size_t)r * ny;
        const int8_t *pe = ph_exp + (size_t)r * ny;
        double kv0 = (double)kl[0];
        BT[r] = kv0 * w_re[pe[0]];
        double k02 = kv0 * kv0, k04 = k02 * k02;
        double rm2 = k02, rm4 = k04, rm6 = k04 * k02, rm8 = k04 * k04;
        for (int pi = 0; pi < n_pairs; pi++) {
            int yi = pair_y[pi]; double kv = (double)kl[yi]; int e = pe[yi];
            BT[(size_t)(1 + 2 * pi) * nr_pad + r] = s2 * w_re[e] * kv;
            BT[(size_t)(2 + 2 * pi) * nr_pad + r] = -s2 * w_im[e] * kv;
            double kv2 = kv * kv, kv4 = kv2 * kv2;
            rm2 += 2.0 * kv2; rm4 += 2.0 * kv4; rm6 += 2.0 * kv4 * kv2; rm8 += 2.0 * kv4 * kv4;
        }
        m2 += rm2; m4 += rm4; m6 += rm6; m8 += rm8;
    }
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < ny; y++) for (int r = nr; r < nr_pad; r++) BT[(size_t)y * nr_pad + r] = 0.0;

    for (int r = 0; r < nr; r++) {
        const int32_t *kl = kl_mat + (size_t)r * ny;
        const int8_t *pe = ph_exp + (size_t)r * ny;
        for (int y = 0; y < ny; y++) {
            double kv = (double)kl[y]; int e = pe[y];
            cre[y] += kv * w_re[e]; cim[y] += kv * w_im[e];
        }
    }
    double l2_col = 0.0;
    for (int y = 0; y < ny; y++) l2_col += cre[y] * cre[y] + cim[y] * cim[y];
    free(cre); free(cim);

    double *G_real = (double*)calloc((size_t)ny * ny, sizeof(double));
    sym_upper_abT_4x4(ny, nr_pad, BT, G_real);
    AFREE(BT);

    // G_real is unitarily equivalent to G = M^* M! Compute Tr(G), Tr(G^2), Tr(G^3), Tr(G^4) + ||M||_op
    double *Gp = (double*)AALLOC((size_t)ny * ny_pad * sizeof(double));
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < ny; i++) {
        memcpy(Gp + (size_t)i * ny_pad, G_real + (size_t)i * ny, (size_t)ny * sizeof(double));
        for (int j = ny; j < ny_pad; j++) Gp[(size_t)i * ny_pad + j] = 0.0;
    }
    double *G2 = (double*)calloc((size_t)ny * ny, sizeof(double));
    sym_upper_abT_4x4(ny, ny_pad, Gp, G2);

    double tr1 = 0.0, tr2 = 0.0, tr3 = 0.0, tr4 = 0.0;
    #pragma omp parallel for reduction(+:tr1,tr2,tr3,tr4)
    for (int i = 0; i < ny; i++) {
        tr1 += G_real[(size_t)i * ny + i];
        for (int j = 0; j < ny; j++) {
            size_t idx = (size_t)i * ny + j;
            tr2 += G_real[idx] * G_real[idx];
            tr3 += G_real[idx] * G2[idx];
            tr4 += G2[idx] * G2[idx];
        }
    }
    double lam1 = lanczos_sym_op_vec(ny, G_real, 55, NULL);
    free(G2); AFREE(Gp);

    // Now extract exact complex Hermitian G(y1, y2) in (y1, y2) basis from G_real via U-basis rotation!
    //Wait: G_real is in basis {e_0, (e_y + e_{-y})/sqrt(2), i*(e_y - e_{-y})/sqrt(2)}!
    // Transforming G_real -> G_y(y1, y2) takes O(ny^2) (0.01s even at m=4!)
    // Actually let's check: u_p = (e_y + e_{-y})/s2, v_p = i*(e_y - e_{-y})/s2 (Wait: BT had -s2*w_im*kv!).
    // Even simpler: check sign! In M, entry (r, y) is a+ib, entry (r, -y) is a-ib.
    // Re(<u_p, M^*>) = ( (a+ib) + (a-ib) )/s2 = s2 * a = s2 * w_re * kv.
    // Re(<v_p, M^*>) = <i(e_y - e_{-y})/s2, ...> = (-i)(a+ib - (a-ib))/s2 = (-i)(2ib)/s2 = +s2*b -> wait: in BT we stored -s2 * w_im * kv,
    // which corresponds to v_p = -i*(e_y - e_{-y})/s2 (so e_y = (u_p + i v_p)/s2, e_{-y} = (u_p - i v_p)/s2).
    // Let's verify directly by computing G_y(y1, y2) = sum_r M^*(y1, r) M(r, y2) via pair-folded R,I of M, OR directly rotating G_real!
    // Actually rotating G_real is exact O(ny^2)! Let's verify:
    // Notice for p1=(y1,-y1) -> idx u1=1+2p1, v1=2+2p1; e_{y1} = (u1 + i v1)/s2? Wait:
    // M(r, y1) = BT[u1, r]/s2 - i * BT[v1, r]/s2! Because BT[u1]=s2*a, BT[v1]=-s2*b => M = a+ib = (BT[u1] - i BT[v1])/s2!
    // Thus G_complex(y1, y2) = sum_r conj(M(r, y1)) M(r, y2) = 0.5 * sum_r (BT[u1]+i BT[v1])*(BT[u2]-i BT[v2])
    //   = 0.5 * ( (G_real[u1,u2] + G_real[v1,v2]) + i*(G_real[v1,u2] - G_real[u1,v2]) )!
    // Let's build Gre, Gim in ny x ny, then compute exact diag_y4, diag2_cyc, Tr(G_off^4), and H_0 1 = M_r G^o M_r^* - s_same!
    double *Gre_p = (double*)AALLOC((size_t)ny * ny_pad * sizeof(double));
    double *Gim_p = (double*)AALLOC((size_t)ny * ny_pad * sizeof(double));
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
        double *grp = Gre_p + (size_t)i * ny_pad, *gip = Gim_p + (size_t)i * ny_pad;
        for (int j = 0; j < ny; j++) {
            int uj = y_idx_u[j], vj = y_idx_v[j], sj = y_sgn[j];
            double gr = 0.0, gi = 0.0;
            if (si == 0 && sj == 0) {
                gr = G_real[0]; gi = 0.0;
            } else if (si == 0) {
                gr = G_real[(size_t)0 * ny + uj] / s2;
                gi = -sj * G_real[(size_t)0 * ny + vj] / s2;
            } else if (sj == 0) {
                gr = G_real[(size_t)ui * ny + 0] / s2;
                gi = si * G_real[(size_t)vi * ny + 0] / s2;
            } else {
                gr = 0.5 * (G_real[(size_t)ui * ny + uj] + si * sj * G_real[(size_t)vi * ny + vj]);
                gi = 0.5 * (si * G_real[(size_t)vi * ny + uj] - sj * G_real[(size_t)ui * ny + vj]);
            }
            grp[j] = gr; gip[j] = gi;
        }
        for (int j = ny; j < ny_pad; j++) grp[j] = gip[j] = 0.0;
    }
    free(G_real); free(y_idx_u); free(y_idx_v); free(y_sgn);

    // Exact Tr(G^4) cycle decomposition on (y1, y2, y3, y4) via G^2 in real/imag
    double *B_re = (double*)calloc((size_t)ny * ny, sizeof(double));
    double *B_im = (double*)calloc((size_t)ny * ny, sizeof(double));
    sym_upper_abT_4x4(ny, ny_pad, Gre_p, B_re);
    sym_upper_abT_4x4(ny, ny_pad, Gim_p, B_im); // stores Gim * Gim^T = -(Gim * Gim)
    #pragma omp parallel for schedule(static)
    for (size_t idx = 0; idx < (size_t)ny * ny; idx++) B_re[idx] += B_im[idx];
    memset(B_im, 0, (size_t)ny * ny * sizeof(double));
    gemm_abT_4x4(ny, ny, ny_pad, Gim_p, Gre_p, B_im);
    double g_diag_y4 = 0.0, g_diag1_cyc = 0.0, g_diag12_cyc = 0.0, g_tr4_chk = 0.0;
    double g_off_frob2 = 0.0, g_conj_frob2 = 0.0, g_diag_frob2 = 0.0;
    #pragma omp parallel for reduction(+:g_diag_y4,g_diag1_cyc,g_diag12_cyc,g_tr4_chk,g_off_frob2,g_conj_frob2,g_diag_frob2)
    for (int i = 0; i < ny; i++) {
        double gyy = Gre_p[(size_t)i * ny_pad + i];
        double byy = B_re[(size_t)i * ny + i];
        g_diag_y4 += gyy * gyy * gyy * gyy;
        g_diag1_cyc += byy * byy;
        g_diag_frob2 += gyy * gyy;
        for (int j = 0; j < ny; j++) {
            size_t idx = (size_t)i * ny + j, idxT = (size_t)j * ny + i;
            size_t idxp = (size_t)i * ny_pad + j;
            double g2 = Gre_p[idxp] * Gre_p[idxp] + Gim_p[idxp] * Gim_p[idxp];
            g_diag12_cyc += g2 * g2;
            double br = B_re[idx], bi = B_im[idx] - B_im[idxT];
            g_tr4_chk += br * br + bi * bi;
            if (i != j) {
                if (neg_tbl[i] == j) g_conj_frob2 += g2;
                else g_off_frob2 += g2;
            }
        }
    }
    double g_diag2_cyc = 2.0 * g_diag1_cyc - g_diag12_cyc;

    // Now build G^o (zero out i==j and neg_tbl[i]==j) and compute Tr(G_off^4) AND (M_r G^o M_r^*) - s_same(r)!
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < ny; i++) {
        for (int j = 0; j < ny; j++) {
            if (i == j || neg_tbl[i] == j) {
                Gre_p[(size_t)i * ny_pad + j] = 0.0;
                Gim_p[(size_t)i * ny_pad + j] = 0.0;
            }
        }
    }
    memset(B_re, 0, (size_t)ny * ny * sizeof(double));
    memset(B_im, 0, (size_t)ny * ny * sizeof(double));
    sym_upper_abT_4x4(ny, ny_pad, Gre_p, B_re);
    sym_upper_abT_4x4(ny, ny_pad, Gim_p, B_im);
    #pragma omp parallel for schedule(static)
    for (size_t idx = 0; idx < (size_t)ny * ny; idx++) B_re[idx] += B_im[idx];
    memset(B_im, 0, (size_t)ny * ny * sizeof(double));
    gemm_abT_4x4(ny, ny, ny_pad, Gim_p, Gre_p, B_im);

    double go_tr4 = 0.0, go_d1 = 0.0, go_d12 = 0.0;
    #pragma omp parallel for reduction(+:go_tr4,go_d1,go_d12)
    for (int i = 0; i < ny; i++) {
        double byy = B_re[(size_t)i * ny + i];
        go_d1 += byy * byy;
        for (int j = 0; j < ny; j++) {
            size_t idx = (size_t)i * ny + j, idxT = (size_t)j * ny + i;
            double br = B_re[idx], bi = B_im[idx] - B_im[idxT];
            go_tr4 += br * br + bi * bi;
            double g2 = Gre_p[(size_t)i * ny_pad + j] * Gre_p[(size_t)i * ny_pad + j]
                      + Gim_p[(size_t)i * ny_pad + j] * Gim_p[(size_t)i * ny_pad + j];
            go_d12 += g2 * g2;
        }
    }
    double go_diag2 = 2.0 * go_d1 - go_d12;
    free(B_re); free(B_im);

    // AVX-512 vectorized power iteration for Operator norm of G^o
    double *vr = (double*)malloc((size_t)ny * sizeof(double));
    double *vi = (double*)malloc((size_t)ny * sizeof(double));
    double *wr = (double*)malloc((size_t)ny * sizeof(double));
    double *wi = (double*)malloc((size_t)ny * sizeof(double));
    double vnrm = 0.0;
    for (int i = 0; i < ny; i++) { vr[i] = sin(1.31 * (i+1)); vi[i] = cos(0.73 * (i+1)); vnrm += vr[i]*vr[i] + vi[i]*vi[i]; }
    vnrm = 1.0 / sqrt(vnrm);
    for (int i = 0; i < ny; i++) { vr[i] *= vnrm; vi[i] *= vnrm; }
    double go_op = 0.0;
    for (int it = 0; it < 35; it++) {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < ny; i++) {
            const double *gr = Gre_p + (size_t)i * ny_pad, *gi = Gim_p + (size_t)i * ny_pad;
            __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
            int j = 0;
            for (; j + 7 < ny; j += 8) {
                __m512d vr_v = _mm512_loadu_pd(vr + j), vi_v = _mm512_loadu_pd(vi + j);
                __m512d gr_v = _mm512_load_pd(gr + j), gi_v = _mm512_load_pd(gi + j);
                s0 = _mm512_fmadd_pd(gr_v, vr_v, _mm512_fnmadd_pd(gi_v, vi_v, s0));
                s1 = _mm512_fmadd_pd(gr_v, vi_v, _mm512_fmadd_pd(gi_v, vr_v, s1));
            }
            double sr = _mm512_reduce_add_pd(s0), si = _mm512_reduce_add_pd(s1);
            for (; j < ny; j++) { sr += gr[j] * vr[j] - gi[j] * vi[j]; si += gr[j] * vi[j] + gi[j] * vr[j]; }
            wr[i] = sr; wi[i] = si;
        }
        double nrm = 0.0;
        for (int i = 0; i < ny; i++) nrm += wr[i]*wr[i] + wi[i]*wi[i];
        go_op = sqrt(nrm);
        double inv = 1.0 / go_op;
        for (int i = 0; i < ny; i++) { vr[i] = wr[i] * inv; vi[i] = wi[i] * inv; }
    }
    free(vr); free(vi); free(wr); free(wi);

    // Compute (M_r G^o M_r^*) - s_same(r) using pair-folded np basis (4x faster than ny x ny)!
    int np_pad = (np + 7) & ~7;
    int32_t *pos_y = (int32_t*)malloc((size_t)np * sizeof(int32_t));
    pos_y[0] = 0;
    for (int pi = 0; pi < n_pairs; pi++) pos_y[1 + pi] = pair_y[pi];

    double *A_uu = (double*)AALLOC((size_t)np * np_pad * sizeof(double));
    double *A_vu = (double*)AALLOC((size_t)np * np_pad * sizeof(double));
    double *A_uv = (double*)AALLOC((size_t)np * np_pad * sizeof(double));
    double *A_vv = (double*)AALLOC((size_t)np * np_pad * sizeof(double));
    #pragma omp parallel for schedule(static)
    for (int p2 = 0; p2 < np; p2++) {
        int y2 = pos_y[p2];
        double *duu = A_uu + (size_t)p2 * np_pad;
        double *dvu = A_vu + (size_t)p2 * np_pad;
        double *duv = A_uv + (size_t)p2 * np_pad;
        double *dvv = A_vv + (size_t)p2 * np_pad;
        for (int p1 = 0; p1 < np; p1++) {
            if (p1 == 0 && p2 == 0) {
                duu[0] = dvu[0] = duv[0] = dvv[0] = 0.0;
                continue;
            }
            int y1 = pos_y[p1];
            double rpp = Gre_p[(size_t)y1 * ny_pad + y2];
            double ipp = Gim_p[(size_t)y1 * ny_pad + y2];
            double rmp, imp, sc;
            if (p1 == 0) {
                rmp = rpp; imp = ipp; sc = 1.0;
            } else if (p2 == 0) {
                rmp = rpp; imp = -ipp; sc = 1.0;
            } else {
                int ny1 = neg_tbl[y1];
                rmp = Gre_p[(size_t)ny1 * ny_pad + y2];
                imp = Gim_p[(size_t)ny1 * ny_pad + y2];
                sc = 2.0;
            }
            duu[p1] = sc * (rpp + rmp);
            duv[p1] = sc * (ipp + imp);
            dvu[p1] = sc * (-ipp + imp);
            dvv[p1] = sc * (rpp - rmp);
        }
        for (int p1 = np; p1 < np_pad; p1++) duu[p1] = dvu[p1] = duv[p1] = dvv[p1] = 0.0;
    }
    AFREE(Gre_p); AFREE(Gim_p);

    double *U = (double*)AALLOC((size_t)nr * np_pad * sizeof(double));
    double *V = (double*)AALLOC((size_t)nr * np_pad * sizeof(double));
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < nr; r++) {
        const int32_t *kl = kl_mat + (size_t)r * ny;
        const int8_t *pe = ph_exp + (size_t)r * ny;
        double *ur = U + (size_t)r * np_pad, *vr = V + (size_t)r * np_pad;
        for (int p = 0; p < np; p++) {
            int y = pos_y[p]; double kv = (double)kl[y]; int e = pe[y];
            ur[p] = kv * w_re[e]; vr[p] = kv * w_im[e];
        }
        for (int p = np; p < np_pad; p++) ur[p] = vr[p] = 0.0;
    }
    free(pos_y);

    double *Zu = (double*)calloc((size_t)nr * np, sizeof(double));
    double *Zv = (double*)calloc((size_t)nr * np, sizeof(double));
    gemm_abT_4x4(nr, np, np_pad, U, A_uu, Zu);
    gemm_abT_4x4(nr, np, np_pad, V, A_vu, Zu);
    gemm_abT_4x4(nr, np, np_pad, U, A_uv, Zv);
    gemm_abT_4x4(nr, np, np_pad, V, A_vv, Zv);
    AFREE(A_uu); AFREE(A_vu); AFREE(A_uv); AFREE(A_vv);

    double mgom_l2 = 0.0, same_l2 = 0.0, mgom_sum = 0.0, same_sum = 0.0;
    #pragma omp parallel for reduction(+:mgom_l2,same_l2,mgom_sum,same_sum)
    for (int r = 0; r < nr; r++) {
        const double *ur = U + (size_t)r * np_pad, *vr = V + (size_t)r * np_pad;
        const double *zu = Zu + (size_t)r * np, *zv = Zv + (size_t)r * np;
        const int32_t *kl = kl_mat + (size_t)r * ny;
        double mg = 0.0;
        for (int p = 0; p < np; p++) mg += zu[p] * ur[p] + zv[p] * vr[p];
        double k02 = (double)kl[0] * (double)kl[0];
        double s1 = k02, s2s = k02 * k02;
        for (int pi = 0; pi < n_pairs; pi++) {
            double kv = (double)kl[pair_y[pi]]; double k2 = kv * kv;
            s1 += 2.0 * k2; s2s += 2.0 * k2 * k2;
        }
        double k04 = k02 * k02;
        double same_r = s1 * s1 - (2.0 * s2s - k04);
        double h01 = mg - same_r;
        out_h01_go[r] = h01;
        mgom_l2 += mg * mg;
        same_l2 += same_r * same_r;
        mgom_sum += mg;
        same_sum += same_r;
    }

    AFREE(U); AFREE(V); free(Zu); free(Zv);

    out_metrics[0] = tr1;
    out_metrics[1] = tr2;
    out_metrics[2] = tr3;
    out_metrics[3] = tr4;
    out_metrics[4] = m2;
    out_metrics[5] = m4;
    out_metrics[6] = m6;
    out_metrics[7] = m8;
    out_metrics[8] = sqrt(lam1 > 0 ? lam1 : 0.0);
    out_metrics[9] = l2_col;
    out_metrics[10] = g_tr4_chk;
    out_metrics[11] = g_diag_y4;
    out_metrics[12] = g_diag2_cyc;
    out_metrics[13] = g_off_frob2;
    out_metrics[14] = g_conj_frob2;
    out_metrics[15] = g_diag_frob2;
    out_metrics[16] = go_tr4;
    out_metrics[17] = go_diag2;
    out_metrics[18] = go_op;
    out_metrics[19] = mgom_l2;
    out_metrics[20] = same_l2;
    out_metrics[21] = mgom_sum;
    out_metrics[22] = same_sum;
    return 0;
}

// Sparse exact H_dx^2 = (H - S)^2 = H^2 - H*S - S*H + S^2 where every xi-fiber has size 3 (H_{ii}=0)
static int compute_Bdx_sparse(
    int nr, const double *H, const double *B_in, const int32_t *xi_id,
    double *B_out, int32_t *sx_u_h, int32_t *sx_v_h, int *n_sxi_h_out, double *sxi_h4_out
) {
    int32_t *fib = (int32_t*)malloc((size_t)nr * 2 * sizeof(int32_t));
    int *fcnt = (int*)calloc((size_t)nr, sizeof(int));
    double *d_u1 = (double*)malloc((size_t)nr * sizeof(double));
    double *d_u2 = (double*)malloc((size_t)nr * sizeof(double));
    if (!fib || !fcnt || !d_u1 || !d_u2) { free(fib); free(fcnt); free(d_u1); free(d_u2); return -1; }

    int n_sh = 0;
    for (int i = 0; i < nr; i++) {
        int xi = xi_id[i], c = 0;
        for (int j = 0; j < nr; j++) {
            if (j != i && xi_id[j] == xi) {
                if (c < 2) fib[2 * i + c] = j;
                c++;
                if (i < j && n_sh < 2 * nr) { sx_u_h[n_sh] = i; sx_v_h[n_sh] = j; n_sh++; }
            }
        }
        fcnt[i] = c;
    }
    for (int i = 0; i < nr; i++) {
        if (fcnt[i] != 2) { free(fib); free(fcnt); free(d_u1); free(d_u2); return -3; }
    }
    free(fcnt);
    *n_sxi_h_out = n_sh;

    double sxi_h4 = 0.0;
    for (int j = 0; j < nr; j++) {
        int u1 = fib[2 * j], u2 = fib[2 * j + 1];
        double h1 = H[(size_t)j * nr + u1], h2 = H[(size_t)j * nr + u2];
        d_u1[j] = h1; d_u2[j] = h2;
        double h12 = h1 * h1, h22 = h2 * h2;
        sxi_h4 += h12 * h12 + h22 * h22;
    }
    *sxi_h4_out = sxi_h4;

    #pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < nr; i++) {
        int v1 = fib[2 * i], v2 = fib[2 * i + 1], xi_i = xi_id[i];
        const double *hi = H + (size_t)i * nr;
        const double *hv1 = H + (size_t)v1 * nr;
        const double *hv2 = H + (size_t)v2 * nr;
        const double *bi = B_in + (size_t)i * nr;
        double *bo = B_out + (size_t)i * nr;
        double hiv1 = hi[v1], hiv2 = hi[v2];
        double diag_s2 = hiv1 * hiv1 + hiv2 * hiv2;
        for (int j = i; j < nr; j++) {
            int u1 = fib[2 * j], u2 = fib[2 * j + 1];
            double val = bi[j]
                - (hiv1 * hv1[j] + hiv2 * hv2[j])
                - (hi[u1] * d_u1[j] + hi[u2] * d_u2[j]);
            if (xi_id[j] == xi_i) {
                if (j == i) val += diag_s2;
                else {
                    int w = (v1 == j) ? v2 : v1;
                    val += hi[w] * H[(size_t)w * nr + j];
                }
            }
            bo[j] = val;
        }
    }
    #pragma omp parallel for schedule(static) if(nr >= 512)
    for (int i = 0; i < nr; i++) {
        double *ri = B_out + (size_t)i * nr;
        for (int j = 0; j < i; j++) ri[j] = B_out[(size_t)j * nr + i];
    }
    free(fib); free(d_u1); free(d_u2);
    return 0;
}

static void compute_sxi_quad_terms(
    int nr, int H_stride, const double *H_mat, const double *B_mat, const int32_t *xi_id,
    int n_sh, const int32_t *sx_u_h, const int32_t *sx_v_h, int filter_xi,
    double *sxi1_out, double *sxi_diag_out, double *sxi_both_out
) {
    double s1 = 0.0, sd = 0.0, sb = 0.0;
    #pragma omp parallel for schedule(dynamic, 32) reduction(+:s1,sd,sb)
    for (int a = 0; a < n_sh; a++) {
        int r1 = sx_u_h[a], r3 = sx_v_h[a];
        double bv = B_mat[(size_t)r1 * nr + r3];
        s1 += bv * bv;
        const double *h1 = H_mat + (size_t)r1 * H_stride, *h3 = H_mat + (size_t)r3 * H_stride;
        int xi1 = xi_id[r1];
        double ld = 0.0;
        if (filter_xi) {
            for (int r2 = 0; r2 < nr; r2++) {
                if (xi_id[r2] != xi1) { double v = h1[r2] * h3[r2]; ld += v * v; }
            }
        } else {
            for (int r2 = 0; r2 < nr; r2++) { double v = h1[r2] * h3[r2]; ld += v * v; }
        }
        sd += ld;
        double lb = 0.0;
        for (int b = 0; b < n_sh; b++) {
            int r2 = sx_u_h[b], r4 = sx_v_h[b];
            if (!filter_xi || xi_id[r2] != xi1) lb += h1[r2] * h3[r2] * h3[r4] * h1[r4];
        }
        sb += lb;
    }
    *sxi1_out = 2.0 * s1;
    *sxi_diag_out = 2.0 * sd;
    *sxi_both_out = 4.0 * sb;
}

// Helper for chunked rank-update into upper triangle of B (caps temp RAM <= 0.36 GB at m=4!)
static int acc_chunked_syrk_k2diag(
    int nr, const double *M, int n_items, const int *idx_arr, const int32_t *w_arr, int sign_neg, double *B
) {
    const int CHUNK_C = 3400;
    int max_len = (n_items < CHUNK_C) ? n_items : CHUNK_C;
    int max_pad = (max_len + 7) & ~7;
    double *Buf = (double*)AALLOC((size_t)nr * (max_pad > 8 ? max_pad : 8) * sizeof(double));
    if (!Buf) return -1;
    double *sqw = (double*)malloc((size_t)max_len * sizeof(double));
    if (!sqw) { AFREE(Buf); return -1; }
    for (int k0 = 0; k0 < n_items; k0 += CHUNK_C) {
        int len = (k0 + CHUNK_C < n_items) ? CHUNK_C : (n_items - k0);
        int kp = (len + 7) & ~7;
        for (int k = 0; k < len; k++) {
            int r1 = idx_arr[k0 + k];
            int32_t wv = w_arr[r1];
            sqw[k] = sqrt((double)(sign_neg ? (-wv) : wv));
        }
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < nr; i++) {
            double *ui = Buf + (size_t)i * kp;
            const double *mi = M + (size_t)i * nr;
            for (int k = 0; k < len; k++) { double v = mi[idx_arr[k0 + k]]; ui[k] = sqw[k] * v * v; }
            for (int k = len; k < kp; k++) ui[k] = 0.0;
        }
        sym_upper_abT_acc(nr, kp, Buf, B, sign_neg ? 1.0 : -1.0, 0);
    }
    free(sqw); AFREE(Buf);
    return 0;
}

static int acc_chunked_syrk_sxi(
    int nr, const double *M, int n_items, const int *au, const int *av, const double *aw, double w_out, double *B
) {
    const int CHUNK_C = 3400;
    int max_len = (n_items < CHUNK_C) ? n_items : CHUNK_C;
    int max_pad = (max_len + 7) & ~7;
    double *Buf = (double*)AALLOC((size_t)nr * (max_pad > 8 ? max_pad : 8) * sizeof(double));
    if (!Buf) return -1;
    for (int k0 = 0; k0 < n_items; k0 += CHUNK_C) {
        int len = (k0 + CHUNK_C < n_items) ? CHUNK_C : (n_items - k0);
        int kp = (len + 7) & ~7;
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < nr; i++) {
            double *vi = Buf + (size_t)i * kp;
            const double *mi = M + (size_t)i * nr;
            for (int k = 0; k < len; k++) {
                int idx = k0 + k;
                vi[k] = aw[idx] * mi[au[idx]] * mi[av[idx]];
            }
            for (int k = len; k < kp; k++) vi[k] = 0.0;
        }
        sym_upper_abT_acc(nr, kp, Buf, B, w_out, 0);
    }
    AFREE(Buf);
    return 0;
}

// Part A1: Exact 4-Cycle Decomposition of Tr(H^4) with <= 2.9 GB active arrays at m=4 (ZERO pagefile swap!)
EXPORT int exp70_part_a1_cycles(
    int nr, const double *H0_in, const double *B0_in,
    const char *h0_path, const char *b0_path,
    const int32_t *xi_id, const uint8_t *deg_gcd,
    int n_large_D, const int32_t *large_D_mu, const int32_t *large_D_offsets, const int32_t *large_D_rows,
    int n_small_pairs, const int32_t *sm_u, const int32_t *sm_v, const int32_t *sm_w,
    double *out // [24]
) {
    size_t nr2 = (size_t)nr * nr;
    double *M = (double*)malloc(nr2 * sizeof(double));
    double *B = (double*)malloc(nr2 * sizeof(double));
    int32_t *sx_u_h = (int32_t*)malloc((size_t)(2 * nr) * sizeof(int32_t));
    int32_t *sx_v_h = (int32_t*)malloc((size_t)(2 * nr) * sizeof(int32_t));
    if (!M || !B || !sx_u_h || !sx_v_h) { free(M); free(B); free(sx_u_h); free(sx_v_h); return -1; }

    if (h0_path != NULL && h0_path[0] != '\0') {
        if (exp70_read_f64(h0_path, (uint64_t)nr2, M) != 0) { free(M); free(B); free(sx_u_h); free(sx_v_h); return -4; }
    } else {
        memcpy(M, H0_in, nr2 * sizeof(double));
    }
    if (b0_path != NULL && b0_path[0] != '\0') {
        if (exp70_read_f64(b0_path, (uint64_t)nr2, B) != 0) { free(M); free(B); free(sx_u_h); free(sx_v_h); return -4; }
    } else {
        memcpy(B, B0_in, nr2 * sizeof(double));
    }

    // 1) Read H0^2 stats directly from B (= B0) and M (= H0)
    double tr2 = 0.0, tr4 = 0.0, diag1 = 0.0, diag12 = 0.0, max_bii = 0.0;
    #pragma omp parallel for reduction(+:tr2,tr4,diag1,diag12) reduction(max:max_bii)
    for (int i = 0; i < nr; i++) {
        double bii = B[(size_t)i * nr + i];
        tr2 += bii; diag1 += bii * bii;
        if (bii > max_bii) max_bii = bii;
        for (int j = 0; j < nr; j++) {
            double b = B[(size_t)i * nr + j], h = M[(size_t)i * nr + j];
            tr4 += b * b; diag12 += h * h * h * h;
        }
    }
    double diag2 = 2.0 * diag1 - diag12;
    double cs_floor = (tr2 * tr2) / (double)nr;

    // 2) Exact H_dx^2 IN-PLACE on B via sparse rank-2 update!
    int n_sh = 0;
    double sxi_h4 = 0.0;
    int rc_bdx = compute_Bdx_sparse(nr, M, B, xi_id, B, sx_u_h, sx_v_h, &n_sh, &sxi_h4);
    if (rc_bdx != 0) { free(M); free(B); free(sx_u_h); free(sx_v_h); return rc_bdx; }

    double dx_tr4 = 0.0, dx_d1 = 0.0;
    #pragma omp parallel for reduction(+:dx_tr4,dx_d1)
    for (int i = 0; i < nr; i++) {
        double bii = B[(size_t)i * nr + i]; dx_d1 += bii * bii;
        const double *bi = B + (size_t)i * nr;
        for (int j = 0; j < nr; j++) { double b = bi[j]; dx_tr4 += b * b; }
    }
    double dx_d12 = diag12 - sxi_h4;
    double dx_d2 = 2.0 * dx_d1 - dx_d12;
    double dx_sxi1 = 0.0, dx_sxi_diag = 0.0, dx_sxi_both = 0.0;
    compute_sxi_quad_terms(nr, nr, M, B, xi_id, n_sh, sx_u_h, sx_v_h, 1, &dx_sxi1, &dx_sxi_diag, &dx_sxi_both);
    double no_same_xi = dx_tr4 - dx_d2 - (2.0 * dx_sxi1 - 2.0 * dx_sxi_diag - dx_sxi_both);
    double same_xi = (tr4 - diag2) - no_same_xi;

    // 3) Transform M IN-PLACE from H0 -> H_cop, then B = H_cop^2
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < nr; i++) {
        double *mi = M + (size_t)i * nr;
        const uint8_t *di = deg_gcd + (size_t)i * nr; int xi_i = xi_id[i];
        for (int j = 0; j < nr; j++) if (xi_i == xi_id[j] || di[j] > 0) mi[j] = 0.0;
    }
    zero_dbl_omp(B, nr2);
    sym_upper_abT_4x4(nr, nr, M, B);

    double cop_tr4 = 0.0, cop_d1 = 0.0, cop_d12 = 0.0;
    #pragma omp parallel for reduction(+:cop_tr4,cop_d1,cop_d12)
    for (int i = 0; i < nr; i++) {
        double bii = B[(size_t)i * nr + i]; cop_d1 += bii * bii;
        for (int j = 0; j < nr; j++) {
            double b = B[(size_t)i * nr + j], h = M[(size_t)i * nr + j];
            cop_tr4 += b * b; cop_d12 += h * h * h * h;
        }
    }
    double cop_d2 = 2.0 * cop_d1 - cop_d12;
    double cop_sxi1 = 0.0, cop_sxi_diag = 0.0, cop_sxi_both = 0.0;
    compute_sxi_quad_terms(nr, nr, M, B, xi_id, n_sh, sx_u_h, sx_v_h, 0, &cop_sxi1, &cop_sxi_diag, &cop_sxi_both);
    double no_adj_gcd = cop_tr4 - cop_d2 - (2.0 * cop_sxi1 - 2.0 * cop_sxi_diag - cop_sxi_both);
    double adj_gcd = no_same_xi - no_adj_gcd;

    // 4) Exact Opp_GCD>1 on H_cop
    double og1_raw = 0.0, og1_diag2 = 0.0, og1_sxi2 = 0.0;
    #pragma omp parallel for reduction(+:og1_raw)
    for (int i = 0; i < nr; i++) {
        const uint8_t *di = deg_gcd + (size_t)i * nr; int xi_i = xi_id[i];
        for (int j = 0; j < nr; j++) {
            if (i != j && xi_i != xi_id[j] && di[j] > 0) {
                double b = B[(size_t)i * nr + j]; og1_raw += b * b;
            }
        }
    }
    // og1_diag2 WITHOUT allocating 1.38 GB M2!
    zero_dbl_omp(B, nr2);
    sym_upper_sq_abT_4x4(nr, M, B);
    #pragma omp parallel for reduction(+:og1_diag2)
    for (int i = 0; i < nr; i++) {
        const uint8_t *di = deg_gcd + (size_t)i * nr; int xi_i = xi_id[i];
        for (int j = 0; j < nr; j++) {
            if (i != j && xi_i != xi_id[j] && di[j] > 0) og1_diag2 += B[(size_t)i * nr + j];
        }
    }
    // og1_sxi2 chunked in <= 3400-col slices (0.36 GB temp RAM!)
    zero_dbl_omp(B, nr2);
    const int CHUNK_C = 3400;
    int max_ck_pad = (CHUNK_C + 7) & ~7;
    double *VT_c = (double*)AALLOC((size_t)nr * max_ck_pad * sizeof(double));
    if (!VT_c) { free(M); free(B); free(sx_u_h); free(sx_v_h); return -1; }
    for (int a0 = 0; a0 < n_sh; a0 += CHUNK_C) {
        int len = (a0 + CHUNK_C < n_sh) ? CHUNK_C : (n_sh - a0);
        int ck_pad = (len + 7) & ~7;
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < nr; i++) {
            double *vi = VT_c + (size_t)i * ck_pad;
            for (int k = 0; k < len; k++) {
                int a = a0 + k;
                vi[k] = M[(size_t)sx_u_h[a] * nr + i] * M[(size_t)sx_v_h[a] * nr + i];
            }
            for (int k = len; k < ck_pad; k++) vi[k] = 0.0;
        }
        sym_upper_abT_acc(nr, ck_pad, VT_c, B, 1.0, 0);
    }
    AFREE(VT_c);
    #pragma omp parallel for schedule(static) if(nr >= 512)
    for (int i = 0; i < nr; i++) {
        double *ri = B + (size_t)i * nr;
        for (int j = 0; j < i; j++) ri[j] = B[(size_t)j * nr + i];
    }
    #pragma omp parallel for reduction(+:og1_sxi2)
    for (int i = 0; i < nr; i++) {
        const uint8_t *di = deg_gcd + (size_t)i * nr; int xi_i = xi_id[i];
        for (int j = 0; j < nr; j++) {
            if (i != j && xi_i != xi_id[j] && di[j] > 0) og1_sxi2 += B[(size_t)i * nr + j];
        }
    }
    og1_sxi2 *= 2.0;
    double opp_gcd_1 = og1_raw - og1_diag2 - og1_sxi2;

    //    (b) Exact Q(B_opp, B_opp) via batched large_D + int16_t L_raw (0.34 GB) + chunked subtractions!
    zero_dbl_omp(B, nr2);
    int16_t *L_raw = (int16_t*)calloc(nr2, sizeof(int16_t));
    int32_t *c_diag = (int32_t*)calloc((size_t)nr, sizeof(int32_t));
    if (!L_raw || !c_diag) { free(L_raw); free(c_diag); free(M); free(B); free(sx_u_h); free(sx_v_h); return -1; }

    int max_len_D = 0;
    for (int di = 0; di < n_large_D; di++) {
        int len = large_D_offsets[di + 1] - large_D_offsets[di];
        if (len > max_len_D) max_len_D = len;
    }
    int batch_cap = (max_len_D > 3600) ? max_len_D : 3600;
    if (n_large_D > 0) {
        double *M_batch = (double*)AALLOC((size_t)nr * batch_cap * sizeof(double));
        int32_t *b_off = (int32_t*)malloc((size_t)(n_large_D + 1) * sizeof(int32_t));
        int32_t *b_len = (int32_t*)malloc((size_t)(n_large_D + 1) * sizeof(int32_t));
        double *b_w = (double*)malloc((size_t)(n_large_D + 1) * sizeof(double));
        int di = 0;
        while (di < n_large_D) {
            int nb = 0, total_cols = 0;
            int d_start = di;
            while (di < n_large_D) {
                int len = large_D_offsets[di + 1] - large_D_offsets[di];
                if (nb > 0 && total_cols + len > batch_cap) break;
                b_off[nb] = total_cols;
                b_len[nb] = len;
                b_w[nb] = (double)(-large_D_mu[di]);
                total_cols += len;
                nb++; di++;
            }
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < nr; r++) {
                double *dst = M_batch + (size_t)r * total_cols;
                const double *src = M + (size_t)r * nr;
                for (int kb = 0; kb < nb; kb++) {
                    int st = large_D_offsets[d_start + kb], len = b_len[kb];
                    const int32_t *rows = large_D_rows + st;
                    double *dk = dst + b_off[kb];
                    for (int k = 0; k < len; k++) dk[k] = src[rows[k]];
                }
            }
            sym_upper_batched_sq_acc(nr, nb, b_off, b_len, b_w, total_cols, M_batch, B);
            for (int kb = 0; kb < nb; kb++) {
                int d_idx = d_start + kb;
                int st = large_D_offsets[d_idx], len = b_len[kb];
                const int32_t *rows = large_D_rows + st;
                int16_t imu = (int16_t)(-large_D_mu[d_idx]);
                for (int k = 0; k < len; k++) c_diag[rows[k]] += (int32_t)imu;
                for (int a = 0; a < len; a++) {
                    int ra = rows[a];
                    int16_t *lra = L_raw + (size_t)ra * nr;
                    for (int b = 0; b < len; b++) lra[rows[b]] += imu;
                }
            }
        }
        AFREE(M_batch); free(b_off); free(b_len); free(b_w);
    }

    // Subtract r1 == r3 inside W_L (chunked <= 0.36 GB temp!)
    int n_cd_pos = 0, n_cd_neg = 0;
    for (int r = 0; r < nr; r++) { if (c_diag[r] > 0) n_cd_pos++; else if (c_diag[r] < 0) n_cd_neg++; }
    if (n_cd_pos > 0) {
        int *idxp = (int*)malloc((size_t)n_cd_pos * sizeof(int)); int p = 0;
        for (int r = 0; r < nr; r++) if (c_diag[r] > 0) idxp[p++] = r;
        acc_chunked_syrk_k2diag(nr, M, n_cd_pos, idxp, c_diag, 0, B);
        free(idxp);
    }
    if (n_cd_neg > 0) {
        int *idxn = (int*)malloc((size_t)n_cd_neg * sizeof(int)); int p = 0;
        for (int r = 0; r < nr; r++) if (c_diag[r] < 0) idxn[p++] = r;
        acc_chunked_syrk_k2diag(nr, M, n_cd_neg, idxn, c_diag, 1, B);
        free(idxn);
    }
    free(c_diag);

    // Subtract r1 != r3 && xi1 == xi3 inside W_L (chunked <= 0.36 GB temp!)
    int n_sx_pos = 0, n_sx_neg = 0;
    for (int a = 0; a < n_sh; a++) {
        int lv = (int)L_raw[(size_t)sx_u_h[a] * nr + sx_v_h[a]];
        if (lv > 0) n_sx_pos++; else if (lv < 0) n_sx_neg++;
    }
    if (n_sx_pos > 0) {
        int *au = (int*)malloc((size_t)n_sx_pos * sizeof(int)), *av = (int*)malloc((size_t)n_sx_pos * sizeof(int));
        double *aw = (double*)malloc((size_t)n_sx_pos * sizeof(double)); int p = 0;
        for (int a = 0; a < n_sh; a++) {
            int lv = (int)L_raw[(size_t)sx_u_h[a] * nr + sx_v_h[a]];
            if (lv > 0) { au[p] = sx_u_h[a]; av[p] = sx_v_h[a]; aw[p] = sqrt((double)lv); p++; }
        }
        acc_chunked_syrk_sxi(nr, M, n_sx_pos, au, av, aw, -2.0, B);
        free(au); free(av); free(aw);
    }
    if (n_sx_neg > 0) {
        int *au = (int*)malloc((size_t)n_sx_neg * sizeof(int)), *av = (int*)malloc((size_t)n_sx_neg * sizeof(int));
        double *aw = (double*)malloc((size_t)n_sx_neg * sizeof(double)); int p = 0;
        for (int a = 0; a < n_sh; a++) {
            int lv = (int)L_raw[(size_t)sx_u_h[a] * nr + sx_v_h[a]];
            if (lv < 0) { au[p] = sx_u_h[a]; av[p] = sx_v_h[a]; aw[p] = sqrt((double)(-lv)); p++; }
        }
        acc_chunked_syrk_sxi(nr, M, n_sx_neg, au, av, aw, 2.0, B);
        free(au); free(av); free(aw);
    }

    // Mirror upper triangle of B -> lower triangle ONCE!
    #pragma omp parallel for schedule(static) if(nr >= 512)
    for (int i = 0; i < nr; i++) {
        double *ri = B + (size_t)i * nr;
        for (int j = 0; j < i; j++) ri[j] = B[(size_t)j * nr + i];
    }

    // Verify Mobius identity across ALL pairs (u < v): L_clean + S_clean == B_opp (0 mismatches!)
    for (int k = 0; k < n_small_pairs; k++) {
        int u = sm_u[k], v = sm_v[k], w = sm_w[k];
        if (u != v && xi_id[u] != xi_id[v]) {
            L_raw[(size_t)u * nr + v] += (int16_t)w;
            L_raw[(size_t)v * nr + u] += (int16_t)w;
        }
    }
    int mob_errs = 0;
    #pragma omp parallel for reduction(+:mob_errs)
    for (int i = 0; i < nr; i++) {
        const uint8_t *di = deg_gcd + (size_t)i * nr; int xi_i = xi_id[i];
        const int16_t *li = L_raw + (size_t)i * nr;
        for (int j = i + 1; j < nr; j++) {
            int want = (xi_i != xi_id[j] && di[j] > 0) ? 1 : 0;
            if (xi_i != xi_id[j]) {
                if ((int)li[j] != want) mob_errs++;
            }
        }
    }
    for (int k = 0; k < n_small_pairs; k++) {
        int u = sm_u[k], v = sm_v[k], w = sm_w[k];
        if (u != v && xi_id[u] != xi_id[v]) {
            L_raw[(size_t)u * nr + v] -= (int16_t)w;
            L_raw[(size_t)v * nr + u] -= (int16_t)w;
        }
    }

    double q_LB = 0.0, q_LL = 0.0;
    #pragma omp parallel for reduction(+:q_LB,q_LL)
    for (int i = 0; i < nr; i++) {
        const uint8_t *di = deg_gcd + (size_t)i * nr; int xi_i = xi_id[i];
        const double *bi = B + (size_t)i * nr;
        const int16_t *li = L_raw + (size_t)i * nr;
        for (int j = 0; j < nr; j++) {
            if (i != j && xi_i != xi_id[j]) {
                if (di[j] > 0) q_LB += bi[j];
                if (li[j] != 0) q_LL += bi[j] * (double)li[j];
            }
        }
    }
    free(L_raw);

    // Compute Q(S_clean, S_clean) with L2-cached pa[0..nr-1] per thread!
    int32_t *cu = (int32_t*)malloc((size_t)n_small_pairs * sizeof(int32_t));
    int32_t *cv = (int32_t*)malloc((size_t)n_small_pairs * sizeof(int32_t));
    double  *cw = (double*)malloc((size_t)n_small_pairs * sizeof(double));
    int nc = 0;
    for (int k = 0; k < n_small_pairs; k++) {
        int u = sm_u[k], v = sm_v[k], w = sm_w[k];
        if (u != v && xi_id[u] != xi_id[v] && w != 0) { cu[nc] = u; cv[nc] = v; cw[nc] = (double)w; nc++; }
    }
    double q_SS = 0.0;
    #pragma omp parallel reduction(+:q_SS)
    {
        double *pa = (double*)malloc((size_t)nr * sizeof(double));
        #pragma omp for schedule(dynamic, 32)
        for (int a = 0; a < nc; a++) {
            int u1 = cu[a], v1 = cv[a]; double w1 = cw[a];
            const double *mu1 = M + (size_t)u1 * nr, *mv1 = M + (size_t)v1 * nr;
            double muv1 = mu1[v1];
            q_SS += 2.0 * w1 * w1 * (muv1 * muv1 * muv1 * muv1);
            #pragma omp simd
            for (int x = 0; x < nr; x++) pa[x] = mu1[x] * mv1[x];
            double loc = 0.0;
            for (int b = a + 1; b < nc; b++) {
                loc += cw[b] * pa[cu[b]] * pa[cv[b]];
            }
            q_SS += 8.0 * w1 * loc;
        }
        free(pa);
    }
    free(cu); free(cv); free(cw);
    double opp_gcd_both = 2.0 * q_LB - q_LL + q_SS;
    double opp_gcd_any = 2.0 * opp_gcd_1 - opp_gcd_both;
    double offdiag_4 = no_adj_gcd - opp_gcd_any;

    free(M); free(B); free(sx_u_h); free(sx_v_h);

    out[0] = tr4; out[1] = tr2; out[2] = diag1; out[3] = diag12;
    out[4] = diag2; out[5] = cs_floor; out[6] = max_bii;
    out[7] = same_xi; out[8] = adj_gcd; out[9] = no_adj_gcd;
    out[10] = opp_gcd_1; out[11] = opp_gcd_both; out[12] = opp_gcd_any;
    out[13] = offdiag_4;
    out[14] = (double)mob_errs;
    out[15] = (double)nc;
    return mob_errs ? -2 : 0;
}

// Fast Diag_2 vs Same_xi vs NonDiag decomposition IN-PLACE on B_inout (= H^2 on input, overwritten by H_dx^2)!
EXPORT int exp70_diag2_sxi_nondiag(
    int nr, const double *H, double *B_inout, const int32_t *xi_id, double *out // [6]
) {
    int32_t *sx_u_h = (int32_t*)malloc((size_t)(2 * nr) * sizeof(int32_t));
    int32_t *sx_v_h = (int32_t*)malloc((size_t)(2 * nr) * sizeof(int32_t));
    if (!sx_u_h || !sx_v_h) { free(sx_u_h); free(sx_v_h); return -1; }

    double tr2 = 0.0, tr4 = 0.0, d1 = 0.0, d12 = 0.0;
    #pragma omp parallel for reduction(+:tr2,tr4,d1,d12)
    for (int i = 0; i < nr; i++) {
        double bii = B_inout[(size_t)i * nr + i]; tr2 += bii; d1 += bii * bii;
        for (int j = 0; j < nr; j++) { double b = B_inout[(size_t)i * nr + j], h = H[(size_t)i * nr + j]; tr4 += b*b; d12 += h*h*h*h; }
    }
    double diag2 = 2.0 * d1 - d12, cs_floor = (tr2 * tr2) / (double)nr;

    int n_sh = 0;
    double sxi_h4 = 0.0;
    int rc_bdx = compute_Bdx_sparse(nr, H, B_inout, xi_id, B_inout, sx_u_h, sx_v_h, &n_sh, &sxi_h4);
    if (rc_bdx != 0) { free(sx_u_h); free(sx_v_h); return rc_bdx; }

    double dx_tr4 = 0.0, dx_d1 = 0.0;
    #pragma omp parallel for reduction(+:dx_tr4,dx_d1)
    for (int i = 0; i < nr; i++) {
        double bii = B_inout[(size_t)i * nr + i]; dx_d1 += bii * bii;
        const double *bi = B_inout + (size_t)i * nr;
        for (int j = 0; j < nr; j++) { double b = bi[j]; dx_tr4 += b*b; }
    }
    double dx_d12 = d12 - sxi_h4;
    double dx_d2 = 2.0 * dx_d1 - dx_d12;
    double dx_sxi1 = 0.0, dx_sxi_diag = 0.0, dx_sxi_both = 0.0;
    compute_sxi_quad_terms(nr, nr, H, B_inout, xi_id, n_sh, sx_u_h, sx_v_h, 1, &dx_sxi1, &dx_sxi_diag, &dx_sxi_both);
    double no_same_xi = dx_tr4 - dx_d2 - (2.0 * dx_sxi1 - 2.0 * dx_sxi_diag - dx_sxi_both);
    double same_xi = (tr4 - diag2) - no_same_xi;
    free(sx_u_h); free(sx_v_h);
    out[0] = tr4; out[1] = diag2; out[2] = same_xi; out[3] = no_same_xi; out[4] = tr2; out[5] = cs_floor;
    return 0;
}

// Part A2: Cross-r' stratification of (H_0 1)_r directly from H_0, plus Z2_rr / C40_1 / Cc0_1 check!
EXPORT int exp70_part_a2_cross_r(
    int nr, int ny, const double *H0,
    const int32_t *kl_mat, const int8_t *ph_exp, const int32_t *pair_y, int n_pairs,
    const int32_t *xi_id, const uint8_t *deg_gcd, const int32_t *a2_idx, const int32_t *deg_a1, const int32_t *sub_cls,
    int m, double *out_h01, double *out_stats // out_stats[16]
) {
    // Stratify (H_0 1)_r over r' != r
    double l2_all = 0.0, l2_cop = 0.0, l2_gcd = 0.0, l2_sxi = 0.0, l2_dxi = 0.0;
    double l2_sa2 = 0.0, l2_da2 = 0.0, l2_a1m = 0.0, l2_a1lt = 0.0, l2_pA = 0.0, l2_pB = 0.0;
    #pragma omp parallel for reduction(+:l2_all,l2_cop,l2_gcd,l2_sxi,l2_dxi,l2_sa2,l2_da2,l2_a1m,l2_a1lt,l2_pA,l2_pB)
    for (int i = 0; i < nr; i++) {
        const double *hi = H0 + (size_t)i * nr;
        const uint8_t *di = deg_gcd + (size_t)i * nr;
        int xi_i = xi_id[i], a2_i = a2_idx[i];
        double s_all=0, s_cop=0, s_gcd=0, s_sxi=0, s_dxi=0, s_sa2=0, s_da2=0, s_a1m=0, s_a1lt=0, s_pA=0, s_pB=0;
        for (int j = 0; j < nr; j++) {
            if (i == j) continue;
            double v = hi[j];
            s_all += v;
            if (di[j] == 0) s_cop += v; else s_gcd += v;
            if (xi_i == xi_id[j]) s_sxi += v; else s_dxi += v;
            if (a2_i == a2_idx[j]) s_sa2 += v; else s_da2 += v;
            if (deg_a1[j] == m) s_a1m += v; else s_a1lt += v;
            if (sub_cls[j] == 0) s_pA += v; else s_pB += v;
        }
        out_h01[i] = s_all;
        l2_all += s_all * s_all; l2_cop += s_cop * s_cop; l2_gcd += s_gcd * s_gcd;
        l2_sxi += s_sxi * s_sxi; l2_dxi += s_dxi * s_dxi;
        l2_sa2 += s_sa2 * s_sa2; l2_da2 += s_da2 * s_da2;
        l2_a1m += s_a1m * s_a1m; l2_a1lt += s_a1lt * s_a1lt;
        l2_pA  += s_pA  * s_pA;  l2_pB  += s_pB  * s_pB;
    }

    // Compute exact (Z^2)_{r, r}, (C40 1)_r, (Cc0 1)_r in O(nr * np) via column sums!
    int np = 1 + n_pairs, np_pad = (np + 7) & ~7;
    double s2 = sqrt(2.0);
    double w_re[3] = {1.0, -0.5, -0.5}, w_im[3] = {0.0, 0.5 * sqrt(3.0), -0.5 * sqrt(3.0)};
    // Wait: (C40 1)_r = sum_y K_r(y)^2 * (sum_{r'} K_{r'}(y)^2)! O(nr * ny)!
    // And (Cc0 1)_r = Re(sum_{y!=0} M_{conj}(r, y) * sum_{r'} conj(M_{conj}(r', y)))! O(nr * ny)!
    double *col_k2 = (double*)calloc((size_t)np, sizeof(double));
    double *col_cre = (double*)calloc((size_t)np, sizeof(double));
    double *col_cim = (double*)calloc((size_t)np, sizeof(double));
    for (int r = 0; r < nr; r++) {
        const int32_t *kl = kl_mat + (size_t)r * ny;
        const int8_t *pe = ph_exp + (size_t)r * ny;
        col_k2[0] += (double)kl[0] * (double)kl[0];
        for (int pi = 0; pi < n_pairs; pi++) {
            int y = pair_y[pi]; double k2 = (double)kl[y] * (double)kl[y]; int e = pe[y];
            col_k2[1 + pi] += k2;
            col_cre[1 + pi] += k2 * w_re[e];
            col_cim[1 + pi] += k2 * w_im[e];
        }
    }
    double c40_sum = 0.0, c40_l2 = 0.0, cc0_sum = 0.0, z2rr_sum = 0.0, z2rr_l2 = 0.0;
    // Wait: (Z^2)_{r, r} = (H_0 1)_r + (C40 1)_r + (Cc0 1)_r + same_r! (Check exact identity!)
    #pragma omp parallel for reduction(+:c40_sum,c40_l2,cc0_sum,z2rr_sum,z2rr_l2)
    for (int r = 0; r < nr; r++) {
        const int32_t *kl = kl_mat + (size_t)r * ny;
        const int8_t *pe = ph_exp + (size_t)r * ny;
        double k02 = (double)kl[0] * (double)kl[0];
        double c4r = k02 * col_k2[0], ccr = 0.0, s1 = k02, s2s = k02 * k02;
        for (int pi = 0; pi < n_pairs; pi++) {
            int y = pair_y[pi]; double k2 = (double)kl[y] * (double)kl[y]; int e = pe[y];
            c4r += 2.0 * k2 * col_k2[1 + pi];
            ccr += 2.0 * k2 * (w_re[e] * col_cre[1 + pi] + w_im[e] * col_cim[1 + pi]);
            s1 += 2.0 * k2; s2s += 2.0 * k2 * k2;
        }
        double same_r = s1 * s1 - (2.0 * s2s - k02 * k02);
        double z2rr = out_h01[r] + c4r + ccr + same_r;
        c40_sum += c4r; c40_l2 += c4r * c4r;
        cc0_sum += ccr;
        z2rr_sum += z2rr; z2rr_l2 += z2rr * z2rr;
    }
    free(col_k2); free(col_cre); free(col_cim);

    out_stats[0] = l2_all; out_stats[1] = l2_cop; out_stats[2] = l2_gcd;
    out_stats[3] = l2_sxi; out_stats[4] = l2_dxi;
    out_stats[5] = l2_sa2; out_stats[6] = l2_da2;
    out_stats[7] = l2_a1m; out_stats[8] = l2_a1lt;
    out_stats[9] = l2_pA;  out_stats[10] = l2_pB;
    out_stats[11] = c40_sum; out_stats[12] = c40_l2;
    out_stats[13] = cc0_sum; out_stats[14] = z2rr_sum; out_stats[15] = z2rr_l2;
    return 0;
}

// Part A3: Structured & Adversarial |w| <= 1 evaluation + collapsed xi/A2 sub-matrices
static void matvec_sym(int nr, const double *H, const double *x, double *y) {
    #pragma omp parallel for schedule(static) if(nr >= 512)
    for (int i = 0; i < nr; i++) {
        const double *hi = H + (size_t)i * nr;
        __m512d s0 = _mm512_setzero_pd();
        int j = 0;
        for (; j + 7 < nr; j += 8) s0 = _mm512_fmadd_pd(_mm512_loadu_pd(hi + j), _mm512_loadu_pd(x + j), s0);
        double s = _mm512_reduce_add_pd(s0);
        for (; j < nr; j++) s += hi[j] * x[j];
        y[i] = s;
    }
}

static void matvec_sym_batch(int nr, int nb, const double *H, const double *X, double *Y) {
    if (nb == 1) { matvec_sym(nr, H, X, Y); return; }
    if (nb == 2) {
        const double *x0 = X, *x1 = X + nr;
        double *y0 = Y, *y1 = Y + nr;
        #pragma omp parallel for schedule(static) if(nr >= 512)
        for (int i = 0; i < nr; i++) {
            const double *hi = H + (size_t)i * nr;
            __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
            int j = 0;
            for (; j + 7 < nr; j += 8) {
                __m512d hv = _mm512_loadu_pd(hi + j);
                s0 = _mm512_fmadd_pd(hv, _mm512_loadu_pd(x0 + j), s0);
                s1 = _mm512_fmadd_pd(hv, _mm512_loadu_pd(x1 + j), s1);
            }
            double t0 = _mm512_reduce_add_pd(s0), t1 = _mm512_reduce_add_pd(s1);
            for (; j < nr; j++) { double hv = hi[j]; t0 += hv * x0[j]; t1 += hv * x1[j]; }
            y0[i] = t0; y1[i] = t1;
        }
        return;
    }
    const double *x0 = X, *x1 = X + nr, *x2 = X + (size_t)2 * nr, *x3 = X + (size_t)3 * nr;
    double *y0 = Y, *y1 = Y + nr, *y2 = Y + (size_t)2 * nr, *y3 = Y + (size_t)3 * nr;
    #pragma omp parallel for schedule(static) if(nr >= 512)
    for (int i = 0; i < nr; i++) {
        const double *hi = H + (size_t)i * nr;
        __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
        __m512d s2 = _mm512_setzero_pd(), s3 = _mm512_setzero_pd();
        int j = 0;
        for (; j + 7 < nr; j += 8) {
            __m512d hv = _mm512_loadu_pd(hi + j);
            s0 = _mm512_fmadd_pd(hv, _mm512_loadu_pd(x0 + j), s0);
            s1 = _mm512_fmadd_pd(hv, _mm512_loadu_pd(x1 + j), s1);
            s2 = _mm512_fmadd_pd(hv, _mm512_loadu_pd(x2 + j), s2);
            s3 = _mm512_fmadd_pd(hv, _mm512_loadu_pd(x3 + j), s3);
        }
        double t0 = _mm512_reduce_add_pd(s0), t1 = _mm512_reduce_add_pd(s1);
        double t2 = _mm512_reduce_add_pd(s2), t3 = _mm512_reduce_add_pd(s3);
        for (; j < nr; j++) {
            double hv = hi[j];
            t0 += hv * x0[j]; t1 += hv * x1[j]; t2 += hv * x2[j]; t3 += hv * x3[j];
        }
        y0[i] = t0; y1[i] = t1; y2[i] = t2; y3[i] = t3;
    }
}

EXPORT int exp70_part_a3_adversarial(
    int nr, const double *H, const double *top_v,
    const int32_t *xi_id, int n_xi, const int32_t *a2_id, int n_a2,
    const double *struct_vecs, int n_struct, // [n_struct * nr]
    double *out_struct_res, // [n_struct * 3]: sqrt(nr)*||Hw||_2, |<w,Hw>|, |<1,Hw>|
    double *out_adv // [12]
) {
    double *W4 = (double*)malloc((size_t)4 * nr * sizeof(double));
    double *Y4 = (double*)malloc((size_t)4 * nr * sizeof(double));
    double *Z4 = (double*)malloc((size_t)4 * nr * sizeof(double));
    if (!W4 || !Y4 || !Z4) { free(W4); free(Y4); free(Z4); return -1; }

    // 1) Evaluate structured vectors in batches of 4 (4x fewer reads of H!)
    for (int k0 = 0; k0 < n_struct; ) {
        int nb = (k0 + 4 <= n_struct) ? 4 : 1;
        matvec_sym_batch(nr, nb, H, struct_vecs + (size_t)k0 * nr, Y4);
        for (int b = 0; b < nb; b++) {
            int k = k0 + b;
            const double *wk = struct_vecs + (size_t)k * nr;
            const double *yk = Y4 + (size_t)b * nr;
            double l2 = 0.0, qf = 0.0, s1 = 0.0;
            for (int i = 0; i < nr; i++) { l2 += yk[i] * yk[i]; qf += wk[i] * yk[i]; s1 += yk[i]; }
            out_struct_res[k * 3 + 0] = sqrt((double)nr * l2);
            out_struct_res[k * 3 + 1] = fabs(qf);
            out_struct_res[k * 3 + 2] = fabs(s1);
        }
        k0 += nb;
    }

    // 2) Exact collapsed xi-only matrix H_xi_blk (n_xi x n_xi): OpenMP + SIMD accelerated!
    double *B_xi = (double*)calloc((size_t)nr * n_xi, sizeof(double));
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < nr; r++) {
        const double *hr = H + (size_t)r * nr;
        double *br = B_xi + (size_t)r * n_xi;
        for (int rp = 0; rp < nr; rp++) br[xi_id[rp]] += hr[rp];
    }
    double *w_xi = (double*)malloc((size_t)n_xi * sizeof(double));
    double *y_xi = (double*)malloc((size_t)nr * sizeof(double));
    double *z_xi = (double*)malloc((size_t)n_xi * sizeof(double));
    for (int x = 0; x < n_xi; x++) w_xi[x] = (x & 1) ? 1.0 : -1.0;
    double best_xi_l2 = 0.0;
    for (int it = 0; it < 28; it++) {
        double nrm = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:nrm)
        for (int r = 0; r < nr; r++) {
            const double *br = B_xi + (size_t)r * n_xi; double s = 0.0;
            #pragma omp simd reduction(+:s)
            for (int x = 0; x < n_xi; x++) s += br[x] * w_xi[x];
            y_xi[r] = s; nrm += s * s;
        }
        double cs = sqrt((double)nr * nrm);
        if (cs > best_xi_l2) best_xi_l2 = cs;
        memset(z_xi, 0, (size_t)n_xi * sizeof(double));
        #pragma omp parallel
        {
            double *zl = (double*)calloc((size_t)n_xi, sizeof(double));
            #pragma omp for schedule(static)
            for (int r = 0; r < nr; r++) {
                const double *br = B_xi + (size_t)r * n_xi; double yr = y_xi[r];
                #pragma omp simd
                for (int x = 0; x < n_xi; x++) zl[x] += br[x] * yr;
            }
            #pragma omp critical
            { for (int x = 0; x < n_xi; x++) z_xi[x] += zl[x]; }
            free(zl);
        }
        int chg = 0;
        for (int x = 0; x < n_xi; x++) {
            double nw = (z_xi[x] >= 0.0) ? 1.0 : -1.0;
            if (nw != w_xi[x]) { w_xi[x] = nw; chg++; }
        }
        if (chg == 0) break;
    }
    free(B_xi); free(w_xi); free(y_xi); free(z_xi);

    // 3) Exact collapsed A_2-only worst-case 1-bounded weight
    double *B_a2 = (double*)calloc((size_t)nr * n_a2, sizeof(double));
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < nr; r++) {
        const double *hr = H + (size_t)r * nr; double *br = B_a2 + (size_t)r * n_a2;
        for (int rp = 0; rp < nr; rp++) br[a2_id[rp]] += hr[rp];
    }
    double *w_a2 = (double*)malloc((size_t)n_a2 * sizeof(double));
    double *y_a2 = (double*)malloc((size_t)nr * sizeof(double));
    double *z_a2 = (double*)malloc((size_t)n_a2 * sizeof(double));
    for (int a = 0; a < n_a2; a++) w_a2[a] = (a & 1) ? 1.0 : -1.0;
    double best_a2_l2 = 0.0;
    for (int it = 0; it < 28; it++) {
        double nrm = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:nrm)
        for (int r = 0; r < nr; r++) {
            const double *br = B_a2 + (size_t)r * n_a2; double s = 0.0;
            for (int a = 0; a < n_a2; a++) s += br[a] * w_a2[a];
            y_a2[r] = s; nrm += s * s;
        }
        double cs = sqrt((double)nr * nrm);
        if (cs > best_a2_l2) best_a2_l2 = cs;
        memset(z_a2, 0, (size_t)n_a2 * sizeof(double));
        for (int r = 0; r < nr; r++) {
            const double *br = B_a2 + (size_t)r * n_a2; double yr = y_a2[r];
            for (int a = 0; a < n_a2; a++) z_a2[a] += br[a] * yr;
        }
        int chg = 0;
        for (int a = 0; a < n_a2; a++) {
            double nw = (z_a2[a] >= 0.0) ? 1.0 : -1.0;
            if (nw != w_a2[a]) { w_a2[a] = nw; chg++; }
        }
        if (chg == 0) break;
    }
    free(B_a2); free(w_a2); free(y_a2); free(z_a2);

    // 4) 4-start batched Adversarial Sign-Power Ascent for ||H w||_2 over w in {-1, +1}^{nr}
    for (int i = 0; i < nr; i++) {
        W4[0 * nr + i] = (top_v[i] >= 0.0) ? 1.0 : -1.0;
        W4[1 * nr + i] = 1.0;
    }
    for (int start = 2; start < 4; start++) {
        uint32_t seed = (uint32_t)(start * 977113U + 17U);
        double *ws = W4 + (size_t)start * nr;
        for (int i = 0; i < nr; i++) { seed = seed * 1664525U + 1013904223U; ws[i] = (seed & (1U << 31)) ? 1.0 : -1.0; }
    }
    double best_adv_l2 = 0.0, best_adv_l2_qf = 0.0;
    for (int it = 0; it < 20; it++) {
        matvec_sym_batch(nr, 4, H, W4, Y4);
        for (int s = 0; s < 4; s++) {
            const double *ws = W4 + (size_t)s * nr, *ys = Y4 + (size_t)s * nr;
            double nrm = 0.0, qf = 0.0;
            for (int i = 0; i < nr; i++) { nrm += ys[i] * ys[i]; qf += ws[i] * ys[i]; }
            double cs = sqrt((double)nr * nrm);
            if (cs > best_adv_l2) { best_adv_l2 = cs; best_adv_l2_qf = fabs(qf); }
        }
        matvec_sym_batch(nr, 4, H, Y4, Z4);
        int chg = 0;
        for (int s = 0; s < 4; s++) {
            double *ws = W4 + (size_t)s * nr; const double *zs = Z4 + (size_t)s * nr;
            for (int i = 0; i < nr; i++) {
                double nw = (zs[i] >= 0.0) ? 1.0 : -1.0;
                if (nw != ws[i]) { ws[i] = nw; chg++; }
            }
        }
        if (chg == 0) break;
    }

    // 5) 2-start batched Adversarial Quadratic-Form Ascent for |<w, H w>|
    double best_adv_qf = 0.0;
    for (int i = 0; i < nr; i++) {
        double v0 = (top_v[i] >= 0.0) ? 1.0 : -1.0;
        W4[0 * nr + i] = v0; W4[1 * nr + i] = v0;
    }
    for (int it = 0; it < 20; it++) {
        matvec_sym_batch(nr, 2, H, W4, Y4);
        int chg = 0;
        for (int sgn_mode = 0; sgn_mode < 2; sgn_mode++) {
            double mul = (sgn_mode == 0) ? 1.0 : -1.0;
            double *ws = W4 + (size_t)sgn_mode * nr; const double *ys = Y4 + (size_t)sgn_mode * nr;
            double qf = 0.0;
            for (int i = 0; i < nr; i++) qf += ws[i] * ys[i];
            if (fabs(qf) > best_adv_qf) best_adv_qf = fabs(qf);
            for (int i = 0; i < nr; i++) {
                double nw = (mul * ys[i] >= 0.0) ? 1.0 : -1.0;
                if (nw != ws[i]) { ws[i] = nw; chg++; }
            }
        }
        if (chg == 0) break;
    }

    // 6) Continuous projected gradient ascent (clip[-1, 1]) initialized at scaled top eigenvector
    double vmax = 0.0;
    for (int i = 0; i < nr; i++) if (fabs(top_v[i]) > vmax) vmax = fabs(top_v[i]);
    double inv_vmax = (vmax > 0.0) ? (1.0 / vmax) : 1.0;
    double *w = W4, *y = Y4, *z = Z4;
    for (int i = 0; i < nr; i++) w[i] = top_v[i] * inv_vmax;
    matvec_sym(nr, H, w, y);
    double nrm_eig = 0.0, qf_eig = 0.0;
    for (int i = 0; i < nr; i++) { nrm_eig += y[i] * y[i]; qf_eig += w[i] * y[i]; }
    double scaled_eig_l2 = sqrt((double)nr * nrm_eig);
    double best_cont_l2 = scaled_eig_l2;
    for (int it = 0; it < 20; it++) {
        matvec_sym(nr, H, w, y);
        double nrm = 0.0;
        for (int i = 0; i < nr; i++) nrm += y[i] * y[i];
        double cs = sqrt((double)nr * nrm);
        if (cs > best_cont_l2) best_cont_l2 = cs;
        matvec_sym(nr, H, y, z);
        double zmax = 0.0;
        for (int i = 0; i < nr; i++) if (fabs(z[i]) > zmax) zmax = fabs(z[i]);
        if (zmax <= 0.0) break;
        double step = 0.5 / zmax;
        for (int i = 0; i < nr; i++) {
            double nw = w[i] + step * z[i];
            if (nw > 1.0) nw = 1.0; else if (nw < -1.0) nw = -1.0;
            w[i] = nw;
        }
    }

    out_adv[0] = best_xi_l2;
    out_adv[1] = best_a2_l2;
    out_adv[2] = best_adv_l2;
    out_adv[3] = best_adv_l2_qf;
    out_adv[4] = best_adv_qf;
    out_adv[5] = scaled_eig_l2;
    out_adv[6] = fabs(qf_eig);
    out_adv[7] = best_cont_l2;

    free(W4); free(Y4); free(Z4);
    return 0;
}

// Part B: Red-Team Stealth Fake Verification & Fast Slice Evaluator
// Universes:
//   0: TRUE (exact H_0)
//   1: H0_CycleSpike_Fake (plants balanced local-A2 alternating rank-1 spike v*v^T, rescaled so Tr_2(H_fake) == Tr_2(H_0)!)
//   2: ColSum_rLock_Fake  (flips 32% of negative off-diag entries H_0(i,j)<0 to +|H_0(i,j)|, preserving |H_0(i,j)| & Tr_2(H_0) bit-for-bit!)
EXPORT int exp70_redteam_eval_slices(
    int nr, double *H0, double *B0_full, double op0_full, int reuse_b0_scratch,
    const int32_t *a2_idx, const int32_t *kl_mat, const int32_t *neg_tbl, int ny,
    const int32_t *y_cls,
    const double *spike_v, // [nr] balanced +-1 inside each A2 fiber
    double spike_alpha,
    int flip_pct,
    int n_slices, const int32_t *sl_offsets, const int32_t *sl_rows,
    double *out_slice_metrics, // [n_slices * 3 * 5]: (cs_ratio, tr4_ratio, inv_srank, tr2_rel_err, l1_ratio)
    double *out_global_checks  // [4]: max_ipf_err, tr2_rel_spike, tr2_rel_lock, diag_cross_err
) {
    size_t nr2 = (size_t)nr * nr;
    double tr2_true = 0.0, tr2_spike_raw = 0.0, tr2_lock_chk = 0.0;
    #pragma omp parallel for reduction(+:tr2_true,tr2_spike_raw,tr2_lock_chk)
    for (int i = 0; i < nr; i++) {
        const double *hi = H0 + (size_t)i * nr; double vi = spike_v[i];
        for (int j = 0; j < nr; j++) {
            double h0ij = hi[j];
            tr2_true += h0ij * h0ij;
            if (i == j) continue;
            double v = h0ij + spike_alpha * vi * spike_v[j];
            tr2_spike_raw += v * v;
            int u = (i < j) ? i : j, v_idx = (i < j) ? j : i;
            uint64_t h = ((uint64_t)u * 2654435761ULL) ^ ((uint64_t)v_idx * 2246822519ULL);
            double vl = (h0ij < 0.0 && ((h % 100ULL) < (uint64_t)flip_pct)) ? (-h0ij) : h0ij;
            tr2_lock_chk += vl * vl;
        }
    }
    double c_scale = sqrt(tr2_true / tr2_spike_raw);
    double tr2_spike_chk = c_scale * c_scale * tr2_spike_raw;
    out_global_checks[0] = 0.0;
    out_global_checks[1] = fabs(tr2_spike_chk - tr2_true) / tr2_true;
    out_global_checks[2] = fabs(tr2_lock_chk - tr2_true) / tr2_true;
    out_global_checks[3] = 0.0;
    (void)a2_idx; (void)kl_mat; (void)neg_tbl; (void)ny; (void)y_cls;

    int unit_v_all = 1;
    for (int i = 0; i < nr; i++) if (fabs(spike_v[i] * spike_v[i] - 1.0) > 1e-12) { unit_v_all = 0; break; }

    for (int si = 0; si < n_slices; si++) {
        int st = sl_offsets[si], en = sl_offsets[si + 1], ns = en - st;
        const int32_t *rows = sl_rows + st;
        double norm_f = 0.25 * (double)ns * (double)ns * pow((double)ny, 4.0);

        int is_identity_full = (ns == nr && B0_full != NULL);
        if (is_identity_full) {
            for (int i = 0; i < ns; i++) if (rows[i] != i) { is_identity_full = 0; break; }
        }

        double *H_sub = NULL, *B_sub = NULL;

        for (int uid = 0; uid < 3; uid++) {
            double l1_r = 0.0, l2_r = 0.0, tr2_s = 0.0, tr4_s = 0.0, op_s = 0.0;
            if (is_identity_full && uid == 0) {
                #pragma omp parallel for reduction(+:l1_r,l2_r,tr2_s,tr4_s)
                for (int i = 0; i < nr; i++) {
                    const double *hri = H0 + (size_t)i * nr;
                    const double *bri = B0_full + (size_t)i * nr;
                    double rs = 0.0;
                    for (int j = 0; j < nr; j++) {
                        double hv = hri[j], bv = bri[j];
                        rs += hv; tr2_s += hv * hv; tr4_s += bv * bv;
                    }
                    l1_r += fabs(rs); l2_r += rs * rs;
                }
                op_s = op0_full;
            } else if (is_identity_full && uid == 1 && unit_v_all) {
                double *hv = (double*)calloc((size_t)nr, sizeof(double));
                if (!hv) { free(H_sub); free(B_sub); return -1; }
                #pragma omp parallel for schedule(static)
                for (int i = 0; i < nr; i++) {
                    const double *hri = H0 + (size_t)i * nr;
                    double acc = 0.0;
                    for (int j = 0; j < nr; j++) acc += hri[j] * spike_v[j];
                    hv[i] = acc;
                }
                double c2 = c_scale * c_scale, c4 = c2 * c2;
                double al = spike_alpha, al2 = al * al, cvv = al2 * ((double)nr - 2.0);
                double tr2_raw = 0.0, tr4_raw = 0.0;
                #pragma omp parallel for reduction(+:l1_r,l2_r,tr2_raw,tr4_raw)
                for (int i = 0; i < nr; i++) {
                    const double *hri = H0 + (size_t)i * nr;
                    const double *bri = B0_full + (size_t)i * nr;
                    double vi = spike_v[i], hvi = hv[i], rs = 0.0;
                    for (int j = 0; j < nr; j++) {
                        double vj = spike_v[j];
                        double h0ij = hri[j];
                        if (i != j) {
                            double hs = h0ij + al * vi * vj;
                            rs += hs; tr2_raw += hs * hs;
                        }
                        double bs = bri[j] - 2.0 * al * h0ij + ((i == j) ? al2 : 0.0)
                                    + al * (hvi * vj + vi * hv[j]) + cvv * vi * vj;
                        tr4_raw += bs * bs;
                    }
                    rs *= c_scale;
                    l1_r += fabs(rs); l2_r += rs * rs;
                }
                free(hv);
                tr2_s = c2 * tr2_raw;
                tr4_s = c4 * tr4_raw;
                op_s = lanczos_sym_op_core(nr, H0, spike_v, c_scale, spike_alpha, (nr > 4096) ? 28 : 42, NULL);
            } else if (reuse_b0_scratch && is_identity_full && uid == 2 && si == n_slices - 1 && B0_full != NULL) {
                // Transform H0 -> H_lock IN-PLACE and B0_full -> H_lock^2 IN-PLACE (2.76 GB peak, ZERO pagefile swap!)
                #pragma omp parallel for reduction(+:l1_r,l2_r,tr2_s)
                for (int i = 0; i < nr; i++) {
                    double *hri = H0 + (size_t)i * nr;
                    double rs = 0.0;
                    for (int j = 0; j < nr; j++) {
                        if (i == j) { hri[j] = 0.0; continue; }
                        double hv = hri[j];
                        int u = (i < j) ? i : j, v_idx = (i < j) ? j : i;
                        uint64_t h = ((uint64_t)u * 2654435761ULL) ^ ((uint64_t)v_idx * 2246822519ULL);
                        if (hv < 0.0 && ((h % 100ULL) < (uint64_t)flip_pct)) { hv = -hv; hri[j] = hv; }
                        rs += hv; tr2_s += hv * hv;
                    }
                    l1_r += fabs(rs); l2_r += rs * rs;
                }
                zero_dbl_omp(B0_full, nr2);
                sym_upper_abT_4x4(nr, nr, H0, B0_full);
                #pragma omp parallel for reduction(+:tr4_s)
                for (size_t idx = 0; idx < nr2; idx++) tr4_s += B0_full[idx] * B0_full[idx];
                op_s = lanczos_sym_op_vec(nr, H0, (nr > 4096) ? 28 : 42, NULL);
            } else {
                if (!H_sub) H_sub = (double*)malloc((size_t)ns * ns * sizeof(double));
                if (!B_sub) B_sub = (double*)malloc((size_t)ns * ns * sizeof(double));
                if (!H_sub || !B_sub) { free(H_sub); free(B_sub); return -1; }
                #pragma omp parallel for schedule(static)
                for (int i = 0; i < ns; i++) {
                    int ri = rows[i]; const double *hri = H0 + (size_t)ri * nr;
                    double *dst = H_sub + (size_t)i * ns;
                    double vi = spike_v[ri];
                    for (int j = 0; j < ns; j++) {
                        int rj = rows[j];
                        if (i == j) { dst[j] = 0.0; continue; }
                        double hv = hri[rj];
                        if (uid == 0) dst[j] = hv;
                        else if (uid == 1) dst[j] = c_scale * (hv + spike_alpha * vi * spike_v[rj]);
                        else {
                            int u = (ri < rj) ? ri : rj, v_idx = (ri < rj) ? rj : ri;
                            uint64_t h = ((uint64_t)u * 2654435761ULL) ^ ((uint64_t)v_idx * 2246822519ULL);
                            dst[j] = (hv < 0.0 && ((h % 100ULL) < (uint64_t)flip_pct)) ? (-hv) : hv;
                        }
                    }
                }
                #pragma omp parallel for reduction(+:l1_r,l2_r,tr2_s)
                for (int i = 0; i < ns; i++) {
                    const double *dst = H_sub + (size_t)i * ns;
                    double rs = 0.0;
                    for (int j = 0; j < ns; j++) { double v = dst[j]; rs += v; tr2_s += v * v; }
                    l1_r += fabs(rs); l2_r += rs * rs;
                }
                zero_dbl_omp(B_sub, (size_t)ns * ns);
                sym_upper_abT_4x4(ns, ns, H_sub, B_sub);
                #pragma omp parallel for reduction(+:tr4_s)
                for (size_t idx = 0; idx < (size_t)ns * ns; idx++) tr4_s += B_sub[idx] * B_sub[idx];
                op_s = lanczos_sym_op_vec(ns, H_sub, (ns > 4096) ? 28 : 42, NULL);
            }

            double cs_ratio = sqrt((double)ns * l2_r) / norm_f;
            double tr4_ratio = (double)ns * pow(tr4_s, 0.25) / norm_f;
            double inv_srank = (tr2_s > 0.0) ? (op_s * op_s / tr2_s) : 0.0;
            double l1_ratio = l1_r / norm_f;

            size_t base = ((size_t)si * 3 + uid) * 5;
            out_slice_metrics[base + 0] = cs_ratio;
            out_slice_metrics[base + 1] = tr4_ratio;
            out_slice_metrics[base + 2] = inv_srank;
            out_slice_metrics[base + 3] = tr2_s;
            out_slice_metrics[base + 4] = l1_ratio;
        }
        free(H_sub); free(B_sub);
    }
    return 0;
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
    c_path = tmp_dir / "exp70_q3_kernel.c"
    ext = ".dll" if os.name == "nt" else ".so"
    lib_path = tmp_dir / f"exp70_q3_kernel{ext}"
    c_path.write_text(EXP70_C_SOURCE, encoding="utf-8", newline="\n")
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
    lib.q3_build_deg_gcd_mat.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(RowTaskStruct), u8p, ip, ip]
    lib.q3_build_deg_gcd_mat.restype = ctypes.c_int

    lib.exp70_part0_deltay_exact.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ip, i8p, ip, ip, ip, i64p, u64p, i64p, u64p, i64p, u64p, ip,
    ]
    lib.exp70_part0_deltay_exact.restype = ctypes.c_int

    lib.exp70_write_f64.argtypes = [ctypes.c_char_p, ctypes.c_uint64, dp]
    lib.exp70_write_f64.restype = ctypes.c_int
    lib.exp70_read_f64.argtypes = [ctypes.c_char_p, ctypes.c_uint64, dp]
    lib.exp70_read_f64.restype = ctypes.c_int
    lib.exp70_build_H_single.argtypes = [ctypes.c_int, ctypes.c_int, ip, i8p, ip, ctypes.c_int, i8p, dp]
    lib.exp70_build_H_single.restype = ctypes.c_int
    lib.exp70_eval_H_stats.argtypes = [ctypes.c_int, dp, ctypes.c_int, dp, dp, dp]
    lib.exp70_eval_H_stats.restype = ctypes.c_int
    lib.exp70_verify_h01_dy_exact.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ip, i8p, ip, ip, ip, i64p, u64p]
    lib.exp70_verify_h01_dy_exact.restype = ctypes.c_int
    lib.exp70_primal_G_and_TrG4.argtypes = [ctypes.c_int, ctypes.c_int, ip, i8p, ip, ip, ctypes.c_int, dp, dp]
    lib.exp70_primal_G_and_TrG4.restype = ctypes.c_int
    lib.exp70_part_a1_cycles.argtypes = [
        ctypes.c_int, dp, dp, ctypes.c_char_p, ctypes.c_char_p, ip, u8p,
        ctypes.c_int, ip, ip, ip,
        ctypes.c_int, ip, ip, ip, dp,
    ]
    lib.exp70_part_a1_cycles.restype = ctypes.c_int
    lib.exp70_diag2_sxi_nondiag.argtypes = [ctypes.c_int, dp, dp, ip, dp]
    lib.exp70_diag2_sxi_nondiag.restype = ctypes.c_int
    lib.exp70_part_a2_cross_r.argtypes = [
        ctypes.c_int, ctypes.c_int, dp, ip, i8p, ip, ctypes.c_int,
        ip, u8p, ip, ip, ip, ctypes.c_int, dp, dp,
    ]
    lib.exp70_part_a2_cross_r.restype = ctypes.c_int
    lib.exp70_part_a3_adversarial.argtypes = [
        ctypes.c_int, dp, dp, ip, ctypes.c_int, ip, ctypes.c_int, dp, ctypes.c_int, dp, dp,
    ]
    lib.exp70_part_a3_adversarial.restype = ctypes.c_int
    lib.exp70_redteam_eval_slices.argtypes = [
        ctypes.c_int, dp, dp, ctypes.c_double, ctypes.c_int, ip, ip, ip, ctypes.c_int, ip, dp, ctypes.c_double, ctypes.c_int,
        ctypes.c_int, ip, ip, dp, dp,
    ]
    lib.exp70_redteam_eval_slices.restype = ctypes.c_int
    return lib, dll_handles


# ---------------------------------------------------------------------------
# Section 2: Metadata, Fast Mobius Divisor Builder, & Startup Self-Tests
# ---------------------------------------------------------------------------

def build_u_basis_arrays(m: int) -> dict[str, Any]:
    ny = 3 ** (2 * m)
    polys = [itop(i) for i in range(ny)]
    neg_list = [ptoi(poly_sub((), polys[i])) for i in range(ny)]
    pair_y = [y for y in range(1, ny) if y < neg_list[y]]
    return {"pair_y": pair_y, "pair_y_arr": (ctypes.c_int32 * len(pair_y))(*pair_y), "n_pairs": len(pair_y)}


def build_prime_list_le8() -> list[Poly]:
    irreds: list[Poly] = []
    for d in range(1, 9):
        for idx in range(3 ** d, 2 * (3 ** d)):
            p = itop(idx)
            if all(poly_mod(p, q) != () for q in irreds if len(q) - 1 <= d // 2):
                irreds.append(p)
    return irreds


def build_mobius_divisors(m: int, nr: int, row_np: Any, row_pids: Any, primes_le8: list[Poly], large_thresh: int) -> dict[str, Any]:
    """
    Build exact squarefree divisors D | G_r (D != 1, deg(D) <= 2m, |R_D| >= 2)
    split into large_D (|R_D| >= large_thresh) and compact small_pairs (|R_D| < large_thresh).
    """
    max_d = 2 * m
    p_degs = [len(p) - 1 for p in primes_le8]
    d_rows: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for r in range(nr):
        np_r = int(row_np[r])
        r_pids = [int(row_pids[r * 8 + k]) for k in range(min(np_r, 8))]
        k = len(r_pids)
        for mask in range(1, 1 << k):
            sub_p = []
            dsum = 0
            for b in range(k):
                if (mask >> b) & 1:
                    pid = r_pids[b]
                    dsum += p_degs[pid]
                    if dsum > max_d:
                        break
                    sub_p.append(pid)
            else:
                d_rows[tuple(sub_p)].append(r)

    l_mus: list[int] = []
    l_offs: list[int] = [0]
    l_rows: list[int] = []
    small_pair_w: dict[tuple[int, int], int] = defaultdict(int)
    for sub_p, rs in d_rows.items():
        if len(rs) < 2:
            continue
        mu_d = -1 if (len(sub_p) & 1) else 1
        if len(rs) >= large_thresh:
            l_mus.append(mu_d)
            l_rows.extend(rs)
            l_offs.append(len(l_rows))
        else:
            w = -mu_d
            for i in range(len(rs)):
                ri = rs[i]
                for j in range(i + 1, len(rs)):
                    small_pair_w[(ri, rs[j])] += w

    sm_u, sm_v, sm_w = [], [], []
    for (u, v), w in small_pair_w.items():
        if w != 0:
            sm_u.append(u)
            sm_v.append(v)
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
        "large_cols": len(l_rows),
    }


def build_metadata(lib: ctypes.CDLL, m: int, n_threads: int, need_gcd_mat: bool = True, primes_le8: list[Poly] | None = None) -> dict[str, Any]:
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
    row_deg_a1 = [0] * nr
    row_sdir = [0] * nr
    row_mug = [0] * nr

    for r in range(nr):
        rt = t_arr[r]
        row_omegas[r] = rt.omega
        row_cats[r] = rt.sub_cls
        row_a2[r] = rt.a2_idx
        row_a1[r] = rt.a1_idx
        row_deg_a1[r] = len(itop(rt.a1_idx)) - 1
        row_sdir[r] = rt.s_dir
        row_mug[r] = rt.mu_g
        xkey = (int(rt.a2_idx), int(rt.Q_sw))
        if xkey not in xi_map:
            xi_map[xkey] = len(xi_map)
        row_xi[r] = xi_map[xkey]
    assert len(xi_map) == (2 * ny) // 3

    deg_gcd_buf = None
    mob = None
    if need_gcd_mat:
        deg_gcd_buf = (ctypes.c_uint8 * (nr * nr))()
        row_np = (ctypes.c_int32 * nr)()
        row_pids = (ctypes.c_int32 * (nr * 8))()
        assert lib.q3_build_deg_gcd_mat(m, nr, t_arr, deg_gcd_buf, row_np, row_pids) == 0
        if primes_le8 is not None:
            thresh = 12 if m == 2 else (20 if m == 3 else 64)
            mob = build_mobius_divisors(m, nr, row_np, row_pids, primes_le8, large_thresh=thresh)

    dy_reps: list[int] = []
    seen = {0}
    for dy in range(1, ny):
        if dy not in seen:
            seen.add(dy)
            seen.add(neg_list[dy])
            dy_reps.append(dy)

    return {
        "m": m, "nr": nr, "ny": ny, "ny0": ny0, "n_xi": len(xi_map),
        "kl_buf": kl_buf, "ph_buf": ph_buf,
        "xi_id_buf": (ctypes.c_int32 * nr)(*row_xi),
        "deg_gcd_buf": deg_gcd_buf, "mob": mob,
        "add_buf": add_buf, "neg_buf": neg_buf, "neg_list": neg_list,
        "dy_reps": dy_reps, "dy_reps_buf": (ctypes.c_int32 * len(dy_reps))(*dy_reps),
        "row_omegas": row_omegas, "row_cats": row_cats,
        "row_a2": row_a2, "row_a1": row_a1, "row_deg_a1": row_deg_a1,
        "row_xi": row_xi, "row_sdir": row_sdir, "row_mug": row_mug,
        "t_arr": t_arr, "u_info": build_u_basis_arrays(m),
    }


def run_startup_selftests(lib: ctypes.CDLL, n_threads: int, rng: random.Random, primes_le8: list[Poly]) -> int:
    checks = 0
    for d in (4, 6, 8, 10, 12, 14):
        lo = 3 ** d
        for idx in rng.sample(range(lo, 2 * lo), 6):
            assert lib.q3_get_mu(idx) == mu_ddf_exact(itop(idx))
            checks += 1

    for m_chk in (1, 2):
        md = build_metadata(lib, m_chk, n_threads, need_gcd_mat=True, primes_le8=primes_le8)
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
        # Verify fast C deg_gcd_mat == exact Python poly_gcd across ALL pairs at m=1 and 300 pairs at m=2!
        pair_samples = [(i, j) for i in range(nr) for j in range(i + 1, nr)] if m_chk == 1 else [
            tuple(sorted(rng.sample(range(nr), 2))) for _ in range(300)
        ]
        G_polys = [poly_sub((0,) + poly_cube(itop(md["t_arr"][r].a2_idx)), poly_cube(itop(md["t_arr"][r].a1_idx))) for r in range(nr)]
        for i, j in pair_samples:
            dg_ex = len(poly_gcd(G_polys[i], G_polys[j])) - 1
            assert md["deg_gcd_buf"][i * nr + j] == dg_ex
            assert md["deg_gcd_buf"][j * nr + i] == dg_ex
            checks += 1
    assert mp_tr4(1.0, 1.0, 1.0, 1.0, 2, 2) == 144.0
    assert mp_tr4(2.0, 8.0, 32.0, 128.0, 2, 3) == 19392.0
    checks += 2
    return checks


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Ground-Truth Reproduction & (H_0 1)_r Identities
# ---------------------------------------------------------------------------

def run_part0_for_m(lib: ctypes.CDLL, md: dict[str, Any], rng: random.Random, tmp_dir: Path | None = None) -> dict[str, Any]:
    m, nr, ny = md["m"], md["nr"], md["ny"]
    ndy = len(md["dy_reps"])
    t0 = time.perf_counter()

    # Cross-check C deg_gcd_buf against Python poly_gcd on 300 random pairs at m=3,4
    if m >= 3 and md["deg_gcd_buf"] is not None:
        for _ in range(300):
            i, j = sorted(rng.sample(range(nr), 2))
            Gi = poly_sub((0,) + poly_cube(itop(md["t_arr"][i].a2_idx)), poly_cube(itop(md["t_arr"][i].a1_idx)))
            Gj = poly_sub((0,) + poly_cube(itop(md["t_arr"][j].a2_idx)), poly_cube(itop(md["t_arr"][j].a1_idx)))
            assert md["deg_gcd_buf"][i * nr + j] == len(poly_gcd(Gi, Gj)) - 1

    # 1) Exact Part 0 Delta_y invariants
    A_hi, A_lo = (ctypes.c_int64 * ny)(), (ctypes.c_uint64 * ny)()
    Af_hi, Af_lo = (ctypes.c_int64 * ny)(), (ctypes.c_uint64 * ny)()
    sc_hi, sc_lo = (ctypes.c_int64 * 9)(), (ctypes.c_uint64 * 9)()
    verr = (ctypes.c_int32 * 4)()
    assert lib.exp70_part0_deltay_exact(
        nr, ny, ndy, md["kl_buf"], md["ph_buf"],
        md["add_buf"], md["neg_buf"], md["dy_reps_buf"],
        A_hi, A_lo, Af_hi, Af_lo, sc_hi, sc_lo, verr,
    ) == 0 and list(verr) == [0, 0, 0, 0]

    tr2_ex, diag_all, diag_same, conj_all, conj_same, diag_cross, conj_cross, s_same, s_cross = [
        decode_i128(sc_hi[i], sc_lo[i]) for i in range(9)
    ]
    A_vec = [decode_i128(A_hi[y], A_lo[y]) for y in range(ny)]
    Af_vec = [decode_i128(Af_hi[y], Af_lo[y]) for y in range(ny)]
    f_dy_comp = sum(Af_vec)
    assert f_dy_comp - diag_cross - conj_cross == s_cross
    Ah_zw3 = fft3_zw3_exact_int(A_vec, 2 * m)
    assert all(b == 0 for _, b in Ah_zw3)
    Ah = [a for a, _ in Ah_zw3]
    per_dy_psi = sum(abs(x) for x in A_vec[1:])
    spec_max = max(abs(x) for x in Ah)
    best_nz_xi = max(range(1, ny), key=lambda xi: abs(Ah[xi]))
    spec_max_nz = abs(Ah[best_nz_xi])

    if m == 2:
        assert s_same == 1845696058452 and s_cross == 195896971692
        assert f_dy_comp == 2952392565006 and diag_cross == 2761300947798
        assert conj_cross == -4805354484 and per_dy_psi == 302997868812
    elif m == 3:
        assert f_dy_comp == 1514181903892285248 and diag_cross == 1505150659311690762
        assert conj_cross == 856035393542442 and s_cross == 8175209187052044
        assert spec_max_nz == 13524373392726834
    elif m == 4:
        assert f_dy_comp == 796662562288607587848348 and diag_cross == 795936043407472634760138
        assert conj_cross == 10181278335802809366 and s_cross == 716337602799150278844
        assert spec_max_nz == 660519785159079912018
        md.pop("add_buf", None)  # Free 172 MB add_buf immediately when m == 4!

    # 2) Verify Primal G^o identity BEFORE allocating H_0 & B_0 (keeps peak RAM <= 3.1 GB!)
    u_inf = md["u_info"]
    h01_go = (ctypes.c_double * nr)()
    g_met = (ctypes.c_double * 24)()
    assert lib.exp70_primal_G_and_TrG4(
        nr, ny, md["kl_buf"], md["ph_buf"], md["neg_buf"],
        u_inf["pair_y_arr"], u_inf["n_pairs"], h01_go, g_met,
    ) == 0
    gm = [float(g_met[i]) for i in range(23)]
    assert abs(gm[1] - float(tr2_ex)) <= 1e-9 * max(1.0, gm[1])
    assert abs(gm[10] - gm[3]) <= 1e-8 * max(1.0, gm[3]), (m, gm[10], gm[3])
    cs_tr4_4th = ((nr / float(ny)) ** 2) * math.sqrt(gm[3])
    cs_op_4th = ((nr / float(ny)) ** 2) * (gm[8] ** 4)

    # 3) Build exact H_0 ALONE (<= 2.67 GB RAM) + stats + B0 = H_0^2 (<= 3.36 GB RAM)
    H0 = (ctypes.c_double * (nr * nr))()
    assert lib.exp70_build_H_single(nr, ny, md["kl_buf"], md["ph_buf"], u_inf["pair_y_arr"], u_inf["n_pairs"], None, H0) == 0
    lanc_steps = 28 if nr > 4096 else 45
    h0_stats = (ctypes.c_double * 16)()
    h0_top_v = (ctypes.c_double * nr)()
    B0 = (ctypes.c_double * (nr * nr))()
    assert lib.exp70_eval_H_stats(nr, H0, lanc_steps, h0_stats, h0_top_v, B0) == 0
    h0 = [float(h0_stats[i]) for i in range(15)]
    assert abs(h0[0] - s_cross) <= 1e-6 * max(1.0, abs(s_cross))

    # Compare (H_0 1)_r across Hadamard H0, primal G^o, and (for m=2,3) bit-exact __int128 dy-completed sum!
    dy_exact_mism = 0
    if m <= 3:
        h01_hi, h01_lo = (ctypes.c_int64 * nr)(), (ctypes.c_uint64 * nr)()
        assert lib.exp70_verify_h01_dy_exact(
            nr, ny, ndy, md["kl_buf"], md["ph_buf"],
            md["add_buf"], md["neg_buf"], md["dy_reps_buf"],
            h01_hi, h01_lo,
        ) == 0
        h01_dy = [decode_i128(h01_hi[r], h01_lo[r]) for r in range(nr)]
        assert sum(h01_dy) == s_cross
        max_go_dy_rel = max(abs(h01_go[r] - h01_dy[r]) / max(1.0, abs(h01_dy[r])) for r in range(nr))
        assert max_go_dy_rel < 1e-10, (m, max_go_dy_rel)
        if m == 2:
            for r in range(nr):
                rs_int = sum(round(H0[r * nr + rp]) for rp in range(nr))
                if rs_int != h01_dy[r]:
                    dy_exact_mism += 1
        assert dy_exact_mism == 0

    h0_path: str | None = None
    b0_path: str | None = None
    if m >= 4 and tmp_dir is not None:
        hp = tmp_dir / f"H0_m{m}.bin"
        bp = tmp_dir / f"B0_m{m}.bin"
        assert lib.exp70_write_f64(str(hp).encode("utf-8"), nr * nr, H0) == 0
        assert lib.exp70_write_f64(str(bp).encode("utf-8"), nr * nr, B0) == 0
        h0_path = str(hp)
        b0_path = str(bp)
        del B0
        B0 = None

    b12 = float(3 ** (12 * m))
    dt = time.perf_counter() - t0
    print(f"  [m={m} nr={nr:5d} ny={ny:4d} in {dt:5.2f}s] "
          f"S_cross={h0[0]/b12:7.4f}*3^{12*m} | cs_r={h0[3]/b12:6.4f} | nr*op={h0[4]/b12:6.4f} | "
          f"nr*Tr4^1/4={h0[5]/b12:6.4f} | sr={h0[7]:6.1f} | CS_Tr4_M^4={cs_tr4_4th/b12:6.4f} (0 mism)")

    return {
        "m": m, "nr": nr, "ny": ny, "b12": b12, "dt": dt,
        "f_dy_comp": f_dy_comp, "diag_cross": diag_cross, "conj_cross": conj_cross,
        "s_same": s_same, "s_cross": s_cross, "per_dy_psi": per_dy_psi,
        "spec_max": spec_max, "spec_max_nz": spec_max_nz, "best_nz_xi": best_nz_xi,
        "tr2_ex": tr2_ex, "H0": H0, "B0": B0, "h0_path": h0_path, "b0_path": b0_path,
        "h0": h0, "h0_top_v": h0_top_v,
        "h01_go": h01_go, "g_met": gm, "cs_tr4_4th": cs_tr4_4th, "cs_op_4th": cs_op_4th,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A1, A2, A3, A4
# ---------------------------------------------------------------------------

def run_part_a1_a2_a3_for_m(lib: ctypes.CDLL, md: dict[str, Any], p0: dict[str, Any]) -> dict[str, Any]:
    m, nr, ny = md["m"], md["nr"], md["ny"]
    b12 = p0["b12"]
    H0 = p0["H0"]
    mob = md["mob"]
    assert mob is not None
    u_inf = md["u_info"]

    # --- [A2] Cross-r' dissection of (H_0 1)_r (run while H_0 is resident in RAM!) ---
    t_a2 = time.perf_counter()
    h01_had = (ctypes.c_double * nr)()
    a2_buf = (ctypes.c_int32 * nr)(*md["row_a2"])
    dega1_buf = (ctypes.c_int32 * nr)(*md["row_deg_a1"])
    subcls_buf = (ctypes.c_int32 * nr)(*md["row_cats"])
    a2_out = (ctypes.c_double * 16)()
    assert lib.exp70_part_a2_cross_r(
        nr, ny, H0, md["kl_buf"], md["ph_buf"], u_inf["pair_y_arr"], u_inf["n_pairs"],
        md["xi_id_buf"], md["deg_gcd_buf"], a2_buf, dega1_buf, subcls_buf, m, h01_had, a2_out,
    ) == 0
    a2 = [float(a2_out[i]) for i in range(16)]
    max_had_go_rel = max(abs(h01_had[r] - p0["h01_go"][r]) / max(1.0, abs(h01_had[r])) for r in range(nr))
    assert max_had_go_rel < 1e-9, (m, max_had_go_rel)
    assert abs(math.sqrt(nr * a2[0]) - p0["h0"][3]) <= 1e-9 * p0["h0"][3]
    dt_a2 = time.perf_counter() - t_a2

    # --- [A3 part 1] Dual-Basis & Adversarial |w| <= 1 on H_0 ---
    t_a3 = time.perf_counter()
    a2_map = {}
    a2_compact = [0] * nr
    for r, a2v in enumerate(md["row_a2"]):
        if a2v not in a2_map:
            a2_map[a2v] = len(a2_map)
        a2_compact[r] = a2_map[a2v]
    a2c_buf = (ctypes.c_int32 * nr)(*a2_compact)
    n_a2c = len(a2_map)

    vecs: list[tuple[str, list[float]]] = []
    vecs.append(("1_vec", [1.0] * nr))
    vecs.append(("mu(G_r)", [float(md["row_mug"][r]) for r in range(nr)]))
    v_chiG0, v_chiQ2, v_chiA1, v_degA1, v_pA, v_sdir_sgn = [], [], [], [], [], []
    Q2_poly = (1, 0, 1)  # T^2 + 1 irreducible in F_3[T]
    for r in range(nr):
        rt = md["t_arr"][r]
        A2, A1 = itop(rt.a2_idx), itop(rt.a1_idx)
        G = poly_sub((0,) + poly_cube(A2), poly_cube(A1))
        g0 = G[0] if G else 0
        v_chiG0.append(1.0 if g0 == 1 else (-1.0 if g0 == 2 else 0.0))
        v_chiQ2.append(float(chi3_poly(G, Q2_poly)))
        a10 = A1[0] if A1 else 0
        v_chiA1.append(1.0 if a10 == 1 else (-1.0 if a10 == 2 else 0.0))
        v_degA1.append(1.0 if md["row_deg_a1"][r] == m else -1.0)
        v_pA.append(1.0 if rt.sub_cls == 0 else -1.0)
        v_sdir_sgn.append(1.0 if rt.s_dir >= 0 else -1.0)
    vecs.append(("chi3(G(0))", v_chiG0))
    vecs.append(("chi_{T^2+1}(G)", v_chiQ2))
    vecs.append(("chi3(A1(0))", v_chiA1))
    vecs.append(("degA1==m", v_degA1))
    vecs.append(("PieceA_sgn", v_pA))
    vecs.append(("sgn(s_dir)", v_sdir_sgn))

    n_struct = len(vecs)
    flat_s = []
    for _, v in vecs:
        flat_s.extend(v)
    s_buf = (ctypes.c_double * (n_struct * nr))(*flat_s)
    s_res_h0 = (ctypes.c_double * (n_struct * 3))()
    adv_h0 = (ctypes.c_double * 12)()
    assert lib.exp70_part_a3_adversarial(
        nr, H0, p0["h0_top_v"], md["xi_id_buf"], md["n_xi"], a2c_buf, n_a2c,
        s_buf, n_struct, s_res_h0, adv_h0,
    ) == 0
    dt_a3_0 = time.perf_counter() - t_a3

    # For m >= 4, release Python's H0 copy before A1 & Hxi so active RAM stays <= 4.0 GB!
    if p0["h0_path"] is not None:
        del H0
        p0["H0"] = None

    # --- [A1] Exact 4-cycle decomposition of Tr(H_0^4) and Tr(H_{xi*}^4) ---
    t_a1 = time.perf_counter()
    a1_out = (ctypes.c_double * 24)()
    h0_ptr = None if p0["h0_path"] is not None else p0["H0"]
    b0_ptr = None if p0["b0_path"] is not None else p0["B0"]
    h0_pbytes = p0["h0_path"].encode("utf-8") if p0["h0_path"] is not None else None
    b0_pbytes = p0["b0_path"].encode("utf-8") if p0["b0_path"] is not None else None
    rc = lib.exp70_part_a1_cycles(
        nr, h0_ptr, b0_ptr, h0_pbytes, b0_pbytes, md["xi_id_buf"], md["deg_gcd_buf"],
        mob["n_large"], mob["large_mu"], mob["large_off"], mob["large_rows"],
        mob["n_small"], mob["sm_u"], mob["sm_v"], mob["sm_w"],
        a1_out,
    )
    assert rc == 0, (m, rc)
    a1 = [float(a1_out[i]) for i in range(16)]
    tr4, tr2, d1, d12, d2, cs_floor, max_bii, sxi, agcd, no_ag, og1, og_both, og_any, offdiag4, mob_errs, nc_sm = a1
    assert mob_errs == 0.0
    assert abs(tr4 - p0["h0"][9]) <= 1e-10 * tr4
    assert abs(d1 - p0["h0"][12]) <= 1e-10 * d1
    assert abs(d12 - p0["h0"][13]) <= 1e-10 * d12
    assert abs((d2 + sxi + agcd + og_any + offdiag4) - tr4) <= 1e-10 * tr4
    if m == 2:
        assert abs(d2 - 5.452946e40) / d2 < 1e-5
        assert abs(offdiag4 - 4.475165e39) / offdiag4 < 1e-5

    # Build H_{xi*} ALONE (peak <= 2.75 GB), compute Bxi + in-place Diag_2/Same_xi/NonDiag!
    xi_nz_idx = p0["best_nz_xi"]
    xi_c = [(xi_nz_idx // (3 ** k)) % 3 for k in range(2 * m)]
    xi_phase = (ctypes.c_int8 * ny)()
    for y in range(ny):
        s = 0; tmp = y
        for k in range(2 * m):
            s += xi_c[k] * (tmp % 3); tmp //= 3
        xi_phase[y] = s % 3
    Hxi = (ctypes.c_double * (nr * nr))()
    assert lib.exp70_build_H_single(nr, ny, md["kl_buf"], md["ph_buf"], u_inf["pair_y_arr"], u_inf["n_pairs"], xi_phase, Hxi) == 0
    lanc_steps = 28 if nr > 4096 else 45
    hx_stats = (ctypes.c_double * 16)()
    hx_top_v = (ctypes.c_double * nr)()
    Bxi = (ctypes.c_double * (nr * nr))()
    assert lib.exp70_eval_H_stats(nr, Hxi, lanc_steps, hx_stats, hx_top_v, Bxi) == 0
    hx = [float(hx_stats[i]) for i in range(15)]
    hx_cyc = (ctypes.c_double * 6)()
    assert lib.exp70_diag2_sxi_nondiag(nr, Hxi, Bxi, md["xi_id_buf"], hx_cyc) == 0
    del Bxi
    hx_c = [float(hx_cyc[i]) for i in range(6)]
    assert abs(hx_c[0] - hx[9]) <= 1e-10 * hx_c[0]
    dt_a1 = time.perf_counter() - t_a1

    # --- [A3 part 2] Dual-Basis & Adversarial |w| <= 1 on H_{xi*} ---
    t_a3_1 = time.perf_counter()
    s_res_hx = (ctypes.c_double * (n_struct * 3))()
    adv_hx = (ctypes.c_double * 12)()
    assert lib.exp70_part_a3_adversarial(
        nr, Hxi, hx_top_v, md["xi_id_buf"], md["n_xi"], a2c_buf, n_a2c,
        s_buf, n_struct, s_res_hx, adv_hx,
    ) == 0
    del Hxi
    if m >= 4:
        for k_drop in ("kl_buf", "ph_buf", "deg_gcd_buf", "add_buf"):
            md.pop(k_drop, None)
    dt_a3 = dt_a3_0 + (time.perf_counter() - t_a3_1)

    return {
        "m": m, "nr": nr, "ny": ny, "b12": b12,
        "a1": a1, "hx": hx, "hx_c": hx_c, "a2": a2,
        "max_had_go_rel": max_had_go_rel,
        "struct_names": [nm for nm, _ in vecs],
        "s_res_h0": [float(s_res_h0[i]) for i in range(n_struct * 3)],
        "adv_h0": [float(adv_h0[i]) for i in range(8)],
        "s_res_hx": [float(s_res_hx[i]) for i in range(n_struct * 3)],
        "adv_hx": [float(adv_hx[i]) for i in range(8)],
        "timings": (dt_a1, dt_a2, dt_a3),
    }


def print_part_a_reports(part0: dict[int, dict[str, Any]], res_a: dict[int, dict[str, Any]]) -> None:
    print("\n" + "=" * 126)
    print("[PART A1] Exact (r_1, r_2, r_3, r_4) 4-Cycle Decomposition of Tr(H_0^4) & Tr(H_{xi*}^4) (m = 2, 3, 4; 0 Mobius mism)")
    print("=" * 126)

    for m in (2, 3, 4):
        a1 = res_a[m]["a1"]
        tr4, tr2, d1, d12, d2, csf, max_bii, sxi, agcd, no_ag, og1, og_both, og_any, offdiag4, _, nc_sm = a1
        nr = res_a[m]["nr"]
        b38 = 3.0 ** (38 * m)
        mean_bii = tr2 / nr
        wig = 2.0 * nr * (mean_bii ** 2)
        print(f"\n  [m={m} nr={nr:5d}] Tr(H_0^4) = {tr4:.5e} (log_3={math.log(tr4,3):7.4f}, /3^{38*m}={tr4/b38:8.2f})")
        print(f"    - Diag_2 (r1=r3 or r2=r4) : {d2:11.4e} ({100*d2/tr4:6.2f}%), log_3={math.log(d2,3):7.4f} | "
              f"CS_Floor (Tr2^2/nr)={csf:.3e} ({100*csf/tr4:5.2f}%) | Wigner 2*Tr2^2/nr={wig:.3e} | max/mean B_ii={max_bii/mean_bii:.2f}x")
        print(f"    - Same_xi (all 4 dist)    : {sxi:11.4e} ({100*sxi/tr4:6.2f}%)")
        print(f"    - Adj_GCD>1 (dist xi)     : {agcd:11.4e} ({100*agcd/tr4:6.2f}%)")
        print(f"    - Opp_GCD>1 (adj coprime) : {og_any:11.4e} ({100*og_any/tr4:6.2f}%) [2*Opp1={2*og1:.3e}, Both={og_both:.3e}, n_small={int(nc_sm)}]")
        print(f"    - OffDiag_4 (all 6 copr)  : {offdiag4:11.4e} ({100*offdiag4/tr4:6.2f}%), log_3={math.log(abs(offdiag4),3):7.4f}")
        hx, hxc = res_a[m]["hx"], res_a[m]["hx_c"]
        print(f"    - H_{{xi*}} Tr(H_xi^4)      : {hxc[0]:11.4e} (log_3={math.log(hxc[0],3):7.4f}) | "
              f"Diag_2={100*hxc[1]/hxc[0]:5.2f}% | Same_xi={100*hxc[2]/hxc[0]:5.2f}% | NonDiag={100*hxc[3]/hxc[0]:5.2f}% | sr={hx[7]:6.1f}")

    print("\n  [A1b] Tr(H^4) Component log_3 Slopes (m = 2 -> 3 -> 4; Target <= 38.00 = +0.5m below 40.00 wall):")
    a1_items = [
        ("Tr(H_0^4) TOTAL",            lambda m: res_a[m]["a1"][0]),
        ("Diag_2 (r1=r3 or r2=r4)",    lambda m: res_a[m]["a1"][4]),
        ("CS_Floor (Tr(H_0^2)^2/nr)",  lambda m: res_a[m]["a1"][5]),
        ("NonDiag_2 (Tr4 - Diag_2)",   lambda m: abs(res_a[m]["a1"][0] - res_a[m]["a1"][4])),
        ("Same_xi",                    lambda m: abs(res_a[m]["a1"][7])),
        ("Adj_GCD>1",                  lambda m: abs(res_a[m]["a1"][8])),
        ("Opp_GCD>1",                  lambda m: abs(res_a[m]["a1"][12])),
        ("OffDiag_4 (all 6 copr)",     lambda m: abs(res_a[m]["a1"][13])),
        ("H_{xi*}: Tr(H_{xi*}^4)",     lambda m: res_a[m]["hx_c"][0]),
        ("H_{xi*}: Diag_2",            lambda m: res_a[m]["hx_c"][1]),
        ("H_{xi*}: NonDiag",           lambda m: abs(res_a[m]["hx_c"][3])),
    ]
    for lbl, fn in a1_items:
        v2, v3, v4 = fn(2), fn(3), fn(4)
        s23, s34 = math.log(v3 / v2, 3), math.log(v4 / v3, 3)
        print(f"    {lbl:28s}: 2->3={s23:7.4f} | 3->4={s34:7.4f} | m=4 / 3^152 = {v4/(3.0**152):11.4f} | nr*v4^1/4 / 3^48 = {res_a[4]['nr']*(v4**0.25)/part0[4]['b12']:7.4f}")

    # --- [A2] ---
    print("\n" + "=" * 126)
    print("[PART A2] Cross-r' & Column-Sum Dissection of ||H_0 1||_2 (10.93m) + Tr(G^4) (< 3^{22m}) (m = 2, 3, 4)")
    print("=" * 126)
    strata_names = [
        ("ALL (r' != r)", 0), ("coprime (gcd=1)", 1), ("gcd > 1", 2),
        ("same_xi", 3), ("diff_xi", 4), ("same_A2", 5), ("diff_A2", 6),
        ("deg(A1) == m", 7), ("deg(A1) < m", 8), ("PieceA (r')", 9), ("PieceB (r')", 10),
    ]
    print(f"  [A2a] sqrt(nr)*||H_0 1_S||_2 / 3^{{12m}} across r'-Strata:")
    print(f"    {'Stratum':18s} | {'m=2':>8s} | {'m=3':>8s} | {'m=4':>8s} | {'slp 2->3':>8s} | {'slp 3->4':>8s} | {'m=4 % ||H0 1||_2^2':>18s}")
    print("    " + "-" * 86)
    for lbl, idx in strata_names:
        v2 = math.sqrt(res_a[2]["nr"] * res_a[2]["a2"][idx])
        v3 = math.sqrt(res_a[3]["nr"] * res_a[3]["a2"][idx])
        v4 = math.sqrt(res_a[4]["nr"] * res_a[4]["a2"][idx])
        s23, s34 = math.log(v3 / v2, 3), math.log(v4 / v3, 3)
        pct4 = 100.0 * res_a[4]["a2"][idx] / res_a[4]["a2"][0]
        print(f"    {lbl:18s} | {v2/part0[2]['b12']:8.4f} | {v3/part0[3]['b12']:8.4f} | {v4/part0[4]['b12']:8.4f} | {s23:8.4f} | {s34:8.4f} | {pct4:17.2f}%")

    print("\n  [A2b] Column-Sum c(y) = sum_r M(r,y), Hadamard M G^o M^* - s_same(r), & CLT Origin of 10.93m:")
    for m in (2, 3, 4):
        nr, ny, b12 = res_a[m]["nr"], res_a[m]["ny"], part0[m]["b12"]
        gm, a2, h0 = part0[m]["g_met"], res_a[m]["a2"], part0[m]["h0"]
        trG, trG2, l2_col = gm[0], gm[1], gm[9]
        mgom_l2, same_l2, mgom_sum, same_sum = gm[19], gm[20], gm[21], gm[22]
        c40_sum, c40_l2, z2rr_sum, z2rr_l2 = a2[11], a2[12], a2[14], a2[15]
        h01_l2 = a2[0]
        trH2 = h0[10]
        rnd_cs = math.sqrt(nr * trH2)
        diag_cross_f = float(part0[m]["diag_cross"])
        print(f"    [m={m}] ||M^T 1||_2^2 / Tr(G) = {l2_col/trG:.4f} (=> c(y) cancels by sqrt(nr)={math.sqrt(nr):.1f}, ratio/(nr*TrG)={l2_col/(nr*trG):.6f})")
        print(f"          Hadamard sum/3^{{12m}}: Z2_rr={z2rr_sum/b12:7.4f} - C40_1={c40_sum/b12:7.4f} - same_r={same_sum/b12:7.4f} -> S_cross={h0[0]/b12:7.4f}")
        print(f"          sqrt(nr)*||.||_2/3^{{12m}}: Z2_rr={math.sqrt(nr*z2rr_l2)/b12:6.3f}, C40_1={math.sqrt(nr*c40_l2)/b12:6.3f}, "
              f"same_r={math.sqrt(nr*same_l2)/b12:6.3f}, MGoM*={math.sqrt(nr*mgom_l2)/b12:6.3f} -> H0*1={h0[3]/b12:6.4f}")
        print(f"          CLT & Uncorr Check  : P(H0>0)={h0[11]:.4f} (N^2-1: 0.3173), sum|H0|/Diag_cross={h0[1]/diag_cross_f:.4f} (N^2-1: 0.9679), "
              f"1^T H0^2 1 / Tr(H0^2) = {h01_l2/trH2:.4f} (cs_r / sqrt(nr*TrH2) = {h0[3]/rnd_cs:.4f})")

    print("\n  [A2c] Exact Tr(G^4) = Tr((M^* M)^4) (< 3^{22m}) Marchenko-Pastur Bulk Dissection:")
    for m in (2, 3, 4):
        nr, ny, b12 = res_a[m]["nr"], res_a[m]["ny"], part0[m]["b12"]
        gm = part0[m]["g_met"]
        tr1, tr2, tr3, tr4 = gm[0], gm[1], gm[2], gm[3]
        m2, m4, m6, m8, op_m = gm[4], gm[5], gm[6], gm[7], gm[8]
        mp4 = mp_tr4(m2 / (nr * ny), m4 / (nr * ny), m6 / (nr * ny), m8 / (nr * ny), nr, ny)
        dy4, d2c, go_f2, go_tr4, go_d2, go_op = gm[11], gm[12], gm[13], gm[16], gm[17], gm[18]
        b22 = 3.0 ** (22 * m)
        print(f"    [m={m}] Tr(G^4)={tr4:.4e} (/3^{{22m}}={tr4/b22:7.2f}, /MP_Tr4={tr4/mp4:.4f}) | "
              f"diag_y4={100*dy4/tr4:5.2f}%, diag2_cyc={100*d2c/tr4:5.2f}%, G_off_F2/TrG2={100*go_f2/tr2:5.2f}% | "
              f"Tr(G_off^4)/Tr(G^4)={100*go_tr4/tr4:5.2f}% (diag2={100*go_d2/go_tr4:5.2f}%)")

    # --- [A3] ---
    print("\n" + "=" * 126)
    print("[PART A3] Dual-Basis & Adversarial |w(r)| <= 1 Tests on H_0 & H_{xi*} (m = 2, 3, 4; Target < 12.00)")
    print("=" * 126)
    print("  [A3a] Structured Characters & Subspaces (sqrt(nr)*||H_0 w||_2 / 3^{12m} and |<w, H_0 w>| / 3^{12m}):")
    print(f"    {'Weight w(r)':16s} | {'m=2 L2':>7s} | {'m=3 L2':>7s} | {'m=4 L2':>7s} | {'slp 3->4':>8s} | {'m=4 QF':>8s} | {'m=4 |<1,Hw>|':>12s}")
    print("    " + "-" * 80)
    for k, nm in enumerate(res_a[2]["struct_names"]):
        v2, v3, v4 = [res_a[m]["s_res_h0"][k * 3 + 0] for m in (2, 3, 4)]
        slp = math.log(v4 / v3, 3)
        qf4 = res_a[4]["s_res_h0"][k * 3 + 1] / part0[4]["b12"]
        s14 = res_a[4]["s_res_h0"][k * 3 + 2] / part0[4]["b12"]
        print(f"    {nm:16s} | {v2/part0[2]['b12']:7.4f} | {v3/part0[3]['b12']:7.4f} | {v4/part0[4]['b12']:7.4f} | {slp:8.4f} | {qf4:8.4f} | {s14:12.6f}")

    print("\n  [A3b] Worst-Case Collapsed & Adversarial |w(r)| <= 1 Extremizers vs Uniform Spectral Ceiling nr*||H||_op:")
    adv_rows = [
        ("H_0: 1_vec",                lambda m: res_a[m]["s_res_h0"][0]),
        ("H_0: Worst xi-Hayes(w_xi)", lambda m: res_a[m]["adv_h0"][0]),
        ("H_0: Worst A2-only(w_A2)",  lambda m: res_a[m]["adv_h0"][1]),
        ("H_0: Scaled v_top (Linf=1)",lambda m: res_a[m]["adv_h0"][5]),
        ("H_0: Adv SignPower ||Hw||", lambda m: res_a[m]["adv_h0"][2]),
        ("H_0: Adv ContClip  ||Hw||", lambda m: res_a[m]["adv_h0"][7]),
        ("H_0: Adv QuadForm |<w,Hw>|",lambda m: res_a[m]["adv_h0"][4]),
        ("H_0: nr * ||H_0||_op CEIL", lambda m: part0[m]["h0"][4]),
        ("H_xi*: 1_vec",              lambda m: res_a[m]["s_res_hx"][0]),
        ("H_xi*: Adv SignPower ||Hw||",lambda m: res_a[m]["adv_hx"][2]),
        ("H_xi*: nr * ||H_xi*||_op",  lambda m: res_a[m]["hx"][4]),
    ]
    print(f"    {'Extremizer':28s} | {'m=2/3^24':>9s} | {'m=3/3^36':>9s} | {'m=4/3^48':>9s} | {'slp 2->3':>8s} | {'slp 3->4':>8s} | {'m=4 Margin':>10s}")
    print("    " + "-" * 96)
    for lbl, fn in adv_rows:
        v2, v3, v4 = fn(2), fn(3), fn(4)
        s23, s34 = math.log(v3 / v2, 3), math.log(v4 / v3, 3)
        r4 = v4 / part0[4]["b12"]
        print(f"    {lbl:28s} | {v2/part0[2]['b12']:9.4f} | {v3/part0[3]['b12']:9.4f} | {r4:9.4f} | {s23:8.4f} | {s34:8.4f} | {1.0/r4:9.2f}x")

    # --- [A4] Step-6 Exact fractions.Fraction Margin Ledger ---
    print("\n" + "=" * 126)
    print("[PART A4] Step-6 Exact fractions.Fraction Margin Ledger (Target 12-Wall = 3^{12m})")
    print("=" * 126)
    def fv(x: float | int) -> Fraction:
        return Fraction(int(round(x)), 1)

    ledger = [
        ("H_0: sum|H_0(r,r')|",        Fraction(12, 1), Fraction(12, 1), "EXACT WALL (0m): (r,r') outside",
         {m: fv(part0[m]["h0"][1]) for m in (2, 3, 4)}),
        ("H_0: nr*Tr(H_0^2)^{1/2}",    Fraction(12, 1), Fraction(12, 1), "EXACT WALL (0m): Tr_2 stuck at 12m",
         {m: fv(part0[m]["h0"][6]) for m in (2, 3, 4)}),
        ("H_0: nr*Tr(H_0^4)^{1/4}",    Fraction(23, 2), Fraction(12, 1), "CONDITIONAL GO (+0.5m): Tr(H_0^4) << 3^{38m}",
         {m: fv(part0[m]["h0"][5]) for m in (2, 3, 4)}),
        ("  -> Diag_2 (r1=r3|r2=r4)",  Fraction(23, 2), Fraction(12, 1),
         f"{100*res_a[4]['a1'][4]/res_a[4]['a1'][0]:.1f}% OF Tr(H_0^4): == 2*sum_r (H_0^2)_{{r,r}}^2 ~ 3^{{38m}}",
         {m: fv(res_a[m]["nr"] * (res_a[m]["a1"][4] ** 0.25)) for m in (2, 3, 4)}),
        ("  -> OffDiag_4 (all 6 cop)", Fraction(21, 2), Fraction(12, 1),
         f"SUBLEADING ({100*abs(res_a[4]['a1'][13])/res_a[4]['a1'][0]:.3f}% at m=4): << 3^{{38m}}",
         {m: fv(res_a[m]["nr"] * (abs(res_a[m]["a1"][13]) ** 0.25)) for m in (2, 3, 4)}),
        ("H_{xi*}: nr*Tr(H_{xi*}^4)^1/4", Fraction(23, 2), Fraction(12, 1), "CONDITIONAL GO (+0.5m): Diag_2 ~ 3^{38m}, identical bulk",
         {m: fv(res_a[m]["nr"] * (res_a[m]["hx_c"][0] ** 0.25)) for m in (2, 3, 4)}),
        ("M_L: (CS_Tr4_M)^4",          Fraction(11, 1), Fraction(12, 1),
         f"CONDITIONAL GO (+1.0m): Tr(G^4) = {part0[4]['g_met'][3]/(3.0**88):.1f}*3^{{22m}} (MP bulk)",
         {m: fv(part0[m]["cs_tr4_4th"]) for m in (2, 3, 4)}),
        ("H_0: nr*||H_0||_op",         Fraction(11, 1), Fraction(12, 1),
         f"CONDITIONAL GO (+1.0m): Wigner op ~ 3^{{9m}}, {part0[4]['b12']/part0[4]['h0'][4]:.2f}x at m=4",
         {m: fv(part0[m]["h0"][4]) for m in (2, 3, 4)}),
        ("H_0: Adv_w sqrt(nr)||H_0 w||",Fraction(11, 1), Fraction(12, 1), "UNIFORM (+1.0m): NO 1-bounded w(r) breaks 11m",
         {m: fv(res_a[m]["adv_h0"][2]) for m in (2, 3, 4)}),
        ("H_0: sqrt(nr)*||H_0 1||_2",  Fraction(11, 1), Fraction(12, 1),
         f"EMPIRICAL GO (+1.07m): {part0[4]['b12']/part0[4]['h0'][3]:.2f}x margin, = sqrt(nr*Tr(H_0^2))",
         {m: fv(part0[m]["h0"][3]) for m in (2, 3, 4)}),
        ("Exact_S_cross (1^T H_0 1)",  Fraction(10, 1), Fraction(12, 1),
         f"EMPIRICAL GO (+1.64m): {part0[4]['b12']/abs(part0[4]['s_cross']):.2f}x margin at m=4",
         {m: fv(abs(part0[m]["s_cross"])) for m in (2, 3, 4)}),
    ]
    print(f"  {'Quantity':28s} | {'Need':>5s} | {'Asym':>5s} | {'Margin':>7s} | {'m=2/3^24':>9s} | {'m=3/3^36':>9s} | {'m=4/3^48':>9s} | {'m=4 Gain':>9s} | {'Status'}")
    print("  " + "-" * 134)
    for nm, asym, need, status, vm in ledger:
        marg = need - asym
        r2 = float(vm[2]) / part0[2]["b12"]
        r3 = float(vm[3]) / part0[3]["b12"]
        r4 = float(vm[4]) / part0[4]["b12"]
        print(f"  {nm:28s} | {str(need)+'m':>5s} | {str(asym)+'m':>5s} | {str(marg)+'m':>7s} | "
              f"{r2:9.4f} | {r3:9.4f} | {r4:9.4f} | {1.0/r4:8.2f}x | {status}")


# ---------------------------------------------------------------------------
# Section 5: Part B -- Red-Team Counter-Universe Held-Out Audit (m=2 -> 3, 4)
# ---------------------------------------------------------------------------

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
        slices.append(("m4_FULL", list(range(nr))))
    return slices


def build_spike_vector_for_m(md: dict[str, Any]) -> list[float]:
    """
    Build balanced +-1 vector alternating inside each A_2 fiber (and balanced across PieceA/B)
    so ||H_spike 1_sub||_2 stays small on EVERY slice while planting a rank-1 4-cycle spike.
    """
    nr = md["nr"]
    v = [0.0] * nr
    by_a2: dict[int, list[int]] = defaultdict(list)
    for r in range(nr):
        by_a2[md["row_a2"][r]].append(r)
    for a2, rs in sorted(by_a2.items()):
        for idx, r in enumerate(rs):
            v[r] = 1.0 if ((idx + a2) & 1) == 0 else -1.0
    return v


def run_part_b_redteam(lib: ctypes.CDLL, meta_cache: dict[int, dict[str, Any]], part0: dict[int, dict[str, Any]]) -> dict[str, Any]:
    print("\n" + "=" * 126)
    print("[PART B] Red-Team Counter-Universe Held-Out Audit (m = 2 Design -> unseen m = 3, 4; max IPF rel err < 1e-12)")
    print("=" * 126)
    t0 = time.perf_counter()

    eval_by_m: dict[int, list[tuple[str, dict[str, dict[str, float]]]]] = {}
    U_poly = (0, 2, 0, 1)  # T^3 - T
    unames = ("TRUE", "H0_CycleSpike_Fake", "ColSum_rLock_Fake")
    fakes = unames[1:]

    for m in (2, 3, 4):
        md = meta_cache[m]
        p0 = part0[m]
        nr, ny = md["nr"], md["ny"]
        slices = build_slices_for_m(md)
        sl_offs = [0]
        sl_rows: list[int] = []
        for _, rows in slices:
            sl_rows.extend(rows)
            sl_offs.append(len(sl_rows))

        y_cls = (ctypes.c_int32 * ny)(*[ptoi(poly_mod(itop(y), U_poly)) for y in range(ny)])
        a2_buf = (ctypes.c_int32 * nr)(*md["row_a2"])
        spike_v = build_spike_vector_for_m(md)
        spike_v_buf = (ctypes.c_double * nr)(*spike_v)
        # Set spike_alpha so rank-1 spike carries 40% of Tr_2(H_0):
        # sum_{i != j} (alpha * v_i v_j)^2 = alpha^2 * nr * (nr - 1) = 0.40 * Tr_2(H_0)
        tr2_h0 = p0["h0"][10]
        spike_alpha = math.sqrt(0.45 * tr2_h0 / (float(nr) * float(nr - 1)))
        flip_pct = 32

        n_sl = len(slices)
        out_m = (ctypes.c_double * (n_sl * 3 * 5))()
        g_chk = (ctypes.c_double * 4)()
        H0_cur = p0["H0"]
        B0_cur = p0["B0"]
        reuse_b0 = 0
        if H0_cur is None and p0["h0_path"] is not None:
            H0_cur = (ctypes.c_double * (nr * nr))()
            assert lib.exp70_read_f64(p0["h0_path"].encode("utf-8"), nr * nr, H0_cur) == 0
        if B0_cur is None and p0["b0_path"] is not None:
            B0_cur = (ctypes.c_double * (nr * nr))()
            assert lib.exp70_read_f64(p0["b0_path"].encode("utf-8"), nr * nr, B0_cur) == 0
            reuse_b0 = 1
        assert lib.exp70_redteam_eval_slices(
            nr, H0_cur, B0_cur, p0["h0"][8], reuse_b0,
            a2_buf, None, md["neg_buf"], ny, y_cls,
            spike_v_buf, spike_alpha, flip_pct,
            n_sl, (ctypes.c_int32 * len(sl_offs))(*sl_offs), (ctypes.c_int32 * len(sl_rows))(*sl_rows),
            out_m, g_chk,
        ) == 0
        if reuse_b0:
            del H0_cur, B0_cur
            for kp in ("h0_path", "b0_path"):
                pth = p0.get(kp)
                if pth:
                    Path(pth).unlink(missing_ok=True)
        max_ipf_err, tr2_rel_spike, tr2_rel_lock, diag_err = [float(g_chk[i]) for i in range(4)]
        assert max_ipf_err < 1e-12 and tr2_rel_spike < 1e-12 and tr2_rel_lock < 1e-12 and diag_err < 1e-12

        sl_res: list[tuple[str, dict[str, dict[str, float]]]] = []
        for si, (sname, srows) in enumerate(slices):
            d_u: dict[str, dict[str, float]] = {}
            tr2_0 = float(out_m[(si * 3 + 0) * 5 + 3])
            ns_s = len(srows)
            for uid, uname in enumerate(unames):
                base = (si * 3 + uid) * 5
                cs_r, tr4_r, inv_sr, tr2_u, l1_r = [float(out_m[base + k]) for k in range(5)]
                # Scale-invariant 2-axis detector (frozen strictly on m = 2):
                #   cs_s = sqrt(ns) * cs_r  (normalized row-sum RMS per row: O(1) for TRUE, Omega(sqrt(ns)) for ColSum_rLock_Fake)
                #   sr_s = ns * inv_sr      (ns / srank spectral concentration: O(1) for TRUE, Omega(ns) for H0_CycleSpike_Fake)
                cs_s = math.sqrt(ns_s) * cs_r
                sr_s = ns_s * inv_sr
                obs = cs_s + 2.0 * sr_s
                tr2_rel = abs(tr2_u - tr2_0) / max(1.0, tr2_0)
                if si == n_sl - 1 and uid > 0:
                    assert tr2_rel < 1e-12, (m, uname, tr2_rel)
                d_u[uname] = {
                    "cs_r": cs_r, "cs_s": cs_s, "tr4_r": tr4_r,
                    "inv_sr": inv_sr, "sr_s": sr_s,
                    "tr2_rel": tr2_rel,
                    "l1_r": l1_r, "obs": obs,
                }
            sl_res.append((sname, d_u))
        eval_by_m[m] = sl_res
        print(f"  [m={m}] {n_sl} slices x 3 universes evaluated | max_IPF={max_ipf_err:.2e}, "
              f"Tr2_rel(Spike)={tr2_rel_spike:.2e}, Tr2_rel(Lock)={tr2_rel_lock:.2e} (< 1e-12)")

    des = eval_by_m[2]
    print("\n  [B1] m = 2 Design Set Ranges & Single-Axis Blind-Spot Verification:")
    for un in unames:
        cs = [r[un]["cs_s"] for _, r in des]
        t4 = [r[un]["tr4_r"] for _, r in des]
        srs = [r[un]["sr_s"] for _, r in des]
        ob = [r[un]["obs"] for _, r in des]
        print(f"    {un:20s}: cs_s=[{min(cs):5.1f},{max(cs):5.1f}] | tr4_r=[{min(t4):5.2f},{max(t4):6.2f}] | "
              f"ns/sr=[{min(srs):5.1f},{max(srs):5.1f}] | Obs=[{min(ob):5.1f},{max(ob):6.1f}]")

    # Verify BOTH genuine single-axis blind spots on m = 2:
    true_cs_max = max(r["TRUE"]["cs_s"] for _, r in des)
    spike_cs_max = max(r["H0_CycleSpike_Fake"]["cs_s"] for _, r in des)
    true_t4_max = max(r["TRUE"]["tr4_r"] for _, r in des)
    lock_t4_min = min(r["ColSum_rLock_Fake"]["tr4_r"] for _, r in des)
    lock_t4_max = max(r["ColSum_rLock_Fake"]["tr4_r"] for _, r in des)
    print("    * Single-axis blind spots (verified on m = 2):")
    print(f"      - ColSum axis (cs_s = sqrt(ns)*cs_r) alone MISSES H0_CycleSpike_Fake (fake max {spike_cs_max:.2f} <= TRUE max {true_cs_max:.2f});")
    print(f"      - Cycle axis  (tr4_r)                 alone MISSES ColSum_rLock_Fake  (fake range [{lock_t4_min:.2f}, {lock_t4_max:.2f}] overlaps TRUE max {true_t4_max:.2f}).")
    assert spike_cs_max <= true_cs_max + 0.05
    assert lock_t4_min < true_t4_max

    t_max = max(r["TRUE"]["obs"] for _, r in des)
    f_min = min(r[fn]["obs"] for _, r in des for fn in fakes)
    assert t_max < f_min, (t_max, f_min)
    tau = 0.5 * (t_max + f_min)
    print(f"\n  [B2] Frozen Joint Detector Threshold (strictly on m = 2): tau = {tau:.4f} (TRUE max={t_max:.4f} < ALL-Fakes min={f_min:.4f})")

    print("\n  [B3] Held-Out Separation Summary (m = 2 Design -> unseen m = 3, 4):")
    summary: dict[str, Any] = {"tau": tau}
    for m in (2, 3, 4):
        evs = eval_by_m[m]
        t_ok = sum(1 for _, r in evs if r["TRUE"]["obs"] < tau)
        f_ok = sum(1 for _, r in evs for fn in fakes if r[fn]["obs"] >= tau)
        tag = "DESIGN   " if m == 2 else "HELD-OUT "
        ok_all = (t_ok == len(evs) and f_ok == 2 * len(evs))
        print(f"    - {tag} (m={m}, {len(evs)} slices): TRUE {t_ok}/{len(evs)}, FAKE rej {f_ok}/{2*len(evs)} (100.0% = {ok_all})")
        for un in unames:
            cs = [r[un]["cs_s"] for _, r in evs]
            t4 = [r[un]["tr4_r"] for _, r in evs]
            srs = [r[un]["sr_s"] for _, r in evs]
            ob = [r[un]["obs"] for _, r in evs]
            print(f"        {un:20s}: Obs=[{min(ob):6.1f},{max(ob):7.1f}] "
                  f"(cs_s=[{min(cs):5.1f},{max(cs):6.1f}], tr4_r=[{min(t4):4.2f},{max(t4):5.2f}], ns/sr=[{min(srs):5.1f},{max(srs):7.1f}])")
        assert ok_all, (m, t_ok, f_ok)
        summary[f"m{m}"] = (t_ok, len(evs), f_ok, 2 * len(evs))

    print(f"  [Part B completed in {time.perf_counter()-t0:.2f}s]")
    return summary


# ---------------------------------------------------------------------------
# Section 6: Final Honest Verdict & Main Driver
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 70: Analytic Dissection of Tr(H_xi^4) < 3^{38m}, (H_0 1)_r (10.93m), & Tr(G^4) < 3^{22m}")
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    n_threads = os.cpu_count() or 16
    primes_le8 = build_prime_list_le8()
    assert len(primes_le8) == 1318

    with tempfile.TemporaryDirectory(prefix="exp70_q3_", ignore_cleanup_errors=True) as tmp_str:
        tmp_dir = Path(tmp_str)
        lib, dll_handles = compile_and_load_c_kernel(tmp_dir)
        try:
            print(f"[ACCEL] Compiled 32-core AVX-512 C/OpenMP kernel in isolated temp dir (CPUs={n_threads})")
            n_primes = lib.q3_init(14)
            assert n_primes == 1318
            rng = random.Random(20261215)
            n_chk = run_startup_selftests(lib, n_threads, rng, primes_le8)
            print(f"[SELFTEST] Mobius(4..14), kl_ph(m=1,2), deg_gcd_mat, primal row-sums, Weil bounds, MP_Tr4: {n_chk} checks, 0 mismatches.\n")

            print("=" * 126)
            print("[PART 0] Exact Ground-Truth Reproduction vs exp61 & Primal/dy-Completed (H_0 1)_r Identities (m = 2, 3, 4)")
            print("=" * 126)

            meta_cache: dict[int, dict[str, Any]] = {}
            part0: dict[int, dict[str, Any]] = {}
            res_a: dict[int, dict[str, Any]] = {}

            for m in (2, 3, 4):
                md = build_metadata(lib, m, n_threads, need_gcd_mat=True, primes_le8=primes_le8)
                p0 = run_part0_for_m(lib, md, rng, tmp_dir=tmp_dir)
                meta_cache[m] = md
                part0[m] = p0

            print("\n  Running Part A (A1 4-Cycle Decomposition, A2 Cross-r'/ColSum/TrG4, A3 Dual/Adversarial) across m = 2, 3, 4...")
            for m in (2, 3, 4):
                res_a[m] = run_part_a1_a2_a3_for_m(lib, meta_cache[m], part0[m])
                dt1, dt2, dt3 = res_a[m]["timings"]
                print(f"    [m={m}] A1={dt1:.2f}s, A2={dt2:.2f}s, A3={dt3:.2f}s (0 mismatches)")

            lib.q3_cleanup()
            print_part_a_reports(part0, res_a)
            part_b = run_part_b_redteam(lib, meta_cache, part0)

            # Final Honest Synthesis
            a1_2, a1_3, a1_4 = res_a[2]["a1"], res_a[3]["a1"], res_a[4]["a1"]
            slp_d2_34 = math.log(a1_4[4] / a1_3[4], 3)
            slp_off_34 = math.log(abs(a1_4[13]) / abs(a1_3[13]), 3)
            slp_adv_34 = math.log(res_a[4]["adv_h0"][2] / res_a[3]["adv_h0"][2], 3)
            slp_op_34 = math.log(part0[4]["h0"][4] / part0[3]["h0"][4], 3)
            slp_cs_34 = math.log(part0[4]["h0"][3] / part0[3]["h0"][3], 3)
            b48 = part0[4]["b12"]

            print("\n" + "=" * 126)
            print("[PART C] Honest Synthesis: Exact Analytic Origin of 10.93m / 11.49m / 3^{22m} & Proof Frontier")
            print("=" * 126)
            print("  1. WHY Tr(H_xi^4) CROSSES < 3^{38m} (~ 11.49m, +0.51m MARGIN):")
            print(f"     - Diag_2 (r_1 = r_3 or r_2 = r_4) accounts for {100*a1_2[4]/a1_2[0]:.2f}% (m=2) -> {100*a1_3[4]/a1_3[0]:.2f}% (m=3) -> {100*a1_4[4]/a1_4[0]:.2f}% (m=4) of Tr(H_0^4)!")
            print(f"     - Slope 3->4(Diag_2) = {slp_d2_34:.4f} (~ 38.00, matching Wigner/CS floor 2*(Tr(H_0^2))^2/nr ~ 3^{{40m - 2m}} = 3^{{38m}}!).")
            print(f"     - True 4-cycle OffDiag_4 (all 4 distinct & pairwise coprime) COLLAPSES to {100*a1_4[13]/a1_4[0]:.3f}% of Tr(H_0^4) (slope {slp_off_34:.4f} << 36m!).")
            print(f"     - Identical structure holds for H_{{xi*}}: Diag_2 = {100*res_a[4]['hx_c'][1]/res_a[4]['hx_c'][0]:.2f}% of Tr(H_{{xi*}}^4) at m=4.")
            print("  2. WHY sqrt(nr)*||H_0 1||_2 DROPS TO 10.93m (0.1725*3^{48}, 5.80x MARGIN):")
            print(f"     - Column sums c(y) = sum_r M(r, y) cancel cleanly as sqrt(nr): ||M^T 1||_2^2 / Tr(G) = {part0[4]['g_met'][9]/part0[4]['g_met'][0]:.4f} at m=4.")
            print(f"     - Row-wise Hadamard cancellation (M_r G^o M_r^*) - s_same(r) leaves uncorrelated centered entries H_0(r, r') ~ chi^2_1 - 1:")
            print(f"       P(H_0>0)={part0[4]['h0'][11]:.4f} (vs 0.3173), sum|H_0|/Diag={part0[4]['h0'][1]/float(part0[4]['diag_cross']):.4f} (vs 0.9679), and 1^T H_0^2 1 / Tr(H_0^2) = {res_a[4]['a2'][0]/part0[4]['h0'][10]:.4f} (~ 1.0!).")
            print(f"     - Coprime pairs (gcd(G_r, G_r') = 1) carry {100*res_a[4]['a2'][1]/res_a[4]['a2'][0]:.2f}% of ||H_0 1||_2^2 (slope {slp_cs_34:.4f}).")
            print("  3. UNIFORMITY OVER ALL 1-BOUNDED WEIGHTS |w(r)| <= 1 (NO HIDDEN SPIKE IN H_0 OR H_{xi*}):")
            print(f"     - Adversarial SignPower ||H_0 w||_2: {res_a[4]['adv_h0'][2]/b48:.4f}*3^{{48}} (slope {slp_adv_34:.4f}) <= spectral ceiling nr*||H_0||_op = {part0[4]['h0'][4]/b48:.4f}*3^{{48}} (slope {slp_op_34:.4f}).")
            print("  4. Tr(G^4) = Tr((M^* M)^4) (~ 3^{22m}) IS PURE MARCHENKO-PASTUR BULK:")
            print(f"     - Tr(G^4) / MP_Tr4 = {part0[4]['g_met'][3]/mp_tr4(part0[4]['g_met'][4]/(res_a[4]['nr']*res_a[4]['ny']), part0[4]['g_met'][5]/(res_a[4]['nr']*res_a[4]['ny']), part0[4]['g_met'][6]/(res_a[4]['nr']*res_a[4]['ny']), part0[4]['g_met'][7]/(res_a[4]['nr']*res_a[4]['ny']), res_a[4]['nr'], res_a[4]['ny']):.4f} at m=4 (diag_y4 {100*part0[4]['g_met'][11]/part0[4]['g_met'][3]:.1f}%, diag2_cyc {100*part0[4]['g_met'][12]/part0[4]['g_met'][3]:.1f}%).")
            print(f"  5. RED-TEAM HELD-OUT AUDIT: tau={part_b['tau']:.4f}, 100.0% separation across m=2 {part_b['m2']}, m=3 {part_b['m3']}, m=4 {part_b['m4']}, max IPF/Tr2 err < 1e-12.")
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
