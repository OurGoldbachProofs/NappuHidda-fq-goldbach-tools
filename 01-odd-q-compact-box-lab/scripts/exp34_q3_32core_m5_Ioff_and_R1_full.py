#!/usr/bin/env python3
"""
exp34_q3_32core_m5_Ioff_and_R1_full.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 34 (q = 3, n = 3m + 2):
Local 32-Core C++/OpenMP/AVX-512 Exact m = 1..5 I_off Anatomy & Full m = 5 R=1 / Piece B2 Engine:

1. Part 1 -- Exact m = 1..5 (n = 5..17, all 243 monic A_2, all 729 A_1 at m=5):
   - Exact integer / Eisenstein Z[w_3] evaluation of T_{A_2}(S', A_1) and W_{A_2}(y_0, A_1).
   - Diag(A_2 = A_2') vs Off(A_2 != A_2') decomposition of ||T_avg||_F^2 and ||W_avg||_F^2 across:
       * S' = 0 vs S' != 0 (T_avg) and y_0 = 0 vs y_0 != 0 (W_avg),
       * Piece A x Piece A, Piece B x Piece B, Piece B2 (P_1 P_2 R) x Piece B2,
         Smooth x Smooth, and all cross-piece terms (2 Re<A, B>, etc.),
       * gcd(A_2, A_2') = 1 vs gcd(A_2, A_2') != 1 (for A_2 != A_2'), cross-verified
         between exact Mobius inversion over divisors D and direct O(N_{A2}^2) pair sums!
   - Per-row (S'-wise, y_0-wise), per-column (A_1-wise), and entry-wise ratio distributions
     (Tot / Diag) across m = 3, 4, 5 (min, p5, median, p95, max, max/min, deg A_1 splits).
   - Exact 5-point log_3 scaling slopes (m = 1..5 incremental and OLS fits) for |Off| vs
     Diag ~ 3^{4m} and trivial 3^{5m} (and W_avg vs 3^{5m}, 3^{6m}).

2. Part 2 -- Exact m = 1..4 Cross-Verification + ALL-ROWS m = 5 M_glob[R=1] & Piece B2:
   - Cross-verifies m = 1, 2, 3, 4 against exp28/exp29 checkpoints (0 mismatches).
   - Computes ALL-ROWS m = 5 (N_y = 59,049) M_glob[R=1] (11,070 rows, deg P = 16) via an
     AVX-512 bitplane chi(t-1)*chi(t+1) kernel + exact AVX-512 row-Gram K_row = M M^T
     (0 mismatches vs T_avg[0, A_1] dual sums), extracting ||M_glob[R=1]||_op, op/MP,
     gap12, Tr2/MP, Tr3/MP, CS_op / 3^{3m}, and m = 4 -> 5 scaling slopes.
   - Benchmarks 1 Lanczos step first, then evaluates ALL-ROWS m = 5 Piece B2 (21,192 rows)
     via fused OpenMP streaming Lanczos + large contiguous A_2-slice K_row for Tr2/MP, Tr3/MP.
"""

from __future__ import annotations

import argparse
import cmath
import ctypes
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


# ---------------------------------------------------------------------------
# Section 0: Pure-Python Reference Helpers & Checkpoints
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
    return a if lc == 1 else tuple((c * lc) % 3 for c in a)


def poly_gcd(a: Poly, b: Poly) -> Poly:
    while b:
        _, r = poly_divmod(a, b)
        a, b = b, r
    return poly_monic(a)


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


def mp_tr2(sig2: float, m4: float, nr: int, nc: int) -> float:
    return (sig2 * sig2) * nr * nc * max(0, nr + nc - 2) + m4 * nr * nc


def mp_tr3(sig2: float, m4: float, m6: float, nr: int, nc: int) -> float:
    rc = nr * nc
    return (
        rc * m6
        + 3.0 * rc * max(0, nr + nc - 2) * m4 * sig2
        + rc * (nr * nr + 3 * nr * nc + nc * nc - 6 * (nr + nc) + 7) * (sig2 ** 3)
    )


def ols_slope(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 0 else 0.0


def quantiles(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"n": 0, "min": 0.0, "p5": 0.0, "med": 0.0, "mean": 0.0, "p95": 0.0, "max": 0.0, "max_min": 0.0}
    s = sorted(vals)
    n = len(s)
    def q(f: float) -> float:
        pos = f * (n - 1)
        lo = int(math.floor(pos))
        hi = min(n - 1, lo + 1)
        frac = pos - lo
        return s[lo] * (1.0 - frac) + s[hi] * frac
    mn, mx = s[0], s[-1]
    return {
        "n": n, "min": mn, "p5": q(0.05), "med": q(0.50), "mean": sum(s) / n,
        "p95": q(0.95), "max": mx, "max_min": (mx / mn) if mn > 0 else float("inf"),
    }


# ---------------------------------------------------------------------------
# Section 1: Embedded C++ OpenMP + AVX-512 High-Speed Engine
# ---------------------------------------------------------------------------

CPP_ENGINE_SRC = r"""
#include <cstdint>
#include <cstring>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <array>
#include <algorithm>
#include <omp.h>
#include <immintrin.h>

#ifdef _WIN32
#include <malloc.h>
#define AALLOC(sz, al) _aligned_malloc((sz), (al))
#define AFREE(p) _aligned_free((p))
#define EXPORT __declspec(dllexport)
#else
#define AALLOC(sz, al) aligned_alloc((al), (((sz) + (al) - 1) / (al)) * (al))
#define AFREE(p) free((p))
#define EXPORT
#endif

extern "C" {

static int32_t POW3[21];
static int32_t HALF_P1[19];
static int32_t BIT5_TO_B3[1024];
static int32_t BIT6_TO_B3[4096];
static uint8_t ADD5[243][243];
static int32_t ADD5_I[243][243], SUB5_I[243][243], NEG5_I[243];
static uint64_t SWAR_M1 = 0x1249249249249249ULL;
static uint64_t SWAR_M2 = 0x2492492492492492ULL;
static uint64_t SWAR_M4 = 0x4924924924924924ULL;
static bool g_tbl_init = false;

static void ensure_tables() {
    if (g_tbl_init) return;
    POW3[0] = 1;
    for (int i = 1; i <= 20; i++) POW3[i] = POW3[i - 1] * 3;
    for (int k = 0; k <= 18; k++) HALF_P1[k] = (POW3[k] + 1) / 2;
    memset(BIT5_TO_B3, 0, sizeof(BIT5_TO_B3));
    for (int m1 = 0; m1 < 32; m1++) {
        for (int m2 = 0; m2 < 32; m2++) {
            if (m1 & m2) continue;
            int v = 0;
            for (int i = 0; i < 5; i++) {
                int c = ((m1 >> i) & 1) ? 1 : (((m2 >> i) & 1) ? 2 : 0);
                v += c * POW3[i];
            }
            BIT5_TO_B3[m1 | (m2 << 5)] = v;
        }
    }
    memset(BIT6_TO_B3, 0, sizeof(BIT6_TO_B3));
    for (int m1 = 0; m1 < 64; m1++) {
        for (int m2 = 0; m2 < 64; m2++) {
            if (m1 & m2) continue;
            int v = 0;
            for (int i = 0; i < 6; i++) {
                int c = ((m1 >> i) & 1) ? 1 : (((m2 >> i) & 1) ? 2 : 0);
                v += c * POW3[i];
            }
            BIT6_TO_B3[m1 | (m2 << 6)] = v;
        }
    }
    for (int a = 0; a < 243; a++) {
        int a0 = a % 3, a1 = (a / 3) % 3, a2 = (a / 9) % 3, a3 = (a / 27) % 3, a4 = (a / 81) % 3;
        NEG5_I[a] = ((3 - a0) % 3) + 3 * ((3 - a1) % 3) + 9 * ((3 - a2) % 3) + 27 * ((3 - a3) % 3) + 81 * ((3 - a4) % 3);
        for (int b = 0; b < 243; b++) {
            int b0 = b % 3, b1 = (b / 3) % 3, b2 = (b / 9) % 3, b3 = (b / 27) % 3, b4 = (b / 81) % 3;
            ADD5_I[a][b] = ((a0 + b0) % 3) + 3 * ((a1 + b1) % 3) + 9 * ((a2 + b2) % 3) + 27 * ((a3 + b3) % 3) + 81 * ((a4 + b4) % 3);
            SUB5_I[a][b] = ((a0 - b0 + 3) % 3) + 3 * ((a1 - b1 + 3) % 3) + 9 * ((a2 - b2 + 3) % 3) + 27 * ((a3 - b3 + 3) % 3) + 81 * ((a4 - b4 + 3) % 3);
            ADD5[a][b] = (uint8_t)ADD5_I[a][b];
        }
    }
    g_tbl_init = true;
}

static inline int32_t neg20(int32_t a) {
    int32_t c0 = a % 243; a /= 243;
    int32_t c1 = a % 243; a /= 243;
    int32_t c2 = a % 243; a /= 243;
    int32_t c3 = a;
    return NEG5_I[c0] + 243 * (NEG5_I[c1] + 243 * (NEG5_I[c2] + 243 * NEG5_I[c3]));
}
static inline int32_t add10(int32_t a, int32_t b) {
    return ADD5_I[a % 243][b % 243] + 243 * ADD5_I[a / 243][b / 243];
}
static inline uint64_t idx_to_swar(int32_t idx) {
    uint64_t sw = 0; int sh = 0;
    while (idx > 0) { sw |= (uint64_t)(idx % 3) << sh; idx /= 3; sh += 3; }
    return sw;
}
static inline int32_t swar_to_idx(uint64_t sw) {
    if (sw == 0ULL) return 0;
    int d = (63 - __builtin_clzll(sw)) / 3;
    int32_t v = 0;
    for (int i = d; i >= 0; i--) v = v * 3 + (int)((sw >> (3 * i)) & 7ULL);
    return v;
}
static inline int swar_deg(uint64_t a) { return a == 0ULL ? -1 : (63 - __builtin_clzll(a)) / 3; }
static inline uint64_t swar_neg(uint64_t a) { return ((a & SWAR_M1) << 1) | ((a & SWAR_M2) >> 1); }
static inline uint64_t swar_add(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    uint64_t ov = ((s + SWAR_M1) & SWAR_M4) >> 2;
    return s - ov - (ov << 1);
}
static inline uint64_t swar_sub(uint64_t a, uint64_t b) { return swar_add(a, swar_neg(b)); }
static uint64_t swar_mul(uint64_t a, uint64_t b) {
    if (!a || !b) return 0ULL;
    int da = swar_deg(a);
    uint64_t nb = swar_neg(b), acc = 0ULL;
    for (int i = 0; i <= da; i++) {
        int c = (int)((a >> (3 * i)) & 7ULL);
        if (c == 1) acc = swar_add(acc, b << (3 * i));
        else if (c == 2) acc = swar_add(acc, nb << (3 * i));
    }
    return acc;
}
static inline uint64_t swar_mod(uint64_t a, uint64_t b, int db) {
    int da = swar_deg(a);
    if (da < db) return a;
    if ((int)((b >> (3 * db)) & 7ULL) == 2) b = swar_neg(b);
    uint64_t neg_b = swar_neg(b);
    while (da >= db) {
        int rc = (int)(a >> (3 * da)), sh = 3 * (da - db);
        a = swar_add(a, (rc == 1 ? neg_b : b) << sh);
        da = swar_deg(a);
    }
    return a;
}
static void swar_divmod(uint64_t a, uint64_t b, uint64_t* q_out, uint64_t* r_out) {
    int db = swar_deg(b), da = swar_deg(a);
    if (da < db) { if (q_out) *q_out = 0ULL; if (r_out) *r_out = a; return; }
    int inv_lc = (int)((b >> (3 * db)) & 7ULL);
    uint64_t nb = swar_neg(b), q = 0ULL, rem = a;
    for (int k = da - db; k >= 0; k--) {
        int rc = (int)((rem >> (3 * (k + db))) & 7ULL);
        if (rc) {
            int c = (rc == inv_lc) ? 1 : 2;
            q |= ((uint64_t)c) << (3 * k);
            rem = swar_add(rem, ((c == 1) ? nb : b) << (3 * k));
        }
    }
    if (q_out) *q_out = q;
    if (r_out) *r_out = rem;
}
static uint64_t swar_inv_mod(uint64_t a, uint64_t m) {
    uint64_t or_v = swar_mod(a, m, swar_deg(m)), r = m, os_v = 1ULL, s = 0ULL;
    while (r) {
        uint64_t q, rem;
        swar_divmod(or_v, r, &q, &rem);
        or_v = r; r = rem;
        uint64_t ns = swar_sub(os_v, swar_mul(q, s));
        os_v = s; s = ns;
    }
    if (swar_deg(or_v) != 0) return 0ULL;
    if (or_v == 2ULL) os_v = swar_neg(os_v);
    return swar_mod(os_v, m, swar_deg(m));
}
static int chi_swar_u64(uint64_t a, uint64_t b, int db) {
    if (a == 0) return 0;
    int da = swar_deg(a);
    if (da >= db) {
        a = swar_mod(a, b, db);
        if (a == 0) return 0;
        da = swar_deg(a);
    }
    int res = 1;
    while (da > 0) {
        if ((int)(a >> (3 * da)) == 2) { if (db & 1) res = -res; a = swar_neg(a); }
        if ((da & 1) && (db & 1)) res = -res;
        uint64_t neg_a = swar_neg(a);
        while (db >= da) {
            int rc = (int)(b >> (3 * db)), sh = 3 * (db - da);
            b = swar_add(b, (rc == 1 ? neg_a : a) << sh);
            if (b == 0) return 0;
            db = swar_deg(b);
        }
        std::swap(a, b); std::swap(da, db);
    }
    return (a == 1) ? res : ((db & 1) ? -res : res);
}

// Polynomial array ops (up to deg 20)
static void poly_divmod_a(const int32_t* a, int da, const int32_t* b, int db, int32_t* q, int* dq_out, int32_t* r, int* dr_out) {
    int32_t rem[48]; std::memset(rem, 0, sizeof(rem));
    for (int i = 0; i <= da; ++i) rem[i] = a[i];
    if (q) std::memset(q, 0, sizeof(int32_t) * std::max(1, da - db + 1));
    if (da < db) {
        if (dq_out) *dq_out = -1;
        for (int i = 0; i <= da; ++i) r[i] = rem[i];
        *dr_out = da; return;
    }
    int inv_lc = b[db];
    for (int k = da - db; k >= 0; --k) {
        int rc = rem[k + db] % 3;
        if (rc) {
            int c = (rc * inv_lc) % 3;
            if (q) q[k] = c;
            for (int j = 0; j <= db; ++j) if (b[j]) rem[k + j] = (rem[k + j] - c * b[j] + 9) % 3;
        }
    }
    if (dq_out) { int dq = da - db; while (dq >= 0 && q[dq] == 0) --dq; *dq_out = dq; }
    int dr = db - 1; while (dr >= 0 && rem[dr] == 0) --dr;
    for (int i = 0; i <= dr; ++i) r[i] = rem[i];
    *dr_out = dr;
}
static void poly_gcd_a(const int32_t* a, int da, const int32_t* b, int db, int32_t* out_g, int* dg_out) {
    int32_t x[24], y[24], r[24];
    std::memset(x, 0, sizeof(x)); std::memset(y, 0, sizeof(y));
    for (int i = 0; i <= da; ++i) x[i] = a[i];
    for (int i = 0; i <= db; ++i) y[i] = b[i];
    int dx = da, dy = db;
    while (dy >= 0) {
        int dr = -1; poly_divmod_a(x, dx, y, dy, nullptr, nullptr, r, &dr);
        for (int i = 0; i <= dy; ++i) x[i] = y[i]; dx = dy;
        for (int i = 0; i <= dr; ++i) y[i] = r[i]; dy = dr;
    }
    if (dx >= 0) { int inv_lc = x[dx]; for (int i = 0; i <= dx; ++i) out_g[i] = (x[i] * inv_lc) % 3; }
    *dg_out = dx;
}
static bool poly_inv_mod_arr(const int32_t* a, int da, const int32_t* m, int dm, int32_t* out_inv) {
    int32_t or_[24], r[24], os_[24], s[24], q[24], tmp[24];
    std::memset(or_, 0, sizeof(or_)); std::memset(r, 0, sizeof(r));
    std::memset(os_, 0, sizeof(os_)); std::memset(s, 0, sizeof(s));
    for (int i = 0; i <= da; ++i) or_[i] = a[i];
    for (int i = 0; i <= dm; ++i) r[i] = m[i];
    int dor = da, dr = dm;
    while (dor >= dr) {
        int c = (or_[dor] * r[dr]) % 3, sh = dor - dr;
        for (int j = 0; j <= dr; ++j) or_[sh + j] = (or_[sh + j] - c * r[j] + 9) % 3;
        while (dor >= 0 && or_[dor] == 0) --dor;
    }
    os_[0] = 1; int dos = 0, ds = -1;
    while (dr >= 0) {
        std::memset(q, 0, sizeof(q));
        int dq = dor - dr;
        if (dq >= 0) {
            int inv_lc = r[dr];
            for (int k = dq; k >= 0; --k) {
                int c = (or_[k + dr] * inv_lc) % 3; q[k] = c;
                if (c) for (int j = 0; j <= dr; ++j) or_[k + j] = (or_[k + j] - c * r[j] + 9) % 3;
            }
            while (dor >= 0 && or_[dor] == 0) --dor;
        }
        std::memset(tmp, 0, sizeof(tmp));
        for (int i = 0; i <= dos; ++i) tmp[i] = os_[i];
        if (dq >= 0 && ds >= 0) {
            for (int i = 0; i <= dq; ++i) if (q[i])
                for (int j = 0; j <= ds; ++j) tmp[i + j] = (tmp[i + j] - q[i] * s[j] + 9) % 3;
        }
        int dtmp = std::max(dos, (dq >= 0 && ds >= 0) ? dq + ds : -1);
        while (dtmp >= 0 && tmp[dtmp] == 0) --dtmp;
        for (int i = 0; i <= std::max(dor, dr); ++i) std::swap(or_[i], r[i]);
        std::swap(dor, dr);
        for (int i = 0; i < 24; ++i) { os_[i] = s[i]; s[i] = tmp[i]; }
        dos = ds; ds = dtmp;
    }
    if (dor != 0) return false;
    int inv_c = or_[0];
    if (dm > 0) std::memset(out_inv, 0, sizeof(int32_t) * dm);
    for (int i = 0; i <= dos && i < dm; ++i) out_inv[i] = (os_[i] * inv_c) % 3;
    return true;
}

// ---------------------------------------------------------------------------
// Global Sieve & Prime Cache (Primes deg <= 8)
// ---------------------------------------------------------------------------
struct PrimeInfo { int deg; int32_t idx; uint64_t sw; int32_t kl_off; };
static int8_t *g_mu = nullptr;
static int8_t *g_is_irr = nullptr;
static int g_max_mu_deg = -1;
static std::vector<PrimeInfo> g_primes;
static int g_n_primes_le6 = 0;
static std::vector<int32_t> g_kl_pool;
static int32_t g_prime_id_map[19683];
static std::vector<uint16_t> g_ym_pool;
static int g_ym_m = -1;

static void fft3_zw3(int64_t *re_a, int64_t *re_b, int d) {
    int N = POW3[d];
    int step = 1;
    for (int st = 0; st < d; st++) {
        int stride = step * 3;
        for (int base = 0; base < N; base += stride) {
            for (int i = 0; i < step; i++) {
                int i0 = base + i, i1 = i0 + step, i2 = i0 + 2 * step;
                int64_t a0 = re_a[i0], b0 = re_b[i0];
                int64_t a1 = re_a[i1], b1 = re_b[i1];
                int64_t a2 = re_a[i2], b2 = re_b[i2];
                int64_t a1w = -b1, b1w = a1 - b1, a1w2 = b1 - a1, b1w2 = -a1;
                int64_t a2w = -b2, b2w = a2 - b2, a2w2 = b2 - a2, b2w2 = -a2;
                re_a[i0] = a0 + a1 + a2;     re_b[i0] = b0 + b1 + b2;
                re_a[i1] = a0 + a1w + a2w2;  re_b[i1] = b0 + b1w + b2w2;
                re_a[i2] = a0 + a1w2 + a2w;  re_b[i2] = b0 + b1w2 + b2w;
            }
        }
        step = stride;
    }
}

static void build_single_prime_kl_tbl(uint64_t P_sw, int d, int32_t *out_tbl) {
    int N = POW3[d];
    std::vector<int64_t> ra(N, 0), rb(N, 0);
    for (int z_idx = 0; z_idx < N; z_idx++) {
        uint64_t z = idx_to_swar(z_idx);
        uint64_t z2m1 = swar_sub(swar_mul(z, z), 1ULL);
        ra[z_idx] = (int64_t)chi_swar_u64(z2m1, P_sw, d);
    }
    fft3_zw3(ra.data(), rb.data(), d);
    int M[10][10];
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < d; j++) {
            uint64_t tipj = 1ULL << (3 * (i + j));
            uint64_t rm = swar_mod(tipj, P_sw, d);
            M[i][j] = (int)((rm >> (3 * (d - 1))) & 7ULL);
        }
    }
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
}

EXPORT int exp34_init(int max_mu_deg) {
    ensure_tables();
    if (max_mu_deg < 1 || max_mu_deg > 14) return -1;
    g_max_mu_deg = max_mu_deg;
    int sz = POW3[max_mu_deg + 1];
    if (g_mu) free(g_mu);
    if (g_is_irr) free(g_is_irr);
    g_mu = (int8_t*)calloc((size_t)sz, 1);
    g_is_irr = (int8_t*)calloc((size_t)sz, 1);
    std::vector<uint64_t> sw_tbl(sz);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < sz; i++) sw_tbl[i] = idx_to_swar(i);
    for (int d = 1; d <= max_mu_deg; d++) {
        for (int idx = POW3[d]; idx < 2 * POW3[d]; idx++) g_is_irr[idx] = 1;
    }
    g_mu[1] = 1;
    for (int d = 1; d <= max_mu_deg; d++) {
        for (int p_idx = POW3[d]; p_idx < 2 * POW3[d]; p_idx++) {
            if (!g_is_irr[p_idx]) continue;
            uint64_t p_sw = sw_tbl[p_idx];
            if (d <= max_mu_deg / 2) {
                for (int md = 1; md <= max_mu_deg - d; md++) {
                    for (int m_idx = POW3[md]; m_idx < 2 * POW3[md]; m_idx++) {
                        g_is_irr[swar_to_idx(swar_mul(p_sw, sw_tbl[m_idx]))] = 0;
                    }
                }
            }
            for (int md = max_mu_deg - d; md >= 0; md--) {
                for (int m_idx = POW3[md]; m_idx < 2 * POW3[md]; m_idx++) {
                    int8_t mv = g_mu[m_idx];
                    if (mv != 0) g_mu[swar_to_idx(swar_mul(p_sw, sw_tbl[m_idx]))] = -mv;
                }
            }
        }
    }
    for (int i = 0; i < 19683; i++) g_prime_id_map[i] = -1;
    int max_pdeg = std::min(max_mu_deg, 8);
    g_primes.clear(); g_n_primes_le6 = 0;
    int pool_sz = 0;
    for (int d = 1; d <= max_pdeg; d++) {
        for (int idx = POW3[d]; idx < 2 * POW3[d]; idx++) {
            if (g_is_irr[idx]) {
                PrimeInfo pi;
                pi.deg = d; pi.idx = idx; pi.sw = sw_tbl[idx]; pi.kl_off = pool_sz;
                g_prime_id_map[idx] = (int32_t)g_primes.size();
                g_primes.push_back(pi);
                if (d <= 6) g_n_primes_le6++;
                pool_sz += POW3[d];
            }
        }
    }
    g_kl_pool.resize(pool_sz);
    #pragma omp parallel for schedule(dynamic, 4)
    for (int i = 0; i < (int)g_primes.size(); i++) {
        build_single_prime_kl_tbl(g_primes[i].sw, g_primes[i].deg, g_kl_pool.data() + g_primes[i].kl_off);
    }
    return (int)g_primes.size();
}

EXPORT void exp34_get_sieve(int8_t* out_mu, int8_t* out_irr) {
    int sz = POW3[g_max_mu_deg + 1];
    std::memcpy(out_mu, g_mu, sz);
    std::memcpy(out_irr, g_is_irr, sz);
}

EXPORT void exp34_prepare_ym_cache(int m) {
    if (g_ym_m == m) return;
    int ny = POW3[2 * m];
    int np = (int)g_primes.size();
    g_ym_pool.resize((size_t)np * ny);
    std::vector<uint64_t> y_sw(ny);
    for (int yi = 0; yi < ny; yi++) y_sw[yi] = idx_to_swar(yi);
    #pragma omp parallel for schedule(dynamic, 8)
    for (int pid = 0; pid < np; pid++) {
        uint64_t P_sw = g_primes[pid].sw;
        int dp = g_primes[pid].deg;
        uint16_t *dst = g_ym_pool.data() + (size_t)pid * ny;
        for (int yi = 0; yi < ny; yi++) dst[yi] = (uint16_t)swar_to_idx(swar_mod(y_sw[yi], P_sw, dp));
    }
    g_ym_m = m;
}

EXPORT void exp34_classify_pairs(int m, int n_a2, const int32_t* A2_idx_list, int8_t* out_cls, int32_t* out_Q_idx, int8_t* out_is_R1, int32_t* out_fac_pidx, int32_t* out_fac_cnt) {
    ensure_tables();
    const int32_t nA1 = POW3[m + 1];
    const int dG = 3 * m + 1;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int ia = 0; ia < n_a2; ++ia) {
        int32_t A2_c[8] = {0};
        { int x = A2_idx_list[ia]; for (int k = 0; k <= m; ++k) { A2_c[k] = x % 3; x /= 3; } }
        int32_t tA23_c[20] = {0};
        for (int k = 0; k <= m; ++k) tA23_c[3 * k + 1] = A2_c[k];
        for (int c = 0; c < nA1; ++c) {
            int pos = ia * nA1 + c;
            if (c == 0) {
                out_cls[pos] = 0; out_Q_idx[pos] = 0;
                if (out_is_R1) out_is_R1[pos] = 0;
                if (out_fac_cnt) out_fac_cnt[pos] = 0;
                continue;
            }
            int32_t A1_c[8] = {0}; int x = c, dA1 = -1;
            for (int k = 0; k <= m; ++k) { A1_c[k] = x % 3; if (A1_c[k]) dA1 = k; x /= 3; }
            int32_t inv_buf[8] = {0};
            if (!poly_inv_mod_arr(A1_c, dA1, A2_c, m, inv_buf)) {
                out_cls[pos] = 0; out_Q_idx[pos] = 0;
                if (out_is_R1) out_is_R1[pos] = 0;
                if (out_fac_cnt) out_fac_cnt[pos] = 0;
                continue;
            }
            int32_t q_idx = 0;
            for (int k = m - 1; k >= 0; --k) q_idx = q_idx * 3 + inv_buf[k];
            out_Q_idx[pos] = q_idx;

            int32_t w[24] = {0};
            for (int k = 0; k <= dG; ++k) w[k] = tA23_c[k];
            for (int k = 0; k <= m; ++k) w[3 * k] = (w[3 * k] - A1_c[k] + 3) % 3;
            int dw = dG, xq[24] = {0}; xq[1] = 1; int dxq = 1;
            int dmax = 0, cnt_gt_m = 0, omega = 0, k = 1;
            while (dw >= 2 * k) {
                int32_t cube[60]; std::memset(cube, 0, sizeof(cube));
                for (int i = 0; i <= dxq; ++i) if (xq[i]) cube[3 * i] = xq[i];
                int32_t rem[24]; int dr = -1;
                poly_divmod_a(cube, 3 * dxq, w, dw, nullptr, nullptr, rem, &dr);
                std::memset(xq, 0, sizeof(xq));
                for (int i = 0; i <= dr; ++i) xq[i] = rem[i]; dxq = dr;
                int32_t diff[24]; std::memcpy(diff, xq, sizeof(diff));
                diff[1] = (diff[1] + 2) % 3;
                int dd = std::max(dxq, 1); while (dd >= 0 && diff[dd] == 0) --dd;
                int32_t g[24]; int dg = -1;
                if (dd >= 0) poly_gcd_a(w, dw, diff, dd, g, &dg);
                else { for (int i = 0; i <= dw; ++i) g[i] = w[i]; dg = dw; }
                if (dg > 0) {
                    int mult = dg / k;
                    dmax = std::max(dmax, k); omega += mult;
                    if (k > m) cnt_gt_m += mult;
                    int32_t wq[24], wr[24]; int dwq = -1, dwr = -1;
                    poly_divmod_a(w, dw, g, dg, wq, &dwq, wr, &dwr);
                    std::memset(w, 0, sizeof(w));
                    for (int i = 0; i <= dwq; ++i) w[i] = wq[i]; dw = dwq;
                    if (dw >= 1) {
                        int32_t xr[24]; int dxr = -1;
                        poly_divmod_a(xq, dxq, w, dw, nullptr, nullptr, xr, &dxr);
                        std::memset(xq, 0, sizeof(xq));
                        for (int i = 0; i <= dxr; ++i) xq[i] = xr[i]; dxq = dxr;
                    }
                    if (dw == 0) break;
                }
                k++;
            }
            if (dw > 0) { dmax = std::max(dmax, dw); omega += 1; if (dw > m) cnt_gt_m += 1; }
            out_cls[pos] = (dmax > 2 * m) ? 1 : ((dmax > m) ? ((cnt_gt_m >= 2) ? 3 : 2) : 4);
            if (out_is_R1) out_is_R1[pos] = (omega == 1) ? 1 : 0;
            if (out_fac_cnt) out_fac_cnt[pos] = omega;
            if (out_fac_pidx) out_fac_pidx[pos] = dmax;
        }
    }
}

// ---------------------------------------------------------------------------
// Part 1: Exact Z[w_3] W_{A_2} & T_{A_2} Engine + Exact int64 Anatomy
// ---------------------------------------------------------------------------
struct MonicTable {
    int max_d, n_u, n_monic;
    std::vector<int32_t> monic_idx_of_u, prime_monic_id, comp_m, comp_q, comp_p;
    std::vector<int8_t> u_lc, prime_deg;
    std::vector<uint64_t> prime_swar;
};

static void build_monic_table(int max_d, MonicTable& mt) {
    mt.max_d = max_d; mt.n_u = POW3[max_d + 1]; mt.n_monic = (mt.n_u - 1) / 2;
    mt.monic_idx_of_u.assign(mt.n_u, 0); mt.u_lc.assign(mt.n_u, 0);
    std::vector<int32_t> poly_to_mid(mt.n_u, 0); int32_t cur_mid = 1;
    for (int d = 0; d <= max_d; ++d) {
        for (int32_t p = POW3[d]; p < 2 * POW3[d]; ++p) {
            poly_to_mid[p] = cur_mid; mt.monic_idx_of_u[p] = cur_mid; mt.u_lc[p] = 1;
            int32_t p2 = 0, tmp = p, p3 = 1;
            while (tmp > 0) { p2 += ((2 * (tmp % 3)) % 3) * p3; tmp /= 3; p3 *= 3; }
            mt.monic_idx_of_u[p2] = cur_mid; mt.u_lc[p2] = 2; cur_mid++;
        }
    }
    std::vector<int32_t> small_primes;
    for (int d = 1; d <= max_d; ++d) {
        for (int32_t p = POW3[d]; p < 2 * POW3[d]; ++p) {
            if (g_is_irr[p]) {
                mt.prime_monic_id.push_back(poly_to_mid[p]);
                mt.prime_swar.push_back(idx_to_swar(p));
                mt.prime_deg.push_back((int8_t)d);
                if (d <= max_d / 2) small_primes.push_back(p);
            }
        }
    }
    std::vector<int32_t> spf(mt.n_monic + 1, 0), q_of(mt.n_monic + 1, 0);
    for (int32_t p : small_primes) {
        int32_t pmid = poly_to_mid[p]; int dp = 0, tp = p; while (tp >= 3) { tp /= 3; dp++; }
        uint8_t cp[12]; tp = p; for (int i = 0; i <= dp; ++i) { cp[i] = tp % 3; tp /= 3; }
        for (int dq = 1; dq <= max_d - dp; ++dq) {
            for (int32_t q = POW3[dq]; q < 2 * POW3[dq]; ++q) {
                uint8_t cq[12], prod[16]; int tq = q;
                for (int i = 0; i <= dq; ++i) { cq[i] = tq % 3; tq /= 3; }
                std::memset(prod, 0, dp + dq + 1);
                for (int i = 0; i <= dp; ++i) if (cp[i])
                    for (int j = 0; j <= dq; ++j) prod[i + j] += cp[i] * cq[j];
                int32_t pidx = 0; for (int k = dp + dq; k >= 0; --k) pidx = pidx * 3 + (prod[k] % 3);
                int32_t m_id = poly_to_mid[pidx];
                if (spf[m_id] == 0) { spf[m_id] = pmid; q_of[m_id] = poly_to_mid[q]; }
            }
        }
    }
    for (int32_t mid = 2; mid <= mt.n_monic; ++mid) {
        if (spf[mid] != 0) { mt.comp_m.push_back(mid); mt.comp_q.push_back(q_of[mid]); mt.comp_p.push_back(spf[mid]); }
    }
}

EXPORT int exp34_compute_WT_exact(
    int m,
    const int8_t* pair_cls,   // ny0 * nA1
    const int32_t* Q_idx_all, // ny0 * nA1
    int32_t* out_T_all,       // ny0 * ny0 * nA1
    int32_t* out_Wa_all,      // ny0 * ny0 * nA1
    int32_t* out_Wb_all       // ny0 * ny0 * nA1
) {
    ensure_tables();
    if (m < 1 || m > 5) return -1;
    const int32_t ny0 = POW3[m], nA1 = POW3[m + 1], n_u = POW3[2 * m + 1], n_lo = POW3[m + 1];
    const int dG = 3 * m + 1, g_odd = dG & 1;
    MonicTable mt; build_monic_table(2 * m, mt);

    std::vector<std::array<int32_t, 18>> A1_3_c(nA1);
    for (int c = 0; c < nA1; ++c) {
        A1_3_c[c].fill(0); int x = c;
        for (int k = 0; k <= m; ++k) { A1_3_c[c][3 * k] = x % 3; x /= 3; }
    }
    const size_t mat_sz = (size_t)ny0 * nA1;
    std::memset(out_T_all, 0, sizeof(int32_t) * ny0 * mat_sz);
    std::memset(out_Wa_all, 0, sizeof(int32_t) * ny0 * mat_sz);
    std::memset(out_Wb_all, 0, sizeof(int32_t) * ny0 * mat_sz);

    int err_cnt = 0;
    for (int ia = 0; ia < ny0; ++ia) {
        int32_t A2_idx = ny0 + ia, A2_c[8] = {0};
        { int x = A2_idx; for (int k = 0; k <= m; ++k) { A2_c[k] = x % 3; x /= 3; } }
        std::vector<int32_t> subA2_lo(n_lo), addA2_lo(n_lo), umA2(n_u), upA2(n_u);
        for (int u = 0; u < n_lo; ++u) {
            int x = u, s_sub = 0, s_add = 0, p3 = 1;
            for (int k = 0; k <= m; ++k) {
                int uk = x % 3; x /= 3;
                s_sub += ((uk - A2_c[k] + 3) % 3) * p3;
                s_add += ((uk + A2_c[k]) % 3) * p3;
                p3 *= 3;
            }
            subA2_lo[u] = s_sub; addA2_lo[u] = s_add;
        }
        for (int32_t u = 0; u < n_u; ++u) {
            int32_t hi = u / n_lo, base = hi * n_lo;
            umA2[u] = base + subA2_lo[u - base];
            upA2[u] = base + addA2_lo[u - base];
        }
        std::vector<int32_t> pow_res(2 * m);
        for (int deg_s = 0; deg_s < 2 * m; ++deg_s) {
            std::vector<int32_t> r(2 * m + 1, 0); r[deg_s] = 1;
            for (int k = deg_s; k >= m; --k) if (r[k]) {
                int rc = r[k], sh = k - m;
                for (int j = 0; j <= m; ++j) r[sh + j] = (r[sh + j] - rc * A2_c[j] + 9) % 3;
            }
            pow_res[deg_s] = r[m - 1];
        }
        std::vector<uint8_t> U_exp(ny0 * ny0);
        for (int sp = 0; sp < ny0; ++sp) {
            int sp_c[6] = {0}; { int x = sp; for (int k = 0; k < m; ++k) { sp_c[k] = x % 3; x /= 3; } }
            for (int y0 = 0; y0 < ny0; ++y0) {
                int x = y0, acc = 0;
                for (int i = 0; i < m; ++i) {
                    int yi = x % 3; x /= 3;
                    if (yi) for (int j = 0; j < m; ++j) acc += yi * sp_c[j] * pow_res[i + j];
                }
                U_exp[sp * ny0 + y0] = (uint8_t)((3 - (acc % 3)) % 3);
            }
        }
        int32_t tA23_c[18] = {0};
        for (int k = 0; k <= m; ++k) tA23_c[3 * k + 1] = A2_c[k];
        int32_t *T_dst  = out_T_all  + (size_t)ia * mat_sz;
        int32_t *Wa_dst = out_Wa_all + (size_t)ia * mat_sz;
        int32_t *Wb_dst = out_Wb_all + (size_t)ia * mat_sz;

        #pragma omp parallel reduction(+:err_cnt)
        {
            std::vector<int8_t> chi_m(mt.n_monic + 1, 0), chi_u(n_u, 0);
            std::vector<int32_t> proj(n_u, 0), bins(ny0, 0);
            std::vector<int64_t> fft_a(ny0), fft_b(ny0);

            #pragma omp for schedule(dynamic, 4)
            for (int c = 0; c < nA1; ++c) {
                if (pair_cls[ia * nA1 + c] == 0) continue;
                int32_t G_c[18] = {0}; uint64_t G_sw = 0;
                for (int k = 0; k <= dG; ++k) {
                    int gc = (tA23_c[k] - A1_3_c[c][k] + 3) % 3;
                    G_c[k] = gc; G_sw |= (uint64_t)gc << (3 * k);
                }
                chi_m[0] = 0; chi_m[1] = 1;
                for (size_t ip = 0; ip < mt.prime_monic_id.size(); ++ip) {
                    int dp = mt.prime_deg[ip];
                    int val = chi_swar_u64(G_sw, mt.prime_swar[ip], dp);
                    if (g_odd && (dp & 1)) val = -val;
                    chi_m[mt.prime_monic_id[ip]] = (int8_t)val;
                }
                for (size_t ic = 0; ic < mt.comp_m.size(); ++ic)
                    chi_m[mt.comp_m[ic]] = (int8_t)(chi_m[mt.comp_q[ic]] * chi_m[mt.comp_p[ic]]);
                chi_u[0] = 0;
                for (int32_t u = 1; u < n_u; ++u) {
                    int8_t cv = chi_m[mt.monic_idx_of_u[u]];
                    chi_u[u] = (g_odd && mt.u_lc[u] == 2) ? (int8_t)(-cv) : cv;
                }
                int32_t invA2[20] = {0}; poly_inv_mod_arr(A2_c, m, G_c, dG, invA2);
                int32_t basis_w[12] = {0}, cur[20] = {0};
                for (int k = 0; k < dG; ++k) cur[k] = invA2[k];
                for (int k = 0; k <= 2 * m; ++k) {
                    int32_t z[20]; std::memcpy(z, cur, sizeof(int32_t) * dG);
                    int32_t w_idx = 0;
                    for (int i = 0; i < m; ++i) {
                        w_idx += ((3 - z[dG - 1]) % 3) * POW3[i];
                        int ztop = z[dG - 1];
                        for (int j = dG - 1; j >= 1; --j) z[j] = z[j - 1]; z[0] = 0;
                        if (ztop) for (int j = 0; j < dG; ++j) z[j] = (z[j] - ztop * G_c[j] + 9) % 3;
                    }
                    basis_w[k] = w_idx;
                    int ctop = cur[dG - 1];
                    for (int j = dG - 1; j >= 1; --j) cur[j] = cur[j - 1]; cur[0] = 0;
                    if (ctop) for (int j = 0; j < dG; ++j) cur[j] = (cur[j] - ctop * G_c[j] + 9) % 3;
                }
                proj[0] = 0;
                for (int k = 0; k <= 2 * m; ++k) {
                    int32_t pk = POW3[k], w1 = basis_w[k], w2 = ADD5_I[w1][w1];
                    for (int32_t r = 0; r < pk; ++r) {
                        int32_t pr = proj[r];
                        proj[r + pk] = ADD5_I[pr][w1]; proj[r + 2 * pk] = ADD5_I[pr][w2];
                    }
                }
                std::memset(bins.data(), 0, sizeof(int32_t) * ny0);
                for (int32_t u = 0; u < n_u; ++u) bins[proj[u]] += (int32_t)chi_u[umA2[u]] * (int32_t)chi_u[upA2[u]];
                for (int i = 0; i < ny0; ++i) { fft_a[i] = (int64_t)bins[i]; fft_b[i] = 0; }
                fft3_zw3(fft_a.data(), fft_b.data(), m);

                int32_t Q_idx = Q_idx_all[ia * nA1 + c], Q_c[6] = {0};
                { int x = Q_idx; for (int k = 0; k < m; ++k) { Q_c[k] = x % 3; x /= 3; } }
                for (int y0 = 0; y0 < ny0; ++y0) {
                    int x = y0, acc = 0;
                    for (int i = 0; i < m; ++i) {
                        int yi = x % 3; x /= 3;
                        if (yi) for (int j = 0; j < m; ++j) acc += yi * Q_c[j] * pow_res[i + j];
                    }
                    int phc = acc % 3;
                    int64_t fa = fft_a[y0], fb = fft_b[y0];
                    int64_t wa, wb;
                    if (phc == 0) { wa = fa; wb = fb; }
                    else if (phc == 1) { wa = -fb; wb = fa - fb; }
                    else { wa = fb - fa; wb = -fa; }
                    Wa_dst[y0 * nA1 + c] = (int32_t)wa;
                    Wb_dst[y0 * nA1 + c] = (int32_t)wb;
                }
                for (int sp = 0; sp < ny0; ++sp) {
                    const uint8_t *ue = U_exp.data() + sp * ny0;
                    int64_t sa = 0, sb = 0;
                    for (int y0 = 0; y0 < ny0; ++y0) {
                        int64_t wa = Wa_dst[y0 * nA1 + c], wb = Wb_dst[y0 * nA1 + c];
                        uint8_t ec = ue[y0];
                        if (ec == 0) { sa += wa; sb += wb; }
                        else if (ec == 1) { sa += -wb; sb += wa - wb; }
                        else { sa += wb - wa; sb += -wa; }
                    }
                    if (sb != 0 || (sa % ny0) != 0) err_cnt++;
                    T_dst[sp * nA1 + c] = (int32_t)(sa / ny0);
                }
            }
        }
    }
    return err_cnt;
}

EXPORT int exp34_analyze_WT_anatomy(
    int m,
    const int8_t* pair_cls,   // ny0 * nA1
    const int32_t* T_all,     // ny0 * ny0 * nA1
    const int32_t* Wa_all,    // ny0 * ny0 * nA1
    const int32_t* Wb_all,    // ny0 * ny0 * nA1
    int64_t* out_T_stats,     // 32 int64_t slots
    int64_t* out_W_stats,     // 32 int64_t slots
    int64_t* out_row_T,       // 2 * ny0: [Diag_row(sp), Tot_row(sp)]
    int64_t* out_row_W,       // 2 * ny0
    int64_t* out_col_T,       // 2 * nA1: [Diag_col(c), Tot_col(c)]
    int64_t* out_col_W,       // 2 * nA1
    double*  out_entry_stats  // [max_entry_ratio_T, max_entry_val_T, max_entry_ratio_nz_T]
) {
    ensure_tables();
    const int ny0 = POW3[m], nA1 = POW3[m + 1];
    const size_t mat_sz = (size_t)ny0 * nA1;

    // 1. Sums across A_2 (ALL, A, B, B2, Sm)
    std::vector<int64_t> T_avg(mat_sz, 0), TA(mat_sz, 0), TB(mat_sz, 0), TB2(mat_sz, 0), TSm(mat_sz, 0);
    std::vector<int64_t> Wa_avg(mat_sz, 0), Wb_avg(mat_sz, 0);
    std::vector<int64_t> WaA(mat_sz, 0), WbA(mat_sz, 0), WaB(mat_sz, 0), WbB(mat_sz, 0);
    std::vector<int64_t> WaB2(mat_sz, 0), WbB2(mat_sz, 0), WaSm(mat_sz, 0), WbSm(mat_sz, 0);
    std::vector<int64_t> T_entry_diag(mat_sz, 0);

    int64_t diag_T = 0, diag_T_0 = 0, diag_T_nz = 0;
    int64_t diag_T_A = 0, diag_T_B = 0, diag_T_B2 = 0, diag_T_Sm = 0;
    int64_t diag_W = 0, diag_W_0 = 0, diag_W_nz = 0;
    int64_t diag_W_A = 0, diag_W_B = 0, diag_W_B2 = 0, diag_W_Sm = 0;

    std::memset(out_row_T, 0, sizeof(int64_t) * 2 * ny0);
    std::memset(out_row_W, 0, sizeof(int64_t) * 2 * ny0);
    std::memset(out_col_T, 0, sizeof(int64_t) * 2 * nA1);
    std::memset(out_col_W, 0, sizeof(int64_t) * 2 * nA1);

    for (int ia = 0; ia < ny0; ++ia) {
        const int32_t *Tm = T_all + (size_t)ia * mat_sz;
        const int32_t *Wam = Wa_all + (size_t)ia * mat_sz;
        const int32_t *Wbm = Wb_all + (size_t)ia * mat_sz;
        const int8_t *cls = pair_cls + (size_t)ia * nA1;
        for (int r = 0; r < ny0; ++r) {
            int64_t row_dT = 0, row_dW = 0;
            for (int c = 0; c < nA1; ++c) {
                int8_t cl = cls[c];
                if (cl == 0) continue;
                size_t idx = (size_t)r * nA1 + c;
                int64_t tv = (int64_t)Tm[idx];
                int64_t t2 = tv * tv;
                int64_t wa = (int64_t)Wam[idx], wb = (int64_t)Wbm[idx];
                int64_t w2 = wa * wa - wa * wb + wb * wb;

                T_avg[idx] += tv;
                Wa_avg[idx] += wa; Wb_avg[idx] += wb;
                T_entry_diag[idx] += t2;
                diag_T += t2; diag_W += w2;
                row_dT += t2; row_dW += w2;
                out_col_T[c] += t2; out_col_W[c] += w2;
                if (r == 0) { diag_T_0 += t2; diag_W_0 += w2; }
                else        { diag_T_nz += t2; diag_W_nz += w2; }

                if (cl == 1) {
                    TA[idx] += tv; WaA[idx] += wa; WbA[idx] += wb;
                    diag_T_A += t2; diag_W_A += w2;
                } else if (cl == 2 || cl == 3) {
                    TB[idx] += tv; WaB[idx] += wa; WbB[idx] += wb;
                    diag_T_B += t2; diag_W_B += w2;
                    if (cl == 3) {
                        TB2[idx] += tv; WaB2[idx] += wa; WbB2[idx] += wb;
                        diag_T_B2 += t2; diag_W_B2 += w2;
                    }
                } else if (cl == 4) {
                    TSm[idx] += tv; WaSm[idx] += wa; WbSm[idx] += wb;
                    diag_T_Sm += t2; diag_W_Sm += w2;
                }
            }
            out_row_T[r] += row_dT;
            out_row_W[r] += row_dW;
        }
    }

    auto norm2_T = [&](const std::vector<int64_t>& M) -> int64_t {
        int64_t s = 0; for (size_t i = 0; i < mat_sz; ++i) s += M[i] * M[i]; return s;
    };
    auto dot2_T = [&](const std::vector<int64_t>& X, const std::vector<int64_t>& Y) -> int64_t {
        int64_t s = 0; for (size_t i = 0; i < mat_sz; ++i) s += 2LL * X[i] * Y[i]; return s;
    };
    auto norm2_W = [&](const std::vector<int64_t>& A, const std::vector<int64_t>& B) -> int64_t {
        int64_t s = 0; for (size_t i = 0; i < mat_sz; ++i) s += A[i]*A[i] - A[i]*B[i] + B[i]*B[i]; return s;
    };
    auto dot2_W = [&](const std::vector<int64_t>& A1, const std::vector<int64_t>& B1,
                      const std::vector<int64_t>& A2, const std::vector<int64_t>& B2) -> int64_t {
        int64_t s = 0;
        for (size_t i = 0; i < mat_sz; ++i)
            s += 2LL * (A1[i]*A2[i] + B1[i]*B2[i]) - (A1[i]*B2[i] + B1[i]*A2[i]);
        return s;
    };

    int64_t tot_T = norm2_T(T_avg), tot_W = norm2_W(Wa_avg, Wb_avg);
    int64_t tot_T_0 = 0, tot_T_nz = 0, tot_W_0 = 0, tot_W_nz = 0;
    double max_er = 0.0, max_ev = 0.0, max_er_nz = 0.0;
    for (int r = 0; r < ny0; ++r) {
        int64_t rt = 0, rw = 0;
        for (int c = 0; c < nA1; ++c) {
            size_t idx = (size_t)r * nA1 + c;
            int64_t tv = T_avg[idx], t2 = tv * tv;
            int64_t wa = Wa_avg[idx], wb = Wb_avg[idx], w2 = wa*wa - wa*wb + wb*wb;
            rt += t2; rw += w2;
            out_col_T[nA1 + c] += t2;
            out_col_W[nA1 + c] += w2;
            if (T_entry_diag[idx] > 0) {
                double er = (double)t2 / (double)T_entry_diag[idx];
                if (er > max_er) max_er = er;
                if (r > 0 && er > max_er_nz) max_er_nz = er;
            }
            if (std::abs((double)tv) > max_ev) max_ev = std::abs((double)tv);
        }
        out_row_T[ny0 + r] = rt; out_row_W[ny0 + r] = rw;
        if (r == 0) { tot_T_0 = rt; tot_W_0 = rw; }
        else        { tot_T_nz += rt; tot_W_nz += rw; }
    }
    out_entry_stats[0] = max_er; out_entry_stats[1] = max_ev; out_entry_stats[2] = max_er_nz;

    // 2. Exact Mobius gcd(A_2, A_2') = 1 decomposition
    int64_t gcd1_T = 0, gcd1_W = 0;
    std::vector<uint64_t> a2_sw(ny0);
    for (int ia = 0; ia < ny0; ++ia) a2_sw[ia] = idx_to_swar(ny0 + ia);
    std::vector<int64_t> SD_T(mat_sz), SD_Wa(mat_sz), SD_Wb(mat_sz);
    for (int dd = 0; dd <= m; ++dd) {
        for (int d_idx = POW3[dd]; d_idx < 2 * POW3[dd]; ++d_idx) {
            int8_t mv = g_mu[d_idx];
            if (mv == 0) continue;
            if (dd == 0) {
                gcd1_T += tot_T; gcd1_W += tot_W;
                continue;
            }
            uint64_t d_sw = idx_to_swar(d_idx);
            std::memset(SD_T.data(), 0, sizeof(int64_t) * mat_sz);
            std::memset(SD_Wa.data(), 0, sizeof(int64_t) * mat_sz);
            std::memset(SD_Wb.data(), 0, sizeof(int64_t) * mat_sz);
            for (int ia = 0; ia < ny0; ++ia) {
                if (swar_mod(a2_sw[ia], d_sw, dd) != 0ULL) continue;
                const int32_t *Tm = T_all + (size_t)ia * mat_sz;
                const int32_t *Wam = Wa_all + (size_t)ia * mat_sz;
                const int32_t *Wbm = Wb_all + (size_t)ia * mat_sz;
                for (size_t i = 0; i < mat_sz; ++i) {
                    SD_T[i] += Tm[i]; SD_Wa[i] += Wam[i]; SD_Wb[i] += Wbm[i];
                }
            }
            gcd1_T += (int64_t)mv * norm2_T(SD_T);
            gcd1_W += (int64_t)mv * norm2_W(SD_Wa, SD_Wb);
        }
    }

    // 3. Direct O(N_{A2}^2) cross-verification of gcd=1 vs gcd!=1 (for ALL m = 1..5!)
    int64_t dir_gcd1_T = 0, dir_gcdne1_T = 0, dir_gcd1_W = 0, dir_gcdne1_W = 0;
    #pragma omp parallel for schedule(dynamic, 1) reduction(+:dir_gcd1_T,dir_gcdne1_T,dir_gcd1_W,dir_gcdne1_W)
    for (int ia = 0; ia < ny0; ++ia) {
        uint64_t A = a2_sw[ia];
        const int32_t *Ti = T_all + (size_t)ia * mat_sz;
        const int32_t *Wai = Wa_all + (size_t)ia * mat_sz;
        const int32_t *Wbi = Wb_all + (size_t)ia * mat_sz;
        for (int ja = ia + 1; ja < ny0; ++ja) {
            uint64_t x = A, y = a2_sw[ja];
            while (y) { uint64_t r = swar_mod(x, y, swar_deg(y)); x = y; y = r; }
            bool cop = (swar_deg(x) == 0);
            const int32_t *Tj = T_all + (size_t)ja * mat_sz;
            const int32_t *Waj = Wa_all + (size_t)ja * mat_sz;
            const int32_t *Wbj = Wb_all + (size_t)ja * mat_sz;
            int64_t dT = 0, dW = 0;
            for (size_t i = 0; i < mat_sz; ++i) {
                dT += 2LL * (int64_t)Ti[i] * (int64_t)Tj[i];
                int64_t a1 = Wai[i], b1 = Wbi[i], a2 = Waj[i], b2 = Wbj[i];
                dW += 2LL * (a1 * a2 + b1 * b2) - (a1 * b2 + b1 * a2);
            }
            if (cop) { dir_gcd1_T += dT; dir_gcd1_W += dW; }
            else     { dir_gcdne1_T += dT; dir_gcdne1_W += dW; }
        }
    }
    int64_t off_T = tot_T - diag_T, off_W = tot_W - diag_W;
    if (gcd1_T != dir_gcd1_T || (off_T - gcd1_T) != dir_gcdne1_T) return -10;
    if (gcd1_W != dir_gcd1_W || (off_W - gcd1_W) != dir_gcdne1_W) return -11;

    // Pack stats
    out_T_stats[0]  = diag_T;       out_T_stats[1]  = tot_T;       out_T_stats[2]  = off_T;
    out_T_stats[3]  = diag_T_0;     out_T_stats[4]  = tot_T_0;     out_T_stats[5]  = tot_T_0 - diag_T_0;
    out_T_stats[6]  = diag_T_nz;    out_T_stats[7]  = tot_T_nz;    out_T_stats[8]  = tot_T_nz - diag_T_nz;
    out_T_stats[9]  = diag_T_A;     out_T_stats[10] = norm2_T(TA);
    out_T_stats[11] = diag_T_B;     out_T_stats[12] = norm2_T(TB);
    out_T_stats[13] = diag_T_B2;    out_T_stats[14] = norm2_T(TB2);
    out_T_stats[15] = diag_T_Sm;    out_T_stats[16] = norm2_T(TSm);
    out_T_stats[17] = dot2_T(TA, TB);
    out_T_stats[18] = dot2_T(TA, TSm);
    out_T_stats[19] = dot2_T(TB, TSm);
    out_T_stats[20] = gcd1_T;       out_T_stats[21] = off_T - gcd1_T;

    out_W_stats[0]  = diag_W;       out_W_stats[1]  = tot_W;       out_W_stats[2]  = off_W;
    out_W_stats[3]  = diag_W_0;     out_W_stats[4]  = tot_W_0;     out_W_stats[5]  = tot_W_0 - diag_W_0;
    out_W_stats[6]  = diag_W_nz;    out_W_stats[7]  = tot_W_nz;    out_W_stats[8]  = tot_W_nz - diag_W_nz;
    out_W_stats[9]  = diag_W_A;     out_W_stats[10] = norm2_W(WaA, WbA);
    out_W_stats[11] = diag_W_B;     out_W_stats[12] = norm2_W(WaB, WbB);
    out_W_stats[13] = diag_W_B2;    out_W_stats[14] = norm2_W(WaB2, WbB2);
    out_W_stats[15] = diag_W_Sm;    out_W_stats[16] = norm2_W(WaSm, WbSm);
    out_W_stats[17] = dot2_W(WaA, WbA, WaB, WbB);
    out_W_stats[18] = dot2_W(WaA, WbA, WaSm, WbSm);
    out_W_stats[19] = dot2_W(WaB, WbB, WaSm, WbSm);
    out_W_stats[20] = gcd1_W;       out_W_stats[21] = off_W - gcd1_W;
    return 0;
}

// ---------------------------------------------------------------------------
// Part 2A: General kl_y_vec_ws (d <= 15) + AVX-512 Bitplane d=16 (m=5 R=1)
// ---------------------------------------------------------------------------
struct KlWs {
    std::vector<int32_t> mulT, sq, lvl_a, lvl_b;
    std::vector<int8_t> chi;
    std::vector<uint16_t> proj;
    std::vector<int64_t> e_re, e_im;
};

static int kl_y_vec_ws(const int32_t* P_coeffs, int d, const int32_t* R_bar_coeffs, int rlen, int m, int32_t* out_kl, KlWs& ws) {
    if (d < 1 || d > 16 || m < 1 || m > 5) return -1;
    const int32_t N = POW3[d], N3 = N / 3, n_y = POW3[2 * m];
    if ((int32_t)ws.mulT.size() < N) {
        ws.mulT.resize(N); ws.sq.resize(N);
        ws.lvl_a.resize(N3); ws.lvl_b.resize(N3);
        ws.chi.resize(N); ws.proj.resize(N);
    }
    if ((int32_t)ws.e_re.size() < n_y) { ws.e_re.resize(n_y); ws.e_im.resize(n_y); }
    int32_t* __restrict__ mulT = ws.mulT.data();
    int32_t* __restrict__ sq = ws.sq.data();
    int32_t* __restrict__ lvl_cur = ws.lvl_a.data();
    int32_t* __restrict__ lvl_nxt = ws.lvl_b.data();
    int8_t*  __restrict__ chi = ws.chi.data();
    uint16_t* __restrict__ proj = ws.proj.data();
    int64_t* __restrict__ e_re = ws.e_re.data();
    int64_t* __restrict__ e_im = ws.e_im.data();

    int32_t p_idx = 0;
    for (int i = 0; i < d; ++i) p_idx += P_coeffs[i] * POW3[i];
    int32_t p2_idx = neg20(p_idx);
    int32_t p_shifts[3] = {0, p2_idx, p_idx};
    for (int32_t r = 0; r < N3; ++r) mulT[r] = 3 * r;
    for (int c_top = 1; c_top < 3; ++c_top) {
        int32_t sh = p_shifts[c_top], base = c_top * N3;
        int32_t s0 = sh % 243; sh /= 243; int32_t s1 = sh % 243; sh /= 243;
        int32_t s2 = sh % 243; int32_t s3 = sh / 243;
        for (int32_t r = 0; r < N3; ++r) {
            int32_t v = 3 * r;
            int32_t v0 = v % 243; v /= 243; int32_t v1 = v % 243; v /= 243;
            int32_t v2 = v % 243; int32_t v3 = v / 243;
            mulT[base + r] = ADD5_I[v0][s0] + 243 * (ADD5_I[v1][s1] + 243 * (ADD5_I[v2][s2] + 243 * ADD5_I[v3][s3]));
        }
    }
    sq[0] = 0; lvl_cur[0] = 0;
    int32_t T2k = 1 % N;
    for (int k = 0; k < d; ++k) {
        int32_t pk = POW3[k];
        if (k > 0) T2k = mulT[mulT[T2k]];
        int32_t tk = T2k, tk0 = tk % 243; tk /= 243; int32_t tk1 = tk % 243; tk /= 243;
        int32_t tk2 = tk % 243; int32_t tk3 = tk / 243;
        for (int32_t r = 0; r < pk; ++r) {
            int32_t sr = sq[r], tr = lvl_cur[r];
            int32_t s0 = sr % 243; sr /= 243; int32_t s1 = sr % 243; sr /= 243; int32_t s2 = sr % 243; int32_t s3 = sr / 243;
            int32_t t0 = tr % 243; tr /= 243; int32_t t1 = tr % 243; tr /= 243; int32_t t2 = tr % 243; int32_t t3 = tr / 243;
            sq[r + pk]     = ADD5_I[SUB5_I[s0][t0]][tk0] + 243 * (ADD5_I[SUB5_I[s1][t1]][tk1] + 243 * (ADD5_I[SUB5_I[s2][t2]][tk2] + 243 * ADD5_I[SUB5_I[s3][t3]][tk3]));
            sq[r + 2 * pk] = ADD5_I[ADD5_I[s0][t0]][tk0] + 243 * (ADD5_I[ADD5_I[s1][t1]][tk1] + 243 * (ADD5_I[ADD5_I[s2][t2]][tk2] + 243 * ADD5_I[ADD5_I[s3][t3]][tk3]));
        }
        if (k + 1 < d) {
            int32_t t1_v = mulT[T2k], t2_v = neg20(t1_v);
            int32_t x1 = t1_v, t1_0 = x1 % 243; x1 /= 243; int32_t t1_1 = x1 % 243; x1 /= 243; int32_t t1_2 = x1 % 243; int32_t t1_3 = x1 / 243;
            int32_t x2 = t2_v, t2_0 = x2 % 243; x2 /= 243; int32_t t2_1 = x2 % 243; x2 /= 243; int32_t t2_2 = x2 % 243; int32_t t2_3 = x2 / 243;
            for (int32_t r = 0; r < pk; ++r) {
                int32_t bv = mulT[lvl_cur[r]]; lvl_nxt[r] = bv;
                int32_t b0 = bv % 243; bv /= 243; int32_t b1 = bv % 243; bv /= 243; int32_t b2 = bv % 243; int32_t b3 = bv / 243;
                lvl_nxt[r + pk]     = ADD5_I[b0][t1_0] + 243 * (ADD5_I[b1][t1_1] + 243 * (ADD5_I[b2][t1_2] + 243 * ADD5_I[b3][t1_3]));
                lvl_nxt[r + 2 * pk] = ADD5_I[b0][t2_0] + 243 * (ADD5_I[b1][t2_1] + 243 * (ADD5_I[b2][t2_2] + 243 * ADD5_I[b3][t2_3]));
            }
            std::swap(lvl_cur, lvl_nxt);
        }
    }
    std::memset(chi, -1, N); chi[0] = 0;
    for (int32_t s = 1; s < N; ++s) chi[sq[s]] = 1;
    int32_t rb = 0;
    for (int i = 0; i < rlen && i < d; ++i) rb += R_bar_coeffs[i] * POW3[i];
    int32_t basis_w[18], cur = rb;
    for (int k = 0; k < d; ++k) {
        int32_t z = cur, w_idx = 0;
        for (int i = 0; i < 2 * m; ++i) {
            int top = (z / N3) % 3;
            w_idx += ((3 - top) % 3) * POW3[i];
            z = mulT[z];
        }
        basis_w[k] = w_idx; cur = mulT[cur];
    }
    proj[0] = 0;
    for (int k = 0; k < d; ++k) {
        int32_t pk = POW3[k], w1 = basis_w[k], w2 = add10(w1, w1);
        int32_t w1l = w1 % 243, w1h = w1 / 243, w2l = w2 % 243, w2h = w2 / 243;
        for (int32_t r = 0; r < pk; ++r) {
            uint16_t pr = proj[r]; int32_t prl = pr % 243, prh = pr / 243;
            proj[r + pk]     = (uint16_t)(ADD5_I[prl][w1l] + 243 * ADD5_I[prh][w1h]);
            proj[r + 2 * pk] = (uint16_t)(ADD5_I[prl][w2l] + 243 * ADD5_I[prh][w2h]);
        }
    }
    std::memset(e_re, 0, sizeof(int64_t) * n_y);
    std::memset(e_im, 0, sizeof(int64_t) * n_y);
    for (int32_t t = 0; t < N; ++t) {
        int32_t s = sq[t]; int c0 = s % 3;
        e_re[proj[t]] += chi[s - c0 + ((c0 + 2) % 3)];
    }
    fft3_zw3(e_re, e_im, 2 * m);
    for (int32_t y = 0; y < n_y; ++y) {
        if (e_im[y] != 0) return -2;
        out_kl[y] = (int32_t)e_re[y];
    }
    return 0;
}

// ---------------------------------------------------------------------------
// AVX-512 Bitplane d=16 R=1 Kernel (m = 5, 11,070 rows -> int16_t kl_half)
// ---------------------------------------------------------------------------
struct Bp16 { uint16_t m1, m2; };
static inline Bp16 bp_add(Bp16 a, Bp16 b) {
    uint16_t s1 = a.m1 ^ b.m1, s2 = a.m2 ^ b.m2, k = s1 & s2;
    return Bp16{ (uint16_t)((s1 ^ k) | (a.m2 & b.m2)), (uint16_t)((s2 ^ k) | (a.m1 & b.m1)) };
}
static inline Bp16 bp_neg(Bp16 a) { return Bp16{ a.m2, a.m1 }; }
static inline Bp16 bp_mulT(Bp16 z, Bp16 P_rem, Bp16 P_neg_rem) {
    int t1 = (z.m1 >> 15) & 1, t2 = (z.m2 >> 15) & 1;
    Bp16 sh = { (uint16_t)(z.m1 << 1), (uint16_t)(z.m2 << 1) };
    if (t1) return bp_add(sh, P_neg_rem);
    if (t2) return bp_add(sh, P_rem);
    return sh;
}
static Bp16 bp_mul(Bp16 a, Bp16 b, Bp16 P_rem, Bp16 P_neg_rem) {
    Bp16 res = {0, 0}, cur = b; uint16_t nz = a.m1 | a.m2;
    while (nz) {
        if (a.m1 & 1) res = bp_add(res, cur);
        else if (a.m2 & 1) res = bp_add(res, bp_neg(cur));
        a.m1 >>= 1; a.m2 >>= 1; nz >>= 1;
        if (nz) cur = bp_mulT(cur, P_rem, P_neg_rem);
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

EXPORT int exp34_m5_R1_generate_half(
    int n_rows,
    const int32_t* row_a2_off, // [n_rows]
    const int32_t* row_a1_c,   // [n_rows]
    const int32_t* row_Q_idx,  // [n_rows]
    const int32_t* row_t5_0,   // [n_rows] exact T_avg(0, A_1) for A_2 from Part 1
    const int32_t* y_pos,      // [29524] canonical positive half-basis y indices
    const uint16_t* ym_a2_pos, // [243 * 29524] y_pos mod A2
    int n_threads,
    int16_t* out_kl_half,      // [n_rows * 29525] (kl[0], kl[y_pos[0..29523]])
    double* out_moments,       // [m2, m4, m6]
    int32_t* out_errs          // [kl0_err, dual_err, weil_err, fft_err]
) {
    ensure_tables();
    const int m = 5, d = 16, K = 10;
    const int32_t N_half = (POW3[16] - 1) / 2, N_lo = POW3[10], N_hi = POW3[6];
    const size_t BW = (N_half + 63) / 64;
    const int N_lo_pad = (N_lo + 31) & ~31;
    const int n_pairs = 29524;

    std::vector<Bp16> t_bp_lo(N_lo);
    std::vector<uint8_t> is_monic_lo(N_lo);
    for (int i = 0; i < N_lo; i++) {
        int x = i, top = 0, pos = 0; uint16_t m1 = 0, m2 = 0;
        while (x) {
            int c = x % 3;
            if (c == 1) { m1 |= (1U << pos); top = 1; }
            else if (c == 2) { m2 |= (1U << pos); top = 2; }
            x /= 3; pos++;
        }
        t_bp_lo[i] = Bp16{m1, m2}; is_monic_lo[i] = (top == 1) ? 1 : 0;
    }
    std::vector<int> monic_hi_list, monic_hi_ks;
    for (int i = 1; i < N_hi; i++) {
        int x = i, top = 0;
        while (x) { int c = x % 3; if (c) top = c; x /= 3; }
        if (top == 1) {
            monic_hi_list.push_back(i);
            int ks = K, y = i; while (y >= 3) { y /= 3; ks++; }
            monic_hi_ks.push_back(ks);
        }
    }
    const int n_mhi = (int)monic_hi_list.size();

    // Precompute Q phase table for all 243 A_2 and 243 Q
    const double w3_re = -0.5, w3_im = 0.5 * std::sqrt(3.0);
    const double w_re_t[3] = {1.0, w3_re, w3_re}, w_im_t[3] = {0.0, w3_im, -w3_im};
    std::vector<uint8_t> neg_lo(N_lo); // unused, use NEG5_I
    std::vector<int32_t> neg10(N_lo);
    for (int p = 0; p < N_lo; p++) neg10[p] = NEG5_I[p % 243] + 243 * NEG5_I[p / 243];

    // Precompute A2_pow_res[ia][i+j] for Q phase
    std::vector<int> pow_res_a2(243 * 10, 0);
    for (int ia = 0; ia < 243; ia++) {
        int A2_c[6] = {0}; { int x = 243 + ia; for (int k = 0; k <= 5; k++) { A2_c[k] = x % 3; x /= 3; } }
        for (int deg_s = 0; deg_s < 10; deg_s++) {
            int r[12] = {0}; r[deg_s] = 1;
            for (int k = deg_s; k >= 5; k--) if (r[k]) {
                int rc = r[k], sh = k - 5;
                for (int j = 0; j <= 5; j++) r[sh + j] = (r[sh + j] - rc * A2_c[j] + 9) % 3;
            }
            pow_res_a2[ia * 10 + deg_s] = r[4];
        }
    }

    double m2_sum = 0.0, m4_sum = 0.0, m6_sum = 0.0;
    int32_t kl0_err = 0, dual_err = 0, weil_err = 0, fft_err = 0;

    #pragma omp parallel num_threads(n_threads) reduction(+:m2_sum,m4_sum,m6_sum,kl0_err,dual_err,weil_err,fft_err)
    {
        uint64_t *is_sq = (uint64_t*)malloc(BW * sizeof(uint64_t));
        uint16_t *sq_lo_m1 = (uint16_t*)AALLOC((size_t)N_lo_pad * sizeof(uint16_t), 64);
        uint16_t *sq_lo_m2 = (uint16_t*)AALLOC((size_t)N_lo_pad * sizeof(uint16_t), 64);
        uint16_t *Lb_m1 = (uint16_t*)AALLOC(256 * sizeof(uint16_t), 64);
        uint16_t *Lb_m2 = (uint16_t*)AALLOC(256 * sizeof(uint16_t), 64);
        uint16_t *out_m1 = (uint16_t*)AALLOC(256 * sizeof(uint16_t), 64);
        uint16_t *out_m2 = (uint16_t*)AALLOC(256 * sizeof(uint16_t), 64);
        std::memset(Lb_m1, 0, 256 * sizeof(uint16_t));
        std::memset(Lb_m2, 0, 256 * sizeof(uint16_t));
        Bp16 La[243];
        uint8_t *plo_lo = (uint8_t*)malloc((size_t)N_lo);
        uint8_t *plo_hi = (uint8_t*)malloc((size_t)N_lo);
        uint16_t *proj_lo = (uint16_t*)malloc((size_t)N_lo * sizeof(uint16_t));
        uint16_t *proj_hi = (uint16_t*)malloc((size_t)N_hi * sizeof(uint16_t));
        int32_t *bins = (int32_t*)malloc((size_t)N_lo * sizeof(int32_t));
        int64_t *e_re = (int64_t*)malloc((size_t)N_lo * sizeof(int64_t));
        int64_t *e_im = (int64_t*)malloc((size_t)N_lo * sizeof(int64_t));
        int32_t idx_buf[32];
        double ph_re[243];

        #pragma omp for schedule(dynamic, 1)
        for (int rid = 0; rid < n_rows; rid++) {
            int ia = row_a2_off[rid], c = row_a1_c[rid];
            int32_t A2_c[6] = {0}, A1_c[6] = {0};
            { int x = 243 + ia; for (int k = 0; k <= 5; k++) { A2_c[k] = x % 3; x /= 3; } }
            { int x = c;        for (int k = 0; k <= 5; k++) { A1_c[k] = x % 3; x /= 3; } }
            // Exact G = T A2^3 - A1^3 directly
            Bp16 pr = {0, 0};
            for (int k = 0; k <= 5; k++) {
                int g3k1 = A2_c[k];
                if (k < 5) {
                    if (g3k1 == 1) pr.m1 |= (1U << (3 * k + 1));
                    else if (g3k1 == 2) pr.m2 |= (1U << (3 * k + 1));
                }
                int g3k = (3 - A1_c[k]) % 3;
                if (g3k == 1) pr.m1 |= (1U << (3 * k));
                else if (g3k == 2) pr.m2 |= (1U << (3 * k));
            }
            Bp16 pnr = bp_neg(pr);

            std::memset(is_sq, 0, BW * sizeof(uint64_t));
            std::memset(bins, 0, (size_t)N_lo * sizeof(int32_t));

            Bp16 powT[16]; powT[0] = Bp16{1, 0};
            for (int k = 1; k < d; k++) powT[k] = bp_mulT(powT[k - 1], pr, pnr);

            uint16_t bw[16];
            Bp16 cur = {1, 0};
            for (int k = 0; k < d; k++) {
                Bp16 z = cur; uint16_t wi = 0;
                for (int i = 0; i < 10; i++) {
                    int t1 = (z.m1 >> 15) & 1, t2 = (z.m2 >> 15) & 1;
                    int top = t1 ? 1 : (t2 ? 2 : 0);
                    wi += (uint16_t)(((3 - top) % 3) * POW3[i]);
                    z = bp_mulT(z, pr, pnr);
                }
                bw[k] = wi; cur = bp_mulT(cur, pr, pnr);
            }

            proj_lo[0] = 0;
            for (int k = 0; k < K; k++) {
                int pk = POW3[k]; uint16_t w1 = bw[k], w2 = add10(w1, w1);
                for (int r = 0; r < pk; r++) {
                    uint16_t p0 = proj_lo[r];
                    proj_lo[r + pk] = add10(p0, w1); proj_lo[r + 2 * pk] = add10(p0, w2);
                }
            }
            for (int i = 0; i < N_lo; i++) { plo_lo[i] = (uint8_t)(proj_lo[i] % 243); plo_hi[i] = (uint8_t)(proj_lo[i] / 243); }
            proj_hi[0] = 0;
            for (int k = 0; k < d - K; k++) {
                int pk = POW3[k]; uint16_t w1 = bw[K + k], w2 = add10(w1, w1);
                for (int r = 0; r < pk; r++) {
                    uint16_t p0 = proj_hi[r];
                    proj_hi[r + pk] = add10(p0, w1); proj_hi[r + 2 * pk] = add10(p0, w2);
                }
            }

            for (int i = 0; i < N_lo; i++) {
                Bp16 sqv = bp_mul(t_bp_lo[i], t_bp_lo[i], pr, pnr);
                sq_lo_m1[i] = sqv.m1; sq_lo_m2[i] = sqv.m2;
                if (is_monic_lo[i] && (sqv.m1 | sqv.m2)) {
                    uint16_t cm1 = sqv.m1 > sqv.m2 ? sqv.m1 : sqv.m2;
                    uint16_t cm2 = sqv.m1 > sqv.m2 ? sqv.m2 : sqv.m1;
                    int32_t idx = bp_monic_idx(cm1, cm2);
                    is_sq[idx >> 6] |= 1ULL << (idx & 63);
                }
            }

            for (int mi = 0; mi < n_mhi; mi++) {
                int thi = monic_hi_list[mi];
                Bp16 H = {0, 0}; int tmp = thi;
                for (int k = 0; k < 6; k++) {
                    int tc = tmp % 3; tmp /= 3;
                    if (tc == 1) H = bp_add(H, powT[10 + k]);
                    else if (tc == 2) H = bp_add(H, bp_neg(powT[10 + k]));
                }
                Bp16 H2 = bp_mul(H, H, pr, pnr);
                Bp16 bas[10]; bas[0] = bp_neg(H);
                for (int k = 1; k < 10; k++) bas[k] = bp_mulT(bas[k - 1], pr, pnr);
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
                        Bp16 lr = La[r];
                        La[r + pk] = bp_add(lr, b1); La[r + 2 * pk] = bp_add(lr, b2);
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
                        _mm512_storeu_si512((__m512i*)(out_m1 + b0), _mm512_max_epu16(c1, c2));
                        _mm512_storeu_si512((__m512i*)(out_m2 + b0), _mm512_min_epu16(c1, c2));
                    }
                    for (int b0 = 0; b0 < 243; b0 += 32) {
                        int b1 = (b0 + 32 < 243) ? (b0 + 32) : 243;
                        for (int b = b0; b < b1; b++) {
                            int32_t idx = bp_monic_idx(out_m1[b], out_m2[b]);
                            idx_buf[b - b0] = idx;
                            __builtin_prefetch(&is_sq[idx >> 6], 1, 3);
                        }
                        int len = b1 - b0;
                        for (int j = 0; j < len; j++) {
                            int32_t idx = idx_buf[j];
                            is_sq[idx >> 6] |= 1ULL << (idx & 63);
                        }
                    }
                }
            }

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
            for (int mi = 0; mi < n_mhi; mi++) {
                int thi = monic_hi_list[mi];
                int32_t base_m = thi * N_lo - HALF_P1[monic_hi_ks[mi]];
                uint16_t phi = proj_hi[thi];
                const uint8_t *ADD_LO = ADD5[phi % 243];
                const uint8_t *ADD_HI = ADD5[phi / 243];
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

            for (int p = 0; p < N_lo; p++) {
                e_re[p] = (int64_t)bins[p] + (int64_t)bins[neg10[p]];
                e_im[p] = 0;
            }
            e_re[0] += 1;
            fft3_zw3(e_re, e_im, 2 * m);

            int bad_im = 0;
            for (int p = 0; p < N_lo; p++) if (e_im[p] != 0) bad_im = 1;
            if (bad_im) fft_err++;

            int32_t kv0 = (int32_t)e_re[0];
            if (kv0 != -1) kl0_err++;
            int16_t *dst = out_kl_half + (size_t)rid * (n_pairs + 1);
            dst[0] = (int16_t)kv0;

            int Q_c[5] = {0}; { int x = row_Q_idx[rid]; for (int k = 0; k < 5; k++) { Q_c[k] = x % 3; x /= 3; } }
            const int *pr_a2 = pow_res_a2.data() + ia * 10;
            for (int y0 = 0; y0 < 243; y0++) {
                int x = y0, acc = 0;
                for (int i = 0; i < 5; i++) {
                    int yi = x % 3; x /= 3;
                    if (yi) for (int j = 0; j < 5; j++) acc += yi * Q_c[j] * pr_a2[i + j];
                }
                ph_re[y0] = w_re_t[acc % 3];
            }
            const uint16_t *ym = ym_a2_pos + (size_t)ia * n_pairs;
            double kv0_2 = (double)kv0 * (double)kv0;
            double rm2 = kv0_2, rm4 = kv0_2 * kv0_2, rm6 = rm4 * kv0_2;
            double dual_s = (double)kv0;
            int local_weil = 0;
            for (int pi = 0; pi < n_pairs; pi++) {
                int32_t kv = (int32_t)e_re[y_pos[pi]];
                if (kv > 13122 || kv < -13122) local_weil = 1;
                dst[1 + pi] = (int16_t)kv;
                dual_s += 2.0 * ph_re[ym[pi]] * (double)kv;
                double kv2 = (double)kv * (double)kv, kv4 = kv2 * kv2;
                rm2 += 2.0 * kv2; rm4 += 2.0 * kv4; rm6 += 2.0 * kv4 * kv2;
            }
            if (local_weil) weil_err++;
            int32_t dual_int = (int32_t)llround(dual_s / (double)N_lo);
            if (std::fabs(dual_s / (double)N_lo - (double)dual_int) > 1e-6 || dual_int != row_t5_0[rid]) dual_err++;
            m2_sum += rm2; m4_sum += rm4; m6_sum += rm6;
        }
        free(is_sq); AFREE(sq_lo_m1); AFREE(sq_lo_m2); AFREE(Lb_m1); AFREE(Lb_m2); AFREE(out_m1); AFREE(out_m2);
        free(plo_lo); free(plo_hi); free(proj_lo); free(proj_hi); free(bins); free(e_re); free(e_im);
    }
    out_moments[0] = m2_sum; out_moments[1] = m4_sum; out_moments[2] = m6_sum;
    out_errs[0] = kl0_err; out_errs[1] = dual_err; out_errs[2] = weil_err; out_errs[3] = fft_err;
    return (kl0_err || dual_err || weil_err || fft_err) ? -1 : 0;
}

// General Piece B2 (and m <= 4) kl_half generator (dmax <= 13!)
EXPORT int exp34_generate_any_half(
    int m,
    int n_rows,
    const int32_t* row_a2_off,
    const int32_t* row_a1_c,
    const int32_t* row_Q_idx,
    const int32_t* row_s_ref, // nullable (pass NULL to skip s_ref check)
    const int32_t* y_pos,     // [n_pairs]
    const uint16_t* ym_a2_pos,// [ny0 * n_pairs]
    const uint16_t* ym_a2_all,// [ny0 * ny]
    int use_int32,            // 0 -> out_kl16, 1 -> out_kl32
    int16_t* out_kl16,
    int32_t* out_kl32,
    double* out_moments,      // [m2, m4, m6]
    int32_t* out_errs         // [kl0_err, dual_err, fft_err, max_abs_kl]
) {
    ensure_tables();
    const int ny0 = POW3[m], ny = POW3[2 * m], n_pairs = (ny - 1) / 2, dG = 3 * m + 1;
    const double w3_re = -0.5, w3_im = 0.5 * std::sqrt(3.0);
    const double w_re_t[3] = {1.0, w3_re, w3_re}, w_im_t[3] = {0.0, w3_im, -w3_im};

    std::vector<int> pow_res_a2(ny0 * 2 * m, 0);
    for (int ia = 0; ia < ny0; ia++) {
        int A2_c[8] = {0}; { int x = ny0 + ia; for (int k = 0; k <= m; k++) { A2_c[k] = x % 3; x /= 3; } }
        for (int deg_s = 0; deg_s < 2 * m; deg_s++) {
            int r[16] = {0}; r[deg_s] = 1;
            for (int k = deg_s; k >= m; k--) if (r[k]) {
                int rc = r[k], sh = k - m;
                for (int j = 0; j <= m; j++) r[sh + j] = (r[sh + j] - rc * A2_c[j] + 9) % 3;
            }
            pow_res_a2[ia * 2 * m + deg_s] = r[m - 1];
        }
    }

    double m2_sum = 0.0, m4_sum = 0.0, m6_sum = 0.0;
    int32_t kl0_err = 0, dual_err = 0, fft_err = 0, max_abs_kl = 0;

    // Cap threads to 16 if dmax can reach 13 (m=4 R=1)
    int n_threads = (m == 4) ? 16 : omp_get_max_threads();

    #pragma omp parallel num_threads(n_threads) reduction(+:m2_sum,m4_sum,m6_sum,kl0_err,dual_err,fft_err) reduction(max:max_abs_kl)
    {
        KlWs ws;
        std::vector<int32_t> kl_vec(ny);
        std::vector<int32_t> mul_t(6561);
        std::vector<double> ph_re(ny0);

        #pragma omp for schedule(dynamic, 1)
        for (int rid = 0; rid < n_rows; rid++) {
            int ia = row_a2_off[rid], c = row_a1_c[rid];
            uint64_t A2_sw = idx_to_swar(ny0 + ia), A1_sw = idx_to_swar(c);
            uint64_t A2_3 = 0ULL, A1_3 = 0ULL;
            for (int k = 0; k <= m; k++) {
                A2_3 |= ((A2_sw >> (3 * k)) & 7ULL) << (9 * k);
                A1_3 |= ((A1_sw >> (3 * k)) & 7ULL) << (9 * k);
            }
            uint64_t G_sw = swar_sub(A2_3 << 3, A1_3);

            // Factor G_sw using all cached primes deg <= 8, leaving at most one irreducible factor deg >= 9
            uint64_t g = G_sw;
            int small_pids[16], n_small = 0, omega = 0;
            for (int pid = 0; pid < (int)g_primes.size(); pid++) {
                int dp = g_primes[pid].deg;
                if (2 * dp > swar_deg(g)) break;
                uint64_t q, r;
                swar_divmod(g, g_primes[pid].sw, &q, &r);
                if (r == 0ULL) { small_pids[n_small++] = pid; omega++; g = q; }
            }
            uint64_t big_P_sw = 0ULL; int big_P_deg = 0;
            if (swar_deg(g) > 0) {
                int dg = swar_deg(g); omega++;
                if (dg <= 8) { small_pids[n_small++] = g_prime_id_map[swar_to_idx(g)]; }
                else { big_P_sw = g; big_P_deg = dg; }
            }

            if (big_P_deg > 0) {
                uint64_t R_sw, dummy_r;
                swar_divmod(G_sw, big_P_sw, &R_sw, &dummy_r);
                uint64_t rb_sw = swar_inv_mod(R_sw, big_P_sw);
                int32_t P_c[20] = {0}, rb_c[20] = {0};
                for (int k = 0; k <= big_P_deg; k++) P_c[k] = (int32_t)((big_P_sw >> (3 * k)) & 7ULL);
                int drb = swar_deg(rb_sw);
                for (int k = 0; k <= drb; k++) rb_c[k] = (int32_t)((rb_sw >> (3 * k)) & 7ULL);
                if (kl_y_vec_ws(P_c, big_P_deg, rb_c, std::max(1, drb + 1), m, kl_vec.data(), ws) != 0) fft_err++;
            } else {
                std::fill(kl_vec.begin(), kl_vec.end(), 1);
            }

            for (int si = 0; si < n_small; si++) {
                int pid = small_pids[si];
                uint64_t fp_sw = g_primes[pid].sw;
                int dp = g_primes[pid].deg, nf = POW3[dp];
                uint64_t oth, dr;
                swar_divmod(G_sw, fp_sw, &oth, &dr);
                uint64_t ob = swar_inv_mod(oth, fp_sw);
                const int32_t *kt = g_kl_pool.data() + g_primes[pid].kl_off;
                const uint16_t *ym = g_ym_pool.data() + (size_t)pid * ny;
                for (int ri = 0; ri < nf; ri++) mul_t[ri] = kt[swar_to_idx(swar_mod(swar_mul(idx_to_swar(ri), ob), fp_sw, dp))];
                for (int yi = 0; yi < ny; yi++) kl_vec[yi] *= mul_t[ym[yi]];
            }

            int mu_g = (omega & 1) ? -1 : 1;
            if (kl_vec[0] != mu_g) kl0_err++;
            if (std::abs(kl_vec[0]) > max_abs_kl) max_abs_kl = std::abs(kl_vec[0]);

            int Q_c[6] = {0}; { int x = row_Q_idx[rid]; for (int k = 0; k < m; k++) { Q_c[k] = x % 3; x /= 3; } }
            const int *pr_a2 = pow_res_a2.data() + ia * 2 * m;
            for (int y0 = 0; y0 < ny0; y0++) {
                int x = y0, acc = 0;
                for (int i = 0; i < m; i++) {
                    int yi = x % 3; x /= 3;
                    if (yi) for (int j = 0; j < m; j++) acc += yi * Q_c[j] * pr_a2[i + j];
                }
                ph_re[y0] = w_re_t[acc % 3];
            }

            double kv0 = (double)kl_vec[0];
            double rm2 = kv0 * kv0, rm4 = rm2 * rm2, rm6 = rm4 * rm2;
            double dual_s = kv0;
            const uint16_t *ym_p = ym_a2_pos + (size_t)ia * n_pairs;
            if (use_int32) {
                int32_t *dst = out_kl32 + (size_t)rid * (n_pairs + 1);
                dst[0] = kl_vec[0];
                for (int pi = 0; pi < n_pairs; pi++) {
                    int32_t kv = kl_vec[y_pos[pi]];
                    dst[1 + pi] = kv;
                    if (std::abs(kv) > max_abs_kl) max_abs_kl = std::abs(kv);
                    dual_s += 2.0 * ph_re[ym_p[pi]] * (double)kv;
                    double kv2 = (double)kv * (double)kv, kv4 = kv2 * kv2;
                    rm2 += 2.0 * kv2; rm4 += 2.0 * kv4; rm6 += 2.0 * kv4 * kv2;
                }
            } else {
                int16_t *dst = out_kl16 + (size_t)rid * (n_pairs + 1);
                dst[0] = (int16_t)kl_vec[0];
                for (int pi = 0; pi < n_pairs; pi++) {
                    int32_t kv = kl_vec[y_pos[pi]];
                    dst[1 + pi] = (int16_t)kv;
                    if (std::abs(kv) > max_abs_kl) max_abs_kl = std::abs(kv);
                    dual_s += 2.0 * ph_re[ym_p[pi]] * (double)kv;
                    double kv2 = (double)kv * (double)kv, kv4 = kv2 * kv2;
                    rm2 += 2.0 * kv2; rm4 += 2.0 * kv4; rm6 += 2.0 * kv4 * kv2;
                }
            }
            if (row_s_ref != nullptr) {
                int32_t dual_int = (int32_t)llround(dual_s / (double)ny);
                if (std::fabs(dual_s / (double)ny - (double)dual_int) > 1e-6 || dual_int != row_s_ref[rid]) dual_err++;
            }
            m2_sum += rm2; m4_sum += rm4; m6_sum += rm6;
        }
    }
    out_moments[0] = m2_sum; out_moments[1] = m4_sum; out_moments[2] = m6_sum;
    out_errs[0] = kl0_err; out_errs[1] = dual_err; out_errs[2] = fft_err; out_errs[3] = max_abs_kl;
    return (kl0_err || dual_err || fft_err) ? -1 : 0;
}

// ---------------------------------------------------------------------------
// AVX-512 Row-Gram Builder K_row = M M^T (from kl_half) & Spectral Analyzer
// ---------------------------------------------------------------------------
static void unpack_M_block(
    int m, int r0, int nr_blk, int C_pad,
    const int32_t* row_a2_off, const int32_t* row_Q_idx,
    const uint16_t* ym_a2_pos,
    int use_int32, const int16_t* kl16, const int32_t* kl32,
    double* out_M
) {
    const int ny0 = POW3[m], ny = POW3[2 * m], n_pairs = (ny - 1) / 2;
    const double s2 = std::sqrt(2.0), w3_re = -0.5, w3_im = 0.5 * std::sqrt(3.0);
    const double w_re_t[3] = {1.0, w3_re, w3_re}, w_im_t[3] = {0.0, w3_im, -w3_im};
    std::vector<int> pow_res_a2(ny0 * 2 * m, 0);
    for (int ia = 0; ia < ny0; ia++) {
        int A2_c[8] = {0}; { int x = ny0 + ia; for (int k = 0; k <= m; k++) { A2_c[k] = x % 3; x /= 3; } }
        for (int deg_s = 0; deg_s < 2 * m; deg_s++) {
            int r[16] = {0}; r[deg_s] = 1;
            for (int k = deg_s; k >= m; k--) if (r[k]) {
                int rc = r[k], sh = k - m;
                for (int j = 0; j <= m; j++) r[sh + j] = (r[sh + j] - rc * A2_c[j] + 9) % 3;
            }
            pow_res_a2[ia * 2 * m + deg_s] = r[m - 1];
        }
    }
    #pragma omp parallel
    {
        std::vector<double> ph_re(ny0), ph_im(ny0);
        #pragma omp for schedule(static)
        for (int br = 0; br < nr_blk; br++) {
            int rid = r0 + br;
            int ia = row_a2_off[rid];
            int Q_c[6] = {0}; { int x = row_Q_idx[rid]; for (int k = 0; k < m; k++) { Q_c[k] = x % 3; x /= 3; } }
            const int *pr_a2 = pow_res_a2.data() + ia * 2 * m;
            for (int y0 = 0; y0 < ny0; y0++) {
                int x = y0, acc = 0;
                for (int i = 0; i < m; i++) {
                    int yi = x % 3; x /= 3;
                    if (yi) for (int j = 0; j < m; j++) acc += yi * Q_c[j] * pr_a2[i + j];
                }
                int phc = acc % 3; ph_re[y0] = w_re_t[phc]; ph_im[y0] = w_im_t[phc];
            }
            double *dst = out_M + (size_t)br * C_pad;
            const uint16_t *ym = ym_a2_pos + (size_t)ia * n_pairs;
            if (use_int32) {
                const int32_t *kh = kl32 + (size_t)rid * (n_pairs + 1);
                dst[0] = (double)kh[0];
                for (int pi = 0; pi < n_pairs; pi++) {
                    double kv = (double)kh[1 + pi] * s2; int r_a2 = ym[pi];
                    dst[1 + 2 * pi] = ph_re[r_a2] * kv;
                    dst[2 + 2 * pi] = -ph_im[r_a2] * kv;
                }
            } else {
                const int16_t *kh = kl16 + (size_t)rid * (n_pairs + 1);
                dst[0] = (double)kh[0];
                for (int pi = 0; pi < n_pairs; pi++) {
                    double kv = (double)kh[1 + pi] * s2; int r_a2 = ym[pi];
                    dst[1 + 2 * pi] = ph_re[r_a2] * kv;
                    dst[2 + 2 * pi] = -ph_im[r_a2] * kv;
                }
            }
            for (int j = ny; j < C_pad; j++) dst[j] = 0.0;
        }
    }
}

EXPORT void exp34_build_K_row(
    int m, int nr,
    const int32_t* row_a2_off, const int32_t* row_Q_idx, const uint16_t* ym_a2_pos,
    int use_int32, const int16_t* kl16, const int32_t* kl32,
    double* K_row // nr * nr
) {
    ensure_tables();
    const int ny = POW3[2 * m];
    const int C_pad = (ny + 7) & ~7;
    const int CHUNK = (nr <= 4096) ? nr : 1280;
    const int BS = 64, KS = 512;

    std::memset(K_row, 0, (size_t)nr * nr * sizeof(double));
    double *MA = (double*)AALLOC((size_t)CHUNK * C_pad * sizeof(double), 64);
    double *MB = (nr <= CHUNK) ? MA : (double*)AALLOC((size_t)CHUNK * C_pad * sizeof(double), 64);

    for (int i0 = 0; i0 < nr; i0 += CHUNK) {
        int ni = std::min(CHUNK, nr - i0);
        unpack_M_block(m, i0, ni, C_pad, row_a2_off, row_Q_idx, ym_a2_pos, use_int32, kl16, kl32, MA);
        for (int j0 = i0; j0 < nr; j0 += CHUNK) {
            int nj = std::min(CHUNK, nr - j0);
            const double *Mp = (j0 == i0) ? MA : MB;
            if (j0 != i0) unpack_M_block(m, j0, nj, C_pad, row_a2_off, row_Q_idx, ym_a2_pos, use_int32, kl16, kl32, MB);

            #pragma omp parallel for schedule(dynamic, 1)
            for (int ii = 0; ii < ni; ii += BS) {
                int ie = std::min(ii + BS, ni);
                int jj_start = (i0 == j0) ? ii : 0;
                for (int jj = jj_start; jj < nj; jj += BS) {
                    int je = std::min(jj + BS, nj);
                    for (int kk = 0; kk < C_pad; kk += KS) {
                        int len = std::min(kk + KS, C_pad) - kk;
                        int i_end4 = ii + ((ie - ii) & ~3);
                        for (int i = ii; i < i_end4; i += 4) {
                            const double *m0 = MA + (size_t)(i + 0) * C_pad + kk;
                            const double *m1 = MA + (size_t)(i + 1) * C_pad + kk;
                            const double *m2 = MA + (size_t)(i + 2) * C_pad + kk;
                            const double *m3 = MA + (size_t)(i + 3) * C_pad + kk;
                            int j_st = (i0 == j0 && ii == jj) ? i : jj;
                            int j_end4 = j_st + ((je - j_st) & ~3);
                            for (int j = j_st; j < j_end4; j += 4) {
                                const double *n0 = Mp + (size_t)(j + 0) * C_pad + kk;
                                const double *n1 = Mp + (size_t)(j + 1) * C_pad + kk;
                                const double *n2 = Mp + (size_t)(j + 2) * C_pad + kk;
                                const double *n3 = Mp + (size_t)(j + 3) * C_pad + kk;
                                __m512d c00 = _mm512_setzero_pd(), c01 = _mm512_setzero_pd(), c02 = _mm512_setzero_pd(), c03 = _mm512_setzero_pd();
                                __m512d c10 = _mm512_setzero_pd(), c11 = _mm512_setzero_pd(), c12 = _mm512_setzero_pd(), c13 = _mm512_setzero_pd();
                                __m512d c20 = _mm512_setzero_pd(), c21 = _mm512_setzero_pd(), c22 = _mm512_setzero_pd(), c23 = _mm512_setzero_pd();
                                __m512d c30 = _mm512_setzero_pd(), c31 = _mm512_setzero_pd(), c32 = _mm512_setzero_pd(), c33 = _mm512_setzero_pd();
                                for (int k = 0; k < len; k += 8) {
                                    __m512d a0 = _mm512_loadu_pd(m0 + k), a1 = _mm512_loadu_pd(m1 + k);
                                    __m512d a2 = _mm512_loadu_pd(m2 + k), a3 = _mm512_loadu_pd(m3 + k);
                                    __m512d b0 = _mm512_loadu_pd(n0 + k), b1 = _mm512_loadu_pd(n1 + k);
                                    __m512d b2 = _mm512_loadu_pd(n2 + k), b3 = _mm512_loadu_pd(n3 + k);
                                    c00 = _mm512_fmadd_pd(a0, b0, c00); c01 = _mm512_fmadd_pd(a0, b1, c01); c02 = _mm512_fmadd_pd(a0, b2, c02); c03 = _mm512_fmadd_pd(a0, b3, c03);
                                    c10 = _mm512_fmadd_pd(a1, b0, c10); c11 = _mm512_fmadd_pd(a1, b1, c11); c12 = _mm512_fmadd_pd(a1, b2, c12); c13 = _mm512_fmadd_pd(a1, b3, c13);
                                    c20 = _mm512_fmadd_pd(a2, b0, c20); c21 = _mm512_fmadd_pd(a2, b1, c21); c22 = _mm512_fmadd_pd(a2, b2, c22); c23 = _mm512_fmadd_pd(a2, b3, c23);
                                    c30 = _mm512_fmadd_pd(a3, b0, c30); c31 = _mm512_fmadd_pd(a3, b1, c31); c32 = _mm512_fmadd_pd(a3, b2, c32); c33 = _mm512_fmadd_pd(a3, b3, c33);
                                }
                                double *k0 = K_row + (size_t)(i0 + i + 0) * nr + j0 + j;
                                double *k1 = K_row + (size_t)(i0 + i + 1) * nr + j0 + j;
                                double *k2 = K_row + (size_t)(i0 + i + 2) * nr + j0 + j;
                                double *k3 = K_row + (size_t)(i0 + i + 3) * nr + j0 + j;
                                k0[0] += _mm512_reduce_add_pd(c00); k0[1] += _mm512_reduce_add_pd(c01); k0[2] += _mm512_reduce_add_pd(c02); k0[3] += _mm512_reduce_add_pd(c03);
                                k1[0] += _mm512_reduce_add_pd(c10); k1[1] += _mm512_reduce_add_pd(c11); k1[2] += _mm512_reduce_add_pd(c12); k1[3] += _mm512_reduce_add_pd(c13);
                                k2[0] += _mm512_reduce_add_pd(c20); k2[1] += _mm512_reduce_add_pd(c21); k2[2] += _mm512_reduce_add_pd(c22); k2[3] += _mm512_reduce_add_pd(c23);
                                k3[0] += _mm512_reduce_add_pd(c30); k3[1] += _mm512_reduce_add_pd(c31); k3[2] += _mm512_reduce_add_pd(c32); k3[3] += _mm512_reduce_add_pd(c33);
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
                                K_row[(size_t)(i0 + i + 0) * nr + j0 + j] += _mm512_reduce_add_pd(c0);
                                K_row[(size_t)(i0 + i + 1) * nr + j0 + j] += _mm512_reduce_add_pd(c1);
                                K_row[(size_t)(i0 + i + 2) * nr + j0 + j] += _mm512_reduce_add_pd(c2);
                                K_row[(size_t)(i0 + i + 3) * nr + j0 + j] += _mm512_reduce_add_pd(c3);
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
    AFREE(MA);
    if (MB != MA) AFREE(MB);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < nr; i++) {
        double *ri = K_row + (size_t)i * nr;
        for (int j = 0; j < i; j++) ri[j] = K_row[(size_t)j * nr + i];
    }
}

static void tred2_tqli_c(int n, double *G, double *evals_out) {
    std::vector<double> z(G, G + (size_t)n * n), d(n, 0.0), e(n, 0.0);
    for (int i = n - 1; i >= 1; i--) {
        int l = i - 1; double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; k++) scale += std::fabs(z[i * n + k]);
            if (scale == 0.0) e[i] = z[i * n + l];
            else {
                for (int k = 0; k <= l; k++) { z[i * n + k] /= scale; h += z[i * n + k] * z[i * n + k]; }
                double f = z[i * n + l], g = (f >= 0.0) ? -std::sqrt(h) : std::sqrt(h);
                e[i] = scale * g; h -= f * g; z[i * n + l] = f - g; f = 0.0;
                for (int j = 0; j <= l; j++) {
                    g = 0.0;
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
    for (int i = 0; i < n; i++) d[i] = z[i * n + i];
    for (int i = 1; i < n; i++) e[i - 1] = e[i];
    e[n - 1] = 0.0;
    for (int l = 0; l < n; l++) {
        int it_cnt = 0;
        while (1) {
            int m = l;
            while (m < n - 1) {
                double dd = std::fabs(d[m]) + std::fabs(d[m + 1]);
                if (std::fabs(e[m]) + dd == dd || std::fabs(e[m]) <= 1e-14 * std::max(1.0, dd)) break;
                m++;
            }
            if (m == l) break;
            if (++it_cnt > 120) break;
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]), r = std::hypot(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + std::copysign(r, g));
            double s = 1.0, c = 1.0, p = 0.0; int i = m - 1;
            for (; i >= l; i--) {
                double f = s * e[i], b = c * e[i]; r = std::hypot(f, g); e[i + 1] = r;
                if (r == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
                s = f / r; c = g / r; g = d[i + 1] - p; r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r; d[i + 1] = g + p; g = c * r - b;
            }
            if (r == 0.0 && i >= l) continue;
            d[l] -= p; e[l] = g; e[m] = 0.0;
        }
    }
    std::sort(d.begin(), d.end(), std::greater<double>());
    for (int i = 0; i < n; i++) evals_out[i] = (d[i] > -1e-9 && d[i] < 0.0) ? 0.0 : d[i];
}

static void tred2_tqli_evecs_c(int n, double *G, double *evals_out, double *evecs_out) {
    std::vector<double> z(G, G + (size_t)n * n), d(n, 0.0), e(n, 0.0);
    for (int i = n - 1; i >= 1; i--) {
        int l = i - 1; double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; k++) scale += std::fabs(z[i * n + k]);
            if (scale == 0.0) e[i] = z[i * n + l];
            else {
                for (int k = 0; k <= l; k++) { z[i * n + k] /= scale; h += z[i * n + k] * z[i * n + k]; }
                double f = z[i * n + l], g = (f >= 0.0) ? -std::sqrt(h) : std::sqrt(h);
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
                double dd = std::fabs(d[m]) + std::fabs(d[m + 1]);
                if (std::fabs(e[m]) + dd == dd || std::fabs(e[m]) <= 1e-14 * std::max(1.0, dd)) break;
                m++;
            }
            if (m == l) break;
            if (++it_cnt > 120) break;
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]), r = std::hypot(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + std::copysign(r, g));
            double s = 1.0, c = 1.0, p = 0.0; int i = m - 1;
            for (; i >= l; i--) {
                double f = s * e[i], b = c * e[i]; r = std::hypot(f, g); e[i + 1] = r;
                if (r == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
                s = f / r; c = g / r; g = d[i + 1] - p; r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r; d[i + 1] = g + p; g = c * r - b;
                for (int k = 0; k < n; k++) {
                    f = z[k * n + i + 1]; z[k * n + i + 1] = s * z[k * n + i] + c * f; z[k * n + i] = c * z[k * n + i] - s * f;
                }
            }
            if (r == 0.0 && i >= l) continue;
            d[l] -= p; e[l] = g; e[m] = 0.0;
        }
    }
    std::vector<int> order(n); for (int i = 0; i < n; i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return d[a] > d[b]; });
    for (int i = 0; i < n; i++) {
        double v = d[order[i]];
        evals_out[i] = (v > -1e-9 && v < 0.0) ? 0.0 : v;
        if (evecs_out) for (int r = 0; r < n; r++) evecs_out[i * n + r] = z[r * n + order[i]];
    }
}

EXPORT void exp34_analyze_sym_gram(
    const double* K, int sz, int k_steps, int compute_tr3,
    double* out_stats // [tr1, tr2, tr3, lam1, lam2, res1]
) {
    double tr1 = 0.0, tr2 = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:tr1,tr2)
    for (int i = 0; i < sz; i++) {
        const double *ri = K + (size_t)i * sz;
        tr1 += ri[i];
        double s2 = 0.0;
        #pragma omp simd reduction(+:s2)
        for (int j = 0; j < sz; j++) s2 += ri[j] * ri[j];
        tr2 += s2;
    }

    double tr3 = 0.0;
    if (compute_tr3) {
        #pragma omp parallel for schedule(static) reduction(+:tr3)
        for (int i = 0; i < sz; i++) {
            const double *ri = K + (size_t)i * sz;
            double s = 0.0;
            #pragma omp simd reduction(+:s)
            for (int k = 0; k < sz; k++) s += ri[k] * ri[k];
            tr3 += ri[i] * s;
        }
        const int BS = 64;
        double sum_off = 0.0;
        #pragma omp parallel reduction(+:sum_off)
        {
            double *blk = (double*)AALLOC((size_t)BS * BS * sizeof(double), 64);
            #pragma omp for schedule(dynamic, 1)
            for (int ii = 0; ii < sz; ii += BS) {
                int ie = std::min(ii + BS, sz);
                for (int jj = ii; jj < sz; jj += BS) {
                    int je = std::min(jj + BS, sz);
                    std::memset(blk, 0, (size_t)BS * BS * sizeof(double));
                    for (int kk = 0; kk < sz; kk += 512) {
                        int ke = std::min(kk + 512, sz);
                        for (int i = ii; i < ie; i++) {
                            const double * __restrict__ ri = K + (size_t)i * sz;
                            double * __restrict__ bi = blk + (i - ii) * BS;
                            int j = (ii == jj) ? (i + 1) : jj;
                            for (; j + 3 < je; j += 4) {
                                const double * __restrict__ rj0 = K + (size_t)(j + 0) * sz;
                                const double * __restrict__ rj1 = K + (size_t)(j + 1) * sz;
                                const double * __restrict__ rj2 = K + (size_t)(j + 2) * sz;
                                const double * __restrict__ rj3 = K + (size_t)(j + 3) * sz;
                                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                                #pragma omp simd reduction(+:s0,s1,s2,s3)
                                for (int k = kk; k < ke; k++) {
                                    double rik = ri[k];
                                    s0 += rik * rj0[k]; s1 += rik * rj1[k]; s2 += rik * rj2[k]; s3 += rik * rj3[k];
                                }
                                bi[j - jj + 0] += s0; bi[j - jj + 1] += s1; bi[j - jj + 2] += s2; bi[j - jj + 3] += s3;
                            }
                            for (; j < je; j++) {
                                const double * __restrict__ rj = K + (size_t)j * sz;
                                double s = 0.0;
                                #pragma omp simd reduction(+:s)
                                for (int k = kk; k < ke; k++) s += ri[k] * rj[k];
                                bi[j - jj] += s;
                            }
                        }
                    }
                    double local_s = 0.0;
                    for (int i = ii; i < ie; i++) {
                        const double *ri = K + (size_t)i * sz;
                        const double *bi = blk + (i - ii) * BS;
                        int j0 = (ii == jj) ? (i + 1) : jj;
                        for (int j = j0; j < je; j++) local_s += ri[j] * bi[j - jj];
                    }
                    sum_off += local_s;
                }
            }
            AFREE(blk);
        }
        tr3 += 2.0 * sum_off;
    }

    double lam1 = 0.0, lam2 = 0.0, res1 = 0.0;
    if (sz <= 120) {
        std::vector<double> Gsub(K, K + (size_t)sz * sz), evals(sz);
        tred2_tqli_c(sz, Gsub.data(), evals.data());
        lam1 = evals[0]; lam2 = (sz > 1) ? evals[1] : 0.0;
    } else {
        int ks = std::min(k_steps, sz);
        std::vector<double> Q((size_t)ks * sz), alphas(ks, 0.0), betas(ks, 0.0), z(sz), v1(sz, 0.0);
        uint64_t rng = 20261214ULL; double nrm2 = 0.0;
        for (int i = 0; i < sz; i++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double u1 = ((rng >> 11) + 0.5) * (1.0 / 9007199254740992.0);
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double u2 = ((rng >> 11) + 0.5) * (1.0 / 9007199254740992.0);
            double gv = std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
            Q[i] = gv; nrm2 += gv * gv;
        }
        double inv_n = 1.0 / std::sqrt(nrm2);
        for (int i = 0; i < sz; i++) Q[i] *= inv_n;

        int mk = 0;
        for (int k = 0; k < ks; k++) {
            const double *qk = Q.data() + (size_t)k * sz;
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < sz; i++) {
                const double *ri = K + (size_t)i * sz;
                double s = 0.0;
                #pragma omp simd reduction(+:s)
                for (int j = 0; j < sz; j++) s += ri[j] * qk[j];
                z[i] = s;
            }
            double ak = 0.0;
            for (int i = 0; i < sz; i++) ak += qk[i] * z[i];
            alphas[k] = ak; mk = k + 1;
            for (int pass = 0; pass < 2; pass++) {
                for (int j = 0; j <= k; j++) {
                    const double *qj = Q.data() + (size_t)j * sz;
                    double proj = 0.0;
                    #pragma omp simd reduction(+:proj)
                    for (int i = 0; i < sz; i++) proj += qj[i] * z[i];
                    if (proj != 0.0) {
                        #pragma omp simd
                        for (int i = 0; i < sz; i++) z[i] -= proj * qj[i];
                    }
                }
            }
            double bn2 = 0.0; for (int i = 0; i < sz; i++) bn2 += z[i] * z[i];
            double b = std::sqrt(bn2);
            if (k + 1 < ks) {
                if (b < 1e-12) break;
                betas[k] = b; double ib = 1.0 / b;
                double *qn = Q.data() + (size_t)(k + 1) * sz;
                for (int i = 0; i < sz; i++) qn[i] = z[i] * ib;
            }
        }
        std::vector<double> T(mk * mk, 0.0), tevals(mk), tevecs(mk * mk);
        for (int i = 0; i < mk; i++) {
            T[i * mk + i] = alphas[i];
            if (i + 1 < mk) T[i * mk + i + 1] = T[(i + 1) * mk + i] = betas[i];
        }
        tred2_tqli_evecs_c(mk, T.data(), tevals.data(), tevecs.data());
        lam1 = tevals[0]; lam2 = (mk > 1) ? tevals[1] : 0.0;
        for (int j = 0; j < mk; j++) {
            double c = tevecs[j]; const double *qj = Q.data() + (size_t)j * sz;
            for (int i = 0; i < sz; i++) v1[i] += c * qj[i];
        }
        double nv2 = 0.0; for (int i = 0; i < sz; i++) nv2 += v1[i] * v1[i];
        double inv_nv = (nv2 > 0.0) ? (1.0 / std::sqrt(nv2)) : 0.0;
        for (int i = 0; i < sz; i++) v1[i] *= inv_nv;
        double err2 = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:err2)
        for (int i = 0; i < sz; i++) {
            const double *ri = K + (size_t)i * sz; double s = 0.0;
            #pragma omp simd reduction(+:s)
            for (int j = 0; j < sz; j++) s += ri[j] * v1[j];
            double d = s - lam1 * v1[i]; err2 += d * d;
        }
        res1 = std::sqrt(err2) / std::max(1.0, lam1);
    }
    out_stats[0] = tr1; out_stats[1] = tr2; out_stats[2] = tr3;
    out_stats[3] = lam1; out_stats[4] = lam2; out_stats[5] = res1;
}

// Fused Streaming Lanczos directly on M^T M (from kl_half, zero N_y^2 allocation!)
EXPORT void exp34_streaming_lanczos_kl_half(
    int m, int nr,
    const int32_t* row_a2_off, const int32_t* row_Q_idx, const uint16_t* ym_a2_pos,
    int use_int32, const int16_t* kl16, const int32_t* kl32,
    int k_steps,
    double* out_stats // [lam1, lam2, res1, step_ms]
) {
    ensure_tables();
    const int ny0 = POW3[m], ny = POW3[2 * m], n_pairs = (ny - 1) / 2;
    const double s2 = std::sqrt(2.0), w3_re = -0.5, w3_im = 0.5 * std::sqrt(3.0);
    const double w_re_t[3] = {1.0, w3_re, w3_re}, w_im_t[3] = {0.0, w3_im, -w3_im};

    std::vector<int> pow_res_a2(ny0 * 2 * m, 0);
    for (int ia = 0; ia < ny0; ia++) {
        int A2_c[8] = {0}; { int x = ny0 + ia; for (int k = 0; k <= m; k++) { A2_c[k] = x % 3; x /= 3; } }
        for (int deg_s = 0; deg_s < 2 * m; deg_s++) {
            int r[16] = {0}; r[deg_s] = 1;
            for (int k = deg_s; k >= m; k--) if (r[k]) {
                int rc = r[k], sh = k - m;
                for (int j = 0; j <= m; j++) r[sh + j] = (r[sh + j] - rc * A2_c[j] + 9) % 3;
            }
            pow_res_a2[ia * 2 * m + deg_s] = r[m - 1];
        }
    }
    // Precompute ph_re, ph_im per row (nr * ny0 * 16 bytes ~ 80 MB for nr=21192)
    std::vector<double> ph_re((size_t)nr * ny0), ph_im((size_t)nr * ny0);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < nr; r++) {
        int ia = row_a2_off[r];
        int Q_c[6] = {0}; { int x = row_Q_idx[r]; for (int k = 0; k < m; k++) { Q_c[k] = x % 3; x /= 3; } }
        const int *pr_a2 = pow_res_a2.data() + ia * 2 * m;
        double *pr = ph_re.data() + (size_t)r * ny0;
        double *pi = ph_im.data() + (size_t)r * ny0;
        for (int y0 = 0; y0 < ny0; y0++) {
            int x = y0, acc = 0;
            for (int i = 0; i < m; i++) {
                int yi = x % 3; x /= 3;
                if (yi) for (int j = 0; j < m; j++) acc += yi * Q_c[j] * pr_a2[i + j];
            }
            int phc = acc % 3; pr[y0] = w_re_t[phc]; pi[y0] = w_im_t[phc];
        }
    }

    int ks = std::min(k_steps, std::min(nr, ny));
    int n_threads = omp_get_max_threads();
    std::vector<double> Q((size_t)ks * ny), alphas(ks, 0.0), betas(ks, 0.0), z(ny), v1(ny, 0.0);
    std::vector<double> z_pool((size_t)n_threads * ny, 0.0);

    uint64_t rng = 20261214ULL; double nrm2 = 0.0;
    for (int i = 0; i < ny; i++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        double u1 = ((rng >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        double u2 = ((rng >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        double gv = std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
        Q[i] = gv; nrm2 += gv * gv;
    }
    double inv_n = 1.0 / std::sqrt(nrm2);
    for (int i = 0; i < ny; i++) Q[i] *= inv_n;

    auto apply_MtM = [&](const double *vec, double *dst) {
        #pragma omp parallel num_threads(n_threads)
        {
            int tid = omp_get_thread_num();
            double *z_loc = z_pool.data() + (size_t)tid * ny;
            std::memset(z_loc, 0, (size_t)ny * sizeof(double));
            #pragma omp for schedule(static)
            for (int r = 0; r < nr; r++) {
                const uint16_t *ym = ym_a2_pos + (size_t)row_a2_off[r] * n_pairs;
                const double *pr = ph_re.data() + (size_t)r * ny0;
                const double *pi = ph_im.data() + (size_t)r * ny0;
                double acc, kvu0;
                if (use_int32) {
                    const int32_t *kh = kl32 + (size_t)r * (n_pairs + 1);
                    acc = (double)kh[0] * vec[0];
                    for (int p = 0; p < n_pairs; p++) {
                        double kv = (double)kh[1 + p]; int r_a2 = ym[p];
                        acc += s2 * kv * (pr[r_a2] * vec[1 + 2 * p] - pi[r_a2] * vec[2 + 2 * p]);
                    }
                    z_loc[0] += (double)kh[0] * acc;
                    kvu0 = acc * s2;
                    for (int p = 0; p < n_pairs; p++) {
                        double kvu = (double)kh[1 + p] * kvu0; int r_a2 = ym[p];
                        z_loc[1 + 2 * p] += pr[r_a2] * kvu;
                        z_loc[2 + 2 * p] -= pi[r_a2] * kvu;
                    }
                } else {
                    const int16_t *kh = kl16 + (size_t)r * (n_pairs + 1);
                    acc = (double)kh[0] * vec[0];
                    for (int p = 0; p < n_pairs; p++) {
                        double kv = (double)kh[1 + p]; int r_a2 = ym[p];
                        acc += s2 * kv * (pr[r_a2] * vec[1 + 2 * p] - pi[r_a2] * vec[2 + 2 * p]);
                    }
                    z_loc[0] += (double)kh[0] * acc;
                    kvu0 = acc * s2;
                    for (int p = 0; p < n_pairs; p++) {
                        double kvu = (double)kh[1 + p] * kvu0; int r_a2 = ym[p];
                        z_loc[1 + 2 * p] += pr[r_a2] * kvu;
                        z_loc[2 + 2 * p] -= pi[r_a2] * kvu;
                    }
                }
            }
            #pragma omp for schedule(static)
            for (int j = 0; j < ny; j++) {
                double s = 0.0;
                for (int t = 0; t < n_threads; t++) s += z_pool[(size_t)t * ny + j];
                dst[j] = s;
            }
        }
    };

    double step_ms = 0.0;
    int mk = 0;
    for (int k = 0; k < ks; k++) {
        double ts0 = omp_get_wtime();
        const double *qk = Q.data() + (size_t)k * ny;
        apply_MtM(qk, z.data());
        double ak = 0.0; for (int i = 0; i < ny; i++) ak += qk[i] * z[i];
        alphas[k] = ak; mk = k + 1;
        for (int pass = 0; pass < 2; pass++) {
            for (int j = 0; j <= k; j++) {
                const double *qj = Q.data() + (size_t)j * ny;
                double proj = 0.0;
                #pragma omp simd reduction(+:proj)
                for (int i = 0; i < ny; i++) proj += qj[i] * z[i];
                if (proj != 0.0) {
                    #pragma omp simd
                    for (int i = 0; i < ny; i++) z[i] -= proj * qj[i];
                }
            }
        }
        double bn2 = 0.0; for (int i = 0; i < ny; i++) bn2 += z[i] * z[i];
        double b = std::sqrt(bn2);
        if (k == 0) step_ms = (omp_get_wtime() - ts0) * 1000.0;
        if (k + 1 < ks) {
            if (b < 1e-12) break;
            betas[k] = b; double ib = 1.0 / b;
            double *qn = Q.data() + (size_t)(k + 1) * ny;
            for (int i = 0; i < ny; i++) qn[i] = z[i] * ib;
        }
    }

    std::vector<double> T(mk * mk, 0.0), tevals(mk), tevecs(mk * mk);
    for (int i = 0; i < mk; i++) {
        T[i * mk + i] = alphas[i];
        if (i + 1 < mk) T[i * mk + i + 1] = T[(i + 1) * mk + i] = betas[i];
    }
    tred2_tqli_evecs_c(mk, T.data(), tevals.data(), tevecs.data());
    double lam1 = tevals[0], lam2 = (mk > 1) ? tevals[1] : 0.0;
    for (int j = 0; j < mk; j++) {
        double c = tevecs[j]; const double *qj = Q.data() + (size_t)j * ny;
        for (int i = 0; i < ny; i++) v1[i] += c * qj[i];
    }
    double nv2 = 0.0; for (int i = 0; i < ny; i++) nv2 += v1[i] * v1[i];
    double inv_nv = (nv2 > 0.0) ? (1.0 / std::sqrt(nv2)) : 0.0;
    for (int i = 0; i < ny; i++) v1[i] *= inv_nv;
    apply_MtM(v1.data(), z.data());
    double err2 = 0.0;
    for (int i = 0; i < ny; i++) { double d = z[i] - lam1 * v1[i]; err2 += d * d; }
    double res1 = std::sqrt(err2) / std::max(1.0, lam1);
    out_stats[0] = lam1; out_stats[1] = lam2; out_stats[2] = res1; out_stats[3] = step_ms;
}

} // extern "C"
"""


# ---------------------------------------------------------------------------
# Section 2: C++ Compilation, Safe Windows DLL Management, & Basis Helpers
# ---------------------------------------------------------------------------

_dll_dir_handles: list[Any] = []


def compile_cpp_lib(work_dir: Path) -> tuple[ctypes.CDLL, Path, Path]:
    gpp = shutil.which("g++")
    if gpp is None:
        raise RuntimeError("g++ not found in PATH; MinGW g++ with OpenMP + AVX-512 is required.")
    cpp_path = work_dir / "exp34_accel.cpp"
    ext = ".dll" if os.name == "nt" else ".so"
    so_path = work_dir / f"exp34_accel{ext}"
    cpp_path.write_text(CPP_ENGINE_SRC, encoding="utf-8", newline="\n")
    flags = ["-O3", "-fopenmp", "-march=native", "-shared", str(cpp_path), "-o", str(so_path), "-lm"]
    if os.name != "nt":
        flags.insert(1, "-fPIC")
    proc = subprocess.run([gpp, *flags], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"g++ compile failed:\n{proc.stderr}\n{proc.stdout}")
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        _dll_dir_handles.append(os.add_dll_directory(str(Path(gpp).parent)))
        _dll_dir_handles.append(os.add_dll_directory(str(work_dir)))
    lib = ctypes.CDLL(str(so_path))

    c_i8p = ctypes.POINTER(ctypes.c_int8)
    c_u16p = ctypes.POINTER(ctypes.c_uint16)
    c_i16p = ctypes.POINTER(ctypes.c_int16)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    c_dp = ctypes.POINTER(ctypes.c_double)

    lib.exp34_init.argtypes = [ctypes.c_int]
    lib.exp34_init.restype = ctypes.c_int
    lib.exp34_get_sieve.argtypes = [c_i8p, c_i8p]
    lib.exp34_get_sieve.restype = None
    lib.exp34_prepare_ym_cache.argtypes = [ctypes.c_int]
    lib.exp34_prepare_ym_cache.restype = None
    lib.exp34_classify_pairs.argtypes = [
        ctypes.c_int, ctypes.c_int, c_i32p, c_i8p, c_i32p, c_i8p, c_i32p, c_i32p
    ]
    lib.exp34_classify_pairs.restype = None
    lib.exp34_compute_WT_exact.argtypes = [ctypes.c_int, c_i8p, c_i32p, c_i32p, c_i32p, c_i32p]
    lib.exp34_compute_WT_exact.restype = ctypes.c_int
    lib.exp34_analyze_WT_anatomy.argtypes = [
        ctypes.c_int, c_i8p, c_i32p, c_i32p, c_i32p,
        c_i64p, c_i64p, c_i64p, c_i64p, c_i64p, c_i64p, c_dp,
    ]
    lib.exp34_analyze_WT_anatomy.restype = ctypes.c_int
    lib.exp34_m5_R1_generate_half.argtypes = [
        ctypes.c_int, c_i32p, c_i32p, c_i32p, c_i32p, c_i32p, c_u16p,
        ctypes.c_int, c_i16p, c_dp, c_i32p,
    ]
    lib.exp34_m5_R1_generate_half.restype = ctypes.c_int
    lib.exp34_generate_any_half.argtypes = [
        ctypes.c_int, ctypes.c_int, c_i32p, c_i32p, c_i32p, c_i32p,
        c_i32p, c_u16p, c_u16p, ctypes.c_int, c_i16p, c_i32p, c_dp, c_i32p,
    ]
    lib.exp34_generate_any_half.restype = ctypes.c_int
    lib.exp34_build_K_row.argtypes = [
        ctypes.c_int, ctypes.c_int, c_i32p, c_i32p, c_u16p,
        ctypes.c_int, c_i16p, c_i32p, c_dp,
    ]
    lib.exp34_build_K_row.restype = None
    lib.exp34_analyze_sym_gram.argtypes = [c_dp, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp]
    lib.exp34_analyze_sym_gram.restype = None
    lib.exp34_streaming_lanczos_kl_half.argtypes = [
        ctypes.c_int, ctypes.c_int, c_i32p, c_i32p, c_u16p,
        ctypes.c_int, c_i16p, c_i32p, ctypes.c_int, c_dp,
    ]
    lib.exp34_streaming_lanczos_kl_half.restype = None
    return lib, cpp_path, so_path


def unload_cpp_lib(lib: ctypes.CDLL | None, cpp_path: Path, so_path: Path) -> None:
    if lib is not None and os.name == "nt":
        try:
            ctypes.windll.kernel32.FreeLibrary(ctypes.c_void_p(lib._handle))
        except Exception:
            pass
    for p in (so_path, cpp_path):
        try:
            if p.exists():
                p.unlink()
        except Exception:
            pass


def build_y_pos_and_ym(m: int) -> tuple[Any, Any, int]:
    """Return (y_pos_c, ym_a2_pos_c, n_pairs) without numpy."""
    ny0 = 3 ** m
    ny = 3 ** (2 * m)
    pairs: list[int] = []
    seen = {0}
    for yi in range(1, ny):
        if yi in seen:
            continue
        p = itop(yi)
        nyi = ptoi(tuple((3 - c) % 3 for c in p))
        seen.add(yi)
        seen.add(nyi)
        pairs.append(yi)
    n_pairs = len(pairs)
    assert n_pairs == (ny - 1) // 2
    y_pos_c = (ctypes.c_int32 * n_pairs)(*pairs)

    ym_a2_pos_c = (ctypes.c_uint16 * (ny0 * n_pairs))()
    y_polys = [itop(yi) for yi in pairs]
    for ia in range(ny0):
        A2 = itop(ny0 + ia)
        base = ia * n_pairs
        for pi, yp in enumerate(y_polys):
            ym_a2_pos_c[base + pi] = ptoi(poly_mod(yp, A2))
    return y_pos_c, ym_a2_pos_c, n_pairs


# ---------------------------------------------------------------------------
# Section 3: Part 1 -- Exact m = 1..5 Diag vs Off Anatomy
# ---------------------------------------------------------------------------

def run_part1_anatomy(lib: ctypes.CDLL) -> tuple[dict[int, dict[str, Any]], Any]:
    t0 = time.perf_counter()
    print("=" * 124)
    print("[PART 1] Exact m = 1..5 (n = 5..17) Diag(A_2=A_2') vs Off(A_2!=A_2') Anatomy of ||T_avg||_F^2 & ||W_avg||_F^2")
    print("=" * 124)

    part1_by_m: dict[int, dict[str, Any]] = {}
    t5_row0_saved = None

    for m in range(1, 6):
        tm = time.perf_counter()
        ny0 = 3 ** m
        nA1 = 3 ** (m + 1)
        A2_list = (ctypes.c_int32 * ny0)(*range(ny0, 2 * ny0))
        pcls = (ctypes.c_int8 * (ny0 * nA1))()
        Q_idx = (ctypes.c_int32 * (ny0 * nA1))()
        is_R1 = (ctypes.c_int8 * (ny0 * nA1))()
        lib.exp34_classify_pairs(m, ny0, A2_list, pcls, Q_idx, is_R1, None, None)

        tot_elem = ny0 * ny0 * nA1
        T_all = (ctypes.c_int32 * tot_elem)()
        Wa_all = (ctypes.c_int32 * tot_elem)()
        Wb_all = (ctypes.c_int32 * tot_elem)()
        rc_wt = lib.exp34_compute_WT_exact(m, pcls, Q_idx, T_all, Wa_all, Wb_all)
        assert rc_wt == 0, f"exp34_compute_WT_exact failed at m={m} rc={rc_wt}"

        if m == 5:
            t5_row0_saved = (ctypes.c_int32 * (ny0 * nA1))()
            for ia in range(ny0):
                base_src = ia * ny0 * nA1
                base_dst = ia * nA1
                for c in range(nA1):
                    t5_row0_saved[base_dst + c] = T_all[base_src + c]

        T_st = (ctypes.c_int64 * 32)()
        W_st = (ctypes.c_int64 * 32)()
        row_T = (ctypes.c_int64 * (2 * ny0))()
        row_W = (ctypes.c_int64 * (2 * ny0))()
        col_T = (ctypes.c_int64 * (2 * nA1))()
        col_W = (ctypes.c_int64 * (2 * nA1))()
        ent_st = (ctypes.c_double * 4)()

        rc_an = lib.exp34_analyze_WT_anatomy(
            m, pcls, T_all, Wa_all, Wb_all,
            T_st, W_st, row_T, row_W, col_T, col_W, ent_st,
        )
        assert rc_an == 0, f"exp34_analyze_WT_anatomy failed at m={m} rc={rc_an}"

        # Verify exact algebraic identities
        assert W_st[0] == (3 ** m) * T_st[0], f"Diag_W != 3^m Diag_T at m={m}"
        assert T_st[1] == T_st[0] + T_st[2]
        assert W_st[1] == W_st[0] + W_st[2]
        assert T_st[1] == T_st[10] + T_st[12] + T_st[16] + T_st[17] + T_st[18] + T_st[19]
        assert W_st[1] == W_st[10] + W_st[12] + W_st[16] + W_st[17] + W_st[18] + W_st[19]
        assert T_st[2] == T_st[20] + T_st[21]
        assert W_st[2] == W_st[20] + W_st[21]

        # Global two-point sum from T_avg(S'=0, A_1)
        sig_glob = sum(T_all[ia * ny0 * nA1 + c] for ia in range(ny0) for c in range(nA1))

        # Per-row and per-column ratio distributions
        row_ratios_T_all = [row_T[ny0 + r] / row_T[r] for r in range(ny0) if row_T[r] > 0]
        row_ratios_T_nz = [row_T[ny0 + r] / row_T[r] for r in range(1, ny0) if row_T[r] > 0]
        row_ratios_W_all = [row_W[ny0 + r] / row_W[r] for r in range(ny0) if row_W[r] > 0]
        row_ratios_W_nz = [row_W[ny0 + r] / row_W[r] for r in range(1, ny0) if row_W[r] > 0]

        col_ratios_T_all: list[tuple[float, int, int, int]] = []
        col_ratios_T_degm: list[float] = []
        col_ratios_T_ltm: list[float] = []
        col_ratios_W_all: list[float] = []
        for c in range(1, nA1):
            if col_T[c] > 0:
                rat = col_T[nA1 + c] / col_T[c]
                col_ratios_T_all.append((rat, c, col_T[c], col_T[nA1 + c]))
                if c >= ny0:
                    col_ratios_T_degm.append(rat)
                else:
                    col_ratios_T_ltm.append(rat)
            if col_W[c] > 0:
                col_ratios_W_all.append(col_W[nA1 + c] / col_W[c])

        # Free large buffers promptly
        del T_all, Wa_all, Wb_all

        part1_by_m[m] = {
            "m": m, "n": 3 * m + 2, "sig_glob": sig_glob,
            "T": [int(T_st[i]) for i in range(22)],
            "W": [int(W_st[i]) for i in range(22)],
            "row_T_0_ratio": row_T[ny0] / row_T[0],
            "row_W_0_ratio": row_W[ny0] / row_W[0],
            "row_T_q_all": quantiles(row_ratios_T_all),
            "row_T_q_nz": quantiles(row_ratios_T_nz),
            "row_W_q_all": quantiles(row_ratios_W_all),
            "row_W_q_nz": quantiles(row_ratios_W_nz),
            "col_T_q_all": quantiles([x[0] for x in col_ratios_T_all]),
            "col_T_q_degm": quantiles(col_ratios_T_degm),
            "col_T_q_ltm": quantiles(col_ratios_T_ltm),
            "col_W_q_all": quantiles(col_ratios_W_all),
            "col_T_sorted": sorted(col_ratios_T_all),
            "row_T_sorted": sorted([(row_T[ny0 + r] / row_T[r], r, row_T[r], row_T[ny0 + r]) for r in range(ny0) if row_T[r] > 0]),
            "max_entry_ratio_T": float(ent_st[0]),
            "max_entry_val_T": float(ent_st[1]),
            "max_entry_ratio_nz_T": float(ent_st[2]),
            "elapsed_s": time.perf_counter() - tm,
        }
        print(f"  [m={m}] Exact Z[w_3] WT + Mobius/Direct gcd cross-check PASSED in {part1_by_m[m]['elapsed_s']:.2f}s "
              f"(Sig={sig_glob}, ||T_avg||_F^2={T_st[1]}, Diag={T_st[0]}, Off/Diag={T_st[2]/T_st[0]:+.5f})")

    # Verify exact exp29 checkpoints across m = 1..5
    exp29_T_tot = {1: 184, 2: 32780, 3: 2120660, 4: 134859366, 5: 11218410942}
    exp29_T_diag = {1: 120, 2: 32886, 3: 1881306, 4: 139251516, 5: 11070740514}
    exp29_W_tot = {1: 552, 2: 322452, 3: 58927338, 4: 11315975886, 5: 2714569289262}
    exp29_sig = {1: 21, 2: 132, 3: -318, 4: -501, 5: 34881}
    for m in range(1, 6):
        assert part1_by_m[m]["T"][1] == exp29_T_tot[m]
        assert part1_by_m[m]["T"][0] == exp29_T_diag[m]
        assert part1_by_m[m]["W"][1] == exp29_W_tot[m]
        assert part1_by_m[m]["sig_glob"] == exp29_sig[m]
    print("  [CHECKPOINT] All m = 1..5 ||T_avg||_F^2, Diag_T, ||W_avg||_F^2, Sig_glob match exp28/exp29 EXACTLY (0 mismatches).\n")

    # Print Part 1 Tables
    print("  [1A] Exact Diag(A_2=A_2') vs Off(A_2!=A_2') & S'=0 / y_0=0 vs Nonzero Split (m = 1..5):")
    print(f"  {'m':>1s} | {'Kernel':6s} | {'Tot ||M||_F^2':>15s} | {'Diag':>15s} | {'Off':>16s} | {'Off/Diag':>9s} | "
          f"{'Row0 Off/Diag':>13s} | {'RowNZ Off/Diag':>14s} | {'Row0% Tot':>9s}")
    print("  " + "-" * 120)
    for m in range(1, 6):
        d = part1_by_m[m]
        for lbl, key in (("T_avg", "T"), ("W_avg", "W")):
            st = d[key]
            r0_od = st[5] / st[3] if st[3] > 0 else 0.0
            rnz_od = st[8] / st[6] if st[6] > 0 else 0.0
            print(f"  {m:1d} | {lbl:6s} | {st[1]:15d} | {st[0]:15d} | {st[2]:+16d} | {st[2]/st[0]:+9.5f} | "
                  f"{r0_od:+13.5f} | {rnz_od:+14.5f} | {100.0*st[4]/st[1]:8.3f}%")
        print("  " + "-" * 120)

    print("\n  [1B] Exact Piece-Pair Decomposition of ||T_avg||_F^2 & ||W_avg||_F^2 (and Off_AA, Off_BB, Off_B2B2, 2Re<A,B>, Smooth):")
    print(f"  {'m':>1s} | {'K':1s} | {'Off_ALL':>14s} | {'Off_AA (ratio)':>20s} | {'Off_BB (ratio)':>20s} | "
          f"{'Off_B2B2 (ratio)':>20s} | {'2Re<A,B>':>14s} | {'Sm+Cross':>13s}")
    print("  " + "-" * 122)
    for m in range(1, 6):
        d = part1_by_m[m]
        for lbl, key in (("T", "T"), ("W", "W")):
            st = d[key]
            off_aa = st[10] - st[9]
            off_bb = st[12] - st[11]
            off_b2 = st[14] - st[13]
            off_sm = (st[16] - st[15]) + st[18] + st[19]
            r_aa = off_aa / st[9] if st[9] > 0 else 0.0
            r_bb = off_bb / st[11] if st[11] > 0 else 0.0
            r_b2 = off_b2 / st[13] if st[13] > 0 else 0.0
            print(f"  {m:1d} | {lbl:1s} | {st[2]:+14d} | {off_aa:+11d} ({r_aa:+.3f}) | {off_bb:+11d} ({r_bb:+.3f}) | "
                  f"{off_b2:+11d} ({r_b2:+.3f}) | {st[17]:+14d} | {off_sm:+13d}")
        print("  " + "-" * 122)

    print("\n  [1C] Exact gcd(A_2, A_2') = 1 vs gcd(A_2, A_2') != 1 Decomposition (A_2 != A_2', Mobius == Direct Verified):")
    print(f"  {'m':>1s} | {'Kernel':6s} | {'Off_ALL':>16s} | {'Off(gcd=1)':>16s} | {'Off(gcd!=1)':>16s} | "
          f"{'gcd=1/Diag':>10s} | {'gcd!=1/Diag':>11s}")
    print("  " + "-" * 100)
    for m in range(1, 6):
        d = part1_by_m[m]
        for lbl, key in (("T_avg", "T"), ("W_avg", "W")):
            st = d[key]
            print(f"  {m:1d} | {lbl:6s} | {st[2]:+16d} | {st[20]:+16d} | {st[21]:+16d} | "
                  f"{st[20]/st[0]:+10.5f} | {st[21]/st[0]:+11.5f}")
        print("  " + "-" * 100)

    print("\n  [1D] Per-Row (S'-wise & y_0-wise) & Per-Column (A_1-wise) Ratio (Tot / Diag) Distribution (m = 3, 4, 5):")
    for m in (3, 4, 5):
        d = part1_by_m[m]
        glob_T = d["T"][1] / d["T"][0]
        glob_W = d["W"][1] / d["W"][0]
        rTa, rTnz = d["row_T_q_all"], d["row_T_q_nz"]
        cTa, cTm, cTlt = d["col_T_q_all"], d["col_T_q_degm"], d["col_T_q_ltm"]
        rWa, cWa = d["row_W_q_all"], d["col_W_q_all"]
        print(f"  [m={m}] T_avg global={glob_T:.5f}, W_avg global={glob_W:.5f} | max_entry_ratio(T)={d['max_entry_ratio_T']:.3f} (nz={d['max_entry_ratio_nz_T']:.3f}), max|T_avg|={d['max_entry_val_T']:.0f}")
        print(f"    Row S' (n={rTa['n']:3d}): S'=0={d['row_T_0_ratio']:.5f} | min={rTa['min']:.5f}, p5={rTa['p5']:.5f}, med={rTa['med']:.5f}, p95={rTa['p95']:.5f}, max={rTa['max']:.5f}, max/min={rTa['max_min']:.4f}")
        print(f"    Col A1 (n={cTa['n']:3d}): ALL min={cTa['min']:.5f}, p5={cTa['p5']:.5f}, med={cTa['med']:.5f}, p95={cTa['p95']:.5f}, max={cTa['max']:.5f}, max/min={cTa['max_min']:.4f}")
        print(f"      deg(A1)=m (n={cTm['n']:3d}): min={cTm['min']:.5f}, med={cTm['med']:.5f}, max={cTm['max']:.5f}, max/min={cTm['max_min']:.4f} | "
              f"deg(A1)<m (n={cTlt['n']:3d}): min={cTlt['min']:.5f}, med={cTlt['med']:.5f}, max={cTlt['max']:.5f}, max/min={cTlt['max_min']:.4f}")
        print(f"    W_avg Row y0: y0=0={d['row_W_0_ratio']:.5f}, min={rWa['min']:.5f}, med={rWa['med']:.5f}, max={rWa['max']:.5f}, max/min={rWa['max_min']:.4f} | "
              f"Col A1: min={cWa['min']:.5f}, med={cWa['med']:.5f}, max={cWa['max']:.5f}, max/min={cWa['max_min']:.4f}")
        top3_col = d["col_T_sorted"][-3:][::-1]
        bot3_col = d["col_T_sorted"][:3]
        print("    Top-3 A1 cols: " + ", ".join(f"{poly_str(itop(c))}(r={r:.4f},D={dv})" for r, c, dv, tv in top3_col))
        print("    Bot-3 A1 cols: " + ", ".join(f"{poly_str(itop(c))}(r={r:.4f},D={dv})" for r, c, dv, tv in bot3_col))
        top3_row = d["row_T_sorted"][-3:][::-1]
        bot3_row = d["row_T_sorted"][:3]
        print("    Top-3 S' rows: " + ", ".join(f"{poly_str(itop(s))}(r={r:.4f})" for r, s, dv, tv in top3_row) + " | "
              "Bot-3 S' rows: " + ", ".join(f"{poly_str(itop(s))}(r={r:.4f})" for r, s, dv, tv in bot3_row))

    print("\n  [1E] Exact 5-Point log_3 Scaling Slopes Across m = 1..5 (|Off| vs Diag & Trivial):")
    ms_f = [1.0, 2.0, 3.0, 4.0, 5.0]
    series_1e = [
        ("T: Diag", [part1_by_m[m]["T"][0] for m in range(1, 6)], 4.0, 5.0),
        ("T: |Off|", [abs(part1_by_m[m]["T"][2]) for m in range(1, 6)], 4.0, 5.0),
        ("T: |Off_AA|", [abs(part1_by_m[m]["T"][10] - part1_by_m[m]["T"][9]) for m in range(1, 6)], 4.0, 5.0),
        ("T: |Off_BB|", [abs(part1_by_m[m]["T"][12] - part1_by_m[m]["T"][11]) for m in range(1, 6)], 4.0, 5.0),
        ("T: |2Re<A,B>|", [abs(part1_by_m[m]["T"][17]) for m in range(1, 6)], 4.0, 5.0),
        ("T: |Off(gcd=1)|", [abs(part1_by_m[m]["T"][20]) for m in range(1, 6)], 4.0, 5.0),
        ("T: |Off(gcd!=1)|", [abs(part1_by_m[m]["T"][21]) for m in range(1, 6)], 4.0, 5.0),
        ("W: Diag", [part1_by_m[m]["W"][0] for m in range(1, 6)], 5.0, 6.0),
        ("W: |Off|", [abs(part1_by_m[m]["W"][2]) for m in range(1, 6)], 5.0, 6.0),
        ("W: |Off_AA|", [abs(part1_by_m[m]["W"][10] - part1_by_m[m]["W"][9]) for m in range(1, 6)], 5.0, 6.0),
        ("W: |Off_BB|", [abs(part1_by_m[m]["W"][12] - part1_by_m[m]["W"][11]) for m in range(1, 6)], 5.0, 6.0),
        ("W: |2Re<A,B>|", [abs(part1_by_m[m]["W"][17]) for m in range(1, 6)], 5.0, 6.0),
        ("W: |Off(gcd=1)|", [abs(part1_by_m[m]["W"][20]) for m in range(1, 6)], 5.0, 6.0),
        ("W: |Off(gcd!=1)|", [abs(part1_by_m[m]["W"][21]) for m in range(1, 6)], 5.0, 6.0),
    ]
    for name, vals, diag_exp, triv_exp in series_1e:
        if any(v <= 0 for v in vals):
            if all(v > 0 for v in vals[1:]):
                l25 = [math.log(v, 3) for v in vals[1:]]
                inc25 = [l25[i + 1] - l25[i] for i in range(3)]
                sl_25 = ols_slope(ms_f[1:], l25)
                print(f"    {name:18s} (Diag={diag_exp:.1f}, Triv={triv_exp:.1f}): "
                      f"inc(2..5)=(--, {inc25[0]:.3f}, {inc25[1]:.3f}, {inc25[2]:.3f}) | "
                      f"OLS(2..5)={sl_25:.4f}")
            else:
                l3s = [math.log(v, 3) if v > 0 else float("nan") for v in vals]
                print(f"    {name:18s} (Diag={diag_exp:.1f}, Triv={triv_exp:.1f}): log3={l3s}")
            continue
        l3s = [math.log(v, 3) for v in vals]
        inc = [l3s[i + 1] - l3s[i] for i in range(4)]
        sl_all = ols_slope(ms_f, l3s)
        sl_25 = ols_slope(ms_f[1:], l3s[1:])
        print(f"    {name:18s} (Diag={diag_exp:.1f}, Triv={triv_exp:.1f}): "
              f"inc=({inc[0]:.3f}, {inc[1]:.3f}, {inc[2]:.3f}, {inc[3]:.3f}) | "
              f"OLS(1..5)={sl_all:.4f}, OLS(2..5)={sl_25:.4f}")
    print(f"  Part 1 completed cleanly in {time.perf_counter() - t0:.2f}s.\n")
    return part1_by_m, t5_row0_saved


# ---------------------------------------------------------------------------
# Section 4: Part 2 -- m=1..4 Verification & Full m=5 R=1 + Piece B2
# ---------------------------------------------------------------------------

def eval_m_le4_subblock(
    lib: ctypes.CDLL,
    m: int,
    lbl: str,
    rows: list[tuple[int, int, int]], # (ia, c, q_idx)
    y_pos_c: Any,
    ym_a2_pos_c: Any,
    n_pairs: int,
    compute_tr3: bool = True,
) -> dict[str, Any]:
    nr = len(rows)
    ny = 3 ** (2 * m)
    ra2 = (ctypes.c_int32 * nr)(*(r[0] for r in rows))
    rc = (ctypes.c_int32 * nr)(*(r[1] for r in rows))
    rq = (ctypes.c_int32 * nr)(*(r[2] for r in rows))
    kl32 = (ctypes.c_int32 * (nr * (n_pairs + 1)))()
    mom = (ctypes.c_double * 3)()
    errs = (ctypes.c_int32 * 4)()
    rc_gen = lib.exp34_generate_any_half(
        m, nr, ra2, rc, rq, None, y_pos_c, ym_a2_pos_c, None, 1, None, kl32, mom, errs
    )
    assert rc_gen == 0, f"m={m} {lbl} gen failed errs={list(errs)}"
    K_row = (ctypes.c_double * (nr * nr))()
    lib.exp34_build_K_row(m, nr, ra2, rq, ym_a2_pos_c, 1, None, kl32, K_row)
    st = (ctypes.c_double * 6)()
    lib.exp34_analyze_sym_gram(K_row, nr, 160, 1 if compute_tr3 else 0, st)
    tr1, tr2, tr3, lam1, lam2, res1 = [float(st[i]) for i in range(6)]
    assert res1 < 1e-9, f"m={m} {lbl} Lanczos res1={res1}"
    assert abs(tr1 - mom[0]) <= 1e-5 * max(1.0, tr1), (tr1, mom[0])
    op = math.sqrt(max(0.0, lam1))
    sig2 = mom[0] / (nr * ny)
    m4v = mom[1] / (nr * ny)
    m6v = mom[2] / (nr * ny)
    mp_edge = math.sqrt(sig2) * (math.sqrt(nr) + math.sqrt(ny))
    tr2_mp = mp_tr2(sig2, m4v, nr, ny)
    tr3_mp = mp_tr3(sig2, m4v, m6v, nr, ny)
    b3m = 3.0 ** (3 * m)
    return {
        "lbl": lbl, "m": m, "nr": nr, "nc": ny,
        "op": op, "op_mp": op / mp_edge,
        "gap12": lam1 / lam2 if lam2 > 1e-12 else float("inf"),
        "tr2_mp": tr2 / tr2_mp,
        "tr3": tr3, "tr3_mp": (tr3 / tr3_mp) if compute_tr3 else 0.0,
        "tr3_root6": (tr3 ** (1.0 / 6.0)) if compute_tr3 else 0.0,
        "cs_op_3_3m": math.sqrt(nr / (3.0 ** (2 * m))) * op / b3m,
        "res1": res1, "max_abs_kl": int(errs[3]),
    }


def run_part2_r1_and_b2(lib: ctypes.CDLL, t5_row0_saved: Any, self_test: bool = False) -> None:
    print("=" * 124)
    print("[PART 2] Exact m = 1..4 Cross-Verification & ALL-ROWS m = 5 (N_y = 59,049) R=1 + Piece B2 Engine")
    print("=" * 124)

    # 2A. Cross-verify m = 1, 2, 3, 4 R=1 and Piece B2 (plus ALL at m=1..3) against exp28/exp29
    t_ver = time.perf_counter()
    chk_m_r1: dict[int, dict[str, Any]] = {}
    chk_m_b2: dict[int, dict[str, Any]] = {}

    for m in (1, 2, 3, 4):
        lib.exp34_prepare_ym_cache(m)
        ny0 = 3 ** m
        nA1 = 3 ** (m + 1)
        A2_list = (ctypes.c_int32 * ny0)(*range(ny0, 2 * ny0))
        pcls = (ctypes.c_int8 * (ny0 * nA1))()
        Q_idx = (ctypes.c_int32 * (ny0 * nA1))()
        is_R1 = (ctypes.c_int8 * (ny0 * nA1))()
        lib.exp34_classify_pairs(m, ny0, A2_list, pcls, Q_idx, is_R1, None, None)

        rows_r1, rows_b2, rows_all = [], [], []
        for ia in range(ny0):
            for c in range(nA1):
                cl = pcls[ia * nA1 + c]
                if cl == 0:
                    continue
                q = int(Q_idx[ia * nA1 + c])
                rows_all.append((ia, c, q))
                if is_R1[ia * nA1 + c] == 1:
                    rows_r1.append((ia, c, q))
                if cl == 3:
                    rows_b2.append((ia, c, q))

        y_pos_c, ym_a2_pos_c, n_pairs = build_y_pos_and_ym(m)
        chk_m_r1[m] = eval_m_le4_subblock(lib, m, "R=1", rows_r1, y_pos_c, ym_a2_pos_c, n_pairs)
        if rows_b2:
            chk_m_b2[m] = eval_m_le4_subblock(lib, m, "PieceB2", rows_b2, y_pos_c, ym_a2_pos_c, n_pairs)
        if m <= 3:
            res_all = eval_m_le4_subblock(lib, m, "ALL", rows_all, y_pos_c, ym_a2_pos_c, n_pairs)
            if m == 1:
                assert abs(res_all["op"] - 36.43) < 0.02
            elif m == 2:
                assert abs(res_all["op"] - 782.42) < 0.05
            elif m == 3:
                assert abs(res_all["op"] - 12975.73) < 0.10 and abs(res_all["tr3_mp"] - 1.3790) < 1e-3

    # Assert exact match vs exp29 benchmarks on m=1..4 R=1 and m=3,4 Piece B2
    assert abs(chk_m_r1[1]["op"] - 34.73) < 0.02 and abs(chk_m_r1[1]["tr3_mp"] - 5.9496) < 1e-3
    assert abs(chk_m_r1[2]["op"] - 601.62) < 0.05 and abs(chk_m_r1[2]["tr3_mp"] - 0.9353) < 1e-3
    assert abs(chk_m_r1[3]["op"] - 10326.85) < 0.10 and abs(chk_m_r1[3]["tr3_mp"] - 1.0109) < 1e-3
    assert abs(chk_m_r1[4]["op"] - 155001.99) < 0.20 and abs(chk_m_r1[4]["tr2_mp"] - 1.0017) < 1e-4 and abs(chk_m_r1[4]["tr3_mp"] - 1.0041) < 1e-4
    assert abs(chk_m_b2[3]["op"] - 9445.95) < 0.10 and abs(chk_m_b2[3]["tr3_mp"] - 1.6274) < 1e-3
    assert abs(chk_m_b2[4]["op"] - 146509.58) < 0.20 and abs(chk_m_b2[4]["tr2_mp"] - 1.2251) < 1e-4 and abs(chk_m_b2[4]["tr3_mp"] - 1.5640) < 1e-4
    print(f"  [2A] Exact m = 1..4 cross-verification PASSED in {time.perf_counter() - t_ver:.2f}s (0 mismatches vs exp28/exp29):")
    for m in (1, 2, 3, 4):
        r = chk_m_r1[m]
        print(f"    m={m} R=1 ({r['nr']:4d}x{r['nc']:4d}): op={r['op']:10.2f}, op/MP={r['op_mp']:.4f}, "
              f"gap12={r['gap12']:.4f}, Tr2/MP={r['tr2_mp']:.4f}, Tr3/MP={r['tr3_mp']:.4f}, CS_op/3^3m={r['cs_op_3_3m']:.4f}")
    for m in (3, 4):
        r = chk_m_b2[m]
        print(f"    m={m} B2  ({r['nr']:4d}x{r['nc']:4d}): op={r['op']:10.2f}, op/MP={r['op_mp']:.4f}, "
              f"gap12={r['gap12']:.4f}, Tr2/MP={r['tr2_mp']:.4f}, Tr3/MP={r['tr3_mp']:.4f}, CS_op/3^3m={r['cs_op_3_3m']:.4f}")

    if self_test:
        print("\n  [--self-test] Running quick m=5 R=1 (20-row) & Piece B2 (15-A2) verification...")
        m5 = 5
        ny0_5, nA1_5, ny5 = 243, 729, 59049
        lib.exp34_prepare_ym_cache(m5)
        A2_5 = (ctypes.c_int32 * ny0_5)(*range(ny0_5, 2 * ny0_5))
        pcls5 = (ctypes.c_int8 * (ny0_5 * nA1_5))()
        Q5 = (ctypes.c_int32 * (ny0_5 * nA1_5))()
        R1_5 = (ctypes.c_int8 * (ny0_5 * nA1_5))()
        lib.exp34_classify_pairs(m5, ny0_5, A2_5, pcls5, Q5, R1_5, None, None)
        y_pos5, ym_a2_pos5, n_pairs5 = build_y_pos_and_ym(m5)
        rows_r1_20 = []
        for ia in range(ny0_5):
            for c in range(nA1_5):
                if R1_5[ia * nA1_5 + c] == 1:
                    rows_r1_20.append((ia, c, int(Q5[ia * nA1_5 + c]), int(t5_row0_saved[ia * nA1_5 + c])))
                    if len(rows_r1_20) >= 20:
                        break
            if len(rows_r1_20) >= 20:
                break
        nr_t = len(rows_r1_20)
        kl16_t = (ctypes.c_int16 * (nr_t * (n_pairs5 + 1)))()
        mom_t = (ctypes.c_double * 3)()
        err_t = (ctypes.c_int32 * 4)()
        rc_t = lib.exp34_m5_R1_generate_half(
            nr_t,
            (ctypes.c_int32 * nr_t)(*(x[0] for x in rows_r1_20)),
            (ctypes.c_int32 * nr_t)(*(x[1] for x in rows_r1_20)),
            (ctypes.c_int32 * nr_t)(*(x[2] for x in rows_r1_20)),
            (ctypes.c_int32 * nr_t)(*(x[3] for x in rows_r1_20)),
            y_pos5, ym_a2_pos5, 20, kl16_t, mom_t, err_t,
        )
        assert rc_t == 0 and list(err_t) == [0, 0, 0, 0], list(err_t)
        print("  [--self-test] m=5 AVX-512 R=1 20-row cross-check vs T5_row0 PASSED (0 mismatches)!")
        return

    # 2B. ALL-ROWS m = 5 M_glob[R=1] (11,070 x 59,049)
    t_m5 = time.perf_counter()
    m5 = 5
    ny0_5, nA1_5, ny5 = 243, 729, 59049
    A2_5 = (ctypes.c_int32 * ny0_5)(*range(ny0_5, 2 * ny0_5))
    pcls5 = (ctypes.c_int8 * (ny0_5 * nA1_5))()
    Q5 = (ctypes.c_int32 * (ny0_5 * nA1_5))()
    R1_5 = (ctypes.c_int8 * (ny0_5 * nA1_5))()
    lib.exp34_classify_pairs(m5, ny0_5, A2_5, pcls5, Q5, R1_5, None, None)

    cnt_cls = defaultdict(int)
    rows_r1_all: list[tuple[int, int, int, int]] = []
    rows_b2_all: list[tuple[int, int, int, int]] = []
    for ia in range(ny0_5):
        for c in range(nA1_5):
            cl = int(pcls5[ia * nA1_5 + c])
            if cl == 0:
                continue
            cnt_cls[cl] += 1
            q = int(Q5[ia * nA1_5 + c])
            t0v = int(t5_row0_saved[ia * nA1_5 + c])
            if R1_5[ia * nA1_5 + c] == 1:
                cnt_cls["R1"] += 1
                rows_r1_all.append((ia, c, q, t0v))
            if cl == 3:
                rows_b2_all.append((ia, c, q, t0v))

    nr_r1 = len(rows_r1_all)
    nr_b2 = len(rows_b2_all)
    tot_cop = sum(cnt_cls[k] for k in (1, 2, 3, 4))
    print(f"\n  [2B] m = 5 Pair Census (243 monic A_2 x 729 A_1): Total coprime = {tot_cop:,} "
          f"(Piece A = {cnt_cls[1]:,}, R=1 = {nr_r1:,} [{100*nr_r1/tot_cop:.2f}%], "
          f"Piece B1 = {cnt_cls[2]:,}, Piece B2 = {nr_b2:,} [{100*nr_b2/tot_cop:.2f}%], Smooth = {cnt_cls[4]:,})")

    y_pos5, ym_a2_pos5, n_pairs5 = build_y_pos_and_ym(m5)

    # Benchmark 20 rows first, then run ALL 11,070 rows of R=1
    t_r1_gen0 = time.perf_counter()
    ra2_r1 = (ctypes.c_int32 * nr_r1)(*(r[0] for r in rows_r1_all))
    rc_r1 = (ctypes.c_int32 * nr_r1)(*(r[1] for r in rows_r1_all))
    rq_r1 = (ctypes.c_int32 * nr_r1)(*(r[2] for r in rows_r1_all))
    rt0_r1 = (ctypes.c_int32 * nr_r1)(*(r[3] for r in rows_r1_all))
    kl16_r1 = (ctypes.c_int16 * (nr_r1 * (n_pairs5 + 1)))()
    mom_r1 = (ctypes.c_double * 3)()
    err_r1 = (ctypes.c_int32 * 4)()

    print(f"  [2B] Generating ALL {nr_r1:,} rows of m = 5 R=1 (deg P = 16, AVX-512 bitplane 20-thread engine)...")
    rc_gen_r1 = lib.exp34_m5_R1_generate_half(
        nr_r1, ra2_r1, rc_r1, rq_r1, rt0_r1, y_pos5, ym_a2_pos5, 20, kl16_r1, mom_r1, err_r1
    )
    dt_r1_gen = time.perf_counter() - t_r1_gen0
    assert rc_gen_r1 == 0 and list(err_r1) == [0, 0, 0, 0], f"m=5 R=1 errors: {list(err_r1)}"
    print(f"    -> ALL {nr_r1:,} R=1 rows generated & cross-checked in {dt_r1_gen:.2f}s "
          f"({1000.0*dt_r1_gen/nr_r1:.2f}ms/row, 0 mismatches vs Part 1 T_avg[0,A1], 0 Weil/FFT errors)!")

    # Compute exact K_row = M M^T (11,070 x 11,070 = 980 MB) + Tr1, Tr2, Tr3, 160-step Lanczos
    t_k_r1 = time.perf_counter()
    K_r1 = (ctypes.c_double * (nr_r1 * nr_r1))()
    lib.exp34_build_K_row(m5, nr_r1, ra2_r1, rq_r1, ym_a2_pos5, 0, kl16_r1, None, K_r1)
    dt_k_r1 = time.perf_counter() - t_k_r1

    st_r1 = (ctypes.c_double * 6)()
    t_an_r1 = time.perf_counter()
    lib.exp34_analyze_sym_gram(K_r1, nr_r1, 160, 1, st_r1)
    dt_an_r1 = time.perf_counter() - t_an_r1
    tr1_r1, tr2_r1, tr3_r1, lam1_r1, lam2_r1, res1_r1 = [float(st_r1[i]) for i in range(6)]
    assert res1_r1 < 1e-9, f"m=5 R=1 Lanczos residual too high: {res1_r1}"
    assert abs(tr1_r1 - mom_r1[0]) <= 1e-5 * tr1_r1, (tr1_r1, mom_r1[0])

    op_r1 = math.sqrt(max(0.0, lam1_r1))
    sig2_r1 = mom_r1[0] / (nr_r1 * ny5)
    m4_r1 = mom_r1[1] / (nr_r1 * ny5)
    m6_r1 = mom_r1[2] / (nr_r1 * ny5)
    mp_r1 = math.sqrt(sig2_r1) * (math.sqrt(nr_r1) + math.sqrt(ny5))
    tr2_mp_r1 = mp_tr2(sig2_r1, m4_r1, nr_r1, ny5)
    tr3_mp_r1 = mp_tr3(sig2_r1, m4_r1, m6_r1, nr_r1, ny5)
    b3m_5 = 3.0 ** 15
    cs_op_r1 = math.sqrt(nr_r1 / (3.0 ** 10)) * op_r1 / b3m_5
    sum_r1 = sum(r[3] for r in rows_r1_all)
    slope45_r1_op = math.log(op_r1 / chk_m_r1[4]["op"], 3)
    slope45_r1_tr3 = math.log((tr3_r1 ** (1.0 / 6.0)) / chk_m_r1[4]["tr3_root6"], 3)

    print(f"    -> R=1 K_row ({nr_r1}x{nr_r1}) built in {dt_k_r1:.2f}s, Tr3+Lanczos in {dt_an_r1:.2f}s (res1={res1_r1:.2e}):")
    print(f"       ALL-ROWS m=5 R=1 ({nr_r1}x{ny5}): sum={sum_r1}, ||M||_op={op_r1:.2f}, op/MP={op_r1/mp_r1:.4f}, "
          f"gap12={lam1_r1/lam2_r1:.4f}, Tr2/MP={tr2_r1/tr2_mp_r1:.4f}, Tr3/MP={tr3_r1/tr3_mp_r1:.4f}, "
          f"(Tr3)^1/6={tr3_r1**(1/6):.2f}, CS_op/3^3m={cs_op_r1:.4f}")
    print(f"       R=1 m=4->5 Slopes: ||M||_op slope={slope45_r1_op:.4f} (MP=2.5000), (Tr3)^1/6 slope={slope45_r1_tr3:.4f} (17/6=2.8333)")

    # Free all R=1 large buffers before Piece B2!
    del K_r1, kl16_r1, ra2_r1, rc_r1, rq_r1, rt0_r1

    # 2C. Piece B2 (P_1 P_2 R) at m = 5 (ALL 21,192 rows streaming Lanczos + large contiguous A2-slice K_row)
    print(f"\n  [2C] m = 5 Piece B2 (P_1 P_2 R): Generating ALL {nr_b2:,} rows (dmax <= 10) & 1-Step Lanczos Benchmark...")
    lib.exp34_prepare_ym_cache(m5)
    t_b2_gen0 = time.perf_counter()
    ra2_b2 = (ctypes.c_int32 * nr_b2)(*(r[0] for r in rows_b2_all))
    rc_b2 = (ctypes.c_int32 * nr_b2)(*(r[1] for r in rows_b2_all))
    rq_b2 = (ctypes.c_int32 * nr_b2)(*(r[2] for r in rows_b2_all))
    rt0_b2 = (ctypes.c_int32 * nr_b2)(*(r[3] for r in rows_b2_all))
    kl32_b2 = (ctypes.c_int32 * (nr_b2 * (n_pairs5 + 1)))()
    mom_b2 = (ctypes.c_double * 3)()
    err_b2 = (ctypes.c_int32 * 4)()

    rc_gen_b2 = lib.exp34_generate_any_half(
        m5, nr_b2, ra2_b2, rc_b2, rq_b2, rt0_b2, y_pos5, ym_a2_pos5, None, 1, None, kl32_b2, mom_b2, err_b2
    )
    dt_b2_gen = time.perf_counter() - t_b2_gen0
    assert rc_gen_b2 == 0 and err_b2[0] == 0 and err_b2[1] == 0 and err_b2[2] == 0, list(err_b2)
    print(f"    -> ALL {nr_b2:,} Piece B2 rows generated & cross-checked in {dt_b2_gen:.2f}s "
          f"(0 mismatches vs Part 1 T_avg[0,A1], max|Kl|={err_b2[3]})!")

    # Benchmark 1 Lanczos step first on ALL 21,192 rows!
    st_b2_bench = (ctypes.c_double * 4)()
    lib.exp34_streaming_lanczos_kl_half(m5, nr_b2, ra2_b2, rq_b2, ym_a2_pos5, 1, None, kl32_b2, 1, st_b2_bench)
    step1_ms = float(st_b2_bench[3])
    est_160_s = 0.160 * step1_ms
    print(f"    -> 1-step streaming Lanczos benchmark on ALL {nr_b2:,}x{ny5} Piece B2: {step1_ms:.2f}ms/step (est. 160 steps = {est_160_s:.1f}s)")

    # Run full 160-step streaming Lanczos on ALL 21,192 rows of Piece B2!
    t_b2_lan = time.perf_counter()
    st_b2_all = (ctypes.c_double * 4)()
    lib.exp34_streaming_lanczos_kl_half(m5, nr_b2, ra2_b2, rq_b2, ym_a2_pos5, 1, None, kl32_b2, 160, st_b2_all)
    dt_b2_lan = time.perf_counter() - t_b2_lan
    lam1_b2, lam2_b2, res1_b2 = float(st_b2_all[0]), float(st_b2_all[1]), float(st_b2_all[2])
    assert res1_b2 < 1e-9, f"Piece B2 Lanczos residual too high: {res1_b2}"

    op_b2 = math.sqrt(max(0.0, lam1_b2))
    sig2_b2 = mom_b2[0] / (nr_b2 * ny5)
    mp_b2 = math.sqrt(sig2_b2) * (math.sqrt(nr_b2) + math.sqrt(ny5))
    cs_op_b2 = math.sqrt(nr_b2 / (3.0 ** 10)) * op_b2 / b3m_5
    sum_b2 = sum(r[3] for r in rows_b2_all)
    slope45_b2_op = math.log(op_b2 / chk_m_b2[4]["op"], 3)
    print(f"    -> ALL-ROWS m=5 Piece B2 ({nr_b2}x{ny5}) 160-step Lanczos in {dt_b2_lan:.2f}s (res1={res1_b2:.2e}):")
    print(f"       sum={sum_b2}, ||M||_op={op_b2:.2f}, op/MP={op_b2/mp_b2:.4f}, gap12={lam1_b2/lam2_b2:.4f}, "
          f"CS_op/3^3m={cs_op_b2:.4f}, m=4->5 slope={slope45_b2_op:.4f}")

    # Also compute exact K_slice = M_slice M_slice^T on contiguous A_2-slice (first 81 A_2s ~ 7,000 rows) for Tr2/MP & Tr3/MP
    slice_a2_lim = 81
    nr_b2_sl = sum(1 for r in rows_b2_all if r[0] < slice_a2_lim)
    t_b2_sl = time.perf_counter()
    kl32_sl = (ctypes.c_int32 * (nr_b2_sl * (n_pairs5 + 1)))()
    ctypes.memmove(kl32_sl, kl32_b2, ctypes.sizeof(kl32_sl))
    del kl32_b2  # free 2.50 GB before allocating K_slice!
    K_b2_sl = (ctypes.c_double * (nr_b2_sl * nr_b2_sl))()
    lib.exp34_build_K_row(m5, nr_b2_sl, ra2_b2, rq_b2, ym_a2_pos5, 1, None, kl32_sl, K_b2_sl)
    st_b2_sl = (ctypes.c_double * 6)()
    lib.exp34_analyze_sym_gram(K_b2_sl, nr_b2_sl, 160, 1, st_b2_sl)
    tr1_sl, tr2_sl, tr3_sl, lam1_sl, lam2_sl, res1_sl = [float(st_b2_sl[i]) for i in range(6)]
    assert res1_sl < 1e-9

    # Slice moments
    m2_sl = m4_sl = m6_sl = 0.0
    stride_p = n_pairs5 + 1
    for rid in range(nr_b2_sl):
        base = rid * stride_p
        kv0 = float(kl32_sl[base])
        kv0_2 = kv0 * kv0
        m2_sl += kv0_2
        m4_sl += kv0_2 * kv0_2
        m6_sl += kv0_2 * kv0_2 * kv0_2
        for pi in range(n_pairs5):
            kv = float(kl32_sl[base + 1 + pi])
            kv2 = kv * kv
            m2_sl += 2.0 * kv2
            m4_sl += 2.0 * kv2 * kv2
            m6_sl += 2.0 * kv2 * kv2 * kv2
    assert abs(tr1_sl - m2_sl) <= 1e-5 * tr1_sl
    op_sl = math.sqrt(max(0.0, lam1_sl))
    sig2_sl = m2_sl / (nr_b2_sl * ny5)
    m4v_sl = m4_sl / (nr_b2_sl * ny5)
    m6v_sl = m6_sl / (nr_b2_sl * ny5)
    mp_sl = math.sqrt(sig2_sl) * (math.sqrt(nr_b2_sl) + math.sqrt(ny5))
    tr2_mp_sl = mp_tr2(sig2_sl, m4v_sl, nr_b2_sl, ny5)
    tr3_mp_sl = mp_tr3(sig2_sl, m4v_sl, m6v_sl, nr_b2_sl, ny5)
    dt_b2_sl = time.perf_counter() - t_b2_sl
    print(f"    -> Contiguous A_2-Slice Piece B2 (A_2 in [0..{slice_a2_lim-1}], {nr_b2_sl}x{ny5}) K_row in {dt_b2_sl:.2f}s:")
    print(f"       ||M_sl||_op={op_sl:.2f}, op/MP={op_sl/mp_sl:.4f}, gap12={lam1_sl/lam2_sl:.4f}, "
          f"Tr2/MP={tr2_sl/tr2_mp_sl:.4f}, Tr3/MP={tr3_sl/tr3_mp_sl:.4f}, (Tr3)^1/6={tr3_sl**(1/6):.2f}")
    del K_b2_sl, kl32_sl


# ---------------------------------------------------------------------------
# Section 5: Main & CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="exp34: 32-core m=1..5 I_off anatomy & full m=5 R=1 / Piece B2")
    parser.add_argument("--self-test", action="store_true", help="Fast verification of Part 1, m=1..4, and 20-row m=5 R=1")
    args = parser.parse_args()

    t_all = time.perf_counter()
    tmp_dir = Path(tempfile.mkdtemp(prefix="exp34_build_"))
    lib = None
    cpp_path = tmp_dir / "exp34_accel.cpp"
    ext = ".dll" if os.name == "nt" else ".so"
    so_path = tmp_dir / f"exp34_accel{ext}"
    try:
        lib, cpp_path, so_path = compile_cpp_lib(tmp_dir)
        n_pr = lib.exp34_init(14)
        print(f"exp34 C++/OpenMP/AVX-512 engine ready (primes_le8={n_pr}, threads_max={os.cpu_count()})")
        _, t5_row0_saved = run_part1_anatomy(lib)
        run_part2_r1_and_b2(lib, t5_row0_saved, self_test=args.self_test)
        print(f"\n[DONE] exp34 finished cleanly in {time.perf_counter() - t_all:.2f}s (0 mismatches).")
    finally:
        unload_cpp_lib(lib, cpp_path, so_path)
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
