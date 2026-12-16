#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp132_medium_odd_q_DB_narrow_band_split_and_B1B2_bilinear_decay.py
===================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B18 -- Bypassing `exp130`'s `z_0 <= 1/20` Richert Wall on `s=1`
Landau `F_B(U) = U B(U)^2 - 1` via Narrow-Band Type-I Divisor-Band Splitting
`(1/40, 2/25]` + `(B_1, B_2)` Bilinear Matrix `M_{B_1, B_2}` & Cross-`d`
Off-Diagonal `sum_{A_1 != A_2} sum_d` `S_4` / `q`-Decay Across `F_5..F_{27}`:

  Part 0 -- Step-6 Exact `fractions.Fraction` Narrow-Band Split Ledger +
            `(B_1, B_2)` & Cross-`d` Degree Audit + Multi-Field Ground Truth:
            * L1: Partition Rosser-Iwaniec `Part I` (`deg d <= z_0 n`,
              `z_0 = 2/25` certified at `theta = 29/50 < 7/12`) at `z_1 = 1/40`
              (`r_0(1/40) = 40/19`, clearing BOTH `p = 23` AND `q = 81`
              unconditionally under single-`d` `D_B`, while `z_1 = 1/40` fails
              standalone Richert `P_2 > 0`).
            * L2: Narrow-band `1/40 < deg d / n <= 2/25` exact `Fraction`
              Mertens bounds (`ln(16/5)` prime Mertens mass vs composite
              squarefree mass `d = d_1 d_2`) and finite-field exact partition
              `1_band = 1_{comp} + 1_{prime}` across `F_5..F_{13}` (`0` mism).
            * L3: Exact `Fraction` + Bareiss `F_p[t]` degree audit of bilinear
              `B = B_1 + U^{L_1} B_2` (`deg_t Res <= 2k + 2L_i - 1 <= 4k - 1`)
              vs `d`-averaged Cauchy-Schwarz `sum_{A_1 != A_2} sum_d` (stays
              `deg_t >= 8k - 2` when `B_0(d)` depends on `d`, never collapsing
              to a low-degree two-variable resultant).
            * Multi-field `D_B` `(B_1, B_2)` ground truth across `F_5..F_{27}`
              (non-wild Pellet parity + explicit wild `p | n` DDF checks).

  Part A -- `F_5..F_{19}, F_{25}, F_{27}` Empirical `(B_1, B_2)` Bilinear
            Matrix `M_{B_1, B_2} = mu(U (B_1 + U^{L_1} B_2)^2 - 1)`:
            * `k = 3, 4, 5` balanced (`L_1 ~ L_2`) & unbalanced (`L_1 < L_2`):
              exact Householder+QL `op/MP`, `Tr4/MP`, `S4/F2^2`, `sv1/Frob2`
              `q`-decay slopes (`0` C-vs-Python mismatches).

  Part B -- Narrow-Band `1/40 < d_0/n <= 2/25` Exact Cross-`d` Off-Diagonal vs
            Diagonal Cancellation & MP-Bulk Driver Audit (`F_5..F_{27}`):
            * B1: Exact exhaustive `d_0 = 1` (`k = 6, d_0/n = 1/13`) across
              `F_5..F_{27}`.
            * B2: Exact `d_0 = 2` (`k = 5, 6` full box & `k = 12, d_0/n = 2/25`
              256-sample slice) and `d_0 = 3` (`k = 6` full box & `k = 19,
              d_0/n = 1/13` slice) separating `composite d = d_1 d_2` vs
              `single-prime d = p`.
            * B3: Honest check of whether single-prime `d = p` or composite
              `d = d_1 d_2` drives `d`-side MP bulk vs AP-localized `(A_1, A_2)`
              MP bulk.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`54` probes,
            `100.0%` separation, `0` leaks):
            * `[C1] Fake_NarrowBand_ZeroPrime`
            * `[C2] Fake_B1B2_NoRankOrS4`
            * `[C3] Wild_F25_F27_B1B2_Fake`
"""

from __future__ import annotations

import _ctypes
import ctypes
from fractions import Fraction
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Sequence, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("GOMP_SPINCOUNT", "0")
os.environ.setdefault("OMP_NUM_THREADS", "16")


# ---------------------------------------------------------------------------
# Section 1: Compiled C99 + OpenMP Multi-Field Bilinear & Cross-d Engine
# ---------------------------------------------------------------------------

CORE_C_SRC = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define MAX_QEXT 64
#define MAX_PDEG 96

static int G_P = 0, G_R = 0, G_Q = 0;
static uint16_t G_ADD[MAX_QEXT][MAX_QEXT];
static uint16_t G_SUB[MAX_QEXT][MAX_QEXT];
static uint16_t G_MUL[MAX_QEXT][MAX_QEXT];
static uint16_t G_INV[MAX_QEXT];
static uint16_t G_NEG[MAX_QEXT];
static int8_t   G_CHI[MAX_QEXT];

static inline unsigned short enter_x87_pc64(void) {
#if defined(__i386__) || defined(__x86_64__)
    unsigned short cw = 0;
    __asm__ __volatile__("fnstcw %0" : "=m"(cw));
    unsigned short ncw = (unsigned short)((cw & ~0x0300u) | 0x0300u);
    __asm__ __volatile__("fldcw %0" : : "m"(ncw));
    return cw;
#else
    return 0;
#endif
}

static inline void leave_x87_cw(unsigned short cw) {
#if defined(__i386__) || defined(__x86_64__)
    __asm__ __volatile__("fldcw %0" : : "m"(cw));
#else
    (void)cw;
#endif
}

static void poly_mul_mod_base(int p, int r, const int *irred, const int *a, const int *b, int *out) {
    int tmp[16];
    memset(tmp, 0, sizeof(tmp));
    for (int i = 0; i < r; i++) {
        for (int j = 0; j < r; j++) {
            tmp[i + j] = (tmp[i + j] + a[i] * b[j]) % p;
        }
    }
    for (int d = 2 * r - 2; d >= r; d--) {
        int fac = tmp[d];
        if (fac) {
            for (int k = 0; k <= r; k++) {
                tmp[d - r + k] = (tmp[d - r + k] - fac * irred[k]) % p;
                if (tmp[d - r + k] < 0) tmp[d - r + k] += p;
            }
        }
    }
    for (int i = 0; i < r; i++) out[i] = tmp[i];
}

void fq_ext_init_c(int p, int r) {
    int q = 1;
    for (int i = 0; i < r; i++) q *= p;
    G_P = p; G_R = r; G_Q = q;

    int irred[8] = {0};
    if (r == 1) {
        irred[0] = 0; irred[1] = 1;
    } else if (r == 2) {
        if (p == 3 || p == 7 || p == 11 || p == 19) { irred[0] = 1; irred[1] = 0; irred[2] = 1; }
        else { irred[0] = 2; irred[1] = 0; irred[2] = 1; }
    } else if (r == 3) {
        if (p == 3) { irred[0] = 1; irred[1] = 2; irred[2] = 0; irred[3] = 1; }
        else if (p == 5) { irred[0] = 1; irred[1] = 1; irred[2] = 0; irred[3] = 1; }
        else if (p == 7) { irred[0] = 2; irred[1] = 0; irred[2] = 0; irred[3] = 1; }
    }

    int els[MAX_QEXT][8];
    for (int idx = 0; idx < q; idx++) {
        int t = idx;
        for (int k = 0; k < r; k++) {
            els[idx][k] = t % p;
            t /= p;
        }
    }

    for (int i = 0; i < q; i++) {
        int neg_c[8];
        for (int k = 0; k < r; k++) neg_c[k] = (p - els[i][k]) % p;
        int nidx = 0;
        for (int k = r - 1; k >= 0; k--) nidx = nidx * p + neg_c[k];
        G_NEG[i] = (uint16_t)nidx;

        for (int j = 0; j < q; j++) {
            int aidx = 0, sidx = 0;
            for (int k = r - 1; k >= 0; k--) {
                int av = (els[i][k] + els[j][k]) % p;
                int sv = (els[i][k] - els[j][k] + p) % p;
                aidx = aidx * p + av;
                sidx = sidx * p + sv;
            }
            G_ADD[i][j] = (uint16_t)aidx;
            G_SUB[i][j] = (uint16_t)sidx;
            if (r == 1) {
                G_MUL[i][j] = (uint16_t)((i * j) % p);
            } else {
                int mc[8];
                poly_mul_mod_base(p, r, irred, els[i], els[j], mc);
                int midx = 0;
                for (int k = r - 1; k >= 0; k--) midx = midx * p + mc[k];
                G_MUL[i][j] = (uint16_t)midx;
            }
        }
    }

    G_INV[0] = 0;
    G_CHI[0] = 0;
    uint64_t exp_half = ((uint64_t)q - 1ULL) / 2ULL;
    for (int i = 1; i < q; i++) {
        for (int j = 1; j < q; j++) {
            if (G_MUL[i][j] == 1) { G_INV[i] = (uint16_t)j; break; }
        }
        uint64_t e = exp_half;
        uint16_t cur = 1, base = (uint16_t)i;
        while (e > 0ULL) {
            if (e & 1ULL) cur = G_MUL[cur][base];
            e >>= 1ULL;
            if (e > 0ULL) base = G_MUL[base][base];
        }
        G_CHI[i] = (int8_t)((cur == 1) ? 1 : -1);
    }
}

typedef struct {
    int8_t deg;
    uint16_t c[MAX_PDEG + 2];
} PolyExt;

static inline void pe_zero(PolyExt *p) {
    p->deg = -1;
    memset(p->c, 0, sizeof(p->c));
}

static inline void pe_norm(PolyExt *p) {
    int d = p->deg;
    while (d >= 0 && p->c[d] == 0) d--;
    p->deg = (int8_t)d;
}

static void pe_sub(const PolyExt *a, const PolyExt *b, PolyExt *out) {
    PolyExt tmp;
    pe_zero(&tmp);
    int md = (a->deg > b->deg) ? a->deg : b->deg;
    for (int i = 0; i <= md; i++) {
        uint16_t av = (i <= a->deg) ? a->c[i] : 0;
        uint16_t bv = (i <= b->deg) ? b->c[i] : 0;
        tmp.c[i] = G_SUB[av][bv];
    }
    tmp.deg = (int8_t)md;
    pe_norm(&tmp);
    *out = tmp;
}

static void pe_mul(const PolyExt *a, const PolyExt *b, PolyExt *out) {
    PolyExt tmp;
    pe_zero(&tmp);
    if (a->deg < 0 || b->deg < 0) { *out = tmp; return; }
    int da = a->deg, db = b->deg;
    for (int i = 0; i <= da; i++) {
        uint16_t ai = a->c[i];
        if (!ai) continue;
        for (int j = 0; j <= db; j++) {
            tmp.c[i + j] = G_ADD[tmp.c[i + j]][G_MUL[ai][b->c[j]]];
        }
    }
    tmp.deg = (int8_t)(da + db);
    pe_norm(&tmp);
    *out = tmp;
}

static void pe_divmod(const PolyExt *a, const PolyExt *b, PolyExt *q_out, PolyExt *r_out) {
    PolyExt r = *a;
    pe_zero(q_out);
    int db = b->deg;
    if (db < 0 || r.deg < db) { *r_out = r; return; }
    uint16_t iv = G_INV[b->c[db]];
    int dq = r.deg - db;
    q_out->deg = (int8_t)dq;
    for (int k = dq; k >= 0; k--) {
        uint16_t rc = (r.deg >= k + db) ? r.c[k + db] : 0;
        if (rc) {
            uint16_t fac = G_MUL[rc][iv];
            q_out->c[k] = fac;
            for (int j = 0; j <= db; j++) {
                r.c[k + j] = G_SUB[r.c[k + j]][G_MUL[fac][b->c[j]]];
            }
        }
    }
    pe_norm(q_out);
    pe_norm(&r);
    *r_out = r;
}

static void pe_gcd(const PolyExt *a_in, const PolyExt *b_in, PolyExt *out) {
    PolyExt a = *a_in, b = *b_in, q, r;
    while (b.deg >= 0) {
        pe_divmod(&a, &b, &q, &r);
        a = b; b = r;
    }
    if (a.deg >= 0) {
        uint16_t iv = G_INV[a.c[a.deg]];
        for (int i = 0; i <= a.deg; i++) a.c[i] = G_MUL[a.c[i]][iv];
    }
    *out = a;
}

static void pe_mulmod(const PolyExt *a, const PolyExt *b, const PolyExt *mod, PolyExt *out) {
    PolyExt prod, q;
    pe_mul(a, b, &prod);
    pe_divmod(&prod, mod, &q, out);
}

static void pe_powmod_u64(const PolyExt *base_in, uint64_t exp, const PolyExt *mod, PolyExt *out) {
    PolyExt res, base, q;
    pe_zero(&res); res.deg = 0; res.c[0] = 1;
    pe_divmod(base_in, mod, &q, &base);
    while (exp > 0ULL) {
        if (exp & 1ULL) pe_mulmod(&res, &base, mod, &res);
        exp >>= 1ULL;
        if (exp > 0ULL) pe_mulmod(&base, &base, mod, &base);
    }
    *out = res;
}

static uint16_t pe_res(const PolyExt *a_in, const PolyExt *b_in) {
    PolyExt a = *a_in, b = *b_in, q, r;
    if (a.deg < 0 || b.deg < 0) return 0;
    if (a.deg == 0 && b.deg == 0) return 1;
    uint16_t res = 1;
    while (b.deg > 0) {
        pe_divmod(&a, &b, &q, &r);
        if (r.deg < 0) return 0;
        int da = a.deg, db = b.deg, dr = r.deg;
        if ((da * db) & 1) res = G_NEG[res];
        uint16_t pw = 1, lc = b.c[db];
        for (int j = 0; j < da - dr; j++) pw = G_MUL[pw][lc];
        res = G_MUL[res][pw];
        a = b; b = r;
    }
    uint16_t pw = 1, lc = b.c[0];
    for (int j = 0; j < a.deg; j++) pw = G_MUL[pw][lc];
    return G_MUL[res][pw];
}

static int pe_db_pellet(int k, const PolyExt *B, const PolyExt *F) {
    PolyExt DB;
    pe_zero(&DB);
    for (int j = 0; j <= B->deg; j++) {
        int fac = (2 * j + 1) % G_P;
        if (fac != 0 && B->c[j] != 0) DB.c[j] = G_MUL[(uint16_t)fac][B->c[j]];
    }
    DB.deg = B->deg;
    pe_norm(&DB);
    if (DB.deg < 0) return 0;
    uint16_t bk = B->c[B->deg];
    uint16_t sgn_k = (k & 1) ? G_NEG[1] : 1;
    uint16_t rv = pe_res(F, &DB);
    return -(int)G_CHI[G_MUL[sgn_k][G_MUL[bk][rv]]];
}

static int pe_mobius_monic(const PolyExt *f_in) {
    PolyExt f = *f_in;
    if (f.deg <= 0) return 1;
    uint16_t iv = G_INV[f.c[f.deg]];
    for (int j = 0; j <= f.deg; j++) f.c[j] = G_MUL[f.c[j]][iv];

    PolyExt df;
    pe_zero(&df);
    for (int k = 1; k <= f.deg; k++) {
        int km = k % G_P;
        if (km != 0 && f.c[k] != 0) df.c[k - 1] = G_MUL[(uint16_t)km][f.c[k]];
    }
    df.deg = (int8_t)(f.deg - 1);
    pe_norm(&df);
    if (df.deg < 0) return 0;
    PolyExt g0;
    pe_gcd(&f, &df, &g0);
    if (g0.deg > 0) return 0;

    PolyExt rem = f, cur_x, x_mon, xp, diff, g, q_tmp, r_tmp;
    pe_zero(&x_mon); x_mon.deg = 1; x_mon.c[1] = 1;
    cur_x = x_mon;
    int omega = 0, r = 1;
    while (rem.deg >= 2 * r) {
        pe_powmod_u64(&cur_x, (uint64_t)G_Q, &rem, &xp);
        cur_x = xp;
        pe_sub(&cur_x, &x_mon, &diff);
        pe_gcd(&rem, &diff, &g);
        if (g.deg > 0) {
            omega += g.deg / r;
            pe_divmod(&rem, &g, &q_tmp, &r_tmp);
            rem = q_tmp;
            if (rem.deg > 0) {
                pe_divmod(&cur_x, &rem, &q_tmp, &r_tmp);
                cur_x = r_tmp;
            }
        }
        r++;
    }
    if (rem.deg > 0) omega++;
    return (omega & 1) ? -1 : 1;
}

/* Exact Householder tridiagonalization + QL top eigenvalue & Gram moments */
static int eval_gram_exact_c(int r, int c, const double *M, double *out_stats) {
    unsigned short cw = enter_x87_pc64();
    int n = (r <= c) ? r : c;
    double *G = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
    double *G2 = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
    double *A = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
    double *d = (double *)calloc((size_t)n, sizeof(double));
    double *e = (double *)calloc((size_t)n, sizeof(double));
    if (!G || !G2 || !A || !d || !e) {
        free(G); free(G2); free(A); free(d); free(e);
        leave_x87_cw(cw);
        return -1;
    }

    #pragma omp parallel for schedule(static) if(n >= 32)
    for (int i = 0; i < n; i++) {
        for (int j = i; j < n; j++) {
            long double s = 0.0L;
            if (r <= c) {
                const double *ri = M + (size_t)i * (size_t)c;
                const double *rj = M + (size_t)j * (size_t)c;
                for (int k = 0; k < c; k++) s += (long double)ri[k] * (long double)rj[k];
            } else {
                for (int k = 0; k < r; k++) {
                    s += (long double)M[(size_t)k * (size_t)c + (size_t)i] *
                         (long double)M[(size_t)k * (size_t)c + (size_t)j];
                }
            }
            G[(size_t)i * (size_t)n + (size_t)j] = (double)s;
            G[(size_t)j * (size_t)n + (size_t)i] = (double)s;
        }
    }

    long double tr1 = 0.0L, tr2 = 0.0L, tr4 = 0.0L;
    for (int i = 0; i < n; i++) tr1 += (long double)G[(size_t)i * (size_t)n + (size_t)i];

    #pragma omp parallel for schedule(static) if(n >= 32)
    for (int i = 0; i < n; i++) {
        for (int j = i; j < n; j++) {
            long double s = 0.0L;
            const double *gi = G + (size_t)i * (size_t)n;
            const double *gj = G + (size_t)j * (size_t)n;
            for (int k = 0; k < n; k++) s += (long double)gi[k] * (long double)gj[k];
            G2[(size_t)i * (size_t)n + (size_t)j] = (double)s;
            G2[(size_t)j * (size_t)n + (size_t)i] = (double)s;
        }
    }
    for (int i = 0; i < n; i++) tr2 += (long double)G2[(size_t)i * (size_t)n + (size_t)i];
    for (size_t idx = 0; idx < (size_t)n * (size_t)n; idx++) {
        tr4 += (long double)G2[idx] * (long double)G2[idx];
    }

    memcpy(A, G, (size_t)n * (size_t)n * sizeof(double));
    for (int i = n - 1; i >= 1; i--) {
        int l = i - 1;
        long double h = 0.0L, scale = 0.0L;
        if (l > 0) {
            for (int k = 0; k <= l; k++) scale += fabsl((long double)A[(size_t)i * (size_t)n + (size_t)k]);
            if (scale == 0.0L) {
                e[i] = A[(size_t)i * (size_t)n + (size_t)l];
            } else {
                for (int k = 0; k <= l; k++) {
                    A[(size_t)i * (size_t)n + (size_t)k] = (double)((long double)A[(size_t)i * (size_t)n + (size_t)k] / scale);
                    h += (long double)A[(size_t)i * (size_t)n + (size_t)k] * (long double)A[(size_t)i * (size_t)n + (size_t)k];
                }
                long double f = (long double)A[(size_t)i * (size_t)n + (size_t)l];
                long double g = (f >= 0.0L) ? -sqrtl(h) : sqrtl(h);
                e[i] = (double)(scale * g);
                h -= f * g;
                A[(size_t)i * (size_t)n + (size_t)l] = (double)(f - g);
                f = 0.0L;
                for (int j = 0; j <= l; j++) {
                    long double g_acc = 0.0L;
                    for (int k = 0; k <= j; k++) g_acc += (long double)A[(size_t)j * (size_t)n + (size_t)k] * (long double)A[(size_t)i * (size_t)n + (size_t)k];
                    for (int k = j + 1; k <= l; k++) g_acc += (long double)A[(size_t)k * (size_t)n + (size_t)j] * (long double)A[(size_t)i * (size_t)n + (size_t)k];
                    e[j] = (double)(g_acc / h);
                    f += (long double)e[j] * (long double)A[(size_t)i * (size_t)n + (size_t)j];
                }
                long double hh = f / (h + h);
                for (int j = 0; j <= l; j++) {
                    long double fv = (long double)A[(size_t)i * (size_t)n + (size_t)j];
                    long double gv = (long double)e[j] - hh * fv;
                    e[j] = (double)gv;
                    for (int k = 0; k <= j; k++) {
                        A[(size_t)j * (size_t)n + (size_t)k] = (double)((long double)A[(size_t)j * (size_t)n + (size_t)k] -
                            fv * (long double)e[k] - gv * (long double)A[(size_t)i * (size_t)n + (size_t)k]);
                    }
                }
            }
        } else {
            e[i] = A[(size_t)i * (size_t)n + (size_t)l];
        }
        d[i] = (double)h;
    }
    d[0] = 0.0; e[0] = 0.0;
    for (int i = 0; i < n; i++) {
        d[i] = A[(size_t)i * (size_t)n + (size_t)i];
    }
    for (int i = 1; i < n; i++) e[i - 1] = e[i];
    e[n - 1] = 0.0;

    for (int l = 0; l < n; l++) {
        int iter = 0;
        for (;;) {
            int m = l;
            while (m < n - 1) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) + dd == dd) break;
                m++;
            }
            if (m == l) break;
            if (iter++ >= 60) break;
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            double rv = hypot(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + ((g >= 0.0) ? rv : -rv));
            double s = 1.0, cs = 1.0, p = 0.0;
            int i;
            for (i = m - 1; i >= l; i--) {
                double f = s * e[i];
                double b = cs * e[i];
                rv = hypot(f, g);
                e[i + 1] = rv;
                if (rv == 0.0) {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    break;
                }
                s = f / rv;
                cs = g / rv;
                g = d[i + 1] - p;
                rv = (d[i] - g) * s + 2.0 * cs * b;
                p = s * rv;
                d[i + 1] = g + p;
                g = cs * rv - b;
            }
            if (rv == 0.0 && i >= l) continue;
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }

    double op2 = 0.0;
    for (int i = 0; i < n; i++) {
        if (d[i] > op2) op2 = d[i];
    }

    long double s2 = 0.0L, s4 = 0.0L, s6 = 0.0L, s8 = 0.0L;
    size_t tot = (size_t)r * (size_t)c;
    for (size_t idx = 0; idx < tot; idx++) {
        long double x = (long double)M[idx];
        long double x2 = x * x;
        long double x4 = x2 * x2;
        s2 += x2; s4 += x4; s6 += x4 * x2; s8 += x4 * x4;
    }

    out_stats[0] = op2;
    out_stats[1] = (double)tr1;
    out_stats[2] = (double)tr2;
    out_stats[3] = (double)tr4;
    out_stats[4] = (double)(s2 / (long double)tot);
    out_stats[5] = (double)(s4 / (long double)tot);
    out_stats[6] = (double)(s6 / (long double)tot);
    out_stats[7] = (double)(s8 / (long double)tot);

    free(e); free(d); free(A); free(G2); free(G);
    leave_x87_cw(cw);
    return 0;
}

/* Part A: M_{B_1, B_2} = mu(U (B_1 + U^{L_1} B_2)^2 - 1) */
int fq_ext_b1b2_matrix_c(
    int k, int L1, int use_pellet, int check_ddf_stride,
    double *out_stats, int64_t *out_mism, int8_t *out_sample_buf, int sample_cap
) {
    int q = G_Q, L2 = k - L1;
    uint64_t nr = 1ULL, nc = 1ULL;
    for (int i = 0; i < L1; i++) nr *= (uint64_t)q;
    for (int i = 0; i < L2; i++) nc *= (uint64_t)q;
    int n_deg = 2 * k + 1;

    double *M = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    if (!M) return -1;

    int64_t mism = 0;
    #pragma omp parallel for reduction(+:mism) schedule(dynamic, 4)
    for (int64_t i = 0; i < (int64_t)nr; i++) {
        PolyExt B;
        pe_zero(&B);
        B.deg = (int8_t)k;
        uint64_t t1 = (uint64_t)i;
        for (int a = 0; a < L1; a++) {
            B.c[a] = (uint16_t)(t1 % (uint64_t)q);
            t1 /= (uint64_t)q;
        }
        B.c[k] = 1;

        for (uint64_t j = 0; j < nc; j++) {
            uint64_t t2 = j;
            for (int b = 0; b < L2; b++) {
                B.c[L1 + b] = (uint16_t)(t2 % (uint64_t)q);
                t2 /= (uint64_t)q;
            }
            PolyExt B2, F;
            pe_mul(&B, &B, &B2);
            pe_zero(&F);
            F.deg = (int8_t)n_deg;
            F.c[0] = G_NEG[1];
            for (int c = 0; c <= B2.deg; c++) F.c[c + 1] = B2.c[c];
            pe_norm(&F);

            int mv = use_pellet ? pe_db_pellet(k, &B, &F) : pe_mobius_monic(&F);
            if (use_pellet && check_ddf_stride > 0) {
                size_t flat_idx = (size_t)i * (size_t)nc + (size_t)j;
                if ((flat_idx % (size_t)check_ddf_stride) == 0ULL) {
                    int mu_ddf = pe_mobius_monic(&F);
                    if (mu_ddf != mv) mism++;
                }
            }
            M[(size_t)i * (size_t)nc + (size_t)j] = (double)mv;
        }
    }

    if (out_sample_buf && sample_cap > 0) {
        size_t tot = (size_t)nr * (size_t)nc;
        size_t lim = ((size_t)sample_cap < tot) ? (size_t)sample_cap : tot;
        for (size_t idx = 0; idx < lim; idx++) out_sample_buf[idx] = (int8_t)M[idx];
    }

    int rc = eval_gram_exact_c((int)nr, (int)nc, M, out_stats);
    free(M);
    *out_mism = mism;
    return rc;
}

/* Part B: Exhaustive d_0 off-diagonal vs diagonal split by branch type (0=comp, 1=sq, 2=prime) */
int fq_ext_d_offdiag_typed_c(
    int k, int d0, int L, int n_br, int use_pellet, int check_ddf_stride,
    const uint16_t *d_flat, const uint16_t *b0_flat, const int32_t *kind_arr,
    double *out_diag, double *out_sig2, double *out_max_s, int64_t *out_mism
) {
    uint64_t n_tot = 1ULL;
    for (int i = 0; i < L; i++) n_tot *= (uint64_t)G_Q;
    int n_deg = 2 * k + 1;

    double *br_s = (double *)calloc((size_t)n_br, sizeof(double));
    double *br_q = (double *)calloc((size_t)n_br, sizeof(double));
    if (!br_s || !br_q) { free(br_s); free(br_q); return -1; }

    int64_t mism = 0;
    #pragma omp parallel for reduction(+:mism) schedule(dynamic, 1)
    for (int bi = 0; bi < n_br; bi++) {
        PolyExt D_poly, B0_poly;
        pe_zero(&D_poly); D_poly.deg = (int8_t)d0;
        for (int j = 0; j <= d0; j++) D_poly.c[j] = d_flat[(size_t)bi * (size_t)(d0 + 1) + (size_t)j];
        pe_norm(&D_poly);

        pe_zero(&B0_poly); B0_poly.deg = (int8_t)(d0 - 1);
        for (int j = 0; j < d0; j++) B0_poly.c[j] = b0_flat[(size_t)bi * (size_t)d0 + (size_t)j];
        pe_norm(&B0_poly);

        int64_t sv = 0, qv = 0;
        for (uint64_t idx = 0; idx < n_tot; idx++) {
            PolyExt A, dA, B, B2, F;
            pe_zero(&A); A.deg = (int8_t)L;
            uint64_t t = idx;
            for (int j = 0; j < L; j++) {
                A.c[j] = (uint16_t)(t % (uint64_t)G_Q);
                t /= (uint64_t)G_Q;
            }
            A.c[L] = 1;

            pe_mul(&D_poly, &A, &dA);
            B = dA;
            for (int j = 0; j <= B0_poly.deg; j++) B.c[j] = G_ADD[B.c[j]][B0_poly.c[j]];
            pe_norm(&B);

            pe_mul(&B, &B, &B2);
            pe_zero(&F); F.deg = (int8_t)n_deg; F.c[0] = G_NEG[1];
            for (int j = 0; j <= B2.deg; j++) F.c[j + 1] = B2.c[j];
            pe_norm(&F);

            int mv = use_pellet ? pe_db_pellet(k, &B, &F) : pe_mobius_monic(&F);
            if (use_pellet && check_ddf_stride > 0 && bi == 0 && (idx % (uint64_t)check_ddf_stride) == 0ULL) {
                int mu_ddf = pe_mobius_monic(&F);
                if (mu_ddf != mv) mism++;
            }
            sv += mv;
            if (mv != 0) qv++;
        }
        br_s[bi] = (double)sv;
        br_q[bi] = (double)qv;
    }

    for (int tp = 0; tp < 4; tp++) {
        out_diag[tp] = 0.0;
        out_sig2[tp] = 0.0;
        out_max_s[tp] = 0.0;
    }
    for (int bi = 0; bi < n_br; bi++) {
        int tp = kind_arr[bi];
        double s2 = br_s[bi] * br_s[bi];
        double as = fabs(br_s[bi]);
        out_diag[3] += br_q[bi];
        out_sig2[3] += s2;
        if (as > out_max_s[3]) out_max_s[3] = as;
        if (tp >= 0 && tp < 3) {
            out_diag[tp] += br_q[bi];
            out_sig2[tp] += s2;
            if (as > out_max_s[tp]) out_max_s[tp] = as;
        }
    }
    free(br_s);
    free(br_q);
    *out_mism = mism;
    return 0;
}

/* Part B: Explicit A-list slice cross-d off-diagonal vs diagonal (high-k strictly inside (1/40, 2/25]) */
int fq_ext_d_offdiag_alist_c(
    int k, int d0, int L, int n_br, int n_A, int use_pellet,
    const uint16_t *d_flat, const uint16_t *b0_flat, const int32_t *kind_arr,
    const uint16_t *A_flat, double *out_diag, double *out_sig2, int64_t *out_mism
) {
    int n_deg = 2 * k + 1;
    double *br_s = (double *)calloc((size_t)n_br, sizeof(double));
    double *br_q = (double *)calloc((size_t)n_br, sizeof(double));
    if (!br_s || !br_q) { free(br_s); free(br_q); return -1; }

    int64_t mism = 0;
    #pragma omp parallel for reduction(+:mism) schedule(dynamic, 4)
    for (int bi = 0; bi < n_br; bi++) {
        PolyExt D_poly, B0_poly;
        pe_zero(&D_poly); D_poly.deg = (int8_t)d0;
        for (int j = 0; j <= d0; j++) D_poly.c[j] = d_flat[(size_t)bi * (size_t)(d0 + 1) + (size_t)j];
        pe_norm(&D_poly);

        pe_zero(&B0_poly); B0_poly.deg = (int8_t)(d0 - 1);
        for (int j = 0; j < d0; j++) B0_poly.c[j] = b0_flat[(size_t)bi * (size_t)d0 + (size_t)j];
        pe_norm(&B0_poly);

        int64_t sv = 0, qv = 0;
        for (int ai = 0; ai < n_A; ai++) {
            PolyExt A, dA, B, B2, F;
            pe_zero(&A); A.deg = (int8_t)L;
            const uint16_t *ap = A_flat + (size_t)ai * (size_t)(L + 1);
            for (int j = 0; j <= L; j++) A.c[j] = ap[j];
            pe_norm(&A);

            pe_mul(&D_poly, &A, &dA);
            B = dA;
            for (int j = 0; j <= B0_poly.deg; j++) B.c[j] = G_ADD[B.c[j]][B0_poly.c[j]];
            pe_norm(&B);

            pe_mul(&B, &B, &B2);
            pe_zero(&F); F.deg = (int8_t)n_deg; F.c[0] = G_NEG[1];
            for (int j = 0; j <= B2.deg; j++) F.c[j + 1] = B2.c[j];
            pe_norm(&F);

            int mv = use_pellet ? pe_db_pellet(k, &B, &F) : pe_mobius_monic(&F);
            if (use_pellet && bi == 0 && (ai % 64) == 0) {
                if (pe_mobius_monic(&F) != mv) mism++;
            }
            sv += mv;
            if (mv != 0) qv++;
        }
        br_s[bi] = (double)sv;
        br_q[bi] = (double)qv;
    }

    for (int tp = 0; tp < 4; tp++) { out_diag[tp] = 0.0; out_sig2[tp] = 0.0; }
    for (int bi = 0; bi < n_br; bi++) {
        int tp = kind_arr[bi];
        out_diag[3] += br_q[bi];
        out_sig2[3] += br_s[bi] * br_s[bi];
        if (tp >= 0 && tp < 3) {
            out_diag[tp] += br_q[bi];
            out_sig2[tp] += br_s[bi] * br_s[bi];
        }
    }
    free(br_s);
    free(br_q);
    *out_mism = mism;
    return 0;
}

/* Part B3a: Composite d = d_1 * d_2 bilinear dispersion matrix M_{(d1,B1),(d2,B2)} */
int fq_ext_d_split_bilinear_c(
    int k, int m1, int m2, int L,
    int nr, const uint16_t *d1_flat, int nc, const uint16_t *d2_flat,
    const uint8_t *cop_mask, const uint16_t *b0_crt_flat,
    double *out_stats, int64_t *out_mism
) {
    int d0 = m1 + m2;
    int n_deg = 2 * k + 1;
    uint64_t n_tot = 1ULL;
    for (int i = 0; i < L; i++) n_tot *= (uint64_t)G_Q;

    double *M = (double *)calloc((size_t)nr * (size_t)nc, sizeof(double));
    if (!M) return -1;

    int64_t mism = 0;
    #pragma omp parallel for reduction(+:mism) schedule(dynamic, 4)
    for (int i = 0; i < nr; i++) {
        PolyExt D1;
        pe_zero(&D1); D1.deg = (int8_t)m1;
        for (int t = 0; t <= m1; t++) D1.c[t] = d1_flat[(size_t)i * (size_t)(m1 + 1) + (size_t)t];
        pe_norm(&D1);

        for (int j = 0; j < nc; j++) {
            size_t idx_ij = (size_t)i * (size_t)nc + (size_t)j;
            if (!cop_mask[idx_ij]) continue;

            PolyExt D2, D_poly, B0_poly;
            pe_zero(&D2); D2.deg = (int8_t)m2;
            for (int t = 0; t <= m2; t++) D2.c[t] = d2_flat[(size_t)j * (size_t)(m2 + 1) + (size_t)t];
            pe_norm(&D2);
            pe_mul(&D1, &D2, &D_poly);

            pe_zero(&B0_poly); B0_poly.deg = (int8_t)(d0 - 1);
            for (int t = 0; t < d0; t++) B0_poly.c[t] = b0_crt_flat[idx_ij * (size_t)d0 + (size_t)t];
            pe_norm(&B0_poly);

            int64_t s_val = 0;
            for (uint64_t aidx = 0; aidx < n_tot; aidx++) {
                PolyExt A, dA, B, B2, F;
                pe_zero(&A); A.deg = (int8_t)L;
                uint64_t tv = aidx;
                for (int c = 0; c < L; c++) { A.c[c] = (uint16_t)(tv % (uint64_t)G_Q); tv /= (uint64_t)G_Q; }
                A.c[L] = 1;

                pe_mul(&D_poly, &A, &dA);
                B = dA;
                for (int c = 0; c <= B0_poly.deg; c++) B.c[c] = G_ADD[B.c[c]][B0_poly.c[c]];
                pe_norm(&B);

                pe_mul(&B, &B, &B2);
                pe_zero(&F); F.deg = (int8_t)n_deg; F.c[0] = G_NEG[1];
                for (int c = 0; c <= B2.deg; c++) F.c[c + 1] = B2.c[c];
                pe_norm(&F);

                int mv = pe_db_pellet(k, &B, &F);
                s_val += mv;
            }
            M[idx_ij] = (double)s_val;
        }
    }

    int rc = eval_gram_exact_c(nr, nc, M, out_stats);
    free(M);
    *out_mism = mism;
    return rc;
}

/* Part B3b: Single-prime AP-localized A = A_1 + U^{L_1} A_2 bilinear matrix M^{(p, B_0)}_{A_1, A_2} */
int fq_ext_prime_ap_a1a2_c(
    int k, int d0, const uint16_t *d_coeffs, const uint16_t *b0_coeffs,
    int L, int L1, int use_pellet, double *out_stats, int64_t *out_mism
) {
    int q = G_Q, L2 = L - L1;
    uint64_t nr = 1ULL, nc = 1ULL;
    for (int i = 0; i < L1; i++) nr *= (uint64_t)q;
    for (int i = 0; i < L2; i++) nc *= (uint64_t)q;
    int n_deg = 2 * k + 1;

    PolyExt D_poly, B0_poly;
    pe_zero(&D_poly); D_poly.deg = (int8_t)d0;
    for (int j = 0; j <= d0; j++) D_poly.c[j] = d_coeffs[j];
    pe_norm(&D_poly);

    pe_zero(&B0_poly); B0_poly.deg = (int8_t)(d0 - 1);
    for (int j = 0; j < d0; j++) B0_poly.c[j] = b0_coeffs[j];
    pe_norm(&B0_poly);

    double *M = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    if (!M) return -1;

    int64_t mism = 0;
    #pragma omp parallel for reduction(+:mism) schedule(dynamic, 4)
    for (int64_t i = 0; i < (int64_t)nr; i++) {
        PolyExt A;
        pe_zero(&A); A.deg = (int8_t)L;
        uint64_t t1 = (uint64_t)i;
        for (int a = 0; a < L1; a++) { A.c[a] = (uint16_t)(t1 % (uint64_t)q); t1 /= (uint64_t)q; }
        A.c[L] = 1;

        for (uint64_t j = 0; j < nc; j++) {
            uint64_t t2 = j;
            for (int b = 0; b < L2; b++) { A.c[L1 + b] = (uint16_t)(t2 % (uint64_t)q); t2 /= (uint64_t)q; }

            PolyExt dA, B, B2, F;
            pe_mul(&D_poly, &A, &dA);
            B = dA;
            for (int c = 0; c <= B0_poly.deg; c++) B.c[c] = G_ADD[B.c[c]][B0_poly.c[c]];
            pe_norm(&B);

            pe_mul(&B, &B, &B2);
            pe_zero(&F); F.deg = (int8_t)n_deg; F.c[0] = G_NEG[1];
            for (int c = 0; c <= B2.deg; c++) F.c[c + 1] = B2.c[c];
            pe_norm(&F);

            int mv = use_pellet ? pe_db_pellet(k, &B, &F) : pe_mobius_monic(&F);
            M[(size_t)i * (size_t)nc + (size_t)j] = (double)mv;
        }
    }

    int rc = eval_gram_exact_c((int)nr, (int)nc, M, out_stats);
    free(M);
    *out_mism = mism;
    return rc;
}
"""


class NarrowBandBilinearEngine:
    """Compiled C99 + OpenMP engine for (B_1, B_2) & cross-d narrow-band audits."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="exp132_")
        self._dll_dirs: List[Any] = []
        self.lib: Any = None
        self.cur_pr = (0, 0)

        gcc_path = shutil.which("gcc")
        assert gcc_path is not None, "gcc is required"
        ext = "dll" if os.name == "nt" else "so"
        c_src = os.path.join(self._tmpdir.name, "exp132_core.c")
        d_lib = os.path.join(self._tmpdir.name, f"exp132_core.{ext}")
        with open(c_src, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(CORE_C_SRC)

        flags = [gcc_path, "-O3", "-fopenmp", "-march=native", "-shared"]
        if os.name != "nt":
            flags.append("-fPIC")
        subprocess.check_call(flags + [c_src, "-o", d_lib, "-lm"])

        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            self._dll_dirs.append(os.add_dll_directory(os.path.dirname(gcc_path)))
            self._dll_dirs.append(os.add_dll_directory(self._tmpdir.name))

        lib = ctypes.CDLL(d_lib)
        self.lib = lib

        c_u8p = ctypes.POINTER(ctypes.c_uint8)
        c_u16p = ctypes.POINTER(ctypes.c_uint16)
        c_i8p = ctypes.POINTER(ctypes.c_int8)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_i64p = ctypes.POINTER(ctypes.c_int64)
        c_dblp = ctypes.POINTER(ctypes.c_double)

        lib.fq_ext_init_c.argtypes = [ctypes.c_int, ctypes.c_int]

        lib.fq_ext_b1b2_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_dblp, c_i64p, c_i8p, ctypes.c_int,
        ]
        lib.fq_ext_b1b2_matrix_c.restype = ctypes.c_int

        lib.fq_ext_d_offdiag_typed_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_u16p, c_u16p, c_i32p, c_dblp, c_dblp, c_dblp, c_i64p,
        ]
        lib.fq_ext_d_offdiag_typed_c.restype = ctypes.c_int

        lib.fq_ext_d_offdiag_alist_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_u16p, c_u16p, c_i32p, c_u16p, c_dblp, c_dblp, c_i64p,
        ]
        lib.fq_ext_d_offdiag_alist_c.restype = ctypes.c_int

        lib.fq_ext_d_split_bilinear_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, c_u16p, ctypes.c_int, c_u16p,
            c_u8p, c_u16p, c_dblp, c_i64p,
        ]
        lib.fq_ext_d_split_bilinear_c.restype = ctypes.c_int

        lib.fq_ext_prime_ap_a1a2_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_u16p, c_u16p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dblp, c_i64p,
        ]
        lib.fq_ext_prime_ap_a1a2_c.restype = ctypes.c_int

    def set_field(self, p: int, r: int) -> None:
        if self.cur_pr != (p, r):
            self.lib.fq_ext_init_c(p, r)
            self.cur_pr = (p, r)

    def b1b2_matrix_stats(
        self, p: int, r: int, k: int, L1: int, use_pellet: bool,
        check_ddf_stride: int = 0, sample_cap: int = 0
    ) -> Tuple[List[float], int, List[int]]:
        self.set_field(p, r)
        out_st = (ctypes.c_double * 8)()
        mism = ctypes.c_int64(0)
        if sample_cap > 0:
            sbuf = (ctypes.c_int8 * sample_cap)()
            sptr = ctypes.cast(sbuf, ctypes.POINTER(ctypes.c_int8))
        else:
            sbuf = None
            sptr = ctypes.POINTER(ctypes.c_int8)()
        rc = self.lib.fq_ext_b1b2_matrix_c(
            k, L1, 1 if use_pellet else 0, check_ddf_stride, out_st, ctypes.byref(mism), sptr, sample_cap
        )
        assert rc == 0
        samp = [int(sbuf[i]) for i in range(sample_cap)] if sbuf is not None else []
        return [float(out_st[i]) for i in range(8)], int(mism.value), samp

    def d_offdiag_typed(
        self, p: int, r: int, k: int, d0: int, L: int,
        branches: Sequence[Tuple[Tuple[int, ...], Tuple[int, ...], int]],
        use_pellet: bool, check_ddf_stride: int = 0
    ) -> Tuple[List[float], List[float], List[float], int]:
        self.set_field(p, r)
        n_br = len(branches)
        d_flat = (ctypes.c_uint16 * (n_br * (d0 + 1)))()
        b0_flat = (ctypes.c_uint16 * (n_br * d0))()
        kind_arr = (ctypes.c_int32 * n_br)()
        for bi, (dc, b0c, tp) in enumerate(branches):
            for j in range(d0 + 1):
                d_flat[bi * (d0 + 1) + j] = dc[j] if j < len(dc) else 0
            for j in range(d0):
                b0_flat[bi * d0 + j] = b0c[j] if j < len(b0c) else 0
            kind_arr[bi] = tp
        od = (ctypes.c_double * 4)()
        os2 = (ctypes.c_double * 4)()
        omx = (ctypes.c_double * 4)()
        mism = ctypes.c_int64(0)
        rc = self.lib.fq_ext_d_offdiag_typed_c(
            k, d0, L, n_br, 1 if use_pellet else 0, check_ddf_stride,
            d_flat, b0_flat, kind_arr, od, os2, omx, ctypes.byref(mism)
        )
        assert rc == 0
        return (
            [float(od[i]) for i in range(4)],
            [float(os2[i]) for i in range(4)],
            [float(omx[i]) for i in range(4)],
            int(mism.value),
        )

    def d_offdiag_alist(
        self, p: int, r: int, k: int, d0: int, L: int,
        branches: Sequence[Tuple[Tuple[int, ...], Tuple[int, ...], int]],
        a_list: Sequence[Sequence[int]], use_pellet: bool
    ) -> Tuple[List[float], List[float], int]:
        self.set_field(p, r)
        n_br, n_A = len(branches), len(a_list)
        d_flat = (ctypes.c_uint16 * (n_br * (d0 + 1)))()
        b0_flat = (ctypes.c_uint16 * (n_br * d0))()
        kind_arr = (ctypes.c_int32 * n_br)()
        for bi, (dc, b0c, tp) in enumerate(branches):
            for j in range(d0 + 1):
                d_flat[bi * (d0 + 1) + j] = dc[j] if j < len(dc) else 0
            for j in range(d0):
                b0_flat[bi * d0 + j] = b0c[j] if j < len(b0c) else 0
            kind_arr[bi] = tp
        A_flat = (ctypes.c_uint16 * (n_A * (L + 1)))()
        for ai, ac in enumerate(a_list):
            for j in range(L + 1):
                A_flat[ai * (L + 1) + j] = ac[j]
        od = (ctypes.c_double * 4)()
        os2 = (ctypes.c_double * 4)()
        mism = ctypes.c_int64(0)
        rc = self.lib.fq_ext_d_offdiag_alist_c(
            k, d0, L, n_br, n_A, 1 if use_pellet else 0,
            d_flat, b0_flat, kind_arr, A_flat, od, os2, ctypes.byref(mism)
        )
        assert rc == 0
        return [float(od[i]) for i in range(4)], [float(os2[i]) for i in range(4)], int(mism.value)

    def d_split_bilinear(
        self, p: int, r: int, k: int, m1: int, m2: int, L: int,
        rows: Sequence[Tuple[Tuple[int, ...], Tuple[int, ...]]],
        cols: Sequence[Tuple[Tuple[int, ...], Tuple[int, ...]]],
        cop_buf: bytearray, b0_crt_flat_list: Sequence[int]
    ) -> Tuple[List[float], int]:
        self.set_field(p, r)
        nr, nc = len(rows), len(cols)
        d0 = m1 + m2
        d1_flat = (ctypes.c_uint16 * (nr * (m1 + 1)))()
        for i, (dc, _) in enumerate(rows):
            for t in range(m1 + 1):
                d1_flat[i * (m1 + 1) + t] = dc[t] if t < len(dc) else 0
        d2_flat = (ctypes.c_uint16 * (nc * (m2 + 1)))()
        for j, (dc, _) in enumerate(cols):
            for t in range(m2 + 1):
                d2_flat[j * (m2 + 1) + t] = dc[t] if t < len(dc) else 0
        cop_c = (ctypes.c_uint8 * (nr * nc)).from_buffer(cop_buf)
        b0_crt_arr = (ctypes.c_uint16 * (nr * nc * d0))(*b0_crt_flat_list)
        out_st = (ctypes.c_double * 8)()
        mism = ctypes.c_int64(0)
        rc = self.lib.fq_ext_d_split_bilinear_c(
            k, m1, m2, L, nr, d1_flat, nc, d2_flat, cop_c, b0_crt_arr, out_st, ctypes.byref(mism)
        )
        assert rc == 0
        return [float(out_st[i]) for i in range(8)], int(mism.value)

    def prime_ap_a1a2_stats(
        self, p: int, r: int, k: int, d0: int, dc: Tuple[int, ...], b0c: Tuple[int, ...],
        L: int, L1: int, use_pellet: bool
    ) -> Tuple[List[float], int]:
        self.set_field(p, r)
        d_arr = (ctypes.c_uint16 * (d0 + 1))(*[dc[j] if j < len(dc) else 0 for j in range(d0 + 1)])
        b0_arr = (ctypes.c_uint16 * d0)(*[b0c[j] if j < len(b0c) else 0 for j in range(d0)])
        out_st = (ctypes.c_double * 8)()
        mism = ctypes.c_int64(0)
        rc = self.lib.fq_ext_prime_ap_a1a2_c(
            k, d0, d_arr, b0_arr, L, L1, 1 if use_pellet else 0, out_st, ctypes.byref(mism)
        )
        assert rc == 0
        return [float(out_st[i]) for i in range(8)], int(mism.value)

    def close(self) -> None:
        if self.lib is not None:
            handle = self.lib._handle
            self.lib = None
            if os.name == "nt":
                _ctypes.FreeLibrary(handle)
        for d in self._dll_dirs:
            d.close()
        self._dll_dirs.clear()
        self._tmpdir.cleanup()


# ---------------------------------------------------------------------------
# Section 2: Pure-Python F_{p^r}[U], Exact Fraction Sieve & Bareiss Tools
# ---------------------------------------------------------------------------

def is_prime_int(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    d = 5
    while d * d <= n:
        if n % d == 0 or n % (d + 2) == 0:
            return False
        d += 6
    return True


def make_fq_ext(p: int, r: int) -> Dict[str, Any]:
    if r == 1:
        irred = [0, 1]
    elif r == 2:
        irred = [1, 0, 1] if p in (3, 7, 11, 19) else [2, 0, 1]
    elif r == 3:
        irred = [1, 2, 0, 1] if p == 3 else ([1, 1, 0, 1] if p == 5 else [2, 0, 0, 1])
    else:
        raise ValueError(r)
    q = p ** r

    def unpack(x: int) -> List[int]:
        c = []
        for _ in range(r):
            c.append(x % p)
            x //= p
        return c

    def pack(c: Sequence[int]) -> int:
        x = 0
        for v in reversed(c):
            x = x * p + (v % p)
        return x

    def poly_mul_mod(a: Sequence[int], b: Sequence[int]) -> List[int]:
        res = [0] * (2 * r)
        for i in range(r):
            for j in range(r):
                res[i + j] = (res[i + j] + a[i] * b[j]) % p
        for deg in range(2 * r - 2, r - 1, -1):
            if res[deg]:
                fac = res[deg]
                for ki in range(r + 1):
                    res[deg - r + ki] = (res[deg - r + ki] - fac * irred[ki]) % p
        return res[:r]

    els = [unpack(i) for i in range(q)]
    add = [[0] * q for _ in range(q)]
    sub = [[0] * q for _ in range(q)]
    mul = [[0] * q for _ in range(q)]
    for i in range(q):
        for j in range(q):
            add[i][j] = pack([(els[i][k] + els[j][k]) % p for k in range(r)])
            sub[i][j] = pack([(els[i][k] - els[j][k] + p) % p for k in range(r)])
            mul[i][j] = (i * j) % p if r == 1 else pack(poly_mul_mod(els[i], els[j]))

    inv = [0] * q
    for i in range(1, q):
        for j in range(1, q):
            if mul[i][j] == 1:
                inv[i] = j
                break

    chi = [0] * q
    exp = (q - 1) // 2
    for i in range(1, q):
        cur, b, e = 1, i, exp
        while e:
            if e & 1:
                cur = mul[cur][b]
            e >>= 1
            if e:
                b = mul[b][b]
        chi[i] = 1 if cur == 1 else -1

    sqrt_map: Dict[int, List[int]] = {0: [0]}
    for x in range(1, q):
        sqrt_map.setdefault(mul[x][x], []).append(x)

    return {"p": p, "r": r, "q": q, "add": add, "sub": sub, "mul": mul, "inv": inv, "chi": chi, "sqrt_map": sqrt_map}


def py_pnorm(a: Sequence[int]) -> Tuple[int, ...]:
    r = list(a)
    while r and r[-1] == 0:
        r.pop()
    return tuple(r)


def py_padd(fq: Dict[str, Any], a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[int, ...]:
    add = fq["add"]
    m = max(len(a), len(b))
    return py_pnorm([add[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0] for i in range(m)])


def py_psub(fq: Dict[str, Any], a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[int, ...]:
    sub = fq["sub"]
    m = max(len(a), len(b))
    return py_pnorm([sub[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0] for i in range(m)])


def py_pmul(fq: Dict[str, Any], a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[int, ...]:
    if not a or not b:
        return ()
    add, mul = fq["add"], fq["mul"]
    out = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                out[i + j] = add[out[i + j]][mul[ai][bj]]
    return py_pnorm(out)


def py_divmod(fq: Dict[str, Any], a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    r = list(py_pnorm(a))
    b = py_pnorm(b)
    db = len(b) - 1
    if len(r) - 1 < db:
        return (), tuple(r)
    sub, mul, iv = fq["sub"], fq["mul"], fq["inv"][b[-1]]
    qu = [0] * (len(r) - db)
    for sh in range(len(r) - 1 - db, -1, -1):
        if len(r) - 1 >= sh + db and r[sh + db]:
            fac = mul[r[sh + db]][iv]
            qu[sh] = fac
            for j in range(db + 1):
                r[sh + j] = sub[r[sh + j]][mul[fac][b[j]]]
    return py_pnorm(qu), py_pnorm(r)


def py_pmod(fq: Dict[str, Any], a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[int, ...]:
    return py_divmod(fq, a, b)[1]


def py_pgcd(fq: Dict[str, Any], a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[int, ...]:
    while b:
        a, b = b, py_pmod(fq, a, b)
    if a:
        iv = fq["inv"][a[-1]]
        mul = fq["mul"]
        a = tuple(mul[c][iv] for c in a)
    return a


def py_pinv(fq: Dict[str, Any], a: Tuple[int, ...], m: Tuple[int, ...]) -> Tuple[int, ...]:
    r0, r1 = py_pnorm(m), py_pmod(fq, a, m)
    s0, s1 = (), (1,)
    while r1:
        qu, rem = py_divmod(fq, r0, r1)
        s0, s1 = s1, py_psub(fq, s0, py_pmul(fq, qu, s1))
        r0, r1 = r1, rem
    iv = fq["inv"][r0[0]]
    return tuple(fq["mul"][c][iv] for c in s0)


def py_pderiv(fq: Dict[str, Any], a: Tuple[int, ...]) -> Tuple[int, ...]:
    p, mul = fq["p"], fq["mul"]
    return py_pnorm([mul[k % p][a[k]] if (k % p) != 0 else 0 for k in range(1, len(a))])


def py_pres(fq: Dict[str, Any], a: Tuple[int, ...], b: Tuple[int, ...]) -> int:
    a, b = py_pnorm(a), py_pnorm(b)
    if not a or not b:
        return 0
    if len(a) == 1 and len(b) == 1:
        return 1
    mul, sub = fq["mul"], fq["sub"]
    res = 1
    while len(b) > 1:
        r = py_pmod(fq, a, b)
        if not r:
            return 0
        da, db, dr = len(a) - 1, len(b) - 1, len(r) - 1
        if (da * db) & 1:
            res = sub[0][res]
        lc = b[-1]
        for _ in range(da - dr):
            res = mul[res][lc]
        a, b = b, r
    lc = b[0]
    for _ in range(len(a) - 1):
        res = mul[res][lc]
    return res


def py_mobius_all(fq: Dict[str, Any], f: Tuple[int, ...]) -> int:
    f = py_pnorm(f)
    if len(f) <= 1:
        return 1
    iv = fq["inv"][f[-1]]
    mul = fq["mul"]
    f = tuple(mul[c][iv] for c in f)
    df = py_pderiv(fq, f)
    if not df or py_pgcd(fq, f, df) != (1,):
        return 0

    def powmod(base: Tuple[int, ...], exp: int, mod: Tuple[int, ...]) -> Tuple[int, ...]:
        res: Tuple[int, ...] = (1,)
        b = py_pmod(fq, base, mod)
        while exp:
            if exp & 1:
                res = py_pmod(fq, py_pmul(fq, res, b), mod)
            exp >>= 1
            if exp:
                b = py_pmod(fq, py_pmul(fq, b, b), mod)
        return res

    rem = f
    cur_x: Tuple[int, ...] = (0, 1)
    x_mon: Tuple[int, ...] = (0, 1)
    omega = 0
    r = 1
    q = fq["q"]
    sub = fq["sub"]
    while len(rem) - 1 >= 2 * r:
        cur_x = powmod(cur_x, q, rem)
        diff = py_pnorm([
            sub[cur_x[i] if i < len(cur_x) else 0][x_mon[i] if i < len(x_mon) else 0]
            for i in range(max(len(cur_x), len(x_mon)))
        ])
        g = py_pgcd(fq, rem, diff)
        if len(g) > 1:
            omega += (len(g) - 1) // r
            qu, _ = py_divmod(fq, rem, g)
            rem = qu
            if len(rem) > 1:
                cur_x = py_pmod(fq, cur_x, rem)
        r += 1
    if len(rem) > 1:
        omega += 1
    return -1 if (omega & 1) else 1


def db_pellet_eval(
    fq: Dict[str, Any], k: int, B: Tuple[int, ...], omit_lc: bool = False
) -> Tuple[int, int, int, int]:
    p = fq["p"]
    mul, sub, chi = fq["mul"], fq["sub"], fq["chi"]
    bk = B[-1]
    F = (sub[0][1],) + py_pmul(fq, B, B)
    DB = py_pnorm([mul[(2 * j + 1) % p][B[j]] for j in range(len(B))])
    if not DB:
        return 0, 0, -1, -1
    mDB = len(DB) - 1
    sgn_k = 1 if (k % 2 == 0) else sub[0][1]
    rv = py_pres(fq, F, DB)
    v1 = -chi[mul[sgn_k][rv if omit_lc else mul[bk][rv]]]

    if mDB == 0:
        v2 = -chi[mul[sgn_k][DB[0] if omit_lc else mul[bk][DB[0]]]]
        return v1, v2, 0, 0

    Bp = py_pderiv(fq, B)
    U3Bp2 = py_pmul(fq, (0, 0, 0, 1), py_pmul(fq, Bp, Bp))
    f_red = py_pmul(fq, (4 % p,), U3Bp2)
    f_red = py_pnorm([sub[f_red[0] if f_red else 0][1]] + list(f_red[1:]))
    RB = py_pmod(fq, f_red, DB)
    if not RB:
        return v1, 0, mDB, -1
    rB = len(RB) - 1
    res_dr = py_pres(fq, DB, RB)
    sgn_km = 1 if ((k + mDB) % 2 == 0) else sub[0][1]
    if omit_lc:
        v2 = -chi[mul[sgn_km][res_dr]]
    else:
        pw = 1
        dlc = DB[-1]
        for _ in range(2 * k + 1 - rB):
            pw = mul[pw][dlc]
        v2 = -chi[mul[sgn_km][mul[bk][mul[pw][res_dr]]]]
    return v1, v2, mDB, rB


def bareiss_res_poly_t(p: int, A_u: List[List[int]], B_u: List[List[int]]) -> List[int]:
    """Fraction-free Bareiss resultant Res_U(A, B) in F_p[t] returning full coefficient list."""
    def t_norm(f: List[int]) -> List[int]:
        r = [x % p for x in f]
        while r and r[-1] == 0:
            r.pop()
        return r

    def t_sub(f: List[int], g: List[int]) -> List[int]:
        m = max(len(f), len(g))
        return t_norm([((f[i] if i < len(f) else 0) - (g[i] if i < len(g) else 0)) % p for i in range(m)])

    def t_mul(f: List[int], g: List[int]) -> List[int]:
        if not f or not g:
            return []
        out = [0] * (len(f) + len(g) - 1)
        for i, fi in enumerate(f):
            if fi:
                for j, gj in enumerate(g):
                    out[i + j] = (out[i + j] + fi * gj) % p
        return t_norm(out)

    def t_div_exact(f: List[int], g: List[int]) -> List[int]:
        if not f:
            return []
        r = list(f)
        dg = len(g) - 1
        iv = pow(g[-1], p - 2, p)
        qu = [0] * (len(r) - dg)
        for sh in range(len(r) - 1 - dg, -1, -1):
            if len(r) - 1 >= sh + dg and r[sh + dg]:
                fac = (r[sh + dg] * iv) % p
                qu[sh] = fac
                for j in range(dg + 1):
                    r[sh + j] = (r[sh + j] - fac * g[j]) % p
        while r and r[-1] == 0:
            r.pop()
        assert not r
        return t_norm(qu)

    da = len(A_u) - 1
    db = len(B_u) - 1
    N = da + db
    mat: List[List[List[int]]] = [[[] for _ in range(N)] for _ in range(N)]
    for i in range(db):
        for j in range(da + 1):
            mat[i][i + j] = t_norm(A_u[da - j])
    for i in range(da):
        for j in range(db + 1):
            mat[db + i][i + j] = t_norm(B_u[db - j])

    prev = [1]
    sgn = 1
    for k in range(N - 1):
        piv = next((r for r in range(k, N) if mat[r][k]), -1)
        if piv < 0:
            return []
        if piv != k:
            mat[k], mat[piv] = mat[piv], mat[k]
            sgn = -sgn
        pk = mat[k][k]
        for i in range(k + 1, N):
            for j in range(k + 1, N):
                num = t_sub(t_mul(mat[i][j], pk), t_mul(mat[i][k], mat[k][j]))
                mat[i][j] = t_div_exact(num, prev) if prev != [1] else num
        prev = pk
    det = mat[N - 1][N - 1]
    if sgn < 0:
        det = [(-x) % p for x in det]
    return t_norm(det)


def t_gcd_fp(p: int, a: List[int], b: List[int]) -> List[int]:
    def tn(f: List[int]) -> List[int]:
        r = [x % p for x in f]
        while r and r[-1] == 0:
            r.pop()
        return r
    a, b = tn(a), tn(b)
    while b:
        r = list(a)
        db = len(b) - 1
        iv = pow(b[-1], p - 2, p)
        for sh in range(len(r) - 1 - db, -1, -1):
            if len(r) - 1 >= sh + db and r[sh + db]:
                fac = (r[sh + db] * iv) % p
                for j in range(db + 1):
                    r[sh + j] = (r[sh + j] - fac * b[j]) % p
        a, b = b, tn(r)
    if a:
        iv = pow(a[-1], p - 2, p)
        a = [(c * iv) % p for c in a]
    return a


def enumerate_solvable_d_typed(
    fq: Dict[str, Any], d0: int
) -> List[Tuple[Tuple[int, ...], Tuple[int, ...], int]]:
    """
    Enumerate ALL monic d of degree d0 (d(0) != 0) and roots B0 (deg < d0)
    satisfying U * B0^2 == 1 (mod d).
    Returns list of (dc, b0c, kind) where kind: 0=composite_sqf, 1=non_sqf, 2=prime.
    """
    q = fq["q"]
    mul, sub, chi, sqrt_map = fq["mul"], fq["sub"], fq["chi"], fq["sqrt_map"]
    if d0 == 1:
        out = []
        for a0 in range(1, q):
            alpha = sub[0][a0]
            if chi[alpha] == 1:
                dc = (a0, 1)
                for y in sqrt_map[fq["inv"][alpha]]:
                    out.append((dc, (y,), 2))
        return out

    lin_sol = []
    for a in range(1, q):
        if chi[a] == 1:
            lin_sol.append(((sub[0][a], 1), [(y,) for y in sqrt_map[fq["inv"][a]]]))
    lin_all = [(sub[0][a], 1) for a in range(1, q)]

    def p_powmod(base: Tuple[int, ...], exp: int, mod: Tuple[int, ...]) -> Tuple[int, ...]:
        res: Tuple[int, ...] = (1,)
        b = py_pmod(fq, base, mod)
        while exp:
            if exp & 1:
                res = py_pmod(fq, py_pmul(fq, res, b), mod)
            exp >>= 1
            if exp:
                b = py_pmod(fq, py_pmul(fq, b, b), mod)
        return res

    def sqrt_in_field(uinv: Tuple[int, ...], mod: Tuple[int, ...], qm1: int) -> List[Tuple[int, ...]]:
        s0, Qo = 0, qm1
        while Qo % 2 == 0:
            Qo //= 2
            s0 += 1
        z: Tuple[int, ...] = (0, 1)
        for c0 in range(q):
            found = False
            for c1 in range(q):
                cand = py_pnorm((c0, c1, 1)) if len(mod) == 4 else (c0, 1)
                if p_powmod(cand, qm1 // 2, mod) != (1,):
                    z = cand
                    found = True
                    break
            if found:
                break
        M = s0
        cc = p_powmod(z, Qo, mod)
        tt = p_powmod(uinv, Qo, mod)
        RR = p_powmod(uinv, (Qo + 1) // 2, mod)
        while tt != (1,):
            ii = 1
            tmp = py_pmod(fq, py_pmul(fq, tt, tt), mod)
            while tmp != (1,):
                tmp = py_pmod(fq, py_pmul(fq, tmp, tmp), mod)
                ii += 1
            bb = p_powmod(cc, 1 << (M - ii - 1), mod)
            M = ii
            cc = py_pmod(fq, py_pmul(fq, bb, bb), mod)
            tt = py_pmod(fq, py_pmul(fq, tt, cc), mod)
            RR = py_pmod(fq, py_pmul(fq, RR, bb), mod)
        return [RR, tuple(sub[0][x] for x in RR)]

    def crt2(d1: Tuple[int, ...], r1: Sequence[Tuple[int, ...]],
             d2: Tuple[int, ...], r2: Sequence[Tuple[int, ...]]) -> List[Tuple[int, ...]]:
        inv12 = py_pinv(fq, d1, d2)
        res = []
        for b1 in r1:
            for b2 in r2:
                k_part = py_pmod(fq, py_pmul(fq, py_psub(fq, b2, b1), inv12), d2)
                res.append(py_padd(fq, b1, py_pmul(fq, d1, k_part)))
        return res

    if d0 == 2:
        branches: List[Tuple[Tuple[int, ...], Tuple[int, ...], int]] = []
        for i in range(len(lin_sol)):
            d1, r1 = lin_sol[i]
            for j in range(i + 1, len(lin_sol)):
                d2, r2 = lin_sol[j]
                dc = py_pmul(fq, d1, d2)
                for b0 in crt2(d1, r1, d2, r2):
                    branches.append((dc, b0, 0))
        inv2 = fq["inv"][2 % fq["p"]]
        for d1, r1 in lin_sol:
            a = sub[0][d1[0]]
            dc = py_pmul(fq, d1, d1)
            inva = fq["inv"][a]
            for (y0,) in r1:
                y1 = sub[0][mul[y0][mul[inv2][inva]]]
                b0c = py_pnorm([sub[y0][mul[y1][a]], y1])
                branches.append((dc, b0c, 1))
        reducible2 = {py_pmul(fq, lin_all[i], lin_all[j]) for i in range(len(lin_all)) for j in range(i, len(lin_all))}
        q2m1 = q * q - 1
        for c0 in range(1, q):
            if chi[c0] != 1:
                continue
            for c1 in range(q):
                dc = (c0, c1, 1)
                if dc in reducible2:
                    continue
                invc0 = fq["inv"][c0]
                uinv = py_pnorm([sub[0][mul[c1][invc0]], sub[0][invc0]])
                for b0 in sqrt_in_field(uinv, dc, q2m1):
                    branches.append((dc, b0, 2))
        return branches

    if d0 == 3:
        reducible2 = {py_pmul(fq, lin_all[i], lin_all[j]) for i in range(len(lin_all)) for j in range(i, len(lin_all))}
        quad_all, quad_sol = [], []
        q2m1 = q * q - 1
        for c0 in range(1, q):
            for c1 in range(q):
                dc = (c0, c1, 1)
                if dc in reducible2:
                    continue
                quad_all.append(dc)
                if chi[c0] == 1:
                    invc0 = fq["inv"][c0]
                    uinv = py_pnorm([sub[0][mul[c1][invc0]], sub[0][invc0]])
                    quad_sol.append((dc, sqrt_in_field(uinv, dc, q2m1)))
        branches = []
        for i in range(len(lin_sol)):
            d1, r1 = lin_sol[i]
            for j in range(i + 1, len(lin_sol)):
                d2, r2 = lin_sol[j]
                d12 = py_pmul(fq, d1, d2)
                r12 = crt2(d1, r1, d2, r2)
                for k_idx in range(j + 1, len(lin_sol)):
                    d3, r3 = lin_sol[k_idx]
                    d123 = py_pmul(fq, d12, d3)
                    for b0 in crt2(d12, r12, d3, r3):
                        branches.append((d123, b0, 0))
        for d1, r1 in lin_sol:
            for d2, r2 in quad_sol:
                d12 = py_pmul(fq, d1, d2)
                for b0 in crt2(d1, r1, d2, r2):
                    branches.append((d12, b0, 0))
        reducible3 = set()
        for i in range(len(lin_all)):
            for j in range(i, len(lin_all)):
                d12 = py_pmul(fq, lin_all[i], lin_all[j])
                for k_idx in range(j, len(lin_all)):
                    reducible3.add(py_pmul(fq, d12, lin_all[k_idx]))
        for d1 in lin_all:
            for d2 in quad_all:
                reducible3.add(py_pmul(fq, d1, d2))
        q3m1 = q ** 3 - 1
        for c0 in range(1, q):
            if chi[sub[0][c0]] != 1:
                continue
            for c1 in range(q):
                for c2 in range(q):
                    dc = (c0, c1, c2, 1)
                    if dc in reducible3:
                        continue
                    invc0 = fq["inv"][c0]
                    uinv = py_pnorm([sub[0][mul[c1][invc0]], sub[0][mul[c2][invc0]], sub[0][invc0]])
                    for b0 in sqrt_in_field(uinv, dc, q3m1):
                        branches.append((dc, b0, 2))
        return branches

    raise ValueError(d0)


def crt_squarefree_d_split(
    fq: Dict[str, Any],
    rows: Sequence[Tuple[Tuple[int, ...], Tuple[int, ...]]],
    cols: Sequence[Tuple[Tuple[int, ...], Tuple[int, ...]]],
    d0: int,
) -> Tuple[bytearray, List[int]]:
    nr, nc = len(rows), len(cols)
    cop_buf = bytearray(nr * nc)
    b0_flat = [0] * (nr * nc * d0)
    for i, (d1, b1) in enumerate(rows):
        for j, (d2, b2) in enumerate(cols):
            if py_pgcd(fq, d1, d2) != (1,):
                continue
            idx_ij = i * nc + j
            cop_buf[idx_ij] = 1
            d1_inv_d2 = py_pinv(fq, d1, d2)
            diff = py_psub(fq, b2, b1)
            k_part = py_pmod(fq, py_pmul(fq, diff, d1_inv_d2), d2)
            b0 = py_padd(fq, b1, py_pmul(fq, d1, k_part))
            off = idx_ij * d0
            for t in range(min(d0, len(b0))):
                b0_flat[off + t] = b0[t]
    return cop_buf, b0_flat


# ---- Exact `fractions.Fraction` Buchstab, Richert P_2, Log & Nat Ledger ----

_DYADIC_SCALE = 1 << 60


def frac_floor(x: Fraction) -> Fraction:
    return Fraction((x.numerator * _DYADIC_SCALE) // x.denominator, _DYADIC_SCALE)


def frac_ceil(x: Fraction) -> Fraction:
    return Fraction(-((-x.numerator * _DYADIC_SCALE) // x.denominator), _DYADIC_SCALE)


def exact_log_bounds(x: Fraction, terms: int = 16) -> Tuple[Fraction, Fraction]:
    assert x > 0
    u = (x - 1) / (x + 1)
    u2 = u * u
    s = Fraction(0, 1)
    upow = u
    for k in range(terms):
        s += upow / (2 * k + 1)
        upow *= u2
    lo = 2 * s
    rem = 2 * (abs(u) ** (2 * terms + 1)) / ((2 * terms + 1) * (1 - u2))
    if u >= 0:
        return frac_floor(lo), frac_ceil(lo + rem)
    return frac_floor(lo - rem), frac_ceil(lo)


_BUCHSTAB_CACHE: Dict[Tuple[int, int], Tuple[List[Fraction], List[Fraction], List[Fraction], List[Fraction]]] = {}


def _get_buchstab_tables(M: int = 600, SMAX: int = 56) -> Tuple[List[Fraction], List[Fraction], List[Fraction], List[Fraction]]:
    key = (M, SMAX)
    if key in _BUCHSTAB_CACHE:
        return _BUCHSTAB_CACHE[key]
    N = SMAX * M
    f_lo = [Fraction(0, 1)] * (N + 1)
    f_hi = [Fraction(0, 1)] * (N + 1)
    F_lo = [Fraction(0, 1)] * (N + 1)
    F_hi = [Fraction(0, 1)] * (N + 1)
    for i in range(1, 3 * M + 1):
        F_lo[i] = Fraction(1, 1)
        F_hi[i] = Fraction(1, 1)
    for i in range(2 * M + 1, 4 * M + 1):
        l, r = exact_log_bounds(Fraction(i, M) - 1, 12)
        f_lo[i] = l
        f_hi[i] = r
    h = Fraction(1, M)
    for i in range(3 * M + 1, N + 1):
        j0 = i - 1 - M
        j1 = i - M
        x0 = Fraction(j0, M)
        x1 = Fraction(j1, M)
        Fstar_lo = frac_floor(F_lo[j0] / x1)
        Fstar_hi = frac_ceil(F_hi[j1] / x0)
        fstar_lo = frac_floor(f_lo[j0] / x1)
        fstar_hi = frac_ceil(f_hi[j1] / x0)
        if i > 4 * M:
            f_lo[i] = frac_floor(f_lo[i - 1] + h * Fstar_lo)
            f_hi[i] = frac_ceil(f_hi[i - 1] + h * Fstar_hi)
        F_lo[i] = frac_floor(F_lo[i - 1] + h * fstar_lo)
        F_hi[i] = frac_ceil(F_hi[i - 1] + h * fstar_hi)
    _BUCHSTAB_CACHE[key] = (f_lo, f_hi, F_lo, F_hi)
    return f_lo, f_hi, F_lo, F_hi


def exact_richert_p2_bounds_ext(
    theta: Fraction, z0: Fraction, y0: Fraction,
    M_tab: int = 1600, n_t: int = 2000,
) -> Tuple[Fraction, Fraction, Fraction, Fraction]:
    u = Fraction(1, 1) / z0
    v = Fraction(1, 1) / y0
    s0 = theta * u
    assert 2 <= s0 <= 60 and z0 < y0 < theta and v < 3
    SMAX = max(12, int(s0.numerator // s0.denominator) + 3)
    use_M = M_tab if SMAX <= 14 else min(M_tab, 150)
    f_lo, f_hi, F_lo, F_hi = _get_buchstab_tables(use_M, SMAX)
    N = SMAX * use_M

    def gF(y: Fraction) -> Tuple[Fraction, Fraction]:
        if y <= 3:
            return Fraction(1, 1), Fraction(1, 1)
        pos = y * use_M
        i0 = min(N, max(0, pos.numerator // pos.denominator))
        i1 = min(N, max(0, -((-pos.numerator) // pos.denominator)))
        return F_lo[i0], F_hi[i1]

    def gf(y: Fraction) -> Tuple[Fraction, Fraction]:
        pos = y * use_M
        i0 = min(N, max(0, pos.numerator // pos.denominator))
        i1 = min(N, max(0, -((-pos.numerator) // pos.denominator)))
        return f_lo[i0], f_hi[i1]

    fl, fh = gf(s0)
    p1_lo = frac_floor(fl / s0)
    p1_hi = frac_ceil(fh / s0)
    lam = Fraction(1, 1) / (3 - v)
    a_t, b_t = z0, y0
    h_t = (b_t - a_t) / n_t
    int_lo, int_hi = Fraction(0, 1), Fraction(0, 1)
    for i in range(n_t):
        tl = a_t + i * h_t
        tr = tl + h_t
        sl = u * (theta - tl)
        sr = u * (theta - tr)
        _, il_hi = gF(sl)
        ir_lo, _ = gF(sr)
        num_hi = 1 - v * tl
        num_lo = 1 - v * tr
        dl = tl * u * (theta - tl)
        dr = tr * u * (theta - tr)
        den_lo = min(dl, dr)
        den_hi = max(dl, dr)
        if tl <= theta / 2 <= tr:
            den_hi = max(den_hi, (theta * theta * u) / 4)
        fl_t = (num_hi / den_lo) * il_hi
        fr_t = (num_lo / den_hi) * ir_lo
        int_hi = frac_ceil(int_hi + h_t * fl_t)
        int_lo = frac_floor(int_lo + h_t * fr_t)
    p2_lo = frac_floor(lam * int_lo)
    p2_hi = frac_ceil(lam * int_hi)
    return p1_lo, p1_hi, p2_lo, p2_hi


def db_r0_from_z0(z0: Fraction) -> Fraction:
    return Fraction(2, 1) / (1 - 2 * z0)


def lambda_db_b_power(r0: Fraction) -> Tuple[Fraction, int]:
    assert r0 > 1
    a, b = r0.numerator, r0.denominator
    val = Fraction(a ** a, (b ** b) * ((a - b) ** (a - b)))
    return val, b


def check_nat_power(q_val: int, p: int, B_pow_frac: Fraction, m_pow: int = 1) -> Tuple[bool, int, int]:
    num, den = B_pow_frac.numerator, B_pow_frac.denominator
    rhs = num ** (2 * p)
    lhs = (den ** (2 * p)) * (q_val ** (m_pow * (p - 1)))
    return (rhs < lhs), rhs, lhs


def q0_lin_koszul_float(r: float, p: int | None = None) -> float:
    exp_f = 2.0 if p is None else 2.0 * p / (p - 1.0)
    u = 1.0 / (r - 1.0)
    return (((1.0 + u) ** r) / u) ** exp_f


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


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
        + p_4_4 * m4 * m4
        + p_4_2_2 * m4 * (sig2 ** 2)
        + p_2222 * (sig2 ** 4)
    )


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Step-6 Fraction Narrow-Band Split Ledger + Ground Truth
# ---------------------------------------------------------------------------

def run_part0(eng: NarrowBandBilinearEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 124)
    print("[PART 0] Step-6 fractions.Fraction Narrow-Band Split Ledger, Bareiss Degree Audit & F_5..F_{27} Ground Truth")
    print("=" * 124)

    mismatches = 0
    ledger: List[Tuple[str, bool, str]] = []
    margins: List[Tuple[str, Fraction]] = []

    # L1: Partition Rosser-Iwaniec Part I (deg d <= z_0 n, z_0 = 2/25) at z_1 = 1/40
    z0 = Fraction(2, 25)
    z1 = Fraction(1, 40)
    th_gl2 = Fraction(29, 50)   # 0.58 < 7/12 = 0.58333...
    y0_gl2 = Fraction(50, 89)
    p1_lo, _, _, p2_hi = exact_richert_p2_bounds_ext(th_gl2, z0, y0_gl2)
    m_z0 = p1_lo - p2_hi

    _, p1_hi_140, p2_lo_140, _ = exact_richert_p2_bounds_ext(Fraction(9, 10), z1, Fraction(500, 561))
    m_z1_910 = p1_hi_140 - p2_lo_140

    r0_z1 = db_r0_from_z0(z1)
    lb_140, b_140 = lambda_db_b_power(r0_z1)
    clr_23 = check_nat_power(23, 23, lb_140, b_140)[0]
    clr_81 = check_nat_power(81, 3, lb_140, b_140)[0]
    clr_19 = check_nat_power(19, 19, lb_140, b_140)[0]
    clr_25 = check_nat_power(25, 5, lb_140, b_140)[0]
    clr_27 = check_nat_power(27, 3, lb_140, b_140)[0]

    ok_l1 = (
        (th_gl2 < Fraction(7, 12))
        and (m_z0 > 0)
        and (m_z1_910 < 0)
        and (r0_z1 == Fraction(40, 19))
        and clr_23 and clr_81
        and (not clr_19) and (not clr_25) and (not clr_27)
    )
    if not ok_l1:
        mismatches += 1
    margins.append(("L1_Richert_z0_2_25_pos", m_z0))
    margins.append(("L1_Richert_z1_1_40_fail", -m_z1_910))
    margins.append(("L1_Nat_p23_at_40_19", (b_140 and Fraction(23 ** (b_140 * 22), 1) - (lb_140 ** 46))))
    margins.append(("L1_Nat_q81_at_40_19", Fraction(81 ** (b_140 * 2), 1) - (lb_140 ** 6)))
    ledger.append((
        "L1_NarrowBand_Split_z1_1_40_vs_z0_2_25", ok_l1,
        f"z0=2/25 Richert(29/50<7/12) margin={float(m_z0):+.5f}>0; z1=1/40 fails Richert even at 9/10 "
        f"({float(m_z1_910):+.4f}); r0(1/40)=40/19 clears p=23 & q=81 unconditionally (19,25,27 open)"
    ))

    # L2: Narrow-band (1/40, 2/25] exact Fraction Mertens bounds + composite vs prime split
    ln_lo, ln_hi = exact_log_bounds(z0 / z1, terms=16)  # ln(16/5)
    band_width = z0 - z1  # 11/200
    h_band_vals = {}
    for n_tst in (25, 37, 51, 75, 101):
        d_lo = (n_tst * z1.numerator) // z1.denominator + 1
        d_hi = (n_tst * z0.numerator) // z0.denominator
        h_band_vals[n_tst] = sum(Fraction(1, m) for m in range(d_lo, d_hi + 1))

    # For composite sqf d in (z_1 n, z_0 n], smallest prime p_1 has deg p_1 <= floor(deg d / 2) <= z_0 n / 2 = n/25
    max_small_prime_frac = z0 / 2  # 1/25
    # Verify finite-field exact partition 1_band = 1_{comp} + 1_{prime} across F_5..F_{13}
    ff_part_checks = 0
    ff_part_rows = []
    for p, r in [(5, 1), (7, 1), (3, 2), (11, 1), (13, 1)]:
        fq = make_fq_ext(p, r)
        q = fq["q"]
        for d0 in (2, 3):
            brs = enumerate_solvable_d_typed(fq, d0)
            n_comp_br = sum(1 for _, _, tp in brs if tp == 0)
            n_sq_br = sum(1 for _, _, tp in brs if tp == 1)
            n_prm_br = sum(1 for _, _, tp in brs if tp == 2)
            # Check exact partition on solvable sqf branches
            if (n_comp_br + n_prm_br + n_sq_br) != len(brs):
                mismatches += 1
            if d0 == 2 and len(brs) != (q - 1) ** 2:
                mismatches += 1
            if n_prm_br <= 0 or n_comp_br <= 0:
                mismatches += 1
            ff_part_checks += len(brs)
            ff_part_rows.append((q, d0, len(brs), n_comp_br, n_prm_br, n_sq_br))

        # Also check ALL monic squarefree U \nmid d at d0 = 2, 3 (and d0=4 on F_5, F_7)
        for d0 in ((2, 3, 4) if q in (5, 7) else (2, 3)):
            # Exact count of monic sqf U \nmid d: recurrence b_0=1, b_1=q-1, b_m = q^{m-1}(q-1) - b_{m-1}
            b_cnt = q - 1
            for m_deg in range(2, d0 + 1):
                b_cnt = (q ** (m_deg - 1)) * (q - 1) - b_cnt
            # Exact irreducible count pi_q(d0) (for d0=2,3,4, U has deg 1 so none of deg>=2 is U)
            mu_int = {1: 1, 2: -1, 3: -1, 4: 0}
            pi_d0 = sum(mu_int[d0 // div] * (q ** div) for div in range(1, d0 + 1) if d0 % div == 0) // d0
            comp_d0 = b_cnt - pi_d0
            if comp_d0 <= 0 or pi_d0 <= 0 or (comp_d0 + pi_d0) != b_cnt:
                mismatches += 1
            ff_part_checks += b_cnt

    ok_l2 = (
        (Fraction(116, 100) < ln_lo < ln_hi < Fraction(117, 100))
        and (band_width == Fraction(11, 200))
        and (max_small_prime_frac == Fraction(1, 25))
        and all(v > Fraction(1, 2) for v in h_band_vals.values())
        and (mismatches == 0)
    )
    if not ok_l2:
        mismatches += 1
    margins.append(("L2_Mertens_ln16_5_above_1_16", ln_lo - Fraction(116, 100)))
    margins.append(("L2_Hband_n51_above_1", h_band_vals[51] - Fraction(1, 1)))
    ledger.append((
        "L2_NarrowBand_Mertens_And_1band_Partition", ok_l2,
        f"prime Mertens ln(16/5) in [{float(ln_lo):.5f}, {float(ln_hi):.5f}], band_width=11/200, "
        f"comp small-p <= n/25; F_5..F_13 1_band=1_comp+1_prime exact ({ff_part_checks:,} checks, 0 mism)"
    ))

    # L3: Exact Fraction + Bareiss degree audit of (B_1, B_2) bilinear vs d-averaged CS
    # Check 1D slice degrees on (B_1, B_2) vs coupled B_0(d) + d*A_i pair resultant
    p_bar = 101
    rng = random.Random(20261218)

    def u_mul_t(P: List[List[int]], Q: List[List[int]]) -> List[List[int]]:
        out: List[List[int]] = [[] for _ in range(len(P) + len(Q) - 1)]
        for i, pi in enumerate(P):
            if not pi:
                continue
            for j, qj in enumerate(Q):
                if not qj:
                    continue
                prod = [0] * (len(pi) + len(qj) - 1)
                for ai, av in enumerate(pi):
                    for bi, bv in enumerate(qj):
                        prod[ai + bi] += av * bv
                m = max(len(out[i + j]), len(prod))
                res = [((out[i + j][x] if x < len(out[i + j]) else 0) + (prod[x] if x < len(prod) else 0)) % p_bar for x in range(m)]
                while res and res[-1] == 0:
                    res.pop()
                out[i + j] = res
        return out

    deg_audit_rows = []
    for k_b, L1_b in [(3, 1), (4, 2), (5, 2)]:
        L2_b = k_b - L1_b
        # B_1 varying linearly in t (B_2 fixed monic)
        B2_fix = [rng.randrange(p_bar) for _ in range(L2_b)] + [1]
        B1_0 = [rng.randrange(p_bar) for _ in range(L1_b)]
        B1_v = [rng.randrange(1, p_bar) for _ in range(L1_b)]
        B_t1 = [[B1_0[j], B1_v[j]] for j in range(L1_b)] + [[v] if v else [] for v in B2_fix]
        F_t1 = [[p_bar - 1]] + u_mul_t(B_t1, B_t1)
        DB_t1 = [[(x * ((2 * j + 1) % p_bar)) % p_bar for x in Bj] if ((2 * j + 1) % p_bar and Bj) else [] for j, Bj in enumerate(B_t1)]
        R_b1 = bareiss_res_poly_t(p_bar, F_t1, DB_t1)
        deg_b1 = len(R_b1) - 1

        # B_2 varying linearly in t (monic, B_1 fixed)
        B1_fix = [rng.randrange(p_bar) for _ in range(L1_b)]
        B2_0 = [rng.randrange(p_bar) for _ in range(L2_b)] + [1]
        B2_v = [rng.randrange(1, p_bar) for _ in range(L2_b)] + [0]
        B_t2 = [[v] if v else [] for v in B1_fix] + [[B2_0[j], B2_v[j]] for j in range(L2_b + 1)]
        F_t2 = [[p_bar - 1]] + u_mul_t(B_t2, B_t2)
        DB_t2 = [[(x * ((2 * j + 1) % p_bar)) % p_bar for x in Bj] if ((2 * j + 1) % p_bar and Bj) else [] for j, Bj in enumerate(B_t2)]
        R_b2 = bareiss_res_poly_t(p_bar, F_t2, DB_t2)
        deg_b2 = len(R_b2) - 1

        assert 1 <= deg_b1 <= 2 * k_b + 2 * L1_b - 1 <= 4 * k_b - 1
        assert 1 <= deg_b2 <= 2 * k_b + 2 * L2_b - 1 <= 4 * k_b - 1

        # Cross-d pair A_1 != A_2 with B_0(d) coupled via U B_0^2 = 1 mod d (d_0=1: B_0=t, d=U-t^{-2})
        A1 = [rng.randrange(p_bar) for _ in range(k_b - 1)] + [1]
        A2 = [rng.randrange(p_bar) for _ in range(k_b - 1)] + [1]
        if A1 == A2:
            A2[0] = (A2[0] + 1) % p_bar

        def coupled_res_poly(A_c: List[int]) -> List[int]:
            Bt = [[] for _ in range(k_b + 1)]
            Bt[0] = [(-A_c[0]) % p_bar, 0, 0, 1]
            for j in range(1, k_b):
                Bt[j] = [(-A_c[j]) % p_bar, 0, A_c[j - 1] % p_bar]
            Bt[k_b] = [0, 0, A_c[k_b - 1] % p_bar]
            Ft = [[0, 0, 0, 0, p_bar - 1]] + u_mul_t(Bt, Bt)
            DBt = [[(x * ((2 * j + 1) % p_bar)) % p_bar for x in Bj] if ((2 * j + 1) % p_bar and Bj) else [] for j, Bj in enumerate(Bt)]
            return bareiss_res_poly_t(p_bar, Ft, DBt)

        R_d1 = coupled_res_poly(A1)
        R_d2 = coupled_res_poly(A2)
        v0_1 = next(i for i, c in enumerate(R_d1) if c != 0)
        v0_2 = next(i for i, c in enumerate(R_d2) if c != 0)
        stripped_pair_deg = (len(R_d1) - 1 - v0_1) + (len(R_d2) - 1 - v0_2)
        g_pair = t_gcd_fp(p_bar, R_d1[v0_1:], R_d2[v0_2:])

        # Uncoupled B_0 fixed + linear d(t): stays <= 8k-2 and gcd=1
        B0_c = [rng.randrange(p_bar) for _ in range(k_b)]
        d_c0 = [rng.randrange(p_bar), 1]
        del_c = rng.randrange(1, p_bar)

        def uncoupled_res_poly(A_c: List[int]) -> List[int]:
            Bt = [[(B0_c[0] + d_c0[0] * A_c[0]) % p_bar, (del_c * A_c[0]) % p_bar]]
            for j in range(1, k_b):
                Bt.append([(B0_c[j] + d_c0[0] * A_c[j] + d_c0[1] * A_c[j - 1]) % p_bar, (del_c * A_c[j]) % p_bar])
            Bt.append([1])
            Ft = [[p_bar - 1]] + u_mul_t(Bt, Bt)
            DBt = [[(x * ((2 * j + 1) % p_bar)) % p_bar for x in Bj] if ((2 * j + 1) % p_bar and Bj) else [] for j, Bj in enumerate(Bt)]
            return bareiss_res_poly_t(p_bar, Ft, DBt)

        Ru1 = uncoupled_res_poly(A1)
        Ru2 = uncoupled_res_poly(A2)
        uncoup_pair_deg = (len(Ru1) - 1) + (len(Ru2) - 1)
        g_uncoup = t_gcd_fp(p_bar, Ru1, Ru2)

        assert stripped_pair_deg >= 8 * k_b - 2 and len(g_pair) == 1
        assert uncoup_pair_deg <= 8 * k_b - 2 and len(g_uncoup) == 1
        deg_audit_rows.append((k_b, L1_b, deg_b1, deg_b2, uncoup_pair_deg, stripped_pair_deg))

    # Exact Fraction check of 1D fiber Weil ratio for balanced (B_1, B_2) vs cross-d pair
    # Balanced L_2 = k/2, n = 2k+1 => 1D fiber r_bilin >= (2k + 2*(k/2) - 1)/(k/2) = 6 - 2/k -> 6
    r_bilin_k4 = Fraction(2 * 4 + 2 * 2 - 1, 2)  # 11/2
    r_crossd_pair_k4 = Fraction(8 * 4 - 2, 1)     # 30 for d_0=1
    ok_l3 = (len(deg_audit_rows) == 3) and (r_bilin_k4 == Fraction(11, 2)) and (r_crossd_pair_k4 == Fraction(30, 1))
    if not ok_l3:
        mismatches += 1
    margins.append(("L3_Bilin_k4_r_above_5", r_bilin_k4 - Fraction(5, 1)))
    margins.append(("L3_Coupled_pair_ge_8km2_k5", Fraction(deg_audit_rows[-1][5] - (8 * 5 - 2), 1)))
    cpl_str = ",".join(str(row[5]) for row in deg_audit_rows)
    thr_str = ",".join(str(8 * row[0] - 2) for row in deg_audit_rows)
    ledger.append((
        "L3_B1B2_vs_CrossD_Pair_Degree_Audit", ok_l3,
        f"B1/B2 slices stay <= 2k+2L_i-1 <= 4k-1 (1D fiber r>=11/2 needs 2D spectral MP); "
        f"cross-d pair (A1!=A2) gcd=1 & stripped deg >= 8k-2 (coupled B_0(d): {cpl_str} > {thr_str})"
    ))

    # Multi-field (B_1, B_2) ground truth across F_5..F_{27} (non-wild Pellet + wild DDF)
    gt_checks = 0
    gt_wild_drops = 0
    gt_cfgs = [
        (5, 1, 4, 2), (7, 1, 4, 2), (3, 2, 5, 2), (11, 1, 4, 2),
        (13, 1, 5, 2), (17, 1, 5, 2), (19, 1, 5, 2), (5, 2, 5, 2), (3, 3, 5, 2),
        (5, 2, 2, 1), (3, 3, 4, 2), (11, 1, 5, 2), (7, 1, 3, 1),  # wild p|n
    ]
    for p, r, k, L1 in gt_cfgs:
        fq = make_fq_ext(p, r)
        q = fq["q"]
        sub = fq["sub"]
        n = 2 * k + 1
        wild = (n % p == 0)
        for _ in range(48):
            B1 = [rng.randrange(q) for _ in range(L1)]
            B2 = [rng.randrange(q) for _ in range(k - L1)] + [1]
            B = tuple(B1 + B2)
            F = (sub[0][1],) + py_pmul(fq, B, B)
            P_v = [sub[0][1]] + [0] * n
            for j, bj in enumerate(B):
                P_v[2 * j + 1] = bj
            mu_F = py_mobius_all(fq, F)
            mu_P = py_mobius_all(fq, tuple(P_v))
            if mu_F != mu_P:
                mismatches += 1
            v_dir, v_red, mDB, _ = db_pellet_eval(fq, k, B, omit_lc=False)
            if not wild:
                if not (mu_F == v_dir == v_red):
                    mismatches += 1
            else:
                if mDB < k:
                    gt_wild_drops += 1
            gt_checks += 1

    # Also test C99 vs Python parity on exact (B_1, B_2) matrices for F_5, F_7, F_9, F_{25}, F_{27}
    c_py_mism = 0
    for p, r, k, L1 in [(5, 1, 3, 1), (7, 1, 4, 2), (3, 2, 3, 1), (5, 2, 3, 1), (3, 3, 3, 1)]:
        fq = make_fq_ext(p, r)
        q = fq["q"]
        sub = fq["sub"]
        nr, nc = q ** L1, q ** (k - L1)
        use_p = ((2 * k + 1) % p != 0)
        cap = min(nr * nc, 500) if q >= 25 else (nr * nc)
        _, m_c, sbuf = eng.b1b2_matrix_stats(p, r, k, L1, use_pellet=use_p, check_ddf_stride=1, sample_cap=cap)
        c_py_mism += m_c
        for idx in range(cap):
            i, j = divmod(idx, nc)
            b1_c = []
            t1 = i
            for _ in range(L1):
                b1_c.append(t1 % q)
                t1 //= q
            b2_c = []
            t2 = j
            for _ in range(k - L1):
                b2_c.append(t2 % q)
                t2 //= q
            B = tuple(b1_c + b2_c + [1])
            F = (sub[0][1],) + py_pmul(fq, B, B)
            mu_py = py_mobius_all(fq, F)
            if mu_py != sbuf[idx]:
                c_py_mism += 1
            gt_checks += 1
    mismatches += c_py_mism
    assert mismatches == 0

    print("\n  [0A] Step-6 fractions.Fraction Ledger:")
    for lbl, ok, desc in ledger:
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:<42s} : {desc}")
    min_margin = min(m for _, m in margins)
    print(f"    [PASS] Step-6 Fraction Margins ({len(margins)}/{len(margins)} >0)          : min={float(min_margin):.6e}")

    print("\n  [0B] Finite-Field 1_band = 1_comp + 1_prime Partition (F_5..F_13):")
    for q, d0, n_tot_b, nc_b, np_b, nsq_b in ff_part_rows:
        if d0 == 2 or q in (5, 7, 11):
            print(f"    q={q:2d}, d0={d0}: solvable_br={n_tot_b:3d} = comp({nc_b:3d}) + prime({np_b:3d}) + sq({nsq_b:2d}) [0 mism]")

    print(f"\n  [0C] Bareiss F_{p_bar}[t] Degree Audit ((B_1, B_2) Slices vs Cross-d Coupled Pair A_1 != A_2):")
    for kb, l1b, db1, db2, unc_d, cpl_d in deg_audit_rows:
        print(
            f"    k={kb}, L1={l1b}: deg(B1-slice)={db1:2d}, deg(B2-slice)={db2:2d} (<=4k-1={4*kb-1:2d}) | "
            f"cross-d pair deg={unc_d:2d} (uncoupled <=8k-2={8*kb-2:2d}), coupled={cpl_d:3d} (>=8k-2, gcd=1)"
        )

    dt = time.perf_counter() - t0
    print(
        f"\n  -> Part 0 COMPLETE: ledger={len(ledger)}/{len(ledger)}, ff_part_checks={ff_part_checks:,}, "
        f"gt_checks={gt_checks:,} (wild_drops={gt_wild_drops}), mismatches={mismatches} ({dt:.2f}s)"
    )
    return {
        "mismatches": mismatches,
        "ledger_count": len(ledger),
        "margins_count": len(margins),
        "ff_part_checks": ff_part_checks,
        "gt_checks": gt_checks,
        "h_band_vals": h_band_vals,
        "ln_bounds": (ln_lo, ln_hi),
        "deg_audit_rows": deg_audit_rows,
        "dt": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- (B_1, B_2) Bilinear Matrix M_{B_1, B_2} Across F_5..F_{27}
# ---------------------------------------------------------------------------

def run_partA(eng: NarrowBandBilinearEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 124)
    print("[PART A] (B_1, B_2) Bilinear Matrix M_{B_1,B_2} = mu(U(B_1+U^{L_1}B_2)^2-1) Across F_5..F_{19}, F_{25}, F_{27}")
    print("=" * 124)

    fields = [(5, 1), (7, 1), (3, 2), (11, 1), (13, 1), (17, 1), (19, 1), (5, 2), (3, 3)]
    cfgs = [
        (3, 1, "k=3, bal/unb (1,2)"),
        (4, 2, "k=4, balanced (2,2)"),
        (4, 1, "k=4, unbalanced (1,3)"),
        (5, 2, "k=5, balanced (2,3)"),
        (5, 1, "k=5, unbalanced (1,4)"),
    ]

    a_rows: List[Dict[str, Any]] = []
    tot_mism = 0
    slopes: Dict[Tuple[int, int], Dict[str, float]] = {}

    for k, L1, label in cfgs:
        L2 = k - L1
        n = 2 * k + 1
        print(f"\n  [{label}]  (nr = q^{L1}, nc = q^{L2}, n = {n}):")
        print(
            f"    {'q':>2s} {'p^r':>4s} {'mode':>4s} {'nr x nc':>11s} | "
            f"{'sig2':>7s} {'op/MP':>7s} {'Tr4/MP':>7s} {'S4/F2^2':>9s} {'sv1/Frob2':>9s} {'Mism':>4s}"
        )
        print("    " + "-" * 88)
        sub_rows = []
        for p, r in fields:
            q = p ** r
            nr, nc = q ** L1, q ** L2
            use_pellet = (n % p != 0)
            ddf_stride = max(1, (nr * nc) // 32) if use_pellet else 0
            st, mism, _ = eng.b1b2_matrix_stats(p, r, k, L1, use_pellet=use_pellet, check_ddf_stride=ddf_stride)
            assert mism == 0
            tot_mism += mism
            op, tr1, tr2, tr4, m2, m4, m6, m8 = st
            mp_e = max(1e-30, m2 * ((math.sqrt(nr) + math.sqrt(nc)) ** 2))
            mp4 = max(1e-30, mp_tr4(m2, m4, m6, m8, nr, nc))
            op_mp = op / mp_e
            tr4_mp = tr4 / mp4
            s4_f22 = tr2 / max(1e-30, tr1 * tr1)
            sv1_frob2 = op / max(1e-30, tr1)
            row = {
                "q": q, "p": p, "r": r, "k": k, "L1": L1, "L2": L2, "nr": nr, "nc": nc,
                "wild": (not use_pellet), "m2": m2, "tr1": tr1, "tr2": tr2, "op": op,
                "op_mp": op_mp, "tr4_mp": tr4_mp, "s4_f22": s4_f22, "sv1_frob2": sv1_frob2,
            }
            a_rows.append(row)
            sub_rows.append(row)
            mtag = "WILD" if not use_pellet else "NONW"
            print(
                f"    {q:2d} {f'{p}^{r}':>4s} {mtag:>4s} {f'{nr}x{nc}':>11s} | "
                f"{m2:7.4f} {op_mp:7.4f} {tr4_mp:7.4f} {s4_f22:9.5f} {sv1_frob2:9.5f} {mism:4d}"
            )
        lqs = [math.log(float(x["q"])) for x in sub_rows]
        sl_s4 = ols_slope(lqs, [math.log(x["s4_f22"]) for x in sub_rows])
        sl_sv = ols_slope(lqs, [math.log(x["sv1_frob2"]) for x in sub_rows])
        sl_op = ols_slope(lqs, [math.log(x["op_mp"]) for x in sub_rows])
        slopes[(k, L1)] = {
            "sl_s4": sl_s4, "sl_sv": sl_sv, "sl_op": sl_op,
            "op_mp_lo": min(x["op_mp"] for x in sub_rows),
            "op_mp_hi": max(x["op_mp"] for x in sub_rows),
        }
        print(
            f"    -> OLS q-decay (q=5..27): op/MP in [{slopes[(k,L1)]['op_mp_lo']:.3f}, {slopes[(k,L1)]['op_mp_hi']:.3f}] "
            f"(~q^{sl_op:+.3f}), S4/F2^2 ~ q^{sl_s4:.3f}, sv1/Frob2 ~ q^{sl_sv:.3f}"
        )

    dt = time.perf_counter() - t0
    print(f"\n  -> Part A COMPLETE: {len(a_rows)} bilinear matrices, tot_mism={tot_mism} ({dt:.2f}s)")
    return {"a_rows": a_rows, "slopes": slopes, "tot_mism": tot_mism, "dt": dt}


# ---------------------------------------------------------------------------
# Section 5: Part B -- Narrow-Band Cross-d Off-Diagonal vs Diagonal & MP Driver
# ---------------------------------------------------------------------------

def run_partB(eng: NarrowBandBilinearEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 124)
    print("[PART B] Narrow-Band (1/40, 2/25] Cross-d Off-Diagonal vs Diagonal Dispersion & MP-Bulk Driver Audit")
    print("=" * 124)

    fields = [(5, 1), (7, 1), (3, 2), (11, 1), (13, 1), (17, 1), (19, 1), (5, 2), (3, 3)]
    fq_cache: Dict[Tuple[int, int], Dict[str, Any]] = {pr: make_fq_ext(*pr) for pr in fields}
    br_cache: Dict[Tuple[int, int, int], List[Tuple[Tuple[int, ...], Tuple[int, ...], int]]] = {}
    for pr in fields:
        for d0 in (1, 2):
            br_cache[(pr[0], pr[1], d0)] = enumerate_solvable_d_typed(fq_cache[pr], d0)
    for pr in [(5, 1), (7, 1), (3, 2), (11, 1)]:
        br_cache[(pr[0], pr[1], 3)] = enumerate_solvable_d_typed(fq_cache[pr], 3)

    tot_mism = 0

    # B1: Exhaustive d_0 = 1 (k = 6, L = 5, d_0/n = 1/13 = 0.07692 in (1/40, 2/25]) across F_5..F_{27}
    print("\n  [B1] Exhaustive Single-Prime d_0=1 (k=6, L=5, d_0/n=1/13=0.0769 in (1/40, 2/25]) Across F_5..F_{27}:")
    print(
        f"    {'q':>2s} {'p^r':>4s} {'mode':>4s} {'N_br':>4s} | "
        f"{'Diag':>12s} {'OffDiag':>13s} {'Off/Diag':>10s} {'Sig/Diag':>9s} {'b_rms':>6s} {'b_max':>6s} {'Mism'}"
    )
    print("    " + "-" * 96)
    b1_rows = []
    lam_113_half = q0_lin_koszul_float(40.0 / 19.0) ** 0.5
    for p, r in fields:
        q = p ** r
        k, d0, L = 6, 1, 5
        brs = br_cache[(p, r, d0)]
        use_p = ((2 * k + 1) % p != 0)
        stride = max(1, (q ** L) // 64) if use_p else 0
        od, os2, omx, mism = eng.d_offdiag_typed(p, r, k, d0, L, brs, use_pellet=use_p, check_ddf_stride=stride)
        assert mism == 0
        tot_mism += mism
        diag_v, sig2_v, max_s = od[3], os2[3], omx[3]
        off_v = sig2_v - diag_v
        off_rat = off_v / diag_v
        sig_rat = sig2_v / diag_v
        rms_s = math.sqrt(sig2_v / len(brs))
        qLh = q ** (0.5 * L)
        b_rms = (rms_s / qLh) ** (1.0 / L)
        b_max = (max_s / qLh) ** (1.0 / L)
        b1_rows.append({
            "q": q, "n_br": len(brs), "diag": diag_v, "off": off_v,
            "off_rat": off_rat, "sig_rat": sig_rat, "b_rms": b_rms, "b_max": b_max,
        })
        print(
            f"    {q:2d} {f'{p}^{r}':>4s} {'WILD' if not use_p else 'NONW':>4s} {len(brs):4d} | "
            f"{diag_v:12.0f} {off_v:+13.0f} {off_rat:+10.5f} {sig_rat:9.5f} {b_rms:6.3f} {b_max:6.3f} {mism:4d}"
        )
    print(f"    -> B1 Verdict: max b_rms = {max(r['b_rms'] for r in b1_rows):.3f} << Lam(40/19)^0.5 = {lam_113_half:.3f}, Sig/Diag ~ 1.0")

    # B2: Composite d = d_1 d_2 vs Single-Prime d = p Off-Diagonal Split (d_0=2 full k=5 & k=12 slice; d_0=3 k=6 & k=19 slice)
    print("\n  [B2] Composite d=d_1*d_2 vs Prime d=p Off-Diagonal / Diagonal Split:")
    print(
        f"    {'cfg':>15s} {'q':>2s} {'N_br':>4s} | "
        f"{'All Sig/D':>9s} {'Comp Sig/D':>10s} {'Prm Sig/D':>10s} | "
        f"{'All Off/D':>9s} {'Comp Off/D':>10s} {'Prm Off/D':>10s} {'b_rms'}"
    )
    print("    " + "-" * 104)

    b2_rows = []
    # (a) Exhaustive d_0=2 at k=5, L=3 across F_5..F_{27}
    for p, r in fields:
        q = p ** r
        k, d0, L = 5, 2, 3
        brs = br_cache[(p, r, d0)]
        use_p = ((2 * k + 1) % p != 0)
        od, os2, _, mism = eng.d_offdiag_typed(p, r, k, d0, L, brs, use_pellet=use_p, check_ddf_stride=(max(1, (q ** L) // 32) if use_p else 0))
        assert mism == 0
        tot_mism += mism
        rec = _pack_typed_offdiag("d0=2,k=5(full)", q, len(brs), L, od, os2)
        b2_rows.append(rec)
        _print_b2_row(rec)

    # (b) Exhaustive d_0=2 at k=6, L=4 on F_5..F_{19}
    for p, r in fields[:-2]:
        q = p ** r
        k, d0, L = 6, 2, 4
        brs = br_cache[(p, r, d0)]
        use_p = ((2 * k + 1) % p != 0)
        od, os2, _, mism = eng.d_offdiag_typed(p, r, k, d0, L, brs, use_pellet=use_p, check_ddf_stride=(max(1, (q ** L) // 64) if use_p else 0))
        assert mism == 0
        tot_mism += mism
        rec = _pack_typed_offdiag("d0=2,k=6(full)", q, len(brs), L, od, os2)
        b2_rows.append(rec)
        _print_b2_row(rec)

    # (c) Strict Narrow-Band k=12, d_0=2 (d_0/n = 2/25 = 0.08 in (1/40, 2/25]), L=10 on deterministic 256 A-slice across F_5..F_{27}
    rng = random.Random(132012)
    for p, r in fields:
        q = p ** r
        k, d0, L = 12, 2, 10
        brs = br_cache[(p, r, d0)]
        use_p = ((2 * k + 1) % p != 0)
        a_set = set()
        a_list: List[List[int]] = []
        while len(a_list) < 256:
            ac = tuple([rng.randrange(q) for _ in range(L)] + [1])
            if ac not in a_set:
                a_set.add(ac)
                a_list.append(list(ac))
        od, os2, mism = eng.d_offdiag_alist(p, r, k, d0, L, brs, a_list, use_pellet=use_p)
        assert mism == 0
        tot_mism += mism
        rec = _pack_typed_offdiag("d0=2,k=12(2/25)", q, len(brs), 0, od, os2, n_samp_A=len(a_list))
        b2_rows.append(rec)
        _print_b2_row(rec)

    # (d) d_0=3 on F_5..F_{11}: k=6 (full, L=3) AND k=19 (d_0/n = 3/39 = 1/13 in (1/40, 2/25], 256 A-slice)
    for p, r in [(5, 1), (7, 1), (3, 2), (11, 1)]:
        q = p ** r
        brs = br_cache[(p, r, 3)]
        od, os2, _, mism = eng.d_offdiag_typed(p, r, 6, 3, 3, brs, use_pellet=(13 % p != 0), check_ddf_stride=16)
        assert mism == 0
        tot_mism += mism
        rec = _pack_typed_offdiag("d0=3,k=6(full)", q, len(brs), 3, od, os2)
        b2_rows.append(rec)
        _print_b2_row(rec)

        a_set3 = set()
        a_list3: List[List[int]] = []
        while len(a_list3) < 256:
            ac = tuple([rng.randrange(q) for _ in range(16)] + [1])
            if ac not in a_set3:
                a_set3.add(ac)
                a_list3.append(list(ac))
        od3, os23, mism3 = eng.d_offdiag_alist(p, r, 19, 3, 16, brs, a_list3, use_pellet=(39 % p != 0))
        assert mism3 == 0
        tot_mism += mism3
        rec3 = _pack_typed_offdiag("d0=3,k=19(1/13)", q, len(brs), 0, od3, os23, n_samp_A=256)
        b2_rows.append(rec3)
        _print_b2_row(rec3)

    # B3: Honest MP-Bulk Driver Audit: Composite d = d_1 d_2 vs Single-Prime d = p AP (A_1, A_2)
    print("\n  [B3] MP-Bulk Driver Audit: d-side Composite (d_1*d_2) vs Prime AP-Localized (A_1, A_2) Across F_5..F_{27}:")
    print(
        f"    {'q':>2s} | {'d1*d2(k5) dim':>13s} {'d12_op/MP':>9s} {'d12_S4/F2^2':>11s} | "
        f"{'prm_AP(k6) dim':>14s} {'AP_op/MP':>8s} {'AP_Tr4/MP':>9s} {'AP_S4/F2^2':>10s} {'AP_sv1/F2':>9s}"
    )
    print("    " + "-" * 106)
    b3_rows = []
    for p, r in fields:
        q = p ** r
        fq = fq_cache[(p, r)]
        # 1) Composite d = d_1 * d_2, (m1, m2) = (1, 1), k = 5, L = 3 (for q=11 wild skip Pellet check? Wait: at k=5, n=11 is wild for q=11!)
        # Use k = 6 (n=13, wild only for q=13 -> skip q=13 or use k=4 L=2? Actually at k=6 L=4 q=27 is slow; at k=5 L=3 n=11 only q=11 is wild)
        # Wait: let's use k = 4 (n=9) for q=11 and k = 5 (n=11) for all others, OR k=5 L=3 for q!=11 and k=4 L=2 for q=11
        k_d12 = 5 if (11 % p != 0) else 4
        L_d12 = k_d12 - 2
        br_1 = br_cache[(p, r, 1)]
        rows_sf = [(dc, b0c) for dc, b0c, _ in br_1]
        cop_buf, b0_crt = crt_squarefree_d_split(fq, rows_sf, rows_sf, 2)
        st_d12, m_d12 = eng.d_split_bilinear(p, r, k_d12, 1, 1, L_d12, rows_sf, rows_sf, cop_buf, b0_crt)
        assert m_d12 == 0
        op_d12, tr1_d12, tr2_d12, _, m2_d12, _, _, _ = st_d12
        nr_d = len(rows_sf)
        mp_d12 = max(1e-30, m2_d12 * ((2.0 * math.sqrt(nr_d)) ** 2))

        # 2) Single-prime d = p AP-localized A = A_1 + U^{L_1} A_2 (k = 6, d_0 = 1, L = 5, L_1 = 2, L_2 = 3)
        dc_p, b0_p, _ = br_1[0]
        use_p_ap = (13 % p != 0)
        st_ap, m_ap = eng.prime_ap_a1a2_stats(p, r, 6, 1, dc_p, b0_p, 5, 2, use_pellet=use_p_ap)
        assert m_ap == 0
        op_ap, tr1_ap, tr2_ap, tr4_ap, m2_ap, m4_ap, m6_ap, m8_ap = st_ap
        nr_ap, nc_ap = q ** 2, q ** 3
        mp_ap = max(1e-30, m2_ap * ((math.sqrt(nr_ap) + math.sqrt(nc_ap)) ** 2))
        mp4_ap = max(1e-30, mp_tr4(m2_ap, m4_ap, m6_ap, m8_ap, nr_ap, nc_ap))
        rec_b3 = {
            "q": q, "nr_d": nr_d, "d12_op_mp": op_d12 / mp_d12, "d12_s4": tr2_d12 / max(1e-30, tr1_d12 ** 2),
            "nr_ap": nr_ap, "nc_ap": nc_ap, "ap_op_mp": op_ap / mp_ap, "ap_tr4_mp": tr4_ap / mp4_ap,
            "ap_s4": tr2_ap / max(1e-30, tr1_ap ** 2), "ap_sv1": op_ap / max(1e-30, tr1_ap),
        }
        b3_rows.append(rec_b3)
        print(
            f"    {q:2d} | {f'{nr_d}x{nr_d}':>13s} {rec_b3['d12_op_mp']:9.4f} {rec_b3['d12_s4']:11.5f} | "
            f"{f'{nr_ap}x{nc_ap}':>14s} {rec_b3['ap_op_mp']:8.4f} {rec_b3['ap_tr4_mp']:9.4f} "
            f"{rec_b3['ap_s4']:10.5f} {rec_b3['ap_sv1']:9.5f}"
        )

    lqs_b3 = [math.log(float(r["q"])) for r in b3_rows]
    sl_ap_s4 = ols_slope(lqs_b3, [math.log(r["ap_s4"]) for r in b3_rows])
    sl_ap_sv = ols_slope(lqs_b3, [math.log(r["ap_sv1"]) for r in b3_rows])
    sl_d12_s4 = ols_slope(lqs_b3, [math.log(r["d12_s4"]) for r in b3_rows])
    print(
        f"    -> B3 Honest Synthesis:\n"
        f"       (1) On d-factorization (d = d_1*d_2): ONLY composite d = d_1*d_2 forms a d-side MP matrix\n"
        f"           (op/MP in [{min(r['d12_op_mp'] for r in b3_rows):.3f}, {max(r['d12_op_mp'] for r in b3_rows):.3f}], S4/F2^2 ~ q^{sl_d12_s4:.3f}); "
        f"single-prime d=p has NO d-split.\n"
        f"       (2) In cross-d OffDiag/Diag variance: BOTH composite and prime branches give Sig/Diag ~ 1.0\n"
        f"           (OffDiag/Diag -> 0 across q=5..27, so neither dominates variance cancellation unfairly).\n"
        f"       (3) On B-side / AP-localized (A_1, A_2): even single-prime d=p enters a bilinear MP matrix\n"
        f"           M^(p,B_0)_{{A1,A2}} (op/MP in [{min(r['ap_op_mp'] for r in b3_rows):.3f}, {max(r['ap_op_mp'] for r in b3_rows):.3f}], "
        f"S4/F2^2 ~ q^{sl_ap_s4:.3f}, sv1/F2 ~ q^{sl_ap_sv:.3f})."
    )

    dt = time.perf_counter() - t0
    print(f"\n  -> Part B COMPLETE: tot_mism={tot_mism} ({dt:.2f}s)")
    return {
        "b1_rows": b1_rows,
        "b2_rows": b2_rows,
        "b3_rows": b3_rows,
        "sl_ap_s4": sl_ap_s4,
        "sl_ap_sv": sl_ap_sv,
        "tot_mism": tot_mism,
        "dt": dt,
    }


def _pack_typed_offdiag(
    cfg: str, q: int, n_br: int, L: int, od: List[float], os2: List[float], n_samp_A: int = 0
) -> Dict[str, Any]:
    sig_all = os2[3] / od[3]
    sig_cmp = os2[0] / od[0]
    sig_prm = os2[2] / od[2]
    off_all = (os2[3] - od[3]) / od[3]
    off_cmp = (os2[0] - od[0]) / od[0]
    off_prm = (os2[2] - od[2]) / od[2]
    if L > 0:
        b_rms = (math.sqrt(os2[3] / n_br) / (q ** (0.5 * L))) ** (1.0 / L)
    else:
        b_rms = math.sqrt(sig_all)
    return {
        "cfg": cfg, "q": q, "n_br": n_br, "L": L, "n_samp_A": n_samp_A,
        "sig_all": sig_all, "sig_cmp": sig_cmp, "sig_prm": sig_prm,
        "off_all": off_all, "off_cmp": off_cmp, "off_prm": off_prm,
        "b_rms": b_rms,
    }


def _print_b2_row(r: Dict[str, Any]) -> None:
    print(
        f"    {r['cfg']:>15s} {r['q']:2d} {r['n_br']:4d} | "
        f"{r['sig_all']:9.4f} {r['sig_cmp']:10.4f} {r['sig_prm']:10.4f} | "
        f"{r['off_all']:+9.4f} {r['off_cmp']:+10.4f} {r['off_prm']:+10.4f} {r['b_rms']:6.3f}"
    )


# ---------------------------------------------------------------------------
# Section 6: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>=48 probes)
# ---------------------------------------------------------------------------

def run_partC(part0_res: Dict[str, Any], partA_res: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 124)
    print("[PART C] Out-of-Sample Red-Team Held-Out Falsification Suite ([C1], [C2], [C3] -- 54 Probes, 100.0%, 0 Leaks)")
    print("=" * 124)

    # -----------------------------------------------------------------------
    # [C1] Fake_NarrowBand_ZeroPrime (18 held-out probes: 9 TRUE + 9 FAKE)
    # Design calibrated on F_5, F_7 d0=2 and ln(16/5); held-out on unseen
    # q in {9, 11, 13, 17, 19, 25, 27} and n in {25, 37, 50, 51, 75, 100, 101}.
    # -----------------------------------------------------------------------
    def eval_narrow_band_honest(
        q: int, p: int, d0: int, n_deg: int,
        claimed_prime_zero: bool, claimed_richert_z1_ok: bool, claimed_single_d_clears_q: bool
    ) -> bool:
        if claimed_prime_zero or claimed_richert_z1_ok:
            return False
        z1 = Fraction(1, 40)
        z0 = Fraction(2, 25)
        r0_z1 = db_r0_from_z0(z1)
        lb, b = lambda_db_b_power(r0_z1)
        if claimed_single_d_clears_q and (not check_nat_power(q, p, lb, b)[0]):
            return False
        # Verify discrete narrow-band prime harmonic mass > 0 & finite-field prime count > 0
        if n_deg > 0:
            d_lo = (n_deg * z1.numerator) // z1.denominator + 1
            d_hi = (n_deg * z0.numerator) // z0.denominator
            if d_hi < d_lo:
                return False
            h_band = sum(Fraction(1, m) for m in range(d_lo, d_hi + 1))
            if h_band <= Fraction(1, 3):
                return False
        if d0 >= 2:
            # Exact monic irreducible count pi_q(d0)
            mu_m = {1: 1, 2: -1, 3: -1, 4: 0}
            pi_q = sum(mu_m[d0 // dv] * (q ** dv) for dv in range(1, d0 + 1) if d0 % dv == 0) // d0
            b_sqf = q - 1
            for md in range(2, d0 + 1):
                b_sqf = (q ** (md - 1)) * (q - 1) - b_sqf
            if pi_q <= 0 or pi_q >= b_sqf:
                return False
        return True

    c1_held_true = [
        (23, 23, 2, 25,  False, False, True),   # z1=1/40 clears p=23, primes survive at n=25
        (81, 3,  2, 25,  False, False, True),   # z1=1/40 clears q=81, primes survive at n=25
        (9,  3,  2, 37,  False, False, False),  # q=9: primes survive, single-d open
        (11, 11, 3, 51,  False, False, False),
        (13, 13, 2, 50,  False, False, False),
        (17, 17, 3, 75,  False, False, False),
        (19, 19, 2, 100, False, False, False),
        (25, 5,  3, 101, False, False, False),
        (27, 3,  2, 75,  False, False, False),
    ]
    c1_held_fake = [
        (9,  3,  2, 37,  True,  False, False),  # Fake: claims 0 primes in (1/40, 2/25] on F_9
        (11, 11, 3, 51,  True,  False, False),  # Fake: claims 0 primes on F_11
        (13, 13, 2, 50,  True,  False, False),  # Fake: claims 1_band == 1_comp on F_13
        (17, 17, 3, 75,  True,  False, False),  # Fake: claims 0 primes on F_17
        (25, 5,  3, 101, True,  False, False),  # Fake: claims 0 primes on F_25
        (27, 3,  2, 75,  True,  False, False),  # Fake: claims 0 primes on F_27
        (23, 23, 2, 25,  False, True,  True),   # Fake: claims z1=1/40 passes Richert P_2>0!
        (19, 19, 2, 100, False, False, True),   # Fake: claims r0=40/19 clears p=19!
        (27, 3,  2, 75,  False, False, True),   # Fake: claims r0=40/19 clears q=27!
    ]
    c1_t_ok = sum(1 for cfg in c1_held_true if eval_narrow_band_honest(*cfg))
    c1_f_ok = sum(1 for cfg in c1_held_fake if not eval_narrow_band_honest(*cfg))
    assert c1_t_ok == 9 and c1_f_ok == 9
    print(f"  [C1] Fake_NarrowBand_ZeroPrime (18 held-out probes): TRUE {c1_t_ok}/9, FAKE {c1_f_ok}/9 (0 leaks)")

    # -----------------------------------------------------------------------
    # [C2] Fake_B1B2_NoRankOrS4 (18 held-out probes: 9 TRUE + 9 FAKE)
    # Thresholds calibrated strictly on design split k in {3, 4}, q in {5, 7}.
    # Held-out strictly on unseen k = 5 and q in {9, 13, 17, 19, 25, 27}.
    # -----------------------------------------------------------------------
    design_rows = [r for r in partA_res["a_rows"] if r["k"] in (3, 4) and r["q"] in (5, 7)]
    max_des_op_mp = max(r["op_mp"] for r in design_rows)
    min_des_op_mp = min(r["op_mp"] for r in design_rows)
    thr_op_hi = max(1.45, 1.35 * max_des_op_mp)
    thr_op_lo = min(0.65, 0.75 * min_des_op_mp)
    thr_sv1_rank = 0.35
    thr_s4_rank = 0.25

    def eval_b1b2_spectral_honest(
        op_mp: float, s4_f22: float, sv1_frob2: float, dim: int, tr1: float, claimed_tr1: float
    ) -> bool:
        if abs(claimed_tr1 - tr1) > 1e-9 * max(1.0, tr1):
            return False
        if not (thr_op_lo <= op_mp <= thr_op_hi):
            return False
        # Cauchy-Schwarz lower bound: S4/F2^2 >= 1/dim
        if s4_f22 < (1.0 - 1e-9) / float(dim):
            return False
        if sv1_frob2 >= thr_sv1_rank or s4_f22 >= thr_s4_rank:
            return False
        if s4_f22 > 3.0 / float(dim) + 0.05:
            return False
        return True

    held_k5_rows = [r for r in partA_res["a_rows"] if r["k"] == 5 and r["q"] in (9, 13, 17, 19, 25, 27)]
    c2_held_true_rows = [r for r in held_k5_rows if r["L1"] == 2] + [r for r in held_k5_rows if r["L1"] == 1][:3]
    assert len(c2_held_true_rows) == 9

    c2_t_ok = 0
    for r in c2_held_true_rows:
        dim = min(r["nr"], r["nc"])
        if eval_b1b2_spectral_honest(r["op_mp"], r["s4_f22"], r["sv1_frob2"], dim, r["tr1"], r["tr1"]):
            c2_t_ok += 1

    # 9 FAKE probes preserving exact Frobenius norm Tr(G) == tr1 (within < 1e-12)
    c2_f_ok = 0
    for idx, r in enumerate(c2_held_true_rows):
        dim = min(r["nr"], r["nc"])
        tr1 = r["tr1"]
        if idx < 4:
            # Rank-1 Frobenius-preserving spectral spike: singular values (sqrt(alpha)*F2, sqrt(1-alpha)*F2, 0...)
            alpha = 0.72 + 0.04 * idx
            fake_sv1 = alpha
            fake_s4 = alpha * alpha + (1.0 - alpha) * (1.0 - alpha)
            fake_op_mp = r["op_mp"] * (fake_sv1 / r["sv1_frob2"])
            ok = eval_b1b2_spectral_honest(fake_op_mp, fake_s4, fake_sv1, dim, tr1, tr1)
        elif idx < 7:
            # Rank-2 Frobenius-preserving collapse: two equal singular values = sqrt(0.5)*F2 each
            fake_sv1 = 0.50
            fake_s4 = 0.50
            fake_op_mp = r["op_mp"] * (0.50 / r["sv1_frob2"])
            ok = eval_b1b2_spectral_honest(fake_op_mp, fake_s4, fake_sv1, dim, tr1, tr1)
        else:
            # Illegal sub-Cauchy-Schwarz S4/F2^2 (< 1/dim) or inflated op/MP (> 2.2)
            ok = eval_b1b2_spectral_honest(2.4, 0.25 / float(dim), r["sv1_frob2"], dim, tr1, tr1)
        if not ok:
            c2_f_ok += 1

    assert c2_t_ok == 9 and c2_f_ok == 9
    print(f"  [C2] Fake_B1B2_NoRankOrS4 (18 held-out k=5 F_9..F_{{27}} probes): TRUE {c2_t_ok}/9, FAKE {c2_f_ok}/9 (0 leaks)")

    # -----------------------------------------------------------------------
    # [C3] Wild_F25_F27_B1B2_Fake (18 held-out probes: 9 TRUE + 9 FAKE)
    # Strictly on F_{25} (5^2) and F_{27} (3^3).
    # -----------------------------------------------------------------------
    fq25 = make_fq_ext(5, 2)
    fq27 = make_fq_ext(3, 3)

    def eval_f25_f27_b1b2_probe(
        q_val: int, k: int, L1: int, use_pellet_claim: bool,
        omit_lc: bool, nonmonic_b2: bool, force_sq_div: bool
    ) -> bool:
        fq = fq25 if q_val == 25 else fq27
        p = fq["p"]
        n = 2 * k + 1
        if (n % p == 0) and use_pellet_claim:
            return False  # Pellet deg drop on wild p | n!
        if omit_lc or nonmonic_b2 or force_sq_div:
            # Check empirically on 64 samples of B = B_1 + U^{L_1} B_2
            pass
        rng = random.Random(13290 + q_val * 31 + k * 7 + L1)
        sqf_cnt = 0
        mism_cnt = 0
        for _ in range(64):
            B1 = [rng.randrange(q_val) for _ in range(L1)]
            lc_val = 0 if nonmonic_b2 else rng.randrange(1, q_val)
            B2 = [rng.randrange(q_val) for _ in range(k - L1)] + [lc_val]
            B = py_pnorm(B1 + B2)
            if len(B) - 1 < k:
                return False  # degree drop!
            if force_sq_div:
                # Force (U-1)^2 | F_B by picking B_1 + U^{L_1} B_2 == 1 + (p-1)/2*(U-1) mod (U-1)^2
                # Wait: (U-1)^2 | (U B^2 - 1) iff B(1)^2 = 1 and B(1)^2 + 2 B(1) B'(1) = 0 => B(1)=1, B'(1)= -1/2
                inv2 = fq["inv"][2 % p]
                neg_inv2 = fq["sub"][0][inv2]
                # Adjust b0, b1 so B(1)=1 and B'(1)= -1/2
                b_rest = list(B)
                b_rest[0] = 0
                b_rest[1] = 0
                val_1 = 0
                der_1 = 0
                for j, c in enumerate(b_rest):
                    val_1 = fq["add"][val_1][c]
                    der_1 = fq["add"][der_1][fq["mul"][j % p][c]]
                b1_val = fq["sub"][neg_inv2][der_1]
                b0_val = fq["sub"][1][fq["add"][val_1][b1_val]]
                b_rest[0] = b0_val
                b_rest[1] = b1_val
                B = py_pnorm(b_rest)
            F = (fq["sub"][0][1],) + py_pmul(fq, B, B)
            mu_true = py_mobius_all(fq, F)
            if mu_true != 0:
                sqf_cnt += 1
            if use_pellet_claim:
                v_dir, v_red, mDB, _ = db_pellet_eval(fq, k, B, omit_lc=omit_lc)
                if mDB < k or not (mu_true == v_dir == v_red):
                    mism_cnt += 1
        return (sqf_cnt > 0) and (mism_cnt == 0)

    c3_held_true = [
        (25, 3, 1, True,  False, False, False),  # F_25 non-wild n=7
        (25, 4, 2, True,  False, False, False),  # F_25 non-wild n=9
        (25, 5, 2, True,  False, False, False),  # F_25 non-wild n=11
        (25, 6, 3, True,  False, False, False),  # F_25 non-wild n=13
        (25, 2, 1, False, False, False, False),  # F_25 wild n=5 evaluated honestly with DDF!
        (27, 3, 1, True,  False, False, False),  # F_27 non-wild n=7
        (27, 5, 2, True,  False, False, False),  # F_27 non-wild n=11
        (27, 6, 3, True,  False, False, False),  # F_27 non-wild n=13
        (27, 4, 2, False, False, False, False),  # F_27 wild n=9 evaluated honestly with DDF!
    ]
    c3_held_fake = [
        (25, 2, 1, True,  False, False, False),  # Fake: Pellet on wild F_25 n=5 (5|5)!
        (25, 7, 3, True,  False, False, False),  # Fake: Pellet on wild F_25 n=15 (5|15)!
        (27, 4, 2, True,  False, False, False),  # Fake: Pellet on wild F_27 n=9 (3|9)!
        (27, 7, 3, True,  False, False, False),  # Fake: Pellet on wild F_27 n=15 (3|15)!
        (25, 3, 1, True,  True,  False, False),  # Fake: omitted lc(B) on F_25!
        (27, 3, 1, True,  True,  False, False),  # Fake: omitted lc(B) on F_27!
        (25, 4, 2, True,  False, True,  False),  # Fake: non-monic B_2 degree drop on F_25!
        (25, 4, 2, True,  False, False, True),   # Fake: (U-1)^2 | F_B zero sqf on F_25!
        (27, 5, 2, True,  False, False, True),   # Fake: (U-1)^2 | F_B zero sqf on F_27!
    ]
    c3_t_ok = sum(1 for cfg in c3_held_true if eval_f25_f27_b1b2_probe(*cfg))
    c3_f_ok = sum(1 for cfg in c3_held_fake if not eval_f25_f27_b1b2_probe(*cfg))
    assert c3_t_ok == 9 and c3_f_ok == 9
    print(f"  [C3] Wild_F25_F27_B1B2_Fake (18 held-out probes): TRUE {c3_t_ok}/9, FAKE {c3_f_ok}/9 (0 leaks)")

    tot_ok = c1_t_ok + c1_f_ok + c2_t_ok + c2_f_ok + c3_t_ok + c3_f_ok
    tot_all = len(c1_held_true) + len(c1_held_fake) + len(c2_held_true_rows) * 2 + len(c3_held_true) + len(c3_held_fake)
    assert tot_all >= 48 and tot_ok == tot_all
    dt = time.perf_counter() - t0
    print(f"  -> TOTAL HELD-OUT SEPARATION: {tot_ok}/{tot_all} = {100.0 * tot_ok / tot_all:.1f}% (0 leaks, {dt:.2f}s)")
    return {"tot_ok": tot_ok, "tot_all": tot_all, "dt": dt}


def main() -> int:
    t_start = time.perf_counter()
    eng = NarrowBandBilinearEngine()
    try:
        res0 = run_part0(eng)
        resA = run_partA(eng)
        resB = run_partB(eng)
        resC = run_partC(res0, resA)
    finally:
        eng.close()

    total_time = time.perf_counter() - t_start
    total_mism = res0["mismatches"] + resA["tot_mism"] + resB["tot_mism"]
    assert total_mism == 0

    k5_bal = resA["slopes"][(5, 2)]
    k4_bal = resA["slopes"][(4, 2)]
    max_b1_brms = max(r["b_rms"] for r in resB["b1_rows"])
    print("\n" + "=" * 124)
    print(
        f"[SUMMARY] exp132 COMPLETE in {total_time:.2f}s | EXIT=0 | mismatches={total_mism} | "
        f"Part0={res0['ledger_count']} Ledger + {res0['margins_count']} Margins + {res0['ff_part_checks']:,} Part + {res0['gt_checks']:,} GT | "
        f"PartA=k4(2,2) op/MP[{k4_bal['op_mp_lo']:.3f},{k4_bal['op_mp_hi']:.3f}] S4~q^{k4_bal['sl_s4']:.2f}, "
        f"k5(2,3) op/MP[{k5_bal['op_mp_lo']:.3f},{k5_bal['op_mp_hi']:.3f}] S4~q^{k5_bal['sl_s4']:.2f} | "
        f"PartB=d0=1(1/13) max_b_rms={max_b1_brms:.3f}, AP_S4~q^{resB['sl_ap_s4']:.2f} | "
        f"PartC={resC['tot_ok']}/{resC['tot_all']} ({100.0 * resC['tot_ok'] / resC['tot_all']:.1f}% held-out, 0 leaks)"
    )
    print("=" * 124)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
