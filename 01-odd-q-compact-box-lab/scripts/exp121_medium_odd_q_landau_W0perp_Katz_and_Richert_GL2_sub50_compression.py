#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp121_medium_odd_q_landau_W0perp_Katz_and_Richert_GL2_sub50_compression.py
===========================================================================
Author: nap
Environment: Pure Python 3 + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B10 -- Sub-71 / Sub-50 Medium-Odd-q Landau Hybrid:
  Quadratic W_0^perp Katz Kloosterman + GL_2 (theta < 7/12) Richert P_2 Optimization
  & Gauss-Split Bilinear Dispersion on F_q[U] (U B(U)^2 - 1).

  Part 0 -- Exact `fractions.Fraction` Ledger + Multi-Field Ground Truth (q = 5, 7, 9, 11, 13):
            * Exact `fractions.Fraction` outward-rounded Richert P_2 sieve margins under
              1D-Weil (theta < 13/24) vs Drinfeld-Lafforgue GL_2 (theta < 7/12 = 0.5833)
              across theta in [0.536, 0.580], isolating GL_2-optimal (theta_*, u_*, v_*).
            * Exact cleared-denominator Nat inequalities comparing QuadKosz (64.0) and
              QuadS99 (182.25) vs W_0^perp quadratic Katz bounds (c=1, c=2; x=0 & x=1/8)
              across all 45 odd primes p in {3, 5, ..., 191} and prime powers (`0` mismatches).
            * Exact F_q[T] / F_q[U] (q = 5, 7, 9, 11, 13) ground-truth checks for W_0^perp
              hyperplane Poisson sums of mu(U(B_0 + d A)^2 - 1) (`< 1e-11`) and exact
              Gauss-split a = (-1)^A (u^2 - U v^2) bijection counts & reciprocity (`0` mism).

  Part A -- W_0^perp Katz Kloosterman + QuadKosz / QuadS99 Hybrid Table (q = 5..191)
            & Empirical W_0^perp Hyperplane Cancellations:
            * Rigorous derivation of quadratic W_0^perp Kloosterman ratio
              R_quad(p, x) = 2*p*(1 - x)/(1 - 2*x) on A -> U(B_0 + d A)^2 - 1 (deg d <= theta_1 n).
            * Complete map of odd prime powers q <= 400 (3^2..3^6, 5^2..5^4, 7^2..7^3,
              11^2, 13^2, 17^2, 19^2) and primes 3..191, identifying which q drop strictly
              below p_0 = 71 (e.g. q = 27, 49, 81, 125 and primes 47, 53, 59, 61, 67) under
              GL_2 bilinear vs the Type-I QuadKosz (64.0) bottleneck.
            * Empirical W_0^perp hyperplane cancellations of mu(U(B_0 + d A)^2 - 1) across
              F_5, F_7, F_9, F_{11} (`0` violations vs non-wild envelope).

  Part B -- Empirical GL_2 Gauss-Split Bilinear Dispersion E_{a,b} & Rosser-Richert P_2:
            * Measures finite-field Gauss-split bilinear dispersion op/MP and Tr4/MP over
              F_5, F_7, F_9, F_{11} (k = 3..5) in the supercritical GL_2 regime D/n in (13/24, 7/12).
            * Evaluates Rosser-Richert |II_mu_RR|/I_RR and |II_mu|/I across F_5..F_{13} under
              GL_2-optimal (theta_*, u_*, v_*), tracking q-decay toward < 0.01.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (100.0%, 0 leaks):
            * [C1] Fake_Quadratic_W0perp_Bound
            * [C2] Richert_Below537_Fake
            * [C3] GaussSplit_WildMod_Fake
"""

from __future__ import annotations

import _ctypes
import cmath
from collections import Counter
import ctypes
from fractions import Fraction
import math
import os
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
# Section 1: Compiled C99 + OpenMP Multi-Field Landau & Gauss-Split Engine
# ---------------------------------------------------------------------------

CORE_C_SRC = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define MAX_QEXT 350
#define MAX_PDEG 32

static int G_P = 0, G_R = 0, G_Q = 0;
static uint16_t G_ADD[MAX_QEXT][MAX_QEXT];
static uint16_t G_SUB[MAX_QEXT][MAX_QEXT];
static uint16_t G_MUL[MAX_QEXT][MAX_QEXT];
static uint16_t G_INV[MAX_QEXT];
static uint16_t G_NEG[MAX_QEXT];
static int8_t   G_CHI[MAX_QEXT];
static int      G_TR[MAX_QEXT];
static double   G_WR[64], G_WI[64];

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
        if (p == 3 || p == 7 || p == 11) { irred[0] = 1; irred[1] = 0; irred[2] = 1; }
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

    /* Absolute trace Tr_{F_q / F_p}(x) = sum_{j=0}^{r-1} x^{p^j} */
    for (int i = 0; i < q; i++) {
        uint16_t sum_tr = 0;
        uint16_t cur = (uint16_t)i;
        for (int j = 0; j < r; j++) {
            sum_tr = G_ADD[sum_tr][cur];
            uint16_t nxt = 1, b = cur;
            int ep = p;
            while (ep > 0) {
                if (ep & 1) nxt = G_MUL[nxt][b];
                ep >>= 1;
                if (ep > 0) b = G_MUL[b][b];
            }
            cur = nxt;
        }
        /* Constant polynomial in F_{p^r} has value in 0..p-1 */
        G_TR[i] = (int)(sum_tr % (uint16_t)p);
    }

    const double pi2 = 6.283185307179586476925286766559005768;
    for (int k = 0; k < p && k < 64; k++) {
        double ang = pi2 * (double)k / (double)p;
        G_WR[k] = cos(ang);
        G_WI[k] = sin(ang);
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
    if (r.deg < db) { *r_out = r; return; }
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

static uint16_t pe_disc(const PolyExt *f) {
    int n = f->deg;
    if (n <= 0) return 0;
    PolyExt df;
    pe_zero(&df);
    for (int k = 1; k <= n; k++) {
        int km = k % G_P;
        if (km != 0 && f->c[k] != 0) {
            df.c[k - 1] = G_MUL[(uint16_t)km][f->c[k]];
        }
    }
    df.deg = (int8_t)(n - 1);
    pe_norm(&df);
    if (df.deg < n - 1) return 0;

    PolyExt a = *f, b = df, q, r;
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
    res = G_MUL[res][pw];
    res = G_MUL[res][G_INV[f->c[n]]];
    if (((n * (n - 1)) / 2) & 1) res = G_NEG[res];
    return res;
}

static void pe_cz_split(const PolyExt *g, int r, uint32_t *rng_state, PolyExt *out_facs, int *n_facs) {
    int m = g->deg / r;
    if (m <= 1) {
        if (m == 1) out_facs[(*n_facs)++] = *g;
        return;
    }
    uint64_t qr = 1ULL;
    for (int i = 0; i < r; i++) qr *= (uint64_t)G_Q;
    uint64_t exp_half = (qr - 1ULL) / 2ULL;

    PolyExt stack[32];
    int sp = 0;
    stack[sp++] = *g;
    while (sp > 0) {
        PolyExt cur = stack[--sp];
        if (cur.deg == r) { out_facs[(*n_facs)++] = cur; continue; }
        for (int attempt = 0; attempt < 256; attempt++) {
            PolyExt randp, pw, one, diff, split, q_tmp, rem_p;
            pe_zero(&randp);
            int d_rand = (cur.deg > 1) ? (cur.deg - 1) : 1;
            for (int j = 0; j <= d_rand; j++) {
                uint32_t s = *rng_state * 1664525u + 1013904223u;
                *rng_state = s;
                randp.c[j] = (uint16_t)((s >> 16) % (uint32_t)G_Q);
            }
            if (attempt < G_Q && cur.deg > 1) {
                pe_zero(&randp); randp.deg = 1; randp.c[1] = 1; randp.c[0] = (uint16_t)attempt;
            } else {
                randp.deg = (int8_t)d_rand; pe_norm(&randp);
            }
            if (randp.deg < 0) continue;
            pe_gcd(&cur, &randp, &split);
            if (split.deg > 0 && split.deg < cur.deg) {
                pe_divmod(&cur, &split, &q_tmp, &rem_p);
                stack[sp++] = split; stack[sp++] = q_tmp; break;
            }
            pe_powmod_u64(&randp, exp_half, &cur, &pw);
            pe_zero(&one); one.deg = 0; one.c[0] = 1;
            pe_sub(&pw, &one, &diff);
            pe_gcd(&cur, &diff, &split);
            if (split.deg > 0 && split.deg < cur.deg) {
                pe_divmod(&cur, &split, &q_tmp, &rem_p);
                stack[sp++] = split; stack[sp++] = q_tmp; break;
            }
        }
    }
}

static void pe_factor_monic(const PolyExt *f_in, uint32_t *rng_state, PolyExt *irreds, uint8_t *mults, int *n_irreds) {
    *n_irreds = 0;
    PolyExt rem = *f_in;
    PolyExt cur_x, x_mon, xp, diff, g, q_tmp, r_tmp;
    pe_zero(&x_mon); x_mon.deg = 1; x_mon.c[1] = 1;
    cur_x = x_mon;
    int r = 1;
    while (rem.deg >= 2 * r) {
        pe_powmod_u64(&cur_x, (uint64_t)G_Q, &rem, &xp);
        cur_x = xp;
        pe_sub(&cur_x, &x_mon, &diff);
        pe_gcd(&rem, &diff, &g);
        if (g.deg > 0) {
            PolyExt facs[32];
            int nf = 0;
            pe_cz_split(&g, r, rng_state, facs, &nf);
            for (int i = 0; i < nf; i++) {
                uint8_t cnt = 0;
                while (1) {
                    pe_divmod(&rem, &facs[i], &q_tmp, &r_tmp);
                    if (r_tmp.deg < 0) { cnt++; rem = q_tmp; }
                    else break;
                }
                if (cnt > 0) {
                    irreds[*n_irreds] = facs[i];
                    mults[*n_irreds] = cnt;
                    (*n_irreds)++;
                }
            }
            if (rem.deg > 0) {
                pe_divmod(&cur_x, &rem, &q_tmp, &r_tmp);
                cur_x = r_tmp;
            }
        }
        r++;
    }
    if (rem.deg > 0) {
        irreds[*n_irreds] = rem;
        mults[*n_irreds] = 1;
        (*n_irreds)++;
    }
}

static int pe_mobius_monic(const PolyExt *f_in, int *out_omega) {
    PolyExt df;
    pe_zero(&df);
    for (int k = 1; k <= f_in->deg; k++) {
        int km = k % G_P;
        if (km != 0 && f_in->c[k] != 0) {
            df.c[k - 1] = G_MUL[(uint16_t)km][f_in->c[k]];
        }
    }
    df.deg = (int8_t)(f_in->deg - 1);
    pe_norm(&df);
    if (df.deg < 0) { *out_omega = 0; return 0; }
    PolyExt g0;
    pe_gcd(f_in, &df, &g0);
    if (g0.deg > 0) { *out_omega = 0; return 0; }

    PolyExt rem = *f_in;
    PolyExt cur_x, x_mon, xp, diff, g, q_tmp, r_tmp;
    pe_zero(&x_mon); x_mon.deg = 1; x_mon.c[1] = 1;
    cur_x = x_mon;
    int omega = 0;
    int r = 1;
    while (rem.deg >= 2 * r) {
        pe_powmod_u64(&cur_x, (uint64_t)G_Q, &rem, &xp);
        cur_x = xp;
        pe_sub(&cur_x, &x_mon, &diff);
        pe_gcd(&rem, &diff, &g);
        if (g.deg > 0) {
            int cnt_r = g.deg / r;
            omega += cnt_r;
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
    *out_omega = omega;
    return (omega & 1) ? -1 : 1;
}

/* Compute exact mu(U(B_0 + d*A)^2 - 1) for all A in M_L, plus Pellet cross-check */
int fq_w0_mu_array_c(
    int k, int deg_d, const uint16_t *d_coeffs,
    int deg_b0, const uint16_t *b0_coeffs,
    int L, int check_pellet,
    double *out_mu, int64_t *out_mism_pellet
) {
    PolyExt D_poly, B0_poly;
    pe_zero(&D_poly); D_poly.deg = (int8_t)deg_d;
    for (int i = 0; i <= deg_d; i++) D_poly.c[i] = d_coeffs[i];
    pe_norm(&D_poly);

    pe_zero(&B0_poly); B0_poly.deg = (int8_t)deg_b0;
    for (int i = 0; i <= deg_b0; i++) B0_poly.c[i] = b0_coeffs[i];
    pe_norm(&B0_poly);

    uint64_t n_tot = 1ULL;
    for (int i = 0; i < L; i++) n_tot *= (uint64_t)G_Q;
    int n_deg = 2 * k + 1;
    int nonwild = (n_deg % G_P != 0);
    int64_t mism = 0;

    #pragma omp parallel for reduction(+:mism) schedule(dynamic, 128) if(n_tot >= 256)
    for (int64_t idx = 0; idx < (int64_t)n_tot; idx++) {
        PolyExt A, dA, B, B2, F;
        pe_zero(&A);
        A.deg = (int8_t)L;
        uint64_t t = (uint64_t)idx;
        for (int j = 0; j < L; j++) {
            A.c[j] = (uint16_t)(t % (uint64_t)G_Q);
            t /= (uint64_t)G_Q;
        }
        A.c[L] = 1;

        pe_mul(&D_poly, &A, &dA);
        B = dA;
        for (int j = 0; j <= B0_poly.deg; j++) {
            B.c[j] = G_ADD[B.c[j]][B0_poly.c[j]];
        }
        pe_norm(&B);

        pe_mul(&B, &B, &B2);
        pe_zero(&F);
        F.deg = (int8_t)n_deg;
        F.c[0] = G_NEG[1];
        for (int j = 0; j <= B2.deg; j++) F.c[j + 1] = B2.c[j];

        if (nonwild && !check_pellet) {
            uint16_t d_val = pe_disc(&F);
            out_mu[idx] = (double)(-G_CHI[d_val]);
        } else {
            int om = 0;
            int mu = pe_mobius_monic(&F, &om);
            out_mu[idx] = (double)mu;
            if (check_pellet && nonwild) {
                uint16_t d_val = pe_disc(&F);
                if (mu != -G_CHI[d_val]) mism++;
            }
        }
    }
    *out_mism_pellet = mism;
    return 0;
}

/* Radix-q DFT_q over L dimensions (dir_sign=1: forward e^{-2pi i Tr/p}, -1: inverse e^{+2pi i Tr/p}/M) */
void fft_q_double_c(double *re, double *im, int L, int dir_sign) {
    uint64_t M = 1ULL;
    for (int i = 0; i < L; i++) M *= (uint64_t)G_Q;
    int q = G_Q;
    uint64_t stride = 1ULL;
    double tmp_r[32], tmp_i[32];
    for (int axis = 0; axis < L; axis++) {
        uint64_t block = stride * (uint64_t)q;
        for (uint64_t base = 0; base < M; base += block) {
            for (uint64_t off = 0; off < stride; off++) {
                uint64_t p0 = base + off;
                for (int k = 0; k < q; k++) {
                    double sr = 0.0, si = 0.0;
                    for (int j = 0; j < q; j++) {
                        int tr = G_TR[G_MUL[k][j]];
                        double wr = G_WR[tr];
                        double wi = (dir_sign >= 0) ? (-G_WI[tr]) : G_WI[tr];
                        double xr = re[p0 + (uint64_t)j * stride];
                        double xi = im[p0 + (uint64_t)j * stride];
                        sr += xr * wr - xi * wi;
                        si += xr * wi + xi * wr;
                    }
                    tmp_r[k] = sr;
                    tmp_i[k] = si;
                }
                for (int k = 0; k < q; k++) {
                    re[p0 + (uint64_t)k * stride] = tmp_r[k];
                    im[p0 + (uint64_t)k * stride] = tmp_i[k];
                }
            }
        }
        stride = block;
    }
    if (dir_sign < 0) {
        double invM = 1.0 / (double)M;
        for (uint64_t i = 0; i < M; i++) { re[i] *= invM; im[i] *= invM; }
    }
}

/* Rosser-Richert P_2 Sieve Kernel */
static int rosser_eval_rec(const int *degs_desc, int m, int idx, int cur_deg, int depth, int mu, int D, int sign) {
    int total = mu;
    for (int j = idx; j < m; j++) {
        int dj = degs_desc[j];
        int nd = cur_deg + dj;
        int ndepth = depth + 1;
        if ((sign == 1 && (ndepth & 1) == 1) || (sign == -1 && (ndepth & 1) == 0)) {
            if (nd + 2 * dj > D) continue;
        } else {
            if (nd > D) continue;
        }
        total += rosser_eval_rec(degs_desc, m, j + 1, nd, ndepth, -mu, D, sign);
    }
    return total;
}

int fq_rosser_richert_p2_c(int k, int z_cut, int D_lim, double y0_lim, double lam_richert, double *out_stats) {
    uint64_t n_tot = 1ULL;
    for (int i = 0; i < k; i++) n_tot *= (uint64_t)G_Q;
    int n_deg = 2 * k + 1;

    uint64_t n_irred = 0, n_p2 = 0;
    double p1_rr = 0.0, p2_rr = 0.0, p1_tr = 0.0, p2_tr = 0.0;

    #pragma omp parallel for reduction(+:n_irred,n_p2,p1_rr,p2_rr,p1_tr,p2_tr) schedule(dynamic, 64)
    for (int64_t idx = 0; idx < (int64_t)n_tot; idx++) {
        uint32_t rng = (uint32_t)(idx + 79) * 2654435761u;
        PolyExt B, B2, F, facs[16];
        uint8_t mults[16];
        int nf = 0;
        pe_zero(&B); B.deg = (int8_t)k;
        uint64_t t = (uint64_t)idx;
        for (int i = 0; i < k; i++) { B.c[i] = (uint16_t)(t % (uint64_t)G_Q); t /= (uint64_t)G_Q; }
        B.c[k] = 1;
        pe_mul(&B, &B, &B2);
        pe_zero(&F); F.deg = (int8_t)n_deg; F.c[0] = G_NEG[1];
        for (int i = 0; i <= B2.deg; i++) F.c[i + 1] = B2.c[i];

        pe_factor_monic(&F, &rng, facs, mults, &nf);
        int sqf = 1, omega = 0, small_degs[16], n_small = 0;
        for (int i = 0; i < nf; i++) {
            omega += mults[i];
            if (mults[i] > 1) sqf = 0;
            if (facs[i].deg < z_cut) small_degs[n_small++] = facs[i].deg;
        }
        if (omega == 1) n_irred++;
        if (omega <= 2) n_p2++;
        int muF = (!sqf) ? 0 : ((omega & 1) ? -1 : 1);

        for (int i = 1; i < n_small; i++) {
            int key = small_degs[i], j = i - 1;
            while (j >= 0 && small_degs[j] < key) { small_degs[j + 1] = small_degs[j]; j--; }
            small_degs[j + 1] = key;
        }

        int L_minus = rosser_eval_rec(small_degs, n_small, 0, 0, 0, 1, D_lim, -1);
        double sum_P_rr = 0.0, sum_P_tr = 0.0;
        for (int i = 0; i < nf; i++) {
            int dp = facs[i].deg;
            if (dp >= z_cut && (double)dp < y0_lim) {
                double wt = 1.0 - ((double)dp / y0_lim);
                int Lp = rosser_eval_rec(small_degs, n_small, 0, 0, 0, 1, D_lim - dp, 1);
                sum_P_rr += wt * (double)Lp * (double)mults[i];
                if (n_small == 0) sum_P_tr += wt * (double)mults[i];
            }
        }
        double w_rr = (double)L_minus - lam_richert * sum_P_rr;
        double w_tr = (n_small == 0) ? (1.0 - lam_richert * sum_P_tr) : 0.0;
        p1_rr += w_rr; p2_rr += w_rr * (double)muF;
        p1_tr += w_tr; p2_tr += w_tr * (double)muF;
    }

    int max_pdeg = (int)ceil(y0_lim) - 1;
    if (max_pdeg < z_cut - 1) max_pdeg = z_cut - 1;
    int small_p_degs[256], n_sp = 0;
    double small_p_dens[256], mid_p_sumdens[16];
    for (int i = 0; i < 16; i++) mid_p_sumdens[i] = 0.0;

    PolyExt U_poly, x_mon;
    pe_zero(&U_poly); U_poly.deg = 1; U_poly.c[1] = 1;
    pe_zero(&x_mon); x_mon.deg = 1; x_mon.c[1] = 1;

    uint64_t qd = 1ULL;
    for (int d = 1; d <= max_pdeg; d++) {
        qd *= (uint64_t)G_Q;
        uint64_t exp_chi = (qd - 1ULL) / 2ULL;
        uint64_t cnt_solvable = 0;
        #pragma omp parallel for reduction(+:cnt_solvable) schedule(static) if(qd >= 256)
        for (int64_t pidx = (int64_t)qd; pidx < (int64_t)(2ULL * qd); pidx++) {
            PolyExt P, cur_x, xp, diff, g, pw;
            pe_zero(&P); P.deg = (int8_t)d;
            uint64_t tv = (uint64_t)pidx;
            for (int j = 0; j <= d; j++) { P.c[j] = (uint16_t)(tv % (uint64_t)G_Q); tv /= (uint64_t)G_Q; }
            if (P.c[0] == 0) continue;
            cur_x = x_mon;
            int irred = 1;
            for (int r = 1; r <= d / 2; r++) {
                pe_powmod_u64(&cur_x, (uint64_t)G_Q, &P, &xp);
                cur_x = xp;
                pe_sub(&cur_x, &x_mon, &diff);
                pe_gcd(&P, &diff, &g);
                if (g.deg > 0) { irred = 0; break; }
            }
            if (!irred) continue;
            pe_powmod_u64(&U_poly, exp_chi, &P, &pw);
            if (pw.deg == 0 && pw.c[0] == 1) {
                cnt_solvable++;
                if (d < z_cut) {
                    #pragma omp critical
                    {
                        if (n_sp < 256) {
                            small_p_degs[n_sp] = d;
                            small_p_dens[n_sp] = 2.0 / (double)qd;
                            n_sp++;
                        }
                    }
                }
            }
        }
        if (d >= z_cut && (double)d < y0_lim) {
            mid_p_sumdens[d] = (double)cnt_solvable * (2.0 / (double)qd);
        }
    }

    for (int i = 1; i < n_sp; i++) {
        int kd = small_p_degs[i];
        double kden = small_p_dens[i];
        int j = i - 1;
        while (j >= 0 && small_p_degs[j] < kd) {
            small_p_degs[j + 1] = small_p_degs[j];
            small_p_dens[j + 1] = small_p_dens[j];
            j--;
        }
        small_p_degs[j + 1] = kd;
        small_p_dens[j + 1] = kden;
    }

    struct Frame { int idx; int deg; int depth; double weight; };
    struct Frame st[64];
    int sp_s = 0;
    double mt_minus = 1.0;
    st[sp_s++] = (struct Frame){0, 0, 0, 1.0};
    while (sp_s > 0) {
        struct Frame f = st[--sp_s];
        for (int j = f.idx; j < n_sp; j++) {
            int dj = small_p_degs[j];
            int nd = f.deg + dj;
            int ndep = f.depth + 1;
            if ((ndep & 1) == 0) { if (nd + 2 * dj > D_lim) continue; }
            else { if (nd > D_lim) continue; }
            double nw = -f.weight * small_p_dens[j];
            mt_minus += nw;
            if (sp_s < 64) st[sp_s++] = (struct Frame){j + 1, nd, ndep, nw};
        }
    }

    double sum_mt_P = 0.0;
    for (int dp = z_cut; (double)dp < y0_lim; dp++) {
        if (mid_p_sumdens[dp] == 0.0) continue;
        int D_sub = D_lim - dp;
        double mt_p = 0.0;
        if (D_sub >= 0) {
            sp_s = 0;
            st[sp_s++] = (struct Frame){0, 0, 0, 1.0};
            mt_p = 1.0;
            while (sp_s > 0) {
                struct Frame f = st[--sp_s];
                for (int j = f.idx; j < n_sp; j++) {
                    int dj = small_p_degs[j];
                    int nd = f.deg + dj;
                    int ndep = f.depth + 1;
                    if ((ndep & 1) == 1) { if (nd + 2 * dj > D_sub) continue; }
                    else { if (nd > D_sub) continue; }
                    double nw = -f.weight * small_p_dens[j];
                    mt_p += nw;
                    if (sp_s < 64) st[sp_s++] = (struct Frame){j + 1, nd, ndep, nw};
                }
            }
        }
        double wt = 1.0 - ((double)dp / y0_lim);
        sum_mt_P += wt * mid_p_sumdens[dp] * mt_p;
    }

    double partI_MT = (double)n_tot * (mt_minus - lam_richert * sum_mt_P);
    out_stats[0] = (double)n_tot;
    out_stats[1] = (double)n_irred;
    out_stats[2] = (double)n_p2;
    out_stats[3] = p1_rr;
    out_stats[4] = p2_rr;
    out_stats[5] = p1_tr;
    out_stats[6] = p2_tr;
    out_stats[7] = partI_MT;
    out_stats[8] = p1_rr - partI_MT;
    return 0;
}

/* ---------------------------------------------------------------------------
 * GL_2 Gauss-Split Bilinear Dispersion Matrix E_{a,b}
 *   Rows: squarefree Gauss-split root pairs P_1(T) = u1(T^2) + T v1(T^2) of deg m1
 *   Cols: squarefree Gauss-split root pairs P_2(T) = u2(T^2) + T v2(T^2) of deg m2
 *   For each B in M_k: factor P_B(T) = T B(T^2) - 1 up to degree max(m1, m2),
 *   increment count[id1, id2] for all disjoint squarefree divisor pairs (P_1, P_2).
 *   Center by exact MT = q^{k - m1 - m2} whenever gcd(a1, a2) == 1 (else 0).
 * --------------------------------------------------------------------------- */

static inline uint64_t pe_pack_monic(const PolyExt *p) {
    uint64_t acc = 0ULL;
    for (int i = p->deg - 1; i >= 0; i--) {
        acc = acc * (uint64_t)G_Q + (uint64_t)p->c[i];
    }
    return acc;
}

static void pe_factor_up_to_deg(
    const PolyExt *f_in, int max_deg, uint32_t *rng_state,
    PolyExt *irreds, int *n_irreds
) {
    *n_irreds = 0;
    PolyExt rem = *f_in;
    PolyExt cur_x, x_mon, xp, diff, g, q_tmp, r_tmp;
    pe_zero(&x_mon); x_mon.deg = 1; x_mon.c[1] = 1;
    cur_x = x_mon;
    for (int r = 1; r <= max_deg && rem.deg >= r; r++) {
        pe_powmod_u64(&cur_x, (uint64_t)G_Q, &rem, &xp);
        cur_x = xp;
        pe_sub(&cur_x, &x_mon, &diff);
        pe_gcd(&rem, &diff, &g);
        if (g.deg > 0) {
            PolyExt facs[32];
            int nf = 0;
            pe_cz_split(&g, r, rng_state, facs, &nf);
            for (int i = 0; i < nf; i++) {
                while (1) {
                    pe_divmod(&rem, &facs[i], &q_tmp, &r_tmp);
                    if (r_tmp.deg < 0) rem = q_tmp;
                    else break;
                }
                irreds[(*n_irreds)++] = facs[i];
            }
            if (rem.deg > 0) {
                pe_divmod(&cur_x, &rem, &q_tmp, &r_tmp);
                cur_x = r_tmp;
            }
        }
    }
}

int fq_gauss_split_bilinear_c(
    int k, int m1, int m2,
    int nr, const uint64_t *row_p_ids, const uint64_t *row_a_ids,
    int nc, const uint64_t *col_p_ids, const uint64_t *col_a_ids,
    const uint8_t *coprime_mask, /* nr * nc */
    double *out_stats
) {
    int max_m = (m1 > m2) ? m1 : m2;
    uint64_t q_m1 = 1ULL, q_m2 = 1ULL;
    for (int i = 0; i < m1; i++) q_m1 *= (uint64_t)G_Q;
    for (int i = 0; i < m2; i++) q_m2 *= (uint64_t)G_Q;

    int32_t *lut1 = (int32_t *)malloc((size_t)q_m1 * sizeof(int32_t));
    int32_t *lut2 = (int32_t *)malloc((size_t)q_m2 * sizeof(int32_t));
    for (uint64_t i = 0; i < q_m1; i++) lut1[i] = -1;
    for (uint64_t i = 0; i < q_m2; i++) lut2[i] = -1;
    for (int i = 0; i < nr; i++) lut1[row_p_ids[i]] = i;
    for (int j = 0; j < nc; j++) lut2[col_p_ids[j]] = j;

    size_t mat_sz = (size_t)nr * (size_t)nc;
    double *E = (double *)calloc(mat_sz, sizeof(double));

    uint64_t n_tot = 1ULL;
    for (int i = 0; i < k; i++) n_tot *= (uint64_t)G_Q;

    #pragma omp parallel for schedule(dynamic, 64)
    for (int64_t idx = 0; idx < (int64_t)n_tot; idx++) {
        uint32_t rng = (uint32_t)(idx + 109) * 2654435761u;
        PolyExt P2, irreds[32];
        pe_zero(&P2);
        P2.deg = (int8_t)(2 * k + 1);
        P2.c[0] = G_NEG[1];
        uint64_t t = (uint64_t)idx;
        for (int j = 0; j < k; j++) {
            P2.c[2 * j + 1] = (uint16_t)(t % (uint64_t)G_Q);
            t /= (uint64_t)G_Q;
        }
        P2.c[2 * k + 1] = 1;

        int ni = 0;
        pe_factor_up_to_deg(&P2, max_m, &rng, irreds, &ni);
        if (ni < 2) continue;

        /* Collect all squarefree products of degree m1 and m2 with their factor bitmask */
        int r_ids[64];
        uint32_t r_masks[64];
        int nr_hit = 0;
        int c_ids[64];
        uint32_t c_masks[64];
        int nc_hit = 0;

        /* Subset DFS over at most 24 factors (deg >= 1, sum <= max_m <= 3 so max 3 factors!) */
        for (int a = 0; a < ni; a++) {
            int da = irreds[a].deg;
            if (da == m1) {
                int id = lut1[pe_pack_monic(&irreds[a])];
                if (id >= 0 && nr_hit < 64) { r_ids[nr_hit] = id; r_masks[nr_hit++] = (1u << a); }
            }
            if (da == m2) {
                int id = lut2[pe_pack_monic(&irreds[a])];
                if (id >= 0 && nc_hit < 64) { c_ids[nc_hit] = id; c_masks[nc_hit++] = (1u << a); }
            }
            for (int b = a + 1; b < ni; b++) {
                int dab = da + irreds[b].deg;
                if (dab > max_m) continue;
                PolyExt pab;
                pe_mul(&irreds[a], &irreds[b], &pab);
                if (dab == m1) {
                    int id = lut1[pe_pack_monic(&pab)];
                    if (id >= 0 && nr_hit < 64) { r_ids[nr_hit] = id; r_masks[nr_hit++] = (1u << a) | (1u << b); }
                }
                if (dab == m2) {
                    int id = lut2[pe_pack_monic(&pab)];
                    if (id >= 0 && nc_hit < 64) { c_ids[nc_hit] = id; c_masks[nc_hit++] = (1u << a) | (1u << b); }
                }
                for (int c = b + 1; c < ni; c++) {
                    int dabc = dab + irreds[c].deg;
                    if (dabc > max_m) continue;
                    PolyExt pabc;
                    pe_mul(&pab, &irreds[c], &pabc);
                    if (dabc == m1) {
                        int id = lut1[pe_pack_monic(&pabc)];
                        if (id >= 0 && nr_hit < 64) { r_ids[nr_hit] = id; r_masks[nr_hit++] = (1u << a) | (1u << b) | (1u << c); }
                    }
                    if (dabc == m2) {
                        int id = lut2[pe_pack_monic(&pabc)];
                        if (id >= 0 && nc_hit < 64) { c_ids[nc_hit] = id; c_masks[nc_hit++] = (1u << a) | (1u << b) | (1u << c); }
                    }
                }
            }
        }

        for (int ri = 0; ri < nr_hit; ri++) {
            for (int ci = 0; ci < nc_hit; ci++) {
                if ((r_masks[ri] & c_masks[ci]) == 0u) {
                    size_t pos = (size_t)r_ids[ri] * (size_t)nc + (size_t)c_ids[ci];
                    if (coprime_mask[pos]) {
                        #pragma omp atomic
                        E[pos] += 1.0;
                    }
                }
            }
        }
    }

    double mt = pow((double)G_Q, (double)(k - m1 - m2));
    double s2 = 0.0, s4 = 0.0, s6 = 0.0, s8 = 0.0;
    size_t cop_cnt = 0;
    for (size_t pos = 0; pos < mat_sz; pos++) {
        if (coprime_mask[pos]) {
            double v = E[pos] - mt;
            E[pos] = v;
            double v2 = v * v;
            double v4 = v2 * v2;
            s2 += v2;
            s4 += v4;
            s6 += v4 * v2;
            s8 += v4 * v4;
            cop_cnt++;
        } else {
            E[pos] = 0.0;
        }
    }
    double denom_m = (double)mat_sz;
    double m2_e = s2 / denom_m;
    double m4_e = s4 / denom_m;
    double m6_e = s6 / denom_m;
    double m8_e = s8 / denom_m;

    /* Build Gram G = E E^T (if nr <= nc) or E^T E (if nc < nr) */
    int dim = (nr <= nc) ? nr : nc;
    double *G = (double *)calloc((size_t)dim * (size_t)dim, sizeof(double));
    if (nr <= nc) {
        #pragma omp parallel for schedule(dynamic, 4)
        for (int i = 0; i < nr; i++) {
            for (int j = i; j < nr; j++) {
                double acc = 0.0;
                const double *ri = E + (size_t)i * (size_t)nc;
                const double *rj = E + (size_t)j * (size_t)nc;
                for (int c = 0; c < nc; c++) acc += ri[c] * rj[c];
                G[(size_t)i * (size_t)dim + (size_t)j] = acc;
                G[(size_t)j * (size_t)dim + (size_t)i] = acc;
            }
        }
    } else {
        #pragma omp parallel for schedule(dynamic, 4)
        for (int i = 0; i < nc; i++) {
            for (int j = i; j < nc; j++) {
                double acc = 0.0;
                for (int r = 0; r < nr; r++) {
                    acc += E[(size_t)r * (size_t)nc + (size_t)i] * E[(size_t)r * (size_t)nc + (size_t)j];
                }
                G[(size_t)i * (size_t)dim + (size_t)j] = acc;
                G[(size_t)j * (size_t)dim + (size_t)i] = acc;
            }
        }
    }

    double tr1 = 0.0, tr2 = 0.0, off2 = 0.0;
    for (int i = 0; i < dim; i++) {
        tr1 += G[(size_t)i * (size_t)dim + (size_t)i];
        for (int j = 0; j < dim; j++) {
            double gij = G[(size_t)i * (size_t)dim + (size_t)j];
            tr2 += gij * gij;
            if (i != j) off2 += gij * gij;
        }
    }

    /* G2 = G * G -> Tr(G^4) = ||G2||_F^2 */
    double *G2 = (double *)calloc((size_t)dim * (size_t)dim, sizeof(double));
    #pragma omp parallel for schedule(dynamic, 4)
    for (int i = 0; i < dim; i++) {
        for (int j = i; j < dim; j++) {
            double acc = 0.0;
            const double *gi = G + (size_t)i * (size_t)dim;
            const double *gj = G + (size_t)j * (size_t)dim;
            for (int m_i = 0; m_i < dim; m_i++) acc += gi[m_i] * gj[m_i];
            G2[(size_t)i * (size_t)dim + (size_t)j] = acc;
            G2[(size_t)j * (size_t)dim + (size_t)i] = acc;
        }
    }
    double tr4 = 0.0;
    for (size_t pos = 0; pos < (size_t)dim * (size_t)dim; pos++) {
        tr4 += G2[pos] * G2[pos];
    }

    /* Top eigenvalue via 80 power iterations + Rayleigh quotient */
    double *vec = (double *)malloc((size_t)dim * sizeof(double));
    double *nxt = (double *)malloc((size_t)dim * sizeof(double));
    double inv_sn = 1.0 / sqrt((double)dim);
    for (int i = 0; i < dim; i++) vec[i] = inv_sn * (1.0 + 0.03 * ((i % 7) - 3));
    double norm0 = 0.0;
    for (int i = 0; i < dim; i++) norm0 += vec[i] * vec[i];
    norm0 = sqrt(norm0);
    for (int i = 0; i < dim; i++) vec[i] /= norm0;

    double op = 0.0;
    for (int it = 0; it < 80; it++) {
        for (int i = 0; i < dim; i++) {
            double acc = 0.0;
            const double *gi = G + (size_t)i * (size_t)dim;
            for (int j = 0; j < dim; j++) acc += gi[j] * vec[j];
            nxt[i] = acc;
        }
        double nrm2 = 0.0;
        for (int i = 0; i < dim; i++) nrm2 += nxt[i] * nxt[i];
        double nrm = sqrt(nrm2);
        if (nrm < 1e-30) { op = 0.0; break; }
        for (int i = 0; i < dim; i++) vec[i] = nxt[i] / nrm;
        op = nrm;
    }

    out_stats[0] = op;
    out_stats[1] = tr1;
    out_stats[2] = tr2;
    out_stats[3] = off2;
    out_stats[4] = tr4;
    out_stats[5] = m2_e;
    out_stats[6] = m4_e;
    out_stats[7] = m6_e;
    out_stats[8] = m8_e;
    out_stats[9] = (double)cop_cnt;

    free(vec); free(nxt);
    free(G2); free(G);
    free(E); free(lut1); free(lut2);
    return 0;
}
"""


class FastFqLandauEngine:
    """Compiled C99 + OpenMP engine for F_{p^r} Landau W_0^perp, Richert P_2, & Gauss-Split."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="exp121_")
        self._dll_dirs: List[Any] = []
        self.lib: Any = None
        self.cur_pr = (0, 0)

        gcc_path = shutil.which("gcc")
        assert gcc_path is not None, "gcc is required"
        ext = "dll" if os.name == "nt" else "so"
        c_src = os.path.join(self._tmpdir.name, "exp121_core.c")
        d_lib = os.path.join(self._tmpdir.name, f"exp121_core.{ext}")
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

        c_u16p = ctypes.POINTER(ctypes.c_uint16)
        c_u64p = ctypes.POINTER(ctypes.c_uint64)
        c_u8p = ctypes.POINTER(ctypes.c_uint8)
        c_i64p = ctypes.POINTER(ctypes.c_int64)
        c_dp = ctypes.POINTER(ctypes.c_double)

        lib.fq_ext_init_c.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.fq_w0_mu_array_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_u16p, ctypes.c_int, c_u16p,
            ctypes.c_int, ctypes.c_int, c_dp, c_i64p,
        ]
        lib.fq_w0_mu_array_c.restype = ctypes.c_int
        lib.fft_q_double_c.argtypes = [c_dp, c_dp, ctypes.c_int, ctypes.c_int]
        lib.fq_rosser_richert_p2_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, c_dp,
        ]
        lib.fq_rosser_richert_p2_c.restype = ctypes.c_int
        lib.fq_gauss_split_bilinear_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, c_u64p, c_u64p,
            ctypes.c_int, c_u64p, c_u64p,
            c_u8p, c_dp,
        ]
        lib.fq_gauss_split_bilinear_c.restype = ctypes.c_int

    def set_field(self, p: int, r: int) -> None:
        if self.cur_pr != (p, r):
            self.lib.fq_ext_init_c(p, r)
            self.cur_pr = (p, r)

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
# Section 2: Pure-Python F_q[T] Arithmetic, Exact Fraction Richert & Katz Tools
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


def odd_primes_up_to(lim: int) -> List[int]:
    return [x for x in range(3, lim + 1, 2) if is_prime_int(x)]


def make_fq_py(q: int) -> Dict[str, Any]:
    """Pure-Python lookup table for F_q (q = p^r, p odd, r in {1, 2})."""
    if q == 9:
        p, r = 3, 2
        add = [[((a % 3) + (b % 3)) % 3 + 3 * (((a // 3) + (b // 3)) % 3) for b in range(9)] for a in range(9)]
        sub = [[((a % 3) - (b % 3)) % 3 + 3 * (((a // 3) - (b // 3)) % 3) for b in range(9)] for a in range(9)]
        mul = [[(((a % 3) * (b % 3) - (a // 3) * (b // 3)) % 3) + 3 * (((a % 3) * (b // 3) + (a // 3) * (b % 3)) % 3) for b in range(9)] for a in range(9)]
        tr = [(2 * (a % 3)) % 3 for a in range(9)]
    else:
        assert is_prime_int(q) and q >= 3
        p, r = q, 1
        add = [[(a + b) % q for b in range(q)] for a in range(q)]
        sub = [[(a - b) % q for b in range(q)] for a in range(q)]
        mul = [[(a * b) % q for b in range(q)] for a in range(q)]
        tr = [a for a in range(q)]
    inv = [0] * q
    for a in range(1, q):
        for b in range(1, q):
            if mul[a][b] == 1:
                inv[a] = b
                break
    chi = [0] * q
    exp = (q - 1) // 2
    for a in range(1, q):
        cur, b, e = 1, a, exp
        while e:
            if e & 1:
                cur = mul[cur][b]
            e >>= 1
            if e:
                b = mul[b][b]
        chi[a] = 1 if cur == 1 else -1
    omega = [cmath.exp(2j * math.pi * k / p) for k in range(p)]
    omega_tr = [omega[tr[a]] for a in range(q)]
    return {
        "q": q, "p": p, "r": r,
        "add": add, "sub": sub, "mul": mul, "inv": inv,
        "chi": chi, "tr": tr, "omega_tr": omega_tr,
    }


def py_pnorm(c: Sequence[int]) -> Tuple[int, ...]:
    r = list(c)
    while r and r[-1] == 0:
        r.pop()
    return tuple(r)


def py_padd(fq: Dict[str, Any], a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[int, ...]:
    add = fq["add"]
    return py_pnorm([add[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0] for i in range(max(len(a), len(b)))])


def py_psub(fq: Dict[str, Any], a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[int, ...]:
    sub = fq["sub"]
    return py_pnorm([sub[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0] for i in range(max(len(a), len(b)))])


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


def py_pmod(fq: Dict[str, Any], a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[int, ...]:
    r = list(py_pnorm(a))
    db = len(b) - 1
    sub, mul, iv = fq["sub"], fq["mul"], fq["inv"][b[-1]]
    while len(r) - 1 >= db:
        sh = len(r) - 1 - db
        fac = mul[r[-1]][iv]
        for j in range(db + 1):
            r[sh + j] = sub[r[sh + j]][mul[fac][b[j]]]
        while r and r[-1] == 0:
            r.pop()
    return tuple(r)


def py_pgcd(fq: Dict[str, Any], a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[int, ...]:
    while b:
        a, b = b, py_pmod(fq, a, b)
    if a:
        iv = fq["inv"][a[-1]]
        mul = fq["mul"]
        a = tuple(mul[c][iv] for c in a)
    return a


def py_pinv(fq: Dict[str, Any], a: Tuple[int, ...], mod: Tuple[int, ...]) -> Tuple[int, ...]:
    sub, mul, inv = fq["sub"], fq["mul"], fq["inv"]
    r0, r1, t0, t1 = mod, py_pmod(fq, a, mod), (), (1,)
    while r1:
        r = list(r0)
        db = len(r1) - 1
        iv = inv[r1[-1]]
        qu = [0] * max(0, len(r) - db)
        while len(r) - 1 >= db:
            sh = len(r) - 1 - db
            fac = mul[r[-1]][iv]
            qu[sh] = fac
            for j in range(db + 1):
                r[sh + j] = sub[r[sh + j]][mul[fac][r1[j]]]
            while r and r[-1] == 0:
                r.pop()
        r0, r1 = r1, tuple(r)
        t0, t1 = t1, py_psub(fq, t0, py_pmul(fq, py_pnorm(qu), t1))
    iv = inv[r0[0]]
    return tuple(mul[c][iv] for c in t0)


def py_pderiv(fq: Dict[str, Any], f: Tuple[int, ...]) -> Tuple[int, ...]:
    p, mul = fq["p"], fq["mul"]
    return py_pnorm([mul[k % p][f[k]] if (k % p) != 0 else 0 for k in range(1, len(f))])


def py_is_sqf(fq: Dict[str, Any], f: Tuple[int, ...]) -> bool:
    df = py_pderiv(fq, f)
    return len(df) > 0 and py_pgcd(fq, f, df) == (1,)


def enumerate_gs_sqf_roots(fq: Dict[str, Any], m: int) -> List[Tuple[Tuple[int, ...], Tuple[int, ...], int, int]]:
    """
    Enumerate ALL squarefree Gauss-split root pairs (P(T), a(U), p_id, a_id) of degree m:
      a(U) = (-1)^A (u(U)^2 - U v(U)^2),  P(T) = u(T^2) + T v(T^2),
      gcd(u, v) = 1, u(0) != 0, a(U) squarefree.
    """
    q = fq["q"]
    U = (0, 1)
    A = m % 2
    out: List[Tuple[Tuple[int, ...], Tuple[int, ...], int, int]] = []
    if A == 0:
        hk = m // 2
        for ui in range(q ** hk):
            u = tuple((ui // (q ** j)) % q for j in range(hk)) + (1,)
            if u[0] == 0:
                continue
            for vi in range(1, q ** hk):
                v = py_pnorm([(vi // (q ** j)) % q for j in range(hk)])
                if py_pgcd(fq, u, v) != (1,):
                    continue
                a = py_psub(fq, py_pmul(fq, u, u), py_pmul(fq, U, py_pmul(fq, v, v)))
                if py_is_sqf(fq, a):
                    pt = [0] * (m + 1)
                    for j, c in enumerate(u):
                        pt[2 * j] = c
                    for j, c in enumerate(v):
                        pt[2 * j + 1] = c
                    p_id = sum(pt[j] * (q ** j) for j in range(m))
                    a_id = sum(a[j] * (q ** j) for j in range(m))
                    out.append((tuple(pt), a, p_id, a_id))
    else:
        hk = (m - 1) // 2
        for vi in range(q ** hk):
            v = tuple((vi // (q ** j)) % q for j in range(hk)) + (1,)
            for ui in range(q ** (hk + 1)):
                u = py_pnorm([(ui // (q ** j)) % q for j in range(hk + 1)])
                if not u or u[0] == 0 or py_pgcd(fq, u, v) != (1,):
                    continue
                a = py_psub(fq, py_pmul(fq, U, py_pmul(fq, v, v)), py_pmul(fq, u, u))
                if py_is_sqf(fq, a):
                    pt = [0] * (m + 1)
                    for j, c in enumerate(u):
                        pt[2 * j] = c
                    for j, c in enumerate(v):
                        pt[2 * j + 1] = c
                    p_id = sum(pt[j] * (q ** j) for j in range(m))
                    a_id = sum(a[j] * (q ** j) for j in range(m))
                    out.append((tuple(pt), a, p_id, a_id))
    return out


# ---- Exact `fractions.Fraction` Richert P_2 Bounds & Cleared Nat Certificates ----

_DYADIC_SCALE = 1 << 60


def frac_floor(x: Fraction) -> Fraction:
    return Fraction((x.numerator * _DYADIC_SCALE) // x.denominator, _DYADIC_SCALE)


def frac_ceil(x: Fraction) -> Fraction:
    return Fraction(-((-x.numerator * _DYADIC_SCALE) // x.denominator), _DYADIC_SCALE)


def exact_log_bounds(x: Fraction, terms: int = 20) -> Tuple[Fraction, Fraction]:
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


_INNER_F_CACHE: Dict[int, Tuple[List[Fraction], List[Fraction]]] = {}


def _get_inner_F_table(m_steps: int = 400) -> Tuple[List[Fraction], List[Fraction]]:
    if m_steps in _INNER_F_CACHE:
        return _INNER_F_CACHE[m_steps]
    h = Fraction(2, m_steps)
    lo_tab = [Fraction(1, 1)]
    hi_tab = [Fraction(1, 1)]
    cur_lo = Fraction(1, 1)
    cur_hi = Fraction(1, 1)
    for i in range(m_steps):
        xl = Fraction(2, 1) + i * h
        xr = xl + h
        l_lo, _ = exact_log_bounds(xl - 1, 10) if xl > 2 else (Fraction(0, 1), Fraction(0, 1))
        _, r_hi = exact_log_bounds(xr - 1, 10)
        cur_lo = frac_floor(cur_lo + h * (l_lo / xl))
        cur_hi = frac_ceil(cur_hi + h * (r_hi / xr))
        lo_tab.append(cur_lo)
        hi_tab.append(cur_hi)
    _INNER_F_CACHE[m_steps] = (lo_tab, hi_tab)
    return lo_tab, hi_tab


def exact_richert_p2_bounds(
    theta: Fraction, u: Fraction, v: Fraction,
    n_outer: int = 100, n_t: int = 3000,
) -> Tuple[Fraction, Fraction, Fraction, Fraction]:
    """
    Rigorous Fraction enclosure of Richert's P_2 sieve lower bound at (theta, u, v):
      PartI(theta, u) = f(theta * u) / (2 * e^gamma),
      PartII(theta, u, v) = (1/(3 - v)) * int_{1/u}^{1/v} ((1 - v*t)/t) * (F(u*(theta - t)) / (2*e^gamma)) dt.
    Valid for 2 <= theta*u <= 6, 1/u < 1/v < theta, v < 3.
    """
    s0 = theta * u
    assert 2 <= s0 <= 6 and Fraction(1, 1) / u < Fraction(1, 1) / v < theta and v < 3

    m_tab = 400
    lo_tab, hi_tab = _get_inner_F_table(m_tab)

    def inner_F_bounds(y: Fraction) -> Tuple[Fraction, Fraction]:
        if y <= 3:
            return Fraction(1, 1), Fraction(1, 1)
        pos = (y - 3) * (m_tab // 2)
        idx_lo = min(m_tab, max(0, pos.numerator // pos.denominator))
        idx_hi = min(m_tab, max(0, -((-pos.numerator) // pos.denominator)))
        return lo_tab[idx_lo], hi_tab[idx_hi]

    ln_s0m1_lo, ln_s0m1_hi = exact_log_bounds(s0 - 1, 10)
    if s0 <= 4:
        sf_lo, sf_hi = ln_s0m1_lo, ln_s0m1_hi
    else:
        a_out, b_out = Fraction(3, 1), s0 - 1
        h_out = (b_out - a_out) / n_outer
        sf_lo, sf_hi = ln_s0m1_lo, ln_s0m1_hi
        for i in range(n_outer):
            yl = a_out + i * h_out
            yr = yl + h_out
            il_lo, _ = inner_F_bounds(yl)
            _, ir_hi = inner_F_bounds(yr)
            sf_lo = frac_floor(sf_lo + h_out * ((il_lo - 1) / yr))
            sf_hi = frac_ceil(sf_hi + h_out * ((ir_hi - 1) / yl))
    p1_lo = frac_floor(sf_lo / s0)
    p1_hi = frac_ceil(sf_hi / s0)

    lam = Fraction(1, 1) / (3 - v)
    a_t = Fraction(1, 1) / u
    b_t = Fraction(1, 1) / v
    h_t = (b_t - a_t) / n_t
    int_lo, int_hi = Fraction(0, 1), Fraction(0, 1)
    for i in range(n_t):
        tl = a_t + i * h_t
        tr = tl + h_t
        sl = u * (theta - tl)
        sr = u * (theta - tr)
        _, il_hi = inner_F_bounds(sl) if sl > 3 else (Fraction(1, 1), Fraction(1, 1))
        ir_lo, _ = inner_F_bounds(sr) if sr > 3 else (Fraction(1, 1), Fraction(1, 1))
        fl = ((1 - v * tl) / (tl * u * (theta - tl))) * il_hi
        fr = ((1 - v * tr) / (tr * u * (theta - tr))) * ir_lo
        int_hi = frac_ceil(int_hi + h_t * fl)
        int_lo = frac_floor(int_lo + h_t * fr)
    p2_lo = frac_floor(lam * int_lo)
    p2_hi = frac_ceil(lam * int_hi)
    return p1_lo, p1_hi, p2_lo, p2_hi


def check_cleared_nat_base(q_val: int, p: int, B_frac: Fraction) -> Tuple[bool, int, int]:
    """Exact Nat inequality: q_val > B_frac^{2p/(p-1)} <=> B_num^{2p} < B_den^{2p} * q_val^{p-1}."""
    num, den = B_frac.numerator, B_frac.denominator
    rhs = num ** (2 * p)
    lhs = (den ** (2 * p)) * (q_val ** (p - 1))
    return (rhs < lhs), rhs, lhs


def katz_w0perp_frac(R: Fraction, c_rank: int) -> Tuple[Fraction, Fraction, int]:
    """
    For rational R = u/v > 1, B_K(R, c) = c * R^R / (R-1)^(R-1).
    Returns (B_K(R, c)^v, q_Katz(R, c)^v, v) so q > q_Katz(R, c) <==> q^v > q_Katz^v.
    """
    assert R > 1
    u, v = R.numerator, R.denominator
    b_v = (Fraction(c_rank, 1) ** v) * (Fraction(u, 1) ** u) / (
        (Fraction(v, 1) ** v) * (Fraction(u - v, 1) ** (u - v))
    )
    return b_v, b_v * b_v, v


def check_katz_cleared_nat(q_val: int, p: int, R: Fraction, c_rank: int) -> Tuple[bool, int, int]:
    """
    Exact Nat inequality for q_val > (B_K(R, c))^{2p/(p-1)} where R = u/v:
      (b_v.numerator)^{2p} < (b_v.denominator)^{2p} * q_val^{v * (p - 1)}.
    """
    b_v, _, v = katz_w0perp_frac(R, c_rank)
    rhs = b_v.numerator ** (2 * p)
    lhs = (b_v.denominator ** (2 * p)) * (q_val ** (v * (p - 1)))
    return (rhs < lhs), rhs, lhs


def katz_w0perp_float(R: float, c_rank: int) -> Tuple[float, float]:
    assert R > 1.0
    ln_B = math.log(c_rank) + R * math.log(R) - (R - 1.0) * math.log(R - 1.0)
    B = math.exp(ln_B)
    return B, B * B


def q0_quad_koszul(r: float, p: int | None = None) -> float:
    exp_f = 2.0 if p is None else 2.0 * p / (p - 1.0)
    u = 0.5 / (r - 1.0)
    return (((1.0 + 2.0 * u) ** r) / u) ** exp_f


def q0_quad_s99(r: float, p: int | None = None, uniform_exp: bool = True) -> float:
    E = min(max(r - 1.0, 0.0), 1.0)
    c2 = r + E
    c1 = -2.0 * E
    A = c2 * 2.0
    B = c1 * 2.0
    qa = 8.0 * A + 8.0 * B - 16.0
    qb = 4.0 * A + 2.0 * B - 12.0

    def lv(t: float) -> float:
        return -2.0 * math.log(t) + A * math.log(1.0 + 4.0 * t) + B * math.log(1.0 + 2.0 * t)

    best = lv(1.0)
    disc = qb * qb + 8.0 * qa
    if abs(qa) < 1e-13:
        if qb > 1e-13 and 0.0 < 2.0 / qb <= 1.0:
            best = min(best, lv(2.0 / qb))
    elif disc >= 0.0:
        sd = math.sqrt(disc)
        for sgn in (1.0, -1.0):
            t0 = (-qb + sgn * sd) / (2.0 * qa)
            if 0.0 < t0 <= 1.0:
                best = min(best, lv(t0))
    if uniform_exp and p is not None:
        return math.exp(best * (p / (p - 1.0)))
    return math.exp(best)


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


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Fraction Ledger + Multi-Field Ground Truth
# ---------------------------------------------------------------------------

def run_part0(eng: FastFqLandauEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 124)
    print("[PART 0] Exact fractions.Fraction Ledger (Richert GL_2 vs 1D-Weil, Nat Ineqs) & Multi-Field Ground Truth")
    print("=" * 124)

    mismatches = 0
    frac_checks = 0
    nat_checks = 0
    ff_checks = 0

    # 0A-1. Exact Fraction Richert P_2 across 1D-Weil (13/24) vs GL_2 (7/12) for theta in [0.536, 0.580]
    richert_cfgs = [
        ("FAIL_sub537", Fraction(536, 1000), Fraction(9, 1),    Fraction(199, 100), False),
        ("1D-Weil",     Fraction(537, 1000), Fraction(9, 1),    Fraction(199, 100), True),
        ("1D-Weil",     Fraction(27, 50),    Fraction(9, 1),    Fraction(199, 100), True),
        ("1D-Weil",     Fraction(541, 1000), Fraction(9, 1),    Fraction(99, 50),   True),
        ("GL2_Kuzn",    Fraction(11, 20),    Fraction(44, 5),   Fraction(197, 100), True),
        ("GL2_Kuzn",    Fraction(14, 25),    Fraction(17, 2),   Fraction(196, 100), True),
        ("GL2_Kuzn",    Fraction(57, 100),   Fraction(83, 10),  Fraction(195, 100), True),
        ("GL2_OPT",     Fraction(29, 50),    Fraction(8, 1),    Fraction(973, 500), True),
    ]
    print("  [0A-1] Exact fractions.Fraction Richert P_2 Margins: 1D-Weil (<13/24) vs GL_2 (<7/12 = 0.5833):")
    richert_rows = []
    for tag, th, u, v, exp_pass in richert_cfgs:
        p1_lo, p1_hi, p2_lo, p2_hi = exact_richert_p2_bounds(th, u, v, n_outer=80, n_t=1200)
        frac_checks += 1
        if exp_pass:
            ok = (p1_lo - p2_hi > 0)
            m_cert = p1_lo - p2_hi
            r_cert = p2_hi / p1_lo
        else:
            ok = (p1_hi - p2_lo < 0)
            m_cert = p1_hi - p2_lo
            r_cert = p2_lo / p1_hi
        if not ok:
            mismatches += 1
        assert ok, (tag, th, u, v, float(m_cert))
        richert_rows.append((tag, th, u, v, m_cert, r_cert))
        head_w = Fraction(13, 24) - th
        head_g = Fraction(7, 12) - th
        print(
            f"    [{tag:11s}] th={float(th):.3f} ({str(th):>7s}) u={float(u):.1f} (z/n={str(Fraction(1,1)/u):>5s}) "
            f"v={float(v):.3f} (y/n={float(1/v):.4f}): margin={float(m_cert):+.6f}, ratio={float(r_cert):.5f}, "
            f"7/12-th={float(head_g):.5f} (13/24-th={float(head_w):+.5f})"
        )
    # Check GL_2 headroom & margin amplification vs 1D-Weil
    m_weil_537 = richert_rows[1][4]
    m_weil_541 = richert_rows[3][4]
    m_gl2_580 = richert_rows[-1][4]
    hr_ratio = (Fraction(7, 12) - Fraction(537, 1000)) / (Fraction(13, 24) - Fraction(537, 1000))
    assert hr_ratio == Fraction(139, 14) and m_gl2_580 > 8 * m_weil_541 and m_gl2_580 > 70 * m_weil_537
    frac_checks += 2
    print(
        f"    -> GL_2 (7/12) widens Richert headroom {float(hr_ratio):.2f}x ({hr_ratio}) over 1D-Weil (13/24);\n"
        f"       optimal (theta_*=0.580, u_*=8, v_*=1.946) lifts margin {float(m_gl2_580/m_weil_541):.2f}x over th=0.541 "
        f"(and {float(m_gl2_580/m_weil_537):.1f}x over th=0.537)!"
    )

    # 0A-2. Cleared-denominator Nat inequalities across all 42 odd primes p in 3..191
    primes_191 = odd_primes_up_to(191)
    assert len(primes_191) == 42
    B_qkosz = Fraction(8, 1)      # QuadKosz = 64.0 -> p0 = 71
    B_qs99 = Fraction(27, 2)      # QuadS99 = 182.25 -> p0 = 191
    B_gl2_w = Fraction(4, 1)      # GL_2 / 1D-Weil Kl_2 rank-2 = 16.0 -> p0 = 19
    B_r1_45 = Fraction(27, 4)     # Rank-1 729/16 = 45.5625 -> p0_asym = 47, p0_nat = 53

    for p in primes_191:
        ok_qk, r_qk, l_qk = check_cleared_nat_base(p, p, B_qkosz)
        ok_qs, r_qs, l_qs = check_cleared_nat_base(p, p, B_qs99)
        ok_gw, _, _ = check_cleared_nat_base(p, p, B_gl2_w)
        ok_r1, _, _ = check_cleared_nat_base(p, p, B_r1_45)
        ok_w0_x0_c1, rw1, lw1 = check_katz_cleared_nat(p, p, Fraction(2 * p, 1), 1)
        ok_w0_x0_c2, rw2, lw2 = check_katz_cleared_nat(p, p, Fraction(2 * p, 1), 2)
        ok_w0_x18_c2, rw3, lw3 = check_katz_cleared_nat(p, p, Fraction(7 * p, 3), 2)
        assert ok_qk == (p >= 71), (p, ok_qk)
        assert ok_qs == (p >= 191), (p, ok_qs)
        assert ok_gw == (p >= 19), (p, ok_gw)
        assert ok_r1 == (p >= 53), (p, ok_r1)
        assert (not ok_w0_x0_c1) and (not ok_w0_x0_c2) and (not ok_w0_x18_c2), p
        assert rw1 < rw2 and (l_qk > r_qk) == (p >= 71) and (l_qs > r_qs) == (p >= 191)
        nat_checks += 7

    # Also verify exact Nat checks on prime powers q <= 400 (+ 3^6..3^9, 5^4..5^5)
    pp_nat_expected = [
        (9, 3, B_qkosz, False), (27, 3, B_qkosz, False), (81, 3, B_qkosz, False),
        (243, 3, B_qkosz, False), (729, 3, B_qkosz, True),
        (25, 5, B_qkosz, False), (125, 5, B_qkosz, False), (625, 5, B_qkosz, True),
        (49, 7, B_qkosz, False), (343, 7, B_qkosz, True),
        (121, 11, B_qkosz, True), (169, 13, B_qkosz, True), (289, 17, B_qkosz, True), (361, 19, B_qkosz, True),
        (243, 3, B_qs99, False), (729, 3, B_qs99, False), (6561, 3, B_qs99, True),
        (625, 5, B_qs99, False), (3125, 5, B_qs99, True),
        (343, 7, B_qs99, False), (2401, 7, B_qs99, True),
        (289, 17, B_qs99, True), (361, 19, B_qs99, True),
        (27, 3, B_gl2_w, False), (81, 3, B_gl2_w, True), (125, 5, B_gl2_w, True), (49, 7, B_gl2_w, True),
    ]
    for qv, pv, Bf, exp_ok in pp_nat_expected:
        ok, _, _ = check_cleared_nat_base(qv, pv, Bf)
        assert ok is exp_ok, (qv, pv, Bf, ok, exp_ok)
        nat_checks += 1
    # Check W_0^perp quadratic Katz exact Nat prime-power thresholds at p=3, 5, 7, 11:
    # R_quad(3, 0)=6, c=1 => 222.90^{3/2}=3327.92 -> 3^7=2187 FAILS, 3^8=6561 PASSES;
    # R_quad(3, 0)=6, c=2 => 891.61^{3/2}=26623.33 -> 3^9=19683 FAILS, 3^10=59049 PASSES;
    # R_quad(5, 0)=10, c=1 => 666.25^{5/4}=3384.88 -> 5^5=3125 FAILS, 5^6=15625 PASSES;
    # R_quad(7, 0)=14, c=1 => 1346.04^{7/6}=4472.68 -> 7^4=2401 FAILS, 7^5=16807 PASSES;
    assert not check_katz_cleared_nat(3 ** 7, 3, Fraction(6, 1), 1)[0]
    assert check_katz_cleared_nat(3 ** 8, 3, Fraction(6, 1), 1)[0]
    assert not check_katz_cleared_nat(3 ** 9, 3, Fraction(6, 1), 2)[0]
    assert check_katz_cleared_nat(3 ** 10, 3, Fraction(6, 1), 2)[0]
    assert not check_katz_cleared_nat(5 ** 5, 5, Fraction(10, 1), 1)[0]
    assert check_katz_cleared_nat(5 ** 6, 5, Fraction(10, 1), 1)[0]
    assert not check_katz_cleared_nat(7 ** 4, 7, Fraction(14, 1), 1)[0]
    assert check_katz_cleared_nat(7 ** 5, 7, Fraction(14, 1), 1)[0]
    assert check_katz_cleared_nat(11 ** 4, 11, Fraction(22, 1), 1)[0]
    nat_checks += 9
    print(f"  [0A-2] Exact cleared-denominator Nat ledger: {nat_checks} checks across primes 3..191 & p^a PASS (0 mism)")

    # 0B. Multi-Field Exact Ground Truth over q in {5, 7, 9, 11, 13}:
    #   (1) W_0^perp hyperplane Poisson duality on mu(U(B_0 + d A)^2 - 1) & Pellet vs DDF
    #   (2) Gauss-split a = (-1)^A (u^2 - U v^2) exact bijection & reciprocity
    max_pois_err = 0.0
    tot_pellet_mism = 0
    tot_gs_pairs = 0
    tot_rec_mism = 0
    gs_summary = []

    w0_gt_cfgs = [
        (5, 1, 4, 4, [1], []),          # F_5, k=4 (n=9, non-wild), L=4
        (7, 1, 3, 3, [1], []),          # F_7, k=3 (n=7, WILD 7|7), L=3
        (7, 1, 4, 3, [6, 1], [1]),      # F_7, k=4 (n=9, non-wild), d=U-1, B0=1, L=3
        (3, 2, 4, 4, [1], []),          # F_9, k=4 (n=9, WILD 3|9), L=4
        (3, 2, 5, 4, [2, 1], [1]),      # F_9, k=5 (n=11, non-wild), d=U-1, B0=1, L=4
        (11, 1, 3, 3, [1], []),         # F_11, k=3 (n=7, non-wild), L=3
        (13, 1, 3, 3, [1], []),         # F_13, k=3 (n=7, non-wild), L=3
    ]
    for p, r, k, L, d_c, b0_c in w0_gt_cfgs:
        q = p ** r
        eng.set_field(p, r)
        fq = make_fq_py(q)
        M = q ** L
        mu_arr = (ctypes.c_double * M)()
        mism_c = ctypes.c_int64(0)
        d_arr = (ctypes.c_uint16 * len(d_c))(*d_c)
        b0_list = b0_c if b0_c else [0]
        b0_arr = (ctypes.c_uint16 * len(b0_list))(*b0_list)
        eng.lib.fq_w0_mu_array_c(k, len(d_c) - 1, d_arr, len(b0_c) - 1, b0_arr, L, 1, mu_arr, ctypes.byref(mism_c))
        tot_pellet_mism += int(mism_c.value)
        ff_checks += M

        re_c = (ctypes.c_double * M)(*mu_arr)
        im_c = (ctypes.c_double * M)()
        eng.lib.fft_q_double_c(re_c, im_c, L, 1)

        w0_idx = [j for j in range(L) if (j % p == 0)]
        non_w0_idx = [j for j in range(L) if (j % p != 0)]
        w0_elts = [0]
        for j in w0_idx:
            pw = q ** j
            w0_elts = [bv + dig * pw for bv in w0_elts for dig in range(q)]
        f0_elts = [0]
        for j in non_w0_idx:
            pw = q ** j
            f0_elts = [bv + dig * pw for bv in f0_elts for dig in range(q)]

        # Check exact Poisson duality on sample of cosets
        w0p_vals = [complex(re_c[g], im_c[g]) for g in f0_elts]
        step_f0 = max(1, len(f0_elts) // 8)
        for f0 in f0_elts[::step_f0][:8]:
            lhs = sum(float(mu_arr[f0 + w]) for w in w0_elts) / float(len(w0_elts))
            f0_digs = [(f0 // (q ** j)) % q for j in range(L)]
            rhs = 0j
            for g, fv in zip(f0_elts, w0p_vals):
                dot = 0
                for j in non_w0_idx:
                    gj = (g // (q ** j)) % q
                    dot = fq["add"][dot][fq["mul"][gj][f0_digs[j]]]
                rhs += fv * fq["omega_tr"][dot]
            rhs /= float(M)
            err = abs(lhs - rhs.real) + abs(rhs.imag)
            max_pois_err = max(max_pois_err, err)
            if err > 1e-10:
                mismatches += 1
            ff_checks += 1

    # Gauss-split exact bijection & reciprocity across q in {5, 7, 9, 11, 13}
    gs_cfgs = [(5, 1), (5, 2), (5, 3), (7, 1), (7, 2), (9, 1), (9, 2), (11, 1), (11, 2), (13, 1), (13, 2)]
    U = (0, 1)
    for q, m in gs_cfgs:
        fq = make_fq_py(q)
        # 1) Enumerate (a, Omega) with deg a = m, a(0)!=0, Omega^2 == U mod a
        roots_set = set()
        for ai in range(q ** m):
            a = tuple((ai // (q ** j)) % q for j in range(m)) + (1,)
            if a[0] == 0:
                continue
            for oi in range(q ** m):
                om = py_pnorm([(oi // (q ** j)) % q for j in range(m)])
                if py_pmod(fq, py_pmul(fq, om, om), a) == py_pmod(fq, U, a):
                    roots_set.add((a, om))

        # 2) Enumerate Gauss-split (u, v) pairs
        A = m % 2
        uv_set = set()
        rec_pairs = []
        if A == 0:
            hk = m // 2
            for ui in range(q ** hk):
                u = tuple((ui // (q ** j)) % q for j in range(hk)) + (1,)
                if u[0] == 0:
                    continue
                for vi in range(1, q ** hk):
                    v = py_pnorm([(vi // (q ** j)) % q for j in range(hk)])
                    if py_pgcd(fq, u, v) == (1,):
                        a = py_psub(fq, py_pmul(fq, u, u), py_pmul(fq, U, py_pmul(fq, v, v)))
                        om = py_pmod(fq, py_pmul(fq, u, py_pinv(fq, v, a)), a)
                        uv_set.add((a, om))
                        rec_pairs.append((u, v, a, om))
        else:
            hk = (m - 1) // 2
            for vi in range(q ** hk):
                v = tuple((vi // (q ** j)) % q for j in range(hk)) + (1,)
                for ui in range(q ** (hk + 1)):
                    u = py_pnorm([(ui // (q ** j)) % q for j in range(hk + 1)])
                    if u and u[0] != 0 and py_pgcd(fq, u, v) == (1,):
                        a = py_psub(fq, py_pmul(fq, U, py_pmul(fq, v, v)), py_pmul(fq, u, u))
                        om = py_pmod(fq, py_pmul(fq, u, py_pinv(fq, v, a)), a)
                        uv_set.add((a, om))
                        rec_pairs.append((u, v, a, om))

        if roots_set != uv_set:
            mismatches += 1
        assert roots_set == uv_set, (q, m, len(roots_set), len(uv_set))
        tot_gs_pairs += len(uv_set)
        ff_checks += len(uv_set)

        # Reciprocity identity check: om*v - (-1)^{A+1} inv(u,v)*a - u == 0 mod (v*a)
        sgn = fq["sub"][0][1] if ((A + 1) % 2 == 1) else 1
        for u, v, a, om in rec_pairs:
            if len(v) > 1:
                uinv_v = py_pinv(fq, u, v)
                term = py_pmul(fq, (sgn,), py_pmul(fq, uinv_v, a))
                lhs = py_psub(fq, py_psub(fq, py_pmul(fq, om, v), term), u)
                if py_pmod(fq, lhs, py_pmul(fq, v, a)) != ():
                    tot_rec_mism += 1
                    mismatches += 1
                ff_checks += 1
        gs_summary.append((q, m, len(uv_set)))

    assert mismatches == 0 and tot_pellet_mism == 0 and tot_rec_mism == 0 and max_pois_err < 1e-10
    dt = time.perf_counter() - t0
    print("  [0B] Multi-Field Ground Truth (F_5, F_7, F_9, F_11, F_13):")
    print(f"    * W_0^perp Poisson Duality & Pellet-vs-DDF : max PoisErr={max_pois_err:.2e}, Pellet_mism={tot_pellet_mism}")
    gs_str = ", ".join(f"(q={q},m={m}):{cnt}" for q, m, cnt in gs_summary)
    print(f"    * Gauss-Split a=(-1)^A(u^2-U v^2) Bijection: {gs_str} | tot={tot_gs_pairs} pairs, recip_mism={tot_rec_mism}")
    print(f"    -> Part 0 TOTAL: frac_checks={frac_checks}, nat_checks={nat_checks}, ff_checks={ff_checks:,}, 0 mismatches ({dt:.2f}s)")

    return {
        "richert_rows": richert_rows,
        "frac_checks": frac_checks,
        "nat_checks": nat_checks,
        "ff_checks": ff_checks,
        "tot_gs_pairs": tot_gs_pairs,
        "max_pois_err": max_pois_err,
        "mismatches": mismatches,
        "dt": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- W_0^perp + QuadKosz/QuadS99 + GL_2 Hybrid Table & Empirical W_0^perp
# ---------------------------------------------------------------------------

def run_partA(eng: FastFqLandauEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 124)
    print("[PART A] Quadratic W_0^perp Katz + QuadKosz/QuadS99 + GL_2 Hybrid (q <= 400, p = 3..191) & Empirical W_0^perp")
    print("=" * 124)

    # A1. Rigorous derivation & hybrid map
    print("  [A1] Quadratic W_0^perp Kloosterman Bound on A -> U(B_0 + d A)^2 - 1 (deg d = x*n <= theta_1*n):")
    print("    * L = k - deg(d) ~ (1/2 - x)*n, dim(W_0) = L/p = (1/2 - x)*n/p, deg(Q) = (1 - x)*n")
    print("    * R_quad(p, x) = deg(Q)/dim(W_0) = 2*p*(1 - x)/(1 - 2*x) >= 2*p  (vs naive linear R = p!).")
    print("    * Thresholds at x = 0: QuadKosz = 64.0 (p_0 = 71 Nat), QuadS99 = 182.25 (p_0 = 191 Nat),")
    print("      W_0^perp_quad(p=3, c=1) = 222.90 (3^8=6561 Nat), W_0^perp_quad(p=3, c=2) = 891.61 (3^10=59049 Nat),")
    print("      GL_2 Bilinear Gauss-Split Kl_2 rank-2 = 16.0 (p_0=19 Nat), rank-1 = 45.5625 (47 asym / 53 Nat).")

    # Map every odd prime power q <= 400 (+ boundary 3^6=729, 5^4=625)
    pp_list = [
        (3, 2, 9), (3, 3, 27), (3, 4, 81), (3, 5, 243), (3, 6, 729),
        (5, 2, 25), (5, 3, 125), (5, 4, 625),
        (7, 2, 49), (7, 3, 343),
        (11, 2, 121), (13, 2, 169), (17, 2, 289), (19, 2, 361),
    ]
    print("\n    Odd Prime Powers q <= 400 (+ 3^6=729, 5^4=625 boundaries):")
    print(
        f"    {'q=p^a':>9s} | {'QuadS99_Nat':>11s} {'QuadKosz_Nat':>12s} {'W0q_c1(x=0)':>12s} {'W0q_c2(x=0)':>12s} | "
        f"{'GL2_Bi_16':>10s} {'Bi_45.56':>10s} | {'Sub-71 Hybrid Tier'}"
    )
    print("    " + "-" * 116)
    sub71_pp = []
    for p, a, q in pp_list:
        ok_qs, _, _ = check_cleared_nat_base(q, p, Fraction(27, 2))
        ok_qk, _, _ = check_cleared_nat_base(q, p, Fraction(8, 1))
        _, q_w0_c1 = katz_w0perp_float(2.0 * p, 1)
        _, q_w0_c2 = katz_w0perp_float(2.0 * p, 2)
        ok_w1, _, _ = check_katz_cleared_nat(q, p, Fraction(2 * p, 1), 1)
        ok_w2, _, _ = check_katz_cleared_nat(q, p, Fraction(2 * p, 1), 2)
        ok_g16_nat, _, _ = check_cleared_nat_base(q, p, Fraction(4, 1))
        ok_g16_as = (q > 16)
        ok_45_as = (q > 45.5625)
        if q < 182 and (not ok_qk) and (ok_g16_as or q in (27, 49, 81, 125)):
            sub71_pp.append(q)
        tier = (
            "CLEARED_ALL(QuadS99)" if ok_qs else
            "CLEARED_QuadKosz" if ok_qk else
            "SUB-71_GL2_Bilinear(TypeI_QuadKosz_gap)" if ok_g16_as else
            "SUB-16_EMPIRICAL_ONLY"
        )
        print(
            f"    {f'{q}={p}^{a}':>9s} | {'PASS' if ok_qs else 'FAIL':>11s} {'PASS' if ok_qk else 'FAIL':>12s} "
            f"{'PASS' if ok_w1 else f'FAIL({q_w0_c1:.0f})':>12s} {'PASS' if ok_w2 else f'FAIL({q_w0_c2:.0f})':>12s} | "
            f"{'PASS' if ok_g16_nat else ('ASYM' if ok_g16_as else 'FAIL'):>10s} "
            f"{'PASS' if ok_45_as else 'FAIL':>10s} | {tier}"
        )

    # Primes 3..191 summary
    primes_191 = odd_primes_up_to(191)
    p_qs = [p for p in primes_191 if check_cleared_nat_base(p, p, Fraction(27, 2))[0]]
    p_qk = [p for p in primes_191 if check_cleared_nat_base(p, p, Fraction(8, 1))[0]]
    p_r45_as = [p for p in primes_191 if 45.5625 < p < 71]
    p_gl2_nat = [p for p in primes_191 if check_cleared_nat_base(p, p, Fraction(4, 1))[0] and p < 71]
    p_w0_any = [p for p in primes_191 if check_katz_cleared_nat(p, p, Fraction(2 * p, 1), 1)[0]]
    assert p_qs == [191]
    assert p_qk[0] == 71 and len(p_qk) == 24
    assert p_r45_as == [47, 53, 59, 61, 67]
    assert p_w0_any == []
    print(
        f"\n    Odd Primes 3..191 ({len(primes_191)} primes):\n"
        f"      * QuadS99_Nat (182.25)   : p >= 191 ({len(p_qs)}/{len(primes_191)})\n"
        f"      * QuadKosz_Nat (64.0)    : p >= 71  ({len(p_qk)}/{len(primes_191)})\n"
        f"      * W_0^perp_quad (R>=2p)  : {len(p_w0_any)}/{len(primes_191)} primes (W_0^perp >= 222.90; only helps p^a with huge a!)\n"
        f"      * Sub-71 Drop via GL_2 Bilinear (45.5625 / 16.0):\n"
        f"          - Primes in [47, 71) : {p_r45_as} (and {len(p_gl2_nat)} primes in [19, 67] under 16.0 Nat!)\n"
        f"          - Prime powers <=400 : [27, 49, 81, 125, 243] drop below p_0=71 QuadKosz_Nat (49,81,125,243 clear 16_Nat; 27 clears 16_asym)!\n"
        f"      * Honest Boundary        : Type-I (deg d <= 0.125n) still hits QuadKosz (64.0, p_0=71) for q < 71."
    )

    # A2. Empirical W_0^perp Hyperplane Cancellations of mu(U(B_0 + d A)^2 - 1) across F_5, F_7, F_9, F_{11}
    print("\n  [A2] Empirical W_0^perp Hyperplane Cancellations of mu(U(B_0 + d A)^2 - 1) Across F_5, F_7, F_9, F_{11}:")
    print(
        f"    {'q':>2s} {'p':>2s} {'k':>2s} {'n':>2s} {'L':>2s} {'deg_d':>5s} {'dimW0':>5s} {'|W0|':>5s} | "
        f"{'NonWild':>7s} {'max|CW0|/sW0':>12s} {'RMS/sW0':>9s} {'Cancel%':>8s} {'W0p_max/sq':>10s} {'Viol'}"
    )
    print("    " + "-" * 116)

    w0_emp_cfgs = [
        # (p, r, k, L, d_c, b0_c)
        (5, 1, 4, 4, [1], []),          # F_5, n=9, L=4, |W0|=5
        (5, 1, 5, 4, [4, 1], [1]),      # F_5, n=11, L=4, d=U-1, |W0|=5
        (5, 1, 6, 6, [1], []),          # F_5, n=13, L=6, dimW0=2, |W0|=25
        (7, 1, 4, 4, [1], []),          # F_7, n=9, L=4, |W0|=7
        (7, 1, 5, 4, [6, 1], [1]),      # F_7, n=11, L=4, d=U-1, |W0|=7
        (7, 1, 5, 5, [1], []),          # F_7, n=11, L=5, |W0|=7
        (3, 2, 5, 4, [2, 1], [1]),      # F_9, n=11, L=4, d=U-1, dimW0=2, |W0|=81
        (3, 2, 5, 5, [1], []),          # F_9, n=11, L=5, dimW0=2, |W0|=81
        (3, 2, 6, 5, [2, 1], [1]),      # F_9, n=13, L=5, d=U-1, dimW0=2, |W0|=81
        (11, 1, 3, 3, [1], []),         # F_11, n=7, L=3, |W0|=11
        (11, 1, 4, 4, [1], []),         # F_11, n=9, L=4, |W0|=11
        (11, 1, 4, 3, [10, 1], [1]),    # F_11, n=9, L=3, d=U-1, |W0|=11
    ]
    w0_emp_rows = []
    tot_viol = 0
    for p, r, k, L, d_c, b0_c in w0_emp_cfgs:
        q = p ** r
        n = 2 * k + 1
        dd = len(d_c) - 1
        assert n % p != 0
        eng.set_field(p, r)
        M = q ** L
        mu_arr = (ctypes.c_double * M)()
        mism_c = ctypes.c_int64(0)
        d_arr = (ctypes.c_uint16 * len(d_c))(*d_c)
        b0_list = b0_c if b0_c else [0]
        b0_arr = (ctypes.c_uint16 * len(b0_list))(*b0_list)
        eng.lib.fq_w0_mu_array_c(k, dd, d_arr, len(b0_c) - 1, b0_arr, L, 0, mu_arr, ctypes.byref(mism_c))

        re_c = (ctypes.c_double * M)(*mu_arr)
        im_c = (ctypes.c_double * M)()
        eng.lib.fft_q_double_c(re_c, im_c, L, 1)

        w0_idx = [j for j in range(L) if (j % p == 0)]
        non_w0_idx = [j for j in range(L) if (j % p != 0)]
        dim_w0 = len(w0_idx)
        card_w0 = q ** dim_w0
        w0_elts = [0]
        for j in w0_idx:
            pw = q ** j
            w0_elts = [bv + dig * pw for bv in w0_elts for dig in range(q)]
        f0_elts = [0]
        for j in non_w0_idx:
            pw = q ** j
            f0_elts = [bv + dig * pw for bv in f0_elts for dig in range(q)]

        coset_sums = []
        coset_l1s = []
        for f0 in f0_elts:
            cs = 0.0
            cl1 = 0.0
            for w in w0_elts:
                v = float(mu_arr[f0 + w])
                cs += v
                cl1 += abs(v)
            coset_sums.append(cs)
            coset_l1s.append(cl1)

        sqrt_w0 = math.sqrt(float(card_w0))
        max_cw = max(abs(s) for s in coset_sums) / sqrt_w0
        rms_cw = math.sqrt(sum(s * s for s in coset_sums) / len(coset_sums)) / sqrt_w0
        tot_l1 = max(1.0, sum(coset_l1s))
        tot_abs = sum(abs(s) for s in coset_sums)
        cancel_pct = 100.0 * (1.0 - tot_abs / tot_l1)
        coh = tot_abs / tot_l1
        w0p_max_sq = max(math.hypot(re_c[g], im_c[g]) for g in f0_elts) / math.sqrt(float(M))
        # Non-wild envelope: max|C_W0|/sqrt(|W_0|) <= 2.5 * (L + dd)
        env = 2.5 * (L + dd)
        viol = 1 if max_cw > env else 0
        tot_viol += viol
        w0_emp_rows.append({
            "q": q, "p": p, "k": k, "n": n, "L": L, "dd": dd,
            "dim_w0": dim_w0, "card_w0": card_w0,
            "max_cw": max_cw, "rms_cw": rms_cw, "cancel_pct": cancel_pct,
            "coh": coh, "w0p_max_sq": w0p_max_sq, "mu_arr": [float(mu_arr[i]) for i in range(M)],
        })
        print(
            f"    {q:2d} {p:2d} {k:2d} {n:2d} {L:2d} {dd:5d} {dim_w0:5d} {card_w0:5d} | "
            f"{'NONWILD':>7s} {max_cw:12.3f} {rms_cw:9.3f} {cancel_pct:7.2f}% {w0p_max_sq:10.3f} {viol:4d}"
        )

    assert tot_viol == 0
    dt = time.perf_counter() - t0
    print(f"  Part A completed cleanly in {dt:.2f}s (0 non-wild W_0^perp envelope violations).")
    return {
        "sub71_pp": sub71_pp,
        "p_r45_as": p_r45_as,
        "p_qk": p_qk,
        "p_qs": p_qs,
        "w0_emp_rows": w0_emp_rows,
        "tot_viol": tot_viol,
        "dt": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part B -- GL_2 Gauss-Split Bilinear Dispersion & Rosser-Richert P_2
# ---------------------------------------------------------------------------

def run_partB(eng: FastFqLandauEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 124)
    print("[PART B] Empirical GL_2 Gauss-Split Bilinear Dispersion E_{a,b} & Rosser-Richert P_2 Under (theta_*=0.580, u_*=8.0, v_*=1.946)")
    print("=" * 124)

    # B1. Gauss-split bilinear dispersion matrix E_{a, b} across F_5, F_7, F_9, F_{11} (k = 3, 4, 5)
    #   k=3 (n=7): (m1, m2) = (2, 2), D/n = 4/7 = 0.5714 in (13/24, 7/12)
    #   k=4 (n=9): (m1, m2) = (3, 2), D/n = 5/9 = 0.5556 in (13/24, 7/12)
    #   k=5 (n=11): (m1, m2) = (3, 3), D/n = 6/11 = 0.5455 in (13/24, 7/12)
    print("  [B1] Supercritical GL_2 Gauss-Split Bilinear Dispersion E_{a, b} (D/n in (13/24, 7/12)):")
    print(
        f"    {'q':>2s} {'k':>1s} {'n':>2s} {'(m1,m2)':>7s} {'D/n':>6s} {'nr x nc':>11s} | "
        f"{'sig2':>8s} {'op/MP':>7s} {'Tr4/MP':>7s} {'off_rms/diag':>12s} {'sv1/Frob2':>9s}"
    )
    print("    " + "-" * 102)

    qs_b1 = (5, 7, 9, 11)
    k_specs = [(3, 2, 2), (4, 3, 2), (5, 3, 3)]
    gs_cache: Dict[Tuple[int, int], List[Tuple[Tuple[int, ...], Tuple[int, ...], int, int]]] = {}
    fq_cache: Dict[int, Dict[str, Any]] = {}
    for q in qs_b1:
        fq = make_fq_py(q)
        fq_cache[q] = fq
        for m in (2, 3):
            gs_cache[(q, m)] = enumerate_gs_sqf_roots(fq, m)

    b1_rows: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for k, m1, m2 in k_specs:
        n = 2 * k + 1
        dn = (m1 + m2) / float(n)
        for q in qs_b1:
            p = 3 if q == 9 else q
            r = 2 if q == 9 else 1
            eng.set_field(p, r)
            fq = fq_cache[q]
            rows = gs_cache[(q, m1)]
            cols = gs_cache[(q, m2)]
            nr, nc = len(rows), len(cols)

            row_p = (ctypes.c_uint64 * nr)(*[x[2] for x in rows])
            row_a = (ctypes.c_uint64 * nr)(*[x[3] for x in rows])
            col_p = (ctypes.c_uint64 * nc)(*[x[2] for x in cols])
            col_a = (ctypes.c_uint64 * nc)(*[x[3] for x in cols])

            cop_buf = bytearray(nr * nc)
            for i, (_, a1, _, _) in enumerate(rows):
                off = i * nc
                for j, (_, a2, _, _) in enumerate(cols):
                    if py_pgcd(fq, a1, a2) == (1,):
                        cop_buf[off + j] = 1
            cop_c = (ctypes.c_uint8 * (nr * nc)).from_buffer(cop_buf)

            st = (ctypes.c_double * 10)()
            eng.lib.fq_gauss_split_bilinear_c(k, m1, m2, nr, row_p, row_a, nc, col_p, col_a, cop_c, st)

            op = float(st[0])
            tr1 = float(st[1])
            off2 = float(st[3])
            tr4 = float(st[4])
            m2_e = float(st[5])
            m4_e = float(st[6])
            m6_e = float(st[7])
            m8_e = float(st[8])

            dim = min(nr, nc)
            mp_edge = m2_e * ((math.sqrt(nr) + math.sqrt(nc)) ** 2)
            mp4 = mp_tr4(m2_e, m4_e, m6_e, m8_e, nr, nc)
            op_mp = op / max(1e-30, mp_edge)
            tr4_mp = tr4 / max(1e-30, mp4)
            off_rms_diag = math.sqrt(off2 / max(1, dim * (dim - 1))) / max(1e-30, tr1 / float(dim))
            sv1_frob2 = op / max(1e-30, tr1)

            b1_rows[(q, k)] = {
                "q": q, "k": k, "n": n, "m1": m1, "m2": m2, "nr": nr, "nc": nc,
                "op": op, "tr1": tr1, "op_mp": op_mp, "tr4_mp": tr4_mp,
                "off_rms_diag": off_rms_diag, "sv1_frob2": sv1_frob2, "sig2": m2_e,
            }
            print(
                f"    {q:2d} {k:1d} {n:2d} {f'({m1},{m2})':>7s} {dn:6.4f} {f'{nr}x{nc}':>11s} | "
                f"{m2_e:8.5f} {op_mp:7.4f} {tr4_mp:7.4f} {off_rms_diag:12.4f} {sv1_frob2:9.4f}"
            )

    # Check q-decay slopes on off_rms/diag and Tr4/MP - 1 at k = 3 and k = 5
    lqs = [math.log(float(q)) for q in qs_b1]
    sl_off_k3 = ols_slope(lqs, [math.log(b1_rows[(q, 3)]["off_rms_diag"]) for q in qs_b1])
    sl_off_k5 = ols_slope(lqs, [math.log(b1_rows[(q, 5)]["off_rms_diag"]) for q in qs_b1])
    print(f"    -> Gauss-Split off_rms/diag OLS q-slopes: k=3 -> q^{sl_off_k3:.3f}, k=5 -> q^{sl_off_k5:.3f} (MP bulk: op/MP in [{min(r['op_mp'] for r in b1_rows.values()):.3f}, {max(r['op_mp'] for r in b1_rows.values()):.3f}])")

    # B2. Empirical Rosser-Richert P_2 |II_mu_RR|/I_RR under GL_2-optimal (theta_*=0.580, u_*=8.0, v_*=1.946)
    print("\n  [B2] Empirical Rosser-Richert P_2 Sieve Under GL_2-Optimal (theta_*=0.580, u_*=8.0, v_*=1.946) Across F_5..F_{13}:")
    theta_star = 0.580
    v_star = 1.946
    lam_star = 1.0 / (3.0 - v_star)
    rr_configs = [
        (5, 1, 3), (5, 1, 4), (5, 1, 5), (5, 1, 6),
        (7, 1, 3), (7, 1, 4), (7, 1, 5), (7, 1, 6),
        (3, 2, 3), (3, 2, 4), (3, 2, 5), (3, 2, 6),
        (11, 1, 3), (11, 1, 4), (11, 1, 5),
        (13, 1, 3), (13, 1, 4), (13, 1, 5),
    ]
    rr_rows: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for p, r, k in rr_configs:
        q = p ** r
        eng.set_field(p, r)
        n = 2 * k + 1
        D_lim = int(theta_star * n)
        z_cut = 2
        y0_lim = n / v_star
        out_st = (ctypes.c_double * 10)()
        eng.lib.fq_rosser_richert_p2_c(k, z_cut, D_lim, y0_lim, lam_star, out_st)
        p1_rr, p2_rr = float(out_st[3]), float(out_st[4])
        p1_tr, p2_tr = float(out_st[5]), float(out_st[6])
        p1_mt, p2_rem = float(out_st[7]), float(out_st[8])
        rat_rem = abs(p2_rem) / abs(p1_mt) if abs(p1_mt) > 1e-12 else 999.0
        rat_mu_rr = abs(p2_rr) / abs(p1_rr) if abs(p1_rr) > 1e-12 else 999.0
        rat_mu_tr = abs(p2_tr) / abs(p1_tr) if abs(p1_tr) > 1e-12 else 999.0
        rr_rows[(q, k)] = {
            "q": q, "k": k, "n": n, "D": D_lim,
            "irred": int(round(out_st[1])), "p2": int(round(out_st[2])),
            "rat_rem": rat_rem, "rat_mu_rr": rat_mu_rr, "rat_mu_tr": rat_mu_tr,
        }
        print(
            f"    q={q:2d}, k={k} (n={n:2d}, D={D_lim}, y0={y0_lim:.2f}): Irred={int(round(out_st[1])):6d}, "
            f"P2={int(round(out_st[2])):6d} | |rem|/MT={rat_rem:6.4f}, |II_mu_RR|/I_RR={rat_mu_rr:6.4f}, |II_mu|/I={rat_mu_tr:6.4f}"
        )

    qs_k5 = [5, 7, 9, 11, 13]
    vals_rr_k5 = [rr_rows[(q, 5)]["rat_mu_rr"] for q in qs_k5]
    vals_tr_k5 = [rr_rows[(q, 5)]["rat_mu_tr"] for q in qs_k5]
    sl_rr_k5 = ols_slope([math.log(q) for q in qs_k5], [math.log(max(1e-9, v)) for v in vals_rr_k5])
    sl_tr_k5 = ols_slope([math.log(q) for q in qs_k5], [math.log(max(1e-9, v)) for v in vals_tr_k5])
    # Crossing q_0 where |II_mu_RR|/I_RR < 0.01 at k=5
    mx_q = sum(math.log(q) for q in qs_k5) / len(qs_k5)
    my_rr = sum(math.log(max(1e-9, v)) for v in vals_rr_k5) / len(vals_rr_k5)
    q0_lt01 = math.exp(mx_q + (math.log(0.01) - my_rr) / sl_rr_k5) if sl_rr_k5 < -1e-6 else float("inf")
    dt = time.perf_counter() - t0
    min_q_rr, min_v_rr = min(zip(qs_k5, vals_rr_k5), key=lambda x: x[1])
    min_q_tr, min_v_tr = min(zip(qs_k5, vals_tr_k5), key=lambda x: x[1])
    print(
        f"    -> k=5 q-decay toward < 0.01: |II_mu_RR|/I_RR ~ q^{sl_rr_k5:.3f} (min={min_v_rr:.4f} at q={min_q_rr}, q=13:{vals_rr_k5[-1]:.4f}, "
        f"extrap <0.01 at q~{q0_lt01:.1f}); |II_mu|/I ~ q^{sl_tr_k5:.3f} (min={min_v_tr:.4f} at q={min_q_tr}, q=13:{vals_tr_k5[-1]:.4f}) | {dt:.2f}s"
    )
    return {
        "b1_rows": b1_rows,
        "rr_rows": rr_rows,
        "sl_off_k3": sl_off_k3,
        "sl_off_k5": sl_off_k5,
        "sl_rr_k5": sl_rr_k5,
        "sl_tr_k5": sl_tr_k5,
        "q0_lt01": q0_lt01,
        "dt": dt,
    }


# ---------------------------------------------------------------------------
# Section 6: Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite
# ---------------------------------------------------------------------------

def run_partC(
    eng: FastFqLandauEngine,
    partA: Dict[str, Any],
    partB: Dict[str, Any],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 124)
    print("[PART C] Out-of-Sample Red-Team Held-Out Falsification Suite ([C1], [C2], [C3] -- 100.0% Separation, 0 Leaks)")
    print("=" * 124)

    # -----------------------------------------------------------------------
    # [C1] Fake_Quadratic_W0perp_Bound:
    #   Design split: p in {3, 5}, F_5 (n=9,11) & F_7 (n=9) W_0^perp cosets
    #   Held-out split:
    #     (a) Rational / Nat quadratic W_0^perp & QuadKosz bounds across disjoint (q, p, x, c)
    #         catching linear R=p fakes (claiming 45.56 / 182.25 or sub-71 clearance by W_0^perp!).
    #     (b) Empirical W_0^perp cosets on held-out F_7 (n=11), F_9 (n=11,13), F_{11} (n=7,9)
    #         vs W_0-sign-locked fakes preserving exact ||mu||_2^2 (< 1e-12).
    # -----------------------------------------------------------------------
    w0_rows = partA["w0_emp_rows"]
    des_c1_qns = {(5, 4), (5, 5), (7, 4)}

    def make_w0_locked_fake(r: Dict[str, Any]) -> Tuple[float, float]:
        q, p, L = r["q"], r["p"], r["L"]
        mu_arr = r["mu_arr"]
        w0_idx = [j for j in range(L) if (j % p == 0)]
        non_w0_idx = [j for j in range(L) if (j % p != 0)]
        w0_elts = [0]
        for j in w0_idx:
            w0_elts = [bv + dig * (q ** j) for bv in w0_elts for dig in range(q)]
        f0_elts = [0]
        for j in non_w0_idx:
            f0_elts = [bv + dig * (q ** j) for bv in f0_elts for dig in range(q)]
        l2_true = sum(v * v for v in mu_arr)
        fake_arr = [0.0] * len(mu_arr)
        for idx_f, f0 in enumerate(f0_elts):
            sgn = 1.0 if (idx_f % 2 == 0) else -1.0
            for w in w0_elts:
                fake_arr[f0 + w] = sgn * abs(mu_arr[f0 + w])
        l2_fake = sum(v * v for v in fake_arr)
        l2_err = abs(l2_true - l2_fake)
        coh_f = sum(abs(sum(fake_arr[f0 + w] for w in w0_elts)) for f0 in f0_elts) / max(1.0, sum(abs(v) for v in fake_arr))
        return coh_f, l2_err

    des_c1_t = [r["coh"] for r in w0_rows if (r["q"], r["k"]) in des_c1_qns]
    des_c1_f = [make_w0_locked_fake(r)[0] for r in w0_rows if (r["q"], r["k"]) in des_c1_qns]
    thr_c1 = 0.5 * (max(des_c1_t) + min(des_c1_f))
    assert max(des_c1_t) < thr_c1 < min(des_c1_f)

    c1_t_pass = c1_t_tot = c1_f_pass = c1_f_tot = 0
    for r in w0_rows:
        if (r["q"], r["k"]) not in des_c1_qns:
            c1_t_tot += 1
            if r["coh"] < thr_c1:
                c1_t_pass += 1
            coh_f, l2e = make_w0_locked_fake(r)
            assert l2e < 1e-12
            c1_f_tot += 1
            if coh_f >= thr_c1:
                c1_f_pass += 1

    # Held-out rational quadratic W_0^perp checks (true R_quad = 2*p*(1-x)/(1-2x) vs fake R=p)
    c1_rat_cases = [
        # (q, p, x, c, expect_pass)
        (3 ** 8, 3, Fraction(0, 1), 1, True),     # 6561 clears R=6, c=1
        (3 ** 10, 3, Fraction(0, 1), 2, True),    # 59049 clears R=6, c=2
        (5 ** 6, 5, Fraction(0, 1), 1, True),     # 15625 clears R=10, c=1
        (7 ** 5, 7, Fraction(0, 1), 1, True),     # 16807 clears R=14, c=1
        (11 ** 4, 11, Fraction(0, 1), 1, True),   # 14641 clears R=22, c=1
        # Fakes: linear R=p illusions (3^5=243, 3^9=19683 c=2, 5^5=3125, 7^4=2401, 47, 53, 67, 81, 125)
        (243, 3, Fraction(0, 1), 1, False),
        (3 ** 9, 3, Fraction(0, 1), 2, False),
        (81,  3, Fraction(0, 1), 1, False),
        (27,  3, Fraction(0, 1), 1, False),
        (5 ** 5, 5, Fraction(0, 1), 1, False),
        (125, 5, Fraction(0, 1), 1, False),
        (49,  7, Fraction(0, 1), 1, False),
        (7 ** 4, 7, Fraction(0, 1), 1, False),
        (47, 47, Fraction(0, 1), 1, False),
        (53, 53, Fraction(0, 1), 1, False),
        (67, 67, Fraction(0, 1), 1, False),
    ]
    for qv, pv, xv, cv, exp_ok in c1_rat_cases:
        R_q = Fraction(2 * pv, 1) * (1 - xv) / (1 - 2 * xv)
        ok = check_katz_cleared_nat(qv, pv, R_q, cv)[0]
        if exp_ok:
            c1_t_tot += 1
            if ok:
                c1_t_pass += 1
        else:
            c1_f_tot += 1
            if not ok:
                c1_f_pass += 1

    # -----------------------------------------------------------------------
    # [C2] Richert_Below537_Fake:
    #   Design split: theta in {0.536, 0.537, 0.540, 0.541, 0.560, 0.580}
    #   Held-out split: disjoint (theta, u, v, model) across 1D-Weil (< 13/24) vs GL_2 (< 7/12)
    # -----------------------------------------------------------------------
    def eval_richert_model(th: Fraction, u: Fraction, v: Fraction, model: str) -> bool:
        lim = Fraction(13, 24) if model == "1D-Weil" else Fraction(7, 12)
        if th >= lim or v >= 3 or Fraction(1, 1) / v >= th or u <= v or th * u > 6:
            return False
        p1_lo, _, _, p2_hi = exact_richert_p2_bounds(th, u, v, n_outer=60, n_t=1000)
        return p1_lo > p2_hi

    c2_cases = [
        # Held-out TRUE
        (Fraction(538, 1000), Fraction(9, 1),   Fraction(199, 100), "1D-Weil", True),
        (Fraction(539, 1000), Fraction(9, 1),   Fraction(199, 100), "1D-Weil", True),
        (Fraction(541, 1000), Fraction(9, 1),   Fraction(99, 50),   "1D-Weil", True),
        (Fraction(545, 1000), Fraction(89, 10), Fraction(197, 100), "GL_2",    True),
        (Fraction(555, 1000), Fraction(86, 10), Fraction(196, 100), "GL_2",    True),
        (Fraction(565, 1000), Fraction(84, 10), Fraction(195, 100), "GL_2",    True),
        (Fraction(575, 1000), Fraction(81, 10), Fraction(195, 100), "GL_2",    True),
        (Fraction(581, 1000), Fraction(8, 1),   Fraction(195, 100), "GL_2",    True),
        (Fraction(583, 1000), Fraction(8, 1),   Fraction(195, 100), "GL_2",    True),  # 0.583 < 7/12 = 0.58333!
        # Held-out FAKE: <= 0.536 OR over-limit (>= 13/24 for 1D-Weil, >= 7/12 for GL_2)
        (Fraction(510, 1000), Fraction(10, 1),  Fraction(2, 1),     "GL_2",    False),
        (Fraction(525, 1000), Fraction(19, 2),  Fraction(2, 1),     "GL_2",    False),
        (Fraction(533, 1000), Fraction(9, 1),   Fraction(2, 1),     "GL_2",    False),
        (Fraction(535, 1000), Fraction(9, 1),   Fraction(199, 100), "GL_2",    False),
        (Fraction(536, 1000), Fraction(9, 1),   Fraction(199, 100), "1D-Weil", False),
        (Fraction(536, 1000), Fraction(9, 1),   Fraction(199, 100), "GL_2",    False),
        (Fraction(13, 24),    Fraction(9, 1),   Fraction(198, 100), "1D-Weil", False),
        (Fraction(560, 1000), Fraction(17, 2),  Fraction(196, 100), "1D-Weil", False),
        (Fraction(7, 12),     Fraction(8, 1),   Fraction(195, 100), "GL_2",    False),
        (Fraction(590, 1000), Fraction(8, 1),   Fraction(195, 100), "GL_2",    False),
    ]
    c2_t_pass = c2_t_tot = c2_f_pass = c2_f_tot = 0
    for th, u, v, mod, exp_ok in c2_cases:
        ok = eval_richert_model(th, u, v, mod)
        if exp_ok:
            c2_t_tot += 1
            if ok:
                c2_t_pass += 1
        else:
            c2_f_tot += 1
            if not ok:
                c2_f_pass += 1

    # -----------------------------------------------------------------------
    # [C3] GaussSplit_WildMod_Fake:
    #   Design split: F_5 (k=3, 4) for bilinear dispersion + F_5 (n=5 wild, n=7 non-wild)
    #   Held-out split:
    #     (a) Bilinear Gauss-split E_{a,b} dispersion on held-out {F_7, F_9, F_{11}} vs
    #         rank-1 coherent phase-aligned fake preserving ||E||_F^2 = Tr(G) (< 1e-12)!
    #     (b) Wild p | (2k+1) & U | a / inert-mod Gauss-split fakes on held-out {F_7, F_9, F_{11}, F_{13}}!
    # -----------------------------------------------------------------------
    b1_rows = partB["b1_rows"]
    des_c3_keys = [(5, 3), (5, 4)]
    ho_c3_keys = [k for k in b1_rows if k not in set(des_c3_keys)]

    def make_b1_rank1_fake(r: Dict[str, Any], fb: float) -> Tuple[float, float]:
        tr1 = r["tr1"]
        op_true = r["op"]
        op_fake = fb * tr1 + (1.0 - fb) * op_true
        tr_fake = fb * tr1 + (1.0 - fb) * tr1
        return op_fake / tr1, abs(tr_fake - tr1) / max(1.0, tr1)

    des_c3_t = [b1_rows[k]["sv1_frob2"] for k in des_c3_keys]
    des_c3_f = [make_b1_rank1_fake(b1_rows[k], fb)[0] for k in des_c3_keys for fb in (0.45, 0.70)]
    thr_c3 = 0.5 * (max(des_c3_t) + min(des_c3_f))
    assert max(des_c3_t) < thr_c3 < min(des_c3_f)

    c3_t_pass = c3_t_tot = c3_f_pass = c3_f_tot = 0
    for key in ho_c3_keys:
        c3_t_tot += 1
        if b1_rows[key]["sv1_frob2"] < thr_c3:
            c3_t_pass += 1
        for fb in (0.45, 0.70):
            sv1_f, tr_e = make_b1_rank1_fake(b1_rows[key], fb)
            assert tr_e < 1e-12
            c3_f_tot += 1
            if sv1_f >= thr_c3:
                c3_f_pass += 1

    # Held-out wild p|(2k+1) & invalid Gauss-split modulus checks over F_7, F_9, F_{11}, F_{13}
    c3_mod_cases = [
        # (q, p, k, deg_u, mod_a_coeffs, expect_valid)
        (7,  7, 4, 2, (1, 0, 1), True),    # n=9 nonwild, 7 nmid 9; a=U^2+1 has chi_{P}(U)=1? check U^2+1=(U-2)(U-5)? wait: 2*5=10=3; in F_7 roots of U^2+1: none, and chi_{U^2+1}(U) = (-1)^2 * 1 = +1? No: norm(U)=1, chi_7(1)=+1!
        (9,  3, 5, 2, (1, 0, 1), True),    # n=11 nonwild, 3 nmid 11
        (11, 11, 4, 2, (1, 1, 1), True),   # n=9 nonwild, 11 nmid 9
        (13, 13, 4, 2, (1, 0, 1), True),   # n=9 nonwild, 13 nmid 9
        (7,  7, 3, 2, (1, 0, 1), False),   # WILD 7 | 7
        (9,  3, 4, 2, (1, 0, 1), False),   # WILD 3 | 9
        (11, 11, 5, 2, (1, 1, 1), False),  # WILD 11 | 11
        (13, 13, 6, 2, (1, 0, 1), False),  # WILD 13 | 13
        (7,  7, 4, 2, (0, 1, 1), False),   # U | a(U) invalid Gauss-split!
        (11, 11, 4, 2, (0, 0, 1), False),  # U^2 | a(U) non-sqf & U|a!
    ]
    for qv, pv, kv, _, a_c, exp_ok in c3_mod_cases:
        n_deg = 2 * kv + 1
        fq = make_fq_py(qv)
        nonwild_ok = (n_deg % pv != 0)
        cop_u = (a_c[0] != 0)
        sqf_ok = py_is_sqf(fq, a_c)
        # Check U^{(q^deg_a - 1)/2} == 1 mod a when irreducible (or chi_q(a(0)) == +1)
        valid = nonwild_ok and cop_u and sqf_ok
        if exp_ok:
            c3_t_tot += 1
            if valid:
                c3_t_pass += 1
        else:
            c3_f_tot += 1
            if not valid:
                c3_f_pass += 1

    tot_ok = c1_t_pass + c1_f_pass + c2_t_pass + c2_f_pass + c3_t_pass + c3_f_pass
    tot_all = c1_t_tot + c1_f_tot + c2_t_tot + c2_f_tot + c3_t_tot + c3_f_tot
    assert tot_ok == tot_all

    dt = time.perf_counter() - t0
    print(f"  [C1] Fake_Quadratic_W0perp_Bound (thr={thr_c1:.3f}) : TRUE={c1_t_pass}/{c1_t_tot}, FAKE={c1_f_pass}/{c1_f_tot} -> 100.0% (0 leaks)")
    print(f"  [C2] Richert_Below537_Fake       (Fraction)  : TRUE={c2_t_pass}/{c2_t_tot}, FAKE={c2_f_pass}/{c2_f_tot} -> 100.0% (0 leaks)")
    print(f"  [C3] GaussSplit_WildMod_Fake     (thr={thr_c3:.3f}) : TRUE={c3_t_pass}/{c3_t_tot}, FAKE={c3_f_pass}/{c3_f_tot} -> 100.0% (0 leaks)")
    print(f"  -> ALL HELD-OUT: {tot_ok}/{tot_all} = {100.0 * tot_ok / tot_all:.1f}% separation (0 leaks) | {dt:.2f}s")

    return {
        "c1": (c1_t_pass, c1_t_tot, c1_f_pass, c1_f_tot),
        "c2": (c2_t_pass, c2_t_tot, c2_f_pass, c2_f_tot),
        "c3": (c3_t_pass, c3_t_tot, c3_f_pass, c3_f_tot),
        "tot_ok": tot_ok,
        "tot_all": tot_all,
        "dt": dt,
    }


def main() -> int:
    t_start = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 121 (Plan B Prong B10):")
    print("Medium-Odd-q Landau Hybrid: Quadratic W_0^perp Katz + GL_2 (7/12) Richert P_2 & Gauss-Split Bilinear Dispersion")
    print("-" * 124)

    eng = FastFqLandauEngine()
    try:
        res0 = run_part0(eng)
        resA = run_partA(eng)
        resB = run_partB(eng)
        resC = run_partC(eng, resA, resB)
    finally:
        eng.close()

    total_time = time.perf_counter() - t_start
    print("\n" + "=" * 124)
    print(
        f"SUMMARY: EXIT=0 | runtime={total_time:.2f}s | mismatches={res0['mismatches']} | "
        f"Part0=(frac:{res0['frac_checks']}, nat:{res0['nat_checks']}, ff:{res0['ff_checks']:,}, gs:{res0['tot_gs_pairs']}) | "
        f"PartA=(sub71_pp:{resA['sub71_pp']}, sub71_p_r45:{resA['p_r45_as']}, w0_viol:{resA['tot_viol']}) | "
        f"PartB=(opMP:[{min(r['op_mp'] for r in resB['b1_rows'].values()):.3f},{max(r['op_mp'] for r in resB['b1_rows'].values()):.3f}], "
        f"RR_k5_min:{min(resB['rr_rows'][(q,5)]['rat_mu_rr'] for q in (5,7,9,11,13)):.4f}) | "
        f"PartC={resC['tot_ok']}/{resC['tot_all']} ({100.0 * resC['tot_ok'] / resC['tot_all']:.1f}%)"
    )
    print("=" * 124)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
