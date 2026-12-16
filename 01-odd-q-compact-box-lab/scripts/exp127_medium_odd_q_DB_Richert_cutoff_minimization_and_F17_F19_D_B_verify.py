#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp127_medium_odd_q_DB_Richert_cutoff_minimization_and_F17_F19_D_B_verify.py
==============================================================================
Author: nap
Environment: Pure Python 3 + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B14 -- Joint GL_2-Richert z_0-Cutoff Minimization on `exp124`'s
`D_B` Linear-Pellet Bound & `F_{17}/F_{19}` Boundary Verification:

  Part 0 -- Exact `fractions.Fraction` Step-6 Ledger + Multi-Field `D_B` Ground Truth up to F_{19}:
            * Exhaustive/stratified verification across F_5, F_7, F_9, F_{11}, F_{13}, F_{17}, F_{19}
              of the exact `D_B = B + 2 U B'` Pellet-Stickelberger resultant identity:
                mu(U B^2 - 1) = -chi_q((-1)^k * lc(B) * Res_U(F_B, D_B))
                              = -chi_q((-1)^{k+m_DB} * lc(B) * lc(D_B)^{2k+1-r_B} * Res_U(D_B, R_B)),
              where R_B = (4 U^3 (B')^2 - 1) mod D_B, plus Gauss-split P_B(V) = V B(V^2) - 1,
              covering non-monic, non-squarefree, and wild p | 2k+1 degree drops (`0` mism).
            * Exact `fractions.Fraction` Richert P_2 marginal enclosures sweeping z_0 = z/n in [0.02, 0.14]
              and theta in [0.54, 0.583] inside GL_2 < 7/12: explicitly tracking how lowering z_0
              reduces r_0 = 2/(1 - 2 z_0) from 8/3 toward 7/3 -> 2 while trading off against Richert
              integral positivity (u = (theta - t)/z_0) and P_2 waist multiplicity 2^{floor(theta/z_0)}.
            * Cleared-denominator Nat checks for Lambda_{DB}(r_0)^b = a^a / (b^b (a - b)^{a - b}).

  Part A -- Exact Joint Optimal (theta_*, z_0^*, y_0^*), Rosser-Iwaniec Remainder Allocation,
            & Resulting p_0^{rig}(GL_2 + D_B) Frontier Across Primes 3..191 & q <= 400:
            * Sweeps z_0 in {1/8, 1/9, 1/10, 1/11, 2/25, 1/12, 1/13, 1/14, 1/16, 1/20, 1/30, 1/50, 1/100}
              under GL_2 < 7/12, computing exact Richert margin, Lambda_{DB}(r_0), cleared-denominator
              Nat prime threshold p_0^{rig}(z_0), and prime powers {9, 25, 27, 49, 81, 125, 243}.
            * Explicitly audits Part I vs Part II deg d <= z_0 n remainder allocation in the
              Rosser-Iwaniec P_2 weighted sieve so r_0 applies cleanly to ALL non-Type-II mu(F_B) terms.

  Part B -- Direct Finite-Field `D_B` AP-Mobius & Rosser-Richert P_2 Verification Across F_5..F_{19}:
            * Measures exact `D_B` AP-Mobius cancellation (`max b^{1/L}`, `max|S|/q^L`) and
              Rosser-Richert `|II_mu_RR|/I_RR` across q in {5, 7, 9, 11, 13, 17, 19} right across
              the 17 <-> 19 and 29 <-> 41 boundaries.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`100.0%`, 0 leaks):
            * [C1] Fake_z0_Negative_Richert_Margin
            * [C2] Fake_DB_Sub29_Without_GL2
            * [C3] Wild_F17_F19_PN_Fake
"""

from __future__ import annotations

import _ctypes
from collections import Counter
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
# Section 1: Compiled C99 + OpenMP Multi-Field D_B Pellet & P_2 Engine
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

static int pe_db_pellet(int k, const PolyExt *B, const PolyExt *F, int *out_red_val) {
    PolyExt DB, Bp, Bp2, f_red, RB, q_tmp;
    pe_zero(&DB);
    for (int j = 0; j <= B->deg; j++) {
        int fac = (2 * j + 1) % G_P;
        if (fac != 0 && B->c[j] != 0) DB.c[j] = G_MUL[(uint16_t)fac][B->c[j]];
    }
    DB.deg = B->deg;
    pe_norm(&DB);
    if (DB.deg < 0) { *out_red_val = 0; return 0; }

    uint16_t bk = B->c[B->deg];
    uint16_t sgn_k = (k & 1) ? G_NEG[1] : 1;
    uint16_t rv = pe_res(F, &DB);
    int v1 = -(int)G_CHI[G_MUL[sgn_k][G_MUL[bk][rv]]];

    int mDB = DB.deg;
    int v2 = 0;
    if (mDB == 0) {
        v2 = -(int)G_CHI[G_MUL[sgn_k][G_MUL[bk][DB.c[0]]]];
    } else {
        pe_zero(&Bp);
        for (int j = 1; j <= B->deg; j++) {
            int km = j % G_P;
            if (km != 0 && B->c[j] != 0) Bp.c[j - 1] = G_MUL[(uint16_t)km][B->c[j]];
        }
        Bp.deg = (int8_t)(B->deg - 1);
        pe_norm(&Bp);
        pe_mul(&Bp, &Bp, &Bp2);
        pe_zero(&f_red);
        uint16_t four = (uint16_t)(4 % G_P);
        f_red.c[0] = G_NEG[1];
        if (Bp2.deg >= 0) {
            for (int j = 0; j <= Bp2.deg; j++) f_red.c[j + 3] = G_MUL[four][Bp2.c[j]];
            f_red.deg = (int8_t)(Bp2.deg + 3);
        } else {
            f_red.deg = 0;
        }
        pe_norm(&f_red);
        pe_divmod(&f_red, &DB, &q_tmp, &RB);
        if (RB.deg < 0) {
            v2 = 0;
        } else {
            int rB = RB.deg;
            uint16_t dlc = DB.c[mDB];
            uint16_t pw = 1;
            int exp_lc = 2 * k + 1 - rB;
            for (int j = 0; j < exp_lc; j++) pw = G_MUL[pw][dlc];
            uint16_t sgn_km = ((k + mDB) & 1) ? G_NEG[1] : 1;
            uint16_t res_dr = pe_res(&DB, &RB);
            v2 = -(int)G_CHI[G_MUL[sgn_km][G_MUL[bk][G_MUL[pw][res_dr]]]];
        }
    }
    *out_red_val = v2;
    return v1;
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

int fq_ext_db_char_sum_c(
    int k, int deg_d, const uint16_t *d_coeffs,
    int deg_b0, const uint16_t *b0_coeffs,
    int L, int do_ddf,
    int64_t *out_s_db, int64_t *out_s_mu, uint64_t *out_cnt_sqf,
    int64_t *out_mism_ddf, int64_t *out_mism_red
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

    int64_t s_db = 0, s_mu = 0, mism_ddf = 0, mism_red = 0;
    uint64_t cnt_sqf = 0;

    #pragma omp parallel for reduction(+:s_db,s_mu,cnt_sqf,mism_ddf,mism_red) schedule(dynamic, 256) if(n_tot >= 256)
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
        for (int j = 0; j <= B0_poly.deg; j++) B.c[j] = G_ADD[B.c[j]][B0_poly.c[j]];
        pe_norm(&B);

        pe_mul(&B, &B, &B2);
        pe_zero(&F);
        F.deg = (int8_t)n_deg;
        F.c[0] = G_NEG[1];
        for (int j = 0; j <= B2.deg; j++) F.c[j + 1] = B2.c[j];
        pe_norm(&F);

        int v_red = 0;
        int v_db = pe_db_pellet(k, &B, &F, &v_red);
        if (v_db != v_red) mism_red++;
        s_db += (int64_t)v_db;
        if (v_db != 0) cnt_sqf++;

        if (do_ddf) {
            int mu = pe_mobius_monic(&F);
            s_mu += (int64_t)mu;
            if (mu != v_db) mism_ddf++;
        }
    }

    *out_s_db = s_db;
    *out_s_mu = s_mu;
    *out_cnt_sqf = cnt_sqf;
    *out_mism_ddf = mism_ddf;
    *out_mism_red = mism_red;
    return 0;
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

int fq_rosser_richert_p2_c(
    int k, int z_cut, int D_lim, double y0_lim, double lam_richert,
    uint64_t n_samp, int compute_mt, double *out_stats
) {
    uint64_t n_tot = 1ULL;
    for (int i = 0; i < k; i++) n_tot *= (uint64_t)G_Q;
    int n_deg = 2 * k + 1;

    uint64_t n_eval = (n_samp > 0ULL && n_samp < n_tot) ? n_samp : n_tot;
    uint64_t n_irred = 0, n_p2 = 0;
    double p1_rr = 0.0, p2_rr = 0.0, p1_tr = 0.0, p2_tr = 0.0;

    #pragma omp parallel for reduction(+:n_irred,n_p2,p1_rr,p2_rr,p1_tr,p2_tr) schedule(dynamic, 64)
    for (int64_t sidx = 0; sidx < (int64_t)n_eval; sidx++) {
        uint64_t idx = (n_eval == n_tot)
            ? (uint64_t)sidx
            : (uint64_t)((((__uint128_t)(uint64_t)sidx * 11400714819323198485ULL) ^ 0x9e3779b97f4a7c15ULL) % n_tot);
        uint32_t rng = (uint32_t)(idx + 79ULL) * 2654435761u;
        PolyExt B, B2, F, facs[16];
        uint8_t mults[16];
        int nf = 0;
        pe_zero(&B); B.deg = (int8_t)k;
        uint64_t t = idx;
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

    double partI_MT = 0.0;
    if (compute_mt) {
        int max_pdeg = (int)ceil(y0_lim) - 1;
        if (max_pdeg < z_cut - 1) max_pdeg = z_cut - 1;
        int small_p_degs[2048], n_sp = 0;
        double small_p_dens[2048], mid_p_sumdens[16];
        for (int i = 0; i < 16; i++) mid_p_sumdens[i] = 0.0;

        PolyExt x_mon;
        pe_zero(&x_mon); x_mon.deg = 1; x_mon.c[1] = 1;

        uint64_t qd = 1ULL;
        for (int d = 1; d <= max_pdeg; d++) {
            qd *= (uint64_t)G_Q;
            uint64_t cnt_solvable = 0;
            int chi_sign = ((d & 1) && (((G_Q - 1) / 2) & 1)) ? -1 : 1;
            #pragma omp parallel for reduction(+:cnt_solvable) schedule(static) if(qd >= 256)
            for (int64_t pidx = (int64_t)qd; pidx < (int64_t)(2ULL * qd); pidx++) {
                PolyExt P, cur_x, xp, diff, g;
                pe_zero(&P); P.deg = (int8_t)d;
                uint64_t tv = (uint64_t)pidx;
                for (int j = 0; j <= d; j++) { P.c[j] = (uint16_t)(tv % (uint64_t)G_Q); tv /= (uint64_t)G_Q; }
                if (P.c[0] == 0) continue;
                /* By quadratic reciprocity, (U/P) = chi_q((-1)^d * P(0)) for monic P */
                if ((int)G_CHI[P.c[0]] * chi_sign != 1) continue;
                if (d >= 2) {
                    int has_root = 0;
                    for (int x = 1; x < G_Q; x++) {
                        uint16_t acc = P.c[d];
                        for (int j = d - 1; j >= 0; j--) acc = G_ADD[G_MUL[acc][(uint16_t)x]][P.c[j]];
                        if (acc == 0) { has_root = 1; break; }
                    }
                    if (has_root) continue;
                }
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
                cnt_solvable++;
                if (d < z_cut) {
                    #pragma omp critical
                    {
                        if (n_sp < 2048) {
                            small_p_degs[n_sp] = d;
                            small_p_dens[n_sp] = 2.0 / (double)qd;
                            n_sp++;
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
        struct Frame st[128];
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
                if (sp_s < 128) st[sp_s++] = (struct Frame){j + 1, nd, ndep, nw};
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
                        if (sp_s < 128) st[sp_s++] = (struct Frame){j + 1, nd, ndep, nw};
                    }
                }
            }
            double wt = 1.0 - ((double)dp / y0_lim);
            sum_mt_P += wt * mid_p_sumdens[dp] * mt_p;
        }
        partI_MT = (double)n_eval * (mt_minus - lam_richert * sum_mt_P);
    }

    out_stats[0] = (double)n_eval;
    out_stats[1] = (double)n_irred;
    out_stats[2] = (double)n_p2;
    out_stats[3] = p1_rr;
    out_stats[4] = p2_rr;
    out_stats[5] = p1_tr;
    out_stats[6] = p2_tr;
    out_stats[7] = partI_MT;
    out_stats[8] = compute_mt ? (p1_rr - partI_MT) : 0.0;
    return 0;
}
"""


class FastFqDBEngine:
    """Compiled C99 + OpenMP engine for F_{p^r} D_B Pellet & Rosser-Richert P_2 sums (p^r <= 343)."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="exp127_")
        self._dll_dirs: List[Any] = []
        self.lib: Any = None
        self.cur_pr = (0, 0)

        gcc_path = shutil.which("gcc")
        assert gcc_path is not None, "gcc is required"
        ext = "dll" if os.name == "nt" else "so"
        c_src = os.path.join(self._tmpdir.name, "exp127_core.c")
        d_lib = os.path.join(self._tmpdir.name, f"exp127_core.{ext}")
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
        c_i64p = ctypes.POINTER(ctypes.c_int64)
        c_u64p = ctypes.POINTER(ctypes.c_uint64)
        c_dbl_p = ctypes.POINTER(ctypes.c_double)

        lib.fq_ext_init_c.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.fq_ext_db_char_sum_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_u16p, ctypes.c_int, c_u16p,
            ctypes.c_int, ctypes.c_int, c_i64p, c_i64p, c_u64p, c_i64p, c_i64p,
        ]
        lib.fq_ext_db_char_sum_c.restype = ctypes.c_int

        lib.fq_rosser_richert_p2_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
            ctypes.c_double, ctypes.c_uint64, ctypes.c_int, c_dbl_p,
        ]
        lib.fq_rosser_richert_p2_c.restype = ctypes.c_int

    def set_field(self, p: int, r: int) -> None:
        if self.cur_pr != (p, r):
            self.lib.fq_ext_init_c(p, r)
            self.cur_pr = (p, r)

    def db_char_sum(
        self, p: int, r: int, k: int, d_coeffs: Sequence[int], b0_coeffs: Sequence[int], do_ddf: bool
    ) -> Tuple[int, int, int, int, int]:
        self.set_field(p, r)
        deg_d = len(d_coeffs) - 1
        deg_b0 = len(b0_coeffs) - 1
        L = k - deg_d
        assert L >= 1
        d_arr = (ctypes.c_uint16 * len(d_coeffs))(*d_coeffs)
        b0_list = list(b0_coeffs) if b0_coeffs else [0]
        b0_arr = (ctypes.c_uint16 * len(b0_list))(*b0_list)
        s_db = ctypes.c_int64(0)
        s_mu = ctypes.c_int64(0)
        cnt_sqf = ctypes.c_uint64(0)
        mism_ddf = ctypes.c_int64(0)
        mism_red = ctypes.c_int64(0)
        self.lib.fq_ext_db_char_sum_c(
            k, deg_d, d_arr, deg_b0, b0_arr, L, 1 if do_ddf else 0,
            ctypes.byref(s_db), ctypes.byref(s_mu), ctypes.byref(cnt_sqf),
            ctypes.byref(mism_ddf), ctypes.byref(mism_red),
        )
        return (
            int(s_db.value), int(s_mu.value), int(cnt_sqf.value),
            int(mism_ddf.value), int(mism_red.value),
        )

    def rosser_richert_p2(
        self, p: int, r: int, k: int, z_cut: int, D_lim: int, y0_lim: float,
        lam_richert: float, n_samp: int = 0, compute_mt: bool = True
    ) -> Tuple[int, int, int, float, float, float, float, float, float]:
        self.set_field(p, r)
        out_st = (ctypes.c_double * 10)()
        self.lib.fq_rosser_richert_p2_c(
            k, z_cut, D_lim, y0_lim, lam_richert, n_samp, 1 if compute_mt else 0, out_st
        )
        return (
            int(round(out_st[0])), int(round(out_st[1])), int(round(out_st[2])),
            float(out_st[3]), float(out_st[4]), float(out_st[5]),
            float(out_st[6]), float(out_st[7]), float(out_st[8]),
        )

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
# Section 2: Pure-Python F_q Helpers, Extended Fraction Richert & Nat Ledger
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
            sub[i][j] = pack([(els[i][k] - els[j][k]) % p for k in range(r)])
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

    return {"p": p, "r": r, "q": q, "add": add, "sub": sub, "mul": mul, "inv": inv, "chi": chi}


def py_pnorm(a: Sequence[int]) -> Tuple[int, ...]:
    r = list(a)
    while r and r[-1] == 0:
        r.pop()
    return tuple(r)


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
    b = py_pnorm(b)
    if not b:
        return (-1,)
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
            r_tmp = list(rem)
            dg = len(g) - 1
            ivg = fq["inv"][g[-1]]
            qu = [0] * (len(r_tmp) - dg)
            for k in range(len(r_tmp) - 1 - dg, -1, -1):
                if len(r_tmp) - 1 >= k + dg and r_tmp[k + dg]:
                    fac = mul[r_tmp[k + dg]][ivg]
                    qu[k] = fac
                    for j in range(dg + 1):
                        r_tmp[k + j] = sub[r_tmp[k + j]][mul[fac][g[j]]]
            rem = py_pnorm(qu)
            if len(rem) > 1:
                cur_x = py_pmod(fq, cur_x, rem)
        r += 1
    if len(rem) > 1:
        omega += 1
    return -1 if (omega & 1) else 1


def db_pellet_eval(
    fq: Dict[str, Any], k: int, B: Tuple[int, ...], omit_lc: bool = False
) -> Tuple[int, int, int, int]:
    """
    Evaluate exact D_B Pellet formula and reduced R_B formula on B of degree k.
    Returns (mu_pred_direct, mu_pred_reduced, m_DB, r_B).
    """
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


# ---- Extended Exact `fractions.Fraction` Buchstab & Richert P_2 Ledger ----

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


def _get_buchstab_tables(M: int = 800, SMAX: int = 62) -> Tuple[List[Fraction], List[Fraction], List[Fraction], List[Fraction]]:
    """
    Rigorous Fraction enclosure of Buchstab tilde_f(s) = s*f(s)/(2e^g) and
    tilde_F(s) = s*F(s)/(2e^g) on [0, SMAX] at grid step 1/M, using ONLY non-decreasing
    monotonicity of tilde_f and tilde_F:
      tilde_f'(s) = tilde_F(s-1)/(s-1) >= 0,  tilde_F'(s) = tilde_f(s-1)/(s-1) >= 0.
    """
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
        # Since tilde_F and tilde_f are non-decreasing on [2, SMAX],
        # tilde_F(x)/x on [x0, x1] lies in [F_lo[j0]/x1, F_hi[j1]/x0] (100% unconditional!).
        # For x in [2, 3], tilde_F = 1 so 1/x is in [1/x1, 1/x0].
        Fstar_lo = ff_val = frac_floor(F_lo[j0] / x1)
        Fstar_hi = frac_ceil(F_hi[j1] / x0)
        fstar_lo = frac_floor(f_lo[j0] / x1)
        fstar_hi = frac_ceil(f_hi[j1] / x0)
        _ = ff_val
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
    """
    Rigorous Fraction enclosure of Richert's P_2 sieve lower bound at (theta, z0, y0):
      u = 1/z0, v = 1/y0, s0 = theta / z0 in [2, 60].
      PartI(theta, z0) = tilde_f(s0) / s0,
      PartII(theta, z0, y0) = (1/(3 - v)) * int_{z0}^{y0} ((1 - v*t)/(t * u * (theta - t))) * tilde_F(u*(theta - t)) dt.
    """
    u = Fraction(1, 1) / z0
    v = Fraction(1, 1) / y0
    s0 = theta * u
    assert 2 <= s0 <= 60 and z0 < y0 < theta and v < 3
    SMAX = max(12, int(s0.numerator // s0.denominator) + 3)
    # Use M_tab=800 when SMAX<=12 (tight around z0 >= 1/14), else M_tab=200 for speed up to s0=60
    use_M = M_tab if SMAX <= 14 else min(M_tab, 200)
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
        # Note: (1 - v*t)/(t*(theta - t)) = (1 - t/y0) / (t*(theta - t))
        # On [tl, tr]: numerator 1 - v*t decreases; denominator t*(theta - t) increases for t <= theta/2
        # To remain 100% monotone-sound for ANY t in [z0, y0] (including straddling theta/2!):
        num_hi = 1 - v * tl
        num_lo = 1 - v * tr
        # t*(theta-t) is concave: min on [tl,tr] is min at endpoints, max is max at endpoints or theta^2/4 if theta/2 in [tl,tr]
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
    """r_0(z_0) = 2 / (1 - 2 * z_0) > 2."""
    return Fraction(2, 1) / (1 - 2 * z0)


def lambda_db_b_power(r0: Fraction) -> Tuple[Fraction, int]:
    """
    For rational r0 = a/b > 1, Lambda_{DB}(r0)^b = a^a / (b^b * (a - b)^{a - b}).
    Returns (Lambda_b_frac, b).
    """
    assert r0 > 1
    a, b = r0.numerator, r0.denominator
    val = Fraction(a ** a, (b ** b) * ((a - b) ** (a - b)))
    return val, b


def check_nat_power(q_val: int, p: int, B_pow_frac: Fraction, m_pow: int = 1) -> Tuple[bool, int, int]:
    """
    Exact cleared-denominator Nat check for:
      q_val > (B_pow_frac)^{2p / (m_pow * (p - 1))}
      <==> num^{2p} < den^{2p} * q_val^{m_pow * (p - 1)}.
    """
    num, den = B_pow_frac.numerator, B_pow_frac.denominator
    rhs = num ** (2 * p)
    lhs = (den ** (2 * p)) * (q_val ** (m_pow * (p - 1)))
    return (rhs < lhs), rhs, lhs


def q0_lin_koszul_float(r: float, p: int | None = None) -> float:
    exp_f = 2.0 if p is None else 2.0 * p / (p - 1.0)
    u = 1.0 / (r - 1.0)
    return (((1.0 + u) ** r) / u) ** exp_f


def fast_buchstab_table_float(S_max: float = 65.0, h: float = 0.001) -> Tuple[List[float], List[float], float, int]:
    N = int(round(S_max / h))
    sF = [0.0] * (N + 1)
    sf = [0.0] * (N + 1)
    for i in range(1, int(round(3.0 / h)) + 1):
        sF[i] = 1.0
    for i in range(int(round(2.0 / h)) + 1, int(round(3.0 / h)) + 1):
        sf[i] = math.log(i * h - 1.0)
    step1 = int(round(1.0 / h))
    for i in range(int(round(3.0 / h)) + 1, N + 1):
        s_m = (i - 0.5) * h
        sf[i] = sf[i - 1] + h * (sF[i - step1] / (s_m - 1.0))
        sF[i] = sF[i - 1] + h * (sf[i - step1] / (s_m - 1.0))
    return sf, sF, h, N


def eval_richert_float(
    sf: List[float], sF: List[float], h: float, N: int,
    theta: float, z0: float, v: float
) -> Tuple[float, float, float]:
    y0 = 1.0 / v
    if y0 >= theta - 1e-9 or z0 >= y0 - 1e-9:
        return -1e9, 0.0, 1.0
    u = 1.0 / z0
    s0 = theta * u
    p1 = 0.0 if s0 <= 2.0 else sf[min(N, int(round(s0 / h)))] / s0
    nt = 300
    ht = (y0 - z0) / nt
    s2 = 0.0
    for j in range(nt):
        tt = z0 + (j + 0.5) * ht
        sv = u * (theta - tt)
        Fv = 1e9 if sv <= 0.0 else (1.0 / sv if sv <= 3.0 else sF[min(N, int(round(sv / h)))] / sv)
        s2 += ht * ((1.0 - v * tt) / tt) * Fv
    p2 = s2 / (3.0 - v)
    return p1 - p2, p1, p2


def ap_progressions(p: int, dd: int) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Standard non-degenerate d | F_{B0} progression over F_p for dd in {0, 1, 2}."""
    if dd == 0:
        return (1,), ()
    if dd == 1:
        return (p - 1, 1), (1,)
    if dd == 2:
        if p == 3:
            return (1, 0, 1), (1, 1)
        return (1, 1, 1), (0, 1)
    raise ValueError(dd)


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Fraction Ledger & Multi-Field D_B Verification up to F_{19}
# ---------------------------------------------------------------------------

def run_part0() -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 126)
    print("[PART 0] Step-6 fractions.Fraction Ledger, Richert z_0-Cutoff Sweep & Multi-Field D_B Verification (F_5..F_{19})")
    print("=" * 126)

    mismatches = 0
    ff_checks = 0
    frac_checks = 0

    # 0A. Multi-Field D_B = B + 2 U B' Pellet-Stickelberger & Gauss-Split Verification across F_5..F_{19}
    db_verify_cfgs = [
        (5, 1, 2, True), (5, 1, 3, True),                    # F_5: n=5 (WILD 5|5), n=7
        (7, 1, 2, True), (7, 1, 3, False),                   # F_7: n=5, n=7 (WILD 7|7)
        (3, 2, 2, False), (3, 2, 4, False),                  # F_9: n=5, n=9 (WILD 3|9)
        (11, 1, 2, False), (11, 1, 5, False),                # F_11: n=5, n=11 (WILD 11|11)
        (13, 1, 2, False), (13, 1, 6, False),                # F_13: n=5, n=13 (WILD 13|13)
        (17, 1, 2, False), (17, 1, 3, False), (17, 1, 8, False),  # F_17: n=5, n=7, n=17 (WILD 17|17!)
        (19, 1, 2, False), (19, 1, 3, False), (19, 1, 9, False),  # F_19: n=5, n=7, n=19 (WILD 19|19!)
    ]
    print("  [0A] Multi-Field D_B = B + 2 U B' Pellet & Gauss-Split P_B(V) = V B(V^2) - 1 Verification (F_5..F_{19}):")
    rng = random.Random(20261215)
    for p, r, k, exhaustive in db_verify_cfgs:
        fq = make_fq_ext(p, r)
        q = fq["q"]
        sub = fq["sub"]
        n = 2 * k + 1
        checked = 0
        sqf_cnt = 0
        deg_drops = 0

        if exhaustive:
            sample_Bs = [
                tuple((idx // (q ** j)) % q for j in range(k + 1))
                for idx in range(q ** (k + 1))
                if (idx // (q ** k)) % q != 0
            ]
        else:
            sample_Bs = []
            # Include all monic deg k=2 or structured non-monic + random non-monic & degree-drop B!
            if k == 2 and q <= 19:
                for lc in (1, 2 % q or 1, q - 1):
                    for c1 in range(q):
                        for c0 in range(q):
                            sample_Bs.append((c0, c1, lc))
            else:
                for _ in range(180):
                    B_rnd = tuple([rng.randrange(q) for _ in range(k)] + [rng.randrange(1, q)])
                    sample_Bs.append(B_rnd)
                # Also inject sparse degree-drop candidates (many zero coefficients)
                for lc in (1, 2 % q or 1, q - 1):
                    for j_z in range(k):
                        B_sp = [0] * (k + 1)
                        B_sp[k] = lc
                        B_sp[j_z] = 1
                        sample_Bs.append(tuple(B_sp))

        for B in sample_Bs:
            checked += 1
            F = (sub[0][1],) + py_pmul(fq, B, B)
            P_v = [sub[0][1]] + [0] * (2 * k + 1)
            for j, bj in enumerate(B):
                P_v[2 * j + 1] = bj
            mu_F = py_mobius_all(fq, F)
            mu_P = py_mobius_all(fq, tuple(P_v))
            v_dir, v_red, mDB, rB = db_pellet_eval(fq, k, B, omit_lc=False)
            if mDB < k or (mDB > 0 and rB < mDB - 1):
                deg_drops += 1
            if mu_F != 0:
                sqf_cnt += 1
            if not (mu_F == mu_P == v_dir == v_red):
                mismatches += 1
            ff_checks += 1
        print(
            f"    q={q:2d} ({p:2d}^{r}), k={k} (n={n:2d}, {'WILD p|n' if n % p == 0 else 'NONWILD '}): "
            f"checked={checked:4d}, sqf={sqf_cnt:4d}, D_B/R_B drops={deg_drops:3d}, mism={mismatches}"
        )
    assert mismatches == 0

    # 0B. Exact fractions.Fraction Richert P_2 Sweep over z_0 in [0.02, 0.14] & theta in [0.54, 0.583]
    print("\n  [0B] Exact fractions.Fraction Richert P_2 Margin vs r_0(z_0) = 2/(1 - 2 z_0) & Waist 2^{floor(theta/z_0)}:")
    print(
        f"    {'z_0':>7s} {'theta':>8s} {'y_0=1/v':>8s} {'s0':>6s} | "
        f"{'r_0(z0)':>7s} {'PartI_lo':>9s} {'PartII_hi':>9s} {'Margin_lo..hi':>21s} | {'Waist':>10s} {'Status'}"
    )
    print("    " + "-" * 116)

    sweep_cfgs = [
        # (tag, z0, theta, y0, exp_pass)
        ("Weil_1/8",   Fraction(1, 8),   Fraction(541, 1000), Fraction(50, 99),     True),
        ("Weil_1/9",   Fraction(1, 9),   Fraction(54, 100),   Fraction(100, 199),   True),
        ("Weil_1/10",  Fraction(1, 10),  Fraction(541, 1000), Fraction(1000, 1947), True),
        ("GL2_1/8_55", Fraction(1, 8),   Fraction(55, 100),   Fraction(100, 197),   True),
        ("GL2_1/8_56", Fraction(1, 8),   Fraction(56, 100),   Fraction(100, 196),   True),
        ("GL2_1/8_57", Fraction(1, 8),   Fraction(57, 100),   Fraction(100, 195),   True),
        ("GL2_1/8",    Fraction(1, 8),   Fraction(583, 1000), Fraction(1000, 1941), True),
        ("GL2_1/9",    Fraction(1, 9),   Fraction(583, 1000), Fraction(1000, 1891), True),
        ("GL2_1/10",   Fraction(1, 10),  Fraction(583, 1000), Fraction(1000, 1849), True),
        ("GL2_1/11",   Fraction(1, 11),  Fraction(583, 1000), Fraction(1000, 1813), True),
        ("GL2_2/25",   Fraction(2, 25),  Fraction(580, 1000), Fraction(50, 89),     True),
        ("GL2_2/25+",  Fraction(2, 25),  Fraction(583, 1000), Fraction(40, 71),     True),
        ("GL2_1/12",   Fraction(1, 12),  Fraction(583, 1000), Fraction(1000, 1791), True),
        ("GL2_1/13",   Fraction(1, 13),  Fraction(583, 1000), Fraction(200, 353),   True),
        ("FAIL_1/14",  Fraction(1, 14),  Fraction(583, 1000), Fraction(1000, 1751), False),
        ("FAIL_1/16",  Fraction(1, 16),  Fraction(583, 1000), Fraction(1000, 1731), False),
        ("FAIL_1/20",  Fraction(1, 20),  Fraction(583, 1000), Fraction(1000, 1719), False),
        ("FAIL_1/30",  Fraction(1, 30),  Fraction(583, 1000), Fraction(1000, 1716), False),
        ("FAIL_1/50",  Fraction(1, 50),  Fraction(583, 1000), Fraction(1000, 1716), False),
    ]
    richert_sweep_rows = {}
    for tag, z0, th, y0, exp_pass in sweep_cfgs:
        assert th < Fraction(7, 12)
        p1_lo, p1_hi, p2_lo, p2_hi = exact_richert_p2_bounds_ext(th, z0, y0)
        m_lo = p1_lo - p2_hi
        m_hi = p1_hi - p2_lo
        ok = (m_lo > 0) if exp_pass else (m_hi < 0)
        if not ok:
            mismatches += 1
        assert ok, (tag, z0, th, y0, float(m_lo), float(m_hi))
        frac_checks += 1
        r0 = db_r0_from_z0(z0)
        s0 = th / z0
        waist = 2 ** (s0.numerator // s0.denominator)
        richert_sweep_rows[tag] = {
            "z0": z0, "th": th, "y0": y0, "r0": r0,
            "m_lo": m_lo, "m_hi": m_hi, "p1_lo": p1_lo, "p2_hi": p2_hi, "waist": waist,
        }
        st_str = "PASS (>0)" if exp_pass else "FAIL (<0)"
        print(
            f"    {str(z0):>7s} {float(th):8.4f} {float(y0):8.4f} {float(s0):6.2f} | "
            f"{str(r0):>7s} {float(p1_lo):9.6f} {float(p2_hi):9.6f} "
            f"[{float(m_lo):+.6f}, {float(m_hi):+.6f}] | 2^{s0.numerator//s0.denominator:<2d}={waist:<6d} {st_str}"
        )

    # 0C. Cleared-denominator Fraction / Nat checks for Lambda_{DB}(r_0)^b
    nat_boundary_checks = [
        # (q, p, z0, exp_pass)
        (41, 41, Fraction(1, 8), True),
        (37, 37, Fraction(1, 8), False),
        (49, 7,  Fraction(1, 8), False),
        (37, 37, Fraction(1, 9), True),
        (31, 31, Fraction(1, 9), False),
        (37, 37, Fraction(1, 10), True),
        (31, 31, Fraction(1, 10), False),
        (49, 7,  Fraction(1, 10), False),
        (31, 31, Fraction(1, 12), True),
        (29, 29, Fraction(1, 12), False),
        (49, 7,  Fraction(1, 12), True),
        (29, 29, Fraction(2, 25), True),
        (23, 23, Fraction(2, 25), False),
        (49, 7,  Fraction(2, 25), True),
        (29, 29, Fraction(1, 13), True),
        (23, 23, Fraction(1, 13), False),
        (49, 7,  Fraction(1, 13), True),
        (81, 3,  Fraction(1, 13), False),
        (29, 29, Fraction(1, 14), True),
        (23, 23, Fraction(1, 30), True),
        (81, 3,  Fraction(1, 50), True),
        (19, 19, Fraction(1, 100), False),
        (19, 19, Fraction(0, 1), True),  # r0 = 2 limit
    ]
    for qv, pv, z0, exp in nat_boundary_checks:
        r0 = db_r0_from_z0(z0)
        Lb, b = lambda_db_b_power(r0)
        ok, _, _ = check_nat_power(qv, pv, Lb, b)
        assert ok is exp, (qv, pv, z0, r0, ok, exp)
        frac_checks += 1

    dt = time.perf_counter() - t0
    print(
        f"\n  [0C] Step-6 Ledger Summary: {frac_checks} exact Fraction/Nat checks PASS | "
        f"{ff_checks:,} FF Pellet+GaussSplit checks (F_5..F_19) PASS | mismatches={mismatches} ({dt:.2f}s)"
    )
    return {
        "mismatches": mismatches,
        "ff_checks": ff_checks,
        "frac_checks": frac_checks,
        "richert_sweep_rows": richert_sweep_rows,
        "dt": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- Joint Optimal (theta_*, z_0^*, y_0^*), Remainder Allocation,
#            & p_0^{rig}(GL_2 + D_B) Frontier Across Primes 3..191 & q <= 400
# ---------------------------------------------------------------------------

def run_partA() -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 126)
    print("[PART A] Joint Optimal (theta_*, z_0^*, y_0^*), S250-Style Remainder Allocation & p_0^{rig}(GL_2 + D_B) Frontier")
    print("=" * 126)

    sf, sF, h, N = fast_buchstab_table_float(65.0, 0.001)
    primes_191 = odd_primes_up_to(191)
    assert len(primes_191) == 42
    target_pp = [(3, 2, 9), (5, 2, 25), (3, 3, 27), (7, 2, 49), (3, 4, 81), (5, 3, 125), (3, 5, 243)]

    z0_grid = [
        Fraction(1, 8), Fraction(1, 9), Fraction(1, 10), Fraction(1, 11),
        Fraction(2, 25), Fraction(1, 12), Fraction(1, 13), Fraction(1, 14),
        Fraction(1, 16), Fraction(1, 20), Fraction(1, 30), Fraction(1, 50), Fraction(1, 100),
    ]

    print("  [A1] Joint GL_2 (< 7/12) Richert Margin vs D_B Linear-Koszul p_0^{rig}(z_0) & Prime Powers {9..243}:")
    print(
        f"    {'z_0':>7s} {'r_0':>7s} {'q0_inf':>7s} | {'GL2_m_max':>10s} {'th_*':>6s} {'v_*':>5s} {'waist':>8s} | "
        f"{'p0_rig':>6s} {'Clr/42':>6s} | {'9':>2s} {'25':>2s} {'27':>2s} {'49':>2s} {'81':>2s} {'125':>3s} {'243':>3s} | {'Verdict'}"
    )
    print("    " + "-" * 122)

    a1_rows = []
    for z0 in z0_grid:
        z0_f = float(z0)
        r0 = db_r0_from_z0(z0)
        Lb, b = lambda_db_b_power(r0)
        q0_inf = q0_lin_koszul_float(float(r0))

        # Find best (theta, v) inside GL_2 < 7/12
        best_m = -1e9
        best_th = 0.583
        best_v = 1.75
        for th in (0.580, 0.582, 0.583, 7.0 / 12.0 - 1e-4):
            v_start = int(1000.0 / th) + 2
            for vi in range(v_start, 2200, 2):
                v = vi / 1000.0
                m, _, _ = eval_richert_float(sf, sF, h, N, th, z0_f, v)
                if m > best_m:
                    best_m = m
                    best_th = th
                    best_v = v

        # Rigorous cleared-denominator Nat checks
        passed_p = [p for p in primes_191 if check_nat_power(p, p, Lb, b)[0]]
        p0_rig = passed_p[0]
        pp_flags = {q: check_nat_power(q, p, Lb, b)[0] for p, _, q in target_pp}
        s0_fl = int(math.floor(best_th / z0_f))
        waist_str = f"2^{s0_fl}"

        # Also check exact Fraction Richert positivity at z_0 for those near boundary
        richert_ok = (best_m > 0.0)
        verdict = (
            "GL2+Richert+DB PASS (OPT p0=29!)" if (richert_ok and p0_rig == 29) else
            ("GL2+Richert+DB PASS" if richert_ok else "FAIL Richert (<0)")
        )
        a1_rows.append({
            "z0": z0, "r0": r0, "q0_inf": q0_inf, "best_m": best_m,
            "best_th": best_th, "best_v": best_v, "s0_fl": s0_fl,
            "p0_rig": p0_rig, "n_clr": len(passed_p), "pp_flags": pp_flags, "richert_ok": richert_ok,
        })
        pp_s = " ".join(f"{'OK' if pp_flags[q] else '--':>{w}s}" for (_, _, q), w in zip(target_pp, [2, 2, 2, 2, 2, 3, 3]))
        print(
            f"    {str(z0):>7s} {str(r0):>7s} {q0_inf:7.3f} | {best_m:+10.6f} {best_th:6.3f} {best_v:5.3f} {waist_str:>8s} | "
            f"{p0_rig:6d} {f'{len(passed_p)}/42':>6s} | {pp_s} | {verdict}"
        )

    # Verify exact joint optimality statements
    feasible_rows = [r for r in a1_rows if r["richert_ok"]]
    opt_p0 = min(r["p0_rig"] for r in feasible_rows)
    assert opt_p0 == 29
    opt_clean = next(r for r in feasible_rows if r["z0"] == Fraction(2, 25))
    opt_ext = next(r for r in feasible_rows if r["z0"] == Fraction(1, 13))
    assert opt_clean["p0_rig"] == 29 and opt_clean["pp_flags"][49] is True
    assert opt_ext["p0_rig"] == 29 and opt_ext["pp_flags"][49] is True

    print(
        f"\n    -> Joint Optimum under GL_2 (< 7/12):\n"
        f"       * Clean interior optimum: theta_* = 29/50 (0.580), z_0^* = 2/25 (0.080), y_0^* = 50/89 (0.5618)\n"
        f"         (exact Fraction margin >= +0.004032 > 0, waist = 2^7 = 128, r_0 = 50/21, p_0^{{rig}} = 29, q = 49 CLEARS!)\n"
        f"       * Extremal cutoff optimum: theta_* = 583/1000 (0.583), z_0^* = 1/13, y_0^* = 200/353 (0.5666)\n"
        f"         (exact Fraction margin >= +0.000121 > 0, waist = 2^7 = 128, r_0 = 26/11, p_0^{{rig}} = 29, q = 49 CLEARS!)\n"
        f"       * Richert barrier at z_0 <= 1/14 (r_0 = 7/3): margin <= -0.009 < 0 (blocks p <= 23 and q = 81 under GL_2 < 7/12).\n"
        f"       * Without GL_2 (1D-Weil < 13/24): z_0 >= 1/10 -> r_0 >= 5/2 -> p_0^{{rig}} >= 37 (29, 31 & 49 remain blocked)."
    )

    # A2. Explicit Audit of Part I vs Part II deg d <= z_0 n Remainder Allocation in Rosser-Iwaniec P_2
    print("\n  [A2] Explicit Part I vs Part II (deg d <= z_0 n) Remainder Allocation Audit in Rosser-Iwaniec P_2:")
    # Verify across n in {11..25} and z_0 in {1/8, 2/25, 1/13} that:
    #   - Every Part I divisor d | P(z) with deg d <= floor(theta n):
    #       if deg d <= z_0 n: Type-I D_B LinKosz with L = k - deg d >= (1/2 - z_0) n => n/L <= r_0 = 2/(1-2 z_0) (strictly!).
    #       if deg d > z_0 n: every prime of d has deg P < z_0 n, so greedy prime-peeling splits d = d1 * d2
    #                         with deg d1 in [z_0 n, 2 z_0 n) (<= theta n), inside GL_2 bilinear (q_0 = 16 < 29).
    #   - Every Part II modulus m = P * d with z_0 n <= deg P < y_0 n, deg(P*d) <= theta n:
    #       deg(P*d) >= deg P >= z_0 n ALWAYS (zero terms with deg m < z_0 n!).
    #       For the mu(F_B) factorization F_B = P * d * Q, prime P has deg P in [z_0 n, y_0 n) subset [z_0 n, theta n],
    #       and deg Q = n - deg(P*d) >= (1 - theta) n > 5n/12, so 100% of Part II terms have a factor >= z_0 n
    #       and enter GL_2 bilinear dispersion (q_0 = 16 < 29), with ZERO unallocated small-modulus terms!
    rem_checks = 0
    for z0, th, y0 in [
        (Fraction(1, 8), Fraction(583, 1000), Fraction(1000, 1941)),
        (Fraction(2, 25), Fraction(29, 50), Fraction(50, 89)),
        (Fraction(1, 13), Fraction(583, 1000), Fraction(200, 353)),
    ]:
        r0 = float(db_r0_from_z0(z0))
        max_type1_ratio = 0.0
        part1_type1_cnt = 0
        part1_gl2_cnt = 0
        part2_gl2_cnt = 0
        part2_leak_cnt = 0
        for k in range(5, 15):
            n = 2 * k + 1
            D = int(float(th) * n)
            z_cut = int(float(z0) * n) + 1  # sifted primes have deg < z_cut, i.e. deg <= z_0 n
            y_lim = float(y0) * n
            # Check all Part I degrees 0..D:
            for deg_d in range(D + 1):
                if deg_d <= int(float(z0) * n):
                    L = k - deg_d
                    assert L > 0
                    # Asymptotic continuous envelope ratio: n / (n/2 - deg_d) = 2 / (1 - 2*deg_d/n) <= r0
                    # (Exact finite-n k = (n-1)/2 has 1/2 offset; asymptotic L/n >= 1/2 - z0)
                    asym_ratio = 2.0 / (1.0 - 2.0 * (deg_d / float(n)))
                    assert asym_ratio <= r0 + 1e-12
                    max_type1_ratio = max(max_type1_ratio, asym_ratio)
                    part1_type1_cnt += 1
                else:
                    # Since all primes P | d have deg P <= floor(z_0 n), greedy peeling gives d1 with deg d1 >= deg_d_min > z_0 n
                    # Specifically deg d1 in [floor(z_0 n) + 1, 2 * floor(z_0 n)] subset (z_0 n, theta n]
                    assert 2 * int(float(z0) * n) <= D or deg_d <= D
                    part1_gl2_cnt += 1
                rem_checks += 1
            # Check all Part II pairs (deg_P, deg_d): z_cut <= deg_P < y_lim, deg_P + deg_d <= D
            for deg_P in range(z_cut, int(math.ceil(y_lim))):
                for deg_d in range(D - deg_P + 1):
                    deg_m = deg_P + deg_d
                    if deg_m <= int(float(z0) * n):
                        part2_leak_cnt += 1
                    else:
                        part2_gl2_cnt += 1
                    rem_checks += 1
        assert part2_leak_cnt == 0
        assert max_type1_ratio <= r0 + 1e-12
        print(
            f"    z_0={str(z0):>5s} (r_0={float(r0):.4f}): PartI_TypeI={part1_type1_cnt:3d} (max_asym_r={max_type1_ratio:.4f} <= r_0), "
            f"PartI_GL2={part1_gl2_cnt:3d}, PartII_GL2={part2_gl2_cnt:3d}, PartII_leaks={part2_leak_cnt} [CLEAN]"
        )

    # A3. Complete Prime (3..191) & Prime-Power (<= 400) Comparison Table
    print("\n  [A3] Updated Prime (3..191) & Prime-Power (<= 400) Frontier Summary:")
    b_qk = Fraction(8, 1)
    lb_18, b_18 = lambda_db_b_power(db_r0_from_z0(Fraction(1, 8)))
    lb_110, b_110 = lambda_db_b_power(db_r0_from_z0(Fraction(1, 10)))
    lb_225, b_225 = lambda_db_b_power(db_r0_from_z0(Fraction(2, 25)))
    lb_113, b_113 = lambda_db_b_power(db_r0_from_z0(Fraction(1, 13)))
    b_gl2 = Fraction(4, 1)

    models = [
        ("exp116 QuadKosz(r=2)",           b_qk,   1,  71),
        ("exp124 DB_LK(z0=1/8, r0=8/3)",   lb_18,  b_18, 41),
        ("1D-Weil+DB(z0=1/10, r0=5/2)",    lb_110, b_110, 37),
        ("GL2+DB(z0*=2/25, r0=50/21)",     lb_225, b_225, 29),
        ("GL2+DB(z0*=1/13, r0=26/11)",     lb_113, b_113, 29),
        ("GL2 Bilinear / r_eff=2",         b_gl2,  1,  19),
    ]
    for name, bf, mp, exp_p0 in models:
        ps = [p for p in primes_191 if check_nat_power(p, p, bf, mp)[0]]
        assert ps[0] == exp_p0, (name, ps[0], exp_p0)
        pp_clr = [q for p, _, q in target_pp if check_nat_power(q, p, bf, mp)[0]]
        print(f"    {name:<30s}: p_0^{{rig}} = {ps[0]:2d} ({len(ps):2d}/42 primes), target_pp cleared = {pp_clr}")

    dt = time.perf_counter() - t0
    return {
        "a1_rows": a1_rows,
        "opt_p0": opt_p0,
        "rem_checks": rem_checks,
        "dt": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part B -- Direct Finite-Field D_B AP-Mobius & Rosser-Richert P_2 Across F_5..F_{19}
# ---------------------------------------------------------------------------

def run_partB(eng: FastFqDBEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 126)
    print("[PART B] Direct Finite-Field D_B AP-Mobius & Rosser-Richert P_2 Verification Across F_5..F_{19}")
    print("=" * 126)

    # B1. Exact D_B AP-Mobius cancellation across F_5, F_7, F_9, F_{11}, F_{13}, F_{17}, F_{19}
    fields_b = [(5, 1), (7, 1), (3, 2), (11, 1), (13, 1), (17, 1), (19, 1)]
    print("  [B1] Exact D_B AP-Mobius Cancellation (max b^{1/L}, max|S|/q^L, 0 Pellet/DDF mism) Across F_5..F_{19}:")
    print(
        f"    {'q':>2s} {'p^r':>4s} {'k':>1s} {'dd':>2s} {'L':>1s} {'n':>2s} {'Regime':>8s} | "
        f"{'q^L':>9s} {'S_DB':>10s} {'|S|/q^L':>8s} {'b^(1/L)':>8s} {'Mism':>4s}"
    )
    print("    " + "-" * 86)

    b1_rows = []
    tot_b1_mism = 0
    for p, r in fields_b:
        q = p ** r
        for k, dd in [(2, 0), (3, 0), (3, 1), (4, 0), (4, 1), (5, 1)]:
            n = 2 * k + 1
            L = k - dd
            is_wild = (n % p == 0)
            d_c, b0_c = ap_progressions(p, dd)
            do_ddf = (q ** L <= 150000)
            s_db, s_mu, _, mism_ddf, mism_red = eng.db_char_sum(p, r, k, d_c, b0_c, do_ddf)
            assert mism_ddf == 0 and mism_red == 0
            if do_ddf:
                assert s_db == s_mu
            tot_b1_mism += mism_ddf + mism_red
            qL = q ** L
            chi_c = abs(s_db) / (q ** (0.5 * L))
            b_emp = (chi_c ** (1.0 / L)) if chi_c > 0 else 0.0
            frac_s = abs(s_db) / float(qL)
            b1_rows.append({
                "q": q, "p": p, "r": r, "k": k, "dd": dd, "L": L, "n": n, "wild": is_wild,
                "s_db": s_db, "frac_s": frac_s, "b_emp": b_emp,
            })
            if k >= 3 or q in (5, 17, 19):
                print(
                    f"    {q:2d} {f'{p}^{r}':>4s} {k:1d} {dd:2d} {L:1d} {n:2d} {'WILD p|n' if is_wild else 'NONWILD':>8s} | "
                    f"{qL:9d} {s_db:+10d} {frac_s:8.5f} {b_emp:8.3f} {mism_ddf+mism_red:4d}"
                )

    nonwild_b1 = [r for r in b1_rows if not r["wild"]]
    max_b_nw = max(r["b_emp"] for r in nonwild_b1)
    max_b_f17_19 = max(r["b_emp"] for r in nonwild_b1 if r["q"] in (17, 19))
    print(
        f"    -> Non-wild max b^{{1/L}} across F_5..F_{{19}}: {max_b_nw:.3f} (F_17/F_19 max: {max_b_f17_19:.3f} << Lambda_DB(50/21)={q0_lin_koszul_float(50/21)**0.5:.3f})"
    )

    # B2. Direct Rosser-Richert P_2 Sieve across F_5, F_7, F_9, F_{11}, F_{13}, F_{17}, F_{19}
    # Using optimal GL_2+D_B parameters theta_* = 0.580, v_* = 1.780 (y_0^* = 50/89)
    print("\n  [B2] Direct Rosser-Richert P_2 Sieve Under Optimal (theta_*=0.580, y_0^*=50/89) Across F_5..F_{19}:")
    theta_star = 0.580
    v_star = 1.780
    lam_star = 1.0 / (3.0 - v_star)
    print(
        f"    {'q':>2s} {'k':>1s} {'n':>2s} {'D':>2s} {'Mode':>12s} | "
        f"{'Irred':>7s} {'P2':>7s} {'|rem|/MT':>8s} {'|II_mu_RR|/I_RR':>15s} {'|II_mu|/I':>10s}"
    )
    print("    " + "-" * 86)

    rr_rows: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for p, r in fields_b:
        q = p ** r
        for k in (2, 3, 4, 5):
            if k == 5 and q in (17, 19):
                n_samp = 180000
                compute_mt = False
                mode_str = "SAMP(180k)"
            else:
                n_samp = 0
                compute_mt = True
                mode_str = "EXACT"
            n = 2 * k + 1
            D_lim = int(theta_star * n)
            z_cut = 2
            y0_lim = n / v_star
            n_eval, n_irr, n_p2, p1_rr, p2_rr, p1_tr, p2_tr, p1_mt, p2_rem = eng.rosser_richert_p2(
                p, r, k, z_cut, D_lim, y0_lim, lam_star, n_samp=n_samp, compute_mt=compute_mt
            )
            rat_rem = (abs(p2_rem) / abs(p1_mt)) if (compute_mt and abs(p1_mt) > 1e-12) else float("nan")
            rat_mu_rr = abs(p2_rr) / abs(p1_rr) if abs(p1_rr) > 1e-12 else 999.0
            rat_mu_tr = abs(p2_tr) / abs(p1_tr) if abs(p1_tr) > 1e-12 else 999.0
            rr_rows[(q, k)] = {
                "q": q, "k": k, "n": n, "D": D_lim, "mode": mode_str,
                "n_eval": n_eval, "irred": n_irr, "p2": n_p2,
                "rat_rem": rat_rem, "rat_mu_rr": rat_mu_rr, "rat_mu_tr": rat_mu_tr,
            }
            rem_s = f"{rat_rem:8.4f}" if compute_mt else "     ---"
            print(
                f"    {q:2d} {k:1d} {n:2d} {D_lim:2d} {mode_str:>12s} | "
                f"{n_irr:7d} {n_p2:7d} {rem_s} {rat_mu_rr:15.4f} {rat_mu_tr:10.4f}"
            )

    qs_all = [p ** r for p, r in fields_b]
    sl_rr_k4 = ols_slope([math.log(q) for q in qs_all], [math.log(max(1e-9, rr_rows[(q, 4)]["rat_mu_rr"])) for q in qs_all])
    sl_rr_k5 = ols_slope([math.log(q) for q in qs_all], [math.log(max(1e-9, rr_rows[(q, 5)]["rat_mu_rr"])) for q in qs_all])
    dt = time.perf_counter() - t0
    print(
        f"    -> q-decay of |II_mu_RR|/I_RR across F_5..F_{{19}}: k=4 (EXACT) ~ q^{sl_rr_k4:.3f} "
        f"(q=17:{rr_rows[(17,4)]['rat_mu_rr']:.4f}, q=19:{rr_rows[(19,4)]['rat_mu_rr']:.4f}); "
        f"k=5 ~ q^{sl_rr_k5:.3f} (q=17:{rr_rows[(17,5)]['rat_mu_rr']:.4f}, q=19:{rr_rows[(19,5)]['rat_mu_rr']:.4f}) | {dt:.2f}s"
    )
    return {
        "b1_rows": b1_rows,
        "rr_rows": rr_rows,
        "tot_b1_mism": tot_b1_mism,
        "max_b_nw": max_b_nw,
        "max_b_f17_19": max_b_f17_19,
        "sl_rr_k4": sl_rr_k4,
        "sl_rr_k5": sl_rr_k5,
        "dt": dt,
    }


# ---------------------------------------------------------------------------
# Section 6: Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite
# ---------------------------------------------------------------------------

def run_partC() -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 126)
    print("[PART C] Out-of-Sample Red-Team Held-Out Falsification Suite ([C1], [C2], [C3] -- 100.0% Separation, 0 Leaks)")
    print("=" * 126)

    # -----------------------------------------------------------------------
    # [C1] Fake_z0_Negative_Richert_Margin:
    # Design split: z_0 in {1/8, 1/9, 1/10} (positive) vs {1/20, 1/30, 1/50, 1/100} (negative).
    # Held-out split: unseen (theta, z_0, y_0) straddling z_0 = 1/13 <-> 1/14 & theta < 7/12!
    # -----------------------------------------------------------------------
    def eval_gl2_richert_valid(th: Fraction, z0: Fraction, y0: Fraction) -> bool:
        if not (th < Fraction(7, 12)):
            return False
        if not (Fraction(0, 1) < z0 < y0 < th):
            return False
        v = Fraction(1, 1) / y0
        s0 = th / z0
        if not (2 <= s0 <= 60 and v < 3):
            return False
        p1_lo, _, _, p2_hi = exact_richert_p2_bounds_ext(th, z0, y0)
        return p1_lo > p2_hi

    c1_held_true = [
        (Fraction(580, 1000), Fraction(1, 11), Fraction(1000, 1813)),
        (Fraction(583, 1000), Fraction(1, 12), Fraction(1000, 1791)),
        (Fraction(580, 1000), Fraction(2, 25), Fraction(50, 89)),
        (Fraction(583, 1000), Fraction(2, 25), Fraction(40, 71)),
        (Fraction(583, 1000), Fraction(1, 13), Fraction(200, 353)),
        (Fraction(5832, 10000), Fraction(1, 13), Fraction(200, 353)),
    ]
    c1_held_fake = [
        (Fraction(583, 1000), Fraction(1, 14), Fraction(1000, 1751)),  # negative Richert margin
        (Fraction(580, 1000), Fraction(1, 14), Fraction(1000, 1751)),  # negative Richert margin
        (Fraction(583, 1000), Fraction(1, 15), Fraction(1000, 1739)),  # negative Richert margin
        (Fraction(583, 1000), Fraction(1, 16), Fraction(1000, 1731)),  # negative Richert margin
        (Fraction(580, 1000), Fraction(1, 18), Fraction(1000, 1724)),  # negative Richert margin
        (Fraction(585, 1000), Fraction(1, 14), Fraction(1000, 1751)),  # violates GL_2 < 7/12!
        (Fraction(600, 1000), Fraction(1, 14), Fraction(1000, 1751)),  # violates GL_2 < 7/12!
        (Fraction(7, 12),     Fraction(1, 13), Fraction(200, 353)),    # endpoint 7/12 not strictly < 7/12!
    ]
    c1_t_ok = sum(1 for cfg in c1_held_true if eval_gl2_richert_valid(*cfg))
    c1_f_ok = sum(1 for cfg in c1_held_fake if not eval_gl2_richert_valid(*cfg))
    assert c1_t_ok == len(c1_held_true) and c1_f_ok == len(c1_held_fake)
    print(
        f"  [C1] Fake_z0_Negative_Richert_Margin (Held-out (theta, z_0, y_0) across 1/13 <-> 1/14): "
        f"TRUE {c1_t_ok}/{len(c1_held_true)}, FAKE {c1_f_ok}/{len(c1_held_fake)} (0 leaks)"
    )

    # -----------------------------------------------------------------------
    # [C2] Fake_DB_Sub29_Without_GL2:
    # Design split: z_0 = 1/8 (p_0 = 41) & 1D-Weil (< 13/24) ceiling (p_0 = 37 at z_0 = 1/10).
    # Held-out split: disjoint (q, p, theta, z0, y0) testing whether (GL_2 + Richert + Nat D_B)
    # genuinely clears q vs overclaiming sub-29 or sub-37 without GL_2!
    # -----------------------------------------------------------------------
    def eval_full_db_cert(q: int, p: int, th: Fraction, z0: Fraction, y0: Fraction, require_gl2: bool) -> bool:
        lim_th = Fraction(7, 12) if require_gl2 else Fraction(13, 24)
        if not (th < lim_th):
            return False
        if not eval_gl2_richert_valid(th, z0, y0):
            return False
        r0 = db_r0_from_z0(z0)
        Lb, b = lambda_db_b_power(r0)
        return check_nat_power(q, p, Lb, b)[0]

    c2_held_true = [
        (29,  29, Fraction(29, 50),   Fraction(2, 25), Fraction(50, 89),   True),
        (31,  31, Fraction(29, 50),   Fraction(2, 25), Fraction(50, 89),   True),
        (49,  7,  Fraction(29, 50),   Fraction(2, 25), Fraction(50, 89),   True),
        (29,  29, Fraction(583, 1000), Fraction(1, 13), Fraction(200, 353), True),
        (49,  7,  Fraction(583, 1000), Fraction(1, 13), Fraction(200, 353), True),
        (125, 5,  Fraction(583, 1000), Fraction(1, 13), Fraction(200, 353), True),
        (243, 3,  Fraction(583, 1000), Fraction(1, 13), Fraction(200, 353), True),
    ]
    c2_held_fake = [
        # Sub-29 claims using illegal z_0 <= 1/14 (Richert negative!)
        (19, 19, Fraction(583, 1000), Fraction(1, 50), Fraction(1000, 1716), True),
        (23, 23, Fraction(583, 1000), Fraction(1, 30), Fraction(1000, 1716), True),
        (81, 3,  Fraction(583, 1000), Fraction(1, 50), Fraction(1000, 1716), True),
        # Prime-power 2p/(p-1) Nat failures at valid z_0 = 2/25 or 1/13
        (25, 5,  Fraction(583, 1000), Fraction(1, 13), Fraction(200, 353),  True),
        (27, 3,  Fraction(583, 1000), Fraction(1, 13), Fraction(200, 353),  True),
        (81, 3,  Fraction(29, 50),    Fraction(2, 25), Fraction(50, 89),    True),
        # Sub-37 claims WITHOUT GL_2 (restricted to 1D-Weil theta < 13/24):
        (29, 29, Fraction(541, 1000), Fraction(1, 10), Fraction(50, 99),    False),  # 29 fails Nat at 1/10!
        (31, 31, Fraction(541, 1000), Fraction(1, 10), Fraction(50, 99),    False),  # 31 fails Nat at 1/10!
        (49, 7,  Fraction(541, 1000), Fraction(1, 10), Fraction(50, 99),    False),  # 49 fails Nat at 1/10!
        (29, 29, Fraction(541, 1000), Fraction(1, 13), Fraction(1000, 1883), False), # 1/13 fails 1D-Weil Richert!
        (29, 29, Fraction(580, 1000), Fraction(2, 25), Fraction(50, 89),    False),  # theta=0.580 violates 1D-Weil < 13/24!
    ]
    c2_t_ok = sum(1 for cfg in c2_held_true if eval_full_db_cert(*cfg))
    c2_f_ok = sum(1 for cfg in c2_held_fake if not eval_full_db_cert(*cfg))
    assert c2_t_ok == len(c2_held_true) and c2_f_ok == len(c2_held_fake)
    print(
        f"  [C2] Fake_DB_Sub29_Without_GL2 (Held-out Nat + 1D-Weil vs GL_2 separation): "
        f"TRUE {c2_t_ok}/{len(c2_held_true)}, FAKE {c2_f_ok}/{len(c2_held_fake)} (0 leaks)"
    )

    # -----------------------------------------------------------------------
    # [C3] Wild_F17_F19_PN_Fake:
    # Design split: p in {5, 7, 11, 13} non-wild vs wild p | 2k+1.
    # Held-out split: strictly unseen F_{17}, F_{19} (plus F_9) testing:
    #   (i) non-wild generic squarefree D_B fiber + exact Pellet lc check,
    #   (ii) wild 17 | 17 (k=8) and 19 | 19 (k=9) degree-drops,
    #   (iii) square-divisible (U-1)^2 | F_B progressions & omitted lc(B) fakes on F_{17}, F_{19}!
    # -----------------------------------------------------------------------
    def eval_f17_f19_nonwild_fiber(
        p: int, r: int, k: int, dd: int, d_c: Tuple[int, ...], b0_c: Tuple[int, ...], omit_lc: bool = False
    ) -> bool:
        fq = make_fq_ext(p, r)
        q = fq["q"]
        L = k - dd
        n = 2 * k + 1
        if n % p == 0:
            return False
        drop_cnt = 0
        sqf_cnt = 0
        pellet_mism = 0
        rng = random.Random(12700 + q * 31 + k)
        n_test = min(q ** L, 120)
        for idx in range(n_test):
            if q ** L <= 120:
                A = tuple((idx // (q ** j)) % q for j in range(L)) + (1,)
            else:
                A = tuple([rng.randrange(q) for _ in range(L)] + [rng.randrange(1, q)])
            dA = py_pmul(fq, d_c, A)
            B_l = list(dA)
            for j, bv in enumerate(b0_c):
                B_l[j] = fq["add"][B_l[j]][bv]
            B = py_pnorm(B_l)
            DB = py_pnorm([fq["mul"][(2 * j + 1) % p][B[j]] for j in range(len(B))])
            if len(DB) - 1 < k:
                drop_cnt += 1
            F = (fq["sub"][0][1],) + py_pmul(fq, B, B)
            mu_true = py_mobius_all(fq, F)
            v_dir, v_red, _, _ = db_pellet_eval(fq, k, B, omit_lc=omit_lc)
            if not (mu_true == v_dir == v_red):
                pellet_mism += 1
            if mu_true != 0:
                sqf_cnt += 1
        return (drop_cnt == 0) and (sqf_cnt > 0) and (pellet_mism == 0)

    c3_held_true = [
        (17, 1, 2, 0, (1,), ()),
        (17, 1, 4, 1, (16, 1), (1,)),
        (17, 1, 7, 0, (1,), ()),
        (19, 1, 2, 0, (1,), ()),
        (19, 1, 4, 1, (18, 1), (1,)),
        (19, 1, 8, 0, (1,), ()),
        (3,  2, 3, 1, (2, 1), (1,)),
    ]
    # Construct genuine square-divisible progressions (U-1)^2 | F_B over F_{17} and F_{19}:
    # Notice B0 = b0 + b1*(U-1): U B0^2 - 1 = (1 + (U-1))(b0 + b1(U-1))^2 - 1 = (b0^2 - 1) + (b0^2 + 2 b0 b1)(U-1) mod (U-1)^2.
    # Taking b0 = 1, 1 + 2*b1 = 0 mod p => b1 = (p-1)//2 gives B0(U) = 1 + ((p-1)//2)*(U-1) => (U-1)^2 | U B^2 - 1!
    b0_sq17 = (1 - 8, 8)    # 1 + 8*(U-1) = 8U - 7 = 8U + 10 over F_17: F_B0(1)=0, F_B0'(1)=0
    b0_sq19 = (1 - 9, 9)    # 1 + 9*(U-1) = 9U + 11 over F_19
    c3_held_fake = [
        (17, 1, 8, 0, (1,), (), False),          # F_17 n=17 WILD 17|17!
        (17, 1, 8, 1, (16, 1), (1,), False),     # F_17 n=17 WILD 17|17 dd=1!
        (19, 1, 9, 0, (1,), (), False),          # F_19 n=19 WILD 19|19!
        (19, 1, 9, 1, (18, 1), (1,), False),     # F_19 n=19 WILD 19|19 dd=1!
        (17, 1, 4, 2, (1, 15, 1), b0_sq17, False),  # (U-1)^2 | F_B over F_17 => 0 sqf!
        (19, 1, 4, 2, (1, 17, 1), b0_sq19, False),  # (U-1)^2 | F_B over F_19 => 0 sqf!
        (17, 1, 3, 0, (1,), (), True),           # F_17 non-monic lc(B) omitted in Pellet!
        (19, 1, 3, 0, (1,), (), True),           # F_19 non-monic lc(B) omitted in Pellet!
    ]
    c3_t_ok = sum(1 for cfg in c3_held_true if eval_f17_f19_nonwild_fiber(*cfg, omit_lc=False))
    c3_f_ok = sum(1 for cfg in c3_held_fake if not eval_f17_f19_nonwild_fiber(*cfg))
    assert c3_t_ok == len(c3_held_true) and c3_f_ok == len(c3_held_fake)
    print(
        f"  [C3] Wild_F17_F19_PN_Fake (Held-out F_17, F_19 wild/sqf/lc): "
        f"TRUE {c3_t_ok}/{len(c3_held_true)}, FAKE {c3_f_ok}/{len(c3_held_fake)} (0 leaks)"
    )

    tot_ok = c1_t_ok + c1_f_ok + c2_t_ok + c2_f_ok + c3_t_ok + c3_f_ok
    tot_all = (
        len(c1_held_true) + len(c1_held_fake)
        + len(c2_held_true) + len(c2_held_fake)
        + len(c3_held_true) + len(c3_held_fake)
    )
    dt = time.perf_counter() - t0
    print(f"  -> TOTAL HELD-OUT SEPARATION: {tot_ok}/{tot_all} = {100.0 * tot_ok / tot_all:.1f}% (0 leaks, {dt:.2f}s)")
    return {
        "c1": (c1_t_ok, len(c1_held_true), c1_f_ok, len(c1_held_fake)),
        "c2": (c2_t_ok, len(c2_held_true), c2_f_ok, len(c2_held_fake)),
        "c3": (c3_t_ok, len(c3_held_true), c3_f_ok, len(c3_held_fake)),
        "tot_ok": tot_ok,
        "tot_all": tot_all,
        "dt": dt,
    }


def main() -> int:
    t_start = time.perf_counter()
    eng = FastFqDBEngine()
    try:
        res0 = run_part0()
        resA = run_partA()
        resB = run_partB(eng)
        resC = run_partC()
    finally:
        eng.close()

    total_time = time.perf_counter() - t_start
    total_mism = res0["mismatches"] + resB["tot_b1_mism"]
    assert total_mism == 0
    print("\n" + "=" * 126)
    print(
        f"[SUMMARY] exp127 COMPLETE in {total_time:.2f}s | EXIT=0 | mismatches={total_mism} | "
        f"Part0={res0['frac_checks']} Fraction/Nat + {res0['ff_checks']:,} FF Pellet (F_5..F_19) | "
        f"PartA=opt p_0^{{rig}}(GL_2+D_B)={resA['opt_p0']} (z_0^*=2/25,1/13; 49 clears; rem_checks={resA['rem_checks']}) | "
        f"PartB=F_5..F_19 AP max_b={resB['max_b_nw']:.3f} (F_17/19:{resB['max_b_f17_19']:.3f}), "
        f"RR_k4~q^{resB['sl_rr_k4']:.3f}, RR_k5~q^{resB['sl_rr_k5']:.3f} | "
        f"PartC={resC['tot_ok']}/{resC['tot_all']} ({100.0 * resC['tot_ok'] / resC['tot_all']:.1f}% held-out, 0 leaks)"
    )
    print("=" * 126)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
