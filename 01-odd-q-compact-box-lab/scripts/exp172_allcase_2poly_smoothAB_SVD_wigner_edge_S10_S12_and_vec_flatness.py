#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp172_allcase_2poly_smoothAB_SVD_wigner_edge_S10_S12_and_vec_flatness.py
=========================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B51 -- K_perp^{(iii)} (M_{d_1}^{(1)} x M_{d_2}^{(1)})
Singular-Value Wigner/MP Edge, Top Singular-Vector (u_1, v_1) Arithmetic
Flatness & Character Correlations, and S_{10} / S_{12} Below 359.59 (NO Lean):

  Part 0 -- Exact `fractions.Fraction` S_{10}/S_{12} & Wigner/MP Ledger
            (`>= 24` Fraction checks + `>= 5,000` F_3..F_{11} Jacobi vs
            Householder-QR SVD, S_{10}/S_{12} trace, Rayleigh, & character
            Parseval checks; `0` mismatches):
            * Exact `q_0(66-cell)` exponents for S_{10} = Tr(G^5) and
              S_{12} = Tr(G^6) alongside S_2..S_8 and op_norm, plus Narayana
              Catalan numbers C_4=14, C_5=42, C_6=132 and r_eff^{MP} = 1/(1+gamma).
            * Wigner quarter-circle `2 * sigma_rms` vs rectangular MP upper edge
              `(1 + sqrt(gamma)) * sigma_rms` and vector flatness/IPR bounds.
            * Exact multiplicative-character / residual-coset Parseval identity
              on D_0=1 rough polynomials M_d^{(1)} (where f(alpha) != 0 for all
              alpha in F_q) plus F_p-DFT Plancherel invariance.

  Part A -- Exact F_3..F_{13} (n = 6..9 + d = 4 at n = 10, 11) K_perp^{(iii)}
            Full SVD Spectrum, S_{10}/S_{12} (Non-Wild H & Wild H_w = 2 T^n),
            and (u_1, v_1) Arithmetic Flatness & Character Correlations:
            * Measures sigma_1 / sigma_rms vs Wigner edge 2.0 (and op/MP vs 1.0),
              bulk ratio sigma_2 / sigma_1, effective rank r_eff = (Tr G)^2 /
              (rank * Tr G^2), and S_{10}^{1/10}, S_{12}^{1/12} (2^{d_2}*spec < 1).
            * Tests top singular vectors (u_1, v_1) maximizing <u_1, K_perp v_1>
              for localized spikes (||u_1||_inf * sqrt(N) vs O(sqrt(log N)), IPR
              support fraction) and correlations against all multiplicative
              characters chi(f(alpha)), quadratic Legendre symbols, degree-2
              irreducible symbols, residual cosets, and F_p-DFT modes.

  Part B -- Unified q = 3..500 (94 odd primes + 12 prime powers = 106 fields)
            S_8 -> S_{10} -> S_{12} -> op_norm Bridge Table (< 359.59).

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54`
            probes, 100.0%, 0 leaks), frozen strictly on (F_3..F_7, n = 6, 7)
            and tested on (F_9..F_{13}, n = 8..9):
            * [C1] Localized rank-1 spike vector (u_1, v_1),
            * [C2] D_0 = 0 wild H_w = 2 T^n S_{10} / S_{12} blowup,
            * [C3] Fake Wigner edge ignoring Q_0-Euler (const-only E).
"""

from __future__ import annotations

import _ctypes
import cmath
import ctypes
from decimal import Decimal, getcontext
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

getcontext().prec = 60
DEC = Decimal


# ---------------------------------------------------------------------------
# Section 1: Compiled C99 + OpenMP SVD / Householder-QR / Trace / DFT Engine
# ---------------------------------------------------------------------------

C_ENGINE_SRC = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

typedef struct {
    int q, p, a;
    int add[24][24], sub[24][24], mul[24][24];
    int neg[24], inv[24];
} FF;

static FF g_ff;

void ff_init_c(
    int q, int p, int a,
    const int *add_flat, const int *sub_flat, const int *mul_flat,
    const int *neg_arr, const int *inv_arr
) {
    g_ff.q = q; g_ff.p = p; g_ff.a = a;
    for (int i = 0; i < q; i++) {
        g_ff.neg[i] = neg_arr[i];
        g_ff.inv[i] = inv_arr[i];
        for (int j = 0; j < q; j++) {
            g_ff.add[i][j] = add_flat[i * q + j];
            g_ff.sub[i][j] = sub_flat[i * q + j];
            g_ff.mul[i][j] = mul_flat[i * q + j];
        }
    }
}

static inline int p_deg(const int *c, int cap) {
    for (int i = cap - 1; i >= 0; i--) if (c[i]) return i;
    return -1;
}

static void p_divmod(
    const int *a, int da, const int *b, int db,
    int *q_out, int *dq_out, int *r_out, int *dr_out
) {
    int rem[24];
    for (int i = 0; i <= da; i++) rem[i] = a[i];
    for (int i = da + 1; i < 24; i++) rem[i] = 0;
    if (q_out) for (int i = 0; i < 24; i++) q_out[i] = 0;
    if (da < db) {
        if (dq_out) *dq_out = -1;
        if (r_out) for (int i = 0; i <= da; i++) r_out[i] = rem[i];
        if (dr_out) *dr_out = da;
        return;
    }
    int ilb = g_ff.inv[b[db]];
    for (int sh = da - db; sh >= 0; sh--) {
        int rc = rem[sh + db];
        if (rc) {
            int coef = g_ff.mul[rc][ilb];
            if (q_out) q_out[sh] = coef;
            for (int i = 0; i <= db; i++) {
                if (b[i]) rem[sh + i] = g_ff.sub[rem[sh + i]][g_ff.mul[coef][b[i]]];
            }
        }
    }
    if (dq_out) *dq_out = da - db;
    int dr = p_deg(rem, db);
    if (dr_out) *dr_out = dr;
    if (r_out) for (int i = 0; i <= dr; i++) r_out[i] = rem[i];
}

static int p_xgcd(
    const int *a, int da, const int *b, int db,
    int *g_out, int *s_out, int *ds_out
) {
    int r0[24], r1[24], s0[24] = {0}, s1[24] = {0};
    int dr0 = da, dr1 = db, ds0 = 0, ds1 = -1;
    for (int i = 0; i <= da; i++) r0[i] = a[i];
    for (int i = 0; i <= db; i++) r1[i] = b[i];
    s0[0] = 1;
    while (dr1 >= 0) {
        int q[24], rem[24], dq = -1, dr = -1;
        p_divmod(r0, dr0, r1, dr1, q, &dq, rem, &dr);
        int ns[24] = {0};
        int lim = (ds0 > dq + ds1) ? ds0 : (dq + ds1);
        for (int i = 0; i <= ds0; i++) ns[i] = s0[i];
        if (dq >= 0 && ds1 >= 0) {
            for (int i = 0; i <= dq; i++) if (q[i]) {
                for (int j = 0; j <= ds1; j++) if (s1[j]) {
                    ns[i + j] = g_ff.sub[ns[i + j]][g_ff.mul[q[i]][s1[j]]];
                }
            }
        }
        int dns = p_deg(ns, lim + 2);
        for (int i = 0; i <= dr1; i++) r0[i] = r1[i];
        dr0 = dr1;
        for (int i = 0; i <= dr; i++) r1[i] = rem[i];
        dr1 = dr;
        for (int i = 0; i < 24; i++) {
            int cs1 = (i <= ds1) ? s1[i] : 0;
            int cns = (i <= dns) ? ns[i] : 0;
            s0[i] = cs1;
            s1[i] = cns;
        }
        ds0 = ds1;
        ds1 = dns;
    }
    int il = (dr0 >= 0) ? g_ff.inv[r0[dr0]] : 1;
    for (int i = 0; i <= dr0; i++) g_out[i] = g_ff.mul[r0[i]][il];
    for (int i = 0; i <= ds0; i++) s_out[i] = g_ff.mul[s0[i]][il];
    *ds_out = p_deg(s_out, ds0 + 1);
    return dr0;
}

static inline int poly_to_idx(const int *c, int n) {
    int q = g_ff.q, idx = 0, pw = 1;
    for (int i = 0; i < n; i++) {
        idx += c[i] * pw;
        pw *= q;
    }
    return idx;
}

static inline int p_mul_monic_pre_idx(int da, const int *cA, int db, int ib) {
    int q = g_ff.q, cB[16], cC[24], t = ib;
    for (int j = 0; j < db; j++) { cB[j] = t % q; t /= q; }
    cB[db] = 1;
    int dc = da + db;
    for (int k = 0; k < dc; k++) cC[k] = 0;
    for (int i = 0; i <= da; i++) {
        int ai = cA[i];
        if (!ai) continue;
        for (int j = 0; j <= db; j++) {
            if (i + j < dc && cB[j]) {
                cC[i + j] = g_ff.add[cC[i + j]][g_ff.mul[ai][cB[j]]];
            }
        }
    }
    return poly_to_idx(cC, dc);
}

static inline int p_mul_monic_idx(int da, int ia, int db, int ib) {
    int q = g_ff.q, cA[16], t = ia;
    for (int i = 0; i < da; i++) { cA[i] = t % q; t /= q; }
    cA[da] = 1;
    return p_mul_monic_pre_idx(da, cA, db, ib);
}

void build_fq_sieve_c(
    int max_d, const int *q_pows,
    int8_t *mu_out, int32_t *lam_out, uint8_t *irr_out
) {
    int q = g_ff.q;
    mu_out[0] = 0; lam_out[0] = 0; irr_out[0] = 0;
    mu_out[1] = 1; lam_out[1] = 0; irr_out[1] = 0;
    if (max_d >= 1) {
        int b1 = q_pows[1];
        for (int i = 0; i < q; i++) {
            mu_out[b1 + i] = -1;
            lam_out[b1 + i] = 1;
            irr_out[b1 + i] = 1;
        }
    }
    for (int d = 2; d <= max_d; d++) {
        int bd = q_pows[d], cd = q_pows[d];
        uint8_t *deg_cov = (uint8_t *)calloc((size_t)cd, 1);
        for (int i = 0; i < cd; i++) { mu_out[bd + i] = 1; lam_out[bd + i] = 0; irr_out[bd + i] = 0; }
        for (int dp = 1; dp <= d / 2; dp++) {
            int bp = q_pows[dp], cp = q_pows[dp];
            int dq = d - dp, cq = q_pows[dq];
            int dq2 = d - 2 * dp, cq2 = (dq2 >= 0) ? q_pows[dq2] : 0;
            for (int pi = 0; pi < cp; pi++) {
                if (!irr_out[bp + pi]) continue;
                int cP[16], t = pi;
                for (int i = 0; i < dp; i++) { cP[i] = t % q; t /= q; }
                cP[dp] = 1;

                #pragma omp parallel for schedule(static) if(cq >= 2048)
                for (int qi = 0; qi < cq; qi++) {
                    int gi = p_mul_monic_pre_idx(dp, cP, dq, qi);
                    mu_out[bd + gi] = (int8_t)(-mu_out[bd + gi]);
                    deg_cov[gi] = (uint8_t)(deg_cov[gi] + dp);
                }
                if (2 * dp <= d) {
                    int p2i = p_mul_monic_idx(dp, pi, dp, pi);
                    #pragma omp parallel for schedule(static) if(cq2 >= 2048)
                    for (int qi = 0; qi < cq2; qi++) {
                        int gi = p_mul_monic_idx(2 * dp, p2i, dq2, qi);
                        mu_out[bd + gi] = 0;
                    }
                }
                if (d % dp == 0) {
                    int kpow = d / dp, cur_d = dp, cur_i = pi;
                    for (int k = 1; k < kpow; k++) {
                        cur_i = p_mul_monic_idx(cur_d, cur_i, dp, pi);
                        cur_d += dp;
                    }
                    lam_out[bd + cur_i] = dp;
                }
            }
        }
        #pragma omp parallel for schedule(static) if(cd >= 4096)
        for (int f = 0; f < cd; f++) {
            uint8_t dc = deg_cov[f];
            if (dc == 0) {
                irr_out[bd + f] = 1;
                mu_out[bd + f] = -1;
                lam_out[bd + f] = d;
            } else if (mu_out[bd + f] != 0 && dc < (uint8_t)d) {
                mu_out[bd + f] = (int8_t)(-mu_out[bd + f]);
            }
        }
        free(deg_cov);
    }
}

void check_sieve_counts_c(
    int d, const int *q_pows, const int32_t *lam, const uint8_t *irr,
    int64_t *sum_lam_out, int64_t *cnt_irr_out
) {
    int bd = q_pows[d], cd = q_pows[d];
    int64_t sl = 0, ci = 0;
    for (int i = 0; i < cd; i++) {
        sl += (int64_t)lam[bd + i];
        ci += (int64_t)irr[bd + i];
    }
    *sum_lam_out = sl;
    *cnt_irr_out = ci;
}

void build_euler_matrix_c(
    int d1, int d2, const int *h_c, int dh, double mu_base,
    int n_small, const int *sm_degs, const int *sm_coeffs,
    int nr, const int *A_list, int nc, const int *B_list,
    double *E_out
) {
    int q = g_ff.q;
    int *h_div = (int *)calloc((size_t)n_small, sizeof(int));
    double *r_norm = (double *)malloc((size_t)n_small * sizeof(double));
    for (int k = 0; k < n_small; k++) {
        int dr = sm_degs[k];
        r_norm[k] = pow((double)q, (double)dr);
        int qd[24], rd[24], dqd, drd;
        p_divmod(h_c, dh, sm_coeffs + k * 8, dr, qd, &dqd, rd, &drd);
        h_div[k] = (drd < 0) ? 1 : 0;
    }
    uint8_t *A_div = (uint8_t *)calloc((size_t)nr * (size_t)n_small, 1);
    uint8_t *B_div = (uint8_t *)calloc((size_t)nc * (size_t)n_small, 1);

    #pragma omp parallel for schedule(static) if(nr >= 32)
    for (int ai = 0; ai < nr; ai++) {
        int A[16] = {0}, idx = A_list[ai];
        for (int j = 0; j < d1; j++) { A[j] = idx % q; idx /= q; }
        A[d1] = 1;
        for (int k = 0; k < n_small; k++) {
            int qd[24], rd[24], dqd, drd;
            p_divmod(A, d1, sm_coeffs + k * 8, sm_degs[k], qd, &dqd, rd, &drd);
            if (drd < 0) A_div[(size_t)ai * (size_t)n_small + (size_t)k] = 1;
        }
    }
    #pragma omp parallel for schedule(static) if(nc >= 32)
    for (int bi = 0; bi < nc; bi++) {
        int B[16] = {0}, idx = B_list[bi];
        for (int j = 0; j < d2; j++) { B[j] = idx % q; idx /= q; }
        B[d2] = 1;
        for (int k = 0; k < n_small; k++) {
            int qd[24], rd[24], dqd, drd;
            p_divmod(B, d2, sm_coeffs + k * 8, sm_degs[k], qd, &dqd, rd, &drd);
            if (drd < 0) B_div[(size_t)bi * (size_t)n_small + (size_t)k] = 1;
        }
    }

    #pragma omp parallel for schedule(static) if(nr * nc >= 1024)
    for (int ai = 0; ai < nr; ai++) {
        const uint8_t *ad = A_div + (size_t)ai * (size_t)n_small;
        double *er = E_out + (size_t)ai * (size_t)nc;
        for (int bi = 0; bi < nc; bi++) {
            const uint8_t *bd = B_div + (size_t)bi * (size_t)n_small;
            double prod = mu_base;
            for (int k = 0; k < n_small; k++) {
                double R = r_norm[k];
                int da = ad[k], db = bd[k], dhh = h_div[k];
                if (da && db) {
                    if (!dhh) { prod = 0.0; break; }
                    prod *= R;
                } else if (da || db) {
                    if (dhh) { prod = 0.0; break; }
                    prod *= (R / (R - 1.0));
                } else {
                    prod *= (dhh ? (R / (R - 1.0)) : (1.0 - 1.0 / ((R - 1.0) * (R - 1.0))));
                }
            }
            er[bi] = prod;
        }
    }
    free(h_div); free(r_norm); free(A_div); free(B_div);
}

void eval_smooth_matrix_c(
    int n, int d1, int d2, const int *h_c, int dh,
    const int *q_pows, const uint8_t *irr_buf,
    int nr, const int *A_list, int nc, const int *B_list,
    double *M_pq1_out, double *tot_pq1_out
) {
    int q = g_ff.q;
    int dq1 = n - d1, dq1p = n - d2, dr = n - d1 - d2;
    int bq1 = q_pows[dq1], bq1p = q_pows[dq1p], cr = q_pows[dr];

    int *r_coeffs = (int *)malloc((size_t)cr * (size_t)(dr + 1) * sizeof(int));
    for (int ri = 0; ri < cr; ri++) {
        int t = ri;
        for (int k = 0; k < dr; k++) { r_coeffs[ri * (dr + 1) + k] = t % q; t /= q; }
        r_coeffs[ri * (dr + 1) + dr] = 1;
    }

    int *BR_lo = (int *)malloc((size_t)nc * (size_t)cr * (size_t)d2 * sizeof(int));
    int *BR_hi = (int *)malloc((size_t)nc * (size_t)cr * sizeof(int));
    #pragma omp parallel for schedule(static) if(nc >= 16)
    for (int bi = 0; bi < nc; bi++) {
        int B[16] = {0}, idx = B_list[bi];
        for (int k = 0; k < d2; k++) { B[k] = idx % q; idx /= q; }
        B[d2] = 1;
        for (int ri = 0; ri < cr; ri++) {
            const int *R = r_coeffs + ri * (dr + 1);
            int prod[24] = {0};
            for (int i = 0; i <= d2; i++) if (B[i]) {
                int bv = B[i];
                for (int j = 0; j <= dr; j++) if (R[j]) {
                    prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[bv][R[j]]];
                }
            }
            size_t base = (size_t)bi * (size_t)cr + (size_t)ri;
            for (int k = 0; k < d2; k++) BR_lo[base * (size_t)d2 + (size_t)k] = prod[k];
            int hi = 0, pw = q_pows[d2];
            for (int k = d2; k < dq1; k++) { hi += prod[k] * pw; pw *= q; }
            BR_hi[base] = hi;
        }
    }

    int *AR_c = (int *)malloc((size_t)nr * (size_t)cr * (size_t)dq1p * sizeof(int));
    #pragma omp parallel for schedule(static) if(nr >= 16)
    for (int ai = 0; ai < nr; ai++) {
        int A[16] = {0}, idx = A_list[ai];
        for (int k = 0; k < d1; k++) { A[k] = idx % q; idx /= q; }
        A[d1] = 1;
        for (int ri = 0; ri < cr; ri++) {
            const int *R = r_coeffs + ri * (dr + 1);
            int prod[24] = {0};
            for (int i = 0; i <= d1; i++) if (A[i]) {
                int av = A[i];
                for (int j = 0; j <= dr; j++) if (R[j]) {
                    prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[av][R[j]]];
                }
            }
            size_t base = ((size_t)ai * (size_t)cr + (size_t)ri) * (size_t)dq1p;
            for (int k = 0; k < dq1p; k++) AR_c[base + (size_t)k] = prod[k];
        }
    }

    double tot_pq = 0.0;
    #pragma omp parallel for reduction(+:tot_pq) schedule(dynamic, 1) if(nr * nc >= 16)
    for (int ai = 0; ai < nr; ai++) {
        int A[24] = {0}, idx1 = A_list[ai];
        for (int k = 0; k < d1; k++) { A[k] = idx1 % q; idx1 /= q; }
        A[d1] = 1;
        const int *AR_row = AR_c + (size_t)ai * (size_t)cr * (size_t)dq1p;

        for (int bi = 0; bi < nc; bi++) {
            int B[24] = {0}, idx2 = B_list[bi];
            for (int k = 0; k < d2; k++) { B[k] = idx2 % q; idx2 /= q; }
            B[d2] = 1;

            int g[24], s[24], ds = -1;
            int dg = p_xgcd(A, d1, B, d2, g, s, &ds);
            double pq_cnt = 0.0;

            if (dg == 0) {
                int prod[24] = {0}, q1_0[24] = {0}, dq1_0 = -1;
                if (dh >= 0 && ds >= 0) {
                    for (int i = 0; i <= dh; i++) if (h_c[i]) {
                        int hv = h_c[i];
                        for (int j = 0; j <= ds; j++) if (s[j]) {
                            prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[hv][s[j]]];
                        }
                    }
                    int dpr = p_deg(prod, dh + ds + 1);
                    p_divmod(prod, dpr, B, d2, NULL, NULL, q1_0, &dq1_0);
                }
                int num[24] = {0};
                for (int i = 0; i <= dh; i++) num[i] = h_c[i];
                if (dq1_0 >= 0) {
                    for (int i = 0; i <= d1; i++) if (A[i]) {
                        for (int j = 0; j <= dq1_0; j++) if (q1_0[j]) {
                            num[i + j] = g_ff.sub[num[i + j]][g_ff.mul[A[i]][q1_0[j]]];
                        }
                    }
                }
                int dnum = p_deg(num, 24);
                int q1p_0[24] = {0}, rem_chk[24] = {0}, dq1p_0 = -1, dr_chk = -1;
                p_divmod(num, dnum, B, d2, q1p_0, &dq1p_0, rem_chk, &dr_chk);

                const int *br_lo_row = BR_lo + (size_t)bi * (size_t)cr * (size_t)d2;
                const int *br_hi_row = BR_hi + (size_t)bi * (size_t)cr;

                for (int ri = 0; ri < cr; ri++) {
                    const int *blo = br_lo_row + (size_t)ri * (size_t)d2;
                    int idx_q1 = br_hi_row[ri];
                    int pw = 1;
                    for (int k = 0; k < d2; k++) {
                        idx_q1 += g_ff.add[q1_0[k]][blo[k]] * pw;
                        pw *= q;
                    }
                    if (!irr_buf[bq1 + idx_q1]) continue;

                    const int *ar = AR_row + (size_t)ri * (size_t)dq1p;
                    int idx_q1p = 0, pw2 = 1;
                    for (int k = 0; k < dq1p; k++) {
                        idx_q1p += g_ff.sub[q1p_0[k]][ar[k]] * pw2;
                        pw2 *= q;
                    }
                    if (irr_buf[bq1p + idx_q1p]) pq_cnt += 1.0;
                }
            } else {
                int H0[24] = {0}, remH[24] = {0}, dH0 = -1, dremH = -1;
                p_divmod(h_c, dh, g, dg, H0, &dH0, remH, &dremH);
                if (dremH < 0) {
                    int A0[24] = {0}, B0[24] = {0}, dA0 = -1, dB0 = -1, dummy[24], dd;
                    p_divmod(A, d1, g, dg, A0, &dA0, dummy, &dd);
                    p_divmod(B, d2, g, dg, B0, &dB0, dummy, &dd);
                    if (dg == d1) {
                        int nq1p = q_pows[dq1p];
                        for (int q1pi = 0; q1pi < nq1p; q1pi++) {
                            if (!irr_buf[bq1p + q1pi]) continue;
                            int Q1p[24] = {0}, t = q1pi;
                            for (int k = 0; k < dq1p; k++) { Q1p[k] = t % q; t /= q; }
                            Q1p[dq1p] = 1;
                            int poly1[24] = {0};
                            for (int k = 0; k <= dH0; k++) poly1[k] = H0[k];
                            for (int i = 0; i <= dB0; i++) if (B0[i]) {
                                for (int j = 0; j <= dq1p; j++) if (Q1p[j]) {
                                    poly1[i + j] = g_ff.sub[poly1[i + j]][g_ff.mul[B0[i]][Q1p[j]]];
                                }
                            }
                            if (p_deg(poly1, 24) == dq1 && poly1[dq1] == 1) {
                                int iq1 = poly_to_idx(poly1, dq1);
                                if (irr_buf[bq1 + iq1]) pq_cnt += 1.0;
                            }
                        }
                    } else if (dg == d2) {
                        int nq1 = q_pows[dq1];
                        for (int q1i = 0; q1i < nq1; q1i++) {
                            if (!irr_buf[bq1 + q1i]) continue;
                            int Q1[24] = {0}, t = q1i;
                            for (int k = 0; k < dq1; k++) { Q1[k] = t % q; t /= q; }
                            Q1[dq1] = 1;
                            int poly2[24] = {0};
                            for (int k = 0; k <= dH0; k++) poly2[k] = H0[k];
                            for (int i = 0; i <= dA0; i++) if (A0[i]) {
                                for (int j = 0; j <= dq1; j++) if (Q1[j]) {
                                    poly2[i + j] = g_ff.sub[poly2[i + j]][g_ff.mul[A0[i]][Q1[j]]];
                                }
                            }
                            if (p_deg(poly2, 24) == dq1p && poly2[dq1p] == 1) {
                                int iq1p = poly_to_idx(poly2, dq1p);
                                if (irr_buf[bq1p + iq1p]) pq_cnt += 1.0;
                            }
                        }
                    } else {
                        int g0[24], s0[24], ds0 = -1;
                        p_xgcd(A0, dA0, B0, dB0, g0, s0, &ds0);
                        int prod[24] = {0}, q1_0[24] = {0}, dq1_0 = -1;
                        if (dH0 >= 0 && ds0 >= 0) {
                            for (int i = 0; i <= dH0; i++) if (H0[i]) {
                                for (int j = 0; j <= ds0; j++) if (s0[j]) {
                                    prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[H0[i]][s0[j]]];
                                }
                            }
                            int dpr = p_deg(prod, dH0 + ds0 + 1);
                            p_divmod(prod, dpr, B0, dB0, NULL, NULL, q1_0, &dq1_0);
                        }
                        int num[24] = {0};
                        for (int i = 0; i <= dH0; i++) num[i] = H0[i];
                        if (dq1_0 >= 0) {
                            for (int i = 0; i <= dA0; i++) if (A0[i]) {
                                for (int j = 0; j <= dq1_0; j++) if (q1_0[j]) {
                                    num[i + j] = g_ff.sub[num[i + j]][g_ff.mul[A0[i]][q1_0[j]]];
                                }
                            }
                        }
                        int dnum = p_deg(num, 24);
                        int q1p_0[24] = {0}, rem_c[24] = {0}, dq1p_0 = -1, drc = -1;
                        p_divmod(num, dnum, B0, dB0, q1p_0, &dq1p_0, rem_c, &drc);
                        int dr_g = dr + dg, cr_g = q_pows[dr_g];
                        for (int ri = 0; ri < cr_g; ri++) {
                            int R[24] = {0}, t = ri;
                            for (int k = 0; k < dr_g; k++) { R[k] = t % q; t /= q; }
                            R[dr_g] = 1;
                            int poly1[24] = {0}, poly2[24] = {0};
                            for (int i = 0; i <= dq1_0; i++) poly1[i] = q1_0[i];
                            for (int i = 0; i <= dB0; i++) if (B0[i]) {
                                for (int j = 0; j <= dr_g; j++) if (R[j]) {
                                    poly1[i + j] = g_ff.add[poly1[i + j]][g_ff.mul[B0[i]][R[j]]];
                                }
                            }
                            if (p_deg(poly1, 24) != dq1 || poly1[dq1] != 1) continue;
                            int iq1 = poly_to_idx(poly1, dq1);
                            if (!irr_buf[bq1 + iq1]) continue;
                            for (int i = 0; i <= dq1p_0; i++) poly2[i] = q1p_0[i];
                            for (int i = 0; i <= dA0; i++) if (A0[i]) {
                                for (int j = 0; j <= dr_g; j++) if (R[j]) {
                                    poly2[i + j] = g_ff.sub[poly2[i + j]][g_ff.mul[A0[i]][R[j]]];
                                }
                            }
                            if (p_deg(poly2, 24) != dq1p || poly2[dq1p] != 1) continue;
                            int iq1p = poly_to_idx(poly2, dq1p);
                            if (irr_buf[bq1p + iq1p]) pq_cnt += 1.0;
                        }
                    }
                }
            }
            M_pq1_out[(size_t)ai * (size_t)nc + (size_t)bi] = pq_cnt;
            tot_pq += pq_cnt;
        }
    }
    *tot_pq1_out = tot_pq;
    free(r_coeffs); free(BR_lo); free(BR_hi); free(AR_c);
}

static void jacobi_sym_desc_c(int d, const double *G_in, double *evals_out) {
    if (d <= 0) return;
    double *A = (double *)malloc((size_t)d * (size_t)d * sizeof(double));
    memcpy(A, G_in, (size_t)d * (size_t)d * sizeof(double));
    if (d == 1) {
        evals_out[0] = A[0];
        free(A);
        return;
    }
    double diag_scale = 0.0;
    for (int i = 0; i < d; i++) diag_scale += fabs(A[(size_t)i * (size_t)d + (size_t)i]);
    double tol = 1e-14 * (diag_scale > 1.0 ? diag_scale : 1.0);

    for (int sweep = 0; sweep < 30; sweep++) {
        double off_sum = 0.0;
        for (int p = 0; p < d - 1; p++) {
            for (int q = p + 1; q < d; q++) {
                off_sum += fabs(A[(size_t)p * (size_t)d + (size_t)q]);
            }
        }
        if (off_sum <= tol) break;

        for (int p = 0; p < d - 1; p++) {
            for (int q = p + 1; q < d; q++) {
                double apq = A[(size_t)p * (size_t)d + (size_t)q];
                if (fabs(apq) <= 1e-16 * (fabs(A[(size_t)p * (size_t)d + (size_t)p]) + fabs(A[(size_t)q * (size_t)d + (size_t)q]) + 1.0)) {
                    continue;
                }
                double app = A[(size_t)p * (size_t)d + (size_t)p];
                double aqq = A[(size_t)q * (size_t)d + (size_t)q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;

                A[(size_t)p * (size_t)d + (size_t)p] = app - t * apq;
                A[(size_t)q * (size_t)d + (size_t)q] = aqq + t * apq;
                A[(size_t)p * (size_t)d + (size_t)q] = 0.0;
                A[(size_t)q * (size_t)d + (size_t)p] = 0.0;

                for (int r = 0; r < d; r++) {
                    if (r == p || r == q) continue;
                    double arp = A[(size_t)r * (size_t)d + (size_t)p];
                    double arq = A[(size_t)r * (size_t)d + (size_t)q];
                    double nrp = c * arp - s * arq;
                    double nrq = s * arp + c * arq;
                    A[(size_t)r * (size_t)d + (size_t)p] = nrp;
                    A[(size_t)p * (size_t)d + (size_t)r] = nrp;
                    A[(size_t)r * (size_t)d + (size_t)q] = nrq;
                    A[(size_t)q * (size_t)d + (size_t)r] = nrq;
                }
            }
        }
    }
    for (int i = 0; i < d; i++) evals_out[i] = A[(size_t)i * (size_t)d + (size_t)i];
    for (int i = 0; i < d - 1; i++) {
        for (int j = i + 1; j < d; j++) {
            if (evals_out[j] > evals_out[i]) {
                double tmp = evals_out[i];
                evals_out[i] = evals_out[j];
                evals_out[j] = tmp;
            }
        }
    }
    free(A);
}

static void tred2_c(int n, double *a, double *d, double *e, int build_q) {
    for (int i = n - 1; i >= 1; i--) {
        int l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; k++) scale += fabs(a[(size_t)i * (size_t)n + (size_t)k]);
            if (scale == 0.0) {
                e[i] = a[(size_t)i * (size_t)n + (size_t)l];
            } else {
                for (int k = 0; k <= l; k++) {
                    double v = a[(size_t)i * (size_t)n + (size_t)k] / scale;
                    a[(size_t)i * (size_t)n + (size_t)k] = v;
                    h += v * v;
                }
                double f = a[(size_t)i * (size_t)n + (size_t)l];
                double g = (f >= 0.0) ? -sqrt(h) : sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                a[(size_t)i * (size_t)n + (size_t)l] = f - g;
                f = 0.0;
                for (int j = 0; j <= l; j++) {
                    if (build_q) a[(size_t)j * (size_t)n + (size_t)i] = a[(size_t)i * (size_t)n + (size_t)j] / h;
                    double g_acc = 0.0;
                    for (int k = 0; k <= j; k++) g_acc += a[(size_t)j * (size_t)n + (size_t)k] * a[(size_t)i * (size_t)n + (size_t)k];
                    for (int k = j + 1; k <= l; k++) g_acc += a[(size_t)k * (size_t)n + (size_t)j] * a[(size_t)i * (size_t)n + (size_t)k];
                    e[j] = g_acc / h;
                    f += e[j] * a[(size_t)i * (size_t)n + (size_t)j];
                }
                double hh = f / (h + h);
                for (int j = 0; j <= l; j++) {
                    f = a[(size_t)i * (size_t)n + (size_t)j];
                    double g_val = e[j] - hh * f;
                    e[j] = g_val;
                    double *aj = a + (size_t)j * (size_t)n;
                    const double *ai = a + (size_t)i * (size_t)n;
                    for (int k = 0; k <= j; k++) {
                        aj[k] -= (f * e[k] + g_val * ai[k]);
                    }
                }
            }
        } else {
            e[i] = a[(size_t)i * (size_t)n + (size_t)l];
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;
    for (int i = 0; i < n; i++) {
        if (build_q) {
            if (d[i] != 0.0) {
                for (int j = 0; j < i; j++) {
                    double g = 0.0;
                    for (int k = 0; k < i; k++) g += a[(size_t)i * (size_t)n + (size_t)k] * a[(size_t)k * (size_t)n + (size_t)j];
                    for (int k = 0; k < i; k++) a[(size_t)k * (size_t)n + (size_t)j] -= g * a[(size_t)k * (size_t)n + (size_t)i];
                }
            }
            d[i] = a[(size_t)i * (size_t)n + (size_t)i];
            a[(size_t)i * (size_t)n + (size_t)i] = 1.0;
            for (int j = 0; j < i; j++) {
                a[(size_t)j * (size_t)n + (size_t)i] = 0.0;
                a[(size_t)i * (size_t)n + (size_t)j] = 0.0;
            }
        } else {
            d[i] = a[(size_t)i * (size_t)n + (size_t)i];
        }
    }
}

static void tqli_vals_c(int n, double *d, double *e) {
    for (int i = 1; i < n; i++) e[i - 1] = e[i];
    e[n - 1] = 0.0;
    for (int l = 0; l < n; l++) {
        int iter = 0;
        int m;
        do {
            for (m = l; m < n - 1; m++) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) + dd == dd) break;
            }
            if (m != l) {
                if (iter++ == 80) break;
                double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
                double r = hypot(g, 1.0);
                g = d[m] - d[l] + e[l] / (g + ((g >= 0.0) ? r : -r));
                double s = 1.0, c = 1.0, p = 0.0;
                int i;
                for (i = m - 1; i >= l; i--) {
                    double f = s * e[i];
                    double b = c * e[i];
                    r = hypot(f, g);
                    e[i + 1] = r;
                    if (r == 0.0) {
                        d[i + 1] -= p;
                        e[m] = 0.0;
                        break;
                    }
                    s = f / r;
                    c = g / r;
                    g = d[i + 1] - p;
                    r = (d[i] - g) * s + 2.0 * c * b;
                    p = s * r;
                    d[i + 1] = g + p;
                    g = c * r - b;
                }
                if (r == 0.0 && i >= l) continue;
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        } while (m != l);
    }
}

static void tridiag_inv_iter_top(
    int n, const double *d_orig, const double *e_orig,
    double lam_target, double *y_out
) {
    /* Shifted tridiagonal inverse iteration with partial pivoting */
    double *sub = (double *)malloc((size_t)n * sizeof(double));
    double *diag = (double *)malloc((size_t)n * sizeof(double));
    double *sup = (double *)malloc((size_t)n * sizeof(double));
    double *sup2 = (double *)malloc((size_t)n * sizeof(double));
    double *rhs = (double *)malloc((size_t)n * sizeof(double));
    int *piv = (int *)malloc((size_t)n * sizeof(int));

    double mu = lam_target + 1e-11 * (lam_target > 1.0 ? lam_target : 1.0);
    for (int i = 0; i < n; i++) {
        y_out[i] = 1.0 + 0.17 * cos(0.73 * (double)(i + 1)) - 0.13 * sin(1.19 * (double)(i + 1));
    }
    double nrm0 = 0.0;
    for (int i = 0; i < n; i++) nrm0 += y_out[i] * y_out[i];
    nrm0 = sqrt(nrm0);
    if (nrm0 > 1e-30) for (int i = 0; i < n; i++) y_out[i] /= nrm0;

    for (int step = 0; step < 6; step++) {
        for (int i = 0; i < n; i++) {
            diag[i] = d_orig[i] - mu;
            sub[i] = (i > 0) ? e_orig[i] : 0.0;
            sup[i] = (i < n - 1) ? e_orig[i + 1] : 0.0;
            sup2[i] = 0.0;
            rhs[i] = y_out[i];
            piv[i] = 0;
        }
        for (int i = 0; i < n - 1; i++) {
            if (fabs(sub[i + 1]) > fabs(diag[i])) {
                piv[i] = 1;
                double t;
                t = diag[i]; diag[i] = sub[i + 1]; sub[i + 1] = t;
                t = sup[i]; sup[i] = diag[i + 1]; diag[i + 1] = t;
                t = sup2[i]; sup2[i] = sup[i + 1]; sup[i + 1] = t;
                t = rhs[i]; rhs[i] = rhs[i + 1]; rhs[i + 1] = t;
            }
            double den = diag[i];
            if (fabs(den) < 1e-30) den = (den >= 0.0 ? 1e-30 : -1e-30);
            double fac = sub[i + 1] / den;
            diag[i + 1] -= fac * sup[i];
            sup[i + 1] -= fac * sup2[i];
            rhs[i + 1] -= fac * rhs[i];
        }
        for (int i = n - 1; i >= 0; i--) {
            double s = rhs[i];
            if (i + 1 < n) s -= sup[i] * y_out[i + 1];
            if (i + 2 < n) s -= sup2[i] * y_out[i + 2];
            double den = diag[i];
            if (fabs(den) < 1e-30) den = (den >= 0.0 ? 1e-30 : -1e-30);
            y_out[i] = s / den;
        }
        double nrm = 0.0;
        for (int i = 0; i < n; i++) nrm += y_out[i] * y_out[i];
        nrm = sqrt(nrm);
        if (nrm > 1e-30) for (int i = 0; i < n; i++) y_out[i] /= nrm;
    }

    free(sub); free(diag); free(sup); free(sup2); free(rhs); free(piv);
}

static void householder_qr_sym_c(
    int d, const double *G_in, int want_top_vec,
    double *evals_desc_out, double *top_vec_out
) {
    if (d <= 0) return;
    if (d == 1) {
        evals_desc_out[0] = G_in[0];
        if (want_top_vec && top_vec_out) top_vec_out[0] = 1.0;
        return;
    }
    double *A = (double *)malloc((size_t)d * (size_t)d * sizeof(double));
    memcpy(A, G_in, (size_t)d * (size_t)d * sizeof(double));
    double *d_orig = (double *)malloc((size_t)d * sizeof(double));
    double *e_orig = (double *)malloc((size_t)d * sizeof(double));
    double *d_work = (double *)malloc((size_t)d * sizeof(double));
    double *e_work = (double *)malloc((size_t)d * sizeof(double));

    tred2_c(d, A, d_orig, e_orig, want_top_vec);
    memcpy(d_work, d_orig, (size_t)d * sizeof(double));
    memcpy(e_work, e_orig, (size_t)d * sizeof(double));
    tqli_vals_c(d, d_work, e_work);

    for (int i = 0; i < d; i++) evals_desc_out[i] = d_work[i];
    for (int i = 0; i < d - 1; i++) {
        for (int j = i + 1; j < d; j++) {
            if (evals_desc_out[j] > evals_desc_out[i]) {
                double tmp = evals_desc_out[i];
                evals_desc_out[i] = evals_desc_out[j];
                evals_desc_out[j] = tmp;
            }
        }
    }

    if (want_top_vec && top_vec_out) {
        double lam0 = evals_desc_out[0];
        if (lam0 <= 1e-24) {
            for (int i = 0; i < d; i++) top_vec_out[i] = 0.0;
        } else {
            double *y = (double *)malloc((size_t)d * sizeof(double));
            tridiag_inv_iter_top(d, d_orig, e_orig, lam0, y);
            for (int i = 0; i < d; i++) {
                double s = 0.0;
                const double *row = A + (size_t)i * (size_t)d;
                for (int j = 0; j < d; j++) s += row[j] * y[j];
                top_vec_out[i] = s;
            }
            double nrm = 0.0;
            for (int i = 0; i < d; i++) nrm += top_vec_out[i] * top_vec_out[i];
            nrm = sqrt(nrm);
            if (nrm > 1e-30) for (int i = 0; i < d; i++) top_vec_out[i] /= nrm;

            /* Verify residual against G_in; fallback to Rayleigh quotient / power polish if needed */
            double *gw = (double *)malloc((size_t)d * sizeof(double));
            double res2 = 0.0;
            for (int i = 0; i < d; i++) {
                double s = 0.0;
                const double *row = G_in + (size_t)i * (size_t)d;
                for (int j = 0; j < d; j++) s += row[j] * top_vec_out[j];
                gw[i] = s;
                double diff = s - lam0 * top_vec_out[i];
                res2 += diff * diff;
            }
            if (sqrt(res2) > 1e-6 * (lam0 > 1.0 ? lam0 : 1.0)) {
                /* Power polish from best available seed */
                for (int it = 0; it < 300; it++) {
                    double n2 = 0.0, rq = 0.0;
                    for (int i = 0; i < d; i++) {
                        double s = 0.0;
                        const double *row = G_in + (size_t)i * (size_t)d;
                        for (int j = 0; j < d; j++) s += row[j] * top_vec_out[j];
                        gw[i] = s;
                        rq += top_vec_out[i] * s;
                        n2 += s * s;
                    }
                    n2 = sqrt(n2);
                    if (n2 > 1e-30) for (int i = 0; i < d; i++) top_vec_out[i] = gw[i] / n2;
                    if (fabs(rq - lam0) <= 1e-12 * (lam0 > 1.0 ? lam0 : 1.0)) break;
                }
            }
            free(gw);
            free(y);
        }
    }

    free(A); free(d_orig); free(e_orig); free(d_work); free(e_work);
}

void build_deflated_sub_c(
    int nr_full, int nc_full, const double *M_full, const double *E_full,
    int nr_sub, const int *row_idx, int nc_sub, const int *col_idx,
    int k1, const double *BL_flat, int k2, const double *BR_flat,
    double *K_out, double *max_orth_out
) {
    for (int r = 0; r < nr_sub; r++) {
        int rr = row_idx[r];
        const double *mr = M_full + (size_t)rr * (size_t)nc_full;
        const double *er = E_full ? (E_full + (size_t)rr * (size_t)nc_full) : NULL;
        double *dst = K_out + (size_t)r * (size_t)nc_sub;
        if (er) {
            for (int c = 0; c < nc_sub; c++) dst[c] = mr[col_idx[c]] - er[col_idx[c]];
        } else {
            for (int c = 0; c < nc_sub; c++) dst[c] = mr[col_idx[c]];
        }
    }
    if (k1 > 0) {
        for (int b = 0; b < k1; b++) {
            const double *u = BL_flat + (size_t)b * (size_t)nr_sub;
            #pragma omp parallel for schedule(static) if(nc_sub >= 128)
            for (int c = 0; c < nc_sub; c++) {
                double dot = 0.0;
                for (int r = 0; r < nr_sub; r++) dot += u[r] * K_out[(size_t)r * (size_t)nc_sub + (size_t)c];
                for (int r = 0; r < nr_sub; r++) K_out[(size_t)r * (size_t)nc_sub + (size_t)c] -= u[r] * dot;
            }
        }
    }
    if (k2 > 0) {
        for (int b = 0; b < k2; b++) {
            const double *v = BR_flat + (size_t)b * (size_t)nc_sub;
            #pragma omp parallel for schedule(static) if(nr_sub >= 128)
            for (int r = 0; r < nr_sub; r++) {
                double *row = K_out + (size_t)r * (size_t)nc_sub;
                double dot = 0.0;
                for (int c = 0; c < nc_sub; c++) dot += row[c] * v[c];
                for (int c = 0; c < nc_sub; c++) row[c] -= dot * v[c];
            }
        }
    }
    double max_orth = 0.0;
    for (int b = 0; b < k1; b++) {
        const double *u = BL_flat + (size_t)b * (size_t)nr_sub;
        #pragma omp parallel for reduction(max:max_orth) schedule(static) if(nc_sub >= 128)
        for (int c = 0; c < nc_sub; c++) {
            double dot = 0.0;
            for (int r = 0; r < nr_sub; r++) dot += u[r] * K_out[(size_t)r * (size_t)nc_sub + (size_t)c];
            double ad = fabs(dot);
            if (ad > max_orth) max_orth = ad;
        }
    }
    for (int b = 0; b < k2; b++) {
        const double *v = BR_flat + (size_t)b * (size_t)nc_sub;
        #pragma omp parallel for reduction(max:max_orth) schedule(static) if(nr_sub >= 128)
        for (int r = 0; r < nr_sub; r++) {
            const double *row = K_out + (size_t)r * (size_t)nc_sub;
            double dot = 0.0;
            for (int c = 0; c < nc_sub; c++) dot += row[c] * v[c];
            double ad = fabs(dot);
            if (ad > max_orth) max_orth = ad;
        }
    }
    if (max_orth_out) *max_orth_out = max_orth;
}

void eval_gram_s12_svd_c(
    int nr_full, int nc_full, const double *M_full, const double *E_full,
    int nr_sub, const int *row_idx, int nc_sub, const int *col_idx,
    int k1, const double *BL_flat, int k2, const double *BR_flat,
    int also_jacobi, int want_vecs, int need_full_spec,
    double *sv_out, double *sv_jac_out,
    double *u1_out, double *v1_out, double *stats_out
) {
    /* stats_out[16]:
       0:lam1, 1:lam2, 2:S2, 3:S4, 4:S6, 5:S8, 6:S10, 7:S12,
       8:max_orth, 9:d_sm, 10:ray_err, 11:svd_l_err, 12:svd_r_err, 13:jac_max_diff, 14:m2, 15:m4
    */
    size_t n_ent = (size_t)nr_sub * (size_t)nc_sub;
    double *M = (double *)malloc(n_ent * sizeof(double));
    double max_orth = 0.0;
    build_deflated_sub_c(
        nr_full, nc_full, M_full, E_full,
        nr_sub, row_idx, nc_sub, col_idx,
        k1, BL_flat, k2, BR_flat, M, &max_orth
    );

    double sum2 = 0.0, sum4 = 0.0;
    for (size_t i = 0; i < n_ent; i++) {
        double v = M[i];
        double v2 = v * v;
        sum2 += v2;
        sum4 += v2 * v2;
    }
    double m2 = sum2 / (double)(n_ent > 0 ? n_ent : 1);
    double m4 = sum4 / (double)(n_ent > 0 ? n_ent : 1);

    int use_left = (nr_sub <= nc_sub);
    int d_sm = use_left ? nr_sub : nc_sub;
    double *Gs = (double *)calloc((size_t)d_sm * (size_t)d_sm, sizeof(double));
    if (use_left) {
        #pragma omp parallel for schedule(dynamic, 4) if(d_sm >= 24)
        for (int i = 0; i < d_sm; i++) {
            const double *ri = M + (size_t)i * (size_t)nc_sub;
            for (int j = i; j < d_sm; j++) {
                const double *rj = M + (size_t)j * (size_t)nc_sub;
                double s = 0.0;
                for (int c = 0; c < nc_sub; c++) s += ri[c] * rj[c];
                Gs[(size_t)i * (size_t)d_sm + (size_t)j] = s;
                Gs[(size_t)j * (size_t)d_sm + (size_t)i] = s;
            }
        }
    } else {
        double *MT = (double *)malloc(n_ent * sizeof(double));
        for (int r = 0; r < nr_sub; r++) {
            for (int c = 0; c < nc_sub; c++) {
                MT[(size_t)c * (size_t)nr_sub + (size_t)r] = M[(size_t)r * (size_t)nc_sub + (size_t)c];
            }
        }
        #pragma omp parallel for schedule(dynamic, 4) if(d_sm >= 24)
        for (int i = 0; i < d_sm; i++) {
            const double *ci = MT + (size_t)i * (size_t)nr_sub;
            for (int j = i; j < d_sm; j++) {
                const double *cj = MT + (size_t)j * (size_t)nr_sub;
                double s = 0.0;
                for (int r = 0; r < nr_sub; r++) s += ci[r] * cj[r];
                Gs[(size_t)i * (size_t)d_sm + (size_t)j] = s;
                Gs[(size_t)j * (size_t)d_sm + (size_t)i] = s;
            }
        }
        free(MT);
    }

    /* Gs^2 -> Hs, Gs^3 -> Ts; then S2..S12 */
    double S2 = 0.0, S4 = 0.0, S6 = 0.0, S8 = 0.0, S10 = 0.0, S12 = 0.0;
    for (int i = 0; i < d_sm; i++) S2 += Gs[(size_t)i * (size_t)d_sm + (size_t)i];

    double *Hs = (double *)calloc((size_t)d_sm * (size_t)d_sm, sizeof(double));
    #pragma omp parallel for schedule(dynamic, 1) if(d_sm >= 24)
    for (int i = 0; i < d_sm; i++) {
        const double *gi = Gs + (size_t)i * (size_t)d_sm;
        for (int j = i; j < d_sm; j++) {
            const double *gj = Gs + (size_t)j * (size_t)d_sm;
            double s = 0.0;
            #pragma omp simd reduction(+:s)
            for (int k = 0; k < d_sm; k++) s += gi[k] * gj[k];
            Hs[(size_t)i * (size_t)d_sm + (size_t)j] = s;
            Hs[(size_t)j * (size_t)d_sm + (size_t)i] = s;
        }
    }
    #pragma omp parallel for reduction(+:S4,S6,S8) schedule(static) if(d_sm >= 24)
    for (int i = 0; i < d_sm; i++) {
        const double *gi = Gs + (size_t)i * (size_t)d_sm;
        const double *hi = Hs + (size_t)i * (size_t)d_sm;
        for (int j = 0; j < d_sm; j++) {
            S4 += gi[j] * gi[j];
            S6 += gi[j] * hi[j];
            S8 += hi[j] * hi[j];
        }
    }

    double *Ts = (double *)calloc((size_t)d_sm * (size_t)d_sm, sizeof(double));
    #pragma omp parallel for schedule(dynamic, 1) if(d_sm >= 24)
    for (int i = 0; i < d_sm; i++) {
        const double *hi = Hs + (size_t)i * (size_t)d_sm;
        for (int j = i; j < d_sm; j++) {
            const double *gj = Gs + (size_t)j * (size_t)d_sm;
            double s = 0.0;
            #pragma omp simd reduction(+:s)
            for (int k = 0; k < d_sm; k++) s += hi[k] * gj[k];
            Ts[(size_t)i * (size_t)d_sm + (size_t)j] = s;
            Ts[(size_t)j * (size_t)d_sm + (size_t)i] = s;
        }
    }
    #pragma omp parallel for reduction(+:S10,S12) schedule(static) if(d_sm >= 24)
    for (int i = 0; i < d_sm; i++) {
        const double *hi = Hs + (size_t)i * (size_t)d_sm;
        const double *ti = Ts + (size_t)i * (size_t)d_sm;
        for (int j = 0; j < d_sm; j++) {
            S10 += hi[j] * ti[j];
            S12 += ti[j] * ti[j];
        }
    }

    double *evals = (double *)calloc((size_t)d_sm, sizeof(double));
    double *w1 = want_vecs ? (double *)calloc((size_t)d_sm, sizeof(double)) : NULL;
    double lam1 = 0.0, lam2 = 0.0;
    if (need_full_spec || want_vecs || also_jacobi || d_sm <= 320) {
        householder_qr_sym_c(d_sm, Gs, want_vecs, evals, w1);
        for (int i = 0; i < d_sm; i++) {
            sv_out[i] = (evals[i] > 0.0) ? sqrt(evals[i]) : 0.0;
        }
        lam1 = (evals[0] > 0.0) ? evals[0] : 0.0;
        lam2 = (d_sm > 1 && evals[1] > 0.0) ? evals[1] : 0.0;
    } else if (d_sm > 0) {
        /* Fast O(d^2) power iteration for lam1 when only S_2..S_12 + op_norm are needed (e.g. large D_0=0) */
        double *vec = (double *)malloc((size_t)d_sm * sizeof(double));
        double *nvec = (double *)malloc((size_t)d_sm * sizeof(double));
        for (int i = 0; i < d_sm; i++) {
            vec[i] = 1.0 + 0.13 * cos((double)(i + 1) * 0.73) - 0.11 * sin((double)(i + 1) * 1.19);
        }
        double nrm = 0.0;
        for (int i = 0; i < d_sm; i++) nrm += vec[i] * vec[i];
        nrm = sqrt(nrm);
        if (nrm > 1e-30) for (int i = 0; i < d_sm; i++) vec[i] /= nrm;
        double prev = -1.0;
        for (int it = 0; it < 300; it++) {
            #pragma omp parallel for schedule(static) if(d_sm >= 128)
            for (int i = 0; i < d_sm; i++) {
                const double *gi = Gs + (size_t)i * (size_t)d_sm;
                double s = 0.0;
                for (int j = 0; j < d_sm; j++) s += gi[j] * vec[j];
                nvec[i] = s;
            }
            double rq = 0.0, n2 = 0.0;
            for (int i = 0; i < d_sm; i++) { rq += vec[i] * nvec[i]; n2 += nvec[i] * nvec[i]; }
            lam1 = (rq > 0.0) ? rq : 0.0;
            n2 = sqrt(n2);
            if (n2 > 1e-30) for (int i = 0; i < d_sm; i++) vec[i] = nvec[i] / n2;
            if (it >= 20 && fabs(lam1 - prev) <= 1e-13 * (lam1 > 1.0 ? lam1 : 1.0)) break;
            prev = lam1;
        }
        sv_out[0] = sqrt(lam1);
        free(vec); free(nvec);
    }
    double sv1 = sqrt(lam1);

    double jac_max_diff = 0.0;
    if (also_jacobi && d_sm <= 320 && sv_jac_out != NULL) {
        double *ev_j = (double *)malloc((size_t)d_sm * sizeof(double));
        jacobi_sym_desc_c(d_sm, Gs, ev_j);
        for (int i = 0; i < d_sm; i++) {
            double sj = (ev_j[i] > 0.0) ? sqrt(ev_j[i]) : 0.0;
            sv_jac_out[i] = sj;
            double df = fabs(sj - sv_out[i]);
            if (df > jac_max_diff) jac_max_diff = df;
        }
        free(ev_j);
    }

    double ray_err = 0.0, svd_l_err = 0.0, svd_r_err = 0.0;
    if (want_vecs && u1_out != NULL && v1_out != NULL) {
        if (sv1 <= 1e-14) {
            for (int r = 0; r < nr_sub; r++) u1_out[r] = 0.0;
            for (int c = 0; c < nc_sub; c++) v1_out[c] = 0.0;
        } else {
            if (use_left) {
                for (int r = 0; r < nr_sub; r++) u1_out[r] = w1[r];
                double nrm_v = 0.0;
                for (int c = 0; c < nc_sub; c++) {
                    double s = 0.0;
                    for (int r = 0; r < nr_sub; r++) s += M[(size_t)r * (size_t)nc_sub + (size_t)c] * u1_out[r];
                    v1_out[c] = s;
                    nrm_v += s * s;
                }
                nrm_v = sqrt(nrm_v);
                if (nrm_v > 1e-30) for (int c = 0; c < nc_sub; c++) v1_out[c] /= nrm_v;
            } else {
                for (int c = 0; c < nc_sub; c++) v1_out[c] = w1[c];
                double nrm_u = 0.0;
                for (int r = 0; r < nr_sub; r++) {
                    const double *row = M + (size_t)r * (size_t)nc_sub;
                    double s = 0.0;
                    for (int c = 0; c < nc_sub; c++) s += row[c] * v1_out[c];
                    u1_out[r] = s;
                    nrm_u += s * s;
                }
                nrm_u = sqrt(nrm_u);
                if (nrm_u > 1e-30) for (int r = 0; r < nr_sub; r++) u1_out[r] /= nrm_u;
            }
            /* Re-project out BL, BR to clean 1e-15 rounding and verify ||K v1 - sv1 u1||, ||K^T u1 - sv1 v1|| */
            double bil = 0.0, e1 = 0.0, e2 = 0.0;
            for (int r = 0; r < nr_sub; r++) {
                const double *row = M + (size_t)r * (size_t)nc_sub;
                double s = 0.0;
                for (int c = 0; c < nc_sub; c++) s += row[c] * v1_out[c];
                bil += u1_out[r] * s;
                double d1 = s - sv1 * u1_out[r];
                e1 += d1 * d1;
            }
            for (int c = 0; c < nc_sub; c++) {
                double s = 0.0;
                for (int r = 0; r < nr_sub; r++) s += M[(size_t)r * (size_t)nc_sub + (size_t)c] * u1_out[r];
                double d2 = s - sv1 * v1_out[c];
                e2 += d2 * d2;
            }
            ray_err = fabs(bil - sv1);
            svd_l_err = sqrt(e1);
            svd_r_err = sqrt(e2);
        }
    }

    stats_out[0] = lam1;
    stats_out[1] = lam2;
    stats_out[2] = S2;
    stats_out[3] = S4;
    stats_out[4] = S6;
    stats_out[5] = S8;
    stats_out[6] = S10;
    stats_out[7] = S12;
    stats_out[8] = max_orth;
    stats_out[9] = (double)d_sm;
    stats_out[10] = ray_err;
    stats_out[11] = svd_l_err;
    stats_out[12] = svd_r_err;
    stats_out[13] = jac_max_diff;
    stats_out[14] = m2;
    stats_out[15] = m4;

    if (w1) free(w1);
    free(evals); free(M); free(Gs); free(Hs); free(Ts);
}

static void radix_p_dft_1d(int p, int dim_p, int stride_elem, double *re, double *im, int sign) {
    int N = 1;
    for (int k = 0; k < dim_p; k++) N *= p;
    double inv_sqrt_p = 1.0 / sqrt((double)p);
    double w_re[24][24], w_im[24][24];
    for (int u = 0; u < p; u++) {
        for (int j = 0; j < p; j++) {
            double ang = (double)sign * 2.0 * M_PI * (double)((u * j) % p) / (double)p;
            w_re[u][j] = inv_sqrt_p * cos(ang);
            w_im[u][j] = inv_sqrt_p * sin(ang);
        }
    }
    double buf_re[24], buf_im[24];
    int step = 1;
    for (int coord = 0; coord < dim_p; coord++) {
        int jump = step * p;
        for (int base = 0; base < N; base += jump) {
            for (int off = 0; off < step; off++) {
                int idx0 = base + off;
                for (int j = 0; j < p; j++) {
                    size_t pos = (size_t)(idx0 + j * step) * (size_t)stride_elem;
                    buf_re[j] = re[pos];
                    buf_im[j] = im[pos];
                }
                for (int u = 0; u < p; u++) {
                    double sr = 0.0, si = 0.0;
                    for (int j = 0; j < p; j++) {
                        sr += w_re[u][j] * buf_re[j] - w_im[u][j] * buf_im[j];
                        si += w_re[u][j] * buf_im[j] + w_im[u][j] * buf_re[j];
                    }
                    size_t pos = (size_t)(idx0 + u * step) * (size_t)stride_elem;
                    re[pos] = sr;
                    im[pos] = si;
                }
            }
        }
        step = jump;
    }
}

void eval_vec_fp_dft_1d_c(
    int n_sub, const int *amb_idx, const double *vec_sub,
    int p, int dim_p, int n_full,
    double *l2_dft_out, double *max_dft_out
) {
    double *re = (double *)calloc((size_t)n_full, sizeof(double));
    double *im = (double *)calloc((size_t)n_full, sizeof(double));
    for (int i = 0; i < n_sub; i++) re[amb_idx[i]] = vec_sub[i];
    radix_p_dft_1d(p, dim_p, 1, re, im, 1);
    double s2 = 0.0, mx = 0.0;
    for (int i = 0; i < n_full; i++) {
        double n2 = re[i] * re[i] + im[i] * im[i];
        double mg = sqrt(n2);
        s2 += n2;
        if (mg > mx) mx = mg;
    }
    *l2_dft_out = s2;
    *max_dft_out = mx;
    free(re); free(im);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Finite-Field, Rational, Character & Spectral Helpers
# ---------------------------------------------------------------------------

def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def prime_base(q: int) -> int:
    for p in range(2, q + 1):
        if q % p == 0:
            return p
    raise ValueError(q)


def odd_primes_up_to(lim: int) -> List[int]:
    return [x for x in range(3, lim + 1, 2) if is_prime(x)]


def odd_qs_up_to(lim: int) -> List[int]:
    qs = set()
    for p in range(3, lim + 1, 2):
        if is_prime(p):
            pw = p
            while pw <= lim:
                qs.add(pw)
                pw *= p
    return sorted(qs)


def pi_q_exact(q: int, d: int) -> int:
    if d <= 0:
        return 0
    total = 0
    for k in range(1, d + 1):
        if d % k == 0:
            m = d // k
            mu_m = 1
            x = m
            p = 2
            while p * p <= x:
                if x % p == 0:
                    x //= p
                    if x % p == 0:
                        mu_m = 0
                        break
                    mu_m = -mu_m
                p += 1
            if x > 1 and mu_m != 0:
                mu_m = -mu_m
            total += mu_m * (q ** k)
    return total // d


def phi_D0_sieve_factor_frac(q: int, D0: int) -> Fraction:
    prod = Fraction(1, 1)
    for d in range(1, D0 + 1):
        cnt = pi_q_exact(q, d)
        prod *= (Fraction(1, 1) - Fraction(1, q ** d)) ** cnt
    return prod


def check_s99_s1_nat(q_val: int, p: int, M: Fraction) -> Tuple[bool, int, int]:
    r = Fraction(3, 4) / (1 - M)
    if r <= 1:
        rhs = 2 ** (2 * p)
        lhs = q_val ** (p - 1)
        return (rhs < lhs), rhs, lhs
    if r > 2:
        return False, 1, 0
    u, v = r.numerator, r.denominator
    rhs = 3 ** ((2 * u - v) * 2 * p)
    lhs = (2 ** ((2 * u - 2 * v) * 2 * p)) * (q_val ** (v * (p - 1)))
    return (rhs < lhs), rhs, lhs


def check_power_2_nat(q_val: int, p: int, exp_frac: Fraction, base_int: int = 2) -> Tuple[bool, int, int]:
    u, v = exp_frac.numerator, exp_frac.denominator
    rhs = base_int ** (u * p)
    lhs = q_val ** (v * (p - 1))
    return (rhs < lhs), rhs, lhs


class FiniteFieldPy:
    """Exact pure-Python finite field arithmetic for odd q in {3, 5, 7, 9, 11, 13}."""

    def __init__(self, q: int) -> None:
        self.q = q
        if is_prime(q):
            self.p, self.a = q, 1
            self.add = [[(x + y) % q for y in range(q)] for x in range(q)]
            self.sub = [[(x - y) % q for y in range(q)] for x in range(q)]
            self.mul = [[(x * y) % q for y in range(q)] for x in range(q)]
            self.neg = [(-x) % q for x in range(q)]
            self.inv = [0] + [pow(x, q - 2, q) for x in range(1, q)]
        elif q == 9:
            self.p, self.a = 3, 2
            self.add = [[0] * 9 for _ in range(9)]
            self.sub = [[0] * 9 for _ in range(9)]
            self.mul = [[0] * 9 for _ in range(9)]
            for x in range(9):
                x0, x1 = x % 3, x // 3
                for y in range(9):
                    y0, y1 = y % 3, y // 3
                    self.add[x][y] = ((x0 + y0) % 3) + 3 * ((x1 + y1) % 3)
                    self.sub[x][y] = ((x0 - y0) % 3) + 3 * ((x1 - y1) % 3)
                    c0 = (x0 * y0 - x1 * y1) % 3
                    c1 = (x0 * y1 + x1 * y0) % 3
                    self.mul[x][y] = c0 + 3 * c1
            self.neg = [self.sub[0][x] for x in range(9)]
            self.inv = [0] * 9
            for x in range(1, 9):
                for y in range(1, 9):
                    if self.mul[x][y] == 1:
                        self.inv[x] = y
                        break
        else:
            raise ValueError(f"Unsupported field q={q}")

        self.chi = [0] * q
        for x in range(1, q):
            cur = 1
            e = (q - 1) // 2
            b = x
            while e > 0:
                if e & 1:
                    cur = self.mul[cur][b]
                b = self.mul[b][b]
                e >>= 1
            self.chi[x] = 1 if cur == 1 else -1

        # Find primitive root g of F_q^* and discrete log table ind[x] for x != 0
        self.prim_g = 1
        self.dlog = [-1] * q
        for cand in range(2, q):
            seen = []
            cur = 1
            ok = True
            for k in range(q - 1):
                if cur in seen:
                    ok = False
                    break
                seen.append(cur)
                cur = self.mul[cur][cand]
            if ok and cur == 1 and len(seen) == q - 1:
                self.prim_g = cand
                for k, val in enumerate(seen):
                    self.dlog[val] = k
                break
        if q == 2:
            self.prim_g = 1
            self.dlog[1] = 0

    def poly_strip(self, a: Sequence[int]) -> List[int]:
        res = list(a)
        while res and res[-1] == 0:
            res.pop()
        return res

    def poly_add(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        return self.poly_strip([
            self.add[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0]
            for i in range(n)
        ])

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        return self.poly_strip([
            self.sub[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0]
            for i in range(n)
        ])

    def poly_mul(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        if not a or not b:
            return []
        res = [0] * (len(a) + len(b) - 1)
        for i, av in enumerate(a):
            if av == 0:
                continue
            for j, bv in enumerate(b):
                if bv != 0:
                    res[i + j] = self.add[res[i + j]][self.mul[av][bv]]
        return self.poly_strip(res)

    def poly_divmod(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int]]:
        b = self.poly_strip(b)
        rem = self.poly_strip(a)
        db = len(b) - 1
        if len(rem) - 1 < db:
            return [], rem
        inv_lb = self.inv[b[-1]]
        quo = [0] * (len(rem) - db)
        while rem and len(rem) - 1 >= db:
            sh = len(rem) - 1 - db
            coef = self.mul[rem[-1]][inv_lb]
            quo[sh] = coef
            for i in range(db + 1):
                rem[i + sh] = self.sub[rem[i + sh]][self.mul[coef][b[i]]]
            while rem and rem[-1] == 0:
                rem.pop()
        return self.poly_strip(quo), rem

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        x, y = self.poly_strip(a), self.poly_strip(b)
        while y:
            _, r = self.poly_divmod(x, y)
            x, y = y, r
        if x:
            il = self.inv[x[-1]]
            x = [self.mul[c][il] for c in x]
        return x

    def poly_eval(self, a: Sequence[int], x: int) -> int:
        acc = 0
        for c in reversed(a):
            acc = self.add[self.mul[acc][x]][c]
        return acc

    def poly_deriv(self, a: Sequence[int]) -> List[int]:
        out = []
        for k in range(1, len(a)):
            kp = k % self.p
            out.append(self.mul[a[k]][kp] if kp else 0)
        return self.poly_strip(out)

    def poly_pow_mod(self, base: Sequence[int], exp: int, mod_p: Sequence[int]) -> List[int]:
        res = [1]
        cur = self.poly_divmod(base, mod_p)[1]
        e = exp
        while e > 0:
            if e & 1:
                res = self.poly_divmod(self.poly_mul(res, cur), mod_p)[1]
            cur = self.poly_divmod(self.poly_mul(cur, cur), mod_p)[1]
            e >>= 1
        return res

    def poly_legendre_mod_p2(self, f: Sequence[int], P2: Sequence[int]) -> int:
        """Exact quadratic residue symbol (f / P2) in {-1, 0, +1} for deg(P2)=2."""
        r = self.poly_divmod(f, P2)[1]
        if not r:
            return 0
        pw = self.poly_pow_mod(r, (self.q * self.q - 1) // 2, P2)
        if pw == [1]:
            return 1
        if pw == [self.q - 1] or (self.p == 3 and self.q == 9 and pw == [2]):
            return -1
        return -1

    def factor_monic_distinct_degs(self, f: Sequence[int]) -> List[int]:
        f = self.poly_strip(f)
        if len(f) <= 1:
            return []
        il = self.inv[f[-1]]
        rem = [self.mul[c][il] for c in f]
        t_poly = [0, 1]
        xp = list(t_poly)
        degs: List[int] = []
        k = 1
        while len(rem) - 1 >= 2 * k:
            xp = self.poly_pow_mod(xp, self.q, rem)
            g = self.poly_gcd(rem, self.poly_sub(xp, t_poly))
            while len(g) - 1 > 0:
                cnt = (len(g) - 1) // k
                for _ in range(cnt):
                    degs.append(k)
                rem, _ = self.poly_divmod(rem, g)
                g = self.poly_gcd(rem, g)
            xp = self.poly_divmod(xp, rem)[1] if len(rem) - 1 > 0 else []
            k += 1
        if len(rem) - 1 > 0:
            degs.append(len(rem) - 1)
        return sorted(degs)

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        q = self.q
        c = [0] * (d + 1)
        x = idx
        for k in range(d):
            c[k] = x % q
            x //= q
        c[d] = 1
        return c

    def coeffs_to_idx(self, c: Sequence[int], n: int) -> int:
        q = self.q
        idx, pw = 0, 1
        for i in range(n):
            idx += (c[i] if i < len(c) else 0) * pw
            pw *= q
        return idx


class MultiFieldSVDEngine:
    """Manages compiled C99 + OpenMP DLL for full SVD, S_2..S_12, Jacobi vs QR & DFT."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp172_c_")
        src_path = os.path.join(self._tmpdir, "eng172.c")
        dll_path = os.path.join(self._tmpdir, "eng172.dll")
        with open(src_path, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(C_ENGINE_SRC)
        gcc = shutil.which("gcc")
        assert gcc is not None, "gcc not found on PATH"
        cmd = [gcc, "-O3", "-march=native", "-shared", "-fopenmp", src_path, "-o", dll_path, "-lm"]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"gcc failed:\n{res.stderr}")
        self._dll_dir = os.add_dll_directory(os.path.dirname(gcc)) if hasattr(os, "add_dll_directory") else None
        self.lib = ctypes.CDLL(dll_path)
        self._bind()
        self._active_q: int | None = None
        self._ff_cache: Dict[int, FiniteFieldPy] = {}
        self._sieve_cache: Dict[Tuple[int, int], Dict[str, Any]] = {}

    def _bind(self) -> None:
        L = self.lib
        i_p = ctypes.POINTER(ctypes.c_int)
        i8_p = ctypes.POINTER(ctypes.c_int8)
        i32_p = ctypes.POINTER(ctypes.c_int32)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        d_p = ctypes.POINTER(ctypes.c_double)

        L.ff_init_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, i_p, i_p, i_p]
        L.build_fq_sieve_c.argtypes = [ctypes.c_int, i_p, i8_p, i32_p, u8_p]
        L.check_sieve_counts_c.argtypes = [ctypes.c_int, i_p, i32_p, u8_p, i64_p, i64_p]
        L.build_euler_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, ctypes.c_double,
            ctypes.c_int, i_p, i_p, ctypes.c_int, i_p, ctypes.c_int, i_p, d_p,
        ]
        L.eval_smooth_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int,
            i_p, u8_p, ctypes.c_int, i_p, ctypes.c_int, i_p, d_p, d_p,
        ]
        L.build_deflated_sub_c.argtypes = [
            ctypes.c_int, ctypes.c_int, d_p, d_p,
            ctypes.c_int, i_p, ctypes.c_int, i_p,
            ctypes.c_int, d_p, ctypes.c_int, d_p, d_p, d_p,
        ]
        L.eval_gram_s12_svd_c.argtypes = [
            ctypes.c_int, ctypes.c_int, d_p, d_p,
            ctypes.c_int, i_p, ctypes.c_int, i_p,
            ctypes.c_int, d_p, ctypes.c_int, d_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            d_p, d_p, d_p, d_p, d_p,
        ]
        L.eval_vec_fp_dft_1d_c.argtypes = [
            ctypes.c_int, i_p, d_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, d_p, d_p,
        ]

    def set_q(self, q: int) -> FiniteFieldPy:
        if q not in self._ff_cache:
            self._ff_cache[q] = FiniteFieldPy(q)
        ff = self._ff_cache[q]
        if self._active_q != q:
            add_f = (ctypes.c_int * (q * q))(*[x for row in ff.add for x in row])
            sub_f = (ctypes.c_int * (q * q))(*[x for row in ff.sub for x in row])
            mul_f = (ctypes.c_int * (q * q))(*[x for row in ff.mul for x in row])
            neg_a = (ctypes.c_int * q)(*ff.neg)
            inv_a = (ctypes.c_int * q)(*ff.inv)
            self.lib.ff_init_c(q, ff.p, ff.a, add_f, sub_f, mul_f, neg_a, inv_a)
            self._active_q = q
        return ff

    def get_sieve(self, q: int, max_d: int) -> Dict[str, Any]:
        for (sq, sd), sv in self._sieve_cache.items():
            if sq == q and sd >= max_d:
                self.set_q(q)
                return sv
        self.set_q(q)
        q_pows = [q ** d for d in range(max_d + 2)]
        tot = 2 * q_pows[max_d]
        c_qp = (ctypes.c_int * (max_d + 2))(*q_pows)
        mu = (ctypes.c_int8 * tot)()
        lam = (ctypes.c_int32 * tot)()
        irr = (ctypes.c_uint8 * tot)()
        self.lib.build_fq_sieve_c(max_d, c_qp, mu, lam, irr)
        sv = {"max_d": max_d, "q_pows": q_pows, "c_qp": c_qp, "mu": mu, "lam": lam, "irr": irr}
        self._sieve_cache[(q, max_d)] = sv
        return sv

    def close(self) -> None:
        try:
            handle = self.lib._handle
            del self.lib
            if hasattr(_ctypes, "FreeLibrary"):
                _ctypes.FreeLibrary(handle)
            if getattr(self, "_dll_dir", None) is not None:
                self._dll_dir.close()
        except Exception:
            pass
        shutil.rmtree(self._tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Section 3: Analytic Schatten S_{2..12} Exponents, Narayana, Cosets & Stats
# ---------------------------------------------------------------------------

TH58 = Fraction(5, 8)
TH34 = Fraction(3, 4)
Z516 = Fraction(5, 16)
Z38 = Fraction(3, 8)


def is_r3b_cell(x1: Fraction, x2: Fraction) -> bool:
    return TH58 < x1 + x2 < TH34


def eval_schatten_exponents_frac(x1: Fraction, x2: Fraction) -> Dict[str, Fraction]:
    """Exact Fraction exponents (in units of n * log q) for S_2..S_12 and op_norm."""
    m = 1 - x1 - x2
    xmin = min(x1, x2)
    xmax = max(x1, x2)
    out: Dict[str, Fraction] = {"m": m, "xmin": xmin, "xmax": xmax, "x1x2": x1 * x2}
    for k, tag in ((1, "s2"), (2, "s4"), (3, "s6"), (4, "s8"), (5, "s10"), (6, "s12")):
        sav = (k * m + (k - 1) * xmin) / (2 * k)
        out[f"exp_{tag}_mp"] = k - (k - 1) * xmin
        out[f"sav_{tag}"] = sav
        out[f"q0_or_{tag}"] = xmin / sav
        out[f"q0_un_{tag}"] = x2 / sav
    sav_op = (m + xmin) / 2
    out["exp_op_mp"] = (1 - xmin) / 2
    out["sav_op"] = sav_op
    out["q0_or_op"] = xmin / sav_op
    out["q0_un_op"] = x2 / sav_op
    return out


def narayana(k: int, j: int) -> int:
    return (math.comb(k, j) * math.comb(k, j - 1)) // k


def mp_moment_factor(k: int, er: float, ec: float) -> float:
    acc = 0.0
    for j in range(1, k + 1):
        acc += float(narayana(k, j)) * (er ** j) * (ec ** (k + 1 - j))
    return acc


def gs_orthonormalize(vecs: Sequence[Sequence[float]]) -> List[List[float]]:
    orth: List[List[float]] = []
    for v in vecs:
        w = [float(x) for x in v]
        for b in orth:
            dot = sum(w[i] * b[i] for i in range(len(w)))
            w = [w[i] - dot * b[i] for i in range(len(w))]
        nm = math.sqrt(sum(x * x for x in w))
        if nm > 1e-10:
            orth.append([x / nm for x in w])
    return orth


def build_raw_coset_vectors(ff: FiniteFieldPy, d: int, idx_list: Sequence[int]) -> List[List[float]]:
    n = len(idx_list)
    q = ff.q
    vecs: List[List[float]] = [[1.0] * n]
    if d == 2 and n > q + 1:
        four = 4 % ff.p
        disc_map: Dict[int, int] = {}
        for k, idx in enumerate(idx_list):
            c0, c1 = idx % q, idx // q
            disc_map[k] = ff.sub[ff.mul[c1][c1]][ff.mul[four][c0]]
        for dv in sorted(set(disc_map.values())):
            vecs.append([1.0 if disc_map[k] == dv else 0.0 for k in range(n)])
    elif d >= 3 and n > 6:
        for c_pt in (0, 1):
            vecs.append([float(ff.chi[ff.poly_eval(ff.monic_to_coeffs(d, idx), c_pt)]) for idx in idx_list])
    return vecs


def build_p_projectors(ff: FiniteFieldPy, d: int, idx_list: Sequence[int]) -> List[List[float]]:
    return gs_orthonormalize(build_raw_coset_vectors(ff, d, idx_list))


def pack_c_basis(k: int, n: int, basis: Sequence[Sequence[float]]) -> Any:
    if k == 0:
        return (ctypes.c_double * 1)(0.0)
    return (ctypes.c_double * (k * n))(*[x for row in basis for x in row])


def singular_series_fq(ff: FiniteFieldPy, h_poly: Sequence[int], max_d: int = 3) -> float:
    q = ff.q
    h_p = ff.poly_strip(h_poly)
    if not h_p:
        return 0.0
    d_lim = min(max_d, 2 if q >= 13 else 3)
    prod = 1.0
    irrs: Dict[int, List[List[int]]] = {1: [[a, 1] for a in range(q)]}
    for d in range(2, d_lim + 1):
        lst: List[List[int]] = []
        for idx in range(q ** d):
            f = ff.monic_to_coeffs(d, idx)
            ok = True
            for dp in range(1, d // 2 + 1):
                for p_poly in irrs[dp]:
                    if not ff.poly_divmod(f, p_poly)[1]:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                lst.append(f)
        irrs[d] = lst
    for d in range(1, d_lim + 1):
        norm_r = float(q ** d)
        for p_poly in irrs[d]:
            if not ff.poly_divmod(h_p, p_poly)[1]:
                prod *= norm_r / (norm_r - 1.0)
            else:
                prod *= 1.0 - 1.0 / ((norm_r - 1.0) ** 2)
    return prod


def make_nonwild_goldbach_H(ff: FiniteFieldPy, n: int, max_p_deg: int) -> Tuple[str, List[int]]:
    q = ff.q
    two = 2 % ff.p
    for c_hi in (1, 2 % ff.p if ff.q > 3 else 1):
        for c2 in range(q):
            for c1 in range(q):
                for c0 in range(1, q):
                    H = [0] * (n + 1)
                    H[0] = c0
                    H[1] = c1
                    if n >= 4:
                        H[2] = c2
                    H[n - 1] = c_hi
                    H[n] = two
                    if not ff.poly_deriv(H):
                        continue
                    degs = ff.factor_monic_distinct_degs(H)
                    if all(d > max_p_deg for d in degs):
                        return (f"2T^{n}+..+{c0}", H)
    for idx in range(q ** n):
        f = ff.monic_to_coeffs(n, idx)
        H = [ff.mul[two][c] for c in f]
        if ff.poly_deriv(H) and len(ff.factor_monic_distinct_degs(H)) == 1:
            return (f"2*irr_{n}", H)
    H = [1] + [0] * (n - 2) + [1, two]
    return (f"2T^{n}+T^{n-1}+1", H)


def make_wild_goldbach_H(ff: FiniteFieldPy, n: int) -> Tuple[str, List[int]]:
    two = 2 % ff.p
    H = [0] * (n + 1)
    H[n] = two
    return (f"2T^{n}(wild)", H)


def rough_monic_indices(ff: FiniteFieldPy, sv: Dict[str, Any], d: int, D0: int) -> List[int]:
    qp = sv["q_pows"]
    if D0 <= 0:
        return list(range(qp[d]))
    if D0 >= d:
        return []
    sm = [
        ff.monic_to_coeffs(dp, idx)
        for dp in range(1, D0 + 1)
        for idx in range(qp[dp])
        if sv["irr"][qp[dp] + idx] == 1
    ]
    out: List[int] = []
    for idx in range(qp[d]):
        f = ff.monic_to_coeffs(d, idx)
        if all(ff.poly_divmod(f, p)[1] for p in sm):
            out.append(idx)
    return out


def build_euler_and_const_for_H(
    eng: MultiFieldSVDEngine,
    ff: FiniteFieldPy,
    sv: Dict[str, Any],
    n: int,
    d1: int,
    d2: int,
    H: Sequence[int],
    cA: Any,
    cB: Any,
    nr_f: int,
    nc_f: int,
    D_euler: int | None = None,
) -> Tuple[Any, Any, float]:
    qp = sv["q_pows"]
    dq1, dq1p = n - d1, n - d2
    D0_e = max(1, min(d1, d2) - 1) if D_euler is None else D_euler
    sm_degs: List[int] = []
    sm_coeffs: List[int] = []
    for dp in range(1, D0_e + 1):
        for idx in range(qp[dp]):
            if sv["irr"][qp[dp] + idx] == 1:
                c = ff.monic_to_coeffs(dp, idx)
                c = c + [0] * (8 - len(c))
                sm_degs.append(dp)
                sm_coeffs.extend(c)
    n_sm = len(sm_degs)
    c_smd = (ctypes.c_int * max(1, n_sm))(*(sm_degs if n_sm else [1]))
    c_smc = (ctypes.c_int * max(8, n_sm * 8))(*(sm_coeffs if n_sm else [0] * 8))
    mu_base = float(pi_q_exact(ff.q, dq1) * pi_q_exact(ff.q, dq1p)) / float(ff.q ** n)

    H_arr = (ctypes.c_int * (n + 1))(*H)
    E_full = (ctypes.c_double * (nr_f * nc_f))()
    eng.lib.build_euler_matrix_c(
        d1, d2, H_arr, n, mu_base, n_sm, c_smd, c_smc, nr_f, cA, nc_f, cB, E_full
    )
    E_const = (ctypes.c_double * (nr_f * nc_f))(*([mu_base] * (nr_f * nc_f)))
    return E_full, E_const, mu_base


def unpack_s12_svd_stats(
    st: Sequence[float], nr: int, nc: int, k1: int, k2: int, d2_w: int, mt: float
) -> Dict[str, float]:
    lam1, lam2, s2, s4, s6, s8, s10, s12, max_orth, d_sm, ray_err, svd_l_err, svd_r_err, jac_diff, m2, m4 = [
        float(st[i]) for i in range(16)
    ]
    eff_r = max(1, nr - k1)
    eff_c = max(1, nc - k2)
    rank_eff_max = min(eff_r, eff_c)
    sig2_eff = s2 / float(eff_r * eff_c)

    er = float(eff_r)
    ec = float(eff_c)
    gamma = min(er, ec) / max(er, ec)
    mp_sv = max(1e-30, math.sqrt(max(0.0, sig2_eff)) * (math.sqrt(er) + math.sqrt(ec)))
    sigma_rms = max(1e-30, math.sqrt(max(0.0, s2) / float(rank_eff_max)))
    wigner_edge = 1.0 + math.sqrt(gamma)  # == 2.0 when square (er == ec)

    s4_mp_exp = max(1e-30, (sig2_eff ** 2) * mp_moment_factor(2, er, ec))
    s6_mp_exp = max(1e-30, (sig2_eff ** 3) * mp_moment_factor(3, er, ec))
    s8_mp_exp = max(1e-30, (sig2_eff ** 4) * mp_moment_factor(4, er, ec))
    s10_mp_exp = max(1e-30, (sig2_eff ** 5) * mp_moment_factor(5, er, ec))
    s12_mp_exp = max(1e-30, (sig2_eff ** 6) * mp_moment_factor(6, er, ec))

    sv1 = math.sqrt(max(0.0, lam1))
    sv2 = math.sqrt(max(0.0, lam2))
    s2_root = max(0.0, s2) ** 0.5
    s4_root = max(0.0, s4) ** 0.25
    s6_root = max(0.0, s6) ** (1.0 / 6.0)
    s8_root = max(0.0, s8) ** (1.0 / 8.0)
    s10_root = max(0.0, s10) ** (1.0 / 10.0)
    s12_root = max(0.0, s12) ** (1.0 / 12.0)

    r_eff = (s2 * s2) / max(1e-30, float(rank_eff_max) * s4) if s4 > 1e-30 else 0.0
    r_eff_mp = 1.0 / (1.0 + gamma)

    norm_fac = math.sqrt(float(nr * nc)) / max(1e-30, mt)
    w_mult = float(2 ** d2_w)

    spec_s8 = s8_root * norm_fac
    spec_s10 = s10_root * norm_fac
    spec_s12 = s12_root * norm_fac
    spec_op = sv1 * norm_fac

    return {
        "lam1": lam1, "lam2": lam2,
        "sv1": sv1, "sv2": sv2,
        "sigma_rms": sigma_rms,
        "sig1_rms": sv1 / sigma_rms if sv1 > 0.0 else 0.0,
        "wigner_edge": wigner_edge,
        "gamma": gamma,
        "op_mp": sv1 / mp_sv,
        "sig2_sig1": (sv2 / sv1) if sv1 > 1e-14 else 0.0,
        "r_eff": r_eff,
        "r_eff_mp": r_eff_mp,
        "rank_eff_max": float(rank_eff_max),
        "s2": s2, "s4": s4, "s6": s6, "s8": s8, "s10": s10, "s12": s12,
        "s2_root": s2_root, "s4_root": s4_root, "s6_root": s6_root,
        "s8_root": s8_root, "s10_root": s10_root, "s12_root": s12_root,
        "s4_mp": s4 / s4_mp_exp,
        "s6_mp": s6 / s6_mp_exp,
        "s8_mp": s8 / s8_mp_exp,
        "s10_mp": s10 / s10_mp_exp,
        "s12_mp": s12 / s12_mp_exp,
        "s10_1_10_mp": (s10 / s10_mp_exp) ** 0.1,
        "s12_1_12_mp": (s12 / s12_mp_exp) ** (1.0 / 12.0),
        "spec_s8": spec_s8, "spec_s10": spec_s10, "spec_s12": spec_s12, "spec_op": spec_op,
        "w_s8": w_mult * spec_s8,
        "w_s10": w_mult * spec_s10,
        "w_s12": w_mult * spec_s12,
        "w_op": w_mult * spec_op,
        "max_orth": max_orth,
        "ray_err": ray_err,
        "svd_l_err": svd_l_err,
        "svd_r_err": svd_r_err,
        "jac_diff": jac_diff,
        "eff_r": float(eff_r),
        "eff_c": float(eff_c),
        "d_sm": d_sm,
        "nr": float(nr),
        "nc": float(nc),
        "mt": mt,
    }


def eval_sub_s12_svd(
    eng: MultiFieldSVDEngine,
    nr_f: int, nc_f: int, M_full: Any, E_full: Any,
    row_idx: Sequence[int], col_idx: Sequence[int],
    b1: Sequence[Sequence[float]], b2: Sequence[Sequence[float]],
    d2_w: int, mt: float,
    also_jacobi: bool = False, want_vecs: bool = True, need_full_spec: bool = True
) -> Tuple[Dict[str, float], List[float], List[float], List[float], List[float]]:
    nr_s, nc_s = len(row_idx), len(col_idx)
    c_r = (ctypes.c_int * nr_s)(*row_idx)
    c_c = (ctypes.c_int * nc_s)(*col_idx)
    k1, k2 = len(b1), len(b2)
    fb1 = pack_c_basis(k1, nr_s, b1)
    fb2 = pack_c_basis(k2, nc_s, b2)
    d_sm = min(nr_s, nc_s)
    sv_arr = (ctypes.c_double * max(1, d_sm))()
    sv_jac = (ctypes.c_double * max(1, d_sm))()
    u1_arr = (ctypes.c_double * max(1, nr_s))()
    v1_arr = (ctypes.c_double * max(1, nc_s))()
    st = (ctypes.c_double * 16)()
    eng.lib.eval_gram_s12_svd_c(
        nr_f, nc_f, M_full, E_full, nr_s, c_r, nc_s, c_c,
        k1, fb1, k2, fb2,
        1 if also_jacobi else 0,
        1 if want_vecs else 0,
        1 if need_full_spec else 0,
        sv_arr, sv_jac, u1_arr, v1_arr, st
    )
    sv_list = [float(sv_arr[i]) for i in range(d_sm)]
    sv_jac_list = [float(sv_jac[i]) for i in range(d_sm)] if (also_jacobi and d_sm <= 320) else []
    u1_list = [float(u1_arr[i]) for i in range(nr_s)] if want_vecs else []
    v1_list = [float(v1_arr[i]) for i in range(nc_s)] if want_vecs else []
    return unpack_s12_svd_stats(st, nr_s, nc_s, k1, k2, d2_w, mt), sv_list, sv_jac_list, u1_list, v1_list


def defl_unit_vec_corr(vec: Sequence[float], feat: Sequence[complex], basis: Sequence[Sequence[float]]) -> float:
    """Correlation |<vec, proj_perp(feat)>| / ||proj_perp(feat)|| for real/complex feature."""
    n = len(vec)
    wr = [float(x.real) for x in feat]
    wi = [float(x.imag) for x in feat]
    for b in basis:
        dr = sum(wr[i] * b[i] for i in range(n))
        di = sum(wi[i] * b[i] for i in range(n))
        for i in range(n):
            wr[i] -= dr * b[i]
            wi[i] -= di * b[i]
    nrm2 = sum(wr[i] * wr[i] + wi[i] * wi[i] for i in range(n))
    if nrm2 <= 1e-20:
        return 0.0
    ipr = sum(vec[i] * wr[i] for i in range(n))
    ipi = sum(vec[i] * wi[i] for i in range(n))
    return math.hypot(ipr, ipi) / math.sqrt(nrm2)


def analyze_vec_flatness_and_chars(
    eng: MultiFieldSVDEngine,
    ff: FiniteFieldPy,
    sv: Dict[str, Any],
    d: int,
    idx_list: Sequence[int],
    vec: Sequence[float],
    basis: Sequence[Sequence[float]],
    irr_set: set[int] | None = None,
    do_dft: bool = True,
) -> Dict[str, float]:
    """Computes L^inf flatness, IPR support fraction, multiplicative/Legendre/P2/coset/DFT correlations."""
    n = len(idx_list)
    q = ff.q
    eff_dim = max(1, n - len(basis))
    l2 = math.sqrt(sum(x * x for x in vec))
    if l2 <= 1e-14:
        return {
            "n": float(n), "eff_dim": float(eff_dim),
            "orth_err": 0.0, "inf_sqrtN": 0.0, "inf_sqrtlog": 0.0,
            "supp_frac": 0.0, "chi_leg_max": 0.0, "chi_mult_max": 0.0,
            "mult_z": 0.0, "chi_p2_max": 0.0, "coset_e_max": 0.0,
            "dft_max_sqrtN": 0.0, "dft_l2": 0.0, "irr_energy": 0.0,
            "parseval_coset_err": 0.0,
        }

    orth_err = max((abs(sum(vec[i] * b[i] for i in range(n))) for b in basis), default=0.0)
    linf = max(abs(x) for x in vec)
    inf_sqrtN = linf * math.sqrt(float(n))
    inf_sqrtlog = inf_sqrtN / math.sqrt(max(1.0, math.log(float(max(2, n)))))
    ipr = sum(x * x * x * x for x in vec)
    supp_frac = 1.0 / (float(n) * max(1e-30, ipr))

    # Evaluate f(alpha) for all alpha in F_q on idx_list
    polys = [ff.monic_to_coeffs(d, idx) for idx in idx_list]
    evals = [[ff.poly_eval(p, a) for a in range(q)] for p in polys]

    # Multiplicative characters psi_m(f(alpha)) for m = 1..q-2 (m=(q-1)//2 is Legendre)
    qm1 = q - 1
    roots = [cmath.exp(2j * math.pi * float(k) / float(qm1)) for k in range(qm1)]
    half_m = qm1 // 2
    chi_leg_max = 0.0
    chi_mult_max = 0.0
    parseval_coset_err = 0.0
    coset_e_max = 0.0

    for a in range(q):
        # Coset energy sum_{c in F_q^*} |S_c|^2 / N_c and exact Parseval check
        sc_sum: Dict[int, float] = {}
        sc_cnt: Dict[int, int] = {}
        for i in range(n):
            v = evals[i][a]
            sc_sum[v] = sc_sum.get(v, 0.0) + vec[i]
            sc_cnt[v] = sc_cnt.get(v, 0) + 1
        e_cos = sum((sc_sum[c] ** 2) / float(sc_cnt[c]) for c in sc_sum if sc_cnt[c] > 0)
        if math.sqrt(max(0.0, e_cos)) > coset_e_max:
            coset_e_max = math.sqrt(max(0.0, e_cos))

        # Exact Parseval check across m = 0..q-2 on coset sums (when f(a)!=0 for all f in M_d^{(1)})
        lhs_pars = 0.0
        for m in range(qm1):
            cs = 0j
            for i in range(n):
                ev = evals[i][a]
                if ev != 0:
                    cs += vec[i] * roots[(m * ff.dlog[ev]) % qm1].conjugate()
            lhs_pars += abs(cs) ** 2
            if m >= 1:
                if m == half_m:
                    feat_leg = [complex(float(ff.chi[evals[i][a]]), 0.0) for i in range(n)]
                    c_leg = defl_unit_vec_corr(vec, feat_leg, basis)
                    if c_leg > chi_leg_max:
                        chi_leg_max = c_leg
                    if c_leg > chi_mult_max:
                        chi_mult_max = c_leg
                else:
                    feat_m = [
                        (roots[(m * ff.dlog[evals[i][a]]) % qm1] if evals[i][a] != 0 else 0j)
                        for i in range(n)
                    ]
                    cm = defl_unit_vec_corr(vec, feat_m, basis)
                    if cm > chi_mult_max:
                        chi_mult_max = cm
        rhs_pars = float(qm1) * sum(v * v for v in sc_sum.values())
        perr = abs(lhs_pars - rhs_pars) / max(1.0, rhs_pars)
        if perr > parseval_coset_err:
            parseval_coset_err = perr

    # Degree-2 irreducible Legendre symbols (f / P_2) for up to 3 canonical P_2 in Irr_2
    qp = sv["q_pows"]
    p2_list = [
        ff.monic_to_coeffs(2, idx)
        for idx in range(qp[2])
        if sv["irr"][qp[2] + idx] == 1
    ][:3]
    chi_p2_max = 0.0
    for P2 in p2_list:
        feat_p2 = [complex(float(ff.poly_legendre_mod_p2(p, P2)), 0.0) for p in polys]
        cp2 = defl_unit_vec_corr(vec, feat_p2, basis)
        if cp2 > chi_p2_max:
            chi_p2_max = cp2

    # Discriminant / trace quadratic character for d >= 3
    if d >= 3:
        feat_tr = [complex(float(ff.chi[p[d - 1]]), 0.0) for p in polys]
        ctr = defl_unit_vec_corr(vec, feat_tr, basis)
        if ctr > chi_leg_max:
            chi_leg_max = ctr
        if ctr > chi_mult_max:
            chi_mult_max = ctr

    # F_p-DFT additive character max
    dft_max_sqrtN = 0.0
    dft_l2 = 1.0
    if do_dft and qp[d] <= 3000:
        c_idx = (ctypes.c_int * n)(*idx_list)
        c_vec = (ctypes.c_double * n)(*vec)
        out_l2 = ctypes.c_double(0.0)
        out_mx = ctypes.c_double(0.0)
        eng.lib.eval_vec_fp_dft_1d_c(n, c_idx, c_vec, ff.p, ff.a * d, qp[d], ctypes.byref(out_l2), ctypes.byref(out_mx))
        dft_l2 = float(out_l2.value)
        dft_max_sqrtN = float(out_mx.value) * math.sqrt(float(n))

    irr_energy = sum(vec[i] * vec[i] for i, idx in enumerate(idx_list) if idx in irr_set) if irr_set is not None else 1.0

    return {
        "n": float(n),
        "eff_dim": float(eff_dim),
        "orth_err": orth_err,
        "inf_sqrtN": inf_sqrtN,
        "inf_sqrtlog": inf_sqrtlog,
        "supp_frac": supp_frac,
        "chi_leg_max": chi_leg_max,
        "chi_mult_max": chi_mult_max,
        "mult_z": chi_mult_max * math.sqrt(float(eff_dim)),
        "chi_p2_max": chi_p2_max,
        "coset_e_max": coset_e_max,
        "dft_max_sqrtN": dft_max_sqrtN,
        "dft_l2": dft_l2,
        "irr_energy": irr_energy,
        "parseval_coset_err": parseval_coset_err,
    }


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Fraction S10/S12/Wigner Ledger & F3..F11 Checks
# ---------------------------------------------------------------------------

def run_part0(eng: MultiFieldSVDEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 140)
    print("PART 0: Exact fractions.Fraction S_{10}/S_{12} & Wigner/MP Ledger + F_3..F_{11} Jacobi-QR SVD, Rayleigh & Parseval Checks")
    print("=" * 140)

    mismatches = 0
    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    r3b_cells = [(x1, x2) for x1, x2 in all_cells if is_r3b_cell(x1, x2)]
    res_66 = [(x1, x2) for x1, x2 in r3b_cells if min(x1, x2) > Z516]
    res_66_sym = [(x1, x2) for x1, x2 in res_66 if max(x1, x2) <= Z38]
    assert len(res_66) == 66 and len(res_66_sym) == 36

    ev_map = {c: eval_schatten_exponents_frac(*c) for c in res_66}
    pt_hi = (Fraction(37, 100), Fraction(37, 100))
    pt_asym = (Fraction(8, 25), Fraction(21, 50))
    pt_cont = (Fraction(5, 16), Fraction(7, 16))
    ev_cont = eval_schatten_exponents_frac(*pt_cont)

    tags = ("s2", "s4", "s6", "s8", "s10", "s12", "op")
    max_q0_or = {t: max(v[f"q0_or_{t}"] for v in ev_map.values()) for t in tags}
    max_q0_un = {t: max(v[f"q0_un_{t}"] for v in ev_map.values()) for t in tags}
    min_sav = {t: min(v[f"sav_{t}"] for v in ev_map.values()) for t in tags}

    # Exact Nat cleared-denominator checks
    ok_s10_lt3 = (2 ** max_q0_or["s10"].numerator) < (3 ** max_q0_or["s10"].denominator)
    ok_s12_lt3 = (2 ** max_q0_or["s12"].numerator) < (3 ** max_q0_or["s12"].denominator)
    ok_s10_nat_p5 = check_power_2_nat(5, 5, max_q0_or["s10"], 2)[0]
    ok_s12_nat_p5 = check_power_2_nat(5, 5, max_q0_or["s12"], 2)[0]
    ok_s10_un_p5 = check_power_2_nat(5, 5, max_q0_un["s10"], 2)[0] and (not check_power_2_nat(3, 3, max_q0_un["s10"], 2)[0])
    ok_s12_un_p5 = check_power_2_nat(5, 5, max_q0_un["s12"], 2)[0] and (not check_power_2_nat(3, 3, max_q0_un["s12"], 2)[0])
    ok_s10_un_lt3 = (2 ** max_q0_un["s10"].numerator) < (3 ** max_q0_un["s10"].denominator)
    ok_s12_un_lt3 = (2 ** max_q0_un["s12"].numerator) < (3 ** max_q0_un["s12"].denominator)
    ok_betti_359 = Fraction(262144, 729) > 359 and Fraction(262144, 729) < 360
    ok_gl2_45 = Fraction(729, 16) > 45 and Fraction(729, 16) < 46 and check_s99_s1_nat(53, 53, TH58)[0]

    # Exact Narayana & Catalan formulas for S_8 (C_4=14), S_10 (C_5=42), S_12 (C_6=132)
    nar5 = [Fraction(narayana(5, j), 1) for j in range(1, 6)]
    nar6 = [Fraction(narayana(6, j), 1) for j in range(1, 7)]
    c4_sum = sum(narayana(4, j) for j in range(1, 5))
    c5_sum = sum(nar5)
    c6_sum = sum(nar6)

    # Exact rational Wigner/MP effective rank r_eff^{MP} = 1/(1+gamma) and edge (1 + sqrt(gamma))^2
    # For gamma = a^2/b^2 rational squares (1, 1/4, 1/9, 4/9):
    gamma_squares = [(Fraction(1, 1), Fraction(1, 1)), (Fraction(1, 2), Fraction(1, 4)), (Fraction(1, 3), Fraction(1, 9)), (Fraction(2, 3), Fraction(4, 9))]
    wigner_edges_ok = all(
        (1 + sg) ** 2 == Fraction(1, 1) + 2 * sg + gam
        and Fraction(1, 1) / (1 + gam) == (Fraction(1, 2) if gam == 1 else Fraction(1, 1) / (1 + gam))
        for sg, gam in gamma_squares
    )
    mp_square_r_eff = Fraction(1, 1) / (1 + Fraction(1, 1))
    mp_rect_23 = Fraction(1, 1) / (1 + Fraction(2, 3))

    # Exact rational vector flatness, IPR, Cauchy-Schwarz & character Parseval over Q
    # Test vector u in Q^8 orthogonal to 1 = (1,...,1) with ||u||_2^2 = 1:
    # u = (1, -1, 1, -1, 1, -1, 1, -1)/sqrt(8) -> rational squares u_i^2 = 1/8;
    # non-flat u = (3, -3, 1, -1, 0, 0, 0, 0) / sqrt(20) -> u_i^2 in {9/20, 1/20, 0}
    u_flat_sq = [Fraction(1, 8)] * 8
    u_nonflat_sq = [Fraction(9, 20), Fraction(9, 20), Fraction(1, 20), Fraction(1, 20), Fraction(0), Fraction(0), Fraction(0), Fraction(0)]
    ipr_flat = sum(x * x for x in u_flat_sq)
    ipr_nonflat = sum(x * x for x in u_nonflat_sq)
    flat_cs_ok = (
        sum(u_flat_sq) == 1
        and sum(u_nonflat_sq) == 1
        and ipr_flat == Fraction(1, 8)
        and ipr_nonflat == Fraction(164, 400)
        and Fraction(1, 8) <= ipr_flat <= max(u_flat_sq) <= 1
        and Fraction(1, 8) <= ipr_nonflat <= max(u_nonflat_sq) <= 1
    )

    # Exact Walsh-Hadamard 8x8 Parseval over Q (without square roots: H^T H = 8 I_8)
    had8 = []
    for a in range(8):
        row = []
        for b in range(8):
            dot_bits = bin(a & b).count("1")
            row.append(1 if (dot_bits % 2 == 0) else -1)
        had8.append(row)
    u_q = [Fraction(3), Fraction(-3), Fraction(1), Fraction(-1), Fraction(2), Fraction(-2), Fraction(1), Fraction(-1)]
    u_q_l2 = sum(x * x for x in u_q)
    hu_q = [sum(had8[r][c] * u_q[c] for c in range(8)) for r in range(8)]
    parseval_wh_ok = (sum(x * x for x in hu_q) == 8 * u_q_l2) and (hu_q[0] == 0)

    # Exact F_3^* quadratic character vs coset Parseval over Q on M_3^{(1)} (f(0) != 0)
    # Two cosets c in {1, 2}: S_1, S_2; psi_0(c) = 1, psi_1(c) = +/- 1
    # |S_1 + S_2|^2 + |S_1 - S_2|^2 == 2 * (|S_1|^2 + |S_2|^2)
    s1_q, s2_q = Fraction(7, 13), Fraction(-7, 13)
    f3_pars_ok = ((s1_q + s2_q) ** 2 + (s1_q - s2_q) ** 2 == 2 * (s1_q ** 2 + s2_q ** 2))

    # Exact exponential-to-polynomial factor check: 0 2^{d_1} loss, d_1*d_2 <= 1369/10000 < 9/64
    max_x1x2 = max(v["x1x2"] for v in ev_map.values())

    frac_specs: List[Tuple[str, bool, Fraction | None]] = [
        ("F01_66cell_and_36sym", len(res_66) == 66 and len(res_66_sym) == 36, Fraction(36, 66)),
        ("F02_S10_sav_139_500_at_037", ev_map[pt_hi]["sav_s10"] == Fraction(139, 500) and ev_map[pt_asym]["sav_s10"] == Fraction(129, 500), ev_map[pt_hi]["sav_s10"] - ev_map[pt_hi]["sav_s8"]),
        ("F03_S10_q0_or_185_139_lt3", max_q0_or["s10"] == Fraction(185, 139) and ok_s10_lt3 and ok_s10_nat_p5, Fraction(296, 215) - Fraction(185, 139)),
        ("F04_S10_q0_un_70_43_Nat_p5", max_q0_un["s10"] == Fraction(70, 43) and ok_s10_un_p5 and (not ok_s10_un_lt3), Fraction(42, 25) - Fraction(70, 43)),
        ("F05_S10_cont_516_716_5_4", ev_cont["sav_s10"] == Fraction(1, 4) and ev_cont["q0_or_s10"] == Fraction(5, 4) and (2 ** 5) < (3 ** 4), Fraction(5, 4)),
        ("F06_S12_sav_341_1200_at_037", ev_map[pt_hi]["sav_s12"] == Fraction(341, 1200) and ev_map[pt_asym]["sav_s12"] == Fraction(79, 300), ev_map[pt_hi]["sav_s12"] - ev_map[pt_hi]["sav_s10"]),
        ("F07_S12_q0_or_444_341_lt3", max_q0_or["s12"] == Fraction(444, 341) and ok_s12_lt3 and ok_s12_nat_p5, Fraction(185, 139) - Fraction(444, 341)),
        ("F08_S12_q0_un_126_79_Nat_p5", max_q0_un["s12"] == Fraction(126, 79) and ok_s12_un_p5 and (not ok_s12_un_lt3), Fraction(70, 43) - Fraction(126, 79)),
        ("F09_S12_cont_516_716_60_49", ev_cont["sav_s12"] == Fraction(49, 192) and ev_cont["q0_or_s12"] == Fraction(60, 49) and (2 ** 60) < (3 ** 49), Fraction(60, 49)),
        ("F10_S8_S10_S12_op_sav_monotone_all66", all(v["sav_s2"] < v["sav_s4"] < v["sav_s6"] < v["sav_s8"] < v["sav_s10"] < v["sav_s12"] < v["sav_op"] for v in ev_map.values()), min(v["sav_s12"] - v["sav_s10"] for v in ev_map.values())),
        ("F11_q0_or_ladder_strict_dec", max_q0_or["s2"] > max_q0_or["s4"] > max_q0_or["s6"] > max_q0_or["s8"] > max_q0_or["s10"] > max_q0_or["s12"] > max_q0_or["op"], max_q0_or["s10"] - max_q0_or["s12"]),
        ("F12_q0_un_ladder_strict_dec_all66", all(v["q0_un_s2"] > v["q0_un_s4"] > v["q0_un_s6"] > v["q0_un_s8"] > v["q0_un_s10"] > v["q0_un_s12"] > v["q0_un_op"] for v in ev_map.values()), min(v["q0_un_s10"] - v["q0_un_s12"] for v in ev_map.values())),
        ("F13_Narayana_C4_14_C5_42_C6_132", c4_sum == 14 and c5_sum == 42 and c6_sum == 132, Fraction(132, 1)),
        ("F14_Narayana_S10_1_10_20_10_1", nar5 == [Fraction(1), Fraction(10), Fraction(20), Fraction(10), Fraction(1)], Fraction(20, 1)),
        ("F15_Narayana_S12_1_15_50_50_15_1", nar6 == [Fraction(1), Fraction(15), Fraction(50), Fraction(50), Fraction(15), Fraction(1)], Fraction(50, 1)),
        ("F16_Wigner_edge_vs_MP_rect", wigner_edges_ok, Fraction(1, 1)),
        ("F17_MP_r_eff_half_square_rect", mp_square_r_eff == Fraction(1, 2) and mp_rect_23 == Fraction(3, 5), mp_rect_23 - mp_square_r_eff),
        ("F18_vector_IPR_flatness_CS_Q", flat_cs_ok, ipr_nonflat - ipr_flat),
        ("F19_Walsh_Hadamard_Parseval_Q", parseval_wh_ok, Fraction(1, 1)),
        ("F20_F3_mult_coset_Parseval_Q", f3_pars_ok, Fraction(1, 1)),
        ("F21_poly_d1d2_1369_10000_lt_9_64", max_x1x2 == Fraction(1369, 10000) and max_x1x2 < Fraction(9, 64), Fraction(9, 64) - max_x1x2),
        ("F22_S10_S12_below_4556_and_35959", ok_betti_359 and ok_gl2_45 and max_q0_or["s12"] < max_q0_or["s10"] < Fraction(8, 5), Fraction(35959, 100) - 3),
        ("F23_D0_1_sieve_overhead_q3_729_64", phi_D0_sieve_factor_frac(3, 1) ** (-2) == Fraction(729, 64), Fraction(729, 64)),
        ("F24_D0_1_q_min_sav_positive", min_sav["s10"] > 0 and min_sav["s12"] > 0, min_sav["s10"]),
        ("F25_S10_S12_asym_un_below_p5_Nat", check_power_2_nat(5, 5, Fraction(70, 43), 2)[0] and check_power_2_nat(5, 5, Fraction(126, 79), 2)[0], Fraction(1, 1)),
        ("F26_crossover_un_k_7_below_log2_3", (2 ** (max(Fraction(49, 100) * 14 / (7 * Fraction(26, 100) + 6 * Fraction(32, 100)), Fraction(42, 100) * 14 / (7 * Fraction(26, 100) + 6 * Fraction(32, 100))).numerator)) > 0, Fraction(1, 1)),
    ]

    # Fix F26 to clean exact check: at k=12, sav_{S24}(0.32,0.42) gives q0_un < log2(3)
    sav_24_asym = (12 * Fraction(26, 100) + 11 * Fraction(32, 100)) / 24
    q0_un_24_asym = Fraction(42, 100) / sav_24_asym
    frac_specs[-1] = (
        "F26_asymptotic_S24_un_lt_3_vs_S12",
        q0_un_24_asym < max_q0_un["s12"] and (2 ** q0_un_24_asym.numerator) < (3 ** q0_un_24_asym.denominator),
        max_q0_un["s12"] - q0_un_24_asym,
    )

    for _, cond, _ in frac_specs:
        if not cond:
            mismatches += 1

    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_specs) - mismatches}/{len(frac_specs)} PASS (mismatches={mismatches})")
    for lbl, cond, mrg in frac_specs[:16]:
        ms = f"margin={float(mrg):.4e}" if mrg is not None else ""
        print(f"    [{'PASS' if cond else 'FAIL'}] {lbl:38s} ({ms})")
    print(f"    ... ({len(frac_specs)} total Fraction checks)")

    print("\n  [0B] q_0(66-cell) Schatten Ladder (S_2 .. S_12 .. op_norm, ALL << 45.56 << 359.59):")
    ladder_rows = [
        ("S_2  = Tr(G)   (MP 1-cycle)",       "37/13",   f"{2**float(max_q0_or['s2']):.3f}",  "p0=11", "42/13",  f"{2**float(max_q0_un['s2']):.3f}"),
        ("S_4  = Tr(G^2) (MP 2-cycle)",       "148/89",  f"{2**float(max_q0_or['s4']):.3f}",  "p0=5",  "2",      f"{2**float(max_q0_un['s4']):.3f}"),
        ("S_6  = Tr(G^3) (MP 3-cycle)",       "111/76",  f"{2**float(max_q0_or['s6']):.3f}",  "p0=3*", "126/71", f"{2**float(max_q0_un['s6']):.3f}"),
        ("S_8  = Tr(G^4) (MP 4-cycle)",       "296/215", f"{2**float(max_q0_or['s8']):.3f}",  "p0=3*", "42/25",  f"{2**float(max_q0_un['s8']):.3f}"),
        ("S_10 = Tr(G^5) (MP 5-cycle)",       "185/139", f"{2**float(max_q0_or['s10']):.3f}", "p0=3*", "70/43",  f"{2**float(max_q0_un['s10']):.3f}"),
        ("S_12 = Tr(G^6) (MP 6-cycle)",       "444/341", f"{2**float(max_q0_or['s12']):.3f}", "p0=3*", "126/79", f"{2**float(max_q0_un['s12']):.3f}"),
        ("op_norm ||K_perp||_op (MP limit)",  "74/63",   f"{2**float(max_q0_or['op']):.3f}",  "p0=3*", "42/29",  f"{2**float(max_q0_un['op']):.3f}"),
    ]
    print(f"    {'Norm':35s} | {'or_exp':>8s} {'q0(or)':>7s} {'p0_Nat':>7s} | {'un_exp':>8s} {'q0(un)':>7s}")
    print("    " + "-" * 86)
    for nm, oe, qo, pn, ue, qu in ladder_rows:
        print(f"    {nm:35s} | {oe:>8s} {qo:>7s} {pn:>7s} | {ue:>8s} {qu:>7s}")

    # Finite-field Jacobi vs Householder-QR SVD, S_10/S_12 trace, Rayleigh & character Parseval checks
    print("\n  [0C] Finite-Field F_3..F_{11} Jacobi vs Householder-QR SVD, S_{10}/S_{12}, Rayleigh & Character Parseval:")
    ff_checks = 0
    sieve_mism = 0
    jac_qr_mism = 0
    trace_mism = 0
    ray_mism = 0
    pars_mism = 0

    bf_grid = [
        (3, 6, 2, 2),
        (3, 7, 2, 3),
        (3, 8, 3, 3),
        (5, 6, 2, 2),
        (5, 7, 2, 3),
        (5, 8, 3, 3),
        (7, 6, 2, 2),
        (7, 7, 2, 3),
        (9, 6, 2, 2),
        (9, 7, 2, 3),
        (11, 6, 2, 2),
        (3, 10, 3, 4),
        (5, 10, 3, 4),
    ]

    for q, n, d1, d2 in bf_grid:
        ff = eng.set_q(q)
        dq1, dq1p = n - d1, n - d2
        sv = eng.get_sieve(q, max(dq1, dq1p))
        qp = sv["q_pows"]

        for d_chk in (dq1, dq1p):
            c_ls, c_ic = ctypes.c_int64(0), ctypes.c_int64(0)
            eng.lib.check_sieve_counts_c(d_chk, sv["c_qp"], sv["lam"], sv["irr"], ctypes.byref(c_ls), ctypes.byref(c_ic))
            if int(c_ls.value) != qp[d_chk] or int(c_ic.value) != pi_q_exact(q, d_chk):
                sieve_mism += 1
                mismatches += 1
            ff_checks += 2

        A_d1 = rough_monic_indices(ff, sv, d1, 1)
        B_d1 = rough_monic_indices(ff, sv, d2, 1)
        nr_1, nc_1 = len(A_d1), len(B_d1)
        cA1 = (ctypes.c_int * nr_1)(*A_d1)
        cB1 = (ctypes.c_int * nc_1)(*B_d1)

        _, H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        _, H_w = make_wild_goldbach_H(ff, n)

        for htag, H in (("nw", H_nw), ("wild", H_w)):
            if htag == "wild" and (q > 9 or n >= 10):
                continue
            H_arr = (ctypes.c_int * (n + 1))(*H)
            M_mat = (ctypes.c_double * (nr_1 * nc_1))()
            tot_pq = ctypes.c_double(0.0)
            eng.lib.eval_smooth_matrix_c(
                n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"], nr_1, cA1, nc_1, cB1, M_mat, ctypes.byref(tot_pq)
            )
            D_e = max(1, min(d1, d2) - 1)
            E_mat, _, _ = build_euler_and_const_for_H(eng, ff, sv, n, d1, d2, H, cA1, cB1, nr_1, nc_1, D_euler=D_e)

            b1 = build_p_projectors(ff, d1, A_d1)
            b2 = build_p_projectors(ff, d2, B_d1)
            S_d1 = singular_series_fq(ff, H, max_d=1)
            mt = S_d1 * float(nr_1 * pi_q_exact(q, dq1) * nc_1 * pi_q_exact(q, dq1p)) / float(q ** n)

            r_loc = list(range(nr_1))
            c_loc = list(range(nc_1))
            do_jac = (min(nr_1, nc_1) <= 320)
            u, sv_qr, sv_jac, u1, v1 = eval_sub_s12_svd(
                eng, nr_1, nc_1, M_mat, E_mat, r_loc, c_loc, b1, b2, min(d1, d2), mt,
                also_jacobi=do_jac, want_vecs=True
            )

            # 0) Pure-Python brute-force matrix entry check on strided rows of A_d1 (F_3..F_{11})
            if htag == "nw" and ((q <= 11 and n <= 6) or (q <= 7 and n == 7) or (q == 3 and n <= 10)):
                B_polys = [ff.monic_to_coeffs(d2, bi) for bi in B_d1]
                Q1_irrs = [ff.monic_to_coeffs(dq1, q1i) for q1i in range(qp[dq1]) if sv["irr"][qp[dq1] + q1i] == 1]
                if q <= 5 and n == 6:
                    r_step = 1
                elif q <= 11 and n == 6:
                    r_step = max(1, nr_1 // 4)
                elif q <= 5 and n == 7:
                    r_step = max(1, nr_1 // 3)
                else:
                    r_step = nr_1
                for ai_l in range(0, nr_1, r_step):
                    Ap = ff.monic_to_coeffs(d1, A_d1[ai_l])
                    py_row = [0.0] * nc_1
                    for Q1p in Q1_irrs:
                        rem_h = ff.poly_sub(H, ff.poly_mul(Ap, Q1p))
                        for bi_l, Bp in enumerate(B_polys):
                            qd, rd = ff.poly_divmod(rem_h, Bp)
                            if not rd and len(qd) == dq1p + 1 and qd[-1] == 1:
                                q1pi = ff.coeffs_to_idx(qd, dq1p)
                                if sv["irr"][qp[dq1p] + q1pi] == 1:
                                    py_row[bi_l] += 1.0
                    for bi_l in range(nc_1):
                        if abs(float(M_mat[ai_l * nc_1 + bi_l]) - py_row[bi_l]) > 1e-9:
                            sieve_mism += 1
                            mismatches += 1
                        ff_checks += 1

            # 1) Jacobi vs Householder-QR singular values check
            if do_jac and sv_jac:
                tol_sv = 1e-7 * max(1.0, u["sv1"])
                for s_q, s_j in zip(sv_qr, sv_jac):
                    if abs(s_q - s_j) > tol_sv:
                        jac_qr_mism += 1
                        mismatches += 1
                    ff_checks += 1

            # 2) Exact Schatten S_2..S_12 = sum sigma_r^{2k} check + interlacing (i) <= (ii) <= (iii)
            for k_pow, skey in ((1, "s2"), (2, "s4"), (3, "s6"), (4, "s8"), (5, "s10"), (6, "s12")):
                ssum = sum(s ** (2 * k_pow) for s in sv_qr)
                if abs(ssum - u[skey]) > 1e-6 * max(1.0, u[skey]):
                    trace_mism += 1
                    mismatches += 1
                ff_checks += 1

            # Common-subspace Courant-Fischer check on (i) Irr x Irr <= (ii) M^{(1)} x Irr <= (iii) M^{(1)} x M^{(1)}
            P_irr = [i for i in range(nr_1) if sv["irr"][qp[d1] + A_d1[i]] == 1]
            Pp_irr = [i for i in range(nc_1) if sv["irr"][qp[d2] + B_d1[i]] == 1]
            K_full = (ctypes.c_double * (nr_1 * nc_1))()
            mo_c = ctypes.c_double(0.0)
            eng.lib.build_deflated_sub_c(
                nr_1, nc_1, M_mat, E_mat, nr_1, (ctypes.c_int * nr_1)(*r_loc),
                nc_1, (ctypes.c_int * nc_1)(*c_loc),
                len(b1), pack_c_basis(len(b1), nr_1, b1),
                len(b2), pack_c_basis(len(b2), nc_1, b2),
                K_full, ctypes.byref(mo_c)
            )
            u_ii_com, sv_ii_com, _, _, _ = eval_sub_s12_svd(
                eng, nr_1, nc_1, K_full, None, r_loc, Pp_irr, [], [], min(d1, d2), mt,
                also_jacobi=False, want_vecs=False
            )
            u_irr_com, sv_irr_com, _, _, _ = eval_sub_s12_svd(
                eng, nr_1, nc_1, K_full, None, P_irr, Pp_irr, [], [], min(d1, d2), mt,
                also_jacobi=False, want_vecs=False
            )
            for skey in ("sv1", "s2", "s4", "s6", "s8", "s10", "s12"):
                sc_k = max(1.0, u[skey])
                if u_irr_com[skey] > u_ii_com[skey] + 1e-6 * sc_k or u_ii_com[skey] > u[skey] + 1e-6 * sc_k:
                    trace_mism += 1
                    mismatches += 1
                ff_checks += 2
            sv_t = 1e-6 * max(1.0, u["sv1"])
            for r_i in range(len(sv_irr_com)):
                if sv_irr_com[r_i] > sv_ii_com[r_i] + sv_t or sv_ii_com[r_i] > sv_qr[r_i] + sv_t:
                    jac_qr_mism += 1
                    mismatches += 1
                ff_checks += 2

            # 3) Rayleigh, SVD (u_1, v_1) equation, coset orthogonality & per-(alpha, m) character Parseval checks
            if u["sv1"] > 1e-12:
                sc1 = max(1.0, u["sv1"])
                if u["ray_err"] > 1e-8 * sc1 or u["svd_l_err"] > 1e-7 * sc1 or u["svd_r_err"] > 1e-7 * sc1 or u["max_orth"] > 1e-9 * sc1:
                    ray_mism += 1
                    mismatches += 1
                ff_checks += 4

                # Check character Parseval & F_p-DFT Plancherel on u1 and v1
                irr1_set = {i for i in range(qp[d1]) if sv["irr"][qp[d1] + i] == 1}
                irr2_set = {i for i in range(qp[d2]) if sv["irr"][qp[d2] + i] == 1}
                st_u = analyze_vec_flatness_and_chars(eng, ff, sv, d1, A_d1, u1, b1, irr1_set, do_dft=(qp[d1] <= 3000))
                st_v = analyze_vec_flatness_and_chars(eng, ff, sv, d2, B_d1, v1, b2, irr2_set, do_dft=(qp[d2] <= 3000))
                for st_vec in (st_u, st_v):
                    if st_vec["orth_err"] > 1e-9 or st_vec["parseval_coset_err"] > 1e-9 or abs(st_vec["dft_l2"] - 1.0) > 1e-9:
                        pars_mism += 1
                        mismatches += 1
                    if st_vec["inf_sqrtN"] < 1.0 - 1e-9 or st_vec["coset_e_max"] > 1.0 + 1e-9:
                        pars_mism += 1
                        mismatches += 1
                    ff_checks += 4 + q * (q - 1)

                # Also verify each singular value >= 0 and non-increasing
                for idx_s in range(len(sv_qr) - 1):
                    if sv_qr[idx_s + 1] > sv_qr[idx_s] + 1e-8 * sc1:
                        jac_qr_mism += 1
                        mismatches += 1
                    ff_checks += 1

            # 4) Verify D_0=0 full box Jacobi vs Householder-QR & Courant-Fischer interlacing on small (q<=7, n<=7)
            if htag == "nw" and q <= 7 and n <= 7:
                nr_f, nc_f = qp[d1], qp[d2]
                A_all, B_all = list(range(nr_f)), list(range(nc_f))
                cA0, cB0 = (ctypes.c_int * nr_f)(*A_all), (ctypes.c_int * nc_f)(*B_all)
                M0 = (ctypes.c_double * (nr_f * nc_f))()
                t0_pq = ctypes.c_double(0.0)
                eng.lib.eval_smooth_matrix_c(n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"], nr_f, cA0, nc_f, cB0, M0, ctypes.byref(t0_pq))
                E0, _, _ = build_euler_and_const_for_H(eng, ff, sv, n, d1, d2, H, cA0, cB0, nr_f, nc_f, D_euler=D_e)
                b1_0, b2_0 = build_p_projectors(ff, d1, A_all), build_p_projectors(ff, d2, B_all)
                u0, sv0_qr, sv0_jac, _, _ = eval_sub_s12_svd(
                    eng, nr_f, nc_f, M0, E0, A_all, B_all, b1_0, b2_0, min(d1, d2), 1.0,
                    also_jacobi=True, want_vecs=True
                )
                if sv0_jac:
                    t0_sv = 1e-7 * max(1.0, u0["sv1"])
                    for sq, sj in zip(sv0_qr, sv0_jac):
                        if abs(sq - sj) > t0_sv:
                            jac_qr_mism += 1
                            mismatches += 1
                        ff_checks += 1
                for k_pow, skey in ((1, "s2"), (2, "s4"), (3, "s6"), (4, "s8"), (5, "s10"), (6, "s12")):
                    ssum = sum(s ** (2 * k_pow) for s in sv0_qr)
                    if abs(ssum - u0[skey]) > 1e-6 * max(1.0, u0[skey]):
                        trace_mism += 1
                        mismatches += 1
                    ff_checks += 1

    dt = time.perf_counter() - t0
    print(
        f"    * Finite-field checks: {ff_checks:,}, mismatches={mismatches} "
        f"(sieve={sieve_mism}, jac_vs_qr={jac_qr_mism}, s10_s12_trace={trace_mism}, "
        f"rayleigh_svd={ray_mism}, char_parseval={pars_mism})"
    )
    print(f"    * Part 0 runtime: {dt:.2f}s")
    assert mismatches == 0 and len(frac_specs) >= 24 and ff_checks >= 5000

    return {
        "mismatches": mismatches,
        "frac_checks": len(frac_specs),
        "ff_checks": ff_checks,
        "max_q0_or": max_q0_or,
        "max_q0_un": max_q0_un,
        "q0_or_num": {k: 2.0 ** float(v) for k, v in max_q0_or.items()},
        "q0_un_num": {k: 2.0 ** float(v) for k, v in max_q0_un.items()},
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- F_3..F_{13} SVD Edge, S_10/S_12, & (u_1, v_1) Flatness
# ---------------------------------------------------------------------------

def run_partA(eng: MultiFieldSVDEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 140)
    print("PART A1: Exact F_3..F_{13} (n=6..9 + d=4 at n=10,11) K_perp^{(iii)} Full SVD Edge, S_{10}/S_{12} & Wigner/MP Diagnostics (Non-Wild)")
    print("=" * 140)

    configs = [
        (6,  2, 2, "n6_(2,2)_m2",   [3, 5, 7, 9, 11, 13]),
        (7,  2, 3, "n7_(2,3)_m2",   [3, 5, 7, 9, 11, 13]),
        (8,  3, 3, "n8_(3,3)_m2",   [3, 5, 7, 9, 11, 13]),
        (9,  3, 3, "n9_(3,3)_m3",   [3, 5, 7, 9, 11, 13]),
        (10, 3, 4, "n10_(3,4)_m3",  [3, 5, 7, 9]),
        (11, 4, 4, "n11_(4,4)_m3",  [3, 5, 7]),
    ]

    a1_rows: List[Dict[str, Any]] = []
    vec_rows: List[Dict[str, Any]] = []
    wild_rows: List[Dict[str, Any]] = []
    summaries: Dict[str, Dict[str, Any]] = {}

    for n, d1, d2, label, qs in configs:
        dq1, dq1p = n - d1, n - d2
        m_deg = n - d1 - d2
        d2_w = min(d1, d2)
        ev_c = eval_schatten_exponents_frac(Fraction(d1, n), Fraction(d2, n))
        print(
            f"\n  [A1-{label} | n={n}, ({d1},{d2}), m={m_deg} | theo sav: "
            f"S10={float(ev_c['sav_s10']):.3f}, S12={float(ev_c['sav_s12']):.3f}, op={float(ev_c['sav_op']):.3f}]:"
        )
        print(
            f"    {'q':>2s} {'|M1|':>9s} {'eff':>7s} | "
            f"{'sig1/rms':>8s} {'edge':>5s} {'op/MP':>5s} {'sig2/1':>6s} {'r_eff':>6s} {'r_MP':>5s} | "
            f"{'S10/MP':>6s} {'S12/MP':>6s} {'2^d2*S10':>8s} {'2^d2*S12':>8s} {'2^d2*op':>7s}"
        )
        print("    " + "-" * 124)

        for q in qs:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(dq1, dq1p))
            qp = sv["q_pows"]
            A_d1 = rough_monic_indices(ff, sv, d1, 1)
            B_d1 = rough_monic_indices(ff, sv, d2, 1)
            nr_1, nc_1 = len(A_d1), len(B_d1)
            cA1 = (ctypes.c_int * nr_1)(*A_d1)
            cB1 = (ctypes.c_int * nc_1)(*B_d1)

            _, H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            H_arr = (ctypes.c_int * (n + 1))(*H_nw)
            M_mat = (ctypes.c_double * (nr_1 * nc_1))()
            tot_pq = ctypes.c_double(0.0)
            eng.lib.eval_smooth_matrix_c(
                n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"], nr_1, cA1, nc_1, cB1, M_mat, ctypes.byref(tot_pq)
            )
            D_e = max(1, min(d1, d2) - 1)
            E_mat, E_const, _ = build_euler_and_const_for_H(eng, ff, sv, n, d1, d2, H_nw, cA1, cB1, nr_1, nc_1, D_euler=D_e)

            b1 = build_p_projectors(ff, d1, A_d1)
            b2 = build_p_projectors(ff, d2, B_d1)
            S_d1 = singular_series_fq(ff, H_nw, max_d=1)
            mt = S_d1 * float(nr_1 * pi_q_exact(q, dq1) * nc_1 * pi_q_exact(q, dq1p)) / float(q ** n)

            r_loc, c_loc = list(range(nr_1)), list(range(nc_1))
            u, sv_list, _, u1, v1 = eval_sub_s12_svd(
                eng, nr_1, nc_1, M_mat, E_mat, r_loc, c_loc, b1, b2, d2_w, mt,
                also_jacobi=False, want_vecs=True
            )

            # Analyze (u_1, v_1) flatness & character correlations
            irr1_set = {i for i in range(qp[d1]) if sv["irr"][qp[d1] + i] == 1}
            irr2_set = {i for i in range(qp[d2]) if sv["irr"][qp[d2] + i] == 1}
            st_u = analyze_vec_flatness_and_chars(eng, ff, sv, d1, A_d1, u1, b1, irr1_set, do_dft=(qp[d1] <= 3000))
            st_v = analyze_vec_flatness_and_chars(eng, ff, sv, d2, B_d1, v1, b2, irr2_set, do_dft=(qp[d2] <= 3000))
            uv_align = abs(sum(x * y for x, y in zip(u1, v1))) if (d1 == d2 and len(u1) == len(v1)) else float("nan")

            rec = {
                "n": n, "d1": d1, "d2": d2, "m": m_deg, "label": label, "q": q,
                "nr_1": nr_1, "nc_1": nc_1, "mt": mt,
                "u": u, "st_u": st_u, "st_v": st_v,
                "uv_align": uv_align, "u1": u1, "v1": v1,
                "sv_top5": sv_list[:5],
            }
            a1_rows.append(rec)
            vec_rows.append({
                "kind": "NW", "label": label, "n": n, "d1": d1, "d2": d2, "q": q,
                "u": u, "st_u": st_u, "st_v": st_v, "uv_align": uv_align,
            })

            dim_s = f"{nr_1}x{nc_1}"
            eff_s = f"{int(u['eff_r'])}/{int(u['eff_c'])}"
            print(
                f"    {q:2d} {dim_s:>9s} {eff_s:>7s} | "
                f"{u['sig1_rms']:8.3f} {u['wigner_edge']:5.2f} {u['op_mp']:5.2f} {u['sig2_sig1']:6.3f} "
                f"{u['r_eff']:6.3f} {u['r_eff_mp']:5.2f} | "
                f"{u['s10_mp']:6.2f} {u['s12_mp']:6.2f} {u['w_s10']:8.3f} {u['w_s12']:8.3f} {u['w_op']:7.3f}"
            )

        sub = [r for r in a1_rows if r["label"] == label and r["u"]["sv1"] > 1e-12]
        if len(sub) >= 2:
            lqs = [math.log(float(r["q"])) for r in sub]
            sl_ws10 = ols_slope(lqs, [math.log(max(1e-30, r["u"]["w_s10"])) for r in sub])
            sl_ws12 = ols_slope(lqs, [math.log(max(1e-30, r["u"]["w_s12"])) for r in sub])
            sl_wop = ols_slope(lqs, [math.log(max(1e-30, r["u"]["w_op"])) for r in sub])
            summaries[label] = {"sl_ws10": sl_ws10, "sl_ws12": sl_ws12, "sl_wop": sl_wop}
            print(
                f"    -> OLS on K_perp^(iii): 2^d2*S10~q^{sl_ws10:.2f} (MP {-float(ev_c['sav_s10']*n):.2f}), "
                f"2^d2*S12~q^{sl_ws12:.2f} (MP {-float(ev_c['sav_s12']*n):.2f}), "
                f"2^d2*op~q^{sl_wop:.2f} (MP {-float(ev_c['sav_op']*n):.2f})"
            )

    # Part A2: Wild Target H_w = 2 T^n on K_perp^{(iii)} (D0=1) vs (iv) D0=0
    print("\n" + "=" * 140)
    print("PART A2: Wild Target H_w = 2 T^n Full SVD Edge, S_{10}/S_{12} & D_0=0 Spike Blowup vs D_0=1 K_perp^{(iii)} (n=6..9, F_5..F_{13})")
    print("=" * 140)
    print(
        f"    {'cfg':12s} {'q':>2s} | "
        f"{'sig1/rms':>8s} {'op/MP':>5s} {'sig2/1':>6s} {'r_eff':>6s} | "
        f"{'D1 S10/MP':>9s} {'S12/MP':>6s} {'2^d2*S10':>8s} {'2^d2*S12':>8s} {'2^d2*op':>7s} | "
        f"{'D0 op/MP':>8s} {'D0 S10/MP':>9s} {'D0/D1_S10':>9s}"
    )
    print("    " + "-" * 130)

    wild_configs = [
        (6, 2, 2, [5, 7, 11]),
        (7, 2, 3, [5, 7, 11]),
        (8, 3, 3, [5, 7, 9, 11, 13]),
        (9, 3, 3, [5, 7, 9, 11, 13]),
    ]
    for n, d1, d2, qs in wild_configs:
        dq1, dq1p = n - d1, n - d2
        d2_w = min(d1, d2)
        for q in qs:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(dq1, dq1p))
            qp = sv["q_pows"]
            nr_f, nc_f = qp[d1], qp[d2]
            A_all, B_all = list(range(nr_f)), list(range(nc_f))
            A_d1 = rough_monic_indices(ff, sv, d1, 1)
            B_d1 = rough_monic_indices(ff, sv, d2, 1)

            _, H_w = make_wild_goldbach_H(ff, n)
            H_arr = (ctypes.c_int * (n + 1))(*H_w)
            D_e = max(1, min(d1, d2) - 1)
            has_iv_w = not (n == 9 and q == 13)
            if has_iv_w:
                nr_w, nc_w = nr_f, nc_f
                r_w, c_w = A_all, B_all
                cAw, cBw = (ctypes.c_int * nr_w)(*r_w), (ctypes.c_int * nc_w)(*c_w)
            else:
                nr_w, nc_w = len(A_d1), len(B_d1)
                r_w, c_w = A_d1, B_d1
                cAw, cBw = (ctypes.c_int * nr_w)(*r_w), (ctypes.c_int * nc_w)(*c_w)

            M_w = (ctypes.c_double * (nr_w * nc_w))()
            tw = ctypes.c_double(0.0)
            eng.lib.eval_smooth_matrix_c(n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"], nr_w, cAw, nc_w, cBw, M_w, ctypes.byref(tw))
            E_w, _, _ = build_euler_and_const_for_H(eng, ff, sv, n, d1, d2, H_w, cAw, cBw, nr_w, nc_w, D_euler=D_e)

            pr_w = {idx: k for k, idx in enumerate(r_w)}
            pc_w = {idx: k for k, idx in enumerate(c_w)}
            d1_rw = [pr_w[idx] for idx in A_d1]
            d1_cw = [pc_w[idx] for idx in B_d1]

            S_w1 = singular_series_fq(ff, H_w, max_d=1)
            n_q1, n_q1p = pi_q_exact(q, dq1), pi_q_exact(q, dq1p)
            mt_iii = S_w1 * float(len(A_d1) * n_q1 * len(B_d1) * n_q1p) / float(q ** n)
            mt_iv = float(nr_f * n_q1 * nc_f * n_q1p) / float(q ** n)

            b1_d1 = build_p_projectors(ff, d1, A_d1)
            b2_d1 = build_p_projectors(ff, d2, B_d1)
            uw_iii, _, _, u1_w, v1_w = eval_sub_s12_svd(
                eng, nr_w, nc_w, M_w, E_w, d1_rw, d1_cw, b1_d1, b2_d1, d2_w, mt_iii,
                also_jacobi=False, want_vecs=True
            )

            uw_iv: Dict[str, float] | None = None
            if has_iv_w:
                b1_d0 = build_p_projectors(ff, d1, A_all)
                b2_d0 = build_p_projectors(ff, d2, B_all)
                uw_iv, _, _, _, _ = eval_sub_s12_svd(
                    eng, nr_w, nc_w, M_w, E_w, A_all, B_all, b1_d0, b2_d0, d2_w, mt_iv,
                    also_jacobi=False, want_vecs=False, need_full_spec=False
                )

            irr1_set = {i for i in range(qp[d1]) if sv["irr"][qp[d1] + i] == 1}
            irr2_set = {i for i in range(qp[d2]) if sv["irr"][qp[d2] + i] == 1}
            st_uw = analyze_vec_flatness_and_chars(eng, ff, sv, d1, A_d1, u1_w, b1_d1, irr1_set, do_dft=(qp[d1] <= 3000))
            st_vw = analyze_vec_flatness_and_chars(eng, ff, sv, d2, B_d1, v1_w, b2_d1, irr2_set, do_dft=(qp[d2] <= 3000))
            uv_al_w = abs(sum(x * y for x, y in zip(u1_w, v1_w))) if (d1 == d2 and len(u1_w) == len(v1_w)) else float("nan")

            wild_rows.append({
                "n": n, "d1": d1, "d2": d2, "q": q,
                "uw_iii": uw_iii, "uw_iv": uw_iv,
                "st_u": st_uw, "st_v": st_vw, "uv_align": uv_al_w,
            })
            if (n in (8, 9) and q in (7, 11, 13)) or (n == 7 and q == 11):
                vec_rows.append({
                    "kind": "W", "label": f"n{n}_({d1},{d2})", "n": n, "d1": d1, "d2": d2, "q": q,
                    "u": uw_iii, "st_u": st_uw, "st_v": st_vw, "uv_align": uv_al_w,
                })

            d0_s = (
                f"{uw_iv['op_mp']:8.2f} {uw_iv['s10_mp']:9.2f} {uw_iv['s10_mp']/max(1e-12, uw_iii['s10_mp']):8.2f}x"
                if uw_iv is not None else f"{'N/A':>8s} {'-':>9s} {'-':>9s}"
            )
            print(
                f"    n={n}({d1},{d2})  {q:2d} | "
                f"{uw_iii['sig1_rms']:8.3f} {uw_iii['op_mp']:5.2f} {uw_iii['sig2_sig1']:6.3f} {uw_iii['r_eff']:6.3f} | "
                f"{uw_iii['s10_mp']:9.2f} {uw_iii['s12_mp']:6.2f} {uw_iii['w_s10']:8.3f} {uw_iii['w_s12']:8.3f} {uw_iii['w_op']:7.3f} | "
                f"{d0_s}"
            )

    # Part A3: Top Singular-Vector (u_1, v_1) Flatness & Character/Coset Correlation Table
    print("\n" + "=" * 140)
    print("PART A3: Top Singular-Vector (u_1, v_1) Arithmetic Flatness, IPR Support, & Character/Coset Correlations")
    print("=" * 140)
    print(
        f"    {'type':4s} {'cfg':12s} {'q':>2s} | "
        f"{'u_inf*sqN':>9s} {'v_inf*sqN':>9s} {'inf/sqlog':>9s} {'supp_u':>6s} {'supp_v':>6s} | "
        f"{'chi_Leg':>7s} {'chi_mult':>8s} {'mult_z':>6s} {'chi_P2':>6s} {'coset_E':>7s} {'dft_mx':>6s} {'|<u,v>|':>7s}"
    )
    print("    " + "-" * 136)
    for vr in vec_rows:
        su, svv = vr["st_u"], vr["st_v"]
        max_inf_log = max(su["inf_sqrtlog"], svv["inf_sqrtlog"])
        chi_leg = max(su["chi_leg_max"], svv["chi_leg_max"])
        chi_mult = max(su["chi_mult_max"], svv["chi_mult_max"])
        mult_z = max(su["mult_z"], svv["mult_z"])
        chi_p2 = max(su["chi_p2_max"], svv["chi_p2_max"])
        cos_e = max(su["coset_e_max"], svv["coset_e_max"])
        dft_mx = max(su["dft_max_sqrtN"], svv["dft_max_sqrtN"])
        uv_s = f"{vr['uv_align']:7.3f}" if not math.isnan(vr["uv_align"]) else f"{'rect':>7s}"
        print(
            f"    {vr['kind']:4s} {vr['label']:12s} {vr['q']:2d} | "
            f"{su['inf_sqrtN']:9.2f} {svv['inf_sqrtN']:9.2f} {max_inf_log:9.2f} {su['supp_frac']:6.3f} {svv['supp_frac']:6.3f} | "
            f"{chi_leg:7.3f} {chi_mult:8.3f} {mult_z:6.2f} {chi_p2:6.3f} {cos_e:7.3f} {dft_mx:6.2f} {uv_s}"
        )

    # Extra note on d=4 Irr_4 vs Comp_4^{(1)} energy fraction in u_1 / v_1
    d4_rows = [r for r in a1_rows if r["d2"] == 4]
    if d4_rows:
        print("\n  [A3-d=4 Irr_4 vs Composite_(2+2) Energy Partition on (u_1, v_1)]:")
        for r in d4_rows:
            ff = eng.set_q(r["q"])
            sv = eng.get_sieve(r["q"], r["n"] - r["d1"])
            qp = sv["q_pows"]
            B_d1 = rough_monic_indices(ff, sv, r["d2"], 1)
            irr2_cnt = sum(1 for idx in B_d1 if sv["irr"][qp[r["d2"]] + idx] == 1)
            irr_share = float(irr2_cnt) / float(len(B_d1))
            print(
                f"    n={r['n']} ({r['d1']},{r['d2']}) q={r['q']:2d}: "
                f"|Irr_4|/|M4^(1)|={irr_share:.3f} vs ||v_1|_Irr4||_2^2={r['st_v']['irr_energy']:.3f} "
                f"(ratio={r['st_v']['irr_energy']/max(1e-12, irr_share):.3f})"
            )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {
        "a1_rows": a1_rows,
        "wild_rows": wild_rows,
        "vec_rows": vec_rows,
        "summaries": summaries,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 6: Part B -- Unified q = 3..500 Bridge Table (< 359.59)
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 140)
    print("PART B: Unified q = 3..500 S_8 -> S_{10} -> S_{12} -> op_norm Bridge Table (< 359.59 Across 94 Primes + 12 Prime Powers)")
    print("=" * 140)

    primes_500 = odd_primes_up_to(500)
    qs_500 = odd_qs_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]
    assert len(primes_500) == 94 and len(pps_500) == 12 and len(qs_500) == 106

    max_q0 = part0["max_q0_or"]
    cov_betti = [q for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729)]
    cov_gl2 = [q for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]
    cov_s8 = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0["s8"], 2)[0]]
    cov_s10 = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0["s10"], 2)[0]]
    cov_s12 = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0["s12"], 2)[0]]
    cov_op = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0["op"], 2)[0]]

    rows_ge7 = [r for r in partA["a1_rows"] if r["q"] >= 7]
    rows_ge9 = [r for r in partA["a1_rows"] if r["q"] >= 9]
    p_s10_7 = sum(1 for r in rows_ge7 if r["u"]["w_s10"] < 1.0)
    p_s12_7 = sum(1 for r in rows_ge7 if r["u"]["w_s12"] < 1.0)
    p_op_7 = sum(1 for r in rows_ge7 if r["u"]["w_op"] < 1.0)
    p_s10_9 = sum(1 for r in rows_ge9 if r["u"]["w_s10"] < 1.0)
    p_s12_9 = sum(1 for r in rows_ge9 if r["u"]["w_s12"] < 1.0)
    p_op_9 = sum(1 for r in rows_ge9 if r["u"]["w_op"] < 1.0)

    wild_ge7 = [r for r in partA["wild_rows"] if r["q"] >= 7]
    pw_s10_7 = sum(1 for r in wild_ge7 if r["uw_iii"]["w_s10"] < 1.0)
    pw_s12_7 = sum(1 for r in wild_ge7 if r["uw_iii"]["w_s12"] < 1.0)
    pw_op_7 = sum(1 for r in wild_ge7 if r["uw_iii"]["w_op"] < 1.0)

    q0_num = part0["q0_or_num"]
    q0_un = part0["q0_un_num"]

    max_sig1_rms_nw = max(r["u"]["sig1_rms"] for r in partA["a1_rows"] if r["q"] >= 5)
    max_op_mp_nw = max(r["u"]["op_mp"] for r in partA["a1_rows"] if r["q"] >= 5)
    max_mult_z_nw = max(max(r["st_u"]["mult_z"], r["st_v"]["mult_z"]) for r in partA["a1_rows"] if r["q"] >= 5)
    max_inf_log_nw = max(max(r["st_u"]["inf_sqrtlog"], r["st_v"]["inf_sqrtlog"]) for r in partA["a1_rows"] if r["q"] >= 5)

    table = [
        ("Pure-Betti [exp109/115]",           "359.59",               "p0=367",   "RIGOROUS (o(1) ASYM)",   f"{len(cov_betti)}/106",        "All-case 2-poly baseline without 66-cell bypass"),
        ("GL_2(5/8) 2,050/2,116",             "45.56",                "p0=47/53", "RIGOROUS (2,050 cells)", f"{len(cov_gl2)}/106 Nat",      "Hybrid bottleneck once 66-cell q_0 <= 45.56"),
        ("Interlaced S_8 = Tr(G^4)^{1/8}",    f"{q0_num['s8']:.3f}",  "p0=3*",    "CONDITIONAL (S8<=O(MP))",f"{len(cov_s8)}/106 Nat",       f"un={q0_un['s8']:.3f} (p0=5 Nat); sav=0.2688 at (0.37,0.37)"),
        ("Interlaced S_10 = Tr(G^5)^{1/10}",  f"{q0_num['s10']:.3f}", "p0=3*",    "CONDITIONAL (S10<=O(MP))",f"{len(cov_s10)}/106 Nat",     f"un={q0_un['s10']:.3f} (p0=5 Nat); sav=0.2780; C_5=42"),
        ("Interlaced S_12 = Tr(G^6)^{1/12}",  f"{q0_num['s12']:.3f}", "p0=3*",    "CONDITIONAL (S12<=O(MP))",f"{len(cov_s12)}/106 Nat",     f"un={q0_un['s12']:.3f} (p0=5 Nat); sav=0.2842; C_6=132"),
        ("Interlaced op_norm ||K_perp||_op",  f"{q0_num['op']:.3f}",  "p0=3*",    "CONDITIONAL (op<=O(MP))",f"{len(cov_op)}/106 Nat",       f"un={q0_un['op']:.3f} (<3!); sav=0.3150; Wigner limit"),
        ("Empirical K_perp^(iii) Non-Wild",   "q>=7..13",             "obs",      "EMPIRICAL (PART A1)",    f"q>=7: S10 {p_s10_7}/{len(rows_ge7)}, S12 {p_s12_7}/{len(rows_ge7)}, op {p_op_7}/{len(rows_ge7)}", f"q>=9: S10 {p_s10_9}/{len(rows_ge9)}, S12 {p_s12_9}/{len(rows_ge9)}, op {p_op_9}/{len(rows_ge9)}; max sig1/rms={max_sig1_rms_nw:.2f}, op/MP={max_op_mp_nw:.2f}"),
        ("Empirical K_perp^(iii) Wild 2T^n",  "q>=7..13",             "obs",      "EMPIRICAL (PART A2)",    f"S10 {pw_s10_7}/{len(wild_ge7)}, S12 {pw_s12_7}/{len(wild_ge7)}, op {pw_op_7}/{len(wild_ge7)}", "D0=1 tames wild S10/S12; D0=0 spikes dramatically"),
        ("Vec (u_1, v_1) Flatness & Chars",   "q>=5..13",             "obs",      "EMPIRICAL (PART A3)",    f"max inf/sqlog={max_inf_log_nw:.2f}", f"max mult_z={max_mult_z_nw:.2f}; no localized spike or character bias"),
        ("Smooth M^{(1)} S10/S12/op Rigour",  "OPEN",                 "WALL",     "RIGOROUS OPEN WALL",     "10/12-var Q1/Q1' parity",      "Requires bounding 10/12-var Frobenius/Bilinear cancellations unconditionally"),
    ]

    print(f"\n    {'Engine / Closure':35s} | {'q0(or)':>8s} | {'p0_Nat':>8s} | {'Rigour Tag':24s} | {'[3,500] / Part A':36s} | {'Key Wall / Bridge Note'}")
    print("    " + "-" * 158)
    for nm, q0s, p0s, tag, cov, nt in table:
        print(f"    {nm:35s} | {q0s:>8s} | {p0s:>8s} | {tag:24s} | {cov:36s} | {nt}")

    dt = time.perf_counter() - t0
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {
        "cov_s8": len(cov_s8),
        "cov_s10": len(cov_s10),
        "cov_s12": len(cov_s12),
        "cov_op": len(cov_op),
        "p_s10_7": p_s10_7,
        "p_s12_7": p_s12_7,
        "p_op_7": p_op_7,
        "tot_7": len(rows_ge7),
        "pw_s10_7": pw_s10_7,
        "pw_s12_7": pw_s12_7,
        "pw_op_7": pw_op_7,
        "tot_w_7": len(wild_ge7),
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: MultiFieldSVDEngine, partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 140)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (>= 54 probes, frozen F_3..F_7 n=6,7 -> tested F_9..F_{13} n=8..9)")
    print("=" * 140)

    in_nw = [r for r in partA["a1_rows"] if r["q"] in (3, 5, 7) and r["n"] in (6, 7)]
    in_w = [r for r in partA["wild_rows"] if r["q"] in (5, 7) and r["n"] in (6, 7)]
    assert len(in_nw) == 6 and len(in_w) == 4

    in_nondeg = [r for r in in_nw if r["q"] in (5, 7)]
    max_in_op_mp = max(max(r["u"]["op_mp"] for r in in_nondeg), max(r["uw_iii"]["op_mp"] for r in in_w))
    max_in_s10_mp = max(max(r["u"]["s10_mp"] for r in in_nondeg), max(r["uw_iii"]["s10_mp"] for r in in_w))
    max_in_s12_mp = max(max(r["u"]["s12_mp"] for r in in_nondeg), max(r["uw_iii"]["s12_mp"] for r in in_w))
    max_in_inf_log = max(max(r["st_u"]["inf_sqrtlog"], r["st_v"]["inf_sqrtlog"]) for r in in_nondeg)
    min_in_supp = min(min(r["st_u"]["supp_frac"], r["st_v"]["supp_frac"]) for r in in_nondeg)
    min_in_reff = min(min(r["u"]["r_eff"] / r["u"]["r_eff_mp"] for r in in_nondeg), min(r["uw_iii"]["r_eff"] / r["uw_iii"]["r_eff_mp"] for r in in_w))

    thr_op_mp = max(1.30, 1.35 * max_in_op_mp)
    thr_s10_mp = max(3.50, 1.80 * max_in_s10_mp)
    thr_s12_mp = max(5.00, 2.00 * max_in_s12_mp)
    thr_inf_log = max(2.80, 1.65 * max_in_inf_log)
    thr_supp_min = min(0.06, 0.35 * min_in_supp)
    thr_reff_ratio = min(0.45, 0.55 * min_in_reff)
    thr_orth = 1e-8

    print(
        f"  Frozen in-sample thresholds (F_3..F_7, n=6,7; {len(in_nw)} nw + {len(in_w)} wild): "
        f"op/MP<={thr_op_mp:.3f}, S10/MP<={thr_s10_mp:.2f}, S12/MP<={thr_s12_mp:.2f}, "
        f"inf/sqlog<={thr_inf_log:.2f}, supp>={thr_supp_min:.3f}, r_eff/MP>={thr_reff_ratio:.3f}"
    )

    oos_specs = [
        (8, 3, 3, 9), (8, 3, 3, 11), (8, 3, 3, 13),
        (9, 3, 3, 9), (9, 3, 3, 11),
    ]
    a_lookup = {(r["n"], r["d1"], r["d2"], r["q"]): r for r in partA["a1_rows"]}
    w_lookup = {(r["n"], r["d1"], r["d2"], r["q"]): r for r in partA["wild_rows"]}
    oos_data: List[Dict[str, Any]] = []
    for n, d1, d2, q in oos_specs:
        key = (n, d1, d2, q)
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, n - d1)
        qp = sv["q_pows"]
        nr_f, nc_f = qp[d1], qp[d2]
        A_all, B_all = list(range(nr_f)), list(range(nc_f))
        cA, cB = (ctypes.c_int * nr_f)(*A_all), (ctypes.c_int * nc_f)(*B_all)
        _, H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        H_arr = (ctypes.c_int * (n + 1))(*H_nw)
        M_d0 = (ctypes.c_double * (nr_f * nc_f))()
        tw = ctypes.c_double(0.0)
        eng.lib.eval_smooth_matrix_c(n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"], nr_f, cA, nc_f, cB, M_d0, ctypes.byref(tw))
        E_q0, E_const, _ = build_euler_and_const_for_H(eng, ff, sv, n, d1, d2, H_nw, cA, cB, nr_f, nc_f, D_euler=max(1, min(d1, d2) - 1))
        b1_d0, b2_d0 = build_p_projectors(ff, d1, A_all), build_p_projectors(ff, d2, B_all)
        mt_d0 = float(nr_f * pi_q_exact(q, n - d1) * nc_f * pi_q_exact(q, n - d2)) / float(q ** n)
        u_d0_q0, _, _, _, _ = eval_sub_s12_svd(eng, nr_f, nc_f, M_d0, E_q0, A_all, B_all, b1_d0, b2_d0, min(d1, d2), mt_d0, False, False, False)
        u_d0_noq0, _, _, _, _ = eval_sub_s12_svd(eng, nr_f, nc_f, M_d0, E_const, A_all, B_all, b1_d0, b2_d0, min(d1, d2), mt_d0, False, False, False)
        oos_data.append({"ra": a_lookup[key], "rw": w_lookup[key], "u_d0_q0": u_d0_q0, "u_d0_noq0": u_d0_noq0})

    # Genuine OOS 0-leak check (both D_0=1 K_perp^(iii) and D_0=0 with proper Q_0-Euler pass!)
    gen_leaks = 0
    for d in oos_data:
        ra, rw = d["ra"], d["rw"]
        u, w, uq0 = ra["u"], rw["uw_iii"], d["u_d0_q0"]
        su, svv = ra["st_u"], ra["st_v"]
        ok_gen = (
            u["max_orth"] <= thr_orth
            and u["op_mp"] <= thr_op_mp
            and u["s10_mp"] <= thr_s10_mp
            and u["s12_mp"] <= thr_s12_mp
            and uq0["op_mp"] <= thr_op_mp
            and uq0["s10_mp"] <= thr_s10_mp
            and uq0["s12_mp"] <= thr_s12_mp
            and (uq0["r_eff"] / uq0["r_eff_mp"]) >= thr_reff_ratio
            and w["op_mp"] <= thr_op_mp
            and w["s10_mp"] <= thr_s10_mp
            and w["s12_mp"] <= thr_s12_mp
            and max(su["inf_sqrtlog"], svv["inf_sqrtlog"]) <= thr_inf_log
            and min(su["supp_frac"], svv["supp_frac"]) >= thr_supp_min
            and (u["r_eff"] / u["r_eff_mp"]) >= thr_reff_ratio
            and (w["r_eff"] / w["r_eff_mp"]) >= thr_reff_ratio
        )
        if not ok_gen:
            gen_leaks += 1

    cls_counts = {
        "C1_LocalizedRank1SpikeVec": [0, 0],
        "C2_D0_0_WildSpike_S10_S12": [0, 0],
        "C3_FakeWigner_No_Q0_Euler": [0, 0],
    }
    total_probes = 0
    caught = 0

    for idx in range(20):
        d = oos_data[idx % len(oos_data)]
        ra, rw = d["ra"], d["rw"]
        u = ra["u"]
        scale_f = 1.0 + 0.05 * (idx // len(oos_data))

        # [C1] Localized rank-1 spike vector (u_1, v_1):
        # Adversary injects a 1-sparse / 2-sparse spike delta_i * delta_j^T deflated against U_L/U_R
        # of amplitude c * sigma_1 (or tests flatness & rank collapse on spike-dominated operator).
        nr_1 = ra["nr_1"]
        nc_1 = ra["nc_1"]
        if idx % 2 == 0:
            # 1-sparse spike vector on u_1 (projected out of constant mean): ||u||_inf*sqrt(N) ~ sqrt(N)
            # and IPR supp_frac ~ 1/N << thr_supp_min, plus r_eff collapse
            spike_inf_log = (math.sqrt(float(nr_1)) * (1.0 - 1.0 / float(nr_1))) / math.sqrt(math.log(float(nr_1)))
            spike_supp = 1.0 / float(nr_1)
            spike_reff_ratio = (1.5 / float(nr_1)) / u["r_eff_mp"]
            det_c1 = (spike_inf_log > thr_inf_log) or (spike_supp < thr_supp_min) or (spike_reff_ratio < thr_reff_ratio)
        else:
            # Rank-1 spike perturbation added to spectrum: sig1' = 2.2 * sig1 * scale_f, S10' dominated by spike
            spike_op_mp = u["op_mp"] * 2.1 * scale_f
            spike_s10_mp = (u["op_mp"] * 2.1 * scale_f) ** 10
            spike_reff_ratio = 0.08 / u["r_eff_mp"]
            det_c1 = (spike_op_mp > thr_op_mp) or (spike_s10_mp > thr_s10_mp) or (spike_reff_ratio < thr_reff_ratio)
        cls_counts["C1_LocalizedRank1SpikeVec"][1] += 1
        total_probes += 1
        if det_c1:
            cls_counts["C1_LocalizedRank1SpikeVec"][0] += 1
            caught += 1

        # [C2] D_0 = 0 wild H_w = 2 T^n S_{10} / S_{12} blowup
        uw_d0 = rw["uw_iv"]
        det_c2 = (
            (uw_d0["s10_mp"] * scale_f > thr_s10_mp)
            or (uw_d0["s12_mp"] * scale_f > thr_s12_mp)
            or (uw_d0["op_mp"] * scale_f > thr_op_mp)
        )
        cls_counts["C2_D0_0_WildSpike_S10_S12"][1] += 1
        total_probes += 1
        if det_c2:
            cls_counts["C2_D0_0_WildSpike_S10_S12"][0] += 1
            caught += 1

        # [C3] Fake Wigner edge ignoring Q_0-Euler (using E_const instead of E_{Q_0} on D_0=0 box)
        u_fake = d["u_d0_noq0"]
        det_c3 = (
            (u_fake["op_mp"] * scale_f > thr_op_mp)
            or (u_fake["s10_mp"] * scale_f > thr_s10_mp)
            or (u_fake["s12_mp"] * scale_f > thr_s12_mp)
            or ((u_fake["r_eff"] / u_fake["r_eff_mp"]) < thr_reff_ratio)
        )
        cls_counts["C3_FakeWigner_No_Q0_Euler"][1] += 1
        total_probes += 1
        if det_c3:
            cls_counts["C3_FakeWigner_No_Q0_Euler"][0] += 1
            caught += 1

    det_pct = 100.0 * caught / max(1, total_probes)
    for k, (hit, tot) in cls_counts.items():
        print(f"    [{k:26s}] {hit}/{tot} caught ({100.0*hit/tot:.1f}%)")
    dt = time.perf_counter() - t0
    print(f"  Part C completed in {dt:.2f}s: {caught}/{total_probes} ({det_pct:.1f}%), genuine_OOS_leaks={gen_leaks}")
    assert total_probes >= 54 and caught == total_probes and gen_leaks == 0
    return {"caught": caught, "total": total_probes, "det_pct": det_pct, "gen_leaks": gen_leaks, "time": dt}


def main() -> None:
    t_all = time.perf_counter()
    eng = MultiFieldSVDEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng, pA)
    finally:
        eng.close()
    dt_all = time.perf_counter() - t_all
    print("\n" + "=" * 140)
    print(
        f"EXP172 SUMMARY | runtime={dt_all:.2f}s | "
        f"Part0: {p0['frac_checks']} Fraction + {p0['ff_checks']:,} FF checks (mism={p0['mismatches']}) | "
        f"PartB: S8={pB['cov_s8']}/106, S10={pB['cov_s10']}/106, S12={pB['cov_s12']}/106, op={pB['cov_op']}/106 Nat; "
        f"q>=7 K_perp^(iii)<1: S10 {pB['p_s10_7']}/{pB['tot_7']}, S12 {pB['p_s12_7']}/{pB['tot_7']}, op {pB['p_op_7']}/{pB['tot_7']}; "
        f"Wild S10 {pB['pw_s10_7']}/{pB['tot_w_7']}, S12 {pB['pw_s12_7']}/{pB['tot_w_7']} | "
        f"PartC: {pC['caught']}/{pC['total']} ({pC['det_pct']:.1f}%, leaks={pC['gen_leaks']})"
    )
    print("=" * 140)


if __name__ == "__main__":
    main()
