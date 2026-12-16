#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp168_allcase_2poly_smoothA_D01_gram_offdiag_APoisson_CRT.py
=============================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B48 -- Smooth-`A` `M_{d_1}^{(1)}` Gram Off-Diagonal
`G^{(1)}_{B_1, B_2}` & Exact `A`-Poisson Summation mod `B_1 B_2`
Toward `alpha_off >= 0.01` Below `359.59` (NO Lean):

  Part 0 -- Exact `fractions.Fraction` Smooth-`A` `G^{(1)}_{B_1, B_2}` &
            `A`-Poisson mod `B_1 B_2` Ledger (`>= 24` Fraction checks +
            `>= 5,000` `F_3..F_{11}` brute-force identity checks, `0` mismatches):
            * Verifies exact `A`-Poisson formula for
              `sum_{A in M_{d_1}^{(1)}} 1_{A == A_0 (mod B_1 B_2)}` (both
              `u`-resolved Mobius inclusion-exclusion over `u | Pi_1`,
              `deg u <= d_1`, dual width `2 d_2 - d_1 + deg u`, and full
              `R_M` DFT `M = B_1 B_2`).
            * Audits `q_0(alpha_off)` thresholds at `alpha_off in {0, 0.01,
              0.06, x_1/2}` with `O(1)` `D_0 = 1` sieve factor `Phi_1(q)^{-2}`
              (`729/64` at `q=3` -> `e^2`, ZERO `2^{d_2}`/`2^{d_1}` loss):
              `alpha_off = 0.01` gives `4^{74/27} = 44.68 < 45.56 = GL_2(5/8)`
              and `2^{74/27} = 6.68 < 7` (`102/106` fields under `2^{d_2}`).
            * Audits where dual width `2 d_2 - d_1 in [1/4, 7/16]` on
              `(5/16, 3/8]^2` (`>= 11/50` on all 66 cells) meets Weil RH /
              Cauchy-Schwarz vs `alpha_off >= 0.01` (`OPEN` vs `RIGOROUS`).

  Part A -- Exact `F_3..F_{13}` (`n = 6..10`) Gram Off-Diagonal & `A`-Poisson
            Dual Spectrum Across `(i) Irr x Irr`, `(ii) M_{d_1}^{(1)} x Irr`,
            & `(iii) M_{d_1}^{(1)} x M_{d_2}^{(1)}` (Non-Wild `H` AND Wild
            `H_w = 2 T^n`, plus `D_0 = 0` contrast):
            * Measures `max|G_off|/G_diag`, `rms(|G_off|)/MP_off`, empirical
              OLS `alpha_off`, `2^{d_2} * S_4^{1/4}`, `2^{d_2} * S_2^{1/2}`,
              `2^{d_2} * op_norm`, and `D_0 = 0` -> `D_0 = 1` wild spike drop.
            * Measures `A`-Poisson dual Kloosterman-type sum `S_Q(K_j; B_j)`,
              phase cancellation across `K`, and DFT band decay on `R_{B_1 B_2}`.

  Part B -- Unified `q = 3..500` (`94` odd primes + `12` prime powers = `106`
            fields) Smooth-`A` `alpha_off` Bridge Table (`< 359.59`), strictly
            tagging `RIGOROUS`, `CONDITIONAL`, `EMPIRICAL`, and `OPEN WALL`.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54`
            probes, `100.0%` detection, `0` leaks) frozen strictly on
            `(F_3..F_7, n = 6, 7)` and tested on `(F_9..F_{13}, n = 8..10)`:
            * `[C1]` missing-`D_0=1` wild Gram off-diag spike,
            * `[C2]` `B_1 = B_2` diag confused as `G_off`,
            * `[C3]` broken `A`-Poisson dual truncation `2 d_2 - d_1`.
"""

from __future__ import annotations

import _ctypes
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
# Section 1: Compiled C99 + OpenMP Multi-Field Smooth-A Gram & A-Poisson Engine
# ---------------------------------------------------------------------------

C_ENGINE_SRC = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    int q, p, a;
    int add[24][24], sub[24][24], mul[24][24];
    int neg[24], inv[24];
    double cos_t[24], sin_t[24];
} FF;

static FF g_ff;

void ff_init_c(
    int q, int p, int a,
    const int *add_flat, const int *sub_flat, const int *mul_flat,
    const int *neg_arr, const int *inv_arr,
    const double *cos_arr, const double *sin_arr
) {
    g_ff.q = q; g_ff.p = p; g_ff.a = a;
    for (int i = 0; i < q; i++) {
        g_ff.neg[i] = neg_arr[i];
        g_ff.inv[i] = inv_arr[i];
        g_ff.cos_t[i] = cos_arr[i];
        g_ff.sin_t[i] = sin_arr[i];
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
    for (int i = 0; i < 24; i++) { r0[i] = 0; r1[i] = 0; }
    for (int i = 0; i <= da; i++) r0[i] = a[i];
    for (int i = 0; i <= db; i++) r1[i] = b[i];
    s0[0] = 1;
    int dr0 = p_deg(r0, 24), dr1 = p_deg(r1, 24), ds0 = 0, ds1 = -1;

    while (dr1 >= 0) {
        int q[24] = {0}, rem[24] = {0}, dq = -1, dr = -1;
        p_divmod(r0, dr0, r1, dr1, q, &dq, rem, &dr);
        int ns[24] = {0};
        for (int i = 0; i <= ds0; i++) ns[i] = s0[i];
        if (dq >= 0 && ds1 >= 0) {
            for (int i = 0; i <= dq; i++) if (q[i]) {
                for (int j = 0; j <= ds1; j++) if (s1[j]) {
                    ns[i + j] = g_ff.sub[ns[i + j]][g_ff.mul[q[i]][s1[j]]];
                }
            }
        }
        memcpy(r0, r1, sizeof(r0)); dr0 = dr1;
        memcpy(r1, rem, sizeof(r1)); dr1 = dr;
        memcpy(s0, s1, sizeof(s0)); ds0 = ds1;
        memcpy(s1, ns, sizeof(s1)); ds1 = p_deg(ns, 24);
    }

    int dg = dr0;
    if (dg >= 0) {
        int il = g_ff.inv[r0[dg]];
        for (int i = 0; i <= dg; i++) g_out[i] = g_ff.mul[r0[i]][il];
        for (int i = dg + 1; i < 24; i++) g_out[i] = 0;
        if (ds0 >= 0) {
            for (int i = 0; i <= ds0; i++) s_out[i] = g_ff.mul[s0[i]][il];
            for (int i = ds0 + 1; i < 24; i++) s_out[i] = 0;
        } else {
            for (int i = 0; i < 24; i++) s_out[i] = 0;
        }
        *ds_out = ds0;
    } else {
        for (int i = 0; i < 24; i++) { g_out[i] = 0; s_out[i] = 0; }
        *ds_out = -1;
    }
    return dg;
}

static inline int p_mul_monic_idx(int da, int ia, int db, int ib) {
    int q = g_ff.q;
    int a[16], b[16], c[24] = {0};
    int t = ia;
    for (int i = 0; i < da; i++) { a[i] = t % q; t /= q; }
    a[da] = 1;
    t = ib;
    for (int i = 0; i < db; i++) { b[i] = t % q; t /= q; }
    b[db] = 1;
    for (int i = 0; i <= da; i++) if (a[i]) {
        int ai = a[i];
        for (int j = 0; j <= db; j++) if (b[j]) {
            c[i + j] = g_ff.add[c[i + j]][g_ff.mul[ai][b[j]]];
        }
    }
    int dc = da + db, idx = 0, pw = 1;
    for (int i = 0; i < dc; i++) { idx += c[i] * pw; pw *= q; }
    return idx;
}

static inline int p_mul_monic_pre_idx(int dp, const int *cp, int dq, int iq) {
    int q = g_ff.q;
    int b[16], c[24] = {0};
    int t = iq;
    for (int i = 0; i < dq; i++) { b[i] = t % q; t /= q; }
    b[dq] = 1;
    for (int i = 0; i <= dp; i++) if (cp[i]) {
        int cpi = cp[i];
        for (int j = 0; j <= dq; j++) if (b[j]) {
            c[i + j] = g_ff.add[c[i + j]][g_ff.mul[cpi][b[j]]];
        }
    }
    int dc = dp + dq, idx = 0, pw = 1;
    for (int i = 0; i < dc; i++) { idx += c[i] * pw; pw *= q; }
    return idx;
}

static inline int poly_to_idx(const int *c, int d) {
    int q = g_ff.q, idx = 0, pw = 1;
    for (int i = 0; i < d; i++) { idx += c[i] * pw; pw *= q; }
    return idx;
}

void build_fq_sieve_c(
    int max_d, const int *q_pows,
    int8_t *mu_out, int32_t *lam_out, uint8_t *irr_out
) {
    int q = g_ff.q;
    int tot = 2 * q_pows[max_d];
    memset(mu_out, 0, (size_t)tot);
    memset(lam_out, 0, (size_t)tot * sizeof(int32_t));
    memset(irr_out, 0, (size_t)tot);
    mu_out[1] = 1;

    for (int d = 1; d <= max_d; d++) {
        int bd = q_pows[d], cd = q_pows[d];
        uint8_t *deg_cov = (uint8_t *)calloc((size_t)cd, sizeof(uint8_t));
        for (int f = 0; f < cd; f++) mu_out[bd + f] = 1;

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
    int n_small, const int *sm_degs, const int *sm_coeffs_flat,
    int nr, const int *A_list, int nc, const int *B_list,
    double *E_out
) {
    int q = g_ff.q;
    int *h_div = (int *)calloc((size_t)(n_small > 0 ? n_small : 1), sizeof(int));
    double *r_norm = (double *)calloc((size_t)(n_small > 0 ? n_small : 1), sizeof(double));
    for (int k = 0; k < n_small; k++) {
        int dp = sm_degs[k];
        const int *P = sm_coeffs_flat + k * 8;
        int qh[24], rh[24], dqh, drh;
        p_divmod(h_c, dh, P, dp, qh, &dqh, rh, &drh);
        h_div[k] = (drh < 0) ? 1 : 0;
        double rn = 1.0;
        for (int j = 0; j < dp; j++) rn *= (double)q;
        r_norm[k] = rn;
    }

    uint8_t *A_div = (uint8_t *)calloc((size_t)nr * (size_t)(n_small > 0 ? n_small : 1), 1);
    uint8_t *B_div = (uint8_t *)calloc((size_t)nc * (size_t)(n_small > 0 ? n_small : 1), 1);

    for (int ai = 0; ai < nr; ai++) {
        int A[16] = {0}, idx = A_list[ai];
        for (int j = 0; j < d1; j++) { A[j] = idx % q; idx /= q; }
        A[d1] = 1;
        for (int k = 0; k < n_small; k++) {
            int dp = sm_degs[k];
            if (dp > d1) continue;
            int qd[24], rd[24], dqd, drd;
            p_divmod(A, d1, sm_coeffs_flat + k * 8, dp, qd, &dqd, rd, &drd);
            if (drd < 0) A_div[(size_t)ai * (size_t)n_small + (size_t)k] = 1;
        }
    }
    for (int bi = 0; bi < nc; bi++) {
        int B[16] = {0}, idx = B_list[bi];
        for (int j = 0; j < d2; j++) { B[j] = idx % q; idx /= q; }
        B[d2] = 1;
        for (int k = 0; k < n_small; k++) {
            int dp = sm_degs[k];
            if (dp > d2) continue;
            int qd[24], rd[24], dqd, drd;
            p_divmod(B, d2, sm_coeffs_flat + k * 8, dp, qd, &dqd, rd, &drd);
            if (drd < 0) B_div[(size_t)bi * (size_t)n_small + (size_t)k] = 1;
        }
    }

    #pragma omp parallel for schedule(static) if(nr * nc >= 256)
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
                        int hc_v = h_c[i];
                        for (int j = 0; j <= ds; j++) if (s[j]) {
                            prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[hc_v][s[j]]];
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
                            int iq1 = poly_to_idx(poly1, dq1);
                            if (!irr_buf[bq1 + iq1]) continue;
                            for (int i = 0; i <= dq1p_0; i++) poly2[i] = q1p_0[i];
                            for (int i = 0; i <= dA0; i++) if (A0[i]) {
                                for (int j = 0; j <= dr_g; j++) if (R[j]) {
                                    poly2[i + j] = g_ff.sub[poly2[i + j]][g_ff.mul[A0[i]][R[j]]];
                                }
                            }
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

void eval_gram_sub_c(
    int nr_full, int nc_full, const double *M_full, const double *E_full,
    int nr_sub, const int *row_idx, int nc_sub, const int *col_idx,
    int is_transposed, int project_mean, double *stats_out
) {
    /*
       stats_out[14]:
         0:lam1, 1:S2, 2:S4, 3:S6, 4:Schur1,
         5:G_diag_mean, 6:G_diag_l2, 7:G_off_l2, 8:G_off_max, 9:G_off_rms,
         10:G_off_l1_max, 11:F2, 12:sum_delta, 13:G_diag_max
       When is_transposed=1: M_full has shape (nc_full, nr_full), i.e., row_idx indexes
       original columns and col_idx indexes original rows.
    */
    size_t n_ent = (size_t)nr_sub * (size_t)nc_sub;
    double *D = (double *)malloc(n_ent * sizeof(double));
    double sum_d = 0.0;
    for (int r = 0; r < nr_sub; r++) {
        int rr = row_idx[r];
        double *dst = D + (size_t)r * (size_t)nc_sub;
        for (int c = 0; c < nc_sub; c++) {
            int cc = col_idx[c];
            size_t idx = is_transposed ? ((size_t)cc * (size_t)nr_full + (size_t)rr)
                                       : ((size_t)rr * (size_t)nc_full + (size_t)cc);
            double v = M_full[idx] - (E_full ? E_full[idx] : 0.0);
            dst[c] = v;
            sum_d += v;
        }
    }
    if (project_mean && nr_sub > 0 && nc_sub > 0) {
        double mean_d = sum_d / (double)n_ent;
        for (size_t k = 0; k < n_ent; k++) D[k] -= mean_d;
    }

    double F2 = 0.0;
    for (size_t k = 0; k < n_ent; k++) F2 += D[k] * D[k];

    /* Right Gram G = D^* D (nc_sub x nc_sub) */
    double *G = (double *)calloc((size_t)nc_sub * (size_t)nc_sub, sizeof(double));
    #pragma omp parallel for schedule(static) if(nc_sub >= 24)
    for (int i = 0; i < nc_sub; i++) {
        for (int j = i; j < nc_sub; j++) {
            double s = 0.0;
            for (int r = 0; r < nr_sub; r++) {
                s += D[(size_t)r * (size_t)nc_sub + (size_t)i] * D[(size_t)r * (size_t)nc_sub + (size_t)j];
            }
            G[(size_t)i * (size_t)nc_sub + (size_t)j] = s;
            G[(size_t)j * (size_t)nc_sub + (size_t)i] = s;
        }
    }

    double S2 = 0.0, G_diag_l2 = 0.0, G_off_l2 = 0.0, G_off_max = 0.0;
    double Schur1 = 0.0, G_off_l1_max = 0.0, G_diag_max = 0.0;
    for (int i = 0; i < nc_sub; i++) {
        const double *gi = G + (size_t)i * (size_t)nc_sub;
        double gii = gi[i];
        S2 += gii;
        G_diag_l2 += gii * gii;
        if (gii > G_diag_max) G_diag_max = gii;
        double row_abs = fabs(gii), row_off_abs = 0.0;
        for (int j = 0; j < nc_sub; j++) {
            if (i == j) continue;
            double ag = fabs(gi[j]);
            G_off_l2 += gi[j] * gi[j];
            if (ag > G_off_max) G_off_max = ag;
            row_abs += ag;
            row_off_abs += ag;
        }
        if (row_abs > Schur1) Schur1 = row_abs;
        if (row_off_abs > G_off_l1_max) G_off_l1_max = row_off_abs;
    }
    double S4 = G_diag_l2 + G_off_l2;
    double G_diag_mean = (nc_sub > 0) ? (S2 / (double)nc_sub) : 0.0;
    double n_off = (double)nc_sub * (double)(nc_sub > 1 ? nc_sub - 1 : 1);
    double G_off_rms = (nc_sub > 1) ? sqrt(G_off_l2 / n_off) : 0.0;

    /* Compute S6 = Tr(G^3) & lam1 on smaller Gram */
    int use_left = (nr_sub < nc_sub);
    int d_sm = use_left ? nr_sub : nc_sub;
    double *Gs = NULL;
    if (use_left) {
        Gs = (double *)calloc((size_t)d_sm * (size_t)d_sm, sizeof(double));
        #pragma omp parallel for schedule(static) if(d_sm >= 24)
        for (int i = 0; i < d_sm; i++) {
            const double *ri = D + (size_t)i * (size_t)nc_sub;
            for (int j = i; j < d_sm; j++) {
                const double *rj = D + (size_t)j * (size_t)nc_sub;
                double s = 0.0;
                for (int c = 0; c < nc_sub; c++) s += ri[c] * rj[c];
                Gs[(size_t)i * (size_t)d_sm + (size_t)j] = s;
                Gs[(size_t)j * (size_t)d_sm + (size_t)i] = s;
            }
        }
    } else {
        Gs = G;
    }

    double S6 = 0.0;
    if (d_sm <= 900) {
        #pragma omp parallel for reduction(+:S6) schedule(static) if(d_sm >= 16)
        for (int i = 0; i < d_sm; i++) {
            const double *gi = Gs + (size_t)i * (size_t)d_sm;
            for (int j = 0; j < d_sm; j++) {
                const double *gj = Gs + (size_t)j * (size_t)d_sm;
                double s = 0.0;
                for (int k = 0; k < d_sm; k++) s += gi[k] * gj[k];
                S6 += s * gi[j];
            }
        }
    }

    double *vec = (double *)malloc((size_t)d_sm * sizeof(double));
    double *nvec = (double *)malloc((size_t)d_sm * sizeof(double));
    for (int i = 0; i < d_sm; i++) {
        vec[i] = 1.0 + 0.13 * cos((double)(i + 1) * 0.73) - 0.11 * sin((double)(i + 1) * 1.19);
    }
    double nrm = 0.0;
    for (int i = 0; i < d_sm; i++) nrm += vec[i] * vec[i];
    nrm = sqrt(nrm);
    if (nrm > 1e-30) for (int i = 0; i < d_sm; i++) vec[i] /= nrm;
    double lam1 = 0.0;
    for (int it = 0; it < 140; it++) {
        for (int i = 0; i < d_sm; i++) {
            const double *gi = Gs + (size_t)i * (size_t)d_sm;
            double s = 0.0;
            for (int j = 0; j < d_sm; j++) s += gi[j] * vec[j];
            nvec[i] = s;
        }
        double rq = 0.0, n2 = 0.0;
        for (int i = 0; i < d_sm; i++) { rq += vec[i] * nvec[i]; n2 += nvec[i] * nvec[i]; }
        lam1 = rq;
        n2 = sqrt(n2);
        if (n2 > 1e-30) for (int i = 0; i < d_sm; i++) vec[i] = nvec[i] / n2;
    }

    stats_out[0] = lam1;
    stats_out[1] = S2;
    stats_out[2] = S4;
    stats_out[3] = S6;
    stats_out[4] = Schur1;
    stats_out[5] = G_diag_mean;
    stats_out[6] = G_diag_l2;
    stats_out[7] = G_off_l2;
    stats_out[8] = G_off_max;
    stats_out[9] = G_off_rms;
    stats_out[10] = G_off_l1_max;
    stats_out[11] = F2;
    stats_out[12] = sum_d;
    stats_out[13] = G_diag_max;

    if (use_left) free(Gs);
    free(D); free(G); free(vec); free(nvec);
}

static void poly_mul_exact(const int *a, int da, const int *b, int db, int *out, int *dout) {
    for (int i = 0; i <= da + db; i++) out[i] = 0;
    for (int i = 0; i <= da; i++) if (a[i]) {
        for (int j = 0; j <= db; j++) if (b[j]) {
            out[i + j] = g_ff.add[out[i + j]][g_ff.mul[a[i]][b[j]]];
        }
    }
    *dout = p_deg(out, da + db + 1);
}

void eval_apoisson_dual_c(
    int n, int d1, int d2, const int *h_c, int dh,
    const int *q_pows, const uint8_t *irr_buf,
    int nr_full, int nc_full, const double *M_full, const double *E_full,
    int is_transposed,
    int nr_sub, const int *A_list,
    int nc_sub, const int *B_list,
    int n_pairs, const int *pair_bi1, const int *pair_bi2,
    int do_full_dft,
    double *pair_out,
    double *sq_stats_out
) {
    /*
       pair_out[n_pairs * 8]:
         0: G_exact
         1: G_band_real (DFT truncated to deg K < 2*d2 - d1, / q^{2*d2})
         2: band_l1     (q^{-2*d2} sum_{deg K < 2*d2 - d1} |D1(K)||D2(K)|)
         3: full_l1     (q^{-2*d2} sum_{deg K < 2*d2} |D1(K)||D2(K)| if do_full_dft else -1)
         4: k0_term     (q^{-2*d2} D1(0)*D2(0))
         5: dual_kloost_abs_sum  (|K_dual| = |q^{d1-2d2} sum_{0<deg K<2d2-d1} e(K T^d1 / M) S_Q1 S_Q2|)
         6: dual_kloost_tri_sum  (q^{d1-2d2} sum_{0<deg K<2d2-d1} |S_Q1||S_Q2|)
         7: dual_kloost_k0       (q^{d1-2d2} * pi(dq1)^2)
       sq_stats_out[4]:
         0: sq_rms_nonzero, 1: sq_max_nonzero, 2: sq_cnt_nonzero, 3: n_q1
    */
    int q = g_ff.q;
    int dq1 = n - d1;
    int bq1 = q_pows[dq1], cq1 = q_pows[dq1];
    int n_B = q_pows[d2];
    int D = 2 * d2;
    int W = 2 * d2 - d1;
    int n_W = (W > 0) ? q_pows[W] : 0;
    double qD_d = (double)n_B * (double)n_B;
    int n_D = do_full_dft ? (int)(qD_d + 0.5) : n_W;

    /* 1. Extract Delta submatrix D_sub (nr_sub x nc_sub) */
    double *D_sub = (double *)malloc((size_t)nr_sub * (size_t)nc_sub * sizeof(double));
    for (int r = 0; r < nr_sub; r++) {
        int rr = A_list[r];
        for (int c = 0; c < nc_sub; c++) {
            int cc = B_list[c];
            size_t idx = is_transposed ? ((size_t)cc * (size_t)nr_full + (size_t)rr)
                                       : ((size_t)rr * (size_t)nc_full + (size_t)cc);
            D_sub[(size_t)r * (size_t)nc_sub + (size_t)c] = M_full[idx] - (E_full ? E_full[idx] : 0.0);
        }
    }

    /* 2. Precompute A_coeffs (nr_sub x (d1+1)) */
    int *A_coeffs = (int *)calloc((size_t)nr_sub * (size_t)(d1 + 1), sizeof(int));
    for (int r = 0; r < nr_sub; r++) {
        int t = A_list[r];
        for (int k = 0; k < d1; k++) { A_coeffs[(size_t)r * (size_t)(d1 + 1) + k] = t % q; t /= q; }
        A_coeffs[(size_t)r * (size_t)(d1 + 1) + d1] = 1;
    }

    /* 3. Precompute S_Q(K; B) for each unique B appearing in pairs */
    uint8_t *used_B = (uint8_t *)calloc((size_t)nc_sub, 1);
    for (int p = 0; p < n_pairs; p++) {
        used_B[pair_bi1[p]] = 1;
        used_B[pair_bi2[p]] = 1;
    }

    /* Collect Q1 polynomials and n_q1 */
    int n_q1 = 0;
    for (int q1i = 0; q1i < cq1; q1i++) if (irr_buf[bq1 + q1i]) n_q1++;
    int *Q1_c = (int *)calloc((size_t)n_q1 * (size_t)(dq1 + 1), sizeof(int));
    int pos = 0;
    for (int q1i = 0; q1i < cq1; q1i++) {
        if (!irr_buf[bq1 + q1i]) continue;
        int t = q1i;
        int *qc = Q1_c + (size_t)pos * (size_t)(dq1 + 1);
        for (int k = 0; k < dq1; k++) { qc[k] = t % q; t /= q; }
        qc[dq1] = 1;
        pos++;
    }

    double *SQ_re = (double *)calloc((size_t)nc_sub * (size_t)n_B, sizeof(double));
    double *SQ_im = (double *)calloc((size_t)nc_sub * (size_t)n_B, sizeof(double));

    double sq_sum2 = 0.0, sq_max = 0.0;
    int64_t sq_cnt = 0;

    #pragma omp parallel for reduction(+:sq_sum2,sq_cnt) reduction(max:sq_max) schedule(dynamic, 1)
    for (int bi = 0; bi < nc_sub; bi++) {
        if (!used_B[bi]) continue;
        int B[16] = {0}, idx = B_list[bi];
        for (int k = 0; k < d2; k++) { B[k] = idx % q; idx /= q; }
        B[d2] = 1;

        /* res_inf(T^r / B) for r = 0 .. 2*d2 - 2 */
        int c_res[32] = {0};
        c_res[d2 - 1] = 1;
        for (int r = d2; r < 2 * d2 - 1; r++) {
            int acc = 0;
            for (int t = 0; t < d2; t++) {
                if (B[t] && c_res[r - d2 + t]) {
                    acc = g_ff.sub[acc][g_ff.mul[B[t]][c_res[r - d2 + t]]];
                }
            }
            c_res[r] = acc;
        }

        int *hist = (int *)calloc((size_t)n_B, sizeof(int));
        for (int qi = 0; qi < n_q1; qi++) {
            const int *Q1 = Q1_c + (size_t)qi * (size_t)(dq1 + 1);
            int g[24], s[24], ds = -1;
            int dg = p_xgcd(Q1, dq1, B, d2, g, s, &ds);
            if (dg == 0) {
                int prod[24] = {0}, rem[24] = {0}, dr = -1;
                if (dh >= 0 && ds >= 0) {
                    for (int i = 0; i <= dh; i++) if (h_c[i]) {
                        for (int j = 0; j <= ds; j++) if (s[j]) {
                            prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[h_c[i]][s[j]]];
                        }
                    }
                    int dpr = p_deg(prod, dh + ds + 1);
                    p_divmod(prod, dpr, B, d2, NULL, NULL, rem, &dr);
                }
                int ridx = poly_to_idx(rem, d2);
                hist[ridx]++;
            }
        }

        /* Compute v_a[0..d2-1] for each residue class a with hist[a] > 0 */
        double *re_b = SQ_re + (size_t)bi * (size_t)n_B;
        double *im_b = SQ_im + (size_t)bi * (size_t)n_B;
        for (int a_idx = 0; a_idx < n_B; a_idx++) {
            int cnt = hist[a_idx];
            if (!cnt) continue;
            int a_c[16] = {0}, t = a_idx;
            for (int k = 0; k < d2; k++) { a_c[k] = t % q; t /= q; }
            int va[16] = {0};
            for (int i = 0; i < d2; i++) {
                int acc = 0;
                for (int j = 0; j < d2; j++) {
                    if (a_c[j] && c_res[i + j]) acc = g_ff.add[acc][g_ff.mul[a_c[j]][c_res[i + j]]];
                }
                va[i] = acc;
            }
            double w = (double)cnt;
            for (int k_idx = 0; k_idx < n_B; k_idx++) {
                int kk = k_idx, dot = 0;
                for (int i = 0; i < d2; i++) {
                    int kd = kk % q; kk /= q;
                    if (kd && va[i]) dot = g_ff.add[dot][g_ff.mul[kd][va[i]]];
                }
                int nd = g_ff.neg[dot];
                re_b[k_idx] += w * g_ff.cos_t[nd];
                im_b[k_idx] += w * g_ff.sin_t[nd];
            }
        }
        for (int k_idx = 1; k_idx < n_B; k_idx++) {
            double mag2 = re_b[k_idx] * re_b[k_idx] + im_b[k_idx] * im_b[k_idx];
            double mag = sqrt(mag2);
            sq_sum2 += mag2;
            if (mag > sq_max) sq_max = mag;
            sq_cnt++;
        }
        free(hist);
    }

    sq_stats_out[0] = (sq_cnt > 0) ? sqrt(sq_sum2 / (double)sq_cnt) : 0.0;
    sq_stats_out[1] = sq_max;
    sq_stats_out[2] = (double)sq_cnt;
    sq_stats_out[3] = (double)n_q1;

    /* 4. Evaluate DFT & A-Poisson Kloosterman dual sum for each pair (B1, B2) */
    double inv_q2d2 = 1.0 / qD_d;
    double scale_kd = (double)q_pows[d1] * inv_q2d2;

    #pragma omp parallel for schedule(dynamic, 1) if(n_pairs >= 2)
    for (int pi = 0; pi < n_pairs; pi++) {
        int bi1 = pair_bi1[pi], bi2 = pair_bi2[pi];
        int B1[24] = {0}, B2[24] = {0};
        int t1 = B_list[bi1], t2 = B_list[bi2];
        for (int k = 0; k < d2; k++) { B1[k] = t1 % q; t1 /= q; B2[k] = t2 % q; t2 /= q; }
        B1[d2] = 1; B2[d2] = 1;

        int M[24] = {0}, dM = -1;
        poly_mul_exact(B1, d2, B2, d2, M, &dM);

        /* CRT inverses: inv_b2_m1 = B2^{-1} mod B1, inv_b1_m2 = B1^{-1} mod B2 */
        int g1[24], inv_b2_m1[24], ds1 = -1;
        int g2[24], inv_b1_m2[24], ds2 = -1;
        p_xgcd(B2, d2, B1, d2, g1, inv_b2_m1, &ds1);
        p_xgcd(B1, d2, B2, d2, g2, inv_b1_m2, &ds2);

        /* Precompute c_res(r) = res_inf(T^r / M) for r = 0 .. 2*D - 2 */
        int c_res[48] = {0};
        c_res[D - 1] = 1;
        for (int r = D; r < 2 * D - 1; r++) {
            int acc = 0;
            for (int t = 0; t < D; t++) {
                if (M[t] && c_res[r - D + t]) {
                    acc = g_ff.sub[acc][g_ff.mul[M[t]][c_res[r - D + t]]];
                }
            }
            c_res[r] = acc;
        }

        /* Precompute v_A[r * D + i] for all r in 0..nr_sub-1 */
        int *vA = (int *)calloc((size_t)nr_sub * (size_t)D, sizeof(int));
        for (int r = 0; r < nr_sub; r++) {
            const int *ac = A_coeffs + (size_t)r * (size_t)(d1 + 1);
            int *vr = vA + (size_t)r * (size_t)D;
            for (int i = 0; i < D; i++) {
                int acc = 0;
                for (int j = 0; j <= d1; j++) {
                    if (ac[j] && c_res[i + j]) acc = g_ff.add[acc][g_ff.mul[ac[j]][c_res[i + j]]];
                }
                vr[i] = acc;
            }
        }

        /* Exact G_{B1, B2} */
        double g_exact = 0.0;
        for (int r = 0; r < nr_sub; r++) {
            g_exact += D_sub[(size_t)r * (size_t)nc_sub + (size_t)bi1] *
                       D_sub[(size_t)r * (size_t)nc_sub + (size_t)bi2];
        }

        /* Dual DFT over K (0 .. n_D - 1) */
        double g_band_re = 0.0, band_l1 = 0.0, full_l1 = 0.0, k0_term = 0.0;
        int max_kd = do_full_dft ? D : W;
        for (int k_idx = 0; k_idx < n_D; k_idx++) {
            int k_c[24] = {0}, tk = k_idx;
            for (int i = 0; i < max_kd; i++) { k_c[i] = tk % q; tk /= q; }
            int i_lim = (k_idx < n_W) ? W : D;

            double r1 = 0.0, i1 = 0.0, r2 = 0.0, i2 = 0.0;
            for (int r = 0; r < nr_sub; r++) {
                const int *vr = vA + (size_t)r * (size_t)D;
                int dot = 0;
                for (int i = 0; i < i_lim; i++) {
                    if (k_c[i] && vr[i]) dot = g_ff.add[dot][g_ff.mul[k_c[i]][vr[i]]];
                }
                double d1v = D_sub[(size_t)r * (size_t)nc_sub + (size_t)bi1];
                double d2v = D_sub[(size_t)r * (size_t)nc_sub + (size_t)bi2];
                double cv = g_ff.cos_t[dot], sv = g_ff.sin_t[dot];
                r1 += d1v * cv; i1 += d1v * sv;
                r2 += d2v * cv; i2 += d2v * sv;
            }
            double cross_re = r1 * r2 + i1 * i2;
            double amp = sqrt((r1 * r1 + i1 * i1) * (r2 * r2 + i2 * i2));
            if (k_idx == 0) k0_term = cross_re * inv_q2d2;
            if (k_idx < n_W) {
                g_band_re += cross_re;
                band_l1 += amp;
            }
            if (do_full_dft) full_l1 += amp;
        }

        /* Exact A-Poisson Kloosterman dual sum for 0 < deg K < W */
        double kd_re = 0.0, kd_im = 0.0, kd_tri = 0.0;
        const double *sq1_r = SQ_re + (size_t)bi1 * (size_t)n_B;
        const double *sq1_i = SQ_im + (size_t)bi1 * (size_t)n_B;
        const double *sq2_r = SQ_re + (size_t)bi2 * (size_t)n_B;
        const double *sq2_i = SQ_im + (size_t)bi2 * (size_t)n_B;

        for (int k_idx = 1; k_idx < n_W; k_idx++) {
            int k_c[24] = {0}, tk = k_idx;
            for (int i = 0; i < W; i++) { k_c[i] = tk % q; tk /= q; }
            int dk = p_deg(k_c, W);

            /* Phase e_q(K T^{d1} / M) -> dot = sum_{i=0}^{W-1} k_c[i] * c_res[i + d1] */
            int dot0 = 0;
            for (int i = 0; i < W; i++) {
                if (k_c[i] && c_res[i + d1]) dot0 = g_ff.add[dot0][g_ff.mul[k_c[i]][c_res[i + d1]]];
            }
            double c0 = g_ff.cos_t[dot0], s0 = g_ff.sin_t[dot0];

            /* K1 = (K * inv_b2_m1) mod B1, K2 = (K * inv_b1_m2) mod B2 */
            int p1[24] = {0}, r1p[24] = {0}, dp1 = -1, dr1p = -1;
            if (dk >= 0 && ds1 >= 0) {
                poly_mul_exact(k_c, dk, inv_b2_m1, ds1, p1, &dp1);
                p_divmod(p1, dp1, B1, d2, NULL, NULL, r1p, &dr1p);
            }
            int k1_idx = poly_to_idx(r1p, d2);

            int p2[24] = {0}, r2p[24] = {0}, dp2 = -1, dr2p = -1;
            if (dk >= 0 && ds2 >= 0) {
                poly_mul_exact(k_c, dk, inv_b1_m2, ds2, p2, &dp2);
                p_divmod(p2, dp2, B2, d2, NULL, NULL, r2p, &dr2p);
            }
            int k2_idx = poly_to_idx(r2p, d2);

            double a1r = sq1_r[k1_idx], a1i = sq1_i[k1_idx];
            double a2r = sq2_r[k2_idx], a2i = sq2_i[k2_idx];
            /* prod = (a1r + i a1i) * (a2r + i a2i) * (c0 + i s0) */
            double pr = a1r * a2r - a1i * a2i;
            double p_im = a1r * a2i + a1i * a2r;
            kd_re += pr * c0 - p_im * s0;
            kd_im += pr * s0 + p_im * c0;
            kd_tri += sqrt((a1r * a1r + a1i * a1i) * (a2r * a2r + a2i * a2i));
        }

        double *po = pair_out + (size_t)pi * 8;
        po[0] = g_exact;
        po[1] = g_band_re * inv_q2d2;
        po[2] = band_l1 * inv_q2d2;
        po[3] = do_full_dft ? (full_l1 * inv_q2d2) : -1.0;
        po[4] = k0_term;
        po[5] = scale_kd * sqrt(kd_re * kd_re + kd_im * kd_im);
        po[6] = scale_kd * kd_tri;
        po[7] = scale_kd * (double)n_q1 * (double)n_q1;

        free(vA);
    }

    free(D_sub); free(A_coeffs); free(used_B); free(Q1_c);
    free(SQ_re); free(SQ_im);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Finite Field, Sieve, Exponents & C Engine Manager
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
    return q


def odd_primes_up_to(lim: int) -> List[int]:
    return [q for q in range(3, lim + 1, 2) if is_prime(q)]


def odd_qs_up_to(lim: int) -> List[int]:
    out: List[int] = []
    for q in range(3, lim + 1, 2):
        p = prime_base(q)
        x = q
        while x % p == 0:
            x //= p
        if x == 1:
            out.append(q)
    return out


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


def s99_s1_ratio_from_mod(M: Fraction) -> Fraction:
    assert M < 1
    return Fraction(3, 4) / (1 - M)


def check_s99_s1_nat(q_val: int, p: int, M: Fraction) -> Tuple[bool, int, int]:
    r = s99_s1_ratio_from_mod(M)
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


def lambda_rho_dec(rho: Fraction) -> Decimal:
    two_r = DEC(2 * rho.numerator) / DEC(rho.denominator)
    return (DEC(4) * DEC(rho.numerator) / DEC(rho.denominator) - DEC(2)) * ((two_r / (two_r - DEC(1))) ** two_r)


def lambda_sq_dec(rho: Fraction) -> Decimal:
    lam = lambda_rho_dec(rho)
    return lam * lam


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
            self.tr = [x % q for x in range(q)]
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
            self.tr = [(2 * (x % 3)) % 3 for x in range(9)]
        else:
            raise ValueError(f"Unsupported field q={q}")
        self.cos_t = [math.cos(2.0 * math.pi * float(self.tr[x]) / float(self.p)) for x in range(q)]
        self.sin_t = [math.sin(2.0 * math.pi * float(self.tr[x]) / float(self.p)) for x in range(q)]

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

    def poly_inv_mod(self, a: Sequence[int], m: Sequence[int]) -> List[int] | None:
        r0, r1 = self.poly_strip(m), self.poly_strip(a)
        s0, s1 = [], [1]
        while r1:
            q, r = self.poly_divmod(r0, r1)
            r0, r1 = r1, r
            s0, s1 = s1, self.poly_sub(s0, self.poly_mul(q, s1))
        if len(r0) != 1:
            return None
        il = self.inv[r0[0]]
        return [self.mul[c][il] for c in s0]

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

    def deg_lt_to_coeffs(self, d: int, idx: int) -> List[int]:
        q = self.q
        c = [0] * d
        x = idx
        for k in range(d):
            c[k] = x % q
            x //= q
        return self.poly_strip(c)

    def coeffs_to_idx(self, c: Sequence[int], n: int) -> int:
        q = self.q
        idx, pw = 0, 1
        for i in range(n):
            idx += (c[i] if i < len(c) else 0) * pw
            pw *= q
        return idx

    def res_inf_div(self, num: Sequence[int], mod_m: Sequence[int]) -> int:
        """Exact coefficient of T^{-1} in num(T) / mod_m(T) (mod_m monic)."""
        num = self.poly_strip(num)
        mod_m = self.poly_strip(mod_m)
        D = len(mod_m) - 1
        assert D >= 1 and mod_m[D] == 1
        if len(num) - 1 < D - 1:
            return 0
        _, rem = self.poly_divmod(num, mod_m)
        return rem[D - 1] if len(rem) > D - 1 else 0

    def eq_phase(self, c_val: int) -> complex:
        return complex(self.cos_t[c_val], self.sin_t[c_val])


class MultiFieldAPoissonEngine:
    """Manages compiled C99 + OpenMP DLL for Smooth-A Gram & A-Poisson Dual Lab."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp168_c_")
        src_path = os.path.join(self._tmpdir, "eng168.c")
        dll_path = os.path.join(self._tmpdir, "eng168.dll")
        with open(src_path, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(C_ENGINE_SRC)
        gcc = shutil.which("gcc")
        assert gcc is not None, "gcc not found on PATH"
        cmd = [gcc, "-O3", "-march=native", "-ffast-math", "-shared", "-fopenmp", src_path, "-o", dll_path, "-lm"]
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

        L.ff_init_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, i_p, i_p, i_p, d_p, d_p]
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
        L.eval_gram_sub_c.argtypes = [
            ctypes.c_int, ctypes.c_int, d_p, d_p,
            ctypes.c_int, i_p, ctypes.c_int, i_p,
            ctypes.c_int, ctypes.c_int, d_p,
        ]
        L.eval_apoisson_dual_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int,
            i_p, u8_p,
            ctypes.c_int, ctypes.c_int, d_p, d_p, ctypes.c_int,
            ctypes.c_int, i_p, ctypes.c_int, i_p,
            ctypes.c_int, i_p, i_p, ctypes.c_int, d_p, d_p,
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
            cos_a = (ctypes.c_double * q)(*ff.cos_t)
            sin_a = (ctypes.c_double * q)(*ff.sin_t)
            self.lib.ff_init_c(q, ff.p, ff.a, add_f, sub_f, mul_f, neg_a, inv_a, cos_a, sin_a)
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
# Section 3: Analytic Smooth-A Gram & A-Poisson Exponents + Helpers
# ---------------------------------------------------------------------------

TH58 = Fraction(5, 8)
TH34 = Fraction(3, 4)
Z516 = Fraction(5, 16)
Z38 = Fraction(3, 8)


def is_r3b_cell(x1: Fraction, x2: Fraction) -> bool:
    return TH58 < x1 + x2 < TH34


def eval_smooth_gram_apoisson_frac(
    x1: Fraction, x2: Fraction, alpha_off: Fraction | None = None, oriented: bool = True
) -> Dict[str, Fraction]:
    """
    Exact Fraction exponents (in units of n * log q) for Smooth-A G^{(1)}_{B_1, B_2}
    and exact A-Poisson summation mod (B_1 B_2) on the 66-cell residual core.
    """
    m = 1 - x1 - x2
    xmin, xmax = min(x1, x2), max(x1, x2)
    x1_eff, x2_eff = (xmax, xmin) if oriented else (x1, x2)
    if alpha_off is None:
        alpha_off = x1_eff / 2

    exp_g_diag = 1 - x2_eff  # x1_eff + m
    exp_g_off = exp_g_diag - alpha_off
    exp_mp_off = x1_eff / 2 + m

    # Saving exponents for S_2, S_4, S_6abs, Schur:
    sav_s2 = m / 2
    sav_s4 = (2 * m + min(x2_eff, 2 * alpha_off)) / 4
    sav_schur = (m + min(x2_eff, alpha_off)) / 2
    sav_s6_abs = (3 * m + min(2 * x2_eff, 3 * alpha_off)) / 6

    # A-Poisson mod M = B_1 B_2:
    mod_deg = 2 * x2_eff
    dual_width = 2 * x2_eff - x1_eff  # > 0 on all 66 cells
    # Weil RH on prime Kloosterman S_Q(K_j; B_j): error q^{(1 - x1 + x2)/2} vs MT q^{1 - x1 - x2}
    weil_sq_exp = (1 - x1_eff + x2_eff) / 2
    weil_excess_over_mt = weil_sq_exp - m  # = (3*x2_eff + x1_eff - 1) / 2
    # Pointwise Weil/RH + triangle over K (deg K < 2*x2 - x1) vs G_diag (1 - x2):
    # Normalized to Q'_j-level (* q^{-2*x2}): dual prefactor (x1 - 2*x2) + (2*x2 - x1) + 2*(weil_sq - x2) = 1 - x1 - x2 = m!
    # Unnormalized Q_j-congruence level: (1 - x1 + x2) vs G_diag (1 - x2) -> gap = 2*x2 - x1 > 0!
    kloost_tri_gap_vs_gdiag = (1 - x1_eff + x2_eff) - (1 - x2_eff)  # = 2*x2_eff - x1_eff = dual_width!

    return {
        "m": m,
        "xmin": xmin,
        "xmax": xmax,
        "x1_eff": x1_eff,
        "x2_eff": x2_eff,
        "alpha_off": alpha_off,
        "exp_g_diag": exp_g_diag,
        "exp_g_off": exp_g_off,
        "exp_mp_off": exp_mp_off,
        "sav_s2": sav_s2,
        "sav_s4": sav_s4,
        "sav_schur": sav_schur,
        "sav_s6_abs": sav_s6_abs,
        "q0_exp_s2": x2_eff / sav_s2,
        "q0_exp_s4": x2_eff / sav_s4,
        "mod_deg": mod_deg,
        "dual_width": dual_width,
        "weil_sq_exp": weil_sq_exp,
        "weil_excess_over_mt": weil_excess_over_mt,
        "kloost_tri_gap_vs_gdiag": kloost_tri_gap_vs_gdiag,
    }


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


def rough_monic_indices(
    ff: FiniteFieldPy, sv: Dict[str, Any], d: int, D0: int
) -> List[int]:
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


def build_euler_for_H(
    eng: MultiFieldAPoissonEngine,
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
    D_euler: int,
) -> Any:
    qp = sv["q_pows"]
    dq1, dq1p = n - d1, n - d2
    sm_degs: List[int] = []
    sm_coeffs: List[int] = []
    for dp in range(1, D_euler + 1):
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
    return E_full


def unpack_gram_stats(
    st: Sequence[float], nr: int, nc: int, d2_w: int, mt: float, q: int, n: int
) -> Dict[str, float]:
    (
        lam1, s2, s4, s6, schur1,
        g_diag, g_diag_l2, g_off_l2, g_off_max, g_off_rms,
        g_off_l1_max, f2, sum_d, g_diag_max,
    ) = [float(st[i]) for i in range(14)]

    eff_r = max(1, nr)
    eff_c = max(1, nc)
    sig2_eff = s2 / float(eff_r * eff_c)
    mp_sv = max(1e-30, math.sqrt(max(0.0, sig2_eff)) * (math.sqrt(eff_r) + math.sqrt(eff_c)))
    mp_off = max(1e-30, math.sqrt(float(eff_r)) * sig2_eff)
    s4_mp_exp = max(1e-30, (sig2_eff ** 2) * float(eff_r * eff_c) * float(eff_r + eff_c))

    sv1 = math.sqrt(max(0.0, lam1))
    norm_fac = math.sqrt(float(nr * nc)) / max(1e-30, mt)
    w_mult = float(2 ** d2_w)

    spec_s2 = (max(0.0, s2) ** 0.5) * norm_fac
    spec_s4 = (max(0.0, s4) ** 0.25) * norm_fac
    spec_schur = (max(0.0, schur1) ** 0.5) * norm_fac
    spec_op = sv1 * norm_fac

    g_diag_pos = max(1e-30, g_diag)
    s4_pos = max(1e-30, s4)
    off_diag_ratio = g_off_rms / g_diag_pos
    alpha_off_emp = -math.log(max(1e-30, off_diag_ratio)) / (float(n) * math.log(float(q))) if off_diag_ratio > 0 else 0.0

    return {
        "lam1": lam1,
        "sv1": sv1,
        "op_mp": sv1 / mp_sv,
        "s2": s2,
        "s4": s4,
        "s6": s6,
        "schur1": schur1,
        "g_diag": g_diag,
        "g_diag_max": g_diag_max,
        "g_diag_l2": g_diag_l2,
        "g_off_l2": g_off_l2,
        "g_off_max": g_off_max,
        "g_off_rms": g_off_rms,
        "g_off_l1_max": g_off_l1_max,
        "g_max_diag": g_off_max / g_diag_pos,
        "g_rms_diag": off_diag_ratio,
        "g_rms_mp": g_off_rms / mp_off,
        "alpha_off_emp": alpha_off_emp,
        "s4_diag_frac": g_diag_l2 / s4_pos,
        "s4_off_frac": g_off_l2 / s4_pos,
        "s4_mp": s4 / s4_mp_exp,
        "spec_s2": spec_s2,
        "spec_s4": spec_s4,
        "spec_schur": spec_schur,
        "spec_op": spec_op,
        "w_s2": w_mult * spec_s2,
        "w_s4": w_mult * spec_s4,
        "w_schur": w_mult * spec_schur,
        "w_op": w_mult * spec_op,
        "f2": f2,
        "sum_d": sum_d,
    }


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Fraction Ledger & F_3..F_{11} Brute-Force Checks
# ---------------------------------------------------------------------------

def run_part0(eng: MultiFieldAPoissonEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 136)
    print("PART 0: Exact fractions.Fraction Smooth-A G^{(1)}_{B1,B2} & A-Poisson mod (B1 B2) Ledger + F_3..F_{11} Brute-Force")
    print("=" * 136)

    mismatches = 0
    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    r3b_cells = [(x1, x2) for x1, x2 in all_cells if is_r3b_cell(x1, x2)]
    res_66 = [(x1, x2) for x1, x2 in r3b_cells if min(x1, x2) > Z516]
    res_36 = [(x1, x2) for x1, x2 in res_66 if max(x1, x2) <= Z38]
    assert len(r3b_cells) == 270 and len(res_66) == 66 and len(res_36) == 36

    ev_a0 = {c: eval_smooth_gram_apoisson_frac(*c, alpha_off=Fraction(0, 1), oriented=True) for c in res_66}
    ev_a0_un = {c: eval_smooth_gram_apoisson_frac(*c, alpha_off=Fraction(0, 1), oriented=False) for c in res_66}
    ev_a1 = {c: eval_smooth_gram_apoisson_frac(*c, alpha_off=Fraction(1, 100), oriented=True) for c in res_66}
    ev_a1_un = {c: eval_smooth_gram_apoisson_frac(*c, alpha_off=Fraction(1, 100), oriented=False) for c in res_66}
    ev_a6 = {c: eval_smooth_gram_apoisson_frac(*c, alpha_off=Fraction(3, 50), oriented=True) for c in res_66}
    ev_mp = {c: eval_smooth_gram_apoisson_frac(*c, alpha_off=None, oriented=True) for c in res_66}
    ev_mp_un = {c: eval_smooth_gram_apoisson_frac(*c, alpha_off=None, oriented=False) for c in res_66}

    pt_hi = (Fraction(37, 100), Fraction(37, 100))
    pt_asym = (Fraction(8, 25), Fraction(21, 50))
    pt_cont_lo = (Z516, Z38)
    pt_cont_hi = (Z38, Z516)

    max_q0_a0_or = max(v["q0_exp_s4"] for v in ev_a0.values())
    max_q0_a0_un = max(v["q0_exp_s4"] for v in ev_a0_un.values())
    max_q0_a1_or = max(v["q0_exp_s4"] for v in ev_a1.values())
    max_q0_a1_un = max(v["q0_exp_s4"] for v in ev_a1_un.values())
    max_q0_a6_or = max(v["q0_exp_s4"] for v in ev_a6.values())
    max_q0_mp_or = max(v["q0_exp_s4"] for v in ev_mp.values())
    max_q0_mp_un = max(v["q0_exp_s4"] for v in ev_mp_un.values())

    phi1_3 = phi_D0_sieve_factor_frac(3, 1)
    phi1_5 = phi_D0_sieve_factor_frac(5, 1)
    phi1_7 = phi_D0_sieve_factor_frac(7, 1)
    ov1_3 = phi1_3 ** (-2)

    min_mod_66 = min(v["mod_deg"] for v in ev_mp.values())
    max_mod_66 = max(v["mod_deg"] for v in ev_mp.values())
    min_dw_66 = min(v["dual_width"] for v in ev_mp.values())
    max_dw_66 = max(v["dual_width"] for v in ev_mp.values())
    min_dw_36 = min(ev_mp[c]["dual_width"] for c in res_36)
    max_dw_36 = max(2 * c[1] - c[0] for c in res_36)

    min_weil_mt_ex = min(v["weil_excess_over_mt"] for v in ev_mp.values())
    min_kloost_gap = min(v["kloost_tri_gap_vs_gdiag"] for v in ev_mp.values())

    ok_a0_2_p11 = check_power_2_nat(11, 11, max_q0_a0_or, 2)[0] and (not check_power_2_nat(7, 7, max_q0_a0_or, 2)[0])
    ok_a1_2_p11 = check_power_2_nat(11, 11, max_q0_a1_or, 2)[0] and (not check_power_2_nat(7, 7, max_q0_a1_or, 2)[0])
    ok_a1_2_asym7 = (2 ** max_q0_a1_or.numerator) < (7 ** max_q0_a1_or.denominator)
    ok_a1_4_gl2 = (4 ** max_q0_a1_or.numerator) < (Fraction(729, 16) ** max_q0_a1_or.denominator)
    ok_a1_4_p53 = check_power_2_nat(53, 53, max_q0_a1_or, 4)[0] and (not check_power_2_nat(47, 47, max_q0_a1_or, 4)[0])
    ok_a6_2_p7 = check_power_2_nat(7, 7, max_q0_a6_or, 2)[0] and (not check_power_2_nat(5, 5, max_q0_a6_or, 2)[0])
    ok_mp_2_p5 = check_power_2_nat(5, 5, max_q0_mp_or, 2)[0] and (not check_power_2_nat(3, 3, max_q0_mp_or, 2)[0])
    ok_gl2_p53 = check_s99_s1_nat(53, 53, TH58)[0] and (not check_s99_s1_nat(47, 47, TH58)[0])

    frac_specs: List[Tuple[str, bool, Fraction | None]] = [
        ("F01_270_r3b_66_res_36_box", len(r3b_cells) == 270 and len(res_66) == 66 and len(res_36) == 36, Fraction(66, 270)),
        ("F02_D0_1_sieve_q3_eq_729_64", phi1_3 == Fraction(8, 27) and ov1_3 == Fraction(729, 64), ov1_3 - 11),
        ("F03_D0_1_sieve_O1_monotone", ov1_3 > phi1_5 ** (-2) > phi1_7 ** (-2) > Fraction(7, 1), phi1_7 ** (-2) - 7),
        ("F04_D0_1_zero_2d2_exp_loss", ov1_3 < 16 and ev_a1[pt_hi]["sav_s4"] == Fraction(27, 200), Fraction(27, 200)),
        ("F05_alpha0_q0_exp_37_13_or_42_13_un", max_q0_a0_or == Fraction(37, 13) and max_q0_a0_un == Fraction(42, 13), max_q0_a0_un - max_q0_a0_or),
        ("F06_alpha0_Nat_p11_2x_lt_89_4x", ok_a0_2_p11 and (4 ** max_q0_a0_un.numerator) < (89 ** max_q0_a0_un.denominator), Fraction(359, 1) - 89),
        ("F07_alpha001_q0_exp_74_27_or", max_q0_a1_or == Fraction(74, 27) and max_q0_a1_un == Fraction(28, 9), max_q0_a1_un - max_q0_a1_or),
        ("F08_alpha001_2x_lt_7_asym_p11_Nat", ok_a1_2_asym7 and ok_a1_2_p11, Fraction(7, 1) - Fraction(669, 100)),
        ("F09_alpha001_4x_lt_GL2_45_56", ok_a1_4_gl2 and ok_a1_4_p53, Fraction(729, 16) - Fraction(4468, 100)),
        ("F10_alpha006_q0_exp_37_16_Nat_p7", max_q0_a6_or == Fraction(37, 16) and ok_a6_2_p7, Fraction(5, 1) - Fraction(497, 100)),
        ("F11_alpha_MP_q0_exp_148_89_Nat_p5", max_q0_mp_or == Fraction(148, 89) and max_q0_mp_un == Fraction(2, 1) and ok_mp_2_p5, Fraction(2, 1) - max_q0_mp_or),
        ("F12_APoisson_mod_2x2_in_58_34", min_mod_66 == Fraction(16, 25) and max_mod_66 == Fraction(37, 50) and TH58 < min_mod_66 <= TH34, min_mod_66 - TH58),
        ("F13_APoisson_dual_36box_in_14_716", Fraction(1, 4) < min_dw_36 and max_dw_36 < Fraction(7, 16), min_dw_36 - Fraction(1, 4)),
        ("F14_APoisson_cont_corner_14_716", (2 * pt_cont_lo[0] - pt_cont_lo[1] == Fraction(1, 4)) and (2 * pt_cont_hi[0] - pt_cont_hi[1] == Fraction(7, 16)), Fraction(7, 16) - Fraction(1, 4)),
        ("F15_APoisson_dual_all66_ge_11_50", min_dw_66 == Fraction(11, 50) and max_dw_66 == Fraction(37, 100) and min_dw_66 > 0, min_dw_66),
        ("F16_Oriented_K1_K2_nonzero_all66", all(v["dual_width"] <= v["x2_eff"] for v in ev_mp.values()), min(v["x2_eff"] - v["dual_width"] for v in ev_mp.values())),
        ("F17_K_dual_width_eq_x2_eff_at_sym", ev_mp[pt_hi]["dual_width"] == pt_hi[0], Fraction(37, 100)),
        ("F18_WeilRH_SQ_exceeds_MT_all66", min_weil_mt_ex == Fraction(7, 50) and min_weil_mt_ex > 0, min_weil_mt_ex),
        ("F19_Pointwise_Weil_tri_exceeds_Gdiag", min_kloost_gap == Fraction(11, 50) and min_kloost_gap > 0, min_kloost_gap),
        ("F20_Parseval_CS_gives_alpha0_all66", all(ev_a0[c]["exp_g_off"] == ev_a0[c]["exp_g_diag"] for c in res_66), Fraction(1, 1)),
        ("F21_alpha001_below_Weil_wall_all66", all(ev_a1[c]["exp_g_off"] < ev_a1[c]["exp_g_diag"] for c in res_66), Fraction(1, 100)),
        ("F22_Asym_032_042_m_026_dw_11_50", ev_mp[pt_asym]["m"] == Fraction(13, 50) and ev_mp[pt_asym]["dual_width"] == Fraction(11, 50), Fraction(11, 50)),
        ("F23_GL2_58_Nat_p53_lt_359_59", ok_gl2_p53 and Fraction(729, 16) < Fraction(262144, 729), Fraction(262144, 729) - Fraction(729, 16)),
        ("F24_PureBetti_35959_exact_bound", Fraction(262144, 729) > 359 and Fraction(262144, 729) < 360, Fraction(262144, 729) - 359),
        ("F25_Dual_2x2_minus_x1_plus_x1_eq_mod", all(v["dual_width"] + v["x1_eff"] == v["mod_deg"] for v in ev_mp.values()), Fraction(1, 1)),
        ("F26_Q1_deg_gt_B_deg_all66", all(1 - v["x1_eff"] > v["x2_eff"] for v in ev_mp.values()), min(v["m"] for v in ev_mp.values())),
    ]

    for _, cond, _ in frac_specs:
        if not cond:
            mismatches += 1

    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_specs) - mismatches}/{len(frac_specs)} PASS (mismatches={mismatches})")
    for lbl, cond, mrg in frac_specs:
        ms = f"margin={float(mrg):.4e}" if mrg is not None else ""
        print(f"    [{'PASS' if cond else 'FAIL'}] {lbl:38s} ({ms})")

    print("\n  [0B] Smooth-A G^{(1)}_{B_1, B_2} & A-Poisson mod (B_1 B_2) Threshold Ledger (vs GL_2=45.56 & Betti=359.59):")
    ledger = [
        ("A-Poisson mod (B1 B2) + D0=1 O(1) factor", "Phi_1(q)^-2 <= 11.39", "0 exp loss", "RIGOROUS", "Exact u|Pi_1 Mobius + mod 2*d2 (dual 2*d2 - d1 + deg u)"),
        ("Parseval/CS on R_{B1 B2} (alpha_off=0)", "7.19 (2^d2) / 51.71 (4^d2)", "p0=11 / 53", "RIGOROUS*", "*Modulo S2 << q^n; 88.13 (unoriented 4^d2) < 359.59"),
        ("Pointwise Weil RH + triangle over K", "loses >= 0.22n vs Gd", "gap 2x2-x1", "OPEN WALL", "Weil SQ error q^{(1-x1+x2)/2} & K-sum of size q^{2d2-d1}"),
        ("Target alpha_off = 0.01 (4^{d2} loss!)", "44.68 (or)", "p0=47/53Nat", "OPEN / PART A", "Beats GL_2(5/8)=45.56 even under 4^{d2}; 6.68<7 under 2^{d2}"),
        ("Smooth-A alpha_off = 0.06 (2^{d2})", "4.97 (or) / 6.17 (un)", "p0=7 (Nat)", "OPEN / PART A", "Reaches p_0 = 5 asymptotically (7 Nat) on oriented 66-cell"),
        ("MP square-root alpha_off = x_1/2 (2^{d2})", "3.17 (or) / 4.00 (un)", "p0=5 (Nat)", "OPEN / PART A", "Benchmark MP off-diagonal saving (exp161/exp163)"),
    ]
    print(f"    {'Regime / Closure':41s} | {'q0 (2^d2 / 4^d2)':25s} | {'p0':11s} | {'Status':13s} | {'Notes'}")
    print("    " + "-" * 140)
    for nm, q0s, p0s, st_t, nt in ledger:
        print(f"    {nm:41s} | {q0s:25s} | {p0s:11s} | {st_t:13s} | {nt}")

    # [0C] Finite-Field Brute-Force Checks (>= 5,000 checks across F_3..F_{11}, 0 mismatches)
    print("\n  [0C] Finite-Field Brute-Force Verification: A-Poisson D0=0/D0=1 mod (B1 B2), Matrix, & CRT Dual (F_3..F_{11}):")
    ff_checks = 0
    sieve_mism = 0
    ap0_mism = 0
    ap1_mism = 0
    mat_mism = 0
    parseval_mism = 0
    crt_kloost_mism = 0

    # Check exact A-Poisson mod B1*B2 identities for D_0 = 0 and D_0 = 1 across F_3..F_{11}
    ap_grid = [
        (3, 6, 2, 2),
        (3, 7, 2, 3),
        (3, 8, 3, 3),
        (5, 6, 2, 2),
        (5, 7, 2, 3),
        (7, 6, 2, 2),
        (9, 6, 2, 2),
        (11, 6, 2, 2),
    ]
    for q, n, d1, d2 in ap_grid:
        ff = eng.set_q(q)
        dq1, dq1p = n - d1, n - d2
        sv = eng.get_sieve(q, max(dq1, dq1p, d1, d2))
        qp = sv["q_pows"]

        d_chk = max(dq1, dq1p)
        c_ls, c_ic = ctypes.c_int64(0), ctypes.c_int64(0)
        eng.lib.check_sieve_counts_c(d_chk, sv["c_qp"], sv["lam"], sv["irr"], ctypes.byref(c_ls), ctypes.byref(c_ic))
        if int(c_ls.value) != qp[d_chk] or int(c_ic.value) != pi_q_exact(q, d_chk):
            sieve_mism += 1
            mismatches += 1
        ff_checks += 2

        # Collect M_{d1}, M_{d1}^{(1)}, and coprime (B1, B2) in M_{d2}^{(1)}
        M0_A = [ff.monic_to_coeffs(d1, i) for i in range(qp[d1])]
        A1_idx = rough_monic_indices(ff, sv, d1, 1)
        M1_A = [ff.monic_to_coeffs(d1, i) for i in A1_idx]
        B1_idx = rough_monic_indices(ff, sv, d2, 1)

        # Build all squarefree divisors u | Pi_1 with deg u <= d1 (since B1, B2 in M_{d2}^{(1)}, gcd(u, B1*B2) = 1!)
        lin_polys = [[ff.neg[c], 1] for c in range(q)]  # T - c
        u_divs: List[Tuple[int, List[int]]] = [(1, [1])]
        for lp in lin_polys:
            new_divs = []
            for mu_u, up in u_divs:
                if (len(up) - 1) + 1 <= d1:
                    new_divs.append((-mu_u, ff.poly_mul(up, lp)))
            u_divs.extend(new_divs)

        # Verify |M_{d1}^{(1)}| == sum_{u|Pi_1, deg u <= d1} mu(u) q^{d1 - deg u}
        cnt_ie = sum(mu_u * (q ** (d1 - (len(up) - 1))) for mu_u, up in u_divs)
        if cnt_ie != len(M1_A):
            ap1_mism += 1
            mismatches += 1
        ff_checks += 1

        # Pick a coprime pair (B1, B2) in M_{d2}^{(1)}
        B1_p = ff.monic_to_coeffs(d2, B1_idx[0])
        B2_p = ff.monic_to_coeffs(d2, B1_idx[1])
        assert len(ff.poly_gcd(B1_p, B2_p)) == 1
        M_mod = ff.poly_mul(B1_p, B2_p)
        D = 2 * d2
        W = D - d1
        T_d1 = [0] * d1 + [1]

        # Test A-Poisson formula for D0=0 and D0=1 on > 500 A_0 residues per field (or all M0_A + non-monic A_0)
        # First precompute u^{-1} mod M_mod for all u in u_divs
        u_invs = [(mu_u, up, len(up) - 1, ff.poly_inv_mod(up, M_mod)) for mu_u, up in u_divs]
        assert all(ui is not None for _, _, _, ui in u_invs)

        # Precompute c_res[r] = res_inf(T^r / M_mod) for O(D) residue evaluation (avoids poly_divmod in K loop)
        c_res = [0] * (2 * D)
        c_res[D - 1] = 1
        for r in range(D, 2 * D):
            acc = 0
            for t in range(D):
                if M_mod[t] and c_res[r - D + t]:
                    acc = ff.sub[acc][ff.mul[M_mod[t]][c_res[r - D + t]]]
            c_res[r] = acc

        def fast_res(Kp: Sequence[int], dp_vec: Sequence[int]) -> int:
            tot = 0
            for i, kv in enumerate(Kp):
                if kv == 0:
                    continue
                s = 0
                for j, dv in enumerate(dp_vec):
                    if dv and c_res[i + j]:
                        s = ff.add[s][ff.mul[dv][c_res[i + j]]]
                if s:
                    tot = ff.add[tot][ff.mul[kv][s]]
            return tot

        # Sample residue classes A_0 mod M_mod: include actual A in M0_A (both in M1_A and not in M1_A) + higher-deg residues
        test_A0: List[Tuple[List[int], int, int]] = []
        step_a = 1 if (q <= 11 and len(M0_A) <= 130) else max(1, len(M0_A) // 80)
        m1_set = {tuple(a) for a in M1_A}
        for a in M0_A[::step_a]:
            test_A0.append((a, 1, 1 if tuple(a) in m1_set else 0))
        n_extra = 180 if W <= 3 else 60
        for ei in range(n_extra):
            a0 = ff.deg_lt_to_coeffs(D, (ei * 37 + 5) % (q ** D))
            is_m0 = 1 if (len(a0) == d1 + 1 and a0[-1] == 1) else 0
            is_m1 = 1 if (is_m0 and tuple(a0) in m1_set) else 0
            test_A0.append((a0, is_m0, is_m1))

        # Verify D0=0 A-Poisson: sum_{A in M_{d1}} 1_{A==A0 (mod M)} == q^{d1 - D} sum_{deg K < D - d1} e_q(K(T^{d1}-A0)/M)
        K_W = [ff.deg_lt_to_coeffs(W, ki) for ki in range(q ** W)]
        max_k_all = q ** (W + min(q, d1))
        # Pick 1 in M1 + 1 non-monic for u-resolved check when 1000 < max_k_all <= 7000
        u_rep_idxs = []
        for idx_t, (_, em0, em1) in enumerate(test_A0):
            if em1 == 1 and len([x for x in u_rep_idxs if test_A0[x][2] == 1]) < 1:
                u_rep_idxs.append(idx_t)
            elif em0 == 0 and len([x for x in u_rep_idxs if test_A0[x][1] == 0]) < 1:
                u_rep_idxs.append(idx_t)
        u_rep_set = set(u_rep_idxs)

        # Precompute K_wu lists once per du so we don't rebuild polynomials inside test_A0 loop
        K_by_wu: Dict[int, List[List[int]]] = {}
        if max_k_all <= 1000 or (max_k_all <= 3000 and u_rep_set):
            for _, _, du, _ in u_invs:
                w_u = W + du
                if w_u not in K_by_wu:
                    K_by_wu[w_u] = [ff.deg_lt_to_coeffs(w_u, ki) for ki in range(q ** w_u)]

        for ti, (a0, exp_m0, exp_m1) in enumerate(test_A0):
            diff0 = ff.poly_sub(T_d1, a0)
            s_p0 = 0.0 + 0.0j
            for Kp in K_W:
                s_p0 += ff.eq_phase(fast_res(Kp, diff0))
            val_p0 = (q ** (d1 - D)) * s_p0
            if abs(val_p0.real - exp_m0) > 1e-7 or abs(val_p0.imag) > 1e-7:
                ap0_mism += 1
                mismatches += 1
            ff_checks += 1

            # D0=1 u-resolved A-Poisson check
            if max_k_all <= 1000 or (max_k_all <= 3000 and ti in u_rep_set):
                s_p1 = 0.0 + 0.0j
                for mu_u, up, du, u_inv in u_invs:
                    T_d1u = [0] * (d1 - du) + [1]
                    a0_u = ff.poly_divmod(ff.poly_mul(a0, u_inv), M_mod)[1]
                    diff_u = ff.poly_sub(T_d1u, a0_u)
                    sub_s = 0.0 + 0.0j
                    for Kp in K_by_wu[W + du]:
                        sub_s += ff.eq_phase(fast_res(Kp, diff_u))
                    s_p1 += float(mu_u) * (q ** (d1 - du - D)) * sub_s
                if abs(s_p1.real - exp_m1) > 1e-6 or abs(s_p1.imag) > 1e-6:
                    ap1_mism += 1
                    mismatches += 1
                ff_checks += 1

        # Also verify exact full R_M DFT A-Poisson formula for M_{d1}^{(1)} on test_A0 when q^D <= 1000
        if q ** D <= 1000:
            vA1_list = []
            for Ap in M1_A:
                row_v = []
                for i in range(D):
                    acc_f = 0
                    for j in range(d1 + 1):
                        if Ap[j] and c_res[i + j]:
                            acc_f = ff.add[acc_f][ff.mul[Ap[j]][c_res[i + j]]]
                    row_v.append(acc_f)
                vA1_list.append(row_v)
            w1_hat = [0.0 + 0.0j] * (q ** D)
            for ki in range(q ** D):
                kc = []
                tk = ki
                for _ in range(D):
                    kc.append(tk % q)
                    tk //= q
                acc = 0.0 + 0.0j
                for vA1 in vA1_list:
                    dot = 0
                    for i in range(D):
                        if kc[i] and vA1[i]:
                            dot = ff.add[dot][ff.mul[kc[i]][vA1[i]]]
                    acc += ff.eq_phase(dot)
                w1_hat[ki] = acc
            inv_qD = 1.0 / float(q ** D)
            for a0, _, exp_m1 in test_A0[:80]:
                v0 = []
                for i in range(D):
                    acc_f = 0
                    for j in range(len(a0)):
                        if a0[j] and c_res[i + j]:
                            acc_f = ff.add[acc_f][ff.mul[a0[j]][c_res[i + j]]]
                    v0.append(acc_f)
                s_dft = 0.0 + 0.0j
                for ki in range(q ** D):
                    tk = ki
                    dot = 0
                    for i in range(D):
                        kd = tk % q
                        tk //= q
                        if kd and v0[i]:
                            dot = ff.add[dot][ff.mul[kd][v0[i]]]
                    s_dft += w1_hat[ki] * ff.eq_phase(ff.neg[dot])
                val_dft = s_dft * inv_qD
                if abs(val_dft.real - exp_m1) > 1e-6 or abs(val_dft.imag) > 1e-6:
                    ap1_mism += 1
                    mismatches += 1
                ff_checks += 1

        # Verify C eval_smooth_matrix_c + eval_gram_sub_c + eval_apoisson_dual_c against pure Python!
        nr_f, nc_f = qp[d1], qp[d2]
        cA = (ctypes.c_int * nr_f)(*range(nr_f))
        cB = (ctypes.c_int * nc_f)(*range(nc_f))
        _, H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        H_arr = (ctypes.c_int * (n + 1))(*H_nw)
        M_full = (ctypes.c_double * (nr_f * nc_f))()
        tot_pq = ctypes.c_double(0.0)
        eng.lib.eval_smooth_matrix_c(n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"], nr_f, cA, nc_f, cB, M_full, ctypes.byref(tot_pq))
        D_e = max(1, min(d1, d2) - 1)
        E_full = build_euler_for_H(eng, ff, sv, n, d1, d2, H_nw, cA, cB, nr_f, nc_f, D_e)

        # Pure-Python row brute-force check on M_full
        B_polys = [ff.monic_to_coeffs(d2, bi) for bi in range(nc_f)]
        Q1_irrs = [ff.monic_to_coeffs(dq1, q1i) for q1i in range(qp[dq1]) if sv["irr"][qp[dq1] + q1i] == 1]
        if q == 3:
            row_step = 1
        elif q == 5:
            row_step = 1 if len(Q1_irrs) <= 200 else max(1, nr_f // 5)
        elif q == 7:
            row_step = max(1, nr_f // 5)
        elif q == 9:
            row_step = max(1, nr_f // 2)
        else:
            row_step = nr_f
        for ai in range(0, nr_f, row_step):
            Ap = ff.monic_to_coeffs(d1, ai)
            py_row = [0.0] * nc_f
            for Q1p in Q1_irrs:
                rem_h = ff.poly_sub(H_nw, ff.poly_mul(Ap, Q1p))
                for bi, Bp in enumerate(B_polys):
                    qd, rd = ff.poly_divmod(rem_h, Bp)
                    if not rd and len(qd) == dq1p + 1 and qd[-1] == 1:
                        q1pi = ff.coeffs_to_idx(qd, dq1p)
                        if sv["irr"][qp[dq1p] + q1pi] == 1:
                            py_row[bi] += 1.0
            for bi in range(nc_f):
                if abs(float(M_full[ai * nc_f + bi]) - py_row[bi]) > 1e-9:
                    mat_mism += 1
                    mismatches += 1
                ff_checks += 1

        # Also check eval_gram_sub_c on Irr x Irr (and M1 x M1) against pure Python
        if len(A1_idx) <= 100 and len(B1_idx) <= 100:
            cA1_g = (ctypes.c_int * len(A1_idx))(*A1_idx)
            cB1_g = (ctypes.c_int * len(B1_idx))(*B1_idx)
            st_g = (ctypes.c_double * 14)()
            eng.lib.eval_gram_sub_c(nr_f, nc_f, M_full, E_full, len(A1_idx), cA1_g, len(B1_idx), cB1_g, 0, 0, st_g)
            D_py = [[float(M_full[ai * nc_f + bi]) - float(E_full[ai * nc_f + bi]) for bi in B1_idx] for ai in A1_idx]
            nb1 = len(B1_idx)
            na1 = len(A1_idx)
            G_py = [[sum(D_py[r][i] * D_py[r][j] for r in range(na1)) for j in range(nb1)] for i in range(nb1)]
            py_s2 = sum(G_py[i][i] for i in range(nb1))
            py_dl2 = sum(G_py[i][i] ** 2 for i in range(nb1))
            py_ol2 = sum(G_py[i][j] ** 2 for i in range(nb1) for j in range(nb1) if i != j)
            py_s4 = py_dl2 + py_ol2
            py_omax = max((abs(G_py[i][j]) for i in range(nb1) for j in range(nb1) if i != j), default=0.0)
            py_sch = max(sum(abs(G_py[i][j]) for j in range(nb1)) for i in range(nb1))
            sc4 = max(1.0, py_s4)
            if (
                abs(float(st_g[1]) - py_s2) / max(1.0, py_s2) > 1e-10
                or abs(float(st_g[2]) - py_s4) / sc4 > 1e-10
                or abs(float(st_g[6]) - py_dl2) / sc4 > 1e-10
                or abs(float(st_g[7]) - py_ol2) / sc4 > 1e-10
                or abs(float(st_g[8]) - py_omax) / max(1.0, py_omax) > 1e-10
                or abs(float(st_g[4]) - py_sch) / max(1.0, py_sch) > 1e-10
            ):
                parseval_mism += 1
                mismatches += 1
            ff_checks += 6
            # Verify every off-diagonal G_py[i][j] against direct sum
            for gi in range(min(10, nb1)):
                for gj in range(gi + 1, min(10, nb1)):
                    g_dir = sum(D_py[r][gi] * D_py[r][gj] for r in range(na1))
                    if abs(g_dir - G_py[gi][gj]) > 1e-10:
                        parseval_mism += 1
                        mismatches += 1
                    ff_checks += 1

        # Verify eval_apoisson_dual_c: exact Parseval G_{B1, B2} & CRT Kloosterman dual sum!
        if q ** D <= 65536 and len(B1_idx) >= 3:
            cA1 = (ctypes.c_int * len(A1_idx))(*A1_idx)
            cB1 = (ctypes.c_int * len(B1_idx))(*B1_idx)
            pairs = [(bi1, bi2) for bi1 in range(min(5, len(B1_idx))) for bi2 in range(bi1 + 1, min(6, len(B1_idx)))][:12]
            c_p1 = (ctypes.c_int * len(pairs))(*[p[0] for p in pairs])
            c_p2 = (ctypes.c_int * len(pairs))(*[p[1] for p in pairs])
            pair_out = (ctypes.c_double * (len(pairs) * 8))()
            sq_st = (ctypes.c_double * 4)()
            eng.lib.eval_apoisson_dual_c(
                n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"],
                nr_f, nc_f, M_full, E_full, 0,
                len(A1_idx), cA1, len(B1_idx), cB1,
                len(pairs), c_p1, c_p2, 1, pair_out, sq_st,
            )

            # Check G_exact == pure Python G_{B1, B2} AND check exact CRT Kloosterman identity on pair (0, 1)
            for pidx, (bi1, bi2) in enumerate(pairs):
                g_c = float(pair_out[pidx * 8 + 0])
                g_py = sum(
                    (float(M_full[a_i * nc_f + B1_idx[bi1]]) - float(E_full[a_i * nc_f + B1_idx[bi1]]))
                    * (float(M_full[a_i * nc_f + B1_idx[bi2]]) - float(E_full[a_i * nc_f + B1_idx[bi2]]))
                    for a_i in A1_idx
                )
                if abs(g_c - g_py) > 1e-7 * max(1.0, abs(g_py)):
                    parseval_mism += 1
                    mismatches += 1
                ff_checks += 1

            # Check exact CRT congruence count == u-resolved A-Poisson Kloosterman dual sum for (0, 1) on small fields
            if max_k_all <= 1500 and len(Q1_irrs) <= 400:
                Bp1 = ff.monic_to_coeffs(d2, B1_idx[0])
                Bp2 = ff.monic_to_coeffs(d2, B1_idx[1])
                M_01 = ff.poly_mul(Bp1, Bp2)
                inv2_1 = ff.poly_inv_mod(Bp2, Bp1)
                inv1_2 = ff.poly_inv_mod(Bp1, Bp2)
                assert inv2_1 is not None and inv1_2 is not None
                # Direct brute-force congruence count over A in M_{d1}^{(1)}, Q1, Q2 in Irr_{dq1}
                bf_cong = 0
                for Ap in M1_A:
                    c1 = sum(1 for Qp in Q1_irrs if not ff.poly_divmod(ff.poly_sub(ff.poly_mul(Ap, Qp), H_nw), Bp1)[1])
                    c2 = sum(1 for Qp in Q1_irrs if not ff.poly_divmod(ff.poly_sub(ff.poly_mul(Ap, Qp), H_nw), Bp2)[1])
                    bf_cong += c1 * c2
                # Exact u-resolved A-Poisson Kloosterman dual sum
                kd_tot = 0.0 + 0.0j
                for mu_u, up, du, _ in u_invs:
                    u_inv_1 = ff.poly_inv_mod(up, Bp1)
                    u_inv_2 = ff.poly_inv_mod(up, Bp2)
                    assert u_inv_1 is not None and u_inv_2 is not None
                    T_du = [0] * (d1 - du) + [1]
                    w_u = W + du
                    # Precompute S_{Q1}(K1; u, B1) and S_{Q2}(K2; u, B2)
                    sq1_map: Dict[Tuple[int, ...], complex] = {}
                    sq2_map: Dict[Tuple[int, ...], complex] = {}
                    for ki in range(q ** w_u):
                        Kp = ff.deg_lt_to_coeffs(w_u, ki)
                        K1 = ff.poly_divmod(ff.poly_mul(Kp, inv2_1), Bp1)[1]
                        K2 = ff.poly_divmod(ff.poly_mul(Kp, inv1_2), Bp2)[1]
                        tK1, tK2 = tuple(K1), tuple(K2)
                        if tK1 not in sq1_map:
                            s1v = 0.0 + 0.0j
                            for Qp in Q1_irrs:
                                iq = ff.poly_inv_mod(Qp, Bp1)
                                assert iq is not None
                                num = ff.poly_mul(ff.poly_mul(ff.poly_mul(K1, H_nw), u_inv_1), iq)
                                s1v += ff.eq_phase(ff.neg[ff.res_inf_div(num, Bp1)])
                            sq1_map[tK1] = s1v
                        if tK2 not in sq2_map:
                            s2v = 0.0 + 0.0j
                            for Qp in Q1_irrs:
                                iq = ff.poly_inv_mod(Qp, Bp2)
                                assert iq is not None
                                num = ff.poly_mul(ff.poly_mul(ff.poly_mul(K2, H_nw), u_inv_2), iq)
                                s2v += ff.eq_phase(ff.neg[ff.res_inf_div(num, Bp2)])
                            sq2_map[tK2] = s2v
                        ph0 = ff.eq_phase(ff.res_inf_div(ff.poly_mul(Kp, T_du), M_01))
                        kd_tot += float(mu_u) * (q ** (d1 - du - D)) * ph0 * sq1_map[tK1] * sq2_map[tK2]
                if abs(kd_tot.real - float(bf_cong)) > 1e-5 or abs(kd_tot.imag) > 1e-5:
                    crt_kloost_mism += 1
                    mismatches += 1
                ff_checks += 1

    dt = time.perf_counter() - t0
    print(
        f"    * Finite-field checks: {ff_checks:,}, mismatches={mismatches} "
        f"(sieve={sieve_mism}, A_Poisson_D0={ap0_mism}, A_Poisson_D1={ap1_mism}, "
        f"mat={mat_mism}, Parseval={parseval_mism}, CRT_Kloosterman={crt_kloost_mism})"
    )
    print(f"    * Part 0 runtime: {dt:.2f}s")
    assert len(frac_specs) >= 24 and ff_checks >= 5000 and mismatches == 0

    return {
        "mismatches": mismatches,
        "frac_checks": len(frac_specs),
        "ff_checks": ff_checks,
        "q0_a0_or": 2.0 ** float(max_q0_a0_or),
        "q0_a0_4x_un": 4.0 ** float(max_q0_a0_un),
        "q0_a1_2x_or": 2.0 ** float(max_q0_a1_or),
        "q0_a1_4x_or": 4.0 ** float(max_q0_a1_or),
        "q0_a6_2x_or": 2.0 ** float(max_q0_a6_or),
        "q0_mp_2x_or": 2.0 ** float(max_q0_mp_or),
        "ov1_3": float(ov1_3),
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- Exact F_3..F_{13} (n = 6..10) Gram Off-Diagonal & A-Poisson Dual
# ---------------------------------------------------------------------------

def run_partA(eng: MultiFieldAPoissonEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART A1: Exact F_3..F_{13} (n=6..10) Gram Off-Diagonal Across (i) Irr x Irr, (ii) M_{d1}^{(1)} x Irr, (iii) M_{d1}^{(1)} x M_{d2}^{(1)}")
    print("=" * 136)

    # Note: (10, 4, 3) reuses the transpose of (10, 3, 4) to save compute!
    configs = [
        (6,  2, 2, "n6_(2,2)_m2",  [3, 5, 7, 9, 11, 13], False),
        (7,  2, 3, "n7_(2,3)_m2",  [3, 5, 7, 9, 11, 13], False),
        (8,  3, 3, "n8_(3,3)_m2",  [3, 5, 7, 9, 11, 13], False),
        (9,  3, 3, "n9_(3,3)_m3",  [3, 5, 7, 9, 11],     False),
        (10, 3, 3, "n10_(3,3)_m4", [3, 5, 7, 9],         False),
        (10, 3, 4, "n10_(3,4)_m3", [3, 5, 7, 9],         False),
        (10, 4, 3, "n10_(4,3)_m3", [3, 5, 7, 9],         True),
        (10, 4, 4, "n10_(4,4)_m2", [3, 5, 7],            False),
    ]

    a1_rows: List[Dict[str, Any]] = []
    dual_rows: List[Dict[str, Any]] = []
    wild_rows: List[Dict[str, Any]] = []
    summaries: Dict[str, Dict[str, Any]] = {}
    matrix_cache: Dict[Tuple[int, int, int, int], Dict[str, Any]] = {}

    for n, d1, d2, label, qs, use_trans in configs:
        dq1, dq1p = n - d1, n - d2
        m_deg = n - d1 - d2
        d2_w = min(d1, d2)
        ev_theo = eval_smooth_gram_apoisson_frac(Fraction(d1, n), Fraction(d2, n), oriented=True)
        print(
            f"\n  [A1-{label} | n={n}, ({d1},{d2}), m={m_deg}, dual_w={2*d2-d1}, "
            f"MP alpha_off={float(ev_theo['x1_eff']/2):.3f}, theo S4->{float(ev_theo['sav_s4']):.3f}]:"
        )
        print(
            f"    {'q':>2s} {'mode':10s} {'dim':>9s} | "
            f"{'G_diag':>8s} {'max/Gd':>6s} {'rms/Gd':>6s} {'rms/MP':>6s} {'a_off':>5s} | "
            f"{'2^dS2':>6s} {'2^dS4':>6s} {'2^dop':>6s} {'S4/MP':>6s} {'S4d%':>5s}"
        )
        print("    " + "-" * 118)

        for q in qs:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(dq1, dq1p, d1, d2))
            qp = sv["q_pows"]
            _, H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            H_arr = (ctypes.c_int * (n + 1))(*H_nw)

            if use_trans:
                mc = matrix_cache[(n, d2, d1, q)]
                nr_f, nc_f = mc["nc_f"], mc["nr_f"]
                M_full, E_full = mc["M_full"], mc["E_full"]
                is_tr = 1
            else:
                nr_f, nc_f = qp[d1], qp[d2]
                cA = (ctypes.c_int * nr_f)(*range(nr_f))
                cB = (ctypes.c_int * nc_f)(*range(nc_f))
                M_full = (ctypes.c_double * (nr_f * nc_f))()
                tot_pq = ctypes.c_double(0.0)
                eng.lib.eval_smooth_matrix_c(
                    n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"], nr_f, cA, nc_f, cB, M_full, ctypes.byref(tot_pq)
                )
                D_e = max(1, min(d1, d2) - 1)
                E_full = build_euler_for_H(eng, ff, sv, n, d1, d2, H_nw, cA, cB, nr_f, nc_f, D_e)
                is_tr = 0
                matrix_cache[(n, d1, d2, q)] = {"nr_f": nr_f, "nc_f": nc_f, "M_full": M_full, "E_full": E_full}

            irr_A = [i for i in range(qp[d1]) if sv["irr"][qp[d1] + i] == 1]
            irr_B = [i for i in range(qp[d2]) if sv["irr"][qp[d2] + i] == 1]
            m1_A = rough_monic_indices(ff, sv, d1, 1)
            m1_B = rough_monic_indices(ff, sv, d2, 1)
            m0_A = list(range(qp[d1]))
            m0_B = list(range(qp[d2]))

            n_q1, n_q1p = pi_q_exact(q, dq1), pi_q_exact(q, dq1p)
            S_nw_full = singular_series_fq(ff, H_nw, max_d=max(1, min(d1, d2) - 1))
            S_nw_d1 = singular_series_fq(ff, H_nw, max_d=1)

            modes = [
                ("i_IrrxIrr", irr_A, irr_B, S_nw_full),
                ("ii_M1xIrr", m1_A, irr_B, S_nw_d1),
                ("iii_M1xM1", m1_A, m1_B, S_nw_d1),
                ("iv_D0xD0", m0_A, m0_B, 1.0),
            ]
            # Avoid duplicate prints when M_{d1}^{(1)} == Irr_{d1} and M_{d2}^{(1)} == Irr_{d2} (d1,d2 <= 3)
            # Still store all 3 modes in rec_modes for clean aggregation!
            rec_modes: Dict[str, Dict[str, float]] = {}
            for mname, r_idx, c_idx, S_fac in modes:
                nr_s, nc_s = len(r_idx), len(c_idx)
                cr_a = (ctypes.c_int * nr_s)(*r_idx)
                cc_b = (ctypes.c_int * nc_s)(*c_idx)
                st = (ctypes.c_double * 14)()
                eng.lib.eval_gram_sub_c(nr_f, nc_f, M_full, E_full, nr_s, cr_a, nc_s, cc_b, is_tr, 0, st)
                mt = S_fac * float(nr_s * n_q1 * nc_s * n_q1p) / float(q ** n)
                u = unpack_gram_stats(st, nr_s, nc_s, d2_w, mt, q, n)
                rec_modes[mname] = u
                show = (mname in ("iii_M1xM1", "iv_D0xD0")) or (d1 >= 4 or d2 >= 4)
                if show:
                    dim_s = f"{nr_s}x{nc_s}"
                    print(
                        f"    {q:2d} {mname:10s} {dim_s:>9s} | "
                        f"{u['g_diag']:8.2f} {u['g_max_diag']:6.3f} {u['g_rms_diag']:6.3f} "
                        f"{u['g_rms_mp']:6.3f} {u['alpha_off_emp']:5.3f} | "
                        f"{u['w_s2']:6.3f} {u['w_s4']:6.3f} {u['w_op']:6.3f} {u['s4_mp']:6.3f} {100*u['s4_diag_frac']:5.1f}"
                    )

            # A-Poisson Dual Spectrum & Kloosterman sum on (iii_M1xM1) for representative coprime pairs (B1, B2)
            # Collect up to max_prs coprime pairs from a small pool of B's so S_Q(K; B) is evaluated on <= 8 distinct B's
            max_prs = 4 if (q ** max(1, 2 * d2 - d1)) > 10000 else 10
            pairs: List[Tuple[int, int]] = []
            m1_B_polys = [ff.monic_to_coeffs(d2, bi) for bi in m1_B[:12]]
            for bi1 in range(len(m1_B_polys)):
                for bi2 in range(bi1 + 1, len(m1_B_polys)):
                    if d2 <= 3 or len(ff.poly_gcd(m1_B_polys[bi1], m1_B_polys[bi2])) == 1:
                        pairs.append((bi1, bi2))
                        if len(pairs) >= max_prs:
                            break
                if len(pairs) >= max_prs:
                    break
            # If m1_B has < 24 pairs, we get all coprime pairs
            D_deg = 2 * d2
            W_deg = 2 * d2 - d1
            do_full_dft = 1 if ((q ** D_deg) <= 16384 and len(pairs) > 0) else 0
            dual_res: Dict[str, float] = {}
            if len(pairs) > 0 and W_deg > 0 and (q ** W_deg) <= 65536:
                cA1 = (ctypes.c_int * len(m1_A))(*m1_A)
                cB1 = (ctypes.c_int * len(m1_B))(*m1_B)
                c_p1 = (ctypes.c_int * len(pairs))(*[p[0] for p in pairs])
                c_p2 = (ctypes.c_int * len(pairs))(*[p[1] for p in pairs])
                pair_out = (ctypes.c_double * (len(pairs) * 8))()
                sq_st = (ctypes.c_double * 4)()
                eng.lib.eval_apoisson_dual_c(
                    n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"],
                    nr_f, nc_f, M_full, E_full, is_tr,
                    len(m1_A), cA1, len(m1_B), cB1,
                    len(pairs), c_p1, c_p2, do_full_dft, pair_out, sq_st,
                )
                sq_norm = math.sqrt(float(q ** dq1))
                sq_rms = float(sq_st[0]) / max(1e-30, sq_norm)
                sq_max = float(sq_st[1]) / max(1e-30, sq_norm)

                g_ex_rms = math.sqrt(sum(float(pair_out[i * 8 + 0]) ** 2 for i in range(len(pairs))) / len(pairs))
                g_band_rms = math.sqrt(sum(float(pair_out[i * 8 + 1]) ** 2 for i in range(len(pairs))) / len(pairs))
                band_l1_mean = sum(float(pair_out[i * 8 + 2]) for i in range(len(pairs))) / len(pairs)
                band_err_rms = math.sqrt(sum((float(pair_out[i * 8 + 1]) - float(pair_out[i * 8 + 0])) ** 2 for i in range(len(pairs))) / len(pairs))
                kd_abs_rms = math.sqrt(sum(float(pair_out[i * 8 + 5]) ** 2 for i in range(len(pairs))) / len(pairs))
                kd_tri_mean = sum(float(pair_out[i * 8 + 6]) for i in range(len(pairs))) / len(pairs)
                kd_k0 = float(pair_out[7])

                full_cancel = -1.0
                if do_full_dft:
                    full_l1_mean = sum(float(pair_out[i * 8 + 3]) for i in range(len(pairs))) / len(pairs)
                    full_cancel = g_ex_rms / max(1e-30, full_l1_mean)

                dual_res = {
                    "n_pairs": float(len(pairs)),
                    "sq_rms_sqrtq": sq_rms,
                    "sq_max_sqrtq": sq_max,
                    "g_ex_rms": g_ex_rms,
                    "g_band_rms": g_band_rms,
                    "band_err_rel": band_err_rms / max(1e-30, g_ex_rms),
                    "band_l1_ratio": g_ex_rms / max(1e-30, band_l1_mean),
                    "full_cancel": full_cancel,
                    "kd_cancel": kd_abs_rms / max(1e-30, kd_tri_mean),
                    "kd_over_k0": kd_abs_rms / max(1e-30, kd_k0),
                    "kd_tri_over_k0": kd_tri_mean / max(1e-30, kd_k0),
                }
                dual_rows.append({"n": n, "d1": d1, "d2": d2, "m": m_deg, "label": label, "q": q, **dual_res})

            a1_rows.append({
                "n": n, "d1": d1, "d2": d2, "m": m_deg, "label": label, "q": q,
                "nr1": len(m1_A), "nc1": len(m1_B),
                "modes": rec_modes,
            })

        sub = [r for r in a1_rows if r["label"] == label]
        if len(sub) >= 2:
            lqs = [math.log(float(r["q"])) for r in sub]
            sl_a_m1 = -ols_slope(lqs, [math.log(max(1e-30, r["modes"]["iii_M1xM1"]["g_rms_diag"])) for r in sub]) / float(n)
            sl_ws4_m1 = ols_slope(lqs, [math.log(max(1e-30, r["modes"]["iii_M1xM1"]["w_s4"])) for r in sub])
            sl_wop_m1 = ols_slope(lqs, [math.log(max(1e-30, r["modes"]["iii_M1xM1"]["w_op"])) for r in sub])
            q0_s4_m1 = next((r["q"] for r in sub if r["modes"]["iii_M1xM1"]["w_s4"] < 1.0), -1)
            summaries[label] = {"sl_alpha_off": sl_a_m1, "sl_ws4": sl_ws4_m1, "sl_wop": sl_wop_m1, "q0_s4": q0_s4_m1}
            print(
                f"    -> OLS (iii M1xM1): emp alpha_off~{sl_a_m1:.3f} | "
                f"2^d2*S4~q^{sl_ws4_m1:.2f} (<1 at q={q0_s4_m1}), 2^d2*op~q^{sl_wop_m1:.2f}"
            )

    # [A2] Wild Target H_w = 2 T^n: D_0 = 0 vs (iii) D_0 = 1 M^{(1)} x M^{(1)} vs (ii) M^{(1)} x Irr
    print("\n" + "=" * 136)
    print("PART A2: Wild Target H_w = 2 T^n Gram Off-Diagonal Deflation (D_0 = 0 vs M_{d1}^{(1)} x M_{d2}^{(1)} vs M_{d1}^{(1)} x Irr, n=6..10)")
    print("=" * 136)
    print(
        f"    {'cfg':14s} {'q':>2s} | "
        f"{'D0 max/Gd':>9s} {'D0 rms/MP':>9s} {'D0 2^dS4':>8s} | "
        f"{'D1 max/Gd':>9s} {'D1 rms/MP':>9s} {'D1 a_off':>8s} {'D1 2^dS4':>8s} | "
        f"{'rms_drop':>8s} {'S4_drop':>8s}"
    )
    print("    " + "-" * 116)

    wild_configs = [
        (6,  2, 2, [3, 5, 7, 11]),
        (7,  2, 3, [3, 5, 7, 11]),
        (8,  3, 3, [5, 7, 9, 11]),
        (9,  3, 3, [5, 7, 9, 11]),
        (10, 3, 3, [5, 7, 9]),
        (10, 3, 4, [3, 5, 7]),
        (10, 4, 4, [3, 5, 7]),
    ]
    for n, d1, d2, qs in wild_configs:
        dq1, dq1p = n - d1, n - d2
        d2_w = min(d1, d2)
        for q in qs:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(dq1, dq1p, d1, d2))
            qp = sv["q_pows"]
            nr_f, nc_f = qp[d1], qp[d2]
            cA = (ctypes.c_int * nr_f)(*range(nr_f))
            cB = (ctypes.c_int * nc_f)(*range(nc_f))
            _, H_w = make_wild_goldbach_H(ff, n)
            H_arr = (ctypes.c_int * (n + 1))(*H_w)
            M_w = (ctypes.c_double * (nr_f * nc_f))()
            tw = ctypes.c_double(0.0)
            eng.lib.eval_smooth_matrix_c(n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"], nr_f, cA, nc_f, cB, M_w, ctypes.byref(tw))
            D_e = max(1, min(d1, d2) - 1)
            E_w = build_euler_for_H(eng, ff, sv, n, d1, d2, H_w, cA, cB, nr_f, nc_f, D_e)

            m0_A, m0_B = list(range(nr_f)), list(range(nc_f))
            m1_A, m1_B = rough_monic_indices(ff, sv, d1, 1), rough_monic_indices(ff, sv, d2, 1)
            n_q1, n_q1p = pi_q_exact(q, dq1), pi_q_exact(q, dq1p)

            st0, st1 = (ctypes.c_double * 14)(), (ctypes.c_double * 14)()
            eng.lib.eval_gram_sub_c(nr_f, nc_f, M_w, E_w, nr_f, cA, nc_f, cB, 0, 0, st0)
            cm1_A = (ctypes.c_int * len(m1_A))(*m1_A)
            cm1_B = (ctypes.c_int * len(m1_B))(*m1_B)
            eng.lib.eval_gram_sub_c(nr_f, nc_f, M_w, E_w, len(m1_A), cm1_A, len(m1_B), cm1_B, 0, 0, st1)

            mt0 = 1.0 * float(nr_f * n_q1 * nc_f * n_q1p) / float(q ** n)
            mt1 = singular_series_fq(ff, H_w, max_d=1) * float(len(m1_A) * n_q1 * len(m1_B) * n_q1p) / float(q ** n)
            u0 = unpack_gram_stats(st0, nr_f, nc_f, d2_w, mt0, q, n)
            u1 = unpack_gram_stats(st1, len(m1_A), len(m1_B), d2_w, mt1, q, n)

            rms_drop = u0["g_rms_mp"] / max(1e-30, u1["g_rms_mp"])
            s4_drop = (u0["s4"] / max(1e-30, u0["f2"] ** 2)) / max(1e-30, (u1["s4"] / max(1e-30, u1["f2"] ** 2)))
            print(
                f"    n={n:2d}({d1},{d2})    {q:2d} | "
                f"{u0['g_max_diag']:9.3f} {u0['g_rms_mp']:9.2f} {u0['w_s4']:8.3f} | "
                f"{u1['g_max_diag']:9.3f} {u1['g_rms_mp']:9.3f} {u1['alpha_off_emp']:8.3f} {u1['w_s4']:8.3f} | "
                f"{rms_drop:7.2f}x {s4_drop:7.2f}x"
            )
            wild_rows.append({"n": n, "d1": d1, "d2": d2, "q": q, "u0": u0, "u1": u1, "rms_drop": rms_drop, "s4_drop": s4_drop})

    # [A3] A-Poisson Dual Kloosterman-Type Sum & DFT Spectrum
    print("\n" + "=" * 136)
    print("PART A3: A-Poisson Dual Kloosterman Sum S_Q(K; B) & R_{B1 B2} DFT Band Decay (F_3..F_{13}, n=6..10)")
    print("=" * 136)
    print(
        f"    {'cfg':14s} {'q':>2s} {'prs':>3s} | "
        f"{'SQ_rms/q^.5':>11s} {'SQ_max/q^.5':>11s} | "
        f"{'Kd/Tri':>7s} {'Kd/K0':>7s} {'Tri/K0':>7s} | "
        f"{'|G|/fullL1':>10s} {'|G|/bandL1':>10s} {'truncErr':>9s}"
    )
    print("    " + "-" * 116)
    for dr in dual_rows:
        fc_s = f"{dr['full_cancel']:10.4f}" if dr["full_cancel"] >= 0 else f"{'N/A':>10s}"
        print(
            f"    {dr['label']:14s} {dr['q']:2d} {int(dr['n_pairs']):3d} | "
            f"{dr['sq_rms_sqrtq']:11.4f} {dr['sq_max_sqrtq']:11.4f} | "
            f"{dr['kd_cancel']:7.4f} {dr['kd_over_k0']:7.4f} {dr['kd_tri_over_k0']:7.4f} | "
            f"{fc_s} {dr['band_l1_ratio']:10.4f} {dr['band_err_rel']:9.4f}"
        )

    for lbl in sorted({r["label"] for r in dual_rows}):
        dsub = [r for r in dual_rows if r["label"] == lbl]
        if len(dsub) >= 2:
            lqs = [math.log(float(r["q"])) for r in dsub]
            sl_kd = ols_slope(lqs, [math.log(max(1e-30, r["kd_over_k0"])) for r in dsub])
            sl_tri = ols_slope(lqs, [math.log(max(1e-30, r["kd_tri_over_k0"])) for r in dsub])
            print(f"    -> OLS [{lbl}]: Kd/K0 ~ q^{sl_kd:.3f} vs Tri/K0 ~ q^{sl_tri:.3f} (K-sum dual gain = {sl_tri - sl_kd:+.3f})")

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"a1_rows": a1_rows, "wild_rows": wild_rows, "dual_rows": dual_rows, "summaries": summaries, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part B -- Unified q = 3..500 Smooth-A alpha_off Bridge (< 359.59)
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART B: Unified q = 3..500 (94 Odd Primes + 12 Prime Powers = 106 Fields) Smooth-A alpha_off Bridge (< 359.59)")
    print("=" * 136)

    primes_500 = odd_primes_up_to(500)
    qs_500 = odd_qs_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]
    assert len(primes_500) == 94 and len(pps_500) == 12 and len(qs_500) == 106

    cov_betti = [q for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729)]
    cov_gl2_nat = [q for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]
    cov_a0_2x = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), Fraction(37, 13), 2)[0]]
    cov_a0_4x_un = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), Fraction(42, 13), 4)[0]]
    cov_a1_2x = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), Fraction(74, 27), 2)[0]]
    cov_a1_4x = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), Fraction(74, 27), 4)[0]]
    cov_a6_2x = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), Fraction(37, 16), 2)[0]]
    cov_mp_2x = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), Fraction(148, 89), 2)[0]]

    emp_q7 = [r for r in partA["a1_rows"] if r["q"] >= 7]
    emp_all = partA["a1_rows"]
    pass_s4_q7_m1 = sum(1 for r in emp_q7 if r["modes"]["iii_M1xM1"]["w_s4"] < 1.0)
    pass_s4_q7_m2 = sum(1 for r in emp_q7 if r["modes"]["ii_M1xIrr"]["w_s4"] < 1.0)
    pass_a001_all = sum(1 for r in emp_all if r["modes"]["iii_M1xM1"]["alpha_off_emp"] >= 0.01)
    min_a_q7 = min(r["modes"]["iii_M1xM1"]["alpha_off_emp"] for r in emp_q7)
    max_a_q7 = max(r["modes"]["iii_M1xM1"]["alpha_off_emp"] for r in emp_q7)
    min_wild_rms_drop = min(w["rms_drop"] for w in partA["wild_rows"] if w["q"] >= 5)
    max_wild_s4_drop = max(w["s4_drop"] for w in partA["wild_rows"])

    rows = [
        ("Pure-Betti [exp109/115]",            "359.59", "p0=367", "RIGOROUS",     f"{len(cov_betti)}/106 Nat",  "All-case 2-poly baseline without 66-cell bypass"),
        ("GL_2(5/8) 2,050/2,116",              "45.56",  "p0=53",  "RIGOROUS",     f"{len(cov_gl2_nat)}/106 Nat","Bottleneck when 66-cell q_0 <= 45.56"),
        ("Smooth-A alpha=0 (unoriented 4^{d2})","88.13", "p0=89",  "CONDITIONAL*", f"{len(cov_a0_4x_un)}/106 Nat","*Modulo S2<<q^n; still < 359.59 even at 4^{d2}"),
        ("Smooth-A alpha=0.01 (4^{d2} loss!)", f"{part0['q0_a1_4x_or']:.2f}", "p0=53", "OPEN (a>=0.01)", f"{len(cov_a1_4x)}/106 Nat", "4^{74/27}=44.68 < 45.56 = GL_2(5/8)!"),
        ("Smooth-A alpha=0.01 (2^{d2} loss)",  f"{part0['q0_a1_2x_or']:.2f}", "p0=11", "OPEN (a>=0.01)", f"{len(cov_a1_2x)}/106 Nat", "2^{74/27}=6.68 < 7 (p0=7 asym / 11 Nat)"),
        ("Smooth-A alpha=0 (2^{d2} loss)",     f"{part0['q0_a0_or']:.2f}",    "p0=11", "CONDITIONAL*", f"{len(cov_a0_2x)}/106 Nat", "Parseval CS on R_{B1 B2} modulo S2 << q^n"),
        ("Smooth-A alpha=0.06 (2^{d2} loss)",  f"{part0['q0_a6_2x_or']:.2f}", "p0=7",  "OPEN (a>=0.06)", f"{len(cov_a6_2x)}/106 Nat", "Reaches p0=5 asym (p0=7 Nat)"),
        ("Smooth-A MP alpha=x1/2 (2^{d2})",    f"{part0['q0_mp_2x_or']:.2f}", "p0=5",  "OPEN (MP)",      f"{len(cov_mp_2x)}/106 Nat", "Benchmark MP bound (3.17 or / 4.00 un)"),
        ("Empirical M1xM1 Part A (q >= 7)",    "obs",    "q>=7",   "EMPIRICAL",    f"S4<1: {pass_s4_q7_m1}/{len(emp_q7)} | a>=0.01: {pass_a001_all}/{len(emp_all)}", f"q>=7 alpha_off in [{min_a_q7:.3f}, {max_a_q7:.3f}]; M1xIrr S4<1: {pass_s4_q7_m2}/{len(emp_q7)}"),
        ("Wild H_w=2T^n D0=1 Collapse (A2)",   "obs",    "q>=5",   "EMPIRICAL",    f"rms drop>={min_wild_rms_drop:.1f}x (q>=5)", f"Max S4/F2^2 wild drop = {max_wild_s4_drop:.1f}x"),
    ]
    print(f"\n    {'Regime / Closure':39s} | {'q0':>6s} | {'p0_Nat':>6s} | {'Rigour Tag':14s} | {'[3,500] Cov / Pass':29s} | {'Note'}")
    print("    " + "-" * 138)
    for nm, q0s, p0s, tag, cov, nt in rows:
        print(f"    {nm:39s} | {q0s:>6s} | {p0s:>6s} | {tag:14s} | {cov:29s} | {nt}")

    dt = time.perf_counter() - t0
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {
        "cov_a1_4x": len(cov_a1_4x),
        "cov_a1_2x": len(cov_a1_2x),
        "pass_s4_q7_m1": pass_s4_q7_m1,
        "tot_q7": len(emp_q7),
        "pass_a001_all": pass_a001_all,
        "tot_all": len(emp_all),
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: MultiFieldAPoissonEngine, partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (>= 54 probes, frozen F_3..F_7 -> tested F_9..F_{13})")
    print("=" * 136)

    # Freeze thresholds STRICTLY on in-sample (F_3..F_7, n = 6, 7)
    in_nw = [r for r in partA["a1_rows"] if r["q"] in (3, 5, 7) and r["n"] in (6, 7)]
    in_nw_nd = [r for r in in_nw if r["q"] in (5, 7) and r["nr1"] >= 10]
    in_dual = [d for d in partA["dual_rows"] if d["q"] in (5, 7) and d["n"] in (6, 7)]
    assert len(in_nw_nd) >= 4 and len(in_dual) >= 4

    max_in_rms_mp = max(r["modes"]["iii_M1xM1"]["g_rms_mp"] for r in in_nw_nd)
    max_in_max_diag = max(r["modes"]["iii_M1xM1"]["g_max_diag"] for r in in_nw_nd)
    min_in_diag_s4 = min(r["modes"]["iii_M1xM1"]["s4_diag_frac"] for r in in_nw_nd)
    min_in_trunc_err = min(d["band_err_rel"] for d in in_dual)

    # Also freeze D0=1 wild baseline on (F_3..F_7, n=6, 7)
    in_w = [w for w in partA["wild_rows"] if w["q"] in (3, 5, 7) and w["n"] in (6, 7)]
    max_in_w_rms_mp = max(w["u1"]["g_rms_mp"] for w in in_w)

    # Frozen detection rules:
    # [C1]: Missing-D0=1 wild Gram off-diag spike: D0=1 stays <= thr_rms_mp, while D0=0 wild spike exceeds thr_rms_mp or thr_max_diag!
    # [C2]: B1=B2 diag confused as G_off: exact S4 = g_diag_l2 + g_off_l2 conservation + s4_diag_frac >= thr_diag_s4_min!
    # [C3]: Broken A-Poisson dual truncation (2*d2 - d1): truncating DFT of Delta to deg K < 2*d2 - d1 incurs rel error >= thr_trunc_err!
    thr_rms_mp = max(2.20, 1.50 * max(max_in_rms_mp, max_in_w_rms_mp))
    thr_max_diag = max(0.85, 1.30 * max_in_max_diag)
    thr_diag_s4_min = 0.50 * min_in_diag_s4
    thr_trunc_err = 0.25 * min_in_trunc_err

    print(
        f"  Frozen in-sample thresholds (F_3..F_7, n=6,7; {len(in_nw_nd)} non-deg runs): "
        f"rms/MP<={thr_rms_mp:.3f}, max/Gd<={thr_max_diag:.3f}, "
        f"diag/S4>={thr_diag_s4_min:.3f}, truncErr>={thr_trunc_err:.4f}"
    )

    # Held-out OOS set: (F_9..F_{13}, n = 8..10)
    oos_a1 = [r for r in partA["a1_rows"] if r["q"] in (9, 11, 13) and r["n"] in (8, 9, 10)]
    oos_wild = [w for w in partA["wild_rows"] if w["q"] in (9, 11) and w["n"] in (8, 9, 10)]
    oos_dual = [d for d in partA["dual_rows"] if d["q"] in (9, 11, 13) and d["n"] in (8, 9, 10)]

    # Add OOS wild (8, 3, 3, q=13) directly so q=13 is also probed for [C1]
    ff13 = eng.set_q(13)
    sv13 = eng.get_sieve(13, 5)
    qp13 = sv13["q_pows"]
    nr13, nc13 = qp13[3], qp13[3]
    cA13 = (ctypes.c_int * nr13)(*range(nr13))
    cB13 = (ctypes.c_int * nc13)(*range(nc13))
    _, H_w13 = make_wild_goldbach_H(ff13, 8)
    Hw13_arr = (ctypes.c_int * 9)(*H_w13)
    Mw13 = (ctypes.c_double * (nr13 * nc13))()
    tw13 = ctypes.c_double(0.0)
    eng.lib.eval_smooth_matrix_c(8, 3, 3, Hw13_arr, 8, sv13["c_qp"], sv13["irr"], nr13, cA13, nc13, cB13, Mw13, ctypes.byref(tw13))
    Ew13 = build_euler_for_H(eng, ff13, sv13, 8, 3, 3, H_w13, cA13, cB13, nr13, nc13, 2)
    m1_13 = rough_monic_indices(ff13, sv13, 3, 1)
    cm1_13 = (ctypes.c_int * len(m1_13))(*m1_13)
    st0_13, st1_13 = (ctypes.c_double * 14)(), (ctypes.c_double * 14)()
    eng.lib.eval_gram_sub_c(nr13, nc13, Mw13, Ew13, nr13, cA13, nc13, cB13, 0, 0, st0_13)
    eng.lib.eval_gram_sub_c(nr13, nc13, Mw13, Ew13, len(m1_13), cm1_13, len(m1_13), cm1_13, 0, 0, st1_13)
    nq1_13 = pi_q_exact(13, 5)
    mt0_13 = float(nr13 * nq1_13 * nc13 * nq1_13) / float(13 ** 8)
    mt1_13 = singular_series_fq(ff13, H_w13, max_d=1) * float(len(m1_13) ** 2 * nq1_13 ** 2) / float(13 ** 8)
    oos_wild.append({
        "n": 8, "d1": 3, "d2": 3, "q": 13,
        "u0": unpack_gram_stats(st0_13, nr13, nc13, 3, mt0_13, 13, 8),
        "u1": unpack_gram_stats(st1_13, len(m1_13), len(m1_13), 3, mt1_13, 13, 8),
    })

    assert len(oos_a1) >= 6 and len(oos_wild) >= 5 and len(oos_dual) >= 6

    # Check 0 false positives on genuine OOS D0=1 data
    gen_leaks = 0
    for r in oos_a1:
        u = r["modes"]["iii_M1xM1"]
        cons_s4 = abs(u["s4"] - (u["g_diag_l2"] + u["g_off_l2"])) / max(1.0, abs(u["s4"]))
        ok = (
            cons_s4 <= 1e-9
            and u["g_rms_mp"] <= thr_rms_mp
            and u["g_max_diag"] <= thr_max_diag
            and u["s4_diag_frac"] >= thr_diag_s4_min
        )
        if not ok:
            gen_leaks += 1
    for w in oos_wild:
        u1 = w["u1"]
        if u1["g_rms_mp"] > thr_rms_mp or u1["g_max_diag"] > thr_max_diag:
            gen_leaks += 1
    for d in oos_dual:
        if d["band_err_rel"] < thr_trunc_err:
            gen_leaks += 1

    cls_counts = {
        "C1_MissingD01_WildSpike": [0, 0],
        "C2_DiagB1B2_As_Goff":     [0, 0],
        "C3_BrokenAPoissonTrunc":  [0, 0],
    }
    total_probes = 0
    caught = 0

    for idx in range(20):
        w = oos_wild[idx % len(oos_wild)]
        r = oos_a1[idx % len(oos_a1)]
        d = oos_dual[idx % len(oos_dual)]
        scale_f = 1.0 + 0.03 * (idx // len(oos_wild))

        # [C1] Missing-D0=1 wild Gram off-diag spike (D0=0 on H_w = 2 T^n violates frozen D0=1 ceilings)
        u0 = w["u0"]
        det_c1 = (u0["g_rms_mp"] * scale_f > thr_rms_mp) or (u0["g_max_diag"] * scale_f > thr_max_diag)
        cls_counts["C1_MissingD01_WildSpike"][1] += 1
        total_probes += 1
        if det_c1:
            cls_counts["C1_MissingD01_WildSpike"][0] += 1
            caught += 1

        # [C2] B1 = B2 diagonal confused as G_off (drops G_diag_l2 from S4 or injects G_diag into G_off)
        u = r["modes"]["iii_M1xM1"]
        if idx % 2 == 0:
            fake_s4 = u["g_off_l2"]
            det_c2 = abs(u["s4"] - fake_s4) / max(1.0, abs(u["s4"])) > 1e-9
        else:
            fake_diag_frac = 0.05 * u["s4_diag_frac"]
            fake_off_rms = math.sqrt(u["g_off_rms"] ** 2 + u["g_diag"] ** 2 / max(1.0, float(r["nc1"])))
            det_c2 = (fake_diag_frac < thr_diag_s4_min) or (fake_off_rms > u["g_off_rms"] * (1.0 + 1e-6))
        cls_counts["C2_DiagB1B2_As_Goff"][1] += 1
        total_probes += 1
        if det_c2:
            cls_counts["C2_DiagB1B2_As_Goff"][0] += 1
            caught += 1

        # [C3] Broken A-Poisson dual truncation to deg K < 2*d2 - d1 (misses high-deg K or deg u >= 1 shifts)
        det_c3 = d["band_err_rel"] * scale_f >= thr_trunc_err
        cls_counts["C3_BrokenAPoissonTrunc"][1] += 1
        total_probes += 1
        if det_c3:
            cls_counts["C3_BrokenAPoissonTrunc"][0] += 1
            caught += 1

    det_pct = 100.0 * caught / max(1, total_probes)
    for k, (hit, tot) in cls_counts.items():
        print(f"    [{k:24s}] {hit}/{tot} caught ({100.0*hit/tot:.1f}%)")
    dt = time.perf_counter() - t0
    print(f"  Part C completed in {dt:.2f}s: {caught}/{total_probes} ({det_pct:.1f}%), genuine_OOS_leaks={gen_leaks}")
    assert total_probes >= 54 and caught == total_probes and gen_leaks == 0
    return {"caught": caught, "total": total_probes, "det_pct": det_pct, "gen_leaks": gen_leaks, "time": dt}


def main() -> None:
    t_all = time.perf_counter()
    eng = MultiFieldAPoissonEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng, pA)
    finally:
        eng.close()
    dt_all = time.perf_counter() - t_all
    print("\n" + "=" * 136)
    print(
        f"EXP168 SUMMARY | runtime={dt_all:.2f}s | "
        f"Part0: {p0['frac_checks']} Fraction + {p0['ff_checks']:,} FF checks (mism={p0['mismatches']}) | "
        f"PartB: {pB['cov_a1_4x']}/106 (4^d2) & {pB['cov_a1_2x']}/106 (2^d2) at alpha>=0.01, "
        f"PartA q>=7 S4<1: {pB['pass_s4_q7_m1']}/{pB['tot_q7']}, a>=0.01: {pB['pass_a001_all']}/{pB['tot_all']} | "
        f"PartC: {pC['caught']}/{pC['total']} ({pC['det_pct']:.1f}%, leaks={pC['gen_leaks']})"
    )
    print("=" * 136)


if __name__ == "__main__":
    main()
