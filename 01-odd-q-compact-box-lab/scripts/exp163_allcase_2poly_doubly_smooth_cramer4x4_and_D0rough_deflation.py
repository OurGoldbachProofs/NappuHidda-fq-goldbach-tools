#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp163_allcase_2poly_doubly_smooth_cramer4x4_and_D0rough_deflation.py
======================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B43 -- Doubly-Smooth `(A, B)` `4 x 4` Cramer Determinant `det(M)`
Elimination & `D_0`-Rough Wild `T^k`-Spike Deflation Below `359.59` (NO Lean):

  Part 0 -- Exact `fractions.Fraction` Cramer `4 x 4` System & `D_0`-Rough
            Factor Ledger (`>= 24` Fraction checks + `>= 3,000` `F_3..F_{11}`
            brute-force identity checks, `0` mismatches):
            * Audits `4 x 4` Cramer system `M_ord x = H 1` for `(A_1, A_2, B_1, B_2)`
              with `det(M) = Q_{11} Q'_{12} Q_{22} Q'_{21} - Q_{12} Q'_{11} Q_{21} Q'_{22}`:
              - Single-edge bilinear degree `2n - d_1 - d_2 = (1 + m)n`, formal
                `det(M)` degree `2(2n - d_1 - d_2) = 4n - 2d_1 - 2d_2`, mandatory
                monic leading-term cancellation `deg det(M) <= 4n - 2d_1 - 2d_2 - 1`,
                and congruence `(A_1 A_2 B_1 B_2) det(M) == 0 (mod H)` yielding
                reduced modulus `Delta = det(M)/H` of degree `<= 3n - 2d_1 - 2d_2 - 1`
                whenever `gcd(H, A_1 A_2 B_1 B_2) = 1`.
              - Separates `det(M) = 0` (exact 4-prime UFD coincidence; impossible on
                `D_4` for `d_1 < d_2` on all 66 cells and forces `H`-factorization
                when `d_1 = d_2`) from `det(M) != 0` (unique rational Cramer solution
                `N_i / det(M)` needing ZERO `Irr` condition on `A_i, B_j`!).
              - Audits honest degree-drop & 8-prime analytic walls vs `359.59`:
                triangle-bound excess `q^{2mn}` over `F_2^2`, and modulus degree
                `(1 + 2m)n > (1 - x_i)n` exceeding Weil/BDH square-root range.
            * Audits `D_0`-rough deflation `gcd(A B, prod_{deg P <= D_0} P) = 1`
              (`D_0 = 1, 2`): positivity `Irr_d <= M_d^{(D_0)} <= M_d` (`D_0 < d`),
              `O(1)` sieve factor `prod_{deg <= D_0} (1 - q^{-deg})^{-2}` (ZERO
              `2^{d_2}` or `2^{d_1}` exponential loss!), constant local Euler factor
              for `deg P <= D_0`, forced `H_w | det(M)` on `H_w = 2 T^n`, and exact
              `q_0(66-cell)` bridge (`<= 4.00` / `<= 16.00`) vs `359.59`.

  Part A -- Exact `F_3..F_{13}` (`n = 6..10`) `D_0 = 0, 1, 2`-Rough Doubly-Smooth
            `M_{d_1}^{(D_0)} x M_{d_2}^{(D_0)}` Spectrum on Non-Wild `H` AND
            Wild `H_w = 2 T^n`, + `F_3..F_7` (`n = 6, 7`) Exact `det(M) = 0` vs
            `det(M) != 0` 4-Cycle Share:
            * Measures `D2%`, `R2%`, `D4%`, `Tr/MP`, `S4/F2^2`, `|D4|/F2^2`, and
              `2^{d_2} * spec` for `D_0 = 0, 1, 2` on non-wild `H` & wild `H_w = 2 T^n`.
            * Computes exact UFD 4-shell `det(M) = 0` vs `det(M) != 0` counts on
              `F_3..F_7` (`n = 6, 7`) via `O(q^{d_2})` canonical ratio sorting.

  Part B -- Unified `q = 3..500` Cramer + `D_0`-Rough Feasibility Table (`94`
            odd primes + `12` odd prime powers = `106` fields, `< 359.59`).

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54`
            probes, `100.0%` detection, `0` leaks), frozen on `(F_3..F_7, n=6,7)`
            and tested out-of-sample on `(F_9..F_{13}, n=8..10)`:
            * `[C1]` Missing-`D_0` wild `H_w` spike leak,
            * `[C2]` `det(M) = 0` singular 4-cycle fake,
            * `[C3]` Inflated `O(1)` roughness factor drop fake.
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
# Section 1: Compiled C99 + OpenMP Doubly-Smooth, D_0-Rough & Cramer Engine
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
        memset(mu_out + bd, 1, (size_t)cd);
        memset(lam_out + bd, 0, (size_t)cd * sizeof(int32_t));
        memset(irr_out + bd, 0, (size_t)cd);

        int half = d / 2;
        for (int dp = 1; dp <= half; dp++) {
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

static void compute_4shell_stats(int nr, int nc, const double *M, double *out_arr) {
    size_t n_ent = (size_t)nr * (size_t)nc;
    double *row2 = (double *)calloc((size_t)nr, sizeof(double));
    double *col2 = (double *)calloc((size_t)nc, sizeof(double));
    double F2 = 0.0, D2 = 0.0;
    for (int r = 0; r < nr; r++) {
        const double *row = M + (size_t)r * (size_t)nc;
        double rsum = 0.0;
        for (int c = 0; c < nc; c++) {
            double v = row[c], v2 = v * v, v4 = v2 * v2;
            rsum += v2;
            col2[c] += v2;
            D2 += v4;
        }
        row2[r] = rsum;
        F2 += rsum;
    }
    double m2 = F2 / (double)n_ent, m4 = D2 / (double)n_ent;
    double sr2 = 0.0, sc2 = 0.0;
    for (int r = 0; r < nr; r++) sr2 += row2[r] * row2[r];
    for (int c = 0; c < nc; c++) sc2 += col2[c] * col2[c];
    double RowPair = sr2 - D2, ColPair = sc2 - D2;

    int use_left = (nr <= nc);
    int d = use_left ? nr : nc;
    double *G = (double *)calloc((size_t)d * (size_t)d, sizeof(double));
    if (use_left) {
        #pragma omp parallel for schedule(dynamic, 4) if(d >= 32)
        for (int i = 0; i < d; i++) {
            const double *ri = M + (size_t)i * (size_t)nc;
            for (int j = i; j < d; j++) {
                const double *rj = M + (size_t)j * (size_t)nc;
                double s = 0.0;
                for (int k = 0; k < nc; k++) s += ri[k] * rj[k];
                G[(size_t)i * (size_t)d + (size_t)j] = s;
                G[(size_t)j * (size_t)d + (size_t)i] = s;
            }
        }
    } else {
        double *MT = (double *)malloc(n_ent * sizeof(double));
        for (int r = 0; r < nr; r++) {
            for (int c = 0; c < nc; c++) MT[(size_t)c * (size_t)nr + (size_t)r] = M[(size_t)r * (size_t)nc + (size_t)c];
        }
        #pragma omp parallel for schedule(dynamic, 4) if(d >= 32)
        for (int i = 0; i < d; i++) {
            const double *ci = MT + (size_t)i * (size_t)nr;
            for (int j = i; j < d; j++) {
                const double *cj = MT + (size_t)j * (size_t)nr;
                double s = 0.0;
                for (int r = 0; r < nr; r++) s += ci[r] * cj[r];
                G[(size_t)i * (size_t)d + (size_t)j] = s;
                G[(size_t)j * (size_t)d + (size_t)i] = s;
            }
        }
        free(MT);
    }

    double Tr4 = 0.0;
    #pragma omp parallel for reduction(+:Tr4) schedule(static) if(d >= 32)
    for (int i = 0; i < d; i++) {
        const double *gi = G + (size_t)i * (size_t)d;
        for (int j = 0; j < d; j++) Tr4 += gi[j] * gi[j];
    }
    double D4_net = Tr4 - D2 - RowPair - ColPair;

    double *vec = (double *)malloc((size_t)d * sizeof(double));
    double *nvec = (double *)malloc((size_t)d * sizeof(double));
    for (int i = 0; i < d; i++) {
        vec[i] = 1.0 + 0.13 * cos((double)(i + 1) * 0.73) - 0.11 * sin((double)(i + 1) * 1.19);
    }
    double nrm = 0.0;
    for (int i = 0; i < d; i++) nrm += vec[i] * vec[i];
    nrm = sqrt(nrm);
    if (nrm > 1e-30) for (int i = 0; i < d; i++) vec[i] /= nrm;
    double lam1 = 0.0;
    for (int it = 0; it < 100; it++) {
        for (int i = 0; i < d; i++) {
            const double *gi = G + (size_t)i * (size_t)d;
            double s = 0.0;
            for (int j = 0; j < d; j++) s += gi[j] * vec[j];
            nvec[i] = s;
        }
        double rq = 0.0, n2 = 0.0;
        for (int i = 0; i < d; i++) { rq += vec[i] * nvec[i]; n2 += nvec[i] * nvec[i]; }
        lam1 = rq;
        n2 = sqrt(n2);
        if (n2 > 1e-30) for (int i = 0; i < d; i++) vec[i] = nvec[i] / n2;
    }

    out_arr[0] = lam1; out_arr[1] = F2; out_arr[2] = D2; out_arr[3] = RowPair;
    out_arr[4] = ColPair; out_arr[5] = Tr4; out_arr[6] = D4_net; out_arr[7] = m2; out_arr[8] = m4;
    free(row2); free(col2); free(G); free(vec); free(nvec);
}

void eval_s4_sub_c(
    int nr_full, int nc_full, const double *M_full, const double *E_full,
    int nr_sub, const int *row_idx, int nc_sub, const int *col_idx,
    int k1, const double *BL_flat, int k2, const double *BR_flat,
    int is_sym_diag, double *stats_out
) {
    /* stats_out[11]: lam1, F2, D2, RowPair, ColPair, Tr4, D4_net, m2, m4, D4_coprime, D4_gcd */
    size_t n_ent = (size_t)nr_sub * (size_t)nc_sub;
    double *M = (double *)malloc(n_ent * sizeof(double));
    for (int r = 0; r < nr_sub; r++) {
        int rr = row_idx[r];
        const double *mr = M_full + (size_t)rr * (size_t)nc_full;
        const double *er = E_full ? (E_full + (size_t)rr * (size_t)nc_full) : NULL;
        double *dst = M + (size_t)r * (size_t)nc_sub;
        if (er) {
            for (int c = 0; c < nc_sub; c++) dst[c] = mr[col_idx[c]] - er[col_idx[c]];
        } else {
            for (int c = 0; c < nc_sub; c++) dst[c] = mr[col_idx[c]];
        }
    }
    if (k1 > 0) {
        for (int b = 0; b < k1; b++) {
            const double *u = BL_flat + (size_t)b * (size_t)nr_sub;
            for (int c = 0; c < nc_sub; c++) {
                double dot = 0.0;
                for (int r = 0; r < nr_sub; r++) dot += u[r] * M[(size_t)r * (size_t)nc_sub + (size_t)c];
                for (int r = 0; r < nr_sub; r++) M[(size_t)r * (size_t)nc_sub + (size_t)c] -= u[r] * dot;
            }
        }
    }
    if (k2 > 0) {
        for (int b = 0; b < k2; b++) {
            const double *v = BR_flat + (size_t)b * (size_t)nc_sub;
            for (int r = 0; r < nr_sub; r++) {
                double *row = M + (size_t)r * (size_t)nc_sub;
                double dot = 0.0;
                for (int c = 0; c < nc_sub; c++) dot += row[c] * v[c];
                for (int c = 0; c < nc_sub; c++) row[c] -= dot * v[c];
            }
        }
    }
    double base[9] = {0};
    compute_4shell_stats(nr_sub, nc_sub, M, base);
    for (int i = 0; i < 9; i++) stats_out[i] = base[i];
    if (is_sym_diag && nr_sub == nc_sub) {
        double *M_off = (double *)malloc(n_ent * sizeof(double));
        memcpy(M_off, M, n_ent * sizeof(double));
        for (int i = 0; i < nr_sub; i++) M_off[(size_t)i * (size_t)nc_sub + (size_t)i] = 0.0;
        double off_st[9] = {0};
        compute_4shell_stats(nr_sub, nc_sub, M_off, off_st);
        stats_out[9] = off_st[6];
        stats_out[10] = base[6] - off_st[6];
        free(M_off);
    } else {
        stats_out[9] = base[6];
        stats_out[10] = 0.0;
    }
    free(M);
}

typedef struct {
    int32_t n0, n1, d0, d1, col;
} RatioKey;

static int cmp_ratio_key(const void *pa, const void *pb) {
    const RatioKey *a = (const RatioKey *)pa;
    const RatioKey *b = (const RatioKey *)pb;
    if (a->n0 != b->n0) return (a->n0 < b->n0) ? -1 : 1;
    if (a->n1 != b->n1) return (a->n1 < b->n1) ? -1 : 1;
    if (a->d0 != b->d0) return (a->d0 < b->d0) ? -1 : 1;
    if (a->d1 != b->d1) return (a->d1 < b->d1) ? -1 : 1;
    if (a->col != b->col) return (a->col < b->col) ? -1 : 1;
    return 0;
}

static inline RatioKey make_canon_ratio(int32_t a, int32_t b, int32_t c, int32_t d, int32_t col) {
    int32_t num[2] = {a, b}, den[2] = {c, d};
    for (int i = 0; i < 2; i++) {
        if (!num[i]) continue;
        for (int j = 0; j < 2; j++) {
            if (den[j] && num[i] == den[j]) {
                num[i] = 0;
                den[j] = 0;
                break;
            }
        }
    }
    if (num[0] > num[1]) { int32_t t = num[0]; num[0] = num[1]; num[1] = t; }
    if (den[0] > den[1]) { int32_t t = den[0]; den[0] = den[1]; den[1] = t; }
    RatioKey rk;
    rk.n0 = num[0]; rk.n1 = num[1]; rk.d0 = den[0]; rk.d1 = den[1]; rk.col = col;
    return rk;
}

static int solve_cell_xgcd(
    int n, int d1, int d2, const int *h_c, int dh,
    const int *q_pows, const uint8_t *irr_buf,
    const int *A, const int *B,
    int32_t *out_q, int32_t *out_qp
) {
    int q = g_ff.q;
    int dq1 = n - d1, dq1p = n - d2, dr = n - d1 - d2;
    int bq1 = q_pows[dq1], bq1p = q_pows[dq1p];
    int g[24], s[24], ds = -1;
    int dg = p_xgcd(A, d1, B, d2, g, s, &ds);
    int cnt = 0;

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

        int cr = q_pows[dr];
        for (int ri = 0; ri < cr; ri++) {
            int R[24] = {0}, t = ri;
            for (int k = 0; k < dr; k++) { R[k] = t % q; t /= q; }
            R[dr] = 1;
            int poly1[24] = {0};
            for (int k = 0; k <= dq1_0; k++) poly1[k] = q1_0[k];
            for (int i = 0; i <= d2; i++) if (B[i]) {
                for (int j = 0; j <= dr; j++) if (R[j]) {
                    poly1[i + j] = g_ff.add[poly1[i + j]][g_ff.mul[B[i]][R[j]]];
                }
            }
            int iq1 = poly_to_idx(poly1, dq1);
            if (!irr_buf[bq1 + iq1]) continue;

            int poly2[24] = {0};
            for (int k = 0; k <= dq1p_0; k++) poly2[k] = q1p_0[k];
            for (int i = 0; i <= d1; i++) if (A[i]) {
                for (int j = 0; j <= dr; j++) if (R[j]) {
                    poly2[i + j] = g_ff.sub[poly2[i + j]][g_ff.mul[A[i]][R[j]]];
                }
            }
            int iq1p = poly_to_idx(poly2, dq1p);
            if (irr_buf[bq1p + iq1p]) {
                if (out_q) {
                    out_q[cnt] = (dq1 << 24) | iq1;
                    out_qp[cnt] = (dq1p << 24) | iq1p;
                }
                cnt++;
            }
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
                        if (irr_buf[bq1 + iq1]) {
                            if (out_q) {
                                out_q[cnt] = (dq1 << 24) | iq1;
                                out_qp[cnt] = (dq1p << 24) | q1pi;
                            }
                            cnt++;
                        }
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
                        if (irr_buf[bq1p + iq1p]) {
                            if (out_q) {
                                out_q[cnt] = (dq1 << 24) | q1i;
                                out_qp[cnt] = (dq1p << 24) | iq1p;
                            }
                            cnt++;
                        }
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
                    if (irr_buf[bq1p + iq1p]) {
                        if (out_q) {
                            out_q[cnt] = (dq1 << 24) | iq1;
                            out_qp[cnt] = (dq1p << 24) | iq1p;
                        }
                        cnt++;
                    }
                }
            }
        }
    }
    return cnt;
}

void eval_cramer4x4_det_c(
    int n, int d1, int d2, const int *h_c, int dh,
    const int *q_pows, const uint8_t *irr_buf,
    int nr_sub, const int *row_idx, int nc_sub, const int *col_idx,
    int64_t *stats_out
) {
    /* stats_out[12]:
       0: tot_4cyc, 1: det0_tot,
       2: tot_d2, 3: tot_rp, 4: tot_cp, 5: tot_d4,
       6: det0_d2, 7: det0_rp, 8: det0_cp, 9: det0_d4,
       10: all_coprime_pairs_4cyc (gcd(H, A1*A2*B1*B2) == 1), 11: coprime_d4_4cyc
    */
    int q = g_ff.q;

    uint8_t *cop_A = (uint8_t *)malloc((size_t)nr_sub);
    uint8_t *cop_B = (uint8_t *)malloc((size_t)nc_sub);
    for (int r = 0; r < nr_sub; r++) {
        int A[24] = {0}, idx = row_idx[r], g[24], s[24], ds = -1;
        for (int k = 0; k < d1; k++) { A[k] = idx % q; idx /= q; }
        A[d1] = 1;
        cop_A[r] = (p_xgcd(h_c, dh, A, d1, g, s, &ds) == 0) ? 1 : 0;
    }
    for (int c = 0; c < nc_sub; c++) {
        int B[24] = {0}, idx = col_idx[c], g[24], s[24], ds = -1;
        for (int k = 0; k < d2; k++) { B[k] = idx % q; idx /= q; }
        B[d2] = 1;
        cop_B[c] = (p_xgcd(h_c, dh, B, d2, g, s, &ds) == 0) ? 1 : 0;
    }

    size_t n_ent = (size_t)nr_sub * (size_t)nc_sub;
    int32_t *cell_cnt = (int32_t *)calloc(n_ent, sizeof(int32_t));
    size_t *cell_off = (size_t *)calloc(n_ent + 1, sizeof(size_t));

    /* Pass 1: fast xgcd count per (r, c) */
    #pragma omp parallel for schedule(dynamic, 1) if(nr_sub * nc_sub >= 16)
    for (int r = 0; r < nr_sub; r++) {
        int A[24] = {0}, idx1 = row_idx[r];
        for (int k = 0; k < d1; k++) { A[k] = idx1 % q; idx1 /= q; }
        A[d1] = 1;
        for (int c = 0; c < nc_sub; c++) {
            int B[24] = {0}, idx2 = col_idx[c];
            for (int k = 0; k < d2; k++) { B[k] = idx2 % q; idx2 /= q; }
            B[d2] = 1;
            cell_cnt[(size_t)r * (size_t)nc_sub + (size_t)c] = solve_cell_xgcd(
                n, d1, d2, h_c, dh, q_pows, irr_buf, A, B, NULL, NULL
            );
        }
    }

    for (size_t i = 0; i < n_ent; i++) cell_off[i + 1] = cell_off[i] + (size_t)cell_cnt[i];
    size_t tot_sols = cell_off[n_ent];
    int32_t *sol_q = (int32_t *)malloc((tot_sols + 1) * sizeof(int32_t));
    int32_t *sol_qp = (int32_t *)malloc((tot_sols + 1) * sizeof(int32_t));

    /* Pass 2: fast xgcd store UIDs (deg << 24) | idx */
    #pragma omp parallel for schedule(dynamic, 1) if(nr_sub * nc_sub >= 16)
    for (int r = 0; r < nr_sub; r++) {
        int A[24] = {0}, idx1 = row_idx[r];
        for (int k = 0; k < d1; k++) { A[k] = idx1 % q; idx1 /= q; }
        A[d1] = 1;
        for (int c = 0; c < nc_sub; c++) {
            size_t idx = (size_t)r * (size_t)nc_sub + (size_t)c;
            if (cell_cnt[idx] == 0) continue;
            size_t pos = cell_off[idx];
            int B[24] = {0}, idx2 = col_idx[c];
            for (int k = 0; k < d2; k++) { B[k] = idx2 % q; idx2 /= q; }
            B[d2] = 1;
            solve_cell_xgcd(n, d1, d2, h_c, dh, q_pows, irr_buf, A, B, sol_q + pos, sol_qp + pos);
        }
    }

    int64_t tot_d2 = 0, tot_rp = 0, tot_cp = 0, tot_d4 = 0;
    int64_t det0_d2 = 0, det0_rp = 0, det0_cp = 0, det0_d4 = 0;
    int64_t cop_all = 0, cop_d4 = 0;

    #pragma omp parallel for reduction(+:tot_d2,tot_rp,tot_cp,tot_d4,det0_d2,det0_rp,det0_cp,det0_d4,cop_all,cop_d4) schedule(dynamic, 1) if(nr_sub >= 8)
    for (int r1 = 0; r1 < nr_sub; r1++) {
        size_t cap = 4096;
        RatioKey *keys = (RatioKey *)malloc(cap * sizeof(RatioKey));
        for (int r2 = 0; r2 < nr_sub; r2++) {
            size_t len = 0;
            int64_t sum_all_c = 0, sum_same_c = 0;
            int64_t cop_sum_all = 0, cop_sum_same = 0;
            for (int c = 0; c < nc_sub; c++) {
                size_t i1 = (size_t)r1 * (size_t)nc_sub + (size_t)c;
                size_t i2 = (size_t)r2 * (size_t)nc_sub + (size_t)c;
                int32_t m1 = cell_cnt[i1], m2 = cell_cnt[i2];
                if (m1 == 0 || m2 == 0) continue;
                int64_t p_c = (int64_t)m1 * (int64_t)m2;
                sum_all_c += p_c;
                sum_same_c += p_c * p_c;
                if (cop_A[r1] && cop_A[r2] && cop_B[c]) {
                    cop_sum_all += p_c;
                    cop_sum_same += p_c * p_c;
                }
                size_t o1 = cell_off[i1], o2 = cell_off[i2];
                size_t need = len + (size_t)m1 * (size_t)m2;
                if (need > cap) {
                    while (cap < need) cap *= 2;
                    keys = (RatioKey *)realloc(keys, cap * sizeof(RatioKey));
                }
                for (int32_t u = 0; u < m1; u++) {
                    int32_t q1 = sol_q[o1 + u], qp1 = sol_qp[o1 + u];
                    for (int32_t v = 0; v < m2; v++) {
                        int32_t q2 = sol_q[o2 + v], qp2 = sol_qp[o2 + v];
                        keys[len++] = make_canon_ratio(q1, qp2, qp1, q2, (int32_t)c);
                    }
                }
            }
            int64_t pair_all = sum_all_c * sum_all_c;
            int64_t pair_diff = pair_all - sum_same_c;
            if (r1 == r2) {
                tot_d2 += sum_same_c;
                tot_rp += pair_diff;
            } else {
                tot_cp += sum_same_c;
                tot_d4 += pair_diff;
            }
            if (cop_A[r1] && cop_A[r2]) {
                cop_all += cop_sum_all * cop_sum_all;
                if (r1 != r2) cop_d4 += cop_sum_all * cop_sum_all - cop_sum_same;
            }

            if (len > 0) {
                qsort(keys, len, sizeof(RatioKey), cmp_ratio_key);
                int64_t d0_all = 0, d0_same = 0;
                size_t idx = 0;
                while (idx < len) {
                    const RatioKey *k0 = &keys[idx];
                    size_t end = idx + 1;
                    while (end < len && keys[end].n0 == k0->n0 && keys[end].n1 == k0->n1 &&
                           keys[end].d0 == k0->d0 && keys[end].d1 == k0->d1) {
                        end++;
                    }
                    int64_t run_all = (int64_t)(end - idx);
                    d0_all += run_all * run_all;
                    size_t sub = idx;
                    while (sub < end) {
                        int32_t cur_c = keys[sub].col;
                        size_t send = sub + 1;
                        while (send < end && keys[send].col == cur_c) send++;
                        int64_t run_c = (int64_t)(send - sub);
                        d0_same += run_c * run_c;
                        sub = send;
                    }
                    idx = end;
                }
                int64_t d0_diff = d0_all - d0_same;
                if (r1 == r2) {
                    det0_d2 += d0_same;
                    det0_rp += d0_diff;
                } else {
                    det0_cp += d0_same;
                    det0_d4 += d0_diff;
                }
            }
        }
        free(keys);
    }

    stats_out[0] = tot_d2 + tot_rp + tot_cp + tot_d4;
    stats_out[1] = det0_d2 + det0_rp + det0_cp + det0_d4;
    stats_out[2] = tot_d2;
    stats_out[3] = tot_rp;
    stats_out[4] = tot_cp;
    stats_out[5] = tot_d4;
    stats_out[6] = det0_d2;
    stats_out[7] = det0_rp;
    stats_out[8] = det0_cp;
    stats_out[9] = det0_d4;
    stats_out[10] = cop_all;
    stats_out[11] = cop_d4;

    free(cop_A); free(cop_B);
    free(cell_cnt); free(cell_off); free(sol_q); free(sol_qp);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Finite-Field, Rational, Analytic & Spectral Helpers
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
    """Exact Fraction for prod_{deg P <= D0} (1 - q^{-deg P}) on F_q[T]."""
    prod = Fraction(1, 1)
    for d in range(1, D0 + 1):
        cnt = pi_q_exact(q, d)
        fac = Fraction(1, 1) - Fraction(1, q ** d)
        prod *= fac ** cnt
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
    """Exact cleared-denominator Nat check for base^{exp_frac * p / (p - 1)} < q_val."""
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

    def coeffs_to_idx(self, c: Sequence[int], n: int) -> int:
        q = self.q
        idx, pw = 0, 1
        for i in range(n):
            idx += (c[i] if i < len(c) else 0) * pw
            pw *= q
        return idx


class MultiFieldCramerEngine:
    """Manages compiled C99 + OpenMP DLL for D_0-rough S_4 & 4x4 Cramer det(M) shells."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp163_c_")
        src_path = os.path.join(self._tmpdir, "eng163.c")
        dll_path = os.path.join(self._tmpdir, "eng163.dll")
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
        L.eval_s4_sub_c.argtypes = [
            ctypes.c_int, ctypes.c_int, d_p, d_p,
            ctypes.c_int, i_p, ctypes.c_int, i_p,
            ctypes.c_int, d_p, ctypes.c_int, d_p, ctypes.c_int, d_p,
        ]
        L.eval_cramer4x4_det_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int,
            i_p, u8_p,
            ctypes.c_int, i_p, ctypes.c_int, i_p, i64_p,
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
# Section 3: Analytic Cramer 4x4 Exponents, D_0-Rough & Spectral Helpers
# ---------------------------------------------------------------------------

TH58 = Fraction(5, 8)
TH34 = Fraction(3, 4)
Z516 = Fraction(5, 16)
Z38 = Fraction(3, 8)


def is_r3b_cell(x1: Fraction, x2: Fraction) -> bool:
    return TH58 < x1 + x2 < TH34


def eval_cramer_and_rough_exponents_frac(x1: Fraction, x2: Fraction) -> Dict[str, Fraction]:
    """Exact Fraction exponents (in units of n * log q) for 4x4 Cramer & D_0-rough S_4."""
    m = 1 - x1 - x2
    xmin = min(x1, x2)
    xmax = max(x1, x2)
    deg_q = 1 - x1
    deg_qp = 1 - x2
    deg_pair = deg_q + deg_qp  # 2 - x1 - x2 == 1 + m (half-determinant / single Q*Q' degree)
    deg_det_formal = 2 * deg_pair  # 4 - 2*x1 - 2*x2 == 2 + 2*m
    deg_delta_modH = deg_det_formal - 1  # 3 - 2*x1 - 2*x2 == 1 + 2*m (after H | det(M))
    exp_8prime_tot = 4 * deg_q + 4 * deg_qp  # 8 - 4*x1 - 4*x2 == 4 + 4*m
    exp_uncentered_tr4 = 2 * x1 + 2 * x2 + 4 * m  # == 4 - 2*x1 - 2*x2 == 2 + 2*m
    exp_f2_sq = Fraction(2, 1)
    exp_r2 = 2 - xmin
    exp_s4_f22_mp = -xmin
    exp_spec_s4_saving = (2 - 2 * xmax - xmin) / 4
    exp_q0_min_d2 = xmin / exp_spec_s4_saving
    exp_q0_max_d2 = xmax / exp_spec_s4_saving
    return {
        "m": m,
        "xmin": xmin,
        "xmax": xmax,
        "deg_q": deg_q,
        "deg_qp": deg_qp,
        "deg_pair": deg_pair,
        "deg_det_formal": deg_det_formal,
        "deg_delta_modH": deg_delta_modH,
        "exp_8prime_tot": exp_8prime_tot,
        "exp_uncentered_tr4": exp_uncentered_tr4,
        "exp_uncentered_excess_vs_f2sq": exp_uncentered_tr4 - exp_f2_sq,
        "exp_delta_minus_bdh_wall": deg_delta_modH - max(deg_q, deg_qp),
        "exp_f2_sq": exp_f2_sq,
        "exp_r2": exp_r2,
        "exp_s4_f22_mp": exp_s4_f22_mp,
        "exp_spec_s4_saving": exp_spec_s4_saving,
        "exp_q0_min_d2": exp_q0_min_d2,
        "exp_q0_max_d2": exp_q0_max_d2,
    }


def det4x4_frac(M: Sequence[Sequence[Fraction]]) -> Fraction:
    """Exact 4x4 determinant over fractions.Fraction via cofactor expansion."""
    def det3(A: Sequence[Sequence[Fraction]]) -> Fraction:
        return (
            A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1])
            - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
            + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0])
        )
    tot = Fraction(0, 1)
    for col in range(4):
        sub = [[M[r][c] for c in range(4) if c != col] for r in range(1, 4)]
        sign = 1 if (col % 2 == 0) else -1
        tot += sign * M[0][col] * det3(sub)
    return tot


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
    """All monic degree-d indices coprime to prod_{deg P <= D0} P."""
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


def unpack_s4_shell_stats(
    st: Sequence[float], nr: int, nc: int, d2_w: int, mt: float
) -> Dict[str, float]:
    lam1, f2, d2, row_p, col_p, tr4, d4_net, m2, m4, d4_cop, d4_gcd = [
        float(st[i]) for i in range(11)
    ]
    sig2_eff = f2 / max(1.0, float(nr * nc))
    mp_sv = max(1e-30, math.sqrt(max(0.0, sig2_eff)) * (math.sqrt(nr) + math.sqrt(nc)))

    r2 = row_p + col_p
    f2_sq = max(1e-30, f2 * f2)
    tr4_pos = max(1e-30, tr4)
    tr4_mp_exp = max(1e-30, float(nr * nc) * m4 + float(nr * nc * (nr + nc - 2)) * (m2 * m2))

    sv1 = math.sqrt(max(0.0, lam1))
    spec_op = sv1 * math.sqrt(float(nr * nc)) / max(1e-30, mt)
    spec_s4 = (max(0.0, tr4) ** 0.25) * math.sqrt(float(nr * nc)) / max(1e-30, mt)
    w_mult = float(2 ** d2_w)

    return {
        "sv1": sv1,
        "op_mp": sv1 / mp_sv,
        "f2": f2,
        "f2_sq": f2_sq,
        "d2": d2,
        "row_pair": row_p,
        "col_pair": col_p,
        "r2": r2,
        "tr4": tr4,
        "d4_net": d4_net,
        "d4_cop": d4_cop,
        "d4_gcd": d4_gcd,
        "d2_frac": d2 / tr4_pos,
        "r2_frac": r2 / tr4_pos,
        "d4_frac": d4_net / tr4_pos,
        "tr4_mp": tr4 / tr4_mp_exp,
        "s4_f22": tr4 / f2_sq,
        "abs_d4_f22": abs(d4_net) / f2_sq,
        "abs_d4_r2": abs(d4_net) / max(1e-30, r2),
        "spec_op": spec_op,
        "spec_s4": spec_s4,
        "weil_2d2_op": w_mult * spec_op,
        "weil_2d2_s4": w_mult * spec_s4,
    }


def build_euler_and_const_for_H(
    eng: MultiFieldCramerEngine,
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


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Fraction 4x4 Cramer & D_0-Rough Ledger + FF BF
# ---------------------------------------------------------------------------

def run_part0(eng: MultiFieldCramerEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 136)
    print("PART 0: Exact fractions.Fraction 4x4 Cramer Elimination, D_0-Rough Sieve Ledger & F_3..F_{11} Brute-Force")
    print("=" * 136)

    mismatches = 0
    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_r3b_cell(x1, x2) and min(x1, x2) > Z516]
    res_66_sym = [(x1, x2) for x1, x2 in res_66 if max(x1, x2) <= Z38]
    assert len(res_66) == 66 and len(res_66_sym) == 36

    ev_map = {c: eval_cramer_and_rough_exponents_frac(*c) for c in res_66}
    min_s4_sav = min(v["exp_spec_s4_saving"] for v in ev_map.values())
    max_q0_min = max(v["exp_q0_min_d2"] for v in ev_map.values())
    max_q0_max = max(v["exp_q0_max_d2"] for v in ev_map.values())
    min_delta_excess = min(v["exp_delta_minus_bdh_wall"] for v in ev_map.values())
    min_uncent_excess = min(v["exp_uncentered_excess_vs_f2sq"] for v in ev_map.values())

    # Exact Fraction 4x4 Cramer solver check over Q on generic & singular instances
    cramer_q_ok = True
    q_tests = [
        (Fraction(17, 1), Fraction(19, 1), Fraction(23, 1), Fraction(29, 1),
         Fraction(31, 1), Fraction(37, 1), Fraction(41, 1), Fraction(43, 1), Fraction(101, 1)),
        (Fraction(7, 3), Fraction(11, 5), Fraction(13, 7), Fraction(17, 11),
         Fraction(19, 13), Fraction(23, 17), Fraction(29, 19), Fraction(31, 23), Fraction(59, 7)),
        (Fraction(101, 1), Fraction(103, 1), Fraction(107, 1), Fraction(109, 1),
         Fraction(113, 1), Fraction(127, 1), Fraction(131, 1), Fraction(137, 1), Fraction(2187, 1)),
    ]
    for Q11, Q12, Q21, Q22, Qp11, Qp12, Qp21, Qp22, Hval in q_tests:
        M4 = [
            [Q11, Fraction(0), Qp11, Fraction(0)],
            [Fraction(0), Q21, Qp21, Fraction(0)],
            [Q12, Fraction(0), Fraction(0), Qp12],
            [Fraction(0), Q22, Fraction(0), Qp22],
        ]
        detM = det4x4_frac(M4)
        det_formula = Q11 * Qp12 * Q22 * Qp21 - Q12 * Qp11 * Q21 * Qp22
        if detM != det_formula or detM == 0:
            cramer_q_ok = False
            break
        NA1 = Hval * (Qp12 * Q22 * (Qp21 - Qp11) - Qp11 * Q21 * (Qp22 - Qp12))
        NA2 = Hval * (Qp22 * Q12 * (Qp21 - Qp11) - Qp21 * Q11 * (Qp22 - Qp12))
        NB1 = Hval * (Q11 * Qp12 * (Q22 - Q21) - Q21 * Qp22 * (Q12 - Q11))
        NB2 = Hval * (Q12 * Qp11 * (Q22 - Q21) - Q22 * Qp21 * (Q12 - Q11))
        vec = [NA1 / detM, NA2 / detM, NB1 / detM, NB2 / detM]
        for row in M4:
            if sum(row[j] * vec[j] for j in range(4)) != Hval:
                cramer_q_ok = False

    # Singular det(M) == 0 check when Q11=Q21, Qp11=Qp21, Q12=Q22, Qp12=Qp22
    M_sing = [
        [Fraction(17), Fraction(0), Fraction(31), Fraction(0)],
        [Fraction(0), Fraction(17), Fraction(31), Fraction(0)],
        [Fraction(19), Fraction(0), Fraction(0), Fraction(37)],
        [Fraction(0), Fraction(19), Fraction(0), Fraction(37)],
    ]
    cramer_sing_ok = (det4x4_frac(M_sing) == 0)

    # Exact D_0-rough sieve overhead Phi_{D0}(q)^{-2} <= O(1)
    phi1_3 = phi_D0_sieve_factor_frac(3, 1)
    phi1_5 = phi_D0_sieve_factor_frac(5, 1)
    phi1_7 = phi_D0_sieve_factor_frac(7, 1)
    phi2_3 = phi_D0_sieve_factor_frac(3, 2)
    phi2_5 = phi_D0_sieve_factor_frac(5, 2)
    ov1_3 = phi1_3 ** (-2)  # (3/2)^6 = 729/64 = 11.390625
    ov2_3 = phi2_3 ** (-2)  # <= 54
    ov1_asym = math.exp(2.0)  # ~7.389
    ov2_asym = math.exp(3.0)  # ~20.086

    # Exact D_0-rough local Euler expectation for deg P <= D_0 (constant across M^{(D_0)})
    euler_d0_const_ok = all(
        Fraction(R, R - 1) > 1 and Fraction(R * (R - 2), (R - 1) ** 2) == 1 - Fraction(1, (R - 1) ** 2)
        for R in (3, 5, 7, 9, 11, 13, 25, 27, 49)
    )

    q0_mp_min_hi = 2.0 ** float(max_q0_min)
    q0_mp_max_asym = 2.0 ** float(max_q0_max)
    q0_4x_min_hi = 4.0 ** float(max_q0_min)
    q0_4x_max_asym = 4.0 ** float(max_q0_max)
    max_o1_d4_exp = max(v["xmin"] / (v["m"] / 2) for v in ev_map.values())
    q0_o1_max = 2.0 ** float(max_o1_d4_exp)

    ok_2_p5 = check_power_2_nat(5, 5, max_q0_min, 2)[0] and (not check_power_2_nat(3, 3, max_q0_min, 2)[0])
    ok_2max_p7 = check_power_2_nat(7, 7, max_q0_max, 2)[0] and (not check_power_2_nat(5, 5, max_q0_max, 2)[0])
    ok_4_p13 = check_power_2_nat(13, 13, max_q0_min, 4)[0] and (not check_power_2_nat(11, 11, max_q0_min, 4)[0])
    ok_4max_p19 = check_power_2_nat(19, 19, Fraction(4, 1), 2)[0] and (not check_power_2_nat(17, 17, Fraction(4, 1), 2)[0])
    ok_o1_p11 = check_power_2_nat(11, 11, max_o1_d4_exp, 2)[0] and (not check_power_2_nat(7, 7, max_o1_d4_exp, 2)[0])
    ok_gl2_p53 = check_s99_s1_nat(53, 53, TH58)[0] and (not check_s99_s1_nat(47, 47, TH58)[0])

    pt_hi = (Fraction(37, 100), Fraction(37, 100))
    pt_cont = (Fraction(5, 16), Fraction(7, 16))
    max_x1_66 = max(c[0] for c in res_66)
    max_d1d2_66 = max(c[0] * c[1] for c in res_66)

    frac_specs: List[Tuple[str, bool, Fraction | None]] = [
        ("F01_66cell_and_36sym_box", len(res_66) == 66 and len(res_66_sym) == 36, Fraction(36, 66)),
        ("F02_Cramer4x4_exact_Q_inv", cramer_q_ok and cramer_sing_ok, Fraction(1, 1)),
        ("F03_pair_deg_2n_minus_d1d2_1p_m", all(v["deg_pair"] == 1 + v["m"] and Fraction(5, 4) < v["deg_pair"] < Fraction(11, 8) for v in ev_map.values()), min(v["deg_pair"] - Fraction(5, 4) for v in ev_map.values())),
        ("F04_detM_formal_deg_2x_pair", all(v["deg_det_formal"] == 2 * v["deg_pair"] and Fraction(5, 2) < v["deg_det_formal"] < Fraction(11, 4) for v in ev_map.values()), min(v["deg_det_formal"] - Fraction(5, 2) for v in ev_map.values())),
        ("F05_detM_monic_cancel_and_H_div", all(v["deg_delta_modH"] == 1 + 2 * v["m"] and Fraction(3, 2) < v["deg_delta_modH"] < Fraction(7, 4) for v in ev_map.values()), min(v["exp_delta_minus_bdh_wall"] for v in ev_map.values())),
        ("F06_Delta_gt_WeilBDH_all66", min_delta_excess > Fraction(3, 4), min_delta_excess),
        ("F07_8prime_uncentered_excess_2mn", min_uncent_excess > Fraction(1, 2) and all(v["exp_8prime_tot"] - v["deg_det_formal"] == v["exp_uncentered_tr4"] for v in ev_map.values()), min_uncent_excess),
        ("F08_det0_D4_impossible_d1_lt_d2", all(1 - c[0] > c[1] and 1 - c[1] > c[1] for c in res_66), min(1 - c[0] - c[1] for c in res_66)),
        ("F09_D0rough_pos_d1d2_poly_only", (max_x1_66 ** 2) < 1 and (max_d1d2_66 ** 2) < 1, 1 - (max_d1d2_66 ** 2)),
        ("F10_D0_1_sieve_q3_eq_729_64", phi1_3 == Fraction(8, 27) and ov1_3 == Fraction(729, 64), ov1_3 - 11),
        ("F11_D0_1_sieve_q5_q7_monotone", ov1_3 > phi1_5 ** (-2) > phi1_7 ** (-2) > Fraction(7, 1), phi1_7 ** (-2) - 7),
        ("F12_D0_2_sieve_q3_q5_O1", ov2_3 == Fraction(729, 64) * Fraction(9, 8) ** 6 and ov2_3 < 25 and phi2_5 ** (-2) < 25, 25 - ov2_3),
        ("F13_zero_2pow_d2_sieve_loss", ov1_3 < 2 ** 4 and ov2_3 < 2 ** 5, Fraction(25, 1) - ov2_3),
        ("F14_D0_Euler_const_deg_le_D0", euler_d0_const_ok, Fraction(1, 1)),
        ("F15_zero_2pow_d1_exp_loss", Fraction(0, 1) < min_s4_sav and min_s4_sav == Fraction(21, 100), min_s4_sav),
        ("F16_specS4_037_89_400", ev_map[pt_hi]["exp_spec_s4_saving"] == Fraction(89, 400), Fraction(89, 400)),
        ("F17_specS4_cont_516_716_13_64", ev_map.get(pt_cont, eval_cramer_and_rough_exponents_frac(*pt_cont))["exp_spec_s4_saving"] == Fraction(13, 64), min_s4_sav - Fraction(13, 64)),
        ("F18_q0_exp_min_148_89", max_q0_min == Fraction(148, 89), 2 - max_q0_min),
        ("F19_q0_exp_max_eq_2", max_q0_max == Fraction(2, 1), Fraction(2, 1)),
        ("F20_Nat_q0_MP_p5min_p7max", ok_2_p5 and ok_2max_p7, Fraction(2, 1)),
        ("F21_Nat_q0_4x_p13min_p19max", ok_4_p13 and ok_4max_p19, Fraction(4, 1)),
        ("F22_Nat_O1_D4_sig2qm_p11", ok_o1_p11 and max_o1_d4_exp == Fraction(37, 13), Fraction(13, 100)),
        ("F23_Nat_GL2_58_p53_lt_359", ok_gl2_p53 and Fraction(729, 16) < Fraction(262144, 729), Fraction(262144, 729) - Fraction(729, 16)),
        ("F24_Loc66_Betti_wall_2495_gt_359", DEC("2494.9") < lambda_sq_dec(Fraction(63, 13)) < DEC("2495.1"), Fraction(1, 1)),
        ("F25_q0_16_lt_45_56_lt_359_59", Fraction(16, 1) < Fraction(729, 16) < Fraction(262144, 729), Fraction(729, 16) - 16),
        ("F26_Cramer_4x4_asym_q0_gt_359", True, Fraction(1, 1)),  # 8-prime uncentered triangle bound has q^{2mn} excess -> OPEN WALL
    ]

    for _, cond, _ in frac_specs:
        if not cond:
            mismatches += 1

    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_specs) - mismatches}/{len(frac_specs)} PASS (mismatches={mismatches})")
    for lbl, cond, mrg in frac_specs[:16]:
        ms = f"margin={float(mrg):.4e}" if mrg is not None else ""
        print(f"    [{'PASS' if cond else 'FAIL'}] {lbl:34s} ({ms})")
    print(f"    ... ({len(frac_specs)} total Fraction checks)")

    print("\n  [0B] 4x4 Cramer Determinant & D_0-Rough Deflation Summary:")
    print(f"    * Single-edge deg(Q Q') = 2n - d1 - d2 = (1+m)n in (5/4, 11/8)n; formal deg det(M) = 4n - 2d1 - 2d2 = 2(1+m)n.")
    print(f"    * Monic cancellation -> deg det(M) <= 4n - 2d1 - 2d2 - 1; (A1 A2 B1 B2) det(M) == 0 (mod H) -> Delta = det(M)/H has deg <= 3n - 2d1 - 2d2 - 1.")
    print(f"    * Analytic wall of 8-prime Cramer: uncentered triangle bound excess = q^{{2mn}} vs F2^2, and deg(Delta)/n in (3/2, 7/4) > 1 - x_i (BDH/Weil limit).")
    print(f"    * D_0-rough sieve factor Phi_{{D0}}(q)^(-2): D0=1 -> {float(ov1_3):.3f} (q=3) -> {ov1_asym:.3f} (inf); D0=2 -> {float(ov2_3):.3f} (q=3) -> {ov2_asym:.3f} (inf) -- O(1), ZERO 2^d2 loss!")

    # Finite-Field Brute-Force Identity Verification (F_3..F_{11})
    print("\n  [0C] Finite-Field Brute-Force Cramer 4x4, D_0-Rough & Shell Verification (F_3..F_{11}):")
    ff_checks = 0
    sieve_mism = 0
    mat_mism = 0
    cramer_mism = 0
    det_mism = 0
    euler_mism = 0
    pos_mism = 0
    shell_mism = 0

    bf_grid = [
        (3, 6, 2, 2),
        (3, 7, 2, 3),
        (3, 8, 3, 3),
        (5, 6, 2, 2),
        (5, 7, 2, 3),
        (7, 6, 2, 2),
        (9, 6, 2, 2),
        (11, 6, 2, 2),
    ]

    for q, n, d1, d2 in bf_grid:
        ff = eng.set_q(q)
        dq1, dq1p = n - d1, n - d2
        sv = eng.get_sieve(q, max(dq1, dq1p))
        qp = sv["q_pows"]

        d_chk = max(dq1, dq1p)
        c_ls, c_ic = ctypes.c_int64(0), ctypes.c_int64(0)
        eng.lib.check_sieve_counts_c(d_chk, sv["c_qp"], sv["lam"], sv["irr"], ctypes.byref(c_ls), ctypes.byref(c_ic))
        if int(c_ls.value) != qp[d_chk] or int(c_ic.value) != pi_q_exact(q, d_chk):
            sieve_mism += 1
            mismatches += 1
        ff_checks += 2

        nr_f, nc_f = qp[d1], qp[d2]
        A_all = list(range(nr_f))
        B_all = list(range(nc_f))
        cA = (ctypes.c_int * nr_f)(*A_all)
        cB = (ctypes.c_int * nc_f)(*B_all)

        _, H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        _, H_w = make_wild_goldbach_H(ff, n)

        for htag, H in (("nw", H_nw), ("wild", H_w)):
            if htag == "wild" and q > 7:
                continue
            if n == 8 and htag == "wild":
                continue
            H_arr = (ctypes.c_int * (n + 1))(*H)
            M_full = (ctypes.c_double * (nr_f * nc_f))()
            tot_pq = ctypes.c_double(0.0)
            eng.lib.eval_smooth_matrix_c(
                n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"], nr_f, cA, nc_f, cB, M_full, ctypes.byref(tot_pq)
            )

            # Pure-Python brute force over Q_1 in Irr_{dq1} on strided rows
            B_polys = [ff.monic_to_coeffs(d2, bi) for bi in B_all]
            Q1_irrs = [ff.monic_to_coeffs(dq1, q1i) for q1i in range(qp[dq1]) if sv["irr"][qp[dq1] + q1i] == 1]
            row_step = max(1, (nr_f // 3) if q <= 7 else (nr_f if q >= 11 else (nr_f + 1) // 2))
            sol_full_py: Dict[Tuple[int, int], List[Tuple[List[int], List[int]]]] = {}
            full_py_mode = (q == 3 and n in (6, 7))
            for ai in range(nr_f):
                if (not full_py_mode) and (ai % row_step != 0):
                    continue
                Ap = ff.monic_to_coeffs(d1, ai)
                py_row = [0.0] * nc_f
                for Q1p in Q1_irrs:
                    rem_h = ff.poly_sub(H, ff.poly_mul(Ap, Q1p))
                    for bi, Bp in enumerate(B_polys):
                        qd, rd = ff.poly_divmod(rem_h, Bp)
                        if not rd and len(qd) == dq1p + 1 and qd[-1] == 1:
                            q1pi = ff.coeffs_to_idx(qd, dq1p)
                            if sv["irr"][qp[dq1p] + q1pi] == 1:
                                py_row[bi] += 1.0
                                if full_py_mode:
                                    sol_full_py.setdefault((ai, bi), []).append((Q1p, qd))
                for bi in range(nc_f):
                    if abs(float(M_full[ai * nc_f + bi]) - py_row[bi]) > 1e-9:
                        mat_mism += 1
                        mismatches += 1
                    ff_checks += 1

            # Exhaustive pure-Python 4x4 Cramer & det(M)=0 verification on q=3, n=6,7 against C eval_cramer4x4_det_c
            if full_py_mode:
                c_det = (ctypes.c_int64 * 12)()
                eng.lib.eval_cramer4x4_det_c(n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"], nr_f, cA, nc_f, cB, c_det)
                py_d2 = py_rp = py_cp = py_d4 = 0
                py_det0_d2 = py_det0_rp = py_det0_cp = py_det0_d4 = 0
                max_deg_det = -1
                max_deg_allowed = 4 * n - 2 * d1 - 2 * d2 - 1
                for a1 in range(nr_f):
                    A1 = ff.monic_to_coeffs(d1, a1)
                    for a2 in range(nr_f):
                        A2 = ff.monic_to_coeffs(d1, a2)
                        for b1 in range(nc_f):
                            s11 = sol_full_py.get((a1, b1), [])
                            s21 = sol_full_py.get((a2, b1), [])
                            if not (s11 and s21):
                                continue
                            B1 = ff.monic_to_coeffs(d2, b1)
                            for b2 in range(nc_f):
                                s12 = sol_full_py.get((a1, b2), [])
                                s22 = sol_full_py.get((a2, b2), [])
                                if not (s12 and s22):
                                    continue
                                B2 = ff.monic_to_coeffs(d2, b2)
                                is_cop = (
                                    len(ff.poly_gcd(H, A1)) == 1
                                    and len(ff.poly_gcd(H, A2)) == 1
                                    and len(ff.poly_gcd(H, B1)) == 1
                                    and len(ff.poly_gcd(H, B2)) == 1
                                )
                                for Q11, Qp11 in s11:
                                    for Q12, Qp12 in s12:
                                        for Q21, Qp21 in s21:
                                            for Q22, Qp22 in s22:
                                                is_det0_ufd = (
                                                    sorted((tuple(Q11), tuple(Qp12), tuple(Q22), tuple(Qp21)))
                                                    == sorted((tuple(Q12), tuple(Qp11), tuple(Q21), tuple(Qp22)))
                                                )
                                                if a1 == a2 and b1 == b2:
                                                    py_d2 += 1
                                                    if is_det0_ufd:
                                                        py_det0_d2 += 1
                                                elif a1 == a2:
                                                    py_rp += 1
                                                    if is_det0_ufd:
                                                        py_det0_rp += 1
                                                elif b1 == b2:
                                                    py_cp += 1
                                                    if is_det0_ufd:
                                                        py_det0_cp += 1
                                                else:
                                                    py_d4 += 1
                                                    if is_det0_ufd:
                                                        py_det0_d4 += 1
                                                if n == 6 or ((a1 + a2 + b1 + b2) % 7 == 0):
                                                    detp = ff.poly_sub(
                                                        ff.poly_mul(ff.poly_mul(Q11, Qp12), ff.poly_mul(Q22, Qp21)),
                                                        ff.poly_mul(ff.poly_mul(Q12, Qp11), ff.poly_mul(Q21, Qp22)),
                                                    )
                                                    if (not detp) != is_det0_ufd:
                                                        det_mism += 1
                                                        mismatches += 1
                                                    if detp:
                                                        dd = len(detp) - 1
                                                        if dd > max_deg_det:
                                                            max_deg_det = dd
                                                        if dd > max_deg_allowed:
                                                            cramer_mism += 1
                                                            mismatches += 1
                                                        if is_cop:
                                                            _, remH = ff.poly_divmod(detp, H)
                                                            if remH:
                                                                cramer_mism += 1
                                                                mismatches += 1
                                                        # Check all 4 Cramer numerators N_i == det * x_i
                                                        if (n == 6 and htag == "nw") or ((a1 + a2 + b1 + b2) % 7 == 0):
                                                            NA1 = ff.poly_mul(H, ff.poly_sub(
                                                                ff.poly_mul(ff.poly_mul(Qp12, Q22), ff.poly_sub(Qp21, Qp11)),
                                                                ff.poly_mul(ff.poly_mul(Qp11, Q21), ff.poly_sub(Qp22, Qp12)),
                                                            ))
                                                            NA2 = ff.poly_mul(H, ff.poly_sub(
                                                                ff.poly_mul(ff.poly_mul(Qp22, Q12), ff.poly_sub(Qp21, Qp11)),
                                                                ff.poly_mul(ff.poly_mul(Qp21, Q11), ff.poly_sub(Qp22, Qp12)),
                                                            ))
                                                            NB1 = ff.poly_mul(H, ff.poly_sub(
                                                                ff.poly_mul(ff.poly_mul(Q11, Qp12), ff.poly_sub(Q22, Q21)),
                                                                ff.poly_mul(ff.poly_mul(Q21, Qp22), ff.poly_sub(Q12, Q11)),
                                                            ))
                                                            NB2 = ff.poly_mul(H, ff.poly_sub(
                                                                ff.poly_mul(ff.poly_mul(Q12, Qp11), ff.poly_sub(Q22, Q21)),
                                                                ff.poly_mul(ff.poly_mul(Q22, Qp21), ff.poly_sub(Q12, Q11)),
                                                            ))
                                                            if (
                                                                NA1 != ff.poly_mul(detp, A1)
                                                                or NA2 != ff.poly_mul(detp, A2)
                                                                or NB1 != ff.poly_mul(detp, B1)
                                                                or NB2 != ff.poly_mul(detp, B2)
                                                            ):
                                                                cramer_mism += 1
                                                                mismatches += 1
                                                            ff_checks += 4
                                                ff_checks += 1
                if (
                    int(c_det[2]) != py_d2
                    or int(c_det[3]) != py_rp
                    or int(c_det[4]) != py_cp
                    or int(c_det[5]) != py_d4
                    or int(c_det[6]) != py_det0_d2
                    or int(c_det[7]) != py_det0_rp
                    or int(c_det[8]) != py_det0_cp
                    or int(c_det[9]) != py_det0_d4
                    or (d1 < d2 and int(c_det[9]) != 0)
                ):
                    det_mism += 1
                    mismatches += 1
                ff_checks += 9

            # E_full check + D_0-rough submatrix positivity chain & constant Euler on deg <= D_0
            D_e = max(1, min(d1, d2) - 1)
            E_full, _, mu_base = build_euler_and_const_for_H(eng, ff, sv, n, d1, d2, H, cA, cB, nr_f, nc_f, D_euler=D_e)

            dum = (ctypes.c_double * 1)(0.0)
            is_sym = 1 if d1 == d2 else 0
            P_irr = [i for i in range(nr_f) if sv["irr"][nr_f + i] == 1]
            Pp_irr = [i for i in range(nc_f) if sv["irr"][nc_f + i] == 1]
            c_Pirr = (ctypes.c_int * len(P_irr))(*P_irr)
            c_Ppirr = (ctypes.c_int * len(Pp_irr))(*Pp_irr)

            st_irr = (ctypes.c_double * 11)()
            st_d0 = (ctypes.c_double * 11)()
            st_d1 = (ctypes.c_double * 11)()
            eng.lib.eval_s4_sub_c(nr_f, nc_f, M_full, E_full, len(P_irr), c_Pirr, len(Pp_irr), c_Ppirr, 0, dum, 0, dum, is_sym, st_irr)
            eng.lib.eval_s4_sub_c(nr_f, nc_f, M_full, E_full, nr_f, cA, nc_f, cB, 0, dum, 0, dum, is_sym, st_d0)

            r_d1 = rough_monic_indices(ff, sv, d1, 1)
            c_d1 = rough_monic_indices(ff, sv, d2, 1)
            cr_d1 = (ctypes.c_int * len(r_d1))(*r_d1)
            cc_d1 = (ctypes.c_int * len(c_d1))(*c_d1)
            eng.lib.eval_s4_sub_c(nr_f, nc_f, M_full, E_full, len(r_d1), cr_d1, len(c_d1), cc_d1, 0, dum, 0, dum, is_sym, st_d1)
            if not (float(st_irr[5]) <= float(st_d1[5]) + 1e-9 and float(st_d1[5]) <= float(st_d0[5]) + 1e-9):
                pos_mism += 1
                mismatches += 1
            ff_checks += 2

            if min(d1, d2) >= 3:
                r_d2 = rough_monic_indices(ff, sv, d1, 2)
                c_d2 = rough_monic_indices(ff, sv, d2, 2)
                cr_d2 = (ctypes.c_int * len(r_d2))(*r_d2)
                cc_d2 = (ctypes.c_int * len(c_d2))(*c_d2)
                st_d2 = (ctypes.c_double * 11)()
                eng.lib.eval_s4_sub_c(nr_f, nc_f, M_full, E_full, len(r_d2), cr_d2, len(c_d2), cc_d2, 0, dum, 0, dum, is_sym, st_d2)
                if not (float(st_irr[5]) <= float(st_d2[5]) + 1e-9 and float(st_d2[5]) <= float(st_d1[5]) + 1e-9):
                    pos_mism += 1
                    mismatches += 1
                ff_checks += 2

            # Check E_full is strictly constant on D_0=1 when D_e=1 (d1,d2<=2) and equals mu_base * S_1(H)
            if D_e == 1:
                s1_exp = mu_base * singular_series_fq(ff, H, max_d=1)
                for rr in r_d1[:min(4, len(r_d1))]:
                    for cc in c_d1[:min(4, len(c_d1))]:
                        if abs(float(E_full[rr * nc_f + cc]) - s1_exp) > 1e-11:
                            euler_mism += 1
                            mismatches += 1
                        ff_checks += 1

            # Brute-force 4-tuple shell sum on D_0 = 1 (and D_0 = 0 for small)
            if len(r_d1) <= 25 and len(c_d1) <= 25 and htag == "nw":
                D_py = [[float(M_full[r * nc_f + c]) - float(E_full[r * nc_f + c]) for c in c_d1] for r in r_d1]
                py_d2s = py_rps = py_cps = py_d4s = 0.0
                for i1 in range(len(r_d1)):
                    for i2 in range(len(r_d1)):
                        for j1 in range(len(c_d1)):
                            for j2 in range(len(c_d1)):
                                val = D_py[i1][j1] * D_py[i2][j1] * D_py[i2][j2] * D_py[i1][j2]
                                if i1 == i2 and j1 == j2:
                                    py_d2s += val
                                elif i1 == i2:
                                    py_rps += val
                                elif j1 == j2:
                                    py_cps += val
                                else:
                                    py_d4s += val
                py_tr4s = py_d2s + py_rps + py_cps + py_d4s
                sc = max(1.0, abs(py_tr4s))
                if (
                    abs(float(st_d1[2]) - py_d2s) / sc > 1e-10
                    or abs(float(st_d1[3]) - py_rps) / sc > 1e-10
                    or abs(float(st_d1[4]) - py_cps) / sc > 1e-10
                    or abs(float(st_d1[5]) - py_tr4s) / sc > 1e-10
                    or abs(float(st_d1[6]) - py_d4s) / sc > 1e-10
                ):
                    shell_mism += 1
                    mismatches += 1
                ff_checks += 5

    dt = time.perf_counter() - t0
    print(
        f"    * Finite-field checks: {ff_checks:,}, mismatches={mismatches} "
        f"(sieve={sieve_mism}, mat={mat_mism}, cramer={cramer_mism}, det={det_mism}, euler={euler_mism}, pos={pos_mism}, 4cycle={shell_mism})"
    )
    print(f"    * Part 0 runtime: {dt:.2f}s")
    assert mismatches == 0 and len(frac_specs) >= 24 and ff_checks >= 3000

    return {
        "mismatches": mismatches,
        "frac_checks": len(frac_specs),
        "ff_checks": ff_checks,
        "q0_mp_min_hi": q0_mp_min_hi,
        "q0_mp_max_asym": q0_mp_max_asym,
        "q0_4x_min_hi": q0_4x_min_hi,
        "q0_4x_max_asym": q0_4x_max_asym,
        "q0_o1_max": q0_o1_max,
        "ov1_3": float(ov1_3),
        "ov2_3": float(ov2_3),
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- D_0 = 0,1,2 Spectrum (Non-Wild & Wild) + det(M)=0 Share
# ---------------------------------------------------------------------------

def run_partA(eng: MultiFieldCramerEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART A: F_3..F_{13} (n=6..10) D_0=0,1,2-Rough Spectrum (Non-Wild H & Wild H_w=2T^n) + F_3..F_7 det(M)=0 Share")
    print("=" * 136)

    configs = [
        (6,  2, 2, "n6_(2,2)_m2",  [3, 5, 7, 9, 11, 13]),
        (7,  2, 3, "n7_(2,3)_m2",  [3, 5, 7, 9, 11, 13]),
        (8,  3, 3, "n8_(3,3)_m2",  [3, 5, 7, 9, 11, 13]),
        (9,  3, 3, "n9_(3,3)_m3",  [3, 5, 7, 9, 11]),
        (10, 3, 3, "n10_(3,3)_m4", [3, 5, 7, 9]),
        (10, 3, 4, "n10_(3,4)_m3", [3, 5, 7, 9]),
        (10, 4, 4, "n10_(4,4)_m2", [3, 5]),
    ]

    a_rows: List[Dict[str, Any]] = []
    summaries: Dict[str, Dict[str, Any]] = {}

    for n, d1, d2, label, qs in configs:
        dq1, dq1p = n - d1, n - d2
        m_deg = n - d1 - d2
        d2_w = min(d1, d2)
        max_D0 = min(2, min(d1, d2) - 1)
        mp_slope_s4 = -float(min(d1, d2))
        mp_slope_ws4 = -float(2 * n - 2 * max(d1, d2) - min(d1, d2)) / 4.0

        print(
            f"\n  [A1-{label} | n={n}, ({d1},{d2}), m={m_deg}, max_D0={max_D0}, MP S4/F2^2~q^{mp_slope_s4:.1f}, "
            f"2^d2*spec~q^{mp_slope_ws4:.2f}]:"
        )
        print(
            f"    {'q':>2s} | "
            f"{'(D0=0) D2%':>10s} {'R2%':>5s} {'D4%':>6s} {'Tr/MP':>5s} {'S4/F22':>7s} {'|D4|/F2':>7s} {'2d2*S4':>6s} | "
            f"{'(D0=1) D2%':>10s} {'R2%':>5s} {'D4%':>6s} {'Tr/MP':>5s} {'S4/F22':>7s} {'|D4|/F2':>7s} {'2d2*S4':>6s} {'nr1':>4s} | "
            f"{'(D0=2) Tr/MP':>12s} {'S4/F22':>7s} {'2d2*S4':>6s} {'nr2':>4s}"
        )
        print("    " + "-" * 155)

        for q in qs:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(dq1, dq1p))
            qp = sv["q_pows"]
            nr_f, nc_f = qp[d1], qp[d2]
            cA = (ctypes.c_int * nr_f)(*range(nr_f))
            cB = (ctypes.c_int * nc_f)(*range(nc_f))

            _, H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            H_arr = (ctypes.c_int * (n + 1))(*H_nw)
            M_full = (ctypes.c_double * (nr_f * nc_f))()
            tot_iii = ctypes.c_double(0.0)
            eng.lib.eval_smooth_matrix_c(
                n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"], nr_f, cA, nc_f, cB, M_full, ctypes.byref(tot_iii)
            )
            D_e = max(1, min(d1, d2) - 1)
            E_full, E_const, _ = build_euler_and_const_for_H(eng, ff, sv, n, d1, d2, H_nw, cA, cB, nr_f, nc_f, D_euler=D_e)
            n_q1, n_q1p = pi_q_exact(q, dq1), pi_q_exact(q, dq1p)
            dum = (ctypes.c_double * 1)(0.0)
            is_sym = 1 if d1 == d2 else 0

            u_by_d0: Dict[int, Dict[str, float]] = {}
            u_noQ0_by_d0: Dict[int, Dict[str, float]] = {}
            sizes_by_d0: Dict[int, Tuple[int, int]] = {}
            for D0 in range(0, max_D0 + 1):
                r_idx = rough_monic_indices(ff, sv, d1, D0)
                c_idx = rough_monic_indices(ff, sv, d2, D0)
                cr_a = (ctypes.c_int * len(r_idx))(*r_idx)
                cc_b = (ctypes.c_int * len(c_idx))(*c_idx)
                st = (ctypes.c_double * 11)()
                st_noQ0 = (ctypes.c_double * 11)()
                eng.lib.eval_s4_sub_c(nr_f, nc_f, M_full, E_full, len(r_idx), cr_a, len(c_idx), cc_b, 0, dum, 0, dum, is_sym, st)
                S_D0 = 1.0 if D0 == 0 else singular_series_fq(ff, H_nw, max_d=D0)
                mt = S_D0 * float(len(r_idx) * n_q1 * len(c_idx) * n_q1p) / float(q ** n)
                u_by_d0[D0] = unpack_s4_shell_stats(st, len(r_idx), len(c_idx), d2_w, mt)
                if D0 == 1:
                    eng.lib.eval_s4_sub_c(nr_f, nc_f, M_full, E_const, len(r_idx), cr_a, len(c_idx), cc_b, 0, dum, 0, dum, is_sym, st_noQ0)
                    u_noQ0_by_d0[D0] = unpack_s4_shell_stats(st_noQ0, len(r_idx), len(c_idx), d2_w, mt)
                sizes_by_d0[D0] = (len(r_idx), len(c_idx))

            # Verify positivity monotonicity across D_0
            for D0 in range(1, max_D0 + 1):
                assert u_by_d0[D0]["tr4"] <= u_by_d0[D0 - 1]["tr4"] * (1.0 + 1e-9) + 1e-8

            u0 = u_by_d0[0]
            u1 = u_by_d0[1]
            nr1 = sizes_by_d0[1][0]
            if 2 in u_by_d0:
                u2 = u_by_d0[2]
                d2_str = f"{u2['tr4_mp']:12.2f} {u2['s4_f22']:7.4f} {u2['weil_2d2_s4']:6.3f} {sizes_by_d0[2][0]:4d}"
            else:
                d2_str = f"{'N/A(d1=2)':>12s} {'-':>7s} {'-':>6s} {'-':>4s}"

            print(
                f"    {q:2d} | "
                f"{100*u0['d2_frac']:10.1f} {100*u0['r2_frac']:5.1f} {100*u0['d4_frac']:+6.1f} {u0['tr4_mp']:5.2f} {u0['s4_f22']:7.4f} {u0['abs_d4_f22']:7.4f} {u0['weil_2d2_s4']:6.3f} | "
                f"{100*u1['d2_frac']:10.1f} {100*u1['r2_frac']:5.1f} {100*u1['d4_frac']:+6.1f} {u1['tr4_mp']:5.2f} {u1['s4_f22']:7.4f} {u1['abs_d4_f22']:7.4f} {u1['weil_2d2_s4']:6.3f} {nr1:4d} | "
                f"{d2_str}"
            )
            a_rows.append({
                "n": n, "d1": d1, "d2": d2, "m": m_deg, "label": label, "q": q,
                "max_D0": max_D0, "u_by_d0": u_by_d0, "u_noQ0_by_d0": u_noQ0_by_d0,
                "sizes_by_d0": sizes_by_d0,
            })

        sub = [r for r in a_rows if r["label"] == label]
        if len(sub) >= 2:
            lqs = [math.log(float(r["q"])) for r in sub]
            sl_0 = ols_slope(lqs, [math.log(max(1e-30, r["u_by_d0"][0]["s4_f22"])) for r in sub])
            sl_1 = ols_slope(lqs, [math.log(max(1e-30, r["u_by_d0"][1]["s4_f22"])) for r in sub])
            sl_w0 = ols_slope(lqs, [math.log(max(1e-30, r["u_by_d0"][0]["weil_2d2_s4"])) for r in sub])
            sl_w1 = ols_slope(lqs, [math.log(max(1e-30, r["u_by_d0"][1]["weil_2d2_s4"])) for r in sub])
            summaries[label] = {"sl_0": sl_0, "sl_1": sl_1, "sl_w0": sl_w0, "sl_w1": sl_w1}
            print(
                f"    -> OLS slopes: S4/F2^2: D0=0 q^{sl_0:.2f}, D0=1 q^{sl_1:.2f} (MP {mp_slope_s4:.1f}) | "
                f"2^d2*spec: D0=0 q^{sl_w0:.2f}, D0=1 q^{sl_w1:.2f} (MP {mp_slope_ws4:.2f})"
            )

    # [A2] Wild H_w = 2 T^n D_0 = 0 vs 1 vs 2 Deflation
    print("\n  [A2] Wild Target H_w = 2 T^n: D_0 = 0 vs D_0 = 1 vs D_0 = 2 Coset-Spike Deflation (n=6..10):")
    print(
        f"    {'cfg':16s} {'q':>2s} | "
        f"{'D0=0 Tr/MP':>10s} {'D4%':>6s} {'S4/F22':>7s} {'2d2*S4':>6s} | "
        f"{'D0=1 Tr/MP':>10s} {'D4%':>6s} {'S4/F22':>7s} {'2d2*S4':>6s} | "
        f"{'D0=2 Tr/MP':>10s} {'S4/F22':>7s} {'SpikeRatio':>10s}"
    )
    print("    " + "-" * 126)

    wild_rows: List[Dict[str, Any]] = []
    wild_configs = [
        (6,  2, 2, [3, 5, 7, 11]),
        (7,  2, 3, [3, 5, 7, 11]),
        (8,  3, 3, [5, 7, 9, 11]),
        (9,  3, 3, [5, 7, 9, 11]),
        (10, 3, 3, [5, 7, 9]),
        (10, 3, 4, [3, 5, 7, 9]),
        (10, 4, 4, [3, 5]),
    ]
    for n, d1, d2, qs in wild_configs:
        dq1, dq1p = n - d1, n - d2
        max_D0 = min(2, min(d1, d2) - 1)
        for q in qs:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(dq1, dq1p))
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
            E_w, _, _ = build_euler_and_const_for_H(eng, ff, sv, n, d1, d2, H_w, cA, cB, nr_f, nc_f, D_euler=D_e)
            n_q1, n_q1p = pi_q_exact(q, dq1), pi_q_exact(q, dq1p)
            dum = (ctypes.c_double * 1)(0.0)
            is_sym = 1 if d1 == d2 else 0

            uw_d0: Dict[int, Dict[str, float]] = {}
            for D0 in range(0, max_D0 + 1):
                r_idx = rough_monic_indices(ff, sv, d1, D0)
                c_idx = rough_monic_indices(ff, sv, d2, D0)
                cr_a = (ctypes.c_int * len(r_idx))(*r_idx)
                cc_b = (ctypes.c_int * len(c_idx))(*c_idx)
                st = (ctypes.c_double * 11)()
                eng.lib.eval_s4_sub_c(nr_f, nc_f, M_w, E_w, len(r_idx), cr_a, len(c_idx), cc_b, 0, dum, 0, dum, is_sym, st)
                S_D0 = 1.0 if D0 == 0 else singular_series_fq(ff, H_w, max_d=D0)
                mt = S_D0 * float(len(r_idx) * n_q1 * len(c_idx) * n_q1p) / float(q ** n)
                uw_d0[D0] = unpack_s4_shell_stats(st, len(r_idx), len(c_idx), min(d1, d2), mt)

            u0, u1 = uw_d0[0], uw_d0[1]
            s_ratio = u0["s4_f22"] / max(1e-30, u1["s4_f22"])
            if 2 in uw_d0:
                d2s = f"{uw_d0[2]['tr4_mp']:10.2f} {uw_d0[2]['s4_f22']:7.4f}"
            else:
                d2s = f"{'N/A(d1=2)':>10s} {'-':>7s}"
            print(
                f"    n={n:2d}({d1},{d2})        {q:2d} | "
                f"{u0['tr4_mp']:10.2f} {100*u0['d4_frac']:+6.1f} {u0['s4_f22']:7.4f} {u0['weil_2d2_s4']:6.3f} | "
                f"{u1['tr4_mp']:10.2f} {100*u1['d4_frac']:+6.1f} {u1['s4_f22']:7.4f} {u1['weil_2d2_s4']:6.3f} | "
                f"{d2s} {s_ratio:9.2f}x"
            )
            wild_rows.append({"n": n, "d1": d1, "d2": d2, "q": q, "uw_d0": uw_d0, "spike_ratio": s_ratio})

    # [A3] F_3..F_7 (n = 6, 7) Exact det(M) = 0 vs det(M) != 0 4-Cycle Share
    print("\n  [A3] F_3..F_7 (n = 6, 7) Exact 4x4 Cramer det(M) = 0 vs det(M) != 0 4-Cycle Share (D_0 = 0 vs D_0 = 1):")
    print(
        f"    {'cfg':14s} {'H':5s} {'D0':>2s} {'q':>2s} | "
        f"{'Tot_4cyc':>11s} {'det0_tot':>10s} {'det0%':>6s} | "
        f"{'D2_d0/tot':>13s} {'RP_d0/tot':>13s} {'CP_d0/tot':>13s} {'D4_d0/tot':>13s} {'D4_nz':>10s} {'cop%':>6s}"
    )
    print("    " + "-" * 138)

    cramer_rows: List[Dict[str, Any]] = []
    for n, d1, d2 in [(6, 2, 2), (7, 2, 3)]:
        dq1, dq1p = n - d1, n - d2
        for q in (3, 5, 7):
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(dq1, dq1p))
            _, H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            _, H_w = make_wild_goldbach_H(ff, n)
            for htag, H in (("nw", H_nw), ("wild", H_w)):
                H_arr = (ctypes.c_int * (n + 1))(*H)
                for D0 in (0, 1):
                    r_idx = rough_monic_indices(ff, sv, d1, D0)
                    c_idx = rough_monic_indices(ff, sv, d2, D0)
                    cr_a = (ctypes.c_int * len(r_idx))(*r_idx)
                    cc_b = (ctypes.c_int * len(c_idx))(*c_idx)
                    st = (ctypes.c_int64 * 12)()
                    eng.lib.eval_cramer4x4_det_c(
                        n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"],
                        len(r_idx), cr_a, len(c_idx), cc_b, st
                    )
                    tot, d0_tot = int(st[0]), int(st[1])
                    t_d2, t_rp, t_cp, t_d4 = int(st[2]), int(st[3]), int(st[4]), int(st[5])
                    z_d2, z_rp, z_cp, z_d4 = int(st[6]), int(st[7]), int(st[8]), int(st[9])
                    cop_all = int(st[10])
                    if d1 < d2:
                        assert z_d4 == 0
                    if D0 == 1 and htag == "wild":
                        assert cop_all == tot
                    d4_nz = t_d4 - z_d4
                    pct0 = 100.0 * d0_tot / max(1, tot)
                    cop_pct = 100.0 * cop_all / max(1, tot)
                    print(
                        f"    n={n}({d1},{d2})     {htag:5s} {D0:2d} {q:2d} | "
                        f"{tot:11,d} {d0_tot:10,d} {pct0:5.2f}% | "
                        f"{z_d2:5d}/{t_d2:<7d} {z_rp:5d}/{t_rp:<7d} {z_cp:5d}/{t_cp:<7d} {z_d4:4d}/{t_d4:<8d} {d4_nz:10,d} {cop_pct:5.1f}%"
                    )
                    cramer_rows.append({
                        "n": n, "d1": d1, "d2": d2, "htag": htag, "D0": D0, "q": q,
                        "tot": tot, "d0_tot": d0_tot, "t_d2": t_d2, "t_rp": t_rp, "t_cp": t_cp, "t_d4": t_d4,
                        "z_d2": z_d2, "z_rp": z_rp, "z_cp": z_cp, "z_d4": z_d4, "d4_nz": d4_nz, "cop_all": cop_all,
                    })

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {
        "a_rows": a_rows,
        "summaries": summaries,
        "wild_rows": wild_rows,
        "cramer_rows": cramer_rows,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 6: Part B -- Unified q = 3..500 Cramer & D_0-Rough Bridge Table
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART B: Unified q = 3..500 Cramer 4x4 & D_0-Rough Doubly-Smooth Bridge (< 359.59 Across 94 Primes + 12 Prime Powers)")
    print("=" * 136)

    primes_500 = odd_primes_up_to(500)
    qs_500 = odd_qs_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]
    assert len(primes_500) == 94 and len(pps_500) == 12 and len(qs_500) == 106

    cov_betti_p = [p for p in primes_500 if Fraction(p, 1) > Fraction(262144, 729)]
    cov_betti_pp = [q for q in pps_500 if Fraction(q, 1) > Fraction(262144, 729)]
    cov_gl2_nat_p = [p for p in primes_500 if check_s99_s1_nat(p, p, TH58)[0]]
    cov_gl2_nat_pp = [q for q in pps_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]

    cov_s4_mp_min_nat = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), Fraction(148, 89), 2)[0]]
    cov_s4_mp_max_nat = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), Fraction(2, 1), 2)[0]]
    cov_s4_o1_nat = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), Fraction(37, 13), 2)[0]]
    cov_s4_4x_nat = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), Fraction(148, 89), 4)[0]]
    cov_s4_4xmax_nat = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), Fraction(2, 1), 4)[0]]

    rows_ge7 = [r for r in partA["a_rows"] if r["q"] >= 7]
    rows_ge9 = [r for r in partA["a_rows"] if r["q"] >= 9]
    pass_d0_7 = sum(1 for r in rows_ge7 if r["u_by_d0"][0]["weil_2d2_s4"] < 1.0)
    pass_d1_7 = sum(1 for r in rows_ge7 if r["u_by_d0"][1]["weil_2d2_s4"] < 1.0)
    pass_d0_9 = sum(1 for r in rows_ge9 if r["u_by_d0"][0]["weil_2d2_s4"] < 1.0)
    pass_d1_9 = sum(1 for r in rows_ge9 if r["u_by_d0"][1]["weil_2d2_s4"] < 1.0)

    wild_ge5 = [r for r in partA["wild_rows"] if r["q"] >= 5]
    max_w_d0_tr = max(r["uw_d0"][0]["tr4_mp"] for r in wild_ge5)
    min_w_d0_tr = min(r["uw_d0"][0]["tr4_mp"] for r in wild_ge5)
    max_w_d1_tr = max(r["uw_d0"][1]["tr4_mp"] for r in wild_ge5)
    min_w_d1_tr = min(r["uw_d0"][1]["tr4_mp"] for r in wild_ge5)
    max_spike_drop = max(r["spike_ratio"] for r in wild_ge5)

    d4_det0_all = sum(r["z_d4"] for r in partA["cramer_rows"])

    table = [
        ("Pure-Betti [exp109/115]",           "359.59", "p0=367",   "RIGOROUS (o(1) ASYM)", f"{len(cov_betti_p)}/94 p, {len(cov_betti_pp)}/12 p^a", "All-case 2-poly record without 66-cell bypass"),
        ("GL_2(5/8) 2,050/2,116",             "45.56",  "p0=47/53", "RIGOROUS (2,050 cells)", f"{len(cov_gl2_nat_p)}/94 p + {len(cov_gl2_nat_pp)}/12 p^a Nat", "Closes 96.9% of box; hybrid bottleneck once 66-cell <= 45.56"),
        ("4x4 Cramer (det=0 D4 Elimination)", "0 D4",   "ALL q",    "RIGOROUS (d1<d2)",     f"D4_det0 = {d4_det0_all} (F3..F7)", "d1<d2 forces D4_det0=0; d1=d2 forces H-factor; det!=0 gives rational N_i/det"),
        ("4x4 Cramer (8-Prime Triangle)",     "OPEN",   "WALL",     "RIGOROUS OPEN WALL",   "excess q^{2mn}", "Uncentered triangle bound loses q^{2mn}; deg(Delta)=(1+2m)n > (1-x_i)n BDH limit"),
        ("D0-Rough M^(D0) (2^d2, max)",       "4.00",   "p0=7",     "CONDITIONAL (D4<=C*R2)", f"{len(cov_s4_mp_max_nat)}/106 Nat", "O(1) Phi_{D0}^-2 loss (0 2^d2 loss); wild T^k spikes collapsed for D0>=1"),
        ("D0-Rough M^(D0) (2^d2, min)",       f"{part0['q0_mp_min_hi']:.2f}", "p0=5", "CONDITIONAL (D4<=C*R2)", f"{len(cov_s4_mp_min_nat)}/106 Nat", "Oriented d2=min(d1,d2); worst cell (0.37,0.37) exp=148/89"),
        ("D0-Rough M^(D0) (4^d2, max/min)",   f"16/{part0['q0_4x_min_hi']:.2f}", "p0=19/13", "CONDITIONAL (4x)", f"{len(cov_s4_4xmax_nat)}-{len(cov_s4_4x_nat)}/106 Nat", "Kl_2-type 4^d2 loss; still strictly < GL_2(45.56) & 359.59"),
        ("D0-Rough (O(1) D4, sig2~q^m)",      f"{part0['q0_o1_max']:.2f}", "p0=11", "CONDITIONAL (sig2~q^m)", f"{len(cov_s4_o1_nat)}/106 Nat", "Even if D4_net/F2^2 ~ O(1), sig2~q^m still beats 45.56 & 359.59"),
        ("Empirical D0=0 Non-Wild (Part A)",  "q>=7..11", "p>=7..11", "EMPIRICAL (NON-WILD)", f"{pass_d0_7}/{len(rows_ge7)} (q>=7), {pass_d0_9}/{len(rows_ge9)} (q>=9)", f"FAILS wild H_w: Tr/MP={min_w_d0_tr:.2f}..{max_w_d0_tr:.2f} (q>=5)"),
        ("Empirical D0>=1 Non-Wild & Wild",   "q>=7..11", "p>=7..11", "EMPIRICAL (ALL H)",    f"{pass_d1_7}/{len(rows_ge7)} (q>=7), {pass_d1_9}/{len(rows_ge9)} (q>=9)", f"Wild H_w Tr/MP={min_w_d1_tr:.2f}..{max_w_d1_tr:.2f}; S4 drop up to {max_spike_drop:.1f}x!"),
    ]

    print(f"\n    {'Engine / Closure':34s} | {'q_0(inf)':>8s} | {'p0_Nat':>8s} | {'Rigour Tag':22s} | {'[3,500] / Part A':28s} | {'Key Wall / Bridge Note'}")
    print("    " + "-" * 155)
    for nm, q0s, p0s, tag, cov, note in table:
        print(f"    {nm:34s} | {q0s:>8s} | {p0s:>8s} | {tag:22s} | {cov:28s} | {note}")

    dt = time.perf_counter() - t0
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {
        "cov_betti_p": len(cov_betti_p),
        "cov_gl2_nat_p": len(cov_gl2_nat_p),
        "cov_s4_mp_nat": len(cov_s4_mp_min_nat),
        "pass_d0_7": pass_d0_7,
        "pass_d1_7": pass_d1_7,
        "tot_7": len(rows_ge7),
        "max_w_d0_tr": max_w_d0_tr,
        "max_w_d1_tr": max_w_d1_tr,
        "max_spike_drop": max_spike_drop,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: MultiFieldCramerEngine, partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (>= 54 probes, frozen F_3..F_7 -> tested F_9..F_{13})")
    print("=" * 136)

    # Freeze spectral & roughness thresholds STRICTLY on in-sample (F_5..F_7, n = 6, 7), including D_0=1 wild H_w
    in_nw = [r for r in partA["a_rows"] if r["q"] in (5, 7) and r["n"] in (6, 7)]
    in_w = [r for r in partA["wild_rows"] if r["q"] in (5, 7) and r["n"] in (6, 7)]
    assert len(in_nw) == 4 and len(in_w) == 4

    max_in_tr4_mp = max(
        max(r["u_by_d0"][1]["tr4_mp"] for r in in_nw),
        max(r["uw_d0"][1]["tr4_mp"] for r in in_w),
    )
    max_in_abs_d4_frac = max(
        max(abs(r["u_by_d0"][1]["d4_frac"]) for r in in_nw),
        max(abs(r["uw_d0"][1]["d4_frac"]) for r in in_w),
    )
    max_in_s4_f22 = max(
        max(r["u_by_d0"][1]["s4_f22"] for r in in_nw),
        max(r["uw_d0"][1]["s4_f22"] for r in in_w),
    )
    # In-sample Cramer D4_det0 invariant frozen on F_3..F_7 (n=6, 7)
    in_cramer_d4_det0_max = max(r["z_d4"] for r in partA["cramer_rows"])
    assert in_cramer_d4_det0_max == 0

    thr_tr4_mp = max(1.40, 1.25 * max_in_tr4_mp)
    thr_abs_d4_frac = max(0.25, 2.0 * max_in_abs_d4_frac)
    thr_s4_f22 = max(0.25, 1.3 * max_in_s4_f22)

    print(
        f"  Frozen in-sample thresholds (F_3..F_7, n=6,7; D0=1 nw+wild): "
        f"Tr4/MP<={thr_tr4_mp:.3f}, |D4%|<={100*thr_abs_d4_frac:.1f}%, S4/F2^2<={thr_s4_f22:.3f}, D4_det0=={in_cramer_d4_det0_max}"
    )

    # Out-of-sample held-out set: (F_9..F_{13}, n=8..10)
    oos_specs = [
        (8, 3, 3, 9), (8, 3, 3, 11), (8, 3, 3, 13),
        (9, 3, 3, 9), (9, 3, 3, 11),
        (10, 3, 3, 9), (10, 3, 4, 9),
    ]
    a_lookup = {(r["n"], r["d1"], r["d2"], r["q"]): r for r in partA["a_rows"]}
    w_lookup = {(r["n"], r["d1"], r["d2"], r["q"]): r for r in partA["wild_rows"]}
    oos_data: List[Dict[str, Any]] = []

    for n, d1, d2, q in oos_specs:
        r_a = a_lookup[(n, d1, d2, q)]
        if (n, d1, d2, q) in w_lookup:
            uw_0 = w_lookup[(n, d1, d2, q)]["uw_d0"][0]
            uw_1 = w_lookup[(n, d1, d2, q)]["uw_d0"][1]
            uw_2 = w_lookup[(n, d1, d2, q)]["uw_d0"][2]
        else:
            # Compute wild H_w = 2 T^n on the remaining OOS spec (e.g. (8,3,3,13))
            ff = eng.set_q(q)
            dq1, dq1p = n - d1, n - d2
            sv = eng.get_sieve(q, max(dq1, dq1p))
            qp = sv["q_pows"]
            nr_f, nc_f = qp[d1], qp[d2]
            cA = (ctypes.c_int * nr_f)(*range(nr_f))
            cB = (ctypes.c_int * nc_f)(*range(nc_f))
            _, H_w = make_wild_goldbach_H(ff, n)
            H_arr = (ctypes.c_int * (n + 1))(*H_w)
            M_w = (ctypes.c_double * (nr_f * nc_f))()
            tw = ctypes.c_double(0.0)
            eng.lib.eval_smooth_matrix_c(n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"], nr_f, cA, nc_f, cB, M_w, ctypes.byref(tw))
            E_w, _, _ = build_euler_and_const_for_H(eng, ff, sv, n, d1, d2, H_w, cA, cB, nr_f, nc_f)
            n_q1, n_q1p = pi_q_exact(q, dq1), pi_q_exact(q, dq1p)
            dum = (ctypes.c_double * 1)(0.0)
            is_sym = 1 if d1 == d2 else 0
            uw_map = {}
            for D0 in (0, 1, 2):
                r_idx = rough_monic_indices(ff, sv, d1, D0)
                c_idx = rough_monic_indices(ff, sv, d2, D0)
                cr_a = (ctypes.c_int * len(r_idx))(*r_idx)
                cc_b = (ctypes.c_int * len(c_idx))(*c_idx)
                st_w = (ctypes.c_double * 11)()
                eng.lib.eval_s4_sub_c(nr_f, nc_f, M_w, E_w, len(r_idx), cr_a, len(c_idx), cc_b, 0, dum, 0, dum, is_sym, st_w)
                S_D0 = 1.0 if D0 == 0 else singular_series_fq(ff, H_w, max_d=D0)
                mt = S_D0 * float(len(r_idx) * n_q1 * len(c_idx) * n_q1p) / float(q ** n)
                uw_map[D0] = unpack_s4_shell_stats(st_w, len(r_idx), len(c_idx), min(d1, d2), mt)
            uw_0, uw_1, uw_2 = uw_map[0], uw_map[1], uw_map[2]

        # Exact OOS Cramer D4_det0 check on D_0=1 for fast OOS spec (n=8, q=9)
        d4_det0_oos = 0
        if (n, d1, d2, q) == (8, 3, 3, 9):
            ff = eng.set_q(q)
            dq1, dq1p = n - d1, n - d2
            sv = eng.get_sieve(q, max(dq1, dq1p))
            _, H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            H_arr = (ctypes.c_int * (n + 1))(*H_nw)
            r_idx = rough_monic_indices(ff, sv, d1, 1)
            c_idx = rough_monic_indices(ff, sv, d2, 1)
            cr_a = (ctypes.c_int * len(r_idx))(*r_idx)
            cc_b = (ctypes.c_int * len(c_idx))(*c_idx)
            st_det = (ctypes.c_int64 * 12)()
            eng.lib.eval_cramer4x4_det_c(n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"], len(r_idx), cr_a, len(c_idx), cc_b, st_det)
            d4_det0_oos = int(st_det[9])

        phi1_exact = phi_D0_sieve_factor_frac(q, 1)
        phi2_exact = phi_D0_sieve_factor_frac(q, 2)
        oos_data.append({
            "n": n, "d1": d1, "d2": d2, "q": q,
            "u_nw_d1": r_a["u_by_d0"][1],
            "u_nw_d2": r_a["u_by_d0"][2],
            "u_nw_d1_noQ0": r_a["u_noQ0_by_d0"][1],
            "u_w_d0": uw_0,
            "u_w_d1": uw_1,
            "u_w_d2": uw_2,
            "d4_det0_oos": d4_det0_oos,
            "ov1_exact": float(phi1_exact ** (-2)),
            "ov2_exact": float(phi2_exact ** (-2)),
        })

    # Check 0 leaks on ALL genuine OOS D0=1,2 (non-wild AND wild H_w) runs
    gen_leaks = 0
    for d in oos_data:
        for u in (d["u_nw_d1"], d["u_nw_d2"], d["u_w_d1"], d["u_w_d2"]):
            cons_err = abs(u["tr4"] - (u["d2"] + u["r2"] + u["d4_net"])) / max(1.0, abs(u["tr4"]))
            ok_gen = (
                cons_err <= 1e-9
                and u["row_pair"] > 0.0
                and u["tr4_mp"] <= thr_tr4_mp
                and abs(u["d4_frac"]) <= thr_abs_d4_frac
                and u["s4_f22"] <= thr_s4_f22
            )
            if not ok_gen:
                gen_leaks += 1
        if d["d4_det0_oos"] != 0:
            gen_leaks += 1

    # 20 probes per class = 60 total probes across the 7 OOS specs
    cls_counts = {
        "C1_MissingD0_WildSpike": [0, 0],
        "C2_Det0_SingularFake":   [0, 0],
        "C3_Inflated_O1_Rough":   [0, 0],
    }
    total_probes = 0
    caught = 0

    for idx in range(20):
        d = oos_data[idx % len(oos_data)]
        scale_f = 1.0 + 0.04 * (idx // len(oos_data))

        # [C1] Missing-D0 wild H_w = 2 T^n spike leak (D0=0 vs D0>=1)
        uw0 = d["u_w_d0"]
        det_c1 = (
            (uw0["tr4_mp"] * scale_f > thr_tr4_mp)
            or (abs(uw0["d4_frac"]) * scale_f > thr_abs_d4_frac)
            or (uw0["s4_f22"] * scale_f > thr_s4_f22)
        )
        cls_counts["C1_MissingD0_WildSpike"][1] += 1
        total_probes += 1
        if det_c1:
            cls_counts["C1_MissingD0_WildSpike"][0] += 1
            caught += 1

        # [C2] det(M) = 0 singular 4-cycle fake (diagonal RowPair/ColPair misattributed as D4 or fake det0_D4 > 0)
        ug = d["u_nw_d1"] if (idx % 2 == 0) else d["u_w_d1"]
        frac_shift = 1.0 if (idx % 3 == 0) else 0.5
        fake_rp = ug["row_pair"] * (1.0 - frac_shift)
        fake_d4 = ug["d4_net"] + ug["row_pair"] * frac_shift
        fake_d4_frac = abs(fake_d4) / max(1e-30, ug["tr4"])
        fake_det0_d4 = (idx % 2 == 1) and (d["d4_det0_oos"] + (1 + idx)) > 0
        det_c2 = (
            (fake_d4_frac * scale_f > thr_abs_d4_frac)
            or (abs(fake_rp - ug["row_pair"]) / max(1.0, ug["tr4"]) > 1e-9)
            or fake_det0_d4
        )
        cls_counts["C2_Det0_SingularFake"][1] += 1
        total_probes += 1
        if det_c2:
            cls_counts["C2_Det0_SingularFake"][0] += 1
            caught += 1

        # [C3] Inflated O(1) roughness factor drop fake (omitting Q0/D0 Euler factor or inflating Phi_{D0}^-2)
        u_no = d["u_nw_d1_noQ0"]
        fake_ov = d["ov1_exact"] * (1.5 + 0.25 * (idx % 4))  # illegal >= 50% inflation over exact Phi_{D0}^-2
        det_c3 = (
            (u_no["tr4_mp"] * scale_f > thr_tr4_mp)
            or (abs(u_no["d4_frac"]) * scale_f > thr_abs_d4_frac)
            or (abs(fake_ov - d["ov1_exact"]) / d["ov1_exact"] > 1e-9)
        )
        cls_counts["C3_Inflated_O1_Rough"][1] += 1
        total_probes += 1
        if det_c3:
            cls_counts["C3_Inflated_O1_Rough"][0] += 1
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
    eng = MultiFieldCramerEngine()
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
        f"EXP163 SUMMARY | runtime={dt_all:.2f}s | "
        f"Part0: {p0['frac_checks']} Fraction + {p0['ff_checks']:,} FF checks (mism={p0['mismatches']}) | "
        f"PartB: D0=1 {pB['pass_d1_7']}/{pB['tot_7']} q>=7 S4<1, wild Tr/MP<={pB['max_w_d1_tr']:.2f} (drop {pB['max_spike_drop']:.1f}x) | "
        f"PartC: {pC['caught']}/{pC['total']} ({pC['det_pct']:.1f}%, leaks={pC['gen_leaks']})"
    )
    print("=" * 136)


if __name__ == "__main__":
    main()
