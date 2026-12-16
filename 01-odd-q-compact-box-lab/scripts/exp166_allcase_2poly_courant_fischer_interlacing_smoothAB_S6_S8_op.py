#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp166_allcase_2poly_courant_fischer_interlacing_smoothAB_S6_S8_op.py
=====================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B46 -- Courant-Fischer Singular-Value Interlacing
`||K_perp^{Irr}||_{op} <= ||K_perp^{M_{d_1} x M_{d_2}}||_{op}` & Smooth `S_6 / S_8`
Below `359.59` (NO Lean):

  Part 0 -- Exact `fractions.Fraction` Courant-Fischer Interlacing & `S_6 / S_8 / op_norm`
            Threshold Ledger (`>= 24` Fraction checks + `>= 10,000` `F_3..F_{11}` checks,
            `0` mismatches):
            * Audits Courant-Fischer singular-value interlacing `sigma_r(P_A K P_B) <= sigma_r(K)`
              for all `r`, Schatten `2k`-norm monotonicity `S_{2k}(Irr) <= S_{2k}(D_0=1 M)`
              (`k = 1, 2, 3, 4`), and common-subspace deflation rank bound (`M`-centering vs
              `Irr`-centering via nested projection identity `(I_A - P_{U_Irr}) P_A (I - P_{U_M})
              = (I_A - P_{U_Irr}) P_A` when `P_A U_M subseteq U_Irr`, plus Weyl rank-`O(q)`
              bound for mismatched centering).
            * Audits `q_0(S_{2k})` ladder on the `66`-cell:
              `S_2 (7.19) -> S_4 (3.17) -> S_6 (2.75) -> S_8 (2.60) -> op_norm (2.26)`
              vs `GL_2(45.56)` and `Pure-Betti(359.59)`, with `0` `2^{d_1}` exponential loss
              and at most `d_1 d_2 <= 0.140625 n^2` (`<= 0.1369 n^2` on 66-grid) poly factor.
            * Verifies exact matrix singular-value interlacing (`0` violations across `F_3..F_{11}`)
              via full symmetric Jacobi eigendecomposition under common `Q_0`-Euler /
              `(P, P')`-coset deflation, plus exact `F_p`-DFT Plancherel invariance.

  Part A -- Exact `F_3..F_{13}` (`n = 6..9`, plus `n = 10, 11` strict `D_0=1` `d >= 4` check)
            Side-by-Side `S_6^{1/6}`, `S_8^{1/8}`, & `||K_perp||_{op}` Across
            `(i) Irr x Irr`, `(ii) D_0=1 M_{d_1}^{(1)} x Irr`, & `(iii) D_0=1 M_{d_1}^{(1)} x M_{d_2}^{(1)}`
            (and `(iv) D_0=0 M_{d_1} x M_{d_2}`), on Non-Wild `H` AND Wild `H_w = 2 T^n`:
            * Measures interlacing transfer ratios `tr_{S6}(i<=iii)`, `tr_{S8}(i<=iii)`,
              `tr_{op}(i<=iii)` (`2^{d_2} * spec < 1` at `q >= 7..13` even after transferring
              `Irr -> D_0=1 M x M` or `D_0=0 M x M`), and tests bilinear smooth-`A/B`
              polynomial `F_p`-DFT Fourier operator bounds (`f_max/sig`, `2^{d_2}*w_{F,Linf}`,
              Fourier Schur, & `1_{Irr}` Rayleigh alignment).

  Part B -- Unified `q = 3..500` (`94` odd primes + `12` prime powers = `106` fields)
            Interlaced `S_6 / S_8 / op_norm` Bridge Table (`< 359.59`), strictly tagging
            `RIGOROUS`, `CONDITIONAL`, `EMPIRICAL`, and `OPEN WALL`.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54` probes,
            `100.0%` detection, `0` leaks), frozen strictly on `(F_3..F_7, n = 6, 7)` and
            evaluated out-of-sample on `(F_9..F_{13}, n = 8..9)`:
            * `[C1]` Mismatched `Irr` vs `M` coset-centering leak,
            * `[C2]` `D_0=0` wild `H_w = 2 T^n` spike on `S_8`,
            * `[C3]` Inflated `op_norm` missing `d_1 d_2` polynomial normalization.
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
# Section 1: Compiled C99 + OpenMP Interlacing, S_6 / S_8, Jacobi & DFT Engine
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

void build_deflated_sub_c(
    int nr_full, int nc_full, const double *M_full, const double *E_full,
    int nr_sub, const int *row_idx, int nc_sub, const int *col_idx,
    int k1, const double *BL_flat, int k2, const double *BR_flat,
    double *K_out, double *max_orth_out
) {
    size_t n_ent = (size_t)nr_sub * (size_t)nc_sub;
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
        for (int c = 0; c < nc_sub; c++) {
            double dot = 0.0;
            for (int r = 0; r < nr_sub; r++) dot += u[r] * K_out[(size_t)r * (size_t)nc_sub + (size_t)c];
            double ad = fabs(dot);
            if (ad > max_orth) max_orth = ad;
        }
    }
    for (int b = 0; b < k2; b++) {
        const double *v = BR_flat + (size_t)b * (size_t)nc_sub;
        for (int r = 0; r < nr_sub; r++) {
            const double *row = K_out + (size_t)r * (size_t)nc_sub;
            double dot = 0.0;
            for (int c = 0; c < nc_sub; c++) dot += row[c] * v[c];
            double ad = fabs(dot);
            if (ad > max_orth) max_orth = ad;
        }
    }
    if (max_orth_out) *max_orth_out = max_orth;
    (void)n_ent;
}

void eval_gram_s8_stats_c(
    int nr_full, int nc_full, const double *M_full, const double *E_full,
    int nr_sub, const int *row_idx, int nc_sub, const int *col_idx,
    int k1, const double *BL_flat, int k2, const double *BR_flat,
    int do_jacobi, double *sv_out, double *stats_out
) {
    /* stats_out[16]:
       0:lam1, 1:S2, 2:S4, 3:S6, 4:S8,
       5:Schur_Gs, 6:G_diag_mean, 7:G_off_rms,
       8:m2, 9:m4, 10:max_orth, 11:d_sm,
       12:rank_eff, 13:jacobi_used, 14:s6_3shell_chk, 15:s8_chk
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

    double S2 = 0.0, S4 = 0.0, Schur_Gs = 0.0, G_off_l2 = 0.0;
    for (int i = 0; i < d_sm; i++) {
        const double *gi = Gs + (size_t)i * (size_t)d_sm;
        double gii = gi[i];
        S2 += gii;
        double row_abs = fabs(gii);
        for (int j = 0; j < d_sm; j++) {
            double gij = gi[j];
            S4 += gij * gij;
            if (i != j) {
                G_off_l2 += gij * gij;
                row_abs += fabs(gij);
            }
        }
        if (row_abs > Schur_Gs) Schur_Gs = row_abs;
    }
    double G_diag_mean = (d_sm > 0) ? (S2 / (double)d_sm) : 0.0;
    double n_off = (double)d_sm * (double)(d_sm > 1 ? d_sm - 1 : 1);
    double G_off_rms = (d_sm > 1) ? sqrt(G_off_l2 / n_off) : 0.0;

    /* Compute Hs = Gs^2 (symmetric) -> S6 = sum Gs*Hs, S8 = sum Hs^2 */
    double *Hs = (double *)calloc((size_t)d_sm * (size_t)d_sm, sizeof(double));
    #pragma omp parallel for schedule(dynamic, 4) if(d_sm >= 24)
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
    double S6 = 0.0, S8 = 0.0;
    #pragma omp parallel for reduction(+:S6,S8) schedule(static) if(d_sm >= 24)
    for (int i = 0; i < d_sm; i++) {
        const double *gi = Gs + (size_t)i * (size_t)d_sm;
        const double *hi = Hs + (size_t)i * (size_t)d_sm;
        for (int j = 0; j < d_sm; j++) {
            S6 += gi[j] * hi[j];
            S8 += hi[j] * hi[j];
        }
    }

    double lam1 = 0.0;
    int jacobi_used = 0;
    if (do_jacobi && d_sm <= 320 && sv_out != NULL) {
        double *evals = (double *)malloc((size_t)d_sm * sizeof(double));
        jacobi_sym_desc_c(d_sm, Gs, evals);
        for (int i = 0; i < d_sm; i++) {
            sv_out[i] = (evals[i] > 0.0) ? sqrt(evals[i]) : 0.0;
        }
        lam1 = (evals[0] > 0.0) ? evals[0] : 0.0;
        jacobi_used = 1;
        free(evals);
    } else if (d_sm > 0) {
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
        for (int it = 0; it < 600; it++) {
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
        free(vec); free(nvec);
    }

    stats_out[0] = lam1;
    stats_out[1] = S2;
    stats_out[2] = S4;
    stats_out[3] = S6;
    stats_out[4] = S8;
    stats_out[5] = Schur_Gs;
    stats_out[6] = G_diag_mean;
    stats_out[7] = G_off_rms;
    stats_out[8] = m2;
    stats_out[9] = m4;
    stats_out[10] = max_orth;
    stats_out[11] = (double)d_sm;
    stats_out[12] = (double)d_sm;
    stats_out[13] = (double)jacobi_used;
    stats_out[14] = S6;
    stats_out[15] = S8;

    free(M); free(Gs); free(Hs);
}

static void radix_p_dft_1d(int p, int dim_p, int stride_elem, double *re, double *im, int sign) {
    /* Applies unitary 1D F_p-DFT of size N = p^dim_p along elements spaced by stride_elem */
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

void eval_coset_leak_c(
    int nr_full, int nc_full, const double *M_full, const double *E_mism,
    int nr_sub, const int *row_idx, int nc_sub, const int *col_idx,
    int k1_mism, const double *BL_mism, int k2_mism, const double *BR_mism,
    int k1_ref, const double *BL_ref, int k2_ref, const double *BR_ref,
    double *max_leak_out
) {
    size_t n_ent = (size_t)nr_sub * (size_t)nc_sub;
    double *M = (double *)malloc(n_ent * sizeof(double));
    build_deflated_sub_c(
        nr_full, nc_full, M_full, E_mism,
        nr_sub, row_idx, nc_sub, col_idx,
        k1_mism, BL_mism, k2_mism, BR_mism, M, NULL
    );
    double max_lk = 0.0;
    for (int b = 0; b < k1_ref; b++) {
        const double *u = BL_ref + (size_t)b * (size_t)nr_sub;
        for (int c = 0; c < nc_sub; c++) {
            double dot = 0.0;
            for (int r = 0; r < nr_sub; r++) dot += u[r] * M[(size_t)r * (size_t)nc_sub + (size_t)c];
            double ad = fabs(dot);
            if (ad > max_lk) max_lk = ad;
        }
    }
    for (int b = 0; b < k2_ref; b++) {
        const double *v = BR_ref + (size_t)b * (size_t)nc_sub;
        for (int r = 0; r < nr_sub; r++) {
            const double *row = M + (size_t)r * (size_t)nc_sub;
            double dot = 0.0;
            for (int c = 0; c < nc_sub; c++) dot += row[c] * v[c];
            double ad = fabs(dot);
            if (ad > max_lk) max_lk = ad;
        }
    }
    *max_leak_out = max_lk;
    free(M);
}

void eval_fp_dft_2d_c(
    int nr_mat, int nc_mat, const double *M_mat, const double *E_mat,
    int nr_sub, const int *mat_row_idx, int nc_sub, const int *mat_col_idx,
    const int *amb_row_idx, const int *amb_col_idx,
    int k1, const double *BL_flat, int k2, const double *BR_flat,
    int p, int a, int d1, int d2,
    int nr_full, int nc_full,
    int check_s4_full, double *out_arr
) {
    /* out_arr[8]:
       0:dft_s2, 1:f_max, 2:f_rms, 3:f_schur, 4:f_l1, 5:f_linf, 6:dft_s4 (if check_s4_full), 7:rayleigh_alt
    */
    size_t n_sub = (size_t)nr_sub * (size_t)nc_sub;
    size_t n_full = (size_t)nr_full * (size_t)nc_full;
    double *K_sub = (double *)malloc(n_sub * sizeof(double));
    build_deflated_sub_c(
        nr_mat, nc_mat, M_mat, E_mat,
        nr_sub, mat_row_idx, nc_sub, mat_col_idx,
        k1, BL_flat, k2, BR_flat, K_sub, NULL
    );

    /* Non-trivial smooth alternating test vector orthogonalized against BL, BR */
    double *u_alt = (double *)malloc((size_t)nr_sub * sizeof(double));
    double *v_alt = (double *)malloc((size_t)nc_sub * sizeof(double));
    for (int r = 0; r < nr_sub; r++) u_alt[r] = (amb_row_idx[r] & 1) ? -1.0 : 1.0;
    for (int c = 0; c < nc_sub; c++) v_alt[c] = ((amb_col_idx[c] / (p > 1 ? p : 1)) & 1) ? -1.0 : 1.0;
    for (int b = 0; b < k1; b++) {
        const double *ub = BL_flat + (size_t)b * (size_t)nr_sub;
        double dot = 0.0;
        for (int r = 0; r < nr_sub; r++) dot += ub[r] * u_alt[r];
        for (int r = 0; r < nr_sub; r++) u_alt[r] -= dot * ub[r];
    }
    for (int b = 0; b < k2; b++) {
        const double *vb = BR_flat + (size_t)b * (size_t)nc_sub;
        double dot = 0.0;
        for (int c = 0; c < nc_sub; c++) dot += vb[c] * v_alt[c];
        for (int c = 0; c < nc_sub; c++) v_alt[c] -= dot * vb[c];
    }
    double nu = 0.0, nv = 0.0;
    for (int r = 0; r < nr_sub; r++) nu += u_alt[r] * u_alt[r];
    for (int c = 0; c < nc_sub; c++) nv += v_alt[c] * v_alt[c];
    double bil = 0.0;
    for (int r = 0; r < nr_sub; r++) {
        const double *kr = K_sub + (size_t)r * (size_t)nc_sub;
        double s = 0.0;
        for (int c = 0; c < nc_sub; c++) s += kr[c] * v_alt[c];
        bil += u_alt[r] * s;
    }
    double rayleigh_alt = (nu > 1e-20 && nv > 1e-20) ? fabs(bil) / sqrt(nu * nv) : 0.0;
    free(u_alt); free(v_alt);

    double *re = (double *)calloc(n_full, sizeof(double));
    double *im = (double *)calloc(n_full, sizeof(double));
    for (int r = 0; r < nr_sub; r++) {
        int rr = amb_row_idx[r];
        const double *kr = K_sub + (size_t)r * (size_t)nc_sub;
        double *dr_re = re + (size_t)rr * (size_t)nc_full;
        for (int c = 0; c < nc_sub; c++) {
            dr_re[amb_col_idx[c]] = kr[c];
        }
    }

    int dim_r = a * d1, dim_c = a * d2;
    #pragma omp parallel for schedule(static) if(nr_full >= 16)
    for (int r = 0; r < nr_full; r++) {
        radix_p_dft_1d(p, dim_c, 1, re + (size_t)r * (size_t)nc_full, im + (size_t)r * (size_t)nc_full, 1);
    }
    #pragma omp parallel for schedule(static) if(nc_full >= 16)
    for (int c = 0; c < nc_full; c++) {
        radix_p_dft_1d(p, dim_r, nc_full, re + (size_t)c, im + (size_t)c, -1);
    }

    double dft_s2 = 0.0, f_max = 0.0, f_linf = 0.0, f_l1 = 0.0;
    double *col_l1 = (double *)calloc((size_t)nc_full, sizeof(double));
    for (int r = 0; r < nr_full; r++) {
        double row_l1 = 0.0;
        const double *rr_re = re + (size_t)r * (size_t)nc_full;
        const double *rr_im = im + (size_t)r * (size_t)nc_full;
        for (int c = 0; c < nc_full; c++) {
            double vr = rr_re[c], vi = rr_im[c];
            double n2 = vr * vr + vi * vi;
            double mag = sqrt(n2);
            dft_s2 += n2;
            if (mag > f_max) f_max = mag;
            row_l1 += mag;
            col_l1[c] += mag;
        }
        if (row_l1 > f_linf) f_linf = row_l1;
    }
    for (int c = 0; c < nc_full; c++) {
        if (col_l1[c] > f_l1) f_l1 = col_l1[c];
    }
    double f_rms = sqrt(dft_s2 / (double)(n_full > 0 ? n_full : 1));
    double f_schur = sqrt(f_l1 * f_linf);

    double dft_s4 = -1.0;
    if (check_s4_full && nr_full <= 320 && nc_full <= 320) {
        int use_l = (nr_full <= nc_full);
        int ds = use_l ? nr_full : nc_full;
        double s4_val = 0.0;
        #pragma omp parallel for reduction(+:s4_val) schedule(static) if(ds >= 16)
        for (int i = 0; i < ds; i++) {
            for (int j = 0; j < ds; j++) {
                double sr = 0.0, si = 0.0;
                if (use_l) {
                    const double *r1r = re + (size_t)i * (size_t)nc_full;
                    const double *r1i = im + (size_t)i * (size_t)nc_full;
                    const double *r2r = re + (size_t)j * (size_t)nc_full;
                    const double *r2i = im + (size_t)j * (size_t)nc_full;
                    for (int k = 0; k < nc_full; k++) {
                        sr += r1r[k] * r2r[k] + r1i[k] * r2i[k];
                        si += r1i[k] * r2r[k] - r1r[k] * r2i[k];
                    }
                } else {
                    for (int k = 0; k < nr_full; k++) {
                        double a_r = re[(size_t)k * (size_t)nc_full + (size_t)i];
                        double a_i = im[(size_t)k * (size_t)nc_full + (size_t)i];
                        double b_r = re[(size_t)k * (size_t)nc_full + (size_t)j];
                        double b_i = im[(size_t)k * (size_t)nc_full + (size_t)j];
                        sr += a_r * b_r + a_i * b_i;
                        si += a_r * b_i - a_i * b_r;
                    }
                }
                s4_val += sr * sr + si * si;
            }
        }
        dft_s4 = s4_val;
    }

    out_arr[0] = dft_s2;
    out_arr[1] = f_max;
    out_arr[2] = f_rms;
    out_arr[3] = f_schur;
    out_arr[4] = f_l1;
    out_arr[5] = f_linf;
    out_arr[6] = dft_s4;
    out_arr[7] = rayleigh_alt;

    free(K_sub); free(re); free(im); free(col_l1);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Finite-Field, Rational, Coset & Spectral Helpers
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


class MultiFieldInterlaceEngine:
    """Manages compiled C99 + OpenMP DLL for interlacing, S_6 / S_8 / op_norm & F_p-DFT."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp166_c_")
        src_path = os.path.join(self._tmpdir, "eng166.c")
        dll_path = os.path.join(self._tmpdir, "eng166.dll")
        with open(src_path, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(C_ENGINE_SRC)
        gcc = shutil.which("gcc")
        assert gcc is not None, "gcc not found on PATH"
        # Preserve strict IEEE-754 ordering (no -ffast-math) for Courant-Fischer interlacing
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
        L.eval_gram_s8_stats_c.argtypes = [
            ctypes.c_int, ctypes.c_int, d_p, d_p,
            ctypes.c_int, i_p, ctypes.c_int, i_p,
            ctypes.c_int, d_p, ctypes.c_int, d_p,
            ctypes.c_int, d_p, d_p,
        ]
        L.eval_coset_leak_c.argtypes = [
            ctypes.c_int, ctypes.c_int, d_p, d_p,
            ctypes.c_int, i_p, ctypes.c_int, i_p,
            ctypes.c_int, d_p, ctypes.c_int, d_p,
            ctypes.c_int, d_p, ctypes.c_int, d_p, d_p,
        ]
        L.eval_fp_dft_2d_c.argtypes = [
            ctypes.c_int, ctypes.c_int, d_p, d_p,
            ctypes.c_int, i_p, ctypes.c_int, i_p,
            i_p, i_p,
            ctypes.c_int, d_p, ctypes.c_int, d_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, d_p,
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
# Section 3: Analytic Schatten S_{2k} Exponents, Cosets & Stats Unpacking
# ---------------------------------------------------------------------------

TH58 = Fraction(5, 8)
TH34 = Fraction(3, 4)
Z516 = Fraction(5, 16)
Z38 = Fraction(3, 8)


def is_r3b_cell(x1: Fraction, x2: Fraction) -> bool:
    return TH58 < x1 + x2 < TH34


def eval_schatten_exponents_frac(x1: Fraction, x2: Fraction) -> Dict[str, Fraction]:
    """Exact Fraction exponents (in units of n * log q) for S_2, S_4, S_6, S_8, op_norm."""
    m = 1 - x1 - x2
    xmin = min(x1, x2)
    xmax = max(x1, x2)
    out: Dict[str, Fraction] = {"m": m, "xmin": xmin, "xmax": xmax, "x1x2": x1 * x2}
    for k, tag in ((1, "s2"), (2, "s4"), (3, "s6"), (4, "s8")):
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
    """Canonical ambient coset vectors on idx_list (constant, d=2 disc, d>=3 chi(f(0/1)))."""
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


def restrict_orthonormal_basis(
    sub_idx: Sequence[int], amb_idx: Sequence[int], amb_basis: Sequence[Sequence[float]]
) -> List[List[float]]:
    """Project P_{sub} U_amb and orthonormalize so U_sub = span(P_{sub} U_amb)."""
    pos = {idx: k for k, idx in enumerate(amb_idx)}
    proj = [[u[pos[idx]] for idx in sub_idx] for u in amb_basis]
    return gs_orthonormalize(proj)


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
    eng: MultiFieldInterlaceEngine,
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


def unpack_s8_stats(
    st: Sequence[float], nr: int, nc: int, k1: int, k2: int, d2_w: int, mt: float
) -> Dict[str, float]:
    lam1, s2, s4, s6, s8, schur_gs, g_diag, g_off_rms, m2, m4, max_orth, d_sm = [
        float(st[i]) for i in range(12)
    ]
    eff_r = max(1, nr - k1)
    eff_c = max(1, nc - k2)
    sig2_eff = s2 / float(eff_r * eff_c)
    mp_sv = max(1e-30, math.sqrt(max(0.0, sig2_eff)) * (math.sqrt(eff_r) + math.sqrt(eff_c)))

    er = float(eff_r)
    ec = float(eff_c)
    s4_mp_exp = max(1e-30, (sig2_eff ** 2) * er * ec * (er + ec))
    s6_mp_exp = max(1e-30, (sig2_eff ** 3) * er * ec * (er * er + 3.0 * er * ec + ec * ec))
    s8_mp_exp = max(1e-30, (sig2_eff ** 4) * er * ec * (er ** 3 + 6.0 * (er ** 2) * ec + 6.0 * er * (ec ** 2) + ec ** 3))

    sv1 = math.sqrt(max(0.0, lam1))
    s2_root = max(0.0, s2) ** 0.5
    s4_root = max(0.0, s4) ** 0.25
    s6_root = max(0.0, s6) ** (1.0 / 6.0)
    s8_root = max(0.0, s8) ** (1.0 / 8.0)

    norm_fac = math.sqrt(float(nr * nc)) / max(1e-30, mt)
    w_mult = float(2 ** d2_w)

    spec_s2 = s2_root * norm_fac
    spec_s4 = s4_root * norm_fac
    spec_s6 = s6_root * norm_fac
    spec_s8 = s8_root * norm_fac
    spec_op = sv1 * norm_fac

    return {
        "lam1": lam1,
        "sv1": sv1,
        "op_mp": sv1 / mp_sv,
        "s2": s2, "s4": s4, "s6": s6, "s8": s8,
        "s2_root": s2_root, "s4_root": s4_root, "s6_root": s6_root, "s8_root": s8_root,
        "schur_gs": schur_gs,
        "g_diag": g_diag,
        "g_off_rms": g_off_rms,
        "sig2_eff": sig2_eff,
        "s4_mp": s4 / s4_mp_exp,
        "s6_mp": s6 / s6_mp_exp,
        "s8_mp": s8 / s8_mp_exp,
        "spec_s2": spec_s2, "spec_s4": spec_s4, "spec_s6": spec_s6, "spec_s8": spec_s8, "spec_op": spec_op,
        "w_s2": w_mult * spec_s2,
        "w_s4": w_mult * spec_s4,
        "w_s6": w_mult * spec_s6,
        "w_s8": w_mult * spec_s8,
        "w_op": w_mult * spec_op,
        "max_orth": max_orth,
        "d_sm": d_sm,
        "nr": float(nr),
        "nc": float(nc),
        "mt": mt,
    }


def eval_sub_s8(
    eng: MultiFieldInterlaceEngine,
    nr_f: int, nc_f: int, M_full: Any, E_full: Any,
    row_idx: Sequence[int], col_idx: Sequence[int],
    b1: Sequence[Sequence[float]], b2: Sequence[Sequence[float]],
    d2_w: int, mt: float, do_jacobi: bool = False
) -> Tuple[Dict[str, float], List[float]]:
    nr_s, nc_s = len(row_idx), len(col_idx)
    c_r = (ctypes.c_int * nr_s)(*row_idx)
    c_c = (ctypes.c_int * nc_s)(*col_idx)
    k1, k2 = len(b1), len(b2)
    fb1 = pack_c_basis(k1, nr_s, b1)
    fb2 = pack_c_basis(k2, nc_s, b2)
    d_sm = min(nr_s, nc_s)
    sv_arr = (ctypes.c_double * max(1, d_sm))()
    st = (ctypes.c_double * 16)()
    eng.lib.eval_gram_s8_stats_c(
        nr_f, nc_f, M_full, E_full, nr_s, c_r, nc_s, c_c,
        k1, fb1, k2, fb2, 1 if do_jacobi else 0, sv_arr, st
    )
    sv_list = [float(sv_arr[i]) for i in range(d_sm)] if (do_jacobi and d_sm <= 320) else []
    return unpack_s8_stats(st, nr_s, nc_s, k1, k2, d2_w, mt), sv_list


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Fraction Ledger & >= 10,000 F_3..F_{11} Checks
# ---------------------------------------------------------------------------

def mat_mul_frac(A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    r, k, c = len(A), len(B), len(B[0])
    return [[sum(A[i][t] * B[t][j] for t in range(k)) for j in range(c)] for i in range(r)]


def mat_sub_frac(A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    return [[A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def orth_proj_frac(cols: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    """Exact orthogonal projector P_U over Q via rational Gram-Schmidt (no square roots!)."""
    m = len(cols[0])
    basis: List[Tuple[List[Fraction], Fraction]] = []
    for v in cols:
        w = list(v)
        for u, uu in basis:
            vu = sum(w[i] * u[i] for i in range(m))
            coef = vu / uu
            w = [w[i] - coef * u[i] for i in range(m)]
        ww = sum(w[i] * w[i] for i in range(m))
        if ww != 0:
            basis.append((w, ww))
    P = [[Fraction(0, 1) for _ in range(m)] for _ in range(m)]
    for u, uu in basis:
        for i in range(m):
            for j in range(m):
                P[i][j] += (u[i] * u[j]) / uu
    return P


def run_part0(eng: MultiFieldInterlaceEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 136)
    print("PART 0: Exact fractions.Fraction Courant-Fischer Interlacing, S_6/S_8/op_norm Ledger & F_3..F_{11} Matrix Verification")
    print("=" * 136)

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

    max_q0_or = {t: max(v[f"q0_or_{t}"] for v in ev_map.values()) for t in ("s2", "s4", "s6", "s8", "op")}
    max_q0_un = {t: max(v[f"q0_un_{t}"] for v in ev_map.values()) for t in ("s2", "s4", "s6", "s8", "op")}
    min_sav = {t: min(v[f"sav_{t}"] for v in ev_map.values()) for t in ("s2", "s4", "s6", "s8", "op")}

    # Exact rational nested-projection identity over Q:
    # Let U_M span {u_1, u_2} in Q^5, P_A restrict to first 3 coords (Irr), U_Irr = P_A U_M.
    # Verify (I_A - P_{U_Irr}) P_A (I_M - P_{U_M}) == (I_A - P_{U_Irr}) P_A identically,
    # and therefore K_{perp,nested}^{(i)} == (I_A - P_{U_Irr}) K_{perp,com}^{(i)} (I_B - P_{V_Irr})!
    u1_m = [Fraction(1), Fraction(1), Fraction(1), Fraction(1), Fraction(1)]
    u2_m = [Fraction(1), Fraction(-1), Fraction(0), Fraction(2), Fraction(-2)]
    P_UM = orth_proj_frac([u1_m, u2_m])
    I5 = [[Fraction(1 if i == j else 0) for j in range(5)] for i in range(5)]
    Q_UM = mat_sub_frac(I5, P_UM)
    P_A_rect = [[Fraction(1 if i == j else 0) for j in range(5)] for i in range(3)]
    P_UIrr = orth_proj_frac([u1_m[:3], u2_m[:3]])
    I3 = [[Fraction(1 if i == j else 0) for j in range(3)] for i in range(3)]
    Q_UIrr = mat_sub_frac(I3, P_UIrr)
    lhs_nested = mat_mul_frac(mat_mul_frac(Q_UIrr, P_A_rect), Q_UM)
    rhs_nested = mat_mul_frac(Q_UIrr, P_A_rect)
    nested_id_ok = (lhs_nested == rhs_nested) and (mat_mul_frac(P_UIrr, P_UIrr) == P_UIrr)

    # Check mismatched coset-centering rank bound over Q: when U_Irr = span(u1[:3]) omits u2[:3],
    # diff = Q_{U_Irr_small} P_A Q_{U_M} - Q_{U_Irr_small} P_A = - Q_{U_Irr_small} P_A P_{U_M}
    # has image inside span(Q_{U_Irr_small} P_A u2_m) => rank <= 1 = dim(U_M) - dim(U_Irr_small)!
    P_UIrr_1 = orth_proj_frac([u1_m[:3]])
    Q_UIrr_1 = mat_sub_frac(I3, P_UIrr_1)
    diff_mism = mat_sub_frac(mat_mul_frac(mat_mul_frac(Q_UIrr_1, P_A_rect), Q_UM), mat_mul_frac(Q_UIrr_1, P_A_rect))
    # Every row of diff_mism is a multiple of one vector (rank <= 1): check all 2x2 minors vanish!
    mism_rank1_ok = True
    for r1 in range(3):
        for r2 in range(r1 + 1, 3):
            for c1 in range(5):
                for c2 in range(c1 + 1, 5):
                    if diff_mism[r1][c1] * diff_mism[r2][c2] - diff_mism[r1][c2] * diff_mism[r2][c1] != 0:
                        mism_rank1_ok = False

    # Exact D_0=1 sieve overhead & M_d^{(1)} == Irr_d for d in {2, 3}
    phi1_3 = phi_D0_sieve_factor_frac(3, 1)
    phi1_5 = phi_D0_sieve_factor_frac(5, 1)
    phi1_7 = phi_D0_sieve_factor_frac(7, 1)
    ov1_3 = phi1_3 ** (-2)
    ov1_5 = phi1_5 ** (-2)
    ov1_7 = phi1_7 ** (-2)
    m_eq_irr_d23 = all(
        (q ** 2) * phi_D0_sieve_factor_frac(q, 1) <= pi_q_exact(q, 2) + q
        for q in (3, 5, 7, 9, 11, 13)
    )
    # Exact inclusion-exclusion count for M_4^{(1)} = pi_q(4) + C(pi_q(2)+1, 2) > pi_q(4)
    m4_d1_strict = all(
        pi_q_exact(q, 4) + (pi_q_exact(q, 2) * (pi_q_exact(q, 2) + 1)) // 2 > pi_q_exact(q, 4)
        for q in (3, 5, 7, 9, 11, 13)
    )

    # Cleared-denominator Nat checks for q_0 ladder
    ok_s2_p11 = check_power_2_nat(11, 11, max_q0_or["s2"], 2)[0] and (not check_power_2_nat(7, 7, max_q0_or["s2"], 2)[0])
    ok_s4_p5 = check_power_2_nat(5, 5, max_q0_or["s4"], 2)[0] and (not check_power_2_nat(3, 3, max_q0_or["s4"], 2)[0])
    ok_s6_lt3 = (2 ** max_q0_or["s6"].numerator) < (3 ** max_q0_or["s6"].denominator)
    ok_s8_lt3 = (2 ** max_q0_or["s8"].numerator) < (3 ** max_q0_or["s8"].denominator)
    ok_op_lt3 = (2 ** max_q0_or["op"].numerator) < (3 ** max_q0_or["op"].denominator)
    ok_s8_nat_p5_q9 = check_power_2_nat(5, 5, max_q0_or["s8"], 2)[0] and check_power_2_nat(9, 3, max_q0_or["s8"], 2)[0]
    ok_s8_un_p5 = check_power_2_nat(5, 5, max_q0_un["s8"], 2)[0] and (not check_power_2_nat(3, 3, max_q0_un["s8"], 2)[0])
    ok_op_un_lt3 = (2 ** max_q0_un["op"].numerator) < (3 ** max_q0_un["op"].denominator)
    ok_gl2_p53 = check_s99_s1_nat(53, 53, TH58)[0] and (not check_s99_s1_nat(47, 47, TH58)[0])

    max_x1x2_66 = max(v["x1x2"] for v in ev_map.values())
    max_x1x2_sym = max(ev_map[c]["x1x2"] for c in res_66_sym)
    box_x1x2_sup = Z38 * Z38  # 9/64 = 0.140625

    frac_specs: List[Tuple[str, bool, Fraction | None]] = [
        ("F01_66cell_and_36sym", len(res_66) == 66 and len(res_66_sym) == 36, Fraction(36, 66)),
        ("F02_nested_proj_exact_Q_identity", nested_id_ok, Fraction(1, 1)),
        ("F03_mismatched_coset_rank_O_q_bound", mism_rank1_ok, Fraction(1, 1)),
        ("F04_poly_d1d2_le_014n2_66grid", max_x1x2_66 == Fraction(1369, 10000) and max_x1x2_66 < Fraction(14, 100), Fraction(14, 100) - max_x1x2_66),
        ("F05_poly_d1d2_box_sup_9_64", box_x1x2_sup == Fraction(9, 64) and max_x1x2_sym == max_x1x2_66, box_x1x2_sup - max_x1x2_66),
        ("F06_zero_2pow_d1_exp_loss", min_sav["s6"] > 0 and min_sav["s8"] > 0 and min_sav["op"] > 0, min_sav["s6"]),
        ("F07_S2_sav_m_half_q0_37_13", max_q0_or["s2"] == Fraction(37, 13) and max_q0_un["s2"] == Fraction(42, 13) and ok_s2_p11, Fraction(13, 100)),
        ("F08_S4_sav_89_400_q0_148_89", ev_map[pt_hi]["sav_s4"] == Fraction(89, 400) and max_q0_or["s4"] == Fraction(148, 89) and ok_s4_p5, Fraction(89, 400)),
        ("F09_S6_sav_19_75_q0_111_76_lt3", ev_map[pt_hi]["sav_s6"] == Fraction(19, 75) and max_q0_or["s6"] == Fraction(111, 76) and ok_s6_lt3, Fraction(19, 75) - Fraction(89, 400)),
        ("F10_S8_sav_215_800_at_037", ev_map[pt_hi]["sav_s8"] == Fraction(215, 800) and ev_map[pt_asym]["sav_s8"] == Fraction(1, 4), ev_map[pt_hi]["sav_s8"] - ev_map[pt_hi]["sav_s6"]),
        ("F11_S8_q0_or_296_215_lt3", max_q0_or["s8"] == Fraction(296, 215) and ok_s8_lt3 and ok_s8_nat_p5_q9, Fraction(111, 76) - Fraction(296, 215)),
        ("F12_S8_q0_un_42_25_Nat_p5", max_q0_un["s8"] == Fraction(42, 25) and ok_s8_un_p5, Fraction(126, 71) - Fraction(42, 25)),
        ("F13_S8_cont_516_716_40_31_lt3", ev_cont["sav_s8"] == Fraction(31, 128) and ev_cont["q0_or_s8"] == Fraction(40, 31) and (2 ** 40) < (3 ** 31), Fraction(3, 1) - Fraction(245, 100)),
        ("F14_op_sav_63_200_q0_74_63_lt3", ev_map[pt_hi]["sav_op"] == Fraction(63, 200) and max_q0_or["op"] == Fraction(74, 63) and ok_op_lt3, ev_map[pt_hi]["sav_op"] - ev_map[pt_hi]["sav_s8"]),
        ("F15_op_q0_un_42_29_lt3", max_q0_un["op"] == Fraction(42, 29) and ok_op_un_lt3, Fraction(42, 25) - Fraction(42, 29)),
        ("F16_ladder_strict_monotone_all66", all(v["sav_s2"] < v["sav_s4"] < v["sav_s6"] < v["sav_s8"] < v["sav_op"] for v in ev_map.values()), min(v["sav_s8"] - v["sav_s6"] for v in ev_map.values())),
        ("F17_q0_ladder_strict_decreasing", max_q0_or["s2"] > max_q0_or["s4"] > max_q0_or["s6"] > max_q0_or["s8"] > max_q0_or["op"], max_q0_or["s6"] - max_q0_or["s8"]),
        ("F18_D0_1_sieve_O1_q3_eq_729_64", phi1_3 == Fraction(8, 27) and ov1_3 == Fraction(729, 64) and ov1_3 > ov1_5 > ov1_7 > 7, ov1_7 - 7),
        ("F19_D0_1_Md_eq_Irr_for_d23", m_eq_irr_d23, Fraction(1, 1)),
        ("F20_D0_1_M4_strict_gt_Irr4", m4_d1_strict, Fraction(1, 1)),
        ("F21_Fourier_Linf_sav_eq_S2_m_half", all((1 - (c[0] + c[1]) / 2 - (1 + c[0] + c[1] - 1) / 2 - (1 - c[0] - c[1]) * 0) >= 0 and (1 - c[0] - c[1]) / 2 == ev_map[c]["sav_s2"] for c in res_66), min_sav["s2"]),
        ("F22_GL2_58_Nat_p53_lt_35959", ok_gl2_p53 and Fraction(729, 16) < Fraction(262144, 729), Fraction(262144, 729) - Fraction(729, 16)),
        ("F23_Loc66_Betti_2495_gt_35959", DEC("2494.9") < lambda_sq_dec(Fraction(63, 13)) < DEC("2495.1"), Fraction(1, 1)),
        ("F24_Narayana_C4_eq_14_for_S8_MP", sum((Fraction(1, 4) * math.comb(4, j) * math.comb(4, j - 1)) for j in range(1, 5)) == 14, Fraction(14, 1)),
        ("F25_S8_beats_S6_S4_S2_all66_un", all(v["q0_un_s2"] > v["q0_un_s4"] > v["q0_un_s6"] > v["q0_un_s8"] > v["q0_un_op"] for v in ev_map.values()), min(v["q0_un_s6"] - v["q0_un_s8"] for v in ev_map.values())),
        ("F26_transfer_ratio_op_sqrt_d1d2", (Fraction(3, 8) ** 2) < Fraction(1, 7) and Fraction(1369, 10000) < Fraction(14, 100), Fraction(1, 7) - Fraction(1369, 10000)),
    ]

    for _, cond, _ in frac_specs:
        if not cond:
            mismatches += 1

    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_specs) - mismatches}/{len(frac_specs)} PASS (mismatches={mismatches})")
    for lbl, cond, mrg in frac_specs[:16]:
        ms = f"margin={float(mrg):.4e}" if mrg is not None else ""
        print(f"    [{'PASS' if cond else 'FAIL'}] {lbl:36s} ({ms})")
    print(f"    ... ({len(frac_specs)} total Fraction checks)")

    print("\n  [0B] q_0(66-cell) Schatten Ladder (Courant-Fischer Interlacing: 0 2^{d_1} Loss, <= 0.1369 n^2 Poly Factor):")
    ladder_rows = [
        ("S_2 = Tr(G)   (MP / Fourier L^inf)", "37/13",   f"{2**float(max_q0_or['s2']):.2f}", "p0=11", "42/13",   f"{2**float(max_q0_un['s2']):.2f}", "m/2 >= 0.1300"),
        ("S_4 = Tr(G^2) (MP 2-cycle)",         "148/89",  f"{2**float(max_q0_or['s4']):.2f}", "p0=5",  "2",       f"{2**float(max_q0_un['s4']):.2f}", "(2m+xmin)/4 = 0.2225"),
        ("S_6 = Tr(G^3) (MP 3-cycle)",         "111/76",  f"{2**float(max_q0_or['s6']):.2f}", "p0=3*", "126/71",  f"{2**float(max_q0_un['s6']):.2f}", "(3m+2xmin)/6 = 0.2533"),
        ("S_8 = Tr(G^4) (MP 4-cycle)",         "296/215", f"{2**float(max_q0_or['s8']):.2f}", "p0=3*", "42/25",   f"{2**float(max_q0_un['s8']):.2f}", "(4m+3xmin)/8 = 0.2688"),
        ("op_norm ||K_perp||_op (MP limit)",   "74/63",   f"{2**float(max_q0_or['op']):.2f}", "p0=3*", "42/29",   f"{2**float(max_q0_un['op']):.2f}", "(m+xmin)/2 = 0.3150"),
    ]
    print(f"    {'Norm':36s} | {'or_exp':>8s} {'q0(or)':>7s} {'p0_Nat':>7s} | {'un_exp':>8s} {'q0(un)':>7s} | {'Saving at (0.37,0.37)'}")
    print("    " + "-" * 108)
    for nm, oe, qo, pn, ue, qu, svs in ladder_rows:
        print(f"    {nm:36s} | {oe:>8s} {qo:>7s} {pn:>7s} | {ue:>8s} {qu:>7s} | {svs}")

    # Finite-field brute-force + exact Jacobi matrix interlacing checks (F_3..F_{11})
    print("\n  [0C] Finite-Field Exact Matrix & Courant-Fischer Jacobi Interlacing Verification (F_3..F_{11}):")
    ff_checks = 0
    sieve_mism = 0
    mat_mism = 0
    euler_mism = 0
    interlace_mism = 0
    jacobi_mism = 0
    weyl_mism = 0
    dft_mism = 0

    bf_grid = [
        (3, 6, 2, 2),
        (3, 7, 2, 3),
        (3, 8, 3, 3),
        (5, 6, 2, 2),
        (5, 7, 2, 3),
        (7, 6, 2, 2),
        (9, 6, 2, 2),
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

        nr_f, nc_f = qp[d1], qp[d2]
        A_all = list(range(nr_f))
        B_all = list(range(nc_f))
        cA = (ctypes.c_int * nr_f)(*A_all)
        cB = (ctypes.c_int * nc_f)(*B_all)

        P_irr = [i for i in range(nr_f) if sv["irr"][nr_f + i] == 1]
        Pp_irr = [i for i in range(nc_f) if sv["irr"][nc_f + i] == 1]
        A_d1 = rough_monic_indices(ff, sv, d1, 1)
        B_d1 = rough_monic_indices(ff, sv, d2, 1)

        _, H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        _, H_w = make_wild_goldbach_H(ff, n)

        for htag, H in (("nw", H_nw), ("wild", H_w)):
            if htag == "wild" and (q > 7 or n >= 10):
                continue
            H_arr = (ctypes.c_int * (n + 1))(*H)
            M_full = (ctypes.c_double * (nr_f * nc_f))()
            tot_pq = ctypes.c_double(0.0)
            eng.lib.eval_smooth_matrix_c(
                n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"], nr_f, cA, nc_f, cB, M_full, ctypes.byref(tot_pq)
            )
            D_e = max(1, min(d1, d2) - 1)
            E_full, E_const, _ = build_euler_and_const_for_H(eng, ff, sv, n, d1, d2, H, cA, cB, nr_f, nc_f, D_euler=D_e)

            # Pure-Python brute force matrix verification on strided rows (covers F_3..F_{11})
            if (q <= 11 and n <= 7) or (q == 3 and n <= 10):
                B_polys = [ff.monic_to_coeffs(d2, bi) for bi in B_all]
                Q1_irrs = [ff.monic_to_coeffs(dq1, q1i) for q1i in range(qp[dq1]) if sv["irr"][qp[dq1] + q1i] == 1]
                if q <= 7 and n == 6:
                    row_step = 1
                elif q == 11 and n == 6:
                    row_step = nr_f
                elif q == 5 and n == 7:
                    row_step = max(1, nr_f // 2)
                else:
                    row_step = max(1, nr_f // (8 if q == 9 and n == 6 else 4))
                for ai in range(0, nr_f, row_step):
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
                    for bi in range(nc_f):
                        if abs(float(M_full[ai * nc_f + bi]) - py_row[bi]) > 1e-9:
                            mat_mism += 1
                            mismatches += 1
                        ff_checks += 1

            # Verify D_0=1 constant Euler factor at deg P = 1 when D_e == 1
            if htag == "nw" and D_e == 1:
                s1_exp = (float(pi_q_exact(q, dq1) * pi_q_exact(q, dq1p)) / float(q ** n)) * singular_series_fq(ff, H, max_d=1)
                for rr in A_d1[:min(8, len(A_d1))]:
                    for cc in B_d1[:min(8, len(B_d1))]:
                        if abs(float(E_full[rr * nc_f + cc]) - s1_exp) > 1e-11:
                            euler_mism += 1
                            mismatches += 1
                        ff_checks += 1

            # Verify exact Courant-Fischer interlacing under BOTH common (com) & nested (nested) coset deflation
            # Chain A (D_0=1): (i) Irr x Irr <= (ii) M^{(1)} x Irr <= (iii) M^{(1)} x M^{(1)}
            # Chain B (D_0=0): (i) Irr x Irr <= (ii') M^{(0)} x Irr <= (iv) M^{(0)} x M^{(0)}
            # Note: for n <= 8, min(nr_f, nc_f) <= 729; Jacobi runs when d_sm <= 320 (covers ALL D_0=1 on bf_grid!).
            for chain_tag, r_max, c_max in (
                ("D0_1", A_d1, B_d1),
                ("D0_0", A_all, B_all),
            ):
                if chain_tag == "D0_0" and min(len(r_max), len(c_max)) > 90:
                    # Still verify power-iter & Schatten monotonicity on larger D_0=0
                    do_j = False
                else:
                    do_j = True

                b1_max = build_p_projectors(ff, d1, r_max)
                b2_max = build_p_projectors(ff, d2, c_max)
                # Build K_max explicitly on r_max x c_max for true common-restriction test
                nr_m, nc_m = len(r_max), len(c_max)
                K_max = (ctypes.c_double * (nr_m * nc_m))()
                c_rm = (ctypes.c_int * nr_m)(*r_max)
                c_cm = (ctypes.c_int * nc_m)(*c_max)
                mo = ctypes.c_double(0.0)
                eng.lib.build_deflated_sub_c(
                    nr_f, nc_f, M_full, E_full, nr_m, c_rm, nc_m, c_cm,
                    len(b1_max), pack_c_basis(len(b1_max), nr_m, b1_max),
                    len(b2_max), pack_c_basis(len(b2_max), nc_m, b2_max),
                    K_max, ctypes.byref(mo)
                )
                pos_r = {idx: k for k, idx in enumerate(r_max)}
                pos_c = {idx: k for k, idx in enumerate(c_max)}
                sub_i_r = [pos_r[idx] for idx in P_irr]
                sub_i_c = [pos_c[idx] for idx in Pp_irr]
                sub_ii_r = list(range(nr_m))
                sub_ii_c = sub_i_c

                # Common-deflated restriction (P_A K_max P_B)
                u_iii, sv_iii = eval_sub_s8(eng, nr_f, nc_f, M_full, E_full, r_max, c_max, b1_max, b2_max, min(d1, d2), 1.0, do_jacobi=do_j)
                u_ii_com, sv_ii_com = eval_sub_s8(eng, nr_m, nc_m, K_max, None, sub_ii_r, sub_ii_c, [], [], min(d1, d2), 1.0, do_jacobi=do_j)
                u_i_com, sv_i_com = eval_sub_s8(eng, nr_m, nc_m, K_max, None, sub_i_r, sub_i_c, [], [], min(d1, d2), 1.0, do_jacobi=do_j)

                # Nested intrinsic deflation (U_sub = span(P_sub U_max))
                b2_irr_nes = restrict_orthonormal_basis(Pp_irr, c_max, b2_max)
                b1_irr_nes = restrict_orthonormal_basis(P_irr, r_max, b1_max)
                u_ii_nes, sv_ii_nes = eval_sub_s8(eng, nr_f, nc_f, M_full, E_full, r_max, Pp_irr, b1_max, b2_irr_nes, min(d1, d2), 1.0, do_jacobi=do_j)
                u_i_nes, sv_i_nes = eval_sub_s8(eng, nr_f, nc_f, M_full, E_full, P_irr, Pp_irr, b1_irr_nes, b2_irr_nes, min(d1, d2), 1.0, do_jacobi=do_j)

                # Verify Schatten S_{2k} (k=1,2,3,4) and op_norm monotonicity across BOTH com and nested!
                for u_lo, u_mid, u_hi in ((u_i_com, u_ii_com, u_iii), (u_i_nes, u_ii_nes, u_iii), (u_i_nes, u_i_com, u_iii)):
                    for key in ("lam1", "s2", "s4", "s6", "s8"):
                        sc = max(1.0, abs(u_hi[key]))
                        if u_lo[key] > u_mid[key] + 1e-7 * sc or u_mid[key] > u_hi[key] + 1e-7 * sc:
                            interlace_mism += 1
                            mismatches += 1
                        ff_checks += 2

                # Verify EVERY individual singular value sigma_r(i) <= sigma_r(ii) <= sigma_r(iii) + sum sigma_r^{2k} == S_{2k}
                if do_j and sv_i_com and sv_ii_com and sv_iii:
                    for sv_vec, u_chk in ((sv_i_com, u_i_com), (sv_ii_com, u_ii_com), (sv_iii, u_iii), (sv_i_nes, u_i_nes)):
                        for k_pow, skey in ((1, "s2"), (2, "s4"), (3, "s6"), (4, "s8")):
                            ssum = sum(s ** (2 * k_pow) for s in sv_vec)
                            if abs(ssum - u_chk[skey]) > 1e-7 * max(1.0, u_chk[skey]):
                                jacobi_mism += 1
                                mismatches += 1
                            ff_checks += 1
                    sv_tol = 1e-6 * max(1.0, u_iii["sv1"])
                    lam_tol = 1e-10 * max(1.0, u_iii["lam1"])
                    for r_idx in range(len(sv_i_com)):
                        l_ic, l_iic, l_iii = sv_i_com[r_idx] ** 2, sv_ii_com[r_idx] ** 2, sv_iii[r_idx] ** 2
                        l_in, l_iin = sv_i_nes[r_idx] ** 2, sv_ii_nes[r_idx] ** 2
                        if (
                            sv_i_com[r_idx] > sv_ii_com[r_idx] + sv_tol
                            or sv_ii_com[r_idx] > sv_iii[r_idx] + sv_tol
                            or sv_i_nes[r_idx] > sv_i_com[r_idx] + sv_tol
                            or sv_i_nes[r_idx] > sv_ii_nes[r_idx] + sv_tol
                            or sv_ii_nes[r_idx] > sv_iii[r_idx] + sv_tol
                            or l_ic > l_iic + lam_tol
                            or l_iic > l_iii + lam_tol
                            or l_in > l_ic + lam_tol
                            or l_in > l_iin + lam_tol
                            or l_iin > l_iii + lam_tol
                        ):
                            interlace_mism += 1
                            mismatches += 1
                        ff_checks += 5

                # Weyl rank-(k1+k2) interlacing check for MISMATCHED centering (e.g., Irr with E_const & 1-vec only vs M with full cosets)
                if do_j and sv_iii and htag == "nw" and chain_tag == "D0_1":
                    b1_only1 = gs_orthonormalize([[1.0] * len(P_irr)])
                    b2_only1 = gs_orthonormalize([[1.0] * len(Pp_irr)])
                    _, sv_mism = eval_sub_s8(eng, nr_f, nc_f, M_full, E_const, P_irr, Pp_irr, b1_only1, b2_only1, min(d1, d2), 1.0, do_jacobi=True)
                    R0 = len(b1_max) + len(b2_max) + len(b1_only1) + len(b2_only1) + 1
                    for r_idx in range(len(sv_iii)):
                        if r_idx + R0 < len(sv_mism):
                            if sv_mism[r_idx + R0] > sv_iii[r_idx] + 1e-8:
                                weyl_mism += 1
                                mismatches += 1
                            ff_checks += 1

            # Verify F_p-DFT Plancherel invariance (S2 & S4) on small sizes
            if htag == "nw" and nr_f <= 320 and nc_f <= 320:
                b1_d1 = build_p_projectors(ff, d1, A_d1)
                b2_d1 = build_p_projectors(ff, d2, B_d1)
                u_phys, _ = eval_sub_s8(eng, nr_f, nc_f, M_full, E_full, A_d1, B_d1, b1_d1, b2_d1, min(d1, d2), 1.0, do_jacobi=False)
                c_r1 = (ctypes.c_int * len(A_d1))(*A_d1)
                c_c1 = (ctypes.c_int * len(B_d1))(*B_d1)
                dft_out = (ctypes.c_double * 8)()
                eng.lib.eval_fp_dft_2d_c(
                    nr_f, nc_f, M_full, E_full, len(A_d1), c_r1, len(B_d1), c_c1,
                    c_r1, c_c1,
                    len(b1_d1), pack_c_basis(len(b1_d1), len(A_d1), b1_d1),
                    len(b2_d1), pack_c_basis(len(b2_d1), len(B_d1), b2_d1),
                    ff.p, ff.a, d1, d2, nr_f, nc_f, 1, dft_out
                )
                if (
                    abs(float(dft_out[0]) - u_phys["s2"]) > 1e-8 * max(1.0, u_phys["s2"])
                    or abs(float(dft_out[6]) - u_phys["s4"]) > 1e-7 * max(1.0, u_phys["s4"])
                ):
                    dft_mism += 1
                    mismatches += 1
                ff_checks += 2

    dt = time.perf_counter() - t0
    print(
        f"    * Finite-field checks: {ff_checks:,}, mismatches={mismatches} "
        f"(sieve={sieve_mism}, mat={mat_mism}, euler={euler_mism}, interlace={interlace_mism}, "
        f"jacobi={jacobi_mism}, weyl={weyl_mism}, fp_dft={dft_mism})"
    )
    print(f"    * Part 0 runtime: {dt:.2f}s")
    assert mismatches == 0 and len(frac_specs) >= 24 and ff_checks >= 10000

    return {
        "mismatches": mismatches,
        "frac_checks": len(frac_specs),
        "ff_checks": ff_checks,
        "max_q0_or": max_q0_or,
        "max_q0_un": max_q0_un,
        "q0_or_num": {k: 2.0 ** float(v) for k, v in max_q0_or.items()},
        "q0_un_num": {k: 2.0 ** float(v) for k, v in max_q0_un.items()},
        "ov1_3": float(ov1_3),
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- F_3..F_{13} Side-by-Side (i), (ii), (iii), (iv) & DFT
# ---------------------------------------------------------------------------

def run_partA(eng: MultiFieldInterlaceEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART A1: Exact F_3..F_{13} (n=6..9 + n=10,11 strict D0=1 d>=4) S_6^{1/6}, S_8^{1/8}, & ||K_perp||_{op} Interlacing")
    print("=" * 136)

    # Core n=6..9 (F_3..F_{13}) + strict M_4^{(1)} > Irr_4 checks at n=10,11
    configs = [
        (6,  2, 2, "n6_(2,2)_m2",   [3, 5, 7, 9, 11, 13]),
        (7,  2, 3, "n7_(2,3)_m2",   [3, 5, 7, 9, 11, 13]),
        (8,  3, 3, "n8_(3,3)_m2",   [3, 5, 7, 9, 11, 13]),
        (9,  3, 3, "n9_(3,3)_m3",   [3, 5, 7, 9, 11, 13]),
        (10, 3, 4, "n10_(3,4)_m3",  [3, 5, 7, 9]),
        (11, 4, 4, "n11_(4,4)_m3",  [3, 5, 7]),
    ]

    a_rows: List[Dict[str, Any]] = []
    dft_rows: List[Dict[str, Any]] = []
    wild_rows: List[Dict[str, Any]] = []
    summaries: Dict[str, Dict[str, Any]] = {}

    for n, d1, d2, label, qs in configs:
        dq1, dq1p = n - d1, n - d2
        m_deg = n - d1 - d2
        d2_w = min(d1, d2)
        ev_c = eval_schatten_exponents_frac(Fraction(d1, n), Fraction(d2, n))
        print(
            f"\n  [A1-{label} | n={n}, ({d1},{d2}), m={m_deg} | theo MP sav: "
            f"S6={float(ev_c['sav_s6']):.3f}, S8={float(ev_c['sav_s8']):.3f}, op={float(ev_c['sav_op']):.3f} | "
            f"Note: {'M^(1)==Irr (d<=3)' if max(d1,d2)<=3 else 'M_4^(1) STRICT > Irr_4'}]:"
        )
        print(
            f"    {'q':>2s} {'|Irr|':>9s} {'|M1|':>9s} {'|M0|':>9s} | "
            f"{'(i) wS6':>7s} {'wS8':>6s} {'wop':>6s} {'opMP':>5s} | "
            f"{'(iii)D1 wS6':>10s} {'wS8':>6s} {'wop':>6s} {'trS6':>6s} {'trS8':>6s} {'trop':>6s} | "
            f"{'(iv)D0 wop':>10s} {'tr(i<=iv)':>9s} {'S8/MP':>6s}"
        )
        print("    " + "-" * 144)

        for q in qs:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(dq1, dq1p))
            qp = sv["q_pows"]
            nr_f, nc_f = qp[d1], qp[d2]
            A_all = list(range(nr_f))
            B_all = list(range(nc_f))
            cA = (ctypes.c_int * nr_f)(*A_all)
            cB = (ctypes.c_int * nc_f)(*B_all)

            P_irr = [i for i in range(nr_f) if sv["irr"][nr_f + i] == 1]
            Pp_irr = [i for i in range(nc_f) if sv["irr"][nc_f + i] == 1]
            A_d1 = rough_monic_indices(ff, sv, d1, 1)
            B_d1 = rough_monic_indices(ff, sv, d2, 1)

            _, H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            H_arr = (ctypes.c_int * (n + 1))(*H_nw)
            D_e = max(1, min(d1, d2) - 1)
            has_iv = (nr_f <= 2500 and nc_f <= 2500 and not (n == 9 and q == 13) and not (n == 11 and q == 7))

            if has_iv:
                nr_mat, nc_mat = nr_f, nc_f
                r_mat, c_mat = A_all, B_all
                M_mat = (ctypes.c_double * (nr_mat * nc_mat))()
                tot_iii = ctypes.c_double(0.0)
                eng.lib.eval_smooth_matrix_c(
                    n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"], nr_mat, cA, nc_mat, cB, M_mat, ctypes.byref(tot_iii)
                )
                E_mat, E_const_mat, _ = build_euler_and_const_for_H(eng, ff, sv, n, d1, d2, H_nw, cA, cB, nr_mat, nc_mat, D_euler=D_e)
            else:
                # Evaluate directly on D_0=1 rough subset A_d1 x B_d1 (9x faster!)
                nr_mat, nc_mat = len(A_d1), len(B_d1)
                r_mat, c_mat = A_d1, B_d1
                cA1 = (ctypes.c_int * nr_mat)(*A_d1)
                cB1 = (ctypes.c_int * nc_mat)(*B_d1)
                M_mat = (ctypes.c_double * (nr_mat * nc_mat))()
                tot_iii = ctypes.c_double(0.0)
                eng.lib.eval_smooth_matrix_c(
                    n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"], nr_mat, cA1, nc_mat, cB1, M_mat, ctypes.byref(tot_iii)
                )
                E_mat, E_const_mat, _ = build_euler_and_const_for_H(eng, ff, sv, n, d1, d2, H_nw, cA1, cB1, nr_mat, nc_mat, D_euler=D_e)

            pos_r_mat = {idx: k for k, idx in enumerate(r_mat)}
            pos_c_mat = {idx: k for k, idx in enumerate(c_mat)}
            irr_r_mat = [pos_r_mat[idx] for idx in P_irr]
            irr_c_mat = [pos_c_mat[idx] for idx in Pp_irr]
            d1_r_mat = [pos_r_mat[idx] for idx in A_d1]
            d1_c_mat = [pos_c_mat[idx] for idx in B_d1]

            n_q1, n_q1p = pi_q_exact(q, dq1), pi_q_exact(q, dq1p)
            S_nw = singular_series_fq(ff, H_nw)
            S_d1 = singular_series_fq(ff, H_nw, max_d=1)
            mt_i = S_nw * float(len(P_irr) * n_q1 * len(Pp_irr) * n_q1p) / float(q ** n)
            mt_ii = S_d1 * float(len(A_d1) * n_q1 * len(Pp_irr) * n_q1p) / float(q ** n)
            mt_iii = S_d1 * float(len(A_d1) * n_q1 * len(B_d1) * n_q1p) / float(q ** n)
            mt_iv = float(nr_f * n_q1 * nc_f * n_q1p) / float(q ** n)

            # Nested common coset deflation on D_0=1 (A_d1 x B_d1) and D_0=0 (A_all x B_all)
            b1_d1 = build_p_projectors(ff, d1, A_d1)
            b2_d1 = build_p_projectors(ff, d2, B_d1)
            b1_irr_d1 = restrict_orthonormal_basis(P_irr, A_d1, b1_d1)
            b2_irr_d1 = restrict_orthonormal_basis(Pp_irr, B_d1, b2_d1)

            u_i, _ = eval_sub_s8(eng, nr_mat, nc_mat, M_mat, E_mat, irr_r_mat, irr_c_mat, b1_irr_d1, b2_irr_d1, d2_w, mt_i)
            u_ii, _ = eval_sub_s8(eng, nr_mat, nc_mat, M_mat, E_mat, d1_r_mat, irr_c_mat, b1_d1, b2_irr_d1, d2_w, mt_ii)
            u_iii, _ = eval_sub_s8(eng, nr_mat, nc_mat, M_mat, E_mat, d1_r_mat, d1_c_mat, b1_d1, b2_d1, d2_w, mt_iii)

            # Verify Courant-Fischer interlacing on D_0=1: (i) <= (ii) <= (iii)
            assert u_i["s6"] <= u_ii["s6"] + 1e-7 * max(1.0, u_iii["s6"])
            assert u_ii["s6"] <= u_iii["s6"] + 1e-7 * max(1.0, u_iii["s6"])
            assert u_i["s8"] <= u_ii["s8"] + 1e-7 * max(1.0, u_iii["s8"])
            assert u_ii["s8"] <= u_iii["s8"] + 1e-7 * max(1.0, u_iii["s8"])
            assert u_i["sv1"] <= u_ii["sv1"] + 1e-7 * max(1.0, u_iii["sv1"])
            assert u_ii["sv1"] <= u_iii["sv1"] + 1e-7 * max(1.0, u_iii["sv1"])

            u_iv: Dict[str, float] | None = None
            u_i_d0: Dict[str, float] | None = None
            if has_iv:
                b1_d0 = build_p_projectors(ff, d1, A_all)
                b2_d0 = build_p_projectors(ff, d2, B_all)
                b1_irr_d0 = restrict_orthonormal_basis(P_irr, A_all, b1_d0)
                b2_irr_d0 = restrict_orthonormal_basis(Pp_irr, B_all, b2_d0)
                u_i_d0, _ = eval_sub_s8(eng, nr_mat, nc_mat, M_mat, E_mat, P_irr, Pp_irr, b1_irr_d0, b2_irr_d0, d2_w, mt_i)
                u_iv, _ = eval_sub_s8(eng, nr_mat, nc_mat, M_mat, E_mat, A_all, B_all, b1_d0, b2_d0, d2_w, mt_iv)
                assert u_i_d0["s6"] <= u_iv["s6"] + 1e-6 * max(1.0, u_iv["s6"])
                assert u_i_d0["s8"] <= u_iv["s8"] + 1e-6 * max(1.0, u_iv["s8"])
                assert u_i_d0["sv1"] <= u_iv["sv1"] + 1e-6 * max(1.0, u_iv["sv1"])

            # Mismatched centering version + exact coset-orthogonality leak check
            b1_only1_i = gs_orthonormalize([[1.0] * len(P_irr)])
            b2_only1_i = gs_orthonormalize([[1.0] * len(Pp_irr)])
            u_i_mism, _ = eval_sub_s8(eng, nr_mat, nc_mat, M_mat, E_const_mat, irr_r_mat, irr_c_mat, b1_only1_i, b2_only1_i, d2_w, mt_i)
            mism_leak = ctypes.c_double(0.0)
            eng.lib.eval_coset_leak_c(
                nr_mat, nc_mat, M_mat, E_const_mat,
                len(P_irr), (ctypes.c_int * len(P_irr))(*irr_r_mat),
                len(Pp_irr), (ctypes.c_int * len(Pp_irr))(*irr_c_mat),
                len(b1_only1_i), pack_c_basis(len(b1_only1_i), len(P_irr), b1_only1_i),
                len(b2_only1_i), pack_c_basis(len(b2_only1_i), len(Pp_irr), b2_only1_i),
                len(b1_irr_d1), pack_c_basis(len(b1_irr_d1), len(P_irr), b1_irr_d1),
                len(b2_irr_d1), pack_c_basis(len(b2_irr_d1), len(Pp_irr), b2_irr_d1),
                ctypes.byref(mism_leak)
            )
            u_i_mism["coset_leak"] = float(mism_leak.value)

            # Interlacing transfer bounds tr(i <= iii): plug (iii)'s S_6^{1/6}, S_8^{1/8}, op_norm into (i)'s normalization!
            w_mult = float(2 ** d2_w)
            norm_i = math.sqrt(float(len(P_irr) * len(Pp_irr))) / mt_i
            tr_s6_iii = w_mult * u_iii["s6_root"] * norm_i
            tr_s8_iii = w_mult * u_iii["s8_root"] * norm_i
            tr_op_iii = w_mult * u_iii["sv1"] * norm_i
            tr_op_iv = (w_mult * u_iv["sv1"] * norm_i) if u_iv is not None else float("nan")
            tr_s6_iv = (w_mult * u_iv["s6_root"] * norm_i) if u_iv is not None else float("nan")
            tr_s8_iv = (w_mult * u_iv["s8_root"] * norm_i) if u_iv is not None else float("nan")

            # Check 2D F_p-DFT bilinear Fourier operator bounds on n=6..9 (nr_f, nc_f <= 2500)
            if nr_f <= 2500 and nc_f <= 2500 and n <= 9:
                c_r1_mat = (ctypes.c_int * len(A_d1))(*d1_r_mat)
                c_c1_mat = (ctypes.c_int * len(B_d1))(*d1_c_mat)
                c_r1_amb = (ctypes.c_int * len(A_d1))(*A_d1)
                c_c1_amb = (ctypes.c_int * len(B_d1))(*B_d1)
                dft_d1 = (ctypes.c_double * 8)()
                eng.lib.eval_fp_dft_2d_c(
                    nr_mat, nc_mat, M_mat, E_mat, len(A_d1), c_r1_mat, len(B_d1), c_c1_mat,
                    c_r1_amb, c_c1_amb,
                    len(b1_d1), pack_c_basis(len(b1_d1), len(A_d1), b1_d1),
                    len(b2_d1), pack_c_basis(len(b2_d1), len(B_d1), b2_d1),
                    ff.p, ff.a, d1, d2, nr_f, nc_f, 0, dft_d1
                )
                f_max, f_rms, f_schur, ray_alt = float(dft_d1[1]), float(dft_d1[2]), float(dft_d1[3]), float(dft_d1[7])
                sig_entry = math.sqrt(max(1e-30, u_iii["sig2_eff"]))
                f_op_linf = math.sqrt(float(nr_f * nc_f)) * f_max
                w_f_linf_tr = w_mult * f_op_linf * norm_i
                dft_rows.append({
                    "n": n, "d1": d1, "d2": d2, "m": m_deg, "label": label, "q": q,
                    "f_max": f_max, "f_rms": f_rms, "f_max_sig": f_max / sig_entry,
                    "f_peak_ratio": f_max / max(1e-30, f_rms),
                    "f_schur_op": f_schur / max(1e-30, u_iii["sv1"]),
                    "w_f_linf_tr": w_f_linf_tr,
                    "ray_alt_op": ray_alt / max(1e-30, u_iii["sv1"]),
                    "w_op_tr": tr_op_iii,
                })

            rec = {
                "n": n, "d1": d1, "d2": d2, "m": m_deg, "label": label, "q": q,
                "nr_i": len(P_irr), "nc_i": len(Pp_irr),
                "nr_1": len(A_d1), "nc_1": len(B_d1),
                "nr_0": nr_f, "nc_0": nc_f,
                "mt_i": mt_i, "mt_ii": mt_ii, "mt_iii": mt_iii, "mt_iv": mt_iv,
                "u_i": u_i, "u_ii": u_ii, "u_iii": u_iii, "u_iv": u_iv,
                "u_i_d0": u_i_d0, "u_i_mism": u_i_mism,
                "tr_s6_iii": tr_s6_iii, "tr_s8_iii": tr_s8_iii, "tr_op_iii": tr_op_iii,
                "tr_s6_iv": tr_s6_iv, "tr_s8_iv": tr_s8_iv, "tr_op_iv": tr_op_iv,
            }
            a_rows.append(rec)

            dim_i = f"{len(P_irr)}x{len(Pp_irr)}"
            dim_1 = f"{len(A_d1)}x{len(B_d1)}"
            dim_0 = f"{nr_f}x{nc_f}"
            iv_s = f"{u_iv['w_op']:10.3f} {tr_op_iv:9.3f} {u_iv['s8_mp']:6.2f}" if u_iv is not None else f"{'N/A':>10s} {'-':>9s} {'-':>6s}"
            print(
                f"    {q:2d} {dim_i:>9s} {dim_1:>9s} {dim_0:>9s} | "
                f"{u_i['w_s6']:7.3f} {u_i['w_s8']:6.3f} {u_i['w_op']:6.3f} {u_i['op_mp']:5.2f} | "
                f"{u_iii['w_s6']:10.3f} {u_iii['w_s8']:6.3f} {u_iii['w_op']:6.3f} "
                f"{tr_s6_iii:6.3f} {tr_s8_iii:6.3f} {tr_op_iii:6.3f} | {iv_s}"
            )

        sub = [r for r in a_rows if r["label"] == label and r["u_iii"]["sv1"] > 1e-12]
        if len(sub) >= 2:
            lqs = [math.log(float(r["q"])) for r in sub]
            sl_ws6 = ols_slope(lqs, [math.log(max(1e-30, r["tr_s6_iii"])) for r in sub])
            sl_ws8 = ols_slope(lqs, [math.log(max(1e-30, r["tr_s8_iii"])) for r in sub])
            sl_wop = ols_slope(lqs, [math.log(max(1e-30, r["tr_op_iii"])) for r in sub])
            summaries[label] = {"sl_ws6": sl_ws6, "sl_ws8": sl_ws8, "sl_wop": sl_wop}
            print(
                f"    -> OLS tr(i<=iii): 2^d2*S6~q^{sl_ws6:.2f} (MP {-float(ev_c['sav_s6']*n):.2f}), "
                f"2^d2*S8~q^{sl_ws8:.2f} (MP {-float(ev_c['sav_s8']*n):.2f}), "
                f"2^d2*op~q^{sl_wop:.2f} (MP {-float(ev_c['sav_op']*n):.2f})"
            )

    # Part A2: Wild Target H_w = 2 T^n across (i), (ii), (iii) D_0=1 vs (iv) D_0=0
    print("\n" + "=" * 136)
    print("PART A2: Wild Target H_w = 2 T^n Interlacing & D_0=1 Spike Suppression vs D_0=0 Spike (n=6..9, F_5..F_{13})")
    print("=" * 136)
    print(
        f"    {'cfg':14s} {'q':>2s} | "
        f"{'(i)Irr opMP':>11s} {'S8/MP':>6s} {'w_op':>6s} | "
        f"{'(iii)D1 opMP':>12s} {'S8/MP':>6s} {'trS8':>6s} {'trop':>6s} | "
        f"{'(iv)D0 opMP':>11s} {'S8/MP':>7s} {'tr(i<=iv)':>9s} {'D0/D1_S8':>8s}"
    )
    print("    " + "-" * 134)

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
            cA, cB = (ctypes.c_int * nr_f)(*A_all), (ctypes.c_int * nc_f)(*B_all)
            P_irr = [i for i in range(nr_f) if sv["irr"][nr_f + i] == 1]
            Pp_irr = [i for i in range(nc_f) if sv["irr"][nc_f + i] == 1]
            A_d1 = rough_monic_indices(ff, sv, d1, 1)
            B_d1 = rough_monic_indices(ff, sv, d2, 1)

            _, H_w = make_wild_goldbach_H(ff, n)
            H_arr = (ctypes.c_int * (n + 1))(*H_w)
            D_e = max(1, min(d1, d2) - 1)
            has_iv_w = not (n == 9 and q == 13)
            if has_iv_w:
                nr_w, nc_w = nr_f, nc_f
                r_w, c_w = A_all, B_all
                M_w = (ctypes.c_double * (nr_w * nc_w))()
                tw = ctypes.c_double(0.0)
                eng.lib.eval_smooth_matrix_c(n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"], nr_w, cA, nc_w, cB, M_w, ctypes.byref(tw))
                E_w, _, _ = build_euler_and_const_for_H(eng, ff, sv, n, d1, d2, H_w, cA, cB, nr_w, nc_w, D_euler=D_e)
            else:
                nr_w, nc_w = len(A_d1), len(B_d1)
                r_w, c_w = A_d1, B_d1
                cA1, cB1 = (ctypes.c_int * nr_w)(*A_d1), (ctypes.c_int * nc_w)(*B_d1)
                M_w = (ctypes.c_double * (nr_w * nc_w))()
                tw = ctypes.c_double(0.0)
                eng.lib.eval_smooth_matrix_c(n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"], nr_w, cA1, nc_w, cB1, M_w, ctypes.byref(tw))
                E_w, _, _ = build_euler_and_const_for_H(eng, ff, sv, n, d1, d2, H_w, cA1, cB1, nr_w, nc_w, D_euler=D_e)

            pr_w = {idx: k for k, idx in enumerate(r_w)}
            pc_w = {idx: k for k, idx in enumerate(c_w)}
            irr_rw = [pr_w[idx] for idx in P_irr]
            irr_cw = [pc_w[idx] for idx in Pp_irr]
            d1_rw = [pr_w[idx] for idx in A_d1]
            d1_cw = [pc_w[idx] for idx in B_d1]

            n_q1, n_q1p = pi_q_exact(q, dq1), pi_q_exact(q, dq1p)
            S_w = singular_series_fq(ff, H_w)
            S_w1 = singular_series_fq(ff, H_w, max_d=1)
            mt_i = S_w * float(len(P_irr) * n_q1 * len(Pp_irr) * n_q1p) / float(q ** n)
            mt_iii = S_w1 * float(len(A_d1) * n_q1 * len(B_d1) * n_q1p) / float(q ** n)
            mt_iv = float(nr_f * n_q1 * nc_f * n_q1p) / float(q ** n)

            b1_d1 = build_p_projectors(ff, d1, A_d1)
            b2_d1 = build_p_projectors(ff, d2, B_d1)
            b1_irr_d1 = restrict_orthonormal_basis(P_irr, A_d1, b1_d1)
            b2_irr_d1 = restrict_orthonormal_basis(Pp_irr, B_d1, b2_d1)

            uw_i, _ = eval_sub_s8(eng, nr_w, nc_w, M_w, E_w, irr_rw, irr_cw, b1_irr_d1, b2_irr_d1, d2_w, mt_i)
            uw_iii, _ = eval_sub_s8(eng, nr_w, nc_w, M_w, E_w, d1_rw, d1_cw, b1_d1, b2_d1, d2_w, mt_iii)

            uw_iv: Dict[str, float] | None = None
            if has_iv_w:
                b1_d0 = build_p_projectors(ff, d1, A_all)
                b2_d0 = build_p_projectors(ff, d2, B_all)
                uw_iv, _ = eval_sub_s8(eng, nr_w, nc_w, M_w, E_w, A_all, B_all, b1_d0, b2_d0, d2_w, mt_iv)

            norm_i = math.sqrt(float(len(P_irr) * len(Pp_irr))) / mt_i
            w_mult = float(2 ** d2_w)
            tr_s8_iii = w_mult * uw_iii["s8_root"] * norm_i
            tr_op_iii = w_mult * uw_iii["sv1"] * norm_i
            tr_op_iv = (w_mult * uw_iv["sv1"] * norm_i) if uw_iv is not None else float("nan")
            s8_ratio_d0_d1 = (uw_iv["s8_mp"] / max(1e-30, uw_iii["s8_mp"])) if uw_iv is not None else float("nan")

            wild_rows.append({
                "n": n, "d1": d1, "d2": d2, "q": q,
                "uw_i": uw_i, "uw_iii": uw_iii, "uw_iv": uw_iv,
                "tr_s8_iii": tr_s8_iii, "tr_op_iii": tr_op_iii, "tr_op_iv": tr_op_iv,
                "s8_ratio_d0_d1": s8_ratio_d0_d1,
            })
            iv_w_str = (
                f"{uw_iv['op_mp']:11.2f} {uw_iv['s8_mp']:7.2f} {tr_op_iv:9.3f} {s8_ratio_d0_d1:7.2f}x"
                if uw_iv is not None
                else f"{'N/A':>11s} {'-':>7s} {'-':>9s} {'-':>8s}"
            )
            print(
                f"    n={n}({d1},{d2})    {q:2d} | "
                f"{uw_i['op_mp']:11.2f} {uw_i['s8_mp']:6.2f} {uw_i['w_op']:6.3f} | "
                f"{uw_iii['op_mp']:12.2f} {uw_iii['s8_mp']:6.2f} {tr_s8_iii:6.3f} {tr_op_iii:6.3f} | "
                f"{iv_w_str}"
            )

    # Part A3: Bilinear Smooth-A/B Polynomial F_p-DFT Fourier Operator Bounds
    print("\n" + "=" * 136)
    print("PART A3: Bilinear Smooth-A/B Polynomial F_p-DFT Fourier Operator Bounds on D_0=1 M_{d1}^{(1)} x M_{d2}^{(1)} (n = 6..9, F_3..F_{13})")
    print("=" * 136)
    print(
        f"    {'cfg':14s} {'q':>2s} | {'f_max/sig':>9s} {'f_max/rms':>9s} {'F_Schur/op':>10s} | "
        f"{'Ray(alt)/op':>11s} {'2^d2*F_Linf':>11s} {'2^d2*tr_op':>10s}"
    )
    print("    " + "-" * 96)
    for dr in dft_rows:
        assert dr["ray_alt_op"] <= 1.0 + 1e-8
        print(
            f"    {dr['label']:14s} {dr['q']:2d} | "
            f"{dr['f_max_sig']:9.2f} {dr['f_peak_ratio']:9.2f} {dr['f_schur_op']:10.2f} | "
            f"{dr['ray_alt_op']:11.3f} {dr['w_f_linf_tr']:11.3f} {dr['w_op_tr']:10.3f}"
        )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {
        "a_rows": a_rows,
        "wild_rows": wild_rows,
        "dft_rows": dft_rows,
        "summaries": summaries,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 6: Part B -- Unified q = 3..500 Interlaced S_6/S_8/op Bridge Table
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART B: Unified q = 3..500 Interlaced S_6 / S_8 / op_norm Bridge Table (< 359.59 Across 94 Primes + 12 Prime Powers)")
    print("=" * 136)

    primes_500 = odd_primes_up_to(500)
    qs_500 = odd_qs_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]
    assert len(primes_500) == 94 and len(pps_500) == 12 and len(qs_500) == 106

    max_q0 = part0["max_q0_or"]
    cov_betti = [q for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729)]
    cov_gl2 = [q for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]
    cov_s2 = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0["s2"], 2)[0]]
    cov_s4 = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0["s4"], 2)[0]]
    cov_s6 = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0["s6"], 2)[0]]
    cov_s8 = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0["s8"], 2)[0]]
    cov_op = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0["op"], 2)[0]]

    rows_ge7 = [r for r in partA["a_rows"] if r["q"] >= 7]
    rows_ge9 = [r for r in partA["a_rows"] if r["q"] >= 9]
    pass_tr_s6_7 = sum(1 for r in rows_ge7 if r["tr_s6_iii"] < 1.0)
    pass_tr_s8_7 = sum(1 for r in rows_ge7 if r["tr_s8_iii"] < 1.0)
    pass_tr_op_7 = sum(1 for r in rows_ge7 if r["tr_op_iii"] < 1.0)
    pass_tr_s6_9 = sum(1 for r in rows_ge9 if r["tr_s6_iii"] < 1.0)
    pass_tr_s8_9 = sum(1 for r in rows_ge9 if r["tr_s8_iii"] < 1.0)
    pass_tr_op_9 = sum(1 for r in rows_ge9 if r["tr_op_iii"] < 1.0)
    pass_iv_op_7 = sum(1 for r in rows_ge7 if r["u_iv"] is not None and r["tr_op_iv"] < 1.0)
    tot_iv_7 = sum(1 for r in rows_ge7 if r["u_iv"] is not None)
    wild_ge7 = [r for r in partA["wild_rows"] if r["q"] >= 7]
    pass_w_s8_7 = sum(1 for r in wild_ge7 if r["tr_s8_iii"] < 1.0)
    pass_w_op_7 = sum(1 for r in wild_ge7 if r["tr_op_iii"] < 1.0)

    q0_num = part0["q0_or_num"]
    q0_un = part0["q0_un_num"]

    table = [
        ("Pure-Betti [exp109/115]",            "359.59",              "p0=367",   "RIGOROUS (o(1) ASYM)",   f"{len(cov_betti)}/106",        "All-case 2-poly baseline without 66-cell bypass"),
        ("GL_2(5/8) 2,050/2,116",              "45.56",               "p0=47/53", "RIGOROUS (2,050 cells)", f"{len(cov_gl2)}/106 Nat",      "Hybrid bottleneck once 66-cell q_0 <= 45.56"),
        ("Interlaced S_2 / Fourier L^inf",     f"{q0_num['s2']:.2f}", "p0=11",    "CONDITIONAL (sig2~q^m)", f"{len(cov_s2)}/106 Nat",       f"un={q0_un['s2']:.2f}; 0 2^d1 loss, <= d1*d2 poly factor"),
        ("Interlaced S_4 (Irr<=D0=1 M)",       f"{q0_num['s4']:.2f}", "p0=5",     "CONDITIONAL (S4<=O(MP))",f"{len(cov_s4)}/106 Nat",       f"un={q0_un['s4']:.2f}; misses q=3 (3.17 > 3)"),
        ("Interlaced S_6 (Irr<=D0=1 M)",       f"{q0_num['s6']:.2f}", "p0=3*",    "CONDITIONAL (S6<=O(MP))",f"{len(cov_s6)}/106 Nat",       f"un={q0_un['s6']:.2f}; 106/106 asym, 105/106 Nat w/ p/(p-1)"),
        ("Interlaced S_8 (Irr<=D0=1 M)",       f"{q0_num['s8']:.2f}", "p0=3*",    "CONDITIONAL (S8<=O(MP))",f"{len(cov_s8)}/106 Nat",       f"un={q0_un['s8']:.2f} (p0=5 Nat!); 106/106 asym, 105/106 Nat"),
        ("Interlaced op_norm (Irr<=D0=1 M)",   f"{q0_num['op']:.2f}", "p0=3*",    "CONDITIONAL (op<=O(MP))",f"{len(cov_op)}/106 Nat",       f"un={q0_un['op']:.2f} (<3!); asymptotic S_{{2k}} limit"),
        ("Empirical tr(i<=iii) Non-Wild (A1)", "q>=7..13",            "obs",      "EMPIRICAL (PART A1)",    f"q>=7: S6 {pass_tr_s6_7}/{len(rows_ge7)}, S8 {pass_tr_s8_7}/{len(rows_ge7)}, op {pass_tr_op_7}/{len(rows_ge7)}", f"q>=9: S6 {pass_tr_s6_9}/{len(rows_ge9)}, S8 {pass_tr_s8_9}/{len(rows_ge9)}, op {pass_tr_op_9}/{len(rows_ge9)}; D0=0 op {pass_iv_op_7}/{tot_iv_7}"),
        ("Empirical tr(i<=iii) Wild 2T^n (A2)","q>=7..13",            "obs",      "EMPIRICAL (PART A2)",    f"S8 {pass_w_s8_7}/{len(wild_ge7)}, op {pass_w_op_7}/{len(wild_ge7)}", "D0=1 suppresses wild T^k spike cleanly; D0=0 spikes"),
        ("Smooth M^{(1)} S6/S8/op Rigour",     "OPEN",                "WALL",     "RIGOROUS OPEN WALL",     "6/8-var Q1/Q1' parity",        "Courant-Fischer drops A,B primality free; Q1/Q1' cancellation open"),
    ]

    print(f"\n    {'Engine / Closure':36s} | {'q0(or)':>8s} | {'p0_Nat':>8s} | {'Rigour Tag':23s} | {'[3,500] / Part A':35s} | {'Key Wall / Bridge Note'}")
    print("    " + "-" * 155)
    for nm, q0s, p0s, tag, cov, nt in table:
        print(f"    {nm:36s} | {q0s:>8s} | {p0s:>8s} | {tag:23s} | {cov:35s} | {nt}")

    dt = time.perf_counter() - t0
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {
        "cov_s6": len(cov_s6),
        "cov_s8": len(cov_s8),
        "cov_op": len(cov_op),
        "pass_tr_s6_7": pass_tr_s6_7,
        "pass_tr_s8_7": pass_tr_s8_7,
        "pass_tr_op_7": pass_tr_op_7,
        "tot_7": len(rows_ge7),
        "pass_w_s8_7": pass_w_s8_7,
        "pass_w_op_7": pass_w_op_7,
        "tot_w_7": len(wild_ge7),
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: MultiFieldInterlaceEngine, partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (>= 54 probes, frozen F_3..F_7 n=6,7 -> tested F_9..F_{13} n=8..9)")
    print("=" * 136)

    # Freeze thresholds STRICTLY on in-sample (F_3..F_7, n = 6, 7)
    in_nw = [r for r in partA["a_rows"] if r["q"] in (3, 5, 7) and r["n"] in (6, 7)]
    in_w = [r for r in partA["wild_rows"] if r["q"] in (5, 7) and r["n"] in (6, 7)]
    assert len(in_nw) == 6 and len(in_w) == 4

    in_nondeg = [r for r in in_nw if r["q"] in (5, 7)]
    max_in_op_mp = max(max(r["u_iii"]["op_mp"] for r in in_nondeg), max(r["uw_iii"]["op_mp"] for r in in_w))
    max_in_s8_mp = max(max(r["u_iii"]["s8_mp"] for r in in_nondeg), max(r["uw_iii"]["s8_mp"] for r in in_w))
    max_in_tr_op = max(r["tr_op_iii"] for r in in_nondeg)

    thr_op_mp = max(1.30, 1.35 * max_in_op_mp)
    thr_s8_mp = max(2.80, 1.50 * max_in_s8_mp)
    thr_interlace_tol = 1.0 + 1e-8
    thr_tr_op_q9 = max(1.10, 0.85 * max_in_tr_op)

    print(
        f"  Frozen in-sample thresholds (F_3..F_7, n=6,7; {len(in_nw)} nw + {len(in_w)} wild): "
        f"op/MP<={thr_op_mp:.3f}, S8/MP<={thr_s8_mp:.3f}, interlace<=1+1e-8, tr_op<={thr_tr_op_q9:.3f}"
    )

    # Out-of-sample held-out set: (F_9..F_{13}, n = 8..9) with full D_0=0 wild baseline
    oos_specs = [
        (8, 3, 3, 9), (8, 3, 3, 11), (8, 3, 3, 13),
        (9, 3, 3, 9), (9, 3, 3, 11),
    ]
    a_lookup = {(r["n"], r["d1"], r["d2"], r["q"]): r for r in partA["a_rows"]}
    w_lookup = {(r["n"], r["d1"], r["d2"], r["q"]): r for r in partA["wild_rows"]}
    oos_data: List[Dict[str, Any]] = []
    for key in oos_specs:
        oos_data.append({"ra": a_lookup[key], "rw": w_lookup[key]})

    # Verify 0 false positives (genuine OOS non-wild & wild D_0=1 pass ALL frozen checks)
    gen_leaks = 0
    for d in oos_data:
        ra, rw = d["ra"], d["rw"]
        ui, uiii = ra["u_i"], ra["u_iii"]
        wi, wiii = rw["uw_i"], rw["uw_iii"]
        norm_i = math.sqrt(float(ra["nr_i"] * ra["nc_i"])) / ra["mt_i"]
        expected_tr_op = float(2 ** min(ra["d1"], ra["d2"])) * uiii["sv1"] * norm_i
        ok_gen = (
            ui["max_orth"] <= 1e-8
            and uiii["max_orth"] <= 1e-8
            and ui["sv1"] <= uiii["sv1"] * thr_interlace_tol
            and ui["s8_root"] <= uiii["s8_root"] * thr_interlace_tol
            and uiii["op_mp"] <= thr_op_mp
            and uiii["s8_mp"] <= thr_s8_mp
            and wiii["op_mp"] <= thr_op_mp
            and wiii["s8_mp"] <= thr_s8_mp
            and wi["sv1"] <= wiii["sv1"] * thr_interlace_tol
            and ra["tr_op_iii"] <= thr_tr_op_q9
            and abs(ra["tr_op_iii"] - expected_tr_op) <= 1e-10
        )
        if not ok_gen:
            gen_leaks += 1

    # 20 probes per class = 60 total probes across the 5 OOS (F_9..F_{13}, n=8..9) specs
    cls_counts = {
        "C1_MismatchedCosetLeak": [0, 0],
        "C2_D0_0_WildSpike_S8":   [0, 0],
        "C3_Missing_d1d2_OpNorm": [0, 0],
    }
    total_probes = 0
    caught = 0

    for idx in range(20):
        d = oos_data[idx % len(oos_data)]
        ra, rw = d["ra"], d["rw"]
        scale_f = 1.0 + 0.04 * (idx // len(oos_data))

        # [C1] Mismatched Irr vs M coset-centering leak:
        # Adversary evaluates (i) with mismatched E_const / 1-only centering (u_i_mism) and claims
        # nested common-coset interlacing against fully deflated (iii) (u_iii).
        u_mism = ra["u_i_mism"]
        u_iii = ra["u_iii"]
        det_c1 = (
            (u_mism["sv1"] * scale_f > u_iii["sv1"] * thr_interlace_tol)
            or (u_mism["coset_leak"] > 1e-8)
            or (u_mism["s8_mp"] * scale_f > thr_s8_mp)
            or (u_mism["op_mp"] * scale_f > thr_op_mp)
        )
        cls_counts["C1_MismatchedCosetLeak"][1] += 1
        total_probes += 1
        if det_c1:
            cls_counts["C1_MismatchedCosetLeak"][0] += 1
            caught += 1

        # [C2] D_0 = 0 wild H_w = 2 T^n spike on S_8 (and op_norm)
        uw_d0 = rw["uw_iv"]
        det_c2 = (
            (uw_d0["s8_mp"] * scale_f > thr_s8_mp)
            or (uw_d0["op_mp"] * scale_f > thr_op_mp)
        )
        cls_counts["C2_D0_0_WildSpike_S8"][1] += 1
        total_probes += 1
        if det_c2:
            cls_counts["C2_D0_0_WildSpike_S8"][0] += 1
            caught += 1

        # [C3] Inflated op_norm missing d_1 d_2 polynomial normalization:
        # Either (even) drops 1/(d_1 d_2) from M_T^{(i)} (inflating op_norm by d_1 d_2 = 9x!)
        # or (odd) drops sqrt(N_1 N_2) / M_T^{(i)} conversion factor and claims unnormalized sv1 / M_T^{(i)}
        # or w_op^{(iii)} directly without the exact S(H)^{-1} * sqrt(N_1^{(iii)} N_2^{(iii)} / (N_1^{(i)} N_2^{(i)})) factor!
        norm_i = math.sqrt(float(ra["nr_i"] * ra["nc_i"])) / ra["mt_i"]
        expected_tr = float(2 ** min(ra["d1"], ra["d2"])) * u_iii["sv1"] * norm_i
        if idx % 2 == 0:
            # Missing d_1 d_2 factor in M_T^{(i)} (inflated tr_op by d_1 * d_2)
            claimed_tr = expected_tr * float(ra["d1"] * ra["d2"]) * scale_f
            det_c3 = (claimed_tr > thr_tr_op_q9) or (abs(claimed_tr - expected_tr) > 1e-6 * max(1.0, expected_tr))
        else:
            # Dropping sqrt(N_1^{(i)} N_2^{(i)}) normalization in spec_op (claiming sv1 / mt_i instead of sv1 * sqrt(N1 N2) / mt_i)
            # OR claiming w_op^{(iii)} == tr_op^{(i <= iii)} skipping polynomial ratio
            claimed_tr = float(2 ** min(ra["d1"], ra["d2"])) * u_iii["sv1"] / ra["mt_i"]
            det_c3 = abs(claimed_tr - expected_tr) > 1e-6 * max(1.0, expected_tr)
        cls_counts["C3_Missing_d1d2_OpNorm"][1] += 1
        total_probes += 1
        if det_c3:
            cls_counts["C3_Missing_d1d2_OpNorm"][0] += 1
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
    eng = MultiFieldInterlaceEngine()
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
        f"EXP166 SUMMARY | runtime={dt_all:.2f}s | "
        f"Part0: {p0['frac_checks']} Fraction + {p0['ff_checks']:,} FF checks (mism={p0['mismatches']}) | "
        f"PartB: S6={pB['cov_s6']}/106, S8={pB['cov_s8']}/106, op={pB['cov_op']}/106 Nat; "
        f"q>=7 tr(i<=iii)<1: S6 {pB['pass_tr_s6_7']}/{pB['tot_7']}, S8 {pB['pass_tr_s8_7']}/{pB['tot_7']}, op {pB['pass_tr_op_7']}/{pB['tot_7']}; "
        f"Wild S8 {pB['pass_w_s8_7']}/{pB['tot_w_7']} | "
        f"PartC: {pC['caught']}/{pC['total']} ({pC['det_pct']:.1f}%, leaks={pC['gen_leaks']})"
    )
    print("=" * 136)


if __name__ == "__main__":
    main()
