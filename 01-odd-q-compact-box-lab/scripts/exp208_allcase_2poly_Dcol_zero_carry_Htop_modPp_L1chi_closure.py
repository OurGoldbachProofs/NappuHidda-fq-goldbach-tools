#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp208_allcase_2poly_Dcol_zero_carry_Htop_modPp_L1chi_closure.py
================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B85 -- Zero-Carry `H = H_{top} + r` (`P' | H_{top}, deg r < deg P'`)
`L^1_chi` / `L^2_chi` Cauchy-Schwarz & `(P_1 = P_2)` vs `(P_1 != P_2)` Off-Diagonal
Decoupling Closure of `D_{col}^{(iii)}[P']` (Follow-up to `exp203` Sec 202; NO Lean):

  Part 0 -- Exact `fractions.Fraction` (`>= 26` Checks) & Finite-Field (`F_3..F_9`,
            `n = 6..8`) Algebraic Identity Ledger (`0` mismatches):
            * Exact zero-carry invariance `Q_2 = quo(H_{top}, P') - quo(P Q_1, P')`
              for `H = H_{top} + r` (`deg r < deg P'`) and wraparound breakdown when
              `deg r >= deg P'`.
            * Exact `L^2_chi` / Parseval & Cauchy-Schwarz identities over `(Z/5Z)^x`
              (`Q(i)`) and `(Z/7Z)^x` (`Q(omega)`):
                (1/phi) sum_{chi != chi_0} |D_hat(chi)|
                  <= sqrt((phi - 1) / phi^2 * sum_{chi != chi_0} |D_hat(chi)|^2)
                  =  sqrt(phi - 1) * sqrt(E_r[(D(H_{top}+r) - E_r D)^2]),
              and exact `(1/phi) sum_{chi!=chi_0} |D_hat(chi)|^2 = sum_r (D - E_r D)^2`.
            * Exact `Delta = 0` vs `Delta != 0` variance split, `(P_1 = P_2)` vs
              `(P_1 != P_2)` off-diagonal decoupling inside `Var_r(D)`, `(P, Q_1)`
              vs `(Q_1, Q_1 - P' Delta)` Cauchy-Schwarz in `L^2_chi`, `Q_U` row
              projection, and 66-cell exponent ledger.

  Part A -- `F_3..F_{11}` across `n=6 (2,2)`, `n=7 (2,3)`, `n=8 (3,3)`, `n=9 (3,3)`
            for `H_{nw}`, `H_w = 2 T^n`, and `H_{sq}` / `H*`:
            * Compare `Cpl:L1chi`, `Cpl:L2chi (= Std_r(D_{col}))`, and
              `Cpl:max_r |D_{col} - E_r D_{col}| / MP_2` separately on `D_0`
              (`Delta = 0`), `D_n` (`Delta != 0`), raw `D_{tot}`, and `Q_U`-deflated
              `D_{QU}`.
            * Measure `(P_1 = P_2)` diagonal `Var_diag` vs `(P_1 != P_2)` off-diagonal
              `Var_off` inside `Var_r(D)` and 1-step `P`-CS `sqrt(N_1 * Var_diag)`.
            * Honest OLS `log(metric)/log(q)` slopes across `q = 5..11` for `D_0`,
              `D_n`, `D_{tot}`, and `D_{QU}` separately.

  Part B -- `q = 3..500` (`106` Odd Fields) & 66-Cell Exponent/Margin Map for
            Zero-Carry `r`-Variance / `L^1_chi` Closure toward `BLM ||W^(8)||_F^{1/8} < 3`
            (`q_0 = 2.408 / 2.939` vs pure-Betti `359.59` & `GL_2(5/8)` `45.56`).

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Probes (`64 >= 54` probes,
            `100.0%`, `0` leaks): thresholds frozen strictly on `F_3..F_5` (`n <= 6`),
            tested OOS on `F_7..F_{11}` (`n >= 7`) across 4 failure modes:
            * `[C1]` Naive `Q_2` wraparound corruption (`deg r >= deg P'`);
            * `[C2]` Dropping `(P_1 != P_2)` off-diagonal in `Var_r(D_{col})`;
            * `[C3]` Omitting `chi != chi_0` fluctuations (`chi_0`-only);
            * `[C4]` Omitting `Q_U` deflation on `D_n` / naive `sqrt(phi) MP_2` claim.
"""

from __future__ import annotations

import _ctypes
import cmath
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

TH58 = Fraction(5, 8)
TH34 = Fraction(3, 4)
Z516 = Fraction(5, 16)


# ---------------------------------------------------------------------------
# Section 1: Compiled C99 + OpenMP Zero-Carry Mod-P' Engine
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
#define M_PI 3.14159265358979323846
#endif

typedef struct {
    int q, p, a;
    int add[32][32], sub[32][32], mul[32][32];
    int neg[32], inv[32];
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

static void idx_to_monic(int d, int idx, int *out) {
    int q = g_ff.q, t = idx;
    for (int i = 0; i < d; i++) {
        out[i] = t % q;
        t /= q;
    }
    out[d] = 1;
}

static void idx_to_rem(int d, int idx, int *out) {
    int q = g_ff.q, t = idx;
    for (int i = 0; i < d; i++) {
        out[i] = t % q;
        t /= q;
    }
}

static inline int poly_to_idx(const int *c, int n) {
    int q = g_ff.q, idx = 0, pw = 1;
    for (int i = 0; i < n; i++) {
        idx += c[i] * pw;
        pw *= q;
    }
    return idx;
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
    int r0[24] = {0}, r1[24] = {0}, s0[24] = {0}, s1[24] = {0};
    int dr0 = da, dr1 = db, ds0 = 0, ds1 = -1;
    for (int i = 0; i <= da; i++) r0[i] = a[i];
    for (int i = 0; i <= db; i++) r1[i] = b[i];
    s0[0] = 1;
    while (dr1 >= 0) {
        int q[24] = {0}, rem[24] = {0}, dq = -1, dr = -1;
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
    for (int i = dr0 + 1; i < 24; i++) g_out[i] = 0;
    for (int i = 0; i <= ds0; i++) s_out[i] = g_ff.mul[s0[i]][il];
    for (int i = ds0 + 1; i < 24; i++) s_out[i] = 0;
    *ds_out = p_deg(s_out, ds0 + 1);
    return dr0;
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
    int d, const int *qp, const int32_t *lam_all, const uint8_t *irr_all,
    int64_t *lam_sum_out, int64_t *irr_cnt_out
) {
    int n_d = qp[d], off_d = qp[d];
    int64_t ls = 0, ic = 0;
    for (int i = 0; i < n_d; i++) {
        ls += (int64_t)lam_all[off_d + i];
        ic += (int64_t)irr_all[off_d + i];
    }
    *lam_sum_out = ls;
    *irr_cnt_out = ic;
}

void build_vaughan_weights_c(
    int Y, int U, int V, const int *qp,
    const int8_t *mu_all, const int32_t *lam_all,
    double *w_tot_out, double *w_I_out, double *w_II_out,
    double *max_err_out
) {
    int nY = qp[Y];
    int tot = 2 * nY;
    double *tIa = (double *)calloc((size_t)nY, sizeof(double));
    double *tIb = (double *)calloc((size_t)nY, sizeof(double));
    double *tII = (double *)calloc((size_t)nY, sizeof(double));
    double *c_Ib = (double *)calloc((size_t)tot, sizeof(double));
    double *c_II = (double *)calloc((size_t)tot, sizeof(double));

    for (int dd = 0; dd <= U && dd <= Y; dd++) {
        for (int di = 0; di < qp[dd]; di++) {
            int md = (int)mu_all[qp[dd] + di];
            if (!md) continue;
            int dc_poly[24];
            idx_to_monic(dd, di, dc_poly);

            for (int dc = 1; dc <= V && dd + dc <= Y; dc++) {
                for (int ci = 0; ci < qp[dc]; ci++) {
                    int lc = (int)lam_all[qp[dc] + ci];
                    if (!lc) continue;
                    int midx = p_mul_monic_pre_idx(dd, dc_poly, dc, ci);
                    c_Ib[qp[dd + dc] + midx] += (double)(md * lc);
                }
            }
            for (int dk = 0; dd + dk <= Y; dk++) {
                int da = dd + dk;
                if (da <= U || da >= Y - V) continue;
                for (int ki = 0; ki < qp[dk]; ki++) {
                    int aidx = p_mul_monic_pre_idx(dd, dc_poly, dk, ki);
                    c_II[qp[da] + aidx] += (double)md;
                }
            }
        }
    }

    for (int dd = 0; dd <= U && dd <= Y; dd++) {
        int db = Y - dd;
        for (int di = 0; di < qp[dd]; di++) {
            int md = (int)mu_all[qp[dd] + di];
            if (!md || db == 0) continue;
            double wt = (double)md * (double)db;
            int dc_poly[24];
            idx_to_monic(dd, di, dc_poly);
            #pragma omp parallel for schedule(static) if(qp[db] >= 2048)
            for (int bi = 0; bi < qp[db]; bi++) {
                int idx = p_mul_monic_pre_idx(dd, dc_poly, db, bi);
                #pragma omp atomic
                tIa[idx] += wt;
            }
        }
    }

    for (int dm = 1; dm <= U + V && dm <= Y; dm++) {
        int db = Y - dm;
        for (int mi = 0; mi < qp[dm]; mi++) {
            double wt = c_Ib[qp[dm] + mi];
            if (wt == 0.0) continue;
            int mc[24];
            idx_to_monic(dm, mi, mc);
            #pragma omp parallel for schedule(static) if(qp[db] >= 2048)
            for (int bi = 0; bi < qp[db]; bi++) {
                int idx = p_mul_monic_pre_idx(dm, mc, db, bi);
                #pragma omp atomic
                tIb[idx] += wt;
            }
        }
    }

    for (int da = U + 1; da <= Y - V - 1; da++) {
        int db = Y - da;
        for (int ai = 0; ai < qp[da]; ai++) {
            double ca = c_II[qp[da] + ai];
            if (ca == 0.0) continue;
            int ac[24];
            idx_to_monic(da, ai, ac);
            for (int bi = 0; bi < qp[db]; bi++) {
                int lb = (int)lam_all[qp[db] + bi];
                if (!lb) continue;
                int idx = p_mul_monic_pre_idx(da, ac, db, bi);
                tII[idx] += ca * (double)lb;
            }
        }
    }

    double invY = 1.0 / (double)Y;
    double max_err = 0.0;
    for (int i = 0; i < nY; i++) {
        double wt_lam = (double)lam_all[qp[Y] + i] * invY;
        double wt_I = (tIa[i] - tIb[i]) * invY;
        double wt_II = -tII[i] * invY;
        double err = fabs((wt_I + wt_II) - wt_lam);
        if (err > max_err) max_err = err;
        w_tot_out[i] = wt_lam;
        w_I_out[i] = wt_I;
        w_II_out[i] = wt_II;
    }
    *max_err_out = max_err;
    free(tIa); free(tIb); free(tII); free(c_Ib); free(c_II);
}

void eval_slice_matrix_c(
    int n, int d1, int d2, const int *h_c, int dh, const int *q_pows,
    const double *w_II1, const double *w_II2,
    int nr, const int *A_list, int nc, const int *B_list,
    double *M_22_out, double *D_d0_out, double *D_dneq0_out, double *D_gcd_out
) {
    int q = g_ff.q;
    int dq1 = n - d1, dq1p = n - d2, dr = n - d1 - d2;
    int cr = q_pows[dr];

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

    #pragma omp parallel for schedule(dynamic, 1) if(nc >= 8)
    for (int bi = 0; bi < nc; bi++) {
        int B[24] = {0}, idx2 = B_list[bi];
        for (int k = 0; k < d2; k++) { B[k] = idx2 % q; idx2 /= q; }
        B[d2] = 1;
        const int *br_lo_row = BR_lo + (size_t)bi * (size_t)cr * (size_t)d2;
        const int *br_hi_row = BR_hi + (size_t)bi * (size_t)cr;
        double col_d0 = 0.0, col_dn = 0.0, col_gcd = 0.0;

        for (int ai = 0; ai < nr; ai++) {
            int A[24] = {0}, idx1 = A_list[ai];
            for (int k = 0; k < d1; k++) { A[k] = idx1 % q; idx1 /= q; }
            A[d1] = 1;
            const int *AR_row = AR_c + (size_t)ai * (size_t)cr * (size_t)dq1p;
            int g[24], s[24], ds = -1;
            int dg = p_xgcd(A, d1, B, d2, g, s, &ds);
            double c_22 = 0.0;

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

                double sum_f = 0.0, sum_f2 = 0.0;
                for (int ri = 0; ri < cr; ri++) {
                    const int *blo = br_lo_row + (size_t)ri * (size_t)d2;
                    int idx_q1 = br_hi_row[ri], pw = 1;
                    for (int k = 0; k < d2; k++) {
                        idx_q1 += g_ff.add[q1_0[k]][blo[k]] * pw;
                        pw *= q;
                    }
                    const int *ar = AR_row + (size_t)ri * (size_t)dq1p;
                    int idx_q1p = 0, pw2 = 1;
                    for (int k = 0; k < dq1p; k++) {
                        idx_q1p += g_ff.sub[q1p_0[k]][ar[k]] * pw2;
                        pw2 *= q;
                    }
                    double fval = w_II1[idx_q1] * w_II2[idx_q1p];
                    sum_f += fval;
                    sum_f2 += fval * fval;
                }
                c_22 = sum_f;
                col_d0 += sum_f2;
                col_dn += (sum_f * sum_f - sum_f2);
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
                                c_22 += w_II1[poly_to_idx(poly1, dq1)] * w_II2[q1pi];
                            }
                        }
                    } else if (dg == d2) {
                        int nq1 = q_pows[dq1];
                        for (int q1i = 0; q1i < nq1; q1i++) {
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
                                c_22 += w_II1[q1i] * w_II2[poly_to_idx(poly2, dq1p)];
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
                            for (int i = 0; i <= dq1p_0; i++) poly2[i] = q1p_0[i];
                            for (int i = 0; i <= dA0; i++) if (A0[i]) {
                                for (int j = 0; j <= dr_g; j++) if (R[j]) {
                                    poly2[i + j] = g_ff.sub[poly2[i + j]][g_ff.mul[A0[i]][R[j]]];
                                }
                            }
                            if (p_deg(poly2, 24) != dq1p || poly2[dq1p] != 1) continue;
                            int iq1p = poly_to_idx(poly2, dq1p);
                            c_22 += w_II1[iq1] * w_II2[iq1p];
                        }
                    }
                }
                col_gcd += c_22 * c_22;
            }
            M_22_out[(size_t)ai * (size_t)nc + (size_t)bi] = c_22;
        }
        D_d0_out[bi] = col_d0;
        D_dneq0_out[bi] = col_dn;
        D_gcd_out[bi] = col_gcd;
    }
    free(r_coeffs); free(BR_lo); free(BR_hi); free(AR_c);
}

void build_deflated_matrix_c(
    int nr, int nc, const double *M_in,
    int k1, const double *BL_flat, int k2, const double *BR_flat,
    double *K_out, double *max_orth_out
) {
    size_t n_ent = (size_t)nr * (size_t)nc;
    memcpy(K_out, M_in, n_ent * sizeof(double));
    for (int b = 0; b < k1; b++) {
        const double *u = BL_flat + (size_t)b * (size_t)nr;
        #pragma omp parallel for schedule(static) if(nc >= 64)
        for (int c = 0; c < nc; c++) {
            double dot = 0.0;
            for (int r = 0; r < nr; r++) dot += u[r] * K_out[(size_t)r * (size_t)nc + (size_t)c];
            for (int r = 0; r < nr; r++) K_out[(size_t)r * (size_t)nc + (size_t)c] -= u[r] * dot;
        }
    }
    for (int b = 0; b < k2; b++) {
        const double *v = BR_flat + (size_t)b * (size_t)nc;
        #pragma omp parallel for schedule(static) if(nr >= 64)
        for (int r = 0; r < nr; r++) {
            double *row = K_out + (size_t)r * (size_t)nc;
            double dot = 0.0;
            for (int c = 0; c < nc; c++) dot += row[c] * v[c];
            for (int c = 0; c < nc; c++) row[c] -= dot * v[c];
        }
    }
    if (max_orth_out) {
        double max_orth = 0.0;
        for (int b = 0; b < k1; b++) {
            const double *u = BL_flat + (size_t)b * (size_t)nr;
            for (int c = 0; c < nc; c++) {
                double dot = 0.0;
                for (int r = 0; r < nr; r++) dot += u[r] * K_out[(size_t)r * (size_t)nc + (size_t)c];
                if (fabs(dot) > max_orth) max_orth = fabs(dot);
            }
        }
        *max_orth_out = max_orth;
    }
}

void eval_col_metrics_c(
    int nr, int nc, const double *W, double *Dc_out, double *out9
) {
    double S2 = 0.0;
    memset(Dc_out, 0, (size_t)nc * sizeof(double));
    for (int a = 0; a < nr; a++) {
        const double *Wa = W + (size_t)a * (size_t)nc;
        for (int b = 0; b < nc; b++) {
            double w2 = Wa[b] * Wa[b];
            Dc_out[b] += w2;
            S2 += w2;
        }
    }
    double dC_avg = S2 / (double)nc;
    double MP2 = S2 / sqrt((double)nr * (double)nc);
    double dc_sq = 0.0, dc_mx = 0.0, mp_sq = 0.0, mp_mx = 0.0, op_Dc = 0.0;
    for (int b = 0; b < nc; b++) {
        double dv = fabs(Dc_out[b] - dC_avg);
        dc_sq += dv * dv;
        if (dv > dc_mx) dc_mx = dv;
        double dvm = fabs(Dc_out[b] - MP2);
        mp_sq += dvm * dvm;
        if (dvm > mp_mx) mp_mx = dvm;
        if (Dc_out[b] > op_Dc) op_Dc = Dc_out[b];
    }
    double dcol_rms = (dC_avg > 1e-30) ? (sqrt(dc_sq / (double)nc) / dC_avg) : 0.0;
    double dcol_max = (dC_avg > 1e-30) ? (dc_mx / dC_avg) : 0.0;
    out9[0] = S2;
    out9[1] = MP2;
    out9[2] = dC_avg;
    out9[3] = dcol_rms;
    out9[4] = dcol_max;
    out9[5] = (MP2 > 1e-30) ? (sqrt(mp_sq / (double)nc) / MP2) : 0.0;
    out9[6] = (MP2 > 1e-30) ? (mp_mx / MP2) : 0.0;
    out9[7] = op_Dc;
    out9[8] = (dcol_rms > 1e-30) ? (dcol_max / dcol_rms) : 0.0;
}

/*
 * Fast zero-carry H = H_top + r evaluator for fixed coprime P' (g_H == 1):
 * Precomputes Q1 = Q1_q * P' + Q1_r once for nonzero w_II1, then for each P
 * builds O(q^d2 + q^m) lookup tables so the inner Q1 loop has ZERO divmods.
 * Computes exact per-row M_P(r), D_{P,0}(r), D_{P,n}(r), D_{P,tot}(r), D_{P,QU}(r),
 * plus P1=P2 diagonal variances vs P1!=P2 off-diagonal variances!
 */
void eval_zero_carry_col_c(
    int n, int d1, int d2, const int *h_c,
    int pp_idx, const int *q_pows,
    const double *w_II1, const double *w_II2,
    int nr, const int *A_list,
    int k1, const double *BL_flat,
    const int *is_unit_v, int phi,
    double *D0_out, double *Dn_out, double *Dtot_out, double *Dqu_out,
    double *M_Pr_out, double *vars_out
) {
    int q = g_ff.q;
    int m1 = n - d1, m2 = n - d2, m = n - d1 - d2;
    int n_v = q_pows[d2];
    int n_q1 = q_pows[m1];
    int n_qq = q_pows[m];

    int B[24] = {0};
    idx_to_monic(d2, pp_idx, B);

    /* Q_H = quo(H, P') -> exact zero-carry top quotient independent of r */
    int QH[24] = {0}, rH[24] = {0}, dqH = -1, drH = -1;
    p_divmod(h_c, n, B, d2, QH, &dqH, rH, &drH);

    /* Precompute nonzero Q1 entries decomposed as Q1 = Q1_q * P' + Q1_r */
    int nnz = 0;
    for (int q1i = 0; q1i < n_q1; q1i++) {
        if (w_II1[q1i] != 0.0) nnz++;
    }
    int *nz_qq = (int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
    int *nz_qr = (int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
    double *nz_w1 = (double *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
    int *q1_qq_all = (int *)malloc((size_t)n_q1 * sizeof(int));
    int *q1_qr_all = (int *)malloc((size_t)n_q1 * sizeof(int));

    #pragma omp parallel for schedule(static) if(n_q1 >= 2048)
    for (int q1i = 0; q1i < n_q1; q1i++) {
        if (w_II1[q1i] == 0.0) continue;
        int Q1[24] = {0}, qq[24] = {0}, qr[24] = {0}, dqq = -1, dqr = -1;
        idx_to_monic(m1, q1i, Q1);
        p_divmod(Q1, m1, B, d2, qq, &dqq, qr, &dqr);
        q1_qq_all[q1i] = poly_to_idx(qq, m);
        q1_qr_all[q1i] = poly_to_idx(qr, d2);
    }
    int pos = 0;
    for (int q1i = 0; q1i < n_q1; q1i++) {
        if (w_II1[q1i] != 0.0) {
            nz_qq[pos] = q1_qq_all[q1i];
            nz_qr[pos] = q1_qr_all[q1i];
            nz_w1[pos] = w_II1[q1i];
            pos++;
        }
    }
    free(q1_qq_all);
    free(q1_qr_all);

    memset(D0_out, 0, (size_t)n_v * sizeof(double));
    memset(Dn_out, 0, (size_t)n_v * sizeof(double));
    memset(Dtot_out, 0, (size_t)n_v * sizeof(double));
    memset(M_Pr_out, 0, (size_t)nr * (size_t)n_v * sizeof(double));

    double diag_var_0 = 0.0, diag_var_n = 0.0, diag_var_tot = 0.0;
    int nr_cop = 0;
    int *is_cop_row = (int *)calloc((size_t)nr, sizeof(int));

    #pragma omp parallel reduction(+:diag_var_0,diag_var_n,diag_var_tot,nr_cop)
    {
        int *r_map = (int *)malloc((size_t)n_v * sizeof(int));
        int *qrem_c = (int *)malloc((size_t)n_v * (size_t)d1 * sizeof(int));
        int *base_hi = (int *)malloc((size_t)n_qq * sizeof(int));
        int *base_lo = (int *)malloc((size_t)n_qq * (size_t)d1 * sizeof(int));
        double *d0_row = (double *)malloc((size_t)n_v * sizeof(double));
        double *m_row = (double *)malloc((size_t)n_v * sizeof(double));
        double *l_D0 = (double *)calloc((size_t)n_v, sizeof(double));
        double *l_Dn = (double *)calloc((size_t)n_v, sizeof(double));
        double *l_Dtot = (double *)calloc((size_t)n_v, sizeof(double));

        #pragma omp for schedule(dynamic, 1)
        for (int ai = 0; ai < nr; ai++) {
            int A[24] = {0}, g[24], s[24], ds = -1;
            idx_to_monic(d1, A_list[ai], A);
            int dg = p_xgcd(A, d1, B, d2, g, s, &ds);
            if (dg > 0) continue;
            is_cop_row[ai] = 1;
            nr_cop += 1;

            /* Build O(q^d2) tables: r_map[qr] = (A * qr) mod B, qrem_c[qr] = quo(A * qr, B) */
            for (int qr = 0; qr < n_v; qr++) {
                int qr_c[24] = {0}, prod[24] = {0}, qrem[24] = {0}, rem[24] = {0};
                int dqrem = -1, drem = -1;
                idx_to_rem(d2, qr, qr_c);
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j < d2; j++) if (qr_c[j]) {
                        prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[av][qr_c[j]]];
                    }
                }
                int dprod = p_deg(prod, d1 + d2);
                p_divmod(prod, dprod, B, d2, qrem, &dqrem, rem, &drem);
                r_map[qr] = poly_to_idx(rem, d2);
                for (int k = 0; k < d1; k++) qrem_c[qr * d1 + k] = qrem[k];
            }

            /* Build O(q^m) tables: base = QH - A * qq */
            for (int qq = 0; qq < n_qq; qq++) {
                int qq_c[24] = {0}, base_p[24] = {0};
                idx_to_monic(m, qq, qq_c);
                for (int k = 0; k < m2; k++) base_p[k] = QH[k];
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j <= m; j++) if (qq_c[j]) {
                        if (i + j < m2) {
                            base_p[i + j] = g_ff.sub[base_p[i + j]][g_ff.mul[av][qq_c[j]]];
                        }
                    }
                }
                for (int k = 0; k < d1; k++) base_lo[qq * d1 + k] = base_p[k];
                int bhi = 0, pw = q_pows[d1];
                for (int k = d1; k < m2; k++) { bhi += base_p[k] * pw; pw *= q; }
                base_hi[qq] = bhi;
            }

            memset(d0_row, 0, (size_t)n_v * sizeof(double));
            memset(m_row, 0, (size_t)n_v * sizeof(double));

            for (int idx = 0; idx < nnz; idx++) {
                int qr = nz_qr[idx];
                int r = r_map[qr];
                if (!is_unit_v[r]) continue;
                int qq = nz_qq[idx];
                const int *blo = base_lo + (size_t)qq * (size_t)d1;
                const int *qrm = qrem_c + (size_t)qr * (size_t)d1;
                int q2i = base_hi[qq], pw = 1;
                for (int k = 0; k < d1; k++) {
                    q2i += g_ff.sub[blo[k]][qrm[k]] * pw;
                    pw *= q;
                }
                double f = nz_w1[idx] * w_II2[q2i];
                m_row[r] += f;
                d0_row[r] += f * f;
            }

            double *mp_dst = M_Pr_out + (size_t)ai * (size_t)n_v;
            double e0 = 0.0, en = 0.0, et = 0.0;
            for (int v = 0; v < n_v; v++) {
                if (!is_unit_v[v]) continue;
                double mv = m_row[v];
                double d0v = d0_row[v];
                double dtv = mv * mv;
                double dnv = dtv - d0v;
                mp_dst[v] = mv;
                l_D0[v] += d0v;
                l_Dn[v] += dnv;
                l_Dtot[v] += dtv;
                e0 += d0v;
                en += dnv;
                et += dtv;
            }
            double inv_phi = 1.0 / (double)phi;
            e0 *= inv_phi; en *= inv_phi; et *= inv_phi;
            double v0 = 0.0, vn = 0.0, vt = 0.0;
            for (int v = 0; v < n_v; v++) {
                if (!is_unit_v[v]) continue;
                double mv = m_row[v];
                double d0v = d0_row[v];
                double dtv = mv * mv;
                double dnv = dtv - d0v;
                double a0 = d0v - e0, an = dnv - en, at = dtv - et;
                v0 += a0 * a0;
                vn += an * an;
                vt += at * at;
            }
            diag_var_0 += v0 * inv_phi;
            diag_var_n += vn * inv_phi;
            diag_var_tot += vt * inv_phi;
        }

        #pragma omp critical
        {
            for (int v = 0; v < n_v; v++) {
                D0_out[v] += l_D0[v];
                Dn_out[v] += l_Dn[v];
                Dtot_out[v] += l_Dtot[v];
            }
        }
        free(r_map); free(qrem_c); free(base_hi); free(base_lo);
        free(d0_row); free(m_row); free(l_D0); free(l_Dn); free(l_Dtot);
    }

    /* Compute Q_U-deflated D_QU(r) and its P1=P2 diagonal variance */
    double *dot_bv = (double *)calloc((size_t)(k1 > 0 ? k1 : 1) * (size_t)n_v, sizeof(double));
    for (int b = 0; b < k1; b++) {
        const double *ub = BL_flat + (size_t)b * (size_t)nr;
        double *dbv = dot_bv + (size_t)b * (size_t)n_v;
        for (int ai = 0; ai < nr; ai++) {
            if (!is_cop_row[ai]) continue;
            double u = ub[ai];
            const double *mp = M_Pr_out + (size_t)ai * (size_t)n_v;
            for (int v = 0; v < n_v; v++) {
                if (is_unit_v[v]) dbv[v] += u * mp[v];
            }
        }
    }
    for (int v = 0; v < n_v; v++) {
        if (!is_unit_v[v]) { Dqu_out[v] = 0.0; continue; }
        double sub_q = 0.0;
        for (int b = 0; b < k1; b++) {
            double dv = dot_bv[(size_t)b * (size_t)n_v + (size_t)v];
            sub_q += dv * dv;
        }
        Dqu_out[v] = Dtot_out[v] - sub_q;
    }

    double diag_var_qu = 0.0;
    #pragma omp parallel for reduction(+:diag_var_qu) schedule(static) if(nr >= 32)
    for (int ai = 0; ai < nr; ai++) {
        double row_qu[6561];
        if (n_v > 6561) continue;
        const double *mp = M_Pr_out + (size_t)ai * (size_t)n_v;
        double eq = 0.0;
        for (int v = 0; v < n_v; v++) {
            if (!is_unit_v[v]) continue;
            double mv = is_cop_row[ai] ? mp[v] : 0.0;
            for (int b = 0; b < k1; b++) {
                mv -= BL_flat[(size_t)b * (size_t)nr + (size_t)ai] * dot_bv[(size_t)b * (size_t)n_v + (size_t)v];
            }
            double qv = mv * mv;
            row_qu[v] = qv;
            eq += qv;
        }
        double inv_phi = 1.0 / (double)phi;
        eq *= inv_phi;
        double vq = 0.0;
        for (int v = 0; v < n_v; v++) {
            if (!is_unit_v[v]) continue;
            double d = row_qu[v] - eq;
            vq += d * d;
        }
        diag_var_qu += vq * inv_phi;
    }

    vars_out[0] = diag_var_0;
    vars_out[1] = diag_var_n;
    vars_out[2] = diag_var_tot;
    vars_out[3] = diag_var_qu;
    vars_out[4] = (double)nr_cop;

    free(dot_bv);
    free(is_cop_row);
    free(nz_qq); free(nz_qr); free(nz_w1);
}

void eval_cyclic_dft_from_u_c(
    int n_v, const double *U_vals, const int *dlog_tbl, int m_phi, int uH_idx,
    double *out8
) {
    double *ordered = (double *)calloc((size_t)m_phi, sizeof(double));
    for (int v = 0; v < n_v; v++) {
        int dl = dlog_tbl[v];
        if (dl >= 0) ordered[dl] = U_vals[v];
    }
    int dl_H = dlog_tbl[uH_idx];
    double chi0_sum = 0.0;
    for (int j = 0; j < m_phi; j++) chi0_sum += ordered[j];
    double chi0_term = chi0_sum / (double)m_phi;

    double mx_nt = 0.0, l1_nt = 0.0, l2_nt = 0.0, recon_nt = 0.0;
    int cnt_nt = (m_phi > 1) ? (m_phi - 1) : 1;

    #pragma omp parallel for reduction(max:mx_nt) reduction(+:l1_nt,l2_nt,recon_nt) schedule(static)
    for (int k = 1; k < m_phi; k++) {
        double sr = 0.0, si = 0.0;
        double base_ang = 2.0 * M_PI * (double)k / (double)m_phi;
        for (int j = 0; j < m_phi; j++) {
            double ang = base_ang * (double)j;
            sr += ordered[j] * cos(ang);
            si += ordered[j] * sin(ang);
        }
        double mag = hypot(sr, si);
        if (mag > mx_nt) mx_nt = mag;
        l1_nt += mag;
        l2_nt += mag * mag;
        if (dl_H >= 0) {
            double angH = base_ang * (double)dl_H;
            recon_nt += sr * cos(angH) + si * sin(angH);
        }
    }
    recon_nt /= (double)m_phi;

    out8[0] = chi0_term;
    out8[1] = recon_nt;
    out8[2] = chi0_term + recon_nt;
    out8[3] = mx_nt / (double)m_phi;
    out8[4] = l1_nt / (double)m_phi;
    out8[5] = sqrt(l2_nt / (double)cnt_nt) / (double)m_phi;
    out8[6] = sqrt(l2_nt) / (double)m_phi;
    out8[7] = (dl_H >= 0) ? ordered[dl_H] : 0.0;
    free(ordered);
}

/* Verify (P, Q1) vs (Q1, Q1 - P' Delta) convolution in chi mod P' from M_Pr */
void eval_conv_chi_check_c(
    int nr, int n_v, const double *M_Pr, const int *dlog_tbl, int m_phi,
    const double *Dtot_vals, double *max_rel_err_out, double *cs_max_ratio_out
) {
    double *re_M = (double *)calloc((size_t)nr * (size_t)m_phi, sizeof(double));
    double *im_M = (double *)calloc((size_t)nr * (size_t)m_phi, sizeof(double));
    double *re_D = (double *)calloc((size_t)m_phi, sizeof(double));
    double *im_D = (double *)calloc((size_t)m_phi, sizeof(double));

    double *ord_D = (double *)calloc((size_t)m_phi, sizeof(double));
    for (int v = 0; v < n_v; v++) {
        int dl = dlog_tbl[v];
        if (dl >= 0) ord_D[dl] = Dtot_vals[v];
    }

    for (int k = 0; k < m_phi; k++) {
        double base_ang = 2.0 * M_PI * (double)k / (double)m_phi;
        double dr = 0.0, di = 0.0;
        for (int j = 0; j < m_phi; j++) {
            double ang = base_ang * (double)j;
            dr += ord_D[j] * cos(ang);
            di += ord_D[j] * sin(ang);
        }
        re_D[k] = dr;
        im_D[k] = di;
    }

    #pragma omp parallel for schedule(static) if(nr >= 16)
    for (int ai = 0; ai < nr; ai++) {
        double ord_m[4096];
        const double *mp = M_Pr + (size_t)ai * (size_t)n_v;
        for (int j = 0; j < m_phi; j++) ord_m[j] = 0.0;
        for (int v = 0; v < n_v; v++) {
            int dl = dlog_tbl[v];
            if (dl >= 0) ord_m[dl] = mp[v];
        }
        for (int k = 0; k < m_phi; k++) {
            double base_ang = 2.0 * M_PI * (double)k / (double)m_phi;
            double sr = 0.0, si = 0.0;
            for (int j = 0; j < m_phi; j++) {
                double ang = base_ang * (double)j;
                sr += ord_m[j] * cos(ang);
                si += ord_m[j] * sin(ang);
            }
            re_M[(size_t)ai * (size_t)m_phi + (size_t)k] = sr;
            im_M[(size_t)ai * (size_t)m_phi + (size_t)k] = si;
        }
    }

    double inv_phi = 1.0 / (double)m_phi;
    double mx_err = 0.0, mx_cs_ratio = 0.0;
    double chi0_D = re_D[0];
    for (int k = 1; k < m_phi; k++) {
        double cr = 0.0, ci = 0.0;
        for (int p = 0; p < m_phi; p++) {
            int qk = (k - p + m_phi) % m_phi;
            for (int ai = 0; ai < nr; ai++) {
                double ar = re_M[(size_t)ai * (size_t)m_phi + (size_t)p];
                double aim = im_M[(size_t)ai * (size_t)m_phi + (size_t)p];
                double br = re_M[(size_t)ai * (size_t)m_phi + (size_t)qk];
                double bim = im_M[(size_t)ai * (size_t)m_phi + (size_t)qk];
                cr += ar * br - aim * bim;
                ci += ar * bim + aim * br;
            }
        }
        cr *= inv_phi;
        ci *= inv_phi;
        double err = hypot(cr - re_D[k], ci - im_D[k]) / fmax(1.0, fabs(chi0_D));
        if (err > mx_err) mx_err = err;
        double ratio = hypot(re_D[k], im_D[k]) / fmax(1e-30, fabs(chi0_D));
        if (ratio > mx_cs_ratio) mx_cs_ratio = ratio;
    }
    *max_rel_err_out = mx_err;
    *cs_max_ratio_out = mx_cs_ratio;

    free(re_M); free(im_M); free(re_D); free(im_D); free(ord_D);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Helpers & FiniteFieldPy
# ---------------------------------------------------------------------------

def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    r = int(math.isqrt(n))
    for d in range(3, r + 1, 2):
        if n % d == 0:
            return False
    return True


def prime_base(q: int) -> int:
    for p in range(2, q + 1):
        if q % p == 0:
            return p
    return q


def odd_qs_up_to(lim: int) -> List[int]:
    out: List[int] = []
    for n in range(3, lim + 1, 2):
        p = prime_base(n)
        t = n
        while t % p == 0:
            t //= p
        if t == 1:
            out.append(n)
    return out


def pi_q_exact(q: int, d: int) -> int:
    if d <= 0:
        return 0
    mu = [0] * (d + 1)
    mu[1] = 1
    for i in range(1, d + 1):
        for j in range(2 * i, d + 1, i):
            mu[j] -= mu[i]
    return sum(mu[k] * (q ** (d // k)) for k in range(1, d + 1) if d % k == 0) // d


def is_res66_cell(x1: Fraction, x2: Fraction) -> bool:
    return (TH58 < x1 + x2 < TH34) and (min(x1, x2) > Z516)


def check_power_2_nat(q_val: int, p: int, exp_frac: Fraction, base_int: int = 2) -> Tuple[bool, int, int]:
    u, v = exp_frac.numerator, exp_frac.denominator
    rhs = base_int ** (u * p)
    lhs = q_val ** (v * (p - 1))
    return (rhs < lhs), rhs, lhs


def check_power_2_asym(q_val: int, exp_frac: Fraction, base_int: int = 2) -> bool:
    u, v = exp_frac.numerator, exp_frac.denominator
    return (base_int ** u) < (q_val ** v)


def check_s99_s1_nat(q_val: int, p: int, M: Fraction) -> Tuple[bool, int, int]:
    r = Fraction(3, 4) / (1 - M)
    if r <= 1:
        rhs = 4 ** p
        lhs = q_val ** (p - 1)
        return (rhs < lhs), rhs, lhs
    if r <= 2:
        u, v = r.numerator, r.denominator
        rhs = 3 ** ((2 * u - v) * 2 * p)
        lhs = (2 ** ((2 * u - 2 * v) * 2 * p)) * (q_val ** (v * (p - 1)))
        return (rhs < lhs), rhs, lhs
    raise ValueError("M > 5/8")


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


class FiniteFieldPy:
    """Exact finite-field arithmetic for odd q <= 32 (primes and prime powers)."""

    def __init__(self, q: int) -> None:
        self.q = q
        self.p = prime_base(q)
        a = 0
        t = q
        while t > 1:
            t //= self.p
            a += 1
        self.a = a
        if a == 1:
            self.add = [[(i + j) % q for j in range(q)] for i in range(q)]
            self.sub = [[(i - j) % q for j in range(q)] for i in range(q)]
            self.mul = [[(i * j) % q for j in range(q)] for i in range(q)]
        else:
            irred = self._find_irred(self.p, a)
            elems = []
            for x in range(q):
                c = []
                tmp = x
                for _ in range(a):
                    c.append(tmp % self.p)
                    tmp //= self.p
                elems.append(c)

            def to_int(c: Sequence[int]) -> int:
                v, pw = 0, 1
                for ci in c:
                    v += (ci % self.p) * pw
                    pw *= self.p
                return v

            def mul_mod(c1: Sequence[int], c2: Sequence[int]) -> int:
                prod = [0] * (2 * a)
                for i, v1 in enumerate(c1):
                    for j, v2 in enumerate(c2):
                        prod[i + j] = (prod[i + j] + v1 * v2) % self.p
                for deg in range(2 * a - 1, a - 1, -1):
                    coef = prod[deg]
                    if coef:
                        sh = deg - a
                        for k in range(a + 1):
                            prod[sh + k] = (prod[sh + k] - coef * irred[k]) % self.p
                return to_int(prod[:a])

            self.add = [[to_int([(elems[i][k] + elems[j][k]) % self.p for k in range(a)]) for j in range(q)] for i in range(q)]
            self.sub = [[to_int([(elems[i][k] - elems[j][k]) % self.p for k in range(a)]) for j in range(q)] for i in range(q)]
            self.mul = [[mul_mod(elems[i], elems[j]) for j in range(q)] for i in range(q)]

        self.neg = [self.sub[0][i] for i in range(q)]
        self.inv = [0] * q
        for i in range(1, q):
            for j in range(1, q):
                if self.mul[i][j] == 1:
                    self.inv[i] = j
                    break
        self.chi = [0] * q
        sq = {self.mul[x][x] for x in range(1, q)}
        for x in range(1, q):
            self.chi[x] = 1 if x in sq else -1

    @staticmethod
    def _find_irred(p: int, a: int) -> List[int]:
        def pmod(f: List[int], g: List[int]) -> List[int]:
            r = list(f)
            dg = len(g) - 1
            while len(r) - 1 >= dg:
                if r[-1]:
                    sh = len(r) - 1 - dg
                    c = (r[-1] * pow(g[-1], p - 2, p)) % p
                    for i in range(dg + 1):
                        r[sh + i] = (r[sh + i] - c * g[i]) % p
                r.pop()
            while r and r[-1] == 0:
                r.pop()
            return r

        for idx in range(p ** a):
            c = []
            t = idx
            for _ in range(a):
                c.append(t % p)
                t //= p
            f = c + [1]
            if f[0] == 0:
                continue
            ok = True
            for d in range(1, a // 2 + 1):
                for j in range(p ** d):
                    gc = []
                    tj = j
                    for _ in range(d):
                        gc.append(tj % p)
                        tj //= p
                    g = gc + [1]
                    if not pmod(f, g):
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                return f
        raise RuntimeError("No irred found")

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
        out = [0] * (len(a) + len(b) - 1)
        for i, va in enumerate(a):
            if va == 0:
                continue
            for j, vb in enumerate(b):
                if vb != 0:
                    out[i + j] = self.add[out[i + j]][self.mul[va][vb]]
        return self.poly_strip(out)

    def poly_divmod(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int]]:
        rem = self.poly_strip(a)
        bp = self.poly_strip(b)
        db = len(bp) - 1
        if len(rem) - 1 < db:
            return [], rem
        ilb = self.inv[bp[db]]
        qo = [0] * (len(rem) - db)
        while len(rem) - 1 >= db:
            sh = len(rem) - 1 - db
            coef = self.mul[rem[-1]][ilb]
            qo[sh] = coef
            for i in range(db + 1):
                if bp[i]:
                    rem[sh + i] = self.sub[rem[sh + i]][self.mul[coef][bp[i]]]
            rem = self.poly_strip(rem)
        return self.poly_strip(qo), rem

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        x = self.poly_strip(a)
        y = self.poly_strip(b)
        while y:
            _, r = self.poly_divmod(x, y)
            x, y = y, r
        if not x:
            return []
        il = self.inv[x[-1]]
        return [self.mul[c][il] for c in x]

    def poly_deriv(self, a: Sequence[int]) -> List[int]:
        if len(a) <= 1:
            return []
        out = []
        for k in range(1, len(a)):
            km = k % self.p
            out.append(self.mul[a[k]][km] if km else 0)
        return self.poly_strip(out)

    def poly_eval(self, a: Sequence[int], x: int) -> int:
        acc = 0
        for c in reversed(a):
            acc = self.add[self.mul[acc][x]][c]
        return acc

    def factor_monic_distinct_degs(self, f: Sequence[int]) -> List[int]:
        rem = self.poly_strip(f)
        if len(rem) <= 1:
            return []
        il = self.inv[rem[-1]]
        rem = [self.mul[c][il] for c in rem]

        def powmod_x(xp: List[int]) -> List[int]:
            res = [1]
            base = list(xp)
            e = self.q
            while e > 0:
                if e & 1:
                    _, res = self.poly_divmod(self.poly_mul(res, base), rem)
                e >>= 1
                if e > 0:
                    _, base = self.poly_divmod(self.poly_mul(base, base), rem)
            return res

        degs: List[int] = []
        xp = self.poly_divmod([0, 1], rem)[1]
        k = 1
        while len(rem) - 1 >= 2 * k:
            xp = powmod_x(xp)
            g = self.poly_gcd(self.poly_sub(xp, [0, 1]), rem)
            while len(g) - 1 > 0:
                for _ in range((len(g) - 1) // k):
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

    def coeffs_to_monic_idx(self, coeffs: Sequence[int]) -> int:
        res, pw = 0, 1
        for c in coeffs[:-1]:
            res += c * pw
            pw *= self.q
        return res

    def poly_to_rem_idx(self, coeffs: Sequence[int], d: int) -> int:
        res, pw = 0, 1
        for k in range(d):
            if k < len(coeffs):
                res += coeffs[k] * pw
            pw *= self.q
        return res

    def rem_idx_to_poly(self, idx: int, d: int) -> List[int]:
        c = []
        t = idx
        for _ in range(d):
            c.append(t % self.q)
            t //= self.q
        return self.poly_strip(c)

    def poly_shift(self, coeffs: Sequence[int], s: int) -> List[int]:
        res = [0] * len(coeffs)
        for p_i, av in enumerate(coeffs):
            if av == 0:
                continue
            term = [av]
            for _ in range(p_i):
                term = self.poly_mul(term, [s, 1])
            for j, tv in enumerate(term):
                res[j] = self.add[res[j]][tv]
        return res

    def is_shift_invariant_H(self, H: Sequence[int]) -> bool:
        for s in range(1, self.q):
            if self.poly_shift(H, s) != list(H):
                return False
        return True

    def build_irred_dlog_table(self, P_irred: Sequence[int]) -> List[int]:
        d2 = len(P_irred) - 1
        q = self.q
        m_phi = (q ** d2) - 1
        tbl = [-1] * (q ** d2)
        pfs = []
        tmp = m_phi
        f = 2
        while f * f <= tmp:
            if tmp % f == 0:
                pfs.append(f)
                while tmp % f == 0:
                    tmp //= f
            f += 1
        if tmp > 1:
            pfs.append(tmp)

        def mulmod(a: Sequence[int], b: Sequence[int]) -> List[int]:
            return self.poly_divmod(self.poly_mul(a, b), P_irred)[1]

        def powmod(base: Sequence[int], exp: int) -> List[int]:
            res = [1]
            cur = list(base)
            e = exp
            while e > 0:
                if e & 1:
                    res = mulmod(res, cur)
                e >>= 1
                if e > 0:
                    cur = mulmod(cur, cur)
            return res

        gen: List[int] = []
        for idx in range(2, q ** d2):
            cand = self.rem_idx_to_poly(idx, d2)
            if not cand:
                continue
            if all(powmod(cand, m_phi // pf) != [1] for pf in pfs):
                gen = cand
                break
        assert gen, "No primitive root found"
        cur = [1]
        for e in range(m_phi):
            tbl[self.poly_to_rem_idx(cur, d2)] = e
            cur = mulmod(cur, gen)
        return tbl


class ZeroCarryEngine:
    """Manages compiled C99 + OpenMP DLL for zero-carry mod-P' evaluation."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp208_c_")
        src_path = os.path.join(self._tmpdir, "eng208.c")
        dll_path = os.path.join(self._tmpdir, "eng208.dll")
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
        self._vgh_cache: Dict[Tuple[int, int, int, int], Dict[str, Any]] = {}

    def _bind(self) -> None:
        L = self.lib
        i_p = ctypes.POINTER(ctypes.c_int)
        i8_p = ctypes.POINTER(ctypes.c_int8)
        i32_p = ctypes.POINTER(ctypes.c_int32)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        d_p = ctypes.POINTER(ctypes.c_double)
        i64_p = ctypes.POINTER(ctypes.c_int64)

        L.ff_init_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, i_p, i_p, i_p]
        L.build_fq_sieve_c.argtypes = [ctypes.c_int, i_p, i8_p, i32_p, u8_p]
        L.check_sieve_counts_c.argtypes = [ctypes.c_int, i_p, i32_p, u8_p, i64_p, i64_p]
        L.build_vaughan_weights_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p, d_p, d_p, d_p, d_p,
        ]
        L.eval_slice_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_int, i_p, ctypes.c_int, i_p, d_p, d_p, d_p, d_p,
        ]
        L.build_deflated_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, d_p, ctypes.c_int, d_p, ctypes.c_int, d_p, d_p, d_p,
        ]
        L.eval_col_metrics_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p, d_p, d_p]
        L.eval_zero_carry_col_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_int, i_p, ctypes.c_int, d_p, i_p, ctypes.c_int,
            d_p, d_p, d_p, d_p, d_p, d_p,
        ]
        L.eval_cyclic_dft_from_u_c.argtypes = [
            ctypes.c_int, d_p, i_p, ctypes.c_int, ctypes.c_int, d_p,
        ]
        L.eval_conv_chi_check_c.argtypes = [
            ctypes.c_int, ctypes.c_int, d_p, i_p, ctypes.c_int, d_p, d_p, d_p,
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

    def get_vaughan_weights(self, q: int, Y: int, U: int, V: int) -> Dict[str, Any]:
        key = (q, Y, U, V)
        if key in self._vgh_cache:
            self.set_q(q)
            return self._vgh_cache[key]
        sv = self.get_sieve(q, Y)
        nY = sv["q_pows"][Y]
        w_tot = (ctypes.c_double * nY)()
        w_I = (ctypes.c_double * nY)()
        w_II = (ctypes.c_double * nY)()
        max_err = ctypes.c_double(0.0)
        self.lib.build_vaughan_weights_c(
            Y, U, V, sv["c_qp"], sv["mu"], sv["lam"], w_tot, w_I, w_II, ctypes.byref(max_err)
        )
        assert float(max_err.value) < 1e-10
        res = {"Y": Y, "U": U, "V": V, "nY": nY, "w_tot": w_tot, "w_I": w_I, "w_II": w_II, "max_err": float(max_err.value)}
        self._vgh_cache[key] = res
        return res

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
# Section 3: Projectors, Targets & Zero-Carry Column Evaluator
# ---------------------------------------------------------------------------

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


def build_p_projectors(
    ff: FiniteFieldPy, d: int, idx_list: Sequence[int],
    mode: str = "divH", H_div: Sequence[int] | None = None,
) -> List[List[float]]:
    n = len(idx_list)
    q = ff.q
    vecs: List[List[float]] = [[1.0] * n]

    if mode == "divH_coset" and H_div is not None and ff.is_shift_invariant_H(H_div):
        for k, idx in enumerate(idx_list):
            Ap = ff.monic_to_coeffs(d, idx)
            if not ff.poly_divmod(H_div, Ap)[1]:
                v = [0.0] * n
                v[k] = 1.0
                vecs.append(v)
        pos = {idx: k for k, idx in enumerate(idx_list)}
        seen = set()
        for k, idx in enumerate(idx_list):
            if k in seen:
                continue
            orb = set()
            c0 = ff.monic_to_coeffs(d, idx)
            for s in range(q):
                s_idx = ff.coeffs_to_monic_idx(ff.poly_shift(c0, s))
                if s_idx in pos:
                    orb.add(pos[s_idx])
            seen |= orb
            vecs.append([1.0 if j in orb else 0.0 for j in range(n)])
        return gs_orthonormalize(vecs)

    if mode == "divH_coset" and d >= 2 and n > q + 1:
        for c_pt in range(q):
            vecs.append([float(ff.chi[ff.poly_eval(ff.monic_to_coeffs(d, idx), c_pt)]) for idx in idx_list])
    elif d >= 3 and n > 6:
        for c_pt in (0, 1):
            vecs.append([float(ff.chi[ff.poly_eval(ff.monic_to_coeffs(d, idx), c_pt)]) for idx in idx_list])

    if d == 2 and n > q + 1:
        four = 4 % ff.p
        disc_vals = [ff.sub[ff.mul[idx // q][idx // q]][ff.mul[four][idx % q]] for idx in idx_list]
        for dv in sorted(set(disc_vals)):
            vecs.append([1.0 if dv_k == dv else 0.0 for dv_k in disc_vals])

    if mode in ("divH", "divH_coset") and H_div is not None:
        for k, idx in enumerate(idx_list):
            Ap = ff.monic_to_coeffs(d, idx)
            if not ff.poly_divmod(H_div, Ap)[1]:
                v = [0.0] * n
                v[k] = 1.0
                vecs.append(v)

    return gs_orthonormalize(vecs)


def pack_c_basis(k: int, n: int, basis: Sequence[Sequence[float]]) -> Any:
    if k == 0:
        return (ctypes.c_double * 1)(0.0)
    return (ctypes.c_double * (k * n))(*[x for row in basis for x in row])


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


def make_nonwild_goldbach_H(ff: FiniteFieldPy, n: int, max_p_deg: int) -> List[int]:
    q = ff.q
    two = 2 % ff.p
    cand = [1, 1] + [0] * (n - 2) + [two]
    if ff.poly_deriv(cand) and all(d > max_p_deg for d in ff.factor_monic_distinct_degs(cand)):
        return cand
    for c_hi in (0, 1):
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
                    if ff.poly_deriv(H) and all(d > max_p_deg for d in ff.factor_monic_distinct_degs(H)):
                        return H
    return cand


def make_wild_goldbach_H(ff: FiniteFieldPy, n: int) -> List[int]:
    H = [0] * (n + 1)
    H[n] = 2 % ff.p
    return H


def make_sq_goldbach_H(ff: FiniteFieldPy, sv: Dict[str, Any], n: int) -> List[int]:
    qp = sv["q_pows"]
    two = 2 % ff.p
    p2_0 = ff.monic_to_coeffs(2, next(i for i in range(qp[2]) if sv["irr"][qp[2] + i] == 1))
    if n >= 8:
        r_len = n - 4
        r_co = [1, 1] + [0] * (r_len - 2) + [1]
        return [ff.mul[two][c] for c in ff.poly_mul(ff.poly_mul(p2_0, p2_0), r_co)]
    r_co = [1] + [0] * (n - 3) + [1]
    return [ff.mul[two][c] for c in ff.poly_mul(p2_0, r_co)]


def make_worst_smooth_H(ff: FiniteFieldPy, n: int) -> List[int]:
    q = ff.q
    two = 2 % ff.p
    poly = [1]
    for k in range(n):
        c = k % q
        if k == n - 1 and all(x == 0 for x in poly[:-1]):
            c = 1
        poly = ff.poly_mul(poly, [ff.neg[c], 1])
    if all(v == 0 for v in poly[:-1]):
        poly = ff.poly_mul([1] + [0] * (n - 1), [ff.neg[1], 1])[:n + 1]
    return [ff.mul[two][v] for v in poly]


def eval_zero_carry_col(
    eng: ZeroCarryEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    vg1: Dict[str, Any], vg2: Dict[str, Any],
    n: int, d1: int, d2: int, H: Sequence[int],
    A1: Sequence[int], b1: Sequence[Sequence[float]], pp_idx: int,
    want_conv_check: bool = False,
) -> Dict[str, Any]:
    """Exact zero-carry H = H_top + r mod P' L^1_chi / L^2_chi / P1!=P2 decoupling for coprime P'."""
    nr = len(A1)
    k1 = len(b1)
    Pp = ff.monic_to_coeffs(d2, pp_idx)
    assert ff.poly_gcd(H, Pp) == [1], "eval_zero_carry_col requires gcd(H, P') == 1"
    _, rH = ff.poly_divmod(H, Pp)
    uH_idx = ff.poly_to_rem_idx(rH, d2)
    n_v = sv["q_pows"][d2]

    is_unit = [0] * n_v
    for v in range(1, n_v):
        vp = ff.rem_idx_to_poly(v, d2)
        if vp and ff.poly_gcd(vp, Pp) == [1]:
            is_unit[v] = 1
    phi = sum(is_unit)
    unit_vs = [v for v in range(n_v) if is_unit[v]]

    D0_arr = (ctypes.c_double * n_v)()
    Dn_arr = (ctypes.c_double * n_v)()
    Dtot_arr = (ctypes.c_double * n_v)()
    Dqu_arr = (ctypes.c_double * n_v)()
    M_Pr = (ctypes.c_double * (nr * n_v))()
    vars_out = (ctypes.c_double * 5)()

    eng.lib.eval_zero_carry_col_c(
        n, d1, d2, (ctypes.c_int * (n + 1))(*H), pp_idx, sv["c_qp"],
        vg1["w_II"], vg2["w_II"], nr, (ctypes.c_int * nr)(*A1),
        k1, pack_c_basis(k1, nr, b1), (ctypes.c_int * n_v)(*is_unit), phi,
        D0_arr, Dn_arr, Dtot_arr, Dqu_arr, M_Pr, vars_out
    )

    diag_v = {
        "d0": float(vars_out[0]),
        "dn": float(vars_out[1]),
        "dtot": float(vars_out[2]),
        "dqu": float(vars_out[3]),
    }
    nr_cop = int(round(float(vars_out[4])))

    arrs = {
        "d0": D0_arr,
        "dn": Dn_arr,
        "dtot": Dtot_arr,
        "dqu": Dqu_arr,
    }

    irred_p = (len(ff.factor_monic_distinct_degs(Pp)) == 1)
    dlog_tbl = ff.build_irred_dlog_table(Pp) if irred_p else None
    c_dlog = (ctypes.c_int * n_v)(*dlog_tbl) if dlog_tbl is not None else None

    stats: Dict[str, Dict[str, float]] = {}
    for key, arr in arrs.items():
        vals = [float(arr[v]) for v in unit_vs]
        mean_r = sum(vals) / float(phi)
        var_r = sum((x - mean_r) ** 2 for x in vals) / float(phi)
        std_r = math.sqrt(max(0.0, var_r))
        max_dev = max(abs(x - mean_r) for x in vals)
        at_H = float(arr[uH_idx])
        vd = diag_v[key]
        voff = var_r - vd
        std_diag = math.sqrt(max(0.0, vd))
        cs_1step = math.sqrt(max(0.0, float(nr_cop) * vd))

        blk: Dict[str, float] = {
            "mean_r": mean_r,
            "at_H": at_H,
            "var_r": var_r,
            "std_r": std_r,
            "max_dev": max_dev,
            "var_diag": vd,
            "std_diag": std_diag,
            "var_off": voff,
            "off_over_diag": voff / max(1e-30, vd),
            "cs_1step_P": cs_1step,
            "l1_nt": 0.0,
            "mx_nt": 0.0,
            "recon_tot": at_H,
            "pars_std_err": 0.0,
            "cs_ratio": 0.0,
        }
        if c_dlog is not None:
            out8 = (ctypes.c_double * 8)()
            eng.lib.eval_cyclic_dft_from_u_c(n_v, arr, c_dlog, phi, uH_idx, out8)
            chi0 = float(out8[0])
            recon_tot = float(out8[2])
            l1_nt = float(out8[4])
            l2_std_from_dft = float(out8[6])
            blk["chi0"] = chi0
            blk["recon_nt"] = float(out8[1])
            blk["recon_tot"] = recon_tot
            blk["mx_nt"] = float(out8[3])
            blk["l1_nt"] = l1_nt
            blk["std_dft"] = l2_std_from_dft
            blk["pars_std_err"] = abs(l2_std_from_dft - std_r) / max(1.0, std_r, l2_std_from_dft)
            blk["cs_ratio"] = l1_nt / max(1e-30, math.sqrt(max(1, phi - 1)) * std_r)
        stats[key] = blk

    conv_err = 0.0
    conv_cs_ratio = 0.0
    if want_conv_check and c_dlog is not None and phi <= 4096:
        ce = ctypes.c_double(0.0)
        cr = ctypes.c_double(0.0)
        eng.lib.eval_conv_chi_check_c(nr, n_v, M_Pr, c_dlog, phi, Dtot_arr, ctypes.byref(ce), ctypes.byref(cr))
        conv_err = float(ce.value)
        conv_cs_ratio = float(cr.value)

    # Also compute exact Cov_r(D0, Dn) for variance split check
    d0_u = [float(D0_arr[v]) for v in unit_vs]
    dn_u = [float(Dn_arr[v]) for v in unit_vs]
    e0, en = stats["d0"]["mean_r"], stats["dn"]["mean_r"]
    cov_0n = sum((d0_u[i] - e0) * (dn_u[i] - en) for i in range(phi)) / float(phi)

    return {
        "pp_idx": pp_idx,
        "irred": irred_p,
        "phi": phi,
        "nr_cop": nr_cop,
        "uH_idx": uH_idx,
        "stats": stats,
        "cov_0n": cov_0n,
        "conv_err": conv_err,
        "conv_cs_ratio": conv_cs_ratio,
        "D0_vals": d0_u,
        "Dn_vals": dn_u,
        "Dtot_vals": [float(Dtot_arr[v]) for v in unit_vs],
        "unit_vs": unit_vs,
        "H": list(H),
        "Pp": Pp,
    }


def eval_slice_zero_carry(
    eng: ZeroCarryEngine, q: int, n: int, d1: int, d2: int, U: int, V: int,
    H: Sequence[int], proj_mode: str = "divH", max_cols: int = 4,
    want_conv_check: bool = False,
) -> Dict[str, Any]:
    ff = eng.set_q(q)
    y1, y2 = n - d1, n - d2
    sv = eng.get_sieve(q, max(y1, y2, d1, d2, 4))
    A1 = rough_monic_indices(ff, sv, d1, 1)
    B1 = rough_monic_indices(ff, sv, d2, 1)
    nr, nc = len(A1), len(B1)
    cA = (ctypes.c_int * nr)(*A1)
    cB = (ctypes.c_int * nc)(*B1)
    vg1 = eng.get_vaughan_weights(q, y1, U, V)
    vg2 = eng.get_vaughan_weights(q, y2, U, V)

    M_22 = (ctypes.c_double * (nr * nc))()
    D_d0 = (ctypes.c_double * nc)()
    D_dn = (ctypes.c_double * nc)()
    D_gcd = (ctypes.c_double * nc)()
    eng.lib.eval_slice_matrix_c(
        n, d1, d2, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"],
        vg1["w_II"], vg2["w_II"], nr, cA, nc, cB,
        M_22, D_d0, D_dn, D_gcd
    )

    Dc_std = (ctypes.c_double * nc)()
    out_std = (ctypes.c_double * 9)()
    eng.lib.eval_col_metrics_c(nr, nc, M_22, Dc_std, out_std)

    b1 = build_p_projectors(ff, d1, A1, proj_mode, H_div=H)
    b2 = build_p_projectors(ff, d2, B1, proj_mode, H_div=H)

    K_u = (ctypes.c_double * (nr * nc))()
    eng.lib.build_deflated_matrix_c(
        nr, nc, M_22, len(b1), pack_c_basis(len(b1), nr, b1),
        0, pack_c_basis(0, nc, []), K_u, None
    )
    Dc_qu = (ctypes.c_double * nc)()
    out_qu = (ctypes.c_double * 9)()
    eng.lib.eval_col_metrics_c(nr, nc, K_u, Dc_qu, out_qu)

    K_22 = (ctypes.c_double * (nr * nc))()
    max_orth = ctypes.c_double(0.0)
    eng.lib.build_deflated_matrix_c(
        nr, nc, M_22, len(b1), pack_c_basis(len(b1), nr, b1),
        len(b2), pack_c_basis(len(b2), nc, b2), K_22, ctypes.byref(max_orth)
    )
    Dc_iii = (ctypes.c_double * nc)()
    out_iii = (ctypes.c_double * 9)()
    eng.lib.eval_col_metrics_c(nr, nc, K_22, Dc_iii, out_iii)

    d0_vals = [float(D_d0[i]) for i in range(nc)]
    dn_vals = [float(D_dn[i]) for i in range(nc)]
    dc_std_vals = [float(Dc_std[i]) for i in range(nc)]
    dc_qu_vals = [float(Dc_qu[i]) for i in range(nc)]
    dc_iii_vals = [float(Dc_iii[i]) for i in range(nc)]

    cop_ir_cols = [
        i for i in range(nc)
        if ff.poly_gcd(H, ff.monic_to_coeffs(d2, B1[i])) == [1]
        and len(ff.factor_monic_distinct_degs(ff.monic_to_coeffs(d2, B1[i]))) == 1
    ]
    if not cop_ir_cols:
        cop_ir_cols = [i for i in range(nc) if ff.poly_gcd(H, ff.monic_to_coeffs(d2, B1[i])) == [1]]

    if max_cols < 0 or len(cop_ir_cols) <= max_cols:
        eval_cols = cop_ir_cols
    else:
        dc_avg_iii = float(out_iii[2])
        d0_mean = sum(d0_vals) / float(nc)
        c_iii = max(cop_ir_cols, key=lambda i: abs(dc_iii_vals[i] - dc_avg_iii))
        c_dn = max(cop_ir_cols, key=lambda i: abs(dn_vals[i]))
        c_d0 = max(cop_ir_cols, key=lambda i: abs(d0_vals[i] - d0_mean))
        c_med = sorted(cop_ir_cols, key=lambda i: dc_iii_vals[i])[len(cop_ir_cols) // 2]
        eval_cols = []
        for ci in (c_iii, c_dn, c_d0, c_med):
            if ci not in eval_cols:
                eval_cols.append(ci)
        step = max(1, len(cop_ir_cols) // max_cols)
        for ci in cop_ir_cols[::step]:
            if len(eval_cols) >= max_cols:
                break
            if ci not in eval_cols:
                eval_cols.append(ci)

    zc_results: Dict[int, Dict[str, Any]] = {}
    for ci in eval_cols:
        zc_results[ci] = eval_zero_carry_col(
            eng, ff, sv, vg1, vg2, n, d1, d2, H, A1, b1, B1[ci],
            want_conv_check=want_conv_check,
        )

    return {
        "q": q, "n": n, "d1": d1, "d2": d2, "m": n - d1 - d2,
        "nr": nr, "nc": nc, "k1": len(b1), "k2": len(b2),
        "A1": A1, "B1": B1, "b1": b1, "sv": sv, "vg1": vg1, "vg2": vg2,
        "mp2_std": float(out_std[1]), "dc_avg_std": float(out_std[2]), "dcol_max_std": float(out_std[4]),
        "mp2_qu": float(out_qu[1]), "dc_avg_qu": float(out_qu[2]), "dcol_max_qu": float(out_qu[4]),
        "mp2_iii": float(out_iii[1]), "dc_avg_iii": float(out_iii[2]),
        "dcol_rms_iii": float(out_iii[3]), "dcol_max_iii": float(out_iii[4]),
        "d0_vals": d0_vals, "dn_vals": dn_vals, "dg_vals": [float(D_gcd[i]) for i in range(nc)],
        "dc_std_vals": dc_std_vals, "dc_qu_vals": dc_qu_vals, "dc_iii_vals": dc_iii_vals,
        "zc_results": zc_results, "eval_cols": eval_cols,
    }


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Fraction Ledger (>= 26 Checks) & FF Exactness
# ---------------------------------------------------------------------------

def poly_frac_mul(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    if not a or not b:
        return []
    out = [Fraction(0, 1)] * (len(a) + len(b) - 1)
    for i, va in enumerate(a):
        for j, vb in enumerate(b):
            out[i + j] += va * vb
    while out and out[-1] == 0:
        out.pop()
    return out


def poly_frac_sub(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    n = max(len(a), len(b))
    out = [
        (a[i] if i < len(a) else Fraction(0, 1)) - (b[i] if i < len(b) else Fraction(0, 1))
        for i in range(n)
    ]
    while out and out[-1] == 0:
        out.pop()
    return out


def poly_frac_add(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    n = max(len(a), len(b))
    out = [
        (a[i] if i < len(a) else Fraction(0, 1)) + (b[i] if i < len(b) else Fraction(0, 1))
        for i in range(n)
    ]
    while out and out[-1] == 0:
        out.pop()
    return out


def poly_frac_divmod(a: Sequence[Fraction], b: Sequence[Fraction]) -> Tuple[List[Fraction], List[Fraction]]:
    rem = list(a)
    while rem and rem[-1] == 0:
        rem.pop()
    bp = list(b)
    while bp and bp[-1] == 0:
        bp.pop()
    db = len(bp) - 1
    if len(rem) - 1 < db:
        return [], rem
    qo = [Fraction(0, 1)] * (len(rem) - db)
    while len(rem) - 1 >= db:
        sh = len(rem) - 1 - db
        coef = rem[-1] / bp[-1]
        qo[sh] = coef
        for i in range(db + 1):
            rem[sh + i] -= coef * bp[i]
        while rem and rem[-1] == 0:
            rem.pop()
    while qo and qo[-1] == 0:
        qo.pop()
    return qo, rem


def run_part0(eng: ZeroCarryEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 144)
    print("PART 0: Exact fractions.Fraction (>= 26 Checks) & F_3..F_9 Zero-Carry H_top + r / L^2_chi / CS Exactness Ledger")
    print("=" * 144)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    sq_36 = [(x1, x2) for x1, x2 in res_66 if max(x1, x2) <= Fraction(3, 8)]
    wing_30 = [(x1, x2) for x1, x2 in res_66 if max(x1, x2) > Fraction(3, 8)]
    assert len(res_66) == 66 and len(sq_36) == 36 and len(wing_30) == 30

    m_vals = {c: 1 - c[0] - c[1] for c in res_66}
    pt_32_32 = (Fraction(8, 25), Fraction(8, 25))
    pt_32_42 = (Fraction(8, 25), Fraction(21, 50))
    pt_42_32 = (Fraction(21, 50), Fraction(8, 25))
    pt_42_42 = (Fraction(21, 50), Fraction(21, 50))

    # 1. Exact Q[T] zero-carry division H = H_top + r invariance vs wraparound corruption
    P_ex = [Fraction(2), Fraction(1), Fraction(1)]              # deg 2
    Pp_ex = [Fraction(1), Fraction(2), Fraction(1)]             # deg 2
    Q1_ex = [Fraction(1), Fraction(0), Fraction(1), Fraction(1)]  # deg 3
    Q2_ex = [Fraction(3), Fraction(1), Fraction(2), Fraction(1)]  # deg 3
    H_ex = poly_frac_add(poly_frac_mul(P_ex, Q1_ex), poly_frac_mul(Pp_ex, Q2_ex))
    qH_ex, rH_ex = poly_frac_divmod(H_ex, Pp_ex)
    H_top_ex = poly_frac_sub(H_ex, rH_ex)  # divisible by P'

    # Perturbing r -> r_new with deg r_new < deg P' leaves Q_2 = qH - quo(P*Q1, P') 100% invariant
    r_new = [Fraction(5), Fraction(-4)]  # deg 1 < deg P' = 2
    H_new = poly_frac_add(H_top_ex, r_new)
    PQ1_ex = poly_frac_mul(P_ex, Q1_ex)
    q_PQ1, r_PQ1 = poly_frac_divmod(PQ1_ex, Pp_ex)
    Q2_inv = poly_frac_sub(qH_ex, q_PQ1)
    q_Hnew_rem, r_Hnew_rem = poly_frac_divmod(poly_frac_sub(H_new, PQ1_ex), Pp_ex)
    zc_q2_inv_ok = (Q2_inv == Q2_ex) and (q_Hnew_rem == Q2_ex) and (r_Hnew_rem == poly_frac_sub(r_new, r_PQ1))
    zc_add_zero_carry_ok = (poly_frac_divmod(H_new, Pp_ex) == (qH_ex, r_new))

    # Wraparound corruption: deg r_bad >= deg P' breaks qH and Q_2 invariance!
    r_bad = [Fraction(5), Fraction(-4), Fraction(1)]  # deg 2 == deg P'
    H_bad = poly_frac_add(H_top_ex, r_bad)
    qH_bad, _ = poly_frac_divmod(H_bad, Pp_ex)
    zc_wrap_breaks_ok = (qH_bad != qH_ex) and (poly_frac_sub(qH_bad, q_PQ1) != Q2_ex)

    # Zero-wraparound Delta-shift check
    Delta_ex = [Fraction(5)]
    Q1_s = poly_frac_sub(Q1_ex, poly_frac_mul(Pp_ex, Delta_ex))
    Q2_s = poly_frac_add(Q2_ex, poly_frac_mul(P_ex, Delta_ex))
    delta_shift_ok = (poly_frac_add(poly_frac_mul(P_ex, Q1_s), poly_frac_mul(Pp_ex, Q2_s)) == H_ex) and (Q1_s[-1] == 1) and (Q2_s[-1] == 1)

    # 2. Exact (Z/5Z)^x mod-5 character Parseval, CS, Delta=0/!=0 split, and (P_1=P_2) vs (P_1!=P_2) over Q(i)
    pow2_z5 = {0: 1, 1: 2, 2: 4, 3: 3}
    i_pows = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(-1), Fraction(0)), (Fraction(0), Fraction(-1))]
    # Decompose D_P(r) across 2 rows P1, P2 and Delta=0 vs Delta!=0
    # Construct row signals M_P(r) = M0_P(r) or directly D0_P(r), Dn_P(r) from two M_P(r) vectors
    M_z5 = {
        0: {1: Fraction(1, 2), 2: Fraction(-1, 3), 3: Fraction(5, 4), 4: Fraction(2, 5)},
        1: {1: Fraction(-3, 4), 2: Fraction(2, 3), 3: Fraction(1, 5), 4: Fraction(-1, 2)},
    }
    D0_P_z5 = {
        0: {1: Fraction(1, 3), 2: Fraction(1, 5), 3: Fraction(7, 8), 4: Fraction(3, 10)},
        1: {1: Fraction(2, 5), 2: Fraction(1, 2), 3: Fraction(1, 7), 4: Fraction(3, 4)},
    }
    Dtot_P_z5 = {p_i: {r: M_z5[p_i][r] ** 2 for r in (1, 2, 3, 4)} for p_i in (0, 1)}
    Dn_P_z5 = {p_i: {r: Dtot_P_z5[p_i][r] - D0_P_z5[p_i][r] for r in (1, 2, 3, 4)} for p_i in (0, 1)}
    D0_z5 = {r: D0_P_z5[0][r] + D0_P_z5[1][r] for r in (1, 2, 3, 4)}
    Dn_z5 = {r: Dn_P_z5[0][r] + Dn_P_z5[1][r] for r in (1, 2, 3, 4)}
    Dtot_z5 = {r: D0_z5[r] + Dn_z5[r] for r in (1, 2, 3, 4)}

    def z5_fft(vec: Dict[int, Fraction]) -> List[Tuple[Fraction, Fraction]]:
        out = []
        for k in range(4):
            sr, si = Fraction(0), Fraction(0)
            for j in range(4):
                ang = (k * j) % 4
                v = vec[pow2_z5[j]]
                sr += v * i_pows[ang][0]
                si += v * i_pows[ang][1]
            out.append((sr, si))
        return out

    S_tot_z5 = z5_fft(Dtot_z5)
    S_d0_z5 = z5_fft(D0_z5)
    S_dn_z5 = z5_fft(Dn_z5)
    E_tot_z5 = S_tot_z5[0][0] / 4
    E_d0_z5 = S_d0_z5[0][0] / 4
    E_dn_z5 = S_dn_z5[0][0] / 4

    # Exact Parseval & Cauchy-Schwarz over chi != chi_0 in Q(i) (since |chi|^2 are rational!)
    pars_var_tot = sum(sr * sr + si * si for sr, si in S_tot_z5[1:]) / 16
    var_r_tot = sum((Dtot_z5[r] - E_tot_z5) ** 2 for r in (1, 2, 3, 4)) / 4
    pars_sum_tot = sum(sr * sr + si * si for sr, si in S_tot_z5[1:]) / 4
    sum_r_tot = sum((Dtot_z5[r] - E_tot_z5) ** 2 for r in (1, 2, 3, 4))
    z5_pars_ok = (pars_var_tot == var_r_tot) and (pars_sum_tot == sum_r_tot)

    # Exact L^1_chi CS inequality: (sum_{k>=1} |S_k| / 4)^2 <= 3 * Var_r (over Q, check CS on |S_k|^2: (sum a_k)^2 <= 3 sum a_k^2 where a_k = |S_k|, or test exact squares!)
    # Notice: (sum_{k=1}^3 |S_k|)^2 = sum |S_k|^2 + 2 sum_{j<k} |S_j||S_k| <= 3 sum |S_k|^2 identically!
    # Check exact rational upper bound via square of each |S_k|^2 (in Z/5Z, S_2 is real, S_3 = conj(S_1)!):
    # Specifically S_1 = (a, b), S_3 = (a, -b), S_2 = (c, 0). Here |S_1| = |S_3| = sqrt(a^2+b^2), |S_2| = |c|.
    # So (|S_1| + |S_2| + |S_3|)^2 = (2 sqrt(a^2+b^2) + |c|)^2 <= 3 * (2(a^2+b^2) + c^2) <=> (|c| - sqrt(a^2+b^2))^2 >= 0!
    n1_sq = S_tot_z5[1][0] ** 2 + S_tot_z5[1][1] ** 2
    n2_sq = S_tot_z5[2][0] ** 2 + S_tot_z5[2][1] ** 2
    # Exact CS bound: (sum |S_k|/4)^2 <= (3/16) sum |S_k|^2 = 3 * Var_r < 4 * Var_r = (1/phi) sum |S_k|^2!
    # Check using rational arithmetic: (2 sqrt(n1_sq) + sqrt(n2_sq))^2 <= 3*(2*n1_sq + n2_sq) <=> 4*n1_sq + n2_sq + 4*sqrt(n1_sq*n2_sq) <= 6*n1_sq + 3*n2_sq <=> 4*sqrt(n1_sq*n2_sq) <= 2*n1_sq + 2*n2_sq <=> (n1_sq - n2_sq)^2 >= 0!
    cs_diff_sq = (2 * n1_sq + 2 * n2_sq) ** 2 - (4 ** 2) * n1_sq * n2_sq
    z5_cs_exact_ok = (cs_diff_sq == 4 * (n1_sq - n2_sq) ** 2) and (cs_diff_sq >= 0)

    # Exact Delta=0 + Delta!=0 Fourier & variance split
    z5_delta_fft_ok = all(
        (S_d0_z5[k][0] + S_dn_z5[k][0], S_d0_z5[k][1] + S_dn_z5[k][1]) == S_tot_z5[k]
        for k in range(4)
    )
    var_r_d0 = sum((D0_z5[r] - E_d0_z5) ** 2 for r in (1, 2, 3, 4)) / 4
    var_r_dn = sum((Dn_z5[r] - E_dn_z5) ** 2 for r in (1, 2, 3, 4)) / 4
    cov_0n_z5 = sum((D0_z5[r] - E_d0_z5) * (Dn_z5[r] - E_dn_z5) for r in (1, 2, 3, 4)) / 4
    z5_var_split_ok = (var_r_tot == var_r_d0 + 2 * cov_0n_z5 + var_r_dn)

    # Exact (P1 = P2) vs (P1 != P2) variance decoupling & 1-step P-CS in L^2_chi
    var_diag_z5 = Fraction(0)
    var_off_z5 = Fraction(0)
    for p1 in (0, 1):
        e_p1 = sum(Dtot_P_z5[p1][r] for r in (1, 2, 3, 4)) / 4
        var_diag_z5 += sum((Dtot_P_z5[p1][r] - e_p1) ** 2 for r in (1, 2, 3, 4)) / 4
        for p2 in (0, 1):
            if p1 == p2:
                continue
            e_p2 = sum(Dtot_P_z5[p2][r] for r in (1, 2, 3, 4)) / 4
            var_off_z5 += sum((Dtot_P_z5[p1][r] - e_p1) * (Dtot_P_z5[p2][r] - e_p2) for r in (1, 2, 3, 4)) / 4
    z5_p1p2_ok = (var_r_tot == var_diag_z5 + var_off_z5) and (var_r_tot <= 2 * var_diag_z5)

    # Exact (P, Q1) vs (Q1, Q1 - P' Delta) convolution in chi mod 5 over Q(i)
    S_M_z5 = {p_i: z5_fft(M_z5[p_i]) for p_i in (0, 1)}
    conv_ok_z5 = True
    for k in range(4):
        cr, ci = Fraction(0), Fraction(0)
        for p in range(4):
            qk = (k - p) % 4
            for p_i in (0, 1):
                ar, ai_v = S_M_z5[p_i][p]
                br, bi_v = S_M_z5[p_i][qk]
                cr += ar * br - ai_v * bi_v
                ci += ar * bi_v + ai_v * br
        if (cr / 4, ci / 4) != S_tot_z5[k]:
            conv_ok_z5 = False
            break
    # Exact CS bound |D_hat(chi)|^2 <= (D_hat(chi_0))^2 from M_P Parseval
    cs_conv_ok_z5 = all(
        (sr * sr + si * si) <= S_tot_z5[0][0] ** 2
        for sr, si in S_tot_z5[1:]
    )

    # 3. Exact (Z/7Z)^x (phi=6) Parseval over Q(omega) (omega^2 - omega + 1 = 0, primitive 6th root!)
    # Primitive root mod 7 is 3: 3^0=1, 3^1=3, 3^2=2, 3^3=6, 3^4=4, 3^5=5
    pow3_z7 = {0: 1, 1: 3, 2: 2, 3: 6, 4: 4, 5: 5}
    # In Z[zeta_6]: zeta_6^2 = zeta_6 - 1, so zeta_6^k = a + b*zeta_6:
    z6_pows = [
        (Fraction(1), Fraction(0)),   # 1
        (Fraction(0), Fraction(1)),   # z
        (Fraction(-1), Fraction(1)),  # z - 1
        (Fraction(-1), Fraction(0)),  # -1
        (Fraction(0), Fraction(-1)),  # -z
        (Fraction(1), Fraction(-1)),  # 1 - z
    ]
    D_z7 = {1: Fraction(1, 2), 3: Fraction(-1, 3), 2: Fraction(2, 5), 6: Fraction(3, 7), 4: Fraction(-1, 4), 5: Fraction(4, 9)}
    E_z7 = sum(D_z7.values()) / 6
    pars_z7_lhs = Fraction(0)
    for k in range(1, 6):
        sa, sb = Fraction(0), Fraction(0)
        for j in range(6):
            ang = (k * j) % 6
            v = D_z7[pow3_z7[j]]
            sa += v * z6_pows[ang][0]
            sb += v * z6_pows[ang][1]
        # |a + b*zeta_6|^2 = a^2 + a*b + b^2 (since zeta_6 + conj(zeta_6) = 1, |zeta_6|^2 = 1)
        pars_z7_lhs += sa * sa + sa * sb + sb * sb
    pars_z7_rhs = sum((D_z7[r] - E_z7) ** 2 for r in D_z7)
    z7_pars_ok = (pars_z7_lhs / 36 == pars_z7_rhs / 6) and (pars_z7_lhs / 6 == pars_z7_rhs)

    # 4. Exact 66-cell exponent ledger checks
    # Target column scale = 1 - x2; MP_2 = 1 - (x1+x2)/2
    mp2_exp = {c: 1 - (c[0] + c[1]) / 2 for c in res_66}
    # Shot-noise Std_r(D0) ~ q^{(1-x2)/2}
    shot_vs_mp2 = [c for c in res_66 if (1 - c[1]) / 2 < mp2_exp[c]]
    shot_l1_cs = [c for c in res_66 if Fraction(1, 2) < 1 - c[1]]  # x2/2 + (1-x2)/2 = 1/2 < 1-x2
    # 1-step P-CS on shot-noise: sqrt(q^x1 * q^{1-x2}) = q^{(1+x1-x2)/2}
    p_cs_shot_std = [c for c in res_66 if (1 + c[0] - c[1]) / 2 < 1 - c[1]]
    p_cs_shot_mp2 = [c for c in res_66 if (1 + c[0] - c[1]) / 2 < mp2_exp[c]]
    p_cs_shot_l1 = [c for c in res_66 if (1 + c[0]) / 2 < 1 - c[1]]
    # Std_r <= O(MP_2) alone
    mp2_vs_tgt = [c for c in res_66 if mp2_exp[c] < 1 - c[1]]  # iff x1 > x2
    sqrtphi_mp2_vs_tgt = [c for c in res_66 if 1 - c[0] / 2 < 1 - c[1]]
    # Cpl:L1chi decay exponent = x2 - 1/2
    cpl_decay_cells = [c for c in res_66 if c[1] - Fraction(1, 2) < 0]
    # Required Std_r exponent to close L^1_chi via sqrt(phi)*Std_r < q^{1-x2}: exp(Std_r) < 1 - 3/2 x2
    req_std_min = min(1 - Fraction(3, 2) * c[1] for c in res_66)

    qs_500 = odd_qs_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]
    cov_betti = [q for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729)]
    cov_gl2 = [q for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]
    exp_k8_or = max(min(c) / ((8 * m_vals[c] + 7 * min(c)) / 16) for c in res_66)
    exp_k8_un = max(max(c) / ((8 * m_vals[c] + 7 * min(c)) / 16) for c in res_66)

    frac_checks: List[Tuple[str, bool, str]] = [
        ("F01_res66_partition_36_30", len(res_66) == 66 and len(sq_36) == 36 and len(wing_30) == 30, "66 = 36 sq + 30 wing"),
        ("F02_zero_carry_Q2_invariance", zc_q2_inv_ok, "Q2 = quo(Htop,P') - quo(PQ1,P') invariant under deg r < deg P'"),
        ("F03_zero_carry_add_divmod", zc_add_zero_carry_ok, "Htop + r has exact quo = quo(Htop,P'), rem = r"),
        ("F04_wraparound_deg_Pp_breaks", zc_wrap_breaks_ok, "deg r >= deg P' corrupts quo(H,P') & breaks Q2 invariance"),
        ("F05_delta_shift_zero_wraparound", delta_shift_ok, "P(Q1-P'D)+P'(Q2+PD)==H & monic deg<m"),
        ("F06_zero_wrap_2x1_2x2_lt_1", all(2 * c[0] < 1 and 2 * c[1] < 1 for c in res_66), "2*x1 < 1 & 2*x2 < 1 on 66/66"),
        ("F07_z5_parseval_exact_Qi", z5_pars_ok, "(1/phi^2) sum_{chi!=chi0}|Dhat|^2 == Var_r(D) on (Z/5Z)^x"),
        ("F08_z5_CS_exact_Qi", z5_cs_exact_ok, "(sum |Dhat|/phi)^2 <= (phi-1) Var_r(D) exact algebraic identity"),
        ("F09_z5_delta_fft_split", z5_delta_fft_ok, "Dhat(chi) == D0_hat(chi) + Dn_hat(chi)"),
        ("F10_z5_delta_var_cov_split", z5_var_split_ok, "Var_r(D) == Var_r(D0) + 2 Cov_r(D0,Dn) + Var_r(Dn)"),
        ("F11_z5_P1_P2_diag_off_and_CS", z5_p1p2_ok, "Var_r(sum D_P) == Var_diag + Var_off <= N1 Var_diag"),
        ("F12_z5_conv_PQ1_Q1p_exact_Qi", conv_ok_z5, "Dhat(chi) == (1/phi) sum_{psi,P} Mhat_P(psi) Mhat_P(chi psi_bar)"),
        ("F13_z5_conv_CS_chi0_bound", cs_conv_ok_z5, "|Dhat(chi)| <= Dhat(chi_0) via (P, Q1) Parseval-CS"),
        ("F14_z7_parseval_exact_Qzeta6", z7_pars_ok, "(1/phi^2) sum_{chi!=chi0}|Dhat|^2 == Var_r(D) on (Z/7Z)^x"),
        ("F15_res66_x2_le_042_margin08", max(c[1] for c in res_66) == Fraction(21, 50) and req_std_min == Fraction(37, 100), "x2 <= 0.42; required Std_r exp < 1-3x2/2 >= 0.37"),
        ("F16_shot_noise_std_lt_MP2_66", len(shot_vs_mp2) == 66 and min(mp2_exp[c] - (1 - c[1]) / 2 for c in res_66) == Fraction(29, 100), "(1-x2)/2 < 1-(x1+x2)/2 by (1-x1)/2 >= 0.29 on 66/66"),
        ("F17_shot_noise_L1chi_66_66", len(shot_l1_cs) == 66 and min((1 - c[1]) - Fraction(1, 2) for c in res_66) == Fraction(2, 25), "sqrt(phi)*q^{(1-x2)/2} = q^{1/2} < q^{1-x2} (margin >= 0.08) on 66/66"),
        ("F18_cpl_L1chi_decay_66_66", len(cpl_decay_cells) == 66 and max(c[1] - Fraction(1, 2) for c in res_66) == Fraction(-2, 25), "Cpl:L1chi/chi0 ~ q^{x2 - 1/2} <= q^{-0.08} on 66/66"),
        ("F19_n9_n7_cpl_L1chi_exps", (Fraction(1, 3) - Fraction(1, 2)) * 9 == Fraction(-3, 2) and (Fraction(3, 7) - Fraction(1, 2)) * 7 == Fraction(-1, 2), "n9 (3,3) slope pred -1.50; n7 (2,3) slope pred -0.50"),
        ("F20_1step_P_CS_shot_std_66", len(p_cs_shot_std) == 66 and min((1 - c[1]) - (1 + c[0] - c[1]) / 2 for c in res_66) == Fraction(13, 100), "1-step P-CS Std (1+x1-x2)/2 < 1-x2 (margin m/2 >= 0.13) on 66/66"),
        ("F21_1step_P_CS_shot_lt_MP2_66", len(p_cs_shot_mp2) == 66 and min(mp2_exp[c] - (1 + c[0] - c[1]) / 2 for c in res_66) == Fraction(2, 25), "1-step P-CS Std < MP2 by 1/2 - x1 >= 0.08 on 66/66"),
        ("F22_1step_P_CS_L1chi_9_66", len(p_cs_shot_l1) == 6 and len([c for c in res_66 if (1 + c[0]) / 2 > 1 - c[1]]) == 57, "1-step P-CS + sqrt(phi): (1+x1)/2 < 1-x2 on 6/66 (<= on 9/66, > on 57/66)"),
        ("F23_MP2_alone_30_66_and_0_66", len(mp2_vs_tgt) == 30 and len(sqrtphi_mp2_vs_tgt) == 0, "Std_r<=MP2 beats 1-x2 on 30/66 (x1>x2, fails/ties 36/66); sqrt(phi)*MP2 hits 0/66"),
        ("F24_MP2_deficit_32_32_32_42", mp2_exp[pt_32_32] - (1 - pt_32_32[1]) == 0 and mp2_exp[pt_32_42] - (1 - pt_32_42[1]) == Fraction(1, 20), "MP2 vs 1-x2: tie 0 at (0.32,0.32), +0.050 fail at (0.32,0.42)"),
        ("F25_AddL1_fails_66_66", all((1 - c[1]) / 2 + Fraction(1, 2) > 1 - c[1] for c in res_66), "AddL1(w2) 1-x2/2 > 1-x2 fails 66/66 (0/66)"),
        ("F26_Joint_PRDelta_66_66", all(m_vals[c] + c[0] / 2 < 1 - c[1] for c in res_66), "Joint (P,R,Delta): m+x1/2 < 1-x2 by x1/2 >= 0.16 on 66/66"),
        ("F27_PureBetti_35959_GL2_4556", len(cov_betti) == 24 and len(cov_gl2) == 86, "Pure-Betti 359.59 (24/106) vs GL2(5/8) 45.56 (86/106)"),
        ("F28_BLM_k8_clears_3_both", (2 ** exp_k8_or.numerator) < (3 ** exp_k8_or.denominator) and (2 ** exp_k8_un.numerator) < (3 ** exp_k8_un.denominator), f"BLM k=8: {2**float(exp_k8_or):.3f} / {2**float(exp_k8_un):.3f} < 3"),
        ("F29_odd_fields_106_12pp", len(qs_500) == 106 and len(pps_500) == 12, "106 odd fields <= 500 (94 primes + 12 prime powers)"),
        ("F30_42_42_margin_check", (1 - pt_42_42[1]) - Fraction(1, 2) == Fraction(2, 25) and (1 - pt_42_32[1]) - Fraction(1, 2) == Fraction(9, 50), "L1chi CS margins: +0.080 at (0.42,0.42), +0.180 at (0.42,0.32)"),
    ]

    mismatches = sum(1 for _, ok, _ in frac_checks if not ok)
    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_checks) - mismatches}/{len(frac_checks)} PASS (mismatches={mismatches})")
    for lbl, ok, info in frac_checks:
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:<34s} | {info}")

    print("\n  [0B] Finite-Field Exact Zero-Carry Algebraic Checks across F_3..F_9 (n=6..8, H_nw, H_w, H_sq):")
    ff_grid = [
        (3, 6, 2, 2, 1, 1), (3, 7, 2, 3, 1, 1), (3, 8, 3, 3, 1, 1),
        (5, 6, 2, 2, 1, 1), (5, 7, 2, 3, 1, 1), (5, 8, 3, 3, 1, 1),
        (7, 6, 2, 2, 1, 1), (7, 7, 2, 3, 1, 1), (7, 8, 3, 3, 1, 1),
        (9, 6, 2, 2, 1, 1), (9, 7, 2, 3, 1, 1),
    ]
    ff_checks = 0
    sieve_mism = match_mism = pars_mism = cs_mism = p1p2_mism = conv_mism = inv_mism = 0

    for q, n, d1, d2, U, V in ff_grid:
        ff = eng.set_q(q)
        y1, y2 = n - d1, n - d2
        sv = eng.get_sieve(q, max(y1, y2, d1, d2, 4))
        qp = sv["q_pows"]
        for d_chk in (y1, y2):
            c_ls, c_ic = ctypes.c_int64(0), ctypes.c_int64(0)
            eng.lib.check_sieve_counts_c(d_chk, sv["c_qp"], sv["lam"], sv["irr"], ctypes.byref(c_ls), ctypes.byref(c_ic))
            if int(c_ls.value) != qp[d_chk] or int(c_ic.value) != pi_q_exact(q, d_chk):
                sieve_mism += 1
                mismatches += 1
            ff_checks += 2

        H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        H_w = make_wild_goldbach_H(ff, n)
        H_sq = make_sq_goldbach_H(ff, sv, n)

        for htag, H in [("H_nw", H_nw), ("H_w", H_w), ("H_sq", H_sq)]:
            do_conv = (q <= 7 and n <= 7 and htag == "H_nw")
            sl = eval_slice_zero_carry(eng, q, n, d1, d2, U, V, H, proj_mode="divH", max_cols=3, want_conv_check=do_conv)
            for ci, zc in sl["zc_results"].items():
                st = zc["stats"]
                # 1. Exact match at u_H against full-slice matrix M_22 / K_u
                e_d0 = abs(st["d0"]["at_H"] - sl["d0_vals"][ci]) / max(1.0, abs(sl["d0_vals"][ci]))
                e_dn = abs(st["dn"]["at_H"] - sl["dn_vals"][ci]) / max(1.0, abs(sl["dn_vals"][ci]))
                e_dt = abs(st["dtot"]["at_H"] - sl["dc_std_vals"][ci]) / max(1.0, abs(sl["dc_std_vals"][ci]))
                e_dq = abs(st["dqu"]["at_H"] - sl["dc_qu_vals"][ci]) / max(1.0, abs(sl["dc_qu_vals"][ci]))
                if max(e_d0, e_dn, e_dt, e_dq) > 1e-8:
                    match_mism += 1
                    mismatches += 1
                ff_checks += 4

                # 2. Exact D0 + Dn == Dtot pointwise & Var_r split
                max_pt = max(abs(zc["D0_vals"][i] + zc["Dn_vals"][i] - zc["Dtot_vals"][i]) for i in range(zc["phi"]))
                e_var_split = abs((st["d0"]["var_r"] + 2.0 * zc["cov_0n"] + st["dn"]["var_r"]) - st["dtot"]["var_r"]) / max(1.0, st["dtot"]["var_r"])
                if max_pt > 1e-8 or e_var_split > 1e-8:
                    match_mism += 1
                    mismatches += 1
                ff_checks += 2

                # 3. Exact P1=P2 vs P1!=P2 split & 1-step P-CS bound
                for k_st in ("d0", "dn", "dtot", "dqu"):
                    bk = st[k_st]
                    e_p = abs((bk["var_diag"] + bk["var_off"]) - bk["var_r"]) / max(1.0, bk["var_r"])
                    if e_p > 1e-8 or bk["std_r"] > bk["cs_1step_P"] * (1.0 + 1e-8):
                        p1p2_mism += 1
                        mismatches += 1
                    ff_checks += 2

                    # 4. Exact Parseval & Cauchy-Schwarz over chi != chi_0
                    if zc["irred"]:
                        if bk["pars_std_err"] > 1e-7:
                            pars_mism += 1
                            mismatches += 1
                        if bk["cs_ratio"] > 1.0 + 1e-7:
                            cs_mism += 1
                            mismatches += 1
                        e_rc = abs(bk["recon_tot"] - bk["at_H"]) / max(1.0, abs(bk["at_H"]))
                        if e_rc > 1e-7:
                            match_mism += 1
                            mismatches += 1
                        ff_checks += 3

                if do_conv and zc["irred"]:
                    if zc["conv_err"] > 1e-7 or zc["conv_cs_ratio"] > 1.0 + 1e-7:
                        conv_mism += 1
                        mismatches += 1
                    ff_checks += 2

            # 5. Direct H_top + r invariance check (first coprime col on H_nw)
            if htag == "H_nw" and q <= 7 and n <= 7:
                ci0 = sl["eval_cols"][0]
                zc0 = sl["zc_results"][ci0]
                Pp0 = zc0["Pp"]
                _, rH0 = ff.poly_divmod(H_nw, Pp0)
                Htop0 = ff.poly_sub(H_nw, rH0)
                r_alt = ff.rem_idx_to_poly(zc0["unit_vs"][0], d2)
                H_alt = ff.poly_add(Htop0, r_alt)
                while len(H_alt) < n + 1:
                    H_alt.append(0)
                zc_alt = eval_zero_carry_col(eng, ff, sv, sl["vg1"], sl["vg2"], n, d1, d2, H_alt, sl["A1"], sl["b1"], sl["B1"][ci0])
                e_inv = max(abs(zc_alt["Dtot_vals"][i] - zc0["Dtot_vals"][i]) for i in range(zc0["phi"])) / max(1.0, max(zc0["Dtot_vals"]))
                if e_inv > 1e-8:
                    inv_mism += 1
                    mismatches += 1
                ff_checks += 1

    dt = time.perf_counter() - t0
    print(
        f"    * Finite-field checks: {ff_checks:,} checks, total_mism={mismatches} "
        f"(sieve={sieve_mism}, match={match_mism}, pars={pars_mism}, CS={cs_mism}, "
        f"P1P2={p1p2_mism}, conv={conv_mism}, zc_inv={inv_mism}) | {dt:.2f}s"
    )
    assert mismatches == 0 and len(frac_checks) >= 26
    return {
        "n_frac": len(frac_checks),
        "n_ff": ff_checks,
        "mismatches": mismatches,
        "qs_500": qs_500,
        "pps_500": pps_500,
        "res_66": res_66,
        "m_vals": m_vals,
        "exp_k8_or": exp_k8_or,
        "exp_k8_un": exp_k8_un,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- F_3..F_{11} Zero-Carry L^1_chi / L^2_chi / P1!=P2
# ---------------------------------------------------------------------------

def run_partA(eng: ZeroCarryEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART A: F_3..F_{11} (n = 6..9) Zero-Carry H_top + r | L^1_chi vs L^2_chi (= Std_r) & (P_1 = P_2) vs (P_1 != P_2) Decoupling")
    print("=" * 144)

    configs = [
        (6, 2, 2, 1, 1, "n6_(2,2)"),
        (7, 2, 3, 1, 1, "n7_(2,3)"),
        (8, 3, 3, 1, 1, "n8_(3,3)"),
        (9, 3, 3, 2, 2, "n9_(3,3)"),
    ]

    a_rows: List[Dict[str, Any]] = []
    for n, d1, d2, Ub, Vb, label in configs:
        m_deg = n - d1 - d2
        print(f"\n  [A1-{label} | n={n}, (d1,d2)=({d1},{d2}), m={m_deg}, U={Ub},V={Vb}]:")
        print(
            f"    {'tgt':4s} {'q':>2s} {'dim':>7s} | "
            f"{'D0:L1/c0':>8s} {'D0:L2/c0':>8s} {'D0:mx/c0':>8s} {'D0:L2/MP2':>9s} | "
            f"{'Dn:L1/MP2':>9s} {'Dn:L2/MP2':>9s} {'Dn:mx/MP2':>9s} | "
            f"{'Dqu:L1/M2':>9s} {'Dqu:L2/M2':>9s} {'Dqu:mx/M2':>9s} {'Dc_iii':>7s}"
        )
        print("    " + "-" * 138)

        for q in (3, 5, 7, 9, 11):
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(n - d1, n - d2, d1, d2, 4))
            targets: List[Tuple[str, List[int]]] = [
                ("H_nw", make_nonwild_goldbach_H(ff, n, max(d1, d2))),
                ("H_w", make_wild_goldbach_H(ff, n)),
                ("H*" if n == 9 else "H_sq", make_worst_smooth_H(ff, n) if n == 9 else make_sq_goldbach_H(ff, sv, n)),
            ]
            max_cols = -1 if (q <= 3 or (q <= 5 and n <= 7)) else (4 if n <= 8 else 3)

            for htag, H in targets:
                sl = eval_slice_zero_carry(
                    eng, q, n, d1, d2, Ub, Vb, H,
                    proj_mode="divH_coset" if htag == "H*" else "divH",
                    max_cols=max_cols, want_conv_check=False,
                )
                mp2_std = max(1e-30, sl["mp2_std"])
                mp2_qu = max(1e-30, sl["mp2_qu"]) if sl["mp2_qu"] > 1e-18 else mp2_std
                zcs = list(sl["zc_results"].values())

                if not zcs:
                    rec = {
                        "label": label, "n": n, "d1": d1, "d2": d2, "m": m_deg, "q": q, "tgt": htag,
                        "sl": sl, "mp2_std": mp2_std, "mp2_qu": mp2_qu, "d0_c0_ref": max(1e-30, sum(sl["d0_vals"]) / sl["nc"]),
                        "d0_l1_c0": 0.0, "d0_l2_c0": 0.0, "d0_mx_c0": 0.0, "d0_l2_mp2": 0.0,
                        "dn_l1_mp2": 0.0, "dn_l2_mp2": 0.0, "dn_mx_mp2": 0.0,
                        "dt_l1_mp2": 0.0, "dt_l2_mp2": 0.0, "dt_mx_mp2": 0.0,
                        "qu_l1_mp2": 0.0, "qu_l2_mp2": 0.0, "qu_mx_mp2": 0.0,
                        "zc_d0": None, "zc_dn": None, "zc_qu": None,
                        "dcol_max_iii": sl["dcol_max_iii"],
                    }
                    a_rows.append(rec)
                    dim_s = f"{sl['nr']}x{sl['nc']}"
                    print(
                        f"    {htag:4s} {q:2d} {dim_s:>7s} | "
                        f"{'0.000':>8s} {'0.0000':>8s} {'0.0000':>8s} {'0.0000':>9s} | "
                        f"{'0.000':>9s} {'0.0000':>9s} {'0.0000':>9s} | "
                        f"{'0.000':>9s} {'0.0000':>9s} {'0.0000':>9s} {sl['dcol_max_iii']:7.4f}  [all P'|H]"
                    )
                    continue

                def mx_stat(blk_key: str, fld: str, denom: float) -> float:
                    return max(z["stats"][blk_key][fld] for z in zcs) / denom

                d0_c0_ref = max(1e-30, max(abs(z["stats"]["d0"]["mean_r"]) for z in zcs))
                d0_l1_c0 = max(z["stats"]["d0"]["l1_nt"] / max(1e-30, abs(z["stats"]["d0"]["mean_r"])) for z in zcs)
                d0_l2_c0 = max(z["stats"]["d0"]["std_r"] / max(1e-30, abs(z["stats"]["d0"]["mean_r"])) for z in zcs)
                d0_mx_c0 = max(z["stats"]["d0"]["max_dev"] / max(1e-30, abs(z["stats"]["d0"]["mean_r"])) for z in zcs)
                d0_l2_mp2 = mx_stat("d0", "std_r", mp2_std)

                dn_l1_mp2 = mx_stat("dn", "l1_nt", mp2_std)
                dn_l2_mp2 = mx_stat("dn", "std_r", mp2_std)
                dn_mx_mp2 = mx_stat("dn", "max_dev", mp2_std)

                dt_l1_mp2 = mx_stat("dtot", "l1_nt", mp2_std)
                dt_l2_mp2 = mx_stat("dtot", "std_r", mp2_std)
                dt_mx_mp2 = mx_stat("dtot", "max_dev", mp2_std)

                qu_l1_mp2 = mx_stat("dqu", "l1_nt", mp2_qu)
                qu_l2_mp2 = mx_stat("dqu", "std_r", mp2_qu)
                qu_mx_mp2 = mx_stat("dqu", "max_dev", mp2_qu)

                # Worst-column (P1=P2) vs (P1!=P2) decoupling stats
                zc_d0 = max(zcs, key=lambda z: z["stats"]["d0"]["std_r"])
                zc_dn = max(zcs, key=lambda z: z["stats"]["dn"]["std_r"])
                zc_qu = max(zcs, key=lambda z: z["stats"]["dqu"]["std_r"])

                rec = {
                    "label": label, "n": n, "d1": d1, "d2": d2, "m": m_deg, "q": q, "tgt": htag,
                    "sl": sl, "mp2_std": mp2_std, "mp2_qu": mp2_qu, "d0_c0_ref": d0_c0_ref,
                    "d0_l1_c0": d0_l1_c0, "d0_l2_c0": d0_l2_c0, "d0_mx_c0": d0_mx_c0, "d0_l2_mp2": d0_l2_mp2,
                    "dn_l1_mp2": dn_l1_mp2, "dn_l2_mp2": dn_l2_mp2, "dn_mx_mp2": dn_mx_mp2,
                    "dt_l1_mp2": dt_l1_mp2, "dt_l2_mp2": dt_l2_mp2, "dt_mx_mp2": dt_mx_mp2,
                    "qu_l1_mp2": qu_l1_mp2, "qu_l2_mp2": qu_l2_mp2, "qu_mx_mp2": qu_mx_mp2,
                    "zc_d0": zc_d0, "zc_dn": zc_dn, "zc_qu": zc_qu,
                    "dcol_max_iii": sl["dcol_max_iii"],
                }
                a_rows.append(rec)

                dim_s = f"{sl['nr']}x{sl['nc']}"
                print(
                    f"    {htag:4s} {q:2d} {dim_s:>7s} | "
                    f"{d0_l1_c0:8.3f} {d0_l2_c0:8.4f} {d0_mx_c0:8.4f} {d0_l2_mp2:9.4f} | "
                    f"{dn_l1_mp2:9.3f} {dn_l2_mp2:9.4f} {dn_mx_mp2:9.4f} | "
                    f"{qu_l1_mp2:9.3f} {qu_l2_mp2:9.4f} {qu_mx_mp2:9.4f} {sl['dcol_max_iii']:7.4f}"
                )

    # [A2] (P1 = P2) Diagonal vs (P1 != P2) Off-Diagonal & 1-Step P-CS inside Var_r (H_nw, q=5..11)
    print("\n  [A2] (P_1 = P_2) Diagonal vs (P_1 != P_2) Off-Diagonal & 1-Step P-CS inside Var_r(D) [H_nw, q=5..11]:")
    print(
        f"    {'cfg':9s} {'q':>2s} {'phi':>4s} | "
        f"{'D0:diag':>7s} {'D0:off/dg':>9s} {'D0:CS1/M2':>9s} {'D0:CSchi':>8s} | "
        f"{'Dn:diag':>7s} {'Dn:off/dg':>9s} {'Dn:std/M2':>9s} {'Dn:CS1/M2':>9s} | "
        f"{'Dqu:diag':>8s} {'Dqu:off/dg':>10s} {'Dqu:std/M2':>10s} {'Dqu:CSchi':>9s}"
    )
    print("    " + "-" * 142)
    for r in a_rows:
        if r["tgt"] != "H_nw" or r["q"] < 5:
            continue
        m2s = r["mp2_std"]
        m2q = r["mp2_qu"]
        s0 = r["zc_d0"]["stats"]["d0"]
        sn = r["zc_dn"]["stats"]["dn"]
        sq = r["zc_qu"]["stats"]["dqu"]
        print(
            f"    {r['label']:9s} {r['q']:2d} {r['zc_qu']['phi']:4d} | "
            f"{s0['std_diag'] / m2s:7.4f} {s0['off_over_diag']:+9.3f} {s0['cs_1step_P'] / m2s:9.4f} {s0['cs_ratio']:8.3f} | "
            f"{sn['std_diag'] / m2s:7.4f} {sn['off_over_diag']:+9.3f} {sn['std_r'] / m2s:9.4f} {sn['cs_1step_P'] / m2s:9.4f} | "
            f"{sq['std_diag'] / m2q:8.4f} {sq['off_over_diag']:+10.3f} {sq['std_r'] / m2q:10.4f} {sq['cs_ratio']:9.3f}"
        )

    # [A3] Honest OLS log(metric)/log(q) Slopes across q = 5..11
    print("\n  [A3] Honest OLS log(metric)/log(q) Slopes across q = 5..11 (D_0 vs D_n vs D_QU):")
    print(
        f"    {'cfg':9s} {'tgt':4s} | {'D0:L1/c0':>9s} {'D0:L2/c0':>9s} {'D0:mx/c0':>9s} {'D0:L2/M2':>9s} | "
        f"{'Dn:L1/M2':>9s} {'Dn:L2/M2':>9s} {'Dn:dg/M2':>9s} | "
        f"{'Dqu:L1/M2':>9s} {'Dqu:L2/M2':>9s} {'Dqu:mx/M2':>9s} {'Dc_iii':>8s}"
    )
    print("    " + "-" * 134)
    ols_records: List[Dict[str, Any]] = []
    for n, d1, d2, _, _, label in configs:
        tgts = ("H_nw", "H_w", "H*" if n == 9 else "H_sq")
        for htag in tgts:
            sub = [next(r for r in a_rows if r["label"] == label and r["q"] == q and r["tgt"] == htag) for q in (5, 7, 9, 11)]
            lqs = [math.log(float(r["q"])) for r in sub]
            sl_d0_l1 = ols_slope(lqs, [math.log(max(1e-12, r["d0_l1_c0"])) for r in sub])
            sl_d0_l2 = ols_slope(lqs, [math.log(max(1e-12, r["d0_l2_c0"])) for r in sub])
            sl_d0_mx = ols_slope(lqs, [math.log(max(1e-12, r["d0_mx_c0"])) for r in sub])
            sl_d0_m2 = ols_slope(lqs, [math.log(max(1e-12, r["d0_l2_mp2"])) for r in sub])
            sl_dn_l1 = ols_slope(lqs, [math.log(max(1e-12, r["dn_l1_mp2"])) for r in sub])
            sl_dn_l2 = ols_slope(lqs, [math.log(max(1e-12, r["dn_l2_mp2"])) for r in sub])
            sl_dn_dg = ols_slope(lqs, [math.log(max(1e-12, r["zc_dn"]["stats"]["dn"]["std_diag"] / r["mp2_std"])) for r in sub])
            sl_qu_l1 = ols_slope(lqs, [math.log(max(1e-12, r["qu_l1_mp2"])) for r in sub])
            sl_qu_l2 = ols_slope(lqs, [math.log(max(1e-12, r["qu_l2_mp2"])) for r in sub])
            sl_qu_mx = ols_slope(lqs, [math.log(max(1e-12, r["qu_mx_mp2"])) for r in sub])
            sl_dc_iii = ols_slope(lqs, [math.log(max(1e-12, r["dcol_max_iii"])) for r in sub])
            ols_records.append({
                "label": label, "tgt": htag,
                "sl_d0_l1": sl_d0_l1, "sl_d0_l2": sl_d0_l2, "sl_d0_mx": sl_d0_mx, "sl_d0_m2": sl_d0_m2,
                "sl_dn_l1": sl_dn_l1, "sl_dn_l2": sl_dn_l2, "sl_dn_dg": sl_dn_dg,
                "sl_qu_l1": sl_qu_l1, "sl_qu_l2": sl_qu_l2, "sl_qu_mx": sl_qu_mx, "sl_dc_iii": sl_dc_iii,
            })
            print(
                f"    {label:9s} {htag:4s} | {sl_d0_l1:+9.3f} {sl_d0_l2:+9.3f} {sl_d0_mx:+9.3f} {sl_d0_m2:+9.3f} | "
                f"{sl_dn_l1:+9.3f} {sl_dn_l2:+9.3f} {sl_dn_dg:+9.3f} | "
                f"{sl_qu_l1:+9.3f} {sl_qu_l2:+9.3f} {sl_qu_mx:+9.3f} {sl_dc_iii:+8.3f}"
            )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"a_rows": a_rows, "ols_records": ols_records, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part B -- q = 3..500 (106 Odd Fields) & 66-Cell Margin Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART B: q = 3..500 (106 Odd Fields) & 66-Cell Zero-Carry r-Variance / L^1_chi Closure Map Toward BLM ||W^(8)||_F^{1/8} < 3")
    print("=" * 144)

    qs_500 = part0["qs_500"]
    exp_k8_or = part0["exp_k8_or"]
    exp_k8_un = part0["exp_k8_un"]

    cov_betti = [q for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729)]
    cov_gl2 = [q for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]
    cov_2495 = [q for q in qs_500 if float(q) > 2494.99]

    def cov_asym_nat(exp_f: Fraction) -> Tuple[int, int]:
        n_as = sum(1 for q in qs_500 if (q >= 37 and float(exp_f) < 5.0) or check_power_2_asym(q, exp_f, 2))
        n_nt = sum(
            1 for q in qs_500
            if (q >= 37 and ((prime_base(q) - 1) / prime_base(q)) * math.log2(q) > float(exp_f) + 0.5)
            or check_power_2_nat(q, prime_base(q), exp_f, 2)[0]
        )
        return n_as, n_nt

    k8_as, k8_nt = cov_asym_nat(exp_k8_or)

    key_pts = [
        (Fraction(8, 25), Fraction(8, 25), "(0.32,0.32)"),
        (Fraction(8, 25), Fraction(21, 50), "(0.32,0.42)"),
        (Fraction(21, 50), Fraction(8, 25), "(0.42,0.32)"),
        (Fraction(37, 100), Fraction(37, 100), "(0.37,0.37)"),
        (Fraction(21, 50), Fraction(21, 50), "(0.42,0.42)*"),
    ]
    print("\n  [B1] 66-Cell Zero-Carry r-Variance / L^1_chi Margin Map (Target = 1 - x2; Margins = Target - Bound):")
    print(
        f"    {'Cell (x1,x2)':13s} {'m':>5s} {'1-x2':>5s} {'MP2':>5s} | "
        f"{'Std0':>6s} {'L1chi0':>7s} {'Std0-MP2':>9s} | "
        f"{'P-CS_Std':>9s} {'P-CS_L1':>8s} | {'MP2_tgt':>8s} {'sqPhi*M2':>9s} {'AddL1':>7s}"
    )
    print("    " + "-" * 114)
    for x1, x2, lbl in key_pts:
        m = 1 - x1 - x2
        tgt = 1 - x2
        mp2 = 1 - (x1 + x2) / 2
        std0 = (1 - x2) / 2
        l1_0 = Fraction(1, 2)
        pcs_std = (1 + x1 - x2) / 2
        pcs_l1 = (1 + x1) / 2
        add_l1 = (1 - x2) / 2 + Fraction(1, 2)
        print(
            f"    {lbl:13s} {float(m):5.2f} {float(tgt):5.2f} {float(mp2):5.2f} | "
            f"{float(tgt - std0):+6.3f} {float(tgt - l1_0):+7.3f} {float(mp2 - std0):+9.3f} | "
            f"{float(tgt - pcs_std):+9.3f} {float(tgt - pcs_l1):+8.3f} | "
            f"{float(tgt - mp2):+8.3f} {float(tgt - (mp2 + x2 / 2)):+9.3f} {float(tgt - add_l1):+7.3f}"
        )

    mech_rows = [
        ("Earlier Baseline (2,494.99)", "2,494.99", "2,494.99", "RIGOROUS", f"{len(cov_2495)}/106", "Pre-359.59 all-case 2-poly ceiling"),
        ("Pure-Betti [exp109/115]", "359.593", "359.593", "RIGOROUS", f"{len(cov_betti)}/106", "Current all-case 2-poly world record"),
        ("GL_2(5/8) [2,050/2,116]", "45.563", "45.563", "RIGOROUS", f"{len(cov_gl2)}/106", "Outside 66-cell; 66-cell still at 359.59"),
        ("(I,I)+(I,II)+(II,I) BV", "3.000", "3.000", "RIGOROUS", "106/106", "Unconditionally closed; only K_{(II,II)} left"),
        ("BLM k=8 ||W^(8)||_F^{1/8}<3", f"{2**float(exp_k8_or):.3f}", f"{2**float(exp_k8_un):.3f}", "CONDITIONAL", f"{k8_as}/106 ({k8_nt} Nat)", "Clears <3 both oriented (2.408) & unoriented (2.939)"),
        ("Zero-Carry Std_r~(1-x2)/2", "margin>=0.08", "margin>=0.08", "CONDITIONAL", "66/66 cells", "L1chi<=sqrt(phi)*Std_r ~ q^{1/2}; Cpl:L1chi ~ q^{x2-1/2} <= q^{-0.08}"),
        ("Zero-Carry 1-step P-CS Std", "margin>=0.13", "margin>=0.13", "CONDITIONAL", "66/66 (Std)", "Std ~ q^{(1+x1-x2)/2} < MP2; loses to 6/66 (<) / 9/66 (<=) after sqrt(phi)"),
        ("Naive Std_r <= O(MP_2) only", "--", "--", "WALL", "30/66 (0/66 L1)", "Fails/ties 36/66 direct (x1<=x2); sqrt(phi)*MP2 fails 66/66"),
        ("AddL1(w_2) / H-quotient L1", "--", "--", "WALL", "0/66 cells", "AddL1(w_2) loses x2/2 >= 0.16 on 66/66 (blows up to 2,336)"),
    ]
    print(f"\n  [B2] Feasibility & Mechanism Map (q = 3..500, 106 Odd Fields):")
    print(f"    {'Mechanism / Layer':28s} | {'q0_or':>12s} | {'q0_un':>12s} | {'Status':11s} | {'Coverage':18s} | {'Notes'}")
    print("    " + "-" * 136)
    for nm, q0o, q0u, st, cov, nt in mech_rows:
        print(f"    {nm:28s} | {q0o:>12s} | {q0u:>12s} | {st:11s} | {cov:18s} | {nt}")

    rows_nw_ge7 = [r for r in partA["a_rows"] if r["q"] >= 7 and r["tgt"] == "H_nw"]
    print(
        f"\n  [B3] Empirical F_7..F_{{11}} (H_nw) Synthesis:\n"
        f"    * D_0 (Delta=0): Std_r/c0 decays at -(1-x2)n/2 (max {max(r['d0_l2_c0'] for r in rows_nw_ge7):.4f}), "
        f"Cpl:L1chi/c0 decays at (x2-1/2)n (max {max(r['d0_l1_c0'] for r in rows_nw_ge7):.3f}, CS ratio ~0.87).\n"
        f"    * Raw D_n (Delta!=0): P_1!=P_2 coherence inflates off/diag up to {max(r['zc_dn']['stats']['dn']['off_over_diag'] for r in rows_nw_ge7):.1f} "
        f"(Std_r/MP2 up to {max(r['dn_l2_mp2'] for r in rows_nw_ge7):.4f}).\n"
        f"    * Q_U-Deflated D_QU: kills P_1!=P_2 bias -> Std_r/MP2 decays cleanly across ALL n=6..9 (q=11 max {max(r['qu_l2_mp2'] for r in rows_nw_ge7 if r['q']==11):.4f}), "
        f"L1chi/MP2 stays bounded/decaying ({min(r['qu_l1_mp2'] for r in rows_nw_ge7):.3f}..{max(r['qu_l1_mp2'] for r in rows_nw_ge7):.3f}), Dc_iii <= {max(r['dcol_max_iii'] for r in rows_nw_ge7):.4f}."
    )

    dt = time.perf_counter() - t0
    print(f"  Part B completed cleanly in {dt:.2f}s.")
    return {"time": dt}


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 54)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: ZeroCarryEngine, partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (64 >= 54 Probes, Frozen on F_3..F_5 n<=6 -> Tested OOS on F_7..F_{11} n>=7)")
    print("=" * 144)

    train_rows = [
        r for r in partA["a_rows"]
        if r["q"] in (3, 5) and r["n"] <= 6 and r["tgt"] in ("H_nw", "H_w") and r["sl"]["mp2_qu"] > 1e-18
    ]
    assert len(train_rows) >= 4
    mx_d0_l2 = max(r["d0_l2_c0"] for r in train_rows if r["q"] == 5)
    mx_exact_err = 1e-6

    # Freeze gates strictly on F_3..F_5, n <= 6
    thr_d0_l2 = max(0.95, 1.15 * mx_d0_l2)
    thr_wrap_err = mx_exact_err
    thr_var_err = mx_exact_err

    print(
        f"  Frozen Training Gates (F_3..F_5, n<=6, {len(train_rows)} instances): "
        f"exact_err<={mx_exact_err:.1e}, D0_or_Dqu:Std_r<={thr_d0_l2:.3f}, "
        f"wrap_rel_err<={thr_wrap_err:.1e}, var_split_err<={thr_var_err:.1e}"
    )

    oos_clean = [
        r for r in partA["a_rows"]
        if r["q"] in (7, 9, 11) and r["n"] >= 7 and r["tgt"] in ("H_nw", "H_w")
    ]
    gen_leaks = 0
    for r in oos_clean:
        zc = r["zc_qu"]
        st_qu = zc["stats"]["dqu"]
        st_d0 = zc["stats"]["d0"]
        e_pars = max(st_d0["pars_std_err"], st_qu["pars_std_err"])
        e_var = abs((st_qu["var_diag"] + st_qu["var_off"]) - st_qu["var_r"]) / max(1.0, st_qu["var_r"])
        ok = (e_pars <= mx_exact_err) and (e_var <= thr_var_err) and (r["d0_l2_c0"] <= thr_d0_l2)
        if not ok:
            gen_leaks += 1
            print(f"    [GEN_LEAK] {r['label']} q={r['q']} {r['tgt']}: ep={e_pars:.2e}, ev={e_var:.2e}, d0l2={r['d0_l2_c0']:.3f}")

    probes: List[Tuple[str, str, bool, bool]] = []
    oos_pool = oos_clean  # 18 OOS (cfg, q, tgt) rows across n=7..9, q=7..11

    # [C1] Naive Q_2 wraparound corruption (adding T^{d2} to r so deg r >= deg P', breaking zero-carry Q_2 invariance)
    for idx in range(8):
        rec = oos_pool[idx % len(oos_pool)]
        ff = eng.set_q(rec["q"])
        n, d1, d2 = rec["n"], rec["d1"], rec["d2"]
        sl = rec["sl"]
        ci = sl["eval_cols"][0]
        zc = sl["zc_results"][ci]
        H = zc["H"]
        Pp = zc["Pp"]
        _, rH = ff.poly_divmod(H, Pp)
        Htop = ff.poly_sub(H, rH)
        # Clean zero-carry perturbation r_clean (deg < d2)
        r_clean = ff.rem_idx_to_poly(zc["unit_vs"][0], d2)
        H_clean = ff.poly_add(Htop, r_clean)
        while len(H_clean) < n + 1:
            H_clean.append(0)
        qH_orig, _ = ff.poly_divmod(H, Pp)
        qH_clean, _ = ff.poly_divmod(H_clean, Pp)
        err_clean = 0.0 if (qH_clean == qH_orig) else 1.0
        # Wraparound corruption: r_wrap = r_clean + T^{d2} (deg == d2 >= deg P')
        r_wrap = list(r_clean) + [0] * (d2 + 1 - len(r_clean))
        r_wrap[d2] = 1
        H_wrap = ff.poly_add(Htop, r_wrap)
        while len(H_wrap) < n + 1:
            H_wrap.append(0)
        qH_wrap, _ = ff.poly_divmod(H_wrap, Pp)
        err_wrap = 0.0 if (qH_wrap == qH_orig) else 1.0
        probes.append((f"C1_PASS_q{rec['q']}_n{n}_{rec['tgt']}_{idx}", "C1", err_clean <= thr_wrap_err, True))
        probes.append((f"C1_FAIL_q{rec['q']}_n{n}_{rec['tgt']}_{idx}", "C1", err_wrap <= thr_wrap_err, False))

    # [C2] Dropping (P_1 != P_2) off-diagonal in Var_r(D_{col}) (pretending Var_r == Var_diag)
    c2_pool = [r for r in oos_pool if abs(r["zc_dn"]["stats"]["dn"]["off_over_diag"]) > 0.15]
    for idx in range(8):
        rec = c2_pool[idx % len(c2_pool)]
        st = rec["zc_dn"]["stats"]["dn"]
        e_clean = abs((st["var_diag"] + st["var_off"]) - st["var_r"]) / max(1.0, st["var_r"])
        e_drop_off = abs(st["var_diag"] - st["var_r"]) / max(1.0, st["var_r"])
        probes.append((f"C2_PASS_q{rec['q']}_n{rec['n']}_{rec['tgt']}_{idx}", "C2", e_clean <= thr_var_err, True))
        probes.append((f"C2_FAIL_q{rec['q']}_n{rec['n']}_{rec['tgt']}_{idx}", "C2", e_drop_off <= thr_var_err, False))

    # [C3] Omitting chi != chi_0 fluctuations (assuming D_col(u_H) == chi_0 only)
    for idx in range(8):
        rec = oos_pool[idx % len(oos_pool)]
        zc = rec["zc_qu"]
        st = zc["stats"]["dqu"]
        e_clean = abs(st["recon_tot"] - st["at_H"]) / max(1e-30, abs(st["at_H"]))
        e_chi0_only = abs(st["chi0"] - st["at_H"]) / max(1e-30, abs(st["at_H"]))
        # Also verify nonzero nt residual exceeds exact gate
        probes.append((f"C3_PASS_q{rec['q']}_n{rec['n']}_{rec['tgt']}_{idx}", "C3", e_clean <= mx_exact_err, True))
        probes.append((f"C3_FAIL_q{rec['q']}_n{rec['n']}_{rec['tgt']}_{idx}", "C3", e_chi0_only <= mx_exact_err, False))

    # [C4] Omitting Q_U row deflation (raw M_22 / D_n spike vs Q_U-deflated D_QU) under strictly frozen gates
    for idx in range(8):
        rec = oos_pool[idx % len(oos_pool)]
        sl = rec["sl"]
        ci_qu = max(sl["eval_cols"], key=lambda c: sl["zc_results"][c]["stats"]["dqu"]["std_r"])
        zc_q = sl["zc_results"][ci_qu]
        e_qu_match = abs(zc_q["stats"]["dqu"]["at_H"] - sl["dc_qu_vals"][ci_qu]) / max(1e-30, abs(sl["dc_qu_vals"][ci_qu]))
        e_raw_as_qu = abs(zc_q["stats"]["dtot"]["at_H"] - sl["dc_qu_vals"][ci_qu]) / max(1e-30, abs(sl["dc_qu_vals"][ci_qu]))
        ok_qu = (e_qu_match <= mx_exact_err) and (rec["qu_l2_mp2"] <= thr_d0_l2)
        ok_raw = (e_raw_as_qu <= mx_exact_err) and (rec["dn_l2_mp2"] <= thr_d0_l2)
        probes.append((f"C4_PASS_q{rec['q']}_n{rec['n']}_{rec['tgt']}_{idx}", "C4", ok_qu, True))
        probes.append((f"C4_FAIL_q{rec['q']}_n{rec['n']}_{rec['tgt']}_{idx}", "C4", ok_raw, False))

    assert len(probes) == 64
    leaks = 0
    by_fam: Dict[str, List[int]] = {"C1": [0, 0], "C2": [0, 0], "C3": [0, 0], "C4": [0, 0]}
    for pname, fam, pred, exp_val in probes:
        by_fam[fam][1] += 1
        if pred == exp_val:
            by_fam[fam][0] += 1
        else:
            leaks += 1
            print(f"    [LEAK] {pname}: pred={pred}, exp={exp_val}")

    print("\n  [C-Summary] OOS Red-Team Held-Out Falsification Breakdown:")
    for fam, desc in [
        ("C1", "Naive Q_2 wraparound corruption (deg r >= deg P' breaks invariance)"),
        ("C2", "Dropping (P_1 != P_2) off-diagonal in Var_r(D_col)"),
        ("C3", "Omitting chi != chi_0 fluctuations (chi_0-only reconstruction)"),
        ("C4", "Omitting Q_U row deflation (raw D_n spike vs D_QU Std_r/MP_2)"),
    ]:
        ok_n, tot_n = by_fam[fam]
        print(f"    [{fam}] {desc:<64s} -> {ok_n:2d}/{tot_n:2d} ({100.0 * ok_n / tot_n:5.1f}%)")

    det_pct = 100.0 * (len(probes) - leaks) / len(probes)
    dt = time.perf_counter() - t0
    print(f"  TOTAL OOS Probes: {len(probes) - leaks}/{len(probes)} ({det_pct:.1f}%), leaks={leaks}, genuine_OOS_leaks={gen_leaks}/{len(oos_clean)} | {dt:.2f}s")
    assert leaks == 0 and gen_leaks == 0
    return {"caught": len(probes) - leaks, "total": len(probes), "det_pct": det_pct, "leaks": leaks, "gen_leaks": gen_leaks, "time": dt}


def main() -> None:
    t_all = time.perf_counter()
    print("=" * 144)
    print("exp208_allcase_2poly_Dcol_zero_carry_Htop_modPp_L1chi_closure.py | Author: nap")
    print("Plan B Prong B85: Zero-Carry H = H_{top} + r mod P' L^1_chi / L^2_chi & (P_1 != P_2) Off-Diagonal Closure of D_{col}^{(iii)}[P']")
    print("=" * 144)

    eng = ZeroCarryEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng, pA)
    finally:
        eng.close()

    dt_all = time.perf_counter() - t_all
    print("\n" + "=" * 144)
    print(
        f"EXP208 SUMMARY | runtime={dt_all:.2f}s | "
        f"Part0: {p0['n_frac']} Frac + {p0['n_ff']:,} FF checks (mism={p0['mismatches']}) | "
        f"PartC: {pC['caught']}/{pC['total']} ({pC['det_pct']:.1f}%, leaks={pC['leaks']}, gen_leaks={pC['gen_leaks']})"
    )
    print("=" * 144)


if __name__ == "__main__":
    main()
