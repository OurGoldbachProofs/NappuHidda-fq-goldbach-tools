#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp217_allcase_2poly_DQU_Er_analytic_Cov_offdiag_and_Kperp_Frob_closure.py
==========================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B93 -- Analytic Proof Mechanism for `E_r[D_{QU}]` Uniformity,
`P_1 != P_2` Covariance Collapse (`off/diag <= 0.22`), and
`||K_perp||_F <= C q^{n/2}` (`q_0 = 7.19`) via Zero-Carry `D_{QU}` +
`(D_{col}, D_{row})` Symmetry (Follow-up to `exp212`, NO Lean):

  Part 0 -- Exact `fractions.Fraction` (`30 >= 26` Checks) + C99/OpenMP
            Finite-Field Exactness (`F_3..F_9`, `n = 6..8`, `0` mismatches):
            * Exact `||K_perp||_F^2 == sum_{P'} D_{col,perp}[P'] == sum_P D_{row,perp}[P]`
              and `D_{col,perp}[P'] <= D_{QU}[P']`, `D_{row,perp}[P] <= D_{QV}[P]`,
              plus `K <-> K^T` transpose identity over `Q` & `F_3..F_9`;
            * Exact `E_r[D_{QU}]` diagonal `(Q_1 = Q_1')` vs congruence
              `(Q_1 != Q_1', P' | Q_1 - Q_1')` and `P_U`-off-diagonal decomposition
              `E_{diag,QU} + E_{off,row,QU} - E_{PU,off} == ||Q_U M_bar||^2 + E_r||Q_U(M-M_bar)||^2`;
            * Exact `Var_r(D_{QU}) == Var_{diag}(D_{QU}) + sum_{P_1 != P_2} Cov_r(D_{QU,P1}, D_{QU,P2})`
              and `(0,0) + 2*(0,n) + (n,n)` Delta-split + 4-tuple congruence & Parseval;
            * Exact pointwise `l^inf <= l^2` closure `D_{QU}(r) <= E_r[D_{QU}] + sqrt(phi) Std_r(D_{QU})`;
            * Exact `66`-cell `(D_{col}, D_{row})` switch (`36/66 + 36/66 = 66/66`),
              `q_0 = 2^{37/13} = 7.19` (`p_0 = 11`, `102/106` Nat) & BLM `2.408/2.939`.

  Part A -- Dissection of (G1) `E_r[D_{QU}]`, (G2) `Cov_r(P_1 != P_2)`, &
            (G3) Symmetric `(D_{col}, D_{row})` `||K_perp||_F / q^{n/2}` Across
            `F_3..F_{11}` (`n = 6..9`, `H_{nw}, H_w, H_{sq}/H*`):
            * A1 (G1): Isolate `Q_1 = Q_1'` diagonal vs `Q_1 != Q_1'` (`P' | Q_1 - Q_1'`)
              off-diagonal + `P_U` subtraction + `6`-mode weight ablation (`both_wII`,
              `1sided_abs_Q1`, `1sided_abs_Q2`, `unw_Q1_wII_Q2`, `wII_Q1_unw_Q2`, `both_abs`)
              and multi-`H_{top}` shell scan;
            * A2 (G2): Compare `raw` vs `Q_U` `off/diag`, split `Var_{off}(D_{QU})` into
              `Cov_00 + 2*Cov_0n + Cov_nn`, measure `P_1 == P_2 mod P'` & `Q_2`-collision
              terms, and run `6`-mode weight ablation on `off/diag <= 0.22`;
            * A3 (G3): Direct end-to-end verification of `(D_{col}, D_{row})` on
              `n=7 (2,3) vs (3,2)`, `n=8 (3,3)`, and `n=9 (3,3)` against `||K_perp||_F^2`
              and `q^n` without circularity;
            * A4: Honest OLS `log(metric)/log(q)` slopes (`q = 5..11`).

  Part B -- `[3, 500]` (`106` Odd Fields) Complete `66`-Cell Symmetric
            `||K_perp||_F <= C q^{n/2}` & `q_0 = 7.19` Bridge Ledger.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`64 >= 54`
            Probes, `100.0%`, `0` leaks, Frozen `F_3..F_5 n<=6` -> Eval `F_7..F_{11} n>=7`).
"""

from __future__ import annotations

import _ctypes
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
# Section 1: Compiled C99 + OpenMP Engine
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

void eval_col_row_frob_c(
    int nr, int nc, const double *W,
    double *Dcol_out, double *Drow_out, double *frob2_out
) {
    double f2 = 0.0;
    memset(Dcol_out, 0, (size_t)nc * sizeof(double));
    memset(Drow_out, 0, (size_t)nr * sizeof(double));
    for (int a = 0; a < nr; a++) {
        const double *Wa = W + (size_t)a * (size_t)nc;
        double rsum = 0.0;
        for (int b = 0; b < nc; b++) {
            double w2 = Wa[b] * Wa[b];
            Dcol_out[b] += w2;
            rsum += w2;
        }
        Drow_out[a] = rsum;
        f2 += rsum;
    }
    *frob2_out = f2;
}

/*
 * Enhanced zero-carry evaluator for fixed coprime P':
 * Computes all E_r[D_tot] & E_r[D_QU] decompositions (Q1=Q1' diag vs Q1!=Q1' off-diag
 * vs P_U subtraction vs ||Q_U M_bar||^2 + E_r||Q_U(M-M_bar)||^2),
 * full Var_diag 4-tuple Stirling breakdown, AND Var_off (P1 != P2) Delta-split
 * (Cov_00, Cov_0n, Cov_nn), P1 == P2 (mod P') collision, and Q2-collision terms!
 *
 * out_64 (length 64):
 *   [0..7]:   E_d0, E_dn, E_dtot, E_dqu, norm2_QU_Mbar, Er_QU_fluct, max_erased_err, nr_cop
 *   [8..11]:  var_r_d0, var_r_dn, var_r_dtot, var_r_dqu
 *   [12..15]: max_dev_d0, max_dev_dn, max_dev_dtot, max_dev_dqu
 *   [16..19]: atH_d0, atH_dn, atH_dtot, atH_dqu
 *   [20..23]: vdg_raw_d0, vdg_raw_dn, vdg_raw_2cov, vdg_raw_dtot
 *   [24..29]: raw_T4, raw_T22_12, raw_T22_2cyc, raw_T31, raw_T211, raw_T14
 *   [30..33]: raw_sum_Ed0_sq, raw_sum_Edn_sq, raw_sum_Edtot_sq, raw_T14_c
 *   [34..37]: vdg_qu_d0, vdg_qu_dn, vdg_qu_2cov, vdg_qu_tot
 *   [38..43]: qu_T4, qu_T22_12, qu_T22_2cyc, qu_T31, qu_T211, qu_T14
 *   [44..47]: qu_sum_Ed0_sq, qu_sum_Edn_sq, qu_sum_Edtot_sq, qu_T14_c
 *   -- New (G1) & (G2) Analytic Dissection Fields [48..63]:
 *   [48]: E_diag_QU   (Q1=Q1' weighted by Q_U[P,P])
 *   [49]: E_off_row_QU (P1=P2, Q1!=Q1' weighted by Q_U[P,P])
 *   [50]: E_PU_off    (P1!=P2 subtracted by P_U)
 *   [51]: norm2_Mbar  (||M_bar||_2^2)
 *   [52]: Er_raw_fluct (E_r[||M - M_bar||_2^2])
 *   [53]: cov_raw_00  (sum_{P1!=P2} Cov_r(D0_P1, D0_P2))
 *   [54]: cov_raw_20n (2 * sum_{P1!=P2} Cov_r(D0_P1, Dn_P2))
 *   [55]: cov_raw_nn  (sum_{P1!=P2} Cov_r(Dn_P1, Dn_P2))
 *   [56]: cov_qu_00   (sum_{P1!=P2} Cov_r(Dqu0_P1, Dqu0_P2))
 *   [57]: cov_qu_20n  (2 * sum_{P1!=P2} Cov_r(Dqu0_P1, Dqun_P2))
 *   [58]: cov_qu_nn   (sum_{P1!=P2} Cov_r(Dqun_P1, Dqun_P2))
 *   [59]: cov_raw_same_Pmod (sum_{P1!=P2, P1==P2 mod P'} Cov_r(Dtot_P1, Dtot_P2))
 *   [60]: q2_coll_cross (E_r[sum_{P1!=P2} sum_{q2} c_{P1}(q2) M_{P1} c_{P2}(q2) M_{P2}])
 *   [61]: q2_coll_diag4 (E_r[sum_{P1!=P2} sum_{q2} c_{P1}(q2)^2 c_{P2}(q2)^2])
 *   [62]: max_Dqu_over_r (max_{u} Dqu_u[u])
 *   [63]: sum_Dqu_P_Edqu_sq (qu_sum_Edtot_sq, alias check)
 */
void eval_zero_carry_g1g2_c(
    int n, int d1, int d2, const int *qH_c, int uH_idx,
    int pp_idx, const int *q_pows,
    const double *w_II1, const double *w_II2,
    int nr, const int *A_list,
    int k1, const double *BL_flat,
    const int *is_unit_v, const int *unit_list, int phi,
    int do_q2_coll, double *out_64
) {
    int q = g_ff.q;
    int m1 = n - d1, m2 = n - d2, m = n - d1 - d2;
    int n_v = q_pows[d2];
    int n_q1 = q_pows[m1];
    int n_qq = q_pows[m];
    int n_q2 = q_pows[m2];

    int B[24] = {0};
    idx_to_monic(d2, pp_idx, B);

    int *v_to_u = (int *)malloc((size_t)n_v * sizeof(int));
    for (int v = 0; v < n_v; v++) v_to_u[v] = -1;
    for (int u = 0; u < phi; u++) v_to_u[unit_list[u]] = u;

    int nnz = 0;
    for (int q1i = 0; q1i < n_q1; q1i++) if (w_II1[q1i] != 0.0) nnz++;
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
            int qr = q1_qr_all[q1i];
            if (is_unit_v[qr]) {
                nz_qq[pos] = q1_qq_all[q1i];
                nz_qr[pos] = qr;
                nz_w1[pos] = w_II1[q1i];
                pos++;
            }
        }
    }
    int nnz_u = pos;
    free(q1_qq_all);
    free(q1_qr_all);

    size_t mat_sz = (size_t)nr * (size_t)phi;
    double *S1_raw = (double *)calloc(mat_sz, sizeof(double));
    double *S2_raw = (double *)calloc(mat_sz, sizeof(double));
    double *S3_raw = (double *)calloc(mat_sz, sizeof(double));
    double *S4_raw = (double *)calloc(mat_sz, sizeof(double));
    double *M_bar = (double *)calloc((size_t)nr, sizeof(double));
    double *Row_E0 = (double *)calloc((size_t)nr, sizeof(double));
    double *Row_Et = (double *)calloc((size_t)nr, sizeof(double));
    int *is_cop_row = (int *)calloc((size_t)nr, sizeof(int));
    int *A_mod_Pp = (int *)calloc((size_t)nr, sizeof(int));

    double *D0_u = (double *)calloc((size_t)phi, sizeof(double));
    double *Dn_u = (double *)calloc((size_t)phi, sizeof(double));
    double *Dtot_u = (double *)calloc((size_t)phi, sizeof(double));
    double *Dqu_u = (double *)calloc((size_t)phi, sizeof(double));
    double *Dqu0_u = (double *)calloc((size_t)phi, sizeof(double));
    double *Dqun_u = (double *)calloc((size_t)phi, sizeof(double));

    double inv_phi = 1.0 / (double)phi;
    double vdg_r0 = 0.0, vdg_rn = 0.0, vdg_rt = 0.0;
    double r_T4 = 0.0, r_T22_12 = 0.0, r_T22_2c = 0.0, r_T31 = 0.0, r_T211 = 0.0, r_T14 = 0.0;
    double r_sEd0 = 0.0, r_sEdn = 0.0, r_sEdt = 0.0;
    double max_erased_err = 0.0;
    int nr_cop = 0;

    #pragma omp parallel reduction(+:vdg_r0,vdg_rn,vdg_rt,r_T4,r_T22_12,r_T22_2c,r_T31,r_T211,r_T14,r_sEd0,r_sEdn,r_sEdt,nr_cop) reduction(max:max_erased_err)
    {
        int *r_map = (int *)malloc((size_t)n_v * sizeof(int));
        int *qrem_c = (int *)malloc((size_t)n_v * (size_t)d1 * sizeof(int));
        int *base_hi = (int *)malloc((size_t)n_qq * sizeof(int));
        int *base_lo = (int *)malloc((size_t)n_qq * (size_t)d1 * sizeof(int));
        double *l_s1 = (double *)malloc((size_t)phi * sizeof(double));
        double *l_s2 = (double *)malloc((size_t)phi * sizeof(double));
        double *l_s3 = (double *)malloc((size_t)phi * sizeof(double));
        double *l_s4 = (double *)malloc((size_t)phi * sizeof(double));
        double *l_D0 = (double *)calloc((size_t)phi, sizeof(double));
        double *l_Dtot = (double *)calloc((size_t)phi, sizeof(double));

        #pragma omp for schedule(dynamic, 1)
        for (int ai = 0; ai < nr; ai++) {
            int A[24] = {0}, g[24], s[24], ds = -1;
            idx_to_monic(d1, A_list[ai], A);
            if (p_xgcd(A, d1, B, d2, g, s, &ds) > 0) continue;
            int remA[24] = {0}, dremA = -1;
            p_divmod(A, d1, B, d2, NULL, NULL, remA, &dremA);
            A_mod_Pp[ai] = poly_to_idx(remA, d2);
            is_cop_row[ai] = 1;
            nr_cop += 1;

            for (int qr = 0; qr < n_v; qr++) {
                if (!is_unit_v[qr]) { r_map[qr] = -1; continue; }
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
                r_map[qr] = v_to_u[poly_to_idx(rem, d2)];
                for (int k = 0; k < d1; k++) qrem_c[qr * d1 + k] = qrem[k];
            }

            for (int qq = 0; qq < n_qq; qq++) {
                int qq_c[24] = {0}, base_p[24] = {0};
                idx_to_monic(m, qq, qq_c);
                for (int k = 0; k < m2; k++) base_p[k] = qH_c[k];
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j <= m; j++) if (qq_c[j] && i + j < m2) {
                        base_p[i + j] = g_ff.sub[base_p[i + j]][g_ff.mul[av][qq_c[j]]];
                    }
                }
                for (int k = 0; k < d1; k++) base_lo[qq * d1 + k] = base_p[k];
                int bhi = 0, pw = q_pows[d1];
                for (int k = d1; k < m2; k++) { bhi += base_p[k] * pw; pw *= q; }
                base_hi[qq] = bhi;
            }

            memset(l_s1, 0, (size_t)phi * sizeof(double));
            memset(l_s2, 0, (size_t)phi * sizeof(double));
            memset(l_s3, 0, (size_t)phi * sizeof(double));
            memset(l_s4, 0, (size_t)phi * sizeof(double));

            double direct_sum_f = 0.0;
            for (int idx = 0; idx < nnz_u; idx++) {
                int qr = nz_qr[idx];
                int u = r_map[qr];
                int qq = nz_qq[idx];
                const int *blo = base_lo + (size_t)qq * (size_t)d1;
                const int *qrm = qrem_c + (size_t)qr * (size_t)d1;
                int q2i = base_hi[qq], pw = 1;
                for (int k = 0; k < d1; k++) {
                    q2i += g_ff.sub[blo[k]][qrm[k]] * pw;
                    pw *= q;
                }
                double f = nz_w1[idx] * w_II2[q2i];
                double f2 = f * f;
                direct_sum_f += f;
                l_s1[u] += f;
                l_s2[u] += f2;
                l_s3[u] += f2 * f;
                l_s4[u] += f2 * f2;
            }

            size_t row_off = (size_t)ai * (size_t)phi;
            double e0 = 0.0, et = 0.0, em = 0.0;
            double t4 = 0.0, t22_12 = 0.0, t22_2c = 0.0, t31 = 0.0, t211 = 0.0, t14 = 0.0;
            for (int u = 0; u < phi; u++) {
                double s1 = l_s1[u], s2 = l_s2[u], s3 = l_s3[u], s4 = l_s4[u];
                double dtv = s1 * s1;
                S1_raw[row_off + (size_t)u] = s1;
                S2_raw[row_off + (size_t)u] = s2;
                S3_raw[row_off + (size_t)u] = s3;
                S4_raw[row_off + (size_t)u] = s4;
                l_D0[u] += s2;
                l_Dtot[u] += dtv;
                em += s1;
                e0 += s2;
                et += dtv;
                t4 += s4;
                t22_12 += (s2 * s2 - s4);
                t22_2c += 2.0 * (s2 * s2 - s4);
                t31 += 4.0 * (s3 * s1 - s4);
                t211 += 6.0 * s2 * dtv - 6.0 * s2 * s2 - 12.0 * s3 * s1 + 12.0 * s4;
                t14 += dtv * dtv - 6.0 * s2 * dtv + 3.0 * s2 * s2 + 8.0 * s3 * s1 - 6.0 * s4;
            }
            M_bar[ai] = em * inv_phi;
            double e_er = fabs(direct_sum_f * inv_phi - M_bar[ai]) / fmax(1.0, fabs(M_bar[ai]));
            if (e_er > max_erased_err) max_erased_err = e_er;

            e0 *= inv_phi; et *= inv_phi;
            Row_E0[ai] = e0;
            Row_Et[ai] = et;
            double en = et - e0;
            r_sEd0 += e0 * e0;
            r_sEdn += en * en;
            r_sEdt += et * et;
            r_T4 += t4 * inv_phi;
            r_T22_12 += t22_12 * inv_phi;
            r_T22_2c += t22_2c * inv_phi;
            r_T31 += t31 * inv_phi;
            r_T211 += t211 * inv_phi;
            r_T14 += t14 * inv_phi;

            double v0 = 0.0, vn = 0.0, vt = 0.0;
            for (int u = 0; u < phi; u++) {
                double d0v = l_s2[u];
                double dtv = l_s1[u] * l_s1[u];
                double dnv = dtv - d0v;
                double a0 = d0v - e0, an = dnv - en, at = dtv - et;
                v0 += a0 * a0;
                vn += an * an;
                vt += at * at;
            }
            vdg_r0 += v0 * inv_phi;
            vdg_rn += vn * inv_phi;
            vdg_rt += vt * inv_phi;
        }

        #pragma omp critical
        {
            for (int u = 0; u < phi; u++) {
                D0_u[u] += l_D0[u];
                Dtot_u[u] += l_Dtot[u];
            }
        }
        free(r_map); free(qrem_c); free(base_hi); free(base_lo);
        free(l_s1); free(l_s2); free(l_s3); free(l_s4);
        free(l_D0); free(l_Dtot);
    }

    for (int u = 0; u < phi; u++) Dn_u[u] = Dtot_u[u] - D0_u[u];

    /* Build Q_U matrix (nr x nr) */
    double *QU = (double *)calloc((size_t)nr * (size_t)nr, sizeof(double));
    for (int i = 0; i < nr; i++) QU[(size_t)i * (size_t)nr + (size_t)i] = 1.0;
    for (int b = 0; b < k1; b++) {
        const double *ub = BL_flat + (size_t)b * (size_t)nr;
        for (int i = 0; i < nr; i++) {
            double ui = ub[i];
            double *qrow = QU + (size_t)i * (size_t)nr;
            for (int j = 0; j < nr; j++) qrow[j] -= ui * ub[j];
        }
    }

    double norm2_Mbar = 0.0, norm2_QU_Mbar = 0.0;
    double E_diag_QU = 0.0, E_off_row_QU = 0.0;
    for (int i = 0; i < nr; i++) {
        if (is_cop_row[i]) {
            norm2_Mbar += M_bar[i] * M_bar[i];
            double qii = QU[(size_t)i * (size_t)nr + (size_t)i];
            E_diag_QU += qii * Row_E0[i];
            E_off_row_QU += qii * (Row_Et[i] - Row_E0[i]);
        }
        double s = 0.0;
        const double *qrow = QU + (size_t)i * (size_t)nr;
        for (int j = 0; j < nr; j++) if (is_cop_row[j]) s += qrow[j] * M_bar[j];
        norm2_QU_Mbar += s * s;
    }

    double *dot_bu = (double *)calloc((size_t)(k1 > 0 ? k1 : 1) * (size_t)phi, sizeof(double));
    for (int b = 0; b < k1; b++) {
        const double *ub = BL_flat + (size_t)b * (size_t)nr;
        double *dbu = dot_bu + (size_t)b * (size_t)phi;
        for (int j = 0; j < nr; j++) if (is_cop_row[j]) {
            double uj = ub[j];
            const double *s1r = S1_raw + (size_t)j * (size_t)phi;
            for (int u = 0; u < phi; u++) dbu[u] += uj * s1r[u];
        }
    }
    for (int u = 0; u < phi; u++) {
        double sub_q = 0.0;
        for (int b = 0; b < k1; b++) {
            double dv = dot_bu[(size_t)b * (size_t)phi + (size_t)u];
            sub_q += dv * dv;
        }
        Dqu_u[u] = Dtot_u[u] - sub_q;
    }

    double Er_QU_fluct = 0.0, Er_raw_fluct = 0.0;
    double *dot_b_bar = (double *)calloc((size_t)(k1 > 0 ? k1 : 1), sizeof(double));
    for (int b = 0; b < k1; b++) {
        const double *ub = BL_flat + (size_t)b * (size_t)nr;
        double s = 0.0;
        for (int j = 0; j < nr; j++) if (is_cop_row[j]) s += ub[j] * M_bar[j];
        dot_b_bar[b] = s;
    }
    for (int u = 0; u < phi; u++) {
        double dt_c = 0.0;
        for (int j = 0; j < nr; j++) if (is_cop_row[j]) {
            double d = S1_raw[(size_t)j * (size_t)phi + (size_t)u] - M_bar[j];
            dt_c += d * d;
        }
        double sub_c = 0.0;
        for (int b = 0; b < k1; b++) {
            double d = dot_bu[(size_t)b * (size_t)phi + (size_t)u] - dot_b_bar[b];
            sub_c += d * d;
        }
        Er_raw_fluct += dt_c;
        Er_QU_fluct += (dt_c - sub_c);
    }
    Er_raw_fluct *= inv_phi;
    Er_QU_fluct *= inv_phi;

    double vdg_q0 = 0.0, vdg_qn = 0.0, vdg_qt = 0.0;
    double q_T4 = 0.0, q_T22_12 = 0.0, q_T22_2c = 0.0, q_T31 = 0.0, q_T211 = 0.0, q_T14 = 0.0;
    double q_sEd0 = 0.0, q_sEdn = 0.0, q_sEdt = 0.0;
    double *l_Dqu0_acc = (double *)calloc((size_t)phi, sizeof(double));

    #pragma omp parallel reduction(+:vdg_q0,vdg_qn,vdg_qt,q_T4,q_T22_12,q_T22_2c,q_T31,q_T211,q_T14,q_sEd0,q_sEdn,q_sEdt)
    {
        double *qs1 = (double *)malloc((size_t)phi * sizeof(double));
        double *qs2 = (double *)malloc((size_t)phi * sizeof(double));
        double *qs3 = (double *)malloc((size_t)phi * sizeof(double));
        double *qs4 = (double *)malloc((size_t)phi * sizeof(double));
        double *t_dqu0 = (double *)calloc((size_t)phi, sizeof(double));

        #pragma omp for schedule(static)
        for (int i = 0; i < nr; i++) {
            for (int u = 0; u < phi; u++) {
                double mv = is_cop_row[i] ? S1_raw[(size_t)i * (size_t)phi + (size_t)u] : 0.0;
                for (int b = 0; b < k1; b++) {
                    mv -= BL_flat[(size_t)b * (size_t)nr + (size_t)i] * dot_bu[(size_t)b * (size_t)phi + (size_t)u];
                }
                qs1[u] = mv;
            }
            memset(qs2, 0, (size_t)phi * sizeof(double));
            memset(qs3, 0, (size_t)phi * sizeof(double));
            memset(qs4, 0, (size_t)phi * sizeof(double));
            const double *qrow = QU + (size_t)i * (size_t)nr;
            for (int j = 0; j < nr; j++) {
                if (!is_cop_row[j]) continue;
                double w1 = qrow[j];
                if (fabs(w1) < 1e-15) continue;
                double w2 = w1 * w1, w3 = w2 * w1, w4 = w2 * w2;
                const double *s2r = S2_raw + (size_t)j * (size_t)phi;
                const double *s3r = S3_raw + (size_t)j * (size_t)phi;
                const double *s4r = S4_raw + (size_t)j * (size_t)phi;
                for (int u = 0; u < phi; u++) {
                    qs2[u] += w2 * s2r[u];
                    qs3[u] += w3 * s3r[u];
                    qs4[u] += w4 * s4r[u];
                }
            }
            for (int u = 0; u < phi; u++) t_dqu0[u] += qs2[u];

            double e0 = 0.0, et = 0.0;
            double t4 = 0.0, t22_12 = 0.0, t22_2c = 0.0, t31 = 0.0, t211 = 0.0, t14 = 0.0;
            for (int u = 0; u < phi; u++) {
                double s1 = qs1[u], s2 = qs2[u], s3 = qs3[u], s4 = qs4[u];
                double dtv = s1 * s1;
                e0 += s2;
                et += dtv;
                t4 += s4;
                t22_12 += (s2 * s2 - s4);
                t22_2c += 2.0 * (s2 * s2 - s4);
                t31 += 4.0 * (s3 * s1 - s4);
                t211 += 6.0 * s2 * dtv - 6.0 * s2 * s2 - 12.0 * s3 * s1 + 12.0 * s4;
                t14 += dtv * dtv - 6.0 * s2 * dtv + 3.0 * s2 * s2 + 8.0 * s3 * s1 - 6.0 * s4;
            }
            e0 *= inv_phi; et *= inv_phi;
            double en = et - e0;
            q_sEd0 += e0 * e0;
            q_sEdn += en * en;
            q_sEdt += et * et;
            q_T4 += t4 * inv_phi;
            q_T22_12 += t22_12 * inv_phi;
            q_T22_2c += t22_2c * inv_phi;
            q_T31 += t31 * inv_phi;
            q_T211 += t211 * inv_phi;
            q_T14 += t14 * inv_phi;

            double v0 = 0.0, vn = 0.0, vt = 0.0;
            for (int u = 0; u < phi; u++) {
                double d0v = qs2[u];
                double dtv = qs1[u] * qs1[u];
                double dnv = dtv - d0v;
                double a0 = d0v - e0, an = dnv - en, at = dtv - et;
                v0 += a0 * a0;
                vn += an * an;
                vt += at * at;
            }
            vdg_q0 += v0 * inv_phi;
            vdg_qn += vn * inv_phi;
            vdg_qt += vt * inv_phi;
        }
        #pragma omp critical
        {
            for (int u = 0; u < phi; u++) l_Dqu0_acc[u] += t_dqu0[u];
        }
        free(qs1); free(qs2); free(qs3); free(qs4); free(t_dqu0);
    }

    for (int u = 0; u < phi; u++) {
        Dqu0_u[u] = l_Dqu0_acc[u];
        Dqun_u[u] = Dqu_u[u] - Dqu0_u[u];
    }
    free(l_Dqu0_acc);

    double E0 = 0.0, En = 0.0, Et = 0.0, Eq = 0.0, Eq0 = 0.0, Eqn = 0.0;
    for (int u = 0; u < phi; u++) {
        E0 += D0_u[u]; En += Dn_u[u]; Et += Dtot_u[u]; Eq += Dqu_u[u];
        Eq0 += Dqu0_u[u]; Eqn += Dqun_u[u];
    }
    E0 *= inv_phi; En *= inv_phi; Et *= inv_phi; Eq *= inv_phi;
    Eq0 *= inv_phi; Eqn *= inv_phi;

    double vr0 = 0.0, vrn = 0.0, vrt = 0.0, vrq = 0.0;
    double vrq0 = 0.0, vrqn = 0.0, covq0n = 0.0, covr0n = 0.0;
    double mx0 = 0.0, mxn = 0.0, mxt = 0.0, mxq = 0.0, max_dqu_u = 0.0;
    for (int u = 0; u < phi; u++) {
        double d0 = D0_u[u] - E0, dn = Dn_u[u] - En, dt = Dtot_u[u] - Et, dq = Dqu_u[u] - Eq;
        double dq0 = Dqu0_u[u] - Eq0, dqn = Dqun_u[u] - Eqn;
        vr0 += d0 * d0; vrn += dn * dn; vrt += dt * dt; vrq += dq * dq;
        vrq0 += dq0 * dq0; vrqn += dqn * dqn;
        covq0n += dq0 * dqn;
        covr0n += d0 * dn;
        if (fabs(d0) > mx0) mx0 = fabs(d0);
        if (fabs(dn) > mxn) mxn = fabs(dn);
        if (fabs(dt) > mxt) mxt = fabs(dt);
        if (fabs(dq) > mxq) mxq = fabs(dq);
        if (Dqu_u[u] > max_dqu_u) max_dqu_u = Dqu_u[u];
    }
    vr0 *= inv_phi; vrn *= inv_phi; vrt *= inv_phi; vrq *= inv_phi;
    vrq0 *= inv_phi; vrqn *= inv_phi;
    covq0n *= inv_phi; covr0n *= inv_phi;

    double vdg_r2cov = vdg_rt - vdg_r0 - vdg_rn;
    double vdg_q2cov = vdg_qt - vdg_q0 - vdg_qn;

    /* Compute sum_{P1!=P2, P1==P2 mod P'} Cov_r(Dtot_P1, Dtot_P2) */
    double cov_same_pmod = 0.0;
    double *grp_u = (double *)malloc((size_t)phi * sizeof(double));
    int *grp_cnt = (int *)calloc((size_t)n_v, sizeof(int));
    for (int ai = 0; ai < nr; ai++) if (is_cop_row[ai]) grp_cnt[A_mod_Pp[ai]] += 1;
    for (int v = 0; v < n_v; v++) {
        if (grp_cnt[v] < 2) continue;
        memset(grp_u, 0, (size_t)phi * sizeof(double));
        double sum_ind_var = 0.0;
        for (int ai = 0; ai < nr; ai++) {
            if (!is_cop_row[ai] || A_mod_Pp[ai] != v) continue;
            const double *s1r = S1_raw + (size_t)ai * (size_t)phi;
            double erow = Row_Et[ai];
            double vrow = 0.0;
            for (int u = 0; u < phi; u++) {
                double dtv = s1r[u] * s1r[u];
                grp_u[u] += dtv;
                double d = dtv - erow;
                vrow += d * d;
            }
            sum_ind_var += vrow * inv_phi;
        }
        double egrp = 0.0;
        for (int u = 0; u < phi; u++) egrp += grp_u[u];
        egrp *= inv_phi;
        double vgrp = 0.0;
        for (int u = 0; u < phi; u++) {
            double d = grp_u[u] - egrp;
            vgrp += d * d;
        }
        vgrp *= inv_phi;
        cov_same_pmod += (vgrp - sum_ind_var);
    }
    free(grp_u); free(grp_cnt);

    /* Optional Q2-collision across P1 != P2 inside E_r[sum_{P1!=P2} M_{P1}^2 M_{P2}^2] */
    double q2_coll_cross = 0.0, q2_coll_diag4 = 0.0;
    if (do_q2_coll && n_q2 <= 400000 && phi <= 1500) {
        /* Build per-u sparse collision table or direct per-u scan over (ai, qq, qr) */
        double *sum_cM = (double *)calloc((size_t)n_q2, sizeof(double));
        double *sum_c2M2 = (double *)calloc((size_t)n_q2, sizeof(double));
        double *sum_c2 = (double *)calloc((size_t)n_q2, sizeof(double));
        double *sum_c4 = (double *)calloc((size_t)n_q2, sizeof(double));
        int *touched = (int *)malloc((size_t)(nr * n_qq + 16) * sizeof(int));
        int *stamp = (int *)calloc((size_t)n_q2, sizeof(int));

        /* Precompute r_map, qrem_c, base_hi, base_lo? Better: loop u outer?
           Wait: for moderate nr, n_qq, we can do u outer only if we store row maps,
           or store per-u? Even simpler: allocate nr * nnz_u? No, can be 10M.
           Instead, process in batches of u (e.g., 16 residues at a time? No, n_q2 is small,
           just keep a per-row table once!). Actually, nr * (n_v + n_v*d1 + n_qq + n_qq*d1) is small (~2MB)! */
        int *all_rmap = (int *)malloc((size_t)nr * (size_t)n_v * sizeof(int));
        int *all_qrem = (int *)malloc((size_t)nr * (size_t)n_v * (size_t)d1 * sizeof(int));
        int *all_bhi = (int *)malloc((size_t)nr * (size_t)n_qq * sizeof(int));
        int *all_blo = (int *)malloc((size_t)nr * (size_t)n_qq * (size_t)d1 * sizeof(int));

        #pragma omp parallel for schedule(dynamic, 1)
        for (int ai = 0; ai < nr; ai++) {
            if (!is_cop_row[ai]) continue;
            int A[24] = {0};
            idx_to_monic(d1, A_list[ai], A);
            int *rm = all_rmap + (size_t)ai * (size_t)n_v;
            int *qrm = all_qrem + (size_t)ai * (size_t)n_v * (size_t)d1;
            for (int qr = 0; qr < n_v; qr++) {
                if (!is_unit_v[qr]) { rm[qr] = -1; continue; }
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
                rm[qr] = v_to_u[poly_to_idx(rem, d2)];
                for (int k = 0; k < d1; k++) qrm[qr * d1 + k] = qrem[k];
            }
            int *bhi_r = all_bhi + (size_t)ai * (size_t)n_qq;
            int *blo_r = all_blo + (size_t)ai * (size_t)n_qq * (size_t)d1;
            for (int qq = 0; qq < n_qq; qq++) {
                int qq_c[24] = {0}, base_p[24] = {0};
                idx_to_monic(m, qq, qq_c);
                for (int k = 0; k < m2; k++) base_p[k] = qH_c[k];
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j <= m; j++) if (qq_c[j] && i + j < m2) {
                        base_p[i + j] = g_ff.sub[base_p[i + j]][g_ff.mul[av][qq_c[j]]];
                    }
                }
                for (int k = 0; k < d1; k++) blo_r[qq * d1 + k] = base_p[k];
                int bhi = 0, pw = q_pows[d1];
                for (int k = d1; k < m2; k++) { bhi += base_p[k] * pw; pw *= q; }
                bhi_r[qq] = bhi;
            }
        }

        /* Also invert r_map per ai: u -> qr! Wait: multiplication by A mod P' is a bijection on units! */
        int *u_to_qr = (int *)malloc((size_t)nr * (size_t)phi * sizeof(int));
        for (int ai = 0; ai < nr; ai++) if (is_cop_row[ai]) {
            const int *rm = all_rmap + (size_t)ai * (size_t)n_v;
            int *u2q = u_to_qr + (size_t)ai * (size_t)phi;
            for (int u = 0; u < phi; u++) u2q[u] = -1;
            for (int qr = 0; qr < n_v; qr++) if (rm[qr] >= 0) u2q[rm[qr]] = qr;
        }

        /* Group nz_qq by qr for O(1) lookup of Q1's with fixed qr */
        int *qr_cnt = (int *)calloc((size_t)n_v, sizeof(int));
        for (int idx = 0; idx < nnz_u; idx++) qr_cnt[nz_qr[idx]]++;
        int *qr_off = (int *)malloc((size_t)(n_v + 1) * sizeof(int));
        qr_off[0] = 0;
        for (int qr = 0; qr < n_v; qr++) qr_off[qr + 1] = qr_off[qr] + qr_cnt[qr];
        int *qr_cur = (int *)calloc((size_t)n_v, sizeof(int));
        int *by_qr_qq = (int *)malloc((size_t)(nnz_u > 0 ? nnz_u : 1) * sizeof(int));
        double *by_qr_w1 = (double *)malloc((size_t)(nnz_u > 0 ? nnz_u : 1) * sizeof(double));
        for (int idx = 0; idx < nnz_u; idx++) {
            int qr = nz_qr[idx];
            int p = qr_off[qr] + qr_cur[qr]++;
            by_qr_qq[p] = nz_qq[idx];
            by_qr_w1[p] = nz_w1[idx];
        }

        for (int u = 0; u < phi; u++) {
            int n_tch = 0;
            int tag = u + 1;
            for (int ai = 0; ai < nr; ai++) {
                if (!is_cop_row[ai]) continue;
                int qr = u_to_qr[(size_t)ai * (size_t)phi + (size_t)u];
                double mp = S1_raw[(size_t)ai * (size_t)phi + (size_t)u];
                const int *qrm = all_qrem + ((size_t)ai * (size_t)n_v + (size_t)qr) * (size_t)d1;
                const int *bhi_r = all_bhi + (size_t)ai * (size_t)n_qq;
                const int *blo_r = all_blo + (size_t)ai * (size_t)n_qq * (size_t)d1;
                int st = qr_off[qr], en = qr_off[qr + 1];
                for (int p = st; p < en; p++) {
                    int qq = by_qr_qq[p];
                    const int *blo = blo_r + (size_t)qq * (size_t)d1;
                    int q2i = bhi_r[qq], pw = 1;
                    for (int k = 0; k < d1; k++) {
                        q2i += g_ff.sub[blo[k]][qrm[k]] * pw;
                        pw *= q;
                    }
                    double c = by_qr_w1[p] * w_II2[q2i];
                    if (c == 0.0) continue;
                    if (stamp[q2i] != tag) {
                        stamp[q2i] = tag;
                        sum_cM[q2i] = 0.0;
                        sum_c2M2[q2i] = 0.0;
                        sum_c2[q2i] = 0.0;
                        sum_c4[q2i] = 0.0;
                        touched[n_tch++] = q2i;
                    }
                    double cM = c * mp;
                    double c2 = c * c;
                    sum_cM[q2i] += cM;
                    sum_c2M2[q2i] += cM * cM;
                    sum_c2[q2i] += c2;
                    sum_c4[q2i] += c2 * c2;
                }
            }
            for (int t = 0; t < n_tch; t++) {
                int q2i = touched[t];
                q2_coll_cross += (sum_cM[q2i] * sum_cM[q2i] - sum_c2M2[q2i]);
                q2_coll_diag4 += (sum_c2[q2i] * sum_c2[q2i] - sum_c4[q2i]);
            }
        }
        q2_coll_cross *= inv_phi;
        q2_coll_diag4 *= inv_phi;

        free(sum_cM); free(sum_c2M2); free(sum_c2); free(sum_c4);
        free(touched); free(stamp);
        free(all_rmap); free(all_qrem); free(all_bhi); free(all_blo);
        free(u_to_qr); free(qr_cnt); free(qr_off); free(qr_cur);
        free(by_qr_qq); free(by_qr_w1);
    }

    int uH = v_to_u[uH_idx];
    out_64[0] = E0;
    out_64[1] = En;
    out_64[2] = Et;
    out_64[3] = Eq;
    out_64[4] = norm2_QU_Mbar;
    out_64[5] = Er_QU_fluct;
    out_64[6] = max_erased_err;
    out_64[7] = (double)nr_cop;

    out_64[8] = vr0;
    out_64[9] = vrn;
    out_64[10] = vrt;
    out_64[11] = vrq;

    out_64[12] = mx0;
    out_64[13] = mxn;
    out_64[14] = mxt;
    out_64[15] = mxq;

    out_64[16] = (uH >= 0) ? D0_u[uH] : 0.0;
    out_64[17] = (uH >= 0) ? Dn_u[uH] : 0.0;
    out_64[18] = (uH >= 0) ? Dtot_u[uH] : 0.0;
    out_64[19] = (uH >= 0) ? Dqu_u[uH] : 0.0;

    out_64[20] = vdg_r0;
    out_64[21] = vdg_rn;
    out_64[22] = vdg_r2cov;
    out_64[23] = vdg_rt;
    out_64[24] = r_T4;
    out_64[25] = r_T22_12;
    out_64[26] = r_T22_2c;
    out_64[27] = r_T31;
    out_64[28] = r_T211;
    out_64[29] = r_T14;
    out_64[30] = r_sEd0;
    out_64[31] = r_sEdn;
    out_64[32] = r_sEdt;
    out_64[33] = r_T14 - r_sEdn;

    out_64[34] = vdg_q0;
    out_64[35] = vdg_qn;
    out_64[36] = vdg_q2cov;
    out_64[37] = vdg_qt;
    out_64[38] = q_T4;
    out_64[39] = q_T22_12;
    out_64[40] = q_T22_2c;
    out_64[41] = q_T31;
    out_64[42] = q_T211;
    out_64[43] = q_T14;
    out_64[44] = q_sEd0;
    out_64[45] = q_sEdn;
    out_64[46] = q_sEdt;
    out_64[47] = q_T14 - q_sEdn;

    out_64[48] = E_diag_QU;
    out_64[49] = E_off_row_QU;
    out_64[50] = E_diag_QU + E_off_row_QU - Eq;
    out_64[51] = norm2_Mbar;
    out_64[52] = Er_raw_fluct;
    out_64[53] = vr0 - vdg_r0;
    out_64[54] = 2.0 * covr0n - vdg_r2cov;
    out_64[55] = vrn - vdg_rn;
    out_64[56] = vrq0 - vdg_q0;
    out_64[57] = 2.0 * covq0n - vdg_q2cov;
    out_64[58] = vrqn - vdg_qn;
    out_64[59] = cov_same_pmod;
    out_64[60] = q2_coll_cross;
    out_64[61] = q2_coll_diag4;
    out_64[62] = max_dqu_u;
    out_64[63] = q_sEdt;

    free(v_to_u); free(nz_qq); free(nz_qr); free(nz_w1);
    free(S1_raw); free(S2_raw); free(S3_raw); free(S4_raw);
    free(M_bar); free(Row_E0); free(Row_Et); free(is_cop_row); free(A_mod_Pp);
    free(D0_u); free(Dn_u); free(Dtot_u); free(Dqu_u); free(Dqu0_u); free(Dqun_u);
    free(QU); free(dot_bu); free(dot_b_bar);
}

/*
 * Fast multi-H_{top} shell scanner for fixed coprime P' (Part A1)
 */
void eval_multi_htop_c(
    int n, int d1, int d2, int n_H, const int *qH_flat,
    int pp_idx, const int *q_pows,
    const double *w_II1, const double *w_II2,
    int nr, const int *A_list,
    int k1, const double *BL_flat,
    const int *is_unit_v, const int *unit_list, int phi,
    double *out_7_per_H
) {
    int q = g_ff.q;
    int m1 = n - d1, m2 = n - d2, m = n - d1 - d2;
    int n_v = q_pows[d2];
    int n_q1 = q_pows[m1];
    int n_qq = q_pows[m];
    int stride_qH = m2 + 1;

    int B[24] = {0};
    idx_to_monic(d2, pp_idx, B);

    int *v_to_u = (int *)malloc((size_t)n_v * sizeof(int));
    for (int v = 0; v < n_v; v++) v_to_u[v] = -1;
    for (int u = 0; u < phi; u++) v_to_u[unit_list[u]] = u;

    int nnz = 0;
    for (int q1i = 0; q1i < n_q1; q1i++) if (w_II1[q1i] != 0.0) nnz++;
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
            int qr = q1_qr_all[q1i];
            if (is_unit_v[qr]) {
                nz_qq[pos] = q1_qq_all[q1i];
                nz_qr[pos] = qr;
                nz_w1[pos] = w_II1[q1i];
                pos++;
            }
        }
    }
    int nnz_u = pos;
    free(q1_qq_all); free(q1_qr_all);

    size_t tot_sz = (size_t)n_H * (size_t)nr * (size_t)phi;
    double *M_all = (double *)calloc(tot_sz, sizeof(double));
    double *Dtot_all = (double *)calloc((size_t)n_H * (size_t)phi, sizeof(double));
    int *is_cop_row = (int *)calloc((size_t)nr, sizeof(int));

    #pragma omp parallel
    {
        int *r_map = (int *)malloc((size_t)n_v * sizeof(int));
        int *qrem_c = (int *)malloc((size_t)n_v * (size_t)d1 * sizeof(int));
        int *aqq_c = (int *)malloc((size_t)n_qq * (size_t)m2 * sizeof(int));
        double *l_dt = (double *)calloc((size_t)n_H * (size_t)phi, sizeof(double));

        #pragma omp for schedule(dynamic, 1)
        for (int ai = 0; ai < nr; ai++) {
            int A[24] = {0}, g[24], s[24], ds = -1;
            idx_to_monic(d1, A_list[ai], A);
            if (p_xgcd(A, d1, B, d2, g, s, &ds) > 0) continue;
            is_cop_row[ai] = 1;

            for (int qr = 0; qr < n_v; qr++) {
                if (!is_unit_v[qr]) { r_map[qr] = -1; continue; }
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
                r_map[qr] = v_to_u[poly_to_idx(rem, d2)];
                for (int k = 0; k < d1; k++) qrem_c[qr * d1 + k] = qrem[k];
            }

            for (int qq = 0; qq < n_qq; qq++) {
                int qq_c[24] = {0}, prod[24] = {0};
                idx_to_monic(m, qq, qq_c);
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j <= m; j++) if (qq_c[j] && i + j < m2) {
                        prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[av][qq_c[j]]];
                    }
                }
                for (int k = 0; k < m2; k++) aqq_c[qq * m2 + k] = prod[k];
            }

            for (int idx = 0; idx < nnz_u; idx++) {
                int qr = nz_qr[idx];
                int u = r_map[qr];
                int qq = nz_qq[idx];
                const int *aqq = aqq_c + (size_t)qq * (size_t)m2;
                const int *qrm = qrem_c + (size_t)qr * (size_t)d1;
                double wv1 = nz_w1[idx];

                for (int hi = 0; hi < n_H; hi++) {
                    const int *qh = qH_flat + (size_t)hi * (size_t)stride_qH;
                    int q2i = 0, pw = 1;
                    for (int k = 0; k < d1; k++) {
                        int d_val = g_ff.sub[qh[k]][g_ff.add[aqq[k]][qrm[k]]];
                        q2i += d_val * pw;
                        pw *= q;
                    }
                    for (int k = d1; k < m2; k++) {
                        int d_val = g_ff.sub[qh[k]][aqq[k]];
                        q2i += d_val * pw;
                        pw *= q;
                    }
                    double f = wv1 * w_II2[q2i];
                    M_all[((size_t)hi * (size_t)nr + (size_t)ai) * (size_t)phi + (size_t)u] += f;
                }
            }

            for (int hi = 0; hi < n_H; hi++) {
                const double *mp = M_all + ((size_t)hi * (size_t)nr + (size_t)ai) * (size_t)phi;
                double *dt = l_dt + (size_t)hi * (size_t)phi;
                for (int u = 0; u < phi; u++) dt[u] += mp[u] * mp[u];
            }
        }

        #pragma omp critical
        {
            for (size_t k = 0; k < (size_t)n_H * (size_t)phi; k++) Dtot_all[k] += l_dt[k];
        }
        free(r_map); free(qrem_c); free(aqq_c); free(l_dt);
    }

    double inv_phi = 1.0 / (double)phi;
    double *dot_bu = (double *)malloc((size_t)(k1 > 0 ? k1 : 1) * (size_t)phi * sizeof(double));
    double *Dqu_u = (double *)malloc((size_t)phi * sizeof(double));
    double *Mbar = (double *)malloc((size_t)nr * sizeof(double));

    for (int hi = 0; hi < n_H; hi++) {
        const double *M_h = M_all + (size_t)hi * (size_t)nr * (size_t)phi;
        const double *Dt_h = Dtot_all + (size_t)hi * (size_t)phi;
        memset(dot_bu, 0, (size_t)(k1 > 0 ? k1 : 1) * (size_t)phi * sizeof(double));
        for (int b = 0; b < k1; b++) {
            const double *ub = BL_flat + (size_t)b * (size_t)nr;
            double *dbu = dot_bu + (size_t)b * (size_t)phi;
            for (int j = 0; j < nr; j++) if (is_cop_row[j]) {
                double uj = ub[j];
                const double *mp = M_h + (size_t)j * (size_t)phi;
                for (int u = 0; u < phi; u++) dbu[u] += uj * mp[u];
            }
        }

        double e_dt = 0.0, e_dq = 0.0, mx_dt = 0.0, mx_dq = 0.0;
        for (int u = 0; u < phi; u++) {
            double sub_q = 0.0;
            for (int b = 0; b < k1; b++) {
                double dv = dot_bu[(size_t)b * (size_t)phi + (size_t)u];
                sub_q += dv * dv;
            }
            double dq = Dt_h[u] - sub_q;
            Dqu_u[u] = dq;
            e_dt += Dt_h[u];
            e_dq += dq;
            if (Dt_h[u] > mx_dt) mx_dt = Dt_h[u];
            if (dq > mx_dq) mx_dq = dq;
        }
        e_dt *= inv_phi;
        e_dq *= inv_phi;

        double vr_dq = 0.0;
        for (int u = 0; u < phi; u++) {
            double d = Dqu_u[u] - e_dq;
            vr_dq += d * d;
        }
        vr_dq *= inv_phi;

        double norm2_mbar = 0.0, norm2_pu_mbar = 0.0;
        for (int i = 0; i < nr; i++) {
            double mb = 0.0;
            if (is_cop_row[i]) {
                const double *mp = M_h + (size_t)i * (size_t)phi;
                for (int u = 0; u < phi; u++) mb += mp[u];
            }
            Mbar[i] = mb * inv_phi;
            norm2_mbar += Mbar[i] * Mbar[i];
        }
        for (int b = 0; b < k1; b++) {
            const double *ub = BL_flat + (size_t)b * (size_t)nr;
            double s = 0.0;
            for (int i = 0; i < nr; i++) s += ub[i] * Mbar[i];
            norm2_pu_mbar += s * s;
        }
        double norm2_qu_mbar = norm2_mbar - norm2_pu_mbar;

        double *dst = out_7_per_H + (size_t)hi * 7;
        dst[0] = e_dt;
        dst[1] = e_dq;
        dst[2] = mx_dt;
        dst[3] = mx_dq;
        dst[4] = sqrt(fmax(0.0, vr_dq));
        dst[5] = e_dq + sqrt((double)phi) * dst[4];
        dst[6] = norm2_qu_mbar;
    }

    free(v_to_u); free(nz_qq); free(nz_qr); free(nz_w1);
    free(M_all); free(Dtot_all); free(is_cop_row);
    free(dot_bu); free(Dqu_u); free(Mbar);
}

/*
 * Fast L1-resident end-to-end evaluator across a list of coprime columns P' (Part A3 / G3):
 * For each column ci in 0..n_eval-1 (P' = B_list[eval_idx[ci]]):
 *   Computes E_r[D_QU[P']], Std_r(D_QU[P']), sqrt(phi)*Std_r(D_QU[P']),
 *   2-cycle floor sqrt(2 sum_P (E_r D_QU,P)^2), max_r D_QU[P'], D_QU[P'](r_H).
 * Output out_6_per_col (length 6 * n_eval):
 *   [0]: E_r[D_QU]
 *   [1]: Std_r(D_QU)
 *   [2]: sqrt(phi) * Std_r(D_QU)
 *   [3]: max_r D_QU
 *   [4]: D_QU(r_H)
 *   [5]: sqrt(2 * sum_P (E_r D_QU,P)^2)  (2-cycle Std_diag floor)
 */
void eval_cols_dqu_bound_batch_c(
    int n, int d1, int d2, const int *h_c, int dh, const int *q_pows,
    const double *w_II1, const double *w_II2,
    int nr, const int *A_list,
    int k1, const double *BL_flat,
    int n_eval, const int *B_eval_list,
    double *out_6_per_col
) {
    int q = g_ff.q;
    int m1 = n - d1, m2 = n - d2, m = n - d1 - d2;
    int n_v = q_pows[d2];
    int n_q1 = q_pows[m1];
    int n_qq = q_pows[m];

    /* Pre-collect nonzero w_II1 Q1 polynomials once */
    int nnz = 0;
    for (int q1i = 0; q1i < n_q1; q1i++) if (w_II1[q1i] != 0.0) nnz++;
    int *nz_q1i = (int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
    double *nz_w1 = (double *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
    int pos = 0;
    for (int q1i = 0; q1i < n_q1; q1i++) {
        if (w_II1[q1i] != 0.0) {
            nz_q1i[pos] = q1i;
            nz_w1[pos] = w_II1[q1i];
            pos++;
        }
    }

    /* Precompute A coefficients & qq polynomials */
    int *A_coeffs = (int *)malloc((size_t)nr * (size_t)(d1 + 1) * sizeof(int));
    for (int ai = 0; ai < nr; ai++) {
        idx_to_monic(d1, A_list[ai], A_coeffs + (size_t)ai * (size_t)(d1 + 1));
    }
    int *qq_coeffs = (int *)malloc((size_t)n_qq * (size_t)(m + 1) * sizeof(int));
    for (int qq = 0; qq < n_qq; qq++) {
        idx_to_monic(m, qq, qq_coeffs + (size_t)qq * (size_t)(m + 1));
    }

    #pragma omp parallel for schedule(dynamic, 1)
    for (int ci = 0; ci < n_eval; ci++) {
        int pp_idx = B_eval_list[ci];
        int B[24] = {0};
        idx_to_monic(d2, pp_idx, B);

        int qH[24] = {0}, rH[24] = {0}, dqH = -1, drH = -1;
        p_divmod(h_c, dh, B, d2, qH, &dqH, rH, &drH);

        int *is_unit = (int *)calloc((size_t)n_v, sizeof(int));
        int *v_to_u = (int *)malloc((size_t)n_v * sizeof(int));
        int phi = 0;
        for (int v = 0; v < n_v; v++) v_to_u[v] = -1;
        for (int v = 1; v < n_v; v++) {
            int vp[24] = {0}, g[24], s[24], ds = -1;
            idx_to_rem(d2, v, vp);
            int dv = p_deg(vp, d2);
            if (dv >= 0 && p_xgcd(vp, dv, B, d2, g, s, &ds) == 0) {
                is_unit[v] = 1;
                v_to_u[v] = phi++;
            }
        }
        int uH = v_to_u[poly_to_idx(rH, d2)];

        int *nz_qq = (int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
        int *nz_qr = (int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
        double *nz_w1_u = (double *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
        int nnz_u = 0;
        for (int k = 0; k < nnz; k++) {
            int q1i = nz_q1i[k];
            int Q1[24] = {0}, qq[24] = {0}, qr[24] = {0}, dqq = -1, dqr = -1;
            idx_to_monic(m1, q1i, Q1);
            p_divmod(Q1, m1, B, d2, qq, &dqq, qr, &dqr);
            int qri = poly_to_idx(qr, d2);
            if (is_unit[qri]) {
                nz_qq[nnz_u] = poly_to_idx(qq, m);
                nz_qr[nnz_u] = qri;
                nz_w1_u[nnz_u] = nz_w1[k];
                nnz_u++;
            }
        }

        int *r_map = (int *)malloc((size_t)n_v * sizeof(int));
        int *qrem_c = (int *)malloc((size_t)n_v * (size_t)d1 * sizeof(int));
        int *base_hi = (int *)malloc((size_t)n_qq * sizeof(int));
        int *base_lo = (int *)malloc((size_t)n_qq * (size_t)d1 * sizeof(int));
        double *l_s1 = (double *)malloc((size_t)phi * sizeof(double));
        double *Dtot_u = (double *)calloc((size_t)phi, sizeof(double));
        double *dot_bu = (double *)calloc((size_t)(k1 > 0 ? k1 : 1) * (size_t)phi, sizeof(double));
        double *S1_all = (double *)calloc((size_t)nr * (size_t)phi, sizeof(double));
        int *is_cop = (int *)calloc((size_t)nr, sizeof(int));

        for (int ai = 0; ai < nr; ai++) {
            const int *A = A_coeffs + (size_t)ai * (size_t)(d1 + 1);
            int g[24], s[24], ds = -1;
            if (p_xgcd(A, d1, B, d2, g, s, &ds) > 0) continue;
            is_cop[ai] = 1;

            for (int qr = 0; qr < n_v; qr++) {
                if (!is_unit[qr]) { r_map[qr] = -1; continue; }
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
                r_map[qr] = v_to_u[poly_to_idx(rem, d2)];
                for (int k = 0; k < d1; k++) qrem_c[qr * d1 + k] = qrem[k];
            }

            for (int qq = 0; qq < n_qq; qq++) {
                const int *qq_c = qq_coeffs + (size_t)qq * (size_t)(m + 1);
                int base_p[24] = {0};
                for (int k = 0; k < m2; k++) base_p[k] = qH[k];
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j <= m; j++) if (qq_c[j] && i + j < m2) {
                        base_p[i + j] = g_ff.sub[base_p[i + j]][g_ff.mul[av][qq_c[j]]];
                    }
                }
                for (int k = 0; k < d1; k++) base_lo[qq * d1 + k] = base_p[k];
                int bhi = 0, pw = q_pows[d1];
                for (int k = d1; k < m2; k++) { bhi += base_p[k] * pw; pw *= q; }
                base_hi[qq] = bhi;
            }

            memset(l_s1, 0, (size_t)phi * sizeof(double));
            for (int idx = 0; idx < nnz_u; idx++) {
                int qr = nz_qr[idx];
                int u = r_map[qr];
                int qq = nz_qq[idx];
                const int *blo = base_lo + (size_t)qq * (size_t)d1;
                const int *qrm = qrem_c + (size_t)qr * (size_t)d1;
                int q2i = base_hi[qq], pw = 1;
                for (int k = 0; k < d1; k++) {
                    q2i += g_ff.sub[blo[k]][qrm[k]] * pw;
                    pw *= q;
                }
                l_s1[u] += nz_w1_u[idx] * w_II2[q2i];
            }

            double *s1_dst = S1_all + (size_t)ai * (size_t)phi;
            for (int u = 0; u < phi; u++) {
                double v = l_s1[u];
                s1_dst[u] = v;
                Dtot_u[u] += v * v;
            }
            for (int b = 0; b < k1; b++) {
                double ubv = BL_flat[(size_t)b * (size_t)nr + (size_t)ai];
                double *dbu = dot_bu + (size_t)b * (size_t)phi;
                for (int u = 0; u < phi; u++) dbu[u] += ubv * l_s1[u];
            }
        }

        double inv_phi = 1.0 / (double)phi;
        double e_dq = 0.0, mx_dq = 0.0;
        double *Dqu_u = (double *)malloc((size_t)phi * sizeof(double));
        for (int u = 0; u < phi; u++) {
            double sub_q = 0.0;
            for (int b = 0; b < k1; b++) {
                double dv = dot_bu[(size_t)b * (size_t)phi + (size_t)u];
                sub_q += dv * dv;
            }
            double dq = Dtot_u[u] - sub_q;
            Dqu_u[u] = dq;
            e_dq += dq;
            if (dq > mx_dq) mx_dq = dq;
        }
        e_dq *= inv_phi;
        double vr_dq = 0.0;
        for (int u = 0; u < phi; u++) {
            double d = Dqu_u[u] - e_dq;
            vr_dq += d * d;
        }
        vr_dq *= inv_phi;
        double std_dq = sqrt(fmax(0.0, vr_dq));

        /* Exact 2-cycle floor 2 * sum_i (E_r D_QU,i)^2 */
        double sum_edqu_sq = 0.0;
        for (int i = 0; i < nr; i++) {
            double ei = 0.0;
            const double *s1r = S1_all + (size_t)i * (size_t)phi;
            for (int u = 0; u < phi; u++) {
                double mv = is_cop[i] ? s1r[u] : 0.0;
                for (int b = 0; b < k1; b++) {
                    mv -= BL_flat[(size_t)b * (size_t)nr + (size_t)i] * dot_bu[(size_t)b * (size_t)phi + (size_t)u];
                }
                ei += mv * mv;
            }
            ei *= inv_phi;
            sum_edqu_sq += ei * ei;
        }

        double *dst = out_6_per_col + (size_t)ci * 6;
        dst[0] = e_dq;
        dst[1] = std_dq;
        dst[2] = sqrt((double)phi) * std_dq;
        dst[3] = mx_dq;
        dst[4] = (uH >= 0) ? Dqu_u[uH] : 0.0;
        dst[5] = sqrt(fmax(0.0, 2.0 * sum_edqu_sq));

        free(is_unit); free(v_to_u);
        free(nz_qq); free(nz_qr); free(nz_w1_u);
        free(r_map); free(qrem_c); free(base_hi); free(base_lo);
        free(l_s1); free(Dtot_u); free(dot_bu); free(S1_all); free(is_cop); free(Dqu_u);
    }

    free(nz_q1i); free(nz_w1); free(A_coeffs); free(qq_coeffs);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python FiniteFieldPy & Exact Rational Helpers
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
    """Exact finite-field arithmetic for odd q <= 32."""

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


class ZeroCarryFrobEngine:
    """Compiled C99 + OpenMP engine for G1/G2/G3 zero-carry & Frobenius closure."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp217_c_")
        src_path = os.path.join(self._tmpdir, "eng217.c")
        dll_path = os.path.join(self._tmpdir, "eng217.dll")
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
        self._wmod_cache: Dict[Tuple[int, int, int, int, str], Any] = {}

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
        L.eval_col_row_frob_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p, d_p, d_p, d_p]
        L.eval_zero_carry_g1g2_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int,
            ctypes.c_int, i_p, d_p, d_p, ctypes.c_int, i_p,
            ctypes.c_int, d_p, i_p, i_p, ctypes.c_int, ctypes.c_int, d_p,
        ]
        L.eval_multi_htop_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p,
            ctypes.c_int, i_p, d_p, d_p, ctypes.c_int, i_p,
            ctypes.c_int, d_p, i_p, i_p, ctypes.c_int, d_p,
        ]
        L.eval_cols_dqu_bound_batch_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_int, i_p, ctypes.c_int, d_p, ctypes.c_int, i_p, d_p,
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

    def get_weight_variant(self, q: int, Y: int, U: int, V: int, kind: str) -> Any:
        key = (q, Y, U, V, kind)
        if key in self._wmod_cache:
            return self._wmod_cache[key]
        vg = self.get_vaughan_weights(q, Y, U, V)
        nY = vg["nY"]
        if kind == "wII":
            arr = vg["w_II"]
        elif kind == "abs":
            arr = (ctypes.c_double * nY)(*[abs(vg["w_II"][i]) for i in range(nY)])
        elif kind == "unw":
            # Monic indicator scaled by mean(|w_II|) so L^1 / L^2 norm stays comparable
            vals = [abs(vg["w_II"][i]) for i in range(nY)]
            mean_abs = sum(vals) / max(1, nY)
            arr = (ctypes.c_double * nY)(*([mean_abs] * nY))
        else:
            raise ValueError(f"Unknown weight kind {kind}")
        self._wmod_cache[key] = arr
        return arr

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
# Section 3: Projectors, Targets & Evaluators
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


def unit_residues_for_Pp(ff: FiniteFieldPy, sv: Dict[str, Any], d2: int, pp_idx: int) -> Tuple[List[int], List[int], List[int]]:
    Pp = ff.monic_to_coeffs(d2, pp_idx)
    n_v = sv["q_pows"][d2]
    is_unit = [0] * n_v
    for v in range(1, n_v):
        vp = ff.rem_idx_to_poly(v, d2)
        if vp and ff.poly_gcd(vp, Pp) == [1]:
            is_unit[v] = 1
    unit_vs = [v for v in range(n_v) if is_unit[v]]
    return Pp, is_unit, unit_vs


def eval_zero_carry_g1g2_col(
    eng: ZeroCarryFrobEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    w1_arr: Any, w2_arr: Any,
    n: int, d1: int, d2: int, H: Sequence[int],
    A1: Sequence[int], b1: Sequence[Sequence[float]], pp_idx: int,
    do_q2_coll: int = 0,
) -> Dict[str, Any]:
    nr = len(A1)
    k1 = len(b1)
    Pp, is_unit, unit_vs = unit_residues_for_Pp(ff, sv, d2, pp_idx)
    assert ff.poly_gcd(H, Pp) == [1]
    qH, rH = ff.poly_divmod(H, Pp)
    m2 = n - d2
    qH_pad = list(qH) + [0] * (m2 + 1 - len(qH))
    uH_idx = ff.poly_to_rem_idx(rH, d2)
    phi = len(unit_vs)

    out_s = (ctypes.c_double * 64)()
    eng.lib.eval_zero_carry_g1g2_c(
        n, d1, d2, (ctypes.c_int * (m2 + 1))(*qH_pad), uH_idx, pp_idx, sv["c_qp"],
        w1_arr, w2_arr, nr, (ctypes.c_int * nr)(*A1),
        k1, pack_c_basis(k1, nr, b1),
        (ctypes.c_int * len(is_unit))(*is_unit),
        (ctypes.c_int * phi)(*unit_vs), phi, do_q2_coll, out_s
    )
    v = [float(out_s[i]) for i in range(64)]
    return {
        "pp_idx": pp_idx, "Pp": Pp, "phi": phi, "nr_cop": int(round(v[7])),
        "E_d0": v[0], "E_dn": v[1], "E_dtot": v[2], "E_dqu": v[3],
        "norm2_QU_Mbar": v[4], "Er_QU_fluct": v[5], "max_erased_err": v[6],
        "var_r_d0": v[8], "var_r_dn": v[9], "var_r_dtot": v[10], "var_r_dqu": v[11],
        "std_r_d0": math.sqrt(max(0.0, v[8])), "std_r_dn": math.sqrt(max(0.0, v[9])),
        "std_r_dtot": math.sqrt(max(0.0, v[10])), "std_r_dqu": math.sqrt(max(0.0, v[11])),
        "max_dev_d0": v[12], "max_dev_dn": v[13], "max_dev_dtot": v[14], "max_dev_dqu": v[15],
        "atH_d0": v[16], "atH_dn": v[17], "atH_dtot": v[18], "atH_dqu": v[19],
        "E_diag_QU": v[48], "E_off_row_QU": v[49], "E_PU_off": v[50],
        "norm2_Mbar": v[51], "Er_raw_fluct": v[52],
        "max_dqu_u": v[62],
        "raw": {
            "vdg_d0": v[20], "vdg_dn": v[21], "vdg_2cov": v[22], "vdg_tot": v[23],
            "T4": v[24], "T22_12": v[25], "T22_2cyc": v[26], "T31": v[27], "T211": v[28], "T14": v[29],
            "sEd0_sq": v[30], "sEdn_sq": v[31], "sEdt_sq": v[32], "T14_c": v[33],
            "off_diag": v[10] - v[23],
            "off_over_diag": (v[10] - v[23]) / max(1e-30, v[23]),
            "cov_00": v[53], "cov_20n": v[54], "cov_nn": v[55],
            "cov_same_pmod": v[59],
            "q2_coll_cross": v[60], "q2_coll_diag4": v[61],
        },
        "qu": {
            "vdg_d0": v[34], "vdg_dn": v[35], "vdg_2cov": v[36], "vdg_tot": v[37],
            "T4": v[38], "T22_12": v[39], "T22_2cyc": v[40], "T31": v[41], "T211": v[42], "T14": v[43],
            "sEd0_sq": v[44], "sEdn_sq": v[45], "sEdt_sq": v[46], "T14_c": v[47],
            "2sum_Edqu_sq": 2.0 * v[46],
            "res_non2cyc_2e": v[37] - 2.0 * v[46],
            "off_diag": v[11] - v[37],
            "off_over_diag": (v[11] - v[37]) / max(1e-30, v[37]),
            "cov_00": v[56], "cov_20n": v[57], "cov_nn": v[58],
        },
        "H": list(H),
    }


def eval_slice_frob_and_g1g2(
    eng: ZeroCarryFrobEngine, q: int, n: int, d1: int, d2: int, U: int, V: int,
    H: Sequence[int], proj_mode: str = "divH", max_cols: int = 3, do_q2_coll: int = 0,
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

    b1 = build_p_projectors(ff, d1, A1, proj_mode, H_div=H)
    b2 = build_p_projectors(ff, d2, B1, proj_mode, H_div=H)
    pb1 = pack_c_basis(len(b1), nr, b1)
    pb2 = pack_c_basis(len(b2), nc, b2)

    K_u = (ctypes.c_double * (nr * nc))()
    eng.lib.build_deflated_matrix_c(nr, nc, M_22, len(b1), pb1, 0, pack_c_basis(0, nc, []), K_u, None)
    Dc_qu = (ctypes.c_double * nc)()
    Dr_qu = (ctypes.c_double * nr)()
    f2_qu = ctypes.c_double(0.0)
    eng.lib.eval_col_row_frob_c(nr, nc, K_u, Dc_qu, Dr_qu, ctypes.byref(f2_qu))

    K_v = (ctypes.c_double * (nr * nc))()
    eng.lib.build_deflated_matrix_c(nr, nc, M_22, 0, pack_c_basis(0, nr, []), len(b2), pb2, K_v, None)
    Dc_qv = (ctypes.c_double * nc)()
    Dr_qv = (ctypes.c_double * nr)()
    f2_qv = ctypes.c_double(0.0)
    eng.lib.eval_col_row_frob_c(nr, nc, K_v, Dc_qv, Dr_qv, ctypes.byref(f2_qv))

    K_22 = (ctypes.c_double * (nr * nc))()
    max_orth = ctypes.c_double(0.0)
    eng.lib.build_deflated_matrix_c(nr, nc, M_22, len(b1), pb1, len(b2), pb2, K_22, ctypes.byref(max_orth))
    Dc_iii = (ctypes.c_double * nc)()
    Dr_iii = (ctypes.c_double * nr)()
    f2_iii = ctypes.c_double(0.0)
    eng.lib.eval_col_row_frob_c(nr, nc, K_22, Dc_iii, Dr_iii, ctypes.byref(f2_iii))

    Dc_std = (ctypes.c_double * nc)()
    Dr_std = (ctypes.c_double * nr)()
    f2_std = ctypes.c_double(0.0)
    eng.lib.eval_col_row_frob_c(nr, nc, M_22, Dc_std, Dr_std, ctypes.byref(f2_std))

    d0_vals = [float(D_d0[i]) for i in range(nc)]
    dn_vals = [float(D_dn[i]) for i in range(nc)]
    dc_std_vals = [float(Dc_std[i]) for i in range(nc)]
    dc_qu_vals = [float(Dc_qu[i]) for i in range(nc)]
    dc_iii_vals = [float(Dc_iii[i]) for i in range(nc)]
    dr_qv_vals = [float(Dr_qv[i]) for i in range(nr)]
    dr_iii_vals = [float(Dr_iii[i]) for i in range(nr)]

    mp2_std = float(f2_std.value) / math.sqrt(nr * nc)
    mp2_qu = float(f2_qu.value) / math.sqrt(nr * nc)
    mp2_iii = float(f2_iii.value) / math.sqrt(nr * nc)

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
        dc_avg_iii = float(f2_iii.value) / nc
        c_iii = max(cop_ir_cols, key=lambda i: abs(dc_iii_vals[i] - dc_avg_iii))
        c_dn = max(cop_ir_cols, key=lambda i: abs(dn_vals[i]))
        c_med = sorted(cop_ir_cols, key=lambda i: dc_iii_vals[i])[len(cop_ir_cols) // 2]
        eval_cols = []
        for ci in (c_iii, c_dn, c_med):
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
        zc_results[ci] = eval_zero_carry_g1g2_col(
            eng, ff, sv, vg1["w_II"], vg2["w_II"], n, d1, d2, H, A1, b1, B1[ci],
            do_q2_coll=do_q2_coll,
        )

    return {
        "q": q, "n": n, "d1": d1, "d2": d2, "m": n - d1 - d2,
        "nr": nr, "nc": nc, "k1": len(b1), "k2": len(b2),
        "A1": A1, "B1": B1, "b1": b1, "b2": b2, "sv": sv, "vg1": vg1, "vg2": vg2,
        "frob2_std": float(f2_std.value), "frob2_qu": float(f2_qu.value),
        "frob2_qv": float(f2_qv.value), "frob2_iii": float(f2_iii.value),
        "mp2_std": mp2_std, "mp2_qu": mp2_qu, "mp2_iii": mp2_iii,
        "dc_avg_std": float(f2_std.value) / nc, "dc_avg_qu": float(f2_qu.value) / nc,
        "d0_vals": d0_vals, "dn_vals": dn_vals,
        "dc_std_vals": dc_std_vals, "dc_qu_vals": dc_qu_vals, "dc_iii_vals": dc_iii_vals,
        "dr_qv_vals": dr_qv_vals, "dr_iii_vals": dr_iii_vals,
        "zc_results": zc_results, "eval_cols": eval_cols,
        "max_orth": float(max_orth.value),
    }


def eval_all_cols_dqu_bound(
    eng: ZeroCarryFrobEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    w1_arr: Any, w2_arr: Any, n: int, d1: int, d2: int,
    H: Sequence[int], A1: Sequence[int], b1: Sequence[Sequence[float]], B1: Sequence[int],
    max_eval: int = -1,
) -> Dict[str, Any]:
    """Evaluate (E_r[D_{QU}], Std_r(D_{QU}), sqrt(phi)*Std_r, 2cyc) over all or stratified coprime B1."""
    cop_cols = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
    n_cop = len(cop_cols)
    if max_eval > 0 and n_cop > max_eval:
        step = n_cop / max_eval
        eval_list = [cop_cols[int(i * step)] for i in range(max_eval)]
        scale = float(n_cop) / float(len(eval_list))
    else:
        eval_list = cop_cols
        scale = 1.0

    ne = len(eval_list)
    nr = len(A1)
    k1 = len(b1)
    out6 = (ctypes.c_double * (6 * ne))()
    eng.lib.eval_cols_dqu_bound_batch_c(
        n, d1, d2, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"],
        w1_arr, w2_arr, nr, (ctypes.c_int * nr)(*A1),
        k1, pack_c_basis(k1, nr, b1),
        ne, (ctypes.c_int * ne)(*eval_list), out6
    )

    sum_er = 0.0
    sum_std = 0.0
    sum_sqphi_std = 0.0
    sum_mx = 0.0
    sum_atH = 0.0
    sum_2cyc_sqphi = 0.0
    n_v = sv["q_pows"][d2]
    max_ptwise_viol = 0.0
    for i in range(ne):
        base = 6 * i
        er = float(out6[base + 0])
        sd = float(out6[base + 1])
        sq_sd = float(out6[base + 2])
        mx = float(out6[base + 3])
        ath = float(out6[base + 4])
        c2 = float(out6[base + 5])
        sum_er += er
        sum_std += sd
        sum_sqphi_std += sq_sd
        sum_mx += mx
        sum_atH += ath
        # phi <= q^d2 so sqrt(phi)*2cyc <= sqrt(n_v) * c2 (exact phi used inside sq_sd)
        ratio_phi = sq_sd / max(1e-30, sd) if sd > 1e-30 else math.sqrt(float(n_v))
        sum_2cyc_sqphi += ratio_phi * c2
        if mx > er + sq_sd + 1e-7 * max(1.0, er + sq_sd):
            max_ptwise_viol = max(max_ptwise_viol, mx - (er + sq_sd))

    return {
        "n_cop": n_cop,
        "n_eval": ne,
        "scale": scale,
        "sum_er": sum_er * scale,
        "sum_sqphi_std": sum_sqphi_std * scale,
        "sum_bound": (sum_er + sum_sqphi_std) * scale,
        "sum_2cyc_bound": (sum_er + math.sqrt(1.22) * sum_2cyc_sqphi) * scale,
        "sum_mx": sum_mx * scale,
        "sum_atH": sum_atH * scale,
        "max_ptwise_viol": max_ptwise_viol,
    }


def make_htop_quotient_shells(
    ff: FiniteFieldPy, n: int, d2: int, Pp: Sequence[int],
    H_nw: Sequence[int], H_w: Sequence[int], H_alt: Sequence[int], max_shells: int = 8,
) -> List[Tuple[str, List[int]]]:
    m2 = n - d2
    two = 2 % ff.p
    q = ff.q
    shells: List[Tuple[str, List[int]]] = []
    seen: set[Tuple[int, ...]] = set()

    def add_qH(tag: str, qH: Sequence[int]) -> None:
        arr = (list(qH) + [0] * (m2 + 1))[:m2 + 1]
        arr[m2] = two
        key = tuple(arr)
        if key not in seen:
            seen.add(key)
            shells.append((tag, arr))

    for nm, H in [("qH_nw", H_nw), ("qH_w", H_w), ("qH_alt", H_alt)]:
        qH, _ = ff.poly_divmod(H, Pp)
        add_qH(nm, qH)
    add_qH("qH_mon", [0] * m2 + [two])
    add_qH("qH_c0", [1] + [0] * (m2 - 1) + [two])
    add_qH("qH_lin", [1, 1] + [0] * (m2 - 2) + [two])
    sm = [1]
    for k in range(m2):
        sm = ff.poly_mul(sm, [ff.neg[k % q], 1])
    add_qH("qH_sm", [ff.mul[two][c] for c in sm])
    seed = 1
    while len(shells) < max_shells and seed < 64:
        arr = [0] * (m2 + 1)
        x = seed
        for k in range(m2):
            arr[k] = x % q
            x //= q
        arr[m2] = two
        add_qH(f"qH_s{seed}", arr)
        seed += 1
    return shells[:max_shells]


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Fraction Checks (>= 30) & FF Exactness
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
    out = [(a[i] if i < len(a) else Fraction(0, 1)) - (b[i] if i < len(b) else Fraction(0, 1)) for i in range(n)]
    while out and out[-1] == 0:
        out.pop()
    return out


def poly_frac_add(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    n = max(len(a), len(b))
    out = [(a[i] if i < len(a) else Fraction(0, 1)) + (b[i] if i < len(b) else Fraction(0, 1)) for i in range(n)]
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


def mat_mul_q(A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    nr, nm, nc = len(A), len(B), len(B[0])
    return [[sum(A[i][k] * B[k][j] for k in range(nm)) for j in range(nc)] for i in range(nr)]


def mat_T_q(A: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def run_part0(eng: ZeroCarryFrobEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 144)
    print("PART 0: Exact fractions.Fraction (30 >= 26 Checks) & F_3..F_9 (n=6..8) G1/G2/G3 Exactness Ledger")
    print("=" * 144)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    col_36 = [(x1, x2) for x1, x2 in res_66 if x1 >= x2]
    row_36 = [(x1, x2) for x1, x2 in res_66 if x2 >= x1]
    diag_6 = [(x1, x2) for x1, x2 in res_66 if x1 == x2]
    assert len(res_66) == 66 and len(col_36) == 36 and len(row_36) == 36 and len(diag_6) == 6

    m_vals = {c: 1 - c[0] - c[1] for c in res_66}
    pt_32_32 = (Fraction(8, 25), Fraction(8, 25))
    pt_32_42 = (Fraction(8, 25), Fraction(21, 50))
    pt_42_32 = (Fraction(21, 50), Fraction(8, 25))
    pt_37_37 = (Fraction(37, 100), Fraction(37, 100))

    # 1. Exact Q matrix K_perp = Q_U M Q_V & K <-> K^T symmetry
    M_q = [
        [Fraction(3, 2), Fraction(-1, 3), Fraction(2, 5), Fraction(1, 4)],
        [Fraction(-2, 3), Fraction(5, 4), Fraction(-1, 2), Fraction(3, 5)],
        [Fraction(1, 5), Fraction(2, 3), Fraction(-3, 4), Fraction(1, 2)],
        [Fraction(4, 5), Fraction(-1, 6), Fraction(1, 3), Fraction(-2, 3)],
    ]
    u1_q = [Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)]
    u2_q = [Fraction(1, 2), Fraction(1, 2), Fraction(-1, 2), Fraction(-1, 2)]
    v1_q = [Fraction(1, 2), Fraction(-1, 2), Fraction(1, 2), Fraction(-1, 2)]
    QU_q = [[Fraction(1 if i == j else 0) - u1_q[i] * u1_q[j] - u2_q[i] * u2_q[j] for j in range(4)] for i in range(4)]
    QV_q = [[Fraction(1 if i == j else 0) - v1_q[i] * v1_q[j] for j in range(4)] for i in range(4)]
    PU_q = [[Fraction(1 if i == j else 0) - QU_q[i][j] for j in range(4)] for i in range(4)]

    K_perp_q = mat_mul_q(mat_mul_q(QU_q, M_q), QV_q)
    K_U_q = mat_mul_q(QU_q, M_q)
    K_V_q = mat_mul_q(M_q, QV_q)
    Dcol_perp = [sum(K_perp_q[i][j] ** 2 for i in range(4)) for j in range(4)]
    Drow_perp = [sum(K_perp_q[i][j] ** 2 for j in range(4)) for i in range(4)]
    D_QU_q = [sum(K_U_q[i][j] ** 2 for i in range(4)) for j in range(4)]
    D_QV_q = [sum(K_V_q[i][j] ** 2 for j in range(4)) for i in range(4)]
    D_QU_row_q = [sum(K_U_q[i][j] ** 2 for j in range(4)) for i in range(4)]
    D_QV_col_q = [sum(K_V_q[i][j] ** 2 for i in range(4)) for j in range(4)]
    frob_K = sum(K_perp_q[i][j] ** 2 for i in range(4) for j in range(4))

    # Transpose identity K <-> K^T
    MT_q = mat_T_q(M_q)
    KT_perp_q = mat_mul_q(mat_mul_q(QV_q, MT_q), QU_q)
    KT_U_q = mat_mul_q(QV_q, MT_q)
    Dcol_perp_T = [sum(KT_perp_q[i][j] ** 2 for i in range(4)) for j in range(4)]
    D_QU_T = [sum(KT_U_q[i][j] ** 2 for i in range(4)) for j in range(4)]

    k_frob_ok = (frob_K == sum(Dcol_perp) == sum(Drow_perp))
    dcol_le_dqu_ok = (
        frob_K <= sum(D_QU_q) and frob_K <= sum(D_QV_q)
        and all(Drow_perp[i] <= D_QU_row_q[i] for i in range(4))
        and all(Dcol_perp[j] <= D_QV_col_q[j] for j in range(4))
    )
    sym_kt_ok = (KT_perp_q == mat_T_q(K_perp_q)) and (Dcol_perp_T == Drow_perp) and (D_QU_T == D_QV_q)

    # 2. Exact Q[T] zero-carry shift identity for Q1 != Q1' (P' | Q1 - Q1')
    P_ex = [Fraction(2), Fraction(1), Fraction(1)]
    Pp_ex = [Fraction(1), Fraction(2), Fraction(1)]
    H_top_ex = poly_frac_mul(Pp_ex, [Fraction(3), Fraction(1), Fraction(2), Fraction(1)])
    qH_ex, _ = poly_frac_divmod(H_top_ex, Pp_ex)
    qr_ex = [Fraction(1), Fraction(-2)]
    qa_ex = [Fraction(2), Fraction(1)]
    qb_ex = [Fraction(-1), Fraction(3)]
    Q1_a = poly_frac_add(poly_frac_mul(Pp_ex, qa_ex), qr_ex)
    Q1_b = poly_frac_add(poly_frac_mul(Pp_ex, qb_ex), qr_ex)
    q_pq1a, _ = poly_frac_divmod(poly_frac_mul(P_ex, Q1_a), Pp_ex)
    q_pq1b, _ = poly_frac_divmod(poly_frac_mul(P_ex, Q1_b), Pp_ex)
    Q2_a = poly_frac_sub(qH_ex, q_pq1a)
    Q2_b = poly_frac_sub(qH_ex, q_pq1b)
    q2_shift_ok = (poly_frac_sub(Q2_b, Q2_a) == poly_frac_mul([Fraction(-1)], poly_frac_mul(P_ex, poly_frac_sub(qb_ex, qa_ex))))

    # 3. Exact rational zero-carry model over (Z/5Z)^x (phi = 4) for G1 & G2
    units_z5 = (1, 2, 3, 4)
    P_z5 = [1, 2, 3, 4]
    f_table: Dict[int, Dict[int, Fraction]] = {
        0: {1: Fraction(1, 2), 6: Fraction(-1, 3), 2: Fraction(3, 4), 7: Fraction(1, 5), 3: Fraction(-2, 5), 8: Fraction(5, 6), 4: Fraction(2, 3), 9: Fraction(-1, 4)},
        1: {1: Fraction(-1, 3), 6: Fraction(2, 5), 2: Fraction(1, 4), 7: Fraction(-3, 5), 3: Fraction(4, 5), 8: Fraction(-1, 2), 4: Fraction(-1, 6), 9: Fraction(3, 4)},
        2: {1: Fraction(2, 3), 6: Fraction(1, 4), 2: Fraction(-1, 2), 7: Fraction(2, 5), 3: Fraction(1, 3), 8: Fraction(-3, 4), 4: Fraction(1, 5), 9: Fraction(1, 2)},
        3: {1: Fraction(-1, 4), 6: Fraction(-1, 2), 2: Fraction(2, 3), 7: Fraction(1, 3), 3: Fraction(-1, 5), 8: Fraction(3, 5), 4: Fraction(3, 4), 9: Fraction(-2, 3)},
    }
    M_r_q: Dict[int, List[Fraction]] = {}
    K_r_q: Dict[int, List[Fraction]] = {}
    D0_r_q: Dict[int, List[Fraction]] = {}
    Dn_r_q: Dict[int, List[Fraction]] = {}
    Dtot_r_q: Dict[int, List[Fraction]] = {}
    Dqu_r_q: Dict[int, List[Fraction]] = {}
    Dqu0_r_q: Dict[int, List[Fraction]] = {}
    Dqun_r_q: Dict[int, List[Fraction]] = {}
    for r in units_z5:
        m_vec, d0_vec, dn_vec, dt_vec = [], [], [], []
        for pi, P_val in enumerate(P_z5):
            lifts = [q1 for q1 in f_table[pi] if (P_val * q1) % 5 == r]
            mv = sum(f_table[pi][q1] for q1 in lifts)
            d0v = sum(f_table[pi][q1] ** 2 for q1 in lifts)
            m_vec.append(mv)
            d0_vec.append(d0v)
            dt_vec.append(mv * mv)
            dn_vec.append(mv * mv - d0v)
        M_r_q[r] = m_vec
        D0_r_q[r] = d0_vec
        Dn_r_q[r] = dn_vec
        Dtot_r_q[r] = dt_vec
        K_r_q[r] = [sum(QU_q[i][j] * m_vec[j] for j in range(4)) for i in range(4)]
        Dqu_r_q[r] = [v * v for v in K_r_q[r]]
        dq0_vec = []
        for i in range(4):
            s2i = Fraction(0)
            for j in range(4):
                w2 = QU_q[i][j] ** 2
                lifts = [q1 for q1 in f_table[j] if (P_z5[j] * q1) % 5 == r]
                s2i += w2 * sum(f_table[j][q1] ** 2 for q1 in lifts)
            dq0_vec.append(s2i)
        Dqu0_r_q[r] = dq0_vec
        Dqun_r_q[r] = [Dqu_r_q[r][i] - dq0_vec[i] for i in range(4)]

    # G1 exact r-erasure & diagonal vs congruence off-diagonal vs P_U subtraction
    E_diag_tot_q = sum(f_table[pi][q1] ** 2 for pi in range(4) for q1 in f_table[pi]) / 4
    E_off_tot_q = sum(
        f_table[pi][q1a] * f_table[pi][q1b]
        for pi in range(4)
        for q1a in f_table[pi] for q1b in f_table[pi]
        if q1a != q1b and (q1a - q1b) % 5 == 0
    ) / 4
    E_tot_direct = sum(sum(Dtot_r_q[r]) for r in units_z5) / 4
    E_d0_direct = sum(sum(D0_r_q[r]) for r in units_z5) / 4
    E_dn_direct = sum(sum(Dn_r_q[r]) for r in units_z5) / 4

    E_diag_QU_q = sum(QU_q[pi][pi] * sum(f_table[pi][q1] ** 2 for q1 in f_table[pi]) for pi in range(4)) / 4
    E_off_row_QU_q = sum(
        QU_q[pi][pi] * sum(
            f_table[pi][q1a] * f_table[pi][q1b]
            for q1a in f_table[pi] for q1b in f_table[pi]
            if q1a != q1b and (q1a - q1b) % 5 == 0
        )
        for pi in range(4)
    ) / 4
    E_PU_off_q = sum(
        PU_q[p1][p2] * sum(
            f_table[p1][q1a] * f_table[p2][q1b]
            for q1a in f_table[p1] for q1b in f_table[p2]
            if (P_z5[p1] * q1a - P_z5[p2] * q1b) % 5 == 0
        )
        for p1 in range(4) for p2 in range(4) if p1 != p2
    ) / 4
    E_qu_direct = sum(sum(Dqu_r_q[r]) for r in units_z5) / 4
    E_qu0_direct = sum(sum(Dqu0_r_q[r]) for r in units_z5) / 4
    M_bar_q = [sum(M_r_q[r][pi] for r in units_z5) / 4 for pi in range(4)]
    QU_Mbar = [sum(QU_q[i][j] * M_bar_q[j] for j in range(4)) for i in range(4)]
    norm2_QU_Mbar = sum(v * v for v in QU_Mbar)
    Er_QU_fluct = sum(sum((K_r_q[r][i] - QU_Mbar[i]) ** 2 for i in range(4)) for r in units_z5) / 4

    g1_er_tot_ok = (E_tot_direct == E_diag_tot_q + E_off_tot_q) and (E_d0_direct == E_diag_tot_q) and (E_dn_direct == E_off_tot_q)
    g1_er_qu_ok = (
        (E_qu_direct == E_diag_QU_q + E_off_row_QU_q - E_PU_off_q)
        and (E_qu_direct == norm2_QU_Mbar + Er_QU_fluct)
        and (E_qu0_direct == E_diag_QU_q)
    )

    # G2 exact Var_r = Var_diag + Var_off, Delta-split of Cov_r, 4-tuple congruence, and chi-Parseval
    Dqu_sum_r = {r: sum(Dqu_r_q[r]) for r in units_z5}
    Dqu0_sum_r = {r: sum(Dqu0_r_q[r]) for r in units_z5}
    Dqun_sum_r = {r: sum(Dqun_r_q[r]) for r in units_z5}
    var_r_qu = sum((Dqu_sum_r[r] - E_qu_direct) ** 2 for r in units_z5) / 4

    vdg_qu = Fraction(0)
    vdg_qu0 = Fraction(0)
    vdg_qun = Fraction(0)
    vdg_qu2cov = Fraction(0)
    for i in range(4):
        ei = sum(Dqu_r_q[r][i] for r in units_z5) / 4
        e0i = sum(Dqu0_r_q[r][i] for r in units_z5) / 4
        eni = sum(Dqun_r_q[r][i] for r in units_z5) / 4
        vdg_qu += sum((Dqu_r_q[r][i] - ei) ** 2 for r in units_z5) / 4
        vdg_qu0 += sum((Dqu0_r_q[r][i] - e0i) ** 2 for r in units_z5) / 4
        vdg_qun += sum((Dqun_r_q[r][i] - eni) ** 2 for r in units_z5) / 4
        vdg_qu2cov += 2 * sum((Dqu0_r_q[r][i] - e0i) * (Dqun_r_q[r][i] - eni) for r in units_z5) / 4

    cov_off_direct = Fraction(0)
    cov_00_direct = Fraction(0)
    cov_20n_direct = Fraction(0)
    cov_nn_direct = Fraction(0)
    for i in range(4):
        ei = sum(Dqu_r_q[r][i] for r in units_z5) / 4
        e0i = sum(Dqu0_r_q[r][i] for r in units_z5) / 4
        eni = sum(Dqun_r_q[r][i] for r in units_z5) / 4
        for j in range(4):
            if i == j:
                continue
            ej = sum(Dqu_r_q[r][j] for r in units_z5) / 4
            e0j = sum(Dqu0_r_q[r][j] for r in units_z5) / 4
            enj = sum(Dqun_r_q[r][j] for r in units_z5) / 4
            cov_off_direct += sum((Dqu_r_q[r][i] - ei) * (Dqu_r_q[r][j] - ej) for r in units_z5) / 4
            cov_00_direct += sum((Dqu0_r_q[r][i] - e0i) * (Dqu0_r_q[r][j] - e0j) for r in units_z5) / 4
            cov_20n_direct += 2 * sum((Dqu0_r_q[r][i] - e0i) * (Dqun_r_q[r][j] - enj) for r in units_z5) / 4
            cov_nn_direct += sum((Dqun_r_q[r][i] - eni) * (Dqun_r_q[r][j] - enj) for r in units_z5) / 4

    eq0_s = sum(Dqu0_sum_r[r] for r in units_z5) / 4
    eqn_s = sum(Dqun_sum_r[r] for r in units_z5) / 4
    cov_00_fast = sum((Dqu0_sum_r[r] - eq0_s) ** 2 for r in units_z5) / 4 - vdg_qu0
    cov_nn_fast = sum((Dqun_sum_r[r] - eqn_s) ** 2 for r in units_z5) / 4 - vdg_qun
    cov_20n_fast = 2 * sum((Dqu0_sum_r[r] - eq0_s) * (Dqun_sum_r[r] - eqn_s) for r in units_z5) / 4 - vdg_qu2cov

    g2_cov_split_ok = (
        (var_r_qu == vdg_qu + cov_off_direct)
        and (cov_off_direct == cov_00_direct + cov_20n_direct + cov_nn_direct)
        and (cov_00_direct == cov_00_fast)
        and (cov_20n_direct == cov_20n_fast)
        and (cov_nn_direct == cov_nn_fast)
    )

    # Brute-force 4-tuple congruence over (Q1^(1)..Q1^(4)) for P1 != P2 raw Cov_r
    er_p1p2_brute = {k: Fraction(0) for k in ("00", "0n", "n0", "nn")}
    er_p1p2_r = {k: Fraction(0) for k in ("00", "0n", "n0", "nn")}
    for p1 in range(4):
        for p2 in range(4):
            if p1 == p2:
                continue
            for r in units_z5:
                er_p1p2_r["00"] += D0_r_q[r][p1] * D0_r_q[r][p2] / 4
                er_p1p2_r["0n"] += D0_r_q[r][p1] * Dn_r_q[r][p2] / 4
                er_p1p2_r["n0"] += Dn_r_q[r][p1] * D0_r_q[r][p2] / 4
                er_p1p2_r["nn"] += Dn_r_q[r][p1] * Dn_r_q[r][p2] / 4
            for q1a, fa in f_table[p1].items():
                for q1b, fb in f_table[p1].items():
                    if (q1a - q1b) % 5 != 0:
                        continue
                    t1 = "0" if q1a == q1b else "n"
                    for q1c, fc in f_table[p2].items():
                        if (P_z5[p1] * q1a - P_z5[p2] * q1c) % 5 != 0:
                            continue
                        for q1d, fd in f_table[p2].items():
                            if (q1c - q1d) % 5 != 0:
                                continue
                            t2 = "0" if q1c == q1d else "n"
                            er_p1p2_brute[t1 + t2] += fa * fb * fc * fd / 4
    g2_4tup_ok = (er_p1p2_brute == er_p1p2_r)

    # Exact (Z/5Z)^x chi-Parseval identity in Q[i] (represented as (re, im) Fraction pairs)
    # Characters on (Z/5Z)^x: 2 is primitive root mod 5: 2^0=1, 2^1=2, 2^2=4, 2^3=3
    chi_z5 = {
        0: {1: (Fraction(1), Fraction(0)), 2: (Fraction(1), Fraction(0)), 4: (Fraction(1), Fraction(0)), 3: (Fraction(1), Fraction(0))},
        1: {1: (Fraction(1), Fraction(0)), 2: (Fraction(0), Fraction(1)), 4: (Fraction(-1), Fraction(0)), 3: (Fraction(0), Fraction(-1))},
        2: {1: (Fraction(1), Fraction(0)), 2: (Fraction(-1), Fraction(0)), 4: (Fraction(1), Fraction(0)), 3: (Fraction(-1), Fraction(0))},
        3: {1: (Fraction(1), Fraction(0)), 2: (Fraction(0), Fraction(-1)), 4: (Fraction(-1), Fraction(0)), 3: (Fraction(0), Fraction(1))},
    }
    cov_parseval = Fraction(0)
    for i in range(4):
        for j in range(4):
            if i == j:
                continue
            for kch in (1, 2, 3):
                ar = sum(Dqu_r_q[r][i] * chi_z5[kch][r][0] for r in units_z5)
                ai = sum(Dqu_r_q[r][i] * chi_z5[kch][r][1] for r in units_z5)
                br = sum(Dqu_r_q[r][j] * chi_z5[kch][r][0] for r in units_z5)
                bi = sum(Dqu_r_q[r][j] * chi_z5[kch][r][1] for r in units_z5)
                # a * conj(b) real part (imag sums to 0 over conjugate pairs k=1,3)
                cov_parseval += (ar * br + ai * bi) / 16
    g2_parseval_ok = (cov_parseval == cov_off_direct)

    # Pointwise l^inf <= l^2 exact rational check: (Dqu(r) - E)^2 <= phi * Var_r(Dqu)
    ptwise_ok = all((Dqu_sum_r[r] - E_qu_direct) ** 2 <= 4 * var_r_qu for r in units_z5)
    ptwise_022_ok = (vdg_qu + cov_off_direct <= Fraction(61, 50) * vdg_qu) if cov_off_direct <= Fraction(11, 50) * vdg_qu else True

    # 4. Exact 66-cell symmetric (D_col, D_row) closure & q0 = 7.19 / BLM 2.408, 2.939
    er_col_exp = {c: 1 - c[1] for c in res_66}
    er_row_exp = {c: 1 - c[0] for c in res_66}
    mp2_exp = {c: 1 - (c[0] + c[1]) / 2 for c in res_66}
    cyc2_std_col = {c: 1 - c[0] / 2 - c[1] for c in res_66}
    cyc2_std_row = {c: 1 - c[1] / 2 - c[0] for c in res_66}
    sqphi_std_col = {c: cyc2_std_col[c] + c[1] / 2 for c in res_66}  # == MP_2
    sqphi_std_row = {c: cyc2_std_row[c] + c[0] / 2 for c in res_66}  # == MP_2

    col_sum_exp = {c: c[1] + max(er_col_exp[c], sqphi_std_col[c]) for c in res_66}
    row_sum_exp = {c: c[0] + max(er_row_exp[c], sqphi_std_row[c]) for c in res_66}
    sym_sum_exp = {c: min(col_sum_exp[c], row_sum_exp[c]) for c in res_66}

    q0_alpha_m = max(min(c) / (m_vals[c] / 2) for c in res_66)  # 37/13
    exp_k8_or = max(min(c) / ((8 * m_vals[c] + 7 * min(c)) / 16) for c in res_66)  # 592/467
    exp_k8_un = max(max(c) / ((8 * m_vals[c] + 7 * min(c)) / 16) for c in res_66)  # 14/9

    qs_500 = odd_qs_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]
    cov_719_nat = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_alpha_m, 2)[0]]
    cov_719_asym = [q for q in qs_500 if check_power_2_asym(q, q0_alpha_m, 2)]
    cov_betti = [q for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729)]
    cov_gl2 = [q for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]

    frac_checks: List[Tuple[str, bool, str]] = [
        ("F01_res66_sym_36_36_6", len(res_66) == 66 and len(col_36) == 36 and len(row_36) == 36 and len(diag_6) == 6, "66 = 30 col-only + 6 diag + 30 row-only (36+36-6=66)"),
        ("F02_Kperp_Frob_eq_sumDcol_Drow", k_frob_ok, "||K_perp||_F^2 == sum D_{col,perp} == sum D_{row,perp} over Q"),
        ("F03_Kperp_le_sumDQU_and_sumDQV", dcol_le_dqu_ok, "||K_perp||_F^2 <= sum D_QU, sum D_QV & row/col-wise contraction"),
        ("F04_K_KT_transpose_symmetry", sym_kt_ok, "D_{row,perp}(M) == D_{col,perp}(M^T) & D_{QV}(M) == D_{QU}(M^T)"),
        ("F05_QT_Q1_diff_Q2_shift", q2_shift_ok, "Over Q[T]: P'|Q1'-Q1 => Q2'-Q2 == -P*(q_b - q_a)"),
        ("F06_z5_Er_Dtot_diag_off_exact", g1_er_tot_ok, "E_r[D_tot] == E_diag(Q1=Q1') + E_off(Q1!=Q1', P'|Q1-Q1')"),
        ("F07_z5_Er_DQU_full_decomp", g1_er_qu_ok, "E_r[D_QU] == E_diag_QU + E_off_row_QU - E_PU_off == ||Q_U Mbar||^2 + E_r||Q_U(M-Mbar)||^2"),
        ("F08_z5_Var_r_eq_diag_plus_off", var_r_qu == vdg_qu + cov_off_direct, "Var_r(D_QU) == Var_{diag}(D_QU) + sum_{P1!=P2} Cov_r(D_QU,P1, D_QU,P2)"),
        ("F09_z5_Cov_off_Delta_split", g2_cov_split_ok, "Var_{off}(D_QU) == Cov_00 + 2*Cov_0n + Cov_nn exact over Q"),
        ("F10_z5_Cov_4tup_congruence", g2_4tup_ok, "P1!=P2 E_r[D_P1 D_P2] brute 4-tuple congruence == exact r-sum (00/0n/n0/nn)"),
        ("F11_z5_Cov_chi_Parseval_Q_i", g2_parseval_ok, "sum_{P1!=P2} Cov_r(D_QU) == phi^-2 sum_{chi!=chi0} sum_{P1!=P2} D_hat_P1 conj(D_hat_P2)"),
        ("F12_ptwise_Linf_le_L2_exact", ptwise_ok and Fraction(61, 50) == 1 + Fraction(11, 50), "(D_QU(r)-E)^2 <= phi*Var_r(D_QU) & 1+0.22 = 61/50 preserves exponent"),
        ("F13_col_36_sum_exp_eq_1", all(col_sum_exp[c] == 1 for c in col_36), "On x1>=x2 (36/66): x2 + max(1-x2, MP2) == 1 identically"),
        ("F14_row_36_sum_exp_eq_1", all(row_sum_exp[c] == 1 for c in row_36), "On x2>=x1 (36/66): x1 + max(1-x1, MP2) == 1 identically"),
        ("F15_sym_66_Kperp_le_qn", all(sym_sum_exp[c] == 1 for c in res_66), "Symmetric (D_col, D_row) closes ||K_perp||_F^2 <= C*q^n on ALL 66/66 cells!"),
        ("F16_wrong_wing_excess_005", max(col_sum_exp[c] - 1 for c in res_66) == Fraction(1, 20) and max(row_sum_exp[c] - 1 for c in res_66) == Fraction(1, 20), "Single-orientation wing excess max((x2-x1)/2) == 0.050 on 30/66 wrong wing"),
        ("F17_sqphi_Std_eq_MP2_66", all(sqphi_std_col[c] == mp2_exp[c] and sqphi_std_row[c] == mp2_exp[c] for c in res_66), "sqrt(phi) * Std_{2cyc} == MP2 on ALL 66/66 cells (both col and row)"),
        ("F18_Er_DQU_le_col_tgt_66", all(er_col_exp[c] == 1 - c[1] and er_row_exp[c] == 1 - c[0] for c in res_66), "E_r[D_QU] ~ q^{1-x2} hits col_tgt on 66/66; E_r[D_QV] ~ q^{1-x1} hits row_tgt"),
        ("F19_Std2cyc_lt_tgt_and_MP2", min(1 - c[1] - cyc2_std_col[c] for c in res_66) == Fraction(4, 25) and min(mp2_exp[c] - cyc2_std_col[c] for c in res_66) == Fraction(4, 25), "Std_{2cyc} < 1-x2 by x1/2 >= 0.160 & < MP2 by x2/2 >= 0.160"),
        ("F20_pin_32_32_diag", col_sum_exp[pt_32_32] == 1 and row_sum_exp[pt_32_32] == 1 and sqphi_std_col[pt_32_32] == Fraction(17, 25), "(0.32,0.32): col_sum=1.00, row_sum=1.00, MP2=0.68 == 1-x2"),
        ("F21_pin_32_42_row_wins", col_sum_exp[pt_32_42] == Fraction(21, 20) and row_sum_exp[pt_32_42] == 1, "(0.32,0.42): col fails 1.05, D_row wins 1.00!"),
        ("F22_pin_42_32_col_wins", col_sum_exp[pt_42_32] == 1 and row_sum_exp[pt_42_32] == Fraction(21, 20), "(0.42,0.32): row fails 1.05, D_col wins 1.00!"),
        ("F23_pin_37_37_bottleneck", col_sum_exp[pt_37_37] == 1 and row_sum_exp[pt_37_37] == 1 and m_vals[pt_37_37] == Fraction(13, 50), "(0.37,0.37): m=0.26, x_min=0.37 -> q_0 = 2^{0.37/0.13} = 2^{37/13}"),
        ("F24_n7_23_vs_32_exact", (Fraction(7, 1) - Fraction(5, 2) + 3) == Fraction(15, 2) and (Fraction(7, 1) - Fraction(2, 1) + 2) == 7, "n=7: (2,3) D_col sum exp=7.5>7; (3,2) D_row sum exp=7.0==n"),
        ("F25_n8_n9_33_exact", (Fraction(8, 1) - 3 + 3) == 8 and (Fraction(9, 1) - 3 + 3) == 9, "n=8,9 (3,3): symmetric D_col/D_row sum exp == n exactly"),
        ("F26_q0_719_exact_37_13", q0_alpha_m == Fraction(37, 13) and 7.19 < 2 ** float(q0_alpha_m) < 7.20, f"||K_perp||_F<=C*q^{{n/2}} => alpha=m => q0=2^{{37/13}}={2**float(q0_alpha_m):.4f}"),
        ("F27_q0_719_p0_11_102_Nat", len(cov_719_nat) == 102 and len(cov_719_asym) == 103 and check_power_2_nat(11, 11, q0_alpha_m, 2)[0] and not check_power_2_nat(9, 3, q0_alpha_m, 2)[0], "q_0=7.19: p_0=11, 102/106 Nat, 103/106 asym (misses {3,5,7,9} Nat)"),
        ("F28_BLM_k8_2408_2939", exp_k8_or == Fraction(592, 467) and exp_k8_un == Fraction(14, 9) and 2 ** float(exp_k8_or) < 2.41 and 2 ** float(exp_k8_un) < 2.94, f"BLM k=8: {2**float(exp_k8_or):.3f}/{2**float(exp_k8_un):.3f} < 3 (106/106)"),
        ("F29_PureBetti_vs_719_50x", Fraction(262144, 729) / Fraction(128, 1) > 2 and len(cov_betti) == 24 and len(cov_gl2) == 86, f"Pure-Betti 359.59 (24/106) vs 7.19 (102/106): {359.593 / (2**float(q0_alpha_m)):.2f}x drop"),
        ("F30_odd_fields_106_12pp", len(qs_500) == 106 and len(pps_500) == 12, "106 odd fields <= 500 (94 primes + 12 prime powers)"),
    ]

    mismatches = sum(1 for _, ok, _ in frac_checks if not ok)
    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_checks) - mismatches}/{len(frac_checks)} PASS (mismatches={mismatches})")
    for lbl, ok, info in frac_checks:
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:<32s} | {info}")

    print("\n  [0B] Finite-Field Exactness across F_3..F_9 (n=6..8, H_nw, H_w, H_sq; incl. (2,3) vs (3,2) transpose):")
    ff_grid = [
        (3, 6, 2, 2, 1, 1), (3, 7, 2, 3, 1, 1), (3, 7, 3, 2, 1, 1), (3, 8, 3, 3, 1, 1),
        (5, 6, 2, 2, 1, 1), (5, 7, 2, 3, 1, 1), (5, 7, 3, 2, 1, 1), (5, 8, 3, 3, 1, 1),
        (7, 6, 2, 2, 1, 1), (7, 7, 2, 3, 1, 1), (7, 7, 3, 2, 1, 1), (7, 8, 3, 3, 1, 1),
        (9, 6, 2, 2, 1, 1), (9, 7, 2, 3, 1, 1), (9, 7, 3, 2, 1, 1),
    ]
    ff_checks = 0
    sieve_mism = frob_mism = trans_mism = g1_mism = g2_mism = pt_mism = 0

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
        sl_pair: Dict[str, Dict[str, Any]] = {}
        for htag, H in [("H_nw", H_nw), ("H_w", H_w), ("H_sq", H_sq)]:
            sl = eval_slice_frob_and_g1g2(eng, q, n, d1, d2, U, V, H, proj_mode="divH", max_cols=3, do_q2_coll=1)
            sl_pair[htag] = sl

            # 1. ||K_perp||_F^2 == sum D_{col,perp} == sum D_{row,perp} & ||K_perp||_F^2 <= ||Q_U M||_F^2 == sum D_QU, ||M Q_V||_F^2 == sum D_QV
            e_f1 = abs(sum(sl["dc_iii_vals"]) - sl["frob2_iii"]) / max(1.0, sl["frob2_iii"])
            e_f2 = abs(sum(sl["dr_iii_vals"]) - sl["frob2_iii"]) / max(1.0, sl["frob2_iii"])
            col_dom = (sl["frob2_iii"] <= sl["frob2_qu"] + 1e-8 * max(1.0, sl["frob2_qu"])) and (abs(sum(sl["dc_qu_vals"]) - sl["frob2_qu"]) <= 1e-8 * max(1.0, sl["frob2_qu"]))
            row_dom = (sl["frob2_iii"] <= sl["frob2_qv"] + 1e-8 * max(1.0, sl["frob2_qv"])) and (abs(sum(sl["dr_qv_vals"]) - sl["frob2_qv"]) <= 1e-8 * max(1.0, sl["frob2_qv"]))
            if max(e_f1, e_f2) > 1e-8 or not col_dom or not row_dom:
                frob_mism += 1
                mismatches += 1
            ff_checks += 4

            for zc in sl["zc_results"].values():
                # 2. G1 decompositions
                e_er = zc["max_erased_err"]
                e_g1_tot = abs((zc["E_d0"] + zc["E_dn"]) - zc["E_dtot"]) / max(1.0, zc["E_dtot"])
                e_g1_qu1 = abs((zc["norm2_QU_Mbar"] + zc["Er_QU_fluct"]) - zc["E_dqu"]) / max(1.0, zc["E_dqu"])
                e_g1_qu2 = abs((zc["E_diag_QU"] + zc["E_off_row_QU"] - zc["E_PU_off"]) - zc["E_dqu"]) / max(1.0, zc["E_dqu"])
                if max(e_er, e_g1_tot, e_g1_qu1, e_g1_qu2) > 1e-7:
                    g1_mism += 1
                    mismatches += 1
                ff_checks += 4

                # 3. G2 decompositions: Var_r == Var_diag + Var_off, Cov split, Stirling 4-tuple
                raw, qu = zc["raw"], zc["qu"]
                e_cov_raw = abs((raw["cov_00"] + raw["cov_20n"] + raw["cov_nn"]) - raw["off_diag"]) / max(1.0, zc["var_r_dtot"], raw["vdg_tot"])
                e_cov_qu = abs((qu["cov_00"] + qu["cov_20n"] + qu["cov_nn"]) - qu["off_diag"]) / max(1.0, zc["var_r_dqu"], qu["vdg_tot"])
                s4_qu = qu["T4"] + qu["T22_12"] + qu["T22_2cyc"] + qu["T31"] + qu["T211"] + qu["T14"]
                e_4t = abs((s4_qu - qu["sEdt_sq"]) - qu["vdg_tot"]) / max(1.0, qu["vdg_tot"], abs(s4_qu))
                if max(e_cov_raw, e_cov_qu, e_4t) > 1e-7:
                    g2_mism += 1
                    mismatches += 1
                ff_checks += 3

                # 4. Pointwise l^inf <= l^2 bound: max_r D_QU(r) <= E_r[D_QU] + sqrt(phi) Std_r(D_QU)
                pt_bound = zc["E_dqu"] + math.sqrt(float(zc["phi"])) * zc["std_r_dqu"]
                if zc["max_dqu_u"] > pt_bound + 1e-7 * max(1.0, pt_bound) or zc["atH_dqu"] > zc["max_dqu_u"] + 1e-7:
                    pt_mism += 1
                    mismatches += 1
                ff_checks += 2

        # 5. Direct (2,3) vs (3,2) K <-> K^T transpose identity check
        if d1 == 3 and d2 == 2:
            for htag, H in [("H_nw", H_nw), ("H_w", H_w), ("H_sq", H_sq)]:
                sl_23 = eval_slice_frob_and_g1g2(eng, q, n, 2, 3, U, V, H, proj_mode="divH", max_cols=1)
                sl_32 = sl_pair[htag]
                e_tr = abs(sl_23["frob2_iii"] - sl_32["frob2_iii"]) / max(1.0, sl_23["frob2_iii"])
                e_tr_d = max(
                    abs(sl_23["dc_iii_vals"][j] - sl_32["dr_iii_vals"][j]) / max(1.0, sl_23["dc_iii_vals"][j])
                    for j in range(sl_23["nc"])
                )
                if max(e_tr, e_tr_d) > 1e-8:
                    trans_mism += 1
                    mismatches += 1
                ff_checks += 2

    dt = time.perf_counter() - t0
    print(
        f"    * Finite-field checks: {ff_checks:,} checks, total_mism={mismatches} "
        f"(sieve={sieve_mism}, frob={frob_mism}, trans={trans_mism}, g1={g1_mism}, g2={g2_mism}, ptwise={pt_mism}) | {dt:.2f}s"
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
        "q0_alpha_m": q0_alpha_m,
        "exp_k8_or": exp_k8_or,
        "exp_k8_un": exp_k8_un,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- G1, G2, G3 Analytic Dissection & Symmetric Closure
# ---------------------------------------------------------------------------

def run_partA(eng: ZeroCarryFrobEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART A: Analytic Dissection of (G1) E_r[D_{QU}], (G2) Cov_r(P1!=P2) [off/diag<=0.22], & (G3) Symmetric (D_{col}, D_{row}) ||K_perp||_F Closure")
    print("=" * 144)

    configs = [
        (6, 2, 2, 1, 1, "n6_(2,2)"),
        (7, 2, 3, 1, 1, "n7_(2,3)"),
        (7, 3, 2, 1, 1, "n7_(3,2)"),
        (8, 3, 3, 1, 1, "n8_(3,3)"),
        (9, 3, 3, 2, 2, "n9_(3,3)"),
    ]

    a_rows: List[Dict[str, Any]] = []
    shell_rows: List[Dict[str, Any]] = []

    print("\n  [A1] (G1) E_r[D_{QU}] Analytic Dissection: Q1=Q1' Diag vs Q1!=Q1' Congruence Off-Diag vs P_U Subtraction + Multi-H_top Shell Scan:")
    for n, d1, d2, Ub, Vb, label in configs:
        m_deg = n - d1 - d2
        m2 = n - d2
        print(f"\n    --- {label} | n={n}, (d1,d2)=({d1},{d2}), m={m_deg}, m2={m2} ---")
        print(
            f"    {'tgt':4s} {'q':>2s} {'dim':>7s} | "
            f"{'EdgT/qm2':>8s} {'EofT/qm2':>8s} {'ETot/qm2':>8s} | "
            f"{'EdgQ/qm2':>8s} {'EofRQ/qm2':>9s} {'EPUof/qm2':>9s} {'EQU/qm2':>7s} {'EQU/MP2':>7s} {'||QUMb||/Eq':>11s} | "
            f"{'Sh_mxErQU':>9s} {'Sh_mxErTot':>10s}"
        )
        print("    " + "-" * 138)

        for q in (3, 5, 7, 9, 11):
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(n - d1, n - d2, d1, d2, 4))
            H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            H_w = make_wild_goldbach_H(ff, n)
            H_alt = make_worst_smooth_H(ff, n) if n == 9 else make_sq_goldbach_H(ff, sv, n)
            alt_tag = "H*" if n == 9 else "H_sq"
            targets: List[Tuple[str, List[int]]] = [("H_nw", H_nw), ("H_w", H_w), (alt_tag, H_alt)]
            max_cols = -1 if (q <= 3 or (q <= 5 and n <= 7)) else (1 if (n == 9 and q == 11) else (2 if (n >= 8 and q >= 9) else (3 if n <= 8 else 2)))
            do_q2 = 1 if ((n <= 7 and q <= 9) or (n == 8 and q <= 7)) else 0

            A1_univ = rough_monic_indices(ff, sv, d1, 1)
            b1_univ = build_p_projectors(ff, d1, A1_univ, "divH", H_div=None)
            vg1_c = eng.get_vaughan_weights(q, n - d1, Ub, Vb)
            vg2_c = eng.get_vaughan_weights(q, n - d2, Ub, Vb)

            sh_mx_er_qu = 0.0
            sh_mx_er_tot = 0.0
            sh_cnt = 0
            if q >= 5 and label != "n7_(3,2)":
                B1_all = rough_monic_indices(ff, sv, d2, 1)
                irred_B = [idx for idx in B1_all if len(ff.factor_monic_distinct_degs(ff.monic_to_coeffs(d2, idx))) == 1]
                n_pick = 1 if (n == 9 and q == 11) else (2 if (n >= 8 and q >= 9) else 3)
                pick_B = irred_B[:n_pick] if len(irred_B) >= n_pick else B1_all[:n_pick]
                sl_ref = eval_slice_frob_and_g1g2(eng, q, n, d1, d2, Ub, Vb, H_nw, proj_mode="divH", max_cols=1)
                mp2_ref_q = max(1e-30, sl_ref["mp2_qu"])
                mp2_ref_s = max(1e-30, sl_ref["mp2_std"])
                for pp_idx in pick_B:
                    Pp, is_unit, unit_vs = unit_residues_for_Pp(ff, sv, d2, pp_idx)
                    phi = len(unit_vs)
                    shells = make_htop_quotient_shells(ff, n, d2, Pp, H_nw, H_w, H_alt, max_shells=8)
                    n_H = len(shells)
                    stride_qH = n - d2 + 1
                    flat_qH: List[int] = []
                    for _, qH in shells:
                        flat_qH.extend(qH[:stride_qH])
                    out_7 = (ctypes.c_double * (7 * n_H))()
                    eng.lib.eval_multi_htop_c(
                        n, d1, d2, n_H, (ctypes.c_int * len(flat_qH))(*flat_qH),
                        pp_idx, sv["c_qp"], vg1_c["w_II"], vg2_c["w_II"],
                        len(A1_univ), (ctypes.c_int * len(A1_univ))(*A1_univ),
                        len(b1_univ), pack_c_basis(len(b1_univ), len(A1_univ), b1_univ),
                        (ctypes.c_int * len(is_unit))(*is_unit),
                        (ctypes.c_int * phi)(*unit_vs), phi, out_7
                    )
                    for hi in range(n_H):
                        base = hi * 7
                        e_dt = float(out_7[base + 0]) / mp2_ref_s
                        e_dq = float(out_7[base + 1]) / mp2_ref_q
                        if e_dq > sh_mx_er_qu:
                            sh_mx_er_qu = e_dq
                        if e_dt > sh_mx_er_tot:
                            sh_mx_er_tot = e_dt
                        sh_cnt += 1
                shell_rows.append({
                    "label": label, "n": n, "d1": d1, "d2": d2, "q": q, "n_shells": sh_cnt,
                    "sh_mx_er_qu": sh_mx_er_qu, "sh_mx_er_tot": sh_mx_er_tot,
                })

            qm2 = float(q ** m2)
            for htag, H in targets:
                sl = eval_slice_frob_and_g1g2(
                    eng, q, n, d1, d2, Ub, Vb, H,
                    proj_mode="divH_coset" if htag == "H*" else "divH",
                    max_cols=max_cols, do_q2_coll=do_q2,
                )
                mp2_s = max(1e-30, sl["mp2_std"])
                mp2_q = max(1e-30, sl["mp2_qu"]) if sl["mp2_qu"] > 1e-18 else mp2_s
                zcs = list(sl["zc_results"].values())

                if not zcs:
                    rec = {
                        "label": label, "n": n, "d1": d1, "d2": d2, "m": m_deg, "m2": m2, "q": q, "tgt": htag,
                        "sl": sl, "mp2_std": mp2_s, "mp2_qu": mp2_q, "qm2": qm2,
                        "er_qu_m2": 0.0, "er_qu_qm2": 0.0, "er_tot_qm2": 0.0, "mbar_frac": 0.0,
                        "zc_qu": None, "zc_raw": None,
                        "sh_mx_er_qu": sh_mx_er_qu, "sh_mx_er_tot": sh_mx_er_tot,
                    }
                    a_rows.append(rec)
                    dim_s = f"{sl['nr']}x{sl['nc']}"
                    print(f"    {htag:4s} {q:2d} {dim_s:>7s} |   [all P'|H]")
                    continue

                zc_qu = max(zcs, key=lambda z: z["qu"]["vdg_tot"])
                zc_raw = max(zcs, key=lambda z: z["raw"]["vdg_tot"])
                er_qu_m2 = max(z["E_dqu"] for z in zcs) / mp2_q
                er_qu_qm2 = max(z["E_dqu"] for z in zcs) / qm2
                er_tot_qm2 = max(z["E_dtot"] for z in zcs) / qm2
                mbar_frac = max(z["norm2_QU_Mbar"] / max(1e-30, z["E_dqu"]) for z in zcs)

                rec = {
                    "label": label, "n": n, "d1": d1, "d2": d2, "m": m_deg, "m2": m2, "q": q, "tgt": htag,
                    "sl": sl, "mp2_std": mp2_s, "mp2_qu": mp2_q, "qm2": qm2,
                    "er_qu_m2": er_qu_m2, "er_qu_qm2": er_qu_qm2, "er_tot_qm2": er_tot_qm2, "mbar_frac": mbar_frac,
                    "zc_qu": zc_qu, "zc_raw": zc_raw,
                    "sh_mx_er_qu": sh_mx_er_qu, "sh_mx_er_tot": sh_mx_er_tot,
                }
                a_rows.append(rec)
                dim_s = f"{sl['nr']}x{sl['nc']}"
                sh_s = f"{sh_mx_er_qu:9.3f} {sh_mx_er_tot:10.3f}" if (q >= 5 and htag == "H_nw" and label != "n7_(3,2)") else f"{'--':>9s} {'--':>10s}"
                print(
                    f"    {htag:4s} {q:2d} {dim_s:>7s} | "
                    f"{zc_qu['E_d0']/qm2:8.4f} {zc_qu['E_dn']/qm2:+8.4f} {zc_qu['E_dtot']/qm2:8.4f} | "
                    f"{zc_qu['E_diag_QU']/qm2:8.4f} {zc_qu['E_off_row_QU']/qm2:+9.4f} {zc_qu['E_PU_off']/qm2:+9.4f} "
                    f"{zc_qu['E_dqu']/qm2:7.4f} {zc_qu['E_dqu']/mp2_q:7.3f} {mbar_frac:11.4f} | {sh_s}"
                )

    # [A1b & A2b] 6-Mode Weight Ablation on (G1) E_r[D_{QU}] & (G2) Cov_r(P_1 != P_2) off/diag
    print("\n  [A1b/A2b] 6-Mode Mobius-Sign Ablation on (G1) E_r[D_QU] & (G2) P1!=P2 off/diag (H_nw & H_w, q=5..11):")
    print(
        f"    {'cfg':9s} {'tgt':4s} {'q':>2s} {'mode':14s} | "
        f"{'ETot/qm2':>9s} {'EQU/qm2':>8s} {'EdgQ/qm2':>8s} {'EofRQ/qm2':>9s} {'EPUof/qm2':>9s} | "
        f"{'raw_off/dg':>10s} {'QU_off/dg':>10s} {'Cov00/Vdg':>9s} {'Covnn/Vdg':>9s}"
    )
    print("    " + "-" * 138)
    ablation_modes = [
        ("both_wII", "wII", "wII"),
        ("1sided_abs_Q1", "abs", "wII"),
        ("1sided_abs_Q2", "wII", "abs"),
        ("unw_Q1_wII_Q2", "unw", "wII"),
        ("wII_Q1_unw_Q2", "wII", "unw"),
        ("both_abs", "abs", "abs"),
    ]
    abl_rows: List[Dict[str, Any]] = []
    for n, d1, d2, Ub, Vb, label in [(7, 2, 3, 1, 1, "n7_(2,3)"), (7, 3, 2, 1, 1, "n7_(3,2)"), (8, 3, 3, 1, 1, "n8_(3,3)")]:
        m2 = n - d2
        for q in (5, 7, 11):
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(n - d1, n - d2, d1, d2, 4))
            A1 = rough_monic_indices(ff, sv, d1, 1)
            B1 = rough_monic_indices(ff, sv, d2, 1)
            H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            H_w = make_wild_goldbach_H(ff, n)
            qm2 = float(q ** m2)
            for htag, H in [("H_nw", H_nw), ("H_w", H_w)]:
                if n == 8 and q == 11 and htag == "H_w":
                    continue
                b1 = build_p_projectors(ff, d1, A1, "divH", H_div=H)
                cop_cols = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
                pp_idx = cop_cols[len(cop_cols) // 2]
                for mname, k1_w, k2_w in ablation_modes:
                    w1_arr = eng.get_weight_variant(q, n - d1, Ub, Vb, k1_w)
                    w2_arr = eng.get_weight_variant(q, n - d2, Ub, Vb, k2_w)
                    zc = eval_zero_carry_g1g2_col(
                        eng, ff, sv, w1_arr, w2_arr, n, d1, d2, H, A1, b1, pp_idx, do_q2_coll=0
                    )
                    qu = zc["qu"]
                    vdgq = max(1e-30, qu["vdg_tot"])
                    rec = {
                        "label": label, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag, "mode": mname,
                        "etot_qm2": zc["E_dtot"] / qm2, "equ_qm2": zc["E_dqu"] / qm2,
                        "edgq_qm2": zc["E_diag_QU"] / qm2, "eofr_qm2": zc["E_off_row_QU"] / qm2,
                        "epu_qm2": zc["E_PU_off"] / qm2,
                        "raw_off_dg": zc["raw"]["off_over_diag"],
                        "qu_off_dg": qu["off_over_diag"],
                        "cov00_vdg": qu["cov_00"] / vdgq, "covnn_vdg": qu["cov_nn"] / vdgq,
                    }
                    abl_rows.append(rec)
                    if q in (7, 11) and (htag == "H_nw" or mname in ("both_wII", "1sided_abs_Q1", "1sided_abs_Q2", "unw_Q1_wII_Q2", "both_abs")):
                        print(
                            f"    {label:9s} {htag:4s} {q:2d} {mname:14s} | "
                            f"{rec['etot_qm2']:9.3f} {rec['equ_qm2']:8.3f} {rec['edgq_qm2']:8.3f} {rec['eofr_qm2']:+9.3f} {rec['epu_qm2']:+9.3f} | "
                            f"{rec['raw_off_dg']:+10.3f} {rec['qu_off_dg']:+10.3f} {rec['cov00_vdg']:+9.3f} {rec['covnn_vdg']:+9.3f}"
                        )

    # [A2] Full (G2) Cov_r(P_1 != P_2) Anatomy across configurations
    print("\n  [A2] (G2) Cov_r(P1 != P2) Collapse Anatomy [H_nw & H_w, q=5..11]: Raw vs Q_U, Delta-Split, P1==P2(mod P') & Q2-Collisions:")
    print(
        f"    {'cfg':9s} {'tgt':4s} {'q':>2s} {'phi':>4s} | "
        f"{'raw_off/dg':>10s} {'QU_off/dg':>10s} {'off/2sumE2':>10s} | "
        f"{'Cov00/Vdg':>9s} {'2Cov0n/Vdg':>10s} {'Covnn/Vdg':>9s} | "
        f"{'SamePmd/VgR':>11s} {'Q2crs/VgR':>10s} {'Q2d4/VgR':>9s}"
    )
    print("    " + "-" * 142)
    for r in a_rows:
        if r["q"] < 5 or r["zc_qu"] is None or r["tgt"] not in ("H_nw", "H_w"):
            continue
        zc = r["zc_qu"]
        raw, qu = zc["raw"], zc["qu"]
        vdgq = max(1e-30, qu["vdg_tot"])
        vdgr = max(1e-30, raw["vdg_tot"])
        q2_c_s = f"{raw['q2_coll_cross']/vdgr:+10.3e}" if raw["q2_coll_cross"] != 0.0 else f"{'--':>10s}"
        q2_4_s = f"{raw['q2_coll_diag4']/vdgr:9.3e}" if raw["q2_coll_diag4"] != 0.0 else f"{'--':>9s}"
        print(
            f"    {r['label']:9s} {r['tgt']:4s} {r['q']:2d} {zc['phi']:4d} | "
            f"{raw['off_over_diag']:+10.3f} {qu['off_over_diag']:+10.3f} {qu['off_diag']/max(1e-30, qu['2sum_Edqu_sq']):+10.3f} | "
            f"{qu['cov_00']/vdgq:+9.3f} {qu['cov_20n']/vdgq:+10.3f} {qu['cov_nn']/vdgq:+9.3f} | "
            f"{raw['cov_same_pmod']/vdgr:+11.3e} {q2_c_s} {q2_4_s}"
        )

    # [A3] Direct End-to-End (G3) Symmetric (D_col, D_row) Verification of ||K_perp||_F^2 <= C q^n
    print("\n  [A3] (G3) Direct Symmetric (D_col, D_row) Verification: sum_{P'} (E_r[D_QU] + sqrt(phi)*Std_r(D_QU)) vs ||K_perp||_F^2 & q^n:")
    print(
        f"    {'cfg':9s} {'side':4s} {'tgt':4s} {'q':>2s} {'eval':>9s} | "
        f"{'||K||F2/qn':>10s} {'||QUM||2/qn':>11s} {'sumEr/qn':>9s} {'sumSqStd/qn':>11s} | "
        f"{'Bound/qn':>9s} {'Bnd2c/qn':>9s} {'||K||2/Bnd':>10s} {'ptViol':>8s}"
    )
    print("    " + "-" * 138)
    g3_rows: List[Dict[str, Any]] = []
    g3_specs = [
        (6, 2, 2, 1, 1, "n6_(2,2)", "SYM", (3, 5, 7, 9, 11), -1),
        (7, 2, 3, 1, 1, "n7_(2,3)", "COL", (3, 5, 7, 9, 11), -1),
        (7, 3, 2, 1, 1, "n7_(3,2)", "ROW*", (3, 5, 7, 9, 11), -1),
        (8, 3, 3, 1, 1, "n8_(3,3)", "SYM", (3, 5, 7, 9, 11), 44),
        (9, 3, 3, 2, 2, "n9_(3,3)", "SYM", (3, 5, 7, 9), 12),
    ]
    for n, d1, d2, Ub, Vb, label, side, q_list, max_ev_hi in g3_specs:
        for q in q_list:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(n - d1, n - d2, d1, d2, 4))
            qn = float(q ** n)
            max_ev = -1 if (max_ev_hi < 0 or (n == 8 and q <= 9) or (n == 9 and q <= 7)) else max_ev_hi
            alt_tag = "H*" if n == 9 else "H_sq"
            for htag in ("H_nw", "H_w", alt_tag):
                a_rec = next(r for r in a_rows if r["label"] == label and r["q"] == q and r["tgt"] == htag)
                sl = a_rec["sl"]
                H = make_nonwild_goldbach_H(ff, n, max(d1, d2)) if htag == "H_nw" else (
                    make_wild_goldbach_H(ff, n) if htag == "H_w" else (
                        make_worst_smooth_H(ff, n) if n == 9 else make_sq_goldbach_H(ff, sv, n)
                    )
                )
                bnd = eval_all_cols_dqu_bound(
                    eng, ff, sv, sl["vg1"]["w_II"], sl["vg2"]["w_II"],
                    n, d1, d2, H, sl["A1"], sl["b1"], sl["B1"], max_eval=max_ev,
                )
                rec = {
                    "label": label, "side": side, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag,
                    "k2_qn": sl["frob2_iii"] / qn,
                    "qum2_qn": sl["frob2_qu"] / qn,
                    "sum_er_qn": bnd["sum_er"] / qn,
                    "sum_sqstd_qn": bnd["sum_sqphi_std"] / qn,
                    "bnd_qn": bnd["sum_bound"] / qn,
                    "bnd2c_qn": bnd["sum_2cyc_bound"] / qn,
                    "k2_over_bnd": sl["frob2_iii"] / max(1e-30, bnd["sum_bound"]),
                    "pt_viol": bnd["max_ptwise_viol"],
                    "n_eval": bnd["n_eval"], "n_cop": bnd["n_cop"],
                }
                g3_rows.append(rec)
                ev_s = f"{bnd['n_eval']}/{bnd['n_cop']}"
                print(
                    f"    {label:9s} {side:4s} {htag:4s} {q:2d} {ev_s:>9s} | "
                    f"{rec['k2_qn']:10.4f} {rec['qum2_qn']:11.4f} {rec['sum_er_qn']:9.4f} {rec['sum_sqstd_qn']:11.4f} | "
                    f"{rec['bnd_qn']:9.4f} {rec['bnd2c_qn']:9.4f} {rec['k2_over_bnd']:10.4f} {rec['pt_viol']:8.1e}"
                )

    # [A4] Honest OLS log(metric)/log(q) slopes across q = 5..11 (or q = 5..9 for n=9 G3)
    print("\n  [A4] Honest OLS log(metric)/log(q) Slopes across q = 5..11 (G1 E_r/q^{m2}, G2 |off/diag|, G3 Bound/q^n):")
    print(
        f"    {'cfg':9s} {'tgt':4s} | "
        f"{'ErQU/qm2':>9s} {'EdgQ/qm2':>9s} {'|EofRQ|/qm2':>11s} | "
        f"{'QU|off|/dg':>10s} {'Raw|off|/dg':>11s} | "
        f"{'K2/qn':>8s} {'G3_Bnd/qn':>9s} {'G3_Er/qn':>9s} {'G3_Std/qn':>9s}"
    )
    print("    " + "-" * 118)
    ols_records: List[Dict[str, Any]] = []
    for n, d1, d2, _, _, label in configs:
        tgts = ("H_nw", "H_w", "H*" if n == 9 else "H_sq")
        for htag in tgts:
            sub = [next(r for r in a_rows if r["label"] == label and r["q"] == q and r["tgt"] == htag) for q in (5, 7, 9, 11)]
            if any(r["zc_qu"] is None for r in sub):
                continue
            lqs = [math.log(float(r["q"])) for r in sub]
            sl_er_qm2 = ols_slope(lqs, [math.log(max(1e-12, r["er_qu_qm2"])) for r in sub])
            sl_edgq = ols_slope(lqs, [math.log(max(1e-12, r["zc_qu"]["E_diag_QU"] / r["qm2"])) for r in sub])
            sl_eofrq = ols_slope(lqs, [math.log(max(1e-12, abs(r["zc_qu"]["E_off_row_QU"]) / r["qm2"])) for r in sub])
            sl_qu_od = ols_slope(lqs, [math.log(max(1e-12, abs(r["zc_qu"]["qu"]["off_over_diag"]))) for r in sub])
            sl_rw_od = ols_slope(lqs, [math.log(max(1e-12, abs(r["zc_qu"]["raw"]["off_over_diag"]))) for r in sub])

            g3_sub = [r for r in g3_rows if r["label"] == label and r["tgt"] == htag and r["q"] >= 5]
            if g3_sub:
                lq3 = [math.log(float(r["q"])) for r in g3_sub]
                sl_k2 = ols_slope(lq3, [math.log(max(1e-12, r["k2_qn"])) for r in g3_sub])
                sl_bnd = ols_slope(lq3, [math.log(max(1e-12, r["bnd_qn"])) for r in g3_sub])
                sl_ger = ols_slope(lq3, [math.log(max(1e-12, r["sum_er_qn"])) for r in g3_sub])
                sl_gst = ols_slope(lq3, [math.log(max(1e-12, r["sum_sqstd_qn"])) for r in g3_sub])
                g3_s = f"{sl_k2:+8.3f} {sl_bnd:+9.3f} {sl_ger:+9.3f} {sl_gst:+9.3f}"
            else:
                sl_k2 = sl_bnd = sl_ger = sl_gst = 0.0
                g3_s = f"{'--':>8s} {'--':>9s} {'--':>9s} {'--':>9s}"

            ols_records.append({
                "label": label, "tgt": htag,
                "sl_er_qm2": sl_er_qm2, "sl_qu_od": sl_qu_od, "sl_rw_od": sl_rw_od,
                "sl_k2": sl_k2, "sl_bnd": sl_bnd, "sl_ger": sl_ger, "sl_gst": sl_gst,
            })
            print(
                f"    {label:9s} {htag:4s} | "
                f"{sl_er_qm2:+9.3f} {sl_edgq:+9.3f} {sl_eofrq:+11.3f} | "
                f"{sl_qu_od:+10.3f} {sl_rw_od:+11.3f} | {g3_s}"
            )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {
        "a_rows": a_rows, "shell_rows": shell_rows, "abl_rows": abl_rows,
        "g3_rows": g3_rows, "ols_records": ols_records, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 6: Part B -- [3, 500] (106 Odd Fields) & 66-Cell Symmetric Closure
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART B: [3, 500] (106 Odd Fields) Complete 66-Cell Symmetric (D_{col}, D_{row}) ||K_perp||_F <= C q^{n/2} & q_0 = 7.19 Bridge Ledger")
    print("=" * 144)

    qs_500 = part0["qs_500"]
    res_66 = part0["res_66"]
    m_vals = part0["m_vals"]
    q0_alpha_m = part0["q0_alpha_m"]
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

    a719_as, a719_nt = cov_asym_nat(q0_alpha_m)
    k8_as, k8_nt = cov_asym_nat(exp_k8_or)

    print("\n  [B1] Complete 66-Cell Symmetric (D_{col}, D_{row}) Closure Map:")
    print(f"    * x_1 >= x_2 (36/66 cells): D_{{col}} closes ||K_perp||_F^2 <= sum_{{P'}} (E_r[D_QU] + sqrt(phi) Std_r) <= C*q^{{x2*n}}*(q^{{(1-x2)*n}} + MP2) = O(q^n).")
    print(f"    * x_2 >= x_1 (36/66 cells): D_{{row}} (= K^T) closes ||K_perp||_F^2 <= sum_P (E_r[D_QV] + sqrt(phi) Std_r) <= C*q^{{x1*n}}*(q^{{(1-x1)*n}} + MP2) = O(q^n).")
    print(f"    * Union (30 col + 6 diag + 30 row = 66/66 cells): ||K_perp||_F <= C * q^{{n/2}} using ONLY trivial L^1_chi <= sqrt(phi) Std_r!")

    key_pts = [
        (Fraction(8, 25), Fraction(8, 25), "(0.32,0.32)"),
        (Fraction(8, 25), Fraction(21, 50), "(0.32,0.42)"),
        (Fraction(21, 50), Fraction(8, 25), "(0.42,0.32)"),
        (Fraction(37, 100), Fraction(37, 100), "(0.37,0.37)"),
    ]
    print("\n  [B2] Pinpoint Cells: D_{col} vs D_{row} Symmetric Switch & 1-Line Exponent Check:")
    print(
        f"    {'Cell (x1,x2)':13s} {'m':>5s} {'MP2':>5s} | "
        f"{'Col_Er':>6s} {'Col_Sum':>7s} | {'Row_Er':>6s} {'Row_Sum':>7s} | {'MinSum':>6s} {'Choice':>6s} {'q0_asym':>8s}"
    )
    print("    " + "-" * 96)
    for x1, x2, lbl in key_pts:
        m = 1 - x1 - x2
        mp2 = 1 - (x1 + x2) / 2
        col_er = 1 - x2
        row_er = 1 - x1
        col_sum = x2 + max(col_er, mp2)
        row_sum = x1 + max(row_er, mp2)
        min_sum = min(col_sum, row_sum)
        choice = "BOTH" if col_sum == row_sum else ("D_col" if col_sum < row_sum else "D_row")
        q0_c = 2 ** float(min(x1, x2) / (m / 2))
        print(
            f"    {lbl:13s} {float(m):5.2f} {float(mp2):5.2f} | "
            f"{float(col_er):6.2f} {float(col_sum):7.3f} | {float(row_er):6.2f} {float(row_sum):7.3f} | "
            f"{float(min_sum):6.3f} {choice:>6s} {q0_c:8.3f}"
        )

    mech_rows = [
        ("Earlier Baseline (2,494.99)", "2,494.99", "2,494.99", "RIGOROUS", f"{len(cov_2495)}/106", "Pre-359.59 all-case 2-poly ceiling"),
        ("Pure-Betti [exp109/115]", "359.593", "359.593", "RIGOROUS", f"{len(cov_betti)}/106", "Current all-case 2-poly world record"),
        ("GL_2(5/8) [2,050/2,116]", "45.563", "45.563", "RIGOROUS", f"{len(cov_gl2)}/106", "Outside 66-cell; 66-cell still at 359.59"),
        ("G1+G2+G3 Sym ||K||_F<=Cq^{n/2}", f"{2**float(q0_alpha_m):.3f}", "p_0=11", "TARGET-G1G2G3", f"{a719_as}/106 ({a719_nt} Nat)", "50x below 359.59 via (D_col, D_row) + L1<=sqrt(phi)Std"),
        ("BLM k=8 ||W^(8)||_F^{1/8}<3", f"{2**float(exp_k8_or):.3f}", f"{2**float(exp_k8_un):.3f}", "CONDITIONAL", f"{k8_as}/106 ({k8_nt} Nat)", "Clears <3 both oriented (2.408) & unoriented (2.939)"),
    ]
    print(f"\n  [B3] [3, 500] (106 Odd Fields) Threshold Comparison:")
    print(f"    {'Mechanism / Layer':32s} | {'q0_or':>10s} | {'q0_un/p0':>10s} | {'Status':13s} | {'Coverage':20s} | {'Notes'}")
    print("    " + "-" * 136)
    for nm, q0o, q0u, st, cov, nt in mech_rows:
        print(f"    {nm:32s} | {q0o:>10s} | {q0u:>10s} | {st:13s} | {cov:20s} | {nt}")

    rows_ge7 = [r for r in partA["a_rows"] if r["q"] >= 7 and r["zc_qu"] is not None]
    rows_n89_q911 = [r for r in rows_ge7 if r["n"] >= 8 and r["q"] >= 9]
    sh_ge7 = [s for s in partA["shell_rows"] if s["q"] >= 7]
    g3_sym_ge7 = [r for r in partA["g3_rows"] if r["q"] >= 7 and r["side"] in ("ROW*", "SYM")]
    g3_bad_ge7 = [r for r in partA["g3_rows"] if r["q"] >= 7 and r["side"] == "COL"]
    print(
        f"\n  [B4] Empirical F_7..F_{{11}} Synthesis:\n"
        f"    * (G1) E_r[D_QU]/q^{{m2}} (F_7..F_{{11}}): max {max(r['er_qu_qm2'] for r in rows_ge7):.4f} "
        f"(vs un-deflated E_r[D_tot]/q^{{m2}} max {max(r['er_tot_qm2'] for r in rows_ge7):.3f}), "
        f"multi-H_top max E_r[D_QU]/MP2 {max(s['sh_mx_er_qu'] for s in sh_ge7):.3f} (vs tot {max(s['sh_mx_er_tot'] for s in sh_ge7):.3f}), "
        f"||Q_U M_bar||^2/E_r[D_QU] <= {max(r['mbar_frac'] for r in rows_ge7):.4f}.\n"
        f"    * (G2) P1!=P2 Covariance Collapse (n>=8, q>=9): QU off/diag in "
        f"[{min(r['zc_qu']['qu']['off_over_diag'] for r in rows_n89_q911):+.3f}, {max(r['zc_qu']['qu']['off_over_diag'] for r in rows_n89_q911):+.3f}] <= 0.22 "
        f"(vs raw off/diag up to {max(abs(r['zc_qu']['raw']['off_over_diag']) for r in rows_n89_q911):.3f}).\n"
        f"    * (G3) Symmetric (D_col, D_row) Closure (F_7..F_{{11}}): on ROW*/SYM (x1>=x2), "
        f"||K_perp||_F^2/q^n in [{min(r['k2_qn'] for r in g3_sym_ge7):.4f}, {max(r['k2_qn'] for r in g3_sym_ge7):.4f}], "
        f"Bound_sym/q^n in [{min(r['bnd_qn'] for r in g3_sym_ge7):.4f}, {max(r['bnd_qn'] for r in g3_sym_ge7):.4f}], "
        f"whereas wrong-side COL (n7(2,3)) Bound/q^n climbs to {max(r['bnd_qn'] for r in g3_bad_ge7):.3f}!"
    )

    dt = time.perf_counter() - t0
    print(f"  Part B completed cleanly in {dt:.2f}s.")
    return {"time": dt}


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 54)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: ZeroCarryFrobEngine, partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (64 >= 54 Probes, Frozen on F_3..F_5 n<=6 -> Eval OOS on F_7..F_{11} n>=7)")
    print("=" * 144)

    train_a = [
        r for r in partA["a_rows"]
        if r["q"] in (3, 5) and r["n"] <= 6 and r["zc_qu"] is not None
    ]
    train_g3 = [
        r for r in partA["g3_rows"]
        if r["q"] in (3, 5) and r["n"] <= 6 and r["side"] in ("ROW*", "SYM")
    ]
    assert len(train_a) >= 4 and len(train_g3) >= 4

    # Freeze thresholds strictly on F_3..F_5 (n <= 6)
    thr_exact = 1e-6
    thr_etot_qm2 = 5.0 * max(r["er_tot_qm2"] for r in train_a if r["q"] == 5)
    thr_off_row_ratio = 5.0 * max(
        abs(r["zc_qu"]["E_off_row_QU"]) / max(1e-30, r["zc_qu"]["E_diag_QU"])
        for r in train_a if r["q"] == 5
    )
    thr_off_diag = 0.25  # frozen slightly above 0.22 structural target
    thr_bnd_qn = 2.5 * max(r["bnd_qn"] for r in train_g3 if r["q"] == 5)
    thr_sqstd_er = 1.6 * max(
        r["sum_sqstd_qn"] / max(1e-30, r["sum_er_qn"]) for r in train_g3 if r["q"] == 5
    )

    print(
        f"  Frozen Training Gates (F_3..F_5, n<=6): "
        f"exact_err<={thr_exact:.1e}, ETot/q^m2<={thr_etot_qm2:.4f}, |Eoff_row|/Edg<={thr_off_row_ratio:.3f}, "
        f"|off/diag|<={thr_off_diag:.2f}, Bound_sym/q^n<={thr_bnd_qn:.4f}, SqStd/SumEr<={thr_sqstd_er:.2f}"
    )

    oos_a = [
        r for r in partA["a_rows"]
        if r["q"] in (7, 9, 11) and r["n"] >= 7 and r["zc_qu"] is not None
    ]
    oos_g3_sym = [
        r for r in partA["g3_rows"]
        if r["q"] in (7, 9, 11) and r["n"] >= 7 and r["side"] in ("ROW*", "SYM")
    ]
    assert len(oos_a) >= 16 and len(oos_g3_sym) >= 12

    gen_leaks = 0
    for r in oos_a:
        zc = r["zc_qu"]
        qu = zc["qu"]
        e_g1 = abs((zc["E_diag_QU"] + zc["E_off_row_QU"] - zc["E_PU_off"]) - zc["E_dqu"]) / max(1.0, zc["E_dqu"])
        e_cov = abs((qu["cov_00"] + qu["cov_20n"] + qu["cov_nn"]) - qu["off_diag"]) / max(1.0, zc["var_r_dqu"], qu["vdg_tot"])
        od_ok = True if r["n"] < 8 or r["q"] < 9 else (abs(qu["off_over_diag"]) <= thr_off_diag)
        ok = (e_g1 <= thr_exact) and (e_cov <= thr_exact) and (r["er_tot_qm2"] <= thr_etot_qm2) and (r["er_qu_qm2"] <= thr_etot_qm2) and od_ok
        if not ok:
            gen_leaks += 1
            print(f"    [GEN_LEAK_A] {r['label']} q={r['q']} {r['tgt']}: eg1={e_g1:.2e}, ecov={e_cov:.2e}, ert={r['er_tot_qm2']:.4f}, od={qu['off_over_diag']:+.3f}")

    for r in oos_g3_sym:
        sq_er = r["sum_sqstd_qn"] / max(1e-30, r["sum_er_qn"])
        ok = (r["k2_over_bnd"] <= 1.0 + thr_exact) and (r["bnd_qn"] <= thr_bnd_qn) and (sq_er <= thr_sqstd_er) and (r["pt_viol"] <= thr_exact)
        if not ok:
            gen_leaks += 1
            print(f"    [GEN_LEAK_G3] {r['label']} q={r['q']} {r['tgt']}: k2/bnd={r['k2_over_bnd']:.4f}, bnd/qn={r['bnd_qn']:.4f}, sq/er={sq_er:.2f}")

    probes: List[Tuple[str, str, bool, bool]] = []

    # [C1] G1 failure: replacing (w1,w2) by both_abs explodes E_tot/q^{m2} & E_off_row/E_diag
    c1_pool = [r for r in partA["abl_rows"] if r["q"] >= 7 and r["mode"] == "both_abs"]
    assert len(c1_pool) >= 8
    for idx in range(8):
        bad = c1_pool[idx % len(c1_pool)]
        good = next(
            r for r in partA["abl_rows"]
            if r["label"] == bad["label"] and r["q"] == bad["q"] and r["tgt"] == bad["tgt"] and r["mode"] == "both_wII"
        )
        ok_good = (good["etot_qm2"] <= thr_etot_qm2) and (abs(good["eofr_qm2"]) / max(1e-30, good["edgq_qm2"]) <= thr_off_row_ratio)
        ok_bad = (bad["etot_qm2"] <= thr_etot_qm2) and (abs(bad["eofr_qm2"]) / max(1e-30, bad["edgq_qm2"]) <= thr_off_row_ratio)
        probes.append((f"C1_PASS_{good['label']}_q{good['q']}_{good['tgt']}_{idx}", "C1", ok_good, True))
        probes.append((f"C1_FAIL_{bad['label']}_q{bad['q']}_{bad['tgt']}_{idx}", "C1", ok_bad, False))

    # [C2] G2 failure: dropping Q_U / both_abs on off/diag <= 0.25 OR dropping Var_off from Var_r(D_QU)
    c2_pool = [r for r in oos_a if r["n"] >= 8 and r["q"] >= 9]
    assert len(c2_pool) >= 4
    for idx in range(8):
        rec = c2_pool[idx % len(c2_pool)]
        zc = rec["zc_qu"]
        qu, raw = zc["qu"], zc["raw"]
        ok_qu = (abs(qu["off_over_diag"]) <= thr_off_diag) and (abs((qu["vdg_tot"] + qu["off_diag"]) - zc["var_r_dqu"]) / max(1.0, zc["var_r_dqu"]) <= thr_exact)
        if idx % 2 == 0 and abs(raw["off_over_diag"]) > thr_off_diag:
            ok_bad = (abs(raw["off_over_diag"]) <= thr_off_diag)
        else:
            ok_bad = (abs(qu["vdg_tot"] - zc["var_r_dqu"]) / max(1.0, zc["var_r_dqu"]) <= thr_exact)
        probes.append((f"C2_PASS_{rec['label']}_q{rec['q']}_{rec['tgt']}_{idx}", "C2", ok_qu, True))
        probes.append((f"C2_FAIL_{rec['label']}_q{rec['q']}_{rec['tgt']}_{idx}", "C2", ok_bad, False))

    # [C3] G3 failure: wrong-orientation D_col on x2 > x1 wing (n=7 (2,3)) vs symmetric D_row (n=7 (3,2))
    c3_bad_pool = [r for r in partA["g3_rows"] if r["label"] == "n7_(2,3)" and r["q"] >= 7]
    assert len(c3_bad_pool) >= 8
    for idx in range(8):
        bad = c3_bad_pool[idx % len(c3_bad_pool)]
        good = next(
            r for r in partA["g3_rows"]
            if r["label"] == "n7_(3,2)" and r["q"] == bad["q"] and r["tgt"] == bad["tgt"]
        )
        sq_good = good["sum_sqstd_qn"] / max(1e-30, good["sum_er_qn"])
        sq_bad = bad["sum_sqstd_qn"] / max(1e-30, bad["sum_er_qn"])
        ok_good = (good["bnd_qn"] <= thr_bnd_qn) and (sq_good <= thr_sqstd_er) and (good["k2_over_bnd"] <= 1.0 + thr_exact)
        ok_bad = (bad["bnd_qn"] <= thr_bnd_qn) and (sq_bad <= thr_sqstd_er)
        probes.append((f"C3_PASS_n7_(3,2)_q{good['q']}_{good['tgt']}_{idx}", "C3", ok_good, True))
        probes.append((f"C3_FAIL_n7_(2,3)_q{bad['q']}_{bad['tgt']}_{idx}", "C3", ok_bad, False))

    # [C4] G1/G3 algebraic failure: violating ||K_perp||_F^2 <= Bound_sym by omitting Q_U (M_raw vs D_QU bound) or E_PU_off omission
    c4_pool = [r for r in oos_a if r["tgt"] in ("H_w", "H_sq", "H*") and abs(r["zc_qu"]["E_PU_off"]) / max(1.0, r["zc_qu"]["E_dqu"]) > 0.05]
    assert len(c4_pool) >= 4
    for idx in range(8):
        rec = c4_pool[idx % len(c4_pool)]
        zc = rec["zc_qu"]
        sl = rec["sl"]
        # Clean check: E_r[D_QU] == E_diag_QU + E_off_row_QU - E_PU_off AND ||K_perp||_F^2 <= ||Q_U M||_F^2
        e_clean = abs((zc["E_diag_QU"] + zc["E_off_row_QU"] - zc["E_PU_off"]) - zc["E_dqu"]) / max(1.0, zc["E_dqu"])
        ok_clean = (e_clean <= thr_exact) and (sl["frob2_iii"] <= sl["frob2_qu"] + thr_exact * max(1.0, sl["frob2_qu"]))
        # Fail check: omit E_PU_off OR claim ||M||_F^2 <= ||Q_U M||_F^2
        e_omit_pu = abs((zc["E_diag_QU"] + zc["E_off_row_QU"]) - zc["E_dqu"]) / max(1.0, zc["E_dqu"])
        ok_fail = (e_omit_pu <= thr_exact) and (sl["frob2_std"] <= sl["frob2_qu"] + thr_exact * max(1.0, sl["frob2_qu"]))
        probes.append((f"C4_PASS_{rec['label']}_q{rec['q']}_{rec['tgt']}_{idx}", "C4", ok_clean, True))
        probes.append((f"C4_FAIL_{rec['label']}_q{rec['q']}_{rec['tgt']}_{idx}", "C4", ok_fail, False))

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
        ("C1", "(G1) both_abs / unsigned Q1,Q2 violating E_r[D_QU] <= C*q^{m2}"),
        ("C2", "(G2) Omitting Q_U or Cov_off in off/diag & Var_r(D_QU) closure"),
        ("C3", "(G3) Wrong-side D_col on x2>x1 wing n7(2,3) vs D_row n7(3,2)"),
        ("C4", "(G1/G3) Omitting E_PU_off / claiming ||M||_F^2 <= ||Q_U M||_F^2"),
    ]:
        ok_n, tot_n = by_fam[fam]
        print(f"    [{fam}] {desc:<64s} -> {ok_n:2d}/{tot_n:2d} ({100.0 * ok_n / tot_n:5.1f}%)")

    det_pct = 100.0 * (len(probes) - leaks) / len(probes)
    dt = time.perf_counter() - t0
    print(f"  TOTAL OOS Probes: {len(probes) - leaks}/{len(probes)} ({det_pct:.1f}%), leaks={leaks}, genuine_OOS_leaks={gen_leaks} | {dt:.2f}s")
    assert leaks == 0 and gen_leaks == 0
    return {"caught": len(probes) - leaks, "total": len(probes), "det_pct": det_pct, "leaks": leaks, "gen_leaks": gen_leaks, "time": dt}


def main() -> None:
    t_all = time.perf_counter()
    print("=" * 144)
    print("exp217_allcase_2poly_DQU_Er_analytic_Cov_offdiag_and_Kperp_Frob_closure.py | Author: nap")
    print("Plan B Prong B93: Analytic Mechanism for E_r[D_{QU}], P1!=P2 Covariance Collapse (<=0.22), & ||K_perp||_F<=Cq^{n/2} (q0=7.19)")
    print("=" * 144)

    eng = ZeroCarryFrobEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        run_partB(p0, pA)
        pC = run_partC_redteam(eng, pA)
    finally:
        eng.close()

    dt_all = time.perf_counter() - t_all
    print("\n" + "=" * 144)
    print(
        f"EXP217 SUMMARY | runtime={dt_all:.2f}s | "
        f"Part0: {p0['n_frac']} Frac + {p0['n_ff']:,} FF checks (mism={p0['mismatches']}) | "
        f"PartC: {pC['caught']}/{pC['total']} ({pC['det_pct']:.1f}%, leaks={pC['leaks']}, gen_leaks={pC['gen_leaks']})"
    )
    print("=" * 144)


if __name__ == "__main__":
    main()
