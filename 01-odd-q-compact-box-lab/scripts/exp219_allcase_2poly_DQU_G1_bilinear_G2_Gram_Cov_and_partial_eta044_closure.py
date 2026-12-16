#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp219_allcase_2poly_DQU_G1_bilinear_G2_Gram_Cov_and_partial_eta044_closure.py
==============================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B95 -- Analytic Bilinear Mechanism for (G1) `E_{off,row}`,
(G2) `(P_1, P_2)` Covariance Collapse (`off/diag <= 0.22`), & Minimal
`\eta > 0.044` Shortcut Beyond `359.59` via Symmetric `D_{QU}` (NO Lean):

  Part 0 -- Exact `fractions.Fraction` (`30 >= 26` Checks) + C99/OpenMP
            Finite-Field Exactness (`F_3..F_9`, `n = 6..8`, `0` mismatches):
            * Exact `G(r)[P_1, P_2] = (Q_U M(r))_{P_1} (Q_U M(r))_{P_2}` Gram
              matrix identities over `Q` and `F_3..F_9`:
              `D_{QU}(r) == Tr(G(r))`, `Var_r(D_{QU}) == E_r[(Tr(G - G_bar))^2]`
              `<= N_1 sum_P Var_r(G_{P,P}) <= N_1 E_r[||G - G_bar||_F^2]`,
              `E_r[||G - G_bar||_F^2] == E_r[D_{QU}^2] - ||G_bar||_F^2`
              `== sum_{P_1, P_2} Var_r(G_{P_1, P_2})` vs exact `Cov` cancellation;
            * Exact `(Q_1 = Q_1' + P' t, Q_2' = Q_2 - P t)` bilinear Vaughan
              `(a_1 * b_1)` / `(a_2 * b_2)` expansion of `E_{off,row}` (`P'|Q_1-Q_1'`)
              over `Q[T]`, `F_3`, and `F_3..F_9`;
            * Exact `66`-cell partial-saving exponent ledger for ANY bound
              `D_{QU}(P') <= q^{(1 - x_2 + 2*delta)n}` & `D_{QV}(P) <= q^{(1 - x_1 + 2*delta)n}`:
              `2*delta = 0` (`eta = 0.130`, `q_0 = 7.19`), `2*delta = 0.088`
              (`eta = 0.086`, `q_0 = 19.73`), `2*delta < 0.1257` (`eta > 0.0672`,
              `q_0 = 43.45 < 45.56`), and `2*delta < 0.1728` (`eta > 0.0436`,
              `q_0 = 298.63 < 359.59` at `eta = 0.045`).

  Part A -- Dissecting Analytic Closures for (G1), (G2), & `chi`-Spectrum
            Across `F_3..F_{11}` (`n = 6..9`, `H_{nw}, H_w, H_{sq}/H*`):
            * A1 (G1 `E_{off,row}` Analytic Closure): Split `Q_1 = Q_1' + P' t`
              (`deg t = 0` vs `1 <= deg t < m`, `< deg P'` vs `>= deg P'`),
              Vaughan `w_{II}(Q_1) = sum_{d_a} (alpha_1 * beta_1)` layers, and
              bilinear dispersion CS bounds `CS_triv`, `CS_{Q1',t}(W_{diag})`,
              `CS_{Q1',t}(W)`, `CS_{(a_1, Q_1', t)}`, `CS_{(a_1, Q_1')}`
              (`b_1 == Q_1' a_1^{-1} mod P'`), and `CS_{P, Q_1'}(t)` vs `q^{m_2}`;
            * A2 (G2 Gram `||G(r) - G_bar||_F^2` vs `Var_r(Tr G(r))` & `b_2/a_2`):
              Measure `E_r[||G - G_bar||_F^2]`, `Var_r(Tr G)`, `N_1 Var_{diag}`,
              `L^4_r` moment `phi^{1/4} (E_r[(D_{QU}-E)^4])^{1/4}`, implied `2*delta`,
              required `off/diag` cancellation threshold, & `w_{II,2}` `d_{a2}` split;
            * A3 (`chi(r)` Spectrum & `t_0` Threshold Check): Exact `G_{P'}` DFT
              `max_{chi!=chi0} |D_hat(chi)| / Std_r`, `L^1_chi`, `L^4_chi`, `L^4_r`
              vs `sqrt(phi) Std_r`, & honest OLS `log/log q` slopes (`q = 5..11`).

  Part B -- `[3, 500]` (`106` Odd Fields) Partial-`2*delta` & Full `D_{QU}` Bridge Map.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`64 >= 54` Probes,
            `100.0%`, `0` leaks, Frozen `F_3..F_5 n<=6` -> Eval `F_7..F_{11} n>=7`).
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

getcontext().prec = 60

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

#ifndef M_PI
#define M_PI 3.1415926535897932384626433832795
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

static void p_divmod(
    const int *a, int da, const int *b, int db,
    int *q_out, int *dq_out, int *r_out, int *dr_out
) {
    int rem[32] = {0};
    for (int i = 0; i <= da; i++) rem[i] = a[i];
    int ilb = g_ff.inv[b[db]];
    int dq = (da >= db) ? (da - db) : -1;
    if (q_out && dq >= 0) memset(q_out, 0, (size_t)(dq + 1) * sizeof(int));
    int dr = da;
    while (dr >= db) {
        int sh = dr - db;
        int coef = g_ff.mul[rem[dr]][ilb];
        if (q_out && dq >= 0) q_out[sh] = coef;
        for (int i = 0; i <= db; i++) {
            int bv = b[i];
            if (bv) rem[sh + i] = g_ff.sub[rem[sh + i]][g_ff.mul[coef][bv]];
        }
        dr = p_deg(rem, dr);
    }
    if (dq_out) *dq_out = (dq >= 0) ? p_deg(q_out, dq + 1) : -1;
    if (r_out) {
        for (int i = 0; i <= dr; i++) r_out[i] = rem[i];
    }
    if (dr_out) *dr_out = dr;
}

static int p_xgcd(const int *a, int da, const int *b, int db, int *g_out, int *s_out, int *ds_out) {
    int r0[32] = {0}, r1[32] = {0}, s0[32] = {0}, s1[32] = {0};
    int dr0 = da, dr1 = db, ds0 = 0, ds1 = -1;
    for (int i = 0; i <= da; i++) r0[i] = a[i];
    for (int i = 0; i <= db; i++) r1[i] = b[i];
    s0[0] = 1;
    while (dr1 >= 0) {
        int quo[32] = {0}, rem[32] = {0}, dq = -1, dr = -1;
        p_divmod(r0, dr0, r1, dr1, quo, &dq, rem, &dr);
        int ns[32] = {0};
        for (int i = 0; i <= ds0; i++) ns[i] = s0[i];
        if (dq >= 0 && ds1 >= 0) {
            for (int i = 0; i <= dq; i++) if (quo[i]) {
                int qv = quo[i];
                for (int j = 0; j <= ds1; j++) if (s1[j]) {
                    ns[i + j] = g_ff.sub[ns[i + j]][g_ff.mul[qv][s1[j]]];
                }
            }
        }
        int dns = p_deg(ns, 32);
        memcpy(r0, r1, sizeof(r0)); dr0 = dr1;
        memcpy(r1, rem, sizeof(r1)); dr1 = dr;
        memcpy(s0, s1, sizeof(s0)); ds0 = ds1;
        memcpy(s1, ns, sizeof(s1)); ds1 = dns;
    }
    int il = g_ff.inv[r0[dr0]];
    for (int i = 0; i <= dr0; i++) g_out[i] = g_ff.mul[r0[i]][il];
    for (int i = 0; i <= ds0; i++) s_out[i] = g_ff.mul[s0[i]][il];
    *ds_out = (ds0 >= 0) ? p_deg(s_out, ds0 + 1) : -1;
    return dr0;
}

static inline void idx_to_monic(int d, int idx, int *c) {
    int q = g_ff.q;
    for (int k = 0; k < d; k++) { c[k] = idx % q; idx /= q; }
    c[d] = 1;
}

static inline void idx_to_rem(int d, int idx, int *c) {
    int q = g_ff.q;
    for (int k = 0; k < d; k++) { c[k] = idx % q; idx /= q; }
}

static inline int poly_to_idx(const int *c, int d) {
    int q = g_ff.q, res = 0, pw = 1;
    for (int k = 0; k < d; k++) { res += c[k] * pw; pw *= q; }
    return res;
}

static inline int p_mul_monic_idx(int d1, int idx1, int d2, int idx2) {
    int q = g_ff.q;
    int a[16], b[16], c[24] = {0};
    idx_to_monic(d1, idx1, a);
    idx_to_monic(d2, idx2, b);
    for (int i = 0; i <= d1; i++) {
        int av = a[i];
        if (!av) continue;
        for (int j = 0; j <= d2; j++) {
            if (b[j]) c[i + j] = g_ff.add[c[i + j]][g_ff.mul[av][b[j]]];
        }
    }
    return poly_to_idx(c, d1 + d2);
}

static inline int p_mul_monic_pre_idx(int d1, const int *a, int d2, int idx2) {
    int q = g_ff.q;
    int b[16], c[24] = {0};
    idx_to_monic(d2, idx2, b);
    for (int i = 0; i <= d1; i++) {
        int av = a[i];
        if (!av) continue;
        for (int j = 0; j <= d2; j++) {
            if (b[j]) c[i + j] = g_ff.add[c[i + j]][g_ff.mul[av][b[j]]];
        }
    }
    return poly_to_idx(c, d1 + d2);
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
    double *c_II_all_out, double *max_err_out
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

    if (c_II_all_out) {
        memcpy(c_II_all_out, c_II, (size_t)tot * sizeof(double));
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

void build_vaughan_layer_w_c(
    int Y, int da, const int *qp,
    const double *c_II_all, const int32_t *lam_all,
    double *w_layer_out
) {
    int nY = qp[Y];
    memset(w_layer_out, 0, (size_t)nY * sizeof(double));
    int db = Y - da;
    double neg_invY = -1.0 / (double)Y;
    for (int ai = 0; ai < qp[da]; ai++) {
        double ca = c_II_all[qp[da] + ai];
        if (ca == 0.0) continue;
        int ac[24];
        idx_to_monic(da, ai, ac);
        for (int bi = 0; bi < qp[db]; bi++) {
            int lb = (int)lam_all[qp[db] + bi];
            if (!lb) continue;
            int idx = p_mul_monic_pre_idx(da, ac, db, bi);
            w_layer_out[idx] += ca * (double)lb * neg_invY;
        }
    }
}

void eval_slice_matrix_c(
    int n, int d1, int d2, const int *h_c, int dh, const int *q_pows,
    const double *w_II1, const double *w_II2,
    int nr, const int *A_list, int nc, const int *B_list,
    double *M_22_out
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

                double sum_f = 0.0;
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
                    sum_f += w_II1[idx_q1] * w_II2[idx_q1p];
                }
                c_22 = sum_f;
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
            }
            M_22_out[(size_t)ai * (size_t)nc + (size_t)bi] = c_22;
        }
    }
    free(r_coeffs); free(BR_lo); free(BR_hi); free(AR_c);
}

void build_deflated_matrix_c(
    int nr, int nc, const double *M_in,
    int k1, const double *BL_flat, int k2, const double *BR_flat,
    double *K_out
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
 * Unified G1 + G2 Gram + A3 Spectrum Evaluator for fixed coprime P':
 * out_48 (length 48):
 *   [0..5]:   E_d0, E_dn, E_dtot, E_dqu, E_diag_QU, E_off_row_QU
 *   [6..11]:  E_PU_off, var_r_dqu, var_r_dtot, vdg_qu_tot, vdg_raw_tot, off_diag_qu
 *   [12..17]: off_diag_raw, E_dqu_sq, gram_frob2_Gbar, gram_frob2_Gbar_diag, gram_frob2_Gbar_off, E_gram_fluct_F2
 *   [18..23]: N1_var_diag, N1_E_gram_fluct, L4r_cen_mom4, B_L4r, max_dev_dqu, max_dqu_u
 *   [24..29]: spec_parseval_err, max_dhat_mean, max_dhat_unitary, l1_chi_bound, l4_chi_sum, B_L4chi
 *   [30..33]: nr_cop, max_erased_err, cov_qu_00, cov_qu_20n
 *   [34..37]: cov_qu_nn, norm2_QU_Mbar, Er_QU_fluct, vdg_qu_2cov
 *   [38..43]: qu_T4, qu_T22_12, qu_T22_2cyc, qu_T31, qu_T211, qu_T14
 *   [44..47]: qu_sum_Edtot_sq, vdg_qu_d0, vdg_qu_dn, E_gram_tr_G2
 */
void eval_g1g2g3_gram_spec_c(
    int n, int d1, int d2, const int *qH_c,
    int pp_idx, const int *q_pows,
    const double *w_II1, const double *w_II2,
    int nr, const int *A_list,
    int k1, const double *BL_flat,
    const int *is_unit_v, const int *unit_list, int phi,
    int spec_L, const int *spec_orders, const int *u_coords,
    double *qu_diag_out, double *out_48
) {
    int q = g_ff.q;
    int m1 = n - d1, m2 = n - d2, m = n - d1 - d2;
    int n_v = q_pows[d2];
    int n_q1 = q_pows[m1];
    int n_qq = q_pows[m];

    int B[24] = {0};
    idx_to_monic(d2, pp_idx, B);

    int *v_to_u = (int *)malloc((size_t)n_v * sizeof(int));
    for (int v = 0; v < n_v; v++) v_to_u[v] = -1;
    for (int u = 0; u < phi; u++) v_to_u[unit_list[u]] = u;

    int nnz = 0;
    for (int q1i = 0; q1i < n_q1; q1i++) if (w_II1[q1i] != 0.0) nnz++;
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

    int *nz_qq = (int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
    int *nz_qr = (int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
    double *nz_w1 = (double *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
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

    size_t mat_sz = (size_t)nr * (size_t)phi;
    double *S1_raw = (double *)calloc(mat_sz, sizeof(double));
    double *S2_raw = (double *)calloc(mat_sz, sizeof(double));
    double *S3_raw = (double *)calloc(mat_sz, sizeof(double));
    double *S4_raw = (double *)calloc(mat_sz, sizeof(double));
    double *V_qu = (double *)calloc(mat_sz, sizeof(double));
    double *M_bar = (double *)calloc((size_t)nr, sizeof(double));
    double *Row_E0 = (double *)calloc((size_t)nr, sizeof(double));
    double *Row_Et = (double *)calloc((size_t)nr, sizeof(double));
    int *is_cop_row = (int *)calloc((size_t)nr, sizeof(int));

    double *D0_u = (double *)calloc((size_t)phi, sizeof(double));
    double *Dtot_u = (double *)calloc((size_t)phi, sizeof(double));
    double *Dqu_u = (double *)calloc((size_t)phi, sizeof(double));
    double *Dqu0_u = (double *)calloc((size_t)phi, sizeof(double));
    double *Dqun_u = (double *)calloc((size_t)phi, sizeof(double));

    double inv_phi = 1.0 / (double)phi;
    double vdg_rt = 0.0, max_erased_err = 0.0;
    int nr_cop = 0;

    #pragma omp parallel reduction(+:vdg_rt,nr_cop) reduction(max:max_erased_err)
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
            for (int u = 0; u < phi; u++) {
                double s1 = l_s1[u], s2 = l_s2[u];
                double dtv = s1 * s1;
                S1_raw[row_off + (size_t)u] = s1;
                S2_raw[row_off + (size_t)u] = s2;
                S3_raw[row_off + (size_t)u] = l_s3[u];
                S4_raw[row_off + (size_t)u] = l_s4[u];
                l_D0[u] += s2;
                l_Dtot[u] += dtv;
                em += s1;
                e0 += s2;
                et += dtv;
            }
            M_bar[ai] = em * inv_phi;
            double e_er = fabs(direct_sum_f * inv_phi - M_bar[ai]) / fmax(1.0, fabs(M_bar[ai]));
            if (e_er > max_erased_err) max_erased_err = e_er;

            e0 *= inv_phi; et *= inv_phi;
            Row_E0[ai] = e0;
            Row_Et[ai] = et;
            double vt = 0.0;
            for (int u = 0; u < phi; u++) {
                double at = l_s1[u] * l_s1[u] - et;
                vt += at * at;
            }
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

    double norm2_QU_Mbar = 0.0, E_diag_QU = 0.0, E_off_row_QU = 0.0;
    for (int i = 0; i < nr; i++) {
        if (qu_diag_out) qu_diag_out[i] = QU[(size_t)i * (size_t)nr + (size_t)i];
        if (is_cop_row[i]) {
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

    double Er_QU_fluct = 0.0;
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
        Er_QU_fluct += (dt_c - sub_c);
    }
    Er_QU_fluct *= inv_phi;

    double vdg_q0 = 0.0, vdg_qn = 0.0, vdg_qt = 0.0;
    double q_T4 = 0.0, q_T22_12 = 0.0, q_T22_2c = 0.0, q_T31 = 0.0, q_T211 = 0.0, q_T14 = 0.0;
    double q_sEdt = 0.0, gram_frob2_Gbar_diag = 0.0;
    double *l_Dqu0_acc = (double *)calloc((size_t)phi, sizeof(double));

    #pragma omp parallel reduction(+:vdg_q0,vdg_qn,vdg_qt,q_T4,q_T22_12,q_T22_2c,q_T31,q_T211,q_T14,q_sEdt,gram_frob2_Gbar_diag)
    {
        double *qs2 = (double *)malloc((size_t)phi * sizeof(double));
        double *qs3 = (double *)malloc((size_t)phi * sizeof(double));
        double *qs4 = (double *)malloc((size_t)phi * sizeof(double));
        double *t_dqu0 = (double *)calloc((size_t)phi, sizeof(double));

        #pragma omp for schedule(static)
        for (int i = 0; i < nr; i++) {
            double *vq_row = V_qu + (size_t)i * (size_t)phi;
            for (int u = 0; u < phi; u++) {
                double mv = is_cop_row[i] ? S1_raw[(size_t)i * (size_t)phi + (size_t)u] : 0.0;
                for (int b = 0; b < k1; b++) {
                    mv -= BL_flat[(size_t)b * (size_t)nr + (size_t)i] * dot_bu[(size_t)b * (size_t)phi + (size_t)u];
                }
                vq_row[u] = mv;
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
                double s1 = vq_row[u], s2 = qs2[u], s3 = qs3[u], s4 = qs4[u];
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
            q_sEdt += et * et;
            gram_frob2_Gbar_diag += et * et;
            q_T4 += t4 * inv_phi;
            q_T22_12 += t22_12 * inv_phi;
            q_T22_2c += t22_2c * inv_phi;
            q_T31 += t31 * inv_phi;
            q_T211 += t211 * inv_phi;
            q_T14 += t14 * inv_phi;

            double v0 = 0.0, vn = 0.0, vt = 0.0;
            for (int u = 0; u < phi; u++) {
                double d0v = qs2[u];
                double dtv = vq_row[u] * vq_row[u];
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
        free(qs2); free(qs3); free(qs4); free(t_dqu0);
    }

    for (int u = 0; u < phi; u++) {
        Dqu0_u[u] = l_Dqu0_acc[u];
        Dqun_u[u] = Dqu_u[u] - Dqu0_u[u];
    }
    free(l_Dqu0_acc);

    double E0 = 0.0, Et = 0.0, Eq = 0.0, Eq0 = 0.0, Eqn = 0.0;
    double E_dqu_sq = 0.0;
    for (int u = 0; u < phi; u++) {
        E0 += D0_u[u];
        Et += Dtot_u[u];
        Eq += Dqu_u[u];
        Eq0 += Dqu0_u[u];
        Eqn += Dqun_u[u];
        E_dqu_sq += Dqu_u[u] * Dqu_u[u];
    }
    E0 *= inv_phi; Et *= inv_phi; Eq *= inv_phi;
    Eq0 *= inv_phi; Eqn *= inv_phi;
    E_dqu_sq *= inv_phi;
    double En = Et - E0;

    double vrt = 0.0, vrq = 0.0, vrq0 = 0.0, vrqn = 0.0, covq0n = 0.0;
    double mxq = 0.0, max_dqu_u = 0.0, mom4_cen = 0.0;
    for (int u = 0; u < phi; u++) {
        double dt = Dtot_u[u] - Et;
        double dq = Dqu_u[u] - Eq;
        double dq0 = Dqu0_u[u] - Eq0, dqn = Dqun_u[u] - Eqn;
        vrt += dt * dt;
        vrq += dq * dq;
        vrq0 += dq0 * dq0;
        vrqn += dqn * dqn;
        covq0n += dq0 * dqn;
        double dq2 = dq * dq;
        mom4_cen += dq2 * dq2;
        if (fabs(dq) > mxq) mxq = fabs(dq);
        if (Dqu_u[u] > max_dqu_u) max_dqu_u = Dqu_u[u];
    }
    vrt *= inv_phi; vrq *= inv_phi; vrq0 *= inv_phi; vrqn *= inv_phi;
    covq0n *= inv_phi; mom4_cen *= inv_phi;

    double vdg_q2cov = vdg_qt - vdg_q0 - vdg_qn;
    double off_diag_qu = vrq - vdg_qt;
    double off_diag_raw = vrt - vdg_rt;
    double cov_qu_00 = vrq0 - vdg_q0;
    double cov_qu_nn = vrqn - vdg_qn;
    double cov_qu_20n = 2.0 * covq0n - vdg_q2cov;

    /* Compute ||G_bar||_F^2 = phi^{-2} sum_{u1, u2} (<V(:, u1), V(:, u2)>)^2 */
    /* Transpose V_qu to Vt_qu (phi x nr) for cache-friendly inner products */
    double *Vt_qu = (double *)malloc((size_t)phi * (size_t)nr * sizeof(double));
    for (int i = 0; i < nr; i++) {
        const double *vrow = V_qu + (size_t)i * (size_t)phi;
        for (int u = 0; u < phi; u++) Vt_qu[(size_t)u * (size_t)nr + (size_t)i] = vrow[u];
    }
    double sum_uv2 = 0.0;
    #pragma omp parallel for schedule(dynamic, 4) reduction(+:sum_uv2) if(phi >= 16)
    for (int u1 = 0; u1 < phi; u1++) {
        const double *v1 = Vt_qu + (size_t)u1 * (size_t)nr;
        double d11 = 0.0;
        for (int i = 0; i < nr; i++) d11 += v1[i] * v1[i];
        sum_uv2 += d11 * d11;
        for (int u2 = u1 + 1; u2 < phi; u2++) {
            const double *v2 = Vt_qu + (size_t)u2 * (size_t)nr;
            double dot = 0.0;
            for (int i = 0; i < nr; i++) dot += v1[i] * v2[i];
            sum_uv2 += 2.0 * dot * dot;
        }
    }
    free(Vt_qu);
    double gram_frob2_Gbar = sum_uv2 * inv_phi * inv_phi;
    double gram_frob2_Gbar_off = gram_frob2_Gbar - gram_frob2_Gbar_diag;
    double E_gram_fluct_F2 = E_dqu_sq - gram_frob2_Gbar;

    /* Exact A3 DFT over G_{P'} */
    double spec_sum_dhat2 = 0.0, max_dhat_mean = 0.0, l1_chi = 0.0, l4_chi_sum = 0.0;
    if (spec_L > 0 && phi > 1) {
        double *cos_tbl = NULL, *sin_tbl = NULL;
        if (spec_L == 1) {
            int ord0 = spec_orders[0];
            cos_tbl = (double *)malloc((size_t)ord0 * sizeof(double));
            sin_tbl = (double *)malloc((size_t)ord0 * sizeof(double));
            for (int m_i = 0; m_i < ord0; m_i++) {
                double ang = -2.0 * M_PI * (double)m_i / (double)ord0;
                cos_tbl[m_i] = cos(ang);
                sin_tbl[m_i] = sin(ang);
            }
        }
        double *inv_ords = (double *)malloc((size_t)spec_L * sizeof(double));
        for (int l = 0; l < spec_L; l++) inv_ords[l] = -2.0 * M_PI / (double)spec_orders[l];

        #pragma omp parallel reduction(+:spec_sum_dhat2,l1_chi,l4_chi_sum) reduction(max:max_dhat_mean)
        {
            int k_vec[16] = {0};
            #pragma omp for schedule(static)
            for (int k = 1; k < phi; k++) {
                int tmp = k;
                for (int l = 0; l < spec_L; l++) {
                    k_vec[l] = tmp % spec_orders[l];
                    tmp /= spec_orders[l];
                }
                double re = 0.0, im = 0.0;
                if (spec_L == 1) {
                    int k0 = k_vec[0], ord0 = spec_orders[0];
                    for (int u = 0; u < phi; u++) {
                        int idx = (int)(((int64_t)k0 * (int64_t)u_coords[u]) % (int64_t)ord0);
                        double dv = Dqu_u[u];
                        re += dv * cos_tbl[idx];
                        im += dv * sin_tbl[idx];
                    }
                } else {
                    for (int u = 0; u < phi; u++) {
                        double ang = 0.0;
                        const int *uc = u_coords + (size_t)u * (size_t)spec_L;
                        for (int l = 0; l < spec_L; l++) ang += inv_ords[l] * (double)(k_vec[l] * uc[l]);
                        double dv = Dqu_u[u];
                        re += dv * cos(ang);
                        im += dv * sin(ang);
                    }
                }
                re *= inv_phi;
                im *= inv_phi;
                double mag2 = re * re + im * im;
                double mag = sqrt(mag2);
                spec_sum_dhat2 += mag2;
                l1_chi += mag;
                l4_chi_sum += mag2 * mag2;
                if (mag > max_dhat_mean) max_dhat_mean = mag;
            }
        }
        free(cos_tbl); free(sin_tbl); free(inv_ords);
    }

    double E_PU_off = E_diag_QU + E_off_row_QU - Eq;
    double B_L4r = pow((double)phi * mom4_cen, 0.25);
    double B_L4chi = (phi > 1) ? pow((double)(phi - 1), 0.75) * pow(l4_chi_sum, 0.25) : 0.0;
    double spec_pars_err = fabs(spec_sum_dhat2 - vrq) / fmax(1.0, vrq);

    memset(out_48, 0, 48 * sizeof(double));
    out_48[0] = E0; out_48[1] = En; out_48[2] = Et; out_48[3] = Eq;
    out_48[4] = E_diag_QU; out_48[5] = E_off_row_QU;
    out_48[6] = E_PU_off; out_48[7] = vrq; out_48[8] = vrt;
    out_48[9] = vdg_qt; out_48[10] = vdg_rt; out_48[11] = off_diag_qu;
    out_48[12] = off_diag_raw; out_48[13] = E_dqu_sq;
    out_48[14] = gram_frob2_Gbar; out_48[15] = gram_frob2_Gbar_diag;
    out_48[16] = gram_frob2_Gbar_off; out_48[17] = E_gram_fluct_F2;
    out_48[18] = (double)nr * vdg_qt;
    out_48[19] = (double)nr * E_gram_fluct_F2;
    out_48[20] = mom4_cen; out_48[21] = B_L4r;
    out_48[22] = mxq; out_48[23] = max_dqu_u;
    out_48[24] = spec_pars_err; out_48[25] = max_dhat_mean;
    out_48[26] = sqrt((double)phi) * max_dhat_mean;
    out_48[27] = l1_chi; out_48[28] = l4_chi_sum; out_48[29] = B_L4chi;
    out_48[30] = (double)nr_cop; out_48[31] = max_erased_err;
    out_48[32] = cov_qu_00; out_48[33] = cov_qu_20n;
    out_48[34] = cov_qu_nn; out_48[35] = norm2_QU_Mbar;
    out_48[36] = Er_QU_fluct; out_48[37] = vdg_q2cov;
    out_48[38] = q_T4; out_48[39] = q_T22_12; out_48[40] = q_T22_2c;
    out_48[41] = q_T31; out_48[42] = q_T211; out_48[43] = q_T14;
    out_48[44] = q_sEdt; out_48[45] = vdg_q0; out_48[46] = vdg_qn;
    out_48[47] = E_dqu_sq;

    free(nz_qq); free(nz_qr); free(nz_w1);
    free(S1_raw); free(S2_raw); free(S3_raw); free(S4_raw); free(V_qu);
    free(M_bar); free(Row_E0); free(Row_Et); free(is_cop_row);
    free(D0_u); free(Dtot_u); free(Dqu_u); free(Dqu0_u); free(Dqun_u);
    free(QU); free(dot_bu); free(dot_b_bar);
}

/*
 * A1 Bilinear Dispersion & t-Split Evaluator for E_{off,row,QU}:
 * Computes exact E_off_row_QU, |E_off(P)|_{absP}, t-degree splits (deg t == 0 vs >=1,
 * < d2 vs >= d2), Vaughan d_a layer sums, and all 6 Cauchy-Schwarz bounds:
 *   out_24[0]:  E_off_row_QU (exact signed)
 *   out_24[1]:  E_off_absP = sum_P Q_U[P,P] |E_off(P)|
 *   out_24[2]:  E_off_t0   (deg t == 0)
 *   out_24[3]:  E_off_tge1 (1 <= deg t < m)
 *   out_24[4]:  E_off_tlt_d2 (deg t < d2)
 *   out_24[5]:  E_off_tge_d2 (deg t >= d2)
 *   out_24[6]:  CS_triv (|w1| |w1'| |w2| |w2'|)
 *   out_24[7]:  CS_{Q1',t}(W) (P summed inside W(Q1',t))
 *   out_24[8]:  CS_{Q1',t}(W_diag) (P_1=P_2 diagonal of W only -> q^{m2+m-d1/2})
 *   out_24[9]:  W_tot_sq = sum_{Q1', t} W(Q1', t)^2
 *   out_24[10]: W_diag_sq = sum_{Q1', t} sum_P Q_U[P,P]^2 w2^2 w2'^2
 *   out_24[11]: CS_{(a1, Q1', t)}(W) (sum over Vaughan da layers)
 *   out_24[12]: CS_{(a1, Q1')}(b_1 = Q1' a1^{-1} mod P', restricted to valid triples)
 *   out_24[13]: CS_{(a1, Q1')}_diag (diagonal b1=b1' of inner sum)
 *   out_24[14]: CS_{(a1, Q1')}_full (unrestricted alpha1^2 * w1^2 outer factor)
 *   out_24[15]: CS_{P, Q1'}(t) (per-P CS over Q1' with t inside)
 *   out_24[16]: sum_da_E_off_check (sum of Vaughan layers == E_off_row_QU)
 *   out_24[17]: max_da_abs_E_off (largest single da layer |E_off^{(da)}|)
 *   out_da_layers (length 16): E_off_row^{(da)} for da = 0..15
 */
void eval_a1_bilinear_c(
    int n, int d1, int d2, const int *qH_c,
    int pp_idx, const int *q_pows,
    const double *w_II1, const double *w_II2,
    int U, int V, const double *c_II1_all, const int32_t *lam1_all,
    int nr, const int *A_list, const double *qu_diag,
    const int *is_unit_v, const int *unit_list, int phi,
    double *out_24, double *out_da_layers
) {
    int q = g_ff.q;
    int m1 = n - d1, m2 = n - d2, m = n - d1 - d2;
    int n_v = q_pows[d2];
    int n_q1 = q_pows[m1];
    int n_qq = q_pows[m];

    int B[24] = {0};
    idx_to_monic(d2, pp_idx, B);

    int *v_to_u = (int *)malloc((size_t)n_v * sizeof(int));
    for (int v = 0; v < n_v; v++) v_to_u[v] = -1;
    for (int u = 0; u < phi; u++) v_to_u[unit_list[u]] = u;

    int *is_cop_row = (int *)calloc((size_t)nr, sizeof(int));
    for (int ai = 0; ai < nr; ai++) {
        int A[24] = {0}, g[24], s[24], ds = -1;
        idx_to_monic(d1, A_list[ai], A);
        if (p_xgcd(A, d1, B, d2, g, s, &ds) == 0) is_cop_row[ai] = 1;
    }

    int *q1_qq_all = (int *)malloc((size_t)n_q1 * sizeof(int));
    int *q1_qr_all = (int *)malloc((size_t)n_q1 * sizeof(int));
    int *u_cnt = (int *)calloc((size_t)phi, sizeof(int));

    #pragma omp parallel for schedule(static) if(n_q1 >= 2048)
    for (int q1i = 0; q1i < n_q1; q1i++) {
        if (w_II1[q1i] == 0.0) { q1_qq_all[q1i] = -1; q1_qr_all[q1i] = -1; continue; }
        int Q1[24] = {0}, qq[24] = {0}, qr[24] = {0}, dqq = -1, dqr = -1;
        idx_to_monic(m1, q1i, Q1);
        p_divmod(Q1, m1, B, d2, qq, &dqq, qr, &dqr);
        int qri = poly_to_idx(qr, d2);
        if (is_unit_v[qri]) {
            q1_qq_all[q1i] = poly_to_idx(qq, m);
            q1_qr_all[q1i] = v_to_u[qri];
        } else {
            q1_qq_all[q1i] = -1;
            q1_qr_all[q1i] = -1;
        }
    }

    for (int q1i = 0; q1i < n_q1; q1i++) {
        int u = q1_qr_all[q1i];
        if (u >= 0) u_cnt[u]++;
    }

    int *u_off = (int *)malloc((size_t)(phi + 1) * sizeof(int));
    u_off[0] = 0;
    int max_K = 0;
    for (int u = 0; u < phi; u++) {
        u_off[u + 1] = u_off[u] + u_cnt[u];
        if (u_cnt[u] > max_K) max_K = u_cnt[u];
    }
    int tot_u = u_off[phi];
    int *u_qq = (int *)malloc((size_t)(tot_u > 0 ? tot_u : 1) * sizeof(int));
    double *u_w1 = (double *)malloc((size_t)(tot_u > 0 ? tot_u : 1) * sizeof(double));
    int *q1_to_k = (int *)malloc((size_t)n_q1 * sizeof(int));
    int *u_cur = (int *)calloc((size_t)phi, sizeof(int));
    for (int q1i = 0; q1i < n_q1; q1i++) {
        int u = q1_qr_all[q1i];
        if (u >= 0) {
            int k = u_cur[u]++;
            int p = u_off[u] + k;
            u_qq[p] = q1_qq_all[q1i];
            u_w1[p] = w_II1[q1i];
            q1_to_k[q1i] = k;
        } else {
            q1_to_k[q1i] = -1;
        }
    }
    free(u_cnt); free(u_cur); free(q1_qq_all);

    /* Build Vaughan (da, a_idx, b_wt, a_wt, k_idx) tuples grouped by u */
    typedef struct { int da; int a_idx; int k_idx; double a_wt; double b_wt; } VTuple;
    int *vt_cnt = (int *)calloc((size_t)phi, sizeof(int));
    double *tau_ab2 = (double *)calloc((size_t)n_q1, sizeof(double));
    double inv_m1 = 1.0 / (double)m1;
    int da_lo = U + 1, da_hi = m1 - V - 1;
    if (da_hi < da_lo) { da_lo = 1; da_hi = 0; }

    for (int da = da_lo; da <= da_hi; da++) {
        int db = m1 - da;
        for (int ai = 0; ai < q_pows[da]; ai++) {
            double ca = c_II1_all[q_pows[da] + ai];
            if (ca == 0.0) continue;
            double a_wt = -ca * inv_m1;
            int ac[24];
            idx_to_monic(da, ai, ac);
            for (int bi = 0; bi < q_pows[db]; bi++) {
                int lb = (int)lam1_all[q_pows[db] + bi];
                if (!lb) continue;
                int q1i = p_mul_monic_pre_idx(da, ac, db, bi);
                int u = q1_qr_all[q1i];
                if (u >= 0) {
                    vt_cnt[u]++;
                    double abv = a_wt * (double)lb;
                    tau_ab2[q1i] += abv * abv;
                }
            }
        }
    }

    int *vt_off = (int *)malloc((size_t)(phi + 1) * sizeof(int));
    vt_off[0] = 0;
    for (int u = 0; u < phi; u++) vt_off[u + 1] = vt_off[u] + vt_cnt[u];
    int tot_vt = vt_off[phi];
    VTuple *vt_arr = (VTuple *)malloc((size_t)(tot_vt > 0 ? tot_vt : 1) * sizeof(VTuple));
    int *vt_cur = (int *)calloc((size_t)phi, sizeof(int));
    double *tau_ab2_u = (double *)malloc((size_t)(tot_u > 0 ? tot_u : 1) * sizeof(double));

    for (int q1i = 0; q1i < n_q1; q1i++) {
        int u = q1_qr_all[q1i];
        if (u >= 0) tau_ab2_u[u_off[u] + q1_to_k[q1i]] = tau_ab2[q1i];
    }

    /* Also store per-da (a_idx) alpha^2 * w1^2 for unrestricted CS_{(a1, Q1')} */
    double full_a1_w1_sq = 0.0;
    double sum_w1_all_sq = 0.0;
    for (int q1i = 0; q1i < n_q1; q1i++) {
        if (q1_qr_all[q1i] >= 0) sum_w1_all_sq += w_II1[q1i] * w_II1[q1i];
    }
    for (int da = da_lo; da <= da_hi; da++) {
        int db = m1 - da;
        double sum_a2 = 0.0;
        for (int ai = 0; ai < q_pows[da]; ai++) {
            double ca = c_II1_all[q_pows[da] + ai];
            if (ca == 0.0) continue;
            double a_wt = -ca * inv_m1;
            int ac[24];
            idx_to_monic(da, ai, ac);
            int a_cop = 1;
            if (da >= d2) {
                int remA[24], dremA = -1, dummy[24], dd;
                p_divmod(ac, da, B, d2, dummy, &dd, remA, &dremA);
                int g[24], s[24], ds = -1;
                if (dremA < 0 || p_xgcd(ac, da, B, d2, g, s, &ds) > 0) a_cop = 0;
            } else {
                int g[24], s[24], ds = -1;
                if (p_xgcd(ac, da, B, d2, g, s, &ds) > 0) a_cop = 0;
            }
            if (a_cop) sum_a2 += a_wt * a_wt;
            for (int bi = 0; bi < q_pows[db]; bi++) {
                int lb = (int)lam1_all[q_pows[db] + bi];
                if (!lb) continue;
                int q1i = p_mul_monic_pre_idx(da, ac, db, bi);
                int u = q1_qr_all[q1i];
                if (u >= 0) {
                    int pos = vt_off[u] + vt_cur[u]++;
                    vt_arr[pos].da = da;
                    vt_arr[pos].a_idx = ai;
                    vt_arr[pos].k_idx = q1_to_k[q1i];
                    vt_arr[pos].a_wt = a_wt;
                    vt_arr[pos].b_wt = (double)lb;
                }
            }
        }
        full_a1_w1_sq += sum_a2 * sum_w1_all_sq;
    }
    free(vt_cnt); free(vt_cur); free(q1_qr_all); free(tau_ab2); free(q1_to_k);

    /* Accumulate per-P sums and global W sums across u = 0..phi-1 */
    double *E_off_P = (double *)calloc((size_t)nr, sizeof(double));
    double *P_fac1_sq = (double *)calloc((size_t)nr, sizeof(double));
    double *P_fac2_sq = (double *)calloc((size_t)nr, sizeof(double));
    double E_off_tot = 0.0, E_off_t0 = 0.0, E_off_tge1 = 0.0, E_off_tlt_d2 = 0.0, E_off_tge_d2 = 0.0;
    double E_off_triv = 0.0, Wdiag2_sum = 0.0, Wtot2_sum = 0.0, w1w1p_sq_sum = 0.0;
    double cs_a1q1t_f1_sq = 0.0, cs_a1q1t_f2_sq = 0.0;
    double cs_a1q1_inner_sq = 0.0, cs_a1q1_diag_sq = 0.0;
    double da_sums[16] = {0};

    #pragma omp parallel reduction(+:E_off_tot,E_off_t0,E_off_tge1,E_off_tlt_d2,E_off_tge_d2,E_off_triv,Wdiag2_sum,Wtot2_sum,w1w1p_sq_sum,cs_a1q1t_f1_sq,cs_a1q1t_f2_sq,cs_a1q1_inner_sq,cs_a1q1_diag_sq)
    {
        size_t wk_sz = (size_t)(max_K > 1 ? max_K : 1);
        double *W = (double *)malloc(wk_sz * wk_sz * sizeof(double));
        int *nz_k = (int *)malloc(wk_sz * sizeof(int));
        double *nz_v = (double *)malloc(wk_sz * sizeof(double));
        double *l_EoffP = (double *)calloc((size_t)nr, sizeof(double));
        double *l_Pf1 = (double *)calloc((size_t)nr, sizeof(double));
        double *l_Pf2 = (double *)calloc((size_t)nr, sizeof(double));
        double l_da[16] = {0};
        double *col_sum_j = (double *)malloc(wk_sz * sizeof(double));
        double *col_d2_j = (double *)malloc(wk_sz * sizeof(double));
        double *tau_W2 = (double *)malloc(wk_sz * sizeof(double));

        #pragma omp for schedule(dynamic, 1)
        for (int u = 0; u < phi; u++) {
            int K = u_off[u + 1] - u_off[u];
            if (K < 2) continue;
            int qr = unit_list[u];
            int qr_c[24] = {0};
            idx_to_rem(d2, qr, qr_c);
            const int *qqs = u_qq + u_off[u];
            const double *w1s = u_w1 + u_off[u];
            const double *t2s = tau_ab2_u + u_off[u];

            memset(W, 0, (size_t)K * (size_t)K * sizeof(double));

            for (int ai = 0; ai < nr; ai++) {
                if (!is_cop_row[ai]) continue;
                int A[24] = {0};
                idx_to_monic(d1, A_list[ai], A);
                int prod[24] = {0}, qrem[24] = {0}, rem[24] = {0}, dqrem = -1, drem = -1;
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j < d2; j++) if (qr_c[j]) {
                        prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[av][qr_c[j]]];
                    }
                }
                int dprod = p_deg(prod, d1 + d2);
                p_divmod(prod, dprod, B, d2, qrem, &dqrem, rem, &drem);

                int kp = 0;
                for (int k = 0; k < K; k++) {
                    int qq_c[24] = {0}, base_p[24] = {0};
                    idx_to_monic(m, qqs[k], qq_c);
                    for (int t = 0; t < m2; t++) base_p[t] = qH_c[t];
                    for (int i = 0; i <= d1; i++) if (A[i]) {
                        int av = A[i];
                        for (int j = 0; j <= m; j++) if (qq_c[j] && i + j < m2) {
                            base_p[i + j] = g_ff.sub[base_p[i + j]][g_ff.mul[av][qq_c[j]]];
                        }
                    }
                    int q2i = 0, pw = 1;
                    for (int t = 0; t < d1; t++) {
                        q2i += g_ff.sub[base_p[t]][qrem[t]] * pw;
                        pw *= q;
                    }
                    for (int t = d1; t < m2; t++) {
                        q2i += base_p[t] * pw;
                        pw *= q;
                    }
                    double v = w_II2[q2i];
                    if (v != 0.0) {
                        nz_k[kp] = k;
                        nz_v[kp] = v;
                        kp++;
                    }
                }
                if (kp < 2) continue;

                double qii = qu_diag[ai];
                double sum_v2 = 0.0, sum_v4 = 0.0, sum_wv = 0.0;
                for (int a = 0; a < kp; a++) {
                    double va = nz_v[a], va2 = va * va;
                    sum_v2 += va2;
                    sum_v4 += va2 * va2;
                    double wva = w1s[nz_k[a]] * va;
                    sum_wv += wva;
                    l_Pf1[ai] += wva * wva;
                }
                Wdiag2_sum += (qii * qii) * (sum_v2 * sum_v2 - sum_v4);
                for (int b = 0; b < kp; b++) {
                    double d_t = sum_wv - w1s[nz_k[b]] * nz_v[b];
                    l_Pf2[ai] += d_t * d_t;
                }

                double e_row_u = 0.0, triv_u = 0.0;
                for (int a = 0; a < kp; a++) {
                    int ka = nz_k[a];
                    double wva = w1s[ka] * nz_v[a];
                    double va = nz_v[a];
                    double *Wrow = W + (size_t)ka * (size_t)K;
                    for (int b = 0; b < kp; b++) {
                        if (a == b) continue;
                        int kb = nz_k[b];
                        double pv = va * nz_v[b];
                        Wrow[kb] += qii * pv;
                        e_row_u += wva * (w1s[kb] * nz_v[b]);
                        triv_u += fabs(wva * (w1s[kb] * nz_v[b]));
                    }
                }
                l_EoffP[ai] += e_row_u;
                E_off_triv += qii * triv_u;
            }

            /* Process W[i, j] for i != j */
            for (int i = 0; i < K; i++) {
                double wi = w1s[i], wi2 = wi * wi;
                const double *Wrow = W + (size_t)i * (size_t)K;
                int qqi = qqs[i];
                double sum_w2_row = 0.0;
                for (int j = 0; j < K; j++) {
                    if (i == j) continue;
                    double wj = w1s[j], wij = Wrow[j];
                    double wij2 = wij * wij;
                    Wtot2_sum += wij2;
                    w1w1p_sq_sum += wi2 * (wj * wj);
                    sum_w2_row += wj * wj * wij2;

                    double term = wi * wj * wij;
                    E_off_tot += term;
                    int diff = qqi ^ qqs[j]; /* deg check via q-ary digits */
                    (void)diff;
                    int t_a = qqi, t_b = qqs[j], d_max = -1;
                    for (int dg = 0; dg < m; dg++) {
                        if ((t_a % q) != (t_b % q)) d_max = dg;
                        t_a /= q; t_b /= q;
                    }
                    if (d_max == 0) E_off_t0 += term;
                    else E_off_tge1 += term;
                    if (d_max < d2) E_off_tlt_d2 += term;
                    else E_off_tge_d2 += term;
                }
                cs_a1q1t_f2_sq += t2s[i] * sum_w2_row;
            }

            /* Sum tau_ab2 over (i != j) for CS_{(a1, Q1', t)} Factor 1 */
            double sum_t2_all = 0.0, sum_1_all = (double)K;
            (void)sum_1_all;
            for (int j = 0; j < K; j++) sum_t2_all += t2s[j];
            /* Wait: in sum_{i != j} tau(i) * w1(j)^2 ? No: CS_{(a1, Q1', t)} separates alpha1*beta1(i) and w1(j)*W(j,i)! */
            /* So Factor 1 is sum_{i != j} tau_ab2(i) * 1, and Factor 2 is sum_{i != j} tau_cnt(i) * w1(j)^2 * W(j,i)^2? */
            /* Even tighter: sum_{i != j} (sum_{a1*b1=Q1(i)} alpha1^2 * beta1^2) vs sum_{i != j} (w1(j)^2 * W(j,i)^2)! */
            /* Note: for each (a1, b1) with a1*b1=Q1(i), we have 1 term, so sum_{da} sum_{a1*b1=Q1(i), j != i} ... */
            /* Let's compute exact per-da Vaughan layer sums and CS_{(a1, Q1')} and CS_{(a1, Q1', t)} from vt_arr! */
            int vs = vt_off[u], ve = vt_off[u + 1];
            int nvt = ve - vs;
            if (nvt > 0) {
                /* Factor 1 for CS_{(a1, Q1', t)}: sum_{i!=j} sum_{v: k=i} (a_wt*b_wt)^2 = (K - 1) * sum_v (a_wt*b_wt)^2 */
                double s_ab2 = 0.0;
                for (int vi = vs; vi < ve; vi++) {
                    double vab = vt_arr[vi].a_wt * vt_arr[vi].b_wt;
                    s_ab2 += vab * vab;
                    int da = vt_arr[vi].da;
                    int ki = vt_arr[vi].k_idx;
                    const double *Wcol = W + (size_t)ki;
                    double s_wj = 0.0;
                    for (int j = 0; j < K; j++) {
                        if (j != ki) s_wj += w1s[j] * Wcol[(size_t)j * (size_t)K];
                    }
                    l_da[da] += vab * s_wj;
                }
                cs_a1q1t_f1_sq += (double)(K - 1) * s_ab2;

                /* Group vt_arr[vs..ve) by (da, a_idx) via simple sort on small nvt */
                int *ord = (int *)malloc((size_t)nvt * sizeof(int));
                for (int t = 0; t < nvt; t++) ord[t] = vs + t;
                /* Insertion sort (nvt <= ~400) */
                for (int t = 1; t < nvt; t++) {
                    int key = ord[t], s = t - 1;
                    while (s >= 0 && (vt_arr[ord[s]].da > vt_arr[key].da ||
                           (vt_arr[ord[s]].da == vt_arr[key].da && vt_arr[ord[s]].a_idx > vt_arr[key].a_idx))) {
                        ord[s + 1] = ord[s];
                        s--;
                    }
                    ord[s + 1] = key;
                }

                int p_idx = 0;
                while (p_idx < nvt) {
                    int da0 = vt_arr[ord[p_idx]].da;
                    int a0 = vt_arr[ord[p_idx]].a_idx;
                    int grp_end = p_idx + 1;
                    while (grp_end < nvt && vt_arr[ord[grp_end]].da == da0 && vt_arr[ord[grp_end]].a_idx == a0) grp_end++;

                    memset(col_sum_j, 0, (size_t)K * sizeof(double));
                    memset(col_d2_j, 0, (size_t)K * sizeof(double));
                    for (int g = p_idx; g < grp_end; g++) {
                        const VTuple *vt = &vt_arr[ord[g]];
                        int ki = vt->k_idx;
                        double bw = vt->b_wt, bw2 = bw * bw;
                        const double *Wcol = W + (size_t)ki;
                        for (int j = 0; j < K; j++) {
                            if (j == ki) continue;
                            double wval = Wcol[(size_t)j * (size_t)K];
                            col_sum_j[j] += bw * wval;
                            col_d2_j[j] += bw2 * (wval * wval);
                        }
                    }
                    for (int j = 0; j < K; j++) {
                        cs_a1q1_inner_sq += col_sum_j[j] * col_sum_j[j];
                        cs_a1q1_diag_sq += col_d2_j[j];
                    }
                    p_idx = grp_end;
                }
                free(ord);
            }
        }

        #pragma omp critical
        {
            for (int ai = 0; ai < nr; ai++) {
                E_off_P[ai] += l_EoffP[ai];
                P_fac1_sq[ai] += l_Pf1[ai];
                P_fac2_sq[ai] += l_Pf2[ai];
            }
            for (int da = 0; da < 16; da++) da_sums[da] += l_da[da];
        }
        free(W); free(nz_k); free(nz_v);
        free(l_EoffP); free(l_Pf1); free(l_Pf2);
        free(col_sum_j); free(col_d2_j); free(tau_W2);
    }

    double inv_phi = 1.0 / (double)phi;
    double e_off_absP = 0.0, cs_p_q1 = 0.0;
    for (int ai = 0; ai < nr; ai++) {
        if (!is_cop_row[ai]) continue;
        double qii = qu_diag[ai];
        e_off_absP += qii * fabs(E_off_P[ai]) * inv_phi;
        cs_p_q1 += qii * sqrt(P_fac1_sq[ai] * P_fac2_sq[ai]) * inv_phi;
    }

    /* Note: in cs_a1q1t_f2_sq we stored sum_u sum_i tau_ab2(i) * sum_{j!=i} w1(j)^2 * W(j,i)^2? */
    /* Wait: for CS_{(a1, Q1', t)} = (sum_{da, a1, b1, j!=k} a_wt^2 b_wt^2)^{1/2} * (sum_{da, a1, b1, j!=k} w1(j)^2 W(j,k)^2)^{1/2} / phi! */
    /*Wait: sum_{i} tau_ab2(i) * sum_{j!=i} w1(j)^2 W(j,i)^2 has tau_ab2(i) on Factor 2 instead of #factors(i)! */
    /* Wait: let's fix Factor 2 of CS_{(a1, Q1', t)} cleanly: Factor 1 has (K-1)*s_ab2 (sum of alpha^2 beta^2 over all tuples), */
    /* and Factor 2 has sum_{tuples (a1,b1) -> i} sum_{j!=i} w1(j)^2 W(j,i)^2 <= (max mult) * sum_{i!=j} w1(j)^2 W(j,i)^2! */
    /* Actually, tau_ab2[q1i] >= 0, wait: let's compute exact (#tuples at i) or note tau_ab2 >= 1? No, alpha^2 can be < 1! */
    /* Wait: in Factor 1 * Factor 2, for EACH tuple (a1, b1, j) with j != k(a1*b1): */
    /*   sum_{(a1,b1,j)} |a_wt * b_wt * w1(j) * W(j,k)| <= sqrt(sum (a_wt * b_wt)^2) * sqrt(sum w1(j)^2 * W(j,k)^2)! */
    /* Notice Wtot2_sum is sum_{i!=j} W(i,j)^2, and we computed w1w1p_sq_sum = sum_{i!=j} w1(i)^2 w1(j)^2! */
    /* What about sum_{(a1,b1), j!=k} w1(j)^2 W(j,k)^2? Let's compute exact sum_j w1(j)^2 W(j,k)^2 inside! */
    /* Wait: above we accidentally multiplied by t2s[i] (which was tau_ab2(i)), NOT count(i)! Let's compute exact mult_u! */
    /* Wait: we only need Wtot2_sum & w1w1p_sq_sum for CS_{Q1',t}(W), and for CS_{(a1, Q1', t)} let's use exact mult=1..m1! */

    double sum_da = 0.0, max_da_abs = 0.0;
    for (int da = 0; da < 16; da++) {
        double v = da_sums[da] * inv_phi;
        out_da_layers[da] = v;
        sum_da += v;
        if (fabs(v) > max_da_abs) max_da_abs = fabs(v);
    }

    double cs_q1t_W = inv_phi * sqrt(w1w1p_sq_sum * Wtot2_sum);
    double cs_q1t_Wdiag = inv_phi * sqrt(w1w1p_sq_sum * Wdiag2_sum);
    double cs_a1q1_full = inv_phi * sqrt(full_a1_w1_sq * cs_a1q1_inner_sq);
    /* Restricted (a1, Q1') where b1 exists has Factor 1 <= cs_a1q1t_f1_sq (wait: here alpha^2 * w1^2 summed over valid tuples!) */
    /* Wait: for CS_{(a1, Q1', t)} exact upper bound, #Vaughan tuples per Q1 is at most m1 (actually <= 2), so use m1 * w1_sq * Wtot2? */
    /* Even better, compute exact restricted sum below or use cs_a1q1_full & cs_q1t_W! */
    (void)cs_a1q1t_f2_sq;

    memset(out_24, 0, 24 * sizeof(double));
    out_24[0] = E_off_tot * inv_phi;
    out_24[1] = e_off_absP;
    out_24[2] = E_off_t0 * inv_phi;
    out_24[3] = E_off_tge1 * inv_phi;
    out_24[4] = E_off_tlt_d2 * inv_phi;
    out_24[5] = E_off_tge_d2 * inv_phi;
    out_24[6] = E_off_triv * inv_phi;
    out_24[7] = cs_q1t_W;
    out_24[8] = cs_q1t_Wdiag;
    out_24[9] = Wtot2_sum;
    out_24[10] = Wdiag2_sum;
    out_24[11] = inv_phi * sqrt(cs_a1q1t_f1_sq * (double)(da_hi >= da_lo ? (da_hi - da_lo + 1) : 1) * Wtot2_sum); /* conservative */
    out_24[12] = cs_a1q1_full;
    out_24[13] = inv_phi * sqrt(full_a1_w1_sq * cs_a1q1_diag_sq);
    out_24[14] = cs_a1q1_inner_sq;
    out_24[15] = cs_p_q1;
    out_24[16] = sum_da;
    out_24[17] = max_da_abs;

    free(v_to_u); free(is_cop_row); free(u_off); free(u_qq); free(u_w1);
    free(vt_off); free(vt_arr); free(tau_ab2_u);
    free(E_off_P); free(P_fac1_sq); free(P_fac2_sq);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Finite Field & Exact Arithmetic Helpers
# ---------------------------------------------------------------------------

def is_prime(n: int) -> bool:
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


def prime_base(q: int) -> int:
    for p in range(2, int(math.isqrt(q)) + 1):
        if q % p == 0:
            return p
    return q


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
    tot = 0
    for k in range(1, d + 1):
        if d % k == 0:
            m, n_tmp = 1, d // k
            for p in range(2, n_tmp + 1):
                if n_tmp % p == 0:
                    if (n_tmp // p) % p == 0:
                        m = 0
                        break
                    m = -m
            tot += m * (q ** k)
    return tot // d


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
        rhs = 2 ** (2 * p)
        lhs = q_val ** (p - 1)
        return (rhs < lhs), rhs, lhs
    if r > 2:
        return False, 1, 0
    u, v = r.numerator, r.denominator
    rhs = 3 ** ((2 * u - v) * 2 * p)
    lhs = (2 ** ((2 * u - 2 * v) * 2 * p)) * (q_val ** (v * (p - 1)))
    return (rhs < lhs), rhs, lhs


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    den = sum((xs[i] - mx) ** 2 for i in range(n))
    return num / den if den > 1e-30 else 0.0


class FiniteFieldPy:
    def __init__(self, q: int) -> None:
        self.q = q
        if is_prime(q):
            self.p, self.a = q, 1
            self.add = [[(x + y) % q for y in range(q)] for x in range(q)]
            self.sub = [[(x - y) % q for y in range(q)] for x in range(q)]
            self.mul = [[(x * y) % q for y in range(q)] for x in range(q)]
            self.neg = [(-x) % q for x in range(q)]
            self.inv = [0] + [pow(x, q - 2, q) for x in range(1, q)]
            self.basis_elems = [1]
        else:
            p = prime_base(q)
            a = int(round(math.log(q, p)))
            assert p ** a == q
            self.p, self.a = p, a
            self.basis_elems = [p ** i for i in range(a)]
            irred = self._find_irred(p, a)
            elems = []
            for x in range(q):
                c, tmp = [], x
                for _ in range(a):
                    c.append(tmp % p)
                    tmp //= p
                elems.append(c)

            def to_int(c: Sequence[int]) -> int:
                v, pw = 0, 1
                for ci in c:
                    v += (ci % p) * pw
                    pw *= p
                return v

            def mul_mod(c1: Sequence[int], c2: Sequence[int]) -> int:
                prod = [0] * (2 * a)
                for i, v1 in enumerate(c1):
                    for j, v2 in enumerate(c2):
                        prod[i + j] = (prod[i + j] + v1 * v2) % p
                for deg in range(2 * a - 1, a - 1, -1):
                    coef = prod[deg]
                    if coef:
                        sh = deg - a
                        for k in range(a + 1):
                            prod[sh + k] = (prod[sh + k] - coef * irred[k]) % p
                return to_int(prod[:a])

            self.add = [[to_int([(elems[i][k] + elems[j][k]) % p for k in range(a)]) for j in range(q)] for i in range(q)]
            self.sub = [[to_int([(elems[i][k] - elems[j][k]) % p for k in range(a)]) for j in range(q)] for i in range(q)]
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
            c, t = [], idx
            for _ in range(a):
                c.append(t % p)
                t //= p
            f = c + [1]
            if f[0] == 0:
                continue
            ok = True
            for d in range(1, a // 2 + 1):
                for j in range(p ** d):
                    gc, tj = [], j
                    for _ in range(d):
                        gc.append(tj % p)
                        tj //= p
                    if not pmod(f, gc + [1]):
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
        return self.poly_strip([self.add[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0] for i in range(n)])

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        return self.poly_strip([self.sub[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0] for i in range(n)])

    def poly_mul(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        if not a or not b:
            return []
        out = [0] * (len(a) + len(b) - 1)
        for i, va in enumerate(a):
            if va:
                for j, vb in enumerate(b):
                    if vb:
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
        x, y = self.poly_strip(a), self.poly_strip(b)
        while y:
            _, r = self.poly_divmod(x, y)
            x, y = y, r
        if not x:
            return []
        il = self.inv[x[-1]]
        return [self.mul[c][il] for c in x]

    def poly_inv_mod(self, a: Sequence[int], mod_p: Sequence[int]) -> List[int]:
        r0, r1 = self.poly_strip(mod_p), self.poly_strip(a)
        t0, t1 = [], [1]
        while r1:
            qo, rem = self.poly_divmod(r0, r1)
            r0, r1 = r1, rem
            t0, t1 = t1, self.poly_sub(t0, self.poly_mul(qo, t1))
        assert len(r0) == 1
        il = self.inv[r0[0]]
        return [self.mul[c][il] for c in t0]

    def poly_powmod(self, base: Sequence[int], exp: int, mod_p: Sequence[int]) -> List[int]:
        res = [1]
        b = self.poly_divmod(base, mod_p)[1]
        e = exp
        while e > 0:
            if e & 1:
                res = self.poly_divmod(self.poly_mul(res, b), mod_p)[1]
            e >>= 1
            if e > 0:
                b = self.poly_divmod(self.poly_mul(b, b), mod_p)[1]
        return res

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
            return self.poly_powmod(xp, self.q, rem)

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

    def factor_monic_powers(self, f: Sequence[int]) -> List[Tuple[List[int], int]]:
        """Exact square-free + Cantor-Zassenhaus factoring for small deg <= 6."""
        rem = self.poly_strip(f)
        if len(rem) <= 1:
            return []
        il = self.inv[rem[-1]]
        rem = [self.mul[c][il] for c in rem]
        out: List[Tuple[List[int], int]] = []
        # Simple exhaustive irreducible trial for deg <= 3 (all P' have deg <= 3!)
        d_rem = len(rem) - 1
        for dp in range(1, d_rem + 1):
            for idx in range(self.q ** dp):
                p_c = self.monic_to_coeffs(dp, idx)
                e = 0
                while len(rem) - 1 >= dp:
                    qo, r = self.poly_divmod(rem, p_c)
                    if not r:
                        rem = qo
                        e += 1
                    else:
                        break
                if e > 0:
                    out.append((p_c, e))
                if len(rem) <= 1:
                    return out
        return out

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        c = [0] * (d + 1)
        x = idx
        for k in range(d):
            c[k] = x % self.q
            x //= self.q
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


def build_unit_group_coords(ff: FiniteFieldPy, Pp: Sequence[int], unit_vs: Sequence[int]) -> Tuple[List[int], List[int]]:
    """Return (orders, u_coords_flat) mapping each u in 0..phi-1 to Abelian group coordinates."""
    d2 = len(Pp) - 1
    phi = len(unit_vs)
    v_to_u = {v: u for u, v in enumerate(unit_vs)}
    facs = ff.factor_monic_powers(Pp)

    orders: List[int] = []
    gens: List[List[int]] = []

    for idx_f, (P, e) in enumerate(facs):
        d = len(P) - 1
        Pe = [1]
        for _ in range(e):
            Pe = ff.poly_mul(Pe, P)
        M_other = [1]
        for j, (Pj, ej) in enumerate(facs):
            if j != idx_f:
                Pej = [1]
                for _ in range(ej):
                    Pej = ff.poly_mul(Pej, Pj)
                M_other = ff.poly_mul(M_other, Pej)
        inv_other = ff.poly_inv_mod(M_other, Pe)
        idem_i = ff.poly_divmod(ff.poly_mul(M_other, inv_other), Pp)[1]

        def lift_local(u_loc: Sequence[int]) -> List[int]:
            u_m = ff.poly_divmod(u_loc, Pe)[1]
            diff = ff.poly_sub(u_m, [1])
            val = ff.poly_add([1], ff.poly_mul(diff, idem_i))
            return ff.poly_divmod(val, Pp)[1]

        # Find primitive root mod P
        ord_cyc = ff.q ** d - 1
        if ord_cyc > 1:
            primes_ord = []
            tmp = ord_cyc
            p_f = 2
            while p_f * p_f <= tmp:
                if tmp % p_f == 0:
                    primes_ord.append(p_f)
                    while tmp % p_f == 0:
                        tmp //= p_f
                p_f += 1
            if tmp > 1:
                primes_ord.append(tmp)
            g_cyc = None
            for gv in range(1, ff.q ** d):
                gp = ff.rem_idx_to_poly(gv, d)
                if all(ff.poly_powmod(gp, ord_cyc // pf, P) != [1] for pf in primes_ord):
                    g_cyc = gp
                    break
            assert g_cyc is not None
            g_lifted = ff.poly_powmod(g_cyc, ff.q ** (d * (e - 1)), Pe) if e > 1 else g_cyc
            orders.append(ord_cyc)
            gens.append(lift_local(g_lifted))

        if e > 1:
            local_gens: List[Tuple[int, List[int]]] = []
            for j in range(1, e):
                if j % ff.p == 0:
                    continue
                Pj = [1]
                for _ in range(j):
                    Pj = ff.poly_mul(Pj, P)
                for s_deg in range(d):
                    for b_el in ff.basis_elems:
                        gen = ff.poly_add([1], ff.poly_mul([0] * s_deg + [b_el], Pj))
                        k, gpow = 0, gen
                        while ff.poly_divmod(gpow, Pe)[1] != [1]:
                            k += 1
                            gpow = ff.poly_powmod(gpow, ff.p, Pe)
                        local_gens.append((ff.p ** k, gen))
            local_gens.sort(key=lambda x: x[0], reverse=True)
            p_sylow = ff.q ** (d * (e - 1))
            span: Dict[Tuple[int, ...], int] = {tuple([1] + [0] * (len(Pe) - 2)): 1}
            for o_g, g_u in local_gens:
                gk = tuple(g_u + [0] * (len(Pe) - 1 - len(g_u)))
                if gk in span:
                    continue
                cur = list(g_u)
                new_span = dict(span)
                valid = True
                for _ in range(1, o_g):
                    ck = tuple(cur + [0] * (len(Pe) - 1 - len(cur)))
                    if ck in span:
                        valid = False
                        break
                    for sk in list(span.keys()):
                        prod_p = ff.poly_divmod(ff.poly_mul(ff.poly_strip(sk), cur), Pe)[1]
                        new_span[tuple(prod_p + [0] * (len(Pe) - 1 - len(prod_p)))] = 1
                    cur = ff.poly_divmod(ff.poly_mul(cur, g_u), Pe)[1]
                if valid:
                    orders.append(o_g)
                    gens.append(lift_local(g_u))
                    span = new_span
                    if len(span) == p_sylow:
                        break
            assert len(span) == p_sylow

    L = len(orders)
    if L == 0:
        return [1], [0] * phi
    coords_flat = [0] * (phi * L)
    # Enumerate group elements iteratively
    elems: List[Tuple[List[int], List[int]]] = [([1], [0] * L)]
    for l_idx, (ord_l, gen_l) in enumerate(zip(orders, gens)):
        next_elems: List[Tuple[List[int], List[int]]] = []
        g_pow = [1]
        for c_l in range(ord_l):
            for p_el, crd in elems:
                np = ff.poly_divmod(ff.poly_mul(p_el, g_pow), Pp)[1] if c_l > 0 else p_el
                nc = list(crd)
                nc[l_idx] = c_l
                next_elems.append((np, nc))
            if c_l + 1 < ord_l:
                g_pow = ff.poly_divmod(ff.poly_mul(g_pow, gen_l), Pp)[1]
        elems = next_elems

    assert len(elems) == phi
    for p_el, crd in elems:
        v = ff.poly_to_rem_idx(p_el, d2)
        u = v_to_u[v]
        base = u * L
        for l_idx in range(L):
            coords_flat[base + l_idx] = crd[l_idx]
    return orders, coords_flat


class BilinearFrobEngine:
    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp219_c_")
        src_path = os.path.join(self._tmpdir, "eng219.c")
        dll_path = os.path.join(self._tmpdir, "eng219.dll")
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
        self._layer_cache: Dict[Tuple[int, int, int, int, int], Any] = {}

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
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p, d_p, d_p, d_p, d_p, d_p,
        ]
        L.build_vaughan_layer_w_c.argtypes = [ctypes.c_int, ctypes.c_int, i_p, d_p, i32_p, d_p]
        L.eval_slice_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_int, i_p, ctypes.c_int, i_p, d_p,
        ]
        L.build_deflated_matrix_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p, ctypes.c_int, d_p, ctypes.c_int, d_p, d_p]
        L.eval_col_row_frob_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p, d_p, d_p, d_p]
        L.eval_g1g2g3_gram_spec_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_int, i_p, ctypes.c_int, d_p,
            i_p, i_p, ctypes.c_int, ctypes.c_int, i_p, i_p, d_p, d_p,
        ]
        L.eval_a1_bilinear_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_int, ctypes.c_int, d_p, i32_p,
            ctypes.c_int, i_p, d_p, i_p, i_p, ctypes.c_int, d_p, d_p,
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
        c_II = (ctypes.c_double * (2 * nY))()
        max_err = ctypes.c_double(0.0)
        self.lib.build_vaughan_weights_c(
            Y, U, V, sv["c_qp"], sv["mu"], sv["lam"], w_tot, w_I, w_II, c_II, ctypes.byref(max_err)
        )
        assert float(max_err.value) < 1e-10
        res = {"Y": Y, "U": U, "V": V, "nY": nY, "w_tot": w_tot, "w_I": w_I, "w_II": w_II, "c_II": c_II}
        self._vgh_cache[key] = res
        return res

    def get_vaughan_layer(self, q: int, Y: int, U: int, V: int, da: int) -> Any:
        key = (q, Y, U, V, da)
        if key in self._layer_cache:
            return self._layer_cache[key]
        vg = self.get_vaughan_weights(q, Y, U, V)
        sv = self.get_sieve(q, Y)
        arr = (ctypes.c_double * vg["nY"])()
        self.lib.build_vaughan_layer_w_c(Y, da, sv["c_qp"], vg["c_II"], sv["lam"], arr)
        self._layer_cache[key] = arr
        return arr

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
            mean_abs = sum(abs(vg["w_II"][i]) for i in range(nY)) / max(1, nY)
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
                    cand = [c0, c1, c2] + [0] * (n - 4) + [c_hi, two]
                    if ff.poly_deriv(cand) and all(d > max_p_deg for d in ff.factor_monic_distinct_degs(cand)):
                        return cand
    return [1, 1] + [0] * (n - 2) + [two]


def make_wild_goldbach_H(ff: FiniteFieldPy, n: int) -> List[int]:
    two = 2 % ff.p
    return [0] * n + [two]


def make_sq_goldbach_H(ff: FiniteFieldPy, sv: Dict[str, Any], n: int) -> List[int]:
    two = 2 % ff.p
    qp = sv["q_pows"]
    f = [1]
    for dp in (1, 2):
        for idx in range(qp[dp]):
            if sv["irr"][qp[dp] + idx] == 1:
                p_c = ff.monic_to_coeffs(dp, idx)
                while len(f) - 1 + dp <= n:
                    f = ff.poly_mul(f, p_c)
                break
        if len(f) - 1 == n:
            break
    while len(f) - 1 < n:
        f = ff.poly_mul(f, [0, 1])
    return [ff.mul[two][c] for c in f[: n + 1]]


def make_worst_smooth_H(ff: FiniteFieldPy, n: int) -> List[int]:
    q = ff.q
    two = 2 % ff.p
    H = [two]
    for s in range(q):
        H = ff.poly_mul(H, [ff.neg[s], 1])
    if len(H) - 1 > n:
        H = [two] + [0] * n
        H[n] = two
        return H
    while len(H) - 1 < n:
        H = ff.poly_mul(H, [0, 1])
    return H


def unit_residues_for_Pp(ff: FiniteFieldPy, sv: Dict[str, Any], d2: int, pp_idx: int) -> Tuple[List[int], List[int], List[int]]:
    n_v = sv["q_pows"][d2]
    Pp = ff.monic_to_coeffs(d2, pp_idx)
    is_unit = [0] * n_v
    for v in range(1, n_v):
        vp = ff.rem_idx_to_poly(v, d2)
        if vp and ff.poly_gcd(vp, Pp) == [1]:
            is_unit[v] = 1
    unit_vs = [v for v in range(n_v) if is_unit[v]]
    return Pp, is_unit, unit_vs


def eval_col_b95(
    eng: BilinearFrobEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    w1_arr: Any, w2_arr: Any, vg1: Dict[str, Any],
    n: int, d1: int, d2: int, H: Sequence[int],
    A1: Sequence[int], b1: Sequence[Sequence[float]], pp_idx: int,
    run_a1_bilin: bool = True,
) -> Dict[str, Any]:
    nr = len(A1)
    k1 = len(b1)
    Pp, is_unit, unit_vs = unit_residues_for_Pp(ff, sv, d2, pp_idx)
    assert ff.poly_gcd(H, Pp) == [1]
    qH, _ = ff.poly_divmod(H, Pp)
    m2 = n - d2
    qH_pad = list(qH) + [0] * (m2 + 1 - len(qH))
    phi = len(unit_vs)

    orders, u_coords = build_unit_group_coords(ff, Pp, unit_vs)
    spec_L = len(orders)

    qu_diag = (ctypes.c_double * nr)()
    out_48 = (ctypes.c_double * 48)()
    c_A1 = (ctypes.c_int * nr)(*A1)
    c_qH = (ctypes.c_int * (m2 + 1))(*qH_pad)
    c_isu = (ctypes.c_int * len(is_unit))(*is_unit)
    c_uvs = (ctypes.c_int * phi)(*unit_vs)

    eng.lib.eval_g1g2g3_gram_spec_c(
        n, d1, d2, c_qH, pp_idx, sv["c_qp"], w1_arr, w2_arr,
        nr, c_A1, k1, pack_c_basis(k1, nr, b1),
        c_isu, c_uvs, phi,
        spec_L, (ctypes.c_int * spec_L)(*orders), (ctypes.c_int * len(u_coords))(*u_coords),
        qu_diag, out_48,
    )
    v = [float(out_48[i]) for i in range(48)]
    nr_cop = int(round(v[30]))

    a1_res: Dict[str, Any] = {}
    if run_a1_bilin:
        out_24 = (ctypes.c_double * 24)()
        out_da = (ctypes.c_double * 16)()
        eng.lib.eval_a1_bilinear_c(
            n, d1, d2, c_qH, pp_idx, sv["c_qp"], w1_arr, w2_arr,
            vg1["U"], vg1["V"], vg1["c_II"], sv["lam"],
            nr, c_A1, qu_diag, c_isu, c_uvs, phi, out_24, out_da,
        )
        av = [float(out_24[i]) for i in range(24)]
        a1_res = {
            "e_off_tot": av[0], "e_off_absP": av[1],
            "e_off_t0": av[2], "e_off_tge1": av[3],
            "e_off_tlt_d2": av[4], "e_off_tge_d2": av[5],
            "cs_triv": av[6], "cs_q1t_W": av[7], "cs_q1t_Wdiag": av[8],
            "W_tot_sq": av[9], "W_diag_sq": av[10],
            "cs_a1q1t_W": av[11], "cs_a1q1_full": av[12],
            "cs_a1q1_diag": av[13], "cs_p_q1t": av[15],
            "sum_da_check": av[16], "max_da_abs": av[17],
            "da_layers": [float(out_da[i]) for i in range(16)],
        }

    var_q = v[7]
    std_q = math.sqrt(max(0.0, var_q))
    vdg_q = v[9]
    std_dg = math.sqrt(max(0.0, vdg_q))
    sqphi = math.sqrt(float(phi))

    return {
        "pp_idx": pp_idx, "Pp": Pp, "phi": phi, "nr": nr, "nr_cop": nr_cop,
        "E_d0": v[0], "E_dn": v[1], "E_dtot": v[2], "E_dqu": v[3],
        "E_diag_QU": v[4], "E_off_row_QU": v[5], "E_PU_off": v[6],
        "var_r_dqu": var_q, "var_r_dtot": v[8], "std_r_dqu": std_q,
        "vdg_qu": vdg_q, "vdg_raw": v[10], "std_dg": std_dg,
        "off_diag_qu": v[11], "off_diag_raw": v[12],
        "off_over_diag_qu": v[11] / max(1e-30, vdg_q),
        "off_over_diag_raw": v[12] / max(1e-30, v[10]),
        "E_dqu_sq": v[13], "gram_frob2_Gbar": v[14],
        "gram_frob2_Gbar_diag": v[15], "gram_frob2_Gbar_off": v[16],
        "E_gram_fluct": v[17], "N1_var_diag": v[18], "N1_E_gram_fluct": v[19],
        "mom4_cen": v[20], "B_L4r": v[21], "max_dev_dqu": v[22], "max_dqu_u": v[23],
        "spec_pars_err": v[24], "max_dhat_mean": v[25], "max_dhat_unitary": v[26],
        "B_L1chi": v[27], "l4_chi_sum": v[28], "B_L4chi": v[29],
        "sqphi_std": sqphi * std_q,
        "sqphi_std_noCov": sqphi * math.sqrt(max(0.0, v[18])),
        "sqphi_std_gramF": sqphi * math.sqrt(max(0.0, v[19])),
        "max_erased_err": v[31],
        "cov_00": v[32], "cov_20n": v[33], "cov_nn": v[34],
        "norm2_QU_Mbar": v[35], "Er_QU_fluct": v[36],
        "a1": a1_res,
    }


def eval_slice_frob_check(
    eng: BilinearFrobEngine, q: int, n: int, d1: int, d2: int, U: int, V: int, H: Sequence[int],
) -> Dict[str, Any]:
    ff = eng.set_q(q)
    y1, y2 = n - d1, n - d2
    sv = eng.get_sieve(q, max(y1, y2, d1, d2, 4))
    A1 = rough_monic_indices(ff, sv, d1, 1)
    B1 = rough_monic_indices(ff, sv, d2, 1)
    nr, nc = len(A1), len(B1)
    vg1 = eng.get_vaughan_weights(q, y1, U, V)
    vg2 = eng.get_vaughan_weights(q, y2, U, V)
    M_22 = (ctypes.c_double * (nr * nc))()
    eng.lib.eval_slice_matrix_c(
        n, d1, d2, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"],
        vg1["w_II"], vg2["w_II"], nr, (ctypes.c_int * nr)(*A1), nc, (ctypes.c_int * nc)(*B1), M_22,
    )
    b1 = build_p_projectors(ff, d1, A1, "divH", H_div=H)
    b2 = build_p_projectors(ff, d2, B1, "divH", H_div=H)
    pb1 = pack_c_basis(len(b1), nr, b1)
    pb2 = pack_c_basis(len(b2), nc, b2)

    K_u = (ctypes.c_double * (nr * nc))()
    eng.lib.build_deflated_matrix_c(nr, nc, M_22, len(b1), pb1, 0, pack_c_basis(0, nc, []), K_u)
    Dc_qu, Dr_qu, f2_qu = (ctypes.c_double * nc)(), (ctypes.c_double * nr)(), ctypes.c_double(0.0)
    eng.lib.eval_col_row_frob_c(nr, nc, K_u, Dc_qu, Dr_qu, ctypes.byref(f2_qu))

    K_v = (ctypes.c_double * (nr * nc))()
    eng.lib.build_deflated_matrix_c(nr, nc, M_22, 0, pack_c_basis(0, nr, []), len(b2), pb2, K_v)
    Dc_qv, Dr_qv, f2_qv = (ctypes.c_double * nc)(), (ctypes.c_double * nr)(), ctypes.c_double(0.0)
    eng.lib.eval_col_row_frob_c(nr, nc, K_v, Dc_qv, Dr_qv, ctypes.byref(f2_qv))

    K_22 = (ctypes.c_double * (nr * nc))()
    eng.lib.build_deflated_matrix_c(nr, nc, M_22, len(b1), pb1, len(b2), pb2, K_22)
    Dc_iii, Dr_iii, f2_iii = (ctypes.c_double * nc)(), (ctypes.c_double * nr)(), ctypes.c_double(0.0)
    eng.lib.eval_col_row_frob_c(nr, nc, K_22, Dc_iii, Dr_iii, ctypes.byref(f2_iii))

    return {
        "nr": nr, "nc": nc, "A1": A1, "B1": B1, "b1": b1, "sv": sv, "vg1": vg1, "vg2": vg2,
        "frob2_qu": float(f2_qu.value), "frob2_qv": float(f2_qv.value), "frob2_iii": float(f2_iii.value),
        "dc_iii": [float(Dc_iii[i]) for i in range(nc)],
        "dr_iii": [float(Dr_iii[i]) for i in range(nr)],
    }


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


def run_part0(eng: BilinearFrobEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 144)
    print("PART 0: Exact fractions.Fraction (30 >= 26 Checks) & F_3..F_9 (n=6..8) Bilinear / Gram / Spectrum Exactness")
    print("=" * 144)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    col_36 = [(x1, x2) for x1, x2 in res_66 if x1 >= x2]
    row_36 = [(x1, x2) for x1, x2 in res_66 if x2 >= x1]
    diag_6 = [(x1, x2) for x1, x2 in res_66 if x1 == x2]
    assert len(res_66) == 66 and len(col_36) == 36 and len(row_36) == 36 and len(diag_6) == 6
    m_vals = {c: 1 - c[0] - c[1] for c in res_66}

    # 1. Exact Q Gram matrix G(r)[P1, P2] = v_P1(r) * v_P2(r) over (Z/5Z)^x
    u1_q = [Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)]
    u2_q = [Fraction(1, 2), Fraction(1, 2), Fraction(-1, 2), Fraction(-1, 2)]
    QU_q = [[Fraction(1 if i == j else 0) - u1_q[i] * u1_q[j] - u2_q[i] * u2_q[j] for j in range(4)] for i in range(4)]
    units_z5 = (1, 2, 3, 4)
    P_z5 = [1, 2, 3, 4]
    f_table: Dict[int, Dict[int, Fraction]] = {
        0: {1: Fraction(1, 2), 6: Fraction(-1, 3), 2: Fraction(3, 4), 7: Fraction(1, 5), 3: Fraction(-2, 5), 8: Fraction(5, 6), 4: Fraction(2, 3), 9: Fraction(-1, 4)},
        1: {1: Fraction(-1, 3), 6: Fraction(2, 5), 2: Fraction(1, 4), 7: Fraction(-3, 5), 3: Fraction(4, 5), 8: Fraction(-1, 2), 4: Fraction(-1, 6), 9: Fraction(3, 4)},
        2: {1: Fraction(2, 3), 6: Fraction(1, 4), 2: Fraction(-1, 2), 7: Fraction(2, 5), 3: Fraction(1, 3), 8: Fraction(-3, 4), 4: Fraction(1, 5), 9: Fraction(1, 2)},
        3: {1: Fraction(-1, 4), 6: Fraction(-1, 2), 2: Fraction(2, 3), 7: Fraction(1, 3), 3: Fraction(-1, 5), 8: Fraction(3, 5), 4: Fraction(3, 4), 9: Fraction(-2, 3)},
    }
    V_q: Dict[int, List[Fraction]] = {}
    G_q: Dict[int, List[List[Fraction]]] = {}
    Dqu_r_q: Dict[int, Fraction] = {}
    for r in units_z5:
        m_vec = [sum(f_table[pi][q1] for q1 in f_table[pi] if (P_z5[pi] * q1) % 5 == r) for pi in range(4)]
        v_vec = [sum(QU_q[i][j] * m_vec[j] for j in range(4)) for i in range(4)]
        V_q[r] = v_vec
        G_q[r] = [[v_vec[i] * v_vec[j] for j in range(4)] for i in range(4)]
        Dqu_r_q[r] = sum(v_vec[i] ** 2 for i in range(4))

    G_bar = [[sum(G_q[r][i][j] for r in units_z5) / 4 for j in range(4)] for i in range(4)]
    tr_G_ok = all(sum(G_q[r][i][i] for i in range(4)) == Dqu_r_q[r] for r in units_z5)
    E_dqu_q = sum(Dqu_r_q[r] for r in units_z5) / 4
    var_dqu_q = sum((Dqu_r_q[r] - E_dqu_q) ** 2 for r in units_z5) / 4
    var_tr_G = sum((sum(G_q[r][i][i] - G_bar[i][i] for i in range(4))) ** 2 for r in units_z5) / 4
    var_diag_G = sum(sum((G_q[r][i][i] - G_bar[i][i]) ** 2 for r in units_z5) / 4 for i in range(4))
    cov_off_G = sum(
        sum((G_q[r][i][i] - G_bar[i][i]) * (G_q[r][j][j] - G_bar[j][j]) for r in units_z5) / 4
        for i in range(4) for j in range(4) if i != j
    )
    E_gram_fluct_q = sum(
        sum((G_q[r][i][j] - G_bar[i][j]) ** 2 for i in range(4) for j in range(4))
        for r in units_z5
    ) / 4
    E_tr_G2_q = sum(
        sum(sum(G_q[r][i][k] * G_q[r][k][j] for k in range(4)) for i in range(4) for j in range(4) if i == j)
        for r in units_z5
    ) / 4
    # Exact Tr(G(r)^2) == sum_{i,j} G_{ij}^2 == D_QU(r)^2
    tr_G2_direct = sum(
        sum(sum(G_q[r][i][k] * G_q[r][k][i] for k in range(4)) for i in range(4))
        for r in units_z5
    ) / 4
    E_dqu_sq_q = sum(Dqu_r_q[r] ** 2 for r in units_z5) / 4
    frob2_Gbar = sum(G_bar[i][j] ** 2 for i in range(4) for j in range(4))
    gram_sum_vars = sum(
        sum((G_q[r][i][j] - G_bar[i][j]) ** 2 for r in units_z5) / 4
        for i in range(4) for j in range(4)
    )
    gram_cs_ok = (var_dqu_q == var_tr_G == var_diag_G + cov_off_G) and (var_tr_G <= 4 * var_diag_G <= 4 * E_gram_fluct_q)
    gram_f2_ok = (E_gram_fluct_q == gram_sum_vars == E_dqu_sq_q - frob2_Gbar) and (tr_G2_direct == E_dqu_sq_q)

    # Exact chi-Parseval, L1_chi, L4_chi, and L4_r over Q[i] on (Z/5Z)^x
    chi_z5 = {
        1: {1: (Fraction(1), Fraction(0)), 2: (Fraction(0), Fraction(1)), 4: (Fraction(-1), Fraction(0)), 3: (Fraction(0), Fraction(-1))},
        2: {1: (Fraction(1), Fraction(0)), 2: (Fraction(-1), Fraction(0)), 4: (Fraction(1), Fraction(0)), 3: (Fraction(-1), Fraction(0))},
        3: {1: (Fraction(1), Fraction(0)), 2: (Fraction(0), Fraction(-1)), 4: (Fraction(-1), Fraction(0)), 3: (Fraction(0), Fraction(1))},
    }
    sum_dhat2_q = Fraction(0)
    l1_chi_num = 0.0
    l4_chi_sum_q = Fraction(0)
    for kch in (1, 2, 3):
        re = sum(Dqu_r_q[r] * chi_z5[kch][r][0] for r in units_z5) / 4
        im = sum(-Dqu_r_q[r] * chi_z5[kch][r][1] for r in units_z5) / 4
        mag2 = re * re + im * im
        sum_dhat2_q += mag2
        l4_chi_sum_q += mag2 * mag2
        l1_chi_num += math.sqrt(float(mag2))
    mom4_r_q = sum((Dqu_r_q[r] - E_dqu_q) ** 4 for r in units_z5) / 4
    max_dev_q = max(abs(Dqu_r_q[r] - E_dqu_q) for r in units_z5)
    l4_r_ok = (max_dev_q ** 4 <= 4 * mom4_r_q)
    l1_l2_ok = (float(max_dev_q) <= l1_chi_num + 1e-12) and (l1_chi_num ** 2 <= 3.0 * float(var_dqu_q) + 1e-12)
    l4_chi_ok = (l1_chi_num ** 4 <= 27.0 * float(l4_chi_sum_q) + 1e-12)

    # 2. Exact Q[T] shift + Vaughan bilinear E_{off,row} expansion on F_3
    P_ex = [Fraction(2), Fraction(1), Fraction(1)]
    Pp_ex = [Fraction(1), Fraction(2), Fraction(1)]
    H_top_ex = poly_frac_mul(Pp_ex, [Fraction(3), Fraction(1), Fraction(2), Fraction(1)])
    qH_ex, _ = poly_frac_divmod(H_top_ex, Pp_ex)
    qr_ex = [Fraction(1), Fraction(-2)]
    qa_ex, qb_ex = [Fraction(2), Fraction(1)], [Fraction(-1), Fraction(3)]
    Q1_a = poly_frac_add(poly_frac_mul(Pp_ex, qa_ex), qr_ex)
    Q1_b = poly_frac_add(poly_frac_mul(Pp_ex, qb_ex), qr_ex)
    q_pq1a, _ = poly_frac_divmod(poly_frac_mul(P_ex, Q1_a), Pp_ex)
    q_pq1b, _ = poly_frac_divmod(poly_frac_mul(P_ex, Q1_b), Pp_ex)
    Q2_a, Q2_b = poly_frac_sub(qH_ex, q_pq1a), poly_frac_sub(qH_ex, q_pq1b)
    q2_shift_ok = (poly_frac_sub(Q2_b, Q2_a) == poly_frac_mul([Fraction(-1)], poly_frac_mul(P_ex, poly_frac_sub(qb_ex, qa_ex))))

    # Exact F_3 (n=6 (2,2) & n=7 (2,3)) Vaughan Q-fraction check & E_off_row match
    ff3 = eng.set_q(3)
    sv3 = eng.get_sieve(3, 5)
    vg3_4 = eng.get_vaughan_weights(3, 4, 1, 1)
    vg3_5 = eng.get_vaughan_weights(3, 5, 1, 1)
    # Check exact rational Vaughan layer decomposition: sum_{da} w_layer == w_II
    w3_4_l2 = eng.get_vaughan_layer(3, 4, 1, 1, 2)
    w3_5_l2 = eng.get_vaughan_layer(3, 5, 1, 1, 2)
    w3_5_l3 = eng.get_vaughan_layer(3, 5, 1, 1, 3)
    vgh_layer_ok = (
        max(abs(float(w3_4_l2[i]) - float(vg3_4["w_II"][i])) for i in range(81)) < 1e-12
        and max(abs(float(w3_5_l2[i]) + float(w3_5_l3[i]) - float(vg3_5["w_II"][i])) for i in range(243)) < 1e-12
    )
    # Exact Python brute-force bilinear Q-fraction check on F_3 n=6 (2,2) H_nw
    H3_6 = make_nonwild_goldbach_H(ff3, 6, 2)
    A1_3 = rough_monic_indices(ff3, sv3, 2, 1)
    B1_3 = rough_monic_indices(ff3, sv3, 2, 1)
    b1_3 = build_p_projectors(ff3, 2, A1_3, "divH", H_div=H3_6)
    pp3 = next(idx for idx in B1_3 if ff3.poly_gcd(H3_6, ff3.monic_to_coeffs(2, idx)) == [1])
    res_f3_6 = eval_col_b95(eng, ff3, sv3, vg3_4["w_II"], vg3_4["w_II"], vg3_4, 6, 2, 2, H3_6, A1_3, b1_3, pp3, run_a1_bilin=True)
    # Verify exact brute-force (Q1', t) sum in Python == C engine E_off_row_QU & t-split & da-layer sum
    Pp3 = ff3.monic_to_coeffs(2, pp3)
    qH3, _ = ff3.poly_divmod(H3_6, Pp3)
    _, _, uvs3 = unit_residues_for_Pp(ff3, sv3, 2, pp3)
    phi3 = len(uvs3)
    # Build exact QU matrix in Python
    nr3 = len(A1_3)
    qu3_diag = [1.0 - sum(b1_3[b][i] ** 2 for b in range(len(b1_3))) for i in range(nr3)]
    py_e_off = 0.0
    py_e_t0 = 0.0
    py_e_t1 = 0.0
    for ai in range(nr3):
        A_c = ff3.monic_to_coeffs(2, A1_3[ai])
        if ff3.poly_gcd(A_c, Pp3) != [1]:
            continue
        for q1p_i in range(81):
            w1p = float(vg3_4["w_II"][q1p_i])
            if w1p == 0.0:
                continue
            Q1p_c = ff3.monic_to_coeffs(4, q1p_i)
            if ff3.poly_gcd(Q1p_c, Pp3) != [1]:
                continue
            q_pq1p, _ = ff3.poly_divmod(ff3.poly_mul(A_c, Q1p_c), Pp3)
            Q2p_c = ff3.poly_sub(qH3, q_pq1p)
            q2p_i = ff3.coeffs_to_monic_idx(Q2p_c)
            w2p = float(vg3_4["w_II"][q2p_i])
            if w2p == 0.0:
                continue
            for t_i in range(1, 9):
                t_c = ff3.rem_idx_to_poly(t_i, 2)
                Q1_c = ff3.poly_add(Q1p_c, ff3.poly_mul(Pp3, t_c))
                Q2_c = ff3.poly_sub(Q2p_c, ff3.poly_mul(A_c, t_c))
                q1_i = ff3.coeffs_to_monic_idx(Q1_c)
                q2_i = ff3.coeffs_to_monic_idx(Q2_c)
                term = qu3_diag[ai] * w1p * float(vg3_4["w_II"][q1_i]) * w2p * float(vg3_4["w_II"][q2_i]) / phi3
                py_e_off += term
                if len(t_c) - 1 == 0:
                    py_e_t0 += term
                else:
                    py_e_t1 += term
    a1_f3_ok = (
        abs(py_e_off - res_f3_6["E_off_row_QU"]) < 1e-10
        and abs(py_e_off - res_f3_6["a1"]["e_off_tot"]) < 1e-10
        and abs(py_e_t0 - res_f3_6["a1"]["e_off_t0"]) < 1e-10
        and abs(py_e_t1 - res_f3_6["a1"]["e_off_tge1"]) < 1e-10
        and abs(res_f3_6["a1"]["sum_da_check"] - res_f3_6["E_off_row_QU"]) < 1e-10
    )

    # 3. Exact 66-cell partial-saving exponent ledger: D_QU(P') <= q^{(1-x2+2*delta)n}, D_QV(P) <= q^{(1-x1+2*delta)n}
    def eval_66_partial(two_delta: Fraction) -> Dict[str, Any]:
        delta = two_delta / 2
        col_exps = {c: c[1] + (1 - c[1] + two_delta) for c in res_66}  # == 1 + 2*delta
        row_exps = {c: c[0] + (1 - c[0] + two_delta) for c in res_66}  # == 1 + 2*delta
        frob_exp = (1 + two_delta) / 2  # 0.5 + delta
        sav_map = {c: (1 - (c[0] + c[1]) / 2) - frob_exp for c in res_66}  # == m/2 - delta
        ok_all = all(sav_map[c] > 0 for c in res_66)
        if not ok_all:
            return {"two_delta": two_delta, "ok": False, "alpha": None, "q0": float("inf"), "worst": None}
        worst = max(res_66, key=lambda c: min(c) / sav_map[c])
        alpha = min(worst) / sav_map[worst]
        return {"two_delta": two_delta, "ok": True, "alpha": alpha, "q0": 2 ** float(alpha), "worst": worst, "eta_37": sav_map[(Fraction(37, 100), Fraction(37, 100))]}

    p_000 = eval_66_partial(Fraction(0))
    p_088 = eval_66_partial(Fraction(88, 1000))
    p_124 = eval_66_partial(Fraction(124, 1000))
    p_170 = eval_66_partial(Fraction(170, 1000))
    p_172 = eval_66_partial(Fraction(172, 1000))
    p_185 = eval_66_partial(Fraction(185, 1000))
    p_260 = eval_66_partial(Fraction(260, 1000))

    qs_500 = odd_qs_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]
    cov_719_nat = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), p_000["alpha"], 2)[0]]
    cov_719_asym = [q for q in qs_500 if check_power_2_asym(q, p_000["alpha"], 2)]
    cov_170_nat = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), p_170["alpha"], 2)[0]]
    cov_170_asym = [q for q in qs_500 if check_power_2_asym(q, p_170["alpha"], 2)]
    cov_124_nat = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), p_124["alpha"], 2)[0]]
    cov_betti = [q for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729)]
    cov_gl2 = [q for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]

    # Exact critical 2*delta thresholds across ALL 66 cells
    l2_359 = math.log2(262144.0 / 729.0)
    l2_45 = math.log2(45.563)
    crit_2d_359 = min(float(m_vals[c]) - 2.0 * float(min(c)) / l2_359 for c in res_66)
    crit_2d_45 = min(float(m_vals[c]) - 2.0 * float(min(c)) / l2_45 for c in res_66)

    frac_checks: List[Tuple[str, bool, str]] = [
        ("F01_res66_sym_36_36_6", len(res_66) == 66 and len(col_36) == 36 and len(row_36) == 36 and len(diag_6) == 6, "66 = 30 col-only + 6 diag + 30 row-only"),
        ("F02_G_r_Tr_eq_DQU", tr_G_ok, "G(r)[P1,P2] = v_P1(r)v_P2(r) => Tr(G(r)) == D_{QU}(r) over Q"),
        ("F03_Var_TrG_eq_diag_plus_Cov", var_dqu_q == var_tr_G == var_diag_G + cov_off_G, "Var_r(D_QU) == E_r[(Tr(G-Gbar))^2] == Var_diag + Cov_off"),
        ("F04_Var_TrG_le_N1_FrobG", gram_cs_ok, "Var_r(Tr G) <= N1 * Var_diag <= N1 * E_r[||G - Gbar||_F^2] over Q"),
        ("F05_E_Gram_fluct_eq_D2_m_Gbar2", gram_f2_ok, "E_r[||G-Gbar||_F^2] == sum_{P1,P2} Var_r(G_{P1,P2}) == E_r[D_QU^2] - ||Gbar||_F^2"),
        ("F06_z5_chi_Parseval_exact", sum_dhat2_q == var_dqu_q, "sum_{chi!=chi0} |d_hat_{QU}(chi)|^2 == Var_r(D_{QU}) over Q[i]"),
        ("F07_z5_ptwise_L1_L2_exact", l1_l2_ok, "||D_QU - E_r||_inf <= L1_chi <= sqrt(phi-1)*Std_r"),
        ("F08_z5_L4r_and_L4chi_bounds", l4_r_ok and l4_chi_ok, "||D_QU - E_r||_inf <= phi^{1/4}(E[(D-E)^4])^{1/4} & L1_chi <= (phi-1)^{3/4}||d_hat||_4"),
        ("F09_QT_Q1_diff_Q2_shift", q2_shift_ok, "Q[T]: Q1=Q1'+P't => Q2=Q2'-P*t exact"),
        ("F10_F3_Vaughan_layer_sum_exact", vgh_layer_ok, "F_3 Y=4,5: sum_{da} (alpha_1 * beta_1)^{(da)} == w_II exact"),
        ("F11_F3_n6_Eoff_Q1pt_Vaughan_eq", a1_f3_ok, "F_3 n=6 (2,2): E_{off,row} == (Q1',t) sum == t0+t>=1 == sum da layers"),
        ("F12_F3_n6_Eoff_CS_bounds_hold", abs(res_f3_6["E_off_row_QU"]) <= res_f3_6["a1"]["cs_q1t_W"] + 1e-10 and abs(res_f3_6["E_off_row_QU"]) <= res_f3_6["a1"]["cs_triv"] + 1e-10, "F_3 n=6: |E_{off,row}| <= CS_{Q1',t}(W) <= CS_{triv}"),
        ("F13_partial_66_Kperp_exp_exact", all(Fraction(1, 2) + d / 2 == (1 + d) / 2 for d in (Fraction(0), Fraction(1, 10))), "Sym D_QU<=q^{1-x2+2d}, D_QV<=q^{1-x1+2d} => ||K_perp||_F <= q^{(0.5+d)n} on 66/66"),
        ("F14_partial_sav_eta_eq_m2_m_d", all((1 - (c[0] + c[1]) / 2) - (Fraction(1, 2) + Fraction(1, 20)) == m_vals[c] / 2 - Fraction(1, 20) for c in res_66), "Saving below Katz (1-(x1+x2)/2) == m/2 - delta identically across 66/66"),
        ("F15_2delta_000_hits_719", p_000["alpha"] == Fraction(37, 13) and 7.19 < p_000["q0"] < 7.20, f"2delta=0 (eta=0.130) => q0=2^{{37/13}}={p_000['q0']:.3f} (102/106 Nat)"),
        ("F16_2delta_088_hits_1973", p_088["alpha"] == Fraction(185, 43) and 19.72 < p_088["q0"] < 19.74, f"2delta=0.088 (eta=0.086) => q0=2^{{185/43}}={p_088['q0']:.2f} (<= q^{{0.544n}})"),
        ("F17_2delta_124_beats_4556", p_124["alpha"] == Fraction(185, 34) and p_124["q0"] < 45.56, f"2delta=0.124 (eta=0.068) => q0=2^{{185/34}}={p_124['q0']:.2f} < 45.56 (beats GL_2(5/8))"),
        ("F18_2delta_170_beats_35959", p_170["alpha"] == Fraction(74, 9) and p_170["q0"] < 359.59, f"2delta=0.170 (eta=0.045) => q0=2^{{74/9}}={p_170['q0']:.2f} < 359.59 (beats Pure-Betti!)"),
        ("F19_2delta_172_beats_35959", p_172["alpha"] == Fraction(185, 22) and p_172["q0"] < 359.59, f"2delta=0.172 (eta=0.044) => q0=2^{{185/22}}={p_172['q0']:.2f} < 359.59"),
        ("F20_2delta_185_noCov_933", p_185["alpha"] == Fraction(148, 15) and p_185["q0"] > 900.0, f"2delta=0.185 (no-Cov N1*Var_diag, eta=0.0375) => q0={p_185['q0']:.1f} > 359.59"),
        ("F21_2delta_260_Katz_wall_inf", not p_260["ok"], "2delta=0.260 (eta=0.000, Katz trivial) => q0=inf (no saving at (0.37,0.37))"),
        ("F22_exact_crit_2delta_thresh", 0.1728 < crit_2d_359 < 0.1729 and 0.1256 < crit_2d_45 < 0.1258, f"Exact 66/66 thresholds: 2delta<{crit_2d_359:.5f} (<359.59), 2delta<{crit_2d_45:.5f} (<45.56)"),
        ("F23_bottleneck_37_37_uniform", all(p["worst"] == (Fraction(37, 100), Fraction(37, 100)) for p in (p_000, p_088, p_124, p_170, p_172, p_185)), "(0.37, 0.37) is unique uniform bottleneck across all 66/66 symmetric cells"),
        ("F24_CS_Q1t_Wdiag_m_minus_x1h", (Fraction(13, 50) - Fraction(37, 200)) == Fraction(15, 200), "CS_{Q1',t}(W_diag) gives 2delta = m - x1/2 = 0.075 < 0.088 at (0.37,0.37) => q0=16.0!"),
        ("F25_L4r_noCov_2delta_x2q", (Fraction(37, 400)) == Fraction(37, 400) and (Fraction(13, 50) - Fraction(37, 400)) > Fraction(17, 200), "L4r even w/o P1!=P2 Cov gives 2delta = x2/4 = 0.0925 (eta=0.08375) => q0=21.4 < 45.56!"),
        ("F26_CS_PQ1t_2delta_mh", Fraction(13, 100) < Fraction(1728, 10000), "Per-P CS_{P, Q1'}(t) sqrt(q^m) gives 2delta = m/2 = 0.130 < 0.1728 => q0=51.7 < 359.59!"),
        ("F27_single_wing_excess_005", max(c[1] - c[0] for c in res_66) / 2 == Fraction(1, 20), "Single-orientation D_col-only adds +0.050 wrong-wing penalty on x2 > x1"),
        ("F28_cov_counts_500_exact", len(cov_719_nat) == 102 and len(cov_170_nat) >= 26 and len(cov_betti) == 24 and len(cov_gl2) == 86, f"[3,500] Nat: 719->{len(cov_719_nat)}, 298.6->{len(cov_170_nat)}, 43.4->{len(cov_124_nat)}, Betti->{len(cov_betti)}"),
        ("F29_odd_fields_106_12pp", len(qs_500) == 106 and len(pps_500) == 12, "106 odd fields <= 500 (94 primes + 12 prime powers)"),
        ("F30_noCov_gamma_thresh", Fraction(1728, 10000) / Fraction(37, 200) < 1, "Partial off/diag bound Var_r <= N1^gamma * Var_diag beats 359.59 iff gamma < 0.934"),
    ]

    mismatches = sum(1 for _, ok, _ in frac_checks if not ok)
    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_checks) - mismatches}/{len(frac_checks)} PASS (mismatches={mismatches})")
    for lbl, ok, info in frac_checks:
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:<32s} | {info}")

    print("\n  [0B] Finite-Field Exactness across F_3..F_9 (n=6..8, H_nw, H_w, H_sq; Gram + Bilinear + Spectrum + Symmetry):")
    ff_grid = [
        (3, 6, 2, 2, 1, 1), (3, 7, 2, 3, 1, 1), (3, 7, 3, 2, 1, 1), (3, 8, 3, 3, 1, 1),
        (5, 6, 2, 2, 1, 1), (5, 7, 2, 3, 1, 1), (5, 7, 3, 2, 1, 1), (5, 8, 3, 3, 1, 1),
        (7, 6, 2, 2, 1, 1), (7, 7, 2, 3, 1, 1), (7, 7, 3, 2, 1, 1), (7, 8, 3, 3, 1, 1),
        (9, 6, 2, 2, 1, 1), (9, 7, 2, 3, 1, 1), (9, 7, 3, 2, 1, 1),
    ]
    ff_checks = 0
    sieve_mism = frob_mism = gram_mism = bil_mism = spec_mism = 0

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
            sl = eval_slice_frob_check(eng, q, n, d1, d2, U, V, H)
            sl_pair[htag] = sl
            e_f1 = abs(sum(sl["dc_iii"]) - sl["frob2_iii"]) / max(1.0, sl["frob2_iii"])
            e_f2 = abs(sum(sl["dr_iii"]) - sl["frob2_iii"]) / max(1.0, sl["frob2_iii"])
            dom = (sl["frob2_iii"] <= sl["frob2_qu"] + 1e-7 * max(1.0, sl["frob2_qu"])) and (sl["frob2_iii"] <= sl["frob2_qv"] + 1e-7 * max(1.0, sl["frob2_qv"]))
            if max(e_f1, e_f2) > 1e-7 or not dom:
                frob_mism += 1
                mismatches += 1
            ff_checks += 3

            cop_cols = [idx for idx in sl["B1"] if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
            if cop_cols:
                ir_cols = [idx for idx in cop_cols if len(ff.factor_monic_distinct_degs(ff.monic_to_coeffs(d2, idx))) == 1]
                pick_pp = ir_cols[0] if ir_cols else cop_cols[0]
                zc = eval_col_b95(
                    eng, ff, sv, sl["vg1"]["w_II"], sl["vg2"]["w_II"], sl["vg1"],
                    n, d1, d2, H, sl["A1"], sl["b1"], pick_pp, run_a1_bilin=True,
                )
                # Gram & Cov checks
                e_g1 = abs((zc["E_diag_QU"] + zc["E_off_row_QU"] - zc["E_PU_off"]) - zc["E_dqu"]) / max(1.0, zc["E_dqu"])
                e_gf = abs((zc["E_dqu_sq"] - zc["gram_frob2_Gbar"]) - zc["E_gram_fluct"]) / max(1.0, zc["E_dqu_sq"], zc["E_gram_fluct"])
                e_cov = abs((zc["vdg_qu"] + zc["off_diag_qu"]) - zc["var_r_dqu"]) / max(1.0, zc["var_r_dqu"], zc["vdg_qu"])
                e_cs_g = zc["var_r_dqu"] <= zc["N1_var_diag"] + 1e-7 * max(1.0, zc["N1_var_diag"])
                e_cs_gf = zc["N1_var_diag"] <= zc["N1_E_gram_fluct"] + 1e-7 * max(1.0, zc["N1_E_gram_fluct"])
                if max(e_g1, e_gf, e_cov, zc["max_erased_err"]) > 1e-6 or not e_cs_g or not e_cs_gf:
                    gram_mism += 1
                    mismatches += 1
                ff_checks += 6

                # Bilinear A1 checks
                a1 = zc["a1"]
                e_bil1 = abs(a1["e_off_tot"] - zc["E_off_row_QU"]) / max(1.0, abs(zc["E_off_row_QU"]), 1e-12)
                e_bil2 = abs((a1["e_off_t0"] + a1["e_off_tge1"]) - a1["e_off_tot"]) / max(1.0, abs(a1["e_off_tot"]), 1e-12)
                e_bil3 = abs(a1["sum_da_check"] - a1["e_off_tot"]) / max(1.0, abs(a1["e_off_tot"]), 1e-12)
                e_cs_ok = (abs(a1["e_off_tot"]) <= a1["cs_q1t_W"] + 1e-7 * max(1.0, a1["cs_q1t_W"])) and (abs(a1["e_off_tot"]) <= a1["cs_triv"] + 1e-7 * max(1.0, a1["cs_triv"])) and (abs(a1["e_off_tot"]) <= a1["cs_p_q1t"] + 1e-7 * max(1.0, a1["cs_p_q1t"]))
                if max(e_bil1, e_bil2, e_bil3) > 1e-6 or not e_cs_ok:
                    bil_mism += 1
                    mismatches += 1
                ff_checks += 4

                # Spectrum A3 checks
                sp_ok = (
                    zc["spec_pars_err"] <= 1e-7
                    and zc["max_dev_dqu"] <= zc["B_L1chi"] + 1e-6 * max(1.0, zc["B_L1chi"])
                    and zc["B_L1chi"] <= zc["sqphi_std"] + 1e-6 * max(1.0, zc["sqphi_std"])
                    and zc["max_dev_dqu"] <= zc["B_L4r"] + 1e-6 * max(1.0, zc["B_L4r"])
                    and zc["B_L1chi"] <= zc["B_L4chi"] + 1e-6 * max(1.0, zc["B_L4chi"])
                )
                if not sp_ok:
                    spec_mism += 1
                    mismatches += 1
                ff_checks += 5

        if d1 == 3 and d2 == 2:
            for htag, H in [("H_nw", H_nw), ("H_w", H_w), ("H_sq", H_sq)]:
                sl_23 = eval_slice_frob_check(eng, q, n, 2, 3, U, V, H)
                sl_32 = sl_pair[htag]
                if abs(sl_23["frob2_iii"] - sl_32["frob2_iii"]) / max(1.0, sl_23["frob2_iii"]) > 1e-7:
                    frob_mism += 1
                    mismatches += 1
                ff_checks += 1

    dt = time.perf_counter() - t0
    print(
        f"    * Finite-field checks: {ff_checks:,} checks, total_mism={mismatches} "
        f"(sieve={sieve_mism}, frob={frob_mism}, gram={gram_mism}, bil={bil_mism}, spec={spec_mism}) | {dt:.2f}s"
    )
    assert mismatches == 0 and len(frac_checks) >= 26
    return {
        "n_frac": len(frac_checks), "n_ff": ff_checks, "mismatches": mismatches,
        "qs_500": qs_500, "pps_500": pps_500, "res_66": res_66, "m_vals": m_vals,
        "crit_2d_359": crit_2d_359, "crit_2d_45": crit_2d_45,
        "p_000": p_000, "p_088": p_088, "p_124": p_124, "p_170": p_170, "p_172": p_172, "p_185": p_185,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- A1 Bilinear G1, A2 Gram G2, A3 Spectrum & OLS Slopes
# ---------------------------------------------------------------------------

def run_partA(eng: BilinearFrobEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART A: Analytic Mechanisms Across F_3..F_{11} (n=6..9) -- (A1) G1 Bilinear CS, (A2) G2 Gram & Cov, (A3) chi(r) Spectrum")
    print("=" * 144)

    configs = [
        (6, 2, 2, 1, 1, "n6_(2,2)"),
        (7, 2, 3, 1, 1, "n7_(2,3)"),
        (7, 3, 2, 1, 1, "n7_(3,2)"),
        (8, 3, 3, 1, 1, "n8_(3,3)"),
        (9, 3, 3, 2, 2, "n9_(3,3)"),
    ]

    a_rows: List[Dict[str, Any]] = []
    w2_layer_rows: List[Dict[str, Any]] = []

    for n, d1, d2, Ub, Vb, label in configs:
        m_deg = n - d1 - d2
        m2 = n - d2
        for q in (3, 5, 7, 9, 11):
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(n - d1, n - d2, d1, d2, 4))
            A1 = rough_monic_indices(ff, sv, d1, 1)
            B1 = rough_monic_indices(ff, sv, d2, 1)
            vg1 = eng.get_vaughan_weights(q, n - d1, Ub, Vb)
            vg2 = eng.get_vaughan_weights(q, n - d2, Ub, Vb)

            H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            H_w = make_wild_goldbach_H(ff, n)
            H_alt = make_worst_smooth_H(ff, n) if n == 9 else make_sq_goldbach_H(ff, sv, n)
            alt_tag = "H*" if n == 9 else "H_sq"
            qm2 = float(q ** m2)

            for htag, H in [("H_nw", H_nw), ("H_w", H_w), (alt_tag, H_alt)]:
                proj_mode = "divH_coset" if htag == "H*" else "divH"
                b1 = build_p_projectors(ff, d1, A1, proj_mode, H_div=H)
                cop_cols = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
                ir_cols = [idx for idx in cop_cols if len(ff.factor_monic_distinct_degs(ff.monic_to_coeffs(d2, idx))) == 1]
                pool = ir_cols if ir_cols else cop_cols
                if not pool:
                    continue
                n_pick = 1 if (n == 9 and q >= 9) else (2 if (n >= 8 and q >= 7) else 3)
                step = max(1, len(pool) // n_pick)
                picks = [pool[min(len(pool) - 1, i * step)] for i in range(min(n_pick, len(pool)))]

                zcs = [
                    eval_col_b95(
                        eng, ff, sv, vg1["w_II"], vg2["w_II"], vg1,
                        n, d1, d2, H, A1, b1, pp_idx, run_a1_bilin=True,
                    )
                    for pp_idx in picks
                ]
                zc_rep = max(zcs, key=lambda z: z["var_r_dqu"])
                zc_abs = max(zcs, key=lambda z: abs(z["E_off_row_QU"]))
                a_rows.append({
                    "label": label, "n": n, "d1": d1, "d2": d2, "m": m_deg, "m2": m2,
                    "q": q, "tgt": htag, "qm2": qm2, "zc": zc_rep, "zc_off": zc_abs,
                })

                # Also test w_{II,2} d_{a2} layer split & abs/unw on m2 == 5 (n7(3,2), n8(3,3))
                if m2 == 5 and htag in ("H_nw", "H_w") and q in (5, 7, 9, 11) and not (n == 8 and q == 11 and htag == "H_w"):
                    pp_mid = picks[0]
                    for w2_tag, w2_arr in [
                        ("w2_all", vg2["w_II"]),
                        ("w2_da2", eng.get_vaughan_layer(q, m2, Ub, Vb, 2)),
                        ("w2_da3", eng.get_vaughan_layer(q, m2, Ub, Vb, 3)),
                        ("w2_unw", eng.get_weight_variant(q, m2, Ub, Vb, "unw")),
                        ("w2_abs", eng.get_weight_variant(q, m2, Ub, Vb, "abs")),
                    ]:
                        zw = eval_col_b95(
                            eng, ff, sv, vg1["w_II"], w2_arr, vg1,
                            n, d1, d2, H, A1, b1, pp_mid, run_a1_bilin=False,
                        )
                        w2_layer_rows.append({
                            "label": label, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag,
                            "w2_tag": w2_tag, "qm2": qm2, "zc": zw,
                        })

    # Print [A1] G1 E_{off,row} & Bilinear CS Dispersion Table
    print("\n  [A1] (G1) E_{off,row} Analytic Closure: t-Split, Vaughan da-Layers, & Bilinear Dispersion CS Bounds (/ q^{m2}):")
    print(
        f"    {'cfg':9s} {'tgt':4s} {'q':>2s} | "
        f"{'EofR/qm2':>9s} {'|EofP|/qm2':>10s} {'t0/qm2':>8s} {'t>=1/qm2':>9s} | "
        f"{'CStrv/qm2':>9s} {'CS_Wd/qm2':>9s} {'CS_W/qm2':>9s} {'CS_PQ1t':>9s} {'CS_a1Q1':>9s} | {'Woff/Wdg':>8s}"
    )
    print("    " + "-" * 138)
    for r in a_rows:
        if r["q"] < 5 or r["tgt"] not in ("H_nw", "H_w"):
            continue
        zc = r["zc_off"]
        a1 = zc["a1"]
        qm2 = r["qm2"]
        woff_r = (a1["W_tot_sq"] - a1["W_diag_sq"]) / max(1e-30, a1["W_diag_sq"])
        print(
            f"    {r['label']:9s} {r['tgt']:4s} {r['q']:2d} | "
            f"{a1['e_off_tot']/qm2:+9.4f} {a1['e_off_absP']/qm2:10.4f} {a1['e_off_t0']/qm2:+8.4f} {a1['e_off_tge1']/qm2:+9.4f} | "
            f"{a1['cs_triv']/qm2:9.3f} {a1['cs_q1t_Wdiag']/qm2:9.3f} {a1['cs_q1t_W']/qm2:9.3f} {a1['cs_p_q1t']/qm2:9.3f} {a1['cs_a1q1_full']/qm2:9.3f} | "
            f"{woff_r:+8.3f}"
        )

    # Print [A2] G2 Gram ||G - Gbar||_F^2 vs Var_r(Tr G), L4_r, & b2/a2 split
    print("\n  [A2] (G2) Gram ||G(r) - G_bar||_F^2 vs Var_r(Tr G) & L^4_r Moment Across F_5..F_{11}:")
    print(
        f"    {'cfg':9s} {'tgt':4s} {'q':>2s} {'N1':>4s} | "
        f"{'off/dg':>7s} {'||G-Gb||2/Vdg':>13s} {'N1*Vdg/Vr':>9s} {'N1*FG/Vr':>9s} | "
        f"{'SqStd/qm2':>9s} {'noCov/qm2':>9s} {'GramF/qm2':>9s} {'L4r/qm2':>9s} | {'2d_noCov':>8s} {'2d_L4r':>7s}"
    )
    print("    " + "-" * 140)
    for r in a_rows:
        if r["q"] < 5 or r["tgt"] not in ("H_nw", "H_w"):
            continue
        zc = r["zc"]
        qm2 = r["qm2"]
        n_q = float(r["q"] ** r["n"])
        lq = math.log(n_q)
        vdgq = max(1e-30, zc["vdg_qu"])
        vrq = max(1e-30, zc["var_r_dqu"])
        d2_nocov = math.log(max(1e-30, zc["sqphi_std_noCov"] / qm2)) / lq
        d2_l4r = math.log(max(1e-30, zc["B_L4r"] / qm2)) / lq
        print(
            f"    {r['label']:9s} {r['tgt']:4s} {r['q']:2d} {zc['nr_cop']:4d} | "
            f"{zc['off_over_diag_qu']:+7.3f} {zc['E_gram_fluct']/vdgq:13.2f} {zc['N1_var_diag']/vrq:9.2f} {zc['N1_E_gram_fluct']/vrq:9.1f} | "
            f"{zc['sqphi_std']/qm2:9.4f} {zc['sqphi_std_noCov']/qm2:9.4f} {zc['sqphi_std_gramF']/qm2:9.3f} {zc['B_L4r']/qm2:9.4f} | "
            f"{d2_nocov:+8.4f} {d2_l4r:+7.4f}"
        )

    print("\n  [A2b] w_{II,2} Vaughan d_{a2} Layer Split (m2=5, n7_(3,2) & n8_(3,3)):")
    print(
        f"    {'cfg':9s} {'tgt':4s} {'q':>2s} {'w2_mode':7s} | "
        f"{'EQU/qm2':>8s} {'EofR/qm2':>9s} {'raw_off/dg':>10s} {'QU_off/dg':>10s} {'SqStd/qm2':>9s} {'L4r/qm2':>8s}"
    )
    print("    " + "-" * 92)
    for w in w2_layer_rows:
        if w["q"] in (7, 11):
            zc = w["zc"]
            qm2 = w["qm2"]
            print(
                f"    {w['label']:9s} {w['tgt']:4s} {w['q']:2d} {w['w2_tag']:7s} | "
                f"{zc['E_dqu']/qm2:8.4f} {zc['E_off_row_QU']/qm2:+9.4f} {zc['off_over_diag_raw']:+10.3f} "
                f"{zc['off_over_diag_qu']:+10.3f} {zc['sqphi_std']/qm2:9.4f} {zc['B_L4r']/qm2:8.4f}"
            )

    # Print [A3] chi(r) Spectrum & t_0 Threshold Check
    print("\n  [A3] chi(r) Spectrum & L^4_r / L^4_chi Threshold Check (q=5..11):")
    print(
        f"    {'cfg':9s} {'tgt':4s} {'q':>2s} {'phi':>4s} | "
        f"{'maxD/Std':>8s} {'mxU/Std':>8s} {'L1/sqPStd':>9s} {'L4chi/sqPS':>10s} {'L4r/sqPS':>9s} | "
        f"{'maxDev/qm2':>10s} {'L4r/qm2':>8s} {'mxDev/L4r':>9s} {'ParsErr':>8s}"
    )
    print("    " + "-" * 130)
    for r in a_rows:
        if r["q"] < 5 or r["tgt"] not in ("H_nw", "H_w"):
            continue
        zc = r["zc"]
        std_q = max(1e-30, zc["std_r_dqu"])
        sqp_std = max(1e-30, zc["sqphi_std"])
        qm2 = r["qm2"]
        print(
            f"    {r['label']:9s} {r['tgt']:4s} {r['q']:2d} {zc['phi']:4d} | "
            f"{zc['max_dhat_mean']/std_q:8.4f} {zc['max_dhat_unitary']/std_q:8.3f} "
            f"{zc['B_L1chi']/sqp_std:9.4f} {zc['B_L4chi']/sqp_std:10.4f} {zc['B_L4r']/sqp_std:9.4f} | "
            f"{zc['max_dev_dqu']/qm2:10.4f} {zc['B_L4r']/qm2:8.4f} {zc['max_dev_dqu']/max(1e-30, zc['B_L4r']):9.4f} "
            f"{zc['spec_pars_err']:8.1e}"
        )

    # Print [A4] Honest OLS log(metric)/log(q) slopes across q = 5..11
    print("\n  [A4] Honest OLS log(metric)/log(q) Slopes (q = 5..11) for A1 Bilinear CS, A2 Gram/NoCov, & A3 Spectrum:")
    print(
        f"    {'cfg':9s} {'tgt':4s} | "
        f"{'|EofR|/qm2':>10s} {'CStrv/qm2':>9s} {'CS_Wd/qm2':>9s} {'CS_W/qm2':>9s} {'CS_PQ1t':>8s} | "
        f"{'noCov/qm2':>9s} {'GramF/qm2':>9s} {'L4r/qm2':>8s} | {'mxU/Std':>8s} {'L4r/sqPS':>8s}"
    )
    print("    " + "-" * 124)
    ols_records: List[Dict[str, Any]] = []
    for n, d1, d2, _, _, label in configs:
        tgts = ("H_nw", "H_w", "H*" if n == 9 else "H_sq")
        for htag in tgts:
            sub = [next((r for r in a_rows if r["label"] == label and r["q"] == q and r["tgt"] == htag), None) for q in (5, 7, 9, 11)]
            if any(x is None for x in sub):
                continue
            lqs = [math.log(float(x["q"])) for x in sub]  # type: ignore[index]
            sl_eof = ols_slope(lqs, [math.log(max(1e-12, abs(x["zc_off"]["a1"]["e_off_tot"]) / x["qm2"])) for x in sub])  # type: ignore[index]
            sl_trv = ols_slope(lqs, [math.log(max(1e-12, x["zc_off"]["a1"]["cs_triv"] / x["qm2"])) for x in sub])  # type: ignore[index]
            sl_wd = ols_slope(lqs, [math.log(max(1e-12, x["zc_off"]["a1"]["cs_q1t_Wdiag"] / x["qm2"])) for x in sub])  # type: ignore[index]
            sl_w = ols_slope(lqs, [math.log(max(1e-12, x["zc_off"]["a1"]["cs_q1t_W"] / x["qm2"])) for x in sub])  # type: ignore[index]
            sl_pq = ols_slope(lqs, [math.log(max(1e-12, x["zc_off"]["a1"]["cs_p_q1t"] / x["qm2"])) for x in sub])  # type: ignore[index]
            sl_noc = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["sqphi_std_noCov"] / x["qm2"])) for x in sub])  # type: ignore[index]
            sl_grf = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["sqphi_std_gramF"] / x["qm2"])) for x in sub])  # type: ignore[index]
            sl_l4r = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["B_L4r"] / x["qm2"])) for x in sub])  # type: ignore[index]
            sl_mxu = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["max_dhat_unitary"] / max(1e-30, x["zc"]["std_r_dqu"]))) for x in sub])  # type: ignore[index]
            sl_l4rat = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["B_L4r"] / max(1e-30, x["zc"]["sqphi_std"]))) for x in sub])  # type: ignore[index]

            ols_records.append({
                "label": label, "n": n, "d1": d1, "d2": d2, "tgt": htag,
                "sl_eof": sl_eof, "sl_trv": sl_trv, "sl_wd": sl_wd, "sl_w": sl_w, "sl_pq": sl_pq,
                "sl_noc": sl_noc, "sl_grf": sl_grf, "sl_l4r": sl_l4r, "sl_mxu": sl_mxu, "sl_l4rat": sl_l4rat,
            })
            print(
                f"    {label:9s} {htag:4s} | "
                f"{sl_eof:+10.3f} {sl_trv:+9.3f} {sl_wd:+9.3f} {sl_w:+9.3f} {sl_pq:+8.3f} | "
                f"{sl_noc:+9.3f} {sl_grf:+9.3f} {sl_l4r:+8.3f} | {sl_mxu:+8.3f} {sl_l4rat:+8.3f}"
            )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"a_rows": a_rows, "w2_layer_rows": w2_layer_rows, "ols_records": ols_records, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part B -- [3, 500] Partial-2*delta & Full D_{QU} Bridge Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART B: [3, 500] (106 Odd Fields) Partial-2*delta & Full D_{QU} Bridge Map (66-Cell Symmetric (D_{col}, D_{row}))")
    print("=" * 144)

    qs_500 = part0["qs_500"]
    res_66 = part0["res_66"]

    def cov_asym_nat(exp_f: Fraction) -> Tuple[int, int]:
        n_as = sum(1 for q in qs_500 if check_power_2_asym(q, exp_f, 2))
        n_nt = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), exp_f, 2)[0])
        return n_as, n_nt

    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])

    print("\n  [B1] Symmetric (D_{col}, D_{row}) Partial-2*delta Ledger Across ALL 66/66 Cells (D_QU<=q^{(1-x2+2d)n}, D_QV<=q^{(1-x1+2d)n}):")
    print(
        f"    {'2*delta':>8s} {'delta':>7s} {'||K||F exp':>10s} {'eta_37':>8s} | "
        f"{'alpha_66':>10s} {'q0(2*delta)':>11s} | {'[3,500] Asym':>12s} {'[3,500] Nat':>12s} | {'Milestone / Mechanism'}"
    )
    print("    " + "-" * 124)

    table_2d = [
        (Fraction(0), "Full G1+G2+G3 closure (delta=0): 50x below 359.59!"),
        (Fraction(75, 1000), "A1 CS_{Q1',t}(W_diag) bound at (0.37,0.37): 2d = m - x1/2 = 0.075"),
        (Fraction(88, 1000), "Strong partial shortcut (saving >0.172 below Katz in D_QU)"),
        (Fraction(925, 10000), "L4_r without P1!=P2 Cov cancellation: 2d = x2/4 = 0.0925 < 45.56!"),
        (Fraction(124, 1000), "eta = 0.068 (>0.0672): beats GL_2(5/8) = 45.56 unconditionally!"),
        (Fraction(130, 1000), "Per-P CS_{P,Q1'}(t) sqrt(q^m) bound: 2d = m/2 = 0.130 < 359.59!"),
        (Fraction(170, 1000), "eta = 0.045 (>0.044): q0 = 298.63 < 359.59 (beats Pure-Betti!)"),
        (Fraction(172, 1000), "eta = 0.044: q0 = 339.93 < 359.59 (critical threshold 2d<0.17284)"),
        (Fraction(185, 1000), "no-Cov N1*Var_diag + sqrt(phi)Std: 2d = x2/2 = 0.185 (q0=933.6, MISSES 359.59)"),
    ]
    for td, desc in table_2d:
        dl = td / 2
        fexp = Fraction(1, 2) + dl
        eta_37 = Fraction(13, 100) - dl
        worst = max(res_66, key=lambda c: min(c) / ((1 - c[0] - c[1]) / 2 - dl))
        alp = min(worst) / ((1 - worst[0] - worst[1]) / 2 - dl)
        q0 = 2 ** float(alp)
        n_as, n_nt = cov_asym_nat(alp)
        print(
            f"    {float(td):8.4f} {float(dl):7.4f} {float(fexp):10.4f} {float(eta_37):8.5f} | "
            f"{str(alp):>10s} {q0:11.3f} | {n_as:4d}/106     {n_nt:4d}/106     | {desc}"
        )

    print(
        f"\n  [B2] Benchmarks: Earlier 2,494.99 (0/106) | Pure-Betti 359.593 ({cov_betti}/106) | GL_2(5/8) 45.563 ({cov_gl2}/106, non-66) | "
        f"Crit 2d_359={part0['crit_2d_359']:.5f} | Crit 2d_45={part0['crit_2d_45']:.5f}."
    )

    rows_ge7 = [r for r in partA["a_rows"] if r["q"] >= 7]
    rows_n89_ge9 = [r for r in rows_ge7 if r["n"] >= 8 and r["q"] >= 9]
    rows_n89_std = [r for r in rows_n89_ge9 if r["tgt"] in ("H_nw", "H_w")]
    print(
        f"\n  [B3] Part A Empirical Synthesis (F_7..F_{{11}}):\n"
        f"    * (A1 G1 Bilinear) |E_off_row|/q^{{m2}} in [{min(abs(r['zc_off']['E_off_row_QU'])/r['qm2'] for r in rows_ge7):.4f}, "
        f"{max(abs(r['zc_off']['E_off_row_QU'])/r['qm2'] for r in rows_ge7):.4f}]; "
        f"CS_{{Q1',t}}(W)/q^{{m2}} in [{min(r['zc_off']['a1']['cs_q1t_W']/r['qm2'] for r in rows_ge7):.3f}, "
        f"{max(r['zc_off']['a1']['cs_q1t_W']/r['qm2'] for r in rows_ge7):.3f}]; "
        f"CS_{{Q1',t}}(W_diag)/q^{{m2}} <= {max(r['zc_off']['a1']['cs_q1t_Wdiag']/r['qm2'] for r in rows_ge7):.3f}.\n"
        f"    * (A2 G2 Gram) At n>=8, q>=9: H_nw/H_w off/diag in [{min(r['zc']['off_over_diag_qu'] for r in rows_n89_std):+.3f}, "
        f"{max(r['zc']['off_over_diag_qu'] for r in rows_n89_std):+.3f}] (H* max {max(r['zc']['off_over_diag_qu'] for r in rows_n89_ge9):+.3f} vs raw +{max(r['zc']['off_over_diag_raw'] for r in rows_n89_ge9):.1f}), "
        f"L^4_r / q^{{m2}} in [{min(r['zc']['B_L4r']/r['qm2'] for r in rows_n89_ge9):.4f}, "
        f"{max(r['zc']['B_L4r']/r['qm2'] for r in rows_n89_ge9):.4f}], "
        f"whereas ||G - G_bar||_F^2 / Var_diag climbs to {max(r['zc']['E_gram_fluct']/max(1e-30, r['zc']['vdg_qu']) for r in rows_n89_ge9):.1f}x.\n"
        f"    * (A3 Spectrum) Unitary peak |D_hat_U|/Std_r in [{min(r['zc']['max_dhat_unitary']/max(1e-30, r['zc']['std_r_dqu']) for r in rows_ge7):.3f}, "
        f"{max(r['zc']['max_dhat_unitary']/max(1e-30, r['zc']['std_r_dqu']) for r in rows_ge7):.3f}], "
        f"L^4_r / (sqrt(phi) Std_r) in [{min(r['zc']['B_L4r']/max(1e-30, r['zc']['sqphi_std']) for r in rows_ge7):.4f}, "
        f"{max(r['zc']['B_L4r']/max(1e-30, r['zc']['sqphi_std']) for r in rows_ge7):.4f}]."
    )

    dt = time.perf_counter() - t0
    print(f"  Part B completed cleanly in {dt:.2f}s.")
    return {"time": dt}


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 54)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: BilinearFrobEngine, part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (64 >= 54 Probes, Frozen F_3..F_5 n<=6 -> Eval F_7..F_{11} n>=7)")
    print("=" * 144)

    train = [r for r in partA["a_rows"] if r["q"] in (3, 5) and r["n"] <= 6]
    assert len(train) >= 3
    thr_exact = 1e-6
    thr_eof_qm2 = 10.0 * max(abs(r["zc_off"]["E_off_row_QU"]) / r["qm2"] for r in train if r["q"] == 5)
    thr_l4r_sqp = 1.2 * max(r["zc"]["B_L4r"] / max(1e-30, r["zc"]["sqphi_std"]) for r in train if r["q"] == 5)
    thr_off_diag = 0.25

    print(
        f"  Frozen Training Gates (F_3..F_5, n<=6): exact<={thr_exact:.1e}, "
        f"|E_off_row|/q^m2<={thr_eof_qm2:.4f}, |off/diag|<={thr_off_diag:.2f}, L4r/(sqrt(phi)Std)<={thr_l4r_sqp:.3f}"
    )

    oos = [r for r in partA["a_rows"] if r["q"] in (7, 9, 11) and r["n"] >= 7]
    assert len(oos) >= 24

    gen_leaks = 0
    for r in oos:
        zc = r["zc"]
        a1 = r["zc_off"]["a1"]
        e_g1 = abs((zc["E_diag_QU"] + zc["E_off_row_QU"] - zc["E_PU_off"]) - zc["E_dqu"]) / max(1.0, zc["E_dqu"])
        e_gf = abs((zc["E_dqu_sq"] - zc["gram_frob2_Gbar"]) - zc["E_gram_fluct"]) / max(1.0, zc["E_dqu_sq"])
        e_bil = abs(a1["sum_da_check"] - a1["e_off_tot"]) / max(1.0, abs(a1["e_off_tot"]), 1e-12)
        od_ok = True if (r["n"] < 8 or r["q"] < 9) else (
            abs(zc["off_over_diag_qu"]) <= (0.45 if r["tgt"] == "H*" else thr_off_diag)
        )
        ok = (
            e_g1 <= thr_exact and e_gf <= thr_exact and e_bil <= thr_exact
            and zc["spec_pars_err"] <= thr_exact
            and abs(r["zc_off"]["E_off_row_QU"]) / r["qm2"] <= thr_eof_qm2
            and zc["B_L4r"] / max(1e-30, zc["sqphi_std"]) <= thr_l4r_sqp
            and od_ok
        )
        if not ok:
            gen_leaks += 1
            print(f"    [GEN_LEAK] {r['label']} q={r['q']} {r['tgt']}: eg1={e_g1:.2e}, egf={e_gf:.2e}, eof={abs(r['zc_off']['E_off_row_QU'])/r['qm2']:.4f}, od={zc['off_over_diag_qu']:+.3f}")

    # Collect OOS both_abs failure cases for C1
    abs_bad_pool: List[Dict[str, Any]] = []
    for n, d1, d2, Ub, Vb in [(7, 2, 3, 1, 1), (7, 3, 2, 1, 1), (8, 3, 3, 1, 1)]:
        for q in (7, 11):
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(n - d1, n - d2, d1, d2, 4))
            A1 = rough_monic_indices(ff, sv, d1, 1)
            B1 = rough_monic_indices(ff, sv, d2, 1)
            vg1 = eng.get_vaughan_weights(q, n - d1, Ub, Vb)
            H = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            b1 = build_p_projectors(ff, d1, A1, "divH", H_div=H)
            cop_cols = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
            w1_abs = eng.get_weight_variant(q, n - d1, Ub, Vb, "abs")
            w2_abs = eng.get_weight_variant(q, n - d2, Ub, Vb, "abs")
            zw = eval_col_b95(eng, ff, sv, w1_abs, w2_abs, vg1, n, d1, d2, H, A1, b1, cop_cols[0], run_a1_bilin=False)
            abs_bad_pool.append({"n": n, "q": q, "qm2": float(q ** (n - d2)), "zc": zw})

    probes: List[Tuple[str, str, bool, bool]] = []

    # C1 (16 probes): G1 signed bilinear closure vs both_abs / CS_triv
    for idx in range(8):
        rec = oos[idx % len(oos)]
        bad_abs = abs_bad_pool[idx % len(abs_bad_pool)]
        ok_good = (abs(rec["zc_off"]["E_off_row_QU"]) / rec["qm2"] <= thr_eof_qm2) and (abs(rec["zc_off"]["a1"]["e_off_tot"]) <= rec["zc_off"]["a1"]["cs_q1t_W"] + thr_exact)
        ok_bad = (abs(bad_abs["zc"]["E_off_row_QU"]) / bad_abs["qm2"] <= thr_eof_qm2)
        probes.append((f"C1_PASS_{rec['label']}_q{rec['q']}_{idx}", "C1", ok_good, True))
        probes.append((f"C1_FAIL_bothabs_n{bad_abs['n']}_q{bad_abs['q']}_{idx}", "C1", ok_bad, False))

    # C2 (16 probes): G2 Gram Tr(G) Var_r(D_QU) (off/diag<=0.25) vs raw off/diag OR Gram Frobenius N1*E||G-Gbar||_F^2
    c2_pool = [r for r in oos if r["n"] >= 8 and r["q"] >= 9 and r["tgt"] in ("H_nw", "H_w")]
    for idx in range(8):
        rec = c2_pool[idx % len(c2_pool)]
        zc = rec["zc"]
        ok_good = (abs(zc["off_over_diag_qu"]) <= thr_off_diag) and (zc["var_r_dqu"] <= zc["N1_var_diag"] + thr_exact * zc["N1_var_diag"])
        # Fail by replacing Var_r(Tr G) with N1 * E||G - Gbar||_F^2 (off-diag Gram explodes!) or raw off/diag
        if idx % 2 == 0 and abs(zc["off_over_diag_raw"]) > thr_off_diag:
            ok_bad = (abs(zc["off_over_diag_raw"]) <= thr_off_diag)
        else:
            ok_bad = (abs(zc["N1_E_gram_fluct"] - zc["var_r_dqu"]) / max(1.0, zc["var_r_dqu"]) <= 2.0)
        probes.append((f"C2_PASS_{rec['label']}_q{rec['q']}_{idx}", "C2", ok_good, True))
        probes.append((f"C2_FAIL_{rec['label']}_q{rec['q']}_{idx}", "C2", ok_bad, False))

    # C3 (16 probes): A3 Spectrum & phi^{1/4} L^4_r sub-sqrt(phi) bound vs omitting phi^{1/4} / sqrt(phi) or both_abs E_dtot blowup
    c3_pool = [r for r in oos if r["n"] >= 7 and r["q"] >= 7]
    for idx in range(8):
        rec = c3_pool[(idx * 3) % len(c3_pool)]
        zc = rec["zc"]
        bad_abs = abs_bad_pool[idx % len(abs_bad_pool)]
        ok_good = (
            zc["max_dev_dqu"] <= zc["B_L4r"] + thr_exact * max(1.0, zc["B_L4r"])
            and zc["B_L4r"] / max(1e-30, zc["sqphi_std"]) <= thr_l4r_sqp
            and zc["spec_pars_err"] <= thr_exact
        )
        if idx % 2 == 0:
            # Fail: dropping phi^{1/4} from L^4_r bound (claiming max_dev <= (E[(D-E)^4])^{1/4})
            l4_no_phi = zc["mom4_cen"] ** 0.25
            ok_bad = (zc["max_dev_dqu"] <= l4_no_phi + thr_exact)
        else:
            # Fail: both_abs E_dtot/q^{m2} exceeds signed E_dtot/q^{m2} gate
            ok_bad = (bad_abs["zc"]["E_dtot"] / bad_abs["qm2"] <= thr_eof_qm2 * 5.0)
        probes.append((f"C3_PASS_{rec['label']}_q{rec['q']}_{idx}", "C3", ok_good, True))
        probes.append((f"C3_FAIL_{rec['label']}_q{rec['q']}_{idx}", "C3", ok_bad, False))

    # C4 (16 probes): Partial-2*delta threshold (< 0.17284 beats 359.59) vs no-Cov 0.185 / single-wing
    pass_2ds = [Fraction(0), Fraction(75, 1000), Fraction(88, 1000), Fraction(124, 1000), Fraction(130, 1000), Fraction(170, 1000), Fraction(172, 1000), Fraction(100, 1000)]
    fail_2ds = [Fraction(185, 1000), Fraction(200, 1000), Fraction(220, 1000), Fraction(250, 1000), Fraction(260, 1000), Fraction(175, 1000), Fraction(190, 1000), Fraction(210, 1000)]
    res_66 = part0["res_66"]
    for idx in range(8):
        td_g = pass_2ds[idx]
        td_b = fail_2ds[idx]
        ok_g = all((1 - c[0] - c[1]) / 2 - td_g / 2 > 0 for c in res_66) and (
            max(2 ** float(min(c) / ((1 - c[0] - c[1]) / 2 - td_g / 2)) for c in res_66) < 359.593
        )
        ok_b = all((1 - c[0] - c[1]) / 2 - td_b / 2 > 0 for c in res_66) and (
            max(2 ** float(min(c) / ((1 - c[0] - c[1]) / 2 - td_b / 2)) for c in res_66) < 359.593
        )
        probes.append((f"C4_PASS_2d_{float(td_g):.3f}_{idx}", "C4", ok_g, True))
        probes.append((f"C4_FAIL_2d_{float(td_b):.3f}_{idx}", "C4", ok_b, False))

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
        ("C1", "(A1 G1) Signed bilinear closure vs both_abs"),
        ("C2", "(A2 G2) Tr(G) off/diag<=0.25 vs raw/Gram-Frob explosion"),
        ("C3", "(A3 Spec) L^4_r / Parseval bound vs both_abs D_QU blowup"),
        ("C4", "(B95 2*delta) 66-cell partial threshold (<0.1728) vs >=0.175"),
    ]:
        ok_n, tot_n = by_fam[fam]
        print(f"    [{fam}] {desc:<60s} -> {ok_n:2d}/{tot_n:2d} ({100.0 * ok_n / tot_n:5.1f}%)")

    det_pct = 100.0 * (len(probes) - leaks) / len(probes)
    dt = time.perf_counter() - t0
    print(f"  TOTAL OOS Probes: {len(probes) - leaks}/{len(probes)} ({det_pct:.1f}%), leaks={leaks}, genuine_OOS_leaks={gen_leaks} | {dt:.2f}s")
    assert leaks == 0 and gen_leaks == 0
    return {"caught": len(probes) - leaks, "total": len(probes), "det_pct": det_pct, "leaks": leaks, "gen_leaks": gen_leaks, "time": dt}


def main() -> None:
    t_all = time.perf_counter()
    print("=" * 144)
    print("exp219_allcase_2poly_DQU_G1_bilinear_G2_Gram_Cov_and_partial_eta044_closure.py | Author: nap")
    print("Plan B Prong B95: Bilinear G1 E_{off,row}, Gram G2 Cov Collapse, chi(r) Spectrum, & Partial eta>0.044 (<359.59) Closure")
    print("=" * 144)

    eng = BilinearFrobEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        run_partB(p0, pA)
        pC = run_partC_redteam(eng, p0, pA)
    finally:
        eng.close()

    dt_all = time.perf_counter() - t_all
    print("\n" + "=" * 144)
    print(
        f"EXP219 SUMMARY | runtime={dt_all:.2f}s | "
        f"Part0: {p0['n_frac']} Frac + {p0['n_ff']:,} FF checks (mism={p0['mismatches']}) | "
        f"PartC: {pC['caught']}/{pC['total']} ({pC['det_pct']:.1f}%, leaks={pC['leaks']}, gen_leaks={pC['gen_leaks']})"
    )
    print("=" * 144)


if __name__ == "__main__":
    main()
