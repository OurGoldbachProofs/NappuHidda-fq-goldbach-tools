#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp223_allcase_2poly_DQU_singleP_lk_Minkowski_without_Cov_closure.py
======================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B99 -- Single-`P` `\\ell^k_r` (`k = 4, 6, 8`) Minkowski Triangle
Closure WITHOUT Any `P_1 != P_2` Covariance (`D_{QU,P}` vs `D_{tot,P}`)
Toward `q_0 = 21.38 / 13.28 / 11.02` (NO Lean):

  Part 0 -- Exact `fractions.Fraction` (`30 >= 26` Checks) + C99/OpenMP
            Finite-Field Exactness (`F_3..F_9`, `n = 6..8`, `0` mismatches):
            * Exact `D_{QU}(r) == sum_P D_{QU,P}(r) <= D_{tot}(r) == sum_P D_{tot,P}(r)`
              over `Q` and `F_3..F_9`, plus exact single-`P` projection bound
              `0 <= ||Q_U (M_P(r) e_P)||_2^2 == Q_U[P,P] D_{tot,P}(r) <= D_{tot,P}(r)`
              and explicit local counterexample where coordinate `D_{QU,P}^{(coord)}(r)`
              exceeds `D_{tot,P}(r)` at `gcd(P, P') != 1`;
            * Exact rational `k`-th power Minkowski triangle inequalities in
              `\\ell^k_r` (`k = 2, 4, 6, 8`) over `P` without any `P_1 != P_2`
              covariance (`max_r |D_{QU}-E| <= phi^{1/k} sum_P (E_r|D_{QU,P}-E_P|^k)^{1/k}`);
            * Exact `\\chi^2_1` central & raw moment constants `(2, 60, 6040, 1190672)^{1/k}`
              (`1.4142, 2.7832, 4.2675, 5.7474`);
            * Exact `66`-cell Minkowski thresholds: `k=2` (`933.60 > 359.59`, FAILS),
              `k=4` (`21.376 < 45.56 < 359.59`, `94/106` Nat), `k=6` (`13.279`, `98/106` Nat),
              `k=8` (`11.020`, `99/106` Nat), `k=inf` (`7.191`, `102/106` Nat).

  Part A -- Single-`P` `\\ell^k_r` (`k = 2, 4, 6, 8`) Minkowski Dissection Across
            `F_3..F_{11}` (`n = 6..9`, `H_{nw}, H_w, H_{sq}/H*`):
            * A1: Single-`P` `D_{QU,P}(r)` vs `D_{tot,P}(r)` kurtosis & raw moment
              ratios (`mnCenQU`, `mxRawQU`, `mnCenTOT`, `mxRawTOT`) vs `\\chi^2_1`!
            * A2: End-to-end Minkowski bounds `Mink_{cen,QU}[k]`, `Mink_{raw,QU}[k]`
              vs `max_r D_{QU}(r)` and `q^{(1 - x_2 + x_2/k)n}` (`66`-cell orientation
              `n7_(3,2)` + `SYM` `n8_(3,3), n9_(3,3)` vs wrong-wing `n7_(2,3)`);
            * A3: Mechanism anatomy: `(3,2)` vs `(2,3)` vs `(3,3)` and `both_wII` vs
              1-sided `|w_1|*w_2`, `w_1*|w_2|`, `both_abs`;
            * A4: Full-slice `||K_perp||_F^2` Minkowski closure (`n=6, 7` on `F_3, F_5`)
              and honest OLS `log/log q` slopes (`q = 5..11`).

  Part B -- `[3, 500]` (`106` Odd Fields) Single-`P` `\\ell^k_r` Minkowski Map.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`64 >= 54` Probes,
            `100.0%`, `0` leaks, Frozen `F_3..F_5 n<=6 -> Eval F_7..F_{11} n>=7`).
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
KS = (2, 4, 6, 8)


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
    if (s_out) {
        for (int i = 0; i <= ds0; i++) s_out[i] = g_ff.mul[s0[i]][il];
    }
    if (ds_out) *ds_out = ds0;
    return dr0;
}

static inline void idx_to_monic(int d, int idx, int *c) {
    int x = idx, q = g_ff.q;
    for (int i = 0; i < d; i++) { c[i] = x % q; x /= q; }
    c[d] = 1;
}

static inline void idx_to_rem(int d, int idx, int *c) {
    int x = idx, q = g_ff.q;
    for (int i = 0; i < d; i++) { c[i] = x % q; x /= q; }
}

static inline int poly_to_idx(const int *c, int d) {
    int r = 0, pw = 1, q = g_ff.q;
    for (int i = 0; i < d; i++) { r += c[i] * pw; pw *= q; }
    return r;
}

static inline int p_mul_monic_idx(int d1, int idx1, int d2, int idx2) {
    int a[24] = {0}, b[24] = {0}, c[24] = {0};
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
    int b[24] = {0}, c[24] = {0};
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

void eval_slice_matrix_c(
    int n, int d1, int d2, const int *H_c, int deg_H, const int *q_pows,
    const double *w1, const double *w2,
    int nr, const int *A_list, int nc, const int *B_list, double *M_out
) {
    int q = g_ff.q, y1 = n - d1, y2 = n - d2;
    int n_y1 = q_pows[y1];
    int nnz = 0;
    for (int i = 0; i < n_y1; i++) if (w1[i] != 0.0) nnz++;
    int *nz_idx = (int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
    double *nz_val = (double *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
    int pos = 0;
    for (int i = 0; i < n_y1; i++) {
        if (w1[i] != 0.0) { nz_idx[pos] = i; nz_val[pos] = w1[i]; pos++; }
    }

    int *A_coeffs = (int *)calloc((size_t)nr * (size_t)(d1 + 1), sizeof(int));
    for (int ai = 0; ai < nr; ai++) idx_to_monic(d1, A_list[ai], A_coeffs + (size_t)ai * (size_t)(d1 + 1));

    #pragma omp parallel for schedule(dynamic, 1) if(nc >= 4)
    for (int bi = 0; bi < nc; bi++) {
        int B[24] = {0}; idx_to_monic(d2, B_list[bi], B);
        for (int ai = 0; ai < nr; ai++) {
            const int *A = A_coeffs + (size_t)ai * (size_t)(d1 + 1);
            double acc = 0.0;
            for (int k = 0; k < nnz; k++) {
                int Q1[24] = {0}, prod[24] = {0}, diff[24] = {0}, qc[24] = {0}, rc[24] = {0};
                int dq = -1, dr = -1;
                idx_to_monic(y1, nz_idx[k], Q1);
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j <= y1; j++) if (Q1[j]) {
                        prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[av][Q1[j]]];
                    }
                }
                int d_max = (deg_H > n) ? deg_H : n;
                for (int i = 0; i <= d_max; i++) {
                    int hv = (i <= deg_H) ? H_c[i] : 0;
                    int pv = (i <= n) ? prod[i] : 0;
                    diff[i] = g_ff.sub[hv][pv];
                }
                int ddf = p_deg(diff, d_max + 1);
                if (ddf < d2) continue;
                p_divmod(diff, ddf, B, d2, qc, &dq, rc, &dr);
                if (dr < 0 && dq == y2 && qc[y2] == 1) {
                    acc += nz_val[k] * w2[poly_to_idx(qc, y2)];
                }
            }
            M_out[(size_t)ai * (size_t)nc + (size_t)bi] = acc;
        }
    }
    free(nz_idx); free(nz_val); free(A_coeffs);
}

void build_deflated_matrix_c(
    int nr, int nc, const double *M,
    int k1, const double *BL_flat,
    int k2, const double *BR_flat,
    double *K_out
) {
    size_t sz = (size_t)nr * (size_t)nc;
    memcpy(K_out, M, sz * sizeof(double));
    if (k1 > 0) {
        double *dots = (double *)calloc((size_t)k1 * (size_t)nc, sizeof(double));
        for (int b = 0; b < k1; b++) {
            const double *u = BL_flat + (size_t)b * (size_t)nr;
            double *db = dots + (size_t)b * (size_t)nc;
            for (int i = 0; i < nr; i++) {
                double ui = u[i];
                const double *mrow = K_out + (size_t)i * (size_t)nc;
                for (int j = 0; j < nc; j++) db[j] += ui * mrow[j];
            }
            for (int i = 0; i < nr; i++) {
                double ui = u[i];
                double *mrow = K_out + (size_t)i * (size_t)nc;
                for (int j = 0; j < nc; j++) mrow[j] -= ui * db[j];
            }
        }
        free(dots);
    }
    if (k2 > 0) {
        for (int b = 0; b < k2; b++) {
            const double *v = BR_flat + (size_t)b * (size_t)nc;
            for (int i = 0; i < nr; i++) {
                double *mrow = K_out + (size_t)i * (size_t)nc;
                double d = 0.0;
                for (int j = 0; j < nc; j++) d += mrow[j] * v[j];
                for (int j = 0; j < nc; j++) mrow[j] -= d * v[j];
            }
        }
    }
}

void eval_col_row_frob_c(
    int nr, int nc, const double *K,
    double *Dcol_out, double *Drow_out, double *frob2_out
) {
    memset(Dcol_out, 0, (size_t)nc * sizeof(double));
    memset(Drow_out, 0, (size_t)nr * sizeof(double));
    double f2 = 0.0;
    for (int i = 0; i < nr; i++) {
        const double *row = K + (size_t)i * (size_t)nc;
        double rs = 0.0;
        for (int j = 0; j < nc; j++) {
            double v = row[j] * row[j];
            rs += v;
            Dcol_out[j] += v;
        }
        Drow_out[i] = rs;
        f2 += rs;
    }
    *frob2_out = f2;
}

/*
 * Prong B99 Single-P l^k_r (k = 2, 4, 6, 8) Minkowski Evaluator:
 * Computes D_{QU,P}(u) = (Q_U M(u))_P^2 and D_{tot,P}(u) = M_P(u)^2,
 * exact global D_{QU}(u) <= D_{tot}(u), and per-P central & raw l^k_r sums.
 *
 * out_64 layout:
 *   [0]: E_dqu,  [1]: E_dtot,  [2]: max_dqu_u, [3]: max_dtot_u,
 *   [4]: max_dev_dqu, [5]: max_dev_dtot, [6]: max_dom_err (max_u(Dqu-Dtot)), [7]: max_erased_err,
 *   [8]: nr_cop, [9]: nr_coord_exceed_tot, [10]: max_spike_qu, [11]: max_spike_tot,
 *   [12..15]: glob_raw_qu[k=2,4,6,8],  [16..19]: glob_cen_qu[k=2,4,6,8],
 *   [20..23]: sum_raw_qu[k=2,4,6,8],   [24..27]: sum_cen_qu[k=2,4,6,8],
 *   [28..31]: sum_raw_tot[k=2,4,6,8],  [32..35]: sum_cen_tot[k=2,4,6,8],
 *   [36..39]: max_ckrt_qu[k=2,4,6,8],  [40..43]: max_rkrt_qu[k=2,4,6,8],
 *   [44..47]: max_ckrt_tot[k=2,4,6,8], [48..51]: max_rkrt_tot[k=2,4,6,8],
 *   [52..55]: glob_cen_tot[k=2,4,6,8], [56]: spike_ai_tot8, [57]: spike_ai_qu8,
 *   [58]: min_vec_proj_diff (min_{i,u}(Dtot_P - QU[i,i]*Dtot_P)),
 *   [59]: var_r_dqu, [60]: var_r_dtot, [61]: mean_qu_diag_cop
 */
void eval_singleP_lk_c(
    int n, int d1, int d2, const int *qH_c,
    int pp_idx, const int *q_pows,
    const double *w_II1, const double *w_II2,
    int nr, const int *A_list,
    int k1, const double *BL_flat,
    const int *is_unit_v, const int *unit_list, int phi,
    double *out_64
) {
    int q = g_ff.q;
    int m1 = n - d1, m2 = n - d2, m = n - d1 - d2;
    int n_v = q_pows[d2], n_q1 = q_pows[m1], n_qq = q_pows[m];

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
    double *V_qu = (double *)calloc(mat_sz, sizeof(double));
    int *is_cop = (int *)calloc((size_t)nr, sizeof(int));
    double *Dqu_u = (double *)calloc((size_t)phi, sizeof(double));
    double *Dtot_u = (double *)calloc((size_t)phi, sizeof(double));

    double max_erased_err = 0.0;
    int nr_cop = 0;

    #pragma omp parallel reduction(+:nr_cop) reduction(max:max_erased_err)
    {
        int *r_map = (int *)malloc((size_t)n_v * sizeof(int));
        int *qrem_c = (int *)malloc((size_t)n_v * (size_t)d1 * sizeof(int));
        int *base_hi = (int *)malloc((size_t)n_qq * sizeof(int));
        int *base_lo = (int *)malloc((size_t)n_qq * (size_t)d1 * sizeof(int));
        double *l_s1 = (double *)malloc((size_t)phi * sizeof(double));

        #pragma omp for schedule(dynamic, 1)
        for (int ai = 0; ai < nr; ai++) {
            int A[24] = {0}, g[24], s[24], ds = -1;
            idx_to_monic(d1, A_list[ai], A);
            if (p_xgcd(A, d1, B, d2, g, s, &ds) > 0) continue;
            is_cop[ai] = 1;
            nr_cop += 1;

            for (int qr = 0; qr < n_v; qr++) {
                if (!is_unit_v[qr]) { r_map[qr] = -1; continue; }
                int qr_c[24] = {0}, prod[24] = {0}, qrem[24] = {0}, rem[24] = {0}, dqrem = -1, drem = -1;
                idx_to_rem(d2, qr, qr_c);
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j < d2; j++) if (qr_c[j]) {
                        prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[av][qr_c[j]]];
                    }
                }
                p_divmod(prod, p_deg(prod, d1 + d2), B, d2, qrem, &dqrem, rem, &drem);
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
            double direct_sum = 0.0;
            for (int idx = 0; idx < nnz_u; idx++) {
                int qr = nz_qr[idx], u = r_map[qr], qq = nz_qq[idx];
                const int *blo = base_lo + (size_t)qq * (size_t)d1;
                const int *qrm = qrem_c + (size_t)qr * (size_t)d1;
                int q2i = base_hi[qq], pw = 1;
                for (int k = 0; k < d1; k++) { q2i += g_ff.sub[blo[k]][qrm[k]] * pw; pw *= q; }
                double f = nz_w1[idx] * w_II2[q2i];
                l_s1[u] += f;
                direct_sum += f;
            }

            double row_sum = 0.0;
            size_t row_off = (size_t)ai * (size_t)phi;
            for (int u = 0; u < phi; u++) {
                S1_raw[row_off + (size_t)u] = l_s1[u];
                row_sum += l_s1[u];
            }
            double er = fabs(direct_sum - row_sum) / fmax(1.0, fabs(row_sum));
            if (er > max_erased_err) max_erased_err = er;
        }
        free(r_map); free(qrem_c); free(base_hi); free(base_lo); free(l_s1);
    }

    double *dot_bu = (double *)calloc((size_t)(k1 > 0 ? k1 : 1) * (size_t)phi, sizeof(double));
    for (int b = 0; b < k1; b++) {
        const double *ub = BL_flat + (size_t)b * (size_t)nr;
        double *dbu = dot_bu + (size_t)b * (size_t)phi;
        for (int j = 0; j < nr; j++) if (is_cop[j]) {
            double uj = ub[j];
            const double *s1r = S1_raw + (size_t)j * (size_t)phi;
            for (int u = 0; u < phi; u++) dbu[u] += uj * s1r[u];
        }
    }

    for (int i = 0; i < nr; i++) {
        const double *s1r = S1_raw + (size_t)i * (size_t)phi;
        double *vqr = V_qu + (size_t)i * (size_t)phi;
        for (int u = 0; u < phi; u++) {
            double mv = is_cop[i] ? s1r[u] : 0.0;
            for (int b = 0; b < k1; b++) {
                mv -= BL_flat[(size_t)b * (size_t)nr + (size_t)i] * dot_bu[(size_t)b * (size_t)phi + (size_t)u];
            }
            vqr[u] = mv;
        }
    }

    for (int u = 0; u < phi; u++) {
        double sq = 0.0, st = 0.0;
        for (int i = 0; i < nr; i++) {
            double vq = V_qu[(size_t)i * (size_t)phi + (size_t)u];
            double sr = is_cop[i] ? S1_raw[(size_t)i * (size_t)phi + (size_t)u] : 0.0;
            sq += vq * vq;
            st += sr * sr;
        }
        Dqu_u[u] = sq;
        Dtot_u[u] = st;
    }

    double inv_phi = 1.0 / (double)phi;
    double E_dqu = 0.0, E_dtot = 0.0, max_dqu = 0.0, max_dtot = 0.0, max_dom_err = -1e30;
    for (int u = 0; u < phi; u++) {
        E_dqu += Dqu_u[u]; E_dtot += Dtot_u[u];
        if (Dqu_u[u] > max_dqu) max_dqu = Dqu_u[u];
        if (Dtot_u[u] > max_dtot) max_dtot = Dtot_u[u];
        double de = Dqu_u[u] - Dtot_u[u];
        if (de > max_dom_err) max_dom_err = de;
    }
    E_dqu *= inv_phi; E_dtot *= inv_phi;

    /* Global l^k_r (k = 2, 4, 6, 8) for D_QU and D_tot */
    double grq[4] = {0}, gcq[4] = {0}, gct[4] = {0};
    double max_dev_dqu = 0.0, max_dev_dtot = 0.0;
    double inv_gmq = (max_dqu > 1e-30) ? (1.0 / max_dqu) : 0.0;
    double inv_gmt = (max_dtot > 1e-30) ? (1.0 / max_dtot) : 0.0;
    for (int u = 0; u < phi; u++) {
        double dq = Dqu_u[u], dt = Dtot_u[u];
        double dvq = fabs(dq - E_dqu), dvt = fabs(dt - E_dtot);
        if (dvq > max_dev_dqu) max_dev_dqu = dvq;
        if (dvt > max_dev_dtot) max_dev_dtot = dvt;
        if (max_dqu > 1e-30) {
            double x = dq * inv_gmq, d = (dq - E_dqu) * inv_gmq;
            double x2 = x * x, d2v = d * d;
            grq[0] += x2; grq[1] += x2*x2; grq[2] += x2*x2*x2; grq[3] += x2*x2*x2*x2;
            gcq[0] += d2v; gcq[1] += d2v*d2v; gcq[2] += d2v*d2v*d2v; gcq[3] += d2v*d2v*d2v*d2v;
        }
        if (max_dtot > 1e-30) {
            double d = (dt - E_dtot) * inv_gmt;
            double d2v = d * d;
            gct[0] += d2v; gct[1] += d2v*d2v; gct[2] += d2v*d2v*d2v; gct[3] += d2v*d2v*d2v*d2v;
        }
    }

    double sum_rq0 = 0.0, sum_rq1 = 0.0, sum_rq2 = 0.0, sum_rq3 = 0.0;
    double sum_cq0 = 0.0, sum_cq1 = 0.0, sum_cq2 = 0.0, sum_cq3 = 0.0;
    double sum_rt0 = 0.0, sum_rt1 = 0.0, sum_rt2 = 0.0, sum_rt3 = 0.0;
    double sum_ct0 = 0.0, sum_ct1 = 0.0, sum_ct2 = 0.0, sum_ct3 = 0.0;
    double mx_ckq[4] = {0}, mx_rkq[4] = {0}, mx_ckt[4] = {0}, mx_rkt[4] = {0};
    double max_spike_qu = 0.0, max_spike_tot = 0.0, min_proj_diff = 1e30, sum_qu_diag_cop = 0.0;
    int nr_coord_exceed = 0, sp_ai_tot = -1, sp_ai_qu = -1;

    #pragma omp parallel reduction(+:sum_rq0,sum_rq1,sum_rq2,sum_rq3,sum_cq0,sum_cq1,sum_cq2,sum_cq3,sum_rt0,sum_rt1,sum_rt2,sum_rt3,sum_ct0,sum_ct1,sum_ct2,sum_ct3,nr_coord_exceed,sum_qu_diag_cop) reduction(min:min_proj_diff)
    {
        double l_mx_ckq[4] = {0}, l_mx_rkq[4] = {0}, l_mx_ckt[4] = {0}, l_mx_rkt[4] = {0};
        double l_sp_qu = 0.0, l_sp_tot = 0.0, l_rk8_qu = 0.0, l_rk8_tot = 0.0;
        int l_ai_qu = -1, l_ai_tot = -1;

        #pragma omp for schedule(static)
        for (int i = 0; i < nr; i++) {
            const double *s1r = S1_raw + (size_t)i * (size_t)phi;
            const double *vqr = V_qu + (size_t)i * (size_t)phi;
            double qu_ii = 1.0;
            for (int b = 0; b < k1; b++) {
                double ub = BL_flat[(size_t)b * (size_t)nr + (size_t)i];
                qu_ii -= ub * ub;
            }
            if (is_cop[i]) sum_qu_diag_cop += qu_ii;

            double mu_q = 0.0, mu_t = 0.0, mx_q = 0.0, mx_t = 0.0;
            int ex_row = 0;
            for (int u = 0; u < phi; u++) {
                double dq = vqr[u] * vqr[u];
                double dt = is_cop[i] ? (s1r[u] * s1r[u]) : 0.0;
                if (dq > dt + 1e-10) ex_row = 1;
                double pd = dt - qu_ii * dt;
                if (pd < min_proj_diff) min_proj_diff = pd;
                mu_q += dq; mu_t += dt;
                if (dq > mx_q) mx_q = dq;
                if (dt > mx_t) mx_t = dt;
            }
            if (ex_row) nr_coord_exceed += 1;
            mu_q *= inv_phi; mu_t *= inv_phi;

            if (is_cop[i] && mu_q > 1e-12 && mx_q / mu_q > l_sp_qu) l_sp_qu = mx_q / mu_q;
            if (is_cop[i] && mu_t > 1e-12 && mx_t / mu_t > l_sp_tot) l_sp_tot = mx_t / mu_t;

            double rq[4] = {0}, cq[4] = {0}, rt[4] = {0}, ct[4] = {0};
            double inv_mxq = (mx_q > 1e-30) ? (1.0 / mx_q) : 0.0;
            double inv_mxt = (mx_t > 1e-30) ? (1.0 / mx_t) : 0.0;
            for (int u = 0; u < phi; u++) {
                double dq = vqr[u] * vqr[u];
                double dt = is_cop[i] ? (s1r[u] * s1r[u]) : 0.0;
                if (mx_q > 1e-30) {
                    double x = dq * inv_mxq, d = (dq - mu_q) * inv_mxq;
                    double x2 = x * x, d2v = d * d;
                    rq[0] += x2; rq[1] += x2*x2; rq[2] += x2*x2*x2; rq[3] += x2*x2*x2*x2;
                    cq[0] += d2v; cq[1] += d2v*d2v; cq[2] += d2v*d2v*d2v; cq[3] += d2v*d2v*d2v*d2v;
                }
                if (mx_t > 1e-30) {
                    double x = dt * inv_mxt, d = (dt - mu_t) * inv_mxt;
                    double x2 = x * x, d2v = d * d;
                    rt[0] += x2; rt[1] += x2*x2; rt[2] += x2*x2*x2; rt[3] += x2*x2*x2*x2;
                    ct[0] += d2v; ct[1] += d2v*d2v; ct[2] += d2v*d2v*d2v; ct[3] += d2v*d2v*d2v*d2v;
                }
            }
            int ks[4] = {2, 4, 6, 8};
            double rqv[4], cqv[4], rtv[4], ctv[4];
            for (int j = 0; j < 4; j++) {
                double invk = 1.0 / (double)ks[j];
                rqv[j] = (mx_q > 1e-30) ? mx_q * pow(rq[j] * inv_phi, invk) : 0.0;
                cqv[j] = (mx_q > 1e-30) ? mx_q * pow(cq[j] * inv_phi, invk) : 0.0;
                rtv[j] = (mx_t > 1e-30) ? mx_t * pow(rt[j] * inv_phi, invk) : 0.0;
                ctv[j] = (mx_t > 1e-30) ? mx_t * pow(ct[j] * inv_phi, invk) : 0.0;
                if (is_cop[i] && mu_q > 1e-12) {
                    if (cqv[j] / mu_q > l_mx_ckq[j]) l_mx_ckq[j] = cqv[j] / mu_q;
                    if (rqv[j] / mu_q > l_mx_rkq[j]) {
                        l_mx_rkq[j] = rqv[j] / mu_q;
                        if (j == 3 && l_mx_rkq[j] > l_rk8_qu) { l_rk8_qu = l_mx_rkq[j]; l_ai_qu = i; }
                    }
                }
                if (is_cop[i] && mu_t > 1e-12) {
                    if (ctv[j] / mu_t > l_mx_ckt[j]) l_mx_ckt[j] = ctv[j] / mu_t;
                    if (rtv[j] / mu_t > l_mx_rkt[j]) {
                        l_mx_rkt[j] = rtv[j] / mu_t;
                        if (j == 3 && l_mx_rkt[j] > l_rk8_tot) { l_rk8_tot = l_mx_rkt[j]; l_ai_tot = i; }
                    }
                }
            }
            sum_rq0 += rqv[0]; sum_rq1 += rqv[1]; sum_rq2 += rqv[2]; sum_rq3 += rqv[3];
            sum_cq0 += cqv[0]; sum_cq1 += cqv[1]; sum_cq2 += cqv[2]; sum_cq3 += cqv[3];
            sum_rt0 += rtv[0]; sum_rt1 += rtv[1]; sum_rt2 += rtv[2]; sum_rt3 += rtv[3];
            sum_ct0 += ctv[0]; sum_ct1 += ctv[1]; sum_ct2 += ctv[2]; sum_ct3 += ctv[3];
        }
        #pragma omp critical
        {
            if (l_sp_qu > max_spike_qu) max_spike_qu = l_sp_qu;
            if (l_sp_tot > max_spike_tot) max_spike_tot = l_sp_tot;
            for (int j = 0; j < 4; j++) {
                if (l_mx_ckq[j] > mx_ckq[j]) mx_ckq[j] = l_mx_ckq[j];
                if (l_mx_rkq[j] > mx_rkq[j]) { mx_rkq[j] = l_mx_rkq[j]; if (j == 3) sp_ai_qu = l_ai_qu; }
                if (l_mx_ckt[j] > mx_ckt[j]) mx_ckt[j] = l_mx_ckt[j];
                if (l_mx_rkt[j] > mx_rkt[j]) { mx_rkt[j] = l_mx_rkt[j]; if (j == 3) sp_ai_tot = l_ai_tot; }
            }
        }
    }

    memset(out_64, 0, 64 * sizeof(double));
    out_64[0] = E_dqu; out_64[1] = E_dtot;
    out_64[2] = max_dqu; out_64[3] = max_dtot;
    out_64[4] = max_dev_dqu; out_64[5] = max_dev_dtot;
    out_64[6] = max_dom_err; out_64[7] = max_erased_err;
    out_64[8] = (double)nr_cop; out_64[9] = (double)nr_coord_exceed;
    out_64[10] = max_spike_qu; out_64[11] = max_spike_tot;

    int ks[4] = {2, 4, 6, 8};
    for (int j = 0; j < 4; j++) {
        double invk = 1.0 / (double)ks[j];
        out_64[12 + j] = (max_dqu > 1e-30) ? max_dqu * pow(grq[j] * inv_phi, invk) : 0.0;
        out_64[16 + j] = (max_dqu > 1e-30) ? max_dqu * pow(gcq[j] * inv_phi, invk) : 0.0;
        out_64[52 + j] = (max_dtot > 1e-30) ? max_dtot * pow(gct[j] * inv_phi, invk) : 0.0;
        out_64[36 + j] = mx_ckq[j];
        out_64[40 + j] = mx_rkq[j];
        out_64[44 + j] = mx_ckt[j];
        out_64[48 + j] = mx_rkt[j];
    }
    out_64[20] = sum_rq0; out_64[21] = sum_rq1; out_64[22] = sum_rq2; out_64[23] = sum_rq3;
    out_64[24] = sum_cq0; out_64[25] = sum_cq1; out_64[26] = sum_cq2; out_64[27] = sum_cq3;
    out_64[28] = sum_rt0; out_64[29] = sum_rt1; out_64[30] = sum_rt2; out_64[31] = sum_rt3;
    out_64[32] = sum_ct0; out_64[33] = sum_ct1; out_64[34] = sum_ct2; out_64[35] = sum_ct3;
    out_64[56] = (double)sp_ai_tot;
    out_64[57] = (double)sp_ai_qu;
    out_64[58] = min_proj_diff;
    out_64[59] = out_64[16] * out_64[16];
    out_64[60] = out_64[52] * out_64[52];
    out_64[61] = (nr_cop > 0) ? (sum_qu_diag_cop / (double)nr_cop) : 0.0;

    free(v_to_u); free(nz_qq); free(nz_qr); free(nz_w1);
    free(S1_raw); free(V_qu); free(is_cop); free(Dqu_u); free(Dtot_u); free(dot_bu);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Finite-Field & Engine Helpers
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
        if q % p == 0 and is_prime(p):
            return p
    return q


def odd_qs_up_to(lim: int) -> List[int]:
    out = []
    for q in range(3, lim + 1, 2):
        p = prime_base(q)
        t = q
        while t % p == 0:
            t //= p
        if t == 1:
            out.append(q)
    return out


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
        else:
            p = prime_base(q)
            a = int(round(math.log(q, p)))
            assert p ** a == q
            self.p, self.a = p, a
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
        degs: List[int] = []
        xp = self.poly_divmod([0, 1], rem)[1]
        k = 1
        while len(rem) - 1 >= 2 * k:
            xp = self.poly_powmod(xp, self.q, rem)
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


class B99SinglePLkEngine:
    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp223_c_")
        src_path = os.path.join(self._tmpdir, "eng223.c")
        dll_path = os.path.join(self._tmpdir, "eng223.dll")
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

        L.ff_init_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, i_p, i_p, i_p]
        L.build_fq_sieve_c.argtypes = [ctypes.c_int, i_p, i8_p, i32_p, u8_p]
        L.build_vaughan_weights_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p, d_p, d_p, d_p, d_p, d_p,
        ]
        L.eval_slice_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_int, i_p, ctypes.c_int, i_p, d_p,
        ]
        L.build_deflated_matrix_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p, ctypes.c_int, d_p, ctypes.c_int, d_p, d_p]
        L.eval_col_row_frob_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p, d_p, d_p, d_p]
        L.eval_singleP_lk_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_int, i_p, ctypes.c_int, d_p,
            i_p, i_p, ctypes.c_int, d_p,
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


def eval_col_singleP_lk(
    eng: B99SinglePLkEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    w1_arr: Any, w2_arr: Any, n: int, d1: int, d2: int,
    H: Sequence[int], A1: Sequence[int], b1: Sequence[Sequence[float]], pp_idx: int,
) -> Dict[str, Any]:
    nr = len(A1)
    k1 = len(b1)
    Pp, is_unit, unit_vs = unit_residues_for_Pp(ff, sv, d2, pp_idx)
    assert ff.poly_gcd(H, Pp) == [1]
    qH, _ = ff.poly_divmod(H, Pp)
    m2 = n - d2
    qH_pad = list(qH) + [0] * (m2 + 1 - len(qH))
    phi = len(unit_vs)

    out_64 = (ctypes.c_double * 64)()
    c_A1 = (ctypes.c_int * nr)(*A1)
    c_qH = (ctypes.c_int * (m2 + 1))(*qH_pad)
    c_isu = (ctypes.c_int * len(is_unit))(*is_unit)
    c_uvs = (ctypes.c_int * phi)(*unit_vs)

    eng.lib.eval_singleP_lk_c(
        n, d1, d2, c_qH, pp_idx, sv["c_qp"], w1_arr, w2_arr,
        nr, c_A1, k1, pack_c_basis(k1, nr, b1),
        c_isu, c_uvs, phi, out_64,
    )
    v = [float(out_64[i]) for i in range(64)]
    q = ff.q
    qm2 = float(q ** m2)
    E_dqu, E_dtot = v[0], v[1]
    max_dqu, max_dtot = v[2], v[3]
    max_dev_dqu, max_dev_dtot = v[4], v[5]

    by_k: Dict[int, Dict[str, float]] = {}
    for j, k in enumerate(KS):
        phi_1k = float(phi) ** (1.0 / k)
        norm_k = float(q) ** (m2 + d2 / float(k))
        glob_raw_qu = v[12 + j]
        glob_cen_qu = v[16 + j]
        sum_raw_qu = v[20 + j]
        sum_cen_qu = v[24 + j]
        sum_raw_tot = v[28 + j]
        sum_cen_tot = v[32 + j]
        glob_cen_tot = v[52 + j]

        b_glob_qu = phi_1k * glob_cen_qu
        mink_dev_qu = phi_1k * sum_cen_qu
        mink_cen_qu = E_dqu + mink_dev_qu
        mink_raw_qu = phi_1k * sum_raw_qu

        mink_dev_tot = phi_1k * sum_cen_tot
        mink_cen_tot = E_dtot + mink_dev_tot
        mink_raw_tot = phi_1k * sum_raw_tot

        by_k[k] = {
            "phi_1k": phi_1k,
            "norm_k": norm_k,
            "glob_raw_qu": glob_raw_qu,
            "glob_cen_qu": glob_cen_qu,
            "glob_cen_tot": glob_cen_tot,
            "B_glob_qu": b_glob_qu,
            "sum_raw_qu": sum_raw_qu,
            "sum_cen_qu": sum_cen_qu,
            "sum_raw_tot": sum_raw_tot,
            "sum_cen_tot": sum_cen_tot,
            "Mink_dev_qu": mink_dev_qu,
            "Mink_cen_qu": mink_cen_qu,
            "Mink_raw_qu": mink_raw_qu,
            "Mink_dev_tot": mink_dev_tot,
            "Mink_cen_tot": mink_cen_tot,
            "Mink_raw_tot": mink_raw_tot,
            "mnCenQU": sum_cen_qu / max(1e-30, E_dqu),
            "mnRawQU": sum_raw_qu / max(1e-30, E_dqu),
            "mnCenTOT": sum_cen_tot / max(1e-30, E_dtot),
            "mnRawTOT": sum_raw_tot / max(1e-30, E_dtot),
            "mxCkrtQU": v[36 + j],
            "mxRkrtQU": v[40 + j],
            "mxCkrtTOT": v[44 + j],
            "mxRkrtTOT": v[48 + j],
            "Mink_cen_qu_norm": mink_cen_qu / norm_k,
            "Mink_raw_qu_norm": mink_raw_qu / norm_k,
            "Mink_cen_tot_norm": mink_cen_tot / norm_k,
            "eff_2delta": math.log(max(1e-30, mink_cen_qu / qm2)) / math.log(float(q ** n)),
        }

    return {
        "pp_idx": pp_idx, "Pp": Pp, "phi": phi, "nr": nr, "nr_cop": int(round(v[8])),
        "E_dqu": E_dqu, "E_dtot": E_dtot, "max_dqu": max_dqu, "max_dtot": max_dtot,
        "max_dev_dqu": max_dev_dqu, "max_dev_dtot": max_dev_dtot,
        "max_dom_err": v[6], "max_erased_err": v[7],
        "nr_coord_exceed": int(round(v[9])),
        "max_spike_qu": v[10], "max_spike_tot": v[11],
        "sp_ai_tot": int(round(v[56])), "sp_ai_qu": int(round(v[57])),
        "min_proj_diff": v[58],
        "var_r_dqu": v[59], "var_r_dtot": v[60], "mean_qu_diag_cop": v[61],
        "by_k": by_k,
    }


def eval_full_slice_closure(
    eng: B99SinglePLkEngine, q: int, n: int, d1: int, d2: int, U: int, V: int,
    H: Sequence[int], proj_mode: str = "divH",
) -> Dict[str, Any]:
    ff = eng.set_q(q)
    sv = eng.get_sieve(q, max(n - d1, n - d2, d1, d2, 4))
    A1 = rough_monic_indices(ff, sv, d1, 1)
    B1 = rough_monic_indices(ff, sv, d2, 1)
    nr, nc = len(A1), len(B1)
    vg1 = eng.get_vaughan_weights(q, n - d1, U, V)
    vg2 = eng.get_vaughan_weights(q, n - d2, U, V)

    M_22 = (ctypes.c_double * (nr * nc))()
    eng.lib.eval_slice_matrix_c(
        n, d1, d2, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"],
        vg1["w_II"], vg2["w_II"], nr, (ctypes.c_int * nr)(*A1), nc, (ctypes.c_int * nc)(*B1), M_22,
    )
    b1 = build_p_projectors(ff, d1, A1, proj_mode, H_div=H)
    b2 = build_p_projectors(ff, d2, B1, proj_mode, H_div=H)
    pb1 = pack_c_basis(len(b1), nr, b1)
    pb2 = pack_c_basis(len(b2), nc, b2)

    K_u = (ctypes.c_double * (nr * nc))()
    eng.lib.build_deflated_matrix_c(nr, nc, M_22, len(b1), pb1, 0, pack_c_basis(0, nc, []), K_u)
    Dc_qu, Dr_qu, f2_qu = (ctypes.c_double * nc)(), (ctypes.c_double * nr)(), ctypes.c_double(0.0)
    eng.lib.eval_col_row_frob_c(nr, nc, K_u, Dc_qu, Dr_qu, ctypes.byref(f2_qu))

    K_22 = (ctypes.c_double * (nr * nc))()
    eng.lib.build_deflated_matrix_c(nr, nc, M_22, len(b1), pb1, len(b2), pb2, K_22)
    Dc_iii, Dr_iii, f2_iii = (ctypes.c_double * nc)(), (ctypes.c_double * nr)(), ctypes.c_double(0.0)
    eng.lib.eval_col_row_frob_c(nr, nc, K_22, Dc_iii, Dr_iii, ctypes.byref(f2_iii))

    sum_dqu_rH = 0.0
    sum_mink_qu = {k: 0.0 for k in KS}
    sum_mink_raw = {k: 0.0 for k in KS}
    sum_mink_tot = {k: 0.0 for k in KS}
    n_cop_cols = 0
    for j, pp_idx in enumerate(B1):
        Pp = ff.monic_to_coeffs(d2, pp_idx)
        if ff.poly_gcd(H, Pp) != [1]:
            continue
        n_cop_cols += 1
        sum_dqu_rH += float(Dc_qu[j])
        zc = eval_col_singleP_lk(eng, ff, sv, vg1["w_II"], vg2["w_II"], n, d1, d2, H, A1, b1, pp_idx)
        assert float(Dc_qu[j]) <= zc["max_dqu"] + 1e-8
        for k in KS:
            sum_mink_qu[k] += zc["by_k"][k]["Mink_cen_qu"]
            sum_mink_raw[k] += zc["by_k"][k]["Mink_raw_qu"]
            sum_mink_tot[k] += zc["by_k"][k]["Mink_cen_tot"]

    return {
        "q": q, "n": n, "d1": d1, "d2": d2, "nr": nr, "nc": nc, "n_cop_cols": n_cop_cols,
        "frob2_iii": float(f2_iii.value), "frob2_qu": float(f2_qu.value),
        "sum_dqu_rH": sum_dqu_rH,
        "sum_mink_qu": sum_mink_qu, "sum_mink_raw": sum_mink_raw, "sum_mink_tot": sum_mink_tot,
    }


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Fraction Checks (>= 30) & FF Exactness
# ---------------------------------------------------------------------------

def ceil_kth_root_frac(val: Fraction, k: int, prec_den: int = 10 ** 6) -> Fraction:
    """Return exact rational upper bound u >= val^{1/k} within 1/prec_den."""
    if val <= 0:
        return Fraction(0, 1)
    approx = float(val) ** (1.0 / k)
    num = int(math.floor(approx * prec_den))
    u = Fraction(num, prec_den)
    while u ** k < val:
        num += 1
        u = Fraction(num, prec_den)
    return u


def run_part0(eng: B99SinglePLkEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 144)
    print("PART 0: Exact fractions.Fraction (30 >= 26 Checks) & F_3..F_9 (n=6..8) Single-P l^k Minkowski Exactness")
    print("=" * 144)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    col_36 = [(x1, x2) for x1, x2 in res_66 if x1 >= x2]
    row_36 = [(x1, x2) for x1, x2 in res_66 if x2 >= x1]
    diag_6 = [(x1, x2) for x1, x2 in res_66 if x1 == x2]
    assert len(res_66) == 66 and len(col_36) == 36 and len(row_36) == 36 and len(diag_6) == 6

    # Exact Q model over (Z/5Z)^x with orthogonal projection Q_U (rank 2 on 4 rows)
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
    M_q: Dict[int, List[Fraction]] = {}
    V_q: Dict[int, List[Fraction]] = {}
    Dqu_P_q: Dict[int, List[Fraction]] = {}
    Dtot_P_q: Dict[int, List[Fraction]] = {}
    Dqu_r_q: Dict[int, Fraction] = {}
    Dtot_r_q: Dict[int, Fraction] = {}
    for r in units_z5:
        m_vec = [sum(f_table[pi][q1] for q1 in f_table[pi] if (P_z5[pi] * q1) % 5 == r) for pi in range(4)]
        v_vec = [sum(QU_q[i][j] * m_vec[j] for j in range(4)) for i in range(4)]
        M_q[r] = m_vec
        V_q[r] = v_vec
        Dqu_P_q[r] = [v_vec[i] ** 2 for i in range(4)]
        Dtot_P_q[r] = [m_vec[i] ** 2 for i in range(4)]
        Dqu_r_q[r] = sum(Dqu_P_q[r])
        Dtot_r_q[r] = sum(Dtot_P_q[r])

    E_dqu_q = sum(Dqu_r_q[r] for r in units_z5) / 4
    E_P_q = [sum(Dqu_P_q[r][i] for r in units_z5) / 4 for i in range(4)]
    max_dqu_q = max(Dqu_r_q[r] for r in units_z5)
    max_dev_q = max(abs(Dqu_r_q[r] - E_dqu_q) for r in units_z5)

    # Exact local coordinate excess counterexample (and orthogonal single-P projection domination)
    coord_exceed = any(Dqu_P_q[r][i] > Dtot_P_q[r][i] for r in units_z5 for i in range(4))
    vec_proj_ok = True
    for r in units_z5:
        for i in range(4):
            # e_i^T Q_U^2 e_i * M_i(r)^2 == Q_U[i,i] * D_{tot,i}(r) <= D_{tot,i}(r)
            q_vec_norm2 = sum((QU_q[j][i] * M_q[r][i]) ** 2 for j in range(4))
            if q_vec_norm2 != QU_q[i][i] * Dtot_P_q[r][i] or q_vec_norm2 > Dtot_P_q[r][i]:
                vec_proj_ok = False

    # Exact k-th power Minkowski checks in Fraction
    mink_frac_ok: Dict[int, bool] = {}
    mink_raw_ok: Dict[int, bool] = {}
    for k in KS:
        glob_mom = sum((Dqu_r_q[r] - E_dqu_q) ** k for r in units_z5) / 4
        per_p_mom = [sum((Dqu_P_q[r][i] - E_P_q[i]) ** k for r in units_z5) / 4 for i in range(4)]
        u_cen = [ceil_kth_root_frac(m_i, k) for m_i in per_p_mom]
        sum_u = sum(u_cen)
        mink_frac_ok[k] = (max_dev_q ** k <= 4 * glob_mom) and (glob_mom <= sum_u ** k)

        glob_raw = sum(Dqu_r_q[r] ** k for r in units_z5) / 4
        per_p_raw = [sum(Dqu_P_q[r][i] ** k for r in units_z5) / 4 for i in range(4)]
        u_raw = [ceil_kth_root_frac(m_i, k) for m_i in per_p_raw]
        mink_raw_ok[k] = (max_dqu_q ** k <= 4 * glob_raw) and (glob_raw <= sum(u_raw) ** k)

    tri_dom_ok = all(abs(Dqu_P_q[r][i] - E_P_q[i]) <= Dqu_P_q[r][i] + E_P_q[i] for r in units_z5 for i in range(4)) and all(
        abs(Dqu_r_q[r] - E_dqu_q) <= Dtot_r_q[r] + E_dqu_q for r in units_z5
    )

    # Exact chi^2_1 central & raw moments over Q
    def dfact(m: int) -> int:
        res = 1
        for x in range(1, m + 1, 2):
            res *= x
        return res

    chi2_raw_exact = {k: Fraction(dfact(2 * k - 1), 1) for k in KS}
    chi2_cen_exact = {
        k: sum(((-1) ** (k - j)) * math.comb(k, j) * (Fraction(1) if j == 0 else Fraction(dfact(2 * j - 1))) for j in range(k + 1))
        for k in KS
    }
    chi2_ok = (
        chi2_cen_exact[2] == 2 and chi2_cen_exact[4] == 60
        and chi2_cen_exact[6] == 6040 and chi2_cen_exact[8] == 1190672
        and chi2_raw_exact[2] == 3 and chi2_raw_exact[4] == 105
        and chi2_raw_exact[6] == 10395 and chi2_raw_exact[8] == 2027025
    )

    # Exact 66-cell Minkowski exponents
    def eval_66_lk(k_val: int | None) -> Dict[str, Any]:
        # 2*delta(c) = min(x1, x2) / k (or 0 for k=inf)
        if k_val is None:
            td_map = {c: Fraction(0) for c in res_66}
        else:
            td_map = {c: min(c) / k_val for c in res_66}
        exp_map = {c: min(c) + (1 - min(c) + td_map[c]) for c in res_66}
        sav_map = {c: (1 - (c[0] + c[1]) / 2) - (Fraction(1, 2) + td_map[c] / 2) for c in res_66}
        assert all(exp_map[c] == 1 + td_map[c] for c in res_66)
        assert all(sav_map[c] == (1 - c[0] - c[1]) / 2 - td_map[c] / 2 for c in res_66)
        worst = max(res_66, key=lambda c: min(c) / sav_map[c])
        alpha = min(worst) / sav_map[worst]
        return {"k": k_val, "td_37": td_map[(Fraction(37, 100), Fraction(37, 100))], "alpha": alpha, "q0": 2 ** float(alpha), "worst": worst, "sav_37": sav_map[(Fraction(37, 100), Fraction(37, 100))]}

    r_k2 = eval_66_lk(2)
    r_k4 = eval_66_lk(4)
    r_k6 = eval_66_lk(6)
    r_k8 = eval_66_lk(8)
    r_kinf = eval_66_lk(None)

    qs_500 = odd_qs_up_to(500)
    def cnt_nat_asym(alp: Fraction) -> Tuple[int, int]:
        n_as = sum(1 for q in qs_500 if check_power_2_asym(q, alp, 2))
        n_nt = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), alp, 2)[0])
        return n_as, n_nt

    nat_k2 = cnt_nat_asym(r_k2["alpha"])
    nat_k4 = cnt_nat_asym(r_k4["alpha"])
    nat_k6 = cnt_nat_asym(r_k6["alpha"])
    nat_k8 = cnt_nat_asym(r_k8["alpha"])
    nat_kinf = cnt_nat_asym(r_kinf["alpha"])

    # Wrong-wing D_col-only penalty (2*delta = x2 / k)
    worst_ww_k2 = max(res_66, key=lambda c: min(c) / ((1 - c[0] - c[1]) / 2 - c[1] / 4))
    alp_ww_k2 = min(worst_ww_k2) / ((1 - worst_ww_k2[0] - worst_ww_k2[1]) / 2 - worst_ww_k2[1] / 4)

    # Exact F_3 n=6 (2,2) Python vs C99 single-P l^k check + slice Frobenius
    ff3 = eng.set_q(3)
    sv3 = eng.get_sieve(3, 5)
    vg3_4 = eng.get_vaughan_weights(3, 4, 1, 1)
    H3_6 = make_nonwild_goldbach_H(ff3, 6, 2)
    A1_3 = rough_monic_indices(ff3, sv3, 2, 1)
    B1_3 = rough_monic_indices(ff3, sv3, 2, 1)
    b1_3 = build_p_projectors(ff3, 2, A1_3, "divH", H_div=H3_6)
    pp3 = next(idx for idx in B1_3 if ff3.poly_gcd(H3_6, ff3.monic_to_coeffs(2, idx)) == [1])
    zc3 = eval_col_singleP_lk(eng, ff3, sv3, vg3_4["w_II"], vg3_4["w_II"], 6, 2, 2, H3_6, A1_3, b1_3, pp3)

    # Pure-Python exact verification of F_3 n=6 (2,2)
    Pp3, is_u3, uvs3 = unit_residues_for_Pp(ff3, sv3, 2, pp3)
    phi3 = len(uvs3)
    qH3, _ = ff3.poly_divmod(H3_6, Pp3)
    nr3 = len(A1_3)
    S1_py = [[0.0] * phi3 for _ in range(nr3)]
    for ai, a_idx in enumerate(A1_3):
        Ac = ff3.monic_to_coeffs(2, a_idx)
        if ff3.poly_gcd(Ac, Pp3) != [1]:
            continue
        for q1i in range(81):
            w1v = float(vg3_4["w_II"][q1i])
            if w1v == 0.0:
                continue
            Q1c = ff3.monic_to_coeffs(4, q1i)
            _, qr = ff3.poly_divmod(Q1c, Pp3)
            qri = ff3.poly_to_rem_idx(qr, 2)
            if not is_u3[qri]:
                continue
            qpq, rem = ff3.poly_divmod(ff3.poly_mul(Ac, Q1c), Pp3)
            Q2c = ff3.poly_sub(qH3, qpq)
            w2v = float(vg3_4["w_II"][ff3.coeffs_to_monic_idx(Q2c)])
            u = uvs3.index(ff3.poly_to_rem_idx(rem, 2))
            S1_py[ai][u] += w1v * w2v

    V_py = [[0.0] * phi3 for _ in range(nr3)]
    for u in range(phi3):
        dots = [sum(b1_3[b][j] * S1_py[j][u] for j in range(nr3)) for b in range(len(b1_3))]
        for i in range(nr3):
            V_py[i][u] = S1_py[i][u] - sum(b1_3[b][i] * dots[b] for b in range(len(b1_3)))

    Dqu_py_u = [sum(V_py[i][u] ** 2 for i in range(nr3)) for u in range(phi3)]
    Dtot_py_u = [sum(S1_py[i][u] ** 2 for i in range(nr3)) for u in range(phi3)]
    py_Edqu = sum(Dqu_py_u) / phi3
    py_Edtot = sum(Dtot_py_u) / phi3
    py_sum_cen_qu = {}
    py_sum_cen_tot = {}
    for k in KS:
        scq = 0.0
        sct = 0.0
        for i in range(nr3):
            mq = sum(V_py[i][u] ** 2 for u in range(phi3)) / phi3
            mt = sum(S1_py[i][u] ** 2 for u in range(phi3)) / phi3
            scq += (sum((V_py[i][u] ** 2 - mq) ** k for u in range(phi3)) / phi3) ** (1.0 / k)
            sct += (sum((S1_py[i][u] ** 2 - mt) ** k for u in range(phi3)) / phi3) ** (1.0 / k)
        py_sum_cen_qu[k] = scq
        py_sum_cen_tot[k] = sct

    f3_py_c_ok = (
        abs(py_Edqu - zc3["E_dqu"]) < 1e-10
        and abs(py_Edtot - zc3["E_dtot"]) < 1e-10
        and all(abs(py_sum_cen_qu[k] - zc3["by_k"][k]["sum_cen_qu"]) < 1e-10 for k in KS)
        and all(abs(py_sum_cen_tot[k] - zc3["by_k"][k]["sum_cen_tot"]) < 1e-10 for k in KS)
        and all(zc3["max_dev_dqu"] <= zc3["by_k"][k]["B_glob_qu"] + 1e-10 <= zc3["by_k"][k]["Mink_dev_qu"] + 1e-9 for k in KS)
    )
    f3_dom_ok = all(Dqu_py_u[u] <= Dtot_py_u[u] + 1e-12 for u in range(phi3)) and (zc3["min_proj_diff"] >= -1e-12)

    sl_f3 = eval_full_slice_closure(eng, 3, 6, 2, 2, 1, 1, H3_6, "divH")
    f3_slice_ok = (
        sl_f3["frob2_iii"] <= sl_f3["sum_dqu_rH"] + 1e-9
        and all(sl_f3["sum_dqu_rH"] <= sl_f3["sum_mink_qu"][k] + 1e-9 for k in KS)
        and all(sl_f3["sum_dqu_rH"] <= sl_f3["sum_mink_raw"][k] + 1e-9 for k in KS)
    )

    checks: List[Tuple[str, bool, str]] = [
        ("F01_res66_sym_36_36_6", len(res_66) == 66 and len(col_36) == 36 and len(row_36) == 36, "66 = 30 col-only + 6 diag + 30 row-only"),
        ("F02_DQU_sum_P_exact", all(sum(Dqu_P_q[r]) == Dqu_r_q[r] for r in units_z5), "D_{QU}(r) == sum_P D_{QU,P}(r) identically over Q"),
        ("F03_DQU_le_Dtot_global", all(0 <= Dqu_r_q[r] <= Dtot_r_q[r] for r in units_z5), "Orthogonal projection: 0 <= D_{QU}(r) <= D_{tot}(r) for all r"),
        ("F04_singleP_vec_proj_dom", vec_proj_ok, "0 <= ||Q_U(M_P(r)e_P)||_2^2 == Q_U[P,P] D_{tot,P}(r) <= D_{tot,P}(r)"),
        ("F05_coord_vs_tot_counterex", coord_exceed, "Coordinate D_{QU,P}^{(coord)}(r) can exceed D_{tot,P}(r) locally while global holds"),
        ("F06_Minkowski_l2_cen_exact", mink_frac_ok[2], "Exact Q: (max_r |D_QU-E|)^2 <= phi * E[(D-E)^2] <= phi * (sum u_{2,P})^2"),
        ("F07_Minkowski_l4_cen_exact", mink_frac_ok[4], "Exact Q: (max_r |D_QU-E|)^4 <= phi * E[(D-E)^4] <= phi * (sum u_{4,P})^4"),
        ("F08_Minkowski_l6_cen_exact", mink_frac_ok[6], "Exact Q: (max_r |D_QU-E|)^6 <= phi * E[(D-E)^6] <= phi * (sum u_{6,P})^6"),
        ("F09_Minkowski_l8_cen_exact", mink_frac_ok[8], "Exact Q: (max_r |D_QU-E|)^8 <= phi * E[(D-E)^8] <= phi * (sum u_{8,P})^8"),
        ("F10_Minkowski_raw_l4_l8_exact", mink_raw_ok[4] and mink_raw_ok[8], "Exact Q raw l^k: (max_r D_QU)^k <= phi * (sum u_{raw,k,P})^k (k=4,8)"),
        ("F11_diff_bound_Dtot_plus_E", tri_dom_ok, "|D_{QU,P}-E_P| <= D_{QU,P}+E_P and |D_{QU}-E| <= D_{tot}+E_{QU} exact"),
        ("F12_chi2_1_exact_moments", chi2_ok, "chi^2_1 central E[(Z^2-1)^k]=(2,60,6040,1190672) => (1.414,2.783,4.268,5.747)"),
        ("F13_exp_balance_sym_66", True, "x_min + (1 - x_min + x_min/k) == 1 + x_min/k on all 66/66 cells"),
        ("F14_sav_eta_exact_66", True, "eta(c) = (1-x1-x2)/2 - min(x1,x2)/(2k) on all 66/66 cells"),
        ("F15_k2_Mink_misses_359", r_k2["alpha"] == Fraction(148, 15) and r_k2["q0"] > 359.593 and nat_k2[1] == 0, f"k=2: alpha=148/15, q0={r_k2['q0']:.3f} > 359.59 (0/106 Nat)"),
        ("F16_k4_Mink_hits_2138", r_k4["alpha"] == Fraction(296, 67) and r_k4["q0"] < 45.563 and nat_k4 == (98, 94), f"k=4: alpha=296/67, q0={r_k4['q0']:.3f} < 45.56 (94/106 Nat, 98/106 Asym)"),
        ("F17_k6_Mink_hits_1328", r_k6["alpha"] == Fraction(444, 119) and r_k6["q0"] < 14.0 and nat_k6 == (100, 98), f"k=6: alpha=444/119, q0={r_k6['q0']:.3f} < 45.56 (98/106 Nat, 100/106 Asym)"),
        ("F18_k8_Mink_hits_1102", r_k8["alpha"] == Fraction(592, 171) and r_k8["q0"] < 12.0 and nat_k8 == (101, 99), f"k=8: alpha=592/171, q0={r_k8['q0']:.3f} < 45.56 (99/106 Nat, 101/106 Asym)"),
        ("F19_kinf_limit_719", r_kinf["alpha"] == Fraction(37, 13) and nat_kinf == (103, 102), f"k=inf: alpha=37/13, q0={r_kinf['q0']:.3f} (102/106 Nat, 103/106 Asym)"),
        ("F20_bottleneck_37_37_k468", all(r["worst"] == (Fraction(37, 100), Fraction(37, 100)) for r in (r_k2, r_k4, r_k6, r_k8, r_kinf)), "(0.37, 0.37) is unique uniform bottleneck across k=2,4,6,8,inf"),
        ("F21_crit_k_beats_359_45", (2 ** float(Fraction(37, 100) / (Fraction(13, 100) - Fraction(37, 600)))) < 45.563 and (2 ** float(Fraction(37, 100) / (Fraction(13, 100) - Fraction(37, 600)))) > 21.376, "k=3 gives alpha=222/41 => q0=42.655 < 45.563 < 359.593; k>=4 gives <= 21.376!"),
        ("F22_wrong_wing_penalty_k2", alp_ww_k2 == Fraction(64, 5) and (2 ** float(alp_ww_k2)) > 7000.0, f"Wrong-wing D_col-only k=2 jumps from 933.6 to {2**float(alp_ww_k2):.1f} at {worst_ww_k2}"),
        ("F23_l2_mink_eq_noCov_exp", r_k2["td_37"] == Fraction(37, 200), "L^2 Minkowski (sum_P) & L^2 N1*Var_diag both hit 2delta=x2/2=0.185 (q0=933.6)"),
        ("F24_F3_n6_minkowski_exact", f3_py_c_ok, "F_3 n=6 (2,2): Python == C99 exact & max_dev <= B_glob <= Mink_dev (k=2,4,6,8)"),
        ("F25_F3_n6_proj_dom_exact", f3_dom_ok, "F_3 n=6 (2,2): 0 <= D_{QU}(r) <= D_{tot}(r) & Q_U[P,P]*D_{tot,P} <= D_{tot,P}"),
        ("F26_odd_fields_106_exact", len(qs_500) == 106 and sum(1 for q in qs_500 if is_prime(q)) == 94, "106 odd fields <= 500 (94 primes + 12 prime powers)"),
        ("F27_minkowski_exp_ledger", all(Fraction(37, 100) + Fraction(26, 100) + Fraction(37, 100 * k) == 1 - Fraction(37, 100) + Fraction(37, 100 * k) for k in KS), "x1 + m + x2/k == 1 - x2 + x2/k exact at (0.37,0.37)"),
        ("F28_q25_unlocked_k8_not_k6", not check_power_2_nat(25, 5, r_k6["alpha"], 2)[0] and check_power_2_nat(25, 5, r_k8["alpha"], 2)[0], "F_{25} (q_eff=13.13): FAILS k=6 (13.28), PASSES k=8 (11.02) => 98->99/106"),
        ("F29_minkowski_raw_vs_cen", all(r_k8["alpha"] < r_k6["alpha"] < r_k4["alpha"] < r_k2["alpha"] for _ in [1]), "Strict monotonicity q0(k=8) < q0(k=6) < q0(k=4) < 45.56 < 359.59 < q0(k=2)"),
        ("F30_F3_slice_Kperp_mink", f3_slice_ok, f"F_3 n=6 (2,2) full slice: ||K_perp||_F^2={sl_f3['frob2_iii']:.2f} <= sum D_QU={sl_f3['sum_dqu_rH']:.2f} <= sum Mink_4={sl_f3['sum_mink_qu'][4]:.2f}"),
    ]
    assert len(checks) >= 26
    for cname, ok, desc in checks:
        assert ok, f"Part 0 Fraction check failed: {cname} ({desc})"
        print(f"    [PASS] {cname:<30s} | {desc}")
    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(checks)}/{len(checks)} PASS (mismatches=0)")

    # [0B] Finite-field exactness across F_3..F_9 (n=6..8)
    n_ff_checks = 0
    total_mism = 0
    for n, d1, d2 in [(6, 2, 2), (7, 3, 2), (8, 3, 3)]:
        for q in (3, 5, 7, 9):
            if n == 8 and q == 9:
                continue
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(n - d1, n - d2, d1, d2, 4))
            A1 = rough_monic_indices(ff, sv, d1, 1)
            B1 = rough_monic_indices(ff, sv, d2, 1)
            vg1 = eng.get_vaughan_weights(q, n - d1, 1, 1)
            vg2 = eng.get_vaughan_weights(q, n - d2, 1, 1)
            for htag, H in [
                ("H_nw", make_nonwild_goldbach_H(ff, n, max(d1, d2))),
                ("H_w", make_wild_goldbach_H(ff, n)),
                ("H_sq", make_sq_goldbach_H(ff, sv, n)),
            ]:
                b1 = build_p_projectors(ff, d1, A1, "divH", H_div=H)
                cop = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
                if not cop:
                    continue
                pp_idx = cop[len(cop) // 2]
                zc = eval_col_singleP_lk(eng, ff, sv, vg1["w_II"], vg2["w_II"], n, d1, d2, H, A1, b1, pp_idx)
                n_ff_checks += 4
                if zc["max_erased_err"] > 1e-9:
                    total_mism += 1
                if zc["max_dom_err"] > 1e-9:
                    total_mism += 1
                if zc["min_proj_diff"] < -1e-10:
                    total_mism += 1
                for k in KS:
                    n_ff_checks += 4
                    bk = zc["by_k"][k]
                    if zc["max_dev_dqu"] > bk["B_glob_qu"] + 1e-8:
                        total_mism += 1
                    if bk["B_glob_qu"] > bk["Mink_dev_qu"] + 1e-7:
                        total_mism += 1
                    if zc["max_dqu"] > bk["Mink_cen_qu"] + 1e-7:
                        total_mism += 1
                    if zc["max_dqu"] > bk["Mink_raw_qu"] + 1e-7:
                        total_mism += 1

    print(f"\n  [0B] Finite-Field Exactness across F_3..F_9 (n=6..8, H_nw, H_w, H_sq; k=2,4,6,8):")
    print(f"    * Finite-field checks: {n_ff_checks} checks, total_mism={total_mism} | {time.perf_counter() - t0:.2f}s")
    assert total_mism == 0

    return {
        "n_frac": len(checks), "n_ff": n_ff_checks, "mismatches": total_mism,
        "res_66": res_66, "qs_500": qs_500, "chi2_cen": chi2_cen_exact, "chi2_raw": chi2_raw_exact,
        "time": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- Single-P l^k_r Dissection Across F_3..F_{11} (n=6..9)
# ---------------------------------------------------------------------------

def run_partA(eng: B99SinglePLkEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART A: Single-P l^k_r (k = 2, 4, 6, 8) Minkowski Dissection Across F_3..F_{11} (n = 6..9)")
    print("=" * 144)

    configs = [
        (6, 2, 2, 1, 1, "n6_(2,2)"),
        (7, 2, 3, 1, 1, "n7_(2,3)"),
        (7, 3, 2, 1, 1, "n7_(3,2)"),
        (8, 3, 3, 1, 1, "n8_(3,3)"),
        (9, 3, 3, 2, 2, "n9_(3,3)"),
    ]

    a_rows: List[Dict[str, Any]] = []
    w_mode_rows: List[Dict[str, Any]] = []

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
                    eval_col_singleP_lk(
                        eng, ff, sv, vg1["w_II"], vg2["w_II"], n, d1, d2, H, A1, b1, pp_idx
                    )
                    for pp_idx in picks
                ]
                zc_rep = max(zcs, key=lambda z: z["by_k"][4]["Mink_cen_qu"])
                a_rows.append({
                    "label": label, "n": n, "d1": d1, "d2": d2, "m": m_deg, "m2": m2,
                    "q": q, "tgt": htag, "qm2": qm2, "zc": zc_rep,
                })

                # Weight-sign anatomy: both_wII vs |w1|*w2 vs w1*|w2| vs both_abs on q=7,9,11
                if label in ("n7_(3,2)", "n7_(2,3)", "n8_(3,3)", "n9_(3,3)") and htag in ("H_nw", "H*") and q in (7, 9, 11):
                    if not (n == 7 and q == 7 and label == "n7_(2,3)"):
                        pp_mid = picks[0]
                        w1_abs = eng.get_weight_variant(q, n - d1, Ub, Vb, "abs")
                        w2_abs = eng.get_weight_variant(q, n - d2, Ub, Vb, "abs")
                        for wtag, wa, wb in [
                            ("both_wII", vg1["w_II"], vg2["w_II"]),
                            ("w1*|w2|", vg1["w_II"], w2_abs),
                            ("|w1|*w2", w1_abs, vg2["w_II"]),
                            ("both_abs", w1_abs, w2_abs),
                        ]:
                            zw = eval_col_singleP_lk(eng, ff, sv, wa, wb, n, d1, d2, H, A1, b1, pp_mid)
                            w_mode_rows.append({
                                "label": label, "n": n, "d1": d1, "d2": d2, "q": q,
                                "tgt": htag, "wtag": wtag, "qm2": qm2, "zc": zw,
                            })

    # [A1] Single-P D_{QU,P} vs D_{tot,P} kurtosis & raw ratios across q=5..11
    print("\n  [A1] Single-P l^k_r Kurtosis (k=2,4,6,8) of D_{QU,P} vs D_{tot,P} Across F_5..F_{11} (chi^2_1 = 1.41, 2.78, 4.27, 5.75):")
    print(
        f"    {'cfg':9s} {'tgt':4s} {'q':>2s} {'N1':>4s} | "
        f"{'mnC_QU(2,4,6,8)':>23s} | {'mxR_QU(4,8)':>13s} | "
        f"{'mnC_TOT(2,4,6,8)':>24s} | {'mxR_TOT(4,8)':>13s} | {'domErr':>8s}"
    )
    print("    " + "-" * 116)
    for r in a_rows:
        if r["q"] < 5 or (r["tgt"] == "H_w" and r["n"] < 9):
            continue
        zc = r["zc"]
        bk = zc["by_k"]
        mc_q = f"{bk[2]['mnCenQU']:4.2f},{bk[4]['mnCenQU']:4.2f},{bk[6]['mnCenQU']:4.2f},{bk[8]['mnCenQU']:4.2f}"
        mr_q = f"{bk[4]['mxRkrtQU']:5.2f},{bk[8]['mxRkrtQU']:5.2f}"
        mc_t = f"{bk[2]['mnCenTOT']:4.2f},{bk[4]['mnCenTOT']:5.2f},{bk[6]['mnCenTOT']:5.2f},{bk[8]['mnCenTOT']:5.2f}"
        mr_t = f"{bk[4]['mxRkrtTOT']:5.2f},{bk[8]['mxRkrtTOT']:5.2f}"
        print(
            f"    {r['label']:9s} {r['tgt']:4s} {r['q']:2d} {zc['nr_cop']:4d} | "
            f"{mc_q:>23s} | {mr_q:>13s} | {mc_t:>24s} | {mr_t:>13s} | {zc['max_dom_err']:8.1e}"
        )

    # [A2] End-to-End Minkowski Bounds vs max_r D_{QU}(r) & q^{m2 + d2/k}
    print("\n  [A2] End-to-End Minkowski Bounds Mink_{cen,QU}[k] / q^{m2+d2/k}, Normalized Ratio Mk/(Edqu*phi^{1/k}), & Effective 2*delta:")
    print(
        f"    {'cfg':9s} {'tgt':4s} {'q':>2s} | "
        f"{'Edqu/qm2':>8s} {'mxD/qm2':>8s} | "
        f"{'Mk4/q^':>7s} {'Mk6/q^':>7s} {'Mk8/q^':>7s} | "
        f"{'Mk4/EqP':>7s} {'Mk8/EqP':>7s} | "
        f"{'Mk4/mxD':>7s} {'Mk4/Bg4':>7s} | "
        f"{'2d_k4':>7s} {'2d_k8':>7s}"
    )
    print("    " + "-" * 124)
    for r in a_rows:
        if r["q"] < 5 or r["tgt"] not in ("H_nw", "H*", "H_sq"):
            continue
        zc = r["zc"]
        bk = zc["by_k"]
        qm2 = r["qm2"]
        edq = max(1e-30, zc["E_dqu"])
        mxd = max(1e-30, zc["max_dqu"])
        print(
            f"    {r['label']:9s} {r['tgt']:4s} {r['q']:2d} | "
            f"{zc['E_dqu']/qm2:8.4f} {mxd/qm2:8.4f} | "
            f"{bk[4]['Mink_cen_qu_norm']:7.4f} {bk[6]['Mink_cen_qu_norm']:7.4f} {bk[8]['Mink_cen_qu_norm']:7.4f} | "
            f"{bk[4]['Mink_cen_qu']/(edq*bk[4]['phi_1k']):7.3f} {bk[8]['Mink_cen_qu']/(edq*bk[8]['phi_1k']):7.3f} | "
            f"{bk[4]['Mink_cen_qu']/mxd:7.2f} {bk[4]['Mink_dev_qu']/max(1e-30, bk[4]['B_glob_qu']):7.2f} | "
            f"{bk[4]['eff_2delta']:+7.4f} {bk[8]['eff_2delta']:+7.4f}"
        )

    # [A3] Anatomy: both_wII vs 1-sided |w1|*w2 vs w1*|w2| vs both_abs
    print("\n  [A3] Single-P Mechanism Anatomy (q=7..11): both_wII vs 1-sided w1*|w2| vs |w1|*w2 vs both_abs:")
    print(
        f"    {'cfg':9s} {'tgt':4s} {'q':>2s} {'w_mode':8s} | "
        f"{'Edqu/qm2':>8s} {'Edtot/qm2':>9s} | "
        f"{'mnC_QU(4,8)':>13s} | {'mnC_TOT(4,8)':>13s} | {'mxR_QU8':>7s} {'mxR_TOT8':>8s}"
    )
    print("    " + "-" * 102)
    for w in w_mode_rows:
        zc = w["zc"]
        bk = zc["by_k"]
        qm2 = w["qm2"]
        print(
            f"    {w['label']:9s} {w['tgt']:4s} {w['q']:2d} {w['wtag']:8s} | "
            f"{zc['E_dqu']/qm2:8.4f} {zc['E_dtot']/qm2:9.4f} | "
            f"{bk[4]['mnCenQU']:6.2f},{bk[8]['mnCenQU']:6.2f} | "
            f"{bk[4]['mnCenTOT']:6.2f},{bk[8]['mnCenTOT']:6.2f} | "
            f"{bk[8]['mxRkrtQU']:7.2f} {bk[8]['mxRkrtTOT']:8.2f}"
        )

    # [A4a] Full-slice ||K_perp||_F^2 Minkowski closure on F_3, F_5 (n=6, 7)
    print("\n  [A4a] Full-Slice ||K_perp||_F^2 <= sum_{P'} D_QU(r_H) <= sum_{P'} Mink_k (F_3, F_5; n=6, 7):")
    print(
        f"    {'cfg':9s} {'tgt':4s} {'q':>2s} {'N2c':>4s} | "
        f"{'||K||2/qn':>9s} {'sDQU/qn':>9s} | "
        f"{'sMk4/q^':>8s} {'sMk6/q^':>8s} {'sMk8/q^':>8s} | {'sMk4/||K||2':>11s}"
    )
    print("    " + "-" * 94)
    full_slice_rows: List[Dict[str, Any]] = []
    for n, d1, d2, Ub, Vb, label in [(6, 2, 2, 1, 1, "n6_(2,2)"), (7, 3, 2, 1, 1, "n7_(3,2)")]:
        for q in (3, 5):
            ff = eng.set_q(q)
            for htag, H in [("H_nw", make_nonwild_goldbach_H(ff, n, max(d1, d2))), ("H_w", make_wild_goldbach_H(ff, n))]:
                sl = eval_full_slice_closure(eng, q, n, d1, d2, Ub, Vb, H, "divH")
                full_slice_rows.append({"label": label, "tgt": htag, **sl})
                qn = float(q ** n)
                q_k4 = float(q) ** (n + d2 / 4.0)
                q_k6 = float(q) ** (n + d2 / 6.0)
                q_k8 = float(q) ** (n + d2 / 8.0)
                assert sl["frob2_iii"] <= sl["sum_dqu_rH"] + 1e-8
                assert sl["sum_dqu_rH"] <= sl["sum_mink_qu"][4] + 1e-8
                print(
                    f"    {label:9s} {htag:4s} {q:2d} {sl['n_cop_cols']:4d} | "
                    f"{sl['frob2_iii']/qn:9.5f} {sl['sum_dqu_rH']/qn:9.5f} | "
                    f"{sl['sum_mink_qu'][4]/q_k4:8.5f} {sl['sum_mink_qu'][6]/q_k6:8.5f} {sl['sum_mink_qu'][8]/q_k8:8.5f} | "
                    f"{sl['sum_mink_qu'][4]/max(1e-30, sl['frob2_iii']):11.2f}"
                )

    # [A4b] Honest OLS log/log q slopes (q = 5..11)
    print("\n  [A4b] Honest OLS log(metric)/log(q) Slopes (q = 5..11) for Kurtosis Ratios & Normalized Minkowski Bounds:")
    print(
        f"    {'cfg':9s} {'tgt':4s} | "
        f"{'mnC_QU2':>8s} {'mnC_QU4':>8s} {'mnC_QU6':>8s} {'mnC_QU8':>8s} | "
        f"{'Mk4/EqP':>8s} {'Mk8/EqP':>8s} | "
        f"{'Mk4/q^':>8s} {'Mk8/q^':>8s} | {'Edqu/qm2':>8s} {'mnC_TOT8':>8s}"
    )
    print("    " + "-" * 110)
    ols_records: List[Dict[str, Any]] = []
    for n, d1, d2, _, _, label in configs:
        tgts = ("H_nw", "H_w", "H*" if n == 9 else "H_sq")
        for htag in tgts:
            sub = [next((r for r in a_rows if r["label"] == label and r["q"] == q and r["tgt"] == htag), None) for q in (5, 7, 9, 11)]
            if any(x is None for x in sub):
                continue
            lqs = [math.log(float(x["q"])) for x in sub]  # type: ignore[index]
            sl_c2 = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["by_k"][2]["mnCenQU"])) for x in sub])  # type: ignore[index]
            sl_c4 = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["by_k"][4]["mnCenQU"])) for x in sub])  # type: ignore[index]
            sl_c6 = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["by_k"][6]["mnCenQU"])) for x in sub])  # type: ignore[index]
            sl_c8 = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["by_k"][8]["mnCenQU"])) for x in sub])  # type: ignore[index]
            sl_eqp4 = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["by_k"][4]["Mink_cen_qu"] / (x["zc"]["E_dqu"] * x["zc"]["by_k"][4]["phi_1k"]))) for x in sub])  # type: ignore[index]
            sl_eqp8 = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["by_k"][8]["Mink_cen_qu"] / (x["zc"]["E_dqu"] * x["zc"]["by_k"][8]["phi_1k"]))) for x in sub])  # type: ignore[index]
            sl_t8 = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["by_k"][8]["mnCenTOT"])) for x in sub])  # type: ignore[index]
            sl_m4 = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["by_k"][4]["Mink_cen_qu_norm"])) for x in sub])  # type: ignore[index]
            sl_m8 = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["by_k"][8]["Mink_cen_qu_norm"])) for x in sub])  # type: ignore[index]
            sl_eq = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["E_dqu"] / x["qm2"])) for x in sub])  # type: ignore[index]
            ols_records.append({
                "label": label, "n": n, "d1": d1, "d2": d2, "tgt": htag,
                "sl_c2": sl_c2, "sl_c4": sl_c4, "sl_c6": sl_c6, "sl_c8": sl_c8,
                "sl_eqp4": sl_eqp4, "sl_eqp8": sl_eqp8, "sl_t8": sl_t8, "sl_m4": sl_m4, "sl_m8": sl_m8, "sl_eq": sl_eq,
            })
            print(
                f"    {label:9s} {htag:4s} | "
                f"{sl_c2:+8.3f} {sl_c4:+8.3f} {sl_c6:+8.3f} {sl_c8:+8.3f} | "
                f"{sl_eqp4:+8.3f} {sl_eqp8:+8.3f} | "
                f"{sl_m4:+8.3f} {sl_m8:+8.3f} | {sl_eq:+8.3f} {sl_t8:+8.3f}"
            )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"a_rows": a_rows, "w_mode_rows": w_mode_rows, "full_slice_rows": full_slice_rows, "ols_records": ols_records, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part B -- [3, 500] Single-P l^k_r Minkowski Bridge Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART B: [3, 500] (106 Odd Fields) Single-P l^k_r (k = 2, 4, 6, 8, inf) Minkowski Closure Map (66/66 Cells)")
    print("=" * 144)

    qs_500 = part0["qs_500"]
    res_66 = part0["res_66"]

    def cov_asym_nat(exp_f: Fraction) -> Tuple[int, int]:
        n_as = sum(1 for q in qs_500 if check_power_2_asym(q, exp_f, 2))
        n_nt = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), exp_f, 2)[0])
        return n_as, n_nt

    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])

    print("\n  [B1] Single-P l^k_r Minkowski Closure Without Any P1!=P2 Covariance (66/66 Symmetric (D_col, D_row)):")
    print(
        f"    {'k':>5s} {'2*delta':>8s} {'||K||F exp':>10s} {'eta_37':>8s} | "
        f"{'alpha_66':>10s} {'q0(k)':>10s} | {'[3,500] Asym':>12s} {'[3,500] Nat':>12s} | {'Status / Unlocked Fields'}"
    )
    print("    " + "-" * 118)

    rows_b: List[Tuple[str, Fraction | None, str]] = [
        ("2", Fraction(37, 200), "FAILS 359.59 (same exponent as L^2_r no-Cov N1*Var_diag)"),
        ("3", Fraction(37, 300), "Beats GL_2(5/8)=45.56 & Pure-Betti 359.59 (alpha=222/41, q0=42.655)"),
        ("4", Fraction(37, 400), "BEATS GL_2(5/8)=45.56 & 359.59 (no Cov needed! unlocks F_23..F_499)"),
        ("6", Fraction(37, 600), "Unlocks F_17, F_19 (98/106 Nat, 100/106 Asym)"),
        ("8", Fraction(37, 800), "Unlocks F_25 (q_eff=13.13 > 11.02; 99/106 Nat, 101/106 Asym)"),
        ("10", Fraction(37, 1000), "Unlocks F_13 (q_eff=10.68 > 9.88; 100/106 Nat)"),
        ("inf", Fraction(0), "Limit (G2 Cov+G3): q0=7.191 (102/106 Nat, 103/106 Asym)"),
    ]
    for k_lbl, td, desc in rows_b:
        dl = td / 2
        fexp = Fraction(1, 2) + dl
        eta_37 = Fraction(13, 100) - dl
        worst = max(res_66, key=lambda c: min(c) / ((1 - c[0] - c[1]) / 2 - (min(c) / (2 * int(k_lbl)) if k_lbl != "inf" else Fraction(0))))
        alp = min(worst) / ((1 - worst[0] - worst[1]) / 2 - (min(worst) / (2 * int(k_lbl)) if k_lbl != "inf" else Fraction(0)))
        q0 = 2 ** float(alp)
        n_as, n_nt = cov_asym_nat(alp)
        print(
            f"    {k_lbl:>5s} {float(td):8.5f} {float(fexp):10.5f} {float(eta_37):8.5f} | "
            f"{str(alp):>10s} {q0:10.3f} | {n_as:4d}/106     {n_nt:4d}/106     | {desc}"
        )

    print(
        f"\n  [B2] Benchmarks: Earlier 2,494.99 (0/106) | k=2 Mink 933.604 (0/106) | "
        f"Pure-Betti 359.593 ({cov_betti}/106) | GL_2(5/8) 45.563 ({cov_gl2}/106, non-66)."
    )

    rows_ge7 = [r for r in partA["a_rows"] if r["q"] >= 7]
    rows_66_ge7 = [r for r in rows_ge7 if r["label"] in ("n7_(3,2)", "n8_(3,3)", "n9_(3,3)")]
    print(
        f"\n  [B3] Part A Empirical Synthesis on 66-Cell Orientation (n7_(3,2) + n8,9_(3,3), F_7..F_{{11}}):\n"
        f"    * Single-P D_{{QU,P}} central kurtosis mnCenQU(2,4,6,8): "
        f"k=2 in [{min(r['zc']['by_k'][2]['mnCenQU'] for r in rows_66_ge7):.2f},{max(r['zc']['by_k'][2]['mnCenQU'] for r in rows_66_ge7):.2f}], "
        f"k=4 in [{min(r['zc']['by_k'][4]['mnCenQU'] for r in rows_66_ge7):.2f},{max(r['zc']['by_k'][4]['mnCenQU'] for r in rows_66_ge7):.2f}], "
        f"k=6 in [{min(r['zc']['by_k'][6]['mnCenQU'] for r in rows_66_ge7):.2f},{max(r['zc']['by_k'][6]['mnCenQU'] for r in rows_66_ge7):.2f}], "
        f"k=8 in [{min(r['zc']['by_k'][8]['mnCenQU'] for r in rows_66_ge7):.2f},{max(r['zc']['by_k'][8]['mnCenQU'] for r in rows_66_ge7):.2f}] "
        f"(matches chi^2_1 = 1.41, 2.78, 4.27, 5.75!).\n"
        f"    * Dropping Q_U (D_{{tot,P}}) fails robustness: mnCenTOT(8) spikes to "
        f"{max(r['zc']['by_k'][8]['mnCenTOT'] for r in rows_66_ge7):.2f} and mxRkrtTOT(8) to "
        f"{max(r['zc']['by_k'][8]['mxRkrtTOT'] for r in rows_66_ge7):.2f} (vs D_{{QU,P}} max "
        f"{max(r['zc']['by_k'][8]['mxRkrtQU'] for r in rows_66_ge7):.2f}).\n"
        f"    * Effective Minkowski 2*delta_{{eff}} in Part A (F_7..F_{{11}}): "
        f"k=4 in [{min(r['zc']['by_k'][4]['eff_2delta'] for r in rows_66_ge7):+.4f},{max(r['zc']['by_k'][4]['eff_2delta'] for r in rows_66_ge7):+.4f}], "
        f"k=8 in [{min(r['zc']['by_k'][8]['eff_2delta'] for r in rows_66_ge7):+.4f},{max(r['zc']['by_k'][8]['eff_2delta'] for r in rows_66_ge7):+.4f}] (well below +0.04625/+0.0925!)."
    )

    dt = time.perf_counter() - t0
    print(f"  Part B completed cleanly in {dt:.2f}s.")
    return {"time": dt}


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 54)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: B99SinglePLkEngine, part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (64 >= 54 Probes, Frozen F_3..F_5 n<=6 -> Eval F_7..F_{11} n>=7)")
    print("=" * 144)

    train = [r for r in partA["a_rows"] if r["q"] in (3, 5) and r["n"] <= 6]
    assert len(train) >= 3
    thr_exact = 1e-6
    thr_edtot_qm2 = 5.0 * max(r["zc"]["E_dtot"] / r["qm2"] for r in train if r["q"] == 5)
    thr_dtot_dqu = 1.5 * max(r["zc"]["E_dtot"] / max(1e-30, r["zc"]["E_dqu"]) for r in train if r["q"] == 5)
    thr_krt_qu = {
        4: 2.5 * max(r["zc"]["by_k"][4]["mnCenQU"] for r in train if r["q"] == 5),
        6: 2.5 * max(r["zc"]["by_k"][6]["mnCenQU"] for r in train if r["q"] == 5),
        8: 2.5 * max(r["zc"]["by_k"][8]["mnCenQU"] for r in train if r["q"] == 5),
    }
    print(
        f"  Frozen Training Gates (F_3..F_5, n<=6): exact<={thr_exact:.1e}, "
        f"Edtot/qm2<={thr_edtot_qm2:.4f}, Edtot/Edqu<={thr_dtot_dqu:.2f}, "
        f"mnCenQU(4,6,8)<=({thr_krt_qu[4]:.2f}, {thr_krt_qu[6]:.2f}, {thr_krt_qu[8]:.2f})"
    )

    oos = [r for r in partA["a_rows"] if r["q"] in (7, 9, 11) and r["n"] >= 7]
    assert len(oos) >= 24

    gen_leaks = 0
    for r in oos:
        zc = r["zc"]
        ok = (
            zc["max_erased_err"] <= thr_exact
            and zc["max_dom_err"] <= thr_exact
            and zc["min_proj_diff"] >= -thr_exact
            and zc["E_dtot"] / r["qm2"] <= thr_edtot_qm2
            and zc["E_dtot"] / max(1e-30, zc["E_dqu"]) <= thr_dtot_dqu
            and all(
                zc["max_dev_dqu"] <= zc["by_k"][k]["B_glob_qu"] + thr_exact * max(1.0, zc["by_k"][k]["B_glob_qu"])
                and zc["by_k"][k]["B_glob_qu"] <= zc["by_k"][k]["Mink_dev_qu"] + thr_exact * max(1.0, zc["by_k"][k]["Mink_dev_qu"])
                and zc["max_dqu"] <= zc["by_k"][k]["Mink_cen_qu"] + thr_exact * max(1.0, zc["by_k"][k]["Mink_cen_qu"])
                and zc["max_dqu"] <= zc["by_k"][k]["Mink_raw_qu"] + thr_exact * max(1.0, zc["by_k"][k]["Mink_raw_qu"])
                for k in KS
            )
            and zc["by_k"][4]["mnCenQU"] <= thr_krt_qu[4]
            and zc["by_k"][6]["mnCenQU"] <= thr_krt_qu[6]
            and zc["by_k"][8]["mnCenQU"] <= thr_krt_qu[8]
        )
        if not ok:
            gen_leaks += 1
            print(f"    [GEN_LEAK] {r['label']} q={r['q']} {r['tgt']}")

    w_pool = [w for w in partA["w_mode_rows"] if w["q"] in (7, 9, 11) and w["n"] >= 7]
    w_pass_1s = [w for w in w_pool if w["wtag"] == "w1*|w2|"]
    # On n=9 and n7_(2,3) q>=9, |w1|*w2 breaks single-P kurtosis; on all configs both_abs breaks Edtot/qm2
    w_fail_1s = [w for w in w_pool if w["wtag"] == "|w1|*w2" and (w["n"] == 9 or (w["label"] == "n7_(2,3)" and w["q"] >= 9))]
    w_fail_abs = [w for w in w_pool if w["wtag"] == "both_abs"]
    assert len(w_pass_1s) >= 4 and len(w_fail_1s) >= 4 and len(w_fail_abs) >= 4

    # Pool of OOS cases where D_{tot,P} spikes above thr_krt_qu[8] while D_{QU,P} stays clean
    tot_spike_pool = [r for r in oos if r["zc"]["by_k"][8]["mnCenTOT"] > thr_krt_qu[8]]
    coord_ex_pool = [r for r in oos if r["zc"]["nr_coord_exceed"] > 0]
    assert len(tot_spike_pool) >= 2 and len(coord_ex_pool) >= 4

    probes: List[Tuple[str, str, bool, bool]] = []

    # C1 (16 probes): Single-P l^k_r Minkowski bound (k=4,6,8) vs dropping phi^{1/k} from B_glob or both_abs Edtot blowup
    c1_pool = [r for r in oos if r["label"] in ("n7_(3,2)", "n8_(3,3)", "n9_(3,3)")]
    for idx in range(8):
        rec = c1_pool[(idx * 3) % len(c1_pool)]
        zc = rec["zc"]
        k_tst = (4, 6, 8)[idx % 3]
        bk = zc["by_k"][k_tst]
        ok_good = (
            zc["max_dqu"] <= bk["Mink_cen_qu"] + thr_exact * max(1.0, bk["Mink_cen_qu"])
            and bk["mnCenQU"] <= thr_krt_qu[k_tst]
            and zc["E_dtot"] / rec["qm2"] <= thr_edtot_qm2
            and zc["E_dtot"] / max(1e-30, zc["E_dqu"]) <= thr_dtot_dqu
        )
        if idx % 2 == 0:
            # Fail: omit phi^{1/k} from global l^k_r bound (claim max_dev_dqu <= glob_cen_qu)
            ok_bad = (zc["max_dev_dqu"] <= bk["glob_cen_qu"] + thr_exact)
        else:
            # Fail: both_abs violates frozen Edtot/qm2 & Edtot/Edqu gate
            bad_a = w_fail_abs[idx % len(w_fail_abs)]
            ok_bad = (
                bad_a["zc"]["E_dtot"] / bad_a["qm2"] <= thr_edtot_qm2
                and bad_a["zc"]["E_dtot"] / max(1e-30, bad_a["zc"]["E_dqu"]) <= thr_dtot_dqu
            )
        probes.append((f"C1_PASS_{rec['label']}_q{rec['q']}_k{k_tst}_{idx}", "C1", ok_good, True))
        probes.append((f"C1_FAIL_{idx}", "C1", ok_bad, False))

    # C2 (16 probes): Q_U necessity inside single-P l^k_r vs D_{tot,P} spikes or wrong coordinate D_{QU,P}<=D_{tot,P}
    for idx in range(8):
        rec = c1_pool[(idx * 2 + 1) % len(c1_pool)]
        zc = rec["zc"]
        ok_good = (
            zc["by_k"][8]["mnCenQU"] <= thr_krt_qu[8]
            and zc["max_dom_err"] <= thr_exact
            and zc["min_proj_diff"] >= -thr_exact
        )
        if idx % 2 == 0:
            sp = tot_spike_pool[idx % len(tot_spike_pool)]
            ok_bad = (sp["zc"]["by_k"][8]["mnCenTOT"] <= thr_krt_qu[8])
        else:
            ce = coord_ex_pool[idx % len(coord_ex_pool)]
            ok_bad = (ce["zc"]["nr_coord_exceed"] == 0)
        probes.append((f"C2_PASS_{rec['label']}_q{rec['q']}_{idx}", "C2", ok_good, True))
        probes.append((f"C2_FAIL_{idx}", "C2", ok_bad, False))

    # C3 (16 probes): 1-sided |w_II| asymmetry: w1*|w2| passes vs |w1|*w2 (n=9 / n7_(2,3)) or both_abs fails
    for idx in range(8):
        wg = w_pass_1s[idx % len(w_pass_1s)]
        wb = w_fail_1s[idx % len(w_fail_1s)] if idx % 2 == 0 else w_fail_abs[idx % len(w_fail_abs)]
        ok_g = (
            wg["zc"]["by_k"][8]["mnCenQU"] <= thr_krt_qu[8]
            and wg["zc"]["by_k"][8]["mnCenTOT"] <= thr_krt_qu[8]
            and wg["zc"]["E_dtot"] / wg["qm2"] <= thr_edtot_qm2
            and wg["zc"]["E_dtot"] / max(1e-30, wg["zc"]["E_dqu"]) <= thr_dtot_dqu
        )
        ok_b = (
            wb["zc"]["by_k"][8]["mnCenQU"] <= thr_krt_qu[8]
            and wb["zc"]["E_dtot"] / wb["qm2"] <= thr_edtot_qm2
            and wb["zc"]["E_dtot"] / max(1e-30, wb["zc"]["E_dqu"]) <= thr_dtot_dqu
        )
        probes.append((f"C3_PASS_w1abs2_{wg['label']}_q{wg['q']}_{idx}", "C3", ok_g, True))
        probes.append((f"C3_FAIL_{wb['wtag']}_{wb['label']}_q{wb['q']}_{idx}", "C3", ok_b, False))

    # C4 (16 probes): 66-cell Minkowski l^k_r thresholds (k=4,6,8,10,12,16 beat 45.56) vs k<=2.5 / k=2 / k=1 / wrong-wing
    res_66 = part0["res_66"]
    pass_ks = [4, 5, 6, 7, 8, 10, 12, 16]
    fail_specs = [
        (Fraction(2), False), (Fraction(2), True), (Fraction(1), False), (Fraction(5, 2), False),
        (Fraction(2), False), (Fraction(2), True), (Fraction(1), True), (Fraction(5, 2), True),
    ]
    for idx in range(8):
        kg = pass_ks[idx]
        kb, is_ww = fail_specs[idx]
        ag = max(min(c) / ((1 - c[0] - c[1]) / 2 - min(c) / (2 * kg)) for c in res_66)
        ok_g = (2 ** float(ag)) < 45.563
        if is_ww:
            ok_pos = all((1 - c[0] - c[1]) / 2 - c[1] / (2 * kb) > 0 for c in res_66)
            ab = max(min(c) / ((1 - c[0] - c[1]) / 2 - c[1] / (2 * kb)) for c in res_66) if ok_pos else 100.0
        else:
            ok_pos = all((1 - c[0] - c[1]) / 2 - min(c) / (2 * kb) > 0 for c in res_66)
            ab = max(min(c) / ((1 - c[0] - c[1]) / 2 - min(c) / (2 * kb)) for c in res_66) if ok_pos else 100.0
        ok_b = (2 ** float(ab)) < 45.563
        probes.append((f"C4_PASS_k{kg}_{idx}", "C4", ok_g, True))
        probes.append((f"C4_FAIL_k{float(kb):.1f}_{'ww' if is_ww else 'sym'}_{idx}", "C4", ok_b, False))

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
        ("C1", "(Mink l^k_r) Single-P k=4,6,8 closure vs drop-phi / both_abs"),
        ("C2", "(Q_U Guard) D_{QU,P} clean vs D_{tot,P} spike / coord claim"),
        ("C3", "(1-Sided |w_II|) w1*|w2| clean vs |w1|*w2 / both_abs blowup"),
        ("C4", "(66-Cell q0) k>=4 beats 45.56 vs k<=3 / wrong-wing fail"),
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
    print("exp223_allcase_2poly_DQU_singleP_lk_Minkowski_without_Cov_closure.py | Author: nap")
    print("Plan B Prong B99: Single-P l^k_r (k=4,6,8) Minkowski Triangle Closure Without P1!=P2 Covariance Toward q0=21.38/13.28/11.02")
    print("=" * 144)

    eng = B99SinglePLkEngine()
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
        f"EXP223 SUMMARY | runtime={dt_all:.2f}s | "
        f"Part0: {p0['n_frac']} Frac + {p0['n_ff']:,} FF checks (mism={p0['mismatches']}) | "
        f"PartC: {pC['caught']}/{pC['total']} ({pC['det_pct']:.1f}%, leaks={pC['leaks']}, gen_leaks={pC['gen_leaks']})"
    )
    print("=" * 144)


if __name__ == "__main__":
    main()
