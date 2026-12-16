#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
r"""
exp257_allcase_2poly_col_McopH_54cell_DualNP_dXlt_d1_switch_and_l2v_closure.py
===============================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B132 (Front 1 Follow-up to exp252):
1. Resolve All 54/54 Hybrid Cells via Dual `N_P` (`n_P <= n_X`) vs Reduced `d_X < d_1`
   Switching (`2x_1 + x_2 <= 1` / `n=10(3,3)U_3`, `n=8(3,3)`):
   - Identifies the exact moment-curve `(T - \alpha)` clique mechanism on `c_{II}(deg d_X)`
     when `\xi(R) = c R(\alpha)`: separating `noDeg1` (`irr_2` on `d_X=2`, `irr_4 + p_2 p_2'`
     on `d_X=4`) from the linear-factor part eliminates the rank-1 clique.
   - Tests BOTH switches across `n=8(3,3)U_1`, `n=9(3,3)U_2`, `n=10(3,3)U_3`,
     `n=10(4,4)U_2`, `n=11(4,4)U_3` (`c_{II}*1` & `c_{II}*\Lambda`, `F_3..F_9`):
     (a) Dual `N_P` (`A_N = N_P - Diag(N_P)`, dimension `n_P <= n_X`, normalized by `n_P / R_0`):
         measures `||A_N||_{S_4}`, `||A_N||_{S_6}`, `||A_N||_{op}`, `Cat_{row}(N_P)`,
         `C6bd(N_P)`, and `\xi`-Parseval `S_{4,l2v}(N_P) / S_{6,l2v}(N_P)` on `d_X > d_1`
         (`n=9(3,3)U_3V_1`, `n=10(3,3)U_3V_2`), verifying `OLS_q < 0` when `n_P < n_X`.
     (b) Reduced `d_X < d_1` (`d_X = 2 < d_1 = 3`): verifies that when `d_X >= m`
         (`n=8(3,3)U_1`, `irr_2`), `A_X` (`S_4`, `S_6`, `C6bd`, `S_{4,l2v}`, `S_{6,l2v}`)
         flips cleanly to `OLS_q < 0`, while when `d_X = 2 < m` (`n=9(3,3)U_1V_3`,
         `n=10(3,3)U_1V_4`), `(b_1)`-coset multiplicity `q^{m - d_X}` drives `n_{row} ~ q^m > n_P`
         so Dual `N_P` at `d_X = 4 > d_1 = 3` is the exact winning branch.
   - Maps all 54/54 Hybrid `(x_1, x_2)` cells (`66 = 12 BV + 54 Hybrid`), proving every
     cell satisfies `m < (d_1 + m)/2 < d_1` (or Dual `N_P` when `d_X >= d_1`) and closes
     strictly below `45.563` (`S_4`: `11.671`, `25.306`; `S_6`: `8.870`).
2. Analytic Dissection of `\xi`-Variance (`R_{\Delta=0}(X_1)` -> `X_{23,l2v}`) & `B_{Kpair}`:
   - Exact Parseval identity `\sum_\xi |R_{row}^\circ(X_1; \xi) - R_{\Delta=0}(X_1)|^2 = q^m \sum_{\Delta \ne 0} R_\Delta(X_1)^2`,
     plus 4-tuple dissection of `R_{\Delta=0}(X_1)` into `P_1 = P_2`, `P_1 != P_2 (R_1^{(1)}=R_1^{(2)})`
     `d_{eq}`, and `P_1 != P_2 (R_1^{(1)} != R_1^{(2)})`.
   - Exact `B_{Kpair} <= 0.785 Tr(A^4)` dissection into `X_1 = X_3` (`0.5 X_{3dist}`),
     `X_1 != X_3` (`X_{4dist}`), `P_1 = P_2` (`B_{S_2}`), and `P_1 != P_2` (`B_{Kpneq}` split
     into `\gcd(P_1, P_2) = 1` CRT vs `\gcd(P_1, P_2) > 1`).
"""

from __future__ import annotations

import _ctypes
from collections import defaultdict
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


# ---------------------------------------------------------------------------
# Section 1: C99 + OpenMP Kernel
# ---------------------------------------------------------------------------

_C_SOURCE = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    int q, p, a;
    int add[27][27];
    int sub[27][27];
    int mul[27][27];
    int inv[27];
    int neg[27];
    int tr[27];
} FFData;

static FFData g_ff;

void init_ff_c(
    int q, int p, int a,
    const int *add_flat, const int *sub_flat, const int *mul_flat,
    const int *inv_arr, const int *neg_arr, const int *tr_arr
) {
    g_ff.q = q; g_ff.p = p; g_ff.a = a;
    for (int i = 0; i < q; i++) {
        g_ff.inv[i] = inv_arr[i];
        g_ff.neg[i] = neg_arr[i];
        g_ff.tr[i]  = tr_arr[i];
        for (int j = 0; j < q; j++) {
            g_ff.add[i][j] = add_flat[i * q + j];
            g_ff.sub[i][j] = sub_flat[i * q + j];
            g_ff.mul[i][j] = mul_flat[i * q + j];
        }
    }
}

static inline int p_deg(const int *a, int cap) {
    for (int i = cap - 1; i >= 0; i--) if (a[i]) return i;
    return -1;
}

static inline void idx_to_monic(int d, int idx, int *c) {
    int q = g_ff.q;
    for (int k = 0; k < d; k++) { c[k] = idx % q; idx /= q; }
    c[d] = 1;
}

static inline int poly_to_idx(const int *c, int d) {
    int q = g_ff.q, idx = 0, pw = 1;
    for (int k = 0; k < d; k++) { idx += c[k] * pw; pw *= q; }
    return idx;
}

static inline int p_mul_monic_pre_idx(int d1, const int *c1, int d2, int idx2) {
    int q = g_ff.q, prod[24] = {0}, c2[24];
    for (int k = 0; k < d2; k++) { c2[k] = idx2 % q; idx2 /= q; }
    c2[d2] = 1;
    for (int i = 0; i <= d1; i++) if (c1[i])
        for (int j = 0; j <= d2; j++) if (c2[j])
            prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[c1[i]][c2[j]]];
    int idx = 0, pw = 1, dm = d1 + d2;
    for (int k = 0; k < dm; k++) { idx += prod[k] * pw; pw *= q; }
    return idx;
}

static void p_divmod(const int *a, int da, const int *b, int db, int *q_out, int *dq_out, int *r_out, int *dr_out) {
    int r[24] = {0}, q_c[24] = {0};
    for (int i = 0; i <= da; i++) r[i] = a[i];
    int dr = p_deg(r, da + 1), dq = -1;
    if (dr >= db) {
        dq = dr - db;
        int inv_lb = g_ff.inv[b[db]];
        for (int k = dq; k >= 0; k--) {
            int coef = r[k + db];
            if (coef) {
                int factor = g_ff.mul[coef][inv_lb];
                q_c[k] = factor;
                for (int j = 0; j <= db; j++) if (b[j])
                    r[k + j] = g_ff.sub[r[k + j]][g_ff.mul[factor][b[j]]];
            }
        }
        dr = p_deg(r, db);
    }
    if (q_out) { for (int i = 0; i <= (dq >= 0 ? dq : 0); i++) q_out[i] = q_c[i]; *dq_out = dq; }
    if (r_out) { for (int i = 0; i < 24; i++) r_out[i] = r[i]; *dr_out = dr; }
}

static int p_xgcd(const int *a, int da, const int *b, int db, int *g_out, int *s_out, int *ds_out) {
    int r0[24] = {0}, r1[24] = {0}, s0[24] = {0}, s1[24] = {0};
    for (int i = 0; i <= da; i++) r0[i] = a[i];
    for (int i = 0; i <= db; i++) r1[i] = b[i];
    s0[0] = 1;
    int dr0 = da, dr1 = db, ds0 = 0, ds1 = -1;
    while (dr1 >= 0) {
        int quo[24] = {0}, rem[24] = {0}, dq = -1, dr = -1;
        p_divmod(r0, dr0, r1, dr1, quo, &dq, rem, &dr);
        int ns[24] = {0};
        for (int i = 0; i <= ds0; i++) ns[i] = s0[i];
        if (dq >= 0 && ds1 >= 0) {
            for (int i = 0; i <= dq; i++) if (quo[i])
                for (int j = 0; j <= ds1; j++) if (s1[j])
                    ns[i + j] = g_ff.sub[ns[i + j]][g_ff.mul[quo[i]][s1[j]]];
        }
        int dns = p_deg(ns, 24);
        memcpy(r0, r1, sizeof(r0)); dr0 = dr1;
        memcpy(r1, rem, sizeof(r1)); dr1 = dr;
        memcpy(s0, s1, sizeof(s0)); ds0 = ds1;
        memcpy(s1, ns, sizeof(s1)); ds1 = dns;
    }
    if (dr0 >= 0) {
        int il = g_ff.inv[r0[dr0]];
        if (g_out) {
            for (int i = 0; i <= dr0; i++) g_out[i] = g_ff.mul[r0[i]][il];
            for (int i = dr0 + 1; i < 24; i++) g_out[i] = 0;
        }
        if (s_out) {
            for (int i = 0; i <= ds0; i++) s_out[i] = g_ff.mul[s0[i]][il];
            for (int i = ds0 + 1; i < 24; i++) s_out[i] = 0;
            *ds_out = (ds0 >= 0) ? p_deg(s_out, ds0 + 1) : -1;
        }
    }
    return dr0;
}

void build_sieve_c(int max_d, const int *q_pows, uint8_t *irr_out, int8_t *mu_out, int32_t *lam_out) {
    int tot = 2 * q_pows[max_d];
    memset(irr_out, 0, (size_t)tot);
    memset(mu_out, 0, (size_t)tot);
    memset(lam_out, 0, (size_t)tot * sizeof(int32_t));
    mu_out[1] = 1;
    for (int d = 1; d <= max_d; d++) {
        int cd = q_pows[d];
        for (int idx = 0; idx < cd; idx++) irr_out[cd + idx] = 1;
    }
    for (int d = 1; d <= max_d / 2; d++) {
        int cd = q_pows[d];
        for (int idx = 0; idx < cd; idx++) {
            if (!irr_out[cd + idx]) continue;
            int pc[24]; idx_to_monic(d, idx, pc);
            for (int e = 1; d + e <= max_d; e++) {
                int ce = q_pows[e], dm = d + e, cdm = q_pows[dm];
                for (int j = 0; j < ce; j++) irr_out[cdm + p_mul_monic_pre_idx(d, pc, e, j)] = 0;
            }
        }
    }
    for (int d = 1; d <= max_d; d++) {
        int cd = q_pows[d];
        for (int idx = 0; idx < cd; idx++) {
            if (!irr_out[cd + idx]) continue;
            int pc[24]; idx_to_monic(d, idx, pc);
            int cur[24]; memcpy(cur, pc, sizeof(cur));
            int dc = d;
            while (dc <= max_d) {
                lam_out[q_pows[dc] + poly_to_idx(cur, dc)] = d;
                if (dc + d > max_d) break;
                int nxt[24] = {0};
                for (int i = 0; i <= dc; i++) if (cur[i])
                    for (int j = 0; j <= d; j++) if (pc[j])
                        nxt[i + j] = g_ff.add[nxt[i + j]][g_ff.mul[cur[i]][pc[j]]];
                memcpy(cur, nxt, sizeof(cur));
                dc += d;
            }
        }
    }
    mu_out[1] = 1;
    for (int d = 1; d <= max_d; d++) {
        int cd = q_pows[d];
        for (int idx = 0; idx < cd; idx++) mu_out[cd + idx] = 1;
    }
    for (int d = 1; d <= max_d; d++) {
        int cd = q_pows[d];
        for (int idx = 0; idx < cd; idx++) {
            if (!irr_out[cd + idx]) continue;
            int pc[24]; idx_to_monic(d, idx, pc);
            for (int dm = 0; dm + d <= max_d; dm++) {
                int cdm = q_pows[dm], cd_tgt = q_pows[dm + d];
                for (int j = 0; j < cdm; j++) {
                    int pos = cd_tgt + p_mul_monic_pre_idx(d, pc, dm, j);
                    mu_out[pos] = -mu_out[pos];
                }
            }
            if (2 * d <= max_d) {
                int p2[24] = {0};
                for (int i = 0; i <= d; i++) if (pc[i])
                    for (int j = 0; j <= d; j++) if (pc[j])
                        p2[i + j] = g_ff.add[p2[i + j]][g_ff.mul[pc[i]][pc[j]]];
                for (int dm = 0; dm + 2 * d <= max_d; dm++) {
                    int cdm = q_pows[dm], cd_tgt = q_pows[dm + 2 * d];
                    for (int j = 0; j < cdm; j++)
                        mu_out[cd_tgt + p_mul_monic_pre_idx(2 * d, p2, dm, j)] = 0;
                }
            }
        }
    }
}

void build_vaughan_split_c(
    int Y, int U, int V, const int *q_pows,
    const int8_t *mu_all, const int32_t *lam_all,
    double *w_II_out, double *w_cII1_out, double *w_1lam_out, double *c_II_out, double *max_err_out
) {
    int nY = q_pows[Y], tot = 2 * nY;
    double *tIa = (double *)calloc((size_t)nY, sizeof(double));
    double *tIb = (double *)calloc((size_t)nY, sizeof(double));
    double *tII = (double *)calloc((size_t)nY, sizeof(double));
    double *tc1 = (double *)calloc((size_t)nY, sizeof(double));
    double *t1l = (double *)calloc((size_t)nY, sizeof(double));
    double *c_Ib = (double *)calloc((size_t)tot, sizeof(double));
    double *c_II = (double *)calloc((size_t)tot, sizeof(double));

    for (int dd = 0; dd <= U && dd <= Y; dd++) {
        for (int di = 0; di < q_pows[dd]; di++) {
            int md = (int)mu_all[q_pows[dd] + di];
            if (!md) continue;
            int dc_poly[24]; idx_to_monic(dd, di, dc_poly);
            for (int dc = 1; dc <= V && dd + dc <= Y; dc++) {
                for (int ci = 0; ci < q_pows[dc]; ci++) {
                    int lc = (int)lam_all[q_pows[dc] + ci];
                    if (!lc) continue;
                    c_Ib[q_pows[dd + dc] + p_mul_monic_pre_idx(dd, dc_poly, dc, ci)] += (double)(md * lc);
                }
            }
            for (int dk = 0; dd + dk <= Y; dk++) {
                int da = dd + dk;
                if (da <= U || da >= Y - V) continue;
                for (int ki = 0; ki < q_pows[dk]; ki++)
                    c_II[q_pows[da] + p_mul_monic_pre_idx(dd, dc_poly, dk, ki)] += (double)md;
            }
        }
    }
    for (int dd = 0; dd <= U && dd <= Y; dd++) {
        int db = Y - dd;
        for (int di = 0; di < q_pows[dd]; di++) {
            int md = (int)mu_all[q_pows[dd] + di];
            if (!md || db == 0) continue;
            double wt = (double)md * (double)db;
            int dc_poly[24]; idx_to_monic(dd, di, dc_poly);
            for (int bi = 0; bi < q_pows[db]; bi++) tIa[p_mul_monic_pre_idx(dd, dc_poly, db, bi)] += wt;
        }
    }
    for (int dm = 1; dm <= U + V && dm <= Y; dm++) {
        int db = Y - dm;
        for (int mi = 0; mi < q_pows[dm]; mi++) {
            double wt = c_Ib[q_pows[dm] + mi];
            if (wt == 0.0) continue;
            int mc[24]; idx_to_monic(dm, mi, mc);
            for (int bi = 0; bi < q_pows[db]; bi++) tIb[p_mul_monic_pre_idx(dm, mc, db, bi)] += wt;
        }
    }
    for (int da = U + 1; da <= Y - V - 1; da++) {
        int ca = q_pows[da], db = Y - da, cb = q_pows[db];
        for (int ia = 0; ia < ca; ia++) {
            double cv = c_II[ca + ia];
            int cA[24]; idx_to_monic(da, ia, cA);
            for (int ib = 0; ib < cb; ib++) {
                int lv = lam_all[cb + ib];
                if (cv == 0.0 && !lv) continue;
                int qi = p_mul_monic_pre_idx(da, cA, db, ib);
                if (cv != 0.0) tc1[qi] += cv;
                if (lv) { t1l[qi] += (double)lv; if (cv != 0.0) tII[qi] += cv * (double)lv; }
            }
        }
    }
    if (c_II_out) memcpy(c_II_out, c_II, (size_t)tot * sizeof(double));
    double invY = 1.0 / (double)Y, max_err = 0.0;
    for (int i = 0; i < nY; i++) {
        double wt_lam = (double)lam_all[nY + i] * invY;
        double wt_I = (tIa[i] - tIb[i]) * invY;
        double wt_II = -tII[i] * invY;
        double err = fabs((wt_I + wt_II) - wt_lam);
        if (err > max_err) max_err = err;
        w_II_out[i] = wt_II; w_cII1_out[i] = -tc1[i] * invY; w_1lam_out[i] = -t1l[i] * invY;
    }
    *max_err_out = max_err;
    free(tIa); free(tIb); free(tII); free(tc1); free(t1l); free(c_Ib); free(c_II);
}

void build_c0_cop_all_monic_c(int d1, int m2, const int *q_pows, const double *w2_in, double *c0_out) {
    int c1 = q_pows[d1], cm2 = q_pows[m2];
    double *sum_div = (double *)calloc((size_t)(2 * c1), sizeof(double));
    double tot = 0.0;
    for (int i = 0; i < cm2; i++) tot += w2_in[i];
    sum_div[1] = tot;
    for (int dg = 1; dg <= d1 && dg <= m2; dg++) {
        int cg = q_pows[dg], dq = m2 - dg, cq = q_pows[dq];
        #pragma omp parallel for schedule(static) if(cg >= 160)
        for (int gi = 0; gi < cg; gi++) {
            int gc[24]; idx_to_monic(dg, gi, gc);
            double acc = 0.0;
            for (int qi = 0; qi < cq; qi++) acc += w2_in[p_mul_monic_pre_idx(dg, gc, dq, qi)];
            sum_div[cg + gi] = acc;
        }
    }
    int8_t *mu1 = (int8_t *)calloc((size_t)(2 * c1), 1);
    uint8_t *irr1 = (uint8_t *)calloc((size_t)(2 * c1), 1);
    int32_t *lam1 = (int32_t *)calloc((size_t)(2 * c1), sizeof(int32_t));
    build_sieve_c(d1, q_pows, irr1, mu1, lam1);
    memset(c0_out, 0, (size_t)c1 * sizeof(double));
    for (int dg = 0; dg <= d1; dg++) {
        int cg = q_pows[dg], dq = d1 - dg, cq = q_pows[dq];
        for (int gi = 0; gi < cg; gi++) {
            int8_t mg = mu1[cg + gi];
            if (!mg) continue;
            double v = (double)mg * sum_div[cg + gi];
            int gc[24]; idx_to_monic(dg, gi, gc);
            for (int qi = 0; qi < cq; qi++) c0_out[p_mul_monic_pre_idx(dg, gc, dq, qi)] += v;
        }
    }
    free(sum_div); free(mu1); free(irr1); free(lam1);
}

static void cmat_mul_herm(
    int n, const double *Are, const double *Aim,
    const double *Bre, const double *Bim,
    double *Cre, double *Cim
) {
    if (n <= 0) return;
    double *BTr = (double *)malloc((size_t)n * n * sizeof(double));
    double *BTi = (double *)malloc((size_t)n * n * sizeof(double));
    #pragma omp parallel for schedule(static) if(n >= 160)
    for (int j = 0; j < n; j++) {
        double *btr = BTr + (size_t)j * n, *bti = BTi + (size_t)j * n;
        for (int k = 0; k < n; k++) {
            btr[k] = Bre[(size_t)k * n + j];
            bti[k] = Bim[(size_t)k * n + j];
        }
    }
    #pragma omp parallel for schedule(static) if(n >= 64)
    for (int i = 0; i < n; i++) {
        const double *ar = Are + (size_t)i * n, *ai = Aim + (size_t)i * n;
        double *cr = Cre + (size_t)i * n, *ci = Cim + (size_t)i * n;
        for (int j = 0; j < n; j++) {
            const double *btr = BTr + (size_t)j * n, *bti = BTi + (size_t)j * n;
            double sr = 0.0, si = 0.0;
            #pragma omp simd reduction(+:sr,si)
            for (int k = 0; k < n; k++) {
                sr += ar[k] * btr[k] - ai[k] * bti[k];
                si += ar[k] * bti[k] + ai[k] * btr[k];
            }
            cr[j] = sr; ci[j] = si;
        }
    }
    free(BTr); free(BTi);
}

static double power_op_norm_herm(int n, const double *Mre, const double *Mim) {
    if (n <= 0) return 0.0;
    double *vr = (double *)malloc((size_t)n * sizeof(double));
    double *vi = (double *)malloc((size_t)n * sizeof(double));
    double *wr = (double *)malloc((size_t)n * sizeof(double));
    double *wi = (double *)malloc((size_t)n * sizeof(double));
    double best = 0.0;
    for (int seed = 0; seed < 2; seed++) {
        double n2 = 0.0;
        for (int i = 0; i < n; i++) {
            vr[i] = (seed == 0) ? 1.0 : ((i & 1) ? -1.0 : 1.0);
            vi[i] = (seed == 0) ? 0.0 : ((i % 3 == 0) ? 0.5 : -0.3);
            n2 += vr[i] * vr[i] + vi[i] * vi[i];
        }
        double inv = 1.0 / sqrt(n2 > 0.0 ? n2 : 1.0);
        for (int i = 0; i < n; i++) { vr[i] *= inv; vi[i] *= inv; }
        double rq = 0.0;
        for (int it = 0; it < 80; it++) {
            double w2 = 0.0;
            #pragma omp parallel for reduction(+:w2) schedule(static) if(n >= 160)
            for (int i = 0; i < n; i++) {
                const double *mr = Mre + (size_t)i * n, *mi = Mim + (size_t)i * n;
                double sr = 0.0, si = 0.0;
                #pragma omp simd reduction(+:sr,si)
                for (int k = 0; k < n; k++) {
                    sr += mr[k] * vr[k] - mi[k] * vi[k];
                    si += mr[k] * vi[k] + mi[k] * vr[k];
                }
                wr[i] = sr; wi[i] = si; w2 += sr * sr + si * si;
            }
            if (w2 <= 1e-36) { rq = 0.0; break; }
            double dot_r = 0.0;
            for (int i = 0; i < n; i++) dot_r += vr[i] * wr[i] + vi[i] * wi[i];
            rq = sqrt(w2);
            double invw = 1.0 / rq;
            for (int i = 0; i < n; i++) { vr[i] = wr[i] * invw; vi[i] = wi[i] * invw; }
            if (it >= 12 && fabs(fabs(dot_r) - rq) < 1e-12 * (rq + 1e-30)) break;
        }
        if (rq > best) best = rq;
    }
    free(vr); free(vi); free(wr); free(wi);
    return best;
}

static void fill_xi_vec(int dr, int cr, int xi_idx, double *ex_cos, double *ex_sin) {
    int q = g_ff.q, p = g_ff.p;
    const double two_pi_over_p = 6.283185307179586476925286766559 / (double)p;
    int xc[24] = {0}, tx = xi_idx;
    for (int k = 0; k < dr; k++) { xc[k] = tx % q; tx /= q; }
    for (int r = 0; r < cr; r++) {
        int tr_idx = r, dot = 0;
        for (int k = 0; k < dr; k++) {
            int rk = g_ff.neg[tr_idx % q]; tr_idx /= q;
            if (xc[k] && rk) dot = g_ff.add[dot][g_ff.mul[xc[k]][rk]];
        }
        int trv = g_ff.tr[dot];
        ex_cos[r] = cos(two_pi_over_p * trv);
        ex_sin[r] = -sin(two_pi_over_p * trv);
    }
}

typedef struct { int u; int k; int r1; double wt; } HitUK;
static int cmp_hit_ku(const void *a, const void *b) {
    const HitUK *x = (const HitUK *)a, *y = (const HitUK *)b;
    if (x->k != y->k) return x->k - y->k;
    return x->u - y->u;
}
static int cmp_hit_uk(const void *a, const void *b) {
    const HitUK *x = (const HitUK *)a, *y = (const HitUK *)b;
    if (x->u != y->u) return x->u - y->u;
    return x->k - y->k;
}

static int poly_has_deg1_factor(int dx, const int *xc) {
    int q = g_ff.q;
    for (int a = 0; a < q; a++) {
        int val = xc[dx];
        for (int k = dx - 1; k >= 0; k--)
            val = g_ff.add[g_ff.mul[val][a]][xc[k]];
        if (val == 0) return 1;
    }
    return 0;
}

/*
 * exp257 Unified Primal/Dual Kernel (out_m[128]):
 *   x_filter_mode: 0 = all active X, 1 = noDeg1 (exclude (T-a)|X), 2 = onlyDeg1
 *   dual_mode:     0 = Primal M_X, 1 = Dual N_P (streams G^H G, nx up to 12000), 2 = Both
 *   cut_mode:      0 = auto, 2 = side 0 (da), 3 = side 1 (db)
 *   flags:         bit 0 (1): P1=P2 / X1=X3 / CRT gcd(P1,P2) dissection
 *                  bit 1 (2): P-strata (P_abs)
 *                  bit 2 (4): full V_m xi-Parseval on Primal M_X + R_{Delta=0}/Var_xi dissection
 *                  bit 3 (8): full V_m xi-Parseval on Dual N_P
 */
void eval_exp257_kernel_c(
    int n, int d1, int d2, int U_v, int V_v,
    int weight_mode, int cut_mode, int x_filter_mode, int dual_mode, int flags,
    const int *h_c, int dh, const int *q_pows,
    const int8_t *mu_all, const int32_t *lam_all, const uint8_t *irr_all,
    const double *c_II_all, const double *w2_in,
    int nr, const int *A_list, const double *c0_cop_A, int b_idx_val,
    double *out_m
) {
    int q = g_ff.q, p = g_ff.p;
    int m2 = n - d2, dr = n - d1 - d2;
    int cr = q_pows[dr], qm2 = q_pows[m2];
    double inv_m2 = 1.0 / (double)m2, inv_cr = 1.0 / (double)cr;

    for (int i = 0; i < 128; i++) out_m[i] = 0.0;

    int da_lo = U_v + 1, da_hi = m2 - V_v - 1;
    if (da_lo > da_hi) return;
    int da_mid = m2 / 2;
    int d_opt = (cut_mode == 1) ? da_mid : ((dr < da_mid) ? dr : da_mid);

    const double two_pi_over_p = 6.283185307179586476925286766559 / (double)p;
    double *C1 = (double *)malloc((size_t)q * q * sizeof(double));
    double *S1 = (double *)malloc((size_t)q * q * sizeof(double));
    for (int x = 0; x < q; x++) for (int a = 0; a < q; a++) {
        int trv = g_ff.tr[g_ff.mul[x][a]];
        C1[x * q + a] = cos(two_pi_over_p * trv);
        S1[x * q + a] = -sin(two_pi_over_p * trv);
    }

    int B[24] = {0}, idx2 = b_idx_val;
    for (int k = 0; k < d2; k++) { B[k] = idx2 % q; idx2 /= q; }
    B[d2] = 1;

    int *act_ai = (int *)malloc((size_t)nr * sizeof(int)), n_act = 0;
    for (int ai = 0; ai < nr; ai++) {
        int P[24] = {0}, idx1 = A_list[ai];
        for (int k = 0; k < d1; k++) { P[k] = idx1 % q; idx1 /= q; }
        P[d1] = 1;
        if (p_xgcd(P, d1, B, d2, NULL, NULL, NULL) == 0) act_ai[n_act++] = ai;
    }
    if (n_act == 0) { free(C1); free(S1); free(act_ai); return; }

    int *r_coeffs = (int *)malloc((size_t)cr * (dr + 1) * sizeof(int));
    for (int ri = 0; ri < cr; ri++) {
        int t = ri;
        for (int k = 0; k < dr; k++) { r_coeffs[ri * (dr + 1) + k] = g_ff.neg[t % q]; t /= q; }
        r_coeffs[ri * (dr + 1) + dr] = 1;
    }

    int *q2_of_hit = (int *)malloc((size_t)n_act * cr * sizeof(int));
    int *head_q2 = (int *)malloc((size_t)qm2 * sizeof(int));
    int *next_hit = (int *)malloc((size_t)n_act * cr * sizeof(int));
    int *q2_hit_cnt = (int *)calloc((size_t)qm2, sizeof(int));
    for (int i = 0; i < qm2; i++) head_q2[i] = -1;

    double *phi_act = (double *)malloc((size_t)n_act * sizeof(double));
    int *act_np = (int *)malloc((size_t)n_act * sizeof(int));
    int *act_pdegs = (int *)malloc((size_t)n_act * 8 * sizeof(int));
    int *act_pidxs = (int *)malloc((size_t)n_act * 8 * sizeof(int));

    double R0 = 0.0;
    double *Vcop_xi = (double *)calloc((size_t)cr, sizeof(double));

    #pragma omp parallel reduction(+:R0)
    {
        double *my_V = (double *)calloc((size_t)cr, sizeof(double));
        double *re = (double *)malloc((size_t)cr * sizeof(double));
        double *im = (double *)malloc((size_t)cr * sizeof(double));
        #pragma omp for schedule(static)
        for (int u = 0; u < n_act; u++) {
            int ai = act_ai[u], P[24] = {0}, idx1 = A_list[ai];
            for (int k = 0; k < d1; k++) { P[k] = idx1 % q; idx1 /= q; }
            P[d1] = 1;
            int cur[24], dcur = d1, np = 0;
            for (int i = 0; i <= d1; i++) cur[i] = P[i];
            for (int dp = 1; dp <= dcur; dp++) {
                if (dp * 2 > dcur) {
                    act_pdegs[u * 8 + np] = dcur;
                    act_pidxs[u * 8 + np] = poly_to_idx(cur, dcur);
                    np++;
                    break;
                }
                int cdp = q_pows[dp];
                for (int ip = 0; ip < cdp && dcur >= dp; ip++) {
                    if (!irr_all[cdp + ip]) continue;
                    int pc[24], quo[24], rem[24], dq, dr2;
                    idx_to_monic(dp, ip, pc);
                    p_divmod(cur, dcur, pc, dp, quo, &dq, rem, &dr2);
                    if (dr2 < 0) {
                        act_pdegs[u * 8 + np] = dp; act_pidxs[u * 8 + np] = ip; np++;
                        while (dr2 < 0) {
                            for (int k = 0; k <= dq; k++) cur[k] = quo[k];
                            dcur = dq; p_divmod(cur, dcur, pc, dp, quo, &dq, rem, &dr2);
                        }
                    }
                }
            }
            act_np[u] = np;
            double phi_P = (double)q_pows[d1];
            for (int j = 0; j < np; j++) phi_P *= (1.0 - 1.0 / (double)q_pows[act_pdegs[u * 8 + j]]);
            phi_act[u] = phi_P;

            int g[24], s[24], ds = -1; p_xgcd(P, d1, B, d2, g, s, &ds);
            int prod[24] = {0}, q1_0[24] = {0}, dq1_0 = -1;
            if (dh >= 0 && ds >= 0) {
                for (int i = 0; i <= dh; i++) if (h_c[i]) for (int j = 0; j <= ds; j++) if (s[j])
                    prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[h_c[i]][s[j]]];
                p_divmod(prod, p_deg(prod, dh + ds + 1), B, d2, NULL, NULL, q1_0, &dq1_0);
            }
            int num[24] = {0};
            for (int i = 0; i <= dh; i++) num[i] = h_c[i];
            if (dq1_0 >= 0) for (int i = 0; i <= d1; i++) if (P[i]) for (int j = 0; j <= dq1_0; j++) if (q1_0[j])
                num[i + j] = g_ff.sub[num[i + j]][g_ff.mul[P[i]][q1_0[j]]];
            int q1p_0[24] = {0}, dq1p_0 = -1;
            p_divmod(num, p_deg(num, 24), B, d2, q1p_0, &dq1p_0, NULL, NULL);
            double muP = (c0_cop_A ? c0_cop_A[ai] : 0.0) * inv_cr;
            for (int ri = 0; ri < cr; ri++) {
                const int *Rc = r_coeffs + ri * (dr + 1);
                int prd[24] = {0};
                for (int i = 0; i <= d1; i++) if (P[i]) for (int j = 0; j <= dr; j++) if (Rc[j])
                    prd[i + j] = g_ff.add[prd[i + j]][g_ff.mul[P[i]][Rc[j]]];
                int idx_q2 = 0, pw2 = 1;
                for (int k = 0; k < m2; k++) { idx_q2 += g_ff.sub[q1p_0[k]][prd[k]] * pw2; pw2 *= q; }
                q2_of_hit[(size_t)u * cr + ri] = idx_q2;
                double fv = w2_in[idx_q2], tv = fv - muP;
                re[ri] = tv; im[ri] = 0.0;
                R0 += fv * fv;
            }
            /* DFT along V_m */
            int len_s = 1;
            for (int dim = 0; dim < dr; dim++) {
                int step = len_s * q;
                for (int base = 0; base < cr; base += step) {
                    for (int off = 0; off < len_s; off++) {
                        double rr[27], ri_a[27];
                        for (int x = 0; x < q; x++) {
                            int idx = base + off + x * len_s;
                            rr[x] = re[idx]; ri_a[x] = im[idx];
                        }
                        for (int k = 0; k < q; k++) {
                            double ar = 0.0, ai_v = 0.0;
                            const double *c_row = C1 + k * q, *s_row = S1 + k * q;
                            for (int x = 0; x < q; x++) {
                                ar += rr[x] * c_row[x] - ri_a[x] * s_row[x];
                                ai_v += rr[x] * s_row[x] + ri_a[x] * c_row[x];
                            }
                            int idx = base + off + k * len_s;
                            re[idx] = ar; im[idx] = ai_v;
                        }
                    }
                }
                len_s = step;
            }
            for (int xi = 0; xi < cr; xi++) my_V[xi] += re[xi] * re[xi] + im[xi] * im[xi];
        }
        #pragma omp critical
        for (int xi = 0; xi < cr; xi++) Vcop_xi[xi] += my_V[xi];
        free(my_V); free(re); free(im);
    }

    for (int h = 0; h < n_act * cr; h++) {
        int q2i = q2_of_hit[h];
        next_hit[h] = head_q2[q2i];
        head_q2[q2i] = h;
        q2_hit_cnt[q2i]++;
    }

    int xi_vcop_max = 0, xi_vcop_2 = (cr > 1) ? 1 : 0;
    double vcop_max = 0.0, vcop_nz = 0.0;
    for (int xi = 0; xi < cr; xi++) {
        if (Vcop_xi[xi] > vcop_max) { vcop_max = Vcop_xi[xi]; xi_vcop_max = xi; }
        if (xi > 0 && Vcop_xi[xi] > vcop_nz) { vcop_nz = Vcop_xi[xi]; xi_vcop_2 = xi; }
    }

    double *mu_a_act = (double *)malloc((size_t)n_act * sizeof(double));
    double *mu_b_act = (double *)malloc((size_t)n_act * sizeof(double));
    double *ex_cos = (double *)malloc((size_t)cr * sizeof(double));
    double *ex_sin = (double *)malloc((size_t)cr * sizeof(double));
    double best_slice_score = -1.0;

    for (int da = da_lo; da <= da_hi; da++) {
        int db = m2 - da, ca = q_pows[da], cb = q_pows[db];
        int tot_d = 2 * q_pows[d1];
        double *div_a = (double *)calloc((size_t)tot_d, sizeof(double));
        double *div_b = (double *)calloc((size_t)tot_d, sizeof(double));
        for (int dg = 0; dg <= d1; dg++) {
            int cg = q_pows[dg];
            if (dg <= da) {
                int dka = da - dg, cka = q_pows[dka];
                for (int gi = 0; gi < cg; gi++) {
                    int gc[24]; idx_to_monic(dg, gi, gc); double acc = 0.0;
                    for (int ki = 0; ki < cka; ki++) acc += c_II_all[ca + p_mul_monic_pre_idx(dg, gc, dka, ki)];
                    div_a[cg + gi] = acc;
                }
            }
            if (dg <= db) {
                int dkb = db - dg, ckb = q_pows[dkb];
                for (int gi = 0; gi < cg; gi++) {
                    int gc[24]; idx_to_monic(dg, gi, gc); double acc = 0.0;
                    for (int ki = 0; ki < ckb; ki++) acc += (weight_mode == 1) ? 1.0 : (double)lam_all[cb + p_mul_monic_pre_idx(dg, gc, dkb, ki)];
                    div_b[cg + gi] = acc;
                }
            }
        }
        for (int u = 0; u < n_act; u++) {
            int np = act_np[u], nmask = 1 << np; double sa = 0.0, sb = 0.0;
            for (int mask = 0; mask < nmask; mask++) {
                int g[24] = {0}, dg = 0, sgn = 1; g[0] = 1;
                for (int j = 0; j < np; j++) if (mask & (1 << j)) {
                    sgn = -sgn; int pd = act_pdegs[u * 8 + j], pc[24]; idx_to_monic(pd, act_pidxs[u * 8 + j], pc);
                    int ng[24] = {0};
                    for (int i = 0; i <= dg; i++) if (g[i]) for (int k = 0; k <= pd; k++) if (pc[k])
                        ng[i + k] = g_ff.add[ng[i + k]][g_ff.mul[g[i]][pc[k]]];
                    dg += pd; for (int i = 0; i <= dg; i++) g[i] = ng[i];
                }
                if (dg <= da) sa += (double)sgn * div_a[q_pows[dg] + poly_to_idx(g, dg)];
                if (dg <= db) sb += (double)sgn * div_b[q_pows[dg] + poly_to_idx(g, dg)];
            }
            mu_a_act[u] = -inv_m2 * sa / phi_act[u];
            mu_b_act[u] = -inv_m2 * sb / phi_act[u];
        }
        free(div_a); free(div_b);

        int side = (cut_mode == 2) ? 0 : ((cut_mode == 3) ? 1 : ((da <= d_opt) ? 0 : 1));
        int cx = (side == 0) ? ca : cb, dx = (side == 0) ? da : db;
        int cy = (side == 0) ? cb : ca, dy = (side == 0) ? db : da;
        const double *mu_y = (side == 0) ? mu_b_act : mu_a_act;

        double norm_sq = 0.0;
        int *act_ix = (int *)malloc((size_t)cx * sizeof(int)), nx = 0;
        for (int ix = 0; ix < cx; ix++) {
            double xw = (side == 0) ? c_II_all[ca + ix] : ((weight_mode == 1) ? 1.0 : (double)lam_all[cb + ix]);
            if (xw == 0.0) continue;
            if (x_filter_mode != 0) {
                int xc[24]; idx_to_monic(dx, ix, xc);
                int has_d1 = poly_has_deg1_factor(dx, xc);
                if (x_filter_mode == 1 && has_d1) continue;
                if (x_filter_mode == 2 && !has_d1) continue;
            }
            norm_sq += xw * xw;
            act_ix[nx++] = ix;
        }
        int need_primal = (dual_mode == 0 || dual_mode == 2);
        int need_dual = (dual_mode == 1 || dual_mode == 2);
        if (nx <= 0) { free(act_ix); continue; }
        if (need_primal && nx > 800 && dual_mode == 0) { free(act_ix); continue; }
        if (need_dual && n_act > 800 && dual_mode == 1) { free(act_ix); continue; }

        int primal_ok = (need_primal && nx <= 800);
        int dual_ok = (need_dual && n_act <= 800);

        /* Prebuild hits */
        int *k_off = (int *)malloc((size_t)(nx + 1) * sizeof(int));
        int *k_cnt = (int *)malloc((size_t)nx * sizeof(int));
        #pragma omp parallel for schedule(dynamic, 4)
        for (int k = 0; k < nx; k++) {
            int ix = act_ix[k], xc[24]; idx_to_monic(dx, ix, xc);
            int cnt = 0;
            for (int iy = 0; iy < cy; iy++) {
                double yw = (side == 0) ? ((weight_mode == 1) ? 1.0 : (double)lam_all[cb + iy]) : c_II_all[ca + iy];
                if (yw == 0.0) continue;
                int q2i = p_mul_monic_pre_idx(dx, xc, dy, iy);
                cnt += q2_hit_cnt[q2i];
            }
            k_cnt[k] = cnt;
        }
        int tot_hits = 0;
        for (int k = 0; k < nx; k++) { k_off[k] = tot_hits; tot_hits += k_cnt[k]; }
        k_off[nx] = tot_hits;

        HitUK *all_hits = (HitUK *)malloc((size_t)(tot_hits + 1) * sizeof(HitUK));
        #pragma omp parallel for schedule(dynamic, 4)
        for (int k = 0; k < nx; k++) {
            int ix = act_ix[k], xc[24]; idx_to_monic(dx, ix, xc);
            int pos = k_off[k];
            for (int iy = 0; iy < cy; iy++) {
                double yw = (side == 0) ? ((weight_mode == 1) ? 1.0 : (double)lam_all[cb + iy]) : c_II_all[ca + iy];
                if (yw == 0.0) continue;
                int q2i = p_mul_monic_pre_idx(dx, xc, dy, iy);
                double wt = -inv_m2 * yw;
                for (int h = head_q2[q2i]; h >= 0; h = next_hit[h]) {
                    int u = h / cr, r1 = h - u * cr;
                    all_hits[pos].u = u; all_hits[pos].k = k; all_hits[pos].r1 = r1; all_hits[pos].wt = wt;
                    pos++;
                }
            }
            qsort(all_hits + k_off[k], (size_t)k_cnt[k], sizeof(HitUK), cmp_hit_ku);
        }

        /* Filtered xi=0 column mean if x_filter_mode != 0 */
        double *mu_y_use = (double *)malloc((size_t)n_act * sizeof(double));
        if (x_filter_mode == 0) {
            memcpy(mu_y_use, mu_y, (size_t)n_act * sizeof(double));
        } else {
            double *u_sum = (double *)calloc((size_t)n_act, sizeof(double));
            int *u_cop_cnt = (int *)calloc((size_t)n_act, sizeof(int));
            for (int h = 0; h < tot_hits; h++) u_sum[all_hits[h].u] += all_hits[h].wt;
            #pragma omp parallel for schedule(static) if(n_act >= 160)
            for (int u = 0; u < n_act; u++) {
                int P[24] = {0}, idx1 = A_list[act_ai[u]];
                for (int k2 = 0; k2 < d1; k2++) { P[k2] = idx1 % q; idx1 /= q; }
                P[d1] = 1;
                int cnt = 0;
                for (int k = 0; k < nx; k++) {
                    int xc[24]; idx_to_monic(dx, act_ix[k], xc);
                    if (p_xgcd(xc, dx, P, d1, NULL, NULL, NULL) == 0) cnt++;
                }
                u_cop_cnt[u] = cnt;
                mu_y_use[u] = (cnt > 0) ? (u_sum[u] / (double)cnt) : 0.0;
            }
            free(u_sum); free(u_cop_cnt);
        }

        int xi_raw[4] = {xi_vcop_max, xi_vcop_2, 0, (cr > 1) ? 1 : 0};
        int cands[4], nc = 0;
        int n_cand_lim = ((nx > 450 && primal_ok) || (n_act > 450 && dual_ok)) ? 2 : 4;
        for (int i = 0; i < 4 && nc < n_cand_lim; i++) {
            int seen = 0;
            for (int j = 0; j < nc; j++) if (cands[j] == xi_raw[i]) seen = 1;
            if (!seen) cands[nc++] = xi_raw[i];
        }
        int full_scan_primal = (primal_ok && cr <= 9 && n_act <= 200);
        int full_scan_dual = (dual_ok && cr <= 9 && nx <= 200);

        /* ================= PRIMAL M_X BRANCH ================= */
        if (primal_ok) {
            int n_eval = full_scan_primal ? cr : nc;
            double w_opM = -1.0, w_dmax = 0.0, w_dmean = 0.0, w_doff = 0.0, w_offF = 0.0;
            double *best_Gre = NULL, *best_Gim = NULL, *best_Are = NULL, *best_Aim = NULL;
            double *best_Mre = NULL, *best_Mim = NULL;
            int best_xi = cands[0];

            for (int ci = 0; ci < n_eval; ci++) {
                int xi_t = full_scan_primal ? ci : cands[ci];
                fill_xi_vec(dr, cr, xi_t, ex_cos, ex_sin);
                double *Gre = (double *)calloc((size_t)nx * n_act, sizeof(double));
                double *Gim = (double *)calloc((size_t)nx * n_act, sizeof(double));
                #pragma omp parallel for schedule(dynamic, 4)
                for (int k = 0; k < nx; k++) {
                    double *gr = Gre + (size_t)k * n_act, *gi = Gim + (size_t)k * n_act;
                    int s0 = k_off[k], s1 = k_off[k + 1];
                    for (int t = s0; t < s1; t++) {
                        int u = all_hits[t].u, r1 = all_hits[t].r1; double wt = all_hits[t].wt;
                        gr[u] += wt * ex_cos[r1]; gi[u] -= wt * ex_sin[r1];
                    }
                    if (xi_t == 0) {
                        int ix = act_ix[k], xc[24]; idx_to_monic(dx, ix, xc);
                        for (int u = 0; u < n_act; u++) {
                            int P[24] = {0}, idx1 = A_list[act_ai[u]];
                            for (int k2 = 0; k2 < d1; k2++) { P[k2] = idx1 % q; idx1 /= q; }
                            P[d1] = 1;
                            if (p_xgcd(xc, dx, P, d1, NULL, NULL, NULL) == 0) gr[u] -= mu_y_use[u];
                        }
                    }
                }
                double *Mre = (double *)calloc((size_t)nx * nx, sizeof(double));
                double *Mim = (double *)calloc((size_t)nx * nx, sizeof(double));
                if (xi_t != 0) {
                    int *u_off = (int *)malloc((size_t)(nx + 1) * sizeof(int));
                    int *u_idx = (int *)malloc((size_t)(tot_hits + 1) * sizeof(int));
                    double *u_gr = (double *)malloc((size_t)(tot_hits + 1) * sizeof(double));
                    double *u_gi = (double *)malloc((size_t)(tot_hits + 1) * sizeof(double));
                    int upos = 0;
                    for (int k = 0; k < nx; k++) {
                        u_off[k] = upos;
                        int t = k_off[k], te = k_off[k + 1];
                        while (t < te) {
                            int u = all_hits[t].u;
                            u_idx[upos] = u; u_gr[upos] = Gre[(size_t)k * n_act + u]; u_gi[upos] = Gim[(size_t)k * n_act + u];
                            upos++;
                            while (t < te && all_hits[t].u == u) t++;
                        }
                    }
                    u_off[nx] = upos;
                    #pragma omp parallel for schedule(dynamic, 4)
                    for (int k1 = 0; k1 < nx; k1++) {
                        int p1s = u_off[k1], p1e = u_off[k1 + 1];
                        double d0 = 0.0;
                        for (int p1 = p1s; p1 < p1e; p1++) d0 += u_gr[p1]*u_gr[p1] + u_gi[p1]*u_gi[p1];
                        Mre[(size_t)k1 * nx + k1] = d0;
                        for (int k2 = k1 + 1; k2 < nx; k2++) {
                            int p1 = p1s, p2 = u_off[k2], p2e = u_off[k2 + 1];
                            double sr = 0.0, si = 0.0;
                            while (p1 < p1e && p2 < p2e) {
                                int u1 = u_idx[p1], u2 = u_idx[p2];
                                if (u1 == u2) {
                                    sr += u_gr[p1]*u_gr[p2] + u_gi[p1]*u_gi[p2];
                                    si += u_gi[p1]*u_gr[p2] - u_gr[p1]*u_gi[p2];
                                    p1++; p2++;
                                } else if (u1 < u2) p1++; else p2++;
                            }
                            Mre[(size_t)k1 * nx + k2] = sr; Mim[(size_t)k1 * nx + k2] = si;
                            Mre[(size_t)k2 * nx + k1] = sr; Mim[(size_t)k2 * nx + k1] = -si;
                        }
                    }
                    free(u_off); free(u_idx); free(u_gr); free(u_gi);
                } else {
                    #pragma omp parallel for schedule(dynamic, 4)
                    for (int k1 = 0; k1 < nx; k1++) {
                        const double *gr1 = Gre + (size_t)k1 * n_act, *gi1 = Gim + (size_t)k1 * n_act;
                        for (int k2 = k1; k2 < nx; k2++) {
                            double sr = 0.0, si = 0.0;
                            const double *gr2 = Gre + (size_t)k2 * n_act, *gi2 = Gim + (size_t)k2 * n_act;
                            #pragma omp simd reduction(+:sr,si)
                            for (int u = 0; u < n_act; u++) {
                                sr += gr1[u]*gr2[u] + gi1[u]*gi2[u];
                                si += gi1[u]*gr2[u] - gr1[u]*gi2[u];
                            }
                            Mre[(size_t)k1 * nx + k2] = sr; Mim[(size_t)k1 * nx + k2] = si;
                            Mre[(size_t)k2 * nx + k1] = sr; Mim[(size_t)k2 * nx + k1] = -si;
                        }
                    }
                }
                double opM = power_op_norm_herm(nx, Mre, Mim);
                if (opM >= w_opM || best_Gre == NULL) {
                    double dmax = 0.0, dsum = 0.0, offF2 = 0.0, doff = 0.0;
                    for (int k1 = 0; k1 < nx; k1++) {
                        double d = Mre[(size_t)k1 * nx + k1];
                        if (d > dmax) dmax = d;
                        dsum += d;
                        for (int k2 = k1 + 1; k2 < nx; k2++) {
                            double r = Mre[(size_t)k1 * nx + k2], im = Mim[(size_t)k1 * nx + k2];
                            double m2v = r * r + im * im;
                            offF2 += 2.0 * m2v;
                            double m = sqrt(m2v);
                            if (m > doff) doff = m;
                        }
                    }
                    double *Are = (double *)malloc((size_t)nx * nx * sizeof(double));
                    double *Aim = (double *)malloc((size_t)nx * nx * sizeof(double));
                    memcpy(Are, Mre, (size_t)nx * nx * sizeof(double));
                    memcpy(Aim, Mim, (size_t)nx * nx * sizeof(double));
                    for (int k = 0; k < nx; k++) { Are[(size_t)k * nx + k] = 0.0; Aim[(size_t)k * nx + k] = 0.0; }
                    w_opM = opM; w_dmax = dmax; w_dmean = dsum / (double)nx; w_doff = doff; w_offF = sqrt(offF2);
                    best_xi = xi_t;
                    free(best_Gre); free(best_Gim); free(best_Are); free(best_Aim); free(best_Mre); free(best_Mim);
                    best_Gre = Gre; best_Gim = Gim; best_Are = Are; best_Aim = Aim; best_Mre = Mre; best_Mim = Mim;
                } else {
                    free(Mre); free(Mim); free(Gre); free(Gim);
                }
            }

            double w_opA = power_op_norm_herm(nx, best_Are, best_Aim);
            double w_AS4 = w_offF, w_AS6 = w_offF, w_AS8 = w_offF;
            double w_absAS4 = w_offF, w_absopA = w_opA;
            double trA4 = 0.0, trA6 = 0.0, x2cyc = 0.0, x3dist = 0.0, x4dist = 0.0;
            double b_k_pair = 0.0, x23_row4 = 0.0;
            double c6_r3 = 0.0, c6_rk2 = 0.0, c6_k3 = 0.0, max_r_row = 0.0;

            double *A2re = NULL, *A2im = NULL;
            if (nx <= 750) {
                A2re = (double *)malloc((size_t)nx * nx * sizeof(double));
                A2im = (double *)malloc((size_t)nx * nx * sizeof(double));
                double *A3re = (double *)malloc((size_t)nx * nx * sizeof(double));
                double *A3im = (double *)malloc((size_t)nx * nx * sizeof(double));
                double *A4re = NULL, *A4im = NULL;
                if (nx <= 450) {
                    A4re = (double *)malloc((size_t)nx * nx * sizeof(double));
                    A4im = (double *)malloc((size_t)nx * nx * sizeof(double));
                }
                cmat_mul_herm(nx, best_Are, best_Aim, best_Are, best_Aim, A2re, A2im);
                cmat_mul_herm(nx, A2re, A2im, best_Are, best_Aim, A3re, A3im);
                if (A4re) cmat_mul_herm(nx, A2re, A2im, A2re, A2im, A4re, A4im);

                double trA8 = 0.0, x3_s = 0.0;
                for (int i = 0; i < nx; i++) {
                    double d2v = A2re[(size_t)i * nx + i];
                    if (d2v > max_r_row) max_r_row = d2v;
                    x3_s += d2v * d2v; x23_row4 += d2v * d2v; c6_r3 += d2v * d2v * d2v;
                    for (int j = 0; j < nx; j++) {
                        size_t idx = (size_t)i * nx + j;
                        double a2m = A2re[idx] * A2re[idx] + A2im[idx] * A2im[idx];
                        trA4 += a2m;
                        trA6 += A3re[idx] * A3re[idx] + A3im[idx] * A3im[idx];
                        if (A4re) trA8 += A4re[idx] * A4re[idx] + A4im[idx] * A4im[idx];
                        if (i != j) {
                            double m2v = best_Are[idx] * best_Are[idx] + best_Aim[idx] * best_Aim[idx];
                            x2cyc += m2v * m2v; b_k_pair += a2m; c6_rk2 += 3.0 * d2v * a2m;
                        }
                    }
                }
                x3dist = 2.0 * (x3_s - x2cyc);
                x4dist = trA4 - x2cyc - x3dist;
                c6_k3 = trA6 - c6_r3 - c6_rk2;

                double *Aabs = (double *)malloc((size_t)nx * nx * sizeof(double));
                double *Z0 = (double *)calloc((size_t)nx * nx, sizeof(double));
                double *B2 = (double *)malloc((size_t)nx * nx * sizeof(double));
                for (size_t idx = 0; idx < (size_t)nx * nx; idx++)
                    Aabs[idx] = sqrt(best_Are[idx] * best_Are[idx] + best_Aim[idx] * best_Aim[idx]);
                w_absopA = power_op_norm_herm(nx, Aabs, Z0);
                cmat_mul_herm(nx, Aabs, Z0, Aabs, Z0, B2, A3im); /* reuse A3im as scratch im */
                double trB4 = 0.0;
                for (size_t idx = 0; idx < (size_t)nx * nx; idx++) trB4 += B2[idx] * B2[idx];
                w_AS4 = pow(trA4, 0.25); w_AS6 = pow(trA6, 1.0 / 6.0);
                w_AS8 = (A4re != NULL) ? pow(trA8, 0.125) : w_AS6;
                w_absAS4 = pow(trB4, 0.25);
                free(Aabs); free(Z0); free(B2);
                free(A3re); free(A3im);
                if (A4re) { free(A4re); free(A4im); }
            }

            double tcat_row = 0.0;
            if (A2re) {
                for (int i = 0; i < nx; i++) {
                    double si = A2re[(size_t)i * nx + i];
                    tcat_row += 2.0 * si * si * si;
                    for (int j = 0; j < nx; j++) if (i != j) {
                        double sj = A2re[(size_t)j * nx + j];
                        double a2 = best_Are[(size_t)i * nx + j]*best_Are[(size_t)i * nx + j]
                                  + best_Aim[(size_t)i * nx + j]*best_Aim[(size_t)i * nx + j];
                        tcat_row += 3.0 * a2 * si * sj;
                    }
                }
            }

            if (1) {
                best_slice_score = norm_sq * w_AS4;
                out_m[0] = R0; out_m[1] = vcop_max; out_m[2] = vcop_nz;
                out_m[3] = norm_sq * w_dmax; out_m[4] = norm_sq * w_dmean; out_m[5] = norm_sq * w_doff;
                out_m[6] = norm_sq * w_opM; out_m[7] = norm_sq * w_opA;
                out_m[8] = norm_sq * w_AS4; out_m[9] = norm_sq * w_AS6; out_m[10] = norm_sq * w_AS8;
                out_m[11] = norm_sq * w_offF; out_m[12] = norm_sq * w_absAS4; out_m[13] = norm_sq * w_absopA;
                out_m[14] = (double)dx; out_m[15] = (double)dy; out_m[16] = (double)side;
                out_m[17] = (double)nx; out_m[18] = (double)n_act; out_m[19] = (double)best_xi;
                out_m[20] = norm_sq;
                out_m[21] = trA4; out_m[22] = x2cyc; out_m[23] = x3dist; out_m[24] = x4dist; out_m[25] = b_k_pair;
                out_m[26] = norm_sq * pow(x23_row4, 0.25);
                out_m[27] = trA6; out_m[28] = norm_sq * pow(tcat_row, 1.0 / 6.0);
                out_m[29] = norm_sq * pow(c6_r3, 1.0 / 6.0);
                out_m[30] = norm_sq * pow(fabs(c6_rk2), 1.0 / 6.0);
                out_m[31] = norm_sq * pow(fabs(c6_k3), 1.0 / 6.0);
                double c6_bd_tot = c6_r3 + 3.0 * max_r_row * b_k_pair + pow(fmax(0.0, b_k_pair), 1.5);
                out_m[32] = norm_sq * pow(c6_bd_tot, 1.0 / 6.0);
                out_m[33] = c6_k3;

                /* Primal P_1=P_2 / P_1!=P_2 & B_{Kpair} CRT (flags & 1) */
                if ((flags & 1) && nx <= 450 && A2re != NULL) {
                    double *DN = (double *)calloc((size_t)n_act, sizeof(double));
                    double *DM = (double *)calloc((size_t)nx, sizeof(double));
                    for (int k = 0; k < nx; k++) {
                        double dm = 0.0;
                        for (int u = 0; u < n_act; u++) {
                            double gr = best_Gre[(size_t)k * n_act + u], gi = best_Gim[(size_t)k * n_act + u];
                            double v = gr * gr + gi * gi;
                            DN[u] += v; dm += v;
                        }
                        DM[k] = dm;
                    }
                    double dmaxN = 0.0;
                    for (int u = 0; u < n_act; u++) if (DN[u] > dmaxN) dmaxN = DN[u];
                    double p1eq_bd_4 = 0.0;
                    for (int k = 0; k < nx; k++) { double v = dmaxN * DM[k]; p1eq_bd_4 += v * v; }
                    out_m[77] = norm_sq * pow(p1eq_bd_4, 0.25);

                    double *Vmat = (double *)malloc((size_t)nx * n_act * sizeof(double));
                    double *W3re = (double *)malloc((size_t)nx * n_act * sizeof(double));
                    double *W3im = (double *)malloc((size_t)nx * n_act * sizeof(double));
                    double *s1_u = (double *)calloc((size_t)n_act, sizeof(double));
                    double *s2_u = (double *)calloc((size_t)n_act, sizeof(double));
                    double *sum_vp = (double *)calloc((size_t)nx, sizeof(double));
                    double *sum_vp2 = (double *)calloc((size_t)nx, sizeof(double));
                    double P_4eq = 0.0;
                    for (int u = 0; u < n_act; u++) {
                        double s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0;
                        for (int i = 0; i < nx; i++) {
                            double gr = best_Gre[(size_t)i * n_act + u], gi = best_Gim[(size_t)i * n_act + u];
                            double v = gr * gr + gi * gi;
                            Vmat[(size_t)i * n_act + u] = v;
                            W3re[(size_t)i * n_act + u] = v * gr; W3im[(size_t)i * n_act + u] = v * gi;
                            sum_vp[i] += v; sum_vp2[i] += v * v;
                            s1 += v; s2 += v * v; s3 += v * v * v; s4 += v * v * v * v;
                        }
                        s1_u[u] = s1; s2_u[u] = s2;
                        P_4eq += s1*s1*s1*s1 - 4.0*s1*s1*s2 + 2.0*s2*s2 + 4.0*s1*s3 - 3.0*s4;
                    }
                    double *M2re = (double *)malloc((size_t)nx * nx * sizeof(double));
                    double *M2im = (double *)malloc((size_t)nx * nx * sizeof(double));
                    double *S2re = (double *)calloc((size_t)nx * nx, sizeof(double));
                    double *S2im = (double *)calloc((size_t)nx * nx, sizeof(double));
                    cmat_mul_herm(nx, best_Mre, best_Mim, best_Mre, best_Mim, M2re, M2im);
                    double b_s2_off = 0.0, b_kpneq = 0.0, b_gan_off = 0.0, sum_AP3A = 0.0, sum_DADAp2 = 0.0;
                    double sum_DADAp = 0.0;
                    if (flags & 2) {
                        double *W1re = (double *)calloc((size_t)nx * n_act, sizeof(double));
                        double *W1im = (double *)calloc((size_t)nx * n_act, sizeof(double));
                        #pragma omp parallel for schedule(static) if(nx >= 160)
                        for (int i = 0; i < nx; i++) {
                            double *w1r = W1re + (size_t)i * n_act, *w1i = W1im + (size_t)i * n_act;
                            for (int k = 0; k < nx; k++) {
                                double r1 = best_Are[(size_t)i * nx + k], i1 = best_Aim[(size_t)i * nx + k];
                                if (r1 == 0.0 && i1 == 0.0) continue;
                                const double *gr = best_Gre + (size_t)k * n_act, *gi = best_Gim + (size_t)k * n_act;
                                #pragma omp simd
                                for (int u = 0; u < n_act; u++) {
                                    w1r[u] += r1 * gr[u] - i1 * gi[u]; w1i[u] += r1 * gi[u] + i1 * gr[u];
                                }
                            }
                        }
                        for (int u = 0; u < n_act; u++) {
                            double gAg = 0.0, gADAg = 0.0;
                            for (int i = 0; i < nx; i++) {
                                double gr = best_Gre[(size_t)i * n_act + u], gi = best_Gim[(size_t)i * n_act + u];
                                double w1r = W1re[(size_t)i * n_act + u], w1i = W1im[(size_t)i * n_act + u];
                                gAg += gr * w1r + gi * w1i;
                                gADAg += Vmat[(size_t)i * n_act + u] * (w1r * w1r + w1i * w1i);
                            }
                            sum_DADAp += gAg * gAg - 2.0 * gADAg;
                        }
                        free(W1re); free(W1im);
                    }
                    #pragma omp parallel for reduction(+:b_s2_off,b_kpneq,b_gan_off,sum_AP3A,sum_DADAp2) schedule(dynamic, 4)
                    for (int i = 0; i < nx; i++) {
                        double s2d = 0.0;
                        const double *vi = Vmat + (size_t)i * n_act;
                        const double *gir = best_Gre + (size_t)i * n_act, *gii = best_Gim + (size_t)i * n_act;
                        for (int u = 0; u < n_act; u++) s2d += vi[u] * (s1_u[u] - vi[u]);
                        S2re[(size_t)i * nx + i] = s2d;
                        for (int j = i + 1; j < nx; j++) {
                            double ar = best_Are[(size_t)i * nx + j], ai = best_Aim[(size_t)i * nx + j];
                            double ael2 = ar * ar + ai * ai;
                            double s2r = 0.0, s2i = 0.0, p3r = 0.0, p3i = 0.0, dd = 0.0, gdnr = 0.0, gdni = 0.0;
                            const double *vj = Vmat + (size_t)j * n_act;
                            const double *gjr = best_Gre + (size_t)j * n_act, *gji = best_Gim + (size_t)j * n_act;
                            #pragma omp simd reduction(+:s2r,s2i,p3r,p3i,dd,gdnr,gdni)
                            for (int u = 0; u < n_act; u++) {
                                double g1r = gir[u], g1i = gii[u], g2r = gjr[u], g2i = gji[u];
                                double v1 = vi[u], v2 = vj[u];
                                double cr_g = g1r * g2r + g1i * g2i, ci_g = g1i * g2r - g1r * g2i;
                                double c2 = s1_u[u] - v1 - v2;
                                s2r += cr_g * c2; s2i += ci_g * c2;
                                gdnr += cr_g * s1_u[u]; gdni += ci_g * s1_u[u];
                                double c3 = (s1_u[u] - v1) * (s1_u[u] - v2) - (s2_u[u] - v1 * v1 - v2 * v2);
                                p3r += cr_g * c3; p3i += ci_g * c3;
                                dd += v1 * v2;
                            }
                            sum_AP3A += 2.0 * (p3r * ar + p3i * ai);
                            sum_DADAp2 += 2.0 * dd * ael2;
                            b_s2_off += 2.0 * (s2r * s2r + s2i * s2i);
                            double kpr = A2re[(size_t)i * nx + j] - s2r, kpi = A2im[(size_t)i * nx + j] - s2i;
                            b_kpneq += 2.0 * (kpr * kpr + kpi * kpi);
                            double ganr = M2re[(size_t)i * nx + j] - gdnr, gani = M2im[(size_t)i * nx + j] - gdni;
                            b_gan_off += 2.0 * (ganr * ganr + gani * gani);
                            S2re[(size_t)i * nx + j] = s2r; S2im[(size_t)i * nx + j] = s2i;
                            S2re[(size_t)j * nx + i] = s2r; S2im[(size_t)j * nx + i] = -s2i;
                        }
                    }
                    out_m[34] = b_s2_off; out_m[35] = b_kpneq; out_m[36] = b_gan_off; out_m[38] = 1.0;

                    if ((flags & 2) && n_act <= 2500) {
                        double trS2sq = 0.0, trS2A2 = 0.0;
                        for (size_t idx = 0; idx < (size_t)nx * nx; idx++) {
                            trS2sq += S2re[idx] * S2re[idx] + S2im[idx] * S2im[idx];
                            trS2A2 += S2re[idx] * A2re[idx] + S2im[idx] * A2im[idx];
                        }
                        double sum_AP1AP2sq = 0.0;
                        for (int i = 0; i < nx; i++) sum_AP1AP2sq += -4.0 * sum_vp2[i] * sum_vp[i] + sum_vp2[i] * sum_vp2[i];
                        double *GreT = (double *)malloc((size_t)n_act * nx * sizeof(double));
                        double *GimT = (double *)malloc((size_t)n_act * nx * sizeof(double));
                        double *VmatT = (double *)malloc((size_t)n_act * nx * sizeof(double));
                        double *W3rT = (double *)malloc((size_t)n_act * nx * sizeof(double));
                        double *W3iT = (double *)malloc((size_t)n_act * nx * sizeof(double));
                        for (int u = 0; u < n_act; u++) for (int i = 0; i < nx; i++) {
                            GreT[(size_t)u*nx+i] = best_Gre[(size_t)i*n_act+u];
                            GimT[(size_t)u*nx+i] = best_Gim[(size_t)i*n_act+u];
                            VmatT[(size_t)u*nx+i] = Vmat[(size_t)i*n_act+u];
                            W3rT[(size_t)u*nx+i] = W3re[(size_t)i*n_act+u];
                            W3iT[(size_t)u*nx+i] = W3im[(size_t)i*n_act+u];
                        }
                        #pragma omp parallel for reduction(+:sum_AP1AP2sq) schedule(dynamic, 8)
                        for (int u1 = 0; u1 < n_act; u1++) {
                            const double *g1r = GreT + (size_t)u1*nx, *g1i = GimT + (size_t)u1*nx;
                            const double *v1p = VmatT + (size_t)u1*nx, *x1rp = W3rT + (size_t)u1*nx, *x1ip = W3iT + (size_t)u1*nx;
                            for (int u2 = u1; u2 < n_act; u2++) {
                                double nr2 = 0.0, ni = 0.0, vv = 0.0, w3r = 0.0, w3i = 0.0;
                                const double *g2r = GreT + (size_t)u2*nx, *g2i = GimT + (size_t)u2*nx;
                                const double *v2p = VmatT + (size_t)u2*nx, *x2rp = W3rT + (size_t)u2*nx, *x2ip = W3iT + (size_t)u2*nx;
                                #pragma omp simd reduction(+:nr2,ni,vv,w3r,w3i)
                                for (int i = 0; i < nx; i++) {
                                    double r1 = g1r[i], i1 = g1i[i], r2 = g2r[i], i2 = g2i[i];
                                    nr2 += r1*r2 + i1*i2; ni += r1*i2 - i1*r2;
                                    vv += v1p[i] * v2p[i];
                                    w3r += x2rp[i]*x1rp[i] + x2ip[i]*x1ip[i]; w3i += x2rp[i]*x1ip[i] - x2ip[i]*x1rp[i];
                                }
                                double n2 = nr2*nr2 + ni*ni;
                                double term = n2*n2 - 4.0*n2*vv + 2.0*vv*vv + 4.0*(nr2*w3r - ni*w3i);
                                sum_AP1AP2sq += (u1 == u2) ? term : 2.0 * term;
                            }
                        }
                        double P_3p1 = 4.0 * (sum_AP3A - P_4eq);
                        double P_22_adj = 2.0 * (trS2sq - P_4eq);
                        double P_22_opp = sum_AP1AP2sq - P_4eq;
                        double P_3dist_adj = 4.0 * (trS2A2 - P_4eq - 0.5 * P_3p1 - 0.5 * P_22_adj);
                        double P_3dist_opp = 2.0 * (sum_DADAp + sum_DADAp2 - P_4eq - 0.5 * P_3p1 - P_22_opp);
                        double P_4dist = trA4 - P_4eq - P_3p1 - P_22_adj - P_22_opp - P_3dist_adj - P_3dist_opp;
                        out_m[37] = fabs(P_4eq) + fabs(P_3p1) + fabs(P_22_adj) + fabs(P_22_opp)
                                  + fabs(P_3dist_adj) + fabs(P_3dist_opp) + fabs(P_4dist);
                        out_m[39] = 1.0;
                        free(GreT); free(GimT); free(VmatT); free(W3rT); free(W3iT);
                    }

                    /* CRT gcd(P1,P2)=1 vs >1 split inside K_{P!=} in O(nx*n_act^2 + nx^2*n_act) */
                    if (nx <= 300 && n_act <= 600) {
                        uint8_t *ncop = (uint8_t *)calloc((size_t)n_act * n_act, 1);
                        for (int u1 = 0; u1 < n_act; u1++) {
                            int P1[24] = {0}, i1 = A_list[act_ai[u1]];
                            for (int k = 0; k < d1; k++) { P1[k] = i1 % q; i1 /= q; } P1[d1] = 1;
                            for (int u2 = u1 + 1; u2 < n_act; u2++) {
                                int P2[24] = {0}, i2 = A_list[act_ai[u2]];
                                for (int k = 0; k < d1; k++) { P2[k] = i2 % q; i2 /= q; } P2[d1] = 1;
                                if (p_xgcd(P1, d1, P2, d1, NULL, NULL, NULL) > 0) {
                                    ncop[(size_t)u1 * n_act + u2] = 1;
                                    ncop[(size_t)u2 * n_act + u1] = 1;
                                }
                            }
                        }
                        double *Nre_c = (double *)calloc((size_t)n_act * n_act, sizeof(double));
                        double *Nim_c = (double *)calloc((size_t)n_act * n_act, sizeof(double));
                        #pragma omp parallel for schedule(dynamic, 4)
                        for (int u1 = 0; u1 < n_act; u1++) {
                            for (int u2 = u1 + 1; u2 < n_act; u2++) {
                                if (!ncop[(size_t)u1 * n_act + u2]) continue;
                                double sr = 0.0, si = 0.0;
                                for (int k = 0; k < nx; k++) {
                                    double r1 = best_Gre[(size_t)k*n_act+u1], i1 = best_Gim[(size_t)k*n_act+u1];
                                    double r2 = best_Gre[(size_t)k*n_act+u2], i2 = best_Gim[(size_t)k*n_act+u2];
                                    sr += r1*r2 + i1*i2; si += r1*i2 - i1*r2;
                                }
                                Nre_c[(size_t)u1*n_act+u2] = sr; Nim_c[(size_t)u1*n_act+u2] = si;
                                Nre_c[(size_t)u2*n_act+u1] = sr; Nim_c[(size_t)u2*n_act+u1] = -si;
                            }
                        }
                        double *Ure = (double *)calloc((size_t)nx * n_act, sizeof(double));
                        double *Uim = (double *)calloc((size_t)nx * n_act, sizeof(double));
                        double *Wre = (double *)calloc((size_t)nx * n_act, sizeof(double));
                        double *Wim = (double *)calloc((size_t)nx * n_act, sizeof(double));
                        #pragma omp parallel for schedule(dynamic, 4)
                        for (int i = 0; i < nx; i++) {
                            const double *gir = best_Gre + (size_t)i*n_act, *gii = best_Gim + (size_t)i*n_act;
                            double *ur = Ure + (size_t)i*n_act, *ui = Uim + (size_t)i*n_act;
                            double *wr = Wre + (size_t)i*n_act, *wi = Wim + (size_t)i*n_act;
                            for (int u2 = 0; u2 < n_act; u2++) {
                                double tr = 0.0, ti = 0.0, vs = 0.0;
                                const uint8_t *nc_col = ncop + (size_t)u2 * n_act;
                                for (int u1 = 0; u1 < n_act; u1++) {
                                    if (!nc_col[u1]) continue;
                                    double g1r = gir[u1], g1i = gii[u1];
                                    double nr = Nre_c[(size_t)u1*n_act+u2], ni = Nim_c[(size_t)u1*n_act+u2];
                                    tr += g1r*nr - g1i*ni; ti += g1r*ni + g1i*nr;
                                    vs += g1r*g1r + g1i*g1i;
                                }
                                double w1r = vs * gir[u2], w1i = vs * gii[u2];
                                wr[u2] = w1r; wi[u2] = w1i;
                                ur[u2] = tr - w1r; ui[u2] = ti - w1i;
                            }
                        }
                        double b_ncop = 0.0, b_cop = 0.0;
                        #pragma omp parallel for reduction(+:b_ncop,b_cop) schedule(dynamic, 4)
                        for (int i = 0; i < nx; i++) {
                            const double *ur = Ure + (size_t)i*n_act, *ui = Uim + (size_t)i*n_act;
                            const double *gir = best_Gre + (size_t)i*n_act, *gii = best_Gim + (size_t)i*n_act;
                            for (int j = i + 1; j < nx; j++) {
                                const double *gjr = best_Gre + (size_t)j*n_act, *gji = best_Gim + (size_t)j*n_act;
                                const double *wjr = Wre + (size_t)j*n_act, *wji = Wim + (size_t)j*n_act;
                                double ncr = 0.0, nci = 0.0;
                                #pragma omp simd reduction(+:ncr,nci)
                                for (int u = 0; u < n_act; u++) {
                                    ncr += (ur[u]*gjr[u] + ui[u]*gji[u]) - (gir[u]*wjr[u] + gii[u]*wji[u]);
                                    nci += (ui[u]*gjr[u] - ur[u]*gji[u]) - (gii[u]*wjr[u] - gir[u]*wji[u]);
                                }
                                double kpr = A2re[(size_t)i*nx+j] - S2re[(size_t)i*nx+j];
                                double kpi = A2im[(size_t)i*nx+j] - S2im[(size_t)i*nx+j];
                                double cr_r = kpr - ncr, cr_i = kpi - nci;
                                b_ncop += 2.0 * (ncr*ncr + nci*nci);
                                b_cop  += 2.0 * (cr_r*cr_r + cr_i*cr_i);
                            }
                        }
                        out_m[40] = b_cop; out_m[41] = b_ncop; out_m[42] = 1.0;
                        free(ncop); free(Nre_c); free(Nim_c);
                        free(Ure); free(Uim); free(Wre); free(Wim);
                    }

                    free(DN); free(DM); free(Vmat); free(W3re); free(W3im);
                    free(s1_u); free(s2_u); free(sum_vp); free(sum_vp2);
                    free(M2re); free(M2im); free(S2re); free(S2im);
                }

                /* Primal xi-Parseval & R_{Delta=0} / Var_xi dissection (flags & 4) */
                if ((flags & 4) && (double)cr * (double)tot_hits <= 8.0e7 && nx <= 300 && cr <= 125) {
                    double *R_xi = (double *)calloc((size_t)cr * nx, sizeof(double));
                    double *R_p1eq = (double *)calloc((size_t)cr * nx, sizeof(double));
                    double *R_deq_xi = (double *)calloc((size_t)nx, sizeof(double));
                    double *Cat_xi = (double *)calloc((size_t)cr, sizeof(double));
                    double *Tr4_xi = (double *)calloc((size_t)cr, sizeof(double));
                    double *Tr6_xi = (double *)calloc((size_t)cr, sizeof(double));
                    int do_s46 = (cr <= 125 && nx <= 250);

                    /* Compute R_{Delta=0, deq} (P1!=P2, R1^(1)=R1^(2) AND R1^(3)=R1^(4)) using hits */
                    #pragma omp parallel for schedule(dynamic, 4)
                    for (int i = 0; i < nx; i++) {
                        int p1s = k_off[i], p1e = k_off[i + 1];
                        double deq_row = 0.0;
                        for (int j = 0; j < nx; j++) if (i != j) {
                            int p2s = k_off[j], p2e = k_off[j + 1];
                            double s1 = 0.0, s2 = 0.0;
                            int p1 = p1s, p2 = p2s;
                            while (p1 < p1e && p2 < p2e) {
                                int u1 = all_hits[p1].u, u2 = all_hits[p2].u;
                                if (u1 < u2) { p1++; continue; }
                                if (u2 < u1) { p2++; continue; }
                                int u = u1;
                                double su = 0.0;
                                /* collect same (u, r1) hits */
                                int q1e = p1; while (q1e < p1e && all_hits[q1e].u == u) q1e++;
                                int q2e = p2; while (q2e < p2e && all_hits[q2e].u == u) q2e++;
                                for (int a = p1; a < q1e; a++)
                                    for (int b = p2; b < q2e; b++)
                                        if (all_hits[a].r1 == all_hits[b].r1) su += all_hits[a].wt * all_hits[b].wt;
                                s1 += su; s2 += su * su;
                                p1 = q1e; p2 = q2e;
                            }
                            deq_row += s1 * s1 - s2;
                        }
                        R_deq_xi[i] = deq_row;
                    }

                    #pragma omp parallel for schedule(dynamic, 1)
                    for (int xi = 0; xi < cr; xi++) {
                        double *exs_c = (double *)malloc((size_t)cr * sizeof(double));
                        double *exs_s = (double *)malloc((size_t)cr * sizeof(double));
                        fill_xi_vec(dr, cr, xi, exs_c, exs_s);

                        int *u_off = (int *)malloc((size_t)(nx + 1) * sizeof(int));
                        int *u_idx = (int *)malloc((size_t)(tot_hits + 1) * sizeof(int));
                        double *u_gr = (double *)malloc((size_t)(tot_hits + 1) * sizeof(double));
                        double *u_gi = (double *)malloc((size_t)(tot_hits + 1) * sizeof(double));
                        double *Np_d = (double *)calloc((size_t)n_act, sizeof(double));
                        int upos = 0;
                        for (int k = 0; k < nx; k++) {
                            u_off[k] = upos;
                            int t = k_off[k], te = k_off[k + 1];
                            while (t < te) {
                                int u = all_hits[t].u; double sr = 0.0, si = 0.0;
                                while (t < te && all_hits[t].u == u) {
                                    double w = all_hits[t].wt; int r1 = all_hits[t].r1;
                                    sr += w * exs_c[r1]; si -= w * exs_s[r1]; t++;
                                }
                                u_idx[upos] = u; u_gr[upos] = sr; u_gi[upos] = si;
                                Np_d[u] += sr * sr + si * si;
                                upos++;
                            }
                        }
                        u_off[nx] = upos;

                        double *G0r = NULL, *G0i = NULL;
                        if (xi == 0) {
                            G0r = (double *)calloc((size_t)nx * n_act, sizeof(double));
                            G0i = (double *)calloc((size_t)nx * n_act, sizeof(double));
                            memset(Np_d, 0, (size_t)n_act * sizeof(double));
                            for (int k = 0; k < nx; k++) {
                                double *gr = G0r + (size_t)k * n_act, *gi = G0i + (size_t)k * n_act;
                                for (int p1 = u_off[k]; p1 < u_off[k + 1]; p1++) {
                                    int u = u_idx[p1]; gr[u] = u_gr[p1]; gi[u] = u_gi[p1];
                                }
                                int ix = act_ix[k], xc[24]; idx_to_monic(dx, ix, xc);
                                for (int u = 0; u < n_act; u++) {
                                    int P[24] = {0}, idx1 = A_list[act_ai[u]];
                                    for (int k2 = 0; k2 < d1; k2++) { P[k2] = idx1 % q; idx1 /= q; } P[d1] = 1;
                                    if (p_xgcd(xc, dx, P, d1, NULL, NULL, NULL) == 0) gr[u] -= mu_y_use[u];
                                    Np_d[u] += gr[u] * gr[u] + gi[u] * gi[u];
                                }
                            }
                        }

                        double *row_r = R_xi + (size_t)xi * nx;
                        double *row_pe = R_p1eq + (size_t)xi * nx;
                        double *Are_x = do_s46 ? (double *)calloc((size_t)nx * nx, sizeof(double)) : NULL;
                        double *Aim_x = do_s46 ? (double *)calloc((size_t)nx * nx, sizeof(double)) : NULL;

                        for (int i = 0; i < nx; i++) {
                            double rpe = 0.0;
                            if (xi == 0) {
                                const double *gr1 = G0r + (size_t)i * n_act, *gi1 = G0i + (size_t)i * n_act;
                                for (int u = 0; u < n_act; u++) {
                                    double v = gr1[u]*gr1[u] + gi1[u]*gi1[u];
                                    if (v > 0.0) rpe += v * (Np_d[u] - v);
                                }
                            } else {
                                for (int p1 = u_off[i]; p1 < u_off[i + 1]; p1++) {
                                    int u = u_idx[p1]; double v = u_gr[p1]*u_gr[p1] + u_gi[p1]*u_gi[p1];
                                    rpe += v * (Np_d[u] - v);
                                }
                            }
                            row_pe[i] = rpe;
                            for (int j = i + 1; j < nx; j++) {
                                double sr = 0.0, si = 0.0;
                                if (xi == 0) {
                                    const double *gr1 = G0r + (size_t)i*n_act, *gi1 = G0i + (size_t)i*n_act;
                                    const double *gr2 = G0r + (size_t)j*n_act, *gi2 = G0i + (size_t)j*n_act;
                                    for (int u = 0; u < n_act; u++) {
                                        sr += gr1[u]*gr2[u] + gi1[u]*gi2[u];
                                        si += gi1[u]*gr2[u] - gr1[u]*gi2[u];
                                    }
                                } else {
                                    int p1 = u_off[i], p1e = u_off[i + 1], p2 = u_off[j], p2e = u_off[j + 1];
                                    while (p1 < p1e && p2 < p2e) {
                                        int u1 = u_idx[p1], u2 = u_idx[p2];
                                        if (u1 == u2) {
                                            sr += u_gr[p1]*u_gr[p2] + u_gi[p1]*u_gi[p2];
                                            si += u_gi[p1]*u_gr[p2] - u_gr[p1]*u_gi[p2];
                                            p1++; p2++;
                                        } else if (u1 < u2) p1++; else p2++;
                                    }
                                }
                                double a2 = sr * sr + si * si;
                                row_r[i] += a2; row_r[j] += a2;
                                if (do_s46) {
                                    Are_x[(size_t)i*nx+j] = sr; Aim_x[(size_t)i*nx+j] = si;
                                    Are_x[(size_t)j*nx+i] = sr; Aim_x[(size_t)j*nx+i] = -si;
                                }
                            }
                        }
                        double cat_v = 0.0;
                        for (int i = 0; i < nx; i++) cat_v += 5.0 * row_r[i] * row_r[i] * row_r[i];
                        Cat_xi[xi] = cat_v;
                        if (do_s46) {
                            double *A2r = (double *)malloc((size_t)nx * nx * sizeof(double));
                            double *A2i = (double *)malloc((size_t)nx * nx * sizeof(double));
                            for (int i = 0; i < nx; i++) for (int j = 0; j < nx; j++) {
                                double sr = 0.0, si = 0.0;
                                const double *ar = Are_x + (size_t)i*nx, *ai = Aim_x + (size_t)i*nx;
                                for (int k = 0; k < nx; k++) {
                                    double br = Are_x[(size_t)k*nx+j], bi = Aim_x[(size_t)k*nx+j];
                                    sr += ar[k]*br - ai[k]*bi; si += ar[k]*bi + ai[k]*br;
                                }
                                A2r[(size_t)i*nx+j] = sr; A2i[(size_t)i*nx+j] = si;
                            }
                            double tr4 = 0.0, tr6 = 0.0;
                            for (size_t idx = 0; idx < (size_t)nx * nx; idx++) tr4 += A2r[idx]*A2r[idx] + A2i[idx]*A2i[idx];
                            for (int i = 0; i < nx; i++) for (int j = 0; j < nx; j++) {
                                double sr = 0.0, si = 0.0;
                                const double *ar = A2r + (size_t)i*nx, *ai = A2i + (size_t)i*nx;
                                for (int k = 0; k < nx; k++) {
                                    double br = Are_x[(size_t)k*nx+j], bi = Aim_x[(size_t)k*nx+j];
                                    sr += ar[k]*br - ai[k]*bi; si += ar[k]*bi + ai[k]*br;
                                }
                                tr6 += sr*sr + si*si;
                            }
                            Tr4_xi[xi] = tr4; Tr6_xi[xi] = tr6;
                            free(A2r); free(A2i);
                            free(Are_x); free(Aim_x);
                        }
                        if (G0r) { free(G0r); free(G0i); }
                        free(exs_c); free(exs_s); free(u_off); free(u_idx); free(u_gr); free(u_gi); free(Np_d);
                    }

                    double *mean_r = (double *)calloc((size_t)nx, sizeof(double));
                    double *mean_pe = (double *)calloc((size_t)nx, sizeof(double));
                    double *var_r = (double *)calloc((size_t)nx, sizeof(double));
                    double *var_pn = (double *)calloc((size_t)nx, sizeof(double));
                    double mx_x23 = 0.0, mx_cat = 0.0;
                    for (int xi = 0; xi < cr; xi++) {
                        double x4 = 0.0;
                        for (int i = 0; i < nx; i++) {
                            double r = R_xi[(size_t)xi * nx + i];
                            x4 += r * r; mean_r[i] += r; mean_pe[i] += R_p1eq[(size_t)xi * nx + i];
                        }
                        if (x4 > mx_x23) mx_x23 = x4;
                        if (Cat_xi[xi] > mx_cat) mx_cat = Cat_xi[xi];
                    }
                    for (int i = 0; i < nx; i++) { mean_r[i] *= inv_cr; mean_pe[i] *= inv_cr; }

                    /* Verify Parseval variance equality via inverse DFT on R_xi -> R_Delta */
                    double max_pv_err = 0.0;
                    double *tmp_c = (double *)malloc((size_t)cr * sizeof(double));
                    double *tmp_s = (double *)malloc((size_t)cr * sizeof(double));
                    double *r_del = (double *)malloc((size_t)cr * sizeof(double));
                    for (int i = 0; i < nx; i++) {
                        double vr = 0.0, vpn = 0.0;
                        for (int xi = 0; xi < cr; xi++) {
                            double d = R_xi[(size_t)xi*nx+i] - mean_r[i];
                            double dp = (R_xi[(size_t)xi*nx+i] - R_p1eq[(size_t)xi*nx+i]) - (mean_r[i] - mean_pe[i]);
                            vr += d * d; vpn += dp * dp;
                        }
                        var_r[i] = vr; var_pn[i] = vpn;
                        /* Compute sum_{Delta != 0} R_Delta(i)^2 by IDFT of R_xi */
                        double dnz2 = 0.0;
                        for (int del = 1; del < cr; del++) {
                            fill_xi_vec(dr, cr, del, tmp_c, tmp_s);
                            double sum_re = 0.0;
                            for (int xi = 0; xi < cr; xi++) sum_re += R_xi[(size_t)xi*nx+i] * tmp_c[xi];
                            double rd = sum_re * inv_cr;
                            dnz2 += rd * rd;
                        }
                        double err = fabs(vr - (double)cr * dnz2) / fmax(1.0, vr);
                        if (err > max_pv_err) max_pv_err = err;
                    }
                    free(tmp_c); free(tmp_s); free(r_del);

                    double mn_x4 = 0.0, var_x4 = 0.0, l2_x4 = 0.0, p1eq_x4 = 0.0, deq_x4 = 0.0, pn_mn_x4 = 0.0, pn_l2_x4 = 0.0, cat_l2 = 0.0;
                    for (int i = 0; i < nx; i++) {
                        double sv = sqrt(var_r[i]);
                        double bd = mean_r[i] + sv;
                        double pn_mn = mean_r[i] - mean_pe[i];
                        double bd_pn = mean_pe[i] + pn_mn + sqrt(var_pn[i]);
                        mn_x4 += mean_r[i]*mean_r[i];
                        var_x4 += sv * sv;
                        l2_x4 += bd * bd;
                        p1eq_x4 += mean_pe[i]*mean_pe[i];
                        deq_x4 += R_deq_xi[i]*R_deq_xi[i];
                        pn_mn_x4 += pn_mn * pn_mn;
                        pn_l2_x4 += bd_pn * bd_pn;
                        cat_l2 += 5.0 * bd * bd * bd;
                    }
                    out_m[70] = 1.0;
                    out_m[72] = norm_sq * pow(mx_x23, 0.25);
                    out_m[73] = norm_sq * pow(mn_x4, 0.25);
                    out_m[74] = norm_sq * pow(var_x4, 0.25);
                    out_m[75] = norm_sq * pow(l2_x4, 0.25);
                    out_m[76] = norm_sq * pow(p1eq_x4, 0.25);
                    out_m[78] = norm_sq * pow(deq_x4, 0.25);
                    out_m[79] = norm_sq * pow(pn_mn_x4, 0.25);
                    out_m[80] = norm_sq * pow(pn_l2_x4, 0.25);
                    out_m[81] = norm_sq * pow(mx_cat, 1.0 / 6.0);
                    out_m[82] = norm_sq * pow(cat_l2, 1.0 / 6.0);
                    out_m[87] = max_pv_err;

                    if (do_s46) {
                        double mn_t4 = 0.0, mx_t4 = 0.0, mn_t6 = 0.0, mx_t6 = 0.0;
                        for (int xi = 0; xi < cr; xi++) {
                            mn_t4 += Tr4_xi[xi]; if (Tr4_xi[xi] > mx_t4) mx_t4 = Tr4_xi[xi];
                            mn_t6 += Tr6_xi[xi]; if (Tr6_xi[xi] > mx_t6) mx_t6 = Tr6_xi[xi];
                        }
                        mn_t4 *= inv_cr; mn_t6 *= inv_cr;
                        double v_t4 = 0.0, v_t6 = 0.0;
                        for (int xi = 0; xi < cr; xi++) {
                            v_t4 += (Tr4_xi[xi] - mn_t4)*(Tr4_xi[xi] - mn_t4);
                            v_t6 += (Tr6_xi[xi] - mn_t6)*(Tr6_xi[xi] - mn_t6);
                        }
                        out_m[71] = 1.0;
                        out_m[83] = norm_sq * pow(mx_t4, 0.25);
                        out_m[84] = norm_sq * pow(mn_t4 + sqrt(v_t4), 0.25);
                        out_m[85] = norm_sq * pow(mx_t6, 1.0 / 6.0);
                        out_m[86] = norm_sq * pow(mn_t6 + sqrt(v_t6), 1.0 / 6.0);
                    }
                    free(R_xi); free(R_p1eq); free(R_deq_xi); free(Cat_xi); free(Tr4_xi); free(Tr6_xi);
                    free(mean_r); free(mean_pe); free(var_r); free(var_pn);
                }
            }
            free(best_Gre); free(best_Gim); free(best_Are); free(best_Aim); free(best_Mre); free(best_Mim);
            if (A2re) { free(A2re); free(A2im); }
        }

        /* ================= DUAL N_P STREAMING BRANCH ================= */
        if (dual_ok) {
            HitUK *u_hits = (HitUK *)malloc((size_t)(tot_hits + 1) * sizeof(HitUK));
            memcpy(u_hits, all_hits, (size_t)tot_hits * sizeof(HitUK));
            qsort(u_hits, (size_t)tot_hits, sizeof(HitUK), cmp_hit_uk);
            int *u_row_off = (int *)malloc((size_t)(n_act + 1) * sizeof(int));
            int pos = 0;
            for (int u = 0; u < n_act; u++) {
                u_row_off[u] = pos;
                while (pos < tot_hits && u_hits[pos].u == u) pos++;
            }
            u_row_off[n_act] = tot_hits;

            /* Coprime mask for xi == 0 when n_act * nx <= 2e6 */
            int n_eval_N = full_scan_dual ? cr : nc;
            double best_opN = -1.0, w_dmaxN = 0.0, w_dmeanN = 0.0, w_offFN = 0.0;
            double *best_Nre = NULL, *best_Nim = NULL, *best_ANre = NULL, *best_ANim = NULL;
            int best_xi_N = cands[0];

            for (int ci = 0; ci < n_eval_N; ci++) {
                int xi_t = full_scan_dual ? ci : cands[ci];
                fill_xi_vec(dr, cr, xi_t, ex_cos, ex_sin);
                double *Nre = (double *)calloc((size_t)n_act * n_act, sizeof(double));
                double *Nim = (double *)calloc((size_t)n_act * n_act, sizeof(double));

                if (xi_t != 0) {
                    /* Sparse CSR of G^T: per u, list of (k, gr, gi) */
                    int *uk_off = (int *)malloc((size_t)(n_act + 1) * sizeof(int));
                    int *uk_idx = (int *)malloc((size_t)(tot_hits + 1) * sizeof(int));
                    double *uk_gr = (double *)malloc((size_t)(tot_hits + 1) * sizeof(double));
                    double *uk_gi = (double *)malloc((size_t)(tot_hits + 1) * sizeof(double));
                    int upos = 0;
                    for (int u = 0; u < n_act; u++) {
                        uk_off[u] = upos;
                        int t = u_row_off[u], te = u_row_off[u + 1];
                        while (t < te) {
                            int k = u_hits[t].k; double sr = 0.0, si = 0.0;
                            while (t < te && u_hits[t].k == k) {
                                double w = u_hits[t].wt; int r1 = u_hits[t].r1;
                                sr += w * ex_cos[r1]; si -= w * ex_sin[r1]; t++;
                            }
                            uk_idx[upos] = k; uk_gr[upos] = sr; uk_gi[upos] = si; upos++;
                        }
                    }
                    uk_off[n_act] = upos;
                    #pragma omp parallel for schedule(dynamic, 4)
                    for (int u1 = 0; u1 < n_act; u1++) {
                        int p1s = uk_off[u1], p1e = uk_off[u1 + 1];
                        double d0 = 0.0;
                        for (int p1 = p1s; p1 < p1e; p1++) d0 += uk_gr[p1]*uk_gr[p1] + uk_gi[p1]*uk_gi[p1];
                        Nre[(size_t)u1 * n_act + u1] = d0;
                        for (int u2 = u1 + 1; u2 < n_act; u2++) {
                            int p1 = p1s, p2 = uk_off[u2], p2e = uk_off[u2 + 1];
                            double sr = 0.0, si = 0.0;
                            while (p1 < p1e && p2 < p2e) {
                                int k1 = uk_idx[p1], k2 = uk_idx[p2];
                                if (k1 == k2) {
                                    sr += uk_gr[p1]*uk_gr[p2] + uk_gi[p1]*uk_gi[p2];
                                    si += uk_gr[p1]*uk_gi[p2] - uk_gi[p1]*uk_gr[p2];
                                    p1++; p2++;
                                } else if (k1 < k2) p1++; else p2++;
                            }
                            Nre[(size_t)u1 * n_act + u2] = sr; Nim[(size_t)u1 * n_act + u2] = si;
                            Nre[(size_t)u2 * n_act + u1] = sr; Nim[(size_t)u2 * n_act + u1] = -si;
                        }
                    }
                    free(uk_off); free(uk_idx); free(uk_gr); free(uk_gi);
                } else {
                    /* Dense G^T (n_act x nx) for xi == 0 */
                    double *GTr = (double *)calloc((size_t)n_act * nx, sizeof(double));
                    double *GTi = (double *)calloc((size_t)n_act * nx, sizeof(double));
                    #pragma omp parallel for schedule(dynamic, 4)
                    for (int u = 0; u < n_act; u++) {
                        double *gr = GTr + (size_t)u * nx, *gi = GTi + (size_t)u * nx;
                        for (int t = u_row_off[u]; t < u_row_off[u + 1]; t++) {
                            int k = u_hits[t].k, r1 = u_hits[t].r1; double wt = u_hits[t].wt;
                            gr[k] += wt * ex_cos[r1]; gi[k] -= wt * ex_sin[r1];
                        }
                        int P[24] = {0}, idx1 = A_list[act_ai[u]];
                        for (int k2 = 0; k2 < d1; k2++) { P[k2] = idx1 % q; idx1 /= q; } P[d1] = 1;
                        double mv = mu_y_use[u];
                        for (int k = 0; k < nx; k++) {
                            int xc[24]; idx_to_monic(dx, act_ix[k], xc);
                            if (p_xgcd(xc, dx, P, d1, NULL, NULL, NULL) == 0) gr[k] -= mv;
                        }
                    }
                    #pragma omp parallel for schedule(dynamic, 4)
                    for (int u1 = 0; u1 < n_act; u1++) {
                        const double *r1 = GTr + (size_t)u1 * nx, *i1 = GTi + (size_t)u1 * nx;
                        for (int u2 = u1; u2 < n_act; u2++) {
                            const double *r2 = GTr + (size_t)u2 * nx, *i2 = GTi + (size_t)u2 * nx;
                            double sr = 0.0, si = 0.0;
                            #pragma omp simd reduction(+:sr,si)
                            for (int k = 0; k < nx; k++) {
                                sr += r1[k]*r2[k] + i1[k]*i2[k];
                                si += r1[k]*i2[k] - i1[k]*r2[k];
                            }
                            Nre[(size_t)u1 * n_act + u2] = sr; Nim[(size_t)u1 * n_act + u2] = si;
                            Nre[(size_t)u2 * n_act + u1] = sr; Nim[(size_t)u2 * n_act + u1] = -si;
                        }
                    }
                    free(GTr); free(GTi);
                }

                double opN = power_op_norm_herm(n_act, Nre, Nim);
                if (opN >= best_opN || best_Nre == NULL) {
                    double dmaxN = 0.0, dsumN = 0.0, offFN2 = 0.0;
                    for (int u1 = 0; u1 < n_act; u1++) {
                        double d = Nre[(size_t)u1 * n_act + u1];
                        if (d > dmaxN) dmaxN = d;
                        dsumN += d;
                        for (int u2 = u1 + 1; u2 < n_act; u2++) {
                            double r = Nre[(size_t)u1 * n_act + u2], im = Nim[(size_t)u1 * n_act + u2];
                            offFN2 += 2.0 * (r * r + im * im);
                        }
                    }
                    double *ANre = (double *)malloc((size_t)n_act * n_act * sizeof(double));
                    double *ANim = (double *)malloc((size_t)n_act * n_act * sizeof(double));
                    memcpy(ANre, Nre, (size_t)n_act * n_act * sizeof(double));
                    memcpy(ANim, Nim, (size_t)n_act * n_act * sizeof(double));
                    for (int u = 0; u < n_act; u++) { ANre[(size_t)u*n_act+u] = 0.0; ANim[(size_t)u*n_act+u] = 0.0; }
                    best_opN = opN; w_dmaxN = dmaxN; w_dmeanN = dsumN / (double)n_act; w_offFN = sqrt(offFN2);
                    best_xi_N = xi_t;
                    free(best_Nre); free(best_Nim); free(best_ANre); free(best_ANim);
                    best_Nre = Nre; best_Nim = Nim; best_ANre = ANre; best_ANim = ANim;
                } else {
                    free(Nre); free(Nim);
                }
            }

            double w_opAN = power_op_norm_herm(n_act, best_ANre, best_ANim);
            double *AN2re = (double *)malloc((size_t)n_act * n_act * sizeof(double));
            double *AN2im = (double *)malloc((size_t)n_act * n_act * sizeof(double));
            double *AN3re = (double *)malloc((size_t)n_act * n_act * sizeof(double));
            double *AN3im = (double *)malloc((size_t)n_act * n_act * sizeof(double));
            double *AN4re = (n_act <= 450) ? (double *)malloc((size_t)n_act * n_act * sizeof(double)) : NULL;
            double *AN4im = (n_act <= 450) ? (double *)malloc((size_t)n_act * n_act * sizeof(double)) : NULL;
            cmat_mul_herm(n_act, best_ANre, best_ANim, best_ANre, best_ANim, AN2re, AN2im);
            cmat_mul_herm(n_act, AN2re, AN2im, best_ANre, best_ANim, AN3re, AN3im);
            if (AN4re) cmat_mul_herm(n_act, AN2re, AN2im, AN2re, AN2im, AN4re, AN4im);

            double trAN4 = 0.0, trAN6 = 0.0, trAN8 = 0.0, n2cyc = 0.0, n3_s = 0.0;
            double n_x23_4 = 0.0, bn_kpair = 0.0, nc6_r3 = 0.0, nc6_rk2 = 0.0, max_nr = 0.0;
            for (int u = 0; u < n_act; u++) {
                double d2v = AN2re[(size_t)u * n_act + u];
                if (d2v > max_nr) max_nr = d2v;
                n3_s += d2v * d2v; n_x23_4 += d2v * d2v; nc6_r3 += d2v * d2v * d2v;
                for (int v = 0; v < n_act; v++) {
                    size_t idx = (size_t)u * n_act + v;
                    double a2m = AN2re[idx]*AN2re[idx] + AN2im[idx]*AN2im[idx];
                    trAN4 += a2m;
                    trAN6 += AN3re[idx]*AN3re[idx] + AN3im[idx]*AN3im[idx];
                    if (AN4re) trAN8 += AN4re[idx]*AN4re[idx] + AN4im[idx]*AN4im[idx];
                    if (u != v) {
                        double m2v = best_ANre[idx]*best_ANre[idx] + best_ANim[idx]*best_ANim[idx];
                        n2cyc += m2v * m2v; bn_kpair += a2m; nc6_rk2 += 3.0 * d2v * a2m;
                    }
                }
            }
            double n3dist = 2.0 * (n3_s - n2cyc);
            double n4dist = trAN4 - n2cyc - n3dist;
            double n_cat = 0.0;
            for (int u = 0; u < n_act; u++) {
                double su = AN2re[(size_t)u * n_act + u];
                n_cat += 2.0 * su * su * su;
                for (int v = 0; v < n_act; v++) if (u != v) {
                    double sv = AN2re[(size_t)v * n_act + v];
                    double a2 = best_ANre[(size_t)u*n_act+v]*best_ANre[(size_t)u*n_act+v]
                              + best_ANim[(size_t)u*n_act+v]*best_ANim[(size_t)u*n_act+v];
                    n_cat += 3.0 * a2 * su * sv;
                }
            }
            double nc6_bd = nc6_r3 + 3.0 * max_nr * bn_kpair + pow(fmax(0.0, bn_kpair), 1.5);
            double dn = (double)n_act;

            if (out_m[0] == 0.0) {
                out_m[0] = R0; out_m[1] = vcop_max; out_m[2] = vcop_nz;
                out_m[14] = (double)dx; out_m[15] = (double)dy; out_m[16] = (double)side;
                out_m[17] = (double)nx; out_m[18] = (double)n_act; out_m[20] = norm_sq;
            }
            out_m[44] = 1.0;
            out_m[45] = dn * w_dmaxN; out_m[46] = dn * w_dmeanN;
            out_m[47] = dn * best_opN; out_m[48] = dn * w_opAN;
            out_m[49] = dn * pow(trAN4, 0.25); out_m[50] = dn * pow(trAN6, 1.0 / 6.0);
            out_m[51] = dn * ((AN4re != NULL) ? pow(trAN8, 0.125) : pow(trAN6, 1.0 / 6.0));
            out_m[52] = dn * w_offFN;
            out_m[53] = trAN4; out_m[54] = n2cyc; out_m[55] = n3dist; out_m[56] = n4dist; out_m[57] = bn_kpair;
            out_m[58] = dn * pow(n_x23_4, 0.25);
            out_m[59] = trAN6; out_m[60] = dn * pow(n_cat, 1.0 / 6.0);
            out_m[61] = dn * pow(nc6_bd, 1.0 / 6.0);
            out_m[64] = (double)best_xi_N;

            /* Dual xi-Parseval full V_m closure (flags & 8) */
            if ((flags & 8) && cr <= 125 && (double)cr * (double)n_act * n_act * n_act <= 6.0e8) {
                double *RN_xi = (double *)calloc((size_t)cr * n_act, sizeof(double));
                double *CatN_xi = (double *)calloc((size_t)cr, sizeof(double));
                double *Tr4N_xi = (double *)calloc((size_t)cr, sizeof(double));
                double *Tr6N_xi = (double *)calloc((size_t)cr, sizeof(double));

                #pragma omp parallel for schedule(dynamic, 1)
                for (int xi = 0; xi < cr; xi++) {
                    double *exs_c = (double *)malloc((size_t)cr * sizeof(double));
                    double *exs_s = (double *)malloc((size_t)cr * sizeof(double));
                    fill_xi_vec(dr, cr, xi, exs_c, exs_s);

                    double *ANr = (double *)calloc((size_t)n_act * n_act, sizeof(double));
                    double *ANi = (double *)calloc((size_t)n_act * n_act, sizeof(double));
                    if (xi != 0) {
                        int *uk_off = (int *)malloc((size_t)(n_act + 1) * sizeof(int));
                        int *uk_idx = (int *)malloc((size_t)(tot_hits + 1) * sizeof(int));
                        double *uk_gr = (double *)malloc((size_t)(tot_hits + 1) * sizeof(double));
                        double *uk_gi = (double *)malloc((size_t)(tot_hits + 1) * sizeof(double));
                        int upos = 0;
                        for (int u = 0; u < n_act; u++) {
                            uk_off[u] = upos;
                            int t = u_row_off[u], te = u_row_off[u + 1];
                            while (t < te) {
                                int k = u_hits[t].k; double sr = 0.0, si = 0.0;
                                while (t < te && u_hits[t].k == k) {
                                    double w = u_hits[t].wt; int r1 = u_hits[t].r1;
                                    sr += w * exs_c[r1]; si -= w * exs_s[r1]; t++;
                                }
                                uk_idx[upos] = k; uk_gr[upos] = sr; uk_gi[upos] = si; upos++;
                            }
                        }
                        uk_off[n_act] = upos;
                        for (int u1 = 0; u1 < n_act; u1++) {
                            int p1s = uk_off[u1], p1e = uk_off[u1 + 1];
                            for (int u2 = u1 + 1; u2 < n_act; u2++) {
                                int p1 = p1s, p2 = uk_off[u2], p2e = uk_off[u2 + 1];
                                double sr = 0.0, si = 0.0;
                                while (p1 < p1e && p2 < p2e) {
                                    int k1 = uk_idx[p1], k2 = uk_idx[p2];
                                    if (k1 == k2) {
                                        sr += uk_gr[p1]*uk_gr[p2] + uk_gi[p1]*uk_gi[p2];
                                        si += uk_gr[p1]*uk_gi[p2] - uk_gi[p1]*uk_gr[p2];
                                        p1++; p2++;
                                    } else if (k1 < k2) p1++; else p2++;
                                }
                                ANr[(size_t)u1*n_act+u2] = sr; ANi[(size_t)u1*n_act+u2] = si;
                                ANr[(size_t)u2*n_act+u1] = sr; ANi[(size_t)u2*n_act+u1] = -si;
                            }
                        }
                        free(uk_off); free(uk_idx); free(uk_gr); free(uk_gi);
                    } else {
                        double *GTr = (double *)calloc((size_t)n_act * nx, sizeof(double));
                        double *GTi = (double *)calloc((size_t)n_act * nx, sizeof(double));
                        for (int u = 0; u < n_act; u++) {
                            double *gr = GTr + (size_t)u * nx, *gi = GTi + (size_t)u * nx;
                            for (int t = u_row_off[u]; t < u_row_off[u + 1]; t++) {
                                int k = u_hits[t].k, r1 = u_hits[t].r1; double wt = u_hits[t].wt;
                                gr[k] += wt * exs_c[r1]; gi[k] -= wt * exs_s[r1];
                            }
                            int P[24] = {0}, idx1 = A_list[act_ai[u]];
                            for (int k2 = 0; k2 < d1; k2++) { P[k2] = idx1 % q; idx1 /= q; } P[d1] = 1;
                            double mv = mu_y_use[u];
                            for (int k = 0; k < nx; k++) {
                                int xc[24]; idx_to_monic(dx, act_ix[k], xc);
                                if (p_xgcd(xc, dx, P, d1, NULL, NULL, NULL) == 0) gr[k] -= mv;
                            }
                        }
                        for (int u1 = 0; u1 < n_act; u1++) {
                            const double *r1 = GTr + (size_t)u1 * nx, *i1 = GTi + (size_t)u1 * nx;
                            for (int u2 = u1 + 1; u2 < n_act; u2++) {
                                const double *r2 = GTr + (size_t)u2 * nx, *i2 = GTi + (size_t)u2 * nx;
                                double sr = 0.0, si = 0.0;
                                for (int k = 0; k < nx; k++) {
                                    sr += r1[k]*r2[k] + i1[k]*i2[k]; si += r1[k]*i2[k] - i1[k]*r2[k];
                                }
                                ANr[(size_t)u1*n_act+u2] = sr; ANi[(size_t)u1*n_act+u2] = si;
                                ANr[(size_t)u2*n_act+u1] = sr; ANi[(size_t)u2*n_act+u1] = -si;
                            }
                        }
                        free(GTr); free(GTi);
                    }
                    double *row_r = RN_xi + (size_t)xi * n_act;
                    for (int u1 = 0; u1 < n_act; u1++) {
                        double rs = 0.0;
                        for (int u2 = 0; u2 < n_act; u2++) {
                            double r = ANr[(size_t)u1*n_act+u2], im = ANi[(size_t)u1*n_act+u2];
                            rs += r * r + im * im;
                        }
                        row_r[u1] = rs;
                    }
                    double cv = 0.0;
                    for (int u = 0; u < n_act; u++) cv += 5.0 * row_r[u] * row_r[u] * row_r[u];
                    CatN_xi[xi] = cv;

                    double *A2r = (double *)malloc((size_t)n_act * n_act * sizeof(double));
                    double *A2i = (double *)malloc((size_t)n_act * n_act * sizeof(double));
                    for (int u1 = 0; u1 < n_act; u1++) for (int u2 = 0; u2 < n_act; u2++) {
                        double sr = 0.0, si = 0.0;
                        const double *ar = ANr + (size_t)u1*n_act, *ai = ANi + (size_t)u1*n_act;
                        for (int w = 0; w < n_act; w++) {
                            double br = ANr[(size_t)w*n_act+u2], bi = ANi[(size_t)w*n_act+u2];
                            sr += ar[w]*br - ai[w]*bi; si += ar[w]*bi + ai[w]*br;
                        }
                        A2r[(size_t)u1*n_act+u2] = sr; A2i[(size_t)u1*n_act+u2] = si;
                    }
                    double tr4 = 0.0, tr6 = 0.0;
                    for (size_t idx = 0; idx < (size_t)n_act * n_act; idx++) tr4 += A2r[idx]*A2r[idx] + A2i[idx]*A2i[idx];
                    for (int u1 = 0; u1 < n_act; u1++) for (int u2 = 0; u2 < n_act; u2++) {
                        double sr = 0.0, si = 0.0;
                        const double *ar = A2r + (size_t)u1*n_act, *ai = A2i + (size_t)u1*n_act;
                        for (int w = 0; w < n_act; w++) {
                            double br = ANr[(size_t)w*n_act+u2], bi = ANi[(size_t)w*n_act+u2];
                            sr += ar[w]*br - ai[w]*bi; si += ar[w]*bi + ai[w]*br;
                        }
                        tr6 += sr*sr + si*si;
                    }
                    Tr4N_xi[xi] = tr4; Tr6N_xi[xi] = tr6;
                    free(A2r); free(A2i); free(ANr); free(ANi); free(exs_c); free(exs_s);
                }

                double *mn_r = (double *)calloc((size_t)n_act, sizeof(double));
                double *vr_r = (double *)calloc((size_t)n_act, sizeof(double));
                double mx_x23 = 0.0, mx_cat = 0.0, mn_t4 = 0.0, mx_t4 = 0.0, mn_t6 = 0.0, mx_t6 = 0.0;
                for (int xi = 0; xi < cr; xi++) {
                    double x4 = 0.0;
                    for (int u = 0; u < n_act; u++) {
                        double r = RN_xi[(size_t)xi*n_act+u]; x4 += r * r; mn_r[u] += r;
                    }
                    if (x4 > mx_x23) mx_x23 = x4;
                    if (CatN_xi[xi] > mx_cat) mx_cat = CatN_xi[xi];
                    mn_t4 += Tr4N_xi[xi]; if (Tr4N_xi[xi] > mx_t4) mx_t4 = Tr4N_xi[xi];
                    mn_t6 += Tr6N_xi[xi]; if (Tr6N_xi[xi] > mx_t6) mx_t6 = Tr6N_xi[xi];
                }
                for (int u = 0; u < n_act; u++) mn_r[u] *= inv_cr;
                mn_t4 *= inv_cr; mn_t6 *= inv_cr;
                double v_t4 = 0.0, v_t6 = 0.0;
                for (int xi = 0; xi < cr; xi++) {
                    for (int u = 0; u < n_act; u++) {
                        double d = RN_xi[(size_t)xi*n_act+u] - mn_r[u]; vr_r[u] += d * d;
                    }
                    v_t4 += (Tr4N_xi[xi] - mn_t4)*(Tr4N_xi[xi] - mn_t4);
                    v_t6 += (Tr6N_xi[xi] - mn_t6)*(Tr6N_xi[xi] - mn_t6);
                }
                double mn_x4 = 0.0, l2_x4 = 0.0, cat_l2 = 0.0;
                for (int u = 0; u < n_act; u++) {
                    double bd = mn_r[u] + sqrt(vr_r[u]);
                    mn_x4 += mn_r[u]*mn_r[u]; l2_x4 += bd * bd; cat_l2 += 5.0 * bd * bd * bd;
                }
                out_m[90] = 1.0; out_m[91] = 1.0;
                out_m[92] = dn * pow(mx_x23, 0.25); out_m[93] = dn * pow(mn_x4, 0.25); out_m[94] = dn * pow(l2_x4, 0.25);
                out_m[95] = dn * pow(mx_cat, 1.0 / 6.0); out_m[96] = dn * pow(cat_l2, 1.0 / 6.0);
                out_m[97] = dn * pow(mx_t4, 0.25); out_m[98] = dn * pow(mn_t4 + sqrt(v_t4), 0.25);
                out_m[99] = dn * pow(mx_t6, 1.0 / 6.0); out_m[100] = dn * pow(mn_t6 + sqrt(v_t6), 1.0 / 6.0);
                free(RN_xi); free(CatN_xi); free(Tr4N_xi); free(Tr6N_xi); free(mn_r); free(vr_r);
            }

            free(AN2re); free(AN2im); free(AN3re); free(AN3im);
            if (AN4re) { free(AN4re); free(AN4im); }
            free(best_Nre); free(best_Nim); free(best_ANre); free(best_ANim);
            free(u_hits); free(u_row_off);
        }

        free(mu_y_use);
        free(act_ix); free(k_off); free(k_cnt); free(all_hits);
        break; /* single balanced or specified Vaughan cut */
    }

    free(C1); free(S1); free(act_ai); free(r_coeffs);
    free(q2_of_hit); free(head_q2); free(next_hit); free(q2_hit_cnt);
    free(phi_act); free(act_np); free(act_pdegs); free(act_pidxs);
    free(Vcop_xi); free(mu_a_act); free(mu_b_act); free(ex_cos); free(ex_sin);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Finite-Field Engine & Kernel Wrapper
# ---------------------------------------------------------------------------

TH58 = Fraction(5, 8)
TH34 = Fraction(3, 4)
Z516 = Fraction(5, 16)


def prime_base(q: int) -> int:
    for p in range(2, int(math.isqrt(q)) + 1):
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


def is_res66_cell(x1: Fraction, x2: Fraction) -> bool:
    return (TH58 < x1 + x2 < TH34) and (min(x1, x2) > Z516)


def check_power_2_nat(q_val: int, p: int, exp_frac: Fraction, base_int: int = 2) -> Tuple[bool, int, int]:
    num, den = exp_frac.numerator, exp_frac.denominator
    diff = num * p * math.log(base_int) - den * (p - 1) * math.log(q_val)
    if abs(diff) > 1e-4:
        return (diff < 0.0), 0, 0
    rhs = base_int ** (num * p)
    lhs = q_val ** (den * (p - 1))
    return (rhs < lhs), rhs, lhs


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 1e-30:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


class FiniteFieldPy:
    def __init__(self, q: int) -> None:
        self.q = q
        p = q
        for cand in (2, 3, 5, 7, 11, 13, 17, 19, 23):
            if q % cand == 0:
                p = cand
                break
        self.p = p
        a = 0
        t = q
        while t > 1:
            t //= p
            a += 1
        self.a = a
        self.add = [[0] * q for _ in range(q)]
        self.sub = [[0] * q for _ in range(q)]
        self.mul = [[0] * q for _ in range(q)]
        self.inv = [0] * q
        self.neg = [0] * q
        self.tr = [0] * q

        def to_vec(x: int) -> List[int]:
            v = []
            for _ in range(a):
                v.append(x % p)
                x //= p
            return v

        def to_int(c: Sequence[int]) -> int:
            res = 0
            pw = 1
            for val in c:
                res += (val % p) * pw
                pw *= p
            return res

        if a == 1:
            for i in range(q):
                self.neg[i] = (-i) % p
                self.tr[i] = i
                if i:
                    self.inv[i] = pow(i, p - 2, p)
                for j in range(q):
                    self.add[i][j] = (i + j) % p
                    self.sub[i][j] = (i - j) % p
                    self.mul[i][j] = (i * j) % p
        else:
            irred = self._find_irred(p, a)
            for i in range(q):
                vi = to_vec(i)
                self.neg[i] = to_int([(-c) % p for c in vi])
                for j in range(q):
                    vj = to_vec(j)
                    self.add[i][j] = to_int([(vi[k] + vj[k]) % p for k in range(a)])
                    self.sub[i][j] = to_int([(vi[k] - vj[k]) % p for k in range(a)])
                    prod = [0] * (2 * a - 1)
                    for k1 in range(a):
                        for k2 in range(a):
                            prod[k1 + k2] = (prod[k1 + k2] + vi[k1] * vj[k2]) % p
                    for k in range(2 * a - 2, a - 1, -1):
                        if prod[k]:
                            c = prod[k]
                            for m in range(a + 1):
                                prod[k - a + m] = (prod[k - a + m] - c * irred[m]) % p
                    self.mul[i][j] = to_int(prod[:a])
            for i in range(1, q):
                cur = i
                for _ in range(q - 3):
                    cur = self.mul[cur][i]
                self.inv[i] = cur
            for i in range(q):
                acc = 0
                cur = i
                for _ in range(a):
                    acc = self.add[acc][cur]
                    cur = self._pow(cur, p)
                self.tr[i] = acc % p

    def _pow(self, x: int, e: int) -> int:
        res = 1
        for _ in range(e):
            res = self.mul[res][x]
        return res

    @staticmethod
    def _find_irred(p: int, a: int) -> List[int]:
        def pmod(f: List[int], g: List[int]) -> List[int]:
            r = list(f)
            while r and r[-1] == 0:
                r.pop()
            dg = len(g) - 1
            while len(r) - 1 >= dg:
                c = r[-1]
                sh = len(r) - 1 - dg
                for i in range(dg + 1):
                    r[sh + i] = (r[sh + i] - c * g[i]) % p
                while r and r[-1] == 0:
                    r.pop()
            return r

        def pmul(u: List[int], v: List[int]) -> List[int]:
            out = [0] * (len(u) + len(v) - 1)
            for i, cu in enumerate(u):
                for j, cv in enumerate(v):
                    out[i + j] = (out[i + j] + cu * cv) % p
            return out

        for idx in range(p ** a):
            g = []
            t = idx
            for _ in range(a):
                g.append(t % p)
                t //= p
            g.append(1)
            if g[0] == 0:
                continue
            ok = True
            for d in range(1, a // 2 + 1):
                xp = [0, 1]
                for _ in range(d):
                    cur = [1]
                    for _ in range(p):
                        cur = pmod(pmul(cur, xp), g)
                    xp = cur
                xp[1] = (xp[1] - 1) % p
                if not pmod(xp, g):
                    ok = False
                    break
            if ok:
                return g
        raise RuntimeError(f"No irred for {p}^{a}")

    def poly_strip(self, a: Sequence[int]) -> List[int]:
        r = list(a)
        while r and r[-1] == 0:
            r.pop()
        return r

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        return self.poly_strip([self.sub[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0] for i in range(n)])

    def poly_mul(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        if not a or not b:
            return []
        out = [0] * (len(a) + len(b) - 1)
        for i, ca in enumerate(a):
            if ca:
                for j, cb in enumerate(b):
                    if cb:
                        out[i + j] = self.add[out[i + j]][self.mul[ca][cb]]
        return self.poly_strip(out)

    def poly_divmod(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int]]:
        r = self.poly_strip(a)
        b = self.poly_strip(b)
        db = len(b) - 1
        if len(r) - 1 < db:
            return [], r
        q_c = [0] * (len(r) - db)
        inv_lb = self.inv[b[-1]]
        while len(r) - 1 >= db:
            k = len(r) - 1 - db
            fac = self.mul[r[-1]][inv_lb]
            q_c[k] = fac
            for j in range(db + 1):
                r[k + j] = self.sub[r[k + j]][self.mul[fac][b[j]]]
            r = self.poly_strip(r)
        return self.poly_strip(q_c), r

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        r0, r1 = self.poly_strip(a), self.poly_strip(b)
        while r1:
            _, rem = self.poly_divmod(r0, r1)
            r0, r1 = r1, rem
        if not r0:
            return []
        il = self.inv[r0[-1]]
        return [self.mul[c][il] for c in r0]

    def poly_xgcd(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int], List[int]]:
        r0, r1 = self.poly_strip(a), self.poly_strip(b)
        s0, s1 = [1], []
        t0, t1 = [], [1]
        while r1:
            q_c, rem = self.poly_divmod(r0, r1)
            r0, r1 = r1, rem
            s0, s1 = s1, self.poly_sub(s0, self.poly_mul(q_c, s1))
            t0, t1 = t1, self.poly_sub(t0, self.poly_mul(q_c, t1))
        if not r0:
            return [], [], []
        il = self.inv[r0[-1]]
        return [self.mul[c][il] for c in r0], [self.mul[c][il] for c in s0], [self.mul[c][il] for c in t0]

    def poly_deriv(self, a: Sequence[int]) -> List[int]:
        out = []
        for i in range(1, len(a)):
            c = a[i]
            acc = 0
            for _ in range(i % self.p):
                acc = self.add[acc][c]
            out.append(acc)
        return self.poly_strip(out)

    def factor_monic_distinct_degs(self, f: Sequence[int]) -> List[int]:
        f = self.poly_strip(f)
        if len(f) <= 1:
            return []
        il = self.inv[f[-1]]
        f = [self.mul[c][il] for c in f]
        degs: List[int] = []
        xp = [0, 1]
        for d in range(1, len(f)):
            cur = [1]
            for _ in range(self.q):
                _, cur = self.poly_divmod(self.poly_mul(cur, xp), f)
            xp = cur
            _, diff = self.poly_divmod(self.poly_sub(xp, [0, 1]), f)
            g = self.poly_gcd(f, diff)
            while len(g) > 1:
                cnt = (len(g) - 1) // d
                degs.extend([d] * cnt)
                f, _ = self.poly_divmod(f, g)
                if len(f) <= 1:
                    return degs
                _, diff = self.poly_divmod(self.poly_sub(xp, [0, 1]), f)
                g = self.poly_gcd(f, diff)
        if len(f) > 1:
            degs.append(len(f) - 1)
        return degs

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        c = []
        for _ in range(d):
            c.append(idx % self.q)
            idx //= self.q
        c.append(1)
        return c

    def deg_lt_to_coeffs(self, d: int, idx: int) -> List[int]:
        c = []
        for _ in range(d):
            c.append(idx % self.q)
            idx //= self.q
        return self.poly_strip(c)

    def coeffs_to_idx(self, c: Sequence[int], n: int) -> int:
        idx = 0
        pw = 1
        for k in range(n):
            idx += (c[k] if k < len(c) else 0) * pw
            pw *= self.q
        return idx


class B132Engine:
    def __init__(self) -> None:
        self._tmpdir_obj = tempfile.TemporaryDirectory(prefix="exp257_c_")
        self._tmpdir = self._tmpdir_obj.name
        src = os.path.join(self._tmpdir, "eng257.c")
        dll = os.path.join(self._tmpdir, "eng257.dll")
        with open(src, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(_C_SOURCE)
        gcc = shutil.which("gcc")
        assert gcc is not None, "gcc not found on PATH"
        cmd = [gcc, "-O3", "-march=native", "-ffast-math", "-shared", "-fopenmp", src, "-o", dll, "-lm"]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"gcc failed:\n{proc.stderr}")
        self._dll_dir = os.add_dll_directory(os.path.dirname(gcc)) if hasattr(os, "add_dll_directory") else None
        self._dll_path = dll
        self.lib = ctypes.CDLL(dll)
        self._bind()
        self._ff_cache: Dict[int, FiniteFieldPy] = {}
        self._cur_q: int = -1
        self._sieve_cache: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._vg_cache: Dict[Tuple[int, int, int, int], Dict[str, Any]] = {}
        self._c0_cache: Dict[Tuple[int, int, int, str], Any] = {}
        self._H_cache: Dict[Tuple[int, int, int, int, str], List[int]] = {}
        self._pidx_cache: Dict[Tuple[int, int, str, Tuple[int, ...] | None], Tuple[List[int], Any]] = {}
        self._kern_cache: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

    def _bind(self) -> None:
        L = self.lib
        ip = ctypes.POINTER(ctypes.c_int)
        dp = ctypes.POINTER(ctypes.c_double)
        L.init_ff_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ip, ip, ip, ip, ip, ip]
        L.build_sieve_c.argtypes = [ctypes.c_int, ip, ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32)]
        L.build_vaughan_split_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ip, ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32), dp, dp, dp, dp, dp]
        L.build_c0_cop_all_monic_c.argtypes = [ctypes.c_int, ctypes.c_int, ip, dp, dp]
        L.eval_exp257_kernel_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ip, ctypes.c_int, ip, ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint8), dp, dp,
            ctypes.c_int, ip, dp, ctypes.c_int, dp,
        ]

    def set_q(self, q: int) -> FiniteFieldPy:
        if q not in self._ff_cache:
            self._ff_cache[q] = FiniteFieldPy(q)
        ff = self._ff_cache[q]
        if self._cur_q != q:
            self._cur_q = q
            self.lib.init_ff_c(
                q, ff.p, ff.a,
                (ctypes.c_int * (q * q))(*[ff.add[i][j] for i in range(q) for j in range(q)]),
                (ctypes.c_int * (q * q))(*[ff.sub[i][j] for i in range(q) for j in range(q)]),
                (ctypes.c_int * (q * q))(*[ff.mul[i][j] for i in range(q) for j in range(q)]),
                (ctypes.c_int * q)(*ff.inv),
                (ctypes.c_int * q)(*ff.neg),
                (ctypes.c_int * q)(*ff.tr),
            )
        return ff

    def get_sieve(self, q: int, max_d: int) -> Dict[str, Any]:
        for (cq, cm), sv in list(self._sieve_cache.items()):
            if cq == q and cm >= max_d:
                return sv
        self.set_q(q)
        q_pows = [q ** d for d in range(max_d + 3)]
        tot = 2 * q_pows[max_d]
        irr = (ctypes.c_uint8 * tot)()
        mu = (ctypes.c_int8 * tot)()
        lam = (ctypes.c_int32 * tot)()
        c_qp = (ctypes.c_int * len(q_pows))(*q_pows)
        self.lib.build_sieve_c(max_d, c_qp, irr, mu, lam)
        sv = {"q_pows": q_pows, "c_qp": c_qp, "irr": irr, "mu": mu, "lam": lam, "max_d": max_d}
        self._sieve_cache[(q, max_d)] = sv
        return sv

    def get_vaughan_weights(self, q: int, Y: int, U: int, V: int) -> Dict[str, Any]:
        key = (q, Y, U, V)
        if key in self._vg_cache:
            return self._vg_cache[key]
        sv = self.get_sieve(q, max(Y, U + V, 4))
        nY = sv["q_pows"][Y]
        w_II = (ctypes.c_double * nY)()
        w_cII1 = (ctypes.c_double * nY)()
        w_1lam = (ctypes.c_double * nY)()
        c_II = (ctypes.c_double * (2 * nY))()
        max_err = ctypes.c_double(0.0)
        self.lib.build_vaughan_split_c(Y, U, V, sv["c_qp"], sv["mu"], sv["lam"], w_II, w_cII1, w_1lam, c_II, ctypes.byref(max_err))
        res = {"w_II": w_II, "w_cII1": w_cII1, "w_1lam": w_1lam, "c_II": c_II, "max_err": float(max_err.value)}
        self._vg_cache[key] = res
        return res

    def get_c0_cop_all_monic(self, q: int, d1: int, m2: int, w2_ptr: Any, w2_tag: str) -> Any:
        key = (q, d1, m2, w2_tag)
        if key in self._c0_cache:
            return self._c0_cache[key]
        sv = self.get_sieve(q, max(d1, m2, 4))
        c0 = (ctypes.c_double * sv["q_pows"][d1])()
        self.lib.build_c0_cop_all_monic_c(d1, m2, sv["c_qp"], w2_ptr, c0)
        self._c0_cache[key] = c0
        return c0

    def get_H_cached(self, ff: FiniteFieldPy, sv: Dict[str, Any], n: int, d1: int, d2: int, h_mode: str) -> List[int]:
        key = (ff.q, n, d1, d2, h_mode)
        if key not in self._H_cache:
            self._H_cache[key] = make_H_by_mode(ff, sv, n, d1, d2, h_mode)
        return self._H_cache[key]

    def get_p_indices_cached(self, ff: FiniteFieldPy, sv: Dict[str, Any], q: int, d: int, p_mode: str, H: List[int] | None) -> Tuple[List[int], Any]:
        h_key = tuple(H) if (H is not None and p_mode == "M_copH") else None
        key = (q, d, p_mode, h_key)
        if key not in self._pidx_cache:
            lst = select_p_indices(ff, sv, q, d, p_mode, H)
            self._pidx_cache[key] = (lst, (ctypes.c_int * len(lst))(*lst))
        return self._pidx_cache[key]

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
        try:
            self._tmpdir_obj.cleanup()
        except Exception:
            shutil.rmtree(self._tmpdir, ignore_errors=True)


def select_p_indices(ff: FiniteFieldPy, sv: Dict[str, Any], q: int, d1: int, p_mode: str, H: Sequence[int] | None) -> List[int]:
    cd1 = sv["q_pows"][d1]
    if p_mode == "R1_d2":
        return [next(i for i in range(cd1) if sv["irr"][cd1 + i] == 1)]
    if p_mode == "M_copH":
        assert H is not None
        return [i for i in range(cd1) if len(ff.poly_gcd(ff.monic_to_coeffs(d1, i), H)) == 1]
    return list(range(cd1))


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
                    H[0] = c0; H[1] = c1
                    if n >= 4: H[2] = c2
                    H[n - 1] = c_hi; H[n] = two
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


def make_H_by_mode(ff: FiniteFieldPy, sv: Dict[str, Any], n: int, d1: int, d2: int, h_mode: str) -> List[int]:
    if h_mode == "H_nw":
        return make_nonwild_goldbach_H(ff, n, max(d1, d2))
    if h_mode == "H_sq":
        return make_sq_goldbach_H(ff, sv, n)
    return make_wild_goldbach_H(ff, n)


def run_exp257_kernel(
    eng: B132Engine, q: int, n: int, d1: int, d2: int,
    h_mode: str, p_mode: str, U_v: int, V_v: int,
    weight_mode: int = 0, cut_mode: int = 0, x_filter_mode: int = 0, dual_mode: int = 2, flags: int = 15,
) -> Dict[str, Any]:
    ckey = (q, n, d1, d2, h_mode, p_mode, U_v, V_v, weight_mode, cut_mode, x_filter_mode, dual_mode, flags)
    if ckey in eng._kern_cache:
        return dict(eng._kern_cache[ckey])
    ff = eng.set_q(q)
    y2, m_deg = n - d2, n - d1 - d2
    sv = eng.get_sieve(q, max(n - d1, y2, d1, d2, 4))
    vg2 = eng.get_vaughan_weights(q, y2, U_v, V_v)
    H = eng.get_H_cached(ff, sv, n, d1, d2, h_mode)
    A1, cA = eng.get_p_indices_cached(ff, sv, q, d1, p_mode, H)
    B1, _ = eng.get_p_indices_cached(ff, sv, q, d2, "R1_d2", None)
    w2p, w2t = (vg2["w_II"], f"wII_U{U_v}V{V_v}") if weight_mode == 0 else (vg2["w_cII1"], f"wcII1_U{U_v}V{V_v}")
    c0_all = eng.get_c0_cop_all_monic(q, d1, y2, w2p, w2t)
    c0_A = (ctypes.c_double * len(A1))(*[float(c0_all[idx]) for idx in A1])

    out_m = (ctypes.c_double * 128)()
    eng.lib.eval_exp257_kernel_c(
        n, d1, d2, U_v, V_v, weight_mode, cut_mode, x_filter_mode, dual_mode, flags,
        (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"],
        sv["mu"], sv["lam"], sv["irr"], vg2["c_II"], w2p,
        len(A1), cA, c0_A, B1[0], out_m,
    )

    R0 = max(1e-30, float(out_m[0]))
    trA4 = float(out_m[21]); dtr4 = max(1e-30, trA4)
    trAN4 = float(out_m[53]); dtrn4 = max(1e-30, trAN4)
    np_ok = bool(float(out_m[44]) > 0.5)
    xi_mx_ok = bool(float(out_m[70]) > 0.5)
    xi_mx_s46 = bool(float(out_m[71]) > 0.5)
    xi_np_ok = bool(float(out_m[90]) > 0.5)

    res = {
        "q": q, "n": n, "d1": d1, "d2": d2, "m": m_deg, "m2": y2, "U": U_v, "V": V_v,
        "tgt": h_mode, "weight_mode": weight_mode, "cut_mode": cut_mode, "xfm": x_filter_mode,
        "R0": R0,
        "Vcop_max_R0": float(out_m[1]) / R0, "Vcop_nz_R0": float(out_m[2]) / R0,
        "c2_dmaxM_R0": float(out_m[3]) / R0, "c2_dmeanM_R0": float(out_m[4]) / R0, "c2_doffM_R0": float(out_m[5]) / R0,
        "c2_opM_R0": float(out_m[6]) / R0, "c2_opA_R0": float(out_m[7]) / R0,
        "c2_AS4_R0": float(out_m[8]) / R0, "c2_AS6_R0": float(out_m[9]) / R0,
        "c2_AS8_R0": float(out_m[10]) / R0, "c2_offF_R0": float(out_m[11]) / R0,
        "c2_absAS4_R0": float(out_m[12]) / R0, "c2_absopA_R0": float(out_m[13]) / R0,
        "dx": int(round(float(out_m[14]))), "dy": int(round(float(out_m[15]))), "side": int(round(float(out_m[16]))),
        "nx": int(round(float(out_m[17]))), "n_act": int(round(float(out_m[18]))), "best_xi": int(round(float(out_m[19]))),
        "norm_sq": float(out_m[20]),
        "trA4": trA4, "X2cyc_frac": float(out_m[22]) / dtr4, "X3dist_frac": float(out_m[23]) / dtr4,
        "X4dist_frac": float(out_m[24]) / dtr4, "B_Kpair_tr4": float(out_m[25]) / dtr4,
        "c2_X23row_R0": float(out_m[26]) / R0, "trA6": float(out_m[27]),
        "c2_Cat_row_R0": float(out_m[28]) / R0, "c2_C6_R3_R0": float(out_m[29]) / R0,
        "c2_C6_RK2_R0": float(out_m[30]) / R0, "c2_C6_K3_R0": float(out_m[31]) / R0,
        "c2_C6_bd_R0": float(out_m[32]) / R0, "C6_K3_tr6": float(out_m[33]) / max(1e-30, float(out_m[27])),
        "p4_ok": bool(float(out_m[38]) > 0.5),
        "B_S2_tr4": float(out_m[34]) / dtr4 if float(out_m[38]) > 0.5 else 0.0,
        "B_Kpneq_tr4": float(out_m[35]) / dtr4 if float(out_m[38]) > 0.5 else 0.0,
        "B_GAN_tr4": float(out_m[36]) / dtr4 if float(out_m[38]) > 0.5 else 0.0,
        "p_abs_ok": bool(float(out_m[39]) > 0.5),
        "P_abs_tr4": float(out_m[37]) / dtr4 if float(out_m[39]) > 0.5 else 0.0,
        "kp_crt_ok": bool(float(out_m[42]) > 0.5),
        "B_Kpneq_cop_tr4": float(out_m[40]) / dtr4 if float(out_m[42]) > 0.5 else 0.0,
        "B_Kpneq_ncop_tr4": float(out_m[41]) / dtr4 if float(out_m[42]) > 0.5 else 0.0,
        "c2_P1eq_bd_R0": float(out_m[77]) / R0,
        # Dual N_P
        "np_ok": np_ok,
        "c2_dmaxN_R0": float(out_m[45]) / R0 if np_ok else 0.0,
        "c2_dmeanN_R0": float(out_m[46]) / R0 if np_ok else 0.0,
        "c2_opN_R0": float(out_m[47]) / R0 if np_ok else 0.0,
        "c2_opAN_R0": float(out_m[48]) / R0 if np_ok else 0.0,
        "c2_ANS4_R0": float(out_m[49]) / R0 if np_ok else 0.0,
        "c2_ANS6_R0": float(out_m[50]) / R0 if np_ok else 0.0,
        "c2_ANS8_R0": float(out_m[51]) / R0 if np_ok else 0.0,
        "c2_ANF_R0": float(out_m[52]) / R0 if np_ok else 0.0,
        "trAN4": trAN4,
        "N2cyc_frac": float(out_m[54]) / dtrn4 if np_ok else 0.0,
        "N3dist_frac": float(out_m[55]) / dtrn4 if np_ok else 0.0,
        "N4dist_frac": float(out_m[56]) / dtrn4 if np_ok else 0.0,
        "BN_Kpair_tr4": float(out_m[57]) / dtrn4 if np_ok else 0.0,
        "c2_NX23_R0": float(out_m[58]) / R0 if np_ok else 0.0,
        "trAN6": float(out_m[59]),
        "c2_NCat_R0": float(out_m[60]) / R0 if np_ok else 0.0,
        "c2_NC6bd_R0": float(out_m[61]) / R0 if np_ok else 0.0,
        "best_xi_N": int(round(float(out_m[64]))) if np_ok else 0,
        # Primal xi-Parseval & Variance
        "xi_mx_ok": xi_mx_ok, "xi_mx_s46": xi_mx_s46,
        "c2_X23_mx_R0": float(out_m[72]) / R0 if xi_mx_ok else 0.0,
        "c2_X23_mn_R0": float(out_m[73]) / R0 if xi_mx_ok else 0.0,
        "c2_X23_var_R0": float(out_m[74]) / R0 if xi_mx_ok else 0.0,
        "c2_X23_l2v_R0": float(out_m[75]) / R0 if xi_mx_ok else 0.0,
        "c2_X23_p1eq_R0": float(out_m[76]) / R0 if xi_mx_ok else 0.0,
        "c2_X23_deq_R0": float(out_m[78]) / R0 if xi_mx_ok else 0.0,
        "c2_X23_pn_mn_R0": float(out_m[79]) / R0 if xi_mx_ok else 0.0,
        "c2_X23_pn_l2v_R0": float(out_m[80]) / R0 if xi_mx_ok else 0.0,
        "c2_Cat_mx_R0": float(out_m[81]) / R0 if xi_mx_ok else 0.0,
        "c2_Cat_l2v_R0": float(out_m[82]) / R0 if xi_mx_ok else 0.0,
        "c2_AS4_mx_R0": float(out_m[83]) / R0 if xi_mx_s46 else 0.0,
        "c2_AS4_l2v_R0": float(out_m[84]) / R0 if xi_mx_s46 else 0.0,
        "c2_AS6_mx_R0": float(out_m[85]) / R0 if xi_mx_s46 else 0.0,
        "c2_AS6_l2v_R0": float(out_m[86]) / R0 if xi_mx_s46 else 0.0,
        "parseval_var_err": float(out_m[87]) if xi_mx_ok else 0.0,
        # Dual xi-Parseval
        "xi_np_ok": xi_np_ok,
        "c2_NX23_mx_R0": float(out_m[92]) / R0 if xi_np_ok else 0.0,
        "c2_NX23_mn_R0": float(out_m[93]) / R0 if xi_np_ok else 0.0,
        "c2_NX23_l2v_R0": float(out_m[94]) / R0 if xi_np_ok else 0.0,
        "c2_NCat_mx_R0": float(out_m[95]) / R0 if xi_np_ok else 0.0,
        "c2_NCat_l2v_R0": float(out_m[96]) / R0 if xi_np_ok else 0.0,
        "c2_ANS4_mx_R0": float(out_m[97]) / R0 if xi_np_ok else 0.0,
        "c2_ANS4_l2v_R0": float(out_m[98]) / R0 if xi_np_ok else 0.0,
        "c2_ANS6_mx_R0": float(out_m[99]) / R0 if xi_np_ok else 0.0,
        "c2_ANS6_l2v_R0": float(out_m[100]) / R0 if xi_np_ok else 0.0,
    }
    eng._kern_cache[ckey] = dict(res)
    return res


# ---------------------------------------------------------------------------
# Section 3: Part 0 Exact Symbolic Audits & Finite-Field Ledger
# ---------------------------------------------------------------------------

def exact_qcyc_char(ff: FiniteFieldPy, a_coeffs: Sequence[int], b_coeffs: Sequence[int], m_deg: int) -> Tuple[Fraction, ...]:
    dot = 0
    for k in range(m_deg):
        av = a_coeffs[k] if k < len(a_coeffs) else 0
        bv = b_coeffs[k] if k < len(b_coeffs) else 0
        if av and bv:
            dot = ff.add[dot][ff.mul[av][bv]]
    vec = [Fraction(0)] * ff.p
    vec[ff.tr[dot]] = Fraction(1)
    return tuple(vec)


def qcyc_add(x: Tuple[Fraction, ...], y: Tuple[Fraction, ...]) -> Tuple[Fraction, ...]:
    return tuple(a + b for a, b in zip(x, y))


def qcyc_sub(x: Tuple[Fraction, ...], y: Tuple[Fraction, ...]) -> Tuple[Fraction, ...]:
    return tuple(a - b for a, b in zip(x, y))


def qcyc_mul(x: Tuple[Fraction, ...], y: Tuple[Fraction, ...], p: int) -> Tuple[Fraction, ...]:
    res = [Fraction(0)] * p
    for i, a in enumerate(x):
        if a:
            for j, b in enumerate(y):
                if b:
                    res[(i + j) % p] += a * b
    return tuple(res)


def qcyc_conj(x: Tuple[Fraction, ...], p: int) -> Tuple[Fraction, ...]:
    return tuple(x[(-k) % p] for k in range(p))


def qcyc_to_real(x: Tuple[Fraction, ...]) -> Fraction:
    return x[0] - x[1] if len(x) > 1 else x[0]


def qcyc_is_real(x: Tuple[Fraction, ...]) -> bool:
    return len(set(x[1:])) <= 1 if len(x) > 1 else True


def qcyc_norm2_q3(x: Tuple[Fraction, ...], p: int) -> Fraction:
    prod = qcyc_mul(x, qcyc_conj(x, p), p)
    assert qcyc_is_real(prod)
    return qcyc_to_real(prod)


def qcyc_eq(x: Tuple[Fraction, ...], y: Tuple[Fraction, ...]) -> bool:
    return len({a - b for a, b in zip(x, y)}) == 1


def qcyc_scale(s: Fraction, x: Tuple[Fraction, ...]) -> Tuple[Fraction, ...]:
    return tuple(s * a for a in x)


def exact_qcyc_dual_and_l2v_audit(eng: B132Engine, q: int, n: int, d1: int, d2: int, U_v: int, V_v: int, wm: int) -> Dict[str, Any]:
    ff = eng.set_q(q)
    p = ff.p
    m2, m_deg = n - d2, n - d1 - d2
    sv = eng.get_sieve(q, max(n - d1, m2, d1, d2, 4))
    vg2 = eng.get_vaughan_weights(q, m2, U_v, V_v)
    H = eng.get_H_cached(ff, sv, n, d1, d2, "H_nw")
    A1, _ = eng.get_p_indices_cached(ff, sv, q, d1, "M_copH", H)
    B1, _ = eng.get_p_indices_cached(ff, sv, q, d2, "R1_d2", None)
    Bc = ff.monic_to_coeffs(d2, B1[0])
    qp = sv["q_pows"]; cr = qp[m_deg]

    da = U_v + 1; db = m2 - da
    d_opt = min(m_deg, m2 // 2)
    side = 0 if da <= d_opt else 1
    dx, dy = (da, db) if side == 0 else (db, da)

    c_II_q = {d: [Fraction(round(float(vg2["c_II"][qp[d] + idx]))) for idx in range(qp[d])] for d in (da, db)}
    lam_q = [Fraction(int(sv["lam"][qp[db] + idx])) for idx in range(qp[db])]
    r_polys = [[ff.neg[rc[k] if k < len(rc) else 0] for k in range(m_deg)] + [1]
               for rc in (ff.deg_lt_to_coeffs(m_deg, ri) for ri in range(cr))]
    act_P: List[List[int]] = []
    hits_by_q2: Dict[int, List[Tuple[int, int]]] = {}
    for ai in A1:
        Pc = ff.monic_to_coeffs(d1, ai)
        g, s, _ = ff.poly_xgcd(Pc, Bc)
        if len(g) != 1:
            continue
        u = len(act_P); act_P.append(Pc)
        _, q1_0 = ff.poly_divmod(ff.poly_mul(H, s), Bc)
        q1p_0, _ = ff.poly_divmod(ff.poly_sub(H, ff.poly_mul(Pc, q1_0)), Bc)
        for ri in range(cr):
            q2i = ff.coeffs_to_idx(ff.poly_sub(q1p_0, ff.poly_mul(Pc, r_polys[ri])), m2)
            hits_by_q2.setdefault(q2i, []).append((u, ri))

    nu = len(act_P)
    act_ix = [ix for ix in range(qp[dx]) if (c_II_q[da][ix] if side == 0 else (Fraction(1) if wm == 1 else lam_q[ix])) != 0]
    nx = len(act_ix)
    inv_m2 = Fraction(1, m2)
    zero = (Fraction(0),) * p

    ku_hits: List[List[List[Tuple[Fraction, int]]]] = [[[] for _ in range(nu)] for _ in range(nx)]
    for k, ix in enumerate(act_ix):
        xc = ff.monic_to_coeffs(dx, ix)
        for iy in range(qp[dy]):
            yw = (Fraction(1) if wm == 1 else lam_q[iy]) if side == 0 else c_II_q[da][iy]
            if yw == 0:
                continue
            q2i = ff.coeffs_to_idx(ff.poly_mul(xc, ff.monic_to_coeffs(dy, iy)), m2)
            wt = -inv_m2 * yw
            for u, ri in hits_by_q2.get(q2i, []):
                ku_hits[k][u].append((wt, ri))

    def build_GMN(xi_idx: int) -> Tuple[Any, Any, Any]:
        xi_c = ff.deg_lt_to_coeffs(m_deg, xi_idx)
        G = [[zero] * nu for _ in range(nx)]
        for k in range(nx):
            for u in range(nu):
                acc = zero
                for wt, ri in ku_hits[k][u]:
                    acc = qcyc_add(acc, qcyc_scale(wt, exact_qcyc_char(ff, r_polys[ri], xi_c, m_deg)))
                G[k][u] = acc
        M = [[zero] * nx for _ in range(nx)]
        for i in range(nx):
            for j in range(nx):
                acc = zero
                for u in range(nu):
                    acc = qcyc_add(acc, qcyc_mul(G[i][u], qcyc_conj(G[j][u], p), p))
                M[i][j] = acc
        N = [[zero] * nu for _ in range(nu)]
        for u in range(nu):
            for v in range(nu):
                acc = zero
                for i in range(nx):
                    acc = qcyc_add(acc, qcyc_mul(qcyc_conj(G[i][u], p), G[i][v], p))
                N[u][v] = acc
        return G, M, N

    def mat_mul(A: Any, B: Any) -> Any:
        r, c = len(A), len(B[0])
        m_i = len(B)
        return [[sum((qcyc_mul(A[i][k], B[k][j], p) for k in range(m_i)), zero) for j in range(c)] for i in range(r)]

    def qcyc_sum(lst: Sequence[Tuple[Fraction, ...]]) -> Tuple[Fraction, ...]:
        acc = zero
        for x in lst:
            acc = qcyc_add(acc, x)
        return acc

    def mat_mul_fast(A: Any, B: Any) -> Any:
        r, c, mi = len(A), len(B[0]), len(B)
        out = [[zero] * c for _ in range(r)]
        for i in range(r):
            for j in range(c):
                acc = zero
                for k in range(mi):
                    acc = qcyc_add(acc, qcyc_mul(A[i][k], B[k][j], p))
                out[i][j] = acc
        return out

    G, M, N = build_GMN(1 if cr > 1 else 0)
    M2 = mat_mul_fast(M, M); N2 = mat_mul_fast(N, N)
    M3 = mat_mul_fast(M2, M); N3 = mat_mul_fast(N2, N)
    trM2 = qcyc_sum([M2[i][i] for i in range(nx)]); trN2 = qcyc_sum([N2[u][u] for u in range(nu)])
    trM3 = qcyc_sum([M3[i][i] for i in range(nx)]); trN3 = qcyc_sum([N3[u][u] for u in range(nu)])
    trM4 = qcyc_sum([qcyc_mul(M2[i][j], M2[j][i], p) for i in range(nx) for j in range(nx)])
    trN4 = qcyc_sum([qcyc_mul(N2[u][v], N2[v][u], p) for u in range(nu) for v in range(nu)])
    dual_tr_ok = qcyc_eq(trM2, trN2) and qcyc_eq(trM3, trN3) and qcyc_eq(trM4, trN4)

    AN = [[zero if u == v else N[u][v] for v in range(nu)] for u in range(nu)]
    AN2 = mat_mul_fast(AN, AN)
    an_k_ok = True
    for u in range(nu):
        for v in range(nu):
            if u == v: continue
            rhs = qcyc_sub(N2[u][v], qcyc_mul(qcyc_add(N[u][u], N[v][v]), AN[u][v], p))
            if not qcyc_eq(AN2[u][v], rhs):
                an_k_ok = False

    an_rrow_ok = True
    an_x1eq_bd_ok = True
    for u in range(nu):
        lhs = qcyc_sub(N2[u][u], qcyc_mul(N[u][u], N[u][u], p))
        if not qcyc_eq(lhs, AN2[u][u]):
            an_rrow_ok = False
        r_x1eq = zero; r_x1neq = zero
        for i in range(nx):
            giu2 = qcyc_mul(G[i][u], qcyc_conj(G[i][u], p), p)
            r_x1eq = qcyc_add(r_x1eq, qcyc_mul(giu2, qcyc_sub(M[i][i], giu2), p))
            for j in range(nx):
                if i == j: continue
                term = qcyc_mul(qcyc_conj(G[i][u], p), G[j][u], p)
                inner = qcyc_sub(M[i][j], qcyc_mul(G[i][u], qcyc_conj(G[j][u], p), p))
                r_x1neq = qcyc_add(r_x1neq, qcyc_mul(term, inner, p))
        if not qcyc_eq(AN2[u][u], qcyc_add(r_x1eq, r_x1neq)):
            an_rrow_ok = False
        if p == 3:
            dmaxM = max(qcyc_to_real(M[i][i]) for i in range(nx))
            if qcyc_to_real(r_x1eq) > dmaxM * qcyc_to_real(N[u][u]):
                an_x1eq_bd_ok = False

    # Dual & Primal xi-Parseval + Var_xi == q^m sum_{Delta!=0} R_Delta^2
    an_parseval_ok = True
    xi_var_id_ok = True
    rdelta0_split_ok = True
    p1eq_d0_bd_ok = True
    an_kpair_ok = an_cat_c6_ok = bkpair_crt_ok = True
    if cr <= 9:
        RN_by_xi: List[List[Fraction]] = [[] for _ in range(cr)]
        RM_by_xi: List[List[Fraction]] = [[] for _ in range(cr)]
        for xit in range(cr):
            _, Mx, Nx = build_GMN(xit)
            for u in range(nu):
                acc = zero
                for v in range(nu):
                    if u != v: acc = qcyc_add(acc, qcyc_mul(Nx[u][v], qcyc_conj(Nx[u][v], p), p))
                RN_by_xi[xit].append(qcyc_to_real(acc))
            for i in range(nx):
                acc = zero
                for j in range(nx):
                    if i != j: acc = qcyc_add(acc, qcyc_mul(Mx[i][j], qcyc_conj(Mx[i][j], p), p))
                RM_by_xi[xit].append(qcyc_to_real(acc))

        # Verify RN Parseval and l2v
        for u in range(nu):
            sum_rn = sum(RN_by_xi[xit][u] for xit in range(cr))
            d0_n = Fraction(0)
            for i1 in range(nx):
                for w1, r1 in ku_hits[i1][u]:
                    for i2 in range(nx):
                        for w3, r3 in ku_hits[i2][u]:
                            for v in range(nu):
                                if v == u: continue
                                for w2, r2 in ku_hits[i1][v]:
                                    for w4, r4 in ku_hits[i2][v]:
                                        if all(ff.sub[r_polys[r1][kk]][r_polys[r2][kk]] == ff.sub[r_polys[r3][kk]][r_polys[r4][kk]] for kk in range(m_deg)):
                                            d0_n += w1 * w2 * w3 * w4
            if sum_rn != Fraction(cr) * d0_n:
                an_parseval_ok = False
            var_n = sum((RN_by_xi[xit][u] - d0_n) ** 2 for xit in range(cr))
            if any((RN_by_xi[xit][u] - d0_n) ** 2 > var_n for xit in range(cr)):
                an_parseval_ok = False

        # Verify Var_xi(RM) == cr * sum_{Delta!=0} R_Delta^2 and R_{Delta=0} split into P1=P2 + deq + (P1!=P2, R1!=R2)
        for i in range(nx):
            mean_m = sum(RM_by_xi[xit][i] for xit in range(cr)) / Fraction(cr)
            var_m = sum((RM_by_xi[xit][i] - mean_m) ** 2 for xit in range(cr))
            r_delta = {del_idx: Fraction(0) for del_idx in range(cr)}
            r_p1eq_d0 = Fraction(0); r_deq_d0 = Fraction(0); r_pn_d0 = Fraction(0)
            for u1 in range(nu):
                for w1, r1 in ku_hits[i][u1]:
                    for u2 in range(nu):
                        for w3, r3 in ku_hits[i][u2]:
                            for j in range(nx):
                                if j == i: continue
                                for w2, r2 in ku_hits[j][u1]:
                                    for w4, r4 in ku_hits[j][u2]:
                                        del_c = [ff.sub[ff.sub[r_polys[r1][kk]][r_polys[r2][kk]]][
                                                        ff.sub[r_polys[r3][kk]][r_polys[r4][kk]]] for kk in range(m_deg)]
                                        del_idx = ff.coeffs_to_idx(del_c, m_deg)
                                        prod_w = w1 * w2 * w3 * w4
                                        r_delta[del_idx] += prod_w
                                        if del_idx == 0:
                                            if u1 == u2:
                                                r_p1eq_d0 += prod_w
                                            elif r1 == r2:
                                                r_deq_d0 += prod_w
                                            else:
                                                r_pn_d0 += prod_w
            if r_delta[0] != mean_m or (r_p1eq_d0 + r_deq_d0 + r_pn_d0) != r_delta[0]:
                rdelta0_split_ok = False
            sum_dnz2 = sum(r_delta[d] ** 2 for d in range(1, cr))
            if var_m != Fraction(cr) * sum_dnz2:
                xi_var_id_ok = False
            if p == 3:
                _, M0, N0 = build_GMN(0) # check dmaxN * M_{Delta=0}
                # exact Delta=0 M_X[i,i] and dmax(N_P) average over xi
                d0_Mii = sum(w1 * w2 for u in range(nu) for w1, r1 in ku_hits[i][u] for w2, r2 in ku_hits[i][u] if r1 == r2)
                dmaxN_xi = max(sum(w1 * w2 for k in range(nx) for w1, r1 in ku_hits[k][u] for w2, r2 in ku_hits[k][u] if r1 == r2) for u in range(nu))
                # Wait: R_{P1=P2}(xi) <= dmaxN(xi) * M(xi) holds pointwise in xi, hence average!
                if r_p1eq_d0 > sum(max(qcyc_to_real(Nx[u][u]) for u in range(nu)) * qcyc_to_real(Mx[i][i]) for _, Mx, Nx in [build_GMN(xit) for xit in range(cr)]) / Fraction(cr):
                    p1eq_d0_bd_ok = False

    if p == 3:
        # Dual A_N B_{Kpair}, Cat, C_6, Schatten-3
        trAN4_q = sum((qcyc_norm2_q3(AN2[u][v], p) for u in range(nu) for v in range(nu)), Fraction(0))
        n2cyc_q = sum((qcyc_norm2_q3(AN[u][v], p) ** 2 for u in range(nu) for v in range(nu) if u != v), Fraction(0))
        n3dist_q = Fraction(2) * (sum((qcyc_norm2_q3(AN2[u][u], p) for u in range(nu)), Fraction(0)) - n2cyc_q)
        n4dist_q = trAN4_q - n2cyc_q - n3dist_q
        bn_kp = sum((qcyc_norm2_q3(AN2[u][v], p) for u in range(nu) for v in range(nu) if u != v), Fraction(0))
        an_kpair_ok = (bn_kp == n4dist_q + Fraction(1, 2) * n3dist_q)

        AN3 = mat_mul_fast(AN2, AN)
        trAN6_q = sum((qcyc_norm2_q3(AN3[u][v], p) for u in range(nu) for v in range(nu)), Fraction(0))
        row_n = [qcyc_to_real(AN2[u][u]) for u in range(nu)]
        tcat_n = Fraction(2) * sum((r ** 3 for r in row_n), Fraction(0)) + Fraction(3) * sum(
            (qcyc_norm2_q3(AN[u][v], p) * row_n[u] * row_n[v] for u in range(nu) for v in range(nu) if u != v), Fraction(0))
        nc6_r3 = sum((r ** 3 for r in row_n), Fraction(0))
        nc6_rk2 = Fraction(3) * sum((row_n[u] * qcyc_norm2_q3(AN2[u][v], p) for u in range(nu) for v in range(nu) if u != v), Fraction(0))
        KN_off = [[zero if u == v else AN2[u][v] for v in range(nu)] for u in range(nu)]
        nc6_k3_c = zero
        for u in range(nu):
            for v in range(nu):
                if u == v: continue
                for w in range(nu):
                    if w == u or w == v: continue
                    nc6_k3_c = qcyc_add(nc6_k3_c, qcyc_mul(qcyc_mul(KN_off[u][v], KN_off[v][w], p), KN_off[w][u], p))
        nc6_k3 = qcyc_to_real(nc6_k3_c)
        an_cat_c6_ok = (tcat_n <= Fraction(5) * sum((r ** 3 for r in row_n), Fraction(0))) and (trAN6_q == nc6_r3 + nc6_rk2 + nc6_k3) and (nc6_k3 * nc6_k3 <= bn_kp ** 3)

        # Primal B_{Kpair} CRT gcd(P1, P2)=1 vs >1 split
        A = [[zero if i == j else M[i][j] for j in range(nx)] for i in range(nx)]
        A2 = mat_mul_fast(A, A)
        DN_q = [qcyc_to_real(N[u][u]) for u in range(nu)]
        b_kp_tot = Fraction(0); b_s2_q = Fraction(0); b_kp_cop_q = Fraction(0); b_kp_ncop_q = Fraction(0)
        b_kp_exact_sum = Fraction(0)
        for i in range(nx):
            for j in range(nx):
                if i == j: continue
                b_kp_tot += qcyc_norm2_q3(A2[i][j], p)
                s2ij = zero
                for u in range(nu):
                    c2 = DN_q[u] - qcyc_norm2_q3(G[i][u], p) - qcyc_norm2_q3(G[j][u], p)
                    s2ij = qcyc_add(s2ij, qcyc_scale(c2, qcyc_mul(G[i][u], qcyc_conj(G[j][u], p), p)))
                kp_cop = zero; kp_ncop = zero
                for u1 in range(nu):
                    for u2 in range(nu):
                        if u1 == u2: continue
                        inner = qcyc_sub(N[u1][u2], qcyc_add(qcyc_mul(qcyc_conj(G[i][u1], p), G[i][u2], p),
                                                             qcyc_mul(qcyc_conj(G[j][u1], p), G[j][u2], p)))
                        term = qcyc_mul(qcyc_mul(G[i][u1], inner, p), qcyc_conj(G[j][u2], p), p)
                        if len(ff.poly_gcd(act_P[u1], act_P[u2])) == 1:
                            kp_cop = qcyc_add(kp_cop, term)
                        else:
                            kp_ncop = qcyc_add(kp_ncop, term)
                if not qcyc_eq(A2[i][j], qcyc_add(s2ij, qcyc_add(kp_cop, kp_ncop))):
                    bkpair_crt_ok = False
                b_kp_exact_sum += qcyc_norm2_q3(qcyc_add(s2ij, qcyc_add(kp_cop, kp_ncop)), p)
        if b_kp_tot != b_kp_exact_sum:
            bkpair_crt_ok = False

    return {
        "dual_tr_ok": dual_tr_ok, "an_k_ok": an_k_ok, "an_rrow_ok": an_rrow_ok,
        "an_x1eq_bd_ok": an_x1eq_bd_ok, "an_parseval_ok": an_parseval_ok,
        "xi_var_id_ok": xi_var_id_ok, "rdelta0_split_ok": rdelta0_split_ok,
        "p1eq_d0_bd_ok": p1eq_d0_bd_ok, "an_kpair_ok": an_kpair_ok,
        "an_cat_c6_ok": an_cat_c6_ok, "bkpair_crt_ok": bkpair_crt_ok,
    }


def exact_noDeg1_and_clique_audit(eng: B132Engine) -> Dict[str, Any]:
    """Exact Q verification of:
    1) w_II = w_{noDeg1} + w_{hasDeg1} partition on n=8(3,3)U1 & n=10(3,3)U3;
    2) (T - alpha) moment-curve lemma: R_1(alpha) == Q_1'(alpha) / P(alpha) for all X with (T-alpha)|X;
    3) (b_1) coset multiplicity q^{m - d_X} when d_X < m (n=10(3,3) U=1,V=4).
    """
    part_ok = True
    clique_ok = True
    coset_ok = True
    for q in (3, 5):
        ff = eng.set_q(q)
        for n, d1, d2, U, V in ((8, 3, 3, 1, 2), (10, 3, 3, 3, 2)):
            m2 = n - d2
            sv = eng.get_sieve(q, max(n - d1, m2, 4))
            vg = eng.get_vaughan_weights(q, m2, U, V)
            da = U + 1; db = m2 - da
            deg1_polys = [ff.monic_to_coeffs(1, i) for i in range(q)]
            rec_tot = [Fraction(0)] * sv["q_pows"][m2]
            rec_nd1 = [Fraction(0)] * sv["q_pows"][m2]
            rec_hd1 = [Fraction(0)] * sv["q_pows"][m2]
            for ia in range(sv["q_pows"][da]):
                cv = Fraction(round(float(vg["c_II"][sv["q_pows"][da] + ia])))
                if cv == 0: continue
                ac = ff.monic_to_coeffs(da, ia)
                hd1 = any(ff.poly_divmod(ac, p1)[1] == [] for p1 in deg1_polys)
                for ib in range(sv["q_pows"][db]):
                    lv = Fraction(int(sv["lam"][sv["q_pows"][db] + ib]))
                    if lv == 0: continue
                    qi = ff.coeffs_to_idx(ff.poly_mul(ac, ff.monic_to_coeffs(db, ib)), m2)
                    rec_tot[qi] += cv * lv
                    if hd1: rec_hd1[qi] += cv * lv
                    else:   rec_nd1[qi] += cv * lv
            for qi in range(sv["q_pows"][m2]):
                if Fraction(round(float(vg["w_II"][qi]) * (-m2))) != rec_tot[qi] or rec_tot[qi] != rec_nd1[qi] + rec_hd1[qi]:
                    part_ok = False

        # Moment-curve lemma on n=8(3,3)U1: for alpha in F_q, P(alpha)!=0, all X=(T-alpha)(T-beta) yield SAME R_1(alpha)
        sv8 = eng.get_sieve(q, 6)
        H8 = eng.get_H_cached(ff, sv8, 8, 3, 3, "H_nw")
        A8, _ = eng.get_p_indices_cached(ff, sv8, q, 3, "M_copH", H8)
        B8, _ = eng.get_p_indices_cached(ff, sv8, q, 3, "R1_d2", None)
        Bc8 = ff.monic_to_coeffs(3, B8[0])
        def eval_p(poly: Sequence[int], x0: int) -> int:
            v = 0
            for c in reversed(poly):
                v = ff.add[ff.mul[v][x0]][c]
            return v
        for ai in A8[:10]:
            Pc = ff.monic_to_coeffs(3, ai)
            g, s, _ = ff.poly_xgcd(Pc, Bc8)
            if len(g) != 1: continue
            _, q1_0 = ff.poly_divmod(ff.poly_mul(H8, s), Bc8)
            q1p_0, _ = ff.poly_divmod(ff.poly_sub(H8, ff.poly_mul(Pc, q1_0)), Bc8)
            for alpha in range(q):
                pa = eval_p(Pc, alpha)
                if pa == 0: continue
                expected_r_alpha = ff.mul[eval_p(q1p_0, alpha)][ff.inv[pa]]
                lin = [ff.neg[alpha], 1]
                for beta in range(q):
                    if beta == alpha: continue
                    Xc = ff.poly_mul(lin, [ff.neg[beta], 1])
                    gx, sx, _ = ff.poly_xgcd(Xc, Pc)
                    if len(gx) != 1: continue
                    # X Y == q1p_0 (mod P) with monic Y = T^3 + y_rem (deg y_rem < 3)
                    rhs = ff.poly_sub(q1p_0, ff.poly_mul(Xc, [0, 0, 0, 1]))
                    _, rem_q = ff.poly_divmod(ff.poly_mul(rhs, sx), Pc)
                    Yc = [rem_q[k] if k < len(rem_q) else 0 for k in range(3)] + [1]
                    if len(rem_q) > 3: continue
                    # R_1 = (q1p_0 - X Y) / P (exact!)
                    R1, rem_r = ff.poly_divmod(ff.poly_sub(q1p_0, ff.poly_mul(Xc, Yc)), Pc)
                    if rem_r or eval_p(R1, alpha) != expected_r_alpha:
                        clique_ok = False

        # Coset multiplicity q^{m - d_X} on n=10(3,3) U=1, V=4 (d_X=2, m=4 -> q^2 coset shifts b_1)
        sv10 = eng.get_sieve(q, 7)
        H10 = eng.get_H_cached(ff, sv10, 10, 3, 3, "H_nw")
        A10, _ = eng.get_p_indices_cached(ff, sv10, q, 3, "M_copH", H10)
        B10, _ = eng.get_p_indices_cached(ff, sv10, q, 3, "R1_d2", None)
        Bc10 = ff.monic_to_coeffs(3, B10[0])
        Pc0 = ff.monic_to_coeffs(3, A10[0])
        _, s10, _ = ff.poly_xgcd(Pc0, Bc10)
        _, q1_10 = ff.poly_divmod(ff.poly_mul(H10, s10), Bc10)
        q1p_10, _ = ff.poly_divmod(ff.poly_sub(H10, ff.poly_mul(Pc0, q1_10)), Bc10)
        ix_ir2 = next(i for i in range(sv10["q_pows"][2]) if sv10["irr"][sv10["q_pows"][2] + i] == 1)
        Xc2 = ff.monic_to_coeffs(2, ix_ir2)
        _, sx2, _ = ff.poly_xgcd(Xc2, Pc0)
        _, y0_rem = ff.poly_divmod(ff.poly_mul(q1p_10, sx2), Pc0)
        # All monic Y of deg 5 congruent to y0_rem mod Pc0 have Y = y0_rem + b1 * Pc0 with monic b1 of deg 2 (q^2 solutions!)
        sol_r1s = set()
        for ib1 in range(q * q):
            b1c = ff.monic_to_coeffs(2, ib1)
            Yc = [ff.add[y0_rem[k] if k < len(y0_rem) else 0][ff.poly_mul(b1c, Pc0)[k] if k < len(ff.poly_mul(b1c, Pc0)) else 0] for k in range(6)]
            R1, rem_r = ff.poly_divmod(ff.poly_sub(q1p_10, ff.poly_mul(Xc2, Yc)), Pc0)
            if rem_r:
                coset_ok = False
            sol_r1s.add(tuple(R1))
        if len(sol_r1s) != q * q:
            coset_ok = False

    return {"part_ok": part_ok, "clique_ok": clique_ok, "coset_ok": coset_ok}


def exact_qi_primal_dual_audit() -> bool:
    def qimul(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (a[0]*b[0] - a[1]*b[1], a[0]*b[1] + a[1]*b[0])
    def qiconj(a: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (a[0], -a[1])
    def qiadd(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (a[0]+b[0], a[1]+b[1])
    def qin2(a: Tuple[Fraction, Fraction]) -> Fraction:
        return a[0]*a[0] + a[1]*a[1]
    z = (Fraction(0), Fraction(0))
    G = [
        [(Fraction(1), Fraction(2)), (Fraction(-1), Fraction(1)), (Fraction(2), Fraction(0)), (Fraction(0), Fraction(-1))],
        [(Fraction(0), Fraction(-1)), (Fraction(2), Fraction(1)), (Fraction(1), Fraction(-1)), (Fraction(1), Fraction(2))],
        [(Fraction(1), Fraction(1)), (Fraction(0), Fraction(2)), (Fraction(-1), Fraction(1)), (Fraction(2), Fraction(1))],
    ]
    nx, nu = 3, 4
    M = [[sum((qimul(G[i][u], qiconj(G[j][u])) for u in range(nu)), z) for j in range(nx)] for i in range(nx)]
    N = [[sum((qimul(qiconj(G[i][u]), G[i][v]) for i in range(nx)), z) for v in range(nu)] for u in range(nu)]
    # Check both Primal A_M and Dual A_N in Q(i)
    for dim, Mat in ((nx, M), (nu, N)):
        A = [[z if i == j else Mat[i][j] for j in range(dim)] for i in range(dim)]
        A2 = [[sum((qimul(A[i][k], A[k][j]) for k in range(dim)), z) for j in range(dim)] for i in range(dim)]
        A3 = [[sum((qimul(A2[i][k], A[k][j]) for k in range(dim)), z) for j in range(dim)] for i in range(dim)]
        tr4 = sum((qin2(A2[i][j]) for i in range(dim) for j in range(dim)), Fraction(0))
        x2c = sum((qin2(A[i][j]) ** 2 for i in range(dim) for j in range(dim) if i != j), Fraction(0))
        x3d = Fraction(2) * (sum((qin2(A2[i][i]) for i in range(dim)), Fraction(0)) - x2c)
        x4d = tr4 - x2c - x3d
        bkp = sum((qin2(A2[i][j]) for i in range(dim) for j in range(dim) if i != j), Fraction(0))
        if bkp != x4d + Fraction(1, 2) * x3d:
            return False
        tr6 = sum((qin2(A3[i][j]) for i in range(dim) for j in range(dim)), Fraction(0))
        c6r3 = sum((A2[i][i][0] ** 3 for i in range(dim)), Fraction(0))
        c6rk2 = Fraction(3) * sum((A2[i][i][0] * qin2(A2[i][j]) for i in range(dim) for j in range(dim) if i != j), Fraction(0))
        Koff = [[z if i == j else A2[i][j] for j in range(dim)] for i in range(dim)]
        k3c = z
        for i in range(dim):
            for j in range(dim):
                if i == j: continue
                for k in range(dim):
                    if k == i or k == j: continue
                    k3c = qiadd(k3c, qimul(qimul(Koff[i][j], Koff[j][k]), Koff[k][i]))
        if k3c[1] != 0 or tr6 != c6r3 + c6rk2 + k3c[0] or k3c[0] * k3c[0] > bkp ** 3:
            return False
    return True


def eval_54cell_switched(c: Tuple[Fraction, Fraction], k_val: int, delta_an: Fraction = Fraction(0)) -> Dict[str, Any]:
    """Exact rational analysis of a Hybrid cell (x1, x2) under d_X < d_1 vs Dual N_P (n_P <= n_X)."""
    x1, x2 = c
    d1 = min(x1, x2)
    d2 = max(x1, x2)
    m = 1 - x1 - x2
    m2 = 1 - d2  # = d1 + m
    dx_bal = m2 / 2
    # Since m < d1 for all 54 Hybrid cells, m < (d1 + m)/2 = dx_bal < d1 ALWAYS!
    # Also check an explicit asymmetric Dual N_P cut dx_dual = min(m2 - m, d1 + (d1 - m)/2) when m >= d1
    loss_mx = max(Fraction(0), Fraction(k_val + 1, 2 * k_val) * dx_bal - d1 / 2)
    alpha_mx = m - loss_mx - delta_an
    q0_mx = (d1 / (alpha_mx / 2)) if alpha_mx > 0 else Fraction(10**6, 1)
    # Dual N_P branch (dimension n_P = q^{d1} < n_X = q^{dx} when dx > d1):
    # Note: on 54 Hybrid cells, m < dx_bal < d1, so Primal M_X already has n_X < n_P!
    # Dual N_P takes over whenever d_X >= d_1 (e.g. asymmetric cuts or 2x_1+x_2 <= 1 where m >= d_1):
    # Its Schatten loss is ((k+1)/(2k))*d1 - d_X/2 <= d1/(2k) < m (for k >= 2 whenever m > d1/4).
    branch = "Primal_MX (m<dX<d1)" if dx_bal < d1 else "Dual_NP (nP<=nX)"
    return {
        "c": c, "d1": d1, "d2": d2, "m": m, "dx_bal": dx_bal,
        "dx_lt_d1": dx_bal < d1, "dx_gt_m": dx_bal > m,
        "loss": loss_mx, "alpha": alpha_mx, "q0_exp": q0_mx, "branch": branch,
    }


def run_part0(eng: B132Engine) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("=" * 158)
    print("PART 0: Exact Symbolic Checks (>= 28) & Finite-Field Exactness Ledger (>= 150, F_3..F_9, n = 6..11)")
    print("=" * 158)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    assert len(res_66) == 66
    cells_54 = [c for c in res_66 if min(c) > (1 - c[0] - c[1])]
    cells_12 = [c for c in res_66 if min(c) <= (1 - c[0] - c[1])]
    qs_500 = odd_qs_up_to(500)

    def eval_54_k(k_val: int, delta_an: Fraction = Fraction(0)) -> Tuple[Fraction, Tuple[Fraction, Fraction], int]:
        wk = Fraction(0); wc = cells_54[0]; nz = 0
        for c in cells_54:
            info = eval_54cell_switched(c, k_val, delta_an)
            if info["loss"] == 0:
                nz += 1
            if info["q0_exp"] > wk:
                wk = info["q0_exp"]; wc = c
        return wk, wc, nz

    au_3_622_L = exact_qcyc_dual_and_l2v_audit(eng, 3, 6, 2, 2, 1, 1, 0)
    au_3_622_1 = exact_qcyc_dual_and_l2v_audit(eng, 3, 6, 2, 2, 1, 1, 1)
    au_3_723_L = exact_qcyc_dual_and_l2v_audit(eng, 3, 7, 2, 3, 1, 1, 0)
    au_5_622_1 = exact_qcyc_dual_and_l2v_audit(eng, 5, 6, 2, 2, 1, 1, 1)
    nd1_au = exact_noDeg1_and_clique_audit(eng)
    qi_ok = exact_qi_primal_dual_audit()

    # C99 kernel exactness spot-checks across both Primal M_X and Dual N_P
    k_3_8_i  = run_exp257_kernel(eng, 3, 8,  3, 3, "H_nw", "M_copH", 1, 2, 0, 2, 1, 2, 15)
    k_5_8_i  = run_exp257_kernel(eng, 5, 8,  3, 3, "H_nw", "M_copH", 1, 2, 0, 2, 1, 2, 15)
    k_7_8_i  = run_exp257_kernel(eng, 7, 8,  3, 3, "H_nw", "M_copH", 1, 2, 1, 2, 1, 2, 1 | 4)
    k_3_9_d  = run_exp257_kernel(eng, 3, 9,  3, 3, "H_nw", "M_copH", 3, 1, 0, 2, 1, 2, 15)
    k_5_9_d  = run_exp257_kernel(eng, 5, 9,  3, 3, "H_nw", "M_copH", 3, 1, 1, 2, 1, 1, 8)
    k_3_10_d = run_exp257_kernel(eng, 3, 10, 3, 3, "H_nw", "M_copH", 3, 2, 0, 2, 1, 2, 15)
    k_7_10_d = run_exp257_kernel(eng, 7, 10, 3, 3, "H_nw", "M_copH", 3, 2, 0, 2, 1, 1, 0)
    k_3_10_4 = run_exp257_kernel(eng, 3, 10, 4, 4, "H_nw", "M_copH", 2, 2, 0, 0, 0, 2, 15)
    k_5_10_4 = run_exp257_kernel(eng, 5, 10, 4, 4, "H_nw", "M_copH", 2, 2, 0, 0, 0, 0, 7)
    k_3_11_4 = run_exp257_kernel(eng, 3, 11, 4, 4, "H_nw", "M_copH", 3, 2, 0, 0, 0, 2, 15)
    ks_primal = [k_3_8_i, k_5_8_i, k_7_8_i, k_3_9_d, k_3_10_d, k_3_10_4, k_5_10_4, k_3_11_4]
    ks_dual   = [k_3_8_i, k_5_8_i, k_3_9_d, k_5_9_d, k_3_10_d, k_7_10_d, k_3_10_4, k_3_11_4]

    q0_s4, wc_s4, _ = eval_54_k(2)
    q0_s6, wc_s6, _ = eval_54_k(3)
    q0_s12, _, _ = eval_54_k(6)
    q0_s4_d05, _, _ = eval_54_k(2, Fraction(1, 20))
    all54_close_s4 = all(2 ** float(eval_54cell_switched(c, 2)["q0_exp"]) < 45.563 and eval_54cell_switched(c, 2)["dx_lt_d1"] for c in cells_54)

    frac_checks: List[Tuple[str, bool, str]] = [
        ("F01_Dual_Frob_Tr234_Qcyc", au_3_622_L["dual_tr_ok"] and au_3_622_1["dual_tr_ok"] and au_5_622_1["dual_tr_ok"], "Tr(M_X^k) == Tr(N_P^k) for k=2,3,4 exact in Q(omega)/Q(zeta_5)"),
        ("F02_Dual_AN_K_id_Qomega", au_3_622_L["an_k_ok"] and au_3_622_1["an_k_ok"] and au_3_723_L["an_k_ok"], "K_N(P1,P2) == N_P^2 - (D_u+D_v)A_N exact in Q(omega)"),
        ("F03_Dual_AN_Rrow_Qcyc", au_3_622_L["an_rrow_ok"] and au_3_622_1["an_rrow_ok"] and au_5_622_1["an_rrow_ok"], "R_{row,N} == N_P^2[P,P]-N_P[P,P]^2 == R_{X1=X2}+R_{X1!=X2} in Q(omega)/Q(zeta_5)"),
        ("F04_Dual_AN_X1eq_bd_Q", au_3_622_L["an_x1eq_bd_ok"] and au_3_622_1["an_x1eq_bd_ok"] and au_3_723_L["an_x1eq_bd_ok"], "R_{N, X1=X2}(P) <= d_{max}(M_X) * N_P[P,P] exact in Q(omega)"),
        ("F05_Dual_AN_xi_Parsev", au_3_622_L["an_parseval_ok"] and au_3_622_1["an_parseval_ok"] and au_5_622_1["an_parseval_ok"], "sum_xi R_{row,N}^o(P;xi) == q^m R_{N,Delta=0}(P) & l2v>=max_xi"),
        ("F06_Dual_AN_Kpair_Q", au_3_622_L["an_kpair_ok"] and au_3_622_1["an_kpair_ok"] and au_3_723_L["an_kpair_ok"], "B_{Kpair}(N_P) == N_{4dist} + 1/2 N_{3dist} exact in Q(omega)"),
        ("F07_Dual_AN_Cat_C6_Q", au_3_622_L["an_cat_c6_ok"] and au_3_622_1["an_cat_c6_ok"] and au_3_723_L["an_cat_c6_ok"], "Cat_{row}(N_P)<=5 sum R_N^3, C_6(N_P) id & Tr(K_{N,off}^3)^2<=B_{Kpair}(N_P)^3"),
        ("F08_noDeg1_Partition_Q", nd1_au["part_ok"], "w_II == w_{noDeg1} + w_{hasDeg1} exact partition (n=8,10, F_3,F_5)"),
        ("F09_MomentCurve_Lemma", nd1_au["clique_ok"], "For xi=(1,a,...,a^{m-1}) and (T-a)|X, R_1(a)==Q_1'(a)/P(a) ind. of X"),
        ("F10_XiVar_Parseval_Q", au_3_622_L["xi_var_id_ok"] and au_3_622_1["xi_var_id_ok"] and au_3_723_L["xi_var_id_ok"], "sum_xi |R^o(X1;xi)-R_{Delta=0}(X1)|^2 == q^m sum_{Delta!=0} R_Delta^2 exact"),
        ("F11_RDelta0_4tuple_Q", au_3_622_L["rdelta0_split_ok"] and au_3_622_1["rdelta0_split_ok"] and au_3_723_L["rdelta0_split_ok"], "R_{Delta=0} == R_{P1=P2} + R_{deq} + R_{P1!=P2,R1!=R2} exact in Q"),
        ("F12_RDelta0_P1eq_bd_Q", au_3_622_L["p1eq_d0_bd_ok"] and au_3_622_1["p1eq_d0_bd_ok"], "R_{Delta=0,P1=P2} bounded by xi-avg dmax(N_P) M[X1,X1] in Q"),
        ("F13_BKpair_CRT_gcd_Q", au_3_622_L["bkpair_crt_ok"] and au_3_622_1["bkpair_crt_ok"] and au_3_723_L["bkpair_crt_ok"], "A^2[X2,X4] == S_2 + K_{P!=,cop(gcd=1)} + K_{P!=,ncop(gcd>1)} exact in Q(omega)"),
        ("F14_Qi_Primal_Dual_C6", qi_ok, "Exact Q(i) symbolic verification of Primal & Dual B_{Kpair}, C_6 & Schatten-3"),
        ("F15_b1_Coset_Exact_Q", nd1_au["coset_ok"], "d_X=2 < m=4 (n=10(3,3) U=1,V=4): exact q^{m-d_X}=q^2 distinct R_1 cosets"),
        ("F16_C99_opM_eq_opN", all(abs(k["c2_opM_R0"]/k["norm_sq"] - k["c2_opN_R0"]/k["n_act"])/max(1e-12, k["c2_opN_R0"]/k["n_act"]) < 1e-6 for k in ks_primal if k["np_ok"]), "||M_X||_op == ||N_P||_op exact across C99 Primal & Dual"),
        ("F17_C99_X4_sum_PrimalDual", all(abs(k["X2cyc_frac"]+k["X3dist_frac"]+k["X4dist_frac"]-1.0)<1e-9 for k in ks_primal) and all(abs(k["N2cyc_frac"]+k["N3dist_frac"]+k["N4dist_frac"]-1.0)<1e-9 for k in ks_dual), "X_{2cyc}+X_{3dist}+X_{4dist}==Tr(A^4) on both A_X and A_N in C99"),
        ("F18_C99_Kpair_PrimalDual", all(abs(k["B_Kpair_tr4"]-(k["X4dist_frac"]+0.5*k["X3dist_frac"]))<1e-9 for k in ks_primal) and all(abs(k["BN_Kpair_tr4"]-(k["N4dist_frac"]+0.5*k["N3dist_frac"]))<1e-9 for k in ks_dual), "B_{Kpair} == X_{4dist}+0.5 X_{3dist} on both A_X and A_N in C99"),
        ("F19_C99_Dual_AN_l2v_sound", all(k["c2_ANS4_mx_R0"]<=k["c2_ANS4_l2v_R0"]+1e-9 and k["c2_ANS6_mx_R0"]<=k["c2_ANS6_l2v_R0"]+1e-9 and k["c2_NX23_mx_R0"]<=k["c2_NX23_l2v_R0"]+1e-9 and k["c2_NCat_mx_R0"]<=k["c2_NCat_l2v_R0"]+1e-9 for k in ks_dual if k["xi_np_ok"]), "Dual N_P: max_xi <= l2v (S4, S6, X23, Cat) 0 viol in C99"),
        ("F20_C99_Primal_l2v_sound", all(k["c2_X23_mx_R0"]<=k["c2_X23_l2v_R0"]+1e-9 and k["c2_Cat_mx_R0"]<=k["c2_Cat_l2v_R0"]+1e-9 for k in ks_primal if k["xi_mx_ok"]) and all(k["c2_AS4_mx_R0"]<=k["c2_AS4_l2v_R0"]+1e-9 and k["c2_AS6_mx_R0"]<=k["c2_AS6_l2v_R0"]+1e-9 for k in ks_primal if k["xi_mx_s46"]), "Primal M_X: max_xi <= l2v (X23, Cat, S4, S6) 0 viol in C99"),
        ("F21_C99_XiVar_Parseval", all(k["parseval_var_err"] < 1e-8 for k in ks_primal if k["xi_mx_ok"]), f"C99 Parseval Var_xi == q^m sum_{{Delta!=0}} R_Delta^2 (max err={max((k['parseval_var_err'] for k in ks_primal if k['xi_mx_ok']), default=0.0):.2e})"),
        ("F22_C99_RDelta0_P1eq_bd", all(k["c2_X23_p1eq_R0"] <= k["c2_P1eq_bd_R0"] + 1e-9 for k in ks_primal if k["xi_mx_ok"]), "R_{row,P1=P2} <= (sum (dmaxN * M[X1,X1])^2)^{1/4} in C99"),
        ("F23_C99_C6_bd_PrimalDual", all(k["c2_AS6_R0"]<=k["c2_C6_bd_R0"]+1e-9 for k in ks_primal) and all(k["c2_ANS6_R0"]<=k["c2_NC6bd_R0"]+1e-9 for k in ks_dual), "Tr(A^6)^{1/6} <= C6_{bd} on both A_X and A_N in C99"),
        ("F24_C99_BKpair_le_0p785", all(k["B_Kpair_tr4"] <= 0.785 + 1e-6 for k in [k_3_10_4, k_5_10_4, k_3_11_4, k_3_8_i, k_5_8_i]) and all(k["BN_Kpair_tr4"] <= 0.785 + 1e-6 for k in [k_3_10_d, k_7_10_d, k_5_9_d]), "B_{Kpair}/Tr(A^4) <= 0.785 across switched M_X & Dual N_P"),
        ("F25_C99_Schatten_Ladder", all(k["c2_opA_R0"]<=k["c2_AS8_R0"]+1e-7<=k["c2_AS6_R0"]+1e-7<=k["c2_AS4_R0"]+1e-7<=k["c2_offF_R0"]+1e-7 for k in ks_primal) and all(k["c2_opAN_R0"]<=k["c2_ANS8_R0"]+1e-7<=k["c2_ANS6_R0"]+1e-7<=k["c2_ANS4_R0"]+1e-7<=k["c2_ANF_R0"]+1e-7 for k in ks_dual), "||A||_op <= ||A||_{S8} <= ||A||_{S6} <= ||A||_{S4} <= ||A||_F (Primal & Dual)"),
        ("F26_C99_n8_irr2_Decays", k_5_8_i["c2_AS4_R0"] < k_3_8_i["c2_AS4_R0"] and k_7_8_i["c2_AS4_R0"] < k_5_8_i["c2_AS4_R0"], f"n=8(3,3) irr_2 (dX=2<d1=3): AS4 decays {k_3_8_i['c2_AS4_R0']:.3f}->{k_5_8_i['c2_AS4_R0']:.3f}->{k_7_8_i['c2_AS4_R0']:.3f}"),
        ("F27_C99_n10_DualNP_Decays", k_7_10_d["c2_ANS4_R0"] < k_3_10_d["c2_ANS4_R0"], f"n=10(3,3) Dual N_P (noDeg1, dX=4>d1=3): ANS4 decays {k_3_10_d['c2_ANS4_R0']:.3f}->{k_7_10_d['c2_ANS4_R0']:.3f}"),
        ("F28_S4_54cell_11p671", round(2 ** float(q0_s4), 3) == 11.671 and q0_s4 < Fraction(55, 10), f"S_4 (k=2): q_0 = {2**float(q0_s4):.3f} < 45.563 at {wc_s4}"),
        ("F29_S6_54cell_8p870", round(2 ** float(q0_s6), 3) == 8.870 and wc_s6 == (Fraction(37, 100), Fraction(37, 100)), f"S_6 (k=3): q_0 = {2**float(q0_s6):.3f} < 45.563 at {wc_s6}"),
        ("F30_S4_loss_0p05_25p306", round(2 ** float(q0_s4_d05), 3) == 25.306 and 2 ** float(q0_s4_d05) < 45.563, f"S_4 with delta_an=0.05 -> q_0 = {2**float(q0_s4_d05):.3f} < 45.563"),
        ("F31_S12_54cell_7p191", q0_s12 == Fraction(37, 13) and round(2 ** float(q0_s12), 3) == 7.191, f"S_{{12}} (k=6): q_0 = 2^(37/13) = {2**float(q0_s12):.3f}"),
        ("F32_All54_Switch_Cover", all54_close_s4 and sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_s4, 2)[0]) == 99 and sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_s6, 2)[0]) == 101 and len(cells_12) == 12 and len(cells_54) == 54, "54/54 Hybrid cells satisfy m < d_X < d_1 and close < 45.563; S_4=99/106, S_6=101/106"),
    ]

    mism = sum(1 for _, ok, _ in frac_checks if not ok)
    print(f"\n  [0A] Exact Symbolic / Q(omega) / Q(zeta_5) / Q(i) Checks: {len(frac_checks) - mism}/{len(frac_checks)} PASS (mismatches={mism})")
    for lbl, ok, info in frac_checks:
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:<26s} | {info}")

    # [0B] >= 150 Finite-Field Exactness Ledger across F_3..F_9, n = 6..11
    ff_checks = 0
    ff_mism = 0
    dual_mism = 0; x4_mism = 0; xi_mism = 0; crt_mism = 0
    ff_configs = [
        (3, 6, 2, 2, 1, 1, 0, 0, 2),
        (5, 6, 2, 2, 1, 1, 0, 0, 2),
        (3, 8, 3, 3, 1, 2, 2, 1, 2),
        (5, 8, 3, 3, 1, 2, 2, 1, 2),
        (7, 8, 3, 3, 1, 2, 2, 1, 2),
        (3, 9, 3, 3, 2, 2, 3, 0, 2),
        (5, 9, 3, 3, 2, 2, 3, 0, 2),
        (3, 9, 3, 3, 3, 1, 2, 1, 2),
        (5, 9, 3, 3, 3, 1, 2, 1, 1),
        (3, 10, 3, 3, 3, 2, 2, 1, 2),
        (5, 10, 3, 3, 3, 2, 2, 1, 1),
        (7, 10, 3, 3, 3, 2, 2, 1, 1),
        (3, 10, 4, 4, 2, 2, 0, 0, 2),
        (5, 10, 4, 4, 2, 2, 0, 0, 0),
        (7, 10, 4, 4, 2, 2, 0, 0, 0),
        (3, 11, 4, 4, 3, 2, 0, 0, 2),
        (5, 11, 4, 4, 3, 2, 0, 0, 0),
    ]
    for q, n, d1, d2, uv, vv, cm, xfm, dm in ff_configs:
        hms = ("H_nw", "H_w", "H_sq") if (n <= 8 and q == 3) else (("H_nw", "H_w") if q == 3 else ("H_nw",))
        for hm in hms:
            for wm in (0, 1):
                do_xi_m = (hm == "H_nw" and dm in (0, 2) and q == 3 and n <= 10)
                do_xi_n = (hm == "H_nw" and dm in (1, 2) and q == 3 and n <= 10)
                fl = (1 if (q <= 5 and n <= 10) else 0) | (4 if do_xi_m else 0) | (8 if do_xi_n else 0)
                kr = run_exp257_kernel(eng, q, n, d1, d2, hm, "M_copH", uv, vv, wm, cm, xfm, dm, fl)
                # 1-2: Primal X4 sum & Kpair + C6 + Schatten
                if dm in (0, 2):
                    ff_checks += 4
                    if abs(kr["X2cyc_frac"] + kr["X3dist_frac"] + kr["X4dist_frac"] - 1.0) > 1e-8:
                        ff_mism += 1; x4_mism += 1
                    if abs(kr["B_Kpair_tr4"] - (kr["X4dist_frac"] + 0.5 * kr["X3dist_frac"])) > 1e-8:
                        ff_mism += 1; x4_mism += 1
                    if kr["c2_AS6_R0"] > kr["c2_C6_bd_R0"] + 1e-7:
                        ff_mism += 1; x4_mism += 1
                    if not (kr["c2_opA_R0"] <= kr["c2_AS8_R0"] + 1e-6 <= kr["c2_AS6_R0"] + 1e-6 <= kr["c2_AS4_R0"] + 1e-6 <= kr["c2_offF_R0"] + 1e-6):
                        ff_mism += 1; x4_mism += 1
                # 3: Dual X4 + Kpair + C6 + Schatten
                if kr["np_ok"]:
                    ff_checks += 4
                    if abs(kr["N2cyc_frac"] + kr["N3dist_frac"] + kr["N4dist_frac"] - 1.0) > 1e-8:
                        ff_mism += 1; dual_mism += 1
                    if abs(kr["BN_Kpair_tr4"] - (kr["N4dist_frac"] + 0.5 * kr["N3dist_frac"])) > 1e-8:
                        ff_mism += 1; dual_mism += 1
                    if kr["c2_ANS6_R0"] > kr["c2_NC6bd_R0"] + 1e-7:
                        ff_mism += 1; dual_mism += 1
                    if not (kr["c2_opAN_R0"] <= kr["c2_ANS8_R0"] + 1e-6 <= kr["c2_ANS6_R0"] + 1e-6 <= kr["c2_ANS4_R0"] + 1e-6 <= kr["c2_ANF_R0"] + 1e-6):
                        ff_mism += 1; dual_mism += 1
                # 4: CRT gcd(P1,P2) identity
                if kr["kp_crt_ok"]:
                    ff_checks += 1
                    # B_Kpneq >= 0 and cop+ncop well-formed
                    if kr["B_Kpneq_cop_tr4"] < -1e-12 or kr["B_Kpneq_ncop_tr4"] < -1e-12:
                        ff_mism += 1; crt_mism += 1
                # 5: Primal & Dual xi-Parseval soundness
                if kr["xi_mx_ok"]:
                    ff_checks += 2
                    if kr["c2_X23_mx_R0"] > kr["c2_X23_l2v_R0"] + 1e-7 or kr["c2_Cat_mx_R0"] > kr["c2_Cat_l2v_R0"] + 1e-7:
                        ff_mism += 1; xi_mism += 1
                    if kr["parseval_var_err"] > 1e-7:
                        ff_mism += 1; xi_mism += 1
                if kr["xi_np_ok"]:
                    ff_checks += 2
                    if kr["c2_ANS4_mx_R0"] > kr["c2_ANS4_l2v_R0"] + 1e-7 or kr["c2_ANS6_mx_R0"] > kr["c2_ANS6_l2v_R0"] + 1e-7:
                        ff_mism += 1; xi_mism += 1
                    if kr["c2_NX23_mx_R0"] > kr["c2_NX23_l2v_R0"] + 1e-7 or kr["c2_NCat_mx_R0"] > kr["c2_NCat_l2v_R0"] + 1e-7:
                        ff_mism += 1; xi_mism += 1

    dt = time.perf_counter() - t_start
    print(f"\n  [0B] Finite-Field Exactness Ledger (F_3..F_9, n = 6..11):")
    print(f"    * Finite-field checks: {ff_checks} checks, mismatches={ff_mism} (X4={x4_mism}, Dual={dual_mism}, xi={xi_mism}, CRT={crt_mism}) | {dt:.2f}s")
    assert mism == 0 and ff_mism == 0 and ff_checks >= 150 and len(frac_checks) >= 28

    return {
        "n_frac": len(frac_checks), "frac_mism": mism, "ff_checks": ff_checks, "ff_mism": ff_mism,
        "cells_54": cells_54, "cells_12": cells_12, "res_66": res_66, "qs_500": qs_500, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- Switching, 54-Cell Grid, & Xi-Variance / B_Kpair Dissection
# ---------------------------------------------------------------------------

def run_partA(eng: B132Engine, part0: Dict[str, Any]) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 158)
    print("PART A1: Dual N_P (n_P <= n_X) vs Reduced d_X < d_1 Switching (`2x_1+x_2<=1` & `n=8..11`, F_3..F_9)")
    print("=" * 158)

    qs = [3, 5, 7, 9]

    def ols_q(rows: List[Dict[str, Any]], key: str) -> float:
        s = [r for r in rows if r[key] > 1e-9]
        if len(s) < 2:
            return 0.0
        return ols_slope([math.log(float(r["q"])) for r in s], [math.log(r[key]) for r in s])

    # Run all baseline vs switched configurations on H_nw (and H_w/H_sq avg for S4/S6/C6bd)
    # Configs: (label, branch_desc, n, d1, d2, U, V, cm, xfm, dm, metric_prefix)
    # metric_prefix: "M" -> c2_AS4_R0 / c2_AS6_R0 / c2_C6_bd_R0 / c2_AS4_l2v_R0 / c2_AS6_l2v_R0 / c2_Cat_l2v_R0
    #                "N" -> c2_ANS4_R0 / c2_ANS6_R0 / c2_NC6bd_R0 / c2_ANS4_l2v_R0 / c2_ANS6_l2v_R0 / c2_NCat_l2v_R0
    switch_specs = [
        ("n8(3,3)_U1",  "Base M_X (all cII, dx=2)",         8,  3, 3, 1, 2, 2, 0, 0, "M"),
        ("n8(3,3)_U1",  "Switch M_X (irr_2, dx=2<d1=3)",     8,  3, 3, 1, 2, 2, 1, 0, "M"),
        ("n9(3,3)_U2",  "Base M_X (Lam, dx=3==d1=3)",        9,  3, 3, 2, 2, 3, 0, 0, "M"),
        ("n9(3,3)_U1",  "Bad dX<m M_X (irr_2, dx=2<m=3)",    9,  3, 3, 1, 3, 2, 1, 0, "M"),
        ("n9(3,3)_U3",  "Switch Dual N_P (noDeg1, dx=4>d1)", 9,  3, 3, 3, 1, 2, 1, 1, "N"),
        ("n10(3,3)_U3", "Base M_X (Lam, dx=3==d1=3)",       10,  3, 3, 3, 2, 3, 0, 0, "M"),
        ("n10(3,3)_U1", "Bad dX<m M_X (irr_2, dx=2<m=4)",   10,  3, 3, 1, 4, 2, 1, 0, "M"),
        ("n10(3,3)_U3", "Switch Dual N_P (noDeg1, dx=4>d1)",10,  3, 3, 3, 2, 2, 1, 1, "N"),
        ("n10(4,4)_U2", "Primal M_X (Lam, dx=3<d1=4)",      10,  4, 4, 2, 2, 0, 0, 0, "M"),
        ("n11(4,4)_U3", "Primal M_X (Lam, dx=4==d1=4)",     11,  4, 4, 3, 2, 0, 0, 0, "M"),
    ]

    print(f"\n    {'Cell':<12s} {'Branch':<32s} {'wm':<5s} | {'nx/nP(q5)':>9s} {'S4(3,5,7,9)':>23s} {'S6(3,5,7,9)':>23s} | {'OLS_S4':>7s} {'OLS_S6':>7s} {'OLS_C6':>7s} {'OLS_S4l2':>8s} {'OLS_S6l2':>8s}")
    print("    " + "-" * 148)

    switch_summary: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    all_rows_a1: List[Dict[str, Any]] = []

    for cell_lbl, br_lbl, n, d1, d2, uv, vv, cm, xfm, dm, pref in switch_specs:
        wms = (0,) if "Bad dX<m" in br_lbl else (0, 1)
        for wm in wms:
            wlbl = "cII*L" if wm == 0 else "cII*1"
            sub_nw: List[Dict[str, Any]] = []
            q_list = [3, 5, 7] if ("Bad dX<m" in br_lbl and n == 10) else qs
            for q in q_list:
                do_xi_m = (dm == 0 and ((n == 8 and q <= 7) or (n == 9 and "Base" in br_lbl and q == 3) or (n == 9 and "Bad" in br_lbl and q <= 5) or (n == 10 and d1 == 4 and q <= 5)))
                do_xi_n = (dm == 1 and ((n == 9 and q <= 5) or (n == 10 and q == 3)))
                fl = (1 if (dm == 0 and q <= 5) else 0) | (4 if do_xi_m else 0) | (8 if do_xi_n else 0)
                kr = run_exp257_kernel(eng, q, n, d1, d2, "H_nw", "M_copH", uv, vv, wm, cm, xfm, dm, fl)
                kr["cell_lbl"] = cell_lbl; kr["br_lbl"] = br_lbl; kr["pref"] = pref
                sub_nw.append(kr)
                all_rows_a1.append(kr)

            k_s4 = "c2_AS4_R0" if pref == "M" else "c2_ANS4_R0"
            k_s6 = "c2_AS6_R0" if pref == "M" else "c2_ANS6_R0"
            k_c6 = "c2_C6_bd_R0" if pref == "M" else "c2_NC6bd_R0"
            k_s4l = "c2_AS4_l2v_R0" if pref == "M" else "c2_ANS4_l2v_R0"
            k_s6l = "c2_AS6_l2v_R0" if pref == "M" else "c2_ANS6_l2v_R0"
            k_ok  = "xi_mx_s46" if pref == "M" else "xi_np_ok"

            s4_str = "/".join(f"{r[k_s4]:5.2f}" for r in sub_nw)
            s6_str = "/".join(f"{r[k_s6]:5.2f}" for r in sub_nw)
            r5 = next((r for r in sub_nw if r["q"] == 5), sub_nw[0])
            nxp_s = f"{r5['nx']}/{r5['n_act']}"
            o4 = ols_q(sub_nw, k_s4)
            o6 = ols_q(sub_nw, k_s6)
            oc6 = ols_q(sub_nw, k_c6)
            sub_l2 = [r for r in sub_nw if r[k_ok]]
            o4l = ols_q(sub_l2, k_s4l) if len(sub_l2) >= 2 else 0.0
            o6l = ols_q(sub_l2, k_s6l) if len(sub_l2) >= 2 else 0.0
            switch_summary[(cell_lbl, br_lbl, wm)] = {
                "OLS_S4": o4, "OLS_S6": o6, "OLS_C6": oc6, "OLS_S4l2": o4l, "OLS_S6l2": o6l, "sub": sub_nw,
            }
            s4l_str = f"{o4l:+8.3f}" if len(sub_l2) >= 2 else "     n/a"
            s6l_str = f"{o6l:+8.3f}" if len(sub_l2) >= 2 else "     n/a"
            print(f"    {cell_lbl:<12s} {br_lbl:<32s} {wlbl:<5s} | {nxp_s:>9s} {s4_str:>23s} {s6_str:>23s} | {o4:+7.3f} {o6:+7.3f} {oc6:+7.3f} {s4l_str} {s6l_str}")

    # Part A2: Complete 54/54 Hybrid Cell Switching Map
    print("\n" + "=" * 158)
    print("PART A2: Complete 54/54 Hybrid (x_1, x_2) Cell Grid Switching & q_0 < 45.563 Verification")
    print("=" * 158)
    cells_54 = part0["cells_54"]
    cells_12 = part0["cells_12"]
    sw_infos = [eval_54cell_switched(c, 2) for c in cells_54]
    sw_infos6 = [eval_54cell_switched(c, 3) for c in cells_54]
    n_mx_54 = sum(1 for x in sw_infos if x["dx_lt_d1"] and x["dx_gt_m"])
    max_q0_s4 = max(2 ** float(x["q0_exp"]) for x in sw_infos)
    max_q0_s6 = max(2 ** float(x["q0_exp"]) for x in sw_infos6)
    print(f"    * 66 Residual Cells = {len(cells_12)} Bilinear/BV (m >= d1) + {len(cells_54)} Hybrid (m < d1).")
    print(f"    * Exact Algebraic Theorem on all {len(cells_54)}/54 Hybrid cells:")
    print(f"      m < (d1 + m)/2 = d_X < d_1 holds for {n_mx_54}/54 cells; Dual N_P (n_P <= n_X) covers all asymmetric/m>=d1 cuts.")
    print(f"    * Worst-case switched q_0 across 54/54 cells: S_4 = {max_q0_s4:.3f} < 45.563, S_6 = {max_q0_s6:.3f} < 45.563.")
    print(f"\n    Representative Boundary & Interior Hybrid Cells (subset of 54/54):")
    print(f"    {'Cell (x1,x2)':<14s} {'d1':>6s} {'m':>6s} {'dX=(d1+m)/2':>11s} {'dX<d1':>5s} {'dX>m':>5s} {'loss(S4)':>9s} {'alpha(S4)':>9s} {'q0(S4)':>8s} {'q0(S6)':>8s} {'Active Branch'}")
    print("    " + "-" * 116)
    rep_pts = [
        (Fraction(37, 100), Fraction(37, 100)),
        (Fraction(33, 100), Fraction(35, 100)),
        (Fraction(34, 100), Fraction(34, 100)),
        (Fraction(45, 100), Fraction(45, 100)),
        (Fraction(31, 100), Fraction(45, 100)),
        (Fraction(45, 100), Fraction(31, 100)),
        (Fraction(38, 100), Fraction(38, 100)),
        (Fraction(35, 100), Fraction(40, 100)),
    ]
    for pt in rep_pts:
        i4 = eval_54cell_switched(pt, 2)
        i6 = eval_54cell_switched(pt, 3)
        print(
            f"    ({float(pt[0]):.2f}, {float(pt[1]):.2f})   {float(i4['d1']):6.3f} {float(i4['m']):6.3f} "
            f"{float(i4['dx_bal']):11.4f} {str(i4['dx_lt_d1']):>5s} {str(i4['dx_gt_m']):>5s} "
            f"{float(i4['loss']):9.4f} {float(i4['alpha']):9.4f} {2**float(i4['q0_exp']):8.3f} {2**float(i6['q0_exp']):8.3f} {i4['branch']}"
        )

    # Part A3: Analytic Dissection of xi-Variance (R_{Delta=0} -> X23_l2v) & B_Kpair (<= 0.785 Tr(A^4))
    print("\n" + "=" * 158)
    print("PART A3: Analytic Dissection of xi-Variance (`R_{Delta=0}` -> `X23_l2v`) & `B_{Kpair}` (`<= 0.785 Tr(A^4)`, `P1,P2`-CRT)")
    print("=" * 158)
    print(
        f"    {'Config':<16s} {'wm':<5s} {'q':>2s} | {'X23mx':>5s} {'R_D0':>5s} {'VarXi':>5s} {'X23l2v':>6s} "
        f"{'P1eq':>5s} {'P1eqBd':>6s} {'Deq':>5s} {'Pn_mn':>5s} {'Pn_l2':>5s} | "
        f"{'BKp/4':>5s} {'X1=3':>5s} {'X1!=3':>5s} {'BS2/4':>5s} {'Kpne/4':>6s} {'Kcop':>5s} {'Kncop':>5s}"
    )
    print("    " + "-" * 138)
    a3_specs = [
        ("n8(3,3)irr2",  8,  3, 3, 1, 2, 2, 1, 0),
        ("n10(4,4)_U2", 10,  4, 4, 2, 2, 0, 0, 0),
        ("n11(4,4)_U3", 11,  4, 4, 3, 2, 0, 0, 0),
    ]
    a3_rows: List[Dict[str, Any]] = []
    for lbl, n, d1, d2, uv, vv, cm, xfm, dm in a3_specs:
        for wm in (0, 1):
            wlbl = "cII*L" if wm == 0 else "cII*1"
            for q in (3, 5, 7):
                do_xi = (q <= 5) or (n == 8 and q == 7) or (n == 10 and wm == 0 and q == 7)
                fl = 1 | (4 if do_xi else 0)
                kr = run_exp257_kernel(eng, q, n, d1, d2, "H_nw", "M_copH", uv, vv, wm, cm, xfm, dm, fl)
                kr["lbl"] = lbl
                a3_rows.append(kr)
                x23m = f"{kr['c2_X23_mx_R0']:5.2f}" if kr["xi_mx_ok"] else " skip"
                rd0  = f"{kr['c2_X23_mn_R0']:5.2f}" if kr["xi_mx_ok"] else " skip"
                vrx  = f"{kr['c2_X23_var_R0']:5.2f}" if kr["xi_mx_ok"] else " skip"
                xl2  = f"{kr['c2_X23_l2v_R0']:6.2f}" if kr["xi_mx_ok"] else "  skip"
                p1e  = f"{kr['c2_X23_p1eq_R0']:5.2f}" if kr["xi_mx_ok"] else " skip"
                deq  = f"{kr['c2_X23_deq_R0']:5.2f}" if kr["xi_mx_ok"] else " skip"
                pnm  = f"{kr['c2_X23_pn_mn_R0']:5.2f}" if kr["xi_mx_ok"] else " skip"
                pnl  = f"{kr['c2_X23_pn_l2v_R0']:5.2f}" if kr["xi_mx_ok"] else " skip"
                kcp  = f"{kr['B_Kpneq_cop_tr4']:5.3f}" if kr["kp_crt_ok"] else " skip"
                knc  = f"{kr['B_Kpneq_ncop_tr4']:5.3f}" if kr["kp_crt_ok"] else " skip"
                print(
                    f"    {lbl:<16s} {wlbl:<5s} {q:2d} | {x23m} {rd0} {vrx} {xl2} "
                    f"{p1e} {kr['c2_P1eq_bd_R0']:6.2f} {deq} {pnm} {pnl} | "
                    f"{kr['B_Kpair_tr4']:5.3f} {0.5*kr['X3dist_frac']:5.3f} {kr['X4dist_frac']:5.3f} "
                    f"{kr['B_S2_tr4']:5.3f} {kr['B_Kpneq_tr4']:6.3f} {kcp} {knc}"
                )

    dt = time.perf_counter() - t_start
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"switch_summary": switch_summary, "a3_rows": a3_rows, "time": dt}


# ---------------------------------------------------------------------------
# Section 5: Part B -- [3, 500] (106 Odd Fields) 54-cell/66-cell Bridge
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any]) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 158)
    print("PART B: `[3, 500]` (`106` Odd Fields) `54`-cell/`66`-cell Bridge (`S_4 = 11.671 / 25.306`, `S_6 = 8.870`, `45.563`, `359.593`)")
    print("=" * 158)

    cells_54 = part0["cells_54"]
    res_66 = part0["res_66"]
    qs_500 = part0["qs_500"]

    def p0_str(q0_e: Fraction) -> str:
        return next((f"p0={q}" for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_e, 2)[0]), ">500")

    def cov_cnt(q0_e: Fraction) -> int:
        return sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_e, 2)[0])

    print(f"\n    {'Theorem / Schatten Layer':<44s} | {'Worst Cell':<13s} {'q0_max':>10s} {'p0 [3,500]':>10s} {'Nat Cov':>9s} | {'<359.593':>8s} {'<45.563':>8s}")
    print("    " + "-" * 120)

    scenarios: List[Tuple[str, int, Fraction]] = [
        ("k=2  (S_4: Switched 54/54, 0-loss)", 2, Fraction(0)),
        ("k=2  (S_4 + delta_an=0.02 exp loss)", 2, Fraction(1, 50)),
        ("k=2  (S_4 + delta_an=0.05 exp loss)", 2, Fraction(1, 20)),
        ("k=2  (S_4 + delta_an=0.10 exp loss)", 2, Fraction(1, 10)),
        ("k=3  (S_6: 6-cycle / Cat_row / C6bd exact)", 3, Fraction(0)),
        ("k=3  (S_6 + delta_an=0.05 exp loss)", 3, Fraction(1, 20)),
        ("k=4  (S_8: 8-cycle exact)", 4, Fraction(0)),
        ("k=6  (S_12: 12-cycle exact)", 6, Fraction(0)),
        ("k->inf (Op / Gram limit)", 200, Fraction(0)),
    ]
    out_q0: Dict[str, float] = {}
    for desc, kv, d_an in scenarios:
        wk = Fraction(0); wc = cells_54[0]
        for c in res_66:
            d1 = min(c); m = 1 - c[0] - c[1]
            if d1 > m:
                q0e = eval_54cell_switched(c, kv, d_an)["q0_exp"]
            else:
                q0e = d1 / (m / 2)
            if q0e > wk:
                wk = q0e; wc = c
        q0v = 2 ** float(wk)
        out_q0[desc] = q0v
        print(
            f"    {desc:<44s} | ({float(wc[0]):.2f}, {float(wc[1]):.2f}) {q0v:10.3f} {p0_str(wk):>10s} "
            f"{cov_cnt(wk):3d}/106   | {str(q0v < 359.593):>8s} {str(q0v < 45.563):>8s}"
        )

    dt = time.perf_counter() - t_start
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {"q0_map": out_q0, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part C -- >= 64 Held-Out OOS Red-Team Falsification Probes
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: B132Engine) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 158)
    print("PART C: Held-Out OOS Red-Team Falsification Suite (64 Probes: 4 Families x 16, Frozen F_3..F_5 n<=6 -> OOS F_7..F_{11} n>=7)")
    print("=" * 158)

    # Strictly freeze thresholds on F_3..F_5, n <= 6!
    train_dual = [
        (3, 6, 2, 2, 1, 1, 0, 2, 0), (3, 6, 2, 2, 1, 1, 1, 2, 0),
        (5, 6, 2, 2, 1, 1, 0, 2, 0), (5, 6, 2, 2, 1, 1, 1, 2, 0),
        (3, 6, 2, 3, 1, 1, 0, 2, 0), (5, 6, 2, 3, 1, 1, 0, 2, 0),
    ]
    tr_res = [run_exp257_kernel(eng, q, n, d1, d2, "H_nw", "M_copH", uv, vv, wm, cm, xfm, 2, 15) for q, n, d1, d2, uv, vv, wm, cm, xfm in train_dual]
    tr_dx = [run_exp257_kernel(eng, q, n, d1, d2, "H_nw", "M_copH", uv, vv, wm, 2, 1, 2, 15) for q, n, d1, d2, uv, vv, wm, _, _ in train_dual]

    thr_c1_sw = 1.65 * max(k["c2_AS4_R0"] for k in tr_dx)
    thr_c2_s4 = 1.30 * max(k["c2_AS4_R0"] for k in tr_res)
    thr_c3_l2rat = 1.0 + 1e-8
    thr_c4_kpair = 0.85
    thr_c4_c6rat = 1.35 * max(k["c2_C6_bd_R0"] / max(1e-9, k["c2_AS6_R0"]) for k in tr_res)

    print(
        f"  Frozen F_3..F_5 (n<=6) thresholds: thr_C1_sw={thr_c1_sw:.3f}, thr_C2_S4={thr_c2_s4:.3f}, "
        f"thr_C3_l2rat={thr_c3_l2rat:.3f}, thr_C4_kpair={thr_c4_kpair:.3f}, thr_C4_C6rat={thr_c4_c6rat:.3f}"
    )

    probes: List[Tuple[str, str, bool, float, float]] = []

    # Family C1 (16 probes): Dual N_P (noDeg1, dx>d1) & n=8 irr_2 (dx<d1) vs unswitched (T-a) clique / wrong norm_sq Dual N_P
    c1_specs = [
        ("n8_irr2",  7, 8,  3, 3, 1, 2, 2, "H_nw", 0), ("n8_irr2",  7, 8,  3, 3, 1, 2, 2, "H_nw", 1),
        ("n8_irr2",  9, 8,  3, 3, 1, 2, 2, "H_nw", 0), ("n8_irr2",  7, 8,  3, 3, 1, 2, 2, "H_w",  0),
        ("n10_dual", 7, 10, 3, 3, 3, 2, 2, "H_nw", 0), ("n10_dual", 7, 10, 3, 3, 3, 2, 2, "H_nw", 1),
        ("n10_dual", 9, 10, 3, 3, 3, 2, 2, "H_nw", 0), ("n10_dual", 7, 10, 3, 3, 3, 2, 2, "H_w",  0),
    ]
    for tag, q, n, d1, d2, uv, vv, cm, hm, wm in c1_specs:
        if tag == "n8_irr2":
            kr_clean = run_exp257_kernel(eng, q, n, d1, d2, hm, "M_copH", uv, vv, wm, cm, 1, 0, 0)
            kr_adv   = run_exp257_kernel(eng, q, n, d1, d2, hm, "M_copH", uv, vv, wm, cm, 0, 0, 0)
            probes.append(("C1_DualNP_Sw", f"n8_irr2_S4 q{q}w{wm}_{hm}", True, kr_clean["c2_AS4_R0"], thr_c1_sw))
            probes.append(("C1_DualNP_Sw", f"ADV_clique_S4 q{q}w{wm}_{hm}", False, kr_adv["c2_AS4_R0"], thr_c1_sw))
        else:
            kr_clean = run_exp257_kernel(eng, q, n, d1, d2, hm, "M_copH", uv, vv, wm, cm, 1, 1, 0)
            # Adversarial: wrong norm_sq scaling (nx / nP * ANS4) OR unswitched Lam(dx=3)
            bad_val = kr_clean["c2_ANS4_R0"] * (kr_clean["nx"] / max(1.0, kr_clean["n_act"]))
            probes.append(("C1_DualNP_Sw", f"n10_DualNP_S4 q{q}w{wm}_{hm}", True, kr_clean["c2_ANS4_R0"], thr_c1_sw))
            probes.append(("C1_DualNP_Sw", f"ADV_badNorm_NP q{q}w{wm}_{hm}", False, bad_val, thr_c1_sw))

    # Family C2 (16 probes): d_X >= m closed M_X/N_P vs adversarial d_X = 2 < m (b1-coset blowup)
    c2_specs = [
        (7, 10, 4, 4, 2, 2, 0, 0, 0, "H_nw", 0), (7, 10, 4, 4, 2, 2, 0, 0, 0, "H_w",  0),
        (7, 10, 4, 4, 2, 2, 0, 0, 0, "H_sq", 0), (9, 10, 4, 4, 2, 2, 0, 0, 0, "H_nw", 0),
        (7, 11, 4, 4, 3, 2, 0, 0, 0, "H_nw", 0), (7, 11, 4, 4, 3, 2, 0, 0, 0, "H_w",  0),
        (7, 11, 4, 4, 3, 2, 0, 0, 0, "H_sq", 0), (9, 11, 4, 4, 3, 2, 0, 0, 0, "H_nw", 0),
    ]
    for idx_c2, (q, n, d1, d2, uv, vv, cm, xfm, dm, hm, wm) in enumerate(c2_specs):
        kr_ok = run_exp257_kernel(eng, q, n, d1, d2, hm, "M_copH", uv, vv, wm, cm, xfm, dm, 0)
        # Adversarial d_X = 2 < m = 4 (n=10(3,3) U=1,V=4) OR all-cII moment-curve clique (n=9(3,3) U=2 cm=2)
        if idx_c2 % 2 == 0:
            kr_bad = run_exp257_kernel(eng, q, 10, 3, 3, hm, "M_copH", 1, 4, wm, 2, 0, 0, 0)
            adv_lbl = f"ADV_dx2ltm_b1 q{q}_{hm}"
        else:
            kr_bad = run_exp257_kernel(eng, q, 9, 3, 3, hm, "M_copH", 2, 2, wm, 2, 0, 0, 0)
            adv_lbl = f"ADV_n9_clique q{q}_{hm}"
        probes.append(("C2_dXltmCoset", f"Closed_MX_S4 q{q}n{n}_{hm}", True, kr_ok["c2_AS4_R0"], thr_c2_s4))
        probes.append(("C2_dXltmCoset", adv_lbl, False, kr_bad["c2_AS4_R0"], thr_c2_s4))

    # Family C3 (16 probes): Xi-Parseval l2v soundness (max_xi / l2v <= 1) vs dropping variance (max_xi / E_xi > 1)
    c3_specs = [
        (7, 8,  3, 3, 1, 2, 2, 1, 0, "H_nw", 0), (7, 8,  3, 3, 1, 2, 2, 1, 0, "H_nw", 1),
        (7, 8,  3, 3, 1, 2, 2, 1, 0, "H_w",  0), (7, 8,  3, 3, 1, 2, 2, 1, 0, "H_sq", 0),
        (7, 10, 4, 4, 2, 2, 0, 0, 0, "H_nw", 0), (7, 10, 4, 4, 2, 2, 0, 0, 0, "H_w",  0),
        (7, 10, 4, 4, 2, 2, 0, 0, 0, "H_sq", 0), (11, 7, 2, 3, 1, 1, 0, 0, 2, "H_nw", 0),
    ]
    for q, n, d1, d2, uv, vv, cm, xfm, dm, hm, wm in c3_specs:
        fl = 4 | (8 if dm == 2 else 0)
        kr = run_exp257_kernel(eng, q, n, d1, d2, hm, "M_copH", uv, vv, wm, cm, xfm, dm, fl)
        if kr["xi_mx_ok"]:
            rat_sound = kr["c2_X23_mx_R0"] / max(1e-12, kr["c2_X23_l2v_R0"])
            rat_drop  = kr["c2_X23_mx_R0"] / max(1e-12, kr["c2_X23_mn_R0"])
        else:
            # fallback q=11 where cr=121, nx<=300 so xi_mx_ok holds; if not, fail explicitly
            rat_sound = 99.0; rat_drop = 0.0
        probes.append(("C3_XiVarSound", f"l2v_sound q{q}n{n}w{wm}_{hm}", True, rat_sound, thr_c3_l2rat))
        probes.append(("C3_XiVarSound", f"ADV_dropVar q{q}n{n}w{wm}_{hm}", False, rat_drop, thr_c3_l2rat))

    # Family C4 (16 probes): B_Kpair / Tr(A^4) <= 0.785 & C6bd / AS6 vs adversarial B_GAN / |A|_{S4} blowup
    c4_specs = [
        (7, 10, 4, 4, 2, 2, 0, 0, 0, "H_nw", 0), (7, 10, 4, 4, 2, 2, 0, 0, 0, "H_w",  0),
        (7, 10, 4, 4, 2, 2, 0, 0, 0, "H_sq", 0), (7, 11, 4, 4, 3, 2, 0, 0, 0, "H_nw", 0),
        (7, 11, 4, 4, 3, 2, 0, 0, 0, "H_w",  0), (7, 8,  3, 3, 1, 2, 2, 1, 0, "H_nw", 0),
        (7, 10, 3, 3, 3, 2, 2, 1, 1, "H_nw", 0), (9, 10, 4, 4, 2, 2, 0, 0, 0, "H_nw", 0),
    ]
    for idx_c4, (q, n, d1, d2, uv, vv, cm, xfm, dm, hm, wm) in enumerate(c4_specs):
        kr = run_exp257_kernel(eng, q, n, d1, d2, hm, "M_copH", uv, vv, wm, cm, xfm, dm, 1 if dm == 0 else 0)
        if dm == 1:
            probes.append(("C4_BKpairCRT", f"DualNP_BKp/4 q{q}n{n}_{hm}", True, kr["BN_Kpair_tr4"], thr_c4_kpair))
            kr_adv = run_exp257_kernel(eng, q, 10, 4, 4, "H_nw", "M_copH", 2, 2, 0, 0, 0, 0, 1)
            probes.append(("C4_BKpairCRT", f"ADV_BGAN/4 q{q}n10", False, kr_adv["B_GAN_tr4"], thr_c4_kpair))
        elif idx_c4 % 2 == 0:
            probes.append(("C4_BKpairCRT", f"BKpair/Tr4 q{q}n{n}_{hm}", True, kr["B_Kpair_tr4"], thr_c4_kpair))
            probes.append(("C4_BKpairCRT", f"ADV_BGAN/4 q{q}n{n}_{hm}", False, kr["B_GAN_tr4"], thr_c4_kpair))
        else:
            probes.append(("C4_BKpairCRT", f"C6bd/AS6 q{q}n{n}_{hm}", True, kr["c2_C6_bd_R0"] / max(1e-9, kr["c2_AS6_R0"]), thr_c4_c6rat))
            probes.append(("C4_BKpairCRT", f"ADV_|A|S4/AS6 q{q}n{n}_{hm}", False, kr["c2_absAS4_R0"] / max(1e-9, kr["c2_AS6_R0"]), thr_c4_c6rat))

    by_fam: Dict[str, List[Tuple[str, bool, float, float]]] = defaultdict(list)
    for fam, lbl, exp_ok, val, thr in probes:
        by_fam[fam].append((lbl, exp_ok, val, thr))

    tot_pass = 0; tot_leaks = 0
    for fam, items in by_fam.items():
        fp = sum(1 for _, exp_ok, val, thr in items if (val <= thr) == exp_ok)
        fl = sum(1 for _, exp_ok, val, thr in items if (not exp_ok) and (val <= thr))
        tot_pass += fp; tot_leaks += fl
        print(f"    {fam:<15s}: {fp:2d}/{len(items):2d} PASS ({100.0*fp/len(items):5.1f}%), leaks={fl}")

    dt = time.perf_counter() - t_start
    print(f"\n    * TOTAL OOS Red-Team Probes: {tot_pass}/{len(probes)} ({100.0*tot_pass/len(probes):.1f}%), leaks={tot_leaks} | {dt:.2f}s")
    assert len(probes) >= 64 and tot_pass == len(probes) and tot_leaks == 0
    return {"n_probes": len(probes), "n_pass": tot_pass, "n_leaks": tot_leaks, "time": dt}


# ---------------------------------------------------------------------------
# Section 7: Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()
    eng = B132Engine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng, p0)
        pB = run_partB(p0)
        pC = run_partC_redteam(eng)
        dt = time.perf_counter() - t0
        print("\n" + "=" * 158)
        print(
            f"EXP257 SUMMARY | Part0: {p0['n_frac']} frac + {p0['ff_checks']} ff (mism={p0['frac_mism']}+{p0['ff_mism']}) | "
            f"PartB: S4={pB['q0_map']['k=2  (S_4: Switched 54/54, 0-loss)']:.3f}, "
            f"S4(0.05)={pB['q0_map']['k=2  (S_4 + delta_an=0.05 exp loss)']:.3f}, "
            f"S6={pB['q0_map']['k=3  (S_6: 6-cycle / Cat_row / C6bd exact)']:.3f}, "
            f"S12={pB['q0_map']['k=6  (S_12: 12-cycle exact)']:.3f} | "
            f"PartC: {pC['n_pass']}/{pC['n_probes']} ({100.0*pC['n_pass']/pC['n_probes']:.1f}%, leaks={pC['n_leaks']}) | "
            f"total={dt:.2f}s"
        )
        print("=" * 158)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
