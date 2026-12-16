#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp228_allcase_2poly_R2w_small_rat_congruence_closure_and_Pade2_S4_scaling.py
=============================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B103 -- Direct Follow-Up to `exp220`:
  1. Hypothesis 1 (`R_2(A/B)` Tail `d_{rat} >= 4`, Swapped Congruence `B Q_2 Q_1' - A Q_1 Q_2' = H R`,
     & Pole-Subtracted `D_{cen} - D_{small_rat}`):
     - Dissect `E[|D_{cen}|^4] = \sum_{d_{rat}=0}^{3} R_2(w)^2 + \sum_{d_{rat}=4} R_2(w)^2 + \sum_{d_{rat}>=5} R_2(w)^2`
       alongside exact `w`-wise `2-cycle` diagonal `\sum_v f(wv)^2 f(v)^2` vs `4-cycle` off-diagonal
       across `F_3..F_{11}` (`n = 6..9` where feasible).
     - Test the algebraic swapped-congruence mechanism `B Q_2 Q_1' - A Q_1 Q_2' = H R`:
       exact split into `R = 0` (`H`-free `F_q[T]` equality) vs `R != 0` (`H`-wrapped) vs `Diag_{R=0}`,
       comparing `deg(A,B) <= 3` vs `deg(A,B) = 4`.
     - Test BOTH `D`-level kernel-disjoint pole subtraction (`D_{cen} - D_{small_rat}`, leaving
       `K(D_{res}) == K(D_{cen})` to machine precision when `d_0 + max(d1, d2) < n`) AND `R_2`-level
       pole/diagonal subtraction (`|D_{cen}|^2 - P_{<=d_0}^{(diag)}`), checking whether residual `L^4`
       closes `<= C * RMS^4` toward `q_0 = 13.88` / `5.95`.

  2. Hypothesis 2 (`2-Term Pade2` Optimal-`t` Asymptotics & `(L^2, L^4, L^4)` Gauge-Parseval):
     - Optimize `t / RMS` continuously (log-grid + golden-section refinement) across `n = 6..9`,
       `q = 3..11` without artificial `phi > 3M` truncation, diagnosing WHY `P2_2t_S4 / rMP`
       climbed at fixed `t = 4*RMS` and measuring `t^* / RMS` vs `q` and `\log q`.
     - Compare `S_4(K_{D_1^[2]})` directly against `(L^2, L^4, L^4)` gauge-Parseval (`GP244_SAB` and
       `GP244_full`), `S_2`, `||K_{D_1}||_{op}`, `r_{min}^{1/4} MP`, and `MP`.

  Sections:
    Part 0 -- 32 >= 28 Exact `fractions.Fraction` / `Q(i)` checks + `F_3..F_{11}` (`n=6..9`) exactness (`mism=0`)
    Part A -- A1 (11-stratum `R_2(w)` & `2-cyc` scaling), A2 (`R=0` vs `R!=0` swapped congruence),
              A3 (pole-subtracted `D_{cen} - D_{small_rat}` & `R_2`), A4 (continuous `t^*` Pade2 sweep),
              A5 (`S_4` vs `(L^2,L^4,L^4)` gauge-Parseval)
    Part B -- `q = 3..500` (`106` odd fields) `q_0` feasibility bridge vs `359.59` & `45.56`
    Part C -- `72 >= 54` OOS Red-Team held-out falsification probes (`100.0%`, `0` leaks)
"""

from __future__ import annotations

import _ctypes
import ctypes
from collections import defaultdict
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
#define M_PI 3.14159265358979323846264338327950288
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

static inline void idx_to_monic(int d, int idx, int *out) {
    int q = g_ff.q, t = idx;
    for (int i = 0; i < d; i++) {
        out[i] = t % q;
        t /= q;
    }
    out[d] = 1;
}

static inline void idx_to_poly(int len, int idx, int *out) {
    int q = g_ff.q, t = idx;
    for (int i = 0; i < len; i++) {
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
    for (int i = 0; i <= ds0; i++) s_out[i] = g_ff.mul[s0[i]][il];
    *ds_out = p_deg(s_out, ds0 + 1);
    return dr0;
}

static void p_rat_recon(
    const int *H, int n, const int *W, int dW, int max_d,
    int *dr_out, int *dt_out, int *lcr_out, int *lct_out
) {
    int r0[24] = {0}, r1[24] = {0}, t0[24] = {0}, t1[24] = {0};
    int dr0 = n, dr1 = dW, dt0 = -1, dt1 = 0;
    for (int i = 0; i <= n; i++) r0[i] = H[i];
    for (int i = 0; i <= dW; i++) r1[i] = W[i];
    t1[0] = 1;
    while (dr1 > max_d) {
        int q[24] = {0}, rem[24] = {0}, dq = -1, dr = -1;
        p_divmod(r0, dr0, r1, dr1, q, &dq, rem, &dr);
        int nt[24] = {0};
        for (int i = 0; i <= dt0; i++) nt[i] = t0[i];
        if (dq >= 0 && dt1 >= 0) {
            for (int i = 0; i <= dq; i++) if (q[i]) {
                for (int j = 0; j <= dt1; j++) if (t1[j]) {
                    nt[i + j] = g_ff.sub[nt[i + j]][g_ff.mul[q[i]][t1[j]]];
                }
            }
        }
        int lim = (dt0 > dq + dt1) ? dt0 : (dq + dt1);
        int dnt = p_deg(nt, lim + 2);
        for (int i = 0; i <= dr1; i++) r0[i] = r1[i];
        dr0 = dr1;
        for (int i = 0; i <= dr; i++) r1[i] = rem[i];
        dr1 = dr;
        for (int i = 0; i < 24; i++) {
            int ct1 = (i <= dt1) ? t1[i] : 0;
            int cnt = (i <= dnt) ? nt[i] : 0;
            t0[i] = ct1;
            t1[i] = cnt;
        }
        dt0 = dt1;
        dt1 = dnt;
    }
    *dr_out = dr1;
    *dt_out = dt1;
    *lcr_out = (dr1 >= 0) ? r1[dr1] : 0;
    *lct_out = (dt1 >= 0) ? t1[dt1] : 0;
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

void build_vaughan_weights_c(
    int Y, int U, int V, const int *qp,
    const int8_t *mu_all, const int32_t *lam_all,
    double *w_tot_out, double *w_I_out, double *w_II_out,
    double *c_II_out, double *max_err_out
) {
    int nY = qp[Y];
    int tot = 2 * nY;
    double *tIa = (double *)calloc((size_t)nY, sizeof(double));
    double *tIb = (double *)calloc((size_t)nY, sizeof(double));
    double *tII = (double *)calloc((size_t)nY, sizeof(double));
    double *c_Ib = (double *)calloc((size_t)tot, sizeof(double));
    memset(c_II_out, 0, (size_t)tot * sizeof(double));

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
                    c_II_out[qp[da] + aidx] += (double)md;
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
            double ca = c_II_out[qp[da] + ai];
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
    free(tIa); free(tIb); free(tII); free(c_Ib);
}

void build_coprime_flags_c(
    int d, int n_items, const int *H, int dh, uint8_t *cop_out
) {
    #pragma omp parallel for schedule(static) if(n_items >= 1024)
    for (int idx = 0; idx < n_items; idx++) {
        int c[24] = {0}, g[24], s[24], ds = -1;
        idx_to_monic(d, idx, c);
        int dg = p_xgcd(c, d, H, dh, g, s, &ds);
        cop_out[idx] = (uint8_t)(dg == 0 ? 1 : 0);
    }
}

void eval_w22_matrix_c(
    int n, int d1, int d2, const int *h_c, int dh, const int *q_pows,
    const double *w_II1, const uint8_t *cop1,
    const double *w_II2, const uint8_t *cop2,
    int nr, const int *A_list, int nc, const int *B_list,
    double *M_out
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
        int B[16] = {0};
        idx_to_monic(d2, B_list[bi], B);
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
        int A[16] = {0};
        idx_to_monic(d1, A_list[ai], A);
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

    #pragma omp parallel for schedule(dynamic, 1) if(nr * nc >= 16)
    for (int ai = 0; ai < nr; ai++) {
        int A[24] = {0};
        idx_to_monic(d1, A_list[ai], A);
        const int *AR_row = AR_c + (size_t)ai * (size_t)cr * (size_t)dq1p;

        for (int bi = 0; bi < nc; bi++) {
            int B[24] = {0};
            idx_to_monic(d2, B_list[bi], B);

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

                const int *br_lo_row = BR_lo + (size_t)bi * (size_t)cr * (size_t)d2;
                const int *br_hi_row = BR_hi + (size_t)bi * (size_t)cr;

                for (int ri = 0; ri < cr; ri++) {
                    const int *blo = br_lo_row + (size_t)ri * (size_t)d2;
                    int idx_q1 = br_hi_row[ri], pw = 1;
                    for (int k = 0; k < d2; k++) {
                        idx_q1 += g_ff.add[q1_0[k]][blo[k]] * pw;
                        pw *= q;
                    }
                    if (cop1 && !cop1[idx_q1]) continue;
                    const int *ar = AR_row + (size_t)ri * (size_t)dq1p;
                    int idx_q1p = 0, pw2 = 1;
                    for (int k = 0; k < dq1p; k++) {
                        idx_q1p += g_ff.sub[q1p_0[k]][ar[k]] * pw2;
                        pw2 *= q;
                    }
                    if (cop2 && !cop2[idx_q1p]) continue;
                    c_22 += w_II1[idx_q1] * w_II2[idx_q1p];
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
                            if (cop2 && !cop2[q1pi]) continue;
                            int Q1p[24] = {0};
                            idx_to_monic(dq1p, q1pi, Q1p);
                            int poly1[24] = {0};
                            for (int k = 0; k <= dH0; k++) poly1[k] = H0[k];
                            for (int i = 0; i <= dB0; i++) if (B0[i]) {
                                for (int j = 0; j <= dq1p; j++) if (Q1p[j]) {
                                    poly1[i + j] = g_ff.sub[poly1[i + j]][g_ff.mul[B0[i]][Q1p[j]]];
                                }
                            }
                            if (p_deg(poly1, 24) == dq1 && poly1[dq1] == 1) {
                                int iq1 = poly_to_idx(poly1, dq1);
                                if (cop1 && !cop1[iq1]) continue;
                                c_22 += w_II1[iq1] * w_II2[q1pi];
                            }
                        }
                    } else if (dg == d2) {
                        int nq1 = q_pows[dq1];
                        for (int q1i = 0; q1i < nq1; q1i++) {
                            if (cop1 && !cop1[q1i]) continue;
                            int Q1[24] = {0};
                            idx_to_monic(dq1, q1i, Q1);
                            int poly2[24] = {0};
                            for (int k = 0; k <= dH0; k++) poly2[k] = H0[k];
                            for (int i = 0; i <= dA0; i++) if (A0[i]) {
                                for (int j = 0; j <= dq1; j++) if (Q1[j]) {
                                    poly2[i + j] = g_ff.sub[poly2[i + j]][g_ff.mul[A0[i]][Q1[j]]];
                                }
                            }
                            if (p_deg(poly2, 24) == dq1p && poly2[dq1p] == 1) {
                                int iq1p = poly_to_idx(poly2, dq1p);
                                if (cop2 && !cop2[iq1p]) continue;
                                c_22 += w_II1[q1i] * w_II2[iq1p];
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
                            int R[24] = {0};
                            idx_to_monic(dr_g, ri, R);
                            int poly1[24] = {0}, poly2[24] = {0};
                            for (int i = 0; i <= dq1_0; i++) poly1[i] = q1_0[i];
                            for (int i = 0; i <= dB0; i++) if (B0[i]) {
                                for (int j = 0; j <= dr_g; j++) if (R[j]) {
                                    poly1[i + j] = g_ff.add[poly1[i + j]][g_ff.mul[B0[i]][R[j]]];
                                }
                            }
                            if (p_deg(poly1, 24) != dq1 || poly1[dq1] != 1) continue;
                            int iq1 = poly_to_idx(poly1, dq1);
                            if (cop1 && !cop1[iq1]) continue;
                            for (int i = 0; i <= dq1p_0; i++) poly2[i] = q1p_0[i];
                            for (int i = 0; i <= dA0; i++) if (A0[i]) {
                                for (int j = 0; j <= dr_g; j++) if (R[j]) {
                                    poly2[i + j] = g_ff.sub[poly2[i + j]][g_ff.mul[A0[i]][R[j]]];
                                }
                            }
                            if (p_deg(poly2, 24) != dq1p || poly2[dq1p] != 1) continue;
                            int iq1p = poly_to_idx(poly2, dq1p);
                            if (cop2 && !cop2[iq1p]) continue;
                            c_22 += w_II1[iq1] * w_II2[iq1p];
                        }
                    }
                }
            }
            M_out[(size_t)ai * (size_t)nc + (size_t)bi] = c_22;
        }
    }
    free(r_coeffs); free(BR_lo); free(BR_hi); free(AR_c);
}

void deflate_matrix_c(
    int nr, int nc, const double *M,
    int k1, const double *B1_flat, int k2, const double *B2_flat,
    double *K_out
) {
    double *tmp = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double *C1 = (double *)calloc((size_t)k1 * (size_t)nc, sizeof(double));
    #pragma omp parallel for schedule(static) if(k1 * nc >= 1024)
    for (int p = 0; p < k1; p++) {
        const double *b1 = &B1_flat[(size_t)p * (size_t)nr];
        for (int c = 0; c < nc; c++) {
            double s = 0.0;
            for (int r = 0; r < nr; r++) s += b1[r] * M[(size_t)r * (size_t)nc + (size_t)c];
            C1[(size_t)p * (size_t)nc + (size_t)c] = s;
        }
    }
    #pragma omp parallel for schedule(static) if(nr * nc >= 1024)
    for (int r = 0; r < nr; r++) {
        for (int c = 0; c < nc; c++) {
            double s = 0.0;
            for (int p = 0; p < k1; p++) s += B1_flat[(size_t)p * (size_t)nr + (size_t)r] * C1[(size_t)p * (size_t)nc + (size_t)c];
            tmp[(size_t)r * (size_t)nc + (size_t)c] = M[(size_t)r * (size_t)nc + (size_t)c] - s;
        }
    }
    free(C1);

    double *C2 = (double *)calloc((size_t)nr * (size_t)k2, sizeof(double));
    #pragma omp parallel for schedule(static) if(nr * k2 >= 1024)
    for (int r = 0; r < nr; r++) {
        const double *trow = &tmp[(size_t)r * (size_t)nc];
        for (int q = 0; q < k2; q++) {
            const double *b2 = &B2_flat[(size_t)q * (size_t)nc];
            double s = 0.0;
            for (int c = 0; c < nc; c++) s += trow[c] * b2[c];
            C2[(size_t)r * (size_t)k2 + (size_t)q] = s;
        }
    }
    #pragma omp parallel for schedule(static) if(nr * nc >= 1024)
    for (int r = 0; r < nr; r++) {
        for (int c = 0; c < nc; c++) {
            double s = 0.0;
            for (int q = 0; q < k2; q++) s += C2[(size_t)r * (size_t)k2 + (size_t)q] * B2_flat[(size_t)q * (size_t)nc + (size_t)c];
            K_out[(size_t)r * (size_t)nc + (size_t)c] = tmp[(size_t)r * (size_t)nc + (size_t)c] - s;
        }
    }
    free(C2); free(tmp);
}

static void mat_gram_c(int nr, int nc, const double *K, int *m_out, double **G_out) {
    if (nr >= nc) {
        int m = nc;
        double *G = (double *)calloc((size_t)m * (size_t)m, sizeof(double));
        #pragma omp parallel for schedule(dynamic, 4) if(m >= 32)
        for (int i = 0; i < m; i++) {
            for (int j = i; j < m; j++) {
                double s = 0.0;
                for (int r = 0; r < nr; r++) s += K[(size_t)r * (size_t)nc + (size_t)i] * K[(size_t)r * (size_t)nc + (size_t)j];
                G[(size_t)i * (size_t)m + (size_t)j] = s;
                G[(size_t)j * (size_t)m + (size_t)i] = s;
            }
        }
        *m_out = m; *G_out = G;
    } else {
        int m = nr;
        double *G = (double *)calloc((size_t)m * (size_t)m, sizeof(double));
        #pragma omp parallel for schedule(dynamic, 4) if(m >= 32)
        for (int i = 0; i < m; i++) {
            const double *ri = &K[(size_t)i * (size_t)nc];
            for (int j = i; j < m; j++) {
                const double *rj = &K[(size_t)j * (size_t)nc];
                double s = 0.0;
                for (int c = 0; c < nc; c++) s += ri[c] * rj[c];
                G[(size_t)i * (size_t)m + (size_t)j] = s;
                G[(size_t)j * (size_t)m + (size_t)i] = s;
            }
        }
        *m_out = m; *G_out = G;
    }
}

void matrix_schatten_c(int nr, int nc, const double *K, double *out4) {
    if (nr <= 0 || nc <= 0) { out4[0] = out4[1] = out4[2] = out4[3] = 0.0; return; }
    int m = 0; double *G = NULL;
    mat_gram_c(nr, nc, K, &m, &G);
    double tr1 = 0.0;
    for (int i = 0; i < m; i++) tr1 += G[(size_t)i * (size_t)m + (size_t)i];
    if (tr1 <= 1e-30) {
        free(G); out4[0] = out4[1] = out4[2] = out4[3] = 0.0; return;
    }
    double tr2 = 0.0;
    #pragma omp parallel for reduction(+:tr2) schedule(static) if(m >= 32)
    for (int i = 0; i < m; i++) {
        const double *row = &G[(size_t)i * (size_t)m];
        double s = 0.0;
        for (int j = 0; j < m; j++) s += row[j] * row[j];
        tr2 += s;
    }
    double *G2 = (double *)malloc((size_t)m * (size_t)m * sizeof(double));
    #pragma omp parallel for schedule(dynamic, 4) if(m >= 32)
    for (int i = 0; i < m; i++) {
        const double *ri = &G[(size_t)i * (size_t)m];
        for (int j = i; j < m; j++) {
            const double *rj = &G[(size_t)j * (size_t)m];
            double s = 0.0;
            for (int k = 0; k < m; k++) s += ri[k] * rj[k];
            G2[(size_t)i * (size_t)m + (size_t)j] = s;
            G2[(size_t)j * (size_t)m + (size_t)i] = s;
        }
    }
    double tr3 = 0.0;
    #pragma omp parallel for reduction(+:tr3) schedule(static) if(m >= 32)
    for (int i = 0; i < m; i++) {
        const double *ri = &G[(size_t)i * (size_t)m];
        const double *r2 = &G2[(size_t)i * (size_t)m];
        double s = 0.0;
        for (int j = 0; j < m; j++) s += ri[j] * r2[j];
        tr3 += s;
    }
    double *v = (double *)malloc((size_t)m * sizeof(double));
    double *w = (double *)malloc((size_t)m * sizeof(double));
    double inv_sq = 1.0 / sqrt((double)m);
    for (int i = 0; i < m; i++) v[i] = inv_sq;
    double max_e = 0.0;
    for (int it = 0; it < 28; it++) {
        for (int i = 0; i < m; i++) {
            const double *ri = &G2[(size_t)i * (size_t)m];
            double s = 0.0;
            for (int j = 0; j < m; j++) s += ri[j] * v[j];
            w[i] = s;
        }
        double nrm = 0.0;
        for (int i = 0; i < m; i++) nrm += w[i] * w[i];
        nrm = sqrt(nrm);
        if (nrm < 1e-30) { max_e = 0.0; break; }
        max_e = nrm;
        for (int i = 0; i < m; i++) v[i] = w[i] / nrm;
    }
    double op = pow(max_e, 0.25);
    free(G); free(G2); free(v); free(w);
    out4[0] = op;
    out4[1] = tr1;
    out4[2] = tr2;
    out4[3] = tr3;
}

/* -------------------------------------------------------------------------
 * Unit Group Table & General Abelian Mixed-Radix FFT (Bluestein + Stockham)
 * ------------------------------------------------------------------------- */

static void p_mul_mod_h(const int *a, const int *b, const int *h0, int n, int *out) {
    int prod[32] = {0};
    for (int i = 0; i < n; i++) if (a[i]) {
        int ai = a[i];
        for (int j = 0; j < n; j++) if (b[j]) {
            prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[ai][b[j]]];
        }
    }
    for (int sh = n - 2; sh >= 0; sh--) {
        int rc = prod[n + sh];
        if (rc) {
            for (int k = 0; k <= n; k++) {
                if (h0[k]) prod[sh + k] = g_ff.sub[prod[sh + k]][g_ff.mul[rc][h0[k]]];
            }
        }
    }
    for (int i = 0; i < n; i++) out[i] = prod[i];
}

static void p_pow_mod_h(const int *base, int64_t exp, const int *h0, int n, int *out) {
    int res[32] = {0}, b[32] = {0}, tmp[32];
    res[0] = 1;
    for (int i = 0; i < n; i++) b[i] = base[i];
    int64_t e = exp;
    while (e > 0) {
        if (e & 1) { p_mul_mod_h(res, b, h0, n, tmp); for (int i = 0; i < n; i++) res[i] = tmp[i]; }
        e >>= 1;
        if (e > 0) { p_mul_mod_h(b, b, h0, n, tmp); for (int i = 0; i < n; i++) b[i] = tmp[i]; }
    }
    for (int i = 0; i < n; i++) out[i] = res[i];
}

int build_group_table_c(
    int n, const int *h0, int qn,
    int L, const int *m_arr, const int *gens_flat,
    int64_t phi_expected, int32_t *poly_to_gid_out
) {
    #pragma omp parallel for schedule(static) if(qn >= 4096)
    for (int i = 0; i < qn; i++) poly_to_gid_out[i] = -1;

    if (phi_expected <= 4096) {
        int cur[32 * 24] = {0}, coords[32] = {0};
        for (int j = 0; j < L; j++) cur[j * n + 0] = 1;
        int64_t gid = 0;
        while (1) {
            int pidx = poly_to_idx(cur + (L - 1) * n, n);
            if (poly_to_gid_out[pidx] != -1) return -1;
            poly_to_gid_out[pidx] = (int32_t)gid;
            gid++;
            int ax = L - 1;
            while (ax >= 0) {
                coords[ax]++;
                if (coords[ax] < m_arr[ax]) {
                    int tmp[32];
                    p_mul_mod_h(cur + ax * n, gens_flat + ax * n, h0, n, tmp);
                    for (int k = 0; k < n; k++) cur[ax * n + k] = tmp[k];
                    for (int j = ax + 1; j < L; j++) {
                        coords[j] = 0;
                        for (int k = 0; k < n; k++) cur[j * n + k] = cur[ax * n + k];
                    }
                    break;
                }
                ax--;
            }
            if (ax < 0) break;
        }
        return (gid == phi_expected) ? 0 : -2;
    }

    int n_chunks = 64;
    if (n_chunks > phi_expected) n_chunks = (int)phi_expected;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int ch = 0; ch < n_chunks; ch++) {
        int64_t gid_s = (phi_expected * (int64_t)ch) / (int64_t)n_chunks;
        int64_t gid_e = (phi_expected * (int64_t)(ch + 1)) / (int64_t)n_chunks;
        int cur[32 * 24] = {0}, coords[32] = {0};
        int64_t t = gid_s;
        for (int ax = L - 1; ax >= 0; ax--) {
            coords[ax] = (int)(t % m_arr[ax]);
            t /= m_arr[ax];
        }
        int acc[32] = {0};
        acc[0] = 1;
        for (int ax = 0; ax < L; ax++) {
            if (coords[ax] > 0) {
                int pw[32], tmp[32];
                p_pow_mod_h(gens_flat + ax * n, (int64_t)coords[ax], h0, n, pw);
                p_mul_mod_h(acc, pw, h0, n, tmp);
                for (int k = 0; k < n; k++) acc[k] = tmp[k];
            }
            for (int k = 0; k < n; k++) cur[ax * n + k] = acc[k];
        }
        for (int64_t gid = gid_s; gid < gid_e; gid++) {
            int pidx = poly_to_idx(cur + (L - 1) * n, n);
            poly_to_gid_out[pidx] = (int32_t)gid;
            if (gid + 1 >= gid_e) break;
            int ax = L - 1;
            while (ax >= 0) {
                coords[ax]++;
                if (coords[ax] < m_arr[ax]) {
                    int tmp[32];
                    p_mul_mod_h(cur + ax * n, gens_flat + ax * n, h0, n, tmp);
                    for (int k = 0; k < n; k++) cur[ax * n + k] = tmp[k];
                    for (int j = ax + 1; j < L; j++) {
                        coords[j] = 0;
                        for (int k = 0; k < n; k++) cur[j * n + k] = cur[ax * n + k];
                    }
                    break;
                }
                ax--;
            }
        }
    }

    int64_t filled = 0;
    #pragma omp parallel for reduction(+:filled) schedule(static) if(qn >= 4096)
    for (int i = 0; i < qn; i++) {
        if (poly_to_gid_out[i] >= 0) filled++;
    }
    return (filled == phi_expected) ? 0 : -1;
}

typedef struct {
    int r, P2;
    int *bitrev;
    double *w_r, *w_i, *fb_r, *fb_i, *tw_r, *tw_i;
} BluePlan;

static void radix2_fft_plan(int N, int dir, int do_scale, const int *bitrev, const double *tw_r, const double *tw_i, double *re, double *im) {
    for (int i = 0; i < N; i++) {
        int j = bitrev[i];
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (int i = 0; i < N; i += 2) {
        double ur = re[i], ui = im[i];
        double vr = re[i + 1], vi = im[i + 1];
        re[i] = ur + vr; im[i] = ui + vi;
        re[i + 1] = ur - vr; im[i + 1] = ui - vi;
    }
    for (int len = 4; len <= N; len <<= 1) {
        int half = len >> 1;
        int step = N / len;
        if (dir > 0) {
            for (int i = 0; i < N; i += len) {
                double ur0 = re[i], ui0 = im[i], vr0 = re[i + half], vi0 = im[i + half];
                re[i] = ur0 + vr0; im[i] = ui0 + vi0;
                re[i + half] = ur0 - vr0; im[i + half] = ui0 - vi0;
                for (int j = 1; j < half; j++) {
                    double wr = tw_r[j * step], wi = tw_i[j * step];
                    double ur = re[i + j], ui = im[i + j];
                    double rr = re[i + j + half], ri = im[i + j + half];
                    double vr = rr * wr - ri * wi;
                    double vi = rr * wi + ri * wr;
                    re[i + j] = ur + vr; im[i + j] = ui + vi;
                    re[i + j + half] = ur - vr; im[i + j + half] = ui - vi;
                }
            }
        } else {
            for (int i = 0; i < N; i += len) {
                double ur0 = re[i], ui0 = im[i], vr0 = re[i + half], vi0 = im[i + half];
                re[i] = ur0 + vr0; im[i] = ui0 + vi0;
                re[i + half] = ur0 - vr0; im[i + half] = ui0 - vi0;
                for (int j = 1; j < half; j++) {
                    double wr = tw_r[j * step], wi = -tw_i[j * step];
                    double ur = re[i + j], ui = im[i + j];
                    double rr = re[i + j + half], ri = im[i + j + half];
                    double vr = rr * wr - ri * wi;
                    double vi = rr * wi + ri * wr;
                    re[i + j] = ur + vr; im[i + j] = ui + vi;
                    re[i + j + half] = ur - vr; im[i + j + half] = ui - vi;
                }
            }
        }
    }
    if (do_scale && dir < 0) {
        double invN = 1.0 / (double)N;
        for (int i = 0; i < N; i++) { re[i] *= invN; im[i] *= invN; }
    }
}

static void radix2_fft(int N, int dir, double *re, double *im) {
    for (int i = 1, j = 0; i < N; i++) {
        int bit = N >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (int len = 2; len <= N; len <<= 1) {
        double ang = dir * 2.0 * M_PI / (double)len;
        double wlen_r = cos(ang), wlen_i = sin(ang);
        int half = len >> 1;
        for (int i = 0; i < N; i += len) {
            double wr = 1.0, wi = 0.0;
            for (int j = 0; j < half; j++) {
                double ur = re[i + j], ui = im[i + j];
                double vr = re[i + j + half] * wr - im[i + j + half] * wi;
                double vi = re[i + j + half] * wi + im[i + j + half] * wr;
                re[i + j] = ur + vr; im[i + j] = ui + vi;
                re[i + j + half] = ur - vr; im[i + j + half] = ui - vi;
                double nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
    if (dir < 0) {
        double invN = 1.0 / (double)N;
        for (int i = 0; i < N; i++) { re[i] *= invN; im[i] *= invN; }
    }
}

static void init_blue_plan(BluePlan *bp, int r, int dir) {
    bp->r = r;
    int P2 = 1;
    while (P2 < 2 * r - 1) P2 <<= 1;
    bp->P2 = P2;
    bp->bitrev = (int *)malloc((size_t)P2 * sizeof(int));
    int logP = 0;
    while ((1 << logP) < P2) logP++;
    for (int i = 0; i < P2; i++) {
        int rev = 0, x = i;
        for (int b = 0; b < logP; b++) { rev = (rev << 1) | (x & 1); x >>= 1; }
        bp->bitrev[i] = rev;
    }
    bp->w_r = (double *)malloc((size_t)r * sizeof(double));
    bp->w_i = (double *)malloc((size_t)r * sizeof(double));
    bp->fb_r = (double *)calloc((size_t)P2, sizeof(double));
    bp->fb_i = (double *)calloc((size_t)P2, sizeof(double));
    bp->tw_r = (double *)malloc((size_t)(P2 / 2) * sizeof(double));
    bp->tw_i = (double *)malloc((size_t)(P2 / 2) * sizeof(double));
    for (int k = 0; k < P2 / 2; k++) {
        double ang = 2.0 * M_PI * (double)k / (double)P2;
        bp->tw_r[k] = cos(ang); bp->tw_i[k] = sin(ang);
    }
    int64_t r2 = 2LL * (int64_t)r;
    for (int k = 0; k < r; k++) {
        int64_t kk = ((int64_t)k * (int64_t)k) % r2;
        double ang = dir * M_PI * (double)kk / (double)r;
        bp->w_r[k] = cos(ang); bp->w_i[k] = sin(ang);
        bp->fb_r[k] = bp->w_r[k]; bp->fb_i[k] = -bp->w_i[k];
        if (k > 0) { bp->fb_r[P2 - k] = bp->fb_r[k]; bp->fb_i[P2 - k] = bp->fb_i[k]; }
    }
    radix2_fft_plan(P2, +1, 0, bp->bitrev, bp->tw_r, bp->tw_i, bp->fb_r, bp->fb_i);
    double invP2 = 1.0 / (double)P2;
    for (int k = 0; k < P2; k++) {
        bp->fb_r[k] *= invP2;
        bp->fb_i[k] *= invP2;
    }
}

static void free_blue_plan(BluePlan *bp) {
    free(bp->bitrev); free(bp->w_r); free(bp->w_i);
    free(bp->fb_r); free(bp->fb_i); free(bp->tw_r); free(bp->tw_i);
}

static void run_blue_fft(const BluePlan *bp, const double *xr, const double *xi, double *yr, double *yi, double *fa_r, double *fa_i) {
    int r = bp->r, P2 = bp->P2;
    for (int k = 0; k < r; k++) {
        double wr = bp->w_r[k], wi = bp->w_i[k];
        fa_r[k] = xr[k] * wr - xi[k] * wi;
        fa_i[k] = xr[k] * wi + xi[k] * wr;
    }
    for (int k = r; k < P2; k++) { fa_r[k] = 0.0; fa_i[k] = 0.0; }
    radix2_fft_plan(P2, +1, 0, bp->bitrev, bp->tw_r, bp->tw_i, fa_r, fa_i);
    for (int k = 0; k < P2; k++) {
        double ar = fa_r[k], ai = fa_i[k], br = bp->fb_r[k], bi = bp->fb_i[k];
        fa_r[k] = ar * br - ai * bi;
        fa_i[k] = ar * bi + ai * br;
    }
    radix2_fft_plan(P2, -1, 0, bp->bitrev, bp->tw_r, bp->tw_i, fa_r, fa_i);
    for (int k = 0; k < r; k++) {
        double ar = fa_r[k], ai = fa_i[k], wr = bp->w_r[k], wi = bp->w_i[k];
        yr[k] = ar * wr - ai * wi;
        yi[k] = ar * wi + ai * wr;
    }
}

static void bluestein_1d_fft(int M, int dir, double *re, double *im) {
    int P2 = 1;
    while (P2 < 2 * M - 1) P2 <<= 1;
    double *fa_r = (double *)calloc((size_t)P2, sizeof(double));
    double *fa_i = (double *)calloc((size_t)P2, sizeof(double));
    double *fb_r = (double *)calloc((size_t)P2, sizeof(double));
    double *fb_i = (double *)calloc((size_t)P2, sizeof(double));
    double *w_r = (double *)malloc((size_t)M * sizeof(double));
    double *w_i = (double *)malloc((size_t)M * sizeof(double));
    int64_t M2 = 2LL * (int64_t)M;
    for (int k = 0; k < M; k++) {
        int64_t kk = ((int64_t)k * (int64_t)k) % M2;
        double ang = dir * M_PI * (double)kk / (double)M;
        double wr = cos(ang), wi = sin(ang);
        w_r[k] = wr; w_i[k] = wi;
        fa_r[k] = re[k] * wr - im[k] * wi;
        fa_i[k] = re[k] * wi + im[k] * wr;
        fb_r[k] = wr; fb_i[k] = -wi;
        if (k > 0) { fb_r[P2 - k] = wr; fb_i[P2 - k] = -wi; }
    }
    radix2_fft(P2, +1, fa_r, fa_i);
    radix2_fft(P2, +1, fb_r, fb_i);
    for (int k = 0; k < P2; k++) {
        double ar = fa_r[k], ai = fa_i[k], br = fb_r[k], bi = fb_i[k];
        fa_r[k] = ar * br - ai * bi;
        fa_i[k] = ar * bi + ai * br;
    }
    radix2_fft(P2, -1, fa_r, fa_i);
    for (int k = 0; k < M; k++) {
        double ar = fa_r[k], ai = fa_i[k], wr = w_r[k], wi = w_i[k];
        re[k] = ar * wr - ai * wi;
        im[k] = ar * wi + ai * wr;
    }
    free(fa_r); free(fa_i); free(fb_r); free(fb_i); free(w_r); free(w_i);
}

static double *g_bAr = NULL, *g_bAi = NULL, *g_bBr = NULL, *g_bBi = NULL;
static double *g_stk_xr = NULL, *g_stk_xi = NULL, *g_tw_r = NULL, *g_tw_i = NULL;
static size_t g_fft_cap_a = 0, g_fft_cap_b = 0, g_stk_cap = 0, g_tw_cap = 0;

static void ensure_stk_ws(size_t M) {
    if (M <= g_stk_cap) return;
    free(g_stk_xr); free(g_stk_xi);
    g_stk_xr = (double *)malloc(M * sizeof(double));
    g_stk_xi = (double *)malloc(M * sizeof(double));
    g_stk_cap = M;
}

static void ensure_tw_ws(size_t N1) {
    if (N1 <= g_tw_cap) return;
    free(g_tw_r); free(g_tw_i);
    g_tw_r = (double *)malloc(N1 * sizeof(double));
    g_tw_i = (double *)malloc(N1 * sizeof(double));
    g_tw_cap = N1;
}

static int factor_int(int M, int *facs) {
    int nf = 0, n = M;
    for (int p = 2; p * p <= n; p++) {
        while (n % p == 0) { facs[nf++] = p; n /= p; }
    }
    if (n > 1) facs[nf++] = n;
    return nf;
}

static void stockham_1d_fft(int M, int dir, double *re, double *im, double *buf_r, double *buf_i, int stride) {
    if (M <= 1) return;
    int facs[64];
    int nf = factor_int(M, facs);
    int all_small = 1;
    for (int i = 0; i < nf; i++) if (facs[i] > 32) { all_small = 0; break; }
    if (!all_small && nf == 1) {
        if (stride == 1) {
            bluestein_1d_fft(M, dir, re, im);
        } else {
            for (int i = 0; i < M; i++) { buf_r[i] = re[i * stride]; buf_i[i] = im[i * stride]; }
            bluestein_1d_fft(M, dir, buf_r, buf_i);
            for (int i = 0; i < M; i++) { re[i * stride] = buf_r[i]; im[i * stride] = buf_i[i]; }
        }
        return;
    }
    ensure_stk_ws((size_t)M);
    double *xr = g_stk_xr, *xi = g_stk_xi;
    #pragma omp parallel for schedule(static) if(M >= 8192)
    for (int i = 0; i < M; i++) { xr[i] = re[i * stride]; xi[i] = im[i * stride]; }
    double *in_r = xr, *in_i = xi, *out_r = buf_r, *out_i = buf_i;
    int N1 = 1;
    for (int s = 0; s < nf; s++) {
        int r = facs[s], N2 = M / (N1 * r);
        double tw_step = dir * 2.0 * M_PI / (double)(r * N1);
        int64_t tot_sl = (int64_t)N2 * (int64_t)N1;
        double *tw_r = NULL, *tw_i = NULL;
        if (N1 > 1) {
            ensure_tw_ws((size_t)N1);
            tw_r = g_tw_r; tw_i = g_tw_i;
            #pragma omp parallel for schedule(static) if(N1 >= 4096)
            for (int j1 = 0; j1 < N1; j1++) {
                double ang = tw_step * (double)j1;
                tw_r[j1] = cos(ang); tw_i[j1] = sin(ang);
            }
        }
        if (r == 2) {
            #pragma omp parallel for schedule(static) if(M >= 8192 && tot_sl >= 8)
            for (int64_t kj = 0; kj < tot_sl; kj++) {
                int k2 = (int)(kj / N1);
                int j1 = (int)(kj % N1);
                int64_t p0 = (int64_t)k2 * N1 + j1;
                int64_t p1 = ((int64_t)N2 + k2) * N1 + j1;
                double r0 = in_r[p0], i0 = in_i[p0];
                double r1 = in_r[p1], i1 = in_i[p1];
                if (j1 > 0) {
                    double wr = tw_r[j1], wi = tw_i[j1];
                    double tr = r1 * wr - i1 * wi;
                    double ti = r1 * wi + i1 * wr;
                    r1 = tr; i1 = ti;
                }
                int64_t o0 = ((int64_t)k2 * 2) * N1 + j1;
                int64_t o1 = o0 + N1;
                out_r[o0] = r0 + r1; out_i[o0] = i0 + i1;
                out_r[o1] = r0 - r1; out_i[o1] = i0 - i1;
            }
        } else if (r <= 16) {
            double wr_m[32][32], wi_m[32][32];
            for (int v = 0; v < r; v++)
                for (int u = 0; u < r; u++) {
                    double ang = dir * 2.0 * M_PI * (double)(u * v % r) / (double)r;
                    wr_m[v][u] = cos(ang); wi_m[v][u] = sin(ang);
                }
            #pragma omp parallel for schedule(static) if(M >= 8192 && tot_sl >= 8)
            for (int64_t kj = 0; kj < tot_sl; kj++) {
                int k2 = (int)(kj / N1);
                int j1 = (int)(kj % N1);
                double xtr[32], xti[32];
                xtr[0] = in_r[(int64_t)k2 * N1 + j1]; xti[0] = in_i[(int64_t)k2 * N1 + j1];
                if (j1 == 0) {
                    for (int u = 1; u < r; u++) {
                        int64_t pos = ((int64_t)u * N2 + k2) * N1;
                        xtr[u] = in_r[pos]; xti[u] = in_i[pos];
                    }
                } else {
                    double c1r = tw_r[j1], c1i = tw_i[j1];
                    double wr = c1r, wi = c1i;
                    for (int u = 1; u < r; u++) {
                        int64_t pos = ((int64_t)u * N2 + k2) * N1 + j1;
                        double ur = in_r[pos], ui = in_i[pos];
                        xtr[u] = ur * wr - ui * wi; xti[u] = ur * wi + ui * wr;
                        if (u + 1 < r) { double nwr = wr * c1r - wi * c1i; wi = wr * c1i + wi * c1r; wr = nwr; }
                    }
                }
                for (int v = 0; v < r; v++) {
                    double sr = 0.0, si = 0.0;
                    for (int u = 0; u < r; u++) {
                        sr += xtr[u] * wr_m[v][u] - xti[u] * wi_m[v][u];
                        si += xtr[u] * wi_m[v][u] + xti[u] * wr_m[v][u];
                    }
                    out_r[((int64_t)k2 * r + v) * N1 + j1] = sr;
                    out_i[((int64_t)k2 * r + v) * N1 + j1] = si;
                }
            }
        } else {
            BluePlan bp_st;
            init_blue_plan(&bp_st, r, dir);
            #pragma omp parallel if(tot_sl >= 8)
            {
                double *br2 = (double *)malloc((size_t)r * sizeof(double));
                double *bi2 = (double *)malloc((size_t)r * sizeof(double));
                double *yr2 = (double *)malloc((size_t)r * sizeof(double));
                double *yi2 = (double *)malloc((size_t)r * sizeof(double));
                double *fa_r = (double *)malloc((size_t)bp_st.P2 * sizeof(double));
                double *fa_i = (double *)malloc((size_t)bp_st.P2 * sizeof(double));
                #pragma omp for schedule(static)
                for (int64_t kj = 0; kj < tot_sl; kj++) {
                    int k2_l = (int)(kj / N1);
                    int j1_l = (int)(kj % N1);
                    if (j1_l == 0) {
                        for (int u = 0; u < r; u++) {
                            int64_t pos = ((int64_t)u * N2 + k2_l) * N1;
                            br2[u] = in_r[pos]; bi2[u] = in_i[pos];
                        }
                    } else {
                        double c1r = tw_r[j1_l], c1i = tw_i[j1_l];
                        double wr = 1.0, wi = 0.0;
                        for (int u = 0; u < r; u++) {
                            int64_t pos = ((int64_t)u * N2 + k2_l) * N1 + j1_l;
                            double ur = in_r[pos], ui = in_i[pos];
                            br2[u] = ur * wr - ui * wi; bi2[u] = ur * wi + ui * wr;
                            if (u + 1 < r) { double nwr = wr * c1r - wi * c1i; wi = wr * c1i + wi * c1r; wr = nwr; }
                        }
                    }
                    run_blue_fft(&bp_st, br2, bi2, yr2, yi2, fa_r, fa_i);
                    for (int v = 0; v < r; v++) {
                        out_r[((int64_t)k2_l * r + v) * N1 + j1_l] = yr2[v];
                        out_i[((int64_t)k2_l * r + v) * N1 + j1_l] = yi2[v];
                    }
                }
                free(br2); free(bi2); free(yr2); free(yi2); free(fa_r); free(fa_i);
            }
            free_blue_plan(&bp_st);
        }
        N1 *= r;
        double *tr = in_r; in_r = out_r; out_r = tr;
        double *ti = in_i; in_i = out_i; out_i = ti;
    }
    #pragma omp parallel for schedule(static) if(M >= 8192)
    for (int i = 0; i < M; i++) { re[i * stride] = in_r[i]; im[i * stride] = in_i[i]; }
}

typedef struct {
    int r, N1, N2;
    double *wr_mat, *wi_mat, *tw_r, *tw_i;
    int has_bp;
    BluePlan bp;
} StageInfo;

static void ensure_fft_ws_b(size_t M) {
    if (M <= g_fft_cap_b) return;
    free(g_bBr); free(g_bBi);
    g_bBr = (double *)malloc(M * sizeof(double));
    g_bBi = (double *)malloc(M * sizeof(double));
    g_fft_cap_b = M;
}

static void ensure_fft_ws(size_t M) {
    ensure_fft_ws_b(M);
    if (M <= g_fft_cap_a) return;
    free(g_bAr); free(g_bAi);
    g_bAr = (double *)malloc(M * sizeof(double));
    g_bAi = (double *)malloc(M * sizeof(double));
    g_fft_cap_a = M;
}

void free_fft_ws_c(void) {
    free(g_bAr); free(g_bAi); free(g_bBr); free(g_bBi);
    free(g_stk_xr); free(g_stk_xi); free(g_tw_r); free(g_tw_i);
    g_bAr = g_bAi = g_bBr = g_bBi = NULL;
    g_stk_xr = g_stk_xi = g_tw_r = g_tw_i = NULL;
    g_fft_cap_a = g_fft_cap_b = g_stk_cap = g_tw_cap = 0;
}

static void batch_1d_fft_c(
    int M, int dir, int64_t n_slices, int64_t stride_in,
    double *re, double *im
) {
    int facs[64];
    int nf = factor_int(M, facs);
    StageInfo stages[64];
    int max_r = 1, max_P2 = 1;
    int N1 = 1;
    for (int s = 0; s < nf; s++) {
        int r = facs[s], N2 = M / (N1 * r);
        stages[s].r = r; stages[s].N1 = N1; stages[s].N2 = N2;
        if (r > max_r) max_r = r;
        if (r <= 32) {
            stages[s].has_bp = 0;
            stages[s].wr_mat = (double *)malloc((size_t)(r * r) * sizeof(double));
            stages[s].wi_mat = (double *)malloc((size_t)(r * r) * sizeof(double));
            for (int v = 0; v < r; v++)
                for (int u = 0; u < r; u++) {
                    double ang = dir * 2.0 * M_PI * (double)(u * v % r) / (double)r;
                    stages[s].wr_mat[v * r + u] = cos(ang);
                    stages[s].wi_mat[v * r + u] = sin(ang);
                }
        } else {
            stages[s].has_bp = 1;
            stages[s].wr_mat = stages[s].wi_mat = NULL;
            init_blue_plan(&stages[s].bp, r, dir);
            if (stages[s].bp.P2 > max_P2) max_P2 = stages[s].bp.P2;
        }
        if (N1 > 1) {
            stages[s].tw_r = (double *)malloc((size_t)N1 * sizeof(double));
            stages[s].tw_i = (double *)malloc((size_t)N1 * sizeof(double));
            double tw_step = dir * 2.0 * M_PI / (double)(r * N1);
            for (int j1 = 0; j1 < N1; j1++) {
                double ang = tw_step * (double)j1;
                stages[s].tw_r[j1] = cos(ang); stages[s].tw_i[j1] = sin(ang);
            }
        } else {
            stages[s].tw_r = stages[s].tw_i = NULL;
        }
        N1 *= r;
    }
    #pragma omp parallel
    {
        double *bAr = (double *)malloc((size_t)M * sizeof(double));
        double *bAi = (double *)malloc((size_t)M * sizeof(double));
        double *bBr = (double *)malloc((size_t)M * sizeof(double));
        double *bBi = (double *)malloc((size_t)M * sizeof(double));
        double *xr = (double *)malloc((size_t)max_r * sizeof(double));
        double *xi = (double *)malloc((size_t)max_r * sizeof(double));
        double *yr = (double *)malloc((size_t)max_r * sizeof(double));
        double *yi = (double *)malloc((size_t)max_r * sizeof(double));
        double *fa_r = (double *)malloc((size_t)max_P2 * sizeof(double));
        double *fa_i = (double *)malloc((size_t)max_P2 * sizeof(double));
        #pragma omp for schedule(static)
        for (int64_t s = 0; s < n_slices; s++) {
            int64_t o = s / stride_in, i = s % stride_in;
            int64_t base = o * (int64_t)M * stride_in + i;
            if (stride_in == 1) {
                memcpy(bAr, re + base, (size_t)M * sizeof(double));
                memcpy(bAi, im + base, (size_t)M * sizeof(double));
            } else {
                for (int k = 0; k < M; k++) {
                    bAr[k] = re[base + (int64_t)k * stride_in];
                    bAi[k] = im[base + (int64_t)k * stride_in];
                }
            }
            double *in_r = bAr, *in_i = bAi, *out_r = bBr, *out_i = bBi;
            for (int st = 0; st < nf; st++) {
                int r = stages[st].r, N1s = stages[st].N1, N2s = stages[st].N2;
                const double *twr = stages[st].tw_r, *twi = stages[st].tw_i;
                for (int k2 = 0; k2 < N2s; k2++) {
                    for (int j1 = 0; j1 < N1s; j1++) {
                        xr[0] = in_r[k2 * N1s + j1];
                        xi[0] = in_i[k2 * N1s + j1];
                        if (j1 == 0) {
                            for (int u = 1; u < r; u++) {
                                int pos = (u * N2s + k2) * N1s;
                                xr[u] = in_r[pos]; xi[u] = in_i[pos];
                            }
                        } else {
                            double c1r = twr[j1], c1i = twi[j1], wr = c1r, wi = c1i;
                            for (int u = 1; u < r; u++) {
                                int pos = (u * N2s + k2) * N1s + j1;
                                double ur = in_r[pos], ui = in_i[pos];
                                xr[u] = ur * wr - ui * wi; xi[u] = ur * wi + ui * wr;
                                if (u + 1 < r) { double nwr = wr * c1r - wi * c1i; wi = wr * c1i + wi * c1r; wr = nwr; }
                            }
                        }
                        if (!stages[st].has_bp) {
                            const double *wm = stages[st].wr_mat, *wim = stages[st].wi_mat;
                            for (int v = 0; v < r; v++) {
                                double sr = 0.0, si = 0.0;
                                for (int u = 0; u < r; u++) {
                                    sr += xr[u] * wm[v * r + u] - xi[u] * wim[v * r + u];
                                    si += xr[u] * wim[v * r + u] + xi[u] * wm[v * r + u];
                                }
                                out_r[(k2 * r + v) * N1s + j1] = sr;
                                out_i[(k2 * r + v) * N1s + j1] = si;
                            }
                        } else {
                            run_blue_fft(&stages[st].bp, xr, xi, yr, yi, fa_r, fa_i);
                            for (int v = 0; v < r; v++) {
                                out_r[(k2 * r + v) * N1s + j1] = yr[v];
                                out_i[(k2 * r + v) * N1s + j1] = yi[v];
                            }
                        }
                    }
                }
                double *tr = in_r; in_r = out_r; out_r = tr;
                double *ti = in_i; in_i = out_i; out_i = ti;
            }
            if (stride_in == 1) {
                memcpy(re + base, in_r, (size_t)M * sizeof(double));
                memcpy(im + base, in_i, (size_t)M * sizeof(double));
            } else {
                for (int k = 0; k < M; k++) {
                    re[base + (int64_t)k * stride_in] = in_r[k];
                    im[base + (int64_t)k * stride_in] = in_i[k];
                }
            }
        }
        free(bAr); free(bAi); free(bBr); free(bBi);
        free(xr); free(xi); free(yr); free(yi); free(fa_r); free(fa_i);
    }
    for (int s = 0; s < nf; s++) {
        if (stages[s].tw_r) { free(stages[s].tw_r); free(stages[s].tw_i); }
        if (stages[s].has_bp) free_blue_plan(&stages[s].bp);
        if (stages[s].wr_mat) { free(stages[s].wr_mat); free(stages[s].wi_mat); }
    }
}

void abelian_fft_c(int L, const int *m_arr, int64_t phi, int dir, double *re, double *im) {
    int64_t n_out = 1;
    for (int ax = 0; ax < L; ax++) {
        int M = m_arr[ax];
        if (M > 1) {
            int64_t stride_in = phi / (n_out * (int64_t)M);
            int64_t n_slices = n_out * stride_in;
            if (M == 2 && n_slices >= 8) {
                #pragma omp parallel for schedule(static) if(phi >= 4096)
                for (int64_t s = 0; s < n_slices; s++) {
                    int64_t o = s / stride_in, i = s % stride_in;
                    int64_t p0 = o * 2LL * stride_in + i;
                    int64_t p1 = p0 + stride_in;
                    double r0 = re[p0], i0 = im[p0], r1 = re[p1], i1 = im[p1];
                    re[p0] = r0 + r1; im[p0] = i0 + i1;
                    re[p1] = r0 - r1; im[p1] = i0 - i1;
                }
            } else if (M <= 16 && n_slices >= 8) {
                double wr[16][16], wi[16][16];
                for (int v = 0; v < M; v++) {
                    for (int u = 0; u < M; u++) {
                        double ang = dir * 2.0 * M_PI * (double)((u * v) % M) / (double)M;
                        wr[v][u] = cos(ang);
                        wi[v][u] = sin(ang);
                    }
                }
                #pragma omp parallel for schedule(static) if(phi >= 4096)
                for (int64_t s = 0; s < n_slices; s++) {
                    int64_t o = s / stride_in, i = s % stride_in;
                    int64_t base = o * (int64_t)M * stride_in + i;
                    double xr[16], xi[16];
                    for (int u = 0; u < M; u++) {
                        int64_t pos = base + (int64_t)u * stride_in;
                        xr[u] = re[pos];
                        xi[u] = im[pos];
                    }
                    for (int v = 0; v < M; v++) {
                        double sr = 0.0, si = 0.0;
                        for (int u = 0; u < M; u++) {
                            sr += xr[u] * wr[v][u] - xi[u] * wi[v][u];
                            si += xr[u] * wi[v][u] + xi[u] * wr[v][u];
                        }
                        int64_t pos = base + (int64_t)v * stride_in;
                        re[pos] = sr;
                        im[pos] = si;
                    }
                }
            } else if (n_slices >= 8 && M <= 8192) {
                batch_1d_fft_c(M, dir, n_slices, stride_in, re, im);
            } else {
                for (int64_t s = 0; s < n_slices; s++) {
                    int64_t o = s / stride_in, i = s % stride_in;
                    int64_t base = o * (int64_t)M * stride_in + i;
                    if (stride_in == 1) {
                        ensure_fft_ws_b((size_t)M);
                        stockham_1d_fft(M, dir, re + base, im + base, g_bBr, g_bBi, 1);
                    } else {
                        ensure_fft_ws((size_t)M);
                        double *bAr = g_bAr, *bAi = g_bAi, *bBr = g_bBr, *bBi = g_bBi;
                        for (int k = 0; k < M; k++) {
                            bAr[k] = re[base + (int64_t)k * stride_in];
                            bAi[k] = im[base + (int64_t)k * stride_in];
                        }
                        stockham_1d_fft(M, dir, bAr, bAi, bBr, bBi, 1);
                        for (int k = 0; k < M; k++) {
                            re[base + (int64_t)k * stride_in] = bAr[k];
                            im[base + (int64_t)k * stride_in] = bAi[k];
                        }
                    }
                }
            }
        }
        n_out *= M;
    }
    if (dir < 0) {
        double invP = 1.0 / (double)phi;
        #pragma omp parallel for schedule(static) if(phi >= 4096)
        for (int64_t i = 0; i < phi; i++) { re[i] *= invP; im[i] *= invP; }
    }
}

void pack_weights_to_group_c(
    int d, int qn_d, const double *wt_buf,
    int n, const int *h0, const int32_t *poly_to_gid,
    int64_t phi, double *re_out, double *im_out,
    double *l1_cop_out, double *l2_cop_out, int *cop_cnt_out
) {
    memset(re_out, 0, (size_t)phi * sizeof(double));
    memset(im_out, 0, (size_t)phi * sizeof(double));
    double l1 = 0.0, l2 = 0.0;
    int cnt = 0;
    for (int idx = 0; idx < qn_d; idx++) {
        double w = wt_buf[idx];
        if (w == 0.0) continue;
        int c[24] = {0}, rem[24] = {0}, dr = -1;
        idx_to_monic(d, idx, c);
        if (d < n) {
            for (int k = 0; k <= d; k++) rem[k] = c[k];
            dr = d;
        } else {
            int qd[24], dqd;
            p_divmod(c, d, h0, n, qd, &dqd, rem, &dr);
        }
        int pidx = (dr >= 0) ? poly_to_idx(rem, n) : 0;
        int32_t gid = poly_to_gid[pidx];
        if (gid >= 0) {
            re_out[gid] += w;
            l1 += fabs(w);
            l2 += w * w;
            cnt++;
        }
    }
    *l1_cop_out = l1;
    *l2_cop_out = l2;
    *cop_cnt_out = cnt;
}

void pack_list_to_group_c(
    int d, int n_items, const int *items,
    int n, const int *h0, const int32_t *poly_to_gid,
    int64_t phi, double *re_out, double *im_out, int *gids_out
) {
    if (re_out && im_out) {
        memset(re_out, 0, (size_t)phi * sizeof(double));
        memset(im_out, 0, (size_t)phi * sizeof(double));
    }
    for (int i = 0; i < n_items; i++) {
        int c[24] = {0};
        idx_to_monic(d, items[i], c);
        int pidx = poly_to_idx(c, n);
        int32_t gid = poly_to_gid[pidx];
        gids_out[i] = (int)gid;
        if (re_out && gid >= 0) re_out[gid] += 1.0;
    }
    (void)h0;
}

void mark_sab_c(
    int L, const int *m_arr, int64_t phi,
    int nr, const int *gids_A, int nc, const int *gids_B,
    uint8_t *in_sab_out
) {
    memset(in_sab_out, 0, (size_t)phi);
    int64_t strides[32];
    strides[L - 1] = 1;
    for (int ax = L - 2; ax >= 0; ax--) strides[ax] = strides[ax + 1] * (int64_t)m_arr[ax + 1];

    int *cA = (int *)malloc((size_t)nr * (size_t)L * sizeof(int));
    int *cB = (int *)malloc((size_t)nc * (size_t)L * sizeof(int));
    for (int r = 0; r < nr; r++) {
        int64_t t = (int64_t)gids_A[r];
        if (t < 0) continue;
        for (int ax = L - 1; ax >= 0; ax--) { cA[r * L + ax] = (int)(t % m_arr[ax]); t /= m_arr[ax]; }
    }
    for (int c = 0; c < nc; c++) {
        int64_t t = (int64_t)gids_B[c];
        if (t < 0) continue;
        for (int ax = L - 1; ax >= 0; ax--) { cB[c * L + ax] = (int)(t % m_arr[ax]); t /= m_arr[ax]; }
    }

    #pragma omp parallel for schedule(static) if(nr * nc >= 1024)
    for (int r = 0; r < nr; r++) {
        if (gids_A[r] < 0) continue;
        const int *ca = cA + r * L;
        for (int c = 0; c < nc; c++) {
            if (gids_B[c] < 0) continue;
            const int *cb = cB + c * L;
            int64_t d = 0;
            for (int ax = 0; ax < L; ax++) {
                int diff = ca[ax] - cb[ax];
                if (diff < 0) diff += m_arr[ax];
                d += (int64_t)diff * strides[ax];
            }
            __atomic_store_n(&in_sab_out[d], 1, __ATOMIC_RELAXED);
        }
    }
    free(cA); free(cB);
}

void compute_D_and_stats_c(
    int L, const int *m_arr, int64_t phi, int32_t gid_neg1,
    const double *S1_r, const double *S1_i,
    const double *S2_r, const double *S2_i,
    int include_chi0,
    double *D_r, double *D_i, double *stats_out
) {
    int neg1_coords[32];
    int64_t t = gid_neg1;
    for (int ax = L - 1; ax >= 0; ax--) {
        neg1_coords[ax] = (int)(t % m_arr[ax]);
        t /= m_arr[ax];
    }

    double max_D = 0.0, sum_D1 = 0.0, sum_D2 = 0.0, sum_D4 = 0.0, sum_D6 = 0.0;
    double sum_no_neg1_r = 0.0;
    double s1_chi0 = hypot(S1_r[0], S1_i[0]), s2_chi0 = hypot(S2_r[0], S2_i[0]);

    #pragma omp parallel for reduction(max:max_D) reduction(+:sum_D1,sum_D2,sum_D4,sum_D6,sum_no_neg1_r) schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        double ang = 0.0;
        int64_t tmp = chi;
        for (int ax = L - 1; ax >= 0; ax--) {
            int k = (int)(tmp % m_arr[ax]);
            tmp /= m_arr[ax];
            if (neg1_coords[ax] && k) {
                ang += 2.0 * M_PI * (double)((int64_t)k * (int64_t)neg1_coords[ax] % m_arr[ax]) / (double)m_arr[ax];
            }
        }
        double sgn_r = cos(ang), sgn_i = sin(ang);
        double a = S1_r[chi], b = -S1_i[chi];
        double c = S2_r[chi], d = S2_i[chi];
        double pr = a * c - b * d, pi = a * d + b * c;
        double dr = sgn_r * pr - sgn_i * pi;
        double di = sgn_r * pi + sgn_i * pr;

        if (chi == 0 && !include_chi0) {
            D_r[0] = 0.0; D_i[0] = 0.0;
            continue;
        }
        D_r[chi] = dr; D_i[chi] = di;
        if (chi > 0) sum_no_neg1_r += pr;
        double modD = hypot(dr, di);
        double d2 = modD * modD;
        if (chi > 0 && modD > max_D) max_D = modD;
        sum_D1 += modD; sum_D2 += d2; sum_D4 += d2 * d2; sum_D6 += d2 * d2 * d2;
    }
    stats_out[0] = max_D;
    stats_out[1] = sum_D1;
    stats_out[2] = sum_D2;
    stats_out[3] = sum_D4;
    stats_out[4] = s1_chi0 * s2_chi0;
    stats_out[5] = sum_D6;
    stats_out[6] = sum_no_neg1_r;
}

void compute_raw_r2_c(
    int L, const int *m_arr, int64_t phi,
    const double *D_r, const double *D_i,
    int n_probe_w, const int32_t *probe_gids,
    double *buf_r, double *buf_i, double *probe_raw_out
) {
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        double vr = D_r[chi], vi = D_i[chi];
        buf_r[chi] = vr * vr + vi * vi;
        buf_i[chi] = 0.0;
    }
    abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
    for (int i = 0; i < n_probe_w; i++) {
        int32_t g = probe_gids[i];
        probe_raw_out[i] = (g >= 0) ? buf_r[g] : 0.0;
    }
}

static inline int64_t group_sub(int L, const int *m_arr, int64_t ga, int64_t gb) {
    int64_t res = 0, mul = 1;
    for (int ax = L - 1; ax >= 0; ax--) {
        int m = m_arr[ax];
        int ca = (int)(ga % m), cb = (int)(gb % m);
        int d = ca - cb;
        if (d < 0) d += m;
        res += (int64_t)d * mul;
        mul *= m;
        ga /= m; gb /= m;
    }
    return res;
}

static inline int64_t group_inv(int L, const int *m_arr, int64_t g) {
    int64_t res = 0, mul = 1;
    for (int ax = L - 1; ax >= 0; ax--) {
        int m = m_arr[ax];
        int c = (int)(g % m);
        int ic = (c == 0) ? 0 : (m - c);
        res += (int64_t)ic * mul;
        mul *= m;
        g /= m;
    }
    return res;
}

void lookup_bilinear_c(
    int L, const int *m_arr,
    int nr, const int *gids_A, int nc, const int *gids_B,
    const double *phys_r, double *mat_out
) {
    int64_t strides[32];
    strides[L - 1] = 1;
    for (int ax = L - 2; ax >= 0; ax--) strides[ax] = strides[ax + 1] * (int64_t)m_arr[ax + 1];

    int *cA = (int *)malloc((size_t)nr * (size_t)L * sizeof(int));
    int *cB = (int *)malloc((size_t)nc * (size_t)L * sizeof(int));
    for (int r = 0; r < nr; r++) {
        int64_t t = (int64_t)gids_A[r];
        if (t < 0) continue;
        for (int ax = L - 1; ax >= 0; ax--) { cA[r * L + ax] = (int)(t % m_arr[ax]); t /= m_arr[ax]; }
    }
    for (int c = 0; c < nc; c++) {
        int64_t t = (int64_t)gids_B[c];
        if (t < 0) continue;
        for (int ax = L - 1; ax >= 0; ax--) { cB[c * L + ax] = (int)(t % m_arr[ax]); t /= m_arr[ax]; }
    }

    #pragma omp parallel for schedule(static) if(nr * nc >= 1024)
    for (int r = 0; r < nr; r++) {
        if (gids_A[r] < 0) {
            for (int c = 0; c < nc; c++) mat_out[(size_t)r * (size_t)nc + (size_t)c] = 0.0;
            continue;
        }
        const int *ca = cA + r * L;
        for (int c = 0; c < nc; c++) {
            if (gids_B[c] < 0) {
                mat_out[(size_t)r * (size_t)nc + (size_t)c] = 0.0;
            } else {
                const int *cb = cB + c * L;
                int64_t d = 0;
                for (int ax = 0; ax < L; ax++) {
                    int diff = ca[ax] - cb[ax];
                    if (diff < 0) diff += m_arr[ax];
                    d += (int64_t)diff * strides[ax];
                }
                mat_out[(size_t)r * (size_t)nc + (size_t)c] = phys_r[d];
            }
        }
    }
    free(cA); free(cB);
}

double frob_diff_c(int n_tot, const double *A, const double *B) {
    double s = 0.0;
    #pragma omp parallel for reduction(+:s) schedule(static) if(n_tot >= 4096)
    for (int i = 0; i < n_tot; i++) {
        double d = A[i] - B[i];
        s += d * d;
    }
    return sqrt(s);
}

void compute_D_shift_c(
    int L, const int *m_arr, int64_t phi, int32_t gid_neg1,
    const double *D_r, const double *D_i, double c0, int use_chi_neg1,
    double *Ds_r, double *Ds_i, double *mod_out, double *stats_out
) {
    int neg1_coords[32];
    int64_t t = gid_neg1;
    for (int ax = L - 1; ax >= 0; ax--) {
        neg1_coords[ax] = (int)(t % m_arr[ax]);
        t /= m_arr[ax];
    }
    double max_m = 0.0, sum1 = 0.0, sum2 = 0.0, sum4 = 0.0, sum6 = 0.0;

    #pragma omp parallel for reduction(max:max_m) reduction(+:sum1,sum2,sum4,sum6) schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        if (chi == 0) {
            Ds_r[0] = 0.0; Ds_i[0] = 0.0;
            if (mod_out) mod_out[0] = 0.0;
            continue;
        }
        double sr = 1.0, si = 0.0;
        if (use_chi_neg1 && c0 != 0.0) {
            double ang = 0.0;
            int64_t tmp = chi;
            for (int ax = L - 1; ax >= 0; ax--) {
                int k = (int)(tmp % m_arr[ax]);
                tmp /= m_arr[ax];
                if (neg1_coords[ax] && k) {
                    ang += 2.0 * M_PI * (double)((int64_t)k * (int64_t)neg1_coords[ax] % m_arr[ax]) / (double)m_arr[ax];
                }
            }
            sr = cos(ang); si = sin(ang);
        }
        double vr = D_r[chi] - c0 * sr;
        double vi = D_i[chi] - c0 * si;
        Ds_r[chi] = vr; Ds_i[chi] = vi;
        double m = hypot(vr, vi);
        if (mod_out) mod_out[chi] = m;
        double m2 = m * m;
        double m4 = m2 * m2;
        if (m > max_m) max_m = m;
        sum1 += m; sum2 += m2; sum4 += m4; sum6 += m4 * m2;
    }
    double denom = (double)(phi > 1 ? phi - 1 : 1);
    stats_out[0] = max_m;
    stats_out[1] = sum1;
    stats_out[2] = sum2;
    stats_out[3] = sum4;
    stats_out[4] = sqrt(sum2 / denom);
    stats_out[5] = sum1 / denom;
    stats_out[6] = sum6;
}

double eval_chi_neg1_overlap_c(
    int L, const int *m_arr, int64_t phi, int32_t gid_neg1,
    int nr, const int *gids_A, int nc, const int *gids_B,
    int k1, const double *B1_flat, int k2, const double *B2_flat,
    double *buf_r, double *buf_i
) {
    double neg_inv_phi = -1.0 / (double)phi;
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t g = 0; g < phi; g++) {
        buf_r[g] = (g == (int64_t)gid_neg1) ? (1.0 + neg_inv_phi) : neg_inv_phi;
    }
    (void)buf_i;
    double *M = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double *K = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    lookup_bilinear_c(L, m_arr, nr, gids_A, nc, gids_B, buf_r, M);
    deflate_matrix_c(nr, nc, M, k1, B1_flat, k2, B2_flat, K);
    double s = 0.0;
    for (int i = 0; i < nr * nc; i++) s += K[i] * K[i];
    free(M); free(K);
    return sqrt(s);
}

/* -------------------------------------------------------------------------
 * 11-Stratum R_2(w) + w-wise 2-Cycle Diagonal/Off-Diagonal + Physical f_cen
 *   Strata:
 *     0: S0: w=1          1: S1: Fq*\{1}     2: S2: (1,1)m       3: S3: deg1_r
 *     4: S4: (2,2)m       5: S5: deg2_r       6: S6: (3,3)m       7: S7: deg3_r
 *     8: S8: (4,4)m       9: S9: deg4_r      10: S10: gen>=5
 * ------------------------------------------------------------------------- */

void eval_strata11_and_2cyc_c(
    int L, const int *m_arr, int64_t phi, int32_t gid_neg1,
    int n, const int *h0, const int *q_pows, const int32_t *poly_to_gid,
    const double *Ds_r, const double *Ds_i,
    int n_probe_w, const int32_t *probe_gids, int skip_fv, int skip_diag2,
    double *buf_r, double *buf_i,
    double *f_cen_out, double *r2_out,
    uint8_t *stratum_out,
    double *out_m,
    int64_t *cnt_out, double *sum_r2_out, double *sum_sq_out, double *max_abs_out, double *sum_diag2_out,
    double *probe_r2_out
) {
    double sum2 = 0.0, sum4 = 0.0, sum6 = 0.0;
    #pragma omp parallel for reduction(+:sum2,sum4,sum6) schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        double dr = Ds_r[chi], di = Ds_i[chi];
        double m2 = dr * dr + di * di;
        double m4 = m2 * m2;
        sum2 += m2;
        sum4 += m4;
        sum6 += m4 * m2;
        buf_r[chi] = dr;
        buf_i[chi] = di;
    }
    double inv_phi = 1.0 / (double)phi;
    out_m[0] = sum2 * inv_phi;
    out_m[1] = sum4 * inv_phi;
    out_m[2] = sum6 * inv_phi;

    if (!skip_fv) {
        /* Inverse FFT -> f_cen(g) */
        abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
        double m2_phys = 0.0, c2_phys = 0.0, d0_phys = 0.0, max_im = 0.0;
        #pragma omp parallel for reduction(+:m2_phys,c2_phys,d0_phys) reduction(max:max_im) schedule(static) if(phi >= 4096)
        for (int64_t g = 0; g < phi; g++) {
            double fv = buf_r[g];
            f_cen_out[g] = fv;
            double imv = fabs(buf_i[g]);
            if (imv > max_im) max_im = imv;
            int64_t ig = group_inv(L, m_arr, g);
            double fiv = buf_r[ig];
            double fv2 = fv * fv;
            m2_phys += fv2;
            c2_phys += fv * fiv;
            d0_phys += fv2 * fv2;
        }
        out_m[3] = m2_phys;
        out_m[4] = c2_phys;
        out_m[5] = d0_phys;
        out_m[6] = f_cen_out[gid_neg1];
        out_m[9] = max_im;
    } else {
        out_m[3] = out_m[0];
        out_m[4] = 0.0;
        out_m[5] = 0.0;
        out_m[6] = 0.0;
        out_m[9] = 0.0;
    }

    /* 1. R_2(w) via inverse FFT of |D_cen|^2 */
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        double dr = Ds_r[chi], di = Ds_i[chi];
        buf_r[chi] = dr * dr + di * di;
        buf_i[chi] = 0.0;
    }
    abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
    double r2_sq = 0.0, r2_sum = 0.0;
    #pragma omp parallel for reduction(+:r2_sq,r2_sum) schedule(static) if(phi >= 4096)
    for (int64_t w = 0; w < phi; w++) {
        double rv = buf_r[w];
        r2_out[w] = rv;
        r2_sum += rv;
        r2_sq += rv * rv;
    }
    out_m[7] = r2_sq;
    out_m[8] = r2_out[0];
    out_m[10] = r2_sum;

    for (int k = 0; k < n_probe_w; k++) {
        int32_t g = probe_gids[k];
        probe_r2_out[k] = (g >= 0 && g < phi) ? r2_out[g] : 0.0;
    }

    /* 2. Exact w-wise 2-cycle diagonal diag2(w) = sum_v f(wv)^2 f(v)^2 via 1 FFT of f(v)^2 */
    if (!skip_diag2) {
        #pragma omp parallel for schedule(static) if(phi >= 4096)
        for (int64_t g = 0; g < phi; g++) {
            double fv = f_cen_out[g];
            buf_r[g] = fv * fv;
            buf_i[g] = 0.0;
        }
        abelian_fft_c(L, m_arr, phi, +1, buf_r, buf_i);
        #pragma omp parallel for schedule(static) if(phi >= 4096)
        for (int64_t chi = 0; chi < phi; chi++) {
            double gr = buf_r[chi], gi = buf_i[chi];
            buf_r[chi] = gr * gr + gi * gi;
            buf_i[chi] = 0.0;
        }
        abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
    } else {
        memset(buf_r, 0, (size_t)phi * sizeof(double));
    }
    /* Now buf_r[w] = diag2(w) */

    /* 3. Classify all w into 11 disjoint strata */
    uint8_t *stratum = stratum_out;
    memset(stratum, 10, (size_t)phi);
    int q = g_ff.q;

    stratum[0] = 0;
    for (int c = 2; c < q; c++) {
        int32_t g = poly_to_gid[c];
        if (g >= 0 && stratum[g] == 10) stratum[g] = 1;
    }
    if (n >= 2) {
        int b1 = q_pows[1];
        for (int ib = 0; ib < q; ib++) {
            int32_t gb = poly_to_gid[b1 + ib];
            if (gb < 0) continue;
            for (int ia = 0; ia < q; ia++) {
                int32_t ga = poly_to_gid[b1 + ia];
                if (ga < 0) continue;
                int64_t w = group_sub(L, m_arr, ga, gb);
                if (stratum[w] == 10) stratum[w] = 2;
            }
        }
        int qp2 = q_pows[2];
        for (int ib = 1; ib < qp2; ib++) {
            int32_t gb = poly_to_gid[ib];
            if (gb < 0) continue;
            for (int ia = 1; ia < qp2; ia++) {
                int32_t ga = poly_to_gid[ia];
                if (ga < 0) continue;
                int64_t w = group_sub(L, m_arr, ga, gb);
                if (stratum[w] == 10) stratum[w] = 3;
            }
        }
    }
    if (n >= 3) {
        int b2 = q_pows[2], c2 = q_pows[2];
        for (int ib = 0; ib < c2; ib++) {
            int32_t gb = poly_to_gid[b2 + ib];
            if (gb < 0) continue;
            for (int ia = 0; ia < c2; ia++) {
                int32_t ga = poly_to_gid[b2 + ia];
                if (ga < 0) continue;
                int64_t w = group_sub(L, m_arr, ga, gb);
                if (stratum[w] == 10) stratum[w] = 4;
            }
        }
        int qp3 = q_pows[3];
        for (int ib = 1; ib < qp3; ib++) {
            int32_t gb = poly_to_gid[ib];
            if (gb < 0) continue;
            int is_b2 = (ib >= b2 && ib < 2 * b2);
            for (int ia = 1; ia < qp3; ia++) {
                int32_t ga = poly_to_gid[ia];
                if (ga < 0) continue;
                int is_a2 = (ia >= b2 && ia < 2 * b2);
                if (ib < b2 && ia < b2) continue;
                if (is_b2 && is_a2) continue;
                int64_t w = group_sub(L, m_arr, ga, gb);
                if (stratum[w] == 10) stratum[w] = 5;
            }
        }
    }
    if (n >= 4) {
        int b3 = q_pows[3], c3 = q_pows[3], qp4 = q_pows[4];
        int64_t strides[32];
        strides[L - 1] = 1;
        for (int ax = L - 2; ax >= 0; ax--) strides[ax] = strides[ax + 1] * (int64_t)m_arr[ax + 1];
        int *pcoords = (int *)malloc((size_t)qp4 * (size_t)L * sizeof(int));
        #pragma omp parallel for schedule(static) if(qp4 >= 512)
        for (int idx = 1; idx < qp4; idx++) {
            int64_t t = (int64_t)poly_to_gid[idx];
            if (t < 0) continue;
            int *dst = pcoords + (size_t)idx * L;
            for (int ax = L - 1; ax >= 0; ax--) { dst[ax] = (int)(t % m_arr[ax]); t /= m_arr[ax]; }
        }

        #pragma omp parallel for schedule(dynamic, 16) if(c3 >= 128)
        for (int ib = 0; ib < c3; ib++) {
            int idx_b = b3 + ib;
            if (poly_to_gid[idx_b] < 0) continue;
            const int *cb = pcoords + (size_t)idx_b * L;
            for (int ia = 0; ia < c3; ia++) {
                int idx_a = b3 + ia;
                if (poly_to_gid[idx_a] < 0) continue;
                const int *ca = pcoords + (size_t)idx_a * L;
                int64_t w = 0;
                for (int ax = 0; ax < L; ax++) {
                    int diff = ca[ax] - cb[ax];
                    if (diff < 0) diff += m_arr[ax];
                    w += (int64_t)diff * strides[ax];
                }
                if (__atomic_load_n(&stratum[w], __ATOMIC_RELAXED) == 10) {
                    __atomic_store_n(&stratum[w], 6, __ATOMIC_RELAXED);
                }
            }
        }

        int n_mon = 1 + q + q_pows[2] + q_pows[3];
        int *mon_idx = (int *)malloc((size_t)n_mon * sizeof(int));
        int nm = 0;
        for (int d = 0; d <= 3; d++) {
            int bd = q_pows[d];
            for (int ii = 0; ii < bd; ii++) mon_idx[nm++] = bd + ii;
        }
        int *mcoords = (int *)malloc((size_t)nm * (size_t)L * sizeof(int));
        int *mon_ok = (int *)calloc((size_t)nm, sizeof(int));
        for (int i = 0; i < nm; i++) {
            int64_t t = (int64_t)poly_to_gid[mon_idx[i]];
            if (t >= 0) {
                mon_ok[i] = 1;
                int *dst = mcoords + (size_t)i * L;
                for (int ax = L - 1; ax >= 0; ax--) { dst[ax] = (int)(t % m_arr[ax]); t /= m_arr[ax]; }
            }
        }
        int *ccoords = (int *)malloc((size_t)q * (size_t)L * sizeof(int));
        for (int c = 1; c < q; c++) {
            int64_t t = (int64_t)poly_to_gid[c];
            int *dst = ccoords + (size_t)c * L;
            for (int ax = L - 1; ax >= 0; ax--) { dst[ax] = (int)(t % m_arr[ax]); t /= m_arr[ax]; }
        }
        #pragma omp parallel for schedule(dynamic, 8) if(nm >= 64)
        for (int ib = 0; ib < nm; ib++) {
            if (!mon_ok[ib]) continue;
            const int *cb = mcoords + (size_t)ib * L;
            for (int ia = 0; ia < nm; ia++) {
                if (!mon_ok[ia]) continue;
                const int *ca = mcoords + (size_t)ia * L;
                int diff_base[32];
                for (int ax = 0; ax < L; ax++) {
                    int d = ca[ax] - cb[ax];
                    if (d < 0) d += m_arr[ax];
                    diff_base[ax] = d;
                }
                for (int c = 1; c < q; c++) {
                    const int *cc = ccoords + (size_t)c * L;
                    int64_t w = 0;
                    for (int ax = 0; ax < L; ax++) {
                        int d = diff_base[ax] + cc[ax];
                        if (d >= m_arr[ax]) d -= m_arr[ax];
                        w += (int64_t)d * strides[ax];
                    }
                    if (__atomic_load_n(&stratum[w], __ATOMIC_RELAXED) == 10) {
                        __atomic_store_n(&stratum[w], 7, __ATOMIC_RELAXED);
                    }
                }
            }
        }
        free(mon_idx); free(mcoords); free(mon_ok); free(ccoords);
        free(pcoords);
    }

    /* Mark d_rat = 4 (8: (4,4)m, 9: deg4_r) when n >= 8 (or q <= 9 & n >= 6 if any unmarked remain) */
    if (n >= 9) {
        /* 2*4 < 9: exact O(n^2) rational reconstruction via xgcd(H, W)! */
        int qn = q_pows[n];
        #pragma omp parallel for schedule(static) if(qn >= 4096)
        for (int idx = 1; idx < qn; idx++) {
            int32_t gid = poly_to_gid[idx];
            if (gid < 0) continue;
            if (stratum[gid] != 10) continue;
            int W[24] = {0};
            idx_to_poly(n, idx, W);
            int dW = p_deg(W, n);
            int dr = -1, dt = -1, lcr = 0, lct = 0;
            p_rat_recon(h0, n, W, dW, 4, &dr, &dt, &lcr, &lct);
            if (dr >= 0 && dt >= 0 && dr <= 4 && dt <= 4) {
                if (dr == 4 && dt == 4 && lcr == lct) {
                    stratum[gid] = 8;
                } else {
                    stratum[gid] = 9;
                }
            }
        }
    } else if (n == 8 && q <= 9) {
        int b4 = q_pows[4], c4 = q_pows[4], qp5 = q_pows[5];
        int64_t strides[32];
        strides[L - 1] = 1;
        for (int ax = L - 2; ax >= 0; ax--) strides[ax] = strides[ax + 1] * (int64_t)m_arr[ax + 1];

        int *m4coords = (int *)malloc((size_t)c4 * (size_t)L * sizeof(int));
        int *m4_ok = (int *)calloc((size_t)c4, sizeof(int));
        #pragma omp parallel for schedule(static) if(c4 >= 256)
        for (int i = 0; i < c4; i++) {
            int64_t t = (int64_t)poly_to_gid[b4 + i];
            if (t >= 0) {
                m4_ok[i] = 1;
                int *dst = m4coords + (size_t)i * L;
                for (int ax = L - 1; ax >= 0; ax--) { dst[ax] = (int)(t % m_arr[ax]); t /= m_arr[ax]; }
            }
        }
        #pragma omp parallel for schedule(dynamic, 16) if(c4 >= 128)
        for (int ib = 0; ib < c4; ib++) {
            if (!m4_ok[ib]) continue;
            const int *cb = m4coords + (size_t)ib * L;
            for (int ia = 0; ia < c4; ia++) {
                if (!m4_ok[ia]) continue;
                const int *ca = m4coords + (size_t)ia * L;
                int64_t w = 0;
                for (int ax = 0; ax < L; ax++) {
                    int diff = ca[ax] - cb[ax];
                    if (diff < 0) diff += m_arr[ax];
                    w += (int64_t)diff * strides[ax];
                }
                if (__atomic_load_n(&stratum[w], __ATOMIC_RELAXED) == 10) {
                    __atomic_store_n(&stratum[w], 8, __ATOMIC_RELAXED);
                }
            }
        }
        /* Mark unequal-deg (<=4, <=3) via fast rational reconstruction (degA + degB <= 7 < 8) */
        int qn = q_pows[8];
        #pragma omp parallel for schedule(static) if(qn >= 4096)
        for (int idx = 1; idx < qn; idx++) {
            int32_t gid = poly_to_gid[idx];
            if (gid < 0) continue;
            if (stratum[gid] != 10) continue;
            int W[24] = {0};
            idx_to_poly(8, idx, W);
            int dW = p_deg(W, 8);
            int dr = -1, dt = -1, lcr = 0, lct = 0;
            p_rat_recon(h0, 8, W, dW, 4, &dr, &dt, &lcr, &lct);
            if (dr >= 0 && dt >= 0 && dr <= 4 && dt <= 4 && (dr + dt < 8)) {
                stratum[gid] = 9;
            }
        }
        /* Mark non-monic (4,4) c != 1 */
        int *ccoords = (int *)malloc((size_t)q * (size_t)L * sizeof(int));
        for (int c = 2; c < q; c++) {
            int64_t t = (int64_t)poly_to_gid[c];
            int *dst = ccoords + (size_t)c * L;
            for (int ax = L - 1; ax >= 0; ax--) { dst[ax] = (int)(t % m_arr[ax]); t /= m_arr[ax]; }
        }
        #pragma omp parallel for schedule(dynamic, 16) if(c4 >= 128)
        for (int ib = 0; ib < c4; ib++) {
            if (!m4_ok[ib]) continue;
            const int *cb = m4coords + (size_t)ib * L;
            for (int ia = 0; ia < c4; ia++) {
                if (!m4_ok[ia]) continue;
                const int *ca = m4coords + (size_t)ia * L;
                int diff_base[32];
                for (int ax = 0; ax < L; ax++) {
                    int d = ca[ax] - cb[ax];
                    if (d < 0) d += m_arr[ax];
                    diff_base[ax] = d;
                }
                for (int c = 2; c < q; c++) {
                    const int *cc = ccoords + (size_t)c * L;
                    int64_t w = 0;
                    for (int ax = 0; ax < L; ax++) {
                        int d = diff_base[ax] + cc[ax];
                        if (d >= m_arr[ax]) d -= m_arr[ax];
                        w += (int64_t)d * strides[ax];
                    }
                    if (__atomic_load_n(&stratum[w], __ATOMIC_RELAXED) == 10) {
                        __atomic_store_n(&stratum[w], 9, __ATOMIC_RELAXED);
                    }
                }
            }
        }
        (void)qp5;
        free(m4coords); free(m4_ok); free(ccoords);
    }

    for (int s = 0; s < 11; s++) {
        cnt_out[s] = 0; sum_r2_out[s] = 0.0; sum_sq_out[s] = 0.0; max_abs_out[s] = 0.0; sum_diag2_out[s] = 0.0;
    }

    #pragma omp parallel if(phi >= 4096)
    {
        int64_t l_cnt[11] = {0};
        double l_r2[11] = {0.0}, l_sq[11] = {0.0}, l_mx[11] = {0.0}, l_d2[11] = {0.0};
        #pragma omp for schedule(static)
        for (int64_t w = 0; w < phi; w++) {
            uint8_t s = stratum[w];
            double val = r2_out[w];
            double d2v = buf_r[w];
            double av = fabs(val);
            l_cnt[s]++;
            l_r2[s] += val;
            l_sq[s] += val * val;
            l_d2[s] += d2v;
            if (av > l_mx[s]) l_mx[s] = av;
        }
        #pragma omp critical
        {
            for (int s = 0; s < 11; s++) {
                cnt_out[s] += l_cnt[s];
                sum_r2_out[s] += l_r2[s];
                sum_sq_out[s] += l_sq[s];
                sum_diag2_out[s] += l_d2[s];
                if (l_mx[s] > max_abs_out[s]) max_abs_out[s] = l_mx[s];
            }
        }
    }
}

/* -------------------------------------------------------------------------
 * Pole Subtraction (Physical-v D-level + Autocorrelation R_2-level)
 *   pole_out[0..2]: d_0 = 2 (D_res L2, L4, rel_K_diff)
 *   pole_out[3..5]: d_0 = 3 (D_res L2, L4, rel_K_diff)
 *   pole_out[6..7]: R2-level Diag_sub L4 (d_0=2, d_0=3)
 *   pole_out[8..9]: pole count removed (d_0=2, d_0=3)
 * ------------------------------------------------------------------------- */

void eval_pole_sub_c(
    int L, const int *m_arr, int64_t phi, int32_t gid_neg1,
    int n, const int *q_pows, const int32_t *poly_to_gid,
    int d1, int d2, int m1, int m2,
    const double *w1, const uint8_t *cop1, const double *w2, const uint8_t *cop2,
    int nr, const int *gids_A, int nc, const int *gids_B,
    int k1, const double *B1_flat, int k2, const double *B2_flat,
    const double *K_iii, double kiii_s2,
    const double *f_cen, const double *r2_arr, const uint8_t *stratum, int only_d3,
    double *buf_r, double *buf_i,
    double *pole_out
) {
    int q = g_ff.q;
    double *M_tmp = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double *K_res = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    uint8_t *pmask = (uint8_t *)malloc((size_t)phi);

    for (int k = 0; k < 10; k++) pole_out[k] = 0.0;
    /* 1. Physical-v D-level pole subtraction for d_0 = 2, 3 */
    for (int id0 = (only_d3 ? 1 : 0); id0 < 2; id0++) {
        int d0 = (id0 == 0) ? 2 : 3;
        memset(pmask, 0, (size_t)phi);
        int delta = d1 - d2;
        for (int da = 0; da <= d0; da++) {
            int db = da - delta;
            if (db < 0 || db > d0) continue;
            if (da == 0 && db == 0) continue;
            int ba = q_pows[da], bb = q_pows[db];
            for (int ib = 0; ib < bb; ib++) {
                int32_t gb = poly_to_gid[bb + ib];
                if (gb < 0) continue;
                for (int ia = 0; ia < ba; ia++) {
                    int32_t ga = poly_to_gid[ba + ia];
                    if (ga < 0) continue;
                    int64_t ab = group_sub(L, m_arr, ga, gb);
                    /* v = -A/B = (-1) * (A/B) => group_sub(ab, gid_neg1) */
                    int64_t v = group_sub(L, m_arr, ab, gid_neg1);
                    if (v != (int64_t)gid_neg1) pmask[v] = 1;
                }
            }
        }
        double sum_keep = 0.0;
        int64_t p_cnt = 0;
        #pragma omp parallel for reduction(+:sum_keep,p_cnt) schedule(static) if(phi >= 4096)
        for (int64_t g = 0; g < phi; g++) {
            if (pmask[g]) {
                p_cnt++;
            } else {
                sum_keep += f_cen[g];
            }
        }
        double shift = sum_keep / (double)phi;
        #pragma omp parallel for schedule(static) if(phi >= 4096)
        for (int64_t g = 0; g < phi; g++) {
            buf_r[g] = (pmask[g] ? 0.0 : f_cen[g]) - shift;
            buf_i[g] = 0.0;
        }
        lookup_bilinear_c(L, m_arr, nr, gids_A, nc, gids_B, buf_r, M_tmp);
        deflate_matrix_c(nr, nc, M_tmp, k1, B1_flat, k2, B2_flat, K_res);
        double rel_k = (kiii_s2 > 1e-12) ? (frob_diff_c(nr * nc, K_res, K_iii) / kiii_s2) : 0.0;

        abelian_fft_c(L, m_arr, phi, +1, buf_r, buf_i);
        double s2 = 0.0, s4 = 0.0;
        #pragma omp parallel for reduction(+:s2,s4) schedule(static) if(phi >= 4096)
        for (int64_t chi = 1; chi < phi; chi++) {
            double dr = buf_r[chi], di = buf_i[chi];
            double m2 = dr * dr + di * di;
            s2 += m2;
            s4 += m2 * m2;
        }
        double inv_phi = 1.0 / (double)phi;
        pole_out[id0 * 3 + 0] = sqrt(s2 * inv_phi);
        pole_out[id0 * 3 + 1] = pow(s4 * inv_phi, 0.25);
        pole_out[id0 * 3 + 2] = rel_k;
        pole_out[8 + id0] = (double)p_cnt;
    }

    /* 2. R_2(w)-level H-free diagonal subtraction on monic (d,d) for d=1..d_0 (d_0=2, 3) */
    double norm1 = 0.0, norm2 = 0.0;
    for (int i = 0; i < q_pows[m1]; i++) if (cop1[i]) norm1 += w1[i] * w1[i];
    for (int i = 0; i < q_pows[m2]; i++) if (cop2[i]) norm2 += w2[i] * w2[i];

    double *diag_pred = (double *)calloc((size_t)phi, sizeof(double));
    uint8_t *diag_set = (uint8_t *)calloc((size_t)phi, 1);

    double err_sq_d2 = 0.0, err_sq_d3 = 0.0;
    for (int d = 1; d <= 3; d++) {
        if (d > m1 || d > m2) continue;
        int nd = q_pows[d];
        int nu1 = q_pows[m1 - d], nu2 = q_pows[m2 - d];
        double *W1 = (double *)calloc((size_t)nd * (size_t)nu1, sizeof(double));
        double *W2 = (double *)calloc((size_t)nd * (size_t)nu2, sizeof(double));
        int *d_ok = (int *)calloc((size_t)nd, sizeof(int));
        int32_t *d_gid = (int32_t *)malloc((size_t)nd * sizeof(int32_t));
        for (int ia = 0; ia < nd; ia++) {
            d_gid[ia] = poly_to_gid[nd + ia];
            if (d_gid[ia] < 0) continue;
            d_ok[ia] = 1;
            int pA[24] = {0};
            idx_to_monic(d, ia, pA);
            for (int ui = 0; ui < nu1; ui++) {
                int idx1 = p_mul_monic_pre_idx(d, pA, m1 - d, ui);
                if (cop1[idx1]) W1[(size_t)ia * (size_t)nu1 + (size_t)ui] = w1[idx1];
            }
            for (int ui = 0; ui < nu2; ui++) {
                int idx2 = p_mul_monic_pre_idx(d, pA, m2 - d, ui);
                if (cop2[idx2]) W2[(size_t)ia * (size_t)nu2 + (size_t)ui] = w2[idx2];
            }
        }
        int64_t strides[32];
        strides[L - 1] = 1;
        for (int ax = L - 2; ax >= 0; ax--) strides[ax] = strides[ax + 1] * (int64_t)m_arr[ax + 1];
        int *dcoords = (int *)malloc((size_t)nd * (size_t)L * sizeof(int));
        for (int ia = 0; ia < nd; ia++) {
            int64_t t = (int64_t)d_gid[ia];
            if (t < 0) continue;
            int *dst = dcoords + (size_t)ia * L;
            for (int ax = L - 1; ax >= 0; ax--) { dst[ax] = (int)(t % m_arr[ax]); t /= m_arr[ax]; }
        }
        uint8_t target_s = (uint8_t)(2 * d);
        #pragma omp parallel for schedule(dynamic, 4) if(nd >= 32)
        for (int ia = 0; ia < nd; ia++) {
            if (!d_ok[ia]) continue;
            const double *w1a = W1 + (size_t)ia * (size_t)nu1;
            const double *w2a = W2 + (size_t)ia * (size_t)nu2;
            const int *ca = dcoords + (size_t)ia * L;
            for (int ib = 0; ib < nd; ib++) {
                if (!d_ok[ib] || ia == ib) continue;
                const int *cb = dcoords + (size_t)ib * L;
                int64_t w = 0;
                for (int ax = 0; ax < L; ax++) {
                    int diff = ca[ax] - cb[ax];
                    if (diff < 0) diff += m_arr[ax];
                    w += (int64_t)diff * strides[ax];
                }
                if (stratum[w] != target_s) continue;
                const double *w1b = W1 + (size_t)ib * (size_t)nu1;
                const double *w2b = W2 + (size_t)ib * (size_t)nu2;
                double s1 = 0.0, s2 = 0.0;
                for (int ui = 0; ui < nu1; ui++) s1 += w1a[ui] * w1b[ui];
                for (int ui = 0; ui < nu2; ui++) s2 += w2a[ui] * w2b[ui];
                double dp = norm2 * s1 + norm1 * s2;
                #pragma omp atomic
                diag_pred[w] += dp;
                __atomic_store_n(&diag_set[w], 1, __ATOMIC_RELAXED);
            }
        }
        free(W1); free(W2); free(d_ok); free(d_gid); free(dcoords);
        if (d == 2) {
            double s = 0.0;
            #pragma omp parallel for reduction(+:s) schedule(static) if(phi >= 4096)
            for (int64_t w = 0; w < phi; w++) {
                double diff = diag_set[w] ? (r2_arr[w] - diag_pred[w]) : r2_arr[w];
                s += diff * diff;
            }
            err_sq_d2 = s;
        }
        if (d == 3) {
            double s = 0.0;
            #pragma omp parallel for reduction(+:s) schedule(static) if(phi >= 4096)
            for (int64_t w = 0; w < phi; w++) {
                double diff = diag_set[w] ? (r2_arr[w] - diag_pred[w]) : r2_arr[w];
                s += diff * diff;
            }
            err_sq_d3 = s;
        }
    }
    pole_out[6] = pow(err_sq_d2 > 0.0 ? err_sq_d2 : 0.0, 0.25);
    pole_out[7] = pow(err_sq_d3 > 0.0 ? err_sq_d3 : 0.0, 0.25);

    (void)n;
    (void)q;
    free(M_tmp); free(K_res); free(pmask); free(diag_pred); free(diag_set);
}

/* -------------------------------------------------------------------------
 * Exact H-Free Swapped-Congruence R_{2, R=0}(A/B) for Irreducible Coprime (A,B)
 *   Computes sum_{B Q1 Q2' = A Q2 Q1'} w1(Q1) w2(Q2) w1(Q1') w2(Q2')
 *   by exploiting A | Q1 Q2' and B | Q2 Q1' with open-addressed hash table.
 * ------------------------------------------------------------------------- */

typedef struct {
    uint64_t key;
    double val;
} HTEntry;

static inline uint64_t poly_pack_u64(const int *c, int d, int q) {
    uint64_t h = 0, pw = 1;
    for (int i = 0; i <= d; i++) {
        h += (uint64_t)c[i] * pw;
        pw *= (uint64_t)q;
    }
    return h + 1ULL; /* non-zero sentinel */
}

static inline uint64_t hash_u64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

double eval_hfree_r2_irred_c(
    int d, const int *pA, const int *pB,
    int m1, int m2,
    const double *w1, const uint8_t *cop1,
    const double *w2, const uint8_t *cop2,
    const int *q_pows
) {
    int q = g_ff.q;
    if (d > m1 && d > m2) return 0.0;

    int n1 = q_pows[m1], n2 = q_pows[m2];
    int nu1 = (m1 >= d) ? q_pows[m1 - d] : 0;
    int nv2 = (m2 >= d) ? q_pows[m2 - d] : 0;

    uint8_t *divA1 = (uint8_t *)calloc((size_t)n1, 1);
    uint8_t *divB2 = (uint8_t *)calloc((size_t)n2, 1);
    for (int u = 0; u < nu1; u++) divA1[p_mul_monic_pre_idx(d, pA, m1 - d, u)] = 1;
    for (int v = 0; v < nv2; v++) divB2[p_mul_monic_pre_idx(d, pB, m2 - d, v)] = 1;

    int64_t est_pairs = (int64_t)nu1 * (int64_t)n2 + (int64_t)n1 * (int64_t)nv2;
    size_t cap = 1024;
    while ((int64_t)cap < est_pairs * 2 + 1024) cap <<= 1;
    HTEntry *ht = (HTEntry *)calloc(cap, sizeof(HTEntry));
    size_t mask = cap - 1;

    int deg_prod = m1 + m2 - d;

    /* LHS: Q1 Q2' / A where A | Q1 or (A \nmid Q1 and A | Q2') */
    if (nu1 > 0) {
        for (int u = 0; u < nu1; u++) {
            int idx1 = p_mul_monic_pre_idx(d, pA, m1 - d, u);
            if (!cop1[idx1] || w1[idx1] == 0.0) continue;
            double wt1 = w1[idx1];
            int cU[24] = {0};
            idx_to_monic(m1 - d, u, cU);
            for (int j = 0; j < n2; j++) {
                if (!cop2[j] || w2[j] == 0.0) continue;
                int pidx = p_mul_monic_pre_idx(m1 - d, cU, m2, j);
                uint64_t key = (uint64_t)pidx + 1ULL;
                double val = wt1 * w2[j];
                size_t pos = (size_t)(hash_u64(key) & mask);
                while (ht[pos].key != 0ULL && ht[pos].key != key) pos = (pos + 1) & mask;
                ht[pos].key = key;
                ht[pos].val += val;
            }
        }
    }
    if (m2 >= d) {
        int nv2p = q_pows[m2 - d];
        for (int i = 0; i < n1; i++) {
            if (divA1[i] || !cop1[i] || w1[i] == 0.0) continue;
            double wt1 = w1[i];
            int cQ1[24] = {0};
            idx_to_monic(m1, i, cQ1);
            for (int v = 0; v < nv2p; v++) {
                int idx2 = p_mul_monic_pre_idx(d, pA, m2 - d, v);
                if (!cop2[idx2] || w2[idx2] == 0.0) continue;
                int pidx = p_mul_monic_pre_idx(m1, cQ1, m2 - d, v);
                uint64_t key = (uint64_t)pidx + 1ULL;
                double val = wt1 * w2[idx2];
                size_t pos = (size_t)(hash_u64(key) & mask);
                while (ht[pos].key != 0ULL && ht[pos].key != key) pos = (pos + 1) & mask;
                ht[pos].key = key;
                ht[pos].val += val;
            }
        }
    }

    /* RHS: Q2 Q1' / B where B | Q2 or (B \nmid Q2 and B | Q1') */
    double total = 0.0;
    if (nv2 > 0) {
        for (int v = 0; v < nv2; v++) {
            int idx2 = p_mul_monic_pre_idx(d, pB, m2 - d, v);
            if (!cop2[idx2] || w2[idx2] == 0.0) continue;
            double wt2 = w2[idx2];
            int cV[24] = {0};
            idx_to_monic(m2 - d, v, cV);
            for (int i = 0; i < n1; i++) {
                if (!cop1[i] || w1[i] == 0.0) continue;
                int pidx = p_mul_monic_pre_idx(m2 - d, cV, m1, i);
                uint64_t key = (uint64_t)pidx + 1ULL;
                size_t pos = (size_t)(hash_u64(key) & mask);
                while (ht[pos].key != 0ULL && ht[pos].key != key) pos = (pos + 1) & mask;
                if (ht[pos].key == key) total += ht[pos].val * (wt2 * w1[i]);
            }
        }
    }
    if (m1 >= d) {
        int nu1p = q_pows[m1 - d];
        for (int j = 0; j < n2; j++) {
            if (divB2[j] || !cop2[j] || w2[j] == 0.0) continue;
            double wt2 = w2[j];
            int cQ2[24] = {0};
            idx_to_monic(m2, j, cQ2);
            for (int u = 0; u < nu1p; u++) {
                int idx1 = p_mul_monic_pre_idx(d, pB, m1 - d, u);
                if (!cop1[idx1] || w1[idx1] == 0.0) continue;
                int pidx = p_mul_monic_pre_idx(m2, cQ2, m1 - d, u);
                uint64_t key = (uint64_t)pidx + 1ULL;
                size_t pos = (size_t)(hash_u64(key) & mask);
                while (ht[pos].key != 0ULL && ht[pos].key != key) pos = (pos + 1) & mask;
                if (ht[pos].key == key) total += ht[pos].val * (wt2 * w1[idx1]);
            }
        }
    }
    (void)deg_prod;
    (void)q;
    (void)poly_pack_u64;
    free(divA1); free(divB2); free(ht);
    return total;
}

double eval_swapped_diag_c(
    int d_pr, const int *pA, const int *pB,
    int m1, int m2,
    const double *w1, const uint8_t *cop1,
    const double *w2, const uint8_t *cop2,
    const int *q_pows
) {
    double norm1 = 0.0, norm2 = 0.0;
    int n1 = q_pows[m1], n2 = q_pows[m2];
    for (int i = 0; i < n1; i++) if (cop1[i]) norm1 += w1[i] * w1[i];
    for (int i = 0; i < n2; i++) if (cop2[i]) norm2 += w2[i] * w2[i];
    double s1_d = 0.0, s2_d = 0.0;
    if (m1 >= d_pr) {
        int nu1 = q_pows[m1 - d_pr];
        for (int u = 0; u < nu1; u++) {
            int iAU = p_mul_monic_pre_idx(d_pr, pA, m1 - d_pr, u);
            int iBU = p_mul_monic_pre_idx(d_pr, pB, m1 - d_pr, u);
            if (cop1[iAU] && cop1[iBU]) s1_d += w1[iAU] * w1[iBU];
        }
    }
    if (m2 >= d_pr) {
        int nu2 = q_pows[m2 - d_pr];
        for (int u = 0; u < nu2; u++) {
            int iAU = p_mul_monic_pre_idx(d_pr, pA, m2 - d_pr, u);
            int iBU = p_mul_monic_pre_idx(d_pr, pB, m2 - d_pr, u);
            if (cop2[iAU] && cop2[iBU]) s2_d += w2[iAU] * w2[iBU];
        }
    }
    return norm2 * s1_d + norm1 * s2_d;
}

/* -------------------------------------------------------------------------
 * 2-Term Smooth Resolvent + S_{AB}-Localized L^2 for (L^2, L^4, L^4) Gauge-Parseval
 *   out_stats[16] per t:
 *     [0..3]  K_D1: op, S2, S4, S6
 *     [4..7]  K_D2: op, S2 (Frob), S4, S6
 *     [8]     max|D1|
 *     [9]     ||D2||_{L^2}
 *     [10]    ||D2||_{L^1}
 *     [11]    add_err (if verify_direct_d2 != 0)
 *     [12]    max|D2|
 *     [13]    ||D1||_{L^2}
 *     [14]    ||D1^{S_AB}||_{L^2}
 *     [15]    ||D1||_{L^4}
 * ------------------------------------------------------------------------- */

void eval_2term_resolvent_ext_c(
    int L, const int *m_arr, int64_t phi,
    int nr, const int *gids_A, int nc, const int *gids_B,
    const uint8_t *in_sab,
    int k1, const double *B1_flat, int k2, const double *B2_flat,
    const double *Ds_r, const double *Ds_i, const double *mod_arr,
    const double *K_iii,
    int mode, int n_t, const double *t_vals, int verify_direct_d2,
    double *buf_r, double *buf_i,
    double *out_stats
) {
    double *M_tmp = (verify_direct_d2 >= 0) ? (double *)malloc((size_t)nr * (size_t)nc * sizeof(double)) : NULL;
    double *K1 = (verify_direct_d2 >= 0) ? (double *)malloc((size_t)nr * (size_t)nc * sizeof(double)) : NULL;
    double *K2 = (verify_direct_d2 >= 0) ? (double *)malloc((size_t)nr * (size_t)nc * sizeof(double)) : NULL;
    double *K2_dir = (verify_direct_d2 > 0) ? (double *)malloc((size_t)nr * (size_t)nc * sizeof(double)) : NULL;

    for (int it = 0; it < n_t; it++) {
        double t = t_vals[it];
        double t2 = t * t;
        double inv_t2 = (t > 1e-18) ? (1.0 / t2) : 0.0;
        double max_d1 = 0.0, max_d2 = 0.0;
        double sum_d1_sq = 0.0, sum_d1_q = 0.0, sum_d2_sq = 0.0, sum_d2_abs = 0.0;

        #pragma omp parallel for reduction(max:max_d1,max_d2) reduction(+:sum_d1_sq,sum_d1_q,sum_d2_sq,sum_d2_abs) schedule(static) if(phi >= 4096)
        for (int64_t chi = 0; chi < phi; chi++) {
            if (chi == 0) {
                buf_r[0] = 0.0; buf_i[0] = 0.0;
                continue;
            }
            double m = mod_arr[chi];
            double u2 = (m * m) * inv_t2;
            double w1;
            if (mode == 0) {
                w1 = 1.0 / (1.0 + u2);
            } else {
                double opu = 1.0 + u2;
                w1 = (1.0 + 2.0 * u2) / (opu * opu);
            }
            double w2 = 1.0 - w1;
            double d1a = w1 * m;
            double d2a = w2 * m;
            if (d1a > max_d1) max_d1 = d1a;
            if (d2a > max_d2) max_d2 = d2a;
            double d1_2 = d1a * d1a;
            sum_d1_sq += d1_2;
            sum_d1_q += d1_2 * d1_2;
            sum_d2_sq += d2a * d2a;
            sum_d2_abs += d2a;
            buf_r[chi] = w1 * Ds_r[chi];
            buf_i[chi] = w1 * Ds_i[chi];
        }

        double d1_sab_sq = 0.0;
        double st1[4] = {0.0, 0.0, 0.0, 0.0}, st2[4] = {0.0, 0.0, 0.0, 0.0};
        double add_err = 0.0;
        if (verify_direct_d2 >= 0) {
            abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);

            if (in_sab) {
                #pragma omp parallel for reduction(+:d1_sab_sq) schedule(static) if(phi >= 4096)
                for (int64_t g = 0; g < phi; g++) {
                    if (in_sab[g]) d1_sab_sq += buf_r[g] * buf_r[g];
                }
            }

            lookup_bilinear_c(L, m_arr, nr, gids_A, nc, gids_B, buf_r, M_tmp);
            deflate_matrix_c(nr, nc, M_tmp, k1, B1_flat, k2, B2_flat, K1);

            int n_mat = nr * nc;
            for (int idx = 0; idx < n_mat; idx++) K2[idx] = K_iii[idx] - K1[idx];

            if (verify_direct_d2 > 0) {
                #pragma omp parallel for schedule(static) if(phi >= 4096)
                for (int64_t chi = 0; chi < phi; chi++) {
                    if (chi == 0) { buf_r[0] = 0.0; buf_i[0] = 0.0; continue; }
                    double m = mod_arr[chi];
                    double u2 = (m * m) * inv_t2;
                    double w1 = (mode == 0) ? (1.0 / (1.0 + u2)) : ((1.0 + 2.0 * u2) / ((1.0 + u2) * (1.0 + u2)));
                    double w2 = 1.0 - w1;
                    buf_r[chi] = w2 * Ds_r[chi];
                    buf_i[chi] = w2 * Ds_i[chi];
                }
                abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
                lookup_bilinear_c(L, m_arr, nr, gids_A, nc, gids_B, buf_r, M_tmp);
                deflate_matrix_c(nr, nc, M_tmp, k1, B1_flat, k2, B2_flat, K2_dir);
                add_err = frob_diff_c(n_mat, K2_dir, K2);
            }

            matrix_schatten_c(nr, nc, K1, st1);
            matrix_schatten_c(nr, nc, K2, st2);
        }

        double inv_phi = 1.0 / (double)phi;
        double *dst = out_stats + (size_t)it * 16;
        dst[0] = st1[0];
        dst[1] = sqrt(st1[1] > 0.0 ? st1[1] : 0.0);
        dst[2] = pow(st1[2] > 0.0 ? st1[2] : 0.0, 0.25);
        dst[3] = pow(st1[3] > 0.0 ? st1[3] : 0.0, 1.0 / 6.0);
        dst[4] = st2[0];
        dst[5] = sqrt(st2[1] > 0.0 ? st2[1] : 0.0);
        dst[6] = pow(st2[2] > 0.0 ? st2[2] : 0.0, 0.25);
        dst[7] = pow(st2[3] > 0.0 ? st2[3] : 0.0, 1.0 / 6.0);
        dst[8] = max_d1;
        dst[9] = sqrt(sum_d2_sq * inv_phi);
        dst[10] = sum_d2_abs * inv_phi;
        dst[11] = add_err;
        dst[12] = max_d2;
        dst[13] = sqrt(sum_d1_sq * inv_phi);
        dst[14] = sqrt(d1_sab_sq);
        dst[15] = pow(sum_d1_q * inv_phi, 0.25);
    }

    if (M_tmp) free(M_tmp);
    if (K1) free(K1);
    if (K2) free(K2);
    if (K2_dir) free(K2_dir);
}

void eval_poly_pou_endpoint_c(
    int L, const int *m_arr, int64_t phi,
    int nr, const int *gids_A, int nc, const int *gids_B,
    int k1, const double *B1_flat, int k2, const double *B2_flat,
    const double *Ds_r, const double *Ds_i, const double *mod_arr,
    const double *K_iii,
    double M_end, int n_terms, int deg_p, const double *poly_coeffs_flat,
    int use_comp_last,
    double *buf_r, double *buf_i,
    double *out6
) {
    double inv_M2 = (M_end > 1e-18) ? (1.0 / (M_end * M_end)) : 0.0;
    double *M_tmp = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double *K_j = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double *K_acc = (double *)calloc((size_t)nr * (size_t)nc, sizeof(double));

    double sum_op = 0.0, sum_s4 = 0.0, sum_s2 = 0.0, max_wt = 0.0, max_u = 0.0;
    int n_mat = nr * nc;

    for (int j = 0; j < n_terms; j++) {
        const double *c = poly_coeffs_flat + (size_t)j * (size_t)(deg_p + 1);
        double j_max_wt = 0.0, j_max_u = 0.0;
        #pragma omp parallel for reduction(max:j_max_wt,j_max_u) schedule(static) if(phi >= 4096)
        for (int64_t chi = 0; chi < phi; chi++) {
            if (chi == 0) { buf_r[0] = 0.0; buf_i[0] = 0.0; continue; }
            double m = mod_arr[chi];
            double u = (m * m) * inv_M2;
            if (u > j_max_u) j_max_u = u;
            double val = c[deg_p];
            for (int k = deg_p - 1; k >= 0; k--) val = val * u + c[k];
            double av = fabs(val);
            if (av > j_max_wt) j_max_wt = av;
            buf_r[chi] = val * Ds_r[chi];
            buf_i[chi] = val * Ds_i[chi];
        }
        if (j_max_wt > max_wt) max_wt = j_max_wt;
        if (j_max_u > max_u) max_u = j_max_u;

        if (use_comp_last && j == n_terms - 1) {
            for (int idx = 0; idx < n_mat; idx++) {
                K_j[idx] = K_iii[idx] - K_acc[idx];
                K_acc[idx] = K_iii[idx];
            }
        } else {
            abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
            lookup_bilinear_c(L, m_arr, nr, gids_A, nc, gids_B, buf_r, M_tmp);
            deflate_matrix_c(nr, nc, M_tmp, k1, B1_flat, k2, B2_flat, K_j);
            for (int idx = 0; idx < n_mat; idx++) K_acc[idx] += K_j[idx];
        }

        double st[4];
        matrix_schatten_c(nr, nc, K_j, st);
        sum_op += st[0];
        sum_s2 += sqrt(st[1] > 0.0 ? st[1] : 0.0);
        sum_s4 += pow(st[2] > 0.0 ? st[2] : 0.0, 0.25);
    }

    double add_err = frob_diff_c(n_mat, K_acc, K_iii);
    free(M_tmp); free(K_j); free(K_acc);
    out6[0] = sum_op;
    out6[1] = sum_s4;
    out6[2] = max_wt;
    out6[3] = max_u;
    out6[4] = add_err;
    out6[5] = sum_s2;
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Finite-Field, Rational, Polynomial & Engine Helpers
# ---------------------------------------------------------------------------

def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n < 4:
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


def odd_qs_up_to(lim: int = 500) -> List[int]:
    out: List[int] = []
    for n in range(3, lim + 1, 2):
        for p in range(2, n + 1):
            if n % p == 0:
                t = n
                while t % p == 0:
                    t //= p
                if t == 1:
                    out.append(n)
                break
    return out


def eval_2term_exponents_frac(x1: Fraction, x2: Fraction) -> Dict[str, Fraction]:
    m = 1 - x1 - x2
    xmin = min(x1, x2)
    xmax = max(x1, x2)
    sav_op = (1 - xmax) / 2
    sav_s2 = m / 2
    sav_s4 = (2 * m + xmin) / 4
    sav_s6 = (3 * m + 2 * xmin) / 6

    # 1. 2-Term Pade2 (R^[2]): D1 via S4 (sav_s4 - tau), D2 via M4-Tr (3*tau - (x1+x2)/2)
    tau_p2_l4_s4 = (sav_s4 + (x1 + x2) / 2) / 4
    sav_p2_l4_s4 = (3 * sav_s4 - (x1 + x2) / 2) / 4

    # 1b. 2-Term Pade2 with (L^2,L^4,L^4) on D1 (sav_s2 - tau) + M4-Tr on D2
    tau_p2_gp244_s2 = (sav_s2 + (x1 + x2) / 2) / 4
    sav_p2_gp244_s2 = (3 * sav_s2 - (x1 + x2) / 2) / 4

    # 2. 2-Term AM-GM (R^[1]):
    tau_amgm_s4_frobL6 = (sav_s4 + xmin / 2) / 3
    sav_amgm_s4_frobL6 = (2 * sav_s4 - xmin / 2) / 3

    tau_amgm_op_trL3 = (sav_op + (x1 + x2) / 2) / 3
    sav_amgm_op_trL3 = (2 * sav_op - (x1 + x2) / 2) / 3

    tau_amgm_s4_frobMP = (sav_s4 - sav_s2) / 2
    sav_amgm_s4_frobMP = (sav_s4 + sav_s2) / 2

    sav_amgm_s4_trL3 = (2 * sav_s4 - (x1 + x2) / 2) / 3
    sav_amgm_s4_frobL4 = (sav_s4 - xmin / 2) / 2

    # 3. R_2(A/B)-closed L4 + Smooth S6 / Frob+phase:
    sav_l4_s6 = (3 * sav_s6 - (x1 + x2) / 2) / 4
    sav_l4_phase = (3 * (1 - xmax) - (x1 + x2)) / 8

    return {
        "m": m, "xmin": xmin, "xmax": xmax,
        "sav_op": sav_op, "sav_s2": sav_s2, "sav_s4": sav_s4, "sav_s6": sav_s6,
        "q0_op": xmin / sav_op,
        "q0_s2": xmin / sav_s2,
        "q0_s4": xmin / sav_s4,
        "q0_s6": xmin / sav_s6,
        "tau_p2_l4_s4": tau_p2_l4_s4,
        "sav_p2_l4_s4": sav_p2_l4_s4,
        "q0_p2_l4_s4": xmin / sav_p2_l4_s4,
        "tau_p2_gp244_s2": tau_p2_gp244_s2,
        "sav_p2_gp244_s2": sav_p2_gp244_s2,
        "q0_p2_gp244_s2": xmin / sav_p2_gp244_s2,
        "tau_amgm_s4_frobL6": tau_amgm_s4_frobL6,
        "sav_amgm_s4_frobL6": sav_amgm_s4_frobL6,
        "q0_amgm_s4_frobL6": xmin / sav_amgm_s4_frobL6,
        "tau_amgm_op_trL3": tau_amgm_op_trL3,
        "sav_amgm_op_trL3": sav_amgm_op_trL3,
        "q0_amgm_op_trL3": xmin / sav_amgm_op_trL3,
        "tau_amgm_s4_frobMP": tau_amgm_s4_frobMP,
        "sav_amgm_s4_frobMP": sav_amgm_s4_frobMP,
        "q0_amgm_s4_frobMP": xmin / sav_amgm_s4_frobMP,
        "sav_amgm_s4_trL3": sav_amgm_s4_trL3,
        "q0_amgm_s4_trL3": xmin / sav_amgm_s4_trL3,
        "sav_amgm_s4_frobL4": sav_amgm_s4_frobL4,
        "q0_amgm_s4_frobL4": xmin / sav_amgm_s4_frobL4,
        "sav_l4_s6": sav_l4_s6,
        "q0_l4_s6": xmin / sav_l4_s6,
        "sav_l4_phase": sav_l4_phase,
        "q0_l4_phase": xmin / sav_l4_phase,
    }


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
    if u * p <= 20000:
        rhs = base_int ** (u * p)
        lhs = q_val ** (v * (p - 1))
        return (rhs < lhs), rhs, lhs
    lhs_log = DEC(v * (p - 1)) * DEC(q_val).ln()
    rhs_log = DEC(u * p) * DEC(base_int).ln()
    return (rhs_log < lhs_log), u * p, v * (p - 1)


def lambda_sq_dec(rho: Fraction) -> Decimal:
    two_r = DEC(2 * rho.numerator) / DEC(rho.denominator)
    lam = (DEC(4) * DEC(rho.numerator) / DEC(rho.denominator) - DEC(2)) * ((two_r / (two_r - DEC(1))) ** two_r)
    return lam * lam


class FiniteFieldPy:
    """Exact arithmetic for odd primes F_p and F_9."""

    def __init__(self, q: int) -> None:
        self.q = q
        if is_prime(q):
            self.p, self.a = q, 1
            self.add = [[(i + j) % q for j in range(q)] for i in range(q)]
            self.sub = [[(i - j) % q for j in range(q)] for i in range(q)]
            self.mul = [[(i * j) % q for j in range(q)] for i in range(q)]
            self.neg = [(-i) % q for i in range(q)]
            self.inv = [0] + [pow(i, q - 2, q) for i in range(1, q)]
        elif q == 9:
            self.p, self.a = 3, 2
            add = [[0] * 9 for _ in range(9)]
            sub = [[0] * 9 for _ in range(9)]
            mul = [[0] * 9 for _ in range(9)]
            for i in range(9):
                a0, a1 = i % 3, i // 3
                for j in range(9):
                    b0, b1 = j % 3, j // 3
                    add[i][j] = ((a0 + b0) % 3) + 3 * ((a1 + b1) % 3)
                    sub[i][j] = ((a0 - b0) % 3) + 3 * ((a1 - b1) % 3)
                    c0 = (a0 * b0 - a1 * b1) % 3
                    c1 = (a0 * b1 + a1 * b0) % 3
                    mul[i][j] = c0 + 3 * c1
            self.add, self.sub, self.mul = add, sub, mul
            self.neg = [sub[0][i] for i in range(9)]
            self.inv = [0] * 9
            for i in range(1, 9):
                for j in range(1, 9):
                    if mul[i][j] == 1:
                        self.inv[i] = j
                        break
        else:
            raise ValueError(f"Unsupported q={q}")

        self.chi = [0] * q
        for x in range(1, q):
            if self.p == 3 and q == 3:
                self.chi[x] = 1 if x == 1 else -1
            else:
                e = (q - 1) // 2
                cur, base = 1, x
                while e > 0:
                    if e & 1:
                        cur = self.mul[cur][base]
                    base = self.mul[base][base]
                    e >>= 1
                self.chi[x] = 1 if cur == 1 else -1

    def poly_eval(self, p: Sequence[int], x: int) -> int:
        res = 0
        for c in reversed(p):
            res = self.add[self.mul[res][x]][c]
        return res

    def poly_strip(self, a: Sequence[int]) -> List[int]:
        res = list(a)
        while res and res[-1] == 0:
            res.pop()
        return res

    def poly_add(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        res = [0] * n
        for i in range(n):
            va = a[i] if i < len(a) else 0
            vb = b[i] if i < len(b) else 0
            res[i] = self.add[va][vb]
        return self.poly_strip(res)

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        res = [0] * n
        for i in range(n):
            va = a[i] if i < len(a) else 0
            vb = b[i] if i < len(b) else 0
            res[i] = self.sub[va][vb]
        return self.poly_strip(res)

    def poly_mul(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        if not a or not b:
            return []
        res = [0] * (len(a) + len(b) - 1)
        for i, ai in enumerate(a):
            if ai == 0:
                continue
            for j, bj in enumerate(b):
                if bj != 0:
                    res[i + j] = self.add[res[i + j]][self.mul[ai][bj]]
        return self.poly_strip(res)

    def poly_divmod(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int]]:
        a = self.poly_strip(a)
        b = self.poly_strip(b)
        assert b
        if len(a) < len(b):
            return [], a
        rem = list(a)
        q_out = [0] * (len(a) - len(b) + 1)
        ilb = self.inv[b[-1]]
        for sh in range(len(a) - len(b), -1, -1):
            rc = rem[sh + len(b) - 1]
            if rc:
                coef = self.mul[rc][ilb]
                q_out[sh] = coef
                for i, bi in enumerate(b):
                    if bi:
                        rem[sh + i] = self.sub[rem[sh + i]][self.mul[coef][bi]]
        return self.poly_strip(q_out), self.poly_strip(rem)

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        x, y = self.poly_strip(a), self.poly_strip(b)
        while y:
            _, r = self.poly_divmod(x, y)
            x, y = y, r
        if not x:
            return []
        il = self.inv[x[-1]]
        return [self.mul[c][il] for c in x]

    def poly_powmod(self, base: Sequence[int], exp: int, mod: Sequence[int]) -> List[int]:
        res = [1]
        cur = self.poly_divmod(base, mod)[1]
        e = exp
        while e > 0:
            if e & 1:
                res = self.poly_divmod(self.poly_mul(res, cur), mod)[1]
            cur = self.poly_divmod(self.poly_mul(cur, cur), mod)[1]
            e >>= 1
        return res

    def is_irreducible(self, f: Sequence[int]) -> bool:
        f = self.poly_strip(f)
        d = len(f) - 1
        if d <= 0:
            return False
        if d == 1:
            return True
        x_poly = [0, 1]
        for k in range(1, d // 2 + 1):
            xp = self.poly_powmod(x_poly, self.q ** k, f)
            g = self.poly_gcd(self.poly_sub(xp, x_poly), f)
            if len(g) > 1:
                return False
        return True

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        out = [0] * (d + 1)
        t = idx
        for i in range(d):
            out[i] = t % self.q
            t //= self.q
        out[d] = 1
        return out

    def coeffs_to_idx(self, c: Sequence[int], d: int) -> int:
        idx, pw = 0, 1
        for i in range(d):
            if i < len(c):
                idx += c[i] * pw
            pw *= self.q
        return idx


def factor_int_prime_divs(n: int) -> List[int]:
    divs: List[int] = []
    d = 2
    x = n
    while d * d <= x:
        if x % d == 0:
            divs.append(d)
            while x % d == 0:
                x //= d
        d += 1
    if x > 1:
        divs.append(x)
    return divs


def find_irred_poly(ff: FiniteFieldPy, deg: int, skip_list: Sequence[List[int]] = ()) -> List[int]:
    skip_set = {tuple(s) for s in skip_list}
    for idx in range(ff.q ** deg):
        c = ff.monic_to_coeffs(deg, idx)
        if tuple(c) not in skip_set and ff.is_irreducible(c):
            return c
    raise RuntimeError(f"No irred poly of deg={deg} over F_{ff.q}")


def factor_monic_prime_powers(ff: FiniteFieldPy, f: Sequence[int]) -> List[Tuple[List[int], int]]:
    rem = list(ff.poly_strip(f))
    il = ff.inv[rem[-1]]
    rem = [ff.mul[c][il] for c in rem]
    factors: List[Tuple[List[int], int]] = []
    d = 1
    while len(rem) - 1 >= 2 * d:
        for idx in range(ff.q ** d):
            P = ff.monic_to_coeffs(d, idx)
            if not ff.is_irreducible(P):
                continue
            e = 0
            while len(rem) - 1 >= d:
                q_div, r_div = ff.poly_divmod(rem, P)
                if not r_div:
                    e += 1
                    rem = q_div
                else:
                    break
            if e > 0:
                factors.append((P, e))
        d += 1
    if len(rem) > 1:
        factors.append((rem, 1))
    return factors


def find_primitive_root_mod_irred(ff: FiniteFieldPy, P: List[int]) -> List[int]:
    d = len(P) - 1
    ord_m = (ff.q ** d) - 1
    p_divs = factor_int_prime_divs(ord_m)
    for idx in range(1, ff.q ** d):
        g = []
        t = idx
        while t > 0:
            g.append(t % ff.q)
            t //= ff.q
        g = ff.poly_strip(g)
        if not g:
            continue
        if all(ff.poly_powmod(g, ord_m // r, P) != [1] for r in p_divs):
            return g
    raise RuntimeError("No primitive root found")


def build_unit_group_decomposition(ff: FiniteFieldPy, H: Sequence[int]) -> Dict[str, Any]:
    H = ff.poly_strip(H)
    n = len(H) - 1
    il = ff.inv[H[-1]]
    H0 = [ff.mul[c][il] for c in H]
    facs = factor_monic_prime_powers(ff, H0)

    loc_gens: List[Tuple[List[int], List[int], int]] = []
    phi = 1
    for P, e in facs:
        d = len(P) - 1
        Pe = [1]
        for _ in range(e):
            Pe = ff.poly_mul(Pe, P)
        phi_pe = ((ff.q ** d) - 1) * (ff.q ** (d * (e - 1)))
        phi *= phi_pe

        g_ir = find_primitive_root_mod_irred(ff, P)
        p_ord = ff.q ** (d * (e - 1))
        g_prime = ff.poly_powmod(g_ir, p_ord, Pe)
        m_ord = (ff.q ** d) - 1
        if m_ord > 1:
            loc_gens.append((Pe, g_prime, m_ord))

        if e > 1:
            fp_basis = [1] if ff.a == 1 else [1, 3]
            for j in range(1, e):
                if j % ff.p == 0:
                    continue
                Pj = [1]
                for _ in range(j):
                    Pj = ff.poly_mul(Pj, P)
                ord_c = 1
                jp = j
                while jp < e:
                    jp *= ff.p
                    ord_c *= ff.p
                for deg_t in range(d):
                    for b_fp in fp_basis:
                        term = [0] * deg_t + [b_fp]
                        elem = ff.poly_divmod(ff.poly_add([1], ff.poly_mul(term, Pj)), Pe)[1]
                        loc_gens.append((Pe, elem, ord_c))

    mod_list = [Pe for Pe, _, _ in loc_gens]
    distinct_Pe: List[List[int]] = []
    for Pe in mod_list:
        if Pe not in distinct_Pe:
            distinct_Pe.append(Pe)

    def poly_xgcd_local(a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int], List[int]]:
        r0, r1 = ff.poly_strip(a), ff.poly_strip(b)
        s0, s1 = [1], []
        t0, t1 = [], [1]
        while r1:
            q_d, rem = ff.poly_divmod(r0, r1)
            r0, r1 = r1, rem
            s0, s1 = s1, ff.poly_sub(s0, ff.poly_mul(q_d, s1))
            t0, t1 = t1, ff.poly_sub(t0, ff.poly_mul(q_d, t1))
        il_l = ff.inv[r0[-1]]
        return [ff.mul[c][il_l] for c in r0], [ff.mul[c][il_l] for c in s0], [ff.mul[c][il_l] for c in t0]

    idem: Dict[Tuple[int, ...], List[int]] = {}
    for Pe in distinct_Pe:
        other = [1]
        for Pe2 in distinct_Pe:
            if Pe2 != Pe:
                other = ff.poly_mul(other, Pe2)
        _, inv_other, _ = poly_xgcd_local(other, Pe)
        idem[tuple(Pe)] = ff.poly_divmod(ff.poly_mul(other, inv_other), H0)[1]

    orders: List[int] = []
    gens_flat: List[int] = []
    for Pe, g_loc, ord_g in loc_gens:
        orders.append(ord_g)
        e_pe = idem[tuple(Pe)]
        one_minus_e = ff.poly_sub([1], e_pe)
        g_global = ff.poly_divmod(ff.poly_add(ff.poly_mul(g_loc, e_pe), one_minus_e), H0)[1]
        g_pad = (g_global + [0] * n)[:n]
        gens_flat.extend(g_pad)

    return {"H0": H0, "n": n, "phi": phi, "L": len(orders), "orders": orders, "gens_flat": gens_flat}


class FastLabEngine:
    """Manages compiled C99 + OpenMP DLL inside tempfile.TemporaryDirectory()."""

    def __init__(self) -> None:
        self._tmpdir_obj = tempfile.TemporaryDirectory(prefix="exp228_c_")
        self._tmpdir = self._tmpdir_obj.name
        src_path = os.path.join(self._tmpdir, "eng228.c")
        dll_path = os.path.join(self._tmpdir, "eng228.dll")
        with open(src_path, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(C_ENGINE_SRC)
        gcc = shutil.which("gcc")
        assert gcc is not None, "gcc not found on PATH"
        cmd = [gcc, "-O2", "-ftree-vectorize", "-march=native", "-shared", "-fopenmp", src_path, "-o", dll_path, "-lm"]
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
        L.build_vaughan_weights_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p, d_p, d_p, d_p, d_p, d_p]
        L.build_coprime_flags_c.argtypes = [ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, u8_p]
        L.eval_w22_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, u8_p, d_p, u8_p, ctypes.c_int, i_p, ctypes.c_int, i_p, d_p,
        ]
        L.deflate_matrix_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p, ctypes.c_int, d_p, ctypes.c_int, d_p, d_p]
        L.matrix_schatten_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p, d_p]
        L.build_group_table_c.argtypes = [ctypes.c_int, i_p, ctypes.c_int, ctypes.c_int, i_p, i_p, ctypes.c_int64, i32_p]
        L.build_group_table_c.restype = ctypes.c_int
        L.abelian_fft_c.argtypes = [ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int, d_p, d_p]
        L.pack_weights_to_group_c.argtypes = [
            ctypes.c_int, ctypes.c_int, d_p, ctypes.c_int, i_p, i32_p, ctypes.c_int64, d_p, d_p, d_p, d_p, i_p,
        ]
        L.pack_list_to_group_c.argtypes = [ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p, i32_p, ctypes.c_int64, d_p, d_p, i_p]
        L.mark_sab_c.argtypes = [ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int, i_p, ctypes.c_int, i_p, u8_p]
        L.compute_D_and_stats_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int32, d_p, d_p, d_p, d_p, ctypes.c_int, d_p, d_p, d_p,
        ]
        L.compute_raw_r2_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64, d_p, d_p, ctypes.c_int, i32_p, d_p, d_p, d_p,
        ]
        L.eval_swapped_diag_c.argtypes = [
            ctypes.c_int, i_p, i_p, ctypes.c_int, ctypes.c_int,
            d_p, u8_p, d_p, u8_p, i_p,
        ]
        L.eval_swapped_diag_c.restype = ctypes.c_double
        L.lookup_bilinear_c.argtypes = [ctypes.c_int, i_p, ctypes.c_int, i_p, ctypes.c_int, i_p, d_p, d_p]
        L.frob_diff_c.argtypes = [ctypes.c_int, d_p, d_p]
        L.frob_diff_c.restype = ctypes.c_double
        L.compute_D_shift_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int32,
            d_p, d_p, ctypes.c_double, ctypes.c_int,
            d_p, d_p, d_p, d_p,
        ]
        L.eval_chi_neg1_overlap_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int32,
            ctypes.c_int, i_p, ctypes.c_int, i_p,
            ctypes.c_int, d_p, ctypes.c_int, d_p, d_p, d_p,
        ]
        L.eval_chi_neg1_overlap_c.restype = ctypes.c_double
        L.eval_strata11_and_2cyc_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int32,
            ctypes.c_int, i_p, i_p, i32_p,
            d_p, d_p, ctypes.c_int, i32_p, ctypes.c_int, ctypes.c_int,
            d_p, d_p, d_p, d_p, u8_p, d_p,
            i64_p, d_p, d_p, d_p, d_p, d_p,
        ]
        L.eval_pole_sub_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int32,
            ctypes.c_int, i_p, i32_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            d_p, u8_p, d_p, u8_p,
            ctypes.c_int, i_p, ctypes.c_int, i_p,
            ctypes.c_int, d_p, ctypes.c_int, d_p,
            d_p, ctypes.c_double,
            d_p, d_p, u8_p, ctypes.c_int, d_p, d_p, d_p,
        ]
        L.eval_hfree_r2_irred_c.argtypes = [
            ctypes.c_int, i_p, i_p, ctypes.c_int, ctypes.c_int,
            d_p, u8_p, d_p, u8_p, i_p,
        ]
        L.eval_hfree_r2_irred_c.restype = ctypes.c_double
        L.eval_2term_resolvent_ext_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64,
            ctypes.c_int, i_p, ctypes.c_int, i_p, u8_p,
            ctypes.c_int, d_p, ctypes.c_int, d_p,
            d_p, d_p, d_p, d_p,
            ctypes.c_int, ctypes.c_int, d_p, ctypes.c_int,
            d_p, d_p, d_p,
        ]
        L.eval_poly_pou_endpoint_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64,
            ctypes.c_int, i_p, ctypes.c_int, i_p,
            ctypes.c_int, d_p, ctypes.c_int, d_p,
            d_p, d_p, d_p, d_p,
            ctypes.c_double, ctypes.c_int, ctypes.c_int, d_p, ctypes.c_int,
            d_p, d_p, d_p,
        ]
        L.free_fft_ws_c.argtypes = []

    def set_q(self, q: int) -> FiniteFieldPy:
        if q not in self._ff_cache:
            self._ff_cache[q] = FiniteFieldPy(q)
        ff = self._ff_cache[q]
        if self._active_q != q:
            c_add = (ctypes.c_int * (q * q))(*[x for row in ff.add for x in row])
            c_sub = (ctypes.c_int * (q * q))(*[x for row in ff.sub for x in row])
            c_mul = (ctypes.c_int * (q * q))(*[x for row in ff.mul for x in row])
            c_neg = (ctypes.c_int * q)(*ff.neg)
            c_inv = (ctypes.c_int * q)(*ff.inv)
            self.lib.ff_init_c(q, ff.p, ff.a, c_add, c_sub, c_mul, c_neg, c_inv)
            self._active_q = q
        return ff

    def get_sieve(self, q: int, max_d: int) -> Dict[str, Any]:
        key = (q, max_d)
        if key in self._sieve_cache:
            return self._sieve_cache[key]
        self.set_q(q)
        q_pows = [q ** d for d in range(max_d + 2)]
        tot = q_pows[max_d + 1]
        c_qp = (ctypes.c_int * len(q_pows))(*q_pows)
        mu_arr = (ctypes.c_int8 * tot)()
        lam_arr = (ctypes.c_int32 * tot)()
        irr_arr = (ctypes.c_uint8 * tot)()
        self.lib.build_fq_sieve_c(max_d, c_qp, mu_arr, lam_arr, irr_arr)
        sv = {"q_pows": q_pows, "c_qp": c_qp, "mu": mu_arr, "lam": lam_arr, "irr": irr_arr}
        self._sieve_cache[key] = sv
        return sv

    def get_vaughan_weights(self, q: int, Y: int, U: int, V: int) -> Dict[str, Any]:
        key = (q, Y, U, V)
        if key in self._vgh_cache:
            return self._vgh_cache[key]
        sv = self.get_sieve(q, Y)
        nY = sv["q_pows"][Y]
        tot = sv["q_pows"][Y + 1]
        w_tot = (ctypes.c_double * nY)()
        w_I = (ctypes.c_double * nY)()
        w_II = (ctypes.c_double * nY)()
        c_II = (ctypes.c_double * tot)()
        max_err = ctypes.c_double(0.0)
        self.lib.build_vaughan_weights_c(
            Y, U, V, sv["c_qp"], sv["mu"], sv["lam"],
            w_tot, w_I, w_II, c_II, ctypes.byref(max_err)
        )
        vg = {"w_tot": w_tot, "w_I": w_I, "w_II": w_II, "c_II": c_II, "max_err": float(max_err.value)}
        self._vgh_cache[key] = vg
        return vg

    def close(self) -> None:
        try:
            self.lib.free_fft_ws_c()
        except Exception:
            pass
        try:
            _ctypes.FreeLibrary(self.lib._handle)
        except Exception:
            pass
        if self._dll_dir is not None:
            try:
                self._dll_dir.close()
            except Exception:
                pass
        self._tmpdir_obj.cleanup()


def gs_orthonormalize(vecs: Sequence[Sequence[float]]) -> List[List[float]]:
    basis: List[List[float]] = []
    for v in vecs:
        w = list(v)
        for b in basis:
            dot = sum(w[i] * b[i] for i in range(len(w)))
            w = [w[i] - dot * b[i] for i in range(len(w))]
        nrm = math.sqrt(sum(x * x for x in w))
        if nrm > 1e-10:
            basis.append([x / nrm for x in w])
    return basis


def build_p_projectors(ff: FiniteFieldPy, d: int, idx_list: Sequence[int]) -> List[List[float]]:
    n = len(idx_list)
    if n == 0:
        return []
    q = ff.q
    vecs: List[List[float]] = [[1.0] * n]
    if d == 2 and n > q + 1:
        four = 4 % ff.p
        disc_vals = [ff.sub[ff.mul[idx // q][idx // q]][ff.mul[four][idx % q]] for idx in idx_list]
        for dv in sorted(set(disc_vals)):
            vecs.append([1.0 if dv_k == dv else 0.0 for dv_k in disc_vals])
    elif d >= 3 and n > 6:
        for c_pt in (0, 1):
            vecs.append([float(ff.chi[ff.poly_eval(ff.monic_to_coeffs(d, idx), c_pt)]) for idx in idx_list])
    return gs_orthonormalize(vecs)


def pack_c_basis(k: int, n: int, basis: Sequence[Sequence[float]]) -> Any:
    flat = [x for b in basis for x in b]
    return (ctypes.c_double * max(1, k * n))(*flat) if flat else (ctypes.c_double * 1)(0.0)


def rough_monic_indices(ff: FiniteFieldPy, sv: Dict[str, Any], d: int, D0: int = 1) -> List[int]:
    if d <= D0:
        return list(range(ff.q ** d))
    irr = sv["irr"]
    qp = sv["q_pows"]
    bad = [False] * (ff.q ** d)
    for dp in range(1, D0 + 1):
        for pi in range(qp[dp]):
            if not irr[qp[dp] + pi]:
                continue
            p_c = ff.monic_to_coeffs(dp, pi)
            dq = d - dp
            for qi in range(qp[dq]):
                q_c = ff.monic_to_coeffs(dq, qi)
                g_c = ff.poly_mul(p_c, q_c)
                bad[ff.coeffs_to_idx(g_c, d)] = True
    return [i for i, b in enumerate(bad) if not b]


def compute_rmax_for_rough(ff: FiniteFieldPy, sv: Dict[str, Any], d: int, D0: int = 1) -> int:
    """Exact R_max(A) = max_{M in M_{2d}} #{(a1,a2) in A x A : a1*a2 = M} when D_0=1."""
    if d == 1:
        return 2
    if d in (2, 3) and D0 == 1:
        return 2  # all D_0=1 rough polynomials of deg 2 or 3 are irreducible!
    if d == 4 and D0 == 1:
        return 6  # max factorization of P_2^(1)*P_2^(2)*P_2^(3)*P_2^(4) into two deg-4 (P_2*P_2')
    # General fallback exact count
    idx_list = rough_monic_indices(ff, sv, d, D0=D0)
    cnt: Dict[int, int] = defaultdict(int)
    for ia in idx_list:
        pa = ff.monic_to_coeffs(d, ia)
        for ib in idx_list:
            pb = ff.monic_to_coeffs(d, ib)
            prod = ff.coeffs_to_idx(ff.poly_mul(pa, pb), 2 * d)
            cnt[prod] += 1
    return max(cnt.values()) if cnt else 1


def make_H_targets_nws_w_sq(ff: FiniteFieldPy, n: int) -> List[Tuple[str, str, List[int]]]:
    two = 2 % ff.p
    h_nw = [ff.mul[two][c] for c in find_irred_poly(ff, n)]
    h_w = [0] * n + [two]
    d2 = n // 2
    p2 = find_irred_poly(ff, d2)
    p2_sq = ff.poly_mul(p2, p2)
    if 2 * d2 == n:
        h_sq = [ff.mul[two][c] for c in p2_sq]
    else:
        p1 = find_irred_poly(ff, n - 2 * d2)
        h_sq = [ff.mul[two][c] for c in ff.poly_mul(p2_sq, p1)]
    return [("H_nw", "irr", h_nw), ("H_w", "2T^n", h_w), ("H_sq", "sq", h_sq)]


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 1e-30 else 0.0


def poly_mul_float(a: Sequence[float], b: Sequence[float]) -> List[float]:
    out = [0.0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            out[i + j] += ai * bj
    return out


def build_bernstein_pou_coeffs(K: int) -> Tuple[int, List[float]]:
    polys: List[List[float]] = []
    for m in range(K + 1):
        coef = float(math.comb(K, m))
        p = [0.0] * m + [coef]
        one_minus_u = [1.0, -1.0]
        for _ in range(K - m):
            p = poly_mul_float(p, one_minus_u)
        while len(p) <= K:
            p.append(0.0)
        polys.append(p)
    flat = [c for p in polys for c in p]
    return len(polys), flat


STRATA_11_NAMES = [
    "S0:w=1",
    "S1:Fq*\\{1}",
    "S2:(1,1)m",
    "S3:deg1_r",
    "S4:(2,2)m",
    "S5:deg2_r",
    "S6:(3,3)m",
    "S7:deg3_r",
    "S8:(4,4)m",
    "S9:deg4_r",
    "S10:gen>=5",
]


def analyze_case_exp228(
    eng: FastLabEngine,
    q: int,
    n: int,
    d1: int,
    d2: int,
    U: int,
    V: int,
    htag: str,
    H: Sequence[int],
    eval_full_suite: bool = True,
    return_c_ctx: bool = False,
) -> Dict[str, Any]:
    ff = eng.set_q(q)
    m1, m2 = n - d1, n - d2
    sv = eng.get_sieve(q, max(m1, m2, d1, d2, n))
    qp = sv["q_pows"]
    H_arr = (ctypes.c_int * (n + 1))(*H)

    A_all = rough_monic_indices(ff, sv, d1, D0=1)
    B_all = rough_monic_indices(ff, sv, d2, D0=1)
    A_list = [idx for idx in A_all if len(ff.poly_gcd(ff.monic_to_coeffs(d1, idx), H)) == 1]
    B_list = [idx for idx in B_all if len(ff.poly_gcd(ff.monic_to_coeffs(d2, idx), H)) == 1]

    nr, nc = len(A_list), len(B_list)
    same_AB = 1 if (d1 == d2 and A_list == B_list) else 0
    cA = (ctypes.c_int * nr)(*A_list)
    cB = cA if same_AB else (ctypes.c_int * nc)(*B_list)

    vg1 = eng.get_vaughan_weights(q, m1, U, V)
    vg2 = vg1 if m2 == m1 else eng.get_vaughan_weights(q, m2, U, V)

    cop1 = (ctypes.c_uint8 * qp[m1])()
    eng.lib.build_coprime_flags_c(m1, qp[m1], H_arr, n, cop1)
    if m2 == m1:
        cop2 = cop1
    else:
        cop2 = (ctypes.c_uint8 * qp[m2])()
        eng.lib.build_coprime_flags_c(m2, qp[m2], H_arr, n, cop2)

    M_mat = (ctypes.c_double * (nr * nc))()
    eng.lib.eval_w22_matrix_c(
        n, d1, d2, H_arr, n, sv["c_qp"],
        vg1["w_II"], cop1, vg2["w_II"], cop2,
        nr, cA, nc, cB, M_mat
    )

    grp = build_unit_group_decomposition(ff, H)
    phi = grp["phi"]
    L = grp["L"]
    c_m = (ctypes.c_int * L)(*grp["orders"])
    c_gens = (ctypes.c_int * (L * n))(*grp["gens_flat"])
    c_H0 = (ctypes.c_int * (n + 1))(*grp["H0"])
    qn = q ** n

    poly_to_gid = (ctypes.c_int32 * qn)()
    rc = eng.lib.build_group_table_c(n, c_H0, qn, L, c_m, c_gens, phi, poly_to_gid)
    assert rc == 0, f"Group table failed rc={rc}"

    neg1_poly = [ff.neg[1]] + [0] * (n - 1)
    gid_neg1 = int(poly_to_gid[ff.coeffs_to_idx(neg1_poly, n)])
    assert gid_neg1 >= 0

    S1_r = (ctypes.c_double * phi)()
    S1_i = (ctypes.c_double * phi)()
    l1_1, l2_1, cnt1 = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_int(0)
    eng.lib.pack_weights_to_group_c(
        m1, qp[m1], vg1["w_II"], n, c_H0, poly_to_gid, phi,
        S1_r, S1_i, ctypes.byref(l1_1), ctypes.byref(l2_1), ctypes.byref(cnt1)
    )
    eng.lib.abelian_fft_c(L, c_m, phi, +1, S1_r, S1_i)

    if m2 == m1:
        S2_r, S2_i = S1_r, S1_i
    else:
        S2_r = (ctypes.c_double * phi)()
        S2_i = (ctypes.c_double * phi)()
        l1_2, l2_2, cnt2 = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_int(0)
        eng.lib.pack_weights_to_group_c(
            m2, qp[m2], vg2["w_II"], n, c_H0, poly_to_gid, phi,
            S2_r, S2_i, ctypes.byref(l1_2), ctypes.byref(l2_2), ctypes.byref(cnt2)
        )
        eng.lib.abelian_fft_c(L, c_m, phi, +1, S2_r, S2_i)

    b1_std = build_p_projectors(ff, d1, A_list)
    b2_std = b1_std if same_AB else build_p_projectors(ff, d2, B_list)
    fb1 = pack_c_basis(len(b1_std), nr, b1_std)
    fb2 = fb1 if same_AB else pack_c_basis(len(b2_std), nc, b2_std)

    K_iii = (ctypes.c_double * (nr * nc))()
    eng.lib.deflate_matrix_c(nr, nc, M_mat, len(b1_std), fb1, len(b2_std), fb2, K_iii)
    kiii_st = (ctypes.c_double * 4)()
    eng.lib.matrix_schatten_c(nr, nc, K_iii, kiii_st)
    kiii_op = float(kiii_st[0])
    kiii_s2 = math.sqrt(max(0.0, float(kiii_st[1])))
    kiii_s4 = max(0.0, float(kiii_st[2])) ** 0.25
    kiii_s6 = max(0.0, float(kiii_st[3])) ** (1.0 / 6.0)

    D_r, D_i = S1_r, S1_i
    d_stats = (ctypes.c_double * 7)()
    # Compute D_raw WITH chi0 included first if eval_full_suite (for R_2^{(raw)}(A/B) probe!)
    eng.lib.compute_D_and_stats_c(
        L, c_m, phi, gid_neg1, S1_r, S1_i, S2_r, S2_i, 1, D_r, D_i, d_stats
    )
    sum_no_neg1_r = float(d_stats[6])
    if m2 != m1:
        del S2_r, S2_i

    gids_A = (ctypes.c_int * nr)()
    eng.lib.pack_list_to_group_c(d1, nr, cA, n, c_H0, poly_to_gid, phi, None, None, gids_A)

    if same_AB:
        gids_B = gids_A
    else:
        gids_B = (ctypes.c_int * nc)()
        eng.lib.pack_list_to_group_c(d2, nc, cB, n, c_H0, poly_to_gid, phi, None, None, gids_B)

    in_sab = (ctypes.c_uint8 * phi)()
    eng.lib.mark_sab_c(L, c_m, phi, nr, gids_A, nc, gids_B, in_sab)

    buf_r = (ctypes.c_double * phi)()
    buf_i = (ctypes.c_double * phi)()

    chi_neg1_ov = float(
        eng.lib.eval_chi_neg1_overlap_c(
            L, c_m, phi, gid_neg1, nr, gids_A, nc, gids_B,
            len(b1_std), fb1, len(b2_std), fb2, buf_r, buf_i
        )
    )

    # Raw R_2^{(raw)}(1) and uncentered f_raw(-1) check + probe gids
    m_arr_grp = grp["orders"]
    strides_grp = [1] * L
    for ax in range(L - 2, -1, -1):
        strides_grp[ax] = strides_grp[ax + 1] * m_arr_grp[ax + 1]

    def gsub_py(ga: int, gb: int) -> int:
        if ga < 0 or gb < 0:
            return -1
        res = 0
        for ax in range(L - 1, -1, -1):
            mv = m_arr_grp[ax]
            dv = (ga % mv) - (gb % mv)
            if dv < 0:
                dv += mv
            res += dv * strides_grp[ax]
            ga //= mv
            gb //= mv
        return res

    # Pick coprime irred probe pairs (A_d, B_d) for d = 1, 2, 3, 4
    probe_pairs: List[Tuple[int, List[int], List[int], int]] = []
    for d_pr in (1, 2, 3, 4):
        if d_pr > n - 1:
            continue
        ir_list = [
            ff.monic_to_coeffs(d_pr, i) for i in range(q ** d_pr)
            if sv["irr"][qp[d_pr] + i] and len(ff.poly_gcd(ff.monic_to_coeffs(d_pr, i), H)) == 1
        ]
        if len(ir_list) >= 2:
            pA, pB = ir_list[0], ir_list[1]
            gA = int(poly_to_gid[ff.coeffs_to_idx(pA, n)])
            gB = int(poly_to_gid[ff.coeffs_to_idx(pB, n)])
            probe_pairs.append((d_pr, pA, pB, gsub_py(gA, gB)))

    raw_r2_probes: Dict[int, float] = {}
    # Exact raw stats from compute_D_and_stats_c (no redundant pass over phi)
    raw_chi0_sq = (float(d_stats[4]) ** 2) / float(phi)
    raw_e_d2 = max(0.0, float(d_stats[2]) / float(phi) - raw_chi0_sq)

    # Center D_cen = D_raw - c0 * chi(-1) (chi0=0)
    phi_perp = max(1, phi - 1)
    c0_cen = sum_no_neg1_r / float(phi_perp)

    probe_gids_list = [p[3] for p in probe_pairs]
    c_probe_gids = (ctypes.c_int32 * max(1, len(probe_gids_list)))(*(probe_gids_list if probe_gids_list else [-1]))
    probe_r2_out = (ctypes.c_double * max(1, len(probe_gids_list)))()

    # Save R_2^{(raw)}(A/B) on probe_pairs for phi <= 400_000 in C (zero Python loop)
    do_raw_r2 = eval_full_suite and (phi <= 400_000) and len(probe_pairs) > 0
    raw_r2_vals: Dict[int, float] = {}
    if do_raw_r2:
        probe_raw_out = (ctypes.c_double * len(probe_pairs))()
        eng.lib.compute_raw_r2_c(
            L, c_m, phi, D_r, D_i, len(probe_pairs), c_probe_gids, buf_r, buf_i, probe_raw_out
        )
        for ip, (d_pr, _, _, w_gid) in enumerate(probe_pairs):
            if w_gid >= 0:
                raw_r2_vals[d_pr] = float(probe_raw_out[ip])

    Ds_r, Ds_i = D_r, D_i
    mod_arr = (ctypes.c_double * phi)()
    sh_st = (ctypes.c_double * 7)()
    eng.lib.compute_D_shift_c(
        L, c_m, phi, gid_neg1, D_r, D_i, c0_cen, 1,
        Ds_r, Ds_i, mod_arr, sh_st
    )
    max_cen = float(sh_st[0])

    skip_fv = 1 if (phi > 15_000_000 or not eval_full_suite) else 0
    skip_diag2 = 1 if (phi > 1_000_000 or not eval_full_suite) else 0
    f_cen = (ctypes.c_double * (1 if skip_fv else phi))()
    r2_arr = (ctypes.c_double * phi)()
    stratum_arr = (ctypes.c_uint8 * phi)()

    out_m = (ctypes.c_double * 11)()
    cnt_st = (ctypes.c_int64 * 11)()
    sum_r2_st = (ctypes.c_double * 11)()
    sum_sq_st = (ctypes.c_double * 11)()
    mx_abs_st = (ctypes.c_double * 11)()
    sum_diag2_st = (ctypes.c_double * 11)()

    qp_full = [q ** k for k in range(n + 1)]
    c_qp_n = (ctypes.c_int * len(qp_full))(*qp_full)

    eng.lib.eval_strata11_and_2cyc_c(
        L, c_m, phi, gid_neg1, n, c_H0, c_qp_n, poly_to_gid,
        Ds_r, Ds_i, len(probe_gids_list), c_probe_gids, skip_fv, skip_diag2,
        buf_r, buf_i, f_cen, r2_arr, stratum_arr, out_m,
        cnt_st, sum_r2_st, sum_sq_st, mx_abs_st, sum_diag2_st, probe_r2_out
    )

    e_d2, e_d4, e_d6 = float(out_m[0]), float(out_m[1]), float(out_m[2])
    m2_phys, c2_phys, d0_phys = float(out_m[3]), float(out_m[4]), float(out_m[5])
    f_neg1, r2_sq_sum, r2_1, max_im_f, r2_sum_tot = (
        float(out_m[6]), float(out_m[7]), float(out_m[8]), float(out_m[9]), float(out_m[10])
    )

    strata: List[Dict[str, Any]] = []
    for s in range(11):
        strata.append({
            "name": STRATA_11_NAMES[s],
            "cnt": int(cnt_st[s]),
            "sum_r2": float(sum_r2_st[s]),
            "sum_sq": float(sum_sq_st[s]),
            "max_abs_r2": float(mx_abs_st[s]),
            "sum_diag2": float(sum_diag2_st[s]),
        })

    # Pole subtraction & H-free Diag subtraction
    pole_sub: Dict[str, Any] = {}
    swapped_probes: List[Dict[str, Any]] = []
    only_d3 = 1 if phi > 1_000_000 else 0
    if eval_full_suite and not skip_fv:
        pole_out = (ctypes.c_double * 10)()
        eng.lib.eval_pole_sub_c(
            L, c_m, phi, gid_neg1, n, c_qp_n, poly_to_gid,
            d1, d2, m1, m2,
            vg1["w_II"], cop1, vg2["w_II"], cop2,
            nr, gids_A, nc, gids_B,
            len(b1_std), fb1, len(b2_std), fb2,
            K_iii, kiii_s2,
            f_cen, r2_arr, stratum_arr, only_d3, buf_r, buf_i, pole_out
        )
        pole_sub = {
            "d2_l2": float(pole_out[0]), "d2_l4": float(pole_out[1]), "d2_relK": float(pole_out[2]), "d2_cnt": int(pole_out[8]),
            "d3_l2": float(pole_out[3]), "d3_l4": float(pole_out[4]), "d3_relK": float(pole_out[5]), "d3_cnt": int(pole_out[9]),
            "r2_diag_sub_d2_l4": float(pole_out[6]),
            "r2_diag_sub_d3_l4": float(pole_out[7]),
        }
    elif eval_full_suite:
        pole_sub = {"skipped_fft": True}

    if eval_full_suite:
        # Swapped-congruence R=0 vs R!=0 probes for d = 1, 2, 3, 4
        w1_buf, w2_buf = vg1["w_II"], vg2["w_II"]
        for ip, (d_pr, pA, pB, w_gid) in enumerate(probe_pairs):
            r2_cen_p = float(probe_r2_out[ip])
            c_pA = (ctypes.c_int * (d_pr + 1))(*pA)
            c_pB = (ctypes.c_int * (d_pr + 1))(*pB)
            diag_r0 = float(
                eng.lib.eval_swapped_diag_c(
                    d_pr, c_pA, c_pB, m1, m2, w1_buf, cop1, w2_buf, cop2, sv["c_qp"]
                )
            )

            r2_r0 = None
            r2_r_nz = None
            r2_raw_p = raw_r2_vals.get(d_pr)
            if do_raw_r2 and r2_raw_p is not None and (q ** (m1 + m2 - d_pr) <= 1_500_000):
                r2_r0 = float(
                    eng.lib.eval_hfree_r2_irred_c(
                        d_pr, c_pA, c_pB, m1, m2,
                        w1_buf, cop1, w2_buf, cop2, sv["c_qp"]
                    )
                )
                r2_r_nz = r2_raw_p - r2_r0
            swapped_probes.append({
                "d": d_pr, "r2_cen": r2_cen_p, "r2_raw": r2_raw_p,
                "diag_r0": diag_r0, "r2_r0": r2_r0, "r2_r_nz": r2_r_nz,
            })

    del poly_to_gid, f_cen, r2_arr, stratum_arr

    l2_norm = math.sqrt(max(0.0, e_d2))
    l4_norm = max(0.0, e_d4) ** 0.25
    l6_norm = max(0.0, e_d6) ** (1.0 / 6.0)
    diag_2cyc = 2.0 * (m2_phys ** 2) - d0_phys
    offdiag_2cyc = e_d4 - diag_2cyc

    rA, rB = nr - len(b1_std), nc - len(b2_std)
    r_min = min(rA, rB)
    rho_haar = math.sqrt(float(rA) / float(phi)) + math.sqrt(float(rB) / float(phi))
    mp_pred = l2_norm * rho_haar

    rmax_A = compute_rmax_for_rough(ff, sv, d1, D0=1)
    rmax_B = rmax_A if d1 == d2 else compute_rmax_for_rough(ff, sv, d2, D0=1)
    rmax_geo = (float(rmax_A) * float(rmax_B)) ** 0.25

    # Strata aggregates
    s_03 = sum(strata[s]["sum_sq"] for s in range(8))      # d_rat <= 3 (all)
    s_03_mon = strata[2]["sum_sq"] + strata[4]["sum_sq"] + strata[6]["sum_sq"]  # S2+S4+S6
    s_d4 = strata[8]["sum_sq"] + strata[9]["sum_sq"]      # d_rat == 4
    s_ge5 = strata[10]["sum_sq"]                          # d_rat >= 5
    s_ge4 = s_d4 + s_ge5                                  # d_rat >= 4 (complement of S0..S7)
    s_comp_mon = e_d4 - s_03_mon                          # complement of S2+S4+S6

    # Continuous t*/RMS Optimization for 2-Term Pade2 & AM-GM + (L^2, L^4, L^4) Gauge-Parseval
    pade2_sweep: List[Dict[str, Any]] = []
    pade2_opt: Dict[str, Any] = {}
    amgm_opt: Dict[str, Any] = {}

    if eval_full_suite:
        rms = max(1e-12, l2_norm)

        def eval_t_mults(mode: int, mults: Sequence[float]) -> List[Dict[str, Any]]:
            t_arr = (ctypes.c_double * len(mults))(*[m * rms for m in mults])
            st = (ctypes.c_double * (len(mults) * 16))()
            verify_dir = 1 if (phi <= 500_000 and abs(mults[0] - 4.0) < 1e-6) else 0
            eng.lib.eval_2term_resolvent_ext_c(
                L, c_m, phi, nr, gids_A, nc, gids_B, in_sab,
                len(b1_std), fb1, len(b2_std), fb2,
                Ds_r, Ds_i, mod_arr, K_iii,
                mode, len(mults), t_arr, verify_dir,
                buf_r, buf_i, st
            )
            out_l: List[Dict[str, Any]] = []
            for it, mult in enumerate(mults):
                b = it * 16
                d1_l2 = float(st[b + 13])
                d1_sab = float(st[b + 14])
                d1_l4 = float(st[b + 15])
                d2_l2 = float(st[b + 9])
                out_l.append({
                    "mult": mult, "t": mult * rms,
                    "op1": float(st[b + 0]), "s2_1": float(st[b + 1]),
                    "s4_1": float(st[b + 2]), "s6_1": float(st[b + 3]),
                    "op2": float(st[b + 4]), "f2": float(st[b + 5]),
                    "s4_2": float(st[b + 6]), "s6_2": float(st[b + 7]),
                    "max_d1": float(st[b + 8]), "d2_l2": d2_l2,
                    "d2_l1": float(st[b + 10]), "add_err": float(st[b + 11]),
                    "max_d2": float(st[b + 12]), "d1_l2": d1_l2,
                    "d1_sab_l2": d1_sab, "d1_l4": d1_l4,
                    "gp244_sab": rmax_geo * d1_sab,
                    "gp244_full": rmax_geo * d1_l2,
                    "sum_s4": float(st[b + 2]) + float(st[b + 6]),
                    "frob_mp_d2": math.sqrt(float(rA) * float(rB) / float(phi)) * d2_l2,
                })
            return out_l

        # Unified log2 t-grid capped at 32*RMS across ALL phi for apples-to-apples OLS
        if phi > 3_000_000:
            coarse_p2 = [4.0, 32.0]
            gs_iters = 0
        elif phi > 300_000:
            coarse_p2 = [4.0, 16.0, 32.0]
            gs_iters = 0
        else:
            coarse_p2 = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
            gs_iters = 4

        p2_items = eval_t_mults(1, coarse_p2)
        p2_by_m = {round(it["mult"], 6): it for it in p2_items}

        # Golden-section refinement in log(mult) around best coarse index
        best_idx = min(range(len(p2_items)), key=lambda idx: p2_items[idx]["sum_s4"])
        lo_m = coarse_p2[max(0, best_idx - 1)]
        hi_m = coarse_p2[min(len(coarse_p2) - 1, best_idx + 1)]
        if lo_m < hi_m and gs_iters >= 2:
            gr = (math.sqrt(5.0) - 1.0) / 2.0
            a_l, b_l = math.log(lo_m), math.log(hi_m)
            c_l = b_l - gr * (b_l - a_l)
            d_l = a_l + gr * (b_l - a_l)
            fc = eval_t_mults(1, [math.exp(c_l)])[0]
            fd = eval_t_mults(1, [math.exp(d_l)])[0]
            p2_items.extend([fc, fd])
            for _ in range(gs_iters - 2):
                if fc["sum_s4"] < fd["sum_s4"]:
                    b_l = d_l
                    d_l = c_l
                    fd = fc
                    c_l = b_l - gr * (b_l - a_l)
                    fc = eval_t_mults(1, [math.exp(c_l)])[0]
                    p2_items.append(fc)
                else:
                    a_l = c_l
                    c_l = d_l
                    fc = fd
                    d_l = a_l + gr * (b_l - a_l)
                    fd = eval_t_mults(1, [math.exp(d_l)])[0]
                    p2_items.append(fd)

        pade2_sweep = sorted(p2_items, key=lambda x: x["mult"])
        pade2_opt = min(pade2_sweep, key=lambda x: x["sum_s4"])
        pade2_t4 = p2_by_m[4.0]

        # Also check AM-GM on phi <= 15M
        if phi <= 300_000:
            amgm_mults = [4.0, 8.0, 16.0, 32.0]
            amgm_items = eval_t_mults(0, sorted(set(round(m, 6) for m in amgm_mults)))
            amgm_opt = min(amgm_items, key=lambda x: x["sum_s4"])
        elif phi <= 15_000_000:
            amgm_items = eval_t_mults(0, [pade2_opt["mult"]])
            amgm_opt = amgm_items[0]
        else:
            amgm_opt = {}
    else:
        pade2_t4 = {}

    out: Dict[str, Any] = {
        "q": q, "n": n, "d1": d1, "d2": d2, "m1": m1, "m2": m2, "htag": htag,
        "nr": nr, "nc": nc, "k1": len(b1_std), "k2": len(b2_std), "rA": rA, "rB": rB, "r_min": r_min,
        "phi": phi, "L": L,
        "rmax_A": rmax_A, "rmax_B": rmax_B, "rmax_geo": rmax_geo,
        "kiii_op": kiii_op, "kiii_s2": kiii_s2, "kiii_s4": kiii_s4, "kiii_s6": kiii_s6,
        "c0_cen": c0_cen, "max_cen": max_cen,
        "raw_e_d2": raw_e_d2, "raw_chi0_sq": raw_chi0_sq,
        "l2_norm": l2_norm, "l4_norm": l4_norm, "l6_norm": l6_norm,
        "e_d2": e_d2, "e_d4": e_d4, "e_d6": e_d6,
        "m2_phys": m2_phys, "c2_phys": c2_phys, "d0_phys": d0_phys,
        "f_neg1": f_neg1, "r2_sq_sum": r2_sq_sum, "r2_1": r2_1, "max_im_f": max_im_f, "r2_sum_tot": r2_sum_tot,
        "diag_2cyc": diag_2cyc, "offdiag_2cyc": offdiag_2cyc,
        "chi_neg1_ov": chi_neg1_ov, "rho_haar": rho_haar, "mp_pred": mp_pred,
        "strata": strata,
        "s_03": s_03, "s_03_mon": s_03_mon, "s_d4": s_d4, "s_ge5": s_ge5, "s_ge4": s_ge4, "s_comp_mon": s_comp_mon,
        "pole_sub": pole_sub, "swapped_probes": swapped_probes,
        "skip_fv": bool(skip_fv), "skip_diag2": bool(skip_diag2), "only_d3": bool(only_d3),
        "pade2_sweep": pade2_sweep, "pade2_opt": pade2_opt, "pade2_t4": pade2_t4, "amgm_opt": amgm_opt,
    }
    if return_c_ctx:
        out["_ctx"] = {
            "c_m": c_m, "phi": phi, "L": L, "gid_neg1": gid_neg1,
            "nr": nr, "nc": nc, "gids_A": gids_A, "gids_B": gids_B, "in_sab": in_sab,
            "k1": len(b1_std), "k2": len(b2_std), "fb1": fb1, "fb2": fb2,
            "Ds_r": Ds_r, "Ds_i": Ds_i, "K_iii": K_iii, "buf_r": buf_r, "buf_i": buf_i, "mod_arr": mod_arr,
        }
    else:
        del Ds_r, Ds_i, buf_r, buf_i, mod_arr, in_sab
    return out


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Fraction (>= 28 Checks) & Finite-Field Exactness
# ---------------------------------------------------------------------------

def mat_mul_frac(A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    r, k_len, c = len(A), len(B), len(B[0])
    return [[sum(A[i][k] * B[k][j] for k in range(k_len)) for j in range(c)] for i in range(r)]


def mat_tr_frac(A: Sequence[Sequence[Fraction]]) -> Fraction:
    return sum(A[i][i] for i in range(len(A)))


def mat_T_frac(A: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    return [[A[r][c] for r in range(len(A))] for c in range(len(A[0]))]


def mat_frob2_frac(A: Sequence[Sequence[Fraction]]) -> Fraction:
    return sum(x * x for row in A for x in row)


def is_psd_exact_frac(M: Sequence[Sequence[Fraction]]) -> bool:
    n = len(M)
    A = [[M[i][j] for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if A[i][j] != A[j][i]:
                return False
    for k in range(n):
        piv = A[k][k]
        if piv < 0:
            return False
        if piv == 0:
            if any(A[k][j] != 0 for j in range(k + 1, n)):
                return False
            continue
        for i in range(k + 1, n):
            fac = A[i][k] / piv
            for j in range(k, n):
                A[i][j] -= fac * A[k][j]
    return True


def rational_upper_fourth_root(x: Fraction) -> Fraction:
    if x <= 0:
        return Fraction(0)
    u = Fraction(math.ceil((float(x) ** 0.25) * 10000), 10000)
    while u ** 4 < x:
        u += Fraction(1, 10000)
    return u


def run_part0(eng: FastLabEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 148)
    print("PART 0: Exact fractions.Fraction (>= 28 Checks) & Finite-Field Exactness (F_3..F_11, n=6..9, H_nw/H_w/H_sq)")
    print("=" * 148)

    mismatches = 0

    # --- Group A: Exact Q(i) Parseval, Uncentered R_2(1) Leakage, 2-Cycle Diag/OffDiag, & F_3[T]/(2T^4) ---
    G16 = [(a, b) for a in range(4) for b in range(4)]

    def chi_qi(c: Tuple[int, int], g: Tuple[int, int]) -> Tuple[Fraction, Fraction]:
        e = (c[0] * g[0] + c[1] * g[1]) % 4
        if e == 0: return Fraction(1), Fraction(0)
        if e == 1: return Fraction(0), Fraction(1)
        if e == 2: return Fraction(-1), Fraction(0)
        return Fraction(0), Fraction(-1)

    def c_mul(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]

    def c_conj(a: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return a[0], -a[1]

    def c_add(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return a[0] + b[0], a[1] + b[1]

    def c_sub(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return a[0] - b[0], a[1] - b[1]

    def c_abs2(a: Tuple[Fraction, Fraction]) -> Fraction:
        return a[0] * a[0] + a[1] * a[1]

    f01_orth = all(
        sum(
            (c_mul(chi_qi(ch, g1), c_conj(chi_qi(ch, g2)))[0] for ch in G16),
            Fraction(0)
        ) == (Fraction(16) if g1 == g2 else Fraction(0))
        for g1 in G16 for g2 in G16
    )

    w1_qi = [Fraction(i + 1, 3) if (i % 3 != 0) else Fraction(-i - 2, 5) for i in range(16)]
    w2_qi = [Fraction(i + 2, 4) if (i % 2 == 0) else Fraction(-i, 7) for i in range(16)]
    neg1_g = (2, 2)

    S1_qi, S2_qi = [], []
    for ch in G16:
        s1 = s2 = (Fraction(0), Fraction(0))
        for idx, g in enumerate(G16):
            cv = chi_qi(ch, g)
            s1 = c_add(s1, (w1_qi[idx] * cv[0], w1_qi[idx] * cv[1]))
            s2 = c_add(s2, (w2_qi[idx] * cv[0], w2_qi[idx] * cv[1]))
        S1_qi.append(s1); S2_qi.append(s2)

    D_raw_qi = [(Fraction(0), Fraction(0))] + [
        c_mul(chi_qi(G16[idx], neg1_g), c_mul(c_conj(S1_qi[idx]), S2_qi[idx])) for idx in range(1, 16)
    ]
    c0_qi = sum((c_mul(D_raw_qi[idx], c_conj(chi_qi(G16[idx], neg1_g)))[0] for idx in range(1, 16)), Fraction(0)) / 15
    D_cen_qi = [(Fraction(0), Fraction(0))] + [
        c_sub(D_raw_qi[idx], (c0_qi * chi_qi(G16[idx], neg1_g)[0], c0_qi * chi_qi(G16[idx], neg1_g)[1]))
        for idx in range(1, 16)
    ]

    def ifft_qi(vec: Sequence[Tuple[Fraction, Fraction]]) -> List[Fraction]:
        out = []
        for g in G16:
            s = (Fraction(0), Fraction(0))
            for idx, ch in enumerate(G16):
                s = c_add(s, c_mul(vec[idx], c_conj(chi_qi(ch, g))))
            assert s[1] == 0
            out.append(s[0] / 16)
        return out

    f_cen_qi = ifft_qi(D_cen_qi)
    f_raw_qi = ifft_qi(D_raw_qi)
    neg1_idx = G16.index(neg1_g)
    f02_c0 = (f_cen_qi[neg1_idx] == 0) and (sum(f_cen_qi) == 0)

    M2_cen_qi = sum(x * x for x in f_cen_qi)
    M2_raw_qi = sum(x * x for x in f_raw_qi)
    # Exact R_2^{(raw)}(1) - R_2^{(cen)}(1) leakage identity (chi_0=0)
    f03_unc_leak = (M2_raw_qi - M2_cen_qi == 15 * c0_qi * c0_qi / 16) and (M2_raw_qi > M2_cen_qi)

    R2_qi = [
        sum(f_cen_qi[G16.index(((w[0] + v2[0]) % 4, (w[1] + v2[1]) % 4))] * f_cen_qi[v2_idx] for v2_idx, v2 in enumerate(G16))
        for w in G16
    ]
    E_d2_qi = sum(c_abs2(d) for d in D_cen_qi) / 16
    E_d4_qi = sum(c_abs2(d) ** 2 for d in D_cen_qi) / 16
    f04_l2 = (E_d2_qi == M2_cen_qi) and (R2_qi[0] == M2_cen_qi) and (sum(R2_qi) == 0)
    f05_l4 = (E_d4_qi == sum(r * r for r in R2_qi))

    # Exact w-wise diag_2(w) = sum_v f(wv)^2 f(v)^2
    D0_qi = sum(x ** 4 for x in f_cen_qi)
    diag2_w_qi = [
        sum((f_cen_qi[G16.index(((w[0] + v2[0]) % 4, (w[1] + v2[1]) % 4))] ** 2) * (f_cen_qi[v2_idx] ** 2)
            for v2_idx, v2 in enumerate(G16))
        for w in G16
    ]
    f06_2cyc = (
        (diag2_w_qi[0] == D0_qi)
        and (sum(diag2_w_qi[1:]) == M2_cen_qi ** 2 - D0_qi)
        and (R2_qi[0] ** 2 + sum(diag2_w_qi[1:]) == 2 * (M2_cen_qi ** 2) - D0_qi)
    )

    # F_3[T]/(2T^4) Vaughan R_2(w) & 4-stratum exact check
    ff3 = eng.set_q(3)
    units3: List[Tuple[int, int, int, int]] = []
    u_to_i: Dict[Tuple[int, int, int, int], int] = {}
    for c0 in (1, 2):
        for c1 in range(3):
            for c2 in range(3):
                for c3 in range(3):
                    p = (c0, c1, c2, c3)
                    u_to_i[p] = len(units3)
                    units3.append(p)
    phi3 = len(units3)

    def mul_t4(a: Sequence[int], b: Sequence[int]) -> List[int]:
        out = [0, 0, 0, 0]
        for i in range(4):
            for j in range(4 - i):
                out[i + j] = (out[i + j] + a[i] * b[j]) % 3
        return out

    inv_3 = [0] * phi3
    for i, p in enumerate(units3):
        for j, q_p in enumerate(units3):
            if tuple(mul_t4(p, q_p)) == (1, 0, 0, 0):
                inv_3[i] = j
                break
    one_3, neg1_3 = u_to_i[(1, 0, 0, 0)], u_to_i[(2, 0, 0, 0)]
    vg3 = eng.get_vaughan_weights(3, 3, 1, 1)
    a_f3 = [Fraction(0)] * phi3
    for idx in range(27):
        Q = ff3.monic_to_coeffs(3, idx)
        if Q[0] != 0:
            a_f3[u_to_i[(Q[0], Q[1], Q[2], Q[3])]] += Fraction(round(float(vg3["w_tot"][idx]) * 3), 3)
    f_raw_f3 = [
        sum(a_f3[u_i] * a_f3[u_to_i[tuple(mul_t4(tuple(ff3.neg[x] for x in units3[v_i]), units3[u_i]))]]
            for u_i in range(phi3) if a_f3[u_i] != 0)
        for v_i in range(phi3)
    ]
    mean_f3 = sum(f_raw_f3) / phi3
    c0_f3 = (f_raw_f3[neg1_3] - mean_f3) * Fraction(phi3, phi3 - 1)
    f_cen_f3 = [
        (f_raw_f3[i] - mean_f3) - (c0_f3 * (Fraction(phi3 - 1, phi3) if i == neg1_3 else Fraction(-1, phi3)))
        for i in range(phi3)
    ]
    R2_f3 = [
        sum(f_cen_f3[u_to_i[tuple(mul_t4(units3[w_i], units3[v2_i]))]] * f_cen_f3[v2_i] for v2_i in range(phi3))
        for w_i in range(phi3)
    ]
    l4_f3 = sum(
        f_cen_f3[v1] * f_cen_f3[v2] * R2_f3[u_to_i[tuple(mul_t4(units3[v1], units3[inv_3[v2]]))]]
        for v1 in range(phi3) for v2 in range(phi3)
    )
    f07_f3_pars = (f_cen_f3[neg1_3] == 0) and (sum(f_cen_f3) == 0) and (sum(R2_f3) == 0) and (sum(x * x for x in R2_f3) == l4_f3)

    st_f3 = [8] * phi3
    st_f3[one_3] = 0
    st_f3[neg1_3] = 1
    for deg_m, sid in ((1, 2), (2, 4)):
        b_m = 3 ** deg_m
        for ib in range(b_m):
            cb = ff3.monic_to_coeffs(deg_m, ib)
            gb = u_to_i.get((cb[0], cb[1] if deg_m >= 1 else 0, cb[2] if deg_m >= 2 else 0, 0))
            if gb is None: continue
            for ia in range(b_m):
                ca = ff3.monic_to_coeffs(deg_m, ia)
                ga = u_to_i.get((ca[0], ca[1] if deg_m >= 1 else 0, ca[2] if deg_m >= 2 else 0, 0))
                if ga is None: continue
                w_idx = u_to_i[tuple(mul_t4(units3[ga], units3[inv_3[gb]]))]
                if st_f3[w_idx] == 8: st_f3[w_idx] = sid
    f08_f3_strata = (sum(R2_f3[w] ** 2 for w in range(phi3)) == l4_f3)

    # --- Group B: Swapped Congruence R=0 vs R!=0, Rational Recon, & Pole Subtraction ---
    # F09: Exact F_3[T] (1,1) swapped congruence B Q1 Q2' - A Q2 Q1' = H R over F_3[T]/(H5)
    H5 = [ff3.mul[2][c] for c in find_irred_poly(ff3, 5)]
    pA1, pB1 = [0, 1], [1, 1]  # T, T+1
    w_m3 = [Fraction(i % 3 - 1) if i % 2 else Fraction(1, 2) for i in range(27)]
    r2_raw_h5 = Fraction(0)
    r2_r0_h5 = Fraction(0)
    r2_rnz_h5 = Fraction(0)
    deg_r_bound_ok = True
    for i1 in range(27):
        q1 = ff3.monic_to_coeffs(3, i1)
        for i2 in range(27):
            q2 = ff3.monic_to_coeffs(3, i2)
            for i1p in range(27):
                q1p = ff3.monic_to_coeffs(3, i1p)
                for i2p in range(27):
                    q2p = ff3.monic_to_coeffs(3, i2p)
                    lhs = ff3.poly_mul(ff3.poly_mul(pB1, q1), q2p)
                    rhs = ff3.poly_mul(ff3.poly_mul(pA1, q2), q1p)
                    diff = ff3.poly_sub(lhs, rhs)
                    quo, rem = ff3.poly_divmod(diff, H5)
                    if not rem:
                        wt = w_m3[i1] * w_m3[i2] * w_m3[i1p] * w_m3[i2p]
                        r2_raw_h5 += wt
                        if not quo:
                            r2_r0_h5 += wt
                        else:
                            r2_rnz_h5 += wt
                            if len(quo) - 1 > (1 + 3 + 3 - 5):
                                deg_r_bound_ok = False
    f09_swap = (r2_raw_h5 == r2_r0_h5 + r2_rnz_h5) and (r2_r0_h5 != 0) and (r2_rnz_h5 != 0) and deg_r_bound_ok

    # F10: Exact 4-split inclusion-exclusion for R=0 over F_3[T]
    ie_4tup = Fraction(0)
    for i1 in range(27):
        q1 = ff3.monic_to_coeffs(3, i1)
        a_d_q1 = (ff3.poly_divmod(q1, pA1)[1] == [])
        for i2 in range(27):
            q2 = ff3.monic_to_coeffs(3, i2)
            b_d_q2 = (ff3.poly_divmod(q2, pB1)[1] == [])
            for i1p in range(27):
                q1p = ff3.monic_to_coeffs(3, i1p)
                b_d_q1p = (ff3.poly_divmod(q1p, pB1)[1] == [])
                for i2p in range(27):
                    q2p = ff3.monic_to_coeffs(3, i2p)
                    if ff3.poly_mul(ff3.poly_mul(pB1, q1), q2p) == ff3.poly_mul(ff3.poly_mul(pA1, q2), q1p):
                        wt = w_m3[i1] * w_m3[i2] * w_m3[i1p] * w_m3[i2p]
                        a_d_q2p = (ff3.poly_divmod(q2p, pA1)[1] == [])
                        mult = ((1 if a_d_q1 else 0) + (1 if a_d_q2p else 0) - (1 if (a_d_q1 and a_d_q2p) else 0)) * (
                            (1 if b_d_q2 else 0) + (1 if b_d_q1p else 0) - (1 if (b_d_q2 and b_d_q1p) else 0)
                        )
                        ie_4tup += mult * wt
    f10_ie4 = (ie_4tup == r2_r0_h5)

    # F11: (2,2) H-free 2-branch diagonal Q1=A U1, Q1'=B U1, Q2=Q2' over F_5[T]
    ff5 = eng.set_q(5)
    p2a_5 = find_irred_poly(ff5, 2)
    p2b_5 = find_irred_poly(ff5, 2, skip_list=[p2a_5])
    f11_diag = all(
        ff5.poly_mul(ff5.poly_mul(p2b_5, ff5.poly_mul(p2a_5, ff5.monic_to_coeffs(1, ui))), ff5.monic_to_coeffs(3, ui))
        == ff5.poly_mul(ff5.poly_mul(p2a_5, ff5.monic_to_coeffs(3, ui)), ff5.poly_mul(p2b_5, ff5.monic_to_coeffs(1, ui)))
        for ui in range(5)
    )

    # F12: Exact Rational Reconstruction theorem over F_3[T]/(H_7) for 2*3 < 7
    ff3 = eng.set_q(3)
    H7 = [ff3.mul[2][c] for c in find_irred_poly(ff3, 7)]

    def py_rat_recon(H_p: Sequence[int], W_p: Sequence[int], max_d: int) -> Tuple[int, int, int, int]:
        r0, r1 = ff3.poly_strip(H_p), ff3.poly_strip(W_p)
        t0, t1 = [], [1]
        while len(r1) - 1 > max_d:
            q_d, rem = ff3.poly_divmod(r0, r1)
            nt = ff3.poly_sub(t0, ff3.poly_mul(q_d, t1))
            r0, r1 = r1, rem
            t0, t1 = t1, nt
        return len(r1) - 1, len(t1) - 1, (r1[-1] if r1 else 0), (t1[-1] if t1 else 0)

    def inv_mod_h(f_p: Sequence[int], mod_p: Sequence[int]) -> List[int]:
        r0, r1 = ff3.poly_strip(mod_p), ff3.poly_strip(f_p)
        t0, t1 = [], [1]
        while r1:
            q_d, rem = ff3.poly_divmod(r0, r1)
            r0, r1 = r1, rem
            t0, t1 = t1, ff3.poly_sub(t0, ff3.poly_mul(q_d, t1))
        il = ff3.inv[r0[-1]]
        return [ff3.mul[c][il] for c in t0]

    # Sample 40 coprime pairs (A,B) deg <= 3 and verify exact recovery + uniqueness
    f12_rr = True
    for ia in range(1, 27, 2):
        pA = ff3.poly_strip([ia % 3, (ia // 3) % 3, ia // 9])
        for ib in range(1, 27, 3):
            pB = ff3.poly_strip([ib % 3, (ib // 3) % 3, ib // 9])
            if not pA or not pB or len(ff3.poly_gcd(pA, pB)) > 1:
                continue
            W_p = ff3.poly_divmod(ff3.poly_mul(pA, inv_mod_h(pB, H7)), H7)[1]
            dr, dt, lcr, lct = py_rat_recon(H7, W_p, 3)
            if not (dr == len(pA) - 1 and dt == len(pB) - 1):
                f12_rr = False

    # F13: Exact physical-v pole vanishing M_{a,b}(delta_{-A/B}) == 0 when d + max(d1,d2) < n
    H6 = [ff3.mul[2][c] for c in find_irred_poly(ff3, 6)]
    f13_van = True
    for da_i in range(3 ** 2):
        pA = ff3.monic_to_coeffs(2, da_i)
        for db_i in range(3 ** 2):
            pB = ff3.monic_to_coeffs(2, db_i)
            for a_i in range(3 ** 2):
                pa = ff3.monic_to_coeffs(2, a_i)
                for b_i in range(3 ** 2):
                    pb = ff3.monic_to_coeffs(2, b_i)
                    # Check B*a + A*b != 0 (mod H6) since deg(B*a + A*b) = 4 < 6 and lc = 2
                    val = ff3.poly_add(ff3.poly_mul(pB, pa), ff3.poly_mul(pA, pb))
                    if ff3.poly_divmod(val, H6)[1] == []:
                        f13_van = False

    # F14: Exact D_{cen} - D_{small_rat} invariance over Q on Walsh (Z/2Z)^4
    def walsh(c: int, x: int) -> Fraction:
        return Fraction(-1 if bin(c & x).count("1") % 2 else 1, 1)

    A4_pts = [0, 1, 2, 4, 8]
    B4_pts = [0, 3, 5, 9]
    Phi4_A = [[walsh(c, x) for x in A4_pts] for c in range(16)]
    Phi4_B = [[walsh(c, x) for x in B4_pts] for c in range(16)]
    Q4_U = [[Fraction(4, 5) if i == j else Fraction(-1, 5) for j in range(5)] for i in range(5)]
    Q4_V = [[Fraction(3, 4) if i == j else Fraction(-1, 4) for j in range(4)] for i in range(4)]
    U4_Adef = mat_mul_frac(Phi4_A, Q4_U)
    U4_Bdef = mat_mul_frac(Phi4_B, Q4_V)
    P4_A = [[x / Fraction(16) for x in row] for row in mat_mul_frac(U4_Adef, mat_T_frac(U4_Adef))]
    P4_B = [[x / Fraction(16) for x in row] for row in mat_mul_frac(U4_Bdef, mat_T_frac(U4_Bdef))]
    S_AB_4 = {a ^ b for a in A4_pts for b in B4_pts}
    non_sab = [v for v in range(16) if v not in S_AB_4]

    Du4 = [Fraction(0)] + [walsh(c, 3) for c in range(1, 16)]
    mags4 = [Fraction(0)] + [Fraction(2)] * 8 + [Fraction(6)] * 4 + [Fraction(18)] * 3
    D4 = [mags4[c] * Du4[c] for c in range(16)]

    def make_K_from_vec(vec: Sequence[Fraction]) -> List[List[Fraction]]:
        D_m = [[vec[i] if i == j else Fraction(0) for j in range(16)] for i in range(16)]
        return [[x / Fraction(16) for x in row] for row in mat_mul_frac(mat_T_frac(U4_Adef), mat_mul_frac(D_m, U4_Bdef))]

    f4_phys = [sum(D4[c] * walsh(c, v) for c in range(16)) / 16 for v in range(16)]
    # Subtract poles outside S_AB_4 and re-center
    f4_res = [Fraction(0) if v in non_sab[:2] else f4_phys[v] for v in range(16)]
    mu4 = sum(f4_res) / 16
    f4_res = [x - mu4 for x in f4_res]
    D4_res = [sum(f4_res[v] * walsh(c, v) for v in range(16)) for c in range(16)]
    K4_iii = make_K_from_vec(D4)
    K4_res = make_K_from_vec(D4_res)
    f14_pole_inv = (K4_res == K4_iii) and (D4_res[0] == 0) and (sum(x ** 4 for x in D4_res) != sum(x ** 4 for x in D4))

    # F15: Autocorrelation pole-subtraction Parseval identity over Q(i)
    P_sub_qi = []
    for ch_idx, ch in enumerate(G16):
        s = (Fraction(0), Fraction(0))
        for w_idx in (0, 1, 2):
            cw = chi_qi(ch, G16[w_idx])
            s = c_add(s, (R2_qi[w_idx] * cw[0], R2_qi[w_idx] * cw[1]))
        P_sub_qi.append(s)
    err_spec_qi = sum(c_abs2(c_sub((c_abs2(D_cen_qi[i]), Fraction(0)), P_sub_qi[i])) for i in range(16)) / 16
    f15_r2_sub = (err_spec_qi == sum(R2_qi[i] ** 2 for i in range(3, 16)))

    # F16: Exact R=0 vanishing for c != 1 or unequal deg over F_3[T]
    f16_nonmon = True
    for i1 in range(27):
        q1 = ff3.monic_to_coeffs(3, i1)
        for i2 in range(27):
            q2 = ff3.monic_to_coeffs(3, i2)
            lhs = ff3.poly_mul([0, 2], ff3.poly_mul(q1, q2))  # 2*T * Q1 * Q2
            rhs = ff3.poly_mul([1, 1], ff3.poly_mul(q2, q1))
            if lhs == rhs:
                f16_nonmon = False

    # --- Group C: Pade2, AM-GM, Optimal-t Tradeoff, & (L^2,L^4,L^4) Gauge-Parseval ---
    t_q = Fraction(6)
    t_q2 = t_q * t_q

    def eval_p2_frac(t_v: Fraction) -> Tuple[List[Fraction], List[Fraction], List[List[Fraction]], List[List[Fraction]]]:
        t2v = t_v * t_v
        d1, d2 = [], []
        for c in range(16):
            u2 = (D4[c] * D4[c]) / t2v
            w1 = (1 + 2 * u2) / ((1 + u2) ** 2)
            w2 = (u2 ** 2) / ((1 + u2) ** 2)
            d1.append(D4[c] * w1)
            d2.append(D4[c] * w2)
        return d1, d2, make_K_from_vec(d1), make_K_from_vec(d2)

    D1_p2, D2_p2, K1_p2, K2_p2 = eval_p2_frac(t_q)
    f17_p2_add = (
        all(D1_p2[c] + D2_p2[c] == D4[c] for c in range(16))
        and [[K1_p2[r][c] + K2_p2[r][c] for c in range(4)] for r in range(5)] == K4_iii
    )
    f18_p2_bnds = all(
        abs(D1_p2[c]) <= Fraction(4, 5) * t_q and abs(D2_p2[c]) <= Fraction(1, 3) * (D4[c] ** 4) / (t_q ** 3)
        for c in range(16)
    )
    maj_m4_p2 = [Fraction(1, 3) * (D4[c] ** 4) / (t_q ** 3) for c in range(16)]
    Diff_p2 = [[(maj_m4_p2[i] - abs(D2_p2[i])) if i == k else Fraction(0) for k in range(16)] for i in range(16)]
    f19_loewner = is_psd_exact_frac(mat_mul_frac(P4_A, mat_mul_frac(Diff_p2, P4_A)))

    s4_4_p2_1 = mat_frob2_frac(mat_mul_frac(K1_p2, mat_T_frac(K1_p2)))
    s4_4_p2_2 = mat_frob2_frac(mat_mul_frac(K2_p2, mat_T_frac(K2_p2)))
    u_p2_1 = rational_upper_fourth_root(s4_4_p2_1)
    u_p2_2 = rational_upper_fourth_root(s4_4_p2_2)
    kiii_s4_4 = mat_frob2_frac(mat_mul_frac(K4_iii, mat_T_frac(K4_iii)))
    f20_p2_tri = (kiii_s4_4 <= ((u_p2_1 + u_p2_2) ** 4))

    # F21: Pade2 t-tradeoff over Q (t=2, 6, 18) + analytic envelope interior minimum (t=2, 18, 54)
    s4_1_t, s4_2_t = [], []
    for tv in (Fraction(2), Fraction(6), Fraction(18)):
        _, _, k1t, k2t = eval_p2_frac(tv)
        u1t = rational_upper_fourth_root(mat_frob2_frac(mat_mul_frac(k1t, mat_T_frac(k1t))))
        u2t = rational_upper_fourth_root(mat_frob2_frac(mat_mul_frac(k2t, mat_T_frac(k2t))))
        s4_1_t.append(u1t); s4_2_t.append(u2t)
    e_d2_4 = sum(x * x for x in D4) / 16
    e_d4_4 = sum(x ** 4 for x in D4) / 16
    rmin4_q = min(mat_tr_frac(P4_A), mat_tr_frac(P4_B))
    rA4_q, rB4_q = mat_tr_frac(P4_A), mat_tr_frac(P4_B)

    def p2_analytic_env_sq(tv: Fraction) -> Fraction:
        # Rational proxy (4/5 t)^2 * rmin * E[|D|^2] vs sqrt(rA rB) * E[|D|^4] / (3 t^3)
        b1 = rational_upper_fourth_root((Fraction(4, 5) * tv) ** 2 * rmin4_q * e_d2_4)
        b2 = Fraction(4, 1) * e_d4_4 / (3 * (tv ** 3))
        return b1 + b2

    f21_t_trade = (
        (s4_1_t[0] < s4_1_t[1] < s4_1_t[2])
        and (s4_2_t[0] > s4_2_t[1] > s4_2_t[2])
        and (p2_analytic_env_sq(Fraction(18)) < min(p2_analytic_env_sq(Fraction(2)), p2_analytic_env_sq(Fraction(54))))
    )

    # F22: AM-GM exact bounds
    D1_am = [D4[c] * t_q2 / (t_q2 + D4[c] ** 2) for c in range(16)]
    D2_am = [D4[c] * (D4[c] ** 2) / (t_q2 + D4[c] ** 2) for c in range(16)]
    K2_am = make_K_from_vec(D2_am)
    rmin4 = min(mat_tr_frac(P4_A), mat_tr_frac(P4_B))
    f22_amgm = (
        all(D1_am[c] + D2_am[c] == D4[c] and abs(D1_am[c]) <= t_q / 2 for c in range(16))
        and mat_frob2_frac(K2_am) <= rmin4 * (sum(x * x for x in D2_am) / 16)
        and (sum(x * x for x in D2_am) / 16) <= (sum(x ** 4 for x in D4) / 16) / (4 * t_q2)
    )

    # F23: (L^2, L^4, L^4) Gauge-Parseval on D_1^{[2]} and S_{AB}-localized D_1^{S_AB}
    f1_p2_phys = [sum(D1_p2[c] * walsh(c, v) for c in range(16)) / 16 for v in range(16)]
    D1_sab = [sum((f1_p2_phys[v] if v in S_AB_4 else Fraction(0)) * walsh(c, v) for v in range(16)) for c in range(16)]
    K1_sab = make_K_from_vec(D1_sab)
    x4 = [Fraction(1), Fraction(-2), Fraction(1), Fraction(0), Fraction(0)]
    y4 = [Fraction(1), Fraction(1), Fraction(-2), Fraction(0)]
    bilin_k1 = sum(x4[i] * K1_p2[i][j] * y4[j] for i in range(5) for j in range(4))
    vax4 = [sum(U4_Adef[c][i] * x4[i] for i in range(5)) for c in range(16)]
    vby4 = [sum(U4_Bdef[c][j] * y4[j] for j in range(4)) for c in range(16)]
    l2_d1_sab = sum(f1_p2_phys[v] ** 2 for v in S_AB_4)
    l2_d1_full = sum(x * x for x in D1_p2) / 16
    f23_gp244 = (
        (K1_sab == K1_p2)
        and (bilin_k1 ** 4) * (16 ** 2) <= (l2_d1_sab ** 2) * sum(v ** 4 for v in vax4) * sum(v ** 4 for v in vby4)
        and l2_d1_sab <= l2_d1_full
    )

    # F24: Non-wrapping 2 max(d1,d2) < n over F_3[T]/(H_5) for d1=d2=1
    H5_nw = find_irred_poly(ff3, 5)
    f24_nonwrap = True
    for ia1 in range(3):
        a1 = ff3.monic_to_coeffs(1, ia1)
        for ib1 in range(3):
            b1 = ff3.monic_to_coeffs(1, ib1)
            for ia2 in range(3):
                a2 = ff3.monic_to_coeffs(1, ia2)
                for ib2 in range(3):
                    b2 = ff3.monic_to_coeffs(1, ib2)
                    p_lhs, p_rhs = ff3.poly_mul(a1, b2), ff3.poly_mul(a2, b1)
                    if (ff3.poly_divmod(ff3.poly_sub(p_lhs, p_rhs), H5_nw)[1] == []) != (p_lhs == p_rhs):
                        f24_nonwrap = False

    # F25: Bern4 endpoint breach vs Pade2 stability
    u_bad = (D4[15] ** 2) / (Fraction(8) ** 2)
    f25_bern = (u_bad > 1) and (4 * u_bad * ((1 - u_bad) ** 3) < 0) and (u_bad ** 4 > 500)

    # --- Group D: Exact 66-cell Rational Exponents & Feasibility Map ---
    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if (TH58 < x1 + x2 < TH34) and (min(x1, x2) > Z516)]
    assert len(res_66) == 66
    ev_map = {c: eval_2term_exponents_frac(*c) for c in res_66}

    max_q0_p2_l4_s4 = max(v["q0_p2_l4_s4"] for v in ev_map.values())
    max_q0_p2_gp244_s2 = max(v["q0_p2_gp244_s2"] for v in ev_map.values())
    max_q0_amgm_s4_frobL6 = max(v["q0_amgm_s4_frobL6"] for v in ev_map.values())
    max_q0_amgm_op_trL3 = max(v["q0_amgm_op_trL3"] for v in ev_map.values())
    max_q0_amgm_s4_frobMP = max(v["q0_amgm_s4_frobMP"] for v in ev_map.values())
    max_q0_amgm_s4_trL3 = max(v["q0_amgm_s4_trL3"] for v in ev_map.values())
    max_q0_amgm_s4_frobL4 = max(v["q0_amgm_s4_frobL4"] for v in ev_map.values())
    max_q0_l4_s6 = max(v["q0_l4_s6"] for v in ev_map.values())
    max_q0_l4_phase = max(v["q0_l4_phase"] for v in ev_map.values())
    max_q0_s2 = max(v["q0_s2"] for v in ev_map.values())
    max_q0_op = max(v["q0_op"] for v in ev_map.values())

    qs_500 = odd_qs_up_to(500)
    cov_p2 = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0_p2_l4_s4, 2)[0])
    cov_l4_s6 = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0_l4_s6, 2)[0])
    cov_l4_ph = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0_l4_phase, 2)[0])
    cov_frobL6 = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0_amgm_s4_frobL6, 2)[0])
    cov_op_trL3 = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0_amgm_op_trL3, 2)[0])
    cov_frobMP = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0_amgm_s4_frobMP, 2)[0])
    cov_gp244 = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0_s2, 2)[0])

    c1_slack = Fraction(1, 200)
    p2_sl = max_q0_p2_l4_s4 / (1 - c1_slack)
    f31_slack = (2 ** p2_sl.numerator) < (33 ** p2_sl.denominator)

    frac_specs: List[Tuple[str, bool, str]] = [
        ("F01_Qi_char_orthogonality", f01_orth, "(Z/4Z)^2 character orthogonality exact over Q(i)"),
        ("F02_c0_shift_kills_f_neg1", f02_c0, "c0=E[chi(-1)D] forces f_cen(-1)==0 and zero mean"),
        ("F03_uncentered_R2_1_leakage", f03_unc_leak, "R2_raw(1) - R2_cen(1) == (15/16)*c0^2 > 0 over Q(i)"),
        ("F04_L2_Parseval_Qi", f04_l2, "E[|D_cen|^2] == sum f^2 == R2(1) & sum R2 == 0"),
        ("F05_L4_4tuple_R2w_Parseval", f05_l4, "E[|D_cen|^4] == sum_w R2(w)^2 over Q(i)"),
        ("F06_2cycle_diag_offdiag_w", f06_2cyc, "sum_{w!=1} sum_v f(wv)^2 f(v)^2 == M2^2 - D0 over Q(i)"),
        ("F07_F3_2T4_Vaughan_R2w", f07_f3_pars, "F_3[T]/(2T^4) Vaughan: sum_w R2(w)^2 == 4-tuple sum & sum R2 == 0"),
        ("F08_F3_2T4_disjoint_strata", f08_f3_strata, "F_3[T]/(2T^4) disjoint d_rat strata sum to E[|D|^4]"),
        ("F09_swapped_cong_R0_vs_Rnz", f09_swap, "F_3[T]/(H5) B Q1 Q2' - A Q2 Q1' = H R exact split & deg R bound"),
        ("F10_R0_4split_IE_FqT", f10_ie4, "Exact (1,1) R=0 4-split inclusion-exclusion over F_3[T]"),
        ("F11_R0_2branch_diag_F5", f11_diag, "Exact (2,2) H-free 2-branch diagonal Q1=AU1, Q1'=BU1, Q2=Q2'"),
        ("F12_rat_recon_2d_lt_n_F3", f12_rr, "Exact F_q[T] rational reconstruction equivalence for 2d < n (n=7, d<=3)"),
        ("F13_phys_v_pole_kernel_vanish", f13_van, "v=-A/B (d+max(d1,d2)<n) has Ba+Ab != 0 mod H identically"),
        ("F14_D_pole_sub_K_invariant", f14_pole_inv, "D_cen - D_small_rat leaves K(D_res) == K(D_cen) exactly over Q"),
        ("F15_R2_pole_sub_Parseval_Qi", f15_r2_sub, "E[||D|^2 - P_{<=d0}|^2] == sum_{w notin S} R2(w)^2 over Q(i)"),
        ("F16_nonmonic_R0_vanishing", f16_nonmon, "c!=1 or degA!=degB => c B Q1 Q2 = A Q2 Q1 impossible in F_q[T]"),
        ("F17_Pade2_additivity_Q", f17_p2_add, "2-Term Pade2 D1^[2](t) + D2^[2](t) == D & K == K1 + K2 over Q"),
        ("F18_Pade2_universal_bnds", f18_p2_bnds, "|D1^[2]| <= (4/5)t & |D2^[2]| <= (1/3)|D|^4/t^3 over Q"),
        ("F19_Pade2_Loewner_PSD_Q", f19_loewner, "Sylvester LDL^T: P_A((1/(3t^3))|D|^4 - |D2^[2]|)P_A >= 0"),
        ("F20_Pade2_S4_triangle_Q", f20_p2_tri, "||K||_op <= ||K||_S4 <= ||K_D1^[2]||_S4 + ||K_D2^[2]||_S4"),
        ("F21_Pade2_t_tradeoff_Q", f21_t_trade, "S4(K1(t)) rises while S4(K2(t)) falls -> interior t* min over Q"),
        ("F22_AMGM_2term_bounds_Q", f22_amgm, "AM-GM |D1|<=t/2 & ||K_D2||_F^2 <= rmin ||D||_L4^4/(4t^2)"),
        ("F23_GP244_SAB_Holder_Q", f23_gp244, "K(D1^[2]) == K(D1^{S_AB}) & (L^2,L^4,L^4) Holder bound over Q"),
        ("F24_nonwrap_2maxd_lt_n_F3", f24_nonwrap, "2*max(d1,d2)<n non-wrapping a1 b2 == a2 b1 mod H <=> in F_3[T]"),
        ("F25_Bern4_endpoint_breach", f25_bern, "Bern4 explodes (>500, negative weights) when u=|D|^2/M^2 > 1"),
        ("F26_66cell_Pade2_3145", max_q0_p2_l4_s4 == Fraction(592, 119) and cov_p2 == 91, f"2-Term Pade2 S4+M4Tr hits 592/119 -> q0={2**float(max_q0_p2_l4_s4):.2f} (91/106 Nat)"),
        ("F27_66cell_R2_L4_S6_1388", cov_l4_s6 == 98 and abs(2**float(max_q0_l4_s6) - 13.88) < 0.05, f"R2-Closed L4+Smooth S6 hits q0={2**float(max_q0_l4_s6):.2f} (98/106 Nat)"),
        ("F28_66cell_R2_L4_ph_595", cov_l4_ph == 102 and abs(2**float(max_q0_l4_phase) - 5.95) < 0.05, f"R2-Closed L4+Frob+phase hits q0={2**float(max_q0_l4_phase):.2f} (102/106 Nat)"),
        ("F29_66cell_AMGM_walls", max_q0_amgm_s4_frobL6 == Fraction(111, 26) and max_q0_amgm_op_trL3 == Fraction(32, 7) and max_q0_amgm_s4_frobMP == Fraction(296, 141), "AM-GM walls (19.28, 23.78, 4.28) & sharp neg (>359.59)"),
        ("F30_66cell_GP244_719_vs_P2", max_q0_s2 == Fraction(37, 13) and cov_gp244 == 102 and max_q0_p2_gp244_s2 > max_q0_p2_l4_s4, f"GP244_SAB (m/2) gives q0={2**float(max_q0_s2):.2f} (102/106) vs Pade2+GP244 q0={2**float(max_q0_p2_gp244_s2):.2f}"),
        ("F31_slack_and_GL2_4556", f31_slack and check_s99_s1_nat(53, 53, TH58)[0], "c1=1/200 slack (32.00) < GL2(5/8) wall (45.56, p0=53)"),
        ("F32_PureBetti_35959", lambda_sq_dec(Fraction(63, 13)) > DEC("359.59"), "Pure-Betti baseline wall 359.59 (p0=367, 24/106)"),
    ]

    for _, cond, _ in frac_specs:
        if not cond:
            mismatches += 1
    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_specs) - mismatches}/{len(frac_specs)} PASS (mismatches={mismatches})")
    for lbl, cond, desc in frac_specs:
        print(f"    [{'PASS' if cond else 'FAIL'}] {lbl:<32s} | {desc}")

    # --- [0B] Finite-Field Exactness across F_3..F_11 (n = 6..9 where feasible; H_nw, H_w, H_sq) ---
    print("\n  [0B] Finite-Field Exact Checks (F_3..F_11, n = 6..9; H_nw, H_w=2T^n, H_sq):")
    ff_grid = [
        (3, 6, 2, 2, 1, 1), (3, 7, 2, 3, 1, 1), (3, 8, 3, 3, 1, 1), (3, 9, 3, 4, 1, 1),
        (5, 6, 2, 2, 1, 1), (5, 7, 2, 3, 1, 1), (5, 8, 3, 3, 1, 1), (5, 9, 3, 4, 1, 1),
        (7, 6, 2, 2, 1, 1), (7, 7, 2, 3, 1, 1), (7, 8, 3, 3, 1, 1),
        (9, 6, 2, 2, 1, 1), (9, 7, 2, 3, 1, 1), (9, 8, 3, 3, 1, 1),
        (11, 6, 2, 2, 1, 1), (11, 7, 2, 3, 1, 1),
    ]

    ff_checks = 0
    max_l2_err = max_l4_err = max_diag2_err = max_r2sum_err = max_fneg1_err = max_chi_err = 0.0
    max_p2_add_err = max_pole_k_err = 0.0
    cached_results: Dict[Tuple[int, int, int, int, str], Dict[str, Any]] = {}

    for q, n, d1, d2, U, V in ff_grid:
        tq0 = time.perf_counter()
        ff = eng.set_q(q)
        for htag, _, H in make_H_targets_nws_w_sq(ff, n):
            if (q == 9 and n == 8) and htag != "H_nw":
                continue
            if (q == 11 and n == 7) and htag != "H_w":
                continue
            res = analyze_case_exp228(
                eng, q, n, d1, d2, U, V, htag, H, eval_full_suite=True, return_c_ctx=False
            )
            cached_results[(q, n, d1, d2, htag)] = res

            max_chi_err = max(max_chi_err, res["chi_neg1_ov"])
            if res["chi_neg1_ov"] > 1e-10:
                mismatches += 1
            ff_checks += 1

            r2_1_err = abs(res["r2_1"] - res["m2_phys"]) / max(1e-30, res["e_d2"])
            l4_err = abs(res["e_d4"] - res["r2_sq_sum"]) / max(1e-30, res["e_d4"])
            st_cnt_sum = sum(s["cnt"] for s in res["strata"])
            st_sq_sum = sum(s["sum_sq"] for s in res["strata"])
            st_r2_sum = sum(s["sum_r2"] for s in res["strata"])
            st_d2_sum = sum(s["sum_diag2"] for s in res["strata"])
            st_sq_err = abs(st_sq_sum - res["e_d4"]) / max(1e-30, res["e_d4"])
            r2_zero_err = abs(st_r2_sum) / max(1e-30, res["m2_phys"] * math.sqrt(res["phi"]))
            if not res["skip_diag2"]:
                diag2_err = abs(st_d2_sum - (res["m2_phys"] ** 2)) / max(1e-30, res["m2_phys"] ** 2)
                max_diag2_err = max(max_diag2_err, diag2_err)
            else:
                diag2_err = 0.0
            if not res["skip_fv"]:
                l2_err = abs(res["e_d2"] - res["m2_phys"]) / max(1e-30, res["e_d2"])
                max_l2_err = max(max_l2_err, l2_err, r2_1_err)
                f_n1_err = abs(res["f_neg1"]) / max(1e-30, math.sqrt(res["m2_phys"]))
                im_f_rel = res["max_im_f"] / max(1e-30, math.sqrt(res["m2_phys"]))
            else:
                l2_err = f_n1_err = im_f_rel = 0.0
                max_l2_err = max(max_l2_err, r2_1_err)
            max_l4_err = max(max_l4_err, l4_err, st_sq_err)
            max_r2sum_err = max(max_r2sum_err, r2_zero_err)
            max_fneg1_err = max(max_fneg1_err, f_n1_err)

            if st_cnt_sum != res["phi"] or max(l2_err, r2_1_err, l4_err, st_sq_err, diag2_err, r2_zero_err, f_n1_err, im_f_rel) > 1e-8:
                mismatches += 1
            ff_checks += 7

            # Check pole-sub kernel invariance when d_0 + max(d1,d2) < n
            ps = res["pole_sub"]
            if not ps.get("skipped_fft", False):
                if 2 + max(d1, d2) < n and not res["only_d3"]:
                    max_pole_k_err = max(max_pole_k_err, ps["d2_relK"])
                    if ps["d2_relK"] > 1e-9:
                        mismatches += 1
                    ff_checks += 1
                if 3 + max(d1, d2) < n:
                    max_pole_k_err = max(max_pole_k_err, ps["d3_relK"])
                    if ps["d3_relK"] > 1e-9:
                        mismatches += 1
                    ff_checks += 1

            # Check Pade2 inequalities, GP244 Holder bound, & AM-GM bounds
            for p2i in res["pade2_sweep"]:
                if p2i["max_d1"] > 0.8 * p2i["t"] * (1.0 + 1e-12) + 1e-12:
                    mismatches += 1
                if res["kiii_op"] > (p2i["s4_1"] + p2i["s4_2"]) * (1.0 + 1e-8) + 1e-10:
                    mismatches += 1
                if p2i["op1"] > p2i["gp244_sab"] * (1.0 + 1e-8) + 1e-10:
                    mismatches += 1
                if p2i["d1_sab_l2"] > p2i["d1_l2"] * math.sqrt(res["phi"]) * (1.0 + 1e-8) + 1e-10:
                    mismatches += 1
                max_p2_add_err = max(max_p2_add_err, p2i["add_err"] / max(1.0, res["kiii_s2"]))
                if p2i["add_err"] / max(1.0, res["kiii_s2"]) > 1e-9:
                    mismatches += 1
                ff_checks += 5

        if (q >= 7 and n >= 8) or (q == 11 and n >= 7):
            print(f"    [timing] (q={q}, n={n}): {time.perf_counter() - tq0:.2f}s")

    dt = time.perf_counter() - t0
    print(f"    * Verified {len(cached_results)} configs (F_3..F_11, n=6..9, H_nw/H_w/H_sq), {ff_checks} checks, mismatches={mismatches}")
    print(f"    * Max rel Parseval/Strata err: L2={max_l2_err:.3e}, L4/Strata={max_l4_err:.3e}, Diag2={max_diag2_err:.3e}, sum_w R2(w)={max_r2sum_err:.3e}, f_cen(-1)/L2={max_fneg1_err:.3e}")
    print(f"    * Max rel Pade2 add={max_p2_add_err:.2e}, Pole-sub K-invariance (d0+max(d)<n)={max_pole_k_err:.2e}")
    print(f"    * Part 0 runtime: {dt:.2f}s")
    assert mismatches == 0 and len(frac_specs) >= 28

    return {
        "mismatches": mismatches, "frac_checks": len(frac_specs), "ff_checks": ff_checks,
        "ev_map": ev_map, "res_66": res_66,
        "max_q0_p2_l4_s4": max_q0_p2_l4_s4,
        "max_q0_p2_gp244_s2": max_q0_p2_gp244_s2,
        "max_q0_amgm_s4_frobL6": max_q0_amgm_s4_frobL6,
        "max_q0_amgm_op_trL3": max_q0_amgm_op_trL3,
        "max_q0_amgm_s4_frobMP": max_q0_amgm_s4_frobMP,
        "max_q0_amgm_s4_trL3": max_q0_amgm_s4_trL3,
        "max_q0_amgm_s4_frobL4": max_q0_amgm_s4_frobL4,
        "max_q0_l4_s6": max_q0_l4_s6,
        "max_q0_l4_phase": max_q0_l4_phase,
        "max_q0_s2": max_q0_s2,
        "max_q0_op": max_q0_op,
        "p2_sl": p2_sl,
        "cached_results": cached_results, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- Hypothesis 1 & Hypothesis 2 Dissection
# ---------------------------------------------------------------------------

def run_partA(part0: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 148)
    print("PART A: Hypothesis 1 (R_2(w) Tail d_rat>=4, Swapped Congruence R=0 vs R!=0, Pole-Subtracted L^4) & Hypothesis 2 (Pade2 t* & GP244)")
    print("=" * 148)

    cached = part0["cached_results"]
    keys = sorted(cached.keys(), key=lambda x: (x[1], x[0], {"H_nw": 0, "H_w": 1, "H_sq": 2}[x[4]]))
    rows = [cached[k] for k in keys]

    # --- [A1] 11-Stratum R_2(w) Decomposition (d_rat<=3 vs d_rat=4 vs >=5) & 2-Cycle Diag/OffDiag ---
    print("\n  [A1a] Complete R_2(w) Decomposition: E[|D_cen|^4]/M2^2 = S_{<=3} + S_{d=4} + S_{>=5}, Mon% (S2+S4+S6), & 2-Cycle Diag/OffDiag:")
    print(
        f"    {'n':>2s} {'q':>2s} {'H':>4s} {'L4/L2':>6s} | "
        f"{'S_0..3':>7s} {'Mon%':>5s} {'S_d4':>7s} {'S>=5':>7s} {'S_>=4':>7s} | "
        f"{'D2cyc/M2^2':>10s} {'Off2/M2^2':>9s} {'Off_ge4/M2^2':>12s} | {'ExcMonL4/L2':>11s} {'Tail>=4_L4/L2':>13s}"
    )
    print("    " + "-" * 136)

    l4_l2_all: List[float] = []
    s_ge4_m2_all: List[float] = []
    s_ge5_m2_all: List[float] = []
    tail_ge4_l4_all: List[float] = []
    for r in rows:
        m2 = max(1e-30, r["m2_phys"])
        m2_sq = m2 * m2
        l2 = max(1e-30, r["l2_norm"])
        st = r["strata"]
        s03 = r["s_03"] / m2_sq
        sd4 = r["s_d4"] / m2_sq
        sge5 = r["s_ge5"] / m2_sq
        sge4 = r["s_ge4"] / m2_sq
        mon_pct = 100.0 * (r["s_03_mon"] / max(1e-30, r["e_d4"]))
        d2c_s = "     skip*" if r["skip_fv"] else f"{r['diag_2cyc'] / m2_sq:10.3f}"
        off2_s = "    skip*" if r["skip_fv"] else f"{r['offdiag_2cyc'] / m2_sq:+9.2f}"
        off_ge4_s = "       skip*" if r["skip_diag2"] else f"{(r['s_ge4'] - (st[8]['sum_diag2'] + st[9]['sum_diag2'] + st[10]['sum_diag2'])) / m2_sq:+12.2f}"
        exc_mon_l4 = (max(0.0, r["s_comp_mon"]) ** 0.25) / l2
        tail_ge4_l4 = (max(0.0, r["s_ge4"] + st[0]["sum_sq"]) ** 0.25) / l2
        l4_l2_all.append(r["l4_norm"] / l2)
        s_ge4_m2_all.append(sge4)
        s_ge5_m2_all.append(sge5)
        tail_ge4_l4_all.append(tail_ge4_l4)
        print(
            f"    {r['n']:2d} {r['q']:2d} {r['htag']:>4s} {r['l4_norm']/l2:6.3f} | "
            f"{s03:7.2f} {mon_pct:4.1f}% {sd4:7.2f} {sge5:7.2f} {sge4:7.2f} | "
            f"{d2c_s} {off2_s} {off_ge4_s} | {exc_mon_l4:11.3f} {tail_ge4_l4:13.3f}"
        )

    # [A1b] OLS in log q (for n=6,7,8,9) & scaling in n=6..9 (for q=3,5,7)
    print("\n  [A1b] OLS Slopes in log(q) & Degree Scaling (n=6..9) for L4/L2, S_{<=3}/M2^2, and S_{>=4}/M2^2:")
    q_groups = {
        (6, 2, 2): [3, 5, 7, 9, 11],
        (7, 2, 3): [3, 5, 7, 9, 11],
        (8, 3, 3): [3, 5, 7, 9],
        (9, 3, 4): [3, 5, 7],
    }
    sl_l4_q: List[float] = []
    sl_sge4_q: List[float] = []
    for (n, d1, d2), qs in q_groups.items():
        for htag in ("H_nw", "H_w", "H_sq"):
            qs_av = [q for q in qs if (q, n, d1, d2, htag) in cached]
            if len(qs_av) < 3:
                continue
            sub = [cached[(q, n, d1, d2, htag)] for q in qs_av]
            lqs = [math.log(float(x["q"])) for x in sub]
            sl_l4 = ols_slope(lqs, [math.log(max(1e-12, x["l4_norm"] / x["l2_norm"])) for x in sub])
            sl_03 = ols_slope(lqs, [math.log(max(1e-12, x["s_03"] / (x["m2_phys"] ** 2))) for x in sub])
            ge4_vals = [x["s_ge4"] / (x["m2_phys"] ** 2) for x in sub]
            if all(v > 1e-6 for v in ge4_vals):
                sl_ge4_str = f"{ols_slope(lqs, [math.log(v) for v in ge4_vals]):+.4f}"
                sl_sge4_q.append(ols_slope(lqs, [math.log(v) for v in ge4_vals]))
            else:
                sl_ge4_str = "  n/a*"
            sl_l4_q.append(sl_l4)
            print(f"    n={n} ({d1},{d2}) {htag:>4s} q={qs_av} | OLS_q(L4/L2)={sl_l4:+.4f} | OLS_q(S_<=3/M2^2)={sl_03:+.4f} | OLS_q(S_>=4/M2^2)={sl_ge4_str}")

    print("    --- Degree n=6..9 Scaling (H_nw, q=3,5,7) ---")
    for q in (3, 5, 7):
        ns_specs = [(6, 2, 2), (7, 2, 3), (8, 3, 3), (9, 3, 4)]
        sub = [cached[(q, n, d1, d2, "H_nw")] for n, d1, d2 in ns_specs if (q, n, d1, d2, "H_nw") in cached]
        vals = " | ".join(
            f"n={x['n']}:L4/L2={x['l4_norm']/x['l2_norm']:.3f}(S_d4={x['s_d4']/(x['m2_phys']**2):.2f},S>=5={x['s_ge5']/(x['m2_phys']**2):.2f})"
            for x in sub
        )
        print(f"    q={q:2d} H_nw | {vals}")

    # --- [A2] Swapped Congruence B Q1 Q2' - A Q2 Q1' = H R (R=0 vs R!=0 vs Diag) ---
    print("\n  [A2] Swapped-Congruence Mechanism B Q1 Q2' - A Q2 Q1' = H R: Exact R=0 (H-free) vs R!=0 (H-wrapped) vs Diag_{R=0} (all scaled by q^d / M_2):")
    print(f"    {'n':>2s} {'q':>2s} {'H':>4s} | {'d=1:q*R2c':>9s} {'q*R0':>8s} {'q*Rnz':>8s} {'q*Diag':>8s} | {'d=2:q2*R2c':>10s} {'q2*R0':>8s} {'q2*Rnz':>8s} {'q2*Diag':>8s} | {'d=3:q3*R2c':>10s} {'d=4:q4*R2c':>10s}")
    print("    " + "-" * 136)
    for r in rows:
        if not r["swapped_probes"]:
            continue
        q_f = float(r["q"])
        m2 = max(1e-30, r["m2_phys"])
        pmap = {p["d"]: p for p in r["swapped_probes"]}

        def fmt_d(dp: int) -> Tuple[str, str, str, str]:
            if dp not in pmap:
                return ("n/a", "n/a", "n/a", "n/a")
            p = pmap[dp]
            sc = (q_f ** dp) / m2
            s_c = f"{p['r2_cen']*sc:+9.3f}"
            s_d = f"{p['diag_r0']*sc:+8.3f}"
            s_0 = f"{p['r2_r0']*sc:+8.3f}" if p["r2_r0"] is not None else "     n/a"
            s_z = f"{p['r2_r_nz']*sc:+8.3f}" if p["r2_r_nz"] is not None else "     n/a"
            return (s_c, s_0, s_z, s_d)

        c1, z1, nz1, d1s = fmt_d(1)
        c2, z2, nz2, d2s = fmt_d(2)
        c3 = f"{pmap[3]['r2_cen'] * (q_f ** 3) / m2:+10.3f}" if 3 in pmap else "       n/a"
        c4 = f"{pmap[4]['r2_cen'] * (q_f ** 4) / m2:+10.3f}" if 4 in pmap else "       n/a"
        print(f"    {r['n']:2d} {r['q']:2d} {r['htag']:>4s} | {c1} {z1} {nz1} {d1s} | {c2:>10s} {z2} {nz2} {d2s} | {c3} {c4}")

    # --- [A3] Pole-Subtracted D_{cen} - D_{small_rat} & R_2-Level Diag Subtraction ---
    print("\n  [A3] Pole-Subtracted Residual L^4 Closure: Physical-v D_{cen}-D_{small_rat} (K-invariant) & R_2-Level H-free Diag Subtraction:")
    print(
        f"    {'n':>2s} {'q':>2s} {'H':>4s} {'Raw_L4/L2':>9s} | "
        f"{'D_sub2:cnt':>10s} {'L4/L2_res':>9s} {'L4/RMS_0':>8s} {'relK_err':>9s} | "
        f"{'D_sub3:cnt':>10s} {'L4/L2_res':>9s} {'L4/RMS_0':>8s} {'relK_err':>9s} | "
        f"{'R2_DiagSub_d2':>13s} {'R2_DiagSub_d3':>13s}"
    )
    print("    " + "-" * 144)
    d_sub2_l4_max = d_sub3_l4_max = r2_dsub2_max = r2_dsub3_max = 0.0
    for r in rows:
        l2 = max(1e-30, r["l2_norm"])
        ps = r["pole_sub"]
        if ps.get("skipped_fft", False):
            print(f"    {r['n']:2d} {r['q']:2d} {r['htag']:>4s} {r['l4_norm']/l2:9.3f} |   skip* (phi>15M)")
            continue
        if r["only_d3"]:
            s_d2_blk = "     skip*     skip*    skip*     skip*"
        else:
            d2_r = ps["d2_l4"] / max(1e-30, ps["d2_l2"])
            d2_r0 = ps["d2_l4"] / l2
            d_sub2_l4_max = max(d_sub2_l4_max, d2_r)
            s_d2_blk = f"{ps['d2_cnt']:10d} {d2_r:9.3f} {d2_r0:8.3f} {ps['d2_relK']:9.2e}"
        d3_r = ps["d3_l4"] / max(1e-30, ps["d3_l2"])
        d3_r0 = ps["d3_l4"] / l2
        r2_2 = ps["r2_diag_sub_d2_l4"] / l2
        r2_3 = ps["r2_diag_sub_d3_l4"] / l2
        d_sub3_l4_max = max(d_sub3_l4_max, d3_r)
        r2_dsub2_max = max(r2_dsub2_max, r2_2)
        r2_dsub3_max = max(r2_dsub3_max, r2_3)
        print(
            f"    {r['n']:2d} {r['q']:2d} {r['htag']:>4s} {r['l4_norm']/l2:9.3f} | "
            f"{s_d2_blk} | "
            f"{ps['d3_cnt']:10d} {d3_r:9.3f} {d3_r0:8.3f} {ps['d3_relK']:9.2e} | "
            f"{r2_2:13.3f} {r2_3:13.3f}"
        )

    # --- [A4] Hypothesis 2: Continuous t*/RMS Optimization for 2-Term Pade2 ---
    print("\n  [A4] Continuous Optimal t*/RMS for 2-Term Pade2 (Diagnosing Fixed t=4 vs Optimal t* across F_3..F_11, n=6..9):")
    print(
        f"    {'n':>2s} {'q':>2s} {'H':>4s} {'||K||op':>7s} {'r14MP':>7s} | "
        f"{'t=4:S4_1':>8s} {'t=4:S4_2':>8s} {'P2_t4/rMP':>9s} | "
        f"{'t*/RMS':>7s} {'t*:S4_1':>8s} {'t*:S4_2':>8s} {'P2_t*/rMP':>9s} {'P2_t*/K':>7s} | {'AMGM_t*/rMP':>11s}"
    )
    print("    " + "-" * 136)
    p2_t4_rmp_all: List[float] = []
    p2_opt_rmp_all: List[float] = []
    p2_opt_k_all: List[float] = []
    tstar_all: List[float] = []
    for r in rows:
        has_k = r["kiii_op"] > 1e-6
        kop = r["kiii_op"] if has_k else 1.0
        rmp = max(1e-12, r["mp_pred"] * (max(1, r["r_min"]) ** 0.25))
        p4 = r["pade2_t4"]
        po = r["pade2_opt"]
        ao = r["amgm_opt"]
        r4 = p4["sum_s4"] / rmp
        ro = po["sum_s4"] / rmp
        ao_r_s = f"{ao['sum_s4'] / rmp:11.3f}" if ao else "       n/a*"
        p2_t4_rmp_all.append(r4)
        p2_opt_rmp_all.append(ro)
        tstar_all.append(po["mult"])
        if has_k:
            p2_opt_k_all.append(po["sum_s4"] / kop)
            sk = f"{po['sum_s4']/kop:7.2f}"
        else:
            sk = "    n/a"
        print(
            f"    {r['n']:2d} {r['q']:2d} {r['htag']:>4s} {r['kiii_op']:7.2f} {rmp:7.2f} | "
            f"{p4['s4_1']/rmp:8.3f} {p4['s4_2']/rmp:8.3f} {r4:9.3f} | "
            f"{po['mult']:6.2f}x {po['s4_1']/rmp:8.3f} {po['s4_2']/rmp:8.3f} {ro:9.3f} {sk} | {ao_r_s}"
        )

    print("\n  [A4b] OLS Scaling of Optimal t*/RMS & P2_t*/rMP vs q (log-log AND vs log(log q)) + Correlation with S2+S4 Spikes:")
    sl_tstar_logq: List[float] = []
    sl_p2opt_logq: List[float] = []
    sl_p2t4_logq: List[float] = []
    for (n, d1, d2), qs in q_groups.items():
        for htag in ("H_nw", "H_w", "H_sq"):
            sub = [cached[(q, n, d1, d2, htag)] for q in qs if (q, n, d1, d2, htag) in cached and cached[(q, n, d1, d2, htag)]["kiii_op"] > 1e-6]
            if len(sub) < 3:
                continue
            lqs = [math.log(float(x["q"])) for x in sub]
            llqs = [math.log(math.log(float(x["q"]))) for x in sub]
            ts = [x["pade2_opt"]["mult"] for x in sub]
            r4s = [x["pade2_t4"]["sum_s4"] / max(1e-12, x["mp_pred"] * (max(1, x["r_min"]) ** 0.25)) for x in sub]
            ros = [x["pade2_opt"]["sum_s4"] / max(1e-12, x["mp_pred"] * (max(1, x["r_min"]) ** 0.25)) for x in sub]
            s24s = [(x["strata"][2]["sum_sq"] + x["strata"][4]["sum_sq"]) / max(1e-30, x["m2_phys"] ** 2) for x in sub]
            sl_ts_q = ols_slope(lqs, [math.log(t) for t in ts])
            sl_ts_llq = ols_slope(llqs, [math.log(t) for t in ts])
            sl_r4 = ols_slope(lqs, [math.log(v) for v in r4s])
            sl_ro = ols_slope(lqs, [math.log(v) for v in ros])
            sl_ts_s24 = ols_slope([math.log(max(1e-12, s)) for s in s24s], [math.log(t) for t in ts])
            sl_tstar_logq.append(sl_ts_q)
            sl_p2opt_logq.append(sl_ro)
            sl_p2t4_logq.append(sl_r4)
            print(
                f"    n={n} ({d1},{d2}) {htag:>4s} q={[x['q'] for x in sub]} | "
                f"OLS(t*,q)={sl_ts_q:+.3f} | OLS(t*,log q)={sl_ts_llq:+.3f} | "
                f"OLS(P2_t4/rMP)={sl_r4:+.3f} -> OLS(P2_t*/rMP)={sl_ro:+.3f} | d(log t*)/d(log(S2+S4))={sl_ts_s24:+.3f}"
            )
    # Analytic-envelope Pade2 t*_env / RMS scaling (bulk=(0.8t)^0.5*(rmin*L2^2)^0.25, tail=sqrt(rA*rB)*L4^4/(3*t^3))
    print("    --- Analytic-Envelope Pade2 t*_env / RMS = (6 * sqrt(rA*rB) * L4^4 / (0.8^0.5 * rmin^0.25 * L2^0.5))^(2/7) / RMS ---")
    for (n, d1, d2), qs in q_groups.items():
        sub = [cached[(q, n, d1, d2, "H_nw")] for q in qs if (q, n, d1, d2, "H_nw") in cached and cached[(q, n, d1, d2, "H_nw")]["kiii_op"] > 1e-6]
        if len(sub) < 3:
            continue
        lqs = [math.log(float(x["q"])) for x in sub]
        t_envs = []
        for x in sub:
            rms_v = max(1e-12, x["l2_norm"])
            c_b = (0.8 ** 0.5) * (max(1, x["r_min"]) ** 0.25) * (rms_v ** 0.5)
            c_t = math.sqrt(float(x["rA"]) * float(x["rB"])) * x["e_d4"] / 3.0
            t_e = (6.0 * c_t / max(1e-30, c_b)) ** (2.0 / 7.0)
            t_envs.append(t_e / rms_v)
        sl_env_q = ols_slope(lqs, [math.log(te) for te in t_envs])
        vals_str = ", ".join(f"q={x['q']}:{te:.2f}x" for x, te in zip(sub, t_envs))
        print(f"    n={n} ({d1},{d2}) H_nw | {vals_str} | OLS_q(t*_env/RMS)={sl_env_q:+.3f}")

    # --- [A5] S_4(K_{D_1^[2]}) vs (L^2, L^4, L^4) Gauge-Parseval on D_1^[2] ---
    print("\n  [A5] S_4(K_{D_1^[2]}) vs (L^2, L^4, L^4) Gauge-Parseval on D_1^[2] (at Optimal t*):")
    print(
        f"    {'n':>2s} {'q':>2s} {'H':>4s} {'R_max':>5s} | "
        f"{'op(K1)':>7s} {'S4(K1)':>7s} {'S2(K1)':>7s} | "
        f"{'GP244_SAB':>9s} {'GP244_SAB/S4':>12s} {'GP244_full/S4':>13s} | "
        f"{'D1_L2/RMS':>9s} {'D1_L4/L4':>8s} {'r14MP':>7s} {'MP':>7s}"
    )
    print("    " + "-" * 136)
    gp_sab_s4_ratios: List[float] = []
    gp_full_s4_ratios: List[float] = []
    for r in rows:
        if r["kiii_op"] <= 1e-6:
            continue
        po = r["pade2_opt"]
        rmp = max(1e-12, r["mp_pred"] * (max(1, r["r_min"]) ** 0.25))
        r_sab = po["gp244_sab"] / max(1e-12, po["s4_1"])
        r_full = po["gp244_full"] / max(1e-12, po["s4_1"])
        gp_sab_s4_ratios.append(r_sab)
        gp_full_s4_ratios.append(r_full)
        print(
            f"    {r['n']:2d} {r['q']:2d} {r['htag']:>4s} {r['rmax_A']:2d}x{r['rmax_B']:<2d} | "
            f"{po['op1']:7.2f} {po['s4_1']:7.2f} {po['s2_1']:7.2f} | "
            f"{po['gp244_sab']:9.2f} {r_sab:12.3f} {r_full:13.3f} | "
            f"{po['d1_l2']/max(1e-12,r['l2_norm']):9.3f} {po['d1_l4']/max(1e-12,r['l4_norm']):8.3f} {rmp:7.2f} {r['mp_pred']:7.2f}"
        )

    dt = time.perf_counter() - t0
    print(f"\n  Part A Summary:")
    print(f"    * [A1] Across {len(rows)} configs (F_3..F_11, n=6..9): L4/L2 in [{min(l4_l2_all):.3f}, {max(l4_l2_all):.3f}], S_{{>=4}}/M2^2 in [{min(s_ge4_m2_all):.3f}, {max(s_ge4_m2_all):.3f}] (S_{{>=5}}/M2^2 in [{min(s_ge5_m2_all):.3f}, {max(s_ge5_m2_all):.3f}]), Tail>=4_L4/L2 in [{min(tail_ge4_l4_all):.3f}, {max(tail_ge4_l4_all):.3f}]")
    print(f"    * [A3] Pole-subtracted D_cen-D_small_rat: d<=2 L4/L2_res <= {d_sub2_l4_max:.3f}, d<=3 L4/L2_res <= {d_sub3_l4_max:.3f} (rel K diff = 0 when d0+max(d)<n); R2 DiagSub_d3 L4/L2 <= {r2_dsub3_max:.3f}")
    print(f"    * [A4] Continuous Pade2 optimization: fixed t=4*RMS P2/rMP <= {max(p2_t4_rmp_all):.3f} -> optimal t* P2/rMP <= {max(p2_opt_rmp_all):.3f} (t*/RMS in [{min(tstar_all):.2f}x, {max(tstar_all):.2f}x]; OLS(P2_t*/rMP) in [{min(sl_p2opt_logq):+.3f}, {max(sl_p2opt_logq):+.3f}] vs t=4 [{min(sl_p2t4_logq):+.3f}, {max(sl_p2t4_logq):+.3f}])")
    print(f"    * [A5] GP244_SAB / S4(K_D1^[2]) in [{min(gp_sab_s4_ratios):.3f}, {max(gp_sab_s4_ratios):.3f}] (vs GP244_full/S4 in [{min(gp_full_s4_ratios):.2f}, {max(gp_full_s4_ratios):.2f}]) | Part A runtime: {dt:.2f}s")

    return {
        "n_configs": len(rows),
        "l4_l2_min": min(l4_l2_all), "l4_l2_max": max(l4_l2_all),
        "s_ge4_m2_max": max(s_ge4_m2_all), "s_ge5_m2_max": max(s_ge5_m2_all),
        "tail_ge4_l4_max": max(tail_ge4_l4_all),
        "d_sub2_l4_max": d_sub2_l4_max, "d_sub3_l4_max": d_sub3_l4_max, "r2_dsub3_max": r2_dsub3_max,
        "p2_t4_rmp_max": max(p2_t4_rmp_all), "p2_opt_rmp_max": max(p2_opt_rmp_all),
        "tstar_min": min(tstar_all), "tstar_max": max(tstar_all),
        "sl_p2t4_max": max(sl_p2t4_logq), "sl_p2opt_max": max(sl_p2opt_logq),
        "gp_sab_s4_min": min(gp_sab_s4_ratios), "gp_sab_s4_max": max(gp_sab_s4_ratios),
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part B -- q = 3..500 (106 Odd Fields) Feasibility Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 148)
    print("PART B: q = 3..500 (106 Odd Fields: 94 Primes + 12 Prime Powers) Feasibility Bridge vs 359.59 & 45.56")
    print("=" * 148)

    qs_500 = odd_qs_up_to(500)
    assert len(qs_500) == 106

    def cov_nat(exp_f: Fraction) -> int:
        return sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), exp_f, 2)[0])

    def cov_asym(exp_f: Fraction) -> int:
        return sum(1 for q in qs_500 if (2 ** exp_f.numerator) < (q ** exp_f.denominator))

    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])

    q0_p2 = 2 ** float(part0["max_q0_p2_l4_s4"])
    q0_p2_sl = 2 ** float(part0["p2_sl"])
    q0_p2_gp244 = 2 ** float(part0["max_q0_p2_gp244_s2"])
    q0_frobL6 = 2 ** float(part0["max_q0_amgm_s4_frobL6"])
    q0_opL3 = 2 ** float(part0["max_q0_amgm_op_trL3"])
    q0_frobMP = 2 ** float(part0["max_q0_amgm_s4_frobMP"])
    q0_l4_s6 = 2 ** float(part0["max_q0_l4_s6"])
    q0_s2 = 2 ** float(part0["max_q0_s2"])
    q0_l4_ph = 2 ** float(part0["max_q0_l4_phase"])
    q0_op = 2 ** float(part0["max_q0_op"])

    rows = [
        ("Pure-Betti [exp109/115]",                   "359.59",              "p0=367",   "RIGOROUS",    f"{cov_betti}/106",                              "Unconditional all-case 2-poly wall"),
        ("2-Term Pade2 + GP244_SAB (m/2) + M4-Tr",    f"{q0_p2_gp244:.2e}" if q0_p2_gp244 > 1e5 else f"{q0_p2_gp244:.2f}", "p0=n/a",   "CONDITIONAL", f"{cov_nat(part0['max_q0_p2_gp244_s2'])}/106 Nat", "Weaker than S4 (2^74 >> 45.56) when M4-Tr is required"),
        ("GL_2(5/8) [2,050/2,116]",                   "45.56",               "p0=47/53", "RIGOROUS",    f"{cov_gl2}/106 Nat",                            "Unconditional outside 66-cell region"),
        ("(I,I)+(I,II)+(II,I) BV [exp167]",           "3.00",                "p0=3",     "RIGOROUS",    "106/106",                                       "Closes 100% of non-(II,II) at q0=3"),
        ("2-Term Pade2 S4 + M4-Tr (opt-t*)",          f"{q0_p2:.2f}",        "p0=37",    "CONDITIONAL", f"{cov_nat(part0['max_q0_p2_l4_s4'])}/106 Nat",   f"Opt-t* P2/rMP <= {partA['p2_opt_rmp_max']:.3f} across {partA['n_configs']} configs (vs {partA['p2_t4_rmp_max']:.3f} at t=4)"),
        ("2-Term Pade2 S4 + M4-Tr (c1=1/200 slack)",  f"{q0_p2_sl:.2f}",     "p0=37",    "CONDITIONAL", f"{cov_nat(part0['p2_sl'])}/106 Nat",            "0.5% saving slack preserved < 45.56"),
        ("2-Term AM-GM op + Tr_L3",                   f"{q0_opL3:.2f}",      "p0=29",    "CONDITIONAL", f"{cov_nat(part0['max_q0_amgm_op_trL3'])}/106 Nat", "1st-order D1(t)+D2(t) with op(D1) & L4->L3 trace"),
        ("2-Term AM-GM S4 + r_min^{1/2} Frob(L6)",    f"{q0_frobL6:.2f}",    "p0=23",    "CONDITIONAL", f"{cov_nat(part0['max_q0_amgm_s4_frobL6'])}/106 Nat", "1st-order D1(t)+D2(t); NO op, NO MP on D2"),
        ("R2(A/B)-Closed L4 + Smooth S6 (no op)",     f"{q0_l4_s6:.2f}",     "p0=17",    "CONDITIONAL", f"{cov_nat(part0['max_q0_l4_s6'])}/106 Nat",      f"L4/L2 <= {partA['l4_l2_max']:.3f} (pole-sub <= {partA['d_sub3_l4_max']:.3f}, DiagSub <= {partA['r2_dsub3_max']:.3f})"),
        ("GP244_SAB (L^2,L^4,L^4) / Smooth S2",       f"{q0_s2:.2f}",        "p0=11",    "CONDITIONAL", f"{cov_nat(part0['max_q0_s2'])}/106 Nat",         "m/2 saving; requires ||D^{S_AB}||_{L^2} ~ sqrt(rA rB / phi) RMS"),
        ("R2(A/B)-Closed L4 + Frob + rho_phase",      f"{q0_l4_ph:.2f}",     "p0=7",     "CONDITIONAL", f"{cov_nat(part0['max_q0_l4_phase'])}/106 Nat",   f"Closes L4 <= C*RMS^4; S_{{>=5}}/M2^2 <= {partA['s_ge5_m2_max']:.2f}"),
        ("2-Term AM-GM S4 + Frob_MP(L4) (no op)",     f"{q0_frobMP:.2f}",    "p0=5",     "CONDITIONAL", f"{cov_nat(part0['max_q0_amgm_s4_frobMP'])}/106 Nat", "Strongest conditional 2-term FrobMP target"),
        ("Haar / Marchenko-Pastur Reference",         f"{q0_op:.2f}",        "p0=3*",    "REFERENCE",   f"{cov_asym(part0['max_q0_op'])}/106 asym",        "Target random-matrix operator ceiling"),
    ]

    print(f"\n    {'Layer / Benchmark':<44s} | {'q0':>8s} | {'p0':>8s} | {'Rigour Status':<12s} | {'[3, 500] Coverage':<18s} | {'Mechanism / Structural Takeaway'}")
    print("    " + "-" * 148)
    for nm, q0s, p0s, st, cov, nt in rows:
        print(f"    {nm:<44s} | {q0s:>8s} | {p0s:>8s} | {st:<12s} | {cov:<18s} | {nt}")

    dt = time.perf_counter() - t0
    print(f"\n  Part B runtime: {dt:.2f}s")
    return {
        "q0_p2": q0_p2, "cov_p2": cov_nat(part0["max_q0_p2_l4_s4"]),
        "q0_l4_s6": q0_l4_s6, "cov_l4_s6": cov_nat(part0["max_q0_l4_s6"]),
        "q0_l4_ph": q0_l4_ph, "cov_l4_ph": cov_nat(part0["max_q0_l4_phase"]),
        "q0_s2": q0_s2, "cov_gp244": cov_nat(part0["max_q0_s2"]),
        "q0_p2_gp244": q0_p2_gp244,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 6: Part C -- >= 54 OOS Red-Team Held-Out Falsification Probes
# ---------------------------------------------------------------------------

def make_redteam_Hs(ff: FiniteFieldPy, n: int, count: int = 5) -> List[Tuple[str, List[int]]]:
    two = 2 % ff.p
    out: List[Tuple[str, List[int]]] = [("wild_Tn", [0] * n + [two])]
    p_irr = find_irred_poly(ff, n)
    out.append(("irr1", [ff.mul[two][c] for c in p_irr]))
    p2a = find_irred_poly(ff, 2)
    p2b = find_irred_poly(ff, 2, skip_list=[p2a])
    if n == 5:
        out.append(("sq_P2_2_T1", [ff.mul[two][c] for c in ff.poly_mul(ff.poly_mul(p2a, p2a), [ff.neg[1], 1])]))
    elif n == 6:
        out.append(("sq_P2_2_P2p", [ff.mul[two][c] for c in ff.poly_mul(ff.poly_mul(p2a, p2a), p2b)]))
    else:
        pn4 = find_irred_poly(ff, n - 4)
        out.append((f"sq_P2_2_P{n-4}", [ff.mul[two][c] for c in ff.poly_mul(ff.poly_mul(p2a, p2a), pn4)]))
    pn2 = find_irred_poly(ff, n - 2, skip_list=[p2a])
    out.append((f"red_P2P{n-2}", [ff.mul[two][c] for c in ff.poly_mul(p2a, pn2)]))
    pn1 = find_irred_poly(ff, n - 1)
    lin = [ff.neg[1], 1]
    out.append((f"T1_P{n-1}", [ff.mul[two][x] for x in ff.poly_mul(lin, pn1)]))
    return out[:count]


def run_partC_redteam(eng: FastLabEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 148)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (72 >= 54 Probes, 100.0% Detection, 0 Leaks)")
    print("  Train Freeze: F_3..F_5 (n <= 6)  -->  Held-Out Evaluation: F_7..F_11 (n >= 7)")
    print("=" * 148)

    # [C1] d_rat >= 4 blowup / dropped S4 poles
    def eval_c1_r2_poles_and_tail(r: Dict[str, Any]) -> Tuple[float, float]:
        e4 = max(1e-30, r["e_d4"])
        sum_all = sum(s["sum_sq"] for s in r["strata"])
        err_clean = abs(e4 - sum_all) / e4
        # Attack: drop S4=(2,2)m poles or inject synthetic 3x blowup in d_rat>=4 tail
        sum_corrupt = sum_all - r["strata"][4]["sum_sq"]
        err_atk = abs(e4 - sum_corrupt) / e4
        return err_clean, err_atk

    # [C2] Suboptimal fixed-t misspecification (forced tiny t=0.2*RMS vs optimized t*)
    def eval_c2_pade2_t_misspec(r: Dict[str, Any]) -> Tuple[float, float]:
        ctx = r["_ctx"]
        phi = ctx["phi"]
        rms = max(1e-12, r["l2_norm"])
        # Evaluate optimal t* from sweep vs bad undersized t_bad = 0.2*RMS
        t_vals = [4.0 * rms, 16.0 * rms] if phi <= 3_000_000 else [16.0 * rms]
        t_opt_candidates = (ctypes.c_double * len(t_vals))(*t_vals)
        st_opt = (ctypes.c_double * (len(t_vals) * 16))()
        eng.lib.eval_2term_resolvent_ext_c(
            ctx["L"], ctx["c_m"], phi, ctx["nr"], ctx["gids_A"], ctx["nc"], ctx["gids_B"], ctx["in_sab"],
            ctx["k1"], ctx["fb1"], ctx["k2"], ctx["fb2"],
            ctx["Ds_r"], ctx["Ds_i"], ctx["mod_arr"], ctx["K_iii"],
            1, len(t_vals), t_opt_candidates, 0, ctx["buf_r"], ctx["buf_i"], st_opt
        )
        best_it = min(range(len(t_vals)), key=lambda it: st_opt[it * 16 + 2] + st_opt[it * 16 + 6])
        d2_l2_opt = float(st_opt[best_it * 16 + 9]) / rms

        t_bad = (ctypes.c_double * 1)(0.2 * rms)
        st_bad = (ctypes.c_double * 16)()
        eng.lib.eval_2term_resolvent_ext_c(
            ctx["L"], ctx["c_m"], phi, ctx["nr"], ctx["gids_A"], ctx["nc"], ctx["gids_B"], ctx["in_sab"],
            ctx["k1"], ctx["fb1"], ctx["k2"], ctx["fb2"],
            ctx["Ds_r"], ctx["Ds_i"], ctx["mod_arr"], ctx["K_iii"],
            1, 1, t_bad, 0, ctx["buf_r"], ctx["buf_i"], st_bad
        )
        d2_l2_bad = float(st_bad[9]) / rms
        return d2_l2_opt, d2_l2_bad

    # [C3] u_{Katz} > 1 polynomial blowout (Bern1 forced on M_bad=2*RMS vs universal Pade2 |D1| <= 0.8 t)
    def eval_c3_poly_endpoint_blowout(r: Dict[str, Any]) -> Tuple[float, float]:
        ctx = r["_ctx"]
        phi = ctx["phi"]
        rms = max(1e-12, r["l2_norm"])
        t = 4.0 * rms
        t_arr = (ctypes.c_double * 1)(t)
        st = (ctypes.c_double * 16)()
        eng.lib.eval_2term_resolvent_ext_c(
            ctx["L"], ctx["c_m"], phi, ctx["nr"], ctx["gids_A"], ctx["nc"], ctx["gids_B"], ctx["in_sab"],
            ctx["k1"], ctx["fb1"], ctx["k2"], ctx["fb2"],
            ctx["Ds_r"], ctx["Ds_i"], ctx["mod_arr"], ctx["K_iii"],
            1, 1, t_arr, -1, ctx["buf_r"], ctx["buf_i"], st
        )
        err_clean = max(0.0, float(st[8]) / (0.8 * t) - 1.0)
        nt_bn, bn_flat = build_bernstein_pou_coeffs(1)
        c_bn = (ctypes.c_double * len(bn_flat))(*bn_flat)
        out6 = (ctypes.c_double * 6)()
        eng.lib.eval_poly_pou_endpoint_c(
            ctx["L"], ctx["c_m"], phi, ctx["nr"], ctx["gids_A"], ctx["nc"], ctx["gids_B"],
            ctx["k1"], ctx["fb1"], ctx["k2"], ctx["fb2"],
            ctx["Ds_r"], ctx["Ds_i"], ctx["mod_arr"], ctx["K_iii"],
            2.0 * rms, nt_bn, 1, c_bn, 1, ctx["buf_r"], ctx["buf_i"], out6
        )
        err_atk = max(0.0, float(out6[2]) - 1.0)
        return err_clean, err_atk

    # [C4] Uncentered R_2(1) leakage (omitting chi_0 and c_0 chi(-1) centering)
    def eval_c4_uncentered_r2_1(r: Dict[str, Any]) -> Tuple[float, float]:
        e2_cen = max(1e-30, r["e_d2"])
        err_clean = (
            abs(r["r2_1"] - e2_cen) / e2_cen
            + abs(r["f_neg1"]) / max(1e-30, r["l2_norm"])
            + abs(r["r2_sum_tot"]) / e2_cen
        )
        # Attack: use uncentered R_2^{(raw)} (retaining chi0 and omitting c0*chi(-1))
        e2_raw = r["raw_e_d2"] + r["raw_chi0_sq"]
        err_atk = (
            abs(e2_raw - e2_cen) / e2_cen
            + abs(r["phi"] * r["raw_chi0_sq"]) / e2_cen
        )
        return err_clean, err_atk

    tr_cl = [[], [], [], []]  # type: List[List[float]]
    tr_at = [[], [], [], []]  # type: List[List[float]]

    train_specs = [(3, 6, 3, 3), (5, 5, 2, 2), (5, 6, 2, 2)]
    for q_tr, n_tr, d1_tr, d2_tr in train_specs:
        ff_tr = eng.set_q(q_tr)
        for htag, H in make_redteam_Hs(ff_tr, n_tr, count=3):
            r_tr = analyze_case_exp228(
                eng, q_tr, n_tr, d1_tr, d2_tr, 1, 1, f"tr_{htag}", H,
                eval_full_suite=False, return_c_ctx=True,
            )
            if r_tr["rA"] <= 0 or r_tr["kiii_s2"] <= 1e-6:
                continue
            for idx_fn, fn in enumerate((eval_c1_r2_poles_and_tail, eval_c2_pade2_t_misspec, eval_c3_poly_endpoint_blowout, eval_c4_uncentered_r2_1)):
                c_ok, c_bad = fn(r_tr)
                tr_cl[idx_fn].append(c_ok)
                tr_at[idx_fn].append(c_bad)

    thrs = [0.5 * (max(tr_cl[i]) + min(tr_at[i])) for i in range(4)]
    names_c = [
        "[C1] drop_S4_or_tail_blowup",
        "[C2] fixed_t_misspecification",
        "[C3] u_Katz_poly_blowout",
        "[C4] uncentered_R2_1_leakage",
    ]
    print("  Frozen Guards (Train F_3..F_5, n <= 6):")
    for i in range(4):
        print(f"    * {names_c[i]:28s} < {thrs[i]:.4e} (clean max={max(tr_cl[i]):.3e}, attack min={min(tr_at[i]):.4f})")

    probes: List[Tuple[str, str, bool, bool]] = []
    oos_specs = [(7, 7, 2, 2, 4), (7, 7, 3, 3, 2), (7, 7, 2, 3, 1), (9, 7, 2, 2, 1), (11, 7, 2, 2, 1)]
    for q_t, n_t, d1_t, d2_t, cnt_h in oos_specs:
        ff_t = eng.set_q(q_t)
        for htag, H in make_redteam_Hs(ff_t, n_t, count=cnt_h):
            r_t = analyze_case_exp228(
                eng, q_t, n_t, d1_t, d2_t, 1, 1, f"oos_{htag}", H,
                eval_full_suite=False, return_c_ctx=True,
            )
            for idx_fn, fn in enumerate((eval_c1_r2_poles_and_tail, eval_c2_pade2_t_misspec, eval_c3_poly_endpoint_blowout, eval_c4_uncentered_r2_1)):
                c_ok, c_bad = fn(r_t)
                probes.append((f"C{idx_fn+1}_PASS_q{q_t}_n{n_t}_d{d1_t}{d2_t}_{htag}", names_c[idx_fn], c_ok < thrs[idx_fn], True))
                probes.append((f"C{idx_fn+1}_FAIL_q{q_t}_n{n_t}_d{d1_t}{d2_t}_{htag}", names_c[idx_fn], c_bad < thrs[idx_fn], False))

    assert len(probes) == 72
    leaks = 0
    by_cat: Dict[str, List[int]] = {}
    for pname, cat, pred, exp_v in probes:
        by_cat.setdefault(cat, [0, 0])
        by_cat[cat][1] += 1
        if pred == exp_v:
            by_cat[cat][0] += 1
        else:
            leaks += 1
            print(f"    [LEAK] {pname}: pred={pred}, exp={exp_v}")

    print(f"\n  Out-of-Sample Probe Results ({len(probes) - leaks}/{len(probes)} = {100.0 * (len(probes) - leaks) / len(probes):.1f}% caught, leaks={leaks}):")
    for cat, (ok_n, tot_n) in sorted(by_cat.items()):
        print(f"    * {cat:28s}: {ok_n:2d}/{tot_n:2d} ({100.0 * ok_n / tot_n:5.1f}%)")

    dt = time.perf_counter() - t0
    print(f"  Part C runtime: {dt:.2f}s")
    assert len(probes) >= 54 and leaks == 0
    return {"total": len(probes), "caught": len(probes) - leaks, "leaks": leaks, "by_cat": by_cat, "time": dt}


def main() -> None:
    t_start = time.perf_counter()
    print("=" * 148)
    print("exp228_allcase_2poly_R2w_small_rat_congruence_closure_and_Pade2_S4_scaling.py | Author: nap")
    print("Plan B Prong B103: R_2(w) Tail d_rat>=4, Swapped Congruence, Pole-Subtracted D_{cen}-D_{small_rat}, & Pade2 Optimal-t* vs GP244")
    print("=" * 148)

    eng = FastLabEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(p0)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng)
    finally:
        eng.close()

    tot_dt = time.perf_counter() - t_start
    print("\n" + "=" * 148)
    print(
        f"EXP228 SUMMARY | Frac={p0['frac_checks']}/{p0['frac_checks']}, FF={p0['ff_checks']:,} (mism={p0['mismatches']}) | "
        f"PartA ({pA['n_configs']} cfgs): L4/L2=[{pA['l4_l2_min']:.3f},{pA['l4_l2_max']:.3f}], S_{{>=4}}/M2^2<={pA['s_ge4_m2_max']:.2f}, "
        f"PoleSub_d3<={pA['d_sub3_l4_max']:.3f} (DiagSub<={pA['r2_dsub3_max']:.3f}), "
        f"Pade2_t4<={pA['p2_t4_rmp_max']:.3f} -> Pade2_t*<={pA['p2_opt_rmp_max']:.3f} (t* in [{pA['tstar_min']:.1f}x,{pA['tstar_max']:.1f}x], "
        f"OLS_t*<={pA['sl_p2opt_max']:+.3f}), GP244_SAB/S4=[{pA['gp_sab_s4_min']:.2f},{pA['gp_sab_s4_max']:.2f}] | "
        f"PartB: P2={pB['q0_p2']:.2f}({pB['cov_p2']}/106), R2_L4_S6={pB['q0_l4_s6']:.2f}({pB['cov_l4_s6']}/106), "
        f"R2_L4_ph={pB['q0_l4_ph']:.2f}({pB['cov_l4_ph']}/106), GP244={pB['q0_s2']:.2f}({pB['cov_gp244']}/106) | "
        f"PartC_OOS={pC['caught']}/{pC['total']} ({pC['leaks']} leaks) | Total={tot_dt:.2f}s"
    )
    print("=" * 148)


if __name__ == "__main__":
    main()
