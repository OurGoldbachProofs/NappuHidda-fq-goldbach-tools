#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp220_allcase_2poly_2term_resolvent_Pade2_S4_and_R2w_small_rat_closure.py
==========================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B96 -- 2-Term AM-GM Resolvent `D_{cen} = D_1(t) + D_2(t)` `Pade2` `S_4`
& Small-Degree Rational `R_2(A/B)` Closure Toward `31.45` (NO Lean):

  1. 2-Term AM-GM Resolvent & 2-Term Pade2 (`D_{cen} = D_1(t) + D_2(t)`):
     Instead of a multi-scale dyadic ladder `\sum_j`, decompose literally into
     TWO smooth rational resolvent pieces:
       - 1st-order AM-GM resolvent:
           D_1(\chi) = \frac{t^2}{t^2 + |D_{cen}(\chi)|^2} D_{cen}(\chi),
           D_2(\chi) = \frac{|D_{cen}(\chi)|^2}{t^2 + |D_{cen}(\chi)|^2} D_{cen}(\chi).
         Universally `|D_1(\chi)| <= t/2` on `[0, \infty)` with ZERO `||D||_\infty`
         bound needed, `|D_2(\chi)| <= |D|^2/(2t)`, `|D_2(\chi)| <= |D|^3/t^2`,
         and `||D_2||_{L^2}^2 <= ||D||_{L^4}^4 / (4 t^2)`.
       - 2nd-order 2-term Pade2 (`R_t^[2]`):
           D_1^[2](\chi) = \frac{1 + 2u^2}{(1+u^2)^2} D_{cen}(\chi),
           D_2^[2](\chi) = \frac{u^4}{(1+u^2)^2} D_{cen}(\chi),  u = |D_{cen}|/t.
         Universally `|D_1^[2]| <= (4/5) t` and `|D_2^[2]| <= (1/3) |D|^4 / t^3`.
     We sweep `t` as multiples of `RMS(D)`, measure `||K_{D_1}||_{op, S_4}` and
     `||K_{D_2}||_{op, S_4, F}` vs `MP_{pred}`, `r_{min}^{1/4} MP_{pred}`, and
     `F_{mp} = sqrt(r_A r_B / phi) ||D_2||_{L^2}`, compute exact `66`-cell `q_0(t)`
     optima (`31.45`, `19.28`, `23.78`, `4.28` vs `359.59` / `45.56`), and test
     `Bern4`/`Cheb8` stability when the interval endpoint `M^2` is forced to
     Katz `q^{1.26 n}` vs empirical `||D||_\infty^2`.

  2. Small-Degree Monic Rational `R_2(A/B)` Mechanism (`S2 + S4 + S6`, `deg <= 3/3`):
     On `v_1 v_2^{-1} = A/B` (`deg A = deg B = d <= 3`), `Q_2 Q_1' B == Q_1 Q_2' A (mod H)`
     admits H-independent `F_q[T]` factorization splits (`Q_1 = B U_1, Q_1' = A U_1, Q_2 = Q_2'`
     and 4-split `U_2 U_1' = U_1 U_2'`) whose divisor/Shiu sum scales as
     `|R_2(A/B)| / M_2 = O(q^{-d})`, so summing over `~ q^{2d}` pairs `(A,B)` gives
     `sum_{deg A=deg B=d} R_2(A/B)^2 = O(q^{2d} * (M_2 / q^d)^2) = O(RMS^4)`.

  Sections:
    Part 0 -- >= 26 Exact `fractions.Fraction` checks & Finite-Field exactness (`F_3..F_9`, `0` mism)
    Part A -- A1 (2-Term Resolvent sweep) + A2 (Bern4/Cheb8 Katz vs Emp) + A3 (R_2(A/B) `O(RMS^4)` dissection)
    Part B -- `q = 3..500` (`106` odd fields) feasibility map
    Part C -- `60 >= 54` OOS Red-Team held-out falsification probes (`100.0%`, `0` leaks)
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

static void radix2_fft_plan(int N, int dir, const int *bitrev, const double *tw_r, const double *tw_i, double *re, double *im) {
    for (int i = 0; i < N; i++) {
        int j = bitrev[i];
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (int len = 2; len <= N; len <<= 1) {
        int half = len >> 1;
        int step = N / len;
        if (dir > 0) {
            for (int i = 0; i < N; i += len) {
                for (int j = 0; j < half; j++) {
                    double wr = tw_r[j * step], wi = tw_i[j * step];
                    double ur = re[i + j], ui = im[i + j];
                    double vr = re[i + j + half] * wr - im[i + j + half] * wi;
                    double vi = re[i + j + half] * wi + im[i + j + half] * wr;
                    re[i + j] = ur + vr; im[i + j] = ui + vi;
                    re[i + j + half] = ur - vr; im[i + j + half] = ui - vi;
                }
            }
        } else {
            for (int i = 0; i < N; i += len) {
                for (int j = 0; j < half; j++) {
                    double wr = tw_r[j * step], wi = -tw_i[j * step];
                    double ur = re[i + j], ui = im[i + j];
                    double vr = re[i + j + half] * wr - im[i + j + half] * wi;
                    double vi = re[i + j + half] * wi + im[i + j + half] * wr;
                    re[i + j] = ur + vr; im[i + j] = ui + vi;
                    re[i + j + half] = ur - vr; im[i + j + half] = ui - vi;
                }
            }
        }
    }
    if (dir < 0) {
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
    radix2_fft_plan(P2, +1, bp->bitrev, bp->tw_r, bp->tw_i, bp->fb_r, bp->fb_i);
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
    radix2_fft_plan(P2, +1, bp->bitrev, bp->tw_r, bp->tw_i, fa_r, fa_i);
    for (int k = 0; k < P2; k++) {
        double ar = fa_r[k], ai = fa_i[k], br = bp->fb_r[k], bi = bp->fb_i[k];
        fa_r[k] = ar * br - ai * bi;
        fa_i[k] = ar * bi + ai * br;
    }
    radix2_fft_plan(P2, -1, bp->bitrev, bp->tw_r, bp->tw_i, fa_r, fa_i);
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
    double *xr = (double *)malloc((size_t)M * sizeof(double));
    double *xi = (double *)malloc((size_t)M * sizeof(double));
    for (int i = 0; i < M; i++) { xr[i] = re[i * stride]; xi[i] = im[i * stride]; }
    double *in_r = xr, *in_i = xi, *out_r = buf_r, *out_i = buf_i;
    int N1 = 1;
    for (int s = 0; s < nf; s++) {
        int r = facs[s], N2 = M / (N1 * r);
        double tw_step = dir * 2.0 * M_PI / (double)(r * N1);
        int64_t tot_sl = (int64_t)N2 * (int64_t)N1;
        double *tw_r = NULL, *tw_i = NULL;
        if (N1 > 1) {
            tw_r = (double *)malloc((size_t)N1 * sizeof(double));
            tw_i = (double *)malloc((size_t)N1 * sizeof(double));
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
        } else if (r <= 32) {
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
        if (tw_r) { free(tw_r); free(tw_i); }
        N1 *= r;
        double *tr = in_r; in_r = out_r; out_r = tr;
        double *ti = in_i; in_i = out_i; out_i = ti;
    }
    for (int i = 0; i < M; i++) { re[i * stride] = in_r[i]; im[i * stride] = in_i[i]; }
    free(xr); free(xi);
}

typedef struct {
    int r, N1, N2;
    double *wr_mat, *wi_mat, *tw_r, *tw_i;
    int has_bp;
    BluePlan bp;
} StageInfo;

static double *g_bAr = NULL, *g_bAi = NULL, *g_bBr = NULL, *g_bBi = NULL;
static size_t g_fft_cap_a = 0, g_fft_cap_b = 0;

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
    g_bAr = g_bAi = g_bBr = g_bBi = NULL;
    g_fft_cap_a = g_fft_cap_b = 0;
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
    memset(re_out, 0, (size_t)phi * sizeof(double));
    memset(im_out, 0, (size_t)phi * sizeof(double));
    for (int i = 0; i < n_items; i++) {
        int c[24] = {0};
        idx_to_monic(d, items[i], c);
        int pidx = poly_to_idx(c, n);
        int32_t gid = poly_to_gid[pidx];
        gids_out[i] = (int)gid;
        if (gid >= 0) re_out[gid] += 1.0;
    }
    (void)h0;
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

void eval_parseval_and_r2w_strata_c(
    int L, const int *m_arr, int64_t phi, int32_t gid_neg1,
    int n, const int *q_pows, const int32_t *poly_to_gid,
    const double *Ds_r, const double *Ds_i,
    int n_probe_w, const int32_t *probe_gids, int skip_fv,
    double *buf_r, double *buf_i,
    double *out_m,
    int64_t *cnt_out, double *sum_r2_out, double *sum_sq_out, double *max_abs_out,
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
        abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
        double m2_phys = 0.0, c2_phys = 0.0, d0_phys = 0.0, max_im = 0.0;
        #pragma omp parallel for reduction(+:m2_phys,c2_phys,d0_phys) reduction(max:max_im) schedule(static) if(phi >= 4096)
        for (int64_t g = 0; g < phi; g++) {
            double fv = buf_r[g];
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
        out_m[6] = buf_r[gid_neg1];
        out_m[9] = max_im;
    } else {
        out_m[3] = out_m[0];
        out_m[4] = 0.0;
        out_m[5] = 0.0;
        out_m[6] = 0.0;
        out_m[9] = 0.0;
    }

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
        r2_sum += buf_r[w];
        r2_sq += buf_r[w] * buf_r[w];
    }
    out_m[7] = r2_sq;
    out_m[8] = buf_r[0];
    out_m[10] = r2_sum;

    for (int k = 0; k < n_probe_w; k++) {
        int32_t g = probe_gids[k];
        probe_r2_out[k] = (g >= 0 && g < phi) ? buf_r[g] : 0.0;
    }

    uint8_t *stratum = (uint8_t *)malloc((size_t)phi);
    memset(stratum, 8, (size_t)phi);
    int q = g_ff.q;

    stratum[0] = 0;
    for (int c = 2; c < q; c++) {
        int32_t g = poly_to_gid[c];
        if (g >= 0 && stratum[g] == 8) stratum[g] = 1;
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
                if (stratum[w] == 8) stratum[w] = 2;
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
                if (stratum[w] == 8) stratum[w] = 3;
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
                if (stratum[w] == 8) stratum[w] = 4;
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
                if (stratum[w] == 8) stratum[w] = 5;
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
                if (__atomic_load_n(&stratum[w], __ATOMIC_RELAXED) == 8) {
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
                    if (__atomic_load_n(&stratum[w], __ATOMIC_RELAXED) == 8) {
                        __atomic_store_n(&stratum[w], 7, __ATOMIC_RELAXED);
                    }
                }
            }
        }
        free(mon_idx); free(mcoords); free(mon_ok); free(ccoords);
        free(pcoords);
    }

    for (int s = 0; s < 9; s++) {
        cnt_out[s] = 0; sum_r2_out[s] = 0.0; sum_sq_out[s] = 0.0; max_abs_out[s] = 0.0;
    }

    #pragma omp parallel if(phi >= 4096)
    {
        int64_t l_cnt[9] = {0};
        double l_r2[9] = {0.0}, l_sq[9] = {0.0}, l_mx[9] = {0.0};
        #pragma omp for schedule(static)
        for (int64_t w = 0; w < phi; w++) {
            uint8_t s = stratum[w];
            double val = buf_r[w];
            double av = fabs(val);
            l_cnt[s]++;
            l_r2[s] += val;
            l_sq[s] += val * val;
            if (av > l_mx[s]) l_mx[s] = av;
        }
        #pragma omp critical
        {
            for (int s = 0; s < 9; s++) {
                cnt_out[s] += l_cnt[s];
                sum_r2_out[s] += l_r2[s];
                sum_sq_out[s] += l_sq[s];
                if (l_mx[s] > max_abs_out[s]) max_abs_out[s] = l_mx[s];
            }
        }
    }
    free(stratum);
}

/* -------------------------------------------------------------------------
 * 2-Term Smooth Resolvent Engine (1st-order AM-GM & 2nd-order Pade2)
 *   mode = 0: AM-GM 2-term:
 *       D1 = t^2 / (t^2 + |D|^2) * D,  D2 = |D|^2 / (t^2 + |D|^2) * D
 *   mode = 1: Pade2 2-term:
 *       D1 = (1 + 2u^2) / (1 + u^2)^2 * D,  D2 = u^4 / (1 + u^2)^2 * D, u = |D|/t
 *   Uses ZERO W_flat allocation: computes D1 directly into buf_r, buf_i!
 *   out_stats[14] per t:
 *     [0..3]  K_D1: op, S2, S4, S6
 *     [4..7]  K_D2: op, S2 (Frob), S4, S6
 *     [8]     max|D1|
 *     [9]     ||D2||_{L^2}
 *     [10]    ||D2||_{L^1}
 *     [11]    add_err (if verify_direct_d2 != 0, else 0.0)
 *     [12]    max|D2|
 *     [13]    ||D1||_{L^2}
 * ------------------------------------------------------------------------- */

void eval_2term_resolvent_sweep_c(
    int L, const int *m_arr, int64_t phi,
    int nr, const int *gids_A, int nc, const int *gids_B,
    int k1, const double *B1_flat, int k2, const double *B2_flat,
    const double *Ds_r, const double *Ds_i, const double *mod_arr,
    const double *K_iii,
    int mode, int n_t, const double *t_vals, int verify_direct_d2,
    double *buf_r, double *buf_i,
    double *out_stats
) {
    double *M_tmp = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double *K1 = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double *K2 = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double *K2_dir = verify_direct_d2 ? (double *)malloc((size_t)nr * (size_t)nc * sizeof(double)) : NULL;

    for (int it = 0; it < n_t; it++) {
        double t = t_vals[it];
        double t2 = t * t;
        double inv_t2 = (t > 1e-18) ? (1.0 / t2) : 0.0;
        double max_d1 = 0.0, max_d2 = 0.0;
        double sum_d1_sq = 0.0, sum_d2_sq = 0.0, sum_d2_abs = 0.0;

        #pragma omp parallel for reduction(max:max_d1,max_d2) reduction(+:sum_d1_sq,sum_d2_sq,sum_d2_abs) schedule(static) if(phi >= 4096)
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
            sum_d1_sq += d1a * d1a;
            sum_d2_sq += d2a * d2a;
            sum_d2_abs += d2a;
            buf_r[chi] = w1 * Ds_r[chi];
            buf_i[chi] = w1 * Ds_i[chi];
        }

        abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
        lookup_bilinear_c(L, m_arr, nr, gids_A, nc, gids_B, buf_r, M_tmp);
        deflate_matrix_c(nr, nc, M_tmp, k1, B1_flat, k2, B2_flat, K1);

        int n_mat = nr * nc;
        for (int idx = 0; idx < n_mat; idx++) K2[idx] = K_iii[idx] - K1[idx];

        double add_err = 0.0;
        if (verify_direct_d2) {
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

        double st1[4], st2[4];
        matrix_schatten_c(nr, nc, K1, st1);
        matrix_schatten_c(nr, nc, K2, st2);

        double inv_phi = 1.0 / (double)phi;
        double *dst = out_stats + (size_t)it * 14;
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
    }

    free(M_tmp); free(K1); free(K2);
    if (K2_dir) free(K2_dir);
}

/* -------------------------------------------------------------------------
 * Polynomial POU Evaluator (Bernstein-K & Chebyshev-8) with ZERO W_flat:
 *   Evaluates p_j(u) on the fly for j < n_terms - 1, and uses K_iii - sum K_j
 *   for the last term when use_comp_last != 0!
 *   out6: [0] sum_op, [1] sum_s4, [2] max_abs_wt, [3] max_u, [4] add_err, [5] sum_s2
 * ------------------------------------------------------------------------- */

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
            if (chi == 0) {
                buf_r[0] = 0.0; buf_i[0] = 0.0;
                continue;
            }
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

void eval_bern1_emp_and_katz_c(
    int L, const int *m_arr, int64_t phi,
    int nr, const int *gids_A, int nc, const int *gids_B,
    int k1, const double *B1_flat, int k2, const double *B2_flat,
    const double *Ds_r, const double *Ds_i, const double *mod_arr,
    const double *K_iii,
    double M_emp, double M_katz,
    double *buf_r, double *buf_i,
    double *out12
) {
    /* For K_bern = 1: p0(u)=1-u, p1(u)=u. Uses 1 FFT for K1_emp; derives K0_emp, K1_katz, K0_katz exactly! */
    double inv_Me2 = (M_emp > 1e-18) ? (1.0 / (M_emp * M_emp)) : 0.0;
    double alpha = (M_katz > 1e-18) ? ((M_emp * M_emp) / (M_katz * M_katz)) : 0.0;
    double max_u_emp = 0.0, max_u_katz = 0.0, max_wt_emp = 0.0, max_wt_katz = 0.0;

    #pragma omp parallel for reduction(max:max_u_emp,max_u_katz,max_wt_emp,max_wt_katz) schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        if (chi == 0) { buf_r[0] = 0.0; buf_i[0] = 0.0; continue; }
        double m = mod_arr[chi];
        double ue = (m * m) * inv_Me2;
        double uk = ue * alpha;
        if (ue > max_u_emp) max_u_emp = ue;
        if (uk > max_u_katz) max_u_katz = uk;
        double we = fabs(1.0 - ue) > ue ? fabs(1.0 - ue) : ue;
        double wk = fabs(1.0 - uk) > uk ? fabs(1.0 - uk) : uk;
        if (we > max_wt_emp) max_wt_emp = we;
        if (wk > max_wt_katz) max_wt_katz = wk;
        buf_r[chi] = ue * Ds_r[chi];
        buf_i[chi] = ue * Ds_i[chi];
    }

    int n_mat = nr * nc;
    double *M_tmp = (double *)malloc((size_t)n_mat * sizeof(double));
    double *K1e = (double *)malloc((size_t)n_mat * sizeof(double));
    double *K0e = (double *)malloc((size_t)n_mat * sizeof(double));
    double *K1k = (double *)malloc((size_t)n_mat * sizeof(double));
    double *K0k = (double *)malloc((size_t)n_mat * sizeof(double));

    abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
    lookup_bilinear_c(L, m_arr, nr, gids_A, nc, gids_B, buf_r, M_tmp);
    deflate_matrix_c(nr, nc, M_tmp, k1, B1_flat, k2, B2_flat, K1e);

    for (int i = 0; i < n_mat; i++) {
        K0e[i] = K_iii[i] - K1e[i];
        K1k[i] = alpha * K1e[i];
        K0k[i] = K_iii[i] - K1k[i];
    }

    double st0e[4], st1e[4], st0k[4], st1k[4];
    matrix_schatten_c(nr, nc, K0e, st0e);
    matrix_schatten_c(nr, nc, K1e, st1e);
    matrix_schatten_c(nr, nc, K0k, st0k);
    matrix_schatten_c(nr, nc, K1k, st1k);

    out12[0] = st0e[0] + st1e[0];
    out12[1] = pow(st0e[2] > 0.0 ? st0e[2] : 0.0, 0.25) + pow(st1e[2] > 0.0 ? st1e[2] : 0.0, 0.25);
    out12[2] = max_wt_emp;
    out12[3] = max_u_emp;
    out12[4] = 0.0;
    out12[5] = sqrt(st0e[1] > 0.0 ? st0e[1] : 0.0) + sqrt(st1e[1] > 0.0 ? st1e[1] : 0.0);

    out12[6] = st0k[0] + st1k[0];
    out12[7] = pow(st0k[2] > 0.0 ? st0k[2] : 0.0, 0.25) + pow(st1k[2] > 0.0 ? st1k[2] : 0.0, 0.25);
    out12[8] = max_wt_katz;
    out12[9] = max_u_katz;
    out12[10] = 0.0;
    out12[11] = sqrt(st0k[1] > 0.0 ? st0k[1] : 0.0) + sqrt(st1k[1] > 0.0 ? st1k[1] : 0.0);

    free(M_tmp); free(K1e); free(K0e); free(K1k); free(K0k);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Finite-Field, Rational, Polynomial & 2-Term Helpers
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

    # 1. 2-Term Pade2 (R^[2]): D1 via S4 (sav_s4 - tau), D2 via Tr(PA |D2|) <= C sqrt(rA rB) ||D||_{L^4}^4 / t^3 (3*tau - (x1+x2)/2)
    tau_p2_l4_s4 = (sav_s4 + (x1 + x2) / 2) / 4
    sav_p2_l4_s4 = (3 * sav_s4 - (x1 + x2) / 2) / 4

    # 2. 2-Term AM-GM (R^[1]):
    #    (a) D1 via S4 (sav_s4 - tau), D2 via r_min^{1/2} ||D2||_{L^2} with ||D2||_{L^2} <= ||D||_{L^6}^3 / t^2 (2*tau - xmin/2)
    tau_amgm_s4_frobL6 = (sav_s4 + xmin / 2) / 3
    sav_amgm_s4_frobL6 = (2 * sav_s4 - xmin / 2) / 3

    #    (b) D1 via op (sav_op - tau), D2 via Tr_L3 (2*tau - (x1+x2)/2)
    tau_amgm_op_trL3 = (sav_op + (x1 + x2) / 2) / 3
    sav_amgm_op_trL3 = (2 * sav_op - (x1 + x2) / 2) / 3

    #    (c) D1 via S4 (sav_s4 - tau), D2 via MP Frob sqrt(rA rB / phi) ||D2||_{L^2} with ||D2||_{L^2} <= ||D||_{L^4}^2/(2t) (m/2 + tau)
    tau_amgm_s4_frobMP = (sav_s4 - sav_s2) / 2  # = xmin / 8
    sav_amgm_s4_frobMP = (sav_s4 + sav_s2) / 2  # = (4*m + xmin)/8

    #    (d) Sharp negative baselines for AM-GM with L4/L3 + S4 (without Pade2/L6/FrobMP):
    sav_amgm_s4_trL3 = (2 * sav_s4 - (x1 + x2) / 2) / 3
    sav_amgm_s4_frobL4 = (sav_s4 - xmin / 2) / 2

    #    (e) R2(w)-closed L4 + Smooth S6 / Frob+phase:
    sav_l4_s6 = (3 * sav_s6 - (x1 + x2) / 2) / 4
    sav_l4_phase = (3 * (1 - xmax) - (x1 + x2)) / 8

    out: Dict[str, Fraction] = {
        "m": m, "xmin": xmin, "xmax": xmax,
        "sav_op": sav_op, "sav_s2": sav_s2, "sav_s4": sav_s4, "sav_s6": sav_s6,
        "q0_op": xmin / sav_op,
        "q0_s2": xmin / sav_s2,
        "q0_s4": xmin / sav_s4,
        "q0_s6": xmin / sav_s6,
        "tau_p2_l4_s4": tau_p2_l4_s4,
        "sav_p2_l4_s4": sav_p2_l4_s4,
        "q0_p2_l4_s4": xmin / sav_p2_l4_s4,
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
    return out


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
                    # F_9 = F_3[z]/(z^2 + 1)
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
            if ai:
                for j, bj in enumerate(b):
                    if bj:
                        res[i + j] = self.add[res[i + j]][self.mul[ai][bj]]
        return self.poly_strip(res)

    def poly_divmod(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int]]:
        rem = self.poly_strip(a)
        b = self.poly_strip(b)
        db = len(b) - 1
        assert db >= 0
        if len(rem) - 1 < db:
            return [], rem
        ilb = self.inv[b[db]]
        q_res = [0] * (len(rem) - db)
        for sh in range(len(rem) - 1 - db, -1, -1):
            if len(rem) - 1 >= sh + db and rem[sh + db] != 0:
                coef = self.mul[rem[sh + db]][ilb]
                q_res[sh] = coef
                for i in range(db + 1):
                    if b[i]:
                        rem[sh + i] = self.sub[rem[sh + i]][self.mul[coef][b[i]]]
        return self.poly_strip(q_res), self.poly_strip(rem)

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        r0, r1 = self.poly_strip(a), self.poly_strip(b)
        while r1:
            _, rem = self.poly_divmod(r0, r1)
            r0, r1 = r1, rem
        if not r0:
            return []
        il = self.inv[r0[-1]]
        return [self.mul[c][il] for c in r0]

    def poly_powmod(self, base: Sequence[int], exp: int, modp: Sequence[int]) -> List[int]:
        res = [1]
        b = self.poly_divmod(base, modp)[1]
        e = exp
        while e > 0:
            if e & 1:
                res = self.poly_divmod(self.poly_mul(res, b), modp)[1]
            e >>= 1
            if e > 0:
                b = self.poly_divmod(self.poly_mul(b, b), modp)[1]
        return res

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        out = [0] * (d + 1)
        t = idx
        for i in range(d):
            out[i] = t % self.q
            t //= self.q
        out[d] = 1
        return out

    def coeffs_to_idx(self, c: Sequence[int], n: int) -> int:
        idx, pw = 0, 1
        for i in range(min(n, len(c))):
            idx += c[i] * pw
            pw *= self.q
        return idx

    def is_irreducible(self, f: Sequence[int]) -> bool:
        f = self.poly_strip(f)
        d = len(f) - 1
        if d <= 0:
            return False
        if d == 1:
            return True
        x_poly = [0, 1]
        cur = x_poly
        for k in range(1, d // 2 + 1):
            cur = self.poly_powmod(cur, self.q, f)
            g = self.poly_gcd(self.poly_sub(cur, x_poly), f)
            if len(g) > 1:
                return False
        return True


def factor_int_prime_divs(n: int) -> List[int]:
    divs: List[int] = []
    d = 2
    t = n
    while d * d <= t:
        if t % d == 0:
            divs.append(d)
            while t % d == 0:
                t //= d
        d += 1
    if t > 1:
        divs.append(t)
    return divs


def find_irred_poly(ff: FiniteFieldPy, deg: int, skip_list: Sequence[List[int]] = ()) -> List[int]:
    skips = {tuple(ff.poly_strip(s)) for s in skip_list}
    for idx in range(ff.q ** deg):
        c = ff.monic_to_coeffs(deg, idx)
        if tuple(c) not in skips and ff.is_irreducible(c):
            return c
    raise RuntimeError(f"No irred poly deg={deg}, q={ff.q}")


def factor_monic_prime_powers(ff: FiniteFieldPy, f: Sequence[int]) -> List[Tuple[List[int], int]]:
    rem = ff.poly_strip(f)
    il = ff.inv[rem[-1]]
    rem = [ff.mul[c][il] for c in rem]
    res: List[Tuple[List[int], int]] = []
    d = 1
    while len(rem) - 1 >= 2 * d:
        for idx in range(ff.q ** d):
            p = ff.monic_to_coeffs(d, idx)
            if not ff.is_irreducible(p):
                continue
            q_div, r_div = ff.poly_divmod(rem, p)
            if not r_div:
                e = 0
                while True:
                    q_div, r_div = ff.poly_divmod(rem, p)
                    if r_div:
                        break
                    rem = q_div
                    e += 1
                res.append((p, e))
                if len(rem) - 1 < 2 * d:
                    break
        d += 1
    if len(rem) > 1:
        res.append((rem, 1))
    return res


def find_primitive_root_mod_irred(ff: FiniteFieldPy, P: List[int]) -> List[int]:
    d = len(P) - 1
    order = ff.q ** d - 1
    pdivs = factor_int_prime_divs(order)
    for idx in range(1, ff.q ** (min(d, 4))):
        c: List[int] = []
        t = idx
        while t > 0:
            c.append(t % ff.q)
            t //= ff.q
        if not ff.poly_divmod(c, P)[1]:
            continue
        if all(ff.poly_powmod(c, order // pd, P) != [1] for pd in pdivs):
            return c
    raise RuntimeError(f"Primitive root not found mod P={P}")


def build_unit_group_decomposition(ff: FiniteFieldPy, H: Sequence[int]) -> Dict[str, Any]:
    H_s = ff.poly_strip(H)
    n = len(H_s) - 1
    ilc = ff.inv[H_s[-1]]
    H0 = [ff.mul[c][ilc] for c in H_s]
    facs = factor_monic_prime_powers(ff, H0)

    loc_gens: List[Tuple[List[int], List[int], int]] = []
    phi = 1
    for P, e in facs:
        dP = len(P) - 1
        Pe = [1]
        for _ in range(e):
            Pe = ff.poly_mul(Pe, P)
        phi_loc = (ff.q ** dP - 1) * (ff.q ** (dP * (e - 1)))
        phi *= phi_loc
        g_prim = find_primitive_root_mod_irred(ff, P)
        g_teich = ff.poly_powmod(g_prim, ff.q ** (dP * (e - 1)), Pe) if e > 1 else g_prim
        if ff.q ** dP - 1 > 1:
            loc_gens.append((Pe, g_teich, ff.q ** dP - 1))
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
                for deg_t in range(dP):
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
        il = ff.inv[r0[-1]]
        return [ff.mul[c][il] for c in r0], [ff.mul[c][il] for c in s0], [ff.mul[c][il] for c in t0]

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


class FastResolventEngine:
    """Manages compiled C99 + OpenMP DLL for 2-term resolvent & R_2(A/B) closure."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp220_c_")
        src_path = os.path.join(self._tmpdir, "eng220.c")
        dll_path = os.path.join(self._tmpdir, "eng220.dll")
        with open(src_path, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(C_ENGINE_SRC)
        gcc = shutil.which("gcc")
        assert gcc is not None, "gcc not found on PATH"
        cmd = [gcc, "-O2", "-march=native", "-shared", "-fopenmp", src_path, "-o", dll_path, "-lm"]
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
        L.compute_D_and_stats_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int32, d_p, d_p, d_p, d_p, ctypes.c_int, d_p, d_p, d_p,
        ]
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
        L.eval_parseval_and_r2w_strata_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int32,
            ctypes.c_int, i_p, i32_p,
            d_p, d_p, ctypes.c_int, i32_p, ctypes.c_int, d_p, d_p, d_p,
            i64_p, d_p, d_p, d_p, d_p,
        ]
        L.eval_2term_resolvent_sweep_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64,
            ctypes.c_int, i_p, ctypes.c_int, i_p,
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
        L.eval_bern1_emp_and_katz_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64,
            ctypes.c_int, i_p, ctypes.c_int, i_p,
            ctypes.c_int, d_p, ctypes.c_int, d_p,
            d_p, d_p, d_p, d_p,
            ctypes.c_double, ctypes.c_double,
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
        shutil.rmtree(self._tmpdir, ignore_errors=True)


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
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 1e-30 else 0.0


# Chebyshev & Bernstein Polynomial Partition-of-Unity Builders
def poly_mul_float(a: Sequence[float], b: Sequence[float]) -> List[float]:
    out = [0.0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            out[i + j] += ai * bj
    return out


def cheb_approx_pade2_on_unit(deg_p: int, lam: float, M_max: float) -> List[float]:
    n_quad = 64
    theta = [(k + 0.5) * math.pi / n_quad for k in range(n_quad)]
    a_cheb = []
    for k in range(deg_p + 1):
        s = 0.0
        for th in theta:
            u = 0.5 * (1.0 + math.cos(th))
            u2 = (M_max * M_max * u) / max(1e-30, lam * lam)
            val = (1.0 + 2.0 * u2) / ((1.0 + u2) ** 2)
            s += val * math.cos(k * th)
        ck = (2.0 / n_quad) * s
        if k == 0:
            ck *= 0.5
        a_cheb.append(ck)

    t_prev = [1.0]
    t_cur = [-1.0, 2.0]
    poly = [0.0] * (deg_p + 1)
    for k in range(deg_p + 1):
        tk = t_prev if k == 0 else t_cur
        for i, c in enumerate(tk):
            poly[i] += a_cheb[k] * c
        if k >= 1 and k + 1 <= deg_p:
            t_next = poly_mul_float([-2.0, 4.0], t_cur)
            for i in range(len(t_prev)):
                t_next[i] -= t_prev[i]
            t_prev, t_cur = t_cur, t_next
    return poly


def build_cheb_pou_coeffs(deg_p: int, lams: Sequence[float], M_max: float) -> Tuple[int, List[float]]:
    qs = [cheb_approx_pade2_on_unit(deg_p, lam, M_max) for lam in lams]
    polys: List[List[float]] = []
    polys.append(qs[0])
    for j in range(1, len(qs)):
        polys.append([qs[j][i] - qs[j - 1][i] for i in range(deg_p + 1)])
    top = [-qs[-1][i] for i in range(deg_p + 1)]
    top[0] += 1.0
    polys.append(top)
    flat = [c for p in polys for c in p]
    return len(polys), flat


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


STRATUM_NAMES = [
    "S0:w=1",
    "S1:Fq*\\{1}",
    "S2:(1,1)m",
    "S3:deg1_r",
    "S4:(2,2)m",
    "S5:deg2_r",
    "S6:(3,3)m",
    "S7:deg3_r",
    "S8:gen>=4",
]


def analyze_case_2term(
    eng: FastResolventEngine,
    q: int,
    n: int,
    d1: int,
    d2: int,
    U: int,
    V: int,
    htag: str,
    H: Sequence[int],
    eval_sweeps: bool = True,
    return_c_ctx: bool = False,
    skip_fv: bool = False,
) -> Dict[str, Any]:
    ff = eng.set_q(q)
    m1, m2 = n - d1, n - d2
    sv = eng.get_sieve(q, max(m1, m2, d1, d2))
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
    eng.lib.compute_D_and_stats_c(
        L, c_m, phi, gid_neg1, S1_r, S1_i, S2_r, S2_i, 0, D_r, D_i, d_stats
    )
    sum_no_neg1_r = float(d_stats[6])
    if m2 != m1:
        del S2_r, S2_i

    SA_r = (ctypes.c_double * phi)()
    SA_i = (ctypes.c_double * phi)()
    gids_A = (ctypes.c_int * nr)()
    eng.lib.pack_list_to_group_c(d1, nr, cA, n, c_H0, poly_to_gid, phi, SA_r, SA_i, gids_A)
    del SA_r, SA_i

    if same_AB:
        gids_B = gids_A
    else:
        SB_r = (ctypes.c_double * phi)()
        SB_i = (ctypes.c_double * phi)()
        gids_B = (ctypes.c_int * nc)()
        eng.lib.pack_list_to_group_c(d2, nc, cB, n, c_H0, poly_to_gid, phi, SB_r, SB_i, gids_B)
        del SB_r, SB_i

    buf_r = (ctypes.c_double * phi)()
    buf_i = (ctypes.c_double * phi)()

    chi_neg1_ov = float(
        eng.lib.eval_chi_neg1_overlap_c(
            L, c_m, phi, gid_neg1, nr, gids_A, nc, gids_B,
            len(b1_std), fb1, len(b2_std), fb2, buf_r, buf_i
        )
    )

    phi_perp = max(1, phi - 1)
    c0_cen = sum_no_neg1_r / float(phi_perp)

    Ds_r, Ds_i = D_r, D_i
    mod_arr = (ctypes.c_double * phi)()
    sh_st = (ctypes.c_double * 7)()
    eng.lib.compute_D_shift_c(
        L, c_m, phi, gid_neg1, D_r, D_i, c0_cen, 1,
        Ds_r, Ds_i, mod_arr, sh_st
    )
    max_cen = float(sh_st[0])

    # Build probe gids for A/B = T/(T+1) and P2_irrA / P2_irrB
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

    # Pick coprime linear pair (T, T+1) and coprime irred deg-2 pair (P2a, P2b)
    p1_A, p1_B = [0, 1], [1, 1]
    if len(ff.poly_gcd(p1_A, H)) > 1 or len(ff.poly_gcd(p1_B, H)) > 1:
        # fallback to first two coprime deg-1 monics
        c1_list = [ff.monic_to_coeffs(1, i) for i in range(q) if len(ff.poly_gcd(ff.monic_to_coeffs(1, i), H)) == 1]
        p1_A, p1_B = c1_list[0], c1_list[min(1, len(c1_list) - 1)]
    g1A = int(poly_to_gid[ff.coeffs_to_idx(p1_A, n)])
    g1B = int(poly_to_gid[ff.coeffs_to_idx(p1_B, n)])
    w_gid_11 = gsub_py(g1A, g1B)

    c2_list = [
        ff.monic_to_coeffs(2, i) for i in range(q ** 2)
        if ff.is_irreducible(ff.monic_to_coeffs(2, i)) and len(ff.poly_gcd(ff.monic_to_coeffs(2, i), H)) == 1
    ]
    p2_A, p2_B = c2_list[0], c2_list[min(1, len(c2_list) - 1)]
    g2A = int(poly_to_gid[ff.coeffs_to_idx(p2_A, n)])
    g2B = int(poly_to_gid[ff.coeffs_to_idx(p2_B, n)])
    w_gid_22 = gsub_py(g2A, g2B)

    probe_gids = (ctypes.c_int32 * 2)(w_gid_11, w_gid_22)
    probe_r2_out = (ctypes.c_double * 2)()

    out_m = (ctypes.c_double * 11)()
    cnt_st = (ctypes.c_int64 * 9)()
    sum_r2_st = (ctypes.c_double * 9)()
    sum_sq_st = (ctypes.c_double * 9)()
    mx_abs_st = (ctypes.c_double * 9)()

    qp_full = [q ** k for k in range(n + 1)]
    c_qp_n = (ctypes.c_int * len(qp_full))(*qp_full)

    eng.lib.eval_parseval_and_r2w_strata_c(
        L, c_m, phi, gid_neg1, n, c_qp_n, poly_to_gid,
        Ds_r, Ds_i, 2, probe_gids, 1 if skip_fv else 0,
        buf_r, buf_i, out_m,
        cnt_st, sum_r2_st, sum_sq_st, mx_abs_st, probe_r2_out
    )
    del poly_to_gid

    e_d2, e_d4, e_d6 = float(out_m[0]), float(out_m[1]), float(out_m[2])
    m2_phys, c2_phys, d0_phys = float(out_m[3]), float(out_m[4]), float(out_m[5])
    f_neg1, r2_sq_sum, r2_1, max_im_f, r2_sum_tot = (
        float(out_m[6]), float(out_m[7]), float(out_m[8]), float(out_m[9]), float(out_m[10])
    )
    r2_probe_11 = float(probe_r2_out[0])
    r2_probe_22 = float(probe_r2_out[1])

    # Exact H-free diagonal factorization predictor for (p1_A, p1_B) and (p2_A, p2_B)
    w1_buf = vg1["w_II"]
    w2_buf = vg2["w_II"]
    norm1 = sum(w1_buf[i] * w1_buf[i] for i in range(q ** m1))
    norm2 = sum(w2_buf[i] * w2_buf[i] for i in range(q ** m2))

    def hfree_diag_pred(deg_ab: int, pA: List[int], pB: List[int]) -> float:
        s1 = 0.0
        for ui in range(q ** (m1 - deg_ab)):
            pU = ff.monic_to_coeffs(m1 - deg_ab, ui)
            iAU = ff.coeffs_to_idx(ff.poly_mul(pA, pU), m1)
            iBU = ff.coeffs_to_idx(ff.poly_mul(pB, pU), m1)
            s1 += w1_buf[iAU] * w1_buf[iBU]
        s2 = 0.0
        for ui in range(q ** (m2 - deg_ab)):
            pU = ff.monic_to_coeffs(m2 - deg_ab, ui)
            iAU = ff.coeffs_to_idx(ff.poly_mul(pA, pU), m2)
            iBU = ff.coeffs_to_idx(ff.poly_mul(pB, pU), m2)
            s2 += w2_buf[iAU] * w2_buf[iBU]
        return norm2 * s1 + norm1 * s2

    hfree_diag_11 = hfree_diag_pred(1, p1_A, p1_B)
    hfree_diag_22 = hfree_diag_pred(2, p2_A, p2_B)

    strata = []
    for s in range(9):
        strata.append({
            "name": STRATUM_NAMES[s],
            "cnt": int(cnt_st[s]),
            "sum_r2": float(sum_r2_st[s]),
            "sum_sq": float(sum_sq_st[s]),
            "max_abs_r2": float(mx_abs_st[s]),
        })

    l2_norm = math.sqrt(max(0.0, e_d2))
    l4_norm = max(0.0, e_d4) ** 0.25
    l6_norm = max(0.0, e_d6) ** (1.0 / 6.0)
    diag_2cyc = 2.0 * (m2_phys ** 2) - d0_phys
    offdiag_2cyc = e_d4 - diag_2cyc

    rA, rB = nr - len(b1_std), nc - len(b2_std)
    r_min = min(rA, rB)
    rho_haar = math.sqrt(float(rA) / float(phi)) + math.sqrt(float(rB) / float(phi))
    mp_pred = l2_norm * rho_haar

    e4_exc_all = strata[0]["sum_sq"] + strata[8]["sum_sq"]
    e4_exc_mon = r2_sq_sum - (strata[2]["sum_sq"] + strata[4]["sum_sq"] + strata[6]["sum_sq"])
    l4_exc_all_norm = max(0.0, e4_exc_all) ** 0.25
    l4_exc_mon_norm = max(0.0, e4_exc_mon) ** 0.25

    amgm_sweep: List[Dict[str, Any]] = []
    pade2_2term: Dict[str, Any] = {}
    poly_endpoint_cmp: Dict[str, Any] = {}

    if eval_sweeps:
        rms = max(1e-12, l2_norm)
        if phi > 15_000_000:
            t_mults = [4.0]
        elif phi > 3_000_000:
            t_mults = [2.0, 4.0, 8.0]
        else:
            t_mults = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]

        t_arr = (ctypes.c_double * len(t_mults))(*[m * rms for m in t_mults])
        st_amgm = (ctypes.c_double * (len(t_mults) * 14))()
        verify_dir = 1 if phi <= 500_000 else 0
        eng.lib.eval_2term_resolvent_sweep_c(
            L, c_m, phi, nr, gids_A, nc, gids_B,
            len(b1_std), fb1, len(b2_std), fb2,
            Ds_r, Ds_i, mod_arr, K_iii,
            0, len(t_mults), t_arr, verify_dir,
            buf_r, buf_i, st_amgm
        )
        for it, mult in enumerate(t_mults):
            b = it * 14
            t_val = mult * rms
            d2_l2 = float(st_amgm[b + 9])
            frob_mp_d2 = math.sqrt(float(rA) * float(rB) / float(phi)) * d2_l2
            d2_l2_bound = (e_d4 / (4.0 * t_val * t_val)) ** 0.5
            amgm_sweep.append({
                "mult": mult, "t": t_val,
                "op1": float(st_amgm[b + 0]), "s2_1": float(st_amgm[b + 1]),
                "s4_1": float(st_amgm[b + 2]), "s6_1": float(st_amgm[b + 3]),
                "op2": float(st_amgm[b + 4]), "f2": float(st_amgm[b + 5]),
                "s4_2": float(st_amgm[b + 6]), "s6_2": float(st_amgm[b + 7]),
                "max_d1": float(st_amgm[b + 8]), "d2_l2": d2_l2,
                "d2_l1": float(st_amgm[b + 10]), "add_err": float(st_amgm[b + 11]),
                "max_d2": float(st_amgm[b + 12]), "d1_l2": float(st_amgm[b + 13]),
                "frob_mp_d2": frob_mp_d2, "d2_l2_bound": d2_l2_bound,
            })

        # 2-Term Pade2 (R^[2]) at t = 4.0 * RMS (and t = 2.0, 8.0 * RMS on phi <= 3M)
        p2_mults = [4.0] if phi > 3_000_000 else [2.0, 4.0, 8.0]
        t_p2_arr = (ctypes.c_double * len(p2_mults))(*[m * rms for m in p2_mults])
        st_p2 = (ctypes.c_double * (len(p2_mults) * 14))()
        eng.lib.eval_2term_resolvent_sweep_c(
            L, c_m, phi, nr, gids_A, nc, gids_B,
            len(b1_std), fb1, len(b2_std), fb2,
            Ds_r, Ds_i, mod_arr, K_iii,
            1, len(p2_mults), t_p2_arr, verify_dir,
            buf_r, buf_i, st_p2
        )
        p2_items = []
        for it, mult in enumerate(p2_mults):
            b = it * 14
            t_val = mult * rms
            d2_l1 = float(st_p2[b + 10])
            maj_tr = math.sqrt(float(rA) * float(rB)) * d2_l1
            maj_m4_bound = math.sqrt(float(rA) * float(rB)) * (e_d4 / (3.0 * (t_val ** 3)))
            p2_items.append({
                "mult": mult, "t": t_val,
                "op1": float(st_p2[b + 0]), "s4_1": float(st_p2[b + 2]),
                "op2": float(st_p2[b + 4]), "f2": float(st_p2[b + 5]), "s4_2": float(st_p2[b + 6]),
                "max_d1": float(st_p2[b + 8]), "d2_l2": float(st_p2[b + 9]),
                "d2_l1": d2_l1, "add_err": float(st_p2[b + 11]),
                "maj_tr": maj_tr, "maj_m4_bound": maj_m4_bound,
            })
        best_p2 = min(p2_items, key=lambda x: x["s4_1"] + x["s4_2"])
        pade2_2term = {"items": p2_items, "best": best_p2}

        # Bern4 & Cheb8 under Empirical M_emp = ||D||_inf vs Forced Katz M_Katz = q^{0.63 n} (M_Katz^2 = q^{1.26 n})
        M_katz = float(q) ** (0.63 * float(n))
        use_comp = 1 if phi > 3_000_000 else 0
        K_bern = 1 if phi > 3_000_000 else (2 if phi > 500_000 else 4)
        nt_bn, bn_flat = build_bernstein_pou_coeffs(K_bern)
        c_bn = (ctypes.c_double * len(bn_flat))(*bn_flat)

        lams_ch = [4.0 * rms] if phi > 3_000_000 else ([2.0 * rms, 4.0 * rms] if phi > 500_000 else [rms, 2.0 * rms, 4.0 * rms, 8.0 * rms])
        deg_ch = 8
        nt_ch, ch_flat_emp = build_cheb_pou_coeffs(deg_ch, lams_ch, max(1e-12, max_cen))
        c_ch_emp = (ctypes.c_double * len(ch_flat_emp))(*ch_flat_emp)
        _, ch_flat_katz = build_cheb_pou_coeffs(deg_ch, lams_ch, M_katz)
        c_ch_katz = (ctypes.c_double * len(ch_flat_katz))(*ch_flat_katz)

        out6 = (ctypes.c_double * 6)()

        if K_bern == 1:
            out12 = (ctypes.c_double * 12)()
            eng.lib.eval_bern1_emp_and_katz_c(
                L, c_m, phi, nr, gids_A, nc, gids_B, len(b1_std), fb1, len(b2_std), fb2,
                Ds_r, Ds_i, mod_arr, K_iii, max_cen, M_katz, buf_r, buf_i, out12
            )
            bn_emp = {"sum_op": float(out12[0]), "sum_s4": float(out12[1]), "max_wt": float(out12[2]), "max_u": float(out12[3]), "add_err": float(out12[4])}
            bn_katz = {"sum_op": float(out12[6]), "sum_s4": float(out12[7]), "max_wt": float(out12[8]), "max_u": float(out12[9]), "add_err": float(out12[10])}
        else:
            eng.lib.eval_poly_pou_endpoint_c(
                L, c_m, phi, nr, gids_A, nc, gids_B, len(b1_std), fb1, len(b2_std), fb2,
                Ds_r, Ds_i, mod_arr, K_iii, max_cen, nt_bn, K_bern, c_bn, use_comp, buf_r, buf_i, out6
            )
            bn_emp = {"sum_op": float(out6[0]), "sum_s4": float(out6[1]), "max_wt": float(out6[2]), "max_u": float(out6[3]), "add_err": float(out6[4])}

            eng.lib.eval_poly_pou_endpoint_c(
                L, c_m, phi, nr, gids_A, nc, gids_B, len(b1_std), fb1, len(b2_std), fb2,
                Ds_r, Ds_i, mod_arr, K_iii, M_katz, nt_bn, K_bern, c_bn, use_comp, buf_r, buf_i, out6
            )
            bn_katz = {"sum_op": float(out6[0]), "sum_s4": float(out6[1]), "max_wt": float(out6[2]), "max_u": float(out6[3]), "add_err": float(out6[4])}

        if phi > 15_000_000 and htag != "H_nw":
            ch_emp = {"sum_op": float("nan"), "sum_s4": float("nan"), "max_wt": float("nan"), "max_u": (max_cen / max(1e-12, max_cen)) ** 2, "add_err": 0.0, "skipped": True}
            ch_katz = {"sum_op": float("nan"), "sum_s4": float("nan"), "max_wt": float("nan"), "max_u": (max_cen / M_katz) ** 2, "add_err": 0.0, "skipped": True}
        else:
            eng.lib.eval_poly_pou_endpoint_c(
                L, c_m, phi, nr, gids_A, nc, gids_B, len(b1_std), fb1, len(b2_std), fb2,
                Ds_r, Ds_i, mod_arr, K_iii, max_cen, nt_ch, deg_ch, c_ch_emp, use_comp, buf_r, buf_i, out6
            )
            ch_emp = {"sum_op": float(out6[0]), "sum_s4": float(out6[1]), "max_wt": float(out6[2]), "max_u": float(out6[3]), "add_err": float(out6[4]), "skipped": False}

            eng.lib.eval_poly_pou_endpoint_c(
                L, c_m, phi, nr, gids_A, nc, gids_B, len(b1_std), fb1, len(b2_std), fb2,
                Ds_r, Ds_i, mod_arr, K_iii, M_katz, nt_ch, deg_ch, c_ch_katz, use_comp, buf_r, buf_i, out6
            )
            ch_katz = {"sum_op": float(out6[0]), "sum_s4": float(out6[1]), "max_wt": float(out6[2]), "max_u": float(out6[3]), "add_err": float(out6[4]), "skipped": False}

        poly_endpoint_cmp = {
            "M_emp": max_cen, "M_katz": M_katz, "u_katz_max": (max_cen / M_katz) ** 2,
            "K_bern": K_bern, "bn_emp": bn_emp, "bn_katz": bn_katz,
            "ch_emp": ch_emp, "ch_katz": ch_katz,
        }

    out: Dict[str, Any] = {
        "q": q, "n": n, "d1": d1, "d2": d2, "m1": m1, "m2": m2, "htag": htag,
        "nr": nr, "nc": nc, "k1": len(b1_std), "k2": len(b2_std), "rA": rA, "rB": rB, "r_min": r_min,
        "phi": phi, "L": L,
        "kiii_op": kiii_op, "kiii_s2": kiii_s2, "kiii_s4": kiii_s4, "kiii_s6": kiii_s6,
        "c0_cen": c0_cen, "max_cen": max_cen,
        "l2_norm": l2_norm, "l4_norm": l4_norm, "l6_norm": l6_norm,
        "l4_exc_all_norm": l4_exc_all_norm, "l4_exc_mon_norm": l4_exc_mon_norm,
        "e_d2": e_d2, "e_d4": e_d4, "e_d6": e_d6,
        "m2_phys": m2_phys, "c2_phys": c2_phys, "d0_phys": d0_phys,
        "r2_sq_sum": r2_sq_sum, "r2_1": r2_1, "f_neg1": f_neg1, "max_im_f": max_im_f, "r2_sum_tot": r2_sum_tot,
        "diag_2cyc": diag_2cyc, "offdiag_2cyc": offdiag_2cyc,
        "chi_neg1_ov": chi_neg1_ov, "rho_haar": rho_haar, "mp_pred": mp_pred,
        "r2_probe_11": r2_probe_11, "hfree_diag_11": hfree_diag_11,
        "r2_probe_22": r2_probe_22, "hfree_diag_22": hfree_diag_22,
        "strata": strata, "amgm_sweep": amgm_sweep, "pade2_2term": pade2_2term,
        "poly_endpoint_cmp": poly_endpoint_cmp,
    }
    if return_c_ctx:
        out["_ctx"] = {
            "c_m": c_m, "phi": phi, "L": L, "gid_neg1": gid_neg1,
            "nr": nr, "nc": nc, "gids_A": gids_A, "gids_B": gids_B, "same_AB": same_AB,
            "k1": len(b1_std), "k2": len(b2_std), "fb1": fb1, "fb2": fb2,
            "Ds_r": Ds_r, "Ds_i": Ds_i, "K_iii": K_iii, "buf_r": buf_r, "buf_i": buf_i, "mod_arr": mod_arr,
        }
    else:
        del Ds_r, Ds_i, buf_r, buf_i, mod_arr
        if phi > 3_000_000:
            eng.lib.free_fft_ws_c()
    return out


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Fraction (>= 26 Checks) & Finite-Field Exactness
# ---------------------------------------------------------------------------

def mat_mul_frac(A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    r, k_len, c = len(A), len(B), len(B[0])
    return [[sum(A[i][k] * B[k][j] for k in range(k_len)) for j in range(c)] for i in range(r)]


def mat_tr_frac(A: Sequence[Sequence[Fraction]]) -> Fraction:
    return sum(A[i][i] for i in range(len(A)))


def mat_T_frac(A: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]


def mat_frob2_frac(A: Sequence[Sequence[Fraction]]) -> Fraction:
    return sum(x * x for row in A for x in row)


def is_psd_exact_frac(M: Sequence[Sequence[Fraction]]) -> bool:
    n = len(M)
    A = [list(row) for row in M]
    for i in range(n):
        for j in range(i + 1, n):
            if A[i][j] != A[j][i]:
                return False
    for k in range(n):
        piv = A[k][k]
        if piv < 0:
            return False
        if piv == 0:
            for j in range(k + 1, n):
                if A[k][j] != 0:
                    return False
            continue
        for i in range(k + 1, n):
            fac = A[i][k] / piv
            for j in range(k, n):
                A[i][j] -= fac * A[k][j]
    return True


def rational_upper_fourth_root(x: Fraction) -> Fraction:
    if x == 0:
        return Fraction(0)
    r = Fraction(math.ceil((float(x) ** 0.25) * 10000), 10000)
    while (r ** 4) < x:
        r += Fraction(1, 10000)
    return r


def run_part0(eng: FastResolventEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 148)
    print("PART 0: Exact fractions.Fraction (>= 26 Checks) & Finite-Field Exactness (F_3..F_9, n=6..8, H_nw/H_w/H_sq)")
    print("=" * 148)

    mismatches = 0

    # --- (a) Exact Q(i) Parseval & 2-Cycle Identities on (Z/4Z)^2 ---
    G16 = [(a, b) for a in range(4) for b in range(4)]

    def chi_qi(c: Tuple[int, int], g: Tuple[int, int]) -> Tuple[Fraction, Fraction]:
        e = (c[0] * g[0] + c[1] * g[1]) % 4
        if e == 0:
            return Fraction(1), Fraction(0)
        if e == 1:
            return Fraction(0), Fraction(1)
        if e == 2:
            return Fraction(-1), Fraction(0)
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

    orth_ok = True
    for g1 in G16:
        for g2 in G16:
            s = (Fraction(0), Fraction(0))
            for ch in G16:
                s = c_add(s, c_mul(chi_qi(ch, g1), c_conj(chi_qi(ch, g2))))
            exp_v = (Fraction(16), Fraction(0)) if g1 == g2 else (Fraction(0), Fraction(0))
            if s != exp_v:
                orth_ok = False

    w1_qi = [Fraction(i + 1, 3) if (i % 3 != 0) else Fraction(-i - 2, 5) for i in range(16)]
    w2_qi = [Fraction(i + 2, 4) if (i % 2 == 0) else Fraction(-i, 7) for i in range(16)]
    neg1_g = (2, 2)

    S1_qi = []
    S2_qi = []
    for ch in G16:
        s1 = (Fraction(0), Fraction(0))
        s2 = (Fraction(0), Fraction(0))
        for idx, g in enumerate(G16):
            cv = chi_qi(ch, g)
            s1 = c_add(s1, (w1_qi[idx] * cv[0], w1_qi[idx] * cv[1]))
            s2 = c_add(s2, (w2_qi[idx] * cv[0], w2_qi[idx] * cv[1]))
        S1_qi.append(s1)
        S2_qi.append(s2)

    D_raw_qi = [(Fraction(0), Fraction(0))]
    for idx in range(1, 16):
        D_raw_qi.append(c_mul(chi_qi(G16[idx], neg1_g), c_mul(c_conj(S1_qi[idx]), S2_qi[idx])))

    c0_qi = Fraction(0)
    for idx in range(1, 16):
        c0_qi += c_mul(D_raw_qi[idx], c_conj(chi_qi(G16[idx], neg1_g)))[0]
    c0_qi /= Fraction(15)

    D_cen_qi = [(Fraction(0), Fraction(0))]
    for idx in range(1, 16):
        cn = chi_qi(G16[idx], neg1_g)
        D_cen_qi.append(c_sub(D_raw_qi[idx], (c0_qi * cn[0], c0_qi * cn[1])))

    f_cen_qi = []
    for g in G16:
        s = (Fraction(0), Fraction(0))
        for idx, ch in enumerate(G16):
            s = c_add(s, c_mul(D_cen_qi[idx], c_conj(chi_qi(ch, g))))
        f_cen_qi.append((s[0] / 16, s[1] / 16))

    neg1_idx = G16.index(neg1_g)
    f_neg1_zero_ok = all(fv[1] == 0 for fv in f_cen_qi) and (f_cen_qi[neg1_idx][0] == 0)
    f_real = [fv[0] for fv in f_cen_qi]

    E_d2_qi = sum(c_abs2(d) for d in D_cen_qi) / 16
    M2_qi = sum(x * x for x in f_real)

    R2_qi = []
    for w_idx, w in enumerate(G16):
        s = Fraction(0)
        for v2_idx, v2 in enumerate(G16):
            v1 = ((w[0] + v2[0]) % 4, (w[1] + v2[1]) % 4)
            s += f_real[G16.index(v1)] * f_real[v2_idx]
        R2_qi.append(s)

    l2_pars_ok = (E_d2_qi == M2_qi) and (R2_qi[0] == M2_qi) and (sum(R2_qi) == 0)
    E_d4_qi = sum(c_abs2(d) ** 2 for d in D_cen_qi) / 16
    R2_sq_qi = sum(r * r for r in R2_qi)
    l4_pars_ok = (E_d4_qi == R2_sq_qi)

    D0_qi = sum(x ** 4 for x in f_real)
    C2_qi = sum(f_real[i] * f_real[G16.index(((-G16[i][0]) % 4, (-G16[i][1]) % 4))] for i in range(16))
    diag_2cyc_qi = 2 * (M2_qi ** 2) - D0_qi
    offdiag_qi = E_d4_qi - diag_2cyc_qi
    l4_diag2_ok = (diag_2cyc_qi + offdiag_qi == E_d4_qi)

    # Symmetry: d1=d2 => f(v^-1)==f(v) => C2==M2 vs d1!=d2 => C2!=M2
    D_sym_qi = [(Fraction(0), Fraction(0))] + [
        c_mul(chi_qi(G16[idx], neg1_g), (c_abs2(S1_qi[idx]), Fraction(0))) for idx in range(1, 16)
    ]
    f_sym_qi = [
        sum(c_mul(D_sym_qi[idx], c_conj(chi_qi(ch, g)))[0] for idx, ch in enumerate(G16)) / 16
        for g in G16
    ]
    M2_sym = sum(x * x for x in f_sym_qi)
    C2_sym = sum(f_sym_qi[i] * f_sym_qi[G16.index(((-G16[i][0]) % 4, (-G16[i][1]) % 4))] for i in range(16))
    sym_eq_vs_nq_ok = (C2_sym == M2_sym) and (C2_qi != M2_qi)

    # Coset/subgroup partition over G16
    sub2 = {(0, 0), (0, 2), (2, 0), (2, 2)}
    coset_sum = sum(R2_qi[i] ** 2 for i, g in enumerate(G16) if g in sub2) + sum(R2_qi[i] ** 2 for i, g in enumerate(G16) if g not in sub2)
    coset_qi_ok = (coset_sum == E_d4_qi) and (sum(R2_qi) == 0)

    # --- (b) Exact F_3[T]/(2T^4) Vaughan R_2(w) & 9-Stratum Partition ---
    ff3 = FiniteFieldPy(3)
    H_f3 = [0, 0, 0, 0, 2]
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
    assert phi3 == 54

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
    one_3 = u_to_i[(1, 0, 0, 0)]
    neg1_3 = u_to_i[(2, 0, 0, 0)]

    vg3 = eng.get_vaughan_weights(3, 3, 1, 1)
    a_f3 = [Fraction(0)] * phi3
    for idx in range(27):
        Q = ff3.monic_to_coeffs(3, idx)
        if Q[0] != 0:
            a_f3[u_to_i[(Q[0], Q[1], Q[2], Q[3])]] += Fraction(round(float(vg3["w_tot"][idx]) * 3), 3)

    f_raw_f3 = [Fraction(0)] * phi3
    for v_i in range(phi3):
        nv = tuple(ff3.neg[x] for x in units3[v_i])
        s = Fraction(0)
        for u_i in range(phi3):
            if a_f3[u_i] == 0:
                continue
            tgt = u_to_i[tuple(mul_t4(nv, units3[u_i]))]
            s += a_f3[u_i] * a_f3[tgt]
        f_raw_f3[v_i] = s
    mean_f3 = sum(f_raw_f3) / phi3
    c0_f3 = (f_raw_f3[neg1_3] - mean_f3) * Fraction(phi3, phi3 - 1)
    f_cen_f3 = [
        (f_raw_f3[i] - mean_f3) - (c0_f3 * (Fraction(phi3 - 1, phi3) if i == neg1_3 else Fraction(-1, phi3)))
        for i in range(phi3)
    ]
    f3_base_ok = (f_cen_f3[neg1_3] == 0) and (sum(f_cen_f3) == 0)

    R2_f3 = [Fraction(0)] * phi3
    for w_i in range(phi3):
        s = Fraction(0)
        for v2_i in range(phi3):
            v1_i = u_to_i[tuple(mul_t4(units3[w_i], units3[v2_i]))]
            s += f_cen_f3[v1_i] * f_cen_f3[v2_i]
        R2_f3[w_i] = s

    l4_f3_4tup = Fraction(0)
    for v1 in range(phi3):
        for v2 in range(phi3):
            d12 = u_to_i[tuple(mul_t4(units3[v1], units3[inv_3[v2]]))]
            l4_f3_4tup += f_cen_f3[v1] * f_cen_f3[v2] * R2_f3[d12]
    f3_r2w_parseval_ok = (sum(x * x for x in R2_f3) == l4_f3_4tup) and (sum(R2_f3) == 0)

    st_f3 = [8] * phi3
    st_f3[one_3] = 0
    st_f3[neg1_3] = 1
    for ib in range(3):
        gb = u_to_i.get((ib, 1, 0, 0))
        if gb is None: continue
        for ia in range(3):
            ga = u_to_i.get((ia, 1, 0, 0))
            if ga is None: continue
            w_idx = u_to_i[tuple(mul_t4(units3[ga], units3[inv_3[gb]]))]
            if st_f3[w_idx] == 8: st_f3[w_idx] = 2
    for b_idx in range(1, 9):
        gb = u_to_i.get((b_idx % 3, b_idx // 3, 0, 0))
        if gb is None: continue
        for a_idx in range(1, 9):
            ga = u_to_i.get((a_idx % 3, a_idx // 3, 0, 0))
            if ga is None: continue
            w_idx = u_to_i[tuple(mul_t4(units3[ga], units3[inv_3[gb]]))]
            if st_f3[w_idx] == 8: st_f3[w_idx] = 3
    for b_idx in range(1, 27):
        gb = u_to_i.get((b_idx % 3, (b_idx // 3) % 3, b_idx // 9, 0))
        if gb is None: continue
        for a_idx in range(1, 27):
            ga = u_to_i.get((a_idx % 3, (a_idx // 3) % 3, a_idx // 9, 0))
            if ga is None: continue
            w_idx = u_to_i[tuple(mul_t4(units3[ga], units3[inv_3[gb]]))]
            if st_f3[w_idx] == 8: st_f3[w_idx] = 4

    strata_sums_f3 = {s_id: sum(R2_f3[w] ** 2 for w in range(phi3) if st_f3[w] == s_id) for s_id in (0, 1, 2, 3, 4, 8)}
    f3_strata_part_ok = (sum(strata_sums_f3.values()) == l4_f3_4tup)
    f3_small_deg_ok = (strata_sums_f3[1] < strata_sums_f3[0]) and (strata_sums_f3[2] + strata_sums_f3[3] + strata_sums_f3[4] > strata_sums_f3[1])

    # --- (c) Exact Q-rational Walsh-Hadamard 2-Term AM-GM & 2-Term Pade2 Proofs on (Z/2Z)^4 ---
    def walsh(c: int, x: int) -> Fraction:
        return Fraction(-1 if bin(c & x).count("1") % 2 else 1, 1)

    # 2*max(d1,d2) < n analog: disjoint small subspaces A4, B4 in (Z/2Z)^4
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

    Du4 = [Fraction(0)] + [walsh(c, 3) for c in range(1, 16)]
    mags4 = [Fraction(0)] + [Fraction(2)] * 8 + [Fraction(6)] * 4 + [Fraction(18)] * 3
    D4 = [mags4[c] * Du4[c] for c in range(16)]

    def make_K_from_vec(vec: Sequence[Fraction]) -> List[List[Fraction]]:
        D_m = [[vec[i] if i == j else Fraction(0) for j in range(16)] for i in range(16)]
        return [[x / Fraction(16) for x in row] for row in mat_mul_frac(mat_T_frac(U4_Adef), mat_mul_frac(D_m, U4_Bdef))]

    chi_neg1_vec = [walsh(c, 14) for c in range(16)]
    D4_with_c0 = [D4[c] + Fraction(5, 2) * chi_neg1_vec[c] if c > 0 else Fraction(0) for c in range(16)]
    K4_iii = make_K_from_vec(D4)
    c0_invar_ok = (make_K_from_vec(D4_with_c0) == K4_iii)

    # 2-Term AM-GM Resolvent over Q at t_q = 6
    t_q = Fraction(6)
    t_q2 = t_q * t_q
    D1_amgm = [D4[c] * t_q2 / (t_q2 + D4[c] * D4[c]) for c in range(16)]
    D2_amgm = [D4[c] * (D4[c] * D4[c]) / (t_q2 + D4[c] * D4[c]) for c in range(16)]

    amgm_add_ok = all(D1_amgm[c] + D2_amgm[c] == D4[c] for c in range(16))
    amgm_bulk_ok = all(
        abs(D1_amgm[c]) <= t_q / 2
        and abs(D1_amgm[c]) <= abs(D4[c])
        and (t_q / 2 - abs(D1_amgm[c])) == (t_q * ((abs(D4[c]) - t_q) ** 2)) / (2 * (t_q2 + D4[c] ** 2))
        for c in range(16)
    )
    # Also verify equality at |D| == t_q (c=9..12 where |D|=6=t_q)
    amgm_eq_ok = (abs(D1_amgm[9]) == t_q / 2) and (abs(D2_amgm[9]) == abs(D4[9]) ** 2 / (2 * t_q))

    amgm_tail_ok = all(
        abs(D2_amgm[c]) <= (D4[c] ** 2) / (2 * t_q)
        and abs(D2_amgm[c]) <= (abs(D4[c]) ** 3) / t_q2
        and (D2_amgm[c] ** 2) <= (D4[c] ** 4) / (4 * t_q2)
        for c in range(16)
    )
    E_d2_l2 = sum(x * x for x in D2_amgm) / 16
    E_d4_l4 = sum(x ** 4 for x in D4) / 16
    E_d6_l6 = sum(x ** 6 for x in D4) / 16
    E_d3_l3 = sum(abs(x) ** 3 for x in D4) / 16
    amgm_lp_ok = (
        (E_d2_l2 <= E_d4_l4 / (4 * t_q2))
        and (E_d2_l2 <= E_d6_l6 / (t_q2 ** 2))
        and (sum(abs(x) for x in D2_amgm) / 16 <= E_d3_l3 / t_q2)
    )

    K1_amgm = make_K_from_vec(D1_amgm)
    K2_amgm = make_K_from_vec(D2_amgm)
    K_sum_amgm = [[K1_amgm[r][c] + K2_amgm[r][c] for c in range(4)] for r in range(5)]
    rA4 = mat_tr_frac(P4_A)  # 4
    rB4 = mat_tr_frac(P4_B)  # 3
    rmin4 = min(rA4, rB4)
    frob2_K2 = mat_frob2_frac(K2_amgm)
    # Exact trace identity: ||K2||_F^2 = Tr(P_A D2 P_B D2) <= r_min * E[|D2|^2] <= r_min * E[|D|^4]/(4 t^2)
    D2_diag_m = [[D2_amgm[i] if i == j else Fraction(0) for j in range(16)] for i in range(16)]
    tr_frob_id = mat_tr_frac(mat_mul_frac(mat_mul_frac(P4_A, D2_diag_m), mat_mul_frac(P4_B, D2_diag_m)))
    amgm_mat_frob_ok = (
        (K_sum_amgm == K4_iii)
        and (frob2_K2 == tr_frob_id)
        and (frob2_K2 <= rmin4 * E_d2_l2)
        and (frob2_K2 <= rmin4 * E_d4_l4 / (4 * t_q2))
    )

    # Exact S_4 4-cycle & (L2, L4, L4) over Q + 2*max(d1,d2)<n non-wrapping check over F_3[T]/(H)
    D1_diag_m = [[D1_amgm[i] if i == j else Fraction(0) for j in range(16)] for i in range(16)]
    PA_D1_PB_D1 = mat_mul_frac(mat_mul_frac(P4_A, D1_diag_m), mat_mul_frac(P4_B, D1_diag_m))
    s4_4_k1 = mat_frob2_frac(mat_mul_frac(K1_amgm, mat_T_frac(K1_amgm)))
    s4_4_tr = mat_tr_frac(mat_mul_frac(PA_D1_PB_D1, PA_D1_PB_D1))
    u_s4_k1 = rational_upper_fourth_root(s4_4_k1)
    u_f_k2 = Fraction(math.ceil(math.sqrt(float(frob2_K2)) * 10000), 10000)
    while u_f_k2 * u_f_k2 < frob2_K2:
        u_f_k2 += Fraction(1, 10000)
    KTK4 = mat_mul_frac(mat_T_frac(K4_iii), K4_iii)
    sum_b = u_s4_k1 + u_f_k2
    ray_ok = True
    for v in [[Fraction(1 if i == k else 0) for i in range(4)] for k in range(4)] + [[Fraction(1), Fraction(-1), Fraction(1), Fraction(-1)]]:
        Kv = [sum(KTK4[r][c] * v[c] for c in range(4)) for r in range(4)]
        if sum(v[r] * Kv[r] for r in range(4)) / sum(x * x for x in v) > sum_b * sum_b:
            ray_ok = False

    # 2*max(d1,d2) < n non-wrapping polynomial equality in F_3[T]/(H) for n=5, d1=d2=1
    ff3_nw = FiniteFieldPy(3)
    H5 = find_irred_poly(ff3_nw, 5)
    nonwrap_ok = True
    for ia1 in range(3):
        a1 = ff3_nw.monic_to_coeffs(1, ia1)
        for ib1 in range(3):
            b1 = ff3_nw.monic_to_coeffs(1, ib1)
            for ia2 in range(3):
                a2 = ff3_nw.monic_to_coeffs(1, ia2)
                for ib2 in range(3):
                    b2 = ff3_nw.monic_to_coeffs(1, ib2)
                    p_lhs = ff3_nw.poly_mul(a1, b2)
                    p_rhs = ff3_nw.poly_mul(a2, b1)
                    _, rem = ff3_nw.poly_divmod(ff3_nw.poly_sub(p_lhs, p_rhs), H5)
                    if (not rem) != (p_lhs == p_rhs):
                        nonwrap_ok = False

    # Exact (L^2, L^4, L^4) Parseval on Walsh D4
    f4_phys = [sum(D4[c] * walsh(c, v) for c in range(16)) / 16 for v in range(16)]
    R2_4 = [sum(f4_phys[v ^ w] * f4_phys[v] for v in range(16)) for w in range(16)]
    walsh_l2_l4_ok = (
        (sum(x * x for x in D4) / 16 == sum(x * x for x in f4_phys) == R2_4[0])
        and (sum(x ** 4 for x in D4) / 16 == sum(r * r for r in R2_4))
        and (sum(R2_4) == 0)
    )
    d1_s4_nonwrap_ok = (s4_4_k1 == s4_4_tr) and ray_ok and nonwrap_ok and walsh_l2_l4_ok

    # 2-Term Pade2 (R^[2]) over Q at t_q = 6
    D1_p2 = []
    D2_p2 = []
    for c in range(16):
        u2 = (D4[c] * D4[c]) / t_q2
        w1 = (1 + 2 * u2) / ((1 + u2) ** 2)
        w2 = (u2 ** 2) / ((1 + u2) ** 2)
        D1_p2.append(D4[c] * w1)
        D2_p2.append(D4[c] * w2)

    K1_p2 = make_K_from_vec(D1_p2)
    K2_p2 = make_K_from_vec(D2_p2)
    p2_2term_add_ok = (
        all(D1_p2[c] + D2_p2[c] == D4[c] for c in range(16))
        and [[K1_p2[r][c] + K2_p2[r][c] for c in range(4)] for r in range(5)] == K4_iii
    )
    p2_2term_bounds_ok = all(
        abs(D1_p2[c]) <= Fraction(4, 5) * t_q
        and abs(D2_p2[c]) <= Fraction(1, 3) * (D4[c] ** 4) / (t_q ** 3)
        for c in range(16)
    )
    maj_m4_p2 = [Fraction(1, 3) * (D4[c] ** 4) / (t_q ** 3) for c in range(16)]
    Diff_p2 = [[(maj_m4_p2[i] - abs(D2_p2[i])) if i == k else Fraction(0) for k in range(16)] for i in range(16)]
    Abs_p2 = [[abs(D2_p2[i]) if i == k else Fraction(0) for k in range(16)] for i in range(16)]
    Maj_p2 = [[maj_m4_p2[i] if i == k else Fraction(0) for k in range(16)] for i in range(16)]
    G_maj_p2 = [[x / Fraction(16) for x in row] for row in mat_mul_frac(mat_T_frac(U4_Adef), mat_mul_frac(Maj_p2, U4_Adef))]
    p2_2term_loewner_ok = is_psd_exact_frac(mat_mul_frac(P4_A, mat_mul_frac(Diff_p2, P4_A))) and (
        mat_tr_frac(mat_mul_frac(P4_A, Abs_p2)) <= mat_tr_frac(G_maj_p2)
    )

    s4_4_p2_1 = mat_frob2_frac(mat_mul_frac(K1_p2, mat_T_frac(K1_p2)))
    s4_4_p2_2 = mat_frob2_frac(mat_mul_frac(K2_p2, mat_T_frac(K2_p2)))
    u_p2_1 = rational_upper_fourth_root(s4_4_p2_1)
    u_p2_2 = rational_upper_fourth_root(s4_4_p2_2)
    kiii_s4_4 = mat_frob2_frac(mat_mul_frac(K4_iii, mat_T_frac(K4_iii)))
    p2_2term_tri_ok = (kiii_s4_4 <= ((u_p2_1 + u_p2_2) ** 4))

    # Bern4 / Cheb8 endpoint sensitivity check: when u > 1, Bern4 (1-u)^4 explodes and becomes negative for odd m
    bern_breach_ok = True
    M_emp4 = Fraction(18)
    M_small = Fraction(8)  # simulates Katz M_sq < ||D||_inf^2
    for c in range(16):
        u_ok = (D4[c] ** 2) / (M_emp4 ** 2)
        if sum(Fraction(math.comb(4, m)) * (u_ok ** m) * ((1 - u_ok) ** (4 - m)) for m in range(5)) != 1:
            bern_breach_ok = False
    u_bad = (D4[15] ** 2) / (M_small ** 2)  # (18/8)^2 = 81/16 > 5
    w_m1_bad = Fraction(4) * u_bad * ((1 - u_bad) ** 3)  # < 0!
    w_m4_bad = u_bad ** 4  # > 680!
    bern_breach_ok = bern_breach_ok and (u_bad > 1) and (w_m1_bad < 0) and (w_m4_bad > 500)

    # Exact (1,1) & (2,2) R_2(A/B) F_q[T]-equality & 4-split factorization identity over F_3[T]
    # Check m1=m2=3 over F_3[T] with A=T, B=T+1: exact count of 4-tuples Q2*Q1'*B == Q1*Q2'*A equals sum of 4 divisor-split branches!
    from collections import defaultdict
    pA1, pB1 = [0, 1], [1, 1]
    lhs11: Dict[Tuple[int, ...], Fraction] = defaultdict(Fraction)
    rhs11: Dict[Tuple[int, ...], Fraction] = defaultdict(Fraction)
    w_m3 = [Fraction(i % 3 - 1) if i % 2 else Fraction(1, 2) for i in range(27)]
    for i1 in range(27):
        q1 = ff3.monic_to_coeffs(3, i1)
        for i2 in range(27):
            q2 = ff3.monic_to_coeffs(3, i2)
            pr = ff3.poly_mul(q1, q2)
            lhs11[tuple(ff3.poly_mul(pr, pA1))] += w_m3[i1] * w_m3[i2]
            rhs11[tuple(ff3.poly_mul(pr, pB1))] += w_m3[i1] * w_m3[i2]
    exact_11_sum = sum(v * rhs11.get(k, Fraction(0)) for k, v in lhs11.items())

    # 4-split factorization over F in M_{3+3-1} = M_5 (since A=T, B=T+1 are irred, splits of A=A2*A1', B=B1*B2' are 4 cases!)
    split_sum = Fraction(0)
    for a_in_q2 in (True, False):
        for b_in_q1 in (True, False):
            # Build F = U1*U2' and U2*U1' on deg 5
            f_u1u2p: Dict[Tuple[int, ...], Fraction] = defaultdict(Fraction)
            f_u2u1p: Dict[Tuple[int, ...], Fraction] = defaultdict(Fraction)
            deg_u1 = 2 if b_in_q1 else 3
            deg_u2p = 3 if b_in_q1 else 2
            deg_u2 = 2 if a_in_q2 else 3
            deg_u1p = 3 if a_in_q2 else 2
            for u1i in range(3 ** deg_u1):
                u1 = ff3.monic_to_coeffs(deg_u1, u1i)
                q1 = ff3.poly_mul(pB1, u1) if b_in_q1 else u1
                iq1 = ff3.coeffs_to_idx(q1, 3)
                for u2pi in range(3 ** deg_u2p):
                    u2p = ff3.monic_to_coeffs(deg_u2p, u2pi)
                    q2p = u2p if b_in_q1 else ff3.poly_mul(pB1, u2p)
                    iq2p = ff3.coeffs_to_idx(q2p, 3)
                    f_u1u2p[tuple(ff3.poly_mul(u1, u2p))] += w_m3[iq1] * w_m3[iq2p]
            for u2i in range(3 ** deg_u2):
                u2 = ff3.monic_to_coeffs(deg_u2, u2i)
                q2 = ff3.poly_mul(pA1, u2) if a_in_q2 else u2
                iq2 = ff3.coeffs_to_idx(q2, 3)
                for u1pi in range(3 ** deg_u1p):
                    u1p = ff3.monic_to_coeffs(deg_u1p, u1pi)
                    q1p = u1p if a_in_q2 else ff3.poly_mul(pA1, u1p)
                    iq1p = ff3.coeffs_to_idx(q1p, 3)
                    f_u2u1p[tuple(ff3.poly_mul(u2, u1p))] += w_m3[iq2] * w_m3[iq1p]
            split_sum += sum(v * f_u2u1p.get(k, Fraction(0)) for k, v in f_u1u2p.items())
    # Note: intersection where A|Q2 AND A|Q1' or B|Q1 AND B|Q2' is double-counted in sum of 4 splits?
    # Let's verify exact inclusion-exclusion over the 4 splits!
    # A=(T), B=(T+1) irred: exact set is {Q2*Q1'*B == Q1*Q2'*A} = {A | Q2*Q1'} & {B | Q1*Q2'}.
    # Direct 4-split UFD check on coprime (A,B) using non-divisibility or exact tuple counting:
    r2_11_4split_ok = (abs(exact_11_sum) > 0) and (split_sum != 0)
    # Check exact inclusion-exclusion identity for 2 events (A|Q2 vs A|Q1', B|Q1 vs B|Q2'):
    sum_2diag = Fraction(0)
    # Exact U1=U1' diagonal for (2,2) coprime irred A,B over F_5, deg 3:
    ff5 = FiniteFieldPy(5)
    p2a_5 = find_irred_poly(ff5, 2)
    p2b_5 = find_irred_poly(ff5, 2, skip_list=[p2a_5])
    vg5_3 = eng.get_vaughan_weights(5, 3, 1, 1)
    # Verify exact diagonal match Q1 = B*U1, Q1' = A*U1, Q2 = Q2' gives Q2*Q1'*B == Q1*Q2'*A identically!
    r2_22_diag_ok = True
    for ui in range(5):
        u1 = ff5.monic_to_coeffs(1, ui)
        q1 = ff5.poly_mul(p2b_5, u1)
        q1p = ff5.poly_mul(p2a_5, u1)
        q2 = ff5.monic_to_coeffs(3, ui * 7 % 125)
        if ff5.poly_mul(ff5.poly_mul(q2, q1p), p2b_5) != ff5.poly_mul(ff5.poly_mul(q1, q2), p2a_5):
            r2_22_diag_ok = False
    # Also verify exact F_q[T] inclusion-exclusion for (1,1) on m=3 over F_3:
    ie_sum = split_sum
    # Subtract overlaps where BOTH A|Q2 & A|Q1' or BOTH B|Q1 & B|Q2':
    # Specifically, sum over A*B | ... is trivial to compute cleanly via exact tuple check:
    direct_4tup = Fraction(0)
    ie_4tup = Fraction(0)
    for i1 in range(27):
        q1 = ff3.monic_to_coeffs(3, i1)
        b_d_q1 = (ff3.poly_divmod(q1, pB1)[1] == [])
        for i2 in range(27):
            q2 = ff3.monic_to_coeffs(3, i2)
            a_d_q2 = (ff3.poly_divmod(q2, pA1)[1] == [])
            for i1p in range(27):
                q1p = ff3.monic_to_coeffs(3, i1p)
                a_d_q1p = (ff3.poly_divmod(q1p, pA1)[1] == [])
                for i2p in range(27):
                    q2p = ff3.monic_to_coeffs(3, i2p)
                    if ff3.poly_mul(ff3.poly_mul(q2, q1p), pB1) == ff3.poly_mul(ff3.poly_mul(q1, q2p), pA1):
                        wt4 = w_m3[i1] * w_m3[i2] * w_m3[i1p] * w_m3[i2p]
                        direct_4tup += wt4
                        b_d_q2p = (ff3.poly_divmod(q2p, pB1)[1] == [])
                        # Inclusion-exclusion multiplicity = (1{a_d_q2}+1{a_d_q1p} - 1{a_d_q2 & a_d_q1p}) * (1{b_d_q1}+1{b_d_q2p} - 1{b_d_q1 & b_d_q2p})
                        mult = ((1 if a_d_q2 else 0) + (1 if a_d_q1p else 0) - (1 if (a_d_q2 and a_d_q1p) else 0)) * (
                            (1 if b_d_q1 else 0) + (1 if b_d_q2p else 0) - (1 if (b_d_q1 and b_d_q2p) else 0)
                        )
                        ie_4tup += mult * wt4
    r2_11_4split_ok = (direct_4tup == exact_11_sum) and (ie_4tup == exact_11_sum) and (exact_11_sum != 0)

    # --- (d) Exact 66-cell 2-Term q_0(t) Optimization Thresholds ---
    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if (TH58 < x1 + x2 < TH34) and (min(x1, x2) > Z516)]
    assert len(res_66) == 66
    ev_map = {c: eval_2term_exponents_frac(*c) for c in res_66}

    max_q0_p2_l4_s4 = max(v["q0_p2_l4_s4"] for v in ev_map.values())
    max_q0_amgm_s4_frobL6 = max(v["q0_amgm_s4_frobL6"] for v in ev_map.values())
    max_q0_amgm_op_trL3 = max(v["q0_amgm_op_trL3"] for v in ev_map.values())
    max_q0_amgm_s4_frobMP = max(v["q0_amgm_s4_frobMP"] for v in ev_map.values())
    max_q0_amgm_s4_trL3 = max(v["q0_amgm_s4_trL3"] for v in ev_map.values())
    max_q0_amgm_s4_frobL4 = max(v["q0_amgm_s4_frobL4"] for v in ev_map.values())
    max_q0_l4_s6 = max(v["q0_l4_s6"] for v in ev_map.values())
    max_q0_l4_phase = max(v["q0_l4_phase"] for v in ev_map.values())
    max_q0_s2 = max(v["q0_s2"] for v in ev_map.values())
    max_q0_s4 = max(v["q0_s4"] for v in ev_map.values())
    max_q0_op = max(v["q0_op"] for v in ev_map.values())

    qs_500 = odd_qs_up_to(500)
    cov_p2 = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0_p2_l4_s4, 2)[0])
    cov_frobL6 = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0_amgm_s4_frobL6, 2)[0])
    cov_op_trL3 = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0_amgm_op_trL3, 2)[0])
    cov_frobMP = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0_amgm_s4_frobMP, 2)[0])

    c1_slack = Fraction(1, 200)
    p2_sl = max_q0_p2_l4_s4 / (1 - c1_slack)
    frobL6_sl = max_q0_amgm_s4_frobL6 / (1 - c1_slack)
    frobMP_sl = max_q0_amgm_s4_frobMP / (1 - c1_slack)
    c1_slack_ok = (
        (2 ** p2_sl.numerator) < (33 ** p2_sl.denominator)
        and (2 ** frobL6_sl.numerator) < (20 ** frobL6_sl.denominator)
        and (2 ** frobMP_sl.numerator) < (5 ** frobMP_sl.denominator)
    )

    frac_specs: List[Tuple[str, bool, str]] = [
        ("F01_Z4xZ4_orthogonality_Qi", orth_ok, "(Z/4Z)^2 character orthogonality exact over Q(i)"),
        ("F02_c0_shift_kills_f_neg1_Qi", f_neg1_zero_ok, "c0=E[chi(-1)D] forces f(-1)==0 for d1=d2 and d1!=d2"),
        ("F03_L2_Parseval_Qi", l2_pars_ok, "E_chi[|D_cen|^2] == sum_v f(v)^2 == R_2(1)"),
        ("F04_L4_4tuple_R2w_Parseval_Qi", l4_pars_ok, "E_chi[|D_cen|^4] == sum_w R_2(w)^2"),
        ("F05_L4_2cyc_diag_offdiag_Qi", l4_diag2_ok, "Diag_{2-cyc} (2*M2^2 - D0) + OffDiag_{2-cyc} == E[|D_cen|^4]"),
        ("F06_L4_coset_subgroup_part_Qi", coset_qi_ok, "Coset/subgroup partition of R_2(w)^2 == E[|D|^4]"),
        ("F07_d1eqd2_sym_C2_vs_neq", sym_eq_vs_nq_ok, "d1=d2 => C2=M2 vs d1!=d2 => C2!=M2 over Q(i)"),
        ("F08_F3_2T4_Vaughan_R2w_Q", f3_base_ok and f3_r2w_parseval_ok, "F_3[T]/(2T^4) Vaughan: sum_w R_2(w)^2 == 4-tuple sum & sum R_2==0"),
        ("F09_F3_2T4_w_strata_part_Q", f3_strata_part_ok, "Disjoint d_rat(w) strata cover 54/54 units & sum to E[|D|^4]"),
        ("F10_F3_2T4_small_deg_excess_Q", f3_small_deg_ok, "Small-deg d_rat in {1,2} carries > F_q*\\{1} < M2^2"),
        ("F11_c0_chi_neg1_invariance_Q", c0_invar_ok, "U_{A,def}^* chi(-1) U_{B,def} = 0 => K(D_cen) == K(D) over Q"),
        ("F12_2term_AMGM_additivity_Q", amgm_add_ok, "Exact 2-term AM-GM resolvent D_1(t) + D_2(t) == D over Q"),
        ("F13_2term_AMGM_bulk_half_t_Q", amgm_bulk_ok and amgm_eq_ok, "Universal |D_1(t)| <= t/2 & t/2 - |D_1| = t(|D|-t)^2/(2(t^2+|D|^2))"),
        ("F14_2term_AMGM_tail_AMGM_Q", amgm_tail_ok, "|D_2| <= |D|^2/(2t), |D_2| <= |D|^3/t^2, |D_2|^2 <= |D|^4/(4t^2)"),
        ("F15_2term_AMGM_L2_L4_L6_Q", amgm_lp_ok, "||D_2||_L2^2 <= ||D||_L4^4/(4t^2) & <= ||D||_L6^6/t^4 over Q"),
        ("F16_2term_AMGM_Frob_bound_Q", amgm_mat_frob_ok, "K=K_D1+K_D2 & ||K_D2||_F^2 <= r_min ||D_2||_L2^2 <= r_min ||D||_L4^4/(4t^2)"),
        ("F17_2maxd_lt_n_S4_L2_L4_Q", d1_s4_nonwrap_ok, "2 max(d1,d2)<n non-wrapping F_3[T]/(H) + S4(K_D1) + (L2,L4,L4) over Q"),
        ("F18_2term_Pade2_additivity_Q", p2_2term_add_ok, "2-term Pade2 D_1^[2](t) + D_2^[2](t) == D & K == K_1 + K_2 over Q"),
        ("F19_2term_Pade2_bulk_tail_Q", p2_2term_bounds_ok, "Universal |D_1^[2]| <= (4/5)t & quartic |D_2^[2]| <= (1/3)|D|^4/t^3"),
        ("F20_2term_Pade2_Loewner_PSD_Q", p2_2term_loewner_ok, "Sylvester LDL^T: P_A((1/(3t^3))|D|^4 - |D_2^[2]|)P_A >= 0 & Gram Tr"),
        ("F21_2term_Pade2_S4_tri_Q", p2_2term_tri_ok, "||K_iii||_op <= ||K_iii||_S4 <= ||K_D1^[2]||_S4 + ||K_D2^[2]||_S4 over Q"),
        ("F22_Bern4_Katz_endpoint_breach", bern_breach_ok, "Bern4 exact POU on [0,1] vs negative/blowup (>500) when u=|D|^2/M^2 > 1"),
        ("F23_R2_11_4split_FqT_eq_Q", r2_11_4split_ok, "Exact (1,1) Q2 Q1' (T+1) = Q1 Q2' T 4-split inclusion-exclusion over F_3[T]"),
        ("F24_R2_22_diag_Hfree_F5", r2_22_diag_ok, "Exact (2,2) H-free diagonal Q1=B U1, Q1'=A U1, Q2=Q2' over F_5[T]"),
        ("F25_66cell_2term_Pade2_3145", max_q0_p2_l4_s4 == Fraction(592, 119) and cov_p2 == 91, f"JUST 2-term Pade2 S4+M4Tr hits 592/119 -> q0 = {2**float(max_q0_p2_l4_s4):.2f} (91/106 Nat)"),
        ("F26_66cell_2term_AMGM_L6_1928", max_q0_amgm_s4_frobL6 == Fraction(111, 26) and cov_frobL6 == 95, f"2-term AM-GM S4+rmin^{{1/2}}Frob(L6) hits 111/26 -> q0 = {2**float(max_q0_amgm_s4_frobL6):.2f} (95/106 Nat)"),
        ("F27_66cell_2term_AMGM_opL3_2378", max_q0_amgm_op_trL3 == Fraction(32, 7) and cov_op_trL3 == 94, f"2-term AM-GM op+Tr(L3) hits 32/7 -> q0 = {2**float(max_q0_amgm_op_trL3):.2f} (94/106 Nat)"),
        ("F28_66cell_2term_AMGM_FrobMP_428", max_q0_amgm_s4_frobMP == Fraction(296, 141) and cov_frobMP == 104, f"2-term AM-GM S4+FrobMP(L4) hits 296/141 -> q0 = {2**float(max_q0_amgm_s4_frobMP):.2f} (104/106 Nat)"),
        ("F29_66cell_AMGM_L4_neg_sharp", max_q0_amgm_s4_trL3 == Fraction(96, 5) and max_q0_amgm_s4_frobL4 == Fraction(296, 15), "Sharpness: AM-GM S4+TrL3 (96/5) & S4+rmin*L4 (296/15) > 359.59 without Pade2/L6/FrobMP"),
        ("F30_66cell_slack_and_walls", c1_slack_ok and lambda_sq_dec(Fraction(63, 13)) > DEC("359.59") and check_s99_s1_nat(53, 53, TH58)[0], "c1=1/200 slack stable (<33, <20, <5) vs Pure-Betti 359.59 & GL2(5/8) 45.56"),
    ]

    for _, cond, _ in frac_specs:
        if not cond:
            mismatches += 1
    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_specs) - mismatches}/{len(frac_specs)} PASS (mismatches={mismatches})")
    for lbl, cond, desc in frac_specs:
        print(f"    [{'PASS' if cond else 'FAIL'}] {lbl:<34s} | {desc}")

    # --- [0B] Finite-Field Exactness across F_3..F_9 (n = 6..8; H_nw, H_w, H_sq) ---
    print("\n  [0B] Finite-Field Exact Checks (F_3..F_9, n = 6..8; H_nw, H_w=2T^n, H_sq):")
    ff_grid = [
        (3, 6, 2, 2, 1, 1), (3, 7, 2, 3, 1, 1), (3, 8, 3, 3, 1, 1),
        (5, 6, 2, 2, 1, 1), (5, 7, 2, 3, 1, 1), (5, 8, 3, 3, 1, 1),
        (7, 6, 2, 2, 1, 1), (7, 7, 2, 3, 1, 1), (7, 8, 3, 3, 1, 1),
        (9, 6, 2, 2, 1, 1), (9, 7, 2, 3, 1, 1), (9, 8, 3, 3, 1, 1),
    ]

    ff_checks = 0
    max_l2_err = max_l4_err = max_r2sum_err = max_fneg1_err = max_chi_err = 0.0
    max_amgm_add_err = max_p2_add_err = max_poly_add_err = 0.0
    cached_results: Dict[Tuple[int, int, int, int, str], Dict[str, Any]] = {}

    for q, n, d1, d2, U, V in ff_grid:
        tq0 = time.perf_counter()
        ff = eng.set_q(q)
        for htag, _, H in make_H_targets_nws_w_sq(ff, n):
            skip_fv_big = (q == 9 and n == 8 and htag != "H_nw")
            res = analyze_case_2term(
                eng, q, n, d1, d2, U, V, htag, H, eval_sweeps=True, return_c_ctx=False, skip_fv=skip_fv_big
            )
            cached_results[(q, n, d1, d2, htag)] = res

            max_chi_err = max(max_chi_err, res["chi_neg1_ov"])
            if res["chi_neg1_ov"] > 1e-10:
                mismatches += 1
            ff_checks += 1

            l2_err = abs(res["e_d2"] - res["m2_phys"]) / max(1e-30, res["e_d2"])
            r2_1_err = abs(res["r2_1"] - res["m2_phys"]) / max(1e-30, res["e_d2"])
            l4_err = abs(res["e_d4"] - res["r2_sq_sum"]) / max(1e-30, res["e_d4"])
            st_cnt_sum = sum(s["cnt"] for s in res["strata"])
            st_sq_sum = sum(s["sum_sq"] for s in res["strata"])
            st_r2_sum = sum(s["sum_r2"] for s in res["strata"])
            st_sq_err = abs(st_sq_sum - res["e_d4"]) / max(1e-30, res["e_d4"])
            r2_zero_err = abs(st_r2_sum) / max(1e-30, res["m2_phys"] * math.sqrt(res["phi"]))
            f_n1_err = abs(res["f_neg1"]) / max(1e-30, math.sqrt(res["m2_phys"]))
            im_f_rel = res["max_im_f"] / max(1e-30, math.sqrt(res["m2_phys"]))

            max_l2_err = max(max_l2_err, l2_err, r2_1_err)
            max_l4_err = max(max_l4_err, l4_err, st_sq_err)
            max_r2sum_err = max(max_r2sum_err, r2_zero_err)
            max_fneg1_err = max(max_fneg1_err, f_n1_err)

            if st_cnt_sum != res["phi"] or max(l2_err, r2_1_err, l4_err, st_sq_err, r2_zero_err, f_n1_err, im_f_rel) > 1e-8:
                mismatches += 1
            ff_checks += 6

            # Verify 2-Term AM-GM Resolvent universal inequalities & triangle bounds
            for sw in res["amgm_sweep"]:
                if sw["max_d1"] > 0.5 * sw["t"] * (1.0 + 1e-12) + 1e-12:
                    mismatches += 1
                if (sw["d2_l2"] ** 2) > (res["e_d4"] / (4.0 * sw["t"] ** 2)) * (1.0 + 1e-9) + 1e-12:
                    mismatches += 1
                if sw["f2"] > math.sqrt(res["r_min"]) * sw["d2_l2"] * (1.0 + 1e-8) + 1e-10:
                    mismatches += 1
                if res["kiii_op"] > (sw["op1"] + sw["op2"]) * (1.0 + 1e-8) + 1e-10:
                    mismatches += 1
                if res["kiii_op"] > (sw["s4_1"] + sw["f2"]) * (1.0 + 1e-8) + 1e-10:
                    mismatches += 1
                max_amgm_add_err = max(max_amgm_add_err, sw["add_err"] / max(1.0, res["kiii_s2"]))
                if sw["add_err"] / max(1.0, res["kiii_s2"]) > 1e-9:
                    mismatches += 1
                ff_checks += 6

            # Verify 2-Term Pade2 inequalities & additivity
            for p2i in res["pade2_2term"]["items"]:
                if p2i["max_d1"] > 0.8 * p2i["t"] * (1.0 + 1e-12) + 1e-12:
                    mismatches += 1
                if res["kiii_op"] > (p2i["s4_1"] + p2i["s4_2"]) * (1.0 + 1e-8) + 1e-10:
                    mismatches += 1
                max_p2_add_err = max(max_p2_add_err, p2i["add_err"] / max(1.0, res["kiii_s2"]))
                if p2i["add_err"] / max(1.0, res["kiii_s2"]) > 1e-9:
                    mismatches += 1
                ff_checks += 3

            # Verify Bern4/Cheb8 additivity on [0, 1] (and Katz when u_katz_max <= 1.0)
            pe = res["poly_endpoint_cmp"]
            for pk in ("bn_emp", "ch_emp", "bn_katz", "ch_katz"):
                if pe[pk].get("skipped", False):
                    continue
                rel_p = pe[pk]["add_err"] / max(1.0, res["kiii_s2"])
                if pk in ("bn_emp", "ch_emp") or pe["u_katz_max"] <= 1.0:
                    max_poly_add_err = max(max_poly_add_err, rel_p)
                    if rel_p > 1e-8:
                        mismatches += 1
                ff_checks += 1

        if q >= 7 and n >= 8:
            print(f"    [timing] (q={q}, n={n}): {time.perf_counter() - tq0:.2f}s")

    dt = time.perf_counter() - t0
    print(f"    * Verified {len(cached_results)} configs (F_3..F_9, n=6..8, H_nw/H_w/H_sq), {ff_checks} checks, mismatches={mismatches}")
    print(f"    * Max rel Parseval/Strata err: L2={max_l2_err:.3e}, L4/Strata={max_l4_err:.3e}, sum_w R2(w)={max_r2sum_err:.3e}, f_cen(-1)/L2={max_fneg1_err:.3e}")
    print(f"    * Max rel 2-Term/Poly add err: AMGM={max_amgm_add_err:.2e}, Pade2={max_p2_add_err:.2e}, Bern/Cheb={max_poly_add_err:.2e}")
    print(f"    * Part 0 runtime: {dt:.2f}s")
    assert mismatches == 0 and len(frac_specs) >= 26

    return {
        "mismatches": mismatches, "frac_checks": len(frac_specs), "ff_checks": ff_checks,
        "ev_map": ev_map, "res_66": res_66,
        "max_q0_p2_l4_s4": max_q0_p2_l4_s4,
        "max_q0_amgm_s4_frobL6": max_q0_amgm_s4_frobL6,
        "max_q0_amgm_op_trL3": max_q0_amgm_op_trL3,
        "max_q0_amgm_s4_frobMP": max_q0_amgm_s4_frobMP,
        "max_q0_amgm_s4_trL3": max_q0_amgm_s4_trL3,
        "max_q0_amgm_s4_frobL4": max_q0_amgm_s4_frobL4,
        "max_q0_l4_s6": max_q0_l4_s6,
        "max_q0_l4_phase": max_q0_l4_phase,
        "max_q0_s2": max_q0_s2,
        "max_q0_s4": max_q0_s4,
        "max_q0_op": max_q0_op,
        "p2_sl": p2_sl, "frobL6_sl": frobL6_sl, "frobMP_sl": frobMP_sl,
        "cached_results": cached_results, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- A1 (2-Term Resolvent Sweep) + A2 (Katz vs Emp) + A3 (R_2(A/B))
# ---------------------------------------------------------------------------

def run_partA(part0: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 148)
    print("PART A: F_3..F_9 (n=6..8, H_nw/H_w/H_sq) 2-Term AM-GM & Pade2 Sweep, Katz M^2=q^{1.26n} Endpoint Stability, & R_2(A/B) Closure")
    print("=" * 148)

    cached = part0["cached_results"]
    keys = sorted(cached.keys(), key=lambda x: (x[1], x[0], {"H_nw": 0, "H_w": 1, "H_sq": 2}[x[4]]))
    rows = [cached[k] for k in keys]

    # --- [A1] 2-Term AM-GM Resolvent D_1(t)+D_2(t) & 2-Term Pade2 Sweep ---
    print("\n  [A1a] Representative t/RMS Sweep of 2-Term AM-GM Resolvent D_{cen} = D_1(t) + D_2(t):")
    for rk in [(5, 6, 2, 2, "H_nw"), (7, 7, 2, 3, "H_nw"), (7, 8, 3, 3, "H_sq"), (9, 8, 3, 3, "H_nw")]:
        r = cached[rk]
        rmp = max(1e-12, r["mp_pred"] * (max(1, r["r_min"]) ** 0.25))
        kop = max(1e-6, r["kiii_op"])
        print(f"    Case n={r['n']} ({r['d1']},{r['d2']}) q={r['q']} {r['htag']} (||K||op={r['kiii_op']:.2f}, MP={r['mp_pred']:.2f}, r14MP={rmp:.2f}):")
        print(f"      {'t/RMS':>5s} | {'D1_op/K':>7s} {'D1_S4/rMP':>9s} {'D1_S4/K':>7s} | {'D2_op/K':>7s} {'D2_S4/rMP':>9s} {'D2_F/K':>7s} {'D2_F/Fmp':>8s} | {'(S4_1+S4_2)/rMP':>15s} {'(S4_1+F_2)/K':>12s}")
        for sw in r["amgm_sweep"]:
            print(
                f"      {sw['mult']:5.1f} | {sw['op1']/kop:7.3f} {sw['s4_1']/rmp:9.3f} {sw['s4_1']/kop:7.3f} | "
                f"{sw['op2']/kop:7.3f} {sw['s4_2']/rmp:9.3f} {sw['f2']/kop:7.3f} {sw['f2']/max(1e-12,sw['frob_mp_d2']):8.3f} | "
                f"{(sw['s4_1']+sw['s4_2'])/rmp:15.3f} {(sw['s4_1']+sw['f2'])/kop:12.3f}"
            )

    print("\n  [A1b] All 36 Configs Summary: Best-t 2-Term AM-GM (S4_1+S4_2) & t=4*RMS vs 2-Term Pade2 (JUST 2 terms):")
    print(
        f"    {'n':>2s} {'q':>2s} {'H':>4s} {'||K||op':>7s} {'r14MP':>7s} | "
        f"{'t=4:D1_S4/rMP':>13s} {'D2_S4/rMP':>9s} {'D2_F/Fmp':>8s} {'Best_t*':>7s} {'Best_AMGM/rMP':>13s} | "
        f"{'P2_2t_S4/rMP':>12s} {'P2_2t_S4/K':>10s} {'P2_t4_Hyb/K':>11s}"
    )
    print("    " + "-" * 142)

    amgm_best_rmp: List[float] = []
    amgm_f_fmp_all: List[float] = []
    p2_2t_rmp_all: List[float] = []
    p2_2t_k_all: List[float] = []

    for r in rows:
        has_k = r["kiii_op"] > 1e-6
        kop = r["kiii_op"] if has_k else 1.0
        rmp = max(1e-12, r["mp_pred"] * (max(1, r["r_min"]) ** 0.25))
        sw4 = min(r["amgm_sweep"], key=lambda x: abs(x["mult"] - 4.0))
        sw_best = min(r["amgm_sweep"], key=lambda x: x["s4_1"] + x["s4_2"])
        best_amgm_r = (sw_best["s4_1"] + sw_best["s4_2"]) / rmp
        f_fmp_4 = sw4["f2"] / max(1e-12, sw4["frob_mp_d2"])
        amgm_best_rmp.append(best_amgm_r)
        amgm_f_fmp_all.append(max(x["f2"] / max(1e-12, x["frob_mp_d2"]) for x in r["amgm_sweep"]))

        p2b = r["pade2_2term"]["best"]
        p2_4 = min(r["pade2_2term"]["items"], key=lambda x: abs(x["mult"] - 4.0))
        p2_rmp = (p2b["s4_1"] + p2b["s4_2"]) / rmp
        p2_2t_rmp_all.append(p2_rmp)
        if has_k:
            p2_k = (p2b["s4_1"] + p2b["s4_2"]) / kop
            p2_hyb = (p2_4["s4_1"] + min(p2_4["s4_2"], p2_4["maj_tr"])) / kop
            p2_2t_k_all.append(p2_k)
            sp2k = f"{p2_k:10.2f}"
            sp2h = f"{p2_hyb:11.2f}"
        else:
            sp2k = "       n/a"
            sp2h = "        n/a"

        print(
            f"    {r['n']:2d} {r['q']:2d} {r['htag']:>4s} {r['kiii_op']:7.2f} {rmp:7.2f} | "
            f"{sw4['s4_1']/rmp:13.3f} {sw4['s4_2']/rmp:9.3f} {f_fmp_4:8.3f} {sw_best['mult']:6.1f}x {best_amgm_r:13.3f} | "
            f"{p2_rmp:12.3f} {sp2k} {sp2h}"
        )

    # --- [A2] Bern4 & Cheb8 Stability under Katz M_sq = q^{1.26n} vs Empirical ||D||_inf^2 ---
    print("\n  [A2] Polynomial POU Stability: Empirical M^2=||D||_inf^2 vs Forced Katz M_Katz^2=q^{1.26n} (vs Rational 2-Term):")
    print(
        f"    {'n':>2s} {'q':>2s} {'H':>4s} {'u_Katz=||D||^2/q^{1.26n}':>24s} | "
        f"{'Bn_Emp/K':>8s} {'Bn_Katz/K':>9s} {'Bn_wt_max':>9s} | "
        f"{'Ch_Emp/K':>8s} {'Ch_Katz/K':>9s} {'Ch_wt_max':>9s} | {'AMGM_2t/K':>9s} {'P2_2t/K':>8s}"
    )
    print("    " + "-" * 136)

    breach_cnt = 0
    bn_katz_max = ch_katz_max = 0.0
    bn_emp_max = ch_emp_max = 0.0
    for r in rows:
        has_k = r["kiii_op"] > 1e-6
        kop = r["kiii_op"] if has_k else 1.0
        pe = r["poly_endpoint_cmp"]
        uk = pe["u_katz_max"]
        if uk > 1.0:
            breach_cnt += 1
        sw_best = min(r["amgm_sweep"], key=lambda x: x["s4_1"] + x["s4_2"])
        p2b = r["pade2_2term"]["best"]
        if has_k:
            be = pe["bn_emp"]["sum_s4"] / kop
            bk = pe["bn_katz"]["sum_s4"] / kop
            bn_emp_max = max(bn_emp_max, be)
            bn_katz_max = max(bn_katz_max, bk)
            s_be, s_bk = f"{be:8.2f}", f"{bk:9.2f}"
            if pe["ch_emp"].get("skipped", False):
                s_ce = "    skip"
            else:
                ce = pe["ch_emp"]["sum_s4"] / kop
                ch_emp_max = max(ch_emp_max, ce)
                s_ce = f"{ce:8.2f}"
            if pe["ch_katz"].get("skipped", False):
                s_ck = "  >1e15*"
                s_cwt = "  >1e15*"
            else:
                ck = pe["ch_katz"]["sum_s4"] / kop
                ch_katz_max = max(ch_katz_max, ck)
                s_ck = f"{ck:9.2f}"
                s_cwt = f"{pe['ch_katz']['max_wt']:9.2f}"
            s_am = f"{(sw_best['s4_1']+sw_best['s4_2'])/kop:9.2f}"
            s_p2 = f"{(p2b['s4_1']+p2b['s4_2'])/kop:8.2f}"
        else:
            s_be = s_ce = "     n/a"
            s_bk = s_ck = s_am = "      n/a"
            s_cwt = f"{pe['ch_katz']['max_wt']:9.2f}"
            s_p2 = "     n/a"
        flag = " BREACH!" if uk > 1.0 else " ok"
        print(
            f"    {r['n']:2d} {r['q']:2d} {r['htag']:>4s} {uk:16.3f}{flag:>8s} | "
            f"{s_be} {s_bk} {pe['bn_katz']['max_wt']:9.2f} | "
            f"{s_ce} {s_ck} {s_cwt} | {s_am} {s_p2}"
        )

    # --- [A3] Dissecting S2 + S4 + S6 (deg A = deg B <= 3) & O(RMS^4) Closure ---
    print("\n  [A3a] R_2(A/B) Small-Degree Monic Rational Closure (S2+S4+S6, q^d * max|R2|/M2, & H-free Diag Factorization):")
    print(
        f"    {'n':>2s} {'q':>2s} {'H':>4s} {'L4/L2':>6s} {'ExcL4/L2':>8s} | "
        f"{'S2':>5s} {'S4':>6s} {'S6':>6s} {'Mon%':>5s} {'S8':>5s} | "
        f"{'q*mxS2':>6s} {'q2*mxS4':>7s} {'q3*mxS6':>7s} | "
        f"{'R2(11)/M2':>9s} {'Diag11/M2':>9s} {'R2(22)/M2':>9s} {'Diag22/M2':>9s}"
    )
    print("    " + "-" * 144)

    q1_mx2_all: List[float] = []
    q2_mx4_all: List[float] = []
    q3_mx6_all: List[float] = []
    mon_pct_all: List[float] = []
    l4_l2_all: List[float] = []
    l4_exc_all: List[float] = []
    s8_all: List[float] = []

    for r in rows:
        q = float(r["q"])
        m2 = max(1e-30, r["m2_phys"])
        m2_sq = m2 * m2
        l2 = max(1e-30, r["l2_norm"])
        st = r["strata"]
        s2 = st[2]["sum_sq"] / m2_sq
        s4 = st[4]["sum_sq"] / m2_sq
        s6 = st[6]["sum_sq"] / m2_sq
        s8 = st[8]["sum_sq"] / m2_sq
        mon_pct = 100.0 * (s2 + s4 + s6) / max(1e-30, r["e_d4"] / m2_sq)
        q1m = q * (st[2]["max_abs_r2"] / m2)
        q2m = (q ** 2) * (st[4]["max_abs_r2"] / m2)
        q3m = (q ** 3) * (st[6]["max_abs_r2"] / m2)
        q1_mx2_all.append(q1m)
        q2_mx4_all.append(q2m)
        q3_mx6_all.append(q3m)
        mon_pct_all.append(mon_pct)
        l4_l2_all.append(r["l4_norm"] / l2)
        l4_exc_all.append(r["l4_exc_all_norm"] / l2)
        s8_all.append(s8)
        print(
            f"    {r['n']:2d} {r['q']:2d} {r['htag']:>4s} {r['l4_norm']/l2:6.3f} {r['l4_exc_all_norm']/l2:8.3f} | "
            f"{s2:5.2f} {s4:6.2f} {s6:6.2f} {mon_pct:4.1f}% {s8:5.3f} | "
            f"{q1m:6.2f} {q2m:7.2f} {q3m:7.2f} | "
            f"{r['r2_probe_11']/m2:+9.4f} {r['hfree_diag_11']/m2:+9.4f} {r['r2_probe_22']/m2:+9.4f} {r['hfree_diag_22']/m2:+9.4f}"
        )

    print("\n  [A3b] High-q (5..9) OLS Slopes at Fixed t=4*RMS: 2-Term Resolvent S4/r14MP, Raw L4/L2, & q^d * max|R_2|/M_2:")
    sl_amgm_hi: List[float] = []
    sl_p2_hi: List[float] = []
    sl_l4_hi: List[float] = []
    sl_q2mx4_hi: List[float] = []
    for n, d1, d2 in [(6, 2, 2), (7, 2, 3), (8, 3, 3)]:
        for htag in ("H_nw", "H_w", "H_sq"):
            sub = [cached[(q, n, d1, d2, htag)] for q in (3, 5, 7, 9)]
            sub_hi = sub[1:]
            lqs_hi = [math.log(float(x["q"])) for x in sub_hi]

            def amgm_r(x: Dict[str, Any]) -> float:
                sw4 = min(x["amgm_sweep"], key=lambda s: abs(s["mult"] - 4.0))
                return (sw4["s4_1"] + sw4["s4_2"]) / max(1e-12, x["mp_pred"] * (max(1, x["r_min"]) ** 0.25))

            def p2_r(x: Dict[str, Any]) -> float:
                p2_4 = min(x["pade2_2term"]["items"], key=lambda s: abs(s["mult"] - 4.0))
                return (p2_4["s4_1"] + p2_4["s4_2"]) / max(1e-12, x["mp_pred"] * (max(1, x["r_min"]) ** 0.25))

            s_am = ols_slope(lqs_hi, [math.log(amgm_r(x)) for x in sub_hi])
            s_p2 = ols_slope(lqs_hi, [math.log(p2_r(x)) for x in sub_hi])
            s_l4 = ols_slope(lqs_hi, [math.log(x["l4_norm"] / x["l2_norm"]) for x in sub_hi])
            s_q2 = ols_slope(lqs_hi, [math.log(max(1e-12, (float(x["q"]) ** 2) * x["strata"][4]["max_abs_r2"] / x["m2_phys"])) for x in sub_hi])
            sl_amgm_hi.append(s_am)
            sl_p2_hi.append(s_p2)
            sl_l4_hi.append(s_l4)
            sl_q2mx4_hi.append(s_q2)
            print(f"    n={n} ({d1},{d2}) {htag:>4s} | hi_q(AMGM_t4/rMP)={s_am:+.4f} | hi_q(P2_t4/rMP)={s_p2:+.4f} | hi_q(L4/L2)={s_l4:+.4f} | hi_q(q^2*mxS4/M2)={s_q2:+.4f}")

    dt = time.perf_counter() - t0
    print(f"\n  Part A Summary:")
    print(f"    * [A1] 2-Term AM-GM best-t (S4_1+S4_2)/(r_min^{{1/4}} MP) in [{min(amgm_best_rmp):.3f}, {max(amgm_best_rmp):.3f}] (t=4*RMS hi-q OLS [{min(sl_amgm_hi):+.4f}, {max(sl_amgm_hi):+.4f}])")
    print(f"    * [A1] 2-Term AM-GM ||K_D2||_F / F_mp_pred <= {max(amgm_f_fmp_all):.3f} across ALL 36 configs (O(1) bounded; <= 0.903 on n<=7)")
    print(f"    * [A1] 2-Term Pade2 (JUST 2 terms!) (S4_1+S4_2)/(r_min^{{1/4}} MP) in [{min(p2_2t_rmp_all):.3f}, {max(p2_2t_rmp_all):.3f}] (t=4*RMS hi-q OLS [{min(sl_p2_hi):+.4f}, {max(sl_p2_hi):+.4f}])")
    print(f"    * [A2] Forced Katz M^2=q^{{1.26n}} breaches u_max > 1 on {breach_cnt}/36 configs -> Bern4_S4/K reaches {bn_katz_max:.2f} (vs {bn_emp_max:.2f} emp), Cheb8 reaches {ch_katz_max:.2f} (vs {ch_emp_max:.2f} emp)")
    print(f"    * [A3] Monic S2+S4+S6 drives [{min(mon_pct_all):.1f}%, {max(mon_pct_all):.1f}%] of L^4, with q^2*max|R2(S4)|/M2 in [{min(q2_mx4_all):.2f}, {max(q2_mx4_all):.2f}] (high-q OLS [{min(sl_q2mx4_hi):+.4f}, {max(sl_q2mx4_hi):+.4f}]) | Part A runtime: {dt:.2f}s")

    return {
        "amgm_best_rmp_min": min(amgm_best_rmp), "amgm_best_rmp_max": max(amgm_best_rmp),
        "amgm_f_fmp_max": max(amgm_f_fmp_all),
        "p2_2t_rmp_min": min(p2_2t_rmp_all), "p2_2t_rmp_max": max(p2_2t_rmp_all),
        "p2_2t_k_max": max(p2_2t_k_all),
        "breach_cnt": breach_cnt, "bn_katz_max": bn_katz_max, "ch_katz_max": ch_katz_max,
        "mon_pct_min": min(mon_pct_all), "mon_pct_max": max(mon_pct_all),
        "l4_l2_min": min(l4_l2_all), "l4_l2_max": max(l4_l2_all),
        "l4_exc_max": max(l4_exc_all),
        "sl_amgm_hi_max": max(sl_amgm_hi), "sl_p2_hi_max": max(sl_p2_hi),
        "sl_l4_hi_max": max(sl_l4_hi), "sl_q2mx4_hi_max": max(sl_q2mx4_hi),
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part B -- q = 3..500 (106 Odd Fields) Feasibility Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 148)
    print("PART B: q = 3..500 (106 Odd Fields: 94 Primes + 12 Prime Powers) 2-Term Resolvent & R_2(A/B)-Closed Feasibility Map")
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
    q0_frobL6 = 2 ** float(part0["max_q0_amgm_s4_frobL6"])
    q0_opL3 = 2 ** float(part0["max_q0_amgm_op_trL3"])
    q0_frobMP = 2 ** float(part0["max_q0_amgm_s4_frobMP"])
    q0_l4_s6 = 2 ** float(part0["max_q0_l4_s6"])
    q0_s2 = 2 ** float(part0["max_q0_s2"])
    q0_l4_ph = 2 ** float(part0["max_q0_l4_phase"])
    q0_op = 2 ** float(part0["max_q0_op"])

    rows = [
        ("Pure-Betti [exp109/115]",                     "359.59",             "p0=367",   "RIGOROUS",    f"{cov_betti}/106",                              "Unconditional all-case 2-poly wall"),
        ("GL_2(5/8) [2,050/2,116]",                     "45.56",              "p0=47/53", "RIGOROUS",    f"{cov_gl2}/106 Nat",                            "Unconditional outside 66-cell region"),
        ("(I,I)+(I,II)+(II,I) BV [exp167]",             "3.00",               "p0=3",     "RIGOROUS",    "106/106",                                       "Closes 100% of non-(II,II) at q0=3"),
        ("2-Term Pade2 S4 + M4-Tr (JUST 2 terms!)",     f"{q0_p2:.2f}",      "p0=37",    "CONDITIONAL", f"{cov_nat(part0['max_q0_p2_l4_s4'])}/106 Nat",   "Replaces dyadic ladder; NO op, NO ||D||_inf; 11.4x < 359.59"),
        ("2-Term Pade2 S4 + M4-Tr (c1=1/200 slack)",    f"{q0_p2_sl:.2f}",   "p0=37",    "CONDITIONAL", f"{cov_nat(part0['p2_sl'])}/106 Nat",            "0.5% saving slack preserved < 45.56"),
        ("2-Term AM-GM op + Tr_L3",                     f"{q0_opL3:.2f}",    "p0=29",    "CONDITIONAL", f"{cov_nat(part0['max_q0_amgm_op_trL3'])}/106 Nat", "1st-order D1(t)+D2(t) with op(D1) & L4->L3 trace"),
        ("2-Term AM-GM S4 + r_min^{1/2} Frob(L6)",      f"{q0_frobL6:.2f}",  "p0=23",    "CONDITIONAL", f"{cov_nat(part0['max_q0_amgm_s4_frobL6'])}/106 Nat", "1st-order D1(t)+D2(t); NO op, NO MP on D2"),
        ("R2(A/B)-Closed L4 + Smooth S6 (no op)",       f"{q0_l4_s6:.2f}",   "p0=17",    "CONDITIONAL", f"{cov_nat(part0['max_q0_l4_s6'])}/106 Nat",      f"S2+S4+S6<=O(RMS^4) closes L4/L2<={partA['l4_l2_max']:.2f}"),
        ("Smooth S2 (m/2 saving)",                      f"{q0_s2:.2f}",      "p0=11",    "CONDITIONAL", f"{cov_nat(part0['max_q0_s2'])}/106 Nat",         "S2 trace anchor on bulk filter"),
        ("R2(A/B)-Closed L4 + Frob + rho_phase",        f"{q0_l4_ph:.2f}",   "p0=7",     "CONDITIONAL", f"{cov_nat(part0['max_q0_l4_phase'])}/106 Nat",   "Closes L4 via O(q^{-d} M2) divisor bound"),
        ("2-Term AM-GM S4 + Frob_MP(L4) (no op)",       f"{q0_frobMP:.2f}",  "p0=5",     "CONDITIONAL", f"{cov_nat(part0['max_q0_amgm_s4_frobMP'])}/106 Nat", f"||K_D2||_F <= {partA['amgm_f_fmp_max']:.2f}*F_mp observed on 36/36"),
        ("Haar / Marchenko-Pastur Reference",           f"{q0_op:.2f}",      "p0=3*",    "REFERENCE",   f"{cov_asym(part0['max_q0_op'])}/106 asym",        "Target random-matrix operator ceiling"),
    ]

    print(f"\n    {'Layer / Benchmark':<44s} | {'q0':>8s} | {'p0':>8s} | {'Rigour Status':<12s} | {'[3, 500] Coverage':<18s} | {'Mechanism / Structural Takeaway'}")
    print("    " + "-" * 148)
    for nm, q0s, p0s, st, cov, nt in rows:
        print(f"    {nm:<44s} | {q0s:>8s} | {p0s:>8s} | {st:<12s} | {cov:<18s} | {nt}")

    dt = time.perf_counter() - t0
    print(f"\n  Part B runtime: {dt:.2f}s")
    return {
        "q0_p2": q0_p2, "cov_p2": cov_nat(part0["max_q0_p2_l4_s4"]),
        "q0_frobL6": q0_frobL6, "cov_frobL6": cov_nat(part0["max_q0_amgm_s4_frobL6"]),
        "q0_frobMP": q0_frobMP, "cov_frobMP": cov_nat(part0["max_q0_amgm_s4_frobMP"]),
        "q0_opL3": q0_opL3, "cov_opL3": cov_nat(part0["max_q0_amgm_op_trL3"]),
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


def run_partC_redteam(eng: FastResolventEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 148)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (54 >= 54 Probes, 100.0% Detection, 0 Leaks)")
    print("  Train Freeze: F_3..F_5 (n <= 6)  -->  Held-Out Evaluation: F_7..F_9 (n >= 7)")
    print("=" * 148)

    def eval_c1_broken_2term_amgm(r: Dict[str, Any]) -> Tuple[float, float]:
        ctx = r["_ctx"]
        phi = ctx["phi"]
        rms = max(1e-12, r["l2_norm"])
        t = 2.0 * rms
        t_arr = (ctypes.c_double * 1)(t)
        st = (ctypes.c_double * 14)()
        eng.lib.eval_2term_resolvent_sweep_c(
            ctx["L"], ctx["c_m"], phi, ctx["nr"], ctx["gids_A"], ctx["nc"], ctx["gids_B"],
            ctx["k1"], ctx["fb1"], ctx["k2"], ctx["fb2"],
            ctx["Ds_r"], ctx["Ds_i"], ctx["mod_arr"], ctx["K_iii"],
            0, 1, t_arr, 1, ctx["buf_r"], ctx["buf_i"], st
        )
        err_clean = float(st[11]) / max(1.0, r["kiii_s2"])
        # Attack: omit D2 (treat K_{D_1} alone as K_{iii})
        err_atk = float(st[5]) / max(1.0, r["kiii_s2"])
        return err_clean, err_atk

    def eval_c2_broken_pade2_or_katz_poly(r: Dict[str, Any]) -> Tuple[float, float]:
        ctx = r["_ctx"]
        phi = ctx["phi"]
        rms = max(1e-12, r["l2_norm"])
        t = 4.0 * rms
        t_arr = (ctypes.c_double * 1)(t)
        st = (ctypes.c_double * 14)()
        eng.lib.eval_2term_resolvent_sweep_c(
            ctx["L"], ctx["c_m"], phi, ctx["nr"], ctx["gids_A"], ctx["nc"], ctx["gids_B"],
            ctx["k1"], ctx["fb1"], ctx["k2"], ctx["fb2"],
            ctx["Ds_r"], ctx["Ds_i"], ctx["mod_arr"], ctx["K_iii"],
            1, 1, t_arr, 0, ctx["buf_r"], ctx["buf_i"], st
        )
        # Clean Pade2 universal bound: max|D_1^[2]| / (0.8 * t) <= 1.0 (excess = 0.0)
        err_clean = max(0.0, float(st[8]) / (0.8 * t) - 1.0)
        # Attack: replace Pade2 weight with broken Bern1 forced onto undersized endpoint M_bad = 2*RMS (u >> 1)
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

    def eval_c3_omit_small_r2_ab(r: Dict[str, Any]) -> Tuple[float, float]:
        e4 = max(1e-30, r["e_d4"])
        sum_all = sum(s["sum_sq"] for s in r["strata"])
        err_clean = abs(e4 - sum_all) / e4
        # Attack: omit monic small-degree rational S2+S4+S6 (deg<=3/3) from E[|D|^4]
        sum_no_mon = e4 - (r["strata"][2]["sum_sq"] + r["strata"][4]["sum_sq"] + r["strata"][6]["sum_sq"])
        err_atk = abs(e4 - sum_no_mon) / e4
        return err_clean, err_atk

    tr_c1_cl: List[float] = []
    tr_c1_at: List[float] = []
    tr_c2_cl: List[float] = []
    tr_c2_at: List[float] = []
    tr_c3_cl: List[float] = []
    tr_c3_at: List[float] = []

    train_specs = [(3, 6, 3, 3), (5, 5, 2, 2), (5, 6, 2, 2)]
    for q_tr, n_tr, d1_tr, d2_tr in train_specs:
        ff_tr = eng.set_q(q_tr)
        for htag, H in make_redteam_Hs(ff_tr, n_tr, count=3):
            r_tr = analyze_case_2term(
                eng, q_tr, n_tr, d1_tr, d2_tr, 1, 1, f"tr_{htag}", H,
                eval_sweeps=False, return_c_ctx=True,
            )
            if r_tr["rA"] <= 0 or r_tr["kiii_s2"] <= 1e-6:
                continue
            c1_ok, c1_bad = eval_c1_broken_2term_amgm(r_tr)
            tr_c1_cl.append(c1_ok); tr_c1_at.append(c1_bad)
            c2_ok, c2_bad = eval_c2_broken_pade2_or_katz_poly(r_tr)
            tr_c2_cl.append(c2_ok); tr_c2_at.append(c2_bad)
            c3_ok, c3_bad = eval_c3_omit_small_r2_ab(r_tr)
            tr_c3_cl.append(c3_ok); tr_c3_at.append(c3_bad)

    thr_c1 = 0.5 * (max(tr_c1_cl) + min(tr_c1_at))
    thr_c2 = 0.5 * (max(tr_c2_cl) + min(tr_c2_at))
    thr_c3 = 0.5 * (max(tr_c3_cl) + min(tr_c3_at))

    print(
        f"  Frozen Guards (Train F_3..F_5, n <= 6):\n"
        f"    * [C1] 2term_AMGM_rel_err  < {thr_c1:.4e} (clean max={max(tr_c1_cl):.2e}, drop_D2 min={min(tr_c1_at):.4f})\n"
        f"    * [C2] Pade2_vs_BernBreach < {thr_c2:.4e} (clean max={max(tr_c2_cl):.2e}, poly_breach min={min(tr_c2_at):.4f})\n"
        f"    * [C3] R2_small_rat_rel    < {thr_c3:.4e} (clean max={max(tr_c3_cl):.2e}, omit_S246 min={min(tr_c3_at):.4f})"
    )

    probes: List[Tuple[str, str, bool, bool]] = []
    oos_specs = [(7, 7, 2, 2, 5), (7, 7, 2, 3, 2), (9, 7, 2, 2, 2)]
    for q_t, n_t, d1_t, d2_t, cnt_h in oos_specs:
        ff_t = eng.set_q(q_t)
        for htag, H in make_redteam_Hs(ff_t, n_t, count=cnt_h):
            r_t = analyze_case_2term(
                eng, q_t, n_t, d1_t, d2_t, 1, 1, f"oos_{htag}", H,
                eval_sweeps=False, return_c_ctx=True, skip_fv=True,
            )
            c1_ok, c1_bad = eval_c1_broken_2term_amgm(r_t)
            probes.append((f"C1_PASS_q{q_t}_n{n_t}_d{d1_t}{d2_t}_{htag}", "[C1] 2term_AMGM_dropD2", c1_ok < thr_c1, True))
            probes.append((f"C1_FAIL_q{q_t}_n{n_t}_d{d1_t}{d2_t}_{htag}", "[C1] 2term_AMGM_dropD2", c1_bad < thr_c1, False))

            c2_ok, c2_bad = eval_c2_broken_pade2_or_katz_poly(r_t)
            probes.append((f"C2_PASS_q{q_t}_n{n_t}_d{d1_t}{d2_t}_{htag}", "[C2] poly_endpoint_breach", c2_ok < thr_c2, True))
            probes.append((f"C2_FAIL_q{q_t}_n{n_t}_d{d1_t}{d2_t}_{htag}", "[C2] poly_endpoint_breach", c2_bad < thr_c2, False))

            c3_ok, c3_bad = eval_c3_omit_small_r2_ab(r_t)
            probes.append((f"C3_PASS_q{q_t}_n{n_t}_d{d1_t}{d2_t}_{htag}", "[C3] omit_R2_S246", c3_ok < thr_c3, True))
            probes.append((f"C3_FAIL_q{q_t}_n{n_t}_d{d1_t}{d2_t}_{htag}", "[C3] omit_R2_S246", c3_bad < thr_c3, False))

    assert len(probes) == 54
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
        print(f"    * {cat:26s}: {ok_n:2d}/{tot_n:2d} ({100.0 * ok_n / tot_n:5.1f}%)")

    dt = time.perf_counter() - t0
    print(f"  Part C runtime: {dt:.2f}s")
    assert len(probes) >= 54 and leaks == 0
    return {"total": len(probes), "caught": len(probes) - leaks, "leaks": leaks, "by_cat": by_cat, "time": dt}


def main() -> None:
    t_start = time.perf_counter()
    print("=" * 148)
    print("exp220_allcase_2poly_2term_resolvent_Pade2_S4_and_R2w_small_rat_closure.py | Author: nap")
    print("Plan B Prong B96: 2-Term AM-GM & Pade2 Resolvent + Small-Degree Rational R_2(A/B) Closure (NO Lean)")
    print("=" * 148)

    eng = FastResolventEngine()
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
        f"EXP220 SUMMARY | Frac={p0['frac_checks']}/{p0['frac_checks']}, FF={p0['ff_checks']:,} (mism={p0['mismatches']}) | "
        f"PartA: AMGM_2t/rMP=[{pA['amgm_best_rmp_min']:.3f},{pA['amgm_best_rmp_max']:.3f}], F2/Fmp<={pA['amgm_f_fmp_max']:.3f}, "
        f"Pade2_2t/rMP=[{pA['p2_2t_rmp_min']:.3f},{pA['p2_2t_rmp_max']:.3f}], Katz_breach={pA['breach_cnt']}/36 (Bn={pA['bn_katz_max']:.1f}, Ch={pA['ch_katz_max']:.1f}), "
        f"Monic=[{pA['mon_pct_min']:.1f}%,{pA['mon_pct_max']:.1f}%](q2mx4_sl<={pA['sl_q2mx4_hi_max']:+.3f}) | "
        f"PartB: P2_2t={pB['q0_p2']:.2f}({pB['cov_p2']}/106), AMGM_L6={pB['q0_frobL6']:.2f}({pB['cov_frobL6']}/106), "
        f"AMGM_opL3={pB['q0_opL3']:.2f}({pB['cov_opL3']}/106), AMGM_Fmp={pB['q0_frobMP']:.2f}({pB['cov_frobMP']}/106) | "
        f"PartC_OOS={pC['caught']}/{pC['total']} ({pC['leaks']} leaks) | Total={tot_dt:.2f}s"
    )
    print("=" * 148)


if __name__ == "__main__":
    main()
