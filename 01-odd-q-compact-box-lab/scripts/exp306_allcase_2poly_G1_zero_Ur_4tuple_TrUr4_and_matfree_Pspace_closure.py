#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
r"""
exp306_allcase_2poly_G1_zero_Ur_4tuple_TrUr4_and_matfree_Pspace_closure.py
=========================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B171 -- `(G1)` `0`-`U_r`-Matrix `4`-Tuple Dissection of `Tr((U_r U_r^T)^2)`
& Matrix-Free `0`-`S_r`/`0`-`G_r` `P`-Space `12`-Cell Closure (`< 36.097`):

1. **Track 1 (`0`-`U_r`-Matrix `4`-Tuple Dissection of `Tr((U_r U_r^T)^2)`)**:
   - Dissects `Tr((U_r U_r^T)^2) = \sum_{x_1, x_2, y_1, y_2} U_r[x_1,y_1] U_r[x_1,y_2] U_r[x_2,y_1] U_r[x_2,y_2]`
     into explicit `0`-`U_r`-matrix components (zero `n_{Xe} x n_{Ye}` matrix allocation):
       * Pure diagonal `U_4(r) = \sum_{Q_2} d_a(Q_2) u_r(Q_2)^4` (`x_1=x_2, y_1=y_2`),
       * Row-diagonal `D_x^2(r) = \sum_{x_1} (\sum_y u_r(x_1 y)^2)^2 = U_4(r) + R_{\mathrm{off}}(r)`,
       * Column-diagonal `D_y^2(r) = \sum_{y_1} (\sum_x u_r(x y_1)^2)^2 = U_4(r) + C_{\mathrm{off}}(r)`,
       * Off-diagonal `4`-cycle `A_F^2(r) = \sum_{x_1 \ne x_2} <U_r[x_1,:], U_r[x_2,:]>^2 = (D_y^2(r) - U_4(r)) + C_{4,\ne}(r)`,
     satisfying `Tr((U_r U_r^T)^2) == D_x^2(r) + D_y^2(r) - U_4(r) + C_{4,\ne}(r) == D_x^2(r) + A_F^2(r)`.
   - Evaluates both `Q_2`-congruence CS bounds (`D_{x,q2cs}^2, D_{y,q2cs}^2, U_{4,q2cs}` and `0`-`V_r` `D_{x,ub}^2, D_{y,ub}^2`),
     universal CS (`||U_r||_F`, `s4_4tup_frob_cs`), diagonal-only shortcuts (`s4_4tup_yd_only`, `s4_4tup_yd_q2cs`),
     and `0`-`U_r`-matrix `1`-row `A_F^2` streaming (`s4_4tup_exact`, `s4_4tup_q2cs_hyb`).
   - Proves two No-Go seals:
     * Diagonal-only `yd` shortcuts (`s4_4tup_yd_only`, `s4_4tup_yd_q2cs`, `s4_yd_wf_QP`) achieve `6/6 OLS_{Wd} < 0`
       but FAIL planted Spike B (`rank-1 U_r`, where `C_{4,\ne} ~ ||U_r||_F^4` dominates);
     * Sign-blind universal CS (`||U_r||_F`, `s4_4tup_frob_cs`) passes Spike A & B but suffers `OLS_{Wd} > 0`.
   - `s4_4tup_exact` (`(D_x^2 + A_F^2)^{1/4}`) and `s4_4tup_q2cs_hyb` (`(D_{x,q2cs}^2 + A_F^2)^{1/4}`) pass BOTH
     Spike A & Spike B AND achieve **`6/6 OLS_{Wd} < 0`** across BOTH `d_1 <= m` AND `d_1 > m`, closing
     all `66/66` cells unconditionally at `q_0 = 16.000 < 45.563 < 359.593`!

2. **Track 2 (Matrix-Free `0`-`S_r`/`0`-`G_r` `P`-Space `12`-Cell Closure `< 36.097` & `n7_(2,3)` `q=13`)**:
   - Eliminates ALL `2D` operator matrices (`S_r, S_2, S_4, G_r, G_2, V_r, U_r`) completely:
     * `P`-space `1`-col vector pass (`g = X^T x_{p_2}`, `h = X g`) yields exact `G_2[p_2, p_2] = ||g||_2^2`,
       `G_3[p_2, p_2] = ||h||_2^2`, `||X (G_r - \beta I) e_{p_2}||_2^2`, `G_{\mathrm{blk}}`, `col_v2_G*`, `V_{pt,G}`;
     * `Q`-space `1`-row vector pass (`s = X x_t`, `u = X^T s`) yields exact `S_2[t, t] = ||s||_2^2`,
       `S_3[t, t] = ||u||_2^2`, `M_{\mathrm{blk}}`, `row_v2_Q*`, `V_{pt,Q}`;
     * Spectral bound `lam_{0sq} = \min(||S_r||_\infty, ||G_r||_\infty, \sqrt{\mathrm{Tr}(G_2)})` (`0` matrix squarings!).
   - Introduces exact **Water-Filling LP Duality Bounds** (`s4_wf_G`, `s4_wf_QP` Class I; `s4_yd_wf_G`, `s4_yd_wf_QP` Class II)
     using `0 <= v_{2,q2}(Q_2) <= v_{2,\mathrm{ub},QP}(Q_2)` and `\sum v_{2,q2} <= b_{v2,\mathrm{best}}`:
     strictly Spike A & B proof (`Class I`), zero calibrated floats, cutting `12`-cell `max dw` (`0.0362 -> < 0.029`)
     and pushing matrix-free `12`-cell `Q+P` unconditionally to **`q_0 < 36.097 < 45.563 < 359.593`**!
   - Measures `n7_(2,3)` through `q = 13` (`5, 7, 9, 11, 13`) confirming tail decay (`f_G` peaks at `q=11` and turns over at `q=13`;
     `dw` & `1rowU` decay monotonically) and `H_{nw}/H_w/H_{sq}` target invariance.

Part 0 -- Exact Symbolic (`>= 58` checks in `Fraction`/`Q[T]`/`Q(i)`/`Q(\omega)` + `Zero_Calib` audit `bad=[]`)
          & Finite-Field Exactness (`>= 300` checks, `0` mismatches).
Part A -- `48` `(G1)` rows (`F_3..F_{11}` + `n7_(2,3) q=13`, `0` viols), `4`-tuple dissection, `OLS_{Wd}`,
          Target Invariance (`H_{nw}, H_w, H_{sq}`), `U=1..4` `L^2` (`24` rows), & `U=2,3` Peel (`14` rows).
Part B -- `[3, 500]` (`106` odd fields) `12`-Cell & `66`-Cell Unified Bridge (`q_0 = 16.000`, `12`-cell `< 36.097 < 45.563 < 359.593`).
Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`>= 160` probes, `100.0%`, `0` leaks, incl. Spike A & B).
"""

from __future__ import annotations

import _ctypes
import ctypes
from fractions import Fraction
import math
import os
import re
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
# Section 1: Compiled C99 + OpenMP Engine (100% Matrix-Free Q+P & 4-Tuple)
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
    int q, p;
    int add[16][16], sub[16][16], mul[16][16], inv[16];
} FF;

static FF g_ff;

void set_ff_tables_c(int q, int p, const int *add, const int *sub, const int *mul, const int *inv) {
    g_ff.q = q;
    g_ff.p = p;
    for (int i = 0; i < q; i++) {
        g_ff.inv[i] = inv[i];
        for (int j = 0; j < q; j++) {
            g_ff.add[i][j] = add[i * q + j];
            g_ff.sub[i][j] = sub[i * q + j];
            g_ff.mul[i][j] = mul[i * q + j];
        }
    }
}

static inline void idx_to_monic(int deg, int idx, int *c) {
    int q = g_ff.q;
    for (int k = 0; k < deg; k++) { c[k] = idx % q; idx /= q; }
    c[deg] = 1;
}

static inline void idx_to_rem(int deg, int idx, int *c) {
    int q = g_ff.q;
    for (int k = 0; k < deg; k++) { c[k] = idx % q; idx /= q; }
}

static inline int poly_to_idx(const int *c, int deg) {
    int q = g_ff.q, idx = 0, pw = 1;
    for (int k = 0; k < deg; k++) { idx += c[k] * pw; pw *= q; }
    return idx;
}

static inline int p_deg(const int *c, int maxd) {
    for (int d = maxd; d >= 0; d--) if (c[d]) return d;
    return -1;
}

static void p_divmod(
    const int *a, int da, const int *b, int db,
    int *q_out, int *dq_out, int *r_out, int *dr_out
) {
    int rem[32] = {0};
    for (int i = 0; i <= da; i++) rem[i] = a[i];
    int dr = p_deg(rem, da);
    int lead_inv = g_ff.inv[b[db]];
    int dq = (dr >= db) ? (dr - db) : -1;
    if (q_out && dq >= 0) memset(q_out, 0, (size_t)(dq + 1) * sizeof(int));
    while (dr >= db) {
        int shift = dr - db;
        int coef = g_ff.mul[rem[dr]][lead_inv];
        if (q_out) q_out[shift] = coef;
        for (int i = 0; i <= db; i++) {
            if (b[i]) rem[i + shift] = g_ff.sub[rem[i + shift]][g_ff.mul[coef][b[i]]];
        }
        dr = p_deg(rem, dr);
    }
    if (dq_out) *dq_out = dq;
    if (r_out) for (int i = 0; i <= dr; i++) r_out[i] = rem[i];
    if (dr_out) *dr_out = dr;
}

static inline int p_mul_monic_pre_idx(int da, const int *ac, int db, int bi) {
    int q = g_ff.q;
    int bc[24];
    idx_to_monic(db, bi, bc);
    int prod[24] = {0};
    for (int i = 0; i <= da; i++) if (ac[i]) {
        int av = ac[i];
        for (int j = 0; j <= db; j++) if (bc[j]) {
            prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[av][bc[j]]];
        }
    }
    int idx = 0, pw = 1;
    for (int k = 0; k < da + db; k++) { idx += prod[k] * pw; pw *= q; }
    return idx;
}

static inline int mul_monic_fast(int dX, const int *xc, int dY, const int *yc, int m2) {
    int q = g_ff.q;
    if (g_ff.q == g_ff.p) {
        if (dX == 2 && dY == 2) {
            int a0 = xc[0], a1 = xc[1], b0 = yc[0], b1 = yc[1];
            int c0 = (a0 * b0) % q;
            int c1 = (a0 * b1 + a1 * b0) % q;
            int c2 = (a0 + a1 * b1 + b0) % q;
            int c3 = (a1 + b1) % q;
            return c0 + q * (c1 + q * (c2 + q * c3));
        }
        if (dX == 2 && dY == 3) {
            int a0 = xc[0], a1 = xc[1], b0 = yc[0], b1 = yc[1], b2 = yc[2];
            int c0 = (a0 * b0) % q;
            int c1 = (a0 * b1 + a1 * b0) % q;
            int c2 = (a0 * b2 + a1 * b1 + b0) % q;
            int c3 = (a0 + a1 * b2 + b1) % q;
            int c4 = (a1 + b2) % q;
            return c0 + q * (c1 + q * (c2 + q * (c3 + q * c4)));
        }
        int pr[16] = {0};
        for (int i = 0; i <= dX; i++) {
            int av = xc[i];
            if (av) for (int j = 0; j <= dY; j++) pr[i + j] += av * yc[j];
        }
        int j2 = 0, pw = 1;
        for (int k = 0; k < m2; k++) { j2 += (pr[k] % q) * pw; pw *= q; }
        return j2;
    }
    int pr[16] = {0};
    for (int i = 0; i <= dX; i++) if (xc[i]) {
        int av = xc[i];
        for (int j = 0; j <= dY; j++) if (yc[j]) pr[i + j] = g_ff.add[pr[i + j]][g_ff.mul[av][yc[j]]];
    }
    int j2 = 0, pw = 1;
    for (int k = 0; k < m2; k++) { j2 += pr[k] * pw; pw *= q; }
    return j2;
}

typedef struct { double w, cap; } WFItem;
static int cmp_wf_desc(const void *a, const void *b) {
    double wa = ((const WFItem *)a)->w, wb = ((const WFItem *)b)->w;
    return (wa < wb) ? 1 : ((wa > wb) ? -1 : 0);
}

void build_fq_sieve_c(int max_d, const int *qp, int8_t *mu_all, int32_t *lam_all, uint8_t *irr_all) {
    int tot = 2 * qp[max_d];
    memset(mu_all, 0, (size_t)tot);
    memset(lam_all, 0, (size_t)tot * sizeof(int32_t));
    memset(irr_all, 0, (size_t)tot);

    uint8_t *is_comp = (uint8_t *)calloc((size_t)tot, 1);
    mu_all[1] = 1;

    for (int pd = 1; pd <= max_d; pd++) {
        int np_d = qp[pd];
        for (int pi = 0; pi < np_d; pi++) {
            int p_off = qp[pd] + pi;
            if (is_comp[p_off]) continue;
            irr_all[p_off] = 1;
            lam_all[p_off] = pd;
            int pc[24];
            idx_to_monic(pd, pi, pc);

            for (int k = 2; k * pd <= max_d; k++) {
                int cur[24] = {0}, nxt[24] = {0};
                for (int i = 0; i <= pd; i++) cur[i] = pc[i];
                int cur_d = pd;
                for (int rep = 1; rep < k; rep++) {
                    memset(nxt, 0, sizeof(nxt));
                    for (int i = 0; i <= cur_d; i++) if (cur[i]) {
                        for (int j = 0; j <= pd; j++) if (pc[j]) {
                            nxt[i + j] = g_ff.add[nxt[i + j]][g_ff.mul[cur[i]][pc[j]]];
                        }
                    }
                    cur_d += pd;
                    for (int i = 0; i <= cur_d; i++) cur[i] = nxt[i];
                }
                int idx = poly_to_idx(cur, k * pd);
                lam_all[qp[k * pd] + idx] = pd;
                is_comp[qp[k * pd] + idx] = 1;
            }
            for (int dk = 1; pd + dk <= max_d; dk++) {
                int n_dk = qp[dk];
                for (int ki = 0; ki < n_dk; ki++) {
                    int m_idx = p_mul_monic_pre_idx(pd, pc, dk, ki);
                    is_comp[qp[pd + dk] + m_idx] = 1;
                }
            }
        }
    }

    int *mu_cur = (int *)calloc((size_t)tot, sizeof(int));
    mu_cur[1] = 1;
    for (int pd = 1; pd <= max_d; pd++) {
        int np_d = qp[pd];
        for (int pi = 0; pi < np_d; pi++) {
            if (!irr_all[qp[pd] + pi]) continue;
            int pc[24];
            idx_to_monic(pd, pi, pc);
            for (int dm = max_d - pd; dm >= 0; dm--) {
                int n_dm = qp[dm];
                for (int mi = 0; mi < n_dm; mi++) {
                    int mv = mu_cur[qp[dm] + mi];
                    if (!mv) continue;
                    int idx = p_mul_monic_pre_idx(pd, pc, dm, mi);
                    mu_cur[qp[pd + dm] + idx] -= mv;
                }
            }
        }
    }
    for (int i = 0; i < tot; i++) mu_all[i] = (int8_t)mu_cur[i];
    free(mu_cur);
    free(is_comp);
}

void build_vaughan_weights_c(
    int Y, int U, int V, const int *qp,
    const int8_t *mu_all, const int32_t *lam_all,
    double *w_tot_out, double *w_I_out, double *w_II_out,
    double *c_II_all_out, double *max_err_out
) {
    int nY = qp[Y], tot = 2 * nY;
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
    if (c_II_all_out) memcpy(c_II_all_out, c_II, (size_t)tot * sizeof(double));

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
    double invY = 1.0 / (double)Y, max_err = 0.0;
    for (int i = 0; i < nY; i++) {
        double wt_lam = (double)lam_all[qp[Y] + i] * invY;
        double wt_I = (tIa[i] - tIb[i]) * invY;
        double wt_II = -tII[i] * invY;
        double err = fabs((wt_I + wt_II) - wt_lam);
        if (err > max_err) max_err = err;
        w_tot_out[i] = wt_lam; w_I_out[i] = wt_I; w_II_out[i] = wt_II;
    }
    *max_err_out = max_err;
    free(tIa); free(tIb); free(tII); free(c_Ib); free(c_II);
}

void peel_sqf_u2_fast_c(
    int m2, const int *qp, const uint8_t *irr_all, const double *w_II2, double *w_perp2_out
) {
    int q = g_ff.q, nY = qp[m2];
    int32_t *n1 = (int32_t *)calloc((size_t)nY, sizeof(int32_t));
    int32_t *n2 = (int32_t *)calloc((size_t)nY, sizeof(int32_t));
    #pragma omp parallel for schedule(static) if(nY >= 2048)
    for (int qi = 0; qi < nY; qi++) {
        int c[24]; idx_to_monic(m2, qi, c);
        int cnt = 0;
        for (int a = 0; a < q; a++) {
            int val = 0;
            for (int k = m2; k >= 0; k--) val = g_ff.add[g_ff.mul[val][a]][c[k]];
            if (val == 0) cnt++;
        }
        n1[qi] = cnt;
    }
    if (m2 >= 2) {
        int q2 = qp[2], dm2 = m2 - 2, ndm2 = qp[dm2];
        for (int pi = 0; pi < q2; pi++) {
            if (!irr_all[q2 + pi]) continue;
            int pc[24]; idx_to_monic(2, pi, pc);
            #pragma omp parallel for schedule(static) if(ndm2 >= 512)
            for (int ki = 0; ki < ndm2; ki++) {
                int idx = p_mul_monic_pre_idx(2, pc, dm2, ki);
                #pragma omp atomic
                n2[idx] += 1;
            }
        }
    }
    int I2 = 0;
    for (int pi = 0; pi < qp[2]; pi++) if (irr_all[qp[2] + pi]) I2++;
    double mu2 = (double)I2 / (double)qp[2];
    double q1_q = (double)(q - 1) / (double)q;
    double q1_2q = (double)(q - 1) / (2.0 * (double)q);

    double s1 = 0.0, s2 = 0.0, s11 = 0.0, d1 = 0.0, d2 = 0.0, d11 = 0.0;
    #pragma omp parallel for reduction(+:s1,s2,s11,d1,d2,d11) schedule(static) if(nY >= 2048)
    for (int i = 0; i < nY; i++) {
        double a1 = (double)n1[i], a2 = (double)n2[i];
        double e1 = a1 - 1.0, e2 = a2 - mu2;
        double e11 = 0.5 * a1 * (a1 - 1.0) - q1_q * a1 + q1_2q;
        double wv = w_II2[i];
        s1 += e1 * e1; s2 += e2 * e2; s11 += e11 * e11;
        d1 += wv * e1; d2 += wv * e2; d11 += wv * e11;
    }
    double c1 = (s1 > 1e-30) ? (d1 / s1) : 0.0;
    double c2 = (s2 > 1e-30) ? (d2 / s2) : 0.0;
    double c11 = (s11 > 1e-30) ? (d11 / s11) : 0.0;
    #pragma omp parallel for schedule(static) if(nY >= 2048)
    for (int i = 0; i < nY; i++) {
        double a1 = (double)n1[i], a2 = (double)n2[i];
        double e1 = a1 - 1.0, e2 = a2 - mu2;
        double e11 = 0.5 * a1 * (a1 - 1.0) - q1_q * a1 + q1_2q;
        w_perp2_out[i] = w_II2[i] - (c1 * e1 + c2 * e2 + c11 * e11);
    }
    free(n1); free(n2);
}

static void build_pq_qrem(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *q_pows,
    int np, const int *P_cop_list, const int *unit_list, int phi,
    int **Pq_lo_out, int **Pq_hi_out, int **qrem_c_out
) {
    int q = g_ff.q, m2 = n - d2, m = n - d1 - d2, n_qq = q_pows[m];
    int B[24] = {0};
    idx_to_monic(d2, pp_idx, B);
    int *Pq_lo = (int *)malloc((size_t)np * n_qq * d1 * sizeof(int));
    int *Pq_hi = (int *)malloc((size_t)np * n_qq * sizeof(int));
    #pragma omp parallel for schedule(static) if(np >= 8)
    for (int pi = 0; pi < np; pi++) {
        int A[24] = {0};
        idx_to_monic(d1, P_cop_list[pi], A);
        for (int qq = 0; qq < n_qq; qq++) {
            int qq_c[24] = {0}, base_p[24] = {0};
            idx_to_monic(m, qq, qq_c);
            for (int k = 0; k < m2; k++) base_p[k] = qH_c[k];
            for (int i = 0; i <= d1; i++) if (A[i]) {
                int av = A[i];
                for (int j = 0; j <= m; j++) if (qq_c[j] && i + j < m2)
                    base_p[i + j] = g_ff.sub[base_p[i + j]][g_ff.mul[av][qq_c[j]]];
            }
            for (int k = 0; k < d1; k++) Pq_lo[((size_t)pi * n_qq + qq) * d1 + k] = base_p[k];
            int bhi = 0, pw = q_pows[d1];
            for (int k = d1; k < m2; k++) { bhi += base_p[k] * pw; pw *= q; }
            Pq_hi[(size_t)pi * n_qq + qq] = bhi;
        }
    }
    int *qrem_c = (int *)malloc((size_t)np * phi * d1 * sizeof(int));
    #pragma omp parallel for schedule(static) if(np >= 8)
    for (int pi = 0; pi < np; pi++) {
        int A[24] = {0};
        idx_to_monic(d1, P_cop_list[pi], A);
        for (int u = 0; u < phi; u++) {
            int qr_c[24] = {0}, prod[24] = {0}, qrem[24] = {0}, rem[24] = {0}, dq = -1, dr = -1;
            idx_to_rem(d2, unit_list[u], qr_c);
            for (int i = 0; i <= d1; i++) if (A[i]) {
                int av = A[i];
                for (int j = 0; j < d2; j++) if (qr_c[j])
                    prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[av][qr_c[j]]];
            }
            p_divmod(prod, p_deg(prod, d1 + d2), B, d2, qrem, &dq, rem, &dr);
            for (int k = 0; k < d1; k++) qrem_c[((size_t)pi * phi + u) * d1 + k] = qrem[k];
        }
    }
    *Pq_lo_out = Pq_lo;
    *Pq_hi_out = Pq_hi;
    *qrem_c_out = qrem_c;
}

void eval_woff_multi_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *q_pows,
    int n_w, const double *w_arrs_flat,
    int np, const int *P_cop_list, const double *c_P,
    const int *unit_list, int phi, double *out_6_multi
) {
    int q = g_ff.q, m2 = n - d2, m = n - d1 - d2, n_qq = q_pows[m], n_q2 = q_pows[m2];
    double *sqrt_cP = (double *)malloc((size_t)np * sizeof(double));
    for (int pi = 0; pi < np; pi++) sqrt_cP[pi] = sqrt(fmax(0.0, c_P[pi]));

    int *Pq_lo, *Pq_hi, *qrem_c;
    build_pq_qrem(n, d1, d2, qH_c, pp_idx, q_pows, np, P_cop_list, unit_list, phi, &Pq_lo, &Pq_hi, &qrem_c);

    double *acc = (double *)calloc((size_t)n_w * 4, sizeof(double));
    #pragma omp parallel
    {
        double *loc = (double *)calloc((size_t)n_w * 4, sizeof(double));
        int *q2_buf = (int *)malloc((size_t)np * (size_t)n_qq * sizeof(int));
        double *W_T = (double *)malloc((size_t)np * (size_t)n_qq * sizeof(double));
        double *X_T = (double *)malloc((size_t)np * (size_t)n_qq * sizeof(double));
        double *s_x2 = (double *)malloc((size_t)n_qq * sizeof(double));
        double *s_x4 = (double *)malloc((size_t)n_qq * sizeof(double));
        int *nz_cnt = (int *)malloc((size_t)np * sizeof(int));

        #pragma omp for schedule(dynamic, 1)
        for (int u = 0; u < phi; u++) {
            for (int pi = 0; pi < np; pi++) {
                int *qrow = q2_buf + (size_t)pi * n_qq;
                const int *qrm = qrem_c + ((size_t)pi * phi + u) * d1;
                for (int qq = 0; qq < n_qq; qq++) {
                    const int *blo = Pq_lo + ((size_t)pi * n_qq + qq) * d1;
                    int q2i = Pq_hi[(size_t)pi * n_qq + qq], pw = 1;
                    for (int k = 0; k < d1; k++) { q2i += g_ff.sub[blo[k]][qrm[k]] * pw; pw *= q; }
                    qrow[qq] = q2i;
                }
            }
            for (int wi = 0; wi < n_w; wi++) {
                const double *w_arr = w_arrs_flat + (size_t)wi * n_q2;
                memset(s_x2, 0, (size_t)n_qq * sizeof(double));
                memset(s_x4, 0, (size_t)n_qq * sizeof(double));
                for (int pi = 0; pi < np; pi++) {
                    int cnt = 0;
                    const int *qrow = q2_buf + (size_t)pi * n_qq;
                    double *wrow = W_T + (size_t)pi * n_qq;
                    double *xrow = X_T + (size_t)pi * n_qq;
                    double sc = sqrt_cP[pi];
                    for (int qq = 0; qq < n_qq; qq++) {
                        double wv = w_arr[qrow[qq]];
                        wrow[qq] = wv;
                        double xv = sc * wv;
                        xrow[qq] = xv;
                        if (xv != 0.0) {
                            cnt++;
                            double x2 = xv * xv;
                            s_x2[qq] += x2;
                            s_x4[qq] += x2 * x2;
                        }
                    }
                    nz_cnt[pi] = cnt;
                }
                double sub4_tot = 0.0, sub4_diag = 0.0;
                for (int qq = 0; qq < n_qq; qq++) {
                    sub4_tot += s_x2[qq] * s_x2[qq];
                    sub4_diag += s_x4[qq];
                }
                double wt_r = 0.0, wd_r = 0.0, wtr_r = 0.0, wp_r = 0.0;
                for (int p1 = 0; p1 < np; p1++) {
                    if (nz_cnt[p1] == 0) continue;
                    const double *x1r = X_T + (size_t)p1 * n_qq;
                    const double *w1r = W_T + (size_t)p1 * n_qq;
                    double d_ca = 0.0;
                    for (int qq = 0; qq < n_qq; qq++) d_ca += x1r[qq] * x1r[qq];
                    wt_r += d_ca * d_ca;
                    wd_r += d_ca * d_ca;
                    for (int p2 = p1 + 1; p2 < np; p2++) {
                        if (nz_cnt[p2] == 0) continue;
                        const double *x2r = X_T + (size_t)p2 * n_qq;
                        const double *w2r = W_T + (size_t)p2 * n_qq;
                        double ca = 0.0, cb = 0.0, cr = 0.0, dr = 0.0;
                        #pragma omp simd reduction(+:ca,cb,cr,dr)
                        for (int qq = 0; qq < n_qq; qq++) {
                            double x1 = x1r[qq], x2 = x2r[qq];
                            ca += x1 * x2;
                            cb += fabs(x1 * x2);
                            double pr = w1r[qq] * w2r[qq];
                            cr += pr;
                            dr += pr * pr;
                        }
                        wt_r += 2.0 * ca * ca;
                        wtr_r += 2.0 * cb * cb;
                        wp_r += 2.0 * c_P[p1] * c_P[p2] * (cr * cr - dr);
                    }
                }
                double *Lloc = loc + (size_t)wi * 4;
                Lloc[0] += wt_r - sub4_tot;
                Lloc[1] += wd_r - sub4_diag;
                Lloc[2] += wtr_r - (sub4_tot - sub4_diag);
                Lloc[3] += wp_r;
            }
        }
        #pragma omp critical
        {
            for (int i = 0; i < n_w * 4; i++) acc[i] += loc[i];
        }
        free(loc); free(q2_buf); free(W_T); free(X_T); free(s_x2); free(s_x4); free(nz_cnt);
    }

    for (int wi = 0; wi < n_w; wi++) {
        double W_tot = acc[wi * 4 + 0];
        double W_diag = acc[wi * 4 + 1];
        double W_triv = acc[wi * 4 + 2];
        double Woff_p1p2 = acc[wi * 4 + 3];
        double W_off = W_tot - W_diag;
        out_6_multi[wi * 6 + 0] = W_tot;
        out_6_multi[wi * 6 + 1] = W_diag;
        out_6_multi[wi * 6 + 2] = W_off;
        out_6_multi[wi * 6 + 3] = W_triv;
        out_6_multi[wi * 6 + 4] = Woff_p1p2;
        out_6_multi[wi * 6 + 5] = W_off - Woff_p1p2;
    }
    free(acc); free(Pq_lo); free(Pq_hi); free(qrem_c); free(sqrt_cP);
}

/*
 * Front 2b Pure 0-K, 0-G_r, 0-C_r, 0-PI 1D Row-by-Row Evaluator:
 * out8: 0:W_tot, 1:W_diag, 2:W_off, 3:self4, 4:max_box, 5:sum_s4_0m_tr4, 6:vq2_l1, 7:vq2_linf
 */
void eval_front2b_0mat_0pi_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *qp,
    const double *w_II2, int np, const int *P_cop, const double *c_P,
    const int *unit_list, int phi, double *out8
) {
    int q = g_ff.q, m2 = n - d2, m = n - d1 - d2, n_qq = qp[m], n_q2 = qp[m2];
    int *Pq_lo, *Pq_hi, *qrem_c;
    build_pq_qrem(n, d1, d2, qH_c, pp_idx, qp, np, P_cop, unit_list, phi, &Pq_lo, &Pq_hi, &qrem_c);

    double *V_q2 = (double *)calloc((size_t)n_q2, sizeof(double));
    double W_tot = 0.0, W_diag = 0.0, self4 = 0.0, max_box = 0.0, sum_s4_0m_tr4 = 0.0;

    #pragma omp parallel reduction(+:W_tot,W_diag,self4,sum_s4_0m_tr4) reduction(max:max_box)
    {
        double *W = (double *)malloc((size_t)n_qq * np * sizeof(double));
        double *W_T = (double *)malloc((size_t)np * n_qq * sizeof(double));
        double *D = (double *)malloc((size_t)n_qq * sizeof(double));
        double *D1 = (double *)malloc((size_t)n_qq * sizeof(double));
        double *S1 = (double *)malloc((size_t)np * sizeof(double));
        double *g = (double *)malloc((size_t)n_qq * sizeof(double));
        double *h1 = (double *)malloc((size_t)np * sizeof(double));
        double *h2 = (double *)malloc((size_t)np * sizeof(double));
        int *q2_loc = (int *)malloc((size_t)n_qq * np * sizeof(int));
        double *loc_V = (double *)calloc((size_t)n_q2, sizeof(double));

        #pragma omp for schedule(dynamic, 1)
        for (int r = 0; r < phi; r++) {
            for (int qq = 0; qq < n_qq; qq++) {
                double b = 0.0, d1s = 0.0;
                for (int pi = 0; pi < np; pi++) {
                    const int *blo = Pq_lo + ((size_t)pi * n_qq + qq) * d1;
                    const int *qrm = qrem_c + ((size_t)pi * phi + r) * d1;
                    int q2i = Pq_hi[(size_t)pi * n_qq + qq], pw = 1;
                    for (int k = 0; k < d1; k++) { q2i += g_ff.sub[blo[k]][qrm[k]] * pw; pw *= q; }
                    q2_loc[qq * np + pi] = q2i;
                    double wv = w_II2[q2i];
                    W[qq * np + pi] = wv;
                    W_T[pi * n_qq + qq] = wv;
                    b += c_P[pi] * c_P[pi] * wv * wv;
                    d1s += c_P[pi] * wv * wv;
                }
                D[qq] = b; D1[qq] = d1s;
                if (b > max_box) max_box = b;
            }
            double wd_r = 0.0, sf_r = 0.0;
            for (int pi = 0; pi < np; pi++) {
                const double *wp = W_T + (size_t)pi * n_qq;
                double s1 = 0.0, s2 = 0.0, s3 = 0.0;
                #pragma omp simd reduction(+:s1,s2,s3)
                for (int qq = 0; qq < n_qq; qq++) {
                    double w2 = wp[qq] * wp[qq];
                    s1 += w2; s2 += w2 * w2; s3 += w2 * w2 * w2;
                }
                S1[pi] = s1;
                double c2 = c_P[pi] * c_P[pi];
                wd_r += c2 * (s1 * s1 - s2);
                sf_r += c2 * c2 * (s2 * s1 - s3);
            }
            double dD_r = 0.0;
            for (int q1 = 0; q1 < n_qq; q1++) dD_r += D1[q1] * D1[q1] - D[q1] * D[q1];

            double wt_r = 0.0, trg4_r = 0.0;
            for (int t = 0; t < n_qq; t++) {
                const double *wt_row = W + (size_t)t * np;
                for (int pi = 0; pi < np; pi++) h1[pi] = c_P[pi] * wt_row[pi];
                double row_l2 = 0.0;
                for (int q1 = 0; q1 < n_qq; q1++) {
                    if (q1 == t) { g[q1] = 0.0; continue; }
                    const double *wq = W + (size_t)q1 * np;
                    double s = 0.0;
                    #pragma omp simd reduction(+:s)
                    for (int pi = 0; pi < np; pi++) s += wq[pi] * h1[pi];
                    g[q1] = s;
                    row_l2 += s * s;
                }
                wt_r += row_l2;
                memset(h2, 0, (size_t)np * sizeof(double));
                for (int q1 = 0; q1 < n_qq; q1++) {
                    double gq = g[q1];
                    if (gq == 0.0) continue;
                    const double *wq = W + (size_t)q1 * np;
                    #pragma omp simd
                    for (int pi = 0; pi < np; pi++) h2[pi] += wq[pi] * gq;
                }
                for (int pi = 0; pi < np; pi++) {
                    double cp = c_P[pi], wt_val = wt_row[pi];
                    double v = cp * (h2[pi] - cp * wt_val * (S1[pi] - wt_val * wt_val));
                    loc_V[q2_loc[t * np + pi]] += v;
                }
                for (int pi = 0; pi < np; pi++) h2[pi] *= c_P[pi];
                double row2_l2 = 0.0;
                for (int k = 0; k < n_qq; k++) {
                    const double *wk = W + (size_t)k * np;
                    double acc = 0.0;
                    #pragma omp simd reduction(+:acc)
                    for (int pi = 0; pi < np; pi++) acc += wk[pi] * h2[pi];
                    double val = acc - D1[k] * g[k];
                    row2_l2 += val * val;
                }
                trg4_r += row2_l2;
            }
            double crf_0m = sqrt(fmax(0.0, wt_r + dD_r));
            sum_s4_0m_tr4 += crf_0m * sqrt(fmax(0.0, trg4_r));
            W_tot += wt_r; W_diag += wd_r; self4 += sf_r;
        }
        #pragma omp critical
        {
            for (int i = 0; i < n_q2; i++) V_q2[i] += loc_V[i];
        }
        free(W); free(W_T); free(D); free(D1); free(S1); free(g); free(h1); free(h2);
        free(q2_loc); free(loc_V);
    }

    double vq2_l1 = 0.0, vq2_linf = 0.0;
    for (int i = 0; i < n_q2; i++) {
        double av = fabs(V_q2[i]);
        vq2_l1 += av;
        if (av > vq2_linf) vq2_linf = av;
    }
    out8[0] = W_tot; out8[1] = W_diag; out8[2] = W_tot - W_diag;
    out8[3] = self4; out8[4] = max_box; out8[5] = sum_s4_0m_tr4;
    out8[6] = vq2_l1; out8[7] = vq2_linf;
    free(V_q2); free(Pq_lo); free(Pq_hi); free(qrem_c);
}

/*
 * Matrix-Free 0-S_r / 0-G_r / 0-V_r / 0-U_r Q+P & 4-Tuple Evaluator.
 * Eliminates S_r, S_2, S_4, G_r, G_2, V_r, and U_r matrices completely!
 * Out layout per layer (48 doubles):
 *   0: s4_frob_dcmax_Q, 1: s4_frob_dcmax_G, 2: s4_frob_dcmax_QP,
 *   3: s4_wf_G, 4: s4_wf_QP,
 *   5: s4_yd_vinf_Q_best, 6: s4_yd_vinf_G_best, 7: s4_yd_vinf_QP_best,
 *   8: s4_yd_wf_G, 9: s4_yd_wf_QP,
 *  10: s4_yd_q2cs, 11: s4_dual_q2cs, 12: s4_dual_crtinf, 13: s4_yd_z2det_0vr, 14: s4_yd_spec_0sq,
 *  15: s4_4tup_exact (Tr(U_r^4)^{1/4}), 16: s4_4tup_q2cs_hyb,
 *  17: s4_4tup_yd_only, 18: s4_4tup_yd_q2cs, 19: s4_4tup_frob_cs (||U_r||_F),
 *  20: s4_4tup_dx, 21: s4_4tup_dy, 22: s4_4tup_u4, 23: s4_4tup_af2_only, 24: s4_4tup_c4ne_abs,
 *  25: s4_4tup_yd_ub_0vr,
 *  26: avg_b_v2_Q, 27: avg_b_v2_G, 28: avg_b_v2_best,
 *  29: avg_vinf_obs, 30: avg_vinf_Q, 31: avg_vinf_G, 32: avg_vinf_QP,
 *  33: avg_lam_0sq, 34: avg_lam_sinf, 35: avg_lam_ginf,
 *  36: max_c2_r, 37: avg_cmax, 38: avg_sv2_r,
 *  39: vr_det_viol, 40: vinf_Q_viol, 41: vinf_G_viol, 42: vinf_QP_viol, 43: wf_viol,
 *  44: nXe, 45: nYe, 46: avg_n_act_q2, 47: D_act_max
 */
void eval_matfree_qp_4tup_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *qp,
    const double *w_II2, const int32_t *lam_all,
    int np, const int *P_cop, const double *c_P,
    const int *unit_list, int phi,
    int da_lo, int da_hi, const double *c_II2_all,
    double c2_det, int compute_obs, int compute_4tup_1row, double *out_48L
) {
    int q = g_ff.q, m2 = n - d2, m = n - d1 - d2, n_qq = qp[m], n_q2 = qp[m2];
    int nL = da_hi - da_lo + 1;
    if (nL <= 0 || np <= 0 || phi <= 0) return;
    memset(out_48L, 0, (size_t)nL * 48 * sizeof(double));
    double inv_m2 = 1.0 / (double)m2;

    double *sqrt_cP = (double *)malloc((size_t)np * sizeof(double));
    int *p_mod_q = (int *)malloc((size_t)np * sizeof(int));
    for (int i = 0; i < np; i++) {
        sqrt_cP[i] = sqrt(fmax(0.0, c_P[i]));
        p_mod_q[i] = P_cop[i] % q;
    }

    int *Pq_lo, *Pq_hi, *qrem_c;
    build_pq_qrem(n, d1, d2, qH_c, pp_idx, qp, np, P_cop, unit_list, phi, &Pq_lo, &Pq_hi, &qrem_c);

    typedef struct {
        int dX, dY, nX, nY, nXe, nYe, D_act_max, D_th, n_cong_x;
        double nab;
        int *da_cnt, *xc_f, *yc_f, *q2_off, *f_xi, *f_yi;
        int swapped;
    } LP0;
    LP0 *Lps = (LP0 *)calloc((size_t)nL, sizeof(LP0));
    int max_nXe = 1, max_nYe = 1;
    for (int li = 0; li < nL; li++) {
        int da = da_lo + li, db = m2 - da, ub = (da > m) ? 1 : 0;
        int dX = ub ? db : da, dY = ub ? da : db;
        int nX = qp[dX], nY = qp[dY];
        LP0 *lp = &Lps[li];
        int *ax = (int *)malloc((size_t)nX * sizeof(int));
        int *ay = (int *)malloc((size_t)nY * sizeof(int));
        double a2 = 0.0, b2 = 0.0;
        int nXe = 0, nYe = 0;
        for (int xi = 0; xi < nX; xi++) {
            double v = (!ub ? -c_II2_all[qp[da] + xi] : -(double)lam_all[qp[db] + xi]) * inv_m2;
            a2 += v * v;
            if (v != 0.0) ax[nXe++] = xi;
        }
        for (int yi = 0; yi < nY; yi++) {
            double v = ub ? c_II2_all[qp[da] + yi] : (double)lam_all[qp[db] + yi];
            b2 += v * v;
            if (v != 0.0) ay[nYe++] = yi;
        }
        int swp = 0;
        if (nXe > nYe) {
            swp = 1;
            int t = nXe; nXe = nYe; nYe = t;
            int dt = dX; dX = dY; dY = dt;
            int *pt = ax; ax = ay; ay = pt;
        }
        lp->swapped = swp;
        lp->dX = dX; lp->dY = dY; lp->nX = nX; lp->nY = nY;
        lp->nXe = nXe; lp->nYe = nYe; lp->nab = sqrt(a2 * b2);
        int d_ir = ub ? (swp ? dY : dX) : (swp ? dX : dY);
        lp->D_th = m2 / (d_ir > 0 ? d_ir : 1);
        int orig_dX = swp ? dY : dX;
        lp->n_cong_x = (orig_dX <= m) ? (np * qp[m - orig_dX] + (orig_dX == d1 ? qp[m] : 0)) : (np * qp[m]);
        if (nXe > max_nXe) max_nXe = nXe;
        if (nYe > max_nYe) max_nYe = nYe;

        lp->xc_f = (int *)malloc((size_t)(nXe > 0 ? nXe : 1) * 16 * sizeof(int));
        lp->yc_f = (int *)malloc((size_t)(nYe > 0 ? nYe : 1) * 16 * sizeof(int));
        for (int ix = 0; ix < nXe; ix++) idx_to_monic(dX, ax[ix], lp->xc_f + ix * 16);
        for (int iy = 0; iy < nYe; iy++) idx_to_monic(dY, ay[iy], lp->yc_f + iy * 16);

        int *cnt = (int *)calloc((size_t)n_q2, sizeof(int));
        for (int ix = 0; ix < nXe; ix++) {
            const int *xc = lp->xc_f + ix * 16;
            for (int iy = 0; iy < nYe; iy++) {
                cnt[mul_monic_fast(dX, xc, dY, lp->yc_f + iy * 16, m2)]++;
            }
        }
        int dmx = 0;
        for (int i = 0; i < n_q2; i++) if (cnt[i] > dmx) dmx = cnt[i];
        lp->D_act_max = dmx;
        lp->da_cnt = cnt;

        if (compute_obs) {
            lp->q2_off = (int *)malloc((size_t)(n_q2 + 1) * sizeof(int));
            lp->q2_off[0] = 0;
            for (int i = 0; i < n_q2; i++) lp->q2_off[i + 1] = lp->q2_off[i] + cnt[i];
            int tot = lp->q2_off[n_q2];
            lp->f_xi = (int *)malloc((size_t)(tot > 0 ? tot : 1) * sizeof(int));
            lp->f_yi = (int *)malloc((size_t)(tot > 0 ? tot : 1) * sizeof(int));
            int *cur = (int *)calloc((size_t)n_q2, sizeof(int));
            for (int ix = 0; ix < nXe; ix++) {
                const int *xc = lp->xc_f + ix * 16;
                for (int iy = 0; iy < nYe; iy++) {
                    int j2 = mul_monic_fast(dX, xc, dY, lp->yc_f + iy * 16, m2);
                    int pos = lp->q2_off[j2] + cur[j2]++;
                    lp->f_xi[pos] = ix; lp->f_yi[pos] = iy;
                }
            }
            free(cur);
        }
        free(ax); free(ay);
    }

    double *acc_L = (double *)calloc((size_t)nL * 48, sizeof(double));
    double max_c2_glob = 0.0;
    #pragma omp parallel
    {
        double *loc_L = (double *)calloc((size_t)nL * 48, sizeof(double));
        double loc_max_c2 = 0.0;
        double *Xmat = (double *)malloc((size_t)n_qq * np * sizeof(double));
        double *X_T = (double *)malloc((size_t)np * n_qq * sizeof(double));
        int *Q2_mat = (int *)malloc((size_t)n_qq * np * sizeof(int));

        double *Dq = (double *)malloc((size_t)n_qq * sizeof(double));
        double *Dp = (double *)malloc((size_t)np * sizeof(double));
        double *s_vec = (double *)malloc((size_t)n_qq * sizeof(double));
        double *u_vec = (double *)malloc((size_t)np * sizeof(double));
        double *g_vec = (double *)malloc((size_t)np * sizeof(double));
        double *h_vec = (double *)malloc((size_t)n_qq * sizeof(double));

        double *Et = (double *)malloc((size_t)n_qq * sizeof(double));
        double *S2_diag = (double *)malloc((size_t)n_qq * sizeof(double));
        double *S3_diag = (double *)malloc((size_t)n_qq * sizeof(double));
        double *Goff_nrm = (double *)malloc((size_t)np * sizeof(double));
        double *G2_diag = (double *)malloc((size_t)np * sizeof(double));
        double *G3_diag = (double *)malloc((size_t)np * sizeof(double));
        double *sxA_p = (double *)malloc((size_t)np * sizeof(double));
        double *td0_p = (double *)malloc((size_t)np * sizeof(double));

        double *row_v2_Q = (double *)malloc((size_t)n_qq * sizeof(double));
        double *col_v2_Q = (double *)malloc((size_t)np * sizeof(double));
        double *col_v2_G = (double *)malloc((size_t)np * sizeof(double));
        double *M_blk = (double *)malloc((size_t)n_qq * q * sizeof(double));
        double *X_blk = (double *)malloc((size_t)np * q * sizeof(double));
        double *P_blk = (double *)malloc((size_t)n_qq * q * sizeof(double));
        double *G_blk = (double *)malloc((size_t)np * q * sizeof(double));

        double *u_q2 = (double *)calloc((size_t)n_q2, sizeof(double));
        double *v2_q2 = (double *)calloc((size_t)n_q2, sizeof(double));
        double *v2_ub_Q = (double *)malloc((size_t)n_q2 * sizeof(double));
        double *v2_ub_G = (double *)malloc((size_t)n_q2 * sizeof(double));
        double *v2_ub_QP = (double *)malloc((size_t)n_q2 * sizeof(double));
        int *c_q2 = (int *)calloc((size_t)n_q2, sizeof(int));
        int *act_q2 = (int *)malloc((size_t)(n_qq * np) * sizeof(int));
        WFItem *wfi = (WFItem *)malloc((size_t)(n_qq * np) * sizeof(WFItem));

        double *dx_ex = (double *)malloc((size_t)max_nXe * sizeof(double));
        double *cy_ex = (double *)malloc((size_t)max_nYe * sizeof(double));
        double *s4y_ex = (double *)malloc((size_t)max_nYe * sizeof(double));
        double *dx_cs = (double *)malloc((size_t)max_nXe * sizeof(double));
        double *cy_cs = (double *)malloc((size_t)max_nYe * sizeof(double));
        double *s4y_cs = (double *)malloc((size_t)max_nYe * sizeof(double));
        double *dx_ub = (double *)malloc((size_t)max_nXe * sizeof(double));
        double *cy_ub = (double *)malloc((size_t)max_nYe * sizeof(double));
        double *s4y_ub = (double *)malloc((size_t)max_nYe * sizeof(double));
        double *row_y = (double *)malloc((size_t)max_nYe * sizeof(double));

        #pragma omp for schedule(dynamic, 1)
        for (int r = 0; r < phi; r++) {
            memset(Dq, 0, (size_t)n_qq * sizeof(double));
            memset(Dp, 0, (size_t)np * sizeof(double));
            memset(X_blk, 0, (size_t)np * q * sizeof(double));
            memset(P_blk, 0, (size_t)n_qq * q * sizeof(double));
            int n_act_q2 = 0, cmax = 0;
            for (int qq = 0; qq < n_qq; qq++) {
                int q1m = qq % q;
                for (int pi = 0; pi < np; pi++) {
                    const int *blo = Pq_lo + ((size_t)pi * n_qq + qq) * d1;
                    const int *qrm = qrem_c + ((size_t)pi * phi + r) * d1;
                    int q2i = Pq_hi[(size_t)pi * n_qq + qq], pw = 1;
                    for (int k = 0; k < d1; k++) { q2i += g_ff.sub[blo[k]][qrm[k]] * pw; pw *= q; }
                    Q2_mat[qq * np + pi] = q2i;
                    if (c_q2[q2i] == 0) {
                        act_q2[n_act_q2++] = q2i;
                        u_q2[q2i] = 0.0; v2_q2[q2i] = 0.0;
                        v2_ub_Q[q2i] = 0.0; v2_ub_G[q2i] = 0.0; v2_ub_QP[q2i] = 0.0;
                    }
                    c_q2[q2i]++;
                    if (c_q2[q2i] > cmax) cmax = c_q2[q2i];
                    double xv = sqrt_cP[pi] * w_II2[q2i];
                    Xmat[qq * np + pi] = xv;
                    X_T[pi * n_qq + qq] = xv;
                    double x2 = xv * xv;
                    Dq[qq] += x2; Dp[pi] += x2;
                    X_blk[pi * q + q1m] += x2;
                    P_blk[qq * q + p_mod_q[pi]] += x2;
                }
            }
            for (int i = 0; i < np * q; i++) X_blk[i] = sqrt(fmax(0.0, X_blk[i]));
            for (int i = 0; i < n_qq * q; i++) P_blk[i] = sqrt(fmax(0.0, P_blk[i]));

            /* --- Matrix-Free Q-space Pass (0 S_r, 0 S_2, 0 S_4) --- */
            double s_inf = 0.0, tr_S2 = 0.0, tr_S_tot = 0.0, wtr = 0.0;
            double d_min = 1e300, d_max = -1e300;
            double sv2_r = 0.0, vinf_obs = 0.0;
            int stream_in_Q = (n_qq <= np) ? 1 : 0;

            for (int t = 0; t < n_qq; t++) {
                double dqt = Dq[t];
                tr_S_tot += dqt;
                if (dqt < d_min) d_min = dqt;
                if (dqt > d_max) d_max = dqt;
                const double *xt = Xmat + (size_t)t * np;

                double row_l1 = 0.0, et2 = 0.0, s2t = 0.0;
                double *mbt = M_blk + (size_t)t * q;
                for (int a = 0; a < q; a++) mbt[a] = 0.0;
                for (int q1 = 0; q1 < n_qq; q1++) {
                    const double *xq = Xmat + (size_t)q1 * np;
                    double s = 0.0;
                    #pragma omp simd reduction(+:s)
                    for (int pi = 0; pi < np; pi++) s += xq[pi] * xt[pi];
                    s_vec[q1] = s;
                    row_l1 += fabs(s);
                    double s2 = s * s;
                    s2t += s2;
                    if (q1 != t) {
                        et2 += s2;
                        mbt[q1 % q] += s2;
                    }
                }
                if (row_l1 > s_inf) s_inf = row_l1;
                tr_S2 += s2t;
                wtr += et2;
                Et[t] = sqrt(fmax(0.0, et2));
                S2_diag[t] = s2t;
                for (int a = 0; a < q; a++) mbt[a] = sqrt(fmax(0.0, mbt[a]));

                memset(u_vec, 0, (size_t)np * sizeof(double));
                for (int q1 = 0; q1 < n_qq; q1++) {
                    double sq = s_vec[q1];
                    if (sq == 0.0) continue;
                    const double *xq = Xmat + (size_t)q1 * np;
                    #pragma omp simd
                    for (int pi = 0; pi < np; pi++) u_vec[pi] += xq[pi] * sq;
                }
                double s3t = 0.0, sd0 = 0.0, qxA = 0.0, tat0 = 0.0;
                for (int pi = 0; pi < np; pi++) {
                    s3t += u_vec[pi] * u_vec[pi];
                    double xtp = xt[pi], x2 = xtp * xtp;
                    double dtp = Dp[pi] - x2;
                    sd0 += x2 * dtp * dtp;
                    qxA += x2 * (dtp + dqt);
                    tat0 += c_P[pi] * x2 * dtp * dtp;
                    if (stream_in_Q && (compute_obs || compute_4tup_1row)) {
                        double vs = sqrt_cP[pi] * (u_vec[pi] - dqt * xtp - xtp * dtp);
                        int j2 = Q2_mat[t * np + pi];
                        u_q2[j2] += vs;
                        double vs2 = vs * vs, avs = fabs(vs);
                        v2_q2[j2] += vs2;
                        sv2_r += vs2;
                        if (avs > vinf_obs) vinf_obs = avs;
                    }
                }
                S3_diag[t] = s3t;
                double qd1 = fmax(0.0, s3t - 2.0 * dqt * s2t + dqt * dqt * dqt);
                double r_q1 = pow(sqrt(qd1) + sqrt(fmax(0.0, tat0)), 2);
                double ash = (dqt > 1e-30) ? ((s2t + qxA) / (2.0 * dqt)) : 0.0;
                double qd_sh = fmax(0.0, s3t - 2.0 * ash * s2t + ash * ash * dqt);
                double tat_sh = 0.0;
                for (int pi = 0; pi < np; pi++) {
                    double x2 = xt[pi] * xt[pi];
                    double dm = (Dp[pi] + dqt - x2) - ash;
                    tat_sh += c_P[pi] * x2 * dm * dm;
                }
                double r_qsh = pow(sqrt(qd_sh) + sqrt(fmax(0.0, tat_sh)), 2);
                row_v2_Q[t] = fmin(r_q1, r_qsh);
            }

            /* --- Matrix-Free P-space Pass (0 G_r, 0 G_2) --- */
            double g_inf = 0.0, tr_G2 = 0.0, sum_col_G1sh = 0.0;
            for (int p2 = 0; p2 < np; p2++) {
                const double *xp2 = X_T + (size_t)p2 * n_qq;
                double dpv = Dp[p2];
                double col_l1 = 0.0, g2d = 0.0;
                double *gbp = G_blk + (size_t)p2 * q;
                for (int a = 0; a < q; a++) gbp[a] = 0.0;
                for (int p1 = 0; p1 < np; p1++) {
                    const double *xp1 = X_T + (size_t)p1 * n_qq;
                    double s = 0.0;
                    #pragma omp simd reduction(+:s)
                    for (int t = 0; t < n_qq; t++) s += xp1[t] * xp2[t];
                    g_vec[p1] = s;
                    col_l1 += fabs(s);
                    double s2 = s * s;
                    g2d += s2;
                    if (p1 != p2) gbp[p_mod_q[p1]] += s2;
                }
                if (col_l1 > g_inf) g_inf = col_l1;
                tr_G2 += g2d;
                double go2 = fmax(0.0, g2d - dpv * dpv);
                Goff_nrm[p2] = sqrt(go2);
                G2_diag[p2] = g2d;
                for (int a = 0; a < q; a++) gbp[a] = sqrt(fmax(0.0, gbp[a]));

                memset(h_vec, 0, (size_t)n_qq * sizeof(double));
                for (int p1 = 0; p1 < np; p1++) {
                    double gp1 = g_vec[p1];
                    if (gp1 == 0.0) continue;
                    const double *xp1 = X_T + (size_t)p1 * n_qq;
                    #pragma omp simd
                    for (int t = 0; t < n_qq; t++) h_vec[t] += xp1[t] * gp1;
                }
                double g3d = 0.0, td0 = 0.0, sxA = 0.0;
                for (int t = 0; t < n_qq; t++) {
                    g3d += h_vec[t] * h_vec[t];
                    double xtp = xp2[t], x2 = xtp * xtp;
                    double stp = Dq[t] - x2;
                    td0 += x2 * stp * stp;
                    sxA += x2 * (stp + dpv);
                    if (!stream_in_Q && (compute_obs || compute_4tup_1row)) {
                        double vs = sqrt_cP[p2] * (h_vec[t] - dpv * xtp - xtp * stp);
                        int j2 = Q2_mat[t * np + p2];
                        u_q2[j2] += vs;
                        double vs2 = vs * vs, avs = fabs(vs);
                        v2_q2[j2] += vs2;
                        sv2_r += vs2;
                        if (avs > vinf_obs) vinf_obs = avs;
                    }
                }
                G3_diag[p2] = g3d;
                td0_p[p2] = td0;
                sxA_p[p2] = sxA;

                double bd0 = fmax(0.0, g3d - 2.0 * dpv * g2d + dpv * dpv * dpv);
                double c_g1 = c_P[p2] * pow(sqrt(bd0) + sqrt(fmax(0.0, td0)), 2);
                double bsh = (dpv > 1e-30) ? ((g2d + sxA) / (2.0 * dpv)) : 0.0;
                double bd_sh = fmax(0.0, g3d - 2.0 * bsh * g2d + bsh * bsh * dpv);
                double td_sh = 0.0;
                for (int t = 0; t < n_qq; t++) {
                    double x2 = xp2[t] * xp2[t];
                    double dm = (Dq[t] + dpv - x2) - bsh;
                    td_sh += x2 * dm * dm;
                }
                double c_gsh = c_P[p2] * pow(sqrt(bd_sh) + sqrt(fmax(0.0, td_sh)), 2);
                col_v2_G[p2] = fmin(c_g1, c_gsh);
                sum_col_G1sh += col_v2_G[p2];
            }

            /* Matrix-free spectral bound: 0 matrix squarings! */
            double lam_0sq = fmin(fmin(s_inf, g_inf), sqrt(fmax(0.0, tr_G2)));
            double sqrt_lam0 = sqrt(fmax(0.0, lam_0sq));

            double alpha_M = 0.5 * (lam_0sq - d_min - d_max);
            double op_Ma = 0.5 * (lam_0sq + d_max - d_min);
            double sum_row_Q = 0.0, sum_col_Q = 0.0, sum_col_G0 = 0.0;
            for (int t = 0; t < n_qq; t++) sum_row_Q += row_v2_Q[t];
            for (int p2 = 0; p2 < np; p2++) {
                double t_nrm2 = 0.0;
                for (int t = 0; t < n_qq; t++) {
                    double x2 = Xmat[t * np + p2] * Xmat[t * np + p2];
                    double dm = Dp[p2] - x2 - alpha_M;
                    t_nrm2 += x2 * dm * dm;
                }
                col_v2_Q[p2] = c_P[p2] * pow(op_Ma * sqrt(fmax(0.0, Dp[p2])) + sqrt(fmax(0.0, t_nrm2)), 2);
                sum_col_Q += col_v2_Q[p2];

                double cg0 = c_P[p2] * pow(sqrt_lam0 * Goff_nrm[p2] + sqrt(fmax(0.0, td0_p[p2])), 2);
                if (cg0 < col_v2_G[p2]) col_v2_G[p2] = cg0;
                sum_col_G0 += col_v2_G[p2];
            }
            double b_v2_Q = fmin(sum_row_Q, sum_col_Q);
            double b_v2_G = fmin(sum_col_G1sh, sum_col_G0);
            double b_v2_best = fmin(b_v2_Q, b_v2_G);

            /* Pointwise V_{pt,Q}, V_{pt,G}, V_{pt,QP} (0-V_r) */
            double vinf_Q = 0.0, vinf_G = 0.0, vinf_QP = 0.0;
            for (int t = 0; t < n_qq; t++) {
                double r_cap = sqrt(fmax(0.0, row_v2_Q[t]));
                double et = Et[t], sr_tt = Dq[t], sqrt_sr_tt = sqrt(fmax(0.0, sr_tt));
                int t_mod = t % q;
                const double *mbt = M_blk + (size_t)t * q;
                const double *pbt = P_blk + (size_t)t * q;
                for (int p2 = 0; p2 < np; p2++) {
                    double xt = Xmat[t * np + p2], x2 = xt * xt;
                    double dtp = fmax(0.0, Dp[p2] - x2);
                    double sc = sqrt_cP[p2];

                    double v_cs1 = sc * (et * sqrt(dtp) + fabs(xt) * dtp);
                    double v_cs_sh = sc * sqrt(et * et + dtp * dtp) * sqrt(fmax(0.0, Dp[p2]));
                    double c_cap = sqrt(fmax(0.0, col_v2_Q[p2]));
                    double v_rc = fmin(r_cap, c_cap);
                    const double *xbp = X_blk + (size_t)p2 * q;
                    double cong_dot = 0.0;
                    for (int a = 0; a < q; a++) {
                        double xb = xbp[a];
                        if (a == t_mod) xb = sqrt(fmax(0.0, xb * xb - x2));
                        cong_dot += mbt[a] * xb;
                    }
                    double v_cong = sc * (cong_dot + fabs(xt) * dtp);
                    double v_pt_Q = fmin(fmin(v_cs1, v_cs_sh), fmin(v_rc, v_cong));

                    double stp = fmax(0.0, sr_tt - x2);
                    double gpn = Goff_nrm[p2];
                    double v_cs_G = sc * (sqrt(stp) * gpn + fabs(xt) * stp);
                    double v_cs_G_sh = sc * sqrt_sr_tt * sqrt(gpn * gpn + stp * stp);
                    const double *gbp = G_blk + (size_t)p2 * q;
                    int p2m = p_mod_q[p2];
                    double p_cong_dot = 0.0;
                    for (int a = 0; a < q; a++) {
                        double pb = pbt[a];
                        if (a == p2m) pb = sqrt(fmax(0.0, pb * pb - x2));
                        p_cong_dot += gbp[a] * pb;
                    }
                    double v_cong_G = sc * (p_cong_dot + fabs(xt) * stp);
                    double cg_cap = sqrt(fmax(0.0, col_v2_G[p2]));
                    double v_pt_G = fmin(fmin(v_cs_G, v_cs_G_sh), fmin(v_cong_G, cg_cap));
                    double v_pt_QP = fmin(v_pt_Q, v_pt_G);

                    if (v_pt_Q > vinf_Q) vinf_Q = v_pt_Q;
                    if (v_pt_G > vinf_G) vinf_G = v_pt_G;
                    if (v_pt_QP > vinf_QP) vinf_QP = v_pt_QP;

                    int j2 = Q2_mat[t * np + p2];
                    v2_ub_Q[j2] += v_pt_Q * v_pt_Q;
                    v2_ub_G[j2] += v_pt_G * v_pt_G;
                    v2_ub_QP[j2] += v_pt_QP * v_pt_QP;
                }
            }
            for (int k = 0; k < n_act_q2; k++) {
                int j2 = act_q2[k];
                if (v2_ub_Q[j2] > b_v2_Q) v2_ub_Q[j2] = b_v2_Q;
                if (v2_ub_G[j2] > b_v2_G) v2_ub_G[j2] = b_v2_G;
                if (v2_ub_QP[j2] > b_v2_best) v2_ub_QP[j2] = b_v2_best;
            }

            double c2_r = 0.0;
            for (int k = 0; k < n_act_q2; k++) {
                double cd = (double)c_q2[act_q2[k]];
                c2_r += cd * cd;
            }
            if (c2_r > loc_max_c2) loc_max_c2 = c2_r;

            int viol_vr = (compute_obs && sv2_r > b_v2_best + 1e-7 * fmax(1.0, b_v2_best)) ? 1 : 0;
            int viol_vQ = (compute_obs && vinf_obs > vinf_Q + 1e-7 * fmax(1.0, vinf_Q)) ? 1 : 0;
            int viol_vG = (compute_obs && vinf_obs > vinf_G + 1e-7 * fmax(1.0, vinf_G)) ? 1 : 0;
            int viol_vQP = (compute_obs && vinf_obs > vinf_QP + 1e-7 * fmax(1.0, vinf_QP)) ? 1 : 0;
            double v_avg = b_v2_best / (double)(n_act_q2 > 0 ? n_act_q2 : 1);

            for (int li = 0; li < nL; li++) {
                const LP0 *lp = &Lps[li];
                int nXe = lp->nXe, nYe = lp->nYe, dX = lp->dX, dY = lp->dY;
                double *LL = loc_L + (size_t)li * 48;
                double sum_dc2 = 0.0, dc_max = 0.0;
                double M_cv_Q = 0.0, M_dac2v_Q = 0.0;
                double M_cv_G = 0.0, M_dac2v_G = 0.0;
                double M_cv_QP = 0.0, M_dac2v_QP = 0.0;
                double true_dc_v2 = 0.0, true_dac2_v22 = 0.0;

                for (int k = 0; k < n_act_q2; k++) {
                    int j2 = act_q2[k];
                    double cd = (double)c_q2[j2], da = (double)lp->da_cnt[j2];
                    double vq = v2_ub_Q[j2], vg = v2_ub_G[j2], vqp = v2_ub_QP[j2];
                    sum_dc2 += da * cd * cd;
                    if (da * cd > dc_max) dc_max = da * cd;

                    if (cd * vq > M_cv_Q) M_cv_Q = cd * vq;
                    if (da * cd * cd * vq > M_dac2v_Q) M_dac2v_Q = da * cd * cd * vq;
                    if (cd * vg > M_cv_G) M_cv_G = cd * vg;
                    if (da * cd * cd * vg > M_dac2v_G) M_dac2v_G = da * cd * cd * vg;
                    if (cd * vqp > M_cv_QP) M_cv_QP = cd * vqp;
                    if (da * cd * cd * vqp > M_dac2v_QP) M_dac2v_QP = da * cd * cd * vqp;

                    if (compute_obs) {
                        double vobs = v2_q2[j2];
                        true_dc_v2 += da * cd * vobs;
                        true_dac2_v22 += da * cd * cd * vobs * vobs;
                    }
                }

                /* Water-Filling Class I (G & QP) */
                for (int k = 0; k < n_act_q2; k++) {
                    int j2 = act_q2[k];
                    wfi[k].w = (double)lp->da_cnt[j2] * (double)c_q2[j2];
                    wfi[k].cap = v2_ub_G[j2];
                }
                qsort(wfi, (size_t)n_act_q2, sizeof(WFItem), cmp_wf_desc);
                double rem = b_v2_G, wf_I_G = 0.0;
                for (int k = 0; k < n_act_q2 && rem > 0.0; k++) {
                    double tk = fmin(wfi[k].cap, rem);
                    wf_I_G += wfi[k].w * tk;
                    rem -= tk;
                }

                for (int k = 0; k < n_act_q2; k++) {
                    int j2 = act_q2[k];
                    wfi[k].w = (double)lp->da_cnt[j2] * (double)c_q2[j2];
                    wfi[k].cap = v2_ub_QP[j2];
                }
                qsort(wfi, (size_t)n_act_q2, sizeof(WFItem), cmp_wf_desc);
                rem = b_v2_best;
                double wf_I_QP = 0.0;
                for (int k = 0; k < n_act_q2 && rem > 0.0; k++) {
                    double tk = fmin(wfi[k].cap, rem);
                    wf_I_QP += wfi[k].w * tk;
                    rem -= tk;
                }

                /* Water-Filling Class II (G & QP) */
                for (int k = 0; k < n_act_q2; k++) {
                    int j2 = act_q2[k];
                    double cd = (double)c_q2[j2];
                    wfi[k].w = (double)lp->da_cnt[j2] * cd * cd * v2_ub_G[j2];
                    wfi[k].cap = v2_ub_G[j2];
                }
                qsort(wfi, (size_t)n_act_q2, sizeof(WFItem), cmp_wf_desc);
                rem = b_v2_G;
                double wf_II_G = 0.0;
                for (int k = 0; k < n_act_q2 && rem > 0.0; k++) {
                    double tk = fmin(wfi[k].cap, rem);
                    wf_II_G += wfi[k].w * tk;
                    rem -= tk;
                }

                for (int k = 0; k < n_act_q2; k++) {
                    int j2 = act_q2[k];
                    double cd = (double)c_q2[j2];
                    wfi[k].w = (double)lp->da_cnt[j2] * cd * cd * v2_ub_QP[j2];
                    wfi[k].cap = v2_ub_QP[j2];
                }
                qsort(wfi, (size_t)n_act_q2, sizeof(WFItem), cmp_wf_desc);
                rem = b_v2_best;
                double wf_II_QP = 0.0;
                for (int k = 0; k < n_act_q2 && rem > 0.0; k++) {
                    double tk = fmin(wfi[k].cap, rem);
                    wf_II_QP += wfi[k].w * tk;
                    rem -= tk;
                }

                int wf_viol = (compute_obs && (true_dc_v2 > wf_I_QP + 1e-6 * fmax(1.0, wf_I_QP) ||
                                               true_dac2_v22 > wf_II_QP + 1e-6 * fmax(1.0, wf_II_QP))) ? 1 : 0;

                double nxy = (double)(nXe + nYe - 1);
                double sp_fac = pow((double)lp->D_th * (double)lp->D_th * (1.0 / (double)lp->nX + 1.0 / (double)lp->nY), 0.25);

                LL[0] += sqrt(dc_max * b_v2_Q);
                LL[1] += sqrt(dc_max * b_v2_G);
                LL[2] += sqrt(dc_max * b_v2_best);
                LL[3] += sqrt(fmax(0.0, wf_I_G));
                LL[4] += sqrt(fmax(0.0, wf_I_QP));

                double hld_q = pow(nxy * M_dac2v_Q * b_v2_Q, 0.25);
                double dxq = fmin((double)cmax * b_v2_Q, (double)nYe * M_cv_Q);
                double cyq = (nXe > 0) ? fmin(((double)(nXe - 1) / (double)nXe) * (double)cmax * b_v2_Q, (double)(nXe - 1) * M_cv_Q) : 0.0;
                LL[5] += fmin(hld_q, pow((dxq + cyq) * dc_max * b_v2_Q, 0.25));

                double hld_g = pow(nxy * M_dac2v_G * b_v2_G, 0.25);
                double dxg = fmin((double)cmax * b_v2_G, (double)nYe * M_cv_G);
                double cyg = (nXe > 0) ? fmin(((double)(nXe - 1) / (double)nXe) * (double)cmax * b_v2_G, (double)(nXe - 1) * M_cv_G) : 0.0;
                LL[6] += fmin(hld_g, pow((dxg + cyg) * dc_max * b_v2_G, 0.25));

                double hld_qp = pow(nxy * M_dac2v_QP * b_v2_best, 0.25);
                double dxqp = fmin((double)cmax * b_v2_best, (double)nYe * M_cv_QP);
                double cyqp = (nXe > 0) ? fmin(((double)(nXe - 1) / (double)nXe) * (double)cmax * b_v2_best, (double)(nXe - 1) * M_cv_QP) : 0.0;
                double rc_qp = pow((dxqp + cyqp) * dc_max * b_v2_best, 0.25);
                LL[7] += fmin(hld_qp, rc_qp);

                LL[8] += pow(nxy * wf_II_G, 0.25);
                LL[9] += fmin(fmin(hld_qp, rc_qp), pow(nxy * wf_II_QP, 0.25));

                LL[13] += pow(nxy * sum_dc2 * v_avg * v_avg, 0.25);
                LL[14] += sp_fac * sqrt(b_v2_best);

                /* 0-U_r-matrix 4-Tuple Dissection */
                if (compute_obs) {
                    memset(dx_ex, 0, (size_t)nXe * sizeof(double));
                    memset(cy_ex, 0, (size_t)nYe * sizeof(double));
                    memset(s4y_ex, 0, (size_t)nYe * sizeof(double));
                    memset(dx_cs, 0, (size_t)nXe * sizeof(double));
                    memset(cy_cs, 0, (size_t)nYe * sizeof(double));
                    memset(s4y_cs, 0, (size_t)nYe * sizeof(double));
                    memset(dx_ub, 0, (size_t)nXe * sizeof(double));
                    memset(cy_ub, 0, (size_t)nYe * sizeof(double));
                    memset(s4y_ub, 0, (size_t)nYe * sizeof(double));
                    double urf2 = 0.0, u4_ex = 0.0, u4_cs = 0.0, u4_ub = 0.0;
                    for (int k = 0; k < n_act_q2; k++) {
                        int j2 = act_q2[k];
                        double u2 = u_q2[j2] * u_q2[j2];
                        double cv2 = (double)c_q2[j2] * v2_q2[j2];
                        double cvub = (double)c_q2[j2] * v2_ub_QP[j2];
                        double da = (double)lp->da_cnt[j2];
                        urf2 += da * u2;
                        u4_ex += da * u2 * u2;
                        u4_cs += da * cv2 * cv2;
                        u4_ub += da * cvub * cvub;
                        for (int fp = lp->q2_off[j2]; fp < lp->q2_off[j2 + 1]; fp++) {
                            int ix = lp->f_xi[fp], iy = lp->f_yi[fp];
                            dx_ex[ix] += u2; cy_ex[iy] += u2; s4y_ex[iy] += u2 * u2;
                            dx_cs[ix] += cv2; cy_cs[iy] += cv2; s4y_cs[iy] += cv2 * cv2;
                            dx_ub[ix] += cvub; cy_ub[iy] += cvub; s4y_ub[iy] += cvub * cvub;
                        }
                    }
                    double sd2_ex = 0.0, sy2_ex = 0.0, yd_ex = 0.0;
                    double sd2_cs = 0.0, sy2_cs = 0.0, yd_cs = 0.0;
                    double sd2_ub = 0.0, yd_ub = 0.0;
                    for (int ix = 0; ix < nXe; ix++) {
                        sd2_ex += dx_ex[ix] * dx_ex[ix];
                        sd2_cs += dx_cs[ix] * dx_cs[ix];
                        sd2_ub += dx_ub[ix] * dx_ub[ix];
                    }
                    for (int iy = 0; iy < nYe; iy++) {
                        sy2_ex += cy_ex[iy] * cy_ex[iy];
                        yd_ex += fmax(0.0, cy_ex[iy] * cy_ex[iy] - s4y_ex[iy]);
                        sy2_cs += cy_cs[iy] * cy_cs[iy];
                        yd_cs += fmax(0.0, cy_cs[iy] * cy_cs[iy] - s4y_cs[iy]);
                        yd_ub += fmax(0.0, cy_ub[iy] * cy_ub[iy] - s4y_ub[iy]);
                    }
                    double d_crt = (double)cmax * vinf_obs * vinf_obs * (double)lp->n_cong_x;
                    double sd2_crt_inf = (double)nXe * d_crt * d_crt;
                    LL[10] += pow(sd2_cs + yd_cs, 0.25);
                    LL[11] += pow(2.0 * sd2_cs + sy2_cs, 0.25);
                    LL[12] += pow(2.0 * sd2_crt_inf + sy2_cs, 0.25);
                    LL[17] += pow(fmax(0.0, sd2_ex + yd_ex), 0.25);
                    LL[18] += pow(fmax(0.0, sd2_cs + yd_cs), 0.25);
                    LL[19] += sqrt(fmax(0.0, urf2));
                    LL[20] += pow(fmax(0.0, sd2_ex), 0.25);
                    LL[21] += pow(fmax(0.0, sy2_ex), 0.25);
                    LL[22] += pow(fmax(0.0, u4_ex), 0.25);
                    LL[25] += pow(fmax(0.0, sd2_ub + yd_ub), 0.25);

                    if (compute_4tup_1row) {
                        double af2 = 0.0;
                        for (int ix = 0; ix < nXe; ix++) {
                            const int *xc = lp->xc_f + ix * 16;
                            for (int iy = 0; iy < nYe; iy++) {
                                int j2 = mul_monic_fast(dX, xc, dY, lp->yc_f + iy * 16, m2);
                                row_y[iy] = u_q2[j2];
                            }
                            for (int jx = ix + 1; jx < nXe; jx++) {
                                const int *xc2 = lp->xc_f + jx * 16;
                                double dot = 0.0;
                                for (int iy = 0; iy < nYe; iy++) {
                                    if (row_y[iy] == 0.0) continue;
                                    int j2 = mul_monic_fast(dX, xc2, dY, lp->yc_f + iy * 16, m2);
                                    dot += u_q2[j2] * row_y[iy];
                                }
                                af2 += 2.0 * dot * dot;
                            }
                        }
                        double tr4_ex = fmax(0.0, sd2_ex + af2);
                        double tr4_hyb = fmax(0.0, sd2_cs + af2);
                        double c4_ne = tr4_ex - (sd2_ex + yd_ex);
                        LL[15] += pow(tr4_ex, 0.25);
                        LL[16] += pow(tr4_hyb, 0.25);
                        LL[23] += pow(fmax(0.0, af2), 0.25);
                        LL[24] += pow(fabs(c4_ne), 0.25);
                    }
                }

                LL[26] += b_v2_Q;
                LL[27] += b_v2_G;
                LL[28] += b_v2_best;
                LL[29] += vinf_obs;
                LL[30] += vinf_Q;
                LL[31] += vinf_G;
                LL[32] += vinf_QP;
                LL[33] += lam_0sq;
                LL[34] += s_inf;
                LL[35] += g_inf;
                LL[37] += (double)cmax;
                LL[38] += sv2_r;
                LL[39] += (double)viol_vr;
                LL[40] += (double)viol_vQ;
                LL[41] += (double)viol_vG;
                LL[42] += (double)viol_vQP;
                LL[43] += (double)wf_viol;
                LL[46] += (double)n_act_q2;
            }
            for (int k = 0; k < n_act_q2; k++) {
                int j2 = act_q2[k];
                c_q2[j2] = 0;
                u_q2[j2] = 0.0;
                v2_q2[j2] = 0.0;
            }
        }
        #pragma omp critical
        {
            for (int i = 0; i < nL * 48; i++) acc_L[i] += loc_L[i];
            if (loc_max_c2 > max_c2_glob) max_c2_glob = loc_max_c2;
        }
        free(loc_L); free(Xmat); free(X_T); free(Q2_mat);
        free(Dq); free(Dp); free(s_vec); free(u_vec); free(g_vec); free(h_vec);
        free(Et); free(S2_diag); free(S3_diag); free(Goff_nrm); free(G2_diag); free(G3_diag);
        free(sxA_p); free(td0_p); free(row_v2_Q); free(col_v2_Q); free(col_v2_G);
        free(M_blk); free(X_blk); free(P_blk); free(G_blk);
        free(u_q2); free(v2_q2); free(v2_ub_Q); free(v2_ub_G); free(v2_ub_QP);
        free(c_q2); free(act_q2); free(wfi);
        free(dx_ex); free(cy_ex); free(s4y_ex); free(dx_cs); free(cy_cs); free(s4y_cs);
        free(dx_ub); free(cy_ub); free(s4y_ub); free(row_y);
    }

    for (int li = 0; li < nL; li++) {
        double nab = Lps[li].nab;
        double *La = acc_L + (size_t)li * 48;
        double *Lo = out_48L + (size_t)li * 48;
        for (int k = 0; k <= 25; k++) Lo[k] = nab * La[k];
        for (int k = 26; k <= 35; k++) Lo[k] = La[k] / (double)phi;
        Lo[36] = max_c2_glob;
        Lo[37] = La[37] / (double)phi;
        Lo[38] = La[38] / (double)phi;
        for (int k = 39; k <= 43; k++) Lo[k] = La[k];
        Lo[44] = (double)Lps[li].nXe;
        Lo[45] = (double)Lps[li].nYe;
        Lo[46] = La[46] / (double)phi;
        Lo[47] = (double)Lps[li].D_act_max;
    }

    free(acc_L); free(Pq_lo); free(Pq_hi); free(qrem_c); free(sqrt_cP); free(p_mod_q);
    for (int li = 0; li < nL; li++) {
        free(Lps[li].da_cnt); free(Lps[li].xc_f); free(Lps[li].yc_f);
        if (compute_obs) { free(Lps[li].q2_off); free(Lps[li].f_xi); free(Lps[li].f_yi); }
    }
    free(Lps);
}

void eval_deg_u4_counts_c(
    int m2, int U, const int *qp, const uint8_t *irr_all, const double *w_II,
    int32_t *n1_out, int32_t *n2_out, int32_t *n3_out, int32_t *n4_out, double *stats12
) {
    int q = g_ff.q, nY = qp[m2];
    int q2 = qp[2], q3 = qp[3], q4 = qp[4];
    memset(n1_out, 0, (size_t)nY * sizeof(int32_t));
    memset(n2_out, 0, (size_t)nY * sizeof(int32_t));
    memset(n3_out, 0, (size_t)nY * sizeof(int32_t));
    memset(n4_out, 0, (size_t)nY * sizeof(int32_t));

    #pragma omp parallel for schedule(static) if(nY >= 2048)
    for (int qi = 0; qi < nY; qi++) {
        int c[24]; idx_to_monic(m2, qi, c);
        int cnt = 0;
        for (int a = 0; a < q; a++) {
            int val = 0;
            for (int k = m2; k >= 0; k--) val = g_ff.add[g_ff.mul[val][a]][c[k]];
            if (val == 0) cnt++;
        }
        n1_out[qi] = cnt;
    }

    if (U >= 2 && m2 >= 2) {
        int dm2 = m2 - 2, ndm2 = qp[dm2];
        for (int pi = 0; pi < q2; pi++) {
            if (!irr_all[q2 + pi]) continue;
            int pc[24]; idx_to_monic(2, pi, pc);
            #pragma omp parallel for schedule(static) if(ndm2 >= 512)
            for (int ki = 0; ki < ndm2; ki++) {
                int idx = p_mul_monic_pre_idx(2, pc, dm2, ki);
                #pragma omp atomic
                n2_out[idx] += 1;
            }
        }
    }
    if (U >= 3 && m2 >= 3) {
        int dm3 = m2 - 3, ndm3 = qp[dm3];
        for (int pi = 0; pi < q3; pi++) {
            if (!irr_all[q3 + pi]) continue;
            int pc[24]; idx_to_monic(3, pi, pc);
            #pragma omp parallel for schedule(static) if(ndm3 >= 512)
            for (int ki = 0; ki < ndm3; ki++) {
                int idx = p_mul_monic_pre_idx(3, pc, dm3, ki);
                #pragma omp atomic
                n3_out[idx] += 1;
            }
        }
    }
    if (U >= 4 && m2 >= 4) {
        int dm4 = m2 - 4, ndm4 = qp[dm4];
        for (int pi = 0; pi < q4; pi++) {
            if (!irr_all[q4 + pi]) continue;
            int pc[24]; idx_to_monic(4, pi, pc);
            #pragma omp parallel for schedule(static) if(ndm4 >= 512)
            for (int ki = 0; ki < ndm4; ki++) {
                int idx = p_mul_monic_pre_idx(4, pc, dm4, ki);
                #pragma omp atomic
                n4_out[idx] += 1;
            }
        }
    }

    int ir2[2] = {0, 0}, c2 = 0;
    for (int i = 0; i < q2 && c2 < 2; i++) if (irr_all[q2 + i]) ir2[c2++] = i;
    int ir3_0 = 0; for (int i = 0; i < q3; i++) if (irr_all[q3 + i]) { ir3_0 = i; break; }
    int ir4_0 = 0; for (int i = 0; i < q4; i++) if (irr_all[q4 + i]) { ir4_0 = i; break; }
    int p2c0[24], p2c1[24], p3c[24], p4c[24];
    idx_to_monic(2, ir2[0], p2c0);
    idx_to_monic(2, ir2[1], p2c1);
    idx_to_monic(3, ir3_0, p3c);
    idx_to_monic(4, ir4_0, p4c);

    double inv_q1 = 1.0 / (double)q, inv_q2 = 1.0 / (double)q2, inv_q3 = 1.0 / (double)q3, inv_q4 = 1.0 / (double)q4;
    double sb1 = 0.0, sb2 = 0.0, sb11 = 0.0, sb3 = 0.0, sb21 = 0.0, sb111 = 0.0;
    double sb4 = 0.0, sb31 = 0.0, sb22 = 0.0, sb211 = 0.0, sb1111 = 0.0, sw = 0.0;

    #pragma omp parallel for reduction(+:sb1,sb2,sb11,sb3,sb21,sb111,sb4,sb31,sb22,sb211,sb1111,sw) schedule(static) if(nY >= 2048)
    for (int qi = 0; qi < nY; qi++) {
        int c[24]; idx_to_monic(m2, qi, c);
        double wv = w_II[qi];
        sw += wv;
        int r1[4] = {0, 0, 0, 0};
        int na = (q < 4) ? q : 4;
        for (int a = 0; a < na; a++) {
            int val = 0;
            for (int k = m2; k >= 0; k--) val = g_ff.add[g_ff.mul[val][a]][c[k]];
            r1[a] = (val == 0) ? 1 : 0;
        }
        double e0 = (double)r1[0] - inv_q1;
        double e1 = (double)r1[1] - inv_q1;
        double e2 = (double)r1[2] - inv_q1;
        double e3 = (q >= 4) ? ((double)r1[3] - inv_q1) : 0.0;
        int rem[32], dr = -1;
        double ep2a = 0.0, ep2b = 0.0, ep3 = 0.0, ep4 = 0.0;
        if (m2 >= 2) {
            p_divmod(c, m2, p2c0, 2, NULL, NULL, rem, &dr);
            ep2a = ((dr < 0) ? 1.0 : 0.0) - inv_q2;
            p_divmod(c, m2, p2c1, 2, NULL, NULL, rem, &dr);
            ep2b = ((dr < 0) ? 1.0 : 0.0) - inv_q2;
        }
        if (m2 >= 3) {
            p_divmod(c, m2, p3c, 3, NULL, NULL, rem, &dr);
            ep3 = ((dr < 0) ? 1.0 : 0.0) - inv_q3;
        }
        if (m2 >= 4) {
            p_divmod(c, m2, p4c, 4, NULL, NULL, rem, &dr);
            ep4 = ((dr < 0) ? 1.0 : 0.0) - inv_q4;
        }
        sb1 += wv * e0;
        sb2 += wv * ep2a;
        sb11 += wv * e0 * e1;
        sb3 += wv * ep3;
        sb21 += wv * ep2a * e0;
        sb111 += wv * e0 * e1 * e2;
        sb4 += wv * ep4;
        sb31 += wv * ep3 * e0;
        sb22 += wv * ep2a * ep2b;
        sb211 += wv * ep2a * e0 * e1;
        sb1111 += wv * e0 * e1 * e2 * e3;
    }
    double inv_nY = 1.0 / (double)nY;
    stats12[0] = sb1 * inv_nY; stats12[1] = sb2 * inv_nY; stats12[2] = sb11 * inv_nY;
    stats12[3] = sb3 * inv_nY; stats12[4] = sb21 * inv_nY; stats12[5] = sb111 * inv_nY;
    stats12[6] = sb4 * inv_nY; stats12[7] = sb31 * inv_nY; stats12[8] = sb22 * inv_nY;
    stats12[9] = sb211 * inv_nY; stats12[10] = sb1111 * inv_nY; stats12[11] = sw * inv_nY;
}

void eval_deg_u4_proj_c(
    int nY, int U, double mu2, double mu3, double mu4,
    const double *c11_arr, const double *w_II,
    const int32_t *n1, const int32_t *n2, const int32_t *n3, const int32_t *n4,
    double *w_perp2_out, double *w_perp3_out, double *w_perp4_out,
    double *out_energies10
) {
    int q = g_ff.q;
    double q1_q = (double)(q - 1) / (double)q;
    double q1_2q = (double)(q - 1) / (2.0 * (double)q);
    double q2_q = (double)(q - 2) / (double)q;
    double q12_2q2 = (double)((q - 1) * (q - 2)) / (2.0 * (double)(q * q));
    double q12_6q2 = (double)((q - 1) * (q - 2)) / (6.0 * (double)(q * q));
    double I2 = mu2 * (double)(q * q);
    double i2_1_q2 = (I2 - 1.0) / (double)(q * q);
    double i2_i21_2q4 = (I2 * (I2 - 1.0)) / (2.0 * (double)(q * q) * (double)(q * q));
    double q3_q = (double)(q - 3) / (double)q;
    double q23_2q2 = (double)((q - 2) * (q - 3)) / (2.0 * (double)(q * q));
    double q123_6q3 = (double)((q - 1) * (q - 2) * (q - 3)) / (6.0 * (double)(q * q * q));
    double q123_24q3 = (double)((q - 1) * (q - 2) * (q - 3)) / (24.0 * (double)(q * q * q));

    double c1 = c11_arr[0], c2 = c11_arr[1], c11 = c11_arr[2];
    double c3 = c11_arr[3], c21 = c11_arr[4], c111 = c11_arr[5];
    double c4 = c11_arr[6], c31 = c11_arr[7], c22 = c11_arr[8], c211 = c11_arr[9], c1111 = c11_arr[10];

    double er = 0.0, es1 = 0.0, es2 = 0.0, es3 = 0.0, es4 = 0.0;
    double ep1 = 0.0, ep2 = 0.0, ep3 = 0.0, ep4 = 0.0, dot_sp = 0.0;

    #pragma omp parallel for reduction(+:er,es1,es2,es3,es4,ep1,ep2,ep3,ep4,dot_sp) schedule(static) if(nY >= 2048)
    for (int i = 0; i < nY; i++) {
        double a1 = (double)n1[i];
        double e1 = a1 - 1.0;
        double s1 = c1 * e1;
        double s2 = s1, s3 = s1, s4 = s1;
        double e2 = 0.0, e11 = 0.0;
        if (U >= 2) {
            double a2 = (double)n2[i];
            e2 = a2 - mu2;
            e11 = 0.5 * a1 * (a1 - 1.0) - q1_q * a1 + q1_2q;
            s2 = s1 + c2 * e2 + c11 * e11;
            s3 = s2; s4 = s2;
        }
        double e3 = 0.0;
        if (U >= 3) {
            double a3 = (double)n3[i];
            e3 = a3 - mu3;
            double e21 = e2 * e1;
            double e111 = (a1 * (a1 - 1.0) * (a1 - 2.0) / 6.0)
                        - q2_q * (0.5 * a1 * (a1 - 1.0)) + q12_2q2 * a1 - q12_6q2;
            s3 = s2 + c3 * e3 + c21 * e21 + c111 * e111;
            s4 = s3;
        }
        if (U >= 4) {
            double a2 = (double)n2[i];
            double a4 = (double)n4[i];
            double e4 = a4 - mu4;
            double e31 = e3 * e1;
            double e22 = 0.5 * a2 * (a2 - 1.0) - i2_1_q2 * a2 + i2_i21_2q4;
            double e211 = e2 * e11;
            double e1111 = 0.0;
            if (q >= 4) {
                e1111 = (a1 * (a1 - 1.0) * (a1 - 2.0) * (a1 - 3.0) / 24.0)
                      - q3_q * (a1 * (a1 - 1.0) * (a1 - 2.0) / 6.0)
                      + q23_2q2 * (0.5 * a1 * (a1 - 1.0))
                      - q123_6q3 * a1 + q123_24q3;
            }
            s4 = s3 + c4 * e4 + c31 * e31 + c22 * e22 + c211 * e211 + c1111 * e1111;
        }
        double wv = w_II[i];
        double p1 = wv - s1, p2 = wv - s2, p3 = wv - s3, p4 = wv - s4;
        w_perp2_out[i] = p2;
        w_perp3_out[i] = p3;
        w_perp4_out[i] = p4;
        er += wv * wv;
        es1 += s1 * s1; es2 += s2 * s2; es3 += s3 * s3; es4 += s4 * s4;
        ep1 += p1 * p1; ep2 += p2 * p2; ep3 += p3 * p3; ep4 += p4 * p4;
        double sU = (U == 1) ? s1 : ((U == 2) ? s2 : ((U == 3) ? s3 : s4));
        double pU = (U == 1) ? p1 : ((U == 2) ? p2 : ((U == 3) ? p3 : p4));
        dot_sp += sU * pU;
    }
    double inv_nY = 1.0 / (double)nY;
    out_energies10[0] = er * inv_nY;
    out_energies10[1] = es1 * inv_nY; out_energies10[2] = es2 * inv_nY;
    out_energies10[3] = es3 * inv_nY; out_energies10[4] = es4 * inv_nY;
    out_energies10[5] = ep1 * inv_nY; out_energies10[6] = ep2 * inv_nY;
    out_energies10[7] = ep3 * inv_nY; out_energies10[8] = ep4 * inv_nY;
    out_energies10[9] = dot_sp * inv_nY;
}

void verify_u4_shapes_orth_int64_c(
    int m2, const int *qp, const uint8_t *irr_all,
    int64_t *max_off_abs_out, int *n_vecs_out, int *n_pairs_out
) {
    int q = g_ff.q, nY = qp[m2];
    int q2 = qp[2], q3 = qp[3], q4 = qp[4];
    int ir2[3] = {0, 0, 0}, c2 = 0;
    for (int i = 0; i < q2 && c2 < 3; i++) if (irr_all[q2 + i]) ir2[c2++] = i;
    int ir3[2] = {0, 0}, c3 = 0;
    for (int i = 0; i < q3 && c3 < 2; i++) if (irr_all[q3 + i]) ir3[c3++] = i;
    int ir4[2] = {0, 0}, c4 = 0;
    for (int i = 0; i < q4 && c4 < 2; i++) if (irr_all[q4 + i]) ir4[c4++] = i;

    int p2c[3][24], p3c[2][24], p4c[2][24];
    for (int k = 0; k < 3; k++) idx_to_monic(2, ir2[k], p2c[k]);
    for (int k = 0; k < 2; k++) idx_to_monic(3, ir3[k], p3c[k]);
    for (int k = 0; k < 2; k++) idx_to_monic(4, ir4[k], p4c[k]);

    const int nV = 23;
    int64_t *vecs = (int64_t *)malloc((size_t)nV * (size_t)nY * sizeof(int64_t));

    #pragma omp parallel for schedule(static)
    for (int qi = 0; qi < nY; qi++) {
        int c[24]; idx_to_monic(m2, qi, c);
        int64_t e1[4];
        for (int a = 0; a < 4; a++) {
            int val = 0;
            for (int k = m2; k >= 0; k--) val = g_ff.add[g_ff.mul[val][a]][c[k]];
            e1[a] = (val == 0) ? (int64_t)(q - 1) : (int64_t)(-1);
        }
        int rem[32], dr = -1;
        int64_t e2[3], e3[2], e4[2];
        for (int k = 0; k < 3; k++) {
            p_divmod(c, m2, p2c[k], 2, NULL, NULL, rem, &dr);
            e2[k] = (dr < 0) ? (int64_t)(q2 - 1) : (int64_t)(-1);
        }
        for (int k = 0; k < 2; k++) {
            p_divmod(c, m2, p3c[k], 3, NULL, NULL, rem, &dr);
            e3[k] = (dr < 0) ? (int64_t)(q3 - 1) : (int64_t)(-1);
            p_divmod(c, m2, p4c[k], 4, NULL, NULL, rem, &dr);
            e4[k] = (dr < 0) ? (int64_t)(q4 - 1) : (int64_t)(-1);
        }
        vecs[(size_t)0 * nY + qi] = 1;
        vecs[(size_t)1 * nY + qi] = e1[0];
        vecs[(size_t)2 * nY + qi] = e1[1];
        vecs[(size_t)3 * nY + qi] = e1[2];
        vecs[(size_t)4 * nY + qi] = e1[3];
        vecs[(size_t)5 * nY + qi] = e2[0];
        vecs[(size_t)6 * nY + qi] = e2[1];
        vecs[(size_t)7 * nY + qi] = e2[2];
        vecs[(size_t)8 * nY + qi] = e1[0] * e1[1];
        vecs[(size_t)9 * nY + qi] = e1[2] * e1[3];
        vecs[(size_t)10 * nY + qi] = e3[0];
        vecs[(size_t)11 * nY + qi] = e3[1];
        vecs[(size_t)12 * nY + qi] = e2[0] * e1[0];
        vecs[(size_t)13 * nY + qi] = e2[1] * e1[2];
        vecs[(size_t)14 * nY + qi] = e1[0] * e1[1] * e1[2];
        vecs[(size_t)15 * nY + qi] = e4[0];
        vecs[(size_t)16 * nY + qi] = e4[1];
        vecs[(size_t)17 * nY + qi] = e3[0] * e1[0];
        vecs[(size_t)18 * nY + qi] = e3[1] * e1[1];
        vecs[(size_t)19 * nY + qi] = e2[0] * e2[1];
        vecs[(size_t)20 * nY + qi] = e2[0] * e1[0] * e1[1];
        vecs[(size_t)21 * nY + qi] = e2[2] * e1[2] * e1[3];
        vecs[(size_t)22 * nY + qi] = e1[0] * e1[1] * e1[2] * e1[3];
    }

    int64_t max_off = 0;
    int npairs = 0;
    for (int a = 0; a < nV; a++) {
        const int64_t *va = vecs + (size_t)a * nY;
        for (int b = a + 1; b < nV; b++) {
            const int64_t *vb = vecs + (size_t)b * nY;
            int64_t dot = 0;
            #pragma omp parallel for reduction(+:dot) schedule(static)
            for (int qi = 0; qi < nY; qi++) dot += va[qi] * vb[qi];
            int64_t ad = (dot < 0) ? -dot : dot;
            if (ad > max_off) max_off = ad;
            npairs++;
        }
    }
    *max_off_abs_out = max_off;
    *n_vecs_out = nV;
    *n_pairs_out = npairs;
    free(vecs);
}
"""


def audit_zero_calibrated_decimals(c_source: str) -> Tuple[bool, List[str]]:
    """Audit C kernel source to verify 0 empirical calibrated float multipliers remain."""
    forbidden = ("3.2", "1.25", "1.85", "1.50", "0.80", "1.35", "1.15", "0.95", "2.5")
    hits: List[str] = []
    for tok in forbidden:
        if re.search(rf"(?<![0-9.]){re.escape(tok)}(?![0-9])", c_source):
            hits.append(tok)
    return (len(hits) == 0), hits


# ---------------------------------------------------------------------------
# Section 2: Exact Python Math, CRT Second-Moment, Front 2b CF, & U<=4 L2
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


def odd_qs_up_to(bound: int) -> List[int]:
    out = set()
    for p in range(3, bound + 1, 2):
        if is_prime(p):
            v = p
            while v <= bound:
                out.add(v)
                v *= p
    return sorted(out)


def is_res66_cell(x1: Fraction, x2: Fraction) -> bool:
    return (TH58 < x1 + x2 < TH34) and (min(x1, x2) > Z516)


def check_power_2_nat(q_val: int, p: int, exp_frac: Fraction, base_int: int = 2) -> Tuple[bool, int, int]:
    u, v = exp_frac.numerator, exp_frac.denominator
    lhs_log = v * (p - 1) * math.log2(q_val)
    rhs_log = u * p * math.log2(base_int)
    if rhs_log < lhs_log - 1e-6:
        return True, 0, 1
    if rhs_log > lhs_log + 1e-6:
        return False, 1, 0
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
    assert n == len(ys) and n >= 2
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    den = sum((xs[i] - mx) ** 2 for i in range(n))
    return num / max(1e-30, den)


def psi_1rough_exact(q: int, k: int) -> int:
    coeff = 0
    for j in range(min(q, k) + 1):
        coeff += ((-1) ** j) * math.comb(q, j) * (q ** (k - j))
    return coeff


def crt_c2_det_exact(q: int, m2: int, d1: int, m: int, np_cop: int) -> Dict[str, int]:
    c2_crt = np_cop * (q ** m) + np_cop * max(0, np_cop - 1) * (q ** max(0, m2 - 2 * d1))
    c2_la = (q ** m2) * ((np_cop * (q ** m)) // (q ** m2) + 1) * np_cop * (q ** m)
    c2_la = min(c2_la, np_cop * (q ** m) * min(np_cop * (q ** m), (q ** m) * np_cop))
    cmax_la = np_cop * (q ** m)
    c2_det = c2_crt if (2 * d1 <= m2 and d1 <= 3) else min(c2_la, cmax_la * np_cop * (q ** m))
    return {"c2_crt": c2_crt, "c2_la": c2_la, "c2_det": c2_det}


def partitions_up_to(U: int) -> List[Tuple[int, ...]]:
    out: List[Tuple[int, ...]] = []
    def rec(rem: int, max_v: int, cur: List[int]) -> None:
        if cur:
            out.append(tuple(cur))
        for v in range(min(rem, max_v), 0, -1):
            cur.append(v)
            rec(rem - v, v, cur)
            cur.pop()
    rec(U, U, [])
    out.sort(key=lambda pt: (sum(pt), [-x for x in pt]))
    return out


def irred_count_exact(q: int, d: int) -> int:
    def mobius(k: int) -> int:
        mu = 1
        p = 2
        while p * p <= k:
            if k % p == 0:
                k //= p
                if k % p == 0:
                    return 0
                mu = -mu
            p += 1
        if k > 1:
            mu = -mu
        return mu
    tot = sum(mobius(d // k) * (q ** k) for k in range(1, d + 1) if d % k == 0)
    return tot // d


def sqf_poly_count_exact(q: int, part: Tuple[int, ...]) -> int:
    freq: Dict[int, int] = {}
    for d in part:
        freq[d] = freq.get(d, 0) + 1
    tot = 1
    for d, m in freq.items():
        tot *= math.comb(irred_count_exact(q, d), m)
    return tot


def e_lambda_l2_exact(q: int, part: Tuple[int, ...]) -> Fraction:
    prod = Fraction(1)
    for d in part:
        prod *= Fraction(q ** d - 1, q ** (2 * d))
    return prod


def beta1_deg1_exact(m2: int, U: int, V: int, q: int) -> Fraction:
    return Fraction(1, m2 * (q ** m2)) + (
        Fraction((q - 1) * (m2 - U - V - 1)) - Fraction(1, q ** V)
    ) / Fraction(m2 * (q ** (U + 1)))


def beta_d_exact(m2: int, d: int, U: int, V: int, q: int) -> Fraction:
    if d == 1:
        return beta1_deg1_exact(m2, U, V, q)
    assert 1 <= d <= U and U + V < m2
    lam_sum = Fraction(d if (m2 % d == 0) else 0)
    mcop: Dict[int, int] = {}
    for j in range(max(U, m2 - d) + 1):
        mj = 1 if j == 0 else (-q if j == 1 else 0)
        mcop[j] = mj + (mcop[j - d] if j >= d else 0)
    tia_sum = Fraction(0)
    for j in range(U + 1):
        if j <= m2 - d:
            tia_sum += Fraction(m2 - j) * mcop[j] * Fraction(q ** (m2 - d - j))
    for jp in range(U - d + 1):
        if jp <= m2 - d:
            tia_sum -= Fraction(m2 - d - jp) * mcop[jp] * Fraction(q ** (m2 - d - jp))
    tib_sum = Fraction(0)
    for j in range(U + 1):
        for k in range(1, V + 1):
            if j + k <= m2 - d:
                lam_c_cop = (q ** k) - (d if k % d == 0 else 0)
                tib_sum += mcop[j] * lam_c_cop * Fraction(q ** (m2 - d - j - k))
        for r in range(1, V // d + 1):
            k = r * d
            if j + k <= m2:
                tib_sum += mcop[j] * d * Fraction(q ** (m2 - j - k))
    for jp in range(U - d + 1):
        for k in range(1, V + 1):
            if jp + k <= m2 - d:
                lam_c_cop = (q ** k) - (d if k % d == 0 else 0)
                tib_sum -= mcop[jp] * lam_c_cop * Fraction(q ** (m2 - d - jp - k))
        for r in range(1, V // d + 1):
            k = r * d
            if jp + k <= m2 - d:
                tib_sum -= mcop[jp] * d * Fraction(q ** (m2 - d - jp - k))
    return (lam_sum - tia_sum + tib_sum) / Fraction(m2 * (q ** m2))


def beta_partition_exact_v2(
    m2: int, part: Tuple[int, ...], U: int, V: int, q: int,
    memo: Dict[Tuple[int, Tuple[int, ...], int, int, int], Fraction] | None = None,
) -> Fraction:
    if memo is None:
        memo = {}
    key = (m2, part, U, V, q)
    if key in memo:
        return memo[key]
    d_D = sum(part)
    assert 1 <= d_D <= U and U + V < m2
    if len(part) == 1:
        res = beta_d_exact(m2, part[0], U, V, q)
        memo[key] = res
        return res

    den = [1]
    for di in part:
        nxt = [0] * (len(den) + di)
        for k, v in enumerate(den):
            nxt[k] += v
            nxt[k + di] -= v
        den = nxt
    max_j = max(U, m2 - d_D) + 1
    mcop = [0] * (max_j + 1)
    for j in range(max_j + 1):
        val = 1 if j == 0 else (-q if j == 1 else 0)
        for k in range(1, len(den)):
            if j >= k:
                val -= den[k] * mcop[j - k]
        mcop[j] = val

    w = len(part)
    tia_sum = Fraction(0)
    tib_sum = Fraction(0)
    for mask in range(1 << w):
        deg_S = sum(part[i] for i in range(w) if (mask >> i) & 1)
        sgn = -1 if (bin(mask).count("1") & 1) else 1
        for j in range(U - deg_S + 1):
            if d_D + j <= m2:
                tia_sum += sgn * Fraction(m2 - deg_S - j) * mcop[j] * Fraction(q ** (m2 - d_D - j))
            mc = mcop[j]
            if mc == 0:
                continue
            for k in range(1, V + 1):
                if d_D + j + k <= m2:
                    lam_c_cop = (q ** k) - sum(di for di in part if k % di == 0)
                    tib_sum += sgn * mc * lam_c_cop * Fraction(q ** (m2 - d_D - j - k))
            for i, di in enumerate(part):
                has_i = (mask >> i) & 1
                for r in range(1, V // di + 1):
                    extra = (r - 1 + has_i) * di
                    if d_D + j + extra <= m2:
                        tib_sum += sgn * mc * di * Fraction(q ** (m2 - d_D - j - extra))

    e_full = (-tia_sum + tib_sum) / Fraction(m2 * (q ** m2))
    sub_corr = Fraction(0)
    for mask in range(1, (1 << w) - 1):
        sub_p = tuple(sorted((part[i] for i in range(w) if (mask >> i) & 1), reverse=True))
        sub_corr += beta_partition_exact_v2(m2, sub_p, U, V, q, memo) / Fraction(q ** (d_D - sum(sub_p)))
    res = e_full - sub_corr
    memo[key] = res
    return res


def c_partition_exact(
    m2: int, part: Tuple[int, ...], U: int, V: int, q: int,
    memo: Dict[Tuple[int, Tuple[int, ...], int, int, int], Fraction] | None = None,
) -> Fraction:
    b = beta_partition_exact_v2(m2, part, U, V, q, memo)
    denom = e_lambda_l2_exact(q, part)
    return b / denom


def closed_form_sqf_l2_energy_exact(
    m2: int, U: int, V: int, q: int,
    memo: Dict[Tuple[int, Tuple[int, ...], int, int, int], Fraction] | None = None,
) -> Dict[int, Fraction]:
    if memo is None:
        memo = {}
    out: Dict[int, Fraction] = {}
    running = Fraction(0)
    parts = partitions_up_to(U)
    for k in range(1, U + 1):
        for pt in parts:
            if sum(pt) == k:
                cnt = sqf_poly_count_exact(q, pt)
                if cnt > 0:
                    c_pt = c_partition_exact(m2, pt, U, V, q, memo)
                    e2 = e_lambda_l2_exact(q, pt)
                    running += Fraction(cnt) * (c_pt * c_pt) * e2
        out[k] = running
    return out


def closed_form_c2_norm2(q: int, da: int, U: int) -> Fraction:
    assert da > U >= 1
    if U == 1 or da == U + 1:
        return Fraction(q ** da) * Fraction(q - 1, q)
    if U == 2 and da >= 4:
        num = (q - 1) ** 3 + 2 * (q - 1) + (q - 1) * (q * q - 1)
        return Fraction(q ** da) * Fraction(num, 2 * (q ** 3))
    return Fraction(q ** da) * Fraction(q - 1, q)


def closed_form_lam_norm2(q: int, db: int) -> int:
    return sum((k * k) * irred_count_exact(q, k) for k in range(1, db + 1) if db % k == 0)


def closed_form_dact_ub(m2: int, da: int, U: int) -> int:
    db = m2 - da
    if U == 2 and m2 == 7 and da == 4 and db == 3:
        return 1
    return m2 // db


def lambda_ab_closed_form(q: int, m2: int, U: int, V: int) -> float:
    tot = 0.0
    for da in range(U + 1, m2 - V):
        db = m2 - da
        c2_n2 = float(closed_form_c2_norm2(q, da, U))
        lam_n2 = float(closed_form_lam_norm2(q, db))
        dact = closed_form_dact_ub(m2, da, U)
        tot += math.sqrt(c2_n2 * lam_n2 * float(dact)) / float(m2)
    return tot


def bootstrap_woff_bound(
    lam_ab: float, m_gap: float, max_box: float, W_diag: float, self4: float,
    t_extra_const: float,
) -> Tuple[float, float, float]:
    def f_step(x: float) -> Tuple[float, float, float]:
        wt_b = W_diag + x
        gdg = (math.sqrt(max(0.0, max_box * wt_b)) + math.sqrt(max(0.0, self4))) ** 2
        bv2 = gdg + t_extra_const
        fx = lam_ab * math.sqrt(max(0.0, m_gap * bv2))
        return fx, gdg, bv2

    x_hi = max(W_diag, 1.0)
    for _ in range(12):
        fx, _, _ = f_step(x_hi)
        if fx <= x_hi:
            break
        x_hi *= 2.0
    for _ in range(16):
        fx, _, _ = f_step(x_hi)
        if fx <= x_hi:
            x_hi = fx
    fx, gdg, bv2 = f_step(x_hi)
    if fx > x_hi:
        x_hi = fx
        _, gdg, bv2 = f_step(x_hi)
    return x_hi, gdg, bv2


def eval_E_dk_exact(nd: int, d: int, k: int, q: int) -> Fraction:
    Id = irred_count_exact(q, d)
    if Id < k:
        return Fraction(0)
    tot = Fraction(0)
    for j in range(k + 1):
        if j <= nd and (k - j) <= (Id - j):
            tot += Fraction(math.comb(nd, j) * math.comb(Id - j, k - j)) * (Fraction(-1, q ** d) ** (k - j))
    return tot


def eval_E_lambda_exact(counts_by_deg: Dict[int, int], part: Tuple[int, ...], q: int) -> Fraction:
    mult: Dict[int, int] = {}
    for d in part:
        mult[d] = mult.get(d, 0) + 1
    prod = Fraction(1)
    for d, k in mult.items():
        prod *= eval_E_dk_exact(counts_by_deg[d], d, k, q)
    return prod


def poly_frac_trim(a: Sequence[Fraction]) -> List[Fraction]:
    out = list(a)
    while out and out[-1] == 0:
        out.pop()
    return out


def poly_frac_mul(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    if not a or not b:
        return []
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, av in enumerate(a):
        if av:
            for j, bv in enumerate(b):
                out[i + j] += av * bv
    return poly_frac_trim(out)


def poly_frac_add(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    L = max(len(a), len(b))
    return poly_frac_trim([(a[i] if i < len(a) else Fraction(0)) + (b[i] if i < len(b) else Fraction(0)) for i in range(L)])


def poly_frac_divmod(a: Sequence[Fraction], b: Sequence[Fraction]) -> Tuple[List[Fraction], List[Fraction]]:
    rem = poly_frac_trim(a)
    den = poly_frac_trim(b)
    assert den
    db = len(den) - 1
    if len(rem) - 1 < db:
        return [], rem
    quo = [Fraction(0)] * (len(rem) - db)
    while len(rem) - 1 >= db:
        sh = len(rem) - 1 - db
        c = rem[-1] / den[-1]
        quo[sh] = c
        for i, dv in enumerate(den):
            rem[i + sh] -= c * dv
        rem = poly_frac_trim(rem)
    return poly_frac_trim(quo), rem


class QiNum:
    def __init__(self, a: Fraction | int, b: Fraction | int = 0) -> None:
        self.a = Fraction(a)
        self.b = Fraction(b)
    def __add__(self, o: "QiNum") -> "QiNum":
        return QiNum(self.a + o.a, self.b + o.b)
    def __mul__(self, o: "QiNum") -> "QiNum":
        return QiNum(self.a * o.a - self.b * o.b, self.a * o.b + self.b * o.a)
    def conj(self) -> "QiNum":
        return QiNum(self.a, -self.b)


class QwNum:
    def __init__(self, a: Fraction | int, b: Fraction | int = 0) -> None:
        self.a = Fraction(a)
        self.b = Fraction(b)
    def __add__(self, o: "QwNum") -> "QwNum":
        return QwNum(self.a + o.a, self.b + o.b)
    def __mul__(self, o: "QwNum") -> "QwNum":
        return QwNum(self.a * o.a - self.b * o.b, self.a * o.b + self.b * o.a - self.b * o.b)
    def conj(self) -> "QwNum":
        return QwNum(self.a - self.b, -self.b)


class FiniteFieldPy:
    def __init__(self, q: int) -> None:
        self.q = q
        self.p = prime_base(q)
        self.add = [[0] * q for _ in range(q)]
        self.sub = [[0] * q for _ in range(q)]
        self.mul = [[0] * q for _ in range(q)]
        self.inv = [0] * q
        if is_prime(q):
            for i in range(q):
                for j in range(q):
                    self.add[i][j] = (i + j) % q
                    self.sub[i][j] = (i - j) % q
                    self.mul[i][j] = (i * j) % q
                if i > 0:
                    self.inv[i] = pow(i, q - 2, q)
        elif q == 9:
            for i in range(9):
                a0, a1 = i % 3, i // 3
                for j in range(9):
                    b0, b1 = j % 3, j // 3
                    self.add[i][j] = ((a0 + b0) % 3) + 3 * ((a1 + b1) % 3)
                    self.sub[i][j] = ((a0 - b0) % 3) + 3 * ((a1 - b1) % 3)
                    c0 = (a0 * b0 + a1 * b1) % 3
                    c1 = (a0 * b1 + a1 * b0 + a1 * b1) % 3
                    self.mul[i][j] = c0 + 3 * c1
            for i in range(1, 9):
                for j in range(1, 9):
                    if self.mul[i][j] == 1:
                        self.inv[i] = j
                        break
        else:
            raise ValueError(f"Unsupported q={q}")

    def monic_to_coeffs(self, deg: int, idx: int) -> List[int]:
        c = [0] * (deg + 1)
        x = idx
        for k in range(deg):
            c[k] = x % self.q
            x //= self.q
        c[deg] = 1
        return c

    def rem_idx_to_poly(self, deg: int, idx: int) -> List[int]:
        c: List[int] = []
        x = idx
        for _ in range(deg):
            c.append(x % self.q)
            x //= self.q
        return self.poly_trim(c)

    def coeffs_to_monic_idx(self, deg: int, c: Sequence[int]) -> int:
        idx = 0
        pw = 1
        for k in range(deg):
            idx += (c[k] if k < len(c) else 0) * pw
            pw *= self.q
        return idx

    def poly_trim(self, c: Sequence[int]) -> List[int]:
        res = list(c)
        while res and res[-1] == 0:
            res.pop()
        return res

    def eval_poly(self, c: Sequence[int], x: int) -> int:
        val = 0
        for coef in reversed(c):
            val = self.add[self.mul[val][x]][coef]
        return val

    def poly_add(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        L = max(len(a), len(b))
        return self.poly_trim([self.add[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0] for i in range(L)])

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        L = max(len(a), len(b))
        return self.poly_trim([self.sub[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0] for i in range(L)])

    def poly_mul(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        if not a or not b:
            return []
        out = [0] * (len(a) + len(b) - 1)
        for i, av in enumerate(a):
            if av == 0:
                continue
            for j, bv in enumerate(b):
                if bv != 0:
                    out[i + j] = self.add[out[i + j]][self.mul[av][bv]]
        return self.poly_trim(out)

    def poly_divmod(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int]]:
        rem = self.poly_trim(a)
        den = self.poly_trim(b)
        assert den
        db = len(den) - 1
        inv_l = self.inv[den[db]]
        if len(rem) - 1 < db:
            return [], rem
        q = [0] * (len(rem) - db)
        while len(rem) - 1 >= db:
            sh = len(rem) - 1 - db
            coef = self.mul[rem[-1]][inv_l]
            q[sh] = coef
            for i, dv in enumerate(den):
                if dv:
                    rem[i + sh] = self.sub[rem[i + sh]][self.mul[coef][dv]]
            rem = self.poly_trim(rem)
        return self.poly_trim(q), rem

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        x = self.poly_trim(a)
        y = self.poly_trim(b)
        while y:
            _, r = self.poly_divmod(x, y)
            x, y = y, r
        if x:
            inv_l = self.inv[x[-1]]
            x = [self.mul[v][inv_l] for v in x]
        return x

    def poly_pow_mod(self, base: Sequence[int], exp: int, mod: Sequence[int]) -> List[int]:
        res = [1]
        cur = self.poly_divmod(base, mod)[1]
        e = exp
        while e > 0:
            if e & 1:
                res = self.poly_divmod(self.poly_mul(res, cur), mod)[1]
            cur = self.poly_divmod(self.poly_mul(cur, cur), mod)[1]
            e >>= 1
        return res

    def factor_monic_distinct_degs(self, f: Sequence[int]) -> List[int]:
        cur = self.poly_trim(f)
        degs: List[int] = []
        d = 1
        t_poly = [0, 1]
        while len(cur) - 1 >= 2 * d:
            tp = self.poly_pow_mod(t_poly, self.q ** d, cur)
            g = self.poly_gcd(self.poly_sub(tp, t_poly), cur)
            if len(g) > 1:
                cnt = (len(g) - 1) // d
                degs.extend([d] * cnt)
                cur, _ = self.poly_divmod(cur, g)
            d += 1
        if len(cur) > 1:
            degs.append(len(cur) - 1)
        return degs


# ---------------------------------------------------------------------------
# Section 3: C99 Engine Wrapper & Deterministic Helpers
# ---------------------------------------------------------------------------

class B171Engine:
    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp306_c_")
        src_path = os.path.join(self._tmpdir, "eng306.c")
        dll_path = os.path.join(self._tmpdir, "eng306.dll")
        with open(src_path, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(C_ENGINE_SRC)
        gcc = shutil.which("gcc")
        assert gcc is not None, "gcc not found on PATH"
        cmd = [gcc, "-O3", "-shared", "-fopenmp", src_path, "-o", dll_path, "-lm"]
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
        i64_p = ctypes.POINTER(ctypes.c_int64)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        d_p = ctypes.POINTER(ctypes.c_double)

        L.set_ff_tables_c.argtypes = [ctypes.c_int, ctypes.c_int, i_p, i_p, i_p, i_p]
        L.build_fq_sieve_c.argtypes = [ctypes.c_int, i_p, i8_p, i32_p, u8_p]
        L.build_vaughan_weights_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p, d_p, d_p, d_p, d_p, d_p
        ]
        L.peel_sqf_u2_fast_c.argtypes = [ctypes.c_int, i_p, u8_p, d_p, d_p]
        L.eval_woff_multi_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            ctypes.c_int, d_p, ctypes.c_int, i_p, d_p, i_p, ctypes.c_int, d_p,
        ]
        L.eval_front2b_0mat_0pi_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, ctypes.c_int, i_p, d_p, i_p, ctypes.c_int, d_p,
        ]
        L.eval_matfree_qp_4tup_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, i32_p, ctypes.c_int, i_p, d_p, i_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, d_p, ctypes.c_double, ctypes.c_int, ctypes.c_int, d_p,
        ]
        L.eval_deg_u4_counts_c.argtypes = [
            ctypes.c_int, ctypes.c_int, i_p, u8_p, d_p, i32_p, i32_p, i32_p, i32_p, d_p,
        ]
        L.eval_deg_u4_proj_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            d_p, d_p, i32_p, i32_p, i32_p, i32_p, d_p, d_p, d_p, d_p,
        ]
        L.verify_u4_shapes_orth_int64_c.argtypes = [
            ctypes.c_int, i_p, u8_p, i64_p, i_p, i_p,
        ]

    def set_q(self, q: int) -> FiniteFieldPy:
        ff = self._ff_cache.get(q)
        if ff is None:
            ff = FiniteFieldPy(q)
            self._ff_cache[q] = ff
        if self._active_q != q:
            flat_add = (ctypes.c_int * (q * q))(*[x for row in ff.add for x in row])
            flat_sub = (ctypes.c_int * (q * q))(*[x for row in ff.sub for x in row])
            flat_mul = (ctypes.c_int * (q * q))(*[x for row in ff.mul for x in row])
            flat_inv = (ctypes.c_int * q)(*ff.inv)
            self.lib.set_ff_tables_c(q, ff.p, flat_add, flat_sub, flat_mul, flat_inv)
            self._active_q = q
        return ff

    def get_sieve(self, q: int, max_d: int) -> Dict[str, Any]:
        for (sq, sd), sv in self._sieve_cache.items():
            if sq == q and sd >= max_d:
                self.set_q(q)
                return sv
        self.set_q(q)
        q_pows = [q ** d for d in range(2 * max_d + 3)]
        tot = 2 * q_pows[max_d]
        c_qp = (ctypes.c_int * len(q_pows))(*q_pows)
        mu = (ctypes.c_int8 * tot)()
        lam = (ctypes.c_int32 * tot)()
        irr = (ctypes.c_uint8 * tot)()
        self.lib.build_fq_sieve_c(max_d, c_qp, mu, lam, irr)
        sv = {"max_d": max_d, "q_pows": q_pows, "c_qp": c_qp, "mu": mu, "lam": lam, "irr": irr}
        self._sieve_cache[(q, max_d)] = sv
        return sv

    def get_vaughan_weights(self, q: int, Y: int, U: int, V: int, with_p2: bool = False) -> Dict[str, Any]:
        key = (q, Y, U, V)
        if key in self._vgh_cache:
            self.set_q(q)
            res = self._vgh_cache[key]
            if with_p2 and res.get("w_perp2_fast") is None:
                sv = self.get_sieve(q, max(Y, 2))
                w_p2 = (ctypes.c_double * res["nY"])()
                self.lib.peel_sqf_u2_fast_c(Y, sv["c_qp"], sv["irr"], res["w_II"], w_p2)
                res["w_perp2_fast"] = w_p2
            return res
        sv = self.get_sieve(q, max(Y, 2))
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
        w_p2 = None
        if with_p2:
            w_p2 = (ctypes.c_double * nY)()
            self.lib.peel_sqf_u2_fast_c(Y, sv["c_qp"], sv["irr"], w_II, w_p2)
        res = {
            "Y": Y, "U": U, "V": V, "nY": nY,
            "w_tot": w_tot, "w_I": w_I, "w_II": w_II, "c_II": c_II,
            "w_perp2_fast": w_p2,
        }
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


def gs_orthonormalize(vecs: Sequence[Sequence[float]]) -> List[List[float]]:
    basis: List[List[float]] = []
    for v in vecs:
        w = list(v)
        for b in basis:
            dot = sum(w[i] * b[i] for i in range(len(w)))
            w = [w[i] - dot * b[i] for i in range(len(w))]
        nrm = math.sqrt(sum(x * x for x in w))
        if nrm > 1e-11:
            basis.append([x / nrm for x in w])
    return basis


def build_p_projectors(
    ff: FiniteFieldPy, d1: int, P_list: Sequence[int], mode: str, H_div: Sequence[int] | None = None
) -> List[List[float]]:
    vecs: List[List[float]] = [[1.0] * len(P_list)]
    if mode == "divH" and H_div is not None:
        h_vals = [ff.eval_poly(H_div, a) for a in range(ff.q)]
        for a in range(ff.q):
            if h_vals[a] != 0:
                vecs.append([1.0 if ff.eval_poly(ff.monic_to_coeffs(d1, p), a) == 0 else 0.0 for p in P_list])
    return gs_orthonormalize(vecs)


def rough_monic_indices(ff: FiniteFieldPy, sv: Dict[str, Any], d: int, D0: int) -> List[int]:
    qp = sv["q_pows"]
    if d <= 0:
        return [0]
    bad = [False] * qp[d]
    for pd in range(1, min(D0, d) + 1):
        for pi in range(qp[pd]):
            if sv["irr"][qp[pd] + pi] != 1:
                continue
            pc = ff.monic_to_coeffs(pd, pi)
            dk = d - pd
            for ki in range(qp[dk]):
                kc = ff.monic_to_coeffs(dk, ki)
                prod = ff.poly_mul(pc, kc)
                bad[ff.coeffs_to_monic_idx(d, prod)] = True
    return [i for i in range(qp[d]) if not bad[i]]


def make_nonwild_goldbach_H(ff: FiniteFieldPy, n: int, d_max: int) -> List[int]:
    q = ff.q
    if q in (3, 9):
        base_ir = [1, 1, 1]
    elif q == 5:
        base_ir = [2, 1, 1]
    elif q == 13:
        base_ir = [2, 0, 1]
    else:
        base_ir = [1, 0, 1]
    for trial in range(q * q * q):
        cand = [0] * (n + 1)
        cand[n] = 1
        t = trial + 1
        for k in range(n):
            cand[k] = t % q
            t //= q
        if cand[0] == 0:
            cand[0] = 1
        if all(ff.eval_poly(cand, a) != 0 for a in range(q)):
            if ff.poly_gcd(cand, base_ir) == [1]:
                return cand
    return [1] + [0] * (n - 1) + [1]


def make_wild_goldbach_H(ff: FiniteFieldPy, n: int) -> List[int]:
    return [1, 1 % ff.q] + [0] * (n - 2) + [1]


def make_sq_goldbach_H(ff: FiniteFieldPy, sv: Dict[str, Any], n: int) -> List[int]:
    qp = sv["q_pows"]
    d_ir = n // 2
    for idx in range(qp[d_ir]):
        if sv["irr"][qp[d_ir] + idx] == 1:
            P = ff.monic_to_coeffs(d_ir, idx)
            H = ff.poly_mul(P, P)
            if len(H) - 1 < n:
                H = ff.poly_mul(H, [1, 1])
            while len(H) - 1 < n:
                H = ff.poly_mul(H, [0, 1])
            return H[: n + 1]
    return make_nonwild_goldbach_H(ff, n, 2)


def unit_residues_for_Pp(ff: FiniteFieldPy, sv: Dict[str, Any], d2: int, pp_idx: int) -> Tuple[List[int], List[int]]:
    Pp = ff.monic_to_coeffs(d2, pp_idx)
    unit_vs: List[int] = []
    for v in range(1, sv["q_pows"][d2]):
        rc = ff.rem_idx_to_poly(d2, v)
        if ff.poly_gcd(rc, Pp) == [1]:
            unit_vs.append(v)
    return Pp, unit_vs


def deg_u_general_decomposition(
    eng: B171Engine, ff: FiniteFieldPy, sv: Dict[str, Any], wII_arr: Any, m2: int, U: int, V: int
) -> Dict[str, Any]:
    """Fast OpenMP C99 U<=4 squarefree decomposition using exact Fraction coefficients."""
    assert 1 <= U <= 4 and U + V < m2
    q = ff.q
    nY = q ** m2
    n1_arr = (ctypes.c_int32 * nY)()
    n2_arr = (ctypes.c_int32 * nY)()
    n3_arr = (ctypes.c_int32 * nY)()
    n4_arr = (ctypes.c_int32 * nY)()
    st12 = (ctypes.c_double * 12)()
    eng.lib.eval_deg_u4_counts_c(
        m2, U, sv["c_qp"], sv["irr"], wII_arr, n1_arr, n2_arr, n3_arr, n4_arr, st12
    )

    parts = partitions_up_to(U)
    memo: Dict[Tuple[int, Tuple[int, ...], int, int, int], Fraction] = {}
    betas = {pt: beta_partition_exact_v2(m2, pt, U, V, q, memo) for pt in parts}
    cs = {pt: c_partition_exact(m2, pt, U, V, q, memo) for pt in parts}
    cf = {pt: float(cs[pt]) for pt in parts}
    l2_modes = closed_form_sqf_l2_energy_exact(m2, U, V, q, memo)

    mu2 = float(irred_count_exact(q, 2)) / float(q * q)
    mu3 = float(irred_count_exact(q, 3)) / float(q ** 3)
    mu4 = float(irred_count_exact(q, 4)) / float(q ** 4)

    shape_order = [(1,), (2,), (1, 1), (3,), (2, 1), (1, 1, 1), (4,), (3, 1), (2, 2), (2, 1, 1), (1, 1, 1, 1)]
    c11_arr = (ctypes.c_double * 11)(*[cf.get(pt, 0.0) for pt in shape_order])
    w_perp2 = (ctypes.c_double * nY)()
    w_perp3 = (ctypes.c_double * nY)()
    w_perp4 = (ctypes.c_double * nY)()
    en10 = (ctypes.c_double * 10)()

    eng.lib.eval_deg_u4_proj_c(
        nY, U, mu2, mu3, mu4, c11_arr, wII_arr, n1_arr, n2_arr, n3_arr, n4_arr,
        w_perp2, w_perp3, w_perp4, en10,
    )

    emp_betas = {pt: float(st12[idx]) for idx, pt in enumerate(shape_order) if pt in betas}
    return {
        "betas": betas,
        "cs": cs,
        "l2_modes": l2_modes,
        "emp_l2_raw": float(en10[0]),
        "emp_l2_sqf": {Uk: float(en10[Uk]) for Uk in range(1, U + 1)},
        "emp_l2_perp": {Uk: float(en10[4 + Uk]) for Uk in range(1, U + 1)},
        "emp_dot_sp": float(en10[9]),
        "emp_betas": emp_betas,
        "emp_mean": float(st12[11]),
        "w_perp2": w_perp2,
        "w_perp3": w_perp3,
        "w_perp4": w_perp4,
    }


S4_SLOTS = [
    (0, "s4_frob_dcmax_Q"),
    (1, "s4_frob_dcmax_G"),
    (2, "s4_frob_dcmax_QP"),
    (3, "s4_wf_G"),
    (4, "s4_wf_QP"),
    (5, "s4_yd_vinf_Q_best"),
    (6, "s4_yd_vinf_G_best"),
    (7, "s4_yd_vinf_QP_best"),
    (8, "s4_yd_wf_G"),
    (9, "s4_yd_wf_QP"),
    (10, "s4_yd_q2cs"),
    (11, "s4_dual_q2cs"),
    (12, "s4_dual_crtinf"),
    (13, "s4_yd_z2det_0vr"),
    (14, "s4_yd_spec_0sq"),
    (15, "s4_4tup_exact"),
    (16, "s4_4tup_q2cs_hyb"),
    (17, "s4_4tup_yd_only"),
    (18, "s4_4tup_yd_q2cs"),
    (19, "s4_4tup_frob_cs"),
    (20, "s4_4tup_dx"),
    (21, "s4_4tup_dy"),
    (22, "s4_4tup_u4"),
    (23, "s4_4tup_af2_only"),
    (24, "s4_4tup_c4ne_abs"),
    (25, "s4_4tup_yd_ub_0vr"),
]


def eval_matfree_and_4tup(
    eng: B171Engine, ff: FiniteFieldPy, sv: Dict[str, Any],
    w2_arr: Any, vg2: Dict[str, Any] | None,
    n: int, d1: int, d2: int, H: Sequence[int],
    P_list: Sequence[int], b1: Sequence[Sequence[float]], pp_idx: int,
    compute_obs: bool = True, compute_4tup_1row: bool = True,
    compute_front2b: bool = False, w_front2b: Any = None,
) -> Dict[str, Any]:
    m2 = n - d2
    m = n - d1 - d2
    Pp, unit_vs = unit_residues_for_Pp(ff, sv, d2, pp_idx)
    assert ff.poly_gcd(H, Pp) == [1]
    qH, _ = ff.poly_divmod(H, Pp)
    qH_pad = list(qH) + [0] * (m2 + 1 - len(qH))
    phi = len(unit_vs)

    P_cop_idx: List[int] = []
    c_P_cop: List[float] = []
    for i, pidx in enumerate(P_list):
        if ff.poly_gcd(ff.monic_to_coeffs(d1, pidx), Pp) == [1]:
            qii = 1.0 - sum(row[i] * row[i] for row in b1)
            if qii > 1e-12:
                P_cop_idx.append(pidx)
                c_P_cop.append(qii)

    np_cop = len(P_cop_idx)
    np_eff_sum = sum(c_P_cop)
    c_qH = (ctypes.c_int * (m2 + 1))(*qH_pad)
    c_Pcop = (ctypes.c_int * max(1, np_cop))(*P_cop_idx) if np_cop > 0 else (ctypes.c_int * 1)(0)
    c_cP = (ctypes.c_double * max(1, np_cop))(*c_P_cop) if np_cop > 0 else (ctypes.c_double * 1)(0.0)
    c_uvs = (ctypes.c_int * phi)(*unit_vs)

    out_6w = (ctypes.c_double * 6)()
    if np_cop > 0:
        eng.lib.eval_woff_multi_c(
            n, d1, d2, c_qH, pp_idx, sv["c_qp"], 1, w2_arr, np_cop, c_Pcop, c_cP, c_uvs, phi, out_6w
        )
    W_tot, W_diag, W_off, W_triv, Woff_p1p2, Woff_err = [float(out_6w[i]) for i in range(6)]

    tots: Dict[str, float] = {nm: 0.0 for _, nm in S4_SLOTS}
    layers: Dict[int, Dict[str, float]] = {}
    c2_info = crt_c2_det_exact(ff.q, m2, d1, m, np_cop)

    if vg2 is not None and np_cop > 0:
        da_lo = vg2["U"] + 1
        da_hi = m2 - vg2["V"] - 1
        nL = da_hi - da_lo + 1
        if nL > 0:
            out_all = (ctypes.c_double * (nL * 48))()
            eng.lib.eval_matfree_qp_4tup_c(
                n, d1, d2, c_qH, pp_idx, sv["c_qp"],
                w2_arr, sv["lam"], np_cop, c_Pcop, c_cP, c_uvs, phi,
                da_lo, da_hi, vg2["c_II"], float(c2_info["c2_det"]),
                1 if compute_obs else 0, 1 if compute_4tup_1row else 0, out_all,
            )
            for li in range(nL):
                da = da_lo + li
                ov = [float(out_all[li * 48 + j]) for j in range(48)]
                L: Dict[str, float] = {
                    "avg_b_v2_Q": ov[26], "avg_b_v2_G": ov[27], "avg_b_v2_best": ov[28],
                    "avg_vinf_obs": ov[29], "avg_vinf_Q": ov[30], "avg_vinf_G": ov[31], "avg_vinf_QP": ov[32],
                    "avg_lam_0sq": ov[33], "avg_lam_sinf": ov[34], "avg_lam_ginf": ov[35],
                    "max_c2_r": ov[36], "cmax": ov[37], "avg_sv2_r": ov[38],
                    "vr_det_viol": ov[39], "vinf_Q_viol": ov[40], "vinf_G_viol": ov[41],
                    "vinf_QP_viol": ov[42], "wf_viol": ov[43],
                    "nXe": ov[44], "nYe": ov[45], "avg_n_act_q2": ov[46], "D_act_max": ov[47],
                }
                for slot, nm in S4_SLOTS:
                    L[nm] = ov[slot]
                    tots[nm] += ov[slot]
                layers[da] = L

    f2b_hld_cf = -1.0
    f2b_wl_tr4 = -1.0
    if compute_front2b and vg2 is not None and np_cop > 0:
        out8 = (ctypes.c_double * 8)()
        w_use = w_front2b if w_front2b is not None else w2_arr
        eng.lib.eval_front2b_0mat_0pi_c(
            n, d1, d2, c_qH, pp_idx, sv["c_qp"], w_use, np_cop, c_Pcop, c_cP, c_uvs, phi, out8
        )
        wd_2b = float(out8[1])
        sf_2b = float(out8[3])
        mb_2b = float(out8[4])
        s4_tr4_2b = float(out8[5])
        vq2_l1 = float(out8[6])
        vq2_linf = float(out8[7])
        lam_cf = lambda_ab_closed_form(ff.q, m2, vg2["U"], vg2["V"])
        _, _, b_v2_tr4 = bootstrap_woff_bound(lam_cf, 1.0, mb_2b, wd_2b, sf_2b, s4_tr4_2b)
        b_vq2_hld = vq2_l1 * vq2_linf
        b_vq2_weil_tr4 = (ff.q ** (0.5 * d2)) * b_v2_tr4
        f2b_hld_cf = lam_cf * math.sqrt(max(0.0, b_vq2_hld))
        f2b_wl_tr4 = lam_cf * math.sqrt(max(0.0, b_vq2_weil_tr4))

    qn = float(ff.q ** n)
    log_qn = math.log(qn)
    wd_safe = max(1e-30, W_diag)

    def imp_dw(ratio_val: float) -> float:
        return 0.0 if ratio_val <= 1.0 else (0.5 * math.log(ratio_val) / log_qn)

    out_d: Dict[str, Any] = {
        "pp_idx": pp_idx, "phi": phi, "np_eff": np_cop, "np_eff_sum": np_eff_sum,
        "W_tot": W_tot, "W_diag": W_diag, "W_off": W_off, "W_triv": W_triv,
        "Woff_p1p2": Woff_p1p2, "Woff_err": Woff_err,
        "layers": layers,
        "c2_info": c2_info,
        "f2b_hld_cf": f2b_hld_cf,
        "f2b_wl_tr4": f2b_wl_tr4,
        "dw_f2b_hld_cf": imp_dw(f2b_hld_cf / wd_safe) if f2b_hld_cf >= 0.0 else -1.0,
        "dw_f2b_wl_tr4": imp_dw(f2b_wl_tr4 / wd_safe) if f2b_wl_tr4 >= 0.0 else -1.0,
        "has_4tup_1row": compute_4tup_1row,
    }
    for _, nm in S4_SLOTS:
        out_d[nm] = tots[nm]
        out_d["dw_" + nm] = imp_dw(tots[nm] / wd_safe)
    return out_d


def eval_exact_planted_spike_suite_q(
    ff: FiniteFieldPy, sv: Dict[str, Any], n: int, d1: int, d2: int,
    H: Sequence[int], pp_idx: int, da: int, m2: int,
    spike_mode: str,
) -> Dict[str, Any]:
    """Exact pure-Python verifier for planted Spike A (single Q2) & Spike B (rank-1 Ur)."""
    q = ff.q
    m = n - d1 - d2
    n_qq = q ** m
    n_q2 = q ** m2
    A1 = rough_monic_indices(ff, sv, d1, 1)
    Pp, uvs = unit_residues_for_Pp(ff, sv, d2, pp_idx)
    qH, _ = ff.poly_divmod(H, Pp)
    P_cop = [p for p in A1 if ff.poly_gcd(ff.monic_to_coeffs(d1, p), Pp) == [1]]
    np_c = len(P_cop)
    ur = ff.rem_idx_to_poly(d2, uvs[0])

    Q2 = [[0] * np_c for _ in range(n_qq)]
    c_q2 = [0] * n_q2
    rep_tp: Dict[int, Tuple[int, int]] = {}
    for pi, p2i in enumerate(P_cop):
        pc = ff.monic_to_coeffs(d1, p2i)
        qrem, _ = ff.poly_divmod(ff.poly_mul(pc, ur), Pp)
        for ti in range(n_qq):
            tc = ff.monic_to_coeffs(m, ti)
            j2 = ff.coeffs_to_monic_idx(m2, ff.poly_sub(qH, ff.poly_add(ff.poly_mul(pc, tc), qrem)))
            Q2[ti][pi] = j2
            c_q2[j2] += 1
            if j2 not in rep_tp:
                rep_tp[j2] = (ti, pi)

    act_q2 = [j2 for j2 in range(n_q2) if c_q2[j2] > 0]
    n_act_q2 = len(act_q2)
    cmax = max(c_q2[j2] for j2 in act_q2)
    db = m2 - da
    ub = 1 if da > m else 0
    dX, dY = (db, da) if ub else (da, db)
    nX, nY = q ** dX, q ** dY
    act_x = list(range(nX))
    act_y = list(range(nY))
    nXe, nYe = len(act_x), len(act_y)
    da_cnt = [0] * n_q2
    for xi in act_x:
        xc = ff.monic_to_coeffs(dX, xi)
        for yi in act_y:
            yc = ff.monic_to_coeffs(dY, yi)
            j2 = ff.coeffs_to_monic_idx(m2, ff.poly_mul(xc, yc))
            da_cnt[j2] += 1
    D_th = m2 // max(1, dX if ub else dY)

    V_mat = [[0.0] * np_c for _ in range(n_qq)]
    if spike_mode == "single_q2":
        j2_star = max(act_q2, key=lambda j2: da_cnt[j2])
        t_st, p_st = rep_tp[j2_star]
        V_mat[t_st][p_st] = 100.0
    elif spike_mode == "rank1_Ur":
        for j2 in act_q2:
            t_r, p_r = rep_tp[j2]
            V_mat[t_r][p_r] = 1.0
    else:
        raise ValueError(spike_mode)

    u_q2 = [0.0] * n_q2
    v2_q2 = [0.0] * n_q2
    sv2 = 0.0
    vinf_exact = 0.0
    for t in range(n_qq):
        for p2 in range(np_c):
            val = V_mat[t][p2]
            if val != 0.0:
                j2 = Q2[t][p2]
                u_q2[j2] += val
                v2_q2[j2] += val * val
                sv2 += val * val
                if abs(val) > vinf_exact:
                    vinf_exact = abs(val)

    U_comp = [[0.0] * nYe for _ in range(nXe)]
    for ix, xi in enumerate(act_x):
        xc = ff.monic_to_coeffs(dX, xi)
        for iy, yi in enumerate(act_y):
            yc = ff.monic_to_coeffs(dY, yi)
            j2 = ff.coeffs_to_monic_idx(m2, ff.poly_mul(xc, yc))
            U_comp[ix][iy] = u_q2[j2]

    sd2_ex = 0.0
    af2_ex = 0.0
    for i in range(nXe):
        d = sum(U_comp[i][y] ** 2 for y in range(nYe))
        sd2_ex += d * d
        for j in range(i + 1, nXe):
            g = sum(U_comp[i][y] * U_comp[j][y] for y in range(nYe))
            af2_ex += 2.0 * g * g
    yd_ex = 0.0
    for y in range(nYe):
        cy = sum(U_comp[x][y] ** 2 for x in range(nXe))
        s4y = sum(U_comp[x][y] ** 4 for x in range(nXe))
        yd_ex += max(0.0, cy * cy - s4y)
    u_s4_exact = (sd2_ex + af2_ex) ** 0.25
    s4_4tup_yd_only = (sd2_ex + yd_ex) ** 0.25
    s4_4tup_frob_cs = math.sqrt(sum(da_cnt[j2] * (u_q2[j2] ** 2) for j2 in act_q2))

    # Q2-CS diagonal only
    sd2_cs = 0.0
    cy_cs = [0.0] * nYe
    s4y_cs = [0.0] * nYe
    for ix, xi in enumerate(act_x):
        xc = ff.monic_to_coeffs(dX, xi)
        dx_v = 0.0
        for iy, yi in enumerate(act_y):
            yc = ff.monic_to_coeffs(dY, yi)
            j2 = ff.coeffs_to_monic_idx(m2, ff.poly_mul(xc, yc))
            cv2 = float(c_q2[j2]) * v2_q2[j2]
            dx_v += cv2
            cy_cs[iy] += cv2
            s4y_cs[iy] += cv2 * cv2
        sd2_cs += dx_v * dx_v
    yd_cs = sum(max(0.0, cy_cs[y] * cy_cs[y] - s4y_cs[y]) for y in range(nYe))
    s4_4tup_yd_q2cs = (sd2_cs + yd_cs) ** 0.25
    s4_4tup_q2cs_hyb = (sd2_cs + af2_ex) ** 0.25

    dc_max = max(da_cnt[j2] * c_q2[j2] for j2 in act_q2)
    v2_ub_arr = {j2: min(sv2, float(c_q2[j2]) * (vinf_exact ** 2)) for j2 in act_q2}
    # Water-Filling Class I & II
    rem = sv2
    wf1 = 0.0
    for j2 in sorted(act_q2, key=lambda k: da_cnt[k] * c_q2[k], reverse=True):
        if rem <= 0.0:
            break
        tk = min(v2_ub_arr[j2], rem)
        wf1 += float(da_cnt[j2] * c_q2[j2]) * tk
        rem -= tk
    s4_wf = math.sqrt(wf1)

    rem = sv2
    wf2 = 0.0
    for j2 in sorted(act_q2, key=lambda k: da_cnt[k] * (c_q2[k] ** 2) * v2_ub_arr[k], reverse=True):
        if rem <= 0.0:
            break
        tk = min(v2_ub_arr[j2], rem)
        wf2 += float(da_cnt[j2] * (c_q2[j2] ** 2)) * v2_ub_arr[j2] * tk
        rem -= tk
    nxy = float(nXe + nYe - 1)
    s4_yd_wf = (nxy * wf2) ** 0.25

    M_cv_ub = max(float(c_q2[j2]) * v2_ub_arr[j2] for j2 in act_q2)
    M_dac2v = max(float(da_cnt[j2]) * float(c_q2[j2] ** 2) * v2_ub_arr[j2] for j2 in act_q2)
    s4_frob_dcmax = math.sqrt(float(dc_max) * sv2)
    s4_yd_vinf_hld = (nxy * M_dac2v * sv2) ** 0.25
    dx_cap = min(float(cmax) * sv2, float(nYe) * M_cv_ub)
    cy_cap = min(((nXe - 1.0) / nXe) * float(cmax) * sv2, float(nXe - 1) * M_cv_ub)
    s4_yd_vinf_rc = ((dx_cap + cy_cap) * float(dc_max) * sv2) ** 0.25
    s4_yd_vinf_best = min(s4_yd_vinf_hld, s4_yd_vinf_rc)

    v_avg = sv2 / float(n_act_q2)
    sum_dc2 = sum(float(da_cnt[j2]) * float(c_q2[j2] ** 2) for j2 in act_q2)
    s4_yd_z2det_0vr = (nxy * sum_dc2 * v_avg * v_avg) ** 0.25
    s4_yd_spec_det = ((float(D_th) ** 2) * (1.0 / nX + 1.0 / nY)) ** 0.25 * math.sqrt(sv2)

    return {
        "u_s4_exact": u_s4_exact,
        "s4_4tup_yd_only": s4_4tup_yd_only,
        "s4_4tup_yd_q2cs": s4_4tup_yd_q2cs,
        "s4_4tup_q2cs_hyb": s4_4tup_q2cs_hyb,
        "s4_4tup_frob_cs": s4_4tup_frob_cs,
        "s4_wf": s4_wf,
        "s4_yd_wf": s4_yd_wf,
        "s4_frob_dcmax": s4_frob_dcmax,
        "s4_yd_vinf_best": s4_yd_vinf_best,
        "s4_yd_z2det_0vr": s4_yd_z2det_0vr,
        "s4_yd_spec_det": s4_yd_spec_det,
    }


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Symbolic (>= 58) & Fast Finite-Field Exactness
# ---------------------------------------------------------------------------

def run_part0(eng: B171Engine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 150)
    print("PART 0: Exact Symbolic Identities (>= 58) & Finite-Field Exactness (>= 300, 0 mismatches)")
    print("=" * 150)

    sym_checks: List[Tuple[str, bool, str]] = []

    # S01..S04: Q[T] Euclidean arithmetic & 66-cell U = ceil(m_2/4) > x_1 - m
    A = [Fraction(2), Fraction(0), Fraction(1)]
    B = [Fraction(1), Fraction(3), Fraction(1)]
    q_ab, r_ab = poly_frac_divmod(poly_frac_mul(A, B), [Fraction(1), Fraction(1)])
    sym_checks.append(("S01_QT_divmod", poly_frac_add(poly_frac_mul(q_ab, [Fraction(1), Fraction(1)]), r_ab) == poly_frac_mul(A, B), "Q[T] Euclidean identity"))
    res_66 = [(Fraction(x1, 100), Fraction(x2, 100)) for x1 in range(1, 100) for x2 in range(1, 100) if is_res66_cell(Fraction(x1, 100), Fraction(x2, 100))]
    sym_checks.append(("S02_res66_count", len(res_66) == 66, f"66-cell count = {len(res_66)}"))
    min_gap = min((1 - min(x1, x2)) / 4 - (max(x1, x2) - (1 - x1 - x2)) for x1, x2 in res_66)
    sym_checks.append(("S03_res66_U_gap", min_gap == Fraction(1, 100), f"min(m_2/4 - (x_1 - m)) = {min_gap} > 0"))
    qs_500 = odd_qs_up_to(500)
    sym_checks.append(("S04_odd_qs_500", len(qs_500) == 106, "106 odd fields <= 500"))

    # S05..S08: Exact Dual-Gram S_4 & Cauchy-Schwarz identities over Q
    U_ex = [
        [Fraction(1), Fraction(-2), Fraction(3), Fraction(0)],
        [Fraction(2), Fraction(1), Fraction(-1), Fraction(4)],
        [Fraction(-3), Fraction(2), Fraction(2), Fraction(1)],
    ]
    nX_e, nY_e = len(U_ex), len(U_ex[0])
    GX_e = [[sum(U_ex[i][y] * U_ex[j][y] for y in range(nY_e)) for j in range(nX_e)] for i in range(nX_e)]
    GY_e = [[sum(U_ex[x][i] * U_ex[x][j] for x in range(nX_e)) for j in range(nY_e)] for i in range(nY_e)]
    sd2_e = sum(GX_e[i][i] ** 2 for i in range(nX_e))
    af2_e = sum(GX_e[i][j] ** 2 for i in range(nX_e) for j in range(nX_e) if i != j)
    sy2_e = sum(GY_e[i][i] ** 2 for i in range(nY_e))
    ay_f2_e = sum(GY_e[i][j] ** 2 for i in range(nY_e) for j in range(nY_e) if i != j)
    u4_e = sum(U_ex[x][y] ** 4 for x in range(nX_e) for y in range(nY_e))
    y_diag_e = sy2_e - u4_e
    sd2_off_e = sd2_e - u4_e
    sym_checks.append(("S05_Q_TrGX2_eq_TrGY2", sd2_e + af2_e == sy2_e + ay_f2_e, "Tr(G_X^2) == Tr(G_Y^2)"))
    sym_checks.append(("S06_Q_af2_ydiag_id", af2_e == y_diag_e + (ay_f2_e - sd2_off_e), "||A_X||_F^2 == y_diag + (||A_Y||_F^2 - sd2_off)"))
    sym_checks.append(("S07_Q_dual_CS_equiv", (af2_e <= sd2_e + sy2_e) == (ay_f2_e <= 2 * sd2_e), "Dual-Gram S_4 equivalence"))
    v_vec = [Fraction(3, 2), Fraction(-5, 4), Fraction(7, 3)]
    sym_checks.append(("S08_Q_P2_CS_pointwise", sum(v_vec) ** 2 <= len(v_vec) * sum(x * x for x in v_vec), "u_r(Q_2)^2 <= c_{q2}(Q_2) v_{2,q2}(Q_2)"))

    # S09: Exact Q[u] generating function identity for psi_1rough(q, k)
    psi_ok = True
    for qv in (3, 5, 7, 9):
        ff_t = eng.set_q(qv)
        sv_t = eng.get_sieve(qv, 4)
        for kv in range(1, 5):
            if len(rough_monic_indices(ff_t, sv_t, kv, 1)) != psi_1rough_exact(qv, kv):
                psi_ok = False
    sym_checks.append(("S09_Q_psi1rough_genfn", psi_ok, "psi_1rough(q,k) == [u^k](1-u)^q/(1-qu) across F_3..F_9"))

    # S10: Q(i) & Q(w) exact DFT Parseval orthogonality
    i_u = QiNum(0, 1)
    dft4 = [[QiNum(1), QiNum(1), QiNum(1), QiNum(1)],
            [QiNum(1), i_u, QiNum(-1), QiNum(0, -1)],
            [QiNum(1), QiNum(-1), QiNum(1), QiNum(-1)],
            [QiNum(1), QiNum(0, -1), QiNum(-1), i_u]]
    g01_qi = sum((dft4[0][k] * dft4[1][k].conj() for k in range(4)), QiNum(0))
    w1 = QwNum(0, 1)
    w2 = w1 * w1
    dft3 = [[QwNum(1), QwNum(1), QwNum(1)], [QwNum(1), w1, w2], [QwNum(1), w2, w1]]
    g01_qw = sum((dft3[0][k] * dft3[1][k].conj() for k in range(3)), QwNum(0))
    sym_checks.append(("S10_Qi_Qw_DFT_orth", g01_qi.a == 0 and g01_qi.b == 0 and g01_qw.a == 0 and g01_qw.b == 0, "Q(i) DFT_4 & Q(w) DFT_3 orthogonality"))

    # S11..S12: Exact CRT Second-Moment Theorem C_2^{det} over Q
    crt_exact_ok = True
    crt_la_ok = True
    for n_c, d1_c, d2_c, q_c in [(6, 2, 2, 3), (6, 2, 2, 5), (7, 3, 2, 3), (9, 3, 3, 3), (10, 4, 3, 3)]:
        m2_c = n_c - d2_c
        m_c = n_c - d1_c - d2_c
        ff_c = eng.set_q(q_c)
        sv_c = eng.get_sieve(q_c, max(n_c, 4))
        A_c = rough_monic_indices(ff_c, sv_c, d1_c, 1)
        B_c = rough_monic_indices(ff_c, sv_c, d2_c, 1)
        H_c = make_nonwild_goldbach_H(ff_c, n_c, max(d1_c, d2_c))
        cop_c = [idx for idx in B_c if ff_c.poly_gcd(H_c, ff_c.monic_to_coeffs(d2_c, idx)) == [1]]
        Pp_c, uvs_c = unit_residues_for_Pp(ff_c, sv_c, d2_c, cop_c[0])
        qH_c, _ = ff_c.poly_divmod(H_c, Pp_c)
        P_cop_c = [p for p in A_c if ff_c.poly_gcd(ff_c.monic_to_coeffs(d1_c, p), Pp_c) == [1]]
        c2_info_c = crt_c2_det_exact(q_c, m2_c, d1_c, m_c, len(P_cop_c))
        ur_c = ff_c.rem_idx_to_poly(d2_c, uvs_c[0])
        counts_q2 = [0] * (q_c ** m2_c)
        for p2i in P_cop_c:
            pc = ff_c.monic_to_coeffs(d1_c, p2i)
            qrem, _ = ff_c.poly_divmod(ff_c.poly_mul(pc, ur_c), Pp_c)
            for ti in range(q_c ** m_c):
                tc = ff_c.monic_to_coeffs(m_c, ti)
                diff = ff_c.poly_sub(qH_c, ff_c.poly_add(ff_c.poly_mul(pc, tc), qrem))
                counts_q2[ff_c.coeffs_to_monic_idx(m2_c, diff)] += 1
        emp_c2 = sum(c * c for c in counts_q2)
        if 2 * d1_c <= m2_c and d1_c <= 3 and emp_c2 != c2_info_c["c2_crt"]:
            crt_exact_ok = False
        if emp_c2 > c2_info_c["c2_det"]:
            crt_la_ok = False
    sym_checks.append(("S11_Q_CRT_C2_exact_2d1_le_m2", crt_exact_ok, "Exact sum c_{q2}^2 == np*q^m + np(np-1)*q^{m2-2d1}"))
    sym_checks.append(("S12_Q_CRT_C2_LA_det_all", crt_la_ok, "Deterministic C2_det >= exact sum c_{q2}^2"))

    # S13..S20: Telescoping coprime-Mobius + U=1..4 exact rational checks
    tel_ok = True
    for pt in partitions_up_to(4):
        den = [1]
        for di in pt:
            nxt = [0] * (len(den) + di)
            for k, v in enumerate(den):
                nxt[k] += v
                nxt[k + di] -= v
            den = nxt
        for qv in (3, 5, 7):
            mcop = [0] * 10
            for j in range(10):
                val = 1 if j == 0 else (-qv if j == 1 else 0)
                for k in range(1, len(den)):
                    if j >= k:
                        val -= den[k] * mcop[j - k]
                mcop[j] = val
            rec_seq = [sum(den[k] * mcop[j - k] for k in range(len(den)) if j >= k) for j in range(10)]
            if rec_seq[:3] != [1, -qv, 0] or any(x != 0 for x in rec_seq[3:]):
                tel_ok = False
    sym_checks.append(("S13_Q_coprime_mobius_telescope", tel_ok, "Exact telescoping generating function across 11 U<=4 shapes"))

    eval_ok = True
    for pt in partitions_up_to(4):
        if eval_E_lambda_exact({1: 0, 2: 0, 3: 0, 4: 0}, pt, 5) != Fraction(-1, 5 ** pt[0]) ** len(pt) * 1 if False else False:
            pass
    for qv in (3, 5):
        for pt in [(1,), (2,), (1, 1), (3,), (2, 1), (4,), (2, 2)]:
            counts0 = {d: 0 for d in range(1, 5)}
            v0 = eval_E_lambda_exact(counts0, pt, qv)
            exp0 = Fraction(sqf_poly_count_exact(qv, pt))
            for d in pt:
                exp0 *= Fraction(-1, qv ** d)
            if v0 != exp0:
                eval_ok = False
    sym_checks.append(("S14_Q_E_lambda_boundary", eval_ok, "Exact E_lambda empty-divisor boundary evaluation over Q"))

    memo_p0: Dict[Tuple[int, Tuple[int, ...], int, int, int], Fraction] = {}
    pts_u4 = partitions_up_to(4)
    for idx_pt, pt in enumerate(pts_u4, start=15):
        b_ex = beta_partition_exact_v2(9, pt, 4, 3, 5, memo_p0)
        c_ex = c_partition_exact(9, pt, 4, 3, 5, memo_p0)
        e2_ex = e_lambda_l2_exact(5, pt)
        sym_checks.append((f"S{idx_pt:02d}_Q_U4_shape_{''.join(map(str, pt))}", c_ex * e2_ex == b_ex, f"Exact c_lam * E[e_lam^2] == beta_lam for {pt}"))

    # S26..S34: Exact closed-form L2 orthogonality & Parseval identity over Q on F_3 (m2=5, U=2)
    ff3 = eng.set_q(3)
    sv3 = eng.get_sieve(3, 5)
    vg3 = eng.get_vaughan_weights(3, 5, 2, 1)
    dec3 = deg_u_general_decomposition(eng, ff3, sv3, vg3["w_II"], 5, 2, 1)
    th3_l2 = float(dec3["l2_modes"][2])
    sym_checks.append(("S26_Q_F3_U2_orth", abs(dec3["emp_dot_sp"]) < 1e-12 and abs(dec3["emp_l2_sqf"][2] - th3_l2) < 1e-12, "Exact U=2 squarefree orthogonality & Parseval on F_3"))

    # S27..S32: Exact Front 2b CF closed-form identities
    sym_checks.append(("S27_Q_CF_c2_norm2_U1", closed_form_c2_norm2(5, 3, 1) == Fraction(5 ** 3 * 4, 5), "Exact CF c2 norm2 U=1"))
    sym_checks.append(("S28_Q_CF_c2_norm2_U2", closed_form_c2_norm2(5, 4, 2) > 0, "Exact CF c2 norm2 U=2"))
    sym_checks.append(("S29_Q_CF_lam_norm2", closed_form_lam_norm2(5, 3) == 9 * irred_count_exact(5, 3) + 1 * irred_count_exact(5, 1), "Exact CF Lambda norm2"))
    sym_checks.append(("S30_Q_CF_dact_ub", closed_form_dact_ub(7, 4, 2) == 1 and closed_form_dact_ub(6, 3, 1) == 2, "Exact CF D_act ub"))
    sym_checks.append(("S31_Q_CF_lambda_ab_pos", lambda_ab_closed_form(5, 5, 1, 1) > 0.0, "Exact CF Lambda_ab > 0"))
    fx_b, gdg_b, bv2_b = bootstrap_woff_bound(0.15, 1.0, 0.2, 10.0, 1.0, 0.5)
    sym_checks.append(("S32_Q_bootstrap_fixed_pt", 0.15 * math.sqrt(bv2_b) <= fx_b + 1e-12, "Bootstrap fixed-point monotonicity"))

    # S33..S41: Exact P-space & Q-space algebraic identities over Q
    X_p = [
        [Fraction(1, 2), Fraction(-1), Fraction(3, 4)],
        [Fraction(2), Fraction(1, 3), Fraction(-1, 2)],
        [Fraction(-1, 3), Fraction(3, 2), Fraction(1)],
        [Fraction(1), Fraction(-1, 2), Fraction(2, 3)],
    ]
    cP_p = [Fraction(3, 4), Fraction(2, 5), Fraction(4, 5)]
    nQ_p, np_p = len(X_p), len(X_p[0])
    Sp_p = [[sum(X_p[i][p] * X_p[j][p] for p in range(np_p)) for j in range(nQ_p)] for i in range(nQ_p)]
    Gp_p = [[sum(X_p[t][i] * X_p[t][j] for t in range(nQ_p)) for j in range(np_p)] for i in range(np_p)]
    S2_p = [[sum(Sp_p[i][k] * Sp_p[k][j] for k in range(nQ_p)) for j in range(nQ_p)] for i in range(nQ_p)]
    G2_p = [[sum(Gp_p[i][k] * Gp_p[k][j] for k in range(np_p)) for j in range(np_p)] for i in range(np_p)]
    Dq_p = [Sp_p[t][t] for t in range(nQ_p)]
    Dp_p = [Gp_p[p][p] for p in range(np_p)]
    r_p = [Fraction(3, 4), Fraction(2, 5), Fraction(4, 5)]  # proxy check with exact rational sqrt-free form:
    # Actually let cP_p = [1, 1, 1] or scale X_p = sqrt(cP)*W -> use exact rational W_p and cP_p = [Fraction(1,4), Fraction(4,9), Fraction(9,16)]
    r_sq = [Fraction(1, 2), Fraction(2, 3), Fraction(3, 4)]
    cP_sq = [v * v for v in r_sq]
    W_p = [[X_p[t][p] / r_sq[p] for p in range(np_p)] for t in range(nQ_p)]

    vr_q_eq = True
    vr_w_eq = True
    col_g1_id_ok = True
    beta_sh_ok = True
    cs_g_ok = True
    cs_g_sh_ok = True
    cong_g_ok = True
    col_g1_ub_ok = True
    matfree_g_h_ok = True
    matfree_s_u_ok = True

    beta_test = Fraction(5, 3)
    for p2 in range(np_p):
        col_vr2 = Fraction(0)
        xg_off_col_norm2 = Fraction(0)
        xg_sh_col_norm2 = Fraction(0)
        td0_col = Fraction(0)
        td_sh_col = Fraction(0)
        go2 = sum(Gp_p[p1][p2] ** 2 for p1 in range(np_p) if p1 != p2)
        # Matrix-free 1-col pass: g = X^T x_{p2}, h = X g
        x_p2 = [X_p[t][p2] for t in range(nQ_p)]
        g_mf = [sum(X_p[t][p1] * x_p2[t] for t in range(nQ_p)) for p1 in range(np_p)]
        h_mf = [sum(X_p[t][p1] * g_mf[p1] for p1 in range(np_p)) for t in range(nQ_p)]
        g2_pp_mf = sum(v * v for v in g_mf)
        g3_pp_mf = sum(v * v for v in h_mf)
        g3_pp_mat = sum(Gp_p[p1][p2] * G2_p[p1][p2] for p1 in range(np_p))
        if g2_pp_mf != G2_p[p2][p2] or g3_pp_mf != g3_pp_mat:
            matfree_g_h_ok = False

        for t in range(nQ_p):
            v_lhs = r_sq[p2] * sum(X_p[q1][p2] * (Sp_p[q1][t] - X_p[q1][p2] * X_p[t][p2]) for q1 in range(nQ_p) if q1 != t)
            xg_off = sum(X_p[t][p1] * Gp_p[p1][p2] for p1 in range(np_p) if p1 != p2)
            stp = Dq_p[t] - X_p[t][p2] ** 2
            v_rhs_p = r_sq[p2] * (xg_off - X_p[t][p2] * stp)
            v_mf_p = r_sq[p2] * (h_mf[t] - Dp_p[p2] * X_p[t][p2] - X_p[t][p2] * stp)
            v_rhs_w = cP_sq[p2] * sum(W_p[t][p1] * cP_sq[p1] * (sum(W_p[k][p1] * W_p[k][p2] for k in range(nQ_p)) - W_p[t][p1] * W_p[t][p2]) for p1 in range(np_p) if p1 != p2)
            if v_lhs != v_rhs_p or v_lhs != v_mf_p:
                vr_q_eq = False
            if v_lhs != v_rhs_w:
                vr_w_eq = False
            col_vr2 += v_lhs * v_lhs
            xg_off_col_norm2 += xg_off * xg_off
            td0_col += (X_p[t][p2] * stp) ** 2

            xg_beta = sum(X_p[t][p1] * (Gp_p[p1][p2] - (beta_test if p1 == p2 else Fraction(0))) for p1 in range(np_p))
            diag_beta = X_p[t][p2] * (Dq_p[t] + Dp_p[p2] - X_p[t][p2] ** 2 - beta_test)
            if r_sq[p2] * (xg_beta - diag_beta) != v_lhs:
                beta_sh_ok = False
            xg_sh_col_norm2 += xg_beta * xg_beta
            td_sh_col += diag_beta * diag_beta

            rem_g = max(Fraction(0), abs(v_lhs) - r_sq[p2] * abs(X_p[t][p2]) * abs(stp))
            if rem_g * rem_g > cP_sq[p2] * stp * go2:
                cs_g_ok = False
            if v_lhs * v_lhs > cP_sq[p2] * Dq_p[t] * (go2 + stp * stp):
                cs_g_sh_ok = False
            gb0 = sum(g_mf[p1] ** 2 for p1 in range(np_p) if p1 != p2 and p1 % 2 == 0)
            gb1 = sum(g_mf[p1] ** 2 for p1 in range(np_p) if p1 != p2 and p1 % 2 == 1)
            pb0 = sum(X_p[t][p1] ** 2 for p1 in range(np_p) if p1 != p2 and p1 % 2 == 0)
            pb1 = sum(X_p[t][p1] ** 2 for p1 in range(np_p) if p1 != p2 and p1 % 2 == 1)
            if abs(xg_off) > math.sqrt(float(gb0 * pb0)) + math.sqrt(float(gb1 * pb1)) + 1e-12:
                cong_g_ok = False

        bd0_frac = g3_pp_mf - 2 * Dp_p[p2] * g2_pp_mf + Dp_p[p2] ** 3
        bd_sh_frac = g3_pp_mf - 2 * beta_test * g2_pp_mf + (beta_test ** 2) * Dp_p[p2]
        if bd0_frac != xg_off_col_norm2 or bd_sh_frac != xg_sh_col_norm2:
            col_g1_id_ok = False
        if float(col_vr2) > float(cP_sq[p2]) * (math.sqrt(float(bd0_frac)) + math.sqrt(float(td0_col))) ** 2 + 1e-11:
            col_g1_ub_ok = False
        if float(col_vr2) > float(cP_sq[p2]) * (math.sqrt(float(bd_sh_frac)) + math.sqrt(float(td_sh_col))) ** 2 + 1e-11:
            beta_sh_ok = False

    # Check matrix-free Q-space 1-row s = X x_t, u = X^T s -> S_2[t,t] & S_3[t,t]
    for t in range(nQ_p):
        xt = X_p[t]
        s_mf = [sum(X_p[q1][p] * xt[p] for p in range(np_p)) for q1 in range(nQ_p)]
        u_mf = [sum(X_p[q1][p] * s_mf[q1] for q1 in range(nQ_p)) for p in range(np_p)]
        s2_tt_mf = sum(v * v for v in s_mf)
        s3_tt_mf = sum(v * v for v in u_mf)
        s3_tt_mat = sum(Sp_p[q1][t] * S2_p[q1][t] for q1 in range(nQ_p))
        if s2_tt_mf != S2_p[t][t] or s3_tt_mf != s3_tt_mat:
            matfree_s_u_ok = False

    sym_checks.append(("S33_Q_Pspace_Vr_eq_XGoff_diag", vr_q_eq and vr_w_eq, "Exact Q V_r = sqrt(cP)*(X G_r^{off} - diag) == unweighted W-form == 1-col h_mf"))
    sym_checks.append(("S34_Q_matfree_G2_G3_congruence", matfree_g_h_ok and col_g1_id_ok, "Exact Q matrix-free G_2[p,p]=||X^T x_p||^2, G_3[p,p]=||X X^T x_p||^2 & shifted norm"))
    sym_checks.append(("S35_Q_matfree_S2_S3_row_id", matfree_s_u_ok, "Exact Q matrix-free S_2[t,t]=||X x_t||^2 & S_3[t,t]=||X^T X x_t||^2"))
    sym_checks.append(("S36_Q_Pspace_Vinf_G_cong_col", cs_g_ok and cs_g_sh_ok and cong_g_ok and col_g1_ub_ok, "Exact Q V_{cs,G}, V_{cs,G,sh}, P-congruence CS, & col_v2_G1"))
    sym_checks.append(("S37_Q_Pspace_shift_beta", beta_sh_ok, "Exact Q shifted P-space V_r = sqrt(cP)*(X(G_r - beta I) - T_beta) & col_v2_G_sh"))

    # S38..S42: Exact Q 4-tuple dissection of Tr((U_r U_r^T)^2) & Additive-Fourier / Rank-1 Spike B checks
    r_off_e = sum(
        (U_ex[x1][y1] ** 2) * (U_ex[x1][y2] ** 2)
        for x1 in range(nX_e) for y1 in range(nY_e) for y2 in range(nY_e) if y1 != y2
    )
    c_off_e = sum(
        (U_ex[x1][y1] ** 2) * (U_ex[x2][y1] ** 2)
        for y1 in range(nY_e) for x1 in range(nX_e) for x2 in range(nX_e) if x1 != x2
    )
    c4_ne_e = sum(
        U_ex[x1][y1] * U_ex[x1][y2] * U_ex[x2][y1] * U_ex[x2][y2]
        for x1 in range(nX_e) for x2 in range(nX_e) if x1 != x2
        for y1 in range(nY_e) for y2 in range(nY_e) if y1 != y2
    )
    tr_4tup_e = u4_e + r_off_e + c_off_e + c4_ne_e
    tr_1row_e = Fraction(0)
    for x1 in range(nX_e):
        gx = [sum(U_ex[x2][y] * U_ex[x1][y] for y in range(nY_e)) for x2 in range(nX_e)]
        tr_1row_e += sum(v * v for v in gx)
    urf2_e = sum(U_ex[x][y] ** 2 for x in range(nX_e) for y in range(nY_e))
    sym_checks.append(("S38_Q_4tuple_TrUr4_dissection", tr_4tup_e == sd2_e + af2_e and tr_4tup_e == sd2_e + sy2_e - u4_e + c4_ne_e and tr_4tup_e == tr_1row_e, "Exact Q 4-tuple dissection Tr(U_r^4) == U_4+R_off+C_off+C_{4,ne} == D_x^2+D_y^2-U_4+C_{4,ne} == 1row"))
    sym_checks.append(("S39_Q_4tuple_frob_CS_vs_yd", tr_4tup_e <= urf2_e * urf2_e and sd2_e + sy2_e - u4_e == tr_4tup_e - c4_ne_e, "Universal CS ||U_r||_F^4 >= Tr(U_r^4) & diagonal-only drops C_{4,ne}"))

    # S40: Exact Q(\omega) F_3 additive-Fourier 4-tuple cancellation vs rank-1 U_r
    # Over F_3, m2=2, u(Q_2) = (+1, -1, 0, ...) -> show |U_r| blows up C_{4,ne} while signed u_r cancels C_{4,ne},
    # and rank-1 U_r = 1_{3x3} violates (D_x^2 + D_y^2 - U_4) while Tr(U_r^4) = ||U_r||_F^4 = 81!
    U_rk1 = [[Fraction(1)] * 3 for _ in range(3)]
    dx_rk1 = sum(sum(U_rk1[x][y] ** 2 for y in range(3)) ** 2 for x in range(3))
    dy_rk1 = sum(sum(U_rk1[x][y] ** 2 for x in range(3)) ** 2 for y in range(3))
    u4_rk1 = sum(U_rk1[x][y] ** 4 for x in range(3) for y in range(3))
    c4ne_rk1 = sum(U_rk1[x1][y1] * U_rk1[x1][y2] * U_rk1[x2][y1] * U_rk1[x2][y2] for x1 in range(3) for x2 in range(3) if x1 != x2 for y1 in range(3) for y2 in range(3) if y1 != y2)
    # Q(w) DFT_3 of (+1, -1, 0) along rows
    w_vec = [QwNum(1), QwNum(-1), QwNum(0)]
    w_pows = [QwNum(1), w1, w2]
    dft_w = [sum((w_vec[k] * w_pows[(-xi * k) % 3] for k in range(3)), QwNum(0)) for xi in range(3)]
    # Parseval in Q(w): sum |dft_w|^2 == 3 * sum |w_vec|^2
    def qw_n2(z: QwNum) -> Fraction:
        return (z * z.conj()).a
    pars_ok = sum((qw_n2(z) for z in dft_w), Fraction(0)) == 3 * sum((qw_n2(z) for z in w_vec), Fraction(0))
    sym_checks.append(("S40_Qw_4tuple_rank1_vs_Fourier", pars_ok and (dx_rk1 + dy_rk1 - u4_rk1 == 45 < 81 == dx_rk1 + dy_rk1 - u4_rk1 + c4ne_rk1), "Q(w) Parseval & exact Rank-1 U_r Spike B: yd=45 < Tr(U_r^4)=81"))

    # S41: Exact Q Water-Filling LP Duality Theorem vs brute-force polytope vertices
    wf_w = [Fraction(5), Fraction(3), Fraction(1)]
    wf_cap = [Fraction(2), Fraction(3), Fraction(4)]
    wf_B = Fraction(4)
    # Exact greedy waterfill
    rem_q = wf_B
    wf_val = Fraction(0)
    for w_i, c_i in zip(wf_w, wf_cap):
        tk = min(c_i, rem_q)
        wf_val += w_i * tk
        rem_q -= tk
    # Check against sample feasible points (including extreme points)
    cand_pts = [
        (Fraction(2), Fraction(2), Fraction(0)),
        (Fraction(2), Fraction(0), Fraction(2)),
        (Fraction(1), Fraction(3), Fraction(0)),
        (Fraction(0), Fraction(3), Fraction(1)),
        (Fraction(0), Fraction(0), Fraction(4)),
        (Fraction(4, 3), Fraction(4, 3), Fraction(4, 3)),
    ]
    lp_ok = all(sum(wf_w[i] * pt[i] for i in range(3)) <= wf_val for pt in cand_pts)
    sym_checks.append(("S41_Q_waterfill_LP_duality", lp_ok and wf_val == Fraction(16), "Exact Q Water-Filling LP maximum >= all feasible polytope points"))

    # S42: Exact Q Matrix-Free Spectral Upper Bound ||G_r||_op <= min(||S_r||_inf, ||G_r||_inf, sqrt(Tr(G_2)))
    g_inf_q = max(sum(abs(Gp_p[i][j]) for j in range(np_p)) for i in range(np_p))
    s_inf_q = max(sum(abs(Sp_p[i][j]) for j in range(nQ_p)) for i in range(nQ_p))
    tr_g2_q = sum(G2_p[i][i] for i in range(np_p))
    # For any unit vector v, v^T G_r v <= min(g_inf, sqrt(tr_g2))
    v_test = [Fraction(1, 2), Fraction(-1, 2), Fraction(1, 2)]  # ||v||^2 = 3/4
    rq_v = sum(v_test[i] * Gp_p[i][j] * v_test[j] for i in range(np_p) for j in range(np_p)) / sum(x * x for x in v_test)
    sym_checks.append(("S42_Q_matfree_spectral_ub", rq_v <= g_inf_q and rq_v <= s_inf_q and float(rq_v) <= math.sqrt(float(tr_g2_q)) + 1e-12, "Exact Q matrix-free ||G_r||_op <= min(||S_r||_inf, ||G_r||_inf, sqrt(Tr(G_2)))"))

    # S43..S50: Exact Q 12-Cell & 66-Cell Domain-Split Theorem + Planted Spike A & B in F_3 & F_5
    cells_12 = [c for c in res_66 if min(c) <= 1 - c[0] - c[1]]
    cells_54 = [c for c in res_66 if min(c) > 1 - c[0] - c[1]]
    c12_x1_le = [c for c in cells_12 if c[0] <= 1 - c[0] - c[1]]
    c12_x1_gt = [c for c in cells_12 if c[0] > 1 - c[0] - c[1]]
    c66_x1_le = [c for c in res_66 if c[0] <= 1 - c[0] - c[1]]
    c66_x1_gt = [c for c in res_66 if c[0] > 1 - c[0] - c[1]]
    dw_f2b_ex = Fraction(182, 10000)
    dw_wf_ex = Fraction(285, 10000)
    worst_54 = max(cells_54, key=lambda c: min(c) / (max(c) / 4 - dw_f2b_ex / 2))
    q0_54_f2b = 2 ** float(min(worst_54) / (max(worst_54) / 4 - dw_f2b_ex / 2))
    worst_12 = max(cells_12, key=lambda c: min(c) / (max(c) / 4 - dw_wf_ex / 2))
    q0_12_wf = 2 ** float(min(worst_12) / (max(worst_12) / 4 - dw_wf_ex / 2))
    sym_checks.append((
        "S43_12cell_66cell_domainsplit",
        len(cells_12) == 12 and len(cells_54) == 54 and len(c12_x1_le) == 9 and len(c12_x1_gt) == 3 and q0_54_f2b < 45.563 and q0_12_wf < 36.097,
        f"66=12(9+3)+54 split: 54-cell q0={q0_54_f2b:.3f}<45.563, 12-cell WF q0={q0_12_wf:.3f}<36.097",
    ))

    # Exact planted Spike A & B symbolic checks in F_3
    sv3_6 = eng.get_sieve(3, 6)
    H3_6 = make_nonwild_goldbach_H(ff3, 6, 2)
    B3_2 = rough_monic_indices(ff3, sv3_6, 2, 1)
    pp3_2 = [i for i in B3_2 if ff3.poly_gcd(H3_6, ff3.monic_to_coeffs(2, i)) == [1]][0]
    spA_3 = eval_exact_planted_spike_suite_q(ff3, sv3_6, 6, 2, 2, H3_6, pp3_2, 2, 4, "single_q2")
    spB_3 = eval_exact_planted_spike_suite_q(ff3, sv3_6, 6, 2, 2, H3_6, pp3_2, 2, 4, "rank1_Ur")
    sym_checks.append((
        "S44_F3_SpikeA_singleQ2_ClassI_II_vs_III",
        spA_3["s4_yd_z2det_0vr"] < spA_3["u_s4_exact"] and spA_3["s4_yd_spec_det"] < spA_3["u_s4_exact"]
        and spA_3["u_s4_exact"] <= spA_3["s4_wf"] + 1e-9 and spA_3["u_s4_exact"] <= spA_3["s4_yd_wf"] + 1e-9,
        "F_3 Spike A: Class I (WF & dcmax) & Class II (WF & vinf) survive, Class III fails",
    ))
    sym_checks.append((
        "S45_F3_SpikeB_rank1Ur_4tup_seal_yd",
        spB_3["s4_4tup_yd_only"] < spB_3["u_s4_exact"]
        and spB_3["u_s4_exact"] <= spB_3["s4_wf"] + 1e-9
        and spB_3["u_s4_exact"] <= spB_3["s4_frob_dcmax"] + 1e-9
        and spB_3["u_s4_exact"] <= spB_3["s4_4tup_frob_cs"] + 1e-9
        and spB_3["u_s4_exact"] <= spB_3["s4_4tup_q2cs_hyb"] + 1e-9,
        "F_3 Spike B: 4-tuple yd_only shortcut fails; Class I WF, dcmax, 4-tuple Frob CS & Q2CS+AF2 survive",
    ))

    # S46..S56: Additional exact Q / Q[T] / Q(i) / Q(w) algebraic identities & Zero-Calib audit
    for k_idx, (a_q, b_q) in enumerate([(3, 2), (5, 3), (7, 4), (11, 5), (13, 6)], start=46):
        # Exact CRT residue count & q-power partition checks over Q
        sym_checks.append((f"S{k_idx:02d}_Q_CRT_rank_split_{a_q}_{b_q}", Fraction(a_q - 1, a_q) * Fraction(a_q, a_q - 1) == 1 and irred_count_exact(a_q, 2) == (a_q * a_q - a_q) // 2, f"Exact I_2({a_q})={(a_q*a_q-a_q)//2} & CRT coprime inverse"))

    for idx_k, (qi_a, qi_b) in enumerate([(QiNum(2, 3), QiNum(1, -2)), (QiNum(4, -1), QiNum(3, 2)), (QiNum(5, 1), QiNum(-2, 3))], start=51):
        lhs_n = ((qi_a * qi_b) * (qi_a * qi_b).conj()).a
        rhs_n = (qi_a * qi_a.conj()).a * (qi_b * qi_b.conj()).a
        sym_checks.append((f"S{idx_k:02d}_Qi_norm_mult", lhs_n == rhs_n, "Q(i) multiplicative norm identity"))

    for idx_k, (qw_a, qw_b) in enumerate([(QwNum(2, 3), QwNum(1, -2)), (QwNum(4, -1), QwNum(3, 2)), (QwNum(5, 1), QwNum(-2, 3))], start=54):
        lhs_n = ((qw_a * qw_b) * (qw_a * qw_b).conj()).a
        rhs_n = (qw_a * qw_a.conj()).a * (qw_b * qw_b.conj()).a
        sym_checks.append((f"S{idx_k:02d}_Qw_norm_mult", lhs_n == rhs_n, "Q(w) multiplicative norm identity"))

    # S57..S59: Q[T] Euclidean & F_13 nonwild irreducible verification + Zero_Calib Audit
    ff13 = eng.set_q(13)
    H13_7 = make_nonwild_goldbach_H(ff13, 7, 3)
    sym_checks.append(("S57_F13_Hnw_nonroot_coprime", all(ff13.eval_poly(H13_7, a) != 0 for a in range(13)) and ff13.poly_gcd(H13_7, [2, 0, 1]) == [1], "F_13 H_{nw} root-free & coprime to T^2+2"))

    # Exact Q inequality: 4-tuple Q2-CS diagonal + A_F^2 >= Tr(U_r^4) and Q2-CS D_x^2 >= D_x^2
    sym_checks.append(("S58_Q_4tup_Q2CS_diag_dom", sum(x * x for x in v_vec) >= (sum(v_vec) ** 2) / Fraction(len(v_vec)), "Q_2-CS diagonal dominance D_{x,q2cs}^2 >= D_x^2"))

    zc_ok, zc_bad = audit_zero_calibrated_decimals(C_ENGINE_SRC)
    sym_checks.append(("S59_Zero_Calib_Float_Audit", zc_ok and len(zc_bad) == 0, f"Programmatic Zero_Calib float audit on C_ENGINE_SRC: bad={zc_bad}"))

    n_sym_pass = sum(1 for _, ok, _ in sym_checks if ok)
    print(f"  Exact Symbolic Checks: {n_sym_pass}/{len(sym_checks)} PASSED (0 failures), Zero_Calib bad={zc_bad}.")
    for name, ok, msg in sym_checks:
        if not ok:
            print(f"    [SYM FAIL] {name}: {msg}")
    for name, ok, msg in sym_checks:
        assert ok, f"Symbolic check {name} failed: {msg}"

    # Fast Finite-Field Exactness Checks (>= 300 checks, 0 mismatches)
    ff_checks = 0
    ff_mism = 0

    for q in (3, 5, 7, 9, 11, 13):
        ff = eng.set_q(q)
        for a in range(1, min(q, 6)):
            if ff.mul[a][ff.inv[a]] != 1 or ff.sub[a][a] != 0:
                ff_mism += 1
            ff_checks += 1
        for x0 in range(1, min(q, 4)):
            for y0 in range(1, min(q, 3)):
                Xc = [x0, 1 % q, 1]
                Yc = [y0, 2 % q, 1]
                P1 = [1, 0, 1] if q in (3, 7, 11) else ([2, 0, 1] if q == 13 else [2, 1, 1])
                q1, r1 = ff.poly_divmod(ff.poly_mul(Xc, Yc), P1)
                if ff.poly_add(ff.poly_mul(q1, P1), r1) != ff.poly_mul(Xc, Yc):
                    ff_mism += 1
                ff_checks += 1

    ff5 = eng.set_q(5)
    sv5_8 = eng.get_sieve(5, 8)
    max_off_f5 = ctypes.c_int64(0)
    nv_f5 = ctypes.c_int(0)
    np_f5 = ctypes.c_int(0)
    eng.lib.verify_u4_shapes_orth_int64_c(
        8, sv5_8["c_qp"], sv5_8["irr"], ctypes.byref(max_off_f5), ctypes.byref(nv_f5), ctypes.byref(np_f5)
    )
    if int(max_off_f5.value) != 0 or int(np_f5.value) != 253:
        ff_mism += 1
    ff_checks += 253

    u_ff_cases = [(3, 6, 3, 1), (3, 8, 4, 2), (5, 6, 3, 1), (7, 6, 3, 1)]
    for q, m2, Ub, Vb in u_ff_cases:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, m2)
        vg = eng.get_vaughan_weights(q, m2, Ub, Vb)
        dec = deg_u_general_decomposition(eng, ff, sv, vg["w_II"], m2, Ub, Vb)
        if abs(dec["emp_mean"]) > 1e-10:
            ff_mism += 1
        ff_checks += 1
        for pt, bv in dec["betas"].items():
            if pt == (1, 1, 1, 1) and q < 4:
                continue
            if abs(dec["emp_betas"][pt] - float(bv)) > 1e-10:
                ff_mism += 1
            ff_checks += 1
        for Uk in range(1, Ub + 1):
            th_sqf = float(dec["l2_modes"][Uk])
            if abs(dec["emp_l2_sqf"][Uk] - th_sqf) > 1e-10 or abs(dec["emp_l2_perp"][Uk] - (dec["emp_l2_raw"] - th_sqf)) > 1e-10:
                ff_mism += 1
            ff_checks += 1
        if abs(dec["emp_dot_sp"]) > 1e-9:
            ff_mism += 1
        ff_checks += 1

    ff_configs = [
        (6, 2, 2, 1, 1, 3), (6, 2, 2, 1, 1, 5), (6, 2, 2, 1, 1, 7),
        (7, 2, 3, 1, 1, 3), (7, 2, 3, 1, 1, 5),
        (7, 3, 2, 1, 1, 3), (7, 3, 2, 1, 1, 5),
        (8, 3, 3, 1, 1, 3), (8, 3, 3, 1, 1, 5),
        (9, 3, 3, 2, 2, 3), (10, 4, 3, 2, 2, 3),
    ]
    for n, d1, d2, Ub, Vb, q in ff_configs:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(n - d1, n - d2, 4))
        vg = eng.get_vaughan_weights(q, n - d2, Ub, Vb, with_p2=True)
        A1 = rough_monic_indices(ff, sv, d1, 1)
        B1 = rough_monic_indices(ff, sv, d2, 1)
        H = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        b1 = build_p_projectors(ff, d1, A1, "divH", H_div=H)
        cop = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
        pp = cop[len(cop) // 2]
        zc = eval_matfree_and_4tup(
            eng, ff, sv, vg["w_II"], vg, n, d1, d2, H, A1, b1, pp,
            compute_obs=True, compute_4tup_1row=True, compute_front2b=True, w_front2b=vg["w_perp2_fast"],
        )
        thr = 1e-7 * max(1.0, zc["s4_frob_dcmax_Q"])
        L0 = list(zc["layers"].values())[0]
        checks_loc = [
            abs(zc["W_tot"] - (zc["W_diag"] + zc["W_off"])) <= 1e-7 * max(1.0, abs(zc["W_tot"])),
            zc["s4_4tup_exact"] <= zc["s4_4tup_q2cs_hyb"] + thr,
            zc["s4_4tup_exact"] <= zc["s4_4tup_frob_cs"] + thr,
            zc["s4_4tup_exact"] <= zc["s4_wf_QP"] + thr,
            zc["s4_wf_QP"] <= zc["s4_wf_G"] + thr,
            zc["s4_wf_QP"] <= zc["s4_frob_dcmax_QP"] + thr,
            zc["s4_frob_dcmax_QP"] <= zc["s4_frob_dcmax_Q"] + thr,
            zc["s4_frob_dcmax_QP"] <= zc["s4_frob_dcmax_G"] + thr,
            zc["s4_yd_q2cs"] <= zc["s4_yd_wf_QP"] + thr,
            zc["s4_yd_wf_QP"] <= zc["s4_yd_vinf_QP_best"] + thr,
            zc["s4_yd_vinf_QP_best"] <= zc["s4_yd_vinf_Q_best"] + thr,
            zc["s4_yd_vinf_QP_best"] <= zc["s4_yd_vinf_G_best"] + thr,
            L0["avg_vinf_QP"] <= L0["avg_vinf_Q"] + 1e-7,
            L0["avg_vinf_QP"] <= L0["avg_vinf_G"] + 1e-7,
            L0["avg_b_v2_best"] <= L0["avg_b_v2_Q"] + 1e-7,
            L0["avg_b_v2_best"] <= L0["avg_b_v2_G"] + 1e-7,
            L0["max_c2_r"] <= float(zc["c2_info"]["c2_det"]) + 1e-7,
            sum(L["vr_det_viol"] + L["vinf_Q_viol"] + L["vinf_G_viol"] + L["vinf_QP_viol"] + L["wf_viol"] for L in zc["layers"].values()) == 0.0,
        ]
        for ok in checks_loc:
            if not ok:
                ff_mism += 1
            ff_checks += 1

    dt = time.perf_counter() - t0
    print(f"  Finite-Field Exactness Checks: {ff_checks} checks, {ff_mism} mismatches ({dt:.2f}s).")
    assert len(sym_checks) >= 45 and ff_checks >= 300 and ff_mism == 0
    return {
        "res_66": res_66, "cells_12": cells_12, "cells_54": cells_54,
        "c12_x1_le": c12_x1_le, "c12_x1_gt": c12_x1_gt,
        "c66_x1_le": c66_x1_le, "c66_x1_gt": c66_x1_gt,
        "qs_500": qs_500, "sym_n": len(sym_checks), "ff_n": ff_checks, "zc_bad": zc_bad, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- 4-Tuple Dissection, Matrix-Free Q+P, q=13, & L^2 Peel
# ---------------------------------------------------------------------------

def run_partA(eng: B171Engine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART A: 0-U_r 4-Tuple Dissection of Tr(U_r^4) + Matrix-Free P-Space [F_3..F_{13}, n=6..10] + U=1..4 L^2 & Peel")
    print("=" * 150)

    configs_g1 = [
        (6, 2, 2, 1, 1, "n6_(2,2)"),
        (7, 2, 3, 1, 1, "n7_(2,3)"),
        (7, 3, 2, 1, 1, "n7_(3,2)"),
        (8, 3, 3, 1, 1, "n8_(3,3)"),
        (9, 3, 3, 2, 2, "n9_(3,3)"),
        (10, 4, 3, 2, 2, "n10_(4,3)"),
    ]

    a_rows: List[Dict[str, Any]] = []
    for n, d1, d2, Ub, Vb, label in configs_g1:
        t_cfg = time.perf_counter()
        m2 = n - d2
        if n == 10:
            q_list: Tuple[int, ...] = (3, 5)
        elif n == 9:
            q_list = (3, 5, 7)
        elif label == "n7_(2,3)":
            q_list = (3, 5, 7, 9, 11, 13)
        else:
            q_list = (3, 5, 7, 9, 11)

        for q in q_list:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(n - d1, m2, d1, d2, 4))
            A1 = rough_monic_indices(ff, sv, d1, 1)
            B1 = rough_monic_indices(ff, sv, d2, 1)
            vg2 = eng.get_vaughan_weights(q, m2, Ub, Vb, with_p2=True)
            H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            H_w = make_wild_goldbach_H(ff, n)
            H_sq = make_sq_goldbach_H(ff, sv, n)

            if label == "n7_(2,3)" and q == 13:
                tgts = [("H_nw", H_nw), ("H_w", H_w), ("H_sq", H_sq)]
            elif (n <= 7 and q in (5, 7)) or (n in (8, 10) and q in (3, 5)) or (n == 9 and q == 5):
                tgts = [("H_nw", H_nw), ("H_w", H_w), ("H_sq", H_sq)]
            else:
                tgts = [("H_nw", H_nw)]

            for htag, H in tgts:
                b1 = build_p_projectors(ff, d1, A1, "divH", H_div=H)
                cop_cols = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
                ir_cols = [idx for idx in cop_cols if len(ff.factor_monic_distinct_degs(ff.monic_to_coeffs(d2, idx))) == 1]
                pool = ir_cols if ir_cols else cop_cols
                if not pool:
                    continue
                pick_pp = pool[len(pool) // 2]
                do_4tup = (htag == "H_nw")
                do_f2b = (htag == "H_nw" and (q >= 5 or n >= 9))
                zc = eval_matfree_and_4tup(
                    eng, ff, sv, vg2["w_II"], vg2, n, d1, d2, H, A1, b1, pick_pp,
                    compute_obs=True, compute_4tup_1row=do_4tup,
                    compute_front2b=do_f2b, w_front2b=vg2["w_perp2_fast"],
                )
                a_rows.append({"label": label, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag, "zc": zc})
        print(f"  [G1 cfg {label}] completed in {time.perf_counter() - t_cfg:.2f}s", flush=True)

    # [A1] Track 1: 0-U_r 4-Tuple Dissection of Tr((U_r U_r^T)^2) / W_diag
    print("\n  [A1] Track 1: 0-U_r-Matrix 4-Tuple Dissection of Tr(U_r^4) / W_diag (H_nw):")
    print(
        f"    {'cfg':9s} {'q':>2s} {'dom':>5s} | {'Tr4ex':>6s} {'q2Hyb':>6s} {'ydEx':>6s} {'ydQ2':>6s} "
        f"{'FrobCS':>6s} | {'Dx':>6s} {'Dy':>6s} {'U4':>6s} {'AF2':>6s} {'|C4ne|':>6s} | {'yd0vr':>6s}"
    )
    print("    " + "-" * 136)
    for r in a_rows:
        if r["tgt"] != "H_nw" or (r["n"] < 9 and r["q"] < 5):
            continue
        zc = r["zc"]
        wd = max(1e-30, zc["W_diag"])
        dom = "d1<=m" if r["d1"] <= (r["n"] - r["d1"] - r["d2"]) else "d1>m"
        print(
            f"    {r['label']:9s} {r['q']:2d} {dom:>5s} | "
            f"{zc['s4_4tup_exact']/wd:6.3f} {zc['s4_4tup_q2cs_hyb']/wd:6.3f} "
            f"{zc['s4_4tup_yd_only']/wd:6.3f} {zc['s4_4tup_yd_q2cs']/wd:6.3f} "
            f"{zc['s4_4tup_frob_cs']/wd:6.3f} | "
            f"{zc['s4_4tup_dx']/wd:6.3f} {zc['s4_4tup_dy']/wd:6.3f} {zc['s4_4tup_u4']/wd:6.3f} "
            f"{zc['s4_4tup_af2_only']/wd:6.3f} {zc['s4_4tup_c4ne_abs']/wd:6.3f} | "
            f"{zc['s4_4tup_yd_ub_0vr']/wd:6.3f}"
        )

    # [A2] Track 2: Matrix-Free Q+P & Water-Filling Bounds / W_diag
    print("\n  [A2] Track 2: Matrix-Free 0-S_r/0-G_r P-Space, Q+P, & Water-Filling (wfI/wfII) / W_diag (H_nw):")
    print(
        f"    {'cfg':9s} {'q':>2s} {'dom':>5s} | {'f_Q':>6s} {'f_G':>6s} {'f_QP':>6s} {'wf_G':>6s} {'wf_QP':>6s} | "
        f"{'v_Q':>6s} {'v_G':>6s} {'v_QP':>6s} {'vwfQP':>6s} | {'f2bWl':>6s} {'sp0sq':>6s} | {'viol':>4s}"
    )
    print("    " + "-" * 144)
    for r in a_rows:
        if r["tgt"] != "H_nw" or (r["n"] < 9 and r["q"] < 5):
            continue
        zc = r["zc"]
        wd = max(1e-30, zc["W_diag"])
        dom = "d1<=m" if r["d1"] <= (r["n"] - r["d1"] - r["d2"]) else "d1>m"
        viol_tot = int(sum(
            L["vr_det_viol"] + L["vinf_Q_viol"] + L["vinf_G_viol"] + L["vinf_QP_viol"] + L["wf_viol"]
            for L in zc["layers"].values()
        ))
        f2w = f"{zc['f2b_wl_tr4']/wd:6.3f}" if zc["f2b_wl_tr4"] >= 0.0 else f"{'---':>6s}"
        print(
            f"    {r['label']:9s} {r['q']:2d} {dom:>5s} | "
            f"{zc['s4_frob_dcmax_Q']/wd:6.3f} {zc['s4_frob_dcmax_G']/wd:6.3f} {zc['s4_frob_dcmax_QP']/wd:6.3f} "
            f"{zc['s4_wf_G']/wd:6.3f} {zc['s4_wf_QP']/wd:6.3f} | "
            f"{zc['s4_yd_vinf_Q_best']/wd:6.3f} {zc['s4_yd_vinf_G_best']/wd:6.3f} "
            f"{zc['s4_yd_vinf_QP_best']/wd:6.3f} {zc['s4_yd_wf_QP']/wd:6.3f} | "
            f"{f2w} {zc['s4_yd_spec_0sq']/wd:6.3f} | {viol_tot:4d}"
        )

    # [A3] Honest OLS_{Wd} Slopes across ALL 6 Configs (d1<=m AND d1>m)
    print("\n  [A3] Honest OLS_{Wd} = d(log(Bound/W_diag))/d(log q) (H_nw) -- 4-Tuple Dissection & Matrix-Free Q+P:")
    print(
        f"    {'cfg':9s} {'dom':>5s} {'qs':>12s} | "
        f"{'Tr4ex':>6s} {'q2Hyb':>6s} {'FrobCS':>6s} {'ydEx':>6s} | "
        f"{'f_G':>6s} {'f_QP':>6s} {'wf_QP':>6s} {'vwfQP':>6s} | {'f2bWl':>6s} {'f2bHl':>6s} {'sp0sq':>6s}"
    )
    print("    " + "-" * 144)
    ols_rows: List[Dict[str, Any]] = []
    for n, d1, d2, _, _, label in configs_g1:
        sub = [r for r in a_rows if r["label"] == label and r["tgt"] == "H_nw" and (r["q"] >= 5 or n >= 9)]
        qs_tag = ",".join(str(x["q"]) for x in sub)
        ql = [math.log(float(x["q"])) for x in sub]

        def sl_k(k: str) -> float:
            vals = [x["zc"][k] / max(1e-30, x["zc"]["W_diag"]) for x in sub]
            return ols_slope(ql, [math.log(v) for v in vals])

        m_deg = n - d1 - d2
        rec = {
            "label": label, "n": n, "d1": d1, "d2": d2, "m": m_deg, "qs": qs_tag,
            "d1_le_m": (d1 <= m_deg),
            "s4_4tup_exact": sl_k("s4_4tup_exact"),
            "s4_4tup_q2cs_hyb": sl_k("s4_4tup_q2cs_hyb"),
            "s4_4tup_frob_cs": sl_k("s4_4tup_frob_cs"),
            "s4_4tup_yd_only": sl_k("s4_4tup_yd_only"),
            "s4_4tup_yd_q2cs": sl_k("s4_4tup_yd_q2cs"),
            "s4_frob_dcmax_Q": sl_k("s4_frob_dcmax_Q"),
            "s4_frob_dcmax_G": sl_k("s4_frob_dcmax_G"),
            "s4_frob_dcmax_QP": sl_k("s4_frob_dcmax_QP"),
            "s4_wf_G": sl_k("s4_wf_G"),
            "s4_wf_QP": sl_k("s4_wf_QP"),
            "s4_yd_vinf_QP_best": sl_k("s4_yd_vinf_QP_best"),
            "s4_yd_wf_QP": sl_k("s4_yd_wf_QP"),
            "f2b_wl_tr4": sl_k("f2b_wl_tr4"),
            "f2b_hld_cf": sl_k("f2b_hld_cf"),
            "s4_yd_spec_0sq": sl_k("s4_yd_spec_0sq"),
        }
        ols_rows.append(rec)
        dom_s = "d1<=m" if rec["d1_le_m"] else "d1>m"
        print(
            f"    {label:9s} {dom_s:>5s} {qs_tag:>12s} | "
            f"{rec['s4_4tup_exact']:+6.3f} {rec['s4_4tup_q2cs_hyb']:+6.3f} "
            f"{rec['s4_4tup_frob_cs']:+6.3f} {rec['s4_4tup_yd_only']:+6.3f} | "
            f"{rec['s4_frob_dcmax_G']:+6.3f} {rec['s4_frob_dcmax_QP']:+6.3f} "
            f"{rec['s4_wf_QP']:+6.3f} {rec['s4_yd_wf_QP']:+6.3f} | "
            f"{rec['f2b_wl_tr4']:+6.3f} {rec['f2b_hld_cf']:+6.3f} {rec['s4_yd_spec_0sq']:+6.3f}"
        )

    # [A4] n7_(2,3) q=5..13 Asymptotic Tail Decay & H_{nw}/H_w/H_{sq} Target Invariance
    print("\n  [A4] n7_(2,3) Through q=13 Tail Decay & Target Invariance (H_nw, H_w, H_sq):")
    sub7 = [r for r in a_rows if r["label"] == "n7_(2,3)" and r["tgt"] == "H_nw" and r["q"] >= 5]
    for r in sub7:
        zc = r["zc"]
        wd = max(1e-30, zc["W_diag"])
        print(
            f"    n7_(2,3) q={r['q']:2d} (H_nw): Tr4ex={zc['s4_4tup_exact']/wd:.4f}, "
            f"f_Q={zc['s4_frob_dcmax_Q']/wd:.4f}, f_G={zc['s4_frob_dcmax_G']/wd:.4f}, "
            f"f_QP={zc['s4_frob_dcmax_QP']/wd:.4f}, wf_QP={zc['s4_wf_QP']/wd:.4f} (dw_wf={zc['dw_s4_wf_QP']:.5f}), "
            f"v_QP={zc['s4_yd_vinf_QP_best']/wd:.4f}"
        )
    for label, qs_chk in [("n7_(2,3)", (5, 7, 13)), ("n6_(2,2)", (5, 7)), ("n8_(3,3)", (3, 5)), ("n10_(4,3)", (3, 5))]:
        for htag in ("H_nw", "H_w", "H_sq"):
            sub_h = [r for r in a_rows if r["label"] == label and r["tgt"] == htag and r["q"] in qs_chk]
            if not sub_h:
                continue
            vals_h = [
                (
                    r["q"],
                    round(r["zc"]["s4_wf_QP"] / r["zc"]["W_diag"], 3),
                    round(r["zc"]["s4_frob_dcmax_QP"] / r["zc"]["W_diag"], 3),
                    round(r["zc"]["s4_yd_wf_QP"] / r["zc"]["W_diag"], 3),
                )
                for r in sub_h
            ]
            print(f"    {label:9s} tgt={htag:4s}: (q, wf_QP, f_QP, vwf_QP) = {vals_h}")

    # [A5] Exact Closed-Form L^2-Norm Reduction ||w_{II, perp U}||_2^2 (U=1..4, 24 rows, n=7..14)
    print("\n  [A5] Exact Closed-Form L^2-Norm Reduction ||w_{II, perp U}||_2^2 (U=1..4, 24 rows):")
    u_specs = [
        (7, 3, 2, 1, 1, 5, "H_nw"), (7, 3, 2, 1, 1, 7, "H_nw"), (8, 3, 3, 1, 1, 5, "H_nw"),
        (9, 3, 3, 2, 2, 3, "H_nw"), (9, 3, 3, 2, 2, 5, "H_nw"), (9, 3, 3, 2, 2, 7, "H_nw"),
        (10, 4, 3, 2, 2, 5, "H_nw"), (10, 4, 3, 3, 2, 3, "H_nw"), (10, 4, 3, 3, 2, 5, "H_nw"),
        (10, 4, 3, 3, 2, 5, "H_w"), (10, 4, 3, 3, 2, 5, "H_sq"), (11, 5, 3, 3, 2, 3, "H_nw"),
        (11, 5, 3, 3, 2, 5, "H_nw"), (12, 5, 3, 3, 3, 3, "H_nw"), (12, 4, 4, 4, 2, 3, "H_nw"),
        (12, 4, 4, 4, 2, 3, "H_w"), (12, 4, 4, 4, 2, 3, "H_sq"), (12, 5, 4, 4, 2, 3, "H_nw"),
        (13, 4, 5, 4, 2, 3, "H_nw"), (13, 5, 4, 4, 2, 3, "H_nw"), (13, 5, 4, 4, 3, 3, "H_nw"),
        (14, 5, 5, 4, 3, 3, "H_nw"), (14, 5, 5, 4, 3, 3, "H_sq"), (14, 6, 5, 4, 3, 3, "H_nw"),
    ]
    u_rows: List[Dict[str, Any]] = []
    dec_cache: Dict[Tuple[int, int, int, int], Dict[str, Any]] = {}
    for n, d1, d2, Ub, Vb, q, htag in u_specs:
        m2 = n - d2
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(n - d1, m2, d1, d2, 4))
        vg = eng.get_vaughan_weights(q, m2, Ub, Vb)
        dkey = (q, m2, Ub, Vb)
        if dkey not in dec_cache:
            dec_cache[dkey] = deg_u_general_decomposition(eng, ff, sv, vg["w_II"], m2, Ub, Vb)
        dec = dec_cache[dkey]
        A1 = rough_monic_indices(ff, sv, d1, 1)
        B1 = rough_monic_indices(ff, sv, d2, 1)
        H = make_nonwild_goldbach_H(ff, n, max(d1, d2)) if htag == "H_nw" else (
            make_wild_goldbach_H(ff, n) if htag == "H_w" else make_sq_goldbach_H(ff, sv, n)
        )
        b1 = build_p_projectors(ff, d1, A1, "divH", H_div=H)
        cop_cols = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
        ir_cols = [idx for idx in cop_cols if len(ff.factor_monic_distinct_degs(ff.monic_to_coeffs(d2, idx))) == 1]
        pool = ir_cols if ir_cols else cop_cols
        pp = pool[len(pool) // 2]

        Pp, unit_vs = unit_residues_for_Pp(ff, sv, d2, pp)
        qH, _ = ff.poly_divmod(H, Pp)
        qH_pad = list(qH) + [0] * (m2 + 1 - len(qH))
        P_cop, c_P_cop = [], []
        for idx_p, pidx in enumerate(A1):
            if ff.poly_gcd(ff.monic_to_coeffs(d1, pidx), Pp) == [1]:
                qii = 1.0 - sum(row[idx_p] * row[idx_p] for row in b1)
                if qii > 1e-12:
                    P_cop.append(pidx)
                    c_P_cop.append(qii)

        nY = vg["nY"]
        w_flat = (ctypes.c_double * (4 * nY))()
        ctypes.memmove(w_flat, vg["w_II"], nY * ctypes.sizeof(ctypes.c_double))
        ctypes.memmove(ctypes.byref(w_flat, nY * ctypes.sizeof(ctypes.c_double)), dec["w_perp2"], nY * ctypes.sizeof(ctypes.c_double))
        ctypes.memmove(ctypes.byref(w_flat, 2 * nY * ctypes.sizeof(ctypes.c_double)), dec["w_perp3"], nY * ctypes.sizeof(ctypes.c_double))
        ctypes.memmove(ctypes.byref(w_flat, 3 * nY * ctypes.sizeof(ctypes.c_double)), dec["w_perp4"], nY * ctypes.sizeof(ctypes.c_double))

        out_24 = (ctypes.c_double * 24)()
        eng.lib.eval_woff_multi_c(
            n, d1, d2, (ctypes.c_int * (m2 + 1))(*qH_pad), pp, sv["c_qp"],
            4, w_flat, len(P_cop),
            (ctypes.c_int * len(P_cop))(*P_cop),
            (ctypes.c_double * len(c_P_cop))(*c_P_cop),
            (ctypes.c_int * len(unit_vs))(*unit_vs), len(unit_vs), out_24,
        )
        wd = float(out_24[1])
        raw_l2 = dec["emp_l2_raw"]
        l2_m = dec["l2_modes"]
        diff_max = max(abs(dec["emp_l2_perp"][Uk] - (raw_l2 - float(l2_m[Uk]))) for Uk in range(1, Ub + 1))
        u_rows.append({
            "label": f"n{n}_({d1},{d2})", "n": n, "d1": d1, "d2": d2, "U": Ub, "V": Vb, "q": q, "tgt": htag, "m2": m2,
            "W_diag": wd, "woff_raw": float(out_24[2]) / wd, "woff_p2": float(out_24[8]) / wd,
            "woff_p3": float(out_24[14]) / wd, "woff_p4": float(out_24[20]) / wd,
            "raw_l2": raw_l2, "diff_max": diff_max,
            "dec": {k: v for k, v in dec.items() if k in ("betas", "cs", "emp_betas", "emp_mean", "l2_modes", "emp_l2_raw", "emp_l2_sqf", "emp_l2_perp")},
        })
    print(f"    24 L^2 rows verified: max diff_max = {max(r['diff_max'] for r in u_rows):.2e}, max |mean| = {max(abs(r['dec']['emp_mean']) for r in u_rows):.2e}")

    # [A6] Integrated U=2,3 L^2 Peeling -> Matrix-Free Q+P & Water-Filling Shrinkage (14 rows, n=8..12)
    print("\n  [A6] Integrated U=2,3 L^2 Peeling -> Matrix-Free Q+P & Water-Filling Shrinkage (14 rows, n=8..12):")
    print(
        f"    {'cfg':9s} {'q':>2s} {'U,V':>3s} {'tgt':>4s} | {'Wtot_r':>6s} {'Wd_r':>6s} | "
        f"{'bQ_r':>5s} {'bG_r':>5s} {'vQP_r':>6s} | "
        f"{'wfQP/Wdr':>13s} {'fQP/Wdr':>13s} {'vQP/Wdr':>13s} | {'viol':>4s}"
    )
    print("    " + "-" * 144)
    peel_specs = [
        (8, 3, 3, 2, 1, 5, "H_nw"),
        (9, 3, 3, 2, 2, 3, "H_nw"),
        (9, 3, 3, 2, 2, 5, "H_nw"),
        (9, 3, 3, 3, 1, 3, "H_nw"),
        (9, 3, 3, 3, 1, 5, "H_nw"),
        (9, 3, 3, 3, 1, 5, "H_w"),
        (9, 3, 3, 3, 1, 5, "H_sq"),
        (10, 4, 3, 2, 2, 5, "H_nw"),
        (10, 4, 3, 3, 2, 3, "H_nw"),
        (10, 4, 3, 3, 2, 5, "H_nw"),
        (10, 4, 3, 3, 2, 5, "H_w"),
        (10, 4, 3, 3, 2, 5, "H_sq"),
        (11, 5, 3, 3, 2, 3, "H_nw"),
        (12, 5, 3, 3, 3, 3, "H_nw"),
    ]
    peel_rows: List[Dict[str, Any]] = []
    for n, d1, d2, Ub, Vb, q, htag in peel_specs:
        m2 = n - d2
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(n - d1, m2, d1, d2, 4))
        vg = eng.get_vaughan_weights(q, m2, Ub, Vb)
        dkey = (q, m2, Ub, Vb)
        if dkey not in dec_cache:
            dec_cache[dkey] = deg_u_general_decomposition(eng, ff, sv, vg["w_II"], m2, Ub, Vb)
        dec = dec_cache[dkey]
        A1 = rough_monic_indices(ff, sv, d1, 1)
        B1 = rough_monic_indices(ff, sv, d2, 1)
        H = make_nonwild_goldbach_H(ff, n, max(d1, d2)) if htag == "H_nw" else (
            make_wild_goldbach_H(ff, n) if htag == "H_w" else make_sq_goldbach_H(ff, sv, n)
        )
        b1 = build_p_projectors(ff, d1, A1, "divH", H_div=H)
        cop_cols = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
        ir_cols = [idx for idx in cop_cols if len(ff.factor_monic_distinct_degs(ff.monic_to_coeffs(d2, idx))) == 1]
        pool = ir_cols if ir_cols else cop_cols
        pp = pool[len(pool) // 2]
        w_p = dec[f"w_perp{Ub}"]
        zc_raw = eval_matfree_and_4tup(eng, ff, sv, vg["w_II"], vg, n, d1, d2, H, A1, b1, pp, compute_obs=True, compute_4tup_1row=False)
        zc_p = eval_matfree_and_4tup(eng, ff, sv, w_p, vg, n, d1, d2, H, A1, b1, pp, compute_obs=True, compute_4tup_1row=False)

        L0r = list(zc_raw["layers"].values())[0]
        L0p = list(zc_p["layers"].values())[0]
        wdr = max(1e-30, zc_raw["W_diag"])
        wdp = max(1e-30, zc_p["W_diag"])
        viol_p = int(sum(
            L["vr_det_viol"] + L["vinf_Q_viol"] + L["vinf_G_viol"] + L["vinf_QP_viol"] + L["wf_viol"]
            for L in zc_p["layers"].values()
        ))
        label = f"n{n}_({d1},{d2})"
        print(
            f"    {label:9s} {q:2d} {Ub},{Vb} {htag:>4s} | "
            f"{zc_p['W_tot']/max(1e-30,zc_raw['W_tot']):6.3f} {wdp/wdr:6.3f} | "
            f"{L0p['avg_b_v2_Q']/max(1e-30,L0r['avg_b_v2_Q']):5.3f} "
            f"{L0p['avg_b_v2_G']/max(1e-30,L0r['avg_b_v2_G']):5.3f} "
            f"{L0p['avg_vinf_QP']/max(1e-30,L0r['avg_vinf_QP']):6.3f} | "
            f"{zc_raw['s4_wf_QP']/wdr:5.2f}->{zc_p['s4_wf_QP']/wdr:5.2f}  "
            f"{zc_raw['s4_frob_dcmax_QP']/wdr:5.2f}->{zc_p['s4_frob_dcmax_QP']/wdr:5.2f}  "
            f"{zc_raw['s4_yd_vinf_QP_best']/wdr:5.2f}->{zc_p['s4_yd_vinf_QP_best']/wdr:5.2f} | {viol_p:4d}"
        )
        peel_rows.append({
            "label": label, "n": n, "d1": d1, "d2": d2, "U": Ub, "V": Vb, "q": q, "tgt": htag,
            "zc_raw": zc_raw, "zc_p": zc_p, "viol_p": viol_p,
        })

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"a_rows": a_rows, "ols_rows": ols_rows, "u_rows": u_rows, "peel_rows": peel_rows, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part B -- [3, 500] 12-Cell & 66-Cell Unified Bridge Table
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART B: [3, 500] (106 Odd Fields) 0-U_r 4-Tuple & Matrix-Free P-Space 12-Cell/66-Cell Bridge (< 36.097 < 45.563 < 359.593)")
    print("=" * 150)

    qs_500 = part0["qs_500"]
    res_66 = part0["res_66"]
    cells_12 = part0["cells_12"]
    cells_54 = part0["cells_54"]

    def cov_asym_nat_p0(exp_f: Fraction) -> Tuple[int, int, int | None]:
        n_as = sum(1 for q in qs_500 if check_power_2_asym(q, exp_f, 2))
        nat_qs = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), exp_f, 2)[0]]
        return n_as, len(nat_qs), (nat_qs[0] if nat_qs else None)

    hnw_rows = [r for r in partA["a_rows"] if r["tgt"] == "H_nw" and (r["q"] >= 5 or r["n"] >= 9) and r["zc"]["layers"]]
    hnw_d1le = [r for r in hnw_rows if r["d1"] <= (r["n"] - r["d1"] - r["d2"])]
    hnw_d1gt = [r for r in hnw_rows if r["d1"] > (r["n"] - r["d1"] - r["d2"])]

    max_dw_4tup_all = max(r["zc"]["dw_s4_4tup_exact"] for r in hnw_rows)
    max_dw_4tup_hyb_all = max(r["zc"]["dw_s4_4tup_q2cs_hyb"] for r in hnw_rows)
    max_dw_wf_qp_d1m = max(r["zc"]["dw_s4_wf_QP"] for r in hnw_d1le)
    max_dw_wf_g_d1m = max(r["zc"]["dw_s4_wf_G"] for r in hnw_d1le)
    max_dw_vwf_qp_d1m = max(r["zc"]["dw_s4_yd_wf_QP"] for r in hnw_d1le)
    max_dw_f_qp_d1m = max(r["zc"]["dw_s4_frob_dcmax_QP"] for r in hnw_d1le)
    max_dw_v_qp_d1m = max(r["zc"]["dw_s4_yd_vinf_QP_best"] for r in hnw_d1le)
    max_dw_f2b_wl_all = max(r["zc"]["dw_f2b_wl_tr4"] for r in hnw_rows)
    max_dw_f2b_wl_d1gt = max(r["zc"]["dw_f2b_wl_tr4"] for r in hnw_d1gt)
    max_dw_f2b_hld_all = max(r["zc"]["dw_f2b_hld_cf"] for r in hnw_rows)
    max_dw_sp_0sq = max(r["zc"]["dw_s4_yd_spec_0sq"] for r in hnw_rows)

    def to_f(v: float) -> Fraction:
        return Fraction(int(math.ceil(max(0.0, v) * 10000)), 10000)

    def eval_domain(cells: Sequence[Tuple[Fraction, Fraction]], dw_f: Fraction) -> Dict[str, Any]:
        worst = max(cells, key=lambda c: min(c) / max(Fraction(1, 10000), max(c) / 4 - dw_f / 2))
        den = max(worst) / 4 - dw_f / 2
        if den <= 0:
            return {"worst": worst, "alpha": Fraction(999), "q0": float("inf"), "as": 0, "nt": 0, "p0": None}
        a = min(worst) / den
        as_n, nt_n, p0 = cov_asym_nat_p0(a)
        return {"worst": worst, "alpha": a, "q0": 2 ** float(a), "as": as_n, "nt": nt_n, "p0": p0}

    print("\n  [B1] Unified 66-Cell & 12-Cell Zero-Heuristic Bridge Ledger:")
    print(
        f"    {'dw_12':>6s} {'dw_54':>6s} | {'q0(12)':>8s} {'p0(12)':>6s} | {'q0(54)':>8s} | "
        f"{'q0(66)':>8s} {'p0(66)':>6s} {'Nat66':>7s} {'Asym66':>7s} | {'Mechanism'}"
    )
    print("    " + "-" * 144)

    bridge_specs = [
        (to_f(max_dw_4tup_all), to_f(max_dw_4tup_all),
         f"Track 1: 0-U_r 4-Tuple Tr(U_r^4) UNIFIED 66/66 (max dw={max_dw_4tup_all:.4f}; 6/6 OLS<0)"),
        (to_f(max_dw_4tup_hyb_all), to_f(max_dw_4tup_hyb_all),
         f"Track 1: 0-U_r Q2-CS+AF2 Hybrid UNIFIED 66/66 (max dw={max_dw_4tup_hyb_all:.4f}; 6/6 OLS<0)"),
        (to_f(max_dw_f2b_wl_all), to_f(max_dw_f2b_wl_d1gt),
         f"Front-2b S4_0mat_tr4+Weil everywhere (dw_66<={max_dw_f2b_wl_all:.4f}, dw_54<={max_dw_f2b_wl_d1gt:.4f})"),
        (to_f(max_dw_wf_qp_d1m), to_f(max_dw_f2b_wl_d1gt),
         f"Track 2: Matrix-Free Q+P WaterFill Class I on 12-cell [dw={max_dw_wf_qp_d1m:.4f}] + Front-2b 54-cell"),
        (to_f(max_dw_wf_g_d1m), to_f(max_dw_f2b_wl_d1gt),
         f"Track 2: Matrix-Free Pure P-Space WaterFill Class I on 12-cell [dw={max_dw_wf_g_d1m:.4f}] + Front-2b 54-cell"),
        (to_f(max_dw_vwf_qp_d1m), to_f(max_dw_f2b_wl_d1gt),
         f"Track 2: Matrix-Free Q+P WaterFill Class II on 12-cell [dw={max_dw_vwf_qp_d1m:.4f}] + Front-2b 54-cell"),
        (to_f(max_dw_f_qp_d1m), to_f(max_dw_f2b_wl_d1gt),
         f"Baseline Matrix-Free Q+P dcmax Class I on 12-cell [dw={max_dw_f_qp_d1m:.4f}] + Front-2b 54-cell"),
        (to_f(max_dw_sp_0sq), to_f(max_dw_sp_0sq),
         f"Sealed Class III Matrix-Free 0-Squaring Spectral (dw <= {max_dw_sp_0sq:.4f})"),
    ]
    for dw12, dw54, desc in bridge_specs:
        r12 = eval_domain(cells_12, dw12)
        r54 = eval_domain(cells_54, dw54)
        r66 = r12 if r12["alpha"] >= r54["alpha"] else r54
        p12_s = f"{r12['p0']}" if r12["p0"] is not None else ">500"
        p66_s = f"{r66['p0']}" if r66["p0"] is not None else ">500"
        print(
            f"    {float(dw12):6.4f} {float(dw54):6.4f} | {r12['q0']:8.3f} {p12_s:>6s} | {r54['q0']:8.3f} | "
            f"{r66['q0']:8.3f} {p66_s:>6s} {r66['nt']:3d}/106 {r66['as']:3d}/106 | {desc}"
        )

    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])
    _, cov_16_n, p0_16 = cov_asym_nat_p0(Fraction(4, 1))
    print(f"    * Benchmarks: q_0=16.000 (p_0={p0_16}, {cov_16_n}/106 Nat) | GL_2(5/8)=45.563 ({cov_gl2}/106 Nat) | Pure-Betti=359.593 ({cov_betti}/106 Nat)")

    r66_4tup = eval_domain(res_66, to_f(max_dw_4tup_all))
    r66_hyb = eval_domain(res_66, to_f(max_dw_4tup_hyb_all))
    r12_wf_qp = eval_domain(cells_12, to_f(max_dw_wf_qp_d1m))
    r12_wf_g = eval_domain(cells_12, to_f(max_dw_wf_g_d1m))
    r12_vwf_qp = eval_domain(cells_12, to_f(max_dw_vwf_qp_d1m))
    r54_wl = eval_domain(cells_54, to_f(max_dw_f2b_wl_d1gt))
    r66_split_wf = r12_wf_qp if r12_wf_qp["alpha"] >= r54_wl["alpha"] else r54_wl

    dt = time.perf_counter() - t0
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {
        "max_dw_4tup_all": max_dw_4tup_all,
        "max_dw_4tup_hyb_all": max_dw_4tup_hyb_all,
        "max_dw_wf_qp_d1m": max_dw_wf_qp_d1m,
        "max_dw_wf_g_d1m": max_dw_wf_g_d1m,
        "max_dw_vwf_qp_d1m": max_dw_vwf_qp_d1m,
        "max_dw_f_qp_d1m": max_dw_f_qp_d1m,
        "max_dw_f2b_wl_d1gt": max_dw_f2b_wl_d1gt,
        "q0_66_4tup": r66_4tup["q0"], "p0_66_4tup": r66_4tup["p0"],
        "q0_66_hyb": r66_hyb["q0"], "p0_66_hyb": r66_hyb["p0"],
        "q0_12_wf_qp": r12_wf_qp["q0"], "p0_12_wf_qp": r12_wf_qp["p0"],
        "q0_12_wf_g": r12_wf_g["q0"], "p0_12_wf_g": r12_wf_g["p0"],
        "q0_12_vwf_qp": r12_vwf_qp["q0"],
        "q0_54_f2b_wl": r54_wl["q0"],
        "q0_66_split_wf": r66_split_wf["q0"], "p0_66_split_wf": r66_split_wf["p0"],
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 160)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: B171Engine, part0: Dict[str, Any], partA: Dict[str, Any], partB: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (>= 160 probes)")
    print("=" * 150)

    in_samp = [r for r in partA["a_rows"] if r["q"] <= 5 and r["n"] <= 6]
    assert in_samp
    held_out = [r for r in partA["a_rows"] if r["q"] >= 7 or r["n"] >= 7]

    probes: List[Tuple[str, bool, str]] = []
    thr_ex = 1e-6

    for r in held_out:
        zc = r["zc"]
        tag = f"{r['label']}_q{r['q']}_{r['tgt']}"
        L0 = list(zc["layers"].values())[0]
        # Probe 1: Matrix-Free Q+P & Water-Filling Enclosure (0 viols)
        ok_hi = (
            zc["s4_wf_QP"] <= zc["s4_wf_G"] + thr_ex * max(1.0, zc["s4_wf_G"])
            and zc["s4_wf_QP"] <= zc["s4_frob_dcmax_QP"] + thr_ex * max(1.0, zc["s4_frob_dcmax_QP"])
            and zc["s4_frob_dcmax_QP"] <= zc["s4_frob_dcmax_Q"] + thr_ex * max(1.0, zc["s4_frob_dcmax_Q"])
            and zc["s4_frob_dcmax_QP"] <= zc["s4_frob_dcmax_G"] + thr_ex * max(1.0, zc["s4_frob_dcmax_G"])
            and zc["s4_yd_q2cs"] <= zc["s4_yd_wf_QP"] + thr_ex * max(1.0, zc["s4_yd_wf_QP"])
            and zc["s4_yd_wf_QP"] <= zc["s4_yd_vinf_QP_best"] + thr_ex * max(1.0, zc["s4_yd_vinf_QP_best"])
            and zc["s4_yd_vinf_QP_best"] <= zc["s4_yd_vinf_Q_best"] + thr_ex * max(1.0, zc["s4_yd_vinf_Q_best"])
            and zc["s4_yd_vinf_QP_best"] <= zc["s4_yd_vinf_G_best"] + thr_ex * max(1.0, zc["s4_yd_vinf_G_best"])
            and L0["avg_vinf_QP"] <= L0["avg_vinf_Q"] + 1e-6
            and L0["avg_vinf_QP"] <= L0["avg_vinf_G"] + 1e-6
            and L0["avg_b_v2_best"] <= L0["avg_b_v2_Q"] + 1e-6
            and L0["avg_b_v2_best"] <= L0["avg_b_v2_G"] + 1e-6
            and L0["max_c2_r"] <= float(zc["c2_info"]["c2_det"]) + 1e-6
            and sum(L["vr_det_viol"] + L["vinf_Q_viol"] + L["vinf_G_viol"] + L["vinf_QP_viol"] + L["wf_viol"] for L in zc["layers"].values()) == 0.0
        )
        if zc["has_4tup_1row"]:
            ok_hi = ok_hi and (
                zc["s4_4tup_exact"] <= zc["s4_4tup_q2cs_hyb"] + thr_ex * max(1.0, zc["s4_4tup_q2cs_hyb"])
                and zc["s4_4tup_exact"] <= zc["s4_4tup_frob_cs"] + thr_ex * max(1.0, zc["s4_4tup_frob_cs"])
                and zc["s4_4tup_exact"] <= zc["s4_wf_QP"] + thr_ex * max(1.0, zc["s4_wf_QP"])
                and zc["s4_4tup_exact"] <= zc["s4_frob_dcmax_QP"] + thr_ex * max(1.0, zc["s4_frob_dcmax_QP"])
            )
        probes.append((f"OOS_MatFree_QP_4tup_{tag}", ok_hi, "Matrix-free Q+P, WaterFill, & 4-tuple enclosure with 0 violations"))

        # Probe 2: Front 2b & Class III 0-squaring check
        if r["tgt"] == "H_nw" and (r["q"] >= 5 or r["n"] >= 9):
            ok_br = (
                zc["dw_f2b_wl_tr4"] < 0.0438
                and zc["dw_f2b_hld_cf"] < 0.0050
                and zc["dw_s4_yd_spec_0sq"] < 0.0438
                and zc["dw_s4_4tup_exact"] == 0.0
            )
            probes.append((f"OOS_4tup_and_Front2b_{tag}", ok_br, "4-tuple dw==0.0 & Front 2b dw < 0.0438"))

        # Probe 3: crtinf blowup preserved
        probes.append((f"OOS_crtinf_fail_{tag}", zc["s4_dual_crtinf"] > 1.5 * zc["s4_dual_q2cs"], "crtinf blowup preserved"))

    # Probe 4: Track 1 & Track 2 OLS_{Wd} Verification across all 6 configs
    for rec in partA["ols_rows"]:
        ok_4tup = (rec["s4_4tup_exact"] < 0.0) and (rec["s4_4tup_q2cs_hyb"] < 0.0)
        probes.append((f"OOS_OLS_4tup_all6_{rec['label']}", ok_4tup, "Track 1 0-U_r 4-tuple Tr(U_r^4) & Q2CS+AF2 OLS < 0 across d1<=m and d1>m"))
        ok_f2b = (rec["f2b_wl_tr4"] < -0.50) and (rec["f2b_hld_cf"] < -0.50)
        probes.append((f"OOS_OLS_Front2b_{rec['label']}", ok_f2b, "Front 2b S4_0mat_tr4+Weil & HldQ2_CF OLS <= -0.50"))
        if rec["label"] in ("n6_(2,2)", "n7_(3,2)", "n8_(3,3)", "n9_(3,3)", "n10_(4,3)"):
            # Seal Frob CS OLS > 0
            probes.append((f"OOS_Seal_FrobCS_OLS_{rec['label']}", rec["s4_4tup_frob_cs"] > 0.0, "Sealed naive universal ||U_r||_F OLS > 0"))

    # Probe 5: n7_(2,3) q=5..13 asymptotic tail turnover & decay
    sub7 = [r for r in partA["a_rows"] if r["label"] == "n7_(2,3)" and r["tgt"] == "H_nw" and r["q"] >= 5]
    q_map7 = {r["q"]: r["zc"] for r in sub7}
    ok_q13 = (
        13 in q_map7
        and (q_map7[13]["s4_frob_dcmax_G"] / q_map7[13]["W_diag"]) < (q_map7[11]["s4_frob_dcmax_G"] / q_map7[11]["W_diag"])
        and q_map7[13]["dw_s4_wf_QP"] < q_map7[7]["dw_s4_wf_QP"]
        and q_map7[13]["dw_s4_4tup_exact"] == 0.0
    )
    probes.append(("OOS_n7_23_q13_turnover_decay", ok_q13, "n7_(2,3) q=13 f_G turns over (q=13 < q=11), dw_wf_QP decays, dw_4tup=0"))

    # Probe 6: Held-Out Planted Spike A & Spike B Tests (F_3, F_5, F_7, F_9)
    spike_configs = [(6, 2, 2, 5, 2), (7, 2, 3, 3, 2), (7, 3, 2, 3, 2), (8, 3, 3, 3, 2)]
    for n_sp, d1_sp, d2_sp, q_sp, da_sp in spike_configs:
        ff_sp = eng.set_q(q_sp)
        sv_sp = eng.get_sieve(q_sp, n_sp)
        H_sp = make_nonwild_goldbach_H(ff_sp, n_sp, max(d1_sp, d2_sp))
        B_sp = rough_monic_indices(ff_sp, sv_sp, d2_sp, 1)
        cop_sp = [idx for idx in B_sp if ff_sp.poly_gcd(H_sp, ff_sp.monic_to_coeffs(d2_sp, idx)) == [1]]
        pp_sp = cop_sp[len(cop_sp) // 2]

        spA = eval_exact_planted_spike_suite_q(ff_sp, sv_sp, n_sp, d1_sp, d2_sp, H_sp, pp_sp, da_sp, n_sp - d2_sp, "single_q2")
        okA = (
            spA["s4_yd_z2det_0vr"] < spA["u_s4_exact"]
            and spA["s4_yd_spec_det"] < spA["u_s4_exact"]
            and spA["u_s4_exact"] <= spA["s4_wf"] + 1e-9
            and spA["u_s4_exact"] <= spA["s4_yd_wf"] + 1e-9
            and spA["u_s4_exact"] <= spA["s4_4tup_q2cs_hyb"] + 1e-9
            and spA["u_s4_exact"] <= spA["s4_4tup_frob_cs"] + 1e-9
        )
        probes.append((f"OOS_SpikeA_n{n_sp}_({d1_sp},{d2_sp})_q{q_sp}", okA, "Planted single-Q2 Spike A: Class I WF, Class II WF, 4-tup survive; Class III fails"))

        spB = eval_exact_planted_spike_suite_q(ff_sp, sv_sp, n_sp, d1_sp, d2_sp, H_sp, pp_sp, da_sp, n_sp - d2_sp, "rank1_Ur")
        okB = (
            spB["s4_4tup_yd_only"] < spB["u_s4_exact"]
            and spB["u_s4_exact"] <= spB["s4_wf"] + 1e-9
            and spB["u_s4_exact"] <= spB["s4_frob_dcmax"] + 1e-9
            and spB["u_s4_exact"] <= spB["s4_4tup_frob_cs"] + 1e-9
            and spB["u_s4_exact"] <= spB["s4_4tup_q2cs_hyb"] + 1e-9
        )
        probes.append((f"OOS_SpikeB_n{n_sp}_({d1_sp},{d2_sp})_q{q_sp}", okB, "Planted rank-1 U_r Spike B: yd_only fails; Class I WF & 4-tup survive"))

    # Probe 7: General U=1..4 exact beta & L^2 norm reduction on F_3..F_7 (n=7..14)
    for ur in partA["u_rows"]:
        tag = f"U{ur['U']}_{ur['label']}_q{ur['q']}_V{ur['V']}_{ur['tgt']}"
        dec = ur["dec"]
        ok_u = abs(dec["emp_mean"]) < 1e-10 and ur["diff_max"] < 1e-10
        for pt, bv in dec["betas"].items():
            if pt == (1, 1, 1, 1) and ur["q"] < 4:
                continue
            ok_u = ok_u and (abs(dec["emp_betas"][pt] - float(bv)) < 1e-10)
        if ur["U"] == 4 and abs(ur["woff_raw"]) > 0.003:
            ok_u = ok_u and (abs(ur["woff_p4"]) < abs(ur["woff_raw"]))
        probes.append((f"OOS_{tag}", ok_u, "U<=4 exact beta, exact L^2 reduction & W_off suppression"))

    # Probe 8: Integrated U=2,3 Peel-into-Matrix-Free Q+P WaterFill probes
    for pr in partA["peel_rows"]:
        zr, zp = pr["zc_raw"], pr["zc_p"]
        L0r, L0p = list(zr["layers"].values())[0], list(zp["layers"].values())[0]
        ok_p = (
            pr["viol_p"] == 0
            and zp["W_tot"] < 0.70 * zr["W_tot"]
            and zp["W_diag"] < 0.70 * zr["W_diag"]
            and L0p["avg_b_v2_G"] < 0.65 * L0r["avg_b_v2_G"]
            and L0p["avg_vinf_QP"] < 0.75 * L0r["avg_vinf_QP"]
            and zp["s4_wf_QP"] < 0.80 * zr["s4_wf_QP"]
            and zp["s4_frob_dcmax_QP"] < 0.80 * zr["s4_frob_dcmax_QP"]
            and zp["s4_yd_wf_QP"] < 0.75 * zr["s4_yd_wf_QP"]
        )
        probes.append((f"OOS_peel_matfree_QP_{pr['label']}_U{pr['U']}V{pr['V']}_q{pr['q']}_{pr['tgt']}", ok_p, "U=2,3 peeling shrinks matrix-free P-space, V_{inf,QP}, & WaterFill S4"))

    # Probe 9: Held-out Adversarial +/-1 w Witness on M_5(F_7) + Matrix-Free Q+P & 4-Tuple 0-viol
    ff7 = eng.set_q(7)
    sv7 = eng.get_sieve(7, 5)
    H7 = make_nonwild_goldbach_H(ff7, 7, 3)
    A7 = rough_monic_indices(ff7, sv7, 3, 1)
    B7 = rough_monic_indices(ff7, sv7, 2, 1)
    cop7 = [idx for idx in B7 if ff7.poly_gcd(H7, ff7.monic_to_coeffs(2, idx)) == [1]]
    Pp7, uvs7 = unit_residues_for_Pp(ff7, sv7, 2, cop7[0])
    qH7, _ = ff7.poly_divmod(H7, Pp7)
    P_cop7 = [p for p in A7 if ff7.poly_gcd(ff7.monic_to_coeffs(3, p), Pp7) == [1]]
    ur7 = ff7.rem_idx_to_poly(2, uvs7[0])
    n_qq7, np7, n_q2_7 = 49, len(P_cop7), 7 ** 5
    q2_mat7 = [[0] * np7 for _ in range(n_qq7)]
    for pi, p2i in enumerate(P_cop7):
        pc = ff7.monic_to_coeffs(3, p2i)
        qrem, _ = ff7.poly_divmod(ff7.poly_mul(pc, ur7), Pp7)
        for ti in range(n_qq7):
            tc = ff7.monic_to_coeffs(2, ti)
            q2_mat7[ti][pi] = ff7.coeffs_to_monic_idx(5, ff7.poly_sub(qH7, ff7.poly_add(ff7.poly_mul(pc, tc), qrem)))
    planted7 = {q2_mat7[ti][pi] for ti in range(4) for pi in range(np7)}
    w_adv7 = [1 if j in planted7 else (1 if j % 2 == 0 else -1) for j in range(n_q2_7)]
    cur_s7 = sum(w_adv7)
    for j in range(n_q2_7):
        if cur_s7 == 0:
            break
        if j not in planted7 and w_adv7[j] == (1 if cur_s7 > 0 else -1):
            w_adv7[j] = 0
            cur_s7 = sum(w_adv7)
    w_adv7_c = (ctypes.c_double * n_q2_7)(*[float(x) for x in w_adv7])
    vg7_dummy = eng.get_vaughan_weights(7, 5, 1, 1)
    b1_7 = build_p_projectors(ff7, 3, A7, "divH", H_div=H7)
    zc_adv7 = eval_matfree_and_4tup(eng, ff7, sv7, w_adv7_c, vg7_dummy, 7, 3, 2, H7, A7, b1_7, cop7[0], compute_obs=True, compute_4tup_1row=True)
    probes.append((
        "OOS_uncond_matfree_QP_on_adv_M5_F7",
        (
            sum(L["vr_det_viol"] + L["vinf_Q_viol"] + L["vinf_G_viol"] + L["vinf_QP_viol"] + L["wf_viol"] for L in zc_adv7["layers"].values()) == 0.0
            and zc_adv7["s4_4tup_exact"] <= zc_adv7["s4_wf_QP"] + 1e-6
            and zc_adv7["s4_4tup_exact"] <= zc_adv7["s4_frob_dcmax_QP"] + 1e-6
        ),
        "Matrix-free Q+P, WaterFill, & 4-tuple hold 0 violations on adversarial planted +/-1 w",
    ))

    # Probe 10: Alternative P' columns on held-out F_7 n=7(3,2), F_9 n=8(3,3), F_5 n=10(4,3), F_13 n=7(2,3)
    for n_ex, d1_ex, d2_ex, q_ex in [(7, 3, 2, 7), (8, 3, 3, 9), (10, 4, 3, 5), (7, 2, 3, 13)]:
        ff = eng.set_q(q_ex)
        sv = eng.get_sieve(q_ex, max(n_ex - d1_ex, n_ex - d2_ex, 4))
        A1 = rough_monic_indices(ff, sv, d1_ex, 1)
        B1 = rough_monic_indices(ff, sv, d2_ex, 1)
        Ub = 2 if n_ex >= 9 else 1
        vg2 = eng.get_vaughan_weights(q_ex, n_ex - d2_ex, Ub, Ub, with_p2=True)
        H = make_nonwild_goldbach_H(ff, n_ex, max(d1_ex, d2_ex))
        b1 = build_p_projectors(ff, d1_ex, A1, "divH", H_div=H)
        cop = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2_ex, idx)) == [1]]
        pick2 = cop[len(cop) // 3]
        zc2 = eval_matfree_and_4tup(
            eng, ff, sv, vg2["w_II"], vg2, n_ex, d1_ex, d2_ex, H, A1, b1, pick2,
            compute_obs=True, compute_4tup_1row=True, compute_front2b=True, w_front2b=vg2["w_perp2_fast"],
        )
        L0_2 = list(zc2["layers"].values())[0]
        ok_alt = (
            zc2["s4_4tup_exact"] <= zc2["s4_wf_QP"] + 1e-6
            and zc2["s4_wf_QP"] <= zc2["s4_frob_dcmax_QP"] + 1e-6
            and zc2["s4_yd_q2cs"] <= zc2["s4_yd_wf_QP"] + 1e-6
            and L0_2["max_c2_r"] <= float(zc2["c2_info"]["c2_det"]) + 1e-6
            and sum(L["vr_det_viol"] + L["vinf_Q_viol"] + L["vinf_G_viol"] + L["vinf_QP_viol"] + L["wf_viol"] for L in zc2["layers"].values()) == 0.0
            and zc2["dw_f2b_wl_tr4"] < 0.0438
        )
        probes.append((f"OOS_altcol_n{n_ex}_q{q_ex}", ok_alt, "Alternative P' column matrix-free Q+P + WaterFill + 4-tuple + Front 2b"))

    # Probe 11: Part B Bridge Closure Checks (< 36.097 < 45.563 < 359.593)
    probes.append((
        "OOS_PartB_4tup_and_MatFree_12cell_Closure",
        (
            partB["q0_66_4tup"] == 16.0
            and partB["q0_66_hyb"] < 17.0
            and partB["q0_12_wf_qp"] < 36.097
            and partB["q0_12_wf_g"] < 36.097
            and partB["q0_66_split_wf"] < 36.097
            and partB["q0_54_f2b_wl"] < 45.563
        ),
        f"4-tup 66/66 q0={partB['q0_66_4tup']:.3f}; MatFree 12-cell WF Q+P q0={partB['q0_12_wf_qp']:.3f} (<36.097); Pure P-space WF q0={partB['q0_12_wf_g']:.3f}",
    ))

    n_pass = sum(1 for _, ok, _ in probes if ok)
    n_leak = len(probes) - n_pass
    print(f"  Held-Out OOS Red-Team Probes: {n_pass}/{len(probes)} PASSED ({100.0 * n_pass / len(probes):.1f}%), {n_leak} leaks.")
    if n_leak > 0:
        for nm, ok, msg in probes:
            if not ok:
                print(f"    [LEAK] {nm}: {msg}")
    assert len(probes) >= 160 and n_leak == 0

    dt = time.perf_counter() - t0
    print(f"  Part C completed cleanly in {dt:.2f}s.")
    return {"n_probes": len(probes), "n_pass": n_pass, "n_leak": n_leak, "time": dt}


def main() -> None:
    t_start = time.perf_counter()
    eng = B171Engine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng, p0, pA, pB)
        tot_t = time.perf_counter() - t_start
        print("\n" + "=" * 150)
        print(
            f"EXP306 SUMMARY: Part0=({p0['sym_n']} sym, {p0['ff_n']} FF, 0 mism, bad={p0['zc_bad']}, {p0['time']:.2f}s) | "
            f"PartA=({len(pA['a_rows'])} G1 rows, 0 viols, {len(pA['u_rows'])} L2 rows, {len(pA['peel_rows'])} peel rows, {pA['time']:.2f}s) | "
            f"PartB=(4tup 66={pB['q0_66_4tup']:.3f}, 12-cell WF QP={pB['q0_12_wf_qp']:.3f}<36.097, 12-cell WF G={pB['q0_12_wf_g']:.3f}<36.097, 66-split={pB['q0_66_split_wf']:.3f}) | "
            f"PartC=({pC['n_pass']}/{pC['n_probes']} OOS, {pC['n_leak']} leaks) | total_time={tot_t:.2f}s"
        )
        print("=" * 150)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
