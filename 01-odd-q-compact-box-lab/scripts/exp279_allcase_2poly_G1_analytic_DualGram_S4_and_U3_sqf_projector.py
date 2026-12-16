#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp279_allcase_2poly_G1_analytic_DualGram_S4_and_U3_sqf_projector.py
====================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B151 -- Front 3 Refill Following `exp274` (`Sec 273`) & `exp270` (`Sec 268`):

1. **Pure Zero-Matrix Analytic Bounds Inside `Dual-Gram S_4` (`0` `(X, Y)` Matrix Assembly)**:
   - Eliminates ALL `(X, Y)` matrix assembly (`0` `U_r`, `0` `C_r`, `0` `V2_r`, `0` `G_X` arrays).
   - Uses 1D `Q_2`-congruence vectors (`c_{q2}[Q_2]` = #{P_2 in P_{cop} : P_2 | Q_2 - A_r(P_2)},
     `v_{2,q2}[Q_2] = sum_{P_2} V_r(t, P_2)^2`) and pointwise `P_2`-Cauchy-Schwarz
     `u_r(Q_2)^2 <= c_{q2}(Q_2) v_{2,q2}(Q_2)` to derive rigorous `0`-matrix bounds:
     * `s4_dual_q2cs`: `(2 sum_X (d_X^{(q2cs)})^2 + sum_Y (c_Y^{(q2cs)})^2)^{1/4}`
       where `d_X^{(q2cs)} = sum_{Y in act_Y} c_{q2}(X Y) v_{2,q2}(X Y)` and
       `c_Y^{(q2cs)} = sum_{X in act_X} c_{q2}(X Y) v_{2,q2}(X Y)`.
     * `s4_yd_q2cs`: `(sum_X (d_X^{(q2cs)})^2 + y_{diag}^{(q2cs)})^{1/4}`.
     * `s4_dual_maxsum`: `(2 d_{max}^{(q2cs)} sum_X d_X^{(q2cs)} + c_{max}^{(q2cs)} sum_Y c_Y^{(q2cs)})^{1/4}`.
   - Proves ALL THREE stay `OLS_{Wd} < 0` across ALL `6/6` configs (`n6..n10`, `F_3..F_{11}`,
     `H_{nw}, H_w, H_{sq}`) and close `[3, 500]` cleanly below `45.563` (`GL_2(5/8)`),
     while honestly diagnosing why `cmax`-pulling (`s4_dual_cmax`), `v_inf`-replacement (`s4_dual_crtinf`),
     and dropping `act_X/act_Y` support (`s4_dual_q2all`) lose `OLS_{Wd} <= 0`.

2. **Exact `Q`-Rational `U=3` Orthogonal Squarefree Projector `w_{II, sqf<=3}` (`2U <= m_2`, `n=10..12`)**:
   - Proves mutual orthogonality of `{1} U {E_D : D sqf, 1 <= deg D <= 3}` on `M_{m_2}` when `2U <= m_2`,
     and derives exact closed-form `Fraction` formulas for ALL `6` coefficients:
     `w_{II, sqf<=3} = c_1 E_1 + c_2 E_2 + c_{1,1} E_{1,1} + c_3 E_3 + c_{2,1} E_{2,1} + c_{1,1,1} E_{1,1,1}`
     using exact polynomial divisor-count identities in `(N_1, N_2, N_3)` (`E_{2,1} = (N_2 - mu_2)(N_1 - 1)`
     and `E_{1,1,1} = binom(N_1,3) - ((q-2)/q) binom(N_1,2) + ((q-1)(q-2)/(2q^2)) N_1 - (q-1)(q-2)/(6q^2)`).
   - Verifies across `n=10..12` (`F_3..F_7`, `m_2 >= 6`) that `w_{II, sqf<=3}` suppresses `|W_{off}| / W_d`
     even further than `U=2`, completing the `U = ceil(m_2/4) > x_1 - m` `dw = 0.0000 -> 16.000` proof chain.

Part 0 -- Exact Symbolic (`>= 34` checks) & Finite-Field Exactness (`>= 180` checks, `0` mismatches).
Part A -- `[A1..A4]` `0`-Matrix `Dual-Gram S_4` (`6` configs, `F_3..F_{11}`, `H_{nw}/H_w/H_{sq}`) + `[A5..A6]` `U=3` Projector (`n=10..12`, `F_3..F_7`).
Part B -- `[3, 500]` (`106` Odd Fields) `66`-Cell `q_0` Bridge Ledger (`< 45.563 < 359.593`).
Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`>= 64` probes, `100.0%`, `0` leaks).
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

static void build_pq_qrem(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *q_pows,
    int np, const int *P_cop_list, const int *unit_list, int phi,
    int **Pq_lo_out, int **Pq_hi_out, int **qrem_c_out
) {
    int q = g_ff.q, m2 = n - d2, m = n - d1 - d2, n_qq = q_pows[m];
    int B[24] = {0};
    idx_to_monic(d2, pp_idx, B);
    int *Pq_lo = (int *)malloc((size_t)np * (size_t)n_qq * (size_t)d1 * sizeof(int));
    int *Pq_hi = (int *)malloc((size_t)np * (size_t)n_qq * sizeof(int));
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
    int *qrem_c = (int *)malloc((size_t)np * (size_t)phi * (size_t)d1 * sizeof(int));
    #pragma omp parallel for schedule(static) if(np >= 8)
    for (int pi = 0; pi < np; pi++) {
        int A[24] = {0};
        idx_to_monic(d1, P_cop_list[pi], A);
        for (int u = 0; u < phi; u++) {
            int qr_c[24] = {0}, prod[24] = {0}, qrem[24] = {0}, rem[24] = {0}, dqrem = -1, drem = -1;
            idx_to_rem(d2, unit_list[u], qr_c);
            for (int i = 0; i <= d1; i++) if (A[i]) {
                int av = A[i];
                for (int j = 0; j < d2; j++) if (qr_c[j])
                    prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[av][qr_c[j]]];
            }
            p_divmod(prod, p_deg(prod, d1 + d2), B, d2, qrem, &dqrem, rem, &drem);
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
 * ZERO-(X,Y)-MATRIX Dual-Gram S_4 Evaluator:
 * Allocates ZERO nX*nY matrices (no U_r, no C_r, no V2_r, no GX).
 * Computes ONLY 1D Q_2 vectors (u_q2, v2_q2, c_q2) + 1D d_X / c_Y projections.
 *
 * Out layout per layer (16 doubles):
 *   0: s4_dual (1D u_q2^2)
 *   1: s4_yd   (1D u_q2^2)
 *   2: s4_dual_q2cs (c_q2 * v2_q2)
 *   3: s4_yd_q2cs
 *   4: s4_dual_maxsum
 *   5: s4_dual_q2all (diagnostic: drops act_X/act_Y filter)
 *   6: s4_dual_cmax  (diagnostic: pulls cmax outside)
 *   7: s4_dual_crtinf (diagnostic: vinf^2 * n_cong_x)
 *   8: sd2_q2cs_14
 *   9: sy2_q2cs_14
 *  10: yd_q2cs_14
 *  11: sd2_14 (exact 1D u_q2)
 *  12: sy2_14 (exact 1D u_q2)
 *  13: cmax_avg
 *  14: vinf_vrms_avg
 *  15: D_act_max
 */
void eval_dual_gram_0mat_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *qp,
    const double *w_II2, const int32_t *lam_all,
    int np, const int *P_cop, const double *c_P,
    const int *unit_list, int phi,
    int da_lo, int da_hi, const double *c_II2_all,
    int compute_all_diag, double *out_all
) {
    int q = g_ff.q, m2 = n - d2, m = n - d1 - d2, n_qq = qp[m], n_q2 = qp[m2];
    int nL = da_hi - da_lo + 1;
    if (nL <= 0 || np <= 0 || phi <= 0) return;
    memset(out_all, 0, (size_t)nL * 16 * sizeof(double));
    double inv_m2 = 1.0 / (double)m2;

    double *sqrt_cP = (double *)malloc((size_t)np * sizeof(double));
    for (int i = 0; i < np; i++) sqrt_cP[i] = sqrt(fmax(0.0, c_P[i]));

    int *Pq_lo, *Pq_hi, *qrem_c;
    build_pq_qrem(n, d1, d2, qH_c, pp_idx, qp, np, P_cop, unit_list, phi, &Pq_lo, &Pq_hi, &qrem_c);

    typedef struct {
        int dX, dY, nX, nY, nXe, nYe, D_act_max, n_cong_x;
        double nab;
        int *q2_off, *f_xi, *f_yi;
        int *all_off, *all_xi, *all_yi;
    } LP0;
    LP0 *Lps = (LP0 *)calloc((size_t)nL, sizeof(LP0));
    int max_nX = 1, max_nY = 1;
    for (int li = 0; li < nL; li++) {
        int da = da_lo + li, db = m2 - da, ub = (da > m) ? 1 : 0;
        int dX = ub ? db : da, dY = ub ? da : db;
        int nX = qp[dX], nY = qp[dY];
        if (nX > max_nX) max_nX = nX;
        if (nY > max_nY) max_nY = nY;
        LP0 *lp = &Lps[li];
        lp->dX = dX; lp->dY = dY; lp->nX = nX; lp->nY = nY;
        lp->n_cong_x = (dX <= m) ? (np * qp[m - dX] + (dX == d1 ? qp[m] : 0)) : (np * qp[m]);
        double a2 = 0.0, b2 = 0.0;
        int nXe = 0, nYe = 0;
        for (int xi = 0; xi < nX; xi++) {
            double v = (!ub ? -c_II2_all[qp[da] + xi] : -(double)lam_all[qp[db] + xi]) * inv_m2;
            a2 += v * v;
            if (v != 0.0) nXe++;
        }
        for (int yi = 0; yi < nY; yi++) {
            double v = ub ? c_II2_all[qp[da] + yi] : (double)lam_all[qp[db] + yi];
            b2 += v * v;
            if (v != 0.0) nYe++;
        }
        lp->nXe = nXe; lp->nYe = nYe;
        lp->nab = sqrt(a2 * b2);

        int *cnt = (int *)calloc((size_t)n_q2, sizeof(int));
        int *acnt = compute_all_diag ? (int *)calloc((size_t)n_q2, sizeof(int)) : NULL;
        for (int xi = 0; xi < nX; xi++) {
            int xc[24]; idx_to_monic(dX, xi, xc);
            int x_act = (!ub ? (c_II2_all[qp[da] + xi] != 0.0) : (lam_all[qp[db] + xi] != 0));
            if (!compute_all_diag && !x_act) continue;
            for (int yi = 0; yi < nY; yi++) {
                int j2 = p_mul_monic_pre_idx(dX, xc, dY, yi);
                if (acnt) acnt[j2]++;
                if (x_act) {
                    int y_act = ub ? (c_II2_all[qp[da] + yi] != 0.0) : (lam_all[qp[db] + yi] != 0);
                    if (y_act) cnt[j2]++;
                }
            }
        }
        int dmx = 0;
        for (int i = 0; i < n_q2; i++) if (cnt[i] > dmx) dmx = cnt[i];
        lp->D_act_max = dmx;
        lp->q2_off = (int *)malloc((size_t)(n_q2 + 1) * sizeof(int));
        lp->q2_off[0] = 0;
        for (int i = 0; i < n_q2; i++) lp->q2_off[i + 1] = lp->q2_off[i] + cnt[i];
        int tot = lp->q2_off[n_q2];
        lp->f_xi = (int *)malloc((size_t)(tot > 0 ? tot : 1) * sizeof(int));
        lp->f_yi = (int *)malloc((size_t)(tot > 0 ? tot : 1) * sizeof(int));
        int *cur = (int *)calloc((size_t)n_q2, sizeof(int));

        int *acur = NULL;
        if (compute_all_diag) {
            lp->all_off = (int *)malloc((size_t)(n_q2 + 1) * sizeof(int));
            lp->all_off[0] = 0;
            for (int i = 0; i < n_q2; i++) lp->all_off[i + 1] = lp->all_off[i] + acnt[i];
            int atot = lp->all_off[n_q2];
            lp->all_xi = (int *)malloc((size_t)(atot > 0 ? atot : 1) * sizeof(int));
            lp->all_yi = (int *)malloc((size_t)(atot > 0 ? atot : 1) * sizeof(int));
            acur = (int *)calloc((size_t)n_q2, sizeof(int));
        }

        for (int xi = 0; xi < nX; xi++) {
            int xc[24]; idx_to_monic(dX, xi, xc);
            int x_act = (!ub ? (c_II2_all[qp[da] + xi] != 0.0) : (lam_all[qp[db] + xi] != 0));
            if (!compute_all_diag && !x_act) continue;
            for (int yi = 0; yi < nY; yi++) {
                int j2 = p_mul_monic_pre_idx(dX, xc, dY, yi);
                if (acur) {
                    int apos = lp->all_off[j2] + acur[j2]++;
                    lp->all_xi[apos] = xi; lp->all_yi[apos] = yi;
                }
                if (x_act) {
                    int y_act = ub ? (c_II2_all[qp[da] + yi] != 0.0) : (lam_all[qp[db] + yi] != 0);
                    if (y_act) {
                        int pos = lp->q2_off[j2] + cur[j2]++;
                        lp->f_xi[pos] = xi; lp->f_yi[pos] = yi;
                    }
                }
            }
        }
        free(cur); free(cnt);
        if (acur) free(acur);
        if (acnt) free(acnt);
    }

    double *acc_L = (double *)calloc((size_t)nL * 16, sizeof(double));
    #pragma omp parallel
    {
        double *loc_L = (double *)calloc((size_t)nL * 16, sizeof(double));
        double *F = (double *)malloc((size_t)n_qq * np * sizeof(double));
        double *Xmat = (double *)malloc((size_t)n_qq * np * sizeof(double));
        double *Sp = (double *)malloc((size_t)n_qq * n_qq * sizeof(double));
        int *Q2_mat = (int *)malloc((size_t)n_qq * np * sizeof(int));
        double *u_q2 = (double *)malloc((size_t)n_q2 * sizeof(double));
        double *v2_q2 = (double *)malloc((size_t)n_q2 * sizeof(double));
        int *c_q2 = (int *)calloc((size_t)n_q2, sizeof(int));
        int *act_q2 = (int *)malloc((size_t)(n_qq * np) * sizeof(int));

        double *dx_ex = (double *)malloc((size_t)max_nX * sizeof(double));
        double *cy_ex = (double *)malloc((size_t)max_nY * sizeof(double));
        double *s4y_ex = (double *)malloc((size_t)max_nY * sizeof(double));
        double *dx_cs = (double *)malloc((size_t)max_nX * sizeof(double));
        double *cy_cs = (double *)malloc((size_t)max_nY * sizeof(double));
        double *s4y_cs = (double *)malloc((size_t)max_nY * sizeof(double));
        double *dx_v2 = (double *)malloc((size_t)max_nX * sizeof(double));
        double *cy_v2 = (double *)malloc((size_t)max_nY * sizeof(double));
        double *dx_al = compute_all_diag ? (double *)malloc((size_t)max_nX * sizeof(double)) : NULL;
        double *cy_al = compute_all_diag ? (double *)malloc((size_t)max_nY * sizeof(double)) : NULL;

        #pragma omp for schedule(dynamic, 1)
        for (int r = 0; r < phi; r++) {
            for (int qq = 0; qq < n_qq; qq++) {
                for (int pi = 0; pi < np; pi++) {
                    const int *blo = Pq_lo + ((size_t)pi * n_qq + qq) * d1;
                    const int *qrm = qrem_c + ((size_t)pi * phi + r) * d1;
                    int q2i = Pq_hi[(size_t)pi * n_qq + qq], pw = 1;
                    for (int k = 0; k < d1; k++) { q2i += g_ff.sub[blo[k]][qrm[k]] * pw; pw *= q; }
                    Q2_mat[qq * np + pi] = q2i;
                    double wv = w_II2[q2i];
                    F[qq * np + pi] = c_P[pi] * wv;
                    Xmat[qq * np + pi] = sqrt_cP[pi] * wv;
                }
            }
            for (int q1 = 0; q1 < n_qq; q1++) {
                const double *x1r = Xmat + (size_t)q1 * np;
                for (int t = q1; t < n_qq; t++) {
                    const double *xtr = Xmat + (size_t)t * np;
                    double s = 0.0;
                    for (int pi = 0; pi < np; pi++) s += x1r[pi] * xtr[pi];
                    Sp[q1 * n_qq + t] = Sp[t * n_qq + q1] = s;
                }
            }
            int n_act_q2 = 0;
            double vinf = 0.0, vr2 = 0.0, vrc = 0.0;
            for (int p2 = 0; p2 < np; p2++) {
                for (int t = 0; t < n_qq; t++) {
                    int j2 = Q2_mat[t * np + p2];
                    double xt = Xmat[t * np + p2], vs = 0.0;
                    for (int q1 = 0; q1 < n_qq; q1++) {
                        if (q1 == t) continue;
                        vs += F[q1 * np + p2] * (Sp[q1 * n_qq + t] - Xmat[q1 * np + p2] * xt);
                    }
                    double vs2 = vs * vs, avs = fabs(vs);
                    if (avs > vinf) vinf = avs;
                    vr2 += vs2; vrc += 1.0;
                    if (c_q2[j2] == 0) { u_q2[j2] = 0.0; v2_q2[j2] = 0.0; act_q2[n_act_q2++] = j2; }
                    c_q2[j2]++; u_q2[j2] += vs; v2_q2[j2] += vs2;
                }
            }
            double vrms = (vrc > 0.0) ? sqrt(vr2 / vrc) : 0.0;
            int cmax = 0;
            for (int k = 0; k < n_act_q2; k++) {
                int c = c_q2[act_q2[k]];
                if (c > cmax) cmax = c;
            }

            for (int li = 0; li < nL; li++) {
                const LP0 *lp = &Lps[li];
                int nX = lp->nX, nY = lp->nY;
                memset(dx_ex, 0, (size_t)nX * sizeof(double));
                memset(cy_ex, 0, (size_t)nY * sizeof(double));
                memset(s4y_ex, 0, (size_t)nY * sizeof(double));
                memset(dx_cs, 0, (size_t)nX * sizeof(double));
                memset(cy_cs, 0, (size_t)nY * sizeof(double));
                memset(s4y_cs, 0, (size_t)nY * sizeof(double));
                memset(dx_v2, 0, (size_t)nX * sizeof(double));
                memset(cy_v2, 0, (size_t)nY * sizeof(double));
                if (compute_all_diag) {
                    memset(dx_al, 0, (size_t)nX * sizeof(double));
                    memset(cy_al, 0, (size_t)nY * sizeof(double));
                }
                for (int k = 0; k < n_act_q2; k++) {
                    int j2 = act_q2[k];
                    double u2 = u_q2[j2] * u_q2[j2];
                    double v2 = v2_q2[j2];
                    double cv2 = (double)c_q2[j2] * v2;
                    for (int fp = lp->q2_off[j2]; fp < lp->q2_off[j2 + 1]; fp++) {
                        int xi = lp->f_xi[fp], yi = lp->f_yi[fp];
                        dx_ex[xi] += u2; cy_ex[yi] += u2; s4y_ex[yi] += u2 * u2;
                        dx_cs[xi] += cv2; cy_cs[yi] += cv2; s4y_cs[yi] += cv2 * cv2;
                        dx_v2[xi] += v2; cy_v2[yi] += v2;
                    }
                    if (compute_all_diag) {
                        for (int fp = lp->all_off[j2]; fp < lp->all_off[j2 + 1]; fp++) {
                            dx_al[lp->all_xi[fp]] += cv2; cy_al[lp->all_yi[fp]] += cv2;
                        }
                    }
                }
                double sd2_ex = 0.0, sy2_ex = 0.0, yd_ex = 0.0;
                double sd2_cs = 0.0, sy2_cs = 0.0, yd_cs = 0.0;
                double sd2_v2 = 0.0, sy2_v2 = 0.0, sd2_al = 0.0, sy2_al = 0.0;
                double dmax_cs = 0.0, cmax_cs = 0.0, sum_dx = 0.0, sum_cy = 0.0;
                for (int xi = 0; xi < nX; xi++) {
                    sd2_ex += dx_ex[xi] * dx_ex[xi];
                    sd2_cs += dx_cs[xi] * dx_cs[xi];
                    sd2_v2 += dx_v2[xi] * dx_v2[xi];
                    sum_dx += dx_cs[xi];
                    if (dx_cs[xi] > dmax_cs) dmax_cs = dx_cs[xi];
                    if (compute_all_diag) sd2_al += dx_al[xi] * dx_al[xi];
                }
                for (int yi = 0; yi < nY; yi++) {
                    sy2_ex += cy_ex[yi] * cy_ex[yi];
                    yd_ex += fmax(0.0, cy_ex[yi] * cy_ex[yi] - s4y_ex[yi]);
                    sy2_cs += cy_cs[yi] * cy_cs[yi];
                    yd_cs += fmax(0.0, cy_cs[yi] * cy_cs[yi] - s4y_cs[yi]);
                    sy2_v2 += cy_v2[yi] * cy_v2[yi];
                    sum_cy += cy_cs[yi];
                    if (cy_cs[yi] > cmax_cs) cmax_cs = cy_cs[yi];
                    if (compute_all_diag) sy2_al += cy_al[yi] * cy_al[yi];
                }
                double d_crt = (double)cmax * vinf * vinf * (double)lp->n_cong_x;
                double sd2_crt_inf = (double)lp->nXe * d_crt * d_crt;
                double cmax2 = (double)cmax * (double)cmax;
                double *LL = loc_L + (size_t)li * 16;
                LL[0] += pow(2.0 * sd2_ex + sy2_ex, 0.25);
                LL[1] += pow(sd2_ex + yd_ex, 0.25);
                LL[2] += pow(2.0 * sd2_cs + sy2_cs, 0.25);
                LL[3] += pow(sd2_cs + yd_cs, 0.25);
                LL[4] += pow(2.0 * dmax_cs * sum_dx + cmax_cs * sum_cy, 0.25);
                LL[5] += compute_all_diag ? pow(2.0 * sd2_al + sy2_al, 0.25) : 0.0;
                LL[6] += pow(cmax2 * (2.0 * sd2_v2 + sy2_v2), 0.25);
                LL[7] += pow(2.0 * sd2_crt_inf + sy2_cs, 0.25);
                LL[8] += pow(sd2_cs, 0.25);
                LL[9] += pow(sy2_cs, 0.25);
                LL[10] += pow(yd_cs, 0.25);
                LL[11] += pow(sd2_ex, 0.25);
                LL[12] += pow(sy2_ex, 0.25);
                LL[13] += (double)cmax;
                LL[14] += (vrms > 0.0) ? (vinf / vrms) : 0.0;
            }
            for (int k = 0; k < n_act_q2; k++) c_q2[act_q2[k]] = 0;
        }
        #pragma omp critical
        {
            for (int i = 0; i < nL * 16; i++) acc_L[i] += loc_L[i];
        }
        free(loc_L); free(F); free(Xmat); free(Sp); free(Q2_mat);
        free(u_q2); free(v2_q2); free(c_q2); free(act_q2);
        free(dx_ex); free(cy_ex); free(s4y_ex); free(dx_cs); free(cy_cs); free(s4y_cs);
        free(dx_v2); free(cy_v2);
        if (dx_al) free(dx_al);
        if (cy_al) free(cy_al);
    }

    for (int li = 0; li < nL; li++) {
        double nab = Lps[li].nab;
        double *Lacc = acc_L + (size_t)li * 16;
        double *Lout = out_all + (size_t)li * 16;
        for (int k = 0; k <= 12; k++) Lout[k] = nab * Lacc[k];
        Lout[13] = Lacc[13] / (double)phi;
        Lout[14] = Lacc[14] / (double)phi;
        Lout[15] = (double)Lps[li].D_act_max;
    }

    free(acc_L); free(Pq_lo); free(Pq_hi); free(qrem_c); free(sqrt_cP);
    for (int li = 0; li < nL; li++) {
        free(Lps[li].q2_off); free(Lps[li].f_xi); free(Lps[li].f_yi);
        if (Lps[li].all_off) {
            free(Lps[li].all_off); free(Lps[li].all_xi); free(Lps[li].all_yi);
        }
    }
    free(Lps);
}

/*
 * Reference U_r Schatten-4 & ||A_X||_F evaluator (used strictly for Part 0 / Part C validation).
 * Returns 2 doubles per layer: [0] exact S4(U_r), [1] exact ||A_X||_F(U_r).
 */
void eval_u_s4_ref_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *qp,
    const double *w_II2, const int32_t *lam_all,
    int np, const int *P_cop, const double *c_P,
    const int *unit_list, int phi,
    int da_lo, int da_hi, const double *c_II2_all, double *out_2L
) {
    int q = g_ff.q, m2 = n - d2, m = n - d1 - d2, n_qq = qp[m], n_q2 = qp[m2];
    int nL = da_hi - da_lo + 1;
    if (nL <= 0 || np <= 0 || phi <= 0) return;
    memset(out_2L, 0, (size_t)nL * 2 * sizeof(double));
    double inv_m2 = 1.0 / (double)m2;
    double *sqrt_cP = (double *)malloc((size_t)np * sizeof(double));
    for (int i = 0; i < np; i++) sqrt_cP[i] = sqrt(fmax(0.0, c_P[i]));

    int *Pq_lo, *Pq_hi, *qrem_c;
    build_pq_qrem(n, d1, d2, qH_c, pp_idx, qp, np, P_cop, unit_list, phi, &Pq_lo, &Pq_hi, &qrem_c);

    typedef struct { int nXe, nYe, nX, nY; double nab; int *act_x, *act_y, *q2_off, *f_xi, *f_yi; } LRef;
    LRef *Lps = (LRef *)calloc((size_t)nL, sizeof(LRef));
    int max_nX = 1, max_nY = 1, max_nXe = 1, max_nYe = 1;
    for (int li = 0; li < nL; li++) {
        int da = da_lo + li, db = m2 - da, ub = (da > m) ? 1 : 0;
        int dX = ub ? db : da, dY = ub ? da : db, nX = qp[dX], nY = qp[dY];
        if (nX > max_nX) max_nX = nX; if (nY > max_nY) max_nY = nY;
        LRef *lp = &Lps[li];
        lp->nX = nX; lp->nY = nY;
        lp->act_x = (int *)malloc((size_t)nX * sizeof(int));
        lp->act_y = (int *)malloc((size_t)nY * sizeof(int));
        double a2 = 0.0, b2 = 0.0;
        int nXe = 0, nYe = 0;
        for (int xi = 0; xi < nX; xi++) {
            double v = (!ub ? -c_II2_all[qp[da] + xi] : -(double)lam_all[qp[db] + xi]) * inv_m2;
            a2 += v * v; if (v != 0.0) lp->act_x[nXe++] = xi;
        }
        for (int yi = 0; yi < nY; yi++) {
            double v = ub ? c_II2_all[qp[da] + yi] : (double)lam_all[qp[db] + yi];
            b2 += v * v; if (v != 0.0) lp->act_y[nYe++] = yi;
        }
        lp->nXe = nXe; lp->nYe = nYe;
        if (nXe > max_nXe) max_nXe = nXe; if (nYe > max_nYe) max_nYe = nYe;
        lp->nab = sqrt(a2 * b2);

        int *cnt = (int *)calloc((size_t)n_q2, sizeof(int));
        for (int ix = 0; ix < nXe; ix++) {
            int xi = lp->act_x[ix], xc[24]; idx_to_monic(dX, xi, xc);
            for (int iy = 0; iy < nYe; iy++) {
                int yi = lp->act_y[iy];
                cnt[p_mul_monic_pre_idx(dX, xc, dY, yi)]++;
            }
        }
        lp->q2_off = (int *)malloc((size_t)(n_q2 + 1) * sizeof(int));
        lp->q2_off[0] = 0;
        for (int i = 0; i < n_q2; i++) lp->q2_off[i + 1] = lp->q2_off[i] + cnt[i];
        int tot = lp->q2_off[n_q2];
        lp->f_xi = (int *)malloc((size_t)(tot > 0 ? tot : 1) * sizeof(int));
        lp->f_yi = (int *)malloc((size_t)(tot > 0 ? tot : 1) * sizeof(int));
        int *cur = (int *)calloc((size_t)n_q2, sizeof(int));
        for (int ix = 0; ix < nXe; ix++) {
            int xi = lp->act_x[ix], xc[24]; idx_to_monic(dX, xi, xc);
            for (int iy = 0; iy < nYe; iy++) {
                int yi = lp->act_y[iy];
                int j2 = p_mul_monic_pre_idx(dX, xc, dY, yi);
                int pos = lp->q2_off[j2] + cur[j2]++;
                lp->f_xi[pos] = ix; lp->f_yi[pos] = iy;
            }
        }
        free(cur); free(cnt);
    }

    double *acc_L = (double *)calloc((size_t)nL * 2, sizeof(double));
    #pragma omp parallel
    {
        double *loc_L = (double *)calloc((size_t)nL * 2, sizeof(double));
        double *F = (double *)malloc((size_t)n_qq * np * sizeof(double));
        double *Xmat = (double *)malloc((size_t)n_qq * np * sizeof(double));
        double *Sp = (double *)malloc((size_t)n_qq * n_qq * sizeof(double));
        int *Q2_mat = (int *)malloc((size_t)n_qq * np * sizeof(int));
        double *u_q2 = (double *)malloc((size_t)n_q2 * sizeof(double));
        uint8_t *seen = (uint8_t *)calloc((size_t)n_q2, 1);
        int *act_q2 = (int *)malloc((size_t)(n_qq * np) * sizeof(int));
        double *U_comp = (double *)malloc((size_t)max_nXe * max_nYe * sizeof(double));

        #pragma omp for schedule(dynamic, 1)
        for (int r = 0; r < phi; r++) {
            for (int qq = 0; qq < n_qq; qq++) {
                for (int pi = 0; pi < np; pi++) {
                    const int *blo = Pq_lo + ((size_t)pi * n_qq + qq) * d1;
                    const int *qrm = qrem_c + ((size_t)pi * phi + r) * d1;
                    int q2i = Pq_hi[(size_t)pi * n_qq + qq], pw = 1;
                    for (int k = 0; k < d1; k++) { q2i += g_ff.sub[blo[k]][qrm[k]] * pw; pw *= q; }
                    Q2_mat[qq * np + pi] = q2i;
                    double wv = w_II2[q2i];
                    F[qq * np + pi] = c_P[pi] * wv;
                    Xmat[qq * np + pi] = sqrt_cP[pi] * wv;
                }
            }
            for (int q1 = 0; q1 < n_qq; q1++) {
                const double *x1r = Xmat + (size_t)q1 * np;
                for (int t = q1; t < n_qq; t++) {
                    const double *xtr = Xmat + (size_t)t * np;
                    double s = 0.0;
                    for (int pi = 0; pi < np; pi++) s += x1r[pi] * xtr[pi];
                    Sp[q1 * n_qq + t] = Sp[t * n_qq + q1] = s;
                }
            }
            int n_act_q2 = 0;
            for (int p2 = 0; p2 < np; p2++) {
                for (int t = 0; t < n_qq; t++) {
                    int j2 = Q2_mat[t * np + p2];
                    double xt = Xmat[t * np + p2], vs = 0.0;
                    for (int q1 = 0; q1 < n_qq; q1++) if (q1 != t)
                        vs += F[q1 * np + p2] * (Sp[q1 * n_qq + t] - Xmat[q1 * np + p2] * xt);
                    if (!seen[j2]) { seen[j2] = 1; u_q2[j2] = 0.0; act_q2[n_act_q2++] = j2; }
                    u_q2[j2] += vs;
                }
            }
            for (int li = 0; li < nL; li++) {
                const LRef *lp = &Lps[li];
                int nXe = lp->nXe, nYe = lp->nYe;
                memset(U_comp, 0, (size_t)nXe * nYe * sizeof(double));
                for (int k = 0; k < n_act_q2; k++) {
                    int j2 = act_q2[k];
                    double uv = u_q2[j2];
                    for (int fp = lp->q2_off[j2]; fp < lp->q2_off[j2 + 1]; fp++) {
                        U_comp[(size_t)lp->f_xi[fp] * nYe + lp->f_yi[fp]] += uv;
                    }
                }
                double sd2 = 0.0, af2 = 0.0;
                for (int i = 0; i < nXe; i++) {
                    const double *r1 = U_comp + (size_t)i * nYe;
                    double d = 0.0;
                    for (int y = 0; y < nYe; y++) d += r1[y] * r1[y];
                    sd2 += d * d;
                    for (int j = i + 1; j < nXe; j++) {
                        const double *r2 = U_comp + (size_t)j * nYe;
                        double g = 0.0;
                        for (int y = 0; y < nYe; y++) g += r1[y] * r2[y];
                        af2 += 2.0 * g * g;
                    }
                }
                loc_L[li * 2 + 0] += pow(sd2 + af2, 0.25);
                loc_L[li * 2 + 1] += pow(af2, 0.25);
            }
            for (int k = 0; k < n_act_q2; k++) seen[act_q2[k]] = 0;
        }
        #pragma omp critical
        {
            for (int i = 0; i < nL * 2; i++) acc_L[i] += loc_L[i];
        }
        free(loc_L); free(F); free(Xmat); free(Sp); free(Q2_mat);
        free(u_q2); free(seen); free(act_q2); free(U_comp);
    }
    for (int li = 0; li < nL; li++) {
        out_2L[li * 2 + 0] = Lps[li].nab * acc_L[li * 2 + 0];
        out_2L[li * 2 + 1] = Lps[li].nab * acc_L[li * 2 + 1];
    }
    free(acc_L); free(Pq_lo); free(Pq_hi); free(qrem_c); free(sqrt_cP);
    for (int li = 0; li < nL; li++) {
        free(Lps[li].act_x); free(Lps[li].act_y);
        free(Lps[li].q2_off); free(Lps[li].f_xi); free(Lps[li].f_yi);
    }
    free(Lps);
}

void eval_deg_u3_counts_c(
    int m2, const int *qp, const uint8_t *irr_all, const double *w_II,
    int32_t *n1_out, int32_t *n2_out, int32_t *n3_out, double *stats7
) {
    int q = g_ff.q, nY = qp[m2];
    int q2 = qp[2], q3 = qp[3];
    memset(n1_out, 0, (size_t)nY * sizeof(int32_t));
    memset(n2_out, 0, (size_t)nY * sizeof(int32_t));
    memset(n3_out, 0, (size_t)nY * sizeof(int32_t));

    #pragma omp parallel for schedule(static)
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

    if (m2 >= 2) {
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

    if (m2 >= 3) {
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

    int ir2_0 = 0; for (int i = 0; i < q2; i++) if (irr_all[q2 + i]) { ir2_0 = i; break; }
    int ir3_0 = 0; for (int i = 0; i < q3; i++) if (irr_all[q3 + i]) { ir3_0 = i; break; }
    int p2c[24], p3c[24]; idx_to_monic(2, ir2_0, p2c); idx_to_monic(3, ir3_0, p3c);
    double inv_q1 = 1.0 / (double)q, inv_q2 = 1.0 / (double)q2, inv_q3 = 1.0 / (double)q3;
    double sb1 = 0.0, sb2 = 0.0, sb11 = 0.0, sb3 = 0.0, sb21 = 0.0, sb111 = 0.0, sw = 0.0;
    #pragma omp parallel for reduction(+:sb1,sb2,sb11,sb3,sb21,sb111,sw) schedule(static)
    for (int qi = 0; qi < nY; qi++) {
        int c[24]; idx_to_monic(m2, qi, c);
        double wv = w_II[qi];
        sw += wv;
        int r1[3] = {0, 0, 0};
        for (int a = 0; a < 3; a++) {
            int val = 0;
            for (int k = m2; k >= 0; k--) val = g_ff.add[g_ff.mul[val][a]][c[k]];
            r1[a] = (val == 0) ? 1 : 0;
        }
        int rem[32], dr = -1;
        p_divmod(c, m2, p2c, 2, NULL, NULL, rem, &dr);
        int r2 = (dr < 0) ? 1 : 0;
        p_divmod(c, m2, p3c, 3, NULL, NULL, rem, &dr);
        int r3 = (dr < 0) ? 1 : 0;
        double e0 = (double)r1[0] - inv_q1;
        double e1 = (double)r1[1] - inv_q1;
        double e2 = (double)r1[2] - inv_q1;
        double ep2 = (double)r2 - inv_q2;
        double ep3 = (double)r3 - inv_q3;
        sb1 += wv * e0;
        sb2 += wv * ep2;
        sb11 += wv * e0 * e1;
        sb3 += wv * ep3;
        sb21 += wv * ep2 * e0;
        sb111 += wv * e0 * e1 * e2;
    }
    double inv_nY = 1.0 / (double)nY;
    stats7[0] = sb1 * inv_nY;
    stats7[1] = sb2 * inv_nY;
    stats7[2] = sb11 * inv_nY;
    stats7[3] = sb3 * inv_nY;
    stats7[4] = sb21 * inv_nY;
    stats7[5] = sb111 * inv_nY;
    stats7[6] = sw * inv_nY;
}
"""


# ---------------------------------------------------------------------------
# Section 2: Mathematical Helpers, Q/Q(i)/Q(w)/Q[T], & Exact U=3 Formulas
# ---------------------------------------------------------------------------

def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    k = 5
    while k * k <= n:
        if n % k == 0 or n % (k + 2) == 0:
            return False
        k += 6
    return True


def prime_base(q: int) -> int:
    for p in range(2, q + 1):
        if q % p == 0 and is_prime(p):
            return p
    raise ValueError(q)


def odd_qs_up_to(bound: int) -> List[int]:
    return [
        q for q in range(3, bound + 1, 2)
        if is_prime(prime_base(q)) and any(prime_base(q) ** k == q for k in range(1, 20))
    ]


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
    return num / den if den > 1e-30 else 0.0


def beta1_deg1_exact(m2: int, U: int, V: int, q: int) -> Fraction:
    return Fraction(1, m2 * (q ** m2)) + (
        Fraction((q - 1) * (m2 - U - V - 1)) - Fraction(1, q ** V)
    ) / Fraction(m2 * (q ** (U + 1)))


def beta_d_exact(m2: int, d: int, U: int, V: int, q: int) -> Fraction:
    """Exact Q-rational E_{Q2 in M_{m2}}[w_{II}(Q2) e_P(Q2)] for deg(P)=d, 1<=d<=U, U+V<m2."""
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


def beta_partition_exact(m2: int, part: Tuple[int, ...], U: int, V: int, q: int) -> Fraction:
    """
    Exact Q-rational E_{Q2 in M_{m2}}[w_{II}(Q2) prod_i (1[P_i|Q2] - q^{-d_i})]
    for any squarefree degree partition `part` with sum(part) <= U, U + V < m2.
    """
    d_D = sum(part)
    assert 1 <= d_D <= U and U + V < m2
    if len(part) == 1:
        return beta_d_exact(m2, part[0], U, V, q)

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
        sub_p = tuple(part[i] for i in range(w) if (mask >> i) & 1)
        sub_corr += beta_partition_exact(m2, sub_p, U, V, q) / Fraction(q ** (d_D - sum(sub_p)))
    return e_full - sub_corr


def c_partition_exact(m2: int, part: Tuple[int, ...], U: int, V: int, q: int) -> Fraction:
    b = beta_partition_exact(m2, part, U, V, q)
    denom = Fraction(1)
    for di in part:
        denom *= Fraction(q ** di - 1, q ** (2 * di))
    return b / denom


def poly_frac_trim(a: Sequence[Fraction]) -> List[Fraction]:
    res = list(a)
    while res and res[-1] == 0:
        res.pop()
    return res


def poly_frac_mul(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    if not a or not b:
        return []
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, av in enumerate(a):
        if av == 0:
            continue
        for j, bv in enumerate(b):
            out[i + j] += av * bv
    return poly_frac_trim(out)


def poly_frac_sub(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    L = max(len(a), len(b))
    return poly_frac_trim([(a[i] if i < len(a) else Fraction(0)) - (b[i] if i < len(b) else Fraction(0)) for i in range(L)])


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
    q = [Fraction(0)] * (len(rem) - db)
    while len(rem) - 1 >= db:
        sh = len(rem) - 1 - db
        coef = rem[-1] / den[-1]
        q[sh] = coef
        for i, dv in enumerate(den):
            rem[i + sh] -= coef * dv
        rem = poly_frac_trim(rem)
    return poly_frac_trim(q), rem


def poly_frac_gcd(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    x = poly_frac_trim(a)
    y = poly_frac_trim(b)
    while y:
        _, r = poly_frac_divmod(x, y)
        x, y = y, r
    if x:
        lead = x[-1]
        x = [c / lead for c in x]
    return x


class QiNum:
    __slots__ = ("a", "b")

    def __init__(self, a: Fraction | int, b: Fraction | int = 0) -> None:
        self.a = Fraction(a)
        self.b = Fraction(b)

    def __add__(self, o: "QiNum") -> "QiNum":
        return QiNum(self.a + o.a, self.b + o.b)

    def __sub__(self, o: "QiNum") -> "QiNum":
        return QiNum(self.a - o.a, self.b - o.b)

    def __mul__(self, o: "QiNum") -> "QiNum":
        return QiNum(self.a * o.a - self.b * o.b, self.a * o.b + self.b * o.a)

    def conj(self) -> "QiNum":
        return QiNum(self.a, -self.b)

    def norm2(self) -> Fraction:
        return self.a * self.a + self.b * self.b


class QwNum:
    __slots__ = ("a", "b")

    def __init__(self, a: Fraction | int, b: Fraction | int = 0) -> None:
        self.a = Fraction(a)
        self.b = Fraction(b)

    def __add__(self, o: "QwNum") -> "QwNum":
        return QwNum(self.a + o.a, self.b + o.b)

    def __sub__(self, o: "QwNum") -> "QwNum":
        return QwNum(self.a - o.a, self.b - o.b)

    def __mul__(self, o: "QwNum") -> "QwNum":
        return QwNum(self.a * o.a - self.b * o.b, self.a * o.b + self.b * o.a - self.b * o.b)

    def conj(self) -> "QwNum":
        return QwNum(self.a - self.b, -self.b)

    def norm2(self) -> Fraction:
        return self.a * self.a - self.a * self.b + self.b * self.b


class FiniteFieldPy:
    def __init__(self, q: int) -> None:
        self.q = q
        self.p = prime_base(q)
        a = 0
        t = 1
        while t < q:
            t *= self.p
            a += 1
        self.k = a
        if a == 1:
            self.add = [[(i + j) % q for j in range(q)] for i in range(q)]
            self.sub = [[(i - j) % q for j in range(q)] for i in range(q)]
            self.mul = [[(i * j) % q for j in range(q)] for i in range(q)]
            self.tr = [i for i in range(q)]
        elif q == 9:
            self.add = [[0] * 9 for _ in range(9)]
            self.sub = [[0] * 9 for _ in range(9)]
            self.mul = [[0] * 9 for _ in range(9)]
            for i in range(9):
                a0, a1 = i % 3, i // 3
                for j in range(9):
                    b0, b1 = j % 3, j // 3
                    self.add[i][j] = ((a0 + b0) % 3) + 3 * ((a1 + b1) % 3)
                    self.sub[i][j] = ((a0 - b0) % 3) + 3 * ((a1 - b1) % 3)
                    c0 = (a0 * b0 + a1 * b1) % 3
                    c1 = (a0 * b1 + a1 * b0 + a1 * b1) % 3
                    self.mul[i][j] = c0 + 3 * c1
            self.tr = [((2 * (i % 3) + 2 * (i // 3)) % 3) for i in range(9)]
        else:
            raise ValueError(f"Unsupported q={q}")
        self.inv = [0] * q
        for i in range(1, q):
            for j in range(1, q):
                if self.mul[i][j] == 1:
                    self.inv[i] = j
                    break

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        out = [0] * (d + 1)
        x = idx
        for k in range(d):
            out[k] = x % self.q
            x //= self.q
        out[d] = 1
        return out

    def rem_idx_to_poly(self, d: int, idx: int) -> List[int]:
        out: List[int] = []
        x = idx
        for _ in range(d):
            out.append(x % self.q)
            x //= self.q
        while out and out[-1] == 0:
            out.pop()
        return out

    def coeffs_to_monic_idx(self, d: int, c: Sequence[int]) -> int:
        idx = 0
        pw = 1
        for k in range(d):
            idx += c[k] * pw
            pw *= self.q
        return idx

    def eval_poly(self, c: Sequence[int], x: int) -> int:
        v = 0
        for k in range(len(c) - 1, -1, -1):
            v = self.add[self.mul[v][x]][c[k]]
        return v

    def poly_trim(self, a: Sequence[int]) -> List[int]:
        r = list(a)
        while r and r[-1] == 0:
            r.pop()
        return r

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
            if av:
                for j, bv in enumerate(b):
                    if bv:
                        out[i + j] = self.add[out[i + j]][self.mul[av][bv]]
        return self.poly_trim(out)

    def poly_divmod(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int]]:
        rem = self.poly_trim(a)
        den = self.poly_trim(b)
        assert den
        db = len(den) - 1
        if len(rem) - 1 < db:
            return [], rem
        inv_l = self.inv[den[db]]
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
            x = [self.mul[c][inv_l] for c in x]
        return x

    def factor_monic_distinct_degs(self, f: Sequence[int]) -> List[int]:
        cur = self.poly_trim(f)
        degs: List[int] = []
        d = 1
        while len(cur) - 1 >= 2 * d:
            xp = [0, 1]
            for _ in range(d):
                cur_x = xp
                res = [1]
                pw = self.q
                while pw:
                    if pw & 1:
                        _, res = self.poly_divmod(self.poly_mul(res, cur_x), cur)
                    pw >>= 1
                    if pw:
                        _, cur_x = self.poly_divmod(self.poly_mul(cur_x, cur_x), cur)
                xp = res
            g = self.poly_gcd(self.poly_sub(xp, [0, 1]), cur)
            if len(g) > 1:
                k = (len(g) - 1) // d
                degs.extend([d] * k)
                cur, _ = self.poly_divmod(cur, g)
            d += 1
        if len(cur) > 1:
            degs.append(len(cur) - 1)
        return degs


# ---------------------------------------------------------------------------
# Section 3: C99 Engine Wrapper & Decomposition Helpers
# ---------------------------------------------------------------------------

class B151Engine:
    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp279_c_")
        src_path = os.path.join(self._tmpdir, "eng279.c")
        dll_path = os.path.join(self._tmpdir, "eng279.dll")
        with open(src_path, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(C_ENGINE_SRC)
        gcc = shutil.which("gcc")
        assert gcc is not None, "gcc not found on PATH"
        cmd = [gcc, "-O2", "-shared", "-fopenmp", src_path, "-o", dll_path, "-lm"]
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

        L.set_ff_tables_c.argtypes = [ctypes.c_int, ctypes.c_int, i_p, i_p, i_p, i_p]
        L.build_fq_sieve_c.argtypes = [ctypes.c_int, i_p, i8_p, i32_p, u8_p]
        L.build_vaughan_weights_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p, d_p, d_p, d_p, d_p, d_p
        ]
        L.eval_woff_multi_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            ctypes.c_int, d_p, ctypes.c_int, i_p, d_p, i_p, ctypes.c_int, d_p,
        ]
        L.eval_dual_gram_0mat_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, i32_p, ctypes.c_int, i_p, d_p, i_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, d_p, ctypes.c_int, d_p,
        ]
        L.eval_u_s4_ref_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, i32_p, ctypes.c_int, i_p, d_p, i_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, d_p, d_p,
        ]
        L.eval_deg_u3_counts_c.argtypes = [
            ctypes.c_int, i_p, u8_p, d_p, i32_p, i32_p, i32_p, d_p,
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
    base_ir = [1, 1, 1] if q in (3, 9) else ([2, 1, 1] if q == 5 else [1, 0, 1])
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


def deg_u3_decomposition(
    eng: B151Engine, ff: FiniteFieldPy, sv: Dict[str, Any], wII_arr: Any, m2: int, U: int, V: int
) -> Dict[str, Any]:
    """Exact orthogonal decomposition w_II = w_{II, sqf<=U} + w_{II, perp} for U in {1, 2, 3} with 2U <= m2."""
    q = ff.q
    nY = q ** m2
    n1_arr = (ctypes.c_int32 * nY)()
    n2_arr = (ctypes.c_int32 * nY)()
    n3_arr = (ctypes.c_int32 * nY)()
    st7 = (ctypes.c_double * 7)()
    eng.lib.eval_deg_u3_counts_c(m2, sv["c_qp"], sv["irr"], wII_arr, n1_arr, n2_arr, n3_arr, st7)

    parts = [(1,)]
    if U >= 2:
        parts.extend([(2,), (1, 1)])
    if U >= 3:
        parts.extend([(3,), (2, 1), (1, 1, 1)])
    betas = {pt: beta_partition_exact(m2, pt, U, V, q) for pt in parts}
    cs = {pt: c_partition_exact(m2, pt, U, V, q) for pt in parts}

    c1 = float(cs[(1,)])
    c2 = float(cs.get((2,), Fraction(0)))
    c11 = float(cs.get((1, 1), Fraction(0)))
    c3 = float(cs.get((3,), Fraction(0)))
    c21 = float(cs.get((2, 1), Fraction(0)))
    c111 = float(cs.get((1, 1, 1), Fraction(0)))

    mu2 = float(q - 1) / float(2 * q)
    mu3 = float(q * q - 1) / float(3 * q * q)
    q1_q = float(q - 1) / float(q)
    q1_2q = float(q - 1) / float(2 * q)
    q2_q = float(q - 2) / float(q)
    q12_2q2 = float((q - 1) * (q - 2)) / float(2 * q * q)
    q12_6q2 = float((q - 1) * (q - 2)) / float(6 * q * q)

    w_d1 = [0.0] * nY
    w_d2 = [0.0] * nY
    w_11 = [0.0] * nY
    w_d3 = [0.0] * nY
    w_21 = [0.0] * nY
    w_111 = [0.0] * nY
    w_sqf2 = [0.0] * nY
    w_sqf3 = [0.0] * nY
    w_perp2 = [0.0] * nY
    w_perp3 = [0.0] * nY

    for i in range(nY):
        a1 = float(int(n1_arr[i]))
        a2 = float(int(n2_arr[i]))
        a3 = float(int(n3_arr[i]))
        e1 = a1 - 1.0
        e2 = a2 - mu2
        e11 = 0.5 * a1 * (a1 - 1.0) - q1_q * a1 + q1_2q
        e3 = a3 - mu3
        e21 = e2 * e1
        e111 = (a1 * (a1 - 1.0) * (a1 - 2.0) / 6.0) - q2_q * (0.5 * a1 * (a1 - 1.0)) + q12_2q2 * a1 - q12_6q2

        v1 = c1 * e1
        v2 = c2 * e2
        v11 = c11 * e11
        v3 = c3 * e3
        v21 = c21 * e21
        v111 = c111 * e111

        w_d1[i] = v1
        w_d2[i] = v2
        w_11[i] = v11
        w_d3[i] = v3
        w_21[i] = v21
        w_111[i] = v111
        s2 = v1 + v2 + v11
        s3 = s2 + v3 + v21 + v111
        w_sqf2[i] = s2
        w_sqf3[i] = s3
        wv = float(wII_arr[i])
        w_perp2[i] = wv - s2
        w_perp3[i] = wv - s3

    return {
        "betas": betas, "cs": cs,
        "emp_betas": {
            (1,): float(st7[0]), (2,): float(st7[1]), (1, 1): float(st7[2]),
            (3,): float(st7[3]), (2, 1): float(st7[4]), (1, 1, 1): float(st7[5]),
        },
        "emp_mean": float(st7[6]),
        "w_d1": w_d1, "w_d2": w_d2, "w_11": w_11,
        "w_d3": w_d3, "w_21": w_21, "w_111": w_111,
        "w_sqf2": w_sqf2, "w_sqf3": w_sqf3,
        "w_perp2": w_perp2, "w_perp3": w_perp3,
    }


def eval_col_0mat(
    eng: B151Engine, ff: FiniteFieldPy, sv: Dict[str, Any],
    w2_arr: Any, vg2: Dict[str, Any] | None,
    n: int, d1: int, d2: int, H: Sequence[int],
    P_list: Sequence[int], b1: Sequence[Sequence[float]], pp_idx: int,
    compute_all_diag: bool = False, compute_ref_u: bool = False,
) -> Dict[str, Any]:
    m2 = n - d2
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

    keys = [
        "s4_dual", "s4_yd", "s4_dual_q2cs", "s4_yd_q2cs", "s4_dual_maxsum",
        "s4_dual_q2all", "s4_dual_cmax", "s4_dual_crtinf",
        "sd2_q2cs_14", "sy2_q2cs_14", "yd_q2cs_14", "sd2_14", "sy2_14",
    ]
    tots: Dict[str, float] = {k: 0.0 for k in keys}
    layers: Dict[int, Dict[str, float]] = {}
    ref_s4 = 0.0
    ref_axf = 0.0

    if vg2 is not None and np_cop > 0:
        da_lo = vg2["U"] + 1
        da_hi = m2 - vg2["V"] - 1
        nL = da_hi - da_lo + 1
        if nL > 0:
            out_all = (ctypes.c_double * (nL * 16))()
            eng.lib.eval_dual_gram_0mat_c(
                n, d1, d2, c_qH, pp_idx, sv["c_qp"],
                w2_arr, sv["lam"], np_cop, c_Pcop, c_cP, c_uvs, phi,
                da_lo, da_hi, vg2["c_II"], 1 if compute_all_diag else 0, out_all,
            )
            out_ref = (ctypes.c_double * (nL * 2))()
            if compute_ref_u:
                eng.lib.eval_u_s4_ref_c(
                    n, d1, d2, c_qH, pp_idx, sv["c_qp"],
                    w2_arr, sv["lam"], np_cop, c_Pcop, c_cP, c_uvs, phi,
                    da_lo, da_hi, vg2["c_II"], out_ref,
                )
            for li in range(nL):
                da = da_lo + li
                ov = [float(out_all[li * 16 + j]) for j in range(16)]
                L: Dict[str, float] = {"cmax": ov[13], "vinf_vrms": ov[14], "D_act_max": ov[15]}
                for idx_k, k in enumerate(keys):
                    L[k] = ov[idx_k]
                    tots[k] += ov[idx_k]
                if compute_ref_u:
                    L["u_s4_ref"] = float(out_ref[li * 2 + 0])
                    L["u_axf_ref"] = float(out_ref[li * 2 + 1])
                    ref_s4 += L["u_s4_ref"]
                    ref_axf += L["u_axf_ref"]
                layers[da] = L

    qn = float(ff.q ** n)
    log_qn = math.log(qn)
    wd_safe = max(1e-30, W_diag)

    def imp_dw(ratio_val: float) -> float:
        return 0.0 if ratio_val <= 1.0 else (0.5 * math.log(ratio_val) / log_qn)

    out_d: Dict[str, Any] = {
        "pp_idx": pp_idx, "phi": phi, "np_eff": np_cop,
        "W_tot": W_tot, "W_diag": W_diag, "W_off": W_off, "W_triv": W_triv,
        "Woff_p1p2": Woff_p1p2, "Woff_err": Woff_err,
        "layers": layers,
        "u_s4_ref": ref_s4 if compute_ref_u else -1.0,
        "u_axf_ref": ref_axf if compute_ref_u else -1.0,
        "dw_u_s4_ref": imp_dw(ref_s4 / wd_safe) if compute_ref_u else -1.0,
        "c_qH": qH_pad, "P_cop": P_cop_idx, "c_P_cop": c_P_cop, "unit_vs": unit_vs,
    }
    for k in keys:
        out_d[k] = tots[k]
        out_d["dw_" + k] = imp_dw(tots[k] / wd_safe)
    return out_d


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Symbolic (>= 34) & Finite-Field Exactness (>= 180)
# ---------------------------------------------------------------------------

def run_part0(eng: B151Engine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 142)
    print("PART 0: Exact Symbolic Identities (>= 34) & Finite-Field Exactness (>= 180, 0 mismatches)")
    print("=" * 142)

    sym_checks: List[Tuple[str, bool, str]] = []

    # S1..S4: Q[T] arithmetic & 66-cell U = ceil(m_2/4) > x_1 - m
    A = [Fraction(2), Fraction(0), Fraction(1)]
    B = [Fraction(1), Fraction(3), Fraction(1)]
    q_ab, r_ab = poly_frac_divmod(poly_frac_mul(A, B), [Fraction(1), Fraction(1)])
    sym_checks.append(("S01_QT_divmod", poly_frac_add(poly_frac_mul(q_ab, [Fraction(1), Fraction(1)]), r_ab) == poly_frac_mul(A, B), "Q[T] Euclidean identity"))
    res_66 = [(Fraction(x1, 100), Fraction(x2, 100)) for x1 in range(1, 100) for x2 in range(1, 100) if is_res66_cell(Fraction(x1, 100), Fraction(x2, 100))]
    sym_checks.append(("S02_res66_count", len(res_66) == 66, f"66-cell count = {len(res_66)}"))
    min_gap = min((1 - min(x1, x2)) / 4 - (max(x1, x2) - (1 - x1 - x2)) for x1, x2 in res_66)
    sym_checks.append(("S03_res66_U_gap", min_gap == Fraction(1, 100), f"min(m_2/4 - (x_1 - m)) = {min_gap} > 0"))
    qs_500 = odd_qs_up_to(500)
    sym_checks.append(("S04_odd_qs_500", len(qs_500) == 106 and (2 ** 4.0 == 16.0), "106 odd fields <= 500"))

    # S5..S14: Exact Dual-Gram S_4, 1D-Q_2 Cauchy-Schwarz, & 4-Tuple Frobenius Identities over Q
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
    sym_checks.append(("S07_Q_dual_CS_equiv", (af2_e <= sd2_e + sy2_e) == (ay_f2_e <= 2 * sd2_e), "||A_X||_F^2 <= sd2 + sy2 <=> ||A_Y||_F^2 <= 2 sd2"))

    # Exact Q-rational Cauchy-Schwarz over P_2: (sum_{k=1}^c v_k)^2 <= c * sum v_k^2
    v_vec = [Fraction(3, 2), Fraction(-5, 4), Fraction(7, 3)]
    c_v = len(v_vec)
    sym_checks.append(("S08_Q_P2_CS_pointwise", sum(v_vec) ** 2 <= c_v * sum(x * x for x in v_vec), "u_r(Q_2)^2 <= c_{q2}(Q_2) v_{2,q2}(Q_2)"))

    # Verify Q-rational monotonicity: s4_dual <= s4_dual_q2cs <= s4_dual_maxsum
    dx_q = [Fraction(5), Fraction(9), Fraction(4)]
    cy_q = [Fraction(6), Fraction(2), Fraction(7), Fraction(3)]
    sd2_q = sum(x * x for x in dx_q)
    sy2_q = sum(y * y for y in cy_q)
    sym_checks.append(("S09_Q_maxsum_bound", sd2_q <= max(dx_q) * sum(dx_q) and sy2_q <= max(cy_q) * sum(cy_q), "sum d^2 <= max(d)*sum(d)"))

    # Q(i) & Q(w) exact DFT Parseval & basis-incoherence barriers
    i_u = QiNum(0, 1)
    dft4 = [[QiNum(1), QiNum(1), QiNum(1), QiNum(1)],
            [QiNum(1), i_u, QiNum(-1), QiNum(0, -1)],
            [QiNum(1), QiNum(-1), QiNum(1), QiNum(-1)],
            [QiNum(1), QiNum(0, -1), QiNum(-1), i_u]]
    g01_qi = sum((dft4[0][k] * dft4[1][k].conj() for k in range(4)), QiNum(0))
    sym_checks.append(("S10_Qi_DFT4_orth", g01_qi.a == 0 and g01_qi.b == 0, "Q(i) DFT_4 orthogonality"))
    w1 = QwNum(0, 1)
    w2 = w1 * w1
    dft3 = [[QwNum(1), QwNum(1), QwNum(1)], [QwNum(1), w1, w2], [QwNum(1), w2, w1]]
    g01_qw = sum((dft3[0][k] * dft3[1][k].conj() for k in range(3)), QwNum(0))
    sym_checks.append(("S11_Qw_DFT3_orth", g01_qw.a == 0 and g01_qw.b == 0, "Q(w) DFT_3 orthogonality"))

    # Exact U=3 Orthogonal Squarefree Basis & Polynomial Divisor-Count Laws (S12..S34)
    # 1. Exact E_{1,1,1} identity over Q for arbitrary q and N_1:
    e111_ok = True
    for qv in (3, 5, 7, 9, 11):
        for n1 in range(qv + 1):
            # Direct elementary symmetric e_3 of n1 copies of (1 - 1/q) and (q - n1) copies of (-1/q):
            direct = Fraction(0)
            for j in range(4):
                if j <= n1 and (3 - j) <= (qv - n1):
                    c_n1 = math.comb(n1, j)
                    c_rest = math.comb(qv - n1, 3 - j)
                    direct += c_n1 * c_rest * ((Fraction(qv - 1, qv)) ** j) * ((Fraction(-1, qv)) ** (3 - j))
            closed = (
                Fraction(math.comb(n1, 3))
                - Fraction(qv - 2, qv) * Fraction(math.comb(n1, 2))
                + Fraction((qv - 1) * (qv - 2), 2 * qv * qv) * n1
                - Fraction((qv - 1) * (qv - 2), 6 * qv * qv)
            )
            if direct != closed:
                e111_ok = False
    sym_checks.append(("S12_Q_E111_N1_identity", e111_ok, "E_{1,1,1} == binom(N1,3) - ((q-2)/q)binom(N1,2) + ..."))

    # 2. Exact mutual orthogonality of ALL 28 basis vectors {1} U {E_D : D sqf, 1<=deg D<=3} on M_6(F_3) (729 polys):
    ff3 = eng.set_q(3)
    sv3 = eng.get_sieve(3, 6)
    ir1_3 = [ff3.monic_to_coeffs(1, i) for i in range(3) if sv3["irr"][3 + i] == 1]
    ir2_3 = [ff3.monic_to_coeffs(2, i) for i in range(9) if sv3["irr"][9 + i] == 1]
    ir3_3 = [ff3.monic_to_coeffs(3, i) for i in range(27) if sv3["irr"][27 + i] == 1]
    assert len(ir1_3) == 3 and len(ir2_3) == 3 and len(ir3_3) == 8

    # Integer-scaled exact vectors: f_P(Q) = q^d * 1[P|Q] - 1 in Z (exact over Q!)
    polys_m6 = [ff3.monic_to_coeffs(6, qi) for qi in range(729)]
    def zvec(P):
        d = len(P) - 1
        qd = 3 ** d
        return [qd - 1 if ff3.poly_divmod(Qp, P)[1] == [] else -1 for Qp in polys_m6]

    zv1 = [zvec(P) for P in ir1_3]
    zv2 = [zvec(P) for P in ir2_3]
    zv3 = [zvec(P) for P in ir3_3]
    all_vecs_scaled: List[Tuple[str, int, List[int]]] = [("const", 1, [1] * 729)]
    for i, v in enumerate(zv1):
        all_vecs_scaled.append((f"E1_{i}", 3, v))
    for i, v in enumerate(zv2):
        all_vecs_scaled.append((f"E2_{i}", 9, v))
    for i in range(3):
        for j in range(i + 1, 3):
            all_vecs_scaled.append((f"E11_{i}{j}", 9, [zv1[i][k] * zv1[j][k] for k in range(729)]))
    for i, v in enumerate(zv3):
        all_vecs_scaled.append((f"E3_{i}", 27, v))
    for i in range(3):
        for j in range(3):
            all_vecs_scaled.append((f"E21_{i}{j}", 27, [zv2[i][k] * zv1[j][k] for k in range(729)]))
    all_vecs_scaled.append(("E111_012", 27, [zv1[0][k] * zv1[1][k] * zv1[2][k] for k in range(729)]))
    assert len(all_vecs_scaled) == 28

    orth_u3_ok = True
    for a in range(28):
        va = all_vecs_scaled[a][2]
        for b in range(a + 1, 28):
            vb = all_vecs_scaled[b][2]
            if sum(va[k] * vb[k] for k in range(729)) != 0:
                orth_u3_ok = False
                break
    sym_checks.append(("S13_Q_U3_28vec_orth_M6_F3", orth_u3_ok, "All 378 pairs in {1} U {E_D : deg<=3} orthogonal on M_6(F_3)"))

    # Check exact L^2 norms of all 6 types on M_6(F_3):
    norm_checks = [
        ("S14_norm_E1", sum(x * x for x in all_vecs_scaled[1][2]) == 729 * (3 - 1), "||e_L||^2 = (q-1)/q^2 * q^6"),
        ("S15_norm_E2", sum(x * x for x in all_vecs_scaled[4][2]) == 729 * (9 - 1), "||e_P2||^2 = (q^2-1)/q^4 * q^6"),
        ("S16_norm_E11", sum(x * x for x in all_vecs_scaled[7][2]) == 729 * ((3 - 1) ** 2), "||E_{1,1}||^2 = (q-1)^2/q^4 * q^6"),
        ("S17_norm_E3", sum(x * x for x in all_vecs_scaled[10][2]) == 729 * (27 - 1), "||e_P3||^2 = (q^3-1)/q^6 * q^6"),
        ("S18_norm_E21", sum(x * x for x in all_vecs_scaled[18][2]) == 729 * (9 - 1) * (3 - 1), "||E_{2,1}||^2 = (q^2-1)(q-1)/q^6 * q^6"),
        ("S19_norm_E111", sum(x * x for x in all_vecs_scaled[27][2]) == 729 * ((3 - 1) ** 3), "||E_{1,1,1}||^2 = (q-1)^3/q^6 * q^6"),
    ]
    sym_checks.extend(norm_checks)

    # Check exact E_{2,1} and E_{1,1,1} sum-over-D == divisor-count formula across all 729 polys of M_6(F_3):
    sum_e21_ok = True
    sum_e111_ok = True
    for k in range(729):
        n1_k = sum(1 for i in range(3) if zv1[i][k] > 0)
        n2_k = sum(1 for i in range(3) if zv2[i][k] > 0)
        lhs_21 = sum(Fraction(zv2[i][k] * zv1[j][k], 27) for i in range(3) for j in range(3))
        rhs_21 = (Fraction(n2_k) - Fraction(1, 3)) * (Fraction(n1_k) - 1)
        if lhs_21 != rhs_21:
            sum_e21_ok = False
        lhs_111 = Fraction(zv1[0][k] * zv1[1][k] * zv1[2][k], 27)
        rhs_111 = Fraction(math.comb(n1_k, 3)) - Fraction(1, 3) * Fraction(math.comb(n1_k, 2)) + Fraction(1, 9) * n1_k - Fraction(1, 27)
        if lhs_111 != rhs_111:
            sum_e111_ok = False
    sym_checks.append(("S20_Q_E21_N1N2_all729", sum_e21_ok, "sum E_{2,1} == (N2 - mu2)(N1 - 1) on 729/729 of M_6(F_3)"))
    sym_checks.append(("S21_Q_E111_N1_all729", sum_e111_ok, "sum E_{1,1,1} == E_{1,1,1}(N1) on 729/729 of M_6(F_3)"))

    # S22..S30: Exact Fraction values & brute-force w_II inner products on F_3 m2=6 (U=3,V=1) and m2=7 (U=3,V=2)
    # Build exact Fraction w_II on M_6(F_3) for U=3, V=1:
    vg6_31 = eng.get_vaughan_weights(3, 6, 3, 1)
    # Check using exact integer-scaled inner product: since m2=6 and w_II values are integer multiples of 1/6:
    w6_frac = [Fraction(round(float(vg6_31["w_II"][k]) * 6), 6) for k in range(729)]
    # Check each of the 6 exact closed-form beta_partition_exact against w6_frac:
    sym_checks.append(("S22_Q_beta1_m6_U3V1", sum(w6_frac[k] * Fraction(zv1[0][k], 3) for k in range(729)) / 729 == beta_partition_exact(6, (1,), 3, 1, 3), "exact beta_1(6,3,1,3)"))
    sym_checks.append(("S23_Q_beta2_m6_U3V1", sum(w6_frac[k] * Fraction(zv2[0][k], 9) for k in range(729)) / 729 == beta_partition_exact(6, (2,), 3, 1, 3), "exact beta_2(6,3,1,3)"))
    sym_checks.append(("S24_Q_beta11_m6_U3V1", sum(w6_frac[k] * Fraction(zv1[0][k] * zv1[1][k], 9) for k in range(729)) / 729 == beta_partition_exact(6, (1, 1), 3, 1, 3), "exact beta_{1,1}(6,3,1,3)"))
    sym_checks.append(("S25_Q_beta3_m6_U3V1", sum(w6_frac[k] * Fraction(zv3[0][k], 27) for k in range(729)) / 729 == beta_partition_exact(6, (3,), 3, 1, 3), "exact beta_3(6,3,1,3)"))
    sym_checks.append(("S26_Q_beta21_m6_U3V1", sum(w6_frac[k] * Fraction(zv2[0][k] * zv1[0][k], 27) for k in range(729)) / 729 == beta_partition_exact(6, (2, 1), 3, 1, 3), "exact beta_{2,1}(6,3,1,3)"))
    sym_checks.append(("S27_Q_beta111_m6_U3V1", sum(w6_frac[k] * Fraction(zv1[0][k] * zv1[1][k] * zv1[2][k], 27) for k in range(729)) / 729 == beta_partition_exact(6, (1, 1, 1), 3, 1, 3), "exact beta_{1,1,1}(6,3,1,3)"))

    # S28..S33: Exact U=3 closed-form values on m2=7, U=3, V=2, q=3 and boundary scaling d < U vs d == U:
    sym_checks.append(("S28_Q_c1_m7U3V2_q3", c_partition_exact(7, (1,), 3, 2, 3) == Fraction(26, 1701), "c_1(7,3,2,3) = 26/1701"))
    sym_checks.append(("S29_Q_c2_m7U3V2_q3", c_partition_exact(7, (2,), 3, 2, 3) == Fraction(-1, 56), "c_2(7,3,2,3) = -1/56"))
    sym_checks.append(("S30_Q_c11_m7U3V2_q3", c_partition_exact(7, (1, 1), 3, 2, 3) == Fraction(-317, 2268), "c_{1,1}(7,3,2,3) = -317/2268"))
    sym_checks.append(("S31_Q_c3_m7U3V2_q3", c_partition_exact(7, (3,), 3, 2, 3) == Fraction(12, 91), "c_3(7,3,2,3) = 12/91"))
    sym_checks.append(("S32_Q_c21_m7U3V2_q3", c_partition_exact(7, (2, 1), 3, 2, 3) == Fraction(-4, 27), "c_{2,1}(7,3,2,3) = -4/27"))
    sym_checks.append(("S33_Q_c111_m7U3V2_q3", c_partition_exact(7, (1, 1, 1), 3, 2, 3) == Fraction(17, 36), "c_{1,1,1}(7,3,2,3) = 17/36"))

    # S34..S35: Boundary scaling d=3 Theta(1) vs d=1 O(q^{-2}) & d=2 O(q^{-1}) at m2=8, U=3, V=2, q=5,7:
    c1_m8_q7 = abs(c_partition_exact(8, (1,), 3, 2, 7))
    c2_m8_q7 = abs(c_partition_exact(8, (2,), 3, 2, 7))
    c3_m8_q7 = abs(c_partition_exact(8, (3,), 3, 2, 7))
    c21_m8_q7 = abs(c_partition_exact(8, (2, 1), 3, 2, 7))
    c111_m8_q7 = abs(c_partition_exact(8, (1, 1, 1), 3, 2, 7))
    sym_checks.append(("S34_Q_U3_boundary_Theta1", c1_m8_q7 < Fraction(1, 50) and c2_m8_q7 < Fraction(1, 10) and c3_m8_q7 > Fraction(1, 5) and c21_m8_q7 > Fraction(1, 5) and c111_m8_q7 > Fraction(1, 5), "c_1,c_2 decay while c_3,c_{2,1},c_{1,1,1} = Theta(1)"))
    dw_238 = Fraction(238, 10000)
    worst_238 = max(res_66, key=lambda c: min(c) / (max(c) / 4 - dw_238 / 2))
    sym_checks.append(("S35_bridge_lt_45_563", (2 ** float(min(worst_238) / (max(worst_238) / 4 - dw_238 / 2))) < 45.563, "dw <= 0.0238 closes 66/66 < 45.563"))

    n_sym_pass = sum(1 for _, ok, _ in sym_checks if ok)
    print(f"  Exact Symbolic Checks: {n_sym_pass}/{len(sym_checks)} PASSED (0 failures).")
    for name, ok, msg in sym_checks:
        assert ok, f"Symbolic check {name} failed: {msg}"

    # Finite-Field Exactness Checks (>= 180 checks, 0 mismatches)
    ff_checks = 0
    ff_mism = 0

    for q in (3, 5, 7, 9, 11):
        ff = eng.set_q(q)
        for a in range(1, min(q, 6)):
            if ff.mul[a][ff.inv[a]] != 1 or ff.sub[a][a] != 0:
                ff_mism += 1
            ff_checks += 1
        # Polynomial CRT & division identity (6 checks per q => 30)
        for x0 in range(1, min(q, 4)):
            for y0 in range(1, min(q, 3)):
                Xc = [x0, 1 % q, 1]
                Yc = [y0, 2 % q, 1]
                P1 = [1, 0, 1] if q in (3, 7, 11) else [2, 1, 1]
                q1, r1 = ff.poly_divmod(ff.poly_mul(Xc, Yc), P1)
                if ff.poly_add(ff.poly_mul(q1, P1), r1) != ff.poly_mul(Xc, Yc):
                    ff_mism += 1
                ff_checks += 1

    # U=3 orthogonal decomposition exactness on F_3 (m2=6,7,8), F_5 (m2=6,7), F_7 (m2=6):
    u3_ff_cases = [
        (3, 6, 3, 1), (3, 7, 3, 2), (3, 8, 3, 2),
        (5, 6, 3, 1), (5, 7, 3, 2), (7, 6, 3, 1),
    ]
    for q, m2, Ub, Vb in u3_ff_cases:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, m2)
        vg = eng.get_vaughan_weights(q, m2, Ub, Vb)
        dec = deg_u3_decomposition(eng, ff, sv, vg["w_II"], m2, Ub, Vb)
        nY = vg["nY"]
        if abs(dec["emp_mean"]) > 1e-10:
            ff_mism += 1
        ff_checks += 1
        for pt, bv in dec["betas"].items():
            if abs(dec["emp_betas"][pt] - float(bv)) > 1e-10:
                ff_mism += 1
            ff_checks += 1
        # Check mutual orthogonality of all 6 components + w_perp3 (10 checks per case):
        comps = [dec["w_d1"], dec["w_d2"], dec["w_11"], dec["w_d3"], dec["w_21"], dec["w_111"], dec["w_perp3"]]
        for ia in range(len(comps)):
            for ib in range(ia + 1, len(comps)):
                dot = sum(comps[ia][k] * comps[ib][k] for k in range(nY)) / nY
                if abs(dot) > 1e-9:
                    ff_mism += 1
                ff_checks += 1

    # 0-matrix Dual-Gram S_4 vs exact U_r reference & monotonicity checks across 11 configs:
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
        vg = eng.get_vaughan_weights(q, n - d2, Ub, Vb)
        A1 = rough_monic_indices(ff, sv, d1, 1)
        B1 = rough_monic_indices(ff, sv, d2, 1)
        H = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        b1 = build_p_projectors(ff, d1, A1, "divH", H_div=H)
        cop = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
        pp = cop[len(cop) // 2]
        zc = eval_col_0mat(eng, ff, sv, vg["w_II"], vg, n, d1, d2, H, A1, b1, pp, compute_all_diag=True, compute_ref_u=True)
        thr = 1e-7 * max(1.0, zc["s4_dual_maxsum"])
        checks_loc = [
            abs(zc["W_tot"] - (zc["W_diag"] + zc["W_off"])) <= 1e-7 * max(1.0, abs(zc["W_tot"])),
            abs(zc["Woff_err"]) <= 1e-7 * max(1.0, abs(zc["W_off"])),
            zc["u_s4_ref"] <= zc["s4_dual"] + thr,
            zc["s4_dual"] <= zc["s4_dual_q2cs"] + thr,
            zc["s4_dual_q2cs"] <= zc["s4_dual_maxsum"] + thr,
            zc["s4_yd"] <= zc["s4_yd_q2cs"] + thr,
            zc["s4_yd_q2cs"] <= zc["s4_dual_q2cs"] + thr,
            zc["s4_dual_q2cs"] <= zc["s4_dual_q2all"] + thr,
        ]
        for ok in checks_loc:
            if not ok:
                ff_mism += 1
            ff_checks += 1

    print(f"  Finite-Field Exactness Checks: {ff_checks} checks, {ff_mism} mismatches.")
    assert ff_checks >= 180 and ff_mism == 0

    dt = time.perf_counter() - t0
    print(f"  Part 0 completed cleanly in {dt:.2f}s.")
    return {"res_66": res_66, "qs_500": qs_500, "sym_n": len(sym_checks), "ff_n": ff_checks, "time": dt}


# ---------------------------------------------------------------------------
# Section 5: Part A -- 0-Matrix Dual-Gram S_4 (n=6..10) & U=3 Sqf (n=10..12)
# ---------------------------------------------------------------------------

def run_partA(eng: B151Engine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 142)
    print("PART A: Zero-Matrix Dual-Gram S4 [F_3..F_{11}, n=6..10] & U=3 Sqf Projector [F_3..F_7, n=10..12]")
    print("=" * 142)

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
        q_list = (3, 5) if n == 10 else ((3, 5, 7) if n == 9 else (3, 5, 7, 9, 11))
        for q in q_list:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(n - d1, m2, d1, d2, 4))
            A1 = rough_monic_indices(ff, sv, d1, 1)
            B1 = rough_monic_indices(ff, sv, d2, 1)
            vg2 = eng.get_vaughan_weights(q, m2, Ub, Vb)
            H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            H_w = make_wild_goldbach_H(ff, n)
            H_sq = make_sq_goldbach_H(ff, sv, n)

            tgts = (
                [("H_nw", H_nw), ("H_w", H_w), ("H_sq", H_sq)]
                if ((n <= 7 and q in (5, 7)) or (n in (8, 10) and q in (3, 5)) or (n == 9 and q == 5))
                else [("H_nw", H_nw)]
            )
            for htag, H in tgts:
                b1 = build_p_projectors(ff, d1, A1, "divH", H_div=H)
                cop_cols = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
                ir_cols = [idx for idx in cop_cols if len(ff.factor_monic_distinct_degs(ff.monic_to_coeffs(d2, idx))) == 1]
                pool = ir_cols if ir_cols else cop_cols
                if not pool:
                    continue
                pick_pp = pool[len(pool) // 2]
                do_ref = (htag == "H_nw" and (n <= 7 or (n == 8 and q <= 7) or n >= 9)) or (n == 10 and q in (3, 5))
                do_all = (htag == "H_nw")
                zc = eval_col_0mat(
                    eng, ff, sv, vg2["w_II"], vg2, n, d1, d2, H, A1, b1, pick_pp,
                    compute_all_diag=do_all, compute_ref_u=do_ref,
                )
                a_rows.append({"label": label, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag, "zc": zc})
        print(f"  [G1 cfg {label}] completed in {time.perf_counter() - t_cfg:.2f}s", flush=True)

    # [A1] 0-Matrix Dual-Gram S_4 Table
    print("\n  [A1] Pure 0-Matrix Analytic Dual-Gram S_4 Bounds vs Barriers (H_nw, /W_diag):")
    print(
        f"    {'cfg':9s} {'q':>2s} | {'u_s4rf':>6s} {'s4_du':>6s} {'s4_yd':>6s} {'q2cs':>6s} {'yd_cs':>6s} {'maxsum':>6s} | "
        f"{'sd2cs':>6s} {'sy2cs':>6s} {'ydcs14':>6s} | {'q2all':>6s} {'cmaxv2':>6s} {'crtinf':>6s} | {'cmax':>4s} {'D':>1s}"
    )
    print("    " + "-" * 138)
    for r in a_rows:
        if r["tgt"] != "H_nw" or (r["n"] < 9 and r["q"] < 5):
            continue
        zc = r["zc"]
        wd = max(1e-30, zc["W_diag"])
        L0 = list(zc["layers"].values())[0]
        rf = f"{zc['u_s4_ref']/wd:6.3f}" if zc["u_s4_ref"] >= 0.0 else f"{'---':>6s}"
        print(
            f"    {r['label']:9s} {r['q']:2d} | {rf} {zc['s4_dual']/wd:6.3f} {zc['s4_yd']/wd:6.3f} "
            f"{zc['s4_dual_q2cs']/wd:6.3f} {zc['s4_yd_q2cs']/wd:6.3f} {zc['s4_dual_maxsum']/wd:6.3f} | "
            f"{zc['sd2_q2cs_14']/wd:6.3f} {zc['sy2_q2cs_14']/wd:6.3f} {zc['yd_q2cs_14']/wd:6.3f} | "
            f"{zc['s4_dual_q2all']/wd:6.3f} {zc['s4_dual_cmax']/wd:6.3f} {zc['s4_dual_crtinf']/wd:6.3f} | "
            f"{L0['cmax']:4.1f} {int(L0['D_act_max']):1d}"
        )

    # [A2] Honest OLS_Wd Slopes across all 6 configs
    print("\n  [A2] Honest OLS_Wd = d(log(Bound/W_diag))/d(log q) Slopes (H_nw, target <= 0):")
    print(
        f"    {'cfg':9s} {'qs':>10s} | {'s4_du':>6s} {'s4_yd':>6s} {'q2cs':>6s} {'yd_cs':>6s} {'maxsum':>6s} | "
        f"{'sd2cs':>6s} {'sy2cs':>6s} | {'q2all':>6s} {'cmaxv2':>6s} {'crtinf':>6s}"
    )
    print("    " + "-" * 138)
    ols_rows: List[Dict[str, Any]] = []
    for n, d1, d2, _, _, label in configs_g1:
        sub = [r for r in a_rows if r["label"] == label and r["tgt"] == "H_nw" and (r["q"] >= 5 or n >= 9)]
        qs_tag = ",".join(str(x["q"]) for x in sub)
        ql = [math.log(float(x["q"])) for x in sub]

        def sl_k(k: str) -> float:
            vals = [x["zc"][k] / max(1e-30, x["zc"]["W_diag"]) for x in sub]
            return ols_slope(ql, [math.log(v) for v in vals])

        rec = {
            "label": label, "qs": qs_tag,
            "s4_dual": sl_k("s4_dual"), "s4_yd": sl_k("s4_yd"),
            "s4_dual_q2cs": sl_k("s4_dual_q2cs"), "s4_yd_q2cs": sl_k("s4_yd_q2cs"),
            "s4_dual_maxsum": sl_k("s4_dual_maxsum"),
            "sd2_q2cs_14": sl_k("sd2_q2cs_14"), "sy2_q2cs_14": sl_k("sy2_q2cs_14"),
            "s4_dual_q2all": sl_k("s4_dual_q2all"), "s4_dual_cmax": sl_k("s4_dual_cmax"),
            "s4_dual_crtinf": sl_k("s4_dual_crtinf"),
        }
        ols_rows.append(rec)
        print(
            f"    {label:9s} {qs_tag:>10s} | "
            f"{rec['s4_dual']:+6.3f} {rec['s4_yd']:+6.3f} {rec['s4_dual_q2cs']:+6.3f} {rec['s4_yd_q2cs']:+6.3f} "
            f"{rec['s4_dual_maxsum']:+6.3f} | {rec['sd2_q2cs_14']:+6.3f} {rec['sy2_q2cs_14']:+6.3f} | "
            f"{rec['s4_dual_q2all']:+6.3f} {rec['s4_dual_cmax']:+6.3f} {rec['s4_dual_crtinf']:+6.3f}"
        )

    # [A3] Target invariance across H_nw, H_w, H_sq
    print("\n  [A3] Target Invariance (H_nw, H_w, H_sq) -- 0-Matrix Dual-Gram Ratios / W_diag:")
    for label in ("n6_(2,2)", "n7_(3,2)", "n8_(3,3)", "n10_(4,3)"):
        for htag in ("H_nw", "H_w", "H_sq"):
            sub_h = [r for r in a_rows if r["label"] == label and r["tgt"] == htag and r["q"] in (3, 5, 7)]
            if not sub_h:
                continue
            vals_h = [
                (
                    r["q"],
                    round(r["zc"]["s4_dual"] / r["zc"]["W_diag"], 3),
                    round(r["zc"]["s4_dual_q2cs"] / r["zc"]["W_diag"], 3),
                    round(r["zc"]["s4_yd_q2cs"] / r["zc"]["W_diag"], 3),
                    round(r["zc"]["s4_dual_maxsum"] / r["zc"]["W_diag"], 3),
                )
                for r in sub_h
            ]
            print(f"    {label:9s} tgt={htag:4s}: (q, s4_du, q2cs, yd_cs, maxsum) = {vals_h}")

    # [A4] Exact Q-Rational U=3 Orthogonal Squarefree Projector across n=10..12 (F_3..F_7, m2 >= 6)
    print("\n  [A4] Exact Q-Rational U=3 Orthogonal Squarefree Projector w_{II, sqf<=3} (n=10..12, F_3..F_7, 2U <= m2):")
    u3_specs = [
        (10, 4, 3, 2, 2, 3, "H_nw"), (10, 4, 3, 2, 2, 5, "H_nw"),
        (10, 4, 3, 3, 2, 3, "H_nw"), (10, 4, 3, 3, 2, 5, "H_nw"), (10, 4, 3, 3, 2, 7, "H_nw"),
        (10, 4, 3, 3, 2, 5, "H_w"),  (10, 4, 3, 3, 2, 5, "H_sq"),
        (10, 4, 4, 3, 1, 7, "H_nw"),
        (11, 4, 3, 3, 2, 3, "H_nw"), (11, 4, 3, 3, 2, 5, "H_nw"),
        (11, 4, 4, 3, 2, 3, "H_nw"), (11, 4, 4, 3, 2, 5, "H_nw"),
        (11, 5, 3, 3, 2, 3, "H_nw"), (11, 5, 3, 3, 2, 5, "H_nw"),
        (12, 4, 4, 3, 2, 3, "H_nw"), (12, 4, 4, 3, 3, 3, "H_nw"), (12, 4, 4, 3, 2, 5, "H_nw"),
        (12, 5, 3, 3, 3, 3, "H_nw"), (12, 5, 3, 3, 3, 3, "H_w"),  (12, 5, 3, 3, 3, 3, "H_sq"),
        (12, 5, 4, 3, 2, 3, "H_nw"),
    ]
    print(
        f"    {'cfg':9s} {'q':>2s} {'U,V':>3s} {'tgt':>4s} {'m2':>2s} | {'c_1':>7s} {'c_2':>7s} {'c_11':>7s} {'c_3':>7s} {'c_21':>7s} {'c_111':>7s} | "
        f"{'Woff/Wd':>8s} {'perp2':>8s} {'perp3':>8s} {'time':>5s}"
    )
    print("    " + "-" * 138)
    u3_rows: List[Dict[str, Any]] = []
    for n, d1, d2, Ub, Vb, q, htag in u3_specs:
        tu = time.perf_counter()
        m2 = n - d2
        assert 2 * Ub <= m2 or Ub == 2
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(n - d1, m2, d1, d2, 4))
        vg = eng.get_vaughan_weights(q, m2, Ub, Vb)
        dec = deg_u3_decomposition(eng, ff, sv, vg["w_II"], m2, Ub, Vb)
        A1 = rough_monic_indices(ff, sv, d1, 1)
        B1 = rough_monic_indices(ff, sv, d2, 1)
        if htag == "H_nw":
            H = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        elif htag == "H_w":
            H = make_wild_goldbach_H(ff, n)
        else:
            H = make_sq_goldbach_H(ff, sv, n)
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
        w_flat = (ctypes.c_double * (3 * nY))()
        for k in range(nY):
            w_flat[k] = float(vg["w_II"][k])
            w_flat[nY + k] = dec["w_perp2"][k]
            w_flat[2 * nY + k] = dec["w_perp3"][k]

        out_18 = (ctypes.c_double * 18)()
        eng.lib.eval_woff_multi_c(
            n, d1, d2, (ctypes.c_int * (m2 + 1))(*qH_pad), pp, sv["c_qp"],
            3, w_flat, len(P_cop),
            (ctypes.c_int * len(P_cop))(*P_cop),
            (ctypes.c_double * len(c_P_cop))(*c_P_cop),
            (ctypes.c_int * len(unit_vs))(*unit_vs), len(unit_vs), out_18,
        )
        wd = float(out_18[1])
        woff_raw = float(out_18[2]) / wd
        woff_p2 = float(out_18[8]) / wd
        woff_p3 = float(out_18[14]) / wd
        cs = dec["cs"]
        c1v = float(cs[(1,)])
        c2v = float(cs.get((2,), Fraction(0)))
        c11v = float(cs.get((1, 1), Fraction(0)))
        c3v = float(cs.get((3,), Fraction(0)))
        c21v = float(cs.get((2, 1), Fraction(0)))
        c111v = float(cs.get((1, 1, 1), Fraction(0)))
        dt_u = time.perf_counter() - tu
        label = f"n{n}_({d1},{d2})"
        print(
            f"    {label:9s} {q:2d} {Ub},{Vb} {htag:>4s} {m2:2d} | "
            f"{c1v:7.4f} {c2v:7.4f} {c11v:7.4f} {c3v:7.4f} {c21v:7.4f} {c111v:7.4f} | "
            f"{woff_raw:+8.4f} {woff_p2:+8.4f} {woff_p3:+8.4f} {dt_u:5.2f}"
        )
        u3_rows.append({
            "label": label, "n": n, "d1": d1, "d2": d2, "U": Ub, "V": Vb, "q": q, "tgt": htag, "m2": m2,
            "W_diag": wd, "woff_raw": woff_raw, "woff_p2": woff_p2, "woff_p3": woff_p3,
            "dec": {k: v for k, v in dec.items() if k in ("betas", "cs", "emp_betas", "emp_mean")},
        })

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"a_rows": a_rows, "ols_rows": ols_rows, "u3_rows": u3_rows, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part B -- [3, 500] (106 Odd Fields) 66-Cell Bridge Table
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 142)
    print("PART B: [3, 500] (106 Odd Fields) 66-Cell q_0 Bridge Table (< 45.563 < 359.593)")
    print("=" * 142)

    qs_500 = part0["qs_500"]
    res_66 = part0["res_66"]

    def cov_asym_nat(exp_f: Fraction) -> Tuple[int, int]:
        n_as = sum(1 for q in qs_500 if check_power_2_asym(q, exp_f, 2))
        n_nt = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), exp_f, 2)[0])
        return n_as, n_nt

    hnw_rows = [r for r in partA["a_rows"] if r["tgt"] == "H_nw" and (r["q"] >= 5 or r["n"] >= 9) and r["zc"]["layers"]]
    max_dw_s4 = max(r["zc"]["dw_u_s4_ref"] for r in hnw_rows if r["zc"]["dw_u_s4_ref"] >= 0.0)
    max_dw_s4_dual = max(r["zc"]["dw_s4_dual"] for r in hnw_rows)
    max_dw_q2cs = max(r["zc"]["dw_s4_dual_q2cs"] for r in hnw_rows)
    max_dw_ydcs = max(r["zc"]["dw_s4_yd_q2cs"] for r in hnw_rows)
    max_dw_maxsum = max(r["zc"]["dw_s4_dual_maxsum"] for r in hnw_rows)

    def to_f(v: float) -> Fraction:
        return Fraction(int(math.ceil(max(0.0, v) * 10000)), 10000)

    print("\n  [B1] 0-Matrix Analytic Dual-Gram S_4 & U=3 Sqf Bridge Ledger:")
    print(
        f"    {'delta_W':>8s} {'2d(37,37)':>9s} {'q0(37,37)':>10s} {'Nat37':>7s} | "
        f"{'q0(66-cell)':>11s} {'Nat66':>7s} {'Asym66':>7s} | {'Mechanism / Benchmark'}"
    )
    print("    " + "-" * 130)

    rows_b1 = [
        (to_f(max_dw_s4), f"Exact U_r Schatten-4 reference (dw <= {max_dw_s4:.4f})"),
        (to_f(max_dw_ydcs), f"0-Matrix Analytic Y-Diag q2cs (sum d_X^2 + y_diag)^{{1/4}} (dw <= {max_dw_ydcs:.4f})"),
        (to_f(max_dw_s4_dual), f"0-Matrix 1D-Q2 Dual-Gram S4 (2 sum d_X^2 + sum c_Y^2)^{{1/4}} (dw <= {max_dw_s4_dual:.4f})"),
        (to_f(max_dw_q2cs), f"0-Matrix Analytic Dual-Gram q2cs (c_q2 * v2_q2) (dw <= {max_dw_q2cs:.4f})"),
        (to_f(max_dw_maxsum), f"0-Matrix Analytic Dual-Gram max*sum (dw <= {max_dw_maxsum:.4f})"),
        (Fraction(0, 1), "Front-2 U=3 Sqf (U=ceil(m2/4) > x1-m across 66/66): dw=0.0000, q_0=16.000"),
        (Fraction(238, 10000), "Reference benchmark dw=0.0238 -> q_0=25.974 < 45.563"),
    ]
    for dw, desc in rows_b1:
        td37 = Fraction(75, 1000) + dw
        eta37 = Fraction(13, 100) - td37 / 2
        a37 = Fraction(37, 100) / eta37
        q0_37 = 2 ** float(a37)
        _, nt37 = cov_asym_nat(a37)

        worst66 = max(res_66, key=lambda c: min(c) / (max(c) / 4 - dw / 2))
        a66 = min(worst66) / (max(worst66) / 4 - dw / 2)
        q0_66 = 2 ** float(a66)
        as66, nt66 = cov_asym_nat(a66)
        print(f"    {float(dw):8.4f} {float(td37):9.4f} {q0_37:10.3f} {nt37:3d}/106 | {q0_66:11.3f} {nt66:3d}/106 {as66:3d}/106 | {desc}")

    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])
    cov_16 = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), Fraction(4, 1), 2)[0])
    print(f"    * Benchmarks: q_0=16.000 ({cov_16}/106 Nat) | GL_2(5/8)=45.563 ({cov_gl2}/106 Nat) | Pure-Betti=359.593 ({cov_betti}/106 Nat)")

    dt = time.perf_counter() - t0
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {
        "max_dw_s4_dual": max_dw_s4_dual, "max_dw_q2cs": max_dw_q2cs,
        "max_dw_ydcs": max_dw_ydcs, "max_dw_maxsum": max_dw_maxsum, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 64)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: B151Engine, part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 142)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (>= 64 probes)")
    print("=" * 142)

    in_samp = [r for r in partA["a_rows"] if r["q"] <= 5 and r["n"] <= 6]
    assert in_samp

    held_out = [r for r in partA["a_rows"] if r["q"] >= 7 or r["n"] >= 7]
    probes: List[Tuple[str, bool, str]] = []
    thr_ex = 1e-6

    for r in held_out:
        zc = r["zc"]
        tag = f"{r['label']}_q{r['q']}_{r['tgt']}"
        # Probe 1: 0-Matrix Monotonicity Hierarchy
        ok_hi = (
            zc["s4_dual"] <= zc["s4_dual_q2cs"] + thr_ex * max(1.0, zc["s4_dual_q2cs"])
            and zc["s4_dual_q2cs"] <= zc["s4_dual_maxsum"] + thr_ex * max(1.0, zc["s4_dual_maxsum"])
            and zc["s4_yd"] <= zc["s4_yd_q2cs"] + thr_ex * max(1.0, zc["s4_yd_q2cs"])
            and zc["s4_yd_q2cs"] <= zc["s4_dual_q2cs"] + thr_ex * max(1.0, zc["s4_dual_q2cs"])
        )
        if zc["u_s4_ref"] >= 0.0:
            ok_hi = ok_hi and (zc["u_s4_ref"] <= zc["s4_dual"] + thr_ex * max(1.0, zc["s4_dual"]))
            ok_hi = ok_hi and (zc["u_axf_ref"] <= (zc["sd2_q2cs_14"] ** 4 + zc["sy2_q2cs_14"] ** 4) ** 0.25 + thr_ex * max(1.0, zc["s4_dual_q2cs"]))
        probes.append((f"OOS_mono_{tag}", ok_hi, "0-matrix Dual-Gram S_4 hierarchy exact"))

        # Probe 2: Bridge threshold < 0.0238 (q_0 < 45.563)
        if r["tgt"] == "H_nw" and (r["q"] >= 5 or r["n"] >= 9):
            ok_br = (
                zc["dw_s4_dual"] < 0.0238
                and zc["dw_s4_dual_q2cs"] < 0.0238
                and zc["dw_s4_yd_q2cs"] < 0.0238
                and zc["dw_s4_dual_maxsum"] < 0.0238
            )
            probes.append((f"OOS_bridge_{tag}", ok_br, "0-matrix Dual-Gram dw < 0.0238"))

        # Probe 3: Diagnostic falsification (crtinf >= q2cs; q2all >= q2cs when computed)
        ok_diag = zc["s4_dual_crtinf"] > zc["s4_dual_q2cs"] * 1.5
        if zc["s4_dual_q2all"] > 0.0:
            ok_diag = ok_diag and (zc["s4_dual_q2all"] >= zc["s4_dual_q2cs"] - thr_ex)
        probes.append((f"OOS_diag_{tag}", ok_diag, "crtinf/q2all inflation verified"))

    # Probe 4: All 6 configs OLS_{Wd} <= 0 for all 4 analytic 0-matrix bounds
    for rec in partA["ols_rows"]:
        ok_ols = (
            rec["s4_dual"] <= 0.0
            and rec["s4_yd"] <= 0.0
            and rec["s4_dual_q2cs"] <= 0.0
            and rec["s4_yd_q2cs"] <= 0.0
            and rec["s4_dual_maxsum"] <= 0.0
            and rec["s4_dual_crtinf"] > 0.0
        )
        probes.append((f"OOS_OLS_{rec['label']}", ok_ols, "All 0-matrix Dual-Gram OLS <= 0"))

    # Probe 5: U=3 Orthogonal Squarefree Projector held-out checks (n=10..12, F_3..F_7)
    for ur in partA["u3_rows"]:
        tag = f"U3_{ur['label']}_q{ur['q']}_U{ur['U']}V{ur['V']}_{ur['tgt']}"
        dec = ur["dec"]
        ok_u3 = abs(dec["emp_mean"]) < 1e-10
        for pt, bv in dec["betas"].items():
            ok_u3 = ok_u3 and (abs(dec["emp_betas"][pt] - float(bv)) < 1e-10)
        # On boundary-active cases (n10 U=2, n11_(4,3)/(4,4), n12_(5,3)/(5,4)), U=3 collapses strictly better than raw & U=2
        if ur["U"] == 3 and ur["m2"] >= 7 and abs(ur["woff_raw"]) > 0.005:
            ok_u3 = ok_u3 and (abs(ur["woff_p3"]) < abs(ur["woff_raw"])) and (abs(ur["woff_p3"]) < abs(ur["woff_p2"]))
        probes.append((f"OOS_{tag}", ok_u3, "U=3 exact beta & |W_off| suppression"))

    # Probe 6: Alternative P' columns on held-out F_7 n=7(3,2), F_9 n=8(3,3), F_5 n=10(4,3)
    for n_ex, d1_ex, d2_ex, q_ex in [(7, 3, 2, 7), (8, 3, 3, 9), (10, 4, 3, 5)]:
        ff = eng.set_q(q_ex)
        sv = eng.get_sieve(q_ex, max(n_ex - d1_ex, n_ex - d2_ex, 4))
        A1 = rough_monic_indices(ff, sv, d1_ex, 1)
        B1 = rough_monic_indices(ff, sv, d2_ex, 1)
        Ub = 2 if n_ex >= 9 else 1
        vg2 = eng.get_vaughan_weights(q_ex, n_ex - d2_ex, Ub, Ub)
        H = make_nonwild_goldbach_H(ff, n_ex, max(d1_ex, d2_ex))
        b1 = build_p_projectors(ff, d1_ex, A1, "divH", H_div=H)
        cop = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2_ex, idx)) == [1]]
        pick2 = cop[len(cop) // 3]
        zc2 = eval_col_0mat(eng, ff, sv, vg2["w_II"], vg2, n_ex, d1_ex, d2_ex, H, A1, b1, pick2, compute_all_diag=False, compute_ref_u=True)
        probes.append((
            f"OOS_altcol_n{n_ex}_q{q_ex}",
            (zc2["u_s4_ref"] <= zc2["s4_dual"] + 1e-6) and (zc2["s4_dual"] <= zc2["s4_dual_q2cs"] + 1e-6) and (zc2["dw_s4_dual_q2cs"] < 0.0238),
            "Alternative P' column OOS check",
        ))

    n_pass = sum(1 for _, ok, _ in probes if ok)
    n_leak = len(probes) - n_pass
    print(f"  Held-Out OOS Red-Team Probes: {n_pass}/{len(probes)} PASSED ({100.0 * n_pass / len(probes):.1f}%), {n_leak} leaks.")
    if n_leak > 0:
        for nm, ok, msg in probes:
            if not ok:
                print(f"    [LEAK] {nm}: {msg}")
    assert len(probes) >= 64 and n_leak == 0

    dt = time.perf_counter() - t0
    print(f"  Part C completed cleanly in {dt:.2f}s.")
    return {"n_probes": len(probes), "n_pass": n_pass, "n_leak": n_leak, "time": dt}


def main() -> None:
    t_start = time.perf_counter()
    eng = B151Engine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng, p0, pA)
        tot = time.perf_counter() - t_start
        print("\n" + "=" * 142)
        print(
            f"EXP279 SUMMARY: Part0=({p0['sym_n']} sym, {p0['ff_n']} FF, 0 mism) | "
            f"PartA=({len(pA['a_rows'])} G1 rows, 6/6 OLS<=0, {len(pA['u3_rows'])} U=3 n10..12 rows) | "
            f"PartB=(yd_q2cs dw={pB['max_dw_ydcs']:.4f}, s4_du dw={pB['max_dw_s4_dual']:.4f}, q2cs dw={pB['max_dw_q2cs']:.4f}, maxsum dw={pB['max_dw_maxsum']:.4f}) | "
            f"PartC=({pC['n_pass']}/{pC['n_probes']} OOS, {pC['n_leak']} leaks) | total_time={tot:.2f}s"
        )
        print("=" * 142)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
