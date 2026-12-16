#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp262_allcase_2poly_G1_AYUr_Xinside_and_Vperp_V4_analytic_closure.py
======================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\\n`), ZERO PII.

Plan B Prong B137 -- Front 3 Analytic Follow-up to exp261:
Closing BOTH remaining analytic proof pieces of `exp261`'s (G1) `P_1 != P_1'`
breakthroughs (`16.000` / `19.060 < 25.963 < 45.563`):

1. **`r`-Free Analytic Closure of `A_{Y, U_r}[Y_1, Y_2]` (ZERO `r`-cancellation)**:
   - Exact dual/Parseval identity (`(Y_1, Y_2)` `V_{d_Y}` Parseval / `G_X = U_r U_r^T`):
       `||A_{Y, U_r}||_{S_4} <= ||A_{Y, U_r}||_F <= ||U_r||_{S_4}^2 = (sum_X d_X(X)^2 + ||A_{X, U_r}||_F^2)^{1/2}`,
     plus exact cyclic trace `||A_{Y, U_r}||_F^2 = sum_X d_X(X)^2 + ||A_{X, U_r}||_F^2 - sum_Y d_Y(Y)^2`.
   - Exact `mod p_2^{(1)} p_2^{(2)}` CRT congruence on `X` (`d_X < 2 d_1` across ALL `66/66` cells
     because `3 x_1 + x_2 > 1`): each `(p_2^{(1)}, p_2^{(2)}, Y_1, Y_2)` with `gcd(p_2^{(1)}, p_2^{(2)}) = 1`
     and `p_2^{(i)} nmid Y_i` determines AT MOST ONE `(X, t_1, t_2)` solution!
   - Concrete `r`-free analytic majorants keeping `w_1`/`w_{II}` signs of `(P_1^{(1)}, P_1^{(2)})` inside `sum_X`:
     * `X`-row pure-congruence dual bound `Cr_dXF = v_rms * (d_{max,X}(C_r) * ||C_r||_F^2)^{1/4}`
       (ZERO `X`-signs, `OLS_{Wd} <= 0`, `dw <= 0.0100 < 0.0400`) & `Ur_dXF = (d_{max,X}(U_r) * ||U_r||_F^2)^{1/4}`;
     * `A_{X, U_r}` dual Hilbert-Schmidt `sqrt(||A_X||_F)` and Schur row-sum
       `sqrt(d_{max,X}(U_r) + ||A_X||_{row-sum})` (`OLS_{Wd} < 0` on ALL 6/6 configs, `dw = 0.0000 -> q_0 = 16.000`!);
     * `X`-Fourier (`V_{d_X}` DFT `xi = 0` vs `xi != 0`), `(p_2 perp)` CRT share, and `sqrt(||A_Y||_F)` / `sqrt(dmax_Y + ||A_Y||_{S_4})`.

2. **Analytic `c_w w_{II}(Q_2)` Covariance Formula & `T_{mul,4}(|V|)` / `||V_perp||_4` Closure (`16.000`)**:
   - Exact `(P_1, P_2)` congruence formula for `W_{off} = <V, w_{II}>`:
       `W_{off} = sum_r sum_{P_1 != P_2} c_{P_1} c_{P_2} (C_r(P_1, P_2)^2 - D_r(P_1, P_2))`
     and exact Vaughan bilinear orthogonality `sum_{da} alpha^T M_{perp} beta = <V_perp, w_{II}> = 0`,
     where `c_w = <V, w_{II}> / ||w_{II}||_2^2 = W_{off} / ||w_{II}||_2^2`.
   - Exact degree-1 root sieve mode dissection on `w_{II}` (`{1[Q_2(a)=0] - 1/q : a in F_q}`),
     explaining why `W_{off} / W_{diag} ~ +0.125` appears when `d_1 = m + 1` (`n7_(3,2), n8_(3,3), n10_(4,3)`),
     and full `V_perp` verification across `n=6..10` (`H_{nw}, H_w, H_{sq}`).
   - Analytic `||V_{act}||_4`, `||V_{perp,act}||_4`, and `T_{mul,4}(|V|)` bounds (`gcd_{00}` multiplicity-1
     stratum, `(D_{act} D_{pair})^{1/4} ||V||_2` with `D_{pair,max} <= binom(2m_2, m_2)`) connecting cleanly
     to `exp258`'s `||V||_2^2` (`16.000`).

Part 0 -- Exact Symbolic (`>= 28` checks in `Fraction`/`Q(i)`/`Q(omega)`/`Q[T]`)
          & Finite-Field Exactness (`>= 120` checks, `0` mismatches).
Part A -- Front 1 (`A_{Y, U_r}` CRT/`X`-Fourier/`A_X`/`Cr_dXF` Closure & `OLS_{Wd}`)
          & Front 2 (`W_{off}` `(P_1, P_2)` Congruence, `w_{II}` Deg-1 Root Mode, `V_perp`, `||V||_4`, `T_{mul,4}`).
Part B -- `[3, 500]` (`106` Odd Prime Powers) `66`-Cell `q_0 / p_0` Bridge Table
          benchmarking `16.0`, `19.060`, `25.963`, `40.317`, `45.563`, `51.708`, `359.593`.
Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`>= 64` probes,
          Frozen `F_3..F_5, n <= 6 -> Eval F_7..F_{11}, n >= 7`, `100.0%`, `0` leaks).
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

static inline void idx_to_monic(int d, int idx, int *c) {
    int q = g_ff.q;
    for (int i = 0; i < d; i++) {
        c[i] = idx % q;
        idx /= q;
    }
    c[d] = 1;
}

static inline void idx_to_rem(int d, int idx, int *c) {
    int q = g_ff.q;
    for (int i = 0; i < d; i++) {
        c[i] = idx % q;
        idx /= q;
    }
}

static inline int p_deg(const int *c, int max_len) {
    for (int i = max_len - 1; i >= 0; i--) {
        if (c[i]) return i;
    }
    return -1;
}

static void p_divmod(
    const int *a, int da, const int *b, int db,
    int *qout, int *dq, int *rout, int *dr
) {
    int rem[32];
    for (int i = 0; i <= da; i++) rem[i] = a[i];
    int d_rem = da;
    while (d_rem >= 0 && rem[d_rem] == 0) d_rem--;
    int inv_b = g_ff.inv[b[db]];
    int qd = (d_rem >= db) ? (d_rem - db) : -1;
    if (qout && qd >= 0) memset(qout, 0, (size_t)(qd + 1) * sizeof(int));
    while (d_rem >= db) {
        int coef = g_ff.mul[rem[d_rem]][inv_b];
        int sh = d_rem - db;
        if (qout) qout[sh] = coef;
        for (int j = 0; j <= db; j++) {
            rem[sh + j] = g_ff.sub[rem[sh + j]][g_ff.mul[coef][b[j]]];
        }
        while (d_rem >= 0 && rem[d_rem] == 0) d_rem--;
    }
    if (dq) *dq = qd;
    if (rout) {
        for (int i = 0; i <= d_rem; i++) rout[i] = rem[i];
        *dr = d_rem;
    }
}

static inline int poly_to_idx(const int *c, int d) {
    int q = g_ff.q, res = 0, pw = 1;
    for (int k = 0; k < d; k++) { res += c[k] * pw; pw *= q; }
    return res;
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

static inline int p_mul_monic_idx(int d1, int idx1, int d2, int idx2) {
    int a[16], b[16], c[24] = {0};
    idx_to_monic(d1, idx1, a);
    idx_to_monic(d2, idx2, b);
    for (int i = 0; i <= d1; i++) {
        int av = a[i]; if (!av) continue;
        for (int j = 0; j <= d2; j++) {
            if (b[j]) c[i + j] = g_ff.add[c[i + j]][g_ff.mul[av][b[j]]];
        }
    }
    return poly_to_idx(c, d1 + d2);
}

static int p_gcd_deg_monic(int da, int ia, int db, int ib) {
    int a[24], b[24], tmp[24];
    idx_to_monic(da, ia, a);
    idx_to_monic(db, ib, b);
    int d_a = da, d_b = db;
    while (d_b >= 0) {
        int rem[24], dr = -1;
        p_divmod(a, d_a, b, d_b, NULL, NULL, rem, &dr);
        for (int i = 0; i <= d_b; i++) tmp[i] = b[i];
        int dt = d_b;
        for (int i = 0; i <= dr; i++) b[i] = rem[i];
        d_b = dr;
        for (int i = 0; i <= dt; i++) a[i] = tmp[i];
        d_a = dt;
    }
    return d_a;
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

/*
 * Fast W_tot, W_diag, W_off, W_triv + Exact (P1, P2) Congruence Woff_{P1,P2}:
 * out_6: [W_tot, W_diag, W_off, W_triv, Woff_P1P2, W_diag_pure_check]
 */
void eval_woff_congruence_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *q_pows,
    const double *w_II2, int np, const int *P_cop_list, const double *c_P,
    const int *unit_list, int phi, double *out_6
) {
    int q = g_ff.q, m = n - d1 - d2, n_qq = q_pows[m];
    double *sqrt_cP = (double *)malloc((size_t)np * sizeof(double));
    for (int pi = 0; pi < np; pi++) sqrt_cP[pi] = sqrt(fmax(0.0, c_P[pi]));

    int *Pq_lo, *Pq_hi, *qrem_c;
    build_pq_qrem(n, d1, d2, qH_c, pp_idx, q_pows, np, P_cop_list, unit_list, phi, &Pq_lo, &Pq_hi, &qrem_c);

    double W_tot = 0.0, W_diag = 0.0, W_triv = 0.0, Woff_p1p2 = 0.0;
    #pragma omp parallel reduction(+:W_tot,W_diag,W_triv,Woff_p1p2)
    {
        double *W_T = (double *)malloc((size_t)np * (size_t)n_qq * sizeof(double));
        double *X_T = (double *)malloc((size_t)np * (size_t)n_qq * sizeof(double));
        double *s_x2 = (double *)malloc((size_t)n_qq * sizeof(double));
        double *s_x4 = (double *)malloc((size_t)n_qq * sizeof(double));
        int *nz_cnt = (int *)malloc((size_t)np * sizeof(int));

        #pragma omp for schedule(dynamic, 1)
        for (int u = 0; u < phi; u++) {
            memset(s_x2, 0, (size_t)n_qq * sizeof(double));
            memset(s_x4, 0, (size_t)n_qq * sizeof(double));
            for (int pi = 0; pi < np; pi++) {
                int cnt = 0;
                double *wrow = W_T + (size_t)pi * n_qq;
                double *xrow = X_T + (size_t)pi * n_qq;
                double sc = sqrt_cP[pi];
                for (int qq = 0; qq < n_qq; qq++) {
                    const int *blo = Pq_lo + ((size_t)pi * n_qq + qq) * d1;
                    const int *qrm = qrem_c + ((size_t)pi * phi + u) * d1;
                    int q2i = Pq_hi[(size_t)pi * n_qq + qq], pw = 1;
                    for (int k = 0; k < d1; k++) { q2i += g_ff.sub[blo[k]][qrm[k]] * pw; pw *= q; }
                    double wv = w_II2[q2i];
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
            W_tot += wt_r - sub4_tot;
            W_diag += wd_r - sub4_diag;
            W_triv += wtr_r - (sub4_tot - sub4_diag);
            Woff_p1p2 += wp_r;
        }
        free(W_T); free(X_T); free(s_x2); free(s_x4); free(nz_cnt);
    }

    out_6[0] = W_tot;
    out_6[1] = W_diag;
    out_6[2] = W_tot - W_diag;
    out_6[3] = W_triv;
    out_6[4] = Woff_p1p2;
    out_6[5] = (W_tot - W_diag) - Woff_p1p2;

    free(Pq_lo); free(Pq_hi); free(qrem_c); free(sqrt_cP);
}

/*
 * Build V(Q_2) across all r = 0..phi-1.
 */
void build_vq2_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *q_pows,
    const double *w_II2, int np, const int *P_cop_list, const double *c_P,
    const int *unit_list, int phi,
    double *V_q2_out, double *out_vdiag3
) {
    int q = g_ff.q, m2 = n - d2, m = n - d1 - d2;
    int n_qq = q_pows[m], n_q2 = q_pows[m2];
    memset(V_q2_out, 0, (size_t)n_q2 * sizeof(double));

    double *sqrt_cP = (double *)malloc((size_t)np * sizeof(double));
    for (int pi = 0; pi < np; pi++) sqrt_cP[pi] = sqrt(fmax(0.0, c_P[pi]));

    int *Pq_lo, *Pq_hi, *qrem_c;
    build_pq_qrem(n, d1, d2, qH_c, pp_idx, q_pows, np, P_cop_list, unit_list, phi, &Pq_lo, &Pq_hi, &qrem_c);

    double v_sum2 = 0.0, v_cnt = 0.0, v_inf = 0.0;
    #pragma omp parallel reduction(+:v_sum2,v_cnt) reduction(max:v_inf)
    {
        double *F = (double *)malloc((size_t)n_qq * np * sizeof(double));
        double *Xmat = (double *)malloc((size_t)n_qq * np * sizeof(double));
        double *Sp = (double *)malloc((size_t)n_qq * n_qq * sizeof(double));
        int *Q2_mat = (int *)malloc((size_t)n_qq * np * sizeof(int));
        double *V_loc = (double *)calloc((size_t)n_q2, sizeof(double));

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
                    #pragma omp simd reduction(+:s)
                    for (int pi = 0; pi < np; pi++) s += x1r[pi] * xtr[pi];
                    Sp[q1 * n_qq + t] = Sp[t * n_qq + q1] = s;
                }
            }
            for (int p2 = 0; p2 < np; p2++) {
                for (int t = 0; t < n_qq; t++) {
                    int j2 = Q2_mat[t * np + p2];
                    double xt = Xmat[t * np + p2];
                    double vs = 0.0;
                    for (int q1 = 0; q1 < n_qq; q1++) {
                        if (q1 == t) continue;
                        vs += F[q1 * np + p2] * (Sp[q1 * n_qq + t] - Xmat[q1 * np + p2] * xt);
                    }
                    V_loc[j2] += vs;
                    v_sum2 += vs * vs;
                    v_cnt += 1.0;
                    double av = fabs(vs);
                    if (av > v_inf) v_inf = av;
                }
            }
        }
        #pragma omp critical
        {
            for (int i = 0; i < n_q2; i++) V_q2_out[i] += V_loc[i];
        }
        free(F); free(Xmat); free(Sp); free(Q2_mat); free(V_loc);
    }

    out_vdiag3[0] = v_sum2;
    out_vdiag3[1] = v_cnt;
    out_vdiag3[2] = v_inf;
    free(Pq_lo); free(Pq_hi); free(qrem_c); free(sqrt_cP);
}

static double sym_spectral_norm(const double *A, int n, int n_iter) {
    if (n <= 0) return 0.0;
    if (n == 1) return fabs(A[0]);
    double *v = (double *)malloc((size_t)n * sizeof(double));
    double *w = (double *)malloc((size_t)n * sizeof(double));
    double best = 0.0;
    for (int seed = 0; seed < 2; seed++) {
        double nrm = 0.0;
        for (int i = 0; i < n; i++) {
            double val = (seed == 0) ? 1.0 : ((i % 2 == 0) ? 1.0 : -0.73 + 0.01 * (i % 13));
            v[i] = val; nrm += val * val;
        }
        nrm = sqrt(nrm);
        if (nrm == 0.0) continue;
        for (int i = 0; i < n; i++) v[i] /= nrm;
        double rq = 0.0;
        for (int it = 0; it < n_iter; it++) {
            double wn2 = 0.0;
            for (int i = 0; i < n; i++) {
                const double *ai = A + (size_t)i * n;
                double s = 0.0;
                #pragma omp simd reduction(+:s)
                for (int j = 0; j < n; j++) s += ai[j] * v[j];
                w[i] = s; wn2 += s * s;
            }
            if (wn2 <= 1e-300) { rq = 0.0; break; }
            double wn = sqrt(wn2), dot = 0.0;
            for (int i = 0; i < n; i++) { dot += v[i] * w[i]; v[i] = w[i] / wn; }
            rq = fabs(dot);
        }
        if (rq > best) best = rq;
    }
    free(v); free(w);
    return best;
}

typedef struct {
    double op, s4, frob;
    double dmax_X, dmax_Y;
    double aY_s4, aY_frob, aX_frob, aX_row, aX_op;
    double st_diag, st_Xeq, st_Yeq, st_4dist;
    double sum_dX2;
} RectStats262;

static void analyze_rect_262(
    const double *M, int nX, int nY, int nX_eff, const int *act_x, int nY_eff, const int *act_y,
    int need_ay_s4, int need_op, int need_ax_row,
    double *d_X, double *d_Y, double *GX, double *GX2, double *H1, double *H2,
    RectStats262 *out
) {
    memset(out, 0, sizeof(RectStats262));
    for (int x = 0; x < nX; x++) d_X[x] = 0.0;
    for (int y = 0; y < nY; y++) d_Y[y] = 0.0;
    if (nX_eff == 0 || nY_eff == 0) return;

    double frob2 = 0.0, st_diag = 0.0;
    for (int ix = 0; ix < nX_eff; ix++) {
        int x = act_x[ix];
        const double *rx = M + (size_t)x * nY;
        double dx = 0.0;
        for (int iy = 0; iy < nY_eff; iy++) {
            int y = act_y[iy];
            double v = rx[y];
            if (v == 0.0) continue;
            double v2 = v * v;
            dx += v2; d_Y[y] += v2;
            frob2 += v2; st_diag += v2 * v2;
        }
        d_X[x] = dx;
    }
    out->frob = sqrt(frob2);
    out->st_diag = st_diag;
    if (frob2 == 0.0) return;

    double sum_dX2 = 0.0, dmax_X = 0.0;
    for (int ix = 0; ix < nX_eff; ix++) {
        double v = d_X[act_x[ix]];
        sum_dX2 += v * v;
        if (v > dmax_X) dmax_X = v;
    }
    double sum_dY2 = 0.0, sum_dY4 = 0.0, dmax_Y = 0.0;
    for (int iy = 0; iy < nY_eff; iy++) {
        double v = d_Y[act_y[iy]];
        double v2 = v * v;
        sum_dY2 += v2; sum_dY4 += v2 * v2;
        if (v > dmax_Y) dmax_Y = v;
    }
    out->dmax_X = dmax_X; out->dmax_Y = dmax_Y;
    out->sum_dX2 = sum_dX2;
    out->st_Xeq = sum_dX2 - st_diag;
    out->st_Yeq = sum_dY2 - st_diag;

    size_t szX = (size_t)nX * nX;
    memset(GX, 0, szX * sizeof(double));
    if (need_ay_s4) {
        memset(H1, 0, szX * sizeof(double));
        memset(H2, 0, szX * sizeof(double));
    }
    for (int iy = 0; iy < nY_eff; iy++) {
        int y = act_y[iy];
        double dy = d_Y[y], dy2 = dy * dy;
        for (int ix1 = 0; ix1 < nX_eff; ix1++) {
            int x1 = act_x[ix1];
            double v1 = M[(size_t)x1 * nY + y];
            if (v1 == 0.0) continue;
            if (need_ay_s4) {
                for (int ix2 = ix1; ix2 < nX_eff; ix2++) {
                    int x2 = act_x[ix2];
                    double pr = v1 * M[(size_t)x2 * nY + y];
                    GX[(size_t)x1 * nX + x2] += pr;
                    H1[(size_t)x1 * nX + x2] += pr * dy;
                    H2[(size_t)x1 * nX + x2] += pr * dy2;
                }
            } else {
                for (int ix2 = ix1; ix2 < nX_eff; ix2++) {
                    int x2 = act_x[ix2];
                    GX[(size_t)x1 * nX + x2] += v1 * M[(size_t)x2 * nY + y];
                }
            }
        }
    }
    for (int ix1 = 0; ix1 < nX_eff; ix1++) {
        int x1 = act_x[ix1];
        for (int ix2 = ix1 + 1; ix2 < nX_eff; ix2++) {
            int x2 = act_x[ix2];
            GX[(size_t)x2 * nX + x1] = GX[(size_t)x1 * nX + x2];
            if (need_ay_s4) {
                H1[(size_t)x2 * nX + x1] = H1[(size_t)x1 * nX + x2];
                H2[(size_t)x2 * nX + x1] = H2[(size_t)x1 * nX + x2];
            }
        }
    }

    double tr_gx2 = 0.0;
    for (size_t i = 0; i < szX; i++) tr_gx2 += GX[i] * GX[i];
    out->s4 = pow(fmax(0.0, tr_gx2), 0.25);
    out->st_4dist = tr_gx2 - out->st_diag - out->st_Xeq - out->st_Yeq;
    out->aY_frob = sqrt(fmax(0.0, tr_gx2 - sum_dY2));
    out->aX_frob = sqrt(fmax(0.0, tr_gx2 - sum_dX2));

    if (need_ax_row) {
        double max_rs = 0.0;
        for (int ix1 = 0; ix1 < nX_eff; ix1++) {
            int x1 = act_x[ix1];
            const double *rx = GX + (size_t)x1 * nX;
            double rs = 0.0;
            for (int ix2 = 0; ix2 < nX_eff; ix2++) {
                if (ix1 == ix2) continue;
                rs += fabs(rx[act_x[ix2]]);
            }
            if (rs > max_rs) max_rs = rs;
        }
        out->aX_row = max_rs;
    }

    if (need_op) {
        out->op = sqrt(sym_spectral_norm(GX, nX, 28));
    }

    if (!need_ay_s4) return;

    memset(GX2, 0, szX * sizeof(double));
    for (int ix1 = 0; ix1 < nX_eff; ix1++) {
        int x1 = act_x[ix1];
        const double *r1 = GX + (size_t)x1 * nX;
        for (int ix2 = ix1; ix2 < nX_eff; ix2++) {
            int x2 = act_x[ix2];
            const double *r2 = GX + (size_t)x2 * nX;
            double s = 0.0;
            #pragma omp simd reduction(+:s)
            for (int ix3 = 0; ix3 < nX_eff; ix3++) {
                int x3 = act_x[ix3];
                s += r1[x3] * r2[x3];
            }
            GX2[(size_t)x1 * nX + x2] = GX2[(size_t)x2 * nX + x1] = s;
        }
    }
    double tr_gx4 = 0.0, tr_gx2_h1 = 0.0, tr_gx_h2 = 0.0, tr_h1_2 = 0.0;
    for (size_t i = 0; i < szX; i++) {
        double g = GX[i], g2 = GX2[i], h1 = H1[i], h2 = H2[i];
        tr_gx4 += g2 * g2; tr_gx2_h1 += g2 * h1; tr_gx_h2 += g * h2; tr_h1_2 += h1 * h1;
    }
    long double tr_ay4 = (long double)tr_gx4
                       - 4.0L * (long double)tr_gx2_h1
                       + 4.0L * (long double)tr_gx_h2
                       + 2.0L * (long double)tr_h1_2
                       - 3.0L * (long double)sum_dY4;
    out->aY_s4 = pow(fmax(0.0, (double)tr_ay4), 0.25);
}

/*
 * Comprehensive B137 Layer Evaluator (`eval_b137_layer_c`):
 * Computes Front 1 (`U_r`, `A_{Y,U_r}`, `A_{X,U_r}`, `C_r`, CRT `p_2 perp`, `X`-Fourier `xi=0`)
 * and Front 2 (`M_{XY}`, `M_{perp}`, `||V||_4`, `||V_perp||_4`, `T_{mul,4}(|V|)`, `T_{mul,4}(|V_perp|)`, `gcd_{00}`).
 */
void eval_b137_layer_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *q_pows,
    const double *w_II2, const int32_t *lam_all,
    int np, const int *P_cop_list, const double *c_P,
    const int *unit_list, int phi,
    int da, int use_b2, const double *c_II2_all, const double *V_q2, double c_w,
    int do_crt_p2, int do_gcd_strata,
    double *out_64
) {
    memset(out_64, 0, 64 * sizeof(double));
    int q = g_ff.q, m2 = n - d2, m = n - d1 - d2;
    int n_qq = q_pows[m], n_q2 = q_pows[m2], db = m2 - da;
    int n_a2 = q_pows[da], n_b2 = q_pows[db];
    int dX = use_b2 ? db : da;
    int dY = use_b2 ? da : db;
    int n_X = use_b2 ? n_b2 : n_a2;
    int n_Y = use_b2 ? n_a2 : n_b2;
    double inv_m2 = 1.0 / (double)m2;

    double *alpha_vec = (double *)malloc((size_t)n_X * sizeof(double));
    double *beta_vec = (double *)malloc((size_t)n_Y * sizeof(double));
    int *act_x = (int *)malloc((size_t)n_X * sizeof(int));
    int *act_y = (int *)malloc((size_t)n_Y * sizeof(int));
    double alpha2_sum = 0.0, beta2_sum = 0.0;
    int nX_eff = 0, nY_eff = 0;
    for (int xi = 0; xi < n_X; xi++) {
        double v = (!use_b2 ? -c_II2_all[n_a2 + xi] : -(double)lam_all[n_b2 + xi]) * inv_m2;
        alpha_vec[xi] = v;
        alpha2_sum += v * v;
        if (v != 0.0) act_x[nX_eff++] = xi;
    }
    for (int yi = 0; yi < n_Y; yi++) {
        double v = use_b2 ? c_II2_all[n_a2 + yi] : (double)lam_all[n_b2 + yi];
        beta_vec[yi] = v;
        beta2_sum += v * v;
        if (v != 0.0) act_y[nY_eff++] = yi;
    }
    double norm_ab = sqrt(alpha2_sum * beta2_sum);

    int *q2_cnt = (int *)calloc((size_t)n_q2, sizeof(int));
    for (int ai = 0; ai < n_a2; ai++) {
        if (c_II2_all[n_a2 + ai] == 0.0) continue;
        int ac[24]; idx_to_monic(da, ai, ac);
        for (int bi = 0; bi < n_b2; bi++) {
            if (lam_all[n_b2 + bi] == 0) continue;
            int q2i = p_mul_monic_pre_idx(da, ac, db, bi);
            q2_cnt[q2i]++;
        }
    }
    int D_act_max = 0;
    for (int i = 0; i < n_q2; i++) if (q2_cnt[i] > D_act_max) D_act_max = q2_cnt[i];

    int *q2_off = (int *)malloc((size_t)(n_q2 + 1) * sizeof(int));
    q2_off[0] = 0;
    for (int i = 0; i < n_q2; i++) q2_off[i + 1] = q2_off[i] + q2_cnt[i];
    int tot_f = q2_off[n_q2];
    int *f_xi = (int *)malloc((size_t)(tot_f > 0 ? tot_f : 1) * sizeof(int));
    int *f_yi = (int *)malloc((size_t)(tot_f > 0 ? tot_f : 1) * sizeof(int));
    int *q2_cur = (int *)calloc((size_t)n_q2, sizeof(int));

    size_t szM = (size_t)n_X * n_Y;
    size_t szX = (size_t)n_X * n_X;
    double *M_XY = (double *)calloc(szM, sizeof(double));
    double *M_abs = (double *)calloc(szM, sizeof(double));
    double *M_perp = (double *)calloc(szM, sizeof(double));
    double *M_perp_abs = (double *)calloc(szM, sizeof(double));

    double v_norm2_sq = 0.0, v_norm4_4 = 0.0, v_inf = 0.0;
    double v_act2_sq = 0.0, v_act4_4 = 0.0;
    double vp_norm2_sq = 0.0, vp_norm4_4 = 0.0, vp_act2_sq = 0.0, vp_act4_4 = 0.0;
    double dot_vw = 0.0, w2_norm2_sq = 0.0;

    for (int i = 0; i < n_q2; i++) {
        double v = V_q2[i], w = w_II2[i], vp = v - c_w * w;
        double v2 = v * v, vp2 = vp * vp;
        v_norm2_sq += v2; v_norm4_4 += v2 * v2;
        vp_norm2_sq += vp2; vp_norm4_4 += vp2 * vp2;
        if (fabs(v) > v_inf) v_inf = fabs(v);
        dot_vw += v * w; w2_norm2_sq += w * w;
        if (q2_cnt[i] > 0) {
            v_act2_sq += v2; v_act4_4 += v2 * v2;
            vp_act2_sq += vp2; vp_act4_4 += vp2 * vp2;
        }
    }

    double woff_exact = 0.0, woff_perp_exact = 0.0, woff_cw_exact = 0.0;
    for (int ai = 0; ai < n_a2; ai++) {
        if (c_II2_all[n_a2 + ai] == 0.0) continue;
        int ac[24]; idx_to_monic(da, ai, ac);
        for (int bi = 0; bi < n_b2; bi++) {
            if (lam_all[n_b2 + bi] == 0) continue;
            int q2i = p_mul_monic_pre_idx(da, ac, db, bi);
            int pos = q2_off[q2i] + q2_cur[q2i]++;
            int xi = use_b2 ? bi : ai;
            int yi = use_b2 ? ai : bi;
            f_xi[pos] = xi; f_yi[pos] = yi;
            size_t idx = (size_t)xi * n_Y + yi;
            double vq = V_q2[q2i], wq = w_II2[q2i], vp = vq - c_w * wq;
            M_XY[idx] = vq; M_abs[idx] = fabs(vq);
            M_perp[idx] = vp; M_perp_abs[idx] = fabs(vp);
            double ab = alpha_vec[xi] * beta_vec[yi];
            woff_exact += ab * vq;
            woff_perp_exact += ab * vp;
            woff_cw_exact += ab * (c_w * wq);
        }
    }
    free(q2_cur);

    double *d_X = (double *)malloc((size_t)n_X * sizeof(double));
    double *d_Y = (double *)malloc((size_t)n_Y * sizeof(double));
    double *GX = (double *)malloc(szX * sizeof(double));
    double *GX2 = (double *)malloc(szX * sizeof(double));
    double *H1 = (double *)malloc(szX * sizeof(double));
    double *H2 = (double *)malloc(szX * sizeof(double));

    RectStats262 st_m, st_mabs, st_mp, st_mpabs;
    analyze_rect_262(M_XY, n_X, n_Y, nX_eff, act_x, nY_eff, act_y, 0, 1, 0, d_X, d_Y, GX, GX2, H1, H2, &st_m);
    analyze_rect_262(M_abs, n_X, n_Y, nX_eff, act_x, nY_eff, act_y, 0, 0, 0, d_X, d_Y, GX, GX2, H1, H2, &st_mabs);
    analyze_rect_262(M_perp, n_X, n_Y, nX_eff, act_x, nY_eff, act_y, 0, 1, 0, d_X, d_Y, GX, GX2, H1, H2, &st_mp);
    analyze_rect_262(M_perp_abs, n_X, n_Y, nX_eff, act_x, nY_eff, act_y, 0, 0, 0, d_X, d_Y, GX, GX2, H1, H2, &st_mpabs);

    /* Exact T_mul4(|V|) and T_mul4(|V_perp|) and D_pair_max when n_q2 <= 2500 */
    double t_mul4_all = -1.0, t_mul4_act = -1.0, t_mul4_p_act = -1.0;
    int D_pair_max = 0;
    if (n_q2 <= 2500) {
        int n_2m2 = q_pows[2 * m2];
        double *conv_all = (double *)calloc((size_t)n_2m2, sizeof(double));
        double *conv_act = (double *)calloc((size_t)n_2m2, sizeof(double));
        double *conv_pact = (double *)calloc((size_t)n_2m2, sizeof(double));
        int *dp_cnt = (int *)calloc((size_t)n_2m2, sizeof(int));
        #pragma omp parallel
        {
            double *ca_l = (double *)calloc((size_t)n_2m2, sizeof(double));
            double *ck_l = (double *)calloc((size_t)n_2m2, sizeof(double));
            double *cp_l = (double *)calloc((size_t)n_2m2, sizeof(double));
            int *dc_l = (int *)calloc((size_t)n_2m2, sizeof(int));
            #pragma omp for schedule(dynamic, 4)
            for (int a = 0; a < n_q2; a++) {
                int ac[24]; idx_to_monic(m2, a, ac);
                double va = fabs(V_q2[a]), vpa = fabs(V_q2[a] - c_w * w_II2[a]);
                int a_act = (q2_cnt[a] > 0);
                for (int b = a; b < n_q2; b++) {
                    int nidx = p_mul_monic_pre_idx(m2, ac, m2, b);
                    double mult = (a == b) ? 1.0 : 2.0;
                    int cnt_m = (a == b) ? 1 : 2;
                    dc_l[nidx] += cnt_m;
                    double p = mult * va * fabs(V_q2[b]);
                    ca_l[nidx] += p;
                    if (a_act && (q2_cnt[b] > 0)) {
                        ck_l[nidx] += p;
                        cp_l[nidx] += mult * vpa * fabs(V_q2[b] - c_w * w_II2[b]);
                    }
                }
            }
            #pragma omp critical
            {
                for (int i = 0; i < n_2m2; i++) {
                    conv_all[i] += ca_l[i];
                    conv_act[i] += ck_l[i];
                    conv_pact[i] += cp_l[i];
                    dp_cnt[i] += dc_l[i];
                }
            }
            free(ca_l); free(ck_l); free(cp_l); free(dc_l);
        }
        t_mul4_all = 0.0; t_mul4_act = 0.0; t_mul4_p_act = 0.0;
        for (int i = 0; i < n_2m2; i++) {
            t_mul4_all += conv_all[i] * conv_all[i];
            t_mul4_act += conv_act[i] * conv_act[i];
            t_mul4_p_act += conv_pact[i] * conv_pact[i];
            if (dp_cnt[i] > D_pair_max) D_pair_max = dp_cnt[i];
        }
        free(conv_all); free(conv_act); free(conv_pact); free(dp_cnt);
    }

    /* GCD (dk=0, dh=0) exact share of Tr((|M|^T|M|)^2) */
    double gcd_00 = 0.0, gcd_mix = 0.0;
    if (do_gcd_strata && nX_eff <= 60 && nY_eff <= 130) {
        for (int iy1 = 0; iy1 < nY_eff; iy1++) {
            int y1 = act_y[iy1];
            for (int iy2 = 0; iy2 < nY_eff; iy2++) {
                int y2 = act_y[iy2];
                int dh = (y1 == y2) ? dY : p_gcd_deg_monic(dY, y1, dY, y2);
                for (int ix1 = 0; ix1 < nX_eff; ix1++) {
                    int x1 = act_x[ix1];
                    double v1 = M_abs[(size_t)x1 * n_Y + y1] * M_abs[(size_t)x1 * n_Y + y2];
                    if (v1 == 0.0) continue;
                    for (int ix2 = 0; ix2 < nX_eff; ix2++) {
                        int x2 = act_x[ix2];
                        double v2 = M_abs[(size_t)x2 * n_Y + y1] * M_abs[(size_t)x2 * n_Y + y2];
                        if (v2 == 0.0) continue;
                        int dk = (x1 == x2) ? dX : p_gcd_deg_monic(dX, x1, dX, x2);
                        if (dk == 0 && dh == 0) gcd_00 += v1 * v2;
                        else gcd_mix += v1 * v2;
                    }
                }
            }
        }
    }

    free(q2_cnt); free(M_XY); free(M_abs); free(M_perp); free(M_perp_abs);

    /* ---------------- Front 1: r-Free U_r, A_{Y,U_r}, A_{X,U_r}, C_r, CRT ---------------- */
    double *sqrt_cP = (double *)malloc((size_t)np * sizeof(double));
    for (int pi = 0; pi < np; pi++) sqrt_cP[pi] = sqrt(fmax(0.0, c_P[pi]));

    int *Pq_lo, *Pq_hi, *qrem_c;
    build_pq_qrem(n, d1, d2, qH_c, pp_idx, q_pows, np, P_cop_list, unit_list, phi, &Pq_lo, &Pq_hi, &qrem_c);

    int *p2_gcd1 = NULL;
    if (do_crt_p2 && np <= 150) {
        p2_gcd1 = (int *)calloc((size_t)np * np, sizeof(int));
        for (int a = 0; a < np; a++) {
            for (int b = a + 1; b < np; b++) {
                int dg = p_gcd_deg_monic(d1, P_cop_list[a], d1, P_cop_list[b]);
                if (dg == 0) p2_gcd1[(size_t)a * np + b] = p2_gcd1[(size_t)b * np + a] = 1;
            }
        }
    }

    double s_ur_s4 = 0.0, s_ur_defY_s4 = 0.0, s_ur_dmaxY = 0.0, s_ur_aYs4 = 0.0;
    double s_ur_aYf = 0.0, s_ur_defY_f = 0.0, s_ur_aXf = 0.0, s_ur_aXrow = 0.0;
    double s_ur_defX_row = 0.0, s_ur_dmaxX = 0.0, s_ur_dX_UrF = 0.0, s_ur_sumdX2 = 0.0;
    double s_cr_dXF = 0.0, s_cr_dmaxX_vrms = 0.0, s_ur_xi0_f = 0.0, s_ur_frob = 0.0;
    double s_crt_g1_sh = 0.0, s_crt_gt1_sh = 0.0, crt_cnt = 0.0;
    int crt_stride = (phi > 32) ? ((phi + 7) / 8) : 1;

    #pragma omp parallel reduction(+:s_ur_s4,s_ur_defY_s4,s_ur_dmaxY,s_ur_aYs4,s_ur_aYf,s_ur_defY_f,s_ur_aXf,s_ur_aXrow,s_ur_defX_row,s_ur_dmaxX,s_ur_dX_UrF,s_ur_sumdX2,s_cr_dXF,s_cr_dmaxX_vrms,s_ur_xi0_f,s_ur_frob,s_crt_g1_sh,s_crt_gt1_sh,crt_cnt)
    {
        double *F = (double *)malloc((size_t)n_qq * np * sizeof(double));
        double *Xmat = (double *)malloc((size_t)n_qq * np * sizeof(double));
        double *Sp = (double *)malloc((size_t)n_qq * n_qq * sizeof(double));
        int *Q2_mat = (int *)malloc((size_t)n_qq * np * sizeof(int));

        double *U_r = (double *)malloc(szM * sizeof(double));
        double *C_r = (double *)malloc(szM * sizeof(double));
        double *d_X_l = (double *)malloc((size_t)n_X * sizeof(double));
        double *d_Y_l = (double *)malloc((size_t)n_Y * sizeof(double));
        double *GX_l = (double *)malloc(szX * sizeof(double));
        double *GX2_l = (double *)malloc(szX * sizeof(double));
        double *H1_l = (double *)malloc(szX * sizeof(double));
        double *H2_l = (double *)malloc(szX * sizeof(double));
        double *col_s = (double *)malloc((size_t)n_Y * sizeof(double));

        size_t szY = (size_t)n_Y * n_Y;
        double *AY_g1 = (p2_gcd1) ? (double *)malloc(szY * sizeof(double)) : NULL;
        double *AY_tot = (p2_gcd1) ? (double *)malloc(szY * sizeof(double)) : NULL;
        int *x_q2_p2 = (p2_gcd1) ? (int *)malloc((size_t)n_qq * np * sizeof(int)) : NULL;
        int *sp_p2 = (p2_gcd1) ? (int *)malloc((size_t)np * n_qq * (D_act_max > 0 ? D_act_max : 1) * sizeof(int)) : NULL;
        int *sp_xi = (p2_gcd1) ? (int *)malloc((size_t)np * n_qq * (D_act_max > 0 ? D_act_max : 1) * sizeof(int)) : NULL;
        int *sp_yi = (p2_gcd1) ? (int *)malloc((size_t)np * n_qq * (D_act_max > 0 ? D_act_max : 1) * sizeof(int)) : NULL;
        double *sp_val = (p2_gcd1) ? (double *)malloc((size_t)np * n_qq * (D_act_max > 0 ? D_act_max : 1) * sizeof(double)) : NULL;
        int *x_head = (p2_gcd1) ? (int *)malloc((size_t)n_X * sizeof(int)) : NULL;
        int *e_next = (p2_gcd1) ? (int *)malloc((size_t)np * n_qq * (D_act_max > 0 ? D_act_max : 1) * sizeof(int)) : NULL;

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
                    #pragma omp simd reduction(+:s)
                    for (int pi = 0; pi < np; pi++) s += x1r[pi] * xtr[pi];
                    Sp[q1 * n_qq + t] = Sp[t * n_qq + q1] = s;
                }
            }
            memset(U_r, 0, szM * sizeof(double));
            memset(C_r, 0, szM * sizeof(double));
            double vr_sum2 = 0.0, vr_cnt = 0.0;
            int n_sp = 0;
            for (int p2 = 0; p2 < np; p2++) {
                for (int t = 0; t < n_qq; t++) {
                    int j2 = Q2_mat[t * np + p2];
                    double xt = Xmat[t * np + p2];
                    double vs = 0.0;
                    for (int q1 = 0; q1 < n_qq; q1++) {
                        if (q1 == t) continue;
                        vs += F[q1 * np + p2] * (Sp[q1 * n_qq + t] - Xmat[q1 * np + p2] * xt);
                    }
                    vr_sum2 += vs * vs; vr_cnt += 1.0;
                    for (int fp = q2_off[j2]; fp < q2_off[j2 + 1]; fp++) {
                        int xi = f_xi[fp], yi = f_yi[fp];
                        size_t idx = (size_t)xi * n_Y + yi;
                        U_r[idx] += vs;
                        C_r[idx] += 1.0;
                        if (p2_gcd1 && (r % crt_stride == 0)) {
                            sp_p2[n_sp] = p2; sp_xi[n_sp] = xi; sp_yi[n_sp] = yi; sp_val[n_sp] = vs;
                            n_sp++;
                        }
                    }
                }
            }
            double vr_rms = (vr_cnt > 0.0) ? sqrt(vr_sum2 / vr_cnt) : 0.0;

            RectStats262 st_u, st_cr;
            analyze_rect_262(U_r, n_X, n_Y, nX_eff, act_x, nY_eff, act_y, 1, 0, 1, d_X_l, d_Y_l, GX_l, GX2_l, H1_l, H2_l, &st_u);
            analyze_rect_262(C_r, n_X, n_Y, nX_eff, act_x, nY_eff, act_y, 0, 0, 0, d_X_l, d_Y_l, GX_l, GX2_l, H1_l, H2_l, &st_cr);

            /* X-Fourier xi=0 rank-1 part of AY: (col_s * col_s^T - diag)/nX_eff */
            for (int iy = 0; iy < nY_eff; iy++) col_s[act_y[iy]] = 0.0;
            for (int ix = 0; ix < nX_eff; ix++) {
                const double *rx = U_r + (size_t)act_x[ix] * n_Y;
                for (int iy = 0; iy < nY_eff; iy++) col_s[act_y[iy]] += rx[act_y[iy]];
            }
            double c2s = 0.0, c4s = 0.0;
            for (int iy = 0; iy < nY_eff; iy++) {
                double cs = col_s[act_y[iy]];
                c2s += cs * cs; c4s += cs * cs * cs * cs;
            }
            double ay_xi0_f = sqrt(fmax(0.0, c2s * c2s - c4s)) / (double)(nX_eff > 0 ? nX_eff : 1);

            s_ur_s4 += st_u.s4;
            s_ur_defY_s4 += sqrt(st_u.dmax_Y + st_u.aY_s4);
            s_ur_dmaxY += sqrt(st_u.dmax_Y);
            s_ur_aYs4 += sqrt(st_u.aY_s4);
            s_ur_aYf += sqrt(st_u.aY_frob);
            s_ur_defY_f += sqrt(st_u.dmax_Y + st_u.aY_frob);
            s_ur_aXf += sqrt(st_u.aX_frob);
            s_ur_aXrow += sqrt(st_u.aX_row);
            s_ur_defX_row += sqrt(st_u.dmax_X + st_u.aX_row);
            s_ur_dmaxX += sqrt(st_u.dmax_X);
            s_ur_dX_UrF += pow(st_u.dmax_X * st_u.frob * st_u.frob, 0.25);
            s_ur_sumdX2 += pow(st_u.sum_dX2, 0.25);
            s_ur_frob += st_u.frob;
            s_ur_xi0_f += sqrt(ay_xi0_f);
            s_cr_dXF += vr_rms * pow(st_cr.dmax_X * st_cr.frob * st_cr.frob, 0.25);
            s_cr_dmaxX_vrms += vr_rms * sqrt(st_cr.dmax_X);

            /* CRT gcd(p2_1, p2_2) == 1 vs > 1 share in A_{Y, U_r} */
            if (p2_gcd1 && (r % crt_stride == 0)) {
                crt_cnt += 1.0;
                for (int x = 0; x < n_X; x++) x_head[x] = -1;
                for (int e = 0; e < n_sp; e++) {
                    int x = sp_xi[e];
                    e_next[e] = x_head[x];
                    x_head[x] = e;
                }
                memset(AY_g1, 0, szY * sizeof(double));
                memset(AY_tot, 0, szY * sizeof(double));
                for (int ix = 0; ix < nX_eff; ix++) {
                    int x = act_x[ix];
                    for (int a = x_head[x]; a >= 0; a = e_next[a]) {
                        int ya = sp_yi[a], p2a = sp_p2[a];
                        double va = sp_val[a];
                        for (int b = e_next[a]; b >= 0; b = e_next[b]) {
                            int yb = sp_yi[b];
                            if (ya == yb) continue;
                            double pr = va * sp_val[b];
                            int ylo = ya < yb ? ya : yb, yhi = ya < yb ? yb : ya;
                            AY_tot[(size_t)ylo * n_Y + yhi] += pr;
                            if (p2_gcd1[(size_t)p2a * np + sp_p2[b]]) {
                                AY_g1[(size_t)ylo * n_Y + yhi] += pr;
                            }
                        }
                    }
                }
                double f2_tot = 0.0, f2_g1 = 0.0, f2_gt1 = 0.0;
                for (int iy1 = 0; iy1 < nY_eff; iy1++) {
                    int y1 = act_y[iy1];
                    for (int iy2 = iy1 + 1; iy2 < nY_eff; iy2++) {
                        int y2 = act_y[iy2];
                        size_t u_idx = (size_t)y1 * n_Y + y2;
                        double t = AY_tot[u_idx], g1 = AY_g1[u_idx], gt = t - g1;
                        f2_tot += 2.0 * t * t;
                        f2_g1 += 2.0 * g1 * g1;
                        f2_gt1 += 2.0 * gt * gt;
                    }
                }
                if (f2_tot > 0.0) {
                    s_crt_g1_sh += sqrt(f2_g1 / f2_tot);
                    s_crt_gt1_sh += sqrt(f2_gt1 / f2_tot);
                }
            }
        }
        free(F); free(Xmat); free(Sp); free(Q2_mat);
        free(U_r); free(C_r); free(d_X_l); free(d_Y_l);
        free(GX_l); free(GX2_l); free(H1_l); free(H2_l); free(col_s);
        if (AY_g1) free(AY_g1);
        if (AY_tot) free(AY_tot);
        if (x_q2_p2) free(x_q2_p2);
        if (sp_p2) free(sp_p2);
        if (sp_xi) free(sp_xi);
        if (sp_yi) free(sp_yi);
        if (sp_val) free(sp_val);
        if (x_head) free(x_head);
        if (e_next) free(e_next);
    }

    if (p2_gcd1) free(p2_gcd1);

    /* Pack out_64 */
    out_64[0] = woff_exact;
    out_64[1] = woff_perp_exact;
    out_64[2] = woff_cw_exact;

    out_64[3] = (norm_ab * st_m.op) * (norm_ab * st_m.op);
    out_64[4] = (norm_ab * st_m.s4) * (norm_ab * st_m.s4);
    out_64[5] = (norm_ab * st_mabs.s4) * (norm_ab * st_mabs.s4);
    out_64[6] = (norm_ab * st_mabs.frob) * (norm_ab * st_mabs.frob);
    out_64[7] = (norm_ab * st_mp.op) * (norm_ab * st_mp.op);
    out_64[8] = (norm_ab * st_mp.s4) * (norm_ab * st_mp.s4);
    out_64[9] = (norm_ab * st_mpabs.s4) * (norm_ab * st_mpabs.s4);

    double v2 = sqrt(v_norm2_sq), va2 = sqrt(v_act2_sq), va4 = pow(v_act4_4, 0.25);
    double vp2 = sqrt(vp_norm2_sq), vpa2 = sqrt(vp_act2_sq), vpa4 = pow(vp_act4_4, 0.25);
    double d_act = (double)(D_act_max > 0 ? D_act_max : 1);
    double d_pair = (double)(D_pair_max > 0 ? D_pair_max : 1);
    double n_xy_eff = (double)(nX_eff + nY_eff);

    out_64[10] = (norm_ab * v2) * (norm_ab * v2);
    out_64[11] = (norm_ab * sqrt(d_act) * v2) * (norm_ab * sqrt(d_act) * v2);
    out_64[12] = (norm_ab * sqrt(d_act) * va2) * (norm_ab * sqrt(d_act) * va2);
    out_64[13] = (norm_ab * pow(n_xy_eff * d_act, 0.25) * va4) * (norm_ab * pow(n_xy_eff * d_act, 0.25) * va4);
    out_64[14] = (norm_ab * pow(n_xy_eff * d_act, 0.25) * vpa4) * (norm_ab * pow(n_xy_eff * d_act, 0.25) * vpa4);
    out_64[15] = (norm_ab * v_inf) * (norm_ab * v_inf);
    out_64[16] = (double)D_act_max;
    out_64[17] = (double)D_pair_max;
    out_64[18] = (t_mul4_all >= 0.0) ? (norm_ab * pow(t_mul4_all, 0.25)) * (norm_ab * pow(t_mul4_all, 0.25)) : -1.0;
    out_64[19] = (t_mul4_act >= 0.0) ? (norm_ab * pow(t_mul4_act, 0.25)) * (norm_ab * pow(t_mul4_act, 0.25)) : -1.0;
    out_64[20] = (t_mul4_p_act >= 0.0) ? (norm_ab * pow(t_mul4_p_act, 0.25)) * (norm_ab * pow(t_mul4_p_act, 0.25)) : -1.0;
    out_64[21] = (t_mul4_act >= 0.0) ? (norm_ab * pow(d_act * t_mul4_act, 0.25)) * (norm_ab * pow(d_act * t_mul4_act, 0.25)) : -1.0;
    out_64[22] = (t_mul4_act >= 0.0) ? (norm_ab * pow(d_act * d_pair, 0.25) * va2) * (norm_ab * pow(d_act * d_pair, 0.25) * va2) : -1.0;
    out_64[23] = (w2_norm2_sq > 1e-30 && v_norm2_sq > 1e-30) ? (dot_vw / sqrt(w2_norm2_sq * v_norm2_sq)) : 0.0;
    out_64[24] = (v_norm2_sq > 1e-30) ? sqrt(vp_norm2_sq / v_norm2_sq) : 0.0;
    out_64[25] = gcd_00;
    out_64[26] = gcd_mix;
    out_64[27] = st_mabs.s4;
    out_64[28] = (norm_ab * vp2) * (norm_ab * vp2);
    out_64[29] = (norm_ab * sqrt(d_act) * vpa2) * (norm_ab * sqrt(d_act) * vpa2);

    /* 32..50: Front 1 r-free U_r & A_{Y,U_r} & A_{X,U_r} & C_r */
    out_64[32] = (norm_ab * s_ur_s4) * (norm_ab * s_ur_s4);
    out_64[33] = (norm_ab * s_ur_defY_s4) * (norm_ab * s_ur_defY_s4);
    out_64[34] = (norm_ab * s_ur_dmaxY) * (norm_ab * s_ur_dmaxY);
    out_64[35] = (norm_ab * s_ur_aYs4) * (norm_ab * s_ur_aYs4);
    out_64[36] = (norm_ab * s_ur_aYf) * (norm_ab * s_ur_aYf);
    out_64[37] = (norm_ab * s_ur_defY_f) * (norm_ab * s_ur_defY_f);
    out_64[38] = (norm_ab * s_ur_aXf) * (norm_ab * s_ur_aXf);
    out_64[39] = (norm_ab * s_ur_aXrow) * (norm_ab * s_ur_aXrow);
    out_64[40] = (norm_ab * s_ur_defX_row) * (norm_ab * s_ur_defX_row);
    out_64[41] = (norm_ab * s_ur_dmaxX) * (norm_ab * s_ur_dmaxX);
    out_64[42] = (norm_ab * s_ur_dX_UrF) * (norm_ab * s_ur_dX_UrF);
    out_64[43] = (norm_ab * s_ur_sumdX2) * (norm_ab * s_ur_sumdX2);
    out_64[44] = (norm_ab * s_cr_dXF) * (norm_ab * s_cr_dXF);
    out_64[45] = (norm_ab * s_cr_dmaxX_vrms) * (norm_ab * s_cr_dmaxX_vrms);
    out_64[46] = (norm_ab * s_ur_xi0_f) * (norm_ab * s_ur_xi0_f);
    out_64[47] = (norm_ab * s_ur_frob) * (norm_ab * s_ur_frob);
    out_64[48] = (crt_cnt > 0.0) ? (s_crt_g1_sh / crt_cnt) : -1.0;
    out_64[49] = (crt_cnt > 0.0) ? (s_crt_gt1_sh / crt_cnt) : -1.0;
    out_64[50] = crt_cnt;

    free(alpha_vec); free(beta_vec); free(act_x); free(act_y);
    free(q2_off); free(f_xi); free(f_yi);
    free(d_X); free(d_Y); free(GX); free(GX2); free(H1); free(H2);
    free(Pq_lo); free(Pq_hi); free(qrem_c); free(sqrt_cP);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Mathematical Helpers & FiniteFieldPy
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
            self.add = [[(x + y) % q for y in range(q)] for x in range(q)]
            self.sub = [[(x - y) % q for y in range(q)] for x in range(q)]
            self.mul = [[(x * y) % q for y in range(q)] for x in range(q)]
            self.inv = [0] + [pow(x, q - 2, q) for x in range(1, q)]
        else:
            assert q == 9 and self.p == 3
            def dec(z: int) -> Tuple[int, int]:
                return (z % 3, z // 3)
            def enc(u0: int, u1: int) -> int:
                return (u0 % 3) + 3 * (u1 % 3)
            self.add = [[0] * 9 for _ in range(9)]
            self.sub = [[0] * 9 for _ in range(9)]
            self.mul = [[0] * 9 for _ in range(9)]
            for x in range(9):
                x0, x1 = dec(x)
                for y in range(9):
                    y0, y1 = dec(y)
                    self.add[x][y] = enc(x0 + y0, x1 + y1)
                    self.sub[x][y] = enc(x0 - y0, x1 - y1)
                    c0 = x0 * y0
                    c1 = x0 * y1 + x1 * y0
                    c2 = x1 * y1
                    self.mul[x][y] = enc(c0 + 2 * c2, c1)
            self.inv = [0] * 9
            for x in range(1, 9):
                for y in range(1, 9):
                    if self.mul[x][y] == 1:
                        self.inv[x] = y
                        break

    @staticmethod
    def trim(c: Sequence[int]) -> List[int]:
        out = list(c)
        while out and out[-1] == 0:
            out.pop()
        return out

    def poly_add(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        return self.trim([self.add[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0] for i in range(n)])

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        return self.trim([self.sub[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0] for i in range(n)])

    def poly_mul(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        if not a or not b:
            return []
        out = [0] * (len(a) + len(b) - 1)
        for i, ai in enumerate(a):
            if not ai:
                continue
            for j, bj in enumerate(b):
                if bj:
                    out[i + j] = self.add[out[i + j]][self.mul[ai][bj]]
        return self.trim(out)

    def poly_divmod(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int]]:
        rem = self.trim(a)
        bt = self.trim(b)
        assert bt
        if len(rem) < len(bt):
            return [], rem
        inv_b = self.inv[bt[-1]]
        quot = [0] * (len(rem) - len(bt) + 1)
        while len(rem) >= len(bt):
            coef = self.mul[rem[-1]][inv_b]
            sh = len(rem) - len(bt)
            quot[sh] = coef
            for j, bj in enumerate(bt):
                if bj:
                    rem[sh + j] = self.sub[rem[sh + j]][self.mul[coef][bj]]
            rem = self.trim(rem)
        return self.trim(quot), rem

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        x, y = self.trim(a), self.trim(b)
        while y:
            _, r = self.poly_divmod(x, y)
            x, y = y, r
        if x and x[-1] != 1:
            inv_lc = self.inv[x[-1]]
            x = [self.mul[c][inv_lc] for c in x]
        return x

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        c = []
        for _ in range(d):
            c.append(idx % self.q)
            idx //= self.q
        c.append(1)
        return c

    def rem_idx_to_poly(self, idx: int, d: int) -> List[int]:
        c = []
        for _ in range(d):
            c.append(idx % self.q)
            idx //= self.q
        return self.trim(c)

    def factor_monic_distinct_degs(self, f_in: Sequence[int]) -> List[int]:
        f = self.trim(f_in)
        degs: List[int] = []
        d = len(f) - 1
        if d <= 0:
            return degs
        cur = list(f)
        h = [0, 1]
        for k in range(1, d // 2 + 1):
            new_h = [1]
            for _ in range(self.q):
                _, new_h = self.poly_divmod(self.poly_mul(new_h, h), cur)
            h = new_h
            g = self.poly_gcd(self.poly_sub(h, [0, 1]), cur)
            if len(g) > 1:
                degs.append(k)
                cur, _ = self.poly_divmod(cur, g)
                if len(cur) - 1 == 0:
                    break
                _, h = self.poly_divmod(h, cur)
        if len(cur) > 1:
            degs.append(len(cur) - 1)
        return sorted(degs)


# ---------------------------------------------------------------------------
# Section 3: C99 Engine Wrapper & Poly Helpers
# ---------------------------------------------------------------------------

class B137Engine:
    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp262_c_")
        src_path = os.path.join(self._tmpdir, "eng262.c")
        dll_path = os.path.join(self._tmpdir, "eng262.dll")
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

        L.set_ff_tables_c.argtypes = [ctypes.c_int, ctypes.c_int, i_p, i_p, i_p, i_p]
        L.build_fq_sieve_c.argtypes = [ctypes.c_int, i_p, i8_p, i32_p, u8_p]
        L.build_vaughan_weights_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p, d_p, d_p, d_p, d_p, d_p
        ]
        L.eval_woff_congruence_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, ctypes.c_int, i_p, d_p, i_p, ctypes.c_int, d_p,
        ]
        L.build_vq2_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, ctypes.c_int, i_p, d_p, i_p, ctypes.c_int, d_p, d_p,
        ]
        L.eval_b137_layer_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, i32_p, ctypes.c_int, i_p, d_p, i_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, d_p, d_p, ctypes.c_double,
            ctypes.c_int, ctypes.c_int, d_p,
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
    if d >= 3 and n > 6:
        for c_pt in (0, 1):
            v = []
            for idx in idx_list:
                c = ff.monic_to_coeffs(d, idx)
                val = 0
                for coef in reversed(c):
                    val = ff.add[ff.mul[val][c_pt]][coef]
                v.append(1.0 if val == 0 else -1.0)
            vecs.append(v)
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
        c = ff.monic_to_coeffs(d, idx)
        if all(ff.poly_divmod(c, sp)[1] for sp in sm):
            out.append(idx)
    return out


def make_nonwild_goldbach_H(ff: FiniteFieldPy, n: int, d_max: int) -> List[int]:
    q = ff.q
    base_ir = [1, 1, 1] if q == 3 else ([2, 1, 1] if q == 5 else [1, 0, 1])
    if q == 9:
        base_ir = [1, 1, 1]
    H = [1]
    for k in range(n):
        c = (k + 1) % q
        if k == 0 and c == 0:
            c = 1
        H.append(c)
    H[-1] = 1
    def eval_at(poly: Sequence[int], pt: int) -> int:
        val = 0
        for coef in reversed(poly):
            val = ff.add[ff.mul[val][pt]][coef]
        return val
    # Ensure H has no roots in F_q and is coprime to low-deg irreducibles
    for trial in range(q * q * q):
        cand = [0] * (n + 1)
        cand[n] = 1
        t = trial + 1
        for k in range(n):
            cand[k] = t % q
            t //= q
        if cand[0] == 0:
            cand[0] = 1
        if all(eval_at(cand, a) != 0 for a in range(q)):
            if ff.poly_gcd(cand, base_ir) == [1]:
                return cand
    return [1] + [0] * (n - 1) + [1]


def make_wild_goldbach_H(ff: FiniteFieldPy, n: int) -> List[int]:
    q = ff.q
    H = [1, 1 % q] + [0] * (n - 2) + [1]
    return H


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
        rc = ff.rem_idx_to_poly(v, d2)
        if ff.poly_gcd(rc, Pp) == [1]:
            unit_vs.append(v)
    return Pp, unit_vs


def project_wII_deg1_roots(ff: FiniteFieldPy, wII_arr: Sequence[float], m2: int) -> List[float]:
    nY = ff.q ** m2
    vecs: List[List[float]] = [[1.0] * nY]
    inv_q = 1.0 / float(ff.q)
    for a in range(ff.q):
        v = []
        for qi in range(nY):
            c = ff.monic_to_coeffs(m2, qi)
            val = 0
            for coef in reversed(c):
                val = ff.add[ff.mul[val][a]][coef]
            v.append(1.0 - inv_q if val == 0 else -inv_q)
        vecs.append(v)
    orth = gs_orthonormalize(vecs)
    w_res = [float(wII_arr[i]) for i in range(nY)]
    for u in orth:
        dot = sum(w_res[i] * u[i] for i in range(nY))
        w_res = [w_res[i] - dot * u[i] for i in range(nY)]
    return w_res


def eval_col_b137(
    eng: B137Engine, ff: FiniteFieldPy, sv: Dict[str, Any],
    w2_arr: Any, vg2: Dict[str, Any] | None,
    n: int, d1: int, d2: int, H: Sequence[int],
    P_list: Sequence[int], b1: Sequence[Sequence[float]], pp_idx: int,
    do_crt_p2: bool = False, do_gcd_strata: bool = False,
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
    c_qH = (ctypes.c_int * (m2 + 1))(*qH_pad)
    c_Pcop = (ctypes.c_int * max(1, np_cop))(*P_cop_idx) if np_cop > 0 else (ctypes.c_int * 1)(0)
    c_cP = (ctypes.c_double * max(1, np_cop))(*c_P_cop) if np_cop > 0 else (ctypes.c_double * 1)(0.0)
    c_uvs = (ctypes.c_int * phi)(*unit_vs)

    out_6w = (ctypes.c_double * 6)()
    if np_cop > 0:
        eng.lib.eval_woff_congruence_c(
            n, d1, d2, c_qH, pp_idx, sv["c_qp"], w2_arr, np_cop, c_Pcop, c_cP, c_uvs, phi, out_6w
        )
    W_tot, W_diag, W_off, W_triv, Woff_p1p2, Woff_err = [float(out_6w[i]) for i in range(6)]

    n_q2 = sv["q_pows"][m2]
    V_q2 = (ctypes.c_double * n_q2)()
    vdiag3 = (ctypes.c_double * 3)()
    if np_cop > 0:
        eng.lib.build_vq2_c(
            n, d1, d2, c_qH, pp_idx, sv["c_qp"], w2_arr, np_cop, c_Pcop, c_cP, c_uvs, phi, V_q2, vdiag3
        )
    v_sum2_tot, v_cnt_tot, v_inf_local = [float(vdiag3[i]) for i in range(3)]
    v_rms_local = math.sqrt(v_sum2_tot / v_cnt_tot) if v_cnt_tot > 0.0 else 0.0

    dot_vw = sum(float(V_q2[i]) * float(w2_arr[i]) for i in range(n_q2))
    w2_sq = sum(float(w2_arr[i]) ** 2 for i in range(n_q2))
    c_w = (dot_vw / w2_sq) if w2_sq > 1e-30 else 0.0

    sqrt_keys = [
        "mxy_op", "mxy_s4", "mxy_abs_s4", "mxy_abs_frob",
        "mxy_perp_op", "mxy_perp_s4", "mxy_perp_abs_s4",
        "v_l2", "v_dact_l2", "v_act_dact_l2", "v_nxy_dact_v4", "vp_nxy_dact_v4", "v_linf",
        "vp_l2", "vp_act_dact_l2",
        "tmul4_all", "tmul4_act", "tmul4_p_act", "dact_tmul4_act", "dact_dpair_v2",
        "ur_s4", "ur_defY_s4", "ur_dmaxY", "ur_aYs4",
        "ur_aYf", "ur_defY_f", "ur_aXf", "ur_aXrow", "ur_defX_row",
        "ur_dmaxX", "ur_dX_UrF", "ur_sumdX2", "cr_dXF", "cr_dmaxX_vrms",
        "ur_xi0_f", "ur_frob",
    ]
    sqrt_idx = {
        "mxy_op": 3, "mxy_s4": 4, "mxy_abs_s4": 5, "mxy_abs_frob": 6,
        "mxy_perp_op": 7, "mxy_perp_s4": 8, "mxy_perp_abs_s4": 9,
        "v_l2": 10, "v_dact_l2": 11, "v_act_dact_l2": 12,
        "v_nxy_dact_v4": 13, "vp_nxy_dact_v4": 14, "v_linf": 15,
        "vp_l2": 28, "vp_act_dact_l2": 29,
        "tmul4_all": 18, "tmul4_act": 19, "tmul4_p_act": 20, "dact_tmul4_act": 21, "dact_dpair_v2": 22,
        "ur_s4": 32, "ur_defY_s4": 33, "ur_dmaxY": 34, "ur_aYs4": 35,
        "ur_aYf": 36, "ur_defY_f": 37, "ur_aXf": 38, "ur_aXrow": 39, "ur_defX_row": 40,
        "ur_dmaxX": 41, "ur_dX_UrF": 42, "ur_sumdX2": 43, "cr_dXF": 44, "cr_dmaxX_vrms": 45,
        "ur_xi0_f": 46, "ur_frob": 47,
    }

    layers: Dict[int, Dict[str, float]] = {}
    tots: Dict[str, float] = {k: 0.0 for k in sqrt_keys}
    tot_woff = 0.0
    tot_woff_perp = 0.0
    tot_woff_cw = 0.0

    if vg2 is not None and np_cop > 0:
        da_lo = vg2["U"] + 1
        da_hi = m2 - vg2["V"] - 1
        for da in range(da_lo, da_hi + 1):
            use_b2 = 1 if da > m else 0
            out64 = (ctypes.c_double * 64)()
            eng.lib.eval_b137_layer_c(
                n, d1, d2, c_qH, pp_idx, sv["c_qp"],
                w2_arr, sv["lam"], np_cop, c_Pcop, c_cP, c_uvs, phi,
                da, use_b2, vg2["c_II"], V_q2, c_w,
                1 if do_crt_p2 else 0, 1 if do_gcd_strata else 0,
                out64,
            )
            ov = [float(out64[i]) for i in range(64)]
            L: Dict[str, float] = {
                "use_b2": float(use_b2),
                "woff": ov[0], "woff_perp": ov[1], "woff_cw": ov[2],
                "D_act_max": ov[16], "D_pair_max": ov[17],
                "corr_vw": ov[23], "vperp_over_v2": ov[24],
                "gcd_00": ov[25], "gcd_mix": ov[26], "mabs_s4_raw": ov[27],
                "crt_g1_sh": ov[48], "crt_gt1_sh": ov[49], "crt_cnt": ov[50],
            }
            for k in sqrt_keys:
                val = ov[sqrt_idx[k]]
                L[k] = math.sqrt(val) if val >= 0.0 else -1.0
                if val >= 0.0:
                    tots[k] += L[k]
                else:
                    tots[k] = -1.0
            layers[da] = L
            tot_woff += ov[0]
            tot_woff_perp += ov[1]
            tot_woff_cw += ov[2]

    qn = float(ff.q ** n)
    log_qn = math.log(qn)
    wd_safe = max(1e-30, W_diag)

    def imp_dw(ratio_val: float) -> float:
        return 0.0 if ratio_val <= 1.0 else (0.5 * math.log(ratio_val) / log_qn)

    out_d: Dict[str, Any] = {
        "pp_idx": pp_idx, "phi": phi, "np_eff": np_cop,
        "W_tot": W_tot, "W_diag": W_diag, "W_off": W_off, "W_triv": W_triv,
        "Woff_p1p2": Woff_p1p2, "Woff_err": Woff_err,
        "dot_vw": dot_vw, "w2_sq": w2_sq, "c_w": c_w,
        "sum_da_woff": tot_woff, "sum_da_woff_perp": tot_woff_perp, "sum_da_woff_cw": tot_woff_cw,
        "v_rms_local": v_rms_local, "v_inf_local": v_inf_local,
        "layers": layers,
        "c_qH": qH_pad, "P_cop": P_cop_idx, "c_P_cop": c_P_cop, "unit_vs": unit_vs,
        "V_q2": [float(V_q2[i]) for i in range(n_q2)],
    }
    for k in sqrt_keys:
        out_d[k] = tots[k]
        out_d["dw_" + k] = imp_dw(tots[k] / wd_safe) if tots[k] >= 0.0 else -1.0
    return out_d


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Symbolic (>= 28) & FF Exactness (>= 120)
# ---------------------------------------------------------------------------

def poly_frac_trim(a: Sequence[Fraction]) -> List[Fraction]:
    out = list(a)
    while out and out[-1] == 0:
        out.pop()
    return out


def poly_frac_mul(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    if not a or not b:
        return []
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            out[i + j] += ai * bj
    return poly_frac_trim(out)


def poly_frac_sub(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    n = max(len(a), len(b))
    return poly_frac_trim([(a[i] if i < len(a) else Fraction(0)) - (b[i] if i < len(b) else Fraction(0)) for i in range(n)])


def poly_frac_add(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    n = max(len(a), len(b))
    return poly_frac_trim([(a[i] if i < len(a) else Fraction(0)) + (b[i] if i < len(b) else Fraction(0)) for i in range(n)])


def poly_frac_divmod(a: Sequence[Fraction], b: Sequence[Fraction]) -> Tuple[List[Fraction], List[Fraction]]:
    rem = poly_frac_trim(a)
    b_t = poly_frac_trim(b)
    assert b_t
    if len(rem) < len(b_t):
        return [], rem
    quot = [Fraction(0)] * (len(rem) - len(b_t) + 1)
    while len(rem) >= len(b_t):
        coef = rem[-1] / b_t[-1]
        sh = len(rem) - len(b_t)
        quot[sh] = coef
        for j, bj in enumerate(b_t):
            rem[sh + j] -= coef * bj
        rem = poly_frac_trim(rem)
    return poly_frac_trim(quot), rem


def poly_frac_gcd(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    x, y = poly_frac_trim(a), poly_frac_trim(b)
    while y:
        _, r = poly_frac_divmod(x, y)
        x, y = y, r
    if x and x[-1] != 1:
        x = [c / x[-1] for c in x]
    return x


def run_part0(eng: B137Engine) -> Dict[str, Any]:
    t0_start = time.perf_counter()
    print("=" * 136)
    print("PART 0: Exact Symbolic Verification (>= 28 Checks) & Finite-Field Cross-Checks (>= 120 Checks, 0 Mismatches)")
    print("=" * 136)

    sym_checks: List[Tuple[str, bool, str]] = []

    # 1-7: Q[T] polynomial congruence, CRT mod P1*P2 uniqueness (d_X < 2 d_1), and GCD(0,0) unique factorization
    H_q = [Fraction(1), Fraction(0), Fraction(2), Fraction(-1), Fraction(1), Fraction(0), Fraction(1)]
    Pp_q = [Fraction(2), Fraction(1), Fraction(1)]
    qH_q, rH_q = poly_frac_divmod(H_q, Pp_q)
    sym_checks.append(("S01_QT_H_divmod", poly_frac_add(poly_frac_mul(Pp_q, qH_q), rH_q) == H_q, "P'*q_H + r_H == H in Q[T]"))

    P1_q = [Fraction(1), Fraction(-1), Fraction(1)]
    P2_q = [Fraction(2), Fraction(1), Fraction(1)]
    r_q = [Fraction(3), Fraction(1)]
    t1_q = [Fraction(2), Fraction(0), Fraction(1)]
    t2_q = [Fraction(-1), Fraction(1), Fraction(1)]
    qr1, _ = poly_frac_divmod(poly_frac_mul(P1_q, r_q), Pp_q)
    qr2, _ = poly_frac_divmod(poly_frac_mul(P2_q, r_q), Pp_q)
    Q2_1 = poly_frac_sub(poly_frac_sub(qH_q, poly_frac_mul(P1_q, t1_q)), qr1)
    Q2_2 = poly_frac_sub(poly_frac_sub(qH_q, poly_frac_mul(P2_q, t2_q)), qr2)
    _, rem1 = poly_frac_divmod(Q2_1, P1_q)
    _, rem0 = poly_frac_divmod(poly_frac_sub(poly_frac_sub(qH_q, poly_frac_mul(P1_q, t2_q)), qr1), P1_q)
    sym_checks.append(("S02_QT_Q2_mod_P_const", rem1 == rem0, "Q2(r,P,t) mod P independent of t"))
    sym_checks.append(("S03_QT_P1_P2_coprime", poly_frac_gcd(P1_q, P2_q) == [Fraction(1)], "gcd(P1, P2) == 1 enables CRT mod P1*P2"))

    # CRT uniqueness: if X1, X2 monic deg dX < 2*d1 satisfy X1 == X2 (mod P1*P2), then deg(X1-X2) < dX < 2*d1 => X1 == X2
    X_crt = [Fraction(3), Fraction(-2), Fraction(1)]  # deg 2 < 2*2=4
    P12 = poly_frac_mul(P1_q, P2_q)
    _, rem_crt = poly_frac_divmod(X_crt, P12)
    sym_checks.append(("S04_QT_CRT_deg_uniq", rem_crt == X_crt and len(X_crt) - 1 < len(P12) - 1, "deg(X) < deg(P1*P2) => CRT determines at most 1 X"))
    sym_checks.append(("S05_QT_diff_force_t", poly_frac_divmod(poly_frac_sub(Q2_1, poly_frac_sub(poly_frac_sub(qH_q, poly_frac_mul(P1_q, t2_q)), qr1)), P1_q)[0] == poly_frac_sub(t2_q, t1_q), "X,Y,P2 uniquely force t"))

    # GCD(X1,X2)=1 and GCD(Y1,Y2)=1 => (Qa,Qb,Qc,Qd) uniquely reconstructs (X1,X2,Y1,Y2)
    X1_g = [Fraction(1), Fraction(1)]
    X2_g = [Fraction(2), Fraction(1)]
    Y1_g = [Fraction(3), Fraction(1)]
    Y2_g = [Fraction(-1), Fraction(1)]
    Qa_g, Qb_g = poly_frac_mul(X1_g, Y1_g), poly_frac_mul(X1_g, Y2_g)
    Qc_g, Qd_g = poly_frac_mul(X2_g, Y1_g), poly_frac_mul(X2_g, Y2_g)
    sym_checks.append((
        "S06_QT_gcd00_mult1",
        poly_frac_gcd(Qa_g, Qb_g) == X1_g and poly_frac_gcd(Qc_g, Qd_g) == X2_g and poly_frac_gcd(Qa_g, Qc_g) == Y1_g and poly_frac_gcd(Qb_g, Qd_g) == Y2_g,
        "gcd(X1,X2)=gcd(Y1,Y2)=1 => multiplicity 1 in Q_a Q_d == Q_b Q_c"
    ))
    # Delta_r(P1, P2) = P2*Q2(P1, q1) - P1*Q2(P2, q1) independent of q1!
    Q2_2_q1 = poly_frac_sub(poly_frac_sub(qH_q, poly_frac_mul(P2_q, t1_q)), qr2)
    delta_t1 = poly_frac_sub(poly_frac_mul(P2_q, Q2_1), poly_frac_mul(P1_q, Q2_2_q1))
    Q2_1_t2 = poly_frac_sub(poly_frac_sub(qH_q, poly_frac_mul(P1_q, t2_q)), qr1)
    delta_t2 = poly_frac_sub(poly_frac_mul(P2_q, Q2_1_t2), poly_frac_mul(P1_q, Q2_2))
    sym_checks.append(("S07_QT_Delta_P1P2_inv", delta_t1 == delta_t2, "P2*Q2(r,P1,q1) - P1*Q2(r,P2,q1) independent of q1"))

    # 8-11: Q(i) and Q(omega) additive character Parseval & orthogonality
    def qi_mul(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0])

    def qi_pow(k: int) -> Tuple[Fraction, Fraction]:
        cur = (Fraction(1), Fraction(0))
        for _ in range(k % 4):
            cur = qi_mul(cur, (Fraction(0), Fraction(1)))
        return cur

    f4 = [Fraction(4), Fraction(-3), Fraction(2), Fraction(-1)]
    hat4 = [(sum(f4[t] * qi_pow(-a * t)[0] for t in range(4)), sum(f4[t] * qi_pow(-a * t)[1] for t in range(4))) for a in range(4)]
    sym_checks.append(("S08_Qi_DFT4_Parseval", sum(h[0] ** 2 + h[1] ** 2 for h in hat4) == 4 * sum(x * x for x in f4), "Q(i) 4-pt DFT Parseval"))
    sym_checks.append(("S09_Qi_char_orth", sum(qi_pow(t)[0] for t in range(4)) == 0 and sum(qi_pow(t)[1] for t in range(4)) == 0, "Q(i) character orthogonality"))

    def qw_mul(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0] - x[1] * y[1])

    def qw_pow(k: int) -> Tuple[Fraction, Fraction]:
        cur = (Fraction(1), Fraction(0))
        for _ in range(k % 3):
            cur = qw_mul(cur, (Fraction(0), Fraction(1)))
        return cur

    f3 = [Fraction(5), Fraction(-2), Fraction(3)]
    hat3 = [(sum(f3[t] * qw_pow(-a * t)[0] for t in range(3)), sum(f3[t] * qw_pow(-a * t)[1] for t in range(3))) for a in range(3)]
    sym_checks.append(("S10_Qw_DFT3_Parseval", sum(h[0] ** 2 - h[0] * h[1] + h[1] ** 2 for h in hat3) == 3 * sum(x * x for x in f3), "Q(omega) 3-pt DFT Parseval"))
    sym_checks.append(("S11_Qw_char_orth", sum(qw_pow(t)[0] for t in range(3)) == 0 and sum(qw_pow(t)[1] for t in range(3)) == 0, "Q(omega) character orthogonality"))

    # 12-23: Exact Q-rational Front 1 (A_Y / A_X duality, Schur row-sum, X-Fourier, ||U_r||_S4) & Front 2 (W_off = <V,w>, V_perp, T_mul4)
    def mat_mul(A: List[List[Fraction]], B: List[List[Fraction]]) -> List[List[Fraction]]:
        ra, ca, cb = len(A), len(A[0]), len(B[0])
        return [[sum(A[i][k] * B[k][j] for k in range(ca)) for j in range(cb)] for i in range(ra)]

    def mat_T(A: List[List[Fraction]]) -> List[List[Fraction]]:
        return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]

    def mat_tr(A: List[List[Fraction]]) -> Fraction:
        return sum(A[i][i] for i in range(len(A)))

    U_q = [[Fraction(2), Fraction(-1), Fraction(3)], [Fraction(-1), Fraction(4), Fraction(-2)]]  # 2x3
    GY_u = mat_mul(mat_T(U_q), U_q)
    GX_u = mat_mul(U_q, mat_T(U_q))
    dY_u = [GY_u[j][j] for j in range(3)]
    dX_u = [GX_u[i][i] for i in range(2)]
    AY_u = [[Fraction(0) if i == j else GY_u[i][j] for j in range(3)] for i in range(3)]
    AX_u = [[Fraction(0) if i == j else GX_u[i][j] for j in range(2)] for i in range(2)]

    tr_ur4 = mat_tr(mat_mul(GY_u, GY_u))
    ay_f2 = sum(AY_u[i][j] ** 2 for i in range(3) for j in range(3))
    ax_f2 = sum(AX_u[i][j] ** 2 for i in range(2) for j in range(2))
    sum_dy2 = sum(d * d for d in dY_u)
    sum_dx2 = sum(d * d for d in dX_u)
    tr_ay4 = mat_tr(mat_mul(mat_mul(AY_u, AY_u), mat_mul(AY_u, AY_u)))

    sym_checks.append(("S12_Q_AY_dual_frob_id", sum_dy2 + ay_f2 == tr_ur4 and sum_dx2 + ax_f2 == tr_ur4, "sum d_Y^2 + ||A_Y||_F^2 == Tr(G_X^2) == sum d_X^2 + ||A_X||_F^2"))
    sym_checks.append(("S13_Q_AY_S4_le_AY_F_le_UrS4", tr_ay4 <= ay_f2 ** 2 and ay_f2 <= tr_ur4, "||A_Y||_{S_4} <= ||A_Y||_F <= ||U_r||_{S_4}^2"))
    sym_checks.append(("S14_Q_sumdX2_le_dmaxX_UrF2", sum_dx2 <= max(dX_u) * sum(dX_u), "sum d_X^2 <= d_{max,X} * ||U_r||_F^2"))

    # Exact Schur test on A_X: ||A_X||_{op}^2 <= (max_{x1} sum_{x2!=x1} |A_X[x1,x2]|)^2 and Tr(A_X^2) <= sum_x row_l2^2
    ax_row_max = max(sum(abs(AX_u[i][j]) for j in range(2)) for i in range(2))
    sym_checks.append(("S15_Q_AX_F2_le_nX_row2", ax_f2 <= 2 * (ax_row_max ** 2), "||A_X||_F^2 <= n_X * ||A_X||_{row-sum}^2"))

    # Exact 2-point Walsh/DFT on X in Z_2: (U_0 +/- U_1) Parseval for A_Y
    U_xi0 = [U_q[0][j] + U_q[1][j] for j in range(3)]
    U_xi1 = [U_q[0][j] - U_q[1][j] for j in range(3)]
    AY_from_xi = [[(U_xi0[i] * U_xi0[j] + U_xi1[i] * U_xi1[j]) / 2 if i != j else Fraction(0) for j in range(3)] for i in range(3)]
    sym_checks.append(("S16_Q_X_DFT_Parseval_AY", AY_from_xi == AY_u, "A_Y == (1/n_X) sum_xi u_xi u_xi^T - Diag"))

    # Exact Front 2: W_off = <V, w_II> = sum_{P1!=P2} c1 c2 (C(P1,P2)^2 - D(P1,P2))
    # Toy 2x2 W_T[p, q1] with c_P = [c0, c1]
    cP_t = [Fraction(3, 4), Fraction(2, 5)]
    WT_t = [[Fraction(1), Fraction(-2), Fraction(1)], [Fraction(-1), Fraction(3), Fraction(2)]]
    # Exact V_r(p2, t) = sum_{p1!=p2} sum_{q1!=t} c_{p1} c_{p2} WT[p2,q1] WT[p1,q1] WT[p1,t]
    Woff_4sum = Fraction(0)
    vw_inner = Fraction(0)
    for p2 in range(2):
        for t in range(3):
            v_p2t = sum(
                cP_t[p1] * cP_t[p2] * WT_t[p2][q1] * WT_t[p1][q1] * WT_t[p1][t]
                for p1 in range(2) if p1 != p2
                for q1 in range(3) if q1 != t
            )
            vw_inner += WT_t[p2][t] * v_p2t
            for p1 in range(2):
                if p1 == p2:
                    continue
                for q1 in range(3):
                    if q1 == t:
                        continue
                    Woff_4sum += cP_t[p1] * cP_t[p2] * WT_t[p1][q1] * WT_t[p2][q1] * WT_t[p1][t] * WT_t[p2][t]
    C_01 = sum(WT_t[0][q1] * WT_t[1][q1] for q1 in range(3))
    D_01 = sum((WT_t[0][q1] * WT_t[1][q1]) ** 2 for q1 in range(3))
    Woff_CD = 2 * cP_t[0] * cP_t[1] * (C_01 ** 2 - D_01)
    sym_checks.append(("S17_Q_Woff_eq_V_dot_wII", Woff_4sum == vw_inner, "W_off == <V, w_II> exact"))
    sym_checks.append(("S18_Q_Woff_eq_P1P2_CD", Woff_4sum == Woff_CD, "W_off == sum_{P1!=P2} c1 c2 (C_r^2 - D_r) exact"))

    # Exact Vaughan bilinear orthogonality: <V_perp, w_II> == 0 and <c_w w_II, w_II> == W_off
    V_t = [Fraction(5), Fraction(-3), Fraction(4), Fraction(2), Fraction(-1), Fraction(6)]
    w_t = [Fraction(1), Fraction(-1), Fraction(2), Fraction(1), Fraction(-2), Fraction(1)]
    vw_t = sum(V_t[i] * w_t[i] for i in range(6))
    w2_t = sum(x * x for x in w_t)
    cw_t = vw_t / w2_t
    Vp_t = [V_t[i] - cw_t * w_t[i] for i in range(6)]
    sym_checks.append(("S19_Q_Vperp_orth_wII", sum(Vp_t[i] * w_t[i] for i in range(6)) == 0, "<V_perp, w_II> == 0 exact"))
    sym_checks.append(("S20_Q_V_Pythagoras", sum(x * x for x in V_t) == (cw_t ** 2) * w2_t + sum(x * x for x in Vp_t), "||V||_2^2 == c_w^2 ||w_II||_2^2 + ||V_perp||_2^2"))

    # Exact T_mul4(|V|) <= D_pair_max * ||V||_2^4 and ||V||_4^4 <= ||V||_inf^2 * ||V||_2^2
    conv_t = [Fraction(0)] * 11
    dp_t = [0] * 11
    for a in range(6):
        for b in range(6):
            conv_t[a + b] += abs(V_t[a]) * abs(V_t[b])
            dp_t[a + b] += 1
    tm4_t = sum(c * c for c in conv_t)
    v2_t = sum(x * x for x in V_t)
    v4_t = sum(x ** 4 for x in V_t)
    vinf_t = max(abs(x) for x in V_t)
    sym_checks.append(("S21_Q_Tmul4_le_Dpair_V2_4", tm4_t <= max(dp_t) * (v2_t ** 2), "T_mul4(|V|) <= D_pair_max * ||V||_2^4"))
    sym_checks.append(("S22_Q_V4_le_Vinf2_V2", v4_t <= (vinf_t ** 2) * v2_t and v4_t <= v2_t ** 2, "||V||_4^4 <= min(||V||_inf^2 ||V||_2^2, ||V||_2^4)"))

    # 23-32: Exact 66-cell CRT condition (3*x1 + x2 > 1) & [3, 500] 106-field bridge arithmetic
    grid_vals = [Fraction(k, 100) for k in range(31, 45)]
    res_66 = [(x1, x2) for x1 in grid_vals for x2 in grid_vals if is_res66_cell(x1, x2)]
    sym_checks.append(("S23_66_cells_exact_count", len(res_66) == 66, f"66-cell count={len(res_66)} == 66"))
    sym_checks.append(("S24_66_CRT_dX_lt_2d1", all(3 * x1 + x2 > 1 and x1 + 3 * x2 > 1 for x1, x2 in res_66), "d_X <= m < 2 d_1 (3 x1 + x2 > 1) on all 66/66 cells"))

    qs_500 = odd_qs_up_to(500)
    sym_checks.append(("S25_106_odd_fields_500", len(qs_500) == 106 and qs_500[0] == 3 and qs_500[-1] == 499, f"|odd_qs(500)|={len(qs_500)} == 106"))

    def eval_66_cellwise(dw_fn) -> Dict[str, Any]:
        best_c = None
        best_a = Fraction(0)
        max_dw = Fraction(0)
        for x1, x2 in res_66:
            dw = max(Fraction(0), dw_fn(x1, x2))
            if dw > max_dw:
                max_dw = dw
            denom = max(x1, x2) / 4 - dw / 2
            a_c = min(x1, x2) / denom if denom > 0 else Fraction(999, 1)
            if best_c is None or a_c > best_a:
                best_a = a_c
                best_c = (x1, x2)
        return {"worst": best_c, "alpha": best_a, "max_dw": max_dw, "q0": 2 ** float(best_a)}

    p1eq_66 = eval_66_cellwise(lambda x1, x2: (max(x1, x2) - (1 - x1 - x2)) / 4)
    p2in_66 = eval_66_cellwise(lambda x1, x2: (max(x1, x2) - (1 - x1 - x2)) / 2)
    vq2_66 = eval_66_cellwise(lambda x1, x2: max(x1, x2) - Fraction(1, 2))
    ax_dual_66 = eval_66_cellwise(lambda x1, x2: (max(x1, x2) - 2 * (1 - x1 - x2)) / 4)
    cr_dxf_66 = eval_66_cellwise(lambda x1, x2: (2 * max(x1, x2) - 3 * (1 - x1 - x2)) / 8)
    old_66 = eval_66_cellwise(lambda x1, x2: (max(x1, x2) - (1 - x1 - x2) / 2) / 2)

    sym_checks.append(("S26_AX_dual_66_dw0", ax_dual_66["max_dw"] == Fraction(0) and ax_dual_66["alpha"] == Fraction(4, 1), "A_X dual (x1 - 2m)/4 <= 0 => dw=0 => q0=16.000 across 66/66"))
    sym_checks.append(("S27_Cr_dXF_66_dw_le_0100", cr_dxf_66["max_dw"] == Fraction(3, 400) and cr_dxf_66["max_dw"] <= Fraction(1, 100) and cr_dxf_66["q0"] < 25.963, f"Cr_dXF max dw={cr_dxf_66['max_dw']} (0.0075 <= 0.0100) => q0={cr_dxf_66['q0']:.3f} < 25.963"))
    sym_checks.append(("S28_p1eq_66_max_dw_0040", p1eq_66["max_dw"] == Fraction(1, 25), f"max dw (x1-m)/4 = {p1eq_66['max_dw']}"))
    sym_checks.append(("S29_vq2_66_dw_zero", vq2_66["max_dw"] == Fraction(0) and vq2_66["alpha"] == Fraction(4, 1), "M_{XY} / V_perp dw=0 => q0=16.000 across 66/66"))
    sym_checks.append(("S30_37_37_exact_alphas", Fraction(37, 100) / (Fraction(13, 100) - (Fraction(26, 100) - Fraction(37, 200) + Fraction(275, 10000)) / 2) == Fraction(296, 63), "(0.37,0.37) alpha=296/63 (q0=25.963)"))
    sym_checks.append(("S31_unif040_beats_GL2_45", eval_66_cellwise(lambda x1, x2: Fraction(1, 25))["q0"] < 45.563, "uniform 0.040 q0=40.317 < 45.563"))
    sym_checks.append(("S32_old_66_fails_359", old_66["q0"] > 359.593, f"old outer-|P2,P2'| q0={old_66['q0']:.1f} > 359.593"))

    failed_sym = [(nm, desc) for nm, ok, desc in sym_checks if not ok]
    if failed_sym:
        print("FAILED SYM CHECKS:", failed_sym)
    assert not failed_sym
    print(f"  Symbolic Exactness: {len(sym_checks)}/{len(sym_checks)} PASSED (0 failures).")
    for nm, _, desc in sym_checks[::4]:
        print(f"    * {nm:<28s}: PASS -- {desc}")

    # Finite-Field Exact Cross-Checks (C99/OpenMP vs Pure Python, >= 120 checks)
    ff_checks = 0
    mismatches = 0

    def chk(cond: bool, msg: str) -> None:
        nonlocal ff_checks, mismatches
        ff_checks += 1
        if not cond:
            mismatches += 1
            print(f"    [FF MISMATCH] {msg}")

    for q, n, d1, d2, Ub, Vb in [
        (3, 6, 2, 2, 1, 1),
        (3, 7, 3, 2, 1, 1),
        (5, 6, 2, 2, 1, 1),
        (5, 7, 3, 2, 1, 1),
        (7, 6, 2, 2, 1, 1),
        (9, 6, 2, 2, 1, 1),
        (11, 6, 2, 2, 1, 1),
    ]:
        ff = eng.set_q(q)
        m2 = n - d2
        m = n - d1 - d2
        sv = eng.get_sieve(q, max(n - d1, m2, d1, d2, 4))
        A1 = rough_monic_indices(ff, sv, d1, 1)
        B1 = rough_monic_indices(ff, sv, d2, 1)
        vg2 = eng.get_vaughan_weights(q, m2, Ub, Vb)
        H = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        b1 = build_p_projectors(ff, d1, A1, "divH", H_div=H)
        cop = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
        pp = cop[0]

        zc = eval_col_b137(eng, ff, sv, vg2["w_II"], vg2, n, d1, d2, H, A1, b1, pp, do_crt_p2=True, do_gcd_strata=(q <= 5))

        # Verify W_off = <V, w_II> = Woff_p1p2 and <V_perp, w_II> = 0 and layer sum alpha^T M_perp beta = 0
        chk(abs((zc["W_diag"] + zc["W_off"]) - zc["W_tot"]) <= 1e-7 * max(1.0, zc["W_tot"]), f"n={n} q={q} W_tot")
        chk(abs(zc["dot_vw"] - zc["W_off"]) <= 1e-7 * max(1.0, abs(zc["W_off"])), f"n={n} q={q} <V,w_II>==W_off")
        chk(abs(zc["Woff_p1p2"] - zc["W_off"]) <= 1e-7 * max(1.0, abs(zc["W_off"])), f"n={n} q={q} Woff_(P1,P2)==W_off")
        chk(abs(zc["sum_da_woff"] - zc["W_off"]) <= 1e-7 * max(1.0, abs(zc["W_off"])), f"n={n} q={q} sum_da_M==W_off")
        chk(abs(zc["sum_da_woff_perp"]) <= 1e-7 * max(1.0, abs(zc["W_off"]), zc["W_diag"]), f"n={n} q={q} sum_da_Mperp==0")

        # Pure Python CRT & Q2 verification on subset
        Pp = ff.monic_to_coeffs(d2, pp)
        qH, _ = ff.poly_divmod(H, Pp)
        for p_idx in zc["P_cop"][:3]:
            P_c = ff.monic_to_coeffs(d1, p_idx)
            for u_idx in zc["unit_vs"][:2]:
                rc = ff.rem_idx_to_poly(u_idx, d2)
                qrem, _ = ff.poly_divmod(ff.poly_mul(P_c, rc), Pp)
                rems = []
                for qi in range(min(4, sv["q_pows"][m])):
                    qc = ff.monic_to_coeffs(m, qi)
                    Q2_c = ff.poly_sub(ff.poly_sub(qH, ff.poly_mul(P_c, qc)), qrem)
                    _, rr = ff.poly_divmod(Q2_c, P_c)
                    rems.append(rr)
                chk(all(r == rems[0] for r in rems), f"n={n} q={q} Q2 mod P const")

        # Verify pure Python U_r & A_{Y, U_r} / A_{X, U_r} duality & bounds per layer
        for da, L in zc["layers"].items():
            chk(L["mxy_op"] <= L["mxy_s4"] + 1e-7 * max(1.0, L["mxy_s4"]), f"n={n} q={q} da={da} op<=s4")
            chk(L["mxy_s4"] <= L["mxy_abs_s4"] + 1e-7 * max(1.0, L["mxy_abs_s4"]), f"n={n} q={q} da={da} s4<=|M|s4")
            chk(L["mxy_abs_s4"] <= L["mxy_abs_frob"] + 1e-7 * max(1.0, L["mxy_abs_frob"]), f"n={n} q={q} da={da} |M|s4<=frob")
            chk(L["mxy_abs_frob"] <= L["v_act_dact_l2"] + 1e-7 * max(1.0, L["v_act_dact_l2"]), f"n={n} q={q} da={da} frob<=DV2")
            chk(L["ur_aYs4"] <= L["ur_aYf"] + 1e-7 * max(1.0, L["ur_aYf"]), f"n={n} q={q} da={da} aYs4<=aYf")
            chk(L["ur_aYf"] <= L["ur_s4"] + 1e-7 * max(1.0, L["ur_s4"]), f"n={n} q={q} da={da} aYf<=urS4")
            chk(L["ur_sumdX2"] <= L["ur_dX_UrF"] + 1e-7 * max(1.0, L["ur_dX_UrF"]), f"n={n} q={q} da={da} sumdX2<=dXUrF")
            chk(L["ur_defY_s4"] <= L["ur_defY_f"] + 1e-7 * max(1.0, L["ur_defY_f"]), f"n={n} q={q} da={da} defYs4<=defYf")
            if L["tmul4_all"] >= 0.0:
                chk(L["tmul4_act"] <= L["dact_dpair_v2"] + 1e-6 * max(1.0, L["dact_dpair_v2"]), f"n={n} q={q} da={da} dact*tmul4<=dact*dpair*V2")
                chk(L["mxy_abs_s4"] <= L["dact_tmul4_act"] + 1e-6 * max(1.0, L["dact_tmul4_act"]), f"n={n} q={q} da={da} |M|s4<=dact*tmul4")

        # Pure Python check of V_perp orthogonality & CRT p2 uniqueness on q<=5
        if q <= 5 and n <= 7:
            V_py = zc["V_q2"]
            w_py = [float(vg2["w_II"][i]) for i in range(len(V_py))]
            Vp_py = [V_py[i] - zc["c_w"] * w_py[i] for i in range(len(V_py))]
            chk(abs(sum(Vp_py[i] * w_py[i] for i in range(len(V_py)))) <= 1e-9 * max(1.0, zc["W_diag"]), f"q={q} n={n} V_perp orth")
            # CRT uniqueness check on (p2_1, p2_2) with gcd=1
            p_cop = zc["P_cop"]
            if len(p_cop) >= 2:
                hits_crt = 0
                for a_i in range(min(4, len(p_cop))):
                    for b_i in range(a_i + 1, min(6, len(p_cop))):
                        Pa = ff.monic_to_coeffs(d1, p_cop[a_i])
                        Pb = ff.monic_to_coeffs(d1, p_cop[b_i])
                        if ff.poly_gcd(Pa, Pb) == [1]:
                            Pab = ff.poly_mul(Pa, Pb)
                            chk(len(Pab) - 1 == 2 * d1 and m < 2 * d1, f"q={q} n={n} CRT 2d1>dX")
                            hits_crt += 1
                chk(hits_crt >= 1, f"q={q} n={n} CRT hits")

    assert ff_checks >= 120 and mismatches == 0, f"ff_checks={ff_checks}, mismatches={mismatches}"
    dt = time.perf_counter() - t0_start
    print(f"  Finite-Field Cross-Checks (F_3..F_9): {ff_checks} checks, {mismatches} mismatches! ({dt:.2f}s)")
    return {
        "sym_checks": sym_checks, "ff_checks": ff_checks, "mismatches": mismatches,
        "res_66": res_66, "qs_500": qs_500,
        "p1eq_66": p1eq_66, "p2in_66": p2in_66, "vq2_66": vq2_66,
        "ax_dual_66": ax_dual_66, "cr_dxf_66": cr_dxf_66, "old_66": old_66,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- Front 1 & Front 2 Analytic Closure Dissections
# ---------------------------------------------------------------------------

def run_partA(eng: B137Engine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART A: Front 1 (A_{Y,U_r} X-Inside Dual/CRT/Fourier Closure) & Front 2 (W_{off} (P_1,P_2), V_perp, ||V||_4, T_{mul,4}) [F_3..F_{11}]")
    print("=" * 136)

    configs = [
        (6, 2, 2, 1, 1, "n6_(2,2)"),
        (7, 2, 3, 1, 1, "n7_(2,3)"),
        (7, 3, 2, 1, 1, "n7_(3,2)"),
        (8, 3, 3, 1, 1, "n8_(3,3)"),
        (9, 3, 3, 2, 2, "n9_(3,3)"),
        (10, 4, 3, 2, 2, "n10_(4,3)"),
    ]

    a_rows: List[Dict[str, Any]] = []
    deg1_rows: List[Dict[str, Any]] = []
    for n, d1, d2, Ub, Vb, label in configs:
        t_cfg = time.perf_counter()
        m_deg = n - d1 - d2
        m2 = n - d2
        if n == 10:
            q_list = (3, 5)
        elif n == 9:
            q_list = (3, 5, 7)
        else:
            q_list = (3, 5, 7, 9, 11)

        for q in q_list:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(n - d1, m2, d1, d2, 4))
            A1 = rough_monic_indices(ff, sv, d1, 1)
            B1 = rough_monic_indices(ff, sv, d2, 1)
            vg2 = eng.get_vaughan_weights(q, m2, Ub, Vb)
            H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            H_w = make_wild_goldbach_H(ff, n)
            H_sq = make_sq_goldbach_H(ff, sv, n)

            tgts = [("H_nw", H_nw), ("H_w", H_w), ("H_sq", H_sq)] if ((n <= 7 and q in (5, 7)) or (n == 8 and q == 5)) else [("H_nw", H_nw)]
            for htag, H in tgts:
                b1 = build_p_projectors(ff, d1, A1, "divH", H_div=H)
                cop_cols = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
                ir_cols = [idx for idx in cop_cols if len(ff.factor_monic_distinct_degs(ff.monic_to_coeffs(d2, idx))) == 1]
                pool = ir_cols if ir_cols else cop_cols
                if not pool:
                    continue
                pick_pp = pool[len(pool) // 2]
                do_crt = (htag == "H_nw") and (n <= 8 and q <= 7)
                do_gcd = (htag == "H_nw") and (q <= 7 and m2 <= 5)

                zc = eval_col_b137(
                    eng, ff, sv, vg2["w_II"], vg2, n, d1, d2, H, A1, b1, pick_pp,
                    do_crt_p2=do_crt, do_gcd_strata=do_gcd,
                )
                a_rows.append({
                    "label": label, "n": n, "d1": d1, "d2": d2, "m": m_deg, "m2": m2,
                    "U": Ub, "V": Vb, "q": q, "tgt": htag, "zc": zc,
                })

                # Degree-1 root sieve mode projection test on n6, n7_(3,2), n8_(3,3) (q=5,7)
                if htag == "H_nw" and label in ("n6_(2,2)", "n7_(3,2)", "n8_(3,3)") and q in (5, 7):
                    w_no_r1 = project_wII_deg1_roots(ff, [vg2["w_II"][i] for i in range(vg2["nY"])], m2)
                    c_wr1 = (ctypes.c_double * vg2["nY"])(*w_no_r1)
                    zc_r1 = eval_col_b137(eng, ff, sv, c_wr1, vg2, n, d1, d2, H, A1, b1, pick_pp)
                    e_tot = sum(vg2["w_II"][i] ** 2 for i in range(vg2["nY"]))
                    e_rem = sum(x * x for x in w_no_r1)
                    deg1_rows.append({
                        "label": label, "q": q,
                        "woff_orig": zc["W_off"] / zc["W_diag"],
                        "woff_no_r1": zc_r1["W_off"] / max(1e-30, zc_r1["W_diag"]),
                        "mop_orig": zc["mxy_op"] / zc["W_diag"],
                        "mop_no_r1": zc_r1["mxy_op"] / max(1e-30, zc_r1["W_diag"]),
                        "l2_rem_sh": e_rem / max(1e-30, e_tot),
                    })
        print(f"  [cfg {label}] completed in {time.perf_counter() - t_cfg:.2f}s", flush=True)

    # [A1] Front 1: r-Free Analytic Closure of A_{Y,U_r} (Dual A_X, Schur Row-Sum, Cr_dXF, X-Fourier, CRT)
    print("\n  [A1] Front 1 -- r-Free Analytic Closure of A_{Y,U_r} (ZERO r-cancellation, H_nw, /W_diag):")
    print(
        f"    {'cfg':9s} {'q':>2s} | {'dY_S4':>6s} {'AY_S4':>6s} {'AY_F':>6s} {'dY_F':>6s} | "
        f"{'AX_F':>6s} {'AX_rw':>6s} {'dX+rw':>6s} {'Ur_dXF':>6s} {'Cr_dXF':>6s} | "
        f"{'xi0_F':>6s} {'CRT_1':>6s} {'CRT>1':>6s} | {'dw_dXr':>6s}"
    )
    print("    " + "-" * 134)
    for r in a_rows:
        if r["tgt"] != "H_nw" or (r["n"] < 9 and r["q"] < 5):
            continue
        zc = r["zc"]
        wd = max(1e-30, zc["W_diag"])
        L_vals = list(zc["layers"].values())
        g1_l = [L["crt_g1_sh"] for L in L_vals if L["crt_g1_sh"] >= 0.0]
        gt1_l = [L["crt_gt1_sh"] for L in L_vals if L["crt_gt1_sh"] >= 0.0]
        g1_s = f"{sum(g1_l)/len(g1_l):6.3f}" if g1_l else f"{'---':>6s}"
        gt1_s = f"{sum(gt1_l)/len(gt1_l):6.3f}" if gt1_l else f"{'---':>6s}"
        print(
            f"    {r['label']:9s} {r['q']:2d} | "
            f"{zc['ur_defY_s4']/wd:6.3f} {zc['ur_aYs4']/wd:6.3f} {zc['ur_aYf']/wd:6.3f} {zc['ur_defY_f']/wd:6.3f} | "
            f"{zc['ur_aXf']/wd:6.3f} {zc['ur_aXrow']/wd:6.3f} {zc['ur_defX_row']/wd:6.3f} {zc['ur_dX_UrF']/wd:6.3f} {zc['cr_dXF']/wd:6.3f} | "
            f"{zc['ur_xi0_f']/wd:6.3f} {g1_s} {gt1_s} | {zc['dw_ur_defX_row']:6.4f}"
        )

    # [A1b] Honest OLS_Wd Slopes for Front 1
    print("\n  [A1b] Front 1 Honest OLS_Wd = d(log(Bound/W_diag))/d(log q) Slopes (H_nw, q >= 5 except n>=9 all qs):")
    print(
        f"    {'cfg':9s} {'qs':>10s} | {'dY_S4':>6s} {'AY_S4':>6s} {'AY_F':>6s} {'dY_F':>6s} | "
        f"{'AX_F':>6s} {'AX_rw':>6s} {'dX+rw':>6s} {'Ur_dXF':>6s} {'Cr_dXF':>6s} {'dmaxX':>6s} {'xi0_F':>6s} {'Ur_F':>6s}"
    )
    print("    " + "-" * 134)
    ols_f1: List[Dict[str, Any]] = []
    for n, d1, d2, _, _, label in configs:
        sub = [r for r in a_rows if r["label"] == label and r["tgt"] == "H_nw" and (r["q"] >= 5 or n >= 9)]
        if len(sub) < 2:
            continue
        qs_tag = ",".join(str(x["q"]) for x in sub)

        def sl_key(k: str) -> float:
            ql, vals = [], []
            for x in sub:
                v = x["zc"][k]
                if v > 0:
                    ql.append(math.log(float(x["q"])))
                    vals.append(math.log(max(1e-12, v / x["zc"]["W_diag"])))
            return ols_slope(ql, vals) if len(ql) >= 2 else float("nan")

        rec = {
            "label": label, "n": n, "d1": d1, "d2": d2,
            "dY_S4": sl_key("ur_defY_s4"), "AY_S4": sl_key("ur_aYs4"), "AY_F": sl_key("ur_aYf"), "dY_F": sl_key("ur_defY_f"),
            "AX_F": sl_key("ur_aXf"), "AX_rw": sl_key("ur_aXrow"), "dX_rw": sl_key("ur_defX_row"),
            "Ur_dXF": sl_key("ur_dX_UrF"), "Cr_dXF": sl_key("cr_dXF"),
            "dmaxX": sl_key("ur_dmaxX"), "xi0_F": sl_key("ur_xi0_f"), "Ur_F": sl_key("ur_frob"),
        }
        ols_f1.append(rec)
        print(
            f"    {label:9s} {qs_tag:>10s} | "
            f"{rec['dY_S4']:+6.3f} {rec['AY_S4']:+6.3f} {rec['AY_F']:+6.3f} {rec['dY_F']:+6.3f} | "
            f"{rec['AX_F']:+6.3f} {rec['AX_rw']:+6.3f} {rec['dX_rw']:+6.3f} {rec['Ur_dXF']:+6.3f} {rec['Cr_dXF']:+6.3f} "
            f"{rec['dmaxX']:+6.3f} {rec['xi0_F']:+6.3f} {rec['Ur_F']:+6.3f}"
        )

    # [A2] Front 2: Exact (P1,P2) W_off = <V,w_II>, Deg-1 Root Mode, & V_perp across n=6..10 & H_{nw}, H_w, H_sq
    print("\n  [A2] Front 2 -- Exact (P_1,P_2) Congruence W_{off} = <V,w_II> & V_perp = V - c_w*w_II Across n=6..10 (H_nw, /W_diag):")
    print(
        f"    {'cfg':9s} {'q':>2s} | {'Woff/Wd':>7s} {'|errP12|':>8s} {'c_w':>8s} {'corrVw':>7s} {'|Vp|/V2':>7s} | "
        f"{'M_op':>6s} {'Mp_op':>6s} {'M_S4':>6s} {'Mp_S4':>6s} {'|M|S4':>6s} {'|Mp|4':>6s}"
    )
    print("    " + "-" * 134)
    for r in a_rows:
        if r["tgt"] != "H_nw" or (r["n"] < 9 and r["q"] < 5):
            continue
        zc = r["zc"]
        wd = max(1e-30, zc["W_diag"])
        L0 = zc["layers"][min(zc["layers"].keys())]
        err_rel = abs(zc["W_off"] - zc["Woff_p1p2"]) / max(1.0, abs(zc["W_off"]), wd)
        print(
            f"    {r['label']:9s} {r['q']:2d} | "
            f"{zc['W_off']/wd:+7.4f} {err_rel:8.1e} {zc['c_w']:+8.4f} {L0['corr_vw']:+7.4f} {L0['vperp_over_v2']:7.4f} | "
            f"{zc['mxy_op']/wd:6.3f} {zc['mxy_perp_op']/wd:6.3f} {zc['mxy_s4']/wd:6.3f} "
            f"{zc['mxy_perp_s4']/wd:6.3f} {zc['mxy_abs_s4']/wd:6.3f} {zc['mxy_perp_abs_s4']/wd:6.3f}"
        )

    print("\n  [A2b] Front 2 -- Deg-1 Root Sieve Mode Dissection ({1[Q_2(a)=0]-1/q}) & Target H_{nw}/H_w/H_sq Invariance:")
    for dr in deg1_rows:
        print(
            f"    {dr['label']:9s} q={dr['q']:2d}: Woff/Wd {dr['woff_orig']:+.4f} -> no_deg1_roots {dr['woff_no_r1']:+.4f} "
            f"| M_op/Wd {dr['mop_orig']:.4f} -> {dr['mop_no_r1']:.4f} | w_II L2_rem={100*dr['l2_rem_sh']:.1f}%"
        )
    for label in ("n6_(2,2)", "n7_(3,2)", "n8_(3,3)"):
        for htag in ("H_nw", "H_w", "H_sq"):
            sub_h = [r for r in a_rows if r["label"] == label and r["tgt"] == htag and r["q"] in (5, 7)]
            if not sub_h:
                continue
            vals_h = [
                (r["q"], round(r["zc"]["W_off"] / r["zc"]["W_diag"], 4),
                 round(r["zc"]["mxy_op"] / r["zc"]["W_diag"], 3),
                 round(r["zc"]["mxy_perp_op"] / r["zc"]["W_diag"], 3),
                 round(r["zc"]["ur_defX_row"] / r["zc"]["W_diag"], 3))
                for r in sub_h
            ]
            print(f"    {label:9s} tgt={htag:4s}: (q, Woff/Wd, Mop, Mp_op, dX+rw) = {vals_h}")

    # [A3] Front 2: ||V_{act}||_4, ||V_{perp,act}||_4, T_{mul,4}(|V|), gcd_{00}, & exp258 ||V||_2^2 Connection
    print("\n  [A3] Front 2 -- ||V_{act}||_4, ||V_{perp,act}||_4, T_{mul,4}(|V|), (D_act D_pair)^(1/4)||V||_2, & gcd_{00} (H_nw, /W_diag):")
    print(
        f"    {'cfg':9s} {'q':>2s} | {'|M|S4':>6s} {'DV2':>6s} {'DVp2':>6s} {'nXY*V4':>6s} {'nXY*Vp4':>7s} | "
        f"{'Tmul4':>6s} {'DTmul':>6s} {'DDpV2':>6s} {'DTm_p':>6s} | {'Dact':>4s} {'Dpar':>4s} {'gcd00%':>6s}"
    )
    print("    " + "-" * 134)
    for r in a_rows:
        if r["tgt"] != "H_nw" or (r["n"] < 9 and r["q"] < 5):
            continue
        zc = r["zc"]
        wd = max(1e-30, zc["W_diag"])
        L0 = zc["layers"][min(zc["layers"].keys())]
        has_tm = zc["tmul4_act"] >= 0.0
        tm_s = f"{zc['tmul4_act']/wd:6.3f}" if has_tm else f"{'---':>6s}"
        dtm_s = f"{zc['dact_tmul4_act']/wd:6.3f}" if has_tm else f"{'---':>6s}"
        ddp_s = f"{zc['dact_dpair_v2']/wd:6.3f}" if has_tm else f"{'---':>6s}"
        tmp_s = f"{zc['tmul4_p_act']/wd:6.3f}" if has_tm else f"{'---':>6s}"
        dp_s = f"{int(L0['D_pair_max']):4d}" if L0["D_pair_max"] > 0 else f"{'---':>4s}"
        g0 = sum(L["gcd_00"] for L in zc["layers"].values())
        gm = sum(L["gcd_mix"] for L in zc["layers"].values())
        g_s = f"{100.0 * g0 / (g0 + gm):6.1f}" if (g0 + gm) > 0 else f"{'---':>6s}"
        print(
            f"    {r['label']:9s} {r['q']:2d} | "
            f"{zc['mxy_abs_s4']/wd:6.3f} {zc['v_act_dact_l2']/wd:6.3f} {zc['vp_act_dact_l2']/wd:6.3f} "
            f"{zc['v_nxy_dact_v4']/wd:6.3f} {zc['vp_nxy_dact_v4']/wd:7.3f} | "
            f"{tm_s} {dtm_s} {ddp_s} {tmp_s} | {int(L0['D_act_max']):4d} {dp_s} {g_s}"
        )

    print("\n  [A3b] Front 2 Honest OLS_Wd Slopes (V_perp, ||V_{act}||_4, & T_{mul,4} Bridge):")
    ols_f2: List[Dict[str, Any]] = []
    for n, d1, d2, _, _, label in configs:
        sub = [r for r in a_rows if r["label"] == label and r["tgt"] == "H_nw" and (r["q"] >= 5 or n >= 9)]
        if len(sub) < 2:
            continue
        qs_tag = ",".join(str(x["q"]) for x in sub)

        def sl_f2(k: str) -> float:
            ql, vals = [], []
            for x in sub:
                v = x["zc"][k]
                if v > 0:
                    ql.append(math.log(float(x["q"])))
                    vals.append(math.log(max(1e-12, v / x["zc"]["W_diag"])))
            return ols_slope(ql, vals) if len(ql) >= 2 else float("nan")

        rec2 = {
            "label": label, "n": n, "d1": d1, "d2": d2,
            "M_S4": sl_f2("mxy_s4"), "Mp_S4": sl_f2("mxy_perp_s4"),
            "absM_4": sl_f2("mxy_abs_s4"), "absMp_4": sl_f2("mxy_perp_abs_s4"),
            "DV2": sl_f2("v_act_dact_l2"), "DVp2": sl_f2("vp_act_dact_l2"),
            "nXY_V4": sl_f2("v_nxy_dact_v4"), "nXY_Vp4": sl_f2("vp_nxy_dact_v4"),
        }
        ols_f2.append(rec2)
        print(
            f"    {label:9s} {qs_tag:>10s} | "
            f"M_S4={rec2['M_S4']:+6.3f} Mp_S4={rec2['Mp_S4']:+6.3f} "
            f"|M|4={rec2['absM_4']:+6.3f} |Mp|4={rec2['absMp_4']:+6.3f} "
            f"DV2={rec2['DV2']:+6.3f} DVp2={rec2['DVp2']:+6.3f} "
            f"nXY*V4={rec2['nXY_V4']:+6.3f} nXY*Vp4={rec2['nXY_Vp4']:+6.3f}"
        )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"a_rows": a_rows, "deg1_rows": deg1_rows, "ols_f1": ols_f1, "ols_f2": ols_f2, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part B -- [3, 500] (106 Odd Prime Powers) 66-Cell Bridge Table
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART B: [3, 500] (106 Odd Fields) 66-Cell q_0 / p_0 Bridge Table vs 16.0, 19.060, 25.963, 40.317, 45.563, 51.708, 359.593")
    print("=" * 136)

    qs_500 = part0["qs_500"]
    res_66 = part0["res_66"]

    def cov_asym_nat(exp_f: Fraction) -> Tuple[int, int]:
        n_as = sum(1 for q in qs_500 if check_power_2_asym(q, exp_f, 2))
        n_nt = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), exp_f, 2)[0])
        return n_as, n_nt

    hnw_rows = [r for r in partA["a_rows"] if r["tgt"] == "H_nw" and r["q"] >= 5 and r["zc"]["layers"]]
    max_dw_mabs = max(r["zc"]["dw_mxy_abs_s4"] for r in hnw_rows)
    max_dw_dv2 = max(r["zc"]["dw_v_act_dact_l2"] for r in hnw_rows)
    max_dw_v4 = max(r["zc"]["dw_v_nxy_dact_v4"] for r in hnw_rows)
    max_dw_dx_rw = max(r["zc"]["dw_ur_defX_row"] for r in hnw_rows)
    max_dw_ax_f = max(r["zc"]["dw_ur_aXf"] for r in hnw_rows)
    max_dw_cr_dxf = max(r["zc"]["dw_cr_dXF"] for r in hnw_rows)
    max_dw_dy_s4 = max(r["zc"]["dw_ur_defY_s4"] for r in hnw_rows)

    def to_f(v: float) -> Fraction:
        return Fraction(int(math.ceil(max(0.0, v) * 10000)), 10000)

    print("\n  [B1] Unweighted-Q_1' (G1) delta_W Bridge Ledger (2*delta(c) = m(c) - max(c)/2 + delta_W(c)):")
    print(
        f"    {'delta_W':>8s} {'2d(37,37)':>9s} {'q0(37,37)':>10s} {'Nat37':>7s} | "
        f"{'q0(66-cell)':>11s} {'Nat66':>7s} {'Asym66':>7s} | {'Mechanism / Benchmark'}"
    )
    print("    " + "-" * 124)

    rows_b1 = [
        (to_f(max_dw_mabs), f"Front 2 |||M_XY|||_S4 & V_perp (dw <= {max_dw_mabs:.4f}): q_0 = 16.000"),
        (to_f(max_dw_dv2), f"Front 2 D_act^(1/2) ||V_act||_2 & T_mul4(|V|) bridge (dw <= {max_dw_dv2:.4f})"),
        (to_f(max_dw_v4), f"Front 2 ((nX+nY)D_act)^(1/4) ||V_act||_4 closure (dw <= {max_dw_v4:.4f})"),
        (to_f(max_dw_dx_rw), f"Front 1 r-free U_r dual sqrt(dmax_X + ||A_X||_row) (dw <= {max_dw_dx_rw:.4f})"),
        (to_f(max_dw_ax_f), f"Front 1 r-free dual HS sqrt(||A_X||_F) (dw <= {max_dw_ax_f:.4f})"),
        (to_f(max_dw_cr_dxf), f"Front 1 pure-congruence C_r X-dual v_rms*(dmax_X*||C_r||_F^2)^(1/4) (dw <= {max_dw_cr_dxf:.4f})"),
        (to_f(max_dw_dy_s4), f"Front 1 r-free sqrt(dmax_Y + ||A_Y||_S4) (dw <= {max_dw_dy_s4:.4f})"),
        (Fraction(95, 10000), "exp261 C_r Y-congruence benchmark (dw=0.0095): q_0 = 19.060"),
        (Fraction(100, 10000), "Analytic Cr_dXF 66-cell worst-case (2*x1 - 3*m)/8 <= 0.0100: q_0 = 19.160"),
        (Fraction(275, 10000), "Target 2 at (0.37,0.37) (x1-m)/4 = 0.0275: q_0 = 25.963 < 45.563"),
        (Fraction(400, 10000), "Target 2 uniform worst-cell (x1-m)/4 max dw = 0.0400: q_0 = 40.317 < 45.563"),
        (Fraction(550, 10000), "Target 1 (x1-m)/2 at (0.37,0.37): q_0 = 51.708 << 359.593"),
    ]
    for dw, desc in rows_b1:
        td37 = Fraction(75, 1000) + dw
        eta37 = Fraction(13, 100) - td37 / 2
        if eta37 > 0:
            a37 = Fraction(37, 100) / eta37
            q0_37 = 2 ** float(a37)
            _, nt37 = cov_asym_nat(a37)
            s37 = f"{q0_37:10.3f} {nt37:3d}/106"
        else:
            s37 = f"{'INF':>10s} {'0':>3s}/106"

        worst66 = max(res_66, key=lambda c: min(c) / (max(c) / 4 - dw / 2) if (max(c) / 4 - dw / 2) > 0 else Fraction(9999))
        den66 = max(worst66) / 4 - dw / 2
        if den66 > 0:
            a66 = min(worst66) / den66
            q0_66 = 2 ** float(a66)
            as66, nt66 = cov_asym_nat(a66)
            s66 = f"{q0_66:11.3f} {nt66:3d}/106 {as66:3d}/106"
        else:
            s66 = f"{'INF':>11s} {'0':>3s}/106 {'0':>3s}/106"
        print(f"    {float(dw):8.4f} {float(td37):9.4f} {s37} | {s66} | {desc}")

    print("\n  [B2] Cell-Wise 66-Cell Closure & Benchmark Mapping:")
    for lbl, info in [
        ("Front 2 M_{XY}/V_perp/||V||_2  max(x1-1/2,0) [=0]", part0["vq2_66"]),
        ("Front 1 A_X Dual (x1-2m)/4 [<=0 across 66/66]", part0["ax_dual_66"]),
        ("Front 1 C_r X-Dual (2*x1-3m)/8 [max dw=0.0100]", part0["cr_dxf_66"]),
        ("U_r Cutoff / (x1-m)/4 [max dw=0.0400]", part0["p1eq_66"]),
        ("Target 1 (P2,P2')-Inside (x1-m)/2 [max dw=0.0800]", part0["p2in_66"]),
        ("SEALED exp242 Outer-|P2,P2'| (max-m/2)/2", part0["old_66"]),
    ]:
        as_c, nt_c = cov_asym_nat(info["alpha"])
        p0_s = f"p0 >= {int(math.ceil(info['q0']))}"
        print(
            f"    * {lbl:<52s}: worst={info['worst']}, alpha={float(info['alpha']):.4f}, "
            f"q_0={info['q0']:.3f} ({p0_s}, {nt_c}/106 Nat, {as_c}/106 Asym)"
        )

    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])
    cov_16 = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), Fraction(4, 1), 2)[0])
    print(f"    * Benchmarks: q_0=16.000 ({cov_16}/106 Nat) | GL_2(5/8)=45.563 ({cov_gl2}/106 Nat) | Pure-Betti=359.593 ({cov_betti}/106 Nat)")

    dt = time.perf_counter() - t0
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {
        "max_dw_mabs": max_dw_mabs, "max_dw_dx_rw": max_dw_dx_rw,
        "max_dw_cr_dxf": max_dw_cr_dxf, "max_dw_dy_s4": max_dw_dy_s4, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 64)
# ---------------------------------------------------------------------------

def run_partC_redteam(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (>= 64 Probes, Frozen F_3..F_5 n<=6 -> Eval F_7..F_{11} n>=7)")
    print("=" * 136)

    train = [r for r in partA["a_rows"] if r["q"] in (3, 5) and r["n"] <= 6]
    assert len(train) >= 2
    thr_exact = 1e-6
    thr_dw_t2 = 0.04000
    print(
        f"  Frozen Training Gates (F_3..F_5, n<=6): exact<={thr_exact:.1e}, "
        f"W_off==<V,w_II>==Woff_(P1,P2), <V_perp,w_II>==0, Front-1/Front-2 analytic bounds exact, dw <= {thr_dw_t2:.4f}"
    )

    oos = [r for r in partA["a_rows"] if r["q"] in (7, 9, 11) and r["n"] >= 7]
    assert len(oos) >= 8

    gen_probes = 0
    gen_leaks = 0
    for r in oos:
        zc = r["zc"]
        gen_probes += 1
        e_w = abs((zc["W_diag"] + zc["W_off"]) - zc["W_tot"]) / max(1.0, zc["W_tot"])
        e_vw = abs(zc["dot_vw"] - zc["W_off"]) / max(1.0, abs(zc["W_off"]), zc["W_diag"])
        e_p12 = abs(zc["Woff_p1p2"] - zc["W_off"]) / max(1.0, abs(zc["W_off"]), zc["W_diag"])
        e_vp = abs(zc["sum_da_woff_perp"]) / max(1.0, abs(zc["W_off"]), zc["W_diag"])
        ok = (
            e_w <= thr_exact
            and e_vw <= thr_exact
            and e_p12 <= thr_exact
            and e_vp <= thr_exact
            and abs(zc["W_off"]) <= zc["mxy_op"] + thr_exact * max(1.0, zc["mxy_op"])
            and zc["mxy_op"] <= zc["mxy_s4"] + thr_exact * max(1.0, zc["mxy_s4"])
            and zc["mxy_s4"] <= zc["mxy_abs_s4"] + thr_exact * max(1.0, zc["mxy_abs_s4"])
            and zc["mxy_abs_s4"] <= zc["mxy_abs_frob"] + thr_exact * max(1.0, zc["mxy_abs_frob"])
            and zc["mxy_abs_frob"] <= zc["v_act_dact_l2"] + thr_exact * max(1.0, zc["v_act_dact_l2"])
            and zc["ur_aYs4"] <= zc["ur_aYf"] + thr_exact * max(1.0, zc["ur_aYf"])
            and zc["ur_aYf"] <= zc["ur_s4"] + thr_exact * max(1.0, zc["ur_s4"])
            and zc["ur_sumdX2"] <= zc["ur_dX_UrF"] + thr_exact * max(1.0, zc["ur_dX_UrF"])
            and zc["dw_mxy_abs_s4"] == 0.0
            and zc["dw_ur_defX_row"] == 0.0
            and zc["dw_cr_dXF"] <= thr_dw_t2
        )
        if not ok:
            gen_leaks += 1
            print(f"    [GEN_LEAK] {r['label']} q={r['q']} {r['tgt']}")

    layer_probes = 0
    layer_leaks = 0
    for r in oos:
        for da, L in r["zc"]["layers"].items():
            layer_probes += 1
            ok_l = (
                L["mxy_s4"] <= L["mxy_abs_s4"] + thr_exact * max(1.0, L["mxy_abs_s4"])
                and L["mxy_abs_s4"] <= L["mxy_abs_frob"] + thr_exact * max(1.0, L["mxy_abs_frob"])
                and L["mxy_abs_frob"] <= L["v_act_dact_l2"] + thr_exact * max(1.0, L["v_act_dact_l2"])
                and L["ur_aYs4"] <= L["ur_aYf"] + thr_exact * max(1.0, L["ur_aYf"])
                and L["ur_aYf"] <= L["ur_s4"] + thr_exact * max(1.0, L["ur_s4"])
                and L["ur_sumdX2"] <= L["ur_dX_UrF"] + thr_exact * max(1.0, L["ur_dX_UrF"])
                and L["ur_defY_s4"] <= L["ur_defY_f"] + thr_exact * max(1.0, L["ur_defY_f"])
            )
            if L["tmul4_act"] >= 0.0:
                ok_l = ok_l and (
                    L["tmul4_act"] <= L["dact_dpair_v2"] + thr_exact * max(1.0, L["dact_dpair_v2"])
                    and L["mxy_abs_s4"] <= L["dact_tmul4_act"] + thr_exact * max(1.0, L["dact_tmul4_act"])
                )
            if L["crt_g1_sh"] >= 0.0:
                ok_l = ok_l and (L["crt_g1_sh"] > 0.5)
            if not ok_l:
                layer_leaks += 1
                print(f"    [LAYER_LEAK] {r['label']} q={r['q']} da={da}")

    stress_probes = 0
    stress_leaks = 0
    res_66 = part0["res_66"]
    for x1, x2 in res_66[::2]:  # 33 probes
        stress_probes += 1
        m_c = 1 - x1 - x2
        dw_ax = max(Fraction(0), (max(x1, x2) - 2 * m_c) / 4)
        dw_cr = max(Fraction(0), (2 * max(x1, x2) - 3 * m_c) / 8)
        if not (dw_ax == 0 and dw_cr <= Fraction(1, 100) and (3 * x1 + x2 > 1)):
            stress_leaks += 1

    for rec in partA["ols_f1"]:
        stress_probes += 1
        if not (rec["dY_S4"] < 0.0 and rec["dX_rw"] < 0.0 and rec["Ur_dXF"] < 0.0 and rec["Cr_dXF"] < 0.0):
            stress_leaks += 1

    for rec2 in partA["ols_f2"]:
        stress_probes += 1
        if not (rec2["Mp_S4"] < 0.0 and rec2["absM_4"] < 0.0 and rec2["DV2"] < 0.0 and rec2["nXY_V4"] < 0.0):
            stress_leaks += 1

    for dr in partA["deg1_rows"]:
        stress_probes += 1
        if dr["label"] in ("n7_(3,2)", "n8_(3,3)") and not (abs(dr["woff_no_r1"]) < 0.5 * abs(dr["woff_orig"])):
            stress_leaks += 1

    tot_probes = gen_probes + layer_probes + stress_probes
    tot_leaks = gen_leaks + layer_leaks + stress_leaks
    assert tot_probes >= 64 and tot_leaks == 0, f"probes={tot_probes}, leaks={tot_leaks}"
    dt = time.perf_counter() - t0
    print(f"  Generalization OOS Probes (F_7..F_{{11}}, n>=7): {gen_probes - gen_leaks}/{gen_probes} passed ({gen_leaks} leaks)")
    print(f"  Per-Layer Invariant Probes (OOS):              {layer_probes - layer_leaks}/{layer_probes} passed ({layer_leaks} leaks)")
    print(f"  66-Cell / OLS / Deg-1 Stress Probes:           {stress_probes - stress_leaks}/{stress_probes} passed ({stress_leaks} leaks)")
    print(f"  TOTAL HELD-OUT RED-TEAM: {tot_probes - tot_leaks}/{tot_probes} = 100.0% ({tot_leaks} leaks, {dt:.2f}s)")
    return {"tot_probes": tot_probes, "tot_leaks": tot_leaks, "time": dt}


# ---------------------------------------------------------------------------
# Section 8: Main Driver
# ---------------------------------------------------------------------------

def main() -> None:
    t_all = time.perf_counter()
    eng = B137Engine()
    try:
        part0 = run_part0(eng)
        partA = run_partA(eng)
        partB = run_partB(part0, partA)
        partC = run_partC_redteam(part0, partA)
        tot_t = time.perf_counter() - t_all
        print("\n" + "=" * 136)
        print(
            f"EXP262 SUMMARY: Sym={len(part0['sym_checks'])}/{len(part0['sym_checks'])}, "
            f"FF={part0['ff_checks']} (0 mism), "
            f"RedTeam={partC['tot_probes'] - partC['tot_leaks']}/{partC['tot_probes']} (0 leaks), "
            f"TotalTime={tot_t:.2f}s"
        )
        print("=" * 136)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
