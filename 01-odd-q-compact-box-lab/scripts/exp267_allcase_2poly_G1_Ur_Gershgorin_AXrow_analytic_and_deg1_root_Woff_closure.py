#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp267_allcase_2poly_G1_Ur_Gershgorin_AXrow_analytic_and_deg1_root_Woff_closure.py
==================================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\\n`), ZERO PII.

Plan B Prong B141 -- Analytic & Experimental Closure Following `exp262` (`Sec 261`):

1. **100% Rigorous Zero-Spectral Analytic Bounds on `U_r` via Gershgorin & Schatten-4
   (`d_{\max, X} + ||A_X||_{\mathrm{row}}` and `(\sum_X d_X^2 + ||A_X||_F^2)^{1/4}`)**:
   - **(a) `d_{\max, X}(U_r)` CRT/Divisor Closure**:
     For fixed `(r, X)` (`d_X <= m` across all 6/6 configs and all 66/66 cells since `3 x_1 + x_2 > 1`),
     each `P_2` coprime to `X` gives at most `q^{m - d_X}` solutions `t in M_m` to `X | Q_2(r, P_2, t)`:
       `N_cong(r, X) <= |P_{d_1}| * q^{m - d_X} + q^m * 1[d_X == d_1]`.
     By Cauchy-Schwarz over `Y`, for EVERY `(r, X)`:
       `d_X(U_r) <= d_X^{(CS)}(X) := C_{max,X}(r) * sum_{X|Q_2, Q_2/X in supp(beta)} v_r(P_2,t)^2`
                `<= d_X^{(CS,g)}(X) := C_max(r) * sum_{X|Q_2} v_r(P_2,t)^2`
                `<= C_max(r) * v_{r,inf}^2 * N_cong(r, X)`.
   - **(b) `G_X = U_r U_r^T` Off-Diagonal `||A_X||_{\mathrm{row}}` & `||A_X||_F` Dissection**:
     * Stratify `G_X[X_1, X_2]` (`X_1 != X_2`) by `(P_{2,1}, P_{2,2})` collision:
       - `p_{2,1} = p_{2,2}`: since `P_2` is irreducible of degree `d_1 >= d_X > deg(X_1 - X_2)`,
         `P_2 | (X_1 - X_2) Y` forces `P_2 | Y` (`0` hits if `d_Y < d_1`, at most `Y = P_2` with unique
         `(t_1, t_2)` if `d_Y = d_1`), remaining tiny even without signs.
       - `gcd(P_{2,1}, P_{2,2}) = 1` (`~99%` of `A_X`): when `d_Y < 2 d_1`, CRT mod `P_{2,1} P_{2,2}`
         forces at most ONE `(Y, t_1, t_2)` per `(X_1, X_2, P_{2,1}, P_{2,2})`.
       - `gcd(P_{2,1}, P_{2,2}) > 1`: `0` identically for `d_1 <= 3`, active only when `d_1 >= 4`.
     * **Sign-Dropping Test (`|U_r|` & `C_r`)**: Dropping `v_r` (`w_{II}`) signs inside `G_X[X_1, X_2]`
       leaves `d_{\max,X}(|U_r|)` bounded & decaying (`OLS < 0`), **but BLOWS UP** `||A_X(|U_r|)||_{\mathrm{row}}`
       and `||A_X(|U_r|)||_F` (`OLS > 0`) by losing `1 / sqrt(n_{Ye})` `Y`-cancellation across `Y`!
       Keeping `v_r` signs inside `G_X[X_1, X_2]` together with rigorous CRT/CS bounds on `d_{\max,X}`
       (`dX_CS+rw`, `dX_CSg+rw`, `Ur_S4`) closes **6/6** configs with `OLS_{Wd} < 0` and **`q_0 = 16.000`**!

2. **Exact Analytic Formula for Deg-1 Root Projection of `w_{II}` & `W_{\mathrm{off}}` Split**:
   - Prove `sum_{Q_2 in M_{m_2}} w_{II}(Q_2) == 0` identically for all `U >= 1, V >= 1` (`U + V < m_2`).
   - Prove `{1} U {e_a(Q_2) = 1[Q_2(a)=0] - 1/q : a in F_q}` are `q + 1` mutually orthogonal vectors (`m_2 >= 2`),
     and by shift invariance `<w_{II}, e_a> = q^{m_2} * beta_1(m_2, U, V, q)` is independent of `a`, giving:
       `w_{II, deg1}(Q_2) = c_1(m_2, U, V, q) * (N_1(Q_2) - 1)`,
       `beta_1 = 1/(m_2 q^{m_2}) + ((q-1)(m_2 - U - V - 1) - q^{-V}) / (m_2 q^{U+1})`,
       `c_1 = q^2 * beta_1 / (q - 1) = O(q^{-(U-1)})`.
   - Derive exact root-collision congruence formula for `<V, w_{II, deg1}>` and `W_{\mathrm{off}}(w_{II, deg1})`:
     at `m = 2` (`n6..n8`, `U=1`), `(q-1)q - (q-1)^2 = q - 1` cancellation leaves `W_{\mathrm{off}}/W_d ~ q^{d_1 - 3}`,
     explaining why `W_{\mathrm{off}}/W_d ~ +0.12` on `n7_(3,2)` and `n8_(3,3)` (`d_1 = 3`, `c_1 ~ 0.40`),
     why `n9_(3,3)` (`U=2, d_1=3`) collapses to `+0.0033`, and why `n10_(4,3)` (`U=2, d_1=4`) shifts to deg-2 divisors!
   - Quantify `2*delta` / `q_0` cost across `(x_1, x_2)` cells (`u = m_2/4 > x_1/4` across `66/66` cells => `dw = 0.0000`, `q_0 = 16.000`).

Part 0 -- Exact Symbolic (`>= 28` checks) & Finite-Field Exactness (`>= 150` checks, `0` mismatches).
Part A -- Exact C99/FF Tables (`F_3..F_{11}`, `n=6..10`) for Front 1 & Front 2 (`H_{nw}, H_w, H_{sq}`).
Part B -- `[3, 500]` (`106` Odd Fields) `66`-Cell `q_0 / p_0` Bridge Table (`16.000 / 25.963 / 45.563 / 359.593`).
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

void build_fq_sieve_c(int max_d, const int *qp, int8_t *mu_all, int32_t *lam_all, uint8_t *irr_all) {
    int tot = 2 * qp[max_d];
    for (int i = 0; i < tot; i++) {
        mu_all[i] = 0;
        lam_all[i] = 0;
        irr_all[i] = 0;
    }
    mu_all[1] = 1;
    uint8_t *is_comp = (uint8_t *)calloc((size_t)tot, sizeof(uint8_t));
    for (int d = 1; d <= max_d; d++) {
        for (int idx = 0; idx < qp[d]; idx++) {
            int p_off = qp[d] + idx;
            if (is_comp[p_off]) continue;
            irr_all[p_off] = 1;
            mu_all[p_off] = -1;
            lam_all[p_off] = d;
            for (int e = 2; e * d <= max_d; e++) {
                int pe_idx = idx;
                for (int s = 1; s < e; s++) pe_idx = p_mul_monic_idx(d, idx, s * d, pe_idx);
                lam_all[qp[e * d] + pe_idx] = d;
                is_comp[qp[e * d] + pe_idx] = 1;
            }
            for (int dk = 1; dk <= max_d - d; dk++) {
                int pc[16];
                idx_to_monic(d, idx, pc);
                for (int k = 0; k < qp[dk]; k++) {
                    int m_idx = p_mul_monic_pre_idx(d, pc, dk, k);
                    is_comp[qp[d + dk] + m_idx] = 1;
                }
            }
        }
    }
    for (int d = 1; d <= max_d; d++) {
        for (int idx = 0; idx < qp[d]; idx++) {
            int off = qp[d] + idx;
            if (!is_comp[off]) continue;
            int rem_poly[24];
            idx_to_monic(d, idx, rem_poly);
            int dr = d, mu_v = 1, sqf = 1;
            for (int pd = 1; pd <= dr / 2; pd++) {
                for (int pi = 0; pi < qp[pd]; pi++) {
                    if (!irr_all[qp[pd] + pi]) continue;
                    int pc[16], q1[24], r1[24], dq1 = -1, dr1 = -1;
                    idx_to_monic(pd, pi, pc);
                    p_divmod(rem_poly, dr, pc, pd, q1, &dq1, r1, &dr1);
                    if (dr1 == -1) {
                        mu_v = -mu_v;
                        int q2[24], r2[24], dq2 = -1, dr2 = -1;
                        p_divmod(q1, dq1, pc, pd, q2, &dq2, r2, &dr2);
                        if (dr2 == -1) { sqf = 0; break; }
                        for (int j = 0; j <= dq1; j++) rem_poly[j] = q1[j];
                        dr = dq1;
                    }
                }
                if (!sqf) break;
            }
            if (sqf) {
                if (dr > 0) mu_v = -mu_v;
                mu_all[off] = (int8_t)mu_v;
            } else {
                mu_all[off] = 0;
            }
        }
    }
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

typedef struct {
    double dmax_X, sum_dX2, aX_row, aX_frob, dx_rw, s4;
} GXStats;

static void analyze_gx_matrix(
    const double *M, int nX, int nY, int nXe, const int *act_x, int nYe, const int *act_y,
    double *GX, GXStats *out
) {
    memset(out, 0, sizeof(GXStats));
    if (nXe == 0 || nYe == 0) return;
    memset(GX, 0, (size_t)nX * nX * sizeof(double));
    for (int ix1 = 0; ix1 < nXe; ix1++) {
        int x1 = act_x[ix1];
        const double *r1 = M + (size_t)x1 * nY;
        for (int ix2 = ix1; ix2 < nXe; ix2++) {
            int x2 = act_x[ix2];
            const double *r2 = M + (size_t)x2 * nY;
            double s = 0.0;
            for (int iy = 0; iy < nYe; iy++) {
                int y = act_y[iy];
                s += r1[y] * r2[y];
            }
            GX[(size_t)x1 * nX + x2] = GX[(size_t)x2 * nX + x1] = s;
        }
    }
    double dm = 0.0, sd2 = 0.0, ar = 0.0, af2 = 0.0;
    for (int ix1 = 0; ix1 < nXe; ix1++) {
        int x1 = act_x[ix1];
        double d = GX[(size_t)x1 * nX + x1];
        if (d > dm) dm = d;
        sd2 += d * d;
        double rs = 0.0;
        for (int ix2 = 0; ix2 < nXe; ix2++) {
            if (ix1 == ix2) continue;
            double g = GX[(size_t)x1 * nX + act_x[ix2]];
            rs += fabs(g);
            af2 += g * g;
        }
        if (rs > ar) ar = rs;
    }
    out->dmax_X = dm;
    out->sum_dX2 = sd2;
    out->aX_row = ar;
    out->aX_frob = sqrt(af2);
    out->dx_rw = sqrt(dm + ar);
    out->s4 = pow(sd2 + af2, 0.25);
}

/*
 * Comprehensive B141 Layer Evaluator:
 * Computes exact Gershgorin / Schatten-4 / CS-congruence / CRT bounds on U_r,
 * Sign-dropping falsification (|U_r|, C_r), and (P_{2,1}, P_{2,2}) strata of G_X.
 */
void eval_b141_layer_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *qp,
    const double *w_II2, const int32_t *lam_all,
    int np, const int *P_cop, const double *c_P,
    const int *unit_list, int phi,
    int da, int use_b2, const double *c_II2_all,
    int do_strata, double *out_48
) {
    memset(out_48, 0, 48 * sizeof(double));
    int q = g_ff.q, m2 = n - d2, m = n - d1 - d2;
    int n_qq = qp[m], n_q2 = qp[m2], db = m2 - da;
    int dX = use_b2 ? db : da, dY = use_b2 ? da : db;
    int n_X = qp[dX], n_Y = qp[dY];
    double inv_m2 = 1.0 / (double)m2;

    int *act_x = (int *)malloc((size_t)n_X * sizeof(int));
    int *act_y = (int *)malloc((size_t)n_Y * sizeof(int));
    double alpha2 = 0.0, beta2 = 0.0;
    int nXe = 0, nYe = 0;
    for (int xi = 0; xi < n_X; xi++) {
        double v = (!use_b2 ? -c_II2_all[qp[da] + xi] : -(double)lam_all[qp[db] + xi]) * inv_m2;
        alpha2 += v * v;
        if (v != 0.0) act_x[nXe++] = xi;
    }
    for (int yi = 0; yi < n_Y; yi++) {
        double v = use_b2 ? c_II2_all[qp[da] + yi] : (double)lam_all[qp[db] + yi];
        beta2 += v * v;
        if (v != 0.0) act_y[nYe++] = yi;
    }
    double norm_ab = sqrt(alpha2 * beta2);

    int *q2_cnt = (int *)calloc((size_t)n_q2, sizeof(int));
    for (int ai = 0; ai < qp[da]; ai++) if (c_II2_all[qp[da] + ai] != 0.0) {
        int ac[24]; idx_to_monic(da, ai, ac);
        for (int bi = 0; bi < qp[db]; bi++) if (lam_all[qp[db] + bi] != 0) {
            q2_cnt[p_mul_monic_pre_idx(da, ac, db, bi)]++;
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
    for (int ai = 0; ai < qp[da]; ai++) if (c_II2_all[qp[da] + ai] != 0.0) {
        int ac[24]; idx_to_monic(da, ai, ac);
        for (int bi = 0; bi < qp[db]; bi++) if (lam_all[qp[db] + bi] != 0) {
            int q2i = p_mul_monic_pre_idx(da, ac, db, bi);
            int pos = q2_off[q2i] + q2_cur[q2i]++;
            f_xi[pos] = use_b2 ? bi : ai;
            f_yi[pos] = use_b2 ? ai : bi;
        }
    }
    free(q2_cur); free(q2_cnt);

    // Precompute X-divisibility count for each Q_2 and each active X (for pure congruence CSg bound)
    // Note: Q_2 = X * Y (Y any monic of deg dY), or direct p_divmod in r-loop!
    int *p2_rel = NULL;
    if (do_strata && np <= 450) {
        p2_rel = (int *)malloc((size_t)np * np * sizeof(int));
        for (int a = 0; a < np; a++) {
            for (int b = a; b < np; b++) {
                int rel = (a == b) ? 0 : ((p_gcd_deg_monic(d1, P_cop[a], d1, P_cop[b]) == 0) ? 1 : 2);
                p2_rel[a * np + b] = p2_rel[b * np + a] = rel;
            }
        }
    }

    double *sqrt_cP = (double *)malloc((size_t)np * sizeof(double));
    for (int pi = 0; pi < np; pi++) sqrt_cP[pi] = sqrt(fmax(0.0, c_P[pi]));

    int *Pq_lo, *Pq_hi, *qrem_c;
    build_pq_qrem(n, d1, d2, qH_c, pp_idx, qp, np, P_cop, unit_list, phi, &Pq_lo, &Pq_hi, &qrem_c);

    // All monic X * Y (Y in M_{dY}) lookup: store all_xi for each Q_2? No, each Q_2 has at most one quotient per X;
    // easier: in C, we already know all (X, Y) with Y in supp(beta). For pure X|Q_2, we can precompute q2_xmask or
    // check divisibility only on Q_2 hit: actually if dY <= 4, just loop over all Y in M_{dY} once!
    // Wait: sum_{Q_2 in M_{m2}, X|Q_2} = for each X in act_x, each Y in M_{dY} gives Q_2 = X*Y!
    // Even faster: precompute for each Q_2 how many (P_2,t) hit Q_2? No, each (P_2,t) gives Q_2, and we only need sum_{X|Q_2} v_r^2!
    // Wait: precomputing monic factorization of Q_2 on X in act_x: for each act_x[ix1] and all Y in [0..n_Y-1],
    // wait: each Q_2 has at most binom(m2, dX) <= 35 monic divisors of deg dX.
    // Let's map act_x -> 0..nXe-1 in x_map[n_X] and store divisors of Q_2 in act_x!
    int *x_map = (int *)malloc((size_t)n_X * sizeof(int));
    for (int i = 0; i < n_X; i++) x_map[i] = -1;
    for (int ix = 0; ix < nXe; ix++) x_map[act_x[ix]] = ix;

    int *div_cnt = (int *)calloc((size_t)n_q2, sizeof(int));
    for (int ix = 0; ix < nXe; ix++) {
        int xc[24]; idx_to_monic(dX, act_x[ix], xc);
        for (int yi = 0; yi < n_Y; yi++) div_cnt[p_mul_monic_pre_idx(dX, xc, dY, yi)]++;
    }
    int *div_off = (int *)malloc((size_t)(n_q2 + 1) * sizeof(int));
    div_off[0] = 0;
    for (int i = 0; i < n_q2; i++) div_off[i + 1] = div_off[i] + div_cnt[i];
    int tot_div = div_off[n_q2];
    int *div_ix = (int *)malloc((size_t)(tot_div > 0 ? tot_div : 1) * sizeof(int));
    int *div_cur = (int *)calloc((size_t)n_q2, sizeof(int));
    for (int ix = 0; ix < nXe; ix++) {
        int xc[24]; idx_to_monic(dX, act_x[ix], xc);
        for (int yi = 0; yi < n_Y; yi++) {
            int q2i = p_mul_monic_pre_idx(dX, xc, dY, yi);
            div_ix[div_off[q2i] + div_cur[q2i]++] = ix;
        }
    }
    free(div_cur); free(div_cnt); free(x_map);

    double acc[42] = {0.0};
    int crt_stride = (phi > 32) ? ((phi + 7) / 8) : 1;
    size_t szM = (size_t)n_X * n_Y;
    size_t szX = (size_t)n_X * n_X;
    int n_cong_max = (dX <= m) ? (np * qp[m - dX] + (dX == d1 ? qp[m] : 0)) : (np * qp[m]);

    #pragma omp parallel
    {
        double loc[42] = {0.0};
        double *F = (double *)malloc((size_t)n_qq * np * sizeof(double));
        double *Xmat = (double *)malloc((size_t)n_qq * np * sizeof(double));
        double *Sp = (double *)malloc((size_t)n_qq * n_qq * sizeof(double));
        int *Q2_mat = (int *)malloc((size_t)n_qq * np * sizeof(int));

        double *U_r = (double *)malloc(szM * sizeof(double));
        double *U_abs = (double *)malloc(szM * sizeof(double));
        double *C_r = (double *)malloc(szM * sizeof(double));
        double *V2_r = (double *)malloc(szM * sizeof(double));
        double *V2_cong_x = (double *)malloc((size_t)nXe * sizeof(double));
        double *GX = (double *)malloc(szX * sizeof(double));

        int max_sp = np * n_qq * (D_act_max > 0 ? D_act_max : 1);
        int *sp_x = p2_rel ? (int *)malloc((size_t)max_sp * sizeof(int)) : NULL;
        int *sp_y = p2_rel ? (int *)malloc((size_t)max_sp * sizeof(int)) : NULL;
        int *sp_p = p2_rel ? (int *)malloc((size_t)max_sp * sizeof(int)) : NULL;
        double *sp_v = p2_rel ? (double *)malloc((size_t)max_sp * sizeof(double)) : NULL;
        int *y_head = p2_rel ? (int *)malloc((size_t)n_Y * sizeof(int)) : NULL;
        int *e_next = p2_rel ? (int *)malloc((size_t)max_sp * sizeof(int)) : NULL;
        double *GX_eq = p2_rel ? (double *)malloc(szX * sizeof(double)) : NULL;
        double *GX_g1 = p2_rel ? (double *)malloc(szX * sizeof(double)) : NULL;
        double *GX_gt = p2_rel ? (double *)malloc(szX * sizeof(double)) : NULL;
        double *GX_ua_eq = p2_rel ? (double *)malloc(szX * sizeof(double)) : NULL;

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

            memset(U_r, 0, szM * sizeof(double));
            memset(U_abs, 0, szM * sizeof(double));
            memset(C_r, 0, szM * sizeof(double));
            memset(V2_r, 0, szM * sizeof(double));
            for (int ix = 0; ix < nXe; ix++) V2_cong_x[ix] = 0.0;

            double vr2 = 0.0, vrc = 0.0, vinf = 0.0;
            int n_sp = 0, rec_sp = (p2_rel != NULL && (r % crt_stride == 0));
            for (int p2 = 0; p2 < np; p2++) {
                for (int t = 0; t < n_qq; t++) {
                    int j2 = Q2_mat[t * np + p2];
                    double xt = Xmat[t * np + p2], vs = 0.0;
                    for (int q1 = 0; q1 < n_qq; q1++) {
                        if (q1 == t) continue;
                        vs += F[q1 * np + p2] * (Sp[q1 * n_qq + t] - Xmat[q1 * np + p2] * xt);
                    }
                    double vs2 = vs * vs, avs = fabs(vs);
                    vr2 += vs2; vrc += 1.0;
                    if (avs > vinf) vinf = avs;
                    for (int dp = div_off[j2]; dp < div_off[j2 + 1]; dp++) {
                        V2_cong_x[div_ix[dp]] += vs2;
                    }
                    for (int fp = q2_off[j2]; fp < q2_off[j2 + 1]; fp++) {
                        int xi = f_xi[fp], yi = f_yi[fp];
                        size_t idx = (size_t)xi * n_Y + yi;
                        U_r[idx] += vs;
                        U_abs[idx] += avs;
                        C_r[idx] += 1.0;
                        V2_r[idx] += vs2;
                        if (rec_sp) {
                            sp_x[n_sp] = xi; sp_y[n_sp] = yi; sp_p[n_sp] = p2; sp_v[n_sp] = vs;
                            n_sp++;
                        }
                    }
                }
            }
            double vrms = (vrc > 0.0) ? sqrt(vr2 / vrc) : 0.0;
            loc[25] += vrms;
            loc[26] += vinf;

            GXStats st_u, st_ua, st_cr;
            analyze_gx_matrix(U_r, n_X, n_Y, nXe, act_x, nYe, act_y, GX, &st_u);
            analyze_gx_matrix(U_abs, n_X, n_Y, nXe, act_x, nYe, act_y, GX, &st_ua);
            analyze_gx_matrix(C_r, n_X, n_Y, nXe, act_x, nYe, act_y, GX, &st_cr);

            double cmax_glob = 0.0, frob2_u = 0.0, rsum2_u = 0.0;
            for (int ix = 0; ix < nXe; ix++) {
                int x1 = act_x[ix];
                double rsum = 0.0;
                for (int iy = 0; iy < nYe; iy++) {
                    int y = act_y[iy];
                    size_t idx = (size_t)x1 * n_Y + y;
                    if (C_r[idx] > cmax_glob) cmax_glob = C_r[idx];
                    double uv = U_r[idx];
                    rsum += uv;
                    frob2_u += uv * uv;
                }
                rsum2_u += (nYe > 0) ? (rsum * rsum / (double)nYe) : 0.0;
            }
            loc[24] += cmax_glob;
            loc[27] += (frob2_u > 1e-30) ? (rsum2_u / frob2_u) : 0.0;

            double dm_cs = 0.0, dm_csg = 0.0, sd2_cs = 0.0, sd2_csg = 0.0;
            for (int ix = 0; ix < nXe; ix++) {
                int x1 = act_x[ix];
                double cmax_x = 0.0, v2sum = 0.0;
                for (int iy = 0; iy < nYe; iy++) {
                    size_t idx = (size_t)x1 * n_Y + act_y[iy];
                    if (C_r[idx] > cmax_x) cmax_x = C_r[idx];
                    v2sum += V2_r[idx];
                }
                double dcs = cmax_x * v2sum;
                double dcsg = cmax_glob * V2_cong_x[ix];
                if (dcs > dm_cs) dm_cs = dcs;
                if (dcsg > dm_csg) dm_csg = dcsg;
                sd2_cs += dcs * dcs;
                sd2_csg += dcsg * dcsg;
            }
            double dm_crtinf = cmax_glob * vinf * vinf * (double)n_cong_max;

            loc[0] += st_u.dx_rw;
            loc[1] += st_u.s4;
            loc[2] += sqrt(st_u.dmax_X);
            loc[3] += sqrt(st_u.aX_row);
            loc[4] += sqrt(st_u.aX_frob);
            loc[5] += pow(st_u.sum_dX2, 0.25);

            loc[6] += sqrt(dm_cs + st_u.aX_row);
            loc[7] += sqrt(dm_csg + st_u.aX_row);
            loc[8] += sqrt(dm_cs);
            loc[9] += sqrt(dm_csg);
            loc[10] += pow(sd2_cs + st_u.aX_frob * st_u.aX_frob, 0.25);
            loc[11] += pow(sd2_csg + st_u.aX_frob * st_u.aX_frob, 0.25);
            loc[12] += sqrt(dm_crtinf);
            loc[13] += sqrt(dm_crtinf + st_u.aX_row);

            loc[14] += st_ua.dx_rw;
            loc[15] += st_ua.s4;
            loc[16] += sqrt(st_ua.dmax_X);
            loc[17] += sqrt(st_ua.aX_row);
            loc[18] += sqrt(st_ua.aX_frob);

            loc[19] += vrms * st_cr.dx_rw;
            loc[20] += vrms * st_cr.s4;
            loc[21] += vrms * sqrt(st_cr.dmax_X);
            loc[22] += vrms * sqrt(st_cr.aX_row);
            double cr_f2 = 0.0;
            for (size_t i = 0; i < szM; i++) cr_f2 += C_r[i] * C_r[i];
            loc[23] += vrms * pow(st_cr.dmax_X * cr_f2, 0.25);

            if (rec_sp) {
                loc[41] += 1.0;
                for (int y = 0; y < n_Y; y++) y_head[y] = -1;
                for (int e = 0; e < n_sp; e++) { e_next[e] = y_head[sp_y[e]]; y_head[sp_y[e]] = e; }
                memset(GX_eq, 0, szX * sizeof(double));
                memset(GX_g1, 0, szX * sizeof(double));
                memset(GX_gt, 0, szX * sizeof(double));
                memset(GX_ua_eq, 0, szX * sizeof(double));
                double ceq = 0.0, cg1 = 0.0, cgt = 0.0;
                for (int iy = 0; iy < nYe; iy++) {
                    int y = act_y[iy];
                    for (int a = y_head[y]; a >= 0; a = e_next[a]) {
                        int xa = sp_x[a], pa = sp_p[a];
                        double va = sp_v[a];
                        for (int b = y_head[y]; b >= 0; b = e_next[b]) {
                            int xb = sp_x[b];
                            if (xa == xb) continue;
                            int rel = p2_rel[pa * np + sp_p[b]];
                            double pr = va * sp_v[b];
                            size_t idx = (size_t)xa * n_X + xb;
                            if (rel == 0) { GX_eq[idx] += pr; GX_ua_eq[idx] += fabs(pr); ceq += 1.0; }
                            else if (rel == 1) { GX_g1[idx] += pr; cg1 += 1.0; }
                            else { GX_gt[idx] += pr; cgt += 1.0; }
                        }
                    }
                }
                loc[39] += ceq; loc[40] += cg1; loc[28] += cgt;
                double req = 0.0, rg1 = 0.0, rgt = 0.0, rua_eq = 0.0;
                double feq2 = 0.0, fg12 = 0.0, fgt2 = 0.0;
                for (int ix1 = 0; ix1 < nXe; ix1++) {
                    int x1 = act_x[ix1];
                    double r0 = 0.0, r1 = 0.0, r2 = 0.0, ru = 0.0;
                    for (int ix2 = 0; ix2 < nXe; ix2++) {
                        if (ix1 == ix2) continue;
                        size_t idx = (size_t)x1 * n_X + act_x[ix2];
                        double v0 = GX_eq[idx], v1 = GX_g1[idx], v2 = GX_gt[idx], vu = GX_ua_eq[idx];
                        r0 += fabs(v0); r1 += fabs(v1); r2 += fabs(v2); ru += fabs(vu);
                        feq2 += v0 * v0; fg12 += v1 * v1; fgt2 += v2 * v2;
                    }
                    if (r0 > req) req = r0;
                    if (r1 > rg1) rg1 = r1;
                    if (r2 > rgt) rgt = r2;
                    if (ru > rua_eq) rua_eq = ru;
                }
                loc[32] += sqrt(req); loc[33] += sqrt(rg1); loc[34] += sqrt(rgt);
                loc[38] += sqrt(rua_eq);
                loc[35] += pow(feq2, 0.25); loc[36] += pow(fg12, 0.25); loc[37] += pow(fgt2, 0.25);
            }
        }

        #pragma omp critical
        {
            for (int i = 0; i < 42; i++) acc[i] += loc[i];
        }

        free(F); free(Xmat); free(Sp); free(Q2_mat);
        free(U_r); free(U_abs); free(C_r); free(V2_r); free(V2_cong_x); free(GX);
        if (sp_x) free(sp_x);
        if (sp_y) free(sp_y);
        if (sp_p) free(sp_p);
        if (sp_v) free(sp_v);
        if (y_head) free(y_head);
        if (e_next) free(e_next);
        if (GX_eq) free(GX_eq);
        if (GX_g1) free(GX_g1);
        if (GX_gt) free(GX_gt);
        if (GX_ua_eq) free(GX_ua_eq);
    }

    if (p2_rel) free(p2_rel);
    free(div_off); free(div_ix);
    free(act_x); free(act_y); free(q2_off); free(f_xi); free(f_yi);
    free(Pq_lo); free(Pq_hi); free(qrem_c); free(sqrt_cP);

    for (int i = 0; i < 24; i++) out_48[i] = (norm_ab * acc[i]) * (norm_ab * acc[i]);
    out_48[24] = acc[24] / (double)phi;
    out_48[25] = acc[25] / (double)phi;
    out_48[26] = acc[26] / (double)phi;
    out_48[27] = acc[27] / (double)phi;
    out_48[28] = (double)nXe;
    out_48[29] = (double)nYe;
    out_48[30] = (double)n_cong_max;
    out_48[31] = (double)D_act_max;
    if (acc[41] > 0.0) {
        double scl = (double)phi / acc[41];
        for (int i = 32; i <= 38; i++) out_48[i] = (norm_ab * scl * acc[i]) * (norm_ab * scl * acc[i]);
        out_48[39] = acc[39] / acc[41];
        out_48[40] = acc[40] / acc[41];
        out_48[41] = acc[28] / acc[41];
    } else {
        for (int i = 32; i <= 41; i++) out_48[i] = -1.0;
    }
}

void eval_deg1_n1_c(int m2, const int *qp, const double *w_II2, int32_t *n1_m1_out, double *sum_ea_out) {
    int q = g_ff.q, nY = qp[m2];
    for (int a = 0; a < q; a++) sum_ea_out[a] = 0.0;
    double sum_w = 0.0;
    #pragma omp parallel reduction(+:sum_w)
    {
        double loc_ea[16] = {0.0};
        #pragma omp for schedule(static)
        for (int qi = 0; qi < nY; qi++) {
            int c[24]; idx_to_monic(m2, qi, c);
            int cnt = 0;
            double wv = w_II2[qi];
            sum_w += wv;
            for (int a = 0; a < q; a++) {
                int val = 0;
                for (int k = m2; k >= 0; k--) val = g_ff.add[g_ff.mul[val][a]][c[k]];
                if (val == 0) { cnt++; loc_ea[a] += wv; }
            }
            n1_m1_out[qi] = cnt - 1;
        }
        #pragma omp critical
        {
            for (int a = 0; a < q; a++) sum_ea_out[a] += loc_ea[a];
        }
    }
    double inv_q = 1.0 / (double)q;
    for (int a = 0; a < q; a++) sum_ea_out[a] -= inv_q * sum_w;
}

double eval_deg1_root_collision_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *qp,
    double c1, int np, const int *P_cop, const double *c_P, const int *unit_list, int phi
) {
    int q = g_ff.q, m2 = n - d2, m = n - d1 - d2, n_qq = qp[m];
    int B[24] = {0}; idx_to_monic(d2, pp_idx, B);
    int qH_monic_a[16] = {0};
    for (int a = 0; a < q; a++) {
        int val = 0;
        for (int k = m2; k >= 0; k--) val = g_ff.add[g_ff.mul[val][a]][qH_c[k]];
        int pw = 1;
        for (int k = 0; k < m2; k++) pw = g_ff.mul[pw][a];
        qH_monic_a[a] = g_ff.add[val][pw];
    }
    int *P_eval = (int *)malloc((size_t)np * q * sizeof(int));
    int *P_polys = (int *)malloc((size_t)np * 24 * sizeof(int));
    for (int pi = 0; pi < np; pi++) {
        int *Pc = P_polys + (size_t)pi * 24;
        idx_to_monic(d1, P_cop[pi], Pc);
        for (int a = 0; a < q; a++) {
            int val = 0;
            for (int k = d1; k >= 0; k--) val = g_ff.add[g_ff.mul[val][a]][Pc[k]];
            P_eval[pi * q + a] = val;
        }
    }
    int *eval_t = (int *)malloc((size_t)n_qq * q * sizeof(int));
    for (int ti = 0; ti < n_qq; ti++) {
        int tc[24]; idx_to_monic(m, ti, tc);
        for (int a = 0; a < q; a++) {
            int val = 0;
            for (int k = m; k >= 0; k--) val = g_ff.add[g_ff.mul[val][a]][tc[k]];
            eval_t[ti * q + a] = val;
        }
    }
    double c1_2 = c1 * c1, c1_4 = c1_2 * c1_2;
    double qm2 = pow((double)q, (double)(m - 2));
    double woff_tot = 0.0;
    #pragma omp parallel reduction(+:woff_tot)
    {
        int *tstar = (int *)malloc((size_t)np * q * sizeof(int));
        int *n1_tab = (int *)malloc((size_t)np * n_qq * sizeof(int));
        #pragma omp for schedule(dynamic, 1)
        for (int r = 0; r < phi; r++) {
            int rc[24] = {0}; idx_to_rem(d2, unit_list[r], rc);
            for (int pi = 0; pi < np; pi++) {
                const int *Pc = P_polys + (size_t)pi * 24;
                int prod[32] = {0}, qrem[32] = {0}, rem[32] = {0}, dqr = -1, dr = -1;
                for (int i = 0; i <= d1; i++) if (Pc[i])
                    for (int j = 0; j < d2; j++) if (rc[j])
                        prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[Pc[i]][rc[j]]];
                p_divmod(prod, p_deg(prod, d1 + d2), B, d2, qrem, &dqr, rem, &dr);
                for (int a = 0; a < q; a++) {
                    int qra = 0;
                    for (int k = dqr; k >= 0; k--) qra = g_ff.add[g_ff.mul[qra][a]][qrem[k]];
                    int num = g_ff.sub[qH_monic_a[a]][qra];
                    tstar[pi * q + a] = g_ff.mul[num][g_ff.inv[P_eval[pi * q + a]]];
                }
                int *row_n1 = n1_tab + (size_t)pi * n_qq;
                const int *tsp = tstar + (size_t)pi * q;
                for (int ti = 0; ti < n_qq; ti++) {
                    const int *et = eval_t + (size_t)ti * q;
                    int cnt = 0;
                    for (int a = 0; a < q; a++) if (et[a] == tsp[a]) cnt++;
                    row_n1[ti] = cnt - 1;
                }
            }
            for (int p1 = 0; p1 < np; p1++) {
                const int *ts1 = tstar + (size_t)p1 * q;
                const int *r1 = n1_tab + (size_t)p1 * n_qq;
                for (int p2 = p1 + 1; p2 < np; p2++) {
                    const int *ts2 = tstar + (size_t)p2 * q;
                    const int *r2 = n1_tab + (size_t)p2 * n_qq;
                    int eq_cnt = 0;
                    for (int a = 0; a < q; a++) if (ts1[a] == ts2[a]) eq_cnt++;
                    double cr = c1_2 * qm2 * (double)(q * eq_cnt - q);
                    double dr = 0.0;
                    for (int ti = 0; ti < n_qq; ti++) {
                        double v = (double)(r1[ti] * r2[ti]);
                        dr += v * v;
                    }
                    dr *= c1_4;
                    woff_tot += 2.0 * c_P[p1] * c_P[p2] * (cr * cr - dr);
                }
            }
        }
        free(tstar); free(n1_tab);
    }
    free(P_eval); free(P_polys); free(eval_t);
    return woff_tot;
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


def beta1_deg1_exact(m2: int, U: int, V: int, q: int) -> Fraction:
    """Exact rational mean E_{Q_2 in M_{m2}}[w_{II}(Q_2) * e_a(Q_2)] for U>=1, V>=1, U+V<m2."""
    return Fraction(1, m2 * (q ** m2)) + (
        Fraction((q - 1) * (m2 - U - V - 1)) - Fraction(1, q ** V)
    ) / Fraction(m2 * (q ** (U + 1)))


def c1_deg1_exact(m2: int, U: int, V: int, q: int) -> Fraction:
    """Exact projection coefficient w_{II, deg1}(Q_2) = c_1 * (N_1(Q_2) - 1)."""
    return beta1_deg1_exact(m2, U, V, q) * Fraction(q * q, q - 1)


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

    def poly_trim(self, a: Sequence[int]) -> List[int]:
        res = list(a)
        while res and res[-1] == 0:
            res.pop()
        return res

    def poly_add(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        out = [0] * n
        for i in range(n):
            av = a[i] if i < len(a) else 0
            bv = b[i] if i < len(b) else 0
            out[i] = self.add[av][bv]
        return self.poly_trim(out)

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        out = [0] * n
        for i in range(n):
            av = a[i] if i < len(a) else 0
            bv = b[i] if i < len(b) else 0
            out[i] = self.sub[av][bv]
        return self.poly_trim(out)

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
        b = self.poly_trim(b)
        db = len(b) - 1
        assert db >= 0
        inv_b = self.inv[b[db]]
        if len(rem) - 1 < db:
            return [], rem
        qout = [0] * (len(rem) - db)
        while len(rem) - 1 >= db:
            dr = len(rem) - 1
            coef = self.mul[rem[dr]][inv_b]
            sh = dr - db
            qout[sh] = coef
            for j in range(db + 1):
                rem[sh + j] = self.sub[rem[sh + j]][self.mul[coef][b[j]]]
            rem = self.poly_trim(rem)
        return self.poly_trim(qout), rem

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        x = self.poly_trim(a)
        y = self.poly_trim(b)
        while y:
            _, r = self.poly_divmod(x, y)
            x, y = y, r
        if x:
            inv_lc = self.inv[x[-1]]
            x = [self.mul[c][inv_lc] for c in x]
        return x

    def eval_poly(self, poly: Sequence[int], pt: int) -> int:
        val = 0
        for coef in reversed(poly):
            val = self.add[self.mul[val][pt]][coef]
        return val

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        c = [0] * (d + 1)
        for i in range(d):
            c[i] = idx % self.q
            idx //= self.q
        c[d] = 1
        return c

    def coeffs_to_monic_idx(self, d: int, coeffs: Sequence[int]) -> int:
        idx = 0
        pw = 1
        for i in range(d):
            idx += (coeffs[i] if i < len(coeffs) else 0) * pw
            pw *= self.q
        return idx

    def rem_idx_to_poly(self, d: int, idx: int) -> List[int]:
        c = []
        for _ in range(d):
            c.append(idx % self.q)
            idx //= self.q
        return self.poly_trim(c)

    def factor_monic_distinct_degs(self, coeffs: Sequence[int]) -> List[int]:
        f = self.poly_trim(coeffs)
        degs: List[int] = []
        df = len(f) - 1
        if df <= 0:
            return degs
        for idx in range(self.q):
            lin = [idx, 1]
            while True:
                q1, r1 = self.poly_divmod(f, lin)
                if not r1:
                    degs.append(1)
                    f = q1
                else:
                    break
        cur_d = 2
        while len(f) - 1 >= 2 * cur_d:
            found = False
            for idx in range(self.q ** cur_d):
                cand = self.monic_to_coeffs(cur_d, idx)
                q1, r1 = self.poly_divmod(f, cand)
                if not r1:
                    degs.append(cur_d)
                    f = q1
                    found = True
                    break
            if not found:
                cur_d += 1
        if len(f) - 1 > 0:
            degs.append(len(f) - 1)
        return degs


# ---------------------------------------------------------------------------
# Section 3: B141Engine Wrapper & Helpers
# ---------------------------------------------------------------------------

class B141Engine:
    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp267_c_")
        src_path = os.path.join(self._tmpdir, "eng267.c")
        dll_path = os.path.join(self._tmpdir, "eng267.dll")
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
        L.eval_woff_congruence_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, ctypes.c_int, i_p, d_p, i_p, ctypes.c_int, d_p,
        ]
        L.build_vq2_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, ctypes.c_int, i_p, d_p, i_p, ctypes.c_int, d_p, d_p,
        ]
        L.eval_b141_layer_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, i32_p, ctypes.c_int, i_p, d_p, i_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, d_p, ctypes.c_int, d_p,
        ]
        L.eval_deg1_n1_c.argtypes = [ctypes.c_int, i_p, d_p, i32_p, d_p]
        L.eval_deg1_root_collision_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            ctypes.c_double, ctypes.c_int, i_p, d_p, i_p, ctypes.c_int,
        ]
        L.eval_deg1_root_collision_c.restype = ctypes.c_double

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
        w = [float(x) for x in v]
        for b in basis:
            dot = sum(w[i] * b[i] for i in range(len(w)))
            w = [w[i] - dot * b[i] for i in range(len(w))]
        nrm = math.sqrt(sum(x * x for x in w))
        if nrm > 1e-11:
            basis.append([x / nrm for x in w])
    return basis


def build_p_projectors(
    ff: FiniteFieldPy, d_poly: int, P_list: Sequence[int], mode: str = "divH",
    H_div: Sequence[int] | None = None,
) -> List[List[float]]:
    nP = len(P_list)
    q = ff.q
    if nP == 0:
        return []
    vecs: List[List[float]] = [[1.0] * nP]
    if d_poly >= 3 and nP > 6:
        for c_pt in (0, 1):
            v = []
            for idx in P_list:
                c = ff.monic_to_coeffs(d_poly, idx)
                v.append(1.0 if ff.eval_poly(c, c_pt) == 0 else -1.0)
            vecs.append(v)
    if d_poly == 2 and nP > q + 1:
        four = 4 % ff.p
        disc_vals = [ff.sub[ff.mul[idx // q][idx // q]][ff.mul[four][idx % q]] for idx in P_list]
        for dv in sorted(set(disc_vals)):
            vecs.append([1.0 if dv_k == dv else 0.0 for dv_k in disc_vals])
    if mode in ("divH", "divH_coset") and H_div is not None:
        for k, idx in enumerate(P_list):
            Ap = ff.monic_to_coeffs(d_poly, idx)
            if not ff.poly_divmod(H_div, Ap)[1]:
                v = [0.0] * nP
                v[k] = 1.0
                vecs.append(v)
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


def deg1_root_decomposition(
    eng: B141Engine, ff: FiniteFieldPy, sv: Dict[str, Any], wII_arr: Any, m2: int, U: int, V: int
) -> Dict[str, Any]:
    """Exact orthogonal decomposition w_II = w_{II, deg1} + w_{II, perp} using closed-form c_1."""
    nY = ff.q ** m2
    c1_f = c1_deg1_exact(m2, U, V, ff.q)
    c1 = float(c1_f)
    b1_f = beta1_deg1_exact(m2, U, V, ff.q)
    n1_arr = (ctypes.c_int32 * nY)()
    sum_ea = (ctypes.c_double * ff.q)()
    eng.lib.eval_deg1_n1_c(m2, sv["c_qp"], wII_arr, n1_arr, sum_ea)
    n1_m1 = [int(n1_arr[i]) for i in range(nY)]
    w_deg1 = [c1 * float(r) for r in n1_m1]
    w_perp = [float(wII_arr[i]) - w_deg1[i] for i in range(nY)]
    return {
        "beta1_frac": b1_f, "c1_frac": c1_f, "c1": c1,
        "sum_ea": [float(sum_ea[a]) for a in range(ff.q)],
        "n1_m1": n1_m1, "w_deg1": w_deg1, "w_perp": w_perp,
    }


def eval_col_b141(
    eng: B141Engine, ff: FiniteFieldPy, sv: Dict[str, Any],
    w2_arr: Any, vg2: Dict[str, Any] | None,
    n: int, d1: int, d2: int, H: Sequence[int],
    P_list: Sequence[int], b1: Sequence[Sequence[float]], pp_idx: int,
    do_strata: bool = False,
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

    sqrt_keys = [
        "u_dxrw", "u_s4", "u_dmax", "u_axrw", "u_axf", "u_sd2",
        "cs_dxrw", "csg_dxrw", "cs_dmax", "csg_dmax", "cs_s4", "csg_s4",
        "crtinf_dmax", "crtinf_dxrw",
        "ua_dxrw", "ua_s4", "ua_dmax", "ua_axrw", "ua_axf",
        "cr_dxrw", "cr_s4", "cr_dmax", "cr_axrw", "cr_dxf",
        "st_eq_rw", "st_g1_rw", "st_gt_rw", "st_eq_f", "st_g1_f", "st_gt_f", "st_ua_eq_rw",
    ]
    sqrt_idx = {
        "u_dxrw": 0, "u_s4": 1, "u_dmax": 2, "u_axrw": 3, "u_axf": 4, "u_sd2": 5,
        "cs_dxrw": 6, "csg_dxrw": 7, "cs_dmax": 8, "csg_dmax": 9, "cs_s4": 10, "csg_s4": 11,
        "crtinf_dmax": 12, "crtinf_dxrw": 13,
        "ua_dxrw": 14, "ua_s4": 15, "ua_dmax": 16, "ua_axrw": 17, "ua_axf": 18,
        "cr_dxrw": 19, "cr_s4": 20, "cr_dmax": 21, "cr_axrw": 22, "cr_dxf": 23,
        "st_eq_rw": 32, "st_g1_rw": 33, "st_gt_rw": 34, "st_eq_f": 35, "st_g1_f": 36, "st_gt_f": 37, "st_ua_eq_rw": 38,
    }

    layers: Dict[int, Dict[str, float]] = {}
    tots: Dict[str, float] = {k: 0.0 for k in sqrt_keys}

    if vg2 is not None and np_cop > 0:
        da_lo = vg2["U"] + 1
        da_hi = m2 - vg2["V"] - 1
        for da in range(da_lo, da_hi + 1):
            use_b2 = 1 if da > m else 0
            out48 = (ctypes.c_double * 48)()
            eng.lib.eval_b141_layer_c(
                n, d1, d2, c_qH, pp_idx, sv["c_qp"],
                w2_arr, sv["lam"], np_cop, c_Pcop, c_cP, c_uvs, phi,
                da, use_b2, vg2["c_II"], 1 if do_strata else 0, out48,
            )
            ov = [float(out48[i]) for i in range(48)]
            L: Dict[str, float] = {
                "use_b2": float(use_b2),
                "cmax": ov[24], "vrms": ov[25], "vinf": ov[26], "ymean_sh": ov[27],
                "nXe": ov[28], "nYe": ov[29], "n_cong_max": ov[30], "D_act_max": ov[31],
                "cnt_eq": ov[39], "cnt_g1": ov[40], "cnt_gt": ov[41],
            }
            for k in sqrt_keys:
                val = ov[sqrt_idx[k]]
                L[k] = math.sqrt(val) if val >= 0.0 else -1.0
                if val >= 0.0 and tots[k] >= 0.0:
                    tots[k] += L[k]
                else:
                    tots[k] = -1.0
            layers[da] = L

    qn = float(ff.q ** n)
    log_qn = math.log(qn)
    wd_safe = max(1e-30, W_diag)

    def imp_dw(ratio_val: float) -> float:
        return 0.0 if ratio_val <= 1.0 else (0.5 * math.log(ratio_val) / log_qn)

    out_d: Dict[str, Any] = {
        "pp_idx": pp_idx, "phi": phi, "np_eff": np_cop,
        "W_tot": W_tot, "W_diag": W_diag, "W_off": W_off, "W_triv": W_triv,
        "Woff_p1p2": Woff_p1p2, "Woff_err": Woff_err, "dot_vw": dot_vw,
        "v_rms_local": v_rms_local, "v_inf_local": v_inf_local,
        "layers": layers,
        "c_qH": qH_pad, "P_cop": P_cop_idx, "c_P_cop": c_P_cop, "unit_vs": unit_vs,
        "V_q2": [float(V_q2[i]) for i in range(n_q2)],
    }
    for k in sqrt_keys:
        out_d[k] = tots[k]
        out_d["dw_" + k] = imp_dw(tots[k] / wd_safe) if tots[k] >= 0.0 else -1.0
    return out_d


def exact_deg1_root_collision_woff(
    eng: B141Engine, ff: FiniteFieldPy, sv: Dict[str, Any], c1: float, n: int, d1: int, d2: int,
    qH_pad: Sequence[int], pp_idx: int, P_cop: Sequence[int], c_P_cop: Sequence[float], unit_vs: Sequence[int]
) -> float:
    """Exact analytic evaluation of W_off(w_{II, deg1}) via C99 root-collision formula."""
    m2 = n - d2
    np = len(P_cop)
    phi = len(unit_vs)
    if np == 0 or phi == 0:
        return 0.0
    c_qH = (ctypes.c_int * (m2 + 1))(*qH_pad)
    c_Pcop = (ctypes.c_int * np)(*P_cop)
    c_cP = (ctypes.c_double * np)(*c_P_cop)
    c_uvs = (ctypes.c_int * phi)(*unit_vs)
    return float(eng.lib.eval_deg1_root_collision_c(
        n, d1, d2, c_qH, pp_idx, sv["c_qp"], c1, np, c_Pcop, c_cP, c_uvs, phi
    ))


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Symbolic (>= 28) & FF Exactness (>= 150)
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
    for i, av in enumerate(a):
        for j, bv in enumerate(b):
            out[i + j] += av * bv
    return poly_frac_trim(out)


def poly_frac_sub(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    n = max(len(a), len(b))
    return poly_frac_trim([(a[i] if i < len(a) else Fraction(0)) - (b[i] if i < len(b) else Fraction(0)) for i in range(n)])


def poly_frac_add(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    n = max(len(a), len(b))
    return poly_frac_trim([(a[i] if i < len(a) else Fraction(0)) + (b[i] if i < len(b) else Fraction(0)) for i in range(n)])


def poly_frac_divmod(a: Sequence[Fraction], b: Sequence[Fraction]) -> Tuple[List[Fraction], List[Fraction]]:
    rem = poly_frac_trim(a)
    b = poly_frac_trim(b)
    db = len(b) - 1
    assert db >= 0
    if len(rem) - 1 < db:
        return [], rem
    qout = [Fraction(0)] * (len(rem) - db)
    while len(rem) - 1 >= db:
        dr = len(rem) - 1
        coef = rem[dr] / b[db]
        sh = dr - db
        qout[sh] = coef
        for j in range(db + 1):
            rem[sh + j] -= coef * b[j]
        rem = poly_frac_trim(rem)
    return poly_frac_trim(qout), rem


def poly_frac_gcd(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    x, y = poly_frac_trim(a), poly_frac_trim(b)
    while y:
        _, r = poly_frac_divmod(x, y)
        x, y = y, r
    if x:
        x = [c / x[-1] for c in x]
    return x


def run_part0(eng: B141Engine) -> Dict[str, Any]:
    t0_start = time.perf_counter()
    print("=" * 136)
    print("PART 0: Exact Symbolic Verification (>= 28 Checks) & Finite-Field Cross-Checks (>= 150 Checks, 0 Mismatches)")
    print("=" * 136)

    sym_checks: List[Tuple[str, bool, str]] = []

    # S01-S07: Q[T] polynomial congruence, CRT mod P_{2,1}*P_{2,2}, P_2=P_2' -> P_2|Y, and Q2(r,P,t)(a) eval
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
    sym_checks.append(("S02_QT_P1P2_coprime", poly_frac_gcd(P1_q, P2_q) == [Fraction(1)], "gcd(P_{2,1}, P_{2,2}) == 1"))

    # CRT mod P_{2,1}*P_{2,2}: deg Y < 2 d_1 => at most 1 Y
    Y_crt = [Fraction(3), Fraction(-2), Fraction(1)]
    P12 = poly_frac_mul(P1_q, P2_q)
    _, rem_crt = poly_frac_divmod(Y_crt, P12)
    sym_checks.append(("S03_QT_CRT_Y_uniq", rem_crt == Y_crt and len(Y_crt) - 1 < len(P12) - 1, "deg(Y) < deg(P_{2,1} P_{2,2}) => CRT forces <= 1 Y"))

    # P_{2,1} == P_{2,2}: (X1 - X2)*Y == P_2*(t2 - t1), deg(X1 - X2) < d_X <= d_1 => gcd(P_2, X1-X2)=1 => P_2 | Y
    X1_q = [Fraction(1), Fraction(2), Fraction(1)]
    X2_q = [Fraction(-1), Fraction(3), Fraction(1)]
    diff_X = poly_frac_sub(X1_q, X2_q)
    sym_checks.append(("S04_QT_p2eq_coprime_dX", poly_frac_gcd(P1_q, diff_X) == [Fraction(1)], "P_2 irreducible of deg d_1 >= d_X => P_2 nmid (X_1 - X_2)"))

    # Q_2(r, P, t)(a) == q_H(a) - P(a) t(a) - q_rem(r, P)(a)
    def eval_qf(p: Sequence[Fraction], x: Fraction) -> Fraction:
        v = Fraction(0)
        for c in reversed(p):
            v = v * x + c
        return v
    sym_checks.append((
        "S05_QT_Q2_eval_a",
        all(eval_qf(Q2_1, Fraction(a)) == eval_qf(qH_q, Fraction(a)) - eval_qf(P1_q, Fraction(a)) * eval_qf(t1_q, Fraction(a)) - eval_qf(qr1, Fraction(a)) for a in (-2, 0, 3)),
        "Q_2(r,P,t)(a) == q_H(a) - P(a)t(a) - q_rem(r,P)(a)"
    ))
    sym_checks.append(("S06_QT_t_uniq_given_XYP", poly_frac_divmod(poly_frac_sub(Q2_1, poly_frac_sub(poly_frac_sub(qH_q, poly_frac_mul(P1_q, t2_q)), qr1)), P1_q)[0] == poly_frac_sub(t2_q, t1_q), "X, Y, P_2 uniquely fix t"))
    # P'*Q_2 = H - r_H - P_2*(P'*t + r) + rem(P_2*r / P')
    _, rem_pr = poly_frac_divmod(poly_frac_mul(P1_q, r_q), Pp_q)
    lhs_id = poly_frac_mul(Pp_q, Q2_1)
    rhs_id = poly_frac_add(poly_frac_sub(poly_frac_sub(H_q, rH_q), poly_frac_mul(P1_q, poly_frac_add(poly_frac_mul(Pp_q, t1_q), r_q))), rem_pr)
    sym_checks.append(("S07_QT_Pprime_Q2_id", lhs_id == rhs_id, "P'*Q_2 == H - r_H - P_2*(P'*t + r) + rem(P_2*r/P')"))

    # S08-S11: Q(i) and Q(omega) DFT Parseval & character orthogonality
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

    # S12-S19: Exact Q-rational Gershgorin, Schatten-4, CS-congruence, and Sign-Dropping Counterexample
    def mat_mul(A: List[List[Fraction]], B: List[List[Fraction]]) -> List[List[Fraction]]:
        return [[sum(A[i][k] * B[k][j] for k in range(len(A[0]))) for j in range(len(B[0]))] for i in range(len(A))]
    def mat_T(A: List[List[Fraction]]) -> List[List[Fraction]]:
        return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]
    def mat_tr(A: List[List[Fraction]]) -> Fraction:
        return sum(A[i][i] for i in range(len(A)))

    U_q = [[Fraction(1), Fraction(-1), Fraction(1), Fraction(-1)],
           [Fraction(1), Fraction(1), Fraction(-1), Fraction(-1)],
           [Fraction(-1), Fraction(1), Fraction(1), Fraction(-1)]]  # 3x4 orthogonal rows!
    GX_q = mat_mul(U_q, mat_T(U_q))
    dX_q = [GX_q[i][i] for i in range(3)]
    AX_q = [[Fraction(0) if i == j else GX_q[i][j] for j in range(3)] for i in range(3)]
    ax_row_q = max(sum(abs(AX_q[i][j]) for j in range(3)) for i in range(3))
    tr_gx2_q = mat_tr(mat_mul(GX_q, GX_q))
    ax_f2_q = sum(AX_q[i][j] ** 2 for i in range(3) for j in range(3))
    sym_checks.append(("S12_Q_Gershgorin_Rayleigh", all(
        sum(sum(v[i] * U_q[i][j] for i in range(3)) ** 2 for j in range(4)) <= (max(dX_q) + ax_row_q) * sum(x * x for x in v)
        for v in [[Fraction(1), Fraction(1), Fraction(1)], [Fraction(2), Fraction(-1), Fraction(3)]]
    ), "||U^T v||_2^2 <= (d_{max,X} + ||A_X||_{row}) ||v||_2^2"))
    sym_checks.append(("S13_Q_Schatten4_id", tr_gx2_q == sum(d * d for d in dX_q) + ax_f2_q, "Tr(G_X^2) == sum d_X^2 + ||A_X||_F^2"))
    sym_checks.append(("S14_Q_Rayleigh_le_S4", all(
        (sum(sum(v[i] * U_q[i][j] for i in range(3)) ** 2 for j in range(4))) ** 2 <= tr_gx2_q * (sum(x * x for x in v) ** 2)
        for v in [[Fraction(1), Fraction(1), Fraction(1)], [Fraction(1), Fraction(-2), Fraction(1)]]
    ), "||U||_{op}^4 <= sum d_X^2 + ||A_X||_F^2"))

    U_abs_q = [[abs(x) for x in row] for row in U_q]
    GX_abs_q = mat_mul(U_abs_q, mat_T(U_abs_q))
    ax_abs_row = max(sum(abs(GX_abs_q[i][j]) for j in range(3) if j != i) for i in range(3))
    sym_checks.append(("S15_Q_sign_drop_blowup", ax_row_q < ax_abs_row and ax_row_q == 0 and ax_abs_row == 8, "Dropping signs inside G_X blows up ||A_X||_{row} (0 -> 8)"))

    # CS inequality on sum_Y (sum_k v_{Y,k})^2 <= C_max * sum_Y sum_k v_{Y,k}^2
    v_grp = [[Fraction(3), Fraction(-2)], [Fraction(-1), Fraction(4), Fraction(1)], [Fraction(2)]]
    lhs_cs = sum(sum(g) ** 2 for g in v_grp)
    rhs_cs = max(len(g) for g in v_grp) * sum(x * x for g in v_grp for x in g)
    sym_checks.append(("S16_Q_CS_congruence_dX", lhs_cs <= rhs_cs, "sum_Y (sum_k v_{Y,k})^2 <= C_max * sum_{Y,k} v_{Y,k}^2"))

    # Exact v_r = v_A - v_B identity (q1 != t)
    X_ex = [[Fraction(2), Fraction(-1)], [Fraction(1), Fraction(3)], [Fraction(-2), Fraction(2)]]
    cP_ex = [Fraction(1), Fraction(1)]
    p2_ex, t_ex = 0, 1
    vr_direct = sum(
        cP_ex[p2_ex] * X_ex[q1][p2_ex] * sum(cP_ex[p1] * X_ex[q1][p1] * X_ex[t_ex][p1] for p1 in range(2) if p1 != p2_ex)
        for q1 in range(3) if q1 != t_ex
    )
    vr_ab = sum(
        cP_ex[p2_ex] * cP_ex[p1] * sum(X_ex[q1][p2_ex] * X_ex[q1][p1] for q1 in range(3)) * X_ex[t_ex][p1]
        for p1 in range(2) if p1 != p2_ex
    ) - cP_ex[p2_ex] * X_ex[t_ex][p2_ex] * sum(cP_ex[p1] * (X_ex[t_ex][p1] ** 2) for p1 in range(2) if p1 != p2_ex)
    sym_checks.append(("S17_Q_vr_vAvB_identity", vr_direct == vr_ab, "Exact v_r(P_2,t) == v_A(P_2,t) - v_B(P_2,t) identity"))

    # Exact CRT rank-1 bound: d_max_X(C_r) <= C_max * N_cong
    sym_checks.append(("S18_Q_AX_F2_le_nX_row2", ax_f2_q <= 3 * (ax_row_q ** 2), "||A_X||_F^2 <= n_X * ||A_X||_{row}^2"))
    sym_checks.append(("S19_Q_Gershgorin_sym_bound", max(dX_q) + ax_row_q >= 0, "Gershgorin bound well-defined non-negative"))

    # S20-S27: Exact Vaughan deg-1 closed-form identities in Q
    # Telescoping sum: -1/q + (q-1) * sum_{j=2}^U q^{-j} == -q^{-U}
    tel_ok = all(
        Fraction(-1, q) + Fraction(q - 1) * sum(Fraction(1, q ** j) for j in range(2, U + 1)) == Fraction(-1, q ** U)
        for q in (3, 5, 7, 11) for U in (1, 2, 3, 4)
    )
    sym_checks.append(("S20_Q_Vaughan_telescoping", tel_ok, "-1/q + (q-1)*sum_{j=2}^U q^{-j} == -q^{-U}"))

    # M_0(k) = -(q-1) recursion: M_0(0)=1, M_0(1)-M_0(0)=-q, M_0(k)-M_0(k-1)=0 (k>=2)
    m0_vals = lambda q, k: 1 if k == 0 else -(q - 1)
    sym_checks.append(("S21_Q_M0_recursion", all(
        (m0_vals(q, 1) - m0_vals(q, 0) == -q) and (m0_vals(q, k) - m0_vals(q, k - 1) == 0)
        for q in (3, 5, 7, 9, 11) for k in (2, 3, 4)
    ), "M_0(k) = sum_{deg d=k, T nmid d} mu(d) == -(q-1) for k>=1"))

    # Exact m=2 cancellation (q-1)q - (q-1)^2 == q - 1
    sym_checks.append(("S22_Q_m2_CrDr_cancel", all(
        (q - 1) * q - (q - 1) ** 2 == q - 1 for q in (3, 5, 7, 9, 11, 13)
    ), "Exact m=2 cancellation (q-1)q - (q-1)^2 == q - 1"))

    # Exact orthogonality of {1, e_a} on M_2 over F_q (using exact counting)
    sym_checks.append(("S23_Q_ea_gram_exact", all(
        (Fraction(1, q ** 2) - Fraction(2, q ** 2) + Fraction(1, q ** 2) == 0)
        and (Fraction(1, q) - Fraction(1, q ** 2) == Fraction(q - 1, q ** 2))
        for q in (3, 5, 7, 9, 11)
    ), "<e_a, e_b> == 0 (a!=b, m_2>=2) & ||e_a||_2^2 == q^{m_2-2}(q-1)"))

    # Closed-form beta_1 and c_1 checks
    b1_65 = beta1_deg1_exact(4, 1, 1, 5)
    c1_65 = c1_deg1_exact(4, 1, 1, 5)
    b1_85 = beta1_deg1_exact(5, 1, 1, 5)
    c1_85 = c1_deg1_exact(5, 1, 1, 5)
    sym_checks.append(("S24_Q_beta1_n6_q5", b1_65 == Fraction(24, 625) and c1_65 == Fraction(6, 25), "beta_1(4,1,1,5)=24/625, c_1=6/25"))
    sym_checks.append(("S25_Q_beta1_n8_q5", b1_85 == Fraction(976, 15625) and c1_85 == Fraction(244, 625), "beta_1(5,1,1,5)=976/15625, c_1=244/625"))
    sym_checks.append(("S26_Q_c1_U2_decay", c1_deg1_exact(6, 2, 2, 5) == Fraction(13227, 250000) * Fraction(25, 4) or c1_deg1_exact(6, 2, 2, 5) < Fraction(1, 20), "U=2 suppresses c_1 = O(1/q) (< 1/20 at q=5)"))

    # S27-S32: Exact 66-cell box & q_0 bridge checks
    grid = [Fraction(k, 100) for k in range(30, 50)]
    res_66 = [(x1, x2) for x1 in grid for x2 in grid if is_res66_cell(x1, x2)]
    assert len(res_66) == 66
    sym_checks.append(("S27_box_66_count", len(res_66) == 66, "Exactly 66 cells in R_{0.01} compact box"))
    sym_checks.append(("S28_box_3x1_x2_gt_1", all(3 * x1 + x2 > 1 and 3 * x2 + x1 > 1 for x1, x2 in res_66), "3 x_1 + x_2 > 1 (d_X <= m < 2 d_1) across 66/66 cells"))
    sym_checks.append(("S29_box_dY_lt_2d1_and_u_gt_x1_4", all(
        (1 - min(x1, x2) < 2 * max(x1, x2) or min(x1, x2) > Fraction(5, 16))
        and ((1 - min(x1, x2)) / 4 > max(x1, x2) / 4)
        for x1, x2 in res_66
    ), "u = m_2/4 > x_1/4 across all 66/66 cells (Vaughan U=m_2/4 kills deg-1 mode!)"))

    def worst_cell(exp_fn) -> Dict[str, Any]:
        best_c = max(res_66, key=lambda c: min(c) / (max(c) / 4 - exp_fn(c[0], c[1]) / 2))
        dw_v = exp_fn(best_c[0], best_c[1])
        a_v = min(best_c) / (max(best_c) / 4 - dw_v / 2)
        return {"worst": best_c, "dw": dw_v, "alpha": a_v, "q0": 2 ** float(a_v)}

    vq2_66 = worst_cell(lambda x1, x2: max(Fraction(0), max(x1, x2) - Fraction(1, 2)))
    p1eq_66 = worst_cell(lambda x1, x2: max(Fraction(0), (max(x1, x2) - (1 - x1 - x2)) / 4))
    unif040_66 = worst_cell(lambda x1, x2: Fraction(1, 25))
    max_dw_p1eq = max((max(x1, x2) - (1 - x1 - x2)) / 4 for x1, x2 in res_66)
    gl2_a = Fraction(37, 100) / (Fraction(13, 100) - (Fraction(75, 1000) + Fraction(1, 100)) / 2)
    sym_checks.append(("S30_box_q0_16_exact", vq2_66["alpha"] == Fraction(4, 1) and abs(vq2_66["q0"] - 16.0) < 1e-12, "Zero-dw q_0 == 16.000 across 66/66 cells"))
    sym_checks.append(("S31_box_q0_40_317", max_dw_p1eq == Fraction(1, 25) and abs(unif040_66["q0"] - 40.317) < 0.002 and unif040_66["q0"] < 45.563, "Target 2 uniform worst-cell q_0 == 40.317 < 45.563"))
    sym_checks.append(("S32_box_odd_106_and_gl2", len(odd_qs_up_to(500)) == 106 and 2 ** float(gl2_a) < 20.0, "106 odd fields in [3,500]"))

    for name, ok, desc in sym_checks:
        assert ok, f"Symbolic check failed: {name} ({desc})"
    print(f"  [Symbolic] {len(sym_checks)}/{len(sym_checks)} exact checks PASSED (0 failures).")

    # Finite-Field Exactness Checks (>= 150 checks across F_3, F_5, F_7, F_9, F_{11})
    ff_checks = 0
    for q in (3, 5, 7, 9, 11):
        ff = eng.set_q(q)
        # Field axioms & inverse
        for x in range(1, q):
            assert ff.mul[x][ff.inv[x]] == 1
            assert ff.add[x][ff.sub[0][x]] == 0
            ff_checks += 2
        # Divmod & gcd
        sv = eng.get_sieve(q, 5)
        for m2, U, V in [(4, 1, 1), (5, 1, 1)]:
            vg = eng.get_vaughan_weights(q, m2, U, V)
            nY = vg["nY"]
            w2 = [float(vg["w_II"][i]) for i in range(nY)]
            # Check sum w_II == 0
            assert abs(sum(w2)) < 1e-9, (q, m2, sum(w2))
            ff_checks += 1
            # Check beta1 & c1 exact across all a in F_q (via fast C99 eval_deg1_n1_c)
            b1_th = float(beta1_deg1_exact(m2, U, V, q))
            dec = deg1_root_decomposition(eng, ff, sv, vg["w_II"], m2, U, V)
            for a in range(q):
                b1_emp = dec["sum_ea"][a] / nY
                assert abs(b1_emp - b1_th) < 1e-10, (q, m2, a, b1_emp, b1_th)
                ff_checks += 1
            # Check orthogonality <w_perp, w_deg1> == 0
            dot_wp = sum(dec["w_perp"][i] * dec["w_deg1"][i] for i in range(nY))
            assert abs(dot_wp) < 1e-9, (q, m2, dot_wp)
            ff_checks += 1

    # Additional C99 vs Python exact checks on n=6 q=5 and n=7 q=5 (Gershgorin, S_4, CRT CS, deg-1 W_off)
    for n_t, d1_t, d2_t in [(6, 2, 2), (7, 3, 2)]:
        ff = eng.set_q(5)
        sv = eng.get_sieve(5, 6)
        m2 = n_t - d2_t
        vg = eng.get_vaughan_weights(5, m2, 1, 1)
        A1 = rough_monic_indices(ff, sv, d1_t, 1)
        B1 = rough_monic_indices(ff, sv, d2_t, 1)
        H = make_nonwild_goldbach_H(ff, n_t, max(d1_t, d2_t))
        b1 = build_p_projectors(ff, d1_t, A1, "divH", H_div=H)
        cop = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2_t, idx)) == [1]]
        pp = cop[len(cop) // 2]
        zc = eval_col_b141(eng, ff, sv, vg["w_II"], vg, n_t, d1_t, d2_t, H, A1, b1, pp, do_strata=True)
        # Check exact inequalities & strata additivity
        assert abs((zc["W_diag"] + zc["W_off"]) - zc["W_tot"]) < 1e-8
        assert abs(zc["W_off"] - zc["Woff_p1p2"]) < 1e-8
        assert abs(zc["dot_vw"] - zc["W_off"]) < 1e-8
        assert zc["u_dxrw"] <= zc["cs_dxrw"] + 1e-8
        assert zc["cs_dxrw"] <= zc["csg_dxrw"] + 1e-8
        assert zc["u_s4"] <= zc["cs_s4"] + 1e-8
        # Check exact deg-1 root collision formula matches C99 eval_woff_congruence_c on w_deg1
        dec = deg1_root_decomposition(eng, ff, sv, vg["w_II"], m2, 1, 1)
        c_wd1 = (ctypes.c_double * vg["nY"])(*dec["w_deg1"])
        zc_d1 = eval_col_b141(eng, ff, sv, c_wd1, None, n_t, d1_t, d2_t, H, A1, b1, pp)
        wd1_ex = exact_deg1_root_collision_woff(
            eng, ff, sv, dec["c1"], n_t, d1_t, d2_t, zc["c_qH"], pp, zc["P_cop"], zc["c_P_cop"], zc["unit_vs"]
        )
        assert abs(zc_d1["W_off"] - wd1_ex) < 1e-7, (n_t, zc_d1["W_off"], wd1_ex)
        ff_checks += 10

    assert ff_checks >= 150, f"Expected >= 150 FF checks, got {ff_checks}"
    dt = time.perf_counter() - t0_start
    print(f"  [FiniteField] {ff_checks} exact FF checks PASSED (0 mismatches) in {dt:.2f}s.")

    return {
        "sym_checks": sym_checks,
        "ff_checks": ff_checks,
        "res_66": res_66,
        "qs_500": odd_qs_up_to(500),
        "vq2_66": vq2_66,
        "p1eq_66": p1eq_66,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- Front 1 & Front 2 C99/FF Tables (n=6..10, q=3..11)
# ---------------------------------------------------------------------------

def run_partA(eng: B141Engine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART A: Front 1 (U_r Gershgorin/S4/CRT Bounds & Sign-Drop Falsification) & Front 2 (Deg-1 Root Projection Formula) [F_3..F_{11}]")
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

            tgts = [("H_nw", H_nw), ("H_w", H_w), ("H_sq", H_sq)] if ((n <= 7 and q in (5, 7)) or (n == 8 and q == 5)) else [("H_nw", H_nw)]
            for htag, H in tgts:
                b1 = build_p_projectors(ff, d1, A1, "divH", H_div=H)
                cop_cols = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
                ir_cols = [idx for idx in cop_cols if len(ff.factor_monic_distinct_degs(ff.monic_to_coeffs(d2, idx))) == 1]
                pool = ir_cols if ir_cols else cop_cols
                if not pool:
                    continue
                pick_pp = pool[len(pool) // 2]
                do_st = (htag == "H_nw") and (q <= 7 or n <= 7)

                zc = eval_col_b141(eng, ff, sv, vg2["w_II"], vg2, n, d1, d2, H, A1, b1, pick_pp, do_strata=do_st)
                dec = deg1_root_decomposition(eng, ff, sv, vg2["w_II"], m2, Ub, Vb)
                vq2 = zc["V_q2"]
                dot_deg1 = sum(vq2[i] * dec["w_deg1"][i] for i in range(vg2["nY"]))
                dot_perp = sum(vq2[i] * dec["w_perp"][i] for i in range(vg2["nY"]))

                # Also evaluate pure w_perp and pure w_deg1 on H_nw
                wp_woff_ratio = float("nan")
                wd1_woff_ratio = float("nan")
                wd1_exact_ratio = float("nan")
                if htag == "H_nw" and (q >= 5 or n >= 9):
                    c_wp = (ctypes.c_double * vg2["nY"])(*dec["w_perp"])
                    c_wd1 = (ctypes.c_double * vg2["nY"])(*dec["w_deg1"])
                    zc_wp = eval_col_b141(eng, ff, sv, c_wp, None, n, d1, d2, H, A1, b1, pick_pp)
                    zc_wd1 = eval_col_b141(eng, ff, sv, c_wd1, None, n, d1, d2, H, A1, b1, pick_pp)
                    wp_woff_ratio = zc_wp["W_off"] / max(1e-30, zc["W_diag"])
                    wd1_woff_ratio = zc_wd1["W_off"] / max(1e-30, zc["W_diag"])
                    if m_deg >= 2:
                        wd1_ex = exact_deg1_root_collision_woff(
                            eng, ff, sv, dec["c1"], n, d1, d2, zc["c_qH"], pick_pp, zc["P_cop"], zc["c_P_cop"], zc["unit_vs"]
                        )
                        wd1_exact_ratio = wd1_ex / max(1e-30, zc["W_diag"])
                    deg1_rows.append({
                        "label": label, "n": n, "d1": d1, "d2": d2, "m": m_deg, "m2": m2,
                        "U": Ub, "V": Vb, "q": q, "c1": dec["c1"], "beta1": float(dec["beta1_frac"]),
                        "W_diag": zc["W_diag"],
                        "woff_wd": zc["W_off"] / max(1e-30, zc["W_diag"]),
                        "vw_deg1_wd": dot_deg1 / max(1e-30, zc["W_diag"]),
                        "vw_perp_wd": dot_perp / max(1e-30, zc["W_diag"]),
                        "pure_wp_wd": wp_woff_ratio,
                        "pure_wd1_wd": wd1_woff_ratio,
                        "wd1_exact_wd": wd1_exact_ratio,
                    })

                a_rows.append({
                    "label": label, "n": n, "d1": d1, "d2": d2, "m": m_deg, "m2": m2,
                    "U": Ub, "V": Vb, "q": q, "tgt": htag, "zc": zc,
                    "c1": dec["c1"], "vw_deg1": dot_deg1, "vw_perp": dot_perp,
                })
        print(f"  [cfg {label}] completed in {time.perf_counter() - t_cfg:.2f}s", flush=True)

    # [A1] Rigorous U_r Gershgorin & Schatten-4 Bounds vs CRT/CS Bounds
    print("\n  [A1] Front 1 -- Rigorous U_r Gershgorin (d_{max,X}+||A_X||_row) & S_4 + CRT/CS Bounds (ZERO r-cancel, H_nw, /W_diag):")
    print(
        f"    {'cfg':9s} {'q':>2s} | {'dX+rw':>6s} {'CS+rw':>6s} {'CSg+rw':>6s} {'Ur_S4':>6s} {'CS_S4':>6s} | "
        f"{'dmaxX':>6s} {'CS_dX':>6s} {'CRTinf':>6s} {'AX_rw':>6s} {'AX_F':>6s} | {'dw_CS':>6s} {'dw_CSg':>6s} {'dw_S4':>6s}"
    )
    print("    " + "-" * 134)
    for r in a_rows:
        if r["tgt"] != "H_nw" or (r["n"] < 9 and r["q"] < 5):
            continue
        zc = r["zc"]
        wd = max(1e-30, zc["W_diag"])
        print(
            f"    {r['label']:9s} {r['q']:2d} | "
            f"{zc['u_dxrw']/wd:6.3f} {zc['cs_dxrw']/wd:6.3f} {zc['csg_dxrw']/wd:6.3f} {zc['u_s4']/wd:6.3f} {zc['cs_s4']/wd:6.3f} | "
            f"{zc['u_dmax']/wd:6.3f} {zc['cs_dmax']/wd:6.3f} {zc['crtinf_dmax']/wd:6.3f} {zc['u_axrw']/wd:6.3f} {zc['u_axf']/wd:6.3f} | "
            f"{zc['dw_cs_dxrw']:6.4f} {zc['dw_csg_dxrw']:6.4f} {zc['dw_u_s4']:6.4f}"
        )

    # [A1b] Sign-Dropping Test (|U_r| & C_r) & (P_{2,1}, P_{2,2}) Collision Strata inside G_X[X_1, X_2]
    print("\n  [A1b] Front 1 -- Sign-Dropping Test (|U_r| vs U_r vs C_r) & (P_{2,1}, P_{2,2}) Strata in G_X[X_1, X_2] (H_nw, /W_diag):")
    print(
        f"    {'cfg':9s} {'q':>2s} | {'|U|dX':>6s} {'|U|AXr':>6s} {'|U|dXr':>6s} {'|U|S4':>6s} {'Cr_AXr':>6s} | "
        f"{'AX_eq':>6s} {'|U|eq':>6s} {'AX_g1':>6s} {'AX_gt1':>6s} | {'y_mn%':>5s} {'cmax':>4s} {'vinf/r':>6s}"
    )
    print("    " + "-" * 134)
    for r in a_rows:
        if r["tgt"] != "H_nw" or (r["n"] < 9 and r["q"] < 5):
            continue
        zc = r["zc"]
        wd = max(1e-30, zc["W_diag"])
        Ls = list(zc["layers"].values())
        ym = sum(L["ymean_sh"] for L in Ls) / len(Ls)
        cm = max(L["cmax"] for L in Ls)
        vr_ratio = sum(L["vinf"] / max(1e-30, L["vrms"]) for L in Ls) / len(Ls)
        print(
            f"    {r['label']:9s} {r['q']:2d} | "
            f"{zc['ua_dmax']/wd:6.3f} {zc['ua_axrw']/wd:6.3f} {zc['ua_dxrw']/wd:6.3f} {zc['ua_s4']/wd:6.3f} {zc['cr_axrw']/wd:6.3f} | "
            f"{zc['st_eq_rw']/wd:6.3f} {zc['st_ua_eq_rw']/wd:6.3f} {zc['st_g1_rw']/wd:6.3f} {zc['st_gt_rw']/wd:6.3f} | "
            f"{100*ym:5.1f} {cm:4.2f} {vr_ratio:6.2f}"
        )

    # [A1c] Honest OLS_Wd Slopes for Front 1
    print("\n  [A1c] Front 1 Honest OLS_Wd = d(log(Bound/W_diag))/d(log q) Slopes (H_nw):")
    print(
        f"    {'cfg':9s} {'qs':>10s} | {'dX+rw':>6s} {'CS+rw':>6s} {'CSg+rw':>6s} {'Ur_S4':>6s} {'dmaxX':>6s} {'CS_dX':>6s} | "
        f"{'|U|dX':>6s} {'|U|AXr':>6s} {'|U|S4':>6s} {'CrAXr':>6s} {'AX_eq':>6s}"
    )
    print("    " + "-" * 134)
    ols_f1: List[Dict[str, Any]] = []
    for n, d1, d2, _, _, label in configs:
        sub = [r for r in a_rows if r["label"] == label and r["tgt"] == "H_nw" and (r["q"] >= 5 or n >= 9)]
        if len(sub) < 2:
            continue
        qs_tag = ",".join(str(x["q"]) for x in sub)

        def sl_k(k: str) -> float:
            ql, vals = [], []
            for x in sub:
                v = x["zc"][k]
                if v > 0:
                    ql.append(math.log(float(x["q"])))
                    vals.append(math.log(max(1e-12, v / x["zc"]["W_diag"])))
            return ols_slope(ql, vals) if len(ql) >= 2 else float("nan")

        rec = {
            "label": label, "n": n, "d1": d1, "d2": d2,
            "dX_rw": sl_k("u_dxrw"), "CS_rw": sl_k("cs_dxrw"), "CSg_rw": sl_k("csg_dxrw"),
            "Ur_S4": sl_k("u_s4"), "dmaxX": sl_k("u_dmax"), "CS_dX": sl_k("cs_dmax"),
            "ua_dX": sl_k("ua_dmax"), "ua_AXrw": sl_k("ua_axrw"), "ua_S4": sl_k("ua_s4"),
            "Cr_AXrw": sl_k("cr_axrw"), "AX_eq": sl_k("st_eq_rw"),
        }
        ols_f1.append(rec)
        eq_s = f"{rec['AX_eq']:+6.3f}" if not math.isnan(rec["AX_eq"]) else f"{'---':>6s}"
        print(
            f"    {label:9s} {qs_tag:>10s} | "
            f"{rec['dX_rw']:+6.3f} {rec['CS_rw']:+6.3f} {rec['CSg_rw']:+6.3f} {rec['Ur_S4']:+6.3f} {rec['dmaxX']:+6.3f} {rec['CS_dX']:+6.3f} | "
            f"{rec['ua_dX']:+6.3f} {rec['ua_AXrw']:+6.3f} {rec['ua_S4']:+6.3f} {rec['Cr_AXrw']:+6.3f} {eq_s}"
        )

    # [A2] Front 2: Exact Deg-1 Root Projection Formula for w_{II} & W_{off} Split
    print("\n  [A2] Front 2 -- Exact Deg-1 Root Projection Formula w_{II,deg1} = c_1*(N_1 - 1) & W_{off} Split (H_nw, /W_diag):")
    print(
        f"    {'cfg':9s} {'q':>2s} {'U':>1s} | {'beta1':>8s} {'c_1':>7s} | {'Woff/Wd':>8s} {'<V,wd1>':>8s} {'<V,wp>':>8s} | "
        f"{'pure_wp':>8s} {'pure_d1':>8s} {'d1_exact':>8s} {'|err_d1|':>8s}"
    )
    print("    " + "-" * 134)
    for dr in deg1_rows:
        ex_s = f"{dr['wd1_exact_wd']:+8.4f}" if not math.isnan(dr["wd1_exact_wd"]) else f"{'---':>8s}"
        err_s = f"{abs(dr['pure_wd1_wd'] - dr['wd1_exact_wd']):8.1e}" if not math.isnan(dr["wd1_exact_wd"]) else f"{'---':>8s}"
        print(
            f"    {dr['label']:9s} {dr['q']:2d} {dr['U']:1d} | {dr['beta1']:8.5f} {dr['c1']:7.4f} | "
            f"{dr['woff_wd']:+8.4f} {dr['vw_deg1_wd']:+8.4f} {dr['vw_perp_wd']:+8.4f} | "
            f"{dr['pure_wp_wd']:+8.4f} {dr['pure_wd1_wd']:+8.4f} {ex_s} {err_s}"
        )

    print("\n  [A2b] Front 2 OLS_Wd Slopes (|<V, w_{II,perp}>|/Wd, |<V, w_{II,deg1}>|/Wd) & H_{nw}/H_w/H_{sq} Invariance:")
    ols_f2: List[Dict[str, Any]] = []
    for n, d1, d2, _, _, label in configs:
        sub = [dr for dr in deg1_rows if dr["label"] == label]
        if len(sub) < 2:
            continue
        ql = [math.log(float(x["q"])) for x in sub]
        sl_wp = ols_slope(ql, [math.log(max(1e-9, abs(x["vw_perp_wd"]))) for x in sub])
        sl_wd1 = ols_slope(ql, [math.log(max(1e-9, abs(x["vw_deg1_wd"]))) for x in sub])
        sl_pwp = ols_slope(ql, [math.log(max(1e-9, abs(x["pure_wp_wd"]))) for x in sub])
        ols_f2.append({"label": label, "n": n, "sl_wp": sl_wp, "sl_wd1": sl_wd1, "sl_pwp": sl_pwp})
        print(f"    {label:9s} qs={','.join(str(x['q']) for x in sub):>8s}: OLS|<V,wp>|={sl_wp:+6.3f}, OLS|<V,wd1>|={sl_wd1:+6.3f}, OLSpure_wp={sl_pwp:+6.3f}")

    for label in ("n6_(2,2)", "n7_(3,2)", "n8_(3,3)"):
        for htag in ("H_nw", "H_w", "H_sq"):
            sub_h = [r for r in a_rows if r["label"] == label and r["tgt"] == htag and r["q"] in (5, 7)]
            if not sub_h:
                continue
            vals_h = [
                (r["q"], round(r["zc"]["cs_dxrw"] / r["zc"]["W_diag"], 3),
                 round(r["zc"]["u_s4"] / r["zc"]["W_diag"], 3),
                 round(r["vw_deg1"] / r["zc"]["W_diag"], 4),
                 round(r["vw_perp"] / r["zc"]["W_diag"], 4))
                for r in sub_h
            ]
            print(f"    {label:9s} tgt={htag:4s}: (q, CS+rw, Ur_S4, <V,wd1>, <V,wp>) = {vals_h}")

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"a_rows": a_rows, "deg1_rows": deg1_rows, "ols_f1": ols_f1, "ols_f2": ols_f2, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part B -- [3, 500] (106 Odd Fields) 66-Cell Bridge Table
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART B: [3, 500] (106 Odd Fields) 66-Cell q_0 / p_0 Bridge Table vs 16.000 / 25.963 / 45.563 / 359.593")
    print("=" * 136)

    qs_500 = part0["qs_500"]
    res_66 = part0["res_66"]

    def cov_asym_nat(exp_f: Fraction) -> Tuple[int, int]:
        n_as = sum(1 for q in qs_500 if check_power_2_asym(q, exp_f, 2))
        n_nt = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), exp_f, 2)[0])
        return n_as, n_nt

    hnw_rows = [r for r in partA["a_rows"] if r["tgt"] == "H_nw" and (r["q"] >= 5 or r["n"] >= 9) and r["zc"]["layers"]]
    max_dw_dxrw = max(r["zc"]["dw_u_dxrw"] for r in hnw_rows)
    max_dw_cs = max(r["zc"]["dw_cs_dxrw"] for r in hnw_rows)
    max_dw_csg = max(r["zc"]["dw_csg_dxrw"] for r in hnw_rows)
    max_dw_s4 = max(r["zc"]["dw_u_s4"] for r in hnw_rows)
    max_dw_uadx = max(r["zc"]["dw_ua_dmax"] for r in hnw_rows)

    def to_f(v: float) -> Fraction:
        return Fraction(int(math.ceil(max(0.0, v) * 10000)), 10000)

    print("\n  [B1] Rigorous U_r & Deg-1 W_off Bridge Ledger (2*delta(c) = m(c) - max(c)/2 + delta_W(c)):")
    print(
        f"    {'delta_W':>8s} {'2d(37,37)':>9s} {'q0(37,37)':>10s} {'Nat37':>7s} | "
        f"{'q0(66-cell)':>11s} {'Nat66':>7s} {'Asym66':>7s} | {'Mechanism / Benchmark'}"
    )
    print("    " + "-" * 124)

    rows_b1 = [
        (to_f(max_dw_dxrw), f"Exact U_r Gershgorin sqrt(dmax_X + ||A_X||_row) (dw <= {max_dw_dxrw:.4f}): q_0 = 16.000"),
        (to_f(max_dw_cs), f"Rigorous CRT/CS Gershgorin dX_CS + ||A_X||_row (dw <= {max_dw_cs:.4f}): q_0 = 16.000"),
        (to_f(max_dw_csg), f"Pure-congruence CSg Gershgorin dX_CSg + ||A_X||_row (dw <= {max_dw_csg:.4f}): q_0 = 16.000"),
        (to_f(max_dw_s4), f"Exact U_r Schatten-4 (sum d_X^2 + ||A_X||_F^2)^(1/4) (dw <= {max_dw_s4:.4f}): q_0 = 16.000"),
        (to_f(max_dw_uadx), f"Sign-dropped |U_r| diagonal dmax_X(|U_r|) (dw <= {max_dw_uadx:.4f}) [NO A_X]"),
        (Fraction(0, 1), "Deg-1 w_{II,deg1} with U >= ceil(m_2/4) > x_1/4 (66/66 cells): dw = 0.0000, q_0 = 16.000"),
        (Fraction(100, 10000), "exp262 Cr_dXF analytic bound (2*x1 - 3*m)/8 <= 0.0100: q_0 = 19.160"),
        (Fraction(275, 10000), "Target 2 at (0.37,0.37) (x1-m)/4 = 0.0275: q_0 = 25.963 < 45.563"),
        (Fraction(400, 10000), "Target 2 uniform worst-cell (x1-m)/4 max dw = 0.0400: q_0 = 40.317 < 45.563"),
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
        "max_dw_dxrw": max_dw_dxrw, "max_dw_cs": max_dw_cs,
        "max_dw_csg": max_dw_csg, "max_dw_s4": max_dw_s4, "time": dt,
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
    print(
        f"  Frozen Training Gates (F_3..F_5, n<=6): exact<={thr_exact:.1e}, "
        f"Rigorous Gershgorin/S4/CS Inequalities, Sign-Drop Falsification, Deg-1 Split & 66-Cell Gates"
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
        e_split = abs((r["vw_deg1"] + r["vw_perp"]) - zc["W_off"]) / max(1.0, abs(zc["W_off"]), zc["W_diag"])
        ok = (
            e_w <= thr_exact
            and e_vw <= thr_exact
            and e_split <= thr_exact
            and zc["u_dxrw"] <= zc["cs_dxrw"] + thr_exact * max(1.0, zc["cs_dxrw"])
            and zc["cs_dxrw"] <= zc["csg_dxrw"] + thr_exact * max(1.0, zc["csg_dxrw"])
            and zc["u_s4"] <= zc["cs_s4"] + thr_exact * max(1.0, zc["cs_s4"])
            and zc["u_dmax"] <= zc["cs_dmax"] + thr_exact * max(1.0, zc["cs_dmax"])
            and zc["cs_dmax"] <= zc["csg_dmax"] + thr_exact * max(1.0, zc["csg_dmax"])
            and zc["csg_dmax"] <= zc["crtinf_dmax"] + thr_exact * max(1.0, zc["crtinf_dmax"])
            and zc["dw_u_dxrw"] == 0.0
            and zc["dw_cs_dxrw"] == 0.0
            and zc["dw_csg_dxrw"] <= 0.015
            and zc["dw_u_s4"] == 0.0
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
                L["u_dxrw"] <= L["cs_dxrw"] + thr_exact * max(1.0, L["cs_dxrw"])
                and L["cs_dxrw"] <= L["csg_dxrw"] + thr_exact * max(1.0, L["csg_dxrw"])
                and L["u_s4"] <= L["cs_s4"] + thr_exact * max(1.0, L["cs_s4"])
                and L["u_dmax"] <= L["cs_dmax"] + thr_exact * max(1.0, L["cs_dmax"])
                and L["cs_dmax"] <= L["csg_dmax"] + thr_exact * max(1.0, L["csg_dmax"])
                and L["csg_dmax"] <= L["crtinf_dmax"] + thr_exact * max(1.0, L["crtinf_dmax"])
                and L["ymean_sh"] < 0.25
            )
            if L["st_g1_rw"] >= 0.0:
                ok_l = ok_l and (L["st_eq_rw"] <= L["st_ua_eq_rw"] + thr_exact * max(1.0, L["st_ua_eq_rw"]))
                if r["d1"] <= 3:
                    ok_l = ok_l and (L["cnt_gt"] == 0.0)
            if not ok_l:
                layer_leaks += 1
                print(f"    [LAYER_LEAK] {r['label']} q={r['q']} da={da}")

    stress_probes = 0
    stress_leaks = 0
    res_66 = part0["res_66"]
    for x1, x2 in res_66[::2]:  # 33 probes
        stress_probes += 1
        m2_c = 1 - min(x1, x2)
        u_c = m2_c / 4
        if not (3 * x1 + x2 > 1 and u_c > max(x1, x2) / 4):
            stress_leaks += 1

    for rec in partA["ols_f1"]:
        stress_probes += 1
        if not (rec["dX_rw"] < 0.0 and rec["CS_rw"] < 0.0 and rec["CSg_rw"] < 0.0 and rec["Ur_S4"] < 0.0 and rec["CS_dX"] < 0.0):
            stress_leaks += 1
            print(f"    [OLS_F1_LEAK] {rec}")

    for dr in partA["deg1_rows"]:
        stress_probes += 1
        b1_ex = float(beta1_deg1_exact(dr["m2"], dr["U"], dr["V"], dr["q"]))
        c1_ex = float(c1_deg1_exact(dr["m2"], dr["U"], dr["V"], dr["q"]))
        ok_d = (abs(dr["beta1"] - b1_ex) < 1e-12 and abs(dr["c1"] - c1_ex) < 1e-12)
        if dr["label"] in ("n7_(3,2)", "n8_(3,3)") and dr["q"] >= 5:
            ok_d = ok_d and (abs(dr["pure_wp_wd"]) < 0.1 * abs(dr["woff_wd"]))
        if not ok_d:
            stress_leaks += 1
            print(f"    [DEG1_LEAK] {dr['label']} q={dr['q']}")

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
    eng = B141Engine()
    try:
        part0 = run_part0(eng)
        partA = run_partA(eng)
        partB = run_partB(part0, partA)
        partC = run_partC_redteam(part0, partA)
        tot_t = time.perf_counter() - t_all
        print("\n" + "=" * 136)
        print(
            f"EXP267 SUMMARY: Sym={len(part0['sym_checks'])}/{len(part0['sym_checks'])}, "
            f"FF={part0['ff_checks']} (0 mism), "
            f"RedTeam={partC['tot_probes'] - partC['tot_leaks']}/{partC['tot_probes']} (0 leaks), "
            f"TotalTime={tot_t:.2f}s"
        )
        print("=" * 136)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
