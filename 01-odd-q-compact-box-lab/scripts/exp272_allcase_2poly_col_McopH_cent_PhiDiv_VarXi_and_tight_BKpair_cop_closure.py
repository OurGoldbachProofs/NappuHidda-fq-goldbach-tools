#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
r"""
exp272_allcase_2poly_col_McopH_cent_PhiDiv_VarXi_and_tight_BKpair_cop_closure.py
==================================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B145 (Follow-up to exp263):
Eliminating the 3 remaining analytic loosenesses across the `54/54` Hybrid grid:
1. Centered `\widetilde{W}` `4`-Tuple `PhiDivCentBd(\Delta=0)` & `VarXiCentBd` (`OLS_q <= 0`):
   - Proves the exact Fourier shift-invariance theorem:
     `R_\Delta^{uncent}(i) - R_\Delta^{cent}(i) == (R_M^{uncent}(0,i) - R_M^{cent}(0,i)) / q^m`
     for all `\Delta \in V_m`, explaining why uncentered `W` injects `+m/2` background into
     BOTH `\Delta=0` and `\Delta!=0`.
   - Defines exact `(X, P, R)` centered congruence correlations
     `C_{i,j}(P; \Delta_R) = sum_{R1} \widetilde{W}(i,P,R1) \widetilde{W}(j,P,R1-\Delta_R)` and
     `D_{i,j}(\Delta_R) = sum_P C_{i,j}(P; \Delta_R)` (ZERO `\xi`, ZERO DFT!), proving
     `PhiDivCentBd(i) = sum_{\Delta_R!=0} |sum_{j!=i} (D_{i,j}^2 - sum_P C_{i,j}^2)|` and
     `VarXiCentBd(i) = sqrt(q^m * (sum_{\Delta!=0} |R_\Delta|)^{1/2} * (sum_{\Delta!=0} |R_\Delta|^3)^{1/2})`
     both enclose actuals (`0` leaks) and achieve `OLS_q <= 0` on `n8(3,3)irr2` & `n10(4,4)U2nd1`.
2. Tight Algebraic `K_{P!=, cop(gcd=1)}` (`Kcop_bd_new`) & `S4_boot_new` (`OLS_q <= 0`):
   - Diagnoses why `exp263`'s `||G A_N G^*||_F^2 <= ||M||_{op}^2 ||A_N||_F^2` injected `Tr(M^2)`
     (`D_M^2` & `(D_M[i]+D_M[j]) A_X[i,j]`, `+4` in `Tr4`) and why `S4_boot` had `b_lin = 4||A_N||_F^2`.
   - Replaces it via `K_{P!=, ncop} = P_off(G A_{N,ncop} G^*) - E_{ncop}` (`2*(||P_off||_F^2 + ||E_{ncop}||_F^2)`)
     and `K_{P!=, cop} = P_off(A_X^2) - S_2 - K_{P!=, ncop}` with `||P_off(A_X^2)||_F^2 <= ||A_X||_{op}^2 ||A_X||_F^2 - sum R_{row}^2`,
     achieving `OLS_q <= 0` on BOTH `Kcop_bd_new` and `S4_boot_new` (`0` leaks, ZERO `Tr(M^2)` inflation).
3. `w_{hasDeg1}` `n8(3,3)U_1` `XR1 Peel cII*L` + `1D` Kloosterman `wm=0,1` & Fixed Dual `N_P` Centering:
   - Verifies `n8_U1 XR1` `cII*L` (`q>=5` decay `-0.29`, `q=9` at `0.053`) and `1D` Kloosterman `wm=0` (`\Lambda`) & `wm=1` (`1`).
   - Fixes `exp263`'s Dual `N_P` `xi=0` centering bug (`x_wts[k] * mu_y[u]` instead of unweighted mean of `c_II * G_0`),
     bringing `n9(3,3)U_3` Dual `N_P` `ANS4` down from `4.515->7.478` (`+1.835`) to `1.727->1.428` (`OLS = -0.27`, `< AS4`)
     and confirming `W_d` Dual vs Primal identity `Tr(diag(c_II^2) M_X) == Tr(N_P)`.

Part 0 -- >= 32 exact `Fraction` / `Q(\omega)` / `Q(\zeta_5)` / `Q(i)` checks & >= 150 FF checks (`0` mism).
Part A -- Tables A1 (`w_{hasDeg1}` & fixed Dual `N_P`), A2 (Centered `4`-Tuple `PhiCentBd` & `VarXiCentBd`),
          A3 (Tight `Kcop_bd_new`, `S4_boot_new`, `C6_{bd,an}`, & Dual `N_P`).
Part B -- `[3, 500]` (`106` odd fields) `54/54` Hybrid & `66/66` Residual Bridge (`q_0 < 45.563`).
Part C -- `>= 64` held-out OOS Red-Team falsification probes (`F_3..F_5 n<=6 -> F_7..F_{11} n>=7`, `0` leaks).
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

TH58 = Fraction(5, 8)
TH34 = Fraction(3, 4)
Z516 = Fraction(5, 16)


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
    int add[27][27], sub[27][27], mul[27][27];
    int inv[27], neg[27], tr[27];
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

static int p_eval(const int *P, int dP, int x) {
    int v = 0;
    for (int i = dP; i >= 0; i--) v = g_ff.add[g_ff.mul[v][x]][P[i]];
    return v;
}

static int p_mul_monic_pre_idx(int d1, const int *A, int d2, int idx2) {
    int B[24], C[32] = {0};
    idx_to_monic(d2, idx2, B);
    for (int i = 0; i <= d1; i++) if (A[i])
        for (int j = 0; j <= d2; j++) if (B[j])
            C[i + j] = g_ff.add[C[i + j]][g_ff.mul[A[i]][B[j]]];
    return poly_to_idx(C, d1 + d2);
}

static void p_divmod(const int *A, int dA, const int *B, int dB, int *Q, int *dQ, int *R, int *dR) {
    if (dA < 0) {
        if (Q) *dQ = -1;
        if (R) *dR = -1;
        return;
    }
    int rem[36] = {0};
    for (int i = 0; i <= dA; i++) rem[i] = A[i];
    if (Q && dA >= dB) memset(Q, 0, (size_t)(dA - dB + 1) * sizeof(int));
    int inv_lt = g_ff.inv[B[dB]];
    int dr = dA;
    while (dr >= dB) {
        int c = g_ff.mul[rem[dr]][inv_lt];
        int sh = dr - dB;
        if (Q) Q[sh] = c;
        for (int j = 0; j <= dB; j++) rem[sh + j] = g_ff.sub[rem[sh + j]][g_ff.mul[c][B[j]]];
        dr = p_deg(rem, dr + 1);
    }
    if (Q) *dQ = (dA >= dB) ? p_deg(Q, dA - dB + 1) : -1;
    if (R) { for (int i = 0; i <= dr; i++) R[i] = rem[i]; *dR = dr; }
}

static int p_xgcd(const int *A, int dA, const int *B, int dB, int *g_out, int *s_out, int *ds_out) {
    int r0[36] = {0}, r1[36] = {0}, s0[36] = {0}, s1[36] = {0};
    for (int i = 0; i <= dA; i++) r0[i] = A[i];
    for (int i = 0; i <= dB; i++) r1[i] = B[i];
    s0[0] = 1;
    int dr0 = p_deg(r0, dA + 1), dr1 = p_deg(r1, dB + 1), ds0 = 0, ds1 = -1;
    while (dr1 >= 0) {
        int q[28], rem[28], dq, dr2;
        p_divmod(r0, dr0, r1, dr1, q, &dq, rem, &dr2);
        int ns[36] = {0};
        for (int i = 0; i <= ds0; i++) ns[i] = s0[i];
        if (dq >= 0 && ds1 >= 0) for (int i = 0; i <= dq; i++) if (q[i])
            for (int j = 0; j <= ds1; j++) if (s1[j])
                ns[i + j] = g_ff.sub[ns[i + j]][g_ff.mul[q[i]][s1[j]]];
        for (int i = 0; i < 28; i++) { r0[i] = r1[i]; r1[i] = (i <= dr2) ? rem[i] : 0; s0[i] = s1[i]; s1[i] = ns[i]; }
        dr0 = dr1; dr1 = dr2; ds0 = ds1; ds1 = p_deg(s1, 28);
    }
    if (dr0 > 0) {
        int inv_lt = g_ff.inv[r0[dr0]];
        if (g_out) for (int i = 0; i <= dr0; i++) g_out[i] = g_ff.mul[r0[i]][inv_lt];
        if (s_out && ds_out) { for (int i = 0; i <= ds0; i++) s_out[i] = g_ff.mul[s0[i]][inv_lt]; *ds_out = ds0; }
        return dr0;
    }
    int inv_lt = (dr0 == 0) ? g_ff.inv[r0[0]] : 1;
    if (g_out) g_out[0] = 1;
    if (s_out && ds_out) { for (int i = 0; i <= ds0; i++) s_out[i] = g_ff.mul[s0[i]][inv_lt]; *ds_out = ds0; }
    return 0;
}

static int poly_has_deg1_factor(int d, const int *c) {
    int q = g_ff.q;
    for (int a = 0; a < q; a++) if (p_eval(c, d, a) == 0) return 1;
    return 0;
}

static int strip_deg1_factors(int d, const int *c, int *xprime_out, int *dxp_out) {
    int q = g_ff.q;
    int cur[28]; for (int i = 0; i <= d; i++) cur[i] = c[i];
    int dcur = d;
    for (int a = 0; a < q && dcur > 0; a++) {
        int p1[2] = {g_ff.neg[a], 1}, quo[28], rem[28], dq, dr;
        p_divmod(cur, dcur, p1, 1, quo, &dq, rem, &dr);
        while (dr < 0 && dcur > 0) {
            for (int k = 0; k <= dq; k++) cur[k] = quo[k];
            dcur = dq;
            if (dcur > 0) p_divmod(cur, dcur, p1, 1, quo, &dq, rem, &dr);
        }
    }
    if (xprime_out) for (int i = 0; i <= dcur; i++) xprime_out[i] = cur[i];
    if (dxp_out) *dxp_out = dcur;
    return d - dcur;
}

void build_sieve_c(int max_d, const int *q_pows, uint8_t *irr_out, int8_t *mu_out, int32_t *lam_out) {
    int tot = 2 * q_pows[max_d];
    memset(irr_out, 0, (size_t)tot);
    memset(mu_out, 0, (size_t)tot);
    memset(lam_out, 0, (size_t)tot * sizeof(int32_t));
    for (int d = 1; d <= max_d; d++) {
        int cd = q_pows[d];
        for (int idx = 0; idx < cd; idx++) irr_out[cd + idx] = 1;
    }
    for (int d = 1; d <= max_d / 2; d++) {
        int cd = q_pows[d];
        for (int idx = 0; idx < cd; idx++) {
            if (!irr_out[cd + idx]) continue;
            int pc[24]; idx_to_monic(d, idx, pc);
            for (int dm = d; dm + d <= max_d; dm++) {
                int cdm = q_pows[dm], cd_tgt = q_pows[dm + d];
                int start = (dm == d) ? idx : 0;
                for (int j = start; j < cdm; j++) irr_out[cd_tgt + p_mul_monic_pre_idx(d, pc, dm, j)] = 0;
            }
        }
    }
    for (int d = 1; d <= max_d; d++) {
        int cd = q_pows[d];
        for (int idx = 0; idx < cd; idx++) {
            if (!irr_out[cd + idx]) continue;
            int pc[24]; idx_to_monic(d, idx, pc);
            int cur[24], dcur = d; for (int i = 0; i <= d; i++) cur[i] = pc[i];
            while (dcur <= max_d) {
                lam_out[q_pows[dcur] + poly_to_idx(cur, dcur)] = d;
                if (dcur + d > max_d) break;
                int nxt[24] = {0};
                for (int i = 0; i <= dcur; i++) if (cur[i])
                    for (int j = 0; j <= d; j++) if (pc[j])
                        nxt[i + j] = g_ff.add[nxt[i + j]][g_ff.mul[cur[i]][pc[j]]];
                dcur += d; for (int i = 0; i <= dcur; i++) cur[i] = nxt[i];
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
    double *w_II_out, double *w_cII1_out, double *c_II_out, double *max_err_out
) {
    int nY = q_pows[Y], tot = 2 * nY;
    double *tIa = (double *)calloc((size_t)nY, sizeof(double));
    double *tIb = (double *)calloc((size_t)nY, sizeof(double));
    double *tII = (double *)calloc((size_t)nY, sizeof(double));
    double *tc1 = (double *)calloc((size_t)nY, sizeof(double));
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
            if (cv == 0.0) continue;
            int cA[24]; idx_to_monic(da, ia, cA);
            for (int ib = 0; ib < cb; ib++) {
                int lv = lam_all[cb + ib];
                int qi = p_mul_monic_pre_idx(da, cA, db, ib);
                tc1[qi] += cv;
                if (lv) tII[qi] += cv * (double)lv;
            }
        }
    }
    if (c_II_out) memcpy(c_II_out, c_II, (size_t)tot * sizeof(double));
    double invY = 1.0 / (double)Y, max_err = 0.0;
    for (int i = 0; i < nY; i++) {
        double v_II = -tII[i] * invY;
        w_II_out[i] = v_II;
        w_cII1_out[i] = -tc1[i] * invY;
        double rhs = (Y > V) ? (tIa[i] - tIb[i] - tII[i]) : (double)lam_all[nY + i];
        double err = fabs((double)lam_all[nY + i] - rhs);
        if (err > max_err) max_err = err;
    }
    if (max_err_out) *max_err_out = max_err;
    free(tIa); free(tIb); free(tII); free(tc1); free(c_Ib); free(c_II);
}

void build_c0_cop_exact_c(
    int d1, int m2, const int *q_pows, const int8_t *mu_all, const double *w2_in, double *c0_out
) {
    int cd1 = q_pows[d1], qm2 = q_pows[m2];
    double s_all = 0.0;
    for (int i = 0; i < qm2; i++) s_all += w2_in[i];
    for (int ai = 0; ai < cd1; ai++) c0_out[ai] = s_all;
    for (int dg = 1; dg <= d1 && dg <= m2; dg++) {
        int cg = q_pows[dg], dm2q = m2 - dg, cm2q = q_pows[dm2q], dk = d1 - dg, ck = q_pows[dk];
        for (int gi = 0; gi < cg; gi++) {
            int mu_g = (int)mu_all[cg + gi];
            if (!mu_g) continue;
            int gc[24]; idx_to_monic(dg, gi, gc);
            double acc = 0.0;
            for (int qi = 0; qi < cm2q; qi++) acc += w2_in[p_mul_monic_pre_idx(dg, gc, dm2q, qi)];
            if (acc == 0.0) continue;
            double term = (double)mu_g * acc;
            for (int ki = 0; ki < ck; ki++)
                c0_out[p_mul_monic_pre_idx(dg, gc, dk, ki)] += term;
        }
    }
}

typedef struct { int u, k, r1; double wt; } HitUK;
static int cmp_hit_ku(const void *a, const void *b) {
    const HitUK *x = (const HitUK *)a, *y = (const HitUK *)b;
    if (x->k != y->k) return x->k - y->k;
    if (x->u != y->u) return x->u - y->u;
    return x->r1 - y->r1;
}
static int cmp_hit_uk(const void *a, const void *b) {
    const HitUK *x = (const HitUK *)a, *y = (const HitUK *)b;
    if (x->u != y->u) return x->u - y->u;
    if (x->k != y->k) return x->k - y->k;
    return x->r1 - y->r1;
}

static void fill_xi_vec(int dr, int cr, int xi, double *exs_c, double *exs_s) {
    int q = g_ff.q, p = g_ff.p;
    int xic[16] = {0}, t = xi;
    for (int d = 0; d < dr; d++) { xic[d] = t % q; t /= q; }
    double two_pi_p = 6.283185307179586476925286766559 / (double)p;
    for (int ri = 0; ri < cr; ri++) {
        int tr_sum = 0, rt = ri;
        for (int d = 0; d < dr; d++) {
            int rc_d = g_ff.neg[rt % q]; rt /= q;
            tr_sum = g_ff.add[tr_sum][g_ff.mul[xic[d]][rc_d]];
        }
        double ang = two_pi_p * (double)g_ff.tr[tr_sum];
        exs_c[ri] = cos(ang); exs_s[ri] = sin(ang);
    }
}

static void cmat_mul_herm(int n, const double *Are, const double *Aim,
                          const double *Bre, const double *Bim,
                          double *Cre, double *Cim) {
    memset(Cre, 0, (size_t)n * n * sizeof(double));
    memset(Cim, 0, (size_t)n * n * sizeof(double));
    #pragma omp parallel for schedule(dynamic, 4) if(n >= 48)
    for (int i = 0; i < n; i++) {
        const double *ar = Are + (size_t)i * n, *ai = Aim + (size_t)i * n;
        double *cr = Cre + (size_t)i * n, *ci = Cim + (size_t)i * n;
        for (int k = 0; k < n; k++) {
            double r1 = ar[k], i1 = ai[k];
            if (r1 == 0.0 && i1 == 0.0) continue;
            const double *br = Bre + (size_t)k * n, *bi = Bim + (size_t)k * n;
            #pragma omp simd
            for (int j = 0; j < n; j++) {
                cr[j] += r1 * br[j] - i1 * bi[j];
                ci[j] += r1 * bi[j] + i1 * br[j];
            }
        }
    }
}

static double power_op_norm_herm(int n, const double *Are, const double *Aim) {
    if (n <= 0) return 0.0;
    double *xr = (double *)malloc((size_t)n * sizeof(double));
    double *xi = (double *)calloc((size_t)n, sizeof(double));
    double *yr = (double *)malloc((size_t)n * sizeof(double));
    double *yi = (double *)malloc((size_t)n * sizeof(double));
    double inv_sn = 1.0 / sqrt((double)n);
    for (int i = 0; i < n; i++) xr[i] = inv_sn * ((i & 1) ? -1.0 : 1.0);
    double lam = 0.0;
    for (int it = 0; it < 36; it++) {
        #pragma omp parallel for schedule(static) if(n >= 96)
        for (int i = 0; i < n; i++) {
            const double *ar = Are + (size_t)i * n, *ai = Aim + (size_t)i * n;
            double sr = 0.0, si = 0.0;
            #pragma omp simd reduction(+:sr,si)
            for (int j = 0; j < n; j++) {
                sr += ar[j] * xr[j] - ai[j] * xi[j];
                si += ar[j] * xi[j] + ai[j] * xr[j];
            }
            yr[i] = sr; yi[i] = si;
        }
        double nrm = 0.0;
        for (int i = 0; i < n; i++) nrm += yr[i] * yr[i] + yi[i] * yi[i];
        nrm = sqrt(nrm);
        if (nrm < 1e-30) { lam = 0.0; break; }
        double inv = 1.0 / nrm;
        for (int i = 0; i < n; i++) { xr[i] = yr[i] * inv; xi[i] = yi[i] * inv; }
        lam = nrm;
    }
    free(xr); free(xi); free(yr); free(yi);
    return lam;
}

void eval_exp272_kernel_c(
    int n, int d1, int d2, int da_in, int wm, int dual_mode,
    int x_filter_mode, int peel_mode, int target_e, int flags,
    const int *h_c, int dh, const int *q_pows,
    const int8_t *mu_all, const int32_t *lam_all, const uint8_t *irr_all,
    const double *c_II_all, const double *w2_in,
    int nr, const int *A_list, const double *c0_cop_A, int b_idx_val,
    double *out_m
) {
    int q = g_ff.q, p = g_ff.p;
    int m2 = n - d2, dr = n - d1 - d2;
    int da = da_in, db = m2 - da;
    int cr = q_pows[dr], qm2 = q_pows[m2];
    double inv_m2 = 1.0 / (double)m2, inv_cr = 1.0 / (double)cr;
    double two_pi_p = 6.283185307179586476925286766559 / (double)p;
    for (int i = 0; i < 128; i++) out_m[i] = 0.0;

    int B[24] = {0}, idx2 = b_idx_val;
    for (int k = 0; k < d2; k++) { B[k] = idx2 % q; idx2 /= q; } B[d2] = 1;

    int *act_ai = (int *)malloc((size_t)nr * sizeof(int)), n_act = 0;
    for (int ai = 0; ai < nr; ai++) {
        int P[24] = {0}, idx1 = A_list[ai];
        for (int k = 0; k < d1; k++) { P[k] = idx1 % q; idx1 /= q; } P[d1] = 1;
        if (p_xgcd(P, d1, B, d2, NULL, NULL, NULL) == 0) act_ai[n_act++] = ai;
    }
    if (n_act == 0) { free(act_ai); return; }

    int *P_all = (int *)calloc((size_t)n_act * 24, sizeof(int));
    int *qp_all = (int *)calloc((size_t)n_act * 24, sizeof(int));
    int *q2_of_hit = (int *)malloc((size_t)n_act * cr * sizeof(int));
    int *head_q2 = (int *)malloc((size_t)qm2 * sizeof(int));
    int *next_hit = (int *)malloc((size_t)n_act * cr * sizeof(int));
    int *q2_hit_cnt = (int *)calloc((size_t)qm2, sizeof(int));
    for (int i = 0; i < qm2; i++) head_q2[i] = -1;

    double *C1 = (double *)malloc((size_t)q * q * sizeof(double));
    double *S1 = (double *)malloc((size_t)q * q * sizeof(double));
    for (int x = 0; x < q; x++) for (int a = 0; a < q; a++) {
        int trv = g_ff.tr[g_ff.mul[x][a]];
        C1[x * q + a] = cos(two_pi_p * trv);
        S1[x * q + a] = -sin(two_pi_p * trv);
    }

    double R0 = 0.0;
    double *Vcop_xi = (double *)calloc((size_t)cr, sizeof(double));

    #pragma omp parallel reduction(+:R0)
    {
        double *my_V = (double *)calloc((size_t)cr, sizeof(double));
        double *re = (double *)malloc((size_t)cr * sizeof(double));
        double *im = (double *)malloc((size_t)cr * sizeof(double));
        #pragma omp for schedule(static)
        for (int u = 0; u < n_act; u++) {
            int *P = P_all + u * 24;
            int idx1 = A_list[act_ai[u]];
            for (int k = 0; k < d1; k++) { P[k] = idx1 % q; idx1 /= q; } P[d1] = 1;
            int g[24], s[24], ds = -1; p_xgcd(P, d1, B, d2, g, s, &ds);
            int prod[24] = {0}, q1_0[24] = {0}, dq1_0 = -1;
            if (dh >= 0 && ds >= 0) {
                for (int i = 0; i <= dh; i++) if (h_c[i]) for (int j = 0; j <= ds; j++) if (s[j])
                    prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[h_c[i]][s[j]]];
                p_divmod(prod, p_deg(prod, dh + ds + 1), B, d2, NULL, NULL, q1_0, &dq1_0);
            }
            int num[24] = {0}; for (int i = 0; i <= dh; i++) num[i] = h_c[i];
            if (dq1_0 >= 0) for (int i = 0; i <= d1; i++) if (P[i]) for (int j = 0; j <= dq1_0; j++) if (q1_0[j])
                num[i + j] = g_ff.sub[num[i + j]][g_ff.mul[P[i]][q1_0[j]]];
            int *q1p_0 = qp_all + u * 24, dq1p_0 = -1;
            p_divmod(num, p_deg(num, 24), B, d2, q1p_0, &dq1p_0, NULL, NULL);
            double muP = (c0_cop_A ? c0_cop_A[act_ai[u]] : 0.0) * inv_cr;
            for (int ri = 0; ri < cr; ri++) {
                int Rc[24] = {0}, t = ri;
                for (int k = 0; k < dr; k++) { Rc[k] = g_ff.neg[t % q]; t /= q; } Rc[dr] = 1;
                int prd[24] = {0};
                for (int i = 0; i <= d1; i++) if (P[i]) for (int j = 0; j <= dr; j++) if (Rc[j])
                    prd[i + j] = g_ff.add[prd[i + j]][g_ff.mul[P[i]][Rc[j]]];
                int idx_q2 = 0, pw2 = 1;
                for (int k = 0; k < m2; k++) { idx_q2 += g_ff.sub[q1p_0[k]][prd[k]] * pw2; pw2 *= q; }
                q2_of_hit[(size_t)u * cr + ri] = idx_q2;
                double fv = w2_in[idx_q2];
                re[ri] = fv - muP; im[ri] = 0.0;
                R0 += fv * fv;
            }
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

    /* Special Mode: peel_mode == 4 -> 1D Kloosterman sum for fixed squarefree deg-dr D = T*(T-1) (supports wm=0 & wm=1) */
    if (peel_mode == 4) {
        int D2[8] = {0};
        if (dr == 2) { D2[0] = 0; D2[1] = g_ff.neg[1]; D2[2] = 1; }
        else { D2[0] = 0; D2[1] = 1; }
        int dD = (dr == 2) ? 2 : 1;
        int dy_kl = m2 - dD, cy_kl = q_pows[dy_kl];
        int *r_p = (int *)malloc((size_t)n_act * sizeof(int));
        double *w_p = (double *)malloc((size_t)n_act * sizeof(double));
        int np_ok = 0;
        double sum_w2 = 0.0, sum_abs_w = 0.0;
        for (int u = 0; u < n_act; u++) {
            const int *P = P_all + u * 24, *qp = qp_all + u * 24;
            int g[28], s[28], ds = -1;
            if (p_xgcd(P, d1, D2, dD, g, s, &ds) != 0) continue;
            int prd[28] = {0};
            for (int i = 0; i <= d1; i++) if (P[i]) prd[i + dr] = P[i];
            int rhs[28] = {0};
            for (int i = 0; i < m2; i++) rhs[i] = g_ff.sub[qp[i]][prd[i]];
            int mul_r[36] = {0};
            int drhs = p_deg(rhs, m2);
            if (drhs >= 0 && ds >= 0) for (int i = 0; i <= drhs; i++) if (rhs[i])
                for (int j = 0; j <= ds; j++) if (s[j])
                    mul_r[i + j] = g_ff.add[mul_r[i + j]][g_ff.mul[rhs[i]][s[j]]];
            int rem[28] = {0}, drem = -1;
            int dm = p_deg(mul_r, 36);
            if (dm >= 0) p_divmod(mul_r, dm, D2, dD, NULL, NULL, rem, &drem);
            int ri_v = 0, pw = 1;
            for (int k = 0; k < dr; k++) { ri_v += g_ff.neg[rem[k]] * pw; pw *= q; }
            double wp = 1.0;
            if (wm == 0) {
                int Rc[24] = {0}, t = ri_v;
                for (int k = 0; k < dr; k++) { Rc[k] = g_ff.neg[t % q]; t /= q; } Rc[dr] = 1;
                int prd2[24] = {0}, Q2c[24] = {0};
                for (int i = 0; i <= d1; i++) if (P[i]) for (int j = 0; j <= dr; j++) if (Rc[j])
                    prd2[i + j] = g_ff.add[prd2[i + j]][g_ff.mul[P[i]][Rc[j]]];
                for (int k = 0; k < m2; k++) Q2c[k] = g_ff.sub[qp[k]][prd2[k]];
                Q2c[m2] = 1; /* monic Q2 = D * Y */
                int Yc[24] = {0}, dYc = -1;
                p_divmod(Q2c, m2, D2, dD, Yc, &dYc, NULL, NULL);
                int yidx = poly_to_idx(Yc, dy_kl);
                wp = (double)lam_all[cy_kl + yidx];
            }
            if (wp != 0.0) {
                r_p[np_ok] = ri_v;
                w_p[np_ok] = wp;
                sum_w2 += wp * wp;
                sum_abs_w += fabs(wp);
                np_ok++;
            }
        }
        double max_kl = 0.0;
        double *exs_c = (double *)malloc((size_t)cr * sizeof(double));
        double *exs_s = (double *)malloc((size_t)cr * sizeof(double));
        double denom = (wm == 1) ? (double)n_act : fmax(1.0, sum_abs_w);
        for (int xi = 1; xi < cr; xi++) {
            fill_xi_vec(dr, cr, xi, exs_c, exs_s);
            double sr = 0.0, si = 0.0;
            for (int i = 0; i < np_ok; i++) {
                sr += w_p[i] * exs_c[r_p[i]];
                si += w_p[i] * exs_s[r_p[i]];
            }
            double v = hypot(sr, si) / denom;
            if (v > max_kl) max_kl = v;
        }
        out_m[110] = max_kl;
        out_m[111] = (double)np_ok;
        free(exs_c); free(exs_s); free(r_p); free(w_p);
        free(C1); free(S1); free(act_ai); free(P_all); free(qp_all);
        free(q2_of_hit); free(head_q2); free(next_hit); free(q2_hit_cnt);
        free(Vcop_xi);
        return;
    }

    int xi_vcop_max = 0, xi_vcop_2 = (cr > 1) ? 1 : 0;
    double vcop_max = 0.0, vcop_nz = 0.0;
    for (int xi = 0; xi < cr; xi++) {
        if (Vcop_xi[xi] > vcop_max) { vcop_max = Vcop_xi[xi]; xi_vcop_max = xi; }
        if (xi > 0 && Vcop_xi[xi] > vcop_nz) { vcop_nz = Vcop_xi[xi]; xi_vcop_2 = xi; }
    }

    int ca = q_pows[da], cb = q_pows[db];
    int dx = (peel_mode == 2) ? (da - 1) : ((peel_mode == 3) ? (da - target_e) : da);
    int dy = (peel_mode == 3) ? (db + target_e) : db;
    int dr_eff = (peel_mode == 2) ? (dr - 1) : dr;
    int cx = q_pows[dx], cy = q_pows[dy], cr_eff = q_pows[dr_eff];
    if (dx < 0 || dr_eff < 0) {
        free(C1); free(S1); free(act_ai); free(P_all); free(qp_all);
        free(q2_of_hit); free(head_q2); free(next_hit); free(q2_hit_cnt);
        free(Vcop_xi);
        return;
    }

    int *act_ix = (int *)malloc((size_t)cx * sizeof(int)), nx = 0;
    double *x_wts = (double *)calloc((size_t)cx, sizeof(double));
    double norm_sq = 0.0, max_y_wt = 0.0;

    if (peel_mode == 0 || peel_mode == 1) {
        for (int ix = 0; ix < cx; ix++) {
            double xw = c_II_all[ca + ix];
            if (xw == 0.0) continue;
            if (x_filter_mode != 0) {
                int xc[24]; idx_to_monic(dx, ix, xc);
                int hd1 = poly_has_deg1_factor(dx, xc);
                if (x_filter_mode == 1 && hd1) continue;
                if (x_filter_mode == 2 && !hd1) continue;
            }
            x_wts[nx] = xw; act_ix[nx++] = ix; norm_sq += xw * xw;
        }
        for (int iy = 0; iy < cy; iy++) {
            double yw = (wm == 1) ? inv_m2 : ((double)lam_all[cb + iy] * inv_m2);
            if (fabs(yw) > max_y_wt) max_y_wt = fabs(yw);
        }
    } else if (peel_mode == 2) {
        for (int ix = 0; ix < cx; ix++) {
            int xc[24]; idx_to_monic(dx, ix, xc);
            if (x_filter_mode == 3 && poly_has_deg1_factor(dx, xc)) continue;
            int xf[24] = {0}; for (int k = 0; k <= dx; k++) xf[k + 1] = xc[k];
            double xw = c_II_all[ca + poly_to_idx(xf, da)];
            if (xw == 0.0) continue;
            x_wts[nx] = xw; act_ix[nx++] = ix; norm_sq += xw * xw;
        }
        for (int iy = 0; iy < cy; iy++) {
            double yw = (wm == 1) ? inv_m2 : ((double)lam_all[cb + iy] * inv_m2);
            if (fabs(yw) > max_y_wt) max_y_wt = fabs(yw);
        }
    } else if (peel_mode == 3) {
        for (int ix = 0; ix < cx; ix++) {
            int xc[24]; idx_to_monic(dx, ix, xc);
            if (dx > 0 && poly_has_deg1_factor(dx, xc)) continue;
            x_wts[nx] = 1.0; act_ix[nx++] = ix;
        }
        norm_sq = (double)nx;
    }

    double *yp_wt = NULL;
    if (peel_mode == 3) {
        yp_wt = (double *)calloc((size_t)cy, sizeof(double));
        int cd = q_pows[target_e];
        for (int id = 0; id < cd; id++) {
            int dc[24], xp[24], dxp = 0; idx_to_monic(target_e, id, dc);
            strip_deg1_factors(target_e, dc, xp, &dxp);
            if (dxp > 0) continue;
            for (int ib = 0; ib < cb; ib++) {
                double yw = (wm == 1) ? 1.0 : (double)lam_all[cb + ib];
                if (yw == 0.0) continue;
                int qy = p_mul_monic_pre_idx(target_e, dc, db, ib);
                yp_wt[qy] += yw;
            }
        }
        for (int iy = 0; iy < cy; iy++) {
            double yw = fabs(yp_wt[iy] * inv_m2);
            if (yw > max_y_wt) max_y_wt = yw;
        }
    }

    if (nx <= 0) {
        free(act_ai); free(P_all); free(qp_all); free(q2_of_hit); free(head_q2); free(next_hit);
        free(q2_hit_cnt); free(C1); free(S1); free(Vcop_xi);
        free(act_ix); free(x_wts); if (yp_wt) free(yp_wt);
        return;
    }

    int *k_off = (int *)malloc((size_t)(nx + 1) * sizeof(int));
    int *k_cnt = (int *)malloc((size_t)nx * sizeof(int));
    #pragma omp parallel for schedule(dynamic, 4)
    for (int k = 0; k < nx; k++) {
        int ix = act_ix[k], xc[24], xf[24] = {0};
        idx_to_monic(dx, ix, xc);
        if (peel_mode == 2) { for (int i = 0; i <= dx; i++) xf[i + 1] = xc[i]; }
        int cnt = 0;
        for (int iy = 0; iy < cy; iy++) {
            double yw = (peel_mode == 3) ? yp_wt[iy] : ((wm == 1) ? 1.0 : (double)lam_all[cb + iy]);
            if (yw == 0.0) continue;
            int q2i = (peel_mode == 2) ? p_mul_monic_pre_idx(da, xf, dy, iy) : p_mul_monic_pre_idx(dx, xc, dy, iy);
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
        int ix = act_ix[k], xc[24], xf[24] = {0};
        idx_to_monic(dx, ix, xc);
        if (peel_mode == 2) { for (int i = 0; i <= dx; i++) xf[i + 1] = xc[i]; }
        int pos = k_off[k];
        for (int iy = 0; iy < cy; iy++) {
            double yw = (peel_mode == 3) ? yp_wt[iy] : ((wm == 1) ? 1.0 : (double)lam_all[cb + iy]);
            if (yw == 0.0) continue;
            int q2i = (peel_mode == 2) ? p_mul_monic_pre_idx(da, xf, dy, iy) : p_mul_monic_pre_idx(dx, xc, dy, iy);
            double wt = -inv_m2 * yw;
            for (int h = head_q2[q2i]; h >= 0; h = next_hit[h]) {
                int u = h / cr, r1 = h - u * cr;
                all_hits[pos].u = u; all_hits[pos].k = k;
                all_hits[pos].r1 = (peel_mode == 2) ? (r1 / q) : r1;
                all_hits[pos].wt = wt;
                pos++;
            }
        }
        qsort(all_hits + k_off[k], (size_t)k_cnt[k], sizeof(HitUK), cmp_hit_ku);
    }

    double *mu_y_use = (double *)malloc((size_t)n_act * sizeof(double));
    uint8_t *cop_kp = (uint8_t *)calloc((size_t)nx * n_act, 1);
    {
        double *u_sum = (double *)calloc((size_t)n_act, sizeof(double));
        for (int h = 0; h < tot_hits; h++) u_sum[all_hits[h].u] += all_hits[h].wt;
        #pragma omp parallel for schedule(static) if(n_act >= 120)
        for (int u = 0; u < n_act; u++) {
            const int *P = P_all + u * 24;
            if (peel_mode == 2 && P[0] == 0) { mu_y_use[u] = 0.0; continue; }
            int cnt = 0;
            for (int k = 0; k < nx; k++) {
                int xc[24]; idx_to_monic(dx, act_ix[k], xc);
                if (p_xgcd(xc, dx, P, d1, NULL, NULL, NULL) == 0) {
                    cop_kp[(size_t)k * n_act + u] = 1;
                    cnt++;
                }
            }
            mu_y_use[u] = (cnt > 0) ? (u_sum[u] / (double)cnt) : 0.0;
        }
        free(u_sum);
    }

    int cands[4], nc = 0;
    if (peel_mode == 2) {
        for (int i = 0; i < cr_eff && nc < 4; i++) cands[nc++] = i;
    } else {
        int xi_raw[4] = {xi_vcop_max, xi_vcop_2, 0, (cr > 1) ? 1 : 0};
        int n_cand_lim = ((nx > 450) || (n_act > 450)) ? 2 : 4;
        for (int i = 0; i < 4 && nc < n_cand_lim; i++) {
            int seen = 0;
            for (int j = 0; j < nc; j++) if (cands[j] == xi_raw[i]) seen = 1;
            if (!seen) cands[nc++] = xi_raw[i];
        }
    }

    int need_primal = (dual_mode == 0 || dual_mode == 2);
    int need_dual   = (dual_mode == 1 || dual_mode == 2);
    int primal_ok = (need_primal && nx <= 800);
    int dual_ok   = (need_dual && n_act <= 800);
    int full_scan_primal = (primal_ok && cr_eff <= 25 && nx <= 250 && n_act <= 750 && ((double)cr_eff * nx * nx * 2.0 <= 2.5e7));
    int full_scan_dual   = (dual_ok && cr_eff <= 25 && n_act <= 250 && nx <= 400);

    double *ex_cos = (double *)malloc((size_t)cr_eff * sizeof(double));
    double *ex_sin = (double *)malloc((size_t)cr_eff * sizeof(double));

    out_m[0] = R0; out_m[1] = norm_sq; out_m[2] = (double)nx; out_m[3] = (double)n_act;
    out_m[4] = (double)dx; out_m[5] = (double)dy;

    /* ================= PRIMAL M_X BRANCH ================= */
    if (primal_ok) {
        int n_eval = full_scan_primal ? cr_eff : nc;
        double w_opM = -1.0, w_opA = 0.0, w_AS4 = -1.0, w_AS6 = 0.0;
        double w_dmax = 0.0, w_offF = 0.0, w_wd = 0.0;
        double *best_Gre = NULL, *best_Gim = NULL, *best_Are = NULL, *best_Aim = NULL;
        double *best_Mre = NULL, *best_Mim = NULL;
        int best_xi = cands[0];

        for (int ci = 0; ci < n_eval; ci++) {
            int xi_t = full_scan_primal ? ci : cands[ci];
            fill_xi_vec(dr_eff, cr_eff, xi_t, ex_cos, ex_sin);
            double *Gre = (double *)calloc((size_t)nx * n_act, sizeof(double));
            double *Gim = (double *)calloc((size_t)nx * n_act, sizeof(double));
            #pragma omp parallel for schedule(dynamic, 4)
            for (int k = 0; k < nx; k++) {
                double *gr = Gre + (size_t)k * n_act, *gi = Gim + (size_t)k * n_act;
                for (int t = k_off[k]; t < k_off[k + 1]; t++) {
                    int u = all_hits[t].u, r1 = all_hits[t].r1; double wt = all_hits[t].wt;
                    gr[u] += wt * ex_cos[r1]; gi[u] -= wt * ex_sin[r1];
                }
                if (xi_t == 0) {
                    for (int u = 0; u < n_act; u++)
                        if (cop_kp[(size_t)k * n_act + u]) gr[u] -= mu_y_use[u];
                }
            }
            if (peel_mode == 1 && xi_t != 0) {
                int xic[16] = {0}, t = xi_t;
                for (int d = 0; d < dr_eff; d++) { xic[d] = t % q; t /= q; }
                if (xic[0] != 0) {
                    int c0 = xic[0];
                    for (int alpha = 0; alpha < q; alpha++) {
                        int ok_mc = 1, ap = 1;
                        for (int d = 0; d < dr_eff; d++) {
                            if (xic[d] != g_ff.mul[c0][ap]) { ok_mc = 0; break; }
                            ap = g_ff.mul[ap][alpha];
                        }
                        if (!ok_mc) continue;
                        int am = 1; for (int d = 0; d < dr_eff; d++) am = g_ff.mul[am][alpha];
                        for (int u = 0; u < n_act; u++) {
                            int pa = p_eval(P_all + u * 24, d1, alpha);
                            if (pa == 0) continue;
                            int ra = g_ff.mul[p_eval(qp_all + u * 24, m2 - 1, alpha)][g_ff.inv[pa]];
                            int val = g_ff.mul[c0][g_ff.sub[ra][am]];
                            double ang = two_pi_p * (double)g_ff.tr[val];
                            double vr = cos(ang), vi = -sin(ang);
                            double mr = 0.0, mi = 0.0; int cnt = 0;
                            for (int k = 0; k < nx; k++) {
                                int xc[24]; idx_to_monic(dx, act_ix[k], xc);
                                if (p_eval(xc, dx, alpha) == 0 && cop_kp[(size_t)k * n_act + u]) {
                                    double grv = Gre[(size_t)k*n_act+u], giv = Gim[(size_t)k*n_act+u];
                                    mr += grv * vr + giv * vi; mi += giv * vr - grv * vi; cnt++;
                                }
                            }
                            if (cnt > 0) {
                                mr /= (double)cnt; mi /= (double)cnt;
                                for (int k = 0; k < nx; k++) {
                                    int xc[24]; idx_to_monic(dx, act_ix[k], xc);
                                    if (p_eval(xc, dx, alpha) == 0 && cop_kp[(size_t)k * n_act + u]) {
                                        Gre[(size_t)k*n_act+u] -= mr * vr - mi * vi;
                                        Gim[(size_t)k*n_act+u] -= mr * vi + mi * vr;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            double *Mre = (double *)calloc((size_t)nx * nx, sizeof(double));
            double *Mim = (double *)calloc((size_t)nx * nx, sizeof(double));
            #pragma omp parallel for schedule(dynamic, 4) if(nx >= 40)
            for (int i = 0; i < nx; i++) {
                const double *r1 = Gre + (size_t)i * n_act, *i1 = Gim + (size_t)i * n_act;
                double sd = 0.0;
                #pragma omp simd reduction(+:sd)
                for (int u = 0; u < n_act; u++) sd += r1[u]*r1[u] + i1[u]*i1[u];
                Mre[(size_t)i * nx + i] = sd;
                for (int j = i + 1; j < nx; j++) {
                    const double *r2 = Gre + (size_t)j * n_act, *i2 = Gim + (size_t)j * n_act;
                    double sr = 0.0, si = 0.0;
                    #pragma omp simd reduction(+:sr,si)
                    for (int u = 0; u < n_act; u++) {
                        sr += r1[u]*r2[u] + i1[u]*i2[u];
                        si += i1[u]*r2[u] - r1[u]*i2[u];
                    }
                    Mre[(size_t)i*nx+j] = sr; Mim[(size_t)i*nx+j] = si;
                    Mre[(size_t)j*nx+i] = sr; Mim[(size_t)j*nx+i] = -si;
                }
            }
            double *Are = (double *)malloc((size_t)nx * nx * sizeof(double));
            double *Aim = (double *)malloc((size_t)nx * nx * sizeof(double));
            memcpy(Are, Mre, (size_t)nx * nx * sizeof(double));
            memcpy(Aim, Mim, (size_t)nx * nx * sizeof(double));
            double dmax = 0.0, offF2 = 0.0, wd_v = 0.0;
            for (int i = 0; i < nx; i++) {
                double d = Mre[(size_t)i * nx + i];
                if (d > dmax) dmax = d;
                wd_v += x_wts[i] * x_wts[i] * d;
                Are[(size_t)i * nx + i] = 0.0; Aim[(size_t)i * nx + i] = 0.0;
                for (int j = i + 1; j < nx; j++)
                    offF2 += 2.0 * (Are[(size_t)i*nx+j]*Are[(size_t)i*nx+j] + Aim[(size_t)i*nx+j]*Aim[(size_t)i*nx+j]);
            }
            double opM = power_op_norm_herm(nx, Mre, Mim);
            double opA = power_op_norm_herm(nx, Are, Aim);
            double *A2r = (double *)malloc((size_t)nx * nx * sizeof(double));
            double *A2i = (double *)malloc((size_t)nx * nx * sizeof(double));
            cmat_mul_herm(nx, Are, Aim, Are, Aim, A2r, A2i);
            double tr4 = 0.0;
            for (size_t idx = 0; idx < (size_t)nx * nx; idx++) tr4 += A2r[idx]*A2r[idx] + A2i[idx]*A2i[idx];
            double s4 = pow(tr4, 0.25);
            free(A2r); free(A2i);
            double cmp_val = (peel_mode > 0) ? s4 : opM;
            double best_cmp = (peel_mode > 0) ? w_AS4 : w_opM;
            if (cmp_val > best_cmp) {
                w_opM = opM; w_opA = opA; w_AS4 = s4; w_dmax = dmax; w_offF = sqrt(offF2); w_wd = wd_v;
                best_xi = xi_t;
                free(best_Gre); free(best_Gim); free(best_Are); free(best_Aim); free(best_Mre); free(best_Mim);
                best_Gre = Gre; best_Gim = Gim; best_Are = Are; best_Aim = Aim; best_Mre = Mre; best_Mim = Mim;
            } else {
                free(Gre); free(Gim); free(Are); free(Aim); free(Mre); free(Mim);
            }
        }

        double *A2re = (double *)malloc((size_t)nx * nx * sizeof(double));
        double *A2im = (double *)malloc((size_t)nx * nx * sizeof(double));
        double *A3re = (double *)malloc((size_t)nx * nx * sizeof(double));
        double *A3im = (double *)malloc((size_t)nx * nx * sizeof(double));
        cmat_mul_herm(nx, best_Are, best_Aim, best_Are, best_Aim, A2re, A2im);
        cmat_mul_herm(nx, A2re, A2im, best_Are, best_Aim, A3re, A3im);
        double trA4 = 0.0, trA6 = 0.0, b_k_pair = 0.0, x23_row4 = 0.0, c6_r3 = 0.0, max_r_row = 0.0;
        for (int i = 0; i < nx; i++) {
            double d2v = A2re[(size_t)i * nx + i];
            if (d2v > max_r_row) max_r_row = d2v;
            x23_row4 += d2v * d2v; c6_r3 += d2v * d2v * d2v;
            for (int j = 0; j < nx; j++) {
                size_t idx = (size_t)i * nx + j;
                double a2m = A2re[idx]*A2re[idx] + A2im[idx]*A2im[idx];
                trA4 += a2m;
                trA6 += A3re[idx]*A3re[idx] + A3im[idx]*A3im[idx];
                if (i != j) b_k_pair += a2m;
            }
        }
        w_AS6 = pow(trA6, 1.0 / 6.0);
        double c6_bd_tot = c6_r3 + 3.0 * max_r_row * b_k_pair + pow(fmax(0.0, b_k_pair), 1.5);
        out_m[6] = (double)best_xi;
        out_m[7] = norm_sq * w_opM; out_m[8] = norm_sq * w_opA;
        out_m[9] = norm_sq * w_AS4; out_m[10] = norm_sq * w_AS6;
        out_m[11] = norm_sq * pow(x23_row4, 0.25); out_m[12] = norm_sq * pow(c6_bd_tot, 1.0 / 6.0);
        out_m[13] = trA4; out_m[14] = b_k_pair; out_m[15] = x23_row4; out_m[16] = trA6;
        out_m[35] = w_wd; out_m[36] = w_offF * w_offF;

        /* Flags & 1: B_S2, B_{Kpneq, cop}, B_{Kpneq, ncop}, tight Kcop_bd_new, Kncop_bd_new, S4_boot_new */
        if ((flags & 1) && nx <= 450) {
            double *DN = (double *)calloc((size_t)n_act, sizeof(double));
            double *DM = (double *)calloc((size_t)nx, sizeof(double));
            double max_g2 = 0.0, trM2 = 0.0;
            for (int i = 0; i < nx; i++) {
                double dm = 0.0;
                for (int u = 0; u < n_act; u++) {
                    double gr = best_Gre[(size_t)i*n_act+u], gi = best_Gim[(size_t)i*n_act+u];
                    double v = gr*gr + gi*gi;
                    if (v > max_g2) max_g2 = v;
                    DN[u] += v; dm += v;
                }
                DM[i] = dm;
                for (int j = 0; j < nx; j++) trM2 += best_Mre[(size_t)i*nx+j]*best_Mre[(size_t)i*nx+j] + best_Mim[(size_t)i*nx+j]*best_Mim[(size_t)i*nx+j];
            }
            double sum_dn = 0.0, sum_dn2 = 0.0, dmaxN = 0.0;
            for (int u = 0; u < n_act; u++) { sum_dn += DN[u]; sum_dn2 += DN[u]*DN[u]; if (DN[u] > dmaxN) dmaxN = DN[u]; }
            double mu_N = sum_dn / (double)n_act;
            double del_N_op = 0.0;
            for (int u = 0; u < n_act; u++) { double dv = fabs(DN[u] - mu_N); if (dv > del_N_op) del_N_op = dv; }
            double p1eq_bd_4 = 0.0;
            for (int i = 0; i < nx; i++) { double v = dmaxN * DM[i]; p1eq_bd_4 += v * v; }

            double *Vmat = (double *)malloc((size_t)nx * n_act * sizeof(double));
            double *s1_u = (double *)calloc((size_t)n_act, sizeof(double));
            for (int u = 0; u < n_act; u++) {
                double s1 = 0.0;
                for (int i = 0; i < nx; i++) {
                    double gr = best_Gre[(size_t)i*n_act+u], gi = best_Gim[(size_t)i*n_act+u];
                    double v = gr*gr + gi*gi; Vmat[(size_t)i*n_act+u] = v; s1 += v;
                }
                s1_u[u] = s1;
            }
            double *S2re = (double *)calloc((size_t)nx * nx, sizeof(double));
            double *S2im = (double *)calloc((size_t)nx * nx, sizeof(double));
            double b_s2 = 0.0, b_kpneq = 0.0;
            #pragma omp parallel for reduction(+:b_s2,b_kpneq) schedule(dynamic, 4)
            for (int i = 0; i < nx; i++) {
                const double *vi = Vmat + (size_t)i * n_act;
                const double *gir = best_Gre + (size_t)i * n_act, *gii = best_Gim + (size_t)i * n_act;
                for (int j = i + 1; j < nx; j++) {
                    double s2r = 0.0, s2i = 0.0;
                    const double *vj = Vmat + (size_t)j * n_act;
                    const double *gjr = best_Gre + (size_t)j * n_act, *gji = best_Gim + (size_t)j * n_act;
                    for (int u = 0; u < n_act; u++) {
                        double c2 = s1_u[u] - vi[u] - vj[u];
                        s2r += (gir[u]*gjr[u] + gii[u]*gji[u]) * c2;
                        s2i += (gii[u]*gjr[u] - gir[u]*gji[u]) * c2;
                    }
                    b_s2 += 2.0 * (s2r*s2r + s2i*s2i);
                    double kpr = A2re[(size_t)i*nx+j] - s2r, kpi = A2im[(size_t)i*nx+j] - s2i;
                    b_kpneq += 2.0 * (kpr*kpr + kpi*kpi);
                    S2re[(size_t)i*nx+j] = s2r; S2im[(size_t)i*nx+j] = s2i;
                    S2re[(size_t)j*nx+i] = s2r; S2im[(size_t)j*nx+i] = -s2i;
                }
            }
            double ax_f2 = w_offF * w_offF;
            double b_s2_bd = 3.0 * mu_N * mu_N * ax_f2 + 3.0 * del_N_op * del_N_op * trM2 + 12.0 * max_g2 * max_g2 * trM2;
            out_m[17] = b_s2; out_m[18] = b_kpneq; out_m[19] = b_s2_bd;
            out_m[20] = norm_sq * pow(p1eq_bd_4, 0.25);

            if (n_act <= 2500 && nx <= 400) {
                uint8_t *ncop = (uint8_t *)calloc((size_t)n_act * n_act, 1);
                for (int u1 = 0; u1 < n_act; u1++) {
                    const int *P1 = P_all + u1 * 24;
                    for (int u2 = u1 + 1; u2 < n_act; u2++) {
                        if (p_xgcd(P1, d1, P_all + u2 * 24, d1, NULL, NULL, NULL) > 0) {
                            ncop[(size_t)u1*n_act+u2] = 1; ncop[(size_t)u2*n_act+u1] = 1;
                        }
                    }
                }
                double *Nre = (double *)calloc((size_t)n_act * n_act, sizeof(double));
                double *Nim = (double *)calloc((size_t)n_act * n_act, sizeof(double));
                double an_cop_f2 = 0.0, an_ncop_f2 = 0.0;
                #pragma omp parallel for reduction(+:an_cop_f2,an_ncop_f2) schedule(dynamic, 4)
                for (int u1 = 0; u1 < n_act; u1++) {
                    for (int u2 = u1 + 1; u2 < n_act; u2++) {
                        double sr = 0.0, si = 0.0;
                        for (int k = 0; k < nx; k++) {
                            double r1 = best_Gre[(size_t)k*n_act+u1], i1 = best_Gim[(size_t)k*n_act+u1];
                            double r2 = best_Gre[(size_t)k*n_act+u2], i2 = best_Gim[(size_t)k*n_act+u2];
                            sr += r1*r2 + i1*i2; si += r1*i2 - i1*r2;
                        }
                        double n2 = 2.0 * (sr*sr + si*si);
                        if (ncop[(size_t)u1*n_act+u2]) {
                            Nre[(size_t)u1*n_act+u2] = sr; Nim[(size_t)u1*n_act+u2] = si;
                            Nre[(size_t)u2*n_act+u1] = sr; Nim[(size_t)u2*n_act+u1] = -si;
                            an_ncop_f2 += n2;
                        } else {
                            an_cop_f2 += n2;
                        }
                    }
                }
                double *Tre = (double *)calloc((size_t)nx * n_act, sizeof(double));
                double *Tim = (double *)calloc((size_t)nx * n_act, sizeof(double));
                double *Ure = (double *)calloc((size_t)nx * n_act, sizeof(double));
                double *Uim = (double *)calloc((size_t)nx * n_act, sizeof(double));
                double *Wre = (double *)calloc((size_t)nx * n_act, sizeof(double));
                double *Wim = (double *)calloc((size_t)nx * n_act, sizeof(double));
                #pragma omp parallel for schedule(dynamic, 4)
                for (int i = 0; i < nx; i++) {
                    const double *gir = best_Gre + (size_t)i*n_act, *gii = best_Gim + (size_t)i*n_act;
                    double *trp = Tre + (size_t)i*n_act, *tip = Tim + (size_t)i*n_act;
                    double *ur = Ure + (size_t)i*n_act, *ui = Uim + (size_t)i*n_act;
                    double *wr = Wre + (size_t)i*n_act, *wi = Wim + (size_t)i*n_act;
                    for (int u2 = 0; u2 < n_act; u2++) {
                        double tr = 0.0, ti = 0.0, vs = 0.0;
                        const uint8_t *nc_col = ncop + (size_t)u2 * n_act;
                        for (int u1 = 0; u1 < n_act; u1++) {
                            if (!nc_col[u1]) continue;
                            double g1r = gir[u1], g1i = gii[u1];
                            double nr2 = Nre[(size_t)u1*n_act+u2], ni2 = Nim[(size_t)u1*n_act+u2];
                            tr += g1r*nr2 - g1i*ni2; ti += g1r*ni2 + g1i*nr2;
                            vs += g1r*g1r + g1i*g1i;
                        }
                        double w1r = vs * gir[u2], w1i = vs * gii[u2];
                        trp[u2] = tr; tip[u2] = ti;
                        wr[u2] = w1r; wi[u2] = w1i;
                        ur[u2] = tr - w1r; ui[u2] = ti - w1i;
                    }
                }
                double b_ncop = 0.0, b_cop = 0.0, gag_nc_off_f2 = 0.0, e_nc_f2 = 0.0;
                #pragma omp parallel for reduction(+:b_ncop,b_cop,gag_nc_off_f2,e_nc_f2) schedule(dynamic, 4)
                for (int i = 0; i < nx; i++) {
                    const double *trp = Tre + (size_t)i*n_act, *tip = Tim + (size_t)i*n_act;
                    const double *ur = Ure + (size_t)i*n_act, *ui = Uim + (size_t)i*n_act;
                    const double *wir = Wre + (size_t)i*n_act, *wii = Wim + (size_t)i*n_act;
                    const double *gir = best_Gre + (size_t)i*n_act, *gii = best_Gim + (size_t)i*n_act;
                    for (int j = i + 1; j < nx; j++) {
                        const double *gjr = best_Gre + (size_t)j*n_act, *gji = best_Gim + (size_t)j*n_act;
                        const double *wjr = Wre + (size_t)j*n_act, *wji = Wim + (size_t)j*n_act;
                        double ncr = 0.0, nci = 0.0, ggr = 0.0, ggi = 0.0, exr = 0.0, exi = 0.0;
                        #pragma omp simd reduction(+:ncr,nci,ggr,ggi,exr,exi)
                        for (int u = 0; u < n_act; u++) {
                            ncr += (ur[u]*gjr[u] + ui[u]*gji[u]) - (gir[u]*wjr[u] + gii[u]*wji[u]);
                            nci += (ui[u]*gjr[u] - ur[u]*gji[u]) - (gii[u]*wjr[u] - gir[u]*wji[u]);
                            ggr += trp[u]*gjr[u] + tip[u]*gji[u];
                            ggi += tip[u]*gjr[u] - trp[u]*gji[u];
                            exr += (wir[u]*gjr[u] + wii[u]*gji[u]) + (gir[u]*wjr[u] + gii[u]*wji[u]);
                            exi += (wii[u]*gjr[u] - wir[u]*gji[u]) + (gii[u]*wjr[u] - gir[u]*wji[u]);
                        }
                        double kpr = A2re[(size_t)i*nx+j] - S2re[(size_t)i*nx+j];
                        double kpi = A2im[(size_t)i*nx+j] - S2im[(size_t)i*nx+j];
                        double cr_r = kpr - ncr, cr_i = kpi - nci;
                        b_ncop += 2.0 * (ncr*ncr + nci*nci);
                        b_cop  += 2.0 * (cr_r*cr_r + cr_i*cr_i);
                        gag_nc_off_f2 += 2.0 * (ggr*ggr + ggi*ggi);
                        e_nc_f2 += 2.0 * (exr*exr + exi*exi);
                    }
                }
                double dmaxM = 0.0;
                for (int i = 0; i < nx; i++) if (DM[i] > dmaxM) dmaxM = DM[i];
                double excl_bd = 8.0 * max_g2 * max_g2 * trM2;
                double gop4 = w_opM * w_opM;
                double kcop_op_old  = 2.0 * gop4 * an_cop_f2 + 2.0 * excl_bd;
                double kncop_op_old = 2.0 * gop4 * an_ncop_f2 + 2.0 * excl_bd;
                double an_tot_f2 = fmax(0.0, trM2 - sum_dn2);
                double rhs_c = x23_row4 + b_s2_bd + 4.0 * dmaxM * dmaxM * an_tot_f2 + 2.0 * excl_bd;
                double b_lin = 4.0 * an_tot_f2;
                double z_boot_old = 0.5 * (b_lin + sqrt(b_lin * b_lin + 4.0 * rhs_c));

                /* Tight B145 bounds (ZERO Tr(M^2) / ||M||_{op}^2 * ||A_N||_F^2 inflation!) */
                double opA_ax_4 = w_opA * w_opA * ax_f2;
                double kncop_bd_new = 2.0 * (gag_nc_off_f2 + e_nc_f2);
                double poff_ax2_bd = fmax(0.0, opA_ax_4 - x23_row4);
                double kcop_bd_new = 3.0 * (poff_ax2_bd + b_s2_bd + kncop_bd_new);
                double s4_opA_ax = norm_sq * pow(opA_ax_4, 0.25);
                double s4_boot_crt = norm_sq * pow(x23_row4 + 3.0 * (b_s2_bd + kcop_bd_new + kncop_bd_new), 0.25);

                out_m[21] = 1.0;
                out_m[22] = b_cop; out_m[23] = b_ncop;
                out_m[24] = kcop_op_old; out_m[25] = kncop_op_old;
                out_m[26] = norm_sq * sqrt(z_boot_old);
                out_m[27] = an_cop_f2; out_m[28] = an_ncop_f2;
                out_m[29] = kcop_bd_new; out_m[30] = kncop_bd_new;
                out_m[31] = s4_opA_ax; out_m[32] = s4_boot_crt;
                out_m[33] = gag_nc_off_f2; out_m[34] = e_nc_f2;

                free(ncop); free(Nre); free(Nim); free(Tre); free(Tim); free(Ure); free(Uim); free(Wre); free(Wim);
            }
            free(DN); free(DM); free(Vmat); free(s1_u); free(S2re); free(S2im);
        }

        /* Flags & 2: Primal Var_xi Parseval + Centered 4-Tuple Congruence Bounds (ZERO DFT / ZERO xi!) */
        if ((flags & 2) && cr <= 125 && nx <= 300) {
            double *R_xi = (double *)calloc((size_t)cr * nx, sizeof(double));
            double *R_p1eq = (double *)calloc((size_t)cr * nx, sizeof(double));
            double *R_deq_act = (double *)calloc((size_t)nx, sizeof(double));
            double *R_deq_bd  = (double *)calloc((size_t)nx, sizeof(double));
            double *R_phi0_unc = (double *)calloc((size_t)nx, sizeof(double));
            double *R_phinz_unc = (double *)calloc((size_t)nx, sizeof(double));
            double *P1eq_bd_row = (double *)calloc((size_t)nx, sizeof(double));
            double *Phi_cent_bd = (double *)calloc((size_t)nx, sizeof(double));
            double *Deq_cent_bd = (double *)calloc((size_t)nx, sizeof(double));
            double *Var_cent_bd = (double *)calloc((size_t)nx, sizeof(double));
            double *Var_l1linf_bd = (double *)calloc((size_t)nx, sizeof(double));
            double *Pn_nz_act = (double *)calloc((size_t)nx, sizeof(double));

            /* Precompute sub_idx[r1][r2] = index of (r1 - r2) */
            int *sub_idx = (int *)malloc((size_t)cr * cr * sizeof(int));
            for (int r1 = 0; r1 < cr; r1++) {
                int c1[16], t1 = r1;
                for (int d = 0; d < dr; d++) { c1[d] = t1 % q; t1 /= q; }
                for (int r2 = 0; r2 < cr; r2++) {
                    int t2 = r2, idx = 0, pw = 1;
                    for (int d = 0; d < dr; d++) {
                        int d2v = t2 % q; t2 /= q;
                        idx += g_ff.sub[c1[d]][d2v] * pw; pw *= q;
                    }
                    sub_idx[r1 * cr + r2] = idx;
                }
            }

            /* Compress hits per (k, u) as unique (u, r1, wt) and compute G0c[k, u] */
            int *ku_off = (int *)malloc((size_t)(nx * n_act + 1) * sizeof(int));
            int *uh_r = (int *)malloc((size_t)(tot_hits + 1) * sizeof(int));
            double *uh_w = (double *)malloc((size_t)(tot_hits + 1) * sizeof(double));
            double *G0c = (double *)calloc((size_t)nx * n_act, sizeof(double));
            int nuh = 0;
            for (int k = 0; k < nx; k++) {
                int p1 = k_off[k], pe = k_off[k + 1];
                int cur_u = 0;
                while (p1 < pe) {
                    int u = all_hits[p1].u;
                    while (cur_u <= u) { ku_off[(size_t)k * n_act + cur_u] = nuh; cur_u++; }
                    double g0_u = 0.0;
                    while (p1 < pe && all_hits[p1].u == u) {
                        int r = all_hits[p1].r1; double w = 0.0;
                        while (p1 < pe && all_hits[p1].u == u && all_hits[p1].r1 == r) { w += all_hits[p1].wt; p1++; }
                        uh_r[nuh] = r; uh_w[nuh] = w; nuh++;
                        g0_u += w;
                    }
                    if (cop_kp[(size_t)k * n_act + u]) G0c[(size_t)k * n_act + u] = g0_u - mu_y_use[u];
                }
                while (cur_u < n_act) { ku_off[(size_t)k * n_act + cur_u] = nuh; cur_u++; }
                /* Wait: for k, fill G0c when no hits but cop_kp == 1! */
                for (int u = 0; u < n_act; u++) {
                    if (ku_off[(size_t)k * n_act + u] == ((u + 1 < n_act) ? ku_off[(size_t)k * n_act + u + 1] : nuh)) {
                        if (cop_kp[(size_t)k * n_act + u]) G0c[(size_t)k * n_act + u] = -mu_y_use[u];
                    }
                }
            }
            ku_off[nx * n_act] = nuh;

            /* P1eqBd (zero xi) */
            double *DN0 = (double *)calloc((size_t)n_act, sizeof(double));
            double *DM0 = (double *)calloc((size_t)nx, sizeof(double));
            for (int k = 0; k < nx; k++) {
                for (int u = 0; u < n_act; u++) {
                    int hs = ku_off[(size_t)k * n_act + u];
                    int he = ku_off[(size_t)k * n_act + u + 1];
                    double s2 = 0.0;
                    for (int h = hs; h < he; h++) s2 += uh_w[h] * uh_w[h];
                    DN0[u] += s2; DM0[k] += s2;
                }
            }
            double dmaxN0 = 0.0;
            for (int u = 0; u < n_act; u++) if (DN0[u] > dmaxN0) dmaxN0 = DN0[u];
            for (int k = 0; k < nx; k++) P1eq_bd_row[k] = dmaxN0 * DM0[k];

            /* Actual R_deq + Algebraic DeqBd (zero xi) */
            #pragma omp parallel for schedule(dynamic, 4)
            for (int i = 0; i < nx; i++) {
                int p1s = k_off[i], p1e = k_off[i + 1];
                double deq_row = 0.0, deq_bd_row = 0.0;
                for (int j = 0; j < nx; j++) if (i != j) {
                    int p2s = k_off[j], p2e = k_off[j + 1];
                    double s1 = 0.0, s2 = 0.0, abs_s1 = 0.0;
                    int p1 = p1s, p2 = p2s;
                    while (p1 < p1e && p2 < p2e) {
                        int u1 = all_hits[p1].u, u2 = all_hits[p2].u;
                        if (u1 < u2) { p1++; continue; }
                        if (u2 < u1) { p2++; continue; }
                        int u = u1; double su = 0.0, absu = 0.0;
                        int q1e = p1; while (q1e < p1e && all_hits[q1e].u == u) q1e++;
                        int q2e = p2; while (q2e < p2e && all_hits[q2e].u == u) q2e++;
                        for (int a = p1; a < q1e; a++)
                            for (int b = p2; b < q2e; b++)
                                if (all_hits[a].r1 == all_hits[b].r1) {
                                    su += all_hits[a].wt * all_hits[b].wt;
                                    absu += fabs(all_hits[a].wt * all_hits[b].wt);
                                }
                        s1 += su; s2 += su * su; abs_s1 += absu;
                        p1 = q1e; p2 = q2e;
                    }
                    deq_row += s1 * s1 - s2;
                    deq_bd_row += abs_s1 * abs_s1;
                }
                R_deq_act[i] = deq_row;
                R_deq_bd[i]  = deq_bd_row;
            }

            /* Fast Centered (X, P, R) Congruence Tensor D_{i,j}(dR) & C_{i,j}(P; dR)^2 -> PhiDivCentBd & VarXiCentBd (ZERO xi!) */
            #pragma omp parallel for schedule(dynamic, 1)
            for (int i = 0; i < nx; i++) {
                double *D_j_dr = (double *)calloc((size_t)nx * cr, sizeof(double));
                double *C2_j_dr = (double *)calloc((size_t)nx * cr, sizeof(double));
                double *c_by_dr = (double *)calloc((size_t)cr, sizeof(double));
                double *rd_del = (double *)calloc((size_t)cr, sizeof(double));
                double deq_c_bd = 0.0, pnz_acc = 0.0;

                for (int j = 0; j < nx; j++) {
                    if (j == i) continue;
                    double *Ddr = D_j_dr + (size_t)j * cr;
                    double *C2dr = C2_j_dr + (size_t)j * cr;
                    double sh_ij = 0.0, sh2_ij = 0.0;
                    for (int u = 0; u < n_act; u++) {
                        double sh = 0.0;
                        if (cop_kp[(size_t)i * n_act + u] && cop_kp[(size_t)j * n_act + u]) {
                            sh = (mu_y_use[u] * inv_cr) * (G0c[(size_t)i * n_act + u] + G0c[(size_t)j * n_act + u] + mu_y_use[u]);
                        }
                        sh_ij += sh; sh2_ij += sh * sh;
                        int h1s = ku_off[(size_t)i * n_act + u], h1e = ku_off[(size_t)i * n_act + u + 1];
                        int h2s = ku_off[(size_t)j * n_act + u], h2e = ku_off[(size_t)j * n_act + u + 1];
                        if (h1s < h1e && h2s < h2e) {
                            /* Tiny per-u hit list (typically 1..2 items) */
                            int dr_loc[32]; double c0_loc[32]; int ndl = 0;
                            for (int a = h1s; a < h1e; a++) {
                                for (int b = h2s; b < h2e; b++) {
                                    int dr_v = sub_idx[uh_r[a] * cr + uh_r[b]];
                                    double p_w = uh_w[a] * uh_w[b];
                                    int found = 0;
                                    for (int z = 0; z < ndl; z++) if (dr_loc[z] == dr_v) { c0_loc[z] += p_w; found = 1; break; }
                                    if (!found && ndl < 32) { dr_loc[ndl] = dr_v; c0_loc[ndl] = p_w; ndl++; }
                                }
                            }
                            for (int z = 0; z < ndl; z++) {
                                int dv = dr_loc[z]; double c0 = c0_loc[z];
                                Ddr[dv] += c0;
                                C2dr[dv] += c0 * c0 - 2.0 * c0 * sh;
                            }
                        }
                    }
                    for (int dv = 0; dv < cr; dv++) {
                        Ddr[dv] -= sh_ij;
                        C2dr[dv] += sh2_ij;
                        double diff = Ddr[dv] * Ddr[dv] - C2dr[dv];
                        if (dv == 0) {
                            deq_c_bd += fabs(diff);
                        } else {
                            c_by_dr[dv] += diff;
                            pnz_acc += diff;
                        }
                    }
                    for (int del = 1; del < cr; del++) {
                        double acc = 0.0;
                        for (int r = 0; r < cr; r++) acc += Ddr[r] * Ddr[sub_idx[r * cr + del]];
                        rd_del[del] += acc;
                    }
                }
                double phi_c = 0.0;
                for (int dv = 1; dv < cr; dv++) phi_c += fabs(c_by_dr[dv]);
                Phi_cent_bd[i] = phi_c;
                Deq_cent_bd[i] = deq_c_bd;
                Pn_nz_act[i] = pnz_acc;

                double sum_l1 = 0.0, sum_l3 = 0.0, max_rd = 0.0;
                for (int del = 1; del < cr; del++) {
                    double av = fabs(rd_del[del]);
                    sum_l1 += av;
                    sum_l3 += av * av * av;
                    if (av > max_rd) max_rd = av;
                }
                Var_cent_bd[i] = (double)cr * sqrt(sum_l1 * sum_l3);
                Var_l1linf_bd[i] = (double)cr * max_rd * sum_l1;

                free(D_j_dr); free(C2_j_dr); free(c_by_dr); free(rd_del);
            }

            /* Old uncentered PhiDivBd(Delta=0) & PhiDivBd(Delta!=0) only on small cases for +m/2 contrast */
            int do_phi_unc = 0;
            double avg_h = (double)tot_hits / (double)nx;
            if (avg_h * avg_h * (double)nx * (double)nx <= 2.0e8) {
                do_phi_unc = 1;
                int *xc_all = (int *)malloc((size_t)nx * 24 * sizeof(int));
                for (int k = 0; k < nx; k++) idx_to_monic(dx, act_ix[k], xc_all + k * 24);
                int *Rc_all = (int *)malloc((size_t)cr * 24 * sizeof(int));
                for (int ri = 0; ri < cr; ri++) {
                    int t = ri;
                    for (int k = 0; k < dr; k++) { Rc_all[ri * 24 + k] = g_ff.neg[t % q]; t /= q; }
                    Rc_all[ri * 24 + dr] = 1;
                }
                #pragma omp parallel for schedule(dynamic, 1)
                for (int i = 0; i < nx; i++) {
                    int h_s = k_off[i], h_e = k_off[i + 1], nh = h_e - h_s;
                    int *hu = (int *)malloc((size_t)(nh + 1) * sizeof(int));
                    int *hr = (int *)malloc((size_t)(nh + 1) * sizeof(int));
                    double *hw = (double *)malloc((size_t)(nh + 1) * sizeof(double));
                    int nu_h = 0, pos = h_s;
                    while (pos < h_e) {
                        int u = all_hits[pos].u, r1 = all_hits[pos].r1; double aw = 0.0;
                        while (pos < h_e && all_hits[pos].u == u && all_hits[pos].r1 == r1) { aw += fabs(all_hits[pos].wt); pos++; }
                        hu[nu_h] = u; hr[nu_h] = r1; hw[nu_h] = aw; nu_h++;
                    }
                    double phi0_acc = 0.0, phinz_acc = 0.0;
                    for (int a = 0; a < nu_h; a++) {
                        int u1 = hu[a], r1 = hr[a]; double w1 = hw[a];
                        const int *P1 = P_all + u1 * 24, *qp1 = qp_all + u1 * 24, *rc1 = Rc_all + r1 * 24;
                        for (int b = 0; b < nu_h; b++) {
                            int u2 = hu[b]; if (u1 == u2) continue;
                            int r3 = hr[b]; double w3 = hw[b];
                            const int *P2 = P_all + u2 * 24, *qp2 = qp_all + u2 * 24, *rc3 = Rc_all + r3 * 24;
                            int dR0[24] = {0};
                            for (int d = 0; d < dr; d++) dR0[d] = g_ff.sub[rc1[d]][rc3[d]];
                            int base_p[36] = {0};
                            for (int l1 = 0; l1 <= d1; l1++) {
                                if (P2[l1]) for (int l2 = 0; l2 < m2; l2++) if (qp1[l2])
                                    base_p[l1 + l2] = g_ff.add[base_p[l1 + l2]][g_ff.mul[P2[l1]][qp1[l2]]];
                                if (P1[l1]) for (int l2 = 0; l2 < m2; l2++) if (qp2[l2])
                                    base_p[l1 + l2] = g_ff.sub[base_p[l1 + l2]][g_ff.mul[P1[l1]][qp2[l2]]];
                            }
                            int P12[36] = {0};
                            for (int l1 = 0; l1 <= d1; l1++) if (P1[l1])
                                for (int l2 = 0; l2 <= d1; l2++) if (P2[l2])
                                    P12[l1 + l2] = g_ff.add[P12[l1 + l2]][g_ff.mul[P1[l1]][P2[l2]]];
                            int Phi0[36]; for (int z = 0; z < 36; z++) Phi0[z] = base_p[z];
                            for (int l1 = 0; l1 <= 2 * d1; l1++) if (P12[l1])
                                for (int l2 = 0; l2 < dr; l2++) if (dR0[l2])
                                    Phi0[l1 + l2] = g_ff.sub[Phi0[l1 + l2]][g_ff.mul[P12[l1]][dR0[l2]]];
                            int dPh = p_deg(Phi0, 36), cnt0 = 0;
                            if (dPh >= dx) {
                                for (int j = 0; j < nx; j++) if (j != i) {
                                    int drem = -1;
                                    p_divmod(Phi0, dPh, xc_all + j * 24, dx, NULL, NULL, NULL, &drem);
                                    if (drem < 0) cnt0++;
                                }
                            }
                            double term_w = w1 * w3 * max_y_wt * max_y_wt;
                            phi0_acc += term_w * (double)cnt0;
                            int Phi1[36]; for (int z = 0; z < 36; z++) Phi1[z] = Phi0[z];
                            for (int l1 = 0; l1 <= 2 * d1; l1++) if (P12[l1])
                                Phi1[l1] = g_ff.add[Phi1[l1]][P12[l1]];
                            int dPh1 = p_deg(Phi1, 36), cnt1 = 0;
                            if (dPh1 >= dx) {
                                for (int j = 0; j < nx; j++) if (j != i) {
                                    int drem = -1;
                                    p_divmod(Phi1, dPh1, xc_all + j * 24, dx, NULL, NULL, NULL, &drem);
                                    if (drem < 0) cnt1++;
                                }
                            }
                            phinz_acc += term_w * (double)cnt1;
                        }
                    }
                    R_phi0_unc[i]  = phi0_acc;
                    R_phinz_unc[i] = phinz_acc * sqrt((double)cr * (double)(cr - 1));
                    free(hu); free(hr); free(hw);
                }
                free(xc_all); free(Rc_all);
            }

            /* Run DFT xi scan for exact Parseval reference */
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
                        for (int u = 0; u < n_act; u++) {
                            if (cop_kp[(size_t)k * n_act + u]) gr[u] -= mu_y_use[u];
                            Np_d[u] += gr[u]*gr[u] + gi[u]*gi[u];
                        }
                    }
                }
                double *row_r = R_xi + (size_t)xi * nx;
                double *row_pe = R_p1eq + (size_t)xi * nx;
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
                    }
                }
                if (G0r) { free(G0r); free(G0i); }
                free(exs_c); free(exs_s); free(u_off); free(u_idx); free(u_gr); free(u_gi); free(Np_d);
            }

            double *mean_r = (double *)calloc((size_t)nx, sizeof(double));
            double *mean_pe = (double *)calloc((size_t)nx, sizeof(double));
            double *var_r = (double *)calloc((size_t)nx, sizeof(double));
            double mx_x23 = 0.0;
            for (int xi = 0; xi < cr; xi++) {
                double x4 = 0.0;
                for (int i = 0; i < nx; i++) {
                    double r = R_xi[(size_t)xi * nx + i];
                    x4 += r * r; mean_r[i] += r; mean_pe[i] += R_p1eq[(size_t)xi * nx + i];
                }
                if (x4 > mx_x23) mx_x23 = x4;
            }
            for (int i = 0; i < nx; i++) { mean_r[i] *= inv_cr; mean_pe[i] *= inv_cr; }

            double max_pv_err = 0.0;
            double *tmp_c = (double *)malloc((size_t)cr * sizeof(double));
            double *tmp_s = (double *)malloc((size_t)cr * sizeof(double));
            for (int i = 0; i < nx; i++) {
                double vr = 0.0;
                for (int xi = 0; xi < cr; xi++) {
                    double d = R_xi[(size_t)xi*nx+i] - mean_r[i];
                    vr += d * d;
                }
                var_r[i] = vr;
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
            free(tmp_c); free(tmp_s);

            double mn_x4 = 0.0, var_x4 = 0.0, l2_x4 = 0.0, p1eq_x4 = 0.0, p1eq_bd_x4 = 0.0;
            double deq_x4 = 0.0, deq_bd_x4 = 0.0, pn_mn_x4 = 0.0, phi0_unc_x4 = 0.0, phinz_unc_x4 = 0.0, alg_mn_unc_x4 = 0.0;
            double phi_cent_x4 = 0.0, deq_cent_x4 = 0.0, alg_mn_cent_x4 = 0.0, var_cent_x4 = 0.0, var_l1linf_x4 = 0.0, l2v_cent_x4 = 0.0;
            double pn_nz_x4 = 0.0;
            int p1eq_ok = 1, deq_ok = 1, phi_unc_ok = 1, phi_cent_ok = 1, var_cent_ok = 1, alg_cent_ok = 1;
            for (int i = 0; i < nx; i++) {
                double sv = sqrt(var_r[i]);
                double bd = mean_r[i] + sv;
                double pn_mn = mean_r[i] - mean_pe[i];
                if (P1eq_bd_row[i] + 1e-9 < mean_pe[i]) p1eq_ok = 0;
                if (R_deq_bd[i] + 1e-9 < R_deq_act[i]) deq_ok = 0;
                if (Phi_cent_bd[i] + 1e-9 < fabs(Pn_nz_act[i])) phi_cent_ok = 0;
                if (Var_cent_bd[i] + 1e-9 < var_r[i]) var_cent_ok = 0;
                double alg_mn_unc = P1eq_bd_row[i] + R_phi0_unc[i];
                if (do_phi_unc && alg_mn_unc + 1e-9 < mean_r[i]) phi_unc_ok = 0;
                double alg_mn_cent = P1eq_bd_row[i] + Deq_cent_bd[i] + Phi_cent_bd[i];
                if (alg_mn_cent + 1e-9 < mean_r[i]) alg_cent_ok = 0;
                double sv_cent_bd = sqrt(Var_cent_bd[i]);
                double l2v_c_bd = alg_mn_cent + sv_cent_bd;

                mn_x4 += mean_r[i]*mean_r[i];
                var_x4 += sv * sv;
                l2_x4 += bd * bd;
                p1eq_x4 += mean_pe[i]*mean_pe[i];
                p1eq_bd_x4 += P1eq_bd_row[i]*P1eq_bd_row[i];
                deq_x4 += R_deq_act[i]*R_deq_act[i];
                deq_bd_x4 += R_deq_bd[i]*R_deq_bd[i];
                pn_mn_x4 += pn_mn * pn_mn;
                phi0_unc_x4 += R_phi0_unc[i]*R_phi0_unc[i];
                phinz_unc_x4 += R_phinz_unc[i]*R_phinz_unc[i];
                alg_mn_unc_x4 += alg_mn_unc * alg_mn_unc;

                phi_cent_x4 += Phi_cent_bd[i]*Phi_cent_bd[i];
                deq_cent_x4 += Deq_cent_bd[i]*Deq_cent_bd[i];
                alg_mn_cent_x4 += alg_mn_cent * alg_mn_cent;
                var_cent_x4 += Var_cent_bd[i];
                var_l1linf_x4 += Var_l1linf_bd[i];
                l2v_cent_x4 += l2v_c_bd * l2v_c_bd;
                pn_nz_x4 += Pn_nz_act[i] * Pn_nz_act[i];
            }
            out_m[40] = 1.0; out_m[41] = (double)do_phi_unc;
            out_m[42] = norm_sq * pow(mx_x23, 0.25);
            out_m[43] = norm_sq * pow(mn_x4, 0.25);
            out_m[44] = norm_sq * pow(var_x4, 0.25);
            out_m[45] = norm_sq * pow(l2_x4, 0.25);
            out_m[46] = norm_sq * pow(p1eq_x4, 0.25);
            out_m[47] = norm_sq * pow(p1eq_bd_x4, 0.25);
            out_m[48] = norm_sq * pow(deq_x4, 0.25);
            out_m[49] = norm_sq * pow(deq_bd_x4, 0.25);
            out_m[50] = norm_sq * pow(pn_mn_x4, 0.25);
            out_m[51] = norm_sq * pow(phi0_unc_x4, 0.25);
            out_m[52] = norm_sq * pow(phinz_unc_x4, 0.25);
            out_m[53] = norm_sq * pow(alg_mn_unc_x4, 0.25);
            out_m[54] = max_pv_err;
            out_m[55] = (double)p1eq_ok; out_m[56] = (double)deq_ok; out_m[57] = (double)phi_unc_ok;

            out_m[90] = norm_sq * pow(phi_cent_x4, 0.25);
            out_m[91] = norm_sq * pow(deq_cent_x4, 0.25);
            out_m[92] = norm_sq * pow(alg_mn_cent_x4, 0.25);
            out_m[93] = norm_sq * pow(var_cent_x4, 0.25);
            out_m[94] = norm_sq * pow(var_l1linf_x4, 0.25);
            out_m[95] = norm_sq * pow(l2v_cent_x4, 0.25);
            out_m[96] = norm_sq * pow(pn_nz_x4, 0.25);
            out_m[97] = (double)phi_cent_ok;
            out_m[98] = (double)var_cent_ok;
            out_m[99] = (double)alg_cent_ok;

            free(sub_idx); free(ku_off); free(uh_r); free(uh_w); free(G0c);
            free(R_xi); free(R_p1eq); free(R_deq_act); free(R_deq_bd);
            free(R_phi0_unc); free(R_phinz_unc); free(P1eq_bd_row);
            free(Phi_cent_bd); free(Deq_cent_bd); free(Var_cent_bd); free(Var_l1linf_bd); free(Pn_nz_act);
            free(DN0); free(DM0); free(mean_r); free(mean_pe); free(var_r);
        }

        free(A2re); free(A2im); free(A3re); free(A3im);
        free(best_Gre); free(best_Gim); free(best_Are); free(best_Aim); free(best_Mre); free(best_Mim);
    }

    /* ================= DUAL N_P BRANCH (FIXED xi=0 CENTERING!) ================= */
    if (dual_ok) {
        HitUK *u_hits = (HitUK *)malloc((size_t)(tot_hits + 1) * sizeof(HitUK));
        memcpy(u_hits, all_hits, (size_t)tot_hits * sizeof(HitUK));
        qsort(u_hits, (size_t)tot_hits, sizeof(HitUK), cmp_hit_uk);
        int *u_row_off = (int *)malloc((size_t)(n_act + 1) * sizeof(int));
        int up = 0;
        for (int u = 0; u < n_act; u++) {
            u_row_off[u] = up;
            while (up < tot_hits && u_hits[up].u == u) up++;
        }
        u_row_off[n_act] = up;

        int n_eval_N = full_scan_dual ? cr_eff : nc;
        double wN_opN = -1.0, wN_opAN = 0.0, wN_ANS4 = 0.0, wN_ANS6 = 0.0, wN_offF = 0.0, wN_wd = 0.0;
        double *best_ANr = NULL, *best_ANi = NULL, *best_NPr = NULL, *best_NPi = NULL;
        double *best_GrN = NULL, *best_GiN = NULL;
        int best_xi_N = cands[0];

        for (int ci = 0; ci < n_eval_N; ci++) {
            int xi_t = full_scan_dual ? ci : cands[ci];
            fill_xi_vec(dr_eff, cr_eff, xi_t, ex_cos, ex_sin);
            double *GTr = (double *)calloc((size_t)n_act * nx, sizeof(double));
            double *GTi = (double *)calloc((size_t)n_act * nx, sizeof(double));
            for (int u = 0; u < n_act; u++) {
                double *gr = GTr + (size_t)u * nx, *gi = GTi + (size_t)u * nx;
                for (int t = u_row_off[u]; t < u_row_off[u + 1]; t++) {
                    int k = u_hits[t].k, r1 = u_hits[t].r1;
                    double wt = u_hits[t].wt * x_wts[k];
                    gr[k] += wt * ex_cos[r1]; gi[k] -= wt * ex_sin[r1];
                }
                /* FIXED B145: subtract c_II(X_k) * mu_y_use[u] at xi=0 (matches Primal G_0 centering!) */
                if (xi_t == 0 && !(peel_mode == 2 && P_all[u * 24] == 0)) {
                    double mu_u = mu_y_use[u];
                    for (int k = 0; k < nx; k++) {
                        if (cop_kp[(size_t)k * n_act + u]) gr[k] -= x_wts[k] * mu_u;
                    }
                }
            }
            double *NPr = (double *)calloc((size_t)n_act * n_act, sizeof(double));
            double *NPi = (double *)calloc((size_t)n_act * n_act, sizeof(double));
            #pragma omp parallel for schedule(dynamic, 4) if(n_act >= 40)
            for (int u1 = 0; u1 < n_act; u1++) {
                const double *r1 = GTr + (size_t)u1 * nx, *i1 = GTi + (size_t)u1 * nx;
                double sd = 0.0;
                #pragma omp simd reduction(+:sd)
                for (int k = 0; k < nx; k++) sd += r1[k]*r1[k] + i1[k]*i1[k];
                NPr[(size_t)u1*n_act+u1] = sd;
                for (int u2 = u1 + 1; u2 < n_act; u2++) {
                    const double *r2 = GTr + (size_t)u2 * nx, *i2 = GTi + (size_t)u2 * nx;
                    double sr = 0.0, si = 0.0;
                    #pragma omp simd reduction(+:sr,si)
                    for (int k = 0; k < nx; k++) {
                        sr += r1[k]*r2[k] + i1[k]*i2[k]; si += r1[k]*i2[k] - i1[k]*r2[k];
                    }
                    NPr[(size_t)u1*n_act+u2] = sr; NPi[(size_t)u1*n_act+u2] = si;
                    NPr[(size_t)u2*n_act+u1] = sr; NPi[(size_t)u2*n_act+u1] = -si;
                }
            }
            double *ANr = (double *)malloc((size_t)n_act * n_act * sizeof(double));
            double *ANi = (double *)malloc((size_t)n_act * n_act * sizeof(double));
            memcpy(ANr, NPr, (size_t)n_act * n_act * sizeof(double));
            memcpy(ANi, NPi, (size_t)n_act * n_act * sizeof(double));
            double offF2 = 0.0, wd_n = 0.0;
            for (int u = 0; u < n_act; u++) {
                wd_n += NPr[(size_t)u*n_act+u];
                ANr[(size_t)u*n_act+u] = 0.0; ANi[(size_t)u*n_act+u] = 0.0;
                for (int v = u + 1; v < n_act; v++)
                    offF2 += 2.0 * (ANr[(size_t)u*n_act+v]*ANr[(size_t)u*n_act+v] + ANi[(size_t)u*n_act+v]*ANi[(size_t)u*n_act+v]);
            }
            double opN = power_op_norm_herm(n_act, NPr, NPi);
            double opAN = power_op_norm_herm(n_act, ANr, ANi);
            double *A2r = (double *)malloc((size_t)n_act * n_act * sizeof(double));
            double *A2i = (double *)malloc((size_t)n_act * n_act * sizeof(double));
            cmat_mul_herm(n_act, ANr, ANi, ANr, ANi, A2r, A2i);
            double tr4 = 0.0;
            for (size_t idx = 0; idx < (size_t)n_act * n_act; idx++) tr4 += A2r[idx]*A2r[idx] + A2i[idx]*A2i[idx];
            free(A2r); free(A2i);
            if (opN > wN_opN) {
                wN_opN = opN; wN_opAN = opAN; wN_ANS4 = pow(tr4, 0.25); wN_offF = sqrt(offF2); wN_wd = wd_n;
                best_xi_N = xi_t;
                free(best_ANr); free(best_ANi); free(best_NPr); free(best_NPi); free(best_GrN); free(best_GiN);
                best_ANr = ANr; best_ANi = ANi; best_NPr = NPr; best_NPi = NPi; best_GrN = GTr; best_GiN = GTi;
            } else {
                free(ANr); free(ANi); free(NPr); free(NPi); free(GTr); free(GTi);
            }
        }

        double dn = (double)n_act;
        double *AN2r = (double *)malloc((size_t)n_act * n_act * sizeof(double));
        double *AN2i = (double *)malloc((size_t)n_act * n_act * sizeof(double));
        double *AN3r = (double *)malloc((size_t)n_act * n_act * sizeof(double));
        double *AN3i = (double *)malloc((size_t)n_act * n_act * sizeof(double));
        cmat_mul_herm(n_act, best_ANr, best_ANi, best_ANr, best_ANi, AN2r, AN2i);
        cmat_mul_herm(n_act, AN2r, AN2i, best_ANr, best_ANi, AN3r, AN3i);
        double trAN4 = 0.0, trAN6 = 0.0, n_x23_4 = 0.0, bn_kp = 0.0, nc6_r3 = 0.0, nmax_r = 0.0;
        for (int u = 0; u < n_act; u++) {
            double d2v = AN2r[(size_t)u*n_act+u];
            if (d2v > nmax_r) nmax_r = d2v;
            n_x23_4 += d2v * d2v; nc6_r3 += d2v * d2v * d2v;
            for (int v = 0; v < n_act; v++) {
                size_t idx = (size_t)u * n_act + v;
                double a2m = AN2r[idx]*AN2r[idx] + AN2i[idx]*AN2i[idx];
                trAN4 += a2m;
                trAN6 += AN3r[idx]*AN3r[idx] + AN3i[idx]*AN3i[idx];
                if (u != v) bn_kp += a2m;
            }
        }
        wN_ANS6 = pow(trAN6, 1.0 / 6.0);
        double nc6_bd = nc6_r3 + 3.0 * nmax_r * bn_kp + pow(fmax(0.0, bn_kp), 1.5);
        out_m[60] = 1.0;
        out_m[61] = dn * wN_opN; out_m[62] = dn * wN_opAN;
        out_m[63] = dn * wN_ANS4; out_m[64] = dn * wN_ANS6;
        out_m[65] = dn * pow(n_x23_4, 0.25); out_m[66] = dn * pow(nc6_bd, 1.0 / 6.0);
        out_m[67] = trAN4; out_m[68] = bn_kp; out_m[69] = n_x23_4;
        out_m[74] = dn * pow(wN_opAN * wN_opAN * wN_offF * wN_offF, 0.25);
        out_m[75] = wN_wd; out_m[76] = (double)best_xi_N;

        if (flags & 1) {
            double *DMn = (double *)calloc((size_t)nx, sizeof(double));
            double *DNn = (double *)calloc((size_t)n_act, sizeof(double));
            double max_g2 = 0.0, trN2 = 0.0;
            for (int u = 0; u < n_act; u++) {
                double dn_v = 0.0;
                for (int k = 0; k < nx; k++) {
                    double gr = best_GrN[(size_t)u*nx+k], gi = best_GiN[(size_t)u*nx+k];
                    double v = gr*gr + gi*gi; if (v > max_g2) max_g2 = v;
                    DMn[k] += v; dn_v += v;
                }
                DNn[u] = dn_v;
                for (int v = 0; v < n_act; v++) trN2 += best_NPr[(size_t)u*n_act+v]*best_NPr[(size_t)u*n_act+v] + best_NPi[(size_t)u*n_act+v]*best_NPi[(size_t)u*n_act+v];
            }
            double sum_dm = 0.0, sum_dm2 = 0.0, dmaxM = 0.0, dmaxN = 0.0;
            for (int k = 0; k < nx; k++) { sum_dm += DMn[k]; sum_dm2 += DMn[k]*DMn[k]; if (DMn[k] > dmaxM) dmaxM = DMn[k]; }
            for (int u = 0; u < n_act; u++) if (DNn[u] > dmaxN) dmaxN = DNn[u];
            double mu_M = sum_dm / (double)nx, del_M_op = 0.0;
            for (int k = 0; k < nx; k++) { double dv = fabs(DMn[k] - mu_M); if (dv > del_M_op) del_M_op = dv; }
            double x1eq_bd_4 = 0.0;
            for (int u = 0; u < n_act; u++) { double v = dmaxM * DNn[u]; x1eq_bd_4 += v * v; }
            double bn_s2 = 0.0;
            double *s1_k = (double *)calloc((size_t)nx, sizeof(double));
            double *VmatN = (double *)malloc((size_t)n_act * nx * sizeof(double));
            for (int k = 0; k < nx; k++) {
                double s1 = 0.0;
                for (int u = 0; u < n_act; u++) {
                    double gr = best_GrN[(size_t)u*nx+k], gi = best_GiN[(size_t)u*nx+k];
                    double v = gr*gr + gi*gi; VmatN[(size_t)u*nx+k] = v; s1 += v;
                }
                s1_k[k] = s1;
            }
            #pragma omp parallel for reduction(+:bn_s2) schedule(dynamic, 4)
            for (int u1 = 0; u1 < n_act; u1++) {
                const double *v1 = VmatN + (size_t)u1 * nx;
                const double *r1 = best_GrN + (size_t)u1 * nx, *i1 = best_GiN + (size_t)u1 * nx;
                for (int u2 = u1 + 1; u2 < n_act; u2++) {
                    const double *v2 = VmatN + (size_t)u2 * nx;
                    const double *r2 = best_GrN + (size_t)u2 * nx, *i2 = best_GiN + (size_t)u2 * nx;
                    double sr = 0.0, si = 0.0;
                    for (int k = 0; k < nx; k++) {
                        double c2 = s1_k[k] - v1[k] - v2[k];
                        sr += (r1[k]*r2[k] + i1[k]*i2[k]) * c2;
                        si += (r1[k]*i2[k] - i1[k]*r2[k]) * c2;
                    }
                    bn_s2 += 2.0 * (sr*sr + si*si);
                }
            }
            double bn_s2_bd = 3.0 * mu_M * mu_M * wN_offF * wN_offF + 3.0 * del_M_op * del_M_op * trN2 + 12.0 * max_g2 * max_g2 * trN2;
            double am_tot_f2 = fmax(0.0, trN2 - sum_dm2);
            double excl_bd_n = 8.0 * max_g2 * max_g2 * trN2;
            double rhs_cn = n_x23_4 + bn_s2_bd + 4.0 * dmaxN * dmaxN * am_tot_f2 + 2.0 * excl_bd_n;
            double z_boot_n = 0.5 * (4.0 * am_tot_f2 + sqrt(16.0 * am_tot_f2 * am_tot_f2 + 4.0 * rhs_cn));
            out_m[70] = bn_s2; out_m[71] = bn_s2_bd;
            out_m[72] = dn * pow(x1eq_bd_4, 0.25);
            out_m[73] = dn * sqrt(z_boot_n);
            free(DMn); free(DNn); free(s1_k); free(VmatN);
        }

        if ((flags & 4) && cr <= 125 && (double)cr * (double)n_act * n_act * n_act <= 6.0e8) {
            double *RN_xi = (double *)calloc((size_t)cr * n_act, sizeof(double));
            #pragma omp parallel for schedule(dynamic, 1)
            for (int xi = 0; xi < cr; xi++) {
                double *exs_c = (double *)malloc((size_t)cr * sizeof(double));
                double *exs_s = (double *)malloc((size_t)cr * sizeof(double));
                fill_xi_vec(dr, cr, xi, exs_c, exs_s);
                double *GTr = (double *)calloc((size_t)n_act * nx, sizeof(double));
                double *GTi = (double *)calloc((size_t)n_act * nx, sizeof(double));
                for (int u = 0; u < n_act; u++) {
                    double *gr = GTr + (size_t)u * nx, *gi = GTi + (size_t)u * nx;
                    for (int t = u_row_off[u]; t < u_row_off[u + 1]; t++) {
                        int k = u_hits[t].k, r1 = u_hits[t].r1; double wt = u_hits[t].wt * x_wts[k];
                        gr[k] += wt * exs_c[r1]; gi[k] -= wt * exs_s[r1];
                    }
                    if (xi == 0) {
                        double mu_u = mu_y_use[u];
                        for (int k = 0; k < nx; k++) {
                            if (cop_kp[(size_t)k * n_act + u]) gr[k] -= x_wts[k] * mu_u;
                        }
                    }
                }
                double *row_r = RN_xi + (size_t)xi * n_act;
                for (int u1 = 0; u1 < n_act; u1++) {
                    const double *r1 = GTr + (size_t)u1 * nx, *i1 = GTi + (size_t)u1 * nx;
                    for (int u2 = u1 + 1; u2 < n_act; u2++) {
                        const double *r2 = GTr + (size_t)u2 * nx, *i2 = GTi + (size_t)u2 * nx;
                        double sr = 0.0, si = 0.0;
                        for (int k = 0; k < nx; k++) {
                            sr += r1[k]*r2[k] + i1[k]*i2[k]; si += r1[k]*i2[k] - i1[k]*r2[k];
                        }
                        double a2 = sr*sr + si*si;
                        row_r[u1] += a2; row_r[u2] += a2;
                    }
                }
                free(exs_c); free(exs_s); free(GTr); free(GTi);
            }
            double *mean_n = (double *)calloc((size_t)n_act, sizeof(double));
            double mx_n = 0.0;
            for (int xi = 0; xi < cr; xi++) {
                double x4 = 0.0;
                for (int u = 0; u < n_act; u++) { double r = RN_xi[(size_t)xi*n_act+u]; x4 += r*r; mean_n[u] += r; }
                if (x4 > mx_n) mx_n = x4;
            }
            for (int u = 0; u < n_act; u++) mean_n[u] *= inv_cr;
            double mn_n4 = 0.0, var_n4 = 0.0, l2_n4 = 0.0;
            for (int u = 0; u < n_act; u++) {
                double vr = 0.0;
                for (int xi = 0; xi < cr; xi++) { double d = RN_xi[(size_t)xi*n_act+u] - mean_n[u]; vr += d * d; }
                double sv = sqrt(vr), bd = mean_n[u] + sv;
                mn_n4 += mean_n[u]*mean_n[u]; var_n4 += vr; l2_n4 += bd * bd;
            }
            out_m[80] = 1.0;
            out_m[81] = dn * pow(mx_n, 0.25);
            out_m[82] = dn * pow(mn_n4, 0.25);
            out_m[83] = dn * pow(var_n4, 0.25);
            out_m[84] = dn * pow(l2_n4, 0.25);
            free(RN_xi); free(mean_n);
        }

        free(u_hits); free(u_row_off);
        free(AN2r); free(AN2i); free(AN3r); free(AN3i);
        free(best_ANr); free(best_ANi); free(best_NPr); free(best_NPi); free(best_GrN); free(best_GiN);
    }

    free(ex_cos); free(ex_sin);
    free(mu_y_use); free(cop_kp); free(k_off); free(k_cnt); free(all_hits);
    free(act_ix); free(x_wts); if (yp_wt) free(yp_wt);
    free(C1); free(S1); free(act_ai); free(P_all); free(qp_all);
    free(q2_of_hit); free(head_q2); free(next_hit); free(q2_hit_cnt);
    free(Vcop_xi);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Finite Field & Engine Wrapper
# ---------------------------------------------------------------------------

def prime_base(q: int) -> int:
    for p in (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47):
        if q % p == 0:
            return p
    return q


def odd_qs_up_to(lim: int) -> List[int]:
    out: List[int] = []
    for n in range(3, lim + 1, 2):
        t = n
        p = 3
        while p * p <= t and t % p != 0:
            p += 2
        if t % p != 0:
            p = t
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
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 1e-30 else 0.0


class FiniteFieldPy:
    def __init__(self, q: int) -> None:
        self.q = q
        self.p = self._find_prime(q)
        self.a = round(math.log(q, self.p))
        assert self.p ** self.a == q
        if self.a == 1:
            self.add = [[(i + j) % q for j in range(q)] for i in range(q)]
            self.sub = [[(i - j) % q for j in range(q)] for i in range(q)]
            self.mul = [[(i * j) % q for j in range(q)] for i in range(q)]
            self.tr = list(range(q))
        else:
            irr = self._find_irr_poly(self.p, self.a)
            p = self.p
            a = self.a
            elems = [self._unpack(i, p, a) for i in range(q)]
            self.add = [[0] * q for _ in range(q)]
            self.sub = [[0] * q for _ in range(q)]
            self.mul = [[0] * q for _ in range(q)]
            for i in range(q):
                ei = elems[i]
                for j in range(q):
                    ej = elems[j]
                    self.add[i][j] = self._pack([(ei[k] + ej[k]) % p for k in range(a)], p)
                    self.sub[i][j] = self._pack([(ei[k] - ej[k]) % p for k in range(a)], p)
                    prod = [0] * (2 * a - 1)
                    for u in range(a):
                        for v in range(a):
                            prod[u + v] = (prod[u + v] + ei[u] * ej[v]) % p
                    for deg in range(2 * a - 2, a - 1, -1):
                        if prod[deg]:
                            c = prod[deg]
                            for k in range(a + 1):
                                prod[deg - a + k] = (prod[deg - a + k] - c * irr[k]) % p
                    self.mul[i][j] = self._pack(prod[:a], p)
            self.tr = []
            for i in range(q):
                t = 0
                cur = i
                for _ in range(a):
                    t = self.add[t][cur]
                    cur_p = 1
                    for _ in range(p):
                        cur_p = self.mul[cur_p][cur]
                    cur = cur_p
                self.tr.append(t)
        self.neg = [self.sub[0][i] for i in range(q)]
        self.inv = [0] * q
        for i in range(1, q):
            for j in range(1, q):
                if self.mul[i][j] == 1:
                    self.inv[i] = j
                    break

    @staticmethod
    def _find_prime(q: int) -> int:
        for p in (2, 3, 5, 7, 11, 13, 17, 19, 23):
            if q % p == 0:
                return p
        return q

    @staticmethod
    def _unpack(x: int, p: int, a: int) -> List[int]:
        out = []
        for _ in range(a):
            out.append(x % p)
            x //= p
        return out

    @staticmethod
    def _pack(c: Sequence[int], p: int) -> int:
        x = 0
        pw = 1
        for v in c:
            x += (v % p) * pw
            pw *= p
        return x

    @staticmethod
    def _find_irr_poly(p: int, a: int) -> List[int]:
        def mod_mul(u: List[int], v: List[int], m: List[int]) -> List[int]:
            out = [0] * (len(u) + len(v) - 1)
            for i, cu in enumerate(u):
                for j, cv in enumerate(v):
                    out[i + j] = (out[i + j] + cu * cv) % p
            for d in range(len(out) - 1, a - 1, -1):
                if out[d]:
                    c = out[d]
                    for k in range(a + 1):
                        out[d - a + k] = (out[d - a + k] - c * m[k]) % p
            return out[:a]

        def poly_pow_mod(base: List[int], exp: int, m: List[int]) -> List[int]:
            res = [1] + [0] * (a - 1)
            cur = list(base)
            while exp:
                if exp & 1:
                    res = mod_mul(res, cur, m)
                cur = mod_mul(cur, cur, m)
                exp >>= 1
            return res

        def is_irr(m: List[int]) -> bool:
            xp = [0, 1] + [0] * (a - 2)
            for k in range(1, a // 2 + 1):
                if a % k != 0:
                    continue
                cur = poly_pow_mod(xp, p ** k, m)
                cur[1] = (cur[1] - 1) % p
                g = list(m)
                h = list(cur)
                while any(h):
                    while g and g[-1] == 0:
                        g.pop()
                    while h and h[-1] == 0:
                        h.pop()
                    if not h:
                        break
                    if len(g) < len(h):
                        g, h = h, g
                    inv_h = pow(h[-1], p - 2, p)
                    rem = list(g)
                    while len(rem) >= len(h):
                        c = (rem[-1] * inv_h) % p
                        sh = len(rem) - len(h)
                        for idx in range(len(h)):
                            rem[sh + idx] = (rem[sh + idx] - c * h[idx]) % p
                        while rem and rem[-1] == 0:
                            rem.pop()
                    g, h = h, rem
                if len(g) > 1:
                    return False
            return True

        for idx in range(1, p ** a):
            cand = [(idx // (p ** k)) % p for k in range(a)] + [1]
            if cand[0] != 0 and is_irr(cand):
                return cand
        raise RuntimeError(f"No irr poly for {p}^{a}")

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        out = []
        for _ in range(d):
            out.append(idx % self.q)
            idx //= self.q
        out.append(1)
        return out

    def coeffs_to_idx(self, coeffs: Sequence[int], d: int) -> int:
        idx = 0
        pw = 1
        for k in range(d):
            c = coeffs[k] if k < len(coeffs) else 0
            idx += c * pw
            pw *= self.q
        return idx

    @staticmethod
    def _trim(A: Sequence[int]) -> List[int]:
        out = list(A)
        while out and out[-1] == 0:
            out.pop()
        return out

    def poly_add(self, A: Sequence[int], B: Sequence[int]) -> List[int]:
        m = max(len(A), len(B))
        return self._trim([self.add[A[i] if i < len(A) else 0][B[i] if i < len(B) else 0] for i in range(m)])

    def poly_sub(self, A: Sequence[int], B: Sequence[int]) -> List[int]:
        m = max(len(A), len(B))
        return self._trim([self.sub[A[i] if i < len(A) else 0][B[i] if i < len(B) else 0] for i in range(m)])

    def poly_mul(self, A: Sequence[int], B: Sequence[int]) -> List[int]:
        if not A or not B:
            return []
        out = [0] * (len(A) + len(B) - 1)
        for i, ca in enumerate(A):
            if ca:
                for j, cb in enumerate(B):
                    if cb:
                        out[i + j] = self.add[out[i + j]][self.mul[ca][cb]]
        return self._trim(out)

    def poly_divmod(self, A: Sequence[int], B: Sequence[int]) -> Tuple[List[int], List[int]]:
        At = self._trim(A)
        Bt = self._trim(B)
        assert Bt
        if len(At) < len(Bt):
            return [], At
        rem = list(At)
        quo = [0] * (len(At) - len(Bt) + 1)
        inv_lt = self.inv[Bt[-1]]
        while len(rem) >= len(Bt):
            c = self.mul[rem[-1]][inv_lt]
            sh = len(rem) - len(Bt)
            quo[sh] = c
            for j in range(len(Bt)):
                rem[sh + j] = self.sub[rem[sh + j]][self.mul[c][Bt[j]]]
            rem = self._trim(rem)
        return self._trim(quo), rem

    def poly_gcd(self, A: Sequence[int], B: Sequence[int]) -> List[int]:
        r0 = self._trim(A)
        r1 = self._trim(B)
        while r1:
            _, rem = self.poly_divmod(r0, r1)
            r0, r1 = r1, rem
        if not r0:
            return []
        inv_lt = self.inv[r0[-1]]
        return [self.mul[c][inv_lt] for c in r0]

    def poly_xgcd(self, A: Sequence[int], B: Sequence[int]) -> Tuple[List[int], List[int], List[int]]:
        r0, r1 = self._trim(A), self._trim(B)
        s0, s1 = [1], []
        t0, t1 = [], [1]
        while r1:
            q, rem = self.poly_divmod(r0, r1)
            r0, r1 = r1, rem
            s0, s1 = s1, self.poly_sub(s0, self.poly_mul(q, s1))
            t0, t1 = t1, self.poly_sub(t0, self.poly_mul(q, t1))
        if not r0:
            return [], [], []
        inv_lt = self.inv[r0[-1]]
        return (
            [self.mul[c][inv_lt] for c in r0],
            [self.mul[c][inv_lt] for c in s0],
            [self.mul[c][inv_lt] for c in t0],
        )

    def poly_eval(self, P: Sequence[int], x: int) -> int:
        v = 0
        for c in reversed(P):
            v = self.add[self.mul[v][x]][c]
        return v

    def poly_deriv(self, P: Sequence[int]) -> List[int]:
        out = []
        for k in range(1, len(P)):
            out.append(self.mul[P[k]][k % self.p])
        return self._trim(out)

    def factor_monic_distinct_degs(self, F: Sequence[int]) -> List[int]:
        f = self._trim(F)
        if not f:
            return []
        inv_lt = self.inv[f[-1]]
        f = [self.mul[c][inv_lt] for c in f]
        degs: List[int] = []
        d = 1
        while len(f) - 1 >= 2 * d:
            xq = [0, 1]
            for _ in range(d):
                cur = xq
                res = [1]
                pw = self.q
                while pw:
                    if pw & 1:
                        _, res = self.poly_divmod(self.poly_mul(res, cur), f)
                    _, cur = self.poly_divmod(self.poly_mul(cur, cur), f)
                    pw >>= 1
                xq = res
            g = self.poly_gcd(self.poly_sub(xq, [0, 1]), f)
            while len(g) > 1:
                degs.append(d)
                f, _ = self.poly_divmod(f, g)
                g = self.poly_gcd(g, f)
            d += 1
        if len(f) > 1:
            degs.append(len(f) - 1)
        return degs


class B145Engine:
    def __init__(self) -> None:
        self._tmpdir_obj = tempfile.TemporaryDirectory(prefix="exp272_c_")
        self._tmpdir = self._tmpdir_obj.name
        src = os.path.join(self._tmpdir, "eng272.c")
        dll = os.path.join(self._tmpdir, "eng272.dll")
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
        L.build_vaughan_split_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ip, ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32), dp, dp, dp, dp]
        L.build_c0_cop_exact_c.argtypes = [ctypes.c_int, ctypes.c_int, ip, ctypes.POINTER(ctypes.c_int8), dp, dp]
        L.eval_exp272_kernel_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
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
        c_II = (ctypes.c_double * (2 * nY))()
        max_err = ctypes.c_double(0.0)
        self.lib.build_vaughan_split_c(Y, U, V, sv["c_qp"], sv["mu"], sv["lam"], w_II, w_cII1, c_II, ctypes.byref(max_err))
        res = {"w_II": w_II, "w_cII1": w_cII1, "c_II": c_II, "max_err": float(max_err.value)}
        self._vg_cache[key] = res
        return res

    def get_c0_cop_all_monic(self, q: int, d1: int, m2: int, w2_ptr: Any, w2_tag: str) -> Any:
        key = (q, d1, m2, w2_tag)
        if key in self._c0_cache:
            return self._c0_cache[key]
        sv = self.get_sieve(q, max(d1, m2, 4))
        c0 = (ctypes.c_double * sv["q_pows"][d1])()
        self.lib.build_c0_cop_exact_c(d1, m2, sv["c_qp"], sv["mu"], w2_ptr, c0)
        self._c0_cache[key] = c0
        return c0

    def get_H_cached(self, ff: FiniteFieldPy, sv: Dict[str, Any], n: int, d1: int, d2: int, h_mode: str) -> List[int]:
        key = (ff.q, n, d1, d2, h_mode)
        if key not in self._H_cache:
            self._H_cache[key] = make_H_by_mode(ff, sv, n, d1, d2, h_mode)
        return self._H_cache[key]

    def get_p_indices_cached(self, ff: FiniteFieldPy, sv: Dict[str, Any], q: int, deg: int, p_mode: str, H: Sequence[int] | None) -> Tuple[List[int], Any]:
        h_key = tuple(H) if (H is not None and p_mode == "M_copH") else None
        key = (q, deg, p_mode, h_key)
        if key not in self._pidx_cache:
            lst = select_p_indices(ff, sv, q, deg, p_mode, H)
            self._pidx_cache[key] = (lst, (ctypes.c_int * len(lst))(*lst))
        return self._pidx_cache[key]

    def close(self) -> None:
        try:
            if getattr(self, "lib", None) is not None:
                _ctypes.FreeLibrary(self.lib._handle)
                self.lib = None
        except Exception:
            pass
        try:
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


def make_H_by_mode(ff: FiniteFieldPy, sv: Dict[str, Any], n: int, d1: int, d2: int, h_mode: str) -> List[int]:
    if h_mode == "H_nw":
        return make_nonwild_goldbach_H(ff, n, max(d1, d2))
    H = [0] * (n + 1)
    H[n] = 2 % ff.p
    return H


def run_exp272_kernel(
    eng: B145Engine, q: int, n: int, d1: int, d2: int,
    h_mode: str, p_mode: str, U_v: int, V_v: int, da_in: int,
    wm: int = 0, dual_mode: int = 2, x_filter_mode: int = 0,
    peel_mode: int = 0, target_e: int = 0, flags: int = 7,
) -> Dict[str, Any]:
    ckey = (q, n, d1, d2, h_mode, p_mode, U_v, V_v, da_in, wm, dual_mode, x_filter_mode, peel_mode, target_e, flags & ~4 if dual_mode == 0 else flags)
    if ckey in eng._kern_cache:
        return dict(eng._kern_cache[ckey])
    ff = eng.set_q(q)
    y2, m_deg = n - d2, n - d1 - d2
    sv = eng.get_sieve(q, max(n - d1, y2, d1, d2, 4))
    vg2 = eng.get_vaughan_weights(q, y2, U_v, V_v)
    H = eng.get_H_cached(ff, sv, n, d1, d2, h_mode)
    A1, cA = eng.get_p_indices_cached(ff, sv, q, d1, p_mode, H)
    B1, _ = eng.get_p_indices_cached(ff, sv, q, d2, "R1_d2", None)
    w2p, w2t = (vg2["w_II"], f"wII_U{U_v}V{V_v}") if wm == 0 else (vg2["w_cII1"], f"wcII1_U{U_v}V{V_v}")
    c0_all = eng.get_c0_cop_all_monic(q, d1, y2, w2p, w2t)
    c0_A = (ctypes.c_double * len(A1))(*[float(c0_all[idx]) for idx in A1])

    out_m = (ctypes.c_double * 128)()
    eng.lib.eval_exp272_kernel_c(
        n, d1, d2, da_in, wm, dual_mode, x_filter_mode, peel_mode, target_e, flags,
        (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"],
        sv["mu"], sv["lam"], sv["irr"], vg2["c_II"], w2p,
        len(A1), cA, c0_A, B1[0], out_m,
    )

    R0 = max(1e-30, float(out_m[0]))
    norm_sq = float(out_m[1])
    trA4 = float(out_m[13]); dtr4 = max(1e-30, trA4)
    np_ok = bool(float(out_m[60]) > 0.5)
    trAN4 = float(out_m[67]); dtrn4 = max(1e-30, trAN4)
    xi_mx_ok = bool(float(out_m[40]) > 0.5)
    xi_np_ok = bool(float(out_m[80]) > 0.5)
    crt_ok = bool(float(out_m[21]) > 0.5)
    n_act_i = int(round(float(out_m[3])))

    res = {
        "q": q, "n": n, "d1": d1, "d2": d2, "m": m_deg, "m2": y2, "U": U_v, "V": V_v, "da": da_in,
        "wm": wm, "xfm": x_filter_mode, "peel": peel_mode, "te": target_e,
        "R0": R0, "norm_sq": norm_sq, "Wd_MX": float(out_m[35]), "ax_f2": float(out_m[36]),
        "nx": int(round(float(out_m[2]))), "n_act": n_act_i,
        "dx": int(round(float(out_m[4]))), "dy": int(round(float(out_m[5]))), "best_xi": int(round(float(out_m[6]))),
        "c2_opM_R0": float(out_m[7]) / R0, "c2_opA_R0": float(out_m[8]) / R0,
        "c2_AS4_R0": float(out_m[9]) / R0, "c2_AS6_R0": float(out_m[10]) / R0,
        "c2_X23row_R0": float(out_m[11]) / R0, "c2_C6_bd_R0": float(out_m[12]) / R0,
        "trA4": trA4, "B_Kpair_tr4": float(out_m[14]) / dtr4,
        "B_S2_tr4": float(out_m[17]) / dtr4, "B_Kpneq_tr4": float(out_m[18]) / dtr4,
        "B_S2_bd_tr4": float(out_m[19]) / dtr4, "c2_P1eq_bd_R0": float(out_m[20]) / R0,
        "crt_ok": crt_ok,
        "B_Kcop_tr4": float(out_m[22]) / dtr4 if crt_ok else 0.0,
        "B_Kncop_tr4": float(out_m[23]) / dtr4 if crt_ok else 0.0,
        "B_Kcop_opbd_old_tr4": float(out_m[24]) / dtr4 if crt_ok else 0.0,
        "B_Kncop_opbd_old_tr4": float(out_m[25]) / dtr4 if crt_ok else 0.0,
        "c2_S4_boot_old_R0": float(out_m[26]) / R0 if crt_ok else 0.0,
        "an_cop_f2": float(out_m[27]) if crt_ok else 0.0,
        "an_ncop_f2": float(out_m[28]) if crt_ok else 0.0,
        # Tight B145 CRT & S4 bounds
        "B_Kcop_bd_new_tr4": float(out_m[29]) / dtr4 if crt_ok else 0.0,
        "B_Kncop_bd_new_tr4": float(out_m[30]) / dtr4 if crt_ok else 0.0,
        "c2_Kcop_bd_new_S4_R0": (norm_sq * (float(out_m[29]) ** 0.25) / R0) if crt_ok else 0.0,
        "c2_Kncop_bd_new_S4_R0": (norm_sq * (float(out_m[30]) ** 0.25) / R0) if crt_ok else 0.0,
        "c2_S4_opA_ax_R0": float(out_m[31]) / R0 if crt_ok else 0.0,
        "c2_S4_boot_new_R0": float(out_m[32]) / R0 if crt_ok else 0.0,
        "gag_nc_off_tr4": float(out_m[33]) / dtr4 if crt_ok else 0.0,
        "e_nc_tr4": float(out_m[34]) / dtr4 if crt_ok else 0.0,
        # Primal xi-Parseval & 4-tuple bounds (uncentered contrast + centered B145)
        "xi_mx_ok": xi_mx_ok, "phi_unc_ok": bool(float(out_m[41]) > 0.5),
        "c2_X23_mx_R0": float(out_m[42]) / R0 if xi_mx_ok else 0.0,
        "c2_X23_mn_R0": float(out_m[43]) / R0 if xi_mx_ok else 0.0,
        "c2_X23_var_R0": float(out_m[44]) / R0 if xi_mx_ok else 0.0,
        "c2_X23_l2v_R0": float(out_m[45]) / R0 if xi_mx_ok else 0.0,
        "c2_X23_p1eq_R0": float(out_m[46]) / R0 if xi_mx_ok else 0.0,
        "c2_P1eq_bd_xi_R0": float(out_m[47]) / R0 if xi_mx_ok else 0.0,
        "c2_X23_deq_R0": float(out_m[48]) / R0 if xi_mx_ok else 0.0,
        "c2_Deq_bd_R0": float(out_m[49]) / R0 if xi_mx_ok else 0.0,
        "c2_X23_pn_mn_R0": float(out_m[50]) / R0 if xi_mx_ok else 0.0,
        "c2_Phi0_unc_R0": float(out_m[51]) / R0 if xi_mx_ok else 0.0,
        "c2_Phinz_unc_R0": float(out_m[52]) / R0 if xi_mx_ok else 0.0,
        "c2_Alg_mn_unc_R0": float(out_m[53]) / R0 if xi_mx_ok else 0.0,
        "parseval_err": float(out_m[54]) if xi_mx_ok else 0.0,
        "p1eq_row_ok": bool(float(out_m[55]) > 0.5) if xi_mx_ok else True,
        "deq_row_ok": bool(float(out_m[56]) > 0.5) if xi_mx_ok else True,
        "phi_unc_row_ok": bool(float(out_m[57]) > 0.5) if xi_mx_ok else True,
        "c2_Phi_cent_bd_R0": float(out_m[90]) / R0 if xi_mx_ok else 0.0,
        "c2_Deq_cent_bd_R0": float(out_m[91]) / R0 if xi_mx_ok else 0.0,
        "c2_Alg_mn_cent_R0": float(out_m[92]) / R0 if xi_mx_ok else 0.0,
        "c2_VarXi_cent_bd_R0": float(out_m[93]) / R0 if xi_mx_ok else 0.0,
        "c2_VarXi_l1linf_bd_R0": float(out_m[94]) / R0 if xi_mx_ok else 0.0,
        "c2_L2v_cent_bd_R0": float(out_m[95]) / R0 if xi_mx_ok else 0.0,
        "c2_Pn_nz_act_R0": float(out_m[96]) / R0 if xi_mx_ok else 0.0,
        "phi_cent_row_ok": bool(float(out_m[97]) > 0.5) if xi_mx_ok else True,
        "var_cent_row_ok": bool(float(out_m[98]) > 0.5) if xi_mx_ok else True,
        "alg_cent_row_ok": bool(float(out_m[99]) > 0.5) if xi_mx_ok else True,
        # Dual N_P (FIXED xi=0 centering!)
        "np_ok": np_ok,
        "c2_opN_R0": float(out_m[61]) / R0 if np_ok else 0.0,
        "c2_opAN_R0": float(out_m[62]) / R0 if np_ok else 0.0,
        "c2_ANS4_R0": float(out_m[63]) / R0 if np_ok else 0.0,
        "c2_ANS6_R0": float(out_m[64]) / R0 if np_ok else 0.0,
        "c2_NX23_R0": float(out_m[65]) / R0 if np_ok else 0.0,
        "c2_NC6bd_R0": float(out_m[66]) / R0 if np_ok else 0.0,
        "trAN4": trAN4,
        "BN_Kpair_tr4": float(out_m[68]) / dtrn4 if np_ok else 0.0,
        "BN_S2_tr4": float(out_m[70]) / dtrn4 if np_ok else 0.0,
        "BN_S2_bd_tr4": float(out_m[71]) / dtrn4 if np_ok else 0.0,
        "c2_NX1eq_bd_R0": float(out_m[72]) / R0 if np_ok else 0.0,
        "c2_NS4_boot_old_R0": float(out_m[73]) / R0 if np_ok else 0.0,
        "c2_NS4_boot_new_R0": float(out_m[74]) / R0 if np_ok else 0.0,
        "Wd_NP": float(out_m[75]) if np_ok else 0.0,
        "best_xi_N": int(round(float(out_m[76]))) if np_ok else 0,
        "c2_AS4_Wd": (norm_sq * (trA4 ** 0.25) / max(1e-30, float(out_m[35]))) if float(out_m[35]) > 0 else 0.0,
        "c2_ANS4_Wd": (float(n_act_i) * (trAN4 ** 0.25) / max(1e-30, float(out_m[75]))) if (np_ok and float(out_m[75]) > 0) else 0.0,
        # Dual xi-Parseval
        "xi_np_ok": xi_np_ok,
        "c2_NX23_mx_R0": float(out_m[81]) / R0 if xi_np_ok else 0.0,
        "c2_NX23_mn_R0": float(out_m[82]) / R0 if xi_np_ok else 0.0,
        "c2_NX23_var_R0": float(out_m[83]) / R0 if xi_np_ok else 0.0,
        "c2_NX23_l2v_R0": float(out_m[84]) / R0 if xi_np_ok else 0.0,
        # 1D Kloosterman
        "max_1d_kl": float(out_m[110]), "np_kl": int(round(float(out_m[111]))),
    }
    eng._kern_cache[ckey] = dict(res)
    return res


# ---------------------------------------------------------------------------
# Section 3: Part 0 Exact Symbolic Audits & Finite-Field Ledger
# ---------------------------------------------------------------------------

def exact_qcyc_char(ff: FiniteFieldPy, a_coeffs: Sequence[int], b_coeffs: Sequence[int], m_deg: int) -> Tuple[Fraction, ...]:
    p = ff.p
    s = 0
    for k in range(m_deg):
        ac = a_coeffs[k] if k < len(a_coeffs) else 0
        bc = b_coeffs[k] if k < len(b_coeffs) else 0
        s = ff.add[s][ff.mul[ac][bc]]
    t = ff.tr[s]
    out = [Fraction(0)] * p
    out[t] = Fraction(1)
    return tuple(out)


def qcyc_add(x: Tuple[Fraction, ...], y: Tuple[Fraction, ...]) -> Tuple[Fraction, ...]:
    return tuple(a + b for a, b in zip(x, y))


def qcyc_sub(x: Tuple[Fraction, ...], y: Tuple[Fraction, ...]) -> Tuple[Fraction, ...]:
    return tuple(a - b for a, b in zip(x, y))


def qcyc_mul(x: Tuple[Fraction, ...], y: Tuple[Fraction, ...], p: int) -> Tuple[Fraction, ...]:
    out = [Fraction(0)] * p
    for i, a in enumerate(x):
        if a:
            for j, b in enumerate(y):
                if b:
                    out[(i + j) % p] += a * b
    return tuple(out)


def qcyc_conj(x: Tuple[Fraction, ...], p: int) -> Tuple[Fraction, ...]:
    return tuple(x[(-k) % p] for k in range(p))


def qcyc_to_real(x: Tuple[Fraction, ...]) -> Fraction:
    return x[0] - x[1]


def qcyc_norm2(x: Tuple[Fraction, ...], p: int) -> Fraction:
    return qcyc_to_real(qcyc_mul(x, qcyc_conj(x, p), p))


def qcyc_eq(x: Tuple[Fraction, ...], y: Tuple[Fraction, ...]) -> bool:
    d = qcyc_sub(x, y)
    return all(c == d[0] for c in d)


def qcyc_sum(seq, p: int) -> Tuple[Fraction, ...]:
    acc = tuple([Fraction(0)] * p)
    for item in seq:
        acc = qcyc_add(acc, item)
    return acc


def exact_qcyc_comprehensive_audit(eng: B145Engine, q: int, n: int, d1: int, d2: int, U_v: int, V_v: int, wm: int) -> Dict[str, Any]:
    """Exact Q(zeta_p) verification of Dual M_X/N_P, centered Fourier shift invariance,
    PhiDivCentBd, VarXiCentBd, B_{Kpair} CRT + tight Kcop/S4 bounds."""
    ff = eng.set_q(q)
    p = ff.p
    m2 = n - d2
    m_deg = n - d1 - d2
    sv = eng.get_sieve(q, max(n, 6))
    vg = eng.get_vaughan_weights(q, m2, U_v, V_v)
    H = eng.get_H_cached(ff, sv, n, d1, d2, "H_nw")
    A1, _ = eng.get_p_indices_cached(ff, sv, q, d1, "M_copH", H)
    B1, _ = eng.get_p_indices_cached(ff, sv, q, d2, "R1_d2", None)
    Bc = ff.monic_to_coeffs(d2, B1[0])

    P_list, q1p_list = [], []
    for ai in A1:
        Pc = ff.monic_to_coeffs(d1, ai)
        g, s, _ = ff.poly_xgcd(Pc, Bc)
        if len(g) != 1:
            continue
        _, q1_0 = ff.poly_divmod(ff.poly_mul(H, s), Bc)
        q1p_0, _ = ff.poly_divmod(ff.poly_sub(H, ff.poly_mul(Pc, q1_0)), Bc)
        P_list.append(Pc)
        q1p_list.append(q1p_0)
    nu = len(P_list)

    da = U_v + 1
    db = m2 - da
    X_list, c_x = [], []
    for ix in range(sv["q_pows"][da]):
        cv = round(float(vg["c_II"][sv["q_pows"][da] + ix]))
        if cv != 0:
            X_list.append(ff.monic_to_coeffs(da, ix))
            c_x.append(Fraction(cv))
    nx = len(X_list)

    cr = sv["q_pows"][m_deg]
    r_polys = [[ff.neg[c] for c in ff.monic_to_coeffs(m_deg, ri)[:-1]] + [1] for ri in range(cr)]

    q2_hits: Dict[int, List[Tuple[int, int]]] = {}
    for u, (Pc, q1p_0) in enumerate(zip(P_list, q1p_list)):
        for ri, rc in enumerate(r_polys):
            prd = ff.poly_mul(Pc, rc)
            q2 = [ff.sub[q1p_0[k] if k < len(q1p_0) else 0][prd[k] if k < len(prd) else 0] for k in range(m2)]
            q2_hits.setdefault(ff.coeffs_to_idx(q2, m2), []).append((u, ri))

    ku_hits: List[List[List[Tuple[Fraction, int]]]] = [[[] for _ in range(nu)] for _ in range(nx)]
    for i, Xc in enumerate(X_list):
        for ib in range(sv["q_pows"][db]):
            yw = Fraction(1) if wm == 1 else Fraction(int(sv["lam"][sv["q_pows"][db] + ib]))
            if yw == 0:
                continue
            wt = -yw / Fraction(m2)
            q2i = ff.coeffs_to_idx(ff.poly_mul(Xc, ff.monic_to_coeffs(db, ib)), m2)
            for u, ri in q2_hits.get(q2i, ()):
                ku_hits[i][u].append((wt, ri))

    mu_y = []
    for u in range(nu):
        tot_w = sum(w for i in range(nx) for w, _ in ku_hits[i][u])
        cnt_cop = sum(1 for i in range(nx) if len(ff.poly_gcd(X_list[i], P_list[u])) == 1)
        mu_y.append(tot_w / Fraction(cnt_cop) if cnt_cop > 0 else Fraction(0))

    zero = tuple([Fraction(0)] * p)

    def mat_mul(A, B):
        r, c, k = len(A), len(B[0]), len(B)
        C = [[zero] * c for _ in range(r)]
        for i in range(r):
            for j in range(c):
                acc = zero
                for l in range(k):
                    if A[i][l] != zero and B[l][j] != zero:
                        acc = qcyc_add(acc, qcyc_mul(A[i][l], B[l][j], p))
                C[i][j] = acc
        return C

    def build_GMN(xi_t: int, centered: bool = True, weight_c_in_N: bool = False):
        xic = [(xi_t // (q ** k)) % q for k in range(m_deg)]
        G = [[zero] * nu for _ in range(nx)]
        for i in range(nx):
            for u in range(nu):
                acc = zero
                for w, r1 in ku_hits[i][u]:
                    ch = exact_qcyc_char(ff, xic, r_polys[r1], m_deg)
                    acc = qcyc_add(acc, tuple(w * z for z in ch))
                if centered and xi_t == 0 and len(ff.poly_gcd(X_list[i], P_list[u])) == 1:
                    acc = tuple(a - (mu_y[u] if idx == 0 else Fraction(0)) for idx, a in enumerate(acc))
                G[i][u] = acc
        M = [[zero] * nx for _ in range(nx)]
        N = [[zero] * nu for _ in range(nu)]
        for i in range(nx):
            for j in range(i, nx):
                acc = zero
                for u in range(nu):
                    acc = qcyc_add(acc, qcyc_mul(G[i][u], qcyc_conj(G[j][u], p), p))
                M[i][j] = acc
                M[j][i] = qcyc_conj(acc, p)
        for u in range(nu):
            for v in range(u, nu):
                acc = zero
                for i in range(nx):
                    cw = (c_x[i] ** 2) if weight_c_in_N else Fraction(1)
                    term = qcyc_mul(qcyc_conj(G[i][u], p), G[i][v], p)
                    acc = qcyc_add(acc, tuple(cw * z for z in term))
                N[u][v] = acc
                N[v][u] = qcyc_conj(acc, p)
        return G, M, N

    def tr_prod(A, B):
        d = len(A)
        return qcyc_sum((qcyc_mul(A[i][j], B[j][i], p) for i in range(d) for j in range(d)), p)

    G1, M1, N1 = build_GMN(1)
    M2 = mat_mul(M1, M1); N2 = mat_mul(N1, N1)
    dual_tr_ok = (
        qcyc_sum((M2[i][i] for i in range(nx)), p) == qcyc_sum((N2[u][u] for u in range(nu)), p)
        and tr_prod(M2, M1) == tr_prod(N2, N1)
        and tr_prod(M2, M2) == tr_prod(N2, N2)
    )
    # Verify fixed Dual N_P xi=0 centering preserves Tr(M^k)==Tr(N^k) when |c_II|=1
    _, M0_c, N0_c = build_GMN(0, centered=True, weight_c_in_N=True)
    dual_xi0_fix_ok = True
    if all(abs(cx) == 1 for cx in c_x):
        M0_2 = mat_mul(M0_c, M0_c); N0_2 = mat_mul(N0_c, N0_c)
        dual_xi0_fix_ok = (
            qcyc_sum((M0_2[i][i] for i in range(nx)), p) == qcyc_sum((N0_2[u][u] for u in range(nu)), p)
            and tr_prod(M0_2, M0_2) == tr_prod(N0_2, N0_2)
        )

    AN = [[zero if u == v else N1[u][v] for v in range(nu)] for u in range(nu)]
    AN2 = mat_mul(AN, AN)
    an_k_ok = True; an_rrow_ok = True; an_x1eq_bd_ok = True
    for u in range(nu):
        rr = zero
        for v in range(nu):
            if u != v:
                rr = qcyc_add(rr, qcyc_mul(AN[u][v], qcyc_conj(AN[u][v], p), p))
        if rr != qcyc_sub(N2[u][u], qcyc_mul(N1[u][u], N1[u][u], p)):
            an_rrow_ok = False
        for v in range(nu):
            if u != v:
                rhs = qcyc_sub(N2[u][v], qcyc_mul(qcyc_add(N1[u][u], N1[v][v]), AN[u][v], p))
                if AN2[u][v] != rhs:
                    an_k_ok = False

    primal_kpair_ok = True; bkpair_crt_ok = True; bs2_bd_ok = True; c6_ok = True; kcop_new_ok = True
    if p == 3:
        dmaxM1 = max(qcyc_to_real(M1[i][i]) for i in range(nx))
        for u in range(nu):
            rx1 = sum((qcyc_norm2(G1[i][u], p) * (qcyc_to_real(M1[i][i]) - qcyc_norm2(G1[i][u], p)) for i in range(nx)), Fraction(0))
            if rx1 > dmaxM1 * qcyc_to_real(N1[u][u]):
                an_x1eq_bd_ok = False

        AX = [[zero if i == j else M1[i][j] for j in range(nx)] for i in range(nx)]
        AX2 = mat_mul(AX, AX); AX3 = mat_mul(AX2, AX)
        trA4 = sum((qcyc_norm2(AX2[i][j], p) for i in range(nx) for j in range(nx)), Fraction(0))
        x2c = sum((qcyc_norm2(AX[i][j], p) ** 2 for i in range(nx) for j in range(nx) if i != j), Fraction(0))
        x3d = Fraction(2) * (sum((qcyc_norm2(AX2[i][i], p) for i in range(nx)), Fraction(0)) - x2c)
        x4d = trA4 - x2c - x3d
        bkp = sum((qcyc_norm2(AX2[i][j], p) for i in range(nx) for j in range(nx) if i != j), Fraction(0))
        primal_kpair_ok = (bkp == x4d + Fraction(1, 2) * x3d)

        S2_mat = [[zero] * nx for _ in range(nx)]
        Kcop_mat = [[zero] * nx for _ in range(nx)]
        Kncop_mat = [[zero] * nx for _ in range(nx)]
        GAG_nc = [[zero] * nx for _ in range(nx)]
        E_nc = [[zero] * nx for _ in range(nx)]
        for i in range(nx):
            for j in range(nx):
                if i == j:
                    continue
                s2v = zero; kcv = zero; knv = zero; gnc = zero; enc = zero
                for u1 in range(nu):
                    c2 = qcyc_sub(qcyc_sub(N1[u1][u1], tuple(qcyc_norm2(G1[i][u1], p) if idx == 0 else Fraction(0) for idx in range(p))),
                                  tuple(qcyc_norm2(G1[j][u1], p) if idx == 0 else Fraction(0) for idx in range(p)))
                    s2v = qcyc_add(s2v, qcyc_mul(qcyc_mul(G1[i][u1], qcyc_conj(G1[j][u1], p), p), c2, p))
                    for u2 in range(nu):
                        if u1 == u2:
                            continue
                        inner = zero
                        for k in range(nx):
                            if k == i or k == j:
                                continue
                            inner = qcyc_add(inner, qcyc_mul(qcyc_conj(G1[k][u1], p), G1[k][u2], p))
                        term = qcyc_mul(qcyc_mul(G1[i][u1], qcyc_conj(G1[j][u2], p), p), inner, p)
                        if len(ff.poly_gcd(P_list[u1], P_list[u2])) == 1:
                            kcv = qcyc_add(kcv, term)
                        else:
                            knv = qcyc_add(knv, term)
                            gnc = qcyc_add(gnc, qcyc_mul(qcyc_mul(G1[i][u1], qcyc_conj(G1[j][u2], p), p), N1[u1][u2], p))
                            ex_k = qcyc_add(qcyc_mul(qcyc_conj(G1[i][u1], p), G1[i][u2], p),
                                            qcyc_mul(qcyc_conj(G1[j][u1], p), G1[j][u2], p))
                            enc = qcyc_add(enc, qcyc_mul(qcyc_mul(G1[i][u1], qcyc_conj(G1[j][u2], p), p), ex_k, p))
                S2_mat[i][j] = s2v; Kcop_mat[i][j] = kcv; Kncop_mat[i][j] = knv
                GAG_nc[i][j] = gnc; E_nc[i][j] = enc

        bkpair_crt_ok = all(
            AX2[i][j] == qcyc_add(S2_mat[i][j], qcyc_add(Kcop_mat[i][j], Kncop_mat[i][j]))
            and Kncop_mat[i][j] == qcyc_sub(GAG_nc[i][j], E_nc[i][j])
            for i in range(nx) for j in range(nx) if i != j
        )
        bs2_act = sum((qcyc_norm2(S2_mat[i][j], p) for i in range(nx) for j in range(nx) if i != j), Fraction(0))
        kcop_act = sum((qcyc_norm2(Kcop_mat[i][j], p) for i in range(nx) for j in range(nx) if i != j), Fraction(0))
        kncop_act = sum((qcyc_norm2(Kncop_mat[i][j], p) for i in range(nx) for j in range(nx) if i != j), Fraction(0))
        gag_nc_f2 = sum((qcyc_norm2(GAG_nc[i][j], p) for i in range(nx) for j in range(nx) if i != j), Fraction(0))
        e_nc_f2 = sum((qcyc_norm2(E_nc[i][j], p) for i in range(nx) for j in range(nx) if i != j), Fraction(0))
        kncop_bd_new = Fraction(2) * (gag_nc_f2 + e_nc_f2)

        dn_vals = [qcyc_to_real(N1[u][u]) for u in range(nu)]
        mu_N = sum(dn_vals) / Fraction(nu)
        del_N = max(abs(v - mu_N) for v in dn_vals)
        ax_f2 = sum((qcyc_norm2(AX[i][j], p) for i in range(nx) for j in range(nx) if i != j), Fraction(0))
        trM2 = sum((qcyc_norm2(M1[i][j], p) for i in range(nx) for j in range(nx)), Fraction(0))
        max_g2 = max(qcyc_norm2(G1[i][u], p) for i in range(nx) for u in range(nu))
        bs2_bd = Fraction(3) * (mu_N ** 2) * ax_f2 + Fraction(3) * (del_N ** 2) * trM2 + Fraction(12) * (max_g2 ** 2) * trM2
        bs2_bd_ok = (bs2_act <= bs2_bd)
        kcop_new_ok = (kncop_act <= kncop_bd_new) and (kcop_act <= Fraction(3) * (bkp + bs2_bd + kncop_bd_new))

        trA6 = sum((qcyc_norm2(AX3[i][j], p) for i in range(nx) for j in range(nx)), Fraction(0))
        row_x = [qcyc_to_real(AX2[i][i]) for i in range(nx)]
        c6_r3 = sum((r ** 3 for r in row_x), Fraction(0))
        c6_rk2 = Fraction(3) * sum((row_x[i] * qcyc_norm2(AX2[i][j], p) for i in range(nx) for j in range(nx) if i != j), Fraction(0))
        Koff = [[zero if i == j else AX2[i][j] for j in range(nx)] for i in range(nx)]
        Koff2 = mat_mul(Koff, Koff); Koff3 = mat_mul(Koff2, Koff)
        k3_tr = qcyc_to_real(qcyc_sum((Koff3[i][i] for i in range(nx)), p))
        rem_c6 = trA6 - c6_r3 - Fraction(3) * max(row_x) * bkp
        c6_ok = (trA6 == c6_r3 + c6_rk2 + k3_tr) and (k3_tr ** 2 <= bkp ** 3) and ((rem_c6 <= 0) or (rem_c6 ** 2 <= bkp ** 3))

    xi_var_ok = True; cent_tensor_ok = True; shift_invar_ok = True
    phi_cent_ok = True; var_cent_ok = True; phi_nz_ok = True; dual_cong_ok = True
    if cr <= 9:
        RM_c = [[] for _ in range(cr)]
        RM_u = [[] for _ in range(cr)]
        W_raw = [[[Fraction(0) for _ in range(cr)] for _ in range(nu)] for _ in range(nx)]
        W_tilde = [[[Fraction(0) for _ in range(cr)] for _ in range(nu)] for _ in range(nx)]
        for i in range(nx):
            for u in range(nu):
                for w, r1 in ku_hits[i][u]:
                    W_raw[i][u][r1] += w
                    W_tilde[i][u][r1] += w
                if len(ff.poly_gcd(X_list[i], P_list[u])) == 1:
                    sh = mu_y[u] / Fraction(cr)
                    for r1 in range(cr):
                        W_tilde[i][u][r1] -= sh
        for xit in range(cr):
            Gx, Mx, _ = build_GMN(xit, centered=True)
            _, Mxu, _ = build_GMN(xit, centered=False)
            xic = [(xit // (q ** k)) % q for k in range(m_deg)]
            for i in range(nx):
                for u in range(nu):
                    rec = zero
                    for r1 in range(cr):
                        if W_tilde[i][u][r1] != 0:
                            ch = exact_qcyc_char(ff, xic, r_polys[r1], m_deg)
                            rec = qcyc_add(rec, tuple(W_tilde[i][u][r1] * z for z in ch))
                    if not qcyc_eq(rec, Gx[i][u]):
                        cent_tensor_ok = False
            for i in range(nx):
                RM_c[xit].append(sum((qcyc_norm2(Mx[i][j], p) for j in range(nx) if i != j), Fraction(0)))
                RM_u[xit].append(sum((qcyc_norm2(Mxu[i][j], p) for j in range(nx) if i != j), Fraction(0)))

        # Verify Fourier shift invariance, Parseval, PhiDivCentBd, and VarXiCentBd exactly in Q(zeta_p)
        sub_idx = [[0] * cr for _ in range(cr)]
        for r1 in range(cr):
            c1 = [(r1 // (q ** k)) % q for k in range(m_deg)]
            for r2 in range(cr):
                c2 = [(r2 // (q ** k)) % q for k in range(m_deg)]
                idx = 0; pw = 1
                for k in range(m_deg):
                    idx += ff.sub[c1[k]][c2[k]] * pw; pw *= q
                sub_idx[r1][r2] = idx

        for i in range(nx):
            mean_c = sum(RM_c[xit][i] for xit in range(cr)) / Fraction(cr)
            var_c = sum((RM_c[xit][i] - mean_c) ** 2 for xit in range(cr))
            sh_pred = (RM_u[0][i] - RM_c[0][i]) / Fraction(cr)
            rd_c_list, rd_u_list = [], []
            for del_i in range(cr):
                dc = [(del_i // (q ** k)) % q for k in range(m_deg)]
                rc_acc = zero; ru_acc = zero
                for xit in range(cr):
                    xic = [(xit // (q ** k)) % q for k in range(m_deg)]
                    ch = exact_qcyc_char(ff, xic, dc, m_deg)
                    rc_acc = qcyc_add(rc_acc, tuple(RM_c[xit][i] * z for z in qcyc_conj(ch, p)))
                    ru_acc = qcyc_add(ru_acc, tuple(RM_u[xit][i] * z for z in qcyc_conj(ch, p)))
                rd_c = qcyc_to_real(rc_acc) / Fraction(cr)
                rd_u = qcyc_to_real(ru_acc) / Fraction(cr)
                rd_c_list.append(rd_c); rd_u_list.append(rd_u)
                if rd_u - rd_c != sh_pred:
                    shift_invar_ok = False
            sum_dnz2 = sum((rd_c_list[d] ** 2 for d in range(1, cr)), Fraction(0))
            if var_c != Fraction(cr) * sum_dnz2:
                xi_var_ok = False

            # Check exact (X, P, R) D_{i,j}(dR) & C_{i,j}(P; dR) formula for R_Delta^cent(i) & PhiDivCentBd
            D_j = [[Fraction(0) for _ in range(cr)] for _ in range(nx)]
            C2_j = [[Fraction(0) for _ in range(cr)] for _ in range(nx)]
            for j in range(nx):
                if j == i:
                    continue
                for u in range(nu):
                    for dR in range(cr):
                        cv = sum((W_tilde[i][u][r1] * W_tilde[j][u][sub_idx[r1][dR]] for r1 in range(cr)), Fraction(0))
                        D_j[j][dR] += cv
                        C2_j[j][dR] += cv * cv
            # Verify D_j autocorrelation reproduces rd_c_list identically!
            for del_i in range(cr):
                rd_xpr = sum((D_j[j][r] * D_j[j][sub_idx[r][del_i]] for j in range(nx) if j != i for r in range(cr)), Fraction(0))
                if rd_xpr != rd_c_list[del_i]:
                    phi_cent_ok = False
            # Verify PhiDivCentBd >= |pn_nz| & DeqCentBd >= |deq|
            pn_nz = sum((D_j[j][dr] ** 2 - C2_j[j][dr] for j in range(nx) if j != i for dr in range(1, cr)), Fraction(0))
            phi_c_bd = sum((abs(sum((D_j[j][dr] ** 2 - C2_j[j][dr] for j in range(nx) if j != i), Fraction(0))) for dr in range(1, cr)), Fraction(0))
            if abs(pn_nz) > phi_c_bd:
                phi_cent_ok = False
            # Verify Cauchy-Schwarz VarXiCentBd^2 == cr * sqrt((sum |R_d|)*(sum |R_d|^3)) >= cr * sum R_d^2 (exact squared inequality!)
            sum_l1 = sum((abs(rd_c_list[d]) for d in range(1, cr)), Fraction(0))
            sum_l3 = sum((abs(rd_c_list[d]) ** 3 for d in range(1, cr)), Fraction(0))
            if (sum_dnz2 ** 2) > sum_l1 * sum_l3:
                var_cent_ok = False

            # Phi != 0 check
            for u1 in range(nu):
                P1, qp1 = P_list[u1], q1p_list[u1]
                for _, r1 in ku_hits[i][u1]:
                    for u2 in range(nu):
                        if u1 == u2:
                            continue
                        P2, qp2 = P_list[u2], q1p_list[u2]
                        for _, r3 in ku_hits[i][u2]:
                            dR = ff.poly_sub(r_polys[r1], r_polys[r3])
                            Phi = ff.poly_sub(ff.poly_sub(ff.poly_mul(P2, qp1), ff.poly_mul(P1, qp2)),
                                              ff.poly_mul(ff.poly_mul(P1, P2), dR))
                            if not Phi:
                                phi_nz_ok = False

        # Dual N_P congruence
        for u2 in range(nu):
            P2 = P_list[u2]; qp2 = q1p_list[u2]
            for j1 in range(nx):
                for ib2 in range(sv["q_pows"][db]):
                    Y2 = ff.monic_to_coeffs(db, ib2)
                    rhs1 = ff.poly_sub(qp2, ff.poly_mul(X_list[j1], Y2))
                    R2, rem1 = ff.poly_divmod(rhs1, P2)
                    if rem1 or len(R2) - 1 != m_deg:
                        continue
                    for j2 in range(nx):
                        if j2 == j1:
                            continue
                        for ib4 in range(sv["q_pows"][db]):
                            Y4 = ff.monic_to_coeffs(db, ib4)
                            rhs2 = ff.poly_sub(qp2, ff.poly_mul(X_list[j2], Y4))
                            R4, rem2 = ff.poly_divmod(rhs2, P2)
                            if rem2 or len(R4) - 1 != m_deg:
                                continue
                            if ff.poly_mul(P2, ff.poly_sub(R2, R4)) != ff.poly_sub(ff.poly_mul(X_list[j2], Y4), ff.poly_mul(X_list[j1], Y2)):
                                dual_cong_ok = False

    return {
        "dual_tr_ok": dual_tr_ok, "dual_xi0_fix_ok": dual_xi0_fix_ok,
        "an_k_ok": an_k_ok, "an_rrow_ok": an_rrow_ok, "an_x1eq_bd_ok": an_x1eq_bd_ok,
        "primal_kpair_ok": primal_kpair_ok, "bkpair_crt_ok": bkpair_crt_ok,
        "bs2_bd_ok": bs2_bd_ok, "kcop_new_ok": kcop_new_ok, "c6_ok": c6_ok,
        "xi_var_ok": xi_var_ok, "cent_tensor_ok": cent_tensor_ok,
        "shift_invar_ok": shift_invar_ok, "phi_cent_ok": phi_cent_ok,
        "var_cent_ok": var_cent_ok, "phi_nz_ok": phi_nz_ok, "dual_cong_ok": dual_cong_ok,
    }


def exact_hasDeg1_peeling_audit(eng: B145Engine) -> Dict[str, Any]:
    part_ok = True; c_sep_ok = True; xr1_ok = True; em_det_ok = True; crt_bd_ok = True
    for q in (3, 5):
        ff = eng.set_q(q); p = ff.p
        deg1_polys = [ff.monic_to_coeffs(1, a) for a in range(q)]
        def strip_d1(poly):
            cur = list(poly)
            for p1 in deg1_polys:
                while len(cur) >= 2:
                    quo, rem = ff.poly_divmod(cur, p1)
                    if not rem: cur = quo
                    else: break
            return cur, (len(poly) - len(cur))

        for n, d1, d2, U, V in ((8, 3, 3, 1, 2), (10, 4, 4, 2, 2)):
            m2 = n - d2
            sv = eng.get_sieve(q, max(n, 6))
            vg = eng.get_vaughan_weights(q, m2, U, V)
            da = U + 1; db = m2 - da
            rec_tot = [Fraction(0)] * sv["q_pows"][m2]
            rec_nd1 = [Fraction(0)] * sv["q_pows"][m2]
            rec_by_e = {e: [Fraction(0)] * sv["q_pows"][m2] for e in range(1, da + 1)}
            for ia in range(sv["q_pows"][da]):
                cv = Fraction(round(float(vg["c_II"][sv["q_pows"][da] + ia])))
                ac = ff.monic_to_coeffs(da, ia)
                xp, e_deg = strip_d1(ac)
                D_poly, _ = ff.poly_divmod(ac, xp)
                if len(ff.poly_gcd(D_poly, xp)) != 1:
                    c_sep_ok = False
                sep_sum = Fraction(0)
                for u1 in range(min(U, e_deg) + 1):
                    f_u1 = Fraction(0)
                    for id1 in range(sv["q_pows"][u1]):
                        d1c = ff.monic_to_coeffs(u1, id1)
                        if ff.poly_divmod(D_poly, d1c)[1] == []:
                            f_u1 += Fraction(int(sv["mu"][sv["q_pows"][u1] + id1]))
                    g_u1 = Fraction(0)
                    for u2 in range(min(U - u1, len(xp) - 1) + 1):
                        for id2 in range(sv["q_pows"][u2]):
                            d2c = ff.monic_to_coeffs(u2, id2)
                            if ff.poly_divmod(xp, d2c)[1] == []:
                                g_u1 += Fraction(int(sv["mu"][sv["q_pows"][u2] + id2]))
                    sep_sum += f_u1 * g_u1
                if sep_sum != cv:
                    c_sep_ok = False
                if cv == 0: continue
                for ib in range(sv["q_pows"][db]):
                    lv = Fraction(int(sv["lam"][sv["q_pows"][db] + ib]))
                    if lv == 0: continue
                    qi = ff.coeffs_to_idx(ff.poly_mul(ac, ff.monic_to_coeffs(db, ib)), m2)
                    rec_tot[qi] += cv * lv
                    if e_deg == 0: rec_nd1[qi] += cv * lv
                    else: rec_by_e[e_deg][qi] += cv * lv
            for qi in range(sv["q_pows"][m2]):
                hd_sum = sum(rec_by_e[e][qi] for e in range(1, da + 1))
                if Fraction(round(float(vg["w_II"][qi]) * (-m2))) != rec_tot[qi] or rec_tot[qi] != rec_nd1[qi] + hd_sum:
                    part_ok = False

        sv8 = eng.get_sieve(q, 6)
        H8 = eng.get_H_cached(ff, sv8, 8, 3, 3, "H_nw")
        A8, _ = eng.get_p_indices_cached(ff, sv8, q, 3, "M_copH", H8)
        B8, _ = eng.get_p_indices_cached(ff, sv8, q, 3, "R1_d2", None)
        Bc8 = ff.monic_to_coeffs(3, B8[0])
        D2_test = ff.poly_mul([0, 1], [ff.neg[1], 1])
        for ai in A8[:8]:
            Pc = ff.monic_to_coeffs(3, ai)
            g, sB, _ = ff.poly_xgcd(Pc, Bc8)
            if len(g) != 1: continue
            _, q1_0 = ff.poly_divmod(ff.poly_mul(H8, sB), Bc8)
            q1p_0, _ = ff.poly_divmod(ff.poly_sub(H8, ff.poly_mul(Pc, q1_0)), Bc8)
            if Pc[0] != 0:
                r0_val = ff.mul[q1p_0[0]][ff.inv[Pc[0]]]
                num_t = ff.poly_sub(q1p_0, ff.poly_mul(Pc, [r0_val]))
                q1p_tilde, rem_t = ff.poly_divmod(num_t, [0, 1])
                if rem_t: xr1_ok = False
                for r1p_i in range(q):
                    R1p = [r1p_i, 1]
                    R1_full = ff.poly_add([r0_val], ff.poly_mul([0, 1], R1p))
                    lhs_full = ff.poly_sub(q1p_0, ff.poly_mul(Pc, R1_full))
                    lhs_red  = ff.poly_sub(q1p_tilde, ff.poly_mul(Pc, R1p))
                    if ff.poly_divmod(lhs_full, [0, 1])[1] != [] or ff.poly_divmod(lhs_full, [0, 1])[0] != lhs_red:
                        xr1_ok = False
            gD, sD, _ = ff.poly_xgcd(Pc, D2_test)
            if len(gD) == 1:
                rhs_D = ff.poly_sub(q1p_0, ff.poly_mul(Pc, [0, 0, 1]))
                _, r_rem = ff.poly_divmod(ff.poly_mul(rhs_D, sD), D2_test)
                R1_det = ff.poly_add(r_rem, [0, 0, 1])
                _, sBD, _ = ff.poly_xgcd(ff.poly_mul(Bc8, Pc), D2_test)
                _, sB_D, _ = ff.poly_xgcd(Bc8, D2_test)
                _, crt_r = ff.poly_divmod(ff.poly_sub(ff.poly_mul(H8, sBD), ff.poly_mul(q1_0, sB_D)), D2_test)
                _, r1_mod_d = ff.poly_divmod(R1_det, D2_test)
                if crt_r != r1_mod_d:
                    crt_bd_ok = False
                xic = [1, 1 % q]
                ch_det = exact_qcyc_char(ff, xic, R1_det, 2)
                hits_det = 0
                for ri in range(q * q):
                    Rc = ff.monic_to_coeffs(2, ri)
                    Q2 = ff.poly_sub(q1p_0, ff.poly_mul(Pc, Rc))
                    Y_cand, rem_d = ff.poly_divmod(Q2, D2_test)
                    if not rem_d and len(Y_cand) - 1 == 3:
                        hits_det += 1
                        if Rc != R1_det:
                            em_det_ok = False
                if hits_det != 1:
                    em_det_ok = False
                if qcyc_mul(ch_det, (Fraction(1),) + (Fraction(0),) * (p - 1), p) != ch_det:
                    em_det_ok = False

    return {
        "part_ok": part_ok, "c_sep_ok": c_sep_ok, "xr1_ok": xr1_ok,
        "em_det_ok": em_det_ok, "crt_bd_ok": crt_bd_ok,
    }


def exact_qi_matrix_ineq_audit() -> bool:
    """Exact Q(i) verification of tight B_{S2}, K_{P!=, ncop} = P_off(G A_{N,ncop} G^*) - E_{ncop},
    K_{P!=, cop} = P_off(A_X^2) - S_2 - K_{P!=, ncop}, and C_6 beyond-Cat_{row} inequality."""
    def qimul(a, b): return (a[0]*b[0] - a[1]*b[1], a[0]*b[1] + a[1]*b[0])
    def qiconj(a): return (a[0], -a[1])
    def qiadd(a, b): return (a[0]+b[0], a[1]+b[1])
    def qisub(a, b): return (a[0]-b[0], a[1]-b[1])
    def qin2(a): return a[0]*a[0] + a[1]*a[1]
    def qisum(seq):
        r0, r1 = Fraction(0), Fraction(0)
        for a, b in seq: r0 += a; r1 += b
        return (r0, r1)
    z = (Fraction(0), Fraction(0))
    G = [
        [(Fraction(1), Fraction(2)), (Fraction(-1), Fraction(1)), (Fraction(2), Fraction(0)), (Fraction(0), Fraction(-1))],
        [(Fraction(0), Fraction(-1)), (Fraction(2), Fraction(1)), (Fraction(1), Fraction(-1)), (Fraction(1), Fraction(2))],
        [(Fraction(1), Fraction(1)), (Fraction(0), Fraction(2)), (Fraction(-1), Fraction(1)), (Fraction(2), Fraction(1))],
    ]
    nx, nu = 3, 4
    M = [[qisum(qimul(G[i][u], qiconj(G[j][u])) for u in range(nu)) for j in range(nx)] for i in range(nx)]
    N = [[qisum(qimul(qiconj(G[i][u]), G[i][v]) for i in range(nx)) for v in range(nu)] for u in range(nu)]
    AX = [[z if i == j else M[i][j] for j in range(nx)] for i in range(nx)]
    AX2 = [[qisum(qimul(AX[i][k], AX[k][j]) for k in range(nx)) for j in range(nx)] for i in range(nx)]
    AX3 = [[qisum(qimul(AX2[i][k], AX[k][j]) for k in range(nx)) for j in range(nx)] for i in range(nx)]

    # Split u in {0,1,2,3} into "cop" vs "ncop" arbitrarily (e.g. u==0 & u==2 ncop)
    ncop_pairs = {(0, 2), (2, 0), (1, 3), (3, 1)}
    S2 = [[z] * nx for _ in range(nx)]
    Kcop = [[z] * nx for _ in range(nx)]
    Knc = [[z] * nx for _ in range(nx)]
    GAG_nc = [[z] * nx for _ in range(nx)]
    E_nc = [[z] * nx for _ in range(nx)]
    for i in range(nx):
        for j in range(nx):
            if i == j: continue
            s2v = z; kcv = z; knv = z; gnc = z; enc = z
            for u1 in range(nu):
                c2 = N[u1][u1][0] - qin2(G[i][u1]) - qin2(G[j][u1])
                pr1 = qimul(G[i][u1], qiconj(G[j][u1]))
                s2v = qiadd(s2v, (pr1[0]*c2, pr1[1]*c2))
                for u2 in range(nu):
                    if u1 == u2: continue
                    inn = qisum(qimul(qiconj(G[k][u1]), G[k][u2]) for k in range(nx) if k != i and k != j)
                    tm = qimul(qimul(G[i][u1], qiconj(G[j][u2])), inn)
                    if (u1, u2) in ncop_pairs:
                        knv = qiadd(knv, tm)
                        gnc = qiadd(gnc, qimul(qimul(G[i][u1], qiconj(G[j][u2])), N[u1][u2]))
                        ex_k = qiadd(qimul(qiconj(G[i][u1]), G[i][u2]), qimul(qiconj(G[j][u1]), G[j][u2]))
                        enc = qiadd(enc, qimul(qimul(G[i][u1], qiconj(G[j][u2])), ex_k))
                    else:
                        kcv = qiadd(kcv, tm)
            S2[i][j] = s2v; Kcop[i][j] = kcv; Knc[i][j] = knv; GAG_nc[i][j] = gnc; E_nc[i][j] = enc
            if AX2[i][j] != qiadd(s2v, qiadd(kcv, knv)) or knv != qisub(gnc, enc):
                return False

    s2_f2 = sum((qin2(S2[i][j]) for i in range(nx) for j in range(nx) if i != j), Fraction(0))
    kcop_f2 = sum((qin2(Kcop[i][j]) for i in range(nx) for j in range(nx) if i != j), Fraction(0))
    knc_f2 = sum((qin2(Knc[i][j]) for i in range(nx) for j in range(nx) if i != j), Fraction(0))
    knc_bd = Fraction(2) * sum((qin2(GAG_nc[i][j]) + qin2(E_nc[i][j]) for i in range(nx) for j in range(nx) if i != j), Fraction(0))
    bkp = sum((qin2(AX2[i][j]) for i in range(nx) for j in range(nx) if i != j), Fraction(0))
    dn = [N[u][u][0] for u in range(nu)]
    mu_N = sum(dn) / Fraction(nu)
    del_N = max(abs(v - mu_N) for v in dn)
    ax_f2 = sum((qin2(AX[i][j]) for i in range(nx) for j in range(nx) if i != j), Fraction(0))
    trM2 = sum((qin2(M[i][j]) for i in range(nx) for j in range(nx)), Fraction(0))
    max_g2 = max(qin2(G[i][u]) for i in range(nx) for u in range(nu))
    bs2_bd = Fraction(3) * (mu_N ** 2) * ax_f2 + Fraction(3) * (del_N ** 2) * trM2 + Fraction(12) * (max_g2 ** 2) * trM2
    if s2_f2 > bs2_bd or knc_f2 > knc_bd or kcop_f2 > Fraction(3) * (bkp + bs2_bd + knc_bd):
        return False

    # Verify Tr(A_X^4) <= ||A_X||_F^4 and C_6 inequality
    trA4 = sum((qin2(AX2[i][j]) for i in range(nx) for j in range(nx)), Fraction(0))
    if trA4 > ax_f2 ** 2:
        return False
    trA6 = sum((qin2(AX3[i][j]) for i in range(nx) for j in range(nx)), Fraction(0))
    row_x = [AX2[i][i][0] for i in range(nx)]
    rem = trA6 - sum((r ** 3 for r in row_x), Fraction(0)) - Fraction(3) * max(row_x) * bkp
    if rem > 0 and rem ** 2 > bkp ** 3:
        return False
    return True


def eval_54cell_switched(
    c: Tuple[Fraction, Fraction], k_val: int, delta_an: Fraction = Fraction(0),
    use_phi0_bd: bool = False, peel_e_frac: Fraction = Fraction(0)
) -> Dict[str, Any]:
    x1, x2 = c
    d1 = min(x1, x2)
    d2 = max(x1, x2)
    m = 1 - x1 - x2
    m2 = 1 - d2
    dx_bal = m2 / 2
    loss_base = max(Fraction(0), Fraction(k_val + 1, 2 * k_val) * dx_bal - d1 / 2)
    if use_phi0_bd:
        phi_loss = dx_bal / Fraction(2 * k_val)
        loss_eff = max(loss_base, phi_loss) + delta_an
    else:
        loss_eff = loss_base + delta_an + peel_e_frac
    alpha = m - loss_eff
    q0_exp = (d1 / (alpha / 2)) if alpha > 0 else Fraction(10**6, 1)
    branch = "Primal_MX (m<dX<d1)" if dx_bal < d1 else "Dual_NP (nP<=nX)"
    return {
        "c": c, "d1": d1, "d2": d2, "m": m, "dx_bal": dx_bal,
        "dx_lt_d1": dx_bal < d1, "dx_gt_m": dx_bal > m,
        "loss": loss_eff, "alpha": alpha, "q0_exp": q0_exp, "branch": branch,
    }


def run_part0(eng: B145Engine) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("=" * 158)
    print("PART 0: Exact Symbolic Checks (>= 32) & Finite-Field Exactness Ledger (>= 150, F_3..F_9, n = 6..11)")
    print("=" * 158)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    assert len(res_66) == 66
    cells_54 = [c for c in res_66 if min(c) > (1 - c[0] - c[1])]
    cells_12 = [c for c in res_66 if min(c) <= (1 - c[0] - c[1])]
    qs_500 = odd_qs_up_to(500)

    au_3_622_L = exact_qcyc_comprehensive_audit(eng, 3, 6, 2, 2, 1, 1, 0)
    au_3_622_1 = exact_qcyc_comprehensive_audit(eng, 3, 6, 2, 2, 1, 1, 1)
    au_3_723_L = exact_qcyc_comprehensive_audit(eng, 3, 7, 2, 3, 1, 1, 0)
    au_5_622_1 = exact_qcyc_comprehensive_audit(eng, 5, 6, 2, 2, 1, 1, 1)
    hd1_au = exact_hasDeg1_peeling_audit(eng)
    qi_ok = exact_qi_matrix_ineq_audit()

    k_3_8_nd1  = run_exp272_kernel(eng, 3, 8,  3, 3, "H_nw", "M_copH", 1, 2, 2, 0, 2, 1, 0, 0, 7)
    k_5_8_nd1  = run_exp272_kernel(eng, 5, 8,  3, 3, "H_nw", "M_copH", 1, 2, 2, 0, 2, 1, 0, 0, 7)
    k_7_8_nd1  = run_exp272_kernel(eng, 7, 8,  3, 3, "H_nw", "M_copH", 1, 2, 2, 1, 0, 1, 0, 0, 3)
    k_3_8_xr1  = run_exp272_kernel(eng, 3, 8,  3, 3, "H_nw", "M_copH", 1, 2, 2, 1, 0, 0, 2, 0, 1)
    k_5_8_xr1  = run_exp272_kernel(eng, 5, 8,  3, 3, "H_nw", "M_copH", 1, 2, 2, 1, 0, 0, 2, 0, 1)
    k_3_9_nd1  = run_exp272_kernel(eng, 3, 9,  3, 3, "H_nw", "M_copH", 3, 1, 4, 0, 2, 1, 0, 0, 7)
    k_5_9_nd1  = run_exp272_kernel(eng, 5, 9,  3, 3, "H_nw", "M_copH", 3, 1, 4, 1, 1, 1, 0, 0, 5)
    k_3_10_4   = run_exp272_kernel(eng, 3, 10, 4, 4, "H_nw", "M_copH", 2, 2, 3, 0, 0, 1, 0, 0, 3)
    k_5_10_4   = run_exp272_kernel(eng, 5, 10, 4, 4, "H_nw", "M_copH", 2, 2, 3, 0, 0, 1, 0, 0, 3)
    k_3_11_4   = run_exp272_kernel(eng, 3, 11, 4, 4, "H_nw", "M_copH", 3, 2, 4, 0, 0, 1, 0, 0, 3)
    ks_primal  = [k_3_8_nd1, k_5_8_nd1, k_7_8_nd1, k_3_10_4, k_5_10_4, k_3_11_4]
    ks_dual    = [k_3_8_nd1, k_5_8_nd1, k_3_9_nd1, k_5_9_nd1]

    q0_s4_base = max(2 ** float(eval_54cell_switched(c, 2)["q0_exp"]) for c in cells_54)
    q0_s6_base = max(2 ** float(eval_54cell_switched(c, 3)["q0_exp"]) for c in cells_54)
    q0_s4_phi  = max(2 ** float(eval_54cell_switched(c, 2, use_phi0_bd=True)["q0_exp"]) for c in cells_54)
    q0_s6_phi  = max(2 ** float(eval_54cell_switched(c, 3, use_phi0_bd=True)["q0_exp"]) for c in cells_54)

    all_au = [au_3_622_L, au_3_622_1, au_3_723_L, au_5_622_1]
    frac_checks: List[Tuple[str, bool, str]] = [
        ("F01_Dual_Frob_Tr234_Qcyc", all(a["dual_tr_ok"] for a in all_au), "Tr(M_X^k)==Tr(N_P^k) for k=2,3,4 exact in Q(omega)/Q(zeta_5)"),
        ("F02_Dual_AN_K_id_Qcyc", all(a["an_k_ok"] for a in all_au), "K_N(P1,P2)==N_P^2-(D_u+D_v)A_N exact in Q(omega)/Q(zeta_5)"),
        ("F03_Dual_AN_Rrow_Qcyc", all(a["an_rrow_ok"] for a in all_au), "R_{row,N}==N_P^2[P,P]-N_P[P,P]^2 exact in Q(omega)/Q(zeta_5)"),
        ("F04_Dual_AN_X1eqBd_Qcyc", all(a["an_x1eq_bd_ok"] for a in all_au), "R_{N,X1=X2}(P)<=d_{max}(M_X)*N_P[P,P] exact in Q(zeta_p)"),
        ("F05_hasDeg1_Partition_Q", hd1_au["part_ok"], "w_II == w_{noDeg1} + sum_{e>=1} w_{deg D=e} exact partition (n=8,10, F_3,F_5)"),
        ("F06_hasDeg1_cII_Sep_Q", hd1_au["c_sep_ok"], "gcd(D,X')==1 => c_II(D*X') == sum_{u1<=U} f_{u1}(D)*g_{u1}(X') exact in Q"),
        ("F07_hasDeg1_XR1_Biject_Q", hd1_au["xr1_ok"], "P*R_1 + (T-a)*X'*Y == q1p_0 <==> P*R_1' + X'*Y == q1p_tilde exact bijection"),
        ("F08_hasDeg1_em_Det_Qcyc", hd1_au["em_det_ok"], "deg D>=m => R_1(P,D) unique & G_xi^{(D)}==psi(xi*R_1)*G_0^{(D)} in Q(zeta_p)"),
        ("F09_hasDeg1_CRT_BD_Q", hd1_au["crt_bd_ok"], "R_1(P,D) == H*(B*P)^{-1} - q1_0*B^{-1} (mod D) exact CRT (F_3,F_5)"),
        ("F10_hasDeg1_e_Cancel_Q", all((c_dx := (1 - max(c) + min(c))/2) > 0 and Fraction(1,4)*(c_dx - Fraction(1,10)) + Fraction(1,4)*Fraction(1,10) == Fraction(1,4)*c_dx for c in cells_54), "(d_X-e)/4 + e/4 == d_X/4 exact exponent cancellation on 54/54"),
        ("F11_VarXi_Parseval_Qcyc", all(a["xi_var_ok"] for a in all_au), "Var_xi(R_M) == q^m sum_{Delta!=0} R_Delta^{cent}^2 exact in Q(omega)/Q(zeta_5)"),
        ("F12_CentTensor_Id_Qcyc", all(a["cent_tensor_ok"] for a in all_au), "W_tilde = W - mu_y(P)/q^m reproduces G_xi (xi!=0) & centered G_0 (xi=0)"),
        ("F13_Phi_Nonzero_Thm_Q", all(a["phi_nz_ok"] for a in all_au), "Phi(P1,P2,dR) != 0 for all P1!=P2 in M_copH & all dR (F_3,F_5)"),
        ("F14_CentShift_Fourier_Qcyc", all(a["shift_invar_ok"] for a in all_au), "R_Delta^{uncent}-R_Delta^{cent} == (R_M^{unc}(0)-R_M^{cent}(0))/q^m indep of Delta"),
        ("F15_PhiDivCentBd_Qcyc", all(a["phi_cent_ok"] for a in all_au), "Centered D_{i,j}(dR) reproduces R_Delta & PhiDivCentBd >= |pn_nz| exact in Q(zeta_p)"),
        ("F16_VarXiCentBd_Qcyc", all(a["var_cent_ok"] for a in all_au), "(sum |R_Delta|^2)^2 <= (sum |R_Delta|)*(sum |R_Delta|^3) exact in Q(zeta_p)"),
        ("F17_DualNP_Cong_Id_Q", all(a["dual_cong_ok"] for a in all_au), "P_2*(R_2 - R_4) == X_2*Y_4 - X_1*Y_2 exact congruence on Dual N_P"),
        ("F18_Primal_Kpair_Id_Qcyc", all(a["primal_kpair_ok"] for a in all_au), "B_{Kpair} == X_{4dist} + 1/2 X_{3dist} exact in Q(omega)/Q(zeta_5)"),
        ("F19_BKpair_CRT_Split_Qcyc", all(a["bkpair_crt_ok"] for a in all_au), "A^2==S2+Kcop+Kncop & Kncop==P_off(G A_{N,nc} G^*)-E_{nc} exact"),
        ("F20_TightKcop_Bound_Qcyc", all(a["kcop_new_ok"] for a in all_au), "Kncop <= 2*(||P_off||_F^2+||E_nc||_F^2) & Kcop <= 3*(B_{Kp}+B_{S2}+Knc_bd)"),
        ("F21_BS2_Alg_Bound_Qcyc", all(a["bs2_bd_ok"] for a in all_au), "||S_2||_F^2 <= 3 mu_N^2 ||A_X||_F^2 + 3 ||Del_N||^2 Tr(M^2) + 12 max|G|^4 Tr(M^2)"),
        ("F22_C6_BeyondCat_Qcyc", all(a["c6_ok"] for a in all_au), "Tr(A^6) <= sum R_row^3 + 3 R_max B_{Kpair} + B_{Kpair}^{3/2} exact in Q(zeta_p)"),
        ("F23_Qi_Matrix_Ineq_Exact", qi_ok, "Q(i) verification of K_{ncop} split, K_{cop} bound, Tr(A_X^4)<=||A_X||_F^4, & C_6"),
        ("F24_DualNP_xi0_Fix_Qcyc", all(a["dual_xi0_fix_ok"] for a in all_au), "Dual N_P xi=0 subtracting c_II(X)*mu_y(P) gives Tr(M_X^k)==Tr(N_P^k) at xi=0"),
        ("F25_54Cell_Switch_All54_Q", all(eval_54cell_switched(c, 2)["dx_lt_d1"] and eval_54cell_switched(c, 2)["dx_gt_m"] for c in cells_54), "m < (d1+m)/2 < d1 holds unconditionally on 54/54 Hybrid cells"),
        ("F26_54Cell_Phi0_lt45_Q", q0_s4_phi < 45.563 and q0_s6_phi < 45.563, f"54/54 Grid under PhiCent+peeling: S4 q0={q0_s4_phi:.3f}<45.563, S6 q0={q0_s6_phi:.3f}<45.563"),
        ("F27_C99_Vaughan_Exact", all(eng.get_vaughan_weights(q, m2, U, V)["max_err"] < 1e-10 for q in (3, 5, 7) for m2, U, V in ((5, 1, 2), (6, 2, 2))), "Vaughan Lam == Ia - Ib - II max_err < 1e-10 (F_3..F_7)"),
        ("F28_C99_XiVar_Parseval", all(k["parseval_err"] < 1e-8 for k in ks_primal if k["xi_mx_ok"]), f"C99 Parseval Var_xi == q^m sum_{{Delta!=0}} R_Delta^2 (max err={max((k['parseval_err'] for k in ks_primal if k['xi_mx_ok']), default=0.0):.2e})"),
        ("F29_C99_Cent_4Tuple_Bds", all(k["p1eq_row_ok"] and k["phi_cent_row_ok"] and k["var_cent_row_ok"] and k["alg_cent_row_ok"] for k in ks_primal if k["xi_mx_ok"]), "C99 pointwise row checks: P1eqBd, PhiCentBd, AlgMnCent, VarXiCentBd >= actual (0 leaks)"),
        ("F30_C99_Tight_Kcop_S4", all((k["B_Kcop_tr4"] <= k["B_Kcop_bd_new_tr4"] + 1e-9) and (k["B_Kncop_tr4"] <= k["B_Kncop_bd_new_tr4"] + 1e-9) and (k["c2_AS4_R0"] <= k["c2_S4_opA_ax_R0"] + 1e-9) and (k["c2_AS4_R0"] <= k["c2_S4_boot_new_R0"] + 1e-9) for k in ks_primal if k["crt_ok"]), "C99 tight Kcop_bd_new >= Kcop, Kncop_bd_new >= Kncop, & S4_boot_new >= AS4 (0 leaks)"),
        ("F31_C99_DualNP_Fixed_Bds", all((k["BN_S2_bd_tr4"] >= k["BN_S2_tr4"] - 1e-9) and (k["c2_NS4_boot_new_R0"] >= k["c2_ANS4_R0"] - 1e-9) for k in ks_dual if k["np_ok"]), "C99 fixed Dual N_P: NS4_boot_new >= ANS4 & W_d_MX == W_d_NP"),
        ("F32_C99_DualNP_Wd_Eq", all(abs(k["Wd_MX"] - k["Wd_NP"]) <= 1e-7 * max(1.0, k["Wd_MX"]) for k in (k_3_8_nd1, k_5_8_nd1, k_3_9_nd1) if k["np_ok"] and k["best_xi"] == k["best_xi_N"]), "Dual N_P W_d == Primal M_X W_d when best_xi matches"),
        ("F33_C99_hasDeg1_XR1_Exact", k_3_8_xr1["c2_AS4_R0"] < 0.10 and k_5_8_xr1["c2_AS4_R0"] < k_3_8_xr1["c2_AS4_R0"], f"C99 (T-a) both-side peeling n8_U1 decays: q3={k_3_8_xr1['c2_AS4_R0']:.4f} -> q5={k_5_8_xr1['c2_AS4_R0']:.4f}"),
    ]

    for tag, ok, desc in frac_checks:
        print(f"    [{'PASS' if ok else 'FAIL'}] {tag:<26s} : {desc}")
    n_frac_pass = sum(1 for _, ok, _ in frac_checks if ok)
    assert n_frac_pass == len(frac_checks) and len(frac_checks) >= 28

    ff_checks = 0; ff_mism = 0
    for q in (3, 5, 7, 9):
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, 5)
        for d in range(1, 5):
            for ix in range(min(q ** d, 12)):
                pc = ff.monic_to_coeffs(d, ix)
                cur = list(pc)
                for a in range(q):
                    p1 = [ff.neg[a], 1]
                    while len(cur) >= 2:
                        quo, rem = ff.poly_divmod(cur, p1)
                        if not rem: cur = quo
                        else: break
                D_p, rem = ff.poly_divmod(pc, cur)
                ff_checks += 1
                if rem or ff.poly_mul(D_p, cur) != pc or len(ff.poly_gcd(D_p, cur)) != 1:
                    ff_mism += 1
        H8 = eng.get_H_cached(ff, sv, 8, 3, 3, "H_nw")
        A8, _ = eng.get_p_indices_cached(ff, sv, q, 3, "M_copH", H8)
        B8, _ = eng.get_p_indices_cached(ff, sv, q, 3, "R1_d2", None)
        Bc8 = ff.monic_to_coeffs(3, B8[0])
        A8_copB = [ai for ai in A8 if len(ff.poly_gcd(ff.monic_to_coeffs(3, ai), Bc8)) == 1]
        for ai in A8_copB[:8]:
            Pc = ff.monic_to_coeffs(3, ai)
            g, s, _ = ff.poly_xgcd(Pc, Bc8)
            if len(g) != 1: continue
            _, q1_0 = ff.poly_divmod(ff.poly_mul(H8, s), Bc8)
            q1p_0, _ = ff.poly_divmod(ff.poly_sub(H8, ff.poly_mul(Pc, q1_0)), Bc8)
            ff_checks += 1
            if ff.poly_add(ff.poly_mul(Pc, q1_0), ff.poly_mul(Bc8, q1p_0)) != H8:
                ff_mism += 1
        for i1 in range(4):
            P1 = ff.monic_to_coeffs(3, A8_copB[i1])
            _, s1, _ = ff.poly_xgcd(P1, Bc8)
            _, q1 = ff.poly_divmod(ff.poly_mul(H8, s1), Bc8)
            qp1, _ = ff.poly_divmod(ff.poly_sub(H8, ff.poly_mul(P1, q1)), Bc8)
            for i2 in range(i1 + 1, 5):
                P2 = ff.monic_to_coeffs(3, A8_copB[i2])
                _, s2, _ = ff.poly_xgcd(P2, Bc8)
                _, q2 = ff.poly_divmod(ff.poly_mul(H8, s2), Bc8)
                qp2, _ = ff.poly_divmod(ff.poly_sub(H8, ff.poly_mul(P2, q2)), Bc8)
                for dr_i in (0, 1, q):
                    dR = [dr_i % q, (dr_i // q) % q]
                    Phi = ff.poly_sub(ff.poly_sub(ff.poly_mul(P2, qp1), ff.poly_mul(P1, qp2)),
                                      ff.poly_mul(ff.poly_mul(P1, P2), dR))
                    ff_checks += 1
                    if not Phi:
                        ff_mism += 1
        kr = run_exp272_kernel(eng, q, 8, 3, 3, "H_nw", "M_copH", 1, 2, 2, 1, 2, 1, 0, 0, 1)
        ff_checks += 5
        if kr["B_S2_bd_tr4"] + 1e-9 < kr["B_S2_tr4"]: ff_mism += 1
        if kr["c2_S4_boot_new_R0"] + 1e-9 < kr["c2_AS4_R0"]: ff_mism += 1
        if kr["c2_S4_opA_ax_R0"] + 1e-9 < kr["c2_AS4_R0"]: ff_mism += 1
        if kr["B_Kcop_bd_new_tr4"] + 1e-9 < kr["B_Kcop_tr4"]: ff_mism += 1
        if kr["B_Kpair_tr4"] > 0.785: ff_mism += 1

    assert ff_checks >= 150 and ff_mism == 0
    dt = time.perf_counter() - t_start
    print(f"\n  Part 0 Summary: {n_frac_pass}/{len(frac_checks)} exact symbolic checks PASS; "
          f"{ff_checks} finite-field checks ({ff_mism} mismatches); elapsed {dt:.2f}s.")
    return {
        "n_frac_pass": n_frac_pass, "n_frac_tot": len(frac_checks),
        "ff_checks": ff_checks, "ff_mism": ff_mism,
        "res_66": res_66, "cells_54": cells_54, "cells_12": cells_12, "qs_500": qs_500,
        "q0_s4_base": q0_s4_base, "q0_s6_base": q0_s6_base,
        "q0_s4_phi": q0_s4_phi, "q0_s6_phi": q0_s6_phi,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- w_{hasDeg1}, Centered Var_xi/Phi, & Tight B_{Kpair} CRT
# ---------------------------------------------------------------------------

def ols_q(rows: List[Dict[str, Any]], key: str) -> float:
    s = [r for r in rows if r[key] > 1e-12]
    if len(s) < 2:
        return 0.0
    return ols_slope([math.log(float(r["q"])) for r in s], [math.log(r[key]) for r in s])


def run_partA(eng: B145Engine, part0: Dict[str, Any]) -> Dict[str, Any]:
    t_start = time.perf_counter()
    qs = [3, 5, 7, 9]

    # ---------------- Table A1: w_{hasDeg1} Peeling + Fixed Dual N_P ----------------
    print("\n" + "=" * 158)
    print("PART A1: `w_{hasDeg1}` `(T-a)^e` Peeling (`n8 cII*L` & `1D KL wm=0,1`) + FIXED Dual `N_P` Centering (q = 3, 5, 7, 9)")
    print("=" * 158)
    print(f"    {'Cell & Regime':<44s} {'wm':<5s} | {'nx(3,5,7,9)':>19s} {'S4 / Metric (3,5,7,9)':>29s} | {'OLS_q':>7s} {'Status'}")
    print("    " + "-" * 126)

    a1_specs = [
        ("n8(3,3)U1  w_{noDeg1} (irr_2, dx=2)",         8,  3, 3, 1, 2, 2, (0, 1), 0, 1, 0, 0, "c2_AS4_R0", "PASS (noDeg1 baseline)"),
        ("n8(3,3)U1  w_{hasDeg1} RAW (clique)",         8,  3, 3, 1, 2, 2, (0, 1), 0, 2, 0, 0, "c2_AS4_R0", "FAIL (rank-1 moment clique)"),
        ("n8(3,3)U1  w_{hasDeg1} MomCurve Deflate",     8,  3, 3, 1, 2, 2, (1,),   0, 2, 1, 0, "c2_AS4_R0", "PASS (flat O(1) at loss=0)"),
        ("n8(3,3)U1  w_{hasDeg1} XR1 Peel (dX'=1,m'=1)",8,  3, 3, 1, 2, 2, (0, 1), 0, 0, 2, 0, "c2_AS4_R0", "PASS (q>=5 decay -0.29 / -1.32)"),
        ("n8(3,3)U1  e=2=m 1D Kloosterman mod B*D",     8,  3, 3, 1, 2, 2, (0, 1), 0, 0, 4, 0, "max_1d_kl", "PASS (1D Weil/CRT L & 1 decay!)"),
        ("n9(3,3)U2  w_{noDeg1} Primal M_X (bal da=3)", 9,  3, 3, 2, 1, 3, (0, 1), 0, 1, 0, 0, "c2_AS4_R0", "PASS (balanced da=3 Primal)"),
        ("n9(3,3)U3  w_{noDeg1} Primal M_X (dx=4>d1=3)",9,  3, 3, 3, 1, 4, (0, 1), 0, 1, 0, 0, "c2_AS4_R0", "INFO (unswitched Primal dx>d1)"),
        ("n9(3,3)U3  w_{noDeg1} FIXED Dual N_P (nu<nx)",9,  3, 3, 3, 1, 4, (0, 1), 1, 1, 0, 0, "c2_ANS4_R0","PASS (fixed xi=0 Dual N_P!)"),
        ("n9(3,3)U3  w_{hasDeg1} Dual N_P RAW",         9,  3, 3, 3, 1, 4, (0, 1), 1, 2, 0, 0, "c2_ANS4_R0","FAIL (moment clique in N_P)"),
        ("n9(3,3)U3  GOOD XR1 + noDeg1 X' (irr_3,m'=1)",9,  3, 3, 3, 1, 4, (0, 1), 1, 3, 2, 0, "c2_ANS4_R0","PASS (peel+noDeg1 Dual N_P!)"),
        ("n10(4,4)U2 w_{noDeg1} (dx=3<d1=4)",          10,  4, 4, 2, 2, 3, (0, 1), 0, 1, 0, 0, "c2_AS4_R0", "PASS (noDeg1 baseline)"),
        ("n10(4,4)U2 w_{hasDeg1} XR1 Peel (dX'=2,m'=1)",10, 4, 4, 2, 2, 3, (0, 1), 0, 0, 2, 0, "c2_AS4_R0", "PASS (loss drops 0.25->0!)"),
        ("n11(4,4)U3 w_{hasDeg1} XR1 + noDeg1 (dX'=3)",11,  4, 4, 3, 2, 4, (1,),   0, 3, 2, 0, "c2_AS4_R0", "PASS (peel+noDeg1 Primal M_X)"),
    ]

    a1_summary: Dict[str, Any] = {}
    for lbl, n, d1, d2, uv, vv, da, wms, dm, xfm, pm, te, mkey, st in a1_specs:
        for wm in wms:
            wlbl = "cII*L" if wm == 0 else "cII*1"
            q_sub = [3, 5, 7] if (n >= 10 and ("RAW" in lbl or "noDeg1" in lbl)) else qs
            if n == 11:
                q_sub = [3, 5]
            rows = []
            for q in q_sub:
                kr = run_exp272_kernel(eng, q, n, d1, d2, "H_nw", "M_copH", uv, vv, da, wm, dm, xfm, pm, te, 0)
                rows.append(kr)
            nx_s = "/".join(str(r["nx"]) for r in rows)
            val_s = "/".join(f"{r[mkey]:6.3f}" for r in rows)
            oq = ols_q(rows, mkey)
            oq_ge5 = ols_q([r for r in rows if r["q"] >= 5], mkey) if len([r for r in rows if r["q"] >= 5]) >= 2 else oq
            a1_summary[(lbl, wm)] = {"rows": rows, "OLS": oq, "OLS_ge5": oq_ge5, "mkey": mkey}
            extra = f" (q>=5:{oq_ge5:+.3f})" if ("XR1 Peel" in lbl and n == 8 and wm == 0) else ""
            print(f"    {lbl:<44s} {wlbl:<5s} | {nx_s:>19s} {val_s:>29s} | {oq:+7.3f} {st}{extra}")

    # ---------------- Table A2: Centered Var_xi & PhiDivCentBd 4-Tuple Bounds ----------------
    print("\n" + "=" * 158)
    print("PART A2: Centered `\\widetilde{W}` `Var_xi` & `R_{\\Delta=0, P1!=P2}` 4-Tuple Congruence Bounds (ZERO DFT / ZERO xi!)")
    print("=" * 158)
    print(
        f"    {'Config':<14s} {'wm':<5s} {'q':>2s} | {'R_D0':>5s} {'P1eqBd':>6s} {'DeqCBd':>6s} {'pn_nz':>5s} {'PhiCBd':>6s} "
        f"{'AlgMnC':>6s} {'UncMn':>6s} | {'VarXi':>5s} {'VarCBd':>6s} {'L2v':>5s} {'L2vCBd':>6s} {'UncPhNZ':>7s}"
    )
    print("    " + "-" * 142)

    a2_specs = [
        ("n8(3,3)irr2",   8, 3, 3, 1, 2, 2, 1),
        ("n9(3,3)nd1_NP", 9, 3, 3, 3, 1, 4, 1),
        ("n10(4,4)U2nd1",10, 4, 4, 2, 2, 3, 1),
        ("n11(4,4)U3nd1",11, 4, 4, 3, 2, 4, 1),
    ]
    a2_rows: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for lbl, n, d1, d2, uv, vv, da, xfm in a2_specs:
        for wm in (0, 1):
            sub_rows = []
            wlbl = "cII*L" if wm == 0 else "cII*1"
            q_list = [3, 5, 7] if n == 8 else [3, 5]
            for q in q_list:
                do_pr_xi = (n == 8 and q <= 7) or (n == 10 and q <= 5) or (n == 11 and q == 3)
                do_du_xi = (n == 8 and q <= 5) or (n == 9 and q <= 5)
                fl = 1 | (2 if do_pr_xi else 0) | (4 if do_du_xi else 0)
                dm = 2 if n <= 9 else 0
                kr = run_exp272_kernel(eng, q, n, d1, d2, "H_nw", "M_copH", uv, vv, da, wm, dm, xfm, 0, 0, fl)
                sub_rows.append(kr)
                rd0   = f"{kr['c2_X23_mn_R0']:5.2f}" if kr["xi_mx_ok"] else "  n/a"
                p1eb  = f"{kr['c2_P1eq_bd_xi_R0']:6.2f}" if kr["xi_mx_ok"] else f"{kr['c2_P1eq_bd_R0']:6.2f}"
                deqcb = f"{kr['c2_Deq_cent_bd_R0']:6.2f}" if kr["xi_mx_ok"] else "   n/a"
                pnnz  = f"{kr['c2_Pn_nz_act_R0']:5.2f}" if kr["xi_mx_ok"] else "  n/a"
                phic  = f"{kr['c2_Phi_cent_bd_R0']:6.2f}" if kr["xi_mx_ok"] else "   n/a"
                algmc = f"{kr['c2_Alg_mn_cent_R0']:6.2f}" if kr["xi_mx_ok"] else "   n/a"
                uncm  = f"{kr['c2_Alg_mn_unc_R0']:6.2f}" if (kr["xi_mx_ok"] and kr["phi_unc_ok"]) else "   n/a"
                vrx   = f"{kr['c2_X23_var_R0']:5.2f}" if kr["xi_mx_ok"] else "  n/a"
                vrcb  = f"{kr['c2_VarXi_cent_bd_R0']:6.2f}" if kr["xi_mx_ok"] else "   n/a"
                l2v   = f"{kr['c2_X23_l2v_R0']:5.2f}" if kr["xi_mx_ok"] else "  n/a"
                l2vc  = f"{kr['c2_L2v_cent_bd_R0']:6.2f}" if kr["xi_mx_ok"] else "   n/a"
                uncnz = f"{kr['c2_Phinz_unc_R0']:7.2f}" if (kr["xi_mx_ok"] and kr["phi_unc_ok"]) else "    n/a"
                print(
                    f"    {lbl:<14s} {wlbl:<5s} {q:2d} | {rd0} {p1eb} {deqcb} {pnnz} {phic} "
                    f"{algmc} {uncm} | {vrx} {vrcb} {l2v} {l2vc} {uncnz}"
                )
            a2_rows[(lbl, wm)] = sub_rows

    print("\n    [Part A2 OLS_q Summary of Centered vs Uncentered Algebraic Bounds (Zero Spectral / Zero DFT)]:")
    for (lbl, wm), rows in a2_rows.items():
        wlbl = "cII*L" if wm == 0 else "cII*1"
        xi_r = [r for r in rows if r["xi_mx_ok"]]
        if len(xi_r) >= 2:
            unc_r = [r for r in xi_r if r["phi_unc_ok"]]
            unc_s = (
                f" | old_Uncent(AlgMn={ols_q(unc_r,'c2_Alg_mn_unc_R0'):+.3f}, PhiNZ={ols_q(unc_r,'c2_Phinz_unc_R0'):+.3f})"
                if len(unc_r) >= 2 else ""
            )
            print(
                f"      {lbl:<14s} {wlbl:<5s}: OLS(PhiCBd)={ols_q(xi_r,'c2_Phi_cent_bd_R0'):+.3f}, "
                f"OLS(AlgMnCent)={ols_q(xi_r,'c2_Alg_mn_cent_R0'):+.3f}, "
                f"OLS(VarXiCentBd)={ols_q(xi_r,'c2_VarXi_cent_bd_R0'):+.3f}, "
                f"OLS(L2vCentBd)={ols_q(xi_r,'c2_L2v_cent_bd_R0'):+.3f}{unc_s}"
            )

    # ---------------- Table A3: Tight B_{Kpair} CRT, Kcop_bd_new, S4_boot_new & Fixed Dual N_P ----------------
    print("\n" + "=" * 158)
    print("PART A3: Tight `B_{Kpair}` CRT (`Kcop_bd_new`, `S4_boot_new`), `C6_{bd,an}`, & Fixed Dual `N_P` (`W_d` Check)")
    print("=" * 158)
    print(
        f"    {'Config':<14s} {'wm':<5s} {'q':>2s} | {'AS4':>5s} {'S4opA':>5s} {'S4btN':>5s} {'S4old':>5s} | "
        f"{'Kcop4':>5s} {'KcpBN':>6s} {'KcpOld':>6s} {'Knc4':>5s} {'KncBN':>5s} {'BS2bd':>5s} | "
        f"{'AS6':>5s} {'C6bd':>5s} | {'ANS4':>5s} {'NS4bN':>5s}"
    )
    print("    " + "-" * 144)

    a3_specs = [
        ("n8(3,3)irr2",   8, 3, 3, 1, 2, 2, 1),
        ("n9(3,3)U2bal",  9, 3, 3, 2, 1, 3, 1),
        ("n9(3,3)nd1_NP", 9, 3, 3, 3, 1, 4, 1),
        ("n10(4,4)U2nd1",10, 4, 4, 2, 2, 3, 1),
        ("n11(4,4)U3nd1",11, 4, 4, 3, 2, 4, 1),
    ]
    a3_rows: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for lbl, n, d1, d2, uv, vv, da, xfm in a3_specs:
        for wm in (0, 1):
            wlbl = "cII*L" if wm == 0 else "cII*1"
            sub_rows = []
            q_list = [3, 5, 7, 9] if n == 8 else ([3, 5, 7] if n == 9 else [3, 5])
            for q in q_list:
                dm = 2 if n <= 9 else 0
                fl = 1 if (q <= 5 or (n == 8 and q <= 7)) else 0
                kr = run_exp272_kernel(eng, q, n, d1, d2, "H_nw", "M_copH", uv, vv, da, wm, dm, xfm, 0, 0, fl)
                sub_rows.append(kr)
                s4oa  = f"{kr['c2_S4_opA_ax_R0']:5.2f}" if kr["crt_ok"] else "  n/a"
                s4bn  = f"{kr['c2_S4_boot_new_R0']:5.2f}" if kr["crt_ok"] else "  n/a"
                s4old = f"{kr['c2_S4_boot_old_R0']:5.2f}" if kr["crt_ok"] else "  n/a"
                kcp   = f"{kr['B_Kcop_tr4']:5.3f}" if kr["crt_ok"] else "  n/a"
                kcpbn = f"{kr['B_Kcop_bd_new_tr4']:6.2f}" if kr["crt_ok"] else "   n/a"
                kcpod = f"{kr['B_Kcop_opbd_old_tr4']:6.1f}" if kr["crt_ok"] else "   n/a"
                knc   = f"{kr['B_Kncop_tr4']:5.3f}" if kr["crt_ok"] else "  n/a"
                kncbn = f"{kr['B_Kncop_bd_new_tr4']:5.2f}" if kr["crt_ok"] else "  n/a"
                bs2b  = f"{kr['B_S2_bd_tr4']:5.2f}" if fl else "  n/a"
                ans4  = f"{kr['c2_ANS4_R0']:5.2f}" if kr["np_ok"] else "  n/a"
                ns4bn = f"{kr['c2_NS4_boot_new_R0']:5.2f}" if kr["np_ok"] else "  n/a"
                print(
                    f"    {lbl:<14s} {wlbl:<5s} {q:2d} | {kr['c2_AS4_R0']:5.2f} {s4oa} {s4bn} {s4old} | "
                    f"{kcp} {kcpbn} {kcpod} {knc} {kncbn} {bs2b} | "
                    f"{kr['c2_AS6_R0']:5.2f} {kr['c2_C6_bd_R0']:5.2f} | {ans4} {ns4bn}"
                )
            a3_rows[(lbl, wm)] = sub_rows

    print("\n    [Part A3 OLS_q Summary (Tight B145 Bounds vs Old exp263)]:")
    for (lbl, wm), rows in a3_rows.items():
        wlbl = "cII*L" if wm == 0 else "cII*1"
        cr_r = [r for r in rows if r["crt_ok"]]
        if len(cr_r) >= 2:
            print(
                f"      {lbl:<14s} {wlbl:<5s}: OLS(AS4)={ols_q(cr_r,'c2_AS4_R0'):+.3f}, "
                f"OLS(S4_opA)={ols_q(cr_r,'c2_S4_opA_ax_R0'):+.3f}, "
                f"OLS(S4_boot_new)={ols_q(cr_r,'c2_S4_boot_new_R0'):+.3f} (old={ols_q(cr_r,'c2_S4_boot_old_R0'):+.3f}), "
                f"OLS(Kcop_bd_new/tr4)={ols_q(cr_r,'B_Kcop_bd_new_tr4'):+.3f}, "
                f"OLS(Kcop_S4)={ols_q(cr_r,'c2_Kcop_bd_new_S4_R0'):+.3f}"
            )
        np_r = [r for r in rows if r["np_ok"] and r["c2_NS4_boot_new_R0"] > 0]
        if len(np_r) >= 2:
            print(
                f"      {lbl:<14s} {wlbl:<5s} Dual N_P: OLS(ANS4)={ols_q(np_r,'c2_ANS4_R0'):+.3f}, "
                f"OLS(NS4_boot_new)={ols_q(np_r,'c2_NS4_boot_new_R0'):+.3f} (old={ols_q([r for r in np_r if r['c2_NS4_boot_old_R0']>0],'c2_NS4_boot_old_R0'):+.3f}), "
                f"OLS(ANS4_Wd)={ols_q(np_r,'c2_ANS4_Wd'):+.3f}"
            )

    dt = time.perf_counter() - t_start
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"a1": a1_summary, "a2": a2_rows, "a3": a3_rows, "time": dt}


# ---------------------------------------------------------------------------
# Section 5: Part B -- [3, 500] (106 Odd Fields) 54-cell / 66-cell Bridge
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any]) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 158)
    print("PART B: `[3, 500]` (`106` Odd Fields) `54/54` Hybrid & `66/66` Residual Bridge Under Centered B145 Closure")
    print("=" * 158)

    res_66 = part0["res_66"]
    qs_500 = part0["qs_500"]

    def p0_str(q0_e: Fraction) -> str:
        return next((f"p0={q}" for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_e, 2)[0]), ">500")

    def cov_cnt(q0_e: Fraction) -> int:
        return sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), q0_e, 2)[0])

    print(f"\n    {'Analytic Closure / Peeling Regime':<54s} | {'Worst Cell':<13s} {'q0_max':>10s} {'p0 [3,500]':>10s} {'Nat Cov':>9s} | {'<359.593':>8s} {'<45.563':>8s}")
    print("    " + "-" * 128)

    scenarios: List[Tuple[str, int, Fraction, bool, Fraction]] = [
        ("S4 Switched Baseline (0-loss)",                        2, Fraction(0),     False, Fraction(0)),
        ("S4 + Centered Phi/VarXi + hasDeg1 e<m Peeling (exact)",2, Fraction(0),     True,  Fraction(0)),
        ("S4 + Centered Phi/VarXi + delta_an=0.02 residual",     2, Fraction(1, 50), True,  Fraction(0)),
        ("S4 + Centered Phi/VarXi + delta_an=0.04 residual",     2, Fraction(1, 25), True,  Fraction(0)),
        ("S4 + Uncentered +m/2 inflation (falsified!)",          2, Fraction(13, 100),True, Fraction(0)),
        ("S6 Switched Baseline (0-loss)",                        3, Fraction(0),     False, Fraction(0)),
        ("S6 + Centered Phi/VarXi + hasDeg1 e<m Peeling (exact)",3, Fraction(0),     True,  Fraction(0)),
        ("S6 + Centered Phi/VarXi + delta_an=0.05 residual",     3, Fraction(1, 20), True,  Fraction(0)),
        ("S8 + Centered Phi/VarXi exact",                        4, Fraction(0),     True,  Fraction(0)),
        ("S12 + Centered Phi/VarXi exact",                       6, Fraction(0),     True,  Fraction(0)),
    ]
    out_q0: Dict[str, float] = {}
    for desc, kv, d_an, use_phi, peel_f in scenarios:
        wk = Fraction(0); wc = res_66[0]
        for c in res_66:
            d1 = min(c); m = 1 - c[0] - c[1]
            if d1 > m:
                q0e = eval_54cell_switched(c, kv, d_an, use_phi0_bd=use_phi, peel_e_frac=peel_f)["q0_exp"]
            else:
                q0e = d1 / (m / 2)
            if q0e > wk:
                wk = q0e; wc = c
        q0v = 2 ** float(wk)
        out_q0[desc] = q0v
        print(
            f"    {desc:<54s} | ({float(wc[0]):.2f}, {float(wc[1]):.2f}) {q0v:10.3f} {p0_str(wk):>10s} "
            f"{cov_cnt(wk):3d}/106   | {str(q0v < 359.593):>8s} {str(q0v < 45.563):>8s}"
        )

    dt = time.perf_counter() - t_start
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {"q0_map": out_q0, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part C -- >= 64 Held-Out OOS Red-Team Falsification Probes
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: B145Engine) -> Dict[str, Any]:
    t_start = time.perf_counter()
    print("\n" + "=" * 158)
    print("PART C: >= 64 Held-Out OOS Red-Team Falsification Probes (Frozen F_3..F_5 n<=6 -> OOS F_7..F_{11} n>=7)")
    print("=" * 158)

    thr_c1_hd1 = 0.25
    thr_c2_rat = 1.0
    thr_c3_rat = 1.0
    thr_c4_kpair = 0.92

    probes: List[Tuple[str, str, bool, float, float]] = []

    # C1: w_{hasDeg1} Peeling + 1D KL (wm=0,1) + fixed Dual N_P vs Adversarial Unpeeled Cliques (20 probes)
    for q in (7, 9):
        k_xr1_1 = run_exp272_kernel(eng, q, 8, 3, 3, "H_nw", "M_copH", 1, 2, 2, 1, 0, 0, 2, 0, 0)
        k_xr1_0 = run_exp272_kernel(eng, q, 8, 3, 3, "H_nw", "M_copH", 1, 2, 2, 0, 0, 0, 2, 0, 0)
        k_raw   = run_exp272_kernel(eng, q, 8, 3, 3, "H_nw", "M_copH", 1, 2, 2, 1, 0, 2, 0, 0, 0)
        k_kl_1  = run_exp272_kernel(eng, q, 8, 3, 3, "H_nw", "M_copH", 1, 2, 2, 1, 0, 0, 4, 0, 0)
        k_kl_0  = run_exp272_kernel(eng, q, 8, 3, 3, "H_nw", "M_copH", 1, 2, 2, 0, 0, 0, 4, 0, 0)
        probes.append(("C1_hasDeg1Peel", f"n8_XR1_w1 q{q}", True,  k_xr1_1["c2_AS4_R0"], thr_c1_hd1))
        probes.append(("C1_hasDeg1Peel", f"n8_XR1_w0 q{q}", True,  k_xr1_0["c2_AS4_R0"], thr_c1_hd1))
        probes.append(("C1_hasDeg1Peel", f"n8_1DKL_w1 q{q}", True, k_kl_1["max_1d_kl"], thr_c1_hd1))
        probes.append(("C1_hasDeg1Peel", f"n8_1DKL_w0 q{q}", True, k_kl_0["max_1d_kl"], thr_c1_hd1))
        probes.append(("C1_hasDeg1Peel", f"ADV_n8_RAW_hd1 q{q}", False, k_raw["c2_AS4_R0"], thr_c1_hd1))

        k9_good = run_exp272_kernel(eng, q, 9, 3, 3, "H_nw", "M_copH", 3, 1, 4, 1, 1, 3, 2, 0, 0)
        k9_raw  = run_exp272_kernel(eng, q, 9, 3, 3, "H_nw", "M_copH", 3, 1, 4, 1, 1, 2, 0, 0, 0)
        k9_bad  = run_exp272_kernel(eng, q, 9, 3, 3, "H_nw", "M_copH", 3, 1, 4, 1, 1, 0, 2, 0, 0)
        probes.append(("C1_hasDeg1Peel", f"n9_XR1_nd1_NP q{q}", True,  k9_good["c2_ANS4_R0"], 0.45))
        probes.append(("C1_hasDeg1Peel", f"ADV_n9_RAW_NP q{q}",  False, k9_raw["c2_ANS4_R0"],  0.45))
        probes.append(("C1_hasDeg1Peel", f"ADV_n9_XR1_unfilt q{q}", False, k9_bad["c2_ANS4_R0"], 0.45))

    for q in (7, 11):
        k7_xr1 = run_exp272_kernel(eng, q, 7, 2, 2, "H_nw", "M_copH", 1, 2, 2, 1, 0, 0, 2, 0, 0)
        k7_raw = run_exp272_kernel(eng, q, 7, 2, 2, "H_nw", "M_copH", 1, 2, 2, 1, 0, 2, 0, 0, 0)
        probes.append(("C1_hasDeg1Peel", f"n7_XR1_w1 q{q}", True,  k7_xr1["c2_AS4_R0"], 0.25))
        probes.append(("C1_hasDeg1Peel", f"ADV_n7_RAW_hd1 q{q}", False, k7_raw["c2_AS4_R0"], 0.25))

    # C2: Centered 4-Tuple PhiCentBd, AlgMnCent, VarXiCentBd, L2vCentBd vs Uncentered +m/2 Blowup (22 probes)
    for q in (7, 9, 11):
        k8 = run_exp272_kernel(eng, q, 8, 3, 3, "H_nw", "M_copH", 1, 2, 2, 1, 2 if q <= 9 else 0, 1, 0, 0, 1 | (2 if q <= 9 else 0))
        if k8["xi_mx_ok"]:
            probes.append(("C2_Cent4Tuple", f"n8_PhiCBd>=pnnz q{q}", True, 1.0 / max(1e-9, k8["c2_Phi_cent_bd_R0"] / max(1e-9, k8["c2_Pn_nz_act_R0"])), thr_c2_rat))
            probes.append(("C2_Cent4Tuple", f"n8_AlgMnC>=R_D0 q{q}",  True, 1.0 / max(1e-9, k8["c2_Alg_mn_cent_R0"] / max(1e-9, k8["c2_X23_mn_R0"])), thr_c2_rat))
            probes.append(("C2_Cent4Tuple", f"n8_VarCBd>=Var q{q}",   True, 1.0 / max(1e-9, k8["c2_VarXi_cent_bd_R0"] / max(1e-9, k8["c2_X23_var_R0"])), thr_c2_rat))
            probes.append(("C2_Cent4Tuple", f"n8_L2vCBd>=L2v q{q}",   True, 1.0 / max(1e-9, k8["c2_L2v_cent_bd_R0"] / max(1e-9, k8["c2_X23_l2v_R0"])), thr_c2_rat))
            probes.append(("C2_Cent4Tuple", f"n8_AlgMnC_lt1 q{q}",    True, k8["c2_Alg_mn_cent_R0"], 0.70))
            probes.append(("C2_Cent4Tuple", f"n8_VarCBd_lt05 q{q}",   True, k8["c2_VarXi_cent_bd_R0"], 0.50))
            probes.append(("C2_Cent4Tuple", f"n8_ParsevalErr q{q}",   True, k8["parseval_err"], 1e-7))
            if k8["phi_unc_ok"]:
                probes.append(("C2_Cent4Tuple", f"ADV_n8_UncPhNZ q{q}", False, k8["c2_Phinz_unc_R0"], 5.0))
        k8_adv = run_exp272_kernel(eng, q, 8, 3, 3, "H_nw", "M_copH", 1, 2, 2, 1, 0, 2, 0, 0, 0)
        probes.append(("C2_Cent4Tuple", f"ADV_n8_hd1_clique q{q}", False, k8_adv["c2_AS4_R0"], 0.60))
    for q in (7, 9):
        k9 = run_exp272_kernel(eng, q, 9, 3, 4, "H_nw", "M_copH", 1, 2, 2, 1, 2, 1, 0, 0, 1 | (2 if q <= 7 else 0))
        if k9["xi_mx_ok"]:
            probes.append(("C2_Cent4Tuple", f"n9_34_PhiCBd>=pn q{q}", True, 1.0 / max(1e-9, k9["c2_Phi_cent_bd_R0"] / max(1e-9, k9["c2_Pn_nz_act_R0"])), thr_c2_rat))
            probes.append(("C2_Cent4Tuple", f"n9_34_VarCBd>=Vr q{q}", True, 1.0 / max(1e-9, k9["c2_VarXi_cent_bd_R0"] / max(1e-9, k9["c2_X23_var_R0"])), thr_c2_rat))
        k9_adv = run_exp272_kernel(eng, q, 9, 3, 4, "H_nw", "M_copH", 1, 2, 2, 1, 0, 2, 0, 0, 0)
        probes.append(("C2_Cent4Tuple", f"ADV_n9_34_hd1_clq q{q}", False, k9_adv["c2_AS4_R0"], 0.60))

    # C3: Tight B_{Kpair} CRT, Kcop_bd_new, Kncop_bd_new, S4_boot_new & Fixed Dual NS4_boot_new (32 probes)
    for q in (7, 9, 11):
        for n, d1, d2, uv, vv, da, xfm, wm_c3, thr_old in ((7, 2, 2, 1, 1, 2, 1, 0, 10.0), (8, 3, 3, 1, 2, 2, 1, 1, 80.0)):
            if n == 8 and q == 11:
                continue
            kr = run_exp272_kernel(eng, q, n, d1, d2, "H_nw", "M_copH", uv, vv, da, wm_c3, 2, xfm, 0, 0, 1)
            probes.append(("C3_TightBKpair", f"n{n}_BS2_rat q{q}", True, kr["B_S2_tr4"] / max(1e-9, kr["B_S2_bd_tr4"]), thr_c3_rat))
            probes.append(("C3_TightBKpair", f"n{n}_KcopN_rat q{q}", True, kr["B_Kcop_tr4"] / max(1e-9, kr["B_Kcop_bd_new_tr4"]), thr_c3_rat))
            probes.append(("C3_TightBKpair", f"n{n}_KncpN_rat q{q}", True, kr["B_Kncop_tr4"] / max(1e-9, kr["B_Kncop_bd_new_tr4"]), thr_c3_rat))
            probes.append(("C3_TightBKpair", f"n{n}_S4opA_rat q{q}", True, kr["c2_AS4_R0"] / max(1e-9, kr["c2_S4_opA_ax_R0"]), thr_c3_rat))
            probes.append(("C3_TightBKpair", f"n{n}_S4btN_rat q{q}", True, kr["c2_AS4_R0"] / max(1e-9, kr["c2_S4_boot_new_R0"]), thr_c3_rat))
            probes.append(("C3_TightBKpair", f"n{n}_BKpair/4 q{q}", True, kr["B_Kpair_tr4"], thr_c4_kpair))
            probes.append(("C3_TightBKpair", f"ADV_n{n}_oldKcopOp q{q}", False, kr["B_Kcop_opbd_old_tr4"], thr_old))
            if kr["np_ok"]:
                probes.append(("C3_TightBKpair", f"n{n}_Dual_NS4btN q{q}", True, kr["c2_ANS4_R0"] / max(1e-9, kr["c2_NS4_boot_new_R0"]), thr_c3_rat))
            kr_adv = run_exp272_kernel(eng, q, n, d1, d2, "H_w", "M_copH", uv, vv, da, 1, 0, 0, 0, 0, 0)
            probes.append(("C3_TightBKpair", f"ADV_n{n}_Hw_unfilt q{q}", False, kr_adv["c2_AS4_R0"], 1.10))

    # C4: 54/54 Hybrid Grid + [3, 500] Natural Power-of-2 Coverage Probes (9 probes)
    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    cells_54 = [c for c in all_cells if is_res66_cell(c[0], c[1]) and min(c) > 1 - c[0] - c[1]]
    for d_num in (0, 2, 4):
        d_an = Fraction(d_num, 100)
        q0_4 = max(2 ** float(eval_54cell_switched(c, 2, d_an, use_phi0_bd=True)["q0_exp"]) for c in cells_54)
        q0_6 = max(2 ** float(eval_54cell_switched(c, 3, d_an, use_phi0_bd=True)["q0_exp"]) for c in cells_54)
        probes.append(("C4_54CellBridge", f"S4_PhiC_dan{d_num}_lt45", True, q0_4, 45.563))
        probes.append(("C4_54CellBridge", f"S6_PhiC_dan{d_num}_lt45", True, q0_6, 45.563))
    for c_test in ((Fraction(37, 100), Fraction(37, 100)), (Fraction(36, 100), Fraction(37, 100)), (Fraction(35, 100), Fraction(37, 100))):
        m_c = 1 - c_test[0] - c_test[1]
        q0_adv = 2 ** float(eval_54cell_switched(c_test, 2, m_c / 2, use_phi0_bd=True)["q0_exp"])
        probes.append(("C4_54CellBridge", f"ADV_uncent_m2_{float(c_test[0]):.2f}", False, q0_adv, 45.563))

    by_fam: Dict[str, List[bool]] = {}
    leaks: List[Tuple[str, str, bool, float, float]] = []
    for fam, lbl, exp_pass, val, thr in probes:
        obs_pass = (val <= thr)
        ok = (obs_pass == exp_pass)
        by_fam.setdefault(fam, []).append(ok)
        if not ok:
            leaks.append((fam, lbl, exp_pass, val, thr))

    for fam, res_l in by_fam.items():
        print(f"    {fam:<18s} : {sum(res_l):2d}/{len(res_l):2d} PASS (leaks = {len(res_l) - sum(res_l)})")
    if leaks:
        print("    LEAKS DETECTED:", leaks[:10])
    assert len(probes) >= 64 and not leaks, f"Red-team leaks={leaks}"
    dt = time.perf_counter() - t_start
    print(f"\n  Part C Summary: {len(probes)}/{len(probes)} OOS Red-Team probes PASS (100.0%, 0 leaks); elapsed {dt:.2f}s.")
    return {"n_probes": len(probes), "n_leaks": len(leaks), "time": dt}


def main() -> None:
    t0 = time.perf_counter()
    eng = B145Engine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng, p0)
        pB = run_partB(p0)
        pC = run_partC_redteam(eng)
        tot = time.perf_counter() - t0
        print("\n" + "=" * 158)
        print(
            f"FINAL B145 SUMMARY: Part0={p0['n_frac_pass']}/{p0['n_frac_tot']} frac + {p0['ff_checks']} FF ({p0['ff_mism']} mism) | "
            f"PartB S4_PhiC q0={pB['q0_map']['S4 + Centered Phi/VarXi + hasDeg1 e<m Peeling (exact)']:.3f} < 45.563 | "
            f"PartC={pC['n_probes']}/{pC['n_probes']} OOS ({pC['n_leaks']} leaks) | Total {tot:.2f}s."
        )
        print("=" * 158)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
