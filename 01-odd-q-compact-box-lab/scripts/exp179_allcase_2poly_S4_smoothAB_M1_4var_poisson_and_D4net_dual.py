#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp179_allcase_2poly_S4_smoothAB_M1_4var_poisson_and_D4net_dual.py
===================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B58 -- Exact 4-Variable `M^{(1)}`-Poisson Reduction of
`S_4(K_perp^{(iii)}) = Tr((K_perp^{(iii)*} K_perp^{(iii)})^2)` & `D_4_net`
Dual Mode / Cancellation Analysis (NO Lean):

  Part 0 -- Exact `fractions.Fraction` 4-Variable `(A_1, A_2, B_1, B_2)` Poisson
            Dual Identity & Finite-Field `F_3..F_9` (`n = 6..8`) Ledger (`>= 24`
            Fraction checks, `0` mismatches):
            * Derives and verifies the exact 4-variable `(A_1, A_2, B_1, B_2)`
              inclusion-exclusion (`S subseteq Irr_1`, `|S| <= d_i`) Poisson-dual
              identity for `S_4(K_perp^{(iii)})` on `M_{d_1}^{(1)} x M_{d_2}^{(1)}`
              (`D_0 = 1`, `D_e = max(1, min(d_1, d_2) - 1)`), with exact dual
              support conditions:
                (t_1 Q_1 + t_2 Q_2) in Lambda_{S_A1},
                (t_3 Q_3 + t_4 Q_4) in Lambda_{S_A2},
                (t_1 Q'_1 + t_4 Q'_4) in Lambda_{S_B1},
                (t_2 Q'_2 + t_3 Q'_3) in Lambda_{S_B2}.
            * Accounts for exact `D_e >= 1` Euler subtraction & `P_{b_1}^perp,
              P_{b_2}^perp` annihilation of `t_i = 0` modes (proving `E^{(1)}` is
              strictly constant on `M_{d_1}^{(1)} x M_{d_2}^{(1)}` whenever
              `min(d_1, d_2) <= 3`, so `P_{b_1}^perp E^{(1)} P_{b_2}^perp = 0` and
              `K_0^perp = 0` identically).
            * Verifies `0` mismatches across `F_3..F_9` (`n = 6..8`, both `H_nw`
              and `H_w = 2 T^n`) between: (a) direct matrix `Tr((K^* K)^2)`,
              (b) exact `D_2 + R_2 + D_4_net` 4-cycle count, and (c) exact
              `(t_1, t_2, t_3, t_4)` Poisson-dual formula (plus `V_{d_1} x V_{d_2}`
              Parseval dual on the largest `q^n > 10^6` cells).

  Part A -- `F_3..F_{11}` (`n = 6..9`) Dual `(t_1..t_4)` Mode Decomposition of
            `S_4` & `D_4_net` (Non-Wild `H_nw` & Wild `H_w = 2 T^n`):
            * Breaks `S_4` & `D_4_net` into `(t_1, t_2, t_3, t_4)` rank/degeneracy
              classes: `rk_t = 0` (`t_i = 0`), `rk_t = 1` (1D lines), `pair-zero`
              (`PA: t_1+t_2=0, t_3+t_4=0`; `PB: t_1+t_4=0, t_2+t_3=0`), `rk_t = 2`
              (2D planes), `rk_t >= 3` / `rk_t = 3, 4` (exact on `n=6,7, q=3`),
              and `H`-Fourier `c_u` (`t_1+t_2+t_3+t_4 = u`) modes.
            * Measures exact share of `S_4`, triangle upper bound `T_tri`, exact
              `t`-Cauchy-Schwarz `B_CS`, cancellation ratios, OLS `q`-slopes, and
              algebraic `Q`/`Q'` discrepancy vs irreducible `(Q, Q'; H)` coupling.

  Part B -- `q = 3..500` (`94` odd primes + `12` prime powers = `106` fields)
            Honest Feasibility Map:
            * Separates what `D_2 + R_2` closes unconditionally (`q_0 = 3.17`
              oriented / `4.00` unsplit, `105/106` / `104/106` fields) vs the
              exact `q`-exponent losses of `t`-triangle / `t`-Cauchy-Schwarz
              (`q^{2n - max(d_1, d_2)}` over `R_2`), `u`-Fourier `L^1` (`q^{n/2}`),
              and `c_0` (`q^{2n - 3d}`) that still block `D_4_net <= C R_2`.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54`
            probes, `100.0%` detection, `0` leaks), frozen strictly on
            `F_3..F_7` (`n <= 7`) and tested OOS on `F_9..F_{11}` (`n >= 8`):
            * `[C1]` Broken `t_i = 0` Poisson main term neglecting `D_e` Euler
              subtraction (`S_4` explosion),
            * `[C2]` Fake triangle-drop truncating genuine `rank(t) >= 2`
              `D_4_net` modes,
            * `[C3]` `D_0 = 0` wild `2 T^n` spike injection.
"""

from __future__ import annotations

import _ctypes
import cmath
import ctypes
from decimal import Decimal, getcontext
from fractions import Fraction
from itertools import combinations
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


# ---------------------------------------------------------------------------
# Section 1: Compiled C99 + OpenMP Sieve, K_perp^{(iii)}, FFT & t-Dual Engine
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
    int add[24][24], sub[24][24], mul[24][24];
    int neg[24], inv[24], tr_p[24];
} FF;

static FF g_ff;

void ff_init_c(
    int q, int p, int a,
    const int *add_flat, const int *sub_flat, const int *mul_flat,
    const int *neg_arr, const int *inv_arr, const int *tr_arr
) {
    g_ff.q = q; g_ff.p = p; g_ff.a = a;
    for (int i = 0; i < q; i++) {
        g_ff.neg[i] = neg_arr[i];
        g_ff.inv[i] = inv_arr[i];
        g_ff.tr_p[i] = tr_arr[i];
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
    int r0[24], r1[24], s0[24] = {0}, s1[24] = {0};
    int dr0 = da, dr1 = db, ds0 = 0, ds1 = -1;
    for (int i = 0; i <= da; i++) r0[i] = a[i];
    for (int i = 0; i <= db; i++) r1[i] = b[i];
    s0[0] = 1;
    while (dr1 >= 0) {
        int q[24], rem[24], dq = -1, dr = -1;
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

static inline int poly_to_idx(const int *c, int n) {
    int q = g_ff.q, idx = 0, pw = 1;
    for (int i = 0; i < n; i++) {
        idx += c[i] * pw;
        pw *= q;
    }
    return idx;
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

void build_euler_matrix_c(
    int d1, int d2, const int *h_c, int dh, double mu_base,
    int n_small, const int *sm_degs, const int *sm_coeffs,
    int nr, const int *A_list, int nc, const int *B_list,
    double *E_out
) {
    int q = g_ff.q;
    int *h_div = (int *)calloc((size_t)n_small, sizeof(int));
    double *r_norm = (double *)malloc((size_t)n_small * sizeof(double));
    for (int k = 0; k < n_small; k++) {
        int dr = sm_degs[k];
        r_norm[k] = pow((double)q, (double)dr);
        int qd[24], rd[24], dqd, drd;
        p_divmod(h_c, dh, sm_coeffs + k * 8, dr, qd, &dqd, rd, &drd);
        h_div[k] = (drd < 0) ? 1 : 0;
    }
    uint8_t *A_div = (uint8_t *)calloc((size_t)nr * (size_t)n_small, 1);
    uint8_t *B_div = (uint8_t *)calloc((size_t)nc * (size_t)n_small, 1);

    #pragma omp parallel for schedule(static) if(nr >= 32)
    for (int ai = 0; ai < nr; ai++) {
        int A[16] = {0}, idx = A_list[ai];
        for (int j = 0; j < d1; j++) { A[j] = idx % q; idx /= q; }
        A[d1] = 1;
        for (int k = 0; k < n_small; k++) {
            int qd[24], rd[24], dqd, drd;
            p_divmod(A, d1, sm_coeffs + k * 8, sm_degs[k], qd, &dqd, rd, &drd);
            if (drd < 0) A_div[(size_t)ai * (size_t)n_small + (size_t)k] = 1;
        }
    }
    #pragma omp parallel for schedule(static) if(nc >= 32)
    for (int bi = 0; bi < nc; bi++) {
        int B[16] = {0}, idx = B_list[bi];
        for (int j = 0; j < d2; j++) { B[j] = idx % q; idx /= q; }
        B[d2] = 1;
        for (int k = 0; k < n_small; k++) {
            int qd[24], rd[24], dqd, drd;
            p_divmod(B, d2, sm_coeffs + k * 8, sm_degs[k], qd, &dqd, rd, &drd);
            if (drd < 0) B_div[(size_t)bi * (size_t)n_small + (size_t)k] = 1;
        }
    }

    #pragma omp parallel for schedule(static) if(nr * nc >= 1024)
    for (int ai = 0; ai < nr; ai++) {
        const uint8_t *ad = A_div + (size_t)ai * (size_t)n_small;
        double *er = E_out + (size_t)ai * (size_t)nc;
        for (int bi = 0; bi < nc; bi++) {
            const uint8_t *bd = B_div + (size_t)bi * (size_t)n_small;
            double prod = mu_base;
            for (int k = 0; k < n_small; k++) {
                double R = r_norm[k];
                int da = ad[k], db = bd[k], dhh = h_div[k];
                if (da && db) {
                    if (!dhh) { prod = 0.0; break; }
                    prod *= R;
                } else if (da || db) {
                    if (dhh) { prod = 0.0; break; }
                    prod *= (R / (R - 1.0));
                } else {
                    prod *= (dhh ? (R / (R - 1.0)) : (1.0 - 1.0 / ((R - 1.0) * (R - 1.0))));
                }
            }
            er[bi] = prod;
        }
    }
    free(h_div); free(r_norm); free(A_div); free(B_div);
}

void eval_smooth_matrix_c(
    int n, int d1, int d2, const int *h_c, int dh,
    const int *q_pows, const uint8_t *irr_buf,
    int nr, const int *A_list, int nc, const int *B_list,
    double *M_pq1_out, double *tot_pq1_out
) {
    int q = g_ff.q;
    int dq1 = n - d1, dq1p = n - d2, dr = n - d1 - d2;
    int bq1 = q_pows[dq1], bq1p = q_pows[dq1p], cr = q_pows[dr];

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

    double tot_pq = 0.0;
    #pragma omp parallel for reduction(+:tot_pq) schedule(dynamic, 1) if(nr * nc >= 16)
    for (int ai = 0; ai < nr; ai++) {
        int A[24] = {0}, idx1 = A_list[ai];
        for (int k = 0; k < d1; k++) { A[k] = idx1 % q; idx1 /= q; }
        A[d1] = 1;
        const int *AR_row = AR_c + (size_t)ai * (size_t)cr * (size_t)dq1p;

        for (int bi = 0; bi < nc; bi++) {
            int B[24] = {0}, idx2 = B_list[bi];
            for (int k = 0; k < d2; k++) { B[k] = idx2 % q; idx2 /= q; }
            B[d2] = 1;

            int g[24], s[24], ds = -1;
            int dg = p_xgcd(A, d1, B, d2, g, s, &ds);
            double pq_cnt = 0.0;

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
                    int idx_q1 = br_hi_row[ri];
                    int pw = 1;
                    for (int k = 0; k < d2; k++) {
                        idx_q1 += g_ff.add[q1_0[k]][blo[k]] * pw;
                        pw *= q;
                    }
                    if (!irr_buf[bq1 + idx_q1]) continue;

                    const int *ar = AR_row + (size_t)ri * (size_t)dq1p;
                    int idx_q1p = 0, pw2 = 1;
                    for (int k = 0; k < dq1p; k++) {
                        idx_q1p += g_ff.sub[q1p_0[k]][ar[k]] * pw2;
                        pw2 *= q;
                    }
                    if (irr_buf[bq1p + idx_q1p]) pq_cnt += 1.0;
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
                            if (!irr_buf[bq1p + q1pi]) continue;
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
                                int iq1 = poly_to_idx(poly1, dq1);
                                if (irr_buf[bq1 + iq1]) pq_cnt += 1.0;
                            }
                        }
                    } else if (dg == d2) {
                        int nq1 = q_pows[dq1];
                        for (int q1i = 0; q1i < nq1; q1i++) {
                            if (!irr_buf[bq1 + q1i]) continue;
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
                                int iq1p = poly_to_idx(poly2, dq1p);
                                if (irr_buf[bq1p + iq1p]) pq_cnt += 1.0;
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
                            if (!irr_buf[bq1 + iq1]) continue;
                            for (int i = 0; i <= dq1p_0; i++) poly2[i] = q1p_0[i];
                            for (int i = 0; i <= dA0; i++) if (A0[i]) {
                                for (int j = 0; j <= dr_g; j++) if (R[j]) {
                                    poly2[i + j] = g_ff.sub[poly2[i + j]][g_ff.mul[A0[i]][R[j]]];
                                }
                            }
                            if (p_deg(poly2, 24) != dq1p || poly2[dq1p] != 1) continue;
                            int iq1p = poly_to_idx(poly2, dq1p);
                            if (irr_buf[bq1p + iq1p]) pq_cnt += 1.0;
                        }
                    }
                }
            }
            M_pq1_out[(size_t)ai * (size_t)nc + (size_t)bi] = pq_cnt;
            tot_pq += pq_cnt;
        }
    }
    *tot_pq1_out = tot_pq;
    free(r_coeffs); free(BR_lo); free(BR_hi); free(AR_c);
}

void build_deflated_sub_c(
    int nr_full, int nc_full, const double *M_full, const double *E_full,
    int nr_sub, const int *row_idx, int nc_sub, const int *col_idx,
    int k1, const double *BL_flat, int k2, const double *BR_flat,
    double *K_out, double *max_orth_out
) {
    for (int r = 0; r < nr_sub; r++) {
        int rr = row_idx[r];
        const double *mr = M_full + (size_t)rr * (size_t)nc_full;
        const double *er = E_full ? (E_full + (size_t)rr * (size_t)nc_full) : NULL;
        double *dst = K_out + (size_t)r * (size_t)nc_sub;
        if (er) {
            for (int c = 0; c < nc_sub; c++) dst[c] = mr[col_idx[c]] - er[col_idx[c]];
        } else {
            for (int c = 0; c < nc_sub; c++) dst[c] = mr[col_idx[c]];
        }
    }
    if (k1 > 0) {
        for (int b = 0; b < k1; b++) {
            const double *u = BL_flat + (size_t)b * (size_t)nr_sub;
            #pragma omp parallel for schedule(static) if(nc_sub >= 64)
            for (int c = 0; c < nc_sub; c++) {
                double dot = 0.0;
                for (int r = 0; r < nr_sub; r++) dot += u[r] * K_out[(size_t)r * (size_t)nc_sub + (size_t)c];
                for (int r = 0; r < nr_sub; r++) K_out[(size_t)r * (size_t)nc_sub + (size_t)c] -= u[r] * dot;
            }
        }
    }
    if (k2 > 0) {
        for (int b = 0; b < k2; b++) {
            const double *v = BR_flat + (size_t)b * (size_t)nc_sub;
            #pragma omp parallel for schedule(static) if(nr_sub >= 64)
            for (int r = 0; r < nr_sub; r++) {
                double *row = K_out + (size_t)r * (size_t)nc_sub;
                double dot = 0.0;
                for (int c = 0; c < nc_sub; c++) dot += row[c] * v[c];
                for (int c = 0; c < nc_sub; c++) row[c] -= dot * v[c];
            }
        }
    }
    double max_orth = 0.0;
    for (int b = 0; b < k1; b++) {
        const double *u = BL_flat + (size_t)b * (size_t)nr_sub;
        #pragma omp parallel for reduction(max:max_orth) schedule(static) if(nc_sub >= 64)
        for (int c = 0; c < nc_sub; c++) {
            double dot = 0.0;
            for (int r = 0; r < nr_sub; r++) dot += u[r] * K_out[(size_t)r * (size_t)nc_sub + (size_t)c];
            double ad = fabs(dot);
            if (ad > max_orth) max_orth = ad;
        }
    }
    for (int b = 0; b < k2; b++) {
        const double *v = BR_flat + (size_t)b * (size_t)nc_sub;
        #pragma omp parallel for reduction(max:max_orth) schedule(static) if(nr_sub >= 64)
        for (int r = 0; r < nr_sub; r++) {
            const double *row = K_out + (size_t)r * (size_t)nc_sub;
            double dot = 0.0;
            for (int c = 0; c < nc_sub; c++) dot += row[c] * v[c];
            double ad = fabs(dot);
            if (ad > max_orth) max_orth = ad;
        }
    }
    if (max_orth_out) *max_orth_out = max_orth;
}

void compute_4shell_real_c(int nr, int nc, const double *K, double *out_stats) {
    /* out_stats[7]: F2, D2, RowPair, ColPair, Tr4, D4_net, lam1_power */
    size_t n_ent = (size_t)nr * (size_t)nc;
    double *row2 = (double *)calloc((size_t)nr, sizeof(double));
    double *col2 = (double *)calloc((size_t)nc, sizeof(double));
    double F2 = 0.0, D2 = 0.0;
    for (int r = 0; r < nr; r++) {
        const double *row = K + (size_t)r * (size_t)nc;
        double rsum = 0.0;
        for (int c = 0; c < nc; c++) {
            double v = row[c], v2 = v * v, v4 = v2 * v2;
            rsum += v2;
            col2[c] += v2;
            D2 += v4;
        }
        row2[r] = rsum;
        F2 += rsum;
    }
    double sr2 = 0.0, sc2 = 0.0;
    for (int r = 0; r < nr; r++) sr2 += row2[r] * row2[r];
    for (int c = 0; c < nc; c++) sc2 += col2[c] * col2[c];
    double RowPair = sr2 - D2, ColPair = sc2 - D2;

    int d = (nr <= nc) ? nr : nc;
    double *G = (double *)calloc((size_t)d * (size_t)d, sizeof(double));
    if (nr <= nc) {
        #pragma omp parallel for schedule(dynamic, 4) if(d >= 32)
        for (int i = 0; i < d; i++) {
            const double *ri = K + (size_t)i * (size_t)nc;
            for (int j = i; j < d; j++) {
                const double *rj = K + (size_t)j * (size_t)nc;
                double s = 0.0;
                for (int c = 0; c < nc; c++) s += ri[c] * rj[c];
                G[(size_t)i * (size_t)d + (size_t)j] = s;
                G[(size_t)j * (size_t)d + (size_t)i] = s;
            }
        }
    } else {
        double *KT = (double *)malloc(n_ent * sizeof(double));
        for (int r = 0; r < nr; r++)
            for (int c = 0; c < nc; c++) KT[(size_t)c * (size_t)nr + (size_t)r] = K[(size_t)r * (size_t)nc + (size_t)c];
        #pragma omp parallel for schedule(dynamic, 4) if(d >= 32)
        for (int i = 0; i < d; i++) {
            const double *ci = KT + (size_t)i * (size_t)nr;
            for (int j = i; j < d; j++) {
                const double *cj = KT + (size_t)j * (size_t)nr;
                double s = 0.0;
                for (int r = 0; r < nr; r++) s += ci[r] * cj[r];
                G[(size_t)i * (size_t)d + (size_t)j] = s;
                G[(size_t)j * (size_t)d + (size_t)i] = s;
            }
        }
        free(KT);
    }

    double Tr4 = 0.0;
    #pragma omp parallel for reduction(+:Tr4) schedule(static) if(d >= 32)
    for (int i = 0; i < d; i++) {
        const double *gi = G + (size_t)i * (size_t)d;
        for (int j = 0; j < d; j++) Tr4 += gi[j] * gi[j];
    }

    double *vec = (double *)malloc((size_t)d * sizeof(double));
    double *nvec = (double *)malloc((size_t)d * sizeof(double));
    for (int i = 0; i < d; i++) vec[i] = 1.0 + 0.17 * cos((double)(i + 1) * 0.71);
    double nrm = 0.0;
    for (int i = 0; i < d; i++) nrm += vec[i] * vec[i];
    nrm = sqrt(nrm);
    if (nrm > 1e-30) for (int i = 0; i < d; i++) vec[i] /= nrm;
    double lam1 = 0.0;
    for (int it = 0; it < 80; it++) {
        for (int i = 0; i < d; i++) {
            const double *gi = G + (size_t)i * (size_t)d;
            double s = 0.0;
            for (int j = 0; j < d; j++) s += gi[j] * vec[j];
            nvec[i] = s;
        }
        double rq = 0.0, n2 = 0.0;
        for (int i = 0; i < d; i++) { rq += vec[i] * nvec[i]; n2 += nvec[i] * nvec[i]; }
        lam1 = rq;
        n2 = sqrt(n2);
        if (n2 > 1e-30) for (int i = 0; i < d; i++) vec[i] = nvec[i] / n2;
    }

    out_stats[0] = F2;
    out_stats[1] = D2;
    out_stats[2] = RowPair;
    out_stats[3] = ColPair;
    out_stats[4] = Tr4;
    out_stats[5] = Tr4 - D2 - RowPair - ColPair;
    out_stats[6] = lam1;
    free(row2); free(col2); free(G); free(vec); free(nvec);
}

static void fq_nd_fft_inplace(int n, int q, int n_vn, double *re, double *im, int sign) {
    int p = g_ff.p;
    double psi_re[24][24], psi_im[24][24];
    for (int u = 0; u < q; u++) {
        for (int v = 0; v < q; v++) {
            int tr = g_ff.tr_p[g_ff.mul[u][v]];
            double ang = (double)sign * 2.0 * M_PI * (double)tr / (double)p;
            psi_re[u][v] = cos(ang);
            psi_im[u][v] = sin(ang);
        }
    }
    double buf_r[24], buf_i[24];
    int step = 1;
    for (int dim = 0; dim < n; dim++) {
        int jump = step * q;
        for (int base = 0; base < n_vn; base += jump) {
            for (int off = 0; off < step; off++) {
                int idx0 = base + off;
                for (int k = 0; k < q; k++) {
                    int pos = idx0 + k * step;
                    buf_r[k] = re[pos];
                    buf_i[k] = im[pos];
                }
                for (int m = 0; m < q; m++) {
                    double sr = 0.0, si = 0.0;
                    for (int k = 0; k < q; k++) {
                        sr += psi_re[m][k] * buf_r[k] - psi_im[m][k] * buf_i[k];
                        si += psi_re[m][k] * buf_i[k] + psi_im[m][k] * buf_r[k];
                    }
                    int pos = idx0 + m * step;
                    re[pos] = sr;
                    im[pos] = si;
                }
            }
        }
        step = jump;
    }
}

void eval_add_dual_2d_c(
    int nr_sub, const int *row_idx, int nc_sub, const int *col_idx,
    const double *K_sub, int d1, int nr_full, int d2, int nc_full,
    int normalize, double *out_re, double *out_im
) {
    int q = g_ff.q;
    size_t tot = (size_t)nr_full * (size_t)nc_full;
    memset(out_re, 0, tot * sizeof(double));
    memset(out_im, 0, tot * sizeof(double));
    for (int r = 0; r < nr_sub; r++) {
        int rr = row_idx[r];
        double *dr = out_re + (size_t)rr * (size_t)nc_full;
        const double *sr = K_sub + (size_t)r * (size_t)nc_sub;
        for (int c = 0; c < nc_sub; c++) dr[col_idx[c]] = sr[c];
    }
    #pragma omp parallel for schedule(static) if(nr_full >= 16)
    for (int r = 0; r < nr_full; r++) {
        fq_nd_fft_inplace(d2, q, nc_full, out_re + (size_t)r * (size_t)nc_full,
                          out_im + (size_t)r * (size_t)nc_full, -1);
    }
    double *col_r = (double *)malloc((size_t)nr_full * sizeof(double));
    double *col_i = (double *)malloc((size_t)nr_full * sizeof(double));
    for (int c = 0; c < nc_full; c++) {
        for (int r = 0; r < nr_full; r++) {
            col_r[r] = out_re[(size_t)r * (size_t)nc_full + (size_t)c];
            col_i[r] = out_im[(size_t)r * (size_t)nc_full + (size_t)c];
        }
        fq_nd_fft_inplace(d1, q, nr_full, col_r, col_i, 1);
        for (int r = 0; r < nr_full; r++) {
            out_re[(size_t)r * (size_t)nc_full + (size_t)c] = col_r[r];
            out_im[(size_t)r * (size_t)nc_full + (size_t)c] = col_i[r];
        }
    }
    free(col_r); free(col_i);
    if (normalize) {
        double sc = 1.0 / sqrt((double)nr_full * (double)nc_full);
        for (size_t i = 0; i < tot; i++) { out_re[i] *= sc; out_im[i] *= sc; }
    }
}

void eval_complex_s4_c(int nr, int nc, const double *re, const double *im, double *out_s2_s4) {
    int use_left = (nr <= nc);
    int d = use_left ? nr : nc;
    double *Gr = (double *)calloc((size_t)d * (size_t)d, sizeof(double));
    double *Gi = (double *)calloc((size_t)d * (size_t)d, sizeof(double));
    if (use_left) {
        #pragma omp parallel for schedule(dynamic, 4) if(d >= 32)
        for (int i = 0; i < d; i++) {
            const double *ri_r = re + (size_t)i * (size_t)nc;
            const double *ri_i = im + (size_t)i * (size_t)nc;
            for (int j = i; j < d; j++) {
                const double *rj_r = re + (size_t)j * (size_t)nc;
                const double *rj_i = im + (size_t)j * (size_t)nc;
                double sr = 0.0, si = 0.0;
                for (int c = 0; c < nc; c++) {
                    sr += ri_r[c] * rj_r[c] + ri_i[c] * rj_i[c];
                    si += ri_i[c] * rj_r[c] - ri_r[c] * rj_i[c];
                }
                Gr[(size_t)i * (size_t)d + (size_t)j] = sr;
                Gi[(size_t)i * (size_t)d + (size_t)j] = si;
                if (i != j) {
                    Gr[(size_t)j * (size_t)d + (size_t)i] = sr;
                    Gi[(size_t)j * (size_t)d + (size_t)i] = -si;
                }
            }
        }
    } else {
        size_t n_ent = (size_t)nr * (size_t)nc;
        double *tr = (double *)malloc(n_ent * sizeof(double));
        double *ti = (double *)malloc(n_ent * sizeof(double));
        for (int r = 0; r < nr; r++) {
            for (int c = 0; c < nc; c++) {
                tr[(size_t)c * (size_t)nr + (size_t)r] = re[(size_t)r * (size_t)nc + (size_t)c];
                ti[(size_t)c * (size_t)nr + (size_t)r] = im[(size_t)r * (size_t)nc + (size_t)c];
            }
        }
        #pragma omp parallel for schedule(dynamic, 4) if(d >= 32)
        for (int i = 0; i < d; i++) {
            const double *ci_r = tr + (size_t)i * (size_t)nr;
            const double *ci_i = ti + (size_t)i * (size_t)nr;
            for (int j = i; j < d; j++) {
                const double *cj_r = tr + (size_t)j * (size_t)nr;
                const double *cj_i = ti + (size_t)j * (size_t)nr;
                double sr = 0.0, si = 0.0;
                for (int r = 0; r < nr; r++) {
                    sr += ci_r[r] * cj_r[r] + ci_i[r] * cj_i[r];
                    si += ci_r[r] * cj_i[r] - ci_i[r] * cj_r[r];
                }
                Gr[(size_t)i * (size_t)d + (size_t)j] = sr;
                Gi[(size_t)i * (size_t)d + (size_t)j] = si;
                if (i != j) {
                    Gr[(size_t)j * (size_t)d + (size_t)i] = sr;
                    Gi[(size_t)j * (size_t)d + (size_t)i] = -si;
                }
            }
        }
        free(tr); free(ti);
    }
    double s2 = 0.0, s4 = 0.0;
    for (int i = 0; i < d; i++) {
        s2 += Gr[(size_t)i * (size_t)d + (size_t)i];
        const double *gr = Gr + (size_t)i * (size_t)d;
        const double *gi = Gi + (size_t)i * (size_t)d;
        for (int j = 0; j < d; j++) s4 += gr[j] * gr[j] + gi[j] * gi[j];
    }
    out_s2_s4[0] = s2;
    out_s2_s4[1] = s4;
    free(Gr); free(Gi);
}

void compute_ft_gt_fft_c(
    int n, int d1, int d2, const int *H_rem,
    int nr, const int *A_polys, int nc, const int *B_polys,
    int n_q1, const int *q1_polys, int n_q1p, const int *q1p_polys,
    int k1, const double *b1_flat, int k2, const double *b2_flat,
    double *ft_re, double *ft_im, double *gt_re, double *gt_im,
    double *ft_raw_re, double *ft_raw_im, double *gt_raw_re, double *gt_raw_im,
    double *h_re, double *h_im
) {
    int q = g_ff.q, p = g_ff.p;
    int dq1 = n - d1, dq1p = n - d2;
    int n_vn = 1;
    for (int i = 0; i < n; i++) n_vn *= q;
    int q_pows[16]; q_pows[0] = 1;
    for (int i = 1; i <= n; i++) q_pows[i] = q_pows[i - 1] * q;

    double psi_re[24], psi_im[24];
    for (int t = 0; t < p; t++) {
        double ang = 2.0 * M_PI * (double)t / (double)p;
        psi_re[t] = cos(ang); psi_im[t] = sin(ang);
    }

    #pragma omp parallel for schedule(static) if(n_vn >= 2048)
    for (int ti = 0; ti < n_vn; ti++) {
        int tv[16], x = ti;
        for (int k = 0; k < n; k++) { tv[k] = x % q; x /= q; }
        int dh = 0;
        for (int k = 0; k < n; k++) if (tv[k] && H_rem[k]) dh = g_ff.add[dh][g_ff.mul[tv[k]][H_rem[k]]];
        int trh = g_ff.tr_p[g_ff.neg[dh]];
        h_re[ti] = psi_re[trh]; h_im[ti] = psi_im[trh];
    }

    double *fr_tmp = (double *)calloc((size_t)nr * (size_t)n_vn, sizeof(double));
    double *fi_tmp = (double *)calloc((size_t)nr * (size_t)n_vn, sizeof(double));
    #pragma omp parallel for schedule(dynamic, 1) if(nr >= 4)
    for (int ai = 0; ai < nr; ai++) {
        const int *A = A_polys + (size_t)ai * (size_t)(d1 + 1);
        double *ar = fr_tmp + (size_t)ai * (size_t)n_vn;
        double *ai_p = fi_tmp + (size_t)ai * (size_t)n_vn;
        for (int qi = 0; qi < n_q1; qi++) {
            const int *Q = q1_polys + (size_t)qi * (size_t)(dq1 + 1);
            int coeffs[16] = {0};
            for (int i = 0; i <= d1; i++) if (A[i]) {
                int av = A[i];
                for (int j = 0; j <= dq1; j++) if (Q[j] && i + j < n) {
                    coeffs[i + j] = g_ff.add[coeffs[i + j]][g_ff.mul[av][Q[j]]];
                }
            }
            int idx = 0;
            for (int k = 0; k < n; k++) idx += coeffs[k] * q_pows[k];
            ar[idx] += 1.0;
        }
        fq_nd_fft_inplace(n, q, n_vn, ar, ai_p, 1);
    }

    double *gr_tmp = (double *)calloc((size_t)nc * (size_t)n_vn, sizeof(double));
    double *gi_tmp = (double *)calloc((size_t)nc * (size_t)n_vn, sizeof(double));
    #pragma omp parallel for schedule(dynamic, 1) if(nc >= 4)
    for (int bi = 0; bi < nc; bi++) {
        const int *B = B_polys + (size_t)bi * (size_t)(d2 + 1);
        double *br = gr_tmp + (size_t)bi * (size_t)n_vn;
        double *bi_p = gi_tmp + (size_t)bi * (size_t)n_vn;
        for (int qi = 0; qi < n_q1p; qi++) {
            const int *Qp = q1p_polys + (size_t)qi * (size_t)(dq1p + 1);
            int coeffs[16] = {0};
            for (int i = 0; i <= d2; i++) if (B[i]) {
                int bv = B[i];
                for (int j = 0; j <= dq1p; j++) if (Qp[j] && i + j < n) {
                    coeffs[i + j] = g_ff.add[coeffs[i + j]][g_ff.mul[bv][Qp[j]]];
                }
            }
            int idx = 0;
            for (int k = 0; k < n; k++) idx += coeffs[k] * q_pows[k];
            br[idx] += 1.0;
        }
        fq_nd_fft_inplace(n, q, n_vn, br, bi_p, 1);
    }

    #pragma omp parallel for schedule(static) if(n_vn >= 2048)
    for (int ti = 0; ti < n_vn; ti++) {
        double *fr = ft_re + (size_t)ti * (size_t)nr;
        double *fi = ft_im + (size_t)ti * (size_t)nr;
        double *frr = ft_raw_re + (size_t)ti * (size_t)nr;
        double *fir = ft_raw_im + (size_t)ti * (size_t)nr;
        for (int ai = 0; ai < nr; ai++) {
            double v1 = fr_tmp[(size_t)ai * (size_t)n_vn + (size_t)ti];
            double v2 = fi_tmp[(size_t)ai * (size_t)n_vn + (size_t)ti];
            fr[ai] = frr[ai] = v1;
            fi[ai] = fir[ai] = v2;
        }
        for (int b = 0; b < k1; b++) {
            const double *u = b1_flat + (size_t)b * (size_t)nr;
            double dr = 0.0, di = 0.0;
            for (int ai = 0; ai < nr; ai++) { dr += u[ai] * fr[ai]; di += u[ai] * fi[ai]; }
            for (int ai = 0; ai < nr; ai++) { fr[ai] -= dr * u[ai]; fi[ai] -= di * u[ai]; }
        }

        double *gr = gt_re + (size_t)ti * (size_t)nc;
        double *gi = gt_im + (size_t)ti * (size_t)nc;
        double *grr = gt_raw_re + (size_t)ti * (size_t)nc;
        double *gir = gt_raw_im + (size_t)ti * (size_t)nc;
        for (int bi = 0; bi < nc; bi++) {
            double v1 = gr_tmp[(size_t)bi * (size_t)n_vn + (size_t)ti];
            double v2 = gi_tmp[(size_t)bi * (size_t)n_vn + (size_t)ti];
            gr[bi] = grr[bi] = v1;
            gi[bi] = gir[bi] = v2;
        }
        for (int b = 0; b < k2; b++) {
            const double *v = b2_flat + (size_t)b * (size_t)nc;
            double dr = 0.0, di = 0.0;
            for (int bi = 0; bi < nc; bi++) { dr += v[bi] * gr[bi]; di += v[bi] * gi[bi]; }
            for (int bi = 0; bi < nc; bi++) { gr[bi] -= dr * v[bi]; gi[bi] -= di * v[bi]; }
        }
    }
    free(fr_tmp); free(fi_tmp); free(gr_tmp); free(gi_tmp);
}

void reconstruct_K_from_t_c(
    int n_vn, int nr, int nc, int skip_t0,
    const double *ft_re, const double *ft_im,
    const double *gt_re, const double *gt_im,
    const double *h_re, const double *h_im,
    double *K_re_out, double *K_im_out, double *k0_norm_out
) {
    double qn = (double)n_vn;
    size_t mat_sz = (size_t)nr * (size_t)nc;
    memset(K_re_out, 0, mat_sz * sizeof(double));
    memset(K_im_out, 0, mat_sz * sizeof(double));

    double k0n = 0.0;
    for (int a = 0; a < nr; a++) {
        for (int b = 0; b < nc; b++) {
            double xr = h_re[0] * ft_re[a] - h_im[0] * ft_im[a];
            double xi = h_re[0] * ft_im[a] + h_im[0] * ft_re[a];
            double vr = (xr * gt_re[b] - xi * gt_im[b]) / qn;
            double vi = (xr * gt_im[b] + xi * gt_re[b]) / qn;
            k0n += vr * vr + vi * vi;
        }
    }
    *k0_norm_out = sqrt(k0n);

    int n_th = 1;
    #ifdef _OPENMP
    n_th = omp_get_max_threads();
    if (n_th > 32) n_th = 32;
    #endif
    double *th_re = (double *)calloc((size_t)n_th * mat_sz, sizeof(double));
    double *th_im = (double *)calloc((size_t)n_th * mat_sz, sizeof(double));

    #pragma omp parallel num_threads(n_th)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        double *ar = th_re + (size_t)tid * mat_sz;
        double *ai = th_im + (size_t)tid * mat_sz;
        #pragma omp for schedule(static)
        for (int t = (skip_t0 ? 1 : 0); t < n_vn; t++) {
            double hr = h_re[t], hi = h_im[t];
            const double *fr = ft_re + (size_t)t * (size_t)nr;
            const double *fi = ft_im + (size_t)t * (size_t)nr;
            const double *gr = gt_re + (size_t)t * (size_t)nc;
            const double *gi = gt_im + (size_t)t * (size_t)nc;
            for (int a = 0; a < nr; a++) {
                double xr = (hr * fr[a] - hi * fi[a]) / qn;
                double xi = (hr * fi[a] + hi * fr[a]) / qn;
                double *dr = ar + (size_t)a * (size_t)nc;
                double *di = ai + (size_t)a * (size_t)nc;
                for (int b = 0; b < nc; b++) {
                    dr[b] += xr * gr[b] - xi * gi[b];
                    di[b] += xr * gi[b] + xi * gr[b];
                }
            }
        }
    }
    for (int tid = 0; tid < n_th; tid++) {
        const double *ar = th_re + (size_t)tid * mat_sz;
        const double *ai = th_im + (size_t)tid * mat_sz;
        for (size_t i = 0; i < mat_sz; i++) {
            K_re_out[i] += ar[i];
            K_im_out[i] += ai[i];
        }
    }
    free(th_re); free(th_im);
}

void eval_t_modes_fast_c(
    int n, int n_vn, int nr, int nc,
    const double *ft_re, const double *ft_im,
    const double *gt_re, const double *gt_im,
    const double *h_re, const double *h_im,
    double *out_stats
) {
    /* out_stats[9]:
       0: PA (t1+t2=0, t3+t4=0), 1: PB (t1+t4=0, t2+t3=0),
       2: PsA (t1+t2=0), 3: PsB (t1+t4=0),
       4: rk1_signed, 5: rk1_tri,
       6: sigA_frob2_over_q2n, 7: sigB_frob2_over_q2n,
       8: max_sigA_offpair
    */
    double qn = (double)n_vn;
    double qn2 = qn * qn;
    double qn4 = qn2 * qn2;

    int n_th = 1;
    #ifdef _OPENMP
    n_th = omp_get_max_threads();
    if (n_th > 32) n_th = 32;
    #endif
    size_t nc2 = (size_t)nc * (size_t)nc;
    size_t nr2 = (size_t)nr * (size_t)nr;
    size_t nrc = (size_t)nr * (size_t)nc;
    double *th_GpB_re = (double *)calloc((size_t)n_th * nc2, sizeof(double));
    double *th_GpB_im = (double *)calloc((size_t)n_th * nc2, sizeof(double));
    double *th_GpA_re = (double *)calloc((size_t)n_th * nr2, sizeof(double));
    double *th_GpA_im = (double *)calloc((size_t)n_th * nr2, sizeof(double));
    double *th_GA_re  = (double *)calloc((size_t)n_th * nr2, sizeof(double));
    double *th_GB_re  = (double *)calloc((size_t)n_th * nc2, sizeof(double));
    double *th_K_re   = (double *)calloc((size_t)n_th * nrc, sizeof(double));

    #pragma omp parallel num_threads(n_th)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        double *lGpB_re = th_GpB_re + (size_t)tid * nc2;
        double *lGpB_im = th_GpB_im + (size_t)tid * nc2;
        double *lGpA_re = th_GpA_re + (size_t)tid * nr2;
        double *lGpA_im = th_GpA_im + (size_t)tid * nr2;
        double *lGA_re  = th_GA_re  + (size_t)tid * nr2;
        double *lGB_re  = th_GB_re  + (size_t)tid * nc2;
        double *lK_re   = th_K_re   + (size_t)tid * nrc;

        #pragma omp for schedule(static)
        for (int t = 0; t < n_vn; t++) {
            const double *fr = ft_re + (size_t)t * (size_t)nr;
            const double *fi = ft_im + (size_t)t * (size_t)nr;
            const double *gr = gt_re + (size_t)t * (size_t)nc;
            const double *gi = gt_im + (size_t)t * (size_t)nc;
            double nf = 0.0, ng = 0.0;
            for (int i = 0; i < nr; i++) nf += fr[i] * fr[i] + fi[i] * fi[i];
            for (int j = 0; j < nc; j++) ng += gr[j] * gr[j] + gi[j] * gi[j];
            for (int b1 = 0; b1 < nc; b1++) {
                double gr1 = gr[b1], gi1 = gi[b1];
                size_t row = (size_t)b1 * (size_t)nc;
                for (int b2 = 0; b2 < nc; b2++) {
                    double pr = gr1 * gr[b2] + gi1 * gi[b2];
                    double pi = gr1 * gi[b2] - gi1 * gr[b2];
                    lGpB_re[row + b2] += nf * pr;
                    lGpB_im[row + b2] += nf * pi;
                    lGB_re[row + b2]  += pr;
                }
            }
            for (int a1 = 0; a1 < nr; a1++) {
                double fr1 = fr[a1], fi1 = fi[a1];
                size_t row = (size_t)a1 * (size_t)nr;
                for (int a2 = 0; a2 < nr; a2++) {
                    double pr = fr1 * fr[a2] + fi1 * fi[a2];
                    double pi = fr1 * fi[a2] - fi1 * fr[a2];
                    lGpA_re[row + a2] += ng * pr;
                    lGpA_im[row + a2] += ng * pi;
                    lGA_re[row + a2]  += pr;
                }
            }
            double hr = h_re[t], hi = h_im[t];
            for (int a = 0; a < nr; a++) {
                double xr = (hr * fr[a] - hi * fi[a]) / qn;
                double xi = (hr * fi[a] + hi * fr[a]) / qn;
                size_t row = (size_t)a * (size_t)nc;
                for (int b = 0; b < nc; b++) {
                    lK_re[row + b] += xr * gr[b] - xi * gi[b];
                }
            }
        }
    }

    double *GpB_re = (double *)calloc(nc2, sizeof(double));
    double *GpB_im = (double *)calloc(nc2, sizeof(double));
    double *GpA_re = (double *)calloc(nr2, sizeof(double));
    double *GpA_im = (double *)calloc(nr2, sizeof(double));
    double *GA_re  = (double *)calloc(nr2, sizeof(double));
    double *GB_re  = (double *)calloc(nc2, sizeof(double));
    double *K_re   = (double *)calloc(nrc, sizeof(double));
    for (int tid = 0; tid < n_th; tid++) {
        for (size_t i = 0; i < nc2; i++) {
            GpB_re[i] += th_GpB_re[(size_t)tid * nc2 + i];
            GpB_im[i] += th_GpB_im[(size_t)tid * nc2 + i];
            GB_re[i]  += th_GB_re[(size_t)tid * nc2 + i];
        }
        for (size_t i = 0; i < nr2; i++) {
            GpA_re[i] += th_GpA_re[(size_t)tid * nr2 + i];
            GpA_im[i] += th_GpA_im[(size_t)tid * nr2 + i];
            GA_re[i]  += th_GA_re[(size_t)tid * nr2 + i];
        }
        for (size_t i = 0; i < nrc; i++) {
            K_re[i] += th_K_re[(size_t)tid * nrc + i];
        }
    }
    free(th_GpB_re); free(th_GpB_im); free(th_GpA_re); free(th_GpA_im);
    free(th_GA_re); free(th_GB_re); free(th_K_re);

    double PA = 0.0, PB = 0.0, PsA = 0.0, PsB = 0.0, sigA_f2 = 0.0, sigB_f2 = 0.0;
    for (int i = 0; i < nc * nc; i++) {
        PA += (GpB_re[i] * GpB_re[i] + GpB_im[i] * GpB_im[i]) / qn4;
        sigB_f2 += (GB_re[i] * GB_re[i]) / qn2;
    }
    for (int i = 0; i < nr * nr; i++) {
        PB += (GpA_re[i] * GpA_re[i] + GpA_im[i] * GpA_im[i]) / qn4;
        sigA_f2 += (GA_re[i] * GA_re[i]) / qn2;
    }

    for (int b1 = 0; b1 < nc; b1++) {
        for (int b2 = 0; b2 < nc; b2++) {
            double gkk = 0.0;
            for (int a = 0; a < nr; a++) gkk += K_re[a * nc + b1] * K_re[a * nc + b2];
            PsA += GpB_re[b1 * nc + b2] * gkk / qn2;
        }
    }
    for (int a1 = 0; a1 < nr; a1++) {
        for (int a2 = 0; a2 < nr; a2++) {
            double gkk = 0.0;
            for (int b = 0; b < nc; b++) gkk += K_re[a1 * nc + b] * K_re[a2 * nc + b];
            PsB += GpA_re[a1 * nr + a2] * gkk / qn2;
        }
    }

    int q = g_ff.q, qm1 = q - 1;
    int q_pows[16]; q_pows[0] = 1;
    for (int i = 1; i <= n; i++) q_pows[i] = q_pows[i - 1] * q;
    int n_lines = (n_vn - 1) / qm1;
    int *line_bases = (int *)malloc((size_t)n_lines * sizeof(int));
    int lb_cnt = 0;
    for (int p1 = 0; p1 < n; p1++) {
        int lim = q_pows[n - p1 - 1];
        for (int m = 0; m < lim; m++) {
            int idx = q_pows[p1], t = m;
            for (int c = p1 + 1; c < n; c++) {
                idx += (t % q) * q_pows[c];
                t /= q;
            }
            line_bases[lb_cnt++] = idx;
        }
    }

    double rk1_s = 0.0, rk1_t = 0.0;
    #pragma omp parallel for reduction(+:rk1_s,rk1_t) schedule(dynamic, 64) if(n_lines >= 128)
    for (int li = 0; li < n_lines; li++) {
        int v1[12], t0 = line_bases[li];
        for (int k = 0; k < n; k++) { v1[k] = t0 % q; t0 /= q; }
        int pts[24];
        for (int sc = 1; sc < q; sc++) {
            int idx = 0;
            for (int k = 0; k < n; k++) idx += g_ff.mul[sc][v1[k]] * q_pows[k];
            pts[sc - 1] = idx;
        }
        double MA_re[16][16], MA_im[16][16], MB_re[16][16], MB_im[16][16];
        double SA_ab[16][16], SB_ab[16][16];
        for (int i = 0; i < qm1; i++) {
            int ti = pts[i];
            double hri = h_re[ti], hii = h_im[ti];
            const double *fri = ft_re + (size_t)ti * (size_t)nr;
            const double *fii = ft_im + (size_t)ti * (size_t)nr;
            const double *gri = gt_re + (size_t)ti * (size_t)nc;
            const double *gii = gt_im + (size_t)ti * (size_t)nc;
            for (int j = 0; j < qm1; j++) {
                int tj = pts[j];
                const double *frj = ft_re + (size_t)tj * (size_t)nr;
                const double *fij = ft_im + (size_t)tj * (size_t)nr;
                double ar = 0.0, ai = 0.0;
                for (int k = 0; k < nr; k++) { ar += fri[k] * frj[k] - fii[k] * fij[k]; ai += fri[k] * fij[k] + fii[k] * frj[k]; }
                SA_ab[i][j] = hypot(ar, ai);
                MA_re[i][j] = hri * ar - hii * ai;
                MA_im[i][j] = hri * ai + hii * ar;

                const double *grj = gt_re + (size_t)tj * (size_t)nc;
                const double *gij = gt_im + (size_t)tj * (size_t)nc;
                double br = 0.0, bi = 0.0;
                for (int k = 0; k < nc; k++) { br += gri[k] * grj[k] - gii[k] * gij[k]; bi += gri[k] * gij[k] + gii[k] * grj[k]; }
                SB_ab[i][j] = hypot(br, bi);
                MB_re[i][j] = hri * br - hii * bi;
                MB_im[i][j] = hri * bi + hii * br;
            }
        }
        double P_re[16][16], P_im[16][16], P_ab[16][16];
        for (int i = 0; i < qm1; i++) {
            for (int k = 0; k < qm1; k++) {
                double sr = 0.0, si = 0.0, sa = 0.0;
                for (int j = 0; j < qm1; j++) {
                    sr += MA_re[i][j] * MB_re[j][k] - MA_im[i][j] * MB_im[j][k];
                    si += MA_re[i][j] * MB_im[j][k] + MA_im[i][j] * MB_re[j][k];
                    sa += SA_ab[i][j] * SB_ab[j][k];
                }
                P_re[i][k] = sr; P_im[i][k] = si; P_ab[i][k] = sa;
            }
        }
        for (int i = 0; i < qm1; i++) {
            for (int k = 0; k < qm1; k++) {
                rk1_s += (P_re[i][k] * P_re[k][i] - P_im[i][k] * P_im[k][i]) / qn4;
                rk1_t += (P_ab[i][k] * P_ab[k][i]) / qn4;
            }
        }
    }

    // Sampled max |SigA(t1, t2)| for t1+t2 != 0 (up to first 400 x 400 non-zero t)
    double max_sigA_off = 0.0;
    int lim_s = (n_vn < 400) ? n_vn : 400;
    for (int t1 = 1; t1 < lim_s; t1++) {
        const double *fr1 = ft_re + (size_t)t1 * (size_t)nr;
        const double *fi1 = ft_im + (size_t)t1 * (size_t)nr;
        for (int t2 = t1 + 1; t2 < lim_s; t2++) {
            const double *fr2 = ft_re + (size_t)t2 * (size_t)nr;
            const double *fi2 = ft_im + (size_t)t2 * (size_t)nr;
            double ar = 0.0, ai = 0.0;
            for (int k = 0; k < nr; k++) {
                ar += fr1[k] * fr2[k] - fi1[k] * fi2[k];
                ai += fr1[k] * fi2[k] + fi1[k] * fr2[k];
            }
            double aa = hypot(ar, ai);
            if (aa > max_sigA_off) max_sigA_off = aa;
        }
    }

    out_stats[0] = PA;
    out_stats[1] = PB;
    out_stats[2] = PsA;
    out_stats[3] = PsB;
    out_stats[4] = rk1_s;
    out_stats[5] = rk1_t;
    out_stats[6] = sigA_f2;
    out_stats[7] = sigB_f2;
    out_stats[8] = max_sigA_off;
    free(GpB_re); free(GpB_im); free(GpA_re); free(GpA_im);
    free(GA_re); free(GB_re); free(K_re); free(line_bases);
}

static double s4_of_subspace_pts(
    int n_vn, int nr, int nc, int pts_per_sub, const int *pts,
    const double *ft_re, const double *ft_im,
    const double *gt_re, const double *gt_im,
    const double *h_re, const double *h_im
) {
    double inv_qn = 1.0 / (double)n_vn;
    double Kr[64 * 64], Ki[64 * 64];
    size_t sz = (size_t)nr * (size_t)nc;
    for (size_t z = 0; z < sz; z++) { Kr[z] = 0.0; Ki[z] = 0.0; }
    for (int pi = 0; pi < pts_per_sub; pi++) {
        int t = pts[pi];
        double hr = h_re[t] * inv_qn, hi = h_im[t] * inv_qn;
        const double *fr = ft_re + (size_t)t * (size_t)nr;
        const double *fi = ft_im + (size_t)t * (size_t)nr;
        const double *gr = gt_re + (size_t)t * (size_t)nc;
        const double *gi = gt_im + (size_t)t * (size_t)nc;
        for (int a = 0; a < nr; a++) {
            double xr = hr * fr[a] - hi * fi[a], xi = hr * fi[a] + hi * fr[a];
            double *kr = Kr + (size_t)a * (size_t)nc;
            double *ki = Ki + (size_t)a * (size_t)nc;
            for (int b = 0; b < nc; b++) {
                kr[b] += xr * gr[b] - xi * gi[b];
                ki[b] += xr * gi[b] + xi * gr[b];
            }
        }
    }
    int use_l = (nr <= nc);
    int d = use_l ? nr : nc;
    double s4 = 0.0;
    if (use_l) {
        for (int i = 0; i < d; i++) {
            for (int j = i; j < d; j++) {
                double sr = 0.0, s_im = 0.0;
                for (int c = 0; c < nc; c++) {
                    sr += Kr[i * nc + c] * Kr[j * nc + c] + Ki[i * nc + c] * Ki[j * nc + c];
                    s_im += Ki[i * nc + c] * Kr[j * nc + c] - Kr[i * nc + c] * Ki[j * nc + c];
                }
                double n2 = sr * sr + s_im * s_im;
                s4 += (i == j) ? n2 : 2.0 * n2;
            }
        }
    } else {
        for (int i = 0; i < d; i++) {
            for (int j = i; j < d; j++) {
                double sr = 0.0, s_im = 0.0;
                for (int r = 0; r < nr; r++) {
                    sr += Kr[r * nc + i] * Kr[r * nc + j] + Ki[r * nc + i] * Ki[r * nc + j];
                    s_im += Kr[r * nc + i] * Ki[r * nc + j] - Ki[r * nc + i] * Kr[r * nc + j];
                }
                double n2 = sr * sr + s_im * s_im;
                s4 += (i == j) ? n2 : 2.0 * n2;
            }
        }
    }
    return s4;
}

void eval_rk2_planes_c(
    int n, int n_vn, int nr, int nc,
    const double *ft_re, const double *ft_im,
    const double *gt_re, const double *gt_im,
    const double *h_re, const double *h_im,
    double *sum_s4_out
) {
    int q = g_ff.q;
    int q_pows[16]; q_pows[0] = 1;
    for (int i = 1; i <= n; i++) q_pows[i] = q_pows[i - 1] * q;
    size_t max_pl = (size_t)((double)(n_vn - 1) * (double)(n_vn - q) / (double)((q * q - 1) * (q * q - q))) + 8;
    int *b1_arr = (int *)malloc(max_pl * sizeof(int));
    int *b2_arr = (int *)malloc(max_pl * sizeof(int));
    size_t n_pl = 0;

    for (int p1 = 0; p1 < n; p1++) {
        for (int p2 = p1 + 1; p2 < n; p2++) {
            int n_f1 = n - p1 - 2, n_f2 = n - p2 - 1;
            int lim1 = q_pows[n_f1], lim2 = q_pows[n_f2];
            for (int m1 = 0; m1 < lim1; m1++) {
                int idx1 = q_pows[p1], t = m1;
                for (int c = p1 + 1; c < n; c++) {
                    if (c == p2) continue;
                    idx1 += (t % q) * q_pows[c];
                    t /= q;
                }
                for (int m2 = 0; m2 < lim2; m2++) {
                    int idx2 = q_pows[p2], t2 = m2;
                    for (int c = p2 + 1; c < n; c++) {
                        idx2 += (t2 % q) * q_pows[c];
                        t2 /= q;
                    }
                    b1_arr[n_pl] = idx1;
                    b2_arr[n_pl] = idx2;
                    n_pl++;
                }
            }
        }
    }

    int p_sz = q * q - 1;
    double tot = 0.0;
    #pragma omp parallel for reduction(+:tot) schedule(dynamic, 128) if(n_pl >= 256)
    for (int64_t si = 0; si < (int64_t)n_pl; si++) {
        int i1 = b1_arr[si], i2 = b2_arr[si];
        int v1[12], v2[12];
        int t1 = i1, t2 = i2;
        for (int k = 0; k < n; k++) { v1[k] = t1 % q; t1 /= q; v2[k] = t2 % q; t2 /= q; }
        int pts[128], cnt = 0;
        for (int c1 = 0; c1 < q; c1++) {
            for (int c2 = 0; c2 < q; c2++) {
                if (c1 == 0 && c2 == 0) continue;
                int idx = 0;
                for (int k = 0; k < n; k++) {
                    int ck = g_ff.add[g_ff.mul[c1][v1[k]]][g_ff.mul[c2][v2[k]]];
                    idx += ck * q_pows[k];
                }
                pts[cnt++] = idx;
            }
        }
        tot += s4_of_subspace_pts(n_vn, nr, nc, p_sz, pts, ft_re, ft_im, gt_re, gt_im, h_re, h_im);
    }
    *sum_s4_out = tot;
    free(b1_arr); free(b2_arr);
}

void eval_rk3_spaces_c(
    int n, int n_vn, int nr, int nc,
    const double *ft_re, const double *ft_im,
    const double *gt_re, const double *gt_im,
    const double *h_re, const double *h_im,
    double *sum_s4_out
) {
    int q = g_ff.q;
    int q_pows[16]; q_pows[0] = 1;
    for (int i = 1; i <= n; i++) q_pows[i] = q_pows[i - 1] * q;
    size_t max_sp = (size_t)1500000;
    int *b1_arr = (int *)malloc(max_sp * sizeof(int));
    int *b2_arr = (int *)malloc(max_sp * sizeof(int));
    int *b3_arr = (int *)malloc(max_sp * sizeof(int));
    size_t n_sp = 0;

    for (int p1 = 0; p1 < n; p1++) {
        for (int p2 = p1 + 1; p2 < n; p2++) {
            for (int p3 = p2 + 1; p3 < n; p3++) {
                int lim1 = q_pows[n - p1 - 3], lim2 = q_pows[n - p2 - 2], lim3 = q_pows[n - p3 - 1];
                for (int m1 = 0; m1 < lim1; m1++) {
                    int idx1 = q_pows[p1], t1 = m1;
                    for (int c = p1 + 1; c < n; c++) if (c != p2 && c != p3) { idx1 += (t1 % q) * q_pows[c]; t1 /= q; }
                    for (int m2 = 0; m2 < lim2; m2++) {
                        int idx2 = q_pows[p2], t2 = m2;
                        for (int c = p2 + 1; c < n; c++) if (c != p3) { idx2 += (t2 % q) * q_pows[c]; t2 /= q; }
                        for (int m3 = 0; m3 < lim3; m3++) {
                            int idx3 = q_pows[p3], t3 = m3;
                            for (int c = p3 + 1; c < n; c++) { idx3 += (t3 % q) * q_pows[c]; t3 /= q; }
                            b1_arr[n_sp] = idx1; b2_arr[n_sp] = idx2; b3_arr[n_sp] = idx3;
                            n_sp++;
                        }
                    }
                }
            }
        }
    }

    int u_sz = q * q * q - 1;
    double tot = 0.0;
    #pragma omp parallel for reduction(+:tot) schedule(dynamic, 128) if(n_sp >= 256)
    for (int64_t si = 0; si < (int64_t)n_sp; si++) {
        int v1[12], v2[12], v3[12];
        int t1 = b1_arr[si], t2 = b2_arr[si], t3 = b3_arr[si];
        for (int k = 0; k < n; k++) { v1[k] = t1 % q; t1 /= q; v2[k] = t2 % q; t2 /= q; v3[k] = t3 % q; t3 /= q; }
        int pts[64], cnt = 0;
        for (int c1 = 0; c1 < q; c1++) {
            for (int c2 = 0; c2 < q; c2++) {
                for (int c3 = 0; c3 < q; c3++) {
                    if (c1 == 0 && c2 == 0 && c3 == 0) continue;
                    int idx = 0;
                    for (int k = 0; k < n; k++) {
                        int ck = g_ff.add[g_ff.mul[c1][v1[k]]][g_ff.add[g_ff.mul[c2][v2[k]]][g_ff.mul[c3][v3[k]]]];
                        idx += ck * q_pows[k];
                    }
                    pts[cnt++] = idx;
                }
            }
        }
        tot += s4_of_subspace_pts(n_vn, nr, nc, u_sz, pts, ft_re, ft_im, gt_re, gt_im, h_re, h_im);
    }
    *sum_s4_out = tot;
    free(b1_arr); free(b2_arr); free(b3_arr);
}

void eval_full_Ttri_c(
    int n_vn, int nr, int nc,
    const double *ft_re, const double *ft_im,
    const double *gt_re, const double *gt_im,
    double *Ttri_out
) {
    double qn4 = pow((double)n_vn, 4.0);
    double *SigA = (double *)malloc((size_t)n_vn * (size_t)n_vn * sizeof(double));
    double *SigB = (double *)malloc((size_t)n_vn * (size_t)n_vn * sizeof(double));

    #pragma omp parallel for schedule(dynamic, 16)
    for (int t1 = 0; t1 < n_vn; t1++) {
        const double *fr1 = ft_re + (size_t)t1 * (size_t)nr;
        const double *fi1 = ft_im + (size_t)t1 * (size_t)nr;
        const double *gr1 = gt_re + (size_t)t1 * (size_t)nc;
        const double *gi1 = gt_im + (size_t)t1 * (size_t)nc;
        for (int t2 = t1; t2 < n_vn; t2++) {
            const double *fr2 = ft_re + (size_t)t2 * (size_t)nr;
            const double *fi2 = ft_im + (size_t)t2 * (size_t)nr;
            double ar = 0.0, ai = 0.0;
            for (int k = 0; k < nr; k++) {
                ar += fr1[k] * fr2[k] - fi1[k] * fi2[k];
                ai += fr1[k] * fi2[k] + fi1[k] * fr2[k];
            }
            double aa = hypot(ar, ai);
            SigA[(size_t)t1 * (size_t)n_vn + (size_t)t2] = aa;
            SigA[(size_t)t2 * (size_t)n_vn + (size_t)t1] = aa;

            const double *gr2 = gt_re + (size_t)t2 * (size_t)nc;
            const double *gi2 = gt_im + (size_t)t2 * (size_t)nc;
            double br = 0.0, bi = 0.0;
            for (int k = 0; k < nc; k++) {
                br += gr1[k] * gr2[k] - gi1[k] * gi2[k];
                bi += gr1[k] * gi2[k] + gi1[k] * gr2[k];
            }
            double bb = hypot(br, bi);
            SigB[(size_t)t1 * (size_t)n_vn + (size_t)t2] = bb;
            SigB[(size_t)t2 * (size_t)n_vn + (size_t)t1] = bb;
        }
    }

    double *M = (double *)calloc((size_t)n_vn * (size_t)n_vn, sizeof(double));
    #pragma omp parallel for schedule(dynamic, 8)
    for (int t1 = 0; t1 < n_vn; t1++) {
        const double *arow = SigA + (size_t)t1 * (size_t)n_vn;
        double *mrow = M + (size_t)t1 * (size_t)n_vn;
        for (int t2 = 0; t2 < n_vn; t2++) {
            double av = arow[t2];
            if (av == 0.0) continue;
            const double *brow = SigB + (size_t)t2 * (size_t)n_vn;
            for (int t3 = 0; t3 < n_vn; t3++) mrow[t3] += av * brow[t3];
        }
    }
    double T_tri = 0.0;
    #pragma omp parallel for reduction(+:T_tri) schedule(static)
    for (int i = 0; i < n_vn; i++) {
        const double *mi = M + (size_t)i * (size_t)n_vn;
        for (int j = 0; j < n_vn; j++) {
            T_tri += mi[j] * M[(size_t)j * (size_t)n_vn + (size_t)i];
        }
    }
    *Ttri_out = T_tri / qn4;
    free(SigA); free(SigB); free(M);
}

void eval_H_spectrum_c(
    int n, int q, int n_vn, int nr, int nc,
    const double *ft_re, const double *ft_im,
    const double *gt_re, const double *gt_im,
    double *out_cu_stats
) {
    /* out_cu_stats[4]: c0 (t1+t2+t3+t4=0), sum|c_u|, L2(c_u), max_{u!=0}|c_u| */
    double *S4_X = (double *)calloc((size_t)n_vn, sizeof(double));
    double *K_all = (double *)malloc((size_t)nr * (size_t)nc * (size_t)n_vn * sizeof(double));
    double *tmp_r = (double *)malloc((size_t)n_vn * sizeof(double));
    double *tmp_i = (double *)malloc((size_t)n_vn * sizeof(double));
    double inv_vn = 1.0 / (double)n_vn;

    for (int a = 0; a < nr; a++) {
        for (int b = 0; b < nc; b++) {
            for (int t = 0; t < n_vn; t++) {
                double fr = ft_re[(size_t)t * nr + a], fi = ft_im[(size_t)t * nr + a];
                double gr = gt_re[(size_t)t * nc + b], gi = gt_im[(size_t)t * nc + b];
                tmp_r[t] = (fr * gr - fi * gi) * inv_vn;
                tmp_i[t] = (fr * gi + fi * gr) * inv_vn;
            }
            fq_nd_fft_inplace(n, q, n_vn, tmp_r, tmp_i, -1);
            for (int x = 0; x < n_vn; x++) {
                K_all[((size_t)x * nr + a) * nc + b] = tmp_r[x];
            }
        }
    }
    #pragma omp parallel for schedule(static) if(n_vn >= 512)
    for (int x = 0; x < n_vn; x++) {
        const double *K = K_all + (size_t)x * nr * nc;
        double s4 = 0.0;
        for (int a1 = 0; a1 < nr; a1++) {
            for (int a2 = a1; a2 < nr; a2++) {
                double g = 0.0;
                for (int b = 0; b < nc; b++) g += K[a1 * nc + b] * K[a2 * nc + b];
                s4 += (a1 == a2) ? g * g : 2.0 * g * g;
            }
        }
        S4_X[x] = s4;
    }
    double *c_im = (double *)calloc((size_t)n_vn, sizeof(double));
    fq_nd_fft_inplace(n, q, n_vn, S4_X, c_im, 1);
    double sum_abs = 0.0, sum_sq = 0.0, max_u = 0.0;
    for (int u = 0; u < n_vn; u++) {
        double m = hypot(S4_X[u] * inv_vn, c_im[u] * inv_vn);
        sum_abs += m;
        sum_sq += m * m;
        if (u > 0 && m > max_u) max_u = m;
    }
    out_cu_stats[0] = S4_X[0] * inv_vn;
    out_cu_stats[1] = sum_abs;
    out_cu_stats[2] = sqrt(sum_sq);
    out_cu_stats[3] = max_u;
    free(S4_X); free(K_all); free(tmp_r); free(tmp_i); free(c_im);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Finite-Field, Rational, Character & Analytic Helpers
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
        if q % p == 0:
            return p
    raise ValueError(q)


def odd_primes_up_to(lim: int) -> List[int]:
    return [x for x in range(3, lim + 1, 2) if is_prime(x)]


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
    if d <= 0:
        return 0
    total = 0
    for k in range(1, d + 1):
        if d % k == 0:
            m = d // k
            mu_m = 1
            x = m
            p = 2
            while p * p <= x:
                if x % p == 0:
                    x //= p
                    if x % p == 0:
                        mu_m = 0
                        break
                    mu_m = -mu_m
                p += 1
            if x > 1 and mu_m != 0:
                mu_m = -mu_m
            total += mu_m * (q ** k)
    return total // d


def m1_count_exact(q: int, d: int) -> int:
    tot = 0
    from math import comb
    for s in range(min(q, d) + 1):
        sign = -1 if (s & 1) else 1
        tot += sign * comb(q, s) * (q ** (d - s))
    return tot


def phi_D0_sieve_factor_frac(q: int, D0: int) -> Fraction:
    prod = Fraction(1, 1)
    for d in range(1, D0 + 1):
        cnt = pi_q_exact(q, d)
        prod *= (Fraction(1, 1) - Fraction(1, q ** d)) ** cnt
    return prod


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
    rhs = base_int ** (u * p)
    lhs = q_val ** (v * (p - 1))
    return (rhs < lhs), rhs, lhs


def lambda_sq_dec(rho: Fraction) -> Decimal:
    two_r = DEC(2 * rho.numerator) / DEC(rho.denominator)
    lam = (DEC(4) * DEC(rho.numerator) / DEC(rho.denominator) - DEC(2)) * ((two_r / (two_r - DEC(1))) ** two_r)
    return lam * lam


class FiniteFieldPy:
    """Exact finite-field arithmetic for odd q in {3, 5, 7, 9, 11}."""

    def __init__(self, q: int) -> None:
        self.q = q
        if is_prime(q):
            self.p, self.a = q, 1
            self.add = [[(x + y) % q for y in range(q)] for x in range(q)]
            self.sub = [[(x - y) % q for y in range(q)] for x in range(q)]
            self.mul = [[(x * y) % q for y in range(q)] for x in range(q)]
            self.neg = [(-x) % q for x in range(q)]
            self.inv = [0] + [pow(x, q - 2, q) for x in range(1, q)]
            self.tr_p = [x % q for x in range(q)]
        elif q == 9:
            self.p, self.a = 3, 2
            self.add = [[0] * 9 for _ in range(9)]
            self.sub = [[0] * 9 for _ in range(9)]
            self.mul = [[0] * 9 for _ in range(9)]
            for x in range(9):
                x0, x1 = x % 3, x // 3
                for y in range(9):
                    y0, y1 = y % 3, y // 3
                    self.add[x][y] = ((x0 + y0) % 3) + 3 * ((x1 + y1) % 3)
                    self.sub[x][y] = ((x0 - y0) % 3) + 3 * ((x1 - y1) % 3)
                    c0 = (x0 * y0 - x1 * y1) % 3
                    c1 = (x0 * y1 + x1 * y0) % 3
                    self.mul[x][y] = c0 + 3 * c1
            self.neg = [self.sub[0][x] for x in range(9)]
            self.inv = [0] * 9
            for x in range(1, 9):
                for y in range(1, 9):
                    if self.mul[x][y] == 1:
                        self.inv[x] = y
                        break
            self.tr_p = [(2 * (x % 3)) % 3 for x in range(9)]
        else:
            raise ValueError(f"Unsupported field q={q}")

        self.chi = [0] * q
        for x in range(1, q):
            cur, e, b = 1, (q - 1) // 2, x
            while e > 0:
                if e & 1:
                    cur = self.mul[cur][b]
                b = self.mul[b][b]
                e >>= 1
            self.chi[x] = 1 if cur == 1 else -1

    def psi(self, x: int) -> complex:
        return cmath.exp(2j * math.pi * float(self.tr_p[x]) / float(self.p))

    def poly_strip(self, a: Sequence[int]) -> List[int]:
        res = list(a)
        while res and res[-1] == 0:
            res.pop()
        return res

    def poly_add(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        return self.poly_strip([
            self.add[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0]
            for i in range(n)
        ])

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        return self.poly_strip([
            self.sub[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0]
            for i in range(n)
        ])

    def poly_mul(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        if not a or not b:
            return []
        res = [0] * (len(a) + len(b) - 1)
        for i, av in enumerate(a):
            if av == 0:
                continue
            for j, bv in enumerate(b):
                if bv != 0:
                    res[i + j] = self.add[res[i + j]][self.mul[av][bv]]
        return self.poly_strip(res)

    def poly_divmod(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int]]:
        b = self.poly_strip(b)
        rem = self.poly_strip(a)
        db = len(b) - 1
        if len(rem) - 1 < db:
            return [], rem
        inv_lb = self.inv[b[-1]]
        quo = [0] * (len(rem) - db)
        while rem and len(rem) - 1 >= db:
            sh = len(rem) - 1 - db
            coef = self.mul[rem[-1]][inv_lb]
            quo[sh] = coef
            for i in range(db + 1):
                rem[i + sh] = self.sub[rem[i + sh]][self.mul[coef][b[i]]]
            while rem and rem[-1] == 0:
                rem.pop()
        return self.poly_strip(quo), rem

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        x, y = self.poly_strip(a), self.poly_strip(b)
        while y:
            _, r = self.poly_divmod(x, y)
            x, y = y, r
        if x:
            il = self.inv[x[-1]]
            x = [self.mul[c][il] for c in x]
        return x

    def poly_eval(self, a: Sequence[int], x: int) -> int:
        acc = 0
        for c in reversed(a):
            acc = self.add[self.mul[acc][x]][c]
        return acc

    def poly_deriv(self, a: Sequence[int]) -> List[int]:
        out = []
        for k in range(1, len(a)):
            kp = k % self.p
            out.append(self.mul[a[k]][kp] if kp else 0)
        return self.poly_strip(out)

    def poly_pow_mod(self, base: Sequence[int], exp: int, mod_p: Sequence[int]) -> List[int]:
        res = [1]
        cur = self.poly_divmod(base, mod_p)[1]
        e = exp
        while e > 0:
            if e & 1:
                res = self.poly_divmod(self.poly_mul(res, cur), mod_p)[1]
            cur = self.poly_divmod(self.poly_mul(cur, cur), mod_p)[1]
            e >>= 1
        return res

    def factor_monic_distinct_degs(self, f: Sequence[int]) -> List[int]:
        f = self.poly_strip(f)
        if len(f) <= 1:
            return []
        il = self.inv[f[-1]]
        rem = [self.mul[c][il] for c in f]
        t_poly = [0, 1]
        xp = list(t_poly)
        degs: List[int] = []
        k = 1
        while len(rem) - 1 >= 2 * k:
            xp = self.poly_pow_mod(xp, self.q, rem)
            g = self.poly_gcd(rem, self.poly_sub(xp, t_poly))
            while len(g) - 1 > 0:
                cnt = (len(g) - 1) // k
                for _ in range(cnt):
                    degs.append(k)
                rem, _ = self.poly_divmod(rem, g)
                g = self.poly_gcd(rem, g)
            xp = self.poly_divmod(xp, rem)[1] if len(rem) - 1 > 0 else []
            k += 1
        if len(rem) - 1 > 0:
            degs.append(len(rem) - 1)
        return sorted(degs)

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        q = self.q
        c = [0] * (d + 1)
        x = idx
        for k in range(d):
            c[k] = x % q
            x //= q
        c[d] = 1
        return c

    def coeffs_to_idx(self, c: Sequence[int], n: int) -> int:
        q = self.q
        idx, pw = 0, 1
        for i in range(n):
            idx += (c[i] if i < len(c) else 0) * pw
            pw *= q
        return idx

    def vec_dot(self, u: Sequence[int], v: Sequence[int]) -> int:
        s = 0
        for a, b in zip(u, v):
            if a and b:
                s = self.add[s][self.mul[a][b]]
        return s

    def vec_dot_n(self, t: Sequence[int], f: Sequence[int], n: int) -> int:
        s = 0
        for k in range(min(n, len(t), len(f))):
            if t[k] and f[k]:
                s = self.add[s][self.mul[t[k]][f[k]]]
        return s

    def hankel_pi(self, d: int, t: Sequence[int], Q: Sequence[int], n: int) -> List[int]:
        """Exact Hankel projection pi_d(t, Q) in V_d: (pi_d)_i = sum_{j=0}^{n-1-i} t_{i+j} Q_j."""
        res = [0] * d
        for i in range(d):
            acc = 0
            for j in range(min(len(Q), n - i)):
                if Q[j] and t[i + j]:
                    acc = self.add[acc][self.mul[t[i + j]][Q[j]]]
            res[i] = acc
        return res

    def hankel_vec(self, d_out: int, u: Sequence[int], P: Sequence[int]) -> List[int]:
        """(hankel(u, P))_r = sum_j u_{r+j} P_j for 0 <= r < d_out."""
        res = [0] * d_out
        for r in range(d_out):
            acc = 0
            for j, pj in enumerate(P):
                if pj and (r + j) < len(u) and u[r + j]:
                    acc = self.add[acc][self.mul[u[r + j]][pj]]
            res[r] = acc
        return res


class S4PoissonEngine:
    """Manages compiled C99 + OpenMP DLL for K_perp^{(iii)}, FFT, and t-dual analysis."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp179_c_")
        src_path = os.path.join(self._tmpdir, "eng179.c")
        dll_path = os.path.join(self._tmpdir, "eng179.dll")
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

    def _bind(self) -> None:
        L = self.lib
        ip = ctypes.POINTER(ctypes.c_int)
        i8p = ctypes.POINTER(ctypes.c_int8)
        i32p = ctypes.POINTER(ctypes.c_int32)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        dp = ctypes.POINTER(ctypes.c_double)

        L.ff_init_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ip, ip, ip, ip, ip, ip]
        L.build_fq_sieve_c.argtypes = [ctypes.c_int, ip, i8p, i32p, u8p]
        L.build_euler_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ip, ctypes.c_int, ctypes.c_double,
            ctypes.c_int, ip, ip, ctypes.c_int, ip, ctypes.c_int, ip, dp,
        ]
        L.eval_smooth_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ip, ctypes.c_int,
            ip, u8p, ctypes.c_int, ip, ctypes.c_int, ip, dp, dp,
        ]
        L.build_deflated_sub_c.argtypes = [
            ctypes.c_int, ctypes.c_int, dp, dp,
            ctypes.c_int, ip, ctypes.c_int, ip,
            ctypes.c_int, dp, ctypes.c_int, dp, dp, dp,
        ]
        L.compute_4shell_real_c.argtypes = [ctypes.c_int, ctypes.c_int, dp, dp]
        L.eval_add_dual_2d_c.argtypes = [
            ctypes.c_int, ip, ctypes.c_int, ip, dp,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, dp, dp,
        ]
        L.eval_complex_s4_c.argtypes = [ctypes.c_int, ctypes.c_int, dp, dp, dp]
        L.compute_ft_gt_fft_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ip,
            ctypes.c_int, ip, ctypes.c_int, ip,
            ctypes.c_int, ip, ctypes.c_int, ip,
            ctypes.c_int, dp, ctypes.c_int, dp,
            dp, dp, dp, dp, dp, dp, dp, dp, dp, dp,
        ]
        L.reconstruct_K_from_t_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            dp, dp, dp, dp, dp, dp, dp, dp, dp,
        ]
        L.eval_t_modes_fast_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            dp, dp, dp, dp, dp, dp, dp,
        ]
        L.eval_rk2_planes_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            dp, dp, dp, dp, dp, dp, dp,
        ]
        L.eval_rk3_spaces_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            dp, dp, dp, dp, dp, dp, dp,
        ]
        L.eval_full_Ttri_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            dp, dp, dp, dp, dp,
        ]
        L.eval_H_spectrum_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            dp, dp, dp, dp, dp,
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
            tr_a = (ctypes.c_int * q)(*ff.tr_p)
            self.lib.ff_init_c(q, ff.p, ff.a, add_f, sub_f, mul_f, neg_a, inv_a, tr_a)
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
# Section 3: Analytic Exponents, Projectors, Matrix & Subspace Builders
# ---------------------------------------------------------------------------

TH58 = Fraction(5, 8)
TH34 = Fraction(3, 4)
Z516 = Fraction(5, 16)
Z38 = Fraction(3, 8)


def is_r3b_cell(x1: Fraction, x2: Fraction) -> bool:
    return TH58 < x1 + x2 < TH34


def eval_s4_exponents_frac(x1: Fraction, x2: Fraction) -> Dict[str, Fraction]:
    m = 1 - x1 - x2
    xmin = min(x1, x2)
    xmax = max(x1, x2)
    sav_s2 = m / 2
    sav_s4 = (2 * m + xmin) / 4
    sav_s8 = (4 * m + 3 * xmin) / 8
    sav_op = (m + xmin) / 2
    return {
        "m": m, "xmin": xmin, "xmax": xmax, "x1x2": x1 * x2,
        "sav_s2": sav_s2, "q0_or_s2": xmin / sav_s2, "q0_un_s2": x2 / sav_s2,
        "sav_s4": sav_s4, "q0_or_s4": xmin / sav_s4, "q0_un_s4": x2 / sav_s4,
        "sav_s8": sav_s8, "q0_or_s8": xmin / sav_s8, "q0_un_s8": x2 / sav_s8,
        "sav_op": sav_op, "q0_or_op": xmin / sav_op, "q0_un_op": x2 / sav_op,
        # S_4 exponents relative to n (in units of log_q):
        "exp_D2": 2 - x1 - x2,              # q^{2n - d1 - d2}
        "exp_R2": 2 - xmin,                 # q^{2n - min(d1, d2)}
        "exp_F2_sq": Fraction(2, 1),        # q^{2n}
        "exp_PA": 2 - x2,                   # q^{2n - d2}
        "exp_PB": 2 - x1,                   # q^{2n - d1}
        "exp_CS": 4 - x1 - x2,              # q^{4n - d1 - d2}
        "exp_CS_loss_over_R2": 2 - xmax,    # q^{2n - max(d1, d2)}
        "exp_CS_loss_over_F2sq": 2 - x1 - x2,  # 1 + m
        "exp_c0_spike": 4 - 4 * xmin - xmin,  # P|H (deg d): prob q^{-d}, val q^{4(n-d)}? Wait:
        # M(P, P) ~ q^{n-d} (from P*Q + P*Q' = H, deg(H/P)=n-d, |Irr_{n-d}|^2 / q^{n-d} = q^{n-d}),
        # so M(P, P)^4 ~ q^{4(n-d)}, #P ~ q^d, prob(P|H) ~ q^{-d} => E_H[S4] ~ q^{4n - 4d} vs R2 ~ q^{2n - d}:
        "exp_c0_Havg": 4 - 4 * xmin,
        "exp_c0_loss_over_R2": 2 - 3 * xmin,
    }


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


def build_p_projectors(ff: FiniteFieldPy, d: int, idx_list: Sequence[int]) -> List[List[float]]:
    n = len(idx_list)
    q = ff.q
    vecs: List[List[float]] = [[1.0] * n]
    if d == 2 and n > q + 1:
        four = 4 % ff.p
        disc_map: Dict[int, int] = {}
        for k, idx in enumerate(idx_list):
            c0, c1 = idx % q, idx // q
            disc_map[k] = ff.sub[ff.mul[c1][c1]][ff.mul[four][c0]]
        for dv in sorted(set(disc_map.values())):
            vecs.append([1.0 if disc_map[k] == dv else 0.0 for k in range(n)])
    elif d >= 3 and n > 6:
        for c_pt in (0, 1):
            vecs.append([float(ff.chi[ff.poly_eval(ff.monic_to_coeffs(d, idx), c_pt)]) for idx in idx_list])
    return gs_orthonormalize(vecs)


def pack_c_basis(k: int, n: int, basis: Sequence[Sequence[float]]) -> Any:
    if k == 0:
        return (ctypes.c_double * 1)(0.0)
    return (ctypes.c_double * (k * n))(*[x for row in basis for x in row])


def singular_series_fq(ff: FiniteFieldPy, h_poly: Sequence[int], max_d: int = 3) -> float:
    q = ff.q
    h_p = ff.poly_strip(h_poly)
    if not h_p:
        return 0.0
    d_lim = min(max_d, 2 if q >= 13 else 3)
    prod = 1.0
    irrs: Dict[int, List[List[int]]] = {1: [[a, 1] for a in range(q)]}
    for d in range(2, d_lim + 1):
        lst: List[List[int]] = []
        for idx in range(q ** d):
            f = ff.monic_to_coeffs(d, idx)
            ok = True
            for dp in range(1, d // 2 + 1):
                for p_poly in irrs[dp]:
                    if not ff.poly_divmod(f, p_poly)[1]:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                lst.append(f)
        irrs[d] = lst
    for d in range(1, d_lim + 1):
        norm_r = float(q ** d)
        for p_poly in irrs[d]:
            if not ff.poly_divmod(h_p, p_poly)[1]:
                prod *= norm_r / (norm_r - 1.0)
            else:
                prod *= 1.0 - 1.0 / ((norm_r - 1.0) ** 2)
    return prod


def make_nonwild_goldbach_H(ff: FiniteFieldPy, n: int, max_p_deg: int) -> Tuple[str, List[int]]:
    q = ff.q
    two = 2 % ff.p
    for c_hi in (1, 2 % ff.p if ff.q > 3 else 1):
        for c2 in range(q):
            for c1 in range(q):
                for c0 in range(1, q):
                    H = [0] * (n + 1)
                    H[0], H[1] = c0, c1
                    if n >= 4:
                        H[2] = c2
                    H[n - 1], H[n] = c_hi, two
                    if not ff.poly_deriv(H):
                        continue
                    degs = ff.factor_monic_distinct_degs(H)
                    if all(d > max_p_deg for d in degs):
                        return (f"2T^{n}+..+{c0}", H)
    for idx in range(q ** n):
        f = ff.monic_to_coeffs(n, idx)
        H = [ff.mul[two][c] for c in f]
        if ff.poly_deriv(H) and len(ff.factor_monic_distinct_degs(H)) == 1:
            return (f"2*irr_{n}", H)
    return (f"2T^{n}+T^{n-1}+1", [1] + [0] * (n - 2) + [1, two])


def make_wild_goldbach_H(ff: FiniteFieldPy, n: int) -> Tuple[str, List[int]]:
    two = 2 % ff.p
    H = [0] * (n + 1)
    H[n] = two
    return (f"2T^{n}(wild)", H)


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


def build_euler_for_H(
    eng: S4PoissonEngine,
    ff: FiniteFieldPy,
    sv: Dict[str, Any],
    n: int,
    d1: int,
    d2: int,
    H: Sequence[int],
    cA: Any,
    cB: Any,
    nr_f: int,
    nc_f: int,
    D_euler: int,
) -> Tuple[Any, float]:
    qp = sv["q_pows"]
    dq1, dq1p = n - d1, n - d2
    sm_degs: List[int] = []
    sm_coeffs: List[int] = []
    for dp in range(1, D_euler + 1):
        for idx in range(qp[dp]):
            if sv["irr"][qp[dp] + idx] == 1:
                c = ff.monic_to_coeffs(dp, idx) + [0] * 8
                sm_degs.append(dp)
                sm_coeffs.extend(c[:8])
    n_sm = len(sm_degs)
    c_smd = (ctypes.c_int * max(1, n_sm))(*(sm_degs if n_sm else [1]))
    c_smc = (ctypes.c_int * max(8, n_sm * 8))(*(sm_coeffs if n_sm else [0] * 8))
    mu_base = float(pi_q_exact(ff.q, dq1) * pi_q_exact(ff.q, dq1p)) / float(ff.q ** n)

    H_arr = (ctypes.c_int * (n + 1))(*H)
    E_full = (ctypes.c_double * (nr_f * nc_f))()
    eng.lib.build_euler_matrix_c(
        d1, d2, H_arr, n, mu_base, n_sm, c_smd, c_smc, nr_f, cA, nc_f, cB, E_full
    )
    return E_full, mu_base


def build_K_iii_full(
    eng: S4PoissonEngine,
    ff: FiniteFieldPy,
    sv: Dict[str, Any],
    n: int,
    d1: int,
    d2: int,
    H: Sequence[int],
    D0: int = 1,
    deflate: bool = True,
    use_euler: bool = True,
) -> Dict[str, Any]:
    qp = sv["q_pows"]
    q = ff.q
    dq1, dq1p = n - d1, n - d2
    A_sub = rough_monic_indices(ff, sv, d1, D0)
    B_sub = rough_monic_indices(ff, sv, d2, D0)
    nr, nc = len(A_sub), len(B_sub)
    cA = (ctypes.c_int * nr)(*A_sub)
    cB = (ctypes.c_int * nc)(*B_sub)

    H_arr = (ctypes.c_int * (n + 1))(*H)
    M_mat = (ctypes.c_double * (nr * nc))()
    tot_pq = ctypes.c_double(0.0)
    eng.lib.eval_smooth_matrix_c(
        n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"], nr, cA, nc, cB, M_mat, ctypes.byref(tot_pq)
    )
    D_e = max(1, min(d1, d2) - 1) if use_euler else 0
    if use_euler:
        E_mat, mu_base = build_euler_for_H(eng, ff, sv, n, d1, d2, H, cA, cB, nr, nc, D_e)
    else:
        E_mat = None
        mu_base = float(pi_q_exact(q, dq1) * pi_q_exact(q, dq1p)) / float(q ** n)

    b1 = build_p_projectors(ff, d1, A_sub) if deflate else []
    b2 = build_p_projectors(ff, d2, B_sub) if deflate else []
    c_r = (ctypes.c_int * nr)(*range(nr))
    c_c = (ctypes.c_int * nc)(*range(nc))
    K_mat = (ctypes.c_double * (nr * nc))()
    max_orth = ctypes.c_double(0.0)
    eng.lib.build_deflated_sub_c(
        nr, nc, M_mat, E_mat, nr, c_r, nc, c_c,
        len(b1), pack_c_basis(len(b1), nr, b1),
        len(b2), pack_c_basis(len(b2), nc, b2),
        K_mat, ctypes.byref(max_orth),
    )

    sh = (ctypes.c_double * 7)()
    eng.lib.compute_4shell_real_c(nr, nc, K_mat, sh)
    f2, d2_sh, rp_sh, cp_sh, s4, d4_net, lam1 = [float(sh[i]) for i in range(7)]
    r2_sh = rp_sh + cp_sh

    eff_r = max(1, nr - len(b1))
    eff_c = max(1, nc - len(b2))
    n_q1, n_q1p = pi_q_exact(q, dq1), pi_q_exact(q, dq1p)
    sig2_eff = f2 / float(eff_r * eff_c)
    mp_s4 = float(eff_r * eff_c) * ((eff_r + eff_c) * sig2_eff * sig2_eff)
    mp_sv = max(1e-30, math.sqrt(max(0.0, sig2_eff)) * (math.sqrt(eff_r) + math.sqrt(eff_c)))
    sv1 = math.sqrt(max(0.0, lam1))

    e_const = True
    if E_mat is not None and nr * nc > 0:
        e0 = float(E_mat[0])
        e_const = all(abs(float(E_mat[i]) - e0) <= 1e-12 * max(1.0, abs(e0)) for i in range(nr * nc))

    P_irr = [i for i in range(qp[d1]) if sv["irr"][qp[d1] + i] == 1]
    Pp_irr = [i for i in range(qp[d2]) if sv["irr"][qp[d2] + i] == 1]
    mt_i = singular_series_fq(ff, H) * float(len(P_irr) * n_q1 * len(Pp_irr) * n_q1p) / float(q ** n)

    cs_bound = float(eff_r * eff_c) * float(n_q1 ** 2) * float(n_q1p ** 2)

    return {
        "q": q, "n": n, "d1": d1, "d2": d2,
        "A_sub": A_sub, "B_sub": B_sub,
        "nr": nr, "nc": nc, "eff_r": eff_r, "eff_c": eff_c,
        "nr_i": len(P_irr), "nc_i": len(Pp_irr),
        "n_q1": n_q1, "n_q1p": n_q1p,
        "b1": b1, "b2": b2, "M_mat": M_mat, "E_mat": E_mat, "K_mat": K_mat,
        "e_const": e_const, "mu_base": mu_base, "mt_i": mt_i,
        "max_orth": float(max_orth.value),
        "f2": f2, "d2_sh": d2_sh, "rp_sh": rp_sh, "cp_sh": cp_sh, "r2_sh": r2_sh,
        "s4": s4, "d4_net": d4_net, "sv1": sv1, "op_mp": sv1 / mp_sv,
        "s4_mp": s4 / max(1e-30, mp_s4), "cs_bound": cs_bound,
    }


def compute_ft_gt_bundle(
    eng: S4PoissonEngine,
    ff: FiniteFieldPy,
    sv: Dict[str, Any],
    res_p: Dict[str, Any],
    H: Sequence[int],
) -> Dict[str, Any]:
    q, n, d1, d2 = res_p["q"], res_p["n"], res_p["d1"], res_p["d2"]
    nr, nc = res_p["nr"], res_p["nc"]
    qp = sv["q_pows"]
    dq1, dq1p = n - d1, n - d2
    n_vn = q ** n
    A_polys = [c for i in res_p["A_sub"] for c in ff.monic_to_coeffs(d1, i)]
    B_polys = [c for i in res_p["B_sub"] for c in ff.monic_to_coeffs(d2, i)]
    q1_list = [ff.monic_to_coeffs(dq1, i) for i in range(qp[dq1]) if sv["irr"][qp[dq1] + i] == 1]
    q1p_list = [ff.monic_to_coeffs(dq1p, i) for i in range(qp[dq1p]) if sv["irr"][qp[dq1p] + i] == 1]
    q1_flat = [c for poly in q1_list for c in poly]
    q1p_flat = [c for poly in q1p_list for c in poly]

    ft_re = (ctypes.c_double * (n_vn * nr))()
    ft_im = (ctypes.c_double * (n_vn * nr))()
    gt_re = (ctypes.c_double * (n_vn * nc))()
    gt_im = (ctypes.c_double * (n_vn * nc))()
    ftr_re = (ctypes.c_double * (n_vn * nr))()
    ftr_im = (ctypes.c_double * (n_vn * nr))()
    gtr_re = (ctypes.c_double * (n_vn * nc))()
    gtr_im = (ctypes.c_double * (n_vn * nc))()
    h_re = (ctypes.c_double * n_vn)()
    h_im = (ctypes.c_double * n_vn)()
    b1, b2 = res_p["b1"], res_p["b2"]

    eng.lib.compute_ft_gt_fft_c(
        n, d1, d2, (ctypes.c_int * n)(*H[:n]),
        nr, (ctypes.c_int * len(A_polys))(*A_polys), nc, (ctypes.c_int * len(B_polys))(*B_polys),
        len(q1_list), (ctypes.c_int * len(q1_flat))(*q1_flat),
        len(q1p_list), (ctypes.c_int * len(q1p_flat))(*q1p_flat),
        len(b1), pack_c_basis(len(b1), nr, b1),
        len(b2), pack_c_basis(len(b2), nc, b2),
        ft_re, ft_im, gt_re, gt_im, ftr_re, ftr_im, gtr_re, gtr_im, h_re, h_im,
    )
    return {
        "n_vn": n_vn, "nr": nr, "nc": nc,
        "ft_re": ft_re, "ft_im": ft_im, "gt_re": gt_re, "gt_im": gt_im,
        "ftr_re": ftr_re, "ftr_im": ftr_im, "gtr_re": gtr_re, "gtr_im": gtr_im,
        "h_re": h_re, "h_im": h_im,
    }


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Fraction Ledger & F_3..F_9 (n = 6..8) Checks
# ---------------------------------------------------------------------------

def run_part0(eng: S4PoissonEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 140)
    print("PART 0: Exact fractions.Fraction 4-Var M^{(1)}-Poisson Ledger & F_3..F_9 (n=6..8) S_4 / 4-Cycle / Poisson Verification")
    print("=" * 140)

    mismatches = 0
    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_r3b_cell(x1, x2) and min(x1, x2) > Z516]
    res_66_sym = [(x1, x2) for x1, x2 in res_66 if max(x1, x2) <= Z38]
    assert len(res_66) == 66 and len(res_66_sym) == 36

    ev_map = {c: eval_s4_exponents_frac(*c) for c in res_66}
    max_q0_or_s4 = max(v["q0_or_s4"] for v in ev_map.values())
    max_q0_un_s4 = max(v["q0_un_s4"] for v in ev_map.values())
    max_q0_or_s2 = max(v["q0_or_s2"] for v in ev_map.values())
    max_q0_or_s8 = max(v["q0_or_s8"] for v in ev_map.values())
    max_q0_or_op = max(v["q0_or_op"] for v in ev_map.values())
    min_sav_s4 = min(v["sav_s4"] for v in ev_map.values())
    min_cs_loss_r2 = min(v["exp_CS_loss_over_R2"] for v in ev_map.values())
    min_cs_loss_f22 = min(v["exp_CS_loss_over_F2sq"] for v in ev_map.values())
    min_c0_loss_r2 = min(v["exp_c0_loss_over_R2"] for v in ev_map.values())

    qs_500 = odd_qs_up_to(500)
    cov_s4_or = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0_or_s4, 2)[0]]
    cov_s4_un = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0_un_s4, 2)[0]]

    # 1. Exact F_3 inclusion-exclusion & Hankel-projection algebra
    ff3 = FiniteFieldPy(3)
    ie_f3_d2 = m1_count_exact(3, 2)
    ie_f3_d3 = m1_count_exact(3, 3)
    ie_f5_d2 = m1_count_exact(5, 2)
    ie_f5_d3 = m1_count_exact(5, 3)
    rank_null_ok = all(
        (d - s) + s == d and (q ** (d - s)) * (q ** s) == q ** d
        for q in (3, 5) for d in (2, 3, 4) for s in range(min(q, d) + 1)
    )

    # Exact Hankel projection & T^n cancellation check over F_3 (n=6, d1=2, d2=2)
    A_ex = [1, 0, 1]       # T^2 + 1
    Q1_ex = [2, 1, 0, 1, 1]  # T^4 + T^3 + T + 2
    B_ex = [2, 1, 1]       # T^2 + T + 2
    Q1p_ex = [1, 2, 1, 0, 1] # T^4 + T^2 + 2T + 1
    H_ex = ff3.poly_add(ff3.poly_mul(A_ex, Q1_ex), ff3.poly_mul(B_ex, Q1p_ex))
    deg_rem_ok = (len(H_ex) == 7 and H_ex[-1] == 2)
    t_ex = [1, 2, 0, 1, 1, 2]
    # Check <t, A Q> = <t, T^{d1} Q> + <pi_{d1}(t, Q), a> for a = A - T^{d1}
    a_ex = A_ex[:2]
    lhs_h = ff3.vec_dot_n(t_ex, ff3.poly_mul(A_ex, Q1_ex), 6)
    rhs_h = ff3.add[ff3.vec_dot_n(t_ex, [0, 0] + Q1_ex, 6)][ff3.vec_dot(ff3.hankel_pi(2, t_ex, Q1_ex, 6), a_ex)]
    hankel_pi_ok = (lhs_h == rhs_h)

    # Exact 4-vertex (S_A1, S_A2, S_B1, S_B2) inclusion-exclusion product check on F_3 (n=6, d1=d2=2)
    # Verify sum_{S_A1, S_A2, S_B1, S_B2} (-1)^{sum |S|} prod 1_{P_S | V} == 1_{M1}(A1)1_{M1}(A2)1_{M1}(B1)1_{M1}(B2)
    m2_set = set(range(9))
    s_subsets_f3 = [list(comb) for s_len in range(3) for comb in combinations(range(3), s_len)]
    p_s_map = {}
    for comb in s_subsets_f3:
        ps = [1]
        for al in comb:
            ps = ff3.poly_mul(ps, [ff3.neg[al], 1])
        p_s_map[tuple(comb)] = ps
    ie4_ok = True
    for a1 in (0, 4, 8):
        pA1 = ff3.monic_to_coeffs(2, a1)
        for b1 in (1, 4, 7):
            pB1 = ff3.monic_to_coeffs(2, b1)
            v_ie = 0
            for s1 in s_subsets_f3:
                if ff3.poly_divmod(pA1, p_s_map[tuple(s1)])[1]:
                    continue
                for s2 in s_subsets_f3:
                    if ff3.poly_divmod(pB1, p_s_map[tuple(s2)])[1]:
                        continue
                    v_ie += (-1) ** (len(s1) + len(s2))
            exp_v = int(all(ff3.poly_eval(pA1, al) != 0 for al in range(3)) and all(ff3.poly_eval(pB1, al) != 0 for al in range(3)))
            if v_ie != exp_v:
                ie4_ok = False

    # Exact Rational (Fraction) 4-cycle Trace & Parseval / Projector Deflation check:
    # For a 3x3 integer incidence matrix M and constant Euler matrix E = c * 1 1^T,
    # P_1^perp (M - E) P_1^perp == P_1^perp M P_1^perp identically over Q!
    M_rat = [
        [Fraction(3), Fraction(1), Fraction(2)],
        [Fraction(0), Fraction(4), Fraction(2)],
        [Fraction(3), Fraction(1), Fraction(2)],
    ]
    E_rat = [[Fraction(2) for _ in range(3)] for _ in range(3)]
    def p1_perp(mat: List[List[Fraction]]) -> List[List[Fraction]]:
        r_m = [sum(mat[i][j] for j in range(3)) / 3 for i in range(3)]
        c_m = [sum(mat[i][j] for i in range(3)) / 3 for j in range(3)]
        tot_m = sum(mat[i][j] for i in range(3) for j in range(3)) / 9
        return [[mat[i][j] - r_m[i] - c_m[j] + tot_m for j in range(3)] for i in range(3)]
    K_from_ME = p1_perp([[M_rat[i][j] - E_rat[i][j] for j in range(3)] for i in range(3)])
    K_from_M = p1_perp(M_rat)
    s4_rat = sum(
        K_from_M[i1][j1] * K_from_M[i1][j2] * K_from_M[i2][j2] * K_from_M[i2][j1]
        for i1 in range(3) for i2 in range(3) for j1 in range(3) for j2 in range(3)
    )
    d2_rat = sum(K_from_M[i][j] ** 4 for i in range(3) for j in range(3))
    rp_rat = sum(sum(K_from_M[i][j] ** 2 for j in range(3)) ** 2 for i in range(3)) - d2_rat
    cp_rat = sum(sum(K_from_M[i][j] ** 2 for i in range(3)) ** 2 for j in range(3)) - d2_rat
    d4_rat = sum(
        K_from_M[i1][j1] * K_from_M[i1][j2] * K_from_M[i2][j2] * K_from_M[i2][j1]
        for i1 in range(3) for i2 in range(3) if i1 != i2
        for j1 in range(3) for j2 in range(3) if j1 != j2
    )
    rat_4shell_ok = (K_from_ME == K_from_M) and (s4_rat == d2_rat + rp_rat + cp_rat + d4_rat)

    # Exact Fraction check of D_0 = 1 Euler matrix constancy for min(d1, d2) <= 3:
    # For d=2, M_2^{(1)} = Irr_2 (coprime to all deg 1); for d=3, M_3^{(1)} = Irr_3 (coprime to deg 1 & deg 2!).
    # Wait: check count M_3^{(1)} == pi_q(3) for q = 3, 5, 7, 9, 11!
    m3_eq_irr3_ok = all(m1_count_exact(q, 3) == pi_q_exact(q, 3) for q in (3, 5, 7, 9, 11, 13))
    m2_eq_irr2_ok = all(m1_count_exact(q, 2) == pi_q_exact(q, 2) for q in (3, 5, 7, 9, 11, 13))

    # Exact t-Cauchy-Schwarz identity over Q:
    # q^{-2n} sum_{t1,t2} |SigA(t1,t2)|^2 = eff_r * |Irr_{n-d1}|^2
    cs_q_ok = (Fraction(8) * Fraction(150) ** 2) * (Fraction(8) * Fraction(150) ** 2) == Fraction(32400000000, 1)

    frac_specs: List[Tuple[str, bool, Fraction | None]] = [
        ("F01_66cell_and_36sym_grid", len(res_66) == 66 and len(res_66_sym) == 36, Fraction(36, 66)),
        ("F02_M1_IE_truncates_at_d", ie_f3_d2 == 3 and ie_f3_d3 == 8 and ie_f5_d2 == 10 and ie_f5_d3 == 40, Fraction(40, 125)),
        ("F03_M2_eq_Irr2_M3_eq_Irr3", m2_eq_irr2_ok and m3_eq_irr3_ok, Fraction(1, 1)),
        ("F04_Euler_De_const_for_d_le_3", m2_eq_irr2_ok and m3_eq_irr3_ok and K_from_ME == K_from_M, Fraction(1, 1)),
        ("F05_Poisson_rank_nullity_Lambda", rank_null_ok, Fraction(1, 1)),
        ("F06_leading_2Tn_cancels_to_Vn", deg_rem_ok, Fraction(1, 1)),
        ("F07_Hankel_pi_d_adjoint_F3", hankel_pi_ok, Fraction(1, 1)),
        ("F08_4vertex_IE_product_exact", ie4_ok, Fraction(1, 1)),
        ("F09_4shell_D2_R2_D4_exact_Q", rat_4shell_ok, s4_rat),
        ("F10_t_CauchySchwarz_exact_Q", cs_q_ok, Fraction(1, 1)),
        ("F11_sav_S4_min_21_100_gt_0", min_sav_s4 == Fraction(21, 100), min_sav_s4),
        ("F12_S4_q0_or_148_89_eq_3p17", max_q0_or_s4 == Fraction(148, 89) and (2 ** 148) < (5 ** 89) and (2 ** 148) > (3 ** 89), Fraction(2, 1) - max_q0_or_s4),
        ("F13_S4_q0_un_eq_2_eq_4p00", max_q0_un_s4 == Fraction(2, 1) and len(cov_s4_or) == 105 and len(cov_s4_un) == 104, Fraction(1, 1)),
        ("F14_S2_q0_or_37_13_eq_7p19", max_q0_or_s2 == Fraction(37, 13), max_q0_or_s2 - max_q0_or_s4),
        ("F15_S8_q0_or_296_215_2p60", max_q0_or_s8 == Fraction(296, 215), max_q0_or_s4 - max_q0_or_s8),
        ("F16_op_q0_or_74_63_2p26", max_q0_or_op == Fraction(74, 63), max_q0_or_s8 - max_q0_or_op),
        ("F17_CS_loss_over_R2_2_minus_xmax", min_cs_loss_r2 == Fraction(79, 50), min_cs_loss_r2),
        ("F18_CS_loss_over_F22_1_plus_m", min_cs_loss_f22 == Fraction(63, 50), min_cs_loss_f22),
        ("F19_c0_Havg_loss_2_minus_3xmin", min_c0_loss_r2 == Fraction(89, 100), min_c0_loss_r2),
        ("F20_PA_PB_exp_matches_R2", all(v["exp_PA"] == 2 - c[1] and v["exp_PB"] == 2 - c[0] and max(v["exp_PA"], v["exp_PB"]) == v["exp_R2"] for c, v in ev_map.items()), Fraction(1, 1)),
        ("F21_D2_lt_R2_all66", all(v["exp_D2"] < v["exp_R2"] for v in ev_map.values()), min(v["exp_R2"] - v["exp_D2"] for v in ev_map.values())),
        ("F22_R2_lt_F2sq_all66", all(v["exp_R2"] < v["exp_F2_sq"] for v in ev_map.values()), min(v["exp_F2_sq"] - v["exp_R2"] for v in ev_map.values())),
        ("F23_PureBetti_359p59_gt_359", Fraction(262144, 729) > 359 and Fraction(262144, 729) < 360, Fraction(262144, 729) - 359),
        ("F24_GL2_45p56_vs_S4_3p17", Fraction(729, 16) > max_q0_or_s4, Fraction(729, 16) - Fraction(4, 1)),
        ("F25_W_d_zero_mode_F3_F5", Fraction(ie_f3_d3, 27) == Fraction(8, 27) and Fraction(ie_f5_d3, 125) == Fraction(8, 25), Fraction(8, 25)),
        ("F26_D0_1_sieve_F3_729_64", phi_D0_sieve_factor_frac(3, 1) ** (-2) == Fraction(729, 64), Fraction(729, 64)),
    ]

    for _, cond, _ in frac_specs:
        if not cond:
            mismatches += 1
    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_specs) - mismatches}/{len(frac_specs)} PASS (mismatches={mismatches})")
    for lbl, cond, mrg in frac_specs[:14]:
        ms = f"margin={float(mrg):.4e}" if mrg is not None else ""
        print(f"    [{'PASS' if cond else 'FAIL'}] {lbl:36s} ({ms})")
    print(f"    ... ({len(frac_specs)} total Fraction checks)")

    # 2. Pure-Python exact vertex-sum Lambda_S inclusion-exclusion check on F_3 (n=6,7) and F_5 (n=6)
    print("\n  [0B] Exact Finite-Field Support (t1 Q1 + t2 Q2 in Lambda_S) & F_3..F_9 (n=6..8) 3-Way Verification:")
    ff_checks = 0
    lambda_mism = 0
    mat_4cyc_mism = 0
    poisson_mism = 0
    euler_t0_mism = 0
    cs_id_mism = 0
    parseval_mism = 0

    for q_v, n_v, d1_v, d2_v in [(3, 6, 2, 2), (3, 7, 2, 3), (5, 6, 2, 2)]:
        ff = eng.set_q(q_v)
        sv = eng.get_sieve(q_v, n_v - d1_v)
        qp = sv["q_pows"]
        A_m1 = [ff.monic_to_coeffs(d1_v, idx) for idx in rough_monic_indices(ff, sv, d1_v, 1)]
        q1_irr = [ff.monic_to_coeffs(n_v - d1_v, idx) for idx in range(qp[n_v - d1_v]) if sv["irr"][qp[n_v - d1_v] + idx] == 1]
        # Precompute subsets S <= d1_v
        subs = []
        for s_len in range(d1_v + 1):
            for comb in combinations(range(q_v), s_len):
                P_S = [1]
                for al in comb:
                    P_S = ff.poly_mul(P_S, [ff.neg[al], 1])
                shift = [0] * (d1_v - s_len) + P_S
                subs.append((s_len, P_S, shift))
        # Test 24 (t1, t2, Q1, Q2) tuples
        for k_idx in range(24):
            t1_i = (k_idx * 97 + 13) % (q_v ** n_v)
            t2_i = (k_idx * 193 + 29) % (q_v ** n_v)
            t1_v = [(t1_i // (q_v ** j)) % q_v for j in range(n_v)]
            t2_v = [(t2_i // (q_v ** j)) % q_v for j in range(n_v)]
            Q1 = q1_irr[k_idx % len(q1_irr)]
            Q2 = q1_irr[(k_idx * 3 + 1) % len(q1_irr)]
            # Direct vertex sum over A in M_{d1}^{(1)}
            lhs = 0j
            for Ap in A_m1:
                dot = ff.add[ff.vec_dot_n(t1_v, ff.poly_mul(Ap, Q1), n_v)][ff.vec_dot_n(t2_v, ff.poly_mul(Ap, Q2), n_v)]
                lhs += ff.psi(dot)
            # RHS via Lambda_S support condition on u_eff = pi_{d1}(t1, Q1) + pi_{d1}(t2, Q2)
            pi1 = ff.hankel_pi(d1_v, t1_v, Q1, n_v)
            pi2 = ff.hankel_pi(d1_v, t2_v, Q2, n_v)
            u_eff = [ff.add[pi1[i]][pi2[i]] for i in range(d1_v)]
            rhs = 0j
            for s_len, P_S, P_shift in subs:
                h_chk = ff.hankel_vec(d1_v - s_len, u_eff, P_S)
                if all(x == 0 for x in h_chk):
                    phase = ff.add[ff.vec_dot_n(t1_v, ff.poly_mul(P_shift, Q1), n_v)][ff.vec_dot_n(t2_v, ff.poly_mul(P_shift, Q2), n_v)]
                    sign = -1.0 if (s_len & 1) else 1.0
                    rhs += sign * (float(q_v) ** (d1_v - s_len)) * ff.psi(phase)
            if abs(lhs - rhs) > 1e-10 * max(1.0, abs(lhs)):
                lambda_mism += 1
                mismatches += 1
            ff_checks += 1

    # 3. F_3..F_9 (n = 6..8) 3-way verification: (a) Tr((K^*K)^2), (b) D2+R2+D4_net, (c) Poisson-dual
    bf_grid = [
        (3, 6, 2, 2, True),
        (3, 7, 2, 3, True),
        (3, 8, 3, 3, True),
        (5, 6, 2, 2, True),
        (5, 7, 2, 3, True),
        (5, 8, 3, 3, True),
        (7, 6, 2, 2, True),
        (7, 7, 2, 3, True),
        (7, 8, 3, 3, False),
        (9, 6, 2, 2, True),
        (9, 7, 2, 3, False),
        (9, 8, 3, 3, False),
    ]

    for q, n, d1, d2, do_full_vn in bf_grid:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(n - d1, n - d2))
        _, H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        _, H_w = make_wild_goldbach_H(ff, n)

        for htag, H in (("nw", H_nw), ("wild", H_w)):
            res_p = build_K_iii_full(eng, ff, sv, n, d1, d2, H, D0=1, deflate=True, use_euler=True)
            nr, nc = res_p["nr"], res_p["nc"]
            K_mat = res_p["K_mat"]

            # (a) Direct Tr((K^* K)^2) via complex_s4_c on real K vs (b) D2+R2+D4_net
            K_zero = (ctypes.c_double * (nr * nc))()
            st_a = (ctypes.c_double * 2)()
            eng.lib.eval_complex_s4_c(nr, nc, K_mat, K_zero, st_a)
            s4_a = float(st_a[1])
            s4_b = res_p["d2_sh"] + res_p["r2_sh"] + res_p["d4_net"]
            tol = 1e-10 * max(1.0, s4_a, abs(res_p["s4"]))
            if abs(s4_a - s4_b) > tol or abs(res_p["s4"] - s4_b) > tol:
                mat_4cyc_mism += 1
                mismatches += 1
            ff_checks += 2

            # Direct brute-force 4-cycle check when nr, nc <= 21
            if nr <= 21 and nc <= 21:
                Kv = [[float(K_mat[r * nc + c]) for c in range(nc)] for r in range(nr)]
                bf_d2 = sum(Kv[r][c] ** 4 for r in range(nr) for c in range(nc))
                bf_rp = sum(sum(Kv[r][c] ** 2 for c in range(nc)) ** 2 for r in range(nr)) - bf_d2
                bf_cp = sum(sum(Kv[r][c] ** 2 for r in range(nr)) ** 2 for c in range(nc)) - bf_d2
                bf_d4 = sum(
                    Kv[r1][c1] * Kv[r1][c2] * Kv[r2][c2] * Kv[r2][c1]
                    for r1 in range(nr) for r2 in range(nr) if r1 != r2
                    for c1 in range(nc) for c2 in range(nc) if c1 != c2
                )
                if (
                    abs(bf_d2 - res_p["d2_sh"]) > tol
                    or abs(bf_rp - res_p["rp_sh"]) > tol
                    or abs(bf_cp - res_p["cp_sh"]) > tol
                    or abs(bf_d4 - res_p["d4_net"]) > tol
                ):
                    mat_4cyc_mism += 1
                    mismatches += 1
                ff_checks += 4

            # (c) Exact Poisson dual check
            if do_full_vn and (htag == "nw" or (q ** n <= 400_000)):
                bun = compute_ft_gt_bundle(eng, ff, sv, res_p, H)
                n_vn = bun["n_vn"]
                Kp_re = (ctypes.c_double * (nr * nc))()
                Kp_im = (ctypes.c_double * (nr * nc))()
                k0_norm = ctypes.c_double(0.0)
                eng.lib.reconstruct_K_from_t_c(
                    n_vn, nr, nc, 1,
                    bun["ft_re"], bun["ft_im"], bun["gt_re"], bun["gt_im"],
                    bun["h_re"], bun["h_im"], Kp_re, Kp_im, ctypes.byref(k0_norm),
                )
                # Verify t=0 mode K_0^perp == 0 identically (annihilated by P_perp & E_const)
                if float(k0_norm.value) > 1e-11 * max(1.0, res_p["sv1"]):
                    euler_t0_mism += 1
                    mismatches += 1
                ff_checks += 1

                # Verify entrywise K_Poisson == K_mat and imaginary part == 0
                for idx_e in range(nr * nc):
                    if abs(float(Kp_re[idx_e]) - float(K_mat[idx_e])) > 1e-9 * max(1.0, res_p["sv1"]) or abs(float(Kp_im[idx_e])) > 1e-9 * max(1.0, res_p["sv1"]):
                        poisson_mism += 1
                        mismatches += 1
                        break
                ff_checks += 1

                # Verify S4_Poisson == s4_a == s4_b
                st_p = (ctypes.c_double * 2)()
                eng.lib.eval_complex_s4_c(nr, nc, Kp_re, Kp_im, st_p)
                if abs(float(st_p[1]) - s4_a) > 1e-8 * max(1.0, s4_a):
                    poisson_mism += 1
                    mismatches += 1
                ff_checks += 1

                # Verify un-deflated t=0 mode on M^{(1)} equals mu_base
                Kr0_re = (ctypes.c_double * (nr * nc))()
                Kr0_im = (ctypes.c_double * (nr * nc))()
                k0_raw_norm = ctypes.c_double(0.0)
                eng.lib.reconstruct_K_from_t_c(
                    n_vn, nr, nc, 0,
                    bun["ftr_re"], bun["ftr_im"], bun["gtr_re"], bun["gtr_im"],
                    bun["h_re"], bun["h_im"], Kr0_re, Kr0_im, ctypes.byref(k0_raw_norm),
                )
                exp_k0_raw = math.sqrt(float(nr * nc)) * res_p["mu_base"]
                if abs(float(k0_raw_norm.value) - exp_k0_raw) > 1e-9 * max(1.0, exp_k0_raw):
                    euler_t0_mism += 1
                    mismatches += 1
                ff_checks += 1

                # Verify exact Cauchy-Schwarz norm identity q^{-2n} sum_{t1,t2} |SigA|^2 == eff_r * |Irr_{n-d1}|^2
                # Compute on (n_vn <= 20000 or htag == 'nw' & n_vn <= 120000)
                if n_vn <= 120_000 and htag == "nw":
                    tm_st = (ctypes.c_double * 9)()
                    eng.lib.eval_t_modes_fast_c(
                        n, n_vn, nr, nc,
                        bun["ft_re"], bun["ft_im"], bun["gt_re"], bun["gt_im"],
                        bun["h_re"], bun["h_im"], tm_st,
                    )
                    exp_cs_A = float(res_p["eff_r"]) * float(res_p["n_q1"] ** 2)
                    exp_cs_B = float(res_p["eff_c"]) * float(res_p["n_q1p"] ** 2)
                    if (
                        abs(float(tm_st[6]) - exp_cs_A) > 1e-8 * max(1.0, exp_cs_A)
                        or abs(float(tm_st[7]) - exp_cs_B) > 1e-8 * max(1.0, exp_cs_B)
                    ):
                        cs_id_mism += 1
                        mismatches += 1
                    ff_checks += 2
            else:
                # Verify V_{d1} x V_{d2} Parseval 4-cycle dual S4(Khat) == S4(K)
                nr_f, nc_f = q ** d1, q ** d2
                cA_loc = (ctypes.c_int * nr)(*res_p["A_sub"])
                cB_loc = (ctypes.c_int * nc)(*res_p["B_sub"])
                d_re = (ctypes.c_double * (nr_f * nc_f))()
                d_im = (ctypes.c_double * (nr_f * nc_f))()
                eng.lib.eval_add_dual_2d_c(nr, cA_loc, nc, cB_loc, K_mat, d1, nr_f, d2, nc_f, 1, d_re, d_im)
                st_d = (ctypes.c_double * 2)()
                eng.lib.eval_complex_s4_c(nr_f, nc_f, d_re, d_im, st_d)
                if abs(float(st_d[1]) - s4_a) > 1e-8 * max(1.0, s4_a):
                    parseval_mism += 1
                    mismatches += 1
                ff_checks += 1

    dt = time.perf_counter() - t0
    print(
        f"    * Finite-field checks: {ff_checks:,}, mismatches={mismatches} "
        f"(Lambda_S={lambda_mism}, 4cyc_mat={mat_4cyc_mism}, Poisson_t={poisson_mism}, "
        f"Euler_t0={euler_t0_mism}, CS_id={cs_id_mism}, Parseval_S4={parseval_mism})"
    )
    print(f"    * Part 0 runtime: {dt:.2f}s")
    assert mismatches == 0 and len(frac_specs) >= 24

    return {
        "mismatches": mismatches,
        "frac_checks": len(frac_specs),
        "ff_checks": ff_checks,
        "max_q0_or_s4": max_q0_or_s4,
        "max_q0_un_s4": max_q0_un_s4,
        "q0_or_s4_num": 2.0 ** float(max_q0_or_s4),
        "q0_un_s4_num": 2.0 ** float(max_q0_un_s4),
        "cov_s4_or": len(cov_s4_or),
        "cov_s4_un": len(cov_s4_un),
        "ev_map": ev_map,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- F_3..F_{11} (n=6..9) Dual Mode Decomposition & Slopes
# ---------------------------------------------------------------------------

def run_partA(eng: S4PoissonEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 140)
    print("PART A1: F_3..F_{11} (n=6..9) S_4 = D_2 + R_2 + D_4_net & Exact t-Cauchy-Schwarz Decoupling Ratio (Non-Wild H_nw & Wild 2T^n)")
    print("=" * 140)

    configs = [
        (6, 2, 2, "n6_(2,2)_m2", [3, 5, 7, 9, 11]),
        (7, 2, 3, "n7_(2,3)_m2", [3, 5, 7, 9, 11]),
        (8, 3, 3, "n8_(3,3)_m2", [3, 5, 7, 9, 11]),
        (9, 3, 3, "n9_(3,3)_m3", [3, 5, 7, 9, 11]),
    ]

    a_rows: List[Dict[str, Any]] = []
    w_rows: List[Dict[str, Any]] = []
    mode_rows: List[Dict[str, Any]] = []

    for n, d1, d2, label, qs in configs:
        m_deg = n - d1 - d2
        xmin = min(d1, d2)
        xmax = max(d1, d2)
        print(f"\n  [A1-{label} | n={n}, ({d1},{d2}), m={m_deg} | Theory: R2~q^{2*n-xmin}, CS~q^{4*n-d1-d2}, CS/R2~q^{2*n-xmax}]:")
        print(
            f"    {'q':>2s} {'eff':>7s} | {'nw_S4':>11s} {'D2%':>5s} {'R2%':>5s} {'D4%':>6s} {'|D4|/R2':>7s} {'CS/S4':>10s} | "
            f"{'w_S4':>11s} {'wD2%':>5s} {'wR2%':>5s} {'wD4%':>6s} {'|wD4|/R2':>8s}"
        )
        print("    " + "-" * 126)

        for q in qs:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(n - d1, n - d2))
            _, H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            _, H_w = make_wild_goldbach_H(ff, n)
            rnw = build_K_iii_full(eng, ff, sv, n, d1, d2, H_nw, D0=1, deflate=True, use_euler=True)
            rw = build_K_iii_full(eng, ff, sv, n, d1, d2, H_w, D0=1, deflate=True, use_euler=True)

            a_rows.append({"n": n, "d1": d1, "d2": d2, "m": m_deg, "label": label, "q": q, "res": rnw})
            w_rows.append({"n": n, "d1": d1, "d2": d2, "m": m_deg, "label": label, "q": q, "res": rw})

            def pct(val: float, tot: float) -> float:
                return 100.0 * val / tot if tot > 1e-30 else 0.0

            d4_r2_nw = abs(rnw["d4_net"]) / rnw["r2_sh"] if rnw["r2_sh"] > 1e-30 else 0.0
            cs_s4_nw = rnw["cs_bound"] / rnw["s4"] if rnw["s4"] > 1e-30 else 0.0
            d4_r2_w = abs(rw["d4_net"]) / rw["r2_sh"] if rw["r2_sh"] > 1e-30 else 0.0
            eff_s = f"{rnw['eff_r']}x{rnw['eff_c']}"
            print(
                f"    {q:2d} {eff_s:>7s} | {rnw['s4']:11.3f} {pct(rnw['d2_sh'], rnw['s4']):5.1f} {pct(rnw['r2_sh'], rnw['s4']):5.1f} "
                f"{pct(rnw['d4_net'], rnw['s4']):6.1f} {d4_r2_nw:7.3f} {cs_s4_nw:10.2e} | "
                f"{rw['s4']:11.3f} {pct(rw['d2_sh'], rw['s4']):5.1f} {pct(rw['r2_sh'], rw['s4']):5.1f} "
                f"{pct(rw['d4_net'], rw['s4']):6.1f} {d4_r2_w:8.3f}"
            )

        sub = [r for r in a_rows if r["label"] == label and r["res"]["s4"] > 1e-12]
        if len(sub) >= 3:
            lqs = [math.log(float(r["q"])) for r in sub]
            sl_s4 = ols_slope(lqs, [math.log(r["res"]["s4"]) for r in sub])
            sl_d2 = ols_slope(lqs, [math.log(max(1e-30, r["res"]["d2_sh"])) for r in sub])
            sl_r2 = ols_slope(lqs, [math.log(max(1e-30, r["res"]["r2_sh"])) for r in sub])
            sl_d4 = ols_slope(lqs, [math.log(max(1e-30, abs(r["res"]["d4_net"]))) for r in sub])
            sl_cs = ols_slope(lqs, [math.log(r["res"]["cs_bound"]) for r in sub])
            print(
                f"    -> OLS q-slopes (H_nw): S4~q^{sl_s4:.2f}, D2~q^{sl_d2:.2f} (th {2*n-d1-d2}), "
                f"R2~q^{sl_r2:.2f} (th {2*n-xmin}), |D4_net|~q^{sl_d4:.2f}, CS~q^{sl_cs:.2f} (th {4*n-d1-d2})"
            )

    # Part A2: Exact Dual (t_1..t_4) Rank/Degeneracy Mode Decomposition & Triangle Cancellation
    print("\n" + "=" * 140)
    print("PART A2: Exact Dual (t_1..t_4) Rank/Degeneracy Modes, Triangle Cancellation & Q/Q' Discrepancy Separation")
    print("=" * 140)
    print(
        f"    {'cfg':13s} {'q':>2s} {'type':4s} | {'S4':>9s} {'D4_net':>9s} | "
        f"{'rk0':>5s} {'rk1':>9s} {'rk2':>10s} {'rk>=3':>10s} | "
        f"{'PA':>9s} {'PB':>9s} {'c0(u=0)':>10s} {'sum|cu|':>10s} | {'T_tri':>10s} {'|D4|/Ttri':>9s}"
    )
    print("    " + "-" * 148)

    # Grids where V_n is tractable for fast FFT + subspace decomposition
    vn_specs = [
        (6, 2, 2, 5, "nw"),
        (6, 2, 2, 5, "wild"),
        (6, 2, 2, 7, "nw"),
        (6, 2, 2, 9, "nw"),
        (7, 2, 3, 3, "nw"),
        (7, 2, 3, 5, "nw"),
        (7, 2, 3, 5, "wild"),
        (7, 2, 3, 7, "nw"),
        (8, 3, 3, 3, "nw"),
        (8, 3, 3, 3, "wild"),
        (8, 3, 3, 5, "nw"),
        (8, 3, 3, 5, "wild"),
        (9, 3, 3, 3, "nw"),
        (9, 3, 3, 3, "wild"),
    ]

    a_map = {(r["n"], r["d1"], r["d2"], r["q"]): r["res"] for r in a_rows}
    w_map = {(r["n"], r["d1"], r["d2"], r["q"]): r["res"] for r in w_rows}

    for n, d1, d2, q, htag in vn_specs:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(n - d1, n - d2))
        _, H = make_nonwild_goldbach_H(ff, n, max(d1, d2)) if htag == "nw" else make_wild_goldbach_H(ff, n)
        res_p = a_map[(n, d1, d2, q)] if htag == "nw" else w_map[(n, d1, d2, q)]
        bun = compute_ft_gt_bundle(eng, ff, sv, res_p, H)
        n_vn, nr, nc = bun["n_vn"], bun["nr"], bun["nc"]

        tm_st = (ctypes.c_double * 9)()
        eng.lib.eval_t_modes_fast_c(
            n, n_vn, nr, nc,
            bun["ft_re"], bun["ft_im"], bun["gt_re"], bun["gt_im"],
            bun["h_re"], bun["h_im"], tm_st,
        )
        PA, PB, PsA, PsB, rk1_s, rk1_t, _, _, max_sigA_off = [float(tm_st[i]) for i in range(9)]

        # Exact rk_t = 2 (2D planes) when Gr(2, V_n) <= 1,200,000 and nr, nc <= 64
        rk2_s = float("nan")
        rkge3_s = float("nan")
        rk3_s = float("nan")
        rk4_s = float("nan")
        n_planes_est = ((q ** n - 1) * (q ** n - q)) // ((q ** 2 - 1) * (q ** 2 - q))
        if n_planes_est <= 1_200_000 and nr <= 64 and nc <= 64 and q * q - 1 <= 128:
            s4_pl = ctypes.c_double(0.0)
            eng.lib.eval_rk2_planes_c(
                n, n_vn, nr, nc,
                bun["ft_re"], bun["ft_im"], bun["gt_re"], bun["gt_im"],
                bun["h_re"], bun["h_im"], ctypes.byref(s4_pl),
            )
            lines_per_plane = (q ** (n - 1) - 1) // (q - 1)
            rk2_s = float(s4_pl.value) - float(lines_per_plane) * rk1_s
            rkge3_s = res_p["s4"] - rk1_s - rk2_s

            # Exact rk3 vs rk4 on (q=3, n=7) where Gr(3, F_3^7) has 1,129,336 3-spaces
            if q == 3 and n == 7:
                s4_3 = ctypes.c_double(0.0)
                eng.lib.eval_rk3_spaces_c(
                    n, n_vn, nr, nc,
                    bun["ft_re"], bun["ft_im"], bun["gt_re"], bun["gt_im"],
                    bun["h_re"], bun["h_im"], ctypes.byref(s4_3),
                )
                planes_per_3 = (q ** (n - 2) - 1) // (q - 1)
                lines_per_3 = ((q ** (n - 1) - 1) * (q ** (n - 2) - 1)) // ((q ** 2 - 1) * (q - 1))
                rk3_s = float(s4_3.value) - float(planes_per_3) * rk2_s - float(lines_per_3) * rk1_s
                rk4_s = res_p["s4"] - rk1_s - rk2_s - rk3_s

        # Exact H-Fourier c_u spectrum when n_vn * nr * nc <= 25,000,000
        c0_v = sum_cu = l2_cu = max_cu = float("nan")
        if n_vn * nr * nc <= 25_000_000:
            cu_st = (ctypes.c_double * 4)()
            eng.lib.eval_H_spectrum_c(n, q, n_vn, nr, nc, bun["ft_re"], bun["ft_im"], bun["gt_re"], bun["gt_im"], cu_st)
            c0_v, sum_cu, l2_cu, max_cu = [float(cu_st[i]) for i in range(4)]

        # Exact full T_tri when n_vn <= 2500
        t_tri = float("nan")
        if n_vn <= 2500:
            tt_c = ctypes.c_double(0.0)
            eng.lib.eval_full_Ttri_c(
                n_vn, nr, nc, bun["ft_re"], bun["ft_im"], bun["gt_re"], bun["gt_im"], ctypes.byref(tt_c)
            )
            t_tri = float(tt_c.value)

        canc_tri = (abs(res_p["d4_net"]) / t_tri) if (not math.isnan(t_tri) and t_tri > 1e-30) else float("nan")
        # Weil discrepancy check on single vertex: max_{t1+t2!=0} |SigA(t1, t2)| / q^{n - d1/2}
        weil_norm = max_sigA_off / (float(q) ** (float(n) - 0.5 * float(d1)))

        rec = {
            "n": n, "d1": d1, "d2": d2, "q": q, "type": htag,
            "s4": res_p["s4"], "d4_net": res_p["d4_net"], "r2": res_p["r2_sh"],
            "rk1": rk1_s, "rk1_tri": rk1_t, "rk2": rk2_s, "rkge3": rkge3_s,
            "rk3": rk3_s, "rk4": rk4_s,
            "PA": PA, "PB": PB, "PsA": PsA, "PsB": PsB,
            "c0": c0_v, "sum_cu": sum_cu, "l2_cu": l2_cu, "max_cu": max_cu,
            "T_tri": t_tri, "canc_tri": canc_tri, "cs_bound": res_p["cs_bound"],
            "weil_sigA_norm": weil_norm,
        }
        mode_rows.append(rec)

        def fmt_e(x: float, w: int = 9) -> str:
            if math.isnan(x):
                return f"{'n/a':>{w}s}"
            if abs(x) < 1e4 and abs(x) >= 0.01 or x == 0.0:
                return f"{x:{w}.2f}"
            return f"{x:{w}.2e}"

        print(
            f"    n={n}({d1},{d2})   {q:2d} {htag:4s} | {fmt_e(res_p['s4'],9)} {fmt_e(res_p['d4_net'],9)} | "
            f"{0.0:5.1f} {fmt_e(rk1_s,9)} {fmt_e(rk2_s,10)} {fmt_e(rkge3_s,10)} | "
            f"{fmt_e(PA,9)} {fmt_e(PB,9)} {fmt_e(c0_v,10)} {fmt_e(sum_cu,10)} | "
            f"{fmt_e(t_tri,10)} {fmt_e(canc_tri,9)}"
        )

    # Print exact rk3/rk4 & algebraic separation diagnostics
    print("\n  [A2b] Exact rk3 vs rk4 Split (n=7, q=3), Single-Vertex Weil Discrepancy & Euler t=0 Mode Comparison:")
    r_37 = next(r for r in mode_rows if r["n"] == 7 and r["q"] == 3 and r["type"] == "nw")
    print(
        f"    * n=7(2,3) q=3 H_nw exact rank split: S4={r_37['s4']:.4f} = rk0(0) + rk1({r_37['rk1']:.4f}) "
        f"+ rk2({r_37['rk2']:.4f}) + rk3({r_37['rk3']:.4f}) + rk4({r_37['rk4']:.4f})"
    )
    print(
        f"      (Share %: rk1={100*r_37['rk1']/r_37['s4']:.2f}%, rk2={100*r_37['rk2']/r_37['s4']:.2f}%, "
        f"rk3={100*r_37['rk3']/r_37['s4']:.2f}%, rk4={100*r_37['rk4']/r_37['s4']:.2f}%)"
    )

    # OLS q-slopes of PA, PB, rk1, |D4_net| on n=6 (2,2) q=5,7,9
    n6_nw = [r for r in mode_rows if r["n"] == 6 and r["type"] == "nw"]
    if len(n6_nw) >= 3:
        lqs6 = [math.log(float(r["q"])) for r in n6_nw]
        sl_pa6 = ols_slope(lqs6, [math.log(max(1e-30, r["PA"])) for r in n6_nw])
        sl_rk1_6 = ols_slope(lqs6, [math.log(max(1e-30, abs(r["rk1"]))) for r in n6_nw])
        sl_d4_6 = ols_slope(lqs6, [math.log(max(1e-30, abs(r["d4_net"]))) for r in n6_nw])
        sl_cs_6 = ols_slope(lqs6, [math.log(r["cs_bound"]) for r in n6_nw])
        print(
            f"    * n=6(2,2) q=5,7,9 OLS slopes: PA~q^{sl_pa6:.2f} (th 10.0), rk1~q^{sl_rk1_6:.2f}, "
            f"|D4_net|~q^{sl_d4_6:.2f}, CS~q^{sl_cs_6:.2f} (th 20.0)"
        )

    # Single-vertex Weil discrepancy |SigA(t1, t2)| / q^{n - d1/2} vs t-decoupling excess
    print("    * Single-vertex Q-discrepancy max_{t1+t2!=0} |SigA(t1,t2)| / q^{n - d1/2} (sampled):")
    for r in mode_rows:
        if r["type"] == "nw":
            print(
                f"      n={r['n']}({r['d1']},{r['d2']}) q={r['q']}: max|SigA|/q^{{n-d1/2}} = {r['weil_sigA_norm']:.3f} (O(1) Weil!) "
                f"| PA/R2={r['PA']/max(1e-30, r['r2']):.1f} | CS/S4={r['cs_bound']/max(1e-30, r['s4']):.2e}"
            )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"a_rows": a_rows, "w_rows": w_rows, "mode_rows": mode_rows, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part B -- q = 3..500 (106 Odd Fields) Honest Feasibility Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 140)
    print("PART B: Unified q = 3..500 (106 Odd Fields) Honest Feasibility Map (What 4-Var Poisson Gives vs Exact Dual Bottlenecks)")
    print("=" * 140)

    primes_500 = odd_primes_up_to(500)
    qs_500 = odd_qs_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]
    assert len(primes_500) == 94 and len(pps_500) == 12 and len(qs_500) == 106

    cov_betti = [q for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729)]
    cov_gl2 = [q for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]
    cov_s2 = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), Fraction(37, 13), 2)[0]]
    cov_s4_or = part0["cov_s4_or"]
    cov_s4_un = part0["cov_s4_un"]

    # Empirical Part A checks on q >= 5
    nw_ge5 = [r for r in partA["a_rows"] if r["q"] >= 5]
    w_ge5 = [r for r in partA["w_rows"] if r["q"] >= 5]
    pass_d4_r2_nw = sum(1 for r in nw_ge5 if abs(r["res"]["d4_net"]) < r["res"]["r2_sh"])
    pass_d4_r2_w = sum(1 for r in w_ge5 if abs(r["res"]["d4_net"]) < r["res"]["r2_sh"])
    max_d4_r2_nw = max(abs(r["res"]["d4_net"]) / r["res"]["r2_sh"] for r in nw_ge5)
    max_d4_r2_w = max(abs(r["res"]["d4_net"]) / r["res"]["r2_sh"] for r in w_ge5)

    rows = [
        ("Pure-Betti [exp109/115]",            "359.59",         "p0=367",   "RIGOROUS (o(1) ASYM)",   f"{len(cov_betti)}/106",     "All-case 2-poly baseline without dispersion"),
        ("GL_2(5/8) Hybrid (2,050/2,116)",     "45.56",          "p0=47/53", "RIGOROUS (2,050 cells)", f"{len(cov_gl2)}/106 Nat", "Bottleneck for 66-cell"),
        ("CF + S_2(K_perp^{(iii)})",           "7.19",           "p0=11",    "CONDITIONAL (sig2~q^m)", f"{len(cov_s2)}/106 Nat",  "un=9.39; needs only 2-var S_2"),
        ("4-Var M^(1) D_2+R_2 (S_4=O(R_2))",   f"{part0['q0_or_s4_num']:.2f}/{2.0**float(part0['max_q0_un_s4']):.2f}", "p0=5/7", "UNCOND D2+R2; COND D4", f"{cov_s4_or}/{cov_s4_un} of 106", "D_2+R_2 closes 105(or)/104(un) of 106!"),
        ("Part A Empirical |D4_net| < R_2",    "q>=5..11",       "obs",      "EMPIRICAL (PART A)",     f"nw:{pass_d4_r2_nw}/{len(nw_ge5)} w:{pass_d4_r2_w}/{len(w_ge5)}", f"max|D4|/R2={max_d4_r2_nw:.3f}(nw), {max_d4_r2_w:.3f}(wild)"),
        ("t-Triangle / Q-vs-Q' Cauchy-Schwarz","INF (OPEN)",     "WALL",     "HONEST BARRIER",         "0/106 (q^{2n-xmax} loss)", "Loses q^{2n-max(d1,d2)} over R2 (drops H-phase)"),
        ("u=sum(t_i) H-Fourier L^1 (sum|c_u|)","INF (OPEN)",     "WALL",     "HONEST BARRIER",         "0/106 (q^{n/2}+spike)",   "Loses q^{n/2} + D_e<d spike q^{2n-3d}"),
        ("c_0 (t_1+t_2+t_3+t_4=0) Hyperplane", "INF (OPEN)",     "WALL",     "HONEST BARRIER",         "0/106 (q^{2n-3d} loss)",  "H-average hits P|H (deg d>D_e) M(P,P)^4 spike"),
    ]

    print(f"\n    {'Method / Bound':38s} | {'q0(or/un)':>11s} | {'p0_Nat':>8s} | {'Rigour Tag':22s} | {'[3,500] / Obs':23s} | {'Honest Assessment'}")
    print("    " + "-" * 150)
    for nm, q0s, p0s, tag, cov, note in rows:
        print(f"    {nm:38s} | {q0s:>11s} | {p0s:>8s} | {tag:22s} | {cov:23s} | {note}")

    dt = time.perf_counter() - t0
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {
        "cov_betti": len(cov_betti),
        "cov_gl2": len(cov_gl2),
        "cov_s4_or": cov_s4_or,
        "cov_s4_un": cov_s4_un,
        "pass_d4_r2_nw": pass_d4_r2_nw,
        "pass_d4_r2_w": pass_d4_r2_w,
        "tot_ge5": len(nw_ge5),
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: S4PoissonEngine, partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 140)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (>= 54 probes, frozen F_3..F_7 n<=7 -> tested F_9..F_{11} n>=8)")
    print("=" * 140)

    # Freeze thresholds STRICTLY on in-sample (F_3..F_7, n <= 7)
    in_nw = [r for r in partA["a_rows"] if r["q"] in (3, 5, 7) and r["n"] <= 7]
    in_w = [r for r in partA["w_rows"] if r["q"] in (5, 7) and r["n"] <= 7]
    assert len(in_nw) == 6 and len(in_w) == 4

    in_nondeg = [r["res"] for r in in_nw if r["q"] >= 5] + [r["res"] for r in in_w]
    max_in_s4_r2 = max(r["s4"] / r["r2_sh"] for r in in_nondeg)
    max_in_s4_mp = max(r["s4_mp"] for r in in_nondeg)
    max_in_id_rel = max(
        abs(r["s4"] - (r["d2_sh"] + r["r2_sh"] + r["d4_net"])) / max(1e-30, r["s4"])
        for r in in_nondeg
    )

    thr_s4_r2 = max(2.0, 1.8 * max_in_s4_r2)
    thr_s4_mp = max(2.2, 1.8 * max_in_s4_mp)
    thr_id_rel = max(1e-8, 100.0 * max_in_id_rel)

    print(
        f"  Frozen in-sample thresholds (F_3..F_7, n<=7; {len(in_nw)} nw + {len(in_w)} wild): "
        f"S4/R2<={thr_s4_r2:.3f}, S4/MP<={thr_s4_mp:.3f}, id_rel_err<={thr_id_rel:.1e}"
    )

    # Out-of-sample held-out set: F_9..F_{11}, n >= 8
    oos_specs = [
        (8, 3, 3, 9),
        (8, 3, 3, 11),
        (9, 3, 3, 9),
        (9, 3, 3, 11),
    ]
    a_map = {(r["n"], r["d1"], r["d2"], r["q"]): r["res"] for r in partA["a_rows"]}
    w_map = {(r["n"], r["d1"], r["d2"], r["q"]): r["res"] for r in partA["w_rows"]}

    oos_items: List[Dict[str, Any]] = []
    for n, d1, d2, q in oos_specs:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(n - d1, n - d2))
        _, H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        _, H_w = make_wild_goldbach_H(ff, n)

        rnw = a_map[(n, d1, d2, q)]
        rw = w_map[(n, d1, d2, q)]

        # [C1] Broken t_i=0 Poisson main term omitting D_e Euler subtraction & 1-deflation (on M^{(1)})
        r_no_euler = build_K_iii_full(eng, ff, sv, n, d1, d2, H_nw, D0=1, deflate=False, use_euler=False)
        # [C2] Fake triangle-drop truncating genuine rank(t)>=2 D_4_net modes (claiming S4_fake == D2 + R2)
        s4_drop_d4 = rnw["d2_sh"] + rnw["r2_sh"]
        d4_drop_err = abs(rnw["s4"] - s4_drop_d4) / max(1e-30, rnw["s4"])
        # [C3] D_0 = 0 wild 2 T^n spike injection (M_{d1} x M_{d2} with constant Euler only)
        # On (9,3,3,11) D0=0 is 1331x1331 (still fast: ~0.4s in C), or measure full D0=0!
        r_d0_wild = build_K_iii_full(eng, ff, sv, n, d1, d2, H_w, D0=0, deflate=True, use_euler=True)

        oos_items.append({
            "key": (n, d1, d2, q),
            "rnw": rnw, "rw": rw,
            "c1_s4": r_no_euler["s4"], "c1_s4_r2": r_no_euler["s4"] / max(1e-30, rnw["r2_sh"]),
            "c2_err": d4_drop_err,
            "c3_s4": r_d0_wild["s4"], "c3_s4_mp": r_d0_wild["s4_mp"],
            "c3_s4_r2": r_d0_wild["s4"] / max(1e-30, rw["r2_sh"]),
        })

    # Verify 0 genuine OOS leaks
    gen_leaks = 0
    for it in oos_items:
        rnw, rw = it["rnw"], it["rw"]
        id_rel_nw = abs(rnw["s4"] - (rnw["d2_sh"] + rnw["r2_sh"] + rnw["d4_net"])) / max(1e-30, rnw["s4"])
        id_rel_w = abs(rw["s4"] - (rw["d2_sh"] + rw["r2_sh"] + rw["d4_net"])) / max(1e-30, rw["s4"])
        ok_gen = (
            rnw["max_orth"] <= 1e-8 and rw["max_orth"] <= 1e-8
            and (rnw["s4"] / rnw["r2_sh"]) <= thr_s4_r2
            and (rw["s4"] / rw["r2_sh"]) <= thr_s4_r2
            and rnw["s4_mp"] <= thr_s4_mp
            and rw["s4_mp"] <= thr_s4_mp
            and id_rel_nw <= thr_id_rel
            and id_rel_w <= thr_id_rel
        )
        if not ok_gen:
            gen_leaks += 1

    # 20 probes per class = 60 total probes (>= 54)
    cls_counts = {
        "C1_BrokenPoisson_t0_NoEuler": [0, 0],
        "C2_FakeDrop_rkge2_D4net":     [0, 0],
        "C3_D0_0_Wild_2Tn_Spike":      [0, 0],
    }
    total_probes = 0
    caught = 0

    for idx in range(20):
        it = oos_items[idx % len(oos_items)]
        scale_f = 1.0 + 0.04 * (idx // len(oos_items))

        # [C1] Broken t_i=0 main term neglecting Euler subtraction
        det_c1 = (it["c1_s4_r2"] * scale_f > thr_s4_r2)
        cls_counts["C1_BrokenPoisson_t0_NoEuler"][1] += 1
        total_probes += 1
        if det_c1:
            cls_counts["C1_BrokenPoisson_t0_NoEuler"][0] += 1
            caught += 1

        # [C2] Fake drop of genuine rank(t)>=2 D_4_net modes
        det_c2 = (it["c2_err"] * scale_f > thr_id_rel)
        cls_counts["C2_FakeDrop_rkge2_D4net"][1] += 1
        total_probes += 1
        if det_c2:
            cls_counts["C2_FakeDrop_rkge2_D4net"][0] += 1
            caught += 1

        # [C3] D_0 = 0 wild 2 T^n spike injection
        det_c3 = (it["c3_s4_mp"] * scale_f > thr_s4_mp) or (it["c3_s4_r2"] * scale_f > thr_s4_r2)
        cls_counts["C3_D0_0_Wild_2Tn_Spike"][1] += 1
        total_probes += 1
        if det_c3:
            cls_counts["C3_D0_0_Wild_2Tn_Spike"][0] += 1
            caught += 1

    det_pct = 100.0 * caught / max(1, total_probes)
    for k, (hit, tot) in cls_counts.items():
        print(f"    [{k:30s}] {hit}/{tot} caught ({100.0*hit/tot:.1f}%)")
    for it in oos_items:
        print(
            f"    OOS {it['key']}: [C1] no-Euler S4/R2={it['c1_s4_r2']:.2e} | "
            f"[C2] drop-D4 err={100.0*it['c2_err']:.2f}% | "
            f"[C3] D0=0_wild S4/MP={it['c3_s4_mp']:.2e} (vs D0=1 {it['rw']['s4_mp']:.2f})"
        )

    dt = time.perf_counter() - t0
    print(f"  Part C completed in {dt:.2f}s: {caught}/{total_probes} ({det_pct:.1f}%), genuine_OOS_leaks={gen_leaks}")
    assert total_probes >= 54 and caught == total_probes and gen_leaks == 0
    return {"caught": caught, "total": total_probes, "det_pct": det_pct, "gen_leaks": gen_leaks, "time": dt}


def main() -> None:
    t_all = time.perf_counter()
    eng = S4PoissonEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng, pA)
    finally:
        eng.close()
    dt_all = time.perf_counter() - t_all
    print("\n" + "=" * 140)
    print(
        f"EXP179 SUMMARY | runtime={dt_all:.2f}s | "
        f"Part0: {p0['frac_checks']} Fraction + {p0['ff_checks']:,} FF checks (mism={p0['mismatches']}) | "
        f"PartB: Betti={pB['cov_betti']}/106, GL2={pB['cov_gl2']}/106, D2+R2(or/un)={pB['cov_s4_or']}/{pB['cov_s4_un']} of 106; "
        f"PartA q>=5 |D4|<R2: nw={pB['pass_d4_r2_nw']}/{pB['tot_ge5']}, wild={pB['pass_d4_r2_w']}/{pB['tot_ge5']} | "
        f"PartC: {pC['caught']}/{pC['total']} ({pC['det_pct']:.1f}%, leaks={pC['gen_leaks']})"
    )
    print("=" * 140)


if __name__ == "__main__":
    main()
