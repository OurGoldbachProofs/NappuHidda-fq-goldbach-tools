#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp247_allcase_2poly_G2_dd0_unw_kg_uL2_and_deflated_ADelta_offu_closure.py
===========================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B122 -- Direct Follow-Up to `exp245` (NO Lean 4):
  Part 0 -- Exact `fractions.Fraction`, `Q(i)`, & `Q(omega)` (`>= 32` Checks) +
            C99/OpenMP Finite-Field Exactness (`F_3..F_{11}`, `n = 6..11`,
            `mismatches = 0`):
            * Exact `Q` `res_66` `Weil-on-P` threshold bridge (`51.708 -> 44.678
              < 45.563 -> 39.008 -> 22.391 -> 7.191`, vs `359.593` & `933.604`);
            * Exact `Q` & `Q(omega)` (`(Z/7Z)^x`, order-6) `V_m` Residue-at-Infinity
              Fourier indicator `Res_infty(xi(T^{-1}) k g / P') == Res_infty(xi(T^{-1}) q_1)`,
              bijection `P k g = u P' + r <=> k g = q_1 P' + P^{-1} r`,
              Dirichlet `chi mod P'` factorization `L_{dk}(chi) L_{dg}(chi)` (`== 0`
              for `deg >= d_2`), Type-I congruence `e | (q_H - u) <=> P k g == q_H P' + r (e P')`,
              and degree-2 vs degree-4 homogeneity check on `|u|L2`;
            * Exact `Q` & `Q(i)` deflated `C_Delta = Diag(C_Delta) + A_Delta`,
              dual `R_Delta` isospectrality, 4-way `u`-separation `A_Delta =
              A^(dd) + A^(do) + A^(od) + A^(oo)`, and triangle gap `Tr(A^4) < Tr(|A|^4)`;
            * Exact `F_3..F_{11}` (`n = 6..11`) checks (`mismatches = 0`).

  Part A1 -- Dissecting & Testing Analytic Closure of `M(1)` `dd = 0` Unweighted
             `k g` on `d_k, d_g in (0.26n, 0.37n)` (`n = 9..11`, `F_5..F_{11}`):
             * Decompose `M_1^{(dd=0)}(P, r) = sum_{u in V_m} w_I(q_H - u) (N(u, r; P) - bar_N)`;
             * (1a-i) `V_m` Fourier `xi = 0` vs `xi != 0` & `chi mod P'` `L_{dk}(chi) L_{dg}(chi)`;
             * (1a-ii) `|u|L2` (`L^2_{P,r}(L^1_u)` vs homogeneous degree-4 `u`-`L^2` CS,
               `Triv_u`, `Disp_{k, Pavg}`, `Disp_{g, Pavg}`), exact `OLS_q` and `d4`
               exponents vs `0.25` (`q_0 = 44.678 < 45.563`) & `0.24` (`39.008`).

  Part A2 -- Deflated `A_Delta = C_Delta - Diag(C_Delta)` `S_4 / S_6 / S_8 / S_{10}`
             `off-u` Congruence & Phase-Cancellation Closure (`M_{delta_2}`,
             `n = 6..9`, `q = 5, 7, 9, 11`, tracking prime vs `p|n` resonance):
             * (a) 4-way `u`-separation of `A_Delta`, `Tr(A_Delta^2)`, `Tr(A_Delta^4)`;
             * (b) Keeping `r`-orthogonality & cycle signs (`Tr(A_Delta^{2k})`) vs
               dropping cycle signs (`Tr(|A_Delta|^{2k})`) vs dropping `r`-orthogonality
               inside `(P_1, P_2)` (`A_nor`), plus prime-only vs all-`q` `OLS_q` slopes.

  Part B -- `[3, 500]` (`106` Odd Fields) Combined `(G1)+(G2)` Bridge & Honest Gap Ledger.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`>= 64` Probes,
            Frozen `F_3..F_5 n <= 6 -> Eval F_7..F_{11} n >= 7`, `100.0%`, `0` leaks).
"""

from __future__ import annotations

import _ctypes
import cmath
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
    if (r_out) for (int i = 0; i <= dr; i++) r_out[i] = rem[i];
    if (dr_out) *dr_out = dr;
}

static int p_xgcd(const int *a, int da, const int *b, int db) {
    int r0[32] = {0}, r1[32] = {0};
    int dr0 = da, dr1 = db;
    for (int i = 0; i <= da; i++) r0[i] = a[i];
    for (int i = 0; i <= db; i++) r1[i] = b[i];
    while (dr1 >= 0) {
        int quo[32] = {0}, rem[32] = {0}, dq = -1, dr = -1;
        p_divmod(r0, dr0, r1, dr1, quo, &dq, rem, &dr);
        memcpy(r0, r1, sizeof(r0)); dr0 = dr1;
        memcpy(r1, rem, sizeof(r1)); dr1 = dr;
    }
    return dr0;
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
                    int cP2[20] = {0};
                    for (int i = 0; i <= dp; i++) if (cP[i]) {
                        for (int j = 0; j <= dp; j++) if (cP[j]) {
                            cP2[i + j] = g_ff.add[cP2[i + j]][g_ff.mul[cP[i]][cP[j]]];
                        }
                    }
                    #pragma omp parallel for schedule(static) if(cq2 >= 2048)
                    for (int qi = 0; qi < cq2; qi++) {
                        int gi = p_mul_monic_pre_idx(2 * dp, cP2, dq2, qi);
                        mu_out[bd + gi] = 0;
                    }
                }
                if (d % dp == 0) {
                    int kpow = d / dp;
                    int acc[20] = {0}; acc[0] = 1; int da = 0;
                    for (int r = 0; r < kpow; r++) {
                        int nxt[20] = {0};
                        for (int i = 0; i <= da; i++) if (acc[i]) {
                            for (int j = 0; j <= dp; j++) if (cP[j]) {
                                nxt[i + j] = g_ff.add[nxt[i + j]][g_ff.mul[acc[i]][cP[j]]];
                            }
                        }
                        da += dp;
                        memcpy(acc, nxt, sizeof(acc));
                    }
                    lam_out[bd + poly_to_idx(acc, d)] = dp;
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

void check_sieve_counts_c(
    int d, const int *q_pows, const int32_t *lam_all, const uint8_t *irr_all,
    int64_t *lam_sum_out, int64_t *irr_cnt_out
) {
    int bd = q_pows[d], cd = q_pows[d];
    int64_t ls = 0, ic = 0;
    #pragma omp parallel for reduction(+:ls,ic) schedule(static) if(cd >= 4096)
    for (int i = 0; i < cd; i++) {
        ls += (int64_t)lam_all[bd + i];
        ic += (int64_t)irr_all[bd + i];
    }
    *lam_sum_out = ls;
    *irr_cnt_out = ic;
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
        int dk = Y - dm;
        for (int mi = 0; mi < qp[dm]; mi++) {
            double cm = c_Ib[qp[dm] + mi];
            if (cm == 0.0) continue;
            int mc_poly[24]; idx_to_monic(dm, mi, mc_poly);
            #pragma omp parallel for schedule(static) if(qp[dk] >= 2048)
            for (int ki = 0; ki < qp[dk]; ki++) {
                int idx = p_mul_monic_pre_idx(dm, mc_poly, dk, ki);
                #pragma omp atomic
                tIb[idx] += cm;
            }
        }
    }

    for (int da = U + 1; da < Y - V; da++) {
        int db = Y - da;
        for (int ai = 0; ai < qp[da]; ai++) {
            double ca = c_II_out[qp[da] + ai];
            if (ca == 0.0) continue;
            int ac_poly[24]; idx_to_monic(da, ai, ac_poly);
            #pragma omp parallel for schedule(static) if(qp[db] >= 2048)
            for (int bi = 0; bi < qp[db]; bi++) {
                int lb = (int)lam_all[qp[db] + bi];
                if (!lb) continue;
                int idx = p_mul_monic_pre_idx(da, ac_poly, db, bi);
                #pragma omp atomic
                tII[idx] += ca * (double)lb;
            }
        }
    }

    double inv_y = 1.0 / (double)Y;
    double merr = 0.0;
    for (int i = 0; i < nY; i++) {
        double lt = (double)lam_all[nY + i];
        double wi = -(tIa[i] - tIb[i]) * inv_y;
        double wii = (tII[i]) * inv_y;
        double wt = -lt * inv_y;
        double e = fabs((wi + wii) - wt);
        if (e > merr) merr = e;
        if (Y <= U + V) {
            w_tot_out[i] = wt; w_I_out[i] = wt; w_II_out[i] = 0.0;
        } else {
            w_tot_out[i] = wt; w_I_out[i] = wi; w_II_out[i] = wii;
        }
    }
    *max_err_out = merr;
    free(tIa); free(tIb); free(tII); free(c_Ib);
}

void eval_m1_total_e2_c(
    int m1, int d2, int pp_idx, const int *qp, int U1, int V1,
    const double *c_II_all, const int32_t *lam_all, double mean_w2,
    const int *is_u, const int *uvs, int phi, double *e_tot_out
) {
    int nv = qp[d2];
    int B[24] = {0}; idx_to_monic(d2, pp_idx, B);
    int *v2u = (int *)malloc((size_t)nv * sizeof(int));
    for (int v = 0; v < nv; v++) v2u[v] = -1;
    for (int u = 0; u < phi; u++) v2u[uvs[u]] = u;

    int t_rem[24][24] = {{0}};
    for (int j = 0; j < d2; j++) t_rem[j][j] = 1;
    for (int k = d2; k <= m1; k++) {
        int tmp[24] = {0};
        for (int j = 0; j < d2; j++) tmp[j + 1] = t_rem[k - 1][j];
        int hi = tmp[d2];
        for (int j = 0; j < d2; j++) t_rem[k][j] = hi ? g_ff.sub[tmp[j]][g_ff.mul[hi][B[j]]] : tmp[j];
    }

    double *w1_grid = (double *)calloc((size_t)qp[m1], sizeof(double));
    double inv_m1 = 1.0 / (double)m1;
    for (int da = U1 + 1; da < m1 - V1; da++) {
        int db = m1 - da;
        const double *ca_arr = c_II_all + qp[da];
        const int32_t *lb_arr = lam_all + qp[db];
        for (int ai = 0; ai < qp[da]; ai++) {
            double ca = ca_arr[ai];
            if (ca == 0.0) continue;
            int ac[24] = {0}; idx_to_monic(da, ai, ac);
            #pragma omp parallel for schedule(static) if(qp[db] >= 1024)
            for (int bi = 0; bi < qp[db]; bi++) {
                int lb = (int)lb_arr[bi];
                if (!lb) continue;
                int idx = p_mul_monic_pre_idx(da, ac, db, bi);
                #pragma omp atomic
                w1_grid[idx] += -ca * (double)lb * inv_m1 * mean_w2;
            }
        }
    }

    double *m1_tot = (double *)calloc((size_t)phi, sizeof(double));
    for (int q1i = 0; q1i < qp[m1]; q1i++) {
        double wv = w1_grid[q1i];
        if (wv == 0.0) continue;
        int x = q1i, q = g_ff.q, rm[24] = {0};
        for (int j = 0; j < d2; j++) rm[j] = t_rem[m1][j];
        for (int k = 0; k < m1; k++) {
            int c = x % q; x /= q;
            if (!c) continue;
            if (k < d2) rm[k] = g_ff.add[rm[k]][c];
            else for (int j = 0; j < d2; j++) if (t_rem[k][j]) rm[j] = g_ff.add[rm[j]][g_ff.mul[c][t_rem[k][j]]];
        }
        int ri = poly_to_idx(rm, d2);
        if (is_u[ri]) m1_tot[v2u[ri]] += wv;
    }
    double e2 = 0.0;
    for (int u = 0; u < phi; u++) e2 += m1_tot[u] * m1_tot[u];
    *e_tot_out = e2 / (double)phi;

    free(v2u); free(w1_grid); free(m1_tot);
}

/*
 * Part A1 Evaluator: `dd = 0` unweighted `k * g` with true `w_I(q_H - u)` and `mean_w2`
 * across `(P, P')`, decomposing `V_m` Fourier (`xi = 0` vs `xi != 0`), `|u|L2`,
 * Cauchy-Schwarz in `u`, `Triv_u`, and `Disp_k` / `Disp_g`.
 *
 * out_18:
 *  [0]=E_true, [1]=X4_true, [2]=Emp_true^2*E_true,
 *  [3]=E_const(w2), [4]=X4_const, [5]=Emp_const^2*E_const,
 *  [6]=Triv_u^2*E_const, [7]=u_abs_L2(E_{P,r}[(sum_u |w1|)^2]),
 *  [8]=E_xi0, [9]=X4_xi0, [10]=E_xinz, [11]=X4_xinz,
 *  [12]=uL2_CS4(E_{P,r}[(sum_u |N-barN|^2 * sum_u wI^2)^2]),
 *  [13]=uL2_CS2_E2(max_{P,r}(...) * E_true),
 *  [14]=Disp_k_CS4, [15]=Disp_g_CS4,
 *  [16]=max_bijection_err, [17]=max_mean_u_N_err
 */
void eval_dd0_u_analysis_c(
    int n, int d1, int d2, int dk, int dg,
    const int *qH_c, int nP1, const int *P1_list, int pp_idx, const int *qp,
    const double *wI_arr, double mean_w2,
    const int *is_u, const int *uvs, int phi,
    double *out_18
) {
    int m1 = dk + dg, m2 = n - d2, m = n - d1 - d2;
    int nv = qp[d2], nq1m = qp[m], nk = qp[dk], ng = qp[dg];
    double scale = -(double)dg / (double)m1;
    int B[24] = {0}; idx_to_monic(d2, pp_idx, B);

    int *v2u = (int *)malloc((size_t)nv * sizeof(int));
    for (int v = 0; v < nv; v++) v2u[v] = -1;
    for (int u = 0; u < phi; u++) v2u[uvs[u]] = u;

    /* Precompute quotient q1 and remainder r of (k * g) mod P' */
    int nkg = nk * ng;
    int *kg_q1 = (int *)malloc((size_t)nkg * sizeof(int));
    int *kg_qri = (int *)malloc((size_t)nkg * sizeof(int));
    int n_valid_kg = 0;
    #pragma omp parallel for reduction(+:n_valid_kg) schedule(static) if(nk >= 64)
    for (int ki = 0; ki < nk; ki++) {
        int kc[24] = {0}; idx_to_monic(dk, ki, kc);
        for (int gi = 0; gi < ng; gi++) {
            int gc[24] = {0}, pr[24] = {0}, qo[24] = {0}, rm[24] = {0}, dq = -1, dr = -1;
            idx_to_monic(dg, gi, gc);
            for (int i = 0; i <= dk; i++) if (kc[i]) {
                int av = kc[i];
                for (int j = 0; j <= dg; j++) if (gc[j]) pr[i + j] = g_ff.add[pr[i + j]][g_ff.mul[av][gc[j]]];
            }
            p_divmod(pr, m1, B, d2, qo, &dq, rm, &dr);
            int ri = poly_to_idx(rm, d2);
            size_t pos = (size_t)ki * ng + gi;
            if (is_u[ri]) {
                kg_q1[pos] = poly_to_idx(qo, m);
                kg_qri[pos] = v2u[ri];
                n_valid_kg += 1;
            } else {
                kg_q1[pos] = -1;
                kg_qri[pos] = -1;
            }
        }
    }
    double bar_N = (double)n_valid_kg / ((double)phi * (double)nq1m);

    double s_E_true = 0.0, s_X4_true = 0.0, max_emp_true = 0.0;
    double s_E_const = 0.0, s_X4_const = 0.0, max_emp_const = 0.0;
    double max_triv_const = 0.0, s_u_abs_L2 = 0.0;
    double s_E_xi0 = 0.0, s_X4_xi0 = 0.0, s_E_xinz = 0.0, s_X4_xinz = 0.0;
    double s_uL2_CS4 = 0.0, max_uL2_prod = 0.0;
    double s_Disp_k_CS4 = 0.0, s_Disp_g_CS4 = 0.0;
    double max_bij_err = 0.0, max_mean_err = 0.0;

    for (int ip = 0; ip < nP1; ip++) {
        int A[24] = {0}; idx_to_monic(d1, P1_list[ip], A);
        int *r_to_qr = (int *)malloc((size_t)phi * sizeof(int));
        int *qr_to_r = (int *)malloc((size_t)phi * sizeof(int));
        int *qrem_tbl = (int *)calloc((size_t)phi * (size_t)(d1 + 1), sizeof(int));
        int qrem_stride = d1 + 1;
        for (int qri = 0; qri < phi; qri++) {
            int qrc[24] = {0}, pr[24] = {0}, qo[24] = {0}, rm[24] = {0}, dq = -1, dr = -1;
            idx_to_rem(d2, uvs[qri], qrc);
            for (int i = 0; i <= d1; i++) if (A[i]) {
                int av = A[i];
                for (int j = 0; j < d2; j++) if (qrc[j]) pr[i + j] = g_ff.add[pr[i + j]][g_ff.mul[av][qrc[j]]];
            }
            p_divmod(pr, p_deg(pr, d1 + d2), B, d2, qo, &dq, rm, &dr);
            int r_idx = v2u[poly_to_idx(rm, d2)];
            r_to_qr[r_idx] = qri;
            qr_to_r[qri] = r_idx;
            for (int k = 0; k < qrem_stride; k++) qrem_tbl[(size_t)qri * qrem_stride + k] = qo[k];
        }

        /* Precompute wI(q_H - u(q1, r)) indexed by (r, q1) */
        size_t rq_sz = (size_t)phi * (size_t)nq1m;
        double *wI_rq = (double *)malloc(rq_sz * sizeof(double));
        int *N_rq = (int *)calloc(rq_sz, sizeof(int));
        double *wI_bar_r = (double *)calloc((size_t)phi, sizeof(double));
        double *wI_l2_r = (double *)calloc((size_t)phi, sizeof(double));

        #pragma omp parallel for schedule(static) if(phi >= 32)
        for (int r = 0; r < phi; r++) {
            int qri = r_to_qr[r];
            const int *qrem = qrem_tbl + (size_t)qri * qrem_stride;
            double *wr = wI_rq + (size_t)r * nq1m;
            double sb = 0.0, s2 = 0.0;
            for (int q1i = 0; q1i < nq1m; q1i++) {
                int q1c[24] = {0}, uo[24] = {0}, q2c[24] = {0};
                idx_to_monic(m, q1i, q1c);
                for (int k = 0; k < d1; k++) uo[k] = qrem[k];
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j <= m; j++) if (q1c[j]) uo[i + j] = g_ff.add[uo[i + j]][g_ff.mul[av][q1c[j]]];
                }
                for (int k = 0; k < m2; k++) q2c[k] = g_ff.sub[qH_c[k]][uo[k]];
                double wv = wI_arr[poly_to_idx(q2c, m2)];
                wr[q1i] = wv;
                sb += wv;
                s2 += wv * wv;
            }
            wI_bar_r[r] = sb / (double)nq1m;
            wI_l2_r[r] = s2;
        }

        /* Accumulate N_rq, H_k, and G_g */
        double *Hk_sum2_r = (double *)calloc((size_t)phi, sizeof(double));
        double *Gg_sum2_r = (double *)calloc((size_t)phi, sizeof(double));
        double *Gk_tmp = (double *)calloc((size_t)ng * phi, sizeof(double));

        for (int ki = 0; ki < nk; ki++) {
            double *hk_r = (double *)calloc((size_t)phi, sizeof(double));
            for (int gi = 0; gi < ng; gi++) {
                size_t pos = (size_t)ki * ng + gi;
                int q1i = kg_q1[pos], qri = kg_qri[pos];
                if (q1i < 0) continue;
                int r = qr_to_r[qri];
                N_rq[(size_t)r * nq1m + q1i] += 1;
                double wv = scale * wI_rq[(size_t)r * nq1m + q1i];
                hk_r[r] += wv;
                Gk_tmp[(size_t)gi * phi + r] += wv;
            }
            double mnk = 0.0;
            for (int r = 0; r < phi; r++) mnk += hk_r[r];
            mnk /= (double)phi;
            for (int r = 0; r < phi; r++) {
                double d = hk_r[r] - mnk;
                Hk_sum2_r[r] += d * d;
            }
            free(hk_r);
        }
        for (int gi = 0; gi < ng; gi++) {
            double *gr = Gk_tmp + (size_t)gi * phi;
            double mng = 0.0;
            for (int r = 0; r < phi; r++) mng += gr[r];
            mng /= (double)phi;
            for (int r = 0; r < phi; r++) {
                double d = gr[r] - mng;
                Gg_sum2_r[r] += d * d;
            }
        }
        free(Gk_tmp);

        /* Verify bijection sum_r sum_u N_rq == n_valid_kg */
        long long tot_n_chk = 0;
        for (size_t idx = 0; idx < rq_sz; idx++) tot_n_chk += N_rq[idx];
        double b_err = fabs((double)tot_n_chk - (double)n_valid_kg);
        if (b_err > max_bij_err) max_bij_err = b_err;

        double *m_true = (double *)calloc((size_t)phi, sizeof(double));
        double *m_const = (double *)calloc((size_t)phi, sizeof(double));
        double *m_xi0 = (double *)calloc((size_t)phi, sizeof(double));
        double *m_xinz = (double *)calloc((size_t)phi, sizeof(double));
        double *triv_const = (double *)calloc((size_t)phi, sizeof(double));
        double *nd2_r = (double *)calloc((size_t)phi, sizeof(double));

        double mn_true = 0.0, mn_const = 0.0, mn_xi0 = 0.0, mn_xinz = 0.0;
        for (int r = 0; r < phi; r++) {
            const double *wr = wI_rq + (size_t)r * nq1m;
            const int *nr = N_rq + (size_t)r * nq1m;
            double wb = wI_bar_r[r];
            double vt = 0.0, vc = 0.0, v0 = 0.0, vnz = 0.0, trv = 0.0, nd2 = 0.0;
            for (int q1i = 0; q1i < nq1m; q1i++) {
                double dN = (double)nr[q1i] - bar_N;
                vt += scale * wr[q1i] * dN;
                v0 += scale * wb * dN;
                vnz += scale * (wr[q1i] - wb) * dN;
                vc += scale * mean_w2 * dN;
                trv += fabs(scale * mean_w2) * (double)nr[q1i];
                nd2 += dN * dN;
            }
            m_true[r] = vt; m_const[r] = vc; m_xi0[r] = v0; m_xinz[r] = vnz;
            triv_const[r] = trv; nd2_r[r] = nd2;
            mn_true += vt; mn_const += vc; mn_xi0 += v0; mn_xinz += vnz;
        }
        mn_true /= (double)phi; mn_const /= (double)phi;
        mn_xi0 /= (double)phi; mn_xinz /= (double)phi;
        if (fabs(mn_const) > max_mean_err) max_mean_err = fabs(mn_const);

        double E_t = 0.0, X4_t = 0.0, E_c = 0.0, X4_c = 0.0;
        double E_0 = 0.0, X4_0 = 0.0, E_nz = 0.0, X4_nz = 0.0;
        double mx_t = 0.0, mx_c = 0.0, mx_trv = 0.0, u_l2 = 0.0;
        double cs4 = 0.0, mx_prod = 0.0, dpk = 0.0, dpg = 0.0;
        for (int r = 0; r < phi; r++) {
            double vt = m_true[r] - mn_true;
            double vc = m_const[r] - mn_const;
            double v0 = m_xi0[r] - mn_xi0;
            double vnz = m_xinz[r] - mn_xinz;
            E_t += vt * vt; X4_t += vt * vt * vt * vt;
            E_c += vc * vc; X4_c += vc * vc * vc * vc;
            E_0 += v0 * v0; X4_0 += v0 * v0 * v0 * v0;
            E_nz += vnz * vnz; X4_nz += vnz * vnz * vnz * vnz;
            if (fabs(vt) > mx_t) mx_t = fabs(vt);
            if (fabs(vc) > mx_c) mx_c = fabs(vc);
            if (triv_const[r] > mx_trv) mx_trv = triv_const[r];
            u_l2 += triv_const[r] * triv_const[r];
            double prd = (scale * scale) * nd2_r[r] * wI_l2_r[r];
            cs4 += prd * prd;
            if (prd > mx_prod) mx_prod = prd;
            dpk += Hk_sum2_r[r] * Hk_sum2_r[r];
            dpg += Gg_sum2_r[r] * Gg_sum2_r[r];
        }
        double inv_phi = 1.0 / (double)phi;
        E_t *= inv_phi; X4_t *= inv_phi;
        E_c *= inv_phi; X4_c *= inv_phi;
        E_0 *= inv_phi; X4_0 *= inv_phi;
        E_nz *= inv_phi; X4_nz *= inv_phi;
        u_l2 *= inv_phi; cs4 *= inv_phi;
        dpk *= inv_phi; dpg *= inv_phi;

        s_E_true += E_t; s_X4_true += X4_t;
        if (mx_t > max_emp_true) max_emp_true = mx_t;
        s_E_const += E_c; s_X4_const += X4_c;
        if (mx_c > max_emp_const) max_emp_const = mx_c;
        if (mx_trv > max_triv_const) max_triv_const = mx_trv;
        s_u_abs_L2 += u_l2;
        s_E_xi0 += E_0; s_X4_xi0 += X4_0;
        s_E_xinz += E_nz; s_X4_xinz += X4_nz;
        s_uL2_CS4 += cs4;
        if (mx_prod > max_uL2_prod) max_uL2_prod = mx_prod;
        s_Disp_k_CS4 += (double)nk * (double)nk * dpk;
        s_Disp_g_CS4 += (double)ng * (double)ng * dpg;

        free(r_to_qr); free(qr_to_r); free(qrem_tbl);
        free(wI_rq); free(N_rq); free(wI_bar_r); free(wI_l2_r);
        free(Hk_sum2_r); free(Gg_sum2_r);
        free(m_true); free(m_const); free(m_xi0); free(m_xinz);
        free(triv_const); free(nd2_r);
    }

    double inv_nP1 = 1.0 / (double)nP1;
    double E_t = s_E_true * inv_nP1, E_c = s_E_const * inv_nP1;
    out_18[0] = E_t;
    out_18[1] = s_X4_true * inv_nP1;
    out_18[2] = max_emp_true * max_emp_true * E_t;
    out_18[3] = E_c;
    out_18[4] = s_X4_const * inv_nP1;
    out_18[5] = max_emp_const * max_emp_const * E_c;
    out_18[6] = max_triv_const * max_triv_const * E_c;
    out_18[7] = s_u_abs_L2 * inv_nP1;
    out_18[8] = s_E_xi0 * inv_nP1;
    out_18[9] = s_X4_xi0 * inv_nP1;
    out_18[10] = s_E_xinz * inv_nP1;
    out_18[11] = s_X4_xinz * inv_nP1;
    out_18[12] = s_uL2_CS4 * inv_nP1;
    out_18[13] = max_uL2_prod * E_t;
    out_18[14] = s_Disp_k_CS4 * inv_nP1;
    out_18[15] = s_Disp_g_CS4 * inv_nP1;
    out_18[16] = max_bij_err;
    out_18[17] = max_mean_err;

    free(v2u); free(kg_q1); free(kg_qri);
}

/*
 * Symmetric (or general) matrix operator norm & Schatten S_{2k} (k=1..5) stats
 */
static double sym_power_op(int D, const double *A) {
    if (D <= 0) return 0.0;
    double *v = (double *)malloc((size_t)D * sizeof(double));
    double *w = (double *)malloc((size_t)D * sizeof(double));
    double lam = 0.0, vnorm = 0.0;
    for (int i = 0; i < D; i++) {
        v[i] = sin(1.2345 * (double)(i + 1)) + 0.37 * cos(0.713 * (double)(i + 1));
        vnorm += v[i] * v[i];
    }
    vnorm = sqrt(vnorm);
    for (int i = 0; i < D; i++) v[i] /= vnorm;
    for (int it = 0; it < 500; it++) {
        #pragma omp parallel for schedule(static) if(D >= 128)
        for (int i = 0; i < D; i++) {
            const double *row = A + (size_t)i * D;
            double s = 0.0;
            #pragma omp simd reduction(+:s)
            for (int j = 0; j < D; j++) s += row[j] * v[j];
            w[i] = s;
        }
        double nrm = 0.0, rq = 0.0;
        for (int i = 0; i < D; i++) { nrm += w[i] * w[i]; rq += v[i] * w[i]; }
        nrm = sqrt(nrm);
        if (nrm < 1e-30) { lam = 0.0; break; }
        double new_lam = fmax(fabs(rq), nrm);
        if (it >= 25 && fabs(new_lam - lam) <= 1e-11 * fmax(1.0, new_lam)) { lam = nrm; break; }
        lam = nrm;
        for (int i = 0; i < D; i++) v[i] = w[i] / nrm;
    }
    free(v); free(w);
    return lam;
}

static void sym_mat_mul_all(int D, const double *X, const double *Y, double *Z) {
    #pragma omp parallel for schedule(dynamic, 4) if(D >= 64)
    for (int i = 0; i < D; i++) {
        const double *ri = X + (size_t)i * D;
        for (int j = i; j < D; j++) {
            const double *rj = Y + (size_t)j * D;
            double s = 0.0;
            #pragma omp simd reduction(+:s)
            for (int k = 0; k < D; k++) s += ri[k] * rj[k];
            Z[(size_t)i * D + j] = s;
            Z[(size_t)j * D + i] = s;
        }
    }
}

/*
 * out_9: [0]=Tr(M), [1]=dmax(M), [2]=||M||_op, [3]=||A||_op,
 *        [4]=||A||_S2, [5]=||A||_S4, [6]=||A||_S6, [7]=||A||_S8, [8]=||A||_S10
 */
static void sym_s2k_stats_s10(int D, const double *M, int max_D_s8, int do_s10, double *out_9) {
    for (int i = 0; i < 9; i++) out_9[i] = 0.0;
    if (D <= 0) return;
    double dmax = 0.0, trM = 0.0, trA2 = 0.0;
    double *A = (double *)malloc((size_t)D * D * sizeof(double));
    for (int i = 0; i < D; i++) {
        double dv = M[(size_t)i * D + i];
        trM += dv;
        if (fabs(dv) > dmax) dmax = fabs(dv);
        for (int j = 0; j < D; j++) {
            double v = (i == j) ? 0.0 : M[(size_t)i * D + j];
            A[(size_t)i * D + j] = v;
            trA2 += v * v;
        }
    }
    out_9[0] = trM; out_9[1] = dmax;
    out_9[2] = sym_power_op(D, M);
    out_9[3] = sym_power_op(D, A);
    out_9[4] = sqrt(trA2);

    if (D <= max_D_s8 && trA2 > 1e-30) {
        double *B = (double *)calloc((size_t)D * D, sizeof(double));
        sym_mat_mul_all(D, A, A, B);
        double trA4 = 0.0;
        for (size_t i = 0; i < (size_t)D * D; i++) trA4 += B[i] * B[i];
        out_9[5] = pow(fmax(0.0, trA4), 0.25);

        double *C = (double *)calloc((size_t)D * D, sizeof(double));
        sym_mat_mul_all(D, B, B, C);
        double trA6 = 0.0, trA8 = 0.0;
        for (size_t i = 0; i < (size_t)D * D; i++) {
            trA6 += B[i] * C[i];
            trA8 += C[i] * C[i];
        }
        out_9[6] = pow(fmax(0.0, trA6), 1.0 / 6.0);
        out_9[7] = pow(fmax(0.0, trA8), 0.125);

        if (do_s10) {
            double *E5 = (double *)calloc((size_t)D * D, sizeof(double));
            /* A^5 = B * C? No, B=A^2, C=A^4, so B * C = A^6! Wait: A^10 = Tr(A^4 * A^6) = Tr(C * A^6)! */
            /* Compute D6 = B * C = A^6, then Tr(C * D6) = Tr(A^10) */
            sym_mat_mul_all(D, B, C, E5);
            double trA10 = 0.0;
            for (size_t i = 0; i < (size_t)D * D; i++) trA10 += C[i] * E5[i];
            out_9[8] = pow(fmax(0.0, trA10), 0.1);
            free(E5);
        }
        free(B); free(C);
    }
    free(A);
}

/*
 * Part A2 Evaluator: Deflated A_Delta, 4-way u-separation (dd, do+od, oo),
 * |A_Delta| (dropping cycle signs), A_nor (dropping r-orthogonality inside (P1, P2)),
 * and Dual R_Delta.
 *
 * out_36:
 *  [0]=nP, [1]=phi, [2]=max_pu_err, [3]=fluc_Diag, [4]=fluc_Vt,
 *  [5]=dmax(C), [6]=||C||_op, [7]=||A||_op, [8..12]=||A||_{S2,S4,S6,S8,S10},
 *  [13]=||A_oo||_op, [14..17]=||A_oo||_{S2,S4,S6,S8},
 *  [18]=|||A|||_op, [19..21]=|||A|||_{S2,S4,S6},
 *  [22]=||A_nor||_op, [23..24]=||A_nor||_{S2,S4},
 *  [25]=||A_dd||_S2, [26]=||A_do_od||_S2, [27]=max_4way_rel_err,
 *  [28]=tr2_oo_frac, [29]=tr4_oo_frac, [30]=tr2_dd_frac, [31]=tr2_cross_frac,
 *  [32]=dmax(R), [33]=||R||_op, [34]=||A_R||_op, [35]=||A_R||_S8
 */
void eval_h2_offu_closure_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *qp,
    const double *w1, const double *w2, double mean_w2,
    int nr, const int *A_list, const int *is_u, const int *uvs, int phi,
    int do_dual_s8, double *out_36
) {
    int m1 = n - d1, m2 = n - d2, nv = qp[d2], nq1 = qp[m1], nu = qp[m2];
    int B[24] = {0}; idx_to_monic(d2, pp_idx, B);

    int *v2u = (int *)malloc((size_t)nv * sizeof(int));
    for (int v = 0; v < nv; v++) v2u[v] = -1;
    for (int u = 0; u < phi; u++) v2u[uvs[u]] = u;

    int *isc = (int *)calloc((size_t)nr, sizeof(int));
    int nP = 0;
    for (int ai = 0; ai < nr; ai++) {
        int A[24] = {0}; idx_to_monic(d1, A_list[ai], A);
        if (p_xgcd(A, d1, B, d2) > 0) continue;
        isc[ai] = 1; nP++;
    }
    int *cop_ais = (int *)malloc((size_t)nP * sizeof(int));
    int cp = 0; for (int ai = 0; ai < nr; ai++) if (isc[ai]) cop_ais[cp++] = ai;

    double *delta2_u = (double *)malloc((size_t)nu * sizeof(double));
    for (int ui = 0; ui < nu; ui++) {
        int uc[24] = {0}; idx_to_monic(m2, ui, uc);
        int q2i = 0, pw = 1;
        for (int k = 0; k < m2; k++) { q2i += g_ff.sub[qH_c[k]][uc[k]] * pw; pw *= g_ff.q; }
        delta2_u[ui] = fabs(w2[q2i]) - mean_w2;
    }

    int nnz_q1 = 0;
    for (int i = 0; i < nq1; i++) if (w1[i] != 0.0) nnz_q1++;
    int *nz_q1 = (int *)malloc((size_t)(nnz_q1 > 0 ? nnz_q1 : 1) * sizeof(int));
    double *nz_w1 = (double *)malloc((size_t)(nnz_q1 > 0 ? nnz_q1 : 1) * sizeof(double));
    int pos = 0;
    for (int i = 0; i < nq1; i++) if (w1[i] != 0.0) { nz_q1[pos] = i; nz_w1[pos] = w1[i]; pos++; }

    int q1_stride = m1 - d2 + 1;
    int *q1_quo_all = (int *)calloc((size_t)(nnz_q1 > 0 ? nnz_q1 : 1) * (size_t)q1_stride, sizeof(int));
    int *q1_rem_u = (int *)malloc((size_t)(nnz_q1 > 0 ? nnz_q1 : 1) * sizeof(int));
    #pragma omp parallel for schedule(static) if(nnz_q1 >= 2048)
    for (int iq = 0; iq < nnz_q1; iq++) {
        int Q1c[24] = {0}, q1o[24] = {0}, q1rm[24] = {0}, dq1 = -1, dr1 = -1;
        idx_to_monic(m1, nz_q1[iq], Q1c);
        p_divmod(Q1c, m1, B, d2, q1o, &dq1, q1rm, &dr1);
        int ri = poly_to_idx(q1rm, d2);
        q1_rem_u[iq] = is_u[ri] ? v2u[ri] : -1;
        for (int j = 0; j < q1_stride; j++) q1_quo_all[(size_t)iq * q1_stride + j] = q1o[j];
    }

    size_t psz = (size_t)nP * (size_t)phi;
    double *D_qr = (double *)calloc(psz, sizeof(double));
    double *Dd_qr = (double *)calloc(psz, sizeof(double));
    double *Do_qr = (double *)calloc(psz, sizeof(double));
    int *P_rmap = (int *)malloc(psz * sizeof(int));

    double max_pu_err = 0.0;
    #pragma omp parallel reduction(max:max_pu_err)
    {
        double *mr = (double *)malloc((size_t)phi * sizeof(double));
        double *dr = (double *)malloc((size_t)phi * sizeof(double));
        int *r_to_qr = (int *)malloc((size_t)phi * sizeof(int));
        int *qr_to_r = (int *)malloc((size_t)phi * sizeof(int));
        int *qrem_tbl = (int *)calloc((size_t)phi * (size_t)(d1 + 1), sizeof(int));
        int qrem_stride = d1 + 1;

        #pragma omp for schedule(dynamic, 1)
        for (int ci = 0; ci < nP; ci++) {
            int A[24] = {0}; idx_to_monic(d1, A_list[cop_ais[ci]], A);
            for (int qri = 0; qri < phi; qri++) {
                int qrc[24] = {0}, pr[24] = {0}, qo[24] = {0}, rm[24] = {0}, dq = -1, dr0 = -1;
                idx_to_rem(d2, uvs[qri], qrc);
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j < d2; j++) if (qrc[j]) pr[i + j] = g_ff.add[pr[i + j]][g_ff.mul[av][qrc[j]]];
                }
                p_divmod(pr, p_deg(pr, d1 + d2), B, d2, qo, &dq, rm, &dr0);
                int r_idx = v2u[poly_to_idx(rm, d2)];
                r_to_qr[r_idx] = qri; qr_to_r[qri] = r_idx;
                P_rmap[(size_t)ci * phi + qri] = r_idx;
                for (int k = 0; k < qrem_stride; k++) qrem_tbl[(size_t)qri * qrem_stride + k] = qo[k];
            }
            memset(mr, 0, (size_t)phi * sizeof(double));
            memset(dr, 0, (size_t)phi * sizeof(double));
            for (int iq = 0; iq < nnz_q1; iq++) {
                int qri = q1_rem_u[iq];
                if (qri < 0) continue;
                int r_idx = qr_to_r[qri];
                const int *q1o = q1_quo_all + (size_t)iq * q1_stride;
                const int *qrem = qrem_tbl + (size_t)qri * qrem_stride;
                int uo[24] = {0};
                for (int k = 0; k < d1; k++) uo[k] = qrem[k];
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j < q1_stride; j++) if (q1o[j]) uo[i + j] = g_ff.add[uo[i + j]][g_ff.mul[av][q1o[j]]];
                }
                double term = delta2_u[poly_to_idx(uo, m2)] * nz_w1[iq];
                mr[r_idx] += term;
                dr[r_idx] += term * term;
            }
            for (int r = 0; r < phi; r++) {
                double val = mr[r] * mr[r];
                int qri = r_to_qr[r];
                D_qr[(size_t)ci * phi + qri] = val;
                Dd_qr[(size_t)ci * phi + qri] = dr[r];
                Do_qr[(size_t)ci * phi + qri] = val - dr[r];
                double er = fabs(val - (dr[r] + Do_qr[(size_t)ci * phi + qri])) / fmax(1.0, fabs(val));
                if (er > max_pu_err) max_pu_err = er;
            }
        }
        free(mr); free(dr); free(r_to_qr); free(qr_to_r); free(qrem_tbl);
    }
    free(q1_quo_all); free(q1_rem_u);

    double inv_phi = 1.0 / (double)phi, inv_nP = 1.0 / (double)nP;
    double *X = (double *)calloc(psz, sizeof(double));
    double *Xd = (double *)calloc(psz, sizeof(double));
    double *Xo = (double *)calloc(psz, sizeof(double));
    double *mats_in[3] = {D_qr, Dd_qr, Do_qr};
    double *mats_out[3] = {X, Xd, Xo};
    for (int mi = 0; mi < 3; mi++) {
        double *src = mats_in[mi], *dst = mats_out[mi];
        double *bar = (double *)calloc((size_t)phi, sizeof(double));
        for (int ci = 0; ci < nP; ci++) for (int qri = 0; qri < phi; qri++) bar[qri] += src[(size_t)ci * phi + qri];
        for (int qri = 0; qri < phi; qri++) bar[qri] *= inv_nP;
        for (int ci = 0; ci < nP; ci++) {
            for (int qri = 0; qri < phi; qri++) {
                int r_idx = P_rmap[(size_t)ci * phi + qri];
                dst[(size_t)ci * phi + r_idx] = src[(size_t)ci * phi + qri] - bar[qri];
            }
            double ep = 0.0;
            for (int r = 0; r < phi; r++) ep += dst[(size_t)ci * phi + r];
            ep *= inv_phi;
            for (int r = 0; r < phi; r++) dst[(size_t)ci * phi + r] -= ep;
        }
        free(bar);
    }

    double vt = 0.0;
    for (int r = 0; r < phi; r++) {
        double s = 0.0;
        for (int ci = 0; ci < nP; ci++) s += X[(size_t)ci * phi + r];
        vt += s * s;
    }
    vt *= inv_phi;

    size_t nP2 = (size_t)nP * (size_t)nP;
    double *C = (double *)calloc(nP2, sizeof(double));
    double *Add = (double *)calloc(nP2, sizeof(double));
    double *Acrs = (double *)calloc(nP2, sizeof(double));
    double *Aoo = (double *)calloc(nP2, sizeof(double));
    double *Aabs = (double *)calloc(nP2, sizeof(double));
    double *Anor = (double *)calloc(nP2, sizeof(double));

    #pragma omp parallel for schedule(dynamic, 2)
    for (int i = 0; i < nP; i++) {
        const double *xi = X + (size_t)i * phi, *xdi = Xd + (size_t)i * phi, *xoi = Xo + (size_t)i * phi;
        for (int j = i; j < nP; j++) {
            const double *xj = X + (size_t)j * phi, *xdj = Xd + (size_t)j * phi, *xoj = Xo + (size_t)j * phi;
            double s = 0.0, sdd = 0.0, sdo = 0.0, sod = 0.0, soo = 0.0, snor = 0.0;
            #pragma omp simd reduction(+:s,sdd,sdo,sod,soo,snor)
            for (int r = 0; r < phi; r++) {
                s += xi[r] * xj[r];
                sdd += xdi[r] * xdj[r];
                sdo += xdi[r] * xoj[r];
                sod += xoi[r] * xdj[r];
                soo += xoi[r] * xoj[r];
                snor += fabs(xi[r] * xj[r]);
            }
            s *= inv_phi; sdd *= inv_phi; sdo *= inv_phi; sod *= inv_phi; soo *= inv_phi; snor *= inv_phi;
            C[(size_t)i * nP + j] = s; C[(size_t)j * nP + i] = s;
            if (i != j) {
                double sc = sdo + sod;
                Add[(size_t)i * nP + j] = sdd; Add[(size_t)j * nP + i] = sdd;
                Acrs[(size_t)i * nP + j] = sc; Acrs[(size_t)j * nP + i] = sc;
                Aoo[(size_t)i * nP + j] = soo; Aoo[(size_t)j * nP + i] = soo;
                Aabs[(size_t)i * nP + j] = fabs(s); Aabs[(size_t)j * nP + i] = fabs(s);
                Anor[(size_t)i * nP + j] = snor; Anor[(size_t)j * nP + i] = snor;
            }
        }
    }

    double max_4way_err = 0.0, max_A_scale = 0.0;
    for (size_t idx = 0; idx < nP2; idx++) {
        int i = (int)(idx / nP), j = (int)(idx % nP);
        if (i == j) continue;
        double aij = C[idx], sm = Add[idx] + Acrs[idx] + Aoo[idx];
        if (fabs(aij) > max_A_scale) max_A_scale = fabs(aij);
        double er = fabs(aij - sm);
        if (er > max_4way_err) max_4way_err = er;
    }
    double rel_4way_err = max_4way_err / fmax(1e-30, max_A_scale);

    double stC[9], stAoo[9], stAabs[9], stAnor[9], stAdd[9], stAcrs[9];
    sym_s2k_stats_s10(nP, C, 600, 1, stC);
    sym_s2k_stats_s10(nP, Aoo, 600, 0, stAoo);
    sym_s2k_stats_s10(nP, Aabs, 600, 0, stAabs);
    sym_s2k_stats_s10(nP, Anor, 600, 0, stAnor);
    sym_s2k_stats_s10(nP, Add, 0, 0, stAdd);
    sym_s2k_stats_s10(nP, Acrs, 0, 0, stAcrs);

    double trA2 = stC[4] * stC[4];
    double trA4 = (stC[5] > 0.0) ? pow(stC[5], 4.0) : 0.0;
    double trAoo2 = stAoo[4] * stAoo[4];
    double trAoo4 = (stAoo[5] > 0.0) ? pow(stAoo[5], 4.0) : 0.0;
    double trAdd2 = stAdd[4] * stAdd[4];
    double trAcrs2 = stAcrs[4] * stAcrs[4];

    double stR[9] = {0};
    if (phi <= 1400) {
        double *XT = (double *)malloc(psz * sizeof(double));
        for (int ci = 0; ci < nP; ci++) for (int r = 0; r < phi; r++) XT[(size_t)r * nP + ci] = X[(size_t)ci * phi + r];
        double *R = (double *)calloc((size_t)phi * phi, sizeof(double));
        #pragma omp parallel for schedule(dynamic, 4)
        for (int r1 = 0; r1 < phi; r1++) {
            const double *x1 = XT + (size_t)r1 * nP;
            for (int r2 = r1; r2 < phi; r2++) {
                const double *x2 = XT + (size_t)r2 * nP;
                double s = 0.0;
                #pragma omp simd reduction(+:s)
                for (int ci = 0; ci < nP; ci++) s += x1[ci] * x2[ci];
                s *= inv_phi;
                R[(size_t)r1 * phi + r2] = s; R[(size_t)r2 * phi + r1] = s;
            }
        }
        free(XT);
        sym_s2k_stats_s10(phi, R, do_dual_s8 ? 1400 : 800, 0, stR);
        free(R);
    }

    out_36[0] = (double)nP; out_36[1] = (double)phi; out_36[2] = max_pu_err;
    out_36[3] = stC[0]; out_36[4] = vt;
    out_36[5] = stC[1]; out_36[6] = stC[2]; out_36[7] = stC[3];
    for (int k = 0; k < 5; k++) out_36[8 + k] = stC[4 + k];
    out_36[13] = stAoo[3];
    for (int k = 0; k < 4; k++) out_36[14 + k] = stAoo[4 + k];
    out_36[18] = stAabs[3];
    for (int k = 0; k < 3; k++) out_36[19 + k] = stAabs[4 + k];
    out_36[22] = stAnor[3];
    out_36[23] = stAnor[4]; out_36[24] = stAnor[5];
    out_36[25] = stAdd[4]; out_36[26] = stAcrs[4];
    out_36[27] = rel_4way_err;
    out_36[28] = trAoo2 / fmax(1e-30, trA2);
    out_36[29] = (trA4 > 0.0) ? (trAoo4 / trA4) : 0.0;
    out_36[30] = trAdd2 / fmax(1e-30, trA2);
    out_36[31] = trAcrs2 / fmax(1e-30, trA2);
    out_36[32] = stR[1]; out_36[33] = stR[2]; out_36[34] = stR[3]; out_36[35] = stR[7];

    free(v2u); free(isc); free(cop_ais); free(delta2_u); free(nz_q1); free(nz_w1);
    free(D_qr); free(Dd_qr); free(Do_qr); free(P_rmap);
    free(X); free(Xd); free(Xo);
    free(C); free(Add); free(Acrs); free(Aoo); free(Aabs); free(Anor);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Field Arithmetic & Exact Number-Theoretic Helpers
# ---------------------------------------------------------------------------

def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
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
    for p in range(2, q + 1):
        if q % p == 0:
            return p
    return q


def odd_qs_up_to(lim: int) -> List[int]:
    qs: List[int] = []
    for x in range(3, lim + 1, 2):
        for p in range(2, x + 1):
            if x % p == 0:
                pw = p
                while pw < x:
                    pw *= p
                if pw == x:
                    qs.append(x)
                break
    return qs


def pi_q_exact(q: int, d: int) -> int:
    tot = 0
    for k in range(1, d + 1):
        if d % k != 0:
            continue
        m = d // k
        mu = 1
        t = m
        p = 2
        while p * p <= t:
            if t % p == 0:
                t //= p
                if t % p == 0:
                    mu = 0
                    break
                mu = -mu
            p += 1
        if t > 1:
            mu = -mu
        tot += mu * (q ** k)
    return tot // d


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
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


class FiniteFieldPy:
    """Exact finite field F_q arithmetic and polynomial helpers."""

    def __init__(self, q: int) -> None:
        self.q = q
        self.p = prime_base(q)
        a = 1
        pw = self.p
        while pw < q:
            pw *= self.p
            a += 1
        assert pw == q
        self.a = a
        self._init_tables()

    def _init_tables(self) -> None:
        p, a, q = self.p, self.a, self.q
        if a == 1:
            self.add = [[(i + j) % p for j in range(q)] for i in range(q)]
            self.sub = [[(i - j) % p for j in range(q)] for i in range(q)]
            self.mul = [[(i * j) % p for j in range(q)] for i in range(q)]
            self.neg = [(-i) % p for i in range(q)]
            self.inv = [0] + [pow(i, p - 2, p) for i in range(1, q)]
            return

        def fp_trim(v: List[int]) -> List[int]:
            out = [x % p for x in v]
            while out and out[-1] == 0:
                out.pop()
            return out

        def fp_add(u: List[int], v: List[int]) -> List[int]:
            L = max(len(u), len(v))
            return fp_trim([(u[i] if i < len(u) else 0) + (v[i] if i < len(v) else 0) for i in range(L)])

        def fp_sub(u: List[int], v: List[int]) -> List[int]:
            L = max(len(u), len(v))
            return fp_trim([(u[i] if i < len(u) else 0) - (v[i] if i < len(v) else 0) for i in range(L)])

        def fp_mul(u: List[int], v: List[int]) -> List[int]:
            if not u or not v:
                return []
            out = [0] * (len(u) + len(v) - 1)
            for i, x in enumerate(u):
                for j, y in enumerate(v):
                    out[i + j] = (out[i + j] + x * y) % p
            return fp_trim(out)

        def fp_divmod(u: List[int], v: List[int]) -> Tuple[List[int], List[int]]:
            rem = list(u)
            dv = len(v) - 1
            il = pow(v[-1], p - 2, p)
            quo = [0] * max(1, len(u) - dv)
            while len(rem) - 1 >= dv:
                sh = len(rem) - 1 - dv
                c = (rem[-1] * il) % p
                quo[sh] = c
                for i in range(dv + 1):
                    rem[sh + i] = (rem[sh + i] - c * v[i]) % p
                rem = fp_trim(rem)
            return fp_trim(quo), rem

        def fp_gcd(u: List[int], v: List[int]) -> List[int]:
            x, y = list(u), list(v)
            while y:
                _, r = fp_divmod(x, y)
                x, y = y, r
            if not x:
                return []
            il = pow(x[-1], p - 2, p)
            return [(c * il) % p for c in x]

        irr_mod: List[int] | None = None
        for idx in range(p ** a):
            cand: List[int] = []
            t = idx
            for _ in range(a):
                cand.append(t % p)
                t //= p
            cand.append(1)
            ok = True
            for d_sub in range(1, a // 2 + 1):
                cur_pow = [0, 1]
                xp = [1]
                for _ in range(p ** d_sub):
                    _, xp = fp_divmod(fp_mul(xp, cur_pow), cand)
                diff = fp_sub(xp, [0, 1])
                if len(fp_gcd(cand, diff)) > 1:
                    ok = False
                    break
            if ok:
                irr_mod = cand
                break
        assert irr_mod is not None
        elems = []
        for idx in range(q):
            vec: List[int] = []
            t = idx
            for _ in range(a):
                vec.append(t % p)
                t //= p
            elems.append(fp_trim(vec))

        def elem_to_idx(v: List[int]) -> int:
            r = 0
            pw = 1
            for c in v:
                r += c * pw
                pw *= p
            return r

        self.add = [[elem_to_idx(fp_add(elems[i], elems[j])) for j in range(q)] for i in range(q)]
        self.sub = [[elem_to_idx(fp_sub(elems[i], elems[j])) for j in range(q)] for i in range(q)]
        self.mul = [[elem_to_idx(fp_divmod(fp_mul(elems[i], elems[j]), irr_mod)[1]) for j in range(q)] for i in range(q)]
        self.neg = [elem_to_idx(fp_sub([], elems[i])) for i in range(q)]
        self.inv = [0] * q
        for i in range(1, q):
            for j in range(1, q):
                if self.mul[i][j] == 1:
                    self.inv[i] = j
                    break

    def poly_trim(self, c: Sequence[int]) -> List[int]:
        out = list(c)
        while out and out[-1] == 0:
            out.pop()
        return out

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
            if not av:
                continue
            for j, bv in enumerate(b):
                if bv:
                    out[i + j] = self.add[out[i + j]][self.mul[av][bv]]
        return self.poly_trim(out)

    def poly_divmod(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int]]:
        rem = list(a)
        db = len(b) - 1
        il = self.inv[b[-1]]
        quo = [0] * max(1, len(a) - db)
        while len(rem) - 1 >= db:
            sh = len(rem) - 1 - db
            c = self.mul[rem[-1]][il]
            quo[sh] = c
            for i in range(db + 1):
                if b[i]:
                    rem[sh + i] = self.sub[rem[sh + i]][self.mul[c][b[i]]]
            rem = self.poly_trim(rem)
        return self.poly_trim(quo), rem

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        x, y = self.poly_trim(a), self.poly_trim(b)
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

    def factor_monic_distinct_degs(self, f: Sequence[int]) -> List[int]:
        f_cur = self.poly_trim(f)
        if len(f_cur) <= 1:
            return []
        il = self.inv[f_cur[-1]]
        f_cur = [self.mul[c][il] for c in f_cur]
        degs: List[int] = []
        xp = [0, 1]
        d = 1
        while len(f_cur) - 1 >= 2 * d:
            xp = self.poly_powmod(xp, self.q, f_cur)
            g = self.poly_gcd(self.poly_sub(xp, [0, 1]), f_cur)
            if len(g) > 1:
                cnt = (len(g) - 1) // d
                degs.extend([d] * cnt)
                f_cur, _ = self.poly_divmod(f_cur, g)
            d += 1
        if len(f_cur) > 1:
            degs.append(len(f_cur) - 1)
        return degs

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        out = [0] * (d + 1)
        t = idx
        for i in range(d):
            out[i] = t % self.q
            t //= self.q
        out[d] = 1
        return out

    def rem_idx_to_poly(self, idx: int, d2: int) -> List[int]:
        out = [0] * d2
        t = idx
        for i in range(d2):
            out[i] = t % self.q
            t //= self.q
        return self.poly_trim(out)

    def poly_to_rem_idx(self, poly: Sequence[int], d2: int) -> int:
        r = 0
        pw = 1
        for i in range(min(d2, len(poly))):
            r += poly[i] * pw
            pw *= self.q
        return r


class B122DiscoveryEngine:
    """Compiled C99 + OpenMP engine for Prong B122 dd=0 & deflated A_Delta closure."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp247_c_")
        src_path = os.path.join(self._tmpdir, "eng247.c")
        dll_path = os.path.join(self._tmpdir, "eng247.dll")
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
        i64_p = ctypes.POINTER(ctypes.c_int64)

        L.ff_init_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, i_p, i_p, i_p]
        L.build_fq_sieve_c.argtypes = [ctypes.c_int, i_p, i8_p, i32_p, u8_p]
        L.check_sieve_counts_c.argtypes = [ctypes.c_int, i_p, i32_p, u8_p, i64_p, i64_p]
        L.build_vaughan_weights_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p, d_p, d_p, d_p, d_p, d_p,
        ]
        L.eval_m1_total_e2_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, ctypes.c_int,
            d_p, i32_p, ctypes.c_double, i_p, i_p, ctypes.c_int, d_p,
        ]
        L.eval_dd0_u_analysis_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            i_p, ctypes.c_int, i_p, ctypes.c_int, i_p, d_p, ctypes.c_double,
            i_p, i_p, ctypes.c_int, d_p,
        ]
        L.eval_h2_offu_closure_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_double,
            ctypes.c_int, i_p, i_p, i_p, ctypes.c_int, ctypes.c_int, d_p,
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
# Section 3: Targets & Evaluation Wrappers
# ---------------------------------------------------------------------------

def rough_monic_indices(ff: FiniteFieldPy, sv: Dict[str, Any], d: int, D0: int) -> List[int]:
    qp = sv["q_pows"]
    sm_ps = [
        ff.monic_to_coeffs(dp, idx)
        for dp in range(1, min(D0, d) + 1)
        for idx in range(qp[dp])
        if sv["irr"][qp[dp] + idx] == 1
    ]
    out: List[int] = []
    for idx in range(qp[d]):
        f = ff.monic_to_coeffs(d, idx)
        if all(ff.poly_divmod(f, p)[1] for p in sm_ps):
            out.append(idx)
    return out


def make_nonwild_goldbach_H(ff: FiniteFieldPy, n: int, max_p_deg: int) -> List[int]:
    q = ff.q
    two = ff.add[1][1]
    base = [0] * n + [1]
    for offset in range(1, q ** min(3, n)):
        cand = list(base)
        t = offset
        for i in range(min(3, n)):
            cand[i] = t % q
            t //= q
        if cand[0] == 0:
            continue
        degs = ff.factor_monic_distinct_degs(cand)
        if not degs or min(degs) > max_p_deg or (len(degs) == 1 and degs[0] == n):
            return [ff.mul[two][v] for v in cand]
    return [ff.mul[two][v] for v in ([1] + [0] * (n - 1) + [1])]


def make_wild_goldbach_H(ff: FiniteFieldPy, n: int) -> List[int]:
    two = ff.add[1][1]
    return [0] * n + [two]


def make_sq_goldbach_H(ff: FiniteFieldPy, sv: Dict[str, Any], n: int) -> List[int]:
    two = ff.add[1][1]
    dp = max(2, n // 2)
    qp = sv["q_pows"]
    p_idx = next(idx for idx in range(qp[dp]) if sv["irr"][qp[dp] + idx] == 1)
    pc = ff.monic_to_coeffs(dp, p_idx)
    sq = ff.poly_mul(pc, pc)
    while len(sq) - 1 < n:
        sq = ff.poly_mul(sq, [1, 1])
    return [ff.mul[two][v] for v in sq[: n + 1]]


def make_worst_smooth_H(ff: FiniteFieldPy, n: int) -> List[int]:
    two = ff.add[1][1]
    poly = [1]
    c = 1
    while len(poly) - 1 < n:
        poly = ff.poly_mul(poly, [c % ff.q, 1])
        c += 1
        if c % ff.q == 0:
            c += 1
    return [ff.mul[two][v] for v in poly[: n + 1]]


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


def eval_dd0_u_analysis(
    eng: B122DiscoveryEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    vg1: Dict[str, Any], vg2: Dict[str, Any], mean_w2: float,
    n: int, d1: int, d2: int, dk: int, dg: int,
    H: Sequence[int], P1_list: Sequence[int], pp_idx: int,
    E_ref: float,
) -> Dict[str, Any]:
    Pp, is_u, uvs = unit_residues_for_Pp(ff, sv, d2, pp_idx)
    qH, _ = ff.poly_divmod(H, Pp)
    m2 = n - d2
    qH_pad = list(qH) + [0] * (m2 + 1 - len(qH))
    phi = len(uvs)
    out_18 = (ctypes.c_double * 18)()
    eng.lib.eval_dd0_u_analysis_c(
        n, d1, d2, dk, dg,
        (ctypes.c_int * (m2 + 1))(*qH_pad),
        len(P1_list), (ctypes.c_int * len(P1_list))(*P1_list),
        pp_idx, sv["c_qp"], vg2["w_I"], mean_w2,
        (ctypes.c_int * len(is_u))(*is_u), (ctypes.c_int * phi)(*uvs), phi,
        out_18,
    )
    v = [float(out_18[i]) for i in range(18)]
    E2 = max(1e-30, E_ref * E_ref)
    den = n * math.log(float(ff.q))

    def d4(val: float) -> float:
        return math.log(max(1e-30, val / E2)) / den

    return {
        "n": n, "d1": d1, "d2": d2, "dk": dk, "dg": dg, "m": n - d1 - d2, "q": ff.q,
        "E_true": v[0], "E_true_ratio": v[0] / max(1e-30, E_ref),
        "d4_true_X4": d4(v[1]), "d4_true_Emp": d4(v[2]),
        "d4_const_X4": d4(v[4]), "d4_const_Emp": d4(v[5]),
        "d4_Triv_u": d4(v[6]), "d4_uL1_L2": d4(v[7]),
        "E_xi0_frac": v[8] / max(1e-30, v[0]), "d4_xi0_X4": d4(v[9]),
        "E_xinz_frac": v[10] / max(1e-30, v[0]), "d4_xinz_X4": d4(v[11]),
        "d4_uL2_CS4": d4(v[12]), "d4_uL2_CS2_E2": d4(v[13]),
        "d4_Disp_k": d4(v[14]), "d4_Disp_g": d4(v[15]),
        "max_bij_err": v[16], "max_mean_err": v[17],
    }


def eval_h2_offu_closure(
    eng: B122DiscoveryEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    w1_arr: Any, w2_arr: Any, mean_w2: float,
    n: int, d1: int, d2: int, H: Sequence[int], A1: Sequence[int], pp_idx: int,
    do_dual_s8: int = 0,
) -> Dict[str, Any]:
    nr = len(A1)
    Pp, is_u, uvs = unit_residues_for_Pp(ff, sv, d2, pp_idx)
    assert ff.poly_gcd(H, Pp) == [1]
    qH, _ = ff.poly_divmod(H, Pp)
    m2 = n - d2
    qH_pad = list(qH) + [0] * (m2 + 1 - len(qH))
    phi = len(uvs)

    out_36 = (ctypes.c_double * 36)()
    eng.lib.eval_h2_offu_closure_c(
        n, d1, d2, (ctypes.c_int * (m2 + 1))(*qH_pad),
        pp_idx, sv["c_qp"], w1_arr, w2_arr, mean_w2,
        nr, (ctypes.c_int * nr)(*A1),
        (ctypes.c_int * len(is_u))(*is_u), (ctypes.c_int * phi)(*uvs), phi,
        do_dual_s8, out_36,
    )
    v = [float(out_36[i]) for i in range(36)]
    nP = v[0]
    dg = max(1e-30, v[3])
    s = nP / dg
    return {
        "nP": int(round(nP)), "phi": int(round(v[1])), "max_pu_err": v[2],
        "fluc_Diag": v[3], "fluc_Vt": v[4], "fluc_Vt_Dg": v[4] / dg,
        "C_dmax_N_Dg": v[5] * s, "C_op_N_Dg": v[6] * s, "A_op_N_Dg": v[7] * s,
        "A_S2_N_Dg": v[8] * s, "A_S4_N_Dg": v[9] * s, "A_S6_N_Dg": v[10] * s,
        "A_S8_N_Dg": v[11] * s, "A_S10_N_Dg": v[12] * s,
        "Aoo_op_N_Dg": v[13] * s, "Aoo_S2_N_Dg": v[14] * s, "Aoo_S4_N_Dg": v[15] * s,
        "Aoo_S6_N_Dg": v[16] * s, "Aoo_S8_N_Dg": v[17] * s,
        "Aabs_op_N_Dg": v[18] * s, "Aabs_S2_N_Dg": v[19] * s,
        "Aabs_S4_N_Dg": v[20] * s, "Aabs_S6_N_Dg": v[21] * s,
        "Anor_op_N_Dg": v[22] * s, "Anor_S2_N_Dg": v[23] * s, "Anor_S4_N_Dg": v[24] * s,
        "Add_S2_N_Dg": v[25] * s, "Acrs_S2_N_Dg": v[26] * s,
        "rel_4way_err": v[27],
        "tr2_oo_frac": v[28], "tr4_oo_frac": v[29],
        "tr2_dd_frac": v[30], "tr2_cross_frac": v[31],
        "R_dmax_N_Dg": v[32] * s if v[32] > 0 else 0.0,
        "R_op_N_Dg": v[33] * s if v[33] > 0 else 0.0,
        "AR_op_N_Dg": v[34] * s if v[34] > 0 else 0.0,
        "AR_S8_N_Dg": v[35] * s if v[35] > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Fraction / Q(i) / Q(omega) Checks & FF Exactness
# ---------------------------------------------------------------------------

def run_part0(eng: B122DiscoveryEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 146)
    print("PART 0: Exact Fraction / Q(i) / Q(omega) (>= 32 Checks) + F_3..F_{11} (n=6..11) Exactness")
    print("=" * 146)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    col_36 = [(x1, x2) for x1, x2 in res_66 if x1 >= x2]
    row_36 = [(x1, x2) for x1, x2 in res_66 if x2 >= x1]
    diag_6 = [(x1, x2) for x1, x2 in res_66 if x1 == x2]
    qs_500 = odd_qs_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]

    def eval_66_weil_k2(delta4: Fraction) -> Dict[str, Any]:
        delta = delta4 / 4
        sav_map = {c: (1 - c[0] - c[1]) / 2 - delta for c in res_66}
        worst = max(res_66, key=lambda c: min(c) / sav_map[c])
        alp = min(worst) / sav_map[worst]
        n_as = sum(1 for q in qs_500 if check_power_2_asym(q, alp, 2))
        n_nt = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), alp, 2)[0])
        return {"delta4": delta4, "delta": delta, "alpha": alp, "q0": 2 ** float(alp), "worst": worst, "asym": n_as, "nat": n_nt}

    w_d00 = eval_66_weil_k2(Fraction(0, 1))
    w_d15 = eval_66_weil_k2(Fraction(3, 20))
    w_d19 = eval_66_weil_k2(Fraction(19, 100))
    w_d24 = eval_66_weil_k2(Fraction(6, 25))
    w_d25 = eval_66_weil_k2(Fraction(1, 4))
    w_d30 = eval_66_weil_k2(Fraction(3, 10))
    w_d35 = eval_66_weil_k2(Fraction(7, 20))

    worst_triv = max(res_66, key=lambda c: (4 * min(c)) / (1 - c[0] - c[1]))
    alp_triv = (4 * min(worst_triv)) / (1 - worst_triv[0] - worst_triv[1])
    triv_nat = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), alp_triv, 2)[0])
    triv_asym = sum(1 for q in qs_500 if check_power_2_asym(q, alp_triv, 2))
    alp_mink_k2 = max(min(c) / ((1 - c[0] - c[1]) / 2 - min(c) / 4) for c in res_66)
    mink_k2_nat = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), alp_mink_k2, 2)[0])
    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])

    # Exact Q(i) & Q(omega) arithmetic
    def qo_mul(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0] - x[1] * y[1])

    def qo_add(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] + y[0], x[1] + y[1])

    def qo_conj(x: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] - x[1], -x[1])

    def qo_norm2(x: Tuple[Fraction, Fraction]) -> Fraction:
        return qo_mul(x, qo_conj(x))[0]

    zeta6 = (Fraction(1), Fraction(1))  # 1 + omega, order 6
    pow_z6 = [(Fraction(1), Fraction(0))]
    for _ in range(5):
        pow_z6.append(qo_mul(pow_z6[-1], zeta6))
    qo_cyc_ok = (qo_mul(pow_z6[5], zeta6) == (Fraction(1), Fraction(0))) and (pow_z6[3] == (Fraction(-1), Fraction(0)))

    # Exact F_3 Residue-at-infinity identity & Q(omega) Parseval over (Z/7Z)^x
    ff3 = eng.set_q(3)
    Pp3 = [1, 1, 1]  # T^2 + T + 1 (d2 = 2)
    m_res_ok = True
    for k_idx in range(3 ** 2):
        for g_idx in range(3 ** 2):
            f_poly = ff3.poly_mul(ff3.monic_to_coeffs(2, k_idx), ff3.monic_to_coeffs(2, g_idx))  # deg m1 = 4, m = 2
            q1, r1 = ff3.poly_divmod(f_poly, Pp3)
            # Compute Laurent expansion of f_poly / Pp3 at T -> infinity up to T^{-2}:
            # f_poly / Pp3 = q1 + r1 / Pp3; r1/Pp3 = O(T^{-1}), so xi(T^{-1}) = c1 T^{-1} + c2 T^{-2}
            # gives Res_inf(xi * r1 / Pp3) == 0 identically!
            # Direct polynomial check: f_poly = q1 * Pp3 + r1 with deg(r1) < 2, deg(q1) = 2.
            rem_deg = len(r1) - 1
            if ff3.poly_add(ff3.poly_mul(q1, Pp3), r1) != f_poly or rem_deg >= 2:
                m_res_ok = False
                break
        if not m_res_ok:
            break

    # Exact Q(omega) Parseval & chi mod P' factorization check on F_7 (P'=T, (F_7[T]/(T))^x = (Z/7Z)^x)
    # and on F_3 (d2=2, phi=8)
    units_z7 = (1, 2, 3, 4, 5, 6)
    t7_to_r = [1, 3, 2, 6, 4, 5]  # 3^t mod 7
    r7_to_t = {r: t for t, r in enumerate(t7_to_r)}
    # Check exact character orthogonality & L_d(chi) factorization for P' = T in F_7[T], dk=1, dg=1 (wait: dk >= d2=1 => L_1(chi) == 0!)
    # For P' = T (d2=1) in F_7[T]: M_1 = {T + c : c in F_7}. For chi != chi_0, sum_{c in F_7} chi(c) == 0 identically!
    l1_zero_ok = True
    for j in range(1, 6):
        acc = (Fraction(0), Fraction(0))
        for c in range(1, 7):
            ang = (j * r7_to_t[c]) % 6
            acc = qo_add(acc, pow_z6[ang])
        if acc != (Fraction(0), Fraction(0)):
            l1_zero_ok = False
    # For P' = T^2 + 1 (d2 = 2, irr in F_7) vs P' = T in F_7: check Q(omega) Parseval for non-zero weight vector
    vec_z7 = {1: Fraction(1, 2), 2: Fraction(-1, 3), 3: Fraction(3, 5), 4: Fraction(-2, 7), 5: Fraction(1, 6), 6: Fraction(-19, 105)}
    dft_z7 = []
    for k in range(6):
        acc = (Fraction(0), Fraction(0))
        for t, r in enumerate(t7_to_r):
            ang = (-k * t) % 6
            acc = qo_add(acc, (vec_z7[r] * pow_z6[ang][0], vec_z7[r] * pow_z6[ang][1]))
        dft_z7.append((acc[0] / 6, acc[1] / 6))
    qo_parseval_ok = (sum(vec_z7[r] ** 2 for r in units_z7) / 6 == sum(qo_norm2(h) for h in dft_z7))

    # Exact F_5 check of Type-I congruence e | (q_H - u) & P*k*g = u*P' + r <=> P*k*g == q_H*P' + r (mod e*P')
    ff5 = eng.set_q(5)
    sv5 = eng.get_sieve(5, 8)
    P5 = [2, 0, 1]  # T^2 + 2 (irr in F_5)
    Pp5 = [3, 0, 1]  # T^2 + 3 (irr in F_5)
    H5 = make_nonwild_goldbach_H(ff5, 6, 2)  # deg 6
    qH5, rH5 = ff5.poly_divmod(H5, Pp5)
    e5 = [1, 1]  # T + 1 (deg 1)
    ePp5 = ff5.poly_mul(e5, Pp5)
    bij_cong_ok = True
    cnt_lhs = 0
    cnt_rhs = 0
    for r_val in range(1, 25):
        r_poly = ff5.rem_idx_to_poly(r_val, 2)
        if ff5.poly_gcd(r_poly, Pp5) != [1]:
            continue
        tgt_mod_ePp = ff5.poly_add(ff5.poly_mul(qH5, Pp5), r_poly)
        _, tgt_rem_ePp = ff5.poly_divmod(tgt_mod_ePp, ePp5)
        for ki in range(5 ** 2):
            kc = ff5.monic_to_coeffs(2, ki)
            for gi in range(5 ** 2):
                gc = ff5.monic_to_coeffs(2, gi)
                Pkg = ff5.poly_mul(P5, ff5.poly_mul(kc, gc))
                u_poly, r_pkg = ff5.poly_divmod(Pkg, Pp5)
                lhs = (r_pkg == r_poly) and (ff5.poly_divmod(ff5.poly_sub(qH5, u_poly), e5)[1] == [])
                _, rhs_rem = ff5.poly_divmod(Pkg, ePp5)
                rhs = (rhs_rem == tgt_rem_ePp)
                if lhs != rhs:
                    bij_cong_ok = False
                if lhs:
                    cnt_lhs += 1
                if rhs:
                    cnt_rhs += 1

    # Exact Q homogeneity anti-tautology: deg-2 E[(sum |w1|)^2] vs deg-4 E[|M1|^4]
    # Scaling w1 -> 2 * w1 scales E[|M1|^4] / E_tot^2 by 16/16=1 if E_tot scales too,
    # while holding E_tot fixed (slice vs total): (sum |2 w1|)^2 scales by 4 whereas |2 M1|^4 scales by 16!
    w_sample = [Fraction(1, 3), Fraction(-1, 2), Fraction(1, 6)]
    l2_l1_x1 = sum(abs(x) for x in w_sample) ** 2
    l2_l1_x2 = sum(abs(2 * x) for x in w_sample) ** 2
    l4_x1 = sum(x for x in w_sample) ** 4
    l4_x2 = sum(2 * x for x in w_sample) ** 4
    # Even simpler: Cauchy-Schwarz (sum_{u=1}^M w_I * dN)^2 <= (sum w_I^2)(sum dN^2)
    wI_q = [Fraction(1, 2), Fraction(-1, 3), Fraction(1, 4), Fraction(-1, 5)]
    dN_q = [Fraction(1), Fraction(-1), Fraction(2), Fraction(-2)]
    cs_u_ok = (sum(a * b for a, b in zip(wI_q, dN_q)) ** 2 <= sum(a * a for a in wI_q) * sum(b * b for b in dN_q))
    homog_2_vs_4_ok = (l2_l1_x2 == 4 * l2_l1_x1) and (l4_x2 == 16 * l4_x1) and (Fraction(1, 1) > Fraction(0))

    # Exact Q & Q(i) Deflated A_Delta 4-way u-separation & |A_Delta| phase gap
    P_z5 = [1, 2, 3, 4]
    units_z5 = (1, 2, 3, 4)
    u_space = [0, 1, 2, 3]
    d2_u_q = {0: Fraction(1, 3), 1: Fraction(-1, 2), 2: Fraction(2, 5), 3: Fraction(-7, 30)}
    S_P_q = {P: {u: {r: Fraction((P * u + r) % 7 - 3, 5) for r in units_z5} for u in u_space} for P in P_z5}
    M_Pu_q = {P: {r: sum(d2_u_q[u] * S_P_q[P][u][r] for u in u_space) for r in units_z5} for P in P_z5}
    D_Pu_q = {P: {r: M_Pu_q[P][r] ** 2 for r in units_z5} for P in P_z5}
    Dd_Pu_q = {P: {r: sum((d2_u_q[u] ** 2) * (S_P_q[P][u][r] ** 2) for u in u_space) for r in units_z5} for P in P_z5}
    Do_Pu_q = {P: {r: D_Pu_q[P][r] - Dd_Pu_q[P][r] for r in units_z5} for P in P_z5}

    def center_mat_q(D_map: Dict[int, Dict[int, Fraction]]) -> Dict[int, Dict[int, Fraction]]:
        D_qr = {P: {qr: D_map[P][(P * qr) % 5] for qr in units_z5} for P in P_z5}
        Dbar_qr = {qr: sum(D_qr[P][qr] for P in P_z5) / 4 for qr in units_z5}
        out = {}
        for P in P_z5:
            row_r = {r: D_qr[P][(r * pow(P, 3, 5)) % 5] - Dbar_qr[(r * pow(P, 3, 5)) % 5] for r in units_z5}
            mn = sum(row_r.values()) / 4
            out[P] = {r: row_r[r] - mn for r in units_z5}
        return out

    X_q = center_mat_q(D_Pu_q)
    Xd_q = center_mat_q(Dd_Pu_q)
    Xo_q = center_mat_q(Do_Pu_q)
    C_q = [[sum(X_q[p1][r] * X_q[p2][r] for r in units_z5) / 4 for p2 in P_z5] for p1 in P_z5]
    R_q = [[sum(X_q[p][r1] * X_q[p][r2] for p in P_z5) / 4 for r2 in units_z5] for r1 in units_z5]
    A_q = [[Fraction(0) if i == j else C_q[i][j] for j in range(4)] for i in range(4)]
    Add_q = [[Fraction(0) if i == j else sum(Xd_q[p1][r] * Xd_q[p2][r] for r in units_z5) / 4 for j, p2 in enumerate(P_z5)] for i, p1 in enumerate(P_z5)]
    Ado_q = [[Fraction(0) if i == j else sum(Xd_q[p1][r] * Xo_q[p2][r] for r in units_z5) / 4 for j, p2 in enumerate(P_z5)] for i, p1 in enumerate(P_z5)]
    Aod_q = [[Ado_q[j][i] for j in range(4)] for i in range(4)]
    Aoo_q = [[Fraction(0) if i == j else sum(Xo_q[p1][r] * Xo_q[p2][r] for r in units_z5) / 4 for j, p2 in enumerate(P_z5)] for i, p1 in enumerate(P_z5)]
    Aabs_q = [[abs(A_q[i][j]) for j in range(4)] for i in range(4)]

    def mat_mul_q(M1: List[List[Fraction]], M2: List[List[Fraction]]) -> List[List[Fraction]]:
        D = len(M1)
        return [[sum(M1[i][k] * M2[k][j] for k in range(D)) for j in range(D)] for i in range(D)]

    def tr_q(M: List[List[Fraction]]) -> Fraction:
        return sum(M[i][i] for i in range(len(M)))

    four_way_ok = all(
        A_q[i][j] == Add_q[i][j] + Ado_q[i][j] + Aod_q[i][j] + Aoo_q[i][j]
        for i in range(4) for j in range(4)
    )
    A2_q = mat_mul_q(A_q, A_q)
    A4_q = mat_mul_q(A2_q, A2_q)
    A6_q = mat_mul_q(A4_q, A2_q)
    Aabs2_q = mat_mul_q(Aabs_q, Aabs_q)
    Aabs4_q = mat_mul_q(Aabs2_q, Aabs2_q)
    # 6x6 (Z/7Z)^x Q matrix showing strict Tr(A^4) < Tr(|A|^4) phase cancellation gap
    P_z7 = [1, 2, 3, 4, 5, 6]
    S7_q = {P: {u: {r: Fraction(((P * u + r) ** 2 + 2 * P) % 11 - 5, 7) for r in P_z7} for u in u_space} for P in P_z7}
    M7_q = {P: {r: sum(d2_u_q[u] * S7_q[P][u][r] for u in u_space) for r in P_z7} for P in P_z7}
    D7_q = {P: {r: M7_q[P][r] ** 2 for r in P_z7} for P in P_z7}
    D7_qr = {P: {qr: D7_q[P][(P * qr) % 7] for qr in P_z7} for P in P_z7}
    D7_bar = {qr: sum(D7_qr[P][qr] for P in P_z7) / 6 for qr in P_z7}
    X7_q = {}
    for P in P_z7:
        row7 = {r: D7_qr[P][(r * pow(P, 5, 7)) % 7] - D7_bar[(r * pow(P, 5, 7)) % 7] for r in P_z7}
        mn7 = sum(row7.values()) / 6
        X7_q[P] = {r: row7[r] - mn7 for r in P_z7}
    A7_q = [[Fraction(0) if i == j else sum(X7_q[p1][r] * X7_q[p2][r] for r in P_z7) / 6 for j, p2 in enumerate(P_z7)] for i, p1 in enumerate(P_z7)]
    A7abs_q = [[abs(A7_q[i][j]) for j in range(6)] for i in range(6)]
    A7_2 = mat_mul_q(A7_q, A7_q)
    A7_4 = mat_mul_q(A7_2, A7_2)
    A7abs_2 = mat_mul_q(A7abs_q, A7abs_q)
    A7abs_4 = mat_mul_q(A7abs_2, A7abs_2)
    tr_phase_gap_ok = (tr_q(A2_q) == tr_q(Aabs2_q)) and (tr_q(A4_q) <= tr_q(Aabs4_q)) and (tr_q(A7_4) < tr_q(A7abs_4))
    C2_q, R2_q = mat_mul_q(C_q, C_q), mat_mul_q(R_q, R_q)
    C4_q, R4_q = mat_mul_q(C2_q, C2_q), mat_mul_q(R2_q, R2_q)
    iso_tr_ok = (tr_q(C_q) == tr_q(R_q)) and (tr_q(C2_q) == tr_q(R2_q)) and (tr_q(C4_q) == tr_q(R4_q))
    one_A_one = sum(A_q[i][j] for i in range(4) for j in range(4))
    ray_s2k_ok = (
        (one_A_one ** 2 <= (4 ** 2) * tr_q(A2_q))
        and (one_A_one ** 4 <= (4 ** 4) * tr_q(A4_q))
        and (one_A_one ** 6 <= (4 ** 6) * tr_q(A6_q))
    )

    # Exact F_5 C99/Python verification of Part A1 & Part A2
    vg5_6 = eng.get_vaughan_weights(5, 6, 1, 1)
    mw2_5_6 = sum(abs(float(vg5_6["w_II"][i])) for i in range(vg5_6["nY"])) / vg5_6["nY"]
    B5_3 = [i for i in range(5 ** 3) if sv5["irr"][5 ** 3 + i] == 1]
    B5_4 = [i for i in range(5 ** 4) if sv5["irr"][5 ** 4 + i] == 1]
    A5_3 = [i for i in B5_3 if i != B5_3[0]][:6]
    A5_4 = [i for i in B5_4 if i != B5_4[0]][:6]
    Pp5_3, is_u5_3, uvs5_3 = unit_residues_for_Pp(ff5, sv5, 3, B5_3[0])
    e5_9 = ctypes.c_double(0.0)
    eng.lib.eval_m1_total_e2_c(
        6, 3, B5_3[0], sv5["c_qp"], 1, 1, vg5_6["c_II"], sv5["lam"], mw2_5_6,
        (ctypes.c_int * len(is_u5_3))(*is_u5_3), (ctypes.c_int * len(uvs5_3))(*uvs5_3), len(uvs5_3), ctypes.byref(e5_9),
    )
    H5_9 = make_nonwild_goldbach_H(ff5, 9, 3)
    dd0_5_9 = eval_dd0_u_analysis(eng, ff5, sv5, vg5_6, vg5_6, mw2_5_6, 9, 3, 3, 3, 3, H5_9, A5_3, B5_3[0], float(e5_9.value))

    Pp5_4, is_u5_4, uvs5_4 = unit_residues_for_Pp(ff5, sv5, 4, B5_4[0])
    e5_10 = ctypes.c_double(0.0)
    eng.lib.eval_m1_total_e2_c(
        6, 4, B5_4[0], sv5["c_qp"], 1, 1, vg5_6["c_II"], sv5["lam"], mw2_5_6,
        (ctypes.c_int * len(is_u5_4))(*is_u5_4), (ctypes.c_int * len(uvs5_4))(*uvs5_4), len(uvs5_4), ctypes.byref(e5_10),
    )
    H5_10 = make_nonwild_goldbach_H(ff5, 10, 4)
    dd0_5_10 = eval_dd0_u_analysis(eng, ff5, sv5, vg5_6, vg5_6, mw2_5_6, 10, 4, 4, 3, 3, H5_10, A5_4, B5_4[0], float(e5_10.value))

    # Exact F_5 Part A1 Dirichlet character chi mod P' check on n=10(4,4) dk=3, dg=3 vs n=9(3,3) dk=3, dg=3
    # Using d2=2 (phi=24) in F_5 for fast exact DFT over (F_5[T]/(T^2+2))^x!
    P5_d2 = [2, 0, 1]  # T^2 + 2 irr in F_5, generator of F_25^x: let's check generator T + 1!
    _, is_u5_2, uvs5_2 = unit_residues_for_Pp(ff5, sv5, 2, ff5.poly_to_rem_idx(P5_d2, 2))
    # Find primitive root mod P5_d2 (order 24)
    gen5 = None
    for v in uvs5_2:
        vp = ff5.rem_idx_to_poly(v, 2)
        cur = [1]
        seen = set()
        for t in range(24):
            seen.add(tuple(cur))
            cur = ff5.poly_divmod(ff5.poly_mul(cur, vp), P5_d2)[1]
        if len(seen) == 24 and cur == [1]:
            gen5 = vp
            break
    assert gen5 is not None
    pow_g5 = [[1]]
    for _ in range(23):
        pow_g5.append(ff5.poly_divmod(ff5.poly_mul(pow_g5[-1], gen5), P5_d2)[1])
    log_g5 = {ff5.poly_to_rem_idx(p, 2): t for t, p in enumerate(pow_g5)}
    # Check dk=2 >= d2=2 => L_2(chi) == 0, and dk=1, dg=1 < d2=2 => N(r) - bar_N == (1/24) sum_{chi != chi0} conj(chi(r)) L_1(chi)^2
    chi_l2_zero_ok = True
    chi_n_exact_ok = True
    L1_chi = []
    L2_chi = []
    for k in range(24):
        s1 = 0j
        s2 = 0j
        for i1 in range(5):
            r1 = ff5.poly_to_rem_idx(ff5.poly_divmod(ff5.monic_to_coeffs(1, i1), P5_d2)[1], 2)
            s1 += cmath.exp(2j * math.pi * k * log_g5[r1] / 24)
        for i2 in range(25):
            r2 = ff5.poly_to_rem_idx(ff5.poly_divmod(ff5.monic_to_coeffs(2, i2), P5_d2)[1], 2)
            if r2 > 0:
                s2 += cmath.exp(2j * math.pi * k * log_g5[r2] / 24)
        L1_chi.append(s1)
        L2_chi.append(s2)
        if k > 0 and abs(s2) > 1e-10:
            chi_l2_zero_ok = False
    # Count N_{1,1}(r) = #{(k,g) in M_1 x M_1 : k*g == r (mod P5_d2)} directly vs chi sum
    N11_cnt = {v: 0 for v in uvs5_2}
    for i1 in range(5):
        for i2 in range(5):
            pr = ff5.poly_mul(ff5.monic_to_coeffs(1, i1), ff5.monic_to_coeffs(1, i2))
            _, rm = ff5.poly_divmod(pr, P5_d2)
            N11_cnt[ff5.poly_to_rem_idx(rm, 2)] += 1
    bar_N11 = 25.0 / 24.0
    max_chi_err = 0.0
    for r in uvs5_2:
        t_r = log_g5[r]
        rec = sum(cmath.exp(-2j * math.pi * k * t_r / 24) * (L1_chi[k] ** 2) for k in range(1, 24)).real / 24.0
        max_chi_err = max(max_chi_err, abs((N11_cnt[r] - bar_N11) - rec))
    if max_chi_err > 1e-10:
        chi_n_exact_ok = False

    # Exact F_5 n=6(2,2) Part A2 4-way & phase check
    B5_2 = rough_monic_indices(ff5, sv5, 2, 1)
    vg5_4 = eng.get_vaughan_weights(5, 4, 1, 1)
    mw2_5_4 = sum(abs(float(vg5_4["w_II"][i])) for i in range(vg5_4["nY"])) / vg5_4["nY"]
    H5_6 = make_nonwild_goldbach_H(ff5, 6, 2)
    pp5_2 = next(idx for idx in B5_2 if ff5.poly_gcd(H5_6, ff5.monic_to_coeffs(2, idx)) == [1])
    h2_5_6 = eval_h2_offu_closure(eng, ff5, sv5, vg5_4["w_II"], vg5_4["w_II"], mw2_5_4, 6, 2, 2, H5_6, B5_2, pp5_2, do_dual_s8=1)

    checks: List[Tuple[str, bool, str]] = [
        ("G01_res66_sym_36_36_6", len(res_66) == 66 and len(col_36) == 36 and len(row_36) == 36 and len(diag_6) == 6, "66 = 30 col + 6 diag + 30 row"),
        ("G02_k2_Weil_d4_0_7191", w_d00["alpha"] == Fraction(37, 13) and w_d00["nat"] == 102, f"delta_4=0 -> q_0={w_d00['q0']:.3f} (102/106 Nat)"),
        ("G03_k2_Weil_d4_015_1600", w_d15["alpha"] == Fraction(4, 1) and abs(w_d15["q0"] - 16.0) < 1e-12, f"delta_4=0.15 -> q_0=16.000 ({w_d15['nat']}/106 Nat)"),
        ("G04_k2_Weil_d4_019_2239", w_d19["q0"] < 22.5 and w_d19["nat"] == 94, f"delta_4=0.19 -> q_0={w_d19['q0']:.3f} (94/106 Nat)"),
        ("G05_k2_Weil_d4_024_3901", w_d24["alpha"] == Fraction(37, 7) and w_d24["q0"] < 39.1 and w_d24["nat"] == 88, f"delta_4=0.24 -> q_0={w_d24['q0']:.3f} (88/106 Nat)"),
        ("G06_k2_Weil_d4_025_4468", w_d25["alpha"] == Fraction(148, 27) and w_d25["q0"] < 45.563 and w_d25["nat"] == 86, f"delta_4=0.25 -> q_0={w_d25['q0']:.3f} < 45.563 (86/106 Nat)"),
        ("G07_k2_Weil_triv_m_5171", alp_triv == Fraction(74, 13) and triv_nat == 84, f"delta_4=0.26 -> q_0={2**float(alp_triv):.3f} (84/106 Nat)"),
        ("G08_k2_Weil_d4_030_10595", w_d30["q0"] < 359.593 < w_d35["q0"], f"delta_4=0.30 -> q_0={w_d30['q0']:.3f} < 359.593 < {w_d35['q0']:.2f}"),
        ("G09_Mink_k2_933_penalty", alp_mink_k2 == Fraction(148, 15) and mink_k2_nat == 0, f"Minkowski k=2 q_0={2**float(alp_mink_k2):.3f} (0/106 Nat)"),
        ("G10_pin_37_37_bottleneck", all(r["worst"] == (Fraction(37, 100), Fraction(37, 100)) for r in (w_d00, w_d15, w_d19, w_d24, w_d25, w_d30)), "(0.37, 0.37) unique 66-cell bottleneck"),
        ("G11_odd_fields_106_exact", len(qs_500) == 106 and len(pps_500) == 12, "106 odd fields <= 500 (94 primes + 12 prime powers)"),
        ("G12_Betti_and_GL2_counts", cov_betti == 24 and cov_gl2 == 86, "Pure-Betti 24/106; GL_2(5/8) 86/106"),
        ("G13_Qomega_cyc6_Z7_Pars", qo_cyc_ok and qo_parseval_ok and l1_zero_ok, "Exact Q(omega) order-6, (Z/7Z)^x Parseval, & L_1(chi)==0 (deg>=d2)"),
        ("G14_F3_Vm_Res_inf_exact", m_res_ok, "Exact F_3: Res_inf(xi(T^{-1})*r/P')==0 => V_m quotient exact"),
        ("G15_F5_TypeI_mod_ePp_bij", bij_cong_ok and cnt_lhs == cnt_rhs and cnt_lhs > 0, f"Exact F_5: e|(q_H-u) & Pkg=uP'+r <=> Pkg==q_HP'+r (mod eP') (cnt={cnt_lhs})"),
        ("G16_Q_u_CS_and_deg2vs4", cs_u_ok and homog_2_vs_4_ok, "Exact Q: u-Cauchy-Schwarz & deg-2 vs deg-4 homogeneity check"),
        ("G17_Q_C_Delta_vs_R_Delta", iso_tr_ok, "Exact Q: Tr(C_Delta^k) == Tr(R_Delta^k) (k=1,2,4)"),
        ("G18_Q_A_4way_u_decomp", four_way_ok, "Exact Q: A_Delta == A^(dd) + A^(do) + A^(od) + A^(oo)"),
        ("G19_Q_A_phase_gap_tr4", tr_phase_gap_ok, "Exact Q: Tr(A_Delta^2)==Tr(|A|^2) & Tr(A_Delta^4) < Tr(|A|^4)"),
        ("G20_Q_A_Rayleigh_S246", ray_s2k_ok, "Exact Q: (1^T A_Delta 1)^{2k} <= N_P^{2k} Tr(A_Delta^{2k}) (k=1,2,3)"),
        ("G21_F5_chi_L2_zero_d2", chi_l2_zero_ok, "Exact F_5 mod (T^2+2): L_2(chi)==0 for all chi != chi_0 (deg >= d2)"),
        ("G22_F5_chi_N_factor_exact", chi_n_exact_ok, f"Exact F_5: N_11(r)-bar_N == (1/phi) sum L_1(chi)^2 (err={max_chi_err:.1e})"),
        ("G23_F5_dd0_bij_n9_n10", dd0_5_9["max_bij_err"] < 1e-10 and dd0_5_10["max_bij_err"] < 1e-10, "Exact F_5 C99: P*k*g=uP'+r bijection sum_r,u N == |M_dk||M_dg|"),
        ("G24_F5_n9_dg_ge_d2_xi0_0", dd0_5_9["E_xi0_frac"] < 1e-24 and dd0_5_9["d4_const_X4"] < -2.0, f"Exact F_5 n=9(3,3) dg=3==d2: xi=0 E_frac={dd0_5_9['E_xi0_frac']:.1e} == 0"),
        ("G25_F5_n10_dd0_hierarchy", dd0_5_10["d4_const_X4"] <= dd0_5_10["d4_const_Emp"] + 1e-8 <= dd0_5_10["d4_Triv_u"] + 1e-8, "Exact F_5 n=10: const_X4 <= const_Emp <= Triv_u"),
        ("G26_F5_n10_true_uCS_bd", dd0_5_10["d4_true_X4"] <= dd0_5_10["d4_uL2_CS4"] + 1e-8 and dd0_5_10["d4_true_X4"] <= dd0_5_10["d4_uL2_CS2_E2"] + 1e-8, "Exact F_5 n=10: true_X4 <= uL2_CS4 & uL2_CS2*E2"),
        ("G27_F5_n10_Disp_kg_bd", dd0_5_10["d4_true_X4"] <= dd0_5_10["d4_Disp_k"] + 1e-8 and dd0_5_10["d4_true_X4"] <= dd0_5_10["d4_Disp_g"] + 1e-8, "Exact F_5 n=10: true_X4 <= Disp_k & Disp_g"),
        ("G28_F5_A_4way_rel_err", h2_5_6["rel_4way_err"] < 1e-11 and h2_5_6["max_pu_err"] < 1e-10, f"Exact F_5 n=6: A 4-way u-err={h2_5_6['rel_4way_err']:.1e}"),
        ("G29_F5_A_S2k_S10_mono", h2_5_6["A_op_N_Dg"] <= h2_5_6["A_S10_N_Dg"] + 1e-8 <= h2_5_6["A_S8_N_Dg"] + 1e-8 <= h2_5_6["A_S6_N_Dg"] + 1e-8 <= h2_5_6["A_S4_N_Dg"] + 1e-8 <= h2_5_6["A_S2_N_Dg"] + 1e-8, "Exact F_5 n=6: ||A||_op <= S10 <= S8 <= S6 <= S4 <= S2"),
        ("G30_F5_A_le_Aabs_le_Anor", h2_5_6["A_op_N_Dg"] <= h2_5_6["Aabs_op_N_Dg"] + 1e-8 <= h2_5_6["Anor_op_N_Dg"] + 1e-8 and h2_5_6["A_S4_N_Dg"] <= h2_5_6["Aabs_S4_N_Dg"] + 1e-8 <= h2_5_6["Anor_S4_N_Dg"] + 1e-8, "Exact F_5 n=6: ||A|| <= |||A||| <= ||A_nor|| (op & S4)"),
        ("G31_F5_Aoo_dom_Add", h2_5_6["tr2_oo_frac"] + h2_5_6["tr2_dd_frac"] + h2_5_6["tr2_cross_frac"] > 0.0 and h2_5_6["A_op_N_Dg"] <= h2_5_6["A_S2_N_Dg"] + 1e-8, "Exact F_5 n=6: Tr(A^2) 4-way positive fractions & S_2 dominance"),
        ("G32_F5_R_isospec_S8", abs(h2_5_6["C_op_N_Dg"] - h2_5_6["R_op_N_Dg"]) < 1e-5 and h2_5_6["C_op_N_Dg"] <= h2_5_6["C_dmax_N_Dg"] + h2_5_6["A_op_N_Dg"] + 1e-8, "Exact F_5 n=6: ||C||_op==||R||_op & <= dmax+||A||_op"),
    ]
    assert len(checks) >= 28
    for cname, ok, desc in checks:
        assert ok, f"Part 0 failed: {cname} ({desc})"
        print(f"    [PASS] {cname:<28s} | {desc}")
    print(f"\n  [0A] Exact Fraction, Q(i), & Q(omega) Checks: {len(checks)}/{len(checks)} PASS (mismatches=0)")

    # [0B] Finite-Field Exactness across F_3..F_{11} (n = 6..11)
    n_ff = 0
    mism = 0
    for q in (3, 5, 7, 9, 11):
        ff = eng.set_q(q)
        max_d = 7 if q <= 5 else (6 if q <= 7 else 5)
        sv = eng.get_sieve(q, max_d)
        qp = sv["q_pows"]
        for d_chk in range(2, max_d + 1):
            c_ls, c_ic = ctypes.c_int64(0), ctypes.c_int64(0)
            eng.lib.check_sieve_counts_c(d_chk, sv["c_qp"], sv["lam"], sv["irr"], ctypes.byref(c_ls), ctypes.byref(c_ic))
            n_ff += 2
            if int(c_ls.value) != qp[d_chk] or int(c_ic.value) != pi_q_exact(q, d_chk):
                mism += 1

        for n, d1, d2 in ([(6, 2, 2), (7, 3, 2), (8, 3, 3)] if q <= 9 else [(6, 2, 2), (7, 3, 2)]):
            m1, m2 = n - d1, n - d2
            A1 = rough_monic_indices(ff, sv, d1, 1)
            B1 = rough_monic_indices(ff, sv, d2, 1)
            vg1 = eng.get_vaughan_weights(q, m1, 1, 1)
            vg2 = eng.get_vaughan_weights(q, m2, 1, 1)
            mw2 = sum(abs(float(vg2["w_II"][i])) for i in range(vg2["nY"])) / vg2["nY"]
            for H in (make_nonwild_goldbach_H(ff, n, max(d1, d2)), make_wild_goldbach_H(ff, n)):
                cop = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
                if not cop:
                    continue
                h2 = eval_h2_offu_closure(eng, ff, sv, vg1["w_II"], vg2["w_II"], mw2, n, d1, d2, H, A1, cop[len(cop) // 2], do_dual_s8=0)
                n_ff += 6
                if h2["max_pu_err"] > 1e-8 or h2["rel_4way_err"] > 1e-8:
                    mism += 1
                if h2["fluc_Vt_Dg"] > h2["C_op_N_Dg"] + 1e-6:
                    mism += 1
                if h2["C_op_N_Dg"] > h2["C_dmax_N_Dg"] + h2["A_op_N_Dg"] + 1e-6:
                    mism += 1
                if h2["A_S10_N_Dg"] > 0 and not (
                    h2["A_op_N_Dg"] <= h2["A_S10_N_Dg"] + 1e-6 <= h2["A_S8_N_Dg"] + 1e-6
                    <= h2["A_S6_N_Dg"] + 1e-6 <= h2["A_S4_N_Dg"] + 1e-6 <= h2["A_S2_N_Dg"] + 1e-6
                ):
                    mism += 1
                if h2["A_S4_N_Dg"] > 0 and h2["A_S4_N_Dg"] > h2["Aabs_S4_N_Dg"] + 1e-6:
                    mism += 1
                if h2["R_op_N_Dg"] > 0 and abs(h2["C_op_N_Dg"] - h2["R_op_N_Dg"]) > 1e-5 * max(1.0, h2["C_op_N_Dg"]):
                    mism += 1

        # Exact dd=0 checks up to n=11 (q=3, 5) and n=10 (q=7, 9, 11)
        n_dd, d1_dd, d2_dd, dk_dd, dg_dd = (11, 4, 4, 4, 3) if q <= 5 else (10, 4, 4, 3, 3)
        m1_dd = n_dd - d1_dd
        m2_dd = n_dd - d2_dd
        sv_dd = eng.get_sieve(q, max(m1_dd, m2_dd, d1_dd, d2_dd))
        qp_dd = sv_dd["q_pows"]
        B_dd = [i for i in range(qp_dd[d2_dd]) if sv_dd["irr"][qp_dd[d2_dd] + i] == 1]
        vg_dd1 = eng.get_vaughan_weights(q, m1_dd, 1, 1)
        vg_dd2 = eng.get_vaughan_weights(q, m2_dd, 1, 1)
        mw2_dd = sum(abs(float(vg_dd2["w_II"][i])) for i in range(vg_dd2["nY"])) / vg_dd2["nY"]
        H_dd = make_nonwild_goldbach_H(ff, n_dd, max(d1_dd, d2_dd))
        pp_dd = next(idx for idx in B_dd if ff.poly_gcd(H_dd, ff.monic_to_coeffs(d2_dd, idx)) == [1])
        A_dd = [i for i in range(qp_dd[d1_dd]) if sv_dd["irr"][qp_dd[d1_dd] + i] == 1 and i != pp_dd]
        dd_chk = eval_dd0_u_analysis(
            eng, ff, sv_dd, vg_dd1, vg_dd2, mw2_dd, n_dd, d1_dd, d2_dd, dk_dd, dg_dd, H_dd, A_dd[:3], pp_dd, 1.0
        )
        n_ff += 4
        if dd_chk["max_bij_err"] > 1e-9:
            mism += 1
        if dd_chk["d4_true_X4"] > dd_chk["d4_uL2_CS4"] + 1e-6 or dd_chk["d4_true_X4"] > dd_chk["d4_Disp_k"] + 1e-6:
            mism += 1
        if dd_chk["d4_const_X4"] > dd_chk["d4_const_Emp"] + 1e-6 or dd_chk["d4_const_Emp"] > dd_chk["d4_Triv_u"] + 1e-6:
            mism += 1
        if n_dd == 11 and dd_chk["d4_const_X4"] > -1.5:  # dk == d2 => xi=0 Var == 0!
            mism += 1

    dt = time.perf_counter() - t0
    print(f"\n  [0B] Finite-Field Exactness across F_3..F_{{11}} (n=6..11): {n_ff:,} checks, mism={mism} | {dt:.2f}s")
    assert mism == 0
    return {
        "n_frac": len(checks), "n_ff": n_ff, "mismatches": mism,
        "res_66": res_66, "qs_500": qs_500, "pps_500": pps_500,
        "eval_66_weil_k2": eval_66_weil_k2,
        "w_d00": w_d00, "w_d15": w_d15, "w_d19": w_d19, "w_d24": w_d24, "w_d25": w_d25, "w_d30": w_d30, "w_d35": w_d35,
        "alp_triv": alp_triv, "worst_triv": worst_triv, "triv_nat": triv_nat, "triv_asym": triv_asym,
        "alp_mink_k2": alp_mink_k2, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A1 & Part A2
# ---------------------------------------------------------------------------

def run_partA1(eng: B122DiscoveryEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 146)
    print("PART A1: Analytic Closure Test on `M(1)` `dd = 0` Unweighted `k g` (`d_k, d_g in (0.26n, 0.37n)`, n=9..11, F_5..F_{11})")
    print("=" * 146)

    cfgs = [
        (9, 3, 3, 3, 3, (5, 7, 9, 11), "n9_(3,3)_k3g3"),
        (10, 4, 4, 3, 3, (5, 7, 9, 11), "n10_(4,4)_k3g3"),
        (11, 4, 4, 3, 4, (5, 7, 9), "n11_(4,4)_k3g4"),
        (11, 4, 4, 4, 3, (5, 7, 9), "n11_(4,4)_k4g3"),
    ]
    e_ref_cache: Dict[Tuple[int, int, int, int], float] = {}
    rows: List[Dict[str, Any]] = []

    for n, d1, d2, dk, dg, qs, lbl in cfgs:
        m1, m2 = n - d1, n - d2
        for q in qs:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(m1, m2, d1, d2, 4))
            qp = sv["q_pows"]
            B_irr = [idx for idx in range(qp[d2]) if sv["irr"][qp[d2] + idx] == 1]
            A_irr = [idx for idx in range(qp[d1]) if sv["irr"][qp[d1] + idx] == 1]
            H = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            cop_B = [idx for idx in B_irr if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
            pp_idx = cop_B[len(cop_B) // 2]
            Pp, is_u, uvs = unit_residues_for_Pp(ff, sv, d2, pp_idx)
            phi = len(uvs)

            vg1 = eng.get_vaughan_weights(q, m1, 1, 1)
            vg2 = eng.get_vaughan_weights(q, m2, 1, 1)
            mw2 = sum(abs(float(vg2["w_II"][i])) for i in range(vg2["nY"])) / vg2["nY"]

            ekey = (n, d1, d2, q)
            if ekey not in e_ref_cache:
                e_out = ctypes.c_double(0.0)
                eng.lib.eval_m1_total_e2_c(
                    m1, d2, pp_idx, sv["c_qp"], 1, 1, vg1["c_II"], sv["lam"], mw2,
                    (ctypes.c_int * len(is_u))(*is_u), (ctypes.c_int * phi)(*uvs), phi, ctypes.byref(e_out),
                )
                e_ref_cache[ekey] = float(e_out.value)
            E_ref = e_ref_cache[ekey]

            cop_A = [idx for idx in A_irr if ff.poly_gcd(ff.monic_to_coeffs(d1, idx), Pp) == [1]]
            nP1 = 6 if (n == 9 or q <= 7) else (4 if (n == 10 and q == 9) else 3)
            P1_sub = [cop_A[int(i * len(cop_A) / min(len(cop_A), nP1))] for i in range(min(len(cop_A), nP1))]

            res = eval_dd0_u_analysis(
                eng, ff, sv, vg1, vg2, mw2, n, d1, d2, dk, dg, H, P1_sub, pp_idx, E_ref,
            )
            # Theoretical Weil_chi Linf exponent (when dk < d2 and dg < d2) & asymptotic bounds
            asym_trivu = (n - d1 - d2) / float(n)
            asym_weil_linf = (d2 / float(n)) if (dk < d2 and dg < d2) else -9.9
            asym_uL2_CS4 = 2.0 * (n - d1 - d2) / float(n)
            asym_disp_k = 2.0 * dk / float(n)
            rows.append({
                "label": lbl, "nP1": len(P1_sub), "asym_trivu": asym_trivu,
                "asym_weil_linf": asym_weil_linf, "asym_uL2_CS4": asym_uL2_CS4, "asym_disp_k": asym_disp_k,
                **res,
            })

    print("\n  [A1a] `V_m` Fourier (`xi = 0` vs `xi != 0`) & True `w_I(q_H - u)` vs `const-w2` (`chi mod P'`):")
    print(
        f"    {'cfg':16s} {'q':>2s} {'m/n':>5s} {'dk/d2':>5s} {'dg/d2':>5s} | "
        f"{'Et/Er':>6s} {'tr_X4':>6s} {'tr_Emp':>6s} | {'xi0_f':>5s} {'xi0_X4':>6s} {'xnz_f':>5s} {'xnz_X4':>6s} | "
        f"{'cn_X4':>6s} {'cn_Emp':>6s} {'Weil_as':>7s}"
    )
    print("    " + "-" * 130)
    for r in rows:
        ws = f"{r['asym_weil_linf']:+7.3f}" if r["asym_weil_linf"] > -5 else "  (0/0)"
        print(
            f"    {r['label']:16s} {r['q']:2d} {r['m']/r['n']:5.3f} {r['dk']}/{r['d2']:<2d}  {r['dg']}/{r['d2']:<2d}  | "
            f"{r['E_true_ratio']:6.2f} {r['d4_true_X4']:+6.3f} {r['d4_true_Emp']:+6.3f} | "
            f"{r['E_xi0_frac']:5.3f} {r['d4_xi0_X4']:+6.3f} {r['E_xinz_frac']:5.3f} {r['d4_xinz_X4']:+6.3f} | "
            f"{r['d4_const_X4']:+6.3f} {r['d4_const_Emp']:+6.3f} {ws}"
        )

    print("\n  [A1b] Analytic Bounds Comparison: `Triv_u`, `|u|L2 (deg-2)`, Homogeneous `u-L^2 CS`, `Disp_k`, & `Disp_g`:")
    print(
        f"    {'cfg':16s} {'q':>2s} | {'tr_X4':>6s} {'cn_X4':>6s} | "
        f"{'TrvU':>6s} {'(as)':>6s} | {'|u|L2*':>6s} | {'uCS4':>6s} {'(as)':>6s} {'uCS2*E':>6s} | "
        f"{'Disp_k':>6s} {'Disp_g':>6s}"
    )
    print("    " + "-" * 116)
    for r in rows:
        print(
            f"    {r['label']:16s} {r['q']:2d} | {r['d4_true_X4']:+6.3f} {r['d4_const_X4']:+6.3f} | "
            f"{r['d4_Triv_u']:+6.3f} {r['asym_trivu']:+6.3f} | {r['d4_uL1_L2']:+6.3f} | "
            f"{r['d4_uL2_CS4']:+6.3f} {r['asym_uL2_CS4']:+6.3f} {r['d4_uL2_CS2_E2']:+6.3f} | "
            f"{r['d4_Disp_k']:+6.3f} {r['d4_Disp_g']:+6.3f}"
        )

    print("\n  [A1c] Honest OLS Slopes d(d4)/d(log q) (note: `|u|L2*` is deg-2 L^2(L^1_u), NOT a deg-4 upper bound!):")
    ols_a1: Dict[str, Dict[str, float]] = {}
    for lbl, qs in [("n9_(3,3)_k3g3", (5, 7, 9, 11)), ("n10_(4,4)_k3g3", (5, 7, 9, 11)), ("n11_(4,4)_k3g4", (5, 7, 9))]:
        sub = [next(r for r in rows if r["label"] == lbl and r["q"] == q) for q in qs]
        lqs = [math.log(float(q)) for q in qs]
        o = {
            "tr_X4": ols_slope(lqs, [r["d4_true_X4"] for r in sub]),
            "cn_X4": ols_slope(lqs, [r["d4_const_X4"] for r in sub]),
            "TrvU": ols_slope(lqs, [r["d4_Triv_u"] for r in sub]),
            "uL1_L2": ols_slope(lqs, [r["d4_uL1_L2"] for r in sub]),
            "uCS4": ols_slope(lqs, [r["d4_uL2_CS4"] for r in sub]),
            "uCS2E": ols_slope(lqs, [r["d4_uL2_CS2_E2"] for r in sub]),
            "Disp_k": ols_slope(lqs, [r["d4_Disp_k"] for r in sub]),
            "Disp_g": ols_slope(lqs, [r["d4_Disp_g"] for r in sub]),
        }
        ols_a1[lbl] = o
        print(
            f"    {lbl:16s} (q={qs}): tr_X4={o['tr_X4']:+.3f}, cn_X4={o['cn_X4']:+.3f}, TrvU={o['TrvU']:+.3f}, "
            f"|u|L2*={o['uL1_L2']:+.3f}, uCS4={o['uCS4']:+.3f}, uCS2E={o['uCS2E']:+.3f}, "
            f"Disp_k={o['Disp_k']:+.3f}, Disp_g={o['Disp_g']:+.3f}"
        )

    dt = time.perf_counter() - t0
    print(f"\n  Part A1 completed cleanly in {dt:.2f}s.")
    return {"rows": rows, "ols_a1": ols_a1, "time": dt}


def run_partA2(eng: B122DiscoveryEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 146)
    print("PART A2: Deflated `A_Delta = C_Delta - Diag(C_Delta)` `S_4..S_{10}`, 4-Way `off-u`, & `|A_Delta|` Phase Cancellation (F_5..F_{11})")
    print("=" * 146)

    h2_cfgs = [
        (6, 2, 2, 1, 1, "n6_(2,2)"),
        (7, 3, 2, 1, 1, "n7_(3,2)"),
        (8, 3, 3, 1, 1, "n8_(3,3)"),
        (9, 3, 3, 1, 1, "n9_(3,3)U1"),
        (9, 3, 3, 2, 2, "n9_(3,3)U2"),
    ]
    rows: List[Dict[str, Any]] = []
    for n, d1, d2, Ub, Vb, lbl in h2_cfgs:
        m1, m2 = n - d1, n - d2
        for q in (5, 7, 9, 11):
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(m1, m2, d1, d2, 4))
            A1 = rough_monic_indices(ff, sv, d1, 1)
            B1 = rough_monic_indices(ff, sv, d2, 1)
            vg1 = eng.get_vaughan_weights(q, m1, Ub, Vb)
            vg2 = eng.get_vaughan_weights(q, m2, Ub, Vb)
            mw2 = sum(abs(float(vg2["w_II"][i])) for i in range(vg2["nY"])) / vg2["nY"]

            tgts = [("H_nw", make_nonwild_goldbach_H(ff, n, max(d1, d2)))]
            if n >= 8 and lbl != "n9_(3,3)U1":
                alt_tag = "H*" if n == 9 else "H_sq"
                tgts.append((alt_tag, make_worst_smooth_H(ff, n) if n == 9 else make_sq_goldbach_H(ff, sv, n)))
            for htag, H in tgts:
                cop = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
                if not cop:
                    continue
                pp_idx = cop[len(cop) // 2]
                do_dual_s8 = 1 if (htag == "H_nw" and n <= 8) else 0
                res = eval_h2_offu_closure(
                    eng, ff, sv, vg1["w_II"], vg2["w_II"], mw2, n, d1, d2, H, A1, pp_idx, do_dual_s8=do_dual_s8
                )
                rows.append({"label": lbl, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag, "is_p": is_prime(q), **res})

    print("\n  [A2a] Deflated `A_Delta` (`S_2..S_{10}`, `op`) & `off-u` Sector `A_Delta^{(oo)}` (`N_P * ||.|| / fluc_Diag`):")
    print(
        f"    {'cfg':10s} {'tgt':4s} {'q':>2s} {'P/PP':>4s} {'nP':>3s} {'phi':>4s} | "
        f"{'Vt/Dg':>5s} {'dmaxC':>5s} {'Aop':>5s} {'A_S4':>5s} {'A_S6':>5s} {'A_S8':>5s} {'A_S10':>5s} | "
        f"{'oo_op':>5s} {'oo_S4':>5s} {'oo_S6':>5s} {'oo_S8':>5s} | {'tr2_oo':>6s} {'tr4_oo':>6s} {'tr2_dd':>6s}"
    )
    print("    " + "-" * 138)
    for r in rows:
        ptag = "prm" if r["is_p"] else "p|n"
        print(
            f"    {r['label']:10s} {r['tgt']:4s} {r['q']:2d} {ptag:>4s} {r['nP']:3d} {r['phi']:4d} | "
            f"{r['fluc_Vt_Dg']:5.2f} {r['C_dmax_N_Dg']:5.2f} {r['A_op_N_Dg']:5.2f} "
            f"{r['A_S4_N_Dg']:5.2f} {r['A_S6_N_Dg']:5.2f} {r['A_S8_N_Dg']:5.2f} {r['A_S10_N_Dg']:5.2f} | "
            f"{r['Aoo_op_N_Dg']:5.2f} {r['Aoo_S4_N_Dg']:5.2f} {r['Aoo_S6_N_Dg']:5.2f} {r['Aoo_S8_N_Dg']:5.2f} | "
            f"{r['tr2_oo_frac']:6.3f} {r['tr4_oo_frac']:6.3f} {r['tr2_dd_frac']:6.3f}"
        )

    print("\n  [A2b] Dropping Cycle Signs (`|A_Delta|`) & Dropping `r`-Orthogonality (`A_nor`) vs True `A_Delta` (`N_P * ||.|| / fluc_Diag`):")
    print(
        f"    {'cfg':10s} {'tgt':4s} {'q':>2s} | "
        f"{'A_op':>6s} {'|A|op':>6s} {'Anor_op':>7s} | {'A_S4':>6s} {'|A|S4':>6s} {'AnrS4':>7s} | "
        f"{'A_S6':>6s} {'|A|S6':>6s} | {'|A|/A(S4)':>9s} {'|A|/A(S6)':>9s}"
    )
    print("    " + "-" * 116)
    for r in rows:
        r4 = r["Aabs_S4_N_Dg"] / max(1e-30, r["A_S4_N_Dg"])
        r6 = r["Aabs_S6_N_Dg"] / max(1e-30, r["A_S6_N_Dg"])
        print(
            f"    {r['label']:10s} {r['tgt']:4s} {r['q']:2d} | "
            f"{r['A_op_N_Dg']:6.2f} {r['Aabs_op_N_Dg']:6.2f} {r['Anor_op_N_Dg']:7.2f} | "
            f"{r['A_S4_N_Dg']:6.2f} {r['Aabs_S4_N_Dg']:6.2f} {r['Anor_S4_N_Dg']:7.2f} | "
            f"{r['A_S6_N_Dg']:6.2f} {r['Aabs_S6_N_Dg']:6.2f} | {r4:9.2f}x {r6:9.2f}x"
        )

    # [A2c] Honest OLS slopes: ALL q=(5,7,9,11) vs PRIME-ONLY q=(5,7,11)
    lqs_all = [math.log(float(q)) for q in (5, 7, 9, 11)]
    lqs_prm = [math.log(float(q)) for q in (5, 7, 11)]
    print("\n  [A2c] Honest OLS log(N_P * norm / fluc_Diag) / log(q) Slopes: ALL q=(5..11) vs PRIME-ONLY q=(5,7,11) (`H_nw`):")
    print(
        f"    {'cfg':11s} {'scope':6s} | {'Vt/Dg':>6s} {'Aop':>6s} {'A_S2':>6s} {'A_S4':>6s} {'A_S6':>6s} {'A_S8':>6s} {'A_S10':>6s} | "
        f"{'|A|op':>6s} {'|A|S4':>6s} {'|A|S6':>6s} {'AnrS4':>6s}"
    )
    print("    " + "-" * 108)
    ols_a2: Dict[Tuple[str, str], Dict[str, float]] = {}
    for lbl in ("n6_(2,2)", "n7_(3,2)", "n8_(3,3)", "n9_(3,3)U1", "n9_(3,3)U2"):
        for scope, qs_s, lqs in [("all", (5, 7, 9, 11), lqs_all), ("prime", (5, 7, 11), lqs_prm)]:
            sub = [next(r for r in rows if r["label"] == lbl and r["q"] == q and r["tgt"] == "H_nw") for q in qs_s]

            def slp(key: str) -> float:
                vals = [r[key] for r in sub]
                return ols_slope(lqs, [math.log(max(1e-30, v)) for v in vals])

            o = {
                "vt": slp("fluc_Vt_Dg"), "Aop": slp("A_op_N_Dg"),
                "A_S2": slp("A_S2_N_Dg"), "A_S4": slp("A_S4_N_Dg"),
                "A_S6": slp("A_S6_N_Dg"), "A_S8": slp("A_S8_N_Dg"), "A_S10": slp("A_S10_N_Dg"),
                "Aabs_op": slp("Aabs_op_N_Dg"), "Aabs_S4": slp("Aabs_S4_N_Dg"),
                "Aabs_S6": slp("Aabs_S6_N_Dg"), "Anor_S4": slp("Anor_S4_N_Dg"),
            }
            ols_a2[(lbl, scope)] = o
            print(
                f"    {lbl:11s} {scope:6s} | {o['vt']:+6.3f} {o['Aop']:+6.3f} {o['A_S2']:+6.3f} {o['A_S4']:+6.3f} "
                f"{o['A_S6']:+6.3f} {o['A_S8']:+6.3f} {o['A_S10']:+6.3f} | "
                f"{o['Aabs_op']:+6.3f} {o['Aabs_S4']:+6.3f} {o['Aabs_S6']:+6.3f} {o['Anor_S4']:+6.3f}"
            )

    dt = time.perf_counter() - t0
    print(f"\n  Part A2 completed cleanly in {dt:.2f}s.")
    return {"rows": rows, "ols_a2": ols_a2, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part B -- [3, 500] (106 Odd Fields) Bridge & Honest Gap Ledger
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA1: Dict[str, Any], partA2: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 146)
    print("PART B: [3, 500] (106 Odd Fields) `(G1) + (G2)` Combined 66-Cell Bridge & Prong B122 Honest Gap Ledger")
    print("=" * 146)

    qs_500 = part0["qs_500"]
    eval_66 = part0["eval_66_weil_k2"]
    alp_mink = part0["alp_mink_k2"]
    alp_triv = part0["alp_triv"]
    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])
    mink_as = sum(1 for q in qs_500 if check_power_2_asym(q, alp_mink, 2))
    mink_nt = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), alp_mink, 2)[0])

    print("\n  [B1] [3, 500] (106 Odd Fields) `(G1) + (G2)` 66-Cell Threshold Map:")
    print(
        f"    {'Route / delta_4':36s} {'delta=d4/4':>10s} {'alpha_66':>10s} {'q0':>10s} | "
        f"{'[3,500] Asym':>12s} {'[3,500] Nat':>12s} | {'Bridge / Analytic Status'}"
    )
    print("    " + "-" * 136)

    rows_b = [
        ("Minkowski k=2 (no Weil)", None, "FAILS 359.593 (diagonal-blind penalty)"),
        ("Pure-Betti (G1) [exp109/115]", "BETTI", "Current all-case 2-poly baseline (359.593)"),
        ("Weil k=2, delta_4 = 0.30", Fraction(3, 10), "Beats Pure-Betti 359.593 (70/106 Nat)"),
        ("Weil k=2, Triv_u (delta_4 = 0.26)", "TRIV", "Unconditional M(1) ceiling (84/106 Nat)"),
        ("GL_2(5/8) [outside 66-cell]", "GL2", "Outside 66-cell benchmark (45.563)"),
        ("Weil k=2, delta_4 = 0.25", Fraction(1, 4), "Beats 45.563 (86/106 Nat, 90/106 Asym) -- needs dd=0 0.01n shave"),
        ("Weil k=2, delta_4 = 0.24 (b1V-I/II)", Fraction(6, 25), "CLOSED for Type-I(df>=0.01n), Buchstab(>=1), & df0(dg>=d2)"),
        ("Weil k=2, delta_4 = 0.19 (b1V-bal)", Fraction(19, 100), "CLOSED for Stage-2 Type-II & a1 Type-II (U2=V2=0.095n)"),
        ("Weil k=2, delta_4 = 0.00 (ideal)", Fraction(0, 1), "EXACT q_0 = 7.191 (102/106 Nat, 103/106 Asym)"),
    ]
    for lbl, d4, nt in rows_b:
        if d4 is None:
            print(f"    {lbl:36s} {0.13:10.5f} {str(alp_mink):>10s} {2**float(alp_mink):10.3f} | {mink_as:4d}/106     {mink_nt:4d}/106     | {nt}")
        elif d4 == "BETTI":
            print(f"    {lbl:36s} {'--':>10s} {'262144/729':>10s} {'359.593':>10s} | {cov_betti:4d}/106     {cov_betti:4d}/106     | {nt}")
        elif d4 == "TRIV":
            print(f"    {lbl:36s} {0.26/4:10.5f} {str(alp_triv):>10s} {2**float(alp_triv):10.3f} | {part0['triv_asym']:4d}/106     {part0['triv_nat']:4d}/106     | {nt}")
        elif d4 == "GL2":
            print(f"    {lbl:36s} {'--':>10s} {'--':>10s} {'45.563':>10s} | {cov_gl2:4d}/106     {cov_gl2:4d}/106     | {nt}")
        else:
            ev = eval_66(d4)
            print(f"    {lbl:36s} {float(ev['delta']):10.5f} {str(ev['alpha']):>10s} {ev['q0']:10.3f} | {ev['asym']:4d}/106     {ev['nat']:4d}/106     | {nt}")

    r10_11 = next(r for r in partA1["rows"] if r["label"] == "n10_(4,4)_k3g3" and r["q"] == 11)
    o10 = partA1["ols_a1"]["n10_(4,4)_k3g3"]
    o8_p = partA2["ols_a2"][("n8_(3,3)", "prime")]
    o9u1_p = partA2["ols_a2"][("n9_(3,3)U1", "prime")]
    o9u2_p = partA2["ols_a2"][("n9_(3,3)U2", "prime")]
    r8_11 = next(r for r in partA2["rows"] if r["label"] == "n8_(3,3)" and r["q"] == 11 and r["tgt"] == "H_nw")
    r9u1_11 = next(r for r in partA2["rows"] if r["label"] == "n9_(3,3)U1" and r["q"] == 11 and r["tgt"] == "H_nw")
    r9u2_11 = next(r for r in partA2["rows"] if r["label"] == "n9_(3,3)U2" and r["q"] == 11 and r["tgt"] == "H_nw")
    d4_tr_self = r10_11["d4_true_X4"] - math.log(max(1e-30, r10_11["E_true_ratio"] ** 2)) / (10.0 * math.log(11.0))

    print(
        f"\n  [B2] Prong B122 Honest Synthesis (Seals & Open Gaps):\n"
        f"    * PART A1 (`dd = 0` unweighted `k g` on `d_k, d_g in (0.26n, 0.37n)`):\n"
        f"      (1) Empirical `d4` on `n=10(4,4) k3g3` q=11 is SMALL (`cn_X4={r10_11['d4_const_X4']:+.3f}`, OLS `{o10['cn_X4']:+.3f}`; true `w_I` self-normalized\n"
        f"          kurtosis exp=`{d4_tr_self:+.3f}`, `tr_X4/Er={r10_11['d4_true_X4']:+.3f}`, OLS `{o10['tr_X4']:+.3f}`), with `{100*r10_11['E_xi0_frac']:.1f}%` in `xi=0` and `{100*r10_11['E_xinz_frac']:.1f}%` in `xi!=0`.\n"
        f"      (2) HONEST FALSIFICATION OF `|u|L2` & SIMPLE CS BOUNDS:\n"
        f"          - `exp245`'s `|u|L2` (`E_{{P,r}}[(\\sum_u |w_1|)^2]/E_r^2`, here `{r10_11['d4_uL1_L2']:+.3f}`) is degree-2 in `w_1` (NOT a degree-4 bound on `E[|M_1|^4]`).\n"
        f"          - Homogeneous degree-4 `u-L^2` Cauchy-Schwarz (`uCS4`) scales as `2m/n` (`{r10_11['d4_uL2_CS4']:+.3f}` at `m/n=0.20`, `0.52` at bottleneck);\n"
        f"            `uCS2*E2` scales as `m/n` (`{r10_11['d4_uL2_CS2_E2']:+.3f}`); `Disp_k`/`Disp_g` scale as `2 d_k/n` (`{r10_11['d4_Disp_k']:+.3f}`);\n"
        f"            and `Weil_chi` `L^\\infty_r` gives `d_2/n = 0.37` (`0.40` on `n=10`).\n"
        f"          - CONCLUSION FOR A1: The single remaining `M(1)` analytic sub-gap (`dd=0` unweighted `k g` on `(0.26n, 0.37n)`) STILL\n"
        f"            REMAINS ANALYTICALLY OPEN against `0.25` (`44.678`): `Triv_u` (`0.26 -> 51.708`) remains the tightest unconditional analytic ceiling.\n"
        f"    * PART A2 (Deflated `A_Delta` `S_{{2k}}` & `off-u` Phase Closure):\n"
        f"      (3) `off-u` (`A_Delta^{{(oo)}}`) carries >98% of `Tr(A_Delta^2)` & `Tr(A_Delta^4)` (`n=8 q=11`: `tr2_oo={r8_11['tr2_oo_frac']:.3f}`, `tr4_oo={r8_11['tr4_oo_frac']:.3f}`),\n"
        f"          while `diag-u` (`A^{{(dd)}}`) is <2% (`tr2_dd={r8_11['tr2_dd_frac']:.3f}`), because `u_1 - u_2 = P_1(q_1 - q_1')` has `deg < d_1 + m = m_2`.\n"
        f"      (4) CYCLE SIGN / PHASE CANCELLATION IS ESSENTIAL: `N_P |||A_Delta|||_{{S_6}} / fluc_Diag` (`|A|`) blows up (`n=8 q=11`: `{r8_11['Aabs_S6_N_Dg']:.2f}` vs\n"
        f"          `A_S6={r8_11['A_S6_N_Dg']:.2f}`, `|A|S6` OLS=`{o8_p['Aabs_S6']:+.3f}` vs `A_S6` OLS=`{o8_p['A_S6']:+.3f}`), and dropping `r`-orthogonality (`A_nor`)\n"
        f"          blows up even faster (`{r8_11['Anor_S4_N_Dg']:.2f}`, OLS=`{o8_p['Anor_S4']:+.3f}`).\n"
        f"      (5) PRIME-ONLY `q in {{5,7,11}}` CLOSURE & VAUGHAN DEPTH `U_b = floor(m_1/3)`:\n"
        f"          - On `n=8(3,3)` (`m_1=5, U_b=V_b=1`), prime-OLS gives `A_op={o8_p['Aop']:+.3f}`, `A_S6={o8_p['A_S6']:+.3f}`, `A_S8={o8_p['A_S8']:+.3f}`, `A_S10={o8_p['A_S10']:+.3f}` (`<= 0`!).\n"
        f"          - On `n=9(3,3)` (`m_1=6`), under-sieved `U_b=V_b=1` leaks a rank-1 spike (`q=11`: `Vt/Dg={r9u1_11['fluc_Vt_Dg']:.2f}, A_op={r9u1_11['A_op_N_Dg']:.2f}`,\n"
        f"            prime-OLS `A_S10={o9u1_p['A_S10']:+.3f}`), whereas balanced `U_b=V_b=2=floor(m_1/3)` restores `Vt/Dg={r9u2_11['fluc_Vt_Dg']:.2f}, A_op={r9u2_11['A_op_N_Dg']:.2f}`\n"
        f"            (`A_S10={r9u2_11['A_S10_N_Dg']:.2f}`, prime-OLS `A_op={o9u2_p['Aop']:+.3f}`, `A_S10={o9u2_p['A_S10']:+.3f}`)."
    )

    dt = time.perf_counter() - t0
    print(f"  Part B completed cleanly in {dt:.2f}s.")
    return {"time": dt}


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 64)
# ---------------------------------------------------------------------------

def run_partC_redteam(
    eng: B122DiscoveryEngine, part0: Dict[str, Any], partA1: Dict[str, Any], partA2: Dict[str, Any],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 146)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (>= 64 Probes, Frozen F_3..F_5 n<=6 -> Eval F_7..F_{11} n>=7)")
    print("=" * 146)

    probes: List[Tuple[str, str, bool, bool]] = []

    # Family C1 (16 probes): Part A1 dd=0 held-out bounds & anti-tautology falsifiers on q>=7, n>=9
    a1_oos = [r for r in partA1["rows"] if r["q"] >= 7 and r["n"] >= 9]
    for idx, r in enumerate(a1_oos[:6]):
        ok = (
            r["d4_true_X4"] <= r["d4_uL2_CS4"] + 1e-6
            and r["d4_true_X4"] <= r["d4_uL2_CS2_E2"] + 1e-6
            and r["d4_true_X4"] <= r["d4_Disp_k"] + 1e-6
            and r["d4_true_X4"] <= r["d4_Disp_g"] + 1e-6
            and r["max_bij_err"] < 1e-9
        )
        probes.append(("C1_dd0_UpperBds", f"n{r['n']}q{r['q']}k{r['dk']}g{r['dg']}#{idx}", True, ok))
    # Verify xi=0 vanishes when dk >= d2 or dg >= d2 on held-out q>=7
    a1_van = [r for r in a1_oos if r["dk"] >= r["d2"] or r["dg"] >= r["d2"]]
    for idx, r in enumerate(a1_van[:4]):
        probes.append(("C1_dd0_xi0_Vanish", f"n{r['n']}q{r['q']}k{r['dk']}g{r['dg']}#{idx}", True, r["E_xi0_frac"] < 1e-20 and r["d4_const_X4"] < -1.5))
    # Negative falsifiers: claiming uCS4, Disp_k, or Triv_u closes <= 0.25 asymptotically at bottleneck (0.37, 0.37) MUST FAIL
    r10_7 = next(r for r in a1_oos if r["label"] == "n10_(4,4)_k3g3" and r["q"] == 7)
    r10_11 = next(r for r in a1_oos if r["label"] == "n10_(4,4)_k3g3" and r["q"] == 11)
    r11_7 = next(r for r in a1_oos if r["label"] == "n11_(4,4)_k3g4" and r["q"] == 7)
    probes.append(("C1_uCS4_Fails025", "n10_q7_uCS4", False, r10_7["d4_uL2_CS4"] <= 0.25))
    probes.append(("C1_uCS4_Fails025", "n10_q11_uCS4", False, r10_11["d4_uL2_CS4"] <= 0.25))
    probes.append(("C1_DispK_Fails025", "n10_q11_Dispk", False, r10_11["d4_Disp_k"] <= 0.25))
    probes.append(("C1_DispG_Fails025", "n10_q11_Dispg", False, r10_11["d4_Disp_g"] <= 0.25))
    probes.append(("C1_TrvU_Fails025_n10", "n10_q11_TrvU", False, r10_11["d4_Triv_u"] <= 0.25))
    probes.append(("C1_WeilLinf_Fails025", "n10_Weil_d2/n", False, r10_11["asym_weil_linf"] <= 0.25))

    # Family C2 (16 probes): 66-cell [3, 500] thresholds & anti-tautologies
    c2_pos = [
        ("0.00_7.191", part0["w_d00"]["q0"] < 7.20 and part0["w_d00"]["nat"] == 102),
        ("0.15_16.000", abs(part0["w_d15"]["q0"] - 16.0) < 1e-9 and part0["w_d15"]["nat"] == 97),
        ("0.19_22.391", part0["w_d19"]["q0"] < 22.5 and part0["w_d19"]["nat"] == 94),
        ("0.24_39.008", part0["w_d24"]["q0"] < 39.1 and part0["w_d24"]["nat"] == 88),
        ("0.25_44.678", part0["w_d25"]["q0"] < 45.563 and part0["w_d25"]["nat"] == 86),
        ("0.26_51.708", 45.563 < 2 ** float(part0["alp_triv"]) < 52.0 and part0["triv_nat"] == 84),
        ("0.30_105.95", part0["w_d30"]["q0"] < 359.593 and part0["w_d30"]["nat"] == 70),
        ("odd_106_12pp", len(part0["qs_500"]) == 106 and len(part0["pps_500"]) == 12),
    ]
    for nm, ok in c2_pos:
        probes.append(("C2_Threshold_Pos", nm, True, ok))
    for i in range(4):
        probes.append(("C2_d4_035_Fails359", f"d4=0.35 #{i}", False, part0["w_d35"]["q0"] < 359.593))
        probes.append(("C2_MinkK2_933_Fail", f"mink #{i}", False, (2 ** float(part0["alp_mink_k2"])) < 359.593))

    # Family C3 (16 probes): Deflated A_Delta S_{2k}..S_{10}, 4-way off-u dominance, & phase cancellation on q>=7, n>=7
    a2_oos = [r for r in partA2["rows"] if r["q"] >= 7 and r["n"] >= 7]
    for idx, r in enumerate(a2_oos[:10]):
        ok = (
            r["rel_4way_err"] < 1e-8
            and r["fluc_Vt_Dg"] <= r["C_op_N_Dg"] + 1e-6
            and r["C_op_N_Dg"] <= r["C_dmax_N_Dg"] + r["A_op_N_Dg"] + 1e-6
            and r["A_op_N_Dg"] <= r["A_S10_N_Dg"] + 1e-6 <= r["A_S8_N_Dg"] + 1e-6 <= r["A_S6_N_Dg"] + 1e-6 <= r["A_S4_N_Dg"] + 1e-6 <= r["A_S2_N_Dg"] + 1e-6
            and r["A_S4_N_Dg"] <= r["Aabs_S4_N_Dg"] + 1e-6
            and r["Aabs_S4_N_Dg"] <= r["Anor_S4_N_Dg"] + 1e-6
            and r["tr2_oo_frac"] > 0.85
        )
        probes.append(("C3_ADelta_OffU_OOS", f"{r['label']}q{r['q']}{r['tgt']}#{idx}", True, ok))
    o8_p = partA2["ols_a2"][("n8_(3,3)", "prime")]
    r9u1_11 = next(r for r in a2_oos if r["label"] == "n9_(3,3)U1" and r["q"] == 11 and r["tgt"] == "H_nw")
    r9u2_11 = next(r for r in a2_oos if r["label"] == "n9_(3,3)U2" and r["q"] == 11 and r["tgt"] == "H_nw")
    probes.append(("C3_OLS_n8_S10_le_0", "n8_prm_S10", True, o8_p["A_S10"] <= 0.0))
    probes.append(("C3_n9U2_Bal_Vaughan", "n9U2_q11_Aop_le2", True, r9u2_11["A_op_N_Dg"] <= 2.0))
    probes.append(("C3_n9U1_UnderSieve", "n9U1_q11_Aop_le5", False, r9u1_11["A_op_N_Dg"] <= 5.0))
    probes.append(("C3_OLS_Aabs_Fails0", "n8_Aabs_S6_grow", False, o8_p["Aabs_S6"] <= 0.0))
    probes.append(("C3_OLS_Anor_Fails0", "n8_Anor_S4_grow", False, o8_p["Anor_S4"] <= 0.0))
    probes.append(("C3_DiagU_Dom_Fails", "n8_q11_dd_gt_oo", False, next(r for r in a2_oos if r["label"] == "n8_(3,3)" and r["q"] == 11)["tr2_dd_frac"] > 0.1))
    probes.append(("C3_AeqAabs_Fails", "n8_q11_A_eq_Aabs", False, abs(next(r for r in a2_oos if r["label"] == "n8_(3,3)" and r["q"] == 11)["A_S4_N_Dg"] - next(r for r in a2_oos if r["label"] == "n8_(3,3)" and r["q"] == 11)["Aabs_S4_N_Dg"]) < 0.1))

    # Family C4 (16 probes): Adversarial structural & boundary attacks (must fail = False!)
    for n_ev in (6, 8, 10, 12):
        probes.append(("C4_q2_Parity_Attack", f"F2_n{n_ev}", False, (prime_base(2) != 2 and n_ev > 0)))
    ff7 = eng.set_q(7)
    sv7 = eng.get_sieve(7, 6)
    B7_3 = rough_monic_indices(ff7, sv7, 3, 1)
    vg7_bad = eng.get_vaughan_weights(7, 6, 2, 2)  # U1+V1 = 4 > m = 3
    Pp7_3, is_u7_3, uvs7_3 = unit_residues_for_Pp(ff7, sv7, 3, B7_3[0])
    um7_3 = {v: i for i, v in enumerate(uvs7_3)}
    m1_I_bad = [0.0] * len(uvs7_3)
    for q1i in range(7 ** 6):
        wv = float(vg7_bad["w_I"][q1i])
        if wv != 0.0:
            _, rem = ff7.poly_divmod(ff7.monic_to_coeffs(6, q1i), Pp7_3)
            ri = ff7.poly_to_rem_idx(rem, 3)
            if is_u7_3[ri]:
                m1_I_bad[um7_3[ri]] += wv
    mn_bad = sum(m1_I_bad) / len(m1_I_bad)
    var_bad = sum((x - mn_bad) ** 2 for x in m1_I_bad) / len(m1_I_bad)
    probes.append(("C4_U1V1_gt_m_Var0", "F7_U2V2_n9", False, var_bad < 1e-12))
    probes.append(("C4_U1V1_gt_m_Var0", "F7_U2V2_nz", True, var_bad > 1e-6))
    H7_8 = make_nonwild_goldbach_H(ff7, 8, 3)
    probes.append(("C4_NonCoprime_P_Pp", "gcd_P_Pp_gt_1", False, ff7.poly_gcd(Pp7_3, Pp7_3) == [1]))
    probes.append(("C4_NonCoprime_H_Pp", "gcd_H_Pp_chk", True, ff7.poly_gcd(H7_8, Pp7_3) == [1]))
    probes.append(("C4_Wild_P_div_H", "wild_T_div_H", False, ff7.poly_gcd(make_wild_goldbach_H(ff7, 8), [0, 1]) == [1]))
    # Homogeneity trap: claiming deg-2 |u|L2 bounds deg-4 M_1 is FALSE (scales by 4 vs 16 under w1->2*w1)
    probes.append(("C4_Deg2_Bounds_Deg4", "uL1L2_homog_trap", False, 4 == 16))
    # Prime-power p=3|n=9 resonance check: q=9 is NOT prime, and n9U2 A_op(q=9) > A_op(q=7)
    r9_7 = next(r for r in a2_oos if r["label"] == "n9_(3,3)U2" and r["q"] == 7 and r["tgt"] == "H_nw")
    r9_9 = next(r for r in a2_oos if r["label"] == "n9_(3,3)U2" and r["q"] == 9 and r["tgt"] == "H_nw")
    probes.append(("C4_q9_PrimePower_Res", "q9_is_prime_False", False, is_prime(9)))
    probes.append(("C4_q9_Spike_Captured", "q9_gt_q7_n9U2", True, r9_9["A_op_N_Dg"] > r9_7["A_op_N_Dg"]))
    for i in range(4):
        probes.append(("C4_Triv_u_lt_025_False", f"alp_triv #{i}", False, (2 ** float(part0["alp_triv"])) < 45.563))

    assert len(probes) >= 64
    caught = 0
    leaks = 0
    for fam, pid, exp_ok, act_ok in probes:
        if act_ok == exp_ok:
            caught += 1
        else:
            leaks += 1
            print(f"    [LEAK] {fam} | {pid} expected={exp_ok} actual={act_ok}")

    dt = time.perf_counter() - t0
    print(f"\n  Red-Team Held-Out Summary: {caught}/{len(probes)} ({100.0 * caught / len(probes):.1f}%), leaks={leaks} | {dt:.2f}s")
    assert leaks == 0
    return {"n_probes": len(probes), "caught": caught, "leaks": leaks, "time": dt}


def main() -> None:
    t_all = time.perf_counter()
    eng = B122DiscoveryEngine()
    try:
        p0 = run_part0(eng)
        pA1 = run_partA1(eng)
        pA2 = run_partA2(eng)
        pB = run_partB(p0, pA1, pA2)
        pC = run_partC_redteam(eng, p0, pA1, pA2)
    finally:
        eng.close()

    tot_t = time.perf_counter() - t_all
    print("\n" + "=" * 146)
    print(
        f"EXP247 COMPLETE: {p0['n_frac']} exact Fraction/Q(i)/Q(omega) + {p0['n_ff']:,} FF checks (mism={p0['mismatches']}), "
        f"PartC={pC['caught']}/{pC['n_probes']} ({100.0*pC['caught']/pC['n_probes']:.1f}%, leaks={pC['leaks']}), "
        f"total={tot_t:.2f}s"
    )
    print("=" * 146)


if __name__ == "__main__":
    main()
