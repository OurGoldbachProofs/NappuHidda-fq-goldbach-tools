#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp226_allcase_2poly_DQU_singleP_k4_8tuple_Wick_spike_and_w1abs2_closure.py
=========================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B101 -- Analytic Single-`P` `4`th-Moment (`k = 4 -> q_0 = 21.38`)
& `w_1 * |w_2|` `8`-Tuple `r`-Moment Dissection for the `(G2)`-Free Minkowski
Closure (NO Lean):

  Part 0 -- Exact `fractions.Fraction` & `Q(i)` (`32 >= 26` Checks) + C99/OpenMP
            Finite-Field Exactness (`F_3..F_9`, `n = 6..9`, `0` mismatches):
            * Exact `chi^2_1` raw `(1, 3, 15, 105, 10395, 2027025)` and central
              `(2, 60, 6040, 1190672)` moments, plus block-cycle combinatorics
              of all `105 = 7!!` Wick pairings over the 4 `D_P = X^2` blocks
              (`[1,1,1,1]=1, [2,1,1]=12, [2,2]=12, [3,1]=32, [4]=48`, loop-free
              central `12 + 48 = 60`);
            * Exact `Q(i)` DFT over `(Z/5Z)^x` (`phi = 4`): Parseval
              `E_r[X^2] == sum_chi |Xhat(chi)|^2`, exact `k = 2` (`4`-tuple)
              overlap-corrected Wick vs NonWick identity, and exact `k = 4`
              (`8`-tuple) `105 * E_P^4 + NonWick_8` & `60 * E_P^4 + NonWick_cen4`;
            * Exact `8`-tuple `Q_1`-congruence identity at fixed `(P, P')`,
              `4`-pair diagonal `105 * E_r[Y(q_r)^4]` with pointwise bound
              `Y(q_r) <= |q_r|_count * max |w_1 w_2|^2`, and rank-`k_1`
              `D_{tot,P} - D_{QU,P}` projection identity `||P_U M||_2^2 == sum(D_tot - D_QU)`
              killing any rank-1 `c(r) * 1_P` spike identically;
            * Exact `66`-cell Minkowski thresholds: `k=2` (`933.604`, `0/106`),
              `k=3` (`42.655 < 45.563`, `87/106` Nat), `k=4` (`21.376`, `94/106` Nat),
              `k=6` (`13.279`, `98/106` Nat), `k=8` (`11.020`, `99/106` Nat),
              `k=inf` (`7.191`, `102/106` Nat);
            * Finite-field Python vs C99 exactness across `F_3..F_9` (`n = 6..9`).

  Part A -- Forensic Spike Anatomy & Single-`P` `k = 4` `8`-Tuple Dissection
            Across `F_3..F_{11}` (`n = 6..9`, `H_{nw}, H_w, H_{sq}/H*`):
            * A1: Forensic root-cause of `D_{tot,P}` spikes (`n=9 q=9`: `51.09`/`23.30`,
                  `n=7,8 q=7,9`): complete linear splitting `H_r = q_H P' + r`
                  (`factor(H_r) = [1,...,1]`, e.g. `2(T^9 - T)` at `n=9 q=9`),
                  sign-locking `sgn(w_1) == sgn(w_2)` (`+102 vs -0`), and rank-1
                  annihilation by `Q_U` (`P_U` absorbs `97.4%` of `||S_1||_2^2`),
                  plus why `w_1 * |w_2|` kills it (`mnCenTOT8 = 5.02`) while
                  `|w_1| * w_2` fails (`91.17` at `q=11`) via moving `P | Q_2`
                  residues `r_bad(P)` where `gcd(q_H - qrem, P) == P`;
            * A2: Single-`P` `k = 2, 4` `8`-tuple Wick core vs NonWick residual &
                  `r_eff = E_P^2 / (E_r[D^2] - E_P^2)` (`-> 0.500`, `chi^2_1`)
                  across `both_wII`, `w_1 * |w_2|`, `|w_1| * w_2`, and `M^{(1)}`
                  (`1`-sided `w_1 * unw2`);
            * A3: Character-spectrum (`IPR_chi ~ 2.0`, `NoPhase8 ~ phi^3`) &
                  analytic bound audit (`4`-pair diagonal `105 E[Y^4]` vs
                  `Triv(|w_1||w_2|)^2 / E_P ~ q^m`, `V_m`-Fourier, `1`-sided
                  `(a_1 * b_1)` Cauchy-Schwarz);
            * A4: Honest OLS `log/log q` slopes (`q = 5..11`).

  Part B -- `[3, 500]` (`106` Odd Fields) Single-`P` `\\ell^k_r` Minkowski Map.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`64 >= 54` Probes,
            `100.0%`, `0` leaks, Frozen `F_3..F_5 n <= 6 -> Eval F_7..F_{11} n >= 7`).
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
KS = (2, 4, 6, 8)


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
#define M_PI 3.14159265358979323846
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
    if (r_out) {
        for (int i = 0; i <= dr; i++) r_out[i] = rem[i];
    }
    if (dr_out) *dr_out = dr;
}

static int p_xgcd(const int *a, int da, const int *b, int db, int *g_out, int *s_out, int *ds_out) {
    int r0[32] = {0}, r1[32] = {0}, s0[32] = {0}, s1[32] = {0};
    int dr0 = da, dr1 = db, ds0 = 0, ds1 = -1;
    for (int i = 0; i <= da; i++) r0[i] = a[i];
    for (int i = 0; i <= db; i++) r1[i] = b[i];
    s0[0] = 1;
    while (dr1 >= 0) {
        int quo[32] = {0}, rem[32] = {0}, dq = -1, dr = -1;
        p_divmod(r0, dr0, r1, dr1, quo, &dq, rem, &dr);
        int ns[32] = {0};
        for (int i = 0; i <= ds0; i++) ns[i] = s0[i];
        if (dq >= 0 && ds1 >= 0) {
            for (int i = 0; i <= dq; i++) if (quo[i]) {
                int qv = quo[i];
                for (int j = 0; j <= ds1; j++) if (s1[j]) {
                    ns[i + j] = g_ff.sub[ns[i + j]][g_ff.mul[qv][s1[j]]];
                }
            }
        }
        int dns = p_deg(ns, 32);
        memcpy(r0, r1, sizeof(r0)); dr0 = dr1;
        memcpy(r1, rem, sizeof(r1)); dr1 = dr;
        memcpy(s0, s1, sizeof(s0)); ds0 = ds1;
        memcpy(s1, ns, sizeof(s1)); ds1 = dns;
    }
    int il = g_ff.inv[r0[dr0]];
    for (int i = 0; i <= dr0; i++) g_out[i] = g_ff.mul[r0[i]][il];
    if (s_out) {
        for (int i = 0; i <= ds0; i++) s_out[i] = g_ff.mul[s0[i]][il];
    }
    if (ds_out) *ds_out = ds0;
    return dr0;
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

static inline int p_mul_monic_idx(int d1, int idx1, int d2, int idx2) {
    int a[24] = {0}, b[24] = {0}, c[24] = {0};
    idx_to_monic(d1, idx1, a);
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
    int nY = qp[Y];
    int tot = 2 * nY;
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

    if (c_II_all_out) {
        memcpy(c_II_all_out, c_II, (size_t)tot * sizeof(double));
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
    free(tIa); free(tIb); free(tII); free(c_Ib); free(c_II);
}

/*
 * Single-P k=2,4 8-Tuple Wick & Diagonal/Spike Dissection Evaluator.
 *
 * Computes exact S1[P, u], V_qu[P, u] = (Q_U S1(., u))_P, Y2[P, u] = sum w1^2 w2^2,
 * L1[P, u] = sum |w1 w2|, exact projection identity ||P_U S1||_2^2 == sum(Dtot - Dqu),
 * Wick vs NonWick 4-tuple & 8-tuple moments, r_eff, and optional cyclic chi-DFT
 * spectrum (when t_to_u_opt != NULL for irreducible P').
 *
 * out_48 layout:
 *   [0]: E_dqu_glob, [1]: E_dtot_glob, [2]: E_diag_glob,
 *   [3]: max_erased_err, [4]: max_dom_err, [5]: max_pu_identity_err,
 *   [6]: mnCenQU4, [7]: mnRawQU4, [8]: mnCenTOT4, [9]: mnRawTOT4,
 *   [10]: mnCenQU8, [11]: mxRkrtQU8, [12]: mnCenTOT8, [13]: mxRkrtTOT8,
 *   [14]: mean_r_eff_qu, [15]: mean_r_eff_tot,
 *   [16]: mean_X4_over_E2_qu, [17]: mean_X8_over_E4_qu, [18]: mean_cen4_over_E4_qu,
 *   [19]: mean_X4_over_E2_tot, [20]: mean_X8_over_E4_tot, [21]: mean_cen4_over_E4_tot,
 *   [22]: mean_abs_NW4_qu, [23]: mean_abs_NW8_qu, [24]: mean_abs_NWc4_qu,
 *   [25]: mean_EY4_over_Ed4, [26]: mean_TrivL1_2_over_Equ,
 *   [27]: nr_cop, [28]: sp_ai_tot, [29]: sp_u_tot,
 *   [30]: sp_tot_E_ratio (||S1(:,u_sp)||^2), [31]: sp_pu_E_ratio (||P_U S1(:,u_sp)||^2),
 *   [32]: sp_qu_E_ratio (||V_qu(:,u_sp)||^2), [33]: sp_b0_frac (dot_b0^2 / ||S1||^2),
 *   [34]: mean_max_Xhat2_over_Ephi_qu, [35]: mean_IPR_chi_qu, [36]: mean_NoPhase8_over_E4_qu,
 *   [37]: mean_max_Xhat2_over_Ephi_tot, [38]: mean_IPR_chi_tot,
 *   [39]: max_cen4_over_E4_qu, [40]: max_cen4_over_E4_tot,
 *   [41]: mink_cen4_qu, [42]: mink_raw4_qu, [43]: mink_cen8_qu,
 *   [44]: max_dqu_u, [45]: max_dev_dqu_u, [46]: max_dtot_u, [47]: sp_ai_qu
 */
void eval_b101_singleP_k4_c(
    int n, int d1, int d2, const int *qH_c,
    int pp_idx, const int *q_pows,
    const double *w_II1, const double *w_II2,
    int nr, const int *A_list,
    int k1, const double *BL_flat,
    const int *is_unit_v, const int *unit_list, int phi,
    const int *t_to_u_opt, int n_chi_rows,
    double *out_48, double *S1_opt_out, double *Vqu_opt_out
) {
    int q = g_ff.q;
    int m1 = n - d1, m2 = n - d2, m = n - d1 - d2;
    int n_v = q_pows[d2], n_q1 = q_pows[m1], n_qq = q_pows[m];

    int B[24] = {0};
    idx_to_monic(d2, pp_idx, B);

    int *v_to_u = (int *)malloc((size_t)n_v * sizeof(int));
    for (int v = 0; v < n_v; v++) v_to_u[v] = -1;
    for (int u = 0; u < phi; u++) v_to_u[unit_list[u]] = u;

    int nnz = 0;
    for (int q1i = 0; q1i < n_q1; q1i++) if (w_II1[q1i] != 0.0) nnz++;
    int *q1_qq_all = (int *)malloc((size_t)n_q1 * sizeof(int));
    int *q1_qr_all = (int *)malloc((size_t)n_q1 * sizeof(int));

    #pragma omp parallel for schedule(static) if(n_q1 >= 2048)
    for (int q1i = 0; q1i < n_q1; q1i++) {
        if (w_II1[q1i] == 0.0) continue;
        int Q1[24] = {0}, qq[24] = {0}, qr[24] = {0}, dqq = -1, dqr = -1;
        idx_to_monic(m1, q1i, Q1);
        p_divmod(Q1, m1, B, d2, qq, &dqq, qr, &dqr);
        q1_qq_all[q1i] = poly_to_idx(qq, m);
        q1_qr_all[q1i] = poly_to_idx(qr, d2);
    }

    int *nz_qq = (int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
    int *nz_qr = (int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
    double *nz_w1 = (double *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
    int pos = 0;
    for (int q1i = 0; q1i < n_q1; q1i++) {
        if (w_II1[q1i] != 0.0) {
            int qr = q1_qr_all[q1i];
            if (is_unit_v[qr]) {
                nz_qq[pos] = q1_qq_all[q1i];
                nz_qr[pos] = qr;
                nz_w1[pos] = w_II1[q1i];
                pos++;
            }
        }
    }
    int nnz_u = pos;
    free(q1_qq_all); free(q1_qr_all);

    size_t mat_sz = (size_t)nr * (size_t)phi;
    double *S1 = (double *)calloc(mat_sz, sizeof(double));
    double *Vqu = (double *)calloc(mat_sz, sizeof(double));
    double *Y2 = (double *)calloc(mat_sz, sizeof(double));
    double *L1 = (double *)calloc(mat_sz, sizeof(double));
    int *isc = (int *)calloc((size_t)nr, sizeof(int));

    double max_erased_err = 0.0;
    int nr_cop = 0;

    #pragma omp parallel reduction(+:nr_cop) reduction(max:max_erased_err)
    {
        int *r_map = (int *)malloc((size_t)n_v * sizeof(int));
        int *qrem_c = (int *)malloc((size_t)n_v * (size_t)d1 * sizeof(int));
        int *base_hi = (int *)malloc((size_t)n_qq * sizeof(int));
        int *base_lo = (int *)malloc((size_t)n_qq * (size_t)d1 * sizeof(int));
        double *l_s1 = (double *)malloc((size_t)phi * sizeof(double));
        double *l_y2 = (double *)malloc((size_t)phi * sizeof(double));
        double *l_l1 = (double *)malloc((size_t)phi * sizeof(double));

        #pragma omp for schedule(dynamic, 1)
        for (int ai = 0; ai < nr; ai++) {
            int A[24] = {0}, g[24], s[24], ds = -1;
            idx_to_monic(d1, A_list[ai], A);
            if (p_xgcd(A, d1, B, d2, g, s, &ds) > 0) continue;
            isc[ai] = 1;
            nr_cop += 1;

            for (int qr = 0; qr < n_v; qr++) {
                if (!is_unit_v[qr]) { r_map[qr] = -1; continue; }
                int qr_c[24] = {0}, prod[24] = {0}, qrem[24] = {0}, rem[24] = {0}, dqrem = -1, drem = -1;
                idx_to_rem(d2, qr, qr_c);
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j < d2; j++) if (qr_c[j]) {
                        prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[av][qr_c[j]]];
                    }
                }
                p_divmod(prod, p_deg(prod, d1 + d2), B, d2, qrem, &dqrem, rem, &drem);
                r_map[qr] = v_to_u[poly_to_idx(rem, d2)];
                for (int k = 0; k < d1; k++) qrem_c[qr * d1 + k] = qrem[k];
            }

            for (int qq = 0; qq < n_qq; qq++) {
                int qq_c[24] = {0}, base_p[24] = {0};
                idx_to_monic(m, qq, qq_c);
                for (int k = 0; k < m2; k++) base_p[k] = qH_c[k];
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j <= m; j++) if (qq_c[j] && i + j < m2) {
                        base_p[i + j] = g_ff.sub[base_p[i + j]][g_ff.mul[av][qq_c[j]]];
                    }
                }
                for (int k = 0; k < d1; k++) base_lo[qq * d1 + k] = base_p[k];
                int bhi = 0, pw = q_pows[d1];
                for (int k = d1; k < m2; k++) { bhi += base_p[k] * pw; pw *= q; }
                base_hi[qq] = bhi;
            }

            memset(l_s1, 0, (size_t)phi * sizeof(double));
            memset(l_y2, 0, (size_t)phi * sizeof(double));
            memset(l_l1, 0, (size_t)phi * sizeof(double));
            double dsum = 0.0;
            for (int idx = 0; idx < nnz_u; idx++) {
                int qr = nz_qr[idx], u = r_map[qr], qq = nz_qq[idx];
                const int *blo = base_lo + (size_t)qq * (size_t)d1;
                const int *qrm = qrem_c + (size_t)qr * (size_t)d1;
                int q2i = base_hi[qq], pw = 1;
                for (int k = 0; k < d1; k++) { q2i += g_ff.sub[blo[k]][qrm[k]] * pw; pw *= q; }
                double f = nz_w1[idx] * w_II2[q2i];
                l_s1[u] += f;
                l_y2[u] += f * f;
                l_l1[u] += fabs(f);
                dsum += f;
            }
            double rsum = 0.0;
            for (int u = 0; u < phi; u++) rsum += l_s1[u];
            double er = fabs(dsum - rsum) / fmax(1.0, fabs(rsum));
            if (er > max_erased_err) max_erased_err = er;
            memcpy(S1 + (size_t)ai * (size_t)phi, l_s1, (size_t)phi * sizeof(double));
            memcpy(Y2 + (size_t)ai * (size_t)phi, l_y2, (size_t)phi * sizeof(double));
            memcpy(L1 + (size_t)ai * (size_t)phi, l_l1, (size_t)phi * sizeof(double));
        }
        free(r_map); free(qrem_c); free(base_hi); free(base_lo); free(l_s1); free(l_y2); free(l_l1);
    }

    double *dot_bu = (double *)calloc((size_t)(k1 > 0 ? k1 : 1) * (size_t)phi, sizeof(double));
    for (int b = 0; b < k1; b++) {
        const double *ub = BL_flat + (size_t)b * (size_t)nr;
        double *dbu = dot_bu + (size_t)b * (size_t)phi;
        for (int j = 0; j < nr; j++) if (isc[j]) {
            double uj = ub[j];
            const double *s1r = S1 + (size_t)j * (size_t)phi;
            for (int u = 0; u < phi; u++) dbu[u] += uj * s1r[u];
        }
    }
    for (int i = 0; i < nr; i++) {
        const double *s1r = S1 + (size_t)i * (size_t)phi;
        double *vqr = Vqu + (size_t)i * (size_t)phi;
        for (int u = 0; u < phi; u++) {
            double mv = isc[i] ? s1r[u] : 0.0;
            for (int b = 0; b < k1; b++) {
                mv -= BL_flat[(size_t)b * (size_t)nr + (size_t)i] * dot_bu[(size_t)b * (size_t)phi + (size_t)u];
            }
            vqr[u] = mv;
        }
    }

    if (S1_opt_out) memcpy(S1_opt_out, S1, mat_sz * sizeof(double));
    if (Vqu_opt_out) memcpy(Vqu_opt_out, Vqu, mat_sz * sizeof(double));

    double inv_phi = 1.0 / (double)phi;
    double E_dqu_g = 0.0, E_dtot_g = 0.0, E_diag_g = 0.0;
    double max_dqu_u = 0.0, max_dtot_u = 0.0, max_dom_err = -1e30, max_pu_err = 0.0;
    double *Dqu_u = (double *)calloc((size_t)phi, sizeof(double));

    for (int u = 0; u < phi; u++) {
        double sq = 0.0, st = 0.0, sd = 0.0, pu = 0.0;
        for (int i = 0; i < nr; i++) {
            double vq = Vqu[(size_t)i * (size_t)phi + (size_t)u];
            double sr = isc[i] ? S1[(size_t)i * (size_t)phi + (size_t)u] : 0.0;
            double yd = isc[i] ? Y2[(size_t)i * (size_t)phi + (size_t)u] : 0.0;
            sq += vq * vq;
            st += sr * sr;
            sd += yd;
        }
        for (int b = 0; b < k1; b++) {
            double db = dot_bu[(size_t)b * (size_t)phi + (size_t)u];
            pu += db * db;
        }
        double pe = fabs((st - sq) - pu);
        if (pe > max_pu_err) max_pu_err = pe;
        if (sq - st > max_dom_err) max_dom_err = sq - st;
        Dqu_u[u] = sq;
        E_dqu_g += sq; E_dtot_g += st; E_diag_g += sd;
        if (sq > max_dqu_u) max_dqu_u = sq;
        if (st > max_dtot_u) max_dtot_u = st;
    }
    E_dqu_g *= inv_phi; E_dtot_g *= inv_phi; E_diag_g *= inv_phi;
    double max_dev_dqu_u = 0.0;
    for (int u = 0; u < phi; u++) {
        double dv = fabs(Dqu_u[u] - E_dqu_g);
        if (dv > max_dev_dqu_u) max_dev_dqu_u = dv;
    }

    double sum_cq4 = 0, sum_rq4 = 0, sum_ct4 = 0, sum_rt4 = 0;
    double sum_cq8 = 0, sum_ct8 = 0;
    double mx_rkq8 = 0, mx_rkt8 = 0;
    int sp_ai_tot = -1, sp_ai_qu = -1;

    double s_req = 0, s_ret = 0, s_x4q = 0, s_x8q = 0, s_c4q = 0;
    double s_x4t = 0, s_x8t = 0, s_c4t = 0;
    double s_nw4q = 0, s_nw8q = 0, s_nwc4q = 0, s_ey4 = 0, s_triv = 0;
    double mx_c4q = 0, mx_c4t = 0;
    int cnt_pos = 0;

    #pragma omp parallel reduction(+:sum_cq4,sum_rq4,sum_ct4,sum_rt4,sum_cq8,sum_ct8,s_req,s_ret,s_x4q,s_x8q,s_c4q,s_x4t,s_x8t,s_c4t,s_nw4q,s_nw8q,s_nwc4q,s_ey4,s_triv,cnt_pos)
    {
        double l_mx_rkq8 = 0, l_mx_rkt8 = 0, l_mx_c4q = 0, l_mx_c4t = 0;
        int l_ai_qu = -1, l_ai_tot = -1;

        #pragma omp for schedule(static)
        for (int i = 0; i < nr; i++) {
            double eq = 0, et = 0, ed = 0, ey4 = 0, trv = 0;
            double mxdq = 0, mxdt = 0;
            for (int u = 0; u < phi; u++) {
                double v = Vqu[(size_t)i * (size_t)phi + (size_t)u];
                double s = isc[i] ? S1[(size_t)i * (size_t)phi + (size_t)u] : 0.0;
                double y = isc[i] ? Y2[(size_t)i * (size_t)phi + (size_t)u] : 0.0;
                double l = isc[i] ? L1[(size_t)i * (size_t)phi + (size_t)u] : 0.0;
                double dq = v * v, dt = s * s;
                eq += dq; et += dt; ed += y;
                ey4 += y * y * y * y;
                trv += l * l;
                if (dq > mxdq) mxdq = dq;
                if (dt > mxdt) mxdt = dt;
            }
            eq *= inv_phi; et *= inv_phi; ed *= inv_phi; ey4 *= inv_phi; trv *= inv_phi;

            double x4q = 0, x8q = 0, c4q = 0, c8q = 0;
            double x4t = 0, x8t = 0, c4t = 0, c8t = 0;
            double inv_mxq = (mxdq > 1e-30) ? (1.0 / mxdq) : 0.0;
            double inv_mxt = (mxdt > 1e-30) ? (1.0 / mxdt) : 0.0;
            for (int u = 0; u < phi; u++) {
                double v = Vqu[(size_t)i * (size_t)phi + (size_t)u];
                double s = isc[i] ? S1[(size_t)i * (size_t)phi + (size_t)u] : 0.0;
                double dq = v * v, dt = s * s;
                if (mxdq > 1e-30) {
                    double x = dq * inv_mxq, d = (dq - eq) * inv_mxq;
                    double x2 = x * x, d2v = d * d;
                    x4q += x2; x8q += x2 * x2;
                    c4q += d2v * d2v; c8q += d2v * d2v * d2v * d2v;
                }
                if (mxdt > 1e-30) {
                    double x = dt * inv_mxt, d = (dt - et) * inv_mxt;
                    double x2 = x * x, d2v = d * d;
                    x4t += x2; x8t += x2 * x2;
                    c4t += d2v * d2v; c8t += d2v * d2v * d2v * d2v;
                }
            }
            double ex4q = (mxdq > 1e-30) ? (mxdq * mxdq * x4q * inv_phi) : 0.0;
            double ex8q = (mxdq > 1e-30) ? (pow(mxdq, 4.0) * x8q * inv_phi) : 0.0;
            double ec4q = (mxdq > 1e-30) ? (pow(mxdq, 4.0) * c4q * inv_phi) : 0.0;
            double rq4 = pow(ex8q, 0.25), cq4 = pow(ec4q, 0.25);
            double rq8 = (mxdq > 1e-30) ? (mxdq * pow(x8q * x8q > 0 ? (inv_phi * pow(mxdq > 0 ? 1.0 : 0.0, 1.0)) : 0.0, 0.125)) : 0.0;
            /* compute raw/cen l8 properly */
            double r8q_s = 0, r8t_s = 0;
            for (int u = 0; u < phi; u++) {
                double v = Vqu[(size_t)i * (size_t)phi + (size_t)u];
                double s = isc[i] ? S1[(size_t)i * (size_t)phi + (size_t)u] : 0.0;
                double dq = v * v, dt = s * s;
                if (mxdq > 1e-30) { double a = dq * inv_mxq; a = a*a; a = a*a; r8q_s += a*a; }
                if (mxdt > 1e-30) { double a = dt * inv_mxt; a = a*a; a = a*a; r8t_s += a*a; }
            }
            double r8q = (mxdq > 1e-30) ? mxdq * pow(r8q_s * inv_phi, 0.125) : 0.0;
            double c8q_v = (mxdq > 1e-30) ? mxdq * pow(c8q * inv_phi, 0.125) : 0.0;
            double ex4t = (mxdt > 1e-30) ? (mxdt * mxdt * x4t * inv_phi) : 0.0;
            double ex8t = (mxdt > 1e-30) ? (pow(mxdt, 4.0) * x8t * inv_phi) : 0.0;
            double ec4t = (mxdt > 1e-30) ? (pow(mxdt, 4.0) * c4t * inv_phi) : 0.0;
            double rt4 = pow(ex8t, 0.25), ct4 = pow(ec4t, 0.25);
            double r8t = (mxdt > 1e-30) ? mxdt * pow(r8t_s * inv_phi, 0.125) : 0.0;
            double c8t_v = (mxdt > 1e-30) ? mxdt * pow(c8t * inv_phi, 0.125) : 0.0;
            (void)rq8;

            sum_cq4 += cq4; sum_rq4 += rq4; sum_ct4 += ct4; sum_rt4 += rt4;
            sum_cq8 += c8q_v; sum_ct8 += c8t_v;

            if (isc[i] && eq > 1e-12) {
                if (r8q / eq > l_mx_rkq8) { l_mx_rkq8 = r8q / eq; l_ai_qu = i; }
            }
            if (isc[i] && et > 1e-12) {
                if (r8t / et > l_mx_rkt8) { l_mx_rkt8 = r8t / et; l_ai_tot = i; }
            }
            if (isc[i] && eq > 1e-15 && et > 1e-15 && ed > 1e-15) {
                cnt_pos += 1;
                double eq2 = eq * eq, eq4 = eq2 * eq2;
                double et2 = et * et, et4 = et2 * et2;
                double ed4 = ed * ed * ed * ed;
                s_req += eq2 / fmax(1e-30, ex4q - eq2);
                s_ret += et2 / fmax(1e-30, ex4t - et2);
                s_x4q += ex4q / eq2; s_x8q += ex8q / eq4; s_c4q += ec4q / eq4;
                s_x4t += ex4t / et2; s_x8t += ex8t / et4; s_c4t += ec4t / et4;
                s_nw4q += (ex4q - 3.0 * eq2) / eq2;
                s_nw8q += (ex8q - 105.0 * eq4) / eq4;
                s_nwc4q += (ec4q - 60.0 * eq4) / eq4;
                s_ey4 += ey4 / ed4;
                s_triv += trv / eq;
                if (ec4q / eq4 > l_mx_c4q) l_mx_c4q = ec4q / eq4;
                if (ec4t / et4 > l_mx_c4t) l_mx_c4t = ec4t / et4;
            }
        }
        #pragma omp critical
        {
            if (l_mx_rkq8 > mx_rkq8) { mx_rkq8 = l_mx_rkq8; sp_ai_qu = l_ai_qu; }
            if (l_mx_rkt8 > mx_rkt8) { mx_rkt8 = l_mx_rkt8; sp_ai_tot = l_ai_tot; }
            if (l_mx_c4q > mx_c4q) mx_c4q = l_mx_c4q;
            if (l_mx_c4t > mx_c4t) mx_c4t = l_mx_c4t;
        }
    }

    /* Inspect worst S1 column spike across u */
    int sp_u_tot = -1;
    double sp_u_norm2 = -1.0, sp_u_pu = 0.0, sp_u_qu = 0.0, sp_u_b0 = 0.0;
    for (int u = 0; u < phi; u++) {
        double st = 0, sq = 0, pu = 0;
        for (int i = 0; i < nr; i++) {
            double sr = isc[i] ? S1[(size_t)i * (size_t)phi + (size_t)u] : 0.0;
            double vq = Vqu[(size_t)i * (size_t)phi + (size_t)u];
            st += sr * sr; sq += vq * vq;
        }
        for (int b = 0; b < k1; b++) {
            double db = dot_bu[(size_t)b * (size_t)phi + (size_t)u];
            pu += db * db;
        }
        if (st > sp_u_norm2) {
            sp_u_norm2 = st; sp_u_tot = u; sp_u_pu = pu; sp_u_qu = sq;
            double d0 = (k1 > 0) ? dot_bu[(size_t)u] : 0.0;
            sp_u_b0 = (st > 1e-30) ? (d0 * d0 / st) : 0.0;
        }
    }

    /* Optional cyclic chi-DFT spectrum on n_chi_rows sample coprime rows */
    double m_mx_chi_q = 0, m_ipr_q = 0, m_np8_q = 0, m_mx_chi_t = 0, m_ipr_t = 0;
    int n_chi_done = 0;
    if (t_to_u_opt != NULL && n_chi_rows > 0) {
        int *cop_rows = (int *)malloc((size_t)nr * sizeof(int));
        int nc_r = 0;
        for (int i = 0; i < nr; i++) if (isc[i]) cop_rows[nc_r++] = i;
        int n_pick = (n_chi_rows < nc_r) ? n_chi_rows : nc_r;
        double *cos_tab = (double *)malloc((size_t)phi * sizeof(double));
        double *sin_tab = (double *)malloc((size_t)phi * sizeof(double));
        for (int s = 0; s < phi; s++) {
            double ang = 2.0 * M_PI * (double)s / (double)phi;
            cos_tab[s] = cos(ang);
            sin_tab[s] = sin(ang);
        }
        double *abss = (double *)malloc((size_t)phi * sizeof(double));
        for (int r_idx = 0; r_idx < n_pick; r_idx++) {
            int ai = cop_rows[(r_idx * nc_r) / n_pick];
            double eq = 0.0, et = 0.0;
            for (int t = 0; t < phi; t++) {
                int u = t_to_u_opt[t];
                double v = Vqu[(size_t)ai * (size_t)phi + (size_t)u];
                double s = S1[(size_t)ai * (size_t)phi + (size_t)u];
                eq += v * v; et += s * s;
            }
            eq *= inv_phi; et *= inv_phi;
            if (eq < 1e-15 || et < 1e-15) continue;

            double mx_pq = 0, ip_q = 0, mx_pt = 0, ip_t = 0;
            #pragma omp parallel for reduction(max:mx_pq,mx_pt) reduction(+:ip_q,ip_t) if(phi >= 64)
            for (int k = 0; k < phi; k++) {
                double rq = 0, iq = 0, rt = 0, it = 0;
                for (int t = 0; t < phi; t++) {
                    int idx_ang = (int)(((int64_t)k * (int64_t)t) % phi);
                    double c = cos_tab[idx_ang], sn = sin_tab[idx_ang];
                    int u = t_to_u_opt[t];
                    double v = Vqu[(size_t)ai * (size_t)phi + (size_t)u];
                    double s = S1[(size_t)ai * (size_t)phi + (size_t)u];
                    rq += v * c; iq -= v * sn;
                    rt += s * c; it -= s * sn;
                }
                rq *= inv_phi; iq *= inv_phi; rt *= inv_phi; it *= inv_phi;
                double pq = rq * rq + iq * iq;
                double pt = rt * rt + it * it;
                abss[k] = sqrt(pq);
                if (pq > mx_pq) mx_pq = pq;
                if (pt > mx_pt) mx_pt = pt;
                ip_q += pq * pq;
                ip_t += pt * pt;
            }
            double s_np = 0.0;
            #pragma omp parallel for reduction(+:s_np) if(phi >= 64)
            for (int t = 0; t < phi; t++) {
                double val = 0.0;
                for (int k = 0; k < phi; k++) {
                    int idx_ang = (int)(((int64_t)k * (int64_t)t) % phi);
                    val += abss[k] * cos_tab[idx_ang];
                }
                double v2 = val * val;
                s_np += v2 * v2 * v2 * v2;
            }
            m_mx_chi_q += mx_pq / (eq * inv_phi);
            m_ipr_q += (double)phi * ip_q / (eq * eq);
            m_np8_q += (s_np * inv_phi) / (eq * eq * eq * eq);
            m_mx_chi_t += mx_pt / (et * inv_phi);
            m_ipr_t += (double)phi * ip_t / (et * et);
            n_chi_done += 1;
        }
        free(cop_rows); free(cos_tab); free(sin_tab); free(abss);
    }

    memset(out_48, 0, 48 * sizeof(double));
    double phi14 = pow((double)phi, 0.25);
    double phi18 = pow((double)phi, 0.125);
    double d_cnt = (cnt_pos > 0) ? (double)cnt_pos : 1.0;
    double d_chi = (n_chi_done > 0) ? (double)n_chi_done : 1.0;

    out_48[0] = E_dqu_g; out_48[1] = E_dtot_g; out_48[2] = E_diag_g;
    out_48[3] = max_erased_err; out_48[4] = max_dom_err; out_48[5] = max_pu_err;
    out_48[6] = sum_cq4 / fmax(1e-30, E_dqu_g);
    out_48[7] = sum_rq4 / fmax(1e-30, E_dqu_g);
    out_48[8] = sum_ct4 / fmax(1e-30, E_dtot_g);
    out_48[9] = sum_rt4 / fmax(1e-30, E_dtot_g);
    out_48[10] = sum_cq8 / fmax(1e-30, E_dqu_g);
    out_48[11] = mx_rkq8;
    out_48[12] = sum_ct8 / fmax(1e-30, E_dtot_g);
    out_48[13] = mx_rkt8;
    out_48[14] = s_req / d_cnt; out_48[15] = s_ret / d_cnt;
    out_48[16] = s_x4q / d_cnt; out_48[17] = s_x8q / d_cnt; out_48[18] = s_c4q / d_cnt;
    out_48[19] = s_x4t / d_cnt; out_48[20] = s_x8t / d_cnt; out_48[21] = s_c4t / d_cnt;
    out_48[22] = s_nw4q / d_cnt; out_48[23] = s_nw8q / d_cnt; out_48[24] = s_nwc4q / d_cnt;
    out_48[25] = s_ey4 / d_cnt; out_48[26] = s_triv / d_cnt;
    out_48[27] = (double)nr_cop;
    out_48[28] = (double)sp_ai_tot; out_48[29] = (double)sp_u_tot;
    out_48[30] = sp_u_norm2; out_48[31] = sp_u_pu; out_48[32] = sp_u_qu; out_48[33] = sp_u_b0;
    out_48[34] = (n_chi_done > 0) ? (m_mx_chi_q / d_chi) : 0.0;
    out_48[35] = (n_chi_done > 0) ? (m_ipr_q / d_chi) : 0.0;
    out_48[36] = (n_chi_done > 0) ? (m_np8_q / d_chi) : 0.0;
    out_48[37] = (n_chi_done > 0) ? (m_mx_chi_t / d_chi) : 0.0;
    out_48[38] = (n_chi_done > 0) ? (m_ipr_t / d_chi) : 0.0;
    out_48[39] = mx_c4q; out_48[40] = mx_c4t;
    out_48[41] = E_dqu_g + phi14 * sum_cq4;
    out_48[42] = phi14 * sum_rq4;
    out_48[43] = E_dqu_g + phi18 * sum_cq8;
    out_48[44] = max_dqu_u; out_48[45] = max_dev_dqu_u; out_48[46] = max_dtot_u;
    out_48[47] = (double)sp_ai_qu;

    free(v_to_u); free(nz_qq); free(nz_qr); free(nz_w1);
    free(S1); free(Vqu); free(Y2); free(L1); free(isc); free(dot_bu); free(Dqu_u);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Finite-Field & Engine Helpers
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


def odd_qs_up_to(lim: int) -> List[int]:
    out = []
    for q in range(3, lim + 1, 2):
        p = prime_base(q)
        t = q
        while t % p == 0:
            t //= p
        if t == 1:
            out.append(q)
    return out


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
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    den = sum((xs[i] - mx) ** 2 for i in range(n))
    return num / den if den > 1e-30 else 0.0


class FiniteFieldPy:
    def __init__(self, q: int) -> None:
        self.q = q
        if is_prime(q):
            self.p, self.a = q, 1
            self.add = [[(x + y) % q for y in range(q)] for x in range(q)]
            self.sub = [[(x - y) % q for y in range(q)] for x in range(q)]
            self.mul = [[(x * y) % q for y in range(q)] for x in range(q)]
            self.neg = [(-x) % q for x in range(q)]
            self.inv = [0] + [pow(x, q - 2, q) for x in range(1, q)]
        else:
            p = prime_base(q)
            a = int(round(math.log(q, p)))
            assert p ** a == q
            self.p, self.a = p, a
            irred = self._find_irred(p, a)
            elems = []
            for x in range(q):
                c, tmp = [], x
                for _ in range(a):
                    c.append(tmp % p)
                    tmp //= p
                elems.append(c)

            def to_int(c: Sequence[int]) -> int:
                v, pw = 0, 1
                for ci in c:
                    v += (ci % p) * pw
                    pw *= p
                return v

            def mul_mod(c1: Sequence[int], c2: Sequence[int]) -> int:
                prod = [0] * (2 * a)
                for i, v1 in enumerate(c1):
                    for j, v2 in enumerate(c2):
                        prod[i + j] = (prod[i + j] + v1 * v2) % p
                for deg in range(2 * a - 1, a - 1, -1):
                    coef = prod[deg]
                    if coef:
                        sh = deg - a
                        for k in range(a + 1):
                            prod[sh + k] = (prod[sh + k] - coef * irred[k]) % p
                return to_int(prod[:a])

            self.add = [[to_int([(elems[i][k] + elems[j][k]) % p for k in range(a)]) for j in range(q)] for i in range(q)]
            self.sub = [[to_int([(elems[i][k] - elems[j][k]) % p for k in range(a)]) for j in range(q)] for i in range(q)]
            self.mul = [[mul_mod(elems[i], elems[j]) for j in range(q)] for i in range(q)]
            self.neg = [self.sub[0][i] for i in range(q)]
            self.inv = [0] * q
            for i in range(1, q):
                for j in range(1, q):
                    if self.mul[i][j] == 1:
                        self.inv[i] = j
                        break

        self.chi = [0] * q
        sq = {self.mul[x][x] for x in range(1, q)}
        for x in range(1, q):
            self.chi[x] = 1 if x in sq else -1

    @staticmethod
    def _find_irred(p: int, a: int) -> List[int]:
        def pmod(f: List[int], g: List[int]) -> List[int]:
            r = list(f)
            dg = len(g) - 1
            while len(r) - 1 >= dg:
                if r[-1]:
                    sh = len(r) - 1 - dg
                    c = (r[-1] * pow(g[-1], p - 2, p)) % p
                    for i in range(dg + 1):
                        r[sh + i] = (r[sh + i] - c * g[i]) % p
                r.pop()
            while r and r[-1] == 0:
                r.pop()
            return r

        for idx in range(p ** a):
            c, t = [], idx
            for _ in range(a):
                c.append(t % p)
                t //= p
            f = c + [1]
            if f[0] == 0:
                continue
            ok = True
            for d in range(1, a // 2 + 1):
                for j in range(p ** d):
                    gc, tj = [], j
                    for _ in range(d):
                        gc.append(tj % p)
                        tj //= p
                    if not pmod(f, gc + [1]):
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                return f
        raise RuntimeError("No irred found")

    def poly_strip(self, a: Sequence[int]) -> List[int]:
        res = list(a)
        while res and res[-1] == 0:
            res.pop()
        return res

    def poly_add(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        return self.poly_strip([self.add[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0] for i in range(n)])

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        return self.poly_strip([self.sub[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0] for i in range(n)])

    def poly_mul(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        if not a or not b:
            return []
        out = [0] * (len(a) + len(b) - 1)
        for i, va in enumerate(a):
            if va:
                for j, vb in enumerate(b):
                    if vb:
                        out[i + j] = self.add[out[i + j]][self.mul[va][vb]]
        return self.poly_strip(out)

    def poly_divmod(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int]]:
        rem = self.poly_strip(a)
        bp = self.poly_strip(b)
        db = len(bp) - 1
        if len(rem) - 1 < db:
            return [], rem
        ilb = self.inv[bp[db]]
        qo = [0] * (len(rem) - db)
        while len(rem) - 1 >= db:
            sh = len(rem) - 1 - db
            coef = self.mul[rem[-1]][ilb]
            qo[sh] = coef
            for i in range(db + 1):
                if bp[i]:
                    rem[sh + i] = self.sub[rem[sh + i]][self.mul[coef][bp[i]]]
            rem = self.poly_strip(rem)
        return self.poly_strip(qo), rem

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        x, y = self.poly_strip(a), self.poly_strip(b)
        while y:
            _, r = self.poly_divmod(x, y)
            x, y = y, r
        if not x:
            return []
        il = self.inv[x[-1]]
        return [self.mul[c][il] for c in x]

    def poly_powmod(self, base: Sequence[int], exp: int, mod_p: Sequence[int]) -> List[int]:
        res = [1]
        b = self.poly_divmod(base, mod_p)[1]
        e = exp
        while e > 0:
            if e & 1:
                res = self.poly_divmod(self.poly_mul(res, b), mod_p)[1]
            e >>= 1
            if e > 0:
                b = self.poly_divmod(self.poly_mul(b, b), mod_p)[1]
        return res

    def poly_deriv(self, a: Sequence[int]) -> List[int]:
        if len(a) <= 1:
            return []
        out = []
        for k in range(1, len(a)):
            km = k % self.p
            out.append(self.mul[a[k]][km] if km else 0)
        return self.poly_strip(out)

    def poly_eval(self, a: Sequence[int], x: int) -> int:
        acc = 0
        for c in reversed(a):
            acc = self.add[self.mul[acc][x]][c]
        return acc

    def factor_monic_distinct_degs(self, f: Sequence[int]) -> List[int]:
        rem = self.poly_strip(f)
        if len(rem) <= 1:
            return []
        il = self.inv[rem[-1]]
        rem = [self.mul[c][il] for c in rem]
        degs: List[int] = []
        xp = self.poly_divmod([0, 1], rem)[1]
        k = 1
        while len(rem) - 1 >= 2 * k:
            xp = self.poly_powmod(xp, self.q, rem)
            g = self.poly_gcd(self.poly_sub(xp, [0, 1]), rem)
            while len(g) - 1 > 0:
                for _ in range((len(g) - 1) // k):
                    degs.append(k)
                rem, _ = self.poly_divmod(rem, g)
                g = self.poly_gcd(rem, g)
            xp = self.poly_divmod(xp, rem)[1] if len(rem) - 1 > 0 else []
            k += 1
        if len(rem) - 1 > 0:
            degs.append(len(rem) - 1)
        return sorted(degs)

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        c = [0] * (d + 1)
        x = idx
        for k in range(d):
            c[k] = x % self.q
            x //= self.q
        c[d] = 1
        return c

    def coeffs_to_monic_idx(self, coeffs: Sequence[int]) -> int:
        res, pw = 0, 1
        for c in coeffs[:-1]:
            res += c * pw
            pw *= self.q
        return res

    def poly_to_rem_idx(self, coeffs: Sequence[int], d: int) -> int:
        res, pw = 0, 1
        for k in range(d):
            if k < len(coeffs):
                res += coeffs[k] * pw
            pw *= self.q
        return res

    def rem_idx_to_poly(self, idx: int, d: int) -> List[int]:
        c = []
        t = idx
        for _ in range(d):
            c.append(t % self.q)
            t //= self.q
        return self.poly_strip(c)

    def poly_shift(self, coeffs: Sequence[int], s: int) -> List[int]:
        res = [0] * len(coeffs)
        for p_i, av in enumerate(coeffs):
            if av == 0:
                continue
            term = [av]
            for _ in range(p_i):
                term = self.poly_mul(term, [s, 1])
            for j, tv in enumerate(term):
                res[j] = self.add[res[j]][tv]
        return res

    def is_shift_invariant_H(self, H: Sequence[int]) -> bool:
        for s in range(1, self.q):
            if self.poly_shift(H, s) != list(H):
                return False
        return True

    def find_primitive_root_mod_irred(self, Pp: Sequence[int], d2: int) -> List[int]:
        phi = self.q ** d2 - 1
        pf = set()
        t = phi
        d = 2
        while d * d <= t:
            while t % d == 0:
                pf.add(d)
                t //= d
            d += 1
        if t > 1:
            pf.add(t)
        for idx in range(1, self.q ** d2):
            g = self.rem_idx_to_poly(idx, d2)
            if all(self.poly_powmod(g, phi // p, Pp) != [1] for p in pf):
                return g
        raise RuntimeError("No primitive root found")


class B101WickEngine:
    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp226_c_")
        src_path = os.path.join(self._tmpdir, "eng226.c")
        dll_path = os.path.join(self._tmpdir, "eng226.dll")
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
        self._wmod_cache: Dict[Tuple[int, int, int, int, str], Any] = {}

    def _bind(self) -> None:
        L = self.lib
        i_p = ctypes.POINTER(ctypes.c_int)
        i8_p = ctypes.POINTER(ctypes.c_int8)
        i32_p = ctypes.POINTER(ctypes.c_int32)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        d_p = ctypes.POINTER(ctypes.c_double)

        L.ff_init_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, i_p, i_p, i_p]
        L.build_fq_sieve_c.argtypes = [ctypes.c_int, i_p, i8_p, i32_p, u8_p]
        L.build_vaughan_weights_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p, d_p, d_p, d_p, d_p, d_p,
        ]
        L.eval_b101_singleP_k4_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_int, i_p, ctypes.c_int, d_p,
            i_p, i_p, ctypes.c_int, i_p, ctypes.c_int, d_p, d_p, d_p,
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

    def get_weight_variant(self, q: int, Y: int, U: int, V: int, kind: str) -> Any:
        key = (q, Y, U, V, kind)
        if key in self._wmod_cache:
            return self._wmod_cache[key]
        vg = self.get_vaughan_weights(q, Y, U, V)
        nY = vg["nY"]
        if kind == "wII":
            arr = vg["w_II"]
        elif kind == "abs":
            arr = (ctypes.c_double * nY)(*[abs(vg["w_II"][i]) for i in range(nY)])
        elif kind == "unw":
            mean_abs = sum(abs(vg["w_II"][i]) for i in range(nY)) / max(1, nY)
            arr = (ctypes.c_double * nY)(*([mean_abs] * nY))
        else:
            raise ValueError(f"Unknown weight kind {kind}")
        self._wmod_cache[key] = arr
        return arr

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
# Section 3: Projectors, Targets & Evaluators
# ---------------------------------------------------------------------------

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

    if mode == "divH_coset" and H_div is not None and ff.is_shift_invariant_H(H_div):
        for k, idx in enumerate(idx_list):
            Ap = ff.monic_to_coeffs(d, idx)
            if not ff.poly_divmod(H_div, Ap)[1]:
                v = [0.0] * n
                v[k] = 1.0
                vecs.append(v)
        pos = {idx: k for k, idx in enumerate(idx_list)}
        seen = set()
        for k, idx in enumerate(idx_list):
            if k in seen:
                continue
            orb = set()
            c0 = ff.monic_to_coeffs(d, idx)
            for s in range(q):
                s_idx = ff.coeffs_to_monic_idx(ff.poly_shift(c0, s))
                if s_idx in pos:
                    orb.add(pos[s_idx])
            seen |= orb
            vecs.append([1.0 if j in orb else 0.0 for j in range(n)])
        return gs_orthonormalize(vecs)

    if mode == "divH_coset" and d >= 2 and n > q + 1:
        for c_pt in range(q):
            vecs.append([float(ff.chi[ff.poly_eval(ff.monic_to_coeffs(d, idx), c_pt)]) for idx in idx_list])
    elif d >= 3 and n > 6:
        for c_pt in (0, 1):
            vecs.append([float(ff.chi[ff.poly_eval(ff.monic_to_coeffs(d, idx), c_pt)]) for idx in idx_list])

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


def pack_c_basis(k: int, n: int, basis: Sequence[Sequence[float]]) -> Any:
    if k == 0:
        return (ctypes.c_double * 1)(0.0)
    return (ctypes.c_double * (k * n))(*[x for row in basis for x in row])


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
                    cand = [c0, c1, c2] + [0] * (n - 4) + [c_hi, two]
                    if ff.poly_deriv(cand) and all(d > max_p_deg for d in ff.factor_monic_distinct_degs(cand)):
                        return cand
    return [1, 1] + [0] * (n - 2) + [two]


def make_wild_goldbach_H(ff: FiniteFieldPy, n: int) -> List[int]:
    two = 2 % ff.p
    return [0] * n + [two]


def make_sq_goldbach_H(ff: FiniteFieldPy, sv: Dict[str, Any], n: int) -> List[int]:
    two = 2 % ff.p
    qp = sv["q_pows"]
    f = [1]
    for dp in (1, 2):
        for idx in range(qp[dp]):
            if sv["irr"][qp[dp] + idx] == 1:
                p_c = ff.monic_to_coeffs(dp, idx)
                while len(f) - 1 + dp <= n:
                    f = ff.poly_mul(f, p_c)
                break
        if len(f) - 1 == n:
            break
    while len(f) - 1 < n:
        f = ff.poly_mul(f, [0, 1])
    return [ff.mul[two][c] for c in f[: n + 1]]


def make_worst_smooth_H(ff: FiniteFieldPy, n: int) -> List[int]:
    q = ff.q
    two = 2 % ff.p
    H = [two]
    for s in range(q):
        H = ff.poly_mul(H, [ff.neg[s], 1])
    if len(H) - 1 > n:
        H = [two] + [0] * n
        H[n] = two
        return H
    while len(H) - 1 < n:
        H = ff.poly_mul(H, [0, 1])
    return H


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


def eval_b101_col(
    eng: B101WickEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    w1_arr: Any, w2_arr: Any, n: int, d1: int, d2: int,
    H: Sequence[int], A1: Sequence[int], b1: Sequence[Sequence[float]], pp_idx: int,
    n_chi_rows: int = 0, return_mats: bool = False,
) -> Dict[str, Any]:
    nr = len(A1)
    k1 = len(b1)
    Pp, is_unit, unit_vs = unit_residues_for_Pp(ff, sv, d2, pp_idx)
    assert ff.poly_gcd(H, Pp) == [1]
    qH, _ = ff.poly_divmod(H, Pp)
    m2 = n - d2
    qH_pad = list(qH) + [0] * (m2 + 1 - len(qH))
    phi = len(unit_vs)

    t_to_u_ptr = ctypes.POINTER(ctypes.c_int)()
    c_ttu = None
    if n_chi_rows > 0 and len(ff.factor_monic_distinct_degs(Pp)) == 1:
        g_prim = ff.find_primitive_root_mod_irred(Pp, d2)
        u_map = {v: idx for idx, v in enumerate(unit_vs)}
        t_to_u = []
        cur = [1]
        for _ in range(phi):
            t_to_u.append(u_map[ff.poly_to_rem_idx(cur, d2)])
            cur = ff.poly_divmod(ff.poly_mul(cur, g_prim), Pp)[1]
        c_ttu = (ctypes.c_int * phi)(*t_to_u)
        t_to_u_ptr = ctypes.cast(c_ttu, ctypes.POINTER(ctypes.c_int))

    out_48 = (ctypes.c_double * 48)()
    S1_buf = (ctypes.c_double * (nr * phi))() if return_mats else ctypes.POINTER(ctypes.c_double)()
    Vqu_buf = (ctypes.c_double * (nr * phi))() if return_mats else ctypes.POINTER(ctypes.c_double)()
    c_A1 = (ctypes.c_int * nr)(*A1)
    c_qH = (ctypes.c_int * (m2 + 1))(*qH_pad)
    c_isu = (ctypes.c_int * len(is_unit))(*is_unit)
    c_uvs = (ctypes.c_int * phi)(*unit_vs)

    eng.lib.eval_b101_singleP_k4_c(
        n, d1, d2, c_qH, pp_idx, sv["c_qp"], w1_arr, w2_arr,
        nr, c_A1, k1, pack_c_basis(k1, nr, b1),
        c_isu, c_uvs, phi, t_to_u_ptr, n_chi_rows, out_48, S1_buf, Vqu_buf,
    )
    v = [float(out_48[i]) for i in range(48)]
    q = ff.q
    qm2 = float(q ** m2)
    qm = float(q ** (n - d1 - d2))
    norm_k4 = float(q) ** (m2 + d2 / 4.0)
    norm_k8 = float(q) ** (m2 + d2 / 8.0)

    sp_u_tot = int(round(v[29]))
    sp_r_poly = ff.rem_idx_to_poly(unit_vs[sp_u_tot], d2) if 0 <= sp_u_tot < phi else []
    sp_Hr = ff.poly_add(ff.poly_mul(qH, Pp), sp_r_poly) if sp_r_poly else []
    sp_Hr_facs = ff.factor_monic_distinct_degs(sp_Hr) if sp_Hr else []

    sp_ai_tot = int(round(v[28]))
    sp_P_tot = ff.monic_to_coeffs(d1, A1[sp_ai_tot]) if 0 <= sp_ai_tot < nr else []

    return {
        "pp_idx": pp_idx, "Pp": Pp, "qH": qH, "phi": phi, "uvs": unit_vs, "is_unit": is_unit,
        "nr": nr, "nr_cop": int(round(v[27])), "qm2": qm2, "qm": qm,
        "E_dqu": v[0], "E_dtot": v[1], "E_diag": v[2],
        "max_erased_err": v[3], "max_dom_err": v[4], "max_pu_err": v[5],
        "mnCenQU4": v[6], "mnRawQU4": v[7], "mnCenTOT4": v[8], "mnRawTOT4": v[9],
        "mnCenQU8": v[10], "mxRkrtQU8": v[11], "mnCenTOT8": v[12], "mxRkrtTOT8": v[13],
        "r_eff_qu": v[14], "r_eff_tot": v[15],
        "X4_E2_qu": v[16], "X8_E4_qu": v[17], "cen4_E4_qu": v[18],
        "X4_E2_tot": v[19], "X8_E4_tot": v[20], "cen4_E4_tot": v[21],
        "NW4_qu": v[22], "NW8_qu": v[23], "NWc4_qu": v[24],
        "EY4_Ed4": v[25], "Triv_L1_2_Equ": v[26],
        "sp_ai_tot": sp_ai_tot, "sp_P_tot": sp_P_tot, "sp_u_tot": sp_u_tot,
        "sp_r_poly": sp_r_poly, "sp_Hr_facs": sp_Hr_facs,
        "sp_u_norm2": v[30], "sp_u_pu": v[31], "sp_u_qu": v[32], "sp_u_b0_frac": v[33],
        "max_Xhat2_Ephi_qu": v[34], "IPR_chi_qu": v[35], "NoPhase8_E4_qu": v[36],
        "max_Xhat2_Ephi_tot": v[37], "IPR_chi_tot": v[38],
        "mx_cen4_qu": v[39], "mx_cen4_tot": v[40],
        "Mink_cen4_qu": v[41], "Mink_raw4_qu": v[42], "Mink_cen8_qu": v[43],
        "Mink_cen4_norm": v[41] / norm_k4, "Mink_raw4_norm": v[42] / norm_k4, "Mink_cen8_norm": v[43] / norm_k8,
        "eff_2delta_k4": math.log(max(1e-30, v[41] / qm2)) / math.log(float(q ** n)),
        "max_dqu_u": v[44], "max_dev_dqu_u": v[45], "max_dtot_u": v[46],
        "sp_ai_qu": int(round(v[47])),
        "S1_buf": S1_buf if return_mats else None,
        "Vqu_buf": Vqu_buf if return_mats else None,
    }


def inspect_moving_P_div_Q2_spike(
    ff: FiniteFieldPy, sv: Dict[str, Any], vg1: Dict[str, Any], vg2: Dict[str, Any],
    n: int, d1: int, d2: int, H: Sequence[int], pp_idx: int, P_coeffs: Sequence[int],
) -> Dict[str, Any]:
    """Forensically locate r_bad(P) where P | (qH - qrem), forcing P | Q2 for all Q1."""
    Pp, is_u, uvs = unit_residues_for_Pp(ff, sv, d2, pp_idx)
    qH, _ = ff.poly_divmod(H, Pp)
    # Find unique qr (if any) where P | (qH - floor(P*qr/Pp))!
    # Wait: Hr = qH*Pp + r = P*Q1 + Pp*Q2 => P | Q2 <=> P | (Hr) <=> r == (-qH * Pp) mod P!
    # Since deg r < d2 = d1 = deg P, candidate r_cand = (-qH * Pp) mod P!
    prod_qHp = ff.poly_mul(qH, Pp)
    neg_qHp = [ff.neg[c] for c in prod_qHp]
    _, r_cand = ff.poly_divmod(neg_qHp, P_coeffs)
    ri_cand = ff.poly_to_rem_idx(r_cand, d2) if len(r_cand) - 1 < d2 else -1
    hits_bad = False
    val_11 = val_1a = val_a1 = 0.0
    pos_w2 = neg_w2 = 0
    if 0 <= ri_cand < len(is_u) and is_u[ri_cand]:
        # Verify qH - floor(P*qr/Pp) == 0 mod P
        for qri in range(sv["q_pows"][d2]):
            if not is_u[qri]:
                continue
            qrc = ff.rem_idx_to_poly(qri, d2)
            qrem, rem = ff.poly_divmod(ff.poly_mul(P_coeffs, qrc), Pp)
            if rem == r_cand:
                base = ff.poly_sub(qH, qrem)
                hits_bad = (ff.poly_divmod(base, P_coeffs)[1] == [])
                # Sum over Q1 == qrc mod Pp
                for qqi in range(sv["q_pows"][n - d1 - d2]):
                    qqc = ff.monic_to_coeffs(n - d1 - d2, qqi)
                    Q1c = ff.poly_add(ff.poly_mul(qqc, Pp), qrc)
                    w1v = float(vg1["w_II"][ff.coeffs_to_monic_idx(Q1c)])
                    if w1v == 0.0:
                        continue
                    qpq, _ = ff.poly_divmod(ff.poly_mul(P_coeffs, Q1c), Pp)
                    Q2c = ff.poly_sub(qH, qpq)
                    assert ff.poly_divmod(Q2c, P_coeffs)[1] == []
                    w2v = float(vg2["w_II"][ff.coeffs_to_monic_idx(Q2c)])
                    if w2v > 0:
                        pos_w2 += 1
                    elif w2v < 0:
                        neg_w2 += 1
                    val_11 += w1v * w2v
                    val_1a += w1v * abs(w2v)
                    val_a1 += abs(w1v) * w2v
                break
    return {
        "r_cand": r_cand, "hits_P_div_Q2": hits_bad,
        "val_both": val_11, "val_w1abs2": val_1a, "val_abs1w2": val_a1,
        "pos_w2": pos_w2, "neg_w2": neg_w2,
    }


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Fraction / Q(i) Checks (>= 30) & FF Exactness
# ---------------------------------------------------------------------------

def ceil_kth_root_frac(val: Fraction, k: int, prec_den: int = 10 ** 6) -> Fraction:
    if val <= 0:
        return Fraction(0, 1)
    approx = float(val) ** (1.0 / k)
    num = int(math.floor(approx * prec_den))
    u = Fraction(num, prec_den)
    while u ** k < val:
        num += 1
        u = Fraction(num, prec_den)
    return u


def count_block_cycle_matchings(k: int) -> Dict[Tuple[int, ...], int]:
    """Enumerate all (2k-1)!! perfect matchings of {0..2k-1} grouped by block-cycle lengths."""
    items = list(range(2 * k))
    counts: Dict[Tuple[int, ...], int] = {}

    def dfs(rem: List[int], pairs: List[Tuple[int, int]]) -> None:
        if not rem:
            # Build graph on blocks 0..k-1
            adj: List[List[int]] = [[] for _ in range(k)]
            for a, b in pairs:
                ba, bb = a // 2, b // 2
                adj[ba].append(bb)
                adj[bb].append(ba)
            seen = [False] * k
            cyc: List[int] = []
            for st in range(k):
                if seen[st]:
                    continue
                sz = 0
                stack = [st]
                seen[st] = True
                while stack:
                    u = stack.pop()
                    sz += 1
                    for v in adj[u]:
                        if not seen[v]:
                            seen[v] = True
                            stack.append(v)
                cyc.append(sz)
            key = tuple(sorted(cyc, reverse=True))
            counts[key] = counts.get(key, 0) + 1
            return
        first = rem[0]
        for idx in range(1, len(rem)):
            nxt = rem[idx]
            dfs(rem[1:idx] + rem[idx + 1 :], pairs + [(first, nxt)])

    dfs(items, [])
    return counts


def run_part0(eng: B101WickEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 144)
    print("PART 0: Exact fractions.Fraction & Q(i) (32 >= 26 Checks) + F_3..F_9 (n=6..9) Single-P k=4 Wick Exactness")
    print("=" * 144)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    col_36 = [(x1, x2) for x1, x2 in res_66 if x1 >= x2]
    row_36 = [(x1, x2) for x1, x2 in res_66 if x2 >= x1]
    diag_6 = [(x1, x2) for x1, x2 in res_66 if x1 == x2]

    # Exact chi^2_1 moments & block-cycle combinatorics over Q
    def dfact(m: int) -> int:
        res = 1
        for x in range(1, m + 1, 2):
            res *= x
        return res

    chi2_raw = {k: Fraction(dfact(2 * k - 1), 1) for k in KS}
    chi2_cen = {
        k: sum(((-1) ** (k - j)) * math.comb(k, j) * (Fraction(1) if j == 0 else Fraction(dfact(2 * j - 1))) for j in range(k + 1))
        for k in KS
    }
    bc2 = count_block_cycle_matchings(2)
    bc3 = count_block_cycle_matchings(3)
    bc4 = count_block_cycle_matchings(4)
    bc_k2_ok = (bc2 == {(2,): 2, (1, 1): 1} and sum(bc2.values()) == 3 and sum(v for ky, v in bc2.items() if 1 not in ky) == 2)
    bc_k3_ok = (bc3 == {(3,): 8, (2, 1): 6, (1, 1, 1): 1} and sum(bc3.values()) == 15 and sum(v for ky, v in bc3.items() if 1 not in ky) == 8)
    bc_k4_ok = (
        bc4 == {(4,): 48, (3, 1): 32, (2, 2): 12, (2, 1, 1): 12, (1, 1, 1, 1): 1}
        and sum(bc4.values()) == 105
        and sum(v for ky, v in bc4.items() if 1 not in ky) == 60
    )

    # Exact Q(i) DFT & 4-tuple / 8-tuple congruence decomposition over (Z/5Z)^x (phi = 4)
    # Primitive root g = 2 mod 5: t=0->1, t=1->2, t=2->4, t=3->3.
    # Characters chi_k(g^t) = i^{k*t} in exact Q(i) pairs (re, im) of Fraction!
    def qi_mul(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])

    def qi_add(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (a[0] + b[0], a[1] + b[1])

    def qi_norm2(a: Tuple[Fraction, Fraction]) -> Fraction:
        return a[0] * a[0] + a[1] * a[1]

    pow_i = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(-1), Fraction(0)), (Fraction(0), Fraction(-1))]
    units_z5 = (1, 2, 3, 4)
    t_to_r = [1, 2, 4, 3]
    r_to_t = {r: t for t, r in enumerate(t_to_r)}
    P_z5 = [1, 2, 3, 4]

    # Exact Q model with orthogonal Q_U (rank 2) + explicit Q_1-congruence table
    u1_q = [Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)]
    u2_q = [Fraction(1, 2), Fraction(1, 2), Fraction(-1, 2), Fraction(-1, 2)]
    QU_q = [[Fraction(1 if i == j else 0) - u1_q[i] * u1_q[j] - u2_q[i] * u2_q[j] for j in range(4)] for i in range(4)]
    PU_q = [[u1_q[i] * u1_q[j] + u2_q[i] * u2_q[j] for j in range(4)] for i in range(4)]

    # Q_1 in {1,2,3,4,6,7,8,9} (2 elements per residue mod 5!) with signed w_1(Q_1)*w_2(Q_2)
    f_table: Dict[int, Dict[int, Fraction]] = {
        0: {1: Fraction(1, 2), 6: Fraction(-1, 3), 2: Fraction(3, 4), 7: Fraction(1, 5), 3: Fraction(-2, 5), 8: Fraction(5, 6), 4: Fraction(2, 3), 9: Fraction(-1, 4)},
        1: {1: Fraction(-1, 3), 6: Fraction(2, 5), 2: Fraction(1, 4), 7: Fraction(-3, 5), 3: Fraction(4, 5), 8: Fraction(-1, 2), 4: Fraction(-1, 6), 9: Fraction(3, 4)},
        2: {1: Fraction(2, 3), 6: Fraction(1, 4), 2: Fraction(-1, 2), 7: Fraction(2, 5), 3: Fraction(1, 3), 8: Fraction(-3, 4), 4: Fraction(1, 5), 9: Fraction(1, 2)},
        3: {1: Fraction(-1, 4), 6: Fraction(-1, 2), 2: Fraction(2, 3), 7: Fraction(1, 3), 3: Fraction(-1, 5), 8: Fraction(3, 5), 4: Fraction(3, 4), 9: Fraction(-2, 3)},
    }
    M_q: Dict[int, List[Fraction]] = {}
    V_q: Dict[int, List[Fraction]] = {}
    PU_M_q: Dict[int, List[Fraction]] = {}
    Y2_q: Dict[int, List[Fraction]] = {}
    Dqu_P_q: Dict[int, List[Fraction]] = {}
    Dtot_P_q: Dict[int, List[Fraction]] = {}
    for r in units_z5:
        M_q[r] = [sum(f_table[pi][q1] for q1 in f_table[pi] if (P_z5[pi] * q1) % 5 == r) for pi in range(4)]
        Y2_q[r] = [sum(f_table[pi][q1] ** 2 for q1 in f_table[pi] if (P_z5[pi] * q1) % 5 == r) for pi in range(4)]
        V_q[r] = [sum(QU_q[i][j] * M_q[r][j] for j in range(4)) for i in range(4)]
        PU_M_q[r] = [sum(PU_q[i][j] * M_q[r][j] for j in range(4)) for i in range(4)]
        Dqu_P_q[r] = [V_q[r][i] ** 2 for i in range(4)]
        Dtot_P_q[r] = [M_q[r][i] ** 2 for i in range(4)]

    # Exact rank-k1 projection identity: sum_P (D_{tot,P}(r) - D_{QU,P}(r)) == ||P_U M(r)||_2^2
    pu_identity_ok = all(
        sum(Dtot_P_q[r][i] - Dqu_P_q[r][i] for i in range(4)) == sum(PU_M_q[r][i] ** 2 for i in range(4))
        for r in units_z5
    )
    # Rank-1 constant-in-P spike c(r)*1_P killed identically by Q_U
    rank1_kill_ok = all(
        sum(QU_q[i][j] * Fraction(7, 3) for j in range(4)) == 0 for i in range(4)
    )
    # Single-P vector projection domination: ||Q_U(M_P(r) e_P)||_2^2 == Q_U[P,P]*D_{tot,P}(r) <= D_{tot,P}(r)
    vec_proj_ok = all(
        sum((QU_q[j][i] * M_q[r][i]) ** 2 for j in range(4)) == QU_q[i][i] * Dtot_P_q[r][i] <= Dtot_P_q[r][i]
        for r in units_z5 for i in range(4)
    )
    coord_exceed_ok = any(Dqu_P_q[r][i] > Dtot_P_q[r][i] for r in units_z5 for i in range(4))

    # Exact Q(i) DFT for row i=0 (both V_q and M_q)
    x_row0 = [V_q[r][0] for r in t_to_r]
    xhat0: List[Tuple[Fraction, Fraction]] = []
    for k in range(4):
        acc = (Fraction(0), Fraction(0))
        for t in range(4):
            ang = (-k * t) % 4
            acc = qi_add(acc, (x_row0[t] * pow_i[ang][0], x_row0[t] * pow_i[ang][1]))
        xhat0.append((acc[0] / 4, acc[1] / 4))

    ep_row0 = sum(x * x for x in x_row0) / 4
    parseval_ok = (ep_row0 == sum(qi_norm2(xh) for xh in xhat0))

    # Exact 4-tuple chi-sum vs overlap-corrected Wick and 3*E_P^2
    ex4_row0 = sum(x ** 4 for x in x_row0) / 4
    chi4_sum = (Fraction(0), Fraction(0))
    wick4_union = (Fraction(0), Fraction(0))
    nonwick4 = (Fraction(0), Fraction(0))
    for k1 in range(4):
        for k2 in range(4):
            for k3 in range(4):
                k4 = (-k1 - k2 - k3) % 4
                prod = qi_mul(qi_mul(xhat0[k1], xhat0[k2]), qi_mul(xhat0[k3], xhat0[k4]))
                chi4_sum = qi_add(chi4_sum, prod)
                is_w = ((k1 + k2) % 4 == 0) or ((k1 + k3) % 4 == 0) or ((k1 + k4) % 4 == 0)
                if is_w:
                    wick4_union = qi_add(wick4_union, prod)
                else:
                    nonwick4 = qi_add(nonwick4, prod)
    # Exact inclusion-exclusion: 3*E^2 - 3*sum |Xhat|^4 + sum_{2k=0 mod 4} |Xhat|^4
    incl_excl_w4 = (
        3 * (ep_row0 ** 2)
        - 3 * sum(qi_norm2(xh) ** 2 for xh in xhat0)
        + sum(qi_norm2(xhat0[k]) ** 2 for k in range(4) if (2 * k) % 4 == 0)
    )
    chi4_exact_ok = (
        chi4_sum == (ex4_row0, Fraction(0))
        and wick4_union == (incl_excl_w4, Fraction(0))
        and qi_add(wick4_union, nonwick4) == chi4_sum
    )

    # Exact 8-tuple congruence identity in Q_1-space and chi-space for M_q[r][0] (row 0)
    m_row0 = [M_q[r][0] for r in t_to_r]
    ex8_m0 = sum(x ** 8 for x in m_row0) / 4
    # Direct 8-tuple Q_1 congruence sum: 1/4 sum_{q1^(1) == ... == q1^(8) mod 5} prod f(q1^(j))
    cong8_sum = Fraction(0)
    for r in units_z5:
        q1_list = [q1 for q1 in f_table[0] if q1 % 5 == r]
        # 2^8 = 256 tuples
        for mask in range(1 << 8):
            pr = Fraction(1)
            for j in range(8):
                pr *= f_table[0][q1_list[(mask >> j) & 1]]
            cong8_sum += pr
    cong8_sum /= 4
    cong8_exact_ok = (cong8_sum == ex8_m0)

    # Exact 4-pair Q_1 diagonal 105*E[Y^4] + pointwise bound Y(q_r) <= cnt * max|w|^2
    ey4_m0 = sum(Y2_q[r][0] ** 4 for r in units_z5) / 4
    max_w_sq = max(v ** 2 for v in f_table[0].values())
    y_pt_ok = all(Y2_q[r][0] <= 2 * max_w_sq for r in units_z5) and (105 * ey4_m0 <= 105 * (2 * max_w_sq) ** 4)

    # Exact 8-tuple chi-space decomposition for V_q[r][0]
    ex8_v0 = sum(x ** 8 for x in x_row0) / 4
    ec4_v0 = sum((x * x - ep_row0) ** 4 for x in x_row0) / 4
    # Compare against exact 105*E^4 + NW8 and 60*E^4 + NWc4
    nw8_v0 = ex8_v0 - 105 * (ep_row0 ** 4)
    nwc4_v0 = ec4_v0 - 60 * (ep_row0 ** 4)
    ex6_v0 = sum(x ** 6 for x in x_row0) / 4
    cen4_expand_ok = (ec4_v0 == ex8_v0 - 4 * ex6_v0 * ep_row0 + 6 * ex4_row0 * (ep_row0 ** 2) - 3 * (ep_row0 ** 4))
    wick8_split_ok = (ex8_v0 == 105 * (ep_row0 ** 4) + nw8_v0) and (ec4_v0 == 60 * (ep_row0 ** 4) + nwc4_v0)

    # Exact Minkowski l^k_r (k=2,4,8) over Q for D_{QU,P}
    E_dqu_q = sum(sum(Dqu_P_q[r]) for r in units_z5) / 4
    E_P_q = [sum(Dqu_P_q[r][i] for r in units_z5) / 4 for i in range(4)]
    max_dev_q = max(abs(sum(Dqu_P_q[r]) - E_dqu_q) for r in units_z5)
    mink_frac_ok = {}
    for k in (2, 4, 8):
        gm = sum((sum(Dqu_P_q[r]) - E_dqu_q) ** k for r in units_z5) / 4
        pm = [sum((Dqu_P_q[r][i] - E_P_q[i]) ** k for r in units_z5) / 4 for i in range(4)]
        su = sum(ceil_kth_root_frac(m_i, k) for m_i in pm)
        mink_frac_ok[k] = (max_dev_q ** k <= 4 * gm) and (gm <= su ** k)

    # Exact 66-cell Minkowski exponents & [3, 500] coverage
    def eval_66_lk(k_val: int | None) -> Dict[str, Any]:
        td_map = {c: Fraction(0) if k_val is None else min(c) / k_val for c in res_66}
        sav_map = {c: (1 - c[0] - c[1]) / 2 - td_map[c] / 2 for c in res_66}
        worst = max(res_66, key=lambda c: min(c) / sav_map[c])
        alpha = min(worst) / sav_map[worst]
        return {"k": k_val, "td_37": td_map[(Fraction(37, 100), Fraction(37, 100))], "alpha": alpha, "q0": 2 ** float(alpha), "worst": worst}

    r_k2 = eval_66_lk(2)
    r_k3 = eval_66_lk(3)
    r_k4 = eval_66_lk(4)
    r_k6 = eval_66_lk(6)
    r_k8 = eval_66_lk(8)
    r_kinf = eval_66_lk(None)

    qs_500 = odd_qs_up_to(500)

    def cnt_nat_asym(alp: Fraction) -> Tuple[int, int]:
        n_as = sum(1 for q in qs_500 if check_power_2_asym(q, alp, 2))
        n_nt = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), alp, 2)[0])
        return n_as, n_nt

    nat_k2 = cnt_nat_asym(r_k2["alpha"])
    nat_k3 = cnt_nat_asym(r_k3["alpha"])
    nat_k4 = cnt_nat_asym(r_k4["alpha"])
    nat_k6 = cnt_nat_asym(r_k6["alpha"])
    nat_k8 = cnt_nat_asym(r_k8["alpha"])
    nat_kinf = cnt_nat_asym(r_kinf["alpha"])

    # Pure-Python vs C99 exact check on F_3 n=6 (2,2) and F_5 n=6 (2,2)
    py_c_exact = True
    for q_t in (3, 5):
        ff = eng.set_q(q_t)
        sv = eng.get_sieve(q_t, 5)
        vg = eng.get_vaughan_weights(q_t, 4, 1, 1)
        H = make_nonwild_goldbach_H(ff, 6, 2)
        A1 = rough_monic_indices(ff, sv, 2, 1)
        B1 = rough_monic_indices(ff, sv, 2, 1)
        b1 = build_p_projectors(ff, 2, A1, "divH", H_div=H)
        pp_idx = next(idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(2, idx)) == [1])
        zc = eval_b101_col(eng, ff, sv, vg["w_II"], vg["w_II"], 6, 2, 2, H, A1, b1, pp_idx, n_chi_rows=4, return_mats=True)
        Pp, is_u, uvs = unit_residues_for_Pp(ff, sv, 2, pp_idx)
        phi = len(uvs)
        qH, _ = ff.poly_divmod(H, Pp)
        nr = len(A1)
        S1_py = [[0.0] * phi for _ in range(nr)]
        Y2_py = [[0.0] * phi for _ in range(nr)]
        for ai, a_idx in enumerate(A1):
            Ac = ff.monic_to_coeffs(2, a_idx)
            if ff.poly_gcd(Ac, Pp) != [1]:
                continue
            for q1i in range(q_t ** 4):
                w1v = float(vg["w_II"][q1i])
                if w1v == 0.0:
                    continue
                Q1c = ff.monic_to_coeffs(4, q1i)
                _, qr = ff.poly_divmod(Q1c, Pp)
                qri = ff.poly_to_rem_idx(qr, 2)
                if not is_u[qri]:
                    continue
                qpq, rem = ff.poly_divmod(ff.poly_mul(Ac, Q1c), Pp)
                Q2c = ff.poly_sub(qH, qpq)
                w2v = float(vg["w_II"][ff.coeffs_to_monic_idx(Q2c)])
                u = uvs.index(ff.poly_to_rem_idx(rem, 2))
                f = w1v * w2v
                S1_py[ai][u] += f
                Y2_py[ai][u] += f * f
        V_py = [[0.0] * phi for _ in range(nr)]
        for u in range(phi):
            dots = [sum(b1[b][j] * S1_py[j][u] for j in range(nr)) for b in range(len(b1))]
            for i in range(nr):
                V_py[i][u] = S1_py[i][u] - sum(b1[b][i] * dots[b] for b in range(len(b1)))
        edq = sum(V_py[i][u] ** 2 for i in range(nr) for u in range(phi)) / phi
        edt = sum(S1_py[i][u] ** 2 for i in range(nr) for u in range(phi)) / phi
        edi = sum(Y2_py[i][u] for i in range(nr) for u in range(phi)) / phi
        if abs(edq - zc["E_dqu"]) > 1e-10 or abs(edt - zc["E_dtot"]) > 1e-10 or abs(edi - zc["E_diag"]) > 1e-10:
            py_c_exact = False
        if zc["max_pu_err"] > 1e-10 or zc["max_dom_err"] > 1e-10 or zc["max_erased_err"] > 1e-10:
            py_c_exact = False

    checks: List[Tuple[str, bool, str]] = [
        ("F01_res66_sym_36_36_6", len(res_66) == 66 and len(col_36) == 36 and len(row_36) == 36 and len(diag_6) == 6, "66 = 30 col-only + 6 diag + 30 row-only"),
        ("F02_chi2_1_raw_exact", chi2_raw[2] == 3 and chi2_raw[4] == 105 and chi2_raw[6] == 10395 and chi2_raw[8] == 2027025, "chi^2_1 raw E[Z^{2k}] = (2k-1)!! = (3,105,10395,2027025)"),
        ("F03_chi2_1_cen_exact", chi2_cen[2] == 2 and chi2_cen[4] == 60 and chi2_cen[6] == 6040 and chi2_cen[8] == 1190672, "chi^2_1 central E[(Z^2-1)^k] = (2,60,6040,1190672) => (1.414,2.783,4.268,5.747)"),
        ("F04_block_cycles_k2", bc_k2_ok, "k=2 (4-tuple): 3 matchings = [2]:2 + [1,1]:1; loop-free central = 2"),
        ("F05_block_cycles_k3", bc_k3_ok, "k=3 (6-tuple): 15 matchings = [3]:8 + [2,1]:6 + [1,1,1]:1; loop-free = 8"),
        ("F06_block_cycles_k4_105_60", bc_k4_ok, "k=4 (8-tuple): 105 matchings = [4]:48 + [3,1]:32 + [2,2]:12 + [2,1,1]:12 + [1^4]:1; loop-free = 60"),
        ("F07_Qi_Parseval_exact", parseval_ok, "Exact Q(i) over (Z/5Z)^x: E_r[X^2] == sum_chi |Xhat(chi)|^2"),
        ("F08_Qi_chi4_Wick_incl_excl", chi4_exact_ok, "Exact Q(i) 4-tuple chi-sum: union of 3 pairings == 3*E^2 - 3*sum|Xhat|^4 + sum_{chi^2=1}|Xhat|^4"),
        ("F09_8tuple_Q1_cong_exact", cong8_exact_ok, "Exact Q: E_r[M_P(r)^8] == (1/phi) sum_{Q1^(1)==...==Q1^(8) mod P'} prod w(Q1^(j))"),
        ("F10_4pair_diag_Y_ptwise", y_pt_ok, "Exact Q: 4-pair Q1 diagonal 105*E_r[Y^4] bounded pointwise via Y(q_r) <= |q_r|_cnt * max|w|^2"),
        ("F11_k4_cen4_binom_identity", cen4_expand_ok, "Exact Q: E[(X^2-E)^4] == E[X^8] - 4E[X^6]E + 6E[X^4]E^2 - 3E^4"),
        ("F12_k4_wick8_split_exact", wick8_split_ok, "Exact Q: E[X^8] == 105 E^4 + NW8 and E[(X^2-E)^4] == 60 E^4 + NWc4"),
        ("F13_PU_proj_diff_exact", pu_identity_ok, "Exact Q: sum_P (D_{tot,P}(r) - D_{QU,P}(r)) == ||P_U M(r)||_2^2"),
        ("F14_rank1_spike_killed_QU", rank1_kill_ok, "Exact Q: Q_U kills any rank-1 constant-in-P spike c(r)*1_P identically"),
        ("F15_singleP_vec_proj_dom", vec_proj_ok, "Exact Q: ||Q_U(M_P(r)e_P)||_2^2 == Q_U[P,P]*D_{tot,P}(r) <= D_{tot,P}(r)"),
        ("F16_coord_excess_counterex", coord_exceed_ok, "Exact Q: coordinate D_{QU,P}(r) can exceed D_{tot,P}(r) locally while global sum holds"),
        ("F17_Minkowski_l2_exact_Q", mink_frac_ok[2], "Exact Q: (max|D_QU-E|)^2 <= phi * E[(D-E)^2] <= phi * (sum u_{2,P})^2"),
        ("F18_Minkowski_l4_exact_Q", mink_frac_ok[4], "Exact Q: (max|D_QU-E|)^4 <= phi * E[(D-E)^4] <= phi * (sum u_{4,P})^4"),
        ("F19_Minkowski_l8_exact_Q", mink_frac_ok[8], "Exact Q: (max|D_QU-E|)^8 <= phi * E[(D-E)^8] <= phi * (sum u_{8,P})^8"),
        ("F20_k2_misses_359", r_k2["alpha"] == Fraction(148, 15) and r_k2["q0"] > 359.593 and nat_k2[1] == 0, f"k=2: alpha=148/15, q0={r_k2['q0']:.3f} > 359.593 (0/106 Nat)"),
        ("F21_k3_beats_4556", r_k3["alpha"] == Fraction(222, 41) and r_k3["q0"] < 45.563 and nat_k3 == (91, 87), f"k=3: alpha=222/41, q0={r_k3['q0']:.3f} < 45.563 (87/106 Nat)"),
        ("F22_k4_hits_2138_exact", r_k4["alpha"] == Fraction(296, 67) and r_k4["q0"] < 21.38 and nat_k4 == (98, 94), f"k=4: alpha=296/67, q0={r_k4['q0']:.3f} < 45.563 (94/106 Nat, 98/106 Asym)"),
        ("F23_k6_hits_1328_exact", r_k6["alpha"] == Fraction(444, 119) and nat_k6 == (100, 98), f"k=6: alpha=444/119, q0={r_k6['q0']:.3f} (98/106 Nat, 100/106 Asym)"),
        ("F24_k8_hits_1102_exact", r_k8["alpha"] == Fraction(592, 171) and nat_k8 == (101, 99), f"k=8: alpha=592/171, q0={r_k8['q0']:.3f} (99/106 Nat, 101/106 Asym)"),
        ("F25_kinf_hits_719_exact", r_kinf["alpha"] == Fraction(37, 13) and nat_kinf == (103, 102), f"k=inf: alpha=37/13, q0={r_kinf['q0']:.3f} (102/106 Nat, 103/106 Asym)"),
        ("F26_bottleneck_37_37", all(r["worst"] == (Fraction(37, 100), Fraction(37, 100)) for r in (r_k2, r_k3, r_k4, r_k6, r_k8, r_kinf)), "(0.37, 0.37) is unique uniform 66-cell bottleneck across k=2..inf"),
        ("F27_odd_fields_106_exact", len(qs_500) == 106 and sum(1 for q in qs_500 if is_prime(q)) == 94, "106 odd fields in [3,500] (94 primes + 12 prime powers)"),
        ("F28_k4_exp_ledger_37", Fraction(37, 100) + Fraction(26, 100) + Fraction(37, 400) == 1 - Fraction(37, 100) + Fraction(37, 400), "k=4 ledger: x1 + m + x2/4 == 1 - x2 + x2/4 == 289/400 at (0.37,0.37)"),
        ("F29_F3_F5_Py_vs_C99_exact", py_c_exact, "F_3, F_5 n=6 (2,2): Python == C99 exact on E_dqu, E_dtot, E_diag, and ||P_U S_1||^2"),
        ("F30_q29_unlocked_by_k4", check_power_2_nat(29, 29, r_k4["alpha"], 2)[0] and not check_power_2_nat(29, 29, r_k3["alpha"], 2)[0] and check_power_2_asym(23, r_k4["alpha"], 2), "F_29 (Nat) & F_23 (Asym): FAIL k=3 (42.655), PASS k=4 (21.376)"),
        ("F31_q25_unlocked_by_k8", not check_power_2_nat(25, 5, r_k6["alpha"], 2)[0] and check_power_2_nat(25, 5, r_k8["alpha"], 2)[0], "F_25 (q_eff=13.13): FAILS k=6 (13.279), PASSES k=8 (11.020)"),
        ("F32_strict_q0_monotone", r_kinf["alpha"] < r_k8["alpha"] < r_k6["alpha"] < r_k4["alpha"] < r_k3["alpha"] < r_k2["alpha"], "Strict monotonicity q0(inf) < q0(8) < q0(6) < q0(4) < q0(3) < 45.56 < 359.59 < q0(2)"),
    ]
    assert len(checks) >= 26
    for cname, ok, desc in checks:
        assert ok, f"Part 0 check failed: {cname} ({desc})"
        print(f"    [PASS] {cname:<30s} | {desc}")
    print(f"\n  [0A] Exact Fraction & Q(i) Checks: {len(checks)}/{len(checks)} PASS (mismatches=0)")

    # [0B] Finite-Field Exactness across F_3..F_9 (n = 6..9)
    n_ff_checks = 0
    total_mism = 0
    for n, d1, d2, Ub, Vb in [(6, 2, 2, 1, 1), (7, 3, 2, 1, 1), (8, 3, 3, 1, 1), (9, 3, 3, 2, 2)]:
        for q in (3, 5, 7, 9):
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(n - d1, n - d2, d1, d2, 4))
            A1 = rough_monic_indices(ff, sv, d1, 1)
            B1 = rough_monic_indices(ff, sv, d2, 1)
            vg1 = eng.get_vaughan_weights(q, n - d1, Ub, Vb)
            vg2 = eng.get_vaughan_weights(q, n - d2, Ub, Vb)
            tgts = [("H_nw", make_nonwild_goldbach_H(ff, n, max(d1, d2))), ("H_w", make_wild_goldbach_H(ff, n))]
            if not (n == 9 and q >= 7):
                tgts.append(("H_sq", make_sq_goldbach_H(ff, sv, n)))
            for htag, H in tgts:
                b1 = build_p_projectors(ff, d1, A1, "divH", H_div=H)
                cop = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
                if not cop:
                    continue
                pp_idx = cop[len(cop) // 2]
                zc = eval_b101_col(eng, ff, sv, vg1["w_II"], vg2["w_II"], n, d1, d2, H, A1, b1, pp_idx)
                n_ff_checks += 6
                if zc["max_erased_err"] > 1e-9:
                    total_mism += 1
                if zc["max_dom_err"] > 1e-9:
                    total_mism += 1
                if zc["max_pu_err"] > 1e-8:
                    total_mism += 1
                if zc["max_dqu_u"] > zc["Mink_cen4_qu"] + 1e-7:
                    total_mism += 1
                if zc["max_dqu_u"] > zc["Mink_raw4_qu"] + 1e-7:
                    total_mism += 1
                if zc["max_dqu_u"] > zc["Mink_cen8_qu"] + 1e-7:
                    total_mism += 1

    print(f"\n  [0B] Finite-Field Exactness across F_3..F_9 (n=6..9, H_nw, H_w, H_sq; k=4,8):")
    print(f"    * Finite-field checks: {n_ff_checks} checks, total_mism={total_mism} | {time.perf_counter() - t0:.2f}s")
    assert total_mism == 0

    return {
        "n_frac": len(checks), "n_ff": n_ff_checks, "mismatches": total_mism,
        "res_66": res_66, "qs_500": qs_500, "chi2_cen": chi2_cen, "chi2_raw": chi2_raw,
        "time": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- Forensic Spike & k=4 8-Tuple Dissection (F_3..F_{11})
# ---------------------------------------------------------------------------

def run_partA(eng: B101WickEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART A: Forensic D_{tot,P} Spike Anatomy & Single-P k=4 8-Tuple Wick Dissection Across F_3..F_{11} (n = 6..9)")
    print("=" * 144)

    configs = [
        (6, 2, 2, 1, 1, "n6_(2,2)"),
        (7, 3, 2, 1, 1, "n7_(3,2)"),
        (8, 3, 3, 1, 1, "n8_(3,3)"),
        (9, 3, 3, 2, 2, "n9_(3,3)"),
    ]

    a_rows: List[Dict[str, Any]] = []
    w_rows: List[Dict[str, Any]] = []
    moving_rows: List[Dict[str, Any]] = []

    for n, d1, d2, Ub, Vb, label in configs:
        for q in (3, 5, 7, 9, 11):
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(n - d1, n - d2, d1, d2, 4))
            A1 = rough_monic_indices(ff, sv, d1, 1)
            B1 = rough_monic_indices(ff, sv, d2, 1)
            vg1 = eng.get_vaughan_weights(q, n - d1, Ub, Vb)
            vg2 = eng.get_vaughan_weights(q, n - d2, Ub, Vb)

            H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            H_w = make_wild_goldbach_H(ff, n)
            H_alt = make_worst_smooth_H(ff, n) if n == 9 else make_sq_goldbach_H(ff, sv, n)
            alt_tag = "H*" if n == 9 else "H_sq"

            tgts = [("H_nw", H_nw), ("H_w", H_w), (alt_tag, H_alt)]
            for htag, H in tgts:
                proj_mode = "divH_coset" if htag == "H*" else "divH"
                b1 = build_p_projectors(ff, d1, A1, proj_mode, H_div=H)
                cop_cols = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
                ir_cols = [idx for idx in cop_cols if len(ff.factor_monic_distinct_degs(ff.monic_to_coeffs(d2, idx))) == 1]
                pool = ir_cols if ir_cols else cop_cols
                if not pool:
                    continue
                pp_idx = pool[0]
                n_chi = 6 if (q >= 5 and ir_cols and htag == "H_nw") else 0
                zc = eval_b101_col(eng, ff, sv, vg1["w_II"], vg2["w_II"], n, d1, d2, H, A1, b1, pp_idx, n_chi_rows=n_chi)
                a_rows.append({
                    "label": label, "n": n, "d1": d1, "d2": d2, "m": n - d1 - d2, "m2": n - d2,
                    "q": q, "tgt": htag, "zc": zc,
                })

                # Variant anatomy on H_nw (and H* for n=9 q=7,9) for q=5..11
                if q >= 5 and (htag == "H_nw" or (n == 9 and htag == "H*" and q in (7, 9))):
                    w1_abs = eng.get_weight_variant(q, n - d1, Ub, Vb, "abs")
                    w2_abs = eng.get_weight_variant(q, n - d2, Ub, Vb, "abs")
                    w2_unw = eng.get_weight_variant(q, n - d2, Ub, Vb, "unw")
                    w_rows.append({"label": label, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag, "wtag": "both_wII", "zc": zc})
                    for wtag, wa, wb in [
                        ("w1*|w2|", vg1["w_II"], w2_abs),
                        ("M(1)_unw2", vg1["w_II"], w2_unw),
                        ("|w1|*w2", w1_abs, vg2["w_II"]),
                    ]:
                        # Skip M(1) on n=9 H* to save redundant work; keep on H_nw
                        if wtag == "M(1)_unw2" and htag != "H_nw":
                            continue
                        n_c = 6 if (wtag == "w1*|w2|" and htag == "H_nw" and ir_cols) else 0
                        zw = eval_b101_col(eng, ff, sv, wa, wb, n, d1, d2, H, A1, b1, pp_idx, n_chi_rows=n_c)
                        w_rows.append({"label": label, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag, "wtag": wtag, "zc": zw})

                        if wtag == "|w1|*w2" and n == 9 and htag == "H_nw" and q in (7, 9, 11) and zw["sp_ai_tot"] >= 0:
                            sp_P = ff.monic_to_coeffs(d1, A1[zw["sp_ai_tot"]])
                            mv = inspect_moving_P_div_Q2_spike(ff, sv, vg1, vg2, n, d1, d2, H, pp_idx, sp_P)
                            moving_rows.append({"q": q, "P": sp_P, "Pp": zw["Pp"], "mxRkrtQU8": zw["mxRkrtQU8"], "mxRkrtTOT8": zw["mxRkrtTOT8"], **mv})

    # [A1] Forensic Root-Cause of D_{tot,P} Spikes (both_wII) & Moving P | Q2 Spike (|w1|*w2)
    print("\n  [A1a] Forensic Root-Cause of both_wII D_{tot,P} Spikes (F_5..F_{11}, n=6..9): Linear-Splitting H_r = q_H P' + r Killed by Q_U:")
    print(
        f"    {'cfg':9s} {'tgt':4s} {'q':>2s} | {'mnC_TOT8':>8s} {'mxR_TOT8':>8s} | "
        f"{'mnC_QU8':>7s} {'mxR_QU8':>7s} | {'||S1||2':>9s} {'||PU||2':>9s} {'||QU||2':>8s} {'b0_frac':>7s} | {'factor(H_r_spike)'}"
    )
    print("    " + "-" * 124)
    for r in a_rows:
        if r["q"] < 7 or (r["tgt"] == "H_w" and r["n"] < 9):
            continue
        zc = r["zc"]
        print(
            f"    {r['label']:9s} {r['tgt']:4s} {r['q']:2d} | "
            f"{zc['mnCenTOT8']:8.2f} {zc['mxRkrtTOT8']:8.2f} | "
            f"{zc['mnCenQU8']:7.2f} {zc['mxRkrtQU8']:7.2f} | "
            f"{zc['sp_u_norm2']:9.1f} {zc['sp_u_pu']:9.1f} {zc['sp_u_qu']:8.1f} {zc['sp_u_b0_frac']:7.3f} | "
            f"{str(zc['sp_Hr_facs'])}"
        )

    print("\n  [A1b] Forensic Moving P|Q_2 Spike in |w_1|*w_2 vs w_1*|w_2| Cleanliness (n=9 (3,3) H_nw, q=7,9,11):")
    assert len(moving_rows) == 3
    for mv in moving_rows:
        print(
            f"    q={mv['q']:2d} Pp={mv['Pp']} sp_P={mv['P']} r_bad(P)={mv['r_cand']} P|Q2={mv['hits_P_div_Q2']} | "
            f"w2 signs (+:{mv['pos_w2']}, -:{mv['neg_w2']}) | vals(both={mv['val_both']:+.2f}, w1|w2|={mv['val_w1abs2']:+.2f}, |w1|w2={mv['val_abs1w2']:+.2f}) | "
            f"mxR_QU8(|w1|w2)={mv['mxRkrtQU8']:.2f}"
        )

    # [A2] Single-P k=2,4 8-Tuple Wick Core vs Non-Wick Residual & r_eff
    print("\n  [A2] Single-P k=2,4 8-Tuple Wick Core vs Non-Wick Residual & r_eff (chi^2_1: X4/E^2=3, X8/E^4=105, cen4/E^4=60, r_eff=0.500, mnCen4=2.78):")
    print(
        f"    {'cfg':9s} {'q':>2s} {'w_mode':9s} | "
        f"{'Edqu/qm':>7s} {'Edig/Et':>7s} {'EY4/Ed4':>7s} | "
        f"{'r_effQ':>6s} {'X4/E2Q':>6s} {'X8/E4Q':>7s} {'c4/E4Q':>7s} {'|NW8|':>7s} | "
        f"{'mnC4_Q':>6s} {'mnR4_Q':>6s} {'mnC4_T':>6s} | {'2d_k4':>7s}"
    )
    print("    " + "-" * 134)
    for w in w_rows:
        if w["tgt"] != "H_nw":
            continue
        zc = w["zc"]
        print(
            f"    {w['label']:9s} {w['q']:2d} {w['wtag']:9s} | "
            f"{zc['E_dqu']/(zc['nr_cop']*zc['qm']):7.4f} {zc['E_diag']/max(1e-30, zc['E_dtot']):7.4f} {zc['EY4_Ed4']:7.3f} | "
            f"{zc['r_eff_qu']:6.3f} {zc['X4_E2_qu']:6.2f} {zc['X8_E4_qu']:7.1f} {zc['cen4_E4_qu']:7.1f} {abs(zc['NW8_qu']):7.1f} | "
            f"{zc['mnCenQU4']:6.2f} {zc['mnRawQU4']:6.2f} {zc['mnCenTOT4']:6.2f} | {zc['eff_2delta_k4']:+7.4f}"
        )

    # [A3] Character-Spectrum (IPR_chi, NoPhase8) & Analytic Upper-Bound Audit
    print("\n  [A3] Multiplicative Character Spectrum & Naive Triangle-Inequality Wall (NoPhase8 ~ phi^3, Triv(|w1||w2|)^2/E ~ q^m vs 4-Pair Diagonal):")
    print(
        f"    {'cfg':9s} {'q':>2s} {'w_mode':8s} {'phi':>5s} {'q^m':>6s} | "
        f"{'mx|Xh|^2/(E/p)':>14s} {'IPR_chi':>7s} {'NoPhase8/E^4':>12s} {'phi^3':>10s} | "
        f"{'Triv(|w1||w2|)^2/E':>18s}"
    )
    print("    " + "-" * 112)
    for w in w_rows:
        zc = w["zc"]
        if zc["IPR_chi_qu"] <= 0.0:
            continue
        phi = zc["phi"]
        print(
            f"    {w['label']:9s} {w['q']:2d} {w['wtag']:8s} {phi:5d} {zc['qm']:6.0f} | "
            f"{zc['max_Xhat2_Ephi_qu']:14.2f} {zc['IPR_chi_qu']:7.2f} {zc['NoPhase8_E4_qu']:12.2e} {float(phi**3):10.2e} | "
            f"{zc['Triv_L1_2_Equ']:18.2f}"
        )

    # [A4] Honest OLS log/log q slopes (q = 5..11) on H_nw
    print("\n  [A4] Honest OLS log(metric)/log(q) Slopes (q = 5..11, H_nw) for Single-P k=4 Wick & Bound Metrics:")
    print(
        f"    {'cfg':9s} {'w_mode':8s} | {'mnC4_Q':>7s} {'mnR4_Q':>7s} {'r_effQ':>7s} {'EY4-1':>8s} | "
        f"{'Triv/E':>7s} {'NoPh8':>8s} {'Mink4/q^':>8s} {'Edqu/qm2':>8s}"
    )
    print("    " + "-" * 96)
    ols_rows: List[Dict[str, Any]] = []
    for n, d1, d2, _, _, label in configs:
        for wtag in ("both_wII", "w1*|w2|"):
            sub = [next((w for w in w_rows if w["label"] == label and w["tgt"] == "H_nw" and w["wtag"] == wtag and w["q"] == q), None) for q in (5, 7, 9, 11)]
            if any(x is None for x in sub):
                continue
            lqs = [math.log(float(x["q"])) for x in sub]  # type: ignore[index]
            sl_c4 = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["mnCenQU4"])) for x in sub])  # type: ignore[index]
            sl_r4 = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["mnRawQU4"])) for x in sub])  # type: ignore[index]
            sl_re = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["r_eff_qu"])) for x in sub])  # type: ignore[index]
            sl_ey = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["EY4_Ed4"] - 1.0)) for x in sub])  # type: ignore[index]
            sl_tr = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["Triv_L1_2_Equ"])) for x in sub])  # type: ignore[index]
            sl_np = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["NoPhase8_E4_qu"])) for x in sub])  # type: ignore[index]
            sl_m4 = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["Mink_cen4_norm"])) for x in sub])  # type: ignore[index]
            sl_eq = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["E_dqu"] / x["zc"]["qm2"])) for x in sub])  # type: ignore[index]
            ols_rows.append({"label": label, "wtag": wtag, "sl_c4": sl_c4, "sl_ey": sl_ey, "sl_tr": sl_tr, "sl_np": sl_np})
            print(
                f"    {label:9s} {wtag:8s} | {sl_c4:+7.3f} {sl_r4:+7.3f} {sl_re:+7.3f} {sl_ey:+8.3f} | "
                f"{sl_tr:+7.3f} {sl_np:+8.3f} {sl_m4:+8.3f} {sl_eq:+8.3f}"
            )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"a_rows": a_rows, "w_rows": w_rows, "moving_rows": moving_rows, "ols_rows": ols_rows, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part B -- [3, 500] Single-P l^k_r Minkowski Bridge Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART B: [3, 500] (106 Odd Fields) Single-P l^k_r Minkowski Closure Map (66/66 Cells)")
    print("=" * 144)

    qs_500 = part0["qs_500"]
    res_66 = part0["res_66"]

    def cov_asym_nat(exp_f: Fraction) -> Tuple[int, int]:
        n_as = sum(1 for q in qs_500 if check_power_2_asym(q, exp_f, 2))
        n_nt = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), exp_f, 2)[0])
        return n_as, n_nt

    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])

    print("\n  [B1] Single-P l^k_r Minkowski Closure Without Any P1!=P2 Covariance (66/66 Symmetric (D_col, D_row)):")
    print(
        f"    {'k':>5s} {'2*delta':>8s} {'||K||F exp':>10s} {'eta_37':>8s} | "
        f"{'alpha_66':>10s} {'q0(k)':>10s} | {'[3,500] Asym':>12s} {'[3,500] Nat':>12s} | {'Status / Analytic Role'}"
    )
    print("    " + "-" * 116)

    rows_b: List[Tuple[str, Fraction, str]] = [
        ("2", Fraction(37, 200), "FAILS 359.593 (2*delta = x2/2 = 0.185; q0 = 933.604)"),
        ("3", Fraction(37, 300), "First threshold beating GL_2(5/8)=45.56 & 359.59 (q0 = 42.655)"),
        ("4", Fraction(37, 400), "PRONG B101 TARGET: 8-tuple single-P (q0 = 21.376, 94/106 Nat)"),
        ("6", Fraction(37, 600), "Unlocks F_17, F_19 (98/106 Nat, 100/106 Asym)"),
        ("8", Fraction(37, 800), "Unlocks F_25 (q_eff=13.13 > 11.02; 99/106 Nat, 101/106 Asym)"),
        ("10", Fraction(37, 1000), "Unlocks F_13 (q_eff=10.68 > 9.975; 100/106 Nat)"),
        ("inf", Fraction(0), "Limit (G2 Cov+G3): q0 = 7.191 (102/106 Nat, 103/106 Asym)"),
    ]
    for k_lbl, td, desc in rows_b:
        dl = td / 2
        fexp = Fraction(1, 2) + dl
        eta_37 = Fraction(13, 100) - dl
        worst = max(res_66, key=lambda c: min(c) / ((1 - c[0] - c[1]) / 2 - (min(c) / (2 * int(k_lbl)) if k_lbl != "inf" else Fraction(0))))
        alp = min(worst) / ((1 - worst[0] - worst[1]) / 2 - (min(worst) / (2 * int(k_lbl)) if k_lbl != "inf" else Fraction(0)))
        q0 = 2 ** float(alp)
        n_as, n_nt = cov_asym_nat(alp)
        print(
            f"    {k_lbl:>5s} {float(td):8.5f} {float(fexp):10.5f} {float(eta_37):8.5f} | "
            f"{str(alp):>10s} {q0:10.3f} | {n_as:4d}/106     {n_nt:4d}/106     | {desc}"
        )

    print(
        f"\n  [B2] Benchmarks: Earlier 2,494.99 (0/106) | k=2 Mink 933.604 (0/106) | "
        f"Pure-Betti 359.593 ({cov_betti}/106) | GL_2(5/8) 45.563 ({cov_gl2}/106, non-66)."
    )

    n9_q9 = next(r for r in partA["a_rows"] if r["label"] == "n9_(3,3)" and r["q"] == 9 and r["tgt"] == "H_nw")["zc"]
    n9_q11_w1a = next(w for w in partA["w_rows"] if w["label"] == "n9_(3,3)" and w["q"] == 11 and w["wtag"] == "w1*|w2|")["zc"]
    n9_q11_a1w = next(w for w in partA["w_rows"] if w["label"] == "n9_(3,3)" and w["q"] == 11 and w["wtag"] == "|w1|*w2")["zc"]
    print(
        f"\n  [B3] Prong B101 Analytic Synthesis:\n"
        f"    * n=9 q=9 D_{{tot,P}} spike (mxR_TOT8={n9_q9['mxRkrtTOT8']:.2f}, mnC_TOT8={n9_q9['mnCenTOT8']:.2f}): "
        f"100% caused by complete linear splitting H_r={n9_q9['sp_Hr_facs']} -> rank-1 constant spike "
        f"(P_U absorbs {100.0*n9_q9['sp_u_b0_frac']:.1f}% via b_0), killed by Q_U (mnC_QU8={n9_q9['mnCenQU8']:.2f}).\n"
        f"    * 1-sided asymmetry at n=9 q=11: w1*|w2| keeps chi^2_1 cleanliness even on D_{{tot,P}} "
        f"(mnC4={n9_q11_w1a['mnCenTOT4']:.2f}, r_eff={n9_q11_w1a['r_eff_tot']:.3f}), whereas |w1|*w2 spikes at moving P|Q2 "
        f"(mxR_QU8={n9_q11_a1w['mxRkrtQU8']:.2f}).\n"
        f"    * 8-tuple decomposition: 4-pair Q1 diagonal 105*E[Y^4] closes unconditionally via pointwise Y(q_r) <= q^m; "
        f"NonWick residual requires phase cancellation (NoPhase8 ~ phi^3, Triv(|w1||w2|)^2/E ~ q^m)."
    )

    dt = time.perf_counter() - t0
    print(f"  Part B completed cleanly in {dt:.2f}s.")
    return {"time": dt}


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 54)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: B101WickEngine, part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (64 >= 54 Probes, Frozen F_3..F_5 n<=6 -> Eval F_7..F_{11} n>=7)")
    print("=" * 144)

    train = [r for r in partA["a_rows"] if r["q"] in (3, 5) and r["n"] <= 6]
    assert len(train) >= 3
    thr_exact = 1e-6
    thr_cen4 = 2.5 * max(r["zc"]["mnCenQU4"] for r in train if r["q"] == 5)
    thr_cen8 = 2.5 * max(r["zc"]["mnCenQU8"] for r in train if r["q"] == 5)
    thr_ed_qm2 = 5.0 * max(r["zc"]["E_dqu"] / r["zc"]["qm2"] for r in train if r["q"] == 5)
    thr_reff_lo = 0.30
    thr_reff_hi = 0.85
    print(
        f"  Frozen Training Gates (F_3..F_5, n<=6): exact<={thr_exact:.1e}, "
        f"mnCenQU4<={thr_cen4:.2f}, mnCenQU8<={thr_cen8:.2f}, Edqu/qm2<={thr_ed_qm2:.4f}, r_eff in [{thr_reff_lo:.2f}, {thr_reff_hi:.2f}]"
    )

    oos = [r for r in partA["a_rows"] if r["q"] in (7, 9, 11) and r["n"] >= 7]
    assert len(oos) >= 24

    gen_leaks = 0
    for r in oos:
        zc = r["zc"]
        ok = (
            zc["max_erased_err"] <= thr_exact
            and zc["max_dom_err"] <= thr_exact
            and zc["max_pu_err"] <= thr_exact
            and zc["max_dqu_u"] <= zc["Mink_cen4_qu"] + thr_exact * max(1.0, zc["Mink_cen4_qu"])
            and zc["max_dqu_u"] <= zc["Mink_raw4_qu"] + thr_exact * max(1.0, zc["Mink_raw4_qu"])
            and zc["mnCenQU4"] <= thr_cen4
            and zc["mnCenQU8"] <= thr_cen8
            and zc["E_dqu"] / zc["qm2"] <= thr_ed_qm2
            and thr_reff_lo <= zc["r_eff_qu"] <= thr_reff_hi
        )
        if not ok:
            gen_leaks += 1
            print(f"    [GEN_LEAK] {r['label']} q={r['q']} {r['tgt']}")

    w_oos = [w for w in partA["w_rows"] if w["q"] in (7, 9, 11) and w["n"] >= 7]
    w_pass_1s = [w for w in w_oos if w["wtag"] in ("w1*|w2|", "M(1)_unw2")]
    w_fail_a1w = [w for w in w_oos if w["wtag"] == "|w1|*w2" and w["n"] == 9]
    tot_spikes = [r for r in oos if r["zc"]["mnCenTOT8"] > thr_cen8]
    chi_rows = [w for w in w_oos if w["zc"]["IPR_chi_qu"] > 0.0 and w["wtag"] in ("both_wII", "w1*|w2|")]
    assert len(w_pass_1s) >= 6 and len(w_fail_a1w) >= 3 and len(tot_spikes) >= 3 and len(chi_rows) >= 6

    probes: List[Tuple[str, str, bool, bool]] = []

    # C1 (16 probes): Single-P k=4 8-tuple Minkowski & chi^2_1 Wick closure vs NoPhase8 / Triv(|w1||w2|)^2 triangle blowup
    c1_pool = [r for r in oos if r["label"] in ("n7_(3,2)", "n8_(3,3)", "n9_(3,3)")]
    for idx in range(8):
        rec = c1_pool[(idx * 3) % len(c1_pool)]
        zc = rec["zc"]
        ok_g = (
            zc["max_dqu_u"] <= zc["Mink_cen4_qu"] + thr_exact
            and zc["mnCenQU4"] <= thr_cen4
            and thr_reff_lo <= zc["r_eff_qu"] <= thr_reff_hi
        )
        cr = chi_rows[idx % len(chi_rows)]["zc"]
        if idx % 2 == 0:
            # Fail: claiming NoPhase8 <= 1000 (actually blows up as phi^3)
            ok_b = (cr["NoPhase8_E4_qu"] <= 1000.0)
        else:
            # Fail: claiming Triv(|w1||w2|)^2 / E_qu <= 5.0 (actually grows as q^m)
            ok_b = (cr["Triv_L1_2_Equ"] <= 5.0)
        probes.append((f"C1_PASS_{rec['label']}_q{rec['q']}_{idx}", "C1", ok_g, True))
        probes.append((f"C1_FAIL_triwall_{idx}", "C1", ok_b, False))

    # C2 (16 probes): Q_U rank-1 linear-splitting killer vs D_{tot,P} spikes & PU projection identity check
    for idx in range(8):
        rec = c1_pool[(idx * 2 + 1) % len(c1_pool)]
        zc = rec["zc"]
        ok_g = (zc["mnCenQU8"] <= thr_cen8 and zc["max_pu_err"] <= thr_exact and zc["max_dom_err"] <= thr_exact)
        sp = tot_spikes[idx % len(tot_spikes)]["zc"]
        if idx % 2 == 0:
            ok_b = (sp["mnCenTOT8"] <= thr_cen8)
        else:
            # Fail: claiming H_r at spike does NOT split completely (or PU doesn't absorb majority)
            ok_b = (sp["sp_u_pu"] < 0.1 * sp["sp_u_norm2"])
        probes.append((f"C2_PASS_QU_guard_{rec['label']}_q{rec['q']}_{idx}", "C2", ok_g, True))
        probes.append((f"C2_FAIL_TOT_spike_{idx}", "C2", ok_b, False))

    # C3 (16 probes): 1-sided |w_II| asymmetry: w1*|w2| & M(1)_unw2 pass vs |w1|*w2 moving P|Q2 spike on n=9
    for idx in range(8):
        wg = w_pass_1s[idx % len(w_pass_1s)]
        wb = w_fail_a1w[idx % len(w_fail_a1w)]
        ok_g = (
            wg["zc"]["mnCenQU4"] <= thr_cen4
            and wg["zc"]["mnCenTOT4"] <= thr_cen4
            and thr_reff_lo <= wg["zc"]["r_eff_tot"] <= thr_reff_hi
        )
        ok_b = (wb["zc"]["mnCenQU4"] <= thr_cen4 and wb["zc"]["mnCenQU8"] <= thr_cen8)
        probes.append((f"C3_PASS_{wg['wtag']}_{wg['label']}_q{wg['q']}_{idx}", "C3", ok_g, True))
        probes.append((f"C3_FAIL_{wb['wtag']}_{wb['label']}_q{wb['q']}_{idx}", "C3", ok_b, False))

    # C4 (16 probes): 66-cell Minkowski thresholds k>=3 (k=4 -> 21.376) beat 45.563 vs k<=2.5 / wrong-wing fail
    res_66 = part0["res_66"]
    pass_ks = [3, 4, 5, 6, 8, 10, 12, 16]
    fail_specs = [
        (Fraction(2), False), (Fraction(2), True), (Fraction(1), False), (Fraction(5, 2), False),
        (Fraction(2), False), (Fraction(2), True), (Fraction(1), True), (Fraction(5, 2), True),
    ]
    for idx in range(8):
        kg = pass_ks[idx]
        kb, is_ww = fail_specs[idx]
        ag = max(min(c) / ((1 - c[0] - c[1]) / 2 - min(c) / (2 * kg)) for c in res_66)
        ok_g = (2 ** float(ag)) < 45.563
        if is_ww:
            ok_pos = all((1 - c[0] - c[1]) / 2 - c[1] / (2 * kb) > 0 for c in res_66)
            ab = max(min(c) / ((1 - c[0] - c[1]) / 2 - c[1] / (2 * kb)) for c in res_66) if ok_pos else 100.0
        else:
            ok_pos = all((1 - c[0] - c[1]) / 2 - min(c) / (2 * kb) > 0 for c in res_66)
            ab = max(min(c) / ((1 - c[0] - c[1]) / 2 - min(c) / (2 * kb)) for c in res_66) if ok_pos else 100.0
        ok_b = (2 ** float(ab)) < 45.563
        probes.append((f"C4_PASS_k{kg}_{idx}", "C4", ok_g, True))
        probes.append((f"C4_FAIL_k{float(kb):.1f}_{'ww' if is_ww else 'sym'}_{idx}", "C4", ok_b, False))

    assert len(probes) == 64
    leaks = 0
    by_fam: Dict[str, List[int]] = {"C1": [0, 0], "C2": [0, 0], "C3": [0, 0], "C4": [0, 0]}
    for pname, fam, pred, exp_val in probes:
        by_fam[fam][1] += 1
        if pred == exp_val:
            by_fam[fam][0] += 1
        else:
            leaks += 1
            print(f"    [LEAK] {pname}: pred={pred}, exp={exp_val}")

    print("\n  [C-Summary] OOS Red-Team Held-Out Falsification Breakdown:")
    for fam, desc in [
        ("C1", "(k=4 Wick & TriWall) 8-tuple closure vs NoPhase8 / TrivL1"),
        ("C2", "(Q_U Rank-1 Guard) D_{QU,P} clean vs D_{tot,P} split spike"),
        ("C3", "(1-Sided |w_II|) w1*|w2| & M(1) clean vs |w1|*w2 P|Q2 spike"),
        ("C4", "(66-Cell q0) k>=3 (k=4->21.38) < 45.56 vs k<=2.5 / ww"),
    ]:
        ok_n, tot_n = by_fam[fam]
        print(f"    [{fam}] {desc:<60s} -> {ok_n:2d}/{tot_n:2d} ({100.0 * ok_n / tot_n:5.1f}%)")

    det_pct = 100.0 * (len(probes) - leaks) / len(probes)
    dt = time.perf_counter() - t0
    print(f"  TOTAL OOS Probes: {len(probes) - leaks}/{len(probes)} ({det_pct:.1f}%), leaks={leaks}, genuine_OOS_leaks={gen_leaks} | {dt:.2f}s")
    assert leaks == 0 and gen_leaks == 0
    return {"caught": len(probes) - leaks, "total": len(probes), "det_pct": det_pct, "leaks": leaks, "gen_leaks": gen_leaks, "time": dt}


def main() -> None:
    t_all = time.perf_counter()
    print("=" * 144)
    print("exp226_allcase_2poly_DQU_singleP_k4_8tuple_Wick_spike_and_w1abs2_closure.py | Author: nap")
    print("Plan B Prong B101: Analytic Single-P 4th-Moment (k=4 -> q0=21.38) & w1*|w2| 8-Tuple r-Moment Dissection")
    print("=" * 144)

    eng = B101WickEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        run_partB(p0, pA)
        pC = run_partC_redteam(eng, p0, pA)
    finally:
        eng.close()

    dt_all = time.perf_counter() - t_all
    print("\n" + "=" * 144)
    print(
        f"EXP226 SUMMARY | runtime={dt_all:.2f}s | "
        f"Part0: {p0['n_frac']} Frac/Q(i) + {p0['n_ff']:,} FF checks (mism={p0['mismatches']}) | "
        f"PartC: {pC['caught']}/{pC['total']} ({pC['det_pct']:.1f}%, leaks={pC['leaks']}, gen_leaks={pC['gen_leaks']})"
    )
    print("=" * 144)


if __name__ == "__main__":
    main()
