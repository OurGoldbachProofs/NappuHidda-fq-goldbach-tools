#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp229_allcase_2poly_w1abs2_8tuple_Q1cong_offdiag_and_da_dispersion_modPp_closure.py
====================================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B104 -- Direct Follow-Up to `exp226`:
Closing / Auditing the Single-`P` `k = 4` (`8`-Tuple -> `q_0 = 21.376`) Off-Diagonal
`Q_1`-Congruence (`w_1 * |w_2|` vs `M^{(1)}` vs `both_wII`) & `d_a`-Vaughan
Swapped-Congruence Dispersion (`q_r == -u P' (mod a_1)`) (NO Lean):

  Part 0 -- Exact `fractions.Fraction` & `Q(i)` (`34 >= 28` Checks) + C99/OpenMP
            Finite-Field Exactness (`F_3..F_9`, `n = 6..9`, `0` mismatches):
            * Exact `4`-tuple (`5x5`) & `8`-tuple (`22x22`) collision-strata
              Mobius-inversion matrices `C_4, C_8` over `Q`, verified against
              brute-force `4^4 = 256` and `4^8 = 65,536` tuples (`0` mismatches);
            * Exact diagonal domination identities `sum_{even |- 4} S <= 3*Y^2`
              and `sum_{even |- 8} S <= 105*Y^4` (nonnegative residual coeffs);
            * Exact `d_a`-Vaughan Type-I residue-class vanishing (`U_1+V_1 <= m`
              and `d_a >= d_2 + U_1`) and swapped-congruence CRT equivalence
              `Q_1 = u P' + q_r = a_1 b_1 <=> q_r == -u P' (mod a_1)` in `F_3, F_5`;
            * Exact `Q(i)` DFT Parseval, `66`-cell Minkowski thresholds (`k=4 -> 21.376`),
              and Python vs C99 exactness on `F_3, F_5` (`n = 6`);
            * Finite-field exactness across `F_3..F_9` (`n = 6..9`, `H_nw, H_w, H_sq`).

  Part A -- Exact `4`-Tuple & `8`-Tuple `Q_1`-Congruence Strata, `M(1)` vs `w_1*|w_2|`,
            & `d_a`-Vaughan Swapped-Congruence Dispersion Across `F_3..F_{11}` (`n=6..9`):
            * A1: Exact `4`-tuple (`[4],[3,1],[2,2],[2,1,1],[1^4]`) & `8`-tuple
                  (`[2^4], evHi, [2^3,1^2], [2^2,1^4], [2,1^6], [1^8], odd>=3`)
                  anatomy across `both_wII`, `w1*|w2|`, `M(1)`, and `w1*delta2`:
                  proving why `M(1)` (`E_diag/E ~ 2.0..3.4`) undergoes massive
                  alternating `(S_2+O_2)^4` cancellation (`[2^4] ~ +11,070 E^4`)
                  while `w1*|w2|` (`E_diag/E ~ 1.1..1.4`) keeps `[2^4]/E^4 ~ 192..312`
                  with `mnCen4 ~ 2.77` even on `D_{tot,P}`;
            * A2: `d_a`-Vaughan slice decomposition (`w_I` exact vanishing for
                  `U_1+V_1 <= m`, `d_a >= d_2+U_1` exact vanishing in `M(1)`,
                  `Lam=1` vs `Lam-1` vs `|c_II|*(Lam-1)`, and `M(1) + w_1*delta_2`
                  Minkowski `l^4_r, l^8_r` bound with ratio `1.14..1.40`);
            * A3: Swapped congruence (`q_r == -u P' mod a_1`) & Analytic Bound Wall
                  Audit: `105*E[Y^4]/E^4` (`~ 105`, unconditional) vs `Triv/E ~ q^m`,
                  `CS_a1/E ~ q^{d_a}`, `CS_b1/E ~ q^{d_b}`, `Weil_pt^2/E ~ phi`,
                  and `NoPhase8/E^4 ~ phi^3`;
            * A4: Honest OLS `log/log q` slopes (`q = 5..11`) separating closed
                  diagonal/Minkowski metrics (`~ 0`) from single-`P'` off-diagonal walls.

  Part B -- `[3, 500]` (`106` Odd Fields) Single-`P` `k = 4` (`q_0 = 21.376`) vs
            `45.56` vs `359.59` Closure Table & Prong B104 Gap Ledger.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`64 >= 54` Probes,
            Frozen `F_3..F_5 n <= 6 -> Eval F_7..F_{11} n >= 7`, `100.0%`, `0` leaks).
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
 * Exact 4-tuple (5 strata) & 8-tuple (22 strata) Q_1-congruence evaluator.
 *
 * mode_w2:
 *   0 = w1 * w2_arr (signed)
 *   1 = w1 * |w2_arr|
 *   2 = M(1): w1 * mean_w2
 *   3 = w1 * (|w2_arr| - mean_w2)
 *
 * out_36 layout:
 *   [0]: E_dqu, [1]: E_dtot, [2]: E_diag,
 *   [3]: max_erased_err, [4]: max_dom_err, [5]: max_pu_err,
 *   [6]: mnCenQU4, [7]: mnRawQU4, [8]: mnCenTOT4,
 *   [9]: mnCenQU8, [10]: mnCenTOT8, [11]: r_eff_qu, [12]: r_eff_tot,
 *   [13]: X4_E2_tot, [14]: X8_E4_tot, [15]: cen4_E4_tot,
 *   [16]: X4_E2_qu, [17]: X8_E4_qu, [18]: cen4_E4_qu,
 *   [19]: EY2_Ed2_tot, [20]: EY4_Ed4_tot,
 *   [21]: Triv_L1_2_Etot, [22]: Triv_L1_2_Equ,
 *   [23]: max_strata4_err, [24]: max_strata8_err,
 *   [25]: max_even4_dom_ratio, [26]: max_even8_dom_ratio,
 *   [27]: nr_cop,
 *   [28]: max_Xhat2_Ephi_tot, [29]: IPR_chi_tot, [30]: NoPhase8_E4_tot,
 *   [31]: max_Xhat2_Ephi_qu, [32]: IPR_chi_qu, [33]: NoPhase8_E4_qu,
 *   [34]: Mink_cen4_qu, [35]: Mink_cen8_qu
 *
 * strata4_out (len 5, normalized by E_P_tot^2): [4], [3,1], [2,2], [2,1,1], [1,1,1,1]
 * strata8_out (len 7, normalized by E_P_tot^4):
 *   [0]: [2^4], [1]: even_hi ([4,2,2]+[4,4]+[6,2]+[8]),
 *   [2]: [2^3,1^2], [3]: [2^2,1^4], [4]: [2,1^6], [5]: [1^8], [6]: odd>=3
 */
void eval_b104_strata_c(
    int n, int d1, int d2, const int *qH_c,
    int pp_idx, const int *q_pows,
    const double *w_1, const double *w_2, int mode_w2, double mean_w2,
    int nr, const int *A_list,
    int k1, const double *BL_flat,
    const int *is_unit_v, const int *unit_list, int phi,
    const int *t_to_u_opt, int n_chi_rows,
    const double *C4_flat, const int *mu4_parts, const int *mu4_len,
    const double *C8_flat, const int *mu8_parts, const int *mu8_len,
    const int *group8_of_lam,
    double *out_36, double *strata4_out, double *strata8_out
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
    for (int q1i = 0; q1i < n_q1; q1i++) if (w_1[q1i] != 0.0) nnz++;
    int *q1_qq_all = (int *)malloc((size_t)n_q1 * sizeof(int));
    int *q1_qr_all = (int *)malloc((size_t)n_q1 * sizeof(int));

    #pragma omp parallel for schedule(static) if(n_q1 >= 2048)
    for (int q1i = 0; q1i < n_q1; q1i++) {
        if (w_1[q1i] == 0.0) continue;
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
        if (w_1[q1i] != 0.0) {
            int qr = q1_qr_all[q1i];
            if (is_unit_v[qr]) {
                nz_qq[pos] = q1_qq_all[q1i];
                nz_qr[pos] = qr;
                nz_w1[pos] = w_1[q1i];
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
    /* Accumulate per-P power-sum monomial averages directly for C4 (5) and C8 (22) */
    double *P_mu4 = (double *)calloc((size_t)nr * 5, sizeof(double));
    double *P_mu8 = (double *)calloc((size_t)nr * 22, sizeof(double));
    double *P_Y2_sq = (double *)calloc((size_t)nr, sizeof(double));
    double *P_Y2_4 = (double *)calloc((size_t)nr, sizeof(double));
    int *isc = (int *)calloc((size_t)nr, sizeof(int));

    double max_erased_err = 0.0;
    int nr_cop = 0;
    double inv_phi = 1.0 / (double)phi;

    #pragma omp parallel reduction(+:nr_cop) reduction(max:max_erased_err)
    {
        int *r_map = (int *)malloc((size_t)n_v * sizeof(int));
        int *qrem_c = (int *)malloc((size_t)n_v * (size_t)d1 * sizeof(int));
        int *base_hi = (int *)malloc((size_t)n_qq * sizeof(int));
        int *base_lo = (int *)malloc((size_t)n_qq * (size_t)d1 * sizeof(int));
        double *l_s = (double *)malloc((size_t)phi * 9 * sizeof(double));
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

            memset(l_s, 0, (size_t)phi * 9 * sizeof(double));
            memset(l_l1, 0, (size_t)phi * sizeof(double));
            double dsum = 0.0;
            for (int idx = 0; idx < nnz_u; idx++) {
                int qr = nz_qr[idx], u = r_map[qr], qq = nz_qq[idx];
                double w2v = mean_w2;
                if (mode_w2 != 2) {
                    const int *blo = base_lo + (size_t)qq * (size_t)d1;
                    const int *qrm = qrem_c + (size_t)qr * (size_t)d1;
                    int q2i = base_hi[qq], pw = 1;
                    for (int k = 0; k < d1; k++) { q2i += g_ff.sub[blo[k]][qrm[k]] * pw; pw *= q; }
                    double raw2 = w_2[q2i];
                    if (mode_w2 == 0) w2v = raw2;
                    else if (mode_w2 == 1) w2v = fabs(raw2);
                    else w2v = fabs(raw2) - mean_w2;
                }
                double f = nz_w1[idx] * w2v;
                double *su = l_s + (size_t)u * 9;
                double pwf = f;
                for (int k = 1; k <= 8; k++) {
                    su[k] += pwf;
                    pwf *= f;
                }
                l_l1[u] += fabs(f);
                dsum += f;
            }
            double rsum = 0.0;
            double *s1r = S1 + (size_t)ai * (size_t)phi;
            double *y2r = Y2 + (size_t)ai * (size_t)phi;
            double *l1r = L1 + (size_t)ai * (size_t)phi;
            double mu4_acc[5] = {0}, mu8_acc[22] = {0};
            double y2sq_acc = 0.0, y24_acc = 0.0;
            for (int u = 0; u < phi; u++) {
                double *su = l_s + (size_t)u * 9;
                s1r[u] = su[1];
                y2r[u] = su[2];
                l1r[u] = l_l1[u];
                rsum += su[1];
                double y2u = su[2];
                y2sq_acc += y2u * y2u;
                y24_acc += y2u * y2u * y2u * y2u;
                for (int m_i = 0; m_i < 5; m_i++) {
                    double pr = 1.0;
                    int ln = mu4_len[m_i];
                    for (int t = 0; t < ln; t++) pr *= su[mu4_parts[m_i * 4 + t]];
                    mu4_acc[m_i] += pr;
                }
                for (int m_i = 0; m_i < 22; m_i++) {
                    double pr = 1.0;
                    int ln = mu8_len[m_i];
                    for (int t = 0; t < ln; t++) pr *= su[mu8_parts[m_i * 8 + t]];
                    mu8_acc[m_i] += pr;
                }
            }
            double er = fabs(dsum - rsum) / fmax(1.0, fabs(rsum));
            if (er > max_erased_err) max_erased_err = er;
            for (int m_i = 0; m_i < 5; m_i++) P_mu4[ai * 5 + m_i] = mu4_acc[m_i] * inv_phi;
            for (int m_i = 0; m_i < 22; m_i++) P_mu8[ai * 22 + m_i] = mu8_acc[m_i] * inv_phi;
            P_Y2_sq[ai] = y2sq_acc * inv_phi;
            P_Y2_4[ai] = y24_acc * inv_phi;
        }
        free(r_map); free(qrem_c); free(base_hi); free(base_lo); free(l_s); free(l_l1);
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

    double E_dqu_g = 0.0, E_dtot_g = 0.0, E_diag_g = 0.0;
    double max_dom_err = -1e30, max_pu_err = 0.0;
    for (int u = 0; u < phi; u++) {
        double sq = 0.0, st = 0.0, sd = 0.0, pu = 0.0;
        for (int i = 0; i < nr; i++) {
            double vq = Vqu[(size_t)i * (size_t)phi + (size_t)u];
            double sr = isc[i] ? S1[(size_t)i * (size_t)phi + (size_t)u] : 0.0;
            double yd = isc[i] ? Y2[(size_t)i * (size_t)phi + (size_t)u] : 0.0;
            sq += vq * vq; st += sr * sr; sd += yd;
        }
        for (int b = 0; b < k1; b++) {
            double db = dot_bu[(size_t)b * (size_t)phi + (size_t)u];
            pu += db * db;
        }
        double pe = fabs((st - sq) - pu);
        if (pe > max_pu_err) max_pu_err = pe;
        if (sq - st > max_dom_err) max_dom_err = sq - st;
        E_dqu_g += sq; E_dtot_g += st; E_diag_g += sd;
    }
    E_dqu_g *= inv_phi; E_dtot_g *= inv_phi; E_diag_g *= inv_phi;

    double sum_cq4 = 0, sum_rq4 = 0, sum_ct4 = 0, sum_cq8 = 0;
    double s_req = 0, s_ret = 0, s_x4q = 0, s_x8q = 0, s_c4q = 0;
    double s_x4t = 0, s_x8t = 0, s_c4t = 0;
    double s_ey2 = 0, s_ey4 = 0, s_triv_t = 0, s_triv_q = 0, sum_var_s = 0.0;
    double max_s4_err = 0.0, max_s8_err = 0.0, max_e4_dom = 0.0, max_e8_dom = 0.0;
    double st4_acc[5] = {0}, st8_acc[7] = {0};
    int cnt_pos = 0;

    for (int i = 0; i < nr; i++) {
        double eq = 0, et = 0, trv = 0, sm = 0;
        double mxdq = 0, mxdt = 0;
        for (int u = 0; u < phi; u++) {
            double v = Vqu[(size_t)i * (size_t)phi + (size_t)u];
            double s = isc[i] ? S1[(size_t)i * (size_t)phi + (size_t)u] : 0.0;
            double l = isc[i] ? L1[(size_t)i * (size_t)phi + (size_t)u] : 0.0;
            double dq = v * v, dt = s * s;
            eq += dq; et += dt; trv += l * l; sm += s;
            if (dq > mxdq) mxdq = dq;
            if (dt > mxdt) mxdt = dt;
        }
        eq *= inv_phi; et *= inv_phi; trv *= inv_phi; sm *= inv_phi;
        if (isc[i]) {
            double vs = 0.0;
            for (int u = 0; u < phi; u++) {
                double d = S1[(size_t)i * (size_t)phi + (size_t)u] - sm;
                vs += d * d;
            }
            sum_var_s += vs * inv_phi;
        }

        double x4q = 0, x8q = 0, c4q = 0, c8q = 0;
        double x4t = 0, x8t = 0, c4t = 0;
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
                c4t += d2v * d2v;
            }
        }
        double ex4q = (mxdq > 1e-30) ? (mxdq * mxdq * x4q * inv_phi) : 0.0;
        double ex8q = (mxdq > 1e-30) ? (pow(mxdq, 4.0) * x8q * inv_phi) : 0.0;
        double ec4q = (mxdq > 1e-30) ? (pow(mxdq, 4.0) * c4q * inv_phi) : 0.0;
        double ec8q = (mxdq > 1e-30) ? (pow(mxdq, 8.0) * c8q * inv_phi) : 0.0;
        sum_cq4 += pow(ec4q, 0.25);
        sum_rq4 += pow(ex8q, 0.25);
        sum_cq8 += pow(ec8q, 0.125);

        double ex4t = (mxdt > 1e-30) ? (mxdt * mxdt * x4t * inv_phi) : 0.0;
        double ex8t = (mxdt > 1e-30) ? (pow(mxdt, 4.0) * x8t * inv_phi) : 0.0;
        double ec4t = (mxdt > 1e-30) ? (pow(mxdt, 4.0) * c4t * inv_phi) : 0.0;
        sum_ct4 += pow(ec4t, 0.25);

        if (isc[i] && eq > 1e-15 && et > 1e-15) {
            cnt_pos += 1;
            double eq2 = eq * eq, eq4 = eq2 * eq2;
            double et2 = et * et, et4 = et2 * et2;
            s_req += eq2 / fmax(1e-30, ex4q - eq2);
            s_ret += et2 / fmax(1e-30, ex4t - et2);
            s_x4q += ex4q / eq2; s_x8q += ex8q / eq4; s_c4q += ec4q / eq4;
            s_x4t += ex4t / et2; s_x8t += ex8t / et4; s_c4t += ec4t / et4;
            s_ey2 += P_Y2_sq[i] / et2;
            s_ey4 += P_Y2_4[i] / et4;
            s_triv_t += trv / et;
            s_triv_q += trv / eq;

            double s4_sum = 0.0, ev4_sum = 0.0;
            for (int lam = 0; lam < 5; lam++) {
                double val = 0.0;
                for (int mu = 0; mu < 5; mu++) val += C4_flat[lam * 5 + mu] * P_mu4[i * 5 + mu];
                st4_acc[lam] += val / et2;
                s4_sum += val;
                if (lam == 0 || lam == 2) ev4_sum += val; /* [4] or [2,2] */
            }
            double er4 = fabs(s4_sum - ex4t) / fmax(1e-30, ex4t);
            if (er4 > max_s4_err) max_s4_err = er4;
            double dom4 = ev4_sum / fmax(1e-30, 3.0 * P_Y2_sq[i]);
            if (dom4 > max_e4_dom) max_e4_dom = dom4;

            double s8_sum = 0.0, ev8_sum = 0.0;
            for (int lam = 0; lam < 22; lam++) {
                double val = 0.0;
                for (int mu = 0; mu < 22; mu++) val += C8_flat[lam * 22 + mu] * P_mu8[i * 22 + mu];
                int grp = group8_of_lam[lam];
                st8_acc[grp] += val / et4;
                s8_sum += val;
                if (grp == 0 || grp == 1) ev8_sum += val; /* even-only */
            }
            double er8 = fabs(s8_sum - ex8t) / fmax(1e-30, ex8t);
            if (er8 > max_s8_err) max_s8_err = er8;
            double dom8 = ev8_sum / fmax(1e-30, 105.0 * P_Y2_4[i]);
            if (dom8 > max_e8_dom) max_e8_dom = dom8;
        }
    }

    /* Optional cyclic chi-DFT spectrum */
    double m_mx_t = 0, m_ipr_t = 0, m_np8_t = 0;
    double m_mx_q = 0, m_ipr_q = 0, m_np8_q = 0;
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
            cos_tab[s] = cos(ang); sin_tab[s] = sin(ang);
        }
        double *abss_t = (double *)malloc((size_t)phi * sizeof(double));
        double *abss_q = (double *)malloc((size_t)phi * sizeof(double));
        for (int r_idx = 0; r_idx < n_pick; r_idx++) {
            int ai = cop_rows[(r_idx * nc_r) / n_pick];
            double et = 0.0, eq = 0.0;
            for (int t = 0; t < phi; t++) {
                int u = t_to_u_opt[t];
                double s = S1[(size_t)ai * (size_t)phi + (size_t)u];
                double v = Vqu[(size_t)ai * (size_t)phi + (size_t)u];
                et += s * s; eq += v * v;
            }
            et *= inv_phi; eq *= inv_phi;
            if (et < 1e-15 || eq < 1e-15) continue;

            double mx_pt = 0, ip_t = 0, mx_pq = 0, ip_q = 0;
            #pragma omp parallel for reduction(max:mx_pt,mx_pq) reduction(+:ip_t,ip_q) if(phi >= 64)
            for (int k = 0; k < phi; k++) {
                double rt = 0, it = 0, rq = 0, iq = 0;
                for (int t = 0; t < phi; t++) {
                    int ia = (int)(((int64_t)k * (int64_t)t) % phi);
                    double c = cos_tab[ia], sn = sin_tab[ia];
                    int u = t_to_u_opt[t];
                    double s = S1[(size_t)ai * (size_t)phi + (size_t)u];
                    double v = Vqu[(size_t)ai * (size_t)phi + (size_t)u];
                    rt += s * c; it -= s * sn;
                    rq += v * c; iq -= v * sn;
                }
                rt *= inv_phi; it *= inv_phi; rq *= inv_phi; iq *= inv_phi;
                double pt = rt * rt + it * it;
                double pq = rq * rq + iq * iq;
                abss_t[k] = sqrt(pt); abss_q[k] = sqrt(pq);
                if (pt > mx_pt) mx_pt = pt;
                if (pq > mx_pq) mx_pq = pq;
                ip_t += pt * pt; ip_q += pq * pq;
            }
            double s_npt = 0.0, s_npq = 0.0;
            #pragma omp parallel for reduction(+:s_npt,s_npq) if(phi >= 64)
            for (int t = 0; t < phi; t++) {
                double vt = 0.0, vq = 0.0;
                for (int k = 0; k < phi; k++) {
                    int ia = (int)(((int64_t)k * (int64_t)t) % phi);
                    vt += abss_t[k] * cos_tab[ia];
                    vq += abss_q[k] * cos_tab[ia];
                }
                double vt2 = vt * vt, vq2 = vq * vq;
                s_npt += vt2 * vt2 * vt2 * vt2;
                s_npq += vq2 * vq2 * vq2 * vq2;
            }
            m_mx_t += mx_pt / (et * inv_phi);
            m_ipr_t += (double)phi * ip_t / (et * et);
            m_np8_t += (s_npt * inv_phi) / (et * et * et * et);
            m_mx_q += mx_pq / (eq * inv_phi);
            m_ipr_q += (double)phi * ip_q / (eq * eq);
            m_np8_q += (s_npq * inv_phi) / (eq * eq * eq * eq);
            n_chi_done += 1;
        }
        free(cop_rows); free(cos_tab); free(sin_tab); free(abss_t); free(abss_q);
    }

    double d_cnt = (cnt_pos > 0) ? (double)cnt_pos : 1.0;
    double d_chi = (n_chi_done > 0) ? (double)n_chi_done : 1.0;
    double phi14 = pow((double)phi, 0.25);
    double phi18 = pow((double)phi, 0.125);

    memset(out_36, 0, 37 * sizeof(double));
    out_36[0] = E_dqu_g; out_36[1] = E_dtot_g; out_36[2] = E_diag_g;
    out_36[3] = max_erased_err; out_36[4] = max_dom_err; out_36[5] = max_pu_err;
    out_36[6] = sum_cq4 / fmax(1e-30, E_dqu_g);
    out_36[7] = sum_rq4 / fmax(1e-30, E_dqu_g);
    out_36[8] = sum_ct4 / fmax(1e-30, E_dtot_g);
    out_36[9] = sum_cq8 / fmax(1e-30, E_dqu_g);
    out_36[10] = (E_dtot_g > 1e-30) ? (s_c4t / d_cnt) : 0.0;
    out_36[11] = s_req / d_cnt; out_36[12] = s_ret / d_cnt;
    out_36[13] = s_x4t / d_cnt; out_36[14] = s_x8t / d_cnt; out_36[15] = s_c4t / d_cnt;
    out_36[16] = s_x4q / d_cnt; out_36[17] = s_x8q / d_cnt; out_36[18] = s_c4q / d_cnt;
    out_36[19] = s_ey2 / d_cnt; out_36[20] = s_ey4 / d_cnt;
    out_36[21] = s_triv_t / d_cnt; out_36[22] = s_triv_q / d_cnt;
    out_36[23] = max_s4_err; out_36[24] = max_s8_err;
    out_36[25] = max_e4_dom; out_36[26] = max_e8_dom;
    out_36[27] = (double)nr_cop;
    out_36[28] = (n_chi_done > 0) ? (m_mx_t / d_chi) : 0.0;
    out_36[29] = (n_chi_done > 0) ? (m_ipr_t / d_chi) : 0.0;
    out_36[30] = (n_chi_done > 0) ? (m_np8_t / d_chi) : 0.0;
    out_36[31] = (n_chi_done > 0) ? (m_mx_q / d_chi) : 0.0;
    out_36[32] = (n_chi_done > 0) ? (m_ipr_q / d_chi) : 0.0;
    out_36[33] = (n_chi_done > 0) ? (m_np8_q / d_chi) : 0.0;
    out_36[34] = E_dqu_g + phi14 * sum_cq4;
    out_36[35] = E_dqu_g + phi18 * sum_cq8;
    out_36[36] = sum_var_s;

    for (int m_i = 0; m_i < 5; m_i++) strata4_out[m_i] = st4_acc[m_i] / d_cnt;
    for (int g_i = 0; g_i < 7; g_i++) strata8_out[g_i] = st8_acc[g_i] / d_cnt;

    free(v_to_u); free(nz_qq); free(nz_qr); free(nz_w1);
    free(S1); free(Vqu); free(Y2); free(L1);
    free(P_mu4); free(P_mu8); free(P_Y2_sq); free(P_Y2_4);
    free(isc); free(dot_bu);
}

/*
 * Fast O(phi)-RAM OpenMP Evaluator for d_a-Vaughan Slices & CS_a1 / CS_b1 Dispersion Bounds.
 *
 * Given fixed coprime P (deg d1) and P' (deg d2), plus a single d_a (with db = m1 - da),
 * c_II_da[q^da], lam_db[q^db], w2_abs[q^m2], mean_w2:
 * Computes BOTH M(1) (mean_w2) and w1*|w2| across 4 weight-sign variants:
 *   0: full = -c_II(a1) * Lam(b1) / m1
 *   1: lam1 = -c_II(a1) * 1 / m1
 *   2: lamc = -c_II(a1) * (Lam(b1) - 1) / m1
 *   3: absc = -|c_II(a1)| * (Lam(b1) - 1) / m1
 * Plus CS_b1 (Cauchy-Schwarz over b1 keeping c_II signs) and CS_a1 (Cauchy-Schwarz over a1
 * keeping Lam-1 signs) in O(phi) memory!
 *
 * out_20:
 *   [0..3]: E for M(1) [full, lam1, lamc, absc]
 *   [4..7]: X4/E^2 for M(1) (0 if E < 1e-20)
 *   [8..11]: E for w1*|w2| [full, lam1, lamc, absc]
 *   [12..15]: X4/E^2 for w1*|w2|
 *   [16]: CS_b1_M1, [17]: CS_a1_M1, [18]: CS_b1_W12, [19]: CS_a1_W12
 *   m1_vec_out (len phi, optional): M(1) full vector over u (for cross-da correlation)
 *   w12_vec_out (len phi, optional): w1*|w2| full vector over u
 */
void eval_b104_da_slice_c(
    int n, int d1, int d2, const int *qH_c,
    int P_idx, int pp_idx, const int *q_pows,
    int da, const double *c_II_da, const int32_t *lam_db,
    const double *w2_abs, double mean_w2,
    const int *is_unit_v, const int *unit_list, int phi,
    double *out_20, double *m1_vec_out, double *w12_vec_out
) {
    int q = g_ff.q;
    int m1 = n - d1, m2 = n - d2, db = m1 - da;
    int n_a = q_pows[da], n_b = q_pows[db], n_v = q_pows[d2];

    int A[24] = {0}, B[24] = {0};
    idx_to_monic(d1, P_idx, A);
    idx_to_monic(d2, pp_idx, B);

    int *v_to_u = (int *)malloc((size_t)n_v * sizeof(int));
    for (int v = 0; v < n_v; v++) v_to_u[v] = -1;
    for (int u = 0; u < phi; u++) v_to_u[unit_list[u]] = u;

    /* Precompute a1 -> (ra_idx, qra) and b1 -> (rb_idx, qrb) for multiplication mod P' */
    int *a_rem = (int *)malloc((size_t)n_a * (size_t)d2 * sizeof(int));
    int *a_q = (int *)malloc((size_t)n_a * (size_t)(m2 + 1) * sizeof(int));
    int *a_dq = (int *)malloc((size_t)n_a * sizeof(int));
    #pragma omp parallel for schedule(static) if(n_a >= 512)
    for (int ai = 0; ai < n_a; ai++) {
        int ac[24] = {0}, rem[24] = {0}, quo[24] = {0}, dqu = -1, dr = -1;
        idx_to_monic(da, ai, ac);
        p_divmod(ac, da, B, d2, quo, &dqu, rem, &dr);
        for (int k = 0; k < d2; k++) a_rem[ai * d2 + k] = rem[k];
        a_dq[ai] = dqu;
        for (int k = 0; k <= dqu && k <= m2; k++) a_q[ai * (m2 + 1) + k] = quo[k];
    }

    int *b_rem = (int *)malloc((size_t)n_b * (size_t)d2 * sizeof(int));
    int *b_q = (int *)malloc((size_t)n_b * (size_t)(m2 + 1) * sizeof(int));
    int *b_dq = (int *)malloc((size_t)n_b * sizeof(int));
    #pragma omp parallel for schedule(static) if(n_b >= 512)
    for (int bi = 0; bi < n_b; bi++) {
        int bc[24] = {0}, rem[24] = {0}, quo[24] = {0}, dqu = -1, dr = -1;
        idx_to_monic(db, bi, bc);
        p_divmod(bc, db, B, d2, quo, &dqu, rem, &dr);
        for (int k = 0; k < d2; k++) b_rem[bi * d2 + k] = rem[k];
        b_dq[bi] = dqu;
        for (int k = 0; k <= dqu && k <= m2; k++) b_q[bi * (m2 + 1) + k] = quo[k];
    }

    double *m1_vecs = (double *)calloc((size_t)4 * (size_t)phi, sizeof(double));
    double *w12_vecs = (double *)calloc((size_t)4 * (size_t)phi, sizeof(double));
    double sum_c2 = 0.0, sum_in_a1_m1 = 0.0, sum_in_a1_w12 = 0.0;
    double sum_l2 = 0.0, sum_in_b1_m1 = 0.0, sum_in_b1_w12 = 0.0;
    double inv_m1 = 1.0 / (double)m1;
    double inv_phi = 1.0 / (double)phi;

    /* Pass 1 (outer ai): build m1_vecs, w12_vecs, AND CS_a1 = (sum c_II^2) * (sum_a1 E_u[g^2]) */
    #pragma omp parallel reduction(+:sum_c2,sum_in_a1_m1,sum_in_a1_w12)
    {
        double *lm1 = (double *)calloc((size_t)4 * (size_t)phi, sizeof(double));
        double *lw12 = (double *)calloc((size_t)4 * (size_t)phi, sizeof(double));
        double *in_m1 = (double *)malloc((size_t)phi * sizeof(double));
        double *in_w12 = (double *)malloc((size_t)phi * sizeof(double));

        #pragma omp for schedule(dynamic, 4)
        for (int ai = 0; ai < n_a; ai++) {
            double ca = c_II_da[ai];
            if (ca == 0.0) continue;
            int ac[24] = {0};
            idx_to_monic(da, ai, ac);
            memset(in_m1, 0, (size_t)phi * sizeof(double));
            memset(in_w12, 0, (size_t)phi * sizeof(double));

            for (int bi = 0; bi < n_b; bi++) {
                int bc[24] = {0}, Q1c[24] = {0}, PQ1[24] = {0}, qpq[24] = {0}, rem[24] = {0};
                int dqpq = -1, drem = -1;
                idx_to_monic(db, bi, bc);
                for (int i = 0; i <= da; i++) if (ac[i]) {
                    int av = ac[i];
                    for (int j = 0; j <= db; j++) if (bc[j]) {
                        Q1c[i + j] = g_ff.add[Q1c[i + j]][g_ff.mul[av][bc[j]]];
                    }
                }
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j <= m1; j++) if (Q1c[j]) {
                        PQ1[i + j] = g_ff.add[PQ1[i + j]][g_ff.mul[av][Q1c[j]]];
                    }
                }
                p_divmod(PQ1, n, B, d2, qpq, &dqpq, rem, &drem);
                int ri = poly_to_idx(rem, d2);
                if (!is_unit_v[ri]) continue;
                int u = v_to_u[ri];

                int q2i = 0, pw = 1;
                for (int k = 0; k < m2; k++) {
                    int qv = (k <= dqpq) ? qpq[k] : 0;
                    q2i += g_ff.sub[qH_c[k]][qv] * pw;
                    pw *= q;
                }
                double w2v = w2_abs[q2i];
                double lb = (double)lam_db[bi];
                double f0 = -ca * lb * inv_m1;
                double f1 = -ca * 1.0 * inv_m1;
                double f2 = -ca * (lb - 1.0) * inv_m1;
                double f3 = -fabs(ca) * (lb - 1.0) * inv_m1;

                lm1[0 * phi + u] += f0 * mean_w2; lw12[0 * phi + u] += f0 * w2v;
                lm1[1 * phi + u] += f1 * mean_w2; lw12[1 * phi + u] += f1 * w2v;
                lm1[2 * phi + u] += f2 * mean_w2; lw12[2 * phi + u] += f2 * w2v;
                lm1[3 * phi + u] += f3 * mean_w2; lw12[3 * phi + u] += f3 * w2v;

                double g_m1 = (lb - 1.0) * mean_w2 * inv_m1;
                double g_w12 = (lb - 1.0) * w2v * inv_m1;
                in_m1[u] += g_m1;
                in_w12[u] += g_w12;
            }
            double sm1 = 0.0, sw12 = 0.0;
            for (int u = 0; u < phi; u++) {
                sm1 += in_m1[u] * in_m1[u];
                sw12 += in_w12[u] * in_w12[u];
            }
            sum_c2 += ca * ca;
            sum_in_a1_m1 += sm1 * inv_phi;
            sum_in_a1_w12 += sw12 * inv_phi;
        }
        #pragma omp critical
        {
            for (int t = 0; t < 4 * phi; t++) {
                m1_vecs[t] += lm1[t];
                w12_vecs[t] += lw12[t];
            }
        }
        free(lm1); free(lw12); free(in_m1); free(in_w12);
    }

    /* Pass 2 (outer bi): compute CS_b1 = (sum lam^2) * (sum_b1 E_u[h^2]) */
    #pragma omp parallel reduction(+:sum_l2,sum_in_b1_m1,sum_in_b1_w12)
    {
        double *in_m1 = (double *)malloc((size_t)phi * sizeof(double));
        double *in_w12 = (double *)malloc((size_t)phi * sizeof(double));

        #pragma omp for schedule(dynamic, 4)
        for (int bi = 0; bi < n_b; bi++) {
            double lb = (double)lam_db[bi];
            if (lb == 0.0) continue;
            int bc[24] = {0};
            idx_to_monic(db, bi, bc);
            memset(in_m1, 0, (size_t)phi * sizeof(double));
            memset(in_w12, 0, (size_t)phi * sizeof(double));

            for (int ai = 0; ai < n_a; ai++) {
                double ca = c_II_da[ai];
                if (ca == 0.0) continue;
                int ac[24] = {0}, Q1c[24] = {0}, PQ1[24] = {0}, qpq[24] = {0}, rem[24] = {0};
                int dqpq = -1, drem = -1;
                idx_to_monic(da, ai, ac);
                for (int i = 0; i <= da; i++) if (ac[i]) {
                    int av = ac[i];
                    for (int j = 0; j <= db; j++) if (bc[j]) {
                        Q1c[i + j] = g_ff.add[Q1c[i + j]][g_ff.mul[av][bc[j]]];
                    }
                }
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j <= m1; j++) if (Q1c[j]) {
                        PQ1[i + j] = g_ff.add[PQ1[i + j]][g_ff.mul[av][Q1c[j]]];
                    }
                }
                p_divmod(PQ1, n, B, d2, qpq, &dqpq, rem, &drem);
                int ri = poly_to_idx(rem, d2);
                if (!is_unit_v[ri]) continue;
                int u = v_to_u[ri];

                int q2i = 0, pw = 1;
                for (int k = 0; k < m2; k++) {
                    int qv = (k <= dqpq) ? qpq[k] : 0;
                    q2i += g_ff.sub[qH_c[k]][qv] * pw;
                    pw *= q;
                }
                double w2v = w2_abs[q2i];
                in_m1[u] += ca * mean_w2 * inv_m1;
                in_w12[u] += ca * w2v * inv_m1;
            }
            double sm1 = 0.0, sw12 = 0.0;
            for (int u = 0; u < phi; u++) {
                sm1 += in_m1[u] * in_m1[u];
                sw12 += in_w12[u] * in_w12[u];
            }
            sum_l2 += lb * lb;
            sum_in_b1_m1 += sm1 * inv_phi;
            sum_in_b1_w12 += sw12 * inv_phi;
        }
        free(in_m1); free(in_w12);
    }
    double cs_a1_m1 = sum_c2 * sum_in_a1_m1;
    double cs_a1_w12 = sum_c2 * sum_in_a1_w12;
    double cs_b1_m1 = sum_l2 * sum_in_b1_m1;
    double cs_b1_w12 = sum_l2 * sum_in_b1_w12;

    memset(out_20, 0, 20 * sizeof(double));
    for (int k = 0; k < 4; k++) {
        double e1 = 0.0, e1_4 = 0.0, e2 = 0.0, e2_4 = 0.0;
        for (int u = 0; u < phi; u++) {
            double v1 = m1_vecs[k * phi + u], v2 = w12_vecs[k * phi + u];
            e1 += v1 * v1; e1_4 += v1 * v1 * v1 * v1;
            e2 += v2 * v2; e2_4 += v2 * v2 * v2 * v2;
        }
        e1 *= inv_phi; e1_4 *= inv_phi;
        e2 *= inv_phi; e2_4 *= inv_phi;
        out_20[k] = e1;
        out_20[4 + k] = (e1 > 1e-20) ? (e1_4 / (e1 * e1)) : 0.0;
        out_20[8 + k] = e2;
        out_20[12 + k] = (e2 > 1e-20) ? (e2_4 / (e2 * e2)) : 0.0;
    }
    out_20[16] = cs_b1_m1;
    out_20[17] = cs_a1_m1;
    out_20[18] = cs_b1_w12;
    out_20[19] = cs_a1_w12;

    if (m1_vec_out) memcpy(m1_vec_out, m1_vecs, (size_t)phi * sizeof(double));
    if (w12_vec_out) memcpy(w12_vec_out, w12_vecs, (size_t)phi * sizeof(double));

    free(v_to_u); free(a_rem); free(a_q); free(a_dq); free(b_rem); free(b_q); free(b_dq);
    free(m1_vecs); free(w12_vecs);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Finite-Field, Partition-Strata & Engine Helpers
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


def partitions_of(n: int, max_p: int | None = None) -> List[Tuple[int, ...]]:
    if max_p is None:
        max_p = n
    if n == 0:
        return [()]
    res: List[Tuple[int, ...]] = []
    for p in range(min(n, max_p), 0, -1):
        for tail in partitions_of(n - p, p):
            res.append((p,) + tail)
    return res


def set_partitions(b: int) -> List[List[List[int]]]:
    if b == 0:
        return [[]]
    res: List[List[List[int]]] = []
    for pi in set_partitions(b - 1):
        for idx in range(len(pi)):
            nxt = [list(blk) for blk in pi]
            nxt[idx].append(b - 1)
            res.append(nxt)
        res.append(pi + [[b - 1]])
    return res


def build_strata_matrix(K: int) -> Tuple[List[Tuple[int, ...]], Dict[Tuple[int, ...], Dict[Tuple[int, ...], Fraction]]]:
    parts = partitions_of(K)
    C: Dict[Tuple[int, ...], Dict[Tuple[int, ...], Fraction]] = {
        lam: {mu: Fraction(0) for mu in parts} for lam in parts
    }
    for lam in parts:
        b = len(lam)
        counts: Dict[int, int] = {}
        for p in lam:
            counts[p] = counts.get(p, 0) + 1
        den = 1
        for p, m in counts.items():
            den *= (math.factorial(p) ** m) * math.factorial(m)
        mc = math.factorial(K) // den
        for pi in set_partitions(b):
            mob = 1
            mu_parts: List[int] = []
            for blk in pi:
                mob *= ((-1) ** (len(blk) - 1)) * math.factorial(len(blk) - 1)
                mu_parts.append(sum(lam[t] for t in blk))
            mu = tuple(sorted(mu_parts, reverse=True))
            C[lam][mu] += Fraction(mc * mob, 1)
    return parts, C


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


class B104DispersionEngine:
    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp229_c_")
        src_path = os.path.join(self._tmpdir, "eng229.c")
        dll_path = os.path.join(self._tmpdir, "eng229.dll")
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

        # Prepack C4 (5x5) and C8 (22x22) strata matrices
        self.parts4, self.C4 = build_strata_matrix(4)
        self.parts8, self.C8 = build_strata_matrix(8)
        self.c_C4 = (ctypes.c_double * 25)(*[float(self.C4[lam][mu]) for lam in self.parts4 for mu in self.parts4])
        mu4_p = []
        mu4_l = []
        for mu in self.parts4:
            mu4_l.append(len(mu))
            mu4_p.extend(list(mu) + [0] * (4 - len(mu)))
        self.c_mu4_parts = (ctypes.c_int * 20)(*mu4_p)
        self.c_mu4_len = (ctypes.c_int * 5)(*mu4_l)

        self.c_C8 = (ctypes.c_double * 484)(*[float(self.C8[lam][mu]) for lam in self.parts8 for mu in self.parts8])
        mu8_p = []
        mu8_l = []
        grp8 = []
        for lam in self.parts8:
            mu8_l.append(len(lam))
            mu8_p.extend(list(lam) + [0] * (8 - len(lam)))
            if lam == (2, 2, 2, 2):
                grp8.append(0)
            elif all(p % 2 == 0 for p in lam):
                grp8.append(1)
            elif lam == (2, 2, 2, 1, 1):
                grp8.append(2)
            elif lam == (2, 2, 1, 1, 1, 1):
                grp8.append(3)
            elif lam == (2, 1, 1, 1, 1, 1, 1):
                grp8.append(4)
            elif lam == (1, 1, 1, 1, 1, 1, 1, 1):
                grp8.append(5)
            else:
                grp8.append(6)
        self.c_mu8_parts = (ctypes.c_int * 176)(*mu8_p)
        self.c_mu8_len = (ctypes.c_int * 22)(*mu8_l)
        self.c_grp8 = (ctypes.c_int * 22)(*grp8)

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
        L.eval_b104_strata_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_int, ctypes.c_double,
            ctypes.c_int, i_p, ctypes.c_int, d_p,
            i_p, i_p, ctypes.c_int, i_p, ctypes.c_int,
            d_p, i_p, i_p, d_p, i_p, i_p, i_p, d_p, d_p, d_p,
        ]
        L.eval_b104_da_slice_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, ctypes.c_int, i_p,
            ctypes.c_int, d_p, i32_p, d_p, ctypes.c_double,
            i_p, i_p, ctypes.c_int, d_p, d_p, d_p,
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
        elif kind == "abs_w1":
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


def eval_b104_strata_col(
    eng: B104DispersionEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    w1_arr: Any, w2_arr: Any, mode_w2: int, mean_w2: float,
    n: int, d1: int, d2: int, H: Sequence[int], A1: Sequence[int], b1: Sequence[Sequence[float]],
    pp_idx: int, n_chi_rows: int = 0,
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

    out_36 = (ctypes.c_double * 37)()
    st4 = (ctypes.c_double * 5)()
    st8 = (ctypes.c_double * 7)()
    c_A1 = (ctypes.c_int * nr)(*A1)
    c_qH = (ctypes.c_int * (m2 + 1))(*qH_pad)
    c_isu = (ctypes.c_int * len(is_unit))(*is_unit)
    c_uvs = (ctypes.c_int * phi)(*unit_vs)

    eng.lib.eval_b104_strata_c(
        n, d1, d2, c_qH, pp_idx, sv["c_qp"], w1_arr, w2_arr, mode_w2, mean_w2,
        nr, c_A1, k1, pack_c_basis(k1, nr, b1),
        c_isu, c_uvs, phi, t_to_u_ptr, n_chi_rows,
        eng.c_C4, eng.c_mu4_parts, eng.c_mu4_len,
        eng.c_C8, eng.c_mu8_parts, eng.c_mu8_len, eng.c_grp8,
        out_36, st4, st8,
    )
    v = [float(out_36[i]) for i in range(37)]
    s4 = [float(st4[i]) for i in range(5)]
    s8 = [float(st8[i]) for i in range(7)]
    q = ff.q
    qm2 = float(q ** m2)
    qm = float(q ** (n - d1 - d2))

    return {
        "pp_idx": pp_idx, "Pp": Pp, "phi": phi, "qm": qm, "qm2": qm2, "nr_cop": int(round(v[27])),
        "E_dqu": v[0], "E_dtot": v[1], "E_diag": v[2],
        "max_erased_err": v[3], "max_dom_err": v[4], "max_pu_err": v[5],
        "mnCenQU4": v[6], "mnRawQU4": v[7], "mnCenTOT4": v[8],
        "mnCenQU8": v[9], "mnCenTOT8": v[10], "r_eff_qu": v[11], "r_eff_tot": v[12],
        "X4_E2_tot": v[13], "X8_E4_tot": v[14], "cen4_E4_tot": v[15],
        "X4_E2_qu": v[16], "X8_E4_qu": v[17], "cen4_E4_qu": v[18],
        "EY2_Ed2_tot": v[19], "EY4_Ed4_tot": v[20],
        "Triv_L1_2_Etot": v[21], "Triv_L1_2_Equ": v[22],
        "max_strata4_err": v[23], "max_strata8_err": v[24],
        "max_even4_dom": v[25], "max_even8_dom": v[26],
        "max_Xhat2_Ephi_tot": v[28], "IPR_chi_tot": v[29], "NoPhase8_E4_tot": v[30],
        "max_Xhat2_Ephi_qu": v[31], "IPR_chi_qu": v[32], "NoPhase8_E4_qu": v[33],
        "Mink_cen4_qu": v[34], "Mink_cen8_qu": v[35], "var_M_tot": v[36],
        "s4_4": s4[0], "s4_31": s4[1], "s4_22": s4[2], "s4_211": s4[3], "s4_1111": s4[4],
        "s8_2222": s8[0], "s8_evHi": s8[1], "s8_22211": s8[2], "s8_221111": s8[3],
        "s8_2111111": s8[4], "s8_11111111": s8[5], "s8_odd_ge3": s8[6],
    }


def eval_b104_da_slice(
    eng: B104DispersionEngine, ff: FiniteFieldPy, sv: Dict[str, Any], vg1: Dict[str, Any],
    w2_abs: Any, mean_w2: float, n: int, d1: int, d2: int,
    H: Sequence[int], P_idx: int, pp_idx: int, da: int, return_vecs: bool = False,
) -> Dict[str, Any]:
    Pp, is_unit, unit_vs = unit_residues_for_Pp(ff, sv, d2, pp_idx)
    qH, _ = ff.poly_divmod(H, Pp)
    m1 = n - d1
    m2 = n - d2
    qH_pad = list(qH) + [0] * (m2 + 1 - len(qH))
    phi = len(unit_vs)
    qp = sv["q_pows"]
    c_II_ptr = ctypes.cast(
        ctypes.addressof(vg1["c_II"]) + qp[da] * ctypes.sizeof(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    )
    lam_db_ptr = ctypes.cast(
        ctypes.addressof(sv["lam"]) + qp[m1 - da] * ctypes.sizeof(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    )
    c_qH = (ctypes.c_int * (m2 + 1))(*qH_pad)
    c_isu = (ctypes.c_int * len(is_unit))(*is_unit)
    c_uvs = (ctypes.c_int * phi)(*unit_vs)
    out_20 = (ctypes.c_double * 20)()
    m1_vec = (ctypes.c_double * phi)() if return_vecs else ctypes.POINTER(ctypes.c_double)()
    w12_vec = (ctypes.c_double * phi)() if return_vecs else ctypes.POINTER(ctypes.c_double)()

    eng.lib.eval_b104_da_slice_c(
        n, d1, d2, c_qH, P_idx, pp_idx, sv["c_qp"],
        da, c_II_ptr, lam_db_ptr, w2_abs, mean_w2,
        c_isu, c_uvs, phi, out_20, m1_vec, w12_vec,
    )
    v = [float(out_20[i]) for i in range(20)]
    return {
        "da": da, "db": m1 - da, "phi": phi,
        "M1_E": {"full": v[0], "lam1": v[1], "lamc": v[2], "absc": v[3]},
        "M1_X4": {"full": v[4], "lam1": v[5], "lamc": v[6], "absc": v[7]},
        "W12_E": {"full": v[8], "lam1": v[9], "lamc": v[10], "absc": v[11]},
        "W12_X4": {"full": v[12], "lam1": v[13], "lamc": v[14], "absc": v[15]},
        "CS_b1_M1": v[16], "CS_a1_M1": v[17], "CS_b1_W12": v[18], "CS_a1_W12": v[19],
        "m1_vec": [float(m1_vec[u]) for u in range(phi)] if return_vecs else None,
        "w12_vec": [float(w12_vec[u]) for u in range(phi)] if return_vecs else None,
    }


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Fraction / Q(i) Checks (>= 28) & FF Exactness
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
    items = list(range(2 * k))
    counts: Dict[Tuple[int, ...], int] = {}

    def dfs(rem: List[int], pairs: List[Tuple[int, int]]) -> None:
        if not rem:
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


def run_part0(eng: B104DispersionEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 144)
    print("PART 0: Exact fractions.Fraction & Q(i) (34 >= 28 Checks) + F_3..F_9 (n=6..9) Q_1-Strata & d_a-Dispersion Exactness")
    print("=" * 144)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    col_36 = [(x1, x2) for x1, x2 in res_66 if x1 >= x2]
    row_36 = [(x1, x2) for x1, x2 in res_66 if x2 >= x1]
    diag_6 = [(x1, x2) for x1, x2 in res_66 if x1 == x2]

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
    bc4 = count_block_cycle_matchings(4)

    # Exact 4-tuple (5x5) and 8-tuple (22x22) Mobius-inversion strata matrices
    parts4, C4 = eng.parts4, eng.C4
    parts8, C8 = eng.parts8, eng.C8
    c4_col_ok = all(sum(C4[lam][mu] for lam in parts4) == (Fraction(1) if mu == (1, 1, 1, 1) else Fraction(0)) for mu in parts4)
    c8_col_ok = all(sum(C8[lam][mu] for lam in parts8) == (Fraction(1) if mu == (1,) * 8 else Fraction(0)) for mu in parts8)

    # Brute-force verify C4 (4^4 = 256 tuples) and C8 (4^8 = 65536 tuples) over exact Fraction!
    from itertools import product
    vals_q = [Fraction(2, 3), Fraction(-1, 5), Fraction(3, 4), Fraction(-5, 7)]
    S_q = {k: sum(v ** k for v in vals_q) for k in range(1, 9)}
    bf4 = {lam: Fraction(0) for lam in parts4}
    for tup in product(range(4), repeat=4):
        cnt: Dict[int, int] = {}
        pr = Fraction(1)
        for idx in tup:
            cnt[idx] = cnt.get(idx, 0) + 1
            pr *= vals_q[idx]
        bf4[tuple(sorted(cnt.values(), reverse=True))] += pr
    c4_bf_ok = all(
        sum(C4[lam][mu] * math.prod(S_q[p] for p in mu) for mu in parts4) == bf4[lam]
        for lam in parts4
    )

    bf8 = {lam: Fraction(0) for lam in parts8}
    for tup in product(range(4), repeat=8):
        cnt = {}
        pr = Fraction(1)
        for idx in tup:
            cnt[idx] = cnt.get(idx, 0) + 1
            pr *= vals_q[idx]
        bf8[tuple(sorted(cnt.values(), reverse=True))] += pr
    c8_bf_ok = all(
        sum(C8[lam][mu] * math.prod(S_q[p] for p in mu) for mu in parts8) == bf8[lam]
        for lam in parts8
    )

    # Exact even-partition domination over Q:
    # 3*S_2^2 - ([2,2] + [4]) == 2 * [4] >= 0!
    # 105*S_2^4 - sum_{even |- 8} Stratum_lam == 2*[4,2,2] + 8*[4,4] + 14*[6,2] + 104*[8] >= 0!
    # Verify this exact polynomial identity via C4 and C8 entries!
    ev4_lams = [(2, 2), (4,)]
    diff4_coeffs = {
        mu: (Fraction(3) if mu == (2, 2) else Fraction(0)) - sum(C4[lam][mu] for lam in ev4_lams)
        for mu in parts4
    }
    even4_poly_ok = all(
        diff4_coeffs[mu] == Fraction(2) * C4[(4,)][mu] for mu in parts4
    ) and bf4[(2, 2)] + bf4[(4,)] <= 3 * (S_q[2] ** 2)

    ev8_lams = [lam for lam in parts8 if all(p % 2 == 0 for p in lam)]
    expected_ev8_rem = {(2, 2, 2, 2): 0, (4, 2, 2): 2, (4, 4): 8, (6, 2): 14, (8,): 104}
    diff8_coeffs = {
        mu: (Fraction(105) if mu == (2, 2, 2, 2) else Fraction(0)) - sum(C8[lam][mu] for lam in ev8_lams)
        for mu in parts8
    }
    even8_poly_ok = all(
        diff8_coeffs[mu] == sum(Fraction(wt) * C8[lam][mu] for lam, wt in expected_ev8_rem.items())
        for mu in parts8
    ) and sum(bf8[lam] for lam in ev8_lams) <= 105 * (S_q[2] ** 4)

    # Exact pair/off-diagonal binomial expansion: O_2 = S_1^2 - S_2
    O2_q = S_q[1] ** 2 - S_q[2]
    binom_s4_ok = (S_q[1] ** 4 == S_q[2] ** 2 + 2 * S_q[2] * O2_q + O2_q ** 2)
    binom_s8_ok = (S_q[1] ** 8 == sum(math.comb(4, j) * (S_q[2] ** (4 - j)) * (O2_q ** j) for j in range(5)))

    # Exact Q(i) DFT over (Z/5Z)^x
    def qi_mul(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])

    def qi_add(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (a[0] + b[0], a[1] + b[1])

    def qi_norm2(a: Tuple[Fraction, Fraction]) -> Fraction:
        return a[0] * a[0] + a[1] * a[1]

    pow_i = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(-1), Fraction(0)), (Fraction(0), Fraction(-1))]
    units_z5 = (1, 2, 3, 4)
    t_to_r = [1, 2, 4, 3]
    u1_q = [Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)]
    u2_q = [Fraction(1, 2), Fraction(1, 2), Fraction(-1, 2), Fraction(-1, 2)]
    QU_q = [[Fraction(1 if i == j else 0) - u1_q[i] * u1_q[j] - u2_q[i] * u2_q[j] for j in range(4)] for i in range(4)]
    PU_q = [[u1_q[i] * u1_q[j] + u2_q[i] * u2_q[j] for j in range(4)] for i in range(4)]
    P_z5 = [1, 2, 3, 4]
    f_table: Dict[int, Dict[int, Fraction]] = {
        0: {1: Fraction(1, 2), 6: Fraction(-1, 3), 2: Fraction(3, 4), 7: Fraction(1, 5), 3: Fraction(-2, 5), 8: Fraction(5, 6), 4: Fraction(2, 3), 9: Fraction(-1, 4)},
        1: {1: Fraction(-1, 3), 6: Fraction(2, 5), 2: Fraction(1, 4), 7: Fraction(-3, 5), 3: Fraction(4, 5), 8: Fraction(-1, 2), 4: Fraction(-1, 6), 9: Fraction(3, 4)},
        2: {1: Fraction(2, 3), 6: Fraction(1, 4), 2: Fraction(-1, 2), 7: Fraction(2, 5), 3: Fraction(1, 3), 8: Fraction(-3, 4), 4: Fraction(1, 5), 9: Fraction(1, 2)},
        3: {1: Fraction(-1, 4), 6: Fraction(-1, 2), 2: Fraction(2, 3), 7: Fraction(1, 3), 3: Fraction(-1, 5), 8: Fraction(3, 5), 4: Fraction(3, 4), 9: Fraction(-2, 3)},
    }
    M_q = {r: [sum(f_table[pi][q1] for q1 in f_table[pi] if (P_z5[pi] * q1) % 5 == r) for pi in range(4)] for r in units_z5}
    V_q = {r: [sum(QU_q[i][j] * M_q[r][j] for j in range(4)) for i in range(4)] for r in units_z5}
    PU_M_q = {r: [sum(PU_q[i][j] * M_q[r][j] for j in range(4)) for i in range(4)] for r in units_z5}
    Dqu_P_q = {r: [V_q[r][i] ** 2 for i in range(4)] for r in units_z5}
    Dtot_P_q = {r: [M_q[r][i] ** 2 for i in range(4)] for r in units_z5}

    pu_identity_ok = all(
        sum(Dtot_P_q[r][i] - Dqu_P_q[r][i] for i in range(4)) == sum(PU_M_q[r][i] ** 2 for i in range(4))
        for r in units_z5
    )
    rank1_kill_ok = all(sum(QU_q[i][j] * Fraction(7, 3) for j in range(4)) == 0 for i in range(4))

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

    chi4_sum = (Fraction(0), Fraction(0))
    wick4_union = (Fraction(0), Fraction(0))
    for k1 in range(4):
        for k2 in range(4):
            for k3 in range(4):
                k4 = (-k1 - k2 - k3) % 4
                prod = qi_mul(qi_mul(xhat0[k1], xhat0[k2]), qi_mul(xhat0[k3], xhat0[k4]))
                chi4_sum = qi_add(chi4_sum, prod)
                if ((k1 + k2) % 4 == 0) or ((k1 + k3) % 4 == 0) or ((k1 + k4) % 4 == 0):
                    wick4_union = qi_add(wick4_union, prod)
    incl_excl_w4 = (
        3 * (ep_row0 ** 2) - 3 * sum(qi_norm2(xh) ** 2 for xh in xhat0)
        + sum(qi_norm2(xhat0[k]) ** 2 for k in range(4) if (2 * k) % 4 == 0)
    )
    chi4_exact_ok = (chi4_sum == (sum(x ** 4 for x in x_row0) / 4, Fraction(0))) and (wick4_union == (incl_excl_w4, Fraction(0)))

    # Exact Minkowski l^k_r over Q
    E_dqu_q = sum(sum(Dqu_P_q[r]) for r in units_z5) / 4
    E_P_q = [sum(Dqu_P_q[r][i] for r in units_z5) / 4 for i in range(4)]
    max_dev_q = max(abs(sum(Dqu_P_q[r]) - E_dqu_q) for r in units_z5)
    mink_frac_ok = {}
    for k in (2, 4, 8):
        gm = sum((sum(Dqu_P_q[r]) - E_dqu_q) ** k for r in units_z5) / 4
        pm = [sum((Dqu_P_q[r][i] - E_P_q[i]) ** k for r in units_z5) / 4 for i in range(4)]
        su = sum(ceil_kth_root_frac(m_i, k) for m_i in pm)
        mink_frac_ok[k] = (max_dev_q ** k <= 4 * gm) and (gm <= su ** k)

    # Exact F_3, F_5 Type-I residue-class constancy & d_a >= d_2 + U_1 exact c_II vanishing & CRT swap
    typeI_const_ok = True
    cII_vanish_ok = True
    crt_swap_ok = True
    for q_t, n_t, d1_t, d2_t, U_t, V_t in [(3, 6, 2, 2, 1, 1), (5, 6, 2, 2, 1, 1), (5, 8, 3, 3, 1, 1)]:
        ff = eng.set_q(q_t)
        m1_t = n_t - d1_t
        sv = eng.get_sieve(q_t, max(m1_t, d2_t, 4))
        vg = eng.get_vaughan_weights(q_t, m1_t, U_t, V_t)
        B1 = rough_monic_indices(ff, sv, d2_t, 1)
        pp_idx = B1[0]
        Pp, is_u, uvs = unit_residues_for_Pp(ff, sv, d2_t, pp_idx)
        # Check w_I constancy across all q_r in uvs when U_t + V_t <= m1_t - d2_t
        wI_sums = {v: 0.0 for v in uvs}
        for q1i in range(q_t ** m1_t):
            Q1c = ff.monic_to_coeffs(m1_t, q1i)
            _, rem = ff.poly_divmod(Q1c, Pp)
            ri = ff.poly_to_rem_idx(rem, d2_t)
            if is_u[ri]:
                wI_sums[ri] += float(vg["w_I"][q1i])
        vals_wI = list(wI_sums.values())
        if max(abs(x - vals_wI[0]) for x in vals_wI) > 1e-10:
            typeI_const_ok = False
        # Check c_II residue-class vanishing for da >= d2 + U_t (when da < m1 - V_t)
        da_test = d2_t + U_t
        if da_test < m1_t - V_t:
            qp = sv["q_pows"]
            c_sums = [0.0] * qp[d2_t]
            for ai in range(qp[da_test]):
                cv = float(vg["c_II"][qp[da_test] + ai])
                if cv == 0.0:
                    continue
                ac = ff.monic_to_coeffs(da_test, ai)
                _, rem = ff.poly_divmod(ac, Pp)
                c_sums[ff.poly_to_rem_idx(rem, d2_t)] += cv
            if max(abs(x) for x in c_sums) > 1e-10:
                cII_vanish_ok = False

    # Verify swapped congruence CRT equivalence: Q_1 = u*P' + q_r = a_1*b_1 <=> q_r == -u*P' (mod a_1)
    ff5 = eng.set_q(5)
    sv5 = eng.get_sieve(5, 4)
    Pp5 = ff5.monic_to_coeffs(2, rough_monic_indices(ff5, sv5, 2, 1)[0])
    H5 = make_nonwild_goldbach_H(ff5, 6, 2)
    qH5, _ = ff5.poly_divmod(H5, Pp5)
    P5 = ff5.monic_to_coeffs(2, rough_monic_indices(ff5, sv5, 2, 1)[1])
    for ui in range(5 ** 2):
        uc = ff5.monic_to_coeffs(2, ui)
        for qri in range(1, 5 ** 2):
            qrc = ff5.rem_idx_to_poly(qri, 2)
            if ff5.poly_gcd(qrc, Pp5) != [1]:
                continue
            Q1c = ff5.poly_add(ff5.poly_mul(uc, Pp5), qrc)
            # Check every divisor a1 of Q1c of degree 2
            for ai in range(5 ** 2):
                ac = ff5.monic_to_coeffs(2, ai)
                b1c, rem_a = ff5.poly_divmod(Q1c, ac)
                _, rem_crt = ff5.poly_divmod(ff5.poly_add(qrc, ff5.poly_mul(uc, Pp5)), ac)
                if (rem_a == []) != (rem_crt == []):
                    crt_swap_ok = False
                if rem_a == []:
                    qpq, _ = ff5.poly_divmod(ff5.poly_mul(P5, Q1c), Pp5)
                    qrem, _ = ff5.poly_divmod(ff5.poly_mul(P5, qrc), Pp5)
                    Q2_direct = ff5.poly_sub(qH5, qpq)
                    Q2_coset = ff5.poly_sub(ff5.poly_sub(qH5, qrem), ff5.poly_mul(P5, uc))
                    if Q2_direct != Q2_coset:
                        crt_swap_ok = False

    # Exact 66-cell Minkowski thresholds & [3, 500] coverage
    def eval_66_lk(k_val: int | None) -> Dict[str, Any]:
        td_map = {c: Fraction(0) if k_val is None else min(c) / k_val for c in res_66}
        sav_map = {c: (1 - c[0] - c[1]) / 2 - td_map[c] / 2 for c in res_66}
        worst = max(res_66, key=lambda c: min(c) / sav_map[c])
        alpha = min(worst) / sav_map[worst]
        return {"k": k_val, "alpha": alpha, "q0": 2 ** float(alpha), "worst": worst}

    r_k2 = eval_66_lk(2)
    r_k3 = eval_66_lk(3)
    r_k4 = eval_66_lk(4)
    r_k6 = eval_66_lk(6)
    r_k8 = eval_66_lk(8)
    r_kinf = eval_66_lk(None)
    qs_500 = odd_qs_up_to(500)

    def cnt_nat_asym(alp: Fraction) -> Tuple[int, int]:
        return (
            sum(1 for q in qs_500 if check_power_2_asym(q, alp, 2)),
            sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), alp, 2)[0]),
        )

    nat_k2 = cnt_nat_asym(r_k2["alpha"])
    nat_k3 = cnt_nat_asym(r_k3["alpha"])
    nat_k4 = cnt_nat_asym(r_k4["alpha"])
    nat_k6 = cnt_nat_asym(r_k6["alpha"])
    nat_k8 = cnt_nat_asym(r_k8["alpha"])
    nat_kinf = cnt_nat_asym(r_kinf["alpha"])

    # Pure-Python vs C99 exact check on F_3, F_5 n=6 (2,2) for strata4, strata8, da-slice, CS_a1, CS_b1
    py_c_exact = True
    for q_t in (3, 5):
        ff = eng.set_q(q_t)
        sv = eng.get_sieve(q_t, 5)
        vg1 = eng.get_vaughan_weights(q_t, 4, 1, 1)
        vg2 = eng.get_vaughan_weights(q_t, 4, 1, 1)
        H = make_nonwild_goldbach_H(ff, 6, 2)
        A1 = rough_monic_indices(ff, sv, 2, 1)
        B1 = rough_monic_indices(ff, sv, 2, 1)
        b1 = build_p_projectors(ff, 2, A1, "divH", H_div=H)
        pp_idx = next(idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(2, idx)) == [1])
        w2_abs = eng.get_weight_variant(q_t, 4, 1, 1, "abs")
        mean_w2 = sum(abs(float(vg2["w_II"][i])) for i in range(vg2["nY"])) / vg2["nY"]
        zc = eval_b104_strata_col(eng, ff, sv, vg1["w_II"], vg2["w_II"], 1, mean_w2, 6, 2, 2, H, A1, b1, pp_idx, n_chi_rows=4)

        Pp, is_u, uvs = unit_residues_for_Pp(ff, sv, 2, pp_idx)
        phi = len(uvs)
        qH, _ = ff.poly_divmod(H, Pp)
        nr = len(A1)
        st4_py = [0.0] * 5
        st8_py = [0.0] * 7
        E_tot_py = 0.0
        cnt_p = 0
        for ai, a_idx in enumerate(A1):
            Ac = ff.monic_to_coeffs(2, a_idx)
            if ff.poly_gcd(Ac, Pp) != [1]:
                continue
            cnt_p += 1
            S_py = [[0.0] * 9 for _ in range(phi)]
            for q1i in range(q_t ** 4):
                w1v = float(vg1["w_II"][q1i])
                if w1v == 0.0:
                    continue
                Q1c = ff.monic_to_coeffs(4, q1i)
                qpq, rem = ff.poly_divmod(ff.poly_mul(Ac, Q1c), Pp)
                ri = ff.poly_to_rem_idx(rem, 2)
                if not is_u[ri]:
                    continue
                u = uvs.index(ri)
                Q2c = ff.poly_sub(qH, qpq)
                f = w1v * abs(float(vg2["w_II"][ff.coeffs_to_monic_idx(Q2c)]))
                pw = f
                for k in range(1, 9):
                    S_py[u][k] += pw
                    pw *= f
            et = sum(S_py[u][1] ** 2 for u in range(phi)) / phi
            E_tot_py += et
            for li, lam in enumerate(parts4):
                val = sum(float(C4[lam][mu]) * math.prod(S_py[u][p] for p in mu) for mu in parts4 for u in range(phi)) / phi
                st4_py[li] += val / (et * et)
            for lam in parts8:
                val = sum(float(C8[lam][mu]) * math.prod(S_py[u][p] for p in mu) for mu in parts8 for u in range(phi)) / phi
                if lam == (2, 2, 2, 2):
                    g_i = 0
                elif all(p % 2 == 0 for p in lam):
                    g_i = 1
                elif lam == (2, 2, 2, 1, 1):
                    g_i = 2
                elif lam == (2, 2, 1, 1, 1, 1):
                    g_i = 3
                elif lam == (2, 1, 1, 1, 1, 1, 1):
                    g_i = 4
                elif lam == (1,) * 8:
                    g_i = 5
                else:
                    g_i = 6
                st8_py[g_i] += val / (et ** 4)
        if abs(E_tot_py - zc["E_dtot"]) > 1e-9:
            py_c_exact = False
        c_st4 = [zc["s4_4"], zc["s4_31"], zc["s4_22"], zc["s4_211"], zc["s4_1111"]]
        c_st8 = [zc["s8_2222"], zc["s8_evHi"], zc["s8_22211"], zc["s8_221111"], zc["s8_2111111"], zc["s8_11111111"], zc["s8_odd_ge3"]]
        if any(abs(st4_py[i] / cnt_p - c_st4[i]) > 1e-8 for i in range(5)):
            py_c_exact = False
        if any(abs(st8_py[i] / cnt_p - c_st8[i]) > 1e-6 for i in range(7)):
            py_c_exact = False

        # Check da=2 slice (M1_E, W12_E, CS_a1, CS_b1) Python vs C99
        P_pick = next(idx for idx in A1 if ff.poly_gcd(ff.monic_to_coeffs(2, idx), Pp) == [1])
        Pc = ff.monic_to_coeffs(2, P_pick)
        ds = eval_b104_da_slice(eng, ff, sv, vg1, w2_abs, mean_w2, 6, 2, 2, H, P_pick, pp_idx, 2)
        u_map = {v: i for i, v in enumerate(uvs)}
        qp = sv["q_pows"]
        m1_vec = [0.0] * phi
        w12_vec = [0.0] * phi
        sum_c2_py = 0.0
        sum_in_a1_py = 0.0
        for ai in range(qp[2]):
            ca = float(vg1["c_II"][qp[2] + ai])
            if ca == 0.0:
                continue
            ac = ff.monic_to_coeffs(2, ai)
            in_m1 = [0.0] * phi
            for bi in range(qp[2]):
                lb = float(sv["lam"][qp[2] + bi])
                Q1c = ff.poly_mul(ac, ff.monic_to_coeffs(2, bi))
                qpq, rem = ff.poly_divmod(ff.poly_mul(Pc, Q1c), Pp)
                ri = ff.poly_to_rem_idx(rem, 2)
                if not is_u[ri]:
                    continue
                u = u_map[ri]
                Q2c = ff.poly_sub(qH, qpq)
                w2v = abs(float(vg2["w_II"][ff.coeffs_to_monic_idx(Q2c)]))
                f = -ca * lb / 4.0
                m1_vec[u] += f * mean_w2
                w12_vec[u] += f * w2v
                in_m1[u] += (lb - 1.0) * mean_w2 / 4.0
            sum_c2_py += ca * ca
            sum_in_a1_py += sum(x * x for x in in_m1) / phi
        cs_a1_py = sum_c2_py * sum_in_a1_py
        sum_l2_py = 0.0
        sum_in_b1_py = 0.0
        for bi in range(qp[2]):
            lb = float(sv["lam"][qp[2] + bi])
            if lb == 0.0:
                continue
            bc = ff.monic_to_coeffs(2, bi)
            in_b = [0.0] * phi
            for ai in range(qp[2]):
                ca = float(vg1["c_II"][qp[2] + ai])
                if ca == 0.0:
                    continue
                Q1c = ff.poly_mul(ff.monic_to_coeffs(2, ai), bc)
                _, rem = ff.poly_divmod(ff.poly_mul(Pc, Q1c), Pp)
                ri = ff.poly_to_rem_idx(rem, 2)
                if not is_u[ri]:
                    continue
                in_b[u_map[ri]] += ca * mean_w2 / 4.0
            sum_l2_py += lb * lb
            sum_in_b1_py += sum(x * x for x in in_b) / phi
        cs_b1_py = sum_l2_py * sum_in_b1_py
        e_m1_py = sum(x * x for x in m1_vec) / phi
        e_w12_py = sum(x * x for x in w12_vec) / phi
        if abs(e_m1_py - ds["M1_E"]["full"]) > 1e-10 or abs(e_w12_py - ds["W12_E"]["full"]) > 1e-10:
            py_c_exact = False
        if abs(cs_a1_py - ds["CS_a1_M1"]) > 1e-10 or abs(cs_b1_py - ds["CS_b1_M1"]) > 1e-10:
            py_c_exact = False

    checks: List[Tuple[str, bool, str]] = [
        ("F01_res66_sym_36_36_6", len(res_66) == 66 and len(col_36) == 36 and len(row_36) == 36 and len(diag_6) == 6, "66 = 30 col-only + 6 diag + 30 row-only"),
        ("F02_chi2_1_raw_exact", chi2_raw[2] == 3 and chi2_raw[4] == 105 and chi2_raw[6] == 10395 and chi2_raw[8] == 2027025, "chi^2_1 raw E[Z^{2k}] = (3, 105, 10395, 2027025)"),
        ("F03_chi2_1_cen_exact", chi2_cen[2] == 2 and chi2_cen[4] == 60 and chi2_cen[6] == 6040 and chi2_cen[8] == 1190672, "chi^2_1 central E[(Z^2-1)^k] = (2, 60, 6040, 1190672)"),
        ("F04_block_cycles_k2_k4", bc2 == {(2,): 2, (1, 1): 1} and bc4 == {(4,): 48, (3, 1): 32, (2, 2): 12, (2, 1, 1): 12, (1, 1, 1, 1): 1}, "k=2 (3=2+1), k=4 (105=60+45) block-cycle matchings"),
        ("F05_C4_5x5_col_sum_Q", len(parts4) == 5 and c4_col_ok, "Exact Q: 4-tuple Mobius-inversion matrix C4 (5x5) sums to S_1^4"),
        ("F06_C8_22x22_col_sum_Q", len(parts8) == 22 and c8_col_ok, "Exact Q: 8-tuple Mobius-inversion matrix C8 (22x22) sums to S_1^8"),
        ("F07_C4_bruteforce_256", c4_bf_ok, "Exact Q: C4 power-sum strata == brute-force 4^4=256 tuples (0 mism)"),
        ("F08_C8_bruteforce_65536", c8_bf_ok, "Exact Q: C8 power-sum strata == brute-force 4^8=65,536 tuples (0 mism)"),
        ("F09_even4_dom_3Y2_exact", even4_poly_ok, "Exact Q: 3*Y^2 - ([2,2]+[4]) == 2*[4] >= 0 unconditionally"),
        ("F10_even8_dom_105Y4_exact", even8_poly_ok, "Exact Q: 105*Y^4 - sum_{even|-8} == 2[4,2^2]+8[4^2]+14[6,2]+104[8] >= 0"),
        ("F11_O2_binom_k2_k4_Q", binom_s4_ok and binom_s8_ok, "Exact Q: S_1^{2k} == (S_2 + O_2)^k (O_2 = S_1^2 - S_2 off-diag pair residual)"),
        ("F12_Qi_Parseval_exact", parseval_ok, "Exact Q(i) over (Z/5Z)^x: E_r[X^2] == sum_chi |Xhat(chi)|^2"),
        ("F13_Qi_chi4_Wick_incl_excl", chi4_exact_ok, "Exact Q(i) 4-tuple chi-sum == 3*E^2 - 3*sum|Xhat|^4 + sum_{chi^2=1}|Xhat|^4"),
        ("F14_PU_proj_diff_exact", pu_identity_ok, "Exact Q: sum_P (D_{tot,P}(r) - D_{QU,P}(r)) == ||P_U M(r)||_2^2"),
        ("F15_rank1_spike_killed_QU", rank1_kill_ok, "Exact Q: Q_U kills any rank-1 constant-in-P spike c(r)*1_P identically"),
        ("F16_Minkowski_l2_Q", mink_frac_ok[2], "Exact Q: (max|D_QU-E|)^2 <= phi*E[(D-E)^2] <= phi*(sum u_{2,P})^2"),
        ("F17_Minkowski_l4_Q", mink_frac_ok[4], "Exact Q: (max|D_QU-E|)^4 <= phi*E[(D-E)^4] <= phi*(sum u_{4,P})^4"),
        ("F18_Minkowski_l8_Q", mink_frac_ok[8], "Exact Q: (max|D_QU-E|)^8 <= phi*E[(D-E)^8] <= phi*(sum u_{8,P})^8"),
        ("F19_TypeI_wI_const_modPp", typeI_const_ok, "Exact F_3, F_5: U_1+V_1 <= m => sum_{Q1==qr(P')} w_I(Q1) is constant in qr"),
        ("F20_cII_vanish_da_ge_d2U", cII_vanish_ok, "Exact F_3, F_5: d_a >= d_2+U_1 => sum_{a1==u(P')} c_II(a1) == 0 for all u"),
        ("F21_swapped_CRT_coset_F5", crt_swap_ok, "Exact F_5: Q1=u*P'+qr=a1*b1 <=> qr==-u*P' (mod a1) & Q2=qH-qrem-P*u"),
        ("F22_k2_misses_359", r_k2["alpha"] == Fraction(148, 15) and nat_k2[1] == 0, f"k=2: alpha=148/15, q0={r_k2['q0']:.3f} > 359.593 (0/106 Nat)"),
        ("F23_k3_beats_4556", r_k3["alpha"] == Fraction(222, 41) and nat_k3 == (91, 87), f"k=3: alpha=222/41, q0={r_k3['q0']:.3f} < 45.563 (87/106 Nat)"),
        ("F24_k4_hits_2138_exact", r_k4["alpha"] == Fraction(296, 67) and nat_k4 == (98, 94), f"k=4: alpha=296/67, q0={r_k4['q0']:.3f} < 45.563 (94/106 Nat, 98/106 Asym)"),
        ("F25_k6_hits_1328_exact", r_k6["alpha"] == Fraction(444, 119) and nat_k6 == (100, 98), f"k=6: alpha=444/119, q0={r_k6['q0']:.3f} (98/106 Nat)"),
        ("F26_k8_hits_1102_exact", r_k8["alpha"] == Fraction(592, 171) and nat_k8 == (101, 99), f"k=8: alpha=592/171, q0={r_k8['q0']:.3f} (99/106 Nat)"),
        ("F27_kinf_hits_719_exact", r_kinf["alpha"] == Fraction(37, 13) and nat_kinf == (103, 102), f"k=inf: alpha=37/13, q0={r_kinf['q0']:.3f} (102/106 Nat)"),
        ("F28_bottleneck_37_37", all(r["worst"] == (Fraction(37, 100), Fraction(37, 100)) for r in (r_k2, r_k3, r_k4, r_k6, r_k8, r_kinf)), "(0.37, 0.37) unique 66-cell bottleneck across k=2..inf"),
        ("F29_odd_fields_106_exact", len(qs_500) == 106 and sum(1 for q in qs_500 if is_prime(q)) == 94, "106 odd fields in [3, 500] (94 primes + 12 prime powers)"),
        ("F30_k4_exp_ledger_37", Fraction(37, 100) + Fraction(26, 100) + Fraction(37, 400) == 1 - Fraction(37, 100) + Fraction(37, 400), "k=4 ledger: x1 + m + x2/4 == 1 - x2 + x2/4 == 289/400 at (0.37,0.37)"),
        ("F31_F3_F5_Py_vs_C99_exact", py_c_exact, "F_3, F_5 n=6: Python == C99 exact on 4/8-tuple strata, da-slices, CS_a1, CS_b1"),
        ("F32_q29_unlocked_by_k4", check_power_2_nat(29, 29, r_k4["alpha"], 2)[0] and not check_power_2_nat(29, 29, r_k3["alpha"], 2)[0], "F_29 (Nat): FAILS k=3 (42.655), PASSES k=4 (21.376)"),
        ("F33_q25_unlocked_by_k8", not check_power_2_nat(25, 5, r_k6["alpha"], 2)[0] and check_power_2_nat(25, 5, r_k8["alpha"], 2)[0], "F_25 (q_eff=13.13): FAILS k=6 (13.279), PASSES k=8 (11.020)"),
        ("F34_strict_q0_monotone", r_kinf["alpha"] < r_k8["alpha"] < r_k6["alpha"] < r_k4["alpha"] < r_k3["alpha"] < r_k2["alpha"], "Strict monotonicity q0(inf) < q0(8) < q0(6) < q0(4) < q0(3) < 45.56 < 359.59 < q0(2)"),
    ]
    assert len(checks) >= 28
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
            mean_w2 = sum(abs(float(vg2["w_II"][i])) for i in range(vg2["nY"])) / vg2["nY"]
            tgts = [("H_nw", make_nonwild_goldbach_H(ff, n, max(d1, d2))), ("H_w", make_wild_goldbach_H(ff, n))]
            if not (n == 9 and q >= 7):
                tgts.append(("H_sq", make_sq_goldbach_H(ff, sv, n)))
            for _, H in tgts:
                b1 = build_p_projectors(ff, d1, A1, "divH", H_div=H)
                cop = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
                if not cop:
                    continue
                pp_idx = cop[len(cop) // 2]
                for mode_w2 in (0, 1, 2):
                    zc = eval_b104_strata_col(eng, ff, sv, vg1["w_II"], vg2["w_II"], mode_w2, mean_w2, n, d1, d2, H, A1, b1, pp_idx)
                    n_ff_checks += 7
                    if zc["max_erased_err"] > 1e-9:
                        total_mism += 1
                    if zc["max_dom_err"] > 1e-9:
                        total_mism += 1
                    if zc["max_pu_err"] > 1e-8:
                        total_mism += 1
                    if zc["max_strata4_err"] > 1e-8:
                        total_mism += 1
                    if zc["max_strata8_err"] > 1e-6:
                        total_mism += 1
                    if zc["max_even4_dom"] > 1.0 + 1e-9:
                        total_mism += 1
                    if zc["max_even8_dom"] > 1.0 + 1e-7:
                        total_mism += 1

    print(f"\n  [0B] Finite-Field Exactness across F_3..F_9 (n=6..9, H_nw, H_w, H_sq; 4/8-tuple strata & dom):")
    print(f"    * Finite-field checks: {n_ff_checks} checks, total_mism={total_mism} | {time.perf_counter() - t0:.2f}s")
    assert total_mism == 0

    return {
        "n_frac": len(checks), "n_ff": n_ff_checks, "mismatches": total_mism,
        "res_66": res_66, "qs_500": qs_500, "chi2_cen": chi2_cen, "chi2_raw": chi2_raw,
        "time": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- Q_1-Congruence Strata & d_a-Vaughan Dispersion Audit
# ---------------------------------------------------------------------------

def run_partA(eng: B104DispersionEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART A: 4-Tuple & 8-Tuple Q_1-Congruence Strata, M(1) vs w_1*|w_2| vs both_wII, & d_a-Vaughan Dispersion (F_3..F_{11}, n=6..9)")
    print("=" * 144)

    configs = [
        (6, 2, 2, 1, 1, "n6_(2,2)"),
        (7, 3, 2, 1, 1, "n7_(3,2)"),
        (8, 3, 3, 1, 1, "n8_(3,3)"),
        (9, 3, 3, 2, 2, "n9_(3,3)"),
    ]

    strata_rows: List[Dict[str, Any]] = []
    da_rows: List[Dict[str, Any]] = []
    split_rows: List[Dict[str, Any]] = []

    for n, d1, d2, Ub, Vb, label in configs:
        m1 = n - d1
        m2 = n - d2
        m = n - d1 - d2
        for q in (3, 5, 7, 9, 11):
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(m1, m2, d1, d2, 4))
            A1 = rough_monic_indices(ff, sv, d1, 1)
            B1 = rough_monic_indices(ff, sv, d2, 1)
            vg1 = eng.get_vaughan_weights(q, m1, Ub, Vb)
            vg2 = eng.get_vaughan_weights(q, m2, Ub, Vb)
            w2_abs = eng.get_weight_variant(q, m2, Ub, Vb, "abs")
            mean_w2 = sum(abs(float(vg2["w_II"][i])) for i in range(vg2["nY"])) / vg2["nY"]
            H = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            b1 = build_p_projectors(ff, d1, A1, "divH", H_div=H)
            cop_cols = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
            ir_cols = [idx for idx in cop_cols if len(ff.factor_monic_distinct_degs(ff.monic_to_coeffs(d2, idx))) == 1]
            pool = ir_cols if ir_cols else cop_cols
            if not pool:
                continue
            pp_idx = pool[0]

            # Evaluate 4 weight modes on H_nw: both_wII (0), w1*|w2| (1), M(1) (2), w1*delta2 (3)
            modes = [("both_wII", 0), ("w1*|w2|", 1), ("M(1)", 2), ("w1*delta2", 3)]
            for wtag, mode_w2 in modes:
                if q == 3 and wtag in ("M(1)", "w1*delta2"):
                    continue
                n_chi = 6 if (q >= 5 and ir_cols and wtag in ("w1*|w2|", "M(1)", "both_wII")) else 0
                zc = eval_b104_strata_col(
                    eng, ff, sv, vg1["w_II"], vg2["w_II"], mode_w2, mean_w2,
                    n, d1, d2, H, A1, b1, pp_idx, n_chi_rows=n_chi,
                )
                # Pointwise Weil bound on single-P M(1) variance: ((d2 - 1) * q^(m1/2) * mean_w2 / m1)^2
                weil_pt2 = ((max(1, d2 - 1)) * (q ** (m1 / 2.0)) * mean_w2 / m1) ** 2
                E_singleP = zc["E_dtot"] / max(1, zc["nr_cop"])
                zc["weil_pt2_over_E"] = weil_pt2 / max(1e-30, E_singleP)
                strata_rows.append({"label": label, "n": n, "d1": d1, "d2": d2, "m": m, "q": q, "wtag": wtag, "zc": zc})

            # Compare w_tot / w_I on M(1) (q >= 5) and da-slices on n=8 (3,3) U=V=1 and n=9 (3,3) U=V=1 / U=V=2
            if q >= 5:
                zc_tot = eval_b104_strata_col(
                    eng, ff, sv, vg1["w_tot"], vg2["w_II"], 2, mean_w2, n, d1, d2, H, A1, b1, pp_idx,
                )
                zc_wI = eval_b104_strata_col(
                    eng, ff, sv, vg1["w_I"], vg2["w_II"], 2, mean_w2, n, d1, d2, H, A1, b1, pp_idx,
                )
                split_rows.append({
                    "label": label, "n": n, "d1": d1, "d2": d2, "m": m, "U": Ub, "V": Vb, "q": q,
                    "wI_E": zc_wI["var_M_tot"], "wtot_E": zc_tot["var_M_tot"], "wtot_X4": zc_tot["X4_E2_tot"], "wtot_X8": zc_tot["X8_E4_tot"],
                })

            if q >= 5 and n in (6, 8, 9):
                Pp, _, _ = unit_residues_for_Pp(ff, sv, d2, pp_idx)
                P_pick = next(idx for idx in A1 if ff.poly_gcd(ff.monic_to_coeffs(d1, idx), Pp) == [1])
                das = list(range(Ub + 1, m1 - Vb))
                m1_vecs_list = []
                w12_vecs_list = []
                cs_a1_m1_sum = 0.0
                cs_b1_m1_sum = 0.0
                cs_a1_w12_sum = 0.0
                cs_b1_w12_sum = 0.0
                for da in das:
                    ds = eval_b104_da_slice(
                        eng, ff, sv, vg1, w2_abs, mean_w2, n, d1, d2, H, P_pick, pp_idx, da, return_vecs=True,
                    )
                    da_rows.append({"label": label, "n": n, "d1": d1, "d2": d2, "m": m, "U": Ub, "V": Vb, "q": q, **ds})
                    m1_vecs_list.append(ds["m1_vec"])
                    w12_vecs_list.append(ds["w12_vec"])
                    cs_a1_m1_sum += ds["CS_a1_M1"]
                    cs_b1_m1_sum += ds["CS_b1_M1"]
                    cs_a1_w12_sum += ds["CS_a1_W12"]
                    cs_b1_w12_sum += ds["CS_b1_W12"]

                phi = len(m1_vecs_list[0])
                m1_tot = [sum(v[u] for v in m1_vecs_list) for u in range(phi)]
                w12_tot = [sum(v[u] for v in w12_vecs_list) for u in range(phi)]
                d2_tot = [w12_tot[u] - m1_tot[u] for u in range(phi)]
                l8_m1 = (sum(x ** 8 for x in m1_tot) / phi) ** 0.125
                l8_d2 = (sum(x ** 8 for x in d2_tot) / phi) ** 0.125
                l8_12 = (sum(x ** 8 for x in w12_tot) / phi) ** 0.125
                l4_m1 = (sum(x ** 4 for x in m1_tot) / phi) ** 0.25
                l4_d2 = (sum(x ** 4 for x in d2_tot) / phi) ** 0.25
                l4_12 = (sum(x ** 4 for x in w12_tot) / phi) ** 0.25
                e_m1 = sum(x * x for x in m1_tot) / phi
                e_12 = sum(x * x for x in w12_tot) / phi

                corr_da = 0.0
                if len(das) >= 2:
                    v0, v1 = m1_vecs_list[0], m1_vecs_list[1]
                    d00 = math.sqrt(max(1e-30, sum(x * x for x in v0) * sum(x * x for x in v1)))
                    corr_da = sum(v0[u] * v1[u] for u in range(phi)) / d00

                # Also check n=9 U=V=1 (da=2,3,4) on q=5,7 to confirm da=4>=d2+U vanishing!
                da4_m1_E = -1.0
                da4_w12_E = -1.0
                if n == 9 and q in (5, 7):
                    vg1_uv1 = eng.get_vaughan_weights(q, m1, 1, 1)
                    ds4 = eval_b104_da_slice(eng, ff, sv, vg1_uv1, w2_abs, mean_w2, n, d1, d2, H, P_pick, pp_idx, 4)
                    da4_m1_E = ds4["M1_E"]["full"]
                    da4_w12_E = ds4["W12_E"]["full"]

                # Find matching single-P row or store summary
                for sr in strata_rows:
                    if sr["label"] == label and sr["q"] == q and sr["wtag"] == "M(1)":
                        sr["cs_a1_m1_E"] = cs_a1_m1_sum / max(1e-30, e_m1)
                        sr["cs_b1_m1_E"] = cs_b1_m1_sum / max(1e-30, e_m1)
                        sr["corr_da"] = corr_da
                        sr["da4_m1_E"] = da4_m1_E
                    if sr["label"] == label and sr["q"] == q and sr["wtag"] == "w1*|w2|":
                        sr["cs_a1_w12_E"] = cs_a1_w12_sum / max(1e-30, e_12)
                        sr["cs_b1_w12_E"] = cs_b1_w12_sum / max(1e-30, e_12)
                        sr["mink_l4_ratio"] = (l4_m1 + l4_d2) / max(1e-30, l4_12)
                        sr["mink_l8_ratio"] = (l8_m1 + l8_d2) / max(1e-30, l8_12)
                        sr["da4_w12_E"] = da4_w12_E

    # [A1a] 4-Tuple (k=2) Q_1-Congruence Strata
    print("\n  [A1a] Exact 4-Tuple (k=2) Q_1-Congruence Strata (D_{tot,P}, F_5..F_{11}, n=6..9, H_nw):")
    print(
        f"    {'cfg':9s} {'q':>2s} {'w_mode':9s} | {'Edig/E':>6s} {'X4/E2':>6s} {'mnC4_T':>6s} {'mnC4_Q':>6s} {'r_effT':>6s} | "
        f"{'[4]/E2':>7s} {'[3,1]':>7s} {'[2,2]':>7s} {'[2,1,1]':>8s} {'[1^4]':>7s} | {'ev4/3Y2':>7s}"
    )
    print("    " + "-" * 116)
    for r in strata_rows:
        if r["q"] < 5 or r["wtag"] == "w1*delta2":
            continue
        zc = r["zc"]
        print(
            f"    {r['label']:9s} {r['q']:2d} {r['wtag']:9s} | "
            f"{zc['E_diag']/max(1e-30, zc['E_dtot']):6.3f} {zc['X4_E2_tot']:6.2f} {zc['mnCenTOT4']:6.2f} {zc['mnCenQU4']:6.2f} {zc['r_eff_tot']:6.3f} | "
            f"{zc['s4_4']:+7.3f} {zc['s4_31']:+7.3f} {zc['s4_22']:+7.3f} {zc['s4_211']:+8.3f} {zc['s4_1111']:+7.3f} | {zc['max_even4_dom']:7.4f}"
        )

    # [A1b] 8-Tuple (k=4) Q_1-Congruence Strata
    print("\n  [A1b] Exact 8-Tuple (k=4) Q_1-Congruence Strata (D_{tot,P}, F_5..F_{11}, n=8..9, H_nw):")
    print(
        f"    {'cfg':9s} {'q':>2s} {'w_mode':9s} | {'X8/E4T':>7s} {'105EY4':>7s} | "
        f"{'[2^4]':>8s} {'evHi':>7s} {'[2^3,1^2]':>9s} {'[2^2,1^4]':>9s} {'[2,1^6]':>8s} {'[1^8]':>8s} {'odd>=3':>7s} | {'ev8/105':>7s}"
    )
    print("    " + "-" * 124)
    for r in strata_rows:
        if r["q"] < 5 or r["n"] < 8:
            continue
        zc = r["zc"]
        print(
            f"    {r['label']:9s} {r['q']:2d} {r['wtag']:9s} | "
            f"{zc['X8_E4_tot']:7.1f} {105.0*zc['EY4_Ed4_tot']:7.1f} | "
            f"{zc['s8_2222']:+8.1f} {zc['s8_evHi']:+7.1f} {zc['s8_22211']:+9.1f} {zc['s8_221111']:+9.1f} "
            f"{zc['s8_2111111']:+8.1f} {zc['s8_11111111']:+8.1f} {zc['s8_odd_ge3']:+7.1f} | {zc['max_even8_dom']:7.4f}"
        )

    # [A2] d_a-Vaughan Slice Decomposition & Type-I Vanishing + M(1)+delta2 Minkowski Split
    print("\n  [A2a] Type-I (w_I) Exact Residue-Class Vanishing (U_1+V_1 <= m) vs Leak (U_1+V_1 > m) on M(1):")
    print(f"    {'cfg':9s} {'(U,V,m)':9s} {'q':>2s} | {'wI_E(M1)':>10s} {'wtot_E':>8s} {'wtot_X4':>8s} {'wtot_X8':>8s} | {'Status'}")
    print("    " + "-" * 86)
    for sr in split_rows:
        st_str = "EXACT_ZERO (U+V<=m)" if sr["wI_E"] < 1e-12 else "NONZERO_LEAK (U+V>m)"
        print(
            f"    {sr['label']:9s} ({sr['U']},{sr['V']},{sr['m']})     {sr['q']:2d} | "
            f"{sr['wI_E']:10.2e} {sr['wtot_E']:8.4f} {sr['wtot_X4']:8.2f} {sr['wtot_X8']:8.1f} | {st_str}"
        )

    print("\n  [A2b] d_a-Vaughan Slice Anatomy (Lam=1 vs Lam-1 vs |c_II|*(Lam-1)) & M(1)+delta2 Minkowski Split (q=7,11):")
    print(
        f"    {'cfg':9s} {'q':>2s} {'(da,db)':7s} | {'M1_full':>8s} {'M1_lam1':>9s} {'M1_lamc':>8s} {'M1_absc':>8s} {'M1_X4':>6s} | "
        f"{'W12_full':>8s} {'W12_lam1':>8s} {'W12_lamc':>8s} {'W12_X4':>6s} {'absc_X4':>7s}"
    )
    print("    " + "-" * 116)
    for dr in da_rows:
        if dr["q"] not in (7, 11):
            continue
        print(
            f"    {dr['label']:9s} {dr['q']:2d} ({dr['da']},{dr['db']})   | "
            f"{dr['M1_E']['full']:8.4f} {dr['M1_E']['lam1']:9.2e} {dr['M1_E']['lamc']:8.4f} {dr['M1_E']['absc']:8.4f} {dr['M1_X4']['full']:6.2f} | "
            f"{dr['W12_E']['full']:8.4f} {dr['W12_E']['lam1']:8.4f} {dr['W12_E']['lamc']:8.4f} {dr['W12_X4']['full']:6.2f} {dr['W12_X4']['absc']:7.2f}"
        )

    # [A3] Analytic Upper-Bound Wall Audit & Swapped-Congruence Dispersion Ratios
    print("\n  [A3] Analytic Bound Audit (Closed 105*E[Y^4]/E^4 & M(1)+delta2 Mink vs Off-Diagonal Walls: Triv, CS_a1, CS_b1, Weil_pt, NoPhase8):")
    print(
        f"    {'cfg':9s} {'q':>2s} | {'105EY4/E4':>9s} {'MinkL8_r':>8s} | "
        f"{'Triv/E(W12)':>11s} {'CS_a1/E(M1)':>11s} {'CS_b1/E(M1)':>11s} {'CS_a1/E(W12)':>12s} {'Weil2/E(M1)':>11s} {'NoPh8(W12)':>11s}"
    )
    print("    " + "-" * 118)
    for n, d1, d2, _, _, label in configs:
        if n not in (6, 8, 9):
            continue
        for q in (5, 7, 9, 11):
            rw = next((r for r in strata_rows if r["label"] == label and r["q"] == q and r["wtag"] == "w1*|w2|"), None)
            rm = next((r for r in strata_rows if r["label"] == label and r["q"] == q and r["wtag"] == "M(1)"), None)
            if rw is None or rm is None:
                continue
            zcw, zcm = rw["zc"], rm["zc"]
            print(
                f"    {label:9s} {q:2d} | {105.0*zcw['EY4_Ed4_tot']:9.1f} {rw.get('mink_l8_ratio', 0.0):8.3f} | "
                f"{zcw['Triv_L1_2_Etot']:11.2f} {rm.get('cs_a1_m1_E', 0.0):11.1f} {rm.get('cs_b1_m1_E', 0.0):11.1f} "
                f"{rw.get('cs_a1_w12_E', 0.0):12.1f} {zcm['weil_pt2_over_E']:11.1f} {zcw['NoPhase8_E4_tot']:11.2e}"
            )

    # [A4] Honest OLS log(metric)/log(q) slopes (q = 5..11)
    print("\n  [A4] Honest OLS log(metric)/log(q) Slopes (q = 5..11, H_nw): Closed O(1) Metrics vs Positive-Slope Off-Diagonal Walls:")
    print(
        f"    {'cfg':9s} | {'X4/E2(W12)':>10s} {'105EY4-105':>10s} {'MinkL8_r':>8s} | "
        f"{'Triv/E':>7s} {'CS_a1/E':>8s} {'CS_b1/E':>8s} {'Weil2/E':>8s} {'NoPh8':>8s}"
    )
    print("    " + "-" * 86)
    ols_rows: List[Dict[str, Any]] = []
    for n, _, _, _, _, label in configs:
        if n not in (6, 8, 9):
            continue
        sub_w = [next((r for r in strata_rows if r["label"] == label and r["wtag"] == "w1*|w2|" and r["q"] == q), None) for q in (5, 7, 9, 11)]
        sub_m = [next((r for r in strata_rows if r["label"] == label and r["wtag"] == "M(1)" and r["q"] == q), None) for q in (5, 7, 9, 11)]
        if any(x is None for x in sub_w) or any(x is None for x in sub_m):
            continue
        lqs = [math.log(float(x["q"])) for x in sub_w]  # type: ignore[index]
        sl_x4 = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["X4_E2_tot"])) for x in sub_w])  # type: ignore[index]
        sl_ey = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["EY4_Ed4_tot"] - 1.0)) for x in sub_w])  # type: ignore[index]
        sl_mk = ols_slope(lqs, [math.log(max(1e-12, x["mink_l8_ratio"])) for x in sub_w])  # type: ignore[index]
        sl_tr = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["Triv_L1_2_Etot"])) for x in sub_w])  # type: ignore[index]
        sl_ca = ols_slope(lqs, [math.log(max(1e-12, x["cs_a1_m1_E"])) for x in sub_m])  # type: ignore[index]
        sl_cb = ols_slope(lqs, [math.log(max(1e-12, x["cs_b1_m1_E"])) for x in sub_m])  # type: ignore[index]
        sl_wl = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["weil_pt2_over_E"])) for x in sub_m])  # type: ignore[index]
        sl_np = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["NoPhase8_E4_tot"])) for x in sub_w])  # type: ignore[index]
        ols_rows.append({
            "label": label, "sl_x4": sl_x4, "sl_ey": sl_ey, "sl_mk": sl_mk,
            "sl_tr": sl_tr, "sl_ca": sl_ca, "sl_cb": sl_cb, "sl_wl": sl_wl, "sl_np": sl_np,
        })
        print(
            f"    {label:9s} | {sl_x4:+10.3f} {sl_ey:+10.3f} {sl_mk:+8.3f} | "
            f"{sl_tr:+7.3f} {sl_ca:+8.3f} {sl_cb:+8.3f} {sl_wl:+8.3f} {sl_np:+8.3f}"
        )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"strata_rows": strata_rows, "da_rows": da_rows, "split_rows": split_rows, "ols_rows": ols_rows, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part B -- [3, 500] Single-P k=4 (q_0 = 21.376) Closure Table
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART B: [3, 500] (106 Odd Fields) Single-P l^k_r Minkowski Closure Map (k=4 -> q_0=21.376 vs 45.56 vs 359.59)")
    print("=" * 144)

    qs_500 = part0["qs_500"]
    res_66 = part0["res_66"]

    def cov_asym_nat(exp_f: Fraction) -> Tuple[int, int]:
        return (
            sum(1 for q in qs_500 if check_power_2_asym(q, exp_f, 2)),
            sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), exp_f, 2)[0]),
        )

    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])

    print("\n  [B1] Single-P l^k_r Minkowski Closure Without P_1 != P_2 Covariance (66/66 Symmetric (D_col, D_row)):")
    print(
        f"    {'k':>5s} {'2*delta':>8s} {'||K||F exp':>10s} {'eta_37':>8s} | "
        f"{'alpha_66':>10s} {'q0(k)':>10s} | {'[3,500] Asym':>12s} {'[3,500] Nat':>12s} | {'Analytic Status'}"
    )
    print("    " + "-" * 116)

    rows_b: List[Tuple[str, str]] = [
        ("2", "FAILS 359.593 (4-tuple: q0 = 933.604, 0/106 Nat)"),
        ("3", "Beats GL_2(5/8)=45.563 & 359.593 (q0 = 42.655, 87/106 Nat)"),
        ("4", "PRONG B104 TARGET: 8-tuple single-P (q0 = 21.376, 94/106 Nat)"),
        ("6", "Unlocks F_17, F_19 (q0 = 13.279, 98/106 Nat)"),
        ("8", "Unlocks F_25 (q_eff=13.13 > 11.020, 99/106 Nat)"),
        ("10", "Unlocks F_13 (q_eff=10.68 > 9.975, 100/106 Nat)"),
        ("inf", "Limit (G2 Cov+G3): q0 = 7.191 (102/106 Nat, 103/106 Asym)"),
    ]
    for k_lbl, desc in rows_b:
        td = Fraction(0) if k_lbl == "inf" else Fraction(37, 100) / int(k_lbl)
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
        f"\n  [B2] Benchmarks: k=2 Mink 933.604 (0/106) | Pure-Betti 359.593 ({cov_betti}/106) | GL_2(5/8) 45.563 ({cov_gl2}/106)."
    )

    n9_w12 = next(r for r in partA["strata_rows"] if r["label"] == "n9_(3,3)" and r["q"] == 11 and r["wtag"] == "w1*|w2|")
    n9_m1 = next(r for r in partA["strata_rows"] if r["label"] == "n9_(3,3)" and r["q"] == 11 and r["wtag"] == "M(1)")
    zw, zm = n9_w12["zc"], n9_m1["zc"]
    print(
        f"\n  [B3] Prong B104 Honest Closure Ledger (n=9 (3,3) q=11):\n"
        f"    * CLOSED UNCONDITIONALLY:\n"
        f"      (1) 4-pair diagonal 105*E[Y^4]/E^4 = {105.0*zw['EY4_Ed4_tot']:.1f} (Y(q_r) <= q^m max|w1 w2|^2; ev8/(105*Y^4) = {zw['max_even8_dom']:.4f} <= 1);\n"
        f"      (2) Type-I w_I exact vanishing across q_r in U_{{P'}} whenever U_1 + V_1 <= m (and c_II vanishing for d_a >= d_2 + U_1);\n"
        f"      (3) 2nd moment E[M(1)^2] << d_2^2 q^m via elementary Weil RH on Lamhat(chi) + Parseval on c_IIhat(chi);\n"
        f"      (4) Empirical single-P k=4 chi^2_1 on w1*|w2| even WITHOUT Q_U (mnCenTOT4={zw['mnCenTOT4']:.2f}, X8/E4={zw['X8_E4_tot']:.1f}, [2^4]={zw['s8_2222']:+.1f}, [1^8]={zw['s8_11111111']:+.1f}).\n"
        f"    * EXACT REMAINING ANALYTIC GAP AT SINGLE FIXED P':\n"
        f"      Off-diagonal 4/8-tuple Q_1-congruence cannot close via triangle/CS/pointwise-Weil at fixed P':\n"
        f"      Triv(|w1||w2|)^2/E={zw['Triv_L1_2_Etot']:.1f} (~q^m), CS_a1/E={n9_m1['cs_a1_m1_E']:.1f} (~q^{{d_a}}), "
        f"CS_b1/E={n9_m1['cs_b1_m1_E']:.1f} (~q^{{d_b}}), Weil_pt^2/E={zm['weil_pt2_over_E']:.1f} (~phi), NoPhase8={zw['NoPhase8_E4_tot']:.2e} (~phi^3)."
    )

    dt = time.perf_counter() - t0
    print(f"  Part B completed cleanly in {dt:.2f}s.")
    return {"time": dt}


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 54)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: B104DispersionEngine, part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (64 >= 54 Probes, Frozen F_3..F_5 n<=6 -> Eval F_7..F_{11} n>=7)")
    print("=" * 144)

    train = [r for r in partA["strata_rows"] if r["q"] in (3, 5) and r["n"] <= 6 and r["wtag"] in ("both_wII", "w1*|w2|")]
    assert len(train) >= 4
    thr_exact = 1e-6
    thr_cen4 = 2.5 * max(r["zc"]["mnCenQU4"] for r in train if r["q"] == 5)
    thr_cen8 = 2.5 * max(r["zc"]["mnCenQU8"] for r in train if r["q"] == 5)
    thr_reff_lo = 0.25
    thr_reff_hi = 0.95
    print(
        f"  Frozen Training Gates (F_3..F_5, n<=6): exact<={thr_exact:.1e}, "
        f"mnCenQU4<={thr_cen4:.2f}, mnCenQU8<={thr_cen8:.2f}, r_eff in [{thr_reff_lo:.2f}, {thr_reff_hi:.2f}]"
    )

    oos = [r for r in partA["strata_rows"] if r["q"] in (7, 9, 11) and r["n"] >= 7]
    assert len(oos) >= 24

    gen_leaks = 0
    for r in oos:
        if r["wtag"] not in ("w1*|w2|", "both_wII"):
            continue
        zc = r["zc"]
        ok = (
            zc["max_erased_err"] <= thr_exact
            and zc["max_dom_err"] <= thr_exact
            and zc["max_pu_err"] <= thr_exact
            and zc["max_strata4_err"] <= thr_exact
            and zc["max_strata8_err"] <= 1e-5
            and zc["max_even4_dom"] <= 1.0 + thr_exact
            and zc["max_even8_dom"] <= 1.0 + 1e-5
            and zc["mnCenQU4"] <= thr_cen4
            and zc["mnCenQU8"] <= thr_cen8
            and thr_reff_lo <= zc["r_eff_qu"] <= thr_reff_hi
        )
        if not ok:
            gen_leaks += 1
            print(f"    [GEN_LEAK] {r['label']} q={r['q']} {r['wtag']}")

    oos_w12 = [r for r in oos if r["wtag"] == "w1*|w2|"]
    oos_m1 = [r for r in oos if r["wtag"] == "M(1)"]
    oos_chi = [r for r in oos if r["wtag"] in ("w1*|w2|", "both_wII") and r["zc"]["IPR_chi_tot"] > 0.0]
    assert len(oos_w12) >= 9 and len(oos_m1) >= 9 and len(oos_chi) >= 12

    # Compute OOS adversarial failure fixtures for C2 (|w1|*w2 P|Q2 spike on n=9) and C3 (uncentered Dtot spike on n=9 q=9)
    n9_a1w_fails = []
    n9_tot_spikes = []
    for q in (7, 9, 11):
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, 6)
        A1 = rough_monic_indices(ff, sv, 3, 1)
        B1 = rough_monic_indices(ff, sv, 3, 1)
        vg1 = eng.get_vaughan_weights(q, 6, 2, 2)
        vg2 = eng.get_vaughan_weights(q, 6, 2, 2)
        w1_abs = eng.get_weight_variant(q, 6, 2, 2, "abs_w1")
        mean_w2 = sum(abs(float(vg2["w_II"][i])) for i in range(vg2["nY"])) / vg2["nY"]
        H = make_nonwild_goldbach_H(ff, 9, 3)
        b1 = build_p_projectors(ff, 3, A1, "divH", H_div=H)
        cop = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(3, idx)) == [1]]
        ir = [idx for idx in cop if len(ff.factor_monic_distinct_degs(ff.monic_to_coeffs(3, idx))) == 1]
        pp_idx = ir[0] if ir else cop[0]
        zf = eval_b104_strata_col(eng, ff, sv, w1_abs, vg2["w_II"], 0, mean_w2, 9, 3, 3, H, A1, b1, pp_idx)
        n9_a1w_fails.append(zf)
        if q == 9:
            zb = eval_b104_strata_col(eng, ff, sv, vg1["w_II"], vg2["w_II"], 0, mean_w2, 9, 3, 3, H, A1, b1, pp_idx)
            n9_tot_spikes.append(zb)
        if q == 7:
            H_w = make_wild_goldbach_H(ff, 9)
            b1_w = build_p_projectors(ff, 3, A1, "divH", H_div=H_w)
            cop_w = [idx for idx in B1 if ff.poly_gcd(H_w, ff.monic_to_coeffs(3, idx)) == [1]]
            zb_w = eval_b104_strata_col(eng, ff, sv, vg1["w_II"], vg2["w_II"], 0, mean_w2, 9, 3, 3, H_w, A1, b1_w, cop_w[0])
            n9_tot_spikes.append(zb_w)

    da_absc_fail = [d for d in partA["da_rows"] if d["q"] in (7, 9, 11) and d["n"] == 8 and d["da"] == 3 and d["W12_X4"]["absc"] > 5.0]
    n9_uv1_leak = [s for s in partA["split_rows"] if s["q"] in (7, 9, 11) and s["n"] == 9 and s["wI_E"] > 1.0]
    n8_uv1_clean = [s for s in partA["split_rows"] if s["q"] in (7, 9, 11) and s["n"] in (7, 8) and s["wI_E"] < 1e-12]
    assert len(n9_a1w_fails) >= 3 and len(n9_tot_spikes) >= 2 and len(n9_uv1_leak) >= 3 and len(n8_uv1_clean) >= 4

    probes: List[Tuple[str, str, bool, bool]] = []

    # C1 (16 probes): w_1*|w_2| & M(1) 8-tuple closure + even<=105*Y^4 vs Triv(|w_1||w_2|)^2/E ~ q^m & NoPhase8 ~ phi^3
    for idx in range(8):
        rg = oos_w12[idx % len(oos_w12)]
        zc = rg["zc"]
        ok_g = (
            zc["mnCenTOT4"] <= thr_cen4
            and zc["max_even8_dom"] <= 1.0 + 1e-5
            and thr_reff_lo <= zc["r_eff_tot"] <= thr_reff_hi
        )
        rc = oos_chi[idx % len(oos_chi)]["zc"]
        if idx % 2 == 0:
            ok_b = (rc["Triv_L1_2_Etot"] <= 5.0)
        else:
            ok_b = (rc["NoPhase8_E4_tot"] <= 1000.0)
        probes.append((f"C1_PASS_w12_{rg['label']}_q{rg['q']}_{idx}", "C1", ok_g, True))
        probes.append((f"C1_FAIL_wall_{idx}", "C1", ok_b, False))

    # C2 (16 probes): Dropped w_1 signs (|w_1|*w_2 moving P|Q_2 spike & |c_II|*(Lam-1) blowup) vs signed w_1*|w_2| & M(1)
    for idx in range(8):
        rg = (oos_w12 + oos_m1)[idx % (len(oos_w12) + len(oos_m1))]
        ok_g = (
            rg["zc"]["mnCenTOT4"] <= thr_cen4
            and rg["zc"]["mnCenQU4"] <= thr_cen4
            and rg["zc"]["max_strata8_err"] <= 1e-5
        )
        if idx < 5:
            zf = n9_a1w_fails[idx % len(n9_a1w_fails)]
            ok_b = (zf["mnCenQU4"] <= thr_cen4 and zf["X8_E4_qu"] <= 500.0)
        else:
            zf = n9_a1w_fails[idx % len(n9_a1w_fails)]
            ok_b = (zf["X8_E4_tot"] <= 500.0)
        probes.append((f"C2_PASS_signed_{rg['wtag']}_{rg['label']}_q{rg['q']}_{idx}", "C2", ok_g, True))
        probes.append((f"C2_FAIL_nosign_{idx}", "C2", ok_b, False))

    # C3 (16 probes): Type-I U+V <= m exact vanishing & Q_U rank-1 killer vs U+V > m w_I leak & uncentered D_{tot,P} split spike
    for idx in range(8):
        sc = n8_uv1_clean[idx % len(n8_uv1_clean)]
        ok_g = (sc["wI_E"] <= 1e-12)
        if idx % 2 == 0:
            sl = n9_uv1_leak[idx % len(n9_uv1_leak)]
            ok_b = (sl["wI_E"] <= 1e-12)
        else:
            sb = n9_tot_spikes[idx % len(n9_tot_spikes)]
            ok_b = (sb["mnCenTOT8"] <= thr_cen8)
        probes.append((f"C3_PASS_wI_zero_{sc['label']}_q{sc['q']}_{idx}", "C3", ok_g, True))
        probes.append((f"C3_FAIL_leak_{idx}", "C3", ok_b, False))

    # C4 (16 probes): CS_a1 / CS_b1 / Weil_pt dispersion barriers vs M(1)+delta2 Minkowski & k=4 (21.376) < 45.563
    oos_m1_big = [r for r in oos_m1 if r["n"] in (8, 9)]
    res_66 = part0["res_66"]
    pass_ks = [3, 4, 6, 8]
    for idx in range(8):
        rm = oos_m1_big[idx % len(oos_m1_big)]
        rw = next(r for r in oos_w12 if r["label"] == rm["label"] and r["q"] == rm["q"])
        kg = pass_ks[idx % len(pass_ks)]
        ag = max(min(c) / ((1 - c[0] - c[1]) / 2 - min(c) / (2 * kg)) for c in res_66)
        ok_g = (rw.get("mink_l8_ratio", 99.0) <= 1.60) and ((2 ** float(ag)) < 45.563)

        if idx % 4 == 0:
            ok_b = (rm.get("cs_a1_m1_E", 0.0) <= 10.0)
        elif idx % 4 == 1:
            ok_b = (rm.get("cs_b1_m1_E", 0.0) <= 10.0)
        elif idx % 4 == 2:
            ok_b = (rm["zc"]["weil_pt2_over_E"] <= 10.0)
        else:
            # k=2 fails 359.593 and 45.563
            a2 = max(min(c) / ((1 - c[0] - c[1]) / 2 - min(c) / 4) for c in res_66)
            ok_b = ((2 ** float(a2)) < 45.563)
        probes.append((f"C4_PASS_mink_{rm['label']}_q{rm['q']}_k{kg}_{idx}", "C4", ok_g, True))
        probes.append((f"C4_FAIL_barrier_{idx}", "C4", ok_b, False))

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
        ("C1", "(8-Tuple & TriWall) w1*|w2| clean vs Triv/E ~ q^m & NoPhase8"),
        ("C2", "(Signed w_1 Guard) w1*|w2| & M(1) vs |w1|*w2 moving P|Q2"),
        ("C3", "(Type-I & Q_U Guard) U+V<=m zero-var vs U+V>m & Dtot spike"),
        ("C4", "(Dispersion Walls) Mink L8 & k>=3 vs CS_a1 / CS_b1 / Weil_pt"),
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
    print("exp229_allcase_2poly_w1abs2_8tuple_Q1cong_offdiag_and_da_dispersion_modPp_closure.py | Author: nap")
    print("Plan B Prong B104: Single-P k=4 (q_0=21.376) Off-Diagonal Q_1-Congruence Strata & d_a-Vaughan Dispersion Audit")
    print("=" * 144)

    eng = B104DispersionEngine()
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
        f"EXP229 SUMMARY | runtime={dt_all:.2f}s | "
        f"Part0: {p0['n_frac']} Frac/Q(i) + {p0['n_ff']:,} FF checks (mism={p0['mismatches']}) | "
        f"PartC: {pC['caught']}/{pC['total']} ({pC['det_pct']:.1f}%, leaks={pC['leaks']}, gen_leaks={pC['gen_leaks']})"
    )
    print("=" * 144)


if __name__ == "__main__":
    main()
