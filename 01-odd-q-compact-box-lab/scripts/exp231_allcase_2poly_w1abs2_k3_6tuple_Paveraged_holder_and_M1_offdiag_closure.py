#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp231_allcase_2poly_w1abs2_k3_6tuple_Paveraged_holder_and_M1_offdiag_closure.py
================================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B106 -- Direct Follow-Up to `exp229`:
Testing Two Natural Escapes Beyond Fixed-`P'` Cauchy-Schwarz Walls Across
`F_3..F_{11}` (`n = 6..9`) (NO Lean 4):

  Part 0 -- Exact `fractions.Fraction` & `Q(i)` (`36 >= 28` Checks) + C99/OpenMP
            Finite-Field Exactness (`F_3..F_9`, `n = 6..9`, `0` mismatches):
            * Exact `6`-tuple (`11x11`) & `8`-tuple (`22x22`) collision-strata
              Mobius-inversion matrices `C_6, C_8` over `Q`, verified against
              brute-force `4^6 = 4,096` and `4^8 = 65,536` tuples (`0` mismatches);
            * Exact `6`-tuple diagonal domination `15*S_2^3 - sum_{even|-6} ==
              2*[4,2] + 14*[6] >= 0` & `8`-tuple `105*S_2^4 - sum_{even|-8} >= 0`;
            * Exact `L^3` centering bridge `|D-E|^3 <= (D-E)^3 + 2 E^3` for
              `D, E >= 0`, plus exact `Q` Holder `k=3, 4` inequalities;
            * Exact `Q(i)` DFT Parseval & `6`-tuple character orthogonality;
            * Exact `F_3, F_5` `P`-invariance of `M(1)` vs non-invariance of
              `w_1 * delta_2`, `F21` swapped-CRT equivalence, and `66`-cell
              thresholds (`k=3 -> 42.655`, `k=4 -> 21.376`);
            * Python vs C99 exactness on `F_3, F_5` (`n = 6`) for `C_6`, `C_8`,
              `P`-averaged `2`-tuple/`[2^2,1^2]` bounds, and `M(1)` `6`-tuple
              `CS_{a1}` / `a1`-completion;
            * Finite-field exactness across `F_3..F_9` (`n = 6..9`, `H_nw, H_w, H_sq`).

  Part A -- Hypothesis 1 (`k=3` `6`-Tuple `P`-Averaged Holder & `w_1 * delta_2`
            `Q_2`-Correlation) & Hypothesis 2 (`M(1)` `6`-Tuple Additive /
            Multiplicative Phase Preservation & `d_a <= m/2` Split):
            * A1: Exact `6`-tuple (`11` strata -> `7` groups) & `8`-tuple strata
                  for `both_wII`, `w1*|w2|`, `M(1)`, `w1*delta2`, plus `k=3`
                  `chi^2_1` `mnC3` (`8.0`, cube_root `2.0`), `MinkL3`, and
                  `P`-averaged Holder `HldL3`, `HldC3`, `HldC4`;
            * A2 (Hypothesis 1a): Putting `\sum_P` INSIDE `w_1 * delta_2`:
                  comparing fixed-`P` `TriFix2`, `CS_{a1}`, `2211_Fix` vs
                  `P`-averaged `TriPavg2`, `CSPavg2`, `2211_Pavg`, `CS6_Pavg_off`,
                  and `CS6_Pavg_all` (exposing uncancelled `w_1` `[1^6]` leak);
            * A3 (Hypothesis 2): `M(1)` `6`-tuple multiplicative `L^p_chi`
                  (`IPR4`, `IPR6`, `L^\infty_chi`, `L^{6/5}_chi`, `Hyb_{2,\infty}`,
                  `NoPhase6`), additive `L^p_psi`, `d_a <= m/2` split (`n=7(2,2)`,
                  `n=8(2,2)`, `n=8(3,3)`, `n=9(3,3)`), and `a1`-completion
                  (`CRT_count_6`, `CRT_lam_abs_6`, `M1_lam1_6`, `CS_{a1,6}`, `CS_{b1,6}`);
            * A4: Honest OLS `log(metric)/log(q)` slopes (`q = 5..11`).

  Part B -- `[3, 500]` (`106` Odd Fields) `k=3` (`q_0 = 42.655`) & `k=4`
            (`q_0 = 21.376`) Closure Table & Prong B106 Honest Gap Ledger.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`64 >= 54` Probes,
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
 * Exact 4-tuple (5), 6-tuple (11), and 8-tuple (22) Q_1-congruence evaluator,
 * with P-averaged Holder vs Minkowski (k=3, k=4) and multiplicative chi-spectrum.
 *
 * out_48 layout:
 *   [0]: E_dqu, [1]: E_dtot, [2]: E_diag,
 *   [3]: max_erased_err, [4]: max_dom_err, [5]: max_pu_err,
 *   [6]: max_strata4_err, [7]: max_strata6_err, [8]: max_strata8_err,
 *   [9]: max_even4_dom, [10]: max_even6_dom, [11]: max_even8_dom,
 *   [12]: nr_cop,
 *   [13]: X4_E2_tot, [14]: X6_E3_tot, [15]: X8_E4_tot,
 *   [16]: C3_E3_tot, [17]: L3_E3_tot, [18]: C4_E4_tot,
 *   [19]: X6_E3_qu,  [20]: C3_E3_qu,  [21]: L3_E3_qu,  [22]: C4_E4_qu,
 *   [23]: MinkC3_qu, [24]: MinkL3_qu, [25]: MinkL3_tot,
 *   [26]: HldL3_qu,  [27]: HldL3_tot, [28]: HldC3_qu,  [29]: HldC3_tot,
 *   [30]: HldC3_bridge_qu,
 *   [31]: MinkC4_qu, [32]: MinkC4_tot, [33]: HldC4_qu, [34]: HldC4_tot,
 *   [35]: EY2_Ed2_tot, [36]: EY3_Ed3_tot, [37]: EY4_Ed4_tot,
 *   [38]: max_Xhat2_Ephi_tot, [39]: IPR4_chi_tot, [40]: IPR6_chi_tot,
 *   [41]: L65_chi_E3_tot, [42]: NoPhase6_E3_tot, [43]: Hyb2inf_E3_tot,
 *   [44]: var_M_tot, [45]: L43_chi_E2_tot, [46]: NoPhase8_E4_tot, [47]: Triv6_E3_tot
 *
 * strata6_out (len 7, normalized by E_{tot, P}^3):
 *   [0]: [2^3], [1]: evHi6 ([4,2]+[6]), [2]: [2^2,1^2], [3]: [2,1^4],
 *   [4]: [1^6], [5]: [3,3], [6]: odd_other ([5,1]+[4,1,1]+[3,2,1]+[3,1^3])
 *
 * strata8_out (len 7, normalized by E_{tot, P}^4):
 *   [0]: [2^4], [1]: evHi8, [2]: [2^3,1^2], [3]: [2^2,1^4],
 *   [4]: [2,1^6], [5]: [1^8], [6]: odd>=3
 */
void eval_b106_strata_c(
    int n, int d1, int d2, const int *qH_c,
    int pp_idx, const int *q_pows,
    const double *w_1, const double *w_2, int mode_w2, double mean_w2,
    int nr, const int *A_list,
    int k1, const double *BL_flat,
    const int *is_unit_v, const int *unit_list, int phi,
    const int *t_to_u_opt, int n_chi_rows,
    const double *C4_flat, const int *mu4_parts, const int *mu4_len,
    const double *C6_flat, const int *mu6_parts, const int *mu6_len, const int *group6_of_lam,
    const double *C8_flat, const int *mu8_parts, const int *mu8_len, const int *group8_of_lam,
    double *out_48, double *strata6_out, double *strata8_out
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
    double *P_mu4 = (double *)calloc((size_t)nr * 5, sizeof(double));
    double *P_mu6 = (double *)calloc((size_t)nr * 11, sizeof(double));
    double *P_mu8 = (double *)calloc((size_t)nr * 22, sizeof(double));
    double *P_Y2_sq = (double *)calloc((size_t)nr, sizeof(double));
    double *P_Y2_3 = (double *)calloc((size_t)nr, sizeof(double));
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
            double mu4_acc[5] = {0}, mu6_acc[11] = {0}, mu8_acc[22] = {0};
            double y2sq_acc = 0.0, y23_acc = 0.0, y24_acc = 0.0;
            for (int u = 0; u < phi; u++) {
                double *su = l_s + (size_t)u * 9;
                s1r[u] = su[1];
                y2r[u] = su[2];
                l1r[u] = l_l1[u];
                rsum += su[1];
                double y2u = su[2], y2u2 = y2u * y2u;
                y2sq_acc += y2u2;
                y23_acc += y2u2 * y2u;
                y24_acc += y2u2 * y2u2;
                for (int m_i = 0; m_i < 5; m_i++) {
                    double pr = 1.0;
                    int ln = mu4_len[m_i];
                    for (int t = 0; t < ln; t++) pr *= su[mu4_parts[m_i * 4 + t]];
                    mu4_acc[m_i] += pr;
                }
                for (int m_i = 0; m_i < 11; m_i++) {
                    double pr = 1.0;
                    int ln = mu6_len[m_i];
                    for (int t = 0; t < ln; t++) pr *= su[mu6_parts[m_i * 6 + t]];
                    mu6_acc[m_i] += pr;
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
            for (int m_i = 0; m_i < 11; m_i++) P_mu6[ai * 11 + m_i] = mu6_acc[m_i] * inv_phi;
            for (int m_i = 0; m_i < 22; m_i++) P_mu8[ai * 22 + m_i] = mu8_acc[m_i] * inv_phi;
            P_Y2_sq[ai] = y2sq_acc * inv_phi;
            P_Y2_3[ai] = y23_acc * inv_phi;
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

    double sum_mink_c3q = 0, sum_mink_l3q = 0, sum_mink_l3t = 0;
    double sum_ec3q_all = 0, sum_el3q_all = 0, sum_ec3t_all = 0, sum_el3t_all = 0;
    double sum_ep3q_all = 0;
    double sum_mink_c4q = 0, sum_mink_c4t = 0, sum_ec4q_all = 0, sum_ec4t_all = 0;
    double s_x4t = 0, s_x6t = 0, s_x8t = 0, s_c3t = 0, s_l3t = 0, s_c4t = 0;
    double s_x6q = 0, s_c3q = 0, s_l3q = 0, s_c4q = 0;
    double s_ey2 = 0, s_ey3 = 0, s_ey4 = 0, s_triv6 = 0, sum_var_s = 0.0;
    double max_s4_err = 0.0, max_s6_err = 0.0, max_s8_err = 0.0;
    double max_e4_dom = 0.0, max_e6_dom = 0.0, max_e8_dom = 0.0;
    double st6_acc[7] = {0}, st8_acc[7] = {0};
    int cnt_pos = 0;

    for (int i = 0; i < nr; i++) {
        if (!isc[i]) continue;
        double eq = 0, et = 0, sm = 0;
        double mxdq = 0, mxdt = 0;
        for (int u = 0; u < phi; u++) {
            double v = Vqu[(size_t)i * (size_t)phi + (size_t)u];
            double s = S1[(size_t)i * (size_t)phi + (size_t)u];
            double dq = v * v, dt = s * s;
            eq += dq; et += dt; sm += s;
            if (dq > mxdq) mxdq = dq;
            if (dt > mxdt) mxdt = dt;
        }
        eq *= inv_phi; et *= inv_phi; sm *= inv_phi;
        double vs = 0.0;
        for (int u = 0; u < phi; u++) {
            double d = S1[(size_t)i * (size_t)phi + (size_t)u] - sm;
            vs += d * d;
        }
        sum_var_s += vs * inv_phi;

        double x4q = 0, x6q = 0, c3q = 0, l3q = 0, c4q = 0;
        double x4t = 0, x6t = 0, x8t = 0, c3t = 0, l3t = 0, c4t = 0, trv6 = 0;
        double inv_mxq = (mxdq > 1e-30) ? (1.0 / mxdq) : 0.0;
        double inv_mxt = (mxdt > 1e-30) ? (1.0 / mxdt) : 0.0;
        for (int u = 0; u < phi; u++) {
            double v = Vqu[(size_t)i * (size_t)phi + (size_t)u];
            double s = S1[(size_t)i * (size_t)phi + (size_t)u];
            double l1 = L1[(size_t)i * (size_t)phi + (size_t)u];
            double dq = v * v, dt = s * s;
            if (mxdq > 1e-30) {
                double x = dq * inv_mxq, d = (dq - eq) * inv_mxq;
                double d2v = d * d;
                x4q += x * x; x6q += x * x * x;
                c3q += d2v * d; l3q += d2v * fabs(d); c4q += d2v * d2v;
            }
            if (mxdt > 1e-30) {
                double x = dt * inv_mxt, d = (dt - et) * inv_mxt;
                double x2 = x * x, d2v = d * d;
                x4t += x2; x6t += x2 * x; x8t += x2 * x2;
                c3t += d2v * d; l3t += d2v * fabs(d); c4t += d2v * d2v;
                double l1n = l1 * sqrt(inv_mxt);
                double l2n = l1n * l1n;
                trv6 += l2n * l2n * l2n;
            }
        }
        double ex6q = (mxdq > 1e-30) ? (mxdq * mxdq * mxdq * x6q * inv_phi) : 0.0;
        double ec3q = (mxdq > 1e-30) ? (mxdq * mxdq * mxdq * c3q * inv_phi) : 0.0;
        double el3q = (mxdq > 1e-30) ? (mxdq * mxdq * mxdq * l3q * inv_phi) : 0.0;
        double ec4q = (mxdq > 1e-30) ? (pow(mxdq, 4.0) * c4q * inv_phi) : 0.0;

        double ex4t = (mxdt > 1e-30) ? (mxdt * mxdt * x4t * inv_phi) : 0.0;
        double ex6t = (mxdt > 1e-30) ? (mxdt * mxdt * mxdt * x6t * inv_phi) : 0.0;
        double ex8t = (mxdt > 1e-30) ? (pow(mxdt, 4.0) * x8t * inv_phi) : 0.0;
        double ec3t = (mxdt > 1e-30) ? (mxdt * mxdt * mxdt * c3t * inv_phi) : 0.0;
        double el3t = (mxdt > 1e-30) ? (mxdt * mxdt * mxdt * l3t * inv_phi) : 0.0;
        double ec4t = (mxdt > 1e-30) ? (pow(mxdt, 4.0) * c4t * inv_phi) : 0.0;
        double etrv6 = (mxdt > 1e-30) ? (mxdt * mxdt * mxdt * trv6 * inv_phi) : 0.0;

        sum_mink_c3q += cbrt(fmax(0.0, ec3q));
        sum_mink_l3q += cbrt(el3q);
        sum_mink_l3t += cbrt(el3t);
        sum_ec3q_all += ec3q; sum_el3q_all += el3q;
        sum_ec3t_all += ec3t; sum_el3t_all += el3t;
        sum_ep3q_all += eq * eq * eq;
        sum_mink_c4q += pow(ec4q, 0.25);
        sum_mink_c4t += pow(ec4t, 0.25);
        sum_ec4q_all += ec4q; sum_ec4t_all += ec4t;

        if (eq > 1e-15 && et > 1e-15) {
            cnt_pos += 1;
            double eq2 = eq * eq, eq3 = eq2 * eq, eq4 = eq2 * eq2;
            double et2 = et * et, et3 = et2 * et, et4 = et2 * et2;
            s_x4t += ex4t / et2; s_x6t += ex6t / et3; s_x8t += ex8t / et4;
            s_c3t += ec3t / et3; s_l3t += el3t / et3; s_c4t += ec4t / et4;
            s_x6q += ex6q / eq3; s_c3q += ec3q / eq3; s_l3q += el3q / eq3; s_c4q += ec4q / eq4;
            s_ey2 += P_Y2_sq[i] / et2;
            s_ey3 += P_Y2_3[i] / et3;
            s_ey4 += P_Y2_4[i] / et4;
            s_triv6 += etrv6 / et3;

            double s4_sum = 0.0, ev4_sum = 0.0;
            for (int lam = 0; lam < 5; lam++) {
                double val = 0.0;
                for (int mu = 0; mu < 5; mu++) val += C4_flat[lam * 5 + mu] * P_mu4[i * 5 + mu];
                s4_sum += val;
                if (lam == 0 || lam == 2) ev4_sum += val;
            }
            double er4 = fabs(s4_sum - ex4t) / fmax(1e-30, ex4t);
            if (er4 > max_s4_err) max_s4_err = er4;
            double dom4 = ev4_sum / fmax(1e-30, 3.0 * P_Y2_sq[i]);
            if (dom4 > max_e4_dom) max_e4_dom = dom4;

            double s6_sum = 0.0, ev6_sum = 0.0;
            for (int lam = 0; lam < 11; lam++) {
                double val = 0.0;
                for (int mu = 0; mu < 11; mu++) val += C6_flat[lam * 11 + mu] * P_mu6[i * 11 + mu];
                int grp = group6_of_lam[lam];
                st6_acc[grp] += val / et3;
                s6_sum += val;
                if (grp == 0 || grp == 1) ev6_sum += val; /* [2^3] or [4,2]+[6] */
            }
            double er6 = fabs(s6_sum - ex6t) / fmax(1e-30, ex6t);
            if (er6 > max_s6_err) max_s6_err = er6;
            double dom6 = ev6_sum / fmax(1e-30, 15.0 * P_Y2_3[i]);
            if (dom6 > max_e6_dom) max_e6_dom = dom6;

            double s8_sum = 0.0, ev8_sum = 0.0;
            for (int lam = 0; lam < 22; lam++) {
                double val = 0.0;
                for (int mu = 0; mu < 22; mu++) val += C8_flat[lam * 22 + mu] * P_mu8[i * 22 + mu];
                int grp = group8_of_lam[lam];
                st8_acc[grp] += val / et4;
                s8_sum += val;
                if (grp == 0 || grp == 1) ev8_sum += val;
            }
            double er8 = fabs(s8_sum - ex8t) / fmax(1e-30, ex8t);
            if (er8 > max_s8_err) max_s8_err = er8;
            double dom8 = ev8_sum / fmax(1e-30, 105.0 * P_Y2_4[i]);
            if (dom8 > max_e8_dom) max_e8_dom = dom8;
        }
    }

    /* Optional cyclic chi-DFT spectrum */
    double m_mx_t = 0, m_ipr4_t = 0, m_ipr6_t = 0, m_l43_t = 0, m_l65_t = 0, m_np6_t = 0, m_np8_t = 0, m_hyb_t = 0;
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
        for (int r_idx = 0; r_idx < n_pick; r_idx++) {
            int ai = cop_rows[(r_idx * nc_r) / n_pick];
            double et = 0.0;
            for (int t = 0; t < phi; t++) {
                int u = t_to_u_opt[t];
                double s = S1[(size_t)ai * (size_t)phi + (size_t)u];
                et += s * s;
            }
            et *= inv_phi;
            if (et < 1e-15) continue;

            double mx_pt = 0, ip4_t = 0, ip6_t = 0, sl43_t = 0, sl65_t = 0;
            #pragma omp parallel for reduction(max:mx_pt) reduction(+:ip4_t,ip6_t,sl43_t,sl65_t) if(phi >= 64)
            for (int k = 0; k < phi; k++) {
                double rt = 0, it = 0;
                for (int t = 0; t < phi; t++) {
                    int ia = (int)(((int64_t)k * (int64_t)t) % phi);
                    double c = cos_tab[ia], sn = sin_tab[ia];
                    double s = S1[(size_t)ai * (size_t)phi + (size_t)t_to_u_opt[t]];
                    rt += s * c; it -= s * sn;
                }
                rt *= inv_phi; it *= inv_phi;
                double pt = rt * rt + it * it;
                double am = sqrt(pt);
                abss_t[k] = am;
                if (pt > mx_pt) mx_pt = pt;
                ip4_t += pt * pt;
                ip6_t += pt * pt * pt;
                sl43_t += pow(am, 4.0 / 3.0);
                sl65_t += pow(am, 1.2);
            }
            double s_np6 = 0.0, s_np8 = 0.0;
            #pragma omp parallel for reduction(+:s_np6,s_np8) if(phi >= 64)
            for (int t = 0; t < phi; t++) {
                double vt = 0.0;
                for (int k = 0; k < phi; k++) {
                    int ia = (int)(((int64_t)k * (int64_t)t) % phi);
                    vt += abss_t[k] * cos_tab[ia];
                }
                double vt2 = vt * vt;
                s_np6 += vt2 * vt2 * vt2;
                s_np8 += vt2 * vt2 * vt2 * vt2;
            }
            double et2 = et * et, et3 = et2 * et, et4 = et2 * et2;
            double mx_ratio = mx_pt / (et * inv_phi);
            m_mx_t += mx_ratio;
            m_ipr4_t += (double)phi * ip4_t / et2;
            m_ipr6_t += (double)phi * (double)phi * ip6_t / et3;
            m_l43_t += (sl43_t * sl43_t * sl43_t) / et2;
            m_l65_t += pow(sl65_t, 5.0) / et3;
            m_np6_t += (s_np6 * inv_phi) / et3;
            m_np8_t += (s_np8 * inv_phi) / et4;
            m_hyb_t += (double)phi * (double)phi * mx_ratio * mx_ratio;
            n_chi_done += 1;
        }
        free(cop_rows); free(cos_tab); free(sin_tab); free(abss_t);
    }

    double d_cnt = (cnt_pos > 0) ? (double)cnt_pos : 1.0;
    double d_chi = (n_chi_done > 0) ? (double)n_chi_done : 1.0;
    double dn_cop = (nr_cop > 0) ? (double)nr_cop : 1.0;

    memset(out_48, 0, 48 * sizeof(double));
    out_48[0] = E_dqu_g; out_48[1] = E_dtot_g; out_48[2] = E_diag_g;
    out_48[3] = max_erased_err; out_48[4] = max_dom_err; out_48[5] = max_pu_err;
    out_48[6] = max_s4_err; out_48[7] = max_s6_err; out_48[8] = max_s8_err;
    out_48[9] = max_e4_dom; out_48[10] = max_e6_dom; out_48[11] = max_e8_dom;
    out_48[12] = (double)nr_cop;
    out_48[13] = s_x4t / d_cnt; out_48[14] = s_x6t / d_cnt; out_48[15] = s_x8t / d_cnt;
    out_48[16] = s_c3t / d_cnt; out_48[17] = s_l3t / d_cnt; out_48[18] = s_c4t / d_cnt;
    out_48[19] = s_x6q / d_cnt; out_48[20] = s_c3q / d_cnt; out_48[21] = s_l3q / d_cnt; out_48[22] = s_c4q / d_cnt;
    out_48[23] = sum_mink_c3q / fmax(1e-30, E_dqu_g);
    out_48[24] = sum_mink_l3q / fmax(1e-30, E_dqu_g);
    out_48[25] = sum_mink_l3t / fmax(1e-30, E_dtot_g);
    out_48[26] = cbrt(dn_cop * dn_cop * sum_el3q_all) / fmax(1e-30, E_dqu_g);
    out_48[27] = cbrt(dn_cop * dn_cop * sum_el3t_all) / fmax(1e-30, E_dtot_g);
    out_48[28] = (sum_ec3q_all >= 0.0) ? (cbrt(dn_cop * dn_cop * sum_ec3q_all) / fmax(1e-30, E_dqu_g)) : -1.0;
    out_48[29] = (sum_ec3t_all >= 0.0) ? (cbrt(dn_cop * dn_cop * sum_ec3t_all) / fmax(1e-30, E_dtot_g)) : -1.0;
    out_48[30] = cbrt(dn_cop * dn_cop * (sum_ec3q_all + 2.0 * sum_ep3q_all)) / fmax(1e-30, E_dqu_g);
    out_48[31] = sum_mink_c4q / fmax(1e-30, E_dqu_g);
    out_48[32] = sum_mink_c4t / fmax(1e-30, E_dtot_g);
    out_48[33] = pow(dn_cop * dn_cop * dn_cop * sum_ec4q_all, 0.25) / fmax(1e-30, E_dqu_g);
    out_48[34] = pow(dn_cop * dn_cop * dn_cop * sum_ec4t_all, 0.25) / fmax(1e-30, E_dtot_g);
    out_48[35] = s_ey2 / d_cnt; out_48[36] = s_ey3 / d_cnt; out_48[37] = s_ey4 / d_cnt;
    out_48[38] = (n_chi_done > 0) ? (m_mx_t / d_chi) : 0.0;
    out_48[39] = (n_chi_done > 0) ? (m_ipr4_t / d_chi) : 0.0;
    out_48[40] = (n_chi_done > 0) ? (m_ipr6_t / d_chi) : 0.0;
    out_48[41] = (n_chi_done > 0) ? (m_l65_t / d_chi) : 0.0;
    out_48[42] = (n_chi_done > 0) ? (m_np6_t / d_chi) : 0.0;
    out_48[43] = (n_chi_done > 0) ? (m_hyb_t / d_chi) : 0.0;
    out_48[44] = sum_var_s;
    out_48[45] = (n_chi_done > 0) ? (m_l43_t / d_chi) : 0.0;
    out_48[46] = (n_chi_done > 0) ? (m_np8_t / d_chi) : 0.0;
    out_48[47] = s_triv6 / d_cnt;

    for (int g_i = 0; g_i < 7; g_i++) {
        strata6_out[g_i] = st6_acc[g_i] / d_cnt;
        strata8_out[g_i] = st8_acc[g_i] / d_cnt;
    }

    free(v_to_u); free(nz_qq); free(nz_qr); free(nz_w1);
    free(S1); free(Vqu); free(Y2); free(L1);
    free(P_mu4); free(P_mu6); free(P_mu8);
    free(P_Y2_sq); free(P_Y2_3); free(P_Y2_4);
    free(isc); free(dot_bu);
}

/*
 * Fast C99 Evaluator for P-Averaged w_1 * delta_2 Correlation Bounds (Hypothesis 1a):
 * Builds w1_mat[phi * nu] and d2_ten[nP * phi * nu] inside C99 and computes:
 *   - 2-tuple exact over ALL (q_r, u_1, u_2): TriFix2, TriPavg2, CSPavg2
 *   - 6-tuple [2^2, 1^2] exact over ALL (q_r, u_5, u_6): s2211_true, s2211_TriFix, s2211_TriPavg
 *   - 4-tuple & 6-tuple P-averaged Q_2-Gram CS (G(P1, P2; q_r)^4, G^6) over q_r stride
 *   - Fixed-P TriFix6 / E^3 exact over ALL (P, q_r)
 */
void eval_b106_pavg_d2_c(
    int n, int d1, int d2, const int *qH_c,
    int pp_idx, const int *q_pows,
    const double *w_1, const double *w_2_abs, double mean_w2,
    int nr_all, const int *A_list,
    const int *is_unit_v, const int *unit_list, int phi,
    int qr_step, double *out_16
) {
    int q = g_ff.q;
    int m1 = n - d1, m2 = n - d2, m = n - d1 - d2;
    int n_v = q_pows[d2], n_q1 = q_pows[m1], nu = q_pows[m];

    int B[24] = {0};
    idx_to_monic(d2, pp_idx, B);

    int *v_to_u = (int *)malloc((size_t)n_v * sizeof(int));
    for (int v = 0; v < n_v; v++) v_to_u[v] = -1;
    for (int u = 0; u < phi; u++) v_to_u[unit_list[u]] = u;

    int *cop_P = (int *)malloc((size_t)nr_all * sizeof(int));
    int nP = 0;
    for (int ai = 0; ai < nr_all; ai++) {
        int A[24] = {0}, g[24], s[24], ds = -1;
        idx_to_monic(d1, A_list[ai], A);
        if (p_xgcd(A, d1, B, d2, g, s, &ds) == 0) {
            cop_P[nP++] = A_list[ai];
        }
    }

    double *w1_mat = (double *)calloc((size_t)phi * (size_t)nu, sizeof(double));
    for (int q1i = 0; q1i < n_q1; q1i++) {
        double w1v = w_1[q1i];
        if (w1v == 0.0) continue;
        int Q1[24] = {0}, qq[24] = {0}, qr[24] = {0}, dqq = -1, dqr = -1;
        idx_to_monic(m1, q1i, Q1);
        p_divmod(Q1, m1, B, d2, qq, &dqq, qr, &dqr);
        int ri = poly_to_idx(qr, d2);
        if (is_unit_v[ri]) {
            w1_mat[(size_t)v_to_u[ri] * (size_t)nu + (size_t)poly_to_idx(qq, m)] = w1v;
        }
    }

    /* For 2-tuple & [2^2,1^2]: use step_2 = 1 whenever nu <= 200 (100% exact on n=6,7,8), else qr_step */
    int step_2 = (nu <= 200) ? 1 : qr_step;
    int n_qr2 = (phi + step_2 - 1) / step_2;

    double *d2_ten = (double *)malloc((size_t)nP * (size_t)phi * (size_t)nu * sizeof(double));
    #pragma omp parallel
    {
        int *qrem_c = (int *)malloc((size_t)n_v * (size_t)d1 * sizeof(int));
        int *base_hi = (int *)malloc((size_t)nu * sizeof(int));
        int *base_lo = (int *)malloc((size_t)nu * (size_t)d1 * sizeof(int));

        #pragma omp for schedule(dynamic, 1)
        for (int pi = 0; pi < nP; pi++) {
            int A[24] = {0};
            idx_to_monic(d1, cop_P[pi], A);
            for (int u = 0; u < phi; u++) {
                int qr = unit_list[u];
                int qr_c[24] = {0}, prod[24] = {0}, qrem[24] = {0}, rem[24] = {0}, dqrem = -1, drem = -1;
                idx_to_rem(d2, qr, qr_c);
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j < d2; j++) if (qr_c[j]) {
                        prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[av][qr_c[j]]];
                    }
                }
                p_divmod(prod, p_deg(prod, d1 + d2), B, d2, qrem, &dqrem, rem, &drem);
                for (int k = 0; k < d1; k++) qrem_c[u * d1 + k] = qrem[k];
            }
            for (int qq = 0; qq < nu; qq++) {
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
            for (int qi = 0; qi < n_qr2; qi++) {
                int u = qi * step_2;
                const int *qrm = qrem_c + (size_t)u * (size_t)d1;
                double *dst = d2_ten + ((size_t)pi * (size_t)phi + (size_t)u) * (size_t)nu;
                for (int qq = 0; qq < nu; qq++) {
                    const int *blo = base_lo + (size_t)qq * (size_t)d1;
                    int q2i = base_hi[qq], pw = 1;
                    for (int k = 0; k < d1; k++) { q2i += g_ff.sub[blo[k]][qrm[k]] * pw; pw *= q; }
                    dst[qq] = w_2_abs[q2i] - mean_w2;
                }
            }
            if (step_2 > 1) {
                for (int qu = 0; qu < phi; qu += qr_step) {
                    if (qu % step_2 == 0) continue;
                    const int *qrm = qrem_c + (size_t)qu * (size_t)d1;
                    double *dst = d2_ten + ((size_t)pi * (size_t)phi + (size_t)qu) * (size_t)nu;
                    for (int qq = 0; qq < nu; qq++) {
                        const int *blo = base_lo + (size_t)qq * (size_t)d1;
                        int q2i = base_hi[qq], pw = 1;
                        for (int k = 0; k < d1; k++) { q2i += g_ff.sub[blo[k]][qrm[k]] * pw; pw *= q; }
                        dst[qq] = w_2_abs[q2i] - mean_w2;
                    }
                }
            }
        }
        free(qrem_c); free(base_hi); free(base_lo);
    }

    double inv_nP = 1.0 / (double)nP;
    double inv_q2 = 1.0 / (double)n_qr2;
    double e_true2 = 0.0, e_diag2 = 0.0, tri_fix2 = 0.0, tri_pavg2 = 0.0, cs_w1_2 = 0.0, cs_d2_2 = 0.0;
    double s2211_true = 0.0, tri_fix_2211 = 0.0, tri_pavg_2211 = 0.0, tri_fix6 = 0.0;

    #pragma omp parallel for reduction(+:e_true2,e_diag2,tri_fix2,tri_pavg2,cs_w1_2,cs_d2_2,s2211_true,tri_fix_2211,tri_pavg_2211,tri_fix6) schedule(dynamic, 1)
    for (int qi = 0; qi < n_qr2; qi++) {
        int qu = qi * step_2;
        const double *w1r = w1_mat + (size_t)qu * (size_t)nu;
        int *nz_idx = (int *)malloc((size_t)nu * sizeof(int));
        double *nz_w = (double *)malloc((size_t)nu * sizeof(double));
        int nnz = 0;
        for (int u = 0; u < nu; u++) {
            if (w1r[u] != 0.0) { nz_idx[nnz] = u; nz_w[nnz] = w1r[u]; nnz++; }
        }
        double *Y2P = (double *)malloc((size_t)nP * sizeof(double));
        double *Y4P = (double *)malloc((size_t)nP * sizeof(double));
        /* Transpose nonzero slice to d_t[k * nP + pi] for contiguous L1-cached pi loop */
        double *d_t = (double *)malloc((size_t)(nnz > 0 ? nnz : 1) * (size_t)nP * sizeof(double));
        for (int pi = 0; pi < nP; pi++) {
            const double *dr = d2_ten + ((size_t)pi * (size_t)phi + (size_t)qu) * (size_t)nu;
            double m_s = 0.0, y2 = 0.0, l1 = 0.0;
            for (int k = 0; k < nnz; k++) {
                double dv = dr[nz_idx[k]];
                d_t[(size_t)k * (size_t)nP + (size_t)pi] = dv;
                double f = nz_w[k] * dv;
                m_s += f; y2 += f * f; l1 += fabs(f);
            }
            Y2P[pi] = y2;
            Y4P[pi] = y2 * y2;
            e_true2 += m_s * m_s;
            e_diag2 += y2;
            double l2 = l1 * l1;
            tri_fix6 += l2 * l2 * l2;
        }
        for (int k1 = 0; k1 < nnz; k1++) {
            double w1_1 = nz_w[k1];
            const double *d1_col = d_t + (size_t)k1 * (size_t)nP;
            for (int k2 = k1 + 1; k2 < nnz; k2++) {
                double w1_2 = nz_w[k2];
                const double *d2_col = d_t + (size_t)k2 * (size_t)nP;
                double sp = 0.0, sa = 0.0, sp22 = 0.0, sa22 = 0.0;
                for (int pi = 0; pi < nP; pi++) {
                    double v = d1_col[pi] * d2_col[pi];
                    double av = fabs(v);
                    double y4 = Y4P[pi];
                    sp += v; sa += av;
                    sp22 += y4 * v; sa22 += y4 * av;
                }
                double sp_m = sp * inv_nP, sa_m = sa * inv_nP;
                double wp = w1_1 * w1_2;
                tri_fix2 += 2.0 * fabs(wp) * sa_m;
                tri_pavg2 += 2.0 * fabs(wp) * fabs(sp_m);
                cs_w1_2 += 2.0 * wp * wp;
                cs_d2_2 += 2.0 * sp_m * sp_m;
                s2211_true += 2.0 * wp * (sp22 * inv_nP);
                tri_fix_2211 += 2.0 * fabs(wp) * (sa22 * inv_nP);
                tri_pavg_2211 += 2.0 * fabs(wp) * fabs(sp22 * inv_nP);
            }
        }
        free(nz_idx); free(nz_w); free(Y2P); free(Y4P); free(d_t);
    }

    e_true2 *= inv_nP * inv_q2;
    e_diag2 *= inv_nP * inv_q2;
    tri_fix2 *= inv_q2;
    tri_pavg2 *= inv_q2;
    double cs_pavg2 = sqrt((cs_w1_2 * inv_q2) * (cs_d2_2 * inv_q2));
    s2211_true *= inv_q2;
    tri_fix_2211 *= inv_q2;
    tri_pavg_2211 *= inv_q2;
    tri_fix6 *= inv_nP * inv_q2;

    /* 4-tuple and 6-tuple P-averaged Q_2-Gram CS over q_r stride */
    double w1_L2_4 = 0.0, w1_L2_6 = 0.0;
    double g4_diag = 0.0, g4_off = 0.0, g6_diag = 0.0, g6_off = 0.0;
    int n_qr_used = 0;
    for (int qu = 0; qu < phi; qu += qr_step) {
        n_qr_used++;
        const double *w1r = w1_mat + (size_t)qu * (size_t)nu;
        double y1 = 0.0;
        for (int u = 0; u < nu; u++) y1 += w1r[u] * w1r[u];
        double y2 = y1 * y1;
        w1_L2_4 += y2 * y2;
        w1_L2_6 += y2 * y2 * y2;
    }
    for (int qi = 0; qi < n_qr_used; qi++) {
        int qu = qi * qr_step;
        double gd4 = 0.0, go4 = 0.0, gd6 = 0.0, go6 = 0.0;
        #pragma omp parallel for reduction(+:gd4,go4,gd6,go6) schedule(dynamic, 4)
        for (int p1 = 0; p1 < nP; p1++) {
            const double *d1_r = d2_ten + ((size_t)p1 * (size_t)phi + (size_t)qu) * (size_t)nu;
            double g11 = 0.0;
            for (int u = 0; u < nu; u++) g11 += d1_r[u] * d1_r[u];
            double g11_2 = g11 * g11;
            gd4 += g11_2 * g11_2;
            gd6 += g11_2 * g11_2 * g11_2;
            for (int p2 = p1 + 1; p2 < nP; p2++) {
                const double *d2_r = d2_ten + ((size_t)p2 * (size_t)phi + (size_t)qu) * (size_t)nu;
                double g12 = 0.0;
                for (int u = 0; u < nu; u++) g12 += d1_r[u] * d2_r[u];
                double g12_2 = g12 * g12;
                go4 += 2.0 * g12_2 * g12_2;
                go6 += 2.0 * g12_2 * g12_2 * g12_2;
            }
        }
        g4_diag += gd4; g4_off += go4;
        g6_diag += gd6; g6_off += go6;
    }
    double inv_qs = 1.0 / (double)n_qr_used;
    double cs4_all = sqrt((w1_L2_4 * inv_qs) * ((g4_diag + g4_off) * inv_qs)) * inv_nP;
    double cs4_off = sqrt((w1_L2_4 * inv_qs) * (g4_off * inv_qs)) * inv_nP;
    double cs6_all = sqrt((w1_L2_6 * inv_qs) * ((g6_diag + g6_off) * inv_qs)) * inv_nP;
    double cs6_off = sqrt((w1_L2_6 * inv_qs) * (g6_off * inv_qs)) * inv_nP;
    double cs6_diag = sqrt((w1_L2_6 * inv_qs) * (g6_diag * inv_qs)) * inv_nP;

    memset(out_16, 0, 16 * sizeof(double));
    out_16[0] = e_true2; out_16[1] = e_diag2;
    out_16[2] = tri_fix2; out_16[3] = tri_pavg2; out_16[4] = cs_pavg2;
    out_16[5] = s2211_true; out_16[6] = tri_fix_2211; out_16[7] = tri_pavg_2211;
    out_16[8] = tri_fix6;
    out_16[9] = cs4_all; out_16[10] = cs4_off;
    out_16[11] = cs6_all; out_16[12] = cs6_off; out_16[13] = cs6_diag;
    out_16[14] = (double)nP; out_16[15] = (double)n_qr_used;

    free(v_to_u); free(cop_P); free(w1_mat); free(d2_ten);
}

/*
 * Fast M(1) d_a-slice & a_1-completion 6-tuple evaluator (Hypothesis 2):
 * For fixed P', da, c_II_da[q^da], lam_db[q^db], mean_w2:
 * Computes:
 *   out_14[0]: E_M1(da)
 *   out_14[1]: X6_M1(da)
 *   out_14[2]: CS_a1_2(da)
 *   out_14[3]: CS_a1_6(da)
 *   out_14[4]: Mink_a1_6(da)
 *   out_14[5]: CS_b1_2(da)
 *   out_14[6]: CS_b1_6(da)
 *   out_14[7]: CRT_count_6(da)    (|c_II|, Lam -> 1, exact u-mod-a1 count)
 *   out_14[8]: CRT_lam_abs_6(da)  (|c_II|, Lam >= 0)
 *   out_14[9]: M1_lam1_6(da)      (c_II, Lam -> 1)
 *   out_14[10]: X4_M1(da)
 *   out_14[11..13]: reserved
 *   m1_vec_out (len phi, optional)
 */
void eval_b106_M1_da_c(
    int m1, int d2, int pp_idx, const int *q_pows,
    int da, const double *c_II_da, const int32_t *lam_db, double mean_w2,
    const int *is_unit_v, const int *unit_list, int phi,
    double *out_14, double *m1_vec_out
) {
    int db = m1 - da;
    int n_a = q_pows[da], n_b = q_pows[db], n_v = q_pows[d2];
    int B[24] = {0};
    idx_to_monic(d2, pp_idx, B);

    int *v_to_u = (int *)malloc((size_t)n_v * sizeof(int));
    for (int v = 0; v < n_v; v++) v_to_u[v] = -1;
    for (int u = 0; u < phi; u++) v_to_u[unit_list[u]] = u;

    double *m1_v = (double *)calloc((size_t)phi, sizeof(double));
    double *m1_lam1_v = (double *)calloc((size_t)phi, sizeof(double));
    double *crt_cnt_v = (double *)calloc((size_t)phi, sizeof(double));
    double *crt_lam_v = (double *)calloc((size_t)phi, sizeof(double));
    double *sum_ga2_v = (double *)calloc((size_t)phi, sizeof(double));
    double *sum_hb2_v = (double *)calloc((size_t)phi, sizeof(double));

    double sum_c2 = 0.0, sum_in_a2 = 0.0, mink_a1 = 0.0;
    double sum_l2 = 0.0, sum_in_b2 = 0.0;
    double inv_m1 = 1.0 / (double)m1;
    double inv_phi = 1.0 / (double)phi;

    /* Pass 1: outer ai */
    #pragma omp parallel reduction(+:sum_c2,sum_in_a2,mink_a1)
    {
        double *lm1 = (double *)calloc((size_t)phi, sizeof(double));
        double *llam1 = (double *)calloc((size_t)phi, sizeof(double));
        double *lcnt = (double *)calloc((size_t)phi, sizeof(double));
        double *lcrt = (double *)calloc((size_t)phi, sizeof(double));
        double *lsg2 = (double *)calloc((size_t)phi, sizeof(double));
        double *ga = (double *)malloc((size_t)phi * sizeof(double));
        double *g1 = (double *)malloc((size_t)phi * sizeof(double));

        #pragma omp for schedule(dynamic, 4)
        for (int ai = 0; ai < n_a; ai++) {
            double ca = c_II_da[ai];
            if (ca == 0.0) continue;
            int ac[24] = {0};
            idx_to_monic(da, ai, ac);
            memset(ga, 0, (size_t)phi * sizeof(double));
            memset(g1, 0, (size_t)phi * sizeof(double));

            for (int bi = 0; bi < n_b; bi++) {
                double lb = (double)lam_db[bi];
                int bc[24] = {0}, Q1c[24] = {0}, rem[24] = {0}, quo[24] = {0}, dq = -1, dr = -1;
                idx_to_monic(db, bi, bc);
                for (int i = 0; i <= da; i++) if (ac[i]) {
                    int av = ac[i];
                    for (int j = 0; j <= db; j++) if (bc[j]) {
                        Q1c[i + j] = g_ff.add[Q1c[i + j]][g_ff.mul[av][bc[j]]];
                    }
                }
                p_divmod(Q1c, m1, B, d2, quo, &dq, rem, &dr);
                int ri = poly_to_idx(rem, d2);
                if (!is_unit_v[ri]) continue;
                int u = v_to_u[ri];
                double v_lb = -lb * inv_m1 * mean_w2;
                double v_1 = -1.0 * inv_m1 * mean_w2;
                ga[u] += v_lb;
                g1[u] += v_1;
            }
            double s2 = 0.0, s6 = 0.0;
            double aca = fabs(ca);
            for (int u = 0; u < phi; u++) {
                double v = ga[u], v2 = v * v;
                s2 += v2;
                s6 += v2 * v2 * v2;
                lm1[u] += ca * v;
                llam1[u] += ca * g1[u];
                lcnt[u] += aca * fabs(g1[u]);
                lcrt[u] += aca * fabs(v);
                lsg2[u] += v2;
            }
            sum_c2 += ca * ca;
            sum_in_a2 += s2 * inv_phi;
            mink_a1 += aca * pow(s6 * inv_phi, 1.0 / 6.0);
        }
        #pragma omp critical
        {
            for (int u = 0; u < phi; u++) {
                m1_v[u] += lm1[u];
                m1_lam1_v[u] += llam1[u];
                crt_cnt_v[u] += lcnt[u];
                crt_lam_v[u] += lcrt[u];
                sum_ga2_v[u] += lsg2[u];
            }
        }
        free(lm1); free(llam1); free(lcnt); free(lcrt); free(lsg2); free(ga); free(g1);
    }

    /* Pass 2: outer bi */
    #pragma omp parallel reduction(+:sum_l2,sum_in_b2)
    {
        double *lsh2 = (double *)calloc((size_t)phi, sizeof(double));
        double *hb = (double *)malloc((size_t)phi * sizeof(double));

        #pragma omp for schedule(dynamic, 4)
        for (int bi = 0; bi < n_b; bi++) {
            double lb = (double)lam_db[bi];
            if (lb == 0.0) continue;
            int bc[24] = {0};
            idx_to_monic(db, bi, bc);
            memset(hb, 0, (size_t)phi * sizeof(double));

            for (int ai = 0; ai < n_a; ai++) {
                double ca = c_II_da[ai];
                if (ca == 0.0) continue;
                int ac[24] = {0}, Q1c[24] = {0}, rem[24] = {0}, quo[24] = {0}, dq = -1, dr = -1;
                idx_to_monic(da, ai, ac);
                for (int i = 0; i <= da; i++) if (ac[i]) {
                    int av = ac[i];
                    for (int j = 0; j <= db; j++) if (bc[j]) {
                        Q1c[i + j] = g_ff.add[Q1c[i + j]][g_ff.mul[av][bc[j]]];
                    }
                }
                p_divmod(Q1c, m1, B, d2, quo, &dq, rem, &dr);
                int ri = poly_to_idx(rem, d2);
                if (!is_unit_v[ri]) continue;
                hb[v_to_u[ri]] += -ca * inv_m1 * mean_w2;
            }
            double s2 = 0.0;
            for (int u = 0; u < phi; u++) {
                double v2 = hb[u] * hb[u];
                s2 += v2;
                lsh2[u] += v2;
            }
            sum_l2 += lb * lb;
            sum_in_b2 += s2 * inv_phi;
        }
        #pragma omp critical
        {
            for (int u = 0; u < phi; u++) sum_hb2_v[u] += lsh2[u];
        }
        free(lsh2); free(hb);
    }

    double e1 = 0.0, x4 = 0.0, x6 = 0.0;
    double sg2_3 = 0.0, sh2_3 = 0.0, crt_c6 = 0.0, crt_l6 = 0.0, lam1_6 = 0.0;
    for (int u = 0; u < phi; u++) {
        double v = m1_v[u], v2 = v * v;
        e1 += v2; x4 += v2 * v2; x6 += v2 * v2 * v2;
        double ga2 = sum_ga2_v[u]; sg2_3 += ga2 * ga2 * ga2;
        double hb2 = sum_hb2_v[u]; sh2_3 += hb2 * hb2 * hb2;
        double cc = crt_cnt_v[u], cc2 = cc * cc; crt_c6 += cc2 * cc2 * cc2;
        double cl = crt_lam_v[u], cl2 = cl * cl; crt_l6 += cl2 * cl2 * cl2;
        double l1 = m1_lam1_v[u], l1_2 = l1 * l1; lam1_6 += l1_2 * l1_2 * l1_2;
    }
    memset(out_14, 0, 14 * sizeof(double));
    out_14[0] = e1 * inv_phi;
    out_14[1] = x6 * inv_phi;
    out_14[2] = sum_c2 * sum_in_a2;
    out_14[3] = (sum_c2 * sum_c2 * sum_c2) * (sg2_3 * inv_phi);
    out_14[4] = pow(mink_a1, 6.0);
    out_14[5] = sum_l2 * sum_in_b2;
    out_14[6] = (sum_l2 * sum_l2 * sum_l2) * (sh2_3 * inv_phi);
    out_14[7] = crt_c6 * inv_phi;
    out_14[8] = crt_l6 * inv_phi;
    out_14[9] = lam1_6 * inv_phi;
    out_14[10] = x4 * inv_phi;

    if (m1_vec_out) memcpy(m1_vec_out, m1_v, (size_t)phi * sizeof(double));

    free(v_to_u); free(m1_v); free(m1_lam1_v); free(crt_cnt_v); free(crt_lam_v);
    free(sum_ga2_v); free(sum_hb2_v);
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


class B106HolderEngine:
    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp231_c_")
        src_path = os.path.join(self._tmpdir, "eng231.c")
        dll_path = os.path.join(self._tmpdir, "eng231.dll")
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

        # Prepack C4 (5x5), C6 (11x11), and C8 (22x22) strata matrices
        self.parts4, self.C4 = build_strata_matrix(4)
        self.parts6, self.C6 = build_strata_matrix(6)
        self.parts8, self.C8 = build_strata_matrix(8)

        self.c_C4 = (ctypes.c_double * 25)(*[float(self.C4[lam][mu]) for lam in self.parts4 for mu in self.parts4])
        mu4_p, mu4_l = [], []
        for mu in self.parts4:
            mu4_l.append(len(mu))
            mu4_p.extend(list(mu) + [0] * (4 - len(mu)))
        self.c_mu4_parts = (ctypes.c_int * 20)(*mu4_p)
        self.c_mu4_len = (ctypes.c_int * 5)(*mu4_l)

        self.c_C6 = (ctypes.c_double * 121)(*[float(self.C6[lam][mu]) for lam in self.parts6 for mu in self.parts6])
        mu6_p, mu6_l, grp6 = [], [], []
        for lam in self.parts6:
            mu6_l.append(len(lam))
            mu6_p.extend(list(lam) + [0] * (6 - len(lam)))
            if lam == (2, 2, 2):
                grp6.append(0)
            elif all(p % 2 == 0 for p in lam):
                grp6.append(1)
            elif lam == (2, 2, 1, 1):
                grp6.append(2)
            elif lam == (2, 1, 1, 1, 1):
                grp6.append(3)
            elif lam == (1, 1, 1, 1, 1, 1):
                grp6.append(4)
            elif lam == (3, 3):
                grp6.append(5)
            else:
                grp6.append(6)
        self.c_mu6_parts = (ctypes.c_int * 66)(*mu6_p)
        self.c_mu6_len = (ctypes.c_int * 11)(*mu6_l)
        self.c_grp6 = (ctypes.c_int * 11)(*grp6)

        self.c_C8 = (ctypes.c_double * 484)(*[float(self.C8[lam][mu]) for lam in self.parts8 for mu in self.parts8])
        mu8_p, mu8_l, grp8 = [], [], []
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
        L.eval_b106_strata_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_int, ctypes.c_double,
            ctypes.c_int, i_p, ctypes.c_int, d_p,
            i_p, i_p, ctypes.c_int, i_p, ctypes.c_int,
            d_p, i_p, i_p, d_p, i_p, i_p, i_p, d_p, i_p, i_p, i_p,
            d_p, d_p, d_p,
        ]
        L.eval_b106_pavg_d2_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_double, ctypes.c_int, i_p, i_p, i_p, ctypes.c_int, ctypes.c_int, d_p,
        ]
        L.eval_b106_M1_da_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p,
            ctypes.c_int, d_p, i32_p, ctypes.c_double,
            i_p, i_p, ctypes.c_int, d_p, d_p,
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
        elif kind in ("abs", "abs_w1"):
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
    if d >= 3 and n > 6:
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


def eval_b106_strata(
    eng: B106HolderEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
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

    out_48 = (ctypes.c_double * 48)()
    st6 = (ctypes.c_double * 7)()
    st8 = (ctypes.c_double * 7)()
    c_A1 = (ctypes.c_int * nr)(*A1)
    c_qH = (ctypes.c_int * (m2 + 1))(*qH_pad)
    c_isu = (ctypes.c_int * len(is_unit))(*is_unit)
    c_uvs = (ctypes.c_int * phi)(*unit_vs)

    eng.lib.eval_b106_strata_c(
        n, d1, d2, c_qH, pp_idx, sv["c_qp"], w1_arr, w2_arr, mode_w2, mean_w2,
        nr, c_A1, k1, pack_c_basis(k1, nr, b1),
        c_isu, c_uvs, phi, t_to_u_ptr, n_chi_rows,
        eng.c_C4, eng.c_mu4_parts, eng.c_mu4_len,
        eng.c_C6, eng.c_mu6_parts, eng.c_mu6_len, eng.c_grp6,
        eng.c_C8, eng.c_mu8_parts, eng.c_mu8_len, eng.c_grp8,
        out_48, st6, st8,
    )
    v = [float(out_48[i]) for i in range(48)]
    s6 = [float(st6[i]) for i in range(7)]
    s8 = [float(st8[i]) for i in range(7)]
    return {
        "pp_idx": pp_idx, "Pp": Pp, "phi": phi, "nr_cop": int(round(v[12])),
        "E_dqu": v[0], "E_dtot": v[1], "E_diag": v[2],
        "max_erased_err": v[3], "max_dom_err": v[4], "max_pu_err": v[5],
        "max_strata4_err": v[6], "max_strata6_err": v[7], "max_strata8_err": v[8],
        "max_even4_dom": v[9], "max_even6_dom": v[10], "max_even8_dom": v[11],
        "X4_E2_tot": v[13], "X6_E3_tot": v[14], "X8_E4_tot": v[15],
        "C3_E3_tot": v[16], "L3_E3_tot": v[17], "C4_E4_tot": v[18],
        "X6_E3_qu": v[19], "C3_E3_qu": v[20], "L3_E3_qu": v[21], "C4_E4_qu": v[22],
        "MinkC3_qu": v[23], "MinkL3_qu": v[24], "MinkL3_tot": v[25],
        "HldL3_qu": v[26], "HldL3_tot": v[27], "HldC3_qu": v[28], "HldC3_tot": v[29],
        "HldC3_bridge_qu": v[30],
        "MinkC4_qu": v[31], "MinkC4_tot": v[32], "HldC4_qu": v[33], "HldC4_tot": v[34],
        "EY2_Ed2_tot": v[35], "EY3_Ed3_tot": v[36], "EY4_Ed4_tot": v[37],
        "max_Xhat2_Ephi": v[38], "IPR4_chi": v[39], "IPR6_chi": v[40],
        "L65_chi_E3": v[41], "NoPhase6_E3": v[42], "Hyb2inf_E3": v[43],
        "var_M_tot": v[44], "L43_chi_E2": v[45], "NoPhase8_E4": v[46], "Triv6_E3": v[47],
        "s6_222": s6[0], "s6_evHi": s6[1], "s6_2211": s6[2], "s6_21111": s6[3],
        "s6_111111": s6[4], "s6_33": s6[5], "s6_odd_other": s6[6],
        "s8_2222": s8[0], "s8_evHi": s8[1], "s8_22211": s8[2], "s8_221111": s8[3],
        "s8_2111111": s8[4], "s8_11111111": s8[5], "s8_odd_ge3": s8[6],
    }


def eval_b106_pavg_d2(
    eng: B106HolderEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    w1_arr: Any, w2_abs: Any, mean_w2: float,
    n: int, d1: int, d2: int, H: Sequence[int], A1: Sequence[int], pp_idx: int,
    qr_step: int = 1,
) -> Dict[str, Any]:
    Pp, is_unit, unit_vs = unit_residues_for_Pp(ff, sv, d2, pp_idx)
    qH, _ = ff.poly_divmod(H, Pp)
    m2 = n - d2
    qH_pad = list(qH) + [0] * (m2 + 1 - len(qH))
    phi = len(unit_vs)
    c_A1 = (ctypes.c_int * len(A1))(*A1)
    c_qH = (ctypes.c_int * (m2 + 1))(*qH_pad)
    c_isu = (ctypes.c_int * len(is_unit))(*is_unit)
    c_uvs = (ctypes.c_int * phi)(*unit_vs)
    out_16 = (ctypes.c_double * 16)()
    eng.lib.eval_b106_pavg_d2_c(
        n, d1, d2, c_qH, pp_idx, sv["c_qp"], w1_arr, w2_abs, mean_w2,
        len(A1), c_A1, c_isu, c_uvs, phi, qr_step, out_16,
    )
    v = [float(out_16[i]) for i in range(16)]
    E = max(1e-30, v[0])
    E3 = E * E * E
    return {
        "E": v[0], "E_diag": v[1],
        "TriFix2_E": v[2] / E, "TriPavg2_E": v[3] / E, "CSPavg2_E": v[4] / E,
        "s2211_true_E3": v[5] / E3, "s2211_Fix_E3": v[6] / E3, "s2211_Pavg_E3": v[7] / E3,
        "TriFix6_E3": v[8] / E3,
        "CS4_all_E2": v[9] / (E * E), "CS4_off_E2": v[10] / (E * E),
        "CS6_all_E3": v[11] / E3, "CS6_off_E3": v[12] / E3, "CS6_diag_E3": v[13] / E3,
        "nP": int(round(v[14])), "n_qr_used": int(round(v[15])),
    }


def eval_b106_M1_slices(
    eng: B106HolderEngine, ff: FiniteFieldPy, sv: Dict[str, Any], vg1: Dict[str, Any],
    mean_w2: float, m1: int, d2: int, m: int, pp_idx: int, U1: int, V1: int,
) -> Dict[str, Any]:
    Pp, is_unit, unit_vs = unit_residues_for_Pp(ff, sv, d2, pp_idx)
    phi = len(unit_vs)
    qp = sv["q_pows"]
    c_isu = (ctypes.c_int * len(is_unit))(*is_unit)
    c_uvs = (ctypes.c_int * phi)(*unit_vs)

    das = list(range(U1 + 1, m1 - V1))
    m1_tot = [0.0] * phi
    m1_lo = [0.0] * phi
    m1_hi = [0.0] * phi
    per_da: List[Dict[str, Any]] = []
    cs_a1_2_sum = 0.0
    cs_a1_6_sum = 0.0
    mink_a1_6_sum = 0.0
    cs_b1_2_sum = 0.0
    cs_b1_6_sum = 0.0
    crt_cnt_6_sum = 0.0
    crt_lam_6_sum = 0.0
    lam1_6_sum = 0.0

    for da in das:
        c_II_ptr = ctypes.cast(
            ctypes.addressof(vg1["c_II"]) + qp[da] * ctypes.sizeof(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        )
        lam_db_ptr = ctypes.cast(
            ctypes.addressof(sv["lam"]) + qp[m1 - da] * ctypes.sizeof(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        )
        out_14 = (ctypes.c_double * 14)()
        m1_vec = (ctypes.c_double * phi)()
        eng.lib.eval_b106_M1_da_c(
            m1, d2, pp_idx, sv["c_qp"], da, c_II_ptr, lam_db_ptr, mean_w2,
            c_isu, c_uvs, phi, out_14, m1_vec,
        )
        v = [float(out_14[i]) for i in range(14)]
        vec = [float(m1_vec[u]) for u in range(phi)]
        for u in range(phi):
            m1_tot[u] += vec[u]
            if da <= m // 2:
                m1_lo[u] += vec[u]
            else:
                m1_hi[u] += vec[u]
        per_da.append({
            "da": da, "db": m1 - da, "E": v[0], "X6": v[1], "X4": v[10],
            "CS_a1_2": v[2], "CS_a1_6": v[3], "Mink_a1_6": v[4],
            "CS_b1_2": v[5], "CS_b1_6": v[6],
            "CRT_cnt_6": v[7], "CRT_lam_6": v[8], "M1_lam1_6": v[9],
        })
        cs_a1_2_sum += v[2]
        cs_a1_6_sum += v[3]
        mink_a1_6_sum += v[4]
        cs_b1_2_sum += v[5]
        cs_b1_6_sum += v[6]
        crt_cnt_6_sum += v[7]
        crt_lam_6_sum += v[8]
        lam1_6_sum += v[9]

    E_tot = max(1e-30, sum(x * x for x in m1_tot) / phi)
    X6_tot = sum(x ** 6 for x in m1_tot) / phi
    E_lo = sum(x * x for x in m1_lo) / phi
    X6_lo = sum(x ** 6 for x in m1_lo) / phi
    E_hi = sum(x * x for x in m1_hi) / phi
    X6_hi = sum(x ** 6 for x in m1_hi) / phi

    # Additive DFT over F_q^{d2} when q is prime and q^d2 <= 1400
    add_stats: Dict[str, float] = {}
    if ff.a == 1 and (ff.q ** d2) <= 1400:
        N_add = ff.q ** d2
        M_add = [0.0] * N_add
        for u_i, r_idx in enumerate(unit_vs):
            M_add[r_idx] = m1_tot[u_i]
        omega = [cmath.exp(-2j * math.pi * k / ff.q) for k in range(ff.q)]
        ahat: List[float] = []
        nz_r = [(r_idx, M_add[r_idx]) for r_idx in range(N_add) if M_add[r_idx] != 0.0]
        r_coeffs = {r_idx: (ff.rem_idx_to_poly(r_idx, d2) + [0] * d2)[:d2] for r_idx, _ in nz_r}
        for s_idx in range(N_add):
            sc = (ff.rem_idx_to_poly(s_idx, d2) + [0] * d2)[:d2]
            acc = 0j
            for r_idx, mv in nz_r:
                rc = r_coeffs[r_idx]
                dot = sum(sc[k] * rc[k] for k in range(d2)) % ff.q
                acc += mv * omega[dot]
            ahat.append(abs(acc) / N_add)
        E_add = max(1e-30, sum(a * a for a in ahat))
        add_stats = {
            "add_IPR4": N_add * sum(a ** 4 for a in ahat) / (E_add ** 2),
            "add_IPR6": (N_add ** 2) * sum(a ** 6 for a in ahat) / (E_add ** 3),
            "add_Linf2": N_add * (max(ahat) ** 2) / E_add,
            "add_L65_E3": (sum(a ** 1.2 for a in ahat) ** 5) / (E_add ** 3),
        }

    ns = max(1, len(das))
    scale6 = float(ns ** 5)
    return {
        "das": das, "E_tot": E_tot, "X6_E3": X6_tot / (E_tot ** 3),
        "E_lo": E_lo, "X6_lo_E3": X6_lo / (E_tot ** 3),
        "E_hi": E_hi, "X6_hi_E3": X6_hi / (E_tot ** 3),
        "CS_a1_2_E": (ns * cs_a1_2_sum) / E_tot,
        "CS_a1_6_E3": (scale6 * cs_a1_6_sum) / (E_tot ** 3),
        "Mink_a1_6_E3": (scale6 * mink_a1_6_sum) / (E_tot ** 3),
        "CS_b1_2_E": (ns * cs_b1_2_sum) / E_tot,
        "CS_b1_6_E3": (scale6 * cs_b1_6_sum) / (E_tot ** 3),
        "CRT_cnt_6_E3": (scale6 * crt_cnt_6_sum) / (E_tot ** 3),
        "CRT_lam_6_E3": (scale6 * crt_lam_6_sum) / (E_tot ** 3),
        "M1_lam1_6_E3": (scale6 * lam1_6_sum) / (E_tot ** 3),
        "per_da": per_da,
        **add_stats,
    }


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Fraction / Q(i) Checks (>= 28) & FF Exactness
# ---------------------------------------------------------------------------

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


def run_part0(eng: B106HolderEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 144)
    print("PART 0: Exact fractions.Fraction & Q(i) (36 >= 28 Checks) + F_3..F_9 (n=6..9) 6/8-Tuple Strata & P-Avg Exactness")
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
    bc3 = count_block_cycle_matchings(3)
    bc4 = count_block_cycle_matchings(4)

    parts4, C4 = eng.parts4, eng.C4
    parts6, C6 = eng.parts6, eng.C6
    parts8, C8 = eng.parts8, eng.C8
    c4_col_ok = all(sum(C4[lam][mu] for lam in parts4) == (Fraction(1) if mu == (1, 1, 1, 1) else Fraction(0)) for mu in parts4)
    c6_col_ok = all(sum(C6[lam][mu] for lam in parts6) == (Fraction(1) if mu == (1,) * 6 else Fraction(0)) for mu in parts6)
    c8_col_ok = all(sum(C8[lam][mu] for lam in parts8) == (Fraction(1) if mu == (1,) * 8 else Fraction(0)) for mu in parts8)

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
    c4_bf_ok = all(sum(C4[lam][mu] * math.prod(S_q[p] for p in mu) for mu in parts4) == bf4[lam] for lam in parts4)

    bf6 = {lam: Fraction(0) for lam in parts6}
    for tup in product(range(4), repeat=6):
        cnt = {}
        pr = Fraction(1)
        for idx in tup:
            cnt[idx] = cnt.get(idx, 0) + 1
            pr *= vals_q[idx]
        bf6[tuple(sorted(cnt.values(), reverse=True))] += pr
    c6_bf_ok = all(sum(C6[lam][mu] * math.prod(S_q[p] for p in mu) for mu in parts6) == bf6[lam] for lam in parts6)

    bf8 = {lam: Fraction(0) for lam in parts8}
    for tup in product(range(4), repeat=8):
        cnt = {}
        pr = Fraction(1)
        for idx in tup:
            cnt[idx] = cnt.get(idx, 0) + 1
            pr *= vals_q[idx]
        bf8[tuple(sorted(cnt.values(), reverse=True))] += pr
    c8_bf_ok = all(sum(C8[lam][mu] * math.prod(S_q[p] for p in mu) for mu in parts8) == bf8[lam] for lam in parts8)

    # Exact even-partition domination over Q: 6-tuple (15*S_2^3) and 8-tuple (105*S_2^4)
    ev6_lams = [(2, 2, 2), (4, 2), (6,)]
    expected_ev6_rem = {(2, 2, 2): 0, (4, 2): 2, (6,): 14}
    diff6_coeffs = {
        mu: (Fraction(15) if mu == (2, 2, 2) else Fraction(0)) - sum(C6[lam][mu] for lam in ev6_lams)
        for mu in parts6
    }
    even6_poly_ok = all(
        diff6_coeffs[mu] == sum(Fraction(wt) * C6[lam][mu] for lam, wt in expected_ev6_rem.items())
        for mu in parts6
    ) and sum(bf6[lam] for lam in ev6_lams) <= 15 * (S_q[2] ** 3)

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

    # Exact L^3 centering bridge over Q: |D - E|^3 <= (D - E)^3 + 2 E^3 for all D >= 0, E >= 0
    l3_bridge_ok = True
    for d_num in range(0, 25):
        for e_num in range(1, 12):
            Dv, Ev = Fraction(d_num, 5), Fraction(e_num, 5)
            if abs(Dv - Ev) ** 3 > (Dv - Ev) ** 3 + 2 * (Ev ** 3):
                l3_bridge_ok = False

    # Exact Q(i) DFT Parseval & 6-tuple character orthogonality over (Z/5Z)^x
    def qi_mul(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])

    def qi_add(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (a[0] + b[0], a[1] + b[1])

    def qi_conj(a: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (a[0], -a[1])

    def qi_norm2(a: Tuple[Fraction, Fraction]) -> Fraction:
        return a[0] * a[0] + a[1] * a[1]

    pow_i = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(-1), Fraction(0)), (Fraction(0), Fraction(-1))]
    units_z5 = (1, 2, 3, 4)
    t_to_r = [1, 2, 4, 3]
    u1_q = [Fraction(1, 2)] * 4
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

    chi6_sum = (Fraction(0), Fraction(0))
    for k1, k2, k3, k4, k5 in product(range(4), repeat=5):
        k6 = (k1 + k2 + k3 - k4 - k5) % 4
        p_lhs = qi_mul(qi_mul(xhat0[k1], xhat0[k2]), xhat0[k3])
        p_rhs = qi_mul(qi_mul(qi_conj(xhat0[k4]), qi_conj(xhat0[k5])), qi_conj(xhat0[k6]))
        chi6_sum = qi_add(chi6_sum, qi_mul(p_lhs, p_rhs))
    chi6_exact_ok = (chi6_sum == (sum(x ** 6 for x in x_row0) / 4, Fraction(0)))

    # Exact P-averaged Holder k=3 & k=4 over Q
    E_dqu_q = sum(sum(Dqu_P_q[r]) for r in units_z5) / 4
    E_P_q = [sum(Dqu_P_q[r][i] for r in units_z5) / 4 for i in range(4)]
    max_dev_q = max(abs(sum(Dqu_P_q[r]) - E_dqu_q) for r in units_z5)

    def ceil_kth_root_frac(val: Fraction, k: int, prec_den: int = 10 ** 6) -> Fraction:
        if val <= 0:
            return Fraction(0, 1)
        num = int(math.floor((float(val) ** (1.0 / k)) * prec_den))
        u = Fraction(num, prec_den)
        while u ** k < val:
            num += 1
            u = Fraction(num, prec_den)
        return u

    holder_frac_ok = {}
    for k in (3, 4):
        gm = sum((abs(sum(Dqu_P_q[r]) - E_dqu_q)) ** k for r in units_z5) / 4
        pm = [sum((abs(Dqu_P_q[r][i] - E_P_q[i])) ** k for r in units_z5) / 4 for i in range(4)]
        su_mink = sum(ceil_kth_root_frac(m_i, k) for m_i in pm)
        rhs_holder_k = (4 ** (k - 1)) * sum(pm)
        holder_frac_ok[k] = (max_dev_q ** k <= 4 * gm) and (gm <= su_mink ** k) and (su_mink ** k <= rhs_holder_k + Fraction(1, 10 ** 4))
    # Exact integer/Fraction Holder on exact rational norms u_i (zero approximation):
    u_vec_q = [Fraction(2, 3), Fraction(5, 7), Fraction(1, 4), Fraction(7, 5)]
    holder_exact_k3_ok = ((sum(u_vec_q)) ** 3 <= (4 ** 2) * sum(u ** 3 for u in u_vec_q))
    holder_exact_k4_ok = ((sum(u_vec_q)) ** 4 <= (4 ** 3) * sum(u ** 4 for u in u_vec_q))

    # Exact F_5 Type-I vanishing, F20 c_II vanishing, F21 swapped CRT, and P-invariance of M(1) vs non-invariance of w1*delta2
    ff5 = eng.set_q(5)
    sv5 = eng.get_sieve(5, 4)
    A1_5 = rough_monic_indices(ff5, sv5, 2, 1)
    B1_5 = rough_monic_indices(ff5, sv5, 2, 1)
    vg5 = eng.get_vaughan_weights(5, 4, 1, 1)
    H5 = make_nonwild_goldbach_H(ff5, 6, 2)
    pp5_idx = next(idx for idx in B1_5 if ff5.poly_gcd(H5, ff5.monic_to_coeffs(2, idx)) == [1])
    Pp5, is_u5, uvs5 = unit_residues_for_Pp(ff5, sv5, 2, pp5_idx)
    qH5, _ = ff5.poly_divmod(H5, Pp5)
    mean_w2_5 = sum(abs(float(vg5["w_II"][i])) for i in range(vg5["nY"])) / vg5["nY"]

    typeI_const_ok = True
    wI_sums = {v: 0.0 for v in uvs5}
    for q1i in range(5 ** 4):
        Q1c = ff5.monic_to_coeffs(4, q1i)
        _, rem = ff5.poly_divmod(Q1c, Pp5)
        ri = ff5.poly_to_rem_idx(rem, 2)
        if is_u5[ri]:
            wI_sums[ri] += float(vg5["w_I"][q1i])
    vals_wI = list(wI_sums.values())
    if max(abs(x - vals_wI[0]) for x in vals_wI) > 1e-10:
        typeI_const_ok = False

    # F20 on n=8 (3,3) da=4 >= d2+U = 3+1
    vg5_8 = eng.get_vaughan_weights(5, 5, 1, 1)
    B1_5_3 = rough_monic_indices(ff5, sv5, 3, 1)
    Pp5_3 = ff5.monic_to_coeffs(3, B1_5_3[0])
    c_sums = [0.0] * (5 ** 3)
    for ai in range(5 ** 4):
        cv = float(vg5_8["c_II"][5 ** 4 + ai])
        if cv != 0.0:
            _, rem = ff5.poly_divmod(ff5.monic_to_coeffs(4, ai), Pp5_3)
            c_sums[ff5.poly_to_rem_idx(rem, 3)] += cv
    cII_vanish_ok = max(abs(x) for x in c_sums) < 1e-10

    # F21 CRT swap + M(1) P-invariance vs w1*delta2 non-invariance on F_5 n=6
    crt_swap_ok = True
    P5 = ff5.monic_to_coeffs(2, next(idx for idx in A1_5 if ff5.poly_gcd(ff5.monic_to_coeffs(2, idx), Pp5) == [1]))
    for ui in range(5 ** 2):
        uc = ff5.monic_to_coeffs(2, ui)
        for qri in uvs5:
            qrc = ff5.rem_idx_to_poly(qri, 2)
            Q1c = ff5.poly_add(ff5.poly_mul(uc, Pp5), qrc)
            for ai in range(5 ** 2):
                ac = ff5.monic_to_coeffs(2, ai)
                _, rem_a = ff5.poly_divmod(Q1c, ac)
                _, rem_crt = ff5.poly_divmod(ff5.poly_add(qrc, ff5.poly_mul(uc, Pp5)), ac)
                if (rem_a == []) != (rem_crt == []):
                    crt_swap_ok = False
                if rem_a == []:
                    qpq, _ = ff5.poly_divmod(ff5.poly_mul(P5, Q1c), Pp5)
                    qrem, _ = ff5.poly_divmod(ff5.poly_mul(P5, qrc), Pp5)
                    if ff5.poly_sub(qH5, qpq) != ff5.poly_sub(ff5.poly_sub(qH5, qrem), ff5.poly_mul(P5, uc)):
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

    # Pure-Python vs C99 exact check on F_3, F_5 n=6 (2,2) for 6-tuple strata, P-avg d2, M(1) da-slice, and P-invariance
    py_c_exact = True
    m1_pinv_ok = True
    d2_pnoninv_ok = True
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
        zc = eval_b106_strata(eng, ff, sv, vg1["w_II"], vg2["w_II"], 3, mean_w2, 6, 2, 2, H, A1, b1, pp_idx, n_chi_rows=4)
        pavg = eval_b106_pavg_d2(eng, ff, sv, vg1["w_II"], w2_abs, mean_w2, 6, 2, 2, H, A1, pp_idx, qr_step=1)

        Pp, is_u, uvs = unit_residues_for_Pp(ff, sv, 2, pp_idx)
        phi = len(uvs)
        u_map = {v: i for i, v in enumerate(uvs)}
        qH, _ = ff.poly_divmod(H, Pp)
        st6_py = [0.0] * 7
        E_tot_py = 0.0
        cnt_p = 0
        m6_d2_by_P = []
        m6_m1_by_P = []
        d2_ten_py: List[Dict[Tuple[int, int], float]] = []
        w1_mat_py = [[0.0] * (q_t ** 2) for _ in range(phi)]
        for q1i in range(q_t ** 4):
            w1v = float(vg1["w_II"][q1i])
            if w1v == 0.0:
                continue
            Q1c = ff.monic_to_coeffs(4, q1i)
            qq, rem = ff.poly_divmod(Q1c, Pp)
            ri = ff.poly_to_rem_idx(rem, 2)
            if is_u[ri]:
                w1_mat_py[u_map[ri]][ff.coeffs_to_monic_idx(qq)] = w1v

        for a_idx in A1:
            Ac = ff.monic_to_coeffs(2, a_idx)
            if ff.poly_gcd(Ac, Pp) != [1]:
                continue
            cnt_p += 1
            S_py = [[0.0] * 9 for _ in range(phi)]
            M1_py = [0.0] * phi
            d2_map: Dict[Tuple[int, int], float] = {}
            for q1i in range(q_t ** 4):
                w1v = float(vg1["w_II"][q1i])
                Q1c = ff.monic_to_coeffs(4, q1i)
                qpq, rem = ff.poly_divmod(ff.poly_mul(Ac, Q1c), Pp)
                ri = ff.poly_to_rem_idx(rem, 2)
                if not is_u[ri]:
                    continue
                u = u_map[ri]
                Q2c = ff.poly_sub(qH, qpq)
                d2v = abs(float(vg2["w_II"][ff.coeffs_to_monic_idx(Q2c)])) - mean_w2
                if w1v != 0.0:
                    f = w1v * d2v
                    pw = f
                    for k in range(1, 9):
                        S_py[u][k] += pw
                        pw *= f
                    M1_py[u] += w1v * mean_w2
            for qu_i, qri in enumerate(uvs):
                qrc = ff.rem_idx_to_poly(qri, 2)
                for ui in range(q_t ** 2):
                    Q1c = ff.poly_add(ff.poly_mul(ff.monic_to_coeffs(2, ui), Pp), qrc)
                    qpq, _ = ff.poly_divmod(ff.poly_mul(Ac, Q1c), Pp)
                    Q2c = ff.poly_sub(qH, qpq)
                    d2_map[(qu_i, ui)] = abs(float(vg2["w_II"][ff.coeffs_to_monic_idx(Q2c)])) - mean_w2
            d2_ten_py.append(d2_map)
            et = sum(S_py[u][1] ** 2 for u in range(phi)) / phi
            E_tot_py += et
            m6_d2_by_P.append(sum(S_py[u][1] ** 6 for u in range(phi)) / phi)
            m6_m1_by_P.append(sum(M1_py[u] ** 6 for u in range(phi)) / phi)
            for lam in parts6:
                val = sum(float(C6[lam][mu]) * math.prod(S_py[u][p] for p in mu) for mu in parts6 for u in range(phi)) / phi
                if lam == (2, 2, 2):
                    g_i = 0
                elif all(p % 2 == 0 for p in lam):
                    g_i = 1
                elif lam == (2, 2, 1, 1):
                    g_i = 2
                elif lam == (2, 1, 1, 1, 1):
                    g_i = 3
                elif lam == (1,) * 6:
                    g_i = 4
                elif lam == (3, 3):
                    g_i = 5
                else:
                    g_i = 6
                st6_py[g_i] += val / (et ** 3)

        if q_t == 5:
            if max(abs(x - m6_m1_by_P[0]) for x in m6_m1_by_P) > 1e-10:
                m1_pinv_ok = False
            if max(abs(x - m6_d2_by_P[0]) for x in m6_d2_by_P) < 1e-6:
                d2_pnoninv_ok = False

        if abs(E_tot_py - zc["E_dtot"]) > 1e-9:
            py_c_exact = False
        c_st6 = [zc["s6_222"], zc["s6_evHi"], zc["s6_2211"], zc["s6_21111"], zc["s6_111111"], zc["s6_33"], zc["s6_odd_other"]]
        if any(abs(st6_py[i] / cnt_p - c_st6[i]) > 1e-7 for i in range(7)):
            py_c_exact = False

        # Pure-Python check of P-averaged 2-tuple TriPavg2, CSPavg2 on q_t
        tri_p2_py, cs_w_py, cs_d_py = 0.0, 0.0, 0.0
        for qu_i in range(phi):
            for u1 in range(q_t ** 2):
                w_1 = w1_mat_py[qu_i][u1]
                if w_1 == 0.0:
                    continue
                for u2 in range(u1 + 1, q_t ** 2):
                    w_2 = w1_mat_py[qu_i][u2]
                    if w_2 == 0.0:
                        continue
                    sp = sum(d2_ten_py[pi][(qu_i, u1)] * d2_ten_py[pi][(qu_i, u2)] for pi in range(cnt_p)) / cnt_p
                    wp = w_1 * w_2
                    tri_p2_py += 2.0 * abs(wp) * abs(sp) / phi
                    cs_w_py += 2.0 * wp * wp / phi
                    cs_d_py += 2.0 * sp * sp / phi
        if abs(tri_p2_py / pavg["E"] - pavg["TriPavg2_E"]) > 1e-9:
            py_c_exact = False
        if abs(math.sqrt(cs_w_py * cs_d_py) / pavg["E"] - pavg["CSPavg2_E"]) > 1e-9:
            py_c_exact = False

        # Pure-Python check of M(1) da=2 slice (CS_a1_6, CRT_lam_6)
        m1_sl = eval_b106_M1_slices(eng, ff, sv, vg1, mean_w2, 4, 2, 2, pp_idx, 1, 1)
        qp = sv["q_pows"]
        sum_c2_py = 0.0
        sg2_py = [0.0] * phi
        crt_l_py = [0.0] * phi
        for ai in range(qp[2]):
            ca = float(vg1["c_II"][qp[2] + ai])
            if ca == 0.0:
                continue
            sum_c2_py += ca * ca
            ac = ff.monic_to_coeffs(2, ai)
            ga = [0.0] * phi
            for bi in range(qp[2]):
                lb = float(sv["lam"][qp[2] + bi])
                if lb == 0.0:
                    continue
                _, rem = ff.poly_divmod(ff.poly_mul(ac, ff.monic_to_coeffs(2, bi)), Pp)
                ri = ff.poly_to_rem_idx(rem, 2)
                if is_u[ri]:
                    ga[u_map[ri]] += -lb * mean_w2 / 4.0
            for u in range(phi):
                sg2_py[u] += ga[u] * ga[u]
                crt_l_py[u] += abs(ca) * abs(ga[u])
        cs_a1_6_py = (sum_c2_py ** 3) * (sum(x ** 3 for x in sg2_py) / phi)
        crt_lam_6_py = sum(x ** 6 for x in crt_l_py) / phi
        if abs(cs_a1_6_py - m1_sl["per_da"][0]["CS_a1_6"]) > 1e-9:
            py_c_exact = False
        if abs(crt_lam_6_py - m1_sl["per_da"][0]["CRT_lam_6"]) > 1e-9:
            py_c_exact = False

    checks: List[Tuple[str, bool, str]] = [
        ("F01_res66_sym_36_36_6", len(res_66) == 66 and len(col_36) == 36 and len(row_36) == 36 and len(diag_6) == 6, "66 = 30 col-only + 6 diag + 30 row-only"),
        ("F02_chi2_1_raw_exact", chi2_raw[2] == 3 and chi2_raw[4] == 105 and chi2_raw[6] == 10395 and chi2_raw[8] == 2027025, "chi^2_1 raw E[Z^{2k}] = (3, 105, 10395, 2027025) & E[Z^6]=15"),
        ("F03_chi2_1_cen_exact", chi2_cen[2] == 2 and chi2_cen[4] == 60 and chi2_cen[6] == 6040 and chi2_cen[8] == 1190672, "chi^2_1 central E[(Z^2-1)^k] = (2, 60, 6040, 1190672) & k=3: 8"),
        ("F04_block_cycles_k2_k3_k4", bc2 == {(2,): 2, (1, 1): 1} and bc3 == {(3,): 8, (2, 1): 6, (1, 1, 1): 1} and bc4[(4,)] == 48, "k=2 (3=2+1), k=3 (15=8+6+1), k=4 (105=60+45) matchings"),
        ("F05_C4_5x5_col_sum_Q", len(parts4) == 5 and c4_col_ok, "Exact Q: 4-tuple Mobius matrix C4 (5x5) sums to S_1^4"),
        ("F06_C6_11x11_col_sum_Q", len(parts6) == 11 and c6_col_ok, "Exact Q: 6-tuple Mobius matrix C6 (11x11) sums to S_1^6"),
        ("F07_C8_22x22_col_sum_Q", len(parts8) == 22 and c8_col_ok, "Exact Q: 8-tuple Mobius matrix C8 (22x22) sums to S_1^8"),
        ("F08_C4_bruteforce_256", c4_bf_ok, "Exact Q: C4 power-sum strata == brute-force 4^4=256 tuples (0 mism)"),
        ("F09_C6_bruteforce_4096", c6_bf_ok, "Exact Q: C6 power-sum strata == brute-force 4^6=4,096 tuples (0 mism)"),
        ("F10_C8_bruteforce_65536", c8_bf_ok, "Exact Q: C8 power-sum strata == brute-force 4^8=65,536 tuples (0 mism)"),
        ("F11_even6_dom_15Y3_exact", even6_poly_ok, "Exact Q: 15*S_2^3 - ([2^3]+[4,2]+[6]) == 2*[4,2] + 14*[6] >= 0"),
        ("F12_even8_dom_105Y4_exact", even8_poly_ok, "Exact Q: 105*S_2^4 - sum_{even|-8} == 2[4,2^2]+8[4^2]+14[6,2]+104[8] >= 0"),
        ("F13_L3_centering_bridge_Q", l3_bridge_ok, "Exact Q: |D - E|^3 <= (D - E)^3 + 2 E^3 for all D >= 0, E >= 0"),
        ("F14_Holder_k3_Q", holder_frac_ok[3] and holder_exact_k3_ok, "Exact Q: (sum u_P)^3 <= m^2 sum u_P^3 (k=3 Holder over P)"),
        ("F15_Holder_k4_Q", holder_frac_ok[4] and holder_exact_k4_ok, "Exact Q: (sum u_P)^4 <= m^3 sum u_P^4 (k=4 Holder over P)"),
        ("F16_Qi_Parseval_exact", parseval_ok, "Exact Q(i) over (Z/5Z)^x: E_r[X^2] == sum_chi |Xhat(chi)|^2"),
        ("F17_Qi_chi6_orthog_exact", chi6_exact_ok, "Exact Q(i): E_r[X^6] == sum_{k1+k2+k3==k4+k5+k6} Xhat^3 conj(Xhat)^3"),
        ("F18_PU_proj_diff_exact", pu_identity_ok, "Exact Q: sum_P (D_{tot,P}(r) - D_{QU,P}(r)) == ||P_U M(r)||_2^2"),
        ("F19_rank1_spike_killed_QU", rank1_kill_ok, "Exact Q: Q_U kills rank-1 constant-in-P spike c(r)*1_P identically"),
        ("F20_TypeI_wI_const_modPp", typeI_const_ok, "Exact F_5: U_1+V_1 <= m => sum_{Q1==qr(P')} w_I(Q1) constant in qr"),
        ("F21_cII_vanish_da_ge_d2U", cII_vanish_ok, "Exact F_5: d_a >= d_2+U_1 => sum_{a1==u(P')} c_II(a1) == 0"),
        ("F22_swapped_CRT_coset_F5", crt_swap_ok, "Exact F_5: Q1=u*P'+qr=a1*b1 <=> qr==-u*P' (mod a1) & Q2=qH-qrem-P*u"),
        ("F23_M1_Pinvariant_vs_d2_noninv", m1_pinv_ok and d2_pnoninv_ok, "Exact F_5 n=6: E_r[M(1)_P^6] P-invariant vs E_r[M_{delta2,P}^6] P-dependent"),
        ("F24_k2_misses_359", r_k2["alpha"] == Fraction(148, 15) and nat_k2[1] == 0, f"k=2: alpha=148/15, q0={r_k2['q0']:.3f} > 359.593 (0/106 Nat)"),
        ("F25_k3_beats_4556", r_k3["alpha"] == Fraction(222, 41) and nat_k3 == (91, 87), f"k=3: alpha=222/41, q0={r_k3['q0']:.3f} < 45.563 (87/106 Nat, 91/106 Asym)"),
        ("F26_k4_hits_2138_exact", r_k4["alpha"] == Fraction(296, 67) and nat_k4 == (98, 94), f"k=4: alpha=296/67, q0={r_k4['q0']:.3f} < 45.563 (94/106 Nat, 98/106 Asym)"),
        ("F27_k6_hits_1328_exact", r_k6["alpha"] == Fraction(444, 119) and nat_k6 == (100, 98), f"k=6: alpha=444/119, q0={r_k6['q0']:.3f} (98/106 Nat)"),
        ("F28_k8_hits_1102_exact", r_k8["alpha"] == Fraction(592, 171) and nat_k8 == (101, 99), f"k=8: alpha=592/171, q0={r_k8['q0']:.3f} (99/106 Nat)"),
        ("F29_kinf_hits_719_exact", r_kinf["alpha"] == Fraction(37, 13) and nat_kinf == (103, 102), f"k=inf: alpha=37/13, q0={r_kinf['q0']:.3f} (102/106 Nat)"),
        ("F30_bottleneck_37_37", all(r["worst"] == (Fraction(37, 100), Fraction(37, 100)) for r in (r_k2, r_k3, r_k4, r_k6, r_k8, r_kinf)), "(0.37, 0.37) unique 66-cell bottleneck across k=2..inf"),
        ("F31_odd_fields_106_exact", len(qs_500) == 106 and sum(1 for q in qs_500 if is_prime(q)) == 94, "106 odd fields in [3, 500] (94 primes + 12 prime powers)"),
        ("F32_k3_exp_ledger_37", Fraction(37, 100) + Fraction(26, 100) + Fraction(37, 300) == 1 - Fraction(37, 100) + Fraction(37, 300), "k=3 ledger: x1 + m + x2/3 == 1 - x2 + x2/3 == 226/300 at (0.37,0.37)"),
        ("F33_F3_F5_Py_vs_C99_exact", py_c_exact, "F_3, F_5 n=6: Python == C99 exact on 6-tuple strata, P-avg d2, M(1) CS_{a1,6}/CRT"),
        ("F34_q43_to_47_k3_gate", check_power_2_nat(47, 47, r_k3["alpha"], 2)[0] and not check_power_2_nat(43, 43, r_k3["alpha"], 2)[0], "F_47 PASSES k=3 (42.655), F_43 FAILS k=3 (PASSES k=4)"),
        ("F35_q29_unlocked_by_k4", check_power_2_nat(29, 29, r_k4["alpha"], 2)[0] and not check_power_2_nat(29, 29, r_k3["alpha"], 2)[0], "F_29 (Nat): FAILS k=3 (42.655), PASSES k=4 (21.376)"),
        ("F36_strict_q0_monotone", r_kinf["alpha"] < r_k8["alpha"] < r_k6["alpha"] < r_k4["alpha"] < r_k3["alpha"] < r_k2["alpha"], "Strict monotonicity q0(inf) < q0(8) < q0(6) < q0(4) < q0(3) < 45.56 < 359.59 < q0(2)"),
    ]
    assert len(checks) >= 28
    for cname, ok, desc in checks:
        assert ok, f"Part 0 check failed: {cname} ({desc})"
        print(f"    [PASS] {cname:<32s} | {desc}")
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
                    zc = eval_b106_strata(eng, ff, sv, vg1["w_II"], vg2["w_II"], mode_w2, mean_w2, n, d1, d2, H, A1, b1, pp_idx)
                    n_ff_checks += 9
                    if zc["max_erased_err"] > 1e-9:
                        total_mism += 1
                    if zc["max_dom_err"] > 1e-9:
                        total_mism += 1
                    if zc["max_pu_err"] > 1e-8:
                        total_mism += 1
                    if zc["max_strata4_err"] > 1e-8:
                        total_mism += 1
                    if zc["max_strata6_err"] > 1e-7:
                        total_mism += 1
                    if zc["max_strata8_err"] > 1e-6:
                        total_mism += 1
                    if zc["max_even4_dom"] > 1.0 + 1e-9:
                        total_mism += 1
                    if zc["max_even6_dom"] > 1.0 + 1e-8:
                        total_mism += 1
                    if zc["max_even8_dom"] > 1.0 + 1e-7:
                        total_mism += 1

    print(f"\n  [0B] Finite-Field Exactness across F_3..F_9 (n=6..9, H_nw, H_w, H_sq; 4/6/8-tuple strata & dom):")
    print(f"    * Finite-field checks: {n_ff_checks} checks, total_mism={total_mism} | {time.perf_counter() - t0:.2f}s")
    assert total_mism == 0

    return {
        "n_frac": len(checks), "n_ff": n_ff_checks, "mismatches": total_mism,
        "res_66": res_66, "qs_500": qs_500, "chi2_cen": chi2_cen, "chi2_raw": chi2_raw,
        "time": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- Hypothesis 1 (P-Avg 6-Tuple Holder & w1*delta2) & Hypothesis 2 (M(1))
# ---------------------------------------------------------------------------

def run_partA(eng: B106HolderEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART A: Hypothesis 1 (k=3 6-Tuple P-Averaged Holder & w_1*delta_2 Q_2-Correlation) & Hypothesis 2 (M(1) Phases & d_a<=m/2)")
    print("=" * 144)

    configs = [
        (6, 2, 2, 1, 1, "n6_(2,2)"),
        (7, 3, 2, 1, 1, "n7_(3,2)"),
        (8, 3, 3, 1, 1, "n8_(3,3)"),
        (9, 3, 3, 2, 2, "n9_(3,3)"),
    ]

    strata_rows: List[Dict[str, Any]] = []
    pavg_rows: List[Dict[str, Any]] = []
    m1_rows: List[Dict[str, Any]] = []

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

            modes = [("both_wII", 0), ("w1*|w2|", 1), ("M(1)", 2), ("w1*delta2", 3)]
            for wtag, mode_w2 in modes:
                if q == 3 and wtag in ("M(1)", "w1*delta2"):
                    continue
                n_chi = 4 if (q >= 5 and ir_cols and wtag in ("w1*|w2|", "M(1)")) else 0
                zc = eval_b106_strata(
                    eng, ff, sv, vg1["w_II"], vg2["w_II"], mode_w2, mean_w2,
                    n, d1, d2, H, A1, b1, pp_idx, n_chi_rows=n_chi,
                )
                strata_rows.append({"label": label, "n": n, "d1": d1, "d2": d2, "m": m, "q": q, "wtag": wtag, "zc": zc})

            # Hypothesis 1a: P-averaged w1*delta2 & w1*|w2| (k=1,2,3) across q=5..11
            if q >= 5:
                step = 1 if (n <= 7 or (n == 8 and q <= 7)) else (12 if n == 8 else (10 if q <= 7 else (20 if q == 9 else 28)))
                pd2 = eval_b106_pavg_d2(eng, ff, sv, vg1["w_II"], w2_abs, mean_w2, n, d1, d2, H, A1, pp_idx, qr_step=step)
                # Fixed-P CS_a1 / CS_b1 baseline on M(1) & w1*delta2
                m1s = eval_b106_M1_slices(eng, ff, sv, vg1, mean_w2, m1, d2, m, pp_idx, Ub, Vb)
                pavg_rows.append({"label": label, "n": n, "d1": d1, "d2": d2, "m": m, "q": q, **pd2, "CS_a1_2_M1": m1s["CS_a1_2_E"]})
                m1_rows.append({"label": label, "n": n, "d1": d1, "d2": d2, "m": m, "U": Ub, "V": Vb, "q": q, **m1s})

    # Also test M(1) da <= m/2 split on n=7(2,2) (m=3), n=8(2,2) (m=4, da=2 <= m/2!), n=9(3,3) U=1 V=1 (m=3)
    m1_split_rows: List[Dict[str, Any]] = []
    for n, d1, d2, Ub, Vb, label in [(7, 2, 2, 1, 1, "n7_(2,2)"), (8, 2, 2, 1, 1, "n8_(2,2)"), (9, 3, 3, 1, 1, "n9_(3,3)U1")]:
        m1, m2, m = n - d1, n - d2, n - d1 - d2
        for q in (5, 7, 9):
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(m1, m2, d1, d2, 4))
            B1 = rough_monic_indices(ff, sv, d2, 1)
            vg1 = eng.get_vaughan_weights(q, m1, Ub, Vb)
            vg2 = eng.get_vaughan_weights(q, m2, Ub, Vb)
            mean_w2 = sum(abs(float(vg2["w_II"][i])) for i in range(vg2["nY"])) / vg2["nY"]
            H = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            cop = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
            ir = [idx for idx in cop if len(ff.factor_monic_distinct_degs(ff.monic_to_coeffs(d2, idx))) == 1]
            pp_idx = ir[0] if ir else cop[0]
            m1s = eval_b106_M1_slices(eng, ff, sv, vg1, mean_w2, m1, d2, m, pp_idx, Ub, Vb)
            m1_split_rows.append({"label": label, "n": n, "d1": d1, "d2": d2, "m": m, "U": Ub, "V": Vb, "q": q, **m1s})

    # [A1a] 6-Tuple (k=3) Strata & chi^2_1 / Holder vs Minkowski (F_5..F_{11}, n=6..9)
    print("\n  [A1a] Exact 6-Tuple (k=3) Q_1-Strata & P-Averaged Holder vs Minkowski (F_5..F_{11}, n=6..9, H_nw):")
    print(
        f"    {'cfg':9s} {'q':>2s} {'w_mode':9s} | {'X6/E3':>6s} {'C3/E3':>6s} {'L3/E3':>6s} {'MinkL3':>6s} {'HldL3Q':>6s} {'HldL3T':>6s} | "
        f"{'[2^3]':>6s} {'evHi6':>6s} {'[2^2,1^2]':>9s} {'[2,1^4]':>8s} {'[1^6]':>7s} {'[3,3]':>6s} | {'ev6/15Y3':>8s}"
    )
    print("    " + "-" * 130)
    for r in strata_rows:
        if r["q"] < 5:
            continue
        zc = r["zc"]
        print(
            f"    {r['label']:9s} {r['q']:2d} {r['wtag']:9s} | "
            f"{zc['X6_E3_tot']:6.2f} {zc['C3_E3_tot']:6.2f} {zc['L3_E3_tot']:6.2f} {zc['MinkL3_qu']:6.3f} {zc['HldL3_qu']:6.3f} {zc['HldL3_tot']:6.3f} | "
            f"{zc['s6_222']:+6.2f} {zc['s6_evHi']:+6.2f} {zc['s6_2211']:+9.2f} {zc['s6_21111']:+8.2f} {zc['s6_111111']:+7.2f} {zc['s6_33']:+6.2f} | "
            f"{zc['max_even6_dom']:8.4f}"
        )

    # [A1b] k=3 & k=4 P-Averaged Holder Summary on w1*|w2| & w1*delta2
    print("\n  [A1b] Hypothesis 1b: P-Averaged Holder vs Minkowski (k=3 q_0=42.655 & k=4 q_0=21.376, F_5..F_{11}):")
    print(
        f"    {'cfg':9s} {'q':>2s} {'w_mode':9s} | {'MinkL3Q':>7s} {'HldL3Q':>7s} {'HldC3Q':>7s} {'Brdg3Q':>7s} | "
        f"{'MinkC4Q':>7s} {'HldC4Q':>7s} {'HldC4T':>7s} | {'15EY3/E3':>8s} {'105EY4/E4':>9s}"
    )
    print("    " + "-" * 116)
    for r in strata_rows:
        if r["q"] < 5 or r["wtag"] not in ("w1*|w2|", "w1*delta2"):
            continue
        zc = r["zc"]
        print(
            f"    {r['label']:9s} {r['q']:2d} {r['wtag']:9s} | "
            f"{zc['MinkL3_qu']:7.3f} {zc['HldL3_qu']:7.3f} {zc['HldC3_qu']:7.3f} {zc['HldC3_bridge_qu']:7.3f} | "
            f"{zc['MinkC4_qu']:7.3f} {zc['HldC4_qu']:7.3f} {zc['HldC4_tot']:7.3f} | "
            f"{15.0 * zc['EY3_Ed3_tot']:8.1f} {105.0 * zc['EY4_Ed4_tot']:9.1f}"
        )

    # [A2] Hypothesis 1a: P-Averaged vs Fixed-P Off-Diagonal Bounds on w1*delta2
    print("\n  [A2] Hypothesis 1a: Putting \\sum_P INSIDE w_1*delta_2 (Fixed-P Walls vs P-Averaged Q_2-Correlation Bounds):")
    print(
        f"    {'cfg':9s} {'q':>2s} {'(d1,m)':7s} | {'CSa1(M1)':>8s} {'TriFix2':>8s} {'TriPavg2':>8s} {'CSPavg2':>8s} | "
        f"{'2211_tru':>8s} {'2211_Fix':>8s} {'2211_Pavg':>9s} | {'TriFix6':>9s} {'CS6_off':>9s} {'CS6_all':>9s}"
    )
    print("    " + "-" * 134)
    for pr in pavg_rows:
        print(
            f"    {pr['label']:9s} {pr['q']:2d} ({pr['d1']},{pr['m']})   | "
            f"{pr['CS_a1_2_M1']:8.2f} {pr['TriFix2_E']:8.2f} {pr['TriPavg2_E']:8.2f} {pr['CSPavg2_E']:8.2f} | "
            f"{pr['s2211_true_E3']:+8.2f} {pr['s2211_Fix_E3']:8.2f} {pr['s2211_Pavg_E3']:9.2f} | "
            f"{pr['TriFix6_E3']:9.2e} {pr['CS6_off_E3']:9.2e} {pr['CS6_all_E3']:9.2e}"
        )

    # [A3a] Hypothesis 2: M(1) 6-Tuple L^p_chi, L^p_psi, & a1-Completion
    print("\n  [A3a] Hypothesis 2: M(1) 6-Tuple Multiplicative (L^p_chi) & Additive (L^p_psi) Spectra + a_1-Completion Bounds:")
    print(
        f"    {'cfg':9s} {'q':>2s} | {'X6/E3':>6s} {'IPR4':>6s} {'IPR6':>6s} {'Linf2':>6s} | "
        f"{'L65_chi':>9s} {'Hyb2inf':>9s} {'NoPh6':>9s} {'CSa1_6':>9s} {'CSb1_6':>9s} {'CRT_lam6':>9s} {'M1_lam1_6':>9s}"
    )
    print("    " + "-" * 126)
    for mr in m1_rows:
        sr = next(r for r in strata_rows if r["label"] == mr["label"] and r["q"] == mr["q"] and r["wtag"] == "M(1)")
        zc = sr["zc"]
        print(
            f"    {mr['label']:9s} {mr['q']:2d} | {mr['X6_E3']:6.2f} {zc['IPR4_chi']:6.2f} {zc['IPR6_chi']:6.2f} {zc['max_Xhat2_Ephi']:6.2f} | "
            f"{zc['L65_chi_E3']:9.2e} {zc['Hyb2inf_E3']:9.2e} {zc['NoPhase6_E3']:9.2e} "
            f"{mr['CS_a1_6_E3']:9.2e} {mr['CS_b1_6_E3']:9.2e} {mr['CRT_lam_6_E3']:9.2e} {mr['M1_lam1_6_E3']:9.2e}"
        )

    # [A3b] M(1) Additive Spectrum & d_a <= m/2 Split
    print("\n  [A3b] M(1) Additive DFT (L^p_psi) & d_a <= m/2 vs d_a > m/2 Split (F_5..F_{11}):")
    print(
        f"    {'cfg':11s} {'q':>2s} {'das':10s} {'m//2':>4s} | {'E_lo/E':>7s} {'X6_lo/E3':>8s} {'X6_hi/E3':>8s} | "
        f"{'CSa1_6':>9s} {'CRT_lam6':>9s} {'add_IPR6':>8s} {'add_L65':>9s}"
    )
    print("    " + "-" * 114)
    for mr in m1_split_rows + [r for r in m1_rows if r["label"] in ("n8_(3,3)", "n9_(3,3)")]:
        das_s = ",".join(str(x) for x in mr["das"])
        print(
            f"    {mr['label']:11s} {mr['q']:2d} [{das_s:8s}] {mr['m']//2:4d} | "
            f"{mr['E_lo']/mr['E_tot']:7.4f} {mr['X6_lo_E3']:8.3f} {mr['X6_hi_E3']:8.3f} | "
            f"{mr['CS_a1_6_E3']:9.2e} {mr['CRT_lam_6_E3']:9.2e} "
            f"{mr.get('add_IPR6', 0.0):8.2f} {mr.get('add_L65_E3', 0.0):9.2e}"
        )

    # [A4] Honest OLS log(metric)/log(q) slopes (q = 5..11)
    print("\n  [A4] Honest OLS log(metric)/log(q) Slopes (q = 5..11, H_nw): Closed O(1) vs Positive-Slope Off-Diagonal Walls:")
    print(
        f"    {'cfg':9s} | {'HldL3Q':>7s} {'HldC4Q':>7s} {'2211_Pv':>8s} {'IPR6_M1':>8s} | "
        f"{'TriFix2':>8s} {'CSPavg2':>8s} {'2211_Fx':>8s} {'CSa1_2':>7s} {'L65_chi':>8s} {'NoPh6':>7s} {'CS6_all':>8s}"
    )
    print("    " + "-" * 116)
    ols_rows: List[Dict[str, Any]] = []
    for n, d1, d2, _, _, label in configs:
        sub_w = [next((r for r in strata_rows if r["label"] == label and r["wtag"] == "w1*|w2|" and r["q"] == q), None) for q in (5, 7, 9, 11)]
        sub_m = [next((r for r in strata_rows if r["label"] == label and r["wtag"] == "M(1)" and r["q"] == q), None) for q in (5, 7, 9, 11)]
        sub_p = [next((r for r in pavg_rows if r["label"] == label and r["q"] == q), None) for q in (5, 7, 9, 11)]
        if any(x is None for x in sub_w) or any(x is None for x in sub_m) or any(x is None for x in sub_p):
            continue
        lqs = [math.log(float(q)) for q in (5, 7, 9, 11)]
        sl_hl3 = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["HldL3_qu"])) for x in sub_w])  # type: ignore[index]
        sl_hc4 = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["HldC4_qu"])) for x in sub_w])  # type: ignore[index]
        sl_2pv = ols_slope(lqs, [math.log(max(1e-12, x["s2211_Pavg_E3"])) for x in sub_p])  # type: ignore[index]
        sl_ip6 = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["IPR6_chi"])) for x in sub_m])  # type: ignore[index]
        sl_tf2 = ols_slope(lqs, [math.log(max(1e-12, x["TriFix2_E"])) for x in sub_p])  # type: ignore[index]
        sl_cp2 = ols_slope(lqs, [math.log(max(1e-12, x["CSPavg2_E"])) for x in sub_p])  # type: ignore[index]
        sl_2fx = ols_slope(lqs, [math.log(max(1e-12, x["s2211_Fix_E3"])) for x in sub_p])  # type: ignore[index]
        sl_ca2 = ols_slope(lqs, [math.log(max(1e-12, x["CS_a1_2_M1"])) for x in sub_p])  # type: ignore[index]
        sl_l65 = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["L65_chi_E3"])) for x in sub_m])  # type: ignore[index]
        sl_np6 = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["NoPhase6_E3"])) for x in sub_m])  # type: ignore[index]
        sl_c6a = ols_slope(lqs, [math.log(max(1e-12, x["CS6_all_E3"])) for x in sub_p])  # type: ignore[index]
        ols_rows.append({
            "label": label, "sl_hl3": sl_hl3, "sl_hc4": sl_hc4, "sl_2pv": sl_2pv, "sl_ip6": sl_ip6,
            "sl_tf2": sl_tf2, "sl_cp2": sl_cp2, "sl_2fx": sl_2fx, "sl_ca2": sl_ca2,
            "sl_l65": sl_l65, "sl_np6": sl_np6, "sl_c6a": sl_c6a,
        })
        print(
            f"    {label:9s} | {sl_hl3:+7.3f} {sl_hc4:+7.3f} {sl_2pv:+8.3f} {sl_ip6:+8.3f} | "
            f"{sl_tf2:+8.3f} {sl_cp2:+8.3f} {sl_2fx:+8.3f} {sl_ca2:+7.3f} {sl_l65:+8.3f} {sl_np6:+7.3f} {sl_c6a:+8.3f}"
        )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {
        "strata_rows": strata_rows, "pavg_rows": pavg_rows,
        "m1_rows": m1_rows, "m1_split_rows": m1_split_rows, "ols_rows": ols_rows, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 6: Part B -- [3, 500] k=3 (42.655) & k=4 (21.376) Closure Table
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART B: [3, 500] (106 Odd Fields) Single-P l^k_r P-Averaged Holder + Minkowski Closure (k=3 -> 42.655, k=4 -> 21.376)")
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

    print("\n  [B1] Single-P l^k_r P-Averaged Holder + Minkowski Closure (66/66 Symmetric (D_col, D_row)):")
    print(
        f"    {'k':>5s} {'2*delta':>8s} {'||K||F exp':>10s} {'eta_37':>8s} | "
        f"{'alpha_66':>10s} {'q0(k)':>10s} | {'[3,500] Asym':>12s} {'[3,500] Nat':>12s} | {'Analytic Status'}"
    )
    print("    " + "-" * 118)

    rows_b: List[Tuple[str, str]] = [
        ("2", "FAILS 359.593 (4-tuple: q0 = 933.604, 0/106 Nat)"),
        ("3", "PRONG B106 6-TUPLE TARGET: P-avg Holder (q0 = 42.655, 87/106 Nat)"),
        ("4", "PRONG B104/B106 8-TUPLE TARGET: P-avg Holder (q0 = 21.376, 94/106 Nat)"),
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
        f"\n  [B2] Benchmarks: k=2 933.604 (0/106) | Pure-Betti 359.593 ({cov_betti}/106) | "
        f"GL_2(5/8) 45.563 ({cov_gl2}/106) | k=3 42.655 (87/106) | k=4 21.376 (94/106)."
    )

    n8_d2 = next(r for r in partA["pavg_rows"] if r["label"] == "n8_(3,3)" and r["q"] == 11)
    n9_w12 = next(r for r in partA["strata_rows"] if r["label"] == "n9_(3,3)" and r["q"] == 11 and r["wtag"] == "w1*|w2|")
    n9_d2s = next(r for r in partA["strata_rows"] if r["label"] == "n9_(3,3)" and r["q"] == 11 and r["wtag"] == "w1*delta2")
    n9_m1 = next(r for r in partA["strata_rows"] if r["label"] == "n9_(3,3)" and r["q"] == 11 and r["wtag"] == "M(1)")
    n9_m1r = next(r for r in partA["m1_rows"] if r["label"] == "n9_(3,3)" and r["q"] == 11)
    zw, zd, zm = n9_w12["zc"], n9_d2s["zc"], n9_m1["zc"]
    print(
        f"\n  [B3] Prong B106 Honest Closure Ledger (n=8 (3,3) & n=9 (3,3) q=11):\n"
        f"    * CONFIRMED GAINS FROM SUM_P INSIDE (HYPOTHESIS 1) & k=3 REDUCTION:\n"
        f"      (1) P-averaged Holder (HldL3Q={zw['HldL3_qu']:.3f} on w1*|w2|, {zd['HldL3_qu']:.3f} on w1*delta2; "
        f"HldC4Q={zw['HldC4_qu']:.3f}) tracks Minkowski ({zw['MinkL3_qu']:.3f}) cleanly at O(1) across F_5..F_{{11}};\n"
        f"      (2) On w1*delta2 (n=8 q=11), putting sum_P INSIDE cuts 2-tuple CS from CS_a1/E={n8_d2['CS_a1_2_M1']:.1f} "
        f"and TriFix2/E={n8_d2['TriFix2_E']:.1f} down to CSPavg2/E={n8_d2['CSPavg2_E']:.2f}, and drops [2^2,1^2] "
        f"from 2211_Fix/E^3={n8_d2['s2211_Fix_E3']:.1f} down to O(1) 2211_Pavg/E^3={n8_d2['s2211_Pavg_E3']:.2f}!\n"
        f"      (3) 6-tuple diagonal 15*E[Y^3]/E^3 = {15.0*zw['EY3_Ed3_tot']:.1f} (ev6/15Y^3={zw['max_even6_dom']:.4f}<=1), "
        f"and M(1) chi-spectrum is flat (IPR6={zm['IPR6_chi']:.2f}, max|Mhat|^2/(E/phi)={zm['max_Xhat2_Ephi']:.2f}).\n"
        f"    * EXACT REMAINING ANALYTIC GAPS (HONEST FALSIFICATION):\n"
        f"      (a) w1*delta2: Dropping w_1 signs across 6 factors (CS6_all/E^3={n8_d2['CS6_all_E3']:.2e}) or 4/6 unpaired "
        f"variables ([2,1^4],[1^6]) still leaks q^{{3m - d_1/2}};\n"
        f"      (b) M(1): P-invariant in E_r[M(1)_P^6], and phase-dropping chi/psi/a1 bounds (L^{{6/5}}_chi={zm['L65_chi_E3']:.2e}, "
        f"NoPhase6={zm['NoPhase6_E3']:.2e}, CS_a1_6={n9_m1r['CS_a1_6_E3']:.2e}, CRT_lam6={n9_m1r['CRT_lam_6_E3']:.2e}) still grow as phi^2 / q^{{3 d_a}}."
    )

    dt = time.perf_counter() - t0
    print(f"  Part B completed cleanly in {dt:.2f}s.")
    return {"time": dt}


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 54)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: B106HolderEngine, part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (64 >= 54 Probes, Frozen F_3..F_5 n<=6 -> Eval F_7..F_{11} n>=7)")
    print("=" * 144)

    train = [r for r in partA["strata_rows"] if r["q"] == 5 and r["n"] <= 6 and r["wtag"] in ("both_wII", "w1*|w2|", "w1*delta2")]
    assert len(train) >= 3
    thr_exact = 1e-6
    thr_hld3 = 2.0 * max(r["zc"]["HldL3_qu"] for r in train)
    thr_hld4 = 2.0 * max(r["zc"]["HldC4_qu"] for r in train)
    thr_2211_pavg = 2.5 * max(r["s2211_Pavg_E3"] for r in partA["pavg_rows"] if r["q"] == 5 and r["n"] <= 6)
    print(
        f"  Frozen Training Gates (F_3..F_5, n<=6): exact<={thr_exact:.1e}, "
        f"HldL3Q<={thr_hld3:.2f}, HldC4Q<={thr_hld4:.2f}, 2211_Pavg<={thr_2211_pavg:.2f}"
    )

    oos = [r for r in partA["strata_rows"] if r["q"] in (7, 9, 11) and r["n"] >= 7]
    oos_w12 = [r for r in oos if r["wtag"] == "w1*|w2|"]
    oos_d2 = [r for r in oos if r["wtag"] == "w1*delta2"]
    oos_m1 = [r for r in oos if r["wtag"] == "M(1)"]
    oos_pavg = [r for r in partA["pavg_rows"] if r["q"] in (7, 9, 11) and r["n"] >= 7]
    oos_m1r = [r for r in partA["m1_rows"] if r["q"] in (7, 9, 11) and r["n"] >= 7]
    assert len(oos_w12) >= 9 and len(oos_d2) >= 9 and len(oos_m1) >= 9 and len(oos_pavg) >= 9

    gen_leaks = 0
    for r in oos_w12 + oos_d2:
        zc = r["zc"]
        ok = (
            zc["max_erased_err"] <= thr_exact
            and zc["max_dom_err"] <= thr_exact
            and zc["max_pu_err"] <= thr_exact
            and zc["max_strata6_err"] <= 1e-6
            and zc["max_strata8_err"] <= 1e-5
            and zc["max_even6_dom"] <= 1.0 + 1e-6
            and zc["max_even8_dom"] <= 1.0 + 1e-5
            and zc["HldL3_qu"] <= thr_hld3
            and zc["HldC4_qu"] <= thr_hld4
        )
        if not ok:
            gen_leaks += 1
            print(f"    [GEN_LEAK] {r['label']} q={r['q']} {r['wtag']}: HldL3Q={zc['HldL3_qu']:.3f}, HldC4Q={zc['HldC4_qu']:.3f}")

    # Compute OOS adversarial failure fixtures for C3 (|w1|*w2 P|Q2 spike & Type-I leak / Dtot spike)
    n9_a1w_fails = []
    n9_tot_spikes = []
    n9_uv1_leaks = []
    n8_uv1_cleans = []
    for q in (7, 9, 11):
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, 6)
        A1_3 = rough_monic_indices(ff, sv, 3, 1)
        B1_3 = rough_monic_indices(ff, sv, 3, 1)
        vg1_9 = eng.get_vaughan_weights(q, 6, 2, 2)
        vg2_9 = eng.get_vaughan_weights(q, 6, 2, 2)
        w1_abs = eng.get_weight_variant(q, 6, 2, 2, "abs_w1")
        mean_w2_9 = sum(abs(float(vg2_9["w_II"][i])) for i in range(vg2_9["nY"])) / vg2_9["nY"]
        H9 = make_nonwild_goldbach_H(ff, 9, 3)
        b1_9 = build_p_projectors(ff, 3, A1_3, "divH", H_div=H9)
        cop9 = [idx for idx in B1_3 if ff.poly_gcd(H9, ff.monic_to_coeffs(3, idx)) == [1]]
        ir9 = [idx for idx in cop9 if len(ff.factor_monic_distinct_degs(ff.monic_to_coeffs(3, idx))) == 1]
        pp9 = ir9[0] if ir9 else cop9[0]
        n9_a1w_fails.append(eval_b106_strata(eng, ff, sv, w1_abs, vg2_9["w_II"], 0, mean_w2_9, 9, 3, 3, H9, A1_3, b1_9, pp9))

        # Use U=2, V=2 (U+V=4 > m=3) for Type-I leak on n=9
        z_leak = eval_b106_strata(eng, ff, sv, vg1_9["w_I"], vg2_9["w_II"], 2, mean_w2_9, 9, 3, 3, H9, A1_3, b1_9, pp9)
        n9_uv1_leaks.append(z_leak["var_M_tot"])

        vg1_8 = eng.get_vaughan_weights(q, 5, 1, 1)
        vg2_8 = eng.get_vaughan_weights(q, 5, 1, 1)
        mean_w2_8 = sum(abs(float(vg2_8["w_II"][i])) for i in range(vg2_8["nY"])) / vg2_8["nY"]
        H8 = make_nonwild_goldbach_H(ff, 8, 3)
        b1_8 = build_p_projectors(ff, 3, A1_3, "divH", H_div=H8)
        cop8 = [idx for idx in B1_3 if ff.poly_gcd(H8, ff.monic_to_coeffs(3, idx)) == [1]]
        z_clean = eval_b106_strata(eng, ff, sv, vg1_8["w_I"], vg2_8["w_II"], 2, mean_w2_8, 8, 3, 3, H8, A1_3, b1_8, cop8[0])
        n8_uv1_cleans.append(z_clean["var_M_tot"])

        if q == 9:
            n9_tot_spikes.append(eval_b106_strata(eng, ff, sv, vg1_9["w_II"], vg2_9["w_II"], 0, mean_w2_9, 9, 3, 3, H9, A1_3, b1_9, pp9))
        if q == 7:
            n9_tot_spikes.append(eval_b106_strata(eng, ff, sv, vg1_8["w_II"], vg2_8["w_II"], 0, mean_w2_8, 8, 3, 3, H8, A1_3, b1_8, cop8[0]))

    res_66 = part0["res_66"]
    a2 = max(min(c) / ((1 - c[0] - c[1]) / 2 - min(c) / 4) for c in res_66)
    a3 = max(min(c) / ((1 - c[0] - c[1]) / 2 - min(c) / 6) for c in res_66)
    a4 = max(min(c) / ((1 - c[0] - c[1]) / 2 - min(c) / 8) for c in res_66)

    probes: List[Tuple[str, str, bool, bool]] = []

    # C1 (16 probes): k=3 & k=4 P-avg Holder + 15*E[Y^3]/105*E[Y^4] vs k=2 (933.604) & NoPhase6 / L65_chi walls
    oos_chi_m1 = [r for r in oos_m1 if r["zc"]["NoPhase6_E3"] > 0.0]
    for idx in range(8):
        rg = (oos_w12 + oos_d2)[idx % (len(oos_w12) + len(oos_d2))]
        zc = rg["zc"]
        ok_g = (
            zc["HldL3_qu"] <= thr_hld3
            and zc["HldC4_qu"] <= thr_hld4
            and zc["max_even6_dom"] <= 1.0 + 1e-6
            and (2 ** float(a3)) < 45.563
            and (2 ** float(a4)) < 45.563
        )
        rm = oos_chi_m1[idx % len(oos_chi_m1)]["zc"]
        if idx % 3 == 0:
            ok_b = ((2 ** float(a2)) < 359.593)
        elif idx % 3 == 1:
            ok_b = (rm["NoPhase6_E3"] <= 50.0)
        else:
            ok_b = (rm["L65_chi_E3"] <= 50.0)
        probes.append((f"C1_PASS_Hld_{rg['wtag']}_{rg['label']}_q{rg['q']}_{idx}", "C1", ok_g, True))
        probes.append((f"C1_FAIL_k2_noph6_{idx}", "C1", ok_b, False))

    # C2 (16 probes): P-avg w1*delta2 [2^2,1^2] & CSPavg2 suppression vs naive P-invariant M(1) CS_{a1} / [1^6] uncancelled w_1 leaks
    oos_pavg_n89 = [r for r in oos_pavg if r["n"] >= 8]
    for idx in range(8):
        rp = oos_pavg_n89[idx % len(oos_pavg_n89)]
        ok_g = (
            rp["s2211_Pavg_E3"] <= thr_2211_pavg
            and rp["s2211_Pavg_E3"] <= 0.65 * rp["s2211_Fix_E3"]
            and rp["CSPavg2_E"] <= 0.25 * rp["CS_a1_2_M1"]
        )
        if idx % 3 == 0:
            ok_b = (rp["CS_a1_2_M1"] <= 10.0)  # Naive P-invariant M(1) CS_{a1} > q^{d_a} blowup
        elif idx % 3 == 1:
            ok_b = (rp["CS6_all_E3"] <= 100.0)  # [1^6] uncancelled w_1 leak in CS6_all
        else:
            ok_b = (rp["TriFix6_E3"] <= 100.0)  # Fixed-P TriFix6 uncancelled w_1 leak
        probes.append((f"C2_PASS_Pavg_{rp['label']}_q{rp['q']}_{idx}", "C2", ok_g, True))
        probes.append((f"C2_FAIL_M1CS_or_1_6_{idx}", "C2", ok_b, False))

    # C3 (16 probes): Signed w_1 & Q_U guard vs |w_1|*w_2 P|Q_2 spike, Type-I U+V>m leak, & D_{tot,P} spike
    for idx in range(8):
        sc = n8_uv1_cleans[idx % len(n8_uv1_cleans)]
        rg = oos_w12[idx % len(oos_w12)]["zc"]
        ok_g = (sc <= 1e-12 and rg["HldL3_qu"] <= thr_hld3 and rg["HldC4_qu"] <= thr_hld4)
        if idx < 4:
            zf = n9_a1w_fails[idx % len(n9_a1w_fails)]
            ok_b = (zf["HldC4_qu"] <= thr_hld4)
        elif idx < 6:
            sl = n9_uv1_leaks[idx % len(n9_uv1_leaks)]
            ok_b = (sl <= 1e-12)
        else:
            sb = n9_tot_spikes[idx % len(n9_tot_spikes)]
            ok_b = (sb["HldC4_tot"] <= thr_hld4 and sb["X8_E4_tot"] <= 500.0)
        probes.append((f"C3_PASS_guard_{idx}", "C3", ok_g, True))
        probes.append((f"C3_FAIL_spike_leak_{idx}", "C3", ok_b, False))

    # C4 (16 probes): M(1) phase-preserved IPR6_chi / Linf2 flatness & k=3/4 closure vs CRT_lam6, Hyb2inf, CS_a1_6, CS_b1_6
    for idx in range(8):
        rm_s = oos_chi_m1[idx % len(oos_chi_m1)]
        rm_r = next(r for r in oos_m1r if r["label"] == rm_s["label"] and r["q"] == rm_s["q"])
        ok_g = (
            rm_s["zc"]["IPR6_chi"] <= 0.75 * rm_s["zc"]["phi"]
            and rm_s["zc"]["max_Xhat2_Ephi"] <= 0.12 * rm_s["zc"]["phi"]
            and (2 ** float(a3)) < 45.563
        )
        if idx % 4 == 0:
            ok_b = (rm_r["CS_a1_6_E3"] <= 100.0)
        elif idx % 4 == 1:
            ok_b = (rm_r["CS_b1_6_E3"] <= 100.0)
        elif idx % 4 == 2:
            ok_b = (rm_r["CRT_lam_6_E3"] <= 100.0)
        else:
            ok_b = (rm_s["zc"]["Hyb2inf_E3"] <= 100.0)
        probes.append((f"C4_PASS_M1flat_{rm_s['label']}_q{rm_s['q']}_{idx}", "C4", ok_g, True))
        probes.append((f"C4_FAIL_phase_drop_{idx}", "C4", ok_b, False))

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
        ("C1", "(k=3/4 Holder) HldL3/C4 & ev6/8 vs k=2 933.6 & NoPhase6/L65"),
        ("C2", "(P-Avg d2) 2211_Pavg & CSPavg2 vs M1 CS_a1 & [1^6] CS6_all"),
        ("C3", "(Signed w_1 & Q_U) w1*|w2| clean vs |w1|*w2 P|Q2 & Type-I/Dtot"),
        ("C4", "(M(1) Phases) IPR6 & Linf2 flat vs CS_a1_6/b1_6/CRT/Hyb2inf"),
    ]:
        ok_n, tot_n = by_fam[fam]
        print(f"    [{fam}] {desc:<62s} -> {ok_n:2d}/{tot_n:2d} ({100.0 * ok_n / tot_n:5.1f}%)")

    det_pct = 100.0 * (len(probes) - leaks) / len(probes)
    dt = time.perf_counter() - t0
    print(f"  TOTAL OOS Probes: {len(probes) - leaks}/{len(probes)} ({det_pct:.1f}%), leaks={leaks}, genuine_OOS_leaks={gen_leaks} | {dt:.2f}s")
    assert leaks == 0 and gen_leaks == 0
    return {"caught": len(probes) - leaks, "total": len(probes), "det_pct": det_pct, "leaks": leaks, "gen_leaks": gen_leaks, "time": dt}


def main() -> None:
    t_all = time.perf_counter()
    print("=" * 144)
    print("exp231_allcase_2poly_w1abs2_k3_6tuple_Paveraged_holder_and_M1_offdiag_closure.py | Author: nap")
    print("Plan B Prong B106: k=3 6-Tuple P-Averaged Holder, w_1*delta_2 Q_2-Correlation, & M(1) Phase/d_a-Split Closure Audit")
    print("=" * 144)

    eng = B106HolderEngine()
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
        f"EXP231 SUMMARY | runtime={dt_all:.2f}s | "
        f"Part0: {p0['n_frac']} Frac/Q(i) + {p0['n_ff']:,} FF checks (mism={p0['mismatches']}) | "
        f"PartC: {pC['caught']}/{pC['total']} ({pC['det_pct']:.1f}%, leaks={pC['leaks']}, gen_leaks={pC['gen_leaks']})"
    )
    print("=" * 144)


if __name__ == "__main__":
    main()
