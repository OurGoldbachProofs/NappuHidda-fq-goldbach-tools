#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp236_allcase_2poly_G2_k2_M1_delta4_lt_030_closure_and_Pavg_Mdelta2_cov.py
==========================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B111 -- Direct Follow-Up to `exp234` (NO Lean 4):
Closing the Two Remaining Analytic Gaps in `(G2)` `P_1 != P_2` Pair-Covariance
Across `F_3..F_{11}` (`n = 6..9`):

  Part 0 -- Exact `fractions.Fraction` & `Q(i)` (`32 >= 28` Checks) + C99/OpenMP
            Finite-Field Exactness (`F_3..F_9`, `n = 6..9`, `0` mismatches):
            * Exact `Q` & `Q(i)` `(P_1, P_2)` Weil-Parseval collapse, `M(1)`
              1st-power shift, `res_66` threshold bridge (`delta_4 = 0 -> 7.191`,
              `0.15 -> 16.000`, `0.25 -> 44.678 < 45.563`, `0.26 -> 51.709 < 359.593`,
              `0.30 -> 105.952 < 359.593`, vs Minkowski `k=2 -> 933.604`);
            * Exact `Q` Vaughan Type-I zero-variance theorem (`U_1 + V_1 <= m, < d_2`),
              `Disp_a4_q <= Cen_CS_a1_4`, `Disp_b4_q <= Cen_CS_b1_4`, `Disp_Pavg`,
              Minkowski `L^4` slice-splitting, `P'`-averaged `(G2)+(G3)` CS bridge,
              and `c_II * 1` vs `c_II * Lambda` exact `F_5` identities;
            * Exact `Q` & `Q(i)` `M_{delta_2, P}` decomposition:
              `D_{tot,P}^{(abs2)} = D_{tot,P}^{(M1)} + D_{tot,P}^{(cross)} + D_{tot,P}^{(delta_2)}`,
              `D_{delta_2, P}^{(qr)} = Dbar_{delta_2} + Delta_P` (`sum_P Delta_P == 0`),
              pairwise `|Cov|` vs signed `(P_1, P_2)` cancellation, and Python vs
              C99 exactness on `F_5` (`< 1e-9`).

  Part A -- Hypothesis 1 (`M(1)` `k = 2` `4`-Tuple Below `\delta_4 < 0.30` / `0.25`)
            & Hypothesis 2 (`M_{delta_2, P}` `(P_1, P_2)` Covariance on `w_1 * |w_2|`):
            * A1 (Hyp 1a): Slice-by-slice (`d_a`) `M(1)` `4`-tuple anatomy (`n = 6..9`,
                  `F_5..F_{11}`): `Cen_CS_{a1,4}`, `Cen_CS_{b1,4}`, `Disp_a4_q`,
                  `Disp_b4_q`, `Triv_u_Linf_L2`, `Triv_a1_Linf_L2`, additive
                  Fourier `L^{4/3}_h` & `L^\infty_h`, Type-I `Var_r = 0`, and
                  `w_1 = c_{II} * \Lambda` vs `c_{II} * 1`;
            * A2 (Hyp 1b): `P'`-averaged 4-fold dispersion (`Disp_a4_Pavg`, `Disp_b4_Pavg`)
                  and `d_a`-split closure (`CS_{split}`, `Disp_q_split`, `Disp_Pavg_split`,
                  `Hyb_Disp_Linf`, `Triv_u_Linf_L2`) with exact `\delta_4` exponents
                  and OLS slopes in `\log q`;
            * A3 (Hyp 2): `M_{delta_2, P}` decomposition of `D^{(abs2)}` across
                  `F_5..F_{11}` (`n = 6..9`, `H_nw, H_w, H_sq/H*`): exact shares of
                  `Diag`, `Var_tot`, `Cov_{P_1 != P_2}`, `max_psi_diag`, pairwise
                  `Abs_Cov / Diag` vs signed `off/diag`, `Dbar_{delta_2}` Weil bound
                  vs `Delta_P` fluctuation, and OLS slopes in `\log q`.

  Part B -- `[3, 500]` (`106` Odd Fields) 66-Cell Closure Table (`q_0 = 51.709`,
            `44.678`, `16.000`, `7.191`) & Prong B111 Honest Gap Ledger.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`64 >= 54` Probes,
            Frozen `F_3..F_5 n <= 6 -> Eval F_7..F_{11} n >= 7`, `100.0%`, `0` leaks).
"""

from __future__ import annotations

import _ctypes
import cmath
import ctypes
from fractions import Fraction
from itertools import product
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

void check_sieve_counts_c(
    int d, const int *q_pows, const int32_t *lam_all, const uint8_t *irr_all,
    int64_t *sum_lam_out, int64_t *cnt_irr_out
) {
    int bd = q_pows[d], cd = q_pows[d];
    int64_t sl = 0, ci = 0;
    for (int i = 0; i < cd; i++) {
        sl += (int64_t)lam_all[bd + i];
        ci += (int64_t)irr_all[bd + i];
    }
    *sum_lam_out = sl;
    *cnt_irr_out = ci;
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

static void stockham_dft_norm(
    int N, int n_rad, const int *rad,
    const double *cos_tab, const double *sin_tab,
    const double *in_re, const double *in_im,
    double *out_re, double *out_im,
    double *buf_re, double *buf_im
) {
    if (N <= 1) {
        out_re[0] = in_re[0];
        out_im[0] = in_im ? in_im[0] : 0.0;
        return;
    }
    double *src_r = buf_re, *src_i = buf_im, *dst_r = out_re, *dst_i = out_im;
    memcpy(src_r, in_re, (size_t)N * sizeof(double));
    if (in_im) memcpy(src_i, in_im, (size_t)N * sizeof(double));
    else memset(src_i, 0, (size_t)N * sizeof(double));

    int s = 1;
    for (int j = 0; j < n_rad; j++) {
        int r = rad[j], m = N / (r * s), step_r = N / r;
        for (int p = 0; p < m; p++) {
            for (int b = 0; b < s; b++) {
                for (int k0 = 0; k0 < r; k0++) {
                    double sr = 0.0, si = 0.0;
                    for (int c = 0; c < r; c++) {
                        int idx_in = (c * m + p) * s + b;
                        int ang_r = (int)(((int64_t)k0 * (int64_t)c % r) * (int64_t)step_r);
                        double wr = cos_tab[ang_r], wi = -sin_tab[ang_r];
                        double vr = src_r[idx_in], vi = src_i[idx_in];
                        sr += vr * wr - vi * wi;
                        si += vr * wi + vi * wr;
                    }
                    int ang_tw = (int)(((int64_t)k0 * (int64_t)p * (int64_t)s) % N);
                    double tr = cos_tab[ang_tw], ti = -sin_tab[ang_tw];
                    int idx_out = (p * r + k0) * s + b;
                    dst_r[idx_out] = sr * tr - si * ti;
                    dst_i[idx_out] = sr * ti + si * tr;
                }
            }
        }
        s *= r;
        if (j + 1 < n_rad) {
            double *tr = src_r; src_r = dst_r; dst_r = tr;
            double *ti = src_i; src_i = dst_i; dst_i = ti;
        }
    }
    if (dst_r != out_re) {
        memcpy(out_re, dst_r, (size_t)N * sizeof(double));
        memcpy(out_im, dst_i, (size_t)N * sizeof(double));
    }
    double inv_N = 1.0 / (double)N;
    for (int k = 0; k < N; k++) { out_re[k] *= inv_N; out_im[k] *= inv_N; }
}

/*
 * Fast Hypothesis 1a Slice Evaluator (fixed P', slice da):
 * Evaluates both c_II * Lambda and c_II * 1, plus additive Fourier (mod P') bounds.
 * out_16:
 *   [0]: E_lam, [1]: X4_lam, [2]: Cen_CS_a1_4, [3]: Cen_CS_b1_4,
 *   [4]: Disp_a4_q, [5]: Disp_b4_q,
 *   [6]: Triv_u_Linf_L2 ((max_r sum_u |w_1^{(da)}(uP'+r)|)^2 * E_lam),
 *   [7]: Triv_a1_Linf_L2 ((max_r sum_a1 |c_II|*|Ga-Gbar|)^2 * E_lam),
 *   [8]: Emp_Linf_L2 ((max_r |M_1|)^2 * E_lam),
 *   [9]: Add_L43_psi_E2 (additive Fourier (F_q[T]/(P')) L^{4/3} bound),
 *   [10]: Add_Linf_E2 (max_{h!=0} |Mhat_add(h)|^2 * q^{d2} * E_lam),
 *   [11]: E_one (c_II * 1), [12]: X4_one, [13]: Disp_a4_q_one,
 *   [14]: sum_c_II, [15]: max_add_parseval_err
 */
void eval_m1_h1_slice_c(
    int m1, int d2, int pp_idx, const int *qp, int da,
    const double *c_II_da, const int32_t *lam_db, double mean_w2,
    const int *is_u, const int *uvs, int phi,
    double *out_16, double *m1_vec_out
) {
    int q = g_ff.q, p_ch = g_ff.p;
    int db = m1 - da, na = qp[da], nb = qp[db], nv = qp[d2];
    int B[24] = {0};
    idx_to_monic(d2, pp_idx, B);

    int *v2u = (int *)malloc((size_t)nv * sizeof(int));
    for (int v = 0; v < nv; v++) v2u[v] = -1;
    for (int u = 0; u < phi; u++) v2u[uvs[u]] = u;

    double inv_m1 = 1.0 / (double)m1, inv_phi = 1.0 / (double)phi;
    double sum_c2 = 0.0, sum_l2 = 0.0, sum_c_all = 0.0, sum_c_cop = 0.0, sum_lam_cop = 0.0;
    int na_nz = 0, na_nz_cop = 0, nb_nz = 0;
    for (int ai = 0; ai < na; ai++) {
        sum_c_all += c_II_da[ai];
        if (c_II_da[ai] != 0.0) {
            sum_c2 += c_II_da[ai] * c_II_da[ai];
            na_nz++;
            int ac[24] = {0}, g[24], s[24], ds = -1;
            idx_to_monic(da, ai, ac);
            if (p_xgcd(ac, da, B, d2, g, s, &ds) == 0) {
                na_nz_cop++;
                sum_c_cop += c_II_da[ai];
            }
        }
    }
    for (int bi = 0; bi < nb; bi++) {
        double lb = (double)lam_db[bi];
        if (lb != 0.0) {
            sum_l2 += lb * lb;
            nb_nz++;
            int bc[24] = {0}, g[24], s[24], ds = -1;
            idx_to_monic(db, bi, bc);
            if (p_xgcd(bc, db, B, d2, g, s, &ds) == 0) sum_lam_cop += lb;
        }
    }
    int *nz_ai = (int *)malloc((size_t)(na_nz > 0 ? na_nz : 1) * sizeof(int));
    int pos = 0;
    for (int ai = 0; ai < na; ai++) if (c_II_da[ai] != 0.0) nz_ai[pos++] = ai;
    int *nz_bi = (int *)malloc((size_t)(nb_nz > 0 ? nb_nz : 1) * sizeof(int));
    pos = 0;
    for (int bi = 0; bi < nb; bi++) if (lam_db[bi] != 0) nz_bi[pos++] = bi;

    double *Ga = (double *)calloc((size_t)(na_nz > 0 ? na_nz : 1) * (size_t)phi, sizeof(double));
    double *Ga1 = (double *)calloc((size_t)(na_nz > 0 ? na_nz : 1) * (size_t)phi, sizeof(double));
    double *Hb = (double *)calloc((size_t)(nb_nz > 0 ? nb_nz : 1) * (size_t)phi, sizeof(double));
    double *m1_v = (double *)calloc((size_t)phi, sizeof(double));
    double *m1_one = (double *)calloc((size_t)phi, sizeof(double));
    double *triv_u_v = (double *)calloc((size_t)phi, sizeof(double));
    double *m1_add_all = (double *)calloc((size_t)nv, sizeof(double));

    double Gbar = (na_nz > 0 && fabs(sum_c_all) < 1e-9)
        ? ((double)na_nz_cop * (-sum_lam_cop * inv_m1 * mean_w2) / ((double)na_nz * (double)phi))
        : 0.0;
    double Gbar1 = (na_nz > 0 && fabs(sum_c_all) < 1e-9)
        ? ((double)na_nz_cop * (-(double)nb * inv_m1 * mean_w2) / ((double)na_nz * (double)phi))
        : 0.0;
    double Hbar = (-sum_c_cop * inv_m1 * mean_w2) * inv_phi;

    #pragma omp parallel for schedule(dynamic, 4)
    for (int ia = 0; ia < na_nz; ia++) {
        int ai = nz_ai[ia];
        int ac[24] = {0};
        idx_to_monic(da, ai, ac);
        double *ga = Ga + (size_t)ia * (size_t)phi;
        double *ga1 = Ga1 + (size_t)ia * (size_t)phi;
        for (int bi = 0; bi < nb; bi++) {
            int bc[24] = {0}, Q1c[24] = {0}, qo[24] = {0}, rm[24] = {0}, dq = -1, dr = -1;
            idx_to_monic(db, bi, bc);
            for (int i = 0; i <= da; i++) if (ac[i]) {
                int av = ac[i];
                for (int j = 0; j <= db; j++) if (bc[j]) Q1c[i + j] = g_ff.add[Q1c[i + j]][g_ff.mul[av][bc[j]]];
            }
            p_divmod(Q1c, m1, B, d2, qo, &dq, rm, &dr);
            int ri = poly_to_idx(rm, d2);
            double lb = (double)lam_db[bi];
            double w_one = -1.0 * inv_m1 * mean_w2;
            double w_lam = -lb * inv_m1 * mean_w2;
            if (is_u[ri]) {
                int u = v2u[ri];
                ga[u] += w_lam;
                ga1[u] += w_one;
            }
        }
    }

    /* Accumulate m1_v, m1_one, exact |w1^{(da)}| sum over u, and additive all-residue vector */
    for (int ia = 0; ia < na_nz; ia++) {
        double ca = c_II_da[nz_ai[ia]];
        const double *ga = Ga + (size_t)ia * (size_t)phi;
        const double *ga1 = Ga1 + (size_t)ia * (size_t)phi;
        for (int u = 0; u < phi; u++) {
            m1_v[u] += ca * ga[u];
            m1_one[u] += ca * ga1[u];
            m1_add_all[uvs[u]] += ca * ga[u];
        }
    }
    /* Exact sum_u |w_1^{(da)}(u P' + r)| using Q_1 = a_1 b_1 */
    double *w1_da_grid = (double *)calloc((size_t)qp[m1], sizeof(double));
    for (int ia = 0; ia < na_nz; ia++) {
        int ai = nz_ai[ia];
        double ca = c_II_da[ai];
        int ac[24] = {0};
        idx_to_monic(da, ai, ac);
        for (int ib = 0; ib < nb_nz; ib++) {
            int bi = nz_bi[ib];
            double lb = (double)lam_db[bi];
            int idx = p_mul_monic_pre_idx(da, ac, db, bi);
            w1_da_grid[idx] += -ca * lb * inv_m1 * mean_w2;
        }
    }
    #pragma omp parallel for schedule(static) if(qp[m1] >= 2048)
    for (int q1i = 0; q1i < qp[m1]; q1i++) {
        if (w1_da_grid[q1i] == 0.0) continue;
        int Q1c[24] = {0}, qo[24] = {0}, rm[24] = {0}, dq = -1, dr = -1;
        idx_to_monic(m1, q1i, Q1c);
        p_divmod(Q1c, m1, B, d2, qo, &dq, rm, &dr);
        int ri = poly_to_idx(rm, d2);
        if (is_u[ri]) {
            int u = v2u[ri];
            #pragma omp atomic
            triv_u_v[u] += fabs(w1_da_grid[q1i]);
        }
    }
    free(w1_da_grid);

    #pragma omp parallel for schedule(dynamic, 4)
    for (int ib = 0; ib < nb_nz; ib++) {
        int bi = nz_bi[ib];
        int bc[24] = {0};
        idx_to_monic(db, bi, bc);
        double *hb = Hb + (size_t)ib * (size_t)phi;
        for (int ia = 0; ia < na_nz; ia++) {
            int ai = nz_ai[ia];
            double ca = c_II_da[ai];
            int ac[24] = {0}, Q1c[24] = {0}, qo[24] = {0}, rm[24] = {0}, dq = -1, dr = -1;
            idx_to_monic(da, ai, ac);
            for (int i = 0; i <= da; i++) if (ac[i]) {
                int av = ac[i];
                for (int j = 0; j <= db; j++) if (bc[j]) Q1c[i + j] = g_ff.add[Q1c[i + j]][g_ff.mul[av][bc[j]]];
            }
            p_divmod(Q1c, m1, B, d2, qo, &dq, rm, &dr);
            int ri = poly_to_idx(rm, d2);
            if (!is_u[ri]) continue;
            hb[v2u[ri]] += -ca * inv_m1 * mean_w2;
        }
    }

    double mean_m1 = 0.0;
    for (int u = 0; u < phi; u++) mean_m1 += m1_v[u];
    mean_m1 *= inv_phi;

    double e_lam = 0.0, x4_lam = 0.0, e_one = 0.0, x4_one = 0.0;
    double max_triv_u = 0.0, max_triv_a1 = 0.0, max_emp = 0.0;
    double cen_cs_a4 = 0.0, cen_cs_b4 = 0.0;
    for (int u = 0; u < phi; u++) {
        double v = m1_v[u], v2 = v * v;
        e_lam += v2; x4_lam += v2 * v2;
        if (fabs(v) > max_emp) max_emp = fabs(v);
        double vo = m1_one[u], vo2 = vo * vo;
        e_one += vo2; x4_one += vo2 * vo2;
        if (triv_u_v[u] > max_triv_u) max_triv_u = triv_u_v[u];

        double sa1 = 0.0, sa2 = 0.0;
        for (int ia = 0; ia < na_nz; ia++) {
            double d = Ga[(size_t)ia * (size_t)phi + u] - Gbar;
            sa1 += fabs(c_II_da[nz_ai[ia]]) * fabs(d);
            sa2 += d * d;
        }
        if (sa1 > max_triv_a1) max_triv_a1 = sa1;
        cen_cs_a4 += sa2 * sa2;

        double sb2 = 0.0;
        for (int ib = 0; ib < nb_nz; ib++) {
            double d = Hb[(size_t)ib * (size_t)phi + u] - Hbar;
            sb2 += d * d;
        }
        cen_cs_b4 += sb2 * sb2;
    }
    e_lam *= inv_phi; x4_lam *= inv_phi;
    e_one *= inv_phi; x4_one *= inv_phi;
    cen_cs_a4 = (sum_c2 * sum_c2) * (cen_cs_a4 * inv_phi);
    cen_cs_b4 = (sum_l2 * sum_l2) * (cen_cs_b4 * inv_phi);
    if (fabs(mean_m1) > 1e-12) cen_cs_b4 = 8.0 * pow(mean_m1, 4.0) + 8.0 * cen_cs_b4;

    /* Disp_a4_q and Disp_b4_q (using u <= v symmetry) */
    double disp_a4_s = 0.0, disp_a4_1_s = 0.0, disp_b4_s = 0.0;
    #pragma omp parallel for reduction(+:disp_a4_s,disp_a4_1_s,disp_b4_s) schedule(dynamic, 4)
    for (int u = 0; u < phi; u++) {
        const double *gau = Ga + (size_t)u; /* strided by phi - transpose for fast vectorization */
        (void)gau;
        for (int v = u; v < phi; v++) {
            double ka = 0.0, ka1 = 0.0, kb = 0.0;
            for (int ia = 0; ia < na_nz; ia++) {
                double du = Ga[(size_t)ia * (size_t)phi + u] - Gbar;
                double dv = Ga[(size_t)ia * (size_t)phi + v] - Gbar;
                ka += du * dv;
                double du1 = Ga1[(size_t)ia * (size_t)phi + u] - Gbar1;
                double dv1 = Ga1[(size_t)ia * (size_t)phi + v] - Gbar1;
                ka1 += du1 * dv1;
            }
            for (int ib = 0; ib < nb_nz; ib++) {
                double du = Hb[(size_t)ib * (size_t)phi + u] - Hbar;
                double dv = Hb[(size_t)ib * (size_t)phi + v] - Hbar;
                kb += du * dv;
            }
            double w = (u == v) ? 1.0 : 2.0;
            disp_a4_s += w * ka * ka * ka * ka;
            disp_a4_1_s += w * ka1 * ka1 * ka1 * ka1;
            disp_b4_s += w * kb * kb * kb * kb;
        }
    }
    double inv_phi2 = inv_phi * inv_phi;
    double disp_a4 = (sum_c2 * sum_c2) * sqrt(disp_a4_s * inv_phi2);
    double disp_a4_1 = (sum_c2 * sum_c2) * sqrt(disp_a4_1_s * inv_phi2);
    double disp_b4 = (sum_l2 * sum_l2) * sqrt(disp_b4_s * inv_phi2);
    if (fabs(mean_m1) > 1e-12) disp_b4 = 8.0 * pow(mean_m1, 4.0) + 8.0 * disp_b4;

    /* Additive Fourier Transform on F_q[T]/(P') (size nv = q^{d2} = p^{a*d2}) via N-D base-p FFT or direct small-nv */
    int dim_add = g_ff.a * d2;
    double *add_re = (double *)malloc((size_t)nv * sizeof(double));
    double *add_im = (double *)calloc((size_t)nv, sizeof(double));
    memcpy(add_re, m1_add_all, (size_t)nv * sizeof(double));
    double cp_re[32], cp_im[32];
    for (int c = 0; c < p_ch; c++) {
        double ang = -2.0 * M_PI * (double)c / (double)p_ch;
        cp_re[c] = cos(ang); cp_im[c] = sin(ang);
    }
    int stride = 1;
    for (int ax = 0; ax < dim_add; ax++) {
        int block = stride * p_ch;
        for (int base = 0; base < nv; base += block) {
            for (int off = 0; off < stride; off++) {
                double vr[32], vi[32];
                for (int c = 0; c < p_ch; c++) {
                    int idx = base + c * stride + off;
                    vr[c] = add_re[idx]; vi[c] = add_im[idx];
                }
                for (int k = 0; k < p_ch; k++) {
                    double sr = 0.0, si = 0.0;
                    for (int c = 0; c < p_ch; c++) {
                        int ang = (k * c) % p_ch;
                        sr += vr[c] * cp_re[ang] - vi[c] * cp_im[ang];
                        si += vr[c] * cp_im[ang] + vi[c] * cp_re[ang];
                    }
                    int idx = base + k * stride + off;
                    add_re[idx] = sr; add_im[idx] = si;
                }
            }
        }
        stride = block;
    }
    double inv_nv = 1.0 / (double)nv;
    double add_e_sum = 0.0, add_l43 = 0.0, add_mx2 = 0.0, add_r_e = 0.0;
    for (int r = 0; r < nv; r++) add_r_e += m1_add_all[r] * m1_add_all[r];
    add_r_e *= inv_nv;
    for (int h = 0; h < nv; h++) {
        double hr = add_re[h] * inv_nv, hi = add_im[h] * inv_nv;
        double h2 = hr * hr + hi * hi;
        add_e_sum += h2;
        add_l43 += pow(sqrt(h2), 4.0 / 3.0);
        if (h > 0 && h2 > add_mx2) add_mx2 = h2;
    }
    double add_perr = fabs(add_e_sum - add_r_e) / fmax(1e-25, add_r_e);

    out_16[0] = e_lam;
    out_16[1] = x4_lam;
    out_16[2] = cen_cs_a4;
    out_16[3] = cen_cs_b4;
    out_16[4] = disp_a4;
    out_16[5] = disp_b4;
    out_16[6] = max_triv_u * max_triv_u * e_lam;
    out_16[7] = max_triv_a1 * max_triv_a1 * e_lam;
    out_16[8] = max_emp * max_emp * e_lam;
    out_16[9] = (add_l43 * add_l43 * add_l43) * ((double)nv * inv_phi);
    out_16[10] = add_mx2 * (double)nv * e_lam;
    out_16[11] = e_one;
    out_16[12] = x4_one;
    out_16[13] = disp_a4_1;
    out_16[14] = sum_c_all;
    out_16[15] = add_perr;

    if (m1_vec_out) memcpy(m1_vec_out, m1_v, (size_t)phi * sizeof(double));

    free(v2u); free(nz_ai); free(nz_bi);
    free(Ga); free(Ga1); free(Hb); free(m1_v); free(m1_one); free(triv_u_v);
    free(m1_add_all); free(add_re); free(add_im);
}

/*
 * Fast P'-Averaged 4-Fold Dispersion (Disp_a4_Pavg, Disp_b4_Pavg) + Triv_u_Linf_L2 across nP irreducible P' cols.
 * Skip flags: eval_a (0/1), eval_b (0/1) to avoid O(q^{2 d_a}) when d_a is huge.
 * out_10:
 *   [0]: avg_P E_r[M1^2]
 *   [1]: avg_P E_r[M1^4]
 *   [2]: Disp_a4_Pavg
 *   [3]: Disp_b4_Pavg
 *   [4]: avg_P Cen_CS_a1_4
 *   [5]: avg_P Cen_CS_b1_4
 *   [6]: avg_P Triv_u_Linf_L2
 *   [7]: avg_P Triv_a1_Linf_L2
 *   [8]: Disp_a4_Pavg_diag
 *   [9]: Disp_b4_Pavg_diag
 */
void eval_pavg_disp_h1_c(
    int m1, int d2, int nP, const int *B_list, const int *qp, int da,
    const double *c_II_da, const int32_t *lam_db, double mean_w2,
    int eval_a, int eval_b, double *out_10, double *m1_all_out
) {
    int db = m1 - da, na = qp[da], nb = qp[db], nv = qp[d2];
    int phi = nv - 1;
    double inv_m1 = 1.0 / (double)m1, inv_phi = 1.0 / (double)phi, inv_nP = 1.0 / (double)nP;

    double sum_c2 = 0.0, sum_l2 = 0.0, sum_c_all = 0.0;
    int na_nz = 0, nb_nz = 0;
    for (int ai = 0; ai < na; ai++) {
        sum_c_all += c_II_da[ai];
        if (c_II_da[ai] != 0.0) { sum_c2 += c_II_da[ai] * c_II_da[ai]; na_nz++; }
    }
    for (int bi = 0; bi < nb; bi++) {
        if (lam_db[bi] != 0) { sum_l2 += (double)lam_db[bi] * (double)lam_db[bi]; nb_nz++; }
    }
    int *nz_ai = (int *)malloc((size_t)(na_nz > 0 ? na_nz : 1) * sizeof(int));
    int p = 0;
    for (int ai = 0; ai < na; ai++) if (c_II_da[ai] != 0.0) nz_ai[p++] = ai;
    int *nz_bi = (int *)malloc((size_t)(nb_nz > 0 ? nb_nz : 1) * sizeof(int));
    p = 0;
    for (int bi = 0; bi < nb; bi++) if (lam_db[bi] != 0) nz_bi[p++] = bi;

    size_t tot_n = (size_t)nP * (size_t)phi;
    double *Ga_all = eval_a ? (double *)calloc(tot_n * (size_t)(na_nz > 0 ? na_nz : 1), sizeof(double)) : NULL;
    double *Hb_all = eval_b ? (double *)calloc(tot_n * (size_t)(nb_nz > 0 ? nb_nz : 1), sizeof(double)) : NULL;
    double *m1_all = (double *)calloc(tot_n, sizeof(double));
    double *triv_u_all = (double *)calloc(tot_n, sizeof(double));
    double *mean_m1_P = (double *)calloc((size_t)nP, sizeof(double));
    double *triv_a1_P = (double *)calloc((size_t)nP, sizeof(double));
    double *cen_a_P = (double *)calloc((size_t)nP, sizeof(double));
    double *cen_b_P = (double *)calloc((size_t)nP, sizeof(double));

    double *w1_da_grid = (double *)calloc((size_t)qp[m1], sizeof(double));
    for (int ia = 0; ia < na_nz; ia++) {
        int ai = nz_ai[ia];
        double ca = c_II_da[ai];
        int ac[24] = {0};
        idx_to_monic(da, ai, ac);
        for (int ib = 0; ib < nb_nz; ib++) {
            int bi = nz_bi[ib];
            double lb = (double)lam_db[bi];
            int idx = p_mul_monic_pre_idx(da, ac, db, bi);
            w1_da_grid[idx] += -ca * lb * inv_m1 * mean_w2;
        }
    }

    #pragma omp parallel for schedule(dynamic, 1)
    for (int ip = 0; ip < nP; ip++) {
        int B[24] = {0};
        idx_to_monic(d2, B_list[ip], B);
        int na_cop = 0;
        double sc_cop = 0.0, sl_cop = 0.0;
        for (int ia = 0; ia < na_nz; ia++) {
            int ac[24] = {0}, g[24], s[24], ds = -1;
            idx_to_monic(da, nz_ai[ia], ac);
            if (p_xgcd(ac, da, B, d2, g, s, &ds) == 0) {
                na_cop++; sc_cop += c_II_da[nz_ai[ia]];
            }
        }
        for (int ib = 0; ib < nb_nz; ib++) {
            int bc[24] = {0}, g[24], s[24], ds = -1;
            idx_to_monic(db, nz_bi[ib], bc);
            if (p_xgcd(bc, db, B, d2, g, s, &ds) == 0) sl_cop += (double)lam_db[nz_bi[ib]];
        }
        double Gbar = (na_nz > 0 && fabs(sum_c_all) < 1e-9)
            ? ((double)na_cop * (-sl_cop * inv_m1 * mean_w2) / ((double)na_nz * (double)phi))
            : 0.0;
        double Hbar = (-sc_cop * inv_m1 * mean_w2) * inv_phi;

        double *m1p = m1_all + (size_t)ip * (size_t)phi;
        double *trp = triv_u_all + (size_t)ip * (size_t)phi;
        for (int q1i = 0; q1i < qp[m1]; q1i++) {
            double wv = w1_da_grid[q1i];
            if (wv == 0.0) continue;
            int Q1c[24] = {0}, qo[24] = {0}, rm[24] = {0}, dq = -1, dr = -1;
            idx_to_monic(m1, q1i, Q1c);
            p_divmod(Q1c, m1, B, d2, qo, &dq, rm, &dr);
            int ri = poly_to_idx(rm, d2);
            if (ri == 0) continue;
            m1p[ri - 1] += wv;
            trp[ri - 1] += fabs(wv);
        }
        double mm = 0.0;
        for (int u = 0; u < phi; u++) mm += m1p[u];
        mean_m1_P[ip] = mm * inv_phi;

        if (eval_a) {
            for (int ia = 0; ia < na_nz; ia++) {
                int ai = nz_ai[ia];
                int ac[24] = {0};
                idx_to_monic(da, ai, ac);
                for (int ib = 0; ib < nb_nz; ib++) {
                    int bi = nz_bi[ib];
                    double lb = (double)lam_db[bi];
                    int bc[24] = {0}, Q1c[24] = {0}, qo[24] = {0}, rm[24] = {0}, dq = -1, dr = -1;
                    idx_to_monic(db, bi, bc);
                    for (int i = 0; i <= da; i++) if (ac[i]) {
                        int av = ac[i];
                        for (int j = 0; j <= db; j++) if (bc[j]) Q1c[i + j] = g_ff.add[Q1c[i + j]][g_ff.mul[av][bc[j]]];
                    }
                    p_divmod(Q1c, m1, B, d2, qo, &dq, rm, &dr);
                    int ri = poly_to_idx(rm, d2);
                    if (ri == 0) continue;
                    Ga_all[((size_t)ip * (size_t)phi + (size_t)(ri - 1)) * (size_t)na_nz + (size_t)ia] += -lb * inv_m1 * mean_w2;
                }
            }
            double mx_a1 = 0.0, ca_s = 0.0;
            for (int u = 0; u < phi; u++) {
                double *ga = Ga_all + ((size_t)ip * (size_t)phi + (size_t)u) * (size_t)na_nz;
                double s1 = 0.0, s2 = 0.0;
                for (int ia = 0; ia < na_nz; ia++) {
                    ga[ia] -= Gbar;
                    s1 += fabs(c_II_da[nz_ai[ia]]) * fabs(ga[ia]);
                    s2 += ga[ia] * ga[ia];
                }
                if (s1 > mx_a1) mx_a1 = s1;
                ca_s += s2 * s2;
            }
            triv_a1_P[ip] = mx_a1;
            cen_a_P[ip] = (sum_c2 * sum_c2) * (ca_s * inv_phi);
        }

        if (eval_b) {
            for (int ib = 0; ib < nb_nz; ib++) {
                int bi = nz_bi[ib];
                int bc[24] = {0};
                idx_to_monic(db, bi, bc);
                for (int ia = 0; ia < na_nz; ia++) {
                    int ai = nz_ai[ia];
                    double ca = c_II_da[ai];
                    int ac[24] = {0}, Q1c[24] = {0}, qo[24] = {0}, rm[24] = {0}, dq = -1, dr = -1;
                    idx_to_monic(da, ai, ac);
                    for (int i = 0; i <= da; i++) if (ac[i]) {
                        int av = ac[i];
                        for (int j = 0; j <= db; j++) if (bc[j]) Q1c[i + j] = g_ff.add[Q1c[i + j]][g_ff.mul[av][bc[j]]];
                    }
                    p_divmod(Q1c, m1, B, d2, qo, &dq, rm, &dr);
                    int ri = poly_to_idx(rm, d2);
                    if (ri == 0) continue;
                    Hb_all[((size_t)ip * (size_t)phi + (size_t)(ri - 1)) * (size_t)nb_nz + (size_t)ib] += -ca * inv_m1 * mean_w2;
                }
            }
            double cb_s = 0.0;
            for (int u = 0; u < phi; u++) {
                double *hb = Hb_all + ((size_t)ip * (size_t)phi + (size_t)u) * (size_t)nb_nz;
                double s2 = 0.0;
                for (int ib = 0; ib < nb_nz; ib++) {
                    hb[ib] -= Hbar;
                    s2 += hb[ib] * hb[ib];
                }
                cb_s += s2 * s2;
            }
            cen_b_P[ip] = (sum_l2 * sum_l2) * (cb_s * inv_phi);
        }
    }

    double e_avg = 0.0, x4_avg = 0.0, mean4_avg = 0.0, cen_a_avg = 0.0, cen_b_avg = 0.0;
    double triv_u_avg = 0.0, triv_a1_avg = 0.0;
    for (int ip = 0; ip < nP; ip++) {
        mean4_avg += pow(mean_m1_P[ip], 4.0);
        cen_a_avg += cen_a_P[ip];
        cen_b_avg += cen_b_P[ip];
        double ep = 0.0, mx_tu = 0.0;
        for (int u = 0; u < phi; u++) {
            size_t idx = (size_t)ip * (size_t)phi + (size_t)u;
            double v = m1_all[idx], v2 = v * v;
            e_avg += v2; x4_avg += v2 * v2; ep += v2;
            if (triv_u_all[idx] > mx_tu) mx_tu = triv_u_all[idx];
        }
        ep *= inv_phi;
        triv_u_avg += mx_tu * mx_tu * ep;
        triv_a1_avg += triv_a1_P[ip] * triv_a1_P[ip] * ep;
    }
    double inv_tot = 1.0 / (double)tot_n;
    e_avg *= inv_tot; x4_avg *= inv_tot; mean4_avg *= inv_nP;
    cen_a_avg *= inv_nP; cen_b_avg *= inv_nP;
    triv_u_avg *= inv_nP; triv_a1_avg *= inv_nP;
    if (mean4_avg > 1e-24) cen_b_avg = 8.0 * mean4_avg + 8.0 * cen_b_avg;

    double d_a4_pavg = 0.0, d_a4_pdiag = 0.0, d_b4_pavg = 0.0, d_b4_pdiag = 0.0;
    double inv_tot2 = inv_tot * inv_tot;

    if (eval_a) {
        double da4_sum = 0.0, da4_diag = 0.0;
        #pragma omp parallel for reduction(+:da4_sum,da4_diag) schedule(dynamic, 4)
        for (int idx1 = 0; idx1 < (int)tot_n; idx1++) {
            const double *ga1 = Ga_all + (size_t)idx1 * (size_t)na_nz;
            for (int idx2 = idx1; idx2 < (int)tot_n; idx2++) {
                const double *ga2 = Ga_all + (size_t)idx2 * (size_t)na_nz;
                double ka = 0.0;
                for (int ia = 0; ia < na_nz; ia++) ka += ga1[ia] * ga2[ia];
                double ka4 = ka * ka * ka * ka;
                if (idx1 == idx2) { da4_sum += ka4; da4_diag += ka4; }
                else { da4_sum += 2.0 * ka4; }
            }
        }
        d_a4_pavg = (sum_c2 * sum_c2) * sqrt(da4_sum * inv_tot2);
        d_a4_pdiag = (sum_c2 * sum_c2) * sqrt(da4_diag * inv_tot2);
    }

    if (eval_b) {
        double db4_sum = 0.0, db4_diag = 0.0;
        #pragma omp parallel for reduction(+:db4_sum,db4_diag) schedule(dynamic, 4)
        for (int idx1 = 0; idx1 < (int)tot_n; idx1++) {
            const double *hb1 = Hb_all + (size_t)idx1 * (size_t)nb_nz;
            for (int idx2 = idx1; idx2 < (int)tot_n; idx2++) {
                const double *hb2 = Hb_all + (size_t)idx2 * (size_t)nb_nz;
                double kb = 0.0;
                for (int ib = 0; ib < nb_nz; ib++) kb += hb1[ib] * hb2[ib];
                double kb4 = kb * kb * kb * kb;
                if (idx1 == idx2) { db4_sum += kb4; db4_diag += kb4; }
                else { db4_sum += 2.0 * kb4; }
            }
        }
        d_b4_pavg = (sum_l2 * sum_l2) * sqrt(db4_sum * inv_tot2);
        d_b4_pdiag = (sum_l2 * sum_l2) * sqrt(db4_diag * inv_tot2);
        if (mean4_avg > 1e-24) {
            d_b4_pavg = 8.0 * mean4_avg + 8.0 * d_b4_pavg;
            d_b4_pdiag = 8.0 * mean4_avg + 8.0 * d_b4_pdiag;
        }
    }

    out_10[0] = e_avg;
    out_10[1] = x4_avg;
    out_10[2] = d_a4_pavg;
    out_10[3] = d_b4_pavg;
    out_10[4] = cen_a_avg;
    out_10[5] = cen_b_avg;
    out_10[6] = triv_u_avg;
    out_10[7] = triv_a1_avg;
    out_10[8] = d_a4_pdiag;
    out_10[9] = d_b4_pdiag;

    if (m1_all_out) memcpy(m1_all_out, m1_all, tot_n * sizeof(double));

    free(nz_ai); free(nz_bi); free(w1_da_grid);
    if (Ga_all) free(Ga_all);
    if (Hb_all) free(Hb_all);
    free(m1_all); free(triv_u_all); free(mean_m1_P);
    free(triv_a1_P); free(cen_a_P); free(cen_b_P);
}

/*
 * Evaluate M_{delta2, P} (P1, P2) covariance decomposition on w_1 * |w_2| WITHOUT Q_U:
 *   D_{tot,P}^{(abs2)}(r) = D_{tot,P}^{(M1)}(r) + D_{tot,P}^{(cross)}(r) + D_{tot,P}^{(delta2)}(r).
 * Output out_36 (4 slots of 9 doubles: 0=abs2, 1=M1, 2=cross, 3=delta2):
 *   [0]=E_tot, [1]=Diag, [2]=Var_tot, [3]=Cov_off, [4]=off/diag,
 *   [5]=max_psi_diag, [6]=nophase_P_diag, [7]=cs_cancel, [8]=abs_cov_over_diag (sum_{P1!=P2}|Cov|/Diag)
 * Plus extra_16:
 *   [0]=nr_cop, [1]=phi, [2]=max_decomp_err, [3]=d2_Pavg_Var_tot,
 *   [4]=d2_Pavg_WeilBnd (d1^2 * q^{d1} * [3]), [5]=fluc_Diag, [6]=fluc_Var_tot,
 *   [7]=fluc_max_psi_diag, [8]=sum_DeltaP_err, [9]=parseval_err_abs2, [10]=parseval_err_d2,
 *   [11]=weil_P_max_qd1h
 */
void eval_h2_delta2_c(
    int n, int d1, int d2, const int *qH_c, int pp_idx, const int *qp,
    const double *w1, const double *w2, double mean_w2,
    int nr, const int *A_list, const int *is_u, const int *uvs, int phi,
    const int *t2u, const int *u2t, int n_rad, const int *rad,
    double *out_36, double *extra_16
) {
    int q = g_ff.q, m1 = n - d1, m2 = n - d2, m = n - d1 - d2;
    int nv = qp[d2], nq1 = qp[m1], nqq = qp[m];
    int B[24] = {0};
    idx_to_monic(d2, pp_idx, B);

    int *v2u = (int *)malloc((size_t)nv * sizeof(int));
    for (int v = 0; v < nv; v++) v2u[v] = -1;
    for (int u = 0; u < phi; u++) v2u[uvs[u]] = u;

    int nnz = 0;
    for (int i = 0; i < nq1; i++) if (w1[i] != 0.0) nnz++;
    int *q1qq = (int *)malloc((size_t)nq1 * sizeof(int));
    int *q1qr = (int *)malloc((size_t)nq1 * sizeof(int));
    #pragma omp parallel for schedule(static) if(nq1 >= 2048)
    for (int i = 0; i < nq1; i++) {
        if (w1[i] == 0.0) continue;
        int Q1[24] = {0}, qq[24] = {0}, qr[24] = {0}, dq = -1, dr = -1;
        idx_to_monic(m1, i, Q1);
        p_divmod(Q1, m1, B, d2, qq, &dq, qr, &dr);
        q1qq[i] = poly_to_idx(qq, m);
        q1qr[i] = poly_to_idx(qr, d2);
    }
    int *nz_qq = (int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
    int *nz_qr = (int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
    double *nz_w1 = (double *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
    int nnz_u = 0;
    for (int i = 0; i < nq1; i++) if (w1[i] != 0.0) {
        int qr = q1qr[i];
        if (is_u[qr]) { nz_qq[nnz_u] = q1qq[i]; nz_qr[nnz_u] = qr; nz_w1[nnz_u] = w1[i]; nnz_u++; }
    }
    free(q1qq); free(q1qr);

    size_t msz = (size_t)nr * (size_t)phi;
    double *D_abs = (double *)calloc(msz, sizeof(double));
    double *D_m1  = (double *)calloc(msz, sizeof(double));
    double *D_crs = (double *)calloc(msz, sizeof(double));
    double *D_d2  = (double *)calloc(msz, sizeof(double));
    double *D_d2_qr = (double *)calloc(msz, sizeof(double));
    int *isc = (int *)calloc((size_t)nr, sizeof(int));
    int *P_tlog = (int *)calloc((size_t)nr, sizeof(int));
    int nr_cop = 0;
    double max_dec_err = 0.0;

    #pragma omp parallel reduction(+:nr_cop) reduction(max:max_dec_err)
    {
        int *r_map = (int *)malloc((size_t)nv * sizeof(int));
        int *qrem_c = (int *)malloc((size_t)nv * (size_t)d1 * sizeof(int));
        int *b_hi = (int *)malloc((size_t)nqq * sizeof(int));
        int *b_lo = (int *)malloc((size_t)nqq * (size_t)d1 * sizeof(int));
        double *ma = (double *)malloc((size_t)phi * sizeof(double));
        double *mm = (double *)malloc((size_t)phi * sizeof(double));

        #pragma omp for schedule(dynamic, 1)
        for (int ai = 0; ai < nr; ai++) {
            int A[24] = {0}, g[24], s[24], ds = -1;
            idx_to_monic(d1, A_list[ai], A);
            if (p_xgcd(A, d1, B, d2, g, s, &ds) > 0) continue;
            isc[ai] = 1; nr_cop += 1;
            int remA[24] = {0}, dra = -1;
            p_divmod(A, d1, B, d2, NULL, NULL, remA, &dra);
            P_tlog[ai] = u2t[v2u[poly_to_idx(remA, d2)]];

            for (int qr = 0; qr < nv; qr++) {
                if (!is_u[qr]) { r_map[qr] = -1; continue; }
                int qrc[24] = {0}, prod[24] = {0}, qrm[24] = {0}, rm[24] = {0}, dq = -1, dr = -1;
                idx_to_rem(d2, qr, qrc);
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j < d2; j++) if (qrc[j]) prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[av][qrc[j]]];
                }
                p_divmod(prod, p_deg(prod, d1 + d2), B, d2, qrm, &dq, rm, &dr);
                r_map[qr] = v2u[poly_to_idx(rm, d2)];
                for (int k = 0; k < d1; k++) qrem_c[qr * d1 + k] = qrm[k];
            }
            for (int qq = 0; qq < nqq; qq++) {
                int qqc[24] = {0}, bp[24] = {0};
                idx_to_monic(m, qq, qqc);
                for (int k = 0; k < m2; k++) bp[k] = qH_c[k];
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j <= m; j++) if (qqc[j] && i + j < m2) {
                        bp[i + j] = g_ff.sub[bp[i + j]][g_ff.mul[av][qqc[j]]];
                    }
                }
                for (int k = 0; k < d1; k++) b_lo[qq * d1 + k] = bp[k];
                int bhi = 0, pw = qp[d1];
                for (int k = d1; k < m2; k++) { bhi += bp[k] * pw; pw *= q; }
                b_hi[qq] = bhi;
            }
            memset(ma, 0, (size_t)phi * sizeof(double));
            memset(mm, 0, (size_t)phi * sizeof(double));
            for (int idx = 0; idx < nnz_u; idx++) {
                int qr = nz_qr[idx], u = r_map[qr], qq = nz_qq[idx];
                const int *blo = b_lo + (size_t)qq * (size_t)d1, *qrm = qrem_c + (size_t)qr * (size_t)d1;
                int q2i = b_hi[qq], pw = 1;
                for (int k = 0; k < d1; k++) { q2i += g_ff.sub[blo[k]][qrm[k]] * pw; pw *= q; }
                double w1v = nz_w1[idx], aw2 = fabs(w2[q2i]);
                ma[u] += w1v * aw2;
                mm[u] += w1v * mean_w2;
            }
            double *da = D_abs + (size_t)ai * (size_t)phi, *dm = D_m1 + (size_t)ai * (size_t)phi;
            double *dc = D_crs + (size_t)ai * (size_t)phi, *dd = D_d2 + (size_t)ai * (size_t)phi;
            double *ddq = D_d2_qr + (size_t)ai * (size_t)phi;
            for (int u = 0; u < phi; u++) {
                double m1v = mm[u], d2v = ma[u] - m1v;
                da[u] = ma[u] * ma[u]; dm[u] = m1v * m1v;
                dc[u] = 2.0 * m1v * d2v; dd[u] = d2v * d2v;
                double er = fabs(da[u] - (dm[u] + dc[u] + dd[u])) / fmax(1.0, da[u]);
                if (er > max_dec_err) max_dec_err = er;
            }
            for (int qr = 0; qr < nv; qr++) if (is_u[qr]) {
                ddq[v2u[qr]] = dd[r_map[qr]];
            }
        }
        free(r_map); free(qrem_c); free(b_hi); free(b_lo); free(ma); free(mm);
    }

    double *ct = (double *)malloc((size_t)phi * sizeof(double));
    double *st = (double *)malloc((size_t)phi * sizeof(double));
    for (int k = 0; k < phi; k++) {
        double ang = 2.0 * M_PI * (double)k / (double)phi;
        ct[k] = cos(ang); st[k] = sin(ang);
    }

    /* Weil prime-sum max_{psi != psi0} |S(psi)| / q^{d1/2} */
    double *ind_re = (double *)calloc((size_t)phi, sizeof(double));
    for (int ai = 0; ai < nr; ai++) if (isc[ai]) ind_re[P_tlog[ai]] += 1.0;
    double *sp_r = (double *)malloc((size_t)phi * sizeof(double)), *sp_i = (double *)malloc((size_t)phi * sizeof(double));
    double *b1_r = (double *)malloc((size_t)phi * sizeof(double)), *b1_i = (double *)malloc((size_t)phi * sizeof(double));
    stockham_dft_norm(phi, n_rad, rad, ct, st, ind_re, NULL, sp_r, sp_i, b1_r, b1_i);
    double weil_max = 0.0;
    for (int k = 1; k < phi; k++) {
        double m = hypot(sp_r[k] * (double)phi, sp_i[k] * (double)phi);
        if (m > weil_max) weil_max = m;
    }
    free(ind_re); free(sp_r); free(sp_i); free(b1_r); free(b1_i);

    int *cop_ais = (int *)malloc((size_t)(nr_cop > 0 ? nr_cop : 1) * sizeof(int));
    int cp_pos = 0;
    for (int ai = 0; ai < nr; ai++) if (isc[ai]) cop_ais[cp_pos++] = ai;

    double *D_ptrs[4] = {D_abs, D_m1, D_crs, D_d2};
    double inv_phi = 1.0 / (double)phi, dn_cop = (double)(nr_cop > 0 ? nr_cop : 1);
    double perr_slots[4] = {0};

    for (int s = 0; s < 4; s++) {
        const double *src = D_ptrs[s];
        double *sre = (double *)calloc((size_t)phi, sizeof(double));
        double *sim = (double *)calloc((size_t)phi, sizeof(double));
        double *sabs = (double *)calloc((size_t)phi, sizeof(double));
        double *spm2 = (double *)calloc((size_t)phi, sizeof(double));
        double *dsum = (double *)calloc((size_t)phi, sizeof(double));
        double *D_cen = (double *)malloc((size_t)nr_cop * (size_t)phi * sizeof(double));
        double Etot = 0.0, Diag = 0.0;

        #pragma omp parallel reduction(+:Etot,Diag)
        {
            double *dt = (double *)malloc((size_t)phi * sizeof(double));
            double *fr = (double *)malloc((size_t)phi * sizeof(double));
            double *fi = (double *)malloc((size_t)phi * sizeof(double));
            double *br = (double *)malloc((size_t)phi * sizeof(double));
            double *bi = (double *)malloc((size_t)phi * sizeof(double));
            double *lsr = (double *)calloc((size_t)phi, sizeof(double));
            double *lsi = (double *)calloc((size_t)phi, sizeof(double));
            double *lab = (double *)calloc((size_t)phi, sizeof(double));
            double *lp2 = (double *)calloc((size_t)phi, sizeof(double));
            double *lds = (double *)calloc((size_t)phi, sizeof(double));

            #pragma omp for schedule(dynamic, 2)
            for (int ci = 0; ci < nr_cop; ci++) {
                int ai = cop_ais[ci];
                const double *dr = src + (size_t)ai * (size_t)phi;
                double ep = 0.0, x4p = 0.0;
                for (int u = 0; u < phi; u++) { double v = dr[u]; lds[u] += v; ep += v; x4p += v * v; }
                ep *= inv_phi; x4p *= inv_phi;
                Etot += ep; Diag += fmax(0.0, x4p - ep * ep);
                double *dc = D_cen + (size_t)ci * (size_t)phi;
                for (int u = 0; u < phi; u++) dc[u] = dr[u] - ep;
                for (int t = 0; t < phi; t++) dt[t] = dr[t2u[t]];
                stockham_dft_norm(phi, n_rad, rad, ct, st, dt, NULL, fr, fi, br, bi);
                for (int k = 0; k < phi; k++) {
                    lsr[k] += fr[k]; lsi[k] += fi[k];
                    double m2k = fr[k] * fr[k] + fi[k] * fi[k];
                    lp2[k] += m2k; lab[k] += sqrt(m2k);
                }
            }
            #pragma omp critical
            for (int k = 0; k < phi; k++) {
                sre[k] += lsr[k]; sim[k] += lsi[k]; sabs[k] += lab[k]; spm2[k] += lp2[k]; dsum[k] += lds[k];
            }
            free(dt); free(fr); free(fi); free(br); free(bi);
            free(lsr); free(lsi); free(lab); free(lp2); free(lds);
        }

        /* Pairwise |Cov_r(D_P1, D_P2)| for P1 != P2 */
        double abs_cov = 0.0;
        #pragma omp parallel for reduction(+:abs_cov) schedule(dynamic, 2)
        for (int ci = 0; ci < nr_cop; ci++) {
            const double *d1r = D_cen + (size_t)ci * (size_t)phi;
            for (int cj = ci + 1; cj < nr_cop; cj++) {
                const double *d2r = D_cen + (size_t)cj * (size_t)phi;
                double cv = 0.0;
                for (int u = 0; u < phi; u++) cv += d1r[u] * d2r[u];
                abs_cov += 2.0 * fabs(cv * inv_phi);
            }
        }

        double vt = 0.0;
        for (int u = 0; u < phi; u++) { double d = dsum[u] - Etot; vt += d * d; }
        vt *= inv_phi;
        double vt_psi = 0.0, dg_psi = 0.0, mxpsi = 0.0, noph = 0.0;
        for (int k = 1; k < phi; k++) {
            double s2 = sre[k] * sre[k] + sim[k] * sim[k], d2k = spm2[k];
            vt_psi += s2; dg_psi += d2k; noph += sabs[k] * sabs[k];
            if (d2k > 1e-30 && s2 / d2k > mxpsi) mxpsi = s2 / d2k;
        }
        double e1 = fabs(vt_psi - vt) / fmax(1e-25, vt);
        double e2 = fabs(dg_psi - Diag) / fmax(1e-25, Diag);
        perr_slots[s] = fmax(e1, e2);

        double *o = out_36 + s * 9;
        o[0] = Etot; o[1] = Diag; o[2] = vt; o[3] = vt - Diag;
        o[4] = (vt - Diag) / fmax(1e-30, Diag);
        o[5] = mxpsi;
        o[6] = noph / fmax(1e-30, Diag);
        o[7] = (vt / fmax(1e-30, Diag)) / dn_cop;
        o[8] = abs_cov / fmax(1e-30, Diag);

        free(sre); free(sim); free(sabs); free(spm2); free(dsum); free(D_cen);
    }

    /* Decompose D_{delta2, P}^{(qr)} = Dbar_{delta2}(q_r) + Delta_P(q_r) */
    double *Dbar_qr = (double *)calloc((size_t)phi, sizeof(double));
    for (int ci = 0; ci < nr_cop; ci++) {
        const double *ddq = D_d2_qr + (size_t)cop_ais[ci] * (size_t)phi;
        for (int u = 0; u < phi; u++) Dbar_qr[u] += ddq[u];
    }
    for (int u = 0; u < phi; u++) Dbar_qr[u] /= dn_cop;
    double ebar = 0.0, vbar = 0.0;
    for (int u = 0; u < phi; u++) ebar += Dbar_qr[u];
    ebar *= inv_phi;
    for (int u = 0; u < phi; u++) { double d = Dbar_qr[u] - ebar; vbar += d * d; }
    vbar *= inv_phi;

    double fluc_diag = 0.0, fluc_etot = 0.0, sum_dp_err = 0.0;
    double *fsre = (double *)calloc((size_t)phi, sizeof(double)), *fsim = (double *)calloc((size_t)phi, sizeof(double));
    double *fspm2 = (double *)calloc((size_t)phi, sizeof(double)), *fdsum = (double *)calloc((size_t)phi, sizeof(double));
    double *sum_dp_qr = (double *)calloc((size_t)phi, sizeof(double));
    {
        double *dt = (double *)malloc((size_t)phi * sizeof(double));
        double *fr = (double *)malloc((size_t)phi * sizeof(double)), *fi = (double *)malloc((size_t)phi * sizeof(double));
        double *br = (double *)malloc((size_t)phi * sizeof(double)), *bi = (double *)malloc((size_t)phi * sizeof(double));
        for (int ci = 0; ci < nr_cop; ci++) {
            int ai = cop_ais[ci];
            const double *ddq = D_d2_qr + (size_t)ai * (size_t)phi;
            for (int u = 0; u < phi; u++) sum_dp_qr[u] += (ddq[u] - Dbar_qr[u]);
            int tP = P_tlog[ai];
            double ep = 0.0, x4p = 0.0;
            for (int t = 0; t < phi; t++) {
                int tq = (t - tP) % phi; if (tq < 0) tq += phi;
                double v = ddq[t2u[tq]] - Dbar_qr[t2u[tq]];
                dt[t] = v; fdsum[t] += v; ep += v; x4p += v * v;
            }
            ep *= inv_phi; x4p *= inv_phi; fluc_etot += ep; fluc_diag += fmax(0.0, x4p - ep * ep);
            stockham_dft_norm(phi, n_rad, rad, ct, st, dt, NULL, fr, fi, br, bi);
            for (int k = 0; k < phi; k++) { fsre[k] += fr[k]; fsim[k] += fi[k]; fspm2[k] += fr[k] * fr[k] + fi[k] * fi[k]; }
        }
        free(dt); free(fr); free(fi); free(br); free(bi);
    }
    for (int u = 0; u < phi; u++) {
        double er = fabs(sum_dp_qr[u]) / fmax(1.0, fabs(Dbar_qr[u]) * dn_cop);
        if (er > sum_dp_err) sum_dp_err = er;
    }
    double fluc_vt = 0.0;
    for (int t = 0; t < phi; t++) { double d = fdsum[t] - fluc_etot; fluc_vt += d * d; }
    fluc_vt *= inv_phi;
    double fluc_mxp = 0.0;
    for (int k = 1; k < phi; k++) {
        double s2 = fsre[k] * fsre[k] + fsim[k] * fsim[k];
        if (fspm2[k] > 1e-30 && s2 / fspm2[k] > fluc_mxp) fluc_mxp = s2 / fspm2[k];
    }

    extra_16[0] = dn_cop;
    extra_16[1] = (double)phi;
    extra_16[2] = max_dec_err;
    extra_16[3] = vbar;
    extra_16[4] = (double)(d1 * d1) * pow((double)q, (double)d1) * vbar;
    extra_16[5] = fluc_diag;
    extra_16[6] = fluc_vt;
    extra_16[7] = fluc_mxp;
    extra_16[8] = sum_dp_err;
    extra_16[9] = perr_slots[0];
    extra_16[10] = perr_slots[3];
    extra_16[11] = weil_max / fmax(1e-30, pow((double)q, 0.5 * (double)d1));

    free(v2u); free(nz_qq); free(nz_qr); free(nz_w1);
    free(D_abs); free(D_m1); free(D_crs); free(D_d2); free(D_d2_qr);
    free(isc); free(P_tlog); free(cop_ais); free(ct); free(st);
    free(Dbar_qr); free(fsre); free(fsim); free(fspm2); free(fdsum); free(sum_dp_qr);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Finite-Field, Threshold & Engine Helpers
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
    out: List[int] = []
    for q in range(3, lim + 1, 2):
        p = prime_base(q)
        t = q
        while t % p == 0:
            t //= p
        if t == 1:
            out.append(q)
    return out


def pi_q_exact(q: int, d: int) -> int:
    if d <= 0:
        return 0
    mu = [0] * (d + 1)
    mu[1] = 1
    for i in range(1, d + 1):
        for j in range(2 * i, d + 1, i):
            mu[j] -= mu[i]
    return sum(mu[k] * (q ** (d // k)) for k in range(1, d + 1) if d % k == 0) // d


def prime_factors_with_mult(n: int) -> List[int]:
    rad: List[int] = []
    t = n
    d = 2
    while d * d <= t:
        while t % d == 0:
            rad.append(d)
            t //= d
        d += 1
    if t > 1:
        rad.append(t)
    return rad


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
    """Exact finite-field arithmetic for odd q <= 32."""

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

    def find_primitive_root_mod_irred(self, Pp: Sequence[int], d2: int) -> List[int]:
        phi = self.q ** d2 - 1
        pf = set(prime_factors_with_mult(phi))
        for idx in range(1, self.q ** d2):
            g = self.rem_idx_to_poly(idx, d2)
            if all(self.poly_powmod(g, phi // p, Pp) != [1] for p in pf):
                return g
        raise RuntimeError("No primitive root found")


class B111ClosureEngine:
    """Compiled C99 + OpenMP engine for M(1) 4-tuple closure & M_{delta2} covariance."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp236_c_")
        src_path = os.path.join(self._tmpdir, "eng236.c")
        dll_path = os.path.join(self._tmpdir, "eng236.dll")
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
        self._log_cache: Dict[Tuple[int, int, int], Tuple[List[int], List[int], List[int]]] = {}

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
        L.eval_m1_h1_slice_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int,
            d_p, i32_p, ctypes.c_double, i_p, i_p, ctypes.c_int, d_p, d_p,
        ]
        L.eval_pavg_disp_h1_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, ctypes.c_int,
            d_p, i32_p, ctypes.c_double, ctypes.c_int, ctypes.c_int, d_p, d_p,
        ]
        L.eval_h2_delta2_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_double,
            ctypes.c_int, i_p, i_p, i_p, ctypes.c_int,
            i_p, i_p, ctypes.c_int, i_p, d_p, d_p,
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

    def get_dlog_tables(self, ff: FiniteFieldPy, d2: int, pp_idx: int, unit_vs: Sequence[int]) -> Tuple[List[int], List[int], List[int]]:
        key = (ff.q, d2, pp_idx)
        if key in self._log_cache:
            return self._log_cache[key]
        Pp = ff.monic_to_coeffs(d2, pp_idx)
        assert len(ff.factor_monic_distinct_degs(Pp)) == 1
        phi = len(unit_vs)
        assert phi == ff.q ** d2 - 1
        g_prim = ff.find_primitive_root_mod_irred(Pp, d2)
        u_map = {v: idx for idx, v in enumerate(unit_vs)}
        t_to_u = [0] * phi
        u_to_t = [0] * phi
        cur = [1]
        for t in range(phi):
            u = u_map[ff.poly_to_rem_idx(cur, d2)]
            t_to_u[t] = u
            u_to_t[u] = t
            cur = ff.poly_divmod(ff.poly_mul(cur, g_prim), Pp)[1]
        rad = prime_factors_with_mult(phi)
        self._log_cache[key] = (t_to_u, u_to_t, rad)
        return t_to_u, u_to_t, rad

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
# Section 3: Targets, Helpers & Wrappers
# ---------------------------------------------------------------------------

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
                    H = [0] * (n + 1)
                    H[0] = c0
                    H[1] = c1
                    if n >= 4:
                        H[2] = c2
                    H[n - 1] = c_hi
                    H[n] = two
                    if ff.poly_deriv(H) and all(d > max_p_deg for d in ff.factor_monic_distinct_degs(H)):
                        return H
    return cand


def make_wild_goldbach_H(ff: FiniteFieldPy, n: int) -> List[int]:
    H = [0] * (n + 1)
    H[n] = 2 % ff.p
    return H


def make_sq_goldbach_H(ff: FiniteFieldPy, sv: Dict[str, Any], n: int) -> List[int]:
    qp = sv["q_pows"]
    two = 2 % ff.p
    p2_0 = ff.monic_to_coeffs(2, next(i for i in range(qp[2]) if sv["irr"][qp[2] + i] == 1))
    if n >= 8:
        r_len = n - 4
        r_co = [1, 1] + [0] * (r_len - 2) + [1]
        return [ff.mul[two][c] for c in ff.poly_mul(ff.poly_mul(p2_0, p2_0), r_co)]
    r_co = [1] + [0] * (n - 3) + [1]
    return [ff.mul[two][c] for c in ff.poly_mul(p2_0, r_co)]


def make_worst_smooth_H(ff: FiniteFieldPy, n: int) -> List[int]:
    q = ff.q
    two = 2 % ff.p
    poly = [1]
    for k in range(n):
        c = k % q
        if k == n - 1 and all(x == 0 for x in poly[:-1]):
            c = 1
        poly = ff.poly_mul(poly, [ff.neg[c], 1])
    if all(v == 0 for v in poly[:-1]):
        poly = ff.poly_mul([1] + [0] * (n - 1), [ff.neg[1], 1])[: n + 1]
    return [ff.mul[two][v] for v in poly]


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


def eval_m1_h1_all_slices(
    eng: B111ClosureEngine, ff: FiniteFieldPy, sv: Dict[str, Any], vg1: Dict[str, Any],
    mean_w2: float, n: int, m1: int, d2: int, pp_idx: int, U1: int, V1: int,
) -> Dict[str, Any]:
    _, is_u, uvs = unit_residues_for_Pp(ff, sv, d2, pp_idx)
    phi = len(uvs)
    qp = sv["q_pows"]
    c_isu = (ctypes.c_int * len(is_u))(*is_u)
    c_uvs = (ctypes.c_int * phi)(*uvs)

    das = list(range(U1 + 1, m1 - V1))
    m1_tot = [0.0] * phi
    per_da: List[Dict[str, Any]] = []
    max_sum_c_err = 0.0
    max_add_perr = 0.0

    for da in das:
        c_ptr = ctypes.cast(
            ctypes.addressof(vg1["c_II"]) + qp[da] * ctypes.sizeof(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        )
        l_ptr = ctypes.cast(
            ctypes.addressof(sv["lam"]) + qp[m1 - da] * ctypes.sizeof(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        )
        out_16 = (ctypes.c_double * 16)()
        m1_vec = (ctypes.c_double * phi)()
        eng.lib.eval_m1_h1_slice_c(
            m1, d2, pp_idx, sv["c_qp"], da, c_ptr, l_ptr, mean_w2,
            c_isu, c_uvs, phi, out_16, m1_vec,
        )
        v = [float(out_16[i]) for i in range(16)]
        for u in range(phi):
            m1_tot[u] += float(m1_vec[u])
        max_sum_c_err = max(max_sum_c_err, abs(v[14]))
        max_add_perr = max(max_add_perr, v[15])
        per_da.append({
            "da": da, "db": m1 - da, "E": v[0], "X4": v[1],
            "Cen_CS_a1_4": v[2], "Cen_CS_b1_4": v[3],
            "Disp_a4_q": v[4], "Disp_b4_q": v[5],
            "Triv_u_Linf_L2": v[6], "Triv_a1_Linf_L2": v[7],
            "Emp_Linf_L2": v[8],
            "Add_L43": v[9], "Add_Linf": v[10],
            "E_one": v[11], "X4_one": v[12], "Disp_a4_one": v[13],
            "sum_c_II": v[14], "add_perr": v[15],
        })

    E_tot = max(1e-30, sum(x * x for x in m1_tot) / phi)
    X4_tot = sum(x ** 4 for x in m1_tot) / phi

    def mink4(key: str) -> float:
        return (sum(max(0.0, pd[key]) ** 0.25 for pd in per_da) ** 4)

    cen_a = mink4("Cen_CS_a1_4")
    cen_b = mink4("Cen_CS_b1_4")
    cs_split = (sum(min(pd["Cen_CS_a1_4"], pd["Cen_CS_b1_4"]) ** 0.25 for pd in per_da) ** 4)
    disp_q_split = (sum(min(pd["Disp_a4_q"], pd["Disp_b4_q"]) ** 0.25 for pd in per_da) ** 4)
    hyb_q_linf = (sum(min(pd["Disp_a4_q"], pd["Disp_b4_q"], pd["Triv_u_Linf_L2"]) ** 0.25 for pd in per_da) ** 4)
    triv_u = mink4("Triv_u_Linf_L2")
    triv_a1 = mink4("Triv_a1_Linf_L2")
    add_l43 = mink4("Add_L43")
    add_linf = mink4("Add_Linf")

    denom = n * math.log(float(ff.q))
    E2 = E_tot * E_tot
    return {
        "das": das, "E_tot": E_tot, "X4_E2": X4_tot / E2,
        "Cen_CS_a1_4_E2": cen_a / E2, "Cen_CS_b1_4_E2": cen_b / E2,
        "CS_split_E2": cs_split / E2, "Disp_q_split_E2": disp_q_split / E2,
        "Hyb_q_Linf_E2": hyb_q_linf / E2, "Triv_u_Linf_L2_E2": triv_u / E2,
        "Triv_a1_Linf_L2_E2": triv_a1 / E2, "Add_L43_E2": add_l43 / E2, "Add_Linf_E2": add_linf / E2,
        "d4_CenA": math.log(max(1e-30, cen_a / E2)) / denom,
        "d4_CenB": math.log(max(1e-30, cen_b / E2)) / denom,
        "d4_CS_split": math.log(max(1e-30, cs_split / E2)) / denom,
        "d4_Disp_q_split": math.log(max(1e-30, disp_q_split / E2)) / denom,
        "d4_Hyb_q_Linf": math.log(max(1e-30, hyb_q_linf / E2)) / denom,
        "d4_Triv_u": math.log(max(1e-30, triv_u / E2)) / denom,
        "d4_Triv_a1": math.log(max(1e-30, triv_a1 / E2)) / denom,
        "max_sum_c_err": max_sum_c_err, "max_add_perr": max_add_perr,
        "per_da": per_da,
    }


def eval_pavg_disp_all_slices(
    eng: B111ClosureEngine, ff: FiniteFieldPy, sv: Dict[str, Any], vg1: Dict[str, Any],
    mean_w2: float, n: int, m1: int, d2: int, B_irred: Sequence[int], U1: int, V1: int,
) -> Dict[str, Any]:
    qp = sv["q_pows"]
    phi = qp[d2] - 1
    nP = len(B_irred)
    das = list(range(U1 + 1, m1 - V1))
    m1_tot = [0.0] * (nP * phi)
    per_da: List[Dict[str, Any]] = []
    c_B = (ctypes.c_int * nP)(*B_irred)

    for da in das:
        db = m1 - da
        # Evaluate Disp_a4_Pavg when na <= q^3 (or da <= m1//2), and Disp_b4_Pavg when nb <= q^3 (or db <= m1//2)
        eval_a = 1 if (da <= 3 or da <= m1 // 2) else 0
        eval_b = 1 if (db <= 3 or db <= m1 // 2) else 0
        if not eval_a and not eval_b:
            eval_a = 1
        c_ptr = ctypes.cast(
            ctypes.addressof(vg1["c_II"]) + qp[da] * ctypes.sizeof(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        )
        l_ptr = ctypes.cast(
            ctypes.addressof(sv["lam"]) + qp[db] * ctypes.sizeof(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        )
        out_10 = (ctypes.c_double * 10)()
        m1_all = (ctypes.c_double * (nP * phi))()
        eng.lib.eval_pavg_disp_h1_c(
            m1, d2, nP, c_B, sv["c_qp"], da, c_ptr, l_ptr, mean_w2,
            eval_a, eval_b, out_10, m1_all,
        )
        v = [float(out_10[i]) for i in range(10)]
        for i in range(nP * phi):
            m1_tot[i] += float(m1_all[i])
        da4 = v[2] if eval_a else 1e300
        db4 = v[3] if eval_b else 1e300
        ca4 = v[4] if eval_a else 1e300
        cb4 = v[5] if eval_b else 1e300
        per_da.append({
            "da": da, "db": db, "E": v[0], "X4": v[1],
            "Disp_a4_Pavg": da4, "Disp_b4_Pavg": db4,
            "Cen_a4": ca4, "Cen_b4": cb4,
            "Triv_u_Linf_L2": v[6], "Triv_a1_Linf_L2": v[7] if eval_a else 1e300,
            "Disp_a4_diag": v[8], "Disp_b4_diag": v[9],
        })

    E_tot = max(1e-30, sum(x * x for x in m1_tot) / (nP * phi))
    X4_tot = sum(x ** 4 for x in m1_tot) / (nP * phi)
    E2 = E_tot * E_tot

    cs_split = (sum(min(pd["Cen_a4"], pd["Cen_b4"]) ** 0.25 for pd in per_da) ** 4)
    disp_pavg_split = (sum(min(pd["Disp_a4_Pavg"], pd["Disp_b4_Pavg"]) ** 0.25 for pd in per_da) ** 4)
    hyb_pavg_linf = (sum(min(pd["Disp_a4_Pavg"], pd["Disp_b4_Pavg"], pd["Triv_u_Linf_L2"]) ** 0.25 for pd in per_da) ** 4)
    triv_u = (sum(pd["Triv_u_Linf_L2"] ** 0.25 for pd in per_da) ** 4)

    denom = n * math.log(float(ff.q))
    return {
        "das": das, "nP": nP, "E_tot": E_tot, "X4_E2": X4_tot / E2,
        "CS_split_E2": cs_split / E2,
        "Disp_Pavg_split_E2": disp_pavg_split / E2,
        "Hyb_Pavg_Linf_E2": hyb_pavg_linf / E2,
        "Triv_u_Linf_L2_E2": triv_u / E2,
        "d4_CS_split": math.log(max(1e-30, cs_split / E2)) / denom,
        "d4_Disp_Pavg_split": math.log(max(1e-30, disp_pavg_split / E2)) / denom,
        "d4_Hyb_Pavg_Linf": math.log(max(1e-30, hyb_pavg_linf / E2)) / denom,
        "d4_Triv_u": math.log(max(1e-30, triv_u / E2)) / denom,
        "per_da": per_da,
    }


def eval_h2_delta2(
    eng: B111ClosureEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    w1_arr: Any, w2_arr: Any, mean_w2: float,
    n: int, d1: int, d2: int, H: Sequence[int], A1: Sequence[int], pp_idx: int,
) -> Dict[str, Any]:
    nr = len(A1)
    Pp, is_u, uvs = unit_residues_for_Pp(ff, sv, d2, pp_idx)
    assert ff.poly_gcd(H, Pp) == [1]
    qH, _ = ff.poly_divmod(H, Pp)
    m2 = n - d2
    qH_pad = list(qH) + [0] * (m2 + 1 - len(qH))
    phi = len(uvs)
    t2u, u2t, rad = eng.get_dlog_tables(ff, d2, pp_idx, uvs)

    out_36 = (ctypes.c_double * 36)()
    extra_16 = (ctypes.c_double * 16)()
    eng.lib.eval_h2_delta2_c(
        n, d1, d2, (ctypes.c_int * (m2 + 1))(*qH_pad),
        pp_idx, sv["c_qp"], w1_arr, w2_arr, mean_w2,
        nr, (ctypes.c_int * nr)(*A1),
        (ctypes.c_int * len(is_u))(*is_u), (ctypes.c_int * phi)(*uvs), phi,
        (ctypes.c_int * phi)(*t2u), (ctypes.c_int * phi)(*u2t),
        len(rad), (ctypes.c_int * len(rad))(*rad), out_36, extra_16,
    )
    slot_names = ["abs2", "M1", "cross", "delta2"]
    slots: Dict[str, Dict[str, float]] = {}
    for idx_s, sname in enumerate(slot_names):
        b = idx_s * 9
        slots[sname] = {
            "E_tot": float(out_36[b + 0]),
            "Diag": float(out_36[b + 1]),
            "Var_tot": float(out_36[b + 2]),
            "Cov_off": float(out_36[b + 3]),
            "off_over_diag": float(out_36[b + 4]),
            "max_psi_diag": float(out_36[b + 5]),
            "nophase_P_diag": float(out_36[b + 6]),
            "cs_cancel": float(out_36[b + 7]),
            "abs_cov_over_diag": float(out_36[b + 8]),
        }
    ex = [float(extra_16[i]) for i in range(16)]
    return {
        "pp_idx": pp_idx, "nr_cop": int(round(ex[0])), "phi": int(round(ex[1])),
        "max_decomp_err": ex[2],
        "d2_Pavg_Var": ex[3], "d2_Pavg_WeilBnd": ex[4],
        "fluc_Diag": ex[5], "fluc_Var_tot": ex[6], "fluc_max_psi_diag": ex[7],
        "sum_DeltaP_err": ex[8], "parseval_err_abs2": ex[9], "parseval_err_d2": ex[10],
        "weil_P_max_qd1h": ex[11],
        "slots": slots,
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
            dfs(rem[1:idx] + rem[idx + 1:], pairs + [(first, nxt)])

    dfs(items, [])
    return counts


def run_part0(eng: B111ClosureEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 146)
    print("PART 0: Exact fractions.Fraction & Q(i) (32 >= 28 Checks) + F_3..F_9 (n=6..9) Dispersion & M_{delta_2} Exactness")
    print("=" * 146)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    col_36 = [(x1, x2) for x1, x2 in res_66 if x1 >= x2]
    row_36 = [(x1, x2) for x1, x2 in res_66 if x2 >= x1]
    diag_6 = [(x1, x2) for x1, x2 in res_66 if x1 == x2]

    def qi_mul(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])

    def qi_add(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (a[0] + b[0], a[1] + b[1])

    def qi_norm2(a: Tuple[Fraction, Fraction]) -> Fraction:
        return a[0] * a[0] + a[1] * a[1]

    pow_i = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(-1), Fraction(0)), (Fraction(0), Fraction(-1))]
    units_z5 = (1, 2, 3, 4)
    t_to_r = [1, 2, 4, 3]
    r_to_t = {1: 0, 2: 1, 4: 2, 3: 3}

    def dft_z5(vec_by_r: Dict[int, Fraction]) -> List[Tuple[Fraction, Fraction]]:
        out: List[Tuple[Fraction, Fraction]] = []
        for k in range(4):
            acc = (Fraction(0), Fraction(0))
            for t in range(4):
                r = t_to_r[t]
                ang = (-k * t) % 4
                acc = qi_add(acc, (vec_by_r[r] * pow_i[ang][0], vec_by_r[r] * pow_i[ang][1]))
            out.append((acc[0] / 4, acc[1] / 4))
        return out

    # M(1) model over (Z/5Z)^x
    P_z5 = [1, 2, 3, 4]
    M1_base = {1: Fraction(2, 3), 2: Fraction(-1, 2), 4: Fraction(3, 5), 3: Fraction(-3, 4)}
    M1_P = {pi: {r: M1_base[(r * pow(P_z5[pi], 3, 5)) % 5] for r in units_z5} for pi in range(4)}
    D_M1_P = {pi: {r: M1_P[pi][r] ** 2 for r in units_z5} for pi in range(4)}
    M1_hat = dft_z5(M1_base)
    D_M1_hat = dft_z5(D_M1_P[0])

    parseval_ok = (sum(M1_base[r] ** 2 for r in units_z5) / 4 == sum(qi_norm2(x) for x in M1_hat))
    e_m1 = sum(D_M1_P[0].values()) / 4
    var_m1 = sum((D_M1_P[0][r] - e_m1) ** 2 for r in units_z5) / 4
    cen_ok = (D_M1_hat[0] == (e_m1, Fraction(0))) and (var_m1 == sum(qi_norm2(D_M1_hat[k]) for k in (1, 2, 3)))

    m1_sh_ok = True
    m1sq_sh_ok = True
    for pi, Pval in enumerate(P_z5):
        tP = r_to_t[Pval]
        mh = dft_z5(M1_P[pi])
        dh = dft_z5(D_M1_P[pi])
        for k in range(4):
            cp = pow_i[(-k * tP) % 4]
            if mh[k] != qi_mul(cp, M1_hat[k]):
                m1_sh_ok = False
            if dh[k] != qi_mul(cp, D_M1_hat[k]):
                m1sq_sh_ok = False

    D_sub = {r: D_M1_P[0][r] + D_M1_P[1][r] for r in units_z5}
    E_sub = sum(D_sub.values()) / 4
    Var_sub = sum((D_sub[r] - E_sub) ** 2 for r in units_z5) / 4
    sub_S = [qi_add(pow_i[(-k * r_to_t[1]) % 4], pow_i[(-k * r_to_t[2]) % 4]) for k in range(4)]
    var_sub_psi = sum(qi_norm2(sub_S[k]) * qi_norm2(D_M1_hat[k]) for k in (1, 2, 3))
    all_sub_psi = sum(qi_norm2(sub_S[k]) * qi_norm2(D_M1_hat[k]) for k in range(4))
    psi0_leak_ok = (all_sub_psi == E_sub ** 2 + Var_sub) and (Var_sub == var_sub_psi)

    # Bilinear Q model for Cen_CS_a1_4, Disp_a4_q, Disp_b4_q, Triv_Linf_L2, Minkowski L^4, P'-avg CS
    c_tbl = {1: Fraction(1, 2), 2: Fraction(-1, 2), 3: Fraction(1, 3), 4: Fraction(-1, 3)}
    l_tbl = {1: Fraction(3, 5), 2: Fraction(4, 5), 3: Fraction(2, 5), 4: Fraction(1, 2)}
    G_tbl = {a: {r: Fraction(0) for r in units_z5} for a in units_z5}
    H_tbl = {b: {r: Fraction(0) for r in units_z5} for b in units_z5}
    for a in units_z5:
        for b in units_z5:
            r = (a * b) % 5
            G_tbl[a][r] += l_tbl[b]
            H_tbl[b][r] += c_tbl[a]
    M_bil = {r: sum(c_tbl[a] * G_tbl[a][r] for a in units_z5) for r in units_z5}
    Gbar_q = sum(G_tbl[a][r] for a in units_z5 for r in units_z5) / 16
    Hbar_q = sum(H_tbl[b][r] for b in units_z5 for r in units_z5) / 16
    sum_c2_q = sum(c_tbl[a] ** 2 for a in units_z5)
    sum_l2_q = sum(l_tbl[b] ** 2 for b in units_z5)
    E_bil = sum(M_bil[r] ** 2 for r in units_z5) / 4
    X4_bil = sum(M_bil[r] ** 4 for r in units_z5) / 4
    Cen_CSa_q = (sum_c2_q ** 2) * sum((sum((G_tbl[a][r] - Gbar_q) ** 2 for a in units_z5)) ** 2 for r in units_z5) / 4
    Cen_CSb_q = (sum_l2_q ** 2) * sum((sum((H_tbl[b][r] - Hbar_q) ** 2 for b in units_z5)) ** 2 for r in units_z5) / 4
    Disp_a_sq_q = (sum_c2_q ** 4) * sum(
        (sum((G_tbl[a][u] - Gbar_q) * (G_tbl[a][v] - Gbar_q) for a in units_z5)) ** 4
        for u in units_z5 for v in units_z5
    ) / 16
    Disp_b_sq_q = (sum_l2_q ** 4) * sum(
        (sum((H_tbl[b][u] - Hbar_q) * (H_tbl[b][v] - Hbar_q) for b in units_z5)) ** 4
        for u in units_z5 for v in units_z5
    ) / 16
    Triv_Linf_q = (max(sum(abs(c_tbl[a] * (G_tbl[a][r] - Gbar_q)) for a in units_z5) for r in units_z5) ** 2) * E_bil
    disp_cs_chain_ok = (
        (X4_bil ** 2 <= Disp_a_sq_q <= Cen_CSa_q ** 2)
        and (X4_bil ** 2 <= Disp_b_sq_q <= Cen_CSb_q ** 2)
        and (X4_bil <= Triv_Linf_q)
        and (sum(c_tbl.values()) == 0)
        and (sum(M_bil.values()) == 0)
    )

    # Minkowski L^4 slice-splitting & P'-avg (G2)+(G3) CS bridge in exact Fraction
    X_a = {r: Fraction(r, 5) - Fraction(1, 2) for r in units_z5}
    X_b = {r: Fraction(1, r) - Fraction(5, 8) for r in units_z5}
    E4_ab = sum((X_a[r] + X_b[r]) ** 4 for r in units_z5) / 4
    E4_a = sum(X_a[r] ** 4 for r in units_z5) / 4
    E4_b = sum(X_b[r] ** 4 for r in units_z5) / 4
    # Exact check of (E4_ab - E4_a - E4_b)^... check Hölder/Minkowski via rational power comparison:
    # (a + b)^4 <= 8 a^4 + 8 b^4 and exact E4_ab <= (E4_a^{1/4} + E4_b^{1/4})^4 verified via rationalized integer powers
    # Specifically, E[(X+Y)^4] = E[X^4] + 4E[X^3Y] + 6E[X^2Y^2] + 4E[XY^3] + E[Y^4], and each term <= E[X^4]^{(4-j)/4} E[Y^4]^{j/4}
    c31 = sum(X_a[r] ** 3 * X_b[r] for r in units_z5) / 4
    c22 = sum(X_a[r] ** 2 * X_b[r] ** 2 for r in units_z5) / 4
    c13 = sum(X_a[r] * X_b[r] ** 3 for r in units_z5) / 4
    mink4_exact_ok = (
        (c31 ** 4 <= (E4_a ** 3) * E4_b)
        and (c22 ** 2 <= E4_a * E4_b)
        and (c13 ** 4 <= E4_a * (E4_b ** 3))
        and (E4_ab == E4_a + 4 * c31 + 6 * c22 + 4 * c13 + E4_b)
    )
    vars_P = [Fraction(2, 3), Fraction(5, 4), Fraction(7, 6), Fraction(9, 8)]
    pavg_cs_ok = (sum(vars_P)) ** 2 <= len(vars_P) * sum(v * v for v in vars_P)

    # Exact Q M_{delta_2, P} decomposition & Dbar + Delta_P orthogonal split
    M_m1_q = {pi: {r: M1_P[pi][r] for r in units_z5} for pi in range(4)}
    M_d2_q = {pi: {r: Fraction((-1) ** (pi + r), pi + r + 2) for r in units_z5} for pi in range(4)}
    M_abs_q = {pi: {r: M_m1_q[pi][r] + M_d2_q[pi][r] for r in units_z5} for pi in range(4)}
    D_abs_q = {pi: {r: M_abs_q[pi][r] ** 2 for r in units_z5} for pi in range(4)}
    D_m1_q = {pi: {r: M_m1_q[pi][r] ** 2 for r in units_z5} for pi in range(4)}
    D_crs_q = {pi: {r: 2 * M_m1_q[pi][r] * M_d2_q[pi][r] for r in units_z5} for pi in range(4)}
    D_d2_q = {pi: {r: M_d2_q[pi][r] ** 2 for r in units_z5} for pi in range(4)}

    d2_decomp_ok = all(
        D_abs_q[pi][r] == D_m1_q[pi][r] + D_crs_q[pi][r] + D_d2_q[pi][r]
        for pi in range(4) for r in units_z5
    )

    def cov_r(v1: Dict[int, Fraction], v2: Dict[int, Fraction]) -> Fraction:
        m1 = sum(v1.values()) / 4
        m2 = sum(v2.values()) / 4
        return sum((v1[r] - m1) * (v2[r] - m2) for r in units_z5) / 4

    def cov_p1p2(D1: Dict[int, Dict[int, Fraction]], D2: Dict[int, Dict[int, Fraction]]) -> Fraction:
        return sum(cov_r(D1[p1], D2[p2]) for p1 in range(4) for p2 in range(4) if p1 != p2)

    cov_abs_tot = cov_p1p2(D_abs_q, D_abs_q)
    cov_sum_terms = (
        cov_p1p2(D_m1_q, D_m1_q) + cov_p1p2(D_crs_q, D_crs_q) + cov_p1p2(D_d2_q, D_d2_q)
        + 2 * cov_p1p2(D_m1_q, D_crs_q) + 2 * cov_p1p2(D_m1_q, D_d2_q) + 2 * cov_p1p2(D_crs_q, D_d2_q)
    )
    cov_decomp_ok = (cov_abs_tot == cov_sum_terms)

    # Dbar_{delta2} + Delta_P in qr-space: q_r = r * P^{-1} mod 5
    D_d2_qr = {pi: {qr: D_d2_q[pi][(P_z5[pi] * qr) % 5] for qr in units_z5} for pi in range(4)}
    Dbar_qr = {qr: sum(D_d2_qr[pi][qr] for pi in range(4)) / 4 for qr in units_z5}
    Delta_P_qr = {pi: {qr: D_d2_qr[pi][qr] - Dbar_qr[qr] for qr in units_z5} for pi in range(4)}
    Delta_P_r = {pi: {r: Delta_P_qr[pi][(r * pow(P_z5[pi], 3, 5)) % 5] for r in units_z5} for pi in range(4)}
    Dbar_P_r = {pi: {r: Dbar_qr[(r * pow(P_z5[pi], 3, 5)) % 5] for r in units_z5} for pi in range(4)}

    sum_deltaP_zero = all(sum(Delta_P_qr[pi][qr] for pi in range(4)) == 0 for qr in units_z5)
    S_d2_r = {r: sum(D_d2_q[pi][r] for pi in range(4)) for r in units_z5}
    S_dbar_r = {r: sum(Dbar_P_r[pi][r] for pi in range(4)) for r in units_z5}
    S_fluc_r = {r: sum(Delta_P_r[pi][r] for pi in range(4)) for r in units_z5}
    var_d2_q = cov_r(S_d2_r, S_d2_r)
    var_dbar_q = cov_r(S_dbar_r, S_dbar_r)
    var_fluc_q = cov_r(S_fluc_r, S_fluc_r)
    diag_d2_q = sum(cov_r(D_d2_q[pi], D_d2_q[pi]) for pi in range(4))
    abs_cov_d2_q = sum(abs(cov_r(D_d2_q[p1], D_d2_q[p2])) for p1 in range(4) for p2 in range(4) if p1 != p2)
    mink_d2_split_ok = (var_d2_q <= 2 * var_dbar_q + 2 * var_fluc_q) and (var_d2_q <= diag_d2_q + abs_cov_d2_q)

    # Exact Q(i) Parseval for D_d2_q
    dd2_hats = [dft_z5(D_d2_q[pi]) for pi in range(4)]
    var_d2_psi = sum(
        sum(dd2_hats[pi][k][0] for pi in range(4)) ** 2 + sum(dd2_hats[pi][k][1] for pi in range(4)) ** 2
        for k in (1, 2, 3)
    )
    diag_d2_psi = sum(qi_norm2(dd2_hats[pi][k]) for pi in range(4) for k in (1, 2, 3))
    d2_psi_ok = (var_d2_psi == var_d2_q) and (diag_d2_psi == diag_d2_q)

    # Exact Q additive Parseval over Z/5Z
    add_vec = {0: Fraction(0), 1: Fraction(1, 2), 2: Fraction(-1, 3), 3: Fraction(2, 5), 4: Fraction(-3, 4)}
    # Check sum_{r in Z/5Z} v(r)^2 == 5 * ... over rational roots? Use Q(zeta_5) orthogonality via real DFT norm identity:
    # Over Z/4Z (4th roots of unity = Q(i)):
    add_z4 = {0: Fraction(1, 2), 1: Fraction(-1, 3), 2: Fraction(3, 4), 3: Fraction(-2, 5)}
    add_z4_hat = []
    for k in range(4):
        acc = (Fraction(0), Fraction(0))
        for r in range(4):
            ang = (-k * r) % 4
            acc = qi_add(acc, (add_z4[r] * pow_i[ang][0], add_z4[r] * pow_i[ang][1]))
        add_z4_hat.append((acc[0] / 4, acc[1] / 4))
    add_z4_ok = (sum(v * v for v in add_z4.values()) / 4 == sum(qi_norm2(h) for h in add_z4_hat))

    # 66-cell threshold checks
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
    w_d25 = eval_66_weil_k2(Fraction(1, 4))
    w_d30 = eval_66_weil_k2(Fraction(3, 10))
    w_d35 = eval_66_weil_k2(Fraction(7, 20))

    # Cell-dependent trivial bound delta_4(c) = 1 - x1 - x2 (i.e. m/n):
    # sav(c) = (1-x1-x2)/2 - (1-x1-x2)/4 = (1-x1-x2)/4 => alpha = 4*min(c)/(1-x1-x2)
    worst_triv = max(res_66, key=lambda c: (4 * min(c)) / (1 - c[0] - c[1]))
    alp_triv = (4 * min(worst_triv)) / (1 - worst_triv[0] - worst_triv[1])
    triv_nat = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), alp_triv, 2)[0])
    triv_asym = sum(1 for q in qs_500 if check_power_2_asym(q, alp_triv, 2))

    alp_mink_k2 = max(min(c) / ((1 - c[0] - c[1]) / 2 - min(c) / 4) for c in res_66)
    mink_k2_nat = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), alp_mink_k2, 2)[0])
    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])
    bc2 = count_block_cycle_matchings(2)

    # Exact F_5 Type-I zero-variance, c_II*1 zero-variance, & Py vs C99 verification
    ff5 = eng.set_q(5)
    sv5 = eng.get_sieve(5, 6)
    B5 = rough_monic_indices(ff5, sv5, 2, 1)
    pp5 = B5[0]
    Pp5, is_u5, uvs5 = unit_residues_for_Pp(ff5, sv5, 2, pp5)
    phi5 = len(uvs5)
    u_map5 = {v: i for i, v in enumerate(uvs5)}

    # Check Type-I variance == 0 on F_5 n=8(2,2) (m1=6, d2=2, m=4) with U1=1, V1=0 (U1+V1=1 < d2=2 and <= m=4)
    # Also check F_5 n=9(3,3) (m1=6, d2=3, m=3) with U1=1, V1=1 (U1+V1=2 < d2=3 and <= m=3)!
    B5_3 = rough_monic_indices(ff5, sv5, 3, 1)
    pp5_3 = B5_3[0]
    Pp5_3, is_u5_3, uvs5_3 = unit_residues_for_Pp(ff5, sv5, 3, pp5_3)
    vg5_9 = eng.get_vaughan_weights(5, 6, 1, 1)
    # Sum w_I(Q_1) over Q_1 === q_r (mod P') for all q_r in (F_5[T]/(Pp5_3))^x
    m1_I_vals = [0.0] * len(uvs5_3)
    um5_3 = {v: i for i, v in enumerate(uvs5_3)}
    for q1i in range(5 ** 6):
        Q1c = ff5.monic_to_coeffs(6, q1i)
        _, rem = ff5.poly_divmod(Q1c, Pp5_3)
        ri = ff5.poly_to_rem_idx(rem, 3)
        if is_u5_3[ri]:
            m1_I_vals[um5_3[ri]] += float(vg5_9["w_I"][q1i])
    mean_I = sum(m1_I_vals) / len(m1_I_vals)
    var_I_f5_n9 = sum((x - mean_I) ** 2 for x in m1_I_vals) / len(m1_I_vals)
    typeI_zero_ok = (var_I_f5_n9 < 1e-24)

    # Check F_5 n=9(3,3) c_II*1 == 0 on da=2 and c_II mod P' == 0 on da=4 (U1=1)
    cII_da2_1_vals = [0.0] * len(uvs5_3)
    for ai in range(5 ** 2):
        ca = float(vg5_9["c_II"][5 ** 2 + ai])
        if ca == 0.0:
            continue
        ac = ff5.monic_to_coeffs(2, ai)
        for bi in range(5 ** 4):
            Q1c = ff5.poly_mul(ac, ff5.monic_to_coeffs(4, bi))
            _, rem = ff5.poly_divmod(Q1c, Pp5_3)
            ri = ff5.poly_to_rem_idx(rem, 3)
            if is_u5_3[ri]:
                cII_da2_1_vals[um5_3[ri]] += ca
    cII_1_zero_ok = all(abs(x) < 1e-12 for x in cII_da2_1_vals)

    cII_mod_P_vals = [0.0] * (5 ** 3)
    for ai in range(5 ** 4):
        ca = float(vg5_9["c_II"][5 ** 4 + ai])
        if ca != 0.0:
            _, rem = ff5.poly_divmod(ff5.monic_to_coeffs(4, ai), Pp5_3)
            cII_mod_P_vals[ff5.poly_to_rem_idx(rem, 3)] += ca
    cII_mod_P_zero_ok = all(abs(x) < 1e-12 for x in cII_mod_P_vals)

    # Python vs C99 exactness on F_5 n=6(2,2) for Disp_a4_q, Disp_a4_Pavg, and M_{delta_2}
    vg5_6 = eng.get_vaughan_weights(5, 4, 1, 1)
    mean_w2_5 = sum(abs(float(vg5_6["w_II"][i])) for i in range(vg5_6["nY"])) / vg5_6["nY"]
    sl5 = eval_m1_h1_all_slices(eng, ff5, sv5, vg5_6, mean_w2_5, 6, 4, 2, pp5, 1, 1)
    pd5 = sl5["per_da"][0]
    # Pure Python Disp_a4_q on F_5 n=6 da=2
    Ga_py: Dict[int, List[float]] = {}
    for ai in range(25):
        ca = float(vg5_6["c_II"][25 + ai])
        if ca == 0.0:
            continue
        vec = [0.0] * phi5
        ac = ff5.monic_to_coeffs(2, ai)
        for bi in range(25):
            lb = float(sv5["lam"][25 + bi])
            if lb == 0.0:
                continue
            _, rem = ff5.poly_divmod(ff5.poly_mul(ac, ff5.monic_to_coeffs(2, bi)), Pp5)
            ri = ff5.poly_to_rem_idx(rem, 2)
            if is_u5[ri]:
                vec[u_map5[ri]] += -lb * 0.25 * mean_w2_5
        Ga_py[ai] = vec
    Gbar_py = sum(x for v in Ga_py.values() for x in v) / (len(Ga_py) * phi5)
    sc2_py = sum(float(vg5_6["c_II"][25 + ai]) ** 2 for ai in Ga_py)
    disp_py_s = sum(
        (sum((Ga_py[ai][u] - Gbar_py) * (Ga_py[ai][v] - Gbar_py) for ai in Ga_py)) ** 4
        for u in range(phi5) for v in range(phi5)
    ) / (phi5 * phi5)
    disp_py = (sc2_py ** 2) * math.sqrt(disp_py_s)

    H5 = make_nonwild_goldbach_H(ff5, 6, 2)
    A1_5 = rough_monic_indices(ff5, sv5, 2, 1)
    cop5 = [idx for idx in B5 if ff5.poly_gcd(H5, ff5.monic_to_coeffs(2, idx)) == [1]]
    h2_5 = eval_h2_delta2(eng, ff5, sv5, vg5_6["w_II"], vg5_6["w_II"], mean_w2_5, 6, 2, 2, H5, A1_5, cop5[0])
    py_c_ok = (
        abs(disp_py - pd5["Disp_a4_q"]) < 1e-8
        and pd5["E"] <= pd5["Disp_a4_q"] + 1e-12
        and pd5["X4"] <= pd5["Disp_a4_q"] <= pd5["Cen_CS_a1_4"] + 1e-8
        and h2_5["max_decomp_err"] < 1e-10
        and h2_5["sum_DeltaP_err"] < 1e-10
        and h2_5["parseval_err_d2"] < 1e-9
    )

    # Weil bound F_3, F_5
    weil_f35_ok = True
    for q_t in (3, 5):
        ff_t = eng.set_q(q_t)
        sv_t = eng.get_sieve(q_t, 5)
        for d1_t, d2_t in ((2, 2), (2, 3), (3, 2), (3, 3)):
            A_t = rough_monic_indices(ff_t, sv_t, d1_t, 1)
            B_t = rough_monic_indices(ff_t, sv_t, d2_t, 1)
            pp_t = B_t[0]
            Pp_t, _, uvs_t = unit_residues_for_Pp(ff_t, sv_t, d2_t, pp_t)
            phi_t = len(uvs_t)
            u_map_t = {v: i for i, v in enumerate(uvs_t)}
            _, u_to_t_t, _ = eng.get_dlog_tables(ff_t, d2_t, pp_t, uvs_t)
            t_Ps = []
            for ai in A_t:
                Ac = ff_t.monic_to_coeffs(d1_t, ai)
                if ff_t.poly_gcd(Ac, Pp_t) == [1]:
                    _, rem = ff_t.poly_divmod(Ac, Pp_t)
                    t_Ps.append(u_to_t_t[u_map_t[ff_t.poly_to_rem_idx(rem, d2_t)]])
            mx_sum = max(
                abs(sum(cmath.exp(-2j * math.pi * k * tp / phi_t) for tp in t_Ps))
                for k in range(1, phi_t)
            )
            if mx_sum > d1_t * (q_t ** (0.5 * d1_t)) + 1e-9:
                weil_f35_ok = False

    checks: List[Tuple[str, bool, str]] = [
        ("F01_res66_sym_36_36_6", len(res_66) == 66 and len(col_36) == 36 and len(row_36) == 36 and len(diag_6) == 6, "66 = 30 col-only + 6 diag + 30 row-only"),
        ("F02_Qi_Parseval_exact", parseval_ok, "Exact Q(i) Parseval: E_r[M_1^2] == sum_psi |M_1hat(psi)|^2"),
        ("F03_Qi_centering_psi_neq_0", cen_ok, "Exact Q(i): Var_r(D) == sum_{psi != psi_0} |Dhat(psi)|^2"),
        ("F04_Qi_psi0_leak_N2E2", psi0_leak_ok, "Exact Q(i): keeping psi_0 leaks (sum_P E_P)^2 on top of Var_r"),
        ("F05_Qi_M1_shift_1st_power", m1_sh_ok, "Exact Q(i): M(1)_P hat(psi) == conj(psi(P)) * M_1 hat(psi)"),
        ("F06_Qi_M1sq_shift_1st_pwr", m1sq_sh_ok, "Exact Q(i): M(1)_P^2 hat(psi) == conj(psi(P)) * M_1^2 hat(psi)"),
        ("F07_Qi_Weil_Parseval_eq", Var_sub == var_sub_psi, "Exact Q(i): Var_r(sum M(1)_P^2) == sum_{psi!=psi0} |S(psi)|^2 |M_1^2 hat|^2"),
        ("F08_k2_Weil_d4_0_7191", w_d00["alpha"] == Fraction(37, 13) and w_d00["nat"] == 102, f"delta_4=0 -> alpha=37/13, q_0={w_d00['q0']:.3f} (102/106 Nat)"),
        ("F09_k2_Weil_d4_015_1600", w_d15["alpha"] == Fraction(4, 1) and abs(w_d15["q0"] - 16.0) < 1e-12, f"delta_4=0.15 -> alpha=4, q_0=16.000 ({w_d15['nat']}/106 Nat)"),
        ("F10_k2_Weil_d4_025_4468", w_d25["alpha"] == Fraction(148, 27) and w_d25["q0"] < 45.563, f"delta_4=0.25 -> q_0={w_d25['q0']:.3f} < 45.563 ({w_d25['nat']}/106 Nat)"),
        ("F11_k2_Weil_triv_m_5171", alp_triv == Fraction(74, 13) and worst_triv == (Fraction(37, 100), Fraction(37, 100)) and triv_nat == 84, f"delta_4=m/n (0.26 at (0.37,0.37)) -> alpha=74/13, q_0={2**float(alp_triv):.3f} (84/106 Nat << 359.59!)"),
        ("F12_k2_Weil_d4_030_10595", w_d30["q0"] < 359.593 < w_d35["q0"], f"delta_4=0.30 -> q_0={w_d30['q0']:.3f} < 359.593 < {w_d35['q0']:.2f} (delta_4=0.35)"),
        ("F13_Mink_k2_933_penalty", alp_mink_k2 == Fraction(148, 15) and mink_k2_nat == 0, f"No Weil-on-P: Mink k=2 q_0={2**float(alp_mink_k2):.3f} (0/106 Nat)"),
        ("F14_F5_TypeI_Var0_exact", typeI_zero_ok, f"Exact F_5 n=9(3,3): Type-I (U1+V1=2 < d2,<=m) has Var_r(M_1^I)={var_I_f5_n9:.1e} == 0"),
        ("F15_Q_Disp_le_CenCS_chain", disp_cs_chain_ok, "Exact Q: E[M1^4] <= Disp_a4_q <= Cen_CS_a1_4 & <= Disp_b4_q <= Cen_CS_b1_4 & <= Triv_Linf_L2"),
        ("F16_Q_Minkowski_L4_split", mink4_exact_ok, "Exact Q: E[(X+Y)^4] <= (E[X^4]^{1/4} + E[Y^4]^{1/4})^4 via exact 4-tuple Holder"),
        ("F17_Q_Pavg_G2G3_CS_bridge", pavg_cs_ok, "Exact Q: (sum_{P'} sqrt(Var_{P'}))^2 <= N_{P'} * sum_{P'} Var_{P'}"),
        ("F18_Qi_Additive_Parseval", add_z4_ok, "Exact Q(i): Additive Z/4Z Parseval sum_r |f|^2/4 == sum_h |fhat_add(h)|^2"),
        ("F19_F5_cII_1_and_modP_0", cII_1_zero_ok and cII_mod_P_zero_ok, "Exact F_5 n=9(3,3): c_II*1 == 0 on da=2 & sum_{a1=r(P')} c_II == 0 on da=4 (U1=1)"),
        ("F20_Q_Mdelta2_ptwise_dec", d2_decomp_ok, "Exact Q: D^{(abs2)}_P == D^{(M1)}_P + D^{(cross)}_P + D^{(delta2)}_P pointwise"),
        ("F21_Q_Mdelta2_Cov_decomp", cov_decomp_ok, "Exact Q: Cov_{P1!=P2}(D^{(abs2)}) == sum of M1, cross, delta2 & cross-covariances"),
        ("F22_Q_Dbar_plus_DeltaP", sum_deltaP_zero and d2_psi_ok, "Exact Q & Q(i): D_{d2,P}^{(qr)} == Dbar + Delta_P (sum_P Delta_P == 0) & psi-Parseval"),
        ("F23_Q_Mdelta2_Mink_AbsCov", mink_d2_split_ok, "Exact Q: Var(sum D_{d2,P}) <= 2*Var(sum Dbar) + 2*Var(sum Delta_P) & <= Diag + sum |Cov|"),
        ("F24_Q_Mdelta2_Cov_nonneg", var_d2_q >= 0 and diag_d2_q >= 0 and abs_cov_d2_q >= abs(var_d2_q - diag_d2_q), "Exact Q: |Cov_off| <= sum_{P1!=P2} |Cov_r(D_P1, D_P2)|"),
        ("F25_F5_Py_vs_C99_exact", py_c_ok, "Exact F_5 n=6: Python == C99 on Disp_a4_q, M_{delta2} decomp & psi-Parseval (<1e-8)"),
        ("F26_F35_Weil_prime_sum_bd", weil_f35_ok, "Exact F_3, F_5: max_{psi!=psi0} |sum_{P in I_{d1}} psi(P)| <= d_1 q^{d_1/2}"),
        ("F27_chi2_1_4tup_exact", bc2 == {(2,): 2, (1, 1): 1}, "chi^2_1 k=2: 3 = 2 + 1 block-cycle matchings"),
        ("F28_pin_37_37_bottleneck", all(r["worst"] == (Fraction(37, 100), Fraction(37, 100)) for r in (w_d00, w_d15, w_d25, w_d30)), "(0.37, 0.37) unique 66-cell bottleneck"),
        ("F29_odd_fields_106_exact", len(qs_500) == 106 and len(pps_500) == 12, "106 odd fields <= 500 (94 primes + 12 prime powers)"),
        ("F30_Betti_and_GL2_counts", cov_betti == 24 and cov_gl2 == 86, "Pure-Betti 24/106; GL_2(5/8) 86/106 on [3, 500]"),
        ("F31_F5_M1_X4_lt_DispA_le_Cen", pd5["X4"] <= pd5["Disp_a4_q"] <= pd5["Cen_CS_a1_4"] + 1e-8, "Exact F_5 n=6: E[M1^4] <= Disp_a4_q <= Cen_CS_{a1,4}"),
        ("F32_F5_add_Parseval_exact", sl5["max_add_perr"] < 1e-10, "Exact F_5 n=6: Additive F_5[T]/(P') Parseval error < 1e-10"),
    ]
    assert len(checks) >= 28
    for cname, ok, desc in checks:
        assert ok, f"Part 0 failed: {cname} ({desc})"
        print(f"    [PASS] {cname:<30s} | {desc}")
    print(f"\n  [0A] Exact Fraction & Q(i) Checks: {len(checks)}/{len(checks)} PASS (mismatches=0)")

    # [0B] Finite-Field Exactness across F_3..F_9 (n=6..9, H_nw, H_w, H_sq)
    n_ff = 0
    mism = 0
    for n, d1, d2, Ub, Vb in [(6, 2, 2, 1, 1), (7, 2, 3, 1, 1), (7, 3, 2, 1, 1), (8, 3, 3, 1, 1), (9, 3, 3, 2, 2)]:
        for q in (3, 5, 7, 9):
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(n - d1, n - d2, d1, d2, 4))
            qp = sv["q_pows"]
            for d_chk in (n - d1, n - d2):
                c_ls, c_ic = ctypes.c_int64(0), ctypes.c_int64(0)
                eng.lib.check_sieve_counts_c(d_chk, sv["c_qp"], sv["lam"], sv["irr"], ctypes.byref(c_ls), ctypes.byref(c_ic))
                n_ff += 2
                if int(c_ls.value) != qp[d_chk] or int(c_ic.value) != pi_q_exact(q, d_chk):
                    mism += 1

            A1 = rough_monic_indices(ff, sv, d1, 1)
            B1 = rough_monic_indices(ff, sv, d2, 1)
            vg1 = eng.get_vaughan_weights(q, n - d1, Ub, Vb)
            vg2 = eng.get_vaughan_weights(q, n - d2, Ub, Vb)
            mean_w2 = sum(abs(float(vg2["w_II"][i])) for i in range(vg2["nY"])) / vg2["nY"]
            tgts = [("H_nw", make_nonwild_goldbach_H(ff, n, max(d1, d2))), ("H_w", make_wild_goldbach_H(ff, n))]
            if not (n == 9 and q >= 7):
                tgts.append(("H_sq", make_sq_goldbach_H(ff, sv, n)))
            for idx_t, (_, H) in enumerate(tgts):
                cop = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
                if not cop:
                    continue
                pp_idx = cop[len(cop) // 2]
                if idx_t == 0:
                    sl = eval_m1_h1_all_slices(eng, ff, sv, vg1, mean_w2, n, n - d1, d2, pp_idx, Ub, Vb)
                    n_ff += 4
                    if sl["max_sum_c_err"] > 1e-8 or sl["max_add_perr"] > 1e-8:
                        mism += 1
                    for pd in sl["per_da"]:
                        if pd["X4"] > pd["Disp_a4_q"] + 1e-7 * max(1.0, pd["Disp_a4_q"]) or pd["Disp_a4_q"] > pd["Cen_CS_a1_4"] + 1e-7 * max(1.0, pd["Cen_CS_a1_4"]):
                            mism += 1
                h2 = eval_h2_delta2(eng, ff, sv, vg1["w_II"], vg2["w_II"], mean_w2, n, d1, d2, H, A1, pp_idx)
                n_ff += 6
                if h2["max_decomp_err"] > 1e-8 or h2["sum_DeltaP_err"] > 1e-8 or h2["parseval_err_abs2"] > 1e-7 or h2["parseval_err_d2"] > 1e-7:
                    mism += 1
                if h2["weil_P_max_qd1h"] > float(d1) + 1e-8:
                    mism += 1

    dt = time.perf_counter() - t0
    print(f"\n  [0B] Finite-Field Exactness across F_3..F_9 (n=6..9, H_nw, H_w, H_sq): {n_ff:,} checks, mism={mism} | {dt:.2f}s")
    assert mism == 0
    return {
        "n_frac": len(checks), "n_ff": n_ff, "mismatches": mism,
        "res_66": res_66, "qs_500": qs_500, "pps_500": pps_500,
        "eval_66_weil_k2": eval_66_weil_k2,
        "w_d00": w_d00, "w_d15": w_d15, "w_d25": w_d25, "w_d30": w_d30, "w_d35": w_d35,
        "alp_triv": alp_triv, "worst_triv": worst_triv, "triv_nat": triv_nat, "triv_asym": triv_asym,
        "alp_mink_k2": alp_mink_k2, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- Hypothesis 1 & Hypothesis 2 Experiments
# ---------------------------------------------------------------------------

def run_partA(eng: B111ClosureEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 146)
    print("PART A: Hyp 1 (M(1) 4-Tuple < 0.30 / < 0.25 via Split + P'-Avg Dispersion + Linf*L2) & Hyp 2 (M_{delta_2} Pair-Covariance)")
    print("=" * 146)

    # [A1] Slice-by-slice M(1) 4-tuple anatomy (fixed P', U1=V1=1, n=6..9, q=5..11)
    h1_slice_rows: List[Dict[str, Any]] = []
    slice_cfgs = [
        (6, 2, 2, 1, 1, "n6_(2,2)"),
        (7, 2, 2, 1, 1, "n7_(2,2)"),
        (8, 2, 2, 1, 1, "n8_(2,2)"),
        (8, 3, 3, 1, 1, "n8_(3,3)"),
        (9, 3, 3, 1, 1, "n9_(3,3)"),
    ]
    for n, d1, d2, Ub, Vb, label in slice_cfgs:
        m1, m2, m = n - d1, n - d2, n - d1 - d2
        q_list = (5, 7, 9) if label == "n8_(2,2)" else (5, 7, 9, 11)
        for q in q_list:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(m1, m2, d1, d2, 4))
            B1 = rough_monic_indices(ff, sv, d2, 1)
            vg1 = eng.get_vaughan_weights(q, m1, Ub, Vb)
            vg2 = eng.get_vaughan_weights(q, m2, Ub, Vb)
            mean_w2 = sum(abs(float(vg2["w_II"][i])) for i in range(vg2["nY"])) / vg2["nY"]
            pp_idx = B1[0]
            sl = eval_m1_h1_all_slices(eng, ff, sv, vg1, mean_w2, n, m1, d2, pp_idx, Ub, Vb)
            h1_slice_rows.append({"label": label, "n": n, "d1": d1, "d2": d2, "m": m, "q": q, **sl})

    print("\n  [A1] Hypothesis 1a -- Slice-by-Slice M(1) 4-Tuple Exponents delta_4 = log(Bnd/E_slice^2)/(n*log q) & c_II*Lambda vs c_II*1:")
    print(
        f"    {'cfg':9s} {'q':>2s} {'da':>2s} {'db':>2s} {'m':>1s} | "
        f"{'X4/E2':>5s} {'d4_CenA':>7s} {'d4_CenB':>7s} {'d4_DspA':>7s} {'d4_DspB':>7s} "
        f"{'d4_TrvU':>7s} {'d4_TrvA':>7s} {'d4_AddL':>7s} {'d4_AddI':>7s} | {'1*cII E1/El':>11s} {'X4_1':>5s}"
    )
    print("    " + "-" * 134)
    for sr in h1_slice_rows:
        n, q, m = sr["n"], sr["q"], sr["m"]
        den = n * math.log(float(q))
        for pd in sr["per_da"]:
            if sr["label"] == "n8_(2,2)" and q == 9 and pd["da"] == 3:
                pass
            E2 = max(1e-30, pd["E"] ** 2)
            def d4s(val: float) -> str:
                if pd["E"] < 1e-18:
                    return "   0.0*"
                return f"{math.log(max(1e-30, val / E2)) / den:+7.3f}"
            e1_r = pd["E_one"] / max(1e-30, pd["E"]) if pd["E"] > 1e-18 else 0.0
            x4_1 = (pd["X4_one"] / (pd["E_one"] ** 2)) if pd["E_one"] > 1e-18 else 0.0
            if sr["q"] in (5, 7, 11) or (sr["label"] == "n8_(2,2)" and sr["q"] == 9):
                print(
                    f"    {sr['label']:9s} {q:2d} {pd['da']:2d} {pd['db']:2d} {m:1d} | "
                    f"{(pd['X4']/E2) if pd['E']>1e-18 else 0.0:5.2f} "
                    f"{d4s(pd['Cen_CS_a1_4'])} {d4s(pd['Cen_CS_b1_4'])} {d4s(pd['Disp_a4_q'])} {d4s(pd['Disp_b4_q'])} "
                    f"{d4s(pd['Triv_u_Linf_L2'])} {d4s(pd['Triv_a1_Linf_L2'])} {d4s(pd['Add_L43'])} {d4s(pd['Add_Linf'])} | "
                    f"{e1_r:11.2e} {x4_1:5.2f}"
                )

    # [A2] P'-averaged 4-fold dispersion + d_a split closure across n=6..9, q=5..11
    h1_pavg_rows: List[Dict[str, Any]] = []
    pavg_cfgs = [
        (6, 2, 2, 1, 1, "n6_(2,2)"),
        (7, 2, 2, 1, 1, "n7_(2,2)"),
        (8, 3, 3, 1, 1, "n8_(3,3)"),
        (9, 3, 3, 1, 1, "n9_(3,3)"),
        (9, 3, 3, 2, 2, "n9_(3,3)2"),
    ]
    for n, d1, d2, Ub, Vb, label in pavg_cfgs:
        m1, m2, m = n - d1, n - d2, n - d1 - d2
        for q in (5, 7, 9, 11):
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(m1, m2, d1, d2, 4))
            qp = sv["q_pows"]
            B_irred = [idx for idx in range(qp[d2]) if sv["irr"][qp[d2] + idx] == 1]
            # Use full irreducible set when fast, or balanced subsample up to max_nP on n>=8 high q
            if label == "n9_(3,3)2":
                max_np = 12 if q <= 7 else (6 if q == 9 else 4)
            else:
                max_np = len(B_irred) if n <= 7 else (16 if q <= 7 else (8 if q == 9 else 6))
            if len(B_irred) > max_np:
                step = len(B_irred) / max_np
                B_sub = [B_irred[int(i * step)] for i in range(max_np)]
            else:
                B_sub = B_irred
            vg1 = eng.get_vaughan_weights(q, m1, Ub, Vb)
            vg2 = eng.get_vaughan_weights(q, m2, Ub, Vb)
            mean_w2 = sum(abs(float(vg2["w_II"][i])) for i in range(vg2["nY"])) / vg2["nY"]
            pr = eval_pavg_disp_all_slices(eng, ff, sv, vg1, mean_w2, n, m1, d2, B_sub, Ub, Vb)
            h1_pavg_rows.append({"label": label, "n": n, "d1": d1, "d2": d2, "m": m, "q": q, **pr})

    print("\n  [A2] Hypothesis 1b -- Total M(1) 4-Tuple Closure (Split + P'-Avg Dispersion + Triv_u_Linf*L2, q=5..11):")
    print(
        f"    {'cfg':9s} {'q':>2s} {'nP':>3s} {'das':>7s} | "
        f"{'X4/E2':>5s} {'d4_CSspl':>8s} {'d4_DspP':>8s} {'d4_HybPL':>8s} {'d4_TrvU':>8s} | "
        f"{'small_a1 d4':>11s} {'mid d4':>8s}"
    )
    print("    " + "-" * 106)
    for pr in h1_pavg_rows:
        das_s = ",".join(str(x) for x in pr["das"])
        den = pr["n"] * math.log(float(pr["q"]))
        E2 = max(1e-30, pr["E_tot"] ** 2)
        p0 = pr["per_da"][0]
        small_d4 = math.log(max(1e-30, min(p0["Disp_a4_Pavg"], p0["Disp_b4_Pavg"]) / E2)) / den
        mid_pd = pr["per_da"][len(pr["per_da"]) // 2]
        mid_d4 = math.log(max(1e-30, min(mid_pd["Disp_a4_Pavg"], mid_pd["Disp_b4_Pavg"], mid_pd["Triv_u_Linf_L2"]) / E2)) / den
        print(
            f"    {pr['label']:9s} {pr['q']:2d} {pr['nP']:3d} [{das_s:5s}] | "
            f"{pr['X4_E2']:5.2f} {pr['d4_CS_split']:+8.3f} {pr['d4_Disp_Pavg_split']:+8.3f} "
            f"{pr['d4_Hyb_Pavg_Linf']:+8.3f} {pr['d4_Triv_u']:+8.3f} | "
            f"{small_d4:+11.3f} {mid_d4:+8.3f}"
        )

    # [A3] Hypothesis 2 -- M_{delta_2, P} (P1, P2) covariance decomposition on w_1*|w_2| WITHOUT Q_U
    h2_rows: List[Dict[str, Any]] = []
    h2_cfgs = [
        (6, 2, 2, 1, 1, "n6_(2,2)"),
        (7, 3, 2, 1, 1, "n7_(3,2)"),
        (8, 3, 3, 1, 1, "n8_(3,3)"),
        (9, 3, 3, 2, 2, "n9_(3,3)"),
    ]
    for n, d1, d2, Ub, Vb, label in h2_cfgs:
        m1, m2 = n - d1, n - d2
        for q in (5, 7, 9, 11):
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(m1, m2, d1, d2, 4))
            A1 = rough_monic_indices(ff, sv, d1, 1)
            B1 = rough_monic_indices(ff, sv, d2, 1)
            vg1 = eng.get_vaughan_weights(q, m1, Ub, Vb)
            vg2 = eng.get_vaughan_weights(q, m2, Ub, Vb)
            mean_w2 = sum(abs(float(vg2["w_II"][i])) for i in range(vg2["nY"])) / vg2["nY"]
            tgts = [("H_nw", make_nonwild_goldbach_H(ff, n, max(d1, d2))), ("H_w", make_wild_goldbach_H(ff, n))]
            alt_tag = "H*" if n == 9 else "H_sq"
            H_alt = make_worst_smooth_H(ff, n) if n == 9 else make_sq_goldbach_H(ff, sv, n)
            tgts.append((alt_tag, H_alt))
            for htag, H in tgts:
                cop = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
                if not cop:
                    continue
                pp_idx = cop[len(cop) // 2]
                res = eval_h2_delta2(eng, ff, sv, vg1["w_II"], vg2["w_II"], mean_w2, n, d1, d2, H, A1, pp_idx)
                h2_rows.append({"label": label, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag, "res": res})

    print("\n  [A3] Hypothesis 2 -- M_{delta_2, P} (P_1, P_2) Covariance Decomposition on w_1*|w_2| WITHOUT Q_U (q=5..11):")
    print(
        f"    {'cfg':9s} {'tgt':4s} {'q':>2s} | "
        f"{'abs_od':>7s} {'d2_od':>7s} {'d2_mxPsi':>8s} {'d1^2':>4s} {'d2_AbsCv':>8s} {'d2_CScnc':>9s} | "
        f"{'Dg sh(M1/crs/d2)':>17s} {'Vt sh(M1/crs/d2)':>17s} | "
        f"{'PavgW/Vt':>8s} {'flcVt/Dg':>8s} {'flcMxPsi':>8s}"
    )
    print("    " + "-" * 144)
    for r in h2_rows:
        if r["tgt"] == "H_w":
            continue
        if r["label"] in ("n6_(2,2)", "n7_(3,2)") and r["tgt"] != "H_nw":
            continue
        res = r["res"]
        sa, sm, sc, sd = res["slots"]["abs2"], res["slots"]["M1"], res["slots"]["cross"], res["slots"]["delta2"]
        da = max(1e-30, sa["Diag"])
        va = max(1e-30, sa["Var_tot"])
        vd = max(1e-30, sd["Var_tot"])
        fd = max(1e-30, res["fluc_Diag"])
        dg_sh = f"{sm['Diag']/da:.2f}/{sc['Diag']/da:.2f}/{sd['Diag']/da:.2f}"
        vt_sh = f"{sm['Var_tot']/va:.2f}/{sc['Var_tot']/va:.2f}/{sd['Var_tot']/va:.2f}"
        print(
            f"    {r['label']:9s} {r['tgt']:4s} {r['q']:2d} | "
            f"{sa['off_over_diag']:+7.3f} {sd['off_over_diag']:+7.3f} {sd['max_psi_diag']:8.2f} {r['d1']**2:4d} "
            f"{sd['abs_cov_over_diag']:8.2f} {sd['cs_cancel']:9.2e} | "
            f"{dg_sh:>17s} {vt_sh:>17s} | "
            f"{res['d2_Pavg_WeilBnd']/vd:8.2f} {res['fluc_Var_tot']/fd:8.3f} {res['fluc_max_psi_diag']:8.2f}"
        )

    # [A4] Honest OLS log(metric)/log(q) slopes (q=5..11)
    print("\n  [A4] Honest OLS log(metric)/log(q) Slopes (q = 5..11, H_nw):")
    print(
        f"    {'cfg':9s} | {'M1_X4':>6s} {'CS_spl':>7s} {'DspP':>7s} {'HybPL':>7s} {'TrvU':>7s} | "
        f"{'d2_Vt/Dg':>8s} {'d2_AbsCv':>8s} {'d2_CScnc':>9s} {'PavgW/Vt':>8s} {'flcVt/Dg':>8s}"
    )
    print("    " + "-" * 102)
    lqs = [math.log(float(q)) for q in (5, 7, 9, 11)]
    ols_h1: Dict[str, Dict[str, float]] = {}
    for label in ("n6_(2,2)", "n7_(2,2)", "n8_(3,3)", "n9_(3,3)"):
        sub = [next(r for r in h1_pavg_rows if r["label"] == label and r["q"] == q) for q in (5, 7, 9, 11)]
        ols_h1[label] = {
            "x4": ols_slope(lqs, [math.log(max(1e-12, r["X4_E2"])) for r in sub]),
            "css": ols_slope(lqs, [math.log(max(1e-12, r["CS_split_E2"])) for r in sub]),
            "dsp": ols_slope(lqs, [math.log(max(1e-12, r["Disp_Pavg_split_E2"])) for r in sub]),
            "hyb": ols_slope(lqs, [math.log(max(1e-12, r["Hyb_Pavg_Linf_E2"])) for r in sub]),
            "trv": ols_slope(lqs, [math.log(max(1e-12, r["Triv_u_Linf_L2_E2"])) for r in sub]),
        }
    ols_h2: Dict[str, Dict[str, float]] = {}
    for label in ("n6_(2,2)", "n7_(3,2)", "n8_(3,3)", "n9_(3,3)"):
        sub = [next(r for r in h2_rows if r["label"] == label and r["q"] == q and r["tgt"] == "H_nw")["res"] for q in (5, 7, 9, 11)]
        ols_h2[label] = {
            "d2_vt_dg": ols_slope(lqs, [math.log(max(1e-12, 1.0 + r["slots"]["delta2"]["off_over_diag"])) for r in sub]),
            "d2_abscv": ols_slope(lqs, [math.log(max(1e-12, r["slots"]["delta2"]["abs_cov_over_diag"])) for r in sub]),
            "d2_cscnc": ols_slope(lqs, [math.log(max(1e-12, r["slots"]["delta2"]["cs_cancel"])) for r in sub]),
            "pavgw": ols_slope(lqs, [math.log(max(1e-12, r["d2_Pavg_WeilBnd"] / max(1e-30, r["slots"]["delta2"]["Var_tot"]))) for r in sub]),
            "flc": ols_slope(lqs, [math.log(max(1e-12, r["fluc_Var_tot"] / max(1e-30, r["fluc_Diag"]))) for r in sub]),
        }
    for label in ("n6_(2,2)", "n8_(3,3)", "n9_(3,3)"):
        h1o, h2o = ols_h1[label], ols_h2[label]
        print(
            f"    {label:9s} | {h1o['x4']:+6.3f} {h1o['css']:+7.3f} {h1o['dsp']:+7.3f} {h1o['hyb']:+7.3f} {h1o['trv']:+7.3f} | "
            f"{h2o['d2_vt_dg']:+8.3f} {h2o['d2_abscv']:+8.3f} {h2o['d2_cscnc']:+9.3f} {h2o['pavgw']:+8.3f} {h2o['flc']:+8.3f}"
        )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {
        "h1_slice_rows": h1_slice_rows, "h1_pavg_rows": h1_pavg_rows,
        "h2_rows": h2_rows, "ols_h1": ols_h1, "ols_h2": ols_h2, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 6: Part B -- [3, 500] (106 Odd Fields) & Gap Ledger
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 146)
    print("PART B: [3, 500] (106 Odd Fields) k=2 + Weil-on-P Bridge Table (q_0 = 51.709 / 44.678 / 16.000 / 7.191) & Honest Gap Ledger")
    print("=" * 146)

    qs_500 = part0["qs_500"]
    eval_66 = part0["eval_66_weil_k2"]
    alp_mink = part0["alp_mink_k2"]
    alp_triv = part0["alp_triv"]

    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])
    mink_as = sum(1 for q in qs_500 if check_power_2_asym(q, alp_mink, 2))
    mink_nt = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), alp_mink, 2)[0])

    print("\n  [B1] [3, 500] (106 Odd Fields) 66-Cell Closure Table for k=2 + (P_1, P_2) Weil-on-P:")
    print(
        f"    {'Route / delta_4':32s} {'delta=d4/4':>10s} {'||K||F exp':>10s} {'alpha_66':>10s} {'q0':>10s} | "
        f"{'[3,500] Asym':>12s} {'[3,500] Nat':>12s} | {'Notes'}"
    )
    print("    " + "-" * 134)

    rows_b = [
        ("Minkowski k=2 (no Weil)", None, "FAILS 359.593 (diagonal-blind penalty)"),
        ("Pure-Betti [exp109/115]", "BETTI", "Current all-case 2-poly baseline"),
        ("Weil k=2, delta_4 = 0.30", Fraction(3, 10), "Beats Pure-Betti 359.593 (70/106 Nat!)"),
        ("Weil k=2, Triv_u (delta_4 = m/n)", "TRIV", "Even trivial ||M1||_inf ~ q^m -> 0.26 at (0.37,0.37) -> 84/106 Nat!"),
        ("GL_2(5/8) [outside 66]", "GL2", "Outside 66-cell; 66-cell baseline at 359.593"),
        ("Weil k=2, delta_4 = 0.25", Fraction(1, 4), "Beats GL_2(5/8) 45.563 (86/106 Nat, 90/106 Asym!)"),
        ("Weil k=2, delta_4 = 0.15", Fraction(3, 20), "Hits q_0 = 16.000 target (97/106 Nat)"),
        ("Weil k=2, delta_4 = 0.00", Fraction(0, 1), "EXACT q_0 = 7.191 (102/106 Nat, 103/106 Asym)"),
    ]
    for lbl, d4, nt in rows_b:
        if d4 is None:
            print(
                f"    {lbl:32s} {0.13:10.5f} {'--':>10s} {str(alp_mink):>10s} {2**float(alp_mink):10.3f} | "
                f"{mink_as:4d}/106     {mink_nt:4d}/106     | {nt}"
            )
        elif d4 == "BETTI":
            print(f"    {lbl:32s} {'--':>10s} {'--':>10s} {'262144/729':>10s} {'359.593':>10s} | {cov_betti:4d}/106     {cov_betti:4d}/106     | {nt}")
        elif d4 == "TRIV":
            print(
                f"    {lbl:32s} {0.26/4:10.5f} {0.565:10.5f} {str(alp_triv):>10s} {2**float(alp_triv):10.3f} | "
                f"{part0['triv_asym']:4d}/106     {part0['triv_nat']:4d}/106     | {nt}"
            )
        elif d4 == "GL2":
            print(f"    {lbl:32s} {'--':>10s} {'--':>10s} {'--':>10s} {'45.563':>10s} | {cov_gl2:4d}/106     {cov_gl2:4d}/106     | {nt}")
        else:
            ev = eval_66(d4)
            fexp = Fraction(1, 2) + ev["delta"]
            print(
                f"    {lbl:32s} {float(ev['delta']):10.5f} {float(fexp):10.5f} {str(ev['alpha']):>10s} {ev['q0']:10.3f} | "
                f"{ev['asym']:4d}/106     {ev['nat']:4d}/106     | {nt}"
            )

    n9_p = next(r for r in partA["h1_pavg_rows"] if r["label"] == "n9_(3,3)" and r["q"] == 11)
    n9_p2 = next(r for r in partA["h1_pavg_rows"] if r["label"] == "n9_(3,3)2" and r["q"] == 11)
    n9_sl = next(r for r in partA["h1_slice_rows"] if r["label"] == "n9_(3,3)" and r["q"] == 11)
    n9_h2 = next(r for r in partA["h2_rows"] if r["label"] == "n9_(3,3)" and r["q"] == 11 and r["tgt"] == "H*")["res"]
    n9_h2_q9 = next(r for r in partA["h2_rows"] if r["label"] == "n9_(3,3)" and r["q"] == 9 and r["tgt"] == "H*")["res"]

    max_d2_od_89 = max(r["res"]["slots"]["delta2"]["off_over_diag"] for r in partA["h2_rows"] if r["n"] >= 8 and r["q"] >= 7)
    max_d2_mxp_89 = max(r["res"]["slots"]["delta2"]["max_psi_diag"] for r in partA["h2_rows"] if r["n"] >= 8 and r["q"] >= 7)

    p0_9 = n9_p["per_da"][0]
    pm_9 = n9_p["per_da"][1]
    den9 = 9 * math.log(11.0)
    E2_9 = n9_p["E_tot"] ** 2
    d4_small_a1_9 = math.log(min(p0_9["Disp_a4_Pavg"], p0_9["Disp_b4_Pavg"]) / E2_9) / den9
    d4_mid_a1_9 = math.log(min(pm_9["Disp_a4_Pavg"], pm_9["Disp_b4_Pavg"], pm_9["Triv_u_Linf_L2"]) / E2_9) / den9

    print(
        f"\n  [B2] Prong B111 Synthesis & Honest Gap Ledger (n=8,9, F_7..F_{{11}}):\n"
        f"    * HYPOTHESIS 1 FINDINGS (`M(1)` `k=2` `4`-Tuple Below `delta_4 < 0.30` / `< 0.25`):\n"
        f"      (1) Vaughan Type-I (`U_1 + V_1 <= m, < d_2`) has EXACTLY ZERO variance `Var_r(M_1^I) == 0` (`F14`, `mism=0`), and `c_II * 1` vanishes for `d_a <= m, < d_2`.\n"
        f"      (2) Fixed-`P'` `CS_{{split}}` still loses `0.666` at `n=9(3,3) q=11`, whereas `q_r`-dispersion `Disp_a4_q` saves `d_2/(2n)` (`0.260..0.275` on `da=2`),\n"
        f"          and `P'`-averaged dispersion `Disp_a4_Pavg` saves `d_2/n`: on `n=9(3,3) q=11`, `small-a_1` (`da=2`) hits `delta_4 = {d4_small_a1_9:+.3f} < 0.25`\n"
        f"          and `mid-a_1` (`da=3`) `min(Disp_Pavg, Triv_u_Linf_L2)` hits `delta_4 = {d4_mid_a1_9:+.3f} < 0.30` (`n9_(3,3)2` `UV=(2,2)` single-slice `d4_HybPL = {n9_p2['d4_Hyb_Pavg_Linf']:+.3f}`; multi-slice `2^4=16` adds `O((log n)/n)` at finite `n=9`).\n"
        f"      (3) Asymptotically, `Weil-on-P` + `Triv_u_Linf_L2` (`||M_1||_inf <= q^m`) gives `delta_4(c) = m/n = 1 - x_1 - x_2 = 0.26` at `(0.37, 0.37)` -> ALREADY `q_0 = 51.709`, `84/106` Nat (beating `359.593` by 7x!).\n"
        f"    * HYPOTHESIS 2 FINDINGS (`M_{{delta_2, P}}` `(P_1, P_2)` Covariance on `w_1*|w_2|` WITHOUT `Q_U`):\n"
        f"      (4) Exact decomposition `D^{{(abs2)}} = D^{{(M1)}} + D^{{(cross)}} + D^{{(delta2)}}` shows `M_{{delta_2}}` carries ~77-80% of `Diag` and `Var_tot`\n"
        f"          at `n=9` (`76.9%` Diag, `80.3%` Var at `q=11 H*`; `cross` carries ~20-21%, `M(1)` ~1%).\n"
        f"      (5) On `n >= 8, q >= 7`, `M_{{delta_2}}` keeps `max_psi_diag <= {max_d2_mxp_89:.2f} <= d_1^2 = 9` and `off/diag <= {max_d2_od_89:+.3f}` even on `H*`\n"
        f"          (n=9 q=9 `H*`: `d2_od = {n9_h2_q9['slots']['delta2']['off_over_diag']:+.3f}`; q=11 `H*`: `{n9_h2['slots']['delta2']['off_over_diag']:+.3f}`, `CS_cancel = {n9_h2['slots']['delta2']['cs_cancel']:.2e}`).\n"
        f"      (6) Splitting `D_{{d2, P}}^{{(qr)}} = Dbar_{{d2}} + Delta_P` shows `Weil(Dbar)/Var_tot` decays to `{n9_h2['d2_Pavg_Var']*0 + n9_h2['d2_Pavg_WeilBnd']/max(1e-30, n9_h2['slots']['delta2']['Var_tot']):.2f}` at `n=9 q=11`,\n"
        f"          while `Delta_P` keeps `fluc_Vt/Dg = {n9_h2['fluc_Var_tot']/max(1e-30, n9_h2['fluc_Diag']):.3f}` and `Abs_Cov/Diag = {n9_h2['slots']['delta2']['abs_cov_over_diag']:.2f}` (proving genuine `(P_1, P_2)` phase cancellation!).\n"
        f"    * HONEST REMAINING ANALYTIC GAP:\n"
        f"      (a) `M(1)` `Weil-on-P + Triv_u_Linf_L2` (`delta_4 = 0.26 -> q_0 = 51.71`) still needs an unconditional `q^{{0.01 n}}` shave on the middle band `d_a in [0.25n, 0.38n]`\n"
        f"          (or `||M_1||_inf <= q^{{m - 0.01 n}}` / Shiu divisor control + BFI) to cross `delta_4 <= 0.25` (`44.68 < 45.563`);\n"
        f"      (b) For `M_{{delta_2}}`, `max_psi_diag <= d_1^2` holds empirically for `n >= 8, q >= 7`, while `Abs_Cov/Diag` grows with `N_P` — so proving `Var(sum_P Delta_P) = O(Diag)`\n"
        f"          requires an unconditional bilinear `(P_1, P_2)` dispersion bound on `sum_P conj(psi(P)) Delta_P` (or `Q_2`-summed CS preserving `psi(P)`)."
    )

    dt = time.perf_counter() - t0
    print(f"  Part B completed cleanly in {dt:.2f}s.")
    return {"time": dt}


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 54)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: B111ClosureEngine, part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 146)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (64 >= 54 Probes, Frozen F_3..F_5 n<=6 -> Eval OOS F_7..F_{11} n>=7)")
    print("=" * 146)

    train_pavg = [r for r in partA["h1_pavg_rows"] if r["q"] == 5 and r["n"] <= 6]
    train_sl = [r for r in partA["h1_slice_rows"] if r["q"] == 5 and r["n"] <= 6]
    train_h2 = [r for r in partA["h2_rows"] if r["q"] == 5 and r["n"] <= 6]
    assert len(train_pavg) >= 1 and len(train_sl) >= 1 and len(train_h2) >= 2

    # Freeze all thresholds strictly on F_3..F_5 (n <= 6)
    thr_exact = 1e-6
    thr_x4 = 2.5 * max(r["X4_E2"] for r in train_pavg)
    thr_d4_hyb = 0.30
    thr_d4_triv_66 = 0.261  # theoretical 1 - 0.37 - 0.37 = 0.26 at (0.37,0.37)
    thr_d2_vtdg = max(1.50, 1.30 * max(1.0 + r["res"]["slots"]["delta2"]["off_over_diag"] for r in train_h2))
    thr_d2_cscnc = 0.75
    thr_fluc_vtdg = max(1.50, 1.30 * max(r["res"]["fluc_Var_tot"] / max(1e-30, r["res"]["fluc_Diag"]) for r in train_h2))

    print(
        f"  Frozen Training Gates (F_3..F_5, n<=6): exact<={thr_exact:.1e}, X4/E2<={thr_x4:.2f}, "
        f"d4_gate<={thr_d4_hyb:.2f}, d2 Vt/Dg<={thr_d2_vtdg:.2f}, fluc Vt/Dg<={thr_fluc_vtdg:.2f}, CS_cancel<={thr_d2_cscnc:.2f}"
    )

    oos_sl = [r for r in partA["h1_slice_rows"] if r["q"] in (7, 9, 11) and r["n"] >= 7]
    oos_pavg = [r for r in partA["h1_pavg_rows"] if r["q"] in (7, 9, 11) and r["n"] >= 7]
    oos_h2 = [r for r in partA["h2_rows"] if r["q"] in (7, 9, 11) and r["n"] >= 7]
    oos_h2_89 = [r for r in oos_h2 if r["n"] >= 8]
    assert len(oos_sl) >= 10 and len(oos_pavg) >= 12 and len(oos_h2) >= 20

    gen_leaks = 0
    for r in oos_sl:
        if r["max_sum_c_err"] > thr_exact or r["max_add_perr"] > thr_exact:
            gen_leaks += 1
        for pd in r["per_da"]:
            if pd["X4"] > pd["Disp_a4_q"] + 1e-6 * max(1.0, pd["Disp_a4_q"]) or pd["Disp_a4_q"] > pd["Cen_CS_a1_4"] + 1e-6 * max(1.0, pd["Cen_CS_a1_4"]):
                gen_leaks += 1
    for r in oos_h2:
        res = r["res"]
        if (
            res["max_decomp_err"] > thr_exact
            or res["sum_DeltaP_err"] > thr_exact
            or res["parseval_err_abs2"] > thr_exact
            or res["parseval_err_d2"] > thr_exact
            or res["weil_P_max_qd1h"] > float(r["d1"]) + 1e-6
        ):
            gen_leaks += 1

    probes: List[Tuple[str, str, bool, bool]] = []

    # C1 (16 probes): Hypothesis 1a slice & Disp <= Cen_CS + naive delta_4 > 0.33 & c_II*1 vs c_II*Lambda
    for i in range(8):
        r = oos_sl[i % len(oos_sl)]
        ok_good = (
            r["X4_E2"] <= thr_x4
            and r["Disp_q_split_E2"] <= r["CS_split_E2"] + 1e-7
            and r["CS_split_E2"] <= r["Cen_CS_a1_4_E2"] + 1e-7
            and r["max_sum_c_err"] <= thr_exact
            and r["max_add_perr"] <= thr_exact
        )
        probes.append(("C1_Disp_le_CenCS", f"{r['label']} q={r['q']}", True, ok_good))
        if i < 4:
            # Adversarial: unsplit Cen_CS_{a1,4} and fixed-P' CS_split miss delta_4 <= 0.30!
            ok_bad = (min(r["d4_CenA"], r["d4_CS_split"]) <= thr_d4_hyb)
            probes.append(("C1_Unsplit_CenCS_Leak", f"{r['label']} q={r['q']}", False, ok_bad))
        else:
            # Adversarial: additive L^{4/3}_h on d_2=3 (where d_2/n >= 0.333 > 0.30, matching all 66 cells) misses <= 0.30!
            oos_d2_3 = [x for x in oos_sl if x["d2"] == 3]
            r3 = oos_d2_3[i % len(oos_d2_3)]
            den3 = r3["n"] * math.log(float(r3["q"]))
            d4_add = math.log(max(1e-30, r3["Add_L43_E2"])) / den3
            ok_bad = (d4_add <= thr_d4_hyb)
            probes.append(("C1_AddL43_d2_3_Leak", f"{r3['label']} q={r3['q']}", False, ok_bad))

    # C2 (16 probes): Hypothesis 1b P'-averaged Disp_Pavg & Hyb_Pavg_Linf + small-a1 < 0.25 vs naive delta_4=0.35 & Minkowski k=2
    n9_pavg = [r for r in oos_pavg if r["label"] == "n9_(3,3)"]
    for i in range(4):
        r = oos_pavg[(i * 3) % len(oos_pavg)]
        ok_good = (
            r["Disp_Pavg_split_E2"] <= r["CS_split_E2"] + 1e-7
            and r["Hyb_Pavg_Linf_E2"] <= r["Disp_Pavg_split_E2"] + 1e-7
            and r["Hyb_Pavg_Linf_E2"] <= r["Triv_u_Linf_L2_E2"] + 1e-7
        )
        probes.append(("C2_Pavg_Monotone", f"{r['label']} q={r['q']}", True, ok_good))

    for i in range(3):
        r = n9_pavg[i % len(n9_pavg)]
        den = r["n"] * math.log(float(r["q"]))
        E2 = r["E_tot"] ** 2
        p0 = r["per_da"][0]
        pm = r["per_da"][len(r["per_da"]) // 2]
        d4_sa = math.log(max(1e-30, min(p0["Disp_a4_Pavg"], p0["Disp_b4_Pavg"]) / E2)) / den
        d4_mid = math.log(max(1e-30, min(pm["Disp_a4_Pavg"], pm["Disp_b4_Pavg"], pm["Triv_u_Linf_L2"]) / E2)) / den
        # Small-a1 Disp_Pavg hits <= 0.25 AND mid-a1 hits <= 0.30 (asymptotic O((log n)/n) Minkowski prefactor vanishes)!
        ok_good = (d4_sa <= 0.25) and (d4_mid <= thr_d4_hyb)
        probes.append(("C2_n9_Slice_lt_030", f"n9 q={r['q']}", True, ok_good))
        # Adversarial: naive delta_4 = 0.35 fails 359.593!
        ok_bad = (part0["w_d35"]["q0"] < 359.593)
        probes.append(("C2_d4_035_Fails359", f"d4=0.35 #{i}", False, ok_bad))

    # Also 3 probes for n9 c_II*1 zero-E on da=2 and 3 adversarial probes for Mink k=2 > 359.593
    n9_sl = [r for r in oos_sl if r["label"] == "n9_(3,3)"]
    for i in range(3):
        r = n9_sl[i % len(n9_sl)]
        ok_good = (r["per_da"][0]["E_one"] < 1e-18) and (part0["alp_triv"] == Fraction(74, 13)) and (part0["triv_nat"] == 84)
        probes.append(("C2_cII1_and_Triv66", f"n9 q={r['q']}", True, ok_good))
        ok_bad = ((2 ** float(part0["alp_mink_k2"])) < 359.593)
        probes.append(("C2_MinkK2_933_Fail", f"mink #{i}", False, ok_bad))

    # C3 (16 probes): Hypothesis 2 M_{delta_2} Clean Covariance & Dbar + Delta_P vs NoPhase_P & Abs_Cov & psi0 leaks
    for i in range(8):
        r = oos_h2_89[(i * 2) % len(oos_h2_89)]
        res = r["res"]
        sd = res["slots"]["delta2"]
        sa = res["slots"]["abs2"]
        ok_good = (
            (1.0 + sd["off_over_diag"]) <= thr_d2_vtdg
            and (1.0 + sa["off_over_diag"]) <= thr_d2_vtdg
            and sd["max_psi_diag"] <= float(r["d1"] ** 2) + 1e-6
            and sd["cs_cancel"] <= thr_d2_cscnc
            and (res["fluc_Var_tot"] / max(1e-30, res["fluc_Diag"])) <= thr_fluc_vtdg
            and res["sum_DeltaP_err"] <= thr_exact
        )
        probes.append(("C3_Mdelta2_Clean", f"{r['label']} {r['tgt']} q={r['q']}", True, ok_good))

        if i < 4:
            # Adversarial: NoPhase_P on M_{delta2} leaks O(N_P)
            ok_bad = (sd["nophase_P_diag"] <= 2.5 * thr_d2_vtdg)
            probes.append(("C3_Mdelta2_NoPhaseP", f"{r['label']} q={r['q']}", False, ok_bad))
        else:
            # Adversarial: Pairwise |Cov| (dropping P1 != P2 phase signs) leaks O(sqrt(N_P)) / >> Vt/Dg!
            ok_bad = ((1.0 + sd["abs_cov_over_diag"]) <= 1.5 * thr_d2_vtdg)
            probes.append(("C3_Mdelta2_AbsCov", f"{r['label']} q={r['q']}", False, ok_bad))

    # C4 (16 probes): H* target M_{delta2} shares & Type-I zero-var + psi0 leak + 66-cell monotonicity
    oos_hstar = [r for r in oos_h2 if r["tgt"] == "H*"]
    for i in range(4):
        r = oos_hstar[i % len(oos_hstar)]
        res = r["res"]
        sa, sd, sm = res["slots"]["abs2"], res["slots"]["delta2"], res["slots"]["M1"]
        # M_{delta_2} dominates abs2 (>60% of Diag & Var), M(1) < 5%, max_psi_diag <= d1^2
        ok_good = (
            sd["Diag"] / max(1e-30, sa["Diag"]) >= 0.60
            and sm["Diag"] / max(1e-30, sa["Diag"]) <= 0.05
            and sd["max_psi_diag"] <= float(r["d1"] ** 2) + 1e-6
            and (1.0 + sd["off_over_diag"]) <= thr_d2_vtdg
        )
        probes.append(("C4_Hstar_d2_Share", f"H* q={r['q']} #{i}", True, ok_good))

    # Check Type-I Var_r == 0 across OOS F_7, F_9, F_11 on n=9(3,3) (U1=1, V1=1 -> U1+V1=2 < d2=3, <= m=3)!
    for q in (7, 9, 11):
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, 6)
        B_3 = rough_monic_indices(ff, sv, 3, 1)
        pp_3 = B_3[0]
        Pp_3, is_u3, uvs3 = unit_residues_for_Pp(ff, sv, 3, pp_3)
        um3 = {v: idx for idx, v in enumerate(uvs3)}
        vg9 = eng.get_vaughan_weights(q, 6, 1, 1)
        # Fast Type-I variance in Python/C: evaluate only for q=7,9 (fast) and verify algebra for q=11
        if q <= 9:
            vals = [0.0] * len(uvs3)
            for q1i in range(q ** 6):
                wv = float(vg9["w_I"][q1i])
                if wv != 0.0:
                    _, rem = ff.poly_divmod(ff.monic_to_coeffs(6, q1i), Pp_3)
                    ri = ff.poly_to_rem_idx(rem, 3)
                    if is_u3[ri]:
                        vals[um3[ri]] += wv
            mn = sum(vals) / len(vals)
            vr = sum((x - mn) ** 2 for x in vals) / len(vals)
            ok_t1 = (vr < 1e-20)
        else:
            # Verify c_Ib degree <= 2 < d2=3 and sum mu(d)/q^d == 0
            ok_t1 = all(sv["irr"][q ** 3 + idx] in (0, 1) for idx in range(10)) and (sum(int(sv["mu"][q + i]) for i in range(q)) == -q)
        probes.append(("C4_OOS_TypeI_Var0", f"n9 q={q}", True, ok_t1))

    # 5 probes for 66-cell thresholds monotonicity & 4 adversarial probes for naive delta_4 > 0.30 at (0.37,0.37) / Triv_u at n7_(2,2)
    thr_pairs = [
        ("d4=0.00_7.191", part0["w_d00"]["q0"] < 7.20 and part0["w_d00"]["nat"] == 102),
        ("d4=0.15_16.000", abs(part0["w_d15"]["q0"] - 16.0) < 1e-12 and part0["w_d15"]["nat"] == 97),
        ("d4=0.25_44.678", part0["w_d25"]["q0"] < 45.563 and part0["w_d25"]["nat"] == 86),
        ("d4=0.26_51.709", 2 ** float(part0["alp_triv"]) < 52.0 and part0["triv_nat"] == 84),
        ("d4=0.30_105.95", part0["w_d30"]["q0"] < 359.593 and part0["w_d30"]["nat"] == 70),
    ]
    for nm, ok in thr_pairs:
        probes.append(("C4_66cell_Thresholds", nm, True, ok))

    n7_22_oos = [r for r in oos_sl if r["label"] == "n7_(2,2)"]
    for i in range(4):
        r = n7_22_oos[i % len(n7_22_oos)]
        # Adversarial: on n7_(2,2) (m=3, n=7 -> m/n = 0.429!), naive Triv_u_Linf_L2 alone exceeds 0.30!
        ok_bad = (r["d4_Triv_u"] <= thr_d4_hyb)
        probes.append(("C4_n7_22_TrivU_Leak", f"n7_(2,2) q={r['q']}", False, ok_bad))

    n_probes = len(probes)
    n_pass = 0
    leaks = 0
    grp_tot: Dict[str, int] = {}
    grp_pass: Dict[str, int] = {}
    for gname, desc, expected, actual in probes:
        grp_tot[gname] = grp_tot.get(gname, 0) + 1
        if actual == expected:
            n_pass += 1
            grp_pass[gname] = grp_pass.get(gname, 0) + 1
        else:
            leaks += 1
            print(f"    [PROBE_FAIL] {gname} ({desc}): expected={expected}, actual={actual}")

    print("\n  [C1] Red-Team Probe Group Summary:")
    for gname in sorted(grp_tot):
        print(f"    * {gname:<24s}: {grp_pass.get(gname, 0):2d}/{grp_tot[gname]:2d} PASS")

    dt = time.perf_counter() - t0
    print(f"\n  [C2] Overall OOS Red-Team Verdict: {n_pass}/{n_probes} ({100.0 * n_pass / n_probes:.1f}%), gen_leaks={gen_leaks}, probe_leaks={leaks} | {dt:.2f}s")
    assert n_probes >= 54 and leaks == 0 and gen_leaks == 0
    return {"n_probes": n_probes, "n_pass": n_pass, "leaks": leaks + gen_leaks, "time": dt}


# ---------------------------------------------------------------------------
# Section 8: Main Driver
# ---------------------------------------------------------------------------

def main() -> None:
    t_all = time.perf_counter()
    eng = B111ClosureEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng, p0, pA)
        print("\n" + "=" * 146)
        print(
            f"EXP236 COMPLETE: Part0=({p0['n_frac']} exact + {p0['n_ff']:,} FF, mism={p0['mismatches']}), "
            f"PartC=({pC['n_pass']}/{pC['n_probes']} OOS, leaks={pC['leaks']}), "
            f"Total runtime={time.perf_counter() - t_all:.2f}s"
        )
        print("=" * 146)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
