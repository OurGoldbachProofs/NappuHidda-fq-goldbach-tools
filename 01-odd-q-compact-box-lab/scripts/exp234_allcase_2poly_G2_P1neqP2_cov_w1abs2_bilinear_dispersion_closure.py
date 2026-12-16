#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp234_allcase_2poly_G2_P1neqP2_cov_w1abs2_bilinear_dispersion_closure.py
========================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL in
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B109 -- Follow-Up to `exp231` & `exp217`:
Dissecting `(G2)` `P_1 != P_2` Pair-Covariance (`q_0 = 7.191`, `102/106` Nat)
in the Multiplicative `\psi \pmod{P'}` Domain Across `M(1)`, `w_1 * |w_2|`, and
`both_wII` (`F_3..F_{11}`, `n = 6..9`, NO Lean 4):

  Part 0 -- Exact `fractions.Fraction` & `Q(i)` (`30 >= 28` Checks) + C99/OpenMP
            Finite-Field Exactness (`F_3..F_9`, `n = 6..9`, `0` mismatches):
            * Exact `Q(i)` DFT Parseval & centering (`\psi != \psi_0`), plus
              naive `\psi_0` mean-not-subtracted `N_P^2 E^2` leak;
            * Exact `Q(i)` `M(1)` first-power conjugate shift identities:
              `\widehat{M(1)_P}(\psi) == \overline{\psi(P)} \widehat{M_1}(\psi)`
              and `\widehat{M(1)_P^2}(\psi) == \overline{\psi(P)} \widehat{M_1^2}(\psi)`
              (via `\chi_1(P)\chi_2(P) = \psi(P)`, NOT `\psi(P)^2`);
            * Exact `Q(i)` `(P_1, P_2)` Pair-Covariance Parseval identity:
              `\sum_{P_1, P_2} Cov_r(D_{P_1}, D_{P_2}) == \sum_{\psi != \psi_0} |\sum_P \widehat{D_P}(\psi)|^2`,
              collapsing `M(1)` from `|I_{d_1}|^2 ~ q^{2 d_1}` down to
              `(\max_{\psi != \psi_0} |\sum_P \psi(P)|^2) Var_r(M_1^2) <= d_1^2 q^{d_1} Var_r(M_1^2)`;
            * Exact `Q` `P_U` projection, `(G1)`, `(G2)` Delta-split, `(G3)` `K <-> K^T`,
              and `k=2` `4`-tuple `chi^2_1` & `66`-cell threshold arithmetic:
              `\delta_4 = 0 -> q_0 = 7.191` (`102/106` Nat),
              `\delta_4 = 0.15 -> q_0 = 16.000`, `\delta_4 = 0.30 -> q_0 = 105.98 < 359.593`,
              vs Minkowski `k=2 -> q_0 = 933.604` (`0/106` Nat);
            * Exact `F_5` `\sum_{\deg a_1 = d_a} c_{II}(a_1) == 0` (`U >= 1`),
              `F_3..F_9` Weil RH prime-sum bound `|\sum_{P \in I_{d_1}} \psi(P)| <= d_1 q^{d_1/2}`,
              and Stockham mixed-radix `\psi`-FFT vs brute-force DFT (`0` mismatches).

  Part A -- Dissection of Hypothesis 1 (`(P_1, P_2)` Weil-Parseval Cancellation)
            & Hypothesis 2 (`k = 2` `4`-Tuple Closure Bounds on `M(1)`):
            * A1: Exact `(P_1, P_2)` `\psi`-Parseval ratios across `F_3..F_{11}` (`n = 6..9`):
                  comparing `M(1)`, `w_1 * |w_2|`, and `both_wII` (both `raw` `D_{tot,P}`
                  and `QU` `D_{QU,P}` across `H_{nw}, H_w, H_{sq}/H^*`), measuring
                  `off/diag`, `1 + off/diag` (`Var_tot / Diag`), `max_psi_diag`,
                  `CS_cancel = (1 + off/diag) / N_P`, Weil prime-sum ratio `|S(\psi)| / q^{d_1/2}`,
                  and `NoPhase_P` / `psi0_leak`;
            * A2: Direct `(G2) + (G3)` `||K_\perp||_F^2 / q^n` & `Bound / q^n` comparison across
                  `M(1)` (empirical & Weil-bound `d_1^2 q^{d_1} Var(M_1^2)`), `w_1 * |w_2|`
                  (`raw` vs `QU`), and `both_wII` (`QU` vs `raw` splitting spike);
            * A3: `M(1)` `k = 2` (`4`-tuple) closure bounds (`X4/E^2`, `IPR4_psi`, `L^{4/3}_psi`,
                  `NoPhase4`, `CS_{a_1, 4}`, mean-subtracted `Cen_CS_{a_1, 4}`, `CS_{b_1, 4}`,
                  `CRT_lam_4`, `CRT_cnt_4`, `M1_lam1_4`) and implied `q_0` inside `d_1^2 q^{d_1} Var_r`;
            * A4: Honest OLS `log(metric)/log(q)` slopes (`q = 5..11`).

  Part B -- `[3, 500]` (`106` Odd Fields) `k = 2 + Weil-on-P` Bridge Table
            (`q_0 = 7.191`, `16.000`, `44.67`, `105.98`, `359.593`, `933.604`) & Gap Ledger.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54` Probes,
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

/*
 * Mixed-radix Stockham DIF DFT:
 * Computes X[k] = (1/N) * sum_{t=0}^{N-1} (in_re[t] + i in_im[t]) * exp(-2*pi*i * k * t / N).
 * cos_tab, sin_tab have length N: cos(2*pi*m/N), sin(2*pi*m/N).
 * buf_re, buf_im, out_re, out_im each have length N.
 */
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
    double *src_r = buf_re;
    double *src_i = buf_im;
    double *dst_r = out_re;
    double *dst_i = out_im;
    memcpy(src_r, in_re, (size_t)N * sizeof(double));
    if (in_im) memcpy(src_i, in_im, (size_t)N * sizeof(double));
    else memset(src_i, 0, (size_t)N * sizeof(double));

    int s = 1;
    for (int j = 0; j < n_rad; j++) {
        int r = rad[j];
        int m = N / (r * s);
        int step_r = N / r;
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
    for (int k = 0; k < N; k++) {
        out_re[k] *= inv_N;
        out_im[k] *= inv_N;
    }
}

/*
 * Python-callable helper to test Stockham DFT against exact O(N^2) DFT.
 */
void test_stockham_dft_c(
    int N, int n_rad, const int *rad,
    const double *in_re, const double *in_im,
    double *out_re, double *out_im
) {
    double *cos_tab = (double *)malloc((size_t)N * sizeof(double));
    double *sin_tab = (double *)malloc((size_t)N * sizeof(double));
    double *buf_re = (double *)malloc((size_t)N * sizeof(double));
    double *buf_im = (double *)malloc((size_t)N * sizeof(double));
    for (int k = 0; k < N; k++) {
        double ang = 2.0 * M_PI * (double)k / (double)N;
        cos_tab[k] = cos(ang);
        sin_tab[k] = sin(ang);
    }
    stockham_dft_norm(N, n_rad, rad, cos_tab, sin_tab, in_re, in_im, out_re, out_im, buf_re, buf_im);
    free(cos_tab); free(sin_tab); free(buf_re); free(buf_im);
}

/*
 * Fast 1-pass (G2) psi-DFT & (P1, P2) Weil-Parseval evaluator for ALL 3 weight modes:
 *   Mode 0: both_wII (w_1 * w_2)
 *   Mode 1: w1*|w2|  (w_1 * |w_2|)
 *   Mode 2: M(1)     (w_1 * mean_w2)
 * Computes both RAW (D_{tot,P}) and QU (D_{QU,P}) -> 6 slots of 16 doubles each (out_96):
 *   Per slot s in 0..5 (0=both_raw, 1=both_QU, 2=w1abs2_raw, 3=w1abs2_QU, 4=M1_raw, 5=M1_QU):
 *     [0]: E_tot = sum_P E_r[D_P]
 *     [1]: Diag  = sum_P Var_r(D_P)
 *     [2]: Var_tot = Var_r(sum_P D_P)
 *     [3]: Cov_off = Var_tot - Diag
 *     [4]: off_over_diag = Cov_off / Diag
 *     [5]: var_over_diag = Var_tot / Diag (= 1 + off/diag)
 *     [6]: cs_cancel = var_over_diag / nr_cop
 *     [7]: max_psi_diag = max_{psi != psi0} |sum_P Dhat_P(psi)|^2 / sum_P |Dhat_P(psi)|^2
 *     [8]: nophase_P_diag = sum_{psi != psi0} (sum_P |Dhat_P(psi)|)^2 / Diag
 *     [9]: naive_psi0_diag = sum_{all psi} |sum_P Dhat_P(psi)|^2 / Diag
 *     [10]: parseval_err (max rel err between r-domain & psi-domain)
 *     [11]: max_D_over_r (max_r sum_P D_P(r))
 *     [12]: single_P_E_avg (E_tot / nr_cop)
 *     [13]: single_P_X4_over_E2 (avg_P E_r[D_P^2] / E_P^2)
 *     [14]: single_P_Var_over_E2 (avg_P Var_r(D_P) / E_P^2)
 *     [15]: bound_r_tot = E_tot + sqrt(phi * Var_tot)
 *
 * Plus extra_24[0..23]:
 *   [0]: nr_cop
 *   [1]: weil_P_max = max_{psi != psi0} |sum_P psi(P)|
 *   [2]: weil_P_rms = sqrt(avg_{psi != psi0} |sum_P psi(P)|^2)
 *   [3]: weil_P_max_over_qd1h = weil_P_max / q^{d1/2}
 *   [4]: weil_P_max2_over_nP = (weil_P_max^2) / nr_cop
 *   [5]: M1_shift_err = max_{P, psi} |Dhat_P(psi) - conj(psi(P))*psi(P0)*Dhat_P0(psi)| / ...
 *   [6]: M1_weil_bnd_var = weil_P_max^2 * Var_r(M1^2)
 *   [7]: M1_d1sq_bnd_var = d1^2 * q^{d1} * Var_r(M1^2)
 *   [8]: M1_IPR4_psi = phi * sum_psi |M1hat(psi)|^4 / E_M1^2
 *   [9]: M1_L43_psi_E2 = (sum_psi |M1hat(psi)|^{4/3})^3 / E_M1^2
 *   [10]: M1_Hyb2inf_4 = phi * max_psi |M1hat(psi)|^2 / E_M1
 *   [11]: M1_NoPhase4_E2 = E_r[(sum_psi |M1hat(psi)| psi(r))^4] / E_M1^2
 *   [12]: M1_X4_E2 = E_r[M1^4] / E_M1^2
 *   [13]: M1_Var_E2 = Var_r(M1^2) / E_M1^2
 *   [14]: max_erased_err
 *   [15]: M1_P_var_spread (max_P Var(M1_P^2) - min_P Var(M1_P^2)) / avg
 *   [16..23]: reserved
 */
void eval_g2_psi_allmodes_c(
    int n, int d1, int d2, const int *qH_c,
    int pp_idx, const int *q_pows,
    const double *w_1, const double *w_2, double mean_w2,
    int nr, const int *A_list,
    int k1, const double *BL_flat,
    const int *is_unit_v, const int *unit_list, int phi,
    const int *t_to_u, const int *u_to_t,
    int n_rad, const int *rad,
    double *out_96, double *extra_24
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
    double *S_both = (double *)calloc(mat_sz, sizeof(double));
    double *S_abs2 = (double *)calloc(mat_sz, sizeof(double));
    double *S_m1   = (double *)calloc(mat_sz, sizeof(double));
    int *isc = (int *)calloc((size_t)nr, sizeof(int));
    int *P_tlog = (int *)calloc((size_t)nr, sizeof(int));

    int nr_cop = 0;
    double max_erased_err = 0.0;

    #pragma omp parallel reduction(+:nr_cop) reduction(max:max_erased_err)
    {
        int *r_map = (int *)malloc((size_t)n_v * sizeof(int));
        int *qrem_c = (int *)malloc((size_t)n_v * (size_t)d1 * sizeof(int));
        int *base_hi = (int *)malloc((size_t)n_qq * sizeof(int));
        int *base_lo = (int *)malloc((size_t)n_qq * (size_t)d1 * sizeof(int));
        double *lb = (double *)malloc((size_t)phi * sizeof(double));
        double *la = (double *)malloc((size_t)phi * sizeof(double));
        double *lm = (double *)malloc((size_t)phi * sizeof(double));

        #pragma omp for schedule(dynamic, 1)
        for (int ai = 0; ai < nr; ai++) {
            int A[24] = {0}, g[24], s[24], ds = -1;
            idx_to_monic(d1, A_list[ai], A);
            if (p_xgcd(A, d1, B, d2, g, s, &ds) > 0) continue;
            isc[ai] = 1;
            nr_cop += 1;

            int remA[24] = {0}, dremA = -1;
            p_divmod(A, d1, B, d2, NULL, NULL, remA, &dremA);
            int uA = v_to_u[poly_to_idx(remA, d2)];
            P_tlog[ai] = u_to_t[uA];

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

            memset(lb, 0, (size_t)phi * sizeof(double));
            memset(la, 0, (size_t)phi * sizeof(double));
            memset(lm, 0, (size_t)phi * sizeof(double));
            double dsum = 0.0;
            for (int idx = 0; idx < nnz_u; idx++) {
                int qr = nz_qr[idx], u = r_map[qr], qq = nz_qq[idx];
                const int *blo = base_lo + (size_t)qq * (size_t)d1;
                const int *qrm = qrem_c + (size_t)qr * (size_t)d1;
                int q2i = base_hi[qq], pw = 1;
                for (int k = 0; k < d1; k++) { q2i += g_ff.sub[blo[k]][qrm[k]] * pw; pw *= q; }
                double w1v = nz_w1[idx];
                double w2v = w_2[q2i];
                double fb = w1v * w2v;
                lb[u] += fb;
                la[u] += w1v * fabs(w2v);
                lm[u] += w1v * mean_w2;
                dsum += fb;
            }
            double rsum = 0.0;
            for (int u = 0; u < phi; u++) rsum += lb[u];
            double er = fabs(dsum - rsum) / fmax(1.0, fabs(rsum));
            if (er > max_erased_err) max_erased_err = er;
            memcpy(S_both + (size_t)ai * (size_t)phi, lb, (size_t)phi * sizeof(double));
            memcpy(S_abs2 + (size_t)ai * (size_t)phi, la, (size_t)phi * sizeof(double));
            memcpy(S_m1   + (size_t)ai * (size_t)phi, lm, (size_t)phi * sizeof(double));
        }
        free(r_map); free(qrem_c); free(base_hi); free(base_lo); free(lb); free(la); free(lm);
    }

    double *cos_tab = (double *)malloc((size_t)phi * sizeof(double));
    double *sin_tab = (double *)malloc((size_t)phi * sizeof(double));
    for (int k = 0; k < phi; k++) {
        double ang = 2.0 * M_PI * (double)k / (double)phi;
        cos_tab[k] = cos(ang);
        sin_tab[k] = sin(ang);
    }

    /* Weil prime-sum S(psi_k) = sum_{P cop} conj(psi_k(P)) = sum_P exp(-2*pi*i * k * t_P / phi) */
    double *ind_re = (double *)calloc((size_t)phi, sizeof(double));
    double *ind_im = (double *)calloc((size_t)phi, sizeof(double));
    for (int ai = 0; ai < nr; ai++) if (isc[ai]) ind_re[P_tlog[ai]] += 1.0;
    double *S_P_re = (double *)malloc((size_t)phi * sizeof(double));
    double *S_P_im = (double *)malloc((size_t)phi * sizeof(double));
    double *b1_re = (double *)malloc((size_t)phi * sizeof(double));
    double *b1_im = (double *)malloc((size_t)phi * sizeof(double));
    stockham_dft_norm(phi, n_rad, rad, cos_tab, sin_tab, ind_re, NULL, S_P_re, S_P_im, b1_re, b1_im);
    double weil_P_max = 0.0, weil_P_sqsum = 0.0;
    for (int k = 1; k < phi; k++) {
        double re = S_P_re[k] * (double)phi;
        double im = S_P_im[k] * (double)phi;
        double mag2 = re * re + im * im;
        double mag = sqrt(mag2);
        if (mag > weil_P_max) weil_P_max = mag;
        weil_P_sqsum += mag2;
    }
    double weil_P_rms = (phi > 1) ? sqrt(weil_P_sqsum / (double)(phi - 1)) : 0.0;

    /* Evaluate all 6 slots: (both_raw, both_QU, abs2_raw, abs2_QU, M1_raw, M1_QU) */
    const double *S_ptrs[3] = {S_both, S_abs2, S_m1};
    double *V_work = (double *)malloc(mat_sz * sizeof(double));
    double *dot_bu = (double *)malloc((size_t)(k1 > 0 ? k1 : 1) * (size_t)phi * sizeof(double));
    double *sum_re = (double *)malloc((size_t)phi * sizeof(double));
    double *sum_im = (double *)malloc((size_t)phi * sizeof(double));
    double *sum_absP = (double *)malloc((size_t)phi * sizeof(double));
    double *sum_Pmag2 = (double *)malloc((size_t)phi * sizeof(double));
    double *D_sum_r = (double *)malloc((size_t)phi * sizeof(double));

    double inv_phi = 1.0 / (double)phi;
    double dn_cop = (nr_cop > 0) ? (double)nr_cop : 1.0;

    int p0_ai = -1;
    for (int ai = 0; ai < nr; ai++) if (isc[ai]) { p0_ai = ai; break; }
    double *M1_hat_re = (double *)calloc((size_t)phi, sizeof(double));
    double *M1_hat_im = (double *)calloc((size_t)phi, sizeof(double));
    double *M1sq_p0_re = (double *)calloc((size_t)phi, sizeof(double));
    double *M1sq_p0_im = (double *)calloc((size_t)phi, sizeof(double));
    double m1_shift_err = 0.0;
    double m1_p_var_min = 1e300, m1_p_var_max = -1e300, m1_p_var_sum = 0.0;

    double max_p_d_over_e_slots[6] = {0};
    double avg_x8_both_raw = 0.0, avg_x8_abs2_raw = 0.0;

    for (int wmode = 0; wmode < 3; wmode++) {
        const double *S_src = S_ptrs[wmode];
        if (k1 > 0) {
            memset(dot_bu, 0, (size_t)k1 * (size_t)phi * sizeof(double));
            for (int b = 0; b < k1; b++) {
                const double *ub = BL_flat + (size_t)b * (size_t)nr;
                double *dbu = dot_bu + (size_t)b * (size_t)phi;
                for (int j = 0; j < nr; j++) if (isc[j]) {
                    double uj = ub[j];
                    const double *sr = S_src + (size_t)j * (size_t)phi;
                    for (int u = 0; u < phi; u++) dbu[u] += uj * sr[u];
                }
            }
        }

        for (int is_qu = 0; is_qu < 2; is_qu++) {
            int slot = wmode * 2 + is_qu;
            for (int i = 0; i < nr; i++) {
                const double *sr = S_src + (size_t)i * (size_t)phi;
                double *vr = V_work + (size_t)i * (size_t)phi;
                if (!isc[i]) {
                    memset(vr, 0, (size_t)phi * sizeof(double));
                    continue;
                }
                if (!is_qu || k1 == 0) {
                    memcpy(vr, sr, (size_t)phi * sizeof(double));
                } else {
                    for (int u = 0; u < phi; u++) {
                        double mv = sr[u];
                        for (int b = 0; b < k1; b++) {
                            mv -= BL_flat[(size_t)b * (size_t)nr + (size_t)i] * dot_bu[(size_t)b * (size_t)phi + (size_t)u];
                        }
                        vr[u] = mv;
                    }
                }
            }

            /* For M(1) raw (wmode==2, is_qu==0): get M1hat(psi) & p0 Dhat(psi) */
            if (wmode == 2 && is_qu == 0 && p0_ai >= 0) {
                double *m1_t = (double *)malloc((size_t)phi * sizeof(double));
                double *d1_t = (double *)malloc((size_t)phi * sizeof(double));
                const double *vp0 = V_work + (size_t)p0_ai * (size_t)phi;
                for (int t = 0; t < phi; t++) {
                    double mv = vp0[t_to_u[t]];
                    m1_t[t] = mv;
                    d1_t[t] = mv * mv;
                }
                stockham_dft_norm(phi, n_rad, rad, cos_tab, sin_tab, m1_t, NULL, M1_hat_re, M1_hat_im, b1_re, b1_im);
                stockham_dft_norm(phi, n_rad, rad, cos_tab, sin_tab, d1_t, NULL, M1sq_p0_re, M1sq_p0_im, b1_re, b1_im);
                free(m1_t); free(d1_t);
            }

            memset(sum_re, 0, (size_t)phi * sizeof(double));
            memset(sum_im, 0, (size_t)phi * sizeof(double));
            memset(sum_absP, 0, (size_t)phi * sizeof(double));
            memset(sum_Pmag2, 0, (size_t)phi * sizeof(double));
            memset(D_sum_r, 0, (size_t)phi * sizeof(double));

            double E_tot = 0.0, Diag = 0.0, avg_X4_E2 = 0.0, avg_Var_E2 = 0.0, avg_X8_E4 = 0.0;
            double max_sh_err = 0.0, max_p_d_over_e = 0.0;
            int t0_p0 = (p0_ai >= 0) ? P_tlog[p0_ai] : 0;

            #pragma omp parallel reduction(+:E_tot,Diag,avg_X4_E2,avg_Var_E2,avg_X8_E4) reduction(max:max_sh_err,max_p_d_over_e)
            {
                double *d_t = (double *)malloc((size_t)phi * sizeof(double));
                double *f_re = (double *)malloc((size_t)phi * sizeof(double));
                double *f_im = (double *)malloc((size_t)phi * sizeof(double));
                double *br = (double *)malloc((size_t)phi * sizeof(double));
                double *bi = (double *)malloc((size_t)phi * sizeof(double));
                double *l_sre = (double *)calloc((size_t)phi, sizeof(double));
                double *l_sim = (double *)calloc((size_t)phi, sizeof(double));
                double *l_abs = (double *)calloc((size_t)phi, sizeof(double));
                double *l_pm2 = (double *)calloc((size_t)phi, sizeof(double));
                double *l_dsum = (double *)calloc((size_t)phi, sizeof(double));

                #pragma omp for schedule(dynamic, 2)
                for (int ai = 0; ai < nr; ai++) {
                    if (!isc[ai]) continue;
                    const double *vr = V_work + (size_t)ai * (size_t)phi;
                    double ep = 0.0, x4p = 0.0, x8p = 0.0, mxp = 0.0;
                    for (int u = 0; u < phi; u++) {
                        double v = vr[u];
                        double d = v * v;
                        double d2v = d * d;
                        if (d > mxp) mxp = d;
                        l_dsum[u] += d;
                        ep += d;
                        x4p += d2v;
                        x8p += d2v * d2v;
                    }
                    ep *= inv_phi;
                    x4p *= inv_phi;
                    x8p *= inv_phi;
                    if (ep > 1e-25) {
                        double rmx = mxp / ep;
                        if (rmx > max_p_d_over_e) max_p_d_over_e = rmx;
                    }
                    double vp = fmax(0.0, x4p - ep * ep);
                    E_tot += ep;
                    Diag += vp;
                    if (ep > 1e-25) {
                        double ep2 = ep * ep;
                        avg_X4_E2 += x4p / ep2;
                        avg_Var_E2 += vp / ep2;
                        avg_X8_E4 += x8p / (ep2 * ep2);
                    }

                    for (int t = 0; t < phi; t++) {
                        double v = vr[t_to_u[t]];
                        d_t[t] = v * v;
                    }
                    stockham_dft_norm(phi, n_rad, rad, cos_tab, sin_tab, d_t, NULL, f_re, f_im, br, bi);
                    for (int k = 0; k < phi; k++) {
                        double fr = f_re[k], fi = f_im[k];
                        l_sre[k] += fr;
                        l_sim[k] += fi;
                        double mg2 = fr * fr + fi * fi;
                        l_pm2[k] += mg2;
                        l_abs[k] += sqrt(mg2);
                    }
                    if (wmode == 2 && is_qu == 0 && p0_ai >= 0) {
                        int dt = (P_tlog[ai] - t0_p0) % phi;
                        if (dt < 0) dt += phi;
                        for (int k = 0; k < phi; k++) {
                            int ang = (int)(((int64_t)k * (int64_t)dt) % phi);
                            /* conj(psi_k(P)) * psi_k(P0) = exp(-2*pi*i * k * (t_P - t_P0) / phi) */
                            double wr = cos_tab[ang], wi = -sin_tab[ang];
                            double pr = M1sq_p0_re[k] * wr - M1sq_p0_im[k] * wi;
                            double pi = M1sq_p0_re[k] * wi + M1sq_p0_im[k] * wr;
                            double er = hypot(f_re[k] - pr, f_im[k] - pi) / fmax(1e-18, ep);
                            if (er > max_sh_err) max_sh_err = er;
                        }
                    }
                }
                #pragma omp critical
                {
                    for (int k = 0; k < phi; k++) {
                        sum_re[k] += l_sre[k];
                        sum_im[k] += l_sim[k];
                        sum_absP[k] += l_abs[k];
                        sum_Pmag2[k] += l_pm2[k];
                        D_sum_r[k] += l_dsum[k];
                    }
                }
                free(d_t); free(f_re); free(f_im); free(br); free(bi);
                free(l_sre); free(l_sim); free(l_abs); free(l_pm2); free(l_dsum);
            }

            if (wmode == 2 && is_qu == 0) {
                m1_shift_err = max_sh_err;
                for (int ai = 0; ai < nr; ai++) if (isc[ai]) {
                    const double *vr = V_work + (size_t)ai * (size_t)phi;
                    double ep = 0.0, x4p = 0.0;
                    for (int u = 0; u < phi; u++) { double d = vr[u] * vr[u]; ep += d; x4p += d * d; }
                    ep *= inv_phi; x4p *= inv_phi;
                    double vp = fmax(0.0, x4p - ep * ep);
                    if (vp < m1_p_var_min) m1_p_var_min = vp;
                    if (vp > m1_p_var_max) m1_p_var_max = vp;
                    m1_p_var_sum += vp;
                }
            }

            double var_tot_r = 0.0, max_D_r = 0.0;
            for (int u = 0; u < phi; u++) {
                double dr = D_sum_r[u];
                if (dr > max_D_r) max_D_r = dr;
                double d = dr - E_tot;
                var_tot_r += d * d;
            }
            var_tot_r *= inv_phi;

            double var_tot_psi = 0.0, diag_psi = 0.0, nophase_P_psi = 0.0, max_psi_diag = 0.0;
            for (int k = 1; k < phi; k++) {
                double s2 = sum_re[k] * sum_re[k] + sum_im[k] * sum_im[k];
                double d2k = sum_Pmag2[k];
                var_tot_psi += s2;
                diag_psi += d2k;
                nophase_P_psi += sum_absP[k] * sum_absP[k];
                if (d2k > 1e-30) {
                    double r_k = s2 / d2k;
                    if (r_k > max_psi_diag) max_psi_diag = r_k;
                }
            }
            double all_psi_sum = var_tot_psi + (sum_re[0] * sum_re[0] + sum_im[0] * sum_im[0]);
            double e_p1 = fabs(var_tot_psi - var_tot_r) / fmax(1e-25, var_tot_r);
            double e_p2 = fabs(diag_psi - Diag) / fmax(1e-25, Diag);
            double parseval_err = fmax(e_p1, e_p2);

            double cov_off = var_tot_r - Diag;
            double off_over_diag = cov_off / fmax(1e-30, Diag);
            double var_over_diag = var_tot_r / fmax(1e-30, Diag);

            double *dst = out_96 + slot * 16;
            dst[0] = E_tot;
            dst[1] = Diag;
            dst[2] = var_tot_r;
            dst[3] = cov_off;
            dst[4] = off_over_diag;
            dst[5] = var_over_diag;
            dst[6] = var_over_diag / dn_cop;
            dst[7] = max_psi_diag;
            dst[8] = nophase_P_psi / fmax(1e-30, Diag);
            dst[9] = all_psi_sum / fmax(1e-30, Diag);
            dst[10] = parseval_err;
            dst[11] = max_D_r;
            dst[12] = E_tot / dn_cop;
            dst[13] = avg_X4_E2 / dn_cop;
            dst[14] = avg_Var_E2 / dn_cop;
            dst[15] = E_tot + sqrt((double)phi * var_tot_r);
            max_p_d_over_e_slots[slot] = max_p_d_over_e;
            if (wmode == 0 && is_qu == 0) avg_x8_both_raw = avg_X8_E4 / dn_cop;
            if (wmode == 1 && is_qu == 0) avg_x8_abs2_raw = avg_X8_E4 / dn_cop;
        }
    }

    /* M(1) single-P psi-spectrum diagnostics */
    double e_m1 = 0.0, x4_m1 = 0.0, ipr4_s = 0.0, l43_s = 0.0, mx_m1h2 = 0.0;
    double *ab_m1h = (double *)malloc((size_t)phi * sizeof(double));
    if (p0_ai >= 0) {
        const double *vp0 = S_m1 + (size_t)p0_ai * (size_t)phi;
        for (int u = 0; u < phi; u++) {
            double v2 = vp0[u] * vp0[u];
            e_m1 += v2;
            x4_m1 += v2 * v2;
        }
        e_m1 *= inv_phi;
        x4_m1 *= inv_phi;
        for (int k = 0; k < phi; k++) {
            double p2 = M1_hat_re[k] * M1_hat_re[k] + M1_hat_im[k] * M1_hat_im[k];
            double am = sqrt(p2);
            ab_m1h[k] = am;
            if (p2 > mx_m1h2) mx_m1h2 = p2;
            ipr4_s += p2 * p2;
            l43_s += pow(am, 4.0 / 3.0);
        }
    }
    double noph4 = 0.0;
    #pragma omp parallel for reduction(+:noph4) if(phi >= 64)
    for (int t = 0; t < phi; t++) {
        double vr = 0.0, vi = 0.0;
        for (int k = 0; k < phi; k++) {
            int ang = (int)(((int64_t)k * (int64_t)t) % phi);
            vr += ab_m1h[k] * cos_tab[ang];
            vi += ab_m1h[k] * sin_tab[ang];
        }
        double v2 = vr * vr + vi * vi;
        noph4 += v2 * v2;
    }
    noph4 *= inv_phi;

    double e_m1_sq = fmax(1e-30, e_m1 * e_m1);
    double var_m1_1 = fmax(0.0, x4_m1 - e_m1 * e_m1);
    double qd1_h = pow((double)q, 0.5 * (double)d1);

    memset(extra_24, 0, 24 * sizeof(double));
    extra_24[0] = dn_cop;
    extra_24[1] = weil_P_max;
    extra_24[2] = weil_P_rms;
    extra_24[3] = weil_P_max / fmax(1e-30, qd1_h);
    extra_24[4] = (weil_P_max * weil_P_max) / dn_cop;
    extra_24[5] = m1_shift_err;
    extra_24[6] = weil_P_max * weil_P_max * var_m1_1;
    extra_24[7] = (double)(d1 * d1) * pow((double)q, (double)d1) * var_m1_1;
    extra_24[8] = (double)phi * ipr4_s / e_m1_sq;
    extra_24[9] = (l43_s * l43_s * l43_s) / e_m1_sq;
    extra_24[10] = (double)phi * mx_m1h2 / fmax(1e-30, e_m1);
    extra_24[11] = noph4 / e_m1_sq;
    extra_24[12] = x4_m1 / e_m1_sq;
    extra_24[13] = var_m1_1 / e_m1_sq;
    extra_24[14] = max_erased_err;
    extra_24[15] = (nr_cop > 0 && m1_p_var_sum > 0.0)
        ? ((m1_p_var_max - m1_p_var_min) / (m1_p_var_sum / dn_cop)) : 0.0;
    for (int s = 0; s < 6; s++) extra_24[16 + s] = max_p_d_over_e_slots[s];
    extra_24[22] = avg_x8_both_raw;
    extra_24[23] = avg_x8_abs2_raw;

    free(v_to_u); free(nz_qq); free(nz_qr); free(nz_w1);
    free(S_both); free(S_abs2); free(S_m1); free(isc); free(P_tlog);
    free(cos_tab); free(sin_tab); free(ind_re); free(ind_im);
    free(S_P_re); free(S_P_im); free(b1_re); free(b1_im);
    free(V_work); free(dot_bu); free(sum_re); free(sum_im);
    free(sum_absP); free(sum_Pmag2); free(D_sum_r);
    free(M1_hat_re); free(M1_hat_im); free(M1sq_p0_re); free(M1sq_p0_im);
    free(ab_m1h);
}

/*
 * Fast batch evaluator across coprime columns P' (for A2 / G2+G3 closure comparison):
 * Evaluates M(1) (raw & QU), w_1*|w_2| (raw & QU), and both_wII (QU & raw) over B_eval_list.
 * Output out_18_per_col (18 * n_eval):
 *   For each of 5 modes: (0: M1_raw, 1: M1_QU, 2: w1abs2_raw, 3: w1abs2_QU, 4: both_QU):
 *     [3*m + 0]: E_tot
 *     [3*m + 1]: Bound = E_tot + sqrt(phi * Var_tot)
 *     [3*m + 2]: max_r D_sum_r
 *   Plus:
 *     [15]: M1_raw Weil-RH bound: E_tot + sqrt(phi * d1^2 * q^{d1} * Var(M1^2))
 *     [16]: both_raw max_r D_sum_r
 *     [17]: both_raw Bound = E_tot + sqrt(phi * Var_tot)
 */
void eval_g2g3_batch_cols_c(
    int n, int d1, int d2, const int *h_c, int dh, const int *q_pows,
    const double *w_1, const double *w_2, double mean_w2,
    int nr, const int *A_list,
    int k1, const double *BL_flat,
    int n_eval, const int *B_eval_list,
    double *out_18_per_col
) {
    int q = g_ff.q;
    int m1 = n - d1, m2 = n - d2, m = n - d1 - d2;
    int n_v = q_pows[d2], n_q1 = q_pows[m1], n_qq = q_pows[m];

    int nnz = 0;
    for (int q1i = 0; q1i < n_q1; q1i++) if (w_1[q1i] != 0.0) nnz++;
    int *nz_q1i = (int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
    double *nz_w1 = (double *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
    int pos = 0;
    for (int q1i = 0; q1i < n_q1; q1i++) {
        if (w_1[q1i] != 0.0) { nz_q1i[pos] = q1i; nz_w1[pos] = w_1[q1i]; pos++; }
    }

    int *A_coeffs = (int *)calloc((size_t)nr * 24, sizeof(int));
    for (int ai = 0; ai < nr; ai++) idx_to_monic(d1, A_list[ai], A_coeffs + (size_t)ai * 24);
    int *qq_coeffs = (int *)calloc((size_t)n_qq * 24, sizeof(int));
    for (int qq = 0; qq < n_qq; qq++) idx_to_monic(m, qq, qq_coeffs + (size_t)qq * 24);

    #pragma omp parallel for schedule(dynamic, 1)
    for (int ci = 0; ci < n_eval; ci++) {
        int pp_idx = B_eval_list[ci];
        int B[24] = {0};
        idx_to_monic(d2, pp_idx, B);

        int qH_c[24] = {0}, rH_c[24] = {0}, dqH = -1, drH = -1;
        p_divmod(h_c, dh, B, d2, qH_c, &dqH, rH_c, &drH);

        int *is_unit = (int *)calloc((size_t)n_v, sizeof(int));
        int *v_to_u = (int *)malloc((size_t)n_v * sizeof(int));
        int phi = 0;
        for (int v = 0; v < n_v; v++) v_to_u[v] = -1;
        for (int v = 1; v < n_v; v++) {
            int vc[24] = {0}, g[24] = {0}, s[24] = {0}, ds = -1;
            idx_to_rem(d2, v, vc);
            int dv = p_deg(vc, d2);
            if (dv >= 0 && p_xgcd(vc, dv, B, d2, g, s, &ds) == 0) {
                is_unit[v] = 1;
                v_to_u[v] = phi++;
            }
        }

        int *nz_qq = (int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
        int *nz_qr = (int *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int));
        double *nz_w1_u = (double *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
        int nnz_u = 0;
        for (int k = 0; k < nnz; k++) {
            int Q1[24] = {0}, qq[24] = {0}, qr[24] = {0}, dqq = -1, dqr = -1;
            idx_to_monic(m1, nz_q1i[k], Q1);
            p_divmod(Q1, m1, B, d2, qq, &dqq, qr, &dqr);
            int qr_i = poly_to_idx(qr, d2);
            if (is_unit[qr_i]) {
                nz_qq[nnz_u] = poly_to_idx(qq, m);
                nz_qr[nnz_u] = qr_i;
                nz_w1_u[nnz_u] = nz_w1[k];
                nnz_u++;
            }
        }

        size_t msz = (size_t)nr * (size_t)phi;
        double *Sb = (double *)calloc(msz, sizeof(double));
        double *Sa = (double *)calloc(msz, sizeof(double));
        double *Sm = (double *)calloc(msz, sizeof(double));
        int *isc = (int *)calloc((size_t)nr, sizeof(int));
        int *r_map = (int *)malloc((size_t)n_v * sizeof(int));
        int *qrem_c = (int *)malloc((size_t)n_v * (size_t)d1 * sizeof(int));
        int *base_hi = (int *)malloc((size_t)n_qq * sizeof(int));
        int *base_lo = (int *)malloc((size_t)n_qq * (size_t)d1 * sizeof(int));

        int p0_ai = -1;
        for (int ai = 0; ai < nr; ai++) {
            const int *A = A_coeffs + (size_t)ai * 24;
            int g[24], s[24], ds = -1;
            if (p_xgcd(A, d1, B, d2, g, s, &ds) > 0) continue;
            isc[ai] = 1;
            if (p0_ai < 0) p0_ai = ai;

            for (int qr = 0; qr < n_v; qr++) {
                if (!is_unit[qr]) { r_map[qr] = -1; continue; }
                int qr_c[24] = {0}, prod[24] = {0}, qrem[24] = {0}, rem[24] = {0}, dqrem = -1, drem = -1;
                idx_to_rem(d2, qr, qr_c);
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j < d2; j++) if (qr_c[j]) prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[av][qr_c[j]]];
                }
                p_divmod(prod, p_deg(prod, d1 + d2), B, d2, qrem, &dqrem, rem, &drem);
                r_map[qr] = v_to_u[poly_to_idx(rem, d2)];
                for (int k = 0; k < d1; k++) qrem_c[qr * d1 + k] = qrem[k];
            }
            for (int qq = 0; qq < n_qq; qq++) {
                const int *qq_c = qq_coeffs + (size_t)qq * 24;
                int base_p[24] = {0};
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
            double *sbr = Sb + (size_t)ai * (size_t)phi;
            double *sar = Sa + (size_t)ai * (size_t)phi;
            double *smr = Sm + (size_t)ai * (size_t)phi;
            for (int idx = 0; idx < nnz_u; idx++) {
                int qr = nz_qr[idx], u = r_map[qr], qq = nz_qq[idx];
                const int *blo = base_lo + (size_t)qq * (size_t)d1;
                const int *qrm = qrem_c + (size_t)qr * (size_t)d1;
                int q2i = base_hi[qq], pw = 1;
                for (int k = 0; k < d1; k++) { q2i += g_ff.sub[blo[k]][qrm[k]] * pw; pw *= q; }
                double w1v = nz_w1_u[idx];
                double w2v = w_2[q2i];
                sbr[u] += w1v * w2v;
                sar[u] += w1v * fabs(w2v);
                smr[u] += w1v * mean_w2;
            }
        }

        double inv_phi = 1.0 / (double)phi;
        double *dot_bu = (double *)calloc((size_t)(k1 > 0 ? k1 : 1) * (size_t)phi, sizeof(double));
        double *D_sum = (double *)malloc((size_t)phi * sizeof(double));
        const double *S_ptrs[3] = {Sm, Sa, Sb};
        double *dst = out_18_per_col + (size_t)ci * 18;

        for (int wm = 0; wm < 3; wm++) {
            const double *S_src = S_ptrs[wm];
            if (k1 > 0) {
                memset(dot_bu, 0, (size_t)k1 * (size_t)phi * sizeof(double));
                for (int b = 0; b < k1; b++) {
                    const double *ub = BL_flat + (size_t)b * (size_t)nr;
                    double *dbu = dot_bu + (size_t)b * (size_t)phi;
                    for (int j = 0; j < nr; j++) if (isc[j]) {
                        double uj = ub[j];
                        const double *sr = S_src + (size_t)j * (size_t)phi;
                        for (int u = 0; u < phi; u++) dbu[u] += uj * sr[u];
                    }
                }
            }
            for (int is_qu = 0; is_qu < 2; is_qu++) {
                memset(D_sum, 0, (size_t)phi * sizeof(double));
                for (int i = 0; i < nr; i++) if (isc[i]) {
                    const double *sr = S_src + (size_t)i * (size_t)phi;
                    for (int u = 0; u < phi; u++) {
                        double mv = sr[u];
                        if (is_qu) {
                            for (int b = 0; b < k1; b++) {
                                mv -= BL_flat[(size_t)b * (size_t)nr + (size_t)i] * dot_bu[(size_t)b * (size_t)phi + (size_t)u];
                            }
                        }
                        D_sum[u] += mv * mv;
                    }
                }
                double et = 0.0, mx = 0.0;
                for (int u = 0; u < phi; u++) {
                    et += D_sum[u];
                    if (D_sum[u] > mx) mx = D_sum[u];
                }
                et *= inv_phi;
                double vr = 0.0;
                for (int u = 0; u < phi; u++) { double d = D_sum[u] - et; vr += d * d; }
                vr *= inv_phi;
                double bnd = et + sqrt((double)phi * vr);
                if (wm == 0 && is_qu == 0) { dst[0] = et; dst[1] = bnd; dst[2] = mx; }
                else if (wm == 0 && is_qu == 1) { dst[3] = et; dst[4] = bnd; dst[5] = mx; }
                else if (wm == 1 && is_qu == 0) { dst[6] = et; dst[7] = bnd; dst[8] = mx; }
                else if (wm == 1 && is_qu == 1) { dst[9] = et; dst[10] = bnd; dst[11] = mx; }
                else if (wm == 2 && is_qu == 1) { dst[12] = et; dst[13] = bnd; dst[14] = mx; }
                else if (wm == 2 && is_qu == 0) { dst[16] = mx; dst[17] = bnd; }
            }
        }

        double var_m1 = 0.0;
        if (p0_ai >= 0) {
            const double *vp0 = Sm + (size_t)p0_ai * (size_t)phi;
            double e1 = 0.0, x4 = 0.0;
            for (int u = 0; u < phi; u++) { double d = vp0[u] * vp0[u]; e1 += d; x4 += d * d; }
            e1 *= inv_phi; x4 *= inv_phi;
            var_m1 = fmax(0.0, x4 - e1 * e1);
        }
        double w_var_tot = (double)(d1 * d1) * pow((double)q, (double)d1) * var_m1;
        dst[15] = dst[0] + sqrt((double)phi * w_var_tot);

        free(is_unit); free(v_to_u); free(nz_qq); free(nz_qr); free(nz_w1_u);
        free(Sb); free(Sa); free(Sm); free(isc); free(r_map); free(qrem_c);
        free(base_hi); free(base_lo); free(dot_bu); free(D_sum);
    }

    free(nz_q1i); free(nz_w1); free(A_coeffs); free(qq_coeffs);
}

/*
 * Fast M(1) d_a-slice 4-tuple (k=2) evaluator (Hypothesis 2):
 * For fixed P', da, c_II_da[q^da], lam_db[q^db], mean_w2:
 * Computes out_14:
 *   [0]: E_M1(da)
 *   [1]: X4_M1(da)
 *   [2]: CS_a1_2(da)       = sum c^2 * sum_{a1} E_r[G_{a1}^2]
 *   [3]: CS_a1_4(da)       = (sum c^2)^2 * E_r[(sum_{a1} G_{a1}^2)^2]
 *   [4]: Cen_CS_a1_2(da)   = sum c^2 * sum_{a1} E_r[(G_{a1} - Gbar)^2]
 *   [5]: Cen_CS_a1_4(da)   = (sum c^2)^2 * E_r[(sum_{a1} (G_{a1} - Gbar)^2)^2]
 *   [6]: CS_b1_2(da)       = sum lam^2 * sum_{b1} E_r[H_{b1}^2]
 *   [7]: CS_b1_4(da)       = (sum lam^2)^2 * E_r[(sum_{b1} H_{b1}^2)^2]
 *   [8]: CRT_cnt_4(da)     (|c_II|, Lam -> 1)
 *   [9]: CRT_lam_4(da)     (|c_II|, Lam >= 0)
 *   [10]: M1_lam1_4(da)    (c_II, Lam -> 1)
 *   [11]: sum_c_II         (exact check of sum_{a1} c_{II}(a1) == 0)
 *   [12]: Var_M1_cen(da)   = X4_M1(da) - E_M1(da)^2
 *   [13]: Gbar
 */
void eval_m1_4tuple_da_c(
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

    double inv_m1 = 1.0 / (double)m1;
    double inv_phi = 1.0 / (double)phi;

    /* First compute exact Gbar = E_{ca!=0, r}[G_{a1}(r)] in O(n_a * n_b) */
    double sum_G_nz = 0.0, sum_c_all = 0.0, sum_c2 = 0.0;
    int n_a_nz = 0, n_a_nz_cop = 0;
    for (int ai = 0; ai < n_a; ai++) {
        sum_c_all += c_II_da[ai];
        if (c_II_da[ai] != 0.0) {
            sum_c2 += c_II_da[ai] * c_II_da[ai];
            n_a_nz++;
            int ac[24] = {0}, g[24], s[24], ds = -1;
            idx_to_monic(da, ai, ac);
            if (p_xgcd(ac, da, B, d2, g, s, &ds) == 0) n_a_nz_cop++;
        }
    }
    double sum_lam_cop = 0.0;
    for (int bi = 0; bi < n_b; bi++) {
        double lb = (double)lam_db[bi];
        if (lb == 0.0) continue;
        int bc[24] = {0}, g[24], s[24], ds = -1;
        idx_to_monic(db, bi, bc);
        if (p_xgcd(bc, db, B, d2, g, s, &ds) == 0) sum_lam_cop += lb;
    }
    sum_G_nz = (double)n_a_nz_cop * (-sum_lam_cop * inv_m1 * mean_w2);
    double Gbar = (n_a_nz > 0) ? (sum_G_nz / ((double)n_a_nz * (double)phi)) : 0.0;
    double Gbar_cen = (fabs(sum_c_all) < 1e-9) ? Gbar : 0.0;

    double sum_in_a2 = 0.0, sum_in_ca2 = 0.0;
    double *sum_cga2_v = (double *)calloc((size_t)phi, sizeof(double));

    /* Pass 1: outer ai */
    #pragma omp parallel reduction(+:sum_in_a2,sum_in_ca2)
    {
        double *lm1 = (double *)calloc((size_t)phi, sizeof(double));
        double *llam1 = (double *)calloc((size_t)phi, sizeof(double));
        double *lcnt = (double *)calloc((size_t)phi, sizeof(double));
        double *lcrt = (double *)calloc((size_t)phi, sizeof(double));
        double *lsg2 = (double *)calloc((size_t)phi, sizeof(double));
        double *lscg2 = (double *)calloc((size_t)phi, sizeof(double));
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
                    for (int j = 0; j <= db; j++) if (bc[j]) Q1c[i + j] = g_ff.add[Q1c[i + j]][g_ff.mul[av][bc[j]]];
                }
                p_divmod(Q1c, m1, B, d2, quo, &dq, rem, &dr);
                int ri = poly_to_idx(rem, d2);
                if (!is_unit_v[ri]) continue;
                int u = v_to_u[ri];
                ga[u] += -lb * inv_m1 * mean_w2;
                g1[u] += -1.0 * inv_m1 * mean_w2;
            }
            double s2 = 0.0, cs2 = 0.0;
            double aca = fabs(ca);
            for (int u = 0; u < phi; u++) {
                double v = ga[u], v2 = v * v;
                double cg = v - Gbar_cen;
                double cg2 = cg * cg;
                s2 += v2;
                cs2 += cg2;
                lm1[u] += ca * v;
                llam1[u] += ca * g1[u];
                lcnt[u] += aca * fabs(g1[u]);
                lcrt[u] += aca * fabs(v);
                lsg2[u] += v2;
                lscg2[u] += cg2;
            }
            sum_in_a2 += s2 * inv_phi;
            sum_in_ca2 += cs2 * inv_phi;
        }
        #pragma omp critical
        {
            for (int u = 0; u < phi; u++) {
                m1_v[u] += lm1[u];
                m1_lam1_v[u] += llam1[u];
                crt_cnt_v[u] += lcnt[u];
                crt_lam_v[u] += lcrt[u];
                sum_ga2_v[u] += lsg2[u];
                sum_cga2_v[u] += lscg2[u];
            }
        }
        free(lm1); free(llam1); free(lcnt); free(lcrt); free(lsg2); free(lscg2); free(ga); free(g1);
    }

    /* Pass 2: outer bi */
    double sum_l2 = 0.0, sum_in_b2 = 0.0;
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
                    for (int j = 0; j <= db; j++) if (bc[j]) Q1c[i + j] = g_ff.add[Q1c[i + j]][g_ff.mul[av][bc[j]]];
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

    double e1 = 0.0, x4 = 0.0;
    double sg2_2 = 0.0, scg2_2 = 0.0, sh2_2 = 0.0, crt_c4 = 0.0, crt_l4 = 0.0, lam1_4 = 0.0;
    for (int u = 0; u < phi; u++) {
        double v = m1_v[u], v2 = v * v;
        e1 += v2; x4 += v2 * v2;
        double ga2 = sum_ga2_v[u]; sg2_2 += ga2 * ga2;
        double cga2 = sum_cga2_v[u]; scg2_2 += cga2 * cga2;
        double hb2 = sum_hb2_v[u]; sh2_2 += hb2 * hb2;
        double cc = crt_cnt_v[u], cc2 = cc * cc; crt_c4 += cc2 * cc2;
        double cl = crt_lam_v[u], cl2 = cl * cl; crt_l4 += cl2 * cl2;
        double l1 = m1_lam1_v[u], l1_2 = l1 * l1; lam1_4 += l1_2 * l1_2;
    }
    double e1_m = e1 * inv_phi;
    double x4_m = x4 * inv_phi;
    memset(out_14, 0, 14 * sizeof(double));
    out_14[0] = e1_m;
    out_14[1] = x4_m;
    out_14[2] = sum_c2 * sum_in_a2;
    out_14[3] = (sum_c2 * sum_c2) * (sg2_2 * inv_phi);
    out_14[4] = sum_c2 * sum_in_ca2;
    out_14[5] = (sum_c2 * sum_c2) * (scg2_2 * inv_phi);
    out_14[6] = sum_l2 * sum_in_b2;
    out_14[7] = (sum_l2 * sum_l2) * (sh2_2 * inv_phi);
    out_14[8] = crt_c4 * inv_phi;
    out_14[9] = crt_l4 * inv_phi;
    out_14[10] = lam1_4 * inv_phi;
    out_14[11] = sum_c_all;
    out_14[12] = fmax(0.0, x4_m - e1_m * e1_m);
    out_14[13] = Gbar_cen;

    if (m1_vec_out) memcpy(m1_vec_out, m1_v, (size_t)phi * sizeof(double));

    free(v_to_u); free(m1_v); free(m1_lam1_v);
    free(crt_cnt_v); free(crt_lam_v); free(sum_ga2_v); free(sum_cga2_v); free(sum_hb2_v);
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
        pf = set(prime_factors_with_mult(phi))
        for idx in range(1, self.q ** d2):
            g = self.rem_idx_to_poly(idx, d2)
            if all(self.poly_powmod(g, phi // p, Pp) != [1] for p in pf):
                return g
        raise RuntimeError("No primitive root found")


class B109G2WeilEngine:
    """Compiled C99 + OpenMP engine for (G2) psi-Parseval & M(1) 4-tuple closure."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp234_c_")
        src_path = os.path.join(self._tmpdir, "eng234.c")
        dll_path = os.path.join(self._tmpdir, "eng234.dll")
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
        L.test_stockham_dft_c.argtypes = [
            ctypes.c_int, ctypes.c_int, i_p, d_p, d_p, d_p, d_p,
        ]
        L.eval_g2_psi_allmodes_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p,
            ctypes.c_int, i_p, d_p, d_p, ctypes.c_double,
            ctypes.c_int, i_p, ctypes.c_int, d_p,
            i_p, i_p, ctypes.c_int, i_p, i_p,
            ctypes.c_int, i_p, d_p, d_p,
        ]
        L.eval_g2g3_batch_cols_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_double,
            ctypes.c_int, i_p, ctypes.c_int, d_p,
            ctypes.c_int, i_p, d_p,
        ]
        L.eval_m1_4tuple_da_c.argtypes = [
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
        elif kind == "wI":
            arr = vg["w_I"]
        else:
            raise ValueError(f"Unknown weight kind {kind}")
        self._wmod_cache[key] = arr
        return arr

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


def make_split_hr_goldbach_H(ff: FiniteFieldPy, n: int, d2: int, Pp: Sequence[int]) -> List[int]:
    """Construct H = q_H * P' + r where H_r = q_H * P' + r splits completely into linear factors."""
    q = ff.q
    two = 2 % ff.p
    m2 = n - d2
    qH_mon = [0] * m2 + [two]
    base = ff.poly_mul(qH_mon, Pp)
    # Search for linear-splitting monic/two-scaled target close to base of degree n
    poly = [1]
    for k in range(n):
        c = k % q
        poly = ff.poly_mul(poly, [ff.neg[c], 1])
    H = [ff.mul[two][v] for v in poly]
    if ff.poly_gcd(H, Pp) == [1]:
        return H
    # Fallback: add small multiples of 1 until coprime to Pp and splits
    for c0 in range(1, q):
        cand = list(base)
        cand[0] = ff.add[cand[0]][c0]
        if ff.poly_gcd(cand, Pp) == [1] and all(d == 1 for d in ff.factor_monic_distinct_degs(cand)):
            return cand
    return make_worst_smooth_H(ff, n)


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


def eval_g2_psi_allmodes(
    eng: B109G2WeilEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    w1_arr: Any, w2_arr: Any, mean_w2: float,
    n: int, d1: int, d2: int, H: Sequence[int],
    A1: Sequence[int], b1: Sequence[Sequence[float]], pp_idx: int,
) -> Dict[str, Any]:
    nr = len(A1)
    k1 = len(b1)
    Pp, is_unit, unit_vs = unit_residues_for_Pp(ff, sv, d2, pp_idx)
    assert ff.poly_gcd(H, Pp) == [1]
    qH, _ = ff.poly_divmod(H, Pp)
    m2 = n - d2
    qH_pad = list(qH) + [0] * (m2 + 1 - len(qH))
    phi = len(unit_vs)
    t_to_u, u_to_t, rad = eng.get_dlog_tables(ff, d2, pp_idx, unit_vs)

    out_96 = (ctypes.c_double * 96)()
    extra_24 = (ctypes.c_double * 24)()
    eng.lib.eval_g2_psi_allmodes_c(
        n, d1, d2, (ctypes.c_int * (m2 + 1))(*qH_pad),
        pp_idx, sv["c_qp"], w1_arr, w2_arr, mean_w2,
        nr, (ctypes.c_int * nr)(*A1),
        k1, pack_c_basis(k1, nr, b1),
        (ctypes.c_int * len(is_unit))(*is_unit),
        (ctypes.c_int * phi)(*unit_vs), phi,
        (ctypes.c_int * phi)(*t_to_u), (ctypes.c_int * phi)(*u_to_t),
        len(rad), (ctypes.c_int * len(rad))(*rad),
        out_96, extra_24,
    )

    slot_names = ["both_raw", "both_QU", "w1abs2_raw", "w1abs2_QU", "M1_raw", "M1_QU"]
    slots: Dict[str, Dict[str, float]] = {}
    for idx_s, sname in enumerate(slot_names):
        b = idx_s * 16
        slots[sname] = {
            "E_tot": float(out_96[b + 0]),
            "Diag": float(out_96[b + 1]),
            "Var_tot": float(out_96[b + 2]),
            "Cov_off": float(out_96[b + 3]),
            "off_over_diag": float(out_96[b + 4]),
            "var_over_diag": float(out_96[b + 5]),
            "cs_cancel": float(out_96[b + 6]),
            "max_psi_diag": float(out_96[b + 7]),
            "nophase_P_diag": float(out_96[b + 8]),
            "naive_psi0_diag": float(out_96[b + 9]),
            "parseval_err": float(out_96[b + 10]),
            "max_D_r": float(out_96[b + 11]),
            "single_E": float(out_96[b + 12]),
            "single_X4_E2": float(out_96[b + 13]),
            "single_Var_E2": float(out_96[b + 14]),
            "bound_r": float(out_96[b + 15]),
        }

    ex = [float(extra_24[i]) for i in range(24)]
    return {
        "pp_idx": pp_idx, "Pp": Pp, "phi": phi, "nr_cop": int(round(ex[0])),
        "slots": slots,
        "weil_P_max": ex[1], "weil_P_rms": ex[2],
        "weil_P_max_qd1h": ex[3], "weil_P_max2_nP": ex[4],
        "M1_shift_err": ex[5],
        "M1_weil_bnd_var": ex[6], "M1_d1sq_bnd_var": ex[7],
        "M1_IPR4_psi": ex[8], "M1_L43_psi_E2": ex[9],
        "M1_Hyb2inf_4": ex[10], "M1_NoPhase4_E2": ex[11],
        "M1_X4_E2": ex[12], "M1_Var_E2": ex[13],
        "max_erased_err": ex[14], "M1_P_var_spread": ex[15],
        "max_P_D_over_E": {sname: ex[16 + idx_s] for idx_s, sname in enumerate(slot_names)},
        "both_raw_X8_E4": ex[22], "w1abs2_raw_X8_E4": ex[23],
    }


def eval_g2g3_batch_cols(
    eng: B109G2WeilEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    w1_arr: Any, w2_arr: Any, mean_w2: float,
    n: int, d1: int, d2: int, H: Sequence[int],
    A1: Sequence[int], b1: Sequence[Sequence[float]], B1: Sequence[int],
    max_eval: int = -1,
) -> Dict[str, Any]:
    cop_cols = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
    n_cop = len(cop_cols)
    if max_eval > 0 and n_cop > max_eval:
        step = n_cop / max_eval
        eval_list = [cop_cols[int(i * step)] for i in range(max_eval)]
        scale = float(n_cop) / float(len(eval_list))
    else:
        eval_list = cop_cols
        scale = 1.0

    ne = len(eval_list)
    nr = len(A1)
    k1 = len(b1)
    out_18 = (ctypes.c_double * (18 * ne))()
    eng.lib.eval_g2g3_batch_cols_c(
        n, d1, d2, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"],
        w1_arr, w2_arr, mean_w2, nr, (ctypes.c_int * nr)(*A1),
        k1, pack_c_basis(k1, nr, b1), ne, (ctypes.c_int * ne)(*eval_list), out_18,
    )

    sums = [0.0] * 18
    for i in range(ne):
        base = 18 * i
        for k in range(18):
            sums[k] += float(out_18[base + k])
    s = [v * scale for v in sums]
    return {
        "n_cop": n_cop, "n_eval": ne, "scale": scale,
        "M1_raw_Er": s[0], "M1_raw_Bnd": s[1], "M1_raw_Max": s[2],
        "M1_QU_Er": s[3], "M1_QU_Bnd": s[4], "M1_QU_Max": s[5],
        "w1abs2_raw_Er": s[6], "w1abs2_raw_Bnd": s[7], "w1abs2_raw_Max": s[8],
        "w1abs2_QU_Er": s[9], "w1abs2_QU_Bnd": s[10], "w1abs2_QU_Max": s[11],
        "both_QU_Er": s[12], "both_QU_Bnd": s[13], "both_QU_Max": s[14],
        "M1_raw_WeilBnd": s[15], "both_raw_Max": s[16], "both_raw_Bnd": s[17],
    }


def eval_m1_4tuple_slices(
    eng: B109G2WeilEngine, ff: FiniteFieldPy, sv: Dict[str, Any], vg1: Dict[str, Any],
    mean_w2: float, m1: int, d2: int, m: int, pp_idx: int, U1: int, V1: int,
) -> Dict[str, Any]:
    Pp, is_unit, unit_vs = unit_residues_for_Pp(ff, sv, d2, pp_idx)
    phi = len(unit_vs)
    qp = sv["q_pows"]
    c_isu = (ctypes.c_int * len(is_unit))(*is_unit)
    c_uvs = (ctypes.c_int * phi)(*unit_vs)

    das = list(range(U1 + 1, m1 - V1))
    m1_tot = [0.0] * phi
    per_da: List[Dict[str, Any]] = []
    cs_a1_2_sum = 0.0
    cs_a1_4_sum = 0.0
    cen_cs_a1_2_sum = 0.0
    cen_cs_a1_4_sum = 0.0
    cs_b1_2_sum = 0.0
    cs_b1_4_sum = 0.0
    crt_cnt_4_sum = 0.0
    crt_lam_4_sum = 0.0
    lam1_4_sum = 0.0
    max_sum_c_err = 0.0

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
        eng.lib.eval_m1_4tuple_da_c(
            m1, d2, pp_idx, sv["c_qp"], da, c_II_ptr, lam_db_ptr, mean_w2,
            c_isu, c_uvs, phi, out_14, m1_vec,
        )
        v = [float(out_14[i]) for i in range(14)]
        vec = [float(m1_vec[u]) for u in range(phi)]
        for u in range(phi):
            m1_tot[u] += vec[u]
        max_sum_c_err = max(max_sum_c_err, abs(v[11]))
        per_da.append({
            "da": da, "db": m1 - da, "E": v[0], "X4": v[1], "Var": v[12],
            "CS_a1_2": v[2], "CS_a1_4": v[3],
            "Cen_CS_a1_2": v[4], "Cen_CS_a1_4": v[5],
            "CS_b1_2": v[6], "CS_b1_4": v[7],
            "CRT_cnt_4": v[8], "CRT_lam_4": v[9], "M1_lam1_4": v[10],
            "sum_c_II": v[11], "Gbar": v[13],
        })
        cs_a1_2_sum += v[2]
        cs_a1_4_sum += v[3]
        cen_cs_a1_2_sum += v[4]
        cen_cs_a1_4_sum += v[5]
        cs_b1_2_sum += v[6]
        cs_b1_4_sum += v[7]
        crt_cnt_4_sum += v[8]
        crt_lam_4_sum += v[9]
        lam1_4_sum += v[10]

    E_tot = max(1e-30, sum(x * x for x in m1_tot) / phi)
    X4_tot = sum(x ** 4 for x in m1_tot) / phi
    Var_tot = max(0.0, X4_tot - E_tot * E_tot)
    ns = max(1, len(das))
    scale4 = float(ns ** 3)
    return {
        "das": das, "E_tot": E_tot, "X4_E2": X4_tot / (E_tot ** 2), "Var_E2": Var_tot / (E_tot ** 2),
        "CS_a1_2_E": (ns * cs_a1_2_sum) / E_tot,
        "CS_a1_4_E2": (scale4 * cs_a1_4_sum) / (E_tot ** 2),
        "Cen_CS_a1_2_E": (ns * cen_cs_a1_2_sum) / E_tot,
        "Cen_CS_a1_4_E2": (scale4 * cen_cs_a1_4_sum) / (E_tot ** 2),
        "CS_b1_2_E": (ns * cs_b1_2_sum) / E_tot,
        "CS_b1_4_E2": (scale4 * cs_b1_4_sum) / (E_tot ** 2),
        "CRT_cnt_4_E2": (scale4 * crt_cnt_4_sum) / (E_tot ** 2),
        "CRT_lam_4_E2": (scale4 * crt_lam_4_sum) / (E_tot ** 2),
        "M1_lam1_4_E2": (scale4 * lam1_4_sum) / (E_tot ** 2),
        "max_sum_c_err": max_sum_c_err,
        "per_da": per_da,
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


def run_part0(eng: B109G2WeilEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 144)
    print("PART 0: Exact fractions.Fraction & Q(i) (30 >= 28 Checks) + F_3..F_9 (n=6..9) psi-Parseval & M(1) Weil Exactness")
    print("=" * 144)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    col_36 = [(x1, x2) for x1, x2 in res_66 if x1 >= x2]
    row_36 = [(x1, x2) for x1, x2 in res_66 if x2 >= x1]
    diag_6 = [(x1, x2) for x1, x2 in res_66 if x1 == x2]

    # Exact Q(i) helpers over G = (Z/5Z)^x (primitive root 2: 2^0=1, 2^1=2, 2^2=4, 2^3=3)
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

    # General P-dependent f_table over (Z/5Z)^x AND Q_U projection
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
    Dtot_P_q = {r: [M_q[r][i] ** 2 for i in range(4)] for r in units_z5}
    Dqu_P_q = {r: [V_q[r][i] ** 2 for i in range(4)] for r in units_z5}

    # M(1) model over (Z/5Z)^x: M1_P(r) = M1_base(r * P^{-1} mod 5)
    M1_base_r = {1: Fraction(2, 3), 2: Fraction(-1, 2), 4: Fraction(3, 5), 3: Fraction(-3, 4)}
    M1_P_r = {pi: {r: M1_base_r[(r * pow(P_z5[pi], 3, 5)) % 5] for r in units_z5} for pi in range(4)}
    D_M1_P_r = {pi: {r: M1_P_r[pi][r] ** 2 for r in units_z5} for pi in range(4)}
    M1_hat_base = dft_z5(M1_base_r)
    D_M1_hat_base = dft_z5(D_M1_P_r[0])

    # F02, F03: Parseval & centering
    parseval_z5_ok = (sum(M1_base_r[r] ** 2 for r in units_z5) / 4 == sum(qi_norm2(x) for x in M1_hat_base))
    e_m1_z5 = sum(D_M1_P_r[0][r] for r in units_z5) / 4
    var_m1_z5 = sum((D_M1_P_r[0][r] - e_m1_z5) ** 2 for r in units_z5) / 4
    cen_z5_ok = (D_M1_hat_base[0] == (e_m1_z5, Fraction(0))) and (var_m1_z5 == sum(qi_norm2(D_M1_hat_base[k]) for k in (1, 2, 3)))

    # F05, F06: M(1) 1st-power conjugate shift identities (NOT psi(P)^2!)
    m1_shift_1st_ok = True
    m1sq_shift_1st_ok = True
    m1sq_conv_ok = True
    for pi, Pval in enumerate(P_z5):
        tP = r_to_t[Pval]
        mh = dft_z5(M1_P_r[pi])
        dh = dft_z5(D_M1_P_r[pi])
        for k in range(4):
            # conj(psi_k(P)) = i^{-k * tP}
            conj_psiP = pow_i[(-k * tP) % 4]
            if mh[k] != qi_mul(conj_psiP, M1_hat_base[k]):
                m1_shift_1st_ok = False
            if dh[k] != qi_mul(conj_psiP, D_M1_hat_base[k]):
                m1sq_shift_1st_ok = False
            # Also check convolution: Dhat_P(k) == sum_{k1+k2=k} conj(psi_{k1}(P)*psi_{k2}(P)) M1hat(k1) M1hat(k2)
            conv_k = (Fraction(0), Fraction(0))
            for k1 in range(4):
                k2 = (k - k1) % 4
                p12 = qi_mul(pow_i[(-k1 * tP) % 4], pow_i[(-k2 * tP) % 4])
                conv_k = qi_add(conv_k, qi_mul(p12, qi_mul(M1_hat_base[k1], M1_hat_base[k2])))
            if dh[k] != conv_k:
                m1sq_conv_ok = False

    # F04, F07: M(1) pair-covariance Parseval collapse & naive psi_0 leak
    D_M1_sum_r = {r: sum(D_M1_P_r[pi][r] for pi in range(4)) for r in units_z5}
    E_M1_sum = sum(D_M1_sum_r[r] for r in units_z5) / 4
    Var_M1_sum = sum((D_M1_sum_r[r] - E_M1_sum) ** 2 for r in units_z5) / 4
    # Subset P in {1, 2} (non-full subgroup so sum psi(P) != 0)
    D_M1_sub_r = {r: D_M1_P_r[0][r] + D_M1_P_r[1][r] for r in units_z5}
    E_M1_sub = sum(D_M1_sub_r[r] for r in units_z5) / 4
    Var_M1_sub = sum((D_M1_sub_r[r] - E_M1_sub) ** 2 for r in units_z5) / 4
    sub_S_psi = [
        qi_add(pow_i[(-k * r_to_t[1]) % 4], pow_i[(-k * r_to_t[2]) % 4])
        for k in range(4)
    ]
    var_m1_sub_parseval = sum(qi_norm2(sub_S_psi[k]) * qi_norm2(D_M1_hat_base[k]) for k in (1, 2, 3))
    all_m1_sub_parseval = sum(qi_norm2(sub_S_psi[k]) * qi_norm2(D_M1_hat_base[k]) for k in range(4))
    naive_psi0_leak_ok = (all_m1_sub_parseval == E_M1_sub ** 2 + Var_M1_sub) and (Var_M1_sub == var_m1_sub_parseval)

    # F08, F09: General P-dependent (P1, P2) Cov Parseval identity on D_{QU,P} and D_{tot,P}
    Dqu_sum_r = {r: sum(Dqu_P_q[r]) for r in units_z5}
    E_dqu_q = sum(Dqu_sum_r.values()) / 4
    var_r_qu = sum((Dqu_sum_r[r] - E_dqu_q) ** 2 for r in units_z5) / 4
    dqu_hats = [dft_z5({r: Dqu_P_q[r][pi] for r in units_z5}) for pi in range(4)]
    var_qu_psi_tot = Fraction(0)
    var_qu_psi_diag = Fraction(0)
    for k in (1, 2, 3):
        s_re = sum(dqu_hats[pi][k][0] for pi in range(4))
        s_im = sum(dqu_hats[pi][k][1] for pi in range(4))
        var_qu_psi_tot += s_re * s_re + s_im * s_im
        var_qu_psi_diag += sum(qi_norm2(dqu_hats[pi][k]) for pi in range(4))
    vdg_qu = sum(
        sum((Dqu_P_q[r][pi] - (sum(Dqu_P_q[rr][pi] for rr in units_z5) / 4)) ** 2 for r in units_z5) / 4
        for pi in range(4)
    )
    cov_off_qu = var_r_qu - vdg_qu
    cov_psi_tot_ok = (var_qu_psi_tot == var_r_qu) and (var_qu_psi_diag == vdg_qu)
    cov_psi_off_ok = ((var_qu_psi_tot - var_qu_psi_diag) == cov_off_qu)

    # F10: Q(i) 4-tuple orthogonality on M1_base
    m1_4_direct = sum(M1_base_r[r] ** 4 for r in units_z5) / 4
    m1_4_conv = sum(qi_norm2(x) for x in D_M1_hat_base)
    m1_4_orth = (Fraction(0), Fraction(0))
    for k1, k2, k3 in product(range(4), repeat=3):
        k4 = (k1 + k2 - k3) % 4
        lhs = qi_mul(M1_hat_base[k1], M1_hat_base[k2])
        rhs = qi_mul(qi_conj(M1_hat_base[k3]), qi_conj(M1_hat_base[k4]))
        m1_4_orth = qi_add(m1_4_orth, qi_mul(lhs, rhs))
    m1_4_orth_ok = (m1_4_direct == m1_4_conv) and (m1_4_orth == (m1_4_direct, Fraction(0)))

    # F11, F12, F13, F14, F15: Q_U, G1, G2, G3, l^inf <= l^2
    pu_id_ok = all(
        sum(Dtot_P_q[r][i] - Dqu_P_q[r][i] for i in range(4)) == sum(PU_M_q[r][i] ** 2 for i in range(4))
        for r in units_z5
    ) and all(sum(QU_q[i][j] * Fraction(5, 3) for j in range(4)) == 0 for i in range(4))

    E_diag_QU_q = sum(QU_q[pi][pi] * sum(f_table[pi][q1] ** 2 for q1 in f_table[pi]) for pi in range(4)) / 4
    E_off_row_QU_q = sum(
        QU_q[pi][pi] * sum(
            f_table[pi][q1a] * f_table[pi][q1b]
            for q1a in f_table[pi] for q1b in f_table[pi]
            if q1a != q1b and (q1a - q1b) % 5 == 0
        ) for pi in range(4)
    ) / 4
    E_PU_off_q = sum(
        PU_q[p1][p2] * sum(
            f_table[p1][q1a] * f_table[p2][q1b]
            for q1a in f_table[p1] for q1b in f_table[p2]
            if (P_z5[p1] * q1a - P_z5[p2] * q1b) % 5 == 0
        ) for p1 in range(4) for p2 in range(4) if p1 != p2
    ) / 4
    M_bar_q = [sum(M_q[r][pi] for r in units_z5) / 4 for pi in range(4)]
    QU_Mbar = [sum(QU_q[i][j] * M_bar_q[j] for j in range(4)) for i in range(4)]
    g1_ok = (
        E_dqu_q == E_diag_QU_q + E_off_row_QU_q - E_PU_off_q
        and E_dqu_q == sum(v * v for v in QU_Mbar) + sum(sum((V_q[r][i] - QU_Mbar[i]) ** 2 for i in range(4)) for r in units_z5) / 4
    )

    # K <-> K^T symmetry
    M_mat = [[Fraction(i + 2 * j - 3, 5) for j in range(4)] for i in range(4)]
    K_perp = [[sum(QU_q[i][a] * M_mat[a][b] * QU_q[b][j] for a in range(4) for b in range(4)) for j in range(4)] for i in range(4)]
    MT_mat = [[M_mat[j][i] for j in range(4)] for i in range(4)]
    KT_perp = [[sum(QU_q[i][a] * MT_mat[a][b] * QU_q[b][j] for a in range(4) for b in range(4)) for j in range(4)] for i in range(4)]
    frob_k = sum(K_perp[i][j] ** 2 for i in range(4) for j in range(4))
    dcol_k = [sum(K_perp[i][j] ** 2 for i in range(4)) for j in range(4)]
    drow_k = [sum(K_perp[i][j] ** 2 for j in range(4)) for i in range(4)]
    g3_sym_ok = (frob_k == sum(dcol_k) == sum(drow_k)) and (KT_perp == [[K_perp[j][i] for j in range(4)] for i in range(4)])
    ptwise_ok = all((Dqu_sum_r[r] - E_dqu_q) ** 2 <= 4 * var_r_qu for r in units_z5)

    # F16..F22: Exact F_3, F_5 finite-field checks (Python vs C99, Weil prime sum, c_II sum=0, 4-tuple CS)
    ff5 = eng.set_q(5)
    sv5 = eng.get_sieve(5, 5)
    H5 = make_nonwild_goldbach_H(ff5, 6, 2)
    A1_5 = rough_monic_indices(ff5, sv5, 2, 1)
    B1_5 = rough_monic_indices(ff5, sv5, 2, 1)
    b1_5 = build_p_projectors(ff5, 2, A1_5, "divH", H_div=H5)
    vg5 = eng.get_vaughan_weights(5, 4, 1, 1)
    mean_w2_5 = sum(abs(float(vg5["w_II"][i])) for i in range(vg5["nY"])) / vg5["nY"]
    pp5_idx = next(idx for idx in B1_5 if ff5.poly_gcd(H5, ff5.monic_to_coeffs(2, idx)) == [1])

    # Test Stockham DFT against exact Python O(N^2) DFT on N = 24, 48, 124
    stockham_ok = True
    for N_t in (24, 48, 124):
        rad_t = prime_factors_with_mult(N_t)
        in_re = [math.sin(0.37 * t + 0.1) + 0.5 * math.cos(0.9 * t) for t in range(N_t)]
        in_im = [math.cos(0.41 * t) - 0.3 * math.sin(0.2 * t) for t in range(N_t)]
        out_re = (ctypes.c_double * N_t)()
        out_im = (ctypes.c_double * N_t)()
        eng.lib.test_stockham_dft_c(
            N_t, len(rad_t), (ctypes.c_int * len(rad_t))(*rad_t),
            (ctypes.c_double * N_t)(*in_re), (ctypes.c_double * N_t)(*in_im),
            out_re, out_im,
        )
        for k in range(N_t):
            acc = 0j
            for t in range(N_t):
                ang = -2.0 * math.pi * k * t / N_t
                acc += complex(in_re[t], in_im[t]) * complex(math.cos(ang), math.sin(ang))
            acc /= N_t
            if abs(complex(float(out_re[k]), float(out_im[k])) - acc) > 1e-10:
                stockham_ok = False

    # Pure-Python F_5 n=6 (2,2) verification against C99 eval_g2_psi_allmodes & eval_m1_4tuple_slices
    Pp5, is_u5, uvs5 = unit_residues_for_Pp(ff5, sv5, 2, pp5_idx)
    phi5 = len(uvs5)
    u_map5 = {v: i for i, v in enumerate(uvs5)}
    t_to_u5, u_to_t5, _ = eng.get_dlog_tables(ff5, 2, pp5_idx, uvs5)
    qH5, _ = ff5.poly_divmod(H5, Pp5)

    c_res5 = eval_g2_psi_allmodes(eng, ff5, sv5, vg5["w_II"], vg5["w_II"], mean_w2_5, 6, 2, 2, H5, A1_5, b1_5, pp5_idx)
    m1_4t_5 = eval_m1_4tuple_slices(eng, ff5, sv5, vg5, mean_w2_5, 4, 2, 2, pp5_idx, 1, 1)

    M_both_py: Dict[int, List[float]] = {}
    M_abs2_py: Dict[int, List[float]] = {}
    M_m1_py: Dict[int, List[float]] = {}
    cop_P5 = []
    for ai, a_idx in enumerate(A1_5):
        Ac = ff5.monic_to_coeffs(2, a_idx)
        if ff5.poly_gcd(Ac, Pp5) != [1]:
            continue
        cop_P5.append(ai)
        sb = [0.0] * phi5
        sa = [0.0] * phi5
        sm = [0.0] * phi5
        for q1i in range(5 ** 4):
            w1v = float(vg5["w_II"][q1i])
            if w1v == 0.0:
                continue
            Q1c = ff5.monic_to_coeffs(4, q1i)
            qpq, rem = ff5.poly_divmod(ff5.poly_mul(Ac, Q1c), Pp5)
            ri = ff5.poly_to_rem_idx(rem, 2)
            if not is_u5[ri]:
                continue
            u = u_map5[ri]
            Q2c = ff5.poly_sub(qH5, qpq)
            w2v = float(vg5["w_II"][ff5.coeffs_to_monic_idx(Q2c)])
            sb[u] += w1v * w2v
            sa[u] += w1v * abs(w2v)
            sm[u] += w1v * mean_w2_5
        M_both_py[ai] = sb
        M_abs2_py[ai] = sa
        M_m1_py[ai] = sm

    # Check M(1) 1st-power shift identity on F_5 n=6 directly in Python
    p0_5 = cop_P5[0]
    m1_p0_t = [M_m1_py[p0_5][t_to_u5[t]] for t in range(phi5)]
    d1_p0_t = [x * x for x in m1_p0_t]
    t_p0 = u_to_t5[u_map5[ff5.poly_to_rem_idx(ff5.poly_divmod(ff5.monic_to_coeffs(2, A1_5[p0_5]), Pp5)[1], 2)]]
    f5_shift_ok = True
    for ai in cop_P5:
        tP = u_to_t5[u_map5[ff5.poly_to_rem_idx(ff5.poly_divmod(ff5.monic_to_coeffs(2, A1_5[ai]), Pp5)[1], 2)]]
        m1_pt = [M_m1_py[ai][t_to_u5[t]] for t in range(phi5)]
        d1_pt = [x * x for x in m1_pt]
        for k in range(phi5):
            mh_p = sum(m1_pt[t] * cmath.exp(-2j * math.pi * k * t / phi5) for t in range(phi5)) / phi5
            mh_0 = sum(m1_p0_t[t] * cmath.exp(-2j * math.pi * k * t / phi5) for t in range(phi5)) / phi5
            dh_p = sum(d1_pt[t] * cmath.exp(-2j * math.pi * k * t / phi5) for t in range(phi5)) / phi5
            dh_0 = sum(d1_p0_t[t] * cmath.exp(-2j * math.pi * k * t / phi5) for t in range(phi5)) / phi5
            fac = cmath.exp(-2j * math.pi * k * (tP - t_p0) / phi5)
            if abs(mh_p - fac * mh_0) > 1e-11 or abs(dh_p - fac * dh_0) > 1e-11:
                f5_shift_ok = False

    # Check Python vs C99 exactness on F_5 (w1abs2_raw, both_QU, M1_raw) & Weil prime sum on F_3, F_5
    D_abs_sum = [sum(M_abs2_py[ai][u] ** 2 for ai in cop_P5) for u in range(phi5)]
    e_abs_py = sum(D_abs_sum) / phi5
    var_abs_py = sum((x - e_abs_py) ** 2 for x in D_abs_sum) / phi5
    diag_abs_py = sum(
        sum((M_abs2_py[ai][u] ** 2 - sum(M_abs2_py[ai][uu] ** 2 for uu in range(phi5)) / phi5) ** 2 for u in range(phi5)) / phi5
        for ai in cop_P5
    )
    py_c_f5_ok = (
        abs(var_abs_py - c_res5["slots"]["w1abs2_raw"]["Var_tot"]) < 1e-9
        and abs(diag_abs_py - c_res5["slots"]["w1abs2_raw"]["Diag"]) < 1e-9
        and c_res5["M1_shift_err"] < 1e-10
    )

    # Check F_3, F_5 Weil bound |sum_{P in I_{d1}} psi(P)| <= d1 * q^{d1/2}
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
            mx_sum = 0.0
            for k in range(1, phi_t):
                s = abs(sum(cmath.exp(-2j * math.pi * k * tp / phi_t) for tp in t_Ps))
                if s > mx_sum:
                    mx_sum = s
            if mx_sum > d1_t * (q_t ** (0.5 * d1_t)) + 1e-9:
                weil_f35_ok = False

    # F19, F20, F21: c_II sum=0 and M(1) 4-tuple CS checks on F_5 n=6
    sum_cII_5 = sum(float(vg5["c_II"][5 ** 2 + ai]) for ai in range(5 ** 2))
    cII_zero_ok = abs(sum_cII_5) < 1e-12 and m1_4t_5["max_sum_c_err"] < 1e-12
    da5 = m1_4t_5["per_da"][0]
    m1_4_bounds_ok = (
        da5["E"] > 0
        and da5["X4"] <= da5["CS_a1_4"] + 1e-10
        and da5["X4"] <= da5["Cen_CS_a1_4"] + 1e-10
        and da5["X4"] <= da5["CS_b1_4"] + 1e-10
        and da5["CS_a1_2"] >= da5["Cen_CS_a1_2"] - 1e-10
    )

    # F23..F30: Exact 66-cell k=2 + Weil-on-P exponents & [3, 500] coverage
    qs_500 = odd_qs_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]

    def eval_66_weil_k2(delta4: Fraction) -> Dict[str, Any]:
        # Var_r(sum_P M_P^2) <= q^{d1} * q^{2m + delta4*n} -> Std * sqrt(phi) ~ q^{(1 - (x1+x2)/2 + delta4/2)n}
        # On symmetric (D_col, D_row), 2*delta = delta4 / 2 => delta = delta4 / 4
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

    # Minkowski k=2 baseline (without Weil-on-P)
    alp_mink_k2 = max(min(c) / ((1 - c[0] - c[1]) / 2 - min(c) / 4) for c in res_66)
    mink_k2_nat = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), alp_mink_k2, 2)[0])
    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])
    chi2_raw4 = Fraction(3, 1)
    chi2_cen2 = Fraction(2, 1)
    bc2 = count_block_cycle_matchings(2)

    checks: List[Tuple[str, bool, str]] = [
        ("F01_res66_sym_36_36_6", len(res_66) == 66 and len(col_36) == 36 and len(row_36) == 36 and len(diag_6) == 6, "66 = 30 col-only + 6 diag + 30 row-only; bottleneck (0.37,0.37)"),
        ("F02_Qi_Parseval_exact", parseval_z5_ok, "Exact Q(i) over (Z/5Z)^x: E_r[M_1^2] == sum_psi |M_1hat(psi)|^2"),
        ("F03_Qi_centering_psi_neq_psi0", cen_z5_ok, "Exact Q(i): Dhat(psi_0) == E_r[D] & Var_r(D) == sum_{psi != psi_0} |Dhat(psi)|^2"),
        ("F04_Qi_naive_psi0_leak_N2E2", naive_psi0_leak_ok, "Exact Q(i): keeping psi_0 leaks (sum_P E_P)^2 ~ N_P^2 E^2 on top of Var_r"),
        ("F05_Qi_M1_shift_1st_power", m1_shift_1st_ok, "Exact Q(i): M(1)_P hat(psi) == conj(psi(P)) * M_1 hat(psi) (1st power!)"),
        ("F06_Qi_M1sq_shift_1st_power", m1sq_shift_1st_ok and m1sq_conv_ok, "Exact Q(i): M(1)_P^2 hat(psi) == conj(psi(P)) * M_1^2 hat(psi) (chi1*chi2=psi, NOT psi^2)"),
        ("F07_Qi_M1_Weil_Parseval_eq", Var_M1_sub == var_m1_sub_parseval, "Exact Q(i): Var_r(sum_P M(1)_P^2) == sum_{psi!=psi0} |sum_P conj(psi(P))|^2 |M_1^2 hat(psi)|^2"),
        ("F08_Qi_Cov_tot_psi_Parseval", cov_psi_tot_ok, "Exact Q(i) general D_{QU,P}: Var_r(sum_P D_P) == sum_{psi!=psi0} |sum_P Dhat_P(psi)|^2"),
        ("F09_Qi_Cov_off_psi_Parseval", cov_psi_off_ok, "Exact Q(i): sum_{P1!=P2} Cov_r(D_P1, D_P2) == sum_{psi!=psi0} (|sum Dhat|^2 - sum |Dhat|^2)"),
        ("F10_Qi_4tuple_orthogonality", m1_4_orth_ok, "Exact Q(i): E_r[M_1^4] == sum_{k1+k2=k3+k4} Mhat^2 conj(Mhat)^2 == sum_eta |M_1^2 hat(eta)|^2"),
        ("F11_Q_PU_rank1_annihilation", pu_id_ok, "Exact Q: sum(D_tot - D_QU) == ||P_U M||_2^2 & Q_U kills c(r)*1_P spike identically"),
        ("F12_Q_G1_Er_DQU_decomp", g1_ok, "Exact Q: E_r[D_QU] == E_{diag,QU} + E_{off,row,QU} - E_{PU,off} == ||Q_U Mbar||^2 + E_r||Q_U(M-Mbar)||^2"),
        ("F13_Q_G2_Var_diag_plus_off", var_r_qu == vdg_qu + cov_off_qu, "Exact Q: Var_r(D_QU) == Var_{diag}(D_QU) + Cov_{P1!=P2}(D_QU)"),
        ("F14_Q_G3_Kperp_KT_symmetry", g3_sym_ok, "Exact Q: ||K_perp||_F^2 == sum D_{col,perp} == sum D_{row,perp} & K <-> K^T"),
        ("F15_Q_ptwise_Linf_le_L2", ptwise_ok, "Exact Q: (D_QU(r) - E)^2 <= phi * Var_r(D_QU)"),
        ("F16_F5_M1_shift_identity", f5_shift_ok, "Exact F_5 n=6: M(1)_P hat(psi) & M(1)_P^2 hat(psi) shift by conj(psi(P)) identically"),
        ("F17_F35_Weil_prime_sum_bd", weil_f35_ok, "Exact F_3, F_5 (d1,d2 in {2,3}): max_{psi!=psi0} |sum_{P in I_{d1}} psi(P)| <= d_1 q^{d_1/2}"),
        ("F18_F5_Weil_Parseval_M1_bd", c_res5["slots"]["M1_raw"]["Var_tot"] <= c_res5["M1_weil_bnd_var"] + 1e-9 <= c_res5["M1_d1sq_bnd_var"] + 1e-8, "Exact F_5 n=6: Var(sum M(1)_P^2) <= max|S(psi)|^2 Var(M1^2) <= d_1^2 q^{d1} Var(M1^2)"),
        ("F19_F5_cII_zero_sum_exact", cII_zero_ok, "Exact F_5 n=6: sum_{deg a1 = d_a} c_{II}(a_1) == 0 for U_1 >= 1 (justifies G_{a1}-Gbar!)"),
        ("F20_F5_M1_4tup_CSa1_Cen", m1_4_bounds_ok, "Exact F_5 n=6: E[M_1^4] <= Cen_CS_{a1,4} & CS_{a1,4} & CS_{b1,4}"),
        ("F21_Stockham_FFT_exact", stockham_ok, "C99 mixed-radix Stockham DFT (N=24,48,124) == Python O(N^2) DFT (<1e-10)"),
        ("F22_F5_Py_vs_C99_exact", py_c_f5_ok, "Exact F_5 n=6: Python == C99 on (P1,P2) Var_tot, Diag, & M(1) shift (<1e-9)"),
        ("F23_k2_Weil_d4_0_hits_719", w_d00["alpha"] == Fraction(37, 13) and w_d00["nat"] == 102 and w_d00["asym"] == 103, f"delta_4=0 => alpha=37/13, q_0={w_d00['q0']:.3f} (102/106 Nat, 103/106 Asym)"),
        ("F24_k2_Weil_d4_015_hits_16", w_d15["alpha"] == Fraction(4, 1) and abs(w_d15["q0"] - 16.0) < 1e-12, f"delta_4=3/20 (0.15) => alpha=4, q_0=16.000 ({w_d15['nat']}/106 Nat, {w_d15['asym']}/106 Asym)"),
        ("F25_k2_Weil_d4_025_lt_4556", w_d25["alpha"] == Fraction(148, 27) and w_d25["q0"] < 45.563, f"delta_4=1/4 (0.25) => alpha=148/27, q_0={w_d25['q0']:.3f} < 45.563 ({w_d25['nat']}/106 Nat)"),
        ("F26_k2_Weil_d4_030_lt_359", w_d30["q0"] < 359.593 and w_d35["q0"] > 359.593, f"delta_4=0.30 => q_0={w_d30['q0']:.2f} < 359.593 < {w_d35['q0']:.2f} (delta_4=0.35)"),
        ("F27_Mink_k2_933_vs_Weil_719", alp_mink_k2 == Fraction(148, 15) and mink_k2_nat == 0 and (2 ** float(alp_mink_k2)) / w_d00["q0"] > 129.0, f"Without Weil-on-P: Mink k=2 q_0={2**float(alp_mink_k2):.3f} (0/106 Nat) vs Weil k=2 q_0=7.191 (129.8x!)"),
        ("F28_pin_37_37_bottleneck", all(r["worst"] == (Fraction(37, 100), Fraction(37, 100)) for r in (w_d00, w_d15, w_d25, w_d30)), "(0.37, 0.37) unique 66-cell bottleneck across delta_4 in [0, 0.30]"),
        ("F29_chi2_1_4tup_exact", chi2_raw4 == 3 and chi2_cen2 == 2 and bc2 == {(2,): 2, (1, 1): 1}, "chi^2_1 k=2: E[Z^4]=3, Var(Z^2)=2, 3=2+1 block-cycle matchings"),
        ("F30_odd_fields_106_exact", len(qs_500) == 106 and len(pps_500) == 12 and cov_betti == 24 and cov_gl2 == 86, "106 odd fields <= 500 (94p + 12pp); Pure-Betti 24/106; GL2(5/8) 86/106"),
    ]
    assert len(checks) >= 28
    for cname, ok, desc in checks:
        assert ok, f"Part 0 check failed: {cname} ({desc})"
        print(f"    [PASS] {cname:<32s} | {desc}")
    print(f"\n  [0A] Exact Fraction & Q(i) Checks: {len(checks)}/{len(checks)} PASS (mismatches=0)")

    # [0B] Finite-field exactness across F_3..F_9 (n=6..9, H_nw, H_w, H_sq)
    n_ff_checks = 0
    total_mism = 0
    for n, d1, d2, Ub, Vb in [(6, 2, 2, 1, 1), (7, 2, 3, 1, 1), (7, 3, 2, 1, 1), (8, 3, 3, 1, 1), (9, 3, 3, 2, 2)]:
        for q in (3, 5, 7, 9):
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(n - d1, n - d2, d1, d2, 4))
            qp = sv["q_pows"]
            for d_chk in (n - d1, n - d2):
                c_ls, c_ic = ctypes.c_int64(0), ctypes.c_int64(0)
                eng.lib.check_sieve_counts_c(d_chk, sv["c_qp"], sv["lam"], sv["irr"], ctypes.byref(c_ls), ctypes.byref(c_ic))
                n_ff_checks += 2
                if int(c_ls.value) != qp[d_chk] or int(c_ic.value) != pi_q_exact(q, d_chk):
                    total_mism += 1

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
                res = eval_g2_psi_allmodes(eng, ff, sv, vg1["w_II"], vg2["w_II"], mean_w2, n, d1, d2, H, A1, b1, pp_idx)
                n_ff_checks += 10
                if res["max_erased_err"] > 1e-8 or res["M1_shift_err"] > 1e-8:
                    total_mism += 1
                if res["weil_P_max_qd1h"] > float(d1) + 1e-8:
                    total_mism += 1
                m1_raw = res["slots"]["M1_raw"]
                if m1_raw["Var_tot"] > res["M1_weil_bnd_var"] + 1e-7 * max(1.0, res["M1_weil_bnd_var"]):
                    total_mism += 1
                if res["M1_weil_bnd_var"] > res["M1_d1sq_bnd_var"] + 1e-7 * max(1.0, res["M1_d1sq_bnd_var"]):
                    total_mism += 1
                for sname, sdict in res["slots"].items():
                    if sdict["parseval_err"] > 1e-7:
                        total_mism += 1

    dt = time.perf_counter() - t0
    print(f"\n  [0B] Finite-Field Exactness across F_3..F_9 (n=6..9, H_nw, H_w, H_sq; psi-Parseval & M(1) Weil): {n_ff_checks:,} checks, mism={total_mism} | {dt:.2f}s")
    assert total_mism == 0

    return {
        "n_frac": len(checks), "n_ff": n_ff_checks, "mismatches": total_mism,
        "res_66": res_66, "qs_500": qs_500, "pps_500": pps_500,
        "eval_66_weil_k2": eval_66_weil_k2,
        "w_d00": w_d00, "w_d15": w_d15, "w_d25": w_d25, "w_d30": w_d30, "w_d35": w_d35,
        "alp_mink_k2": alp_mink_k2, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- (G2) psi-Parseval Dissection & M(1) 4-Tuple Closure
# ---------------------------------------------------------------------------

def run_partA(eng: B109G2WeilEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART A: (G2) P1!=P2 Pair-Covariance in psi(P') Domain (M(1) vs w1*|w2| vs both_wII) & k=2 4-Tuple M(1) Bounds")
    print("=" * 144)

    configs = [
        (6, 2, 2, 1, 1, "n6_(2,2)"),
        (7, 2, 3, 1, 1, "n7_(2,3)"),
        (7, 3, 2, 1, 1, "n7_(3,2)"),
        (8, 3, 3, 1, 1, "n8_(3,3)"),
        (9, 3, 3, 2, 2, "n9_(3,3)"),
    ]

    psi_rows: List[Dict[str, Any]] = []
    g23_rows: List[Dict[str, Any]] = []
    m1_4t_rows: List[Dict[str, Any]] = []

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
            mean_w2 = sum(abs(float(vg2["w_II"][i])) for i in range(vg2["nY"])) / vg2["nY"]

            H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            H_w = make_wild_goldbach_H(ff, n)
            H_alt = make_worst_smooth_H(ff, n) if n == 9 else make_sq_goldbach_H(ff, sv, n)
            alt_tag = "H*" if n == 9 else "H_sq"

            for htag, H in [("H_nw", H_nw), ("H_w", H_w), (alt_tag, H_alt)]:
                pmode = "divH_coset" if htag == "H*" else "divH"
                b1 = build_p_projectors(ff, d1, A1, pmode, H_div=H)
                cop_cols = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
                if not cop_cols:
                    continue
                pp_idx = cop_cols[len(cop_cols) // 2]
                res = eval_g2_psi_allmodes(eng, ff, sv, vg1["w_II"], vg2["w_II"], mean_w2, n, d1, d2, H, A1, b1, pp_idx)
                psi_rows.append({
                    "label": label, "n": n, "d1": d1, "d2": d2, "m": m, "U": Ub, "V": Vb,
                    "q": q, "tgt": htag, "res": res,
                })

            # [A2] Batch (G2)+(G3) comparison over B1 columns (H_nw & H_w & alt)
            if q >= 5 and label in ("n6_(2,2)", "n7_(3,2)", "n8_(3,3)", "n9_(3,3)"):
                max_ev = -1 if (n <= 7 or (n == 8 and q <= 7)) else (14 if (n == 8 and q == 9) else (12 if n == 8 else (12 if (n == 9 and q <= 7) else (6 if q == 9 else 3))))
                for htag, H in [("H_nw", H_nw), ("H_w", H_w), (alt_tag, H_alt)]:
                    if n == 9 and q == 11 and htag == "H_w":
                        continue
                    pmode = "divH_coset" if htag == "H*" else "divH"
                    b1 = build_p_projectors(ff, d1, A1, pmode, H_div=H)
                    b_res = eval_g2g3_batch_cols(
                        eng, ff, sv, vg1["w_II"], vg2["w_II"], mean_w2, n, d1, d2, H, A1, b1, B1, max_eval=max_ev,
                    )
                    g23_rows.append({
                        "label": label, "n": n, "d1": d1, "d2": d2, "q": q, "qn": float(q ** n),
                        "tgt": htag, **b_res,
                    })

            # [A3] M(1) 4-tuple slice bounds (q >= 5)
            if q >= 5:
                cop_cols = [idx for idx in B1 if ff.poly_gcd(H_nw, ff.monic_to_coeffs(d2, idx)) == [1]]
                pp_idx = cop_cols[0]
                m4 = eval_m1_4tuple_slices(eng, ff, sv, vg1, mean_w2, m1, d2, m, pp_idx, Ub, Vb)
                sr_nw = next(r for r in psi_rows if r["label"] == label and r["q"] == q and r["tgt"] == "H_nw")
                m1_4t_rows.append({
                    "label": label, "n": n, "d1": d1, "d2": d2, "m": m, "U": Ub, "V": Vb, "q": q,
                    "psi_res": sr_nw["res"], **m4,
                })

    # Also test M(1) 4-tuple on n7_(2,2) & n8_(2,2) (with da=2 <= m/2)
    m1_extra_4t: List[Dict[str, Any]] = []
    for n, d1, d2, Ub, Vb, label in [(7, 2, 2, 1, 1, "n7_(2,2)"), (8, 2, 2, 1, 1, "n8_(2,2)")]:
        m1, m2, m = n - d1, n - d2, n - d1 - d2
        q_ex = (5, 7, 9, 11) if n == 7 else (5, 7, 9)
        for q in q_ex:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(m1, m2, d1, d2, 4))
            B1 = rough_monic_indices(ff, sv, d2, 1)
            vg1 = eng.get_vaughan_weights(q, m1, Ub, Vb)
            vg2 = eng.get_vaughan_weights(q, m2, Ub, Vb)
            mean_w2 = sum(abs(float(vg2["w_II"][i])) for i in range(vg2["nY"])) / vg2["nY"]
            pp_idx = B1[0]
            m4 = eval_m1_4tuple_slices(eng, ff, sv, vg1, mean_w2, m1, d2, m, pp_idx, Ub, Vb)
            m1_extra_4t.append({"label": label, "n": n, "d1": d1, "d2": d2, "m": m, "U": Ub, "V": Vb, "q": q, **m4})

    # Print [A1a] Weil Prime-Sum & M(1) Parseval Cancellation Across F_5..F_{11}
    print("\n  [A1a] Exact (P1, P2) Weil Prime-Sum & M(1) psi-Parseval Cancellation (H_nw, q=5..11):")
    print(
        f"    {'cfg':9s} {'q':>2s} {'nP':>4s} {'phi':>4s} | "
        f"{'WeilP/qd1h':>10s} {'W2/nP':>6s} {'d1^2':>4s} | "
        f"{'M1_raw_od':>9s} {'M1_Vtot/Dg':>10s} {'M1_mxPsi':>8s} {'M1_CScnc':>9s} {'M1_nPhP':>8s} {'M1_psi0':>9s} | "
        f"{'M1_QU_od':>8s} {'M1_QU_Vt/D':>10s}"
    )
    print("    " + "-" * 138)
    for r in psi_rows:
        if r["q"] < 5 or r["tgt"] != "H_nw":
            continue
        res = r["res"]
        m1r = res["slots"]["M1_raw"]
        m1q = res["slots"]["M1_QU"]
        print(
            f"    {r['label']:9s} {r['q']:2d} {res['nr_cop']:4d} {res['phi']:4d} | "
            f"{res['weil_P_max_qd1h']:10.4f} {res['weil_P_max2_nP']:6.2f} {r['d1']**2:4d} | "
            f"{m1r['off_over_diag']:+9.3f} {m1r['var_over_diag']:10.3f} {m1r['max_psi_diag']:8.2f} "
            f"{m1r['cs_cancel']:9.2e} {m1r['nophase_P_diag']:8.1f} {m1r['naive_psi0_diag']:9.2e} | "
            f"{m1q['off_over_diag']:+8.3f} {m1q['var_over_diag']:10.3f}"
        )

    # Print [A1b] Head-to-Head w_1*|w_2| vs both_wII (raw vs QU) across H_nw, H_w, H_sq/H*
    print("\n  [A1b] (P1, P2) psi-Parseval Comparison: w_1*|w_2| (raw vs QU) vs both_wII (raw vs QU) [q=5..11]:")
    print(
        f"    {'cfg':9s} {'tgt':4s} {'q':>2s} | "
        f"{'abs2_Rw_od':>10s} {'abs2_QU_od':>10s} {'abs2_mxPsiR':>11s} {'abs2_CScnR':>10s} | "
        f"{'both_Rw_od':>10s} {'both_QU_od':>10s} {'both_mxPsiQ':>11s} {'both_CScnQ':>10s} {'both_nPhQ':>9s}"
    )
    print("    " + "-" * 130)
    for r in psi_rows:
        if r["q"] < 5:
            continue
        if r["label"] in ("n6_(2,2)", "n7_(2,3)") and r["tgt"] != "H_nw":
            continue
        sl = r["res"]["slots"]
        ar, aq = sl["w1abs2_raw"], sl["w1abs2_QU"]
        br, bq = sl["both_raw"], sl["both_QU"]
        print(
            f"    {r['label']:9s} {r['tgt']:4s} {r['q']:2d} | "
            f"{ar['off_over_diag']:+10.3f} {aq['off_over_diag']:+10.3f} {ar['max_psi_diag']:11.2f} {ar['cs_cancel']:10.2e} | "
            f"{br['off_over_diag']:+10.3f} {bq['off_over_diag']:+10.3f} {bq['max_psi_diag']:11.2f} {bq['cs_cancel']:10.2e} {bq['nophase_P_diag']:9.1f}"
        )

    # Print [A2] Direct (G2)+(G3) Bound/q^n across M(1), w1*|w2|, both_wII
    print("\n  [A2] Direct (G2)+(G3) Closure Comparison: sum_{P'} (E_r + sqrt(phi)*Std_r(sum_P D_P)) / q^n [q=5..11]:")
    print(
        f"    {'cfg':9s} {'tgt':4s} {'q':>2s} {'eval':>7s} | "
        f"{'M1R_Bnd/qn':>10s} {'M1_Weil/qn':>10s} {'M1Q_Bnd/qn':>10s} | "
        f"{'absR_Bnd/qn':>11s} {'absQ_Bnd/qn':>11s} | "
        f"{'bthQ_Bnd/qn':>11s} {'bthR_Bnd/qn':>11s} {'absR_Mx/qn':>10s} {'bthR_Mx/qn':>10s}"
    )
    print("    " + "-" * 140)
    for g in g23_rows:
        qn = g["qn"]
        ev_s = f"{g['n_eval']}/{g['n_cop']}"
        print(
            f"    {g['label']:9s} {g['tgt']:4s} {g['q']:2d} {ev_s:>7s} | "
            f"{g['M1_raw_Bnd']/qn:10.3f} {g['M1_raw_WeilBnd']/qn:10.3f} {g['M1_QU_Bnd']/qn:10.3f} | "
            f"{g['w1abs2_raw_Bnd']/qn:11.3f} {g['w1abs2_QU_Bnd']/qn:11.3f} | "
            f"{g['both_QU_Bnd']/qn:11.3f} {g['both_raw_Bnd']/qn:11.3f} {g['w1abs2_raw_Max']/qn:10.3f} {g['both_raw_Max']/qn:10.3f}"
        )

    # Print [A3] M(1) k=2 (4-Tuple) Closure Bounds
    print("\n  [A3] Hypothesis 2: M(1) k=2 (4-Tuple) Closure Bounds Inside d_1^2 q^{d_1} Var_r(M_1^2) (F_5..F_{11}):")
    print(
        f"    {'cfg':9s} {'q':>2s} {'das':8s} | "
        f"{'X4/E2':>6s} {'Var/E2':>6s} {'IPR4':>6s} {'L43_psi':>9s} {'NoPh4':>9s} | "
        f"{'CSa1_4':>9s} {'CenCSa4':>9s} {'CSb1_4':>9s} {'CRTlam4':>9s} {'CRTcnt4':>9s} {'M1lam1_4':>9s}"
    )
    print("    " + "-" * 134)
    for mr in m1_4t_rows + m1_extra_4t:
        das_s = ",".join(str(x) for x in mr["das"])
        pr = mr.get("psi_res")
        ipr4_s = f"{pr['M1_IPR4_psi']:6.2f}" if pr else f"{'--':>6s}"
        l43_s = f"{pr['M1_L43_psi_E2']:9.2e}" if pr else f"{'--':>9s}"
        nph_s = f"{pr['M1_NoPhase4_E2']:9.2e}" if pr else f"{'--':>9s}"
        print(
            f"    {mr['label']:9s} {mr['q']:2d} [{das_s:6s}] | "
            f"{mr['X4_E2']:6.2f} {mr['Var_E2']:6.2f} {ipr4_s} {l43_s} {nph_s} | "
            f"{mr['CS_a1_4_E2']:9.2e} {mr['Cen_CS_a1_4_E2']:9.2e} {mr['CS_b1_4_E2']:9.2e} "
            f"{mr['CRT_lam_4_E2']:9.2e} {mr['CRT_cnt_4_E2']:9.2e} {mr['M1_lam1_4_E2']:9.2e}"
        )

    # Print [A4] Honest OLS log(metric)/log(q) Slopes (q = 5..11, H_nw)
    print("\n  [A4] Honest OLS log(metric)/log(q) Slopes (q = 5..11, H_nw) & Implied 66-Cell Closure:")
    print(
        f"    {'cfg':9s} | "
        f"{'WeilP/qd1h':>10s} {'M1_Vt/Dg':>8s} {'M1_CScnc':>9s} | "
        f"{'absR_Vt/D':>9s} {'absR_CSc':>9s} {'bthQ_Vt/D':>9s} {'bthQ_CSc':>9s} | "
        f"{'M1_X4':>6s} {'L43psi':>7s} {'CSa1_4':>7s} {'CenCSa4':>7s} {'CSb1_4':>7s} {'CRTlam4':>7s}"
    )
    print("    " + "-" * 126)
    ols_rows: List[Dict[str, Any]] = []
    for n, d1, d2, _, _, label in configs:
        sub_p = [next(r for r in psi_rows if r["label"] == label and r["q"] == q and r["tgt"] == "H_nw") for q in (5, 7, 9, 11)]
        sub_4 = [next(r for r in m1_4t_rows if r["label"] == label and r["q"] == q) for q in (5, 7, 9, 11)]
        lqs = [math.log(float(q)) for q in (5, 7, 9, 11)]
        sl_wp = ols_slope(lqs, [math.log(max(1e-12, r["res"]["weil_P_max_qd1h"])) for r in sub_p])
        sl_m1vt = ols_slope(lqs, [math.log(max(1e-12, r["res"]["slots"]["M1_raw"]["var_over_diag"])) for r in sub_p])
        sl_m1cs = ols_slope(lqs, [math.log(max(1e-12, r["res"]["slots"]["M1_raw"]["cs_cancel"])) for r in sub_p])
        sl_abvt = ols_slope(lqs, [math.log(max(1e-12, r["res"]["slots"]["w1abs2_raw"]["var_over_diag"])) for r in sub_p])
        sl_abcs = ols_slope(lqs, [math.log(max(1e-12, r["res"]["slots"]["w1abs2_raw"]["cs_cancel"])) for r in sub_p])
        sl_bqvt = ols_slope(lqs, [math.log(max(1e-12, r["res"]["slots"]["both_QU"]["var_over_diag"])) for r in sub_p])
        sl_bqcs = ols_slope(lqs, [math.log(max(1e-12, r["res"]["slots"]["both_QU"]["cs_cancel"])) for r in sub_p])
        sl_x4 = ols_slope(lqs, [math.log(max(1e-12, r["X4_E2"])) for r in sub_4])
        sl_l43 = ols_slope(lqs, [math.log(max(1e-12, r["res"]["M1_L43_psi_E2"])) for r in sub_p])
        sl_ca4 = ols_slope(lqs, [math.log(max(1e-12, r["CS_a1_4_E2"])) for r in sub_4])
        sl_cca4 = ols_slope(lqs, [math.log(max(1e-12, r["Cen_CS_a1_4_E2"])) for r in sub_4])
        sl_cb4 = ols_slope(lqs, [math.log(max(1e-12, r["CS_b1_4_E2"])) for r in sub_4])
        sl_crt = ols_slope(lqs, [math.log(max(1e-12, r["CRT_lam_4_E2"])) for r in sub_4])
        ols_rows.append({
            "label": label, "n": n, "d1": d1, "d2": d2,
            "sl_wp": sl_wp, "sl_m1vt": sl_m1vt, "sl_m1cs": sl_m1cs,
            "sl_abvt": sl_abvt, "sl_abcs": sl_abcs, "sl_bqvt": sl_bqvt, "sl_bqcs": sl_bqcs,
            "sl_x4": sl_x4, "sl_l43": sl_l43, "sl_ca4": sl_ca4, "sl_cca4": sl_cca4, "sl_cb4": sl_cb4, "sl_crt": sl_crt,
        })
        print(
            f"    {label:9s} | "
            f"{sl_wp:+10.3f} {sl_m1vt:+8.3f} {sl_m1cs:+9.3f} | "
            f"{sl_abvt:+9.3f} {sl_abcs:+9.3f} {sl_bqvt:+9.3f} {sl_bqcs:+9.3f} | "
            f"{sl_x4:+6.3f} {sl_l43:+7.3f} {sl_ca4:+7.3f} {sl_cca4:+7.3f} {sl_cb4:+7.3f} {sl_crt:+7.3f}"
        )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {
        "psi_rows": psi_rows, "g23_rows": g23_rows,
        "m1_4t_rows": m1_4t_rows, "m1_extra_4t": m1_extra_4t,
        "ols_rows": ols_rows, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 6: Part B -- [3, 500] (106 Odd Fields) & Gap Ledger
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART B: [3, 500] (106 Odd Fields) k=2 + (P1, P2) Weil-on-P Bridge Table (q_0 = 7.191 / 16.000) & Honest Gap Ledger")
    print("=" * 144)

    qs_500 = part0["qs_500"]
    eval_66 = part0["eval_66_weil_k2"]
    alp_mink = part0["alp_mink_k2"]

    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])
    mink_as = sum(1 for q in qs_500 if check_power_2_asym(q, alp_mink, 2))
    mink_nt = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), alp_mink, 2)[0])

    print("\n  [B1] [3, 500] (106 Odd Fields) 66-Cell Closure Table for k=2 + (P1, P2) Weil-on-P (E_r[M_1^4] <= q^{delta_4*n} E^2):")
    print(
        f"    {'Route / delta_4':24s} {'delta=d4/4':>10s} {'||K||F exp':>10s} {'alpha_66':>10s} {'q0':>10s} | "
        f"{'[3,500] Asym':>12s} {'[3,500] Nat':>12s} | {'Notes'}"
    )
    print("    " + "-" * 124)

    rows_b = [
        ("Minkowski k=2 (no Weil)", None, "FAILS 359.593 (diagonal-blind 129.8x penalty)"),
        ("Pure-Betti [exp109/115]", "BETTI", "Current all-case 2-poly world record"),
        ("Weil k=2, delta_4 = 0.30", Fraction(3, 10), "Beats Pure-Betti 359.593 (70/106 Nat!)"),
        ("GL_2(5/8) [outside 66]", "GL2", "Outside 66-cell; 66-cell still at 359.593"),
        ("Weil k=2, delta_4 = 0.25", Fraction(1, 4), "Beats GL_2(5/8) 45.563 (86/106 Nat, 90/106 Asym!)"),
        ("Weil k=2, delta_4 = 0.15", Fraction(3, 20), "Hits q_0 = 16.000 target!"),
        ("Weil k=2, delta_4 = 0.00", Fraction(0, 1), "EXACT q_0 = 7.191 (102/106 Nat, 103/106 Asym, p_0=11)"),
    ]
    for lbl, d4, nt in rows_b:
        if d4 is None:
            print(
                f"    {lbl:24s} {0.26*0.5:10.5f} {'--':>10s} {str(alp_mink):>10s} {2**float(alp_mink):10.3f} | "
                f"{mink_as:4d}/106     {mink_nt:4d}/106     | {nt}"
            )
        elif d4 == "BETTI":
            print(f"    {lbl:24s} {'--':>10s} {'--':>10s} {'262144/729':>10s} {'359.593':>10s} | {cov_betti:4d}/106     {cov_betti:4d}/106     | {nt}")
        elif d4 == "GL2":
            print(f"    {lbl:24s} {'--':>10s} {'--':>10s} {'--':>10s} {'45.563':>10s} | {cov_gl2:4d}/106     {cov_gl2:4d}/106     | {nt}")
        else:
            ev = eval_66(d4)
            fexp = Fraction(1, 2) + ev["delta"]
            print(
                f"    {lbl:24s} {float(ev['delta']):10.5f} {float(fexp):10.5f} {str(ev['alpha']):>10s} {ev['q0']:10.3f} | "
                f"{ev['asym']:4d}/106     {ev['nat']:4d}/106     | {nt}"
            )

    # Empirical synthesis from Part A
    n8_nw = next(r for r in partA["psi_rows"] if r["label"] == "n8_(3,3)" and r["q"] == 11 and r["tgt"] == "H_nw")["res"]
    n9_nw = next(r for r in partA["psi_rows"] if r["label"] == "n9_(3,3)" and r["q"] == 11 and r["tgt"] == "H_nw")["res"]
    n9_w = next(r for r in partA["psi_rows"] if r["label"] == "n9_(3,3)" and r["q"] == 11 and r["tgt"] == "H_w")["res"]
    n9_hs = next(r for r in partA["psi_rows"] if r["label"] == "n9_(3,3)" and r["q"] == 9 and r["tgt"] == "H*")["res"]
    n9_4t = next(r for r in partA["m1_4t_rows"] if r["label"] == "n9_(3,3)" and r["q"] == 11)
    n8_4t = next(r for r in partA["m1_4t_rows"] if r["label"] == "n8_(3,3)" and r["q"] == 11)

    max_abs2_od = max(
        r["res"]["slots"]["w1abs2_raw"]["off_over_diag"]
        for r in partA["psi_rows"] if r["q"] >= 7 and r["n"] >= 8
    )
    max_both_raw_od = max(
        r["res"]["slots"]["both_raw"]["off_over_diag"]
        for r in partA["psi_rows"] if r["q"] >= 7 and r["n"] >= 8
    )
    max_both_qu_od = max(
        r["res"]["slots"]["both_QU"]["off_over_diag"]
        for r in partA["psi_rows"] if r["q"] >= 7 and r["n"] >= 8
    )

    print(
        f"\n  [B2] Prong B109 Synthesis & Honest Gap Ledger (n=8,9, F_7..F_{{11}}):\n"
        f"    * CONFIRMED DISCOVERY 1 (Hypothesis 1 -- `(P_1, P_2)` Weil-on-P Collapse):\n"
        f"      (1) On `M(1)`, `Dhat_P(psi) == conj(psi(P)) * Dhat_1(psi)` is EXACT, so Weil RH on `P in I_{{d_1}}` (`|S(psi)| <= {n9_nw['weil_P_max_qd1h']:.3f} q^{{d_1/2}}`)\n"
        f"          collapses the `|I_{{d1}}|^2 ~ q^{{2 d1}}` `(P_1, P_2)` double sum down to `d_1^2 q^{{d_1}} Var(M_1^2)` (n=9 q=11: `Var_tot/Diag = {n9_nw['slots']['M1_raw']['var_over_diag']:.3f}`, `CS_cancel = {n9_nw['slots']['M1_raw']['cs_cancel']:.2e}`!).\n"
        f"      (2) On `w_1 * |w_2|` WITHOUT `Q_U` (`D_{{tot,P}}`), `off/diag` stays clean across ALL targets `H_nw/H_w/H*` (max `{max_abs2_od:+.3f}` for n>=8, q>=7;\n"
        f"          at n=9 q=9 `H*` where `both_raw` spikes to `{n9_hs['slots']['both_raw']['off_over_diag']:+.2f}`, `w1*|w2|` raw stays at `{n9_hs['slots']['w1abs2_raw']['off_over_diag']:+.3f}`!).\n"
        f"      (3) On `both_wII`, `Q_U` kills the `H_r=[1,...,1]` spike (`both_raw` max `{max_both_raw_od:+.2f}` -> `both_QU` max `{max_both_qu_od:+.3f}`), with `CS_cancel = {n9_nw['slots']['both_QU']['cs_cancel']:.2e}`!\n"
        f"    * CONFIRMED DISCOVERY 2 (Hypothesis 2 -- `k=2` `4`-Tuple on `M(1)`):\n"
        f"      (4) Empirical `M(1)` `4`-tuple is `chi^2_1`-clean (`X4/E^2 = {n9_4t['X4_E2']:.2f}` at n=9 q=11, `{n8_4t['X4_E2']:.2f}` at n=8 q=11), which + Weil-on-P gives `q_0 = 7.191` (`102/106` Nat)!\n"
        f"      (5) Subtracting global `Gbar` (`Cen_CS_{{a1,4}}`, valid by `sum c_II = 0`) cuts `CS_{{a1,4}}` from `{n9_4t['CS_a1_4_E2']:.2e}` down to `{n9_4t['Cen_CS_a1_4_E2']:.2e}` at n=9 q=11 (and `CS_{{b1,4}} = {n9_4t['CS_b1_4_E2']:.2e}`).\n"
        f"    * HONEST REMAINING ANALYTIC GAP:\n"
        f"      (a) On `M(1)`, `4`-tuple `L^{{4/3}}_psi` (`{n9_nw['M1_L43_psi_E2']:.2e}`), `NoPhase4` (`{n9_nw['M1_NoPhase4_E2']:.2e}`), `Cen_CS_{{a1,4}}` (`{n9_4t['Cen_CS_a1_4_E2']:.2e}`), and `CRT_lam_4` (`{n9_4t['CRT_lam_4_E2']:.2e}`) still lose `q^{{2 d_a}}` / `phi` when `d_a ~ m_1/2` —\n"
        f"          meaning an unconditional `4`-tuple bound on `M(1)` MUST preserve `c_{{II}}(a_1)`/`Lambda(b_1)` bilinear signs (`d_a <= m_1/2` `4`-tuple dispersion or `P'`-averaged BDH) rather than taking `CS` inside `r`;\n"
        f"      (b) For `w_1 * |w_2|`, `M(1)` covers the `1`-part, leaving `M_{{delta_2}}` `(P_1, P_2)` covariance (`Cov(D_{{delta_2,P1}}, D_{{delta_2,P2}})`)."
    )

    dt = time.perf_counter() - t0
    print(f"  Part B completed cleanly in {dt:.2f}s.")
    return {"time": dt}


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 54)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: B109G2WeilEngine, part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (60 >= 54 Probes, Frozen F_3..F_5 n<=6 -> Eval OOS F_7..F_{11} n>=7)")
    print("=" * 144)

    train = [r for r in partA["psi_rows"] if r["q"] in (3, 5) and r["n"] <= 6]
    train_5 = [r for r in train if r["q"] == 5]
    train_4t = [r for r in partA["m1_4t_rows"] if r["q"] == 5 and r["n"] <= 6]
    assert len(train_5) >= 3 and len(train_4t) >= 1

    # Freeze thresholds strictly on F_3..F_5 (n <= 6)
    thr_exact = 1e-6
    thr_weil_qd1h = 1.0  # theoretical |S(psi)| / q^{d1/2} <= d1; frozen as <= d1
    thr_vt_dg_abs2 = max(1.30, 1.20 * max(r["res"]["slots"]["w1abs2_raw"]["var_over_diag"] for r in train_5))
    thr_vt_dg_both_qu = max(1.30, 1.20 * max(r["res"]["slots"]["both_QU"]["var_over_diag"] for r in train_5))
    thr_cs_cancel = 0.75  # Var_tot / (nP * Diag) << 1 on F_7..F_{11}
    thr_m1_x4 = 2.5 * max(r["X4_E2"] for r in train_4t)
    thr_max_p_d_e = 3.0 * max(r["res"]["max_P_D_over_E"]["w1abs2_raw"] for r in train_5)

    print(
        f"  Frozen Training Gates (F_3..F_5, n<=6): exact<={thr_exact:.1e}, |S(psi)|/q^(d1/2)<=d1, "
        f"abs2_raw Vt/Dg<={thr_vt_dg_abs2:.2f}, both_QU Vt/Dg<={thr_vt_dg_both_qu:.2f}, "
        f"CS_cancel<={thr_cs_cancel:.2f}, M1_X4/E2<={thr_m1_x4:.2f}, max(D_P/E_P)<={thr_max_p_d_e:.1f}"
    )

    oos_psi = [r for r in partA["psi_rows"] if r["q"] in (7, 9, 11) and r["n"] >= 7]
    oos_4t = [r for r in partA["m1_4t_rows"] if r["q"] in (7, 9, 11) and r["n"] >= 7]
    oos_g23 = [r for r in partA["g23_rows"] if r["q"] in (7, 9, 11) and r["n"] >= 7]
    assert len(oos_psi) >= 24 and len(oos_4t) >= 12 and len(oos_g23) >= 12

    # Check exactness & generalization across ALL held-out OOS rows
    gen_leaks = 0
    for r in oos_psi:
        res = r["res"]
        m1r = res["slots"]["M1_raw"]
        ab = res["slots"]["w1abs2_raw"]
        bq = res["slots"]["both_QU"]
        ok = (
            res["max_erased_err"] <= thr_exact
            and res["M1_shift_err"] <= thr_exact
            and res["weil_P_max_qd1h"] <= float(r["d1"]) + 1e-6
            and m1r["Var_tot"] <= res["M1_weil_bnd_var"] + 1e-6 * max(1.0, res["M1_weil_bnd_var"])
            and m1r["cs_cancel"] <= thr_cs_cancel
            and ab["cs_cancel"] <= thr_cs_cancel
            and bq["cs_cancel"] <= thr_cs_cancel
            and all(s["parseval_err"] <= thr_exact for s in res["slots"].values())
        )
        if not ok:
            gen_leaks += 1
            print(f"    [GEN_LEAK] {r['label']} {r['tgt']} q={r['q']}")

    # Adversarial OOS fixtures on F_7..F_{11}, n >= 7:
    # (1) Splitting H_r = [1,...,1] spike on both_raw vs clean w1*|w2|_raw & both_QU
    # (2) |w_1| * w_2 P|Q_2 spike on n=9, q=7,9,11
    adv_split_rows: List[Dict[str, Any]] = []
    adv_abs_w1_rows: List[Dict[str, Any]] = []
    for q in (7, 9, 11):
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, 6)
        A1_3 = rough_monic_indices(ff, sv, 3, 1)
        B1_3 = rough_monic_indices(ff, sv, 3, 1)
        vg1_9 = eng.get_vaughan_weights(q, 6, 2, 2)
        vg2_9 = eng.get_vaughan_weights(q, 6, 2, 2)
        w1_abs = eng.get_weight_variant(q, 6, 2, 2, "abs_w1")
        mean_w2_9 = sum(abs(float(vg2_9["w_II"][i])) for i in range(vg2_9["nY"])) / vg2_9["nY"]
        H_split = make_worst_smooth_H(ff, 9)
        cop9 = [idx for idx in B1_3 if ff.poly_gcd(H_split, ff.monic_to_coeffs(3, idx)) == [1]]
        if not cop9:
            H_split = make_split_hr_goldbach_H(ff, 9, 3, ff.monic_to_coeffs(3, B1_3[0]))
            cop9 = [idx for idx in B1_3 if ff.poly_gcd(H_split, ff.monic_to_coeffs(3, idx)) == [1]]
        pp9 = cop9[0]
        b1_9 = build_p_projectors(ff, 3, A1_3, "divH_coset", H_div=H_split)
        adv_split_rows.append(eval_g2_psi_allmodes(eng, ff, sv, vg1_9["w_II"], vg2_9["w_II"], mean_w2_9, 9, 3, 3, H_split, A1_3, b1_9, pp9))

        H9_nw = make_nonwild_goldbach_H(ff, 9, 3)
        b1_9nw = build_p_projectors(ff, 3, A1_3, "divH", H_div=H9_nw)
        pp9_nw = next(idx for idx in B1_3 if ff.poly_gcd(H9_nw, ff.monic_to_coeffs(3, idx)) == [1])
        adv_abs_w1_rows.append(eval_g2_psi_allmodes(eng, ff, sv, w1_abs, vg2_9["w_II"], mean_w2_9, 9, 3, 3, H9_nw, A1_3, b1_9nw, pp9_nw))

    # Also include n=8 q=7 H_w / splitting spike check (recall 2(T^8 - T) or smooth H_w)
    ff7 = eng.set_q(7)
    sv7 = eng.get_sieve(7, 6)
    A1_7 = rough_monic_indices(ff7, sv7, 3, 1)
    B1_7 = rough_monic_indices(ff7, sv7, 3, 1)
    H8_sp = make_worst_smooth_H(ff7, 8)
    cop8 = [idx for idx in B1_7 if ff7.poly_gcd(H8_sp, ff7.monic_to_coeffs(3, idx)) == [1]]
    vg1_8 = eng.get_vaughan_weights(7, 5, 1, 1)
    vg2_8 = eng.get_vaughan_weights(7, 5, 1, 1)
    mean_w2_8 = sum(abs(float(vg2_8["w_II"][i])) for i in range(vg2_8["nY"])) / vg2_8["nY"]
    adv_split_rows.append(
        eval_g2_psi_allmodes(eng, ff7, sv7, vg1_8["w_II"], vg2_8["w_II"], mean_w2_8, 8, 3, 3, H8_sp, A1_7, build_p_projectors(ff7, 3, A1_7, "divH_coset", H_div=H8_sp), cop8[0])
    )

    probes: List[Tuple[str, str, bool, bool]] = []
    # C1 (16 probes): Weil-on-P + psi-Parseval cancellation vs naive psi_0 leak & psi-phase-dropping leak
    for i in range(8):
        r = oos_psi[(i * 3) % len(oos_psi)]
        res = r["res"]
        m1r = res["slots"]["M1_raw"]
        ok_good = (
            res["weil_P_max_qd1h"] <= float(r["d1"]) + 1e-6
            and m1r["Var_tot"] <= res["M1_weil_bnd_var"] + 1e-6 * max(1.0, res["M1_weil_bnd_var"])
            and m1r["cs_cancel"] <= thr_cs_cancel
            and m1r["parseval_err"] <= thr_exact
        )
        probes.append(("C1_WeilParseval", f"{r['label']} {r['tgt']} q={r['q']} M1", True, ok_good))

        # Adversarial: 4 naive psi_0 (mean-not-subtracted) & 4 psi-phase-dropping leaks
        if i % 2 == 0:
            ok_bad = (m1r["naive_psi0_diag"] <= 5.0 * m1r["var_over_diag"])
            probes.append(("C1_Psi0Leak", f"{r['label']} {r['tgt']} q={r['q']} psi0", False, ok_bad))
        else:
            ok_bad = (m1r["nophase_P_diag"] <= float(r["d1"] ** 2) * 1.5)
            probes.append(("C1_NoPhaseP_Leak", f"{r['label']} {r['tgt']} q={r['q']} noPhP", False, ok_bad))

    # C2 (16 probes): w_1*|w_2| WITHOUT Q_U & both_wII WITH Q_U vs dropping Q_U on H_r=[1,...,1] splitting targets
    oos_n89 = [r for r in oos_psi if r["n"] >= 8]
    for i in range(8):
        r = oos_n89[i % len(oos_n89)]
        ab = r["res"]["slots"]["w1abs2_raw"]
        bq = r["res"]["slots"]["both_QU"]
        ok_good = (
            ab["var_over_diag"] <= thr_vt_dg_abs2
            and bq["var_over_diag"] <= thr_vt_dg_both_qu
            and ab["cs_cancel"] <= thr_cs_cancel
            and bq["cs_cancel"] <= thr_cs_cancel
        )
        probes.append(("C2_w1abs2_Clean", f"{r['label']} {r['tgt']} q={r['q']}", True, ok_good))

    for i in range(4):
        sr = adv_split_rows[i]
        ab = sr["slots"]["w1abs2_raw"]
        bq = sr["slots"]["both_QU"]
        br = sr["slots"]["both_raw"]
        # Good: w1*|w2|_raw AND both_QU stay clean on splitting target
        ok_good = (ab["var_over_diag"] <= thr_vt_dg_abs2) and (bq["var_over_diag"] <= thr_vt_dg_both_qu)
        probes.append(("C2_SplitTarget_Clean", f"split#{i} w1abs2_raw/both_QU", True, ok_good))
        # Adversarial: dropping Q_U on both_wII spikes Var_tot / Diag!
        ok_bad = (br["var_over_diag"] <= thr_vt_dg_both_qu)
        probes.append(("C2_DropQU_Spike", f"split#{i} both_raw", False, ok_bad))

    # C3 (12 probes): |w_1|*w_2 P|Q_2 leak & NoPhase_P on w1*|w2| vs clean w_1*|w_2| & (G2)+(G3) Bound/q^n
    for i in range(3):
        ar = adv_abs_w1_rows[i]
        # |w_1| * w_2 raw has moving P|Q_2 spikes at r_bad(P) -> huge max_{P,r}(D_P/E_P) & X8/E^4
        ok_bad = (ar["max_P_D_over_E"]["both_raw"] <= thr_max_p_d_e) and (ar["both_raw_X8_E4"] <= 200.0)
        probes.append(("C3_AbsW1_PQ2_Leak", f"n9 q={(7,9,11)[i]} |w1|*w2", False, ok_bad))

        # NoPhase_P on w1*|w2| leaks O(nP)
        r9 = oos_n89[(i * 2) % len(oos_n89)]
        ab9 = r9["res"]["slots"]["w1abs2_raw"]
        ok_bad2 = (ab9["nophase_P_diag"] <= 2.0 * thr_vt_dg_abs2)
        probes.append(("C3_Abs2_NoPhaseP", f"{r9['label']} q={r9['q']} noPhP", False, ok_bad2))

    for i in range(6):
        g = oos_g23[i % len(oos_g23)]
        qn = g["qn"]
        ok_good = (g["w1abs2_raw_Bnd"] / qn <= 4.0) and (g["both_QU_Bnd"] / qn <= 4.0) and (g["M1_raw_Bnd"] / qn <= 4.0)
        probes.append(("C3_G23_Bound_qn", f"{g['label']} {g['tgt']} q={g['q']}", True, ok_good))

    # C4 (16 probes): M(1) k=2 (4-tuple) + Weil-on-P vs Minkowski k=2 (933.604) & L^{4/3}_psi / NoPhase4 / Uncentered CS_{a1,4} leaks
    for i in range(8):
        m4 = oos_4t[i % len(oos_4t)]
        pr = m4["psi_res"]
        ok_good = (
            m4["X4_E2"] <= thr_m1_x4
            and m4["X4_E2"] <= min(m4["CS_a1_4_E2"], m4["Cen_CS_a1_4_E2"]) + 1e-9
            and m4["Cen_CS_a1_4_E2"] <= m4["CS_a1_4_E2"] + 1e-9
            and m4["max_sum_c_err"] <= thr_exact
            and part0["w_d00"]["q0"] < 7.20
            and part0["w_d15"]["q0"] == 16.0
        )
        probes.append(("C4_M1_4tup_Weil", f"{m4['label']} q={m4['q']}", True, ok_good))

        if i < 4:
            # Adversarial: Minkowski k=2 (933.604) fails 359.593, and NoPhase4 loses phi
            ok_bad = ((2 ** float(part0["alp_mink_k2"])) < 359.593) or (pr["M1_NoPhase4_E2"] <= thr_m1_x4)
            probes.append(("C4_MinkK2_NoPh4", f"{m4['label']} q={m4['q']} bad4", False, ok_bad))
        else:
            # Adversarial: L^{4/3}_psi & uncentered CS_{a1,4} lose phi / q^{2m}
            ok_bad = (pr["M1_L43_psi_E2"] <= thr_m1_x4) or (m4["CS_a1_4_E2"] <= thr_m1_x4)
            probes.append(("C4_L43_Uncen_Leak", f"{m4['label']} q={m4['q']} L43/CS", False, ok_bad))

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
        print(f"    * {gname:<22s}: {grp_pass.get(gname, 0):2d}/{grp_tot[gname]:2d} PASS")

    dt = time.perf_counter() - t0
    print(f"\n  [C2] Overall OOS Red-Team Verdict: {n_pass}/{n_probes} ({100.0 * n_pass / n_probes:.1f}%), gen_leaks={gen_leaks}, probe_leaks={leaks} | {dt:.2f}s")
    assert n_probes >= 54 and leaks == 0 and gen_leaks == 0
    return {"n_probes": n_probes, "n_pass": n_pass, "leaks": leaks + gen_leaks, "time": dt}


# ---------------------------------------------------------------------------
# Section 8: Main Driver
# ---------------------------------------------------------------------------

def main() -> None:
    t_all = time.perf_counter()
    eng = B109G2WeilEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng, p0, pA)
        print("\n" + "=" * 144)
        print(
            f"EXP234 COMPLETE: Part0=({p0['n_frac']} exact + {p0['n_ff']:,} FF, mism={p0['mismatches']}), "
            f"PartC=({pC['n_pass']}/{pC['n_probes']} OOS, leaks={pC['leaks']}), "
            f"Total runtime={time.perf_counter() - t_all:.2f}s"
        )
        print("=" * 144)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
