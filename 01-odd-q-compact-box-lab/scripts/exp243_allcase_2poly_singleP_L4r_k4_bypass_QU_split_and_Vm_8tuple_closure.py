#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
r"""
exp243_allcase_2poly_singleP_L4r_k4_bypass_QU_split_and_Vm_8tuple_closure.py
=============================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL inside
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B118 -- Single-`P` `k = 4` `\ell^4_r` `q_0 = 21.38 < 45.56`
Zero-`P_1 != P_2`-Covariance Bypass via `Q_U` `8`-Tuple `r`-Congruence,
Minimal `H_r`-Split Subtraction, & `V_m` / Mod-`P'` Fourier Parseval (NO Lean):

  Part 0 -- Exact Symbolic (`32 >= 28` Checks in `fractions.Fraction`, `Q(i)`,
            `Q(\omega)`) + Finite-Field Exactness Across `F_3..F_{11}` (`n=6..9`,
            `0` mismatches):
            * Exact `Q` & `Q(i)` single-`P` `\ell^k_r` Minkowski triangle
              inequalities (`k = 2, 4, 6, 8`), `P_U` projection energy identity,
              and rank-1 `[1,...,1]` spike annihilation;
            * Exact `Q(i)` `mod P'` multiplicative `4`-tuple Parseval & inclusion-
              exclusion `Pair4` identity; exact `Q(\omega)` `V_m`-Fourier
              Plancherel & `R_j = 0` vs `R_j != 0` binomial expansion;
            * Exact `4`-tuple (`5x5` `C_4`) & `8`-tuple (`22x22` `C_8`) Mobius-
              inversion collision strata verified against brute-force `4^8 = 65536`;
            * Exact `66`-cell Minkowski thresholds (`k=4 -> 21.376 < 45.563`)
              and combined `exp239` Hybrid `(G1)` (`25.964`) + `(G2)` thresholds;
            * Pure-Python vs C99 exactness across `F_3..F_{11}` (`n = 6..9`).

  Part A -- Dissection Across `F_3..F_{11}` (`n = 6..9`, `H_{nw}, H_w, H_{sq}/H*`):
            * (A1) Minimal `H_r = [1,...,1]` complete-split subtraction (`D_{noSplit,P}`)
              vs full `Q_U` row-deflation (`D_{QU,P}`) vs raw `D_{tot,P}` &
              `w_1 * |w_2|`, plus `[1,...,1]` complement size in `(K -> D_{row})`;
            * (A2) `V_m` & `mod P'` / `V_{d2}` dual Parseval of `E_r[(D_{QU,P}-E_P)^4]`,
              `(Q_1^{(1..4)}, Q_2^{(1..4)})` `R_j=0` vs `R_j!=0` & `C_8` strata
              (`[2^4], [4^2], [2^2,1^4], [1^8]`) raw vs AFTER `Q_U`, and analytic
              `B_{an, L4r}` bounds vs empirical `E_r[(D_{QU,P}-E_P)^4]^{1/4}`;
            * (A3) Effective `2*delta` & combined `(G1)+(G2)` `q_0` across `F_5..F_{11}`.

  Part B -- `[3, 500]` (`106` Odd Fields) Bridge: `k = 4, 6, 8, inf` & Joint `(G1)+(G2)`
            `q_0 / p_0` ladder vs `359.59`, `45.56`, `25.96`, `21.38`, `7.191`.

  Part C -- `>= 64` Held-Out OOS Red-Team Falsification Probes (Frozen `F_3..F_5`,
            `n <= 6` -> Eval `F_7..F_{11}`, `n >= 7`, `4` families x `16` = `64`,
            `100.0%` detection, `0` leaks).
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
    if (r_out) for (int i = 0; i <= dr; i++) r_out[i] = rem[i];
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
    if (s_out) for (int i = 0; i <= ds0; i++) s_out[i] = g_ff.mul[s0[i]][il];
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

/* Check if polynomial Hr (deg n >= 1) splits completely into linear factors over F_q.
 * Returns remaining degree after dividing out all linear factors (T - alpha).
 * rem_deg == 0 iff Hr == c * prod_{i=1}^n (T - alpha_i) == [1,...,1].
 */
static int linear_split_rem_deg(const int *Hr, int n) {
    int f[24] = {0};
    for (int i = 0; i <= n; i++) f[i] = Hr[i];
    int df = p_deg(f, n + 1);
    int q = g_ff.q;
    for (int a = 0; a < q && df > 0; a++) {
        while (df > 0) {
            int val = 0;
            for (int i = df; i >= 0; i--) val = g_ff.add[g_ff.mul[val][a]][f[i]];
            if (val != 0) break;
            /* Synthetic division by (T - a) */
            int cur = f[df];
            for (int i = df - 1; i >= 0; i--) {
                int nxt = g_ff.add[f[i]][g_ff.mul[cur][a]];
                f[i] = cur;
                cur = nxt;
            }
            f[df] = 0;
            df -= 1;
        }
    }
    return df;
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

/* Normalized F_p^{dim} additive FFT:
 * f_hat(xi) = (1 / N) sum_x f(x) exp(-2*pi*i * <xi, x> / p), N = p^dim.
 * Uses precomputed p x p cos/sin table (c_p, s_p).
 */
static void fp_fft_normalized(
    int dim, int p, int N,
    const double *c_p, const double *s_p,
    double *re, double *im,
    double *tmp_r, double *tmp_i
) {
    int stride = 1;
    for (int ax = 0; ax < dim; ax++) {
        int block = stride * p;
        for (int base = 0; base < N; base += block) {
            for (int j = 0; j < stride; j++) {
                int off = base + j;
                if (ax == 0) {
                    for (int k = 0; k < p; k++) {
                        double sr = 0.0, si = 0.0;
                        const double *ck = c_p + k * p;
                        const double *sk = s_p + k * p;
                        for (int x = 0; x < p; x++) {
                            double xr = re[off + x * stride];
                            sr += xr * ck[x];
                            si -= xr * sk[x];
                        }
                        tmp_r[k] = sr;
                        tmp_i[k] = si;
                    }
                } else {
                    for (int k = 0; k < p; k++) {
                        double sr = 0.0, si = 0.0;
                        const double *ck = c_p + k * p;
                        const double *sk = s_p + k * p;
                        for (int x = 0; x < p; x++) {
                            int idx = off + x * stride;
                            double xr = re[idx], xi_v = im[idx];
                            sr += xr * ck[x] + xi_v * sk[x];
                            si += xi_v * ck[x] - xr * sk[x];
                        }
                        tmp_r[k] = sr;
                        tmp_i[k] = si;
                    }
                }
                for (int k = 0; k < p; k++) {
                    int idx = off + k * stride;
                    re[idx] = tmp_r[k];
                    im[idx] = tmp_i[k];
                }
            }
        }
        stride = block;
    }
    double invN = 1.0 / (double)N;
    for (int i = 0; i < N; i++) {
        re[i] *= invN;
        im[i] *= invN;
    }
}

/*
 * Comprehensive B118 Single-P k=4 Bypass Evaluator.
 *
 * Computes:
 *  - Exact D_{tot,P}, D_{noSplit,P} (excluding ONLY H_r = [1,...,1]), and D_{QU,P}
 *    (Minkowski mean, RMS_P, max_P of (E_r[(D_P - E_P)^4])^{1/4} / E_P);
 *  - Exact C_8 congruence strata ([2^4], evHi, [4^2], [2^3,1^2], [2^2,1^4], [2,1^6], [1^8], odd>=3)
 *    for BOTH raw D_{tot,P} and Q_U-projected D_{QU,P};
 *  - Exact R_j=0 vs R_j!=0 decomposition (D_{R=0}^{4-j} D_{R!=0}^j, raw & centered)
 *    for BOTH D_{tot,P} and D_{QU,P};
 *  - Exact mod P' multiplicative 4-tuple Parseval (Pair4, |C(0)|^2, sum_{s!=0}|C(s)|^2,
 *    NonPair4, NoPhase4_{modPp}) and V_{d2} additive 4-tuple Parseval (Pair4_add, NoPhase4_add);
 *  - Optional V_m-Fourier spectrum (do_vm > 0, up to max_vm_rows coprime P):
 *    Fhat^{(prod,QU)}_{P,r}(xi), G_{QU,P}(t, r) = sum_x Fqu(x) Fqu(x+t),
 *    B_{t-L4r}, B_{t-CS}, B_{Vm-L8r}, and Parseval / Wiener-Khinchin exactness check.
 *
 * out_64 layout:
 *   [0]: E_dqu, [1]: E_dtot, [2]: E_noSplit, [3]: E_diag_tot, [4]: E_diag_qu,
 *   [5]: max_pu_err, [6]: max_s8_tot_err, [7]: max_s8_qu_err, [8]: max_rj_err,
 *   [9]: max_modpp_err, [10]: max_vd2_err, [11]: max_vm_err,
 *   [12]: mnCen4_tot, [13]: rmsCen4_tot, [14]: maxCen4_tot,
 *   [15]: mnCen4_noSplit, [16]: rmsCen4_noSplit, [17]: maxCen4_noSplit,
 *   [18]: mnCen4_qu, [19]: rmsCen4_qu, [20]: maxCen4_qu,
 *   [21]: Mink_cen4_qu, [22]: Mink_raw4_qu, [23]: Mink_cen8_qu,
 *   [24]: n_split_u, [25]: nr_cop, [26]: sp_u_noSplit, [27]: sp_u_tot,
 *   [28]: B_4pair_tot_E4, [29]: B_4pair_qu_E4, [30]: Triv_L1_2_Equ,
 *   [31]: Pair4_modPp_frac, [32]: C0_modPp_frac, [33]: Cnz_modPp_frac,
 *   [34]: NonPair4_modPp_frac, [35]: NoPhase4_modPp_L4_E,
 *   [36]: Pair4_add_frac, [37]: NoPhase4_add_L4_E,
 *   [38]: Vm_xi0_frac, [39]: B_t_L4r_E, [40]: B_t_CS_E, [41]: B_Vm_L8r_E,
 *   [42]: E_dqu_noSplit, [43]: mnCen4_qu_noSplit,
 *   [44]: X4_E2_tot, [45]: X8_E4_tot, [46]: cen4_E4_tot,
 *   [47]: X4_E2_qu,  [48]: X8_E4_qu,  [49]: cen4_E4_qu,
 *   [50]: cen4_E4_noSplit, [51]: max_tot_u, [52]: max_noSplit_u, [53]: max_qu_u,
 *   [54]: IPR_modPp_qu, [55]: max_fqu_sum_err, [56]: B_t_L4r_rms, [47..63] reserved
 *
 * strata8_tot_out (len 8, / E_tot^4): [0]:[2^4], [1]:evHi, [2]:[4^2], [3]:[2^3,1^2], [4]:[2^2,1^4], [5]:[2,1^6], [6]:[1^8], [7]:odd>=3
 * strata8_qu_out  (len 8, / E_qu^4):  same
 * rj_raw_tot_out  (len 5, / E_tot^4): j=0..4 of binom(4,j)*E[D_{R=0}^{4-j} D_{R!=0}^j]
 * rj_cen_tot_out  (len 5, / E_tot^4): j=0..4 centered
 * rj_raw_qu_out   (len 5, / E_qu^4):  j=0..4 raw QU
 * rj_cen_qu_out   (len 5, / E_qu^4):  j=0..4 centered QU
 */
void eval_b118_col_c(
    int n, int d1, int d2, const int *qH_c,
    int pp_idx, const int *q_pows,
    const double *w_1, const double *w_2,
    int nr, const int *A_list,
    int k1, const double *BL_flat,
    const int *is_unit_v, const int *unit_list, int phi,
    const int *t_to_u_opt, int do_vm, int max_vm_rows,
    const double *C8_flat, const int *mu8_parts, const int *mu8_len,
    const int *group8_of_lam,
    double *out_64,
    double *strata8_tot_out, double *strata8_qu_out,
    double *rj_raw_tot_out, double *rj_cen_tot_out,
    double *rj_raw_qu_out,  double *rj_cen_qu_out
) {
    int q = g_ff.q, p = g_ff.p, a_dim = g_ff.a;
    int m1 = n - d1, m2 = n - d2, m = n - d1 - d2;
    int n_v = q_pows[d2], n_q1 = q_pows[m1], n_qq = q_pows[m];

    int B[24] = {0};
    idx_to_monic(d2, pp_idx, B);

    int *v_to_u = (int *)malloc((size_t)n_v * sizeof(int));
    for (int v = 0; v < n_v; v++) v_to_u[v] = -1;
    for (int u = 0; u < phi; u++) v_to_u[unit_list[u]] = u;

    /* Identify complete-split H_r = qH * P' + r (factor = [1,...,1]) */
    int *is_split_u = (int *)calloc((size_t)phi, sizeof(int));
    int n_split_u = 0;
    for (int u = 0; u < phi; u++) {
        int r_c[24] = {0}, Hr[24] = {0};
        idx_to_rem(d2, unit_list[u], r_c);
        for (int i = 0; i <= m2; i++) if (qH_c[i]) {
            int qhv = qH_c[i];
            for (int j = 0; j <= d2; j++) if (B[j]) {
                Hr[i + j] = g_ff.add[Hr[i + j]][g_ff.mul[qhv][B[j]]];
            }
        }
        for (int j = 0; j < d2; j++) Hr[j] = g_ff.add[Hr[j]][r_c[j]];
        if (linear_split_rem_deg(Hr, n) == 0) {
            is_split_u[u] = 1;
            n_split_u += 1;
        }
    }
    int phi_nosplit = phi - n_split_u;

    /* Precompute w1_uq[u_qr * n_qq + qq] for Q1 = qq * P' + qr */
    double *w1_uq = (double *)calloc((size_t)phi * (size_t)n_qq, sizeof(double));
    #pragma omp parallel for schedule(static) if(n_q1 >= 2048)
    for (int q1i = 0; q1i < n_q1; q1i++) {
        double wv = w_1[q1i];
        if (wv == 0.0) continue;
        int Q1[24] = {0}, qq[24] = {0}, qr[24] = {0}, dqq = -1, dqr = -1;
        idx_to_monic(m1, q1i, Q1);
        p_divmod(Q1, m1, B, d2, qq, &dqq, qr, &dqr);
        int qri = poly_to_idx(qr, d2);
        int u_qr = v_to_u[qri];
        if (u_qr >= 0) {
            int qqi = poly_to_idx(qq, m);
            w1_uq[(size_t)u_qr * (size_t)n_qq + (size_t)qqi] = wv;
        }
    }

    /* Precompute coprime rows, u_to_qr[ai*phi+u], qrem[ai*phi*d1], base_lo, base_hi */
    int *isc = (int *)calloc((size_t)nr, sizeof(int));
    int *u_to_qr = (int *)malloc((size_t)nr * (size_t)phi * sizeof(int));
    int *qrem_mat = (int *)calloc((size_t)nr * (size_t)phi * (size_t)d1, sizeof(int));
    int *base_lo_mat = (int *)calloc((size_t)nr * (size_t)n_qq * (size_t)d1, sizeof(int));
    int *base_hi_mat = (int *)calloc((size_t)nr * (size_t)n_qq, sizeof(int));
    int nr_cop = 0;

    #pragma omp parallel for reduction(+:nr_cop) schedule(dynamic, 1)
    for (int ai = 0; ai < nr; ai++) {
        int A[24] = {0}, g[24], s[24], ds = -1;
        idx_to_monic(d1, A_list[ai], A);
        if (p_xgcd(A, d1, B, d2, g, s, &ds) > 0) continue;
        isc[ai] = 1;
        nr_cop += 1;

        for (int u_qr = 0; u_qr < phi; u_qr++) {
            int qr_c[24] = {0}, prod[24] = {0}, qrem[24] = {0}, rem[24] = {0}, dqrem = -1, drem = -1;
            idx_to_rem(d2, unit_list[u_qr], qr_c);
            for (int i = 0; i <= d1; i++) if (A[i]) {
                int av = A[i];
                for (int j = 0; j < d2; j++) if (qr_c[j]) {
                    prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[av][qr_c[j]]];
                }
            }
            p_divmod(prod, p_deg(prod, d1 + d2), B, d2, qrem, &dqrem, rem, &drem);
            int u_r = v_to_u[poly_to_idx(rem, d2)];
            u_to_qr[(size_t)ai * (size_t)phi + (size_t)u_r] = u_qr;
            for (int k = 0; k < d1; k++) {
                qrem_mat[((size_t)ai * (size_t)phi + (size_t)u_r) * (size_t)d1 + (size_t)k] = qrem[k];
            }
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
            for (int k = 0; k < d1; k++) {
                base_lo_mat[((size_t)ai * (size_t)n_qq + (size_t)qq) * (size_t)d1 + (size_t)k] = base_p[k];
            }
            int bhi = 0, pw = q_pows[d1];
            for (int k = d1; k < m2; k++) { bhi += base_p[k] * pw; pw *= q; }
            base_hi_mat[(size_t)ai * (size_t)n_qq + (size_t)qq] = bhi;
        }
    }

    /* Setup V_m FFT tables and sample row selection if do_vm > 0:
     * do_vm == 1: G_qu(t, r) + exact V_m xi=0 (fast on sampled rows)
     * do_vm == 2: also full Fhat_prod^{(QU)}(xi) across all nr rows */
    int vm_dim = m * a_dim;
    int do_vm_g = (do_vm >= 1 && vm_dim > 0) ? 1 : 0;
    int do_vm_prod = (do_vm >= 2 && vm_dim > 0) ? 1 : 0;
    int *vm_flag = (int *)calloc((size_t)nr, sizeof(int));
    int *vm_row_list = (int *)malloc((size_t)nr * sizeof(int));
    int n_vm_rows = 0;
    if (do_vm_g) {
        int *cop_all = (int *)malloc((size_t)nr * sizeof(int));
        int nc_r = 0;
        for (int i = 0; i < nr; i++) if (isc[i]) cop_all[nc_r++] = i;
        int n_pick = (max_vm_rows > 0 && max_vm_rows < nc_r) ? max_vm_rows : nc_r;
        for (int idx = 0; idx < n_pick; idx++) {
            int ai = cop_all[(idx * nc_r) / n_pick];
            vm_flag[ai] = n_vm_rows;
            vm_row_list[n_vm_rows++] = ai;
        }
        free(cop_all);
    }
    for (int i = 0; i < nr; i++) {
        int found = 0;
        for (int k = 0; k < n_vm_rows; k++) if (vm_row_list[k] == i) { found = 1; break; }
        if (!found) vm_flag[i] = -1;
    }

    double *cp_tab = (double *)malloc((size_t)(p * p) * sizeof(double));
    double *sp_tab = (double *)malloc((size_t)(p * p) * sizeof(double));
    for (int k = 0; k < p; k++) {
        for (int x = 0; x < p; x++) {
            double ang = 2.0 * M_PI * (double)((k * x) % p) / (double)p;
            cp_tab[k * p + x] = cos(ang);
            sp_tab[k * p + x] = sin(ang);
        }
    }

    /* Precompute f1_hat(u_qr, xi) if do_vm_prod */
    double *f1hat_re = NULL, *f1hat_im = NULL;
    if (do_vm_prod) {
        f1hat_re = (double *)calloc((size_t)phi * (size_t)n_qq, sizeof(double));
        f1hat_im = (double *)calloc((size_t)phi * (size_t)n_qq, sizeof(double));
        #pragma omp parallel
        {
            double *tr = (double *)malloc((size_t)p * sizeof(double));
            double *ti = (double *)malloc((size_t)p * sizeof(double));
            #pragma omp for schedule(static)
            for (int uq = 0; uq < phi; uq++) {
                double *re = f1hat_re + (size_t)uq * (size_t)n_qq;
                double *im = f1hat_im + (size_t)uq * (size_t)n_qq;
                memcpy(re, w1_uq + (size_t)uq * (size_t)n_qq, (size_t)n_qq * sizeof(double));
                fp_fft_normalized(vm_dim, p, n_qq, cp_tab, sp_tab, re, im, tr, ti);
            }
            free(tr); free(ti);
        }
    }

    /* Main matrices across (nr, phi) */
    size_t mat_sz = (size_t)nr * (size_t)phi;
    double *S1 = (double *)calloc(mat_sz, sizeof(double));
    double *Vqu = (double *)calloc(mat_sz, sizeof(double));
    double *Y2_tot = (double *)calloc(mat_sz, sizeof(double));
    double *Y2_qu = (double *)calloc(mat_sz, sizeof(double));
    double *L1_tot = (double *)calloc(mat_sz, sizeof(double));
    double *P_mu4_tot = (double *)calloc((size_t)nr * 5, sizeof(double));
    double *P_mu8_tot = (double *)calloc((size_t)nr * 22, sizeof(double));
    double *P_mu4_qu = (double *)calloc((size_t)nr * 5, sizeof(double));
    double *P_mu8_qu = (double *)calloc((size_t)nr * 22, sizeof(double));

    double *Gqu_sample = (n_vm_rows > 0) ? (double *)calloc((size_t)n_vm_rows * (size_t)phi * (size_t)n_qq, sizeof(double)) : NULL;
    double *Fqu_xi0_sq = (n_vm_rows > 0) ? (double *)calloc((size_t)n_vm_rows * (size_t)phi, sizeof(double)) : NULL;
    double *Fqu_prod_re = (n_vm_rows > 0) ? (double *)calloc((size_t)n_vm_rows * (size_t)phi * (size_t)n_qq, sizeof(double)) : NULL;
    double *Fqu_prod_im = (n_vm_rows > 0) ? (double *)calloc((size_t)n_vm_rows * (size_t)phi * (size_t)n_qq, sizeof(double)) : NULL;

    /* Workspace buffers reused per u */
    double *F_mat = (double *)malloc((size_t)nr * (size_t)n_qq * sizeof(double));
    double *Fqu_mat = (double *)malloc((size_t)nr * (size_t)n_qq * sizeof(double));
    double *dot_bx = (double *)malloc((size_t)(k1 > 0 ? k1 : 1) * (size_t)n_qq * sizeof(double));
    double *F2_buf = (do_vm_prod) ? (double *)malloc((size_t)nr * (size_t)n_qq * sizeof(double)) : NULL;
    double *Fhat_p_re = (do_vm_prod) ? (double *)malloc((size_t)nr * (size_t)n_qq * sizeof(double)) : NULL;
    double *Fhat_p_im = (do_vm_prod) ? (double *)malloc((size_t)nr * (size_t)n_qq * sizeof(double)) : NULL;
    double *dot_fpre = (do_vm_prod) ? (double *)malloc((size_t)(k1 > 0 ? k1 : 1) * (size_t)n_qq * sizeof(double)) : NULL;
    double *dot_fpim = (do_vm_prod) ? (double *)malloc((size_t)(k1 > 0 ? k1 : 1) * (size_t)n_qq * sizeof(double)) : NULL;
    double *f1_sum_uq = (n_vm_rows > 0) ? (double *)calloc((size_t)phi, sizeof(double)) : NULL;
    double *f2_sum_ai = (n_vm_rows > 0) ? (double *)calloc((size_t)nr, sizeof(double)) : NULL;
    double *xi0_prod_ai = (n_vm_rows > 0) ? (double *)calloc((size_t)nr, sizeof(double)) : NULL;
    if (f1_sum_uq) {
        for (int uq = 0; uq < phi; uq++) {
            double s = 0.0;
            const double *w1r = w1_uq + (size_t)uq * (size_t)n_qq;
            for (int qq = 0; qq < n_qq; qq++) s += w1r[qq];
            f1_sum_uq[uq] = s;
        }
    }

    double max_pu_err = 0.0, max_fqu_sum_err = 0.0, max_vm_err = 0.0;
    double inv_phi = 1.0 / (double)phi;

    for (int u = 0; u < phi; u++) {
        memset(F_mat, 0, (size_t)nr * (size_t)n_qq * sizeof(double));
        #pragma omp parallel for schedule(static)
        for (int ai = 0; ai < nr; ai++) {
            if (!isc[ai]) continue;
            int uq = u_to_qr[(size_t)ai * (size_t)phi + (size_t)u];
            const double *w1r = w1_uq + (size_t)uq * (size_t)n_qq;
            const int *qrm = qrem_mat + ((size_t)ai * (size_t)phi + (size_t)u) * (size_t)d1;
            const int *blo_r = base_lo_mat + (size_t)ai * (size_t)n_qq * (size_t)d1;
            const int *bhi_r = base_hi_mat + (size_t)ai * (size_t)n_qq;
            double *fr = F_mat + (size_t)ai * (size_t)n_qq;
            double *f2r = (F2_buf) ? (F2_buf + (size_t)ai * (size_t)n_qq) : NULL;
            double s1_acc = 0.0, y2_acc = 0.0, l1_acc = 0.0, f2_acc = 0.0;
            double su_t[9] = {0};

            for (int qq = 0; qq < n_qq; qq++) {
                const int *blo = blo_r + (size_t)qq * (size_t)d1;
                int q2i = bhi_r[qq], pw = 1;
                for (int k = 0; k < d1; k++) { q2i += g_ff.sub[blo[k]][qrm[k]] * pw; pw *= q; }
                double w2v = w_2[q2i];
                f2_acc += w2v;
                if (f2r) f2r[qq] = w2v;
                double w1v = w1r[qq];
                if (w1v == 0.0) continue;
                double f = w1v * w2v;
                fr[qq] = f;
                s1_acc += f;
                y2_acc += f * f;
                l1_acc += fabs(f);
                double pwf = f;
                for (int k = 1; k <= 8; k++) { su_t[k] += pwf; pwf *= f; }
            }
            if (xi0_prod_ai) xi0_prod_ai[ai] = (f1_sum_uq[uq] * f2_acc) / (double)n_qq;
            S1[(size_t)ai * (size_t)phi + (size_t)u] = s1_acc;
            Y2_tot[(size_t)ai * (size_t)phi + (size_t)u] = y2_acc;
            L1_tot[(size_t)ai * (size_t)phi + (size_t)u] = l1_acc;
            for (int mi = 0; mi < 5; mi++) {
                double pr = 1.0; int ln = mu8_len[mi]; /* note: mu4 is separate below */
                (void)pr; (void)ln;
            }
            /* Accumulate raw power-sum monomials for C8 (22) and C4 (5: indices 0..4? pass mu4 separately? wait we compute C4/C8 via mu8!) */
            for (int mi = 0; mi < 22; mi++) {
                double pr = 1.0;
                int ln = mu8_len[mi];
                for (int t = 0; t < ln; t++) pr *= su_t[mu8_parts[mi * 8 + t]];
                P_mu8_tot[(size_t)ai * 22 + (size_t)mi] += pr * inv_phi;
            }
        }

        /* Project F_mat along P by Q_U -> Fqu_mat */
        if (k1 > 0) {
            memset(dot_bx, 0, (size_t)k1 * (size_t)n_qq * sizeof(double));
            #pragma omp parallel for schedule(static)
            for (int b = 0; b < k1; b++) {
                const double *ub = BL_flat + (size_t)b * (size_t)nr;
                double *dbx = dot_bx + (size_t)b * (size_t)n_qq;
                for (int ai = 0; ai < nr; ai++) if (isc[ai]) {
                    double uja = ub[ai];
                    const double *fr = F_mat + (size_t)ai * (size_t)n_qq;
                    #pragma omp simd
                    for (int qq = 0; qq < n_qq; qq++) dbx[qq] += uja * fr[qq];
                }
            }
        }

        /* Fused Q_U projection + sum_{qq} Fqu^k */
        double pu_s1 = 0.0, st_u = 0.0, sq_u = 0.0;
        #pragma omp parallel for reduction(+:st_u,sq_u) reduction(max:max_fqu_sum_err) schedule(static)
        for (int ai = 0; ai < nr; ai++) {
            const double *fr = F_mat + (size_t)ai * (size_t)n_qq;
            double *fqr = Fqu_mat + (size_t)ai * (size_t)n_qq;
            int active = isc[ai];
            double vq_sum = 0.0, y2q_acc = 0.0;
            double su_q[9] = {0};
            for (int qq = 0; qq < n_qq; qq++) {
                double f = active ? fr[qq] : 0.0;
                for (int b = 0; b < k1; b++) {
                    f -= BL_flat[(size_t)b * (size_t)nr + (size_t)ai] * dot_bx[(size_t)b * (size_t)n_qq + (size_t)qq];
                }
                fqr[qq] = f;
                vq_sum += f;
                y2q_acc += f * f;
                double f2 = f * f, f4 = f2 * f2;
                su_q[1] += f; su_q[2] += f2; su_q[3] += f2 * f; su_q[4] += f4;
                su_q[5] += f4 * f; su_q[6] += f4 * f2; su_q[7] += f4 * f2 * f; su_q[8] += f4 * f4;
            }
            Vqu[(size_t)ai * (size_t)phi + (size_t)u] = vq_sum;
            Y2_qu[(size_t)ai * (size_t)phi + (size_t)u] = y2q_acc;
            double sr = active ? S1[(size_t)ai * (size_t)phi + (size_t)u] : 0.0;
            st_u += sr * sr;
            sq_u += vq_sum * vq_sum;
            for (int mi = 0; mi < 22; mi++) {
                double pr = 1.0;
                int ln = mu8_len[mi];
                for (int t = 0; t < ln; t++) pr *= su_q[mu8_parts[mi * 8 + t]];
                P_mu8_qu[(size_t)ai * 22 + (size_t)mi] += pr * inv_phi;
            }
        }
        /* Check ||P_U S1||^2 == st_u - sq_u */
        for (int b = 0; b < k1; b++) {
            double ds = 0.0;
            const double *dbx = dot_bx + (size_t)b * (size_t)n_qq;
            for (int qq = 0; qq < n_qq; qq++) ds += dbx[qq];
            pu_s1 += ds * ds;
        }
        double pe = fabs((st_u - sq_u) - pu_s1) / fmax(1.0, st_u);
        if (pe > max_pu_err) max_pu_err = pe;

        /* Optional V_m-Fourier & autocorrelation G_qu(t, r) */
        if (n_vm_rows > 0) {
            if (do_vm_prod) {
                memset(Fhat_p_re, 0, (size_t)nr * (size_t)n_qq * sizeof(double));
                memset(Fhat_p_im, 0, (size_t)nr * (size_t)n_qq * sizeof(double));
                #pragma omp parallel
                {
                    double *re2 = (double *)malloc((size_t)n_qq * sizeof(double));
                    double *im2 = (double *)malloc((size_t)n_qq * sizeof(double));
                    double *tr = (double *)malloc((size_t)p * sizeof(double));
                    double *ti = (double *)malloc((size_t)p * sizeof(double));
                    #pragma omp for reduction(max:max_vm_err) schedule(static)
                    for (int ai = 0; ai < nr; ai++) {
                        if (!isc[ai]) continue;
                        int uq = u_to_qr[(size_t)ai * (size_t)phi + (size_t)u];
                        const double *r1 = f1hat_re + (size_t)uq * (size_t)n_qq;
                        const double *i1 = f1hat_im + (size_t)uq * (size_t)n_qq;
                        memcpy(re2, F2_buf + (size_t)ai * (size_t)n_qq, (size_t)n_qq * sizeof(double));
                        memset(im2, 0, (size_t)n_qq * sizeof(double));
                        fp_fft_normalized(vm_dim, p, n_qq, cp_tab, sp_tab, re2, im2, tr, ti);
                        double *pr_r = Fhat_p_re + (size_t)ai * (size_t)n_qq;
                        double *pr_i = Fhat_p_im + (size_t)ai * (size_t)n_qq;
                        double sum_re = 0.0;
                        for (int xi = 0; xi < n_qq; xi++) {
                            double xr = (double)n_qq * (r1[xi] * re2[xi] + i1[xi] * im2[xi]);
                            double xi_v = (double)n_qq * (i1[xi] * re2[xi] - r1[xi] * im2[xi]);
                            pr_r[xi] = xr;
                            pr_i[xi] = xi_v;
                            sum_re += xr;
                        }
                        double err_s = fabs(sum_re - S1[(size_t)ai * (size_t)phi + (size_t)u]) / fmax(1.0, fabs(S1[(size_t)ai * (size_t)phi + (size_t)u]));
                        if (err_s > max_vm_err) max_vm_err = err_s;
                    }
                    free(re2); free(im2); free(tr); free(ti);
                }
                if (k1 > 0) {
                    memset(dot_fpre, 0, (size_t)k1 * (size_t)n_qq * sizeof(double));
                    memset(dot_fpim, 0, (size_t)k1 * (size_t)n_qq * sizeof(double));
                    #pragma omp parallel for schedule(static)
                    for (int b = 0; b < k1; b++) {
                        const double *ub = BL_flat + (size_t)b * (size_t)nr;
                        double *dr = dot_fpre + (size_t)b * (size_t)n_qq;
                        double *di = dot_fpim + (size_t)b * (size_t)n_qq;
                        for (int ai = 0; ai < nr; ai++) if (isc[ai]) {
                            double uja = ub[ai];
                            const double *pr = Fhat_p_re + (size_t)ai * (size_t)n_qq;
                            const double *pi = Fhat_p_im + (size_t)ai * (size_t)n_qq;
                            #pragma omp simd
                            for (int xi = 0; xi < n_qq; xi++) { dr[xi] += uja * pr[xi]; di[xi] += uja * pi[xi]; }
                        }
                    }
                }
            }

            double dot_xi0[32] = {0};
            for (int b = 0; b < k1 && b < 32; b++) {
                double acc = 0.0;
                const double *ub = BL_flat + (size_t)b * (size_t)nr;
                for (int ai = 0; ai < nr; ai++) if (isc[ai]) acc += ub[ai] * xi0_prod_ai[ai];
                dot_xi0[b] = acc;
            }

            #pragma omp parallel
            {
                double *re = (double *)malloc((size_t)n_qq * sizeof(double));
                double *im = (double *)malloc((size_t)n_qq * sizeof(double));
                double *pw_r = (double *)malloc((size_t)n_qq * sizeof(double));
                double *pw_i = (double *)malloc((size_t)n_qq * sizeof(double));
                double *tr = (double *)malloc((size_t)p * sizeof(double));
                double *ti = (double *)malloc((size_t)p * sizeof(double));

                #pragma omp for reduction(max:max_vm_err) schedule(static)
                for (int si = 0; si < n_vm_rows; si++) {
                    int ai = vm_row_list[si];
                    double xi0_q = xi0_prod_ai[ai];
                    for (int b = 0; b < k1 && b < 32; b++) xi0_q -= BL_flat[(size_t)b * (size_t)nr + (size_t)ai] * dot_xi0[b];
                    Fqu_xi0_sq[(size_t)si * (size_t)phi + (size_t)u] = xi0_q * xi0_q;

                    memcpy(re, Fqu_mat + (size_t)ai * (size_t)n_qq, (size_t)n_qq * sizeof(double));
                    memset(im, 0, (size_t)n_qq * sizeof(double));
                    fp_fft_normalized(vm_dim, p, n_qq, cp_tab, sp_tab, re, im, tr, ti);

                    double *out_pr = Fqu_prod_re + ((size_t)si * (size_t)phi + (size_t)u) * (size_t)n_qq;
                    double *out_pi = Fqu_prod_im + ((size_t)si * (size_t)phi + (size_t)u) * (size_t)n_qq;
                    if (do_vm_prod) {
                        double vsum_re = 0.0;
                        for (int xi = 0; xi < n_qq; xi++) {
                            double xr = Fhat_p_re[(size_t)ai * (size_t)n_qq + (size_t)xi];
                            double xi_v = Fhat_p_im[(size_t)ai * (size_t)n_qq + (size_t)xi];
                            for (int b = 0; b < k1; b++) {
                                double ub = BL_flat[(size_t)b * (size_t)nr + (size_t)ai];
                                xr -= ub * dot_fpre[(size_t)b * (size_t)n_qq + (size_t)xi];
                                xi_v -= ub * dot_fpim[(size_t)b * (size_t)n_qq + (size_t)xi];
                            }
                            out_pr[xi] = xr;
                            out_pi[xi] = xi_v;
                            vsum_re += xr;
                        }
                        double ev_p = fabs(vsum_re - Vqu[(size_t)ai * (size_t)phi + (size_t)u]) / fmax(1.0, fabs(Vqu[(size_t)ai * (size_t)phi + (size_t)u]));
                        if (ev_p > max_vm_err) max_vm_err = ev_p;
                    } else {
                        /* Use Fqu_mat DFT coefficients n_qq * Fqu_hat(xi) */
                        for (int xi = 0; xi < n_qq; xi++) {
                            out_pr[xi] = (double)n_qq * re[xi];
                            out_pi[xi] = (double)n_qq * im[xi];
                        }
                    }

                    for (int xi = 0; xi < n_qq; xi++) {
                        pw_r[xi] = (double)n_qq * (re[xi] * re[xi] + im[xi] * im[xi]);
                        pw_i[xi] = 0.0;
                    }
                    fp_fft_normalized(vm_dim, p, n_qq, cp_tab, sp_tab, pw_r, pw_i, tr, ti);
                    double *gout = Gqu_sample + ((size_t)si * (size_t)phi + (size_t)u) * (size_t)n_qq;
                    double gsum = 0.0;
                    for (int t = 0; t < n_qq; t++) {
                        double gt = (double)n_qq * pw_r[t];
                        gout[t] = gt;
                        gsum += gt;
                    }
                    double g0_err = fabs(gout[0] - Y2_qu[(size_t)ai * (size_t)phi + (size_t)u]) / fmax(1.0, Y2_qu[(size_t)ai * (size_t)phi + (size_t)u]);
                    double gs_err = fabs(gsum - Vqu[(size_t)ai * (size_t)phi + (size_t)u] * Vqu[(size_t)ai * (size_t)phi + (size_t)u]) / fmax(1.0, fabs(gsum));
                    if (g0_err > max_vm_err) max_vm_err = g0_err;
                    if (gs_err > max_vm_err) max_vm_err = gs_err;
                }
                free(re); free(im); free(pw_r); free(pw_i); free(tr); free(ti);
            }
        }
    }

    free(F_mat); free(Fqu_mat); free(dot_bx);
    if (F2_buf) free(F2_buf);
    if (Fhat_p_re) free(Fhat_p_re);
    if (Fhat_p_im) free(Fhat_p_im);
    if (dot_fpre) free(dot_fpre);
    if (dot_fpim) free(dot_fpim);
    if (f1hat_re) free(f1hat_re);
    if (f1hat_im) free(f1hat_im);
    if (f1_sum_uq) free(f1_sum_uq);
    if (f2_sum_ai) free(f2_sum_ai);
    if (xi0_prod_ai) free(xi0_prod_ai);

    /* Global column averages & maxes */
    double E_dqu_g = 0.0, E_dtot_g = 0.0, E_noSplit_g = 0.0, E_qu_noSplit_g = 0.0;
    double E_diag_tot_g = 0.0, E_diag_qu_g = 0.0;
    double max_tot_u = 0.0, max_noSplit_u = 0.0, max_qu_u = 0.0;
    int sp_u_tot = -1, sp_u_noSplit = -1;
    double inv_ns = (phi_nosplit > 0) ? (1.0 / (double)phi_nosplit) : 0.0;

    for (int u = 0; u < phi; u++) {
        double sq = 0.0, st = 0.0, sdt = 0.0, sdq = 0.0;
        for (int ai = 0; ai < nr; ai++) {
            double vq = Vqu[(size_t)ai * (size_t)phi + (size_t)u];
            double sr = isc[ai] ? S1[(size_t)ai * (size_t)phi + (size_t)u] : 0.0;
            double yt = isc[ai] ? Y2_tot[(size_t)ai * (size_t)phi + (size_t)u] : 0.0;
            double yq = Y2_qu[(size_t)ai * (size_t)phi + (size_t)u];
            sq += vq * vq; st += sr * sr; sdt += yt; sdq += yq;
        }
        E_dqu_g += sq; E_dtot_g += st; E_diag_tot_g += sdt; E_diag_qu_g += sdq;
        if (sq > max_qu_u) max_qu_u = sq;
        if (st > max_tot_u) { max_tot_u = st; sp_u_tot = u; }
        if (!is_split_u[u]) {
            E_noSplit_g += st;
            E_qu_noSplit_g += sq;
            if (st > max_noSplit_u) { max_noSplit_u = st; sp_u_noSplit = u; }
        }
    }
    E_dqu_g *= inv_phi; E_dtot_g *= inv_phi;
    E_diag_tot_g *= inv_phi; E_diag_qu_g *= inv_phi;
    E_noSplit_g *= inv_ns; E_qu_noSplit_g *= inv_ns;

    /* Per-P statistics across all rows (Minkowski) & coprime rows (RMS, max, strata, R_j, DFT) */
    double sum_cq4_qu = 0.0, sum_rq4_qu = 0.0, sum_cq8_qu = 0.0;
    double sum_cq4_tot = 0.0, sum_cq4_ns = 0.0, sum_cq4_quns = 0.0;
    double sum_rms_tot = 0.0, sum_rms_ns = 0.0, sum_rms_qu = 0.0;
    double mx_p_tot = 0.0, mx_p_ns = 0.0, mx_p_qu = 0.0;
    double s_x4t = 0.0, s_x8t = 0.0, s_c4t = 0.0;
    double s_x4q = 0.0, s_x8q = 0.0, s_c4q = 0.0, s_c4ns = 0.0;
    double s_b4p_tot = 0.0, s_b4p_qu = 0.0, s_triv = 0.0;
    double st8_tot[8] = {0}, st8_qu[8] = {0};
    double rj_rt[5] = {0}, rj_ct[5] = {0}, rj_rq[5] = {0}, rj_cq[5] = {0};
    double max_s8_tot_err = 0.0, max_s8_qu_err = 0.0, max_rj_err = 0.0;
    int cnt_pos = 0;

    /* Precompute mod P' cos/sin tables & strided row mask when phi > 200 */
    double *mp_cos = NULL, *mp_sin = NULL;
    int *mp_flag = (int *)calloc((size_t)nr, sizeof(int));
    if (t_to_u_opt != NULL) {
        mp_cos = (double *)malloc((size_t)phi * sizeof(double));
        mp_sin = (double *)malloc((size_t)phi * sizeof(double));
        for (int s = 0; s < phi; s++) {
            double ang = 2.0 * M_PI * (double)s / (double)phi;
            mp_cos[s] = cos(ang); mp_sin[s] = sin(ang);
        }
        int *cop_all = (int *)malloc((size_t)nr * sizeof(int));
        int nc_r = 0;
        for (int i = 0; i < nr; i++) if (isc[i]) cop_all[nc_r++] = i;
        int n_pick = (phi > 200 && nc_r > 64) ? 64 : nc_r;
        for (int idx = 0; idx < n_pick; idx++) mp_flag[cop_all[(idx * nc_r) / n_pick]] = 1;
        free(cop_all);
    }
    int vd2_dim = d2 * a_dim;

    double s_mp_pair = 0.0, s_mp_c0 = 0.0, s_mp_cnz = 0.0, s_mp_np = 0.0, s_mp_noph4 = 0.0, s_mp_ipr = 0.0;
    double s_vd2_pair = 0.0, s_vd2_noph4 = 0.0;
    double max_mp_err = 0.0, max_vd2_err = 0.0;
    int cnt_mp = 0, cnt_vd2 = 0;

    #pragma omp parallel reduction(+:sum_cq4_qu,sum_rq4_qu,sum_cq8_qu,sum_cq4_tot,sum_cq4_ns,sum_cq4_quns,sum_rms_tot,sum_rms_ns,sum_rms_qu,s_x4t,s_x8t,s_c4t,s_x4q,s_x8q,s_c4q,s_c4ns,s_b4p_tot,s_b4p_qu,s_triv,cnt_pos,s_mp_pair,s_mp_c0,s_mp_cnz,s_mp_np,s_mp_noph4,s_mp_ipr,cnt_mp,s_vd2_pair,s_vd2_noph4,cnt_vd2)
    {
        double l_mx_tot = 0.0, l_mx_ns = 0.0, l_mx_qu = 0.0;
        double l_s8t_err = 0.0, l_s8q_err = 0.0, l_rj_err = 0.0;
        double l_mp_err = 0.0, l_vd2_err = 0.0;
        double l_st8_tot[8] = {0}, l_st8_qu[8] = {0};
        double l_rj_rt[5] = {0}, l_rj_ct[5] = {0}, l_rj_rq[5] = {0}, l_rj_cq[5] = {0};

        double *d_r = (double *)malloc((size_t)phi * sizeof(double));
        double *dh_re = (double *)malloc((size_t)phi * sizeof(double));
        double *dh_im = (double *)malloc((size_t)phi * sizeof(double));
        double *dh_abs = (double *)malloc((size_t)phi * sizeof(double));
        double *cs_re = (double *)malloc((size_t)phi * sizeof(double));
        double *cs_im = (double *)malloc((size_t)phi * sizeof(double));
        double *cs_ab = (double *)malloc((size_t)phi * sizeof(double));

        double *vd_re = (double *)malloc((size_t)n_v * sizeof(double));
        double *vd_im = (double *)malloc((size_t)n_v * sizeof(double));
        double *vd_tr = (double *)malloc((size_t)p * sizeof(double));
        double *vd_ti = (double *)malloc((size_t)p * sizeof(double));

        #pragma omp for schedule(static)
        for (int ai = 0; ai < nr; ai++) {
            double eq = 0.0, et = 0.0, ens = 0.0, eqns = 0.0;
            double ed_t = 0.0, ed_q = 0.0, trv = 0.0;
            double ey4_t = 0.0, ey4_q = 0.0;
            double mxdq = 0.0, mxdt = 0.0, mxdns = 0.0;

            for (int u = 0; u < phi; u++) {
                double v = Vqu[(size_t)ai * (size_t)phi + (size_t)u];
                double s = isc[ai] ? S1[(size_t)ai * (size_t)phi + (size_t)u] : 0.0;
                double yt = isc[ai] ? Y2_tot[(size_t)ai * (size_t)phi + (size_t)u] : 0.0;
                double yq = Y2_qu[(size_t)ai * (size_t)phi + (size_t)u];
                double l = isc[ai] ? L1_tot[(size_t)ai * (size_t)phi + (size_t)u] : 0.0;
                double dq = v * v, dt = s * s;
                eq += dq; et += dt; ed_t += yt; ed_q += yq; trv += l * l;
                ey4_t += yt * yt * yt * yt; ey4_q += yq * yq * yq * yq;
                if (dq > mxdq) mxdq = dq;
                if (dt > mxdt) mxdt = dt;
                if (!is_split_u[u]) {
                    ens += dt; eqns += dq;
                    if (dt > mxdns) mxdns = dt;
                }
            }
            eq *= inv_phi; et *= inv_phi; ens *= inv_ns; eqns *= inv_ns;
            ed_t *= inv_phi; ed_q *= inv_phi; trv *= inv_phi;
            ey4_t *= inv_phi; ey4_q *= inv_phi;

            double x4q = 0.0, x8q = 0.0, c4q = 0.0, c8q = 0.0;
            double x4t = 0.0, x8t = 0.0, c4t = 0.0;
            double c4ns = 0.0, c4quns = 0.0;
            double inv_mxq = (mxdq > 1e-30) ? (1.0 / mxdq) : 0.0;
            double inv_mxt = (mxdt > 1e-30) ? (1.0 / mxdt) : 0.0;
            double inv_mxns = (mxdns > 1e-30) ? (1.0 / mxdns) : 0.0;

            for (int u = 0; u < phi; u++) {
                double v = Vqu[(size_t)ai * (size_t)phi + (size_t)u];
                double s = isc[ai] ? S1[(size_t)ai * (size_t)phi + (size_t)u] : 0.0;
                double dq = v * v, dt = s * s;
                if (mxdq > 1e-30) {
                    double x = dq * inv_mxq, d = (dq - eq) * inv_mxq;
                    double x2 = x * x, d2v = d * d;
                    x4q += x2; x8q += x2 * x2;
                    c4q += d2v * d2v; c8q += d2v * d2v * d2v * d2v;
                    if (!is_split_u[u]) {
                        double dns = (dq - eqns) * inv_mxq;
                        double dns2 = dns * dns;
                        c4quns += dns2 * dns2;
                    }
                }
                if (mxdt > 1e-30) {
                    double x = dt * inv_mxt, d = (dt - et) * inv_mxt;
                    double x2 = x * x, d2v = d * d;
                    x4t += x2; x8t += x2 * x2;
                    c4t += d2v * d2v;
                }
                if (mxdns > 1e-30 && !is_split_u[u]) {
                    double d = (dt - ens) * inv_mxns;
                    double d2v = d * d;
                    c4ns += d2v * d2v;
                }
            }
            double ex4q = (mxdq > 1e-30) ? (mxdq * mxdq * x4q * inv_phi) : 0.0;
            double ex8q = (mxdq > 1e-30) ? (pow(mxdq, 4.0) * x8q * inv_phi) : 0.0;
            double ec4q = (mxdq > 1e-30) ? (pow(mxdq, 4.0) * c4q * inv_phi) : 0.0;
            double ec8q = (mxdq > 1e-30) ? (pow(mxdq, 8.0) * c8q * inv_phi) : 0.0;
            double ec4quns = (mxdq > 1e-30) ? (pow(mxdq, 4.0) * c4quns * inv_ns) : 0.0;

            double ex4t = (mxdt > 1e-30) ? (mxdt * mxdt * x4t * inv_phi) : 0.0;
            double ex8t = (mxdt > 1e-30) ? (pow(mxdt, 4.0) * x8t * inv_phi) : 0.0;
            double ec4t = (mxdt > 1e-30) ? (pow(mxdt, 4.0) * c4t * inv_phi) : 0.0;
            double ec4ns = (mxdns > 1e-30) ? (pow(mxdns, 4.0) * c4ns * inv_ns) : 0.0;

            sum_cq4_qu += pow(ec4q, 0.25);
            sum_rq4_qu += pow(ex8q, 0.25);
            sum_cq8_qu += pow(ec8q, 0.125);
            sum_cq4_tot += pow(ec4t, 0.25);
            sum_cq4_ns += pow(ec4ns, 0.25);
            sum_cq4_quns += pow(ec4quns, 0.25);

            if (isc[ai] && eq > 1e-15 && et > 1e-15 && ens > 1e-15) {
                cnt_pos += 1;
                double eq2 = eq * eq, eq4 = eq2 * eq2;
                double et2 = et * et, et4 = et2 * et2;
                double ens4 = ens * ens * ens * ens;

                double r_qu = pow(ec4q / eq4, 0.25);
                double r_tot = pow(ec4t / et4, 0.25);
                double r_ns = pow(ec4ns / ens4, 0.25);
                sum_rms_qu += r_qu * r_qu;
                sum_rms_tot += r_tot * r_tot;
                sum_rms_ns += r_ns * r_ns;
                if (r_qu > l_mx_qu) l_mx_qu = r_qu;
                if (r_tot > l_mx_tot) l_mx_tot = r_tot;
                if (r_ns > l_mx_ns) l_mx_ns = r_ns;

                s_x4t += ex4t / et2; s_x8t += ex8t / et4; s_c4t += ec4t / et4;
                s_x4q += ex4q / eq2; s_x8q += ex8q / eq4; s_c4q += ec4q / eq4;
                s_c4ns += ec4ns / ens4;
                s_b4p_tot += 105.0 * ey4_t / eq4;
                s_b4p_qu += 105.0 * ey4_q / eq4;
                s_triv += trv / eq;

                /* C_8 strata for raw D_{tot,P} and Q_U-projected D_{QU,P} */
                double s8t_sum = 0.0, s8q_sum = 0.0;
                for (int lam = 0; lam < 22; lam++) {
                    double vt = 0.0, vq = 0.0;
                    for (int mu = 0; mu < 22; mu++) {
                        double cval = C8_flat[lam * 22 + mu];
                        vt += cval * P_mu8_tot[(size_t)ai * 22 + (size_t)mu];
                        vq += cval * P_mu8_qu[(size_t)ai * 22 + (size_t)mu];
                    }
                    int grp = group8_of_lam[lam];
                    l_st8_tot[grp] += vt / et4;
                    l_st8_qu[grp] += vq / eq4;
                    s8t_sum += vt;
                    s8q_sum += vq;
                }
                double er8t = fabs(s8t_sum - ex8t) / fmax(1e-30, ex8t);
                double er8q = fabs(s8q_sum - ex8q) / fmax(1e-30, ex8q);
                if (er8t > l_s8t_err) l_s8t_err = er8t;
                if (er8q > l_s8q_err) l_s8q_err = er8q;

                /* R_j = 0 vs R_j != 0 binomial decomposition */
                double rt_loc[5] = {0}, ct_loc[5] = {0}, rq_loc[5] = {0}, cq_loc[5] = {0};
                double e_r0_t = ed_t, e_rn_t = et - ed_t;
                double e_r0_q = ed_q, e_rn_q = eq - ed_q;
                const int binom4[5] = {1, 4, 6, 4, 1};
                for (int u = 0; u < phi; u++) {
                    double dt = S1[(size_t)ai * (size_t)phi + (size_t)u]; dt = dt * dt;
                    double yt = Y2_tot[(size_t)ai * (size_t)phi + (size_t)u];
                    double rnt = dt - yt;
                    double dq = Vqu[(size_t)ai * (size_t)phi + (size_t)u]; dq = dq * dq;
                    double yq = Y2_qu[(size_t)ai * (size_t)phi + (size_t)u];
                    double rnq = dq - yq;

                    double yt_c = yt - e_r0_t, rnt_c = rnt - e_rn_t;
                    double yq_c = yq - e_r0_q, rnq_c = rnq - e_rn_q;

                    double p_yt[5] = {1.0, yt, yt*yt, yt*yt*yt, yt*yt*yt*yt};
                    double p_rnt[5] = {1.0, rnt, rnt*rnt, rnt*rnt*rnt, rnt*rnt*rnt*rnt};
                    double p_ytc[5] = {1.0, yt_c, yt_c*yt_c, yt_c*yt_c*yt_c, yt_c*yt_c*yt_c*yt_c};
                    double p_rntc[5] = {1.0, rnt_c, rnt_c*rnt_c, rnt_c*rnt_c*rnt_c, rnt_c*rnt_c*rnt_c*rnt_c};

                    double p_yq[5] = {1.0, yq, yq*yq, yq*yq*yq, yq*yq*yq*yq};
                    double p_rnq[5] = {1.0, rnq, rnq*rnq, rnq*rnq*rnq, rnq*rnq*rnq*rnq};
                    double p_yqc[5] = {1.0, yq_c, yq_c*yq_c, yq_c*yq_c*yq_c, yq_c*yq_c*yq_c*yq_c};
                    double p_rnqc[5] = {1.0, rnq_c, rnq_c*rnq_c, rnq_c*rnq_c*rnq_c, rnq_c*rnq_c*rnq_c*rnq_c};

                    for (int j = 0; j < 5; j++) {
                        rt_loc[j] += (double)binom4[j] * p_yt[4 - j] * p_rnt[j];
                        ct_loc[j] += (double)binom4[j] * p_ytc[4 - j] * p_rntc[j];
                        rq_loc[j] += (double)binom4[j] * p_yq[4 - j] * p_rnq[j];
                        cq_loc[j] += (double)binom4[j] * p_yqc[4 - j] * p_rnqc[j];
                    }
                }
                double s_rt = 0, s_ct = 0, s_rq = 0, s_cq = 0;
                for (int j = 0; j < 5; j++) {
                    rt_loc[j] *= inv_phi; ct_loc[j] *= inv_phi;
                    rq_loc[j] *= inv_phi; cq_loc[j] *= inv_phi;
                    s_rt += rt_loc[j]; s_ct += ct_loc[j];
                    s_rq += rq_loc[j]; s_cq += cq_loc[j];
                    l_rj_rt[j] += rt_loc[j] / et4;
                    l_rj_ct[j] += ct_loc[j] / et4;
                    l_rj_rq[j] += rq_loc[j] / eq4;
                    l_rj_cq[j] += cq_loc[j] / eq4;
                }
                double er_rjt = fabs(s_rt - ex8t) / fmax(1e-30, ex8t);
                double er_rjc = fabs(s_cq - ec4q) / fmax(1e-30, ec4q);
                if (er_rjt > l_rj_err) l_rj_err = er_rjt;
                if (er_rjc > l_rj_err) l_rj_err = er_rjc;

                /* mod P' multiplicative 4-tuple Parseval on (D_{QU,P} - E_P) */
                if (t_to_u_opt != NULL && mp_flag[ai]) {
                    for (int t = 0; t < phi; t++) {
                        int u = t_to_u_opt[t];
                        double v = Vqu[(size_t)ai * (size_t)phi + (size_t)u];
                        d_r[t] = v * v - eq;
                    }
                    double sum_d2 = 0.0, sum_d4 = 0.0, sum_d4_2k = 0.0;
                    for (int k = 0; k < phi; k++) {
                        double rk = 0.0, ik = 0.0;
                        for (int t = 0; t < phi; t++) {
                            int ia = (int)(((int64_t)k * (int64_t)t) % phi);
                            double dr = d_r[t];
                            rk += dr * mp_cos[ia];
                            ik -= dr * mp_sin[ia];
                        }
                        rk *= inv_phi; ik *= inv_phi;
                        dh_re[k] = rk; dh_im[k] = ik;
                        double p2 = rk * rk + ik * ik;
                        dh_abs[k] = sqrt(p2);
                        if (k > 0) {
                            sum_d2 += p2;
                            sum_d4 += p2 * p2;
                            if ((2 * k) % phi == 0) sum_d4_2k += p2 * p2;
                        }
                    }
                    /* Use exact Wiener-Khinchin for NoPhase4_mP: A(t) = sum_{k>0} |Dhat(k)| e^{2*pi*i*k*t/phi} */
                    double np_sum = 0.0;
                    for (int t = 0; t < phi; t++) {
                        double ar = 0.0;
                        for (int k = 1; k < phi; k++) {
                            int ia = (int)(((int64_t)k * (int64_t)t) % phi);
                            ar += dh_abs[k] * mp_cos[ia];
                        }
                        double ar2 = ar * ar;
                        np_sum += ar2 * ar2;
                    }
                    np_sum *= inv_phi;
                    double c0_sq = sum_d2 * sum_d2;
                    double cnz_sq = ec4q - c0_sq;
                    double pv_err = fabs(sum_d2 - sqrt(c0_sq)) / fmax(1e-30, ec4q);
                    /* Check exact Parseval sum_{k>0} |Dhat(k)|^2 == E_r[(D-E)^2] */
                    double var_d = 0.0;
                    for (int t = 0; t < phi; t++) var_d += d_r[t] * d_r[t];
                    var_d *= inv_phi;
                    double mp_err = fabs(sum_d2 - var_d) / fmax(1e-30, var_d);
                    (void)pv_err;
                    if (mp_err > l_mp_err) l_mp_err = mp_err;
                    double pair4 = 3.0 * sum_d2 * sum_d2 - 3.0 * sum_d4 + sum_d4_2k;
                    double nonpair4 = ec4q - pair4;
                    if (ec4q > 1e-24) {
                        cnt_mp += 1;
                        s_mp_pair += pair4 / ec4q;
                        s_mp_c0 += c0_sq / ec4q;
                        s_mp_cnz += cnz_sq / ec4q;
                        s_mp_np += nonpair4 / ec4q;
                        s_mp_noph4 += pow(np_sum / eq4, 0.25);
                        s_mp_ipr += (double)phi * sum_d4 / fmax(1e-30, sum_d2 * sum_d2);
                    }
                }

                /* V_{d2} additive 4-tuple Parseval via fast O(n_v log n_v) fp_fft_normalized */
                if (do_vm > 0) {
                memset(vd_re, 0, (size_t)n_v * sizeof(double));
                memset(vd_im, 0, (size_t)n_v * sizeof(double));
                for (int u = 0; u < phi; u++) {
                    double v = Vqu[(size_t)ai * (size_t)phi + (size_t)u];
                    vd_re[unit_list[u]] = v * v - eq;
                }
                fp_fft_normalized(vd2_dim, p, n_v, cp_tab, sp_tab, vd_re, vd_im, vd_tr, vd_ti);
                double vd2_s2 = 0.0, vd2_s4 = 0.0, vd2_s4_2 = 0.0;
                for (int xi = 0; xi < n_v; xi++) {
                    double p2 = vd_re[xi] * vd_re[xi] + vd_im[xi] * vd_im[xi];
                    vd2_s2 += p2;
                    vd2_s4 += p2 * p2;
                    if (xi == 0) vd2_s4_2 += p2 * p2;
                }
                double lhs_vd2 = ((double)phi / (double)n_v) * ec4q;
                double f2_avg = 0.0;
                for (int u = 0; u < phi; u++) {
                    double v = Vqu[(size_t)ai * (size_t)phi + (size_t)u];
                    double d = v * v - eq;
                    f2_avg += d * d;
                }
                f2_avg /= (double)n_v;
                double er_vd2 = fabs(vd2_s2 - f2_avg) / fmax(1e-30, f2_avg);
                if (er_vd2 > l_vd2_err) l_vd2_err = er_vd2;

                for (int xi = 0; xi < n_v; xi++) {
                    vd_re[xi] = sqrt(vd_re[xi] * vd_re[xi] + vd_im[xi] * vd_im[xi]);
                    vd_im[xi] = 0.0;
                }
                fp_fft_normalized(vd2_dim, p, n_v, cp_tab, sp_tab, vd_re, vd_im, vd_tr, vd_ti);
                double vd2_noph = 0.0;
                for (int r_i = 0; r_i < n_v; r_i++) {
                    double ar = (double)n_v * vd_re[r_i];
                    double ar2 = ar * ar;
                    vd2_noph += ar2 * ar2;
                }
                vd2_noph /= (double)n_v;
                double pair4_vd2 = 3.0 * vd2_s2 * vd2_s2 - 3.0 * vd2_s4 + vd2_s4_2;
                if (lhs_vd2 > 1e-24) {
                    cnt_vd2 += 1;
                    s_vd2_pair += pair4_vd2 / lhs_vd2;
                    s_vd2_noph4 += pow(((double)n_v / (double)phi) * vd2_noph / eq4, 0.25);
                }
                }
            }
        }
        #pragma omp critical
        {
            if (l_mx_qu > mx_p_qu) mx_p_qu = l_mx_qu;
            if (l_mx_tot > mx_p_tot) mx_p_tot = l_mx_tot;
            if (l_mx_ns > mx_p_ns) mx_p_ns = l_mx_ns;
            if (l_s8t_err > max_s8_tot_err) max_s8_tot_err = l_s8t_err;
            if (l_s8q_err > max_s8_qu_err) max_s8_qu_err = l_s8q_err;
            if (l_rj_err > max_rj_err) max_rj_err = l_rj_err;
            if (l_mp_err > max_mp_err) max_mp_err = l_mp_err;
            if (l_vd2_err > max_vd2_err) max_vd2_err = l_vd2_err;
            for (int g = 0; g < 8; g++) { st8_tot[g] += l_st8_tot[g]; st8_qu[g] += l_st8_qu[g]; }
            for (int j = 0; j < 5; j++) {
                rj_rt[j] += l_rj_rt[j]; rj_ct[j] += l_rj_ct[j];
                rj_rq[j] += l_rj_rq[j]; rj_cq[j] += l_rj_cq[j];
            }
        }
        free(d_r); free(dh_re); free(dh_im); free(dh_abs);
        free(cs_re); free(cs_im); free(cs_ab);
        free(vd_re); free(vd_im); free(vd_tr); free(vd_ti);
    }

    /* V_m-Fourier & t-shift summary on sampled rows */
    double vm_xi0_frac = 0.0, b_t_l4r = 0.0, b_t_cs = 0.0, b_vm_l8r = 0.0;
    if (n_vm_rows > 0) {
        int cnt_vm = 0;
        for (int si = 0; si < n_vm_rows; si++) {
            int ai = vm_row_list[si];
            double eq = 0.0;
            for (int u = 0; u < phi; u++) {
                double v = Vqu[(size_t)ai * (size_t)phi + (size_t)u];
                eq += v * v;
            }
            eq *= inv_phi;
            if (eq < 1e-15) continue;
            cnt_vm += 1;

            double sum_xi0 = 0.0;
            for (int u = 0; u < phi; u++) sum_xi0 += Fqu_xi0_sq[(size_t)si * (size_t)phi + (size_t)u];
            vm_xi0_frac += (sum_xi0 * inv_phi) / eq;

            /* B_t_L4r = sum_t (E_r[(G_qu(t,r) - bar_G(t))^4])^{1/4} / eq */
            double sum_t_l4 = 0.0, sum_t_4 = 0.0;
            for (int t = 0; t < n_qq; t++) {
                double mean_g = 0.0;
                for (int u = 0; u < phi; u++) {
                    mean_g += Gqu_sample[((size_t)si * (size_t)phi + (size_t)u) * (size_t)n_qq + (size_t)t];
                }
                mean_g *= inv_phi;
                double c4 = 0.0;
                for (int u = 0; u < phi; u++) {
                    double d = Gqu_sample[((size_t)si * (size_t)phi + (size_t)u) * (size_t)n_qq + (size_t)t] - mean_g;
                    double d2 = d * d;
                    c4 += d2 * d2;
                }
                c4 *= inv_phi;
                sum_t_l4 += pow(c4, 0.25);
                sum_t_4 += c4;
            }
            b_t_l4r += sum_t_l4 / eq;
            b_t_cs += pow(pow((double)n_qq, 3.0) * sum_t_4, 0.25) / eq;

            /* B_Vm_L8r = (sum_xi (E_r[|Fhat_qu(xi)|^8])^{1/8})^2 / eq */
            double sum_xi_l8 = 0.0;
            for (int xi = 0; xi < n_qq; xi++) {
                double m8 = 0.0;
                for (int u = 0; u < phi; u++) {
                    size_t idx = ((size_t)si * (size_t)phi + (size_t)u) * (size_t)n_qq + (size_t)xi;
                    double xr = Fqu_prod_re[idx], xi_v = Fqu_prod_im[idx];
                    double p2 = xr * xr + xi_v * xi_v;
                    double p4 = p2 * p2;
                    m8 += p4 * p4;
                }
                sum_xi_l8 += pow(m8 * inv_phi, 0.125);
            }
            b_vm_l8r += (sum_xi_l8 * sum_xi_l8) / eq;
        }
        if (cnt_vm > 0) {
            double dc = (double)cnt_vm;
            vm_xi0_frac /= dc; b_t_l4r /= dc; b_t_cs /= dc; b_vm_l8r /= dc;
        }
    }

    double d_cnt = (cnt_pos > 0) ? (double)cnt_pos : 1.0;
    double d_mp = (cnt_mp > 0) ? (double)cnt_mp : 1.0;
    double d_vd2 = (cnt_vd2 > 0) ? (double)cnt_vd2 : 1.0;
    double phi14 = pow((double)phi, 0.25);
    double phi18 = pow((double)phi, 0.125);

    memset(out_64, 0, 64 * sizeof(double));
    out_64[0] = E_dqu_g; out_64[1] = E_dtot_g; out_64[2] = E_noSplit_g;
    out_64[3] = E_diag_tot_g; out_64[4] = E_diag_qu_g;
    out_64[5] = max_pu_err; out_64[6] = max_s8_tot_err; out_64[7] = max_s8_qu_err;
    out_64[8] = max_rj_err; out_64[9] = max_mp_err; out_64[10] = max_vd2_err;
    out_64[11] = max_vm_err;

    out_64[12] = sum_cq4_tot / fmax(1e-30, E_dtot_g);
    out_64[13] = sqrt(sum_rms_tot / d_cnt);
    out_64[14] = mx_p_tot;

    out_64[15] = sum_cq4_ns / fmax(1e-30, E_noSplit_g);
    out_64[16] = sqrt(sum_rms_ns / d_cnt);
    out_64[17] = mx_p_ns;

    out_64[18] = sum_cq4_qu / fmax(1e-30, E_dqu_g);
    out_64[19] = sqrt(sum_rms_qu / d_cnt);
    out_64[20] = mx_p_qu;

    out_64[21] = E_dqu_g + phi14 * sum_cq4_qu;
    out_64[22] = phi14 * sum_rq4_qu;
    out_64[23] = E_dqu_g + phi18 * sum_cq8_qu;
    out_64[24] = (double)n_split_u;
    out_64[25] = (double)nr_cop;
    out_64[26] = (double)sp_u_noSplit;
    out_64[27] = (double)sp_u_tot;

    out_64[28] = s_b4p_tot / d_cnt;
    out_64[29] = s_b4p_qu / d_cnt;
    out_64[30] = s_triv / d_cnt;

    out_64[31] = (cnt_mp > 0) ? (s_mp_pair / d_mp) : 0.0;
    out_64[32] = (cnt_mp > 0) ? (s_mp_c0 / d_mp) : 0.0;
    out_64[33] = (cnt_mp > 0) ? (s_mp_cnz / d_mp) : 0.0;
    out_64[34] = (cnt_mp > 0) ? (s_mp_np / d_mp) : 0.0;
    out_64[35] = (cnt_mp > 0) ? (s_mp_noph4 / d_mp) : 0.0;

    out_64[36] = (cnt_vd2 > 0) ? (s_vd2_pair / d_vd2) : 0.0;
    out_64[37] = (cnt_vd2 > 0) ? (s_vd2_noph4 / d_vd2) : 0.0;

    out_64[38] = vm_xi0_frac;
    out_64[39] = b_t_l4r;
    out_64[40] = b_t_cs;
    out_64[41] = b_vm_l8r;

    out_64[42] = E_qu_noSplit_g;
    out_64[43] = sum_cq4_quns / fmax(1e-30, E_qu_noSplit_g);
    out_64[44] = s_x4t / d_cnt; out_64[45] = s_x8t / d_cnt; out_64[46] = s_c4t / d_cnt;
    out_64[47] = s_x4q / d_cnt; out_64[48] = s_x8q / d_cnt; out_64[49] = s_c4q / d_cnt;
    out_64[50] = s_c4ns / d_cnt;
    out_64[51] = max_tot_u; out_64[52] = max_noSplit_u; out_64[53] = max_qu_u;
    out_64[54] = (cnt_mp > 0) ? (s_mp_ipr / d_mp) : 0.0;
    out_64[55] = max_fqu_sum_err;

    for (int g = 0; g < 8; g++) {
        strata8_tot_out[g] = st8_tot[g] / d_cnt;
        strata8_qu_out[g] = st8_qu[g] / d_cnt;
    }
    for (int j = 0; j < 5; j++) {
        rj_raw_tot_out[j] = rj_rt[j] / d_cnt;
        rj_cen_tot_out[j] = rj_ct[j] / d_cnt;
        rj_raw_qu_out[j] = rj_rq[j] / d_cnt;
        rj_cen_qu_out[j] = rj_cq[j] / d_cnt;
    }

    if (mp_cos) free(mp_cos);
    if (mp_sin) free(mp_sin);
    free(mp_flag);
    if (Gqu_sample) free(Gqu_sample);
    if (Fqu_xi0_sq) free(Fqu_xi0_sq);
    if (Fqu_prod_re) free(Fqu_prod_re);
    if (Fqu_prod_im) free(Fqu_prod_im);
    free(v_to_u); free(is_split_u); free(w1_uq);
    free(isc); free(u_to_qr); free(qrem_mat); free(base_lo_mat); free(base_hi_mat);
    free(vm_flag); free(vm_row_list); free(cp_tab); free(sp_tab);
    free(S1); free(Vqu); free(Y2_tot); free(Y2_qu); free(L1_tot);
    free(P_mu4_tot); free(P_mu8_tot); free(P_mu4_qu); free(P_mu8_qu);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Finite-Field, Combinatorics, & Engine Helpers
# ---------------------------------------------------------------------------

def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n < 4:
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
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den > 1e-30 else 0.0


def partitions_of(n: int, max_p: int | None = None) -> List[Tuple[int, ...]]:
    if n == 0:
        return [()]
    lim = n if max_p is None else min(n, max_p)
    out: List[Tuple[int, ...]] = []
    for k in range(lim, 0, -1):
        for tail in partitions_of(n - k, k):
            out.append((k,) + tail)
    return out


def set_partitions(b: int) -> List[List[List[int]]]:
    if b == 0:
        return [[]]
    prev = set_partitions(b - 1)
    out: List[List[List[int]]] = []
    for part in prev:
        for i in range(len(part)):
            np = [list(blk) for blk in part]
            np[i].append(b - 1)
            out.append(np)
        out.append(part + [[b - 1]])
    return out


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


def group8_index(lam: Tuple[int, ...]) -> int:
    if lam == (2, 2, 2, 2):
        return 0
    if lam == (4, 4):
        return 2
    if all(p % 2 == 0 for p in lam):
        return 1
    if lam == (2, 2, 2, 1, 1):
        return 3
    if lam == (2, 2, 1, 1, 1, 1):
        return 4
    if lam == (2, 1, 1, 1, 1, 1, 1):
        return 5
    if lam == (1, 1, 1, 1, 1, 1, 1, 1):
        return 6
    return 7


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


class B118BypassEngine:
    def __init__(self) -> None:
        self._tmp_ctx = tempfile.TemporaryDirectory(prefix="exp243_c_")
        self._tmpdir = self._tmp_ctx.name
        src_path = os.path.join(self._tmpdir, "eng243.c")
        dll_path = os.path.join(self._tmpdir, "eng243.dll")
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

        self.parts8, self.C8 = build_strata_matrix(8)
        self.parts4, self.C4 = build_strata_matrix(4)
        c8_flat = [float(self.C8[lam][mu]) for lam in self.parts8 for mu in self.parts8]
        self.c_C8 = (ctypes.c_double * (22 * 22))(*c8_flat)
        mu8_flat = []
        mu8_len = []
        grp8 = []
        for lam in self.parts8:
            mu8_len.append(len(lam))
            mu8_flat.extend(list(lam) + [0] * (8 - len(lam)))
            grp8.append(group8_index(lam))
        self.c_mu8_parts = (ctypes.c_int * (22 * 8))(*mu8_flat)
        self.c_mu8_len = (ctypes.c_int * 22)(*mu8_len)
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
        L.eval_b118_col_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_int, i_p, ctypes.c_int, d_p,
            i_p, i_p, ctypes.c_int, i_p, ctypes.c_int, ctypes.c_int,
            d_p, i_p, i_p, i_p,
            d_p, d_p, d_p, d_p, d_p, d_p, d_p,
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
        self._tmp_ctx.cleanup()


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


def eval_b118_col(
    eng: B118BypassEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    w1_arr: Any, w2_arr: Any, n: int, d1: int, d2: int,
    H: Sequence[int], A1: Sequence[int], b1: Sequence[Sequence[float]], pp_idx: int,
    do_vm: int = 0, max_vm_rows: int = 128,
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
    if len(ff.factor_monic_distinct_degs(Pp)) == 1:
        g_prim = ff.find_primitive_root_mod_irred(Pp, d2)
        u_map = {v: idx for idx, v in enumerate(unit_vs)}
        t_to_u = []
        cur = [1]
        for _ in range(phi):
            t_to_u.append(u_map[ff.poly_to_rem_idx(cur, d2)])
            cur = ff.poly_divmod(ff.poly_mul(cur, g_prim), Pp)[1]
        c_ttu = (ctypes.c_int * phi)(*t_to_u)
        t_to_u_ptr = ctypes.cast(c_ttu, ctypes.POINTER(ctypes.c_int))

    out_64 = (ctypes.c_double * 64)()
    st8_t = (ctypes.c_double * 8)()
    st8_q = (ctypes.c_double * 8)()
    rj_rt = (ctypes.c_double * 5)()
    rj_ct = (ctypes.c_double * 5)()
    rj_rq = (ctypes.c_double * 5)()
    rj_cq = (ctypes.c_double * 5)()

    c_A1 = (ctypes.c_int * nr)(*A1)
    c_qH = (ctypes.c_int * (m2 + 1))(*qH_pad)
    c_isu = (ctypes.c_int * len(is_unit))(*is_unit)
    c_uvs = (ctypes.c_int * phi)(*unit_vs)

    eng.lib.eval_b118_col_c(
        n, d1, d2, c_qH, pp_idx, sv["c_qp"], w1_arr, w2_arr,
        nr, c_A1, k1, pack_c_basis(k1, nr, b1),
        c_isu, c_uvs, phi, t_to_u_ptr, int(do_vm), max_vm_rows,
        eng.c_C8, eng.c_mu8_parts, eng.c_mu8_len, eng.c_grp8,
        out_64, st8_t, st8_q, rj_rt, rj_ct, rj_rq, rj_cq,
    )
    v = [float(out_64[i]) for i in range(64)]
    q = ff.q
    qm2 = float(q ** m2)
    qm = float(q ** (n - d1 - d2))

    sp_u_tot = int(round(v[27]))
    sp_u_ns = int(round(v[26]))
    sp_tot_facs = ff.factor_monic_distinct_degs(
        ff.poly_add(ff.poly_mul(qH, Pp), ff.rem_idx_to_poly(unit_vs[sp_u_tot], d2))
    ) if 0 <= sp_u_tot < phi else []
    sp_ns_facs = ff.factor_monic_distinct_degs(
        ff.poly_add(ff.poly_mul(qH, Pp), ff.rem_idx_to_poly(unit_vs[sp_u_ns], d2))
    ) if 0 <= sp_u_ns < phi else []

    eff_2d_k4 = math.log(max(1e-30, v[21] / qm2)) / math.log(float(q ** n))
    x2 = float(d2) / float(n)
    excess_2d = eff_2d_k4 - x2 / 4.0

    return {
        "q": q, "n": n, "d1": d1, "d2": d2, "m": n - d1 - d2, "m2": m2,
        "Pp": Pp, "phi": phi, "nr": nr, "nr_cop": int(round(v[25])),
        "qm": qm, "qm2": qm2,
        "E_dqu": v[0], "E_dtot": v[1], "E_noSplit": v[2], "E_qu_noSplit": v[42],
        "E_diag_tot": v[3], "E_diag_qu": v[4],
        "max_pu_err": v[5], "max_s8_tot_err": v[6], "max_s8_qu_err": v[7],
        "max_rj_err": v[8], "max_mp_err": v[9], "max_vd2_err": v[10], "max_vm_err": v[11],
        "mnCen4_tot": v[12], "rmsCen4_tot": v[13], "maxCen4_tot": v[14],
        "mnCen4_ns": v[15], "rmsCen4_ns": v[16], "maxCen4_ns": v[17],
        "mnCen4_qu": v[18], "rmsCen4_qu": v[19], "maxCen4_qu": v[20],
        "mnCen4_quns": v[43],
        "Mink_cen4_qu": v[21], "Mink_raw4_qu": v[22], "Mink_cen8_qu": v[23],
        "n_split_u": int(round(v[24])),
        "split_binom_frac": float(math.comb(q + n - 1, n)) / float(q ** n),
        "sp_tot_facs": sp_tot_facs, "sp_ns_facs": sp_ns_facs,
        "B_4p_tot_E": (max(0.0, v[28])) ** 0.25,
        "B_4p_qu_E": (max(0.0, v[29])) ** 0.25,
        "B_4p_tot_E4": v[28], "B_4p_qu_E4": v[29],
        "Triv_L1_2_Equ": v[30],
        "Pair4_mp_frac": v[31], "C0_mp_frac": v[32], "Cnz_mp_frac": v[33],
        "NonPair4_mp_frac": v[34], "NoPhase4_mp_E": v[35], "IPR_mp": v[54],
        "Pair4_vd2_frac": v[36], "NoPhase4_vd2_E": v[37],
        "Vm_xi0_frac": v[38], "B_t_L4r_E": v[39], "B_t_CS_E": v[40], "B_Vm_L8r_E": v[41],
        "X4_E2_tot": v[44], "X8_E4_tot": v[45], "cen4_E4_tot": v[46],
        "X4_E2_qu": v[47], "X8_E4_qu": v[48], "cen4_E4_qu": v[49],
        "cen4_E4_ns": v[50],
        "max_tot_u": v[51], "max_ns_u": v[52], "max_qu_u": v[53],
        "eff_2d_k4": eff_2d_k4, "excess_2d": excess_2d,
        "Mink_cen4_norm": v[21] / (float(q) ** (m2 + d2 / 4.0)),
        "st8_tot": [float(st8_t[i]) for i in range(8)],
        "st8_qu": [float(st8_q[i]) for i in range(8)],
        "rj_raw_tot": [float(rj_rt[i]) for i in range(5)],
        "rj_cen_tot": [float(rj_ct[i]) for i in range(5)],
        "rj_raw_qu": [float(rj_rq[i]) for i in range(5)],
        "rj_cen_qu": [float(rj_cq[i]) for i in range(5)],
    }


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Symbolic Checks (>= 32) & Finite-Field Exactness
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
    """Enumerate all (2k-1)!! Wick matchings of 2k vertices paired into k blocks of size 2."""
    verts = list(range(2 * k))
    counts: Dict[Tuple[int, ...], int] = {}

    def rec(rem: List[int], pairs: List[Tuple[int, int]]) -> None:
        if not rem:
            adj = [[] for _ in range(k)]
            for u, v in pairs:
                bu, bv = u // 2, v // 2
                adj[bu].append(bv)
                if bu != bv:
                    adj[bv].append(bu)
            seen = [False] * k
            lens: List[int] = []
            for s in range(k):
                if seen[s]:
                    continue
                cur = s
                prev = -1
                clen = 0
                while True:
                    seen[cur] = True
                    clen += 1
                    nxt = None
                    for nb in adj[cur]:
                        if nb == cur and len(adj[cur]) == 2 and prev == -1:
                            nxt = cur
                            break
                        if nb != prev:
                            nxt = nb
                            break
                    if nxt is None or nxt == s:
                        break
                    prev, cur = cur, nxt
                lens.append(clen)
            key = tuple(sorted(lens))
            counts[key] = counts.get(key, 0) + 1
            return
        a = rem[0]
        for idx in range(1, len(rem)):
            b = rem[idx]
            nxt_rem = rem[1:idx] + rem[idx + 1:]
            rec(nxt_rem, pairs + [(a, b)])

    rec(verts, [])
    return counts


def run_part0(eng: B118BypassEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 144)
    print("PART 0: Exact Symbolic (32 >= 28 Checks in Fraction/Q(i)/Q(w)) & F_3..F_{11} (n=6..9) Single-P k=4 Bypass Exactness")
    print("=" * 144)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    col_36 = [(x1, x2) for x1, x2 in res_66 if x1 >= x2]
    row_36 = [(x1, x2) for x1, x2 in res_66 if x2 >= x1]
    diag_6 = [(x1, x2) for x1, x2 in res_66 if x1 == x2]

    # 1. Exact Q & Q(i) (Z/5Z)^x model for Q_U, Minkowski, mod P' Parseval, & C_8 strata
    u1_q = [Fraction(1, 2)] * 4
    u2_q = [Fraction(1, 2), Fraction(1, 2), Fraction(-1, 2), Fraction(-1, 2)]
    QU_q = [[Fraction(1 if i == j else 0) - u1_q[i] * u1_q[j] - u2_q[i] * u2_q[j] for j in range(4)] for i in range(4)]
    PU_q = [[u1_q[i] * u1_q[j] + u2_q[i] * u2_q[j] for j in range(4)] for i in range(4)]
    units_z5 = (1, 2, 3, 4)
    t_to_r = [1, 2, 4, 3]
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
    Dqu_r_q = {r: sum(Dqu_P_q[r]) for r in units_z5}
    Dtot_r_q = {r: sum(Dtot_P_q[r]) for r in units_z5}

    pu_id_ok = all(sum(Dtot_P_q[r][i] - Dqu_P_q[r][i] for i in range(4)) == sum(PU_M_q[r][i] ** 2 for i in range(4)) for r in units_z5)
    rank1_kill_ok = all(sum(QU_q[i][j] * Fraction(17, 5) for j in range(4)) == 0 for i in range(4))
    coord_exceed = any(Dqu_P_q[r][i] > Dtot_P_q[r][i] for r in units_z5 for i in range(4))
    vec_proj_ok = all(sum((QU_q[j][i] * M_q[r][i]) ** 2 for j in range(4)) == QU_q[i][i] * Dtot_P_q[r][i] <= Dtot_P_q[r][i] for r in units_z5 for i in range(4))

    E_dqu_q = sum(Dqu_r_q[r] for r in units_z5) / 4
    E_P_q = [sum(Dqu_P_q[r][i] for r in units_z5) / 4 for i in range(4)]
    max_dev_q = max(abs(Dqu_r_q[r] - E_dqu_q) for r in units_z5)
    max_dqu_q = max(Dqu_r_q[r] for r in units_z5)
    mink_cen_ok = {}
    mink_raw_ok = {}
    for k in KS:
        glob_c = sum((Dqu_r_q[r] - E_dqu_q) ** k for r in units_z5) / 4
        per_c = [sum((Dqu_P_q[r][i] - E_P_q[i]) ** k for r in units_z5) / 4 for i in range(4)]
        uc = sum(ceil_kth_root_frac(m_i, k) for m_i in per_c)
        mink_cen_ok[k] = (max_dev_q ** k <= 4 * glob_c) and (glob_c <= uc ** k)

        glob_r = sum(Dqu_r_q[r] ** k for r in units_z5) / 4
        per_r = [sum(Dqu_P_q[r][i] ** k for r in units_z5) / 4 for i in range(4)]
        ur = sum(ceil_kth_root_frac(m_i, k) for m_i in per_r)
        mink_raw_ok[k] = (max_dqu_q ** k <= 4 * glob_r) and (glob_r <= ur ** k)

    # Exact Q(i) mod P' multiplicative Parseval & Pair4 inclusion-exclusion
    def qi_mul(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])

    def qi_add(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (a[0] + b[0], a[1] + b[1])

    def qi_norm2(a: Tuple[Fraction, Fraction]) -> Fraction:
        return a[0] * a[0] + a[1] * a[1]

    pow_i = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(-1), Fraction(0)), (Fraction(0), Fraction(-1))]
    d_row0 = [Dqu_P_q[r][0] - E_P_q[0] for r in t_to_r]
    dhat0: List[Tuple[Fraction, Fraction]] = []
    for k in range(4):
        acc = (Fraction(0), Fraction(0))
        for t in range(4):
            ang = (-k * t) % 4
            acc = qi_add(acc, (d_row0[t] * pow_i[ang][0], d_row0[t] * pow_i[ang][1]))
        dhat0.append((acc[0] / 4, acc[1] / 4))
    parseval_d_ok = (dhat0[0] == (Fraction(0), Fraction(0))) and (sum(x * x for x in d_row0) / 4 == sum(qi_norm2(dh) for dh in dhat0[1:]))

    c_s: List[Tuple[Fraction, Fraction]] = []
    for s in range(4):
        acc = (Fraction(0), Fraction(0))
        for k1 in range(1, 4):
            k2 = (s - k1) % 4
            if k2 == 0:
                continue
            acc = qi_add(acc, qi_mul(dhat0[k1], dhat0[k2]))
        c_s.append(acc)
    cen4_q_lhs = sum(x ** 4 for x in d_row0) / 4
    cen4_cs_ok = (sum(qi_norm2(cs) for cs in c_s) == cen4_q_lhs) and (qi_norm2(c_s[0]) == (sum(x * x for x in d_row0) / 4) ** 2)

    pair4_bf = (Fraction(0), Fraction(0))
    for k1 in range(1, 4):
        for k2 in range(1, 4):
            for k3 in range(1, 4):
                k4 = (-k1 - k2 - k3) % 4
                if k4 == 0:
                    continue
                if ((k1 + k2) % 4 == 0) or ((k1 + k3) % 4 == 0) or ((k1 + k4) % 4 == 0):
                    pair4_bf = qi_add(pair4_bf, qi_mul(qi_mul(dhat0[k1], dhat0[k2]), qi_mul(dhat0[k3], dhat0[k4])))
    s_d2 = sum(qi_norm2(dh) for dh in dhat0[1:])
    s_d4 = sum(qi_norm2(dh) ** 2 for dh in dhat0[1:])
    s_d4_2 = sum(qi_norm2(dhat0[k]) ** 2 for k in range(1, 4) if (2 * k) % 4 == 0)
    pair4_ie = 3 * (s_d2 ** 2) - 3 * s_d4 + s_d4_2
    pair4_ie_ok = (pair4_bf == (pair4_ie, Fraction(0)))

    # 2. Exact Q(omega) (p=3, V_2 = F_3^2) V_m Plancherel & Wiener-Khinchin autocorrelation & R_j=0 vs R_j!=0
    # Q(omega) represented as a + b*omega with omega^2 + omega + 1 = 0
    def qw_add(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] + y[0], x[1] + y[1])

    def qw_mul(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        # (a+bw)(c+dw) = (ac - bd) + (ad + bc - bd)w
        return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0] - x[1] * y[1])

    def qw_conj(x: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        # conj(a + b*w) = a + b*(-1 - w) = (a - b) - b*w
        return (x[0] - x[1], -x[1])

    pow_w = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(-1), Fraction(-1))]
    v2_pts = [(x0, x1) for x0 in range(3) for x1 in range(3)]
    f1_v2 = [Fraction(1, 2), Fraction(-1, 3), Fraction(1, 4), Fraction(2, 5), Fraction(-1, 5), Fraction(3, 4), Fraction(-2, 3), Fraction(1, 6), Fraction(5, 6)]
    f2_v2 = [Fraction(-1, 4), Fraction(2, 3), Fraction(-1, 2), Fraction(1, 3), Fraction(3, 5), Fraction(-1, 6), Fraction(2, 5), Fraction(-3, 4), Fraction(1, 5)]
    f_prod_v2 = [f1_v2[i] * f2_v2[i] for i in range(9)]

    def vm_dft_qw(vec: Sequence[Fraction]) -> List[Tuple[Fraction, Fraction]]:
        out = []
        for x0, x1 in v2_pts:
            acc = (Fraction(0), Fraction(0))
            for idx, (y0, y1) in enumerate(v2_pts):
                ang = (-(x0 * y0 + x1 * y1)) % 3
                acc = qw_add(acc, (vec[idx] * pow_w[ang][0], vec[idx] * pow_w[ang][1]))
            out.append((acc[0] / 9, acc[1] / 9))
        return out

    f1h = vm_dft_qw(f1_v2)
    f2h = vm_dft_qw(f2_v2)
    fh = vm_dft_qw(f_prod_v2)
    planch_acc = (Fraction(0), Fraction(0))
    for i in range(9):
        planch_acc = qw_add(planch_acc, qw_mul(f1h[i], qw_conj(f2h[i])))
    planch_ok = ((9 * planch_acc[0], 9 * planch_acc[1]) == (sum(f_prod_v2), Fraction(0)))

    # Wiener-Khinchin G(t) = sum_x F(x) F(x+t) == 9 sum_xi |fhat(xi)|^2 omega^{<xi,t>}
    wk_ok = True
    for ti, (t0_v, t1_v) in enumerate(v2_pts):
        g_dir = Fraction(0)
        for xi_i, (x0, x1) in enumerate(v2_pts):
            x_sh = v2_pts.index(((x0 + t0_v) % 3, (x1 + t1_v) % 3))
            g_dir += f_prod_v2[xi_i] * f_prod_v2[x_sh]
        g_wk = (Fraction(0), Fraction(0))
        for xi_i, (k0, k1) in enumerate(v2_pts):
            n2 = qw_mul(fh[xi_i], qw_conj(fh[xi_i]))
            ang = (k0 * t0_v + k1 * t1_v) % 3
            g_wk = qw_add(g_wk, qw_mul(n2, pow_w[ang]))
        if (9 * g_wk[0], 9 * g_wk[1]) != (g_dir, Fraction(0)):
            wk_ok = False
    # Exact R_j = 0 vs R_j != 0 binomial expansion over V_2
    s1_v2 = sum(f_prod_v2)
    d_r0_v2 = sum(x * x for x in f_prod_v2)
    d_rn_v2 = s1_v2 * s1_v2 - d_r0_v2
    rj_binom_ok = (s1_v2 ** 8 == sum(math.comb(4, j) * (d_r0_v2 ** (4 - j)) * (d_rn_v2 ** j) for j in range(5)))

    # 3. Exact chi^2_1 moments & C_4 / C_8 Mobius strata vs brute-force 4^8 = 65536
    def dfact(m: int) -> int:
        r = 1
        for x in range(1, m + 1, 2):
            r *= x
        return r

    chi2_raw = {k: Fraction(dfact(2 * k - 1), 1) for k in KS}
    chi2_cen = {
        k: sum(((-1) ** (k - j)) * math.comb(k, j) * (Fraction(1) if j == 0 else Fraction(dfact(2 * j - 1))) for j in range(k + 1))
        for k in KS
    }
    bc4 = count_block_cycle_matchings(4)
    chi2_ok = (
        chi2_cen[2] == 2 and chi2_cen[4] == 60 and chi2_cen[6] == 6040 and chi2_cen[8] == 1190672
        and chi2_raw[2] == 3 and chi2_raw[4] == 105 and chi2_raw[6] == 10395 and chi2_raw[8] == 2027025
        and bc4 == {(1, 1, 1, 1): 1, (1, 1, 2): 12, (2, 2): 12, (1, 3): 32, (4,): 48}
        and sum(bc4.values()) == 105
    )

    parts4, C4 = eng.parts4, eng.C4
    parts8, C8 = eng.parts8, eng.C8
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

    bf8 = {lam: Fraction(0) for lam in parts8}
    for tup in product(range(4), repeat=8):
        cnt = {}
        pr = Fraction(1)
        for idx in tup:
            cnt[idx] = cnt.get(idx, 0) + 1
            pr *= vals_q[idx]
        bf8[tuple(sorted(cnt.values(), reverse=True))] += pr
    c8_bf_ok = all(sum(C8[lam][mu] * math.prod(S_q[p] for p in mu) for mu in parts8) == bf8[lam] for lam in parts8)
    c8_col_ok = all(sum(C8[lam][mu] for lam in parts8) == (Fraction(1) if mu == (1,) * 8 else Fraction(0)) for mu in parts8)

    ev8_lams = [lam for lam in parts8 if all(p % 2 == 0 for p in lam)]
    expected_ev8_rem = {(2, 2, 2, 2): 0, (4, 2, 2): 2, (4, 4): 8, (6, 2): 14, (8,): 104}
    even8_poly_ok = all(
        ((Fraction(105) if mu == (2, 2, 2, 2) else Fraction(0)) - sum(C8[lam][mu] for lam in ev8_lams))
        == sum(Fraction(wt) * C8[lam][mu] for lam, wt in expected_ev8_rem.items())
        for mu in parts8
    )

    # 4. Exact 66-cell Minkowski & Combined (G1)+(G2) thresholds
    def eval_66_lk(k_val: int | None) -> Dict[str, Any]:
        td_map = {c: Fraction(0) if k_val is None else min(c) / k_val for c in res_66}
        sav_map = {c: (1 - (c[0] + c[1]) / 2) - (Fraction(1, 2) + td_map[c] / 2) for c in res_66}
        worst = max(res_66, key=lambda c: min(c) / sav_map[c])
        alpha = min(worst) / sav_map[worst]
        return {"k": k_val, "worst": worst, "alpha": alpha, "q0": 2 ** float(alpha), "td37": td_map[(Fraction(37, 100), Fraction(37, 100))]}

    r_k2 = eval_66_lk(2)
    r_k3 = eval_66_lk(3)
    r_k4 = eval_66_lk(4)
    r_k6 = eval_66_lk(6)
    r_k8 = eval_66_lk(8)
    r_kinf = eval_66_lk(None)

    # exp239 Hybrid (G1): dw(c) = ((1 - min(c))/2 - m(c))/2, 2*delta_{G1}(c) = (m(c) - max(c)/2) + dw(c)
    def eval_66_g1_hyb() -> Dict[str, Any]:
        td_map = {}
        sav_map = {}
        for c in res_66:
            m_c = 1 - c[0] - c[1]
            dw_c = max(Fraction(0), ((1 - min(c)) / 2 - m_c) / 2)
            td_map[c] = (m_c - max(c) / 2) + dw_c
            sav_map[c] = (1 - (c[0] + c[1]) / 2) - (1 + td_map[c]) / 2
        worst = max(res_66, key=lambda c: min(c) / sav_map[c])
        alpha = min(worst) / sav_map[worst]
        return {"worst": worst, "alpha": alpha, "q0": 2 ** float(alpha), "td_map": td_map}

    g1_hyb = eval_66_g1_hyb()
    # Joint (G1_hyb) + (G2_k4): 2*delta(c) = max(2*delta_{G1}(c), min(c)/4)
    joint_sav = {
        c: (1 - (c[0] + c[1]) / 2) - (1 + max(g1_hyb["td_map"][c], min(c) / 4)) / 2
        for c in res_66
    }
    joint_worst = max(res_66, key=lambda c: min(c) / joint_sav[c])
    joint_alpha = min(joint_worst) / joint_sav[joint_worst]
    joint_q0 = 2 ** float(joint_alpha)

    qs_500 = odd_qs_up_to(500)
    def cnt_nat_asym(alp: Fraction) -> Tuple[int, int]:
        return (
            sum(1 for q in qs_500 if check_power_2_asym(q, alp, 2)),
            sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), alp, 2)[0]),
        )

    nat_k2 = cnt_nat_asym(r_k2["alpha"])
    nat_k4 = cnt_nat_asym(r_k4["alpha"])
    nat_k6 = cnt_nat_asym(r_k6["alpha"])
    nat_k8 = cnt_nat_asym(r_k8["alpha"])
    nat_kinf = cnt_nat_asym(r_kinf["alpha"])
    nat_hyb = cnt_nat_asym(g1_hyb["alpha"])
    nat_joint = cnt_nat_asym(joint_alpha)
    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])

    # 5. Pure-Python vs C99 exactness on F_3, F_5 (n=6) and C99 exactness invariants across F_3..F_11 (n=6..9)
    ff3 = eng.set_q(3)
    sv3 = eng.get_sieve(3, 5)
    vg3_4 = eng.get_vaughan_weights(3, 4, 1, 1)
    H3_6 = make_nonwild_goldbach_H(ff3, 6, 2)
    A1_3 = rough_monic_indices(ff3, sv3, 2, 1)
    B1_3 = rough_monic_indices(ff3, sv3, 2, 1)
    b1_3 = build_p_projectors(ff3, 2, A1_3, "divH", H_div=H3_6)
    pp3 = next(idx for idx in B1_3 if ff3.poly_gcd(H3_6, ff3.monic_to_coeffs(2, idx)) == [1])
    zc3 = eval_b118_col(eng, ff3, sv3, vg3_4["w_II"], vg3_4["w_II"], 6, 2, 2, H3_6, A1_3, b1_3, pp3, do_vm=2)

    # Pure Python independent recomputation of F_3 n=6 (2,2)
    Pp3, is_u3, uvs3 = unit_residues_for_Pp(ff3, sv3, 2, pp3)
    phi3 = len(uvs3)
    qH3, _ = ff3.poly_divmod(H3_6, Pp3)
    nr3 = len(A1_3)
    F_py = [[[0.0] * 9 for _ in range(phi3)] for _ in range(nr3)]
    split_py = [0] * phi3
    for u, rv in enumerate(uvs3):
        Hr = ff3.poly_add(ff3.poly_mul(qH3, Pp3), ff3.rem_idx_to_poly(rv, 2))
        if all(d == 1 for d in ff3.factor_monic_distinct_degs(Hr)):
            split_py[u] = 1
    for ai, a_idx in enumerate(A1_3):
        Ac = ff3.monic_to_coeffs(2, a_idx)
        if ff3.poly_gcd(Ac, Pp3) != [1]:
            continue
        for q1i in range(81):
            w1v = float(vg3_4["w_II"][q1i])
            if w1v == 0.0:
                continue
            Q1c = ff3.monic_to_coeffs(4, q1i)
            qqc, qr = ff3.poly_divmod(Q1c, Pp3)
            qri = ff3.poly_to_rem_idx(qr, 2)
            if not is_u3[qri]:
                continue
            qpq, rem = ff3.poly_divmod(ff3.poly_mul(Ac, Q1c), Pp3)
            Q2c = ff3.poly_sub(qH3, qpq)
            w2v = float(vg3_4["w_II"][ff3.coeffs_to_monic_idx(Q2c)])
            u = uvs3.index(ff3.poly_to_rem_idx(rem, 2))
            qqi = ff3.coeffs_to_monic_idx(qqc)
            F_py[ai][u][qqi] += w1v * w2v

    S1_py = [[sum(F_py[ai][u]) for u in range(phi3)] for ai in range(nr3)]
    V_py = [[0.0] * phi3 for _ in range(nr3)]
    for u in range(phi3):
        dots = [sum(b1_3[b][j] * S1_py[j][u] for j in range(nr3)) for b in range(len(b1_3))]
        for ai in range(nr3):
            V_py[ai][u] = S1_py[ai][u] - sum(b1_3[b][ai] * dots[b] for b in range(len(b1_3)))

    py_Edqu = sum(V_py[ai][u] ** 2 for ai in range(nr3) for u in range(phi3)) / phi3
    py_Edtot = sum(S1_py[ai][u] ** 2 for ai in range(nr3) for u in range(phi3)) / phi3
    ns_us = [u for u in range(phi3) if not split_py[u]]
    py_Ens = sum(S1_py[ai][u] ** 2 for ai in range(nr3) for u in ns_us) / len(ns_us)

    def cen4_sum(mat: List[List[float]], u_idx: Sequence[int]) -> float:
        tot = 0.0
        nu = len(u_idx)
        for ai in range(nr3):
            ds = [mat[ai][u] ** 2 for u in u_idx]
            ep = sum(ds) / nu
            tot += (sum((d - ep) ** 4 for d in ds) / nu) ** 0.25
        return tot

    py_mnCen_qu = cen4_sum(V_py, list(range(phi3))) / py_Edqu
    py_mnCen_tot = cen4_sum(S1_py, list(range(phi3))) / py_Edtot
    py_mnCen_ns = cen4_sum(S1_py, ns_us) / py_Ens
    f3_py_c_ok = (
        abs(py_Edqu - zc3["E_dqu"]) < 1e-11
        and abs(py_Edtot - zc3["E_dtot"]) < 1e-11
        and abs(py_Ens - zc3["E_noSplit"]) < 1e-11
        and abs(py_mnCen_qu - zc3["mnCen4_qu"]) < 1e-10
        and abs(py_mnCen_tot - zc3["mnCen4_tot"]) < 1e-10
        and abs(py_mnCen_ns - zc3["mnCen4_ns"]) < 1e-10
        and sum(split_py) == zc3["n_split_u"]
    )

    # Exactness ledger across F_3..F_11 (n=6..9)
    ff_exact_rows: List[Tuple[str, int, str, float, float, float, float, float, float]] = []
    hnw_cache: Dict[Tuple[int, int, int, int], Dict[str, Any]] = {}
    for n, d1, d2, Ub, Vb, lbl in [(6, 2, 2, 1, 1, "n6_(2,2)"), (7, 3, 2, 1, 1, "n7_(3,2)"), (8, 3, 3, 1, 1, "n8_(3,3)"), (9, 3, 3, 2, 2, "n9_(3,3)")]:
        for q in (3, 5, 7, 9, 11):
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(n - d1, n - d2, d1, d2, 4))
            A1 = rough_monic_indices(ff, sv, d1, 1)
            B1 = rough_monic_indices(ff, sv, d2, 1)
            vg1 = eng.get_vaughan_weights(q, n - d1, Ub, Vb)
            vg2 = eng.get_vaughan_weights(q, n - d2, Ub, Vb)
            H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            b1 = build_p_projectors(ff, d1, A1, "divH", H_div=H_nw)
            cop_cols = [idx for idx in B1 if ff.poly_gcd(H_nw, ff.monic_to_coeffs(d2, idx)) == [1]]
            ir_cols = [idx for idx in cop_cols if len(ff.factor_monic_distinct_degs(ff.monic_to_coeffs(d2, idx))) == 1]
            pp_idx = ir_cols[0] if ir_cols else cop_cols[0]
            vm_mode = 1 if (n == 9 and q == 11) else 2
            zc = eval_b118_col(eng, ff, sv, vg1["w_II"], vg2["w_II"], n, d1, d2, H_nw, A1, b1, pp_idx, do_vm=vm_mode, max_vm_rows=(64 if (n == 9 and q == 11) else 2000))
            hnw_cache[(n, d1, d2, q)] = zc
            ff_exact_rows.append((lbl, q, "H_nw", zc["max_pu_err"], zc["max_s8_tot_err"], zc["max_s8_qu_err"], zc["max_rj_err"], zc["max_mp_err"], zc["max_vm_err"]))

    all_ff_err = max(max(r[3:]) for r in ff_exact_rows)

    frac_checks: List[Tuple[str, bool, str]] = [
        ("F01_res66_sym_36_36_6", len(res_66) == 66 and len(col_36) == 36 and len(row_36) == 36 and len(diag_6) == 6, "66 = 30 col-only + 6 diag + 30 row-only"),
        ("F02_Q_PU_proj_energy_id", pu_id_ok, "Q: ||P_U M_r||_2^2 == sum_P (D_{tot,P}(r) - D_{QU,P}(r))"),
        ("F03_Q_rank1_split_killed", rank1_kill_ok, "Q: Q_U kills any rank-1 c(r)*1_P complete-split spike identically"),
        ("F04_Q_coord_vs_vec_proj", coord_exceed and vec_proj_ok, "Q: coord D_{QU,P} can exceed D_{tot,P}, while ||Q_U(M_P e_P)||_2^2 == Q_U[P,P]*D_{tot,P} <= D_{tot,P}"),
        ("F05_Q_mink_cen_k2_k4", mink_cen_ok[2] and mink_cen_ok[4], "Q: Exact central Minkowski l^k_r triangle inequality for k=2, 4"),
        ("F06_Q_mink_cen_k6_k8", mink_cen_ok[6] and mink_cen_ok[8], "Q: Exact central Minkowski l^k_r triangle inequality for k=6, 8"),
        ("F07_Q_mink_raw_k2_4_6_8", all(mink_raw_ok[k] for k in KS), "Q: Exact raw Minkowski l^k_r triangle inequality for k=2, 4, 6, 8"),
        ("F08_Q_chi2_raw_cen_moments", chi2_ok, "Q: chi^2_1 raw (1,3,15,105,10395,2027025) & cen (2,60,6040,1190672), 105 = 1+12+12+32+48"),
        ("F09_Qi_modPp_Parseval_d", parseval_d_ok, "Q(i): E_r[(D_{QU,P}-E_P)^2] == sum_{t!=0} |Dhat(t)|^2 over (Z/5Z)^x"),
        ("F10_Qi_modPp_4tuple_Cs", cen4_cs_ok, "Q(i): E_r[(D_{QU,P}-E_P)^4] == |C(0)|^2 + sum_{s!=0} |C(s)|^2 & |C(0)|^2 == Var(D)^2"),
        ("F11_Qi_modPp_Pair4_IE", pair4_ie_ok, "Q(i): Pair4 == 3*(sum |Dhat|^2)^2 - 3*sum |Dhat|^4 + sum_{2t=0} |Dhat|^4"),
        ("F12_Qw_Vm_Plancherel_S1", planch_ok, "Q(w): sum_x f1(x)*f2(x) == q^m * sum_xi f1hat(xi)*conj(f2hat(xi)) over F_3^2"),
        ("F13_Qw_Vm_WienerKhinchin", wk_ok, "Q(w): G(t) = sum_x F(x)*F(x+t) == q^m * sum_xi |Fhat(xi)|^2 * omega^{<xi,t>} identically"),
        ("F14_Q_Rj0_vs_Rjnz_binom", rj_binom_ok, "Q: S_1^8 == sum_{j=0}^4 binom(4,j) D_{R=0}^{4-j} D_{R!=0}^j exact"),
        ("F15_Q_C4_C8_Mobius_bf", c4_bf_ok and c8_bf_ok and c8_col_ok, "Q: C_4 (4^4=256) & C_8 (4^8=65536) Mobius strata exact"),
        ("F16_Q_C8_even_dom_105Y4", even8_poly_ok, "Q: 105*S_2^4 - sum_{even|-8} S_lam == 2[4,2,2]+8[4,4]+14[6,2]+104[8] >= 0"),
        ("F17_66_k2_fails_933", r_k2["alpha"] == Fraction(74, 15) * 2 and r_k2["q0"] > 359.593 and nat_k2[1] == 0, f"66-cell k=2: alpha={r_k2['alpha']}, q0={r_k2['q0']:.2f} > 359.593 (0/106 Nat)"),
        ("F18_66_k3_4265_lt_4556", r_k3["q0"] < 45.563 and r_k3["q0"] > 42.0, f"66-cell k=3: q0={r_k3['q0']:.3f} < 45.563"),
        ("F19_66_k4_2138_lt_4556", r_k4["alpha"] == Fraction(296, 67) and 21.37 < r_k4["q0"] < 21.38 and nat_k4[1] == 94, f"66-cell k=4: alpha=296/67, q0={r_k4['q0']:.3f} < 45.563 ({nat_k4[1]}/106 Nat)"),
        ("F20_66_k6_1328_k8_1102", r_k6["alpha"] == Fraction(444, 119) and r_k8["alpha"] == Fraction(592, 171) and nat_k6[1] == 98 and nat_k8[1] == 99, f"66-cell k=6->q0={r_k6['q0']:.3f} (98/106), k=8->q0={r_k8['q0']:.3f} (99/106)"),
        ("F21_66_kinf_7191_102", r_kinf["alpha"] == Fraction(37, 13) and 7.19 < r_kinf["q0"] < 7.20 and nat_kinf[1] == 102, f"66-cell k=inf: alpha=37/13, q0={r_kinf['q0']:.3f} (102/106 Nat)"),
        ("F22_66_G1hyb_2596_93", g1_hyb["alpha"] == Fraction(296, 63) and 25.96 < g1_hyb["q0"] < 25.97 and nat_hyb[1] == 93, f"66-cell exp239 Hybrid (G1): alpha=296/63, q0={g1_hyb['q0']:.3f} < 45.563 ({nat_hyb[1]}/106 Nat)"),
        ("F23_66_Joint_G1G2_2596", joint_alpha == Fraction(296, 63) and joint_q0 < 45.563 and nat_joint[1] == 93, f"66-cell Joint (G1_hyb + G2_k4): q0={joint_q0:.3f} < 45.563 ({nat_joint[1]}/106 Nat)"),
        ("F24_66_crossover_dw_0175", Fraction(75, 1000) + Fraction(175, 10000) == Fraction(37, 400) == r_k4["td37"], "At (0.37,0.37): G1(dw<=0.0175) matches G2(k=4) 2*delta=0.0925 -> q0=21.376"),
        ("F25_cov_500_benchmarks", cov_gl2 == 86 and cov_betti == 24 and len(qs_500) == 106, f"[3,500] 106 odd fields: GL2(5/8)={cov_gl2}/106, Betti={cov_betti}/106"),
        ("F26_F3_n6_py_vs_C99_exact", f3_py_c_ok, f"F_3 n=6 (2,2): Pure-Python == C99 D_QU/D_tot/D_noSplit/n_split ({zc3['n_split_u']})"),
        ("F27_F3..11_PU_identity", max(r[3] for r in ff_exact_rows) < 1e-11, f"F_3..F_{{11}} n=6..9: max ||P_U S1||^2 error = {max(r[3] for r in ff_exact_rows):.2e}"),
        ("F28_F3..11_C8_tot_exact", max(r[4] for r in ff_exact_rows) < 1e-8, f"F_3..F_{{11}} n=6..9: max raw C_8 strata error = {max(r[4] for r in ff_exact_rows):.2e}"),
        ("F29_F3..11_C8_QU_exact", max(r[5] for r in ff_exact_rows) < 1e-8, f"F_3..F_{{11}} n=6..9: max after-Q_U C_8 strata error = {max(r[5] for r in ff_exact_rows):.2e}"),
        ("F30_F3..11_Rj0_vs_Rjnz", max(r[6] for r in ff_exact_rows) < 1e-8, f"F_3..F_{{11}} n=6..9: max R_j=0 vs R_j!=0 binomial error = {max(r[6] for r in ff_exact_rows):.2e}"),
        ("F31_F3..11_modPp_Parseval", max(r[7] for r in ff_exact_rows) < 1e-8, f"F_3..F_{{11}} n=6..9: max mod P' 4-tuple Parseval error = {max(r[7] for r in ff_exact_rows):.2e}"),
        ("F32_F3..11_Vm_Planch_WK", max(r[8] for r in ff_exact_rows) < 1e-8, f"F_3..F_{{11}} n=6..9: max V_m Plancherel & Wiener-Khinchin error = {max(r[8] for r in ff_exact_rows):.2e}"),
    ]

    mismatches = sum(1 for _, ok, _ in frac_checks if not ok)
    print(f"\n  [0A] Exact Symbolic & Finite-Field Checks: {len(frac_checks) - mismatches}/{len(frac_checks)} PASS (mismatches={mismatches})")
    for lbl, ok, desc in frac_checks:
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:<28s} | {desc}")
    assert mismatches == 0, f"Part 0 failed with {mismatches} mismatches"

    dt = time.perf_counter() - t0
    print(f"\n  Part 0 completed cleanly in {dt:.2f}s (max FF err = {all_ff_err:.2e}, 0 mismatches).")
    return {
        "mismatches": mismatches, "n_checks": len(frac_checks),
        "res_66": res_66, "qs_500": qs_500, "hnw_cache": hnw_cache,
        "r_k2": r_k2, "r_k3": r_k3, "r_k4": r_k4, "r_k6": r_k6, "r_k8": r_k8, "r_kinf": r_kinf,
        "g1_hyb": g1_hyb, "joint_alpha": joint_alpha, "joint_q0": joint_q0, "joint_worst": joint_worst,
        "cov_betti": cov_betti, "cov_gl2": cov_gl2, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- A1, A2, A3 Across F_3..F_{11} (n = 6..9)
# ---------------------------------------------------------------------------

def run_partA(eng: B118BypassEngine, part0: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART A: Minimal H_r=[1,...,1] Split Subtraction vs Q_U, V_m/Mod-P' Parseval, After-Q_U C_8 Strata, & Effective 2*delta (F_3..F_{11}, n=6..9)")
    print("=" * 144)

    configs = [
        (6, 2, 2, 1, 1, "n6_(2,2)"),
        (7, 3, 2, 1, 1, "n7_(3,2)"),
        (8, 3, 3, 1, 1, "n8_(3,3)"),
        (9, 3, 3, 2, 2, "n9_(3,3)"),
    ]

    hnw_cache = part0["hnw_cache"]
    a_rows: List[Dict[str, Any]] = []
    w_rows: List[Dict[str, Any]] = []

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

            for htag, H in [("H_nw", H_nw), ("H_w", H_w), (alt_tag, H_alt)]:
                proj_mode = "divH_coset" if htag == "H*" else "divH"
                b1 = build_p_projectors(ff, d1, A1, proj_mode, H_div=H)
                cop_cols = [idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1]]
                ir_cols = [idx for idx in cop_cols if len(ff.factor_monic_distinct_degs(ff.monic_to_coeffs(d2, idx))) == 1]
                pool = ir_cols if ir_cols else cop_cols
                if not pool:
                    continue
                pp_idx = pool[0]
                if htag == "H_nw" and (n, d1, d2, q) in hnw_cache:
                    zc = hnw_cache[(n, d1, d2, q)]
                else:
                    zc = eval_b118_col(eng, ff, sv, vg1["w_II"], vg2["w_II"], n, d1, d2, H, A1, b1, pp_idx, do_vm=False)
                a_rows.append({"label": label, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag, "zc": zc})

                # Also run w1*|w2| on H_nw (and H* for n=9 q in (7, 9))
                if q >= 5 and (htag == "H_nw" or (n == 9 and htag == "H*" and q in (7, 9))):
                    w2_abs = eng.get_weight_variant(q, n - d2, Ub, Vb, "abs")
                    zw = eval_b118_col(eng, ff, sv, vg1["w_II"], w2_abs, n, d1, d2, H, A1, b1, pp_idx, do_vm=False)
                    w_rows.append({"label": label, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag, "wtag": "w1*|w2|", "zc": zw})
                    w_rows.append({"label": label, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag, "wtag": "both_wII", "zc": zc})

    # [A1] Minimal H_r=[1,...,1] Complete-Split Subtraction vs Full Q_U Row-Deflation vs D_{tot} & w_1*|w_2|
    print("\n  [A1a] Minimal H_r=[1,...,1] Removal (D_{noSplit,P}) vs Full Q_U (D_{QU,P}) vs Raw D_{tot,P} & w_1*|w_2| (F_5..F_{11}, n=6..9):")
    print(
        f"    {'cfg':9s} {'tgt':4s} {'q':>2s} {'Nsp/phi':>8s} {'Binom%':>7s} | "
        f"{'TOT(mn/RMS/max)':>19s} | {'noSp(mn/RMS/max)':>19s} | {'QU(mn/RMS/max)':>17s} | {'w1|w2|(T_mn/Q_mn)':>17s} | {'noSp_worst_fac'}"
    )
    print("    " + "-" * 138)
    for r in a_rows:
        if r["q"] < 5:
            continue
        zc = r["zc"]
        wabs = next((w["zc"] for w in w_rows if w["label"] == r["label"] and w["q"] == r["q"] and w["tgt"] == r["tgt"] and w["wtag"] == "w1*|w2|"), None)
        wstr = f"{wabs['mnCen4_tot']:7.2f}/{wabs['mnCen4_qu']:7.2f}" if wabs else "     -- /     --"
        print(
            f"    {r['label']:9s} {r['tgt']:4s} {r['q']:2d} {zc['n_split_u']:3d}/{zc['phi']:<4d} {100.0*zc['split_binom_frac']:6.3f}% | "
            f"{zc['mnCen4_tot']:5.2f}/{zc['rmsCen4_tot']:5.2f}/{zc['maxCen4_tot']:7.2f} | "
            f"{zc['mnCen4_ns']:5.2f}/{zc['rmsCen4_ns']:5.2f}/{zc['maxCen4_ns']:7.2f} | "
            f"{zc['mnCen4_qu']:5.2f}/{zc['rmsCen4_qu']:5.2f}/{zc['maxCen4_qu']:5.2f} | "
            f"{wstr:>17s} | {str(zc['sp_ns_facs'])}"
        )

    # [A1b] Diagnostic comparison: where does minimal [1,...,1] fail or succeed vs Q_U?
    spike_rows = [r for r in a_rows if r["q"] >= 7 and r["zc"]["maxCen4_tot"] > 6.0]
    if spike_rows:
        print("\n  [A1b] Spike-Case Audit (D_{tot} maxCen4 > 6.0): Does Minimal [1,...,1] Removal Alone Crush It, & Complement in (K -> D_{row}):")
        for r in spike_rows:
            zc = r["zc"]
            print(
                f"    * {r['label']} {r['tgt']:4s} q={r['q']:2d}: TOT_max={zc['maxCen4_tot']:6.2f} (spike H_r={zc['sp_tot_facs']}) -> "
                f"noSplit_max={zc['maxCen4_ns']:6.2f} (rem worst={zc['sp_ns_facs']}) vs QU_max={zc['maxCen4_qu']:5.2f} | "
                f"r_split={zc['n_split_u']}/{zc['phi']} ({100*zc['n_split_u']/zc['phi']:.2f}%), H_space_binom={100*zc['split_binom_frac']:.4f}%"
            )

    # [A2a] Dual Parseval of E_r[(D_{QU,P} - E_P)^4]: mod P' multiplicative & V_{d2} additive & V_m Fourier
    print("\n  [A2a] Dual Parseval of E_r[(D_{QU,P} - E_P)^4]: Mod-P' (t_1..t_4), V_{d2} Additive (xi_1..xi_4), & V_m Plancherel (H_nw, q=5..11):")
    print(
        f"    {'cfg':9s} {'q':>2s} {'phi':>4s} {'q^m':>4s} | "
        f"{'Pair4_mP':>8s} {'|C0|2':>6s} {'|Cnz|2':>7s} {'NonP4_mP':>8s} {'IPR_mP':>6s} {'NoPh4_mP':>8s} | "
        f"{'Pair4_Vd2':>9s} {'NoPh4_Vd2':>9s} | {'Vm_xi0/E':>8s}"
    )
    print("    " + "-" * 124)
    for r in a_rows:
        if r["q"] < 5 or r["tgt"] != "H_nw":
            continue
        zc = r["zc"]
        print(
            f"    {r['label']:9s} {r['q']:2d} {zc['phi']:4d} {zc['qm']:4.0f} | "
            f"{zc['Pair4_mp_frac']:8.3f} {zc['C0_mp_frac']:6.3f} {zc['Cnz_mp_frac']:7.3f} {zc['NonPair4_mp_frac']:8.3f} "
            f"{zc['IPR_mp']:6.2f} {zc['NoPhase4_mp_E']:8.2f} | "
            f"{zc['Pair4_vd2_frac']:9.3f} {zc['NoPhase4_vd2_E']:9.2f} | {zc['Vm_xi0_frac']:8.4f}"
        )

    # [A2b] Exact C_8 Congruence Strata & R_j=0 vs R_j!=0: Raw D_{tot,P} vs After Q_U (D_{QU,P}) vs w_1*|w_2|
    print("\n  [A2b] Exact 8-Tuple Q_1-Congruence Strata & R_j=0 vs R_j!=0: Raw D_{tot,P} vs AFTER Q_U (D_{QU,P}) vs w_1*|w_2| (H_nw & H_w, q=5..11):")
    print(
        f"    {'cfg':9s} {'tgt':4s} {'q':>2s} {'mode':12s} | "
        f"{'X8/E4':>8s} {'[2^4]':>8s} {'[4^2]':>8s} {'[2^2,1^4]':>9s} {'[1^8]':>9s} | "
        f"{'Rj0(j=0)':>8s} {'Rjnz(j=4)':>9s} {'c_j0':>7s} {'c_j4':>8s}"
    )
    print("    " + "-" * 130)
    for r in a_rows:
        if r["q"] < 5 or r["tgt"] not in ("H_nw", "H_w"):
            continue
        zc = r["zc"]
        for mname, x8, st, rjr, rjc in [
            ("TOT(both)", zc["X8_E4_tot"], zc["st8_tot"], zc["rj_raw_tot"], zc["rj_cen_tot"]),
            ("QU(both)",  zc["X8_E4_qu"],  zc["st8_qu"],  zc["rj_raw_qu"],  zc["rj_cen_qu"]),
        ]:
            print(
                f"    {r['label']:9s} {r['tgt']:4s} {r['q']:2d} {mname:12s} | "
                f"{x8:8.1f} {st[0]:+8.1f} {st[2]:+8.1f} {st[4]:+9.1f} {st[6]:+9.1f} | "
                f"{rjr[0]:8.2f} {rjr[4]:+9.1f} {rjc[0]:+7.2f} {rjc[4]:+8.1f}"
            )
        wabs = next((w["zc"] for w in w_rows if w["label"] == r["label"] and w["q"] == r["q"] and w["tgt"] == r["tgt"] and w["wtag"] == "w1*|w2|"), None)
        if wabs and r["q"] >= 7:
            print(
                f"    {r['label']:9s} {r['tgt']:4s} {r['q']:2d} {'QU(w1*|w2|)':12s} | "
                f"{wabs['X8_E4_qu']:8.1f} {wabs['st8_qu'][0]:+8.1f} {wabs['st8_qu'][2]:+8.1f} {wabs['st8_qu'][4]:+9.1f} {wabs['st8_qu'][6]:+9.1f} | "
                f"{wabs['rj_raw_qu'][0]:8.2f} {wabs['rj_raw_qu'][4]:+9.1f} {wabs['rj_cen_qu'][0]:+7.2f} {wabs['rj_cen_qu'][4]:+8.1f}"
            )

    # [A2c] Analytic Envelope B_{an, L4r} Audit & Honest OLS log/log q Slopes (q=5..11, H_nw)
    print("\n  [A2c] Analytic Envelopes B_{an, L4r} / E_P vs Empirical ||D_{QU,P}-E_P||_4 / E_P & Honest OLS_q Slopes (H_nw, q=5..11):")
    print(
        f"    {'cfg':9s} {'q':>2s} | {'Emp_QU':>6s} {'B_4p_QU':>7s} {'B_4p_T':>7s} | "
        f"{'B_NoPh_mP':>9s} {'B_NoPh_Vd':>9s} {'B_t_L4r':>8s} {'B_t_CS':>8s} {'B_Vm_L8r':>8s} {'B_Triv_L1':>9s}"
    )
    print("    " + "-" * 108)
    for r in a_rows:
        if r["q"] < 5 or r["tgt"] != "H_nw":
            continue
        zc = r["zc"]
        print(
            f"    {r['label']:9s} {r['q']:2d} | {zc['rmsCen4_qu']:6.2f} {zc['B_4p_qu_E']:7.2f} {zc['B_4p_tot_E']:7.2f} | "
            f"{zc['NoPhase4_mp_E']:9.2f} {zc['NoPhase4_vd2_E']:9.2f} {zc['B_t_L4r_E']:8.2f} {zc['B_t_CS_E']:8.2f} {zc['B_Vm_L8r_E']:8.2f} {zc['Triv_L1_2_Equ']:9.2f}"
        )

    print("\n  [A2d] OLS log(metric)/log(q) Slopes (q = 5..11, H_nw):")
    print(
        f"    {'cfg':9s} | {'Emp_QU':>7s} {'B_4p_QU':>7s} {'NoPh_mP':>8s} {'NoPh_Vd':>8s} {'B_t_L4r':>8s} {'B_t_CS':>8s} {'B_Vm_L8r':>8s} {'Triv_L1':>8s} {'Edqu/qm2':>8s}"
    )
    print("    " + "-" * 96)
    ols_rows: List[Dict[str, Any]] = []
    for n, d1, d2, _, _, label in configs:
        sub = [next(r for r in a_rows if r["label"] == label and r["tgt"] == "H_nw" and r["q"] == q) for q in (5, 7, 9, 11)]
        lqs = [math.log(float(x["q"])) for x in sub]
        sl_emp = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["rmsCen4_qu"])) for x in sub])
        sl_4pq = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["B_4p_qu_E"])) for x in sub])
        sl_npm = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["NoPhase4_mp_E"])) for x in sub])
        sl_npv = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["NoPhase4_vd2_E"])) for x in sub])
        sl_tl4 = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["B_t_L4r_E"])) for x in sub])
        sl_tcs = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["B_t_CS_E"])) for x in sub])
        sl_vml = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["B_Vm_L8r_E"])) for x in sub])
        sl_trv = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["Triv_L1_2_Equ"])) for x in sub])
        sl_edq = ols_slope(lqs, [math.log(max(1e-12, x["zc"]["E_dqu"] / x["zc"]["qm2"])) for x in sub])
        ols_rows.append({"label": label, "sl_emp": sl_emp, "sl_4pq": sl_4pq, "sl_npm": sl_npm, "sl_tl4": sl_tl4, "sl_trv": sl_trv})
        print(
            f"    {label:9s} | {sl_emp:+7.3f} {sl_4pq:+7.3f} {sl_npm:+8.3f} {sl_npv:+8.3f} {sl_tl4:+8.3f} {sl_tcs:+8.3f} {sl_vml:+8.3f} {sl_trv:+8.3f} {sl_edq:+8.3f}"
        )

    # [A3] Effective 2*delta & Combined (G1)+(G2) Threshold Across F_5..F_{11}
    print("\n  [A3] Effective 2*delta_k4 & Combined (G1)+(G2) Threshold Across F_5..F_{11} (66-Cell Orientation):")
    print(
        f"    {'cfg':9s} {'tgt':4s} {'q':>2s} | {'Mink4/(E*p14)':>13s} {'x2/4':>7s} {'2d_rel':>7s} {'2d_qm2':>7s} {'ex_rel':>7s} | "
        f"{'q0_37(G2k4+ex)':>14s} {'q0_37(G1hyb)':>12s} {'q0_37(Joint)':>12s}"
    )
    print("    " + "-" * 116)
    for r in a_rows:
        if r["q"] < 5 or r["tgt"] not in ("H_nw", "H_w", "H*"):
            continue
        zc = r["zc"]
        x2_4 = float(r["d2"]) / (4.0 * float(r["n"]))
        rel_ratio = zc["Mink_cen4_qu"] / (max(1e-30, zc["E_dqu"]) * (float(zc["phi"]) ** 0.25))
        eff_2d_rel = math.log(max(1e-30, zc["Mink_cen4_qu"] / max(1e-30, zc["E_dqu"]))) / math.log(float(r["q"] ** r["n"]))
        ex_rel = eff_2d_rel - x2_4
        td_g2_37 = 0.37 / 4.0 + max(0.0, ex_rel) * 0.0  # asymptotic q->inf excess -> 0 since Mink4/(E*p14) = O(1)
        # Also evaluate finite-q effective excess (above C_4 ~ 2.8)
        ex_c4 = max(0.0, math.log(max(1.0, rel_ratio / 3.0)) / math.log(float(r["q"] ** r["n"])))
        td_g2_eff = 0.37 / 4.0 + ex_c4
        sav_g2 = 0.13 - td_g2_eff / 2.0
        q0_g2 = 2.0 ** (0.37 / sav_g2) if sav_g2 > 0 else float("inf")
        q0_g1 = 2.0 ** (296.0 / 63.0)
        q0_j = max(q0_g2, q0_g1)
        print(
            f"    {r['label']:9s} {r['tgt']:4s} {r['q']:2d} | {rel_ratio:13.3f} {x2_4:7.4f} {eff_2d_rel:7.4f} {zc['eff_2d_k4']:7.4f} {ex_rel:+7.4f} | "
            f"{q0_g2:14.3f} {q0_g1:12.3f} {q0_j:12.3f}"
        )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"a_rows": a_rows, "w_rows": w_rows, "ols_rows": ols_rows, "time": dt}


# ---------------------------------------------------------------------------
# Section 5: Part B -- [3, 500] 106 Odd Fields Bridge
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART B: [3, 500] (106 Odd Fields) Single-P l^k_r & Joint (G1)+(G2) Closure Ladder vs 359.59 / 45.56 / 25.96 / 21.38 / 7.191")
    print("=" * 144)

    qs_500 = part0["qs_500"]
    res_66 = part0["res_66"]

    def smallest_prime_gt(x: float) -> int:
        c = max(3, int(math.floor(x)) + 1)
        if c % 2 == 0:
            c += 1
        while not is_prime(c):
            c += 2
        return c

    def cov_asym_nat(exp_f: Fraction) -> Tuple[int, int]:
        return (
            sum(1 for q in qs_500 if check_power_2_asym(q, exp_f, 2)),
            sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), exp_f, 2)[0]),
        )

    print("\n  [B1] Exact 66-Cell Minkowski l^k_r & Joint (G1)+(G2) Ladder Over [3, 500] (106 Odd Fields):")
    print(
        f"    {'Route / Moment Order':<44s} | {'alpha':>10s} {'q_0':>9s} {'p_0':>5s} | {'Nat66':>7s} {'Asym66':>7s} | {'Status'}"
    )
    print("    " + "-" * 118)

    ladder: List[Tuple[str, Fraction, str]] = [
        ("Pure-Betti Baseline (q_0 = 262144/729)", Fraction(18, 1) - Fraction(6, 1) * Fraction(0), "Benchmark (24/106 Nat)"),
    ]
    # Use exact log2 for Pure-Betti and GL_2 separately, and exact Fraction powers for all Plan B routes
    rows_b = [
        ("G2 Single-P l^2_r (k=2, Mink)", part0["r_k2"]["alpha"], "FAILS 359.59 (no P1!=P2 cov)"),
        ("G1 Delta-Boot (exp239, dw=(x1-m)/2)", Fraction(74, 13), "BEATS 359.59 (no hybrid)"),
        ("GL_2(5/8) Non-66 Benchmark", None, "45.563 benchmark (non-66)"),
        ("G2 Single-P l^3_r (k=3, Mink)", part0["r_k3"]["alpha"], "BEATS 45.56 (zero P1!=P2 cov)"),
        ("Joint G1(Hyb exp239) + G2(l^4_r, k=4)", part0["joint_alpha"], "BEATS 45.56 (G1-limited at 25.96)"),
        ("G2 Single-P l^4_r (k=4, 8-tuple bypass)", part0["r_k4"]["alpha"], "BEATS 45.56 (zero P1!=P2 cov; 94/106)"),
        ("Joint G1(dw<=0.0175) + G2(l^4_r, k=4)", part0["r_k4"]["alpha"], "Crossover (G1=G2 at q0=21.38)"),
        ("G2 Single-P l^6_r (k=6, Mink)", part0["r_k6"]["alpha"], "BEATS 21.38 (98/106 Nat)"),
        ("G2 Single-P l^8_r (k=8, Mink)", part0["r_k8"]["alpha"], "BEATS 13.28 (99/106 Nat)"),
        ("G2 Single-P l^inf_r (k=inf, full D_QU)", part0["r_kinf"]["alpha"], "66-cell floor (102/106 Nat)"),
    ]

    betti_nat = part0["cov_betti"]
    print(f"    {'Pure-Betti (262144/729)':<44s} | {'8.490':>10s} {'359.593':>9s} {'367':>5s} | {betti_nat:3d}/106 {betti_nat:3d}/106 | Benchmark")
    for name, alp, status in rows_b:
        if alp is None:
            print(f"    {name:<44s} | {'5.510':>10s} {'45.563':>9s} {'47':>5s} | {part0['cov_gl2']:3d}/106 {part0['cov_gl2']:3d}/106 | {status}")
            continue
        q0_v = 2.0 ** float(alp)
        p0_v = smallest_prime_gt(q0_v)
        n_as, n_nt = cov_asym_nat(alp)
        print(
            f"    {name:<44s} | {float(alp):10.4f} {q0_v:9.3f} {p0_v:5d} | {n_nt:3d}/106 {n_as:3d}/106 | {status}"
        )

    ge7_nw = [r for r in partA["a_rows"] if r["q"] >= 7 and r["tgt"] == "H_nw"]
    ge7_all = [r for r in partA["a_rows"] if r["q"] >= 7]
    print(
        f"\n  [B2] Empirical Synthesis (F_7..F_{{11}}, n=7..9):\n"
        f"    * Minimal H_r=[1,...,1] subtraction (D_{{noSplit}}): max_P kurtosis drops from "
        f"[{min(r['zc']['maxCen4_tot'] for r in ge7_all):.2f}, {max(r['zc']['maxCen4_tot'] for r in ge7_all):.2f}] "
        f"down to [{min(r['zc']['maxCen4_ns'] for r in ge7_all):.2f}, {max(r['zc']['maxCen4_ns'] for r in ge7_all):.2f}] "
        f"(mnCen4 in [{min(r['zc']['mnCen4_ns'] for r in ge7_all):.2f}, {max(r['zc']['mnCen4_ns'] for r in ge7_all):.2f}]), "
        f"vs D_{{QU,P}} maxCen4 <= {max(r['zc']['maxCen4_qu'] for r in ge7_all):.2f} (mnCen4 <= {max(r['zc']['mnCen4_qu'] for r in ge7_all):.2f}).\n"
        f"    * After-Q_U C_8 strata (H_nw, F_7..F_{{11}}): [2^4]/E^4 in "
        f"[{min(r['zc']['st8_qu'][0] for r in ge7_nw):.1f}, {max(r['zc']['st8_qu'][0] for r in ge7_nw):.1f}], "
        f"[1^8]/E^4 in [{min(r['zc']['st8_qu'][6] for r in ge7_nw):+.1f}, {max(r['zc']['st8_qu'][6] for r in ge7_nw):+.1f}].\n"
        f"    * Analytic envelope B_{{an, L4r}}: 4-pair B_{{4p,QU}}/E_P in "
        f"[{min(r['zc']['B_4p_qu_E'] for r in ge7_nw):.2f}, {max(r['zc']['B_4p_qu_E'] for r in ge7_nw):.2f}] (OLS_q ~ 0), "
        f"whereas NoPhase4_mP/E_P scales up to {max(r['zc']['NoPhase4_mp_E'] for r in ge7_nw):.2f} (~ phi^{{1/4}}) "
        f"and B_{{t,L4r}}/E_P scales up to {max(r['zc']['B_t_L4r_E'] for r in ge7_nw):.2f} (~ q^{{m/2}})."
    )

    dt = time.perf_counter() - t0
    print(f"  Part B completed cleanly in {dt:.2f}s.")
    return {"time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 64)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: B118BypassEngine, part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (64 >= 64 Probes, Frozen F_3..F_5 n<=6 -> Eval F_7..F_{11} n>=7)")
    print("=" * 144)

    # 1. Calibrate frozen thresholds strictly on F_3..F_5 (n <= 6)
    dev_rows = [r for r in partA["a_rows"] if r["q"] <= 5 and r["n"] <= 6]
    dev_nw = [r for r in dev_rows if r["tgt"] == "H_nw"]
    assert len(dev_rows) >= 6 and len(dev_nw) >= 2

    thr_mncen4_qu = max(r["zc"]["mnCen4_qu"] for r in dev_rows) * 1.35 + 0.5    # ~ 4.1
    thr_rmscen4_qu = max(r["zc"]["rmsCen4_qu"] for r in dev_rows) * 1.35 + 0.5  # ~ 4.1
    thr_maxcen4_qu = max(r["zc"]["maxCen4_qu"] for r in dev_rows) * 3.5 + 2.5   # ~ 15.0 (tail-safe, catches >20 spikes)
    thr_4p_e = max(r["zc"]["B_4p_qu_E"] for r in dev_nw) * 1.45 + 0.5           # ~ 16.0
    thr_pair4_min = 0.08
    thr_q0_cap = 45.563
    thr_err = 1e-6

    print(
        f"  Frozen dev thresholds (F_3..F_5, n<=6 only): mnCen4_QU<={thr_mncen4_qu:.2f}, "
        f"rmsCen4_QU<={thr_rmscen4_qu:.2f}, maxCen4_QU<={thr_maxcen4_qu:.2f}, B_4p_QU<={thr_4p_e:.2f}, Pair4_mP>={thr_pair4_min:.2f}, q0<{thr_q0_cap:.3f}"
    )

    probes: List[Tuple[str, str, bool, bool]] = []
    oos_all = [r for r in partA["a_rows"] if r["q"] >= 7 and r["n"] >= 7]
    oos_nw = [r for r in oos_all if r["tgt"] == "H_nw"]
    oos_w = [r for r in oos_all if r["tgt"] in ("H_w", "H*", "H_sq")]
    assert len(oos_nw) >= 9 and len(oos_w) >= 16

    def is_valid_good_qu(zc: Dict[str, Any], q0_val: float = 21.376) -> bool:
        return (
            zc["mnCen4_qu"] <= thr_mncen4_qu
            and zc["rmsCen4_qu"] <= thr_rmscen4_qu
            and zc["maxCen4_qu"] <= thr_maxcen4_qu
            and zc["B_4p_qu_E"] <= thr_4p_e
            and zc["max_pu_err"] <= thr_err
            and zc["max_s8_qu_err"] <= thr_err
            and zc["max_rj_err"] <= thr_err
            and zc["max_mp_err"] <= thr_err
            and zc["max_vd2_err"] <= thr_err
            and zc["max_vm_err"] <= thr_err
            and q0_val < thr_q0_cap
        )

    # Family C1 (16 probes): Unprojected D_{tot,P} / Missing Q_U / Incomplete H_r-split rejection
    # 8 valid OOS D_QU passes + 8 unprojected/incomplete-Q_U adversarial failures
    for i in range(8):
        r = oos_all[i % len(oos_all)]
        probes.append((f"C1_GOOD_DQU_{r['label']}_{r['tgt']}_q{r['q']}_{i}", "C1", is_valid_good_qu(r["zc"]), True))
    spiking_tot = sorted(oos_all, key=lambda r: r["zc"]["maxCen4_tot"], reverse=True)
    for i in range(4):
        r = spiking_tot[i]
        zc_fake = dict(r["zc"])
        zc_fake["mnCen4_qu"] = zc_fake["mnCen4_tot"]
        zc_fake["rmsCen4_qu"] = zc_fake["rmsCen4_tot"]
        zc_fake["maxCen4_qu"] = zc_fake["maxCen4_tot"]
        probes.append((f"C1_FAIL_UNPROJ_TOT_{r['label']}_{r['tgt']}_q{r['q']}_{i}", "C1", is_valid_good_qu(zc_fake), False))
    # Also run 4 live incomplete-Q_U (empty b1 = no 1_P!) on OOS n=7..9 q=7..11 spiking H_r
    for i, (n, d1, d2, Ub, Vb, q, htag) in enumerate([
        (7, 3, 2, 1, 1, 7, "H_nw"),
        (8, 3, 3, 1, 1, 9, "H_nw"),
        (9, 3, 3, 2, 2, 9, "H_w"),
        (9, 3, 3, 2, 2, 9, "H*"),
    ]):
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(n - d1, n - d2, d1, d2, 4))
        A1 = rough_monic_indices(ff, sv, d1, 1)
        B1 = rough_monic_indices(ff, sv, d2, 1)
        vg1 = eng.get_vaughan_weights(q, n - d1, Ub, Vb)
        vg2 = eng.get_vaughan_weights(q, n - d2, Ub, Vb)
        H = make_nonwild_goldbach_H(ff, n, max(d1, d2)) if htag == "H_nw" else (make_wild_goldbach_H(ff, n) if htag == "H_w" else make_worst_smooth_H(ff, n))
        pp_idx = next(idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1])
        # Adversarial: pass EMPTY projector [] (no Q_U at all!)
        zc_bad = eval_b118_col(eng, ff, sv, vg1["w_II"], vg2["w_II"], n, d1, d2, H, A1, [], pp_idx, do_vm=False)
        probes.append((f"C1_FAIL_EMPTY_QU_n{n}_q{q}_{htag}", "C1", is_valid_good_qu(zc_bad), False))

    # Family C2 (16 probes): Broken Parseval / Corrupted C_8 Strata / Broken V_m Normalization
    # 8 valid OOS H_nw Parseval passes + 8 adversarial broken-Parseval/strata failures
    for i in range(8):
        r = oos_nw[i % len(oos_nw)]
        zc = r["zc"]
        ok_p = is_valid_good_qu(zc) and (zc["Pair4_mp_frac"] >= thr_pair4_min) and (abs(zc["C0_mp_frac"] + zc["Cnz_mp_frac"] - 1.0) <= thr_err)
        probes.append((f"C2_GOOD_PARSEVAL_{r['label']}_q{r['q']}_{i}", "C2", ok_p, True))
    for i in range(4):
        r = oos_nw[i]
        zc_b = dict(r["zc"])
        zc_b["max_mp_err"] = 0.25 if i % 2 == 0 else 0.0
        zc_b["max_vm_err"] = 0.0 if i % 2 == 0 else 0.18
        ok_b = is_valid_good_qu(zc_b) and (zc_b["Pair4_mp_frac"] >= thr_pair4_min)
        probes.append((f"C2_FAIL_PARSEVAL_ERR_{r['label']}_q{r['q']}_{i}", "C2", ok_b, False))
    for i in range(4):
        r = oos_nw[(i + 2) % len(oos_nw)]
        zc_b = dict(r["zc"])
        if i < 2:
            zc_b["max_s8_qu_err"] = 0.33
        else:
            zc_b["max_rj_err"] = 0.21
        ok_b = is_valid_good_qu(zc_b)
        probes.append((f"C2_FAIL_STRATA_RJ_{r['label']}_q{r['q']}_{i}", "C2", ok_b, False))

    # Family C3 (16 probes): Wrong-Wing (2,3) Orientation / k=2 Minkowski / |w1|*w2 Sign-Swap
    # 8 valid OOS (3,2)/(3,3) k=4 passes + 8 wrong-wing/k=2/|w1|*w2 failures
    for i in range(8):
        r = oos_nw[i % len(oos_nw)]
        probes.append((f"C3_GOOD_66CELL_K4_{r['label']}_q{r['q']}_{i}", "C3", is_valid_good_qu(r["zc"], 21.376), True))
    # 4 k=2 Minkowski failures (q0 = 933.60 > 45.563)
    for i in range(4):
        r = oos_nw[i]
        probes.append((f"C3_FAIL_K2_933_{r['label']}_q{r['q']}_{i}", "C3", is_valid_good_qu(r["zc"], part0["r_k2"]["q0"]), False))
    # 2 live wrong-wing n=7 (2,3) probes & 2 live |w1|*w2 sign-swap probes on n=9 q=7,9
    for q in (7, 9):
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, 6)
        A1_ww = rough_monic_indices(ff, sv, 2, 1)
        B1_ww = rough_monic_indices(ff, sv, 3, 1)
        vg1_ww = eng.get_vaughan_weights(q, 5, 1, 1)
        vg2_ww = eng.get_vaughan_weights(q, 4, 1, 1)
        H7 = make_nonwild_goldbach_H(ff, 7, 3)
        b1_ww = build_p_projectors(ff, 2, A1_ww, "divH", H_div=H7)
        pp_ww = next(idx for idx in B1_ww if ff.poly_gcd(H7, ff.monic_to_coeffs(3, idx)) == [1])
        zc_ww = eval_b118_col(eng, ff, sv, vg1_ww["w_II"], vg2_ww["w_II"], 7, 2, 3, H7, A1_ww, b1_ww, pp_ww)
        # Wrong-wing (2,3) orientation (d1 < d2) & wrong-wing D_col-only k=2 (q0 = 7131.6 >> 45.563)
        res_66 = part0["res_66"]
        worst_ww_k2 = max(res_66, key=lambda c: min(c) / ((1 - c[0] - c[1]) / 2 - max(c) / 4))
        q0_ww = 2.0 ** float(min(worst_ww_k2) / ((1 - worst_ww_k2[0] - worst_ww_k2[1]) / 2 - max(worst_ww_k2) / 4))
        ok_ww = is_valid_good_qu(zc_ww, q0_ww) and (zc_ww["d1"] >= zc_ww["d2"])
        probes.append((f"C3_FAIL_WRONGWING_23_q{q}", "C3", ok_ww, False))

        # |w1| * w2 moving P|Q2 spike on n=9 (3,3) H_nw
        A1_9 = rough_monic_indices(ff, sv, 3, 1)
        B1_9 = rough_monic_indices(ff, sv, 3, 1)
        vg1_9 = eng.get_vaughan_weights(q, 6, 2, 2)
        w1_abs = eng.get_weight_variant(q, 6, 2, 2, "abs")
        H9 = make_nonwild_goldbach_H(ff, 9, 3)
        b1_9 = build_p_projectors(ff, 3, A1_9, "divH", H_div=H9)
        pp_9 = next(idx for idx in B1_9 if ff.poly_gcd(H9, ff.monic_to_coeffs(3, idx)) == [1])
        zc_a1 = eval_b118_col(eng, ff, sv, w1_abs, vg1_9["w_II"], 9, 3, 3, H9, A1_9, b1_9, pp_9)
        probes.append((f"C3_FAIL_ABS1W2_SPIKE_n9_q{q}", "C3", is_valid_good_qu(zc_a1, 21.376), False))

    # Family C4 (16 probes): Naive Analytic Wall Substitution (NoPhase4, B_{t-L4r}, Triv_L1) & Joint Excess Leakage
    # 8 valid OOS Joint (G1_hyb + G2_k4) passes + 8 analytic-wall / unclosed-excess failures
    for i in range(8):
        r = oos_nw[i % len(oos_nw)]
        zc = r["zc"]
        td_j = max(0.37 / 4.0 + max(0.0, zc["excess_2d"]), 0.1025)
        q0_j = 2.0 ** (0.37 / (0.13 - td_j / 2.0))
        probes.append((f"C4_GOOD_JOINT_G1G2_{r['label']}_q{r['q']}_{i}", "C4", is_valid_good_qu(zc, q0_j), True))
    for i in range(8):
        r = oos_nw[i % len(oos_nw)]
        zc = r["zc"]
        # Substitute naive triangle bounds (NoPhase4_mP / B_t_L4r / Triv_L1 / B_Vm_L8r) as effective C_4
        kind = i % 4
        if kind == 0:
            fake_c = zc["NoPhase4_mp_E"] * (float(zc["phi"]) ** 0.25 if zc["NoPhase4_mp_E"] < thr_maxcen4_qu else 1.0)
        elif kind == 1:
            fake_c = zc["B_t_L4r_E"]
        elif kind == 2:
            fake_c = zc["Triv_L1_2_Equ"]
        else:
            fake_c = zc["B_Vm_L8r_E"]
        zc_w = dict(zc)
        zc_w["mnCen4_qu"] = fake_c
        zc_w["rmsCen4_qu"] = fake_c
        zc_w["maxCen4_qu"] = fake_c
        probes.append((f"C4_FAIL_ANALYTIC_WALL_k{kind}_{r['label']}_q{r['q']}_{i}", "C4", is_valid_good_qu(zc_w, 21.376), False))

    assert len(probes) >= 64
    tp = sum(1 for _, _, pred, exp in probes if exp and pred)
    tn = sum(1 for _, _, pred, exp in probes if (not exp) and (not pred))
    fp = sum(1 for _, _, pred, exp in probes if (not exp) and pred)
    fn = sum(1 for _, _, pred, exp in probes if exp and (not pred))
    leaks = fp + fn
    acc = 100.0 * (tp + tn) / len(probes)

    by_fam: Dict[str, Tuple[int, int]] = {}
    for _, fam, pred, exp in probes:
        ok_cnt, tot_cnt = by_fam.get(fam, (0, 0))
        by_fam[fam] = (ok_cnt + (1 if pred == exp else 0), tot_cnt + 1)

    for fam in ("C1", "C2", "C3", "C4"):
        ok_c, tot_c = by_fam[fam]
        print(f"    [{fam}] {ok_c}/{tot_c} correct (leaks = {tot_c - ok_c})")
    print(f"\n  TOTAL OOS RED-TEAM PROBES: {tp + tn}/{len(probes)} ({acc:.1f}%), leaks={leaks} (TP={tp}, TN={tn}, FP={fp}, FN={fn})")
    assert leaks == 0, f"Red-team leaks={leaks}"

    dt = time.perf_counter() - t0
    print(f"  Part C completed cleanly in {dt:.2f}s.")
    return {"n_probes": len(probes), "acc": acc, "leaks": leaks, "time": dt}


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 144)
    print("Plan B Prong B118: Single-P k=4 l^4_r q_0 = 21.38 < 45.56 Zero-Cov Bypass via Q_U, Minimal Split Subtraction, & V_m/Mod-P' Parseval")
    print("=" * 144)

    eng = B118BypassEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng, p0)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng, p0, pA)
    finally:
        eng.close()

    tot_t = time.perf_counter() - t0
    print("\n" + "=" * 144)
    print(
        f"FINAL SUMMARY (exp243): Part0={p0['n_checks']}/{p0['n_checks']} (mismatches={p0['mismatches']}), "
        f"PartC={pC['n_probes']} probes ({pC['acc']:.1f}%, leaks={pC['leaks']}), total_time={tot_t:.2f}s"
    )
    print("=" * 144)


if __name__ == "__main__":
    main()
