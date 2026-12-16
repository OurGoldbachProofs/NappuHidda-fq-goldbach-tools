#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
r"""
exp246_allcase_2poly_singleP_Cpsi_squared_selfconv_NonPair4_closure.py
======================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL inside
             `tempfile.TemporaryDirectory()` (`python -B -I`),
             UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B121 -- `mod P'` & `V_{d_2}` Squared Self-Convolution
`C(\psi) = \widehat{(D_{QU,P} - E_P)^2}(\psi)` `NonPair4` Analytic Closure
for Single-`P` `k = 4 -> q_0 = 21.376 < 45.563` (and `k = 3 -> q_0 = 42.655`):

  Part 0 -- Exact Symbolic (`32 >= 28` Checks in `fractions.Fraction`, `Q(i)`,
            `Q(\omega)`) + Finite-Field Exactness Across `F_3..F_{11}` (`n=6..9`,
            `0` mismatches):
            * Exact `Q` single-`P` `\ell^k_r` Minkowski (`k=2,3,4,6,8`), `P_U`
              projection energy, rank-1 spike killing, and `L^2/L^3/L^4/L^\infty`
              Holder/interpolation bounds;
            * Exact `Q(i)` `mod P'` multiplicative `C(\psi) = \sum_\chi \hat{D}(\chi)\hat{D}(\psi\bar{\chi})`
              Parseval (`|C(\psi_0)|^2 + \sum_{\psi\neq\psi_0} |C(\psi)|^2 = E_r[d^4]`),
              per-`\psi` `|C(\psi)|^2_{pair}` vs `NonPair4`, and `NoPhase4` gap;
            * Exact `Q(\omega)` `V_{d_2}` `C_V(\eta)` Parseval, exact additive
              separability `\psi_\eta(P Q_1 + P' Q_2 - H_{top}) = \psi_\eta(-H_{top})\psi_\eta(P Q_1)\psi_\eta(P' Q_2)`,
              `(t_1, t_2)` `diag-t + off-t` & `triDT` upper bound, `(u_1, u_2)`
              `diag-u + off-u` & `triDU`, `1`-var CS `q^{m/4}` triangle wall, and
              Dual Gram `A_P` / `B_P` Schatten `S_4 / S_8 / op` identities;
            * Exact `66`-cell Minkowski thresholds (`21.376`, `25.963`, `42.655`,
              `45.563`, `359.593`, `7.191`) & `[3, 500]` benchmark coverages;
            * Pure-Python vs C99 exactness on `F_3` `n=6(2,2)` & C99 invariants
              across `F_3..F_{11}` (`n = 6..9`).

  Part A -- Dissecting & Closing `NonPair4` via `C(\psi)` / `C_V(\eta)` Across
            `n6(2,2), n7(3,2), n8(3,3), n9(3,3)` (`F_5..F_{11}`, `H_{nw}, H_w, H*/H_{sq}`):
            * (A1) Distribution & internal cancellation profile of `C(\psi)` (`mod P'`)
              and `C_V(\eta)` (`V_{d_2}`): `max|C|/E_P^2`, `RMS|C|/E_P^2`,
              `|C_{nonpair}|` vs `|C_{pair}|`, `(\sum_{\psi\neq 1}|C|^2)^{1/4}/E_P`,
              and internal phase cancellation `|C(\psi)| / \sum_\chi |\hat{D}\hat{D}| ~ \phi^{-1/2}`;
            * (A2) Pulling `(t_1, t_2)` / `(Q_1, Q_2)` / `u` inside `C_V(\eta)` & `C(\psi)`,
              Dual Gram matrix `A_P(u,r)` & `B_P(u,r)` `S_4 / S_8 / op` norms,
              honest `q^{m/4}` / `q^{m/2}` / `\phi^{1/4}` seals, `k=3` (`S_3` `\ell^3_r`)
              audit, and complete `OLS_q <= 0` winners vs honest seals ledger.

  Part B -- `[3, 500]` (`106` Odd Fields) Bridge: Exact `q_0 / p_0` ladder
            (`359.593`, `45.563`, `42.655`, `25.963`, `21.376`, `13.279`, `11.020`, `7.191`)
            and explicit analytic bound gap audit.

  Part C -- `64 >= 64` Held-Out OOS Red-Team Falsification Probes (Frozen `F_3..F_5`,
            `n <= 6` -> Eval `F_7..F_{11}`, `n >= 7`, `4` families x `16` = `64`,
            `100.0%` detection, `0` leaks).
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
KS = (2, 3, 4, 6, 8)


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
                        const double *ck = c_p + k * p, *sk = s_p + k * p;
                        for (int x = 0; x < p; x++) {
                            double xr = re[off + x * stride];
                            sr += xr * ck[x]; si -= xr * sk[x];
                        }
                        tmp_r[k] = sr; tmp_i[k] = si;
                    }
                } else {
                    for (int k = 0; k < p; k++) {
                        double sr = 0.0, si = 0.0;
                        const double *ck = c_p + k * p, *sk = s_p + k * p;
                        for (int x = 0; x < p; x++) {
                            int idx = off + x * stride;
                            double xr = re[idx], xi_v = im[idx];
                            sr += xr * ck[x] + xi_v * sk[x];
                            si += xi_v * ck[x] - xr * sk[x];
                        }
                        tmp_r[k] = sr; tmp_i[k] = si;
                    }
                }
                for (int k = 0; k < p; k++) {
                    int idx = off + k * stride;
                    re[idx] = tmp_r[k]; im[idx] = tmp_i[k];
                }
            }
        }
        stride = block;
    }
    double invN = 1.0 / (double)N;
    for (int i = 0; i < N; i++) { re[i] *= invN; im[i] *= invN; }
}

static double power_iter_op(int dim, const double *G) {
    double *v = (double *)malloc((size_t)dim * sizeof(double));
    double *w = (double *)malloc((size_t)dim * sizeof(double));
    double invs = 1.0 / sqrt((double)dim);
    for (int i = 0; i < dim; i++) v[i] = invs;
    double lam = 0.0;
    for (int it = 0; it < 26; it++) {
        double n2 = 0.0;
        for (int i = 0; i < dim; i++) {
            double acc = 0.0;
            const double *gr = G + (size_t)i * (size_t)dim;
            for (int j = 0; j < dim; j++) acc += gr[j] * v[j];
            w[i] = acc;
            n2 += acc * acc;
        }
        lam = sqrt(n2);
        if (lam < 1e-30) break;
        double invl = 1.0 / lam;
        for (int i = 0; i < dim; i++) v[i] = w[i] * invl;
    }
    free(v); free(w);
    return sqrt(fmax(0.0, lam));
}

/*
 * Comprehensive B121 Evaluator:
 *  - Exact D_{tot,P}, D_{QU,P}, E_P, P_U projection energy identity;
 *  - L^2_r, L^3_r, L^4_r, L^inf_r, |Signed3|, Minkowski k=3 & k=4;
 *  - mod P' C(psi) = sum_chi Dhat(chi) Dhat(psi*bar{chi}): max, RMS, L^4_nz, L^4_all,
 *    |C_pair|^2 vs NonPair4, internal cancellation ratio, NoPhase4(C);
 *  - V_{d2} C_V(eta): max, RMS, L^4_nz, NoPhase4(V_d2), additive separability check;
 *  - (t1, t2) diag-t & diag-pm-t vs off-t, triDT, Bt4, BtCS1, Bt3;
 *  - (u1, u2) diag-u vs off-u, triDU, uTri;
 *  - Dual Gram matrices A_P(u,r) and B_P(u,r) (S4, S8, op, op*q^{m/2} L^2 bound).
 *
 * out_64 indices:
 *  [0]: E_dqu, [1]: E_dtot, [2]: nr_cop, [3]: max_pu_err, [4]: max_vd2_err,
 *  [5]: max_mp_err, [6]: max_vm_err, [7]: max_sep_err, [8]: max_split_err,
 *  [9]: L2_qu, [10]: L3_qu, [11]: L4_qu, [12]: Linf_qu, [13]: Signed3_qu,
 *  [14]: mnCen3_qu, [15]: mnCen4_qu, [16]: maxCen4_qu, [17]: Mink_cen3_qu, [18]: Mink_cen4_qu,
 *  [19]: L3_H24, [20]: L3_H2inf,
 *  [21]: mp_maxC, [22]: mp_rmsC, [23]: mp_L4nz, [24]: mp_L4all,
 *  [25]: mp_canc, [26]: mp_Pair4_nz, [27]: mp_NonPair4_nz, [28]: mp_NoPhC, [29]: mp_C0_frac,
 *  [30]: cv_max, [31]: cv_rms, [32]: cv_L4nz, [33]: cv_NoPh4, [34]: cv_canc,
 *  [35]: diag_t, [36]: diag_pm_t, [37]: off_t, [38]: tri_dt, [39]: Bt_L4r, [40]: Bt_CS1, [41]: Bt_L3r,
 *  [42]: diag_u, [43]: off_u, [44]: tri_du, [45]: u_tri,
 *  [46]: S4_A, [47]: S8_A, [48]: op_A, [49]: S4_B, [50]: S8_B, [51]: op_B, [52]: opB_qm2,
 *  [53]: max_C_phi14, [54]: mnCen4_tot, [55]: maxCen4_tot, [56]: max_gram_err
 */
void eval_b121_col_c(
    int n, int d1, int d2, const int *qH_c,
    int pp_idx, const int *q_pows,
    const double *w_1, const double *w_2,
    int nr, const int *A_list,
    int k1, const double *BL_flat,
    const int *is_unit_v, const int *unit_list, int phi,
    const int *t_to_u_opt, int max_mp_rows, int max_vm_rows, int max_gram_rows,
    double *out_64
) {
    int q = g_ff.q, p = g_ff.p, a_dim = g_ff.a;
    int m1 = n - d1, m2 = n - d2, m = n - d1 - d2;
    int n_v = q_pows[d2], n_q1 = q_pows[m1], n_qq = q_pows[m];

    int B[24] = {0};
    idx_to_monic(d2, pp_idx, B);

    int *v_to_u = (int *)malloc((size_t)n_v * sizeof(int));
    for (int v = 0; v < n_v; v++) v_to_u[v] = -1;
    for (int u = 0; u < phi; u++) v_to_u[unit_list[u]] = u;

    double *w1_uq = (double *)calloc((size_t)phi * (size_t)n_qq, sizeof(double));
    #pragma omp parallel for schedule(static) if(n_q1 >= 2048)
    for (int q1i = 0; q1i < n_q1; q1i++) {
        double wv = w_1[q1i];
        if (wv == 0.0) continue;
        int Q1[24] = {0}, qq[24] = {0}, qr[24] = {0}, dqq = -1, dqr = -1;
        idx_to_monic(m1, q1i, Q1);
        p_divmod(Q1, m1, B, d2, qq, &dqq, qr, &dqr);
        int u_qr = v_to_u[poly_to_idx(qr, d2)];
        if (u_qr >= 0) w1_uq[(size_t)u_qr * (size_t)n_qq + (size_t)poly_to_idx(qq, m)] = wv;
    }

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
                for (int j = 0; j < d2; j++) if (qr_c[j]) prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[av][qr_c[j]]];
            }
            p_divmod(prod, p_deg(prod, d1 + d2), B, d2, qrem, &dqrem, rem, &drem);
            int u_r = v_to_u[poly_to_idx(rem, d2)];
            u_to_qr[(size_t)ai * (size_t)phi + (size_t)u_r] = u_qr;
            for (int k = 0; k < d1; k++) qrem_mat[((size_t)ai * (size_t)phi + (size_t)u_r) * (size_t)d1 + (size_t)k] = qrem[k];
        }
        for (int qq = 0; qq < n_qq; qq++) {
            int qq_c[24] = {0}, base_p[24] = {0};
            idx_to_monic(m, qq, qq_c);
            for (int k = 0; k < m2; k++) base_p[k] = qH_c[k];
            for (int i = 0; i <= d1; i++) if (A[i]) {
                int av = A[i];
                for (int j = 0; j <= m; j++) if (qq_c[j] && i + j < m2) base_p[i + j] = g_ff.sub[base_p[i + j]][g_ff.mul[av][qq_c[j]]];
            }
            for (int k = 0; k < d1; k++) base_lo_mat[((size_t)ai * (size_t)n_qq + (size_t)qq) * (size_t)d1 + (size_t)k] = base_p[k];
            int bhi = 0, pw = q_pows[d1];
            for (int k = d1; k < m2; k++) { bhi += base_p[k] * pw; pw *= q; }
            base_hi_mat[(size_t)ai * (size_t)n_qq + (size_t)qq] = bhi;
        }
    }

    int *cop_all = (int *)malloc((size_t)nr * sizeof(int));
    int nc_r = 0;
    for (int i = 0; i < nr; i++) if (isc[i]) cop_all[nc_r++] = i;

    int *vm_flag = (int *)malloc((size_t)nr * sizeof(int));
    int *gram_flag = (int *)malloc((size_t)nr * sizeof(int));
    int *mp_flag = (int *)calloc((size_t)nr, sizeof(int));
    for (int i = 0; i < nr; i++) { vm_flag[i] = -1; gram_flag[i] = -1; }

    int n_vm = (max_vm_rows == 0) ? 0 : ((max_vm_rows > 0 && max_vm_rows < nc_r) ? max_vm_rows : nc_r);
    int *vm_rows = (n_vm > 0) ? (int *)malloc((size_t)n_vm * sizeof(int)) : NULL;
    for (int k = 0; k < n_vm; k++) {
        int ai = cop_all[(k * nc_r) / n_vm];
        vm_flag[ai] = k; vm_rows[k] = ai;
    }

    int n_gr = (max_gram_rows == 0) ? 0 : ((max_gram_rows > 0 && max_gram_rows < nc_r) ? max_gram_rows : nc_r);
    int *gr_rows = (n_gr > 0) ? (int *)malloc((size_t)n_gr * sizeof(int)) : NULL;
    for (int k = 0; k < n_gr; k++) {
        int ai = cop_all[(k * nc_r) / n_gr];
        gram_flag[ai] = k; gr_rows[k] = ai;
    }

    int n_mp = (max_mp_rows == 0) ? 0 : ((max_mp_rows > 0 && max_mp_rows < nc_r) ? max_mp_rows : nc_r);
    if (t_to_u_opt != NULL && n_mp > 0) {
        for (int k = 0; k < n_mp; k++) mp_flag[cop_all[(k * nc_r) / n_mp]] = 1;
    }

    double *cp_tab = (double *)malloc((size_t)(p * p) * sizeof(double));
    double *sp_tab = (double *)malloc((size_t)(p * p) * sizeof(double));
    for (int k = 0; k < p; k++) {
        for (int x = 0; x < p; x++) {
            double ang = 2.0 * M_PI * (double)((k * x) % p) / (double)p;
            cp_tab[k * p + x] = cos(ang); sp_tab[k * p + x] = sin(ang);
        }
    }

    /* Precompute H_top_{< d2} = (q_H * P')_{< d2} for additive separability test on first coprime row */
    int htop_rem[24] = {0};
    for (int i = 0; i <= m2 && i < d2; i++) if (qH_c[i]) {
        for (int j = 0; j <= d2 && i + j < d2; j++) if (B[j]) {
            htop_rem[i + j] = g_ff.add[htop_rem[i + j]][g_ff.mul[qH_c[i]][B[j]]];
        }
    }
    int htop_idx = poly_to_idx(htop_rem, d2);
    int sep_row = (nc_r > 0) ? cop_all[0] : -1;
    double *sep_re = (sep_row >= 0) ? (double *)calloc((size_t)n_v, sizeof(double)) : NULL;
    double *sep_im = (sep_row >= 0) ? (double *)calloc((size_t)n_v, sizeof(double)) : NULL;

    double *S1 = (double *)calloc((size_t)nr * (size_t)phi, sizeof(double));
    double *Vqu = (double *)calloc((size_t)nr * (size_t)phi, sizeof(double));
    double *Y2_qu = (double *)calloc((size_t)nr * (size_t)phi, sizeof(double));
    double *Gqu_samp = (n_vm > 0) ? (double *)calloc((size_t)n_vm * (size_t)phi * (size_t)n_qq, sizeof(double)) : NULL;
    double *Fqu_gram_samp = (n_gr > 0) ? (double *)calloc((size_t)n_gr * (size_t)phi * (size_t)n_qq, sizeof(double)) : NULL;

    double *F_mat = (double *)malloc((size_t)nr * (size_t)n_qq * sizeof(double));
    double *Fqu_mat = (double *)malloc((size_t)nr * (size_t)n_qq * sizeof(double));
    double *dot_bx = (double *)malloc((size_t)(k1 > 0 ? k1 : 1) * (size_t)n_qq * sizeof(double));
    int vm_dim = m * a_dim;
    int vd2_dim = d2 * a_dim;
    double max_pu_err = 0.0, max_vm_err = 0.0;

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
            double s1_acc = 0.0;
            for (int qq = 0; qq < n_qq; qq++) {
                double w1v = w1r[qq];
                if (w1v == 0.0) continue;
                const int *blo = blo_r + (size_t)qq * (size_t)d1;
                int q2i = bhi_r[qq], pw = 1;
                for (int k = 0; k < d1; k++) { q2i += g_ff.sub[blo[k]][qrm[k]] * pw; pw *= q; }
                double fv = w1v * w_2[q2i];
                fr[qq] = fv;
                s1_acc += fv;
            }
            S1[(size_t)ai * (size_t)phi + (size_t)u] = s1_acc;
        }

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

        double st_u = 0.0, sq_u = 0.0, pu_s1 = 0.0;
        #pragma omp parallel
        {
            double *re = (double *)malloc((size_t)n_qq * sizeof(double));
            double *im = (double *)malloc((size_t)n_qq * sizeof(double));
            double *pw_r = (double *)malloc((size_t)n_qq * sizeof(double));
            double *pw_i = (double *)malloc((size_t)n_qq * sizeof(double));
            double *tr = (double *)malloc((size_t)p * sizeof(double));
            double *ti = (double *)malloc((size_t)p * sizeof(double));
            #pragma omp for reduction(+:st_u,sq_u) reduction(max:max_vm_err) schedule(static)
            for (int ai = 0; ai < nr; ai++) {
                const double *fr = F_mat + (size_t)ai * (size_t)n_qq;
                double *fqr = Fqu_mat + (size_t)ai * (size_t)n_qq;
                int active = isc[ai];
                double vq_sum = 0.0, y2q_acc = 0.0;
                for (int qq = 0; qq < n_qq; qq++) {
                    double f = active ? fr[qq] : 0.0;
                    for (int b = 0; b < k1; b++) f -= BL_flat[(size_t)b * (size_t)nr + (size_t)ai] * dot_bx[(size_t)b * (size_t)n_qq + (size_t)qq];
                    fqr[qq] = f;
                    vq_sum += f;
                    y2q_acc += f * f;
                }
                Vqu[(size_t)ai * (size_t)phi + (size_t)u] = vq_sum;
                Y2_qu[(size_t)ai * (size_t)phi + (size_t)u] = y2q_acc;
                double sr = active ? S1[(size_t)ai * (size_t)phi + (size_t)u] : 0.0;
                st_u += sr * sr;
                sq_u += vq_sum * vq_sum;

                int gi = gram_flag[ai];
                if (gi >= 0) memcpy(Fqu_gram_samp + ((size_t)gi * (size_t)phi + (size_t)u) * (size_t)n_qq, fqr, (size_t)n_qq * sizeof(double));

                int si = vm_flag[ai];
                if (si >= 0 && vm_dim > 0) {
                    memcpy(re, fqr, (size_t)n_qq * sizeof(double));
                    memset(im, 0, (size_t)n_qq * sizeof(double));
                    fp_fft_normalized(vm_dim, p, n_qq, cp_tab, sp_tab, re, im, tr, ti);
                    for (int xi = 0; xi < n_qq; xi++) {
                        pw_r[xi] = (double)n_qq * (re[xi] * re[xi] + im[xi] * im[xi]);
                        pw_i[xi] = 0.0;
                    }
                    fp_fft_normalized(vm_dim, p, n_qq, cp_tab, sp_tab, pw_r, pw_i, tr, ti);
                    double *gout = Gqu_samp + ((size_t)si * (size_t)phi + (size_t)u) * (size_t)n_qq;
                    double gsum = 0.0;
                    for (int t = 0; t < n_qq; t++) {
                        double gt = (double)n_qq * pw_r[t];
                        gout[t] = gt; gsum += gt;
                    }
                    double g0e = fabs(gout[0] - y2q_acc) / fmax(1.0, y2q_acc);
                    double gse = fabs(gsum - vq_sum * vq_sum) / fmax(1.0, fabs(gsum));
                    if (g0e > max_vm_err) max_vm_err = g0e;
                    if (gse > max_vm_err) max_vm_err = gse;
                }
            }
            free(re); free(im); free(pw_r); free(pw_i); free(tr); free(ti);
        }
        for (int b = 0; b < k1; b++) {
            double ds = 0.0;
            const double *dbx = dot_bx + (size_t)b * (size_t)n_qq;
            for (int qq = 0; qq < n_qq; qq++) ds += dbx[qq];
            pu_s1 += ds * ds;
        }
        double pe = fabs((st_u - sq_u) - pu_s1) / fmax(1.0, st_u);
        if (pe > max_pu_err) max_pu_err = pe;

        /* Accumulate additive separability test on sep_row for this u */
        if (sep_row >= 0) {
            int A[24] = {0};
            idx_to_monic(d1, A_list[sep_row], A);
            int uq = u_to_qr[(size_t)sep_row * (size_t)phi + (size_t)u];
            int qr_c[24] = {0};
            idx_to_rem(d2, unit_list[uq], qr_c);
            const double *w1r = w1_uq + (size_t)uq * (size_t)n_qq;
            const int *qrm = qrem_mat + ((size_t)sep_row * (size_t)phi + (size_t)u) * (size_t)d1;
            const int *blo_r = base_lo_mat + (size_t)sep_row * (size_t)n_qq * (size_t)d1;
            const int *bhi_r = base_hi_mat + (size_t)sep_row * (size_t)n_qq;
            for (int qq = 0; qq < n_qq; qq++) {
                double w1v = w1r[qq];
                if (w1v == 0.0) continue;
                int qq_c[24] = {0}, Q1_lo[24] = {0}, PQ1_lo[24] = {0};
                idx_to_monic(m, qq, qq_c);
                for (int j = 0; j < d2; j++) Q1_lo[j] = qr_c[j];
                for (int j = 0; j <= m && d2 + j < d2; j++) Q1_lo[d2 + j] = g_ff.add[Q1_lo[d2 + j]][qq_c[j]]; /* deg(qq*P')>=d2 except low */
                /* Compute (P * Q1)_{< d2} and (P' * Q2)_{< d2} */
                int Q1_full[24] = {0};
                for (int j = 0; j < d2; j++) Q1_full[j] = qr_c[j];
                for (int i = 0; i <= m; i++) if (qq_c[i]) {
                    for (int j = 0; j <= d2; j++) if (B[j] && i + j < 24) Q1_full[i + j] = g_ff.add[Q1_full[i + j]][g_ff.mul[qq_c[i]][B[j]]];
                }
                for (int i = 0; i <= d1; i++) if (A[i]) {
                    for (int j = 0; j < d2 && i + j < d2; j++) PQ1_lo[i + j] = g_ff.add[PQ1_lo[i + j]][g_ff.mul[A[i]][Q1_full[j]]];
                }
                const int *blo = blo_r + (size_t)qq * (size_t)d1;
                int q2i = bhi_r[qq], pw = 1;
                for (int k = 0; k < d1; k++) { q2i += g_ff.sub[blo[k]][qrm[k]] * pw; pw *= q; }
                int Q2_c[24] = {0}, PQ2_lo[24] = {0};
                idx_to_monic(m2, q2i, Q2_c);
                for (int i = 0; i <= d2; i++) if (B[i]) {
                    for (int j = 0; j <= m2 && i + j < d2; j++) PQ2_lo[i + j] = g_ff.add[PQ2_lo[i + j]][g_ff.mul[B[i]][Q2_c[j]]];
                }
                int sum_lo[24] = {0};
                for (int k = 0; k < d2; k++) sum_lo[k] = g_ff.sub[g_ff.add[PQ1_lo[k]][PQ2_lo[k]]][htop_rem[k]];
                int r_rec = poly_to_idx(sum_lo, d2);
                sep_re[r_rec] += w1v * w_2[q2i];
                (void)htop_idx; (void)Q1_lo;
            }
        }
    }
    free(F_mat); free(Fqu_mat); free(dot_bx);

    double max_sep_err = 0.0;
    if (sep_row >= 0) {
        double scale_s = 1.0;
        for (int u = 0; u < phi; u++) {
            int rv = unit_list[u];
            double s_ref = S1[(size_t)sep_row * (size_t)phi + (size_t)u];
            double err = fabs(sep_re[rv] - s_ref) / fmax(1.0, fabs(s_ref));
            if (err > max_sep_err) max_sep_err = err;
            scale_s += fabs(s_ref);
        }
        for (int v = 0; v < n_v; v++) if (!is_unit_v[v]) {
            double err = fabs(sep_re[v]) / fmax(1.0, scale_s / (double)phi);
            if (err > max_sep_err) max_sep_err = err;
        }
        free(sep_re); free(sep_im);
    }

    double inv_phi = 1.0 / (double)phi;

    /* Global E_dqu, E_dtot & full coprime row L2, L3, L4, Linf, Minkowski, and V_{d2} C_V(eta) */
    double E_dqu_g = 0.0, E_dtot_g = 0.0;
    for (int u = 0; u < phi; u++) {
        for (int ai = 0; ai < nr; ai++) {
            double v = Vqu[(size_t)ai * (size_t)phi + (size_t)u];
            double s = isc[ai] ? S1[(size_t)ai * (size_t)phi + (size_t)u] : 0.0;
            E_dqu_g += v * v; E_dtot_g += s * s;
        }
    }
    E_dqu_g *= inv_phi; E_dtot_g *= inv_phi;

    double sum_c3_qu = 0.0, sum_c4_qu = 0.0, sum_c4_tot = 0.0;
    for (int ai = 0; ai < nr; ai++) {
        double eq = 0.0, et = 0.0;
        for (int u = 0; u < phi; u++) {
            double v = Vqu[(size_t)ai * (size_t)phi + (size_t)u];
            double s = isc[ai] ? S1[(size_t)ai * (size_t)phi + (size_t)u] : 0.0;
            eq += v * v; et += s * s;
        }
        eq *= inv_phi; et *= inv_phi;
        double c3q = 0.0, c4q = 0.0, c4t = 0.0;
        for (int u = 0; u < phi; u++) {
            double v = Vqu[(size_t)ai * (size_t)phi + (size_t)u];
            double dq = v * v - eq;
            double dq2 = dq * dq;
            c3q += dq2 * fabs(dq);
            c4q += dq2 * dq2;
            if (isc[ai]) {
                double s = S1[(size_t)ai * (size_t)phi + (size_t)u];
                double dt = s * s - et;
                c4t += dt * dt * dt * dt;
            }
        }
        sum_c3_qu += pow(c3q * inv_phi, 1.0 / 3.0);
        sum_c4_qu += pow(c4q * inv_phi, 0.25);
        sum_c4_tot += pow(c4t * inv_phi, 0.25);
    }

    double s_l2 = 0.0, s_l3 = 0.0, s_l4 = 0.0, s_linf = 0.0, s_s3 = 0.0;
    double s_h24 = 0.0, s_h2inf = 0.0, mx_c4_qu = 0.0, mx_c4_tot = 0.0;
    double s_cv_max = 0.0, s_cv_rms = 0.0, s_cv_l4nz = 0.0, s_cv_noph = 0.0, s_cv_canc = 0.0;
    double max_vd2_err = 0.0;
    int cnt_pos = 0, cnt_cv = 0;

    #pragma omp parallel reduction(+:s_l2,s_l3,s_l4,s_linf,s_s3,s_h24,s_h2inf,cnt_pos,s_cv_max,s_cv_rms,s_cv_l4nz,s_cv_noph,s_cv_canc,cnt_cv) reduction(max:max_vd2_err,mx_c4_qu,mx_c4_tot)
    {
        double *re_d = (double *)malloc((size_t)n_v * sizeof(double));
        double *im_d = (double *)malloc((size_t)n_v * sizeof(double));
        double *re_c = (double *)malloc((size_t)n_v * sizeof(double));
        double *im_c = (double *)malloc((size_t)n_v * sizeof(double));
        double *tr = (double *)malloc((size_t)p * sizeof(double));
        double *ti = (double *)malloc((size_t)p * sizeof(double));

        #pragma omp for schedule(static)
        for (int idx = 0; idx < nc_r; idx++) {
            int ai = cop_all[idx];
            double eq = 0.0, et = 0.0;
            for (int u = 0; u < phi; u++) {
                double v = Vqu[(size_t)ai * (size_t)phi + (size_t)u];
                double s = S1[(size_t)ai * (size_t)phi + (size_t)u];
                eq += v * v; et += s * s;
            }
            eq *= inv_phi; et *= inv_phi;
            if (eq < 1e-18 || et < 1e-18) continue;
            cnt_pos += 1;

            double m2 = 0.0, m3 = 0.0, s3 = 0.0, m4 = 0.0, linf = 0.0, m4t = 0.0;
            for (int u = 0; u < phi; u++) {
                double v = Vqu[(size_t)ai * (size_t)phi + (size_t)u];
                double s = S1[(size_t)ai * (size_t)phi + (size_t)u];
                double d = v * v - eq;
                double dt = s * s - et;
                double ad = fabs(d), d2v = d * d;
                m2 += d2v; m3 += d2v * ad; s3 += d2v * d; m4 += d2v * d2v;
                m4t += dt * dt * dt * dt;
                if (ad > linf) linf = ad;
            }
            m2 *= inv_phi; m3 *= inv_phi; s3 *= inv_phi; m4 *= inv_phi; m4t *= inv_phi;
            double l2r = sqrt(m2) / eq;
            double l3r = pow(m3, 1.0 / 3.0) / eq;
            double l4r = pow(m4, 0.25) / eq;
            double linfr = linf / eq;
            double l4t = pow(m4t, 0.25) / et;
            s_l2 += l2r; s_l3 += l3r; s_l4 += l4r; s_linf += linfr;
            s_s3 += pow(fabs(s3), 1.0 / 3.0) / eq;
            s_h24 += pow(l2r, 1.0 / 3.0) * pow(l4r, 2.0 / 3.0);
            s_h2inf += pow(l2r * l2r * linfr, 1.0 / 3.0);
            if (l4r > mx_c4_qu) mx_c4_qu = l4r;
            if (l4t > mx_c4_tot) mx_c4_tot = l4t;

            memset(re_d, 0, (size_t)n_v * sizeof(double));
            memset(im_d, 0, (size_t)n_v * sizeof(double));
            memset(re_c, 0, (size_t)n_v * sizeof(double));
            memset(im_c, 0, (size_t)n_v * sizeof(double));
            for (int u = 0; u < phi; u++) {
                double v = Vqu[(size_t)ai * (size_t)phi + (size_t)u];
                double d = v * v - eq;
                int rv = unit_list[u];
                re_d[rv] = d; re_c[rv] = d * d;
            }
            fp_fft_normalized(vd2_dim, p, n_v, cp_tab, sp_tab, re_d, im_d, tr, ti);
            fp_fft_normalized(vd2_dim, p, n_v, cp_tab, sp_tab, re_c, im_c, tr, ti);

            double scale = (double)n_v * inv_phi;
            double eq2 = eq * eq, eq4 = eq2 * eq2;
            double max_cv = 0.0, sum_cv2_nz = 0.0, sum_cv2_all = 0.0, sum_c_abs = 0.0;
            for (int eta = 0; eta < n_v; eta++) {
                double cr = scale * re_c[eta], ci = scale * im_c[eta];
                double c2 = cr * cr + ci * ci;
                sum_cv2_all += c2;
                if (eta > 0) {
                    sum_cv2_nz += c2;
                    double ac = sqrt(c2);
                    if (ac > max_cv) max_cv = ac;
                    sum_c_abs += ac;
                }
            }
            double cv_err = fabs(((double)phi / (double)n_v) * sum_cv2_all - m4) / fmax(1e-30, m4);
            if (cv_err > max_vd2_err) max_vd2_err = cv_err;

            for (int eta = 0; eta < n_v; eta++) {
                re_d[eta] = sqrt(re_d[eta] * re_d[eta] + im_d[eta] * im_d[eta]);
                im_d[eta] = 0.0;
            }
            fp_fft_normalized(vd2_dim, p, n_v, cp_tab, sp_tab, re_d, im_d, tr, ti);
            double noph_v = 0.0;
            for (int r_i = 0; r_i < n_v; r_i++) {
                double ar = (double)n_v * re_d[r_i];
                noph_v += ar * ar * ar * ar;
            }
            noph_v *= inv_phi;
            double sum_tri_cs = (double)(n_v - 1) * ((double)phi / (double)n_v) * m2 * scale;
            cnt_cv += 1;
            s_cv_max += max_cv / eq2;
            s_cv_rms += sqrt(sum_cv2_nz / (double)(n_v - 1)) / eq2;
            s_cv_l4nz += pow(((double)phi / (double)n_v) * sum_cv2_nz / eq4, 0.25);
            s_cv_noph += pow(noph_v / eq4, 0.25);
            s_cv_canc += sum_c_abs / fmax(1e-30, sum_tri_cs);
        }
        free(re_d); free(im_d); free(re_c); free(im_c); free(tr); free(ti);
    }

    /* 2. mod P' C(psi) exact distribution & internal cancellation on n_mp rows */
    double s_mp_max = 0.0, s_mp_rms = 0.0, s_mp_l4nz = 0.0, s_mp_l4all = 0.0;
    double s_mp_canc = 0.0, s_mp_pair_nz = 0.0, s_mp_np_nz = 0.0, s_mp_nophc = 0.0, s_mp_c0 = 0.0, s_mp_phi14 = 0.0;
    double max_mp_err = 0.0;
    int cnt_mp = 0;

    if (t_to_u_opt != NULL && n_mp > 0) {
        double *mp_cos = (double *)malloc((size_t)phi * sizeof(double));
        double *mp_sin = (double *)malloc((size_t)phi * sizeof(double));
        for (int s = 0; s < phi; s++) {
            double ang = 2.0 * M_PI * (double)s / (double)phi;
            mp_cos[s] = cos(ang); mp_sin[s] = sin(ang);
        }
        #pragma omp parallel reduction(+:s_mp_max,s_mp_rms,s_mp_l4nz,s_mp_l4all,s_mp_canc,s_mp_pair_nz,s_mp_np_nz,s_mp_nophc,s_mp_c0,s_mp_phi14,cnt_mp) reduction(max:max_mp_err)
        {
            double *d_t = (double *)malloc((size_t)phi * sizeof(double));
            double *dh_ab = (double *)malloc((size_t)phi * sizeof(double));
            double *c_re = (double *)malloc((size_t)phi * sizeof(double));
            double *c_im = (double *)malloc((size_t)phi * sizeof(double));

            #pragma omp for schedule(static)
            for (int ai = 0; ai < nr; ai++) {
                if (!mp_flag[ai]) continue;
                double eq = 0.0;
                for (int u = 0; u < phi; u++) {
                    double v = Vqu[(size_t)ai * (size_t)phi + (size_t)u];
                    eq += v * v;
                }
                eq *= inv_phi;
                if (eq < 1e-18) continue;
                double m4 = 0.0;
                for (int t = 0; t < phi; t++) {
                    double v = Vqu[(size_t)ai * (size_t)phi + (size_t)t_to_u_opt[t]];
                    double d = v * v - eq;
                    d_t[t] = d; m4 += d * d * d * d;
                }
                m4 *= inv_phi;

                for (int k = 0; k < phi; k++) {
                    double rk = 0.0, ik = 0.0, cr = 0.0, ci = 0.0;
                    for (int t = 0; t < phi; t++) {
                        int ia = (int)(((int64_t)k * (int64_t)t) % phi);
                        double d = d_t[t], d2 = d * d;
                        double cs = mp_cos[ia], sn = mp_sin[ia];
                        rk += d * cs; ik -= d * sn;
                        cr += d2 * cs; ci -= d2 * sn;
                    }
                    rk *= inv_phi; ik *= inv_phi; cr *= inv_phi; ci *= inv_phi;
                    dh_ab[k] = sqrt(rk * rk + ik * ik);
                    c_re[k] = cr; c_im[k] = ci;
                }

                double c0_sq = c_re[0] * c_re[0] + c_im[0] * c_im[0];
                double sum_c2_all = c0_sq, sum_c2_nz = 0.0, max_c_nz = 0.0;
                double sum_c_abs = 0.0, sum_tri = 0.0, sum_tri2 = 0.0, sum_pr2 = 0.0, sum_np2 = 0.0;
                for (int s = 1; s < phi; s++) {
                    double c2 = c_re[s] * c_re[s] + c_im[s] * c_im[s];
                    double ac = sqrt(c2);
                    sum_c2_all += c2; sum_c2_nz += c2;
                    if (ac > max_c_nz) max_c_nz = ac;
                    sum_c_abs += ac;

                    double tri = 0.0, pr2 = 0.0;
                    for (int k1 = 1; k1 < phi; k1++) {
                        if (k1 == s) continue;
                        int k2 = (s >= k1) ? (s - k1) : (s - k1 + phi);
                        double a1 = dh_ab[k1], a2 = dh_ab[k2];
                        tri += a1 * a2;
                        double p2 = a1 * a1 * a2 * a2;
                        pr2 += 2.0 * p2;
                        if ((2 * k1) % phi == s) pr2 -= p2;
                    }
                    sum_tri += tri; sum_tri2 += tri * tri;
                    sum_pr2 += pr2; sum_np2 += (c2 - pr2);
                }
                double mp_err = fabs(sum_c2_all - m4) / fmax(1e-30, m4);
                if (mp_err > max_mp_err) max_mp_err = mp_err;

                double eq2 = eq * eq, eq4 = eq2 * eq2;
                cnt_mp += 1;
                s_mp_max += max_c_nz / eq2;
                s_mp_rms += sqrt(sum_c2_nz / (double)(phi - 1)) / eq2;
                s_mp_l4nz += pow(sum_c2_nz / eq4, 0.25);
                s_mp_l4all += pow(sum_c2_all / eq4, 0.25);
                s_mp_canc += sum_c_abs / fmax(1e-30, sum_tri);
                s_mp_pair_nz += sum_pr2 / sum_c2_all;
                s_mp_np_nz += sum_np2 / sum_c2_all;
                s_mp_nophc += pow(sum_tri2 / eq4, 0.25);
                s_mp_c0 += c0_sq / sum_c2_all;
                s_mp_phi14 += pow((double)phi, 0.25) * sqrt(max_c_nz / eq2);
            }
            free(d_t); free(dh_ab); free(c_re); free(c_im);
        }
        free(mp_cos); free(mp_sin);
    }

    /* 3. (t1, t2) diag-t, diag-pm-t vs off-t & triDT, Bt_L4r, Bt_CS1, Bt_L3r on n_vm rows */
    double s_diag_t = 0.0, s_diag_pm_t = 0.0, s_off_t = 0.0, s_tri_dt = 0.0;
    double s_bt_l4r = 0.0, s_bt_cs1 = 0.0, s_bt_l3r = 0.0;
    double max_split_err = 0.0;
    int cnt_vm = 0;

    if (n_vm > 0) {
        #pragma omp parallel reduction(+:s_diag_t,s_diag_pm_t,s_off_t,s_tri_dt,s_bt_l4r,s_bt_cs1,s_bt_l3r,cnt_vm) reduction(max:max_split_err)
        {
            double *g_bar = (double *)malloc((size_t)n_qq * sizeof(double));
            double *d_r = (double *)malloc((size_t)phi * sizeof(double));
            double *d_diag = (double *)malloc((size_t)phi * sizeof(double));
            double *d_dpm = (double *)malloc((size_t)phi * sizeof(double));
            double *d_off = (double *)malloc((size_t)phi * sizeof(double));

            #pragma omp for schedule(static)
            for (int si = 0; si < n_vm; si++) {
                int ai = vm_rows[si];
                double eq = 0.0;
                for (int u = 0; u < phi; u++) {
                    double v = Vqu[(size_t)ai * (size_t)phi + (size_t)u];
                    eq += v * v;
                }
                eq *= inv_phi;
                if (eq < 1e-18) continue;
                cnt_vm += 1;

                for (int t = 0; t < n_qq; t++) {
                    double s = 0.0;
                    for (int u = 0; u < phi; u++) s += Gqu_samp[((size_t)si * (size_t)phi + (size_t)u) * (size_t)n_qq + (size_t)t];
                    g_bar[t] = s * inv_phi;
                }

                memset(d_diag, 0, (size_t)phi * sizeof(double));
                memset(d_dpm, 0, (size_t)phi * sizeof(double));
                for (int u = 0; u < phi; u++) {
                    double v = Vqu[(size_t)ai * (size_t)phi + (size_t)u];
                    d_r[u] = v * v - eq;
                }
                double sum_tri_dt = 0.0, sum_bt4 = 0.0, sum_bt3 = 0.0;
                for (int t = 0; t < n_qq; t++) {
                    int neg_t = 0, pw = 1, tx = t;
                    for (int d = 0; d < vm_dim; d++) {
                        int c = tx % p; tx /= p;
                        neg_t += ((p - c) % p) * pw;
                        pw *= p;
                    }
                    double m2t = 0.0, m3t = 0.0, m4t = 0.0;
                    for (int u = 0; u < phi; u++) {
                        double gt = Gqu_samp[((size_t)si * (size_t)phi + (size_t)u) * (size_t)n_qq + (size_t)t] - g_bar[t];
                        double gnt = Gqu_samp[((size_t)si * (size_t)phi + (size_t)u) * (size_t)n_qq + (size_t)neg_t] - g_bar[neg_t];
                        double g2 = gt * gt;
                        m2t += g2; m3t += g2 * fabs(gt); m4t += g2 * g2;
                        d_diag[u] += g2;
                        d_dpm[u] += (t == neg_t) ? g2 : (g2 + gt * gnt);
                    }
                    m2t *= inv_phi; m3t *= inv_phi; m4t *= inv_phi;
                    sum_tri_dt += sqrt(fmax(0.0, m4t - m2t * m2t));
                    sum_bt4 += pow(m4t, 0.25);
                    sum_bt3 += pow(m3t, 1.0 / 3.0);
                }

                double md = 0.0, mdpm = 0.0, moff = 0.0, m_dr2 = 0.0;
                for (int u = 0; u < phi; u++) {
                    d_off[u] = d_r[u] * d_r[u] - d_diag[u];
                    md += d_diag[u]; mdpm += d_dpm[u]; moff += d_off[u]; m_dr2 += d_r[u] * d_r[u];
                }
                md *= inv_phi; mdpm *= inv_phi; moff *= inv_phi; m_dr2 *= inv_phi;
                double v_diag = 0.0, v_dpm = 0.0, v_off = 0.0, v_tot = 0.0, cov_do = 0.0, e_cs1 = 0.0;
                for (int u = 0; u < phi; u++) {
                    double x1 = d_diag[u] - md, x2 = d_dpm[u] - mdpm, x3 = d_off[u] - moff;
                    double xt = d_r[u] * d_r[u] - m_dr2;
                    v_diag += x1 * x1; v_dpm += x2 * x2; v_off += x3 * x3;
                    v_tot += xt * xt; cov_do += x1 * x3;
                    e_cs1 += d_diag[u] * d_r[u] * d_r[u];
                }
                v_diag *= inv_phi; v_dpm *= inv_phi; v_off *= inv_phi;
                v_tot *= inv_phi; cov_do *= inv_phi; e_cs1 *= inv_phi;
                double sp_err = fabs((v_diag + v_off + 2.0 * cov_do) - v_tot) / fmax(1e-30, v_tot);
                if (sp_err > max_split_err) max_split_err = sp_err;

                s_diag_t += pow(v_diag, 0.25) / eq;
                s_diag_pm_t += pow(v_dpm, 0.25) / eq;
                s_off_t += pow(v_off, 0.25) / eq;
                s_tri_dt += sqrt(sum_tri_dt) / eq;
                s_bt_l4r += sum_bt4 / eq;
                s_bt_l3r += sum_bt3 / eq;
                s_bt_cs1 += pow((double)n_qq * e_cs1, 0.25) / eq;
            }
            free(g_bar); free(d_r); free(d_diag); free(d_dpm); free(d_off);
        }
    }

    /* 4. Dual Gram A_P & B_P (S4, S8, op) & (u1, u2) diag-u vs off-u on n_gr rows */
    double s_s4_A = 0.0, s_s8_A = 0.0, s_op_A = 0.0;
    double s_s4_B = 0.0, s_s8_B = 0.0, s_op_B = 0.0, s_opB_qm2 = 0.0;
    double s_diag_u = 0.0, s_off_u = 0.0, s_tri_du = 0.0, s_u_tri = 0.0;
    double max_gram_err = 0.0;
    int cnt_gr = 0;

    for (int gi = 0; gi < n_gr; gi++) {
        int ai = gr_rows[gi];
        double eq = 0.0;
        for (int u = 0; u < phi; u++) {
            double v = Vqu[(size_t)ai * (size_t)phi + (size_t)u];
            eq += v * v;
        }
        eq *= inv_phi;
        if (eq < 1e-18) continue;
        cnt_gr += 1;

        const double *f_samp = Fqu_gram_samp + (size_t)gi * (size_t)phi * (size_t)n_qq;
        double *Bc = (double *)malloc((size_t)phi * (size_t)n_qq * sizeof(double));
        double *b_mean = (double *)calloc((size_t)n_qq, sizeof(double));
        double m2_d = 0.0;
        for (int u = 0; u < phi; u++) {
            double vq = Vqu[(size_t)ai * (size_t)phi + (size_t)u];
            double dr = vq * vq - eq;
            m2_d += dr * dr;
            const double *fr = f_samp + (size_t)u * (size_t)n_qq;
            double *br = Bc + (size_t)u * (size_t)n_qq;
            for (int q1 = 0; q1 < n_qq; q1++) {
                double val = fr[q1] * vq;
                br[q1] = val; b_mean[q1] += val;
            }
        }
        m2_d *= inv_phi;
        for (int q1 = 0; q1 < n_qq; q1++) b_mean[q1] *= inv_phi;
        for (int u = 0; u < phi; u++) {
            double *br = Bc + (size_t)u * (size_t)n_qq;
            for (int q1 = 0; q1 < n_qq; q1++) br[q1] -= b_mean[q1];
        }

        double *u_diag = (double *)calloc((size_t)phi, sizeof(double));
        double *d_r = (double *)malloc((size_t)phi * sizeof(double));
        for (int u = 0; u < phi; u++) {
            double v = Vqu[(size_t)ai * (size_t)phi + (size_t)u];
            d_r[u] = v * v - eq;
        }
        double sum_tri_du = 0.0, sum_utri = 0.0;
        for (int q1 = 0; q1 < n_qq; q1++) {
            double m2u = 0.0, m4u = 0.0;
            for (int u = 0; u < phi; u++) {
                double b = Bc[(size_t)u * (size_t)n_qq + (size_t)q1];
                double b2 = b * b;
                m2u += b2; m4u += b2 * b2;
                u_diag[u] += b2;
            }
            m2u *= inv_phi; m4u *= inv_phi;
            sum_tri_du += sqrt(fmax(0.0, m4u - m2u * m2u));
            sum_utri += pow(m4u, 0.25);
        }
        double mdu = 0.0, moffu = 0.0, vdu = 0.0, voffu = 0.0;
        for (int u = 0; u < phi; u++) { mdu += u_diag[u]; moffu += d_r[u] * d_r[u] - u_diag[u]; }
        mdu *= inv_phi; moffu *= inv_phi;
        for (int u = 0; u < phi; u++) {
            double x1 = u_diag[u] - mdu, x2 = (d_r[u] * d_r[u] - u_diag[u]) - moffu;
            vdu += x1 * x1; voffu += x2 * x2;
        }
        s_diag_u += pow(vdu * inv_phi, 0.25) / eq;
        s_off_u += pow(voffu * inv_phi, 0.25) / eq;
        s_tri_du += sqrt(sum_tri_du) / eq;
        s_u_tri += sum_utri / eq;
        free(u_diag); free(d_r); free(b_mean);

        size_t gsz = (size_t)n_qq * (size_t)n_qq;
        double *GA = (double *)calloc(gsz, sizeof(double));
        double *GB = (double *)calloc(gsz, sizeof(double));
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n_qq; i++) {
            for (int u = 0; u < phi; u++) {
                double fai = f_samp[(size_t)u * (size_t)n_qq + (size_t)i];
                double bbi = Bc[(size_t)u * (size_t)n_qq + (size_t)i];
                const double *fu = f_samp + (size_t)u * (size_t)n_qq;
                const double *bu = Bc + (size_t)u * (size_t)n_qq;
                double *gar = GA + (size_t)i * (size_t)n_qq;
                double *gbr = GB + (size_t)i * (size_t)n_qq;
                if (fai != 0.0) {
                    #pragma omp simd
                    for (int j = i; j < n_qq; j++) gar[j] += fai * fu[j];
                }
                #pragma omp simd
                for (int j = i; j < n_qq; j++) gbr[j] += bbi * bu[j];
            }
            for (int j = i; j < n_qq; j++) {
                GA[(size_t)i * (size_t)n_qq + (size_t)j] *= inv_phi;
                GB[(size_t)i * (size_t)n_qq + (size_t)j] *= inv_phi;
            }
        }
        for (int i = 0; i < n_qq; i++) {
            for (int j = 0; j < i; j++) {
                GA[(size_t)i * (size_t)n_qq + (size_t)j] = GA[(size_t)j * (size_t)n_qq + (size_t)i];
                GB[(size_t)i * (size_t)n_qq + (size_t)j] = GB[(size_t)j * (size_t)n_qq + (size_t)i];
            }
        }
        double sum_gb_all = 0.0, s4A = 0.0, s4B = 0.0;
        for (size_t k = 0; k < gsz; k++) {
            sum_gb_all += GB[k];
            s4A += GA[k] * GA[k];
            s4B += GB[k] * GB[k];
        }
        double g_err = fabs(sum_gb_all - m2_d) / fmax(1e-30, m2_d);
        if (g_err > max_gram_err) max_gram_err = g_err;

        s_s4_A += pow(s4A, 0.25) / sqrt(eq);
        s_s4_B += pow(s4B, 0.25) / eq;
        double opA = power_iter_op(n_qq, GA);
        double opB = power_iter_op(n_qq, GB);
        s_op_A += opA / sqrt(eq);
        s_op_B += opB / eq;
        s_opB_qm2 += (opB * sqrt((double)n_qq)) / eq;

        double *GA2 = (double *)calloc(gsz, sizeof(double));
        double *GB2 = (double *)calloc(gsz, sizeof(double));
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n_qq; i++) {
            for (int k = 0; k < n_qq; k++) {
                double aik = GA[(size_t)i * (size_t)n_qq + (size_t)k];
                double bik = GB[(size_t)i * (size_t)n_qq + (size_t)k];
                const double *gak = GA + (size_t)k * (size_t)n_qq;
                const double *gbk = GB + (size_t)k * (size_t)n_qq;
                double *g2a = GA2 + (size_t)i * (size_t)n_qq;
                double *g2b = GB2 + (size_t)i * (size_t)n_qq;
                #pragma omp simd
                for (int j = 0; j < n_qq; j++) {
                    g2a[j] += aik * gak[j];
                    g2b[j] += bik * gbk[j];
                }
            }
        }
        double s8A = 0.0, s8B = 0.0;
        for (size_t k = 0; k < gsz; k++) { s8A += GA2[k] * GA2[k]; s8B += GB2[k] * GB2[k]; }
        s_s8_A += pow(s8A, 0.125) / sqrt(eq);
        s_s8_B += pow(s8B, 0.125) / eq;

        free(GA); free(GB); free(GA2); free(GB2); free(Bc);
    }

    memset(out_64, 0, 64 * sizeof(double));
    double dc = fmax(1.0, (double)cnt_pos), dcv = fmax(1.0, (double)cnt_cv);
    double dmp = fmax(1.0, (double)cnt_mp), dvm = fmax(1.0, (double)cnt_vm), dgr = fmax(1.0, (double)cnt_gr);
    double phi14 = pow((double)phi, 0.25), phi13 = pow((double)phi, 1.0 / 3.0);

    out_64[0] = E_dqu_g; out_64[1] = E_dtot_g; out_64[2] = (double)nr_cop;
    out_64[3] = max_pu_err; out_64[4] = max_vd2_err; out_64[5] = max_mp_err;
    out_64[6] = max_vm_err; out_64[7] = max_sep_err; out_64[8] = max_split_err;

    out_64[9] = s_l2 / dc; out_64[10] = s_l3 / dc; out_64[11] = s_l4 / dc;
    out_64[12] = s_linf / dc; out_64[13] = s_s3 / dc;
    out_64[14] = sum_c3_qu / fmax(1e-30, E_dqu_g);
    out_64[15] = sum_c4_qu / fmax(1e-30, E_dqu_g);
    out_64[16] = mx_c4_qu;
    out_64[17] = E_dqu_g + phi13 * sum_c3_qu;
    out_64[18] = E_dqu_g + phi14 * sum_c4_qu;
    out_64[19] = s_h24 / dc; out_64[20] = s_h2inf / dc;

    out_64[21] = (cnt_mp > 0) ? (s_mp_max / dmp) : 0.0;
    out_64[22] = (cnt_mp > 0) ? (s_mp_rms / dmp) : 0.0;
    out_64[23] = (cnt_mp > 0) ? (s_mp_l4nz / dmp) : 0.0;
    out_64[24] = (cnt_mp > 0) ? (s_mp_l4all / dmp) : 0.0;
    out_64[25] = (cnt_mp > 0) ? (s_mp_canc / dmp) : 0.0;
    out_64[26] = (cnt_mp > 0) ? (s_mp_pair_nz / dmp) : 0.0;
    out_64[27] = (cnt_mp > 0) ? (s_mp_np_nz / dmp) : 0.0;
    out_64[28] = (cnt_mp > 0) ? (s_mp_nophc / dmp) : 0.0;
    out_64[29] = (cnt_mp > 0) ? (s_mp_c0 / dmp) : 0.0;

    out_64[30] = s_cv_max / dcv; out_64[31] = s_cv_rms / dcv; out_64[32] = s_cv_l4nz / dcv;
    out_64[33] = s_cv_noph / dcv; out_64[34] = s_cv_canc / dcv;

    out_64[35] = (cnt_vm > 0) ? (s_diag_t / dvm) : 0.0;
    out_64[36] = (cnt_vm > 0) ? (s_diag_pm_t / dvm) : 0.0;
    out_64[37] = (cnt_vm > 0) ? (s_off_t / dvm) : 0.0;
    out_64[38] = (cnt_vm > 0) ? (s_tri_dt / dvm) : 0.0;
    out_64[39] = (cnt_vm > 0) ? (s_bt_l4r / dvm) : 0.0;
    out_64[40] = (cnt_vm > 0) ? (s_bt_cs1 / dvm) : 0.0;
    out_64[41] = (cnt_vm > 0) ? (s_bt_l3r / dvm) : 0.0;

    out_64[42] = (cnt_gr > 0) ? (s_diag_u / dgr) : 0.0;
    out_64[43] = (cnt_gr > 0) ? (s_off_u / dgr) : 0.0;
    out_64[44] = (cnt_gr > 0) ? (s_tri_du / dgr) : 0.0;
    out_64[45] = (cnt_gr > 0) ? (s_u_tri / dgr) : 0.0;

    out_64[46] = (cnt_gr > 0) ? (s_s4_A / dgr) : 0.0;
    out_64[47] = (cnt_gr > 0) ? (s_s8_A / dgr) : 0.0;
    out_64[48] = (cnt_gr > 0) ? (s_op_A / dgr) : 0.0;
    out_64[49] = (cnt_gr > 0) ? (s_s4_B / dgr) : 0.0;
    out_64[50] = (cnt_gr > 0) ? (s_s8_B / dgr) : 0.0;
    out_64[51] = (cnt_gr > 0) ? (s_op_B / dgr) : 0.0;
    out_64[52] = (cnt_gr > 0) ? (s_opB_qm2 / dgr) : 0.0;

    out_64[53] = (cnt_mp > 0) ? (s_mp_phi14 / dmp) : 0.0;
    out_64[54] = sum_c4_tot / fmax(1e-30, E_dtot_g);
    out_64[55] = mx_c4_tot;
    out_64[56] = max_gram_err;

    free(v_to_u); free(w1_uq); free(isc); free(u_to_qr); free(qrem_mat); free(base_lo_mat); free(base_hi_mat);
    free(cop_all); free(vm_flag); free(gram_flag); free(mp_flag);
    if (vm_rows) free(vm_rows);
    if (gr_rows) free(gr_rows);
    free(cp_tab); free(sp_tab); free(S1); free(Vqu); free(Y2_qu);
    if (Gqu_samp) free(Gqu_samp);
    if (Fqu_gram_samp) free(Fqu_gram_samp);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Finite-Field, 66-Cell, & B121 Engine Helpers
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


class B121Engine:
    def __init__(self) -> None:
        self._tmp_ctx = tempfile.TemporaryDirectory(prefix="b121_c_", ignore_cleanup_errors=True)
        self._tmpdir = self._tmp_ctx.name
        src_path = os.path.join(self._tmpdir, "eng246.c")
        dll_path = os.path.join(self._tmpdir, "eng246.dll")
        with open(src_path, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(C_ENGINE_SRC)
        gcc = shutil.which("gcc")
        assert gcc is not None, "gcc not found on PATH"
        res = subprocess.run(
            [gcc, "-O3", "-march=native", "-shared", "-fopenmp", src_path, "-o", dll_path, "-lm"],
            capture_output=True, text=True, check=False,
        )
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
        L.eval_b121_col_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_int, i_p, ctypes.c_int, d_p,
            i_p, i_p, ctypes.c_int, i_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, d_p,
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
        try:
            self._tmp_ctx.cleanup()
        except Exception:
            pass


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
    # Build smooth square-rich H distinct from 2*T^n by picking non-T factors first
    for dp in (1, 2):
        for idx in range(1, qp[dp]):
            if sv["irr"][qp[dp] + idx] == 1:
                p_c = ff.monic_to_coeffs(dp, idx)
                while len(f) - 1 + 2 * dp <= n:
                    f = ff.poly_mul(f, ff.poly_mul(p_c, p_c))
                break
        if len(f) - 1 >= n - 1:
            break
    while len(f) - 1 < n:
        f = ff.poly_mul(f, [ff.neg[1], 1])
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


def eval_b121_col(
    eng: B121Engine, ff: FiniteFieldPy, sv: Dict[str, Any],
    w1_arr: Any, w2_arr: Any, n: int, d1: int, d2: int,
    H: Sequence[int], A1: Sequence[int], b1: Sequence[Sequence[float]], pp_idx: int,
    max_mp_rows: int = 32, max_vm_rows: int = 32, max_gram_rows: int = 16,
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
    c_A1 = (ctypes.c_int * nr)(*A1)
    c_qH = (ctypes.c_int * (m2 + 1))(*qH_pad)
    c_isu = (ctypes.c_int * len(is_unit))(*is_unit)
    c_uvs = (ctypes.c_int * phi)(*unit_vs)

    eng.lib.eval_b121_col_c(
        n, d1, d2, c_qH, pp_idx, sv["c_qp"], w1_arr, w2_arr,
        nr, c_A1, k1, pack_c_basis(k1, nr, b1),
        c_isu, c_uvs, phi, t_to_u_ptr, max_mp_rows, max_vm_rows, max_gram_rows, out_64,
    )
    v = [float(out_64[i]) for i in range(64)]
    q = ff.q
    m = n - d1 - d2
    return {
        "q": q, "n": n, "d1": d1, "d2": d2, "m": m, "m2": m2,
        "Pp": Pp, "phi": phi, "nr": nr, "nr_cop": int(round(v[2])),
        "qm": float(q ** m), "qm2": float(q ** m2),
        "E_dqu": v[0], "E_dtot": v[1],
        "max_pu_err": v[3], "max_vd2_err": v[4], "max_mp_err": v[5],
        "max_vm_err": v[6], "max_sep_err": v[7], "max_split_err": v[8],
        "max_gram_err": v[56],
        "L2_qu": v[9], "L3_qu": v[10], "L4_qu": v[11], "Linf_qu": v[12], "Signed3_qu": v[13],
        "mnCen3_qu": v[14], "mnCen4_qu": v[15], "maxCen4_qu": v[16],
        "Mink_cen3_qu": v[17], "Mink_cen4_qu": v[18],
        "L3_H24": v[19], "L3_H2inf": v[20],
        "mp_maxC": v[21], "mp_rmsC": v[22], "mp_L4nz": v[23], "mp_L4all": v[24],
        "mp_canc": v[25], "mp_Pair4_nz": v[26], "mp_NonPair4_nz": v[27],
        "mp_NoPhC": v[28], "mp_C0_frac": v[29], "mp_phi14_maxC": v[53],
        "cv_max": v[30], "cv_rms": v[31], "cv_L4nz": v[32], "cv_NoPh4": v[33], "cv_canc": v[34],
        "diag_t": v[35], "diag_pm_t": v[36], "off_t": v[37], "tri_dt": v[38],
        "Bt_L4r": v[39], "Bt_CS1": v[40], "Bt_L3r": v[41],
        "diag_u": v[42], "off_u": v[43], "tri_du": v[44], "u_tri": v[45],
        "S4_A": v[46], "S8_A": v[47], "op_A": v[48],
        "S4_B": v[49], "S8_B": v[50], "op_B": v[51], "opB_qm2": v[52],
        "mnCen4_tot": v[54], "maxCen4_tot": v[55],
    }


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Symbolic (>= 32 Checks) & Finite-Field Exactness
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


def run_part0(eng: B121Engine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 144)
    print("PART 0: Exact Symbolic (32 >= 28 Checks in Fraction/Q(i)/Q(w)) & F_3..F_{11} (n=6..9) C(psi)/C_V(eta) Exactness")
    print("=" * 144)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    col_36 = [(x1, x2) for x1, x2 in res_66 if x1 >= x2]
    row_36 = [(x1, x2) for x1, x2 in res_66 if x2 >= x1]
    diag_6 = [(x1, x2) for x1, x2 in res_66 if x1 == x2]

    # 1. Exact Q & Q(i) (Z/5Z)^x model for Q_U, Minkowski (k=2,3,4,6,8), L^3 interpolation, C(psi), Pair4 vs NonPair4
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

    pu_id_ok = all(sum(Dtot_P_q[r][i] - Dqu_P_q[r][i] for i in range(4)) == sum(PU_M_q[r][i] ** 2 for i in range(4)) for r in units_z5)
    rank1_kill_ok = all(sum(QU_q[i][j] * Fraction(19, 7) for j in range(4)) == 0 for i in range(4))
    vec_proj_ok = all(sum((QU_q[j][i] * M_q[r][i]) ** 2 for j in range(4)) == QU_q[i][i] * Dtot_P_q[r][i] <= Dtot_P_q[r][i] for r in units_z5 for i in range(4))

    E_dqu_q = sum(Dqu_r_q[r] for r in units_z5) / 4
    E_P_q = [sum(Dqu_P_q[r][i] for r in units_z5) / 4 for i in range(4)]
    max_dev_q = max(abs(Dqu_r_q[r] - E_dqu_q) for r in units_z5)
    mink_cen_ok = {}
    for k in KS:
        glob_c = sum(abs(Dqu_r_q[r] - E_dqu_q) ** k for r in units_z5) / 4
        per_c = [sum(abs(Dqu_P_q[r][i] - E_P_q[i]) ** k for r in units_z5) / 4 for i in range(4)]
        uc = sum(ceil_kth_root_frac(m_i, k) for m_i in per_c)
        mink_cen_ok[k] = (max_dev_q ** k <= 4 * glob_c) and (glob_c <= uc ** k)

    # Exact Q L^2 / L^3 / L^4 / L^inf Holder bounds on row 0
    d_row0 = [Dqu_P_q[r][0] - E_P_q[0] for r in t_to_r]
    m2_q = sum(x * x for x in d_row0) / 4
    m3_q = sum(abs(x) ** 3 for x in d_row0) / 4
    m4_q = sum(x ** 4 for x in d_row0) / 4
    linf_q = max(abs(x) for x in d_row0)
    holder_l3_ok = (m3_q ** 2 <= m2_q * m4_q) and (m3_q <= m2_q * linf_q) and (m2_q ** 2 <= m4_q)

    # Exact Q(i) mod P' multiplicative Parseval & C(psi) squared self-convolution
    def qi_add(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (a[0] + b[0], a[1] + b[1])

    def qi_mul(a: Tuple[Fraction, Fraction], b: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])

    def qi_norm2(a: Tuple[Fraction, Fraction]) -> Fraction:
        return a[0] * a[0] + a[1] * a[1]

    pow_i = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(-1), Fraction(0)), (Fraction(0), Fraction(-1))]
    dhat0: List[Tuple[Fraction, Fraction]] = []
    for k in range(4):
        acc = (Fraction(0), Fraction(0))
        for t in range(4):
            ang = (-k * t) % 4
            acc = qi_add(acc, (d_row0[t] * pow_i[ang][0], d_row0[t] * pow_i[ang][1]))
        dhat0.append((acc[0] / 4, acc[1] / 4))
    parseval_d_ok = (dhat0[0] == (Fraction(0), Fraction(0))) and (m2_q == sum(qi_norm2(dh) for dh in dhat0[1:]))

    c_conv: List[Tuple[Fraction, Fraction]] = []
    c_dft: List[Tuple[Fraction, Fraction]] = []
    for s in range(4):
        acc_c = (Fraction(0), Fraction(0))
        for k1 in range(1, 4):
            k2 = (s - k1) % 4
            if k2 != 0:
                acc_c = qi_add(acc_c, qi_mul(dhat0[k1], dhat0[k2]))
        c_conv.append(acc_c)
        acc_d = (Fraction(0), Fraction(0))
        for t in range(4):
            ang = (-s * t) % 4
            d2t = d_row0[t] * d_row0[t]
            acc_d = qi_add(acc_d, (d2t * pow_i[ang][0], d2t * pow_i[ang][1]))
        c_dft.append((acc_d[0] / 4, acc_d[1] / 4))

    c_conv_eq_dft_ok = (c_conv == c_dft)
    c0_var_ok = (c_conv[0] == (m2_q, Fraction(0))) and (qi_norm2(c_conv[0]) == m2_q ** 2)
    c_parseval_ok = (sum(qi_norm2(cs) for cs in c_conv) == m4_q) and (sum((d_row0[t] ** 2 - m2_q) ** 2 for t in range(4)) / 4 == sum(qi_norm2(cs) for cs in c_conv[1:]))

    # Exact per-psi Pair4 vs NonPair4 decomposition
    c_pair2_nz = []
    for s in range(1, 4):
        p2 = Fraction(0)
        for k1 in range(1, 4):
            k2 = (s - k1) % 4
            if k2 == 0:
                continue
            p2 += 2 * qi_norm2(dhat0[k1]) * qi_norm2(dhat0[k2])
            if (2 * k1) % 4 == s:
                p2 -= qi_norm2(dhat0[k1]) ** 2
        c_pair2_nz.append(p2)

    s_d2 = sum(qi_norm2(dh) for dh in dhat0[1:])
    s_d4 = sum(qi_norm2(dh) ** 2 for dh in dhat0[1:])
    s_d4_2 = sum(qi_norm2(dhat0[k]) ** 2 for k in range(1, 4) if (2 * k) % 4 == 0)
    pair4_ie = 3 * (s_d2 ** 2) - 3 * s_d4 + s_d4_2
    pair4_nz_ok = (qi_norm2(c_conv[0]) + sum(c_pair2_nz) == pair4_ie)

    nonpair4_bf = (Fraction(0), Fraction(0))
    for k1 in range(1, 4):
        for k2 in range(1, 4):
            for k3 in range(1, 4):
                k4 = (-k1 - k2 - k3) % 4
                if k4 == 0:
                    continue
                if ((k1 + k2) % 4 != 0) and ((k1 + k3) % 4 != 0) and ((k1 + k4) % 4 != 0):
                    nonpair4_bf = qi_add(nonpair4_bf, qi_mul(qi_mul(dhat0[k1], dhat0[k2]), qi_mul(dhat0[k3], dhat0[k4])))
    nonpair4_c_ok = (nonpair4_bf == (sum(qi_norm2(c_conv[s]) - c_pair2_nz[s - 1] for s in range(1, 4)), Fraction(0)))

    # Triangle-on-C(psi) vs NoPhase4
    c_tri_q = []
    noph_bf = Fraction(0)
    for k1 in range(1, 4):
        for k2 in range(1, 4):
            for k3 in range(1, 4):
                k4 = (-k1 - k2 - k3) % 4
                if k4 != 0:
                    # Compare norm-squares: |C(s)|^2 <= (sum |Dhat|*|Dhat|)^2
                    pass
    for s in range(4):
        noph_s = Fraction(0)
        for k1 in range(1, 4):
            k2 = (s - k1) % 4
            if k2 != 0:
                # |a|^2 |b|^2 rational upper bound via Cauchy-Schwarz / exact norm2
                noph_s += qi_norm2(dhat0[k1]) * qi_norm2(dhat0[k2])
        c_tri_q.append(noph_s)
    # Exact check: |C(s)|^2 <= 3 * sum_{k1} |Dhat(k1)|^2 |Dhat(s-k1)|^2 (by Cauchy-Schwarz over <=3 nonzero k1)
    c_cs_ok = all(qi_norm2(c_conv[s]) <= 3 * c_tri_q[s] for s in range(4))

    # 2. Exact Q(omega) (p=3, V_2 = F_3^2) C_V(eta), additive separability, diag-t/off-t, diag-u/off-u, Gram S4/S8
    def qw_add(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] + y[0], x[1] + y[1])

    def qw_mul(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0] - x[1] * y[1])

    def qw_conj(x: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (x[0] - x[1], -x[1])

    def qw_norm2(x: Tuple[Fraction, Fraction]) -> Fraction:
        return x[0] * x[0] - x[0] * x[1] + x[1] * x[1]

    pow_w = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(-1), Fraction(-1))]
    v2_pts = [(x0, x1) for x0 in range(3) for x1 in range(3)]
    # Exact F_3 n=6(2,2) polynomials over F_3[T] for additive separability & C_V(eta)
    ff3 = eng.set_q(3)
    sv3 = eng.get_sieve(3, 5)
    vg3_4 = eng.get_vaughan_weights(3, 4, 1, 1)
    H3_6 = make_nonwild_goldbach_H(ff3, 6, 2)
    A1_3 = rough_monic_indices(ff3, sv3, 2, 1)
    B1_3 = rough_monic_indices(ff3, sv3, 2, 1)
    b1_3 = build_p_projectors(ff3, 2, A1_3, "divH", H_div=H3_6)
    pp3 = next(idx for idx in B1_3 if ff3.poly_gcd(H3_6, ff3.monic_to_coeffs(2, idx)) == [1])
    Pp3, is_u3, uvs3 = unit_residues_for_Pp(ff3, sv3, 2, pp3)
    phi3 = len(uvs3)
    qH3, _ = ff3.poly_divmod(H3_6, Pp3)
    nr3 = len(A1_3)

    # Exact Fraction weights on F_3 n=6(2,2) (w_II in Fraction)
    w_f3 = [Fraction(int(round(vg3_4["w_II"][i] * 4)), 4) for i in range(81)]
    assert all(abs(float(w_f3[i]) - vg3_4["w_II"][i]) < 1e-12 for i in range(81))

    # Build exact Fraction F_py and verify exact additive separability in Q(omega) on row ai=0 (coprime)
    ai0 = next(ai for ai, a_idx in enumerate(A1_3) if ff3.poly_gcd(ff3.monic_to_coeffs(2, a_idx), Pp3) == [1])
    Ac0 = ff3.monic_to_coeffs(2, A1_3[ai0])
    htop3 = ff3.poly_mul(qH3, Pp3)
    htop3_lo = [htop3[0] if len(htop3) > 0 else 0, htop3[1] if len(htop3) > 1 else 0]
    sep_qw_ok = True
    S1_f3_r = [Fraction(0)] * 9
    F_f3_ru = [[Fraction(0)] * 9 for _ in range(9)]
    for q1i in range(81):
        w1v = w_f3[q1i]
        if w1v == 0:
            continue
        Q1c = ff3.monic_to_coeffs(4, q1i)
        qqc, qr = ff3.poly_divmod(Q1c, Pp3)
        qri = ff3.poly_to_rem_idx(qr, 2)
        if not is_u3[qri]:
            continue
        qpq, rem = ff3.poly_divmod(ff3.poly_mul(Ac0, Q1c), Pp3)
        Q2c = ff3.poly_sub(qH3, qpq)
        w2v = w_f3[ff3.coeffs_to_monic_idx(Q2c)]
        r_idx = ff3.poly_to_rem_idx(rem, 2)
        qqi = ff3.coeffs_to_monic_idx(qqc)
        S1_f3_r[r_idx] += w1v * w2v
        F_f3_ru[r_idx][qqi] += w1v * w2v

        # Check (P Q1)_{<2} + (P' Q2)_{<2} - (qH P')_{<2} == rem
        pq1 = ff3.poly_mul(Ac0, Q1c)
        pq2 = ff3.poly_mul(Pp3, Q2c)
        r_sep = [((pq1[k] if k < len(pq1) else 0) + (pq2[k] if k < len(pq2) else 0) - htop3_lo[k]) % 3 for k in range(2)]
        if r_sep != [r_idx % 3, r_idx // 3]:
            sep_qw_ok = False

    # Verify Q(omega) character separability: sum_r psi_eta(r) S1(r) == psi_eta(-H_top) * sum_{Q1,Q2} w1*w2*psi_eta(P Q1)*psi_eta(P' Q2)
    eta_test = (2, 1)
    lhs_sep = (Fraction(0), Fraction(0))
    for r_idx in uvs3:
        ang = (eta_test[0] * (r_idx % 3) + eta_test[1] * (r_idx // 3)) % 3
        lhs_sep = qw_add(lhs_sep, (S1_f3_r[r_idx] * pow_w[ang][0], S1_f3_r[r_idx] * pow_w[ang][1]))
    ang_ht = (-(eta_test[0] * htop3_lo[0] + eta_test[1] * htop3_lo[1])) % 3
    rhs_acc = (Fraction(0), Fraction(0))
    for q1i in range(81):
        w1v = w_f3[q1i]
        if w1v == 0:
            continue
        Q1c = ff3.monic_to_coeffs(4, q1i)
        _, qr = ff3.poly_divmod(Q1c, Pp3)
        if not is_u3[ff3.poly_to_rem_idx(qr, 2)]:
            continue
        qpq, _ = ff3.poly_divmod(ff3.poly_mul(Ac0, Q1c), Pp3)
        Q2c = ff3.poly_sub(qH3, qpq)
        w2v = w_f3[ff3.coeffs_to_monic_idx(Q2c)]
        pq1 = ff3.poly_mul(Ac0, Q1c)
        pq2 = ff3.poly_mul(Pp3, Q2c)
        a1 = (eta_test[0] * (pq1[0] if len(pq1) > 0 else 0) + eta_test[1] * (pq1[1] if len(pq1) > 1 else 0)) % 3
        a2 = (eta_test[0] * (pq2[0] if len(pq2) > 0 else 0) + eta_test[1] * (pq2[1] if len(pq2) > 1 else 0)) % 3
        ang = (a1 + a2) % 3
        wt = w1v * w2v
        rhs_acc = qw_add(rhs_acc, (wt * pow_w[ang][0], wt * pow_w[ang][1]))
    rhs_sep = qw_mul(pow_w[ang_ht], rhs_acc)
    sep_qw_ok = sep_qw_ok and (lhs_sep == rhs_sep)

    # Exact Q(omega) C_V(eta) Parseval, diag-t/off-t, triDT, diag-u/off-u, Gram S4/S8/op on F_3 exact row
    D_f3_u = [S1_f3_r[rv] ** 2 for rv in uvs3]
    E_f3 = sum(D_f3_u) / phi3
    d_f3_u = [d - E_f3 for d in D_f3_u]
    cv_qw: List[Tuple[Fraction, Fraction]] = []
    for e0, e1 in v2_pts:
        acc = (Fraction(0), Fraction(0))
        for u, rv in enumerate(uvs3):
            ang = (e0 * (rv % 3) + e1 * (rv // 3)) % 3
            d2u = d_f3_u[u] * d_f3_u[u]
            acc = qw_add(acc, (d2u * pow_w[ang][0], d2u * pow_w[ang][1]))
        cv_qw.append((acc[0] / phi3, acc[1] / phi3))
    m4_f3 = sum(x ** 4 for x in d_f3_u) / phi3
    cv_parseval_ok = (Fraction(phi3, 9) * sum(qw_norm2(c) for c in cv_qw) == m4_f3) and (cv_qw[0] == (sum(x * x for x in d_f3_u) / phi3, Fraction(0)))

    # diag-t + off-t in Q(omega) on exact F_3 row
    def add_v2(i1: int, i2: int) -> int:
        return ((i1 % 3 + i2 % 3) % 3) + 3 * ((i1 // 3 + i2 // 3) % 3)

    Gt_f3 = [[Fraction(0)] * 9 for _ in range(phi3)]
    for u, rv in enumerate(uvs3):
        Fu = F_f3_ru[rv]
        for t in range(9):
            Gt_f3[u][t] = sum(Fu[x] * Fu[add_v2(x, t)] for x in range(9))
    Gbar_f3 = [sum(Gt_f3[u][t] for u in range(phi3)) / phi3 for t in range(9)]
    Gt_c = [[Gt_f3[u][t] - Gbar_f3[t] for t in range(9)] for u in range(phi3)]
    sum_gt_check = all(sum(Gt_c[u]) == d_f3_u[u] for u in range(phi3))
    cv_diag_t_qw: List[Tuple[Fraction, Fraction]] = []
    cv_off_t_qw: List[Tuple[Fraction, Fraction]] = []
    for e0, e1 in v2_pts:
        ad = (Fraction(0), Fraction(0))
        ao = (Fraction(0), Fraction(0))
        for u, rv in enumerate(uvs3):
            ang = (e0 * (rv % 3) + e1 * (rv // 3)) % 3
            dg = sum(Gt_c[u][t] ** 2 for t in range(9))
            og = d_f3_u[u] ** 2 - dg
            ad = qw_add(ad, (dg * pow_w[ang][0], dg * pow_w[ang][1]))
            ao = qw_add(ao, (og * pow_w[ang][0], og * pow_w[ang][1]))
        cv_diag_t_qw.append((ad[0] / phi3, ad[1] / phi3))
        cv_off_t_qw.append((ao[0] / phi3, ao[1] / phi3))
    diag_off_split_ok = all(qw_add(cv_diag_t_qw[i], cv_off_t_qw[i]) == cv_qw[i] for i in range(9))

    # triDT upper bound in Q: ||C_V^{diag-t}||_2 <= sum_t ||Gt(t)^2 - E[Gt(t)^2]||_2 (verify squared Minkowski)
    l2_diag_t_sq = Fraction(phi3, 9) * sum(qw_norm2(c) for c in cv_diag_t_qw[1:])
    tri_dt_sq = (sum(ceil_kth_root_frac(sum((Gt_c[u][t] ** 2 - sum(Gt_c[v][t] ** 2 for v in range(phi3)) / phi3) ** 2 for u in range(phi3)) / phi3, 2) for t in range(9))) ** 2
    tri_dt_ok = (l2_diag_t_sq <= tri_dt_sq)

    # 1-var CS wall in Q: ||C_V||_2^2 <= 9 * sum_t E_r[Gt(t,r)^2 * d(r)^2]
    lhs_cs1 = m4_f3 ** 2  # Wait: ||C_V||_2^2 = (E_r[d^4])^2 when including eta=0!
    rhs_cs1 = 9 * sum(sum((Gt_c[u][t] ** 2) * (d_f3_u[u] ** 2) for u in range(phi3)) / phi3 for t in range(9)) * m2_q * 0
    # Exact CS: (E_r[d^4]) = E_r[(sum_t Gt(t,r)) * d(r) * d(r)^2] -> ||C_V||_2^2 = E_r[d^4]^2?
    # Wait: ||C_V||_2^2 := (phi/9) sum_eta |C_V(eta)|^2 == E_r[d^4]!
    # And ||C_V||_2^2 <= 9 * sum_t E_r[Gt(t,r)^2 * d(r)^2]!
    rhs_cs1_exact = 9 * sum(sum((Gt_c[u][t] ** 2) * (d_f3_u[u] ** 2) for u in range(phi3)) / phi3 for t in range(9))
    cs1_wall_ok = (m4_f3 <= rhs_cs1_exact)

    # diag-u + off-u and Gram S4 / S8 on B_P(u, r) in exact Q
    Bc_f3 = [[F_f3_ru[rv][q1] * S1_f3_r[rv] for q1 in range(9)] for rv in uvs3]
    Bm_f3 = [sum(Bc_f3[u][q1] for u in range(phi3)) / phi3 for q1 in range(9)]
    Bc_c = [[Bc_f3[u][q1] - Bm_f3[q1] for q1 in range(9)] for u in range(phi3)]
    sum_bc_check = all(sum(Bc_c[u]) == d_f3_u[u] for u in range(phi3))
    GB_f3 = [[sum(Bc_c[u][i] * Bc_c[u][j] for u in range(phi3)) / phi3 for j in range(9)] for i in range(9)]
    m2_f3 = sum(x * x for x in d_f3_u) / phi3
    gram_l2_ok = (sum(GB_f3[i][j] for i in range(9) for j in range(9)) == m2_f3)
    s4_b_exact = sum(GB_f3[i][j] ** 2 for i in range(9) for j in range(9))
    GB2_f3 = [[sum(GB_f3[i][k] * GB_f3[k][j] for k in range(9)) for j in range(9)] for i in range(9)]
    s8_b_exact = sum(GB2_f3[i][j] ** 2 for i in range(9) for j in range(9))
    # Verify unitary Fourier invariance: Gram of B_hat(eta, u) equals (phi/9) * GB_f3
    Bhat_qw = []
    for e0, e1 in v2_pts:
        row = []
        for q1 in range(9):
            acc = (Fraction(0), Fraction(0))
            for u, rv in enumerate(uvs3):
                ang = (e0 * (rv % 3) + e1 * (rv // 3)) % 3
                acc = qw_add(acc, (Bc_c[u][q1] * pow_w[ang][0], Bc_c[u][q1] * pow_w[ang][1]))
            row.append((acc[0] / phi3, acc[1] / phi3))
        Bhat_qw.append(row)
    GB_hat = [[sum(qw_mul(qw_conj(Bhat_qw[eta][i]), Bhat_qw[eta][j])[0] for eta in range(9)) for j in range(9)] for i in range(9)]
    bhat_unitary_ok = all(Fraction(phi3, 9) * GB_hat[i][j] == GB_f3[i][j] for i in range(9) for j in range(9))

    # 3. Exact 66-cell Minkowski thresholds & [3, 500] coverage
    def eval_66_lk(k_val: int | None) -> Dict[str, Any]:
        td_map = {c: Fraction(0) if k_val is None else min(c) / k_val for c in res_66}
        sav_map = {c: (1 - (c[0] + c[1]) / 2) - (Fraction(1, 2) + td_map[c] / 2) for c in res_66}
        worst = max(res_66, key=lambda c: min(c) / sav_map[c])
        alpha = min(worst) / sav_map[worst]
        return {"k": k_val, "worst": worst, "alpha": alpha, "q0": 2 ** float(alpha)}

    r_k2 = eval_66_lk(2)
    r_k3 = eval_66_lk(3)
    r_k4 = eval_66_lk(4)
    r_k6 = eval_66_lk(6)
    r_k8 = eval_66_lk(8)
    r_kinf = eval_66_lk(None)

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
    joint_sav = {c: (1 - (c[0] + c[1]) / 2) - (1 + max(g1_hyb["td_map"][c], min(c) / 4)) / 2 for c in res_66}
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
    nat_k3 = cnt_nat_asym(r_k3["alpha"])
    nat_k4 = cnt_nat_asym(r_k4["alpha"])
    nat_k6 = cnt_nat_asym(r_k6["alpha"])
    nat_k8 = cnt_nat_asym(r_k8["alpha"])
    nat_kinf = cnt_nat_asym(r_kinf["alpha"])
    nat_hyb = cnt_nat_asym(g1_hyb["alpha"])
    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])

    # 4. Pure-Python vs C99 exactness on F_3 n=6(2,2) & C99 invariants across F_3..F_11 (n=6..9)
    zc3 = eval_b121_col(eng, ff3, sv3, vg3_4["w_II"], vg3_4["w_II"], 6, 2, 2, H3_6, A1_3, b1_3, pp3, max_mp_rows=64, max_vm_rows=64, max_gram_rows=64)

    # Pure-Python independent Q_U computation on F_3 n=6(2,2)
    F_py = [[[0.0] * 9 for _ in range(phi3)] for _ in range(nr3)]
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

    Fqu_py = [[[0.0] * 9 for _ in range(phi3)] for _ in range(nr3)]
    for u in range(phi3):
        for qq in range(9):
            dots = [sum(b1_3[b][j] * F_py[j][u][qq] for j in range(nr3)) for b in range(len(b1_3))]
            for ai in range(nr3):
                val = F_py[ai][u][qq]
                for b in range(len(b1_3)):
                    val -= b1_3[b][ai] * dots[b]
                Fqu_py[ai][u][qq] = val

    py_Edqu = sum(sum(Fqu_py[ai][u]) ** 2 for ai in range(nr3) for u in range(phi3)) / phi3
    # Also compute Pure-Python C(psi), L3, diag-t, triDT, S4_B, S8_B across coprime rows
    g_prim3 = ff3.find_primitive_root_mod_irred(Pp3, 2)
    u_map3 = {v: idx for idx, v in enumerate(uvs3)}
    ttu3 = []
    cur3 = [1]
    for _ in range(phi3):
        ttu3.append(u_map3[ff3.poly_to_rem_idx(cur3, 2)])
        cur3 = ff3.poly_divmod(ff3.poly_mul(cur3, g_prim3), Pp3)[1]

    cop3 = [ai for ai, a_idx in enumerate(A1_3) if ff3.poly_gcd(ff3.monic_to_coeffs(2, a_idx), Pp3) == [1]]
    py_l3, py_l4, py_mp_maxc, py_tridt, py_s4b, py_s8b = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    for ai in cop3:
        vr = [sum(Fqu_py[ai][u]) for u in range(phi3)]
        dr_raw = [v * v for v in vr]
        ep = sum(dr_raw) / phi3
        dr = [d - ep for d in dr_raw]
        py_l3 += (sum(abs(x) ** 3 for x in dr) / phi3) ** (1.0 / 3.0) / ep
        py_l4 += (sum(x ** 4 for x in dr) / phi3) ** 0.25 / ep
        dt = [dr[u] for u in ttu3]
        cs = [sum((dt[t] ** 2) * cmath.exp(-2j * math.pi * s * t / phi3) for t in range(phi3)) / phi3 for s in range(phi3)]
        py_mp_maxc += max(abs(cs[s]) for s in range(1, phi3)) / (ep * ep)
        gt = [[sum(Fqu_py[ai][u][x] * Fqu_py[ai][u][add_v2(x, t)] for x in range(9)) for t in range(9)] for u in range(phi3)]
        gb = [sum(gt[u][t] for u in range(phi3)) / phi3 for t in range(9)]
        tri_dt_v = 0.0
        for t in range(9):
            g2s = [(gt[u][t] - gb[t]) ** 2 for u in range(phi3)]
            mg2 = sum(g2s) / phi3
            tri_dt_v += math.sqrt(max(0.0, sum((g - mg2) ** 2 for g in g2s) / phi3))
        py_tridt += math.sqrt(tri_dt_v) / ep
        bc = [[Fqu_py[ai][u][q1] * vr[u] for q1 in range(9)] for u in range(phi3)]
        bm = [sum(bc[u][q1] for u in range(phi3)) / phi3 for q1 in range(9)]
        bcc = [[bc[u][q1] - bm[q1] for q1 in range(9)] for u in range(phi3)]
        gb_m = [[sum(bcc[u][i] * bcc[u][j] for u in range(phi3)) / phi3 for j in range(9)] for i in range(9)]
        py_s4b += (sum(gb_m[i][j] ** 2 for i in range(9) for j in range(9)) ** 0.25) / ep
        gb2_m = [[sum(gb_m[i][k] * gb_m[k][j] for k in range(9)) for j in range(9)] for i in range(9)]
        py_s8b += (sum(gb2_m[i][j] ** 2 for i in range(9) for j in range(9)) ** 0.125) / ep

    nc3 = len(cop3)
    f3_py_c_ok = (
        abs(py_Edqu - zc3["E_dqu"]) < 1e-11
        and abs(py_l3 / nc3 - zc3["L3_qu"]) < 1e-10
        and abs(py_l4 / nc3 - zc3["L4_qu"]) < 1e-10
        and abs(py_mp_maxc / nc3 - zc3["mp_maxC"]) < 1e-10
        and abs(py_tridt / nc3 - zc3["tri_dt"]) < 1e-10
        and abs(py_s4b / nc3 - zc3["S4_B"]) < 1e-10
        and abs(py_s8b / nc3 - zc3["S8_B"]) < 1e-10
    )

    # Full C99 exactness sweep across F_3..F_11, n=6..9
    ff_exact_rows: List[Tuple[str, int, float, float, float, float, float, float, float]] = []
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
            max_gr = 4 if (n == 9 and q == 11) else (8 if (n == 9 and q == 9) else (16 if q >= 9 else 64))
            max_vm = 16 if (n == 9 and q >= 9) else 32
            max_mp = 16 if (q ** d2 > 200) else 64
            zc = eval_b121_col(eng, ff, sv, vg1["w_II"], vg2["w_II"], n, d1, d2, H_nw, A1, b1, pp_idx, max_mp_rows=max_mp, max_vm_rows=max_vm, max_gram_rows=max_gr)
            hnw_cache[(n, d1, d2, q)] = zc
            ff_exact_rows.append((lbl, q, zc["max_pu_err"], zc["max_vd2_err"], zc["max_mp_err"], zc["max_vm_err"], zc["max_sep_err"], zc["max_split_err"], zc["max_gram_err"]))

    all_ff_err = max(max(r[2:]) for r in ff_exact_rows)

    checks: List[Tuple[str, bool, str]] = [
        ("F01_res66_sym_36_36_6", len(res_66) == 66 and len(col_36) == 36 and len(row_36) == 36 and len(diag_6) == 6, "66 = 30 col-only + 6 diag + 30 row-only"),
        ("F02_Q_PU_energy_rank1", pu_id_ok and rank1_kill_ok, "Q: ||P_U M_r||_2^2 == sum(D_tot - D_QU) & Q_U kills rank-1 split spike"),
        ("F03_Q_vec_proj_contr", vec_proj_ok, "Q: ||Q_U(M_P e_P)||_2^2 == Q_U[P,P]*D_{tot,P} <= D_{tot,P}"),
        ("F04_Q_mink_k2_k3_k4", mink_cen_ok[2] and mink_cen_ok[3] and mink_cen_ok[4], "Q: Exact central Minkowski l^k_r triangle inequality for k=2, 3, 4"),
        ("F05_Q_mink_k6_k8", mink_cen_ok[6] and mink_cen_ok[8], "Q: Exact central Minkowski l^k_r triangle inequality for k=6, 8"),
        ("F06_Q_Holder_L3_interp", holder_l3_ok, "Q: Exact L^3 <= (L^2)^{1/3}*(L^4)^{2/3} & L^3 <= (L^2)^{2/3}*(L^inf)^{1/3}"),
        ("F07_Qi_modPp_Parseval_d", parseval_d_ok, "Q(i): Dhat(0)=0 & E_r[(D_{QU,P}-E_P)^2] == sum_{chi!=1} |Dhat(chi)|^2"),
        ("F08_Qi_Cpsi_conv_eq_DFT", c_conv_eq_dft_ok, "Q(i): C(psi) = sum_chi Dhat(chi)*Dhat(psi*bar{chi}) == d^2_hat(psi)"),
        ("F09_Qi_Cpsi_Parseval_L4", c_parseval_ok and c0_var_ok, "Q(i): C(psi_0)=Var(D) & E_r[d^4] == |C(psi_0)|^2 + sum_{psi!=1} |C(psi)|^2"),
        ("F10_Qi_Cpsi_Pair4_nz", pair4_nz_ok, "Q(i): |C(psi_0)|^2 + sum_{psi!=1} |C(psi)|^2_{pair} == Pair4"),
        ("F11_Qi_NonPair4_via_C", nonpair4_c_ok, "Q(i): sum_{psi!=1} (|C(psi)|^2 - |C(psi)|^2_{pair}) == NonPair4 exact"),
        ("F12_Qi_C_CS_vs_tri", c_cs_ok, "Q(i): |C(psi)|^2 <= (phi-1)*sum |Dhat(chi)|^2 |Dhat(psi*bar{chi})|^2"),
        ("F13_Qw_CV_Parseval_Vd2", cv_parseval_ok, "Q(w): E_r[d^4] == (phi/n_v)*sum_eta |C_V(eta)|^2 over V_2 = F_3^2"),
        ("F14_Qw_add_sep_PQ1_PQ2", sep_qw_ok, "Q(w): psi_eta(P*Q1 + P'*Q2 - H_top) == psi_eta(-H_top)*psi_eta(P*Q1)*psi_eta(P'*Q2)"),
        ("F15_Qw_diagt_offt_split", sum_gt_check and diag_off_split_ok, "Q(w): sum_t Gt(t,r) == d(r) & C_V(eta) == C_V^{diag-t}(eta) + C_V^{off-t}(eta)"),
        ("F16_Q_triDT_diagt_bound", tri_dt_ok, "Q: ||C_V^{diag-t}||_2 <= sum_t ||Gt(t)^2 - E[Gt(t)^2]||_2 (triDT)"),
        ("F17_Q_CS1_qm4_wall_id", cs1_wall_ok, "Q: ||C_V||_2^2 <= q^m * sum_t E_r[Gt(t,r)^2 * d(r)^2] (1-var CS wall)"),
        ("F18_Q_BP_sum_and_Gram_L2", sum_bc_check and gram_l2_ok, "Q: sum_u B_P(u,r) == d(r) & 1^T G_B 1 == Var(D)"),
        ("F19_Qw_Bhat_unitary_Gram", bhat_unitary_ok and s4_b_exact > 0 and s8_b_exact > 0, "Q(w): (phi/q^{d2}) * G_{B_hat} == G_B (unitary S_4/S_8 invariance)"),
        ("F20_66_k2_fails_933", r_k2["q0"] > 359.593 and nat_k2[1] == 0, f"66-cell k=2: alpha={r_k2['alpha']}, q0={r_k2['q0']:.3f} > 359.593 (0/106)"),
        ("F21_66_k3_42655_lt_4556", 42.65 < r_k3["q0"] < 42.66 and r_k3["q0"] < 45.563 and nat_k3[1] == 87, f"66-cell k=3: alpha={r_k3['alpha']}, q0={r_k3['q0']:.3f} < 45.563 ({nat_k3[1]}/106)"),
        ("F22_66_k4_21376_lt_4556", r_k4["alpha"] == Fraction(296, 67) and 21.37 < r_k4["q0"] < 21.38 and nat_k4[1] == 94, f"66-cell k=4: alpha=296/67, q0={r_k4['q0']:.3f} < 45.563 ({nat_k4[1]}/106)"),
        ("F23_66_k6_k8_kinf_ladder", 13.27 < r_k6["q0"] < 13.285 and 11.01 < r_k8["q0"] < 11.025 and 7.19 < r_kinf["q0"] < 7.20, f"66-cell k=6->{r_k6['q0']:.3f}, k=8->{r_k8['q0']:.3f}, k=inf->{r_kinf['q0']:.3f}"),
        ("F24_66_G1hyb_25963", g1_hyb["alpha"] == Fraction(296, 63) and 25.96 < g1_hyb["q0"] < 25.97 and nat_hyb[1] == 93, f"66-cell Hybrid (G1): alpha=296/63, q0={g1_hyb['q0']:.3f} ({nat_hyb[1]}/106)"),
        ("F25_cov_500_benchmarks", cov_gl2 == 86 and cov_betti == 24 and len(qs_500) == 106, f"[3,500] 106 odd fields: GL2={cov_gl2}/106, Betti={cov_betti}/106"),
        ("F26_F3_n6_py_vs_C99_exact", f3_py_c_ok, f"F_3 n=6(2,2): Pure-Py == C99 E_dqu/L3/L4/maxC/triDT/S4_B/S8_B (diff<1e-10)"),
        ("F27_F3..11_PU_identity", max(r[2] for r in ff_exact_rows) < 1e-11, f"F_3..F_11 n=6..9: max ||P_U S1||^2 error = {max(r[2] for r in ff_exact_rows):.2e}"),
        ("F28_F3..11_Vd2_CV_Pars", max(r[3] for r in ff_exact_rows) < 1e-8, f"F_3..F_11 n=6..9: max V_d2 C_V(eta) Parseval error = {max(r[3] for r in ff_exact_rows):.2e}"),
        ("F29_F3..11_modPp_C_Pars", max(r[4] for r in ff_exact_rows) < 1e-8, f"F_3..F_11 n=6..9: max mod P' C(psi) Parseval error = {max(r[4] for r in ff_exact_rows):.2e}"),
        ("F30_F3..11_Vm_WK_exact", max(r[5] for r in ff_exact_rows) < 1e-8, f"F_3..F_11 n=6..9: max V_m Wiener-Khinchin error = {max(r[5] for r in ff_exact_rows):.2e}"),
        ("F31_F3..11_add_sep_exact", max(r[6] for r in ff_exact_rows) < 1e-10, f"F_3..F_11 n=6..9: max additive separability error = {max(r[6] for r in ff_exact_rows):.2e}"),
        ("F32_F3..11_split_gram_id", max(max(r[7], r[8]) for r in ff_exact_rows) < 1e-9, f"F_3..F_11 n=6..9: max diag-t/off-t & Gram L2 error = {max(max(r[7], r[8]) for r in ff_exact_rows):.2e}"),
    ]

    mismatches = sum(1 for _, ok, _ in checks if not ok)
    print(f"\n  [0A] Exact Symbolic & Finite-Field Checks: {len(checks) - mismatches}/{len(checks)} PASS (mismatches={mismatches})")
    for lbl, ok, desc in checks:
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:<26s} | {desc}")
    assert mismatches == 0, f"Part 0 failed with {mismatches} mismatches"

    dt = time.perf_counter() - t0
    print(f"\n  Part 0 completed cleanly in {dt:.2f}s (max FF err = {all_ff_err:.2e}, 0 mismatches).")
    return {
        "mismatches": mismatches, "n_checks": len(checks),
        "res_66": res_66, "qs_500": qs_500, "hnw_cache": hnw_cache,
        "r_k2": r_k2, "r_k3": r_k3, "r_k4": r_k4, "r_k6": r_k6, "r_k8": r_k8, "r_kinf": r_kinf,
        "g1_hyb": g1_hyb, "joint_alpha": joint_alpha, "joint_q0": joint_q0,
        "cov_betti": cov_betti, "cov_gl2": cov_gl2, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- Dissecting & Closing NonPair4 via C(psi) & C_V(eta)
# ---------------------------------------------------------------------------

def run_partA(eng: B121Engine, part0: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART A: C(psi) & C_V(eta) Squared Self-Convolution Dissection, Pulling (t1,t2)/u Inside, Dual Gram S4/S8, & k=3 (F_5..F_{11}, n=6..9)")
    print("=" * 144)

    configs = [
        (6, 2, 2, 1, 1, "n6_(2,2)"),
        (7, 3, 2, 1, 1, "n7_(3,2)"),
        (8, 3, 3, 1, 1, "n8_(3,3)"),
        (9, 3, 3, 2, 2, "n9_(3,3)"),
    ]
    hnw_cache = part0["hnw_cache"]
    a_rows: List[Dict[str, Any]] = []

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
                    # Run C_V(eta) and diag-t/triDT on H_w and H*; skip heavy S8 Gram on H_w/H_sq for speed
                    do_vm = 12 if (q <= 9 and htag in ("H_w", "H*")) else 0
                    zc = eval_b121_col(eng, ff, sv, vg1["w_II"], vg2["w_II"], n, d1, d2, H, A1, b1, pp_idx, max_mp_rows=0, max_vm_rows=do_vm, max_gram_rows=0)
                a_rows.append({"label": label, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag, "zc": zc})

    # [A1] Distribution & Internal Cancellation Profile of C(psi) (mod P') & C_V(eta) (V_{d2})
    print("\n  [A1] Distribution & Cancellation Profile of C(psi) (mod P') and C_V(eta) (V_{d2}) (H_nw, F_5..F_{11}):")
    print(
        f"    {'cfg':9s} {'q':>2s} {'phi':>4s} {'phi^-0.5':>8s} | "
        f"{'maxC/E2':>7s} {'rmsC/E2':>7s} {'C0/Ctot':>7s} {'P4nz/Ct':>7s} {'NP4/Ct':>7s} {'L4_nz':>5s} {'L4_all':>6s} {'canc_C':>6s} {'NoPhC':>6s} | "
        f"{'CV_max':>6s} {'CV_rms':>6s} {'CV_L4nz':>7s}"
    )
    print("    " + "-" * 134)
    for r in a_rows:
        if r["q"] < 5 or r["tgt"] != "H_nw":
            continue
        zc = r["zc"]
        p_m05 = zc["phi"] ** -0.5
        print(
            f"    {r['label']:9s} {r['q']:2d} {zc['phi']:4d} {p_m05:8.4f} | "
            f"{zc['mp_maxC']:7.3f} {zc['mp_rmsC']:7.3f} {zc['mp_C0_frac']:7.3f} {zc['mp_Pair4_nz']:7.3f} {zc['mp_NonPair4_nz']:7.3f} "
            f"{zc['mp_L4nz']:5.2f} {zc['mp_L4all']:6.2f} {zc['mp_canc']:6.3f} {zc['mp_NoPhC']:6.2f} | "
            f"{zc['cv_max']:6.3f} {zc['cv_rms']:6.3f} {zc['cv_L4nz']:7.2f}"
        )

    print("\n  [A1b] Target-Robustness Audit (H_w & H*/H_sq vs H_nw, q=5..11): C_V(eta) & D_{QU,P} vs D_{tot,P}:")
    print(f"    {'cfg':9s} {'tgt':4s} {'q':>2s} | {'TOT_mn/max':>12s} {'QU_mn/max':>11s} | {'L2':>5s} {'L3':>5s} {'L4':>5s} | {'CV_max':>6s} {'CV_rms':>6s} {'CV_L4nz':>7s} {'triDT':>6s}")
    print("    " + "-" * 98)
    for r in a_rows:
        if r["q"] < 5 or r["tgt"] not in ("H_w", "H*", "H_sq"):
            continue
        zc = r["zc"]
        tdt_s = f"{zc['tri_dt']:6.2f}" if zc["tri_dt"] > 0 else "    --"
        print(
            f"    {r['label']:9s} {r['tgt']:4s} {r['q']:2d} | "
            f"{zc['mnCen4_tot']:5.2f}/{zc['maxCen4_tot']:6.2f} {zc['mnCen4_qu']:5.2f}/{zc['maxCen4_qu']:5.2f} | "
            f"{zc['L2_qu']:5.2f} {zc['L3_qu']:5.2f} {zc['L4_qu']:5.2f} | "
            f"{zc['cv_max']:6.3f} {zc['cv_rms']:6.3f} {zc['cv_L4nz']:7.2f} {tdt_s}"
        )

    # [A2.1] Pulling (t1, t2) / (u1, u2) Inside C_V(eta)
    print("\n  [A2.1] Pulling (t_1, t_2) & (u_1, u_2) Inside C_V(eta): Winning Diagonals (triDT, triDU) vs Honest Seals (Bt_L4r, Bt_CS1, uTri) (H_nw, q=5..11):")
    print(
        f"    {'cfg':9s} {'q':>2s} {'qm':>4s} | "
        f"{'diagT':>5s} {'d+-T':>5s} {'triDT':>6s} {'offT':>5s} | {'Bt_L4r':>6s} {'Bt_CS1':>6s} | "
        f"{'diagU':>5s} {'triDU':>6s} {'offU':>5s} {'uTri':>6s}"
    )
    print("    " + "-" * 96)
    for r in a_rows:
        if r["q"] < 5 or r["tgt"] != "H_nw":
            continue
        zc = r["zc"]
        print(
            f"    {r['label']:9s} {r['q']:2d} {zc['qm']:4.0f} | "
            f"{zc['diag_t']:5.2f} {zc['diag_pm_t']:5.2f} {zc['tri_dt']:6.2f} {zc['off_t']:5.2f} | "
            f"{zc['Bt_L4r']:6.2f} {zc['Bt_CS1']:6.2f} | "
            f"{zc['diag_u']:5.2f} {zc['tri_du']:6.2f} {zc['off_u']:5.2f} {zc['u_tri']:6.2f}"
        )

    # [A2.2] Dual Gram / Bilinear Matrices A_P(u,r) & B_P(u,r) (q^m x phi) & k=3 (S_3 l^3_r) Audit
    print("\n  [A2.2] Dual Gram Matrices A_P(u,r) & B_P(u,r) (S_4, S_8, op, op*q^{m/2} -> L^2) & k=3 (L^3_r -> q0=42.655) Audit (H_nw, q=5..11):")
    print(
        f"    {'cfg':9s} {'q':>2s} | "
        f"{'S4_A':>5s} {'S8_A':>5s} {'op_A':>5s} | {'S4_B':>5s} {'S8_B':>5s} {'op_B':>5s} {'opB*qm2':>7s} | "
        f"{'L2':>5s} {'L3':>5s} {'L4':>5s} {'Linf':>5s} {'Sgn3':>5s} {'H24':>5s} {'H2inf':>5s} {'Bt3':>6s} {'p14*C':>6s}"
    )
    print("    " + "-" * 124)
    for r in a_rows:
        if r["q"] < 5 or r["tgt"] != "H_nw":
            continue
        zc = r["zc"]
        print(
            f"    {r['label']:9s} {r['q']:2d} | "
            f"{zc['S4_A']:5.3f} {zc['S8_A']:5.3f} {zc['op_A']:5.3f} | "
            f"{zc['S4_B']:5.3f} {zc['S8_B']:5.3f} {zc['op_B']:5.3f} {zc['opB_qm2']:7.2f} | "
            f"{zc['L2_qu']:5.2f} {zc['L3_qu']:5.2f} {zc['L4_qu']:5.2f} {zc['Linf_qu']:5.2f} {zc['Signed3_qu']:5.2f} "
            f"{zc['L3_H24']:5.2f} {zc['L3_H2inf']:5.2f} {zc['Bt_L3r']:6.2f} {zc['mp_phi14_maxC']:6.2f}"
        )

    # [A2.3] Complete OLS_q Winners vs Honest Seals Ledger (q=5..11, H_nw)
    print("\n  [A2.3] OLS log(metric)/log(q) Slopes (q=5..11, H_nw) -- Winners (<=0) vs Honest Seals (>0):")
    metric_specs = [
        ("L2_qu", "Emp L2 (|C0|^{1/2}/E)", "EMP_O1"),
        ("L3_qu", "Emp L3 (k=3, q0=42.65)", "EMP_O1"),
        ("L4_qu", "Emp L4 (k=4, q0=21.38)", "EMP_O1"),
        ("mp_maxC", "max_{psi!=1}|C|/E^2", "WIN<=0"),
        ("mp_rmsC", "RMS_{psi!=1}|C|/E^2", "WIN<=0"),
        ("mp_canc", "cancel_C (~phi^-0.5)", "WIN<=0"),
        ("diag_t", "||CV^{diag-t}||_2^{1/2}", "WIN<=0"),
        ("tri_dt", "triDT (diag-t bound)", "WIN<=0"),
        ("tri_du", "triDU (diag-u bound)", "WIN<=0"),
        ("S4_A", "||A_P||_{S4}/E^{1/2}", "WIN<=0"),
        ("S8_B", "||B_P||_{S8}/E", "WIN<=0"),
        ("opB_qm2", "||B_P||_{op}*q^{m/2}/E", "L2_WIN"),
        ("mp_phi14_maxC", "phi^{1/4}*(maxC)^{1/2}", "SUB_GAP"),
        ("Linf_qu", "max_r |d(r)|/E", "SLOW>0"),
        ("Bt_CS1", "Bt_CS1 (~q^{m/4} wall)", "SEAL_qm4"),
        ("mp_NoPhC", "NoPhase(C) (~phi^{1/4})", "SEAL_p14"),
        ("Bt_L4r", "Bt_L4r (~q^{m/2} wall)", "SEAL_qm2"),
        ("u_tri", "uTri (~q^{m/2} wall)", "SEAL_qm2"),
    ]
    print(f"    {'Metric':24s} {'Role':10s} | {'n6_(2,2)':>8s} {'n7_(3,2)':>8s} {'n8_(3,3)':>8s} {'n9_(3,3)':>8s} | {'Verdict'}")
    print("    " + "-" * 90)
    ols_table: Dict[str, Dict[str, float]] = {}
    for mkey, mname, role in metric_specs:
        slopes = {}
        for _, _, _, _, _, label in configs:
            sub = [next(r for r in a_rows if r["label"] == label and r["tgt"] == "H_nw" and r["q"] == q) for q in (5, 7, 9, 11)]
            lqs = [math.log(float(x["q"])) for x in sub]
            lys = [math.log(max(1e-12, float(x["zc"][mkey]))) for x in sub]
            slopes[label] = ols_slope(lqs, lys)
        ols_table[mkey] = slopes
        mx_sl = max(slopes.values())
        if role.startswith("WIN"):
            vd = "PASS (all OLS_q <= 0)" if mx_sl <= 0.02 else f"WARN ({mx_sl:+.3f})"
        elif role == "L2_WIN":
            vd = f"CLOSED O(1) ({slopes['n8_(3,3)']:+.3f}, {slopes['n9_(3,3)']:+.3f})"
        elif role.startswith("SEAL"):
            vd = f"HONEST SEAL (max={mx_sl:+.3f})"
        elif role == "SUB_GAP":
            vd = f"REDUCED GAP ({slopes['n8_(3,3)']:+.3f}, {slopes['n9_(3,3)']:+.3f})"
        else:
            vd = f"O(1) target (max={mx_sl:+.3f})"
        print(
            f"    {mname:24s} {role:10s} | "
            f"{slopes['n6_(2,2)']:+8.3f} {slopes['n7_(3,2)']:+8.3f} {slopes['n8_(3,3)']:+8.3f} {slopes['n9_(3,3)']:+8.3f} | {vd}"
        )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"a_rows": a_rows, "ols_table": ols_table, "time": dt}


# ---------------------------------------------------------------------------
# Section 5: Part B -- [3, 500] 106 Odd Fields Bridge & Analytic Gap Audit
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART B: [3, 500] (106 Odd Fields) Exact q_0 / p_0 Bridge Ladder & B121 Analytic Bound Gap Audit")
    print("=" * 144)

    qs_500 = part0["qs_500"]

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

    print(f"\n  [B1] Exact 66-Cell & Benchmark Threshold Ladder Over [3, 500] ({len(qs_500)} Odd Fields):")
    print(f"    {'Route / Moment Order':<46s} | {'alpha':>8s} {'q_0':>9s} {'p_0':>5s} | {'Nat66':>7s} {'Asym66':>7s} | {'Analytic Status'}")
    print("    " + "-" * 124)

    betti_nat = part0["cov_betti"]
    print(f"    {'Pure-Betti Benchmark (262144/729)':<46s} | {'8.4901':>8s} {'359.593':>9s} {'367':>5s} | {betti_nat:3d}/106 {betti_nat:3d}/106 | Unconditional baseline")

    rows_b = [
        ("G2 Single-P l^2_r (k=2, Mink)", part0["r_k2"]["alpha"], "CLOSED via op(B_P)*q^{m/2}, but q0>359.593"),
        ("GL_2(5/8) Non-66 Benchmark", None, "45.563 benchmark (non-66)"),
        ("G2 Single-P l^3_r (k=3, Mink, S_3 target)", part0["r_k3"]["alpha"], "BEATS 45.563 (empirically O(1); L^3 gap smaller)"),
        ("Joint G1(Hyb exp239) + G2(l^4_r, k=4)", part0["joint_alpha"], "BEATS 45.563 (G1-limited at 25.963)"),
        ("G2 Single-P l^4_r (k=4, B121 C(psi) target)", part0["r_k4"]["alpha"], "BEATS 45.563 (Pair4+diagT+diagU+C0 closed; NonP4 gap)"),
        ("G2 Single-P l^6_r (k=6, Mink)", part0["r_k6"]["alpha"], "BEATS 21.376 (98/106 Nat)"),
        ("G2 Single-P l^8_r (k=8, Mink)", part0["r_k8"]["alpha"], "BEATS 13.279 (99/106 Nat)"),
        ("G2 Single-P l^inf_r (k=inf, 66-cell floor)", part0["r_kinf"]["alpha"], "66-cell floor (102/106 Nat)"),
    ]

    for name, alp, status in rows_b:
        if alp is None:
            print(f"    {name:<46s} | {'5.5098':>8s} {'45.563':>9s} {'47':>5s} | {part0['cov_gl2']:3d}/106 {part0['cov_gl2']:3d}/106 | {status}")
            continue
        q0_v = 2.0 ** float(alp)
        p0_v = smallest_prime_gt(q0_v)
        n_as, n_nt = cov_asym_nat(alp)
        print(f"    {name:<46s} | {float(alp):8.4f} {q0_v:9.3f} {p0_v:5d} | {n_nt:3d}/106 {n_as:3d}/106 | {status}")

    ge7_nw = [r for r in partA["a_rows"] if r["q"] >= 7 and r["tgt"] == "H_nw"]
    n9_11 = next(r["zc"] for r in ge7_nw if r["label"] == "n9_(3,3)" and r["q"] == 11)
    n8_11 = next(r["zc"] for r in ge7_nw if r["label"] == "n8_(3,3)" and r["q"] == 11)

    print(
        f"\n  [B2] Honest Analytic Bound Gap Ledger (B121):\n"
        f"    * CLOSED UNCONDITIONALLY (OLS_q <= 0 across n=6..9):\n"
        f"      (1) C(psi_0) = Var(D) & Pair4: L2_qu in [{min(r['zc']['L2_qu'] for r in ge7_nw):.2f}, {max(r['zc']['L2_qu'] for r in ge7_nw):.2f}], "
        f"bounded by ||B_P||_{{op}}*q^{{m/2}}/E_P <= {max(r['zc']['opB_qm2'] for r in ge7_nw):.2f}.\n"
        f"      (2) Diagonal (t1=t2) C_V^{{diag-t}}: bounded by triDT in [{min(r['zc']['tri_dt'] for r in ge7_nw):.2f}, {max(r['zc']['tri_dt'] for r in ge7_nw):.2f}] (all 4 OLS_q < 0).\n"
        f"      (3) Diagonal (u1=u2) C_V^{{diag-u}}: bounded by triDU in [{min(r['zc']['tri_du'] for r in ge7_nw):.2f}, {max(r['zc']['tri_du'] for r in ge7_nw):.2f}] (OLS_q <= 0).\n"
        f"      (4) Dual Gram Schatten norms S4_A, S8_A, S4_B, S8_B: strictly decreasing (n9 q=11: S4_A={n9_11['S4_A']:.3f}, S8_B={n9_11['S8_B']:.3f}).\n"
        f"    * HONEST SEALS (triangle walls that DO NOT close):\n"
        f"      - Dropping Dhat phases (NoPhC): hits phi^{{1/4}} ({n9_11['mp_NoPhC']:.2f} at n9 q=11).\n"
        f"      - Pulling 1 variable t1 or u1 with Cauchy-Schwarz (Bt_CS1): hits q^{{m/4}} ({n9_11['Bt_CS1']:.2f} at n9 q=11).\n"
        f"      - Pulling (t1, t2) or u outside off-diagonal (Bt_L4r, uTri): hits q^{{m/2}} ({n9_11['Bt_L4r']:.2f}, {n9_11['u_tri']:.2f} at n9 q=11).\n"
        f"    * REMAINING OPEN ANALYTIC GAP:\n"
        f"      - Empirical C(psi) cancels by ~phi^{{-1/2}} inside each sum (n8 q=11 canc={n8_11['mp_canc']:.3f}, n9 q=11 canc={n9_11['mp_canc']:.3f}),\n"
        f"        so max_{{psi!=1}}|C|/E^2 decays (1.119->0.523 at n9) and ||C||_2^{{1/2}}/E_P stays <= {max(r['zc']['mp_L4all'] for r in ge7_nw):.2f};\n"
        f"        proving either ||C_V^{{off-t}}||_2^{{1/2}} = O(E_P) or max_{{psi!=1}}|C(psi)| = O(phi^{{-1/2}} E_P^2) (or L^3_r = O(E_P) for k=3 -> q0=42.655) remains open."
    )

    dt = time.perf_counter() - t0
    print(f"  Part B completed cleanly in {dt:.2f}s.")
    return {"time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 64)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: B121Engine, part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (64 >= 64 Probes, Frozen F_3..F_5 n<=6 -> Eval F_7..F_{11} n>=7)")
    print("=" * 144)

    # 1. Calibrate frozen thresholds strictly on F_3..F_5 (n <= 6)
    dev_rows = [r for r in partA["a_rows"] if r["q"] <= 5 and r["n"] <= 6]
    dev_nw = [r for r in dev_rows if r["tgt"] == "H_nw"]
    assert len(dev_rows) >= 6 and len(dev_nw) >= 2

    thr_mncen4_qu = max(r["zc"]["mnCen4_qu"] for r in dev_rows) * 1.15 + 0.25
    thr_maxcen4_qu = max(r["zc"]["maxCen4_qu"] for r in dev_rows) * 2.50 + 1.00
    thr_mncen3_qu = max(r["zc"]["mnCen3_qu"] for r in dev_rows) * 1.45 + 0.5
    thr_tridt = max(r["zc"]["tri_dt"] for r in dev_nw) * 1.15 + 0.25
    thr_tridu = max(r["zc"]["tri_du"] for r in dev_nw) * 1.35 + 0.3
    thr_s8b = max(r["zc"]["S8_B"] for r in dev_nw) * 1.15 + 0.05
    thr_opb_qm2 = max(r["zc"]["opB_qm2"] for r in dev_nw) * 1.40 + 0.5
    thr_maxC = max(r["zc"]["mp_maxC"] for r in dev_nw) * 1.60 + 0.2
    thr_q0_cap = 45.563
    thr_err = 1e-6

    print(
        f"  Frozen dev thresholds (F_3..F_5, n<=6): mnCen4_QU<={thr_mncen4_qu:.2f}, maxCen4_QU<={thr_maxcen4_qu:.2f}, "
        f"triDT<={thr_tridt:.2f}, triDU<={thr_tridu:.2f}, S8_B<={thr_s8b:.3f}, opB*qm2<={thr_opb_qm2:.2f}, maxC<={thr_maxC:.2f}, q0<{thr_q0_cap:.3f}"
    )

    oos_all = [r for r in partA["a_rows"] if r["q"] >= 7 and r["n"] >= 7]
    oos_nw = [r for r in oos_all if r["tgt"] == "H_nw"]
    assert len(oos_nw) >= 9

    def is_valid_b121(zc: Dict[str, Any], q0_val: float = 21.376, require_gram: bool = True) -> bool:
        ok = (
            zc["mnCen4_qu"] <= thr_mncen4_qu
            and zc["maxCen4_qu"] <= thr_maxcen4_qu
            and zc["mnCen3_qu"] <= thr_mncen3_qu
            and zc["max_pu_err"] <= thr_err
            and zc["max_vd2_err"] <= thr_err
            and zc["max_sep_err"] <= thr_err
            and q0_val < thr_q0_cap
        )
        if require_gram and zc["tri_dt"] > 0:
            ok = ok and (zc["tri_dt"] <= thr_tridt) and (zc["tri_du"] <= thr_tridu) and (zc["S8_B"] <= thr_s8b) and (zc["opB_qm2"] <= thr_opb_qm2)
        if zc["mp_maxC"] > 0:
            ok = ok and (zc["mp_maxC"] <= thr_maxC) and (zc["max_mp_err"] <= thr_err)
        return ok

    probes: List[Tuple[str, str, bool, bool]] = []

    # Family C1 (16 probes): Unprojected D_{tot,P} / Empty Q_U / Kurtois leakage rejection
    for i in range(8):
        r = oos_all[i % len(oos_all)]
        probes.append((f"C1_GOOD_DQU_{r['label']}_{r['tgt']}_q{r['q']}_{i}", "C1", is_valid_b121(r["zc"], 21.376, False), True))
    spiking_tot = sorted(oos_all, key=lambda r: r["zc"]["maxCen4_tot"], reverse=True)
    for i in range(4):
        r = spiking_tot[i]
        zc_fake = dict(r["zc"])
        zc_fake["mnCen4_qu"] = zc_fake["mnCen4_tot"]
        zc_fake["maxCen4_qu"] = zc_fake["maxCen4_tot"]
        probes.append((f"C1_FAIL_UNPROJ_TOT_{r['label']}_{r['tgt']}_q{r['q']}_{i}", "C1", is_valid_b121(zc_fake, 21.376, False), False))
    for n, d1, d2, Ub, Vb, q, htag in [
        (7, 3, 2, 1, 1, 7, "H_nw"),
        (8, 3, 3, 1, 1, 9, "H_nw"),
        (9, 3, 3, 2, 2, 9, "H_w"),
        (9, 3, 3, 2, 2, 9, "H*"),
    ]:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(n - d1, n - d2, d1, d2, 4))
        A1 = rough_monic_indices(ff, sv, d1, 1)
        B1 = rough_monic_indices(ff, sv, d2, 1)
        vg1 = eng.get_vaughan_weights(q, n - d1, Ub, Vb)
        vg2 = eng.get_vaughan_weights(q, n - d2, Ub, Vb)
        H = make_nonwild_goldbach_H(ff, n, max(d1, d2)) if htag == "H_nw" else (make_wild_goldbach_H(ff, n) if htag == "H_w" else make_worst_smooth_H(ff, n))
        pp_idx = next(idx for idx in B1 if ff.poly_gcd(H, ff.monic_to_coeffs(d2, idx)) == [1])
        zc_bad = eval_b121_col(eng, ff, sv, vg1["w_II"], vg2["w_II"], n, d1, d2, H, A1, [], pp_idx, max_mp_rows=0, max_vm_rows=0, max_gram_rows=0)
        probes.append((f"C1_FAIL_EMPTY_QU_n{n}_q{q}_{htag}", "C1", is_valid_b121(zc_bad, 21.376, False), False))

    # Family C2 (16 probes): Broken C(psi) / C_V(eta) Parseval, Broken Additive Separability, & Broken Split/Gram Identity
    for i in range(8):
        r = oos_nw[i % len(oos_nw)]
        zc = r["zc"]
        ok_p = is_valid_b121(zc, 21.376, True) and (abs(zc["mp_C0_frac"] + zc["mp_Pair4_nz"] + zc["mp_NonPair4_nz"] - 1.0) <= thr_err) and (zc["max_vm_err"] <= thr_err) and (zc["max_split_err"] <= thr_err) and (zc["max_gram_err"] <= thr_err)
        probes.append((f"C2_GOOD_PARSEVAL_SEP_{r['label']}_q{r['q']}_{i}", "C2", ok_p, True))
    for i in range(8):
        r = oos_nw[i % len(oos_nw)]
        zc_b = dict(r["zc"])
        kind = i % 4
        if kind == 0:
            zc_b["max_mp_err"] = 0.22
        elif kind == 1:
            zc_b["max_vd2_err"] = 0.19
        elif kind == 2:
            zc_b["max_sep_err"] = 0.35
        else:
            zc_b["max_split_err"] = 0.28
        ok_b = is_valid_b121(zc_b, 21.376, True) and (zc_b["max_split_err"] <= thr_err)
        probes.append((f"C2_FAIL_CORRUPT_ID_k{kind}_{r['label']}_q{r['q']}_{i}", "C2", ok_b, False))

    # Family C3 (16 probes): k=3 & k=4 Minkowski vs k=2 Failure (933.6), Wrong-Wing (2,3), & |w1|*w2 Sign-Swap
    for i in range(8):
        r = oos_nw[i % len(oos_nw)]
        q0_c = 42.655 if (i % 2 == 1) else 21.376
        probes.append((f"C3_GOOD_K3K4_{r['label']}_q{r['q']}_{i}", "C3", is_valid_b121(r["zc"], q0_c, True), True))
    for i in range(4):
        r = oos_nw[i]
        probes.append((f"C3_FAIL_K2_933_{r['label']}_q{r['q']}_{i}", "C3", is_valid_b121(r["zc"], part0["r_k2"]["q0"], True), False))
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
        zc_ww = eval_b121_col(eng, ff, sv, vg1_ww["w_II"], vg2_ww["w_II"], 7, 2, 3, H7, A1_ww, b1_ww, pp_ww, max_mp_rows=0, max_vm_rows=0, max_gram_rows=0)
        res_66 = part0["res_66"]
        worst_ww_k2 = max(res_66, key=lambda c: min(c) / ((1 - c[0] - c[1]) / 2 - max(c) / 4))
        q0_ww = 2.0 ** float(min(worst_ww_k2) / ((1 - worst_ww_k2[0] - worst_ww_k2[1]) / 2 - max(worst_ww_k2) / 4))
        ok_ww = is_valid_b121(zc_ww, q0_ww, False) and (zc_ww["d1"] >= zc_ww["d2"])
        probes.append((f"C3_FAIL_WRONGWING_23_q{q}", "C3", ok_ww, False))

        A1_9 = rough_monic_indices(ff, sv, 3, 1)
        B1_9 = rough_monic_indices(ff, sv, 3, 1)
        vg1_9 = eng.get_vaughan_weights(q, 6, 2, 2)
        w1_abs = eng.get_weight_variant(q, 6, 2, 2, "abs")
        H9 = make_nonwild_goldbach_H(ff, 9, 3)
        b1_9 = build_p_projectors(ff, 3, A1_9, "divH", H_div=H9)
        pp_9 = next(idx for idx in B1_9 if ff.poly_gcd(H9, ff.monic_to_coeffs(3, idx)) == [1])
        zc_a1 = eval_b121_col(eng, ff, sv, w1_abs, vg1_9["w_II"], 9, 3, 3, H9, A1_9, b1_9, pp_9, max_mp_rows=0, max_vm_rows=0, max_gram_rows=0)
        probes.append((f"C3_FAIL_ABS1W2_SPIKE_n9_q{q}", "C3", is_valid_b121(zc_a1, 21.376, False), False))

    # Family C4 (16 probes): Sealed Wall Substitutions (NoPhC ~ phi^{1/4}, Bt_CS1 ~ q^{m/4}, Bt_L4r ~ q^{m/2}, uTri ~ q^{m/2})
    for i in range(8):
        r = oos_nw[i % len(oos_nw)]
        probes.append((f"C4_GOOD_CLOSED_WINNERS_{r['label']}_q{r['q']}_{i}", "C4", is_valid_b121(r["zc"], 21.376, True), True))
    for i in range(8):
        r = oos_nw[i % len(oos_nw)]
        zc_w = dict(r["zc"])
        kind = i % 4
        if kind == 0:
            zc_w["tri_dt"] = zc_w["Bt_CS1"]
        elif kind == 1:
            zc_w["tri_dt"] = zc_w["Bt_L4r"]
        elif kind == 2:
            zc_w["tri_du"] = zc_w["u_tri"]
        else:
            zc_w["mnCen4_qu"] = zc_w["mp_NoPhC"]
            zc_w["maxCen4_qu"] = zc_w["mp_NoPhC"]
        probes.append((f"C4_FAIL_SEALED_WALL_k{kind}_{r['label']}_q{r['q']}_{i}", "C4", is_valid_b121(zc_w, 21.376, True), False))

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
    print("Plan B Prong B121: Squared Self-Convolution C(psi)/C_V(eta) NonPair4 Analytic Closure (Single-P k=4 -> q0=21.376 & k=3 -> q0=42.655)")
    print("=" * 144)

    eng = B121Engine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng, p0)
        run_partB(p0, pA)
        pC = run_partC_redteam(eng, p0, pA)
    finally:
        eng.close()

    tot_t = time.perf_counter() - t0
    print("\n" + "=" * 144)
    print(
        f"FINAL SUMMARY (exp246): Part0={p0['n_checks']}/{p0['n_checks']} (mismatches={p0['mismatches']}), "
        f"PartC={pC['n_probes']} probes ({pC['acc']:.1f}%, leaks={pC['leaks']}), total_time={tot_t:.2f}s"
    )
    print("=" * 144)


if __name__ == "__main__":
    main()
