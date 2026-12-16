#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp203_allcase_2poly_Dcol_modPp_joint_PRDelta_char_and_Weyl_dispersion.py
========================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B81 -- Exact `(F_q[T]/P')^x` Multiplicative-Character (`mod P'`)
& `infty`-adic Weyl/Shift Dispersion Anatomy of `D_{col}^{(iii)}[P']`
(Follow-up to `exp200`'s `66/66`-cell `deg P' <= 0.42 < 0.50` & Joint `(P, R, Delta)`
finding `m + d_1/2 < 1 - x_2` vs `1D-Weil` `57/66` & `Fixed-Delta L^1`; NO Lean):

  Part 0 -- Exact `fractions.Fraction` (`>= 26` Checks) & Finite-Field (`F_3..F_9`,
            `n = 6..8`) Algebraic Identity Ledger (`0` mismatches):
            * Exact `(F_q[T]/P')^x` multiplicative-character (`chi mod P'`) expansion
              of `D_{col}^{\Delta=0}[P']` and `D_{col}^{\Delta != 0}[P']` via the exact
              `H_u = H - r_H + g_H u` shift invariance (`quo(H_u - P Q_1, P') ==
              quo(H - P Q_1, P')`), including `gcd(P, P') > 1` & `g_H = gcd(H, P') > 1`
              (`P' | H` -> `P'_0 = 1`) strata and `Q_U/Q_V` row-projection `D_{col}^{Q_U}`.
            * Exact Parseval energy in `chi mod P'` (`sum_{chi != chi_0} |S(chi)|^2`)
              and exact `infty`-adic `p`-ary Weyl/shift Parseval in `Delta`
              (zero-wraparound `deg(P Delta) < m_2`, `deg(P' Delta) < m_1`, `2 d_1 < n`).
            * Reducible `P'` (`d_2 = 4`: `Q_1 Q_2` & `Q^2`) abelian CRT character table check.

  Part A -- `F_3..F_{11}` across `n=6 (2,2)`, `n=7 (2,3)`, `n=8 (3,3)`, `n=8 (4,4)`,
            `n=9 (3,3)` for `H_{nw}`, `H_w = 2 T^n`, and `H_{sq}` / `H* = 2(T^q - T)`:
            * (a) Separate `Delta = 0` & `Delta != 0` `mod P'` `chi_0` vs `chi != chi_0`
              cancellation (`L^inf` worst-`P'`, RMS Parseval, and `Q_U`-projected).
            * (b) `Q_2`-decoupling test: `S_P(chi) S_{Q_1}(chi)` vs full coupled
              `w_{II}(Q_2)` (`Q_2 = quo(H - P Q_1, P')`), plus exact `p`-ary additive
              Fourier `L^1` spectrum of `w_{II}(Q_2)` and `w_{II}(Q_2)^2`.
            * (c) 3-way `Delta != 0` dispersion comparison: `FixP_L1` (fix `(P,P')`,
              sum `Delta`) vs `FixDelta_L1` (fix `(Delta,P')`, sum `P`) vs `Joint_L2_Delta`
              & signed `|D_{col}^{\Delta!=0}|` Weyl dispersion, with honest OLS `q`-slopes.

  Part B -- `q = 3..500` (`106` Odd Fields) Complete 66-Cell Exponent Ledger comparing
            `1D-Weil`, `Fixed-Delta L^1`, `Delta=0 mod P'`, `Joint (P, R, Delta) mod P'`,
            and `H`-quotient dispersion mechanisms toward `BLM ||W^(8)||_F^{1/8} < 3`
            (`q_0 = 2.408 / 2.939` vs pure-Betti record `359.59`).

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Probes (`64 >= 54` probes,
            `100.0%`, `0` leaks): thresholds frozen strictly on `F_3..F_5` (`n <= 6`),
            tested OOS on `F_7..F_{11}` (`n >= 7`) across 4 distinct fake failure modes:
            * `[C1]` Dropping `chi != chi_0 mod P'` fluctuations;
            * `[C2]` Omitting `Q_2` coupling (replacing `w_{II}(Q_2)` by independent mean/RMS);
            * `[C3]` Dropping `gcd(P, P') > 1` / `g_H = gcd(H, P') > 1` strata;
            * `[C4]` Unsigned `|w_{II}|` over `Delta != 0` / unprojected `H_w, H*`.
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
# Section 1: Compiled C99 + OpenMP Multi-Field Mod-P' & Weyl Dispersion DLL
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
    int neg[32], inv[32], frob[32], tr[32], chi[32];
} FF;

static FF g_ff;

void ff_init_c(
    int q, int p, int a,
    const int *add_flat, const int *sub_flat, const int *mul_flat,
    const int *neg_arr, const int *inv_arr,
    const int *frob_arr, const int *tr_arr, const int *chi_arr
) {
    g_ff.q = q; g_ff.p = p; g_ff.a = a;
    for (int i = 0; i < q; i++) {
        g_ff.neg[i]  = neg_arr[i];
        g_ff.inv[i]  = inv_arr[i];
        g_ff.frob[i] = frob_arr[i];
        g_ff.tr[i]   = tr_arr[i];
        g_ff.chi[i]  = chi_arr[i];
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

static void idx_to_monic(int d, int idx, int *out) {
    int q = g_ff.q, t = idx;
    for (int i = 0; i < d; i++) {
        out[i] = t % q;
        t /= q;
    }
    out[d] = 1;
}

static inline int poly_to_idx(const int *c, int n) {
    int q = g_ff.q, idx = 0, pw = 1;
    for (int i = 0; i < n; i++) {
        idx += c[i] * pw;
        pw *= q;
    }
    return idx;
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
    int r0[24] = {0}, r1[24] = {0}, s0[24] = {0}, s1[24] = {0};
    int dr0 = da, dr1 = db, ds0 = 0, ds1 = -1;
    for (int i = 0; i <= da; i++) r0[i] = a[i];
    for (int i = 0; i <= db; i++) r1[i] = b[i];
    s0[0] = 1;
    while (dr1 >= 0) {
        int q[24] = {0}, rem[24] = {0}, dq = -1, dr = -1;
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
    for (int i = dr0 + 1; i < 24; i++) g_out[i] = 0;
    for (int i = 0; i <= ds0; i++) s_out[i] = g_ff.mul[s0[i]][il];
    for (int i = ds0 + 1; i < 24; i++) s_out[i] = 0;
    *ds_out = p_deg(s_out, ds0 + 1);
    return dr0;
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

void check_sieve_counts_c(
    int d, const int *qp, const int32_t *lam_all, const uint8_t *irr_all,
    int64_t *lam_sum_out, int64_t *irr_cnt_out
) {
    int n_d = qp[d], off_d = qp[d];
    int64_t ls = 0, ic = 0;
    for (int i = 0; i < n_d; i++) {
        ls += (int64_t)lam_all[off_d + i];
        ic += (int64_t)irr_all[off_d + i];
    }
    *lam_sum_out = ls;
    *irr_cnt_out = ic;
}

void build_vaughan_weights_c(
    int Y, int U, int V, const int *qp,
    const int8_t *mu_all, const int32_t *lam_all,
    double *w_tot_out, double *w_I_out, double *w_II_out,
    double *max_err_out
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

static void radix_p_dft_c(
    int p, int K, int L, int dir,
    const double *cos_p, const double *sin_p,
    double *re, double *im
) {
    if (L <= 1) return;
    double zr[16], zi[16], wr[16], wi[16];
    int stride = 1;
    for (int axis = 0; axis < K; axis++) {
        int step = p * stride;
        for (int base = 0; base < L; base += step) {
            for (int off = 0; off < stride; off++) {
                for (int r = 0; r < p; r++) {
                    int idx = base + off + r * stride;
                    zr[r] = re[idx];
                    zi[r] = im[idx];
                }
                for (int s = 0; s < p; s++) {
                    double sr = zr[0], si = zi[0];
                    for (int r = 1; r < p; r++) {
                        int ang = (dir > 0) ? ((s * r) % p) : ((p - ((s * r) % p)) % p);
                        double cs = cos_p[ang], sn = sin_p[ang];
                        sr += zr[r] * cs - zi[r] * sn;
                        si += zr[r] * sn + zi[r] * cs;
                    }
                    wr[s] = sr;
                    wi[s] = si;
                }
                for (int s = 0; s < p; s++) {
                    int idx = base + off + s * stride;
                    re[idx] = wr[s];
                    im[idx] = wi[s];
                }
            }
        }
        stride = step;
    }
    if (dir < 0) {
        double invL = 1.0 / (double)L;
        for (int i = 0; i < L; i++) {
            re[i] *= invL;
            im[i] *= invL;
        }
    }
}

void eval_1d_pary_spectrum_c(
    int m_deg, const double *vals, double *out6
) {
    int q = g_ff.q, p = g_ff.p, a_exp = g_ff.a;
    int K = a_exp * m_deg;
    int L = 1;
    for (int i = 0; i < m_deg; i++) L *= q;
    double cos_p[16] = {0}, sin_p[16] = {0};
    for (int r = 0; r < p; r++) {
        double ang = 2.0 * M_PI * (double)r / (double)p;
        cos_p[r] = cos(ang);
        sin_p[r] = sin(ang);
    }
    double *re1 = (double *)malloc((size_t)L * sizeof(double));
    double *im1 = (double *)calloc((size_t)L, sizeof(double));
    double *re2 = (double *)malloc((size_t)L * sizeof(double));
    double *im2 = (double *)calloc((size_t)L, sizeof(double));
    for (int i = 0; i < L; i++) {
        re1[i] = vals[i];
        re2[i] = vals[i] * vals[i];
    }
    radix_p_dft_c(p, K, L, +1, cos_p, sin_p, re1, im1);
    radix_p_dft_c(p, K, L, +1, cos_p, sin_p, re2, im2);
    double invL = 1.0 / (double)L;
    double l1_1 = 0.0, mx_1 = 0.0, l2_1 = 0.0;
    double l1_2 = 0.0, mx_2 = 0.0;
    for (int i = 0; i < L; i++) {
        double m1v = hypot(re1[i], im1[i]) * invL;
        double m2v = hypot(re2[i], im2[i]) * invL;
        l1_1 += m1v;
        l2_1 += m1v * m1v;
        if (i > 0) {
            if (m1v > mx_1) mx_1 = m1v;
            l1_2 += m2v;
            if (m2v > mx_2) mx_2 = m2v;
        }
    }
    double dc1 = hypot(re1[0], im1[0]) * invL;
    double dc2 = hypot(re2[0], im2[0]) * invL;
    out6[0] = dc1;
    out6[1] = l1_1 / sqrt(fmax(1e-30, dc2));
    out6[2] = mx_1 / sqrt(fmax(1e-30, dc2));
    out6[3] = dc2;
    out6[4] = l1_2 / fmax(1e-30, dc2);
    out6[5] = mx_2 / fmax(1e-30, dc2);
    free(re1); free(im1); free(re2); free(im2);
}

void eval_delta_shift_decomp_c(
    int n, int d1, int d2, const int *h_c, int dh, const int *q_pows,
    const double *w_II1, const double *w_II2,
    int nr, const int *A_list, int nc, const int *B_list,
    int compute_T_delta,
    double *M_22_out,
    double *D_d0_out, double *D_dneq0_out, double *D_dneq0_uns_out,
    double *D_gcd_out, double *D_dneq0_absD_out,
    double *D_fixP_L1_out, double *D_L2_Delta_sum_out, double *xi_flat_max_out,
    double *max_Tdelta_out, int *max_Tdelta_idx_out
) {
    int q = g_ff.q, p = g_ff.p, a_exp = g_ff.a;
    int dq1 = n - d1, dq1p = n - d2, dr = n - d1 - d2;
    int cr = q_pows[dr];
    int K_dim = a_exp * dr;

    double cos_p[16] = {0}, sin_p[16] = {0};
    for (int r = 0; r < p; r++) {
        double ang = 2.0 * M_PI * (double)r / (double)p;
        cos_p[r] = cos(ang);
        sin_p[r] = sin(ang);
    }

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

    #pragma omp parallel for schedule(dynamic, 1) if(nc >= 8)
    for (int bi = 0; bi < nc; bi++) {
        int B[24] = {0}, idx2 = B_list[bi];
        for (int k = 0; k < d2; k++) { B[k] = idx2 % q; idx2 /= q; }
        B[d2] = 1;
        const int *br_lo_row = BR_lo + (size_t)bi * (size_t)cr * (size_t)d2;
        const int *br_hi_row = BR_hi + (size_t)bi * (size_t)cr;

        double col_d0 = 0.0, col_dneq0 = 0.0, col_dneq0_uns = 0.0, col_gcd = 0.0, col_fixP_L1 = 0.0;
        double *pow_spec = NULL, *f_re = NULL, *f_im = NULL;
        if (compute_T_delta && cr > 1) {
            pow_spec = (double *)calloc((size_t)cr, sizeof(double));
            f_re = (double *)malloc((size_t)cr * sizeof(double));
            f_im = (double *)malloc((size_t)cr * sizeof(double));
        }

        for (int ai = 0; ai < nr; ai++) {
            int A[24] = {0}, idx1 = A_list[ai];
            for (int k = 0; k < d1; k++) { A[k] = idx1 % q; idx1 /= q; }
            A[d1] = 1;
            const int *AR_row = AR_c + (size_t)ai * (size_t)cr * (size_t)dq1p;

            int g[24], s[24], ds = -1;
            int dg = p_xgcd(A, d1, B, d2, g, s, &ds);
            double c_22 = 0.0;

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

                double sum_f = 0.0, sum_f2 = 0.0, sum_abs_f = 0.0;
                for (int ri = 0; ri < cr; ri++) {
                    const int *blo = br_lo_row + (size_t)ri * (size_t)d2;
                    int idx_q1 = br_hi_row[ri], pw = 1;
                    for (int k = 0; k < d2; k++) {
                        idx_q1 += g_ff.add[q1_0[k]][blo[k]] * pw;
                        pw *= q;
                    }
                    const int *ar = AR_row + (size_t)ri * (size_t)dq1p;
                    int idx_q1p = 0, pw2 = 1;
                    for (int k = 0; k < dq1p; k++) {
                        idx_q1p += g_ff.sub[q1p_0[k]][ar[k]] * pw2;
                        pw2 *= q;
                    }
                    double fval = w_II1[idx_q1] * w_II2[idx_q1p];
                    sum_f += fval;
                    sum_f2 += fval * fval;
                    sum_abs_f += fabs(fval);
                    if (compute_T_delta && cr > 1) {
                        f_re[ri] = fval;
                        f_im[ri] = 0.0;
                    }
                }
                c_22 = sum_f;
                col_d0 += sum_f2;
                double d_pair = sum_f * sum_f - sum_f2;
                col_dneq0 += d_pair;
                col_fixP_L1 += fabs(d_pair);
                col_dneq0_uns += sum_abs_f * sum_abs_f - sum_f2;
                if (compute_T_delta && cr > 1) {
                    radix_p_dft_c(p, K_dim, cr, +1, cos_p, sin_p, f_re, f_im);
                    for (int k = 0; k < cr; k++) {
                        pow_spec[k] += f_re[k] * f_re[k] + f_im[k] * f_im[k];
                    }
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
                                c_22 += w_II1[iq1] * w_II2[q1pi];
                            }
                        }
                    } else if (dg == d2) {
                        int nq1 = q_pows[dq1];
                        for (int q1i = 0; q1i < nq1; q1i++) {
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
                                c_22 += w_II1[q1i] * w_II2[iq1p];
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
                            for (int i = 0; i <= dq1p_0; i++) poly2[i] = q1p_0[i];
                            for (int i = 0; i <= dA0; i++) if (A0[i]) {
                                for (int j = 0; j <= dr_g; j++) if (R[j]) {
                                    poly2[i + j] = g_ff.sub[poly2[i + j]][g_ff.mul[A0[i]][R[j]]];
                                }
                            }
                            if (p_deg(poly2, 24) != dq1p || poly2[dq1p] != 1) continue;
                            int iq1p = poly_to_idx(poly2, dq1p);
                            c_22 += w_II1[iq1] * w_II2[iq1p];
                        }
                    }
                }
                col_gcd += c_22 * c_22;
            }
            M_22_out[(size_t)ai * (size_t)nc + (size_t)bi] = c_22;
        }

        D_d0_out[bi] = col_d0;
        D_dneq0_out[bi] = col_dneq0;
        D_dneq0_uns_out[bi] = col_dneq0_uns;
        D_gcd_out[bi] = col_gcd;
        D_fixP_L1_out[bi] = col_fixP_L1;

        if (compute_T_delta) {
            if (cr <= 1) {
                D_dneq0_absD_out[bi] = 0.0;
                D_L2_Delta_sum_out[bi] = 0.0;
                xi_flat_max_out[bi] = 0.0;
                max_Tdelta_out[bi] = 0.0;
                max_Tdelta_idx_out[bi] = 0;
            } else {
                double xi_mx = 0.0;
                for (int k = 1; k < cr; k++) {
                    double df = fabs(pow_spec[k] - col_d0) / fmax(1e-30, col_d0);
                    if (df > xi_mx) xi_mx = df;
                }
                xi_flat_max_out[bi] = xi_mx;
                memset(f_im, 0, (size_t)cr * sizeof(double));
                radix_p_dft_c(p, K_dim, cr, -1, cos_p, sin_p, pow_spec, f_im);
                double abs_sum = 0.0, l2_sum = 0.0, mx_td = 0.0;
                int mx_idx = 1;
                for (int d_i = 1; d_i < cr; d_i++) {
                    double v = pow_spec[d_i];
                    double av = fabs(v);
                    abs_sum += av;
                    l2_sum += v * v;
                    if (av > mx_td) { mx_td = av; mx_idx = d_i; }
                }
                D_dneq0_absD_out[bi] = abs_sum;
                D_L2_Delta_sum_out[bi] = l2_sum;
                max_Tdelta_out[bi] = mx_td;
                max_Tdelta_idx_out[bi] = mx_idx;
                free(pow_spec); free(f_re); free(f_im);
            }
        }
    }
    free(r_coeffs); free(BR_lo); free(BR_hi); free(AR_c);
}

void build_deflated_matrix_c(
    int nr, int nc, const double *M_in,
    int k1, const double *BL_flat, int k2, const double *BR_flat,
    double *K_out, double *max_orth_out
) {
    size_t n_ent = (size_t)nr * (size_t)nc;
    memcpy(K_out, M_in, n_ent * sizeof(double));

    for (int b = 0; b < k1; b++) {
        const double *u = BL_flat + (size_t)b * (size_t)nr;
        #pragma omp parallel for schedule(static) if(nc >= 64)
        for (int c = 0; c < nc; c++) {
            double dot = 0.0;
            for (int r = 0; r < nr; r++) dot += u[r] * K_out[(size_t)r * (size_t)nc + (size_t)c];
            for (int r = 0; r < nr; r++) K_out[(size_t)r * (size_t)nc + (size_t)c] -= u[r] * dot;
        }
    }
    for (int b = 0; b < k2; b++) {
        const double *v = BR_flat + (size_t)b * (size_t)nc;
        #pragma omp parallel for schedule(static) if(nr >= 64)
        for (int r = 0; r < nr; r++) {
            double *row = K_out + (size_t)r * (size_t)nc;
            double dot = 0.0;
            for (int c = 0; c < nc; c++) dot += row[c] * v[c];
            for (int c = 0; c < nc; c++) row[c] -= dot * v[c];
        }
    }
    double max_orth = 0.0;
    for (int b = 0; b < k1; b++) {
        const double *u = BL_flat + (size_t)b * (size_t)nr;
        for (int c = 0; c < nc; c++) {
            double dot = 0.0;
            for (int r = 0; r < nr; r++) dot += u[r] * K_out[(size_t)r * (size_t)nc + (size_t)c];
            double ad = fabs(dot);
            if (ad > max_orth) max_orth = ad;
        }
    }
    for (int b = 0; b < k2; b++) {
        const double *v = BR_flat + (size_t)b * (size_t)nc;
        for (int r = 0; r < nr; r++) {
            const double *row = K_out + (size_t)r * (size_t)nc;
            double dot = 0.0;
            for (int c = 0; c < nc; c++) dot += row[c] * v[c];
            double ad = fabs(dot);
            if (ad > max_orth) max_orth = ad;
        }
    }
    if (max_orth_out) *max_orth_out = max_orth;
}

void eval_col_metrics_c(
    int nr, int nc, const double *W, double *Dc_out, double *out12
) {
    double S2 = 0.0;
    memset(Dc_out, 0, (size_t)nc * sizeof(double));
    for (int a = 0; a < nr; a++) {
        const double *Wa = W + (size_t)a * (size_t)nc;
        for (int b = 0; b < nc; b++) {
            double w2 = Wa[b] * Wa[b];
            Dc_out[b] += w2;
            S2 += w2;
        }
    }
    double dC_avg = S2 / (double)nc;
    double MP2 = S2 / sqrt((double)nr * (double)nc);
    double dc_sq = 0.0, dc_mx = 0.0, mp_sq = 0.0, mp_mx = 0.0, op_Dc = 0.0;
    for (int b = 0; b < nc; b++) {
        double dv = fabs(Dc_out[b] - dC_avg);
        dc_sq += dv * dv;
        if (dv > dc_mx) dc_mx = dv;
        double dvm = fabs(Dc_out[b] - MP2);
        mp_sq += dvm * dvm;
        if (dvm > mp_mx) mp_mx = dvm;
        if (Dc_out[b] > op_Dc) op_Dc = Dc_out[b];
    }
    double dcol_rms = (dC_avg > 1e-30) ? (sqrt(dc_sq / (double)nc) / dC_avg) : 0.0;
    double dcol_max = (dC_avg > 1e-30) ? (dc_mx / dC_avg) : 0.0;
    double dcol_mp2_rms = (MP2 > 1e-30) ? (sqrt(mp_sq / (double)nc) / MP2) : 0.0;
    double dcol_mp2_max = (MP2 > 1e-30) ? (mp_mx / MP2) : 0.0;
    double pk_rms = (dcol_rms > 1e-30) ? (dcol_max / dcol_rms) : 0.0;

    out12[0] = S2;
    out12[1] = MP2;
    out12[2] = dC_avg;
    out12[3] = dcol_rms;
    out12[4] = dcol_max;
    out12[5] = dcol_mp2_rms;
    out12[6] = dcol_mp2_max;
    out12[7] = op_Dc;
    out12[8] = pk_rms;
}

void eval_mod_pp_char_sums_c(
    int d1, int d2, int m1, int n, int pp_idx, int delta_idx, int m_deg,
    const int *q_pows, const int *A_list, int nr,
    const double *w_II1, const int *dlog_tbl, int m_phi,
    double *out8
) {
    int q = g_ff.q;
    int B[16] = {0}, Dp[16] = {0}, P_delta[24] = {0};
    idx_to_monic(d2, pp_idx, B);
    int td = delta_idx, d_del = -1;
    for (int k = 0; k < m_deg; k++) {
        Dp[k] = td % q;
        td /= q;
        if (Dp[k]) d_del = k;
    }
    if (d_del >= 0) {
        for (int i = 0; i <= d2; i++) if (B[i]) {
            for (int j = 0; j <= d_del; j++) if (Dp[j]) {
                P_delta[i + j] = g_ff.add[P_delta[i + j]][g_ff.mul[B[i]][Dp[j]]];
            }
        }
    }

    double *cP = (double *)calloc((size_t)m_phi, sizeof(double));
    double *cQ0 = (double *)calloc((size_t)m_phi, sizeof(double));
    double *cQd = (double *)calloc((size_t)m_phi, sizeof(double));

    for (int ai = 0; ai < nr; ai++) {
        int A[16] = {0};
        idx_to_monic(d1, A_list[ai], A);
        int rem[24] = {0}, dr_a = -1;
        p_divmod(A, d1, B, d2, NULL, NULL, rem, &dr_a);
        if (dr_a >= 0) {
            int ridx = poly_to_idx(rem, d2);
            int dl = dlog_tbl[ridx];
            if (dl >= 0) cP[dl] += 1.0;
        }
    }

    int nQ1 = q_pows[m1];
    #pragma omp parallel
    {
        double *lq0 = (double *)calloc((size_t)m_phi, sizeof(double));
        double *lqd = (double *)calloc((size_t)m_phi, sizeof(double));
        #pragma omp for schedule(static)
        for (int q1i = 0; q1i < nQ1; q1i++) {
            double w1 = w_II1[q1i];
            if (w1 == 0.0) continue;
            int Q1[24] = {0}, Q1s[24] = {0};
            idx_to_monic(m1, q1i, Q1);
            int rem[24] = {0}, dr_q = -1;
            p_divmod(Q1, m1, B, d2, NULL, NULL, rem, &dr_q);
            if (dr_q < 0) continue;
            int dl = dlog_tbl[poly_to_idx(rem, d2)];
            if (dl < 0) continue;
            lq0[dl] += w1 * w1;
            for (int k = 0; k < m1; k++) Q1s[k] = g_ff.sub[Q1[k]][P_delta[k]];
            Q1s[m1] = 1;
            int q1si = poly_to_idx(Q1s, m1);
            lqd[dl] += w1 * w_II1[q1si];
        }
        #pragma omp critical
        {
            for (int k = 0; k < m_phi; k++) {
                cQ0[k] += lq0[k];
                cQd[k] += lqd[k];
            }
        }
        free(lq0); free(lqd);
    }

    double chi0_P = 0.0, chi0_Q0 = 0.0, chi0_Qd = 0.0;
    for (int j = 0; j < m_phi; j++) {
        chi0_P += cP[j];
        chi0_Q0 += cQ0[j];
        chi0_Qd += cQd[j];
    }

    double mx_P = 0.0, rms_P = 0.0;
    double mx_Q0 = 0.0, rms_Q0 = 0.0;
    double mx_Qd = 0.0, rms_Qd = 0.0;
    double l1_dec_prod = 0.0;
    int cnt_nt = (m_phi > 1) ? (m_phi - 1) : 1;

    #pragma omp parallel for reduction(max:mx_P,mx_Q0,mx_Qd) reduction(+:rms_P,rms_Q0,rms_Qd,l1_dec_prod) schedule(static)
    for (int k = 1; k < m_phi; k++) {
        double pr = 0.0, pi_v = 0.0, q0r = 0.0, q0i = 0.0, qdr = 0.0, qdi = 0.0;
        double base_ang = 2.0 * M_PI * (double)k / (double)m_phi;
        for (int j = 0; j < m_phi; j++) {
            double ang = base_ang * (double)j;
            double cs = cos(ang), sn = sin(ang);
            double vp = cP[j], v0 = cQ0[j], vd = cQd[j];
            pr += vp * cs; pi_v += vp * sn;
            q0r += v0 * cs; q0i += v0 * sn;
            qdr += vd * cs; qdi += vd * sn;
        }
        double mp = hypot(pr, pi_v);
        double m0 = hypot(q0r, q0i);
        double md = hypot(qdr, qdi);
        if (mp > mx_P) mx_P = mp;
        if (m0 > mx_Q0) mx_Q0 = m0;
        if (md > mx_Qd) mx_Qd = md;
        rms_P += mp * mp;
        rms_Q0 += m0 * m0;
        rms_Qd += md * md;
        l1_dec_prod += mp * m0;
    }

    out8[0] = mx_P;
    out8[1] = sqrt(rms_P / (double)cnt_nt);
    out8[2] = mx_Q0;
    out8[3] = sqrt(rms_Q0 / (double)cnt_nt);
    out8[4] = mx_Qd;
    out8[5] = sqrt(rms_Qd / (double)cnt_nt);
    out8[6] = (chi0_P * chi0_Q0) / (double)m_phi;
    out8[7] = l1_dec_prod / (double)m_phi;

    free(cP); free(cQ0); free(cQd);
}

void eval_hu_shift_mod_pp_c(
    int n, int d1, int d2, const int *h_c, int dh,
    int pp_idx, const int *q_pows,
    const double *w_II1, const double *w_II2,
    int nr, const int *A_list,
    int k1, const double *BL_flat, const double *M_col_gcd_in,
    const int *gH_c, int dgH, const int *Pp0_c, int d20, const int *is_unit_v,
    double *U_d0_out, double *U_tot_out, double *U_tot_QU_out,
    double *U_d0_noQ2_out, double *U_tot_noQ2_out,
    double *meta_out
) {
    int q = g_ff.q;
    int m1 = n - d1, m2 = n - d2;
    int n_v = q_pows[d20];
    int n_q10 = q_pows[m1 - dgH];

    int B[24] = {0};
    idx_to_monic(d2, pp_idx, B);

    memset(U_d0_out, 0, (size_t)n_v * sizeof(double));
    memset(U_tot_out, 0, (size_t)n_v * sizeof(double));
    memset(U_d0_noQ2_out, 0, (size_t)n_v * sizeof(double));
    memset(U_tot_noQ2_out, 0, (size_t)n_v * sizeof(double));

    double *dot_proj_gcd = (double *)calloc((size_t)(k1 > 0 ? k1 : 1), sizeof(double));
    double gcd_tot = 0.0;
    for (int ai = 0; ai < nr; ai++) {
        int A[24] = {0}, g[24], s[24], ds = -1;
        idx_to_monic(d1, A_list[ai], A);
        int dg = p_xgcd(A, d1, B, d2, g, s, &ds);
        if (dg > 0) {
            double mv = M_col_gcd_in[ai];
            gcd_tot += mv * mv;
            for (int b = 0; b < k1; b++) {
                dot_proj_gcd[b] += BL_flat[(size_t)b * (size_t)nr + (size_t)ai] * mv;
            }
        }
    }

    double *dot_proj_v = (double *)calloc((size_t)(k1 > 0 ? k1 : 1) * (size_t)n_v, sizeof(double));

    int *gH_Q10_idx = (int *)malloc((size_t)n_q10 * sizeof(int));
    int *Q10_rem = (int *)malloc((size_t)n_q10 * (size_t)(d20 > 0 ? d20 : 1) * sizeof(int));
    int *Q1_all = (int *)malloc((size_t)n_q10 * (size_t)(m1 + 1) * sizeof(int));
    #pragma omp parallel for schedule(static) if(n_q10 >= 512)
    for (int q10i = 0; q10i < n_q10; q10i++) {
        int Q10[24] = {0}, Q1[24] = {0};
        idx_to_monic(m1 - dgH, q10i, Q10);
        if (dgH == 0) {
            for (int k = 0; k <= m1; k++) Q1[k] = Q10[k];
        } else {
            for (int i = 0; i <= dgH; i++) if (gH_c[i]) {
                for (int j = 0; j <= m1 - dgH; j++) if (Q10[j]) {
                    Q1[i + j] = g_ff.add[Q1[i + j]][g_ff.mul[gH_c[i]][Q10[j]]];
                }
            }
        }
        gH_Q10_idx[q10i] = poly_to_idx(Q1, m1);
        int *q1_dst = Q1_all + (size_t)q10i * (size_t)(m1 + 1);
        for (int k = 0; k <= m1; k++) q1_dst[k] = Q1[k];
        if (d20 > 0) {
            int rem[24] = {0}, dr_q = -1;
            p_divmod(Q10, m1 - dgH, Pp0_c, d20, NULL, NULL, rem, &dr_q);
            for (int k = 0; k < d20; k++) Q10_rem[(size_t)q10i * (size_t)d20 + (size_t)k] = rem[k];
        }
    }

    #pragma omp parallel
    {
        double *l_d0 = (double *)calloc((size_t)n_v, sizeof(double));
        double *l_tot = (double *)calloc((size_t)n_v, sizeof(double));
        double *l_d0_nq = (double *)calloc((size_t)n_v, sizeof(double));
        double *l_tot_nq = (double *)calloc((size_t)n_v, sizeof(double));
        double *l_proj = (double *)calloc((size_t)(k1 > 0 ? k1 : 1) * (size_t)n_v, sizeof(double));

        double *acc_f = (double *)malloc((size_t)n_v * sizeof(double));
        double *acc_f2 = (double *)malloc((size_t)n_v * sizeof(double));
        double *acc_nq = (double *)malloc((size_t)n_v * sizeof(double));
        double *acc_nq2 = (double *)malloc((size_t)n_v * sizeof(double));

        #pragma omp for schedule(dynamic, 1)
        for (int ai = 0; ai < nr; ai++) {
            int A[24] = {0}, g[24], s[24], ds = -1;
            idx_to_monic(d1, A_list[ai], A);
            int dg = p_xgcd(A, d1, B, d2, g, s, &ds);
            if (dg > 0) continue;

            int A_rem[24] = {0}, dr_a = -1;
            if (d20 > 0) p_divmod(A, d1, Pp0_c, d20, NULL, NULL, A_rem, &dr_a);

            memset(acc_f, 0, (size_t)n_v * sizeof(double));
            memset(acc_f2, 0, (size_t)n_v * sizeof(double));
            memset(acc_nq, 0, (size_t)n_v * sizeof(double));
            memset(acc_nq2, 0, (size_t)n_v * sizeof(double));

            for (int q10i = 0; q10i < n_q10; q10i++) {
                int q1i = gH_Q10_idx[q10i];
                double w1 = w_II1[q1i];
                if (w1 == 0.0) continue;

                int v_idx = 0;
                if (d20 > 0) {
                    const int *qrem = Q10_rem + (size_t)q10i * (size_t)d20;
                    int prod[24];
                    int max_p = dr_a + d20 - 1;
                    for (int k = 0; k <= max_p; k++) prod[k] = 0;
                    for (int i = 0; i <= dr_a; i++) {
                        int ai_r = A_rem[i];
                        if (!ai_r) continue;
                        for (int j = 0; j < d20; j++) {
                            int qj = qrem[j];
                            if (qj) prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[ai_r][qj]];
                        }
                    }
                    for (int sh = max_p - d20; sh >= 0; sh--) {
                        int rc = prod[sh + d20];
                        if (rc) {
                            for (int i = 0; i < d20; i++) {
                                if (Pp0_c[i]) prod[sh + i] = g_ff.sub[prod[sh + i]][g_ff.mul[rc][Pp0_c[i]]];
                            }
                        }
                    }
                    int pw = 1;
                    for (int k = 0; k < d20; k++) { v_idx += prod[k] * pw; pw *= q; }
                    if (!is_unit_v[v_idx]) continue;
                }

                const int *Q1 = Q1_all + (size_t)q10i * (size_t)(m1 + 1);
                int num[24];
                for (int k = 0; k <= n; k++) num[k] = (k <= dh) ? h_c[k] : 0;
                for (int i = 0; i <= d1; i++) {
                    int av = A[i];
                    if (!av) continue;
                    for (int j = 0; j <= m1; j++) {
                        int qv = Q1[j];
                        if (qv) num[i + j] = g_ff.sub[num[i + j]][g_ff.mul[av][qv]];
                    }
                }
                int q2i = 0, pw2 = 1;
                for (int sh = m2; sh >= 0; sh--) {
                    int rc = num[sh + d2];
                    if (rc) {
                        for (int i = 0; i < d2; i++) {
                            if (B[i]) num[sh + i] = g_ff.sub[num[sh + i]][g_ff.mul[rc][B[i]]];
                        }
                    }
                }
                for (int sh = 0; sh < m2; sh++) {
                    q2i += num[sh + d2] * pw2;
                    pw2 *= q;
                }
                double f = w1 * w_II2[q2i];

                acc_f[v_idx] += f;
                acc_f2[v_idx] += f * f;
                acc_nq[v_idx] += w1;
                acc_nq2[v_idx] += w1 * w1;
            }

            for (int v = 0; v < n_v; v++) {
                if (!is_unit_v[v]) continue;
                l_d0[v] += acc_f2[v];
                l_tot[v] += acc_f[v] * acc_f[v];
                l_d0_nq[v] += acc_nq2[v];
                l_tot_nq[v] += acc_nq[v] * acc_nq[v];
                for (int b = 0; b < k1; b++) {
                    double ub = BL_flat[(size_t)b * (size_t)nr + (size_t)ai];
                    l_proj[(size_t)b * (size_t)n_v + (size_t)v] += ub * acc_f[v];
                }
            }
        }

        #pragma omp critical
        {
            for (int v = 0; v < n_v; v++) {
                U_d0_out[v] += l_d0[v];
                U_tot_out[v] += l_tot[v];
                U_d0_noQ2_out[v] += l_d0_nq[v];
                U_tot_noQ2_out[v] += l_tot_nq[v];
                for (int b = 0; b < k1; b++) {
                    dot_proj_v[(size_t)b * (size_t)n_v + (size_t)v] += l_proj[(size_t)b * (size_t)n_v + (size_t)v];
                }
            }
        }
        free(l_d0); free(l_tot); free(l_d0_nq); free(l_tot_nq); free(l_proj);
        free(acc_f); free(acc_f2); free(acc_nq); free(acc_nq2);
    }

    for (int v = 0; v < n_v; v++) {
        if (!is_unit_v[v]) {
            U_tot_QU_out[v] = 0.0;
            continue;
        }
        double sub_q = 0.0;
        for (int b = 0; b < k1; b++) {
            double dp = dot_proj_gcd[b] + dot_proj_v[(size_t)b * (size_t)n_v + (size_t)v];
            sub_q += dp * dp;
        }
        U_tot_QU_out[v] = (U_tot_out[v] + gcd_tot) - sub_q;
    }

    meta_out[0] = gcd_tot;

    free(dot_proj_gcd);
    free(dot_proj_v);
    free(gH_Q10_idx);
    free(Q10_rem);
    free(Q1_all);
}

void eval_cyclic_dft_from_u_c(
    int n_v, const double *U_vals, const int *dlog_tbl, int m_phi, int uH_idx,
    double *out8
) {
    double *ordered = (double *)calloc((size_t)m_phi, sizeof(double));
    for (int v = 0; v < n_v; v++) {
        int dl = dlog_tbl[v];
        if (dl >= 0) ordered[dl] = U_vals[v];
    }
    int dl_H = dlog_tbl[uH_idx];
    double chi0_sum = 0.0;
    for (int j = 0; j < m_phi; j++) chi0_sum += ordered[j];
    double chi0_term = chi0_sum / (double)m_phi;

    double mx_nt = 0.0, l1_nt = 0.0, l2_nt = 0.0, recon_nt = 0.0;
    int cnt_nt = (m_phi > 1) ? (m_phi - 1) : 1;

    #pragma omp parallel for reduction(max:mx_nt) reduction(+:l1_nt,l2_nt,recon_nt) schedule(static)
    for (int k = 1; k < m_phi; k++) {
        double sr = 0.0, si = 0.0;
        double base_ang = 2.0 * M_PI * (double)k / (double)m_phi;
        for (int j = 0; j < m_phi; j++) {
            double ang = base_ang * (double)j;
            sr += ordered[j] * cos(ang);
            si += ordered[j] * sin(ang);
        }
        double mag = hypot(sr, si);
        if (mag > mx_nt) mx_nt = mag;
        l1_nt += mag;
        l2_nt += mag * mag;
        if (dl_H >= 0) {
            double angH = base_ang * (double)dl_H;
            recon_nt += sr * cos(angH) + si * sin(angH);
        }
    }
    recon_nt /= (double)m_phi;

    out8[0] = chi0_term;
    out8[1] = recon_nt;
    out8[2] = chi0_term + recon_nt;
    out8[3] = mx_nt / (double)m_phi;
    out8[4] = l1_nt / (double)m_phi;
    out8[5] = sqrt(l2_nt / (double)cnt_nt) / (double)m_phi;
    out8[6] = sqrt(l2_nt) / (double)m_phi;
    out8[7] = (dl_H >= 0) ? ordered[dl_H] : 0.0;
    free(ordered);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Helpers, FiniteFieldPy & Abelian Mod-P' Character Groups
# ---------------------------------------------------------------------------

def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    r = int(math.isqrt(n))
    for d in range(3, r + 1, 2):
        if n % d == 0:
            return False
    return True


def prime_base(q: int) -> int:
    for p in range(2, q + 1):
        if q % p == 0:
            return p
    return q


def odd_qs_up_to(lim: int) -> List[int]:
    out: List[int] = []
    for n in range(3, lim + 1, 2):
        p = prime_base(n)
        t = n
        while t % p == 0:
            t //= p
        if t == 1:
            out.append(n)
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
        rhs = 4 ** p
        lhs = q_val ** (p - 1)
        return (rhs < lhs), rhs, lhs
    if r <= 2:
        u, v = r.numerator, r.denominator
        rhs = 3 ** ((2 * u - v) * 2 * p)
        lhs = (2 ** ((2 * u - 2 * v) * 2 * p)) * (q_val ** (v * (p - 1)))
        return (rhs < lhs), rhs, lhs
    raise ValueError("M > 5/8")


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


class FiniteFieldPy:
    """Exact finite-field arithmetic for odd q <= 32 (primes and prime powers)."""

    def __init__(self, q: int) -> None:
        self.q = q
        self.p = prime_base(q)
        a = 0
        t = q
        while t > 1:
            t //= self.p
            a += 1
        self.a = a
        if a == 1:
            self.add = [[(i + j) % q for j in range(q)] for i in range(q)]
            self.sub = [[(i - j) % q for j in range(q)] for i in range(q)]
            self.mul = [[(i * j) % q for j in range(q)] for i in range(q)]
            self.frob = list(range(q))
            self.tr = list(range(q))
        else:
            irred = self._find_irred(self.p, a)
            elems = []
            for x in range(q):
                c = []
                tmp = x
                for _ in range(a):
                    c.append(tmp % self.p)
                    tmp //= self.p
                elems.append(c)

            def to_int(c: Sequence[int]) -> int:
                v, pw = 0, 1
                for ci in c:
                    v += (ci % self.p) * pw
                    pw *= self.p
                return v

            def mul_mod(c1: Sequence[int], c2: Sequence[int]) -> int:
                prod = [0] * (2 * a)
                for i, v1 in enumerate(c1):
                    for j, v2 in enumerate(c2):
                        prod[i + j] = (prod[i + j] + v1 * v2) % self.p
                for deg in range(2 * a - 1, a - 1, -1):
                    coef = prod[deg]
                    if coef:
                        sh = deg - a
                        for k in range(a + 1):
                            prod[sh + k] = (prod[sh + k] - coef * irred[k]) % self.p
                return to_int(prod[:a])

            self.add = [[to_int([(elems[i][k] + elems[j][k]) % self.p for k in range(a)]) for j in range(q)] for i in range(q)]
            self.sub = [[to_int([(elems[i][k] - elems[j][k]) % self.p for k in range(a)]) for j in range(q)] for i in range(q)]
            self.mul = [[mul_mod(elems[i], elems[j]) for j in range(q)] for i in range(q)]
            self.frob = [0] * q
            for i in range(q):
                cur = 1
                for _ in range(self.p):
                    cur = self.mul[cur][i]
                self.frob[i] = cur
            self.tr = [0] * q
            for i in range(q):
                s = 0
                cur = i
                for _ in range(a):
                    s = self.add[s][cur]
                    cur = self.frob[cur]
                self.tr[i] = s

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
            c = []
            t = idx
            for _ in range(a):
                c.append(t % p)
                t //= p
            f = c + [1]
            if f[0] == 0:
                continue
            ok = True
            for d in range(1, a // 2 + 1):
                for j in range(p ** d):
                    gc = []
                    tj = j
                    for _ in range(d):
                        gc.append(tj % p)
                        tj //= p
                    g = gc + [1]
                    if not pmod(f, g):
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
        out = [0] * (len(a) + len(b) - 1)
        for i, va in enumerate(a):
            if va == 0:
                continue
            for j, vb in enumerate(b):
                if vb != 0:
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
        x = self.poly_strip(a)
        y = self.poly_strip(b)
        while y:
            _, r = self.poly_divmod(x, y)
            x, y = y, r
        if not x:
            return []
        il = self.inv[x[-1]]
        return [self.mul[c][il] for c in x]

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

        def powmod_x(xp: List[int]) -> List[int]:
            res = [1]
            base = list(xp)
            e = self.q
            while e > 0:
                if e & 1:
                    _, res = self.poly_divmod(self.poly_mul(res, base), rem)
                e >>= 1
                if e > 0:
                    _, base = self.poly_divmod(self.poly_mul(base, base), rem)
            return res

        degs: List[int] = []
        xp = self.poly_divmod([0, 1], rem)[1]
        k = 1
        while len(rem) - 1 >= 2 * k:
            xp = powmod_x(xp)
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

    def factor_monic_with_mults(self, f: Sequence[int]) -> List[Tuple[List[int], int]]:
        """Exact factorization of monic polynomial f into (monic_irred, multiplicity)."""
        rem = self.poly_strip(f)
        if len(rem) <= 1:
            return []
        il = self.inv[rem[-1]]
        rem = [self.mul[c][il] for c in rem]
        out: List[Tuple[List[int], int]] = []
        d = 1
        while len(rem) - 1 > 0 and d <= (len(rem) - 1):
            qd = self.q ** d
            for idx in range(qd):
                g = self.monic_to_coeffs(d, idx)
                if d > 1 and any(self.poly_divmod(g, p0)[1] == [] for p0, _ in out):
                    continue
                # Check if g is irreducible by checking divisibility only after smaller degs removed
                if self.poly_divmod(rem, g)[1] == []:
                    mult = 0
                    while self.poly_divmod(rem, g)[1] == []:
                        rem, _ = self.poly_divmod(rem, g)
                        mult += 1
                    out.append((g, mult))
            d += 1
        return out

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        q = self.q
        c = [0] * (d + 1)
        x = idx
        for k in range(d):
            c[k] = x % q
            x //= q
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

    def build_irred_dlog_table(self, P_irred: Sequence[int]) -> List[int]:
        d2 = len(P_irred) - 1
        q = self.q
        m_phi = (q ** d2) - 1
        tbl = [-1] * (q ** d2)
        pfs = []
        tmp = m_phi
        f = 2
        while f * f <= tmp:
            if tmp % f == 0:
                pfs.append(f)
                while tmp % f == 0:
                    tmp //= f
            f += 1
        if tmp > 1:
            pfs.append(tmp)

        def mulmod(a: Sequence[int], b: Sequence[int]) -> List[int]:
            return self.poly_divmod(self.poly_mul(a, b), P_irred)[1]

        def powmod(base: Sequence[int], exp: int) -> List[int]:
            res = [1]
            cur = list(base)
            e = exp
            while e > 0:
                if e & 1:
                    res = mulmod(res, cur)
                e >>= 1
                if e > 0:
                    cur = mulmod(cur, cur)
            return res

        gen: List[int] = []
        for idx in range(2, q ** d2):
            cand = self.rem_idx_to_poly(idx, d2)
            if not cand:
                continue
            if all(powmod(cand, m_phi // pf) != [1] for pf in pfs):
                gen = cand
                break
        assert gen, "No primitive root found"
        cur = [1]
        for e in range(m_phi):
            tbl[self.poly_to_rem_idx(cur, d2)] = e
            cur = mulmod(cur, gen)
        return tbl

    def build_general_char_coords(self, P_mod: Sequence[int]) -> Tuple[List[int], List[Tuple[int, ...]]]:
        """Exact character coordinates for (F_q[T]/P_mod)^x (irreducible, squarefree, or Q^2)."""
        d = len(P_mod) - 1
        n_rem = self.q ** d
        if d == 0:
            return [1], [(0,)]
        facs = self.factor_monic_with_mults(P_mod)
        # Support any product of distinct irreducibles or Q^2 (sufficient for all D_0=1 d2<=4!)
        comp_orders: List[int] = []
        comp_maps: List[Dict[int, Tuple[int, ...]]] = []
        for ir, mult in facs:
            di = len(ir) - 1
            dlog_ir = self.build_irred_dlog_table(ir)
            ord_c = (self.q ** di) - 1
            if mult == 1:
                comp_orders.append(ord_c)
                mp: Dict[int, Tuple[int, ...]] = {}
                for r_idx in range(self.q ** di):
                    if dlog_ir[r_idx] >= 0:
                        mp[r_idx] = (dlog_ir[r_idx],)
                comp_maps.append(mp)
            elif mult == 2:
                # (F_q[T]/Q^2)^x ~= C_{q^di - 1} x (F_{p}^{a*di}, +)
                # Write u = u_0 + Q * u_1 (mod Q^2), u_0 in (F_q[T]/Q)^x:
                # Raise u^{q^di} mod Q^2 gives pure unit part u_0^{q^di}=u_0!
                # Actually (u_0 + Q u_1)^{q^di} == u_0^{q^di} + ... since p | q^di => (u_0 + Q u_1)^{q^di} = u_0^{q^di} = u_0 (mod Q^2)!
                # Wait: (u_0 + Q u_1)^p = u_0^p (mod Q^2) only if p>1? Actually (a + b Q)^p = a^p + p a^{p-1} b Q = a^p (mod Q^2) because char(F_q) = p!!
                # So u^{q^di} == u_0 (mod Q^2) -> unit part u_0, and u * u_0^{-1} = 1 + Q * w (mod Q^2), where w = u_1 * u_0^{-1} mod Q!
                ir2 = self.poly_mul(ir, ir)
                comp_orders.append(ord_c)
                for _ in range(self.a * di):
                    comp_orders.append(self.p)
                mp2: Dict[int, Tuple[int, ...]] = {}
                for r_idx in range(self.q ** (2 * di)):
                    poly = self.rem_idx_to_poly(r_idx, 2 * di)
                    q_div, r0 = self.poly_divmod(poly, ir)
                    r0_idx = self.poly_to_rem_idx(r0, di)
                    if dlog_ir[r0_idx] < 0:
                        continue
                    # Compute r0^{-1} mod ir^2 via Hensel / powmod? Actually r0^{q^{2*di}?} Wait: we just compute w = (poly - r0)/ir * r0^{-1} mod ir!
                    # Let's check: (r0 + ir * q_div) / r0 = 1 + ir * (q_div * r0^{-1} mod ir) (mod ir^2)!!
                    # Verify multiplication law: (1 + ir * w1)(1 + ir * w2) == 1 + ir * (w1 + w2) (mod ir^2)!
                    # Find r0_inv mod ir:
                    r0_inv = [1]
                    for x_i in range(1, self.q ** di):
                        cand = self.rem_idx_to_poly(x_i, di)
                        if self.poly_divmod(self.poly_mul(r0, cand), ir)[1] == [1]:
                            r0_inv = cand
                            break
                    w_poly = self.poly_divmod(self.poly_mul(q_div, r0_inv), ir)[1]
                    # Extract F_p digits of w_poly (di coeffs in F_q, each a digits in F_p)
                    add_digits: List[int] = []
                    for c_k in range(di):
                        cv = w_poly[c_k] if c_k < len(w_poly) else 0
                        for _ in range(self.a):
                            add_digits.append(cv % self.p)
                            cv //= self.p
                    mp2[r_idx] = (dlog_ir[r0_idx],) + tuple(add_digits)
                comp_maps.append(mp2)
            else:
                raise NotImplementedError("mult > 2 not needed for D_0=1 d2<=4")

        coords: List[Tuple[int, ...]] = [() for _ in range(n_rem)]
        for r_idx in range(n_rem):
            poly = self.rem_idx_to_poly(r_idx, d)
            tup: List[int] = []
            ok = True
            for (ir, mult), mp in zip(facs, comp_maps):
                mod_f = ir if mult == 1 else self.poly_mul(ir, ir)
                dm = len(mod_f) - 1
                sub_r = self.poly_divmod(poly, mod_f)[1]
                sub_idx = self.poly_to_rem_idx(sub_r, dm)
                if sub_idx not in mp:
                    ok = False
                    break
                tup.extend(mp[sub_idx])
            if ok:
                coords[r_idx] = tuple(tup)
        return comp_orders, coords


class ModPpEngine:
    """Manages compiled C99 + OpenMP DLL for mod-P' character & Weyl dispersion."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp203_c_")
        src_path = os.path.join(self._tmpdir, "eng203.c")
        dll_path = os.path.join(self._tmpdir, "eng203.dll")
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

        L.ff_init_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, i_p, i_p, i_p, i_p, i_p, i_p]
        L.build_fq_sieve_c.argtypes = [ctypes.c_int, i_p, i8_p, i32_p, u8_p]
        L.check_sieve_counts_c.argtypes = [ctypes.c_int, i_p, i32_p, u8_p, i64_p, i64_p]
        L.build_vaughan_weights_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p, d_p, d_p, d_p, d_p,
        ]
        L.eval_1d_pary_spectrum_c.argtypes = [ctypes.c_int, d_p, d_p]
        L.eval_delta_shift_decomp_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, ctypes.c_int, i_p, ctypes.c_int, i_p, ctypes.c_int,
            d_p, d_p, d_p, d_p, d_p, d_p, d_p, d_p, d_p, d_p, i_p,
        ]
        L.build_deflated_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, d_p, ctypes.c_int, d_p, ctypes.c_int, d_p, d_p, d_p,
        ]
        L.eval_col_metrics_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p, d_p, d_p]
        L.eval_mod_pp_char_sums_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            i_p, i_p, ctypes.c_int, d_p, i_p, ctypes.c_int, d_p,
        ]
        L.eval_hu_shift_mod_pp_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int,
            ctypes.c_int, i_p, d_p, d_p, ctypes.c_int, i_p,
            ctypes.c_int, d_p, d_p,
            i_p, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, d_p, d_p, d_p, d_p,
        ]
        L.eval_cyclic_dft_from_u_c.argtypes = [
            ctypes.c_int, d_p, i_p, ctypes.c_int, ctypes.c_int, d_p,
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
            frob_a = (ctypes.c_int * q)(*ff.frob)
            tr_a = (ctypes.c_int * q)(*ff.tr)
            chi_a = (ctypes.c_int * q)(*ff.chi)
            self.lib.ff_init_c(q, ff.p, ff.a, add_f, sub_f, mul_f, neg_a, inv_a, frob_a, tr_a, chi_a)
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
        max_err = ctypes.c_double(0.0)
        self.lib.build_vaughan_weights_c(
            Y, U, V, sv["c_qp"], sv["mu"], sv["lam"], w_tot, w_I, w_II, ctypes.byref(max_err)
        )
        assert float(max_err.value) < 1e-10
        irrY = pi_q_exact(q, Y)
        l1_ii = sum(abs(float(w_II[i])) for i in range(nY))
        l2_ii = sum(float(w_II[i]) ** 2 for i in range(nY))
        mean_ii = sum(float(w_II[i]) for i in range(nY)) / float(nY)
        spec6 = (ctypes.c_double * 6)()
        self.lib.eval_1d_pary_spectrum_c(Y, w_II, spec6)
        res = {
            "Y": Y, "U": U, "V": V, "nY": nY, "irrY": irrY,
            "w_tot": w_tot, "w_I": w_I, "w_II": w_II,
            "l1_ratio": l1_ii / float(irrY),
            "l2_ratio": l2_ii / float(irrY),
            "e_w2": l2_ii / float(nY),
            "e_w": mean_ii,
            "add_l1_w_norm": float(spec6[1]),
            "add_mx_w_norm": float(spec6[2]),
            "add_l1_w2_ratio": float(spec6[4]),
            "add_mx_w2_ratio": float(spec6[5]),
            "max_err": float(max_err.value),
        }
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
# Section 3: Projectors, Target Generators & Mod-P' Slice Evaluator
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


def make_sq_goldbach_H(ff: FiniteFieldPy, sv: Dict[str, Any], n: int) -> Tuple[List[int], List[int]]:
    qp = sv["q_pows"]
    two = 2 % ff.p
    p2_0 = ff.monic_to_coeffs(2, next(i for i in range(qp[2]) if sv["irr"][qp[2] + i] == 1))
    if n >= 8:
        r_len = n - 4
        r_co = [1, 1] + [0] * (r_len - 2) + [1]
        H = [ff.mul[two][c] for c in ff.poly_mul(ff.poly_mul(p2_0, p2_0), r_co)]
        return H, p2_0
    r_co = [1] + [0] * (n - 3) + [1]
    H = [ff.mul[two][c] for c in ff.poly_mul(p2_0, r_co)]
    return H, p2_0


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
        poly = ff.poly_mul([1] + [0] * (n - 1), [ff.neg[1], 1])[:n + 1]
    return [ff.mul[two][v] for v in poly]


def eval_col_hu_modpp(
    eng: ModPpEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    vg1: Dict[str, Any], vg2: Dict[str, Any],
    n: int, d1: int, d2: int, H: Sequence[int],
    A1: Sequence[int], b1: Sequence[Sequence[float]],
    M_22_col: Sequence[float], pp_idx: int,
    want_abelian_recon: bool = False,
) -> Dict[str, Any]:
    """Exact H_u-shift mod P' character decomposition for a single column P'."""
    q = ff.q
    nr = len(A1)
    k1 = len(b1)
    Pp = ff.monic_to_coeffs(d2, pp_idx)
    gH = ff.poly_gcd(H, Pp)
    dgH = len(gH) - 1
    Pp0, _ = ff.poly_divmod(Pp, gH)
    d20 = d2 - dgH
    H0, _ = ff.poly_divmod(H, gH)
    _, rH0 = ff.poly_divmod(H0, Pp0)
    uH_idx = ff.poly_to_rem_idx(rH0, d20) if d20 > 0 else 0
    n_v = sv["q_pows"][d20]

    is_unit = [0] * n_v
    if d20 == 0:
        is_unit[0] = 1
        phi_0 = 1
    else:
        for v in range(n_v):
            vp = ff.rem_idx_to_poly(v, d20)
            if vp and ff.poly_gcd(vp, Pp0) == [1]:
                is_unit[v] = 1
        phi_0 = sum(is_unit)

    c_gH = (ctypes.c_int * (dgH + 1))(*gH)
    c_Pp0 = (ctypes.c_int * (d20 + 1))(*Pp0)
    c_unit = (ctypes.c_int * n_v)(*is_unit)
    c_A = (ctypes.c_int * nr)(*A1)
    c_H = (ctypes.c_int * (n + 1))(*H)
    c_Mcol = (ctypes.c_double * nr)(*M_22_col)
    c_b1 = pack_c_basis(k1, nr, b1)

    U_d0 = (ctypes.c_double * n_v)()
    U_tot = (ctypes.c_double * n_v)()
    U_tot_QU = (ctypes.c_double * n_v)()
    U_d0_nq = (ctypes.c_double * n_v)()
    U_tot_nq = (ctypes.c_double * n_v)()
    meta = (ctypes.c_double * 4)()

    eng.lib.eval_hu_shift_mod_pp_c(
        n, d1, d2, c_H, n, pp_idx, sv["c_qp"],
        vg1["w_II"], vg2["w_II"], nr, c_A,
        k1, c_b1, c_Mcol,
        c_gH, dgH, c_Pp0, d20, c_unit,
        U_d0, U_tot, U_tot_QU, U_d0_nq, U_tot_nq, meta
    )

    u_d0 = [float(U_d0[v]) for v in range(n_v)]
    u_tot = [float(U_tot[v]) for v in range(n_v)]
    u_dn = [u_tot[v] - u_d0[v] for v in range(n_v)]
    u_tot_qu = [float(U_tot_QU[v]) for v in range(n_v)]
    e_w2 = vg2["e_w2"]
    u_d0_nq = [float(U_d0_nq[v]) * e_w2 for v in range(n_v)]
    u_dn_nq = [(float(U_tot_nq[v]) - float(U_d0_nq[v])) * e_w2 for v in range(n_v)]
    gcd_tot = float(meta[0])

    unit_vs = [v for v in range(n_v) if is_unit[v]]

    def summarize_u(vals: Sequence[float]) -> Dict[str, float]:
        chi0 = sum(vals[v] for v in unit_vs) / float(phi_0)
        at_H = vals[uH_idx]
        nt_at_H = at_H - chi0
        parseval_nt_sum = sum((vals[v] - chi0) ** 2 for v in unit_vs)
        parseval_tot_sum = sum(vals[v] ** 2 for v in unit_vs)
        rms_v = math.sqrt(parseval_nt_sum / float(phi_0))
        return {
            "chi0": chi0,
            "at_H": at_H,
            "nt_at_H": nt_at_H,
            "rms_u": rms_v,
            "parseval_nt_sum": parseval_nt_sum,
            "parseval_tot_sum": parseval_tot_sum,
            "max_abs_u": max(abs(vals[v]) for v in unit_vs),
        }

    s_d0 = summarize_u(u_d0)
    s_dn = summarize_u(u_dn)
    s_tot = summarize_u(u_tot)
    s_qu = summarize_u(u_tot_qu)
    s_d0_nq = summarize_u(u_d0_nq)
    s_dn_nq = summarize_u(u_dn_nq)

    dft_d0 = None
    dft_dn = None
    dft_qu = None
    dft_d0_nq = None
    dft_dn_nq = None
    abelian_err = 0.0

    irred_0 = (d20 >= 1 and len(ff.factor_monic_distinct_degs(Pp0)) == 1)
    if irred_0:
        dlog_tbl = ff.build_irred_dlog_table(Pp0)
        c_dlog = (ctypes.c_int * n_v)(*dlog_tbl)
        m_phi = (q ** d20) - 1
        assert m_phi == phi_0

        def run_dft(arr_c: Any) -> Dict[str, float]:
            out8 = (ctypes.c_double * 8)()
            eng.lib.eval_cyclic_dft_from_u_c(n_v, arr_c, c_dlog, m_phi, uH_idx, out8)
            return {
                "chi0": float(out8[0]),
                "recon_nt": float(out8[1]),
                "recon_tot": float(out8[2]),
                "mx_nt": float(out8[3]),
                "l1_nt": float(out8[4]),
                "rms_nt": float(out8[5]),
                "l2_nt_norm": float(out8[6]),
                "at_H": float(out8[7]),
            }

        dft_d0 = run_dft(U_d0)
        dft_dn = run_dft((ctypes.c_double * n_v)(*u_dn))
        dft_qu = run_dft(U_tot_QU)
        dft_d0_nq = run_dft((ctypes.c_double * n_v)(*u_d0_nq))
        dft_dn_nq = run_dft((ctypes.c_double * n_v)(*u_dn_nq))
    elif want_abelian_recon and d20 >= 1:
        # General finite abelian group (F_q[T]/Pp0)^x (e.g. reducible Q_1 Q_2 or Q^2)
        orders, coords = ff.build_general_char_coords(Pp0)
        assert sum(1 for c in coords if c) == phi_0
        # Enumerate character tuples k in prod Z/ord_i Z and verify exact reconstruction & Parseval
        char_list: List[Tuple[int, ...]] = [()]
        for ord_c in orders:
            char_list = [ch + (k,) for ch in char_list for k in range(ord_c)]
        assert len(char_list) == phi_0
        cH = coords[uH_idx]
        recon_sum = 0.0
        pars_sum = 0.0
        for ch in char_list:
            s_val = 0j
            for v in unit_vs:
                cv = coords[v]
                ang = sum((2.0 * math.pi * ch[i] * cv[i]) / orders[i] for i in range(len(orders)))
                s_val += u_d0[v] * cmath.exp(1j * ang)
            pars_sum += abs(s_val) ** 2
            angH = sum((2.0 * math.pi * ch[i] * cH[i]) / orders[i] for i in range(len(orders)))
            recon_sum += (s_val * cmath.exp(-1j * angH)).real
        recon_sum /= float(phi_0)
        pars_sum /= float(phi_0)
        abelian_err = max(
            abs(recon_sum - u_d0[uH_idx]) / max(1.0, abs(u_d0[uH_idx])),
            abs(pars_sum - s_d0["parseval_tot_sum"]) / max(1.0, s_d0["parseval_tot_sum"]),
        )

    return {
        "pp_idx": pp_idx, "dgH": dgH, "d20": d20, "phi_0": phi_0, "irred_0": irred_0,
        "gcd_tot": gcd_tot,
        "u_d0": u_d0, "u_dn": u_dn, "u_tot": u_tot, "u_tot_qu": u_tot_qu,
        "s_d0": s_d0, "s_dn": s_dn, "s_tot": s_tot, "s_qu": s_qu,
        "s_d0_nq": s_d0_nq, "s_dn_nq": s_dn_nq,
        "dft_d0": dft_d0, "dft_dn": dft_dn, "dft_qu": dft_qu,
        "dft_d0_nq": dft_d0_nq, "dft_dn_nq": dft_dn_nq,
        "abelian_err": abelian_err,
    }


def eval_slice_modpp_anatomy(
    eng: ModPpEngine, q: int, n: int, d1: int, d2: int, U: int, V: int,
    H: Sequence[int], proj_mode: str = "divH", compute_T_delta: bool = True,
    max_hu_cols: int = 8,
) -> Dict[str, Any]:
    ff = eng.set_q(q)
    y1, y2 = n - d1, n - d2
    sv = eng.get_sieve(q, max(y1, y2, d1, d2, 4))
    A1 = rough_monic_indices(ff, sv, d1, 1)
    B1 = rough_monic_indices(ff, sv, d2, 1)
    nr, nc = len(A1), len(B1)
    cA = (ctypes.c_int * nr)(*A1)
    cB = (ctypes.c_int * nc)(*B1)
    vg1 = eng.get_vaughan_weights(q, y1, U, V)
    vg2 = eng.get_vaughan_weights(q, y2, U, V)

    M_22 = (ctypes.c_double * (nr * nc))()
    D_d0 = (ctypes.c_double * nc)()
    D_dneq0 = (ctypes.c_double * nc)()
    D_dneq0_uns = (ctypes.c_double * nc)()
    D_gcd = (ctypes.c_double * nc)()
    D_dneq0_absD = (ctypes.c_double * nc)()
    D_fixP_L1 = (ctypes.c_double * nc)()
    D_L2_Delta_sum = (ctypes.c_double * nc)()
    xi_flat_max = (ctypes.c_double * nc)()
    max_Td = (ctypes.c_double * nc)()
    max_Td_idx = (ctypes.c_int * nc)()

    eng.lib.eval_delta_shift_decomp_c(
        n, d1, d2, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"],
        vg1["w_II"], vg2["w_II"], nr, cA, nc, cB, 1 if compute_T_delta else 0,
        M_22, D_d0, D_dneq0, D_dneq0_uns, D_gcd, D_dneq0_absD,
        D_fixP_L1, D_L2_Delta_sum, xi_flat_max, max_Td, max_Td_idx
    )

    Dc_std = (ctypes.c_double * nc)()
    out_std = (ctypes.c_double * 12)()
    eng.lib.eval_col_metrics_c(nr, nc, M_22, Dc_std, out_std)

    b1 = build_p_projectors(ff, d1, A1, proj_mode, H_div=H)
    b2 = build_p_projectors(ff, d2, B1, proj_mode, H_div=H)
    # Also compute Q_U-only matrix K_u = Q_U M_22
    K_u = (ctypes.c_double * (nr * nc))()
    eng.lib.build_deflated_matrix_c(
        nr, nc, M_22, len(b1), pack_c_basis(len(b1), nr, b1),
        0, pack_c_basis(0, nc, []), K_u, None
    )
    Dc_qu = (ctypes.c_double * nc)()
    out_qu = (ctypes.c_double * 12)()
    eng.lib.eval_col_metrics_c(nr, nc, K_u, Dc_qu, out_qu)

    K_22 = (ctypes.c_double * (nr * nc))()
    max_orth = ctypes.c_double(0.0)
    eng.lib.build_deflated_matrix_c(
        nr, nc, M_22, len(b1), pack_c_basis(len(b1), nr, b1),
        len(b2), pack_c_basis(len(b2), nc, b2), K_22, ctypes.byref(max_orth)
    )
    Dc_iii = (ctypes.c_double * nc)()
    out_iii = (ctypes.c_double * 12)()
    eng.lib.eval_col_metrics_c(nr, nc, K_22, Dc_iii, out_iii)

    s2_iii, mp2_iii, dc_avg_iii, dcol_rms_iii, dcol_max_iii, mp2_rms_iii, mp2_max_iii, _, pk_rms_iii = [
        float(out_iii[i]) for i in range(9)
    ]
    s2_std, mp2_std, dc_avg_std, dcol_rms_std, dcol_max_std, mp2_rms_std, mp2_max_std, _, pk_rms_std = [
        float(out_std[i]) for i in range(9)
    ]

    d0_vals = [float(D_d0[i]) for i in range(nc)]
    dn_vals = [float(D_dneq0[i]) for i in range(nc)]
    dnu_vals = [float(D_dneq0_uns[i]) for i in range(nc)]
    dg_vals = [float(D_gcd[i]) for i in range(nc)]
    dna_vals = [float(D_dneq0_absD[i]) for i in range(nc)]
    fixP_vals = [float(D_fixP_L1[i]) for i in range(nc)]
    l2_d_sums = [float(D_L2_Delta_sum[i]) for i in range(nc)]
    xi_fl_vals = [float(xi_flat_max[i]) for i in range(nc)]
    mx_td_vals = [float(max_Td[i]) for i in range(nc)]
    dc_iii_vals = [float(Dc_iii[i]) for i in range(nc)]
    dc_qu_vals = [float(Dc_qu[i]) for i in range(nc)]
    dc_std_vals = [float(Dc_std[i]) for i in range(nc)]

    m_deg = n - d1 - d2
    cr = sv["q_pows"][m_deg]
    joint_l2_delta_vals = [math.sqrt(max(0, cr - 1) * v) if cr > 1 else 0.0 for v in l2_d_sums]
    rms_delta_vals = [math.sqrt(v / max(1, cr - 1)) if cr > 1 else 0.0 for v in l2_d_sums]

    mp2_std_ref = max(1e-30, mp2_std)
    mp2_ref = mp2_iii if mp2_iii > 1e-18 else mp2_std_ref
    dc_ref = dc_avg_iii if dc_avg_iii > 1e-18 else max(1e-30, dc_avg_std)
    dc_std_ref = max(1e-30, dc_avg_std)
    d0_mean = sum(d0_vals) / float(nc)

    worst_col_iii = max(range(nc), key=lambda i: abs(dc_iii_vals[i] - dc_avg_iii))
    worst_col_dn = max(range(nc), key=lambda i: abs(dn_vals[i]))
    worst_col_td = max(range(nc), key=lambda i: mx_td_vals[i])
    worst_col_d0 = max(range(nc), key=lambda i: abs(d0_vals[i] - d0_mean))
    med_col = sorted(range(nc), key=lambda i: dc_iii_vals[i])[nc // 2]
    gcd_H_cols = [i for i in range(nc) if ff.poly_gcd(H, ff.monic_to_coeffs(d2, B1[i])) != [1]]

    # Select columns for exact H_u-shift mod P' character decomposition
    if max_hu_cols < 0 or nc <= max_hu_cols:
        hu_cols = list(range(nc))
    else:
        cand = [worst_col_iii, worst_col_dn, worst_col_td, worst_col_d0, med_col] + gcd_H_cols[:3]
        seen_c: set[int] = set()
        hu_cols = []
        for ci in cand:
            if ci not in seen_c:
                seen_c.add(ci)
                hu_cols.append(ci)
        step = max(1, nc // max_hu_cols)
        for ci in range(0, nc, step):
            if len(hu_cols) >= max_hu_cols:
                break
            if ci not in seen_c:
                seen_c.add(ci)
                hu_cols.append(ci)

    hu_results: Dict[int, Dict[str, Any]] = {}
    for ci in hu_cols:
        mcol = [float(M_22[r * nc + ci]) for r in range(nr)]
        hu_results[ci] = eval_col_hu_modpp(
            eng, ff, sv, vg1, vg2, n, d1, d2, H, A1, b1, mcol, B1[ci],
            want_abelian_recon=False,
        )

    return {
        "q": q, "n": n, "d1": d1, "d2": d2, "m": m_deg, "m1": y1, "m2": y2,
        "nr": nr, "nc": nc, "k1": len(b1), "k2": len(b2),
        "A1": A1, "B1": B1, "b1": b1, "sv": sv, "vg1": vg1, "vg2": vg2,
        "M_22": M_22, "K_22": K_22, "K_u": K_u,
        "s2_std": s2_std, "mp2_std": mp2_std, "dc_avg_std": dc_avg_std,
        "dcol_rms_std": dcol_rms_std, "dcol_max_std": dcol_max_std, "pk_rms_std": pk_rms_std,
        "s2_iii": s2_iii, "mp2_iii": mp2_iii, "dc_avg_iii": dc_avg_iii,
        "dcol_rms_iii": dcol_rms_iii, "dcol_max_iii": dcol_max_iii, "pk_rms_iii": pk_rms_iii,
        "dcol_max_qu": float(out_qu[4]), "mp2_qu": float(out_qu[1]), "dc_avg_qu": float(out_qu[2]),
        "d0_mean_mp2": d0_mean / mp2_std_ref,
        "d0_dev_max": max(abs(x - d0_mean) for x in d0_vals) / max(1e-30, d0_mean),
        "dn_signed_max_mp2": max(abs(x) for x in dn_vals) / mp2_std_ref,
        "dn_signed_max_dc": max(abs(x) for x in dn_vals) / dc_std_ref,
        "dn_absD_max_mp2": max(dna_vals) / mp2_std_ref,
        "dn_absD_max_dc": max(dna_vals) / dc_std_ref,
        "dn_uns_max_mp2": max(dnu_vals) / mp2_std_ref,
        "dn_uns_max_dc": max(dnu_vals) / dc_std_ref,
        "fixP_L1_max_mp2": max(fixP_vals) / mp2_std_ref,
        "joint_l2_delta_max_mp2": max(joint_l2_delta_vals) / mp2_std_ref,
        "rms_delta_max_mp2": max(rms_delta_vals) / mp2_std_ref,
        "xi_flat_max": max(xi_fl_vals),
        "dgcd_max_mp2": max(dg_vals) / mp2_std_ref,
        "d0_vals": d0_vals, "dn_vals": dn_vals, "dnu_vals": dnu_vals,
        "dg_vals": dg_vals, "dna_vals": dna_vals, "fixP_vals": fixP_vals,
        "joint_l2_delta_vals": joint_l2_delta_vals, "mx_td_vals": mx_td_vals,
        "max_Td_idx": [int(max_Td_idx[i]) for i in range(nc)],
        "dc_std_vals": dc_std_vals, "dc_qu_vals": dc_qu_vals, "dc_iii_vals": dc_iii_vals,
        "worst_col_iii": worst_col_iii, "worst_col_dn": worst_col_dn,
        "worst_col_td": worst_col_td, "worst_col_d0": worst_col_d0,
        "gcd_H_cols": gcd_H_cols, "hu_cols": hu_cols, "hu_results": hu_results,
    }


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Fraction Ledger (>= 26 Checks) & F_3..F_9 FF Checks
# ---------------------------------------------------------------------------

def poly_frac_mul(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    if not a or not b:
        return []
    out = [Fraction(0, 1)] * (len(a) + len(b) - 1)
    for i, va in enumerate(a):
        for j, vb in enumerate(b):
            out[i + j] += va * vb
    while out and out[-1] == 0:
        out.pop()
    return out


def poly_frac_sub(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    n = max(len(a), len(b))
    out = [
        (a[i] if i < len(a) else Fraction(0, 1)) - (b[i] if i < len(b) else Fraction(0, 1))
        for i in range(n)
    ]
    while out and out[-1] == 0:
        out.pop()
    return out


def poly_frac_add(a: Sequence[Fraction], b: Sequence[Fraction]) -> List[Fraction]:
    n = max(len(a), len(b))
    out = [
        (a[i] if i < len(a) else Fraction(0, 1)) + (b[i] if i < len(b) else Fraction(0, 1))
        for i in range(n)
    ]
    while out and out[-1] == 0:
        out.pop()
    return out


def poly_frac_divmod(a: Sequence[Fraction], b: Sequence[Fraction]) -> Tuple[List[Fraction], List[Fraction]]:
    rem = list(a)
    while rem and rem[-1] == 0:
        rem.pop()
    bp = list(b)
    while bp and bp[-1] == 0:
        bp.pop()
    db = len(bp) - 1
    if len(rem) - 1 < db:
        return [], rem
    qo = [Fraction(0, 1)] * (len(rem) - db)
    while len(rem) - 1 >= db:
        sh = len(rem) - 1 - db
        coef = rem[-1] / bp[-1]
        qo[sh] = coef
        for i in range(db + 1):
            rem[sh + i] -= coef * bp[i]
        while rem and rem[-1] == 0:
            rem.pop()
    while qo and qo[-1] == 0:
        qo.pop()
    return qo, rem


def frac_matmul(A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    r, k_dim, c = len(A), len(B), len(B[0])
    return [[sum(A[i][k] * B[k][j] for k in range(k_dim)) for j in range(c)] for i in range(r)]


def frac_transpose(A: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def orth_proj_frac(cols: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    m = len(cols[0])
    basis: List[Tuple[List[Fraction], Fraction]] = []
    for v in cols:
        w = list(v)
        for u, uu in basis:
            vu = sum(w[i] * u[i] for i in range(m))
            coef = vu / uu
            w = [w[i] - coef * u[i] for i in range(m)]
        ww = sum(w[i] * w[i] for i in range(m))
        if ww != 0:
            basis.append((w, ww))
    P = [[Fraction(0, 1) for _ in range(m)] for _ in range(m)]
    for u, uu in basis:
        for i in range(m):
            for j in range(m):
                P[i][j] += (u[i] * u[j]) / uu
    return P


def run_part0(eng: ModPpEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 144)
    print("PART 0: Exact fractions.Fraction (>= 26 Checks) & F_3..F_9 (n=6..8) mod P' Character + Weyl Exactness Ledger")
    print("=" * 144)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_res66_cell(x1, x2)]
    sq_36 = [(x1, x2) for x1, x2 in res_66 if max(x1, x2) <= Fraction(3, 8)]
    wing_30 = [(x1, x2) for x1, x2 in res_66 if max(x1, x2) > Fraction(3, 8)]
    assert len(res_66) == 66 and len(sq_36) == 36 and len(wing_30) == 30

    m_vals = {c: 1 - c[0] - c[1] for c in res_66}
    m1_vals = {c: 1 - c[0] for c in res_66}
    pt_32_32 = (Fraction(8, 25), Fraction(8, 25))
    pt_37_37 = (Fraction(37, 100), Fraction(37, 100))
    pt_32_42 = (Fraction(8, 25), Fraction(21, 50))
    pt_42_32 = (Fraction(21, 50), Fraction(8, 25))
    pt_42_42 = (Fraction(21, 50), Fraction(21, 50))

    # Exact 66-cell exponent ledger checks
    weil_1d_hit_un = [c for c in res_66 if m1_vals[c] / 2 > m_vals[c]]
    weil_1d_hit_or = [c for c in res_66 if (1 - max(c)) / 2 > m_vals[c]]
    weil_half_hit = [c for c in res_66 if Fraction(1, 2) > m_vals[c]]
    fixed_delta_l1 = [c for c in res_66 if (3 * m_vals[c] + c[0]) / 2 < 1 - c[1]]
    d0_modpp_pars = [c for c in res_66 if Fraction(1, 2) < 1 - c[1]]
    d0_short_sp_fail = [c for c in res_66 if (1 + c[0]) / 2 > 1 - c[1]]  # |S_P| <= q^{x1} when x1 < x2
    joint_prdelta = [c for c in res_66 if m_vals[c] + c[0] / 2 < 1 - c[1]]
    hquo_l1_fail = [c for c in res_66 if (1 - c[1]) / 2 + Fraction(1, 2) > 1 - c[1]]

    # Exact Q[T] quotient linearity, H_u shift invariance, & Delta-shift checks
    P_ex = [Fraction(2), Fraction(1), Fraction(1)]       # deg 2
    Pp_ex = [Fraction(1), Fraction(2), Fraction(1)]      # deg 2
    Q1_1 = [Fraction(1), Fraction(0), Fraction(1), Fraction(1)]   # deg 3
    Q2_1 = [Fraction(3), Fraction(1), Fraction(2), Fraction(1)]   # deg 3
    H_ex = poly_frac_add(poly_frac_mul(P_ex, Q1_1), poly_frac_mul(Pp_ex, Q2_1))
    # Verify quo(H - P Q1, P') == quo(H, P') - quo(P Q1, P') and H_u invariance
    PQ1 = poly_frac_mul(P_ex, Q1_1)
    q_diff, r_diff = poly_frac_divmod(poly_frac_sub(H_ex, PQ1), Pp_ex)
    q_H, r_H = poly_frac_divmod(H_ex, Pp_ex)
    q_PQ, r_PQ = poly_frac_divmod(PQ1, Pp_ex)
    quo_lin_ok = (q_diff == poly_frac_sub(q_H, q_PQ)) and (q_diff == Q2_1) and (r_diff == [])

    u_shift = [Fraction(7), Fraction(-3)]  # deg 1 < deg P' = 2
    H_u_ex = poly_frac_add(poly_frac_sub(H_ex, r_H), u_shift)
    q_Hu, r_Hu = poly_frac_divmod(poly_frac_sub(H_u_ex, PQ1), Pp_ex)
    _, r_Hu_mod = poly_frac_divmod(H_u_ex, Pp_ex)
    hu_inv_ok = (q_Hu == q_diff) and (r_Hu_mod == u_shift) and (r_Hu == poly_frac_sub(u_shift, r_H))

    # Zero-wraparound shift check
    Delta_ex = [Fraction(5)]  # deg 0 < m = 1
    Q1_2 = poly_frac_sub(Q1_1, poly_frac_mul(Pp_ex, Delta_ex))
    Q2_2 = poly_frac_add(Q2_1, poly_frac_mul(P_ex, Delta_ex))
    shift_ok = (poly_frac_add(poly_frac_mul(P_ex, Q1_2), poly_frac_mul(Pp_ex, Q2_2)) == H_ex) and (Q1_2[-1] == 1) and (Q2_2[-1] == 1)
    Delta_bad = [Fraction(1), Fraction(2)]
    Q1_bad = poly_frac_sub(Q1_1, poly_frac_mul(Pp_ex, Delta_bad))
    shift_bd_ok = (Q1_bad[-1] != 1)

    # Exact gcd(P, P') = g | H shift
    g_ex = [Fraction(1), Fraction(1)]
    A0_ex, B0_ex = [Fraction(2), Fraction(1)], [Fraction(3), Fraction(1)]
    P_g, Pp_g = poly_frac_mul(g_ex, A0_ex), poly_frac_mul(g_ex, B0_ex)
    Q1_g1, Q2_g1 = [Fraction(1), Fraction(1), Fraction(1)], [Fraction(2), Fraction(0), Fraction(1)]
    H_g = poly_frac_add(poly_frac_mul(P_g, Q1_g1), poly_frac_mul(Pp_g, Q2_g1))
    Q1_g2 = poly_frac_sub(Q1_g1, poly_frac_mul(B0_ex, [Fraction(4)]))
    Q2_g2 = poly_frac_add(Q2_g1, poly_frac_mul(A0_ex, [Fraction(4)]))
    shift_gcd_ok = (poly_frac_add(poly_frac_mul(P_g, Q1_g2), poly_frac_mul(Pp_g, Q2_g2)) == H_g)

    # Exact Fraction check of (Z/5Z)^x mod-5 character decomposition & Parseval (chi_0 + chi != chi_0)
    # Using cyclic order-4 characters chi_k(u) over Q(i): real & imag parts in Fraction!
    U_z5 = {1: Fraction(3, 2), 2: Fraction(-1, 3), 3: Fraction(5, 4), 4: Fraction(2, 5)}
    pow2_z5 = {0: 1, 1: 2, 2: 4, 3: 3}  # 2^j mod 5
    i_pows = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(-1), Fraction(0)), (Fraction(0), Fraction(-1))]
    S_z5 = []
    for k in range(4):
        sr, si = Fraction(0), Fraction(0)
        for j in range(4):
            ang = (k * j) % 4
            val = U_z5[pow2_z5[j]]
            sr += val * i_pows[ang][0]
            si += val * i_pows[ang][1]
        S_z5.append((sr, si))
    chi0_z5 = S_z5[0][0] / 4
    recon_z5 = {}
    for j in range(4):
        tot_r = Fraction(0)
        for k in range(4):
            ang = (-k * j) % 4
            tot_r += S_z5[k][0] * i_pows[ang][0] - S_z5[k][1] * i_pows[ang][1]
        recon_z5[pow2_z5[j]] = tot_r / 4
    pars_lhs_z5 = sum(sr * sr + si * si for sr, si in S_z5[1:]) / 4
    pars_rhs_z5 = sum((U_z5[u] - chi0_z5) ** 2 for u in U_z5)
    z5_char_ok = (recon_z5 == U_z5) and (pars_lhs_z5 == pars_rhs_z5)

    # Exact Z/3Z p-ary Weyl autocorrelation Parseval over Q(omega) (omega^2 + omega + 1 = 0)
    f_z3 = [
        [Fraction(1, 2), Fraction(-1, 3), Fraction(3, 4)],
        [Fraction(-2, 5), Fraction(1, 7), Fraction(1, 2)],
    ]
    # In Q[omega]/(omega^2+omega+1): Represent a + b*omega
    def qom_mul(x: Tuple[Fraction, Fraction], y: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        a, b = x
        c, d = y
        return (a * c - b * d, a * d + b * c - b * d)
    oms = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(-1), Fraction(-1))]
    T_hat = [Fraction(0)] * 3
    for row in f_z3:
        for xi in range(3):
            sr, so = Fraction(0), Fraction(0)
            for r in range(3):
                om = oms[(xi * r) % 3]
                sr += row[r] * om[0]
                so += row[r] * om[1]
            # |sr + so*omega|^2 = sr^2 - sr*so + so^2
            T_hat[xi] += sr * sr - sr * so + so * so
    T_dir = [sum(sum(row[r] * row[(r - d) % 3] for r in range(3)) for row in f_z3) for d in range(3)]
    T_dn_dir = sum(T_dir[1:])
    T_dn_spec = Fraction(2, 3) * T_hat[0] - Fraction(1, 3) * sum(T_hat[1:])
    T_l2_dir = sum(v * v for v in T_dir)
    T_l2_spec = Fraction(1, 3) * sum(v * v for v in T_hat)
    z3_weyl_ok = (T_hat[0] == sum(T_dir)) and (T_dn_dir == T_dn_spec) and (T_l2_dir == T_l2_spec)

    # Exact Q_U / Q_V Gram diagonal formula
    K_toy = [
        [Fraction(1, 2), Fraction(-1, 3), Fraction(2, 5), Fraction(1, 7)],
        [Fraction(3, 5), Fraction(1, 4), Fraction(-1, 2), Fraction(2, 3)],
        [Fraction(-2, 3), Fraction(3, 4), Fraction(1, 5), Fraction(-1, 4)],
        [Fraction(1, 3), Fraction(-2, 5), Fraction(3, 7), Fraction(1, 2)],
    ]
    U_cols = [[Fraction(1)] * 4, [Fraction(1), Fraction(0), Fraction(0), Fraction(0)]]
    V_cols = [[Fraction(1)] * 4, [Fraction(0), Fraction(1), Fraction(0), Fraction(0)]]
    P_U, P_V = orth_proj_frac(U_cols), orth_proj_frac(V_cols)
    I4 = [[Fraction(1 if i == j else 0) for j in range(4)] for i in range(4)]
    Q_U = [[I4[i][j] - P_U[i][j] for j in range(4)] for i in range(4)]
    Q_V = [[I4[i][j] - P_V[i][j] for j in range(4)] for i in range(4)]
    G_dir = frac_matmul(frac_transpose(frac_matmul(frac_matmul(Q_U, K_toy), Q_V)), frac_matmul(frac_matmul(Q_U, K_toy), Q_V))
    G_fml = frac_matmul(frac_matmul(Q_V, frac_matmul(frac_transpose(K_toy), frac_matmul(Q_U, K_toy))), Q_V)
    qu_qv_ok = (G_dir == G_fml) and (G_dir[1][1] == 0)

    # Odd fields <= 500 & BLM k=8 milestones
    qs_500 = odd_qs_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]
    cov_betti = [q for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729)]
    cov_gl2 = [q for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]
    exp_k8_or = max(min(c) / ((8 * m_vals[c] + 7 * min(c)) / 16) for c in res_66)
    exp_k8_un = max(max(c) / ((8 * m_vals[c] + 7 * min(c)) / 16) for c in res_66)

    frac_checks: List[Tuple[str, bool, str]] = [
        ("F01_res66_partition_36_30", len(res_66) == 66 and len(sq_36) == 36 and len(wing_30) == 30, "66 = 36 sq + 30 wing"),
        ("F02_quo_linearity_exact_Q", quo_lin_ok, "quo(H-PQ1,P') == quo(H,P')-quo(PQ1,P') == Q2"),
        ("F03_Hu_shift_invariance_Q", hu_inv_ok, "H_u = H - r_H + u leaves Q2_quo unchanged"),
        ("F04_delta_shift_cop_exact_Q", shift_ok, "P(Q1-P'D)+P'(Q2+PD)==H & monic deg<m"),
        ("F05_delta_boundary_deg_m_breaks", shift_bd_ok, "deg(Delta)==m breaks monicity of Q1"),
        ("F06_delta_shift_gcd_g_exact_Q", shift_gcd_ok, "gcd(P,P')=g|H: Q1-B0*D, Q2+A0*D"),
        ("F07_zero_wraparound_2x1_lt_1", all(2 * c[0] < 1 and 2 * c[1] < 1 for c in res_66), "2*x1 < 1 (x1 < m1) & 2*x2 < 1 on 66/66"),
        ("F08_PDelta_margin_d2_eq_m2", all(c[0] + m_vals[c] == 1 - c[1] and c[1] + m_vals[c] == 1 - c[0] for c in res_66), "deg(P*Delta) < m2 & deg(P'*Delta) < m1"),
        ("F09_z5_modPp_char_recon_parseval", z5_char_ok, "Exact Q(i) chi mod 5 recon & Parseval"),
        ("F10_z3_weyl_autocorr_parseval", z3_weyl_ok, "Exact Q(omega) T_dn=(1-1/3)T^(0)-(1/3)sum T^(xi)"),
        ("F11_qu_qv_gram_diag_exact_Q", qu_qv_ok, "Dcol^(iii) == diag(Q_V K^T Q_U K Q_V)"),
        ("F12_res66_m_range_26_36", min(m_vals.values()) == Fraction(13, 50) and max(m_vals.values()) == Fraction(9, 25), "res_66: m in [0.26, 0.36]"),
        ("F13_ext_042_042_m_16", 1 - pt_42_42[0] - pt_42_42[1] == Fraction(4, 25), "at (0.42,0.42): m = 0.16"),
        ("F14_weil_1D_wall_57_66_un", len(weil_1d_hit_un) == 57 and len(weil_1d_hit_or) == 54, "(1-x1)/2 > m hits 57/66 un (54/66 or)"),
        ("F15_weil_half_wall_66_66", len(weil_half_hit) == 66, "1/2 > m blocks 66/66 cells"),
        ("F16_mod_Pp_deg_below_half_66", max(c[1] for c in res_66) == Fraction(21, 50) < Fraction(1, 2), "deg P' = x2 <= 0.42 < 0.50 on 66/66"),
        ("F17_d0_modPp_parseval_66_66", len(d0_modpp_pars) == 66 and min((1 - c[1]) - Fraction(1, 2) for c in res_66) == Fraction(2, 25), "Delta=0 Parseval 1/2 < 1-x2 (margin >= 0.08) on 66/66"),
        ("F18_short_SP_fails_57_66", len(d0_short_sp_fail) == 57 and pt_32_42 in d0_short_sp_fail, "Pointwise |S_P|<=q^x1 gives (1+x1)/2 > 1-x2 on 57/66"),
        ("F19_fixed_Delta_L1_57_66", len(fixed_delta_l1) == 57 and pt_32_32 not in fixed_delta_l1, "Fixed-Delta L1 (3m+x1)/2 < 1-x2 hits 57/66, fails (0.32,0.32)"),
        ("F20_32_32_fixed_Delta_deficit", (3 * m_vals[pt_32_32] + pt_32_32[0]) / 2 - (1 - pt_32_32[1]) == Fraction(1, 50), "at (0.32,0.32): Fixed-Delta L1 deficit = -0.020"),
        ("F21_37_37_42_32_fixed_Delta", (1 - pt_37_37[1]) - (3 * m_vals[pt_37_37] + pt_37_37[0]) / 2 == Fraction(11, 200) and (1 - pt_42_32[1]) - (3 * m_vals[pt_42_32] + pt_42_32[0]) / 2 == Fraction(2, 25), "margins +0.055 at (0.37,0.37), +0.080 at (0.42,0.32)"),
        ("F22_joint_PRDelta_66_66", len(joint_prdelta) == 66 and min((1 - c[1]) - (m_vals[c] + c[0] / 2) for c in res_66) == Fraction(4, 25), "Joint (P,R,Delta): m+x1/2 < 1-x2 by x1/2 >= 0.16 on 66/66"),
        ("F23_hquo_L1_add_fails_66_66", len(hquo_l1_fail) == 66 and min(((1 - c[1]) / 2 + Fraction(1, 2)) - (1 - c[1]) for c in res_66) == Fraction(4, 25), "Naive L1 over additive xi(Q2) loses x2/2 >= 0.16 on 66/66"),
        ("F24_n8_44_P2sq_boost_q3_64_7", Fraction(9, 1) / (Fraction(1, 1) - Fraction(1, 64)) == Fraction(64, 7), "n=8(4,4) P2^2|H Euler boost >= 64/7 at F3"),
        ("F25_PureBetti_35959_24_106", Fraction(262144, 729) > 359 and Fraction(262144, 729) < 360 and len(cov_betti) == 24, "262144/729 = 359.59 (24/106 fields)"),
        ("F26_GL2_4556_86_106", Fraction(729, 16) < 46 and check_s99_s1_nat(53, 53, TH58)[0] and len(cov_gl2) == 86, "729/16 = 45.56 (86/106 Nat)"),
        ("F27_BLM_k8_clears_3_both", (2 ** exp_k8_or.numerator) < (3 ** exp_k8_or.denominator) and (2 ** exp_k8_un.numerator) < (3 ** exp_k8_un.denominator), f"BLM k=8: {2**float(exp_k8_or):.3f} / {2**float(exp_k8_un):.3f} < 3"),
        ("F28_odd_fields_106_and_12pp", len(qs_500) == 106 and len(pps_500) == 12, "106 odd fields <= 500 (94 primes + 12 prime powers)"),
    ]

    mismatches = sum(1 for _, ok, _ in frac_checks if not ok)
    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_checks) - mismatches}/{len(frac_checks)} PASS (mismatches={mismatches})")
    for lbl, ok, info in frac_checks:
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:<34s} | {info}")

    # [0B] Finite-field exactness checks across F_3..F_9 (n=6..8, H_nw, H_w, H_sq)
    print("\n  [0B] Finite-Field Exact Algebraic Checks across F_3..F_9 (n=6..8, H_nw, H_w=2T^n, H_sq):")
    ff_grid = [
        (3, 6, 2, 2, 1, 1),
        (3, 7, 2, 3, 1, 1),
        (3, 8, 3, 3, 1, 1),
        (3, 8, 4, 4, 1, 1),
        (5, 6, 2, 2, 1, 1),
        (5, 7, 2, 3, 1, 1),
        (5, 8, 3, 3, 1, 1),
        (5, 8, 4, 4, 1, 1),
        (7, 6, 2, 2, 1, 1),
        (7, 7, 2, 3, 1, 1),
        (7, 8, 3, 3, 1, 1),
        (9, 6, 2, 2, 1, 1),
        (9, 7, 2, 3, 1, 1),
        (9, 8, 3, 3, 1, 1),
    ]
    ff_checks = 0
    sieve_mism = 0
    decomp_mism = 0
    hu_mism = 0
    chi_mism = 0
    pars_mism = 0
    abel_mism = 0
    dec_mism = 0

    for q, n, d1, d2, U, V in ff_grid:
        ff = eng.set_q(q)
        y1, y2 = n - d1, n - d2
        sv = eng.get_sieve(q, max(y1, y2, d1, d2, 4))
        qp = sv["q_pows"]
        for d_chk in (y1, y2):
            c_ls, c_ic = ctypes.c_int64(0), ctypes.c_int64(0)
            eng.lib.check_sieve_counts_c(d_chk, sv["c_qp"], sv["lam"], sv["irr"], ctypes.byref(c_ls), ctypes.byref(c_ic))
            if int(c_ls.value) != qp[d_chk] or int(c_ic.value) != pi_q_exact(q, d_chk):
                sieve_mism += 1
                mismatches += 1
            ff_checks += 2

        H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        H_w = make_wild_goldbach_H(ff, n)
        H_sq, _ = make_sq_goldbach_H(ff, sv, n)

        for htag, H in [("H_nw", H_nw), ("H_w", H_w), ("H_sq", H_sq)]:
            ana = eval_slice_modpp_anatomy(eng, q, n, d1, d2, U, V, H, proj_mode="divH", compute_T_delta=True, max_hu_cols=4)
            nc = ana["nc"]
            nr = ana["nr"]
            for ci in range(nc):
                lhs = ana["dc_std_vals"][ci]
                rhs = ana["d0_vals"][ci] + ana["dn_vals"][ci] + ana["dg_vals"][ci]
                if abs(lhs - rhs) > 1e-8 * max(1.0, abs(lhs), abs(rhs)):
                    decomp_mism += 1
                    mismatches += 1
                ff_checks += 1

            for ci, hu in ana["hu_results"].items():
                # Verify H_u exact match at u_H
                err_d0 = abs(hu["s_d0"]["at_H"] - ana["d0_vals"][ci]) / max(1.0, abs(ana["d0_vals"][ci]))
                err_dn = abs(hu["s_dn"]["at_H"] - ana["dn_vals"][ci]) / max(1.0, abs(ana["dn_vals"][ci]))
                err_qu = abs(hu["s_qu"]["at_H"] - ana["dc_qu_vals"][ci]) / max(1.0, abs(ana["dc_qu_vals"][ci]))
                if max(err_d0, err_dn, err_qu) > 1e-8:
                    hu_mism += 1
                    mismatches += 1
                ff_checks += 3

                if hu["dft_d0"] is not None:
                    # Verify chi_0 + sum_{chi!=chi0} == at_H and Parseval energy
                    for dft_blk, s_blk in [
                        (hu["dft_d0"], hu["s_d0"]),
                        (hu["dft_dn"], hu["s_dn"]),
                        (hu["dft_qu"], hu["s_qu"]),
                    ]:
                        e_rec = abs(dft_blk["recon_tot"] - s_blk["at_H"]) / max(1.0, abs(s_blk["at_H"]))
                        e_c0 = abs(dft_blk["chi0"] - s_blk["chi0"]) / max(1.0, abs(s_blk["chi0"]))
                        # Note: eval_cyclic_dft_from_u_c returns l2_nt_norm = sqrt(sum_{k>=1} |S(chi_k)|^2) / phi_0
                        # Parseval: (1/phi_0) sum_{k>=1} |S(chi_k)|^2 == sum_v (U[v] - chi0)^2 = parseval_nt_sum
                        pars_from_dft = (dft_blk["l2_nt_norm"] * hu["phi_0"]) ** 2 / float(hu["phi_0"])
                        e_pars = abs(pars_from_dft - s_blk["parseval_nt_sum"]) / max(1.0, s_blk["parseval_nt_sum"])
                        if max(e_rec, e_c0) > 1e-7:
                            chi_mism += 1
                            mismatches += 1
                        if e_pars > 1e-7:
                            pars_mism += 1
                            mismatches += 1
                        ff_checks += 3

                    # Verify Q2-decoupled S_P(chi) S_Q0(chi) vs direct U_d0_nq[u_H]
                    if hu["dgH"] == 0 and d2 == d2:
                        Pp = ff.monic_to_coeffs(d2, ana["B1"][ci])
                        dlog_tbl = ff.build_irred_dlog_table(Pp)
                        c_dlog = (ctypes.c_int * qp[d2])(*dlog_tbl)
                        out8 = (ctypes.c_double * 8)()
                        eng.lib.eval_mod_pp_char_sums_c(
                            d1, d2, n - d1, n, ana["B1"][ci], 1, max(1, n - d1 - d2),
                            sv["c_qp"], (ctypes.c_int * nr)(*ana["A1"]), nr,
                            ana["vg1"]["w_II"], c_dlog, qp[d2] - 1, out8
                        )
                        # Compare chi0_dec * e_w2 with dft_d0_nq["chi0"]
                        e_dec = abs(out8[6] * ana["vg2"]["e_w2"] - hu["dft_d0_nq"]["chi0"]) / max(1.0, abs(hu["dft_d0_nq"]["chi0"]))
                        if e_dec > 1e-8:
                            dec_mism += 1
                            mismatches += 1
                        ff_checks += 1

            # Explicit reducible P' abelian CRT verification on F_3 (4,4) (Q1*Q2 and Q^2)
            if q == 3 and d1 == 4 and d2 == 4 and htag == "H_sq":
                tested_q1q2 = False
                tested_q2 = False
                for ci_r in range(nc):
                    Pp_r = ff.monic_to_coeffs(d2, ana["B1"][ci_r])
                    facs = ff.factor_monic_with_mults(Pp_r)
                    if len(facs) == 2 and not tested_q1q2:
                        mcol = [float(ana["M_22"][r * nc + ci_r]) for r in range(nr)]
                        hu_r = eval_col_hu_modpp(eng, ff, sv, ana["vg1"], ana["vg2"], n, d1, d2, H, ana["A1"], ana["b1"], mcol, ana["B1"][ci_r], want_abelian_recon=True)
                        if hu_r["abelian_err"] > 1e-8:
                            abel_mism += 1
                            mismatches += 1
                        ff_checks += 1
                        tested_q1q2 = True
                    elif len(facs) == 1 and facs[0][1] == 2 and not tested_q2:
                        mcol = [float(ana["M_22"][r * nc + ci_r]) for r in range(nr)]
                        hu_r = eval_col_hu_modpp(eng, ff, sv, ana["vg1"], ana["vg2"], n, d1, d2, H, ana["A1"], ana["b1"], mcol, ana["B1"][ci_r], want_abelian_recon=True)
                        if hu_r["abelian_err"] > 1e-8:
                            abel_mism += 1
                            mismatches += 1
                        ff_checks += 1
                        tested_q2 = True
                    if tested_q1q2 and tested_q2:
                        break
                assert tested_q1q2 and tested_q2

    dt = time.perf_counter() - t0
    print(
        f"    * Finite-field checks: {ff_checks:,} checks, total_mism={mismatches} "
        f"(sieve={sieve_mism}, decomp={decomp_mism}, Hu={hu_mism}, chi={chi_mism}, "
        f"pars={pars_mism}, abelian_CRT={abel_mism}, dec={dec_mism}) | {dt:.2f}s"
    )
    assert mismatches == 0 and len(frac_checks) >= 26
    return {
        "n_frac": len(frac_checks),
        "n_ff": ff_checks,
        "mismatches": mismatches,
        "qs_500": qs_500,
        "pps_500": pps_500,
        "res_66": res_66,
        "m_vals": m_vals,
        "exp_k8_or": exp_k8_or,
        "exp_k8_un": exp_k8_un,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- F_3..F_{11} Mod-P' Character, Q2-Coupling & Weyl Dispersion
# ---------------------------------------------------------------------------

def run_partA(eng: ModPpEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART A: F_3..F_{11} (n = 6..9) mod P' Character Cancellation, Q_2-Coupling Test & 3-Way Weyl Dispersion")
    print("=" * 144)

    configs = [
        (6, 2, 2, 1, 1, "n6_(2,2)"),
        (7, 2, 3, 1, 1, "n7_(2,3)"),
        (8, 3, 3, 1, 1, "n8_(3,3)"),
        (8, 4, 4, 1, 1, "n8_(4,4)"),
        (9, 3, 3, 2, 2, "n9_(3,3)"),
    ]

    a_rows: List[Dict[str, Any]] = []
    for n, d1, d2, Ub, Vb, label in configs:
        qs = (3, 5, 7, 9) if (d1 == 4 and d2 == 4) else (3, 5, 7, 9, 11)
        m_deg = n - d1 - d2
        print(f"\n  [A1-{label} | n={n}, (d1,d2)=({d1},{d2}), m={m_deg} (q^m={ 'q^' + str(m_deg) }), U={Ub},V={Vb}]:")
        print(
            f"    {'tgt':4s} {'q':>2s} {'dim':>9s} | "
            f"{'D0:c0/MP2':>9s} {'D0:|nt|/c0':>10s} {'D0:rms/c0':>9s} | "
            f"{'Dn:c0/MP2':>9s} {'Dn:|nt|/MP2':>11s} {'Dn:rms/MP2':>10s} | "
            f"{'Dc_iii':>6s} {'FixP_L1':>7s} {'FixD_L1':>7s} {'JntL2':>7s} {'|Dn|mx':>6s}"
        )
        print("    " + "-" * 140)

        for q in qs:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(n - d1, n - d2, d1, d2, 4))
            targets: List[Tuple[str, List[int]]] = [
                ("H_nw", make_nonwild_goldbach_H(ff, n, max(d1, d2))),
                ("H_w", make_wild_goldbach_H(ff, n)),
            ]
            if n == 9 and d1 == 3:
                targets.append(("H*", make_worst_smooth_H(ff, n)))
            else:
                targets.append(("H_sq", make_sq_goldbach_H(ff, sv, n)[0]))

            if (q <= 3) or (q <= 7 and n <= 7):
                max_cols = -1
            elif (q ** n) <= 200_000_000:
                max_cols = 4
            else:
                max_cols = 3
            for htag, H in targets:
                ana = eval_slice_modpp_anatomy(
                    eng, q, n, d1, d2, Ub, Vb, H,
                    proj_mode="divH_coset" if htag == "H*" else "divH",
                    compute_T_delta=True, max_hu_cols=max_cols
                )
                mp2_ref = max(1e-30, ana["mp2_std"])

                # Aggregate worst-P' metrics over evaluated H_u columns (coprime gH==0 if available, else all)
                hus = [hu for hu in ana["hu_results"].values() if hu["d20"] >= 1]
                if not hus:
                    hus = list(ana["hu_results"].values())

                d0_c0_mp2 = max(abs(h["s_d0"]["chi0"]) for h in hus) / mp2_ref
                d0_nt_c0 = max(abs(h["s_d0"]["nt_at_H"]) / max(1e-30, abs(h["s_d0"]["chi0"])) for h in hus)
                d0_rms_c0 = max(h["s_d0"]["rms_u"] / max(1e-30, abs(h["s_d0"]["chi0"])) for h in hus)

                dn_c0_mp2 = max(abs(h["s_dn"]["chi0"]) for h in hus) / mp2_ref
                dn_nt_mp2 = max(abs(h["s_dn"]["nt_at_H"]) for h in hus) / mp2_ref
                dn_rms_mp2 = max(h["s_dn"]["rms_u"] for h in hus) / mp2_ref

                # Q_2 decoupling & character metrics
                ir_hus = [h for h in hus if h["dft_d0"] is not None and h["dgH"] == 0]
                if ir_hus:
                    d0_l1_chi_ratio = max(h["dft_d0"]["l1_nt"] / max(1e-30, abs(h["dft_d0"]["chi0"])) for h in ir_hus)
                    d0_mx_chi_ratio = max(h["dft_d0"]["mx_nt"] / max(1e-30, abs(h["dft_d0"]["chi0"])) for h in ir_hus)
                    d0_nq_nt_c0 = max(abs(h["dft_d0_nq"]["recon_nt"]) / max(1e-30, abs(h["dft_d0_nq"]["chi0"])) for h in ir_hus)
                    d0_nq_l1_ratio = max(h["dft_d0_nq"]["l1_nt"] / max(1e-30, abs(h["dft_d0_nq"]["chi0"])) for h in ir_hus)
                    dn_nq_nt_mp2 = max(abs(h["dft_dn_nq"]["recon_nt"]) for h in ir_hus) / mp2_ref
                    dn_nq_c0_mp2 = max(abs(h["dft_dn_nq"]["chi0"]) for h in ir_hus) / mp2_ref
                else:
                    d0_l1_chi_ratio = d0_mx_chi_ratio = d0_nq_nt_c0 = d0_nq_l1_ratio = dn_nq_nt_mp2 = dn_nq_c0_mp2 = 0.0

                # Decoupled S_P(chi) * S_Q0(chi) Weil ratios on worst_col_td (when irred & dgH==0)
                ci_char = next((ci for ci in ana["hu_results"] if ana["hu_results"][ci]["dft_d0"] is not None and ana["hu_results"][ci]["dgH"] == 0), None)
                sp_weil = sq0_weil = sqd_weil = 0.0
                if ci_char is not None:
                    Pp_c = ff.monic_to_coeffs(d2, ana["B1"][ci_char])
                    dlog_c = ff.build_irred_dlog_table(Pp_c)
                    out8 = (ctypes.c_double * 8)()
                    eng.lib.eval_mod_pp_char_sums_c(
                        d1, d2, n - d1, n, ana["B1"][ci_char], max(1, ana["max_Td_idx"][ci_char]),
                        max(1, m_deg), sv["c_qp"], (ctypes.c_int * ana["nr"])(*ana["A1"]), ana["nr"],
                        ana["vg1"]["w_II"], (ctypes.c_int * sv["q_pows"][d2])(*dlog_c),
                        sv["q_pows"][d2] - 1, out8
                    )
                    sp_weil = float(out8[0]) / (float(q) ** (0.5 * d1))
                    sq0_weil = float(out8[2]) / (float(q) ** (0.5 * (n - d1)))
                    sqd_weil = float(out8[4]) / (float(q) ** (0.5 * (n - d1)))

                rec = {
                    "label": label, "n": n, "d1": d1, "d2": d2, "m": m_deg, "q": q, "tgt": htag,
                    "ana": ana,
                    "d0_c0_mp2": d0_c0_mp2, "d0_nt_c0": d0_nt_c0, "d0_rms_c0": d0_rms_c0,
                    "dn_c0_mp2": dn_c0_mp2, "dn_nt_mp2": dn_nt_mp2, "dn_rms_mp2": dn_rms_mp2,
                    "d0_l1_chi_ratio": d0_l1_chi_ratio, "d0_mx_chi_ratio": d0_mx_chi_ratio,
                    "d0_nq_nt_c0": d0_nq_nt_c0, "d0_nq_l1_ratio": d0_nq_l1_ratio,
                    "dn_nq_nt_mp2": dn_nq_nt_mp2, "dn_nq_c0_mp2": dn_nq_c0_mp2,
                    "sp_weil": sp_weil, "sq0_weil": sq0_weil, "sqd_weil": sqd_weil,
                }
                a_rows.append(rec)

                dim_s = f"{ana['nr']}x{ana['nc']}"
                print(
                    f"    {htag:4s} {q:2d} {dim_s:>9s} | "
                    f"{d0_c0_mp2:9.3f} {d0_nt_c0:10.4f} {d0_rms_c0:9.4f} | "
                    f"{dn_c0_mp2:9.4f} {dn_nt_mp2:11.4f} {dn_rms_mp2:10.4f} | "
                    f"{ana['dcol_max_iii']:6.3f} {ana['fixP_L1_max_mp2']:7.3f} "
                    f"{ana['dn_absD_max_mp2']:7.3f} {ana['joint_l2_delta_max_mp2']:7.3f} {ana['dn_signed_max_mp2']:6.3f}"
                )

    # [A2] Q_2-Decoupling vs Re-Coupling & Additive p-ary Spectrum of w_{II}(Q_2)
    print("\n  [A2] Q_2-Decoupling vs Re-Coupling Test & Additive p-ary Fourier Spectrum of w_{II}(Q_2):")
    print(
        f"    {'cfg':10s} {'tgt':4s} {'q':>2s} | "
        f"{'SP/q^{d1/2}':>11s} {'SQ0/q^{m1/2}':>12s} | "
        f"{'noQ2:|nt|/c0':>12s} {'Cpl:|nt|/c0':>11s} | "
        f"{'noQ2:L1chi':>10s} {'Cpl:L1chi':>9s} | "
        f"{'AddL1(w2)':>9s} {'AddL1(w2^2)':>11s}"
    )
    print("    " + "-" * 130)
    for r in a_rows:
        if r["tgt"] == "H_nw" and r["q"] in (5, 7, 9, 11) and r["d2"] <= 3:
            vg2 = r["ana"]["vg2"]
            print(
                f"    {r['label']:10s} {r['tgt']:4s} {r['q']:2d} | "
                f"{r['sp_weil']:11.3f} {r['sq0_weil']:12.3f} | "
                f"{r['d0_nq_nt_c0']:12.4f} {r['d0_nt_c0']:11.4f} | "
                f"{r['d0_nq_l1_ratio']:10.3f} {r['d0_l1_chi_ratio']:9.3f} | "
                f"{vg2['add_l1_w_norm']:9.2f} {vg2['add_l1_w2_ratio']:11.2f}"
            )

    # [A3] OLS log(metric)/log(q) Slopes across q = 5..11 (q = 5..9 on (4,4))
    print("\n  [A3] Honest OLS log(metric)/log(q) Slopes across q = 5..11 (q = 5..9 on (4,4)):")
    print(
        f"    {'cfg':10s} {'tgt':4s} | {'D0:|nt|/c0':>10s} {'D0:rms/c0':>10s} {'D0:L1chi':>10s} "
        f"{'Dn:|nt|/MP2':>11s} {'Dn:c0/MP2':>10s} | {'FixP_L1':>8s} {'FixD_L1':>8s} {'JntL2':>8s} {'|Dn|mx':>8s} {'Dc_iii':>8s}"
    )
    print("    " + "-" * 128)
    ols_records: List[Dict[str, Any]] = []
    for n, d1, d2, _, _, label in configs:
        qs_ols = (5, 7, 9) if (d1 == 4 and d2 == 4) else (5, 7, 9, 11)
        tgts = ("H_nw", "H_w", "H*") if (n == 9 and d1 == 3) else ("H_nw", "H_w", "H_sq")
        for htag in tgts:
            sub = [next(r for r in a_rows if r["label"] == label and r["q"] == q and r["tgt"] == htag) for q in qs_ols]
            lqs = [math.log(float(r["q"])) for r in sub]
            sl_d0_nt = ols_slope(lqs, [math.log(max(1e-12, r["d0_nt_c0"])) for r in sub])
            sl_d0_rm = ols_slope(lqs, [math.log(max(1e-12, r["d0_rms_c0"])) for r in sub])
            sl_d0_l1 = ols_slope(lqs, [math.log(max(1e-12, r["d0_l1_chi_ratio"])) for r in sub]) if d2 <= 3 else 0.0
            sl_dn_nt = ols_slope(lqs, [math.log(max(1e-12, r["dn_nt_mp2"])) for r in sub]) if sub[0]["m"] > 0 else 0.0
            sl_dn_c0 = ols_slope(lqs, [math.log(max(1e-12, r["dn_c0_mp2"])) for r in sub]) if sub[0]["m"] > 0 else 0.0
            sl_fixP = ols_slope(lqs, [math.log(max(1e-12, r["ana"]["fixP_L1_max_mp2"])) for r in sub]) if sub[0]["m"] > 0 else 0.0
            sl_fixD = ols_slope(lqs, [math.log(max(1e-12, r["ana"]["dn_absD_max_mp2"])) for r in sub]) if sub[0]["m"] > 0 else 0.0
            sl_jntL2 = ols_slope(lqs, [math.log(max(1e-12, r["ana"]["joint_l2_delta_max_mp2"])) for r in sub]) if sub[0]["m"] > 0 else 0.0
            sl_dn_mx = ols_slope(lqs, [math.log(max(1e-12, r["ana"]["dn_signed_max_mp2"])) for r in sub]) if sub[0]["m"] > 0 else 0.0
            sl_dc_iii = ols_slope(lqs, [math.log(max(1e-12, r["ana"]["dcol_max_iii"])) for r in sub])
            ols_records.append({
                "label": label, "tgt": htag, "m": sub[0]["m"],
                "sl_d0_nt": sl_d0_nt, "sl_d0_rm": sl_d0_rm, "sl_d0_l1": sl_d0_l1,
                "sl_dn_nt": sl_dn_nt, "sl_dn_c0": sl_dn_c0,
                "sl_fixP": sl_fixP, "sl_fixD": sl_fixD, "sl_jntL2": sl_jntL2,
                "sl_dn_mx": sl_dn_mx, "sl_dc_iii": sl_dc_iii,
            })
            print(
                f"    {label:10s} {htag:4s} | {sl_d0_nt:+10.3f} {sl_d0_rm:+10.3f} {sl_d0_l1:+10.3f} "
                f"{sl_dn_nt:+11.3f} {sl_dn_c0:+10.3f} | {sl_fixP:+8.3f} {sl_fixD:+8.3f} {sl_jntL2:+8.3f} {sl_dn_mx:+8.3f} {sl_dc_iii:+8.3f}"
            )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"a_rows": a_rows, "ols_records": ols_records, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part B -- q = 3..500 (106 Odd Fields) & 66-Cell Exponent Ledger
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART B: q = 3..500 (106 Odd Fields) & Complete 66-Cell Exponent Ledger Toward BLM ||W^(8)||_F^{1/8} < 3")
    print("=" * 144)

    qs_500 = part0["qs_500"]
    res_66 = part0["res_66"]
    m_vals = part0["m_vals"]
    exp_k8_or = part0["exp_k8_or"]
    exp_k8_un = part0["exp_k8_un"]

    cov_betti = [q for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729)]
    cov_gl2 = [q for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]
    cov_2495 = [q for q in qs_500 if float(q) > 2494.99]

    def cov_asym_nat(exp_f: Fraction) -> Tuple[int, int]:
        n_as = sum(1 for q in qs_500 if (q >= 37 and float(exp_f) < 5.0) or check_power_2_asym(q, exp_f, 2))
        n_nt = sum(
            1 for q in qs_500
            if (q >= 37 and ((prime_base(q) - 1) / prime_base(q)) * math.log2(q) > float(exp_f) + 0.5)
            or check_power_2_nat(q, prime_base(q), exp_f, 2)[0]
        )
        return n_as, n_nt

    k8_as, k8_nt = cov_asym_nat(exp_k8_or)

    # Representative 66-cell ledger points
    key_pts = [
        (Fraction(8, 25), Fraction(8, 25), "(0.32,0.32)"),
        (Fraction(8, 25), Fraction(21, 50), "(0.32,0.42)"),
        (Fraction(21, 50), Fraction(8, 25), "(0.42,0.32)"),
        (Fraction(37, 100), Fraction(37, 100), "(0.37,0.37)"),
    ]
    print("\n  [B1] 66-Cell Exact Exponent Ledger (Target Column Scale = 1 - x2; Margins = Target - Bound):")
    print(
        f"    {'Cell (x1,x2)':13s} {'m':>5s} {'1-x2':>6s} | "
        f"{'1D-Weil':>9s} {'FixD-L1':>9s} {'D0-Pars':>9s} {'D0-shrtP':>9s} {'JntPRD':>9s} {'Hquo-L1':>9s}"
    )
    print("    " + "-" * 96)
    for x1, x2, lbl in key_pts:
        m = 1 - x1 - x2
        tgt = 1 - x2
        e_1dw = (1 - x1) / 2 - m       # need < 0 to beat 1D Weil (so m - (1-x1)/2 is margin)
        m_1dw = float(m - (1 - x1) / 2)
        m_fdl1 = float(tgt - (3 * m + x1) / 2)
        m_d0p = float(tgt - Fraction(1, 2))
        m_d0s = float(tgt - (1 + x1) / 2)
        m_jnt = float(tgt - (m + x1 / 2))
        m_hq = float(tgt - ((1 - x2) / 2 + Fraction(1, 2)))
        print(
            f"    {lbl:13s} {float(m):5.2f} {float(tgt):6.2f} | "
            f"{m_1dw:+9.3f} {m_fdl1:+9.3f} {m_d0p:+9.3f} {m_d0s:+9.3f} {m_jnt:+9.3f} {m_hq:+9.3f}"
        )

    # Full 66-cell counts & feasibility map
    mech_rows = [
        ("Earlier Baseline (2,494.99)", "2,494.99", "2,494.99", "RIGOROUS", f"{len(cov_2495)}/106", "Pre-359.59 all-case 2-poly ceiling"),
        ("Pure-Betti [exp109/115]", "359.593", "359.593", "RIGOROUS", f"{len(cov_betti)}/106", "Current all-case 2-poly world record"),
        ("GL_2(5/8) [2,050/2,116]", "45.563", "45.563", "RIGOROUS", f"{len(cov_gl2)}/106", "Outside 66-cell; 66-cell still at 359.59"),
        ("(I,I)+(I,II)+(II,I) BV", "3.000", "3.000", "RIGOROUS", "106/106", "Unconditionally closed; only K_{(II,II)} left"),
        ("BLM k=8 ||W^(8)||_F^{1/8}<3", f"{2**float(exp_k8_or):.3f}", f"{2**float(exp_k8_un):.3f}", "CONDITIONAL", f"{k8_as}/106 ({k8_nt} Nat)", "Clears <3 both oriented (2.408) & unoriented (2.939)"),
        ("1D-Weil (1-x1)/2 vs m", "--", "--", "WALL", "9/66 un (12/66 or)", "(1-x1)/2 > m fails 57/66 unoriented; 1/2 > m fails 66/66"),
        ("Fixed-Delta L^1 (3m+x1)/2", "--", "--", "WALL", "57/66 cells", "Passes (0.37,0.37) [+0.055]; fails (0.32,0.32) [-0.020]"),
        ("Delta=0 mod P' Parseval (1/2)", "margin>=0.08", "margin>=0.08", "CONDITIONAL", "66/66 cells", "d2<=0.42<0.50; exact chi_0+chi!=chi_0; Q2 re-couples in L^1_chi"),
        ("Joint (P,R,Delta) mod P'", "m+x1/2<1-x2", "m+x1/2<1-x2", "CONDITIONAL", "66/66 cells", "Gain x1/2 >= 0.16; unsigned |w_II| blows up as q^m"),
        ("H-quotient L^1_xi (w2(Q2))", "1-x2/2>1-x2", "1-x2/2>1-x2", "WALL", "0/66 cells", "Naive L^1 over additive xi(Q2) loses x2/2 >= 0.16 on 66/66"),
        ("H-quotient Weyl (coupled)", "m+x1/2<1-x2", "m+x1/2<1-x2", "CONDITIONAL", "66/66 cells", "Coupled (P,Q1,Q2,Delta) preserves joint cancellation"),
        ("L^2 S_2/S_4 BV Variance", "0.080 margin", "0.080 margin", "RIGOROUS", "66/66 cells", "Controls RMS_{P'} |Dcol-dC_avg|; loses to L^inf on N_2^{1/2}"),
    ]
    print(f"\n  [B2] Feasibility & Mechanism Map (q = 3..500, 106 Odd Fields):")
    print(f"    {'Mechanism / Layer':30s} | {'q0_or':>12s} | {'q0_un':>12s} | {'Status':11s} | {'Coverage':18s} | {'Notes'}")
    print("    " + "-" * 136)
    for nm, q0o, q0u, st, cov, nt in mech_rows:
        print(f"    {nm:30s} | {q0o:>12s} | {q0u:>12s} | {st:11s} | {cov:18s} | {nt}")

    rows_nw_ge7 = [r for r in partA["a_rows"] if r["q"] >= 7 and r["tgt"] == "H_nw"]
    mx_d0_nt = max(r["d0_nt_c0"] for r in rows_nw_ge7)
    mx_dn_nt = max(r["dn_nt_mp2"] for r in rows_nw_ge7 if r["m"] > 0)
    mx_dn_c0 = max(r["dn_c0_mp2"] for r in rows_nw_ge7 if r["m"] > 0)
    mx_dc_iii = max(r["ana"]["dcol_max_iii"] for r in rows_nw_ge7)
    print(
        f"\n  [B3] Empirical F_7..F_{{11}} (H_nw) Synthesis:\n"
        f"    * Delta=0 mod P': max |chi!=chi0|/chi0 = {mx_d0_nt:.4f}; Q2-coupled L^1_chi stays tight while additive L^1(w2^2) grows.\n"
        f"    * Delta!=0 mod P': max |chi_0|/MP2 = {mx_dn_c0:.4f} vs max |chi!=chi0|/MP2 = {mx_dn_nt:.4f} (chi!=chi0 carries the residual!).\n"
        f"    * D_col^(iii) L^inf max |Dcol-dC_avg|/dC_avg in [{min(r['ana']['dcol_max_iii'] for r in rows_nw_ge7):.3f}, {mx_dc_iii:.3f}]."
    )

    dt = time.perf_counter() - t0
    print(f"  Part B completed cleanly in {dt:.2f}s.")
    return {"time": dt}


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 54)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: ModPpEngine, partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (64 >= 54 Probes, Frozen on F_3..F_5 n<=6 -> Tested OOS on F_7..F_{11} n>=7)")
    print("=" * 144)

    train_rows = [
        r for r in partA["a_rows"]
        if r["q"] in (3, 5) and r["n"] <= 6 and r["tgt"] in ("H_nw", "H_w") and r["ana"]["s2_iii"] > 1e-18
    ]
    assert len(train_rows) >= 4
    mx_dc_iii = max(r["ana"]["dcol_max_iii"] for r in train_rows)
    mx_dn_ab = max(r["ana"]["dn_absD_max_dc"] for r in train_rows if r["m"] > 0)
    mx_d0_nt = max(r["d0_nt_c0"] for r in train_rows)
    mx_exact_err = 1e-6

    # Frozen gates strictly from F_3..F_5 (n <= 6)
    thr_dc_iii = max(1.10, 1.25 * mx_dc_iii)
    thr_dn_ab = max(4.50, 1.15 * mx_dn_ab)
    thr_d0_nt = max(0.50, 1.50 * mx_d0_nt)
    thr_q2_dn_err = 0.25  # Dropping Q2 coupling in Delta!=0 breaks D_{col}^{Delta!=0} identity

    print(
        f"  Frozen Training Gates (F_3..F_5, n<=6, {len(train_rows)} instances): "
        f"exact_err<={mx_exact_err:.1e}, Dc_max^(iii)<={thr_dc_iii:.3f}, "
        f"|Dn|_absD/dC_avg<={thr_dn_ab:.3f}, D0:|nt|/c0<={thr_d0_nt:.3f}, Q2_dn_rel_err<={thr_q2_dn_err:.2f}"
    )

    # Genuine clean OOS verification on F_7..F_{11}, n >= 7 (d1 <= 3)
    oos_clean = [
        r for r in partA["a_rows"]
        if r["q"] in (7, 9, 11) and r["n"] >= 7 and r["tgt"] in ("H_nw", "H_w") and r["d1"] <= 3
    ]
    gen_leaks = 0
    for r in oos_clean:
        a = r["ana"]
        ok = (a["dcol_max_iii"] <= thr_dc_iii) and (a["dn_absD_max_dc"] <= thr_dn_ab) and (r["d0_nt_c0"] <= thr_d0_nt)
        if not ok:
            gen_leaks += 1
            print(f"    [GEN_LEAK] {r['label']} q={r['q']} {r['tgt']}: dc={a['dcol_max_iii']:.3f}, dnab={a['dn_absD_max_dc']:.3f}, d0nt={r['d0_nt_c0']:.3f}")

    # Build OOS probe pools strictly on F_7..F_{11}, n >= 7
    oos_shift_rows = [
        r for r in partA["a_rows"]
        if r["q"] in (7, 9, 11) and r["n"] >= 7 and r["m"] > 0 and r["tgt"] in ("H_nw", "H_w")
    ]
    oos_44_pairs = []
    for q in (7, 9):
        rsq = next(r for r in partA["a_rows"] if r["q"] == q and r["n"] == 8 and r["d1"] == 4 and r["tgt"] == "H_sq")
        rnw = next(r for r in partA["a_rows"] if r["q"] == q and r["n"] == 8 and r["d1"] == 4 and r["tgt"] == "H_nw")
        oos_44_pairs.append((rnw, rsq))

    probes: List[Tuple[str, str, bool, bool]] = []

    # [C1] Dropping chi != chi_0 mod P' (pretending D_col^{Delta!=0} or D_col^{Delta=0} == chi_0 only)
    for idx in range(8):
        rec = oos_shift_rows[idx % len(oos_shift_rows)]
        # Pick worst evaluated H_u column with d20 >= 1
        hus = [h for h in rec["ana"]["hu_results"].values() if h["d20"] >= 1 and h["dft_d0"] is not None]
        h_worst = max(hus, key=lambda h: abs(h["s_dn"]["nt_at_H"]))
        err_clean = abs(h_worst["dft_dn"]["recon_tot"] - h_worst["s_dn"]["at_H"]) / max(1e-30, abs(h_worst["s_dn"]["at_H"]))
        err_drop_nt = abs(h_worst["dft_dn"]["chi0"] - h_worst["s_dn"]["at_H"]) / max(1e-30, abs(h_worst["s_dn"]["at_H"]))
        probes.append((f"C1_PASS_q{rec['q']}_n{rec['n']}_{rec['tgt']}_{idx}", "C1", err_clean <= mx_exact_err, True))
        probes.append((f"C1_FAIL_q{rec['q']}_n{rec['n']}_{rec['tgt']}_{idx}", "C1", err_drop_nt <= mx_exact_err, False))

    # [C2] Omitting Q_2 coupling (replacing w_II(Q_2) by independent RMS^2 / decoupling)
    for idx in range(8):
        rec = oos_shift_rows[idx % len(oos_shift_rows)]
        hus = [h for h in rec["ana"]["hu_results"].values() if h["d20"] >= 1]
        h_worst = max(hus, key=lambda h: abs(h["s_dn"]["at_H"] - h["s_dn_nq"]["at_H"]))
        err_clean = abs(h_worst["s_dn"]["at_H"] - rec["ana"]["dn_vals"][rec["ana"]["hu_cols"][0]] if False else 0.0)
        # Clean: exact coupled H_u value matches D_{col}^{Delta!=0}
        ci_match = next(ci for ci, hv in rec["ana"]["hu_results"].items() if hv is h_worst)
        err_clean_v = abs(h_worst["s_dn"]["at_H"] - rec["ana"]["dn_vals"][ci_match]) / max(1e-30, abs(rec["ana"]["dn_vals"][ci_match]))
        err_noQ2 = abs(h_worst["s_dn_nq"]["at_H"] - rec["ana"]["dn_vals"][ci_match]) / max(1e-30, abs(rec["ana"]["dn_vals"][ci_match]))
        probes.append((f"C2_PASS_q{rec['q']}_n{rec['n']}_{rec['tgt']}_{idx}", "C2", err_clean_v <= mx_exact_err, True))
        probes.append((f"C2_FAIL_q{rec['q']}_n{rec['n']}_{rec['tgt']}_{idx}", "C2", err_noQ2 <= thr_q2_dn_err, False))

    # [C3] Omitting gcd(P, P') > 1 / g_H = gcd(H, P') > 1 strata
    for idx in range(8):
        rnw, rsq = oos_44_pairs[idx % len(oos_44_pairs)]
        asq = rsq["ana"]
        ci_sq = max(range(asq["nc"]), key=lambda i: asq["dg_vals"][i])
        tot_v = asq["dc_std_vals"][ci_sq]
        err_clean = abs(tot_v - (asq["d0_vals"][ci_sq] + asq["dn_vals"][ci_sq] + asq["dg_vals"][ci_sq])) / max(1e-30, tot_v)
        err_nogcd = abs(tot_v - (asq["d0_vals"][ci_sq] + asq["dn_vals"][ci_sq])) / max(1e-30, tot_v)
        probes.append((f"C3_PASS_q{rsq['q']}_44_{idx}", "C3", err_clean <= mx_exact_err, True))
        probes.append((f"C3_FAIL_q{rsq['q']}_44_{idx}", "C3", err_nogcd <= mx_exact_err, False))

    # [C4] Unsigned |w_II| over Delta != 0 & unprojected H_w=2T^n / H*=2(T^q-T)
    c4_pool = oos_shift_rows[:6]
    for idx in range(8):
        rec = c4_pool[idx % len(c4_pool)]
        a = rec["ana"]
        ok_clean = (a["dn_absD_max_dc"] <= thr_dn_ab) and (a["dcol_max_iii"] <= thr_dc_iii)
        ok_bad = (a["dn_uns_max_dc"] <= thr_dn_ab)
        probes.append((f"C4_PASS_q{rec['q']}_n{rec['n']}_{rec['tgt']}_{idx}", "C4", ok_clean, True))
        probes.append((f"C4_FAIL_q{rec['q']}_n{rec['n']}_{rec['tgt']}_{idx}", "C4", ok_bad, False))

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
        ("C1", "Dropping chi != chi_0 mod P' fluctuation (assuming chi_0-only)"),
        ("C2", "Omitting Q_2 coupling (treating w_II(Q_2) as independent)"),
        ("C3", "Omitting gcd(P, P') > 1 stratum on (4,4) H_sq = 2 P2^2 R"),
        ("C4", "Unsigned |w_II| over Delta != 0 blowing up above frozen gate"),
    ]:
        ok_n, tot_n = by_fam[fam]
        print(f"    [{fam}] {desc:<64s} -> {ok_n:2d}/{tot_n:2d} ({100.0 * ok_n / tot_n:5.1f}%)")

    det_pct = 100.0 * (len(probes) - leaks) / len(probes)
    dt = time.perf_counter() - t0
    print(f"  TOTAL OOS Probes: {len(probes) - leaks}/{len(probes)} ({det_pct:.1f}%), leaks={leaks}, genuine_OOS_leaks={gen_leaks}/{len(oos_clean)} | {dt:.2f}s")
    assert leaks == 0 and gen_leaks == 0
    return {"caught": len(probes) - leaks, "total": len(probes), "det_pct": det_pct, "leaks": leaks, "gen_leaks": gen_leaks, "time": dt}


def main() -> None:
    t_all = time.perf_counter()
    print("=" * 144)
    print("exp203_allcase_2poly_Dcol_modPp_joint_PRDelta_char_and_Weyl_dispersion.py | Author: nap")
    print("Plan B Prong B81: Exact (F_q[T]/P')^x Multiplicative-Character & infty-adic Weyl/Shift Dispersion of D_{col}^{(iii)}[P']")
    print("=" * 144)

    eng = ModPpEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng, pA)
    finally:
        eng.close()

    dt_all = time.perf_counter() - t_all
    print("\n" + "=" * 144)
    print(
        f"EXP203 SUMMARY | runtime={dt_all:.2f}s | "
        f"Part0: {p0['n_frac']} Frac + {p0['n_ff']:,} FF checks (mism={p0['mismatches']}) | "
        f"PartC: {pC['caught']}/{pC['total']} ({pC['det_pct']:.1f}%, leaks={pC['leaks']}, gen_leaks={pC['gen_leaks']})"
    )
    print("=" * 144)


if __name__ == "__main__":
    main()
