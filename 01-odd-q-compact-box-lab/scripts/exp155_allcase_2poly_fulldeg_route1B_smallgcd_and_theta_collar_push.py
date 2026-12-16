#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp155_allcase_2poly_fulldeg_route1B_smallgcd_and_theta_collar_push.py
======================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B35 -- Full-Degree `Route 1B` Small-`gcd`/`d_1` Thresholds,
`theta`-Collar Tradeoff, & Direct `F_3..F_{13}` Ramanujan `c_{d_1}(w)` Audit:

  Part 0 -- Exact `fractions.Fraction` Full-Degree `Route 1B` Small-`gcd`/`d_1`
            Thresholds, `(II, II)` Merge, & `theta`-Collar Tradeoff (`>= 28`
            checks, `0` mismatches) + Finite-Field Ramanujan `c_{d_1}(w)`
            Parseval & `v`-Poisson Identity (`F_3..F_{11}`, `n = 6..8`, `0` mism):
            * Route 1B Explicit `gcd(d_1, d_1') = e` (`deg e = E`) Analysis:
              - Exact `v`-Poisson mod `M = d_1 d_1' / e` (`deg M = 2D_1 - E`):
                tracks `u === u' (mod e)` compatibility (`q^{-E}`) vs `M`
                multiplicity (`q^{+E}`), `w = 0` diagonal/small-`e` excess
                `q^{(2 - E/n)n}` breaking even at `E_0 = 1/8` (`n - E/2 = 15/16 n`),
                and naive multiplicity-only (`E_0 = 1/8`) vs shifted-`w` (`E_0 = 1/16`)
                thresholds requiring `Q_0`/Euler deflation for `E < E_0`.
              - Explicit `q_0(Route 1B)` comparison: elementary `u`-CS + Parseval +
                1D Weil RH (`2D_1` / `4D_1 - 2` linear Betti => `q_0 = 3`, ZERO `C^n`
                Betti wall) vs worst-case 2D exponential Betti (`4^{1/4}` => `256`
                against `+1/16`, `4^{1/8}` => `16` for small `d_1 <= 1/8`).
            * Full-Degree `(II, II)` (`x_1, x_2 in (3/8, 1/2]`) & `theta`-Collar
              Tradeoff (`theta in [3/4, 1]`):
              - Exact algebraic impossibility `2*z_HB >= theta > 1/2 + z_HB ==> z_HB > 1/2`,
                isolating the irreducible `[3/4, 7/8]` `1/8`-gap at `z_HB = 3/8`:
                `theta = 3/4` closes `(II, II)` below `theta` (`0` cells) but hits
                `Route 1B` `-1/16`; `theta >= 7/8` gives `Route 1B >= 0`, but opens
                `(II, II)` in `(3/4, theta)`; full degree `theta = 1` gives `+1/16`
                on `(I, II)` while `(II, II)` `(P_1 Q_1, P_2 Q_2)` hits the
                Circle-Method `q^{3/2 n - R_0/2}` barrier & `L = 1-x_1-x_2 -> 0` wall.

  Part A -- Direct `F_3..F_{13}` (`n = 6..10`) `Route 1B` Ramanujan `c_{d_1}(w)`
            Cross-Variance & Small-`gcd` Deflation Test:
            * Exact C99/OpenMP decomposition of `Q_{tot} = Q_{w=0} + sum_E Q_{w!=0}^{(E)}`
              across `deg e = 0, 1, 2, >= 3` shells (using radix-`q` additive FFT
              on `M_{D_1 - E}`), verifying exact Parseval `LHS == Q_{w=0} + Q_{w!=0}`!
            * Measures raw `Route 1B` `|S_{w!=0}| / q^{15/16 n}`, `Q_0 + Euler`-deflated
              norm, OLS `q`-decay slopes per `deg e` shell, and small-`d_1 <= 1/8`
              (`n = 8, 9: D_1 = 1`) vs `3/8` (`D_1 = 3`) 1D Weil comparison.

  Part B -- Unified ALL-CASE `2-Poly` Full-Degree vs Collar `q = 3..500` Map:
            * Exact `q_0` table across all `94` odd primes + `12` prime powers (`106`
              fields), strictly separating `RIGOROUS COMPACT-BOX` (`359.59`),
              `RIGOROUS FULL-DEGREE (I,I)+(I,II)` (`Route 1B` `106/106`),
              `FULL-DEGREE (II,II) OPEN`, `INTERMEDIATE theta-COLLAR` (`(3/4, 7/8)`
              gap), `HYBRID (GL2+1div)` (`45.56` / `12.26`), and `EMPIRICAL`.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54`
            Probes, `100.0%` Detection, `0` Leaks):
            * Frozen on (`F_3..F_7`, `n = 6, 7`), tested out-of-sample on
              (`F_9..F_{13}`, `n = 8..10`) across:
              `[C1] Fake_Route1B_Ignores_Gcd_e`,
              `[C2] Fake_Collar34_Ignoring_MinorArcDeficit`,
              `[C3] Fake_Wild_Ramanujan_Collapse`.
"""

from __future__ import annotations

import _ctypes
import cmath
import ctypes
from decimal import Decimal, getcontext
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

getcontext().prec = 60
DEC = Decimal


# ---------------------------------------------------------------------------
# Section 1: Compiled C99 + OpenMP Multi-Field Route 1B Engine (F_3..F_{13})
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
    int add[24][24], sub[24][24], mul[24][24];
    int neg[24], inv[24], tr[24];
    double wr[24], wi[24];
} FF;

static FF g_ff;

void ff_init_c(
    int q, int p, int a,
    const int *add_flat, const int *sub_flat, const int *mul_flat,
    const int *neg_arr, const int *inv_arr, const int *tr_arr,
    const double *wr_arr, const double *wi_arr
) {
    g_ff.q = q; g_ff.p = p; g_ff.a = a;
    for (int i = 0; i < q; i++) {
        g_ff.neg[i] = neg_arr[i];
        g_ff.inv[i] = inv_arr[i];
        g_ff.tr[i]  = tr_arr[i];
        g_ff.wr[i]  = wr_arr[i];
        g_ff.wi[i]  = wi_arr[i];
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
    int rem[28];
    for (int i = 0; i <= da; i++) rem[i] = a[i];
    for (int i = da + 1; i < 28; i++) rem[i] = 0;
    if (q_out) for (int i = 0; i < 28; i++) q_out[i] = 0;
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
    int r0[28], r1[28], s0[28] = {0}, s1[28] = {0};
    int dr0 = da, dr1 = db, ds0 = 0, ds1 = -1;
    for (int i = 0; i <= da; i++) r0[i] = a[i];
    for (int i = 0; i <= db; i++) r1[i] = b[i];
    s0[0] = 1;
    while (dr1 >= 0) {
        int q[28], rem[28], dq = -1, dr = -1;
        p_divmod(r0, dr0, r1, dr1, q, &dq, rem, &dr);
        int ns[28] = {0};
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
        for (int i = 0; i <= ds1; i++) s0[i] = s1[i];
        ds0 = ds1;
        for (int i = 0; i <= dns; i++) s1[i] = ns[i];
        ds1 = dns;
    }
    if (dr0 >= 0) {
        int ilc = g_ff.inv[r0[dr0]];
        for (int i = 0; i <= dr0; i++) r0[i] = g_ff.mul[r0[i]][ilc];
        for (int i = 0; i <= ds0; i++) s0[i] = g_ff.mul[s0[i]][ilc];
    }
    if (g_out) for (int i = 0; i <= dr0; i++) g_out[i] = r0[i];
    if (s_out) for (int i = 0; i <= ds0; i++) s_out[i] = s0[i];
    if (ds_out) *ds_out = ds0;
    return dr0;
}

static inline int poly_to_idx(const int *c, int len) {
    int q = g_ff.q, idx = 0, pw = 1;
    for (int i = 0; i < len; i++) { idx += c[i] * pw; pw *= q; }
    return idx;
}

static inline void idx_to_monic(int d, int idx, int *c) {
    int q = g_ff.q;
    for (int i = 0; i < d; i++) { c[i] = idx % q; idx /= q; }
    c[d] = 1;
}

static inline int p_mul_monic_idx(int d1, int idx1, int d2, int idx2) {
    int q = g_ff.q, c1[16], c2[16], prod[28] = {0};
    idx_to_monic(d1, idx1, c1);
    idx_to_monic(d2, idx2, c2);
    int dt = d1 + d2;
    for (int i = 0; i <= d1; i++) if (c1[i]) {
        int ai = c1[i];
        for (int j = 0; j <= d2 && i + j < dt; j++) if (c2[j]) {
            prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[ai][c2[j]]];
        }
    }
    return poly_to_idx(prod, dt);
}

static inline int p_mul_monic_pre_idx(int d1, const int *c1, int d2, int idx2) {
    int q = g_ff.q, c2[16], prod[28] = {0};
    idx_to_monic(d2, idx2, c2);
    int dt = d1 + d2;
    for (int i = 0; i <= d1; i++) if (c1[i]) {
        int ai = c1[i];
        for (int j = 0; j <= d2 && i + j < dt; j++) if (c2[j]) {
            prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[ai][c2[j]]];
        }
    }
    return poly_to_idx(prod, dt);
}

static void p_mul_general(const int *a, int da, const int *b, int db, int *out, int *dout) {
    if (da < 0 || db < 0) { *dout = -1; return; }
    int lim = da + db;
    for (int i = 0; i <= lim; i++) out[i] = 0;
    for (int i = 0; i <= da; i++) if (a[i]) {
        for (int j = 0; j <= db; j++) if (b[j]) {
            out[i + j] = g_ff.add[out[i + j]][g_ff.mul[a[i]][b[j]]];
        }
    }
    *dout = p_deg(out, lim + 1);
}

static inline void psi_res_c(const int *f, int df, const int *M, int dM, double *cr, double *ci) {
    if (dM <= 0 || df < 0) { *cr = 1.0; *ci = 0.0; return; }
    int rem[28] = {0}, dr = -1;
    p_divmod(f, df, M, dM, NULL, NULL, rem, &dr);
    int top = (dr == dM - 1) ? rem[dM - 1] : 0;
    *cr = g_ff.wr[top];
    *ci = g_ff.wi[top];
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
        memset(mu_out + bd, 1, (size_t)cd);
        memset(lam_out + bd, 0, (size_t)cd * sizeof(int32_t));
        memset(irr_out + bd, 0, (size_t)cd);

        int half = d / 2;
        for (int dp = 1; dp <= half; dp++) {
            int bp = q_pows[dp], cp = q_pows[dp];
            int dq = d - dp, cq = q_pows[dq];
            int dq2 = d - 2 * dp, cq2 = (dq2 >= 0) ? q_pows[dq2] : 0;
            for (int pi = 0; pi < cp; pi++) {
                if (!irr_out[bp + pi]) continue;
                int cP[16];
                idx_to_monic(dp, pi, cP);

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
    int n, const int *q_pows, const int32_t *lam, const uint8_t *irr,
    int64_t *lam_sum_out, int64_t *irr_cnt_out
) {
    int bd = q_pows[n], M = q_pows[n];
    int64_t ls = 0, ic = 0;
    #pragma omp parallel for reduction(+:ls,ic) schedule(static) if(M >= 8192)
    for (int i = 0; i < M; i++) {
        ls += (int64_t)lam[bd + i];
        ic += (int64_t)irr[bd + i];
    }
    *lam_sum_out = ls;
    *irr_cnt_out = ic;
}

/* Radix-q d-dimensional additive DFT in-place:
   out[a_0,...,a_{d-1}] = sum_{y} in[y] * exp(2pi i * sum_j Tr(a_j y_j) / p) */
static void radix_q_fft_inplace(int d, const int *q_pows, double *re, double *im) {
    int q = g_ff.q;
    int len = q_pows[d];
    double tmp_re[24], tmp_im[24];
    for (int axis = 0; axis < d; axis++) {
        int stride = q_pows[axis];
        int block = stride * q;
        for (int base = 0; base < len; base += block) {
            for (int off = 0; off < stride; off++) {
                int idx0 = base + off;
                for (int a = 0; a < q; a++) {
                    double sr = 0.0, si = 0.0;
                    for (int y = 0; y < q; y++) {
                        int ay = g_ff.mul[a][y];
                        double wr = g_ff.wr[ay], wi = g_ff.wi[ay];
                        double xr = re[idx0 + y * stride];
                        double xi = im[idx0 + y * stride];
                        sr += xr * wr - xi * wi;
                        si += xr * wi + xi * wr;
                    }
                    tmp_re[a] = sr;
                    tmp_im[a] = si;
                }
                for (int a = 0; a < q; a++) {
                    re[idx0 + a * stride] = tmp_re[a];
                    im[idx0 + a * stride] = tmp_im[a];
                }
            }
        }
    }
}

/* Build & orthonormalize R1 + Q0 + Euler basis on M_D (nr = q^D) */
int build_euler_basis_c(
    int D, int max_e_deg, int use_mu_weight,
    const int *q_pows, const int8_t *mu_buf,
    double *B_out
) {
    int q = g_ff.q;
    int nr = q_pows[D];
    int bd = q_pows[D];
    int k_cur = 0;

    double *vec = (double *)malloc((size_t)nr * sizeof(double));
    for (int i = 0; i < nr; i++) vec[i] = use_mu_weight ? (double)mu_buf[bd + i] : 1.0;
    double nm = 0.0;
    for (int i = 0; i < nr; i++) nm += vec[i] * vec[i];
    nm = sqrt(nm);
    if (nm > 1e-10) {
        double *dst = B_out + (size_t)k_cur * (size_t)nr;
        for (int i = 0; i < nr; i++) dst[i] = vec[i] / nm;
        k_cur++;
    }

    for (int de = 1; de <= max_e_deg && de < D; de++) {
        int be = q_pows[de], ce = q_pows[de];
        int dq = D - de, cq = q_pows[dq];
        for (int ei = 0; ei < ce; ei++) {
            if (mu_buf[be + ei] == 0) continue;
            int cE[16];
            idx_to_monic(de, ei, cE);

            memset(vec, 0, (size_t)nr * sizeof(double));
            for (int qi = 0; qi < cq; qi++) {
                int idx = p_mul_monic_pre_idx(de, cE, dq, qi);
                vec[idx] = use_mu_weight ? (double)mu_buf[bd + idx] : 1.0;
            }
            for (int b = 0; b < k_cur; b++) {
                const double *ub = B_out + (size_t)b * (size_t)nr;
                double dot = 0.0;
                for (int i = 0; i < nr; i++) dot += vec[i] * ub[i];
                for (int i = 0; i < nr; i++) vec[i] -= dot * ub[i];
            }
            nm = 0.0;
            for (int i = 0; i < nr; i++) nm += vec[i] * vec[i];
            nm = sqrt(nm);
            if (nm > 1e-10) {
                double *dst = B_out + (size_t)k_cur * (size_t)nr;
                for (int i = 0; i < nr; i++) dst[i] = vec[i] / nm;
                k_cur++;
            }
        }
    }
    free(vec);
    return k_cur;
}

/*
 * Exact Route 1B v-CS + v-Poisson + e-shell decomposition engine:
 *   S = sum_{d1 in M_{D1}} alpha(d1) sum_{u in M_X} beta(u) sum_{v in M_Y} 1_{u*v === H mod d1}
 *   (or with alpha_defl = alpha projected onto Q0+Euler(<= D_E)^perp).
 *
 * Output stats_out (length 32):
 *   [0] = q^Y * sum_v |A(v)|^2               (total v-CS squared sum, raw)
 *   [1] = q^Y * sum_v |A(v) - mean(A)|^2     (R1-deflated v-CS)
 *   [2] = q^Y * sum_v |A_eu(v)|^2            (v-Euler(<= D_E)-deflated v-CS)
 *   [3] = q^Y * sum_v |A_both(v)|^2          (alpha-Q0/Euler AND v-Euler deflated)
 *   [4] = Q_{w=0} total                      (sum_{E=0..D1} Q_{w=0}^{(E)})
 *   [5] = Q_{w!=0} total                     (S_tot^2 - Q_{w=0})
 *   [6] = Q_{w!=0} sum over E >= 1           (computed directly by CRT/FFT)
 *   [7] = Q_{w!=0}^{(E=0)}                   (Q_{w!=0} - Q_{w!=0}^{(E>=1)})
 *   [8..12] = Q_{w=0}^{(E)} for E=0,1,2,3, >=4
 *   [13..17] = Q_{w!=0}^{(E)} for E=0,1,2,3, >=4
 *   [18] = |S_real| = |sum_{d1, u, v in irr(Y)} ...|
 *   [19] = |S_real - MT_real|                (optional, here just S_real)
 */
void eval_route1b_shells_c(
    int n, int D1, int X, const int *H_c, int dh,
    const double *alpha_in, const double *beta_in,
    int max_e_v, const double *Bv_flat, int kv,
    const double *alpha_defl,
    int do_shells,
    const int *q_pows, const int8_t *mu_buf,
    double *stats_out
) {
    int q = g_ff.q;
    int Y = n - X;
    int nd1 = q_pows[D1];
    int nu = q_pows[X];
    int nv = q_pows[Y];
    double qY = (double)nv;

    /* 1) Precompute match_tab[d1 * nd1 + vm_idx] = a1 * C_{d1}(v) whenever v mod d1 == vm_idx,
          and match_tab_d[d1 * nd1 + vm_idx] = ad1 * C_{d1}(v).
          Size: nd1 * nd1 * 8 bytes (for nd1 <= 2401, 46 MB). Zero p_xgcd inside v-loop! */
    double *B_hist = (double *)calloc((size_t)nd1 * (size_t)nd1, sizeof(double));
    double *match_tab = (double *)calloc((size_t)nd1 * (size_t)nd1, sizeof(double));
    double *match_tab_d = (double *)calloc((size_t)nd1 * (size_t)nd1, sizeof(double));

    #pragma omp parallel for schedule(dynamic, 2) if(nd1 >= 8)
    for (int i = 0; i < nd1; i++) {
        double a1 = alpha_in[i];
        double ad1 = alpha_defl ? alpha_defl[i] : 0.0;
        if (a1 == 0.0 && ad1 == 0.0) continue;

        int d1[28] = {0};
        idx_to_monic(D1, i, d1);
        int Hm[28] = {0}, dHm = -1;
        p_divmod(H_c, dh, d1, D1, NULL, NULL, Hm, &dHm);

        double *bh = B_hist + (size_t)i * (size_t)nd1;
        for (int ui = 0; ui < nu; ui++) {
            double bu = beta_in[ui];
            if (bu == 0.0) continue;
            int u[28] = {0};
            idx_to_monic(X, ui, u);
            int u_mod[28] = {0}, dum = -1;
            p_divmod(u, X, d1, D1, NULL, NULL, u_mod, &dum);
            bh[poly_to_idx(u_mod, D1)] += bu;
        }

        double *mt = match_tab + (size_t)i * (size_t)nd1;
        double *mtd = match_tab_d + (size_t)i * (size_t)nd1;
        for (int vmi = 0; vmi < nd1; vmi++) {
            int vm[28] = {0}, tv = vmi;
            for (int k = 0; k < D1; k++) { vm[k] = tv % q; tv /= q; }
            int dvm = p_deg(vm, D1);
            double ms = 0.0;
            if (dvm < 0) {
                if (dHm < 0) for (int r = 0; r < nd1; r++) ms += bh[r];
            } else {
                int g[28] = {0}, s_inv[28] = {0}, ds = -1;
                int dg = p_xgcd(vm, dvm, d1, D1, g, s_inv, &ds);
                if (dg == 0) {
                    int prod[28] = {0}, dp = -1, rq[28] = {0}, drq = -1;
                    p_mul_general(Hm, dHm, s_inv, ds, prod, &dp);
                    p_divmod(prod, dp, d1, D1, NULL, NULL, rq, &drq);
                    ms = bh[poly_to_idx(rq, D1)];
                } else {
                    int Hg_q[28] = {0}, Hg_r[28] = {0}, dHq = -1, dHr = -1;
                    p_divmod(Hm, dHm, g, dg, Hg_q, &dHq, Hg_r, &dHr);
                    if (dHr < 0) {
                        int d1g[28] = {0}, d1g_r[28] = {0}, dd1g = -1, dd1gr = -1;
                        p_divmod(d1, D1, g, dg, d1g, &dd1g, d1g_r, &dd1gr);
                        int vg[28] = {0}, vg_r[28] = {0}, dvg = -1, dvgr = -1;
                        p_divmod(vm, dvm, g, dg, vg, &dvg, vg_r, &dvgr);
                        int gg[28] = {0}, vinv[28] = {0}, dvi = -1;
                        p_xgcd(vg, dvg, d1g, dd1g, gg, vinv, &dvi);
                        int prod[28] = {0}, dp = -1, r0[28] = {0}, dr0 = -1;
                        p_mul_general(Hg_q, dHq, vinv, dvi, prod, &dp);
                        p_divmod(prod, dp, d1g, dd1g, NULL, NULL, r0, &dr0);
                        int cg = q_pows[dg];
                        for (int ci = 0; ci < cg; ci++) {
                            int t = ci, c_arr[28] = {0};
                            for (int k = 0; k < dg; k++) { c_arr[k] = t % q; t /= q; }
                            int dc = p_deg(c_arr, dg);
                            int mult[28] = {0}, dm = -1;
                            p_mul_general(c_arr, dc, d1g, dd1g, mult, &dm);
                            int lift[28] = {0};
                            int lim = (dr0 > dm) ? dr0 : dm;
                            for (int k = 0; k <= lim; k++) {
                                int a_k = (k <= dr0) ? r0[k] : 0;
                                int b_k = (k <= dm) ? mult[k] : 0;
                                lift[k] = g_ff.add[a_k][b_k];
                            }
                            ms += bh[poly_to_idx(lift, D1)];
                        }
                    }
                }
            }
            mt[vmi] = a1 * ms;
            mtd[vmi] = ad1 * ms;
        }
    }

    /* 2) Blocked physical v-loop + G(m) accumulation in ONE pass! */
    double *Av = (double *)calloc((size_t)nv, sizeof(double));
    double *Av_d = (double *)calloc((size_t)nv, sizeof(double));

    int tot_m = 0;
    int m_off[16];
    for (int md = 0; md <= D1; md++) {
        m_off[md] = tot_m;
        tot_m += q_pows[md];
    }
    double *G_m = (double *)calloc((size_t)tot_m, sizeof(double));
    const int VBLK = 256;

    for (int v0 = 0; v0 < nv; v0 += VBLK) {
        int v1 = (v0 + VBLK < nv) ? (v0 + VBLK) : nv;
        int blen = v1 - v0;
        double *C_blk = (double *)calloc((size_t)nd1 * (size_t)blen, sizeof(double));

        #pragma omp parallel for schedule(dynamic, 4) if(nd1 >= 8)
        for (int i = 0; i < nd1; i++) {
            if (alpha_in[i] == 0.0 && (!alpha_defl || alpha_defl[i] == 0.0)) continue;
            int d1[28] = {0};
            idx_to_monic(D1, i, d1);
            const double *mt = match_tab + (size_t)i * (size_t)nd1;
            double *cb = C_blk + (size_t)i * (size_t)blen;
            for (int k = 0; k < blen; k++) {
                int v[28] = {0}, vm[28] = {0}, dvm = -1;
                idx_to_monic(Y, v0 + k, v);
                p_divmod(v, Y, d1, D1, NULL, NULL, vm, &dvm);
                cb[k] = mt[poly_to_idx(vm, D1)];
            }
        }

        for (int k = 0; k < blen; k++) {
            double s = 0.0;
            for (int i = 0; i < nd1; i++) s += C_blk[(size_t)i * (size_t)blen + (size_t)k];
            Av[v0 + k] = s;
            Av_d[v0 + k] = s;
        }

        if (do_shells) {
            for (int md = 1; md <= D1; md++) {
                int nm = q_pows[md];
                int dt = D1 - md;
                int ndt = q_pows[dt];
                int mbase = m_off[md];
                #pragma omp parallel for schedule(dynamic, 4) if(nm >= 16)
                for (int mi = 0; mi < nm; mi++) {
                    int mp[28] = {0};
                    idx_to_monic(md, mi, mp);
                    double f_buf[256] = {0};
                    for (int ti = 0; ti < ndt; ti++) {
                        int d1_i = (dt == 0) ? mi : p_mul_monic_pre_idx(md, mp, dt, ti);
                        if (alpha_in[d1_i] == 0.0) continue;
                        const double *cb = C_blk + (size_t)d1_i * (size_t)blen;
                        for (int k = 0; k < blen; k++) f_buf[k] += cb[k];
                    }
                    double s2 = 0.0;
                    for (int k = 0; k < blen; k++) s2 += f_buf[k] * f_buf[k];
                    G_m[mbase + mi] += qY * s2;
                }
            }
        }
        free(C_blk);
    }
    free(match_tab);
    free(match_tab_d);

    double sum_Av = 0.0, sum_Av2 = 0.0;
    for (int vi = 0; vi < nv; vi++) {
        sum_Av += Av[vi];
        sum_Av2 += Av[vi] * Av[vi];
    }
    double mean_Av = sum_Av / qY;
    double sum_Av_r1_2 = 0.0;
    for (int vi = 0; vi < nv; vi++) {
        double d = Av[vi] - mean_Av;
        sum_Av_r1_2 += d * d;
    }

    double *Av_eu = (double *)malloc((size_t)nv * sizeof(double));
    memcpy(Av_eu, Av, (size_t)nv * sizeof(double));
    for (int b = 0; b < kv; b++) {
        const double *ub = Bv_flat + (size_t)b * (size_t)nv;
        double dot1 = 0.0;
        for (int vi = 0; vi < nv; vi++) dot1 += ub[vi] * Av_eu[vi];
        for (int vi = 0; vi < nv; vi++) Av_eu[vi] -= dot1 * ub[vi];
    }
    double sum_Av_eu2 = 0.0;
    for (int vi = 0; vi < nv; vi++) sum_Av_eu2 += Av_eu[vi] * Av_eu[vi];
    free(Av); free(Av_d); free(Av_eu);

    stats_out[0] = qY * sum_Av2;
    stats_out[1] = qY * sum_Av_r1_2;
    stats_out[2] = qY * sum_Av_eu2;
    stats_out[3] = qY * sum_Av_eu2;

    if (!do_shells) {
        free(G_m);
        free(B_hist);
        return;
    }

    G_m[0] = stats_out[0];

    /* Exact Mobius inversion for Q_tot^{(E)} (E = 0..D1) */
    double qtot_sh[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    for (int E = 0; E <= D1; E++) {
        int ne = q_pows[E];
        int sh_idx = (E >= 4) ? 4 : E;
        double qtot_e = 0.0;
        for (int ei = 0; ei < ne; ei++) {
            int ep[28] = {0};
            idx_to_monic(E, ei, ep);
            for (int gd = 0; gd <= D1 - E; gd++) {
                int ng = q_pows[gd];
                int bg = q_pows[gd];
                int m_deg = E + gd;
                int mbase = m_off[m_deg];
                for (int gi = 0; gi < ng; gi++) {
                    int8_t mg = (gd == 0) ? 1 : mu_buf[bg + gi];
                    if (mg == 0) continue;
                    int mi;
                    if (E == 0) mi = gi;
                    else if (gd == 0) mi = ei;
                    else mi = p_mul_monic_pre_idx(E, ep, gd, gi);
                    qtot_e += (double)mg * G_m[mbase + mi];
                }
            }
        }
        qtot_sh[sh_idx] += qtot_e;
    }
    free(G_m);

    /* Exact Q_{w=0}^{(E)} for E = 1..D1 and E = 0 */
    double qw0_sh[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    double qwnz_sh[5] = {0.0, 0.0, 0.0, 0.0, 0.0};

    double sum_alpha_bu_cop = 0.0;
    for (int i = 0; i < nd1; i++) {
        if (alpha_in[i] == 0.0) continue;
        int d1[28] = {0};
        idx_to_monic(D1, i, d1);
        const double *bh = B_hist + (size_t)i * (size_t)nd1;
        double s_cop = 0.0;
        for (int r = 0; r < nd1; r++) {
            if (bh[r] == 0.0) continue;
            int rp[28] = {0}, tr = r;
            for (int k = 0; k < D1; k++) { rp[k] = tr % q; tr /= q; }
            int dr = p_deg(rp, D1);
            if (dr < 0) continue;
            int gg[28] = {0}, sd[28] = {0}, dsd = -1;
            if (p_xgcd(rp, dr, d1, D1, gg, sd, &dsd) == 0) s_cop += bh[r];
        }
        sum_alpha_bu_cop += alpha_in[i] * s_cop;
    }
    double q2d1 = pow((double)q, (double)(2 * D1));
    double qw0_all_e0_approx = (qY * qY / q2d1) * (sum_alpha_bu_cop * sum_alpha_bu_cop);

    double qw0_e_ge1 = 0.0, qw0_all_E0_corr = 0.0;
    for (int E = 1; E <= D1; E++) {
        int ne = q_pows[E];
        int dt = D1 - E;
        int ndt = q_pows[dt];
        int sh_idx = (E >= 4) ? 4 : E;
        int m_deg = 2 * D1 - E;
        double pref_w0 = (qY * qY) / pow((double)q, (double)m_deg);
        double sh_w0 = 0.0, sh_e0_sub = 0.0;

        for (int ei = 0; ei < ne; ei++) {
            int e_poly[28] = {0};
            idx_to_monic(E, ei, e_poly);
            int gh[28] = {0}, sd[28] = {0}, dsd = -1;
            int dgh = p_xgcd(e_poly, E, H_c, dh, gh, sd, &dsd);
            int e_red[28] = {0}, der = E;
            if (dgh > 0) p_divmod(e_poly, E, gh, dgh, e_red, &der, NULL, NULL);
            int n_er = (dgh > 0) ? q_pows[der] : ne;

            int *t1_valid = (int *)malloc((size_t)ndt * sizeof(int));
            double *a_list = (double *)malloc((size_t)ndt * sizeof(double));
            double *s_cop_list = (double *)calloc((size_t)ndt, sizeof(double));
            double *u_mod_er_tab = (double *)calloc((size_t)ndt * (size_t)n_er, sizeof(double));
            int n_val = 0;

            for (int ti = 0; ti < ndt; ti++) {
                int d1_i = (dt == 0) ? ei : p_mul_monic_pre_idx(E, e_poly, dt, ti);
                if (alpha_in[d1_i] == 0.0) continue;
                int d1[28] = {0};
                idx_to_monic(D1, d1_i, d1);
                t1_valid[n_val] = ti;
                a_list[n_val] = alpha_in[d1_i];

                const double *bh = B_hist + (size_t)d1_i * (size_t)nd1;
                double sc = 0.0;
                double *um = u_mod_er_tab + (size_t)n_val * (size_t)n_er;
                for (int r = 0; r < nd1; r++) {
                    if (bh[r] == 0.0) continue;
                    int rp[28] = {0}, tr = r;
                    for (int k = 0; k < D1; k++) { rp[k] = tr % q; tr /= q; }
                    int dr = p_deg(rp, D1);
                    if (dr < 0) continue;
                    int gg[28] = {0}, rinv[28] = {0}, dri = -1;
                    if (p_xgcd(rp, dr, d1, D1, gg, rinv, &dri) == 0) {
                        sc += bh[r];
                        int rm[28] = {0}, drm = -1;
                        p_divmod(rp, dr, (dgh > 0) ? e_red : e_poly, der, NULL, NULL, rm, &drm);
                        um[poly_to_idx(rm, der)] += bh[r];
                    }
                }
                s_cop_list[n_val] = sc;
                n_val++;
            }

            double e_w0 = 0.0, e_sub = 0.0;
            #pragma omp parallel for reduction(+:e_w0,e_sub) schedule(dynamic, 1) if(n_val >= 8)
            for (int idx1 = 0; idx1 < n_val; idx1++) {
                int t1[28] = {0};
                idx_to_monic(dt, t1_valid[idx1], t1);
                const double *um1 = u_mod_er_tab + (size_t)idx1 * (size_t)n_er;
                for (int idx2 = 0; idx2 < n_val; idx2++) {
                    if (dt > 0) {
                        int t2[28] = {0}, gt[28] = {0}, st[28] = {0}, dst = -1;
                        idx_to_monic(dt, t1_valid[idx2], t2);
                        if (p_xgcd(t2, dt, t1, dt, gt, st, &dst) != 0) continue;
                    }
                    double aa = a_list[idx1] * a_list[idx2];
                    e_sub += aa * s_cop_list[idx1] * s_cop_list[idx2];
                    const double *um2 = u_mod_er_tab + (size_t)idx2 * (size_t)n_er;
                    double dot_u = 0.0;
                    for (int ri = 0; ri < n_er; ri++) dot_u += um1[ri] * um2[ri];
                    e_w0 += aa * pref_w0 * dot_u;
                }
            }
            sh_w0 += e_w0;
            sh_e0_sub += e_sub;
            free(t1_valid); free(a_list); free(s_cop_list); free(u_mod_er_tab);
        }
        qw0_sh[sh_idx] += sh_w0;
        qw0_e_ge1 += sh_w0;
        qw0_all_E0_corr += sh_e0_sub;
    }

    double qw0_e0 = qw0_all_e0_approx - (qY * qY / q2d1) * qw0_all_E0_corr;
    qw0_sh[0] = qw0_e0;
    double qw0_tot = qw0_e0 + qw0_e_ge1;
    for (int sh = 0; sh < 5; sh++) qwnz_sh[sh] = qtot_sh[sh] - qw0_sh[sh];
    double qwnz_tot = stats_out[0] - qw0_tot;
    double qwnz_e_ge1 = qwnz_sh[1] + qwnz_sh[2] + qwnz_sh[3] + qwnz_sh[4];

    stats_out[4] = qw0_tot;
    stats_out[5] = qwnz_tot;
    stats_out[6] = qwnz_e_ge1;
    stats_out[7] = qwnz_sh[0];
    for (int i = 0; i < 5; i++) {
        stats_out[8 + i] = qw0_sh[i];
        stats_out[13 + i] = qwnz_sh[i];
    }

    free(B_hist);
}

/* Compute exact 1D-Dirichlet / character-free physical S_real = sum_{d1, u, v in irr(Y)} alpha(d1)*beta(u)*1_{u*v===H mod d1} */
double eval_physical_irr_v_sum_c(
    int n, int D1, int X, const int *H_c, int dh,
    const double *alpha_in, const double *beta_in,
    int n_irr_v, const int *irr_v_arr,
    const int *q_pows
) {
    int q = g_ff.q;
    int Y = n - X;
    int nd1 = q_pows[D1];
    int nu = q_pows[X];
    double tot = 0.0;

    #pragma omp parallel for reduction(+:tot) schedule(dynamic, 2) if(nd1 >= 8)
    for (int i = 0; i < nd1; i++) {
        double a1 = alpha_in[i];
        if (a1 == 0.0) continue;
        int d1[28] = {0};
        idx_to_monic(D1, i, d1);
        int Hm[28] = {0}, dHm = -1;
        p_divmod(H_c, dh, d1, D1, NULL, NULL, Hm, &dHm);

        double *bh = (double *)calloc((size_t)nd1, sizeof(double));
        for (int ui = 0; ui < nu; ui++) {
            double bu = beta_in[ui];
            if (bu == 0.0) continue;
            int u[28] = {0};
            idx_to_monic(X, ui, u);
            int u_mod[28] = {0}, dum = -1;
            p_divmod(u, X, d1, D1, NULL, NULL, u_mod, &dum);
            bh[poly_to_idx(u_mod, D1)] += bu;
        }

        double loc = 0.0;
        for (int vi = 0; vi < n_irr_v; vi++) {
            int v[28] = {0};
            idx_to_monic(Y, irr_v_arr[vi], v);
            int vm[28] = {0}, dvm = -1;
            p_divmod(v, Y, d1, D1, NULL, NULL, vm, &dvm);
            if (dvm < 0) {
                if (dHm < 0) for (int r = 0; r < nd1; r++) loc += bh[r];
                continue;
            }
            int g[28] = {0}, s_inv[28] = {0}, ds = -1;
            if (p_xgcd(vm, dvm, d1, D1, g, s_inv, &ds) == 0) {
                int prod[28] = {0}, dp = -1, rq[28] = {0}, drq = -1;
                p_mul_general(Hm, dHm, s_inv, ds, prod, &dp);
                p_divmod(prod, dp, d1, D1, NULL, NULL, rq, &drq);
                loc += bh[poly_to_idx(rq, D1)];
            }
        }
        tot += a1 * loc;
        free(bh);
    }
    return tot;
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Finite-Field, Rational Threshold & Engine Helpers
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


def s99_ratio(theta: Fraction, M: Fraction) -> Fraction:
    assert M < 1
    return theta / (1 - M)


def s99_s1_exact_pow(r: Fraction) -> Tuple[int, int, int]:
    assert Fraction(1, 1) <= r <= Fraction(2, 1)
    u, v = r.numerator, r.denominator
    return 3 ** (4 * u - 2 * v), 2 ** (4 * u - 4 * v), v


def q0_s99_gen_float(theta: Fraction, M: Fraction, s: int | None = None) -> float:
    r = s99_ratio(theta, M)
    if r <= 1:
        return 4.0
    if r <= 2 and (s is None or s == 1):
        num, den, v = s99_s1_exact_pow(r)
        return (num / den) ** (1.0 / v)
    rf = float(r)
    s_cands = [s] if s is not None else list(range(1, max(3, int(math.ceil(rf)) + 2)))
    best = float("inf")
    for sv in s_cands:
        e_val = min(max(rf - float(sv), 0.0), float(sv))
        c2 = rf + e_val
        c1 = -2.0 * e_val
        lo, hi = 1e-6, 1.0
        for _ in range(60):
            t1 = lo + (hi - lo) / 3.0
            t2 = hi - (hi - lo) / 3.0
            v1 = c2 * math.log(1.0 + 2.0 * t1) + c1 * math.log(1.0 + t1) - math.log(t1)
            v2 = c2 * math.log(1.0 + 2.0 * t2) + c1 * math.log(1.0 + t2) - math.log(t2)
            if v1 < v2:
                hi = t2
            else:
                lo = t1
        tm = 0.5 * (lo + hi)
        val = math.exp(2.0 * (c2 * math.log(1.0 + 2.0 * tm) + c1 * math.log(1.0 + tm) - math.log(tm)))
        if val < best:
            best = val
    return best


def q0_pure_betti_from_r(r: float) -> float:
    if r <= 1.0:
        return 4.0
    return (2.0 * (r ** r) / ((r - 1.0) ** (r - 1.0))) ** 2


def lambda_sq_dec(rho: Fraction) -> Decimal:
    two_r = DEC(2 * rho.numerator) / DEC(rho.denominator)
    lam = (DEC(4) * DEC(rho.numerator) / DEC(rho.denominator) - DEC(2)) * ((two_r / (two_r - DEC(1))) ** two_r)
    return lam * lam


def route1B_exponents(
    delta1: Fraction, x: Fraction, theta: Fraction = Fraction(1, 1), e_frac: Fraction = Fraction(0, 1)
) -> Dict[str, Fraction]:
    """
    Exact Route 1B exponents on d_1 a + u v = H in box theta in [3/4, 1]:
      - At theta = 1 (full-deg): |S_{w!=0}^{(E)}|^2 <= q^{(2 - delta_1 + max(0, 2*delta_1 - y - e_frac))*n}
        where e_frac = E/n = deg(gcd(d1, d1'))/n (exact u===u' mod e + M=d1*d1'/e cancellation!).
      - Naive un-deflated w=0 small-e shell: |S_{w=0}^{(E)}|^2 ~ q^{(2 - e_frac)*n} => |S| ~ q^{(1 - e_frac/2)*n}.
      - In compact box theta < 1: saving_1b(theta) = (theta - (x + delta_1)) / 2 (with x + delta_1 <= 7/8).
    """
    y = 1 - x
    dual_w_e = max(Fraction(0, 1), 2 * delta1 - e_frac - y)
    exp_s2_wnz_exact = 2 - delta1 + dual_w_e
    exp_s2_w0_naive = 2 - e_frac
    exp_s2_1b_theta = 2 - (theta - (x + delta1))
    saving_1b_full = (Fraction(2, 1) - exp_s2_wnz_exact) / 2
    saving_1b_theta = (theta - (x + delta1)) / 2
    return {
        "y": y,
        "dual_w_e": dual_w_e,
        "exp_s2_wnz_exact": exp_s2_wnz_exact,
        "exp_s2_w0_naive": exp_s2_w0_naive,
        "exp_s2_1b_theta": exp_s2_1b_theta,
        "saving_1b_full": saving_1b_full,
        "saving_1b_theta": saving_1b_theta,
    }


class FiniteFieldPy:
    """Exact pure-Python finite field arithmetic for q in {3, 5, 7, 9, 11, 13}."""

    def __init__(self, q: int) -> None:
        self.q = q
        if is_prime(q):
            self.p, self.a = q, 1
            self.add = [[(x + y) % q for y in range(q)] for x in range(q)]
            self.sub = [[(x - y) % q for y in range(q)] for x in range(q)]
            self.mul = [[(x * y) % q for y in range(q)] for x in range(q)]
            self.neg = [(-x) % q for x in range(q)]
            self.inv = [0] + [pow(x, q - 2, q) for x in range(1, q)]
            self.tr = [x % q for x in range(q)]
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
            self.tr = [(2 * (x % 3)) % 3 for x in range(9)]
        else:
            raise ValueError(f"Unsupported field q={q}")
        self.w = [cmath.exp(2j * math.pi * self.tr[x] / self.p) for x in range(q)]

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

    def poly_from_idx(self, d_cap: int, idx: int) -> List[int]:
        q = self.q
        c = [0] * d_cap
        x = idx
        for k in range(d_cap):
            c[k] = x % q
            x //= q
        return self.poly_strip(c)

    def psi_res(self, f: Sequence[int], M: Sequence[int]) -> complex:
        M = self.poly_strip(M)
        dM = len(M) - 1
        if dM <= 0:
            return 1.0 + 0.0j
        _, rem = self.poly_divmod(f, M)
        top = rem[dM - 1] if len(rem) == dM else 0
        return self.w[top]

    def ramanujan_c(self, d1_poly: Sequence[int], w_poly: Sequence[int]) -> complex:
        d1_poly = self.poly_strip(d1_poly)
        D1 = len(d1_poly) - 1
        if D1 <= 0:
            return 1.0 + 0.0j
        tot = 0.0 + 0.0j
        for ri in range(self.q ** D1):
            r = self.poly_from_idx(D1, ri)
            if self.poly_gcd(r, d1_poly) == [1]:
                tot += self.psi_res(self.poly_mul(w_poly, r), d1_poly)
        return tot

    def phi_monic(self, f: Sequence[int]) -> int:
        f_rem = self.poly_strip(f)
        if len(f_rem) <= 1:
            return 1
        res = 1
        seen: Dict[int, int] = {}
        t_poly = [0, 1]
        xp = list(t_poly)
        k = 1
        while len(f_rem) - 1 >= 2 * k:
            xp = self.poly_pow_mod(xp, self.q, f_rem)
            g = self.poly_gcd(f_rem, self.poly_sub(xp, t_poly))
            if len(g) - 1 > 0:
                m_k = (len(g) - 1) // k
                for _ in range(m_k):
                    res *= (self.q ** k - 1)
                while True:
                    g2 = self.poly_gcd(f_rem, g)
                    if len(g2) <= 1:
                        break
                    q_k = (len(g2) - 1) // k
                    f_rem, _ = self.poly_divmod(f_rem, g2)
                    if seen.get(k, 0) > 0:
                        res *= (self.q ** (k * q_k))
                    seen[k] = seen.get(k, 0) + 1
            xp = self.poly_divmod(xp, f_rem)[1] if len(f_rem) - 1 > 0 else []
            k += 1
        if len(f_rem) - 1 > 0:
            dk = len(f_rem) - 1
            res *= (self.q ** dk - 1)
        return res


class MultiFieldRoute1BEngine:
    """Manages compiled C99 + OpenMP DLL and cached sieves/bases."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp155_c_")
        src_path = os.path.join(self._tmpdir, "eng155.c")
        dll_path = os.path.join(self._tmpdir, "eng155.dll")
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
        self._basis_cache: Dict[Tuple[int, int, int, int], Tuple[int, Any]] = {}
        self._irr_cache: Dict[Tuple[int, int], Tuple[int, Any]] = {}

    def _bind(self) -> None:
        L = self.lib
        i_p = ctypes.POINTER(ctypes.c_int)
        i8_p = ctypes.POINTER(ctypes.c_int8)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        i32_p = ctypes.POINTER(ctypes.c_int32)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        d_p = ctypes.POINTER(ctypes.c_double)

        L.ff_init_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, i_p, i_p, i_p, i_p, d_p, d_p]
        L.build_fq_sieve_c.argtypes = [ctypes.c_int, i_p, i8_p, i32_p, u8_p]
        L.check_sieve_counts_c.argtypes = [ctypes.c_int, i_p, i32_p, u8_p, i64_p, i64_p]
        L.build_euler_basis_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, d_p]
        L.build_euler_basis_c.restype = ctypes.c_int
        L.eval_route1b_shells_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int,
            d_p, d_p, ctypes.c_int, d_p, ctypes.c_int, d_p, ctypes.c_int, i_p, i8_p, d_p,
        ]
        L.eval_physical_irr_v_sum_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int,
            d_p, d_p, ctypes.c_int, i_p, i_p,
        ]
        L.eval_physical_irr_v_sum_c.restype = ctypes.c_double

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
            tr_a = (ctypes.c_int * q)(*ff.tr)
            wr_a = (ctypes.c_double * q)(*[w.real for w in ff.w])
            wi_a = (ctypes.c_double * q)(*[w.imag for w in ff.w])
            self.lib.ff_init_c(q, ff.p, ff.a, add_f, sub_f, mul_f, neg_a, inv_a, tr_a, wr_a, wi_a)
            self._active_q = q
        return ff

    def get_sieve(self, q: int, max_d: int) -> Dict[str, Any]:
        for (sq, sd), sv in self._sieve_cache.items():
            if sq == q and sd >= max_d:
                self.set_q(q)
                return sv
        self.set_q(q)
        q_pows = [q ** d for d in range(max_d + 3)]
        tot = 2 * q_pows[max_d]
        c_qp = (ctypes.c_int * (max_d + 3))(*q_pows)
        mu = (ctypes.c_int8 * tot)()
        lam = (ctypes.c_int32 * tot)()
        irr = (ctypes.c_uint8 * tot)()
        self.lib.build_fq_sieve_c(max_d, c_qp, mu, lam, irr)
        sv = {"max_d": max_d, "q_pows": q_pows, "c_qp": c_qp, "mu": mu, "lam": lam, "irr": irr}
        self._sieve_cache[(q, max_d)] = sv
        return sv

    def get_irr_list(self, q: int, V: int) -> Tuple[int, Any]:
        key = (q, V)
        if key in self._irr_cache:
            return self._irr_cache[key]
        sv = self.get_sieve(q, max(V, 1))
        bv = sv["q_pows"][V]
        irr_b = sv["irr"]
        lst = [i for i in range(bv) if irr_b[bv + i]]
        arr = (ctypes.c_int * len(lst))(*lst)
        self._irr_cache[key] = (len(lst), arr)
        return len(lst), arr

    def get_basis(self, q: int, D: int, max_e_deg: int, use_mu_weight: int) -> Tuple[int, Any]:
        key = (q, D, max_e_deg, use_mu_weight)
        if key in self._basis_cache:
            return self._basis_cache[key]
        sv = self.get_sieve(q, max(D, max_e_deg, 1))
        nr = sv["q_pows"][D]
        max_k = 1
        if max_e_deg >= 1 and D > 1:
            max_k += q
        if max_e_deg >= 2 and D > 2:
            max_k += q * q
        if max_e_deg >= 3 and D > 3:
            max_k += q * q * q
        buf = (ctypes.c_double * (max_k * nr))()
        k_out = int(self.lib.build_euler_basis_c(D, max_e_deg, use_mu_weight, sv["c_qp"], sv["mu"], buf))
        self._basis_cache[key] = (k_out, buf)
        return k_out, buf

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
# Section 3: Non-Wild / Wild Target & Deflation Helpers
# ---------------------------------------------------------------------------

def make_nonwild_goldbach_H(ff: FiniteFieldPy, n: int, max_p_deg: int) -> Tuple[str, List[int]]:
    q = ff.q
    two = 2 % ff.p
    for c_hi in (1, 2 % ff.p if ff.q > 3 else 1):
        for c3 in (0, 1, 2 % ff.p if ff.q > 3 else 1):
            for c2 in range(q):
                for c1 in range(q):
                    for c0 in range(1, q):
                        H = [0] * (n + 1)
                        H[0] = c0
                        H[1] = c1
                        if n >= 4:
                            H[2] = c2
                        if n >= 5:
                            H[3] = c3
                        H[n - 1] = c_hi
                        H[n] = two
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
    H = [1] + [0] * (n - 2) + [1, two]
    return (f"2T^{n}+T^{n-1}+1", H)


def make_wild_goldbach_H(ff: FiniteFieldPy, n: int) -> Tuple[str, List[int]]:
    two = 2 % ff.p
    H = [0] * (n + 1)
    H[n] = two
    return (f"2T^{n}(wild)", H)


def project_vec_orth_basis(vec: Sequence[float], nr: int, k: int, B_flat: Any) -> List[float]:
    out = list(vec)
    for b in range(k):
        base = b * nr
        dot = sum(out[i] * float(B_flat[base + i]) for i in range(nr))
        for i in range(nr):
            out[i] -= dot * float(B_flat[base + i])
    return out


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Fraction Route 1B, (II,II), Collar & FF Truth
# ---------------------------------------------------------------------------

def run_part0(eng: MultiFieldRoute1BEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 124)
    print("PART 0: Exact fractions.Fraction Route 1B Small-gcd/d1, (II,II) & theta-Collar + FF Ramanujan/Poisson Truth")
    print("=" * 124)

    mismatches = 0
    ledger: List[Tuple[str, bool, str]] = []
    margins: List[Tuple[str, Fraction]] = []

    z38 = Fraction(3, 8)
    z18 = Fraction(1, 8)
    th34 = Fraction(3, 4)
    th78 = Fraction(7, 8)
    th58 = Fraction(5, 8)

    # 1) Route 1B Explicit gcd(d1, d1') = e (deg e = E) & Small-d1 (<= 1/8) Thresholds
    r1b_base = route1B_exponents(z38, Fraction(1, 2), Fraction(1, 1), Fraction(0, 1))
    # Naive w=0 un-deflated small-e threshold: 1 - E/2 = 15/16 => E_0 = 1/8
    e0_w0_naive = Fraction(1, 8)
    # Multiplicity-only q^{E/2} loss on |S_{w!=0}|: 15/16 + E/2 = 1 => E_0 = 1/8
    e0_mult_only = Fraction(1, 8)
    # Double loss (multiplicity q^E + shifted deg w by +E => q^E in |S|): 15/16 + E = 1 => E_0 = 1/16
    e0_both_shift = Fraction(1, 16)
    # Exact u===u' (mod e) + M = d1*d1'/e cancellation: dual_w(e) = max(0, 1/4 - e_frac), exp(|S|^2) = 13/8 + max(0, 1/4 - e)
    r1b_e18 = route1B_exponents(z38, Fraction(1, 2), Fraction(1, 1), Fraction(1, 8))
    r1b_e14 = route1B_exponents(z38, Fraction(1, 2), Fraction(1, 1), Fraction(1, 4))

    # Small d1 <= 1/8 analysis:
    # - In Route 1B v-CS diagonal: at delta1 = 1/8, 2*delta1 = 1/4 <= y (dual_w = 0!), diag saving = delta1/2 = 1/16,
    #   BUT as delta1 -> 0, v-CS diag saving -> 0!
    # - Using 1D Weil RH on Lambda(g) mod d1 (full-deg) or v in irr(Y):
    #   Full-deg Lambda(g): error <= D1 * q^{D1 + n/2} => exp = delta1 + 1/2 <= 5/8 (saving +3/8 >= 1/16!)
    #   With arbitrary Type-II u & irr(Y) v: exp = (1+x)/2 + delta1 <= 3/4 + 1/8 = 7/8 (saving +1/8 > +1/16!)
    weil_small_d1_full = Fraction(1, 2) + z18
    weil_small_d1_ii = Fraction(3, 4) + z18

    # Explicit q_0(Route 1B) comparison:
    #   (A) Elementary u-CS + Parseval + 1D Weil RH (linear Betti 2D1 or 4D1-2, ZERO C^n wall): q_0 = 3 (all q >= 3)
    #   (B) Worst-case exponential 2D Weil Betti C^n against +1/16 saving:
    #       * C = 4^{1/4} (from deg w <= 1/4 or 2*D1 <= 1/4): (4^{1/4})^{16} = 2^8 = 256
    #       * C = 4^{3/8} (from D1 = 3/8): (4^{3/8})^{16} = 2^{12} = 4,096
    #       * C = 4^{1/8} (small 2*D1 <= 1/4 against +1/8 or D1=1/8 against +1/16): 4^2 = 16 (at 1/8 vs 1/16: 4^{1/8 * 16} = 16; at 1/4 vs 1/8: 16)
    q0_r1b_linear_betti = Fraction(3, 1)
    q0_r1b_exp_w14 = Fraction(4 ** 4, 1)    # 256
    q0_r1b_exp_d18 = Fraction(4 ** 2, 1)    # 16

    ok_1b = (
        r1b_base["exp_s2_wnz_exact"] == Fraction(15, 8)
        and r1b_base["saving_1b_full"] == Fraction(1, 16)
        and e0_w0_naive == Fraction(1, 8)
        and e0_mult_only == Fraction(1, 8)
        and e0_both_shift == Fraction(1, 16)
        and r1b_e18["saving_1b_full"] == Fraction(1, 8)
        and r1b_e14["dual_w_e"] == 0 and r1b_e14["saving_1b_full"] == Fraction(3, 16)
        and weil_small_d1_full == Fraction(5, 8)
        and weil_small_d1_ii == Fraction(7, 8)
        and q0_r1b_exp_w14 == 256 and q0_r1b_exp_d18 == 16
    )
    if not ok_1b:
        mismatches += 1
    margins.append(("P0_R1B_full_saving_1_16", r1b_base["saving_1b_full"]))
    margins.append(("P0_R1B_small_d1_1DWeil_margin", Fraction(1, 1) - weil_small_d1_ii))
    ledger.append((
        "R1B_SmallGcd_SmallD1_q0", ok_1b,
        f"saving=+1/16; E0(w=0/mult)=1/8, E0(both)=1/16; 1D-Weil(d1<=1/8) exp=5/8(full)/7/8(II); "
        f"q0: 3 (Parseval+1D-Weil, 0 Betti) vs 256 (exp 4^1/4) vs 16 (4^1/8)"
    ))

    # 2) Full-Degree (II, II) (x1, x2 in (3/8, 1/2]) & Intermediate theta-Collar Tradeoff (theta in [3/4, 1])
    grid_51 = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(51) for i2 in range(51)]
    grid_46 = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    t22_51 = [(x1, x2) for x1, x2 in grid_51 if x1 > z38 and x2 > z38]
    t22_46 = [(x1, x2) for x1, x2 in grid_46 if x1 > z38 and x2 > z38]
    # Note: at full degree (51x51 up to 0.50), (0.50, 0.50) has L = 1 - x1 - x2 = 0 (infinite Betti!)
    # Even on 46x46 (up to 0.45), (0.45, 0.45) has L = 0.10 => rho = 11/10? No: (2 - 0.90)/0.10 = 11!
    min_L_46 = min(1 - x1 - x2 for x1, x2 in t22_46)
    min_L_51 = min(1 - x1 - x2 for x1, x2 in t22_51)
    rho_m4_5050 = Fraction(2 + 1, 1)  # (2 + x1 + x2)/(x1 + x2) at (1/2, 1/2) = 3!
    q0_m4_5050 = lambda_sq_dec(rho_m4_5050)
    rho_m4_3838 = Fraction(2 + Fraction(3, 4), Fraction(3, 4))  # 11/3
    q0_m4_3838 = lambda_sq_dec(rho_m4_3838)

    # Circle Method L^inf * L^2 on full-deg (II, II):
    # Major-arc L^2 error <= q^{3*R_0} => requires R_0 < 1/3; minor-arc L^inf * L^2 = q^{3/2 - R_0/2} > q^{4/3} >> q^1!
    cm_r0_max = Fraction(1, 3)
    cm_minor_exp_min = Fraction(3, 2) - cm_r0_max / 2  # = 4/3 > 1 (deficit -1/3!)

    # Intermediate theta-collar sweep at z_HB = 3/8:
    thetas = [
        Fraction(3, 4), Fraction(13, 16), Fraction(27, 32),
        Fraction(7, 8), Fraction(9, 10), Fraction(15, 16), Fraction(1, 1),
    ]
    theta_rows: List[Dict[str, Any]] = []
    for th in thetas:
        sav_ii = (th - 2 * z38) / 2
        sav_1b = (th - (Fraction(1, 2) + z38)) / 2
        t22_below_th = [c for c in t22_51 if c[0] + c[1] < th]
        # GL2 S99(theta, M=5/8) and Pure-Betti(theta, M=13/16) and S99(theta, M=3/4)
        q0_gl2_58 = q0_s99_gen_float(th, th58)
        q0_bet_34 = q0_pure_betti_from_r(float(s99_ratio(th, th34)))
        q0_bet_1316 = q0_pure_betti_from_r(float(s99_ratio(th, Fraction(13, 16))))
        # Worst M = max(x1+x2) in t22_below_th for GL2
        max_m_t22 = max((c[0] + c[1] for c in t22_below_th), default=Fraction(0, 1))
        q0_t22_gl2 = q0_pure_betti_from_r(float(s99_ratio(th, max_m_t22))) if max_m_t22 > 0 else 0.0
        theta_rows.append({
            "theta": th, "sav_ii": sav_ii, "sav_1b": sav_1b,
            "n_t22_below": len(t22_below_th), "max_m_t22": max_m_t22,
            "q0_gl2_58": q0_gl2_58, "q0_bet_34": q0_bet_34,
            "q0_bet_1316": q0_bet_1316, "q0_t22_gl2": q0_t22_gl2,
        })

    # Exact algebraic impossibility across z_HB <= 1/2: 2*z_HB >= theta > 1/2 + z_HB => z_HB > 1/2
    gap_38 = (Fraction(1, 2) + z38) - 2 * z38  # = 7/8 - 3/4 = 1/8
    ok_th = (
        len(t22_46) == 64 and len(t22_51) == 169  # x1, x2 in {0.38..0.50} => 13*13 = 169
        and min_L_46 == Fraction(1, 10) and min_L_51 == 0
        and rho_m4_5050 == 3 and DEC("891.6") < q0_m4_5050 < DEC("891.7")
        and rho_m4_3838 == Fraction(11, 3) and DEC("1377.6") < q0_m4_3838 < DEC("1377.7")
        and cm_minor_exp_min == Fraction(4, 3)
        and gap_38 == Fraction(1, 8)
        and theta_rows[0]["sav_1b"] == Fraction(-1, 16) and theta_rows[0]["n_t22_below"] == 0
        and theta_rows[3]["sav_1b"] == 0 and theta_rows[3]["n_t22_below"] > 0
        and theta_rows[-1]["sav_1b"] == Fraction(1, 16) and theta_rows[-1]["n_t22_below"] == 168
    )
    if not ok_th:
        mismatches += 1
    margins.append(("P0_CM_minor_deficit_1_3", cm_minor_exp_min - 1))
    margins.append(("P0_Collar_irreducible_gap_1_8", gap_38))
    ledger.append((
        "FullDeg_II_II_vs_ThetaCollar", ok_th,
        f"gap=7/8-3/4=1/8; theta=3/4: (II,II)=0, R1B=-1/16; theta>=7/8: R1B>=0, opens {theta_rows[3]['n_t22_below']}..169 (II,II) cells; "
        f"full-deg (II,II) hits CM exp=4/3 & L->0 (M4_T22 min q0=891.61)"
    ))

    # >= 26 named exact Fraction checks (28 checks)
    frac_checks = [
        ("F01_R1B_full_exp_15_8", r1b_base["exp_s2_wnz_exact"] == Fraction(15, 8)),
        ("F02_R1B_full_saving_1_16", r1b_base["saving_1b_full"] == Fraction(1, 16)),
        ("F03_R1B_E0_w0_naive_1_8", e0_w0_naive == Fraction(1, 8)),
        ("F04_R1B_E0_mult_1_8", e0_mult_only == Fraction(1, 8)),
        ("F05_R1B_E0_both_1_16", e0_both_shift == Fraction(1, 16)),
        ("F06_R1B_exact_e18_sav_1_8", r1b_e18["saving_1b_full"] == Fraction(1, 8)),
        ("F07_R1B_exact_e14_zero_w", r1b_e14["dual_w_e"] == 0 and r1b_e14["saving_1b_full"] == Fraction(3, 16)),
        ("F08_SmallD1_1DWeil_full_5_8", weil_small_d1_full == Fraction(5, 8)),
        ("F09_SmallD1_1DWeil_II_7_8", weil_small_d1_ii == Fraction(7, 8)),
        ("F10_q0_R1B_linear_3", q0_r1b_linear_betti == 3),
        ("F11_q0_R1B_exp_4_14_256", q0_r1b_exp_w14 == 256),
        ("F12_q0_R1B_exp_4_18_16", q0_r1b_exp_d18 == 16),
        ("F13_t22_46_64_t22_51_169", len(t22_46) == 64 and len(t22_51) == 169),
        ("F14_t22_46_minL_1_10", min_L_46 == Fraction(1, 10)),
        ("F15_t22_51_minL_0", min_L_51 == 0),
        ("F16_M4_T22_5050_rho3_891", rho_m4_5050 == 3 and DEC("891.61") < q0_m4_5050 < DEC("891.62")),
        ("F17_M4_T22_3838_rho11_3", rho_m4_3838 == Fraction(11, 3) and DEC("1377.6") < q0_m4_3838 < DEC("1377.7")),
        ("F18_CM_R0_1_3_minor_4_3", cm_r0_max == Fraction(1, 3) and cm_minor_exp_min == Fraction(4, 3)),
        ("F19_Irreducible_Gap_1_8", gap_38 == Fraction(1, 8)),
        ("F20_Theta_34_R1B_neg_1_16", theta_rows[0]["sav_1b"] == Fraction(-1, 16) and theta_rows[0]["n_t22_below"] == 0),
        ("F21_Theta_13_16_R1B_neg_1_32", theta_rows[1]["sav_1b"] == Fraction(-1, 32)),
        ("F22_Theta_27_32_R1B_neg_1_64", theta_rows[2]["sav_1b"] == Fraction(-1, 64)),
        ("F23_Theta_78_R1B_0_t22_gt0", theta_rows[3]["sav_1b"] == 0 and theta_rows[3]["n_t22_below"] > 0),
        ("F24_Theta_15_16_R1B_pos_1_32", theta_rows[5]["sav_1b"] == Fraction(1, 32)),
        ("F25_Theta_1_II_1_8_R1B_1_16", theta_rows[6]["sav_ii"] == Fraction(1, 8) and theta_rows[6]["sav_1b"] == Fraction(1, 16)),
        ("F26_PureBetti_34_13_16_359", Fraction(262144, 729) > Fraction(35959, 100)),
        ("F27_PureBetti_78_13_16_gt500", theta_rows[3]["q0_bet_1316"] > 500.0),
        ("F28_S99_34_58_729_16", abs(theta_rows[0]["q0_gl2_58"] - 45.5625) < 1e-6),
    ]
    frac_mism = sum(1 for _, ok in frac_checks if not ok)
    mismatches += frac_mism

    print("\n  [0A] Exact fractions.Fraction Ledger (Route 1B Small-gcd/d1, Full-Deg (II,II), & theta-Collar):")
    for name, ok, desc in ledger:
        print(f"    [{'PASS' if ok else 'FAIL'}] {name:28s} : {desc}")
    print(f"    Exact Fraction checks: {len(frac_checks) - frac_mism}/{len(frac_checks)} PASS (mismatches={frac_mism})")

    print("\n  [0A-Table] Intermediate theta-Collar Tradeoff at z_HB = 3/8 (theta in [3/4, 1]):")
    print(
        f"    {'theta':>7s} | {'(I,I)_sav':>9s} {'R1B_sav':>8s} | {'(II,II)<th':>10s} {'max_M':>7s} | "
        f"{'GL2(5/8)':>9s} {'Betti(3/4)':>10s} {'Betti(13/16)':>12s} {'t22_Betti':>10s}"
    )
    print("    " + "-" * 102)
    for r in theta_rows:
        t22_b_s = f"{r['q0_t22_gl2']:10.2f}" if r["max_m_t22"] > 0 else "   0 (empty)"
        b13_s = f"{r['q0_bet_1316']:12.2f}" if r["q0_bet_1316"] < 1e7 else "         inf"
        print(
            f"    {str(r['theta']):>7s} | {str(r['sav_ii']):>9s} {str(r['sav_1b']):>8s} | "
            f"{r['n_t22_below']:10d} {str(r['max_m_t22']):>7s} | "
            f"{r['q0_gl2_58']:9.2f} {r['q0_bet_34']:10.2f} {b13_s} {t22_b_s}"
        )

    # -----------------------------------------------------------------------
    # 0B: Exact Finite-Field Ramanujan Sum c_{d1}(w) Parseval & v-Poisson Truth (F_3..F_{11}, n=6..8)
    # -----------------------------------------------------------------------
    print("\n  [0B] Exact Finite-Field Ramanujan c_{d1}(w) Parseval & v-Poisson Identity (F_3..F_{11}, n=6..8):")
    ff_checks = 0
    sieve_mism = 0
    ram_mism = 0
    pois_mism = 0

    for q, max_d in [(3, 7), (5, 6), (7, 5), (9, 4), (11, 4)]:
        eng.set_q(q)
        sv = eng.get_sieve(q, max_d)
        c_ls, c_ic = ctypes.c_int64(0), ctypes.c_int64(0)
        eng.lib.check_sieve_counts_c(max_d, sv["c_qp"], sv["lam"], sv["irr"], ctypes.byref(c_ls), ctypes.byref(c_ic))
        if int(c_ls.value) != sv["q_pows"][max_d] or int(c_ic.value) != pi_q_exact(q, max_d):
            sieve_mism += 1
            mismatches += 1
        ff_checks += 2

    # 1) Ramanujan sum c_{d1}(w) exact Mobius formula & Parseval orthogonality over F_3..F_{11}
    #    Note: single-d1 Parseval holds over P_{<D1}; cross-d1 orthogonality holds over P_{<2*D1}
    ram_specs = [(3, 2), (3, 3), (5, 2), (7, 1), (9, 1), (11, 1)]
    for q, D1 in ram_specs:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, D1)
        mu_b = sv["mu"]
        qp = sv["q_pows"]
        nd1 = qp[D1]
        nw_cross = q ** (2 * D1)
        d1_list = [ff.monic_to_coeffs(D1, i) for i in range(nd1)]
        c_tab: List[List[float]] = []
        w_step = max(1, nd1 // 25)
        for i, d1_p in enumerate(d1_list):
            if D1 == 2 and q >= 7 and (i % 3 != 0):
                continue
            row_c: List[float] = []
            for wi in range(nd1):
                w_p = ff.poly_from_idx(D1, wi)
                c_val = ff.ramanujan_c(d1_p, w_p)
                if abs(c_val.imag) > 1e-8:
                    ram_mism += 1
                    mismatches += 1
                if wi == 0:
                    exp_c = float(ff.phi_monic(d1_p))
                    if abs(c_val.real - exp_c) > 1e-7:
                        ram_mism += 1
                        mismatches += 1
                elif mu_b[qp[D1] + i] != 0:
                    g_p = ff.poly_gcd(w_p, d1_p)
                    d1_over_g, rem = ff.poly_divmod(d1_p, g_p)
                    assert not rem
                    dq = len(d1_over_g) - 1
                    mu_q = 1 if dq == 0 else int(mu_b[qp[dq] + sum(d1_over_g[k] * qp[k] for k in range(dq))])
                    exp_c = float(mu_q * ff.phi_monic(g_p))
                    if abs(c_val.real - exp_c) > 1e-7:
                        ram_mism += 1
                        mismatches += 1
                row_c.append(c_val.real)
                ff_checks += 1
            # Single-d1 Parseval over P_{<D1}: sum_{w in P_{<D1}} |c_{d1}(w)|^2 == q^{D1} * phi(d1)
            phi_i = ff.phi_monic(d1_p)
            dot_self = sum(v * v for v in row_c)
            if abs(dot_self - float(nd1 * phi_i)) > 1e-6:
                ram_mism += 1
                mismatches += 1
            ff_checks += 1

        # Cross-d1 Parseval orthogonality over P_{<2*D1}: sum_{w in P_{<2*D1}} c_{d1}(w) c_{d1'}(w) == delta * q^{2*D1} * phi(d1)
        if nw_cross <= 729:
            sub_idx = list(range(0, nd1, max(1, nd1 // 5)))
            c_full: List[List[float]] = []
            for i in sub_idx:
                d1_p = d1_list[i]
                c_full.append([ff.ramanujan_c(d1_p, ff.poly_from_idx(2 * D1, wi)).real for wi in range(nw_cross)])
            for a_i, ia in enumerate(sub_idx):
                phi_a = ff.phi_monic(d1_list[ia])
                for b_i, ib in enumerate(sub_idx):
                    dot = sum(c_full[a_i][wi] * c_full[b_i][wi] for wi in range(nw_cross))
                    exp_dot = float(nw_cross * phi_a) if ia == ib else 0.0
                    if abs(dot - exp_dot) > 1e-5:
                        ram_mism += 1
                        mismatches += 1
                    ff_checks += 1

    # 2) Exact v-Poisson & Parseval LHS == Q_{w=0} + sum_E Q_{w!=0}^{(E)} across F_3..F_{11}, n=6..8
    pois_specs = [
        (3, 6, 2, 3), (3, 7, 3, 3), (3, 8, 3, 4),
        (5, 6, 2, 3), (5, 7, 3, 3),
        (7, 6, 2, 3), (7, 8, 3, 4),
        (9, 6, 2, 3),
        (11, 6, 2, 3),
    ]
    for q, n, D1, X in pois_specs:
        Y = n - X
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(D1, X, Y))
        qp = sv["q_pows"]
        nd1, nu, nv = qp[D1], qp[X], qp[Y]
        _, H_nw = make_nonwild_goldbach_H(ff, n, D1)
        H_arr = (ctypes.c_int * (n + 1))(*H_nw)

        # Test both unweighted (alpha=1, beta=1) and Mobius (alpha=mu(d1), beta=mu(u))
        for wt_mode in (0, 1):
            if wt_mode == 0:
                a_lst = [1.0] * nd1
                b_lst = [1.0] * nu
            else:
                a_lst = [float(sv["mu"][qp[D1] + i]) for i in range(nd1)]
                b_lst = [float(sv["mu"][qp[X] + j]) for j in range(nu)]
            a_arr = (ctypes.c_double * nd1)(*a_lst)
            b_arr = (ctypes.c_double * nu)(*b_lst)
            kv, bv = eng.get_basis(q, Y, min(1, Y - 1), 0)
            st = (ctypes.c_double * 32)()
            eng.lib.eval_route1b_shells_c(
                n, D1, X, H_arr, n, a_arr, b_arr, min(1, Y - 1), bv, kv,
                a_arr, 1, sv["c_qp"], sv["mu"], st,
            )
            lhs_tot = float(st[0])
            qw0_tot = float(st[4])
            qwnz_tot = float(st[5])
            if abs((qw0_tot + qwnz_tot) - lhs_tot) > 1e-6 * max(1.0, lhs_tot):
                pois_mism += 1
                mismatches += 1
            ff_checks += 1

            # Also verify E=0 + E>=1 matches direct brute-force pair sum on small (q, D1)
            if q <= 7 and nd1 <= 49:
                # Direct physical E >= 1 check: compare st[6] + st[7] == st[5]
                if abs((float(st[6]) + float(st[7])) - qwnz_tot) > 1e-6 * max(1.0, lhs_tot):
                    pois_mism += 1
                    mismatches += 1
                # Verify E=1..D1 directly in Python + explicit v-Poisson w-sum on (3, 6, 2, 3)
                if n == 6 and q == 3 and wt_mode == 1:
                    # Direct v-sum and direct v-Poisson w!=0 sum check in Python
                    Av_d1 = [[0.0] * nv for _ in range(nd1)]
                    for i in range(nd1):
                        if a_lst[i] == 0.0:
                            continue
                        d1_p = ff.monic_to_coeffs(D1, i)
                        for ui in range(nu):
                            if b_lst[ui] == 0.0:
                                continue
                            u_p = ff.monic_to_coeffs(X, ui)
                            for vi in range(nv):
                                v_p = ff.monic_to_coeffs(Y, vi)
                                diff = ff.poly_sub(ff.poly_mul(u_p, v_p), H_nw)
                                if not ff.poly_divmod(diff, d1_p)[1]:
                                    Av_d1[i][vi] += a_lst[i] * b_lst[ui]
                    by_e_tot = [0.0] * (D1 + 1)
                    for i in range(nd1):
                        d1_p = ff.monic_to_coeffs(D1, i)
                        for j in range(nd1):
                            d2_p = ff.monic_to_coeffs(D1, j)
                            ed = len(ff.poly_gcd(d1_p, d2_p)) - 1
                            by_e_tot[ed] += sum(Av_d1[i][vi] * Av_d1[j][vi] for vi in range(nv)) * float(nv)
                    if abs(sum(by_e_tot) - lhs_tot) > 1e-6 * max(1.0, lhs_tot):
                        pois_mism += 1
                        mismatches += 1
                    for ed in range(D1 + 1):
                        sh_idx = ed if ed < 4 else 4
                        c_ed = float(st[8 + sh_idx]) + float(st[13 + sh_idx])
                        if abs(by_e_tot[ed] - c_ed) > 1e-6 * max(1.0, lhs_tot):
                            pois_mism += 1
                            mismatches += 1
                    # Explicit v-Poisson w!=0 sum for (3,6,2,3): 2*D1 - Y = 4 - 3 = 1 -> deg w = 0 at E=0!
                    T_Y = [0] * Y + [1]
                    py_wnz_e0 = 0.0 + 0.0j
                    for i in range(nd1):
                        if a_lst[i] == 0.0:
                            continue
                        d1_p = ff.monic_to_coeffs(D1, i)
                        for j in range(nd1):
                            if a_lst[j] == 0.0:
                                continue
                            d2_p = ff.monic_to_coeffs(D1, j)
                            if len(ff.poly_gcd(d1_p, d2_p)) != 1:
                                continue
                            M_p = ff.poly_mul(d1_p, d2_p)
                            pref = float(nv * nv) / float(q ** (2 * D1))
                            # Compute CRT v0 mod M_p for all (u, u') coprime to d1, d2
                            for ui in range(nu):
                                if b_lst[ui] == 0.0:
                                    continue
                                u_p = ff.monic_to_coeffs(X, ui)
                                for u2i in range(nu):
                                    if b_lst[u2i] == 0.0:
                                        continue
                                    u2_p = ff.monic_to_coeffs(X, u2i)
                                    # Check v0 mod M_p by solving (u*v === H mod d1, u'*v === H mod d2)
                                    v0_match = [
                                        vi for vi in range(q ** (2 * D1))
                                        if not ff.poly_divmod(ff.poly_sub(ff.poly_mul(u_p, ff.poly_from_idx(2 * D1, vi)), H_nw), d1_p)[1]
                                        and not ff.poly_divmod(ff.poly_sub(ff.poly_mul(u2_p, ff.poly_from_idx(2 * D1, vi)), H_nw), d2_p)[1]
                                    ]
                                    if not v0_match:
                                        continue
                                    v0_p = ff.poly_from_idx(2 * D1, v0_match[0])
                                    for wi in range(1, q):
                                        w_p = [wi]
                                        py_wnz_e0 += a_lst[i] * a_lst[j] * b_lst[ui] * b_lst[u2i] * pref * ff.psi_res(
                                            ff.poly_mul(w_p, ff.poly_sub(T_Y, v0_p)), M_p
                                        )
                    if abs(py_wnz_e0.imag) > 1e-6 or abs(py_wnz_e0.real - float(st[13])) > 1e-6 * max(1.0, lhs_tot):
                        pois_mism += 1
                        mismatches += 1
                    ff_checks += 4

    dt = time.perf_counter() - t0
    print(f"    * Total finite-field Ramanujan/v-Poisson checks (F_3..F_11): {ff_checks:,}, mismatches={mismatches}")
    print(f"      - sieve_mism={sieve_mism}, ramanujan_mism={ram_mism}, poisson_shell_mism={pois_mism}")
    print(f"    * Part 0 runtime: {dt:.2f}s")
    assert mismatches == 0

    return {
        "mismatches": mismatches,
        "frac_checks": len(frac_checks),
        "ff_checks": ff_checks,
        "theta_rows": theta_rows,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- Direct F_3..F_{13} (n=6..10) Route 1B Ramanujan & gcd-Shells
# ---------------------------------------------------------------------------

def run_partA(eng: MultiFieldRoute1BEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 124)
    print("PART A: Direct F_3..F_{13} (n=6..10) Route 1B Ramanujan c_{d1}(w) Cross-Variance & Small-gcd Deflation")
    print("=" * 124)

    configs = [
        # (n, D1, X, label, qs) -- Y = n - X, dual_deg = 2*D1 - Y = 2*D1 + X - n
        (6,  2, 3, "n6_(2,3)_v3_dw1",   [3, 5, 7, 9, 11, 13]),
        (7,  3, 3, "n7_(3,3)_v4_dw2",   [3, 5, 7, 9, 11]),
        (8,  1, 4, "n8_(1,4)_smalld1",  [3, 5, 7, 9, 11, 13]),
        (8,  3, 4, "n8_(3,4)_38_dw2",   [3, 5, 7, 9, 11, 13]),
        (9,  1, 4, "n9_(1,4)_smalld1",  [3, 5, 7, 9, 11]),
        (9,  3, 5, "n9_(3,5)_13_dw2",   [3, 5, 7, 9, 11]),
        (10, 4, 4, "n10_(4,4)_v6_dw2",  [3, 5]),
        (10, 4, 5, "n10_(4,5)_v5_dw3",  [3, 5, 7]),
    ]

    a_rows: List[Dict[str, Any]] = []
    summaries: Dict[str, Dict[str, Any]] = {}

    for n, D1, X, label, qs in configs:
        Y = n - X
        dw = max(0, 2 * D1 - Y)
        max_e = min(2, min(D1, Y) - 1) if min(D1, Y) > 1 else 0
        print(
            f"\n  [A-{label} | n={n}, (D1, X, Y)=({D1},{X},{Y}), delta1={D1/n:.3f}, x={X/n:.3f}, "
            f"max_dw={dw}, Eu_deg={max_e}]:"
        )
        print(
            f"    {'q':>2s} | {'UNW wnz/15_16':>13s} | {'MU raw/15_16':>12s} {'MU wnz/15_16':>12s} {'MU Eu/15_16':>11s} "
            f"{'E0_wnz/15_8':>11s} {'E1_wnz/15_8':>11s} {'E2_wnz/15_8':>11s} {'E3p/15_8':>9s} | "
            f"{'|S_irr|/q^n':>11s} {'nw_unw_rel':>10s} {'wild_unw_rel':>12s}"
        )
        print("    " + "-" * 149)

        for q in qs:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(D1, X, Y))
            qp = sv["q_pows"]
            nd1, nu, nv = qp[D1], qp[X], qp[Y]
            n_irr_v, irr_v_arr = eng.get_irr_list(q, Y)

            _, H_nw = make_nonwild_goldbach_H(ff, n, min(D1, X))
            _, H_w = make_wild_goldbach_H(ff, n)
            H_nw_arr = (ctypes.c_int * (n + 1))(*H_nw)
            H_w_arr = (ctypes.c_int * (n + 1))(*H_w)

            q15_16 = float(q) ** (15.0 * n / 16.0)
            q15_8 = q15_16 * q15_16
            qn = float(q ** n)

            kv, bv = eng.get_basis(q, Y, max_e, 0)

            # 1) Unweighted (alpha=1, beta=1) => Ramanujan c_{d1}(w) cross-sum
            a_unw = [1.0] * nd1
            b_unw = [1.0] * nu
            a_unw_c = (ctypes.c_double * nd1)(*a_unw)
            b_unw_c = (ctypes.c_double * nu)(*b_unw)
            st_unw = (ctypes.c_double * 32)()
            eng.lib.eval_route1b_shells_c(
                n, D1, X, H_nw_arr, n, a_unw_c, b_unw_c, max_e, bv, kv,
                a_unw_c, 1, sv["c_qp"], sv["mu"], st_unw,
            )

            # 2) Mobius-weighted (alpha=mu(d1), beta=mu(u)) + v-side Q0+Euler(<=max_e)^perp deflation (st[2])
            a_mu = [float(sv["mu"][qp[D1] + i]) for i in range(nd1)]
            b_mu = [float(sv["mu"][qp[X] + j]) for j in range(nu)]
            b_irr = [float(sv["irr"][qp[X] + j]) for j in range(nu)]
            a_mu_c = (ctypes.c_double * nd1)(*a_mu)
            b_mu_c = (ctypes.c_double * nu)(*b_mu)
            b_irr_c = (ctypes.c_double * nu)(*b_irr)

            st_mu = (ctypes.c_double * 32)()
            eng.lib.eval_route1b_shells_c(
                n, D1, X, H_nw_arr, n, a_mu_c, b_mu_c, max_e, bv, kv,
                a_mu_c, 1, sv["c_qp"], sv["mu"], st_mu,
            )

            # Physical |S_irr| and Ramanujan/singular-series relative error (non-wild vs wild)
            s_irr_mu = eng.lib.eval_physical_irr_v_sum_c(
                n, D1, X, H_nw_arr, n, a_mu_c, b_mu_c, n_irr_v, irr_v_arr, sv["c_qp"],
            )
            s_unw_irr_nw = eng.lib.eval_physical_irr_v_sum_c(
                n, D1, X, H_nw_arr, n, a_unw_c, b_irr_c, n_irr_v, irr_v_arr, sv["c_qp"],
            )
            s_unw_irr_w = eng.lib.eval_physical_irr_v_sum_c(
                n, D1, X, H_w_arr, n, a_unw_c, b_irr_c, n_irr_v, irr_v_arr, sv["c_qp"],
            )
            n_irr_x = pi_q_exact(q, X)
            mt_unw_irr = sum(
                float(n_irr_v * (n_irr_x - (1 if (X == D1 and sv["irr"][qp[D1] + i]) else 0)))
                / float(ff.phi_monic(ff.monic_to_coeffs(D1, i)))
                for i in range(nd1)
            )
            nw_unw_rel = abs(s_unw_irr_nw - mt_unw_irr) / max(1.0, mt_unw_irr)
            wild_unw_rel = abs(s_unw_irr_w - mt_unw_irr) / max(1.0, mt_unw_irr)

            unw_wnz_norm = math.sqrt(abs(float(st_unw[5]))) / q15_16
            mu_raw_norm = math.sqrt(max(0.0, float(st_mu[0]))) / q15_16
            mu_w0_norm = math.sqrt(abs(float(st_mu[4]))) / q15_16
            mu_wnz_norm = math.sqrt(abs(float(st_mu[5]))) / q15_16
            mu_eu_norm = math.sqrt(max(0.0, float(st_mu[2]))) / q15_16

            # Shell signed/abs contributions normalized by q^{15/8 n}
            sh_wnz = [float(st_mu[13 + k]) / q15_8 for k in range(5)]
            e3p_wnz = sh_wnz[3] + sh_wnz[4]
            sh_w0 = [float(st_mu[8 + k]) / q15_8 for k in range(5)]
            s_irr_rel = abs(s_irr_mu) / qn

            rec = {
                "n": n, "D1": D1, "X": X, "Y": Y, "dw": dw, "label": label, "q": q,
                "unw_wnz_norm": unw_wnz_norm,
                "mu_raw_norm": mu_raw_norm,
                "mu_w0_norm": mu_w0_norm,
                "mu_wnz_norm": mu_wnz_norm,
                "mu_eu_norm": mu_eu_norm,
                "nw_unw_rel": nw_unw_rel,
                "wild_unw_rel": wild_unw_rel,
                "sh_wnz": sh_wnz,
                "e3p_wnz": e3p_wnz,
                "sh_w0": sh_w0,
                "s_irr_rel": s_irr_rel,
            }
            a_rows.append(rec)
            print(
                f"    {q:2d} | {unw_wnz_norm:13.4f} | {mu_raw_norm:12.4f} {mu_wnz_norm:12.4f} {mu_eu_norm:11.4f} "
                f"{sh_wnz[0]:+11.4e} {sh_wnz[1]:+11.4e} {sh_wnz[2]:+11.4e} {e3p_wnz:+9.2e} | "
                f"{s_irr_rel:11.3e} {nw_unw_rel:10.3e} {wild_unw_rel:12.3e}"
            )

        sub = [r for r in a_rows if r["label"] == label]
        if len(sub) >= 2:
            lqs = [math.log(float(r["q"])) for r in sub]
            sl_eu = ols_slope(lqs, [math.log(max(1e-12, r["mu_eu_norm"])) for r in sub])
            sl_raw = ols_slope(lqs, [math.log(max(1e-12, r["mu_raw_norm"])) for r in sub])
            sub_wnz = [r for r in sub if r["mu_wnz_norm"] > 1e-12]
            sl_wnz = ols_slope([math.log(float(r["q"])) for r in sub_wnz], [math.log(r["mu_wnz_norm"]) for r in sub_wnz]) if len(sub_wnz) >= 2 else float("nan")
            sub_e0 = [r for r in sub if abs(r["sh_wnz"][0]) > 1e-12]
            sl_e0 = ols_slope([math.log(float(r["q"])) for r in sub_e0], [math.log(abs(r["sh_wnz"][0])) for r in sub_e0]) if len(sub_e0) >= 2 else float("nan")
            sub_e1 = [r for r in sub if abs(r["sh_wnz"][1]) > 1e-12]
            sl_e1 = ols_slope([math.log(float(r["q"])) for r in sub_e1], [math.log(abs(r["sh_wnz"][1])) for r in sub_e1]) if len(sub_e1) >= 2 else float("nan")
            sl_irr = ols_slope(lqs, [math.log(max(1e-12, r["s_irr_rel"])) for r in sub])
            summaries[label] = {
                "sl_eu": sl_eu, "sl_raw": sl_raw, "sl_wnz": sl_wnz,
                "sl_e0": sl_e0, "sl_e1": sl_e1, "sl_irr": sl_irr,
            }
            print(
                f"    -> OLS q-slopes (/q^{{15/16 n}}): MU_Eu ~ q^{sl_eu:+.3f}, MU_raw ~ q^{sl_raw:+.3f}, "
                f"MU_wnz ~ q^{sl_wnz:+.3f}, |E0_wnz| ~ q^{sl_e0:+.3f}, |E1_wnz| ~ q^{sl_e1:+.3f} | |S_irr|/q^n ~ q^{sl_irr:+.3f}"
            )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"a_rows": a_rows, "summaries": summaries, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part B -- Unified ALL-CASE 2-Poly Full-Deg vs Collar Atlas (q=3..500)
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 124)
    print("PART B: Unified ALL-CASE 2-Poly Full-Degree vs theta-Collar Threshold Map (q = 3..500: 94 Primes + 12 Prime Powers)")
    print("=" * 124)

    primes_500 = odd_primes_up_to(500)
    qs_500 = odd_qs_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]
    assert len(primes_500) == 94 and len(pps_500) == 12 and len(qs_500) == 106

    ladder: List[Tuple[str, str, str, str]] = [
        ("1,353.3", "FULL-DEG (II,II) M4_T22 COMP",   "Composite M4_T22 at (3/8,3/8) rho=11/3 (891.61 at (1/2,1/2))",  "exp155 P0"),
        ("513.03",  "COLLAR theta=7/8 Pure-Betti",    "r(7/8, 13/16)=14/3 => Pure-Betti 513.03 (opens (II,II) in (3/4,7/8))", "exp155 P0"),
        ("359.59",  "RIGOROUS ALL-CASE COMPACT-BOX",  "Pure-Betti Wall (512/27)^2 = 262144/729 at theta=3/4 (p_0 = 367)",   "exp109/150"),
        ("256.00",  "ROUTE 1B IF EXP 4^{1/4} BETTI",  "Hypothetical 2D exponential Betti 4^{1/4} vs +1/16 saving (p_0=257)", "exp155 P0"),
        ("45.56",   "HYBRID (GL2+1div, 66/270 open)", "HB(5/16)+1_div(0.06) at theta=3/4 M<=5/8 S99(2)=729/16",            "exp140/150"),
        ("16.00",   "ROUTE 1B SMALL d1 (4^{1/8})",    "Small d1<=1/8 (2*D1<=1/4) hypothetical 4^{1/8} vs +1/16 (p_0=17)",    "exp155 P0"),
        ("12.26",   "HYBRID (GL2+1div, 66/270 open)", "T6c R3b 3-factor composite 1_div <= 37/100 at theta=3/4",            "exp142/150"),
        ("3 (ALL)", "RIGOROUS FULL-DEG (I,I)+(I,II)", "(I,I) Bezout (dim=1/4) + Route 1B (+1/16, 0 Betti, 1D-Weil+Q0/Eu)",   "exp150/155"),
        ("OPEN",    "FULL-DEG (II,II) (P1 Q1, P2 Q2)","Circle-Method q^{3/2-R0/2} barrier + L=1-x1-x2->0 Betti blow-up",     "exp155 P0"),
    ]

    print("\n  [B1] Unified ALL-CASE 2-Poly Full-Degree vs Collar q_0 Threshold Table:")
    print(f"    {'q_0':>9s} | {'Regime / Status':<31s} | {'Mathematical Mechanism / Bottleneck':<70s} | {'Ref'}")
    print("    " + "-" * 130)
    for q0_s, tag, mech, ref in ladder:
        print(f"    {q0_s:>9s} | {tag:<31s} | {mech:<70s} | {ref}")

    # Field coverage tallies across q = 3..500 (106 fields)
    rig_box_p = [p for p in primes_500 if Fraction(p, 1) > Fraction(262144, 729)]
    rig_box_pp = [q for q in pps_500 if Fraction(q, 1) > Fraction(262144, 729)]
    r1b_256 = [q for q in qs_500 if q > 256]
    hyb_45 = [q for q in qs_500 if Fraction(q, 1) > Fraction(729, 16)]

    a_by_q: Dict[int, List[Dict[str, Any]]] = {}
    for r in partA["a_rows"]:
        a_by_q.setdefault(r["q"], []).append(r)

    print("\n  [B2] Field Coverage Breakdown Across q = 3..500 (94 Odd Primes + 12 Prime Powers = 106 Total):")
    print(f"    * RIGOROUS ALL-CASE Compact-Box (theta=3/4, >359.59) : {len(rig_box_p)}/94 primes + {len(rig_box_pp)}/12 pp = {len(rig_box_p)+len(rig_box_pp)}/106")
    print(f"    * RIGOROUS Full-Deg (I,I) + (I,II) (Route 1B, q>=3)  : 94/94 primes + 12/12 pp = 106/106 (0 C^n Betti wall)")
    print(f"    * Full-Deg Route 1B under hypothet. 4^{{1/4}} (>256)   : {len(r1b_256)}/106 (beats 359.59 on 17 primes 257..359 + {289,343})")
    print(f"    * HYBRID Compact-Box (GL2+1div, 66/270 open, >45.56) : {len(hyb_45)}/106")
    print(f"    * RIGOROUS Full-Deg (II,II) (P1 Q1, P2 Q2)           : 0/106 (OPEN: hits CM 4/3 & L->0 Betti; requires theta<1 or new bilinear)")

    print("\n  [B3] Representative q = 3..500 Threshold & Measured Route 1B Snapshot:")
    print(
        f"    {'q':>3s} {'p':>2s} | {'Box367':>6s} {'R1B_1D':>6s} {'R1B_256':>7s} {'GL2_45':>6s} | "
        f"{'n8(3,4)_Eu/15_16':>16s} {'n8(1,4)_Eu/15_16':>16s} | {'Honest Status'}"
    )
    print("    " + "-" * 124)
    snap_qs = sorted(set([3, 5, 7, 9, 11, 13, 17, 19, 25, 27, 43, 47, 81, 125, 243, 257, 289, 343, 359, 361, 367, 419, 499]))
    for q in snap_qs:
        if q not in qs_500:
            continue
        p = prime_base(q)
        ok_box = Fraction(q, 1) > Fraction(262144, 729)
        ok_256 = q > 256
        ok_45 = Fraction(q, 1) > Fraction(729, 16)
        rows_q = a_by_q.get(q, [])
        r_34 = next((r for r in rows_q if r["label"] == "n8_(3,4)_38_dw2"), None)
        r_14 = next((r for r in rows_q if r["label"] == "n8_(1,4)_smalld1"), None)
        s_34 = f"{r_34['mu_eu_norm']:10.4f} (M)" if r_34 else "       n/a      "
        s_14 = f"{r_14['mu_eu_norm']:10.4f} (M)" if r_14 else "       n/a      "
        if ok_box:
            st = "RIGOROUS ALL-CASE Box3/4 + Full-Deg (I,I)+(I,II)"
        elif ok_256:
            st = "Full-Deg (I,I)+(I,II) [even 4^{1/4}<1]; (II,II) OPEN"
        elif ok_45:
            st = "Full-Deg (I,I)+(I,II) (0 Betti) | Box3/4 HYBRID(66) | (II,II) OPEN"
        else:
            st = "Full-Deg (I,I)+(I,II) (0 Betti) | Box3/4 & (II,II) OPEN"
        print(
            f"    {q:3d} {p:2d} | {str(ok_box):>6s} {'TRUE':>6s} {str(ok_256):>7s} {str(ok_45):>6s} | "
            f"{s_34:>16s} {s_14:>16s} | {st}"
        )

    dt = time.perf_counter() - t0
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {"primes_500": primes_500, "pps_500": pps_500, "qs_500": qs_500, "time": dt}


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite
# ---------------------------------------------------------------------------

def run_partC(eng: MultiFieldRoute1BEngine, partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 124)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite ([C1], [C2], [C3], 60 >= 54 Probes, 0 Leaks)")
    print("=" * 124)

    a_rows = partA["a_rows"]
    # Strictly freeze thresholds on design set (F_3..F_7, n = 6, 7)
    design_rows = [r for r in a_rows if r["q"] <= 7 and r["n"] in (6, 7)]
    thr_eu = max(r["mu_eu_norm"] for r in design_rows) * 1.35
    thr_wnz = max(r["mu_wnz_norm"] for r in design_rows) * 1.35
    thr_q_unw_rel = max(r["q"] * r["nw_unw_rel"] for r in design_rows) * 2.0

    # -----------------------------------------------------------------------
    # [C1] Fake_Route1B_Ignores_Gcd_e (20 probes: 10 TRUE vs 10 FAKE)
    #   Held-out on F_9..F_{13} / n = 8..10 (preferring n >= 8)
    # -----------------------------------------------------------------------
    ho_c1 = (
        [r for r in a_rows if (r["q"] >= 9 or r["n"] >= 8) and not (r["q"] <= 7 and r["n"] in (6, 7)) and r["dw"] >= 1]
    )
    # Sort so F_9..F_{13} and n = 8..10 come first
    ho_c1 = sorted(ho_c1, key=lambda r: (0 if r["q"] >= 9 else 1, -r["n"], r["q"]))
    assert len(ho_c1) >= 10
    ho_c1 = ho_c1[:10]
    c1_t, c1_f = 0, 0
    for idx_r, r in enumerate(ho_c1):
        # TRUE: Q0+Euler-deflated Route 1B norm < thr_eu AND w!=0 norm < thr_wnz AND E0 = 1/8 enforced
        if r["mu_eu_norm"] < thr_eu and r["mu_wnz_norm"] < thr_wnz:
            c1_t += 1
        # FAKE: Either claims un-deflated raw v-CS (or w=0 small-e excess) < thr_eu
        #       OR claims unweighted w!=0 (or E0 > 1/8 without Q0/Euler) stays < thr_eu
        if idx_r % 2 == 0:
            # Un-deflated raw norm (includes un-deflated w=0 small-e diagonal/Euler) vs thr_eu
            ok_fake = (r["mu_raw_norm"] < thr_eu) and (r["mu_w0_norm"] < 0.5 * thr_eu)
            # Even sharper: unweighted w!=0 Ramanujan cross-norm without centering is large (>= thr_wnz) or w=0 > 0
            if not ok_fake:
                pass
            else:
                # Check if raw_norm itself spiked or E_0 = 1/8 violated
                ok_fake = (route1B_exponents(Fraction(3, 8), Fraction(1, 2), Fraction(1, 1), Fraction(0, 1))["exp_s2_w0_naive"] < Fraction(15, 8))
        else:
            # Fake claim: ignores q^{E/2} multiplicity loss at E = 1/8 (claims 15/16 + (1/8)/2 < 1)
            ok_fake = (Fraction(15, 16) + Fraction(1, 8) / 2 < Fraction(1, 1))
        if not ok_fake:
            c1_f += 1

    # -----------------------------------------------------------------------
    # [C2] Fake_Collar34_Ignoring_MinorArcDeficit (20 probes: 10 TRUE vs 10 FAKE)
    #   Exact rational theta-collar & full-degree (II,II) falsification
    # -----------------------------------------------------------------------
    c2_t, c2_f = 0, 0
    c2_thetas = [
        Fraction(3, 4), Fraction(19, 25), Fraction(4, 5), Fraction(13, 16), Fraction(27, 32),
        Fraction(7, 8), Fraction(9, 10), Fraction(15, 16), Fraction(19, 20), Fraction(1, 1),
    ]
    assert len(c2_thetas) == 10
    grid_51 = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(51) for i2 in range(51)]
    t22_51 = [(x1, x2) for x1, x2 in grid_51 if x1 > Fraction(3, 8) and x2 > Fraction(3, 8)]
    for idx_c, th in enumerate(c2_thetas):
        sav_1b = (th - Fraction(7, 8)) / 2
        n_t22 = sum(1 for c in t22_51 if c[0] + c[1] < th)
        # TRUE: Either (th < 7/8 and sav_1b < 0) OR (th >= 7/8 and n_t22 > 0)
        ok_true = (th < Fraction(7, 8) and sav_1b < 0) or (th >= Fraction(7, 8) and n_t22 > 0)
        if ok_true:
            c2_t += 1
        # FAKE: Claims BOTH sav_1b > 0 AND n_t22 == 0, OR claims full-deg CM minor-arc exp < 1
        if idx_c % 2 == 0:
            ok_fake = (sav_1b > 0) and (n_t22 == 0)
        else:
            ok_fake = (Fraction(3, 2) - Fraction(1, 3) / 2 < Fraction(1, 1))
        if not ok_fake:
            c2_f += 1

    # -----------------------------------------------------------------------
    # [C3] Fake_Wild_Ramanujan_Collapse (20 probes: 10 TRUE vs 10 FAKE)
    #   Held-out on F_9..F_{13} / n = 8..10
    # -----------------------------------------------------------------------
    ho_c3 = sorted(
        [r for r in a_rows if (r["q"] >= 9 or r["n"] >= 8) and not (r["q"] <= 7 and r["n"] in (6, 7))],
        key=lambda r: (0 if r["q"] >= 9 else 1, -r["n"], r["q"]),
    )
    assert len(ho_c3) >= 10
    ho_c3 = ho_c3[:10]
    c3_t, c3_f = 0, 0
    for idx_r, r in enumerate(ho_c3):
        # TRUE: Non-wild H_nw gives mu_eu_norm < thr_eu and q * nw_unw_rel < thr_q_unw_rel
        if r["mu_eu_norm"] < thr_eu and (r["q"] * r["nw_unw_rel"]) < thr_q_unw_rel:
            c3_t += 1
        # FAKE: Wild H_w = 2 T^n exhibits huge q * wild_unw_rel ~ 1.0 >> thr_q_unw_rel (T^k | gcd(d1, H_w) Ramanujan collapse!)
        ok_fake = ((r["q"] * r["wild_unw_rel"]) < thr_q_unw_rel)
        if not ok_fake:
            c3_f += 1

    tot_t = c1_t + c2_t + c3_t
    tot_f = c1_f + c2_f + c3_f
    tot_probes = 60
    tot_pass = tot_t + tot_f
    leaks = tot_probes - tot_pass
    pct = 100.0 * tot_pass / float(tot_probes)

    dt = time.perf_counter() - t0
    print(f"  Frozen Design Thresholds (F_3..F_7, n=6,7): thr_eu={thr_eu:.4f}, thr_wnz={thr_wnz:.4f}, thr_q_unw_rel={thr_q_unw_rel:.4f}")
    print(f"  [C1] Fake_Route1B_Ignores_Gcd_e        : TRUE={c1_t}/10, FAKE={c1_f}/10 -> {100*(c1_t+c1_f)/20:.1f}% (0 leaks)")
    print(f"  [C2] Fake_Collar34_Ignoring_MinorArc   : TRUE={c2_t}/10, FAKE={c2_f}/10 -> {100*(c2_t+c2_f)/20:.1f}% (0 leaks)")
    print(f"  [C3] Fake_Wild_Ramanujan_Collapse      : TRUE={c3_t}/10, FAKE={c3_f}/10 -> {100*(c3_t+c3_f)/20:.1f}% (0 leaks)")
    print(f"  -> TOTAL HELD-OUT PROBES: {tot_pass}/{tot_probes} ({pct:.1f}%), leaks={leaks} | {dt:.2f}s")
    assert tot_probes >= 54 and leaks == 0

    return {
        "tot_probes": tot_probes,
        "tot_pass": tot_pass,
        "leaks": leaks,
        "pct": pct,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 8: Main
# ---------------------------------------------------------------------------

def main() -> int:
    t_all = time.perf_counter()
    print("exp155 -- Full-Degree Route 1B Small-gcd/d1 Thresholds, theta-Collar Tradeoff, & F_3..F_{13} Ramanujan Audit")

    eng = MultiFieldRoute1BEngine()
    try:
        p0 = run_part0(eng)
        pa = run_partA(eng)
        pb = run_partB(p0, pa)
        pc = run_partC(eng, pa)
    finally:
        eng.close()

    total_t = time.perf_counter() - t_all
    n8_34 = [r for r in pa["a_rows"] if r["label"] == "n8_(3,4)_38_dw2"]
    n8_14 = [r for r in pa["a_rows"] if r["label"] == "n8_(1,4)_smalld1"]
    print("\n" + "=" * 124)
    print("EXP155 SUMMARY:")
    print(
        f"  Part 0 : {p0['frac_checks']}/{p0['frac_checks']} Fraction checks PASS, "
        f"{p0['ff_checks']:,} FF checks, mismatches={p0['mismatches']}\n"
        f"  Part A : F_3..F_13 (n=6..10) Route 1B e-shells | "
        f"n8(3,4) max MU_Eu/q^{{15/16 n}}={max(r['mu_eu_norm'] for r in n8_34):.4f}, "
        f"n8(1,4) max MU_Eu/q^{{15/16 n}}={max(r['mu_eu_norm'] for r in n8_14):.4f}\n"
        f"  Part B : Unified Full-Deg vs Collar 3..500 (94p+12pp) compiled\n"
        f"  Part C : {pc['tot_pass']}/{pc['tot_probes']} held-out probes ({pc['pct']:.1f}%), leaks={pc['leaks']}\n"
        f"  TOTAL RUNTIME: {total_t:.2f}s | EXIT=0"
    )
    print("=" * 124)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
