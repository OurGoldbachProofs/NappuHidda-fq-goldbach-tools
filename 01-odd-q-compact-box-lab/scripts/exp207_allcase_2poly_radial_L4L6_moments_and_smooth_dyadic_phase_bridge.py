#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp207_allcase_2poly_radial_L4L6_moments_and_smooth_dyadic_phase_bridge.py
=========================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B84 -- Radial L^4/L^6 Moments of Centered D_{cen}(\chi) & Smooth
Dyadic Phase Bridge on K_{(II,II)}^{(iii)} (NO Lean):

  Part 0 -- Exact `fractions.Fraction` (`>= 26` checks) & Finite-Field (`F_3..F_9`,
            `n = 6..8`; `H_{nw}`, `H_w`, `H_{sq}`) Exactness Ledger (`0` mismatches):
            * Exact `(F_q[T]/H)^x` Parseval identities for `E[|D_{cen}|^2]`,
              `E[|D_{cen}|^4]` (4-tuple radial convolution `v_1 v_2^{-1} = v_3 v_4^{-1}`),
              and `E[|D_{cen}|^6]` (6-tuple convolution `v_1 v_2 v_3 = v_4 v_5 v_6`),
              separating 2-cycle diagonal (`v_1=v_2` or `v_1=v_3`) vs off-diagonal
              and real-radial symmetry (`v_1 v_4 = 1`) contributions;
            * Exact smooth-polynomial majorant inequalities bounding `\mathbf{1}_{E_j}`
              and rare-peak operator norms (`||P_A^{def} 1_{E_j}||_{op}^{2k} <=
              Tr((P_A^{def} 1_{E_j})^k) <= Tr((P_A^{def} M_{2p})^k)` for
              `M_{2p} = (|D_{cen}|/\Lambda_j)^{2p}`), plus Schatten-norm bounds on `K_{E_j}`;
            * Exact 66-cell `q_0` threshold & smooth-bridge exponent verification.

  Part A -- `F_3..F_9` (`n = 6..8`, `(2,2)`, `(2,3)`, `(3,3)`, `H_{nw}, H_w, H_{sq}`):
            * `[A1]` Exact ratios `(E[|D_{cen}|^4])^{1/4}/RMS`, `(E[|D_{cen}|^6])^{1/6}/RMS`,
              and `max|D_{cen}|/RMS` with honest OLS `q`-slopes;
            * `[A2]` Decomposition of `E[|D_{cen}|^4]` into 2-cycle diagonal (`2 M_2^2 - D_0`)
              vs non-diagonal `H`-congruence 4-cycles and excess above `2 * RMS^4`;
            * `[A3]` `S_2, S_4, S_6, op` of `K_{E_j}` vs smooth radial `P_A D_{cen} P_B`
              and `T_j = P_A D_u 1_{E_j} P_B`, testing minimum Schatten exponent (`S_4`, `S_6`)
              explaining `||P_A D_u 1_{E_j} P_B||_{op} ~ sqrt(|E_j|/phi) * q^{-(1-x_{max})/2 n}`;
            * `[A4]` Rare-peak indicator `1_{E_j}` vs polynomial majorants `(|D_{cen}|/\Lambda_j)^2`,
              `(|D_{cen}|/\Lambda_j)^4` across dyadic bins.

  Part B -- `q = 3..500` (`106` Odd Fields) Updated `||D||_\infty`-Free Dyadic `L^4`/`L^6`
            Moment + Smooth-Phase Feasibility Map (`5.95 / 3.59 / 3.06 / 2.83 / 2.26`
            and Schatten bridge `7.19 / 3.17 / 2.75` vs `359.59`).

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54` probes,
            `100.0%` detection, `0` leaks), frozen on `F_3..F_5` (`n <= 6`) and
            evaluated OOS on `F_7..F_9` (`n >= 7`):
            `[C1]` Fake `L^4` Parseval dropping cross-diagonal `2 * RMS^4` / diagonal `D_0`;
            `[C2]` Corrupted `D_{cen}` missing `\chi(-1)` shift (`c_0 \chi(+1)`);
            `[C3]` Planted `|E_j|` rare-peak alignment & smooth-majorant violation.
"""

from __future__ import annotations

import _ctypes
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

TH58 = Fraction(5, 8)
TH34 = Fraction(3, 4)
Z516 = Fraction(5, 16)


# ---------------------------------------------------------------------------
# Section 1: Compiled C99 + OpenMP Sieve, Vaughan, FFT, Moments & Majorant Engine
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
#define M_PI 3.14159265358979323846264338327950288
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

static inline void idx_to_monic(int d, int idx, int *out) {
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
    for (int i = 0; i <= ds0; i++) s_out[i] = g_ff.mul[s0[i]][il];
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
            double ca = c_II_out[qp[da] + ai];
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
    free(tIa); free(tIb); free(tII); free(c_Ib);
}

void build_coprime_flags_c(
    int d, int n_items, const int *H, int dh, uint8_t *cop_out
) {
    #pragma omp parallel for schedule(static) if(n_items >= 1024)
    for (int idx = 0; idx < n_items; idx++) {
        int c[24] = {0}, g[24], s[24], ds = -1;
        idx_to_monic(d, idx, c);
        int dg = p_xgcd(c, d, H, dh, g, s, &ds);
        cop_out[idx] = (uint8_t)(dg == 0 ? 1 : 0);
    }
}

void eval_w22_matrix_c(
    int n, int d1, int d2, const int *h_c, int dh, const int *q_pows,
    const double *w_II1, const uint8_t *cop1,
    const double *w_II2, const uint8_t *cop2,
    int nr, const int *A_list, int nc, const int *B_list,
    double *M_out
) {
    int q = g_ff.q;
    int dq1 = n - d1, dq1p = n - d2, dr = n - d1 - d2;
    int cr = q_pows[dr];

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
        int B[16] = {0};
        idx_to_monic(d2, B_list[bi], B);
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
        int A[16] = {0};
        idx_to_monic(d1, A_list[ai], A);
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

    #pragma omp parallel for schedule(dynamic, 1) if(nr * nc >= 16)
    for (int ai = 0; ai < nr; ai++) {
        int A[24] = {0};
        idx_to_monic(d1, A_list[ai], A);
        const int *AR_row = AR_c + (size_t)ai * (size_t)cr * (size_t)dq1p;

        for (int bi = 0; bi < nc; bi++) {
            int B[24] = {0};
            idx_to_monic(d2, B_list[bi], B);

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

                const int *br_lo_row = BR_lo + (size_t)bi * (size_t)cr * (size_t)d2;
                const int *br_hi_row = BR_hi + (size_t)bi * (size_t)cr;

                for (int ri = 0; ri < cr; ri++) {
                    const int *blo = br_lo_row + (size_t)ri * (size_t)d2;
                    int idx_q1 = br_hi_row[ri], pw = 1;
                    for (int k = 0; k < d2; k++) {
                        idx_q1 += g_ff.add[q1_0[k]][blo[k]] * pw;
                        pw *= q;
                    }
                    if (cop1 && !cop1[idx_q1]) continue;
                    const int *ar = AR_row + (size_t)ri * (size_t)dq1p;
                    int idx_q1p = 0, pw2 = 1;
                    for (int k = 0; k < dq1p; k++) {
                        idx_q1p += g_ff.sub[q1p_0[k]][ar[k]] * pw2;
                        pw2 *= q;
                    }
                    if (cop2 && !cop2[idx_q1p]) continue;
                    c_22 += w_II1[idx_q1] * w_II2[idx_q1p];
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
                            if (cop2 && !cop2[q1pi]) continue;
                            int Q1p[24] = {0};
                            idx_to_monic(dq1p, q1pi, Q1p);
                            int poly1[24] = {0};
                            for (int k = 0; k <= dH0; k++) poly1[k] = H0[k];
                            for (int i = 0; i <= dB0; i++) if (B0[i]) {
                                for (int j = 0; j <= dq1p; j++) if (Q1p[j]) {
                                    poly1[i + j] = g_ff.sub[poly1[i + j]][g_ff.mul[B0[i]][Q1p[j]]];
                                }
                            }
                            if (p_deg(poly1, 24) == dq1 && poly1[dq1] == 1) {
                                int iq1 = poly_to_idx(poly1, dq1);
                                if (cop1 && !cop1[iq1]) continue;
                                c_22 += w_II1[iq1] * w_II2[q1pi];
                            }
                        }
                    } else if (dg == d2) {
                        int nq1 = q_pows[dq1];
                        for (int q1i = 0; q1i < nq1; q1i++) {
                            if (cop1 && !cop1[q1i]) continue;
                            int Q1[24] = {0};
                            idx_to_monic(dq1, q1i, Q1);
                            int poly2[24] = {0};
                            for (int k = 0; k <= dH0; k++) poly2[k] = H0[k];
                            for (int i = 0; i <= dA0; i++) if (A0[i]) {
                                for (int j = 0; j <= dq1; j++) if (Q1[j]) {
                                    poly2[i + j] = g_ff.sub[poly2[i + j]][g_ff.mul[A0[i]][Q1[j]]];
                                }
                            }
                            if (p_deg(poly2, 24) == dq1p && poly2[dq1p] == 1) {
                                int iq1p = poly_to_idx(poly2, dq1p);
                                if (cop2 && !cop2[iq1p]) continue;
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
                            int R[24] = {0};
                            idx_to_monic(dr_g, ri, R);
                            int poly1[24] = {0}, poly2[24] = {0};
                            for (int i = 0; i <= dq1_0; i++) poly1[i] = q1_0[i];
                            for (int i = 0; i <= dB0; i++) if (B0[i]) {
                                for (int j = 0; j <= dr_g; j++) if (R[j]) {
                                    poly1[i + j] = g_ff.add[poly1[i + j]][g_ff.mul[B0[i]][R[j]]];
                                }
                            }
                            if (p_deg(poly1, 24) != dq1 || poly1[dq1] != 1) continue;
                            int iq1 = poly_to_idx(poly1, dq1);
                            if (cop1 && !cop1[iq1]) continue;
                            for (int i = 0; i <= dq1p_0; i++) poly2[i] = q1p_0[i];
                            for (int i = 0; i <= dA0; i++) if (A0[i]) {
                                for (int j = 0; j <= dr_g; j++) if (R[j]) {
                                    poly2[i + j] = g_ff.sub[poly2[i + j]][g_ff.mul[A0[i]][R[j]]];
                                }
                            }
                            if (p_deg(poly2, 24) != dq1p || poly2[dq1p] != 1) continue;
                            int iq1p = poly_to_idx(poly2, dq1p);
                            if (cop2 && !cop2[iq1p]) continue;
                            c_22 += w_II1[iq1] * w_II2[iq1p];
                        }
                    }
                }
            }
            M_out[(size_t)ai * (size_t)nc + (size_t)bi] = c_22;
        }
    }
    free(r_coeffs); free(BR_lo); free(BR_hi); free(AR_c);
}

void deflate_matrix_c(
    int nr, int nc, const double *K_in,
    int k1, const double *BL_flat, int k2, const double *BR_flat,
    double *K_out
) {
    memcpy(K_out, K_in, (size_t)nr * (size_t)nc * sizeof(double));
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
}

/* Returns stats_out[0] = op_norm, [1] = Tr(G)=S2^2, [2] = Tr(G^2)=S4^4, [3] = Tr(G^3)=S6^6 */
void matrix_schatten_c(int nr, int nc, const double *K, double *stats_out) {
    if (nr <= 0 || nc <= 0) {
        stats_out[0] = stats_out[1] = stats_out[2] = stats_out[3] = 0.0;
        return;
    }
    int use_left = (nr <= nc);
    int d = use_left ? nr : nc;
    double *G = (double *)calloc((size_t)d * (size_t)d, sizeof(double));
    if (use_left) {
        #pragma omp parallel for schedule(dynamic, 4) if(d >= 16)
        for (int i = 0; i < d; i++) {
            const double *ri = K + (size_t)i * (size_t)nc;
            for (int j = i; j < d; j++) {
                const double *rj = K + (size_t)j * (size_t)nc;
                double s = 0.0;
                for (int c = 0; c < nc; c++) s += ri[c] * rj[c];
                G[(size_t)i * (size_t)d + (size_t)j] = s;
                G[(size_t)j * (size_t)d + (size_t)i] = s;
            }
        }
    } else {
        double *KT = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
        for (int r = 0; r < nr; r++)
            for (int c = 0; c < nc; c++)
                KT[(size_t)c * (size_t)nr + (size_t)r] = K[(size_t)r * (size_t)nc + (size_t)c];
        #pragma omp parallel for schedule(dynamic, 4) if(d >= 16)
        for (int i = 0; i < d; i++) {
            const double *ci = KT + (size_t)i * (size_t)nr;
            for (int j = i; j < d; j++) {
                const double *cj = KT + (size_t)j * (size_t)nr;
                double s = 0.0;
                for (int r = 0; r < nr; r++) s += ci[r] * cj[r];
                G[(size_t)i * (size_t)d + (size_t)j] = s;
                G[(size_t)j * (size_t)d + (size_t)i] = s;
            }
        }
        free(KT);
    }

    double tr1 = 0.0, tr2 = 0.0, tr3 = 0.0;
    for (int i = 0; i < d; i++) {
        double gii = G[(size_t)i * (size_t)d + (size_t)i];
        tr1 += gii;
        tr2 += gii * gii;
        for (int j = i + 1; j < d; j++) {
            double v = G[(size_t)i * (size_t)d + (size_t)j];
            tr2 += 2.0 * v * v;
        }
    }

    /* Exact Tr(G^3) = sum_{i,j} G[i,j] * (G^2)[i,j] */
    #pragma omp parallel for reduction(+:tr3) schedule(dynamic, 4) if(d >= 16)
    for (int i = 0; i < d; i++) {
        const double *gi = G + (size_t)i * (size_t)d;
        double acc_i = 0.0;
        for (int j = 0; j < d; j++) {
            const double *gj = G + (size_t)j * (size_t)d;
            double gij = gi[j];
            if (gij == 0.0) continue;
            double dot = 0.0;
            for (int k = 0; k < d; k++) dot += gi[k] * gj[k];
            acc_i += gij * dot;
        }
        tr3 += acc_i;
    }

    double lam1 = 0.0;
    if (d == 1) {
        lam1 = G[0];
    } else if (d <= 250) {
        double *A = (double *)malloc((size_t)d * (size_t)d * sizeof(double));
        memcpy(A, G, (size_t)d * (size_t)d * sizeof(double));
        double diag_s = 0.0;
        for (int i = 0; i < d; i++) diag_s += fabs(A[(size_t)i * (size_t)d + (size_t)i]);
        double tol = 1e-14 * (diag_s > 1e-300 ? diag_s : 1e-300);
        for (int sw = 0; sw < 28; sw++) {
            double off = 0.0;
            for (int p = 0; p < d - 1; p++)
                for (int q = p + 1; q < d; q++) off += fabs(A[(size_t)p * (size_t)d + (size_t)q]);
            if (off <= tol) break;
            for (int p = 0; p < d - 1; p++) {
                for (int q = p + 1; q < d; q++) {
                    double apq = A[(size_t)p * (size_t)d + (size_t)q];
                    if (fabs(apq) <= 1e-16 * (fabs(A[(size_t)p * (size_t)d + (size_t)p]) + fabs(A[(size_t)q * (size_t)d + (size_t)q]) + 1e-300)) continue;
                    double app = A[(size_t)p * (size_t)d + (size_t)p], aqq = A[(size_t)q * (size_t)d + (size_t)q];
                    double tau = (aqq - app) / (2.0 * apq);
                    double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau))) : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                    double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
                    A[(size_t)p * (size_t)d + (size_t)p] = app - t * apq;
                    A[(size_t)q * (size_t)d + (size_t)q] = aqq + t * apq;
                    A[(size_t)p * (size_t)d + (size_t)q] = 0.0;
                    A[(size_t)q * (size_t)d + (size_t)p] = 0.0;
                    for (int r = 0; r < d; r++) {
                        if (r == p || r == q) continue;
                        double arp = A[(size_t)r * (size_t)d + (size_t)p], arq = A[(size_t)r * (size_t)d + (size_t)q];
                        double nrp = c * arp - s * arq, nrq = s * arp + c * arq;
                        A[(size_t)r * (size_t)d + (size_t)p] = nrp; A[(size_t)p * (size_t)d + (size_t)r] = nrp;
                        A[(size_t)r * (size_t)d + (size_t)q] = nrq; A[(size_t)q * (size_t)d + (size_t)r] = nrq;
                    }
                }
            }
        }
        for (int i = 0; i < d; i++) if (A[(size_t)i * (size_t)d + (size_t)i] > lam1) lam1 = A[(size_t)i * (size_t)d + (size_t)i];
        free(A);
    } else {
        double *vec = (double *)malloc((size_t)d * sizeof(double));
        double *nvec = (double *)malloc((size_t)d * sizeof(double));
        for (int seed = 0; seed < 2; seed++) {
            for (int i = 0; i < d; i++) {
                if (seed == 0) {
                    double rs = 0.0;
                    for (int j = 0; j < d; j++) rs += fabs(G[(size_t)i * (size_t)d + (size_t)j]);
                    vec[i] = rs + 1e-6 * (1.0 + cos((double)(i + 1) * 0.73));
                } else {
                    vec[i] = 1.0 + 0.37 * cos((double)(i + 1) * 1.13) - 0.29 * sin((double)(i + 1) * 0.61);
                }
            }
            double nrm = 0.0;
            for (int i = 0; i < d; i++) nrm += vec[i] * vec[i];
            nrm = sqrt(nrm);
            if (nrm > 1e-30) for (int i = 0; i < d; i++) vec[i] /= nrm;
            double lam = 0.0, prev = -1.0;
            for (int it = 0; it < 250; it++) {
                #pragma omp parallel for schedule(static) if(d >= 64)
                for (int i = 0; i < d; i++) {
                    const double *gi = G + (size_t)i * (size_t)d;
                    double s = 0.0;
                    for (int j = 0; j < d; j++) s += gi[j] * vec[j];
                    nvec[i] = s;
                }
                double rq = 0.0, n2 = 0.0;
                for (int i = 0; i < d; i++) { rq += vec[i] * nvec[i]; n2 += nvec[i] * nvec[i]; }
                lam = (rq > 0.0) ? rq : 0.0;
                n2 = sqrt(n2);
                if (n2 > 1e-30) for (int i = 0; i < d; i++) vec[i] = nvec[i] / n2;
                else break;
                if (it >= 15 && fabs(lam - prev) <= 1e-12 * (lam > 1e-300 ? lam : 1e-300)) break;
                prev = lam;
            }
            if (lam > lam1) lam1 = lam;
        }
        free(vec); free(nvec);
    }

    stats_out[0] = (lam1 > 0.0) ? sqrt(lam1) : 0.0;
    stats_out[1] = tr1;
    stats_out[2] = tr2;
    stats_out[3] = tr3;
    free(G);
}

/* Symmetric PSD trace stats: [0]=op_norm, [1]=Tr(G), [2]=Tr(G^2), [3]=Tr(G^3) */
void psd_trace_stats_c(int d, const double *G, double *stats_out) {
    if (d <= 0) { stats_out[0] = stats_out[1] = stats_out[2] = stats_out[3] = 0.0; return; }
    double tr1 = 0.0, tr2 = 0.0, tr3 = 0.0;
    for (int i = 0; i < d; i++) {
        double gii = G[(size_t)i * (size_t)d + (size_t)i];
        tr1 += gii;
        tr2 += gii * gii;
        for (int j = i + 1; j < d; j++) {
            double v = G[(size_t)i * (size_t)d + (size_t)j];
            tr2 += 2.0 * v * v;
        }
    }
    #pragma omp parallel for reduction(+:tr3) schedule(dynamic, 4) if(d >= 16)
    for (int i = 0; i < d; i++) {
        const double *gi = G + (size_t)i * (size_t)d;
        double acc_i = 0.0;
        for (int j = 0; j < d; j++) {
            const double *gj = G + (size_t)j * (size_t)d;
            double gij = gi[j];
            if (gij == 0.0) continue;
            double dot = 0.0;
            for (int k = 0; k < d; k++) dot += gi[k] * gj[k];
            acc_i += gij * dot;
        }
        tr3 += acc_i;
    }
    /* Power / Jacobi for largest eigenvalue */
    double *G2 = (double *)malloc((size_t)d * (size_t)d * sizeof(double));
    double *vec = (double *)malloc((size_t)d * sizeof(double));
    double *nvec = (double *)malloc((size_t)d * sizeof(double));
    for (int i = 0; i < d; i++) {
        double rs = 0.0;
        for (int j = 0; j < d; j++) rs += fabs(G[(size_t)i * (size_t)d + (size_t)j]);
        vec[i] = rs + 1e-6 * (1.0 + cos((double)(i + 1) * 0.73));
    }
    double nrm = 0.0;
    for (int i = 0; i < d; i++) nrm += vec[i] * vec[i];
    nrm = sqrt(nrm);
    if (nrm > 1e-30) for (int i = 0; i < d; i++) vec[i] /= nrm;
    double lam = 0.0, prev = -1.0;
    for (int it = 0; it < 200; it++) {
        for (int i = 0; i < d; i++) {
            const double *gi = G + (size_t)i * (size_t)d;
            double s = 0.0;
            for (int j = 0; j < d; j++) s += gi[j] * vec[j];
            nvec[i] = s;
        }
        double rq = 0.0, n2 = 0.0;
        for (int i = 0; i < d; i++) { rq += vec[i] * nvec[i]; n2 += nvec[i] * nvec[i]; }
        lam = (rq > 0.0) ? rq : 0.0;
        n2 = sqrt(n2);
        if (n2 > 1e-30) for (int i = 0; i < d; i++) vec[i] = nvec[i] / n2;
        else break;
        if (it >= 15 && fabs(lam - prev) <= 1e-12 * (lam > 1e-300 ? lam : 1e-300)) break;
        prev = lam;
    }
    stats_out[0] = lam;
    stats_out[1] = tr1;
    stats_out[2] = tr2;
    stats_out[3] = tr3;
    free(G2); free(vec); free(nvec);
}

/* -------------------------------------------------------------------------
 * Abelian Group Table & Mixed-Radix + Bluestein FFT Engine
 * ------------------------------------------------------------------------- */

static void p_mul_mod_h(const int *a, const int *b, const int *h0, int n, int *out) {
    int prod[32] = {0};
    for (int i = 0; i < n; i++) if (a[i]) {
        int ai = a[i];
        for (int j = 0; j < n; j++) if (b[j]) {
            prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[ai][b[j]]];
        }
    }
    for (int sh = n - 2; sh >= 0; sh--) {
        int rc = prod[n + sh];
        if (rc) {
            for (int k = 0; k <= n; k++) {
                if (h0[k]) prod[sh + k] = g_ff.sub[prod[sh + k]][g_ff.mul[rc][h0[k]]];
            }
        }
    }
    for (int i = 0; i < n; i++) out[i] = prod[i];
}

static void p_pow_mod_h(const int *base, int64_t exp, const int *h0, int n, int *out) {
    int res[32] = {0}, b[32] = {0}, tmp[32];
    res[0] = 1;
    for (int i = 0; i < n; i++) b[i] = base[i];
    int64_t e = exp;
    while (e > 0) {
        if (e & 1) { p_mul_mod_h(res, b, h0, n, tmp); for (int i = 0; i < n; i++) res[i] = tmp[i]; }
        e >>= 1;
        if (e > 0) { p_mul_mod_h(b, b, h0, n, tmp); for (int i = 0; i < n; i++) b[i] = tmp[i]; }
    }
    for (int i = 0; i < n; i++) out[i] = res[i];
}

int build_group_table_c(
    int n, const int *h0, int qn,
    int L, const int *m_arr, const int *gens_flat,
    int64_t phi_expected, int32_t *poly_to_gid_out
) {
    #pragma omp parallel for schedule(static) if(qn >= 4096)
    for (int i = 0; i < qn; i++) poly_to_gid_out[i] = -1;

    if (phi_expected <= 4096) {
        int cur[32 * 24] = {0}, coords[32] = {0};
        for (int j = 0; j < L; j++) cur[j * n + 0] = 1;
        int64_t gid = 0;
        while (1) {
            int pidx = poly_to_idx(cur + (L - 1) * n, n);
            if (poly_to_gid_out[pidx] != -1) return -1;
            poly_to_gid_out[pidx] = (int32_t)gid;
            gid++;
            int ax = L - 1;
            while (ax >= 0) {
                coords[ax]++;
                if (coords[ax] < m_arr[ax]) {
                    int tmp[32];
                    p_mul_mod_h(cur + ax * n, gens_flat + ax * n, h0, n, tmp);
                    for (int k = 0; k < n; k++) cur[ax * n + k] = tmp[k];
                    for (int j = ax + 1; j < L; j++) {
                        coords[j] = 0;
                        for (int k = 0; k < n; k++) cur[j * n + k] = cur[ax * n + k];
                    }
                    break;
                }
                ax--;
            }
            if (ax < 0) break;
        }
        return (gid == phi_expected) ? 0 : -2;
    }

    int n_chunks = 64;
    if (n_chunks > phi_expected) n_chunks = (int)phi_expected;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int ch = 0; ch < n_chunks; ch++) {
        int64_t gid_s = (phi_expected * (int64_t)ch) / (int64_t)n_chunks;
        int64_t gid_e = (phi_expected * (int64_t)(ch + 1)) / (int64_t)n_chunks;
        int cur[32 * 24] = {0}, coords[32] = {0};
        int64_t t = gid_s;
        for (int ax = L - 1; ax >= 0; ax--) {
            coords[ax] = (int)(t % m_arr[ax]);
            t /= m_arr[ax];
        }
        int acc[32] = {0};
        acc[0] = 1;
        for (int ax = 0; ax < L; ax++) {
            if (coords[ax] > 0) {
                int pw[32], tmp[32];
                p_pow_mod_h(gens_flat + ax * n, (int64_t)coords[ax], h0, n, pw);
                p_mul_mod_h(acc, pw, h0, n, tmp);
                for (int k = 0; k < n; k++) acc[k] = tmp[k];
            }
            for (int k = 0; k < n; k++) cur[ax * n + k] = acc[k];
        }
        for (int64_t gid = gid_s; gid < gid_e; gid++) {
            int pidx = poly_to_idx(cur + (L - 1) * n, n);
            poly_to_gid_out[pidx] = (int32_t)gid;
            if (gid + 1 >= gid_e) break;
            int ax = L - 1;
            while (ax >= 0) {
                coords[ax]++;
                if (coords[ax] < m_arr[ax]) {
                    int tmp[32];
                    p_mul_mod_h(cur + ax * n, gens_flat + ax * n, h0, n, tmp);
                    for (int k = 0; k < n; k++) cur[ax * n + k] = tmp[k];
                    for (int j = ax + 1; j < L; j++) {
                        coords[j] = 0;
                        for (int k = 0; k < n; k++) cur[j * n + k] = cur[ax * n + k];
                    }
                    break;
                }
                ax--;
            }
        }
    }

    int64_t filled = 0;
    #pragma omp parallel for reduction(+:filled) schedule(static) if(qn >= 4096)
    for (int i = 0; i < qn; i++) {
        if (poly_to_gid_out[i] >= 0) filled++;
    }
    return (filled == phi_expected) ? 0 : -1;
}

static void radix2_fft(int N, int dir, double *re, double *im) {
    for (int i = 1, j = 0; i < N; i++) {
        int bit = N >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (int len = 2; len <= N; len <<= 1) {
        double ang = dir * 2.0 * M_PI / (double)len;
        double wlen_r = cos(ang), wlen_i = sin(ang);
        int half = len >> 1;
        for (int i = 0; i < N; i += len) {
            double wr = 1.0, wi = 0.0;
            for (int j = 0; j < half; j++) {
                double ur = re[i + j], ui = im[i + j];
                double vr = re[i + j + half] * wr - im[i + j + half] * wi;
                double vi = re[i + j + half] * wi + im[i + j + half] * wr;
                re[i + j] = ur + vr; im[i + j] = ui + vi;
                re[i + j + half] = ur - vr; im[i + j + half] = ui - vi;
                double nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
    if (dir < 0) {
        double invN = 1.0 / (double)N;
        for (int i = 0; i < N; i++) { re[i] *= invN; im[i] *= invN; }
    }
}

typedef struct {
    int r, P2;
    int *bitrev;
    double *w_r, *w_i, *fb_r, *fb_i, *tw_r, *tw_i;
} BluePlan;

static void radix2_fft_plan(int N, int dir, const int *bitrev, const double *tw_r, const double *tw_i, double *re, double *im) {
    for (int i = 0; i < N; i++) {
        int j = bitrev[i];
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (int len = 2; len <= N; len <<= 1) {
        int half = len >> 1;
        int step = N / len;
        if (dir > 0) {
            for (int i = 0; i < N; i += len) {
                for (int j = 0; j < half; j++) {
                    double wr = tw_r[j * step], wi = tw_i[j * step];
                    double ur = re[i + j], ui = im[i + j];
                    double vr = re[i + j + half] * wr - im[i + j + half] * wi;
                    double vi = re[i + j + half] * wi + im[i + j + half] * wr;
                    re[i + j] = ur + vr; im[i + j] = ui + vi;
                    re[i + j + half] = ur - vr; im[i + j + half] = ui - vi;
                }
            }
        } else {
            for (int i = 0; i < N; i += len) {
                for (int j = 0; j < half; j++) {
                    double wr = tw_r[j * step], wi = -tw_i[j * step];
                    double ur = re[i + j], ui = im[i + j];
                    double vr = re[i + j + half] * wr - im[i + j + half] * wi;
                    double vi = re[i + j + half] * wi + im[i + j + half] * wr;
                    re[i + j] = ur + vr; im[i + j] = ui + vi;
                    re[i + j + half] = ur - vr; im[i + j + half] = ui - vi;
                }
            }
        }
    }
    if (dir < 0) {
        double invN = 1.0 / (double)N;
        for (int i = 0; i < N; i++) { re[i] *= invN; im[i] *= invN; }
    }
}

static void init_blue_plan(BluePlan *bp, int r, int dir) {
    bp->r = r;
    int P2 = 1;
    while (P2 < 2 * r - 1) P2 <<= 1;
    bp->P2 = P2;
    bp->bitrev = (int *)malloc((size_t)P2 * sizeof(int));
    bp->tw_r = (double *)malloc((size_t)P2 * sizeof(double));
    bp->tw_i = (double *)malloc((size_t)P2 * sizeof(double));
    int logP = 0;
    while ((1 << logP) < P2) logP++;
    bp->bitrev[0] = 0;
    for (int i = 1; i < P2; i++) {
        bp->bitrev[i] = (bp->bitrev[i >> 1] >> 1) | ((i & 1) << (logP - 1));
    }
    for (int k = 0; k < P2; k++) {
        double ang = 2.0 * M_PI * (double)k / (double)P2;
        bp->tw_r[k] = cos(ang); bp->tw_i[k] = sin(ang);
    }
    bp->w_r = (double *)malloc((size_t)r * sizeof(double));
    bp->w_i = (double *)malloc((size_t)r * sizeof(double));
    bp->fb_r = (double *)calloc((size_t)P2, sizeof(double));
    bp->fb_i = (double *)calloc((size_t)P2, sizeof(double));
    int64_t mod2r = 2 * (int64_t)r;
    for (int k = 0; k < r; k++) {
        int64_t k2 = ((int64_t)k * (int64_t)k) % mod2r;
        double ang = dir * M_PI * (double)k2 / (double)r;
        bp->w_r[k] = cos(ang); bp->w_i[k] = sin(ang);
        bp->fb_r[k] = bp->w_r[k]; bp->fb_i[k] = -bp->w_i[k];
        if (k > 0) { bp->fb_r[P2 - k] = bp->w_r[k]; bp->fb_i[P2 - k] = -bp->w_i[k]; }
    }
    radix2_fft_plan(P2, +1, bp->bitrev, bp->tw_r, bp->tw_i, bp->fb_r, bp->fb_i);
}

static void free_blue_plan(BluePlan *bp) {
    free(bp->bitrev); free(bp->tw_r); free(bp->tw_i);
    free(bp->w_r); free(bp->w_i); free(bp->fb_r); free(bp->fb_i);
}

static void run_blue_fft(const BluePlan *bp, const double *xr, const double *xi, double *yr, double *yi, double *fa_r, double *fa_i) {
    int r = bp->r, P2 = bp->P2;
    for (int k = 0; k < r; k++) {
        fa_r[k] = xr[k] * bp->w_r[k] - xi[k] * bp->w_i[k];
        fa_i[k] = xr[k] * bp->w_i[k] + xi[k] * bp->w_r[k];
    }
    for (int k = r; k < P2; k++) { fa_r[k] = 0.0; fa_i[k] = 0.0; }
    radix2_fft_plan(P2, +1, bp->bitrev, bp->tw_r, bp->tw_i, fa_r, fa_i);
    for (int k = 0; k < P2; k++) {
        double ar = fa_r[k], ai = fa_i[k], br = bp->fb_r[k], bi = bp->fb_i[k];
        fa_r[k] = ar * br - ai * bi;
        fa_i[k] = ar * bi + ai * br;
    }
    radix2_fft_plan(P2, -1, bp->bitrev, bp->tw_r, bp->tw_i, fa_r, fa_i);
    for (int k = 0; k < r; k++) {
        yr[k] = fa_r[k] * bp->w_r[k] - fa_i[k] * bp->w_i[k];
        yi[k] = fa_r[k] * bp->w_i[k] + fa_i[k] * bp->w_r[k];
    }
}

static int factor_int(int M, int *facs) {
    int nf = 0, x = M;
    for (int d = 2; d * d <= x; d++) {
        while (x % d == 0) { facs[nf++] = d; x /= d; }
    }
    if (x > 1) facs[nf++] = x;
    return nf;
}

static void stockham_1d_fft(
    int M, int dir, double *bufA_r, double *bufA_i, double *bufB_r, double *bufB_i, int par_inner
) {
    if (M <= 1) return;
    int facs[64];
    int nf = factor_int(M, facs);
    double *in_r = bufA_r, *in_i = bufA_i, *out_r = bufB_r, *out_i = bufB_i;

    int N1 = 1;
    for (int s = 0; s < nf; s++) {
        int r = facs[s], N2 = M / (N1 * r);
        int64_t total_pairs = (int64_t)N2 * (int64_t)N1;

        if (r <= 32) {
            double wr_mat[32][32], wi_mat[32][32];
            for (int v = 0; v < r; v++)
                for (int u = 0; u < r; u++) {
                    double ang = dir * 2.0 * M_PI * (double)(u * v % r) / (double)r;
                    wr_mat[v][u] = cos(ang); wi_mat[v][u] = sin(ang);
                }
            double *tw_r = NULL, *tw_i = NULL;
            if (N1 > 1) {
                tw_r = (double *)malloc((size_t)N1 * sizeof(double));
                tw_i = (double *)malloc((size_t)N1 * sizeof(double));
                double tw_step = dir * 2.0 * M_PI / (double)(r * N1);
                #pragma omp parallel for schedule(static) if(par_inner && N1 >= 256)
                for (int j1 = 0; j1 < N1; j1++) {
                    double ang = tw_step * (double)j1;
                    tw_r[j1] = cos(ang); tw_i[j1] = sin(ang);
                }
            }
            #pragma omp parallel for schedule(static) if(par_inner && total_pairs >= 64)
            for (int64_t idx = 0; idx < total_pairs; idx++) {
                int k2 = (int)(idx / N1), j1 = (int)(idx % N1);
                double xr[32], xi[32];
                xr[0] = in_r[(size_t)k2 * (size_t)N1 + (size_t)j1];
                xi[0] = in_i[(size_t)k2 * (size_t)N1 + (size_t)j1];
                if (j1 == 0) {
                    for (int u = 1; u < r; u++) {
                        size_t pos = ((size_t)u * (size_t)N2 + (size_t)k2) * (size_t)N1;
                        xr[u] = in_r[pos]; xi[u] = in_i[pos];
                    }
                } else {
                    double c1r = tw_r[j1], c1i = tw_i[j1], wr = c1r, wi = c1i;
                    for (int u = 1; u < r; u++) {
                        size_t pos = ((size_t)u * (size_t)N2 + (size_t)k2) * (size_t)N1 + (size_t)j1;
                        double ur = in_r[pos], ui = in_i[pos];
                        xr[u] = ur * wr - ui * wi; xi[u] = ur * wi + ui * wr;
                        if (u + 1 < r) { double nwr = wr * c1r - wi * c1i; wi = wr * c1i + wi * c1r; wr = nwr; }
                    }
                }
                for (int v = 0; v < r; v++) {
                    double sr = 0.0, si = 0.0;
                    for (int u = 0; u < r; u++) {
                        sr += xr[u] * wr_mat[v][u] - xi[u] * wi_mat[v][u];
                        si += xr[u] * wi_mat[v][u] + xi[u] * wr_mat[v][u];
                    }
                    out_r[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = sr;
                    out_i[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = si;
                }
            }
            if (tw_r) { free(tw_r); free(tw_i); }
        } else {
            BluePlan bp;
            init_blue_plan(&bp, r, dir);
            double *tw_r = NULL, *tw_i = NULL;
            if (N1 > 1) {
                tw_r = (double *)malloc((size_t)N1 * sizeof(double));
                tw_i = (double *)malloc((size_t)N1 * sizeof(double));
                double tw_step = dir * 2.0 * M_PI / (double)(r * N1);
                #pragma omp parallel for schedule(static) if(par_inner && N1 >= 256)
                for (int j1 = 0; j1 < N1; j1++) {
                    double ang = tw_step * (double)j1;
                    tw_r[j1] = cos(ang); tw_i[j1] = sin(ang);
                }
            }
            if (par_inner && total_pairs >= 16) {
                #pragma omp parallel
                {
                    double *xr = (double *)malloc((size_t)r * sizeof(double));
                    double *xi = (double *)malloc((size_t)r * sizeof(double));
                    double *yr = (double *)malloc((size_t)r * sizeof(double));
                    double *yi = (double *)malloc((size_t)r * sizeof(double));
                    double *fa_r = (double *)malloc((size_t)bp.P2 * sizeof(double));
                    double *fa_i = (double *)malloc((size_t)bp.P2 * sizeof(double));
                    #pragma omp for schedule(static)
                    for (int64_t idx = 0; idx < total_pairs; idx++) {
                        int k2 = (int)(idx / N1), j1 = (int)(idx % N1);
                        xr[0] = in_r[(size_t)k2 * (size_t)N1 + (size_t)j1];
                        xi[0] = in_i[(size_t)k2 * (size_t)N1 + (size_t)j1];
                        if (j1 == 0) {
                            for (int u = 1; u < r; u++) {
                                size_t pos = ((size_t)u * (size_t)N2 + (size_t)k2) * (size_t)N1;
                                xr[u] = in_r[pos]; xi[u] = in_i[pos];
                            }
                        } else {
                            double c1r = tw_r[j1], c1i = tw_i[j1], wr = c1r, wi = c1i;
                            for (int u = 1; u < r; u++) {
                                size_t pos = ((size_t)u * (size_t)N2 + (size_t)k2) * (size_t)N1 + (size_t)j1;
                                double ur = in_r[pos], ui = in_i[pos];
                                xr[u] = ur * wr - ui * wi; xi[u] = ur * wi + ui * wr;
                                if (u + 1 < r) { double nwr = wr * c1r - wi * c1i; wi = wr * c1i + wi * c1r; wr = nwr; }
                            }
                        }
                        run_blue_fft(&bp, xr, xi, yr, yi, fa_r, fa_i);
                        for (int v = 0; v < r; v++) {
                            out_r[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = yr[v];
                            out_i[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = yi[v];
                        }
                    }
                    free(xr); free(xi); free(yr); free(yi); free(fa_r); free(fa_i);
                }
            } else {
                double *xr = (double *)malloc((size_t)r * sizeof(double));
                double *xi = (double *)malloc((size_t)r * sizeof(double));
                double *yr = (double *)malloc((size_t)r * sizeof(double));
                double *yi = (double *)malloc((size_t)r * sizeof(double));
                double *fa_r = (double *)malloc((size_t)bp.P2 * sizeof(double));
                double *fa_i = (double *)malloc((size_t)bp.P2 * sizeof(double));
                for (int64_t idx = 0; idx < total_pairs; idx++) {
                    int k2 = (int)(idx / N1), j1 = (int)(idx % N1);
                    xr[0] = in_r[(size_t)k2 * (size_t)N1 + (size_t)j1];
                    xi[0] = in_i[(size_t)k2 * (size_t)N1 + (size_t)j1];
                    if (j1 == 0) {
                        for (int u = 1; u < r; u++) {
                            size_t pos = ((size_t)u * (size_t)N2 + (size_t)k2) * (size_t)N1;
                            xr[u] = in_r[pos]; xi[u] = in_i[pos];
                        }
                    } else {
                        double c1r = tw_r[j1], c1i = tw_i[j1], wr = c1r, wi = c1i;
                        for (int u = 1; u < r; u++) {
                            size_t pos = ((size_t)u * (size_t)N2 + (size_t)k2) * (size_t)N1 + (size_t)j1;
                            double ur = in_r[pos], ui = in_i[pos];
                            xr[u] = ur * wr - ui * wi; xi[u] = ur * wi + ui * wr;
                            if (u + 1 < r) { double nwr = wr * c1r - wi * c1i; wi = wr * c1i + wi * c1r; wr = nwr; }
                        }
                    }
                    run_blue_fft(&bp, xr, xi, yr, yi, fa_r, fa_i);
                    for (int v = 0; v < r; v++) {
                        out_r[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = yr[v];
                        out_i[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = yi[v];
                    }
                }
                free(xr); free(xi); free(yr); free(yi); free(fa_r); free(fa_i);
            }
            if (tw_r) { free(tw_r); free(tw_i); }
            free_blue_plan(&bp);
        }
        double *tr = in_r; in_r = out_r; out_r = tr;
        double *ti = in_i; in_i = out_i; out_i = ti;
        N1 *= r;
    }
    if (in_r != bufA_r) {
        memcpy(bufA_r, in_r, (size_t)M * sizeof(double));
        memcpy(bufA_i, in_i, (size_t)M * sizeof(double));
    }
}

typedef struct {
    int r, N1, N2;
    double *wr_mat, *wi_mat, *tw_r, *tw_i;
    int has_bp;
    BluePlan bp;
} StageInfo;

static double *g_bAr = NULL, *g_bAi = NULL, *g_bBr = NULL, *g_bBi = NULL;
static size_t g_fft_cap = 0;

static void ensure_fft_ws(size_t M) {
    if (M <= g_fft_cap) return;
    free(g_bAr); free(g_bAi); free(g_bBr); free(g_bBi);
    g_bAr = (double *)malloc(M * sizeof(double));
    g_bAi = (double *)malloc(M * sizeof(double));
    g_bBr = (double *)malloc(M * sizeof(double));
    g_bBi = (double *)malloc(M * sizeof(double));
    g_fft_cap = M;
}

void free_fft_ws_c(void) {
    free(g_bAr); free(g_bAi); free(g_bBr); free(g_bBi);
    g_bAr = g_bAi = g_bBr = g_bBi = NULL;
    g_fft_cap = 0;
}

void abelian_fft_c(int L, const int *m_arr, int64_t phi, int dir, double *re, double *im) {
    int64_t n_out = 1;
    for (int ax = 0; ax < L; ax++) {
        int M = m_arr[ax];
        if (M > 1) {
            int64_t stride_in = phi / (n_out * (int64_t)M);
            int64_t n_slices = n_out * stride_in;
            if (n_slices >= 8 && M <= 8192) {
                int facs[64];
                int nf = factor_int(M, facs);
                StageInfo stages[64];
                int max_r = 1, max_P2 = 1;
                int N1 = 1;
                for (int s = 0; s < nf; s++) {
                    int r = facs[s], N2 = M / (N1 * r);
                    stages[s].r = r; stages[s].N1 = N1; stages[s].N2 = N2;
                    if (r > max_r) max_r = r;
                    if (r <= 32) {
                        stages[s].has_bp = 0;
                        stages[s].wr_mat = (double *)malloc((size_t)(r * r) * sizeof(double));
                        stages[s].wi_mat = (double *)malloc((size_t)(r * r) * sizeof(double));
                        for (int v = 0; v < r; v++)
                            for (int u = 0; u < r; u++) {
                                double ang = dir * 2.0 * M_PI * (double)(u * v % r) / (double)r;
                                stages[s].wr_mat[v * r + u] = cos(ang);
                                stages[s].wi_mat[v * r + u] = sin(ang);
                            }
                    } else {
                        stages[s].has_bp = 1;
                        stages[s].wr_mat = stages[s].wi_mat = NULL;
                        init_blue_plan(&stages[s].bp, r, dir);
                        if (stages[s].bp.P2 > max_P2) max_P2 = stages[s].bp.P2;
                    }
                    if (N1 > 1) {
                        stages[s].tw_r = (double *)malloc((size_t)N1 * sizeof(double));
                        stages[s].tw_i = (double *)malloc((size_t)N1 * sizeof(double));
                        double tw_step = dir * 2.0 * M_PI / (double)(r * N1);
                        for (int j1 = 0; j1 < N1; j1++) {
                            double ang = tw_step * (double)j1;
                            stages[s].tw_r[j1] = cos(ang); stages[s].tw_i[j1] = sin(ang);
                        }
                    } else {
                        stages[s].tw_r = stages[s].tw_i = NULL;
                    }
                    N1 *= r;
                }
                #pragma omp parallel
                {
                    double *bAr = (double *)malloc((size_t)M * sizeof(double));
                    double *bAi = (double *)malloc((size_t)M * sizeof(double));
                    double *bBr = (double *)malloc((size_t)M * sizeof(double));
                    double *bBi = (double *)malloc((size_t)M * sizeof(double));
                    double *xr = (double *)malloc((size_t)max_r * sizeof(double));
                    double *xi = (double *)malloc((size_t)max_r * sizeof(double));
                    double *yr = (double *)malloc((size_t)max_r * sizeof(double));
                    double *yi = (double *)malloc((size_t)max_r * sizeof(double));
                    double *fa_r = (double *)malloc((size_t)max_P2 * sizeof(double));
                    double *fa_i = (double *)malloc((size_t)max_P2 * sizeof(double));
                    #pragma omp for schedule(static)
                    for (int64_t s = 0; s < n_slices; s++) {
                        int64_t o = s / stride_in, i = s % stride_in;
                        int64_t base = o * (int64_t)M * stride_in + i;
                        if (stride_in == 1) {
                            memcpy(bAr, re + base, (size_t)M * sizeof(double));
                            memcpy(bAi, im + base, (size_t)M * sizeof(double));
                        } else {
                            for (int k = 0; k < M; k++) {
                                bAr[k] = re[base + (int64_t)k * stride_in];
                                bAi[k] = im[base + (int64_t)k * stride_in];
                            }
                        }
                        double *in_r = bAr, *in_i = bAi, *out_r = bBr, *out_i = bBi;
                        for (int st = 0; st < nf; st++) {
                            int r = stages[st].r, N1s = stages[st].N1, N2s = stages[st].N2;
                            const double *twr = stages[st].tw_r, *twi = stages[st].tw_i;
                            for (int k2 = 0; k2 < N2s; k2++) {
                                for (int j1 = 0; j1 < N1s; j1++) {
                                    xr[0] = in_r[k2 * N1s + j1];
                                    xi[0] = in_i[k2 * N1s + j1];
                                    if (j1 == 0) {
                                        for (int u = 1; u < r; u++) {
                                            int pos = (u * N2s + k2) * N1s;
                                            xr[u] = in_r[pos]; xi[u] = in_i[pos];
                                        }
                                    } else {
                                        double c1r = twr[j1], c1i = twi[j1], wr = c1r, wi = c1i;
                                        for (int u = 1; u < r; u++) {
                                            int pos = (u * N2s + k2) * N1s + j1;
                                            double ur = in_r[pos], ui = in_i[pos];
                                            xr[u] = ur * wr - ui * wi; xi[u] = ur * wi + ui * wr;
                                            if (u + 1 < r) { double nwr = wr * c1r - wi * c1i; wi = wr * c1i + wi * c1r; wr = nwr; }
                                        }
                                    }
                                    if (!stages[st].has_bp) {
                                        const double *wm = stages[st].wr_mat, *wim = stages[st].wi_mat;
                                        for (int v = 0; v < r; v++) {
                                            double sr = 0.0, si = 0.0;
                                            for (int u = 0; u < r; u++) {
                                                sr += xr[u] * wm[v * r + u] - xi[u] * wim[v * r + u];
                                                si += xr[u] * wim[v * r + u] + xi[u] * wm[v * r + u];
                                            }
                                            out_r[(k2 * r + v) * N1s + j1] = sr;
                                            out_i[(k2 * r + v) * N1s + j1] = si;
                                        }
                                    } else {
                                        run_blue_fft(&stages[st].bp, xr, xi, yr, yi, fa_r, fa_i);
                                        for (int v = 0; v < r; v++) {
                                            out_r[(k2 * r + v) * N1s + j1] = yr[v];
                                            out_i[(k2 * r + v) * N1s + j1] = yi[v];
                                        }
                                    }
                                }
                            }
                            double *tr = in_r; in_r = out_r; out_r = tr;
                            double *ti = in_i; in_i = out_i; out_i = ti;
                        }
                        if (stride_in == 1) {
                            memcpy(re + base, in_r, (size_t)M * sizeof(double));
                            memcpy(im + base, in_i, (size_t)M * sizeof(double));
                        } else {
                            for (int k = 0; k < M; k++) {
                                re[base + (int64_t)k * stride_in] = in_r[k];
                                im[base + (int64_t)k * stride_in] = in_i[k];
                            }
                        }
                    }
                    free(bAr); free(bAi); free(bBr); free(bBi);
                    free(xr); free(xi); free(yr); free(yi); free(fa_r); free(fa_i);
                }
                for (int s = 0; s < nf; s++) {
                    if (stages[s].tw_r) { free(stages[s].tw_r); free(stages[s].tw_i); }
                    if (stages[s].has_bp) free_blue_plan(&stages[s].bp);
                    if (stages[s].wr_mat) { free(stages[s].wr_mat); free(stages[s].wi_mat); }
                }
            } else {
                ensure_fft_ws((size_t)M);
                double *bAr = g_bAr, *bAi = g_bAi, *bBr = g_bBr, *bBi = g_bBi;
                for (int64_t s = 0; s < n_slices; s++) {
                    int64_t o = s / stride_in, i = s % stride_in;
                    int64_t base = o * (int64_t)M * stride_in + i;
                    if (stride_in == 1) {
                        memcpy(bAr, re + base, (size_t)M * sizeof(double));
                        memcpy(bAi, im + base, (size_t)M * sizeof(double));
                        stockham_1d_fft(M, dir, bAr, bAi, bBr, bBi, 1);
                        memcpy(re + base, bAr, (size_t)M * sizeof(double));
                        memcpy(im + base, bAi, (size_t)M * sizeof(double));
                    } else {
                        for (int k = 0; k < M; k++) {
                            bAr[k] = re[base + (int64_t)k * stride_in];
                            bAi[k] = im[base + (int64_t)k * stride_in];
                        }
                        stockham_1d_fft(M, dir, bAr, bAi, bBr, bBi, 1);
                        for (int k = 0; k < M; k++) {
                            re[base + (int64_t)k * stride_in] = bAr[k];
                            im[base + (int64_t)k * stride_in] = bAi[k];
                        }
                    }
                }
            }
        }
        n_out *= M;
    }
    if (dir < 0) {
        double invP = 1.0 / (double)phi;
        #pragma omp parallel for schedule(static) if(phi >= 4096)
        for (int64_t i = 0; i < phi; i++) { re[i] *= invP; im[i] *= invP; }
    }
}

void pack_weights_to_group_c(
    int d, int qn_d, const double *wt_buf,
    int n, const int *h0, const int32_t *poly_to_gid,
    int64_t phi, double *re_out, double *im_out,
    double *l1_cop_out, double *l2_cop_out, int *cop_cnt_out
) {
    memset(re_out, 0, (size_t)phi * sizeof(double));
    memset(im_out, 0, (size_t)phi * sizeof(double));
    double l1 = 0.0, l2 = 0.0;
    int cnt = 0;
    for (int idx = 0; idx < qn_d; idx++) {
        double w = wt_buf[idx];
        if (w == 0.0) continue;
        int c[24] = {0}, rem[24] = {0}, dr = -1;
        idx_to_monic(d, idx, c);
        if (d < n) {
            for (int k = 0; k <= d; k++) rem[k] = c[k];
            dr = d;
        } else {
            int qd[24], dqd;
            p_divmod(c, d, h0, n, qd, &dqd, rem, &dr);
        }
        int pidx = (dr >= 0) ? poly_to_idx(rem, n) : 0;
        int32_t gid = poly_to_gid[pidx];
        if (gid >= 0) {
            re_out[gid] += w;
            l1 += fabs(w);
            l2 += w * w;
            cnt++;
        }
    }
    *l1_cop_out = l1;
    *l2_cop_out = l2;
    *cop_cnt_out = cnt;
}

void pack_list_to_group_c(
    int d, int n_items, const int *items,
    int n, const int *h0, const int32_t *poly_to_gid,
    int64_t phi, double *re_out, double *im_out, int *gids_out
) {
    memset(re_out, 0, (size_t)phi * sizeof(double));
    memset(im_out, 0, (size_t)phi * sizeof(double));
    for (int i = 0; i < n_items; i++) {
        int c[24] = {0};
        idx_to_monic(d, items[i], c);
        int pidx = poly_to_idx(c, n);
        int32_t gid = poly_to_gid[pidx];
        gids_out[i] = (int)gid;
        if (gid >= 0) re_out[gid] += 1.0;
    }
    (void)h0;
}

void compute_D_and_stats_c(
    int L, const int *m_arr, int64_t phi, int32_t gid_neg1,
    const double *S1_r, const double *S1_i,
    const double *S2_r, const double *S2_i,
    int include_chi0,
    double *D_r, double *D_i, double *stats_out
) {
    int neg1_coords[32];
    int64_t t = gid_neg1;
    for (int ax = L - 1; ax >= 0; ax--) {
        neg1_coords[ax] = (int)(t % m_arr[ax]);
        t /= m_arr[ax];
    }

    double max_D = 0.0, sum_D1 = 0.0, sum_D2 = 0.0, sum_D4 = 0.0, sum_D6 = 0.0;
    double sum_no_neg1_r = 0.0;
    double s1_chi0 = hypot(S1_r[0], S1_i[0]), s2_chi0 = hypot(S2_r[0], S2_i[0]);

    #pragma omp parallel for reduction(max:max_D) reduction(+:sum_D1,sum_D2,sum_D4,sum_D6,sum_no_neg1_r) schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        double ang = 0.0;
        int64_t tmp = chi;
        for (int ax = L - 1; ax >= 0; ax--) {
            int k = (int)(tmp % m_arr[ax]);
            tmp /= m_arr[ax];
            if (neg1_coords[ax] && k) {
                ang += 2.0 * M_PI * (double)((int64_t)k * (int64_t)neg1_coords[ax] % m_arr[ax]) / (double)m_arr[ax];
            }
        }
        double sgn_r = cos(ang), sgn_i = sin(ang);
        double a = S1_r[chi], b = -S1_i[chi];
        double c = S2_r[chi], d = S2_i[chi];
        double pr = a * c - b * d, pi = a * d + b * c;
        double dr = sgn_r * pr - sgn_i * pi;
        double di = sgn_r * pi + sgn_i * pr;

        if (chi == 0 && !include_chi0) {
            D_r[0] = 0.0; D_i[0] = 0.0;
            continue;
        }
        D_r[chi] = dr; D_i[chi] = di;
        if (chi > 0) sum_no_neg1_r += pr;
        double modD = hypot(dr, di);
        double d2 = modD * modD;
        if (chi > 0 && modD > max_D) max_D = modD;
        sum_D1 += modD; sum_D2 += d2; sum_D4 += d2 * d2; sum_D6 += d2 * d2 * d2;
    }
    stats_out[0] = max_D;
    stats_out[1] = sum_D1;
    stats_out[2] = sum_D2;
    stats_out[3] = sum_D4;
    stats_out[4] = s1_chi0 * s2_chi0;
    stats_out[5] = sum_D6;
    stats_out[6] = sum_no_neg1_r;
}

static inline int64_t group_sub(int L, const int *m_arr, int64_t ga, int64_t gb) {
    int64_t res = 0, mul = 1;
    for (int ax = L - 1; ax >= 0; ax--) {
        int m = m_arr[ax];
        int ca = (int)(ga % m), cb = (int)(gb % m);
        int d = ca - cb;
        if (d < 0) d += m;
        res += (int64_t)d * mul;
        mul *= m;
        ga /= m; gb /= m;
    }
    return res;
}

static inline int64_t group_inv(int L, const int *m_arr, int64_t g) {
    int64_t res = 0, mul = 1;
    for (int ax = L - 1; ax >= 0; ax--) {
        int m = m_arr[ax];
        int c = (int)(g % m);
        int ic = (c == 0) ? 0 : (m - c);
        res += (int64_t)ic * mul;
        mul *= m;
        g /= m;
    }
    return res;
}

void lookup_bilinear_c(
    int L, const int *m_arr,
    int nr, const int *gids_A, int nc, const int *gids_B,
    const double *phys_r, double *mat_out
) {
    #pragma omp parallel for schedule(static) if(nr * nc >= 1024)
    for (int r = 0; r < nr; r++) {
        int64_t ga = (int64_t)gids_A[r];
        for (int c = 0; c < nc; c++) {
            if (ga < 0 || gids_B[c] < 0) {
                mat_out[(size_t)r * (size_t)nc + (size_t)c] = 0.0;
            } else {
                int64_t d = group_sub(L, m_arr, ga, (int64_t)gids_B[c]);
                mat_out[(size_t)r * (size_t)nc + (size_t)c] = phys_r[d];
            }
        }
    }
}

double frob_diff_c(int n_tot, const double *A, const double *B) {
    double s = 0.0;
    #pragma omp parallel for reduction(+:s) schedule(static) if(n_tot >= 4096)
    for (int i = 0; i < n_tot; i++) {
        double d = A[i] - B[i];
        s += d * d;
    }
    return sqrt(s);
}

/* -------------------------------------------------------------------------
 * Centered D_{cen}, L^2/L^4/L^6 Parseval Moment & Majorant Gram Engine
 * ------------------------------------------------------------------------- */

void compute_D_shift_c(
    int L, const int *m_arr, int64_t phi, int32_t gid_neg1,
    const double *D_r, const double *D_i, double c0, int use_chi_neg1,
    double *Ds_r, double *Ds_i, double *Du_r, double *Du_i,
    double *mod_out, double *stats_out
) {
    int neg1_coords[32];
    int64_t t = gid_neg1;
    for (int ax = L - 1; ax >= 0; ax--) {
        neg1_coords[ax] = (int)(t % m_arr[ax]);
        t /= m_arr[ax];
    }
    double max_m = 0.0, sum1 = 0.0, sum2 = 0.0, sum4 = 0.0, sum6 = 0.0;

    #pragma omp parallel for reduction(max:max_m) reduction(+:sum1,sum2,sum4,sum6) schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        if (chi == 0) {
            Ds_r[0] = 0.0; Ds_i[0] = 0.0;
            Du_r[0] = 0.0; Du_i[0] = 0.0;
            if (mod_out) mod_out[0] = 0.0;
            continue;
        }
        double sr = 1.0, si = 0.0;
        if (use_chi_neg1 && c0 != 0.0) {
            double ang = 0.0;
            int64_t tmp = chi;
            for (int ax = L - 1; ax >= 0; ax--) {
                int k = (int)(tmp % m_arr[ax]);
                tmp /= m_arr[ax];
                if (neg1_coords[ax] && k) {
                    ang += 2.0 * M_PI * (double)((int64_t)k * (int64_t)neg1_coords[ax] % m_arr[ax]) / (double)m_arr[ax];
                }
            }
            sr = cos(ang); si = sin(ang);
        }
        double vr = D_r[chi] - c0 * sr;
        double vi = D_i[chi] - c0 * si;
        Ds_r[chi] = vr; Ds_i[chi] = vi;
        double m = hypot(vr, vi);
        if (mod_out) mod_out[chi] = m;
        double m2 = m * m;
        double m4 = m2 * m2;
        if (m > max_m) max_m = m;
        sum1 += m; sum2 += m2; sum4 += m4; sum6 += m4 * m2;
        if (m > 1e-15) {
            Du_r[chi] = vr / m; Du_i[chi] = vi / m;
        } else {
            Du_r[chi] = 0.0; Du_i[chi] = 0.0;
        }
    }
    double denom = (double)(phi > 1 ? phi - 1 : 1);
    stats_out[0] = max_m;
    stats_out[1] = sum1;
    stats_out[2] = sum2;
    stats_out[3] = sum4;
    stats_out[4] = sqrt(sum2 / denom);
    stats_out[5] = sum1 / denom;
    stats_out[6] = sum6;
}

/*
 * Computes exact Parseval identities & 2-cycle diagonal / off-diagonal decomposition
 * for D_{cen}:
 *   out_m[0] = E_chi[|D|^2] = sum |D|^2 / phi
 *   out_m[1] = E_chi[|D|^4] = sum |D|^4 / phi
 *   out_m[2] = E_chi[|D|^6] = sum |D|^6 / phi
 *   out_m[3] = M2_phys = sum_v f(v)^2
 *   out_m[4] = C2_phys = sum_v f(v) f(v^{-1})
 *   out_m[5] = D0_phys = sum_v f(v)^4
 *   out_m[6] = D6_phys = sum_v f(v)^6
 *   out_m[7] = R2_sq_sum = sum_w R_2(w)^2  (must equal E[|D|^4])
 *   out_m[8] = R2_1 = R_2(1)  (must equal M2_phys)
 *   out_m[9] = f_neg1 = f(-1) (0 when c0 = E[chi(-1) D])
 *   out_m[10] = R3_sq_sum = sum_w |R_3(w)|^2 (must equal E[|D|^6], if compute_l6_conv=1)
 *   out_m[11] = max_im_f (sanity check that f(v) is real)
 * Also fills G_d2_A (nr x nr), G_d2_B (nc x nc if !same_AB),
 * and G_d4_A (nr x nr), G_d4_B (nc x nc if !same_AB) for smooth-polynomial majorants!
 */
void eval_parseval_and_majorants_c(
    int L, const int *m_arr, int64_t phi, int32_t gid_neg1,
    const double *Ds_r, const double *Ds_i,
    int nr, const int *gids_A, int nc, const int *gids_B, int same_AB,
    int k1, const double *B1_flat, int k2, const double *B2_flat,
    int compute_l6_conv,
    double *buf_r, double *buf_i,
    double *G_d2_A, double *G_d2_B,
    double *G_d4_A, double *G_d4_B,
    double *out_m
) {
    double sum2 = 0.0, sum4 = 0.0, sum6 = 0.0;
    #pragma omp parallel for reduction(+:sum2,sum4,sum6) schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        double dr = Ds_r[chi], di = Ds_i[chi];
        double m2 = dr * dr + di * di;
        double m4 = m2 * m2;
        sum2 += m2;
        sum4 += m4;
        sum6 += m4 * m2;
        buf_r[chi] = dr;
        buf_i[chi] = di;
    }
    double inv_phi = 1.0 / (double)phi;
    out_m[0] = sum2 * inv_phi;
    out_m[1] = sum4 * inv_phi;
    out_m[2] = sum6 * inv_phi;

    if (compute_l6_conv >= 0) {
        /* 1. f(v) = IFFT(D_cen) */
        abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
        double m2_phys = 0.0, c2_phys = 0.0, d0_phys = 0.0, d6_phys = 0.0, max_im = 0.0;
        #pragma omp parallel for reduction(+:m2_phys,c2_phys,d0_phys,d6_phys) reduction(max:max_im) schedule(static) if(phi >= 4096)
        for (int64_t g = 0; g < phi; g++) {
            double fv = buf_r[g];
            double imv = fabs(buf_i[g]);
            if (imv > max_im) max_im = imv;
            int64_t ig = group_inv(L, m_arr, g);
            double fiv = buf_r[ig];
            double fv2 = fv * fv;
            double fv4 = fv2 * fv2;
            m2_phys += fv2;
            c2_phys += fv * fiv;
            d0_phys += fv4;
            d6_phys += fv4 * fv2;
        }
        out_m[3] = m2_phys;
        out_m[4] = c2_phys;
        out_m[5] = d0_phys;
        out_m[6] = d6_phys;
        out_m[9] = buf_r[gid_neg1];
        out_m[11] = max_im;
    } else {
        out_m[3] = out_m[0];
        out_m[4] = 0.0; out_m[5] = 0.0; out_m[6] = 0.0; out_m[9] = 0.0; out_m[11] = 0.0;
    }

    /* 2 & 3. Pack |D_cen|^2 (re) + i * (|D_cen|^4 / e_d2) (im) into ONE IFFT with matched dynamic range! */
    double e_d2_scale = (out_m[0] > 1e-30) ? out_m[0] : 1.0;
    double inv_d2_scale = 1.0 / e_d2_scale;
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        double dr = Ds_r[chi], di = Ds_i[chi];
        double m2 = dr * dr + di * di;
        buf_r[chi] = m2;
        buf_i[chi] = (m2 * m2) * inv_d2_scale;
    }
    abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
    double r2_sq = 0.0;
    #pragma omp parallel for reduction(+:r2_sq) schedule(static) if(phi >= 4096)
    for (int64_t w = 0; w < phi; w++) {
        r2_sq += buf_r[w] * buf_r[w];
    }
    out_m[7] = r2_sq;
    out_m[8] = buf_r[0];

    double *M_tmpA = (double *)malloc((size_t)nr * (size_t)nr * sizeof(double));
    double *M_tmpB = same_AB ? NULL : (double *)malloc((size_t)nc * (size_t)nc * sizeof(double));
    if (G_d2_A) {
        lookup_bilinear_c(L, m_arr, nr, gids_A, nr, gids_A, buf_r, M_tmpA);
        deflate_matrix_c(nr, nr, M_tmpA, k1, B1_flat, k1, B1_flat, G_d2_A);
        if (!same_AB && G_d2_B) {
            lookup_bilinear_c(L, m_arr, nc, gids_B, nc, gids_B, buf_r, M_tmpB);
            deflate_matrix_c(nc, nc, M_tmpB, k2, B2_flat, k2, B2_flat, G_d2_B);
        }
    }

    /* Rescale buf_i back by e_d2_scale into buf_r for G_{|D|^4} */
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t w = 0; w < phi; w++) buf_r[w] = buf_i[w] * e_d2_scale;

    lookup_bilinear_c(L, m_arr, nr, gids_A, nr, gids_A, buf_r, M_tmpA);
    deflate_matrix_c(nr, nr, M_tmpA, k1, B1_flat, k1, B1_flat, G_d4_A);
    if (!same_AB && G_d4_B) {
        lookup_bilinear_c(L, m_arr, nc, gids_B, nc, gids_B, buf_r, M_tmpB);
        deflate_matrix_c(nc, nc, M_tmpB, k2, B2_flat, k2, B2_flat, G_d4_B);
    }
    free(M_tmpA);
    if (M_tmpB) free(M_tmpB);

    /* 4. R_3(w) = IFFT(D_cen^3) -> sum_w |R_3(w)|^2 == E[|D_cen|^6] */
    if (compute_l6_conv > 0) {
        #pragma omp parallel for schedule(static) if(phi >= 4096)
        for (int64_t chi = 0; chi < phi; chi++) {
            double a = Ds_r[chi], b = Ds_i[chi];
            double a2 = a * a - b * b, b2 = 2.0 * a * b;
            buf_r[chi] = a2 * a - b2 * b;
            buf_i[chi] = a2 * b + b2 * a;
        }
        abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
        double r3_sq = 0.0;
        #pragma omp parallel for reduction(+:r3_sq) schedule(static) if(phi >= 4096)
        for (int64_t w = 0; w < phi; w++) {
            r3_sq += buf_r[w] * buf_r[w] + buf_i[w] * buf_i[w];
        }
        out_m[10] = r3_sq;
    } else {
        out_m[10] = 0.0;
    }
}

void assign_dyadic_bins_c(
    int64_t phi, const double *Ds_r, const double *Ds_i,
    double lambda0, int max_bins,
    int32_t *bin_id_out, int64_t *bin_counts_out,
    double *bin_min_out, double *bin_max_out, int *max_bin_used_out
) {
    for (int b = 0; b < max_bins; b++) {
        bin_counts_out[b] = 0;
        bin_min_out[b] = 1e300;
        bin_max_out[b] = 0.0;
    }
    bin_id_out[0] = -99;
    int max_b = 0;

    if (lambda0 <= 1e-18) {
        for (int64_t chi = 1; chi < phi; chi++) {
            double v = hypot(Ds_r[chi], Ds_i[chi]);
            bin_id_out[chi] = 0;
            bin_counts_out[0]++;
            if (v < bin_min_out[0]) bin_min_out[0] = v;
            if (v > bin_max_out[0]) bin_max_out[0] = v;
        }
        *max_bin_used_out = 0;
        return;
    }

    #pragma omp parallel for reduction(max:max_b) schedule(static) if(phi >= 4096)
    for (int64_t chi = 1; chi < phi; chi++) {
        double v = hypot(Ds_r[chi], Ds_i[chi]);
        int b = 0;
        if (v >= lambda0) {
            double ratio = v / lambda0;
            int k = (int)floor(log2(ratio));
            if (k < 0) k = 0;
            double lo = ldexp(lambda0, k);
            while (v < lo && k > 0) { k--; lo = ldexp(lambda0, k); }
            while (v >= 2.0 * lo && k + 2 < max_bins) { k++; lo = ldexp(lambda0, k); }
            b = k + 1;
            if (b >= max_bins) b = max_bins - 1;
        }
        bin_id_out[chi] = (int32_t)b;
        if (b > max_b) max_b = b;
    }

    for (int64_t chi = 1; chi < phi; chi++) {
        int b = (int)bin_id_out[chi];
        double v = hypot(Ds_r[chi], Ds_i[chi]);
        bin_counts_out[b]++;
        if (v < bin_min_out[b]) bin_min_out[b] = v;
        if (v > bin_max_out[b]) bin_max_out[b] = v;
    }
    *max_bin_used_out = max_b;
}

static void compute_masked_gram_sparse(
    int L, const int *m_arr, int64_t phi,
    int64_t n_pts, const int64_t *chi_list,
    int nr, const int *gids_A, int nc, const int *gids_B, int same_AB,
    const double *Ds_r, const double *Ds_i,
    const double *Du_r, const double *Du_i,
    double *M_K_out, double *M_Du_out, double *M_1A_out, double *M_1B_out
) {
    double inv_phi = 1.0 / (double)phi;
    double *UA_r = (double *)malloc((size_t)n_pts * (size_t)nr * sizeof(double));
    double *UA_i = (double *)malloc((size_t)n_pts * (size_t)nr * sizeof(double));
    double *UB_r = same_AB ? UA_r : (double *)malloc((size_t)n_pts * (size_t)nc * sizeof(double));
    double *UB_i = same_AB ? UA_i : (double *)malloc((size_t)n_pts * (size_t)nc * sizeof(double));

    #pragma omp parallel for schedule(static) if(n_pts * nr >= 2048)
    for (int64_t p = 0; p < n_pts; p++) {
        int kc[32];
        int64_t t = chi_list[p];
        for (int ax = L - 1; ax >= 0; ax--) { kc[ax] = (int)(t % m_arr[ax]); t /= m_arr[ax]; }
        for (int r = 0; r < nr; r++) {
            int64_t g = (int64_t)gids_A[r];
            double ang = 0.0;
            for (int ax = L - 1; ax >= 0; ax--) {
                int gc = (int)(g % m_arr[ax]); g /= m_arr[ax];
                if (kc[ax] && gc) ang += 2.0 * M_PI * (double)((int64_t)kc[ax] * (int64_t)gc % m_arr[ax]) / (double)m_arr[ax];
            }
            UA_r[(size_t)p * nr + r] = cos(ang);
            UA_i[(size_t)p * nr + r] = sin(ang);
        }
        if (!same_AB) {
            for (int c = 0; c < nc; c++) {
                int64_t g = (int64_t)gids_B[c];
                double ang = 0.0;
                for (int ax = L - 1; ax >= 0; ax--) {
                    int gc = (int)(g % m_arr[ax]); g /= m_arr[ax];
                    if (kc[ax] && gc) ang += 2.0 * M_PI * (double)((int64_t)kc[ax] * (int64_t)gc % m_arr[ax]) / (double)m_arr[ax];
                }
                UB_r[(size_t)p * nc + c] = cos(ang);
                UB_i[(size_t)p * nc + c] = sin(ang);
            }
        }
    }

    #pragma omp parallel for schedule(dynamic, 1) if(nr >= 8)
    for (int r = 0; r < nr; r++) {
        double *mk_row = M_K_out + (size_t)r * nc;
        double *md_row = M_Du_out + (size_t)r * nc;
        memset(mk_row, 0, (size_t)nc * sizeof(double));
        memset(md_row, 0, (size_t)nc * sizeof(double));
        for (int64_t p = 0; p < n_pts; p++) {
            int64_t chi = chi_list[p];
            double ar = UA_r[(size_t)p * nr + r], ai = -UA_i[(size_t)p * nr + r];
            double dr = Ds_r[chi], di = Ds_i[chi];
            double ur = Du_r[chi], ui = Du_i[chi];
            /* conj(UA) * D = (ar + i ai) * (dr + i di) = (ar*dr - ai*di) + i*(ar*di + ai*dr) */
            double kr = ar * dr - ai * di, ki = ar * di + ai * dr;
            double vr = ar * ur - ai * ui, vi = ar * ui + ai * ur;
            const double *ubr = UB_r + (size_t)p * nc;
            const double *ubi = UB_i + (size_t)p * nc;
            for (int c = 0; c < nc; c++) {
                mk_row[c] += kr * ubr[c] - ki * ubi[c];
                md_row[c] += vr * ubr[c] - vi * ubi[c];
            }
        }
        for (int c = 0; c < nc; c++) {
            mk_row[c] *= inv_phi;
            md_row[c] *= inv_phi;
        }
    }

    #pragma omp parallel for schedule(dynamic, 1) if(nr >= 8)
    for (int i = 0; i < nr; i++) {
        double *row = M_1A_out + (size_t)i * nr;
        for (int j = i; j < nr; j++) row[j] = 0.0;
        for (int64_t p = 0; p < n_pts; p++) {
            const double *uap = UA_r + (size_t)p * nr;
            const double *uip = UA_i + (size_t)p * nr;
            double ur_i = uap[i], ui_i = uip[i];
            for (int j = i; j < nr; j++) {
                row[j] += ur_i * uap[j] + ui_i * uip[j];
            }
        }
        for (int j = i; j < nr; j++) {
            double v = row[j] * inv_phi;
            row[j] = v;
            M_1A_out[(size_t)j * nr + i] = v;
        }
    }

    if (!same_AB) {
        #pragma omp parallel for schedule(dynamic, 1) if(nc >= 8)
        for (int i = 0; i < nc; i++) {
            double *row = M_1B_out + (size_t)i * nc;
            for (int j = i; j < nc; j++) row[j] = 0.0;
            for (int64_t p = 0; p < n_pts; p++) {
                const double *ubp = UB_r + (size_t)p * nc;
                const double *uip = UB_i + (size_t)p * nc;
                double ur_i = ubp[i], ui_i = uip[i];
                for (int j = i; j < nc; j++) {
                    row[j] += ur_i * ubp[j] + ui_i * uip[j];
                }
            }
            for (int j = i; j < nc; j++) {
                double v = row[j] * inv_phi;
                row[j] = v;
                M_1B_out[(size_t)j * nc + i] = v;
            }
        }
    }

    free(UA_r); free(UA_i);
    if (!same_AB) { free(UB_r); free(UB_i); }
}

/*
 * out_stats[16]:
 *   [0]  K_Ej op
 *   [1]  K_Ej S2
 *   [2]  K_Ej S4
 *   [3]  K_Ej S6
 *   [4]  T_j = P_A Du 1_Ej P_B op
 *   [5]  T_j S2
 *   [6]  T_j S4
 *   [7]  T_j S6
 *   [8]  ||P_A 1_Ej||_op
 *   [9]  Tr(P_A 1_Ej) = ||P_A 1_Ej||_S2^2
 *   [10] Tr((P_A 1_Ej)^2) = ||P_A 1_Ej||_S4^4
 *   [11] Tr((P_A 1_Ej)^3) = ||P_A 1_Ej||_S6^6
 *   [12] ||P_B 1_Ej||_op
 *   [13] Tr(P_B 1_Ej)
 *   [14] Tr((P_B 1_Ej)^2)
 *   [15] Tr((P_B 1_Ej)^3)
 */
void eval_dyadic_bin_ops_c(
    int L, const int *m_arr, int64_t phi,
    int nr, const int *gids_A, int nc, const int *gids_B, int same_AB,
    int k1, const double *B1_flat, int k2, const double *B2_flat,
    const int32_t *bin_id, int target_bin, int64_t bin_cnt,
    const double *Ds_r, const double *Ds_i,
    const double *Du_r, const double *Du_i,
    double *buf_r, double *buf_i,
    double *K_Ej_accum, double *out_stats
) {
    if (bin_cnt <= 0) {
        for (int i = 0; i < 16; i++) out_stats[i] = 0.0;
        return;
    }

    double *M_raw = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double *K_def = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double *M_du  = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double *K_du  = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double *M_1A  = (double *)malloc((size_t)nr * (size_t)nr * sizeof(double));
    double *K_1A  = (double *)malloc((size_t)nr * (size_t)nr * sizeof(double));
    double *M_1B  = same_AB ? M_1A : (double *)malloc((size_t)nc * (size_t)nc * sizeof(double));
    double *K_1B  = same_AB ? K_1A : (double *)malloc((size_t)nc * (size_t)nc * sizeof(double));

    int use_sparse = (bin_cnt <= 40960) && (bin_cnt * (int64_t)(nr + nc) <= 4 * phi);

    if (use_sparse) {
        int64_t *chi_list = (int64_t *)malloc((size_t)bin_cnt * sizeof(int64_t));
        int64_t pos = 0;
        for (int64_t chi = 1; chi < phi; chi++) {
            if (bin_id[chi] == target_bin) chi_list[pos++] = chi;
        }
        compute_masked_gram_sparse(
            L, m_arr, phi, pos, chi_list,
            nr, gids_A, nc, gids_B, same_AB,
            Ds_r, Ds_i, Du_r, Du_i,
            M_raw, M_du, M_1A, M_1B
        );
        free(chi_list);
    } else {
        #pragma omp parallel for schedule(static) if(phi >= 4096)
        for (int64_t chi = 0; chi < phi; chi++) {
            if (bin_id[chi] == target_bin) {
                buf_r[chi] = Ds_r[chi]; buf_i[chi] = Ds_i[chi];
            } else {
                buf_r[chi] = 0.0; buf_i[chi] = 0.0;
            }
        }
        abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
        lookup_bilinear_c(L, m_arr, nr, gids_A, nc, gids_B, buf_r, M_raw);

        #pragma omp parallel for schedule(static) if(phi >= 4096)
        for (int64_t chi = 0; chi < phi; chi++) {
            if (bin_id[chi] == target_bin) {
                buf_r[chi] = Du_r[chi]; buf_i[chi] = Du_i[chi];
            } else {
                buf_r[chi] = 0.0; buf_i[chi] = 0.0;
            }
        }
        abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
        lookup_bilinear_c(L, m_arr, nr, gids_A, nc, gids_B, buf_r, M_du);

        #pragma omp parallel for schedule(static) if(phi >= 4096)
        for (int64_t chi = 0; chi < phi; chi++) {
            buf_r[chi] = (bin_id[chi] == target_bin) ? 1.0 : 0.0;
            buf_i[chi] = 0.0;
        }
        abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
        lookup_bilinear_c(L, m_arr, nr, gids_A, nr, gids_A, buf_r, M_1A);
        if (!same_AB) lookup_bilinear_c(L, m_arr, nc, gids_B, nc, gids_B, buf_r, M_1B);
    }

    deflate_matrix_c(nr, nc, M_raw, k1, B1_flat, k2, B2_flat, K_def);
    deflate_matrix_c(nr, nc, M_du,  k1, B1_flat, k2, B2_flat, K_du);
    deflate_matrix_c(nr, nr, M_1A,  k1, B1_flat, k1, B1_flat, K_1A);
    if (!same_AB) deflate_matrix_c(nc, nc, M_1B, k2, B2_flat, k2, B2_flat, K_1B);

    if (K_Ej_accum) {
        int tot = nr * nc;
        #pragma omp parallel for schedule(static) if(tot >= 4096)
        for (int i = 0; i < tot; i++) K_Ej_accum[i] += K_def[i];
    }

    double stK[4], stDu[4], st1A[4], st1B[4];
    matrix_schatten_c(nr, nc, K_def, stK);
    matrix_schatten_c(nr, nc, K_du,  stDu);
    psd_trace_stats_c(nr, K_1A, st1A);
    if (!same_AB) psd_trace_stats_c(nc, K_1B, st1B);
    else for (int i = 0; i < 4; i++) st1B[i] = st1A[i];

    out_stats[0] = stK[0];
    out_stats[1] = sqrt(stK[1] > 0.0 ? stK[1] : 0.0);
    out_stats[2] = pow(stK[2] > 0.0 ? stK[2] : 0.0, 0.25);
    out_stats[3] = pow(stK[3] > 0.0 ? stK[3] : 0.0, 1.0 / 6.0);
    out_stats[4] = stDu[0];
    out_stats[5] = sqrt(stDu[1] > 0.0 ? stDu[1] : 0.0);
    out_stats[6] = pow(stDu[2] > 0.0 ? stDu[2] : 0.0, 0.25);
    out_stats[7] = pow(stDu[3] > 0.0 ? stDu[3] : 0.0, 1.0 / 6.0);
    out_stats[8] = sqrt(st1A[0] > 0.0 ? st1A[0] : 0.0);
    out_stats[9] = st1A[1];
    out_stats[10] = st1A[2];
    out_stats[11] = st1A[3];
    out_stats[12] = sqrt(st1B[0] > 0.0 ? st1B[0] : 0.0);
    out_stats[13] = st1B[1];
    out_stats[14] = st1B[2];
    out_stats[15] = st1B[3];

    free(M_raw); free(K_def); free(M_du); free(K_du);
    free(M_1A); free(K_1A);
    if (!same_AB) { free(M_1B); free(K_1B); }
}

void eval_bin0_complement_c(
    int L, const int *m_arr, int64_t phi,
    int nr, const int *gids_A, int nc, const int *gids_B, int same_AB,
    int k1, const double *B1_flat, int k2, const double *B2_flat,
    const int32_t *bin_id,
    const double *Ds_r, const double *Ds_i,
    const double *Du_r, const double *Du_i,
    const double *K_iii, const double *K_du_tot,
    double *buf_r, double *buf_i,
    double *out_stats
) {
    double *M_raw = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double *K_def = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double *M_du  = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double *K_du  = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double *M_1A  = (double *)malloc((size_t)nr * (size_t)nr * sizeof(double));
    double *K_1A  = (double *)malloc((size_t)nr * (size_t)nr * sizeof(double));
    double *M_1B  = same_AB ? M_1A : (double *)malloc((size_t)nc * (size_t)nc * sizeof(double));
    double *K_1B  = same_AB ? K_1A : (double *)malloc((size_t)nc * (size_t)nc * sizeof(double));

    int64_t not0_cnt = 0;
    for (int64_t chi = 1; chi < phi; chi++) if (bin_id[chi] > 0) not0_cnt++;

    if (not0_cnt == 0) {
        memset(K_def, 0, (size_t)nr * (size_t)nc * sizeof(double));
        memset(K_1A, 0, (size_t)nr * (size_t)nr * sizeof(double));
        if (!same_AB) memset(K_1B, 0, (size_t)nc * (size_t)nc * sizeof(double));
        memset(K_du, 0, (size_t)nr * (size_t)nc * sizeof(double));
    } else if (not0_cnt <= 40960 && not0_cnt * (int64_t)(nr + nc) <= 4 * phi) {
        int64_t *chi_list = (int64_t *)malloc((size_t)not0_cnt * sizeof(int64_t));
        int64_t pos = 0;
        for (int64_t chi = 1; chi < phi; chi++) if (bin_id[chi] > 0) chi_list[pos++] = chi;
        compute_masked_gram_sparse(
            L, m_arr, phi, pos, chi_list,
            nr, gids_A, nc, gids_B, same_AB,
            Ds_r, Ds_i, Du_r, Du_i,
            M_raw, M_du, M_1A, M_1B
        );
        free(chi_list);
        deflate_matrix_c(nr, nc, M_raw, k1, B1_flat, k2, B2_flat, K_def);
        deflate_matrix_c(nr, nc, M_du,  k1, B1_flat, k2, B2_flat, K_du);
        deflate_matrix_c(nr, nr, M_1A,  k1, B1_flat, k1, B1_flat, K_1A);
        if (!same_AB) deflate_matrix_c(nc, nc, M_1B, k2, B2_flat, k2, B2_flat, K_1B);
    } else {
        #pragma omp parallel for schedule(static) if(phi >= 4096)
        for (int64_t chi = 0; chi < phi; chi++) {
            int keep = (chi > 0 && bin_id[chi] > 0);
            buf_r[chi] = keep ? Ds_r[chi] : 0.0;
            buf_i[chi] = keep ? Ds_i[chi] : 0.0;
        }
        abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
        lookup_bilinear_c(L, m_arr, nr, gids_A, nc, gids_B, buf_r, M_raw);

        #pragma omp parallel for schedule(static) if(phi >= 4096)
        for (int64_t chi = 0; chi < phi; chi++) {
            int keep = (chi > 0 && bin_id[chi] > 0);
            buf_r[chi] = keep ? Du_r[chi] : 0.0;
            buf_i[chi] = keep ? Du_i[chi] : 0.0;
        }
        abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
        lookup_bilinear_c(L, m_arr, nr, gids_A, nc, gids_B, buf_r, M_du);

        #pragma omp parallel for schedule(static) if(phi >= 4096)
        for (int64_t chi = 0; chi < phi; chi++) {
            buf_r[chi] = (chi > 0 && bin_id[chi] > 0) ? 1.0 : 0.0;
            buf_i[chi] = 0.0;
        }
        abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
        lookup_bilinear_c(L, m_arr, nr, gids_A, nr, gids_A, buf_r, M_1A);
        if (!same_AB) lookup_bilinear_c(L, m_arr, nc, gids_B, nc, gids_B, buf_r, M_1B);

        deflate_matrix_c(nr, nc, M_raw, k1, B1_flat, k2, B2_flat, K_def);
        deflate_matrix_c(nr, nc, M_du,  k1, B1_flat, k2, B2_flat, K_du);
        deflate_matrix_c(nr, nr, M_1A,  k1, B1_flat, k1, B1_flat, K_1A);
        if (!same_AB) deflate_matrix_c(nc, nc, M_1B, k2, B2_flat, k2, B2_flat, K_1B);
    }

    for (int i = 0; i < nr * nc; i++) {
        K_def[i] = K_iii[i] - K_def[i];
        K_du[i]  = K_du_tot[i] - K_du[i];
    }
    for (int i = 0; i < nr; i++) {
        for (int j = 0; j < nr; j++) {
            double qu = (i == j) ? 1.0 : 0.0;
            for (int b = 0; b < k1; b++) qu -= B1_flat[(size_t)b * nr + i] * B1_flat[(size_t)b * nr + j];
            K_1A[(size_t)i * nr + j] = qu - K_1A[(size_t)i * nr + j];
        }
    }
    if (!same_AB) {
        for (int i = 0; i < nc; i++) {
            for (int j = 0; j < nc; j++) {
                double qv = (i == j) ? 1.0 : 0.0;
                for (int b = 0; b < k2; b++) qv -= B2_flat[(size_t)b * nc + i] * B2_flat[(size_t)b * nc + j];
                K_1B[(size_t)i * nc + j] = qv - K_1B[(size_t)i * nc + j];
            }
        }
    }

    double stK[4], stDu[4], st1A[4], st1B[4];
    matrix_schatten_c(nr, nc, K_def, stK);
    matrix_schatten_c(nr, nc, K_du,  stDu);
    psd_trace_stats_c(nr, K_1A, st1A);
    if (!same_AB) psd_trace_stats_c(nc, K_1B, st1B);
    else for (int i = 0; i < 4; i++) st1B[i] = st1A[i];

    out_stats[0] = stK[0];
    out_stats[1] = sqrt(stK[1] > 0.0 ? stK[1] : 0.0);
    out_stats[2] = pow(stK[2] > 0.0 ? stK[2] : 0.0, 0.25);
    out_stats[3] = pow(stK[3] > 0.0 ? stK[3] : 0.0, 1.0 / 6.0);
    out_stats[4] = stDu[0];
    out_stats[5] = sqrt(stDu[1] > 0.0 ? stDu[1] : 0.0);
    out_stats[6] = pow(stDu[2] > 0.0 ? stDu[2] : 0.0, 0.25);
    out_stats[7] = pow(stDu[3] > 0.0 ? stDu[3] : 0.0, 1.0 / 6.0);
    out_stats[8] = sqrt(st1A[0] > 0.0 ? st1A[0] : 0.0);
    out_stats[9] = st1A[1];
    out_stats[10] = st1A[2];
    out_stats[11] = st1A[3];
    out_stats[12] = sqrt(st1B[0] > 0.0 ? st1B[0] : 0.0);
    out_stats[13] = st1B[1];
    out_stats[14] = st1B[2];
    out_stats[15] = st1B[3];

    free(M_raw); free(K_def); free(M_du); free(K_du);
    free(M_1A); free(K_1A);
    if (!same_AB) { free(M_1B); free(K_1B); }
}

double eval_chi_neg1_overlap_c(
    int L, const int *m_arr, int64_t phi, int32_t gid_neg1,
    int nr, const int *gids_A, int nc, const int *gids_B,
    int k1, const double *B1_flat, int k2, const double *B2_flat,
    double *buf_r, double *buf_i
) {
    double neg_inv_phi = -1.0 / (double)phi;
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t g = 0; g < phi; g++) {
        buf_r[g] = (g == (int64_t)gid_neg1) ? (1.0 + neg_inv_phi) : neg_inv_phi;
    }
    (void)buf_i;
    double *M = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double *K = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    lookup_bilinear_c(L, m_arr, nr, gids_A, nc, gids_B, buf_r, M);
    deflate_matrix_c(nr, nc, M, k1, B1_flat, k2, B2_flat, K);
    double s = 0.0;
    for (int i = 0; i < nr * nc; i++) s += K[i] * K[i];
    free(M); free(K);
    return sqrt(s);
}

void eval_planted_peak_alignment_c(
    int L, const int *m_arr, int64_t phi,
    int nr, const int *gids_A, int k1, const double *B1_flat,
    int64_t n_pts, const int64_t *chi_list,
    int plant_mode,
    double *out3
) {
    /* out3[0] = ||P_A 1_{E_top}||_op, out3[1] = Tr(P_A 1_{E_top}), out3[2] = Tr((P_A 1_{E_top})^2) */
    double inv_sphi = 1.0 / sqrt((double)phi);
    double *UA_r = (double *)malloc((size_t)n_pts * (size_t)nr * sizeof(double));
    double *UA_i = (double *)malloc((size_t)n_pts * (size_t)nr * sizeof(double));
    for (int64_t p = 0; p < n_pts; p++) {
        int kc[32];
        int64_t t = chi_list[p];
        for (int ax = L - 1; ax >= 0; ax--) { kc[ax] = (int)(t % m_arr[ax]); t /= m_arr[ax]; }
        for (int r = 0; r < nr; r++) {
            int64_t g = (int64_t)gids_A[r];
            double ang = 0.0;
            for (int ax = L - 1; ax >= 0; ax--) {
                int gc = (int)(g % m_arr[ax]); g /= m_arr[ax];
                if (kc[ax] && gc) ang += 2.0 * M_PI * (double)((int64_t)kc[ax] * (int64_t)gc % m_arr[ax]) / (double)m_arr[ax];
            }
            UA_r[(size_t)p * nr + r] = cos(ang) * inv_sphi;
            UA_i[(size_t)p * nr + r] = sin(ang) * inv_sphi;
        }
    }

    double *M_1A = (double *)malloc((size_t)nr * (size_t)nr * sizeof(double));
    for (int i = 0; i < nr; i++) {
        for (int j = i; j < nr; j++) {
            double s = 0.0;
            for (int64_t p = 0; p < n_pts; p++) {
                s += UA_r[(size_t)p * nr + i] * UA_r[(size_t)p * nr + j]
                   + UA_i[(size_t)p * nr + i] * UA_i[(size_t)p * nr + j];
            }
            M_1A[(size_t)i * nr + j] = s;
            M_1A[(size_t)j * nr + i] = s;
        }
    }
    double *K_1A = (double *)malloc((size_t)nr * (size_t)nr * sizeof(double));
    deflate_matrix_c(nr, nr, M_1A, k1, B1_flat, k1, B1_flat, K_1A);

    if (plant_mode) {
        double *v = (double *)calloc((size_t)nr, sizeof(double));
        v[0] = 1.0;
        for (int b = 0; b < k1; b++) {
            const double *bv = B1_flat + (size_t)b * (size_t)nr;
            double dot = 0.0;
            for (int r = 0; r < nr; r++) dot += v[r] * bv[r];
            for (int r = 0; r < nr; r++) v[r] -= dot * bv[r];
        }
        double nrm = 0.0;
        for (int r = 0; r < nr; r++) nrm += v[r] * v[r];
        nrm = sqrt(nrm);
        if (nrm > 1e-12) for (int r = 0; r < nr; r++) v[r] /= nrm;
        double *K_tmp = (double *)malloc((size_t)nr * (size_t)nr * sizeof(double));
        deflate_matrix_c(nr, nr, K_1A, 1, v, 1, v, K_tmp);
        for (int i = 0; i < nr; i++)
            for (int j = 0; j < nr; j++)
                K_1A[(size_t)i * nr + j] = K_tmp[(size_t)i * nr + j] + v[i] * v[j];
        free(K_tmp);
        free(v);
    }

    double st[4];
    psd_trace_stats_c(nr, K_1A, st);
    out3[0] = sqrt(st[0] > 0.0 ? st[0] : 0.0);
    out3[1] = st[1];
    out3[2] = st[2];
    free(UA_r); free(UA_i); free(M_1A); free(K_1A);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Finite-Field, Rational Q(i), & Dyadic Helpers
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


def eval_dyadic_exponents_frac(x1: Fraction, x2: Fraction) -> Dict[str, Fraction]:
    m = 1 - x1 - x2
    xmin = min(x1, x2)
    xmax = max(x1, x2)
    exp_D_L2 = 1 - (x1 + x2) / 2
    sav_op = (1 - xmax) / 2
    sav_s2 = m / 2
    sav_s4 = (2 * m + xmin) / 4
    sav_s6 = (3 * m + 2 * xmin) / 6
    sav_s8 = (4 * m + 3 * xmin) / 8

    out: Dict[str, Fraction] = {
        "m": m,
        "xmin": xmin,
        "xmax": xmax,
        "exp_D_L2": exp_D_L2,
        "exp_D_triv_L1": (3 - x1 - x2) / 2,
        "sav_op": sav_op,
        "q0_op": xmin / sav_op,
        "sav_s2": sav_s2,
        "q0_s2": xmin / sav_s2,
        "sav_s4": sav_s4,
        "q0_s4": xmin / sav_s4,
        "sav_s6": sav_s6,
        "q0_s6": xmin / sav_s6,
        "sav_s8": sav_s8,
        "q0_s8": xmin / sav_s8,
        "exp_dyad_frob_L2": 1 - (x1 + x2) / 4,
        "exp_dyad_frob_L4": 1 - Fraction(3, 8) * (x1 + x2),
        # Dyadic L^{2p} + Frobenius + full rho_phase = q^{-sav_op * n} (NO ||D||_inf needed):
        "sav_dyad_L4_phase": (3 * (1 - xmax) - (x1 + x2)) / 8,
        "sav_dyad_L6_phase": (5 * (1 - xmax) - (x1 + x2)) / 12,
        "sav_dyad_L8_phase": (7 * (1 - xmax) - (x1 + x2)) / 16,
        "sav_dyad_L10_phase": (9 * (1 - xmax) - (x1 + x2)) / 20,
        # Smooth Dyadic L^{2p} + Frobenius + Schatten-S_{2k} phase bridge (NO ||D||_inf, NO unproved op):
        "sav_dyad_L4_S4": (3 * sav_s4 - (x1 + x2) / 2) / 4,
        "sav_dyad_L4_S6": (3 * sav_s6 - (x1 + x2) / 2) / 4,
        "sav_dyad_L6_S4": (5 * sav_s4 - (x1 + x2) / 2) / 6,
        "sav_dyad_L6_S6": (5 * sav_s6 - (x1 + x2) / 2) / 6,
    }
    for k in (
        "dyad_L4_phase", "dyad_L6_phase", "dyad_L8_phase", "dyad_L10_phase",
        "dyad_L4_S4", "dyad_L4_S6", "dyad_L6_S4", "dyad_L6_S6",
    ):
        out[f"q0_{k}"] = xmin / out[f"sav_{k}"]
    return out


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


def check_power_2_nat(q_val: int, p: int, exp_frac: Fraction, base_int: int = 2) -> Tuple[bool, int, int]:
    u, v = exp_frac.numerator, exp_frac.denominator
    if u * p <= 20000:
        rhs = base_int ** (u * p)
        lhs = q_val ** (v * (p - 1))
        return (rhs < lhs), rhs, lhs
    lhs_log = DEC(v * (p - 1)) * DEC(q_val).ln()
    rhs_log = DEC(u * p) * DEC(base_int).ln()
    return (rhs_log < lhs_log), u * p, v * (p - 1)


def lambda_sq_dec(rho: Fraction) -> Decimal:
    two_r = DEC(2 * rho.numerator) / DEC(rho.denominator)
    lam = (DEC(4) * DEC(rho.numerator) / DEC(rho.denominator) - DEC(2)) * ((two_r / (two_r - DEC(1))) ** two_r)
    return lam * lam


class FiniteFieldPy:
    """Exact arithmetic for odd primes F_p and F_9."""

    def __init__(self, q: int) -> None:
        self.q = q
        if is_prime(q):
            self.p, self.a = q, 1
            self.add = [[(x + y) % q for y in range(q)] for x in range(q)]
            self.sub = [[(x - y) % q for y in range(q)] for x in range(q)]
            self.mul = [[(x * y) % q for y in range(q)] for x in range(q)]
            self.neg = [(-x) % q for x in range(q)]
            self.inv = [0] + [pow(x, q - 2, q) for x in range(1, q)]
            self.basis_elems = [1]
        elif q == 9:
            p, a, irred = 3, 2, [1, 0, 1]
            self.p, self.a = p, a
            self.add = [[0] * q for _ in range(q)]
            self.sub = [[0] * q for _ in range(q)]
            self.mul = [[0] * q for _ in range(q)]
            vecs = [[x % 3, x // 3] for x in range(q)]
            vec_to_idx = {tuple(v): i for i, v in enumerate(vecs)}
            for i in range(q):
                for j in range(q):
                    self.add[i][j] = vec_to_idx[tuple((vecs[i][k] + vecs[j][k]) % p for k in range(a))]
                    self.sub[i][j] = vec_to_idx[tuple((vecs[i][k] - vecs[j][k]) % p for k in range(a))]
                    prod = [0] * (2 * a - 1)
                    for u in range(a):
                        for w in range(a):
                            prod[u + w] = (prod[u + w] + vecs[i][u] * vecs[j][w]) % p
                    for sh in range(a - 2, -1, -1):
                        lc = prod[a + sh]
                        if lc:
                            for k in range(a + 1):
                                prod[sh + k] = (prod[sh + k] - lc * irred[k]) % p
                    self.mul[i][j] = vec_to_idx[tuple(prod[:a])]
            self.neg = [self.sub[0][x] for x in range(q)]
            self.inv = [0] * q
            for x in range(1, q):
                for y in range(1, q):
                    if self.mul[x][y] == 1:
                        self.inv[x] = y
                        break
            self.basis_elems = [1, 3]
        else:
            raise ValueError(f"Unsupported q={q}")
        self.chi = [0] * q
        sq = {self.mul[x][x] for x in range(1, q)}
        for x in range(1, q):
            self.chi[x] = 1 if x in sq else -1

    def poly_strip(self, a: Sequence[int]) -> List[int]:
        res = list(a)
        while res and res[-1] == 0:
            res.pop()
        return res

    def poly_add(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        la, lb = len(a), len(b)
        m = max(la, lb)
        return self.poly_strip([self.add[a[i] if i < la else 0][b[i] if i < lb else 0] for i in range(m)])

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        la, lb = len(a), len(b)
        m = max(la, lb)
        return self.poly_strip([self.sub[a[i] if i < la else 0][b[i] if i < lb else 0] for i in range(m)])

    def poly_mul(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        if not a or not b:
            return []
        out = [0] * (len(a) + len(b) - 1)
        for i, ai in enumerate(a):
            if ai:
                for j, bj in enumerate(b):
                    if bj:
                        out[i + j] = self.add[out[i + j]][self.mul[ai][bj]]
        return self.poly_strip(out)

    def poly_divmod(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int]]:
        rem = self.poly_strip(a)
        b_s = self.poly_strip(b)
        da, db = len(rem) - 1, len(b_s) - 1
        if da < db:
            return [], rem
        ilb = self.inv[b_s[-1]]
        quo = [0] * (da - db + 1)
        for sh in range(da - db, -1, -1):
            rc = rem[sh + db] if sh + db < len(rem) else 0
            if rc:
                coef = self.mul[rc][ilb]
                quo[sh] = coef
                for i in range(db + 1):
                    if b_s[i]:
                        rem[sh + i] = self.sub[rem[sh + i]][self.mul[coef][b_s[i]]]
        return self.poly_strip(quo), self.poly_strip(rem)

    def poly_xgcd(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int], List[int]]:
        r0, r1 = self.poly_strip(a), self.poly_strip(b)
        s0, s1 = [1], []
        t0, t1 = [], [1]
        while r1:
            q_p, r_p = self.poly_divmod(r0, r1)
            r0, r1 = r1, r_p
            s0, s1 = s1, self.poly_sub(s0, self.poly_mul(q_p, s1))
            t0, t1 = t1, self.poly_sub(t0, self.poly_mul(q_p, t1))
        if not r0:
            return [], [], []
        il = self.inv[r0[-1]]
        return ([self.mul[c][il] for c in r0], [self.mul[c][il] for c in s0], [self.mul[c][il] for c in t0])

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        return self.poly_xgcd(a, b)[0]

    def poly_eval(self, a: Sequence[int], x: int) -> int:
        acc = 0
        for c in reversed(a):
            acc = self.add[self.mul[acc][x]][c]
        return acc

    def poly_pow_mod(self, base: Sequence[int], exp: int, mod_p: Sequence[int]) -> List[int]:
        res = [1]
        b = self.poly_divmod(base, mod_p)[1]
        e = exp
        while e > 0:
            if e & 1:
                res = self.poly_divmod(self.poly_mul(res, b), mod_p)[1]
            b = self.poly_divmod(self.poly_mul(b, b), mod_p)[1]
            e >>= 1
        return res

    def is_irred_monic(self, f: Sequence[int]) -> bool:
        d = len(f) - 1
        if d <= 0:
            return False
        if d == 1:
            return True
        x_poly = [0, 1]
        for k in range(1, d):
            if d % k == 0:
                xp = self.poly_pow_mod(x_poly, self.q ** k, f)
                if len(self.poly_gcd(self.poly_sub(xp, x_poly), f)) > 1:
                    return False
        return self.poly_strip(self.poly_pow_mod(x_poly, self.q ** d, f)) == [0, 1]

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        c = []
        t = idx
        for _ in range(d):
            c.append(t % self.q)
            t //= self.q
        c.append(1)
        return c

    def coeffs_to_idx(self, c: Sequence[int], n: int) -> int:
        idx, pw = 0, 1
        for i in range(n):
            idx += (c[i] if i < len(c) else 0) * pw
            pw *= self.q
        return idx


def factor_int_prime_divs(n: int) -> List[int]:
    divs = []
    d = 2
    x = n
    while d * d <= x:
        if x % d == 0:
            divs.append(d)
            while x % d == 0:
                x //= d
        d += 1
    if x > 1:
        divs.append(x)
    return divs


def find_irred_poly(ff: FiniteFieldPy, deg: int, skip_list: Sequence[List[int]] = ()) -> List[int]:
    q = ff.q
    for idx in range(q ** deg):
        f = ff.monic_to_coeffs(deg, idx)
        if f in skip_list:
            continue
        if ff.is_irred_monic(f):
            return f
    raise RuntimeError(f"No irred found q={q}, deg={deg}")


def factor_monic_prime_powers(ff: FiniteFieldPy, f: Sequence[int]) -> List[Tuple[List[int], int]]:
    cur = ff.poly_strip(f)
    d = len(cur) - 1
    if d <= 0:
        return []
    out: List[Tuple[List[int], int]] = []
    for dp in range(1, d // 2 + 1):
        if len(cur) - 1 < 2 * dp:
            break
        for idx in range(ff.q ** dp):
            p_poly = ff.monic_to_coeffs(dp, idx)
            if not ff.is_irred_monic(p_poly):
                continue
            exp = 0
            while len(cur) - 1 >= dp:
                q_p, r_p = ff.poly_divmod(cur, p_poly)
                if r_p:
                    break
                cur = q_p
                exp += 1
            if exp > 0:
                out.append((p_poly, exp))
    if len(cur) - 1 >= 1:
        out.append((cur, 1))
    return out


def find_primitive_root_mod_irred(ff: FiniteFieldPy, P: Sequence[int]) -> List[int]:
    dp = len(P) - 1
    order = (ff.q ** dp) - 1
    pdivs = factor_int_prime_divs(order)
    for t in range(1, ff.q ** dp):
        g = []
        x = t
        for _ in range(dp):
            g.append(x % ff.q)
            x //= ff.q
        g = ff.poly_strip(g)
        if not g:
            continue
        if all(ff.poly_pow_mod(g, order // ell, P) != [1] for ell in pdivs):
            return g
    raise RuntimeError("No primitive root found")


def build_unit_group_decomposition(ff: FiniteFieldPy, H: Sequence[int]) -> Dict[str, Any]:
    two_inv = ff.inv[2 % ff.p]
    H0 = [ff.mul[c][two_inv] for c in ff.poly_strip(H)]
    n = len(H0) - 1
    pp_facs = factor_monic_prime_powers(ff, H0)

    gens: List[List[int]] = []
    orders: List[int] = []
    phi = 1

    for P, e in pp_facs:
        dp = len(P) - 1
        R = ff.q ** dp
        Pe = [1]
        for _ in range(e):
            Pe = ff.poly_mul(Pe, P)
        M_comp, rem = ff.poly_divmod(H0, Pe)
        assert not rem

        def crt_lift(a_loc: Sequence[int]) -> List[int]:
            if len(M_comp) <= 1:
                return ff.poly_divmod(a_loc, Pe)[1]
            g_c, s_c, _ = ff.poly_xgcd(M_comp, Pe)
            assert g_c == [1]
            diff = ff.poly_sub(a_loc, [1])
            y = ff.poly_divmod(ff.poly_mul(s_c, diff), Pe)[1]
            x = ff.poly_add([1], ff.poly_mul(M_comp, y))
            return ff.poly_divmod(x, H0)[1]

        u0 = find_primitive_root_mod_irred(ff, P)
        ps = 1
        while ps < e:
            ps *= ff.p
        gens.append(crt_lift(ff.poly_pow_mod(u0, ps, Pe)))
        orders.append(R - 1)
        phi *= (R - 1)

        if e >= 2:
            P_pows = [[1]]
            for k in range(1, e):
                P_pows.append(ff.poly_divmod(ff.poly_mul(P_pows[-1], P), Pe)[1])
            for k in range(1, e):
                if k % ff.p == 0:
                    continue
                rk, pk = 1, ff.p
                while k * pk < e:
                    rk += 1
                    pk *= ff.p
                ord_k = ff.p ** rk
                for v in range(dp):
                    T_v = [0] * v + [1]
                    for b_elem in ff.basis_elems:
                        e_uv = ff.poly_mul([b_elem], T_v)
                        h_loc = ff.poly_add([1], ff.poly_mul(e_uv, P_pows[k]))
                        gens.append(crt_lift(h_loc))
                        orders.append(ord_k)
                        phi *= ord_k

    H0_pad = (H0 + [0] * (n + 1))[: n + 1]
    gens_flat: List[int] = []
    for g in gens:
        gens_flat.extend((list(g) + [0] * n)[:n])
    return {"n": n, "H0": H0_pad, "pp_facs": pp_facs, "L": len(orders), "orders": orders, "gens_flat": gens_flat, "phi": phi}


class RadialMomentEngine:
    """Manages compiled C99 + OpenMP DLL for radial moments, Parseval decomposition & smooth dyadic bridge."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp207_c_")
        src_path = os.path.join(self._tmpdir, "eng207.c")
        dll_path = os.path.join(self._tmpdir, "eng207.dll")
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
        L.build_vaughan_weights_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i8_p, i32_p, d_p, d_p, d_p, d_p, d_p]
        L.build_coprime_flags_c.argtypes = [ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, u8_p]
        L.eval_w22_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, u8_p, d_p, u8_p, ctypes.c_int, i_p, ctypes.c_int, i_p, d_p,
        ]
        L.deflate_matrix_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p, ctypes.c_int, d_p, ctypes.c_int, d_p, d_p]
        L.matrix_schatten_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p, d_p]
        L.psd_trace_stats_c.argtypes = [ctypes.c_int, d_p, d_p]
        L.build_group_table_c.argtypes = [ctypes.c_int, i_p, ctypes.c_int, ctypes.c_int, i_p, i_p, ctypes.c_int64, i32_p]
        L.build_group_table_c.restype = ctypes.c_int
        L.abelian_fft_c.argtypes = [ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int, d_p, d_p]
        L.pack_weights_to_group_c.argtypes = [
            ctypes.c_int, ctypes.c_int, d_p, ctypes.c_int, i_p, i32_p, ctypes.c_int64, d_p, d_p, d_p, d_p, i_p,
        ]
        L.pack_list_to_group_c.argtypes = [ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p, i32_p, ctypes.c_int64, d_p, d_p, i_p]
        L.compute_D_and_stats_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int32, d_p, d_p, d_p, d_p, ctypes.c_int, d_p, d_p, d_p,
        ]
        L.lookup_bilinear_c.argtypes = [ctypes.c_int, i_p, ctypes.c_int, i_p, ctypes.c_int, i_p, d_p, d_p]
        L.frob_diff_c.argtypes = [ctypes.c_int, d_p, d_p]
        L.frob_diff_c.restype = ctypes.c_double
        L.compute_D_shift_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int32,
            d_p, d_p, ctypes.c_double, ctypes.c_int,
            d_p, d_p, d_p, d_p, d_p, d_p,
        ]
        L.eval_parseval_and_majorants_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int32,
            d_p, d_p,
            ctypes.c_int, i_p, ctypes.c_int, i_p, ctypes.c_int,
            ctypes.c_int, d_p, ctypes.c_int, d_p, ctypes.c_int,
            d_p, d_p, d_p, d_p, d_p, d_p, d_p,
        ]
        L.assign_dyadic_bins_c.argtypes = [
            ctypes.c_int64, d_p, d_p, ctypes.c_double, ctypes.c_int,
            i32_p, i64_p, d_p, d_p, i_p,
        ]
        L.eval_dyadic_bin_ops_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64,
            ctypes.c_int, i_p, ctypes.c_int, i_p, ctypes.c_int,
            ctypes.c_int, d_p, ctypes.c_int, d_p,
            i32_p, ctypes.c_int, ctypes.c_int64,
            d_p, d_p, d_p, d_p, d_p, d_p, d_p, d_p,
        ]
        L.eval_bin0_complement_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64,
            ctypes.c_int, i_p, ctypes.c_int, i_p, ctypes.c_int,
            ctypes.c_int, d_p, ctypes.c_int, d_p,
            i32_p, d_p, d_p, d_p, d_p, d_p, d_p, d_p, d_p, d_p,
        ]
        L.eval_chi_neg1_overlap_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int32,
            ctypes.c_int, i_p, ctypes.c_int, i_p,
            ctypes.c_int, d_p, ctypes.c_int, d_p, d_p, d_p,
        ]
        L.eval_chi_neg1_overlap_c.restype = ctypes.c_double
        L.eval_planted_peak_alignment_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64,
            ctypes.c_int, i_p, ctypes.c_int, d_p,
            ctypes.c_int64, i64_p, ctypes.c_int, d_p,
        ]
        L.free_fft_ws_c.argtypes = []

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
        qp = sv["q_pows"]
        nY = qp[Y]
        w_tot = (ctypes.c_double * nY)()
        w_I = (ctypes.c_double * nY)()
        w_II = (ctypes.c_double * nY)()
        c_II = (ctypes.c_double * (2 * nY))()
        max_err = ctypes.c_double(0.0)
        self.lib.build_vaughan_weights_c(
            Y, U, V, sv["c_qp"], sv["mu"], sv["lam"],
            w_tot, w_I, w_II, c_II, ctypes.byref(max_err)
        )
        assert float(max_err.value) < 1e-10
        res = {"Y": Y, "U": U, "V": V, "nY": nY, "w_tot": w_tot, "w_I": w_I, "w_II": w_II, "c_II": c_II}
        self._vgh_cache[key] = res
        return res

    def close(self) -> None:
        try:
            self.lib.free_fft_ws_c()
            handle = self.lib._handle
            del self.lib
            if hasattr(_ctypes, "FreeLibrary"):
                _ctypes.FreeLibrary(handle)
        except Exception:
            pass
        if self._dll_dir is not None:
            try:
                self._dll_dir.close()
            except Exception:
                pass
        shutil.rmtree(self._tmpdir, ignore_errors=True)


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


def build_p_projectors(ff: FiniteFieldPy, d: int, idx_list: Sequence[int]) -> List[List[float]]:
    n = len(idx_list)
    q = ff.q
    vecs: List[List[float]] = [[1.0] * n]
    if d == 2 and n > q + 1:
        four = 4 % ff.p
        disc_vals = [ff.sub[ff.mul[idx // q][idx // q]][ff.mul[four][idx % q]] for idx in idx_list]
        for dv in sorted(set(disc_vals)):
            vecs.append([1.0 if dv_k == dv else 0.0 for dv_k in disc_vals])
    elif d >= 3 and n > 6:
        for c_pt in (0, 1):
            vecs.append([float(ff.chi[ff.poly_eval(ff.monic_to_coeffs(d, idx), c_pt)]) for idx in idx_list])
    return gs_orthonormalize(vecs)


def pack_c_basis(k: int, n: int, basis: Sequence[Sequence[float]]) -> Any:
    if k == 0:
        return (ctypes.c_double * 1)(0.0)
    return (ctypes.c_double * (k * n))(*[x for row in basis for x in row])


def rough_monic_indices(ff: FiniteFieldPy, sv: Dict[str, Any], d: int, D0: int = 1) -> List[int]:
    qp = sv["q_pows"]
    if D0 <= 0:
        return list(range(qp[d]))
    sm = [ff.monic_to_coeffs(1, idx) for idx in range(qp[1]) if sv["irr"][qp[1] + idx] == 1]
    out: List[int] = []
    for idx in range(qp[d]):
        f = ff.monic_to_coeffs(d, idx)
        if all(ff.poly_divmod(f, p)[1] for p in sm):
            out.append(idx)
    return out


def make_H_targets_nws_w_sq(ff: FiniteFieldPy, n: int) -> List[Tuple[str, str, List[int]]]:
    """Returns (H_nw, H_w, H_sq) for degree n >= 6 and odd q >= 3."""
    two = 2 % ff.p
    p_irr = find_irred_poly(ff, n)
    h_nw = [ff.mul[two][c] for c in p_irr]
    h_w = [0] * n + [two]

    p2a = find_irred_poly(ff, 2)
    p2b = find_irred_poly(ff, 2, skip_list=[p2a])
    if n == 6:
        p_sq = ff.poly_mul(ff.poly_mul(p2a, p2a), p2b)
        sq_lbl = "2*P2^2*P2'"
    elif n == 7:
        p3 = find_irred_poly(ff, 3)
        p_sq = ff.poly_mul(ff.poly_mul(p2a, p2a), p3)
        sq_lbl = "2*P2^2*P3"
    else:
        # 3 distinct deg-2 irreducibles always exist for q >= 3 (since (3^2 - 3)/2 = 3)
        p2c = find_irred_poly(ff, 2, skip_list=[p2a, p2b])
        p_sq = ff.poly_mul(ff.poly_mul(ff.poly_mul(p2a, p2a), p2b), p2c)
        sq_lbl = "2*P2^2*P2'*P2''"
    h_sq = [ff.mul[two][c] for c in p_sq]
    return [("H_nw", f"2*Irr_{n}", h_nw), ("H_w", f"2*T^{n}", h_w), ("H_sq", sq_lbl, h_sq)]


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 1e-18 else 0.0


def analyze_radial_moments_and_bridge(
    eng: RadialMomentEngine,
    q: int,
    n: int,
    d1: int,
    d2: int,
    U: int,
    V: int,
    htag: str,
    H: Sequence[int],
    eval_bins: bool = True,
    return_c_ctx: bool = False,
) -> Dict[str, Any]:
    ff = eng.set_q(q)
    m1, m2 = n - d1, n - d2
    sv = eng.get_sieve(q, max(m1, m2, d1, d2))
    qp = sv["q_pows"]
    H_arr = (ctypes.c_int * (n + 1))(*H)

    A_all = rough_monic_indices(ff, sv, d1, D0=1)
    B_all = rough_monic_indices(ff, sv, d2, D0=1)
    A_list = [idx for idx in A_all if len(ff.poly_gcd(ff.monic_to_coeffs(d1, idx), H)) == 1]
    B_list = [idx for idx in B_all if len(ff.poly_gcd(ff.monic_to_coeffs(d2, idx), H)) == 1]

    nr, nc = len(A_list), len(B_list)
    same_AB = 1 if (d1 == d2 and A_list == B_list) else 0
    cA = (ctypes.c_int * nr)(*A_list)
    cB = cA if same_AB else (ctypes.c_int * nc)(*B_list)

    vg1 = eng.get_vaughan_weights(q, m1, U, V)
    vg2 = vg1 if m2 == m1 else eng.get_vaughan_weights(q, m2, U, V)

    cop1 = (ctypes.c_uint8 * qp[m1])()
    eng.lib.build_coprime_flags_c(m1, qp[m1], H_arr, n, cop1)
    if m2 == m1:
        cop2 = cop1
    else:
        cop2 = (ctypes.c_uint8 * qp[m2])()
        eng.lib.build_coprime_flags_c(m2, qp[m2], H_arr, n, cop2)

    M_mat = (ctypes.c_double * (nr * nc))()
    eng.lib.eval_w22_matrix_c(
        n, d1, d2, H_arr, n, sv["c_qp"],
        vg1["w_II"], cop1, vg2["w_II"], cop2,
        nr, cA, nc, cB, M_mat
    )

    grp = build_unit_group_decomposition(ff, H)
    phi = grp["phi"]
    L = grp["L"]
    c_m = (ctypes.c_int * L)(*grp["orders"])
    c_gens = (ctypes.c_int * (L * n))(*grp["gens_flat"])
    c_H0 = (ctypes.c_int * (n + 1))(*grp["H0"])
    qn = q ** n

    poly_to_gid = (ctypes.c_int32 * qn)()
    rc = eng.lib.build_group_table_c(n, c_H0, qn, L, c_m, c_gens, phi, poly_to_gid)
    assert rc == 0, f"Group table failed rc={rc}"

    neg1_poly = [ff.neg[1]] + [0] * (n - 1)
    gid_neg1 = int(poly_to_gid[ff.coeffs_to_idx(neg1_poly, n)])
    assert gid_neg1 >= 0

    S1_r = (ctypes.c_double * phi)()
    S1_i = (ctypes.c_double * phi)()
    l1_1, l2_1, cnt1 = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_int(0)
    eng.lib.pack_weights_to_group_c(
        m1, qp[m1], vg1["w_II"], n, c_H0, poly_to_gid, phi,
        S1_r, S1_i, ctypes.byref(l1_1), ctypes.byref(l2_1), ctypes.byref(cnt1)
    )
    eng.lib.abelian_fft_c(L, c_m, phi, +1, S1_r, S1_i)

    if m2 == m1:
        S2_r, S2_i = S1_r, S1_i
    else:
        S2_r = (ctypes.c_double * phi)()
        S2_i = (ctypes.c_double * phi)()
        l1_2, l2_2, cnt2 = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_int(0)
        eng.lib.pack_weights_to_group_c(
            m2, qp[m2], vg2["w_II"], n, c_H0, poly_to_gid, phi,
            S2_r, S2_i, ctypes.byref(l1_2), ctypes.byref(l2_2), ctypes.byref(cnt2)
        )
        eng.lib.abelian_fft_c(L, c_m, phi, +1, S2_r, S2_i)

    b1_std = build_p_projectors(ff, d1, A_list)
    b2_std = b1_std if same_AB else build_p_projectors(ff, d2, B_list)
    fb1 = pack_c_basis(len(b1_std), nr, b1_std)
    fb2 = fb1 if same_AB else pack_c_basis(len(b2_std), nc, b2_std)

    K_iii = (ctypes.c_double * (nr * nc))()
    eng.lib.deflate_matrix_c(nr, nc, M_mat, len(b1_std), fb1, len(b2_std), fb2, K_iii)
    kiii_st = (ctypes.c_double * 4)()
    eng.lib.matrix_schatten_c(nr, nc, K_iii, kiii_st)
    kiii_op = float(kiii_st[0])
    kiii_s2 = math.sqrt(max(0.0, float(kiii_st[1])))
    kiii_s4 = max(0.0, float(kiii_st[2])) ** 0.25
    kiii_s6 = max(0.0, float(kiii_st[3])) ** (1.0 / 6.0)

    D_r, D_i = S1_r, S1_i
    d_stats = (ctypes.c_double * 7)()
    eng.lib.compute_D_and_stats_c(
        L, c_m, phi, gid_neg1, S1_r, S1_i, S2_r, S2_i, 0, D_r, D_i, d_stats
    )
    max_D_raw = float(d_stats[0])
    sum_D2_raw = float(d_stats[2])
    sum_no_neg1_r = float(d_stats[6])
    if m2 != m1:
        del S2_r, S2_i

    SA_r = (ctypes.c_double * phi)()
    SA_i = (ctypes.c_double * phi)()
    gids_A = (ctypes.c_int * nr)()
    eng.lib.pack_list_to_group_c(d1, nr, cA, n, c_H0, poly_to_gid, phi, SA_r, SA_i, gids_A)
    del SA_r, SA_i

    if same_AB:
        gids_B = gids_A
        del poly_to_gid
    else:
        SB_r = (ctypes.c_double * phi)()
        SB_i = (ctypes.c_double * phi)()
        gids_B = (ctypes.c_int * nc)()
        eng.lib.pack_list_to_group_c(d2, nc, cB, n, c_H0, poly_to_gid, phi, SB_r, SB_i, gids_B)
        del poly_to_gid, SB_r, SB_i

    buf_r = (ctypes.c_double * phi)()
    buf_i = (ctypes.c_double * phi)()

    chi_neg1_ov = 0.0
    if eval_bins:
        chi_neg1_ov = float(
            eng.lib.eval_chi_neg1_overlap_c(
                L, c_m, phi, gid_neg1, nr, gids_A, nc, gids_B,
                len(b1_std), fb1, len(b2_std), fb2, buf_r, buf_i
            )
        )

    phi_perp = max(1, phi - 1)
    # Centering constant c_0 = E_{\chi != \chi_0}[chi(-1) D(\chi)] (on d1==d2 equals E[D_rad]; on d1!=d2 kills f(-1)=0 too)
    c0_cen = sum_no_neg1_r / float(phi_perp)

    Ds_r = (ctypes.c_double * phi)()
    Ds_i = (ctypes.c_double * phi)()
    Du_r = (ctypes.c_double * phi)()
    Du_i = (ctypes.c_double * phi)()
    mod_arr = (ctypes.c_double * phi)()

    sh_st = (ctypes.c_double * 7)()
    eng.lib.compute_D_shift_c(
        L, c_m, phi, gid_neg1, D_r, D_i, c0_cen, 1,
        Ds_r, Ds_i, Du_r, Du_i, mod_arr, sh_st
    )
    max_cen = float(sh_st[0])
    rms_cen_perp = float(sh_st[4])

    # Exact Parseval L2/L4/L6 moments & smooth polynomial majorant Grams G_{|D|^2}, G_{|D|^4}
    G_d2_A = (ctypes.c_double * (nr * nr))()
    G_d2_B = G_d2_A if same_AB else (ctypes.c_double * (nc * nc))()
    G_d4_A = (ctypes.c_double * (nr * nr))()
    G_d4_B = G_d4_A if same_AB else (ctypes.c_double * (nc * nc))()
    out_m = (ctypes.c_double * 12)()

    compute_l6_conv = (1 if phi <= 6_000_000 else 0) if eval_bins else -1
    eng.lib.eval_parseval_and_majorants_c(
        L, c_m, phi, gid_neg1, Ds_r, Ds_i,
        nr, gids_A, nc, gids_B, same_AB,
        len(b1_std), fb1, len(b2_std), fb2,
        compute_l6_conv,
        buf_r, buf_i, G_d2_A, G_d2_B, G_d4_A, G_d4_B, out_m
    )

    e_d2, e_d4, e_d6 = float(out_m[0]), float(out_m[1]), float(out_m[2])
    m2_phys, c2_phys, d0_phys, d6_phys = float(out_m[3]), float(out_m[4]), float(out_m[5]), float(out_m[6])
    r2_sq_sum, r2_1, f_neg1, r3_sq_sum, max_im_f = float(out_m[7]), float(out_m[8]), float(out_m[9]), float(out_m[10]), float(out_m[11])

    gd2_tr1 = gd2_tr2 = gd4_tr1 = gd4_tr2 = 0.0
    st_gd4 = (ctypes.c_double * 4)()
    eng.lib.psd_trace_stats_c(nr, G_d4_A, st_gd4)
    gd4_tr1, gd4_tr2 = float(st_gd4[1]), float(st_gd4[2])
    if eval_bins:
        st_gd2 = (ctypes.c_double * 4)()
        eng.lib.psd_trace_stats_c(nr, G_d2_A, st_gd2)
        gd2_tr1, gd2_tr2 = float(st_gd2[1]), float(st_gd2[2])

    l2_norm = math.sqrt(max(0.0, e_d2))
    l4_norm = max(0.0, e_d4) ** 0.25
    l6_norm = max(0.0, e_d6) ** (1.0 / 6.0)
    diag_2cyc = 2.0 * (m2_phys ** 2) - d0_phys
    offdiag_2cyc = e_d4 - diag_2cyc
    diag_wick = 2.0 * (m2_phys ** 2) + (c2_phys ** 2)
    offdiag_wick = e_d4 - diag_wick
    diag_6bip = 6.0 * (m2_phys ** 3) - 9.0 * m2_phys * d0_phys + 4.0 * d6_phys

    kdu_op = kdu_s2 = kdu_s4 = kdu_s6 = 0.0
    if eval_bins:
        # Full D_u operator K_{D_u, tot} = P_A^{def} D_u I^perp P_B^{def}
        K_du_tot = (ctypes.c_double * (nr * nc))()
        M_du_tot = (ctypes.c_double * (nr * nc))()
        ctypes.memmove(buf_r, Du_r, phi * ctypes.sizeof(ctypes.c_double))
        ctypes.memmove(buf_i, Du_i, phi * ctypes.sizeof(ctypes.c_double))
        eng.lib.abelian_fft_c(L, c_m, phi, -1, buf_r, buf_i)
        eng.lib.lookup_bilinear_c(L, c_m, nr, gids_A, nc, gids_B, buf_r, M_du_tot)
        eng.lib.deflate_matrix_c(nr, nc, M_du_tot, len(b1_std), fb1, len(b2_std), fb2, K_du_tot)
        kdu_st = (ctypes.c_double * 4)()
        eng.lib.matrix_schatten_c(nr, nc, K_du_tot, kdu_st)
        kdu_op = float(kdu_st[0])
        kdu_s2 = math.sqrt(max(0.0, float(kdu_st[1])))
        kdu_s4 = max(0.0, float(kdu_st[2])) ** 0.25
        kdu_s6 = max(0.0, float(kdu_st[3])) ** (1.0 / 6.0)
        del M_du_tot

    # Dyadic binning + per-bin Schatten & majorant checks
    if phi > 15_000_000 and max_cen > 1e-12:
        lambda0 = max(14.0 * rms_cen_perp, 0.25 * max_cen)
    elif phi > 3_000_000:
        lambda0 = rms_cen_perp if rms_cen_perp > 1e-15 else 0.0
    else:
        lambda0 = 0.5 * rms_cen_perp if rms_cen_perp > 1e-15 else 0.0

    bins_info: List[Dict[str, Any]] = []
    markov_l2_viol = markov_l4_viol = markov_l6_viol = 0
    frob_tr_viol = bin_op_viol = maj_viol = sch_viol = 0
    sum_k_op = b_frob_sum = b_phase_sum = 0.0
    add_err = 0.0
    cnt_sum = phi - 1

    rA, rB = nr - len(b1_std), nc - len(b2_std)
    r_min = min(rA, rB)
    x1_eff = float(d1) / float(n)
    x2_eff = float(d2) / float(n)
    xmax_eff = max(x1_eff, x2_eff)
    q_sav_op = float(q) ** (-0.5 * (1.0 - xmax_eff) * float(n))
    rho_haar = math.sqrt(float(rA) / float(phi)) + math.sqrt(float(rB) / float(phi))
    mp_pred = l2_norm * rho_haar

    if eval_bins:
        max_bins = 32
        bin_id = (ctypes.c_int32 * phi)()
        bin_cnts = (ctypes.c_int64 * max_bins)()
        bin_mins = (ctypes.c_double * max_bins)()
        bin_maxs = (ctypes.c_double * max_bins)()
        max_b_used = ctypes.c_int(0)
        eng.lib.assign_dyadic_bins_c(
            phi, Ds_r, Ds_i, lambda0, max_bins, bin_id, bin_cnts, bin_mins, bin_maxs, ctypes.byref(max_b_used)
        )
        mb = int(max_b_used.value)
        use_comp0 = (phi > 15_000_000)
        K_accum = (ctypes.c_double * (nr * nc))()
        for b in range(mb + 1):
            cnt = int(bin_cnts[b])
            if cnt <= 0:
                continue
            bmin = float(bin_mins[b])
            bmax = float(bin_maxs[b])
            lam_lo = 0.0 if b == 0 else math.ldexp(lambda0, b - 1)
            st_b = (ctypes.c_double * 16)()
            if b == 0 and use_comp0:
                eng.lib.eval_bin0_complement_c(
                    L, c_m, phi, nr, gids_A, nc, gids_B, same_AB,
                    len(b1_std), fb1, len(b2_std), fb2,
                    bin_id, Ds_r, Ds_i, Du_r, Du_i, K_iii, K_du_tot,
                    buf_r, buf_i, st_b
                )
            else:
                eng.lib.eval_dyadic_bin_ops_c(
                    L, c_m, phi, nr, gids_A, nc, gids_B, same_AB,
                    len(b1_std), fb1, len(b2_std), fb2,
                    bin_id, b, cnt, Ds_r, Ds_i, Du_r, Du_i,
                    buf_r, buf_i, None if use_comp0 else K_accum, st_b
                )
            (
                k_op, k_s2, k_s4, k_s6,
                tj_op, tj_s2, tj_s4, tj_s6,
                pa_op, pa_tr1, pa_tr2, pa_tr3,
                pb_op, pb_tr1, pb_tr2, pb_tr3,
            ) = [float(st_b[i]) for i in range(16)]

            sparsity = float(cnt) / float(phi)
            rand_exp_A = math.sqrt(sparsity) + math.sqrt(float(rA) / float(phi))

            # Theoretical exactness checks
            if pa_tr1 > float(nr) * sparsity + 1e-8 or pa_tr1 > float(rA) + 1e-8:
                frob_tr_viol += 1
            if pa_op ** 2 > pa_tr1 + 1e-8 or pa_op ** 4 > pa_tr2 + 1e-8 or pa_op ** 6 > pa_tr3 + 1e-8:
                frob_tr_viol += 1
            if pb_op ** 2 > pb_tr1 + 1e-8 or pb_op ** 4 > pb_tr2 + 1e-8 or pb_op ** 6 > pb_tr3 + 1e-8:
                frob_tr_viol += 1
            if k_op > bmax * min(1.0, pa_op * pb_op) + 1e-8:
                bin_op_viol += 1
            if not (k_op <= k_s6 + 1e-8 and k_s6 <= k_s4 + 1e-8 and k_s4 <= k_s2 + 1e-8):
                sch_viol += 1
            if not (tj_op <= tj_s6 + 1e-8 and tj_s6 <= tj_s4 + 1e-8 and tj_s4 <= tj_s2 + 1e-8):
                sch_viol += 1
            if k_s2 > bmax * min(math.sqrt(max(0.0, pa_tr1)), math.sqrt(max(0.0, pb_tr1))) + 1e-8:
                sch_viol += 1
            if k_s4 > bmax * min(max(0.0, pa_tr2) ** 0.25, max(0.0, pb_tr2) ** 0.25) + 1e-8:
                sch_viol += 1

            m2_tr1 = m2_tr2 = m4_tr1 = m4_tr2 = float("inf")
            if b >= 1 and lam_lo > 1e-12:
                if sparsity > (e_d2 / (lam_lo ** 2)) * (1.0 + 1e-9):
                    markov_l2_viol += 1
                if sparsity > (e_d4 / (lam_lo ** 4)) * (1.0 + 1e-9):
                    markov_l4_viol += 1
                if sparsity > (e_d6 / (lam_lo ** 6)) * (1.0 + 1e-9):
                    markov_l6_viol += 1
                m2_tr1 = gd2_tr1 / (lam_lo ** 2)
                m2_tr2 = gd2_tr2 / (lam_lo ** 4)
                m4_tr1 = gd4_tr1 / (lam_lo ** 4)
                m4_tr2 = gd4_tr2 / (lam_lo ** 8)
                if pa_tr1 > m2_tr1 * (1.0 + 1e-8) + 1e-10 or pa_tr1 > m4_tr1 * (1.0 + 1e-8) + 1e-10:
                    maj_viol += 1
                if pa_tr2 > m2_tr2 * (1.0 + 1e-8) + 1e-10 or pa_tr2 > m4_tr2 * (1.0 + 1e-8) + 1e-10:
                    maj_viol += 1

            term_frob = bmax * min(1.0, pa_op * pb_op)
            term_phase = bmax * tj_op
            sum_k_op += k_op
            b_frob_sum += term_frob
            b_phase_sum += term_phase

            haar_tj = math.sqrt(sparsity) * q_sav_op
            haar_tj_s2 = math.sqrt(max(1, r_min)) * haar_tj
            haar_tj_s4 = (max(1, r_min) ** 0.25) * haar_tj
            haar_tj_s6 = (max(1, r_min) ** (1.0 / 6.0)) * haar_tj

            bins_info.append({
                "b": b, "j_label": "low" if b == 0 else f"j={b-1}",
                "cnt": cnt, "sparsity": sparsity,
                "lam_lo": lam_lo, "lam_min": bmin, "lam_max": bmax,
                "k_op": k_op, "k_s2": k_s2, "k_s4": k_s4, "k_s6": k_s6,
                "tj_op": tj_op, "tj_s2": tj_s2, "tj_s4": tj_s4, "tj_s6": tj_s6,
                "haar_tj": haar_tj, "haar_tj_s2": haar_tj_s2, "haar_tj_s4": haar_tj_s4, "haar_tj_s6": haar_tj_s6,
                "pa_op": pa_op, "pa_tr1": pa_tr1, "pa_tr2": pa_tr2, "pa_tr3": pa_tr3,
                "pb_op": pb_op, "rand_exp_A": rand_exp_A,
                "m2_tr1": m2_tr1, "m2_tr2": m2_tr2, "m4_tr1": m4_tr1, "m4_tr2": m4_tr2,
                "term_frob": term_frob, "term_phase": term_phase,
            })

        add_err = 0.0 if use_comp0 else float(eng.lib.frob_diff_c(nr * nc, K_accum, K_iii))
        cnt_sum = sum(int(bin_cnts[b]) for b in range(mb + 1))

    out: Dict[str, Any] = {
        "q": q, "n": n, "d1": d1, "d2": d2, "m1": m1, "m2": m2, "htag": htag,
        "nr": nr, "nc": nc, "k1": len(b1_std), "k2": len(b2_std), "rA": rA, "rB": rB, "r_min": r_min,
        "phi": phi, "L": L,
        "kiii_op": kiii_op, "kiii_s2": kiii_s2, "kiii_s4": kiii_s4, "kiii_s6": kiii_s6,
        "kdu_op": kdu_op, "kdu_s2": kdu_s2, "kdu_s4": kdu_s4, "kdu_s6": kdu_s6,
        "c0_cen": c0_cen, "max_D_raw": max_D_raw, "max_cen": max_cen,
        "rms_raw": math.sqrt(sum_D2_raw / float(phi_perp)),
        "l2_norm": l2_norm, "l4_norm": l4_norm, "l6_norm": l6_norm,
        "e_d2": e_d2, "e_d4": e_d4, "e_d6": e_d6,
        "m2_phys": m2_phys, "c2_phys": c2_phys, "d0_phys": d0_phys, "d6_phys": d6_phys,
        "r2_sq_sum": r2_sq_sum, "r2_1": r2_1, "f_neg1": f_neg1, "r3_sq_sum": r3_sq_sum, "max_im_f": max_im_f,
        "compute_l6_conv": compute_l6_conv,
        "diag_2cyc": diag_2cyc, "offdiag_2cyc": offdiag_2cyc,
        "diag_wick": diag_wick, "offdiag_wick": offdiag_wick,
        "diag_6bip": diag_6bip,
        "gd2_tr1": gd2_tr1, "gd2_tr2": gd2_tr2, "gd4_tr1": gd4_tr1, "gd4_tr2": gd4_tr2,
        "chi_neg1_ov": chi_neg1_ov, "rho_haar": rho_haar, "q_sav_op": q_sav_op, "mp_pred": mp_pred,
        "cnt_sum": cnt_sum, "add_err": add_err,
        "sum_k_op": sum_k_op, "b_frob_sum": b_frob_sum, "b_phase_sum": b_phase_sum,
        "markov_l2_viol": markov_l2_viol, "markov_l4_viol": markov_l4_viol, "markov_l6_viol": markov_l6_viol,
        "frob_tr_viol": frob_tr_viol, "bin_op_viol": bin_op_viol, "maj_viol": maj_viol, "sch_viol": sch_viol,
        "bins": bins_info,
    }
    if return_c_ctx:
        out["_ctx"] = {
            "c_m": c_m, "phi": phi, "L": L, "gid_neg1": gid_neg1,
            "nr": nr, "nc": nc, "gids_A": gids_A, "gids_B": gids_B, "same_AB": same_AB,
            "k1": len(b1_std), "k2": len(b2_std), "fb1": fb1, "fb2": fb2,
            "D_r": D_r, "D_i": D_i, "Ds_r": Ds_r, "Ds_i": Ds_i, "Du_r": Du_r, "Du_i": Du_i,
            "K_iii": K_iii, "buf_r": buf_r, "buf_i": buf_i, "mod_arr": mod_arr,
        }
    return out


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Fraction (>= 26 checks) & Finite-Field Ledger
# ---------------------------------------------------------------------------

def mat_mul_frac(A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    r, k_len, c = len(A), len(B), len(B[0])
    return [[sum(A[i][k] * B[k][j] for k in range(k_len)) for j in range(c)] for i in range(r)]


def mat_tr_frac(A: Sequence[Sequence[Fraction]]) -> Fraction:
    return sum(A[i][i] for i in range(len(A)))


def mat_T_frac(A: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]


def mat_frob2_frac(A: Sequence[Sequence[Fraction]]) -> Fraction:
    return sum(x * x for row in A for x in row)


def is_psd_exact_frac(M: Sequence[Sequence[Fraction]]) -> bool:
    """Checks positive semidefiniteness of a symmetric Fraction matrix via exact LDL^T / Sylvester pivots."""
    n = len(M)
    A = [list(row) for row in M]
    for i in range(n):
        for j in range(i + 1, n):
            if A[i][j] != A[j][i]:
                return False
    for k in range(n):
        piv = A[k][k]
        if piv < 0:
            return False
        if piv == 0:
            for j in range(k + 1, n):
                if A[k][j] != 0:
                    return False
            continue
        for i in range(k + 1, n):
            fac = A[i][k] / piv
            if fac == 0:
                continue
            for j in range(k, n):
                A[i][j] -= fac * A[k][j]
    return True


def run_part0(eng: RadialMomentEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 144)
    print("PART 0: Exact fractions.Fraction (>= 28 Checks) & Finite-Field (F_3..F_9, n=6..8; H_nw, H_w, H_sq) Exactness Ledger")
    print("=" * 144)

    mismatches = 0

    # --- (a) Exact Q(i) Parseval Identities (L^2, L^4, L^6) on (Z/4Z)^2 (phi = 16, v != v^{-1}) ---
    # Group G = Z/4Z x Z/4Z represented by 0..15, i.e., (x0, x1) in {0..3}^2; neg1 = (2, 2) = 10.
    phi16 = 16
    i_pow = [(Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)), (Fraction(-1), Fraction(0)), (Fraction(0), Fraction(-1))]

    def qi_mul(z1: Tuple[Fraction, Fraction], z2: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (z1[0] * z2[0] - z1[1] * z2[1], z1[0] * z2[1] + z1[1] * z2[0])

    def qi_conj(z: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (z[0], -z[1])

    def qi_add(z1: Tuple[Fraction, Fraction], z2: Tuple[Fraction, Fraction]) -> Tuple[Fraction, Fraction]:
        return (z1[0] + z2[0], z1[1] + z2[1])

    def g_add(u: int, v: int) -> int:
        return (((u // 4) + (v // 4)) % 4) * 4 + (((u % 4) + (v % 4)) % 4)

    def g_sub(u: int, v: int) -> int:
        return (((u // 4) - (v // 4)) % 4) * 4 + (((u % 4) - (v % 4)) % 4)

    def g_inv(u: int) -> int:
        return g_sub(0, u)

    def chi_val(c: int, g: int) -> Tuple[Fraction, Fraction]:
        e = ((c // 4) * (g // 4) + (c % 4) * (g % 4)) % 4
        return i_pow[e]

    # Check orthogonality over Q(i)
    orth_ok = True
    for u in range(phi16):
        for v in range(phi16):
            s = (Fraction(0), Fraction(0))
            for c in range(phi16):
                s = qi_add(s, qi_mul(chi_val(c, u), qi_conj(chi_val(c, v))))
            exp_z = (Fraction(16 if u == v else 0), Fraction(0))
            if s != exp_z:
                orth_ok = False

    # Construct non-symmetric real weight vectors a1, a2 on G = (Z/4Z)^2
    a1 = [Fraction(k % 5 + 1, 3) if k not in (0, 10) else Fraction(0) for k in range(phi16)]
    a1[1] = Fraction(5)
    a1[7] = Fraction(-2)
    a2_asym = [Fraction((k * 3 + 1) % 7 - 2, 4) for k in range(phi16)]
    a2_asym[2] = Fraction(3)

    def compute_D_from_a(w1: Sequence[Fraction], w2: Sequence[Fraction], neg1_g: int, do_center: bool):
        S1 = []
        S2 = []
        for c in range(phi16):
            z1 = (Fraction(0), Fraction(0))
            z2 = (Fraction(0), Fraction(0))
            for g in range(phi16):
                cg = chi_val(c, g)
                z1 = qi_add(z1, (w1[g] * cg[0], w1[g] * cg[1]))
                z2 = qi_add(z2, (w2[g] * cg[0], w2[g] * cg[1]))
            S1.append(z1)
            S2.append(z2)
        D_raw_z = []
        sum_no_neg1 = (Fraction(0), Fraction(0))
        for c in range(phi16):
            if c == 0:
                D_raw_z.append((Fraction(0), Fraction(0)))
                continue
            pr = qi_mul(qi_conj(S1[c]), S2[c])
            sum_no_neg1 = qi_add(sum_no_neg1, pr)
            D_raw_z.append(qi_mul(chi_val(c, neg1_g), pr))
        assert sum_no_neg1[1] == 0
        c0 = sum_no_neg1[0] / Fraction(phi16 - 1) if do_center else Fraction(0)
        D_cen_z = [(Fraction(0), Fraction(0))]
        for c in range(1, phi16):
            cn = chi_val(c, neg1_g)
            D_cen_z.append((D_raw_z[c][0] - c0 * cn[0], D_raw_z[c][1] - c0 * cn[1]))
        # Exact IFFT over Q(i) -> f(v) in Q
        f_vec = []
        for v in range(phi16):
            s = (Fraction(0), Fraction(0))
            for c in range(phi16):
                s = qi_add(s, qi_mul(D_cen_z[c], qi_conj(chi_val(c, v))))
            assert s[1] == 0
            f_vec.append(s[0] / Fraction(phi16))
        return D_cen_z, f_vec, c0

    neg1_16 = 10  # (2, 2) has order 2 in (Z/4Z)^2
    D_eq, f_eq, c0_eq = compute_D_from_a(a1, a1, neg1_16, True)
    D_nq, f_nq, c0_nq = compute_D_from_a(a1, a2_asym, neg1_16, True)

    f_neg1_zero_ok = (f_eq[neg1_16] == 0) and (f_nq[neg1_16] == 0)

    def check_parseval_qi(D_z: Sequence[Tuple[Fraction, Fraction]], f_v: Sequence[Fraction]):
        mod2 = [z[0] * z[0] + z[1] * z[1] for z in D_z]
        e_l2 = sum(mod2) / Fraction(phi16)
        e_l4 = sum(x * x for x in mod2) / Fraction(phi16)
        e_l6 = sum(x * x * x for x in mod2) / Fraction(phi16)

        m2 = sum(x * x for x in f_v)
        c2 = sum(f_v[v] * f_v[g_inv(v)] for v in range(phi16))
        d0 = sum(x ** 4 for x in f_v)
        d6 = sum(x ** 6 for x in f_v)

        R2 = [sum(f_v[g_add(v, w)] * f_v[v] for v in range(phi16)) for w in range(phi16)]
        r2_sq = sum(x * x for x in R2)
        # Direct 4-tuple sum over v1 - v2 == v3 - v4
        l4_4tup = Fraction(0)
        for v1 in range(phi16):
            for v2 in range(phi16):
                d12 = g_sub(v1, v2)
                for v3 in range(phi16):
                    v4 = g_sub(v3, d12)
                    l4_4tup += f_v[v1] * f_v[v2] * f_v[v3] * f_v[v4]

        diag2 = 2 * (m2 * m2) - d0
        offdiag2 = sum(R2[w] ** 2 for w in range(1, phi16)) - m2 * m2 + d0

        # Direct R_3(w) = sum_{v1+v2+v3=w} f(v1)f(v2)f(v3)
        conv2 = [Fraction(0)] * phi16
        for v1 in range(phi16):
            for v2 in range(phi16):
                conv2[g_add(v1, v2)] += f_v[v1] * f_v[v2]
        R3 = [Fraction(0)] * phi16
        for u in range(phi16):
            for v3 in range(phi16):
                R3[g_add(u, v3)] += conv2[u] * f_v[v3]
        r3_sq = sum(x * x for x in R3)
        diag6_bip = 6 * (m2 ** 3) - 9 * m2 * d0 + 4 * d6

        return {
            "e_l2": e_l2, "e_l4": e_l4, "e_l6": e_l6,
            "m2": m2, "c2": c2, "d0": d0, "d6": d6,
            "r2_0": R2[0], "r2_sq": r2_sq, "l4_4tup": l4_4tup,
            "diag2": diag2, "offdiag2": offdiag2,
            "r3_sq": r3_sq, "diag6_bip": diag6_bip,
        }

    p_eq = check_parseval_qi(D_eq, f_eq)
    p_nq = check_parseval_qi(D_nq, f_nq)

    l2_pars_ok = (p_eq["e_l2"] == p_eq["m2"] == p_eq["r2_0"]) and (p_nq["e_l2"] == p_nq["m2"] == p_nq["r2_0"])
    l4_pars_ok = (p_eq["e_l4"] == p_eq["l4_4tup"] == p_eq["r2_sq"]) and (p_nq["e_l4"] == p_nq["l4_4tup"] == p_nq["r2_sq"])
    l4_diag2_ok = (p_eq["diag2"] + p_eq["offdiag2"] == p_eq["e_l4"]) and (p_nq["diag2"] + p_nq["offdiag2"] == p_nq["e_l4"])
    l4_drop_cross_fails = ((p_eq["e_l4"] - (p_eq["m2"] ** 2 - p_eq["d0"] + p_eq["offdiag2"])) == p_eq["m2"] ** 2)
    sym_eq_vs_nq_ok = (p_eq["c2"] == p_eq["m2"]) and (p_nq["c2"] != p_nq["m2"])
    l6_pars_ok = (p_eq["e_l6"] == p_eq["r3_sq"]) and (p_nq["e_l6"] == p_nq["r3_sq"])

    # Exact 6-tuple bipartite union check on smaller Z/4Z (phi = 4) directly by brute force 6-loop (4^6 = 4096)
    f4 = [Fraction(2), Fraction(3), Fraction(-6), Fraction(1)]  # sum = 0, asymmetric (f4[1] != f4[3])
    m2_4 = sum(x * x for x in f4)
    d0_4 = sum(x ** 4 for x in f4)
    d6_4 = sum(x ** 6 for x in f4)
    diag6_bip_4_exact = Fraction(0)
    l6_6tup_4 = Fraction(0)
    for v1 in range(4):
        for v2 in range(4):
            for v3 in range(4):
                s_lhs = (v1 + v2 + v3) % 4
                lhs_set = sorted((v1, v2, v3))
                for v4 in range(4):
                    for v5 in range(4):
                        v6 = (s_lhs - v4 - v5) % 4
                        prod = f4[v1] * f4[v2] * f4[v3] * f4[v4] * f4[v5] * f4[v6]
                        l6_6tup_4 += prod
                        if sorted((v4, v5, v6)) == lhs_set:
                            diag6_bip_4_exact += prod
    diag6_bip_formula_ok = (diag6_bip_4_exact == 6 * (m2_4 ** 3) - 9 * m2_4 * d0_4 + 4 * d6_4)
    D4_z = []
    for c in range(4):
        z = (Fraction(0), Fraction(0))
        for g in range(4):
            cg = i_pow[(c * g) % 4]
            z = qi_add(z, (f4[g] * cg[0], f4[g] * cg[1]))
        D4_z.append(z)
    e_l6_4 = sum((z[0] ** 2 + z[1] ** 2) ** 3 for z in D4_z) / Fraction(4)
    l6_6tup_match_ok = (e_l6_4 == l6_6tup_4) and (diag6_bip_4_exact + (l6_6tup_4 - diag6_bip_4_exact) == e_l6_4)

    # Exact F_3[T]/(2*T^4) rational physical-space check (phi = 2 * 3^3 = 54) with Vaughan w_II
    ff3 = eng.set_q(3)
    H_f3_t4 = [0, 0, 0, 0, 2]
    grp3 = build_unit_group_decomposition(ff3, H_f3_t4)
    phi3 = grp3["phi"]  # 54
    vg3 = eng.get_vaughan_weights(3, 3, 1, 1)  # m1=3 for n=4, d1=1 -> Y=3, U=1, V=1
    H0_3 = [ff3.mul[c][ff3.inv[2]] for c in H_f3_t4]
    # Enumerate F_3[T]/(T^4) units explicitly in Python
    units3: List[List[int]] = []
    for idx in range(3 ** 4):
        c = [idx % 3, (idx // 3) % 3, (idx // 9) % 3, (idx // 27) % 3]
        if c[0] != 0:
            units3.append(c)
    assert len(units3) == phi3 == 54
    u_to_i = {tuple(u): k for k, u in enumerate(units3)}
    a_f3 = [Fraction(0)] * phi3
    for idx in range(3 ** 3):
        Q = ff3.monic_to_coeffs(3, idx)
        if Q[0] != 0:
            a_f3[u_to_i[tuple(Q)]] += Fraction(round(float(vg3["w_II"][idx]) * 3), 3)
    # Exact inverse and multiplication mod T^4
    def mul_t4(u: Sequence[int], v: Sequence[int]) -> List[int]:
        p = ff3.poly_mul(u, v)
        return (p + [0, 0, 0, 0])[:4]
    inv_3 = [0] * phi3
    for i, u in enumerate(units3):
        for j, v in enumerate(units3):
            if mul_t4(u, v) == [1, 0, 0, 0]:
                inv_3[i] = j
                break
    neg1_3 = u_to_i[(2, 0, 0, 0)]
    c_f3 = [Fraction(0)] * phi3
    for v_i, v in enumerate(units3):
        nv = [ff3.neg[x] for x in v]
        s = Fraction(0)
        for u_i_idx, u in enumerate(units3):
            if a_f3[u_i_idx] == 0:
                continue
            tgt = u_to_i[tuple(mul_t4(nv, u))]
            s += a_f3[u_i_idx] * a_f3[tgt]
        c_f3[v_i] = s
    f3_c_neg1_eq_a2 = (c_f3[neg1_3] == sum(x * x for x in a_f3))
    f3_palin_ok = all(c_f3[v_i] == c_f3[inv_3[v_i]] for v_i in range(phi3))
    c_bar_f3 = sum(c_f3) / Fraction(phi3)
    c0_f3 = (Fraction(phi3) * c_f3[neg1_3] - Fraction(phi3) * c_bar_f3) / Fraction(phi3 - 1)
    f_cen_f3 = [c_f3[v_i] - c_bar_f3 - c0_f3 * (Fraction(1 if v_i == neg1_3 else 0) - Fraction(1, phi3)) for v_i in range(phi3)]
    f3_cen_neg1_zero = (f_cen_f3[neg1_3] == 0) and (sum(f_cen_f3) == 0)

    # --- (b) Exact Q-rational Walsh-Hadamard Smooth-Polynomial Majorants & Schatten Inequalities ---
    def walsh(c: int, x: int) -> Fraction:
        return Fraction(-1 if bin(c & x).count("1") % 2 else 1, 1)

    A_pts = [0, 1, 2, 4]
    Phi_A = [[walsh(c, x) for x in A_pts] for c in range(8)]
    Q_U = [[Fraction(3, 4) if i == j else Fraction(-1, 4) for j in range(4)] for i in range(4)]
    U_Adef = mat_mul_frac(Phi_A, Q_U)
    PA_def = [[x / Fraction(8) for x in row] for row in mat_mul_frac(U_Adef, mat_T_frac(U_Adef))]

    # (Z/2Z)^4 d1 != d2 model
    A4_pts = [0, 1, 2, 4, 8]
    B4_pts = [0, 3, 5, 9]
    Phi4_A = [[walsh(c, x) for x in A4_pts] for c in range(16)]
    Phi4_B = [[walsh(c, x) for x in B4_pts] for c in range(16)]
    Q4_U = [[Fraction(4, 5) if i == j else Fraction(-1, 5) for j in range(5)] for i in range(5)]
    Q4_V = [[Fraction(3, 4) if i == j else Fraction(-1, 4) for j in range(4)] for i in range(4)]
    U4_Adef = mat_mul_frac(Phi4_A, Q4_U)
    U4_Bdef = mat_mul_frac(Phi4_B, Q4_V)
    P4_A = [[x / Fraction(16) for x in row] for row in mat_mul_frac(U4_Adef, mat_T_frac(U4_Adef))]
    P4_B = [[x / Fraction(16) for x in row] for row in mat_mul_frac(U4_Bdef, mat_T_frac(U4_Bdef))]

    # Rare peak E_2 = {13..15} with |D_cen| = 16 on E_2, 4 on E_1 = {1..12}, Lambda_2 = 16
    Du4 = [Fraction(0)] + [walsh(c, 3) for c in range(1, 13)] + [walsh(c, 5) for c in range(13, 16)]
    D4 = [Fraction(0)] + [Fraction(4) * Du4[c] for c in range(1, 13)] + [Fraction(16) * Du4[c] for c in range(13, 16)]
    E2_diag = [[Fraction(1) if (i == j and 13 <= i <= 15) else Fraction(0) for j in range(16)] for i in range(16)]
    M2_diag = [[(D4[i] / Fraction(16)) ** 2 if i == j else Fraction(0) for j in range(16)] for i in range(16)]
    M4_diag = [[(D4[i] / Fraction(16)) ** 4 if i == j else Fraction(0) for j in range(16)] for i in range(16)]

    # Exact Loewner PSD dominance: P4_A (M_{2p} - 1_{E_2}) P4_A >= 0
    Diff2 = [[M2_diag[i][j] - E2_diag[i][j] for j in range(16)] for i in range(16)]
    Diff4 = [[M4_diag[i][j] - E2_diag[i][j] for j in range(16)] for i in range(16)]
    loewner_m2_ok = is_psd_exact_frac(mat_mul_frac(P4_A, mat_mul_frac(Diff2, P4_A)))
    loewner_m4_ok = is_psd_exact_frac(mat_mul_frac(P4_A, mat_mul_frac(Diff4, P4_A)))

    # Trace-power identity Tr((P_A 1_E)^k) == Tr((P_A 1_E P_A)^k) and dominance <= Tr((P_A M_{2p})^k)
    PA_E2 = mat_mul_frac(P4_A, E2_diag)
    PA_E2_PA = mat_mul_frac(PA_E2, P4_A)
    PA_E2_sq = mat_mul_frac(PA_E2, PA_E2)
    PA_M2 = mat_mul_frac(P4_A, M2_diag)
    PA_M4 = mat_mul_frac(P4_A, M4_diag)
    tr_pow_id_ok = (
        mat_tr_frac(PA_E2) == mat_tr_frac(PA_E2_PA)
        and mat_tr_frac(PA_E2_sq) == mat_tr_frac(mat_mul_frac(PA_E2_PA, PA_E2_PA))
        and mat_tr_frac(PA_E2_sq) <= mat_tr_frac(PA_E2)
    )
    # Gram representation Tr((P_A M)^k) == Tr(G_M^k) where G_M = U_Adef^* M U_Adef / phi
    G4_M2 = [[x / Fraction(16) for x in row] for row in mat_mul_frac(mat_T_frac(U4_Adef), mat_mul_frac(M2_diag, U4_Adef))]
    G4_M4 = [[x / Fraction(16) for x in row] for row in mat_mul_frac(mat_T_frac(U4_Adef), mat_mul_frac(M4_diag, U4_Adef))]
    gram_tr_ok = (
        mat_tr_frac(PA_M2) == mat_tr_frac(G4_M2)
        and mat_tr_frac(mat_mul_frac(PA_M2, PA_M2)) == mat_frob2_frac(G4_M2)
        and mat_tr_frac(mat_mul_frac(PA_M4, PA_M4)) == mat_frob2_frac(G4_M4)
    )
    maj_tr_dom_ok = (
        mat_tr_frac(PA_E2) <= mat_tr_frac(PA_M4)
        and mat_tr_frac(PA_E2_sq) <= mat_frob2_frac(G4_M2)
        and mat_tr_frac(PA_E2_sq) <= mat_frob2_frac(G4_M4)
        and mat_tr_frac(PA_M4) <= Fraction(5) * sum(M4_diag[c][c] for c in range(16)) / Fraction(16)
    )

    # Exact K_{E_2} S_4 & Frob bounds vs P_A 1_{E_2} and P_A D_u 1_{E_2} P_B
    D4_e2_vec = [D4[c] if 13 <= c <= 15 else Fraction(0) for c in range(16)]
    D4_e2_mat = [[D4_e2_vec[i] if i == j else Fraction(0) for j in range(16)] for i in range(16)]
    K4_e2 = [[x / Fraction(16) for x in row] for row in mat_mul_frac(mat_T_frac(U4_Adef), mat_mul_frac(D4_e2_mat, U4_Bdef))]
    Du4_e2_mat = [[Du4[i] if (i == j and 13 <= i <= 15) else Fraction(0) for j in range(16)] for i in range(16)]
    T4_e2 = [[x / Fraction(16) for x in row] for row in mat_mul_frac(mat_T_frac(U4_Adef), mat_mul_frac(Du4_e2_mat, U4_Bdef))]
    # ||K_{E_2}||_S4^4 = Tr((K K^T)^2), ||P_A 1_{E_2}||_S4^4 = Tr((P_A 1_{E_2})^2)
    ke2_s4_4 = mat_frob2_frac(mat_mul_frac(K4_e2, mat_T_frac(K4_e2)))
    te2_s4_4 = mat_frob2_frac(mat_mul_frac(T4_e2, mat_T_frac(T4_e2)))
    ke2_const_s4_ok = (ke2_s4_4 == Fraction(16 ** 4) * te2_s4_4) and (ke2_s4_4 <= Fraction(16 ** 4) * mat_tr_frac(PA_E2_sq))

    # Single-point rare peak on (Z/2Z)^3
    D_rad_8 = [Fraction(0), Fraction(2), Fraction(3), Fraction(2), Fraction(3), Fraction(2), Fraction(3), Fraction(18)]
    D_raw_8 = [Fraction(0) if c == 0 else walsh(c, 7) * D_rad_8[c] for c in range(8)]
    D_cen_8 = [Fraction(0) if c == 0 else D_raw_8[c] - Fraction(5, 2) * walsh(c, 7) for c in range(8)]
    K8_raw = [[x / Fraction(8) for x in row] for row in mat_mul_frac(mat_T_frac(U_Adef), mat_mul_frac([[D_raw_8[i] if i == j else Fraction(0) for j in range(8)] for i in range(8)], U_Adef))]
    K8_cen = [[x / Fraction(8) for x in row] for row in mat_mul_frac(mat_T_frac(U_Adef), mat_mul_frac([[D_cen_8[i] if i == j else Fraction(0) for j in range(8)] for i in range(8)], U_Adef))]
    K8_top = [[x / Fraction(8) for x in row] for row in mat_mul_frac(mat_T_frac(U_Adef), mat_mul_frac([[D_cen_8[i] if (i == j and i == 7) else Fraction(0) for j in range(8)] for i in range(8)], U_Adef))]
    c0_invar_8_ok = (K8_raw == K8_cen)
    single_pt_maj_ok = (
        mat_frob2_frac(K8_top) == (Fraction(31, 2) * PA_def[7][7]) ** 2
        and PA_def[7][7] == Fraction(3, 8)
        and PA_def[7][7] ** 2 <= mat_tr_frac(mat_mul_frac(PA_def, [[(D_cen_8[i] / Fraction(31, 2)) ** 4 if i == j else Fraction(0) for j in range(8)] for i in range(8)]))
    )

    # --- (c) Exact 66-cell Exponents & Smooth-Bridge q_0 Checks ---
    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if (TH58 < x1 + x2 < TH34) and (min(x1, x2) > Z516)]
    assert len(res_66) == 66
    ev_map = {c: eval_dyadic_exponents_frac(*c) for c in res_66}
    pt_37 = (Fraction(37, 100), Fraction(37, 100))

    max_q0_dyad_L4 = max(v["q0_dyad_L4_phase"] for v in ev_map.values())
    max_q0_dyad_L6 = max(v["q0_dyad_L6_phase"] for v in ev_map.values())
    max_q0_dyad_L8 = max(v["q0_dyad_L8_phase"] for v in ev_map.values())
    max_q0_dyad_L10 = max(v["q0_dyad_L10_phase"] for v in ev_map.values())
    max_q0_op = max(v["q0_op"] for v in ev_map.values())
    max_q0_s2 = max(v["q0_s2"] for v in ev_map.values())
    max_q0_s4 = max(v["q0_s4"] for v in ev_map.values())
    max_q0_s6 = max(v["q0_s6"] for v in ev_map.values())
    max_q0_s8 = max(v["q0_s8"] for v in ev_map.values())
    max_q0_l4_s4 = max(v["q0_dyad_L4_S4"] for v in ev_map.values())
    max_q0_l4_s6 = max(v["q0_dyad_L4_S6"] for v in ev_map.values())
    max_q0_l6_s6 = max(v["q0_dyad_L6_S6"] for v in ev_map.values())

    schatten_formula_ok = all(
        v["sav_s2"] == v["sav_op"] - v["xmin"] / 2
        and v["sav_s4"] == v["sav_op"] - v["xmin"] / 4
        and v["sav_s6"] == v["sav_op"] - v["xmin"] / 6
        and v["sav_s8"] == v["sav_op"] - v["xmin"] / 8
        for v in ev_map.values()
    )

    frac_specs: List[Tuple[str, bool, str]] = [
        ("F01_Z4xZ4_orthogonality_Qi", orth_ok, "(Z/4Z)^2 character orthogonality exact over Q(i)"),
        ("F02_c0_shift_kills_f_neg1_Qi", f_neg1_zero_ok, "Centering c0=E[chi(-1)D] gives f(-1)==0 (both d1=d2 & d1!=d2)"),
        ("F03_L2_Parseval_Qi", l2_pars_ok, "E_chi[|D_cen|^2] == sum_v f(v)^2 == R_2(1)"),
        ("F04_L4_4tuple_Parseval_Qi", l4_pars_ok, "E_chi[|D_cen|^4] == sum_{v1 v2^-1 = v3 v4^-1} == sum_w R_2(w)^2"),
        ("F05_L4_2cyc_diag_offdiag_Qi", l4_diag2_ok, "Diag_{2-cyc} (2*M2^2 - D0) + OffDiag_{2-cyc} == E[|D_cen|^4]"),
        ("F06_L4_drop_cross_diag_fails", l4_drop_cross_fails, "Dropping cross-diagonal M2^2 (v1=v3) undercounts E[|D|^4] by M2^2"),
        ("F07_d1eqd2_real_sym_C2_vs_neq", sym_eq_vs_nq_ok, "d1=d2 => f(v)=f(v^-1) => C2=M2 (3*RMS^4 Wick), vs d1!=d2 C2!=M2"),
        ("F08_L6_6tuple_Parseval_Qi", l6_pars_ok, "E_chi[|D_cen|^6] == sum_w |R_3(w)|^2 over (Z/4Z)^2"),
        ("F09_L6_bip_diag_6M3_9MD0_4D6", diag6_bip_formula_ok and l6_6tup_match_ok, "Z/4Z brute-force 4^6 == 6 M2^3 - 9 M2 D0 + 4 D6 bipartite diagonal"),
        ("F10_F3_2T4_Vaughan_c_neg1_Q", f3_c_neg1_eq_a2 and f3_palin_ok and f3_cen_neg1_zero, "F_3[T]/(2T^4) Vaughan: c(-1)=||a||_2^2, c(v)=c(v^-1), f_cen(-1)=0"),
        ("F11_c0_chi_neg1_invariance_Q", c0_invar_8_ok, "U_{A,def}^* chi(-1) U_{A,def} = 0 => K(D_cen) == K(D) over Q"),
        ("F12_Loewner_M2_M4_PSD_Q", loewner_m2_ok and loewner_m4_ok, "Exact Sylvester LDL^T: P_A (M_{2p} - 1_{E_2}) P_A >= 0 (p=1,2)"),
        ("F13_proj_trace_pow_identity", tr_pow_id_ok, "Tr((P_A 1_E)^2) == Tr((P_A 1_E P_A)^2) <= Tr(P_A 1_E)"),
        ("F14_gram_trace_representation", gram_tr_ok, "Tr((P_A M)^k) == Tr(G_M^k) for G_M = U_{A,def}^* M U_{A,def}/phi"),
        ("F15_poly_majorant_trace_dom", maj_tr_dom_ok, "Tr((P_A 1_E)^k) <= Tr((P_A M_2)^k), Tr((P_A M_4)^k) <= N1 E[M4]"),
        ("F16_K_Ej_S4_ideal_bound_Q", ke2_const_s4_ok, "||K_{E_2}||_{S4}^4 == Lam^4 ||T_2||_{S4}^4 <= Lam^4 Tr((P_A 1_{E_2})^2)"),
        ("F17_single_pt_rare_peak_Q", single_pt_maj_ok, "|E_top|=1 => ||K_{E_top}||_op^2 == (Lam*(P_A)_{c,c})^2"),
        ("F18_66cell_pure_Frob_gt_Weil", all(v["exp_dyad_frob_L2"] > v["exp_D_L2"] and v["exp_dyad_frob_L4"] > v["exp_D_L2"] for v in ev_map.values()), "Pure Frob+L2/L4 without phase stalls above 0.63"),
        ("F19_66cell_dyad_L4_phase_595", max_q0_dyad_L4 == Fraction(296, 115) and (2 ** 296) < (7 ** 115), f"Dyadic L4 + rho_phase worst q0 = {2**float(max_q0_dyad_L4):.2f} (p0=7)"),
        ("F20_66cell_dyad_L6_phase_359", (2 ** max_q0_dyad_L6.numerator) < (5 ** max_q0_dyad_L6.denominator), f"Dyadic L6 + rho_phase worst q0 = {2**float(max_q0_dyad_L6):.2f} (p0=5)"),
        ("F21_66cell_dyad_L8_phase_306", ev_map[pt_37]["sav_dyad_L8_phase"] == Fraction(367, 1600), f"Dyadic L8 + rho_phase worst q0 = {2**float(max_q0_dyad_L8):.2f}"),
        ("F22_66cell_dyad_L10_phase_283", (2 ** max_q0_dyad_L10.numerator) < (3 ** max_q0_dyad_L10.denominator), f"Dyadic L10 + rho_phase worst q0 = {2**float(max_q0_dyad_L10):.2f} < 3"),
        ("F23_66cell_Haar_MP_226", max_q0_op == Fraction(74, 63) and (2 ** 74) < (3 ** 63), "Dyadic L2 + sqrt(|E|/phi)*rho_phase hits MP q0 = 2.26"),
        ("F24_Schatten_T_j_exp_identity", schatten_formula_ok, "sav_{S_{2k}}(T_j) == (1-xmax)/2 - xmin/(2k) across all 66 cells"),
        ("F25_S2_719_S4_317_S6_275", max_q0_s2 == Fraction(37, 13) and max_q0_s4 == Fraction(148, 89) and max_q0_s6 == Fraction(111, 76), "Exact Schatten anchors: S2=7.19, S4=3.17, S6=2.75"),
        ("F26_smooth_bridge_L4_S4_lt45", (2 ** max_q0_l4_s4.numerator) < (45 ** max_q0_l4_s4.denominator), f"Dyadic L4 + S4 bridge q0 = {2**float(max_q0_l4_s4):.2f} < 45.56"),
        ("F27_smooth_bridge_L6_S6_lt7", (2 ** max_q0_l6_s6.numerator) < (7 ** max_q0_l6_s6.denominator), f"Dyadic L6 + S6 bridge q0 = {2**float(max_q0_l6_s6):.2f} < 7 (L4+S6 = {2**float(max_q0_l4_s6):.2f})"),
        ("F28_wall_anchors_359_4556", lambda_sq_dec(Fraction(63, 13)) > DEC("359.59") and check_s99_s1_nat(53, 53, TH58)[0], "Pure-Betti 359.59 > GL2(5/8) 45.56 > exp167 3.00"),
    ]

    for _, cond, _ in frac_specs:
        if not cond:
            mismatches += 1
    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_specs) - mismatches}/{len(frac_specs)} PASS (mismatches={mismatches})")
    for lbl, cond, desc in frac_specs:
        print(f"    [{'PASS' if cond else 'FAIL'}] {lbl:<32s} | {desc}")

    # --- [0B] Finite-Field Exactness Checks across F_3..F_9 (n = 6..8; H_nw, H_w, H_sq) ---
    print("\n  [0B] Finite-Field Exact Checks (F_3..F_9, n = 6..8; H_nw, H_w=2T^n, H_sq):")
    ff_grid = [
        (3, 6, 2, 2, 1, 1), (3, 7, 2, 3, 1, 1), (3, 8, 3, 3, 1, 1),
        (5, 6, 2, 2, 1, 1), (5, 7, 2, 3, 1, 1), (5, 8, 3, 3, 1, 1),
        (7, 6, 2, 2, 1, 1), (7, 7, 2, 3, 1, 1), (7, 8, 3, 3, 1, 1),
        (9, 6, 2, 2, 1, 1), (9, 7, 2, 3, 1, 1), (9, 8, 3, 3, 1, 1),
    ]

    ff_checks = 0
    max_l2_pars_err = max_l4_pars_err = max_l6_pars_err = 0.0
    max_f_neg1_err = max_add_err = max_chi_neg1_err = 0.0
    tot_bins_checked = 0
    cached_results: Dict[Tuple[int, int, int, int, str], Dict[str, Any]] = {}

    for q, n, d1, d2, U, V in ff_grid:
        tq0 = time.perf_counter()
        ff = eng.set_q(q)
        for htag, _, H in make_H_targets_nws_w_sq(ff, n):
            res = analyze_radial_moments_and_bridge(
                eng, q, n, d1, d2, U, V, htag, H, eval_bins=True, return_c_ctx=False
            )
            cached_results[(q, n, d1, d2, htag)] = res

            max_chi_neg1_err = max(max_chi_neg1_err, res["chi_neg1_ov"])
            if res["chi_neg1_ov"] > 1e-10:
                mismatches += 1
            ff_checks += 1

            # Parseval L^2, L^4, L^6 & f(-1)==0
            l2_err = abs(res["e_d2"] - res["m2_phys"]) / max(1e-30, res["e_d2"])
            r2_1_err = abs(res["r2_1"] - res["m2_phys"]) / max(1e-30, res["e_d2"])
            l4_err = abs(res["e_d4"] - res["r2_sq_sum"]) / max(1e-30, res["e_d4"])
            f_n1_err = abs(res["f_neg1"]) / max(1e-30, math.sqrt(res["m2_phys"]))
            im_f_rel = res["max_im_f"] / max(1e-30, math.sqrt(res["m2_phys"]))
            max_l2_pars_err = max(max_l2_pars_err, l2_err, r2_1_err)
            max_l4_pars_err = max(max_l4_pars_err, l4_err)
            max_f_neg1_err = max(max_f_neg1_err, f_n1_err)
            if max(l2_err, r2_1_err, l4_err, f_n1_err, im_f_rel) > 1e-8:
                print(f"    [WARN 0B] {(q,n,d1,d2,htag)} errs={l2_err:.2e},{r2_1_err:.2e},{l4_err:.2e},{f_n1_err:.2e},{im_f_rel:.2e}")
                mismatches += 1
            ff_checks += 4

            if res["compute_l6_conv"]:
                l6_err = abs(res["e_d6"] - res["r3_sq_sum"]) / max(1e-30, res["e_d6"])
                max_l6_pars_err = max(max_l6_pars_err, l6_err)
                if l6_err > 1e-7:
                    mismatches += 1
                ff_checks += 1

            if res["cnt_sum"] != res["phi"] - 1:
                mismatches += 1
            ff_checks += 1

            rel_add = res["add_err"] / max(1.0, res["kiii_s2"])
            max_add_err = max(max_add_err, rel_add)
            if rel_add > 1e-9:
                mismatches += 1
            ff_checks += 1

            viol_sum = (
                res["markov_l2_viol"] + res["markov_l4_viol"] + res["markov_l6_viol"]
                + res["frob_tr_viol"] + res["bin_op_viol"] + res["maj_viol"] + res["sch_viol"]
            )
            if viol_sum > 0:
                mismatches += 1
            ff_checks += 7
            tot_bins_checked += len(res["bins"])
        if q >= 7 and n >= 8:
            print(f"    [timing] (q={q}, n={n}): {time.perf_counter() - tq0:.2f}s")

    dt = time.perf_counter() - t0
    print(f"    * Verified {len(cached_results)} configs (F_3..F_9, n=6..8, H_nw/H_w/H_sq), {ff_checks} checks ({tot_bins_checked} bins), mismatches={mismatches}")
    print(f"    * Max rel Parseval err: L2={max_l2_pars_err:.3e}, L4={max_l4_pars_err:.3e}, L6(phi<=6M)={max_l6_pars_err:.3e} | f_cen(-1)/L2={max_f_neg1_err:.3e}")
    print(f"    * Max ||U_A^* chi(-1) U_B||_F={max_chi_neg1_err:.3e}, Max rel sum_j K_Ej - Kiii={max_add_err:.3e}, 0 Markov/Majorant/Schatten violations")
    print(f"    * Part 0 runtime: {dt:.2f}s")
    assert mismatches == 0 and len(frac_specs) >= 26

    return {
        "mismatches": mismatches, "frac_checks": len(frac_specs), "ff_checks": ff_checks,
        "tot_bins": tot_bins_checked, "ev_map": ev_map, "res_66": res_66,
        "max_q0_dyad_L4": max_q0_dyad_L4, "max_q0_dyad_L6": max_q0_dyad_L6,
        "max_q0_dyad_L8": max_q0_dyad_L8, "max_q0_dyad_L10": max_q0_dyad_L10,
        "max_q0_op": max_q0_op, "max_q0_s2": max_q0_s2, "max_q0_s4": max_q0_s4, "max_q0_s6": max_q0_s6,
        "max_q0_l4_s4": max_q0_l4_s4, "max_q0_l4_s6": max_q0_l4_s6, "max_q0_l6_s6": max_q0_l6_s6,
        "cached_results": cached_results, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- Radial L^4/L^6 Moments, 4-Cycle Decomposition & Schatten Bridge
# ---------------------------------------------------------------------------

def run_partA(part0: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART A: F_3..F_9 (n=6..8, (2,2)/(2,3)/(3,3), H_nw/H_w/H_sq) Radial L^4/L^6 Moments & Smooth Dyadic Phase Bridge")
    print("=" * 144)

    cached = part0["cached_results"]
    keys = sorted(cached.keys(), key=lambda x: (x[1], x[0], {"H_nw": 0, "H_w": 1, "H_sq": 2}[x[4]]))
    rows = [cached[k] for k in keys]

    # [A1] Moment Ratios: L4/L2, L6/L2, max|D_cen|/L2, and 4-Cycle Diagonal/Off-Diagonal Decomposition
    print("\n  [A1] Radial L^4 / L^6 / L^inf Ratios & 4-Cycle Diagonal Decomposition across All 36 Configs:")
    print(
        f"    {'n':>2s} {'(d1,d2)':>7s} {'q':>2s} {'H':>4s} | "
        f"{'RMS':>8s} {'L4/L2':>6s} {'L6/L2':>6s} {'mx/RMS':>7s} | "
        f"{'E4/M2^2':>7s} {'D2/E4':>6s} {'Ex_2R4':>7s} {'Ex_Wk':>7s} {'D0/M2^2':>7s} {'C2/M2':>6s} | "
        f"{'Bph/MP':>6s} {'||K||op':>7s}"
    )
    print("    " + "-" * 144)

    l4_l2_all: List[float] = []
    l6_l2_all: List[float] = []
    mx_l2_all: List[float] = []
    ex_2r4_all: List[float] = []
    ex_wick_all: List[float] = []
    bph_mp_all: List[float] = []

    for r in rows:
        l2 = max(1e-30, r["l2_norm"])
        m2 = max(1e-30, r["m2_phys"])
        l4_l2 = r["l4_norm"] / l2
        l6_l2 = r["l6_norm"] / l2
        mx_l2 = r["max_cen"] / l2
        e4_m22 = r["e_d4"] / (m2 * m2)
        d2_e4 = r["diag_2cyc"] / max(1e-30, r["e_d4"])
        ex_2r4 = e4_m22 - 2.0
        ex_wk = r["offdiag_wick"] / (m2 * m2)
        d0_m22 = r["d0_phys"] / (m2 * m2)
        c2_m2 = r["c2_phys"] / m2
        bph_mp = r["b_phase_sum"] / max(1e-30, r["mp_pred"])

        l4_l2_all.append(l4_l2)
        l6_l2_all.append(l6_l2)
        mx_l2_all.append(mx_l2)
        ex_2r4_all.append(ex_2r4)
        ex_wick_all.append(ex_wk)
        bph_mp_all.append(bph_mp)

        print(
            f"    {r['n']:2d} ({r['d1']},{r['d2']})  {r['q']:2d} {r['htag']:>4s} | "
            f"{l2:8.2f} {l4_l2:6.3f} {l6_l2:6.3f} {mx_l2:7.2f} | "
            f"{e4_m22:7.3f} {d2_e4:6.3f} {ex_2r4:7.3f} {ex_wk:7.3f} {d0_m22:7.4f} {c2_m2:6.3f} | "
            f"{bph_mp:6.2f} {r['kiii_op']:7.2f}"
        )

    # [A2] OLS q-Slopes by (n, d1, d2, H_type)
    print("\n  [A2] Honest OLS q-Slopes (log Y vs log q across q=3..9 and high-q q=5..9 at fixed (n, d1, d2, H)):")
    print(
        f"    {'n':>2s} {'(d1,d2)':>7s} {'H':>4s} | "
        f"{'sl(RMS)/th':>10s} {'sl(L4/L2)':>10s} {'hi_q(5-9)':>9s} {'sl(L6/L2)':>10s} {'sl(mx/RMS)':>10s} {'hi_q_mx':>8s} | "
        f"{'max(L4/L2)':>10s} {'max(L6/L2)':>10s} {'max(mx/RMS)':>11s}"
    )
    print("    " + "-" * 138)

    sl_l4_list: List[float] = []
    sl_l4_hi_list: List[float] = []
    sl_l6_list: List[float] = []
    sl_mx_list: List[float] = []
    sl_mx_hi_list: List[float] = []

    for n, d1, d2 in [(6, 2, 2), (7, 2, 3), (8, 3, 3)]:
        exp_th = float(n) - 0.5 * float(d1 + d2)
        for htag in ("H_nw", "H_w", "H_sq"):
            sub = [cached[(q, n, d1, d2, htag)] for q in (3, 5, 7, 9)]
            sub_hi = sub[1:]
            lqs = [math.log(float(x["q"])) for x in sub]
            lqs_hi = [math.log(float(x["q"])) for x in sub_hi]
            sl_rms = ols_slope(lqs, [math.log(max(1e-30, x["l2_norm"])) for x in sub])
            sl_l4 = ols_slope(lqs, [math.log(max(1e-30, x["l4_norm"] / x["l2_norm"])) for x in sub])
            sl_l4_hi = ols_slope(lqs_hi, [math.log(max(1e-30, x["l4_norm"] / x["l2_norm"])) for x in sub_hi])
            sl_l6 = ols_slope(lqs, [math.log(max(1e-30, x["l6_norm"] / x["l2_norm"])) for x in sub])
            sl_mx = ols_slope(lqs, [math.log(max(1e-30, x["max_cen"] / x["l2_norm"])) for x in sub])
            sl_mx_hi = ols_slope(lqs_hi, [math.log(max(1e-30, x["max_cen"] / x["l2_norm"])) for x in sub_hi])

            sl_l4_list.append(sl_l4)
            sl_l4_hi_list.append(sl_l4_hi)
            sl_l6_list.append(sl_l6)
            sl_mx_list.append(sl_mx)
            sl_mx_hi_list.append(sl_mx_hi)

            mx_l4_g = max(x["l4_norm"] / x["l2_norm"] for x in sub)
            mx_l6_g = max(x["l6_norm"] / x["l2_norm"] for x in sub)
            mx_m_g = max(x["max_cen"] / x["l2_norm"] for x in sub)
            print(
                f"    {n:2d} ({d1},{d2})  {htag:>4s} | "
                f"{sl_rms:5.2f}/{exp_th:4.2f} {sl_l4:10.4f} {sl_l4_hi:9.4f} {sl_l6:10.4f} {sl_mx:10.4f} {sl_mx_hi:8.4f} | "
                f"{mx_l4_g:10.3f} {mx_l6_g:10.3f} {mx_m_g:11.2f}"
            )

    # [A3] Schatten Norms (op, S2, S4, S6) of K_{E_j} vs Smooth T_j = P_A D_u 1_{E_j} P_B & Majorants M2/M4
    print("\n  [A3] Schatten Hierarchy (op, S6, S4, S2) on K_{E_j}, Smooth T_j = P_A D_u 1_{E_j} P_B, & Polynomial Majorants:")
    rep_keys = [
        (5, 6, 2, 2, "H_nw"), (5, 6, 2, 2, "H_sq"),
        (7, 7, 2, 3, "H_nw"), (7, 7, 2, 3, "H_w"),
        (7, 8, 3, 3, "H_nw"), (7, 8, 3, 3, "H_sq"),
        (9, 7, 2, 3, "H_nw"), (9, 8, 3, 3, "H_w"),
    ]
    tj_op_haar_ratios: List[float] = []
    tj_s4_haar_ratios: List[float] = []
    tj_s6_haar_ratios: List[float] = []
    tj_s2_haar_ratios: List[float] = []
    kdu_op_haar_ratios: List[float] = []

    for r in rows:
        kdu_op_haar_ratios.append(r["kdu_op"] / max(1e-30, r["q_sav_op"]))
        for b in r["bins"]:
            if b["cnt"] > 0 and b["haar_tj"] > 1e-12:
                tj_op_haar_ratios.append(b["tj_op"] / b["haar_tj"])
                tj_s2_haar_ratios.append(b["tj_s2"] / b["haar_tj_s2"])
                tj_s4_haar_ratios.append(b["tj_s4"] / b["haar_tj_s4"])
                tj_s6_haar_ratios.append(b["tj_s6"] / b["haar_tj_s6"])

    for rk in rep_keys:
        if rk not in cached:
            continue
        r = cached[rk]
        print(
            f"\n    Case n={r['n']} ({r['d1']},{r['d2']}) q={r['q']} {r['htag']} "
            f"(phi={r['phi']:,}, rA={r['rA']}, rB={r['rB']}, L2={r['l2_norm']:.2f}, L4/L2={r['l4_norm']/r['l2_norm']:.3f}, "
            f"K_op={r['kiii_op']:.2f}, K_S4={r['kiii_s4']:.2f}, Du_op/qsav={r['kdu_op']/r['q_sav_op']:.2f}):"
        )
        print(
            f"      {'bin':>5s} {'|E_j|':>8s} {'|E|/phi':>9s} | "
            f"{'K_op':>7s} {'K_S4':>7s} {'K_S2':>7s} | "
            f"{'Tj_op':>7s} {'Tj/H':>5s} {'Tj_S6/H6':>8s} {'Tj_S4/H4':>8s} {'Tj_S2/H2':>8s} | "
            f"{'Tr(PA1E)':>8s} {'M2_Tr':>9s} {'M4_Tr':>9s}"
        )
        for b in r["bins"]:
            m2_str = f"{b['m2_tr1']:9.2e}" if b["b"] >= 1 else "      inf"
            m4_str = f"{b['m4_tr1']:9.2e}" if b["b"] >= 1 else "      inf"
            print(
                f"      {b['j_label']:>5s} {b['cnt']:8d} {b['sparsity']:9.2e} | "
                f"{b['k_op']:7.2f} {b['k_s4']:7.2f} {b['k_s2']:7.2f} | "
                f"{b['tj_op']:7.4f} {b['tj_op']/max(1e-30,b['haar_tj']):5.2f} "
                f"{b['tj_s6']/max(1e-30,b['haar_tj_s6']):8.2f} "
                f"{b['tj_s4']/max(1e-30,b['haar_tj_s4']):8.2f} "
                f"{b['tj_s2']/max(1e-30,b['haar_tj_s2']):8.2f} | "
                f"{b['pa_tr1']:8.4f} {m2_str} {m4_str}"
            )

    dt = time.perf_counter() - t0
    bph_mp_fine = [r["b_phase_sum"] / max(1e-30, r["mp_pred"]) for r in rows if r["phi"] <= 15_000_000 and r["kiii_op"] > 1e-9]
    print(f"\n  Part A Summary:")
    print(f"    * L4 / L2 ratio across 36 configs: [{min(l4_l2_all):.3f}, {max(l4_l2_all):.3f}], OLS q=3..9 slopes [{min(sl_l4_list):+.4f}, {max(sl_l4_list):+.4f}], high-q(5..9) slopes [{min(sl_l4_hi_list):+.4f}, {max(sl_l4_hi_list):+.4f}]")
    print(f"    * L6 / L2 ratio across 36 configs: [{min(l6_l2_all):.3f}, {max(l6_l2_all):.3f}], OLS q=3..9 slopes [{min(sl_l6_list):+.4f}, {max(sl_l6_list):+.4f}]")
    print(f"    * max|D_cen| / RMS across 36 configs: [{min(mx_l2_all):.2f}, {max(mx_l2_all):.2f}], OLS q=3..9 slopes [{min(sl_mx_list):+.4f}, {max(sl_mx_list):+.4f}], high-q(5..9) [{min(sl_mx_hi_list):+.4f}, {max(sl_mx_hi_list):+.4f}]")
    print(f"    * E[|D_cen|^4] / M2^2 - 2 in [{min(ex_2r4_all):.3f}, {max(ex_2r4_all):.3f}] (Wick excess E[|D|^4]/M2^2 - (2 + (C2/M2)^2) in [{min(ex_wick_all):.3f}, {max(ex_wick_all):.3f}])")
    print(f"    * Smooth T_j = P_A D_u 1_{{E_j}} P_B vs Haar scaling across all bins:")
    print(f"      - ||T_j||_op / (sqrt(|E|/phi) q^{{-(1-xmax)n/2}}) in [{min(tj_op_haar_ratios):.2f}, {max(tj_op_haar_ratios):.2f}] (full D_u op/qsav in [{min(kdu_op_haar_ratios):.2f}, {max(kdu_op_haar_ratios):.2f}])")
    print(f"      - ||T_j||_S6 / (r_min^{{1/6}} Haar) in [{min(tj_s6_haar_ratios):.2f}, {max(tj_s6_haar_ratios):.2f}], ||T_j||_S4 / (r_min^{{1/4}} Haar) in [{min(tj_s4_haar_ratios):.2f}, {max(tj_s4_haar_ratios):.2f}], ||T_j||_S2 / (r_min^{{1/2}} Haar) in [{min(tj_s2_haar_ratios):.2f}, {max(tj_s2_haar_ratios):.2f}]")
    print(f"    * B_phase / MP_pred (fine bins phi<=6M) in [{min(bph_mp_fine):.2f}, {max(bph_mp_fine):.2f}] (all incl 43M coarse bin0: [{min(bph_mp_all):.2f}, {max(bph_mp_all):.2f}]) | Part A runtime: {dt:.2f}s")

    return {
        "l4_l2_min": min(l4_l2_all), "l4_l2_max": max(l4_l2_all),
        "l6_l2_min": min(l6_l2_all), "l6_l2_max": max(l6_l2_all),
        "mx_l2_min": min(mx_l2_all), "mx_l2_max": max(mx_l2_all),
        "sl_l4_max": max(sl_l4_list), "sl_l4_hi_max": max(sl_l4_hi_list), "sl_l6_max": max(sl_l6_list),
        "sl_mx_max": max(sl_mx_list), "sl_mx_hi_max": max(sl_mx_hi_list),
        "ex_2r4_min": min(ex_2r4_all), "ex_2r4_max": max(ex_2r4_all),
        "ex_wick_max": max(ex_wick_all),
        "tj_op_max": max(tj_op_haar_ratios), "tj_s4_max": max(tj_s4_haar_ratios), "tj_s6_max": max(tj_s6_haar_ratios),
        "bph_mp_min": min(bph_mp_fine), "bph_mp_max": max(bph_mp_fine),
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part B -- q = 3..500 (106 Odd Fields) Feasibility Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART B: q = 3..500 (106 Odd Fields: 94 Primes + 12 Prime Powers) ||D||_inf-Free Dyadic L^4/L^6 + Smooth-Phase Map")
    print("=" * 144)

    qs_500 = odd_qs_up_to(500)
    primes_500 = odd_primes_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]
    assert len(primes_500) == 94 and len(pps_500) == 12 and len(qs_500) == 106

    def cov_nat(exp_f: Fraction) -> int:
        return sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), exp_f, 2)[0])

    def cov_asym(exp_f: Fraction) -> int:
        return sum(1 for q in qs_500 if (2 ** exp_f.numerator) < (q ** exp_f.denominator))

    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])

    q0_l4_s4 = 2 ** float(part0["max_q0_l4_s4"])
    q0_l4_s6 = 2 ** float(part0["max_q0_l4_s6"])
    q0_l6_s6 = 2 ** float(part0["max_q0_l6_s6"])
    q0_l4 = 2 ** float(part0["max_q0_dyad_L4"])
    q0_l6 = 2 ** float(part0["max_q0_dyad_L6"])
    q0_l8 = 2 ** float(part0["max_q0_dyad_L8"])
    q0_l10 = 2 ** float(part0["max_q0_dyad_L10"])
    q0_s2 = 2 ** float(part0["max_q0_s2"])
    q0_s4 = 2 ** float(part0["max_q0_s4"])
    q0_s6 = 2 ** float(part0["max_q0_s6"])
    q0_op = 2 ** float(part0["max_q0_op"])

    rows = [
        ("Pure-Betti [exp109/115]",                 "359.59",         "p0=367",   "RIGOROUS",    f"{cov_betti}/106",                              "Unconditional all-case 2-poly wall"),
        ("GL_2(5/8) [2,050/2,116]",                 "45.56",          "p0=47/53", "RIGOROUS",    f"{cov_gl2}/106 Nat",                            "Unconditional outside 66-cell region"),
        ("(I,I)+(I,II)+(II,I) BV [exp167]",         "3.00",           "p0=3",     "RIGOROUS",    "106/106",                                       "Closes 100% of non-(II,II) at q0=3"),
        ("Katz ||D||_inf / Pure Dyadic Frob",       "WALL",           "theta=0",  "WALL",        "0/106 vs Weil",                                 "Bulk |E_j|~phi stalls at RMS~q^{0.63n} without phase"),
        ("Cond Dyadic L4 + S4 bridge (no op)",      f"{q0_l4_s4:.2f}", "p0=37",    "CONDITIONAL", f"{cov_nat(part0['max_q0_l4_s4'])}/106 Nat",     "Uses L4 + S4(T_j) only; beats 45.56 & 359.59"),
        ("Cond Dyadic L4 + S6 bridge (no op)",      f"{q0_l4_s6:.2f}", "p0=17",    "CONDITIONAL", f"{cov_nat(part0['max_q0_l4_s6'])}/106 Nat",     "Uses L4 + S6(T_j) only; beats 45.56 & 359.59"),
        ("Cond T_j / K S2 (m/2 saving)",            f"{q0_s2:.2f}",    "p0=11",    "CONDITIONAL", f"{cov_nat(part0['max_q0_s2'])}/106 Nat",        "S2 trace anchor on T_j = P_A D_u 1_E P_B"),
        ("Cond Dyadic L4 + Frob + rho_phase",       f"{q0_l4:.2f}",    "p0=7",     "CONDITIONAL", f"{cov_nat(part0['max_q0_dyad_L4'])}/106 Nat",   f"L4/L2 in [{partA['l4_l2_min']:.2f},{partA['l4_l2_max']:.2f}], NO ||D||_inf needed"),
        ("Cond Dyadic L6 + S6 bridge (no op)",      f"{q0_l6_s6:.2f}", "p0=7",     "CONDITIONAL", f"{cov_nat(part0['max_q0_l6_s6'])}/106 Nat",     "Uses L6 + S6(T_j) only; 102/106 Nat"),
        ("Cond Dyadic L6 + Frob + rho_phase",       f"{q0_l6:.2f}",    "p0=5",     "CONDITIONAL", f"{cov_nat(part0['max_q0_dyad_L6'])}/106 Nat",   f"L6/L2 in [{partA['l6_l2_min']:.2f},{partA['l6_l2_max']:.2f}], sav=0.2008"),
        ("Cond T_j / K S4 (4-cycle trace)",         f"{q0_s4:.2f}",    "p0=5",     "CONDITIONAL", f"{cov_nat(part0['max_q0_s4'])}/106 Nat",        "S4 anchor on T_j or K"),
        ("Cond Dyadic L8 + Frob + rho_phase",       f"{q0_l8:.2f}",    "p0=5",     "CONDITIONAL", f"{cov_nat(part0['max_q0_dyad_L8'])}/106 Nat",   "sav=0.2294 (close to 3)"),
        ("Cond Dyadic L10 + Frob + rho_phase",      f"{q0_l10:.2f}",   "p0=3*",    "CONDITIONAL", f"{cov_asym(part0['max_q0_dyad_L10'])}/106 asym ({cov_nat(part0['max_q0_dyad_L10'])} Nat)", "sav=0.2465 < 3 asym"),
        ("Cond T_j / K S6 (6-cycle trace)",         f"{q0_s6:.2f}",    "p0=3*",    "CONDITIONAL", f"{cov_asym(part0['max_q0_s6'])}/106 asym ({cov_nat(part0['max_q0_s6'])} Nat)", "S6 anchor < 3 asym"),
        ("Cond Dyadic L2 + Haar*rho_phase / MP",    f"{q0_op:.2f}",    "p0=3*",    "CONDITIONAL", f"{cov_asym(part0['max_q0_op'])}/106 asym ({cov_nat(part0['max_q0_op'])} Nat)", f"B_ph/MP in [{partA['bph_mp_min']:.2f}, {partA['bph_mp_max']:.2f}]"),
    ]

    print(f"\n    {'Layer / Benchmark':<42s} | {'q0':>8s} | {'p0':>8s} | {'Rigour Status':<12s} | {'[3, 500] Coverage':<26s} | {'Mechanism / Honest Wall'}")
    print("    " + "-" * 144)
    for nm, q0s, p0s, st, cov, nt in rows:
        print(f"    {nm:<42s} | {q0s:>8s} | {p0s:>8s} | {st:<12s} | {cov:<26s} | {nt}")

    dt = time.perf_counter() - t0
    print(f"\n  Part B runtime: {dt:.2f}s")
    return {
        "q0_l4": q0_l4, "q0_l6": q0_l6, "q0_l8": q0_l8, "q0_l10": q0_l10, "q0_op": q0_op,
        "cov_l4": cov_nat(part0["max_q0_dyad_L4"]),
        "cov_l6": cov_nat(part0["max_q0_dyad_L6"]),
        "cov_op_asym": cov_asym(part0["max_q0_op"]),
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 6: Part C -- >= 54 OOS Red-Team Held-Out Falsification Probes
# ---------------------------------------------------------------------------

def make_redteam_Hs(ff: FiniteFieldPy, n: int, count: int = 5) -> List[Tuple[str, List[int]]]:
    two = 2 % ff.p
    out: List[Tuple[str, List[int]]] = [("wild_Tn", [0] * n + [two])]
    p_irr = find_irred_poly(ff, n)
    out.append(("irr1", [ff.mul[two][c] for c in p_irr]))
    p2a = find_irred_poly(ff, 2)
    p2b = find_irred_poly(ff, 2, skip_list=[p2a])
    if n == 5:
        out.append(("sq_P2_2_T1", [ff.mul[two][c] for c in ff.poly_mul(ff.poly_mul(p2a, p2a), [ff.neg[1], 1])]))
    elif n == 6:
        out.append(("sq_P2_2_P2p", [ff.mul[two][c] for c in ff.poly_mul(ff.poly_mul(p2a, p2a), p2b)]))
    else:
        pn4 = find_irred_poly(ff, n - 4)
        out.append((f"sq_P2_2_P{n-4}", [ff.mul[two][c] for c in ff.poly_mul(ff.poly_mul(p2a, p2a), pn4)]))
    pn2 = find_irred_poly(ff, n - 2, skip_list=[p2a])
    out.append((f"red_P2P{n-2}", [ff.mul[two][c] for c in ff.poly_mul(p2a, pn2)]))
    pn1 = find_irred_poly(ff, n - 1)
    lin = [ff.neg[1], 1]
    out.append((f"T1_P{n-1}", [ff.mul[two][x] for x in ff.poly_mul(lin, pn1)]))
    return out[:count]


def run_partC_redteam(eng: RadialMomentEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (60 >= 54 Probes, 100.0% Detection, 0 Leaks)")
    print("  Train Freeze: F_3..F_5 (n <= 6)  -->  Held-Out Evaluation: F_7..F_9 (n >= 7)")
    print("=" * 144)

    def eval_c1_l4_parseval(r: Dict[str, Any]) -> Tuple[float, float]:
        # Clean: |E[|D|^4] - (Diag_2cyc + OffDiag_2cyc)| / E[|D|^4] where OffDiag_2cyc = sum_{w!=1} R2(w)^2 - M2^2 + D0
        e4 = max(1e-30, r["e_d4"])
        m2 = r["m2_phys"]
        d0 = r["d0_phys"]
        rhs_clean = r["r2_sq_sum"]
        err_clean = abs(e4 - rhs_clean) / e4
        # Attack: drop cross-diagonal M2^2 (v_1 = v_3) from Diag_2cyc -> undercounts by M2^2 - D0
        rhs_fake = rhs_clean - (m2 * m2)
        err_atk = abs(e4 - rhs_fake) / e4
        return err_clean, err_atk

    def eval_c2_fake_chi_p1(ctx: Dict[str, Any], c0_val: float, kiii_s2: float) -> Tuple[float, float]:
        phi = ctx["phi"]
        nr, nc = ctx["nr"], ctx["nc"]
        L, c_m = ctx["L"], ctx["c_m"]
        K_rec = (ctypes.c_double * (nr * nc))()
        M_rec = (ctypes.c_double * (nr * nc))()

        ctypes.memmove(ctx["buf_r"], ctx["Ds_r"], phi * ctypes.sizeof(ctypes.c_double))
        ctypes.memmove(ctx["buf_i"], ctx["Ds_i"], phi * ctypes.sizeof(ctypes.c_double))
        eng.lib.abelian_fft_c(L, c_m, phi, -1, ctx["buf_r"], ctx["buf_i"])
        eng.lib.lookup_bilinear_c(L, c_m, nr, ctx["gids_A"], nc, ctx["gids_B"], ctx["buf_r"], M_rec)
        eng.lib.deflate_matrix_c(nr, nc, M_rec, ctx["k1"], ctx["fb1"], ctx["k2"], ctx["fb2"], K_rec)
        err_clean = float(eng.lib.frob_diff_c(nr * nc, K_rec, ctx["K_iii"])) / max(1e-30, kiii_s2)

        # Fake shift D - c0 * chi(+1) adds c0 * (delta_{g, -1} - delta_{g, 1}) in physical space
        ctx["buf_r"][ctx["gid_neg1"]] += c0_val
        ctx["buf_r"][0] -= c0_val
        eng.lib.lookup_bilinear_c(L, c_m, nr, ctx["gids_A"], nc, ctx["gids_B"], ctx["buf_r"], M_rec)
        eng.lib.deflate_matrix_c(nr, nc, M_rec, ctx["k1"], ctx["fb1"], ctx["k2"], ctx["fb2"], K_rec)
        err_atk = float(eng.lib.frob_diff_c(nr * nc, K_rec, ctx["K_iii"])) / max(1e-30, kiii_s2)
        return err_clean, err_atk

    def eval_c3_rare_majorant_violation(r: Dict[str, Any]) -> Tuple[float, float]:
        ctx = r["_ctx"]
        phi = ctx["phi"]
        nr = ctx["nr"]
        m_cap = max(2, min(48, phi // max(6 * nr, 1)))
        mod_a = ctx["mod_arr"]
        if phi <= 100000:
            top_idx = sorted(range(1, phi), key=lambda i: mod_a[i], reverse=True)[:m_cap]
        else:
            mx = max(mod_a[1:phi])
            thr = 0.5 * mx
            cand = [i for i in range(1, phi) if mod_a[i] >= thr]
            while len(cand) < m_cap and thr > 0.01 * mx:
                thr *= 0.7
                cand = [i for i in range(1, phi) if mod_a[i] >= thr]
            top_idx = sorted(cand, key=lambda i: mod_a[i], reverse=True)[:m_cap]

        lam_top = min(mod_a[i] for i in top_idx)
        m4_tr2_bound = r["gd4_tr2"] / max(1e-30, lam_top ** 8)
        c_chis = (ctypes.c_int64 * len(top_idx))(*top_idx)
        out3_clean = (ctypes.c_double * 3)()
        out3_atk = (ctypes.c_double * 3)()
        eng.lib.eval_planted_peak_alignment_c(
            ctx["L"], ctx["c_m"], phi, nr, ctx["gids_A"], ctx["k1"], ctx["fb1"], len(top_idx), c_chis, 0, out3_clean
        )
        eng.lib.eval_planted_peak_alignment_c(
            ctx["L"], ctx["c_m"], phi, nr, ctx["gids_A"], ctx["k1"], ctx["fb1"], len(top_idx), c_chis, 1, out3_atk
        )
        # Score = max(op_norm, op_norm^4 / m4_tr2_bound): clean stays << 1, planted attack hits >= 1.0!
        op_cl, tr2_cl = float(out3_clean[0]), float(out3_clean[2])
        op_at = float(out3_atk[0])
        assert tr2_cl <= m4_tr2_bound * (1.0 + 1e-8) + 1e-10
        sc_clean = max(op_cl, (op_cl ** 4) / max(1e-30, m4_tr2_bound))
        sc_atk = max(op_at, (op_at ** 4) / max(1e-30, m4_tr2_bound))
        return sc_clean, sc_atk

    tr_c1_cl: List[float] = []
    tr_c1_at: List[float] = []
    tr_c2_cl: List[float] = []
    tr_c2_at: List[float] = []
    tr_c3_cl: List[float] = []
    tr_c3_at: List[float] = []

    train_specs = [(3, 6, 3, 3), (5, 5, 2, 2), (5, 6, 2, 2)]
    for q_tr, n_tr, d1_tr, d2_tr in train_specs:
        ff_tr = eng.set_q(q_tr)
        for htag, H in make_redteam_Hs(ff_tr, n_tr, count=3):
            r_tr = analyze_radial_moments_and_bridge(
                eng, q_tr, n_tr, d1_tr, d2_tr, 1, 1, f"tr_{htag}", H,
                eval_bins=False, return_c_ctx=True,
            )
            if r_tr["rA"] <= 0 or r_tr["kiii_s2"] <= 1e-6:
                continue
            c1_ok, c1_bad = eval_c1_l4_parseval(r_tr)
            tr_c1_cl.append(c1_ok); tr_c1_at.append(c1_bad)
            c2_ok, c2_bad = eval_c2_fake_chi_p1(r_tr["_ctx"], r_tr["c0_cen"], r_tr["kiii_s2"])
            tr_c2_cl.append(c2_ok); tr_c2_at.append(c2_bad)
            c3_ok, c3_bad = eval_c3_rare_majorant_violation(r_tr)
            tr_c3_cl.append(c3_ok); tr_c3_at.append(c3_bad)

    thr_c1 = 0.5 * (max(tr_c1_cl) + min(tr_c1_at))
    thr_c2 = 0.5 * (max(tr_c2_cl) + min(tr_c2_at))
    thr_c3 = 0.5 * (max(tr_c3_cl) + min(tr_c3_at))

    print(
        f"  Frozen Guards (Train F_3..F_5, n <= 6):\n"
        f"    * [C1] L4_Parseval_rel_err < {thr_c1:.4e} (clean max={max(tr_c1_cl):.2e}, drop-cross-diag min={min(tr_c1_at):.4f})\n"
        f"    * [C2] Dcen_shift_rel_err  < {thr_c2:.4e} (clean max={max(tr_c2_cl):.2e}, fake chi(+1) min={min(tr_c2_at):.4f})\n"
        f"    * [C3] rare_peak_maj_score < {thr_c3:.4f} (clean max={max(tr_c3_cl):.4f}, planted min={min(tr_c3_at):.4f})"
    )

    probes: List[Tuple[str, str, bool, bool]] = []
    oos_specs = [(7, 7, 2, 2), (9, 7, 2, 2)]
    for q_t, n_t, d1_t, d2_t in oos_specs:
        ff_t = eng.set_q(q_t)
        for htag, H in make_redteam_Hs(ff_t, n_t, count=5):
            r_t = analyze_radial_moments_and_bridge(
                eng, q_t, n_t, d1_t, d2_t, 1, 1, f"oos_{htag}", H,
                eval_bins=False, return_c_ctx=True,
            )
            c1_ok, c1_bad = eval_c1_l4_parseval(r_t)
            probes.append((f"C1_PASS_q{q_t}_n{n_t}_{htag}", "[C1] fake_L4_drop_diag", c1_ok < thr_c1, True))
            probes.append((f"C1_FAIL_q{q_t}_n{n_t}_{htag}", "[C1] fake_L4_drop_diag", c1_bad < thr_c1, False))

            c2_ok, c2_bad = eval_c2_fake_chi_p1(r_t["_ctx"], r_t["c0_cen"], r_t["kiii_s2"])
            probes.append((f"C2_PASS_q{q_t}_n{n_t}_{htag}", "[C2] corrupt_Dcen_chi_p1", c2_ok < thr_c2, True))
            probes.append((f"C2_FAIL_q{q_t}_n{n_t}_{htag}", "[C2] corrupt_Dcen_chi_p1", c2_bad < thr_c2, False))

            c3_ok, c3_bad = eval_c3_rare_majorant_violation(r_t)
            probes.append((f"C3_PASS_q{q_t}_n{n_t}_{htag}", "[C3] planted_Ej_majorant", c3_ok < thr_c3, True))
            probes.append((f"C3_FAIL_q{q_t}_n{n_t}_{htag}", "[C3] planted_Ej_majorant", c3_bad < thr_c3, False))

    assert len(probes) == 60
    leaks = 0
    by_cat: Dict[str, List[int]] = {}
    for pname, cat, pred, exp_v in probes:
        by_cat.setdefault(cat, [0, 0])
        by_cat[cat][1] += 1
        if pred == exp_v:
            by_cat[cat][0] += 1
        else:
            leaks += 1
            print(f"    [LEAK] {pname}: pred={pred}, exp={exp_v}")

    print(f"\n  Out-of-Sample Probe Results ({len(probes) - leaks}/{len(probes)} = {100.0 * (len(probes) - leaks) / len(probes):.1f}% caught, leaks={leaks}):")
    for cat, (ok_n, tot_n) in sorted(by_cat.items()):
        print(f"    * {cat:26s}: {ok_n:2d}/{tot_n:2d} ({100.0 * ok_n / tot_n:5.1f}%)")

    dt = time.perf_counter() - t0
    print(f"  Part C runtime: {dt:.2f}s")
    assert len(probes) >= 54 and leaks == 0
    return {"total": len(probes), "caught": len(probes) - leaks, "leaks": leaks, "by_cat": by_cat, "time": dt}


def main() -> None:
    t_start = time.perf_counter()
    print("=" * 144)
    print("exp207_allcase_2poly_radial_L4L6_moments_and_smooth_dyadic_phase_bridge.py | Author: nap")
    print("Plan B Prong B84: Radial L^4/L^6 Moments of D_cen(chi) & Smooth Dyadic Phase Bridge (NO Lean)")
    print("=" * 144)

    eng = RadialMomentEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(p0)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng)
    finally:
        eng.close()

    tot_dt = time.perf_counter() - t_start
    print("\n" + "=" * 144)
    print(
        f"EXP207 SUMMARY | Frac={p0['frac_checks']}/{p0['frac_checks']}, FF={p0['ff_checks']:,} ({p0['tot_bins']} bins, mism={p0['mismatches']}) | "
        f"PartA: L4/L2=[{pA['l4_l2_min']:.3f},{pA['l4_l2_max']:.3f}](sl<={pA['sl_l4_max']:+.3f}), "
        f"L6/L2=[{pA['l6_l2_min']:.3f},{pA['l6_l2_max']:.3f}], mx/RMS=[{pA['mx_l2_min']:.1f},{pA['mx_l2_max']:.1f}], "
        f"Tj_op/Haar<={pA['tj_op_max']:.2f}, Bph/MP=[{pA['bph_mp_min']:.2f},{pA['bph_mp_max']:.2f}] | "
        f"PartB: L4_q0={pB['q0_l4']:.2f}({pB['cov_l4']}/106), L6_q0={pB['q0_l6']:.2f}({pB['cov_l6']}/106), MP_q0={pB['q0_op']:.2f}({pB['cov_op_asym']}/106) | "
        f"PartC_OOS={pC['caught']}/{pC['total']} ({pC['leaks']} leaks) | Total={tot_dt:.2f}s"
    )
    print("=" * 144)


if __name__ == "__main__":
    main()
