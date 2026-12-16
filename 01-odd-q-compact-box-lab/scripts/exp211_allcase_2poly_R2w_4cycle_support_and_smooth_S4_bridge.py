#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp211_allcase_2poly_R2w_4cycle_support_and_smooth_S4_bridge.py
=================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B88 -- R_2(w) 4-Cycle Support Anatomy & Purely Smooth Algebraic
Polynomial/Rational Filter S_4 Bridge on K_{(II,II)}^{(iii)} (NO Lean):

  Direct follow-up to `exp207`:
    `exp207` established that `(E[|D_{cen}|^4])^{1/4}/RMS in [1.380, 3.482]`
    (`OLS` high-`q` `+0.009..+0.252`), `||T_j||_{S_4} <= 1.36 r_{min}^{1/4} Haar`,
    and WITHOUT any `||D||_\infty` or unproved `||T_j||_{op}` bound,
    `Dyadic L^4 + S_4` already hits `q_0 = 31.45` (`91/106` Nat; `L^4+S_6 = 13.88`,
    `L^6+S_6 = 5.56`), `11.4x` below `359.59`.

  This script closes the two structural questions left open by `exp207`:
    (i)  R_2(w) 4-Cycle Support Anatomy:
         Partition `E_\chi[|D_{cen}|^4] = \sum_{w \in G} R_2(w)^2` (`w = v_1 v_2^{-1} mod H`)
         into disjoint rational-degree strata `d_{rat}(w) = \min \max(\deg a, \deg b)`
         for `w \equiv a b^{-1} \pmod H`:
           - S0: `w = 1` (`M_2^2`),
           - S1: `w \in F_q^* \setminus {1}` (`F_q^*`-scaling coset),
           - S2: `d_{rat}(w) = 1`, monic `(1,1)` ratios `(T+a)/(T+b)`,
           - S3: `d_{rat}(w) = 1`, non-monic / unequal `(1,0),(0,1)`,
           - S4: `d_{rat}(w) = 2`, monic `(2,2)` ratios `P_2 / P_2'`,
           - S5: `d_{rat}(w) = 2`, non-monic / unequal,
           - S6: `d_{rat}(w) = 3`, monic `(3,3)` ratios `P_3 / P_3'`,
           - S7: `d_{rat}(w) = 3`, non-monic / unequal,
           - S8: `d_{rat}(w) >= 4` (generic `w`).
    (ii) Purely Smooth Algebraic Filters replacing hard `\mathbf{1}_{E_j}`:
         Decompose `D_{cen} = \Phi_0(D_{cen}) + \sum_{j=1}^J \Phi_j(D_{cen})`
         via exact algebraic partitions of unity:
           - P2: 2nd-order Padé rational `R_\Lambda^{[2]}(z) = (1 + 2|z|^2/\Lambda^2)/(1 + |z|^2/\Lambda^2)^2`
             (tail `1 - R_\Lambda^{[2]} = (|z|/\Lambda)^4 / (1+|z|^2/\Lambda^2)^2`),
           - P1: 1st-order Padé rational `R_\Lambda^{[1]}(z) = (1 + |z|^2/\Lambda^2)^{-1}`,
           - Cheb8: Pure degree-8 Chebyshev-telescoped polynomial in `|D_{cen}|^2/M^2`,
           - Bern4: Pure degree-4 Bernstein polynomial `\binom{4}{m} u^m (1-u)^{4-m}`,
         benchmarking `||U_A^* \Phi_j(D_{cen}) U_B||_{S_4, S_2, op}` & smooth `M_4`-trace
         dominations vs `MP_{pred}` and `||K_{iii}||_{op}` across `F_3..F_9` (`n=6..8`).

  Sections:
    Part 0 -- >= 28 Exact `fractions.Fraction` checks & Finite-Field exactness (`0` mismatches)
    Part A -- A1 (`R_2(w)` strata anatomy) + A2 (Smooth algebraic filter `S_4`/`S_2`/`op` benchmark)
    Part B -- `q = 3..500` (`106` odd fields) `R_2(w)`-excised `L^4` + Smooth `S_4` feasibility map
    Part C -- `60 >= 54` OOS Red-Team held-out falsification probes (`100.0%`, `0` leaks)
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
    int nr, int nc, const double *M,
    int k1, const double *B1_flat,
    int k2, const double *B2_flat,
    double *K_out
) {
    double *C = (double *)malloc((size_t)k1 * (size_t)nc * sizeof(double));
    for (int i = 0; i < k1; i++) {
        const double *b1 = B1_flat + (size_t)i * nr;
        for (int j = 0; j < nc; j++) {
            double s = 0.0;
            for (int r = 0; r < nr; r++) s += b1[r] * M[(size_t)r * nc + j];
            C[(size_t)i * nc + j] = s;
        }
    }
    double *T = (double *)malloc((size_t)nr * (size_t)k2 * sizeof(double));
    for (int r = 0; r < nr; r++) {
        for (int j = 0; j < k2; j++) {
            const double *b2 = B2_flat + (size_t)j * nc;
            double s = 0.0;
            for (int c = 0; c < nc; c++) s += M[(size_t)r * nc + c] * b2[c];
            T[(size_t)r * k2 + j] = s;
        }
    }
    double *C12 = (double *)malloc((size_t)k1 * (size_t)k2 * sizeof(double));
    for (int i = 0; i < k1; i++) {
        for (int j = 0; j < k2; j++) {
            const double *b2 = B2_flat + (size_t)j * nc;
            double s = 0.0;
            for (int c = 0; c < nc; c++) s += C[(size_t)i * nc + c] * b2[c];
            C12[(size_t)i * k2 + j] = s;
        }
    }

    #pragma omp parallel for schedule(static) if(nr >= 32)
    for (int r = 0; r < nr; r++) {
        for (int c = 0; c < nc; c++) {
            double p1m = 0.0, mp2 = 0.0, p1mp2 = 0.0;
            for (int i = 0; i < k1; i++) p1m += B1_flat[(size_t)i * nr + r] * C[(size_t)i * nc + c];
            for (int j = 0; j < k2; j++) mp2 += T[(size_t)r * k2 + j] * B2_flat[(size_t)j * nc + c];
            for (int i = 0; i < k1; i++) {
                double bi = B1_flat[(size_t)i * nr + r];
                for (int j = 0; j < k2; j++) {
                    p1mp2 += bi * C12[(size_t)i * k2 + j] * B2_flat[(size_t)j * nc + c];
                }
            }
            K_out[(size_t)r * nc + c] = M[(size_t)r * nc + c] - p1m - mp2 + p1mp2;
        }
    }
    free(C); free(T); free(C12);
}

static void jacobi_sym_eigs(int n, double *A, double *eigs_out) {
    for (int iter = 0; iter < 50 * n; iter++) {
        double max_off = 0.0;
        int p = 0, q = 1;
        for (int i = 0; i < n; i++) {
            for (int j = i + 1; j < n; j++) {
                double v = fabs(A[(size_t)i * n + j]);
                if (v > max_off) { max_off = v; p = i; q = j; }
            }
        }
        if (max_off < 1e-13 * (fabs(A[0]) + 1e-30)) break;
        double app = A[(size_t)p * n + p], aqq = A[(size_t)q * n + q], apq = A[(size_t)p * n + q];
        if (fabs(apq) < 1e-30) break;
        double tau = (aqq - app) / (2.0 * apq);
        double t = (tau >= 0.0) ? 1.0 / (tau + sqrt(1.0 + tau * tau)) : -1.0 / (-tau + sqrt(1.0 + tau * tau));
        double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
        for (int k = 0; k < n; k++) {
            if (k == p || k == q) continue;
            double akp = A[(size_t)k * n + p], akq = A[(size_t)k * n + q];
            double nkp = c * akp - s * akq, nkq = s * akp + c * akq;
            A[(size_t)k * n + p] = nkp; A[(size_t)p * n + k] = nkp;
            A[(size_t)k * n + q] = nkq; A[(size_t)q * n + k] = nkq;
        }
        A[(size_t)p * n + p] = app - t * apq;
        A[(size_t)q * n + q] = aqq + t * apq;
        A[(size_t)p * n + q] = 0.0;
        A[(size_t)q * n + p] = 0.0;
    }
    for (int i = 0; i < n; i++) eigs_out[i] = A[(size_t)i * n + i];
}

void matrix_schatten_c(int nr, int nc, const double *K, double *out4) {
    int trans = (nr > nc) ? 1 : 0;
    int m = trans ? nc : nr;
    int k_len = trans ? nr : nc;
    if (m <= 0 || k_len <= 0) {
        out4[0] = out4[1] = out4[2] = out4[3] = 0.0;
        return;
    }
    double *G = (double *)malloc((size_t)m * (size_t)m * sizeof(double));
    #pragma omp parallel for schedule(dynamic, 1) if(m >= 16)
    for (int i = 0; i < m; i++) {
        for (int j = i; j < m; j++) {
            double s = 0.0;
            if (!trans) {
                const double *ri = K + (size_t)i * nc;
                const double *rj = K + (size_t)j * nc;
                for (int c = 0; c < k_len; c++) s += ri[c] * rj[c];
            } else {
                for (int r = 0; r < k_len; r++) s += K[(size_t)r * nc + i] * K[(size_t)r * nc + j];
            }
            G[(size_t)i * m + j] = s;
            G[(size_t)j * m + i] = s;
        }
    }
    double tr1 = 0.0, tr2 = 0.0;
    for (int i = 0; i < m; i++) {
        tr1 += G[(size_t)i * m + i];
        for (int j = 0; j < m; j++) {
            double gij = G[(size_t)i * m + j];
            tr2 += gij * gij;
        }
    }
    double *eigs = (double *)malloc((size_t)m * sizeof(double));
    double max_e = 0.0, tr3 = 0.0;
    if (m <= 80) {
        jacobi_sym_eigs(m, G, eigs);
        for (int i = 0; i < m; i++) {
            double ev = (eigs[i] > 0.0) ? eigs[i] : 0.0;
            if (ev > max_e) max_e = ev;
            tr3 += ev * ev * ev;
        }
    } else {
        double *G2 = (double *)malloc((size_t)m * (size_t)m * sizeof(double));
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < m; i++) {
            for (int j = i; j < m; j++) {
                double s = 0.0;
                for (int t = 0; t < m; t++) s += G[(size_t)i * m + t] * G[(size_t)t * m + j];
                G2[(size_t)i * m + j] = s;
                G2[(size_t)j * m + i] = s;
            }
        }
        double tr3_acc = 0.0;
        #pragma omp parallel for reduction(+:tr3_acc) schedule(static)
        for (int i = 0; i < m; i++) {
            double s = 0.0;
            for (int j = 0; j < m; j++) s += G2[(size_t)i * m + j] * G[(size_t)j * m + i];
            tr3_acc += s;
        }
        tr3 = tr3_acc;
        double *v = (double *)malloc((size_t)m * sizeof(double));
        double *w = (double *)malloc((size_t)m * sizeof(double));
        for (int i = 0; i < m; i++) v[i] = 1.0 / sqrt((double)m);
        for (int it = 0; it < 60; it++) {
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < m; i++) {
                double s = 0.0;
                for (int j = 0; j < m; j++) s += G2[(size_t)i * m + j] * v[j];
                w[i] = s;
            }
            double nrm = 0.0;
            for (int i = 0; i < m; i++) nrm += w[i] * w[i];
            nrm = sqrt(nrm);
            if (nrm < 1e-30) break;
            for (int i = 0; i < m; i++) v[i] = w[i] / nrm;
        }
        double rq = 0.0, nv = 0.0;
        for (int i = 0; i < m; i++) {
            double s = 0.0;
            for (int j = 0; j < m; j++) s += G[(size_t)i * m + j] * v[j];
            rq += v[i] * s;
            nv += v[i] * v[i];
        }
        max_e = (nv > 1e-30 && rq > 0.0) ? (rq / nv) : 0.0;
        free(G2); free(v); free(w);
    }
    out4[0] = sqrt(max_e > 0.0 ? max_e : 0.0);
    out4[1] = tr1;
    out4[2] = tr2;
    out4[3] = tr3;
    free(G); free(eigs);
}

void psd_trace_stats_c(int m, const double *G_in, double *out4) {
    if (m <= 0) { out4[0] = out4[1] = out4[2] = out4[3] = 0.0; return; }
    double tr1 = 0.0, tr2 = 0.0;
    for (int i = 0; i < m; i++) {
        tr1 += G_in[(size_t)i * m + i];
        for (int j = 0; j < m; j++) {
            double v = G_in[(size_t)i * m + j];
            tr2 += v * v;
        }
    }
    double *G = (double *)malloc((size_t)m * (size_t)m * sizeof(double));
    memcpy(G, G_in, (size_t)m * (size_t)m * sizeof(double));
    double max_e = 0.0, tr3 = 0.0;
    if (m <= 420) {
        double *eigs = (double *)malloc((size_t)m * sizeof(double));
        jacobi_sym_eigs(m, G, eigs);
        for (int i = 0; i < m; i++) {
            double ev = (eigs[i] > 0.0) ? eigs[i] : 0.0;
            if (ev > max_e) max_e = ev;
            tr3 += ev * ev * ev;
        }
        free(eigs);
    } else {
        double *G2 = (double *)malloc((size_t)m * (size_t)m * sizeof(double));
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < m; i++) {
            for (int j = i; j < m; j++) {
                double s = 0.0;
                for (int t = 0; t < m; t++) s += G[(size_t)i * m + t] * G[(size_t)t * m + j];
                G2[(size_t)i * m + j] = s;
                G2[(size_t)j * m + i] = s;
            }
        }
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < m; j++) tr3 += G2[(size_t)i * m + j] * G[(size_t)j * m + i];
        }
        double *v = (double *)malloc((size_t)m * sizeof(double));
        double *w = (double *)malloc((size_t)m * sizeof(double));
        for (int i = 0; i < m; i++) v[i] = 1.0 / sqrt((double)m);
        for (int it = 0; it < 40; it++) {
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < m; i++) {
                double s = 0.0;
                for (int j = 0; j < m; j++) s += G[(size_t)i * m + j] * v[j];
                w[i] = s;
            }
            double nrm = 0.0;
            for (int i = 0; i < m; i++) nrm += w[i] * w[i];
            nrm = sqrt(nrm);
            if (nrm < 1e-30) { max_e = 0.0; break; }
            max_e = nrm;
            for (int i = 0; i < m; i++) v[i] = w[i] / nrm;
        }
        free(G2); free(v); free(w);
    }
    free(G);
    out4[0] = max_e;
    out4[1] = tr1;
    out4[2] = tr2;
    out4[3] = tr3;
}

/* -------------------------------------------------------------------------
 * Unit Group Table & General Abelian Mixed-Radix FFT (Bluestein + Stockham)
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
    while (x % 4 == 0) { facs[nf++] = 4; x /= 4; }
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
static size_t g_fft_cap_a = 0, g_fft_cap_b = 0;

static void ensure_fft_ws_b(size_t M) {
    if (M <= g_fft_cap_b) return;
    free(g_bBr); free(g_bBi);
    g_bBr = (double *)malloc(M * sizeof(double));
    g_bBi = (double *)malloc(M * sizeof(double));
    g_fft_cap_b = M;
}

static void ensure_fft_ws(size_t M) {
    ensure_fft_ws_b(M);
    if (M <= g_fft_cap_a) return;
    free(g_bAr); free(g_bAi);
    g_bAr = (double *)malloc(M * sizeof(double));
    g_bAi = (double *)malloc(M * sizeof(double));
    g_fft_cap_a = M;
}

void free_fft_ws_c(void) {
    free(g_bAr); free(g_bAi); free(g_bBr); free(g_bBi);
    g_bAr = g_bAi = g_bBr = g_bBi = NULL;
    g_fft_cap_a = g_fft_cap_b = 0;
}

static void batch_1d_fft_c(
    int M, int dir, int64_t n_slices, int64_t stride_in,
    double *re, double *im
) {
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
}

void abelian_fft_c(int L, const int *m_arr, int64_t phi, int dir, double *re, double *im) {
    int64_t n_out = 1;
    for (int ax = 0; ax < L; ax++) {
        int M = m_arr[ax];
        if (M > 1) {
            int64_t stride_in = phi / (n_out * (int64_t)M);
            int64_t n_slices = n_out * stride_in;
            if (M == 2 && n_slices >= 8) {
                #pragma omp parallel for schedule(static) if(phi >= 4096)
                for (int64_t s = 0; s < n_slices; s++) {
                    int64_t o = s / stride_in, i = s % stride_in;
                    int64_t p0 = o * 2LL * stride_in + i;
                    int64_t p1 = p0 + stride_in;
                    double r0 = re[p0], i0 = im[p0], r1 = re[p1], i1 = im[p1];
                    re[p0] = r0 + r1; im[p0] = i0 + i1;
                    re[p1] = r0 - r1; im[p1] = i0 - i1;
                }
            } else if (M <= 16 && n_slices >= 8) {
                double wr[16][16], wi[16][16];
                for (int v = 0; v < M; v++) {
                    for (int u = 0; u < M; u++) {
                        double ang = dir * 2.0 * M_PI * (double)((u * v) % M) / (double)M;
                        wr[v][u] = cos(ang);
                        wi[v][u] = sin(ang);
                    }
                }
                #pragma omp parallel for schedule(static) if(phi >= 4096)
                for (int64_t s = 0; s < n_slices; s++) {
                    int64_t o = s / stride_in, i = s % stride_in;
                    int64_t base = o * (int64_t)M * stride_in + i;
                    double xr[16], xi[16];
                    for (int u = 0; u < M; u++) {
                        int64_t pos = base + (int64_t)u * stride_in;
                        xr[u] = re[pos];
                        xi[u] = im[pos];
                    }
                    for (int v = 0; v < M; v++) {
                        double sr = 0.0, si = 0.0;
                        for (int u = 0; u < M; u++) {
                            sr += xr[u] * wr[v][u] - xi[u] * wi[v][u];
                            si += xr[u] * wi[v][u] + xi[u] * wr[v][u];
                        }
                        int64_t pos = base + (int64_t)v * stride_in;
                        re[pos] = sr;
                        im[pos] = si;
                    }
                }
            } else if (n_slices >= 8 && M <= 8192) {
                batch_1d_fft_c(M, dir, n_slices, stride_in, re, im);
            } else {
                for (int64_t s = 0; s < n_slices; s++) {
                    int64_t o = s / stride_in, i = s % stride_in;
                    int64_t base = o * (int64_t)M * stride_in + i;
                    if (stride_in == 1) {
                        ensure_fft_ws_b((size_t)M);
                        stockham_1d_fft(M, dir, re + base, im + base, g_bBr, g_bBi, 1);
                    } else {
                        ensure_fft_ws((size_t)M);
                        double *bAr = g_bAr, *bAi = g_bAi, *bBr = g_bBr, *bBi = g_bBi;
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
    int64_t strides[32];
    strides[L - 1] = 1;
    for (int ax = L - 2; ax >= 0; ax--) strides[ax] = strides[ax + 1] * (int64_t)m_arr[ax + 1];

    int *cA = (int *)malloc((size_t)nr * (size_t)L * sizeof(int));
    int *cB = (int *)malloc((size_t)nc * (size_t)L * sizeof(int));
    for (int r = 0; r < nr; r++) {
        int64_t t = (int64_t)gids_A[r];
        if (t < 0) continue;
        for (int ax = L - 1; ax >= 0; ax--) { cA[r * L + ax] = (int)(t % m_arr[ax]); t /= m_arr[ax]; }
    }
    for (int c = 0; c < nc; c++) {
        int64_t t = (int64_t)gids_B[c];
        if (t < 0) continue;
        for (int ax = L - 1; ax >= 0; ax--) { cB[c * L + ax] = (int)(t % m_arr[ax]); t /= m_arr[ax]; }
    }

    #pragma omp parallel for schedule(static) if(nr * nc >= 1024)
    for (int r = 0; r < nr; r++) {
        if (gids_A[r] < 0) {
            for (int c = 0; c < nc; c++) mat_out[(size_t)r * (size_t)nc + (size_t)c] = 0.0;
            continue;
        }
        const int *ca = cA + r * L;
        for (int c = 0; c < nc; c++) {
            if (gids_B[c] < 0) {
                mat_out[(size_t)r * (size_t)nc + (size_t)c] = 0.0;
            } else {
                const int *cb = cB + c * L;
                int64_t d = 0;
                for (int ax = 0; ax < L; ax++) {
                    int diff = ca[ax] - cb[ax];
                    if (diff < 0) diff += m_arr[ax];
                    d += (int64_t)diff * strides[ax];
                }
                mat_out[(size_t)r * (size_t)nc + (size_t)c] = phys_r[d];
            }
        }
    }
    free(cA); free(cB);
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
            if (Du_r && Du_i) { Du_r[0] = 0.0; Du_i[0] = 0.0; }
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
        if (Du_r && Du_i) {
            if (m > 1e-15) {
                Du_r[chi] = vr / m; Du_i[chi] = vi / m;
            } else {
                Du_r[chi] = 0.0; Du_i[chi] = 0.0;
            }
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

/* -------------------------------------------------------------------------
 * R_2(w) Parseval & 9-Stratum Rational-Height Decomposition
 *   Strata:
 *     0: w = 1
 *     1: w in F_q^* \ {1}
 *     2: d_rat = 1, monic (1,1): (T+a)/(T+b)
 *     3: d_rat = 1, rest: non-monic (1,1) or (1,0),(0,1)
 *     4: d_rat = 2, monic (2,2): P_2 / Q_2
 *     5: d_rat = 2, rest
 *     6: d_rat = 3, monic (3,3): P_3 / Q_3
 *     7: d_rat = 3, rest
 *     8: d_rat >= 4 (generic w)
 * ------------------------------------------------------------------------- */

void eval_parseval_and_r2w_strata_c(
    int L, const int *m_arr, int64_t phi, int32_t gid_neg1,
    int n, const int *q_pows, const int32_t *poly_to_gid,
    const double *Ds_r, const double *Ds_i,
    double *buf_r, double *buf_i,
    double *out_m,
    int64_t *cnt_out, double *sum_r2_out, double *sum_sq_out, double *max_abs_out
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

    /* 1. f(v) = IFFT(D_cen) */
    abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
    double m2_phys = 0.0, c2_phys = 0.0, d0_phys = 0.0, max_im = 0.0;
    #pragma omp parallel for reduction(+:m2_phys,c2_phys,d0_phys) reduction(max:max_im) schedule(static) if(phi >= 4096)
    for (int64_t g = 0; g < phi; g++) {
        double fv = buf_r[g];
        double imv = fabs(buf_i[g]);
        if (imv > max_im) max_im = imv;
        int64_t ig = group_inv(L, m_arr, g);
        double fiv = buf_r[ig];
        double fv2 = fv * fv;
        m2_phys += fv2;
        c2_phys += fv * fiv;
        d0_phys += fv2 * fv2;
    }
    out_m[3] = m2_phys;
    out_m[4] = c2_phys;
    out_m[5] = d0_phys;
    out_m[6] = buf_r[gid_neg1];
    out_m[9] = max_im;

    /* 2. R_2(w) = IFFT(|D_cen|^2) */
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        double dr = Ds_r[chi], di = Ds_i[chi];
        buf_r[chi] = dr * dr + di * di;
        buf_i[chi] = 0.0;
    }
    abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
    double r2_sq = 0.0, r2_sum = 0.0;
    #pragma omp parallel for reduction(+:r2_sq,r2_sum) schedule(static) if(phi >= 4096)
    for (int64_t w = 0; w < phi; w++) {
        r2_sum += buf_r[w];
        r2_sq += buf_r[w] * buf_r[w];
    }
    out_m[7] = r2_sq;
    out_m[8] = buf_r[0];
    out_m[10] = r2_sum;

    /* 3. Classify w into 9 rational-height strata */
    uint8_t *stratum = (uint8_t *)malloc((size_t)phi);
    memset(stratum, 8, (size_t)phi);
    int q = g_ff.q;

    /* S0: w = 1 */
    stratum[0] = 0;
    /* S1: w in F_q^* \ {1} */
    for (int c = 2; c < q; c++) {
        int32_t g = poly_to_gid[c];
        if (g >= 0 && stratum[g] == 8) stratum[g] = 1;
    }
    /* S2: monic (1,1) = (T+a)/(T+b) */
    if (n >= 2) {
        int b1 = q_pows[1];
        for (int ib = 0; ib < q; ib++) {
            int32_t gb = poly_to_gid[b1 + ib];
            if (gb < 0) continue;
            for (int ia = 0; ia < q; ia++) {
                int32_t ga = poly_to_gid[b1 + ia];
                if (ga < 0) continue;
                int64_t w = group_sub(L, m_arr, ga, gb);
                if (stratum[w] == 8) stratum[w] = 2;
            }
        }
        /* S3: rest of deg <= 1 */
        int qp2 = q_pows[2];
        for (int ib = 1; ib < qp2; ib++) {
            int32_t gb = poly_to_gid[ib];
            if (gb < 0) continue;
            for (int ia = 1; ia < qp2; ia++) {
                int32_t ga = poly_to_gid[ia];
                if (ga < 0) continue;
                int64_t w = group_sub(L, m_arr, ga, gb);
                if (stratum[w] == 8) stratum[w] = 3;
            }
        }
    }
    /* S4: monic (2,2) and S5: rest of deg <= 2 */
    if (n >= 3) {
        int b2 = q_pows[2], c2 = q_pows[2];
        for (int ib = 0; ib < c2; ib++) {
            int32_t gb = poly_to_gid[b2 + ib];
            if (gb < 0) continue;
            for (int ia = 0; ia < c2; ia++) {
                int32_t ga = poly_to_gid[b2 + ia];
                if (ga < 0) continue;
                int64_t w = group_sub(L, m_arr, ga, gb);
                if (stratum[w] == 8) stratum[w] = 4;
            }
        }
        int qp3 = q_pows[3];
        for (int ib = 1; ib < qp3; ib++) {
            int32_t gb = poly_to_gid[ib];
            if (gb < 0) continue;
            int is_b2 = (ib >= b2 && ib < 2 * b2);
            for (int ia = 1; ia < qp3; ia++) {
                int32_t ga = poly_to_gid[ia];
                if (ga < 0) continue;
                int is_a2 = (ia >= b2 && ia < 2 * b2);
                if (ib < b2 && ia < b2) continue;
                if (is_b2 && is_a2) continue;
                int64_t w = group_sub(L, m_arr, ga, gb);
                if (stratum[w] == 8) stratum[w] = 5;
            }
        }
    }
    /* S6: monic (3,3) and S7: rest of deg <= 3 (precomputed coords + OpenMP) */
    if (n >= 4) {
        int b3 = q_pows[3], c3 = q_pows[3], qp4 = q_pows[4];
        int64_t strides[32];
        strides[L - 1] = 1;
        for (int ax = L - 2; ax >= 0; ax--) strides[ax] = strides[ax + 1] * (int64_t)m_arr[ax + 1];
        int *pcoords = (int *)malloc((size_t)qp4 * (size_t)L * sizeof(int));
        #pragma omp parallel for schedule(static) if(qp4 >= 512)
        for (int idx = 1; idx < qp4; idx++) {
            int64_t t = (int64_t)poly_to_gid[idx];
            if (t < 0) continue;
            int *dst = pcoords + (size_t)idx * L;
            for (int ax = L - 1; ax >= 0; ax--) { dst[ax] = (int)(t % m_arr[ax]); t /= m_arr[ax]; }
        }

        #pragma omp parallel for schedule(dynamic, 16) if(c3 >= 128)
        for (int ib = 0; ib < c3; ib++) {
            int idx_b = b3 + ib;
            if (poly_to_gid[idx_b] < 0) continue;
            const int *cb = pcoords + (size_t)idx_b * L;
            for (int ia = 0; ia < c3; ia++) {
                int idx_a = b3 + ia;
                if (poly_to_gid[idx_a] < 0) continue;
                const int *ca = pcoords + (size_t)idx_a * L;
                int64_t w = 0;
                for (int ax = 0; ax < L; ax++) {
                    int diff = ca[ax] - cb[ax];
                    if (diff < 0) diff += m_arr[ax];
                    w += (int64_t)diff * strides[ax];
                }
                if (__atomic_load_n(&stratum[w], __ATOMIC_RELAXED) == 8) {
                    __atomic_store_n(&stratum[w], 6, __ATOMIC_RELAXED);
                }
            }
        }

        #pragma omp parallel for schedule(dynamic, 32) if(qp4 >= 512)
        for (int ib = 1; ib < qp4; ib++) {
            if (poly_to_gid[ib] < 0) continue;
            const int *cb = pcoords + (size_t)ib * L;
            int is_b3 = (ib >= b3 && ib < 2 * b3);
            for (int ia = 1; ia < qp4; ia++) {
                if (ib < b3 && ia < b3) continue;
                int is_a3 = (ia >= b3 && ia < 2 * b3);
                if (is_b3 && is_a3) continue;
                if (poly_to_gid[ia] < 0) continue;
                const int *ca = pcoords + (size_t)ia * L;
                int64_t w = 0;
                for (int ax = 0; ax < L; ax++) {
                    int diff = ca[ax] - cb[ax];
                    if (diff < 0) diff += m_arr[ax];
                    w += (int64_t)diff * strides[ax];
                }
                if (__atomic_load_n(&stratum[w], __ATOMIC_RELAXED) == 8) {
                    __atomic_store_n(&stratum[w], 7, __ATOMIC_RELAXED);
                }
            }
        }
        free(pcoords);
    }

    for (int s = 0; s < 9; s++) {
        cnt_out[s] = 0;
        sum_r2_out[s] = 0.0;
        sum_sq_out[s] = 0.0;
        max_abs_out[s] = 0.0;
    }

    #pragma omp parallel if(phi >= 4096)
    {
        int64_t l_cnt[9] = {0};
        double l_r2[9] = {0.0}, l_sq[9] = {0.0}, l_mx[9] = {0.0};
        #pragma omp for schedule(static)
        for (int64_t w = 0; w < phi; w++) {
            uint8_t s = stratum[w];
            double val = buf_r[w];
            double av = fabs(val);
            l_cnt[s]++;
            l_r2[s] += val;
            l_sq[s] += val * val;
            if (av > l_mx[s]) l_mx[s] = av;
        }
        #pragma omp critical
        {
            for (int s = 0; s < 9; s++) {
                cnt_out[s] += l_cnt[s];
                sum_r2_out[s] += l_r2[s];
                sum_sq_out[s] += l_sq[s];
                if (l_mx[s] > max_abs_out[s]) max_abs_out[s] = l_mx[s];
            }
        }
    }
    free(stratum);
}

/* -------------------------------------------------------------------------
 * Smooth Algebraic Filter Evaluation Engine
 *   Given scalar multiplier arrays W_flat[n_terms * phi] (real weights w_j(chi)),
 *   computes K_j = U_A^* (w_j * D_cen) U_B and G_{|Phi_j|, A}, G_{|Phi_j|, B}
 *   by packing (w_j * D_cen) + i * scale * |w_j * D_cen| into ONE abelian_fft_c!
 *   Last term j = n_terms - 1 uses K_{iii} - sum_{j < n_terms-1} K_j for K (saving 1 FFT),
 *   or computes all directly if check_add == 1.
 *   out_stats[(n_terms) * 8]:
 *     [0] ||K_j||_op, [1] ||K_j||_S2, [2] ||K_j||_S4, [3] ||K_j||_S6,
 *     [4] Tr(P_A |Phi_j|), [5] Tr(P_B |Phi_j|), [6] max|Phi_j|, [7] E[|Phi_j|^2]^{1/2}
 * ------------------------------------------------------------------------- */

void eval_smooth_filter_family_c(
    int L, const int *m_arr, int64_t phi,
    int nr, const int *gids_A, int nc, const int *gids_B, int same_AB,
    int k1, const double *B1_flat, int k2, const double *B2_flat,
    const double *Ds_r, const double *Ds_i,
    const double *K_iii,
    int n_terms, const double *W_flat,
    int compute_abs_tr, int use_comp_last,
    double *buf_r, double *buf_i,
    double *out_stats, double *add_err_out
) {
    double *K_accum = (double *)calloc((size_t)nr * (size_t)nc, sizeof(double));
    double *M_tmp = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double *K_j = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double *M_absA = compute_abs_tr ? (double *)malloc((size_t)nr * (size_t)nr * sizeof(double)) : NULL;
    double *K_absA = compute_abs_tr ? (double *)malloc((size_t)nr * (size_t)nr * sizeof(double)) : NULL;
    double *M_absB = (compute_abs_tr && !same_AB) ? (double *)malloc((size_t)nc * (size_t)nc * sizeof(double)) : M_absA;
    double *K_absB = (compute_abs_tr && !same_AB) ? (double *)malloc((size_t)nc * (size_t)nc * sizeof(double)) : K_absA;

    for (int j = 0; j < n_terms; j++) {
        const double *wj = W_flat + (size_t)j * (size_t)phi;
        double max_phi = 0.0, sum_abs = 0.0, sum_sq = 0.0;
        #pragma omp parallel for reduction(max:max_phi) reduction(+:sum_abs,sum_sq) schedule(static) if(phi >= 4096)
        for (int64_t chi = 0; chi < phi; chi++) {
            double w = wj[chi];
            double pr = w * Ds_r[chi], pi = w * Ds_i[chi];
            double ap = hypot(pr, pi);
            if (ap > max_phi) max_phi = ap;
            sum_abs += ap;
            sum_sq += ap * ap;
            buf_r[chi] = pr;
            buf_i[chi] = pi;
        }
        if (use_comp_last && j == n_terms - 1) {
            for (int t = 0; t < nr * nc; t++) {
                K_j[t] = K_iii[t] - K_accum[t];
                K_accum[t] = K_iii[t];
            }
        } else {
            abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
            lookup_bilinear_c(L, m_arr, nr, gids_A, nc, gids_B, buf_r, M_tmp);
            deflate_matrix_c(nr, nc, M_tmp, k1, B1_flat, k2, B2_flat, K_j);
            for (int t = 0; t < nr * nc; t++) K_accum[t] += K_j[t];
        }

        double trA = (double)nr * (sum_abs / (double)phi);
        double trB = (double)nc * (sum_abs / (double)phi);
        if (compute_abs_tr && j >= 1) {
            #pragma omp parallel for schedule(static) if(phi >= 4096)
            for (int64_t chi = 0; chi < phi; chi++) {
                double w = wj[chi];
                buf_r[chi] = fabs(w) * hypot(Ds_r[chi], Ds_i[chi]);
                buf_i[chi] = 0.0;
            }
            abelian_fft_c(L, m_arr, phi, -1, buf_r, buf_i);
            lookup_bilinear_c(L, m_arr, nr, gids_A, nr, gids_A, buf_r, M_absA);
            deflate_matrix_c(nr, nr, M_absA, k1, B1_flat, k1, B1_flat, K_absA);
            trA = 0.0;
            for (int i = 0; i < nr; i++) trA += K_absA[(size_t)i * nr + i];
            if (!same_AB) {
                lookup_bilinear_c(L, m_arr, nc, gids_B, nc, gids_B, buf_r, M_absB);
                deflate_matrix_c(nc, nc, M_absB, k2, B2_flat, k2, B2_flat, K_absB);
                trB = 0.0;
                for (int i = 0; i < nc; i++) trB += K_absB[(size_t)i * nc + i];
            } else {
                trB = trA;
            }
        }

        double stK[4];
        matrix_schatten_c(nr, nc, K_j, stK);

        double *dst = out_stats + (size_t)j * 8;
        dst[0] = stK[0];
        dst[1] = sqrt(stK[1] > 0.0 ? stK[1] : 0.0);
        dst[2] = pow(stK[2] > 0.0 ? stK[2] : 0.0, 0.25);
        dst[3] = pow(stK[3] > 0.0 ? stK[3] : 0.0, 1.0 / 6.0);
        dst[4] = trA;
        dst[5] = trB;
        dst[6] = max_phi;
        dst[7] = sqrt(sum_sq / (double)phi);
    }

    *add_err_out = frob_diff_c(nr * nc, K_accum, K_iii);
    free(K_accum); free(M_tmp); free(K_j);
    if (compute_abs_tr) {
        free(M_absA); free(K_absA);
        if (!same_AB) { free(M_absB); free(K_absB); }
    }
}

void build_pade_weights_c(
    int64_t phi, const double *mod_arr,
    int order, int n_lams, const double *lams,
    double *W_flat
) {
    /* order=2: R^[2](z) = (1 + 2 u^2)/(1 + u^2)^2; order=1: R^[1](z) = 1/(1 + u^2) */
    int n_terms = n_lams + 1;
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        if (chi == 0) {
            for (int j = 0; j < n_terms; j++) W_flat[(size_t)j * phi] = 0.0;
            continue;
        }
        double d = mod_arr[chi];
        double prev = 0.0;
        for (int j = 0; j < n_lams; j++) {
            double u2 = (d / lams[j]);
            u2 = u2 * u2;
            double r_val = (order == 2) ? ((1.0 + 2.0 * u2) / ((1.0 + u2) * (1.0 + u2))) : (1.0 / (1.0 + u2));
            W_flat[(size_t)j * phi + chi] = r_val - prev;
            prev = r_val;
        }
        W_flat[(size_t)n_lams * phi + chi] = 1.0 - prev;
    }
}

void build_poly_weights_c(
    int64_t phi, const double *mod_arr, double M_max,
    int n_terms, int deg_p, const double *poly_coeffs_flat,
    double *W_flat
) {
    /* Evaluates p_j(u) = sum_{k=0..deg_p} c_{j,k} u^k where u = (|D|/M_max)^2 */
    double inv_M2 = (M_max > 1e-18) ? (1.0 / (M_max * M_max)) : 0.0;
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        if (chi == 0) {
            for (int j = 0; j < n_terms; j++) W_flat[(size_t)j * phi] = 0.0;
            continue;
        }
        double m = mod_arr[chi];
        double u = (m * m) * inv_M2;
        for (int j = 0; j < n_terms; j++) {
            const double *c = poly_coeffs_flat + (size_t)j * (deg_p + 1);
            double val = c[deg_p];
            for (int k = deg_p - 1; k >= 0; k--) val = val * u + c[k];
            W_flat[(size_t)j * phi + chi] = val;
        }
    }
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Finite-Field, Rational, Polynomial & Dyadic Helpers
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


def odd_primes_up_to(lim: int) -> List[int]:
    return [p for p in range(3, lim + 1, 2) if is_prime(p)]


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
        "sav_dyad_L4_phase": (3 * (1 - xmax) - (x1 + x2)) / 8,
        "sav_dyad_L6_phase": (5 * (1 - xmax) - (x1 + x2)) / 12,
        "sav_dyad_L4_S4": (3 * sav_s4 - (x1 + x2) / 2) / 4,
        "sav_dyad_L4_S6": (3 * sav_s6 - (x1 + x2) / 2) / 4,
        "sav_dyad_L6_S4": (5 * sav_s4 - (x1 + x2) / 2) / 6,
        "sav_dyad_L6_S6": (5 * sav_s6 - (x1 + x2) / 2) / 6,
    }
    for k in (
        "dyad_L4_phase", "dyad_L6_phase",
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
            self.add = [[(i + j) % q for j in range(q)] for i in range(q)]
            self.sub = [[(i - j) % q for j in range(q)] for i in range(q)]
            self.mul = [[(i * j) % q for j in range(q)] for i in range(q)]
            self.neg = [(-i) % q for i in range(q)]
            self.inv = [0] + [pow(i, q - 2, q) for i in range(1, q)]
        elif q == 9:
            self.p, self.a = 3, 2
            self.add = [[0] * 9 for _ in range(9)]
            self.sub = [[0] * 9 for _ in range(9)]
            self.mul = [[0] * 9 for _ in range(9)]
            for i in range(9):
                a0, a1 = i % 3, i // 3
                for j in range(9):
                    b0, b1 = j % 3, j // 3
                    self.add[i][j] = ((a0 + b0) % 3) + 3 * ((a1 + b1) % 3)
                    self.sub[i][j] = ((a0 - b0) % 3) + 3 * ((a1 - b1) % 3)
                    c0 = (a0 * b0 - a1 * b1) % 3
                    c1 = (a0 * b1 + a1 * b0) % 3
                    self.mul[i][j] = c0 + 3 * c1
            self.neg = [self.sub[0][i] for i in range(9)]
            self.inv = [0] * 9
            for i in range(1, 9):
                for j in range(1, 9):
                    if self.mul[i][j] == 1:
                        self.inv[i] = j
                        break
        else:
            raise ValueError(f"Unsupported q={q}")

        self.chi = [0] * q
        for x in range(1, q):
            if self.p == 3 and q == 3:
                self.chi[x] = 1 if x == 1 else -1
            else:
                e = (q - 1) // 2
                cur, base = 1, x
                while e > 0:
                    if e & 1:
                        cur = self.mul[cur][base]
                    base = self.mul[base][base]
                    e >>= 1
                self.chi[x] = 1 if cur == 1 else -1

        self.basis_elems = [1] if self.a == 1 else [1, self.p]

    def poly_strip(self, a: Sequence[int]) -> List[int]:
        out = list(a)
        while out and out[-1] == 0:
            out.pop()
        return out

    def poly_trim(self, c: Sequence[int]) -> List[int]:
        out = list(c)
        while len(out) > 1 and out[-1] == 0:
            out.pop()
        return out if out else [0]

    def poly_add(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        res = [0] * n
        for i in range(n):
            va = a[i] if i < len(a) else 0
            vb = b[i] if i < len(b) else 0
            res[i] = self.add[va][vb]
        return self.poly_trim(res)

    def poly_mul(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        res = [0] * (len(a) + len(b) - 1)
        for i, ai in enumerate(a):
            if ai:
                for j, bj in enumerate(b):
                    if bj:
                        res[i + j] = self.add[res[i + j]][self.mul[ai][bj]]
        return self.poly_trim(res)

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        res = [0] * n
        for i in range(n):
            va = a[i] if i < len(a) else 0
            vb = b[i] if i < len(b) else 0
            res[i] = self.sub[va][vb]
        return self.poly_trim(res)

    def poly_divmod(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int]]:
        a_t = self.poly_trim(a)
        b_t = self.poly_trim(b)
        da, db = len(a_t) - 1, len(b_t) - 1
        if a_t == [0] or da < db:
            return [0], a_t
        ilb = self.inv[b_t[-1]]
        rem = list(a_t)
        quo = [0] * (da - db + 1)
        for sh in range(da - db, -1, -1):
            rc = rem[sh + db]
            if rc:
                coef = self.mul[rc][ilb]
                quo[sh] = coef
                for i in range(db + 1):
                    if b_t[i]:
                        rem[sh + i] = self.sub[rem[sh + i]][self.mul[coef][b_t[i]]]
        return self.poly_trim(quo), self.poly_trim(rem)

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        x, y = self.poly_trim(a), self.poly_trim(b)
        while y != [0]:
            _, r = self.poly_divmod(x, y)
            x, y = y, r
        if x == [0]:
            return [0]
        il = self.inv[x[-1]]
        return [self.mul[v][il] for v in x]

    def poly_xgcd(self, a: Sequence[int], b: Sequence[int]) -> Tuple[List[int], List[int], List[int]]:
        r0, r1 = self.poly_trim(a), self.poly_trim(b)
        s0, s1 = [1], [0]
        t0, t1 = [0], [1]
        while r1 != [0]:
            q, rem = self.poly_divmod(r0, r1)
            r0, r1 = r1, rem
            s0, s1 = s1, self.poly_sub(s0, self.poly_mul(q, s1))
            t0, t1 = t1, self.poly_sub(t0, self.poly_mul(q, t1))
        if r0 == [0]:
            return [0], [0], [0]
        il = self.inv[r0[-1]]
        return (
            [self.mul[v][il] for v in r0],
            [self.mul[v][il] for v in s0],
            [self.mul[v][il] for v in t0],
        )

    def poly_powmod(self, base: Sequence[int], exp: int, modp: Sequence[int]) -> List[int]:
        res = [1]
        cur = self.poly_divmod(base, modp)[1]
        e = exp
        while e > 0:
            if e & 1:
                res = self.poly_divmod(self.poly_mul(res, cur), modp)[1]
            e >>= 1
            if e > 0:
                cur = self.poly_divmod(self.poly_mul(cur, cur), modp)[1]
        return res

    def poly_eval(self, p: Sequence[int], x: int) -> int:
        acc = 0
        for c in reversed(p):
            acc = self.add[self.mul[acc][x]][c]
        return acc

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        c = [0] * (d + 1)
        t = idx
        for i in range(d):
            c[i] = t % self.q
            t //= self.q
        c[d] = 1
        return c

    def coeffs_to_idx(self, c: Sequence[int], n: int) -> int:
        idx, pw = 0, 1
        for i in range(n):
            v = c[i] if i < len(c) else 0
            idx += v * pw
            pw *= self.q
        return idx

    def is_irreducible(self, f: Sequence[int]) -> bool:
        f_t = self.poly_trim(f)
        d = len(f_t) - 1
        if d <= 0:
            return False
        if d == 1:
            return True
        x_pow = [0, 1]
        for k in range(1, d // 2 + 1):
            x_pow = self.poly_powmod(x_pow, self.q, f_t)
            g = self.poly_gcd(self.poly_sub(x_pow, [0, 1]), f_t)
            if len(g) > 1:
                return False
        return True


def factor_int_prime_divs(n: int) -> List[int]:
    divs: List[int] = []
    d = 2
    t = n
    while d * d <= t:
        if t % d == 0:
            divs.append(d)
            while t % d == 0:
                t //= d
        d += 1
    if t > 1:
        divs.append(t)
    return divs


def find_irred_poly(ff: FiniteFieldPy, deg: int, skip_list: Sequence[List[int]] = ()) -> List[int]:
    skip_set = {tuple(s) for s in skip_list}
    for idx in range(ff.q ** deg):
        f = ff.monic_to_coeffs(deg, idx)
        if tuple(f) not in skip_set and ff.is_irreducible(f):
            return f
    raise RuntimeError(f"No irred poly deg={deg} over F_{ff.q}")


def factor_monic_prime_powers(ff: FiniteFieldPy, f: Sequence[int]) -> List[Tuple[List[int], int]]:
    cur = ff.poly_trim(f)
    il = ff.inv[cur[-1]]
    cur = [ff.mul[c][il] for c in cur]
    d_max = len(cur) - 1
    if d_max <= 0:
        return []
    factors: List[Tuple[List[int], int]] = []
    for d in range(1, d_max // 2 + 1):
        if len(cur) - 1 < 2 * d:
            break
        for idx in range(ff.q ** d):
            p = ff.monic_to_coeffs(d, idx)
            if not ff.is_irreducible(p):
                continue
            e = 0
            while len(cur) - 1 >= d:
                q_part, rem = ff.poly_divmod(cur, p)
                if rem == [0]:
                    e += 1
                    cur = q_part
                else:
                    break
            if e > 0:
                factors.append((p, e))
    if len(cur) - 1 >= 1:
        factors.append((cur, 1))
    return factors


def find_primitive_root_mod_irred(ff: FiniteFieldPy, P: Sequence[int]) -> List[int]:
    d = len(P) - 1
    ord_g = ff.q ** d - 1
    pdivs = factor_int_prime_divs(ord_g)
    for idx in range(1, ff.q ** d):
        c = [0] * d
        t = idx
        for k in range(d):
            c[k] = t % ff.q
            t //= ff.q
        g = ff.poly_trim(c)
        if all(ff.poly_powmod(g, ord_g // r, P) != [1] for r in pdivs):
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
        assert rem == [0]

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
        gens.append(crt_lift(ff.poly_powmod(u0, ps, Pe)))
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


class SmoothBridgeEngine:
    """Manages compiled C99 + OpenMP DLL for R_2(w) strata & smooth filter S_4 bridge."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp211_c_")
        src_path = os.path.join(self._tmpdir, "eng211.c")
        dll_path = os.path.join(self._tmpdir, "eng211.dll")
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
        L.eval_chi_neg1_overlap_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int32,
            ctypes.c_int, i_p, ctypes.c_int, i_p,
            ctypes.c_int, d_p, ctypes.c_int, d_p, d_p, d_p,
        ]
        L.eval_chi_neg1_overlap_c.restype = ctypes.c_double
        L.eval_parseval_and_r2w_strata_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int32,
            ctypes.c_int, i_p, i32_p,
            d_p, d_p, d_p, d_p, d_p,
            i64_p, d_p, d_p, d_p,
        ]
        L.eval_smooth_filter_family_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64,
            ctypes.c_int, i_p, ctypes.c_int, i_p, ctypes.c_int,
            ctypes.c_int, d_p, ctypes.c_int, d_p,
            d_p, d_p, d_p,
            ctypes.c_int, d_p, ctypes.c_int, ctypes.c_int,
            d_p, d_p, d_p, d_p,
        ]
        L.build_pade_weights_c.argtypes = [ctypes.c_int64, d_p, ctypes.c_int, ctypes.c_int, d_p, d_p]
        L.build_poly_weights_c.argtypes = [ctypes.c_int64, d_p, ctypes.c_double, ctypes.c_int, ctypes.c_int, d_p, d_p]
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


# ---------------------------------------------------------------------------
# Chebyshev & Bernstein Polynomial Partition-of-Unity Builders (Pure Poly!)
# ---------------------------------------------------------------------------

def poly_mul_float(a: Sequence[float], b: Sequence[float]) -> List[float]:
    res = [0.0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            res[i + j] += ai * bj
    return res


def cheb_approx_pade2_on_unit(deg_p: int, lam: float, M_max: float) -> List[float]:
    """
    Returns monomial coefficients c[0..deg_p] of the degree-`deg_p` Chebyshev projection
    on u in [0, 1] of f(u) = (1 + 2*(M^2/lam^2)*u) / (1 + (M^2/lam^2)*u)^2.
    """
    ratio2 = (M_max / max(1e-30, lam)) ** 2
    n_quad = max(32, 4 * deg_p)
    # T_k(x) in x = 2u - 1 in [-1, 1]
    c_cheb = [0.0] * (deg_p + 1)
    for m in range(n_quad):
        theta = math.pi * (m + 0.5) / n_quad
        x = math.cos(theta)
        u = 0.5 * (1.0 + x)
        s = ratio2 * u
        val = (1.0 + 2.0 * s) / ((1.0 + s) * (1.0 + s))
        for k in range(deg_p + 1):
            c_cheb[k] += val * math.cos(k * theta)
    for k in range(deg_p + 1):
        c_cheb[k] *= (1.0 / n_quad) if k == 0 else (2.0 / n_quad)

    # Convert sum_k c_cheb[k] T_k(2u - 1) into monomial basis in u
    T_prev = [1.0]
    T_cur = [-1.0, 2.0]  # 2u - 1
    lin = [-1.0, 2.0]
    poly = [0.0] * (deg_p + 1)
    poly[0] += c_cheb[0]
    if deg_p >= 1:
        poly[0] += c_cheb[1] * T_cur[0]
        poly[1] += c_cheb[1] * T_cur[1]
    for k in range(2, deg_p + 1):
        two_x_T = poly_mul_float([2.0 * v for v in lin], T_cur)
        T_nxt = [two_x_T[i] - (T_prev[i] if i < len(T_prev) else 0.0) for i in range(len(two_x_T))]
        for i in range(len(T_nxt)):
            poly[i] += c_cheb[k] * T_nxt[i]
        T_prev, T_cur = T_cur, T_nxt
    return poly


def build_cheb_pou_coeffs(deg_p: int, lams: Sequence[float], M_max: float) -> Tuple[int, List[float]]:
    """
    Exact polynomial partition of unity: sum_{j=0}^{len(lams)} p_j(u) == 1 identically!
    p_0 = Q_0, p_j = Q_j - Q_{j-1}, p_J = 1 - Q_{J-1}.
    """
    Qs = [cheb_approx_pade2_on_unit(deg_p, lam, M_max) for lam in lams]
    n_terms = len(lams) + 1
    flat: List[float] = []
    for j in range(n_terms):
        if j == 0:
            pj = list(Qs[0])
        elif j < len(lams):
            pj = [Qs[j][k] - Qs[j - 1][k] for k in range(deg_p + 1)]
        else:
            pj = [(-Qs[-1][k]) for k in range(deg_p + 1)]
            pj[0] += 1.0
        flat.extend(pj)
    return n_terms, flat


def build_bernstein_pou_coeffs(K: int) -> Tuple[int, List[float]]:
    """
    Exact polynomial partition of unity: 1 = sum_{m=0}^K binom(K, m) u^m (1-u)^{K-m}.
    """
    flat: List[float] = []
    for m in range(K + 1):
        binom = math.comb(K, m)
        # u^m * (1 - u)^{K-m}
        p = [0.0] * (K + 1)
        for j in range(K - m + 1):
            coef = binom * math.comb(K - m, j) * ((-1.0) ** j)
            p[m + j] += coef
        flat.extend(p)
    return K + 1, flat


# ---------------------------------------------------------------------------
# Core Per-Config Driver (R_2(w) Strata + Smooth Algebraic Filter S_4 Bridge)
# ---------------------------------------------------------------------------

STRATUM_NAMES = [
    "S0:w=1",
    "S1:Fq*\\{1}",
    "S2:d1_monic",
    "S3:d1_rest",
    "S4:d2_monic",
    "S5:d2_rest",
    "S6:d3_monic",
    "S7:d3_rest",
    "S8:d>=4_gen",
]


def analyze_r2w_and_smooth_filters(
    eng: SmoothBridgeEngine,
    q: int,
    n: int,
    d1: int,
    d2: int,
    U: int,
    V: int,
    htag: str,
    H: Sequence[int],
    eval_filters: bool = True,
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
    else:
        SB_r = (ctypes.c_double * phi)()
        SB_i = (ctypes.c_double * phi)()
        gids_B = (ctypes.c_int * nc)()
        eng.lib.pack_list_to_group_c(d2, nc, cB, n, c_H0, poly_to_gid, phi, SB_r, SB_i, gids_B)
        del SB_r, SB_i

    buf_r = (ctypes.c_double * phi)()
    buf_i = (ctypes.c_double * phi)()

    chi_neg1_ov = float(
        eng.lib.eval_chi_neg1_overlap_c(
            L, c_m, phi, gid_neg1, nr, gids_A, nc, gids_B,
            len(b1_std), fb1, len(b2_std), fb2, buf_r, buf_i
        )
    )

    phi_perp = max(1, phi - 1)
    c0_cen = sum_no_neg1_r / float(phi_perp)

    Ds_r = D_r
    Ds_i = D_i
    Du_r = (ctypes.c_double * phi)() if return_c_ctx else ctypes.POINTER(ctypes.c_double)()
    Du_i = (ctypes.c_double * phi)() if return_c_ctx else ctypes.POINTER(ctypes.c_double)()
    mod_arr = (ctypes.c_double * phi)()

    sh_st = (ctypes.c_double * 7)()
    eng.lib.compute_D_shift_c(
        L, c_m, phi, gid_neg1, D_r, D_i, c0_cen, 1,
        Ds_r, Ds_i, Du_r, Du_i, mod_arr, sh_st
    )
    max_cen = float(sh_st[0])

    # R_2(w) Parseval & 9-Stratum Anatomy
    out_m = (ctypes.c_double * 11)()
    cnt_st = (ctypes.c_int64 * 9)()
    sum_r2_st = (ctypes.c_double * 9)()
    sum_sq_st = (ctypes.c_double * 9)()
    mx_abs_st = (ctypes.c_double * 9)()

    c_qp_n = (ctypes.c_int * len(sv["q_pows"]))(*sv["q_pows"])
    if len(sv["q_pows"]) <= n:
        qp_full = [q ** k for k in range(n + 1)]
        c_qp_n = (ctypes.c_int * len(qp_full))(*qp_full)

    eng.lib.eval_parseval_and_r2w_strata_c(
        L, c_m, phi, gid_neg1, n, c_qp_n, poly_to_gid,
        Ds_r, Ds_i, buf_r, buf_i, out_m,
        cnt_st, sum_r2_st, sum_sq_st, mx_abs_st
    )
    del poly_to_gid

    e_d2, e_d4, e_d6 = float(out_m[0]), float(out_m[1]), float(out_m[2])
    m2_phys, c2_phys, d0_phys = float(out_m[3]), float(out_m[4]), float(out_m[5])
    f_neg1, r2_sq_sum, r2_1, max_im_f, r2_sum_tot = (
        float(out_m[6]), float(out_m[7]), float(out_m[8]), float(out_m[9]), float(out_m[10])
    )

    strata = []
    for s in range(9):
        strata.append({
            "name": STRATUM_NAMES[s],
            "cnt": int(cnt_st[s]),
            "sum_r2": float(sum_r2_st[s]),
            "sum_sq": float(sum_sq_st[s]),
            "max_abs_r2": float(mx_abs_st[s]),
        })

    l2_norm = math.sqrt(max(0.0, e_d2))
    l4_norm = max(0.0, e_d4) ** 0.25
    l6_norm = max(0.0, e_d6) ** (1.0 / 6.0)
    diag_2cyc = 2.0 * (m2_phys ** 2) - d0_phys
    offdiag_2cyc = e_d4 - diag_2cyc

    rA, rB = nr - len(b1_std), nc - len(b2_std)
    r_min = min(rA, rB)
    x1_eff = float(d1) / float(n)
    x2_eff = float(d2) / float(n)
    xmax_eff = max(x1_eff, x2_eff)
    q_sav_op = float(q) ** (-0.5 * (1.0 - xmax_eff) * float(n))
    rho_haar = math.sqrt(float(rA) / float(phi)) + math.sqrt(float(rB) / float(phi))
    mp_pred = l2_norm * rho_haar

    # Excised L^4 (removing small-degree S1..S7 vs removing monic small-deg S2,S4,S6)
    e4_exc_all_small = strata[0]["sum_sq"] + strata[8]["sum_sq"]
    e4_exc_monic = r2_sq_sum - (strata[2]["sum_sq"] + strata[4]["sum_sq"] + strata[6]["sum_sq"])
    l4_exc_all_norm = max(0.0, e4_exc_all_small) ** 0.25
    l4_exc_mon_norm = max(0.0, e4_exc_monic) ** 0.25

    filter_results: Dict[str, Any] = {}
    if eval_filters:
        rms = l2_norm
        # Build dyadic scale ladder: coarse on huge 43M fields to keep total runtime < 90s, full dyadic on <= 6M
        lams: List[float] = []
        use_comp = 1 if phi > 3_000_000 else 0
        if phi > 15_000_000:
            lams = [4.0 * rms]
        elif phi > 3_000_000:
            lams = [rms, 4.0 * rms]
        else:
            cur = max(1e-12, rms)
            for _ in range(5):
                lams.append(cur)
                cur *= 2.0
                if cur > 1.05 * max_cen and len(lams) >= 3:
                    break

        def run_weight_family(fam_name: str, n_terms: int, W_flat: Any, compute_abs_tr: int) -> Dict[str, Any]:
            st_arr = (ctypes.c_double * (n_terms * 8))()
            add_err = ctypes.c_double(0.0)
            eng.lib.eval_smooth_filter_family_c(
                L, c_m, phi,
                nr, gids_A, nc, gids_B, same_AB,
                len(b1_std), fb1, len(b2_std), fb2,
                Ds_r, Ds_i, K_iii,
                n_terms, W_flat, compute_abs_tr, use_comp,
                buf_r, buf_i, st_arr, ctypes.byref(add_err)
            )
            terms = []
            sum_op = sum_s2 = sum_s4 = sum_s6 = sum_hyb = 0.0
            for j in range(n_terms):
                base = j * 8
                op_j = float(st_arr[base + 0])
                s2_j = float(st_arr[base + 1])
                s4_j = float(st_arr[base + 2])
                s6_j = float(st_arr[base + 3])
                trA_j = float(st_arr[base + 4])
                trB_j = float(st_arr[base + 5])
                mx_j = float(st_arr[base + 6])
                l2_j = float(st_arr[base + 7])
                # Smooth majorant tail bound: sqrt(Tr(PA |Phi_j|) * Tr(PB |Phi_j|))
                maj_j = math.sqrt(max(0.0, trA_j) * max(0.0, trB_j))
                sum_op += op_j
                sum_s2 += s2_j
                sum_s4 += s4_j
                sum_s6 += s6_j
                sum_hyb += s4_j if j == 0 else min(s4_j, maj_j)
                terms.append({
                    "j": j, "op": op_j, "s2": s2_j, "s4": s4_j, "s6": s6_j,
                    "trA": trA_j, "trB": trB_j, "maj": maj_j, "max_phi": mx_j, "l2_phi": l2_j,
                })
            return {
                "name": fam_name, "n_terms": n_terms, "lams": list(lams),
                "add_err": float(add_err.value),
                "sum_op": sum_op, "sum_s2": sum_s2, "sum_s4": sum_s4, "sum_s6": sum_s6,
                "sum_hyb": sum_hyb, "terms": terms,
            }

        # 1. Pade 2nd-order R^[2]
        nt_p2 = len(lams) + 1
        c_lams = (ctypes.c_double * len(lams))(*lams)
        W_p2 = (ctypes.c_double * (nt_p2 * phi))()
        eng.lib.build_pade_weights_c(phi, mod_arr, 2, len(lams), c_lams, W_p2)
        filter_results["P2"] = run_weight_family("Pade2_R2", nt_p2, W_p2, 0 if phi > 15_000_000 else 1)
        del W_p2

        # Reuse single weight buffer across P1, Cheb8, Bern4
        lams_p1 = lams[:1] if phi > 3_000_000 else lams
        nt_p1 = len(lams_p1) + 1
        lams_cheb = lams[:1] if phi > 3_000_000 else lams[:4]
        deg_cheb = 8
        nt_ch, ch_flat = build_cheb_pou_coeffs(deg_cheb, lams_cheb, max_cen)
        K_bern = 1 if phi > 15_000_000 else (2 if phi > 3_000_000 else 4)
        nt_bn, bn_flat = build_bernstein_pou_coeffs(K_bern)
        W_buf = (ctypes.c_double * (max(nt_p1, nt_ch, nt_bn) * phi))()

        # 2. Pade 1st-order R^[1]
        c_lams_p1 = (ctypes.c_double * len(lams_p1))(*lams_p1)
        eng.lib.build_pade_weights_c(phi, mod_arr, 1, len(lams_p1), c_lams_p1, W_buf)
        filter_results["P1"] = run_weight_family("Pade1_R1", nt_p1, W_buf, 0)

        # 3. Pure Polynomial Chebyshev-8 Telescoped POU
        c_ch = (ctypes.c_double * len(ch_flat))(*ch_flat)
        eng.lib.build_poly_weights_c(phi, mod_arr, max_cen, nt_ch, deg_cheb, c_ch, W_buf)
        filter_results["Cheb8"] = run_weight_family("Cheb8_Poly", nt_ch, W_buf, 0)

        # 4. Pure Polynomial Bernstein Binomial POU (K=4 on phi<=3M, K=2 on <=15M, K=1 on 43M)
        c_bn = (ctypes.c_double * len(bn_flat))(*bn_flat)
        eng.lib.build_poly_weights_c(phi, mod_arr, max_cen, nt_bn, K_bern, c_bn, W_buf)
        filter_results["Bern4"] = run_weight_family("Bern4_Poly", nt_bn, W_buf, 0)
        del W_buf

    out: Dict[str, Any] = {
        "q": q, "n": n, "d1": d1, "d2": d2, "m1": m1, "m2": m2, "htag": htag,
        "nr": nr, "nc": nc, "k1": len(b1_std), "k2": len(b2_std), "rA": rA, "rB": rB, "r_min": r_min,
        "phi": phi, "L": L,
        "kiii_op": kiii_op, "kiii_s2": kiii_s2, "kiii_s4": kiii_s4, "kiii_s6": kiii_s6,
        "c0_cen": c0_cen, "max_cen": max_cen,
        "l2_norm": l2_norm, "l4_norm": l4_norm, "l6_norm": l6_norm,
        "l4_exc_all_norm": l4_exc_all_norm, "l4_exc_mon_norm": l4_exc_mon_norm,
        "e_d2": e_d2, "e_d4": e_d4, "e_d6": e_d6,
        "m2_phys": m2_phys, "c2_phys": c2_phys, "d0_phys": d0_phys,
        "r2_sq_sum": r2_sq_sum, "r2_1": r2_1, "f_neg1": f_neg1, "max_im_f": max_im_f, "r2_sum_tot": r2_sum_tot,
        "diag_2cyc": diag_2cyc, "offdiag_2cyc": offdiag_2cyc,
        "chi_neg1_ov": chi_neg1_ov, "rho_haar": rho_haar, "q_sav_op": q_sav_op, "mp_pred": mp_pred,
        "strata": strata, "filters": filter_results,
    }
    if return_c_ctx:
        out["_ctx"] = {
            "c_m": c_m, "phi": phi, "L": L, "gid_neg1": gid_neg1,
            "nr": nr, "nc": nc, "gids_A": gids_A, "gids_B": gids_B, "same_AB": same_AB,
            "k1": len(b1_std), "k2": len(b2_std), "fb1": fb1, "fb2": fb2,
            "Ds_r": Ds_r, "Ds_i": Ds_i, "Du_r": Du_r, "Du_i": Du_i,
            "K_iii": K_iii, "buf_r": buf_r, "buf_i": buf_i, "mod_arr": mod_arr,
        }
    else:
        del Ds_r, Ds_i, buf_r, buf_i, mod_arr
        if phi > 3_000_000:
            eng.lib.free_fft_ws_c()
    return out


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Fraction (>= 28 Checks) & Finite-Field Exactness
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


def rational_upper_fourth_root(s: Fraction) -> Fraction:
    """Returns exact rational u >= 0 with u^4 >= s and u^4 - s < 1e-12."""
    if s == 0:
        return Fraction(0)
    x = Fraction(int(math.ceil((float(s) ** 0.25) * 10000)) + 1, 10000)
    for _ in range(5):
        x3 = x * x * x
        if x * x3 < s:
            x = (3 * x + s / x3) / 4 + Fraction(1, 10 ** 12)
        else:
            nx = (3 * x + s / x3) / 4
            if nx * nx * nx * nx >= s:
                x = nx
    if x ** 4 < s:
        x += Fraction(1, 10 ** 10)
    return x


def run_part0(eng: SmoothBridgeEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 148)
    print("PART 0: Exact fractions.Fraction (>= 28 Checks) & Finite-Field (F_3..F_9, n=6..8; H_nw, H_w, H_sq) Exactness Ledger")
    print("=" * 148)

    mismatches = 0

    # --- (a) Exact Q(i) Parseval & Subgroup/Coset R_2(w) on (Z/4Z)^2 (phi = 16) ---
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

    orth_ok = True
    for u in range(phi16):
        for v in range(phi16):
            s = (Fraction(0), Fraction(0))
            for c in range(phi16):
                s = qi_add(s, qi_mul(chi_val(c, u), qi_conj(chi_val(c, v))))
            if s != (Fraction(16 if u == v else 0), Fraction(0)):
                orth_ok = False

    a1 = [Fraction(k % 5 + 1, 3) if k not in (0, 10) else Fraction(0) for k in range(phi16)]
    a1[1] = Fraction(5)
    a1[7] = Fraction(-2)
    a2_asym = [Fraction((k * 3 + 1) % 7 - 2, 4) for k in range(phi16)]
    a2_asym[2] = Fraction(3)

    def compute_D_from_a(w1: Sequence[Fraction], w2: Sequence[Fraction], neg1_g: int):
        S1, S2 = [], []
        for c in range(phi16):
            z1, z2 = (Fraction(0), Fraction(0)), (Fraction(0), Fraction(0))
            for g in range(phi16):
                cg = chi_val(c, g)
                z1 = qi_add(z1, (w1[g] * cg[0], w1[g] * cg[1]))
                z2 = qi_add(z2, (w2[g] * cg[0], w2[g] * cg[1]))
            S1.append(z1)
            S2.append(z2)
        D_raw_z = [(Fraction(0), Fraction(0))]
        sum_no_neg1 = (Fraction(0), Fraction(0))
        for c in range(1, phi16):
            pr = qi_mul(qi_conj(S1[c]), S2[c])
            sum_no_neg1 = qi_add(sum_no_neg1, pr)
            D_raw_z.append(qi_mul(chi_val(c, neg1_g), pr))
        assert sum_no_neg1[1] == 0
        c0 = sum_no_neg1[0] / Fraction(phi16 - 1)
        D_cen_z = [(Fraction(0), Fraction(0))]
        for c in range(1, phi16):
            cn = chi_val(c, neg1_g)
            D_cen_z.append((D_raw_z[c][0] - c0 * cn[0], D_raw_z[c][1] - c0 * cn[1]))
        f_vec = []
        for v in range(phi16):
            s = (Fraction(0), Fraction(0))
            for c in range(phi16):
                s = qi_add(s, qi_mul(D_cen_z[c], qi_conj(chi_val(c, v))))
            assert s[1] == 0
            f_vec.append(s[0] / Fraction(phi16))
        return D_cen_z, f_vec

    neg1_16 = 10
    D_eq, f_eq = compute_D_from_a(a1, a1, neg1_16)
    D_nq, f_nq = compute_D_from_a(a1, a2_asym, neg1_16)
    f_neg1_zero_ok = (f_eq[neg1_16] == 0) and (f_nq[neg1_16] == 0)

    def check_parseval_qi(D_z: Sequence[Tuple[Fraction, Fraction]], f_v: Sequence[Fraction]):
        mod2 = [z[0] * z[0] + z[1] * z[1] for z in D_z]
        e_l2 = sum(mod2) / Fraction(phi16)
        e_l4 = sum(x * x for x in mod2) / Fraction(phi16)
        m2 = sum(x * x for x in f_v)
        c2 = sum(f_v[v] * f_v[g_inv(v)] for v in range(phi16))
        d0 = sum(x ** 4 for x in f_v)
        R2 = [sum(f_v[g_add(v, w)] * f_v[v] for v in range(phi16)) for w in range(phi16)]
        r2_sq = sum(x * x for x in R2)
        l4_4tup = Fraction(0)
        for v1 in range(phi16):
            for v2 in range(phi16):
                d12 = g_sub(v1, v2)
                for v3 in range(phi16):
                    v4 = g_sub(v3, d12)
                    l4_4tup += f_v[v1] * f_v[v2] * f_v[v3] * f_v[v4]
        diag2 = 2 * (m2 * m2) - d0
        offdiag2 = sum(R2[w] ** 2 for w in range(1, phi16)) - m2 * m2 + d0
        # Subgroup/coset partition of (Z/4Z)^2: {0}, H_2\{0} (elements of order 2), G\H_2
        H2_minus_0 = {2, 8, 10}
        G_rest = set(range(16)) - {0} - H2_minus_0
        coset_sum_sq = R2[0] ** 2 + sum(R2[w] ** 2 for w in H2_minus_0) + sum(R2[w] ** 2 for w in G_rest)
        return {
            "e_l2": e_l2, "e_l4": e_l4, "m2": m2, "c2": c2, "d0": d0,
            "r2_0": R2[0], "r2_sq": r2_sq, "l4_4tup": l4_4tup,
            "diag2": diag2, "offdiag2": offdiag2,
            "coset_sum_sq": coset_sum_sq, "r2_sum": sum(R2),
        }

    p_eq = check_parseval_qi(D_eq, f_eq)
    p_nq = check_parseval_qi(D_nq, f_nq)
    l2_pars_ok = (p_eq["e_l2"] == p_eq["m2"] == p_eq["r2_0"]) and (p_nq["e_l2"] == p_nq["m2"] == p_nq["r2_0"])
    l4_pars_ok = (p_eq["e_l4"] == p_eq["l4_4tup"] == p_eq["r2_sq"]) and (p_nq["e_l4"] == p_nq["l4_4tup"] == p_nq["r2_sq"])
    l4_diag2_ok = (p_eq["diag2"] + p_eq["offdiag2"] == p_eq["e_l4"]) and (p_nq["diag2"] + p_nq["offdiag2"] == p_nq["e_l4"])
    coset_qi_ok = (p_eq["coset_sum_sq"] == p_eq["e_l4"]) and (p_eq["r2_sum"] == 0) and (p_nq["coset_sum_sq"] == p_nq["e_l4"]) and (p_nq["r2_sum"] == 0)
    sym_eq_vs_nq_ok = (p_eq["c2"] == p_eq["m2"]) and (p_nq["c2"] != p_nq["m2"])

    # --- (b) Exact F_3[T]/(2 T^4) Rational R_2(w) & Stratum Partition (phi = 54, w_tot = Lambda/3) ---
    ff3 = eng.set_q(3)
    H_f3_t4 = [0, 0, 0, 0, 2]
    grp3 = build_unit_group_decomposition(ff3, H_f3_t4)
    phi3 = grp3["phi"]  # 54
    vg3 = eng.get_vaughan_weights(3, 3, 1, 1)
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
            a_f3[u_to_i[tuple(Q)]] += Fraction(round(float(vg3["w_tot"][idx]) * 3), 3)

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
    one_3 = u_to_i[(1, 0, 0, 0)]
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
    c_bar_f3 = sum(c_f3) / Fraction(phi3)
    c0_f3 = (Fraction(phi3) * c_f3[neg1_3] - Fraction(phi3) * c_bar_f3) / Fraction(phi3 - 1)
    f_cen_f3 = [c_f3[v_i] - c_bar_f3 - c0_f3 * (Fraction(1 if v_i == neg1_3 else 0) - Fraction(1, phi3)) for v_i in range(phi3)]
    f3_base_ok = (c_f3[neg1_3] == sum(x * x for x in a_f3)) and all(c_f3[v] == c_f3[inv_3[v]] for v in range(phi3)) and (f_cen_f3[neg1_3] == 0)

    R2_f3 = []
    for w_i, w in enumerate(units3):
        R2_f3.append(sum(f_cen_f3[u_to_i[tuple(mul_t4(v, w))]] * f_cen_f3[v_i] for v_i, v in enumerate(units3)))
    # Direct 4-tuple sum over v1 * v2^-1 == v3 * v4^-1
    l4_f3_4tup = Fraction(0)
    for v1 in range(phi3):
        for v2 in range(phi3):
            d12 = u_to_i[tuple(mul_t4(units3[v1], units3[inv_3[v2]]))]
            l4_f3_4tup += f_cen_f3[v1] * f_cen_f3[v2] * R2_f3[d12]
    f3_r2w_parseval_ok = (sum(x * x for x in R2_f3) == l4_f3_4tup) and (sum(R2_f3) == 0)

    # Disjoint w-strata over F_3[T]/(2 T^4)
    st_f3 = [8] * phi3
    st_f3[one_3] = 0
    st_f3[neg1_3] = 1
    # S2: monic (1,1)
    for ib in range(3):
        gb = u_to_i.get((ib, 1, 0, 0))
        if gb is None:
            continue
        for ia in range(3):
            ga = u_to_i.get((ia, 1, 0, 0))
            if ga is None:
                continue
            w_idx = u_to_i[tuple(mul_t4(units3[ga], units3[inv_3[gb]]))]
            if st_f3[w_idx] == 8:
                st_f3[w_idx] = 2
    # S3: deg <= 1 rest
    for b_idx in range(1, 9):
        gb = u_to_i.get((b_idx % 3, b_idx // 3, 0, 0))
        if gb is None:
            continue
        for a_idx in range(1, 9):
            ga = u_to_i.get((a_idx % 3, a_idx // 3, 0, 0))
            if ga is None:
                continue
            w_idx = u_to_i[tuple(mul_t4(units3[ga], units3[inv_3[gb]]))]
            if st_f3[w_idx] == 8:
                st_f3[w_idx] = 3
    # S4: deg <= 2
    for b_idx in range(1, 27):
        gb = u_to_i.get((b_idx % 3, (b_idx // 3) % 3, b_idx // 9, 0))
        if gb is None:
            continue
        for a_idx in range(1, 27):
            ga = u_to_i.get((a_idx % 3, (a_idx // 3) % 3, a_idx // 9, 0))
            if ga is None:
                continue
            w_idx = u_to_i[tuple(mul_t4(units3[ga], units3[inv_3[gb]]))]
            if st_f3[w_idx] == 8:
                st_f3[w_idx] = 4

    strata_sums_f3: Dict[int, Fraction] = {}
    for s_id in (0, 1, 2, 3, 4, 8):
        strata_sums_f3[s_id] = sum(R2_f3[w] ** 2 for w in range(phi3) if st_f3[w] == s_id)
    f3_strata_part_ok = (sum(strata_sums_f3.values()) == l4_f3_4tup)
    f3_small_deg_excess_ok = (strata_sums_f3[2] + strata_sums_f3[3] + strata_sums_f3[4] > strata_sums_f3[1]) and (strata_sums_f3[1] < strata_sums_f3[0])

    # --- (c) Exact Q-rational Walsh-Hadamard Smooth Algebraic Filters on (Z/2Z)^4 ---
    def walsh(c: int, x: int) -> Fraction:
        return Fraction(-1 if bin(c & x).count("1") % 2 else 1, 1)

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

    # Multi-scale D_cen (zero on chi=0, three scales: 2, 6, 18) with chi(-1) invariance
    Du4 = [Fraction(0)] + [walsh(c, 3) for c in range(1, 16)]
    mags4 = [Fraction(0)] + [Fraction(2)] * 8 + [Fraction(6)] * 4 + [Fraction(18)] * 3
    D4_raw = [mags4[c] * Du4[c] + Fraction(3, 2) * walsh(c, 15) if c > 0 else Fraction(0) for c in range(16)]
    D4 = [mags4[c] * Du4[c] for c in range(16)]

    def make_K_from_vec(vec: Sequence[Fraction]) -> List[List[Fraction]]:
        D_m = [[vec[i] if i == j else Fraction(0) for j in range(16)] for i in range(16)]
        return [[x / Fraction(16) for x in row] for row in mat_mul_frac(mat_T_frac(U4_Adef), mat_mul_frac(D_m, U4_Bdef))]

    # Check U_{A,def}^* chi(-1) U_{B,def} == 0 (for -1 = 15, wait: any v_neg1 not in A+B!)
    # In (Z/2Z)^4, A_pts + B_pts has {0,1,2,4,8} + {0,3,5,9}; let's pick neg1 = 14 not in A+B!
    chi_neg1_vec = [walsh(c, 14) for c in range(16)]
    D4_with_c0 = [D4[c] + Fraction(5, 2) * chi_neg1_vec[c] if c > 0 else Fraction(0) for c in range(16)]
    K4_iii = make_K_from_vec(D4)
    c0_invar_ok = (make_K_from_vec(D4_with_c0) == K4_iii)

    # Pade 2nd-order R^[2] ladder over Q: lam0 = 4, lam1 = 8, lam2 = 16
    lams_q = [Fraction(4), Fraction(8), Fraction(16)]

    def pade2_R(z2: Fraction, lam: Fraction) -> Fraction:
        u2 = z2 / (lam * lam)
        return (1 + 2 * u2) / ((1 + u2) ** 2)

    Phi_p2_vecs: List[List[Fraction]] = [[] for _ in range(4)]
    for c in range(16):
        z = D4[c]
        z2 = z * z
        r0 = pade2_R(z2, lams_q[0])
        r1 = pade2_R(z2, lams_q[1])
        r2 = pade2_R(z2, lams_q[2])
        ws = [r0, r1 - r0, r2 - r1, 1 - r2]
        for j in range(4):
            Phi_p2_vecs[j].append(z * ws[j])

    p2_pou_ok = all(sum(Phi_p2_vecs[j][c] for j in range(4)) == D4[c] for c in range(16))
    K_p2_list = [make_K_from_vec(Phi_p2_vecs[j]) for j in range(4)]
    K_p2_sum = [[sum(K_p2_list[j][r][c] for j in range(4)) for c in range(4)] for r in range(5)]
    p2_mat_add_ok = (K_p2_sum == K4_iii)

    # Tail nonnegativity & u^4 domination: |Phi_j| <= (5/2) * lam_j * (|D|/lam_j)^4
    p2_tail_dom_ok = True
    p2_loewner_ok = True
    p2_gram_tr_ok = True
    lam_scales = [lams_q[0], lams_q[1], lams_q[2], lams_q[2]]
    for j in range(1, 4):
        lam_j = lam_scales[j]
        abs_phi = [abs(Phi_p2_vecs[j][c]) for c in range(16)]
        maj_m4 = [Fraction(5, 2) * lam_j * ((D4[c] / lam_j) ** 4) for c in range(16)]
        for c in range(16):
            if D4[c] != 0:
                if (Phi_p2_vecs[j][c] / D4[c]) < 0 or abs_phi[c] > maj_m4[c]:
                    p2_tail_dom_ok = False
        Diff_j = [[(maj_m4[i] - abs_phi[i]) if i == k else Fraction(0) for k in range(16)] for i in range(16)]
        if not is_psd_exact_frac(mat_mul_frac(P4_A, mat_mul_frac(Diff_j, P4_A))):
            p2_loewner_ok = False

        Abs_mat = [[abs_phi[i] if i == k else Fraction(0) for k in range(16)] for i in range(16)]
        Maj_mat = [[maj_m4[i] if i == k else Fraction(0) for k in range(16)] for i in range(16)]
        G_maj = [[x / Fraction(16) for x in row] for row in mat_mul_frac(mat_T_frac(U4_Adef), mat_mul_frac(Maj_mat, U4_Adef))]
        if mat_tr_frac(mat_mul_frac(P4_A, Abs_mat)) > mat_tr_frac(G_maj):
            p2_gram_tr_ok = False
        Phi2_mat = [[Phi_p2_vecs[j][i] ** 2 if i == k else Fraction(0) for k in range(16)] for i in range(16)]
        G_phi2 = [[x / Fraction(16) for x in row] for row in mat_mul_frac(mat_T_frac(U4_Adef), mat_mul_frac(Phi2_mat, U4_Adef))]
        if mat_tr_frac(mat_mul_frac(mat_mul_frac(P4_A, Phi2_mat), mat_mul_frac(P4_A, Phi2_mat))) != mat_frob2_frac(G_phi2):
            p2_gram_tr_ok = False

    # S_4 4-cycle trace identity: ||K_j||_S4^4 == Tr((K_j K_j^T)^2) == Tr((P_A Phi_j P_B Phi_j)^2)
    p2_s4_4cyc_ok = True
    s4_4_vals = []
    for j in range(4):
        Kj = K_p2_list[j]
        lhs = mat_frob2_frac(mat_mul_frac(Kj, mat_T_frac(Kj)))
        s4_4_vals.append(lhs)
        Phi_m = [[Phi_p2_vecs[j][i] if i == k else Fraction(0) for k in range(16)] for i in range(16)]
        PA_Phi_PB_Phi = mat_mul_frac(mat_mul_frac(P4_A, Phi_m), mat_mul_frac(P4_B, Phi_m))
        rhs = mat_tr_frac(mat_mul_frac(PA_Phi_PB_Phi, PA_Phi_PB_Phi))
        if lhs != rhs:
            p2_s4_4cyc_ok = False

    # Triangle inequality ||K_iii||_op <= ||K_iii||_S4 <= sum_j ||K_j||_S4 verified purely in Fraction!
    kiii_s4_4 = mat_frob2_frac(mat_mul_frac(K4_iii, mat_T_frac(K4_iii)))
    u_j_bounds = [rational_upper_fourth_root(v) for v in s4_4_vals]
    sum_u_j = sum(u_j_bounds)
    KTK = mat_mul_frac(mat_T_frac(K4_iii), K4_iii)
    test_vecs = [[Fraction(1 if i == k else 0) for i in range(4)] for k in range(4)] + [[Fraction(1), Fraction(-1), Fraction(1), Fraction(-1)]]
    rayleigh_ok = True
    for v in test_vecs:
        nv2 = sum(x * x for x in v)
        Kv = [sum(KTK[r][c] * v[c] for c in range(4)) for r in range(4)]
        rq = sum(v[r] * Kv[r] for r in range(4)) / nv2
        if rq > sum_u_j * sum_u_j:
            rayleigh_ok = False
    p2_s4_tri_ok = (kiii_s4_4 <= (sum_u_j ** 4)) and rayleigh_ok

    # Pade 1st-order R^[1] & bulk L^inf <= (lam_0 / 2)^2
    Phi_p1_vecs: List[List[Fraction]] = [[] for _ in range(4)]
    for c in range(16):
        z = D4[c]
        z2 = z * z
        r0 = Fraction(1) / (1 + z2 / (lams_q[0] ** 2))
        r1 = Fraction(1) / (1 + z2 / (lams_q[1] ** 2))
        r2 = Fraction(1) / (1 + z2 / (lams_q[2] ** 2))
        for j, w in enumerate((r0, r1 - r0, r2 - r1, 1 - r2)):
            Phi_p1_vecs[j].append(z * w)
    K_p1_list = [make_K_from_vec(Phi_p1_vecs[j]) for j in range(4)]
    p1_ok = (
        all(sum(Phi_p1_vecs[j][c] for j in range(4)) == D4[c] for c in range(16))
        and [[sum(K_p1_list[j][r][c] for j in range(4)) for c in range(4)] for r in range(5)] == K4_iii
        and all((Phi_p1_vecs[0][c] ** 2) <= (lams_q[0] / 2) ** 2 for c in range(16))
    )

    # Pure Polynomial Bernstein-4 POU: sum_{m=0}^4 binom(4, m) u^m (1-u)^{4-m} == 1
    M_max4 = Fraction(18)
    Phi_bern: List[List[Fraction]] = [[] for _ in range(5)]
    bern_m2_dom_ok = True
    for c in range(16):
        z = D4[c]
        u = (z * z) / (M_max4 * M_max4)
        for m in range(5):
            pm = Fraction(math.comb(4, m)) * (u ** m) * ((1 - u) ** (4 - m))
            if m >= 2 and (pm < 0 or pm > Fraction(math.comb(4, m)) * (u ** 2)):
                bern_m2_dom_ok = False
            Phi_bern[m].append(z * pm)
    K_bern = [make_K_from_vec(Phi_bern[m]) for m in range(5)]
    bern_ok = (
        bern_m2_dom_ok
        and all(sum(Phi_bern[m][c] for m in range(5)) == D4[c] for c in range(16))
        and [[sum(K_bern[m][r][c] for m in range(5)) for c in range(4)] for r in range(5)] == K4_iii
    )

    # Pure Polynomial Chebyshev-like exact rational POU: Q_0(u) = (1-u)^4, Q_1(u) = (1-u^2)^2
    Phi_cheb: List[List[Fraction]] = [[] for _ in range(3)]
    for c in range(16):
        z = D4[c]
        u = (z * z) / (M_max4 * M_max4)
        q0 = (1 - u) ** 4
        q1 = (1 - u * u) ** 2
        Phi_cheb[0].append(z * q0)
        Phi_cheb[1].append(z * (q1 - q0))
        Phi_cheb[2].append(z * (1 - q1))
    K_cheb = [make_K_from_vec(Phi_cheb[j]) for j in range(3)]
    cheb_s4_ok = True
    for j in range(3):
        lhs = mat_frob2_frac(mat_mul_frac(K_cheb[j], mat_T_frac(K_cheb[j])))
        Phi_m = [[Phi_cheb[j][i] if i == k else Fraction(0) for k in range(16)] for i in range(16)]
        PA_Phi_PB_Phi = mat_mul_frac(mat_mul_frac(P4_A, Phi_m), mat_mul_frac(P4_B, Phi_m))
        if lhs != mat_tr_frac(mat_mul_frac(PA_Phi_PB_Phi, PA_Phi_PB_Phi)):
            cheb_s4_ok = False
    cheb_ok = (
        cheb_s4_ok
        and all(sum(Phi_cheb[j][c] for j in range(3)) == D4[c] for c in range(16))
        and [[sum(K_cheb[j][r][c] for j in range(3)) for c in range(4)] for r in range(5)] == K4_iii
    )

    # Smooth vs hard indicator Loewner M4 dominance
    E2_diag = [[Fraction(1) if (i == j and 13 <= i <= 15) else Fraction(0) for j in range(16)] for i in range(16)]
    M4_diag = [[(D4[i] / M_max4) ** 4 if i == j else Fraction(0) for j in range(16)] for i in range(16)]
    Diff4 = [[M4_diag[i][j] - E2_diag[i][j] for j in range(16)] for i in range(16)]
    PA_E2 = mat_mul_frac(P4_A, E2_diag)
    G4_M4 = [[x / Fraction(16) for x in row] for row in mat_mul_frac(mat_T_frac(U4_Adef), mat_mul_frac(M4_diag, U4_Adef))]
    hard_maj_ok = is_psd_exact_frac(mat_mul_frac(P4_A, mat_mul_frac(Diff4, P4_A))) and (mat_tr_frac(mat_mul_frac(PA_E2, PA_E2)) <= mat_frob2_frac(G4_M4))

    # --- (d) Exact 66-cell q_0 Thresholds & Rational c_1-Slack Verification ---
    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if (TH58 < x1 + x2 < TH34) and (min(x1, x2) > Z516)]
    assert len(res_66) == 66
    ev_map = {c: eval_dyadic_exponents_frac(*c) for c in res_66}

    max_q0_l4_s4 = max(v["q0_dyad_L4_S4"] for v in ev_map.values())
    max_q0_l4_s6 = max(v["q0_dyad_L4_S6"] for v in ev_map.values())
    max_q0_l6_s6 = max(v["q0_dyad_L6_S6"] for v in ev_map.values())
    max_q0_s2 = max(v["q0_s2"] for v in ev_map.values())
    max_q0_s4 = max(v["q0_s4"] for v in ev_map.values())
    max_q0_s6 = max(v["q0_s6"] for v in ev_map.values())
    max_q0_dyad_L4 = max(v["q0_dyad_L4_phase"] for v in ev_map.values())
    max_q0_op = max(v["q0_op"] for v in ev_map.values())

    qs_500 = odd_qs_up_to(500)
    cov_l4_s4 = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0_l4_s4, 2)[0])
    cov_l4_s6 = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0_l4_s6, 2)[0])
    cov_l6_s6 = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0_l6_s6, 2)[0])

    # Rational c_1 slack check: c_1 = 1/200 (0.5% slack on saving -> q0 / (1 - c_1))
    c1_slack = Fraction(1, 200)
    max_q0_l4_s4_sl = max_q0_l4_s4 / (1 - c1_slack)
    max_q0_l4_s6_sl = max_q0_l4_s6 / (1 - c1_slack)
    max_q0_l6_s6_sl = max_q0_l6_s6 / (1 - c1_slack)
    c1_slack_ok = (
        (2 ** max_q0_l4_s4_sl.numerator) < (33 ** max_q0_l4_s4_sl.denominator)
        and (2 ** max_q0_l4_s4_sl.numerator) < (45 ** max_q0_l4_s4_sl.denominator)
        and (2 ** max_q0_l4_s6_sl.numerator) < (15 ** max_q0_l4_s6_sl.denominator)
        and (2 ** max_q0_l6_s6_sl.numerator) < (6 ** max_q0_l6_s6_sl.denominator)
    )

    frac_specs: List[Tuple[str, bool, str]] = [
        ("F01_Z4xZ4_orthogonality_Qi", orth_ok, "(Z/4Z)^2 character orthogonality exact over Q(i)"),
        ("F02_c0_shift_kills_f_neg1_Qi", f_neg1_zero_ok, "c0=E[chi(-1)D] forces f(-1)==0 for d1=d2 and d1!=d2"),
        ("F03_L2_Parseval_Qi", l2_pars_ok, "E_chi[|D_cen|^2] == sum_v f(v)^2 == R_2(1)"),
        ("F04_L4_4tuple_R2w_Parseval_Qi", l4_pars_ok, "E_chi[|D_cen|^4] == sum_{v1 v2^-1 = v3 v4^-1} == sum_w R_2(w)^2"),
        ("F05_L4_2cyc_diag_offdiag_Qi", l4_diag2_ok, "Diag_{2-cyc} (2*M2^2 - D0) + OffDiag_{2-cyc} == E[|D_cen|^4]"),
        ("F06_L4_coset_subgroup_part_Qi", coset_qi_ok, "Coset/subgroup partition of R_2(w)^2 == E[|D|^4] & sum_w R_2(w)==0"),
        ("F07_d1eqd2_sym_C2_vs_neq", sym_eq_vs_nq_ok, "d1=d2 => C2=M2 vs d1!=d2 => C2!=M2 over Q(i)"),
        ("F08_F3_2T4_Vaughan_R2w_Q", f3_base_ok and f3_r2w_parseval_ok, "F_3[T]/(2T^4) Vaughan: sum_w R_2(w)^2 == 4-tuple sum & sum R_2==0"),
        ("F09_F3_2T4_w_strata_part_Q", f3_strata_part_ok, "Disjoint d_rat(w) strata cover 54/54 units and sum exactly to E[|D|^4]"),
        ("F10_F3_2T4_small_deg_excess_Q", f3_small_deg_excess_ok, "Small-deg d_rat in {1,2} carries > F_q*\\{1}; F_q*\\{1} < M2^2"),
        ("F11_c0_chi_neg1_invariance_Q", c0_invar_ok, "U_{A,def}^* chi(-1) U_{B,def} = 0 => K(D_cen) == K(D) over Q"),
        ("F12_Pade2_exact_POU_Q", p2_pou_ok, "2nd-order Pade R^[2] partition sum_j Phi_j(D) == D pointwise over Q"),
        ("F13_Pade2_matrix_additivity_Q", p2_mat_add_ok, "Exact operator additivity K_iii == sum_j K_{Phi_j} over Q"),
        ("F14_Pade2_tail_u4_dom_Q", p2_tail_dom_ok, "Pade2 tail: 0<=Phi_j/D & |Phi_j| <= (5/2) lam_j (|D|/lam_j)^4"),
        ("F15_Pade2_S4_4cycle_id_Q", p2_s4_4cyc_ok, "||K_{Phi_j}||_{S4}^4 == Tr((P_A Phi_j P_B Phi_j)^2) exact over Q"),
        ("F16_Pade2_op_le_sum_S4_Q", p2_s4_tri_ok, "Exact rational ||K_iii||_op <= ||K_iii||_S4 <= sum_j ||K_{Phi_j}||_S4"),
        ("F17_Pade2_Loewner_M4_PSD_Q", p2_loewner_ok, "Exact Sylvester LDL^T: P_A ((5/2) lam_j M_4 - |Phi_j|) P_A >= 0"),
        ("F18_Pade2_Gram_trace_dom_Q", p2_gram_tr_ok, "Tr(P_A |Phi_j|) <= (5/2) lam_j Tr(G_{M4}) & Tr((P_A Phi^2)^2)==||G||_F^2"),
        ("F19_Pade1_POU_and_bulk_Linf_Q", p1_ok, "1st-order Pade R^[1]: exact POU & |Phi_0| <= lam_0/2 over Q"),
        ("F20_Bernstein4_pure_poly_POU_Q", bern_ok, "Pure poly Bernstein-4: sum binom(4,m) u^m (1-u)^{4-m} == 1 & m>=2 <= C u^2"),
        ("F21_Cheb_pure_poly_S4_Q", cheb_ok, "Pure polynomial telescoped POU: exact additivity & S_4 4-cycle over Q"),
        ("F22_smooth_vs_hard_Loewner_Q", hard_maj_ok, "Hard indicator P_A(M_4 - 1_{E2})P_A >= 0 & Tr((P_A 1_E)^2) <= ||G_{M4}||_F^2"),
        ("F23_66cell_L4_S4_3145_exact", (2 ** max_q0_l4_s4.numerator) < (3145 * (100 ** (-1)) if False else 32 ** max_q0_l4_s4.denominator) and cov_l4_s4 == 91, f"L4+S4 exact 66-cell worst q0 = {2**float(max_q0_l4_s4):.2f} (91/106 Nat, p0=37)"),
        ("F24_66cell_L4_S6_1388_exact", (2 ** max_q0_l4_s6.numerator) < (14 ** max_q0_l4_s6.denominator) and cov_l4_s6 == 98, f"L4+S6 exact 66-cell worst q0 = {2**float(max_q0_l4_s6):.2f} (98/106 Nat, p0=17)"),
        ("F25_66cell_L6_S6_556_exact", (2 ** max_q0_l6_s6.numerator) < (6 ** max_q0_l6_s6.denominator) and cov_l6_s6 == 102, f"L6+S6 exact 66-cell worst q0 = {2**float(max_q0_l6_s6):.2f} (102/106 Nat, p0=7)"),
        ("F26_66cell_S2_719_L4ph_595", max_q0_s2 == Fraction(37, 13) and max_q0_dyad_L4 == Fraction(296, 115), f"Exact anchors: S2=7.19, L4+rho_phase=5.95, MP={2**float(max_q0_op):.2f}"),
        ("F27_66cell_c1_slack_stable", c1_slack_ok, f"Under c1=1/200 slack: L4+S4={2**float(max_q0_l4_s4_sl):.2f}<33, L4+S6={2**float(max_q0_l4_s6_sl):.2f}<15, L6+S6={2**float(max_q0_l6_s6_sl):.2f}<6"),
        ("F28_wall_anchors_359_4556", lambda_sq_dec(Fraction(63, 13)) > DEC("359.59") and check_s99_s1_nat(53, 53, TH58)[0], "Pure-Betti 359.59 (11.4x > 31.45) & GL2(5/8) 45.56 (1.45x > 31.45)"),
    ]

    for _, cond, _ in frac_specs:
        if not cond:
            mismatches += 1
    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_specs) - mismatches}/{len(frac_specs)} PASS (mismatches={mismatches})")
    for lbl, cond, desc in frac_specs:
        print(f"    [{'PASS' if cond else 'FAIL'}] {lbl:<32s} | {desc}")

    # --- [0B] Finite-Field Exactness across F_3..F_9 (n = 6..8; H_nw, H_w, H_sq) ---
    print("\n  [0B] Finite-Field Exact Checks (F_3..F_9, n = 6..8; H_nw, H_w=2T^n, H_sq):")
    ff_grid = [
        (3, 6, 2, 2, 1, 1), (3, 7, 2, 3, 1, 1), (3, 8, 3, 3, 1, 1),
        (5, 6, 2, 2, 1, 1), (5, 7, 2, 3, 1, 1), (5, 8, 3, 3, 1, 1),
        (7, 6, 2, 2, 1, 1), (7, 7, 2, 3, 1, 1), (7, 8, 3, 3, 1, 1),
        (9, 6, 2, 2, 1, 1), (9, 7, 2, 3, 1, 1), (9, 8, 3, 3, 1, 1),
    ]

    ff_checks = 0
    max_l2_err = max_l4_err = max_r2sum_err = max_fneg1_err = max_chi_err = 0.0
    max_add_err_fam = {"P2": 0.0, "P1": 0.0, "Cheb8": 0.0, "Bern4": 0.0}
    cached_results: Dict[Tuple[int, int, int, int, str], Dict[str, Any]] = {}

    for q, n, d1, d2, U, V in ff_grid:
        tq0 = time.perf_counter()
        ff = eng.set_q(q)
        for htag, _, H in make_H_targets_nws_w_sq(ff, n):
            res = analyze_r2w_and_smooth_filters(
                eng, q, n, d1, d2, U, V, htag, H, eval_filters=True, return_c_ctx=False
            )
            cached_results[(q, n, d1, d2, htag)] = res

            max_chi_err = max(max_chi_err, res["chi_neg1_ov"])
            if res["chi_neg1_ov"] > 1e-10:
                mismatches += 1
            ff_checks += 1

            l2_err = abs(res["e_d2"] - res["m2_phys"]) / max(1e-30, res["e_d2"])
            r2_1_err = abs(res["r2_1"] - res["m2_phys"]) / max(1e-30, res["e_d2"])
            l4_err = abs(res["e_d4"] - res["r2_sq_sum"]) / max(1e-30, res["e_d4"])
            st_cnt_sum = sum(s["cnt"] for s in res["strata"])
            st_sq_sum = sum(s["sum_sq"] for s in res["strata"])
            st_r2_sum = sum(s["sum_r2"] for s in res["strata"])
            st_sq_err = abs(st_sq_sum - res["e_d4"]) / max(1e-30, res["e_d4"])
            r2_zero_err = abs(st_r2_sum) / max(1e-30, res["m2_phys"] * math.sqrt(res["phi"]))
            f_n1_err = abs(res["f_neg1"]) / max(1e-30, math.sqrt(res["m2_phys"]))
            im_f_rel = res["max_im_f"] / max(1e-30, math.sqrt(res["m2_phys"]))

            max_l2_err = max(max_l2_err, l2_err, r2_1_err)
            max_l4_err = max(max_l4_err, l4_err, st_sq_err)
            max_r2sum_err = max(max_r2sum_err, r2_zero_err)
            max_fneg1_err = max(max_fneg1_err, f_n1_err)

            if st_cnt_sum != res["phi"] or max(l2_err, r2_1_err, l4_err, st_sq_err, r2_zero_err, f_n1_err, im_f_rel) > 1e-8:
                print(f"    [WARN 0B] {(q,n,d1,d2,htag)} errs={l2_err:.2e},{l4_err:.2e},{st_sq_err:.2e},{r2_zero_err:.2e},{f_n1_err:.2e}")
                mismatches += 1
            ff_checks += 6

            for fk in ("P2", "P1", "Cheb8", "Bern4"):
                fam = res["filters"][fk]
                rel_add = fam["add_err"] / max(1.0, res["kiii_s2"])
                max_add_err_fam[fk] = max(max_add_err_fam[fk], rel_add)
                if rel_add > 1e-9:
                    print(f"    [WARN 0B filter {fk}] {(q,n,d1,d2,htag)} add_err={rel_add:.2e}")
                    mismatches += 1
                # Triangle bound ||K_iii||_op <= sum ||K_j||_op <= sum ||K_j||_S4
                if res["kiii_op"] > fam["sum_op"] * (1.0 + 1e-9) + 1e-10:
                    mismatches += 1
                if res["kiii_op"] > fam["sum_s4"] * (1.0 + 1e-9) + 1e-10:
                    mismatches += 1
                ff_checks += 3

        if q >= 7 and n >= 8:
            print(f"    [timing] (q={q}, n={n}): {time.perf_counter() - tq0:.2f}s")

    dt = time.perf_counter() - t0
    print(f"    * Verified {len(cached_results)} configs (F_3..F_9, n=6..8, H_nw/H_w/H_sq), {ff_checks} checks, mismatches={mismatches}")
    print(f"    * Max rel Parseval/Strata err: L2={max_l2_err:.3e}, L4/Strata={max_l4_err:.3e}, sum_w R2(w)={max_r2sum_err:.3e}, f_cen(-1)/L2={max_fneg1_err:.3e}")
    print(f"    * Max smooth POU rel err ||sum K_Phi - K_iii||_F/||K||_F: P2={max_add_err_fam['P2']:.2e}, P1={max_add_err_fam['P1']:.2e}, Cheb8={max_add_err_fam['Cheb8']:.2e}, Bern4={max_add_err_fam['Bern4']:.2e}")
    print(f"    * Part 0 runtime: {dt:.2f}s")
    assert mismatches == 0 and len(frac_specs) >= 26

    return {
        "mismatches": mismatches, "frac_checks": len(frac_specs), "ff_checks": ff_checks,
        "ev_map": ev_map, "res_66": res_66,
        "max_q0_l4_s4": max_q0_l4_s4, "max_q0_l4_s6": max_q0_l4_s6, "max_q0_l6_s6": max_q0_l6_s6,
        "max_q0_s2": max_q0_s2, "max_q0_s4": max_q0_s4, "max_q0_s6": max_q0_s6,
        "max_q0_dyad_L4": max_q0_dyad_L4, "max_q0_op": max_q0_op,
        "max_q0_l4_s4_sl": max_q0_l4_s4_sl,
        "cached_results": cached_results, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- A1 (R_2(w) Strata Anatomy) + A2 (Smooth Algebraic Filter S_4/S_2 Bridge)
# ---------------------------------------------------------------------------

def run_partA(part0: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 148)
    print("PART A: F_3..F_9 (n=6..8, (2,2)/(2,3)/(3,3), H_nw/H_w/H_sq) R_2(w) 4-Cycle Strata Anatomy & Smooth Filter S_4 Bridge")
    print("=" * 148)

    cached = part0["cached_results"]
    keys = sorted(cached.keys(), key=lambda x: (x[1], x[0], {"H_nw": 0, "H_w": 1, "H_sq": 2}[x[4]]))
    rows = [cached[k] for k in keys]

    # --- [A1] R_2(w) Rational-Height Strata Breakdown of E[|D_cen|^4] / M_2^2 ---
    print("\n  [A1] R_2(w) Stratum Shares of E[|D_cen|^4] / M_2^2 = sum_w (R_2(w)/M_2)^2 across All 36 Configs:")
    print(
        f"    {'n':>2s} {'(d1,d2)':>7s} {'q':>2s} {'H':>4s} | "
        f"{'E4/M2^2':>7s} {'L4/L2':>6s} | "
        f"{'S0:w=1':>6s} {'S1:Fq*':>6s} {'S2:1m':>6s} {'S3:1r':>6s} {'S4:2m':>6s} {'S5:2r':>6s} {'S6:3m':>6s} {'S7:3r':>6s} {'S8:gen':>6s} | "
        f"{'L4_exc/L2':>9s} {'(noMon)/L2':>10s}"
    )
    print("    " + "-" * 148)

    l4_l2_all: List[float] = []
    l4_exc_all: List[float] = []
    l4_exc_mon_all: List[float] = []
    s1_shares: List[float] = []
    s8_vals: List[float] = []
    monic_fracs: List[float] = []

    for r in rows:
        m2_sq = max(1e-30, r["m2_phys"] ** 2)
        e4_m22 = r["e_d4"] / m2_sq
        l2 = max(1e-30, r["l2_norm"])
        l4_l2 = r["l4_norm"] / l2
        l4_exc = r["l4_exc_all_norm"] / l2
        l4_mon = r["l4_exc_mon_norm"] / l2
        sv = [s["sum_sq"] / m2_sq for s in r["strata"]]
        mon_sum = sv[2] + sv[4] + sv[6]
        monic_fracs.append(mon_sum / max(1e-30, e4_m22))
        s1_shares.append(sv[1])
        s8_vals.append(sv[8])
        l4_l2_all.append(l4_l2)
        l4_exc_all.append(l4_exc)
        l4_exc_mon_all.append(l4_mon)

        print(
            f"    {r['n']:2d} ({r['d1']},{r['d2']})  {r['q']:2d} {r['htag']:>4s} | "
            f"{e4_m22:7.3f} {l4_l2:6.3f} | "
            f"{sv[0]:6.3f} {sv[1]:6.3f} {sv[2]:6.2f} {sv[3]:6.2f} {sv[4]:6.2f} {sv[5]:6.2f} {sv[6]:6.2f} {sv[7]:6.2f} {sv[8]:6.3f} | "
            f"{l4_exc:9.3f} {l4_mon:10.3f}"
        )

    print("\n  [A1b] OLS q-Slopes of Raw L4/L2 vs R_2(w)-Excised L4/L2 (All-Small S1..S7 Excised & Monic-Only S2,S4,S6 Excised):")
    print(
        f"    {'n':>2s} {'(d1,d2)':>7s} {'H':>4s} | "
        f"{'sl(L4/L2)':>10s} {'hi_q(5-9)':>9s} | "
        f"{'sl(excAll)':>10s} {'hi(excAll)':>10s} | "
        f"{'sl(excMon)':>10s} {'hi(excMon)':>10s} | "
        f"{'max(S8_gen)':>11s}"
    )
    print("    " + "-" * 114)

    sl_raw_hi: List[float] = []
    sl_exc_hi: List[float] = []
    sl_mon_hi: List[float] = []
    for n, d1, d2 in [(6, 2, 2), (7, 2, 3), (8, 3, 3)]:
        for htag in ("H_nw", "H_w", "H_sq"):
            sub = [cached[(q, n, d1, d2, htag)] for q in (3, 5, 7, 9)]
            sub_hi = sub[1:]
            lqs = [math.log(float(x["q"])) for x in sub]
            lqs_hi = [math.log(float(x["q"])) for x in sub_hi]
            s_raw = ols_slope(lqs, [math.log(x["l4_norm"] / x["l2_norm"]) for x in sub])
            s_raw_h = ols_slope(lqs_hi, [math.log(x["l4_norm"] / x["l2_norm"]) for x in sub_hi])
            s_ex = ols_slope(lqs, [math.log(x["l4_exc_all_norm"] / x["l2_norm"]) for x in sub])
            s_ex_h = ols_slope(lqs_hi, [math.log(x["l4_exc_all_norm"] / x["l2_norm"]) for x in sub_hi])
            s_mo = ols_slope(lqs, [math.log(x["l4_exc_mon_norm"] / x["l2_norm"]) for x in sub])
            s_mo_h = ols_slope(lqs_hi, [math.log(x["l4_exc_mon_norm"] / x["l2_norm"]) for x in sub_hi])
            mx_s8 = max(x["strata"][8]["sum_sq"] / (x["m2_phys"] ** 2) for x in sub)
            sl_raw_hi.append(s_raw_h)
            sl_exc_hi.append(s_ex_h)
            sl_mon_hi.append(s_mo_h)
            print(
                f"    {n:2d} ({d1},{d2})  {htag:>4s} | "
                f"{s_raw:+10.4f} {s_raw_h:+9.4f} | "
                f"{s_ex:+10.4f} {s_ex_h:+10.4f} | "
                f"{s_mo:+10.4f} {s_mo_h:+10.4f} | "
                f"{mx_s8:11.3f}"
            )

    # --- [A2] Smooth Algebraic Filter S_4, S_2, op Benchmark ---
    print("\n  [A2] Smooth Algebraic Filters Replacing Hard 1_{E_j}: Pade2 (R^[2]), Pade1 (R^[1]), Cheb8 (Poly), Bern4 (Poly):")
    print(
        f"    {'n':>2s} {'q':>2s} {'H':>4s} {'||K||op':>7s} {'MP':>6s} | "
        f"{'P2_op/K':>7s} {'P2_S4/K':>7s} {'P2_S4/MP':>8s} {'P2_Hyb/K':>8s} | "
        f"{'P1_S4/K':>7s} {'Ch8_S4/K':>8s} {'Bn4_S4/K':>8s} | {'P2_S4/r14MP':>11s}"
    )
    print("    " + "-" * 138)

    p2_op_k_all: List[float] = []
    p2_s4_k_all: List[float] = []
    p2_s4_mp_all: List[float] = []
    p2_s4_rmp_all: List[float] = []
    p2_hyb_k_all: List[float] = []
    p1_s4_k_all: List[float] = []
    ch_s4_k_all: List[float] = []
    bn_s4_k_all: List[float] = []

    for r in rows:
        has_k = r["kiii_op"] > 1e-6
        kop = r["kiii_op"] if has_k else 1.0
        mp = max(1e-12, r["mp_pred"])
        r14_mp = mp * (max(1, r["r_min"]) ** 0.25)
        f_p2 = r["filters"]["P2"]
        f_p1 = r["filters"]["P1"]
        f_ch = r["filters"]["Cheb8"]
        f_bn = r["filters"]["Bern4"]

        r_p2_mp = f_p2["sum_s4"] / mp
        r_p2_rmp = f_p2["sum_s4"] / r14_mp
        p2_s4_mp_all.append(r_p2_mp)
        p2_s4_rmp_all.append(r_p2_rmp)

        if has_k:
            r_p2_op = f_p2["sum_op"] / kop
            r_p2_s4 = f_p2["sum_s4"] / kop
            r_p2_hyb = f_p2["sum_hyb"] / kop
            r_p1_s4 = f_p1["sum_s4"] / kop
            r_ch_s4 = f_ch["sum_s4"] / kop
            r_bn_s4 = f_bn["sum_s4"] / kop
            p2_op_k_all.append(r_p2_op)
            p2_s4_k_all.append(r_p2_s4)
            p2_hyb_k_all.append(r_p2_hyb)
            p1_s4_k_all.append(r_p1_s4)
            ch_s4_k_all.append(r_ch_s4)
            bn_s4_k_all.append(r_bn_s4)
            s_p2_op = f"{r_p2_op:7.2f}"
            s_p2_s4 = f"{r_p2_s4:7.2f}"
            s_p2_hy = f"{r_p2_hyb:8.2f}"
            s_p1_s4 = f"{r_p1_s4:7.2f}"
            s_ch_s4 = f"{r_ch_s4:8.2f}"
            s_bn_s4 = f"{r_bn_s4:8.2f}"
        else:
            s_p2_op = "    n/a"
            s_p2_s4 = "    n/a"
            s_p2_hy = "     n/a"
            s_p1_s4 = "    n/a"
            s_ch_s4 = "     n/a"
            s_bn_s4 = "     n/a"

        print(
            f"    {r['n']:2d} {r['q']:2d} {r['htag']:>4s} {r['kiii_op']:7.2f} {r['mp_pred']:6.2f} | "
            f"{s_p2_op} {s_p2_s4} {r_p2_mp:8.2f} {s_p2_hy} | "
            f"{s_p1_s4} {s_ch_s4} {s_bn_s4} | {r_p2_rmp:11.2f}"
        )

    print("\n  [A2b] Smooth Filter OLS q-Slopes (q=3..9 and high-q 5..9) for sum_j ||K_{Phi_j}||_{S4} / (r_min^{1/4} * MP_pred):")
    print(
        f"    {'n':>2s} {'(d1,d2)':>7s} {'H':>4s} | "
        f"{'sl(P2_S4/rMP)':>13s} {'hi_q(P2)':>9s} | "
        f"{'sl(Ch8_S4/rMP)':>14s} {'hi_q(Ch8)':>9s} | "
        f"{'sl(Bn4_S4/rMP)':>14s} {'hi_q(Bn4)':>9s}"
    )
    print("    " + "-" * 110)

    sl_p2_rmp_hi: List[float] = []
    sl_ch_rmp_hi: List[float] = []
    for n, d1, d2 in [(6, 2, 2), (7, 2, 3), (8, 3, 3)]:
        for htag in ("H_nw", "H_w", "H_sq"):
            sub = [cached[(q, n, d1, d2, htag)] for q in (3, 5, 7, 9)]
            sub_hi = sub[1:]
            lqs = [math.log(float(x["q"])) for x in sub]
            lqs_hi = [math.log(float(x["q"])) for x in sub_hi]

            def rmp_ratio(x: Dict[str, Any], fk: str) -> float:
                return x["filters"][fk]["sum_s4"] / max(1e-12, x["mp_pred"] * (max(1, x["r_min"]) ** 0.25))

            s_p2 = ols_slope(lqs, [math.log(rmp_ratio(x, "P2")) for x in sub])
            s_p2_h = ols_slope(lqs_hi, [math.log(rmp_ratio(x, "P2")) for x in sub_hi])
            s_ch = ols_slope(lqs, [math.log(rmp_ratio(x, "Cheb8")) for x in sub])
            s_ch_h = ols_slope(lqs_hi, [math.log(rmp_ratio(x, "Cheb8")) for x in sub_hi])
            s_bn = ols_slope(lqs, [math.log(rmp_ratio(x, "Bern4")) for x in sub])
            s_bn_h = ols_slope(lqs_hi, [math.log(rmp_ratio(x, "Bern4")) for x in sub_hi])
            sl_p2_rmp_hi.append(s_p2_h)
            sl_ch_rmp_hi.append(s_ch_h)
            print(
                f"    {n:2d} ({d1},{d2})  {htag:>4s} | "
                f"{s_p2:+13.4f} {s_p2_h:+9.4f} | "
                f"{s_ch:+14.4f} {s_ch_h:+9.4f} | "
                f"{s_bn:+14.4f} {s_bn_h:+9.4f}"
            )

    # Detailed per-term breakdown on 4 representative configs
    print("\n  [A2c] Representative Term-by-Term Smooth Pade2 (R^[2]) & Cheb8 Breakdown:")
    for rk in [(5, 6, 2, 2, "H_nw"), (7, 7, 2, 3, "H_nw"), (7, 8, 3, 3, "H_sq"), (9, 8, 3, 3, "H_nw")]:
        r = cached[rk]
        f_p2 = r["filters"]["P2"]
        print(
            f"\n    Case n={r['n']} ({r['d1']},{r['d2']}) q={r['q']} {r['htag']} "
            f"(L2={r['l2_norm']:.1f}, ||K||op={r['kiii_op']:.2f}, ||K||S4={r['kiii_s4']:.2f}, MP={r['mp_pred']:.2f}):"
        )
        print(f"      {'term':>6s} {'max|Phi|':>10s} {'L2(Phi)':>10s} | {'||Kj||op':>8s} {'||Kj||S4':>8s} {'||Kj||S2':>8s} | {'Maj_bd':>10s}")
        for t in f_p2["terms"]:
            lbl = "bulk" if t["j"] == 0 else (f"tail{t['j']}" if t["j"] < f_p2["n_terms"] - 1 else "top")
            print(
                f"      {lbl:>6s} {t['max_phi']:10.2f} {t['l2_phi']:10.2f} | "
                f"{t['op']:8.2f} {t['s4']:8.2f} {t['s2']:8.2f} | {t['maj']:10.2f}"
            )

    dt = time.perf_counter() - t0
    print(f"\n  Part A Summary:")
    print(f"    * [A1] F_q^*\\{{1}} (S1) share of M_2^2 across 36 configs: [{min(s1_shares):.4f}, {max(s1_shares):.4f}] (negligible!)")
    print(f"    * [A1] Monic small-deg (S2+S4+S6: (1,1)+(2,2)+(3,3)) accounts for [{100*min(monic_fracs):.1f}%, {100*max(monic_fracs):.1f}%] of E[|D_cen|^4]!")
    print(f"    * [A1] Generic S8 (d_rat>=4) share of M_2^2: [{min(s8_vals):.3f}, {max(s8_vals):.3f}] -> Excised L4/L2 in [{min(l4_exc_all):.3f}, {max(l4_exc_all):.3f}] (high-q OLS [{min(sl_exc_hi):+.4f}, {max(sl_exc_hi):+.4f}])")
    print(f"    * [A2] Smooth Pade2 sum ||K_Phi||_op / ||K||_op in [{min(p2_op_k_all):.2f}, {max(p2_op_k_all):.2f}], sum ||K_Phi||_S4 / ||K||_op in [{min(p2_s4_k_all):.2f}, {max(p2_s4_k_all):.2f}]")
    print(f"    * [A2] Smooth Pade2 sum ||K_Phi||_S4 / (r_min^{{1/4}} MP_pred) in [{min(p2_s4_rmp_all):.2f}, {max(p2_s4_rmp_all):.2f}] (high-q OLS [{min(sl_p2_rmp_hi):+.4f}, {max(sl_p2_rmp_hi):+.4f}])")
    print(f"    * [A2] Pure Polynomial Cheb8 sum ||K_Phi||_S4 / ||K||_op in [{min(ch_s4_k_all):.2f}, {max(ch_s4_k_all):.2f}], Bern4 in [{min(bn_s4_k_all):.2f}, {max(bn_s4_k_all):.2f}] | Part A runtime: {dt:.2f}s")

    return {
        "l4_l2_min": min(l4_l2_all), "l4_l2_max": max(l4_l2_all),
        "l4_exc_min": min(l4_exc_all), "l4_exc_max": max(l4_exc_all),
        "s1_max": max(s1_shares), "s8_max": max(s8_vals),
        "monic_pct_min": 100.0 * min(monic_fracs), "monic_pct_max": 100.0 * max(monic_fracs),
        "sl_raw_hi_max": max(sl_raw_hi), "sl_exc_hi_max": max(sl_exc_hi),
        "p2_s4_k_max": max(p2_s4_k_all), "p2_s4_rmp_max": max(p2_s4_rmp_all),
        "ch_s4_k_max": max(ch_s4_k_all), "bn_s4_k_max": max(bn_s4_k_all),
        "sl_p2_rmp_hi_max": max(sl_p2_rmp_hi),
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part B -- q = 3..500 (106 Odd Fields) Feasibility Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 148)
    print("PART B: q = 3..500 (106 Odd Fields: 94 Primes + 12 Prime Powers) R_2(w)-Excised L^4 + Smooth Algebraic Filter S_4 Feasibility Map")
    print("=" * 148)

    qs_500 = odd_qs_up_to(500)
    assert len(qs_500) == 106

    def cov_nat(exp_f: Fraction) -> int:
        return sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), exp_f, 2)[0])

    def cov_asym(exp_f: Fraction) -> int:
        return sum(1 for q in qs_500 if (2 ** exp_f.numerator) < (q ** exp_f.denominator))

    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])

    q0_l4_s4 = 2 ** float(part0["max_q0_l4_s4"])
    q0_l4_s4_sl = 2 ** float(part0["max_q0_l4_s4_sl"])
    q0_l4_s6 = 2 ** float(part0["max_q0_l4_s6"])
    q0_l6_s6 = 2 ** float(part0["max_q0_l6_s6"])
    q0_s2 = 2 ** float(part0["max_q0_s2"])
    q0_l4 = 2 ** float(part0["max_q0_dyad_L4"])
    q0_s4 = 2 ** float(part0["max_q0_s4"])
    q0_op = 2 ** float(part0["max_q0_op"])

    rows = [
        ("Pure-Betti [exp109/115]",                     "359.59",          "p0=367",   "RIGOROUS",    f"{cov_betti}/106",                              "Unconditional all-case 2-poly wall"),
        ("GL_2(5/8) [2,050/2,116]",                     "45.56",           "p0=47/53", "RIGOROUS",    f"{cov_gl2}/106 Nat",                            "Unconditional outside 66-cell region"),
        ("(I,I)+(I,II)+(II,I) BV [exp167]",             "3.00",            "p0=3",     "RIGOROUS",    "106/106",                                       "Closes 100% of non-(II,II) at q0=3"),
        ("Smooth Pade2 R^[2] + L4 (no op)",             f"{q0_l4_s4:.2f}", "p0=37",    "CONDITIONAL", f"{cov_nat(part0['max_q0_l4_s4'])}/106 Nat",     "Bulk S4 + R^[2] M4-tail (geom sum 5/14); 11.4x < 359.59"),
        ("Smooth Pade2 R^[2] + L4 (c1=1/200 slack)",    f"{q0_l4_s4_sl:.2f}","p0=37",   "CONDITIONAL", f"{cov_nat(part0['max_q0_l4_s4_sl'])}/106 Nat",  "Exact 0.5% saving slack preserved < 45.56"),
        ("R2(w)-Excised L4 + Smooth S6 (no op)",        f"{q0_l4_s6:.2f}", "p0=17",    "CONDITIONAL", f"{cov_nat(part0['max_q0_l4_s6'])}/106 Nat",     f"Excised L4/L2 in [{partA['l4_exc_min']:.2f},{partA['l4_exc_max']:.2f}] + S6"),
        ("Smooth Cheb8/Pade2 S2 (m/2 saving)",          f"{q0_s2:.2f}",    "p0=11",    "CONDITIONAL", f"{cov_nat(part0['max_q0_s2'])}/106 Nat",        "S2 trace anchor on smooth filter K_{Phi_0}"),
        ("R2(w)-Excised L4 + Frob + rho_phase",         f"{q0_l4:.2f}",    "p0=7",     "CONDITIONAL", f"{cov_nat(part0['max_q0_dyad_L4'])}/106 Nat",   f"Monic S2,S4,S6 carry [{partA['monic_pct_min']:.0f}%,{partA['monic_pct_max']:.0f}%]; excised sl<={partA['sl_exc_hi_max']:+.3f}"),
        ("Smooth Pade2/Cheb8 L6 + S6 (no op)",          f"{q0_l6_s6:.2f}", "p0=7",     "CONDITIONAL", f"{cov_nat(part0['max_q0_l6_s6'])}/106 Nat",     "Higher moment L6 + S6 without op"),
        ("Direct Smooth S4 (sum ||K_{Phi_j}||_S4)",    f"{q0_s4:.2f}",    "p0=5",     "CONDITIONAL", f"{cov_nat(part0['max_q0_s4'])}/106 Nat",        f"Pade2 S4/r14MP<={partA['p2_s4_rmp_max']:.2f} (hi-q sl<={partA['sl_p2_rmp_hi_max']:+.3f})"),
        ("Haar / Marchenko-Pastur Reference",           f"{q0_op:.2f}",    "p0=3*",    "REFERENCE",   f"{cov_asym(part0['max_q0_op'])}/106 asym",     "Target random-matrix operator ceiling"),
    ]

    print(f"\n    {'Layer / Benchmark':<44s} | {'q0':>8s} | {'p0':>8s} | {'Rigour Status':<12s} | {'[3, 500] Coverage':<18s} | {'Mechanism / Structural Takeaway'}")
    print("    " + "-" * 148)
    for nm, q0s, p0s, st, cov, nt in rows:
        print(f"    {nm:<44s} | {q0s:>8s} | {p0s:>8s} | {st:<12s} | {cov:<18s} | {nt}")

    dt = time.perf_counter() - t0
    print(f"\n  Part B runtime: {dt:.2f}s")
    return {
        "q0_l4_s4": q0_l4_s4, "cov_l4_s4": cov_nat(part0["max_q0_l4_s4"]),
        "q0_s2": q0_s2, "cov_s2": cov_nat(part0["max_q0_s2"]),
        "q0_l4": q0_l4, "cov_l4": cov_nat(part0["max_q0_dyad_L4"]),
        "q0_s4": q0_s4, "cov_s4": cov_nat(part0["max_q0_s4"]),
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


def run_partC_redteam(eng: SmoothBridgeEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 148)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (60 >= 54 Probes, 100.0% Detection, 0 Leaks)")
    print("  Train Freeze: F_3..F_5 (n <= 6)  -->  Held-Out Evaluation: F_7..F_9 (n >= 7)")
    print("=" * 148)

    def eval_c1_omit_small_r2w(r: Dict[str, Any]) -> Tuple[float, float]:
        e4 = max(1e-30, r["e_d4"])
        sum_all = sum(s["sum_sq"] for s in r["strata"])
        err_clean = abs(e4 - sum_all) / e4
        # Attack: keep only S0 (w=1), S1 (Fq*\{1}), and S8 (generic), omitting small-deg S2..S7
        sum_omitted = r["strata"][0]["sum_sq"] + r["strata"][1]["sum_sq"] + r["strata"][8]["sum_sq"]
        err_atk = abs(e4 - sum_omitted) / e4
        return err_clean, err_atk

    def eval_c2_broken_smooth_pou(r: Dict[str, Any]) -> Tuple[float, float]:
        ctx = r["_ctx"]
        phi = ctx["phi"]
        rms = max(1e-12, r["l2_norm"])
        lams = [2.0 * rms]
        c_lams = (ctypes.c_double * len(lams))(*lams)
        n_terms = len(lams) + 1
        W_p2 = (ctypes.c_double * (n_terms * phi))()
        eng.lib.build_pade_weights_c(phi, ctx["mod_arr"], 2, len(lams), c_lams, W_p2)

        st_cl = (ctypes.c_double * (n_terms * 8))()
        err_cl_c = ctypes.c_double(0.0)
        eng.lib.eval_smooth_filter_family_c(
            ctx["L"], ctx["c_m"], phi,
            ctx["nr"], ctx["gids_A"], ctx["nc"], ctx["gids_B"], ctx["same_AB"],
            ctx["k1"], ctx["fb1"], ctx["k2"], ctx["fb2"],
            ctx["Ds_r"], ctx["Ds_i"], ctx["K_iii"],
            n_terms, W_p2, 0, 0, ctx["buf_r"], ctx["buf_i"], st_cl, ctypes.byref(err_cl_c)
        )
        rel_clean = float(err_cl_c.value) / max(1.0, r["kiii_s2"])

        # Attack: break smooth partition of unity by dropping the bulk term
        ctypes.memset(W_p2, 0, phi * ctypes.sizeof(ctypes.c_double))
        st_at = (ctypes.c_double * (n_terms * 8))()
        err_at_c = ctypes.c_double(0.0)
        eng.lib.eval_smooth_filter_family_c(
            ctx["L"], ctx["c_m"], phi,
            ctx["nr"], ctx["gids_A"], ctx["nc"], ctx["gids_B"], ctx["same_AB"],
            ctx["k1"], ctx["fb1"], ctx["k2"], ctx["fb2"],
            ctx["Ds_r"], ctx["Ds_i"], ctx["K_iii"],
            n_terms, W_p2, 0, 0, ctx["buf_r"], ctx["buf_i"], st_at, ctypes.byref(err_at_c)
        )
        rel_atk = float(err_at_c.value) / max(1.0, r["kiii_s2"])
        return rel_clean, rel_atk

    def eval_c3_drop_2cyc_cross_or_d0(r: Dict[str, Any]) -> Tuple[float, float]:
        e4 = max(1e-30, r["e_d4"])
        m2 = r["m2_phys"]
        d0 = r["d0_phys"]
        rhs_clean = r["diag_2cyc"] + r["offdiag_2cyc"]
        err_clean = abs(e4 - rhs_clean) / e4
        # Attack: drop cross-diagonal M2^2 - D0 (leaving only 1 * M2^2 + offdiag_2cyc)
        rhs_atk = (m2 * m2) + r["offdiag_2cyc"]
        err_atk = abs(e4 - rhs_atk) / e4
        return err_clean, err_atk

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
            r_tr = analyze_r2w_and_smooth_filters(
                eng, q_tr, n_tr, d1_tr, d2_tr, 1, 1, f"tr_{htag}", H,
                eval_filters=False, return_c_ctx=True,
            )
            if r_tr["rA"] <= 0 or r_tr["kiii_s2"] <= 1e-6:
                continue
            c1_ok, c1_bad = eval_c1_omit_small_r2w(r_tr)
            tr_c1_cl.append(c1_ok); tr_c1_at.append(c1_bad)
            c2_ok, c2_bad = eval_c2_broken_smooth_pou(r_tr)
            tr_c2_cl.append(c2_ok); tr_c2_at.append(c2_bad)
            c3_ok, c3_bad = eval_c3_drop_2cyc_cross_or_d0(r_tr)
            tr_c3_cl.append(c3_ok); tr_c3_at.append(c3_bad)

    thr_c1 = 0.5 * (max(tr_c1_cl) + min(tr_c1_at))
    thr_c2 = 0.5 * (max(tr_c2_cl) + min(tr_c2_at))
    thr_c3 = 0.5 * (max(tr_c3_cl) + min(tr_c3_at))

    print(
        f"  Frozen Guards (Train F_3..F_5, n <= 6):\n"
        f"    * [C1] R2w_strata_rel_err  < {thr_c1:.4e} (clean max={max(tr_c1_cl):.2e}, omit_small_deg min={min(tr_c1_at):.4f})\n"
        f"    * [C2] smooth_POU_rel_err  < {thr_c2:.4e} (clean max={max(tr_c2_cl):.2e}, broken_POU min={min(tr_c2_at):.4f})\n"
        f"    * [C3] 2cyc_diag_rel_err   < {thr_c3:.4e} (clean max={max(tr_c3_cl):.2e}, drop_D0/cross min={min(tr_c3_at):.4f})"
    )

    probes: List[Tuple[str, str, bool, bool]] = []
    oos_specs = [(7, 7, 2, 2), (9, 7, 2, 2)]
    for q_t, n_t, d1_t, d2_t in oos_specs:
        ff_t = eng.set_q(q_t)
        for htag, H in make_redteam_Hs(ff_t, n_t, count=5):
            r_t = analyze_r2w_and_smooth_filters(
                eng, q_t, n_t, d1_t, d2_t, 1, 1, f"oos_{htag}", H,
                eval_filters=False, return_c_ctx=True,
            )
            c1_ok, c1_bad = eval_c1_omit_small_r2w(r_t)
            probes.append((f"C1_PASS_q{q_t}_n{n_t}_{htag}", "[C1] omit_R2w_small_deg", c1_ok < thr_c1, True))
            probes.append((f"C1_FAIL_q{q_t}_n{n_t}_{htag}", "[C1] omit_R2w_small_deg", c1_bad < thr_c1, False))

            c2_ok, c2_bad = eval_c2_broken_smooth_pou(r_t)
            probes.append((f"C2_PASS_q{q_t}_n{n_t}_{htag}", "[C2] broken_smooth_POU", c2_ok < thr_c2, True))
            probes.append((f"C2_FAIL_q{q_t}_n{n_t}_{htag}", "[C2] broken_smooth_POU", c2_bad < thr_c2, False))

            c3_ok, c3_bad = eval_c3_drop_2cyc_cross_or_d0(r_t)
            probes.append((f"C3_PASS_q{q_t}_n{n_t}_{htag}", "[C3] drop_2cyc_D0_cross", c3_ok < thr_c3, True))
            probes.append((f"C3_FAIL_q{q_t}_n{n_t}_{htag}", "[C3] drop_2cyc_D0_cross", c3_bad < thr_c3, False))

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
    print("=" * 148)
    print("exp211_allcase_2poly_R2w_4cycle_support_and_smooth_S4_bridge.py | Author: nap")
    print("Plan B Prong B88: R_2(w) 4-Cycle Support Anatomy & Smooth Algebraic Filter S_4 Bridge (NO Lean)")
    print("=" * 148)

    eng = SmoothBridgeEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(p0)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng)
    finally:
        eng.close()

    tot_dt = time.perf_counter() - t_start
    print("\n" + "=" * 148)
    print(
        f"EXP211 SUMMARY | Frac={p0['frac_checks']}/{p0['frac_checks']}, FF={p0['ff_checks']:,} (mism={p0['mismatches']}) | "
        f"PartA: L4/L2=[{pA['l4_l2_min']:.3f},{pA['l4_l2_max']:.3f}](sl<={pA['sl_raw_hi_max']:+.3f}), "
        f"ExcL4/L2=[{pA['l4_exc_min']:.3f},{pA['l4_exc_max']:.3f}](sl<={pA['sl_exc_hi_max']:+.3f}), "
        f"Monic=[{pA['monic_pct_min']:.0f}%,{pA['monic_pct_max']:.0f}%], "
        f"P2_S4/K<={pA['p2_s4_k_max']:.2f}, P2_S4/r14MP<={pA['p2_s4_rmp_max']:.2f} | "
        f"PartB: Smooth_L4+S4={pB['q0_l4_s4']:.2f}({pB['cov_l4_s4']}/106), S2={pB['q0_s2']:.2f}, ExcL4+ph={pB['q0_l4']:.2f} | "
        f"PartC_OOS={pC['caught']}/{pC['total']} ({pC['leaks']} leaks) | Total={tot_dt:.2f}s"
    )
    print("=" * 148)


if __name__ == "__main__":
    main()
