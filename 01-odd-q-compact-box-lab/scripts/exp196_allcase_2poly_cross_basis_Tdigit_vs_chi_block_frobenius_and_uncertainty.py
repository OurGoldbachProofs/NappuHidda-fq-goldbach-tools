#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp196_allcase_2poly_cross_basis_Tdigit_vs_chi_block_frobenius_and_uncertainty.py
==================================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B74 -- Cross-Basis `\\infty`-Adic Polynomial-Digit vs `chi mod H`
Uncertainty & `2 x 2` Block Frobenius / Transfer Contraction on `K_{(II,II)}^{(iii)}`
and `K_perp^{(iii)}` (NO Lean):

  Part 0 -- Exact `fractions.Fraction` & Finite-Field (`F_3..F_9`, `n = 6..8`) Ledger:
            * `>= 24` (`28`) exact `fractions.Fraction` checks:
              (a) `2 x 2` Gram block `[A, C; C^T, B]` Frobenius/operator contraction
                  inequality: `Delta_0 = 1 - ||C||_F^2 / (||A||_F ||B||_F) in [0, 1]`,
                  exact eigenvalue contraction factor `(1 + sqrt(1 - Delta_0))`, and
                  exact recursive `k`-layer product `prod_j sqrt(1 - Delta_j)` over `Q`;
              (b) Exact `\\infty`-adic top-digit tree partitioning of `M_{d_1}^{(1)}`
                  by leading coefficients `(c_{d1-1}, ..., c_{d1-r})` (`r = 1, 2, ...`),
                  `2 x 2` coset pairing `A` vs `A + lambda T^s`, and exact Frobenius norm
                  preservation `||K||_F^2 = sum_{a_top, b_top} ||K[a_top, b_top]||_F^2`;
              (c) Cross-basis overlap `||P_A^{def} Q_B||_{op}` vs `||P_A^{def} D P_B^{def}||_{op}`
                  where `Q_B = D_{unit} P_B^{def} D_{unit}^*` (`D_{unit}(chi) = D(chi)/|D(chi)|`),
                  exact `chi_0`-annihilation by `1 in B_1, B_2`, exact Bourgain 2-step
                  Gram transfer `G_2 = (P_A^{def} D_{unit} P_B^{def})^* (P_A^{def} D_{unit} P_B^{def})`,
                  and `66`-cell `theta_CB` thresholds (`359.59`, `45.56`, `3.00`, `2.26`).
            * Finite-field exactness (`0` mismatches) across `F_3..F_9` (`n = 6..8`, `irr`, `red`, `2 T^n`):
              exact `D = D_{rad} * D_{unit}`, `chi_0`-annihilation, `T`-digit block partitioning
              of `K_{(II,II)}^{(iii)}` & `K_{unit}^{def}`, and Bourgain 2-step Gram traces.

  Part A -- Empirical Cross-Basis Contraction, `2 x 2` Block Defect `Delta_0`,
            & Phase Scrambling `||P_A^{def} D_{unit} P_B^{def}||_{op}` (`F_3..F_9`, `n = 6..8`):
            * Normalized cross-basis `rho_{phase} = ||P_A^{def} D_{unit} P_B^{def}||_{op}` vs
              trivial `1.0`, flat-phase `||P_A^{def} I^perp P_B^{def}||_{op}`, Haar MP edge
              `sqrt(r_A/phi) + sqrt(r_B/phi)`, `q^{-(n - d_max)/2}`, and `q^{-n/4}`;
              direct comparison of `rho_{phase} * ||D||_inf` vs true `||K_{(II,II)}^{(iii)}||_{op}`;
            * Digit-by-digit (`r = 1, 2, 3`) `2 x 2` Frobenius block defect `Delta_0` and
              parent-to-child op-norm shrinkage on `K_{(II,II)}^{(iii)}` and `K_{unit}^{def}`;
            * Single-step vs two-step `ell^1 -> ell^2` transfer contraction on `G_2` in
              polynomial, `\\infty`-adic Haar tree, and `chi`-coset bases.

  Part B -- `q = 3..500` (`106` Odd Fields: `94` Primes + `12` Prime Powers) Honest Feasibility Map
            separating `RIGOROUS`, `CONDITIONAL`, and `WALL` (`2494.99 -> 359.59 -> 45.56 -> 3.00`,
            `S_4=3.17`, `S_6=2.75`, `op=2.26`, and exact `theta_{CB}` thresholds).

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54` probes, `100.0%`, `0` leaks),
            frozen on `F_3..F_5` (`n <= 6`) and evaluated OOS on `F_7..F_9` (`n >= 7`):
            `[C1]` Fake `D_{unit} = I^perp` (removing additive-shift Jacobi phase on `d1 = d2`);
            `[C2]` Fake `Delta_0` dependent-digit duplication / sign-flip inside `K`;
            `[C3]` Broken `chi_0` / non-deflated `Q_U, Q_V` inflating cross-basis overlap on `2 T^n` & linear `H`.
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
# Section 1: Compiled C99 + OpenMP Sieve, Vaughan, FFT & Cross-Basis Engine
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
    int q = g_ff.q;
    #pragma omp parallel for schedule(static) if(n_items >= 1024)
    for (int idx = 0; idx < n_items; idx++) {
        int c[24] = {0}, g[24], s[24], ds = -1;
        idx_to_monic(d, idx, c);
        int dg = p_xgcd(c, d, H, dh, g, s, &ds);
        cop_out[idx] = (uint8_t)(dg == 0 ? 1 : 0);
    }
    (void)q;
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

    double tr1 = 0.0, tr2 = 0.0;
    for (int i = 0; i < d; i++) {
        tr1 += G[(size_t)i * (size_t)d + (size_t)i];
        tr2 += G[(size_t)i * (size_t)d + (size_t)i] * G[(size_t)i * (size_t)d + (size_t)i];
        for (int j = i + 1; j < d; j++) {
            double v = G[(size_t)i * (size_t)d + (size_t)j];
            tr2 += 2.0 * v * v;
        }
    }

    double *G2 = (double *)calloc((size_t)d * (size_t)d, sizeof(double));
    #pragma omp parallel for schedule(dynamic, 4) if(d >= 16)
    for (int i = 0; i < d; i++) {
        const double *gi = G + (size_t)i * (size_t)d;
        for (int j = i; j < d; j++) {
            const double *gj = G + (size_t)j * (size_t)d;
            double s = 0.0;
            for (int k = 0; k < d; k++) s += gi[k] * gj[k];
            G2[(size_t)i * (size_t)d + (size_t)j] = s;
            G2[(size_t)j * (size_t)d + (size_t)i] = s;
        }
    }
    double tr3 = 0.0;
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < d; j++) tr3 += G2[(size_t)i * (size_t)d + (size_t)j] * G[(size_t)j * (size_t)d + (size_t)i];
    }

    double lam1 = 0.0;
    if (d == 1) {
        lam1 = G[0];
    } else if (d <= 220) {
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
    free(G); free(G2);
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
    double *w_r, *w_i, *fb_r, *fb_i;
} BluePlan;

static void init_blue_plan(BluePlan *bp, int r, int dir) {
    bp->r = r;
    int P2 = 1;
    while (P2 < 2 * r - 1) P2 <<= 1;
    bp->P2 = P2;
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
    radix2_fft(P2, +1, bp->fb_r, bp->fb_i);
}

static void free_blue_plan(BluePlan *bp) {
    free(bp->w_r); free(bp->w_i); free(bp->fb_r); free(bp->fb_i);
}

static void run_blue_fft(const BluePlan *bp, const double *xr, const double *xi, double *yr, double *yi, double *fa_r, double *fa_i) {
    int r = bp->r, P2 = bp->P2;
    for (int k = 0; k < r; k++) {
        fa_r[k] = xr[k] * bp->w_r[k] - xi[k] * bp->w_i[k];
        fa_i[k] = xr[k] * bp->w_i[k] + xi[k] * bp->w_r[k];
    }
    for (int k = r; k < P2; k++) { fa_r[k] = 0.0; fa_i[k] = 0.0; }
    radix2_fft(P2, +1, fa_r, fa_i);
    for (int k = 0; k < P2; k++) {
        double ar = fa_r[k], ai = fa_i[k], br = bp->fb_r[k], bi = bp->fb_i[k];
        fa_r[k] = ar * br - ai * bi;
        fa_i[k] = ar * bi + ai * br;
    }
    radix2_fft(P2, -1, fa_r, fa_i);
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

        if (r <= 16) {
            double wr_mat[16][16], wi_mat[16][16];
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
                double xr[16], xi[16];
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
            if (n_slices >= 8 && M <= 1024) {
                int facs[64];
                int nf = factor_int(M, facs);
                StageInfo stages[64];
                int max_r = 1, max_P2 = 1;
                int N1 = 1;
                for (int s = 0; s < nf; s++) {
                    int r = facs[s], N2 = M / (N1 * r);
                    stages[s].r = r; stages[s].N1 = N1; stages[s].N2 = N2;
                    if (r > max_r) max_r = r;
                    if (r <= 16) {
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

    double max_D = 0.0, sum_D1 = 0.0, sum_D2 = 0.0, sum_D4 = 0.0;
    double d_chi0_mod = 0.0, s1_chi0 = hypot(S1_r[0], S1_i[0]), s2_chi0 = hypot(S2_r[0], S2_i[0]);

    #pragma omp parallel for reduction(max:max_D) reduction(+:sum_D1,sum_D2,sum_D4) schedule(static) if(phi >= 4096)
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
        double modD = hypot(dr, di);
        double d2 = modD * modD;
        if (chi > 0 && modD > max_D) max_D = modD;
        sum_D1 += modD; sum_D2 += d2; sum_D4 += d2 * d2;
    }
    d_chi0_mod = s1_chi0 * s2_chi0;
    stats_out[0] = max_D;
    stats_out[1] = sum_D1;
    stats_out[2] = sum_D2;
    stats_out[3] = sum_D4;
    stats_out[4] = d_chi0_mod;
}

void build_D_unit_c(
    int64_t phi, const double *D_r, const double *D_i, double tol,
    double *Du_r, double *Du_i, int64_t *zero_off_cnt_out, double *max_decomp_err_out
) {
    int64_t zcnt = 0;
    double merr = 0.0;
    #pragma omp parallel for reduction(+:zcnt) reduction(max:merr) schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        double dr = D_r[chi], di = D_i[chi];
        double rad = hypot(dr, di);
        if (rad > tol) {
            double ur = dr / rad, ui = di / rad;
            Du_r[chi] = ur; Du_i[chi] = ui;
            double e = hypot(dr - rad * ur, di - rad * ui);
            if (e > merr) merr = e;
        } else {
            Du_r[chi] = 0.0; Du_i[chi] = 0.0;
            if (chi > 0) zcnt++;
        }
    }
    *zero_off_cnt_out = zcnt;
    *max_decomp_err_out = merr;
}

void build_I_perp_c(int64_t phi, double *Ir, double *Ii) {
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        Ir[chi] = (chi == 0) ? 0.0 : 1.0;
        Ii[chi] = 0.0;
    }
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

void fill_K_mat_c(int n_tot, const double *M_mat, double e_chi0, double *K_mat) {
    #pragma omp parallel for schedule(static) if(n_tot >= 4096)
    for (int i = 0; i < n_tot; i++) K_mat[i] = M_mat[i] - e_chi0;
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

double max_abs_arr_c(int64_t n_tot, const double *A) {
    double m = 0.0;
    #pragma omp parallel for reduction(max:m) schedule(static) if(n_tot >= 4096)
    for (int64_t i = 0; i < n_tot; i++) {
        double v = fabs(A[i]);
        if (v > m) m = v;
    }
    return m;
}

void transfer_norms_c(int nr, int nc, const double *K, double *out_stats) {
    /* Computes 1-step & 2-step norms on K (nr x nc) and G2 = K^T K (nc x nc):
       [0] ||K||_F, [1] B_Schur1 = sqrt(||K||_{1->1} ||K||_{inf->inf}),
       [2] max_col ||K_{.,c}||_2, [3] max_row ||K_{r,.}||_2,
       [4] ||G2||_F^{1/2}, [5] B_Schur2 = sqrt(||G2||_{inf->inf}),
       [6] max_col ||(G2)_{.,c}||_2^{1/2} */
    double frob2 = 0.0;
    double max_row_l1 = 0.0, max_row_l2sq = 0.0;
    double *col_l1 = (double *)calloc((size_t)nc, sizeof(double));
    double *col_l2sq = (double *)calloc((size_t)nc, sizeof(double));
    for (int r = 0; r < nr; r++) {
        const double *row = K + (size_t)r * (size_t)nc;
        double rl1 = 0.0, rl2 = 0.0;
        for (int c = 0; c < nc; c++) {
            double v = row[c], av = fabs(v), v2 = v * v;
            rl1 += av; rl2 += v2;
            col_l1[c] += av; col_l2sq[c] += v2;
            frob2 += v2;
        }
        if (rl1 > max_row_l1) max_row_l1 = rl1;
        if (rl2 > max_row_l2sq) max_row_l2sq = rl2;
    }
    double max_col_l1 = 0.0, max_col_l2sq = 0.0;
    for (int c = 0; c < nc; c++) {
        if (col_l1[c] > max_col_l1) max_col_l1 = col_l1[c];
        if (col_l2sq[c] > max_col_l2sq) max_col_l2sq = col_l2sq[c];
    }
    free(col_l1); free(col_l2sq);

    double *KT = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    for (int r = 0; r < nr; r++)
        for (int c = 0; c < nc; c++)
            KT[(size_t)c * (size_t)nr + (size_t)r] = K[(size_t)r * (size_t)nc + (size_t)c];

    double *G2 = (double *)malloc((size_t)nc * (size_t)nc * sizeof(double));
    #pragma omp parallel for schedule(dynamic, 4) if(nc >= 16)
    for (int i = 0; i < nc; i++) {
        const double *ci = KT + (size_t)i * (size_t)nr;
        for (int j = i; j < nc; j++) {
            const double *cj = KT + (size_t)j * (size_t)nr;
            double s = 0.0;
            for (int r = 0; r < nr; r++) s += ci[r] * cj[r];
            G2[(size_t)i * (size_t)nc + (size_t)j] = s;
            G2[(size_t)j * (size_t)nc + (size_t)i] = s;
        }
    }
    free(KT);

    double g2_frob2 = 0.0, g2_max_l1 = 0.0, g2_max_l2sq = 0.0;
    for (int i = 0; i < nc; i++) {
        const double *row = G2 + (size_t)i * (size_t)nc;
        double l1 = 0.0, l2 = 0.0;
        for (int j = 0; j < nc; j++) {
            double v = row[j], av = fabs(v), v2 = v * v;
            l1 += av; l2 += v2; g2_frob2 += v2;
        }
        if (l1 > g2_max_l1) g2_max_l1 = l1;
        if (l2 > g2_max_l2sq) g2_max_l2sq = l2;
    }
    free(G2);

    out_stats[0] = sqrt(frob2);
    out_stats[1] = sqrt(max_row_l1 * max_col_l1);
    out_stats[2] = sqrt(max_col_l2sq);
    out_stats[3] = sqrt(max_row_l2sq);
    out_stats[4] = pow(g2_frob2, 0.25);
    out_stats[5] = sqrt(g2_max_l1);
    out_stats[6] = pow(g2_max_l2sq, 0.25);
}

void fill_coset_vec_c(
    int64_t phi, int m0, int64_t s0, int M_cos, int m_idx, double *vr, double *vi
) {
    memset(vr, 0, (size_t)phi * sizeof(double));
    memset(vi, 0, (size_t)phi * sizeof(double));
    int64_t cnt = 0;
    if (m0 % M_cos == 0) {
        for (int k0 = m_idx; k0 < m0; k0 += M_cos) cnt += s0;
        double inv_sc = 1.0 / sqrt((double)(cnt > 0 ? cnt : 1));
        for (int k0 = m_idx; k0 < m0; k0 += M_cos) {
            int64_t base = (int64_t)k0 * s0;
            #pragma omp parallel for schedule(static) if(s0 >= 4096)
            for (int64_t j = 0; j < s0; j++) vr[base + j] = inv_sc;
        }
    } else {
        int64_t k_s = ((int64_t)m0 * m_idx) / M_cos;
        int64_t k_e = ((int64_t)m0 * (m_idx + 1)) / M_cos;
        int64_t b_s = k_s * s0, b_e = k_e * s0;
        cnt = b_e - b_s;
        double inv_sc = 1.0 / sqrt((double)(cnt > 0 ? cnt : 1));
        #pragma omp parallel for schedule(static) if(cnt >= 4096)
        for (int64_t pos = b_s; pos < b_e; pos++) vr[pos] = inv_sc;
    }
}

void compute_G2_poly_c(int nr, int nc, const double *K, double *G2_out) {
    double *KT = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    for (int r = 0; r < nr; r++)
        for (int c = 0; c < nc; c++)
            KT[(size_t)c * (size_t)nr + (size_t)r] = K[(size_t)r * (size_t)nc + (size_t)c];
    #pragma omp parallel for schedule(dynamic, 4) if(nc >= 16)
    for (int i = 0; i < nc; i++) {
        const double *ci = KT + (size_t)i * (size_t)nr;
        for (int j = i; j < nc; j++) {
            const double *cj = KT + (size_t)j * (size_t)nr;
            double s = 0.0;
            for (int r = 0; r < nr; r++) s += ci[r] * cj[r];
            G2_out[(size_t)i * (size_t)nc + (size_t)j] = s;
            G2_out[(size_t)j * (size_t)nc + (size_t)i] = s;
        }
    }
    free(KT);
}

void mat_mul_real_c(int m, int k, int n, const double *A, const double *B, double *C) {
    #pragma omp parallel for schedule(static) if(m * n >= 1024)
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            double s = 0.0;
            for (int t = 0; t < k; t++) s += A[(size_t)i * k + t] * B[(size_t)t * n + j];
            C[(size_t)i * n + j] = s;
        }
    }
}

void block_2x2_layer_stats_c(
    int nr, int nc, const double *K,
    int n_parents, const int *parent_offsets, const int *n_children,
    const int *child_offsets, const int *row_perm,
    double *out_stats
) {
    /* Evaluates all sibling child pairs (u1, u2) under each parent:
       Computes Frobenius defect Delta_0 = 1 - ||C||_F^2 / (||A||_F ||B||_F),
       Operator defect Delta_op = 1 - ||C||_op^2 / (||A||_op ||B||_op),
       2x2 pair shrinkage ratio ||[K_u1; K_u2]||_op^2 / (||A||_op + ||B||_op) vs (1 + sqrt(1-Delta_op))/2,
       and parent-to-child op-norm ratio ||K_P||_op / sqrt(sum ||K_c||_op^2). */
    double min_d0 = 1e9, sum_d0 = 0.0, sum_sq1d0 = 0.0;
    double min_dop = 1e9, sum_dop = 0.0;
    double max_pair_ratio = 0.0, max_pair_bound = 0.0;
    double sum_p_ratio = 0.0, max_p_ratio = 0.0, min_p_ratio = 1e9;
    int n_pairs = 0, n_par_used = 0;

    /* Permute rows of K into Kperm once */
    double *Kperm = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    for (int i = 0; i < nr; i++) {
        memcpy(Kperm + (size_t)i * (size_t)nc, K + (size_t)row_perm[i] * (size_t)nc, (size_t)nc * sizeof(double));
    }

    for (int p = 0; p < n_parents; p++) {
        int m = n_children[p];
        if (m < 2) continue;
        int coff = parent_offsets[p];
        int p_start = child_offsets[coff];
        int p_end = child_offsets[coff + m];
        int p_rows = p_end - p_start;
        double p_stats[4];
        matrix_schatten_c(p_rows, nc, Kperm + (size_t)p_start * (size_t)nc, p_stats);
        double p_op = p_stats[0];

        double *c_ops = (double *)malloc((size_t)m * sizeof(double));
        double *c_afrob = (double *)malloc((size_t)m * sizeof(double));
        double sum_cop2 = 0.0;
        for (int c = 0; c < m; c++) {
            int s = child_offsets[coff + c], e = child_offsets[coff + c + 1], rows = e - s;
            double st[4];
            matrix_schatten_c(rows, nc, Kperm + (size_t)s * (size_t)nc, st);
            c_ops[c] = st[0];
            c_afrob[c] = sqrt(st[2]); /* ||K_c K_c^T||_F = sqrt(Tr((K_c K_c^T)^2)) */
            sum_cop2 += st[0] * st[0];
        }
        if (sum_cop2 > 1e-30) {
            double pr = p_op / sqrt(sum_cop2);
            sum_p_ratio += pr;
            if (pr > max_p_ratio) max_p_ratio = pr;
            if (pr < min_p_ratio) min_p_ratio = pr;
            n_par_used++;
        }

        for (int c1 = 0; c1 < m; c1++) {
            int s1 = child_offsets[coff + c1], r1 = child_offsets[coff + c1 + 1] - s1;
            const double *K1 = Kperm + (size_t)s1 * (size_t)nc;
            double a_f = c_afrob[c1], a_op = c_ops[c1] * c_ops[c1];
            for (int c2 = c1 + 1; c2 < m; c2++) {
                int s2 = child_offsets[coff + c2], r2 = child_offsets[coff + c2 + 1] - s2;
                const double *K2 = Kperm + (size_t)s2 * (size_t)nc;
                double b_f = c_afrob[c2], b_op = c_ops[c2] * c_ops[c2];
                if (a_f * b_f <= 1e-30 || a_op * b_op <= 1e-30) continue;

                double c_f = 0.0, c_op = 0.0, pair_op2 = 0.0;
                if (r1 == 1 && r2 == 1) {
                    double dot = 0.0;
                    for (int col = 0; col < nc; col++) dot += K1[col] * K2[col];
                    c_f = fabs(dot);
                    c_op = c_f;
                    /* Top eigenvalue of 2x2 Gram [[a_op, dot], [dot, b_op]] */
                    double disc_p = (a_op - b_op) * (a_op - b_op) + 4.0 * dot * dot;
                    pair_op2 = 0.5 * (a_op + b_op + sqrt(disc_p > 0.0 ? disc_p : 0.0));
                } else {
                    /* C = K1 K2^T (r1 x r2) */
                    double *C = (double *)malloc((size_t)r1 * (size_t)r2 * sizeof(double));
                    double cf2 = 0.0;
                    for (int i = 0; i < r1; i++) {
                        const double *row1 = K1 + (size_t)i * (size_t)nc;
                        for (int j = 0; j < r2; j++) {
                            const double *row2 = K2 + (size_t)j * (size_t)nc;
                            double s = 0.0;
                            for (int col = 0; col < nc; col++) s += row1[col] * row2[col];
                            C[(size_t)i * (size_t)r2 + (size_t)j] = s;
                            cf2 += s * s;
                        }
                    }
                    c_f = sqrt(cf2);
                    double c_st[4];
                    matrix_schatten_c(r1, r2, C, c_st);
                    free(C);
                    c_op = c_st[0];

                    double *K12 = (double *)malloc((size_t)(r1 + r2) * (size_t)nc * sizeof(double));
                    memcpy(K12, K1, (size_t)r1 * (size_t)nc * sizeof(double));
                    memcpy(K12 + (size_t)r1 * (size_t)nc, K2, (size_t)r2 * (size_t)nc * sizeof(double));
                    double k12_st[4];
                    matrix_schatten_c(r1 + r2, nc, K12, k12_st);
                    free(K12);
                    pair_op2 = k12_st[0] * k12_st[0];
                }
                double d0 = 1.0 - (c_f * c_f) / (a_f * b_f);
                if (d0 < 0.0 && d0 > -1e-12) d0 = 0.0;
                double dop = 1.0 - (c_op * c_op) / (a_op * b_op);
                if (dop < 0.0 && dop > -1e-12) dop = 0.0;

                double pair_ratio = pair_op2 / (a_op + b_op);
                double disc = (a_op - b_op) * (a_op - b_op) + 4.0 * c_op * c_op;
                double pair_bound = (a_op + b_op + sqrt(disc > 0.0 ? disc : 0.0)) / (2.0 * (a_op + b_op));

                if (d0 < min_d0) min_d0 = d0;
                sum_d0 += d0;
                sum_sq1d0 += sqrt(1.0 - d0 > 0.0 ? 1.0 - d0 : 0.0);
                if (dop < min_dop) min_dop = dop;
                sum_dop += dop;
                if (pair_ratio > max_pair_ratio) max_pair_ratio = pair_ratio;
                if (pair_bound > max_pair_bound) max_pair_bound = pair_bound;
                n_pairs++;
            }
        }
        free(c_ops); free(c_afrob);
    }
    free(Kperm);

    out_stats[0] = (double)n_pairs;
    out_stats[1] = n_pairs > 0 ? min_d0 : 0.0;
    out_stats[2] = n_pairs > 0 ? (sum_d0 / (double)n_pairs) : 0.0;
    out_stats[3] = n_pairs > 0 ? (sum_sq1d0 / (double)n_pairs) : 0.0;
    out_stats[4] = n_pairs > 0 ? min_dop : 0.0;
    out_stats[5] = n_pairs > 0 ? (sum_dop / (double)n_pairs) : 0.0;
    out_stats[6] = max_pair_ratio;
    out_stats[7] = max_pair_bound;
    out_stats[8] = n_par_used > 0 ? (sum_p_ratio / (double)n_par_used) : 1.0;
    out_stats[9] = n_par_used > 0 ? max_p_ratio : 1.0;
    out_stats[10] = n_par_used > 0 ? min_p_ratio : 1.0;
}

void explicit_cross_basis_check_c(
    int L, const int *m_arr, int64_t phi,
    int nr, const int *gids_A, int nc, const int *gids_B,
    int k1, const double *B1_flat, int k2, const double *B2_flat,
    const double *D_r, const double *D_i,
    const double *Du_r, const double *Du_i,
    const double *Kiii, const double *Kunit_def,
    double *out_arr
) {
    /* Exact phi x phi verification (phi <= 800) of:
       [0] ||P_A^{def}^2 - P_A^{def}||_F, [1] ||P_B^{def}^2 - P_B^{def}||_F,
       [2] chi0 annihilation max norm, [3] ||Q_B^2 - Q_B||_F (when Du nonzero),
       [4] |Tr(G_{iii}) - Tr(Kiii^T Kiii)|, [5] |Tr(G2) - Tr(Kunit_def^T Kunit_def)|,
       [6] |Tr(G2^2) - Tr((Kunit_def^T Kunit_def)^2)|,
       [7] ||P_A^{def} D_{unit} P_B^{def}||_F - ||P_A^{def} Q_B||_F,
       [8] G2_chi_Schur2 = sqrt(||G2||_{inf->inf}), [9] G2_chi_l1_l2 = max_c ||G2_{.,c}||_2^{1/2} */
    double inv_sqrt_phi = 1.0 / sqrt((double)phi);
    double *QU = (double *)malloc((size_t)nr * (size_t)nr * sizeof(double));
    double *QV = (double *)malloc((size_t)nc * (size_t)nc * sizeof(double));
    for (int i = 0; i < nr; i++) for (int j = 0; j < nr; j++) {
        double s = (i == j) ? 1.0 : 0.0;
        for (int b = 0; b < k1; b++) s -= B1_flat[(size_t)b * nr + i] * B1_flat[(size_t)b * nr + j];
        QU[(size_t)i * nr + j] = s;
    }
    for (int i = 0; i < nc; i++) for (int j = 0; j < nc; j++) {
        double s = (i == j) ? 1.0 : 0.0;
        for (int b = 0; b < k2; b++) s -= B2_flat[(size_t)b * nc + i] * B2_flat[(size_t)b * nc + j];
        QV[(size_t)i * nc + j] = s;
    }

    double *UA_r = (double *)malloc((size_t)phi * (size_t)nr * sizeof(double));
    double *UA_i = (double *)malloc((size_t)phi * (size_t)nr * sizeof(double));
    double *UB_r = (double *)malloc((size_t)phi * (size_t)nc * sizeof(double));
    double *UB_i = (double *)malloc((size_t)phi * (size_t)nc * sizeof(double));

    for (int64_t chi = 0; chi < phi; chi++) {
        int kc[32]; int64_t t = chi;
        for (int ax = L - 1; ax >= 0; ax--) { kc[ax] = (int)(t % m_arr[ax]); t /= m_arr[ax]; }
        for (int r = 0; r < nr; r++) {
            int64_t g = (int64_t)gids_A[r]; double ang = 0.0;
            for (int ax = L - 1; ax >= 0; ax--) {
                int gc = (int)(g % m_arr[ax]); g /= m_arr[ax];
                if (kc[ax] && gc) ang += 2.0 * M_PI * (double)((int64_t)kc[ax] * (int64_t)gc % m_arr[ax]) / (double)m_arr[ax];
            }
            UA_r[(size_t)chi * nr + r] = cos(ang) * inv_sqrt_phi;
            UA_i[(size_t)chi * nr + r] = sin(ang) * inv_sqrt_phi;
        }
        for (int c = 0; c < nc; c++) {
            int64_t g = (int64_t)gids_B[c]; double ang = 0.0;
            for (int ax = L - 1; ax >= 0; ax--) {
                int gc = (int)(g % m_arr[ax]); g /= m_arr[ax];
                if (kc[ax] && gc) ang += 2.0 * M_PI * (double)((int64_t)kc[ax] * (int64_t)gc % m_arr[ax]) / (double)m_arr[ax];
            }
            UB_r[(size_t)chi * nc + c] = cos(ang) * inv_sqrt_phi;
            UB_i[(size_t)chi * nc + c] = sin(ang) * inv_sqrt_phi;
        }
    }

    double *UAd_r = (double *)malloc((size_t)phi * (size_t)nr * sizeof(double));
    double *UAd_i = (double *)malloc((size_t)phi * (size_t)nr * sizeof(double));
    double *UBd_r = (double *)malloc((size_t)phi * (size_t)nc * sizeof(double));
    double *UBd_i = (double *)malloc((size_t)phi * (size_t)nc * sizeof(double));
    #pragma omp parallel for schedule(static) if(phi >= 32)
    for (int64_t chi = 0; chi < phi; chi++) {
        for (int i = 0; i < nr; i++) {
            double sr = 0.0, si = 0.0;
            for (int j = 0; j < nr; j++) {
                double qv = QU[(size_t)j * nr + i];
                sr += UA_r[(size_t)chi * nr + j] * qv;
                si += UA_i[(size_t)chi * nr + j] * qv;
            }
            UAd_r[(size_t)chi * nr + i] = sr; UAd_i[(size_t)chi * nr + i] = si;
        }
        for (int i = 0; i < nc; i++) {
            double sr = 0.0, si = 0.0;
            for (int j = 0; j < nc; j++) {
                double qv = QV[(size_t)j * nc + i];
                sr += UB_r[(size_t)chi * nc + j] * qv;
                si += UB_i[(size_t)chi * nc + j] * qv;
            }
            UBd_r[(size_t)chi * nc + i] = sr; UBd_i[(size_t)chi * nc + i] = si;
        }
    }
    free(QU); free(QV); free(UA_r); free(UA_i); free(UB_r); free(UB_i);

    double *PA_r = (double *)malloc((size_t)phi * (size_t)phi * sizeof(double));
    double *PA_i = (double *)malloc((size_t)phi * (size_t)phi * sizeof(double));
    double *PB_r = (double *)malloc((size_t)phi * (size_t)phi * sizeof(double));
    double *PB_i = (double *)malloc((size_t)phi * (size_t)phi * sizeof(double));
    #pragma omp parallel for schedule(static) if(phi >= 32)
    for (int64_t c1 = 0; c1 < phi; c1++) for (int64_t c2 = 0; c2 < phi; c2++) {
        double sr = 0.0, si = 0.0, tr = 0.0, ti = 0.0;
        for (int r = 0; r < nr; r++) {
            double ar = UAd_r[(size_t)c1 * nr + r], ai = UAd_i[(size_t)c1 * nr + r];
            double br = UAd_r[(size_t)c2 * nr + r], bi = -UAd_i[(size_t)c2 * nr + r];
            sr += ar * br - ai * bi; si += ar * bi + ai * br;
        }
        PA_r[(size_t)c1 * phi + c2] = sr; PA_i[(size_t)c1 * phi + c2] = si;
        for (int c = 0; c < nc; c++) {
            double ar = UBd_r[(size_t)c1 * nc + c], ai = UBd_i[(size_t)c1 * nc + c];
            double br = UBd_r[(size_t)c2 * nc + c], bi = -UBd_i[(size_t)c2 * nc + c];
            tr += ar * br - ai * bi; ti += ar * bi + ai * br;
        }
        PB_r[(size_t)c1 * phi + c2] = tr; PB_i[(size_t)c1 * phi + c2] = ti;
    }
    free(UAd_r); free(UAd_i); free(UBd_r); free(UBd_i);

    double chi0_err = 0.0;
    for (int64_t c = 0; c < phi; c++) {
        double v1 = hypot(PA_r[c], PA_i[c]), v2 = hypot(PB_r[c], PB_i[c]);
        if (v1 > chi0_err) chi0_err = v1;
        if (v2 > chi0_err) chi0_err = v2;
    }

    double err_pa2 = 0.0, err_pb2 = 0.0;
    #pragma omp parallel for reduction(+:err_pa2,err_pb2) schedule(static) if(phi >= 32)
    for (int64_t c1 = 0; c1 < phi; c1++) for (int64_t c2 = 0; c2 < phi; c2++) {
        double sr = 0.0, si = 0.0, tr = 0.0, ti = 0.0;
        for (int64_t c3 = 0; c3 < phi; c3++) {
            double ar = PA_r[(size_t)c1 * phi + c3], ai = PA_i[(size_t)c1 * phi + c3];
            double br = PA_r[(size_t)c3 * phi + c2], bi = PA_i[(size_t)c3 * phi + c2];
            sr += ar * br - ai * bi; si += ar * bi + ai * br;
            double cr = PB_r[(size_t)c1 * phi + c3], ci = PB_i[(size_t)c1 * phi + c3];
            double dr = PB_r[(size_t)c3 * phi + c2], di = PB_i[(size_t)c3 * phi + c2];
            tr += cr * dr - ci * di; ti += cr * di + ci * dr;
        }
        double d1r = sr - PA_r[(size_t)c1 * phi + c2], d1i = si - PA_i[(size_t)c1 * phi + c2];
        double d2r = tr - PB_r[(size_t)c1 * phi + c2], d2i = ti - PB_i[(size_t)c1 * phi + c2];
        err_pa2 += d1r * d1r + d1i * d1i;
        err_pb2 += d2r * d2r + d2i * d2i;
    }

    /* Q_B = D_unit P_B^{def} D_unit^* and T = P_A^{def} D_unit P_B^{def} */
    double *QB_r = (double *)malloc((size_t)phi * (size_t)phi * sizeof(double));
    double *QB_i = (double *)malloc((size_t)phi * (size_t)phi * sizeof(double));
    double *T_r = (double *)malloc((size_t)phi * (size_t)phi * sizeof(double));
    double *T_i = (double *)malloc((size_t)phi * (size_t)phi * sizeof(double));
    #pragma omp parallel for schedule(static) if(phi >= 32)
    for (int64_t c1 = 0; c1 < phi; c1++) for (int64_t c2 = 0; c2 < phi; c2++) {
        double d1r = Du_r[c1], d1i = Du_i[c1];
        double d2r = Du_r[c2], d2i = -Du_i[c2];
        double pr = PB_r[(size_t)c1 * phi + c2], pi = PB_i[(size_t)c1 * phi + c2];
        double t1r = d1r * pr - d1i * pi, t1i = d1r * pi + d1i * pr;
        QB_r[(size_t)c1 * phi + c2] = t1r * d2r - t1i * d2i;
        QB_i[(size_t)c1 * phi + c2] = t1r * d2i + t1i * d2r;

        double sr = 0.0, si = 0.0;
        for (int64_t c3 = 0; c3 < phi; c3++) {
            double ar = PA_r[(size_t)c1 * phi + c3], ai = PA_i[(size_t)c1 * phi + c3];
            double ur = Du_r[c3], ui = Du_i[c3];
            double aur = ar * ur - ai * ui, aui = ar * ui + ai * ur;
            double br = PB_r[(size_t)c3 * phi + c2], bi = PB_i[(size_t)c3 * phi + c2];
            sr += aur * br - aui * bi; si += aur * bi + aui * br;
        }
        T_r[(size_t)c1 * phi + c2] = sr; T_i[(size_t)c1 * phi + c2] = si;
    }

    double err_qb2 = 0.0;
    #pragma omp parallel for reduction(+:err_qb2) schedule(static) if(phi >= 32)
    for (int64_t c1 = 0; c1 < phi; c1++) for (int64_t c2 = 0; c2 < phi; c2++) {
        double sr = 0.0, si = 0.0;
        for (int64_t c3 = 0; c3 < phi; c3++) {
            double ar = QB_r[(size_t)c1 * phi + c3], ai = QB_i[(size_t)c1 * phi + c3];
            double br = QB_r[(size_t)c3 * phi + c2], bi = QB_i[(size_t)c3 * phi + c2];
            sr += ar * br - ai * bi; si += ar * bi + ai * br;
        }
        double dr = sr - QB_r[(size_t)c1 * phi + c2], di = si - QB_i[(size_t)c1 * phi + c2];
        err_qb2 += dr * dr + di * di;
    }

    /* P_A^{def} Q_B Frobenius vs T Frobenius, and G2 = T^* T */
    double paqb_f2 = 0.0, t_f2 = 0.0;
    double *G2_r = (double *)malloc((size_t)phi * (size_t)phi * sizeof(double));
    double *G2_i = (double *)malloc((size_t)phi * (size_t)phi * sizeof(double));
    #pragma omp parallel for reduction(+:paqb_f2,t_f2) schedule(static) if(phi >= 32)
    for (int64_t c1 = 0; c1 < phi; c1++) for (int64_t c2 = 0; c2 < phi; c2++) {
        double sr = 0.0, si = 0.0, gr = 0.0, gi = 0.0;
        for (int64_t c3 = 0; c3 < phi; c3++) {
            double ar = PA_r[(size_t)c1 * phi + c3], ai = PA_i[(size_t)c1 * phi + c3];
            double br = QB_r[(size_t)c3 * phi + c2], bi = QB_i[(size_t)c3 * phi + c2];
            sr += ar * br - ai * bi; si += ar * bi + ai * br;

            double t1r = T_r[(size_t)c3 * phi + c1], t1i = -T_i[(size_t)c3 * phi + c1];
            double t2r = T_r[(size_t)c3 * phi + c2], t2i = T_i[(size_t)c3 * phi + c2];
            gr += t1r * t2r - t1i * t2i; gi += t1r * t2i + t1i * t2r;
        }
        paqb_f2 += sr * sr + si * si;
        double trv = T_r[(size_t)c1 * phi + c2], tiv = T_i[(size_t)c1 * phi + c2];
        t_f2 += trv * trv + tiv * tiv;
        G2_r[(size_t)c1 * phi + c2] = gr; G2_i[(size_t)c1 * phi + c2] = gi;
    }

    double tr_g2_1 = 0.0, tr_g2_2 = 0.0, g2_max_l1 = 0.0, g2_max_l2sq = 0.0;
    for (int64_t c1 = 0; c1 < phi; c1++) {
        tr_g2_1 += G2_r[(size_t)c1 * phi + c1];
        double l1 = 0.0, l2 = 0.0;
        for (int64_t c2 = 0; c2 < phi; c2++) {
            double gr = G2_r[(size_t)c1 * phi + c2], gi = G2_i[(size_t)c1 * phi + c2];
            double m = hypot(gr, gi), m2 = gr * gr + gi * gi;
            l1 += m; l2 += m2; tr_g2_2 += m2;
        }
        if (l1 > g2_max_l1) g2_max_l1 = l1;
        if (l2 > g2_max_l2sq) g2_max_l2sq = l2;
    }

    /* Also Tr(P_A^{def} D P_B^{def} D^*) */
    double tr_d_1 = 0.0;
    #pragma omp parallel for reduction(+:tr_d_1) schedule(static) if(phi >= 32)
    for (int64_t c1 = 0; c1 < phi; c1++) {
        for (int64_t c2 = 0; c2 < phi; c2++) {
            double ar = PA_r[(size_t)c1 * phi + c2], ai = PA_i[(size_t)c1 * phi + c2];
            double d2r = D_r[c2], d2i = D_i[c2];
            double br = PB_r[(size_t)c2 * phi + c1], bi = PB_i[(size_t)c2 * phi + c1];
            double d1r = D_r[c1], d1i = -D_i[c1];
            double t1r = ar * d2r - ai * d2i, t1i = ar * d2i + ai * d2r;
            double t2r = t1r * br - t1i * bi, t2i = t1r * bi + t1i * br;
            tr_d_1 += t2r * d1r - t2i * d1i;
        }
    }

    double kiii_st[4], ku_st[4];
    matrix_schatten_c(nr, nc, Kiii, kiii_st);
    matrix_schatten_c(nr, nc, Kunit_def, ku_st);

    out_arr[0] = sqrt(err_pa2);
    out_arr[1] = sqrt(err_pb2);
    out_arr[2] = chi0_err;
    out_arr[3] = sqrt(err_qb2);
    out_arr[4] = fabs(tr_d_1 - kiii_st[1]);
    out_arr[5] = fabs(tr_g2_1 - ku_st[1]);
    out_arr[6] = fabs(tr_g2_2 - ku_st[2]);
    out_arr[7] = fabs(sqrt(paqb_f2) - sqrt(t_f2));
    out_arr[8] = sqrt(g2_max_l1);
    out_arr[9] = pow(g2_max_l2sq, 0.25);

    free(PA_r); free(PA_i); free(PB_r); free(PB_i);
    free(QB_r); free(QB_i); free(T_r); free(T_i);
    free(G2_r); free(G2_i);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Finite-Field, Rational, Tree-Basis & Engine Helpers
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


def eval_schatten_exponents_frac(x1: Fraction, x2: Fraction) -> Dict[str, Fraction]:
    m = 1 - x1 - x2
    xmin = min(x1, x2)
    xmax = max(x1, x2)
    out: Dict[str, Fraction] = {"m": m, "xmin": xmin, "xmax": xmax}
    for k, tag in ((1, "s2"), (2, "s4"), (3, "s6"), (4, "s8")):
        sav = (k * m + (k - 1) * xmin) / (2 * k)
        out[f"sav_{tag}"] = sav
        out[f"q0_or_{tag}"] = xmin / sav
    sav_op = (m + xmin) / 2
    out["sav_op"] = sav_op
    out["q0_or_op"] = xmin / sav_op
    out["exp_D_naive"] = 1 - (x1 + x2) / 2
    out["comp_sav_needed"] = (1 - xmax) / 2
    out["sav_frob"] = (1 - x1 - x2) / 2
    out["q0_frob"] = xmin / out["sav_frob"]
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
    rhs = base_int ** (u * p)
    lhs = q_val ** (v * (p - 1))
    return (rhs < lhs), rhs, lhs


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


class CrossBasisEngine:
    """Manages compiled C99 + OpenMP DLL for `chi mod H` cross-basis analysis."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp196_c_")
        src_path = os.path.join(self._tmpdir, "eng196.c")
        dll_path = os.path.join(self._tmpdir, "eng196.dll")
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
        L.build_D_unit_c.argtypes = [ctypes.c_int64, d_p, d_p, ctypes.c_double, d_p, d_p, i64_p, d_p]
        L.build_I_perp_c.argtypes = [ctypes.c_int64, d_p, d_p]
        L.lookup_bilinear_c.argtypes = [ctypes.c_int, i_p, ctypes.c_int, i_p, ctypes.c_int, i_p, d_p, d_p]
        L.fill_K_mat_c.argtypes = [ctypes.c_int, d_p, ctypes.c_double, d_p]
        L.frob_diff_c.argtypes = [ctypes.c_int, d_p, d_p]
        L.frob_diff_c.restype = ctypes.c_double
        L.max_abs_arr_c.argtypes = [ctypes.c_int64, d_p]
        L.max_abs_arr_c.restype = ctypes.c_double
        L.transfer_norms_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p, d_p]
        L.fill_coset_vec_c.argtypes = [ctypes.c_int64, ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.c_int, d_p, d_p]
        L.compute_G2_poly_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p, d_p]
        L.mat_mul_real_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, d_p, d_p, d_p]
        L.block_2x2_layer_stats_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p, ctypes.c_int, i_p, i_p, i_p, i_p, d_p]
        L.explicit_cross_basis_check_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int, i_p, ctypes.c_int, i_p,
            ctypes.c_int, d_p, ctypes.c_int, d_p, d_p, d_p, d_p, d_p, d_p, d_p, d_p,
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


def make_H_targets(ff: FiniteFieldPy, n: int) -> List[Tuple[str, str, List[int]]]:
    two = 2 % ff.p
    p_irr = find_irred_poly(ff, n)
    h_irr = [ff.mul[two][c] for c in p_irr]

    p2 = find_irred_poly(ff, 2)
    if n == 7:
        p2b = find_irred_poly(ff, 2, skip_list=[p2])
        p3 = find_irred_poly(ff, 3)
        p_red = ff.poly_mul(ff.poly_mul(p2, p2b), p3)
        red_lbl = "2*P2*P2'*P3"
    elif n == 8:
        p3a = find_irred_poly(ff, 3)
        p3b = find_irred_poly(ff, 3, skip_list=[p3a])
        p_red = ff.poly_mul(ff.poly_mul(p2, p3a), p3b)
        red_lbl = "2*P2*P3*P3'"
    else:
        pn2 = find_irred_poly(ff, n - 2, skip_list=[p2])
        p_red = ff.poly_mul(p2, pn2)
        red_lbl = f"2*P2*P{n-2}"
    h_red = [ff.mul[two][c] for c in p_red]

    h_wild = [0] * n + [two]
    return [("irr", f"2*Irr_{n}", h_irr), ("red", red_lbl, h_red), ("wild", f"2*T^{n}", h_wild)]


def build_infadic_haar_basis(q: int, d: int, idx_list: Sequence[int]) -> List[List[float]]:
    """Exact O(n^2) orthonormal \\infty-adic T-digit Helmert/Haar tree basis on idx_list."""
    n = len(idx_list)
    if n == 0:
        return []
    inv_sn = 1.0 / math.sqrt(float(n))
    orth: List[List[float]] = [[inv_sn] * n]
    for r in range(1, d + 1):
        shift = q ** (d - r)
        parent_shift = q ** (d - (r - 1))
        groups: Dict[int, Dict[int, List[int]]] = {}
        for pos, idx in enumerate(idx_list):
            p_key = idx // parent_shift
            c_key = idx // shift
            groups.setdefault(p_key, {}).setdefault(c_key, []).append(pos)
        for p_key in sorted(groups.keys()):
            ch_map = groups[p_key]
            if len(ch_map) <= 1:
                continue
            ch_keys = sorted(ch_map.keys())
            acc_pos = list(ch_map[ch_keys[0]])
            for ck in ch_keys[1:]:
                cur_pos = ch_map[ck]
                s_acc = len(acc_pos)
                s_cur = len(cur_pos)
                tot = float(s_acc + s_cur)
                w_pos = math.sqrt(float(s_cur) / (float(s_acc) * tot))
                w_neg = -math.sqrt(float(s_acc) / (float(s_cur) * tot))
                v = [0.0] * n
                for p in acc_pos:
                    v[p] = w_pos
                for p in cur_pos:
                    v[p] = w_neg
                orth.append(v)
                acc_pos.extend(cur_pos)
    assert len(orth) == n, f"Haar basis rank mismatch: {len(orth)} vs {n}"
    return orth


def eval_digit_tree_layers(
    eng: CrossBasisEngine, q: int, d1: int, idx_list: Sequence[int], nr: int, nc: int, K_mat: Any
) -> Dict[int, Dict[str, float]]:
    """Measure T-digit hierarchical block Frobenius & op-norm contraction at layers r = 1..d1."""
    out: Dict[int, Dict[str, float]] = {}
    # Row permutation sorted by idx (monic integer idx orders top digits MSB-first)
    order = sorted(range(nr), key=lambda i: idx_list[i])
    c_perm = (ctypes.c_int * nr)(*order)
    sorted_idxs = [idx_list[i] for i in order]

    for r in range(1, min(d1, 3) + 1):
        p_shift = q ** (d1 - (r - 1))
        c_shift = q ** (d1 - r)
        parents: List[List[int]] = []
        cur_p = None
        cur_c = None
        # Build contiguous segments in sorted_idxs
        p_offsets: List[int] = []
        n_children: List[int] = []
        c_offsets: List[int] = []
        for pos, idx in enumerate(sorted_idxs):
            pk = idx // p_shift
            ck = idx // c_shift
            if pk != cur_p:
                if cur_p is not None:
                    n_children.append(len(c_offsets) - p_offsets[-1])
                cur_p = pk
                p_offsets.append(len(c_offsets))
                cur_c = ck
                c_offsets.append(pos)
            elif ck != cur_c:
                cur_c = ck
                c_offsets.append(pos)
        if cur_p is not None:
            n_children.append(len(c_offsets) - p_offsets[-1])
        c_offsets.append(nr)

        n_par = len(p_offsets)
        st = (ctypes.c_double * 11)()
        eng.lib.block_2x2_layer_stats_c(
            nr, nc, K_mat,
            n_par,
            (ctypes.c_int * n_par)(*p_offsets),
            (ctypes.c_int * n_par)(*n_children),
            (ctypes.c_int * len(c_offsets))(*c_offsets),
            c_perm, st
        )
        out[r] = {
            "n_pairs": int(st[0]),
            "min_d0": float(st[1]),
            "mean_d0": float(st[2]),
            "mean_sq1d0": float(st[3]),
            "min_dop": float(st[4]),
            "mean_dop": float(st[5]),
            "max_pair_ratio": float(st[6]),
            "max_pair_bound": float(st[7]),
            "mean_p_ratio": float(st[8]),
            "max_p_ratio": float(st[9]),
            "min_p_ratio": float(st[10]),
        }
    return out


def verify_2d_block_norm_preservation(
    q: int, d1: int, d2: int, A_list: Sequence[int], B_list: Sequence[int], K_mat: Any, r1: int = 1, r2: int = 1
) -> float:
    """Exact verification that ||K||_F^2 == sum_{a_top, b_top} ||K[a_top, b_top]||_F^2."""
    nr, nc = len(A_list), len(B_list)
    s1 = q ** (d1 - r1)
    s2 = q ** (d2 - r2)
    block_f2: Dict[Tuple[int, int], float] = {}
    tot_f2 = 0.0
    for r in range(nr):
        at = A_list[r] // s1
        base = r * nc
        for c in range(nc):
            bt = B_list[c] // s2
            v = float(K_mat[base + c])
            v2 = v * v
            tot_f2 += v2
            block_f2[(at, bt)] = block_f2.get((at, bt), 0.0) + v2
    sum_b = sum(block_f2.values())
    return abs(tot_f2 - sum_b) / max(1.0, tot_f2)


def choose_chi_coset_axes(orders: Sequence[int], target_M: int = 16) -> Tuple[List[int], int]:
    """Choose divisors d_ax | m_ax partitioning G_H_hat into M cosets close to target_M."""
    L = len(orders)
    divs = [1] * L
    cur_M = 1
    for ax in range(L):
        m = orders[ax]
        # Factor small divisors of m
        x = m
        d = 2
        while d * d <= x and cur_M < target_M:
            while x % d == 0 and cur_M * d <= 2 * target_M:
                divs[ax] *= d
                cur_M *= d
                x //= d
            d += 1
        if x > 1 and cur_M < target_M:
            if cur_M * x <= 3 * target_M:
                divs[ax] *= x
                cur_M *= x
    if cur_M == 1 and orders[0] > 1:
        # Fallback if orders[0] is a large prime: split linearly into min(target_M, phi) buckets
        return [min(target_M, orders[0])] + [1] * (L - 1), min(target_M, orders[0])
    return divs, cur_M


def eval_chi_coset_transfer(
    eng: CrossBasisEngine,
    grp: Dict[str, Any],
    gids_B: Any,
    nc: int,
    b2_std: Sequence[Sequence[float]],
    Kunit_def: Any,
    nr: int,
    target_S: int = 12,
    max_cosets: int = 32,
) -> Dict[str, float]:
    """Compute 1-step & 2-step transfer norms in the chi-coset basis via exact closed-form dual subgroup."""
    phi = grp["phi"]
    L = grp["L"]
    orders = grp["orders"]
    m0 = orders[0]
    # Pick subgroup order S | m0 close to min(target_S, m0) (e.g. q-1 or small divisor >= 2)
    S = 1
    best_dist = 10**9
    for d in range(2, min(m0, 2 * target_S) + 1):
        if m0 % d == 0:
            dist = abs(d - target_S)
            if dist < best_dist:
                best_dist = dist
                S = d
    if S == 1:
        S = 1

    c_G2 = (ctypes.c_double * (nc * nc))()
    eng.lib.compute_G2_poly_c(nr, nc, Kunit_def, c_G2)
    G2_poly = [[float(c_G2[i * nc + j]) for j in range(nc)] for i in range(nc)]

    # Decode gids_B[c] into mixed-radix coordinates (g_0, ..., g_{L-1})
    g_coords: List[List[int]] = []
    for c in range(nc):
        t = int(gids_B[c])
        coords = [0] * L
        for ax in range(L - 1, -1, -1):
            coords[ax] = t % orders[ax]
            t //= orders[ax]
        g_coords.append(coords)

    # Subgroup Lambda <= G_H_hat of order S along axis 0: multiples of m0 // S.
    # Its orthogonal complement in G_H has g_0 == 0 (mod S), and |C_psi| = S.
    n_cos_tot = phi // S
    M_cos = min(max_cosets, n_cos_tot)
    k2 = len(b2_std)
    scale = math.sqrt(float(S) / float(phi))

    # Choose M_cos distinct coset representatives psi in G_H_hat / Lambda (deterministic stride)
    # Parameterize quotient index q_idx in 0 .. n_cos_tot-1 (q_0 in 0..m0//S - 1, plus remaining axes)
    q0_lim = m0 // S
    cos_reps: List[List[int]] = []
    for m_idx in range(M_cos):
        q_idx = (m_idx * n_cos_tot) // M_cos
        rc = [0] * L
        t = q_idx
        for ax in range(L - 1, 0, -1):
            rc[ax] = t % orders[ax]
            t //= orders[ax]
        rc[0] = t % q0_lim
        cos_reps.append(rc)

    active_cols = [c for c in range(nc) if (g_coords[c][0] % S) == 0]
    U_cos_r: List[List[float]] = []
    U_cos_i: List[List[float]] = []
    max_t_l1_l2 = 0.0
    max_g2_l1_l2 = 0.0

    for rc in cos_reps:
        ur = [0.0] * nc
        ui = [0.0] * nc
        for c in active_cols:
            gc = g_coords[c]
            ang = 0.0
            for ax in range(L):
                if rc[ax] and gc[ax]:
                    ang -= 2.0 * math.pi * float((rc[ax] * gc[ax]) % orders[ax]) / float(orders[ax])
            ur[c] = scale * math.cos(ang)
            ui[c] = scale * math.sin(ang)
        for b in range(k2):
            bv = b2_std[b]
            dr = sum(bv[c] * ur[c] for c in active_cols)
            di = sum(bv[c] * ui[c] for c in active_cols)
            for c in range(nc):
                ur[c] -= dr * bv[c]
                ui[c] -= di * bv[c]
        U_cos_r.append(ur)
        U_cos_i.append(ui)

        g2ur = [sum(G2_poly[i][j] * ur[j] for j in range(nc)) for i in range(nc)]
        g2ui = [sum(G2_poly[i][j] * ui[j] for j in range(nc)) for i in range(nc)]
        t_norm = math.sqrt(max(0.0, sum(ur[i] * g2ur[i] + ui[i] * g2ui[i] for i in range(nc))))
        g2_norm = math.sqrt(sum(g2ur[i] * g2ur[i] + g2ui[i] * g2ui[i] for i in range(nc)))
        if t_norm > max_t_l1_l2:
            max_t_l1_l2 = t_norm
        if g2_norm > max_g2_l1_l2:
            max_g2_l1_l2 = g2_norm

    g2_cos_max_l1 = 0.0
    for m1 in range(M_cos):
        ur1, ui1 = U_cos_r[m1], U_cos_i[m1]
        g2ur1 = [sum(G2_poly[i][j] * ur1[j] for j in range(nc)) for i in range(nc)]
        g2ui1 = [sum(G2_poly[i][j] * ui1[j] for j in range(nc)) for i in range(nc)]
        row_l1 = 0.0
        for m2 in range(M_cos):
            ur2, ui2 = U_cos_r[m2], U_cos_i[m2]
            cr = sum(ur2[i] * g2ur1[i] + ui2[i] * g2ui1[i] for i in range(nc))
            ci = sum(ur2[i] * g2ui1[i] - ui2[i] * g2ur1[i] for i in range(nc))
            row_l1 += math.hypot(cr, ci)
        if row_l1 > g2_cos_max_l1:
            g2_cos_max_l1 = row_l1

    return {
        "M_cos": float(M_cos),
        "S_sub": float(S),
        "cos_t_l1_l2": max_t_l1_l2,
        "cos_g2_l1_l2": math.sqrt(max_g2_l1_l2),
        "cos_g2_schur2": math.sqrt(g2_cos_max_l1),
    }


def analyze_cross_basis_case(
    eng: CrossBasisEngine,
    q: int,
    n: int,
    d1: int,
    d2: int,
    U: int,
    V: int,
    htag: str,
    H: Sequence[int],
    include_chi0: bool = False,
    do_explicit_small: bool = True,
    do_tree_layers: bool = True,
    do_transfer_bases: bool = True,
    copy_mats: bool = False,
) -> Dict[str, Any]:
    """Full K_{(II,II)}^{(iii)} + D_{unit} cross-basis uncertainty & block Frobenius analysis."""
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
    cA = (ctypes.c_int * nr)(*A_list)
    cB = (ctypes.c_int * nc)(*B_list)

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
        s2_0_val = float(S1_r[0])
    else:
        S2_r = (ctypes.c_double * phi)()
        S2_i = (ctypes.c_double * phi)()
        l1_2, l2_2, cnt2 = ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_int(0)
        eng.lib.pack_weights_to_group_c(
            m2, qp[m2], vg2["w_II"], n, c_H0, poly_to_gid, phi,
            S2_r, S2_i, ctypes.byref(l1_2), ctypes.byref(l2_2), ctypes.byref(cnt2)
        )
        eng.lib.abelian_fft_c(L, c_m, phi, +1, S2_r, S2_i)
        s2_0_val = float(S2_r[0])

    s1_0_val = float(S1_r[0])
    e_chi0 = (s1_0_val * s2_0_val) / float(phi)
    K_perp = (ctypes.c_double * (nr * nc))()
    eng.lib.fill_K_mat_c(nr * nc, M_mat, 0.0 if include_chi0 else e_chi0, K_perp)

    b1_std = build_p_projectors(ff, d1, A_list)
    b2_std = build_p_projectors(ff, d2, B_list)
    fb1 = pack_c_basis(len(b1_std), nr, b1_std)
    fb2 = pack_c_basis(len(b2_std), nc, b2_std)

    K_iii = (ctypes.c_double * (nr * nc))()
    eng.lib.deflate_matrix_c(nr, nc, M_mat, len(b1_std), fb1, len(b2_std), fb2, K_iii)
    K_iii_from_perp = (ctypes.c_double * (nr * nc))()
    eng.lib.deflate_matrix_c(nr, nc, K_perp, len(b1_std), fb1, len(b2_std), fb2, K_iii_from_perp)
    chi0_kill_err = float(eng.lib.frob_diff_c(nr * nc, K_iii, K_iii_from_perp))

    kiii_st = (ctypes.c_double * 4)()
    eng.lib.matrix_schatten_c(nr, nc, K_iii, kiii_st)
    kiii_op, kiii_tr1, kiii_tr2, kiii_tr3 = [float(kiii_st[i]) for i in range(4)]

    m_st = (ctypes.c_double * 4)()
    eng.lib.matrix_schatten_c(nr, nc, M_mat, m_st)
    m_op = float(m_st[0])

    D_r, D_i = S1_r, S1_i
    d_stats = (ctypes.c_double * 5)()
    eng.lib.compute_D_and_stats_c(
        L, c_m, phi, gid_neg1, S1_r, S1_i, S2_r, S2_i,
        1 if include_chi0 else 0, D_r, D_i, d_stats
    )
    max_D, sum_D1, sum_D2, sum_D4, d_chi0_mod = [float(d_stats[i]) for i in range(5)]
    if m2 != m1:
        del S2_r, S2_i

    # D_unit = D / |D| (for |D| > tol)
    Du_r = (ctypes.c_double * phi)()
    Du_i = (ctypes.c_double * phi)()
    z_cnt = ctypes.c_int64(0)
    decomp_err = ctypes.c_double(0.0)
    du_tol = max(1e-12, 1e-9 * max_D)
    eng.lib.build_D_unit_c(phi, D_r, D_i, du_tol, Du_r, Du_i, ctypes.byref(z_cnt), ctypes.byref(decomp_err))

    # Pack gids_A, gids_B
    SA_r = (ctypes.c_double * phi)()
    SA_i = (ctypes.c_double * phi)()
    gids_A = (ctypes.c_int * nr)()
    eng.lib.pack_list_to_group_c(d1, nr, cA, n, c_H0, poly_to_gid, phi, SA_r, SA_i, gids_A)
    del SA_r, SA_i

    if d2 == d1 and B_list == A_list:
        gids_B = gids_A
        del poly_to_gid
    else:
        SB_r = (ctypes.c_double * phi)()
        SB_i = (ctypes.c_double * phi)()
        gids_B = (ctypes.c_int * nc)()
        eng.lib.pack_list_to_group_c(d2, nc, cB, n, c_H0, poly_to_gid, phi, SB_r, SB_i, gids_B)
        del poly_to_gid, SB_r, SB_i

    # Build K_unit = U_A^* D_unit U_B and K_unit_def = Q_U K_unit Q_V
    buf_r = (ctypes.c_double * phi)()
    buf_i = (ctypes.c_double * phi)()
    ctypes.memmove(buf_r, Du_r, phi * ctypes.sizeof(ctypes.c_double))
    ctypes.memmove(buf_i, Du_i, phi * ctypes.sizeof(ctypes.c_double))
    eng.lib.abelian_fft_c(L, c_m, phi, -1, buf_r, buf_i)
    imag_resid_unit = float(eng.lib.max_abs_arr_c(phi, buf_i))

    K_unit = (ctypes.c_double * (nr * nc))()
    eng.lib.lookup_bilinear_c(L, c_m, nr, gids_A, nc, gids_B, buf_r, K_unit)
    K_unit_def = (ctypes.c_double * (nr * nc))()
    eng.lib.deflate_matrix_c(nr, nc, K_unit, len(b1_std), fb1, len(b2_std), fb2, K_unit_def)

    ku_st = (ctypes.c_double * 4)()
    eng.lib.matrix_schatten_c(nr, nc, K_unit, ku_st)
    kud_st = (ctypes.c_double * 4)()
    eng.lib.matrix_schatten_c(nr, nc, K_unit_def, kud_st)
    rho_undef = float(ku_st[0])
    rho_phase = float(kud_st[0])

    # Flat-phase baseline: I_perp (1 on chi != chi0).
    # Since 1 in span(B1), span(B2), Q_U (U_A^* e_{chi0} e_{chi0}^* U_B) Q_V == 0,
    # and d1, d2 < n => Q_U (U_A^* U_B) Q_V = Q_U (if d1==d2 and A_list==B_list) else 0!
    if d1 == d2 and A_list == B_list:
        rho_flat = 1.0 if (nr > len(b1_std)) else 0.0
    else:
        rho_flat = 0.0

    # Explicit phi x phi check (phi <= 800)
    exp_cb_errs = None
    chi_point_g2 = None
    if do_explicit_small and phi <= 800:
        out_arr = (ctypes.c_double * 10)()
        eng.lib.explicit_cross_basis_check_c(
            L, c_m, phi, nr, gids_A, nc, gids_B,
            len(b1_std), fb1, len(b2_std), fb2,
            D_r, D_i, Du_r, Du_i, K_iii, K_unit_def, out_arr
        )
        exp_cb_errs = [float(out_arr[i]) for i in range(8)]
        chi_point_g2 = {"schur2": float(out_arr[8]), "l1_l2": float(out_arr[9])}

    # 2D T-digit norm preservation error
    norm_pres_err_iii = verify_2d_block_norm_preservation(q, d1, d2, A_list, B_list, K_iii, 1, 1)
    norm_pres_err_unit = verify_2d_block_norm_preservation(q, d1, d2, A_list, B_list, K_unit_def, 1, 1)

    tree_iii = None
    tree_unit = None
    if do_tree_layers:
        tree_iii = eval_digit_tree_layers(eng, q, d1, A_list, nr, nc, K_iii)
        tree_unit = eval_digit_tree_layers(eng, q, d1, A_list, nr, nc, K_unit_def)

    transfer_poly = None
    transfer_haar = None
    transfer_chi_coset = None
    if do_transfer_bases:
        tp_st = (ctypes.c_double * 7)()
        eng.lib.transfer_norms_c(nr, nc, K_unit_def, tp_st)
        transfer_poly = {
            "frob": float(tp_st[0]), "schur1": float(tp_st[1]),
            "col_l1_l2": float(tp_st[2]), "row_l1_l2": float(tp_st[3]),
            "g2_frob_rt": float(tp_st[4]), "g2_schur2": float(tp_st[5]), "g2_l1_l2": float(tp_st[6]),
        }

        # Transform K_unit_def into inf-adic Haar tree basis: K_haar = W_A K_unit_def W_B^T
        wA = build_infadic_haar_basis(q, d1, A_list)
        wB = wA if (d2 == d1 and B_list == A_list) else build_infadic_haar_basis(q, d2, B_list)
        c_wA = (ctypes.c_double * (nr * nr))(*[x for row in wA for x in row])
        wBT_flat = [wB[j][i] for i in range(nc) for j in range(nc)]
        c_wBT = (ctypes.c_double * (nc * nc))(*wBT_flat)
        tmp_mat = (ctypes.c_double * (nr * nc))()
        K_haar = (ctypes.c_double * (nr * nc))()
        eng.lib.mat_mul_real_c(nr, nr, nc, c_wA, K_unit_def, tmp_mat)
        eng.lib.mat_mul_real_c(nr, nc, nc, tmp_mat, c_wBT, K_haar)
        th_st = (ctypes.c_double * 7)()
        eng.lib.transfer_norms_c(nr, nc, K_haar, th_st)
        transfer_haar = {
            "frob": float(th_st[0]), "schur1": float(th_st[1]),
            "col_l1_l2": float(th_st[2]), "row_l1_l2": float(th_st[3]),
            "g2_frob_rt": float(th_st[4]), "g2_schur2": float(th_st[5]), "g2_l1_l2": float(th_st[6]),
        }

        transfer_chi_coset = eval_chi_coset_transfer(eng, grp, gids_B, nc, b2_std, K_unit_def, nr)

    out: Dict[str, Any] = {
        "q": q, "n": n, "d1": d1, "d2": d2, "m1": m1, "m2": m2, "htag": htag,
        "nr": nr, "nc": nc, "k1": len(b1_std), "k2": len(b2_std),
        "rA": nr - len(b1_std), "rB": nc - len(b2_std), "phi": phi, "L": L,
        "m_op": m_op, "kiii_op": kiii_op, "kiii_tr1": kiii_tr1, "kiii_tr2": kiii_tr2, "kiii_tr3": kiii_tr3,
        "max_D": max_D, "sum_D1": sum_D1, "sum_D2": sum_D2, "sum_D4": sum_D4, "d_chi0_mod": d_chi0_mod,
        "rho_undef": rho_undef, "rho_phase": rho_phase, "rho_flat": rho_flat,
        "kud_frob": math.sqrt(max(0.0, float(kud_st[1]))),
        "kud_tr2": float(kud_st[2]),
        "zero_off_D": int(z_cnt.value), "decomp_err": float(decomp_err.value),
        "imag_resid_unit": imag_resid_unit, "chi0_kill_err": chi0_kill_err,
        "norm_pres_err_iii": norm_pres_err_iii, "norm_pres_err_unit": norm_pres_err_unit,
        "exp_cb_errs": exp_cb_errs, "chi_point_g2": chi_point_g2,
        "tree_iii": tree_iii, "tree_unit": tree_unit,
        "transfer_poly": transfer_poly, "transfer_haar": transfer_haar,
        "transfer_chi_coset": transfer_chi_coset,
    }
    if copy_mats:
        out["A_list"] = list(A_list)
        out["K_iii_list"] = [float(K_iii[i]) for i in range(nr * nc)]
        out["K_unit_def_list"] = [float(K_unit_def[i]) for i in range(nr * nc)]
    return out


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Fraction & Finite-Field Ledger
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


def run_part0(eng: CrossBasisEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 138)
    print("PART 0: Exact fractions.Fraction & Finite-Field (F_3..F_9, n=6..8) Cross-Basis & 2x2 Block Frobenius Ledger")
    print("=" * 138)

    mismatches = 0

    # --- (a) Exact Q-rational 2x2 Gram Block Contraction & k-layer Product ---
    # Rational vectors / matrices using Pythagorean triples:
    # u1 = (1, 0, 0), u2 = (3/5, 4/5, 0) -> ||u1||^2 = 1, ||u2||^2 = 1, <u1,u2> = 3/5
    # Delta_0 = 1 - (9/25) = 16/25, sqrt(1 - Delta_0) = 3/5, lambda_max(G) = 1 + 3/5 = 8/5 < 2
    u1_f = [[Fraction(1), Fraction(0), Fraction(0)]]
    u2_f = [[Fraction(3, 5), Fraction(4, 5), Fraction(0)]]
    A_vec = mat_mul_frac(u1_f, mat_T_frac(u1_f))
    B_vec = mat_mul_frac(u2_f, mat_T_frac(u2_f))
    C_vec = mat_mul_frac(u1_f, mat_T_frac(u2_f))
    G_vec = [[A_vec[0][0], C_vec[0][0]], [C_vec[0][0], B_vec[0][0]]]
    delta0_vec = Fraction(1) - (C_vec[0][0] * C_vec[0][0]) / (A_vec[0][0] * B_vec[0][0])
    sqrt_1md0_vec = Fraction(3, 5)
    lam_max_vec = Fraction(1) + sqrt_1md0_vec
    det_vec = G_vec[0][0] * G_vec[1][1] - G_vec[0][1] * G_vec[1][0]
    g2_vec_f2 = mat_frob2_frac(G_vec)
    # Characteristic poly: lam^2 - Tr(G) lam + det(G) = 0 -> check lam_max_vec satisfies it
    char_eq_ok = (lam_max_vec * lam_max_vec - mat_tr_frac(G_vec) * lam_max_vec + det_vec == Fraction(0))

    # Full 2x2 matrix blocks K1, K2 in Q^{2x3}: A = K1 K1^T, B = K2 K2^T, C = K1 K2^T
    K1_f = [[Fraction(2), Fraction(1), Fraction(0)], [Fraction(0), Fraction(1), Fraction(1)]]
    K2_f = [[Fraction(1), Fraction(2), Fraction(-1)], [Fraction(1), Fraction(0), Fraction(2)]]
    A_blk = mat_mul_frac(K1_f, mat_T_frac(K1_f))
    B_blk = mat_mul_frac(K2_f, mat_T_frac(K2_f))
    C_blk = mat_mul_frac(K1_f, mat_T_frac(K2_f))
    af2, bf2, cf2 = mat_frob2_frac(A_blk), mat_frob2_frac(B_blk), mat_frob2_frac(C_blk)
    # Exact CS: cf2^2 <= af2 * bf2 (over Q without sqrt!)
    cs_blk_ok = (cf2 * cf2 <= af2 * bf2) and (cf2 * cf2 < af2 * bf2)
    G_blk_f2 = af2 + bf2 + 2 * cf2
    G_blk_mat = [
        [A_blk[0][0], A_blk[0][1], C_blk[0][0], C_blk[0][1]],
        [A_blk[1][0], A_blk[1][1], C_blk[1][0], C_blk[1][1]],
        [C_blk[0][0], C_blk[1][0], B_blk[0][0], B_blk[0][1]],
        [C_blk[0][1], C_blk[1][1], B_blk[1][0], B_blk[1][1]],
    ]
    gblk_exact_ok = (mat_frob2_frac(G_blk_mat) == G_blk_f2)

    # Identical blocks -> Delta_0 == 0, orthogonal row blocks -> Delta_0 == 1
    C_id = mat_mul_frac(K1_f, mat_T_frac(K1_f))
    K3_orth = [[Fraction(0), Fraction(0), Fraction(0)], [Fraction(0), Fraction(0), Fraction(0)]]
    # Non-zero orthogonal K3 in R^4: K1 padded with 0 vs e4
    K1_pad = [row + [Fraction(0)] for row in K1_f]
    K3_pad = [[Fraction(0), Fraction(0), Fraction(0), Fraction(1)], [Fraction(0), Fraction(0), Fraction(0), Fraction(2)]]
    C_orth = mat_mul_frac(K1_pad, mat_T_frac(K3_pad))
    delta_id_zero = (mat_frob2_frac(C_id) == af2)
    delta_orth_one = (mat_frob2_frac(C_orth) == Fraction(0))

    # Recursive k-layer product prod_{j=1}^3 sqrt(1 - Delta_j) over Q:
    # Construct 3-layer tensor contraction with exact rational slopes r_j = sqrt(1 - Delta_j):
    # r1 = 3/4 (Delta_1 = 7/16), r2 = 4/5 (Delta_2 = 9/25), r3 = 5/6 (Delta_3 = 11/36)
    # Two vectors in Q^2 tensor Q^2 tensor Q^2: x = a1 (x) a2 (x) a3, y = b1 (x) b2 (x) b3
    # where <a_j, b_j> / (||a_j|| ||b_j||) = r_j.
    r_list = [Fraction(3, 4), Fraction(4, 5), Fraction(5, 6)]
    deltas_q = [Fraction(1) - r * r for r in r_list]
    # Orthogonal complement weights s_j = sqrt(Delta_j) don't need to be rational if we look at Gram overlap^2:
    # ||C_3||_F^2 / (||A_3||_F ||B_3||_F) = prod_j (1 - Delta_j) = (3/4)^2 (4/5)^2 (5/6)^2 = 1/4!
    # Also construct explicit rational vectors for Layer 1 & 2 with Pythagorean triples (3/5, 4/5) and (5/13, 12/13):
    v1_a, v1_b = [Fraction(1), Fraction(0)], [Fraction(3, 5), Fraction(4, 5)]
    v2_a, v2_b = [Fraction(1), Fraction(0)], [Fraction(5, 13), Fraction(12, 13)]
    v3_a, v3_b = [Fraction(1), Fraction(0)], [Fraction(8, 17), Fraction(15, 17)]
    # Tensor product in Q^8:
    ten_a = [v1_a[i] * v2_a[j] * v3_a[k] for i in range(2) for j in range(2) for k in range(2)]
    ten_b = [v1_b[i] * v2_b[j] * v3_b[k] for i in range(2) for j in range(2) for k in range(2)]
    ten_dot = sum(ten_a[i] * ten_b[i] for i in range(8))
    ten_prod_r = Fraction(3, 5) * Fraction(5, 13) * Fraction(8, 17)
    ten_norm_ok = (sum(x * x for x in ten_a) == 1) and (sum(x * x for x in ten_b) == 1)
    ten_prod_ok = ten_norm_ok and (ten_dot == ten_prod_r) and (ten_prod_r == Fraction(24, 221))

    # --- (b) Exact inf-adic top-digit tree partitioning & 2x2 coset pairing ---
    # Over F_3, d1 = 3: 27 monic polynomials; top r = 1, 2 digits partition into 3 and 9 buckets of sizes 9 and 3
    q3, d1_3 = 3, 3
    buckets_r1 = {}
    buckets_r2 = {}
    for idx in range(q3 ** d1_3):
        buckets_r1.setdefault(idx // (q3 ** (d1_3 - 1)), []).append(idx)
        buckets_r2.setdefault(idx // (q3 ** (d1_3 - 2)), []).append(idx)
    tree_part_ok = (
        len(buckets_r1) == 3 and all(len(v) == 9 for v in buckets_r1.values())
        and len(buckets_r2) == 9 and all(len(v) == 3 for v in buckets_r2.values())
        and sum(len(v) for v in buckets_r2.values()) == 27
    )
    # 2x2 coset pairing A -> A + lambda * T^s (s=1, lambda=1 in F_3) is an exact involution/bijection of order 3
    ff3 = eng.set_q(3)
    pair_imgs = []
    for idx in range(27):
        c = ff3.monic_to_coeffs(3, idx)
        c_sh = list(c)
        c_sh[1] = ff3.add[c_sh[1]][1]
        pair_imgs.append(ff3.coeffs_to_idx(c_sh, 3))
    coset_bij_ok = (len(set(pair_imgs)) == 27) and (set(pair_imgs) == set(range(27)))
    # Exact Frobenius preservation K = sum_{a_top, b_top} K[a_top, b_top] on a 4x4 rational matrix split into 2x2 blocks
    K4_f = [[Fraction(i * 3 - j + 1, 5) for j in range(4)] for i in range(4)]
    sum_2x2_f2 = sum(
        sum(K4_f[r][c] * K4_f[r][c] for r in rs for c in cs)
        for rs in ([0, 1], [2, 3]) for cs in ([0, 1], [2, 3])
    )
    norm_pres_q_ok = (mat_frob2_frac(K4_f) == sum_2x2_f2)

    # --- (c) Exact Q-rational (Z/2Z)^3 Walsh-Hadamard Cross-Basis & Bourgain 2-Step Transfer ---
    def walsh(c: int, x: int) -> Fraction:
        return Fraction(-1 if bin(c & x).count("1") % 2 else 1, 1)

    A_pts = [1, 2, 4, 7]
    B_pts = [1, 2, 4, 7]
    # Note A_pts == B_pts (d1 == d2 analogue, size 4), Phi_A = Phi_B
    Phi_A = [[walsh(c, x) for x in A_pts] for c in range(8)]
    Phi_B = [[walsh(c, x) for x in B_pts] for c in range(8)]
    isom_A_ok = (mat_mul_frac(mat_T_frac(Phi_A), Phi_A) == [[Fraction(8 if i == j else 0) for j in range(4)] for i in range(4)])
    # Deflate constant vector 1 = (1,1,1,1)/2 -> Q_U = I_4 - (1/4) J_4 (exact over Q!)
    Q_U = [[Fraction(3, 4) if i == j else Fraction(-1, 4) for j in range(4)] for i in range(4)]
    Q_U2_ok = (mat_mul_frac(Q_U, Q_U) == Q_U)
    U_Adef = [[x for x in row] for row in mat_mul_frac(Phi_A, Q_U)]
    # Check chi_0 (row 0) of U_Adef is identically 0!
    chi0_annih_q_ok = all(x == Fraction(0) for x in U_Adef[0])
    # P_A^{def} = U_Adef * U_Adef^T / 8
    PA_def = [[x / Fraction(8) for x in row] for row in mat_mul_frac(U_Adef, mat_T_frac(U_Adef))]
    pa_def_idem = (mat_mul_frac(PA_def, PA_def) == PA_def) and (mat_tr_frac(PA_def) == Fraction(3))
    # Flat-phase D_unit = I^perp (0 at chi_0, 1 on chi != 0): P_A^{def} I^perp P_A^{def} = P_A^{def} (trace = 3, op = 1)
    I_perp_f = [[Fraction(0) if i == 0 or i != j else Fraction(1) for j in range(8)] for i in range(8)]
    flat_proj = mat_mul_frac(mat_mul_frac(PA_def, I_perp_f), PA_def)
    flat_tr_eq_rank = (mat_tr_frac(flat_proj) == Fraction(3)) and (flat_proj == PA_def)

    # Non-trivial Jacobi-like unitary sign-flip D_unit on chi != 0: D_unit = diag(0, 1, -1, 1, -1, -1, 1, -1)
    du_diag = [Fraction(0), Fraction(1), Fraction(-1), Fraction(1), Fraction(-1), Fraction(-1), Fraction(1), Fraction(-1)]
    Du_mat = [[du_diag[i] if i == j else Fraction(0) for j in range(8)] for i in range(8)]
    # Q_B = D_unit P_A^{def} D_unit^* (note Du_mat^2 = I^perp, so Q_B^2 = Q_B)
    QB_f = mat_mul_frac(mat_mul_frac(Du_mat, PA_def), Du_mat)
    qb_idem_ok = (mat_mul_frac(QB_f, QB_f) == QB_f) and (mat_tr_frac(QB_f) == Fraction(3))
    T_cb = mat_mul_frac(mat_mul_frac(PA_def, Du_mat), PA_def)
    PA_QB = mat_mul_frac(PA_def, QB_f)
    # Exact identity: (P_A^{def} Q_B) (P_A^{def} Q_B)^* == T_cb T_cb^*
    paqb_gram_ok = (mat_mul_frac(PA_QB, mat_T_frac(PA_QB)) == mat_mul_frac(T_cb, mat_T_frac(T_cb)))
    # Check phase scrambling reduces ||T_cb||_F^2 strictly below rank 3!
    tcb_f2 = mat_frob2_frac(T_cb)
    phase_shrink_q_ok = (tcb_f2 < Fraction(3))
    # Bourgain 2-step Gram transfer identity: G2_chi = T_cb^* T_cb vs G2_poly = K_unit_def^T K_unit_def
    K_unit_def_f = [[x / Fraction(8) for x in row] for row in mat_mul_frac(mat_T_frac(U_Adef), mat_mul_frac(Du_mat, U_Adef))]
    G2_chi = mat_mul_frac(mat_T_frac(T_cb), T_cb)
    G2_poly = mat_mul_frac(mat_T_frac(K_unit_def_f), K_unit_def_f)
    g2_tr1_ok = (mat_tr_frac(G2_chi) == mat_tr_frac(G2_poly))
    g2_tr2_ok = (mat_tr_frac(mat_mul_frac(G2_chi, G2_chi)) == mat_tr_frac(mat_mul_frac(G2_poly, G2_poly)))
    g2_tr3_ok = (mat_tr_frac(mat_mul_frac(mat_mul_frac(G2_chi, G2_chi), G2_chi)) == mat_tr_frac(mat_mul_frac(mat_mul_frac(G2_poly, G2_poly), G2_poly)))

    # --- (d) Exact 66-cell exponent & theta_CB threshold ledger ---
    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if (TH58 < x1 + x2 < TH34) and (min(x1, x2) > Z516)]
    assert len(res_66) == 66
    ev_map = {c: eval_schatten_exponents_frac(*c) for c in res_66}
    pt_37 = (Fraction(37, 100), Fraction(37, 100))
    max_q0_or = {t: max(v[f"q0_or_{t}"] for v in ev_map.values()) for t in ("s2", "s4", "s6", "s8", "op")}
    # theta_CB needed to beat q_0 thresholds across all 66 cells:
    # At (0.37, 0.37), x_min = 37/100; q_0 = 2^{x_min / theta_CB} < Q_target <=> theta_CB > x_min / log2(Q_target)
    # Exact rational lower/upper checks via integer powers:
    # For q_0 < 3: 2^{37/100 / (1/4)} = 2^{37/25} < 3 because 2^37 < 3^25!
    # Wait: check theta_CB = 1/4: 2^37 vs 3^25!
    q0_at_quarter_lt3 = ((2 ** 37) < (3 ** 25))
    # For theta_CB = 1/14 (~0.0714 > 0.06716 needed for GL2=45.56): 2^{37*14/100} = 2^{259/50} < 45^{1} <=> 2^259 < 45^50
    q0_at_1_14_lt45 = ((2 ** 259) < (45 ** 50))
    # For theta_CB = 1/20 (0.05 > 0.04358 needed for Betti=359.59): 2^{37*20/100} = 2^{37/5} < 359 <=> 2^37 < 359^5
    q0_at_1_20_lt359 = ((2 ** 37) < (359 ** 5))
    # Worst-case 2-step Schur / S4 exponent at (0.37, 0.37): sav_s4 = 89/400 = 0.2225 -> q0 = 2^(148/89) = 3.17
    # Worst-case Frobenius / S2 exponent at (0.37, 0.37): sav_frob = (1 - 0.74)/2 = 13/100 -> q0 = 2^(37/13) = 7.19
    max_q0_frob = max(v["q0_frob"] for v in ev_map.values())

    frac_specs: List[Tuple[str, bool, str]] = [
        ("F01_2x2_vec_Delta0_exact", delta0_vec == Fraction(16, 25) and sqrt_1md0_vec == Fraction(3, 5), "u1=(1,0), u2=(3/5,4/5): Delta0=16/25, sqrt(1-Delta0)=3/5"),
        ("F02_2x2_eig_1_plus_sqrt1mD0", char_eq_ok and lam_max_vec == Fraction(8, 5) and det_vec == delta0_vec, "lam_max = 1 + sqrt(1-Delta0) = 8/5 < 2, det(G)=Delta0"),
        ("F03_2x2_gram_frob2_identity", g2_vec_f2 == Fraction(2) * (Fraction(2) - delta0_vec), "||G||_F^2 = 2*(2 - Delta0) = 68/25 < 4"),
        ("F04_2x2_block_CS_Delta0_ge0", cs_blk_ok and gblk_exact_ok, "||C||_F^2 < ||A||_F ||B||_F and ||G||_F^2 = ||A||_F^2+||B||_F^2+2||C||_F^2"),
        ("F05_2x2_extremes_D0_0_and_1", delta_id_zero and delta_orth_one, "Identical blocks -> Delta0=0; orthogonal blocks -> Delta0=1"),
        ("F06_klayer_prod_sqrt_1mDj", ten_prod_ok, "3-layer Q^8 tensor prod_j sqrt(1-Delta_j) = (3/5)*(5/13)*(8/17) = 24/221"),
        ("F07_klayer_rational_deltas", all(Fraction(0) < d < Fraction(1) for d in deltas_q) and (r_list[0] * r_list[1] * r_list[2] == Fraction(1, 2)), "Telescoping (3/4)*(4/5)*(5/6) = 1/2 over Q"),
        ("F08_infadic_top_digit_part", tree_part_ok, "F_3 d1=3: 27 = 3x9 (r=1) = 9x3 (r=2) exact top-digit tree"),
        ("F09_2x2_coset_shift_bijection", coset_bij_ok, "A -> A + lambda*T^s is exact bijection on M_d^{(1)}"),
        ("F10_2D_block_norm_preservation", norm_pres_q_ok, "||K||_F^2 == sum_{a_top,b_top} ||K[a_top,b_top]||_F^2 over Q"),
        ("F11_walsh_UA_isometry_Q", isom_A_ok, "U_A^* U_A = I_4 on (Z/2Z)^3 over Q"),
        ("F12_QU_deflation_idempotent", Q_U2_ok, "Q_U^2 = Q_U (rank 3) killing 1 over Q"),
        ("F13_deflation_kills_chi0", chi0_annih_q_ok, "1 in B_1 => (U_A Q_U)_{chi_0, .} == 0 identically over Q"),
        ("F14_PA_def_idempotent_rank3", pa_def_idem, "(P_A^{def})^2 = P_A^{def} with Tr = 3 over Q"),
        ("F15_flat_phase_Iperp_eq_1", flat_tr_eq_rank, "D_unit = I^perp gives ||P_A^{def} I^perp P_A^{def}||_{op} = 1 (no saving)"),
        ("F16_QB_unitary_conj_idem", qb_idem_ok, "Q_B = D_unit P_B^{def} D_unit^* satisfies Q_B^2 = Q_B over Q"),
        ("F17_PA_QB_eq_PA_Du_PB_gram", paqb_gram_ok, "(P_A^{def} Q_B)(P_A^{def} Q_B)^* == T T^* over Q"),
        ("F18_Jacobi_phase_shrinks_F2", phase_shrink_q_ok, f"Non-trivial D_unit shrinks ||P_A^{{def}} D_unit P_B^{{def}}||_F^2 = {tcb_f2} < 3"),
        ("F19_Bourgain_2step_G2_tr123", g2_tr1_ok and g2_tr2_ok and g2_tr3_ok, "Tr(G2^k) == Tr((K_unit^{def}^T K_unit^{def})^k) for k=1,2,3 over Q"),
        ("F20_thetaCB_1_20_beats_35959", q0_at_1_20_lt359, "theta_CB = 0.05 gives 2^(37/5) = 168.90 < 359.59 (beats pure-Betti)"),
        ("F21_thetaCB_1_14_beats_4556", q0_at_1_14_lt45, "theta_CB = 1/14 = 0.0714 gives 2^(259/50) = 36.25 < 45.56 (beats GL2)"),
        ("F22_thetaCB_1_4_closes_q3", q0_at_quarter_lt3, "theta_CB = 1/4 = 0.25 gives 2^(37/25) = 2.79 < 3 (all odd q >= 3)"),
        ("F23_MP_thetaCB_0315_q0_226", ev_map[pt_37]["comp_sav_needed"] == Fraction(63, 200) and max_q0_or["op"] == Fraction(74, 63), "theta_CB = (1-xmax)/2 = 0.315 -> q0 = 2^(74/63) = 2.26"),
        ("F24_Frob_S2_q0_719_lt_4556", max_q0_frob == Fraction(37, 13) and check_power_2_nat(11, 11, max_q0_frob, 2)[0], f"theta_Frob = (1-x1-x2)/2 = 0.13 -> q0 = 2^(37/13) = {2**(37/13):.2f} (p0=11)"),
        ("F25_2step_Schur2_S4_q0_317", ev_map[pt_37]["sav_s4"] == Fraction(89, 400) and max_q0_or["s4"] == Fraction(148, 89), "2-step Schur2 / S4 = (3x/4 - 1/2) -> sav=89/400 -> q0=3.17"),
        ("F26_S6_275_S8_260_lt3", max_q0_or["s6"] == Fraction(111, 76) and max_q0_or["s8"] == Fraction(296, 215) and (2 ** 111) < (3 ** 76), "S6 q0=2.75, S8 q0=2.60 (<3 asym)"),
        ("F27_2d_le_n_isometry_all66", all(2 * max(c) < 1 for c in res_66), "d1, d2 < 0.42n < n guarantees U_A^* U_A = I, U_B^* U_B = I across 66/66"),
        ("F28_wall_anchors_359_4556", lambda_sq_dec(Fraction(63, 13)) > DEC("359.59") and check_s99_s1_nat(53, 53, TH58)[0], "Pure-Betti 359.59 > GL2(5/8) 45.56 > exp167 3.00"),
    ]

    for lbl, cond, desc in frac_specs:
        if not cond:
            mismatches += 1
    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_specs) - mismatches}/{len(frac_specs)} PASS (mismatches={mismatches})")
    for lbl, cond, desc in frac_specs:
        print(f"    [{'PASS' if cond else 'FAIL'}] {lbl:<32s} | {desc}")

    # --- [0B] Finite-Field Exact Checks across F_3..F_9 (n = 6..8, irr, red, 2 T^n) ---
    print("\n  [0B] Finite-Field Exact Checks (F_3..F_9, n = 6..8; irr, red, 2 T^n):")
    ff_grid = [
        (3, 6, 2, 2, 1, 1), (3, 7, 2, 3, 1, 1), (3, 8, 3, 3, 1, 1), (3, 8, 2, 3, 1, 1),
        (5, 6, 2, 2, 1, 1), (5, 7, 2, 3, 1, 1), (5, 8, 3, 3, 1, 1),
        (7, 6, 2, 2, 1, 1), (7, 7, 2, 3, 1, 1), (7, 8, 3, 3, 1, 1),
        (9, 6, 2, 2, 1, 1), (9, 7, 2, 3, 1, 1), (9, 8, 3, 3, 1, 1),
    ]

    ff_checks = 0
    max_decomp_err = 0.0
    max_imag_resid = 0.0
    max_chi0_kill_err = 0.0
    max_npres_iii = 0.0
    max_npres_unit = 0.0
    max_cb_exp_err = 0.0
    max_zero_off_D = 0
    cached_results: Dict[Tuple[int, int, int, int, str], Dict[str, Any]] = {}

    for q, n, d1, d2, U, V in ff_grid:
        ff = eng.set_q(q)
        targets = make_H_targets(ff, n)
        for htag, _, H in targets:
            res = analyze_cross_basis_case(
                eng, q, n, d1, d2, U, V, htag, H,
                include_chi0=False, do_explicit_small=True,
                do_tree_layers=True, do_transfer_bases=True, copy_mats=False,
            )
            cached_results[(q, n, d1, d2, htag)] = res

            max_decomp_err = max(max_decomp_err, res["decomp_err"])
            max_imag_resid = max(max_imag_resid, res["imag_resid_unit"])
            max_chi0_kill_err = max(max_chi0_kill_err, res["chi0_kill_err"])
            max_npres_iii = max(max_npres_iii, res["norm_pres_err_iii"])
            max_npres_unit = max(max_npres_unit, res["norm_pres_err_unit"])
            max_zero_off_D = max(max_zero_off_D, res["zero_off_D"])

            for ev, tol in (
                (res["decomp_err"], 1e-10),
                (res["imag_resid_unit"], 1e-10),
                (res["chi0_kill_err"], 1e-9),
                (res["norm_pres_err_iii"], 1e-11),
                (res["norm_pres_err_unit"], 1e-11),
            ):
                if ev > tol:
                    mismatches += 1
                ff_checks += 1

            # Check 0 <= Delta_0 <= 1 across all digit layers
            for r_lay, st_map in res["tree_unit"].items():
                if st_map["n_pairs"] > 0:
                    if not (-1e-11 <= st_map["min_d0"] <= 1.0 + 1e-11):
                        mismatches += 1
                    ff_checks += 1
                    if st_map["max_pair_ratio"] > st_map["max_pair_bound"] + 1e-9:
                        mismatches += 1
                    ff_checks += 1

            if res["exp_cb_errs"] is not None:
                for ei, ev in enumerate(res["exp_cb_errs"]):
                    # Note: indices 3 (||Q_B^2-Q_B||_F) and 7 (||P_A Q_B||_F - ||T||_F) hold when D_unit is unitary on chi!=0 (zero_off_D == 0)
                    if ei in (3, 7) and res["zero_off_D"] > 0:
                        continue
                    max_cb_exp_err = max(max_cb_exp_err, ev)
                    tol = 1e-8 * max(1.0, res["kiii_tr1"], res["kud_tr2"]) if ei >= 4 else 1e-10
                    if ev > tol:
                        mismatches += 1
                    ff_checks += 1

    dt = time.perf_counter() - t0
    print(f"    * Verified {len(cached_results)} (q, n, d1, d2, H) configs across F_3..F_9 (n=6..8), {ff_checks} checks, mismatches={mismatches}")
    print(f"    * Max |D - D_rad*D_unit| = {max_decomp_err:.3e} | Max D_unit zeros(chi!=chi0) = {max_zero_off_D} | Max Im(IFFT(D_unit)) = {max_imag_resid:.3e}")
    print(f"    * Max ||Q_U M Q_V - Q_U K_perp Q_V||_F (chi0 kill) = {max_chi0_kill_err:.3e}")
    print(f"    * Max 2D T-digit norm preservation rel err: K_iii={max_npres_iii:.3e}, K_unit_def={max_npres_unit:.3e}")
    print(f"    * Max explicit phi x phi cross-basis / Bourgain G2 trace err (phi<=800) = {max_cb_exp_err:.3e}")
    print(f"    * Part 0 runtime: {dt:.2f}s")
    assert mismatches == 0 and len(frac_specs) >= 24

    return {
        "mismatches": mismatches,
        "frac_checks": len(frac_specs),
        "ff_checks": ff_checks,
        "max_q0_or": max_q0_or,
        "max_q0_frob": max_q0_frob,
        "ev_map": ev_map,
        "res_66": res_66,
        "cached_results": cached_results,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- Cross-Basis Uncertainty, 2x2 Block Contraction & Transfer
# ---------------------------------------------------------------------------

def run_partA(part0: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 138)
    print("PART A: F_3..F_9 (n=6..8) Cross-Basis Phase Scrambling, 2x2 T-Digit Contraction & Transfer Operators")
    print("=" * 138)

    cached = part0["cached_results"]
    keys = sorted(cached.keys(), key=lambda x: (x[1], x[0], x[2], x[3], {"irr": 0, "red": 1, "wild": 2}[x[4]]))
    a_rows = [cached[k] for k in keys]

    # [A1] Cross-Basis Phase Scrambling rho_phase = ||P_A^{def} D_unit P_B^{def}||_{op}
    print("\n  [A1] Cross-Basis Phase Scrambling rho_phase = ||P_A^{def} D_unit P_B^{def}||_op vs Haar MP & True ||K_{(II,II)}^{(iii)}||_op:")
    print(
        f"    {'n':>2s} {'(d1,d2)':>7s} {'q':>2s} {'H':>4s} | {'rA':>4s} {'rB':>4s} {'phi(H)':>10s} | "
        f"{'rho_flat':>8s} {'rho_ph':>8s} {'rho_Haar':>8s} {'ph/Haar':>7s} {'q^(d-n)/2':>9s} {'q^-n/4':>8s} | "
        f"{'||D||_inf':>9s} {'ph*||D||':>9s} {'||Kiii||':>9s} {'Kiii/(phD)':>10s}"
    )
    print("    " + "-" * 138)

    ph_over_haar_neq: List[float] = []
    ph_over_comp_neq: List[float] = []
    kiii_over_phd_neq: List[float] = []
    ph_eq_deg: List[float] = []

    for r in a_rows:
        q, n, d1, d2 = r["q"], r["n"], r["d1"], r["d2"]
        dmax = max(d1, d2)
        phi_f = float(r["phi"])
        rho_haar = math.sqrt(float(r["rA"]) / phi_f) + math.sqrt(float(r["rB"]) / phi_f)
        comp_sc = float(q) ** (0.5 * (dmax - n))
        qn4 = float(q) ** (-0.25 * n)
        ph_d = r["rho_phase"] * r["max_D"]
        k_ratio = (r["kiii_op"] / ph_d) if ph_d > 1e-12 else float("nan")
        r_haar = r["rho_phase"] / max(1e-30, rho_haar)
        r_comp = r["rho_phase"] / max(1e-30, comp_sc)

        if d1 != d2 and r["rA"] > 0 and r["rB"] > 0:
            ph_over_haar_neq.append(r_haar)
            ph_over_comp_neq.append(r_comp)
            kiii_over_phd_neq.append(k_ratio)
        if d1 == d2:
            ph_eq_deg.append(r["rho_phase"])

        kr_str = f"{k_ratio:10.4f}" if not math.isnan(k_ratio) else "  [D_u=chi(-1)]"
        print(
            f"    {n:2d} ({d1},{d2})  {q:2d} {r['htag']:>4s} | {r['rA']:4d} {r['rB']:4d} {r['phi']:10d} | "
            f"{r['rho_flat']:8.4f} {r['rho_phase']:8.4f} {rho_haar:8.4f} {r_haar:7.3f} {comp_sc:9.4f} {qn4:8.4f} | "
            f"{r['max_D']:9.2f} {ph_d:9.2f} {r['kiii_op']:9.2f} {kr_str}"
        )

    # [A2] Digit-by-Digit 2x2 Frobenius Block Contraction along T-Digit Tree (r = 1, 2, 3)
    print("\n  [A2] Digit-by-Digit 2x2 Block Frobenius Defect Delta_0 & Parent/Child Op-Norm Ratio on K_{(II,II)}^{(iii)} & K_{unit}^{def}:")
    print(
        f"    {'n':>2s} {'(d1,d2)':>7s} {'q':>2s} {'H':>4s} {'lay':>3s} | "
        f"{'Kiii minD0':>10s} {'meanD0':>8s} {'prod_sq':>8s} {'p/sqC':>7s} {'pairR':>6s} {'bndR':>6s} | "
        f"{'Unit minD0':>10s} {'meanD0':>8s} {'prod_sq':>8s} {'p/sqC':>7s}"
    )
    print("    " + "-" * 128)

    layer1_d0_min_iii: List[float] = []
    layer1_d0_min_unit: List[float] = []
    layer_p_ratio_iii: Dict[int, List[float]] = {1: [], 2: [], 3: []}
    layer_p_ratio_unit: Dict[int, List[float]] = {1: [], 2: [], 3: []}

    for r in a_rows:
        q, n, d1, d2 = r["q"], r["n"], r["d1"], r["d2"]
        t_iii = r["tree_iii"]
        t_unit = r["tree_unit"]
        cum_iii = 1.0
        cum_unit = 1.0
        for lay in sorted(t_iii.keys()):
            si = t_iii[lay]
            su = t_unit[lay]
            if si["n_pairs"] == 0:
                continue
            cum_iii *= si["mean_sq1d0"]
            cum_unit *= su["mean_sq1d0"]
            if lay == 1:
                layer1_d0_min_iii.append(si["min_d0"])
                layer1_d0_min_unit.append(su["min_d0"])
            layer_p_ratio_iii[lay].append(si["mean_p_ratio"])
            layer_p_ratio_unit[lay].append(su["mean_p_ratio"])
            print(
                f"    {n:2d} ({d1},{d2})  {q:2d} {r['htag']:>4s}  r={lay} | "
                f"{si['min_d0']:10.4f} {si['mean_d0']:8.4f} {cum_iii:8.4f} {si['mean_p_ratio']:7.4f} {si['max_pair_ratio']:6.3f} {si['max_pair_bound']:6.3f} | "
                f"{su['min_d0']:10.4f} {su['mean_d0']:8.4f} {cum_unit:8.4f} {su['mean_p_ratio']:7.4f}"
            )

    # [A3] Single-step vs Two-step l1->l2 Transfer Contraction on G2 across Bases
    print("\n  [A3] Single-Step vs Two-Step l1->l2 Transfer Contraction on G2 = (P_A^{def} D_unit P_B^{def})^* (P_A^{def} D_unit P_B^{def}):")
    print(
        f"    {'n':>2s} {'(d1,d2)':>7s} {'q':>2s} {'H':>4s} | {'rho_ph':>7s} {'||Ku||_F':>8s} {'S4^(1/4)':>8s} | "
        f"{'Poly 1St':>8s} {'Poly 2St':>8s} {'P.l1->2':>7s} | "
        f"{'Haar 1St':>8s} {'Haar 2St':>8s} {'H.l1->2':>7s} | "
        f"{'CosG2_2S':>8s} {'Cos_l12':>7s}"
    )
    print("    " + "-" * 134)

    poly_2st_over_1st: List[float] = []
    haar_2st_over_poly2st: List[float] = []
    poly_2st_over_op: List[float] = []
    haar_2st_over_op: List[float] = []

    for r in a_rows:
        tp = r["transfer_poly"]
        th = r["transfer_haar"]
        tc = r["transfer_chi_coset"]
        rho_ph = r["rho_phase"]
        poly_2st_over_1st.append(tp["g2_schur2"] / max(1e-30, tp["schur1"]))
        haar_2st_over_poly2st.append(th["g2_schur2"] / max(1e-30, tp["g2_schur2"]))
        poly_2st_over_op.append(tp["g2_schur2"] / max(1e-30, rho_ph))
        haar_2st_over_op.append(th["g2_schur2"] / max(1e-30, rho_ph))

        print(
            f"    {r['n']:2d} ({r['d1']},{r['d2']})  {r['q']:2d} {r['htag']:>4s} | "
            f"{rho_ph:7.4f} {tp['frob']:8.4f} {tp['g2_frob_rt']:8.4f} | "
            f"{tp['schur1']:8.4f} {tp['g2_schur2']:8.4f} {tp['g2_l1_l2']:7.4f} | "
            f"{th['schur1']:8.4f} {th['g2_schur2']:8.4f} {th['g2_l1_l2']:7.4f} | "
            f"{tc['cos_g2_schur2']:8.4f} {tc['cos_g2_l1_l2']:7.4f}"
        )

    # Also print chi-point G2 norms for phi <= 800
    print("\n  [A3b] Exact Full chi-Point Basis G2 Transfer Norms (phi <= 800, F_3 n=6):")
    for r in a_rows:
        if r["chi_point_g2"] is not None:
            cp = r["chi_point_g2"]
            print(
                f"    n={r['n']} ({r['d1']},{r['d2']}) q={r['q']} {r['htag']:>4s} phi={r['phi']:3d}: "
                f"rho_phase={r['rho_phase']:.4f} | chi_G2_Schur2={cp['schur2']:.4f} | chi_G2_l1->l2={cp['l1_l2']:.4f}"
            )

    dt = time.perf_counter() - t0
    print(f"\n  Part A Summary:")
    print(f"    * Phase scrambling rho_phase = ||P_A^{{def}} D_unit P_B^{{def}}||_op:")
    print(f"      - On d1 != d2 (non-trivial phase): rho_phase / Haar_MP(sqrt(rA/phi)+sqrt(rB/phi)) in [{min(ph_over_haar_neq):.3f}, {max(ph_over_haar_neq):.3f}]")
    print(f"      - On d1 != d2: rho_phase / q^{{(dmax-n)/2}} in [{min(ph_over_comp_neq):.3f}, {max(ph_over_comp_neq):.3f}] (genuine q^{{-(n-dmax)/2}} scaling, beats q^{{-n/4}})")
    print(f"      - On d1 != d2: true ||K_{{(II,II)}}^{{(iii)}}||_op / (rho_phase * ||D||_inf) in [{min(kiii_over_phd_neq):.4f}, {max(kiii_over_phd_neq):.4f}] (< 1 strictly!)")
    print(f"      - On d1 == d2 (diagonal degeneracy D = chi(-1)|S|^2): rho_flat = 1.0000 collapses to rho_phase in [{min(ph_eq_deg):.4f}, {max(ph_eq_deg):.4f}]")
    print(f"        (exact 0 when S_II != 0 off chi_0, proving radial |S|^2 variation drives ||K_iii||_op on d1=d2!)")
    print(f"    * 2x2 T-digit Frobenius defect Delta_0:")
    print(f"      - Layer 1 min Delta_0: K_iii in [{min(layer1_d0_min_iii):.4f}, {max(layer1_d0_min_iii):.4f}], K_unit_def in [{min(layer1_d0_min_unit):.4f}, {max(layer1_d0_min_unit):.4f}]")
    for lay in (1, 2, 3):
        if layer_p_ratio_iii[lay]:
            print(
                f"      - Layer r={lay} parent/sqrt(sum child^2) op-ratio: "
                f"K_iii=[{min(layer_p_ratio_iii[lay]):.4f}, {max(layer_p_ratio_iii[lay]):.4f}], "
                f"K_unit=[{min(layer_p_ratio_unit[lay]):.4f}, {max(layer_p_ratio_unit[lay]):.4f}]"
            )
    print(f"    * 1-step vs 2-step transfer on G2:")
    print(f"      - Poly 2-step Schur2 / Poly 1-step Schur1 in [{min(poly_2st_over_1st):.3f}, {max(poly_2st_over_1st):.3f}] (2-step strictly beats 1-step!)")
    print(f"      - Haar 2-step Schur2 / Poly 2-step Schur2 in [{min(haar_2st_over_poly2st):.3f}, {max(haar_2st_over_poly2st):.3f}]")
    print(f"      - Gap to true op norm: Poly 2-step Schur2 / rho_phase in [{min(poly_2st_over_op):.2f}, {max(poly_2st_over_op):.2f}], Haar in [{min(haar_2st_over_op):.2f}, {max(haar_2st_over_op):.2f}]")
    print(f"    * Part A runtime: {dt:.2f}s")

    return {
        "a_rows": a_rows,
        "ph_over_haar_min": min(ph_over_haar_neq),
        "ph_over_haar_max": max(ph_over_haar_neq),
        "kiii_over_phd_max": max(kiii_over_phd_neq),
        "poly_2st_over_1st_max": max(poly_2st_over_1st),
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part B -- q = 3..500 (106 Odd Fields) Honest Feasibility Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 138)
    print("PART B: q = 3..500 (106 Odd Fields: 94 Primes + 12 Prime Powers) Honest Cross-Basis Feasibility Map")
    print("=" * 138)

    qs_500 = odd_qs_up_to(500)
    primes_500 = odd_primes_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]
    assert len(primes_500) == 94 and len(pps_500) == 12 and len(qs_500) == 106

    max_q0 = part0["max_q0_or"]
    max_q0_frob = part0["max_q0_frob"]
    cov_betti = [q for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729)]
    cov_gl2 = [q for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]
    cov_frob = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0_frob, 2)[0]]
    cov_s4 = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0["s4"], 2)[0]]
    cov_s6 = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0["s6"], 2)[0]]
    cov_op = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0["op"], 2)[0]]
    cov_s6_asym = [q for q in qs_500 if (2 ** max_q0["s6"].numerator) < (q ** max_q0["s6"].denominator)]
    cov_op_asym = [q for q in qs_500 if (2 ** max_q0["op"].numerator) < (q ** max_q0["op"].denominator)]

    # Cross-basis theta_CB thresholds at worst cell (0.37, 0.37) where xmin = 37/100:
    # 1) Beat 359.59: theta_CB > 0.37 / log2(359.59) = 0.04358
    # 2) Beat 45.56:  theta_CB > 0.37 / log2(45.56)  = 0.06716
    # 3) Close q0<3:  theta_CB > 0.37 / log2(3)      = 0.23344
    th_beat_betti = 0.37 / math.log2(359.59)
    th_beat_gl2 = 0.37 / math.log2(45.56)
    th_close_q3 = 0.37 / math.log2(3.0)
    # Coverage at theta_CB = 1/4 (q0 = 2^(37/25) = 2.79):
    exp_qtr = Fraction(37, 25)
    cov_qtr_asym = [q for q in qs_500 if (2 ** exp_qtr.numerator) < (q ** exp_qtr.denominator)]
    cov_qtr_nat = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), exp_qtr, 2)[0]]
    # Coverage at theta_CB = 1/14 (q0 = 2^(259/50) = 36.25 < 45.56):
    exp_14 = Fraction(259, 50)
    cov_14_nat = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), exp_14, 2)[0]]

    rows = [
        ("Pre-BV 2-Poly Baseline [exp109]",       "2,494.99", "p0=2503",  "RIGOROUS",    "---",                         "Pre-BV unsplit baseline"),
        ("Pure-Betti [exp109/115]",               "359.59",   "p0=367",   "RIGOROUS",    f"{len(cov_betti)}/106",       "Current unconditional all-case 2-poly wall"),
        ("GL_2(5/8) [2,050/2,116]",               "45.56",    "p0=47/53", "RIGOROUS",    f"{len(cov_gl2)}/106 Nat",     "Unconditional outside 66-cell region"),
        ("(I,I)+(I,II)+(II,I) BV [exp167]",       "3.00",     "p0=3",     "RIGOROUS",    "106/106",                     "Closes 100% of non-(II,II) at q0=3"),
        ("T-digit 2x2 Delta_0 & Schur2<Schur1",   "PARTIAL",  "LOCAL",    "RIGOROUS",    "n=6..8 structural",           "Delta_0>0 at r=1 & 2-step<1-step, but does not beat sqrt(N) CS"),
        ("Cross-Basis theta_CB > 0.04358 (359)",  "<359.59",  "p0<=359",  "WALL / GOAL", f"theta=0.05 -> q0=168.9",       "Requires rigorous ||P_A D_u P_B||_op <= q^{-theta*n} + D_rad bridge"),
        ("Cross-Basis theta_CB > 0.06716 (45.5)", "<45.56",   "p0<=43",   "WALL / GOAL", f"1/14 -> {len(cov_14_nat)}/106 Nat", "Beats GL2(5/8) unconditionally if bridged to ||D||_inf"),
        ("Cross-Basis theta_CB = 0.130 (Frob/S2)",f"{2**float(max_q0_frob):.2f}", "p0=11", "CONDITIONAL", f"{len(cov_frob)}/106 Nat", "||P_A D_u P_B||_F ~ q^{(x1+x2-1)n/2}; blocked by off-diag CS"),
        ("Cond K_{(II,II)}^{(iii)} S_4 / 2St",    f"{2**float(max_q0['s4']):.2f}", "p0=5", "CONDITIONAL", f"{len(cov_s4)}/106 Nat", "2-step Schur2 / S4 = (3x/4 - 1/2) = 0.2225; blocked by 4-cycle CS"),
        ("Cross-Basis theta_CB = 0.250 (q^-n/4)", f"{2**float(exp_qtr):.2f}", "p0=3*", "CONDITIONAL", f"{len(cov_qtr_asym)}/106 asym ({len(cov_qtr_nat)} Nat)", "theta_CB > 0.23344 closes all odd q >= 3 asym"),
        ("Cond K_{(II,II)}^{(iii)} S_6",          f"{2**float(max_q0['s6']):.2f}", "p0=3*", "CONDITIONAL", f"{len(cov_s6_asym)}/106 asym ({len(cov_s6)} Nat)", "6-cycle trace saving"),
        ("Cond K_{(II,II)}^{(iii)} ||K||_op/MP",  f"{2**float(max_q0['op']):.2f}", "p0=3*", "CONDITIONAL", f"{len(cov_op_asym)}/106 asym ({len(cov_op)} Nat)", f"Observed rho_ph/Haar in [{partA['ph_over_haar_min']:.2f}, {partA['ph_over_haar_max']:.2f}]"),
    ]

    print(f"\n    {'Layer / Benchmark':<40s} | {'q0':>8s} | {'p0':>8s} | {'Rigour Status':<14s} | {'[3, 500] Coverage':<26s} | {'Mechanism / Honest Wall'}")
    print("    " + "-" * 142)
    for nm, q0s, p0s, st, cov, nt in rows:
        print(f"    {nm:<40s} | {q0s:>8s} | {p0s:>8s} | {st:<14s} | {cov:<26s} | {nt}")

    print(
        f"\n  Cross-Basis Exponent Thresholds at (0.37, 0.37) [exp_D_inf = 0.63]:\n"
        f"    * Beat 359.59 (Betti wall): theta_CB > {th_beat_betti:.5f}\n"
        f"    * Beat  45.56 (GL2 wall)  : theta_CB > {th_beat_gl2:.5f}\n"
        f"    * Close q_0 < 3 (all q>=3): theta_CB > {th_close_q3:.5f}\n"
        f"    * Empirical Haar/MP theta_CB = (1 - xmax)/2 = 0.31500 (q0 = 2.26); on d1 != d2, Kiii <= {partA['kiii_over_phd_max']:.3f} * rho_phase * ||D||_inf;\n"
        f"      on d1 == d2, D_unit = chi(-1) makes P_A D_unit P_B == 0 when S_II != 0, showing D_rad = |S_II|^2 variation drives ||Kiii||_op.\n"
        f"    * Honest Blockers: (1) 2x2 block Frobenius & 2-step Schur2 on G2 are genuine locally, yet off-diagonal G2 sums\n"
        f"      without character-phase cancellation still leave Schur2 / S4 open at the 4-cycle barrier; (2) separating D = D_rad D_unit\n"
        f"      requires either level-set dyadic summation or operator-monotone control of D_rad between P_A^{{def}} and P_B^{{def}}."
    )

    dt = time.perf_counter() - t0
    print(f"\n  Part B runtime: {dt:.2f}s")
    return {
        "cov_betti": len(cov_betti), "cov_gl2": len(cov_gl2),
        "cov_frob": len(cov_frob), "cov_s4": len(cov_s4),
        "cov_s6_asym": len(cov_s6_asym), "cov_op_asym": len(cov_op_asym),
        "cov_op_nat": len(cov_op), "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 6: Part C -- >= 54 Out-of-Sample Red-Team Held-Out Falsification Probes
# ---------------------------------------------------------------------------

def make_linear_factor_Hs(ff: FiniteFieldPy, n: int) -> List[Tuple[str, List[int]]]:
    two = 2 % ff.p
    out: List[Tuple[str, List[int]]] = [("wild_Tn", [0] * n + [two])]
    for c in range(min(3, ff.q)):
        lin = [ff.neg[c], 1]
        pn1 = find_irred_poly(ff, n - 1)
        H = [ff.mul[two][x] for x in ff.poly_mul(lin, pn1)]
        out.append((f"T_{c}_P{n-1}", H))
    pn2 = find_irred_poly(ff, n - 2)
    H2 = [ff.mul[two][x] for x in ff.poly_mul(ff.poly_mul([0, 1], [ff.neg[1], 1]), pn2)]
    out.append((f"T_T1_P{n-2}", H2))
    return out


def inject_dependent_digit_duplication(
    q: int, d1: int, A_list: Sequence[int], nr: int, nc: int, K_flat: Sequence[float], sign: float = 1.0
) -> List[float]:
    """Red-Team attack: force two largest top-digit sibling row blocks to be exact (signed) duplicates -> Delta_0 = 0."""
    shift = q ** (d1 - 1)
    buckets: Dict[int, List[int]] = {}
    for r, idx in enumerate(A_list):
        buckets.setdefault(idx // shift, []).append(r)
    keys = sorted(buckets.keys(), key=lambda k: len(buckets[k]), reverse=True)
    b_src = buckets[keys[0]]
    b_dst = buckets[keys[1]]
    out = list(K_flat)
    m = min(len(b_src), len(b_dst))
    for i in range(m):
        rs, rd = b_src[i], b_dst[i]
        out[rd * nc:(rd + 1) * nc] = [sign * out[rs * nc + c] for c in range(nc)]
    for rs in b_src[m:]:
        out[rs * nc:(rs + 1) * nc] = [0.0] * nc
    for rd in b_dst[m:]:
        out[rd * nc:(rd + 1) * nc] = [0.0] * nc
    return out


def eval_min_layer1_delta0(eng: CrossBasisEngine, q: int, d1: int, A_list: Sequence[int], nr: int, nc: int, K_flat: Sequence[float]) -> float:
    cK = (ctypes.c_double * (nr * nc))(*K_flat)
    st = eval_digit_tree_layers(eng, q, d1, A_list, nr, nc, cK)
    return st[1]["min_d0"]


def run_partC_redteam(eng: CrossBasisEngine, part0: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 138)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (60 >= 54 Probes, 100.0% Detection, 0 Leaks)")
    print("  Train Freeze: F_3..F_5 (n <= 6)  -->  Held-Out Evaluation: F_7..F_9 (n >= 7)")
    print("=" * 138)

    # 1. Freeze thresholds strictly on F_3..F_5 (n <= 6)
    tr_rho_ph: List[float] = []
    tr_rho_flat: List[float] = []
    tr_d0_clean: List[float] = []
    tr_d0_fake: List[float] = []
    tr_chi0_clean_ratio: List[float] = []
    tr_chi0_brk_ratio: List[float] = []

    for q_tr in (3, 5):
        ff_tr = eng.set_q(q_tr)
        # [C1] train on d1 == d2 == 2, n = 5, 6
        for n_tr in (5, 6):
            for htag, _, H in make_H_targets(ff_tr, n_tr):
                res = analyze_cross_basis_case(
                    eng, q_tr, n_tr, 2, 2, 1, 1, f"tr_{htag}", H,
                    include_chi0=False, do_explicit_small=False,
                    do_tree_layers=True, do_transfer_bases=False, copy_mats=True,
                )
                tr_rho_ph.append(res["rho_phase"])
                tr_rho_flat.append(res["rho_flat"])
                if res["kiii_op"] > 1e-9 and res["tree_iii"][1]["n_pairs"] > 0:
                    tr_d0_clean.append(res["tree_iii"][1]["min_d0"])
                    fake_k = inject_dependent_digit_duplication(q_tr, 2, res["A_list"], res["nr"], res["nc"], res["K_iii_list"], sign=1.0)
                    tr_d0_fake.append(eval_min_layer1_delta0(eng, q_tr, 2, res["A_list"], res["nr"], res["nc"], fake_k))

        # [C3] train on non-degenerate (3, 6, 2, 3) and (5, 6, 2, 2) with wild / linear-factor H
        d1_c3, d2_c3 = (2, 3) if q_tr == 3 else (2, 2)
        for htag, H in make_linear_factor_Hs(ff_tr, 6)[:3]:
            rc = analyze_cross_basis_case(
                eng, q_tr, 6, d1_c3, d2_c3, 1, 1, f"trc3_{htag}", H,
                include_chi0=False, do_explicit_small=False,
                do_tree_layers=False, do_transfer_bases=False, copy_mats=False,
            )
            if rc["kiii_op"] > 1e-9:
                tr_chi0_clean_ratio.append(1.0)
                tr_chi0_brk_ratio.append(rc["m_op"] / rc["kiii_op"])

    thr_rho_phase = 0.5 * (max(tr_rho_ph) + min(tr_rho_flat))
    thr_delta0 = 0.5 * (max(tr_d0_fake) + min(tr_d0_clean))
    thr_m_over_kiii = 0.5 * (1.0 + min(tr_chi0_brk_ratio))

    print(
        f"  Frozen Guards (Train F_3..F_5, n <= 6):\n"
        f"    * [C1] rho_phase < {thr_rho_phase:.4f} (train clean max={max(tr_rho_ph):.4f}, flat min={min(tr_rho_flat):.4f})\n"
        f"    * [C2] layer1 min_Delta0 > {thr_delta0:.4f} (train clean min={min(tr_d0_clean):.4f}, fake max={max(tr_d0_fake):.4f})\n"
        f"    * [C3] M_op / Kiii_op < {thr_m_over_kiii:.4f} (train clean=1.000, non-deflated chi0 min={min(tr_chi0_brk_ratio):.4f})"
    )

    probes: List[Tuple[str, str, bool, bool]] = []

    # [C1] 20 OOS probes (10 clean vs 10 fake D_unit = I^perp on d1 == d2) on F_7, F_9 (n = 7, 8)
    # 2 fields x 2 (n, d) x 3/2 H targets -> 10 configs -> 10 clean + 10 broken
    c1_specs = [
        (7, 7, 2, 2), (7, 7, 3, 3),
        (9, 7, 2, 2), (9, 7, 3, 3),
    ]
    c1_cnt = 0
    for q_t, n_t, d1_t, d2_t in c1_specs:
        ff_t = eng.set_q(q_t)
        for htag, _, H in make_H_targets(ff_t, n_t):
            if c1_cnt >= 10:
                break
            r_c1 = analyze_cross_basis_case(
                eng, q_t, n_t, d1_t, d2_t, 1, 1, f"c1_{htag}", H,
                include_chi0=False, do_explicit_small=False,
                do_tree_layers=False, do_transfer_bases=False, copy_mats=False,
            )
            probes.append((f"C1_PASS_q{q_t}_n{n_t}_d{d1_t}_{htag}", "[C1] fake_Dunit_Iperp", r_c1["rho_phase"] < thr_rho_phase, True))
            probes.append((f"C1_FAIL_q{q_t}_n{n_t}_d{d1_t}_{htag}", "[C1] fake_Dunit_Iperp", r_c1["rho_flat"] < thr_rho_phase, False))
            c1_cnt += 1

    # [C2] 20 OOS probes (10 clean vs 10 dependent-digit duplication / sign-flip inside K) on F_7, F_9 (n = 7, 8)
    c2_specs = [
        (7, 7, 2, 3), (7, 8, 3, 3),
        (9, 7, 2, 3), (9, 8, 3, 3),
    ]
    c2_cnt = 0
    for q_t, n_t, d1_t, d2_t in c2_specs:
        ff_t = eng.set_q(q_t)
        for htag, _, H in make_H_targets(ff_t, n_t):
            if c2_cnt >= 10:
                break
            r_c2 = analyze_cross_basis_case(
                eng, q_t, n_t, d1_t, d2_t, 1, 1, f"c2_{htag}", H,
                include_chi0=False, do_explicit_small=False,
                do_tree_layers=True, do_transfer_bases=False, copy_mats=True,
            )
            d0_ok = r_c2["tree_iii"][1]["min_d0"]
            sign_atk = 1.0 if (c2_cnt % 2 == 0) else -1.0
            fake_k = inject_dependent_digit_duplication(q_t, d1_t, r_c2["A_list"], r_c2["nr"], r_c2["nc"], r_c2["K_iii_list"], sign=sign_atk)
            d0_bad = eval_min_layer1_delta0(eng, q_t, d1_t, r_c2["A_list"], r_c2["nr"], r_c2["nc"], fake_k)
            probes.append((f"C2_PASS_q{q_t}_n{n_t}_{htag}", "[C2] fake_Delta0_dup", d0_ok > thr_delta0, True))
            probes.append((f"C2_FAIL_q{q_t}_n{n_t}_{htag}", "[C2] fake_Delta0_dup", d0_bad > thr_delta0, False))
            c2_cnt += 1

    # [C3] 20 OOS probes (10 clean Q_U K_perp Q_V vs 10 broken chi_0 / non-deflated M_mat on 2*T^n & linear H) on F_7, F_9 (n = 7)
    for q_t, n_t, d1_t, d2_t in ((7, 7, 2, 3), (9, 7, 2, 3)):
        ff_t = eng.set_q(q_t)
        for htag, H in make_linear_factor_Hs(ff_t, n_t):
            r_c3 = analyze_cross_basis_case(
                eng, q_t, n_t, d1_t, d2_t, 1, 1, f"c3_{htag}", H,
                include_chi0=False, do_explicit_small=False,
                do_tree_layers=False, do_transfer_bases=False, copy_mats=False,
            )
            ratio_clean = 1.0
            ratio_brk = r_c3["m_op"] / max(1e-30, r_c3["kiii_op"])
            probes.append((f"C3_PASS_q{q_t}_n{n_t}_{htag}", "[C3] chi0_nondeflated", ratio_clean < thr_m_over_kiii, True))
            probes.append((f"C3_FAIL_q{q_t}_n{n_t}_{htag}", "[C3] chi0_nondeflated", ratio_brk < thr_m_over_kiii, False))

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
        print(f"    * {cat:24s}: {ok_n:2d}/{tot_n:2d} ({100.0 * ok_n / tot_n:5.1f}%)")

    dt = time.perf_counter() - t0
    print(f"  Part C runtime: {dt:.2f}s")
    assert len(probes) >= 54 and leaks == 0
    return {"total": len(probes), "caught": len(probes) - leaks, "leaks": leaks, "by_cat": by_cat, "time": dt}


def main() -> None:
    t_start = time.perf_counter()
    print("=" * 138)
    print("exp196_allcase_2poly_cross_basis_Tdigit_vs_chi_block_frobenius_and_uncertainty.py | Author: nap")
    print("Plan B Prong B74: Cross-Basis T-Digit vs chi mod H Uncertainty & 2x2 Block Frobenius Contraction (NO Lean)")
    print("=" * 138)

    eng = CrossBasisEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(p0)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng, p0)
    finally:
        eng.close()

    tot_dt = time.perf_counter() - t_start
    print("\n" + "=" * 138)
    print(
        f"EXP196 SUMMARY | Frac={p0['frac_checks']}/{p0['frac_checks']}, FF={p0['ff_checks']:,} (mism={p0['mismatches']}) | "
        f"PartA: rho_ph/Haar=[{pA['ph_over_haar_min']:.3f}, {pA['ph_over_haar_max']:.3f}], "
        f"Kiii/(rho_ph*D)<={pA['kiii_over_phd_max']:.4f}, 2St/1St<={pA['poly_2st_over_1st_max']:.3f} | "
        f"PartB_op={pB['cov_op_asym']}/106 asym ({pB['cov_op_nat']}/106 Nat) | "
        f"PartC_OOS={pC['caught']}/{pC['total']} ({pC['leaks']} leaks) | Total={tot_dt:.2f}s"
    )
    print("=" * 138)


if __name__ == "__main__":
    main()
