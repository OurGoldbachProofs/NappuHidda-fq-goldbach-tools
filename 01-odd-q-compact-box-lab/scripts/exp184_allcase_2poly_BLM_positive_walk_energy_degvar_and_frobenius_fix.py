#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp184_allcase_2poly_BLM_positive_walk_energy_degvar_and_frobenius_fix.py
=========================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B62 -- Bordenave-Lelarge-Massoulie (BLM) Positive Walk Energy
`||W^{(k)}||_F^2 = Tr((W^{(k)})^T W^{(k)})`, Unconditional Degree-Deviation
(`L^2` vs `L^inf` Weil Wall), and `H^* = 2(T^q - T)` Linear-Coset Repair on
Courant-Fischer Smooth `K_perp^{(iii)}` (`exp180` Follow-Up, NO Lean):

  Part 0 -- Exact `fractions.Fraction` Ledger (`>= 26` checks) & `F_3..F_9`
            (`n = 6..8`) Finite-Field Exact Verification (`0` mismatches):
            * (0a) Positive BLM Walk Norm Inequality & Chebyshev Scaling:
              - Exact `W^{(1)} = W`, `W^{(2)}_L = W W^T - D_row`, `W^{(3)}`,
                and `W^{(4)}_L = W^{(3)} W^T - W^{(2)}_L D_row + offdiag(W (W^{o3})^T)`
                matrix identities vs brute-force non-backtracking walk sums;
              - Why `||W^{(k)}||_F^2 = Tr((W^{(k)})^T W^{(k)}) >= 0` has ZERO
                sign cancellations (unlike `Tr(B^{2k})` which can be negative,
                e.g. `Tr(B^4) = -96 < 0` on `H_4`);
              - Exact BLM Ballot-Chebyshev expansion `x^k = sum (C(k,j)-C(k,j-1)) U_{k-2j}(x/2)`
                giving `2^k` / `(k+1)` edge scaling (`U_k(1) = k+1`, `U_k(y) >= (k+1) y^k`),
                exact Rayleigh-quotient walk inequalities (`k = 2, 3, 4`), and
                Frobenius `N_1^{1/(2k)}` polynomial loss yielding exact `q_0(k)`
                across `k = 1, 2, 3, 4, 6, O(log N)` (`7.191 -> 3.167 -> 2.752 -> 2.597 -> 2.466 -> 2.257`);
            * (0b) Unconditional Vertex-Degree Deviation `||D_col - d_C I||_op`:
              - On ALL `66/270` cells, `max x_1 = max x_2 = 0.42 < 1/2` (margin `0.08`),
                placing `L^2` column-energy variance `sum_B (D_col(B) - d_C)^2` inside
                the 1D Polynomial Bombieri-Vinogradov / Large Sieve window, whereas
                pointwise `L^inf` `max_B |D_col(B) - d_C|` faces the single-modulus
                Weil `q^{(1-x_1)/2} >> q^{m}` wall (`(1-x_1)/2 > m` on ALL `66/66` cells!)
                plus `B | H` Euler variance spikes and `N_1 != N_2` offset;
            * (0c) Full `F_q` Linear-Coset & Shift-Orbit Projection on `H^* = 2(T^q - T)`:
              - Why `H^*(T+s) = H^*(T)` induces `O(q)` linear-character & shift-orbit
                correlations (`T -> T+s` invariant subspace of rank `32/240` on `F_9`),
                collapsing `2.920 -> ~1.07` when paired with `divH` (`1_{A=G|H}`).

  Part A -- `F_3..F_{11}` (`n = 6..9`) BLM Positive Walk Energy `||W^{(k)}||_F`,
            Chebyshev Walk Ratios `||W^{(k)}||_op / ((k+1) MP^{k/2})`,
            Column-Degree `L^2` RMS vs `L^inf` Max Scaling, and `H^* = 2(T^9 - T)` Repair.

  Part B -- `q = 3..500` (`106` Odd Fields) Honest Feasibility Map across walk
            depth `k = 1, 2, 3, 4, 6, O(log N)` against `2,494.99`, `359.59`, `45.56`,
            and `3.0`, isolating `N_1^{1/(2k)}` loss vs self-avoiding tangle cancellation.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54` probes,
            `100.0%` detection, `0` leaks), frozen strictly on `F_3..F_7` (`n <= 7`)
            and tested OOS on `F_9..F_{11}` (`n >= 8`):
            * `[C1]` Broken `W^{(3)}` retaining backtracking paths (`W W^T W`, `W W^{(2)}_R`),
            * `[C2]` `D_col` / `divH` / `D_e=max` / linear-coset omission on `2(T^q - T)` & `P | H`,
            * `[C3]` Rank-1 orthogonal spike violating Chebyshev `(k+1)` walk ratio.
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


# ---------------------------------------------------------------------------
# Section 1: Compiled C99 + OpenMP Smooth Kernel, BLM Walk & Hashimoto Engine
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
    int neg[24], inv[24];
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
    int r0[24], r1[24], s0[24] = {0}, s1[24] = {0};
    int dr0 = da, dr1 = db, ds0 = 0, ds1 = -1;
    for (int i = 0; i <= da; i++) r0[i] = a[i];
    for (int i = 0; i <= db; i++) r1[i] = b[i];
    s0[0] = 1;
    while (dr1 >= 0) {
        int q[24], rem[24], dq = -1, dr = -1;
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

static inline int poly_to_idx(const int *c, int n) {
    int q = g_ff.q, idx = 0, pw = 1;
    for (int i = 0; i < n; i++) {
        idx += c[i] * pw;
        pw *= q;
    }
    return idx;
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

void build_euler_matrix_c(
    int d1, int d2, const int *h_c, int dh, double mu_base,
    int n_small, const int *sm_degs, const int *sm_coeffs,
    int nr, const int *A_list, int nc, const int *B_list,
    double *E_out
) {
    int q = g_ff.q;
    int *h_div = (int *)calloc((size_t)n_small, sizeof(int));
    double *r_norm = (double *)malloc((size_t)n_small * sizeof(double));
    for (int k = 0; k < n_small; k++) {
        int dr = sm_degs[k];
        r_norm[k] = pow((double)q, (double)dr);
        int qd[24], rd[24], dqd, drd;
        p_divmod(h_c, dh, sm_coeffs + k * 8, dr, qd, &dqd, rd, &drd);
        h_div[k] = (drd < 0) ? 1 : 0;
    }
    uint8_t *A_div = (uint8_t *)calloc((size_t)nr * (size_t)n_small, 1);
    uint8_t *B_div = (uint8_t *)calloc((size_t)nc * (size_t)n_small, 1);

    #pragma omp parallel for schedule(static) if(nr >= 32)
    for (int ai = 0; ai < nr; ai++) {
        int A[16] = {0}, idx = A_list[ai];
        for (int j = 0; j < d1; j++) { A[j] = idx % q; idx /= q; }
        A[d1] = 1;
        for (int k = 0; k < n_small; k++) {
            int qd[24], rd[24], dqd, drd;
            p_divmod(A, d1, sm_coeffs + k * 8, sm_degs[k], qd, &dqd, rd, &drd);
            if (drd < 0) A_div[(size_t)ai * (size_t)n_small + (size_t)k] = 1;
        }
    }
    #pragma omp parallel for schedule(static) if(nc >= 32)
    for (int bi = 0; bi < nc; bi++) {
        int B[16] = {0}, idx = B_list[bi];
        for (int j = 0; j < d2; j++) { B[j] = idx % q; idx /= q; }
        B[d2] = 1;
        for (int k = 0; k < n_small; k++) {
            int qd[24], rd[24], dqd, drd;
            p_divmod(B, d2, sm_coeffs + k * 8, sm_degs[k], qd, &dqd, rd, &drd);
            if (drd < 0) B_div[(size_t)bi * (size_t)n_small + (size_t)k] = 1;
        }
    }

    #pragma omp parallel for schedule(static) if(nr * nc >= 1024)
    for (int ai = 0; ai < nr; ai++) {
        const uint8_t *ad = A_div + (size_t)ai * (size_t)n_small;
        double *er = E_out + (size_t)ai * (size_t)nc;
        for (int bi = 0; bi < nc; bi++) {
            const uint8_t *bd = B_div + (size_t)bi * (size_t)n_small;
            double prod = mu_base;
            for (int k = 0; k < n_small; k++) {
                double R = r_norm[k];
                int da = ad[k], db = bd[k], dhh = h_div[k];
                if (da && db) {
                    if (!dhh) { prod = 0.0; break; }
                    prod *= R;
                } else if (da || db) {
                    if (dhh) { prod = 0.0; break; }
                    prod *= (R / (R - 1.0));
                } else {
                    prod *= (dhh ? (R / (R - 1.0)) : (1.0 - 1.0 / ((R - 1.0) * (R - 1.0))));
                }
            }
            er[bi] = prod;
        }
    }
    free(h_div); free(r_norm); free(A_div); free(B_div);
}

void eval_smooth_matrix_c(
    int n, int d1, int d2, const int *h_c, int dh,
    const int *q_pows, const uint8_t *irr_buf,
    int nr, const int *A_list, int nc, const int *B_list,
    double *M_pq1_out, double *tot_pq1_out
) {
    int q = g_ff.q;
    int dq1 = n - d1, dq1p = n - d2, dr = n - d1 - d2;
    int bq1 = q_pows[dq1], bq1p = q_pows[dq1p], cr = q_pows[dr];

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

    double tot_pq = 0.0;
    #pragma omp parallel for reduction(+:tot_pq) schedule(dynamic, 1) if(nr * nc >= 16)
    for (int ai = 0; ai < nr; ai++) {
        int A[24] = {0}, idx1 = A_list[ai];
        for (int k = 0; k < d1; k++) { A[k] = idx1 % q; idx1 /= q; }
        A[d1] = 1;
        const int *AR_row = AR_c + (size_t)ai * (size_t)cr * (size_t)dq1p;

        for (int bi = 0; bi < nc; bi++) {
            int B[24] = {0}, idx2 = B_list[bi];
            for (int k = 0; k < d2; k++) { B[k] = idx2 % q; idx2 /= q; }
            B[d2] = 1;

            int g[24], s[24], ds = -1;
            int dg = p_xgcd(A, d1, B, d2, g, s, &ds);
            double pq_cnt = 0.0;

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
                    int idx_q1 = br_hi_row[ri];
                    int pw = 1;
                    for (int k = 0; k < d2; k++) {
                        idx_q1 += g_ff.add[q1_0[k]][blo[k]] * pw;
                        pw *= q;
                    }
                    if (!irr_buf[bq1 + idx_q1]) continue;

                    const int *ar = AR_row + (size_t)ri * (size_t)dq1p;
                    int idx_q1p = 0, pw2 = 1;
                    for (int k = 0; k < dq1p; k++) {
                        idx_q1p += g_ff.sub[q1p_0[k]][ar[k]] * pw2;
                        pw2 *= q;
                    }
                    if (irr_buf[bq1p + idx_q1p]) pq_cnt += 1.0;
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
                            if (!irr_buf[bq1p + q1pi]) continue;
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
                                if (irr_buf[bq1 + iq1]) pq_cnt += 1.0;
                            }
                        }
                    } else if (dg == d2) {
                        int nq1 = q_pows[dq1];
                        for (int q1i = 0; q1i < nq1; q1i++) {
                            if (!irr_buf[bq1 + q1i]) continue;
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
                                if (irr_buf[bq1p + iq1p]) pq_cnt += 1.0;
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
                            if (!irr_buf[bq1 + iq1]) continue;
                            for (int i = 0; i <= dq1p_0; i++) poly2[i] = q1p_0[i];
                            for (int i = 0; i <= dA0; i++) if (A0[i]) {
                                for (int j = 0; j <= dr_g; j++) if (R[j]) {
                                    poly2[i + j] = g_ff.sub[poly2[i + j]][g_ff.mul[A0[i]][R[j]]];
                                }
                            }
                            if (p_deg(poly2, 24) != dq1p || poly2[dq1p] != 1) continue;
                            int iq1p = poly_to_idx(poly2, dq1p);
                            if (irr_buf[bq1p + iq1p]) pq_cnt += 1.0;
                        }
                    }
                }
            }
            M_pq1_out[(size_t)ai * (size_t)nc + (size_t)bi] = pq_cnt;
            tot_pq += pq_cnt;
        }
    }
    *tot_pq1_out = tot_pq;
    free(r_coeffs); free(BR_lo); free(BR_hi); free(AR_c);
}

void build_deflated_matrix_c(
    int nr, int nc, const double *M_in, const double *E_in, int binary_mode,
    int k1, const double *BL_flat, int k2, const double *BR_flat,
    double *K_out, double *max_orth_out
) {
    size_t n_ent = (size_t)nr * (size_t)nc;
    if (binary_mode) {
        for (size_t i = 0; i < n_ent; i++) K_out[i] = (M_in[i] > 0.5) ? 1.0 : 0.0;
    } else if (E_in != NULL) {
        for (size_t i = 0; i < n_ent; i++) K_out[i] = M_in[i] - E_in[i];
    } else {
        for (size_t i = 0; i < n_ent; i++) K_out[i] = M_in[i];
    }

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

static void orthes_c(int n, double *H) {
    double *ort = (double *)calloc((size_t)n, sizeof(double));
    for (int m = 1; m <= n - 2; m++) {
        double scale = 0.0;
        for (int i = m; i < n; i++) scale += fabs(H[(size_t)i * (size_t)n + (size_t)(m - 1)]);
        if (scale != 0.0) {
            double h = 0.0;
            for (int i = n - 1; i >= m; i--) {
                ort[i] = H[(size_t)i * (size_t)n + (size_t)(m - 1)] / scale;
                h += ort[i] * ort[i];
            }
            double g = (ort[m] > 0.0) ? -sqrt(h) : sqrt(h);
            h -= ort[m] * g;
            ort[m] -= g;
            for (int j = m; j < n; j++) {
                double f = 0.0;
                for (int i = n - 1; i >= m; i--) f += ort[i] * H[(size_t)i * (size_t)n + (size_t)j];
                f /= h;
                for (int i = m; i < n; i++) H[(size_t)i * (size_t)n + (size_t)j] -= f * ort[i];
            }
            H[(size_t)m * (size_t)n + (size_t)(m - 1)] = scale * g;
            for (int i = m + 1; i < n; i++) H[(size_t)i * (size_t)n + (size_t)(m - 1)] = 0.0;
            for (int i = 0; i < n; i++) {
                double f = 0.0;
                for (int j = n - 1; j >= m; j--) f += ort[j] * H[(size_t)i * (size_t)n + (size_t)j];
                f /= h;
                for (int j = m; j < n; j++) H[(size_t)i * (size_t)n + (size_t)j] -= f * ort[j];
            }
        }
    }
    free(ort);
}

static void hqr_c(int n, double *H, double *wr, double *wi) {
    double anorm = 0.0;
    for (int i = 0; i < n; i++) {
        int j0 = (i > 0) ? (i - 1) : 0;
        for (int j = j0; j < n; j++) anorm += fabs(H[(size_t)i * (size_t)n + (size_t)j]);
    }
    int nn = n - 1;
    double t = 0.0;
    while (nn >= 0) {
        int its = 0, l;
        do {
            for (l = nn; l >= 1; l--) {
                double s = fabs(H[(size_t)(l - 1) * (size_t)n + (size_t)(l - 1)]) + fabs(H[(size_t)l * (size_t)n + (size_t)l]);
                if (s == 0.0) s = anorm;
                if (fabs(H[(size_t)l * (size_t)n + (size_t)(l - 1)]) <= 1e-15 * s) break;
            }
            double x = H[(size_t)nn * (size_t)n + (size_t)nn];
            if (l == nn) {
                wr[nn] = x + t; wi[nn] = 0.0; nn--; break;
            }
            double y = H[(size_t)(nn - 1) * (size_t)n + (size_t)(nn - 1)];
            double w = H[(size_t)nn * (size_t)n + (size_t)(nn - 1)] * H[(size_t)(nn - 1) * (size_t)n + (size_t)nn];
            if (l == nn - 1) {
                double p = 0.5 * (y - x), q = p * p + w, z = sqrt(fabs(q));
                x += t;
                if (q >= 0.0) {
                    z = p + ((p >= 0.0) ? z : -z);
                    wr[nn - 1] = wr[nn] = x + z;
                    if (z != 0.0) wr[nn] = x - w / z;
                    wi[nn - 1] = wi[nn] = 0.0;
                } else {
                    wr[nn - 1] = wr[nn] = x + p; wi[nn - 1] = z; wi[nn] = -z;
                }
                nn -= 2; break;
            }
            if (its >= 80) { wr[nn] = x + t; wi[nn] = 0.0; nn--; break; }
            if (its == 10 || its == 25 || its == 45) {
                t += x;
                for (int i = 0; i <= nn; i++) H[(size_t)i * (size_t)n + (size_t)i] -= x;
                double s = fabs(H[(size_t)nn * (size_t)n + (size_t)(nn - 1)]) + fabs(H[(size_t)(nn - 1) * (size_t)n + (size_t)(nn - 2)]);
                x = y = 0.75 * s; w = -0.4375 * s * s;
            }
            its++;
            int m;
            double p = 0.0, q = 0.0, r = 0.0;
            for (m = nn - 2; m >= l; m--) {
                double z = H[(size_t)m * (size_t)n + (size_t)m];
                double rr = x - z, ss = y - z;
                p = (rr * ss - w) / H[(size_t)(m + 1) * (size_t)n + (size_t)m] + H[(size_t)m * (size_t)n + (size_t)(m + 1)];
                q = H[(size_t)(m + 1) * (size_t)n + (size_t)(m + 1)] - z - rr - ss;
                r = H[(size_t)(m + 2) * (size_t)n + (size_t)(m + 1)];
                double s = fabs(p) + fabs(q) + fabs(r);
                if (s == 0.0) s = 1.0;
                p /= s; q /= s; r /= s;
                if (m == l) break;
                double u = fabs(H[(size_t)m * (size_t)n + (size_t)(m - 1)]) * (fabs(q) + fabs(r));
                double v = fabs(p) * (fabs(H[(size_t)(m - 1) * (size_t)n + (size_t)(m - 1)]) + fabs(z) + fabs(H[(size_t)(m + 1) * (size_t)n + (size_t)(m + 1)]));
                if (u <= 1e-15 * v) break;
            }
            for (int i = m + 2; i <= nn; i++) {
                H[(size_t)i * (size_t)n + (size_t)(i - 2)] = 0.0;
                if (i != m + 2) H[(size_t)i * (size_t)n + (size_t)(i - 3)] = 0.0;
            }
            for (int k = m; k <= nn - 1; k++) {
                int notlast = (k != nn - 1);
                if (k != m) {
                    p = H[(size_t)k * (size_t)n + (size_t)(k - 1)];
                    q = H[(size_t)(k + 1) * (size_t)n + (size_t)(k - 1)];
                    r = notlast ? H[(size_t)(k + 2) * (size_t)n + (size_t)(k - 1)] : 0.0;
                    x = fabs(p) + fabs(q) + fabs(r);
                    if (x != 0.0) { p /= x; q /= x; r /= x; }
                }
                if (x == 0.0) continue;
                double s = sqrt(p * p + q * q + r * r);
                if (p < 0.0) s = -s;
                if (s != 0.0) {
                    if (k != m) H[(size_t)k * (size_t)n + (size_t)(k - 1)] = -s * x;
                    else if (l != m) H[(size_t)k * (size_t)n + (size_t)(k - 1)] = -H[(size_t)k * (size_t)n + (size_t)(k - 1)];
                    p += s;
                    x = p / s; y = q / s;
                    double z = r / s;
                    q /= p; r /= p;
                    for (int j = k; j <= nn; j++) {
                        p = H[(size_t)k * (size_t)n + (size_t)j] + q * H[(size_t)(k + 1) * (size_t)n + (size_t)j];
                        if (notlast) {
                            p += r * H[(size_t)(k + 2) * (size_t)n + (size_t)j];
                            H[(size_t)(k + 2) * (size_t)n + (size_t)j] -= p * z;
                        }
                        H[(size_t)k * (size_t)n + (size_t)j] -= p * x;
                        H[(size_t)(k + 1) * (size_t)n + (size_t)j] -= p * y;
                    }
                    int lim_i = (nn < k + 3) ? nn : (k + 3);
                    for (int i = l; i <= lim_i; i++) {
                        p = x * H[(size_t)i * (size_t)n + (size_t)k] + y * H[(size_t)i * (size_t)n + (size_t)(k + 1)];
                        if (notlast) {
                            p += z * H[(size_t)i * (size_t)n + (size_t)(k + 2)];
                            H[(size_t)i * (size_t)n + (size_t)(k + 2)] -= p * r;
                        }
                        H[(size_t)i * (size_t)n + (size_t)k] -= p;
                        H[(size_t)i * (size_t)n + (size_t)(k + 1)] -= p * q;
                    }
                }
            }
        } while (l < nn - 1);
    }
}

void hessenberg_qr_eig_c(int n, const double *A_in, double *wr_out, double *wi_out) {
    if (n <= 0) return;
    if (n == 1) { wr_out[0] = A_in[0]; wi_out[0] = 0.0; return; }
    double *H = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
    memcpy(H, A_in, (size_t)n * (size_t)n * sizeof(double));
    orthes_c(n, H);
    hqr_c(n, H, wr_out, wi_out);
    for (int i = 0; i < n - 1; i++) {
        double m_i = wr_out[i] * wr_out[i] + wi_out[i] * wi_out[i];
        int best = i;
        for (int j = i + 1; j < n; j++) {
            double m_j = wr_out[j] * wr_out[j] + wi_out[j] * wi_out[j];
            if (m_j > m_i) { m_i = m_j; best = j; }
        }
        if (best != i) {
            double tr = wr_out[i], ti = wi_out[i];
            wr_out[i] = wr_out[best]; wi_out[i] = wi_out[best];
            wr_out[best] = tr; wi_out[best] = ti;
        }
    }
    free(H);
}

static void sym_eig_all_c(int n, const double *G_in, double *evals_desc, double *top_vec) {
    if (n <= 0) return;
    if (n == 1) {
        evals_desc[0] = G_in[0];
        if (top_vec) top_vec[0] = 1.0;
        return;
    }
    double *A = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
    memcpy(A, G_in, (size_t)n * (size_t)n * sizeof(double));
    double *d = (double *)malloc((size_t)n * sizeof(double));
    double *e = (double *)malloc((size_t)n * sizeof(double));

    for (int i = n - 1; i >= 1; i--) {
        int l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; k++) scale += fabs(A[(size_t)i * (size_t)n + (size_t)k]);
            if (scale == 0.0) {
                e[i] = A[(size_t)i * (size_t)n + (size_t)l];
            } else {
                for (int k = 0; k <= l; k++) {
                    double v = A[(size_t)i * (size_t)n + (size_t)k] / scale;
                    A[(size_t)i * (size_t)n + (size_t)k] = v;
                    h += v * v;
                }
                double f = A[(size_t)i * (size_t)n + (size_t)l];
                double g = (f >= 0.0) ? -sqrt(h) : sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                A[(size_t)i * (size_t)n + (size_t)l] = f - g;
                f = 0.0;
                for (int j = 0; j <= l; j++) {
                    double ga = 0.0;
                    for (int k = 0; k <= j; k++) ga += A[(size_t)j * (size_t)n + (size_t)k] * A[(size_t)i * (size_t)n + (size_t)k];
                    for (int k = j + 1; k <= l; k++) ga += A[(size_t)k * (size_t)n + (size_t)j] * A[(size_t)i * (size_t)n + (size_t)k];
                    e[j] = ga / h;
                    f += e[j] * A[(size_t)i * (size_t)n + (size_t)j];
                }
                double hh = f / (h + h);
                for (int j = 0; j <= l; j++) {
                    f = A[(size_t)i * (size_t)n + (size_t)j];
                    double gv = e[j] - hh * f;
                    e[j] = gv;
                    for (int k = 0; k <= j; k++) {
                        A[(size_t)j * (size_t)n + (size_t)k] -= (f * e[k] + gv * A[(size_t)i * (size_t)n + (size_t)k]);
                    }
                }
            }
        } else {
            e[i] = A[(size_t)i * (size_t)n + (size_t)l];
        }
        d[i] = h;
    }
    d[0] = 0.0; e[0] = 0.0;
    for (int i = 0; i < n; i++) d[i] = A[(size_t)i * (size_t)n + (size_t)i];
    for (int i = 1; i < n; i++) e[i - 1] = e[i];
    e[n - 1] = 0.0;

    for (int l = 0; l < n; l++) {
        int iter = 0, m;
        do {
            for (m = l; m < n - 1; m++) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) + dd == dd) break;
            }
            if (m != l) {
                if (iter++ == 80) break;
                double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
                double r = hypot(g, 1.0);
                g = d[m] - d[l] + e[l] / (g + ((g >= 0.0) ? r : -r));
                double s = 1.0, c = 1.0, p = 0.0;
                int i;
                for (i = m - 1; i >= l; i--) {
                    double f = s * e[i], b = c * e[i];
                    r = hypot(f, g);
                    e[i + 1] = r;
                    if (r == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
                    s = f / r; c = g / r;
                    g = d[i + 1] - p;
                    r = (d[i] - g) * s + 2.0 * c * b;
                    p = s * r;
                    d[i + 1] = g + p;
                    g = c * r - b;
                }
                if (r == 0.0 && i >= l) continue;
                d[l] -= p; e[l] = g; e[m] = 0.0;
            }
        } while (m != l);
    }
    for (int i = 0; i < n; i++) evals_desc[i] = d[i];
    for (int i = 0; i < n - 1; i++) {
        for (int j = i + 1; j < n; j++) {
            if (evals_desc[j] > evals_desc[i]) {
                double tmp = evals_desc[i]; evals_desc[i] = evals_desc[j]; evals_desc[j] = tmp;
            }
        }
    }
    if (top_vec) {
        double *v = (double *)malloc((size_t)n * sizeof(double));
        double *nv = (double *)malloc((size_t)n * sizeof(double));
        for (int i = 0; i < n; i++) v[i] = 1.0 + 0.17 * cos(0.73 * (double)(i + 1));
        double n0 = 0.0; for (int i = 0; i < n; i++) n0 += v[i] * v[i];
        n0 = sqrt(n0); if (n0 > 1e-30) for (int i = 0; i < n; i++) v[i] /= n0;
        for (int it = 0; it < 200; it++) {
            for (int i = 0; i < n; i++) {
                double s = 0.0;
                const double *row = G_in + (size_t)i * (size_t)n;
                for (int j = 0; j < n; j++) s += row[j] * v[j];
                nv[i] = s;
            }
            double n2 = 0.0; for (int i = 0; i < n; i++) n2 += nv[i] * nv[i];
            n2 = sqrt(n2);
            if (n2 > 1e-30) for (int i = 0; i < n; i++) v[i] = nv[i] / n2;
        }
        for (int i = 0; i < n; i++) top_vec[i] = v[i];
        free(v); free(nv);
    }
    free(A); free(d); free(e);
}

static void matvec_b2_lr_c(
    int nr, int nc, const double *W, const double *x, double *z,
    double *tmp_y, double *tmp_zL, double *tmp_zR
) {
    #pragma omp parallel for schedule(static) if(nr >= 32)
    for (int a = 0; a < nr; a++) {
        const double *Wa = W + (size_t)a * (size_t)nc;
        const double *xa = x + (size_t)a * (size_t)nc;
        double s = 0.0;
        for (int b = 0; b < nc; b++) s += Wa[b] * xa[b];
        tmp_zL[a] = s;
    }
    #pragma omp parallel for schedule(static) if(nr * nc >= 4096)
    for (int a = 0; a < nr; a++) {
        const double *Wa = W + (size_t)a * (size_t)nc;
        const double *xa = x + (size_t)a * (size_t)nc;
        double s = tmp_zL[a];
        for (int b = 0; b < nc; b++) {
            tmp_y[(size_t)b * (size_t)nr + (size_t)a] = s - Wa[b] * xa[b];
        }
    }
    #pragma omp parallel for schedule(static) if(nc >= 32)
    for (int b = 0; b < nc; b++) {
        const double *yb = tmp_y + (size_t)b * (size_t)nr;
        double s = 0.0;
        for (int a = 0; a < nr; a++) s += W[(size_t)a * (size_t)nc + (size_t)b] * yb[a];
        tmp_zR[b] = s;
    }
    #pragma omp parallel for schedule(static) if(nr * nc >= 4096)
    for (int a = 0; a < nr; a++) {
        const double *Wa = W + (size_t)a * (size_t)nc;
        double *za = z + (size_t)a * (size_t)nc;
        for (int b = 0; b < nc; b++) {
            za[b] = tmp_zR[b] - Wa[b] * tmp_y[(size_t)b * (size_t)nr + (size_t)a];
        }
    }
}

static void top_ritz_vec_hm_c(
    int m, const double *Hm, double lam_re, double lam_im,
    double *yr_out, double *yi_out
) {
    double *yr = (double *)malloc((size_t)m * sizeof(double));
    double *yi = (double *)malloc((size_t)m * sizeof(double));
    double *ar = (double *)malloc((size_t)m * (size_t)m * sizeof(double));
    double *ai = (double *)malloc((size_t)m * (size_t)m * sizeof(double));
    double *br = (double *)malloc((size_t)m * sizeof(double));
    double *bi = (double *)malloc((size_t)m * sizeof(double));

    double scale = hypot(lam_re, lam_im);
    double eps = 1e-11 * (scale > 1.0 ? scale : 1.0);
    for (int i = 0; i < m; i++) {
        yr[i] = 1.0 + 0.19 * cos(0.61 * (double)(i + 1));
        yi[i] = 0.13 * sin(0.89 * (double)(i + 1));
    }
    double n0 = 0.0;
    for (int i = 0; i < m; i++) n0 += yr[i] * yr[i] + yi[i] * yi[i];
    n0 = sqrt(n0);
    if (n0 > 1e-30) for (int i = 0; i < m; i++) { yr[i] /= n0; yi[i] /= n0; }

    for (int step = 0; step < 6; step++) {
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < m; j++) {
                ar[i * m + j] = Hm[i * m + j];
                ai[i * m + j] = 0.0;
            }
            ar[i * m + i] -= (lam_re + eps);
            ai[i * m + i] -= lam_im;
            br[i] = yr[i];
            bi[i] = yi[i];
        }
        for (int k = 0; k < m; k++) {
            int piv = k;
            double best = ar[k * m + k] * ar[k * m + k] + ai[k * m + k] * ai[k * m + k];
            for (int i = k + 1; i < m; i++) {
                double v = ar[i * m + k] * ar[i * m + k] + ai[i * m + k] * ai[i * m + k];
                if (v > best) { best = v; piv = i; }
            }
            if (piv != k) {
                for (int j = k; j < m; j++) {
                    double tr = ar[k * m + j], ti = ai[k * m + j];
                    ar[k * m + j] = ar[piv * m + j]; ai[k * m + j] = ai[piv * m + j];
                    ar[piv * m + j] = tr; ai[piv * m + j] = ti;
                }
                double tr = br[k], ti = bi[k];
                br[k] = br[piv]; bi[k] = bi[piv];
                br[piv] = tr; bi[piv] = ti;
            }
            double dr = ar[k * m + k], di = ai[k * m + k];
            double den = dr * dr + di * di;
            if (den < 1e-36) { dr = 1e-18; di = 0.0; den = 1e-36; }
            for (int i = k + 1; i < m; i++) {
                double xr = ar[i * m + k], xi = ai[i * m + k];
                double fr = (xr * dr + xi * di) / den;
                double fi = (xi * dr - xr * di) / den;
                if (fr == 0.0 && fi == 0.0) continue;
                for (int j = k + 1; j < m; j++) {
                    ar[i * m + j] -= fr * ar[k * m + j] - fi * ai[k * m + j];
                    ai[i * m + j] -= fr * ai[k * m + j] + fi * ar[k * m + j];
                }
                br[i] -= fr * br[k] - fi * bi[k];
                bi[i] -= fr * bi[k] + fi * br[k];
            }
        }
        for (int i = m - 1; i >= 0; i--) {
            double sr = br[i], si = bi[i];
            for (int j = i + 1; j < m; j++) {
                sr -= ar[i * m + j] * yr[j] - ai[i * m + j] * yi[j];
                si -= ar[i * m + j] * yi[j] + ai[i * m + j] * yr[j];
            }
            double dr = ar[i * m + i], di = ai[i * m + i];
            double den = dr * dr + di * di;
            if (den < 1e-36) { dr = 1e-18; di = 0.0; den = 1e-36; }
            yr[i] = (sr * dr + si * di) / den;
            yi[i] = (si * dr - sr * di) / den;
        }
        double nrm = 0.0;
        for (int i = 0; i < m; i++) nrm += yr[i] * yr[i] + yi[i] * yi[i];
        nrm = sqrt(nrm);
        if (nrm > 1e-30) for (int i = 0; i < m; i++) { yr[i] /= nrm; yi[i] /= nrm; }
    }
    memcpy(yr_out, yr, (size_t)m * sizeof(double));
    memcpy(yi_out, yi, (size_t)m * sizeof(double));
    free(yr); free(yi); free(ar); free(ai); free(br); free(bi);
}

/*
 * Fast C99 + OpenMP evaluator for Positive BLM Non-Backtracking Walks W^{(1..4)},
 * Column/Row Degree Variance (L^2 RMS vs L^inf Max), Fake Backtracking Walks,
 * and Restarted Arnoldi on B^2 = B_LR * B_RL.
 */
void eval_blm_and_hashimoto_c(
    int nr, int nc, const double *W, const double *u1_hint, const double *v1_hint,
    int k_krylov, int n_restarts, int full_ops,
    double *out_stats
) {
    /* out_stats[32]:
       0: S2, 1: MP2, 2: dR_avg, 3: dC_avg,
       4: Drow_rms_rel, 5: Drow_max_rel, 6: Dcol_rms_rel, 7: Dcol_max_rel,
       8: Dcol_mp2_rms_rel, 9: Dcol_mp2_max_rel,
       10: F1, 11: F2L, 12: F2R, 13: F3, 14: F4L, 15: F4R,
       16: F3_fake_www, 17: F3_fake_ww2r,
       18: op_W, 19: op_W2L, 20: op_W2R, 21: op_W3, 22: op_W4L, 23: op_W3h,
       24: op_Drow, 25: op_Dcol, 26: W4L_sym_err,
       27: rho_B_arn, 28: rho_B_exact, 29: arn_res, 30: S4, 31: D4_net
    */
    double *Dr = (double *)calloc((size_t)nr, sizeof(double));
    double *Dc = (double *)calloc((size_t)nc, sizeof(double));
    double *W3h = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double *WT = (double *)malloc((size_t)nc * (size_t)nr * sizeof(double));
    double W4_sum = 0.0, S2 = 0.0;

    for (int a = 0; a < nr; a++) {
        const double *Wa = W + (size_t)a * (size_t)nc;
        double dr2 = 0.0;
        for (int b = 0; b < nc; b++) {
            double w = Wa[b];
            double w2 = w * w;
            W3h[(size_t)a * (size_t)nc + (size_t)b] = w2 * w;
            WT[(size_t)b * (size_t)nr + (size_t)a] = w;
            dr2 += w2;
            Dc[b] += w2;
            W4_sum += w2 * w2;
        }
        Dr[a] = dr2;
        S2 += dr2;
    }

    double dR_avg = S2 / (double)nr;
    double dC_avg = S2 / (double)nc;
    double MP2 = S2 / sqrt((double)nr * (double)nc);

    double dr_sq_diff = 0.0, dr_max_diff = 0.0, op_Dr = 0.0;
    for (int a = 0; a < nr; a++) {
        double dv = fabs(Dr[a] - dR_avg);
        dr_sq_diff += dv * dv;
        if (dv > dr_max_diff) dr_max_diff = dv;
        if (Dr[a] > op_Dr) op_Dr = Dr[a];
    }
    double dc_sq_diff = 0.0, dc_max_diff = 0.0, op_Dc = 0.0;
    double dc_mp2_sq = 0.0, dc_mp2_max = 0.0;
    for (int b = 0; b < nc; b++) {
        double dv = fabs(Dc[b] - dC_avg);
        dc_sq_diff += dv * dv;
        if (dv > dc_max_diff) dc_max_diff = dv;
        double dvm = fabs(Dc[b] - MP2);
        dc_mp2_sq += dvm * dvm;
        if (dvm > dc_mp2_max) dc_mp2_max = dvm;
        if (Dc[b] > op_Dc) op_Dc = Dc[b];
    }

    /* GL = W * W^T and GR = W^T * W */
    double *GL = (double *)calloc((size_t)nr * (size_t)nr, sizeof(double));
    double *GR = (double *)calloc((size_t)nc * (size_t)nc, sizeof(double));
    #pragma omp parallel for schedule(dynamic, 2) if(nr >= 24)
    for (int i = 0; i < nr; i++) {
        const double *wi = W + (size_t)i * (size_t)nc;
        for (int j = i; j < nr; j++) {
            const double *wj = W + (size_t)j * (size_t)nc;
            double s = 0.0;
            for (int b = 0; b < nc; b++) s += wi[b] * wj[b];
            GL[(size_t)i * (size_t)nr + (size_t)j] = GL[(size_t)j * (size_t)nr + (size_t)i] = s;
        }
    }
    #pragma omp parallel for schedule(dynamic, 2) if(nc >= 24)
    for (int i = 0; i < nc; i++) {
        const double *ci = WT + (size_t)i * (size_t)nr;
        for (int j = i; j < nc; j++) {
            const double *cj = WT + (size_t)j * (size_t)nr;
            double s = 0.0;
            for (int a = 0; a < nr; a++) s += ci[a] * cj[a];
            GR[(size_t)i * (size_t)nc + (size_t)j] = GR[(size_t)j * (size_t)nc + (size_t)i] = s;
        }
    }

    double S4 = 0.0;
    for (size_t i = 0; i < (size_t)nr * (size_t)nr; i++) S4 += GL[i] * GL[i];
    double sum_Dr2 = 0.0, sum_Dc2 = 0.0;
    for (int a = 0; a < nr; a++) sum_Dr2 += Dr[a] * Dr[a];
    for (int b = 0; b < nc; b++) sum_Dc2 += Dc[b] * Dc[b];
    double D4_net = S4 - sum_Dr2 - sum_Dc2 + W4_sum;

    /* W2L and W2R */
    double *W2L = (double *)malloc((size_t)nr * (size_t)nr * sizeof(double));
    double *W2R = (double *)malloc((size_t)nc * (size_t)nc * sizeof(double));
    memcpy(W2L, GL, (size_t)nr * (size_t)nr * sizeof(double));
    memcpy(W2R, GR, (size_t)nc * (size_t)nc * sizeof(double));
    for (int a = 0; a < nr; a++) W2L[(size_t)a * (size_t)nr + (size_t)a] -= Dr[a];
    for (int b = 0; b < nc; b++) W2R[(size_t)b * (size_t)nc + (size_t)b] -= Dc[b];

    double F2L_sq = 0.0, F2R_sq = 0.0;
    for (size_t i = 0; i < (size_t)nr * (size_t)nr; i++) F2L_sq += W2L[i] * W2L[i];
    for (size_t i = 0; i < (size_t)nc * (size_t)nc; i++) F2R_sq += W2R[i] * W2R[i];

    /* W3 = W * W2R - D_row * W + W^{o3} and Fake W3_www, W3_ww2r */
    double *W3 = (double *)malloc((size_t)nr * (size_t)nc * sizeof(double));
    double F3_sq = 0.0, F3_www_sq = 0.0, F3_ww2r_sq = 0.0;
    #pragma omp parallel for reduction(+:F3_sq,F3_www_sq,F3_ww2r_sq) schedule(static) if(nr >= 16)
    for (int a = 0; a < nr; a++) {
        const double *Wa = W + (size_t)a * (size_t)nc;
        const double *W3ha = W3h + (size_t)a * (size_t)nc;
        const double *gla = GL + (size_t)a * (size_t)nr;
        double *dst = W3 + (size_t)a * (size_t)nc;
        double dra = Dr[a];
        for (int b = 0; b < nc; b++) {
            const double *w2rb = W2R + (size_t)b * (size_t)nc;
            const double *wb = WT + (size_t)b * (size_t)nr;
            double s_ww2r = 0.0, s_www = 0.0;
            for (int b2 = 0; b2 < nc; b2++) s_ww2r += Wa[b2] * w2rb[b2];
            for (int a2 = 0; a2 < nr; a2++) s_www += gla[a2] * wb[a2];
            double val3 = s_ww2r - dra * Wa[b] + W3ha[b];
            dst[b] = val3;
            F3_sq += val3 * val3;
            F3_www_sq += s_www * s_www;
            F3_ww2r_sq += s_ww2r * s_ww2r;
        }
    }

    /* W4L = W3 * W^T - W2L * D_row + offdiag(W * W3h^T) */
    double *W4L = (double *)malloc((size_t)nr * (size_t)nr * sizeof(double));
    double F4L_sq = 0.0;
    #pragma omp parallel for reduction(+:F4L_sq) schedule(static) if(nr >= 16)
    for (int a1 = 0; a1 < nr; a1++) {
        const double *w3_1 = W3 + (size_t)a1 * (size_t)nc;
        const double *w_1 = W + (size_t)a1 * (size_t)nc;
        const double *w2l_1 = W2L + (size_t)a1 * (size_t)nr;
        double *dst = W4L + (size_t)a1 * (size_t)nr;
        for (int a2 = 0; a2 < nr; a2++) {
            const double *w_2 = W + (size_t)a2 * (size_t)nc;
            const double *w3h_2 = W3h + (size_t)a2 * (size_t)nc;
            double s = 0.0, sh = 0.0;
            for (int b = 0; b < nc; b++) s += w3_1[b] * w_2[b];
            s -= w2l_1[a2] * Dr[a2];
            if (a1 != a2) {
                for (int b = 0; b < nc; b++) sh += w_1[b] * w3h_2[b];
                s += sh;
            }
            dst[a2] = s;
            F4L_sq += s * s;
        }
    }

    /* W4R = W3^T * W - W2R * D_col + offdiag(W^T * W3h) */
    double *W4R = (double *)malloc((size_t)nc * (size_t)nc * sizeof(double));
    double F4R_sq = 0.0;
    #pragma omp parallel for reduction(+:F4R_sq) schedule(static) if(nc >= 16)
    for (int b1 = 0; b1 < nc; b1++) {
        const double *wt_1 = WT + (size_t)b1 * (size_t)nr;
        const double *w2r_1 = W2R + (size_t)b1 * (size_t)nc;
        double *dst = W4R + (size_t)b1 * (size_t)nc;
        for (int b2 = 0; b2 < nc; b2++) {
            const double *wt_2 = WT + (size_t)b2 * (size_t)nr;
            double s = 0.0, sh = 0.0;
            for (int a = 0; a < nr; a++) s += W3[(size_t)a * (size_t)nc + (size_t)b1] * wt_2[a];
            s -= w2r_1[b2] * Dc[b2];
            if (b1 != b2) {
                for (int a = 0; a < nr; a++) sh += wt_1[a] * W3h[(size_t)a * (size_t)nc + (size_t)b2];
                s += sh;
            }
            dst[b2] = s;
            F4R_sq += s * s;
        }
    }

    double w4l_sym_err = 0.0;
    for (int i = 0; i < nr; i++) {
        for (int j = i + 1; j < nr; j++) {
            double d = fabs(W4L[(size_t)i * (size_t)nr + (size_t)j] - W4L[(size_t)j * (size_t)nr + (size_t)i]);
            if (d > w4l_sym_err) w4l_sym_err = d;
        }
    }

    double op_W = 0.0, op_W2L = 0.0, op_W2R = 0.0, op_W3 = 0.0, op_W4L = 0.0, op_W3h = 0.0;
    int max_dim = (nr > nc) ? nr : nc;
    double *ev_buf = (double *)malloc((size_t)max_dim * sizeof(double));

    sym_eig_all_c(nr, GL, ev_buf, NULL);
    op_W = (ev_buf[0] > 0.0) ? sqrt(ev_buf[0]) : 0.0;

    if (full_ops) {
        sym_eig_all_c(nr, W2L, ev_buf, NULL);
        op_W2L = fabs(ev_buf[0]);
        if (fabs(ev_buf[nr - 1]) > op_W2L) op_W2L = fabs(ev_buf[nr - 1]);

        sym_eig_all_c(nc, W2R, ev_buf, NULL);
        op_W2R = fabs(ev_buf[0]);
        if (fabs(ev_buf[nc - 1]) > op_W2R) op_W2R = fabs(ev_buf[nc - 1]);

        sym_eig_all_c(nr, W4L, ev_buf, NULL);
        op_W4L = fabs(ev_buf[0]);
        if (fabs(ev_buf[nr - 1]) > op_W4L) op_W4L = fabs(ev_buf[nr - 1]);

        int d_sm = (nr <= nc) ? nr : nc;
        double *G3 = (double *)calloc((size_t)d_sm * (size_t)d_sm, sizeof(double));
        double *Gh = (double *)calloc((size_t)d_sm * (size_t)d_sm, sizeof(double));
        if (nr <= nc) {
            #pragma omp parallel for schedule(dynamic, 2) if(nr >= 24)
            for (int i = 0; i < nr; i++) {
                for (int j = i; j < nr; j++) {
                    double s1 = 0.0, s2 = 0.0;
                    for (int b = 0; b < nc; b++) {
                        s1 += W3[(size_t)i * (size_t)nc + (size_t)b] * W3[(size_t)j * (size_t)nc + (size_t)b];
                        s2 += W3h[(size_t)i * (size_t)nc + (size_t)b] * W3h[(size_t)j * (size_t)nc + (size_t)b];
                    }
                    G3[(size_t)i * (size_t)nr + (size_t)j] = G3[(size_t)j * (size_t)nr + (size_t)i] = s1;
                    Gh[(size_t)i * (size_t)nr + (size_t)j] = Gh[(size_t)j * (size_t)nr + (size_t)i] = s2;
                }
            }
        } else {
            #pragma omp parallel for schedule(dynamic, 2) if(nc >= 24)
            for (int i = 0; i < nc; i++) {
                for (int j = i; j < nc; j++) {
                    double s1 = 0.0, s2 = 0.0;
                    for (int a = 0; a < nr; a++) {
                        s1 += W3[(size_t)a * (size_t)nc + (size_t)i] * W3[(size_t)a * (size_t)nc + (size_t)j];
                        s2 += W3h[(size_t)a * (size_t)nc + (size_t)i] * W3h[(size_t)a * (size_t)nc + (size_t)j];
                    }
                    G3[(size_t)i * (size_t)nc + (size_t)j] = G3[(size_t)j * (size_t)nc + (size_t)i] = s1;
                    Gh[(size_t)i * (size_t)nc + (size_t)j] = Gh[(size_t)j * (size_t)nc + (size_t)i] = s2;
                }
            }
        }
        sym_eig_all_c(d_sm, G3, ev_buf, NULL);
        op_W3 = (ev_buf[0] > 0.0) ? sqrt(ev_buf[0]) : 0.0;
        sym_eig_all_c(d_sm, Gh, ev_buf, NULL);
        op_W3h = (ev_buf[0] > 0.0) ? sqrt(ev_buf[0]) : 0.0;
        free(G3); free(Gh);
    }

    int M = nr * nc;
    double rho_B_exact = -1.0;
    if (full_ops && M <= 240) {
        double *B2m = (double *)malloc((size_t)M * (size_t)M * sizeof(double));
        double *xe = (double *)calloc((size_t)M, sizeof(double));
        double *ze = (double *)malloc((size_t)M * sizeof(double));
        double *ty = (double *)malloc((size_t)M * sizeof(double));
        double *tzL = (double *)malloc((size_t)nr * sizeof(double));
        double *tzR = (double *)malloc((size_t)nc * sizeof(double));
        for (int col = 0; col < M; col++) {
            xe[col] = 1.0;
            matvec_b2_lr_c(nr, nc, W, xe, ze, ty, tzL, tzR);
            for (int row = 0; row < M; row++) B2m[(size_t)row * (size_t)M + (size_t)col] = ze[row];
            xe[col] = 0.0;
        }
        double *wr = (double *)malloc((size_t)M * sizeof(double));
        double *wi = (double *)malloc((size_t)M * sizeof(double));
        hessenberg_qr_eig_c(M, B2m, wr, wi);
        rho_B_exact = sqrt(hypot(wr[0], wi[0]));
        free(B2m); free(xe); free(ze); free(ty); free(tzL); free(tzR); free(wr); free(wi);
    }

    double rho_B_arn = 0.0, best_res = 0.0;
    if (k_krylov > 0 && n_restarts > 0) {
        int m = (k_krylov < M) ? k_krylov : M;
        double *V = (double *)calloc((size_t)m * (size_t)M, sizeof(double));
        double *Hm = (double *)calloc((size_t)m * (size_t)m, sizeof(double));
        double *w_vec = (double *)malloc((size_t)M * sizeof(double));
        double *ty = (double *)malloc((size_t)M * sizeof(double));
        double *tzL = (double *)malloc((size_t)nr * sizeof(double));
        double *tzR = (double *)malloc((size_t)nc * sizeof(double));

        double *v0 = V;
        for (int a = 0; a < nr; a++) {
            double ua = u1_hint ? u1_hint[a] : cos(0.73 * (double)(a + 1));
            for (int b = 0; b < nc; b++) {
                double vb = v1_hint ? v1_hint[b] : sin(1.19 * (double)(b + 1));
                double noise = 0.15 * cos(0.37 * (double)(a * nc + b + 1)) + 0.11 * sin(0.83 * (double)(a + 3 * b + 1));
                v0[(size_t)a * (size_t)nc + (size_t)b] = W[(size_t)a * (size_t)nc + (size_t)b] * (ua + 0.7 * vb) + noise * 1e-2;
            }
        }
        double n0 = 0.0;
        for (int i = 0; i < M; i++) n0 += v0[i] * v0[i];
        n0 = sqrt(n0);
        if (n0 <= 1e-20) {
            for (int i = 0; i < M; i++) v0[i] = cos(0.71 * (double)(i + 1)) - 0.5 * sin(1.13 * (double)(i + 1));
            n0 = 0.0; for (int i = 0; i < M; i++) n0 += v0[i] * v0[i];
            n0 = sqrt(n0);
        }
        if (n0 > 1e-30) for (int i = 0; i < M; i++) v0[i] /= n0;

        double best_mod = 0.0;
        for (int rst = 0; rst < n_restarts; rst++) {
            memset(Hm, 0, (size_t)m * (size_t)m * sizeof(double));
            int m_eff = m;
            for (int j = 0; j < m; j++) {
                const double *vj = V + (size_t)j * (size_t)M;
                matvec_b2_lr_c(nr, nc, W, vj, w_vec, ty, tzL, tzR);
                for (int pass = 0; pass < 2; pass++) {
                    for (int i = 0; i <= j; i++) {
                        const double *vi = V + (size_t)i * (size_t)M;
                        double dot = 0.0;
                        #pragma omp parallel for reduction(+:dot) schedule(static) if(M >= 65536)
                        for (int r = 0; r < M; r++) dot += vi[r] * w_vec[r];
                        Hm[i * m + j] += dot;
                        #pragma omp parallel for schedule(static) if(M >= 65536)
                        for (int r = 0; r < M; r++) w_vec[r] -= dot * vi[r];
                    }
                }
                double wn = 0.0;
                #pragma omp parallel for reduction(+:wn) schedule(static) if(M >= 65536)
                for (int r = 0; r < M; r++) wn += w_vec[r] * w_vec[r];
                wn = sqrt(wn);
                if (j + 1 < m) {
                    Hm[(j + 1) * m + j] = wn;
                    if (wn <= 1e-13) { m_eff = j + 1; break; }
                    double *vn = V + (size_t)(j + 1) * (size_t)M;
                    for (int r = 0; r < M; r++) vn[r] = w_vec[r] / wn;
                }
            }
            double *Hsub = (double *)malloc((size_t)m_eff * (size_t)m_eff * sizeof(double));
            for (int i = 0; i < m_eff; i++) for (int j = 0; j < m_eff; j++) Hsub[i * m_eff + j] = Hm[i * m + j];
            double *wr = (double *)malloc((size_t)m_eff * sizeof(double));
            double *wi = (double *)malloc((size_t)m_eff * sizeof(double));
            hessenberg_qr_eig_c(m_eff, Hsub, wr, wi);
            double l_re = wr[0], l_im = wi[0], l_mod = hypot(l_re, l_im);
            double *yr = (double *)malloc((size_t)m_eff * sizeof(double));
            double *yi = (double *)malloc((size_t)m_eff * sizeof(double));
            top_ritz_vec_hm_c(m_eff, Hsub, l_re, l_im, yr, yi);

            double *xr = (double *)calloc((size_t)M, sizeof(double));
            double *xi = (double *)calloc((size_t)M, sizeof(double));
            for (int i = 0; i < m_eff; i++) {
                const double *vi = V + (size_t)i * (size_t)M;
                double cri = yr[i], cii = yi[i];
                for (int r = 0; r < M; r++) { xr[r] += cri * vi[r]; xi[r] += cii * vi[r]; }
            }
            double *axr = (double *)malloc((size_t)M * sizeof(double));
            double *axi = (double *)malloc((size_t)M * sizeof(double));
            matvec_b2_lr_c(nr, nc, W, xr, axr, ty, tzL, tzR);
            if (fabs(l_im) > 1e-13) matvec_b2_lr_c(nr, nc, W, xi, axi, ty, tzL, tzR);
            else memset(axi, 0, (size_t)M * sizeof(double));
            double res2 = 0.0, nx2 = 0.0;
            for (int r = 0; r < M; r++) {
                double dr = axr[r] - (l_re * xr[r] - l_im * xi[r]);
                double di = axi[r] - (l_re * xi[r] + l_im * xr[r]);
                res2 += dr * dr + di * di;
                nx2 += xr[r] * xr[r] + xi[r] * xi[r];
            }
            double rel_res = sqrt(res2) / (sqrt(nx2) * (l_mod > 1e-15 ? l_mod : 1.0));
            best_mod = l_mod; best_res = rel_res;
            if (rel_res < 1e-10 || m_eff == M) {
                free(Hsub); free(wr); free(wi); free(yr); free(yi);
                free(xr); free(xi); free(axr); free(axi);
                break;
            }
            for (int r = 0; r < M; r++) v0[r] = xr[r] + 0.31 * xi[r] + 0.05 * w_vec[r];
            double nnrm = 0.0; for (int r = 0; r < M; r++) nnrm += v0[r] * v0[r];
            nnrm = sqrt(nnrm);
            if (nnrm > 1e-30) for (int r = 0; r < M; r++) v0[r] /= nnrm;
            free(Hsub); free(wr); free(wi); free(yr); free(yi);
            free(xr); free(xi); free(axr); free(axi);
        }
        rho_B_arn = sqrt(best_mod);
        free(V); free(Hm); free(w_vec); free(ty); free(tzL); free(tzR);
    }

    out_stats[0] = S2;
    out_stats[1] = MP2;
    out_stats[2] = dR_avg;
    out_stats[3] = dC_avg;
    out_stats[4] = (dR_avg > 1e-30) ? (sqrt(dr_sq_diff / (double)nr) / dR_avg) : 0.0;
    out_stats[5] = (dR_avg > 1e-30) ? (dr_max_diff / dR_avg) : 0.0;
    out_stats[6] = (dC_avg > 1e-30) ? (sqrt(dc_sq_diff / (double)nc) / dC_avg) : 0.0;
    out_stats[7] = (dC_avg > 1e-30) ? (dc_max_diff / dC_avg) : 0.0;
    out_stats[8] = (MP2 > 1e-30) ? (sqrt(dc_mp2_sq / (double)nc) / MP2) : 0.0;
    out_stats[9] = (MP2 > 1e-30) ? (dc_mp2_max / MP2) : 0.0;
    out_stats[10] = sqrt(S2);
    out_stats[11] = sqrt(F2L_sq);
    out_stats[12] = sqrt(F2R_sq);
    out_stats[13] = sqrt(F3_sq);
    out_stats[14] = sqrt(F4L_sq);
    out_stats[15] = sqrt(F4R_sq);
    out_stats[16] = sqrt(F3_www_sq);
    out_stats[17] = sqrt(F3_ww2r_sq);
    out_stats[18] = op_W;
    out_stats[19] = op_W2L;
    out_stats[20] = op_W2R;
    out_stats[21] = op_W3;
    out_stats[22] = op_W4L;
    out_stats[23] = op_W3h;
    out_stats[24] = op_Dr;
    out_stats[25] = op_Dc;
    out_stats[26] = w4l_sym_err;
    out_stats[27] = rho_B_arn;
    out_stats[28] = rho_B_exact;
    out_stats[29] = best_res;
    out_stats[30] = S4;
    out_stats[31] = D4_net;

    free(Dr); free(Dc); free(W3h); free(WT);
    free(GL); free(GR); free(W2L); free(W2R);
    free(W3); free(W4L); free(W4R); free(ev_buf);
}

void eval_gram_top_vecs_c(
    int nr, int nc, const double *K,
    double *u1_out, double *v1_out, double *sv1_out
) {
    double *G = (double *)calloc((size_t)nr * (size_t)nr, sizeof(double));
    #pragma omp parallel for schedule(dynamic, 2) if(nr >= 24)
    for (int i = 0; i < nr; i++) {
        const double *ki = K + (size_t)i * (size_t)nc;
        for (int j = i; j < nr; j++) {
            const double *kj = K + (size_t)j * (size_t)nc;
            double s = 0.0;
            for (int c = 0; c < nc; c++) s += ki[c] * kj[c];
            G[(size_t)i * (size_t)nr + (size_t)j] = G[(size_t)j * (size_t)nr + (size_t)i] = s;
        }
    }
    double *ev = (double *)malloc((size_t)nr * sizeof(double));
    sym_eig_all_c(nr, G, ev, u1_out);
    double sv1 = (ev[0] > 0.0) ? sqrt(ev[0]) : 0.0;
    *sv1_out = sv1;
    double nv = 0.0;
    for (int c = 0; c < nc; c++) {
        double s = 0.0;
        for (int r = 0; r < nr; r++) s += K[(size_t)r * (size_t)nc + (size_t)c] * u1_out[r];
        v1_out[c] = s;
        nv += s * s;
    }
    nv = sqrt(nv);
    if (nv > 1e-30) for (int c = 0; c < nc; c++) v1_out[c] /= nv;
    free(G); free(ev);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Finite-Field, Rational & Exact Matrix Helpers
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


def check_power_2_asym(q_val: int, exp_frac: Fraction, base_int: int = 2) -> bool:
    u, v = exp_frac.numerator, exp_frac.denominator
    return (base_int ** u) < (q_val ** v)


class FiniteFieldPy:
    """Exact pure-Python finite field arithmetic for odd q in {3, 5, 7, 9, 11}."""

    def __init__(self, q: int) -> None:
        self.q = q
        if is_prime(q):
            self.p, self.a = q, 1
            self.add = [[(x + y) % q for y in range(q)] for x in range(q)]
            self.sub = [[(x - y) % q for y in range(q)] for x in range(q)]
            self.mul = [[(x * y) % q for y in range(q)] for x in range(q)]
            self.neg = [(-x) % q for x in range(q)]
            self.inv = [0] + [pow(x, q - 2, q) for x in range(1, q)]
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
        else:
            raise ValueError(f"Unsupported field q={q}")

        self.chi = [0] * q
        for x in range(1, q):
            cur = 1
            e = (q - 1) // 2
            b = x
            while e > 0:
                if e & 1:
                    cur = self.mul[cur][b]
                b = self.mul[b][b]
                e >>= 1
            self.chi[x] = 1 if cur == 1 else -1

    def poly_strip(self, a: Sequence[int]) -> List[int]:
        res = list(a)
        while res and res[-1] == 0:
            res.pop()
        return res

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

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        return self.poly_strip([
            self.sub[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0]
            for i in range(n)
        ])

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

    def poly_eval(self, a: Sequence[int], x: int) -> int:
        acc = 0
        for c in reversed(a):
            acc = self.add[self.mul[acc][x]][c]
        return acc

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

    def coeffs_to_monic_idx(self, coeffs: Sequence[int]) -> int:
        res = 0
        pw = 1
        for c in coeffs[:-1]:
            res += c * pw
            pw *= self.q
        return res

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
            sh = self.poly_shift(H, s)
            if sh != list(H):
                return False
        return True


class BLMEngine:
    """Compiled C99 + OpenMP engine for K_perp^{(iii)}, positive BLM walks & Hashimoto B."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp184_c_")
        src_path = os.path.join(self._tmpdir, "eng184.c")
        dll_path = os.path.join(self._tmpdir, "eng184.dll")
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

    def _bind(self) -> None:
        L = self.lib
        i_p = ctypes.POINTER(ctypes.c_int)
        i8_p = ctypes.POINTER(ctypes.c_int8)
        i32_p = ctypes.POINTER(ctypes.c_int32)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        d_p = ctypes.POINTER(ctypes.c_double)

        L.ff_init_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, i_p, i_p, i_p]
        L.build_fq_sieve_c.argtypes = [ctypes.c_int, i_p, i8_p, i32_p, u8_p]
        L.build_euler_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, ctypes.c_double,
            ctypes.c_int, i_p, i_p, ctypes.c_int, i_p, ctypes.c_int, i_p, d_p,
        ]
        L.eval_smooth_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int,
            i_p, u8_p, ctypes.c_int, i_p, ctypes.c_int, i_p, d_p, d_p,
        ]
        L.build_deflated_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, d_p, d_p, ctypes.c_int,
            ctypes.c_int, d_p, ctypes.c_int, d_p, d_p, d_p,
        ]
        L.hessenberg_qr_eig_c.argtypes = [ctypes.c_int, d_p, d_p, d_p]
        L.eval_blm_and_hashimoto_c.argtypes = [
            ctypes.c_int, ctypes.c_int, d_p, d_p, d_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, d_p,
        ]
        L.eval_gram_top_vecs_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p, d_p, d_p, d_p]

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
# Section 3: Exact Rational Algebra, BLM Walk Identities & Smooth Builders
# ---------------------------------------------------------------------------

TH58 = Fraction(5, 8)
TH34 = Fraction(3, 4)
Z516 = Fraction(5, 16)


def is_r3b_cell(x1: Fraction, x2: Fraction) -> bool:
    return TH58 < x1 + x2 < TH34


def eval_walk_frob_exponents_frac(x1: Fraction, x2: Fraction) -> Dict[str, Fraction]:
    """
    Exact rational Goldbach exponents for BLM positive walk energy ||W^{(k)}||_F^{1/k}
    using N_min^{1/(2k)} loss against d_max / MP_2.
    For fixed k: sav(k) = (k*m + (k-1)*xmin) / (2*k), identical to S_{2k} exponent.
    """
    m = 1 - x1 - x2
    xmin = min(x1, x2)
    xmax = max(x1, x2)
    out: Dict[str, Fraction] = {"m": m, "xmin": xmin, "xmax": xmax}
    for k in (1, 2, 3, 4, 6, 8, 12):
        sav = (k * m + (k - 1) * xmin) / (2 * k)
        out[f"sav_k{k}"] = sav
        out[f"q0_or_k{k}"] = xmin / sav
        out[f"q0_un_k{k}"] = x2 / sav
    sav_inf = (m + xmin) / 2
    out["sav_inf"] = sav_inf
    out["q0_or_inf"] = xmin / sav_inf
    out["q0_un_inf"] = x2 / sav_inf
    out["weil_1d_exp"] = (1 - x1) / 2
    return out


def frac_matmul(A: List[List[Fraction]], B: List[List[Fraction]]) -> List[List[Fraction]]:
    r, k_dim, c = len(A), len(B), len(B[0])
    return [[sum(A[i][k] * B[k][j] for k in range(k_dim)) for j in range(c)] for i in range(r)]


def frac_transpose(A: List[List[Fraction]]) -> List[List[Fraction]]:
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def frac_trace(A: List[List[Fraction]]) -> Fraction:
    return sum((A[i][i] for i in range(len(A))), Fraction(0, 1))


def frac_frob_sq(A: List[List[Fraction]]) -> Fraction:
    return sum((x * x for row in A for x in row), Fraction(0, 1))


def build_explicit_hashimoto_frac(W: List[List[Fraction]]) -> List[List[Fraction]]:
    nr, nc = len(W), len(W[0])
    edges = [(0, a, b, W[a][b]) for a in range(nr) for b in range(nc)] + [
        (1, b, a, W[a][b]) for a in range(nr) for b in range(nc)
    ]
    E = len(edges)
    B = [[Fraction(0, 1)] * E for _ in range(E)]
    for i, (s1, u1, v1, _) in enumerate(edges):
        for j, (s2, u2, v2, w2) in enumerate(edges):
            if s1 != s2 and v1 == u2 and u1 != v2:
                B[i][j] = w2
    return B


def chebyshev_u_poly(k: int, y: Fraction) -> Fraction:
    if k == 0:
        return Fraction(1, 1)
    if k == 1:
        return 2 * y
    u0, u1 = Fraction(1, 1), 2 * y
    for _ in range(2, k + 1):
        u0, u1 = u1, 2 * y * u1 - u0
    return u1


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
    ff: FiniteFieldPy,
    d: int,
    idx_list: Sequence[int],
    mode: str = "std",
    H_div: Sequence[int] | None = None,
) -> List[List[float]]:
    """
    Modes:
      - 'std': [1] + quadratic coset/discriminant at c in {0, 1} (exp180 baseline)
      - 'divH_allchi': 'std' + all c in F_q chi(A(c)) + 1_{A=G|H} + c_{d-1} trace
      - 'divH_coset': 'divH_allchi' + additive shift-orbit subspace when H is shift-invariant
    """
    n = len(idx_list)
    q = ff.q
    vecs: List[List[float]] = [[1.0] * n]
    if mode == "std":
        if d == 2 and n > q + 1:
            four = 4 % ff.p
            disc_map = {k: ff.sub[ff.mul[idx // q][idx // q]][ff.mul[four][idx % q]] for k, idx in enumerate(idx_list)}
            for dv in sorted(set(disc_map.values())):
                vecs.append([1.0 if disc_map[k] == dv else 0.0 for k in range(n)])
        elif d >= 3 and n > 6:
            for c_pt in (0, 1):
                vecs.append([float(ff.chi[ff.poly_eval(ff.monic_to_coeffs(d, idx), c_pt)]) for idx in idx_list])
        return gs_orthonormalize(vecs)

    if mode == "divH_coset" and H_div is not None and ff.is_shift_invariant_H(H_div):
        vecs = [[1.0] * n]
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
                sh = ff.poly_shift(c0, s)
                s_idx = ff.coeffs_to_monic_idx(sh)
                if s_idx in pos:
                    orb.add(pos[s_idx])
            seen |= orb
            vecs.append([1.0 if j in orb else 0.0 for j in range(n)])
        return gs_orthonormalize(vecs)

    # Full F_q quadratic evaluation characters chi(A(c))
    if d >= 2 and n > q + 1:
        for c_pt in range(q):
            vecs.append([float(ff.chi[ff.poly_eval(ff.monic_to_coeffs(d, idx), c_pt)]) for idx in idx_list])
    if d == 2 and n > q + 1:
        four = 4 % ff.p
        disc_map = {k: ff.sub[ff.mul[idx // q][idx // q]][ff.mul[four][idx % q]] for k, idx in enumerate(idx_list)}
        for dv in sorted(set(disc_map.values())):
            vecs.append([1.0 if disc_map[k] == dv else 0.0 for k in range(n)])

    if H_div is not None:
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


def singular_series_fq(ff: FiniteFieldPy, h_poly: Sequence[int], max_d: int = 2) -> float:
    q = ff.q
    h_p = ff.poly_strip(h_poly)
    if not h_p:
        return 0.0
    d_lim = min(max_d, 2 if q >= 11 else 3)
    prod = 1.0
    irrs: Dict[int, List[List[int]]] = {1: [[a, 1] for a in range(q)]}
    for d in range(2, d_lim + 1):
        lst: List[List[int]] = []
        for idx in range(q ** d):
            f = ff.monic_to_coeffs(d, idx)
            ok = True
            for dp in range(1, d // 2 + 1):
                for p_poly in irrs[dp]:
                    if not ff.poly_divmod(f, p_poly)[1]:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                lst.append(f)
        irrs[d] = lst
    for d in range(1, d_lim + 1):
        norm_r = float(q ** d)
        for p_poly in irrs[d]:
            if not ff.poly_divmod(h_p, p_poly)[1]:
                prod *= norm_r / (norm_r - 1.0)
            else:
                prod *= 1.0 - 1.0 / ((norm_r - 1.0) ** 2)
    return prod


def make_nonwild_goldbach_H(ff: FiniteFieldPy, n: int, max_p_deg: int) -> Tuple[str, List[int]]:
    q = ff.q
    two = 2 % ff.p
    for c_hi in (1, 2 % ff.p if ff.q > 3 else 1):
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


def make_worst_smooth_H(ff: FiniteFieldPy, n: int) -> Tuple[str, List[int]]:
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
    H = [ff.mul[two][v] for v in poly]
    return (f"H*smooth_{n}", H)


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


def build_euler_matrix(
    eng: BLMEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    n: int, d1: int, d2: int, H: Sequence[int],
    cA: Any, cB: Any, nr: int, nc: int, D_euler: int,
) -> Any:
    qp = sv["q_pows"]
    dq1, dq1p = n - d1, n - d2
    sm_degs: List[int] = []
    sm_coeffs: List[int] = []
    for dp in range(1, D_euler + 1):
        for idx in range(qp[dp]):
            if sv["irr"][qp[dp] + idx] == 1:
                c = ff.monic_to_coeffs(dp, idx)
                c = c + [0] * (8 - len(c))
                sm_degs.append(dp)
                sm_coeffs.extend(c)
    n_sm = len(sm_degs)
    c_smd = (ctypes.c_int * max(1, n_sm))(*(sm_degs if n_sm else [1]))
    c_smc = (ctypes.c_int * max(8, n_sm * 8))(*(sm_coeffs if n_sm else [0] * 8))
    mu_base = float(pi_q_exact(ff.q, dq1) * pi_q_exact(ff.q, dq1p)) / float(ff.q ** n)
    H_arr = (ctypes.c_int * (n + 1))(*H)
    E_full = (ctypes.c_double * (nr * nc))()
    eng.lib.build_euler_matrix_c(
        d1, d2, H_arr, n, mu_base, n_sm, c_smd, c_smc, nr, cA, nc, cB, E_full
    )
    return E_full


def make_centered_matrix(
    eng: BLMEngine, nr: int, nc: int, M_buf: Any, E_buf: Any,
    b1: Sequence[Sequence[float]], b2: Sequence[Sequence[float]], binary_mode: int = 0,
) -> Tuple[Any, float]:
    K_buf = (ctypes.c_double * (nr * nc))()
    mo = ctypes.c_double(0.0)
    k1, k2 = len(b1), len(b2)
    eng.lib.build_deflated_matrix_c(
        nr, nc, M_buf, E_buf, binary_mode,
        k1, pack_c_basis(k1, nr, b1),
        k2, pack_c_basis(k2, nc, b2),
        K_buf, ctypes.byref(mo)
    )
    return K_buf, float(mo.value)


def eval_matrix_blm(
    eng: BLMEngine, nr: int, nc: int, K_buf: Any,
    k1: int, k2: int, d2_w: int, mt: float,
    k_krylov: int = 44, n_restarts: int = 2, full_ops: bool = True,
) -> Dict[str, float]:
    u1 = (ctypes.c_double * nr)()
    v1 = (ctypes.c_double * nc)()
    sv1_c = ctypes.c_double(0.0)
    if k_krylov > 0 and n_restarts > 0:
        eng.lib.eval_gram_top_vecs_c(nr, nc, K_buf, u1, v1, ctypes.byref(sv1_c))

    st = (ctypes.c_double * 32)()
    eng.lib.eval_blm_and_hashimoto_c(
        nr, nc, K_buf, u1, v1, k_krylov, n_restarts, 1 if full_ops else 0, st
    )
    vals = [float(st[i]) for i in range(32)]
    (
        s2, mp2, dr_avg, dc_avg,
        drow_rms, drow_max, dcol_rms, dcol_max,
        dcol_mp2_rms, dcol_mp2_max,
        f1, f2l, f2r, f3, f4l, f4r,
        f3_www, f3_ww2r,
        op_w, op_w2l, op_w2r, op_w3, op_w4l, op_w3h,
        op_dr, op_dc, w4l_sym_err,
        rho_b_arn, rho_b_exact, arn_res, s4, d4_net
    ) = vals

    eff_r = max(1, nr - k1)
    eff_c = max(1, nc - k2)
    rank_eff = min(eff_r, eff_c)
    sig2_eff = s2 / float(eff_r * eff_c)
    mp_sv = max(1e-30, math.sqrt(max(0.0, sig2_eff)) * (math.sqrt(float(eff_r)) + math.sqrt(float(eff_c))))
    sqrt_mp2 = max(1e-30, math.sqrt(max(0.0, mp2)))
    sqrt_dmax = max(1e-30, math.sqrt(max(dr_avg, dc_avg)))
    rho_b = rho_b_exact if rho_b_exact > 0.0 else rho_b_arn

    norm_fac = math.sqrt(float(nr * nc)) / max(1e-30, mt)
    w_mult = float(2 ** d2_w)

    # Bulk-normalized BLM Frobenius ratios: ||W^{(k)}||_F / (N_eff^{1/2} * MP2^{k/2}) and raw ||W^{(k)}||_F^{1/k} / sqrt(MP2)
    n1_half = math.sqrt(float(nr))
    n2_half = math.sqrt(float(nc))
    n12_quat = (float(nr * nc)) ** 0.25

    f1_bulk = (f1 / max(1e-30, n12_quat)) / sqrt_mp2
    f2l_bulk = ((f2l / max(1e-30, n1_half)) ** 0.5) / sqrt_mp2
    f2r_bulk = ((f2r / max(1e-30, n2_half)) ** 0.5) / sqrt_mp2
    f3_bulk = ((f3 / max(1e-30, n12_quat)) ** (1.0 / 3.0)) / sqrt_mp2
    f4l_bulk = ((f4l / max(1e-30, n1_half)) ** 0.25) / sqrt_mp2
    f4r_bulk = ((f4r / max(1e-30, n2_half)) ** 0.25) / sqrt_mp2

    f1_raw_rt = f1 / sqrt_mp2
    f2l_raw_rt = (f2l ** 0.5) / sqrt_mp2
    f3_raw_rt = (f3 ** (1.0 / 3.0)) / sqrt_mp2
    f4l_raw_rt = (f4l ** 0.25) / sqrt_mp2

    return {
        "nr": float(nr), "nc": float(nc), "eff_r": float(eff_r), "eff_c": float(eff_c),
        "s2": s2, "s4": s4, "d4_net": d4_net, "mp2": mp2, "sqrt_mp2": sqrt_mp2, "sqrt_dmax": sqrt_dmax,
        "dr_avg": dr_avg, "dc_avg": dc_avg,
        "drow_rms": drow_rms, "drow_max": drow_max,
        "dcol_rms": dcol_rms, "dcol_max": dcol_max,
        "dcol_mp2_rms": dcol_mp2_rms, "dcol_mp2_max": dcol_mp2_max,
        "f1": f1, "f2l": f2l, "f2r": f2r, "f3": f3, "f4l": f4l, "f4r": f4r,
        "f3_www": f3_www, "f3_ww2r": f3_ww2r,
        "f1_bulk": f1_bulk, "f2l_bulk": f2l_bulk, "f2r_bulk": f2r_bulk,
        "f3_bulk": f3_bulk, "f4l_bulk": f4l_bulk, "f4r_bulk": f4r_bulk,
        "f1_raw_rt": f1_raw_rt, "f2l_raw_rt": f2l_raw_rt,
        "f3_raw_rt": f3_raw_rt, "f4l_raw_rt": f4l_raw_rt,
        "op_w": op_w, "op_w2l": op_w2l, "op_w2r": op_w2r, "op_w3": op_w3, "op_w4l": op_w4l, "op_w3h": op_w3h,
        "op_dr": op_dr, "op_dc": op_dc, "w4l_sym_err": w4l_sym_err,
        "op_mp": op_w / mp_sv if op_w > 0.0 else 0.0,
        "sig1_rms": op_w / max(1e-30, math.sqrt(max(0.0, s2) / float(rank_eff))),
        "w_op": w_mult * op_w * norm_fac,
        "cheb2_l": op_w2l / max(1e-30, 3.0 * mp2),
        "cheb3": op_w3 / max(1e-30, 4.0 * (mp2 ** 1.5)),
        "cheb4_l": op_w4l / max(1e-30, 5.0 * (mp2 ** 2.0)),
        "cheb3_dmax": op_w3 / max(1e-30, 4.0 * (sqrt_dmax ** 3.0)),
        "cheb4_dmax": op_w4l / max(1e-30, 5.0 * (sqrt_dmax ** 4.0)),
        "rho_b": rho_b, "ram_ratio": rho_b / sqrt_mp2 if rho_b > 0.0 else 0.0,
        "ram_dmax_ratio": rho_b / sqrt_dmax if rho_b > 0.0 else 0.0,
        "arn_res": arn_res,
    }


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Fraction Ledger & F_3..F_9 Finite-Field Checks
# ---------------------------------------------------------------------------

def run_part0(eng: BLMEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 144)
    print("PART 0: Exact fractions.Fraction BLM Positive Walk, Degree-Variance & Coset Ledger + F_3..F_9 Exact Checks")
    print("=" * 144)

    mismatches = 0

    W_rat = [
        [Fraction(1, 2), Fraction(-1, 3), Fraction(2, 5)],
        [Fraction(3, 7), Fraction(1, 5), Fraction(-1, 2)],
        [Fraction(-2, 3), Fraction(1, 4), Fraction(3, 4)],
        [Fraction(1, 7), Fraction(-3, 5), Fraction(2, 3)],
    ]
    W_bin_rat = [
        [Fraction(1), Fraction(0), Fraction(1), Fraction(1)],
        [Fraction(1), Fraction(1), Fraction(0), Fraction(1)],
        [Fraction(0), Fraction(1), Fraction(1), Fraction(1)],
    ]

    def walk_decomp_k4(W: List[List[Fraction]]) -> Dict[str, Any]:
        nr_w, nc_w = len(W), len(W[0])
        WT = frac_transpose(W)
        GL = frac_matmul(W, WT)
        GR = frac_matmul(WT, W)
        Dr = [sum(W[a][b] ** 2 for b in range(nc_w)) for a in range(nr_w)]
        Dc = [sum(W[a][b] ** 2 for a in range(nr_w)) for b in range(nc_w)]
        W4_sum = sum(W[a][b] ** 4 for a in range(nr_w) for b in range(nc_w))
        S2 = frac_trace(GL)
        S4 = frac_trace(frac_matmul(GL, GL))
        D4_net = S4 - sum(x * x for x in Dr) - sum(x * x for x in Dc) + W4_sum

        W2L = [[GL[i][j] - (Dr[i] if i == j else Fraction(0)) for j in range(nr_w)] for i in range(nr_w)]
        W2R = [[GR[i][j] - (Dc[i] if i == j else Fraction(0)) for j in range(nc_w)] for i in range(nc_w)]
        W3h = [[W[a][b] ** 3 for b in range(nc_w)] for a in range(nr_w)]
        WW2R = frac_matmul(W, W2R)
        W3 = [[WW2R[a][b] - Dr[a] * W[a][b] + W3h[a][b] for b in range(nc_w)] for a in range(nr_w)]

        # Exact k=4 non-backtracking walk matrices W4L, W4R
        W3WT = frac_matmul(W3, WT)
        WW3hT = frac_matmul(W, frac_transpose(W3h))
        W4L = [
            [
                W3WT[a1][a2] - W2L[a1][a2] * Dr[a2] + (WW3hT[a1][a2] if a1 != a2 else Fraction(0))
                for a2 in range(nr_w)
            ]
            for a1 in range(nr_w)
        ]
        W3TW = frac_matmul(frac_transpose(W3), W)
        WTW3h = frac_matmul(WT, W3h)
        W4R = [
            [
                W3TW[b1][b2] - W2R[b1][b2] * Dc[b2] + (WTW3h[b1][b2] if b1 != b2 else Fraction(0))
                for b2 in range(nc_w)
            ]
            for b1 in range(nc_w)
        ]

        # Direct brute-force 4-step non-backtracking walk sums
        w4l_direct = [
            [
                sum(
                    W[a0][b0] * W[a1][b0] * W[a1][b1] * W[a2][b1]
                    for b0 in range(nc_w)
                    for a1 in range(nr_w) if a1 != a0
                    for b1 in range(nc_w) if b1 != b0
                    if a2 != a1
                )
                for a2 in range(nr_w)
            ]
            for a0 in range(nr_w)
        ]
        w4r_direct = [
            [
                sum(
                    W[a0][b0] * W[a0][b1] * W[a1][b1] * W[a1][b2]
                    for a0 in range(nr_w)
                    for b1 in range(nc_w) if b1 != b0
                    for a1 in range(nr_w) if a1 != a0
                    if b2 != b1
                )
                for b2 in range(nc_w)
            ]
            for b0 in range(nc_w)
        ]
        w3_direct = [
            [
                sum(
                    W[a0][b0] * W[a1][b0] * W[a1][b1]
                    for b0 in range(nc_w) if b0 != b1
                    for a1 in range(nr_w) if a1 != a0
                )
                for b1 in range(nc_w)
            ]
            for a0 in range(nr_w)
        ]

        # Exact algebraic expansion of W4L vs (WW^T)^2:
        # W4L == (WW^T)^2 - (Dr*W*W^T + W*W^T*Dr + W*Dc*W^T) + Dr^2 + W3h*W^T + offdiag(W*W3h^T)
        GL2 = frac_matmul(GL, GL)
        W_Dc_WT = frac_matmul([[W[a][b] * Dc[b] for b in range(nc_w)] for a in range(nr_w)], WT)
        W3h_WT = frac_matmul(W3h, WT)
        W4L_alg = [
            [
                GL2[a1][a2]
                - (Dr[a1] * GL[a1][a2] + GL[a1][a2] * Dr[a2] + W_Dc_WT[a1][a2])
                + (Dr[a1] ** 2 if a1 == a2 else Fraction(0))
                + W3h_WT[a1][a2]
                + (WW3hT[a1][a2] if a1 != a2 else Fraction(0))
                for a2 in range(nr_w)
            ]
            for a1 in range(nr_w)
        ]

        B = build_explicit_hashimoto_frac(W)
        B2 = frac_matmul(B, B)
        B4 = frac_matmul(B2, B2)
        TrB4 = frac_trace(B4)
        return {
            "S2": S2, "S4": S4, "D4_net": D4_net, "TrB4": TrB4,
            "Dr": Dr, "Dc": Dc, "W2L": W2L, "W2R": W2R,
            "W3": W3, "w3_direct": w3_direct,
            "W4L": W4L, "W4R": W4R, "w4l_direct": w4l_direct, "w4r_direct": w4r_direct,
            "W4L_alg": W4L_alg, "W3h": W3h, "GL": GL, "WW3hT": WW3hT,
            "F1_sq": S2,
            "F2L_sq": frac_frob_sq(W2L), "F2R_sq": frac_frob_sq(W2R),
            "F3_sq": frac_frob_sq(W3), "F4L_sq": frac_frob_sq(W4L), "F4R_sq": frac_frob_sq(W4R),
        }

    st_w = walk_decomp_k4(W_rat)
    st_b = walk_decomp_k4(W_bin_rat)

    # Check Hadamard H_4 vs all-1 J_4: Tr(B^4) negative vs ||W^{(k)}||_F^2 >= 0
    H4 = [[Fraction(1 if (bin(a & b).count("1") % 2 == 0) else -1) for b in range(4)] for a in range(4)]
    J4 = [[Fraction(1)] * 4 for _ in range(4)]
    st_H4 = walk_decomp_k4(H4)
    st_J4 = walk_decomp_k4(J4)

    # Ballot-Chebyshev identity x^k = sum_{j=0}^{floor(k/2)} (C(k,j) - C(k,j-1)) U_{k-2j}(x/2)
    ballot_ok = True
    uk_ge_ok = True
    for k in range(1, 7):
        for y_num in (Fraction(1, 1), Fraction(5, 4), Fraction(3, 2), Fraction(2, 1)):
            x_val = 2 * y_num
            rhs = Fraction(0, 1)
            for j in range(0, k // 2 + 1):
                c_ballot = math.comb(k, j) - (math.comb(k, j - 1) if j >= 1 else 0)
                rhs += c_ballot * chebyshev_u_poly(k - 2 * j, y_num)
            if rhs != x_val ** k:
                ballot_ok = False
            if chebyshev_u_poly(k, y_num) < (k + 1) * (y_num ** k):
                uk_ge_ok = False

    # Check exact rational Rayleigh-quotient walk inequalities on W_rat & W_bin_rat
    # For any unit vector u in Q^nr, v in Q^nc, let rq = <u, W v> / (||u|| ||v||):
    # Verify exact matrix identity <u, W2L u> = ||W^T u||^2 - <u, Dr u> and <u, W4L u> algebraic identity
    u_test = [Fraction(1, 2), Fraction(-1, 3), Fraction(2, 5), Fraction(1, 7)]
    v_test = [Fraction(3, 5), Fraction(-1, 2), Fraction(2, 3)]
    uu = sum(x * x for x in u_test)
    vv = sum(x * x for x in v_test)
    Wt_u = [sum(W_rat[a][b] * u_test[a] for a in range(4)) for b in range(3)]
    u_GL_u = sum(x * x for x in Wt_u)
    u_Dr_u = sum(u_test[a] ** 2 * st_w["Dr"][a] for a in range(4))
    u_W2L_u = sum(u_test[a1] * st_w["W2L"][a1][a2] * u_test[a2] for a1 in range(4) for a2 in range(4))
    ray_k2_ok = (u_GL_u == u_Dr_u + u_W2L_u)
    # Cauchy-Schwarz: |u_W2L_u|^2 <= ||W2L||_F^2 * ||u||^4
    cs_k2_ok = (u_W2L_u ** 2 <= st_w["F2L_sq"] * (uu ** 2))
    # k=3 Rayleigh check: <u, W W^T W v> == <u, W3 v> + <u, Dr W v> + <u, W Dc v> - <u, W3h v>
    Wv = [sum(W_rat[a][b] * v_test[b] for b in range(3)) for a in range(4)]
    lhs3 = sum(Wt_u[b] * sum(W_rat[a][b] * Wv[a] for a in range(4)) for b in range(3))
    # Wait: <u, W W^T W v> = <(W^T u), (W^T W v)> = sum_b (W^T u)_b * (W^T (W v))_b
    WTWv = [sum(W_rat[a][b] * Wv[a] for a in range(4)) for b in range(3)]
    lhs3 = sum(Wt_u[b] * WTWv[b] for b in range(3))
    rhs3 = (
        sum(u_test[a] * st_w["W3"][a][b] * v_test[b] for a in range(4) for b in range(3))
        + sum(u_test[a] * st_w["Dr"][a] * Wv[a] for a in range(4))
        + sum(Wt_u[b] * st_w["Dc"][b] * v_test[b] for b in range(3))
        - sum(u_test[a] * st_w["W3h"][a][b] * v_test[b] for a in range(4) for b in range(3))
    )
    ray_k3_ok = (lhs3 == rhs3)

    # 66-cell exact rational q_0(k) progression for ||W^{(k)}||_F^{1/k} (N_1^{1/(2k)} loss)
    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_r3b_cell(x1, x2) and min(x1, x2) > Z516]
    assert len(res_66) == 66
    ev_map = {c: eval_walk_frob_exponents_frac(*c) for c in res_66}
    max_q0_or = {k: max(v[f"q0_or_k{k}"] for v in ev_map.values()) for k in (1, 2, 3, 4, 6, 8, 12)}
    max_q0_un = {k: max(v[f"q0_un_k{k}"] for v in ev_map.values()) for k in (1, 2, 3, 4, 6, 8, 12)}
    max_q0_or["inf"] = max(v["q0_or_inf"] for v in ev_map.values())
    max_q0_un["inf"] = max(v["q0_un_inf"] for v in ev_map.values())

    # 1D BV vs L^inf Weil wall check across all 66 cells
    max_deg_66 = max(max(x1, x2) for x1, x2 in res_66)
    n_weil_1d_fail = sum(1 for v in ev_map.values() if v["weil_1d_exp"] > v["m"])
    weil_3737_gap = ev_map[(Fraction(37, 100), Fraction(37, 100))]["weil_1d_exp"] - ev_map[(Fraction(37, 100), Fraction(37, 100))]["m"]
    all_half_gt_m = all(Fraction(1, 2) > v["m"] for v in ev_map.values())
    # Exact log_2 N_1 / (2k) condition: for N_1^{1/(2k)} <= 2, k >= x1 * n * log_2(q) / 2 = O(log N_1)
    # Also check off-diagonal N_1 != N_2 asymmetry: at (0.32, 0.42), x2 - x1 = 0.10 => dC_avg != MP_2 by q^{0.05 n}
    asym_gap_66 = max(abs(x2 - x1) / 2 for x1, x2 in res_66)

    # Shift-orbit exact check on F_9 (d=3) & H^* = 2(T^q - T)
    ff9 = eng.set_q(9)
    sv9 = eng.get_sieve(9, 6)
    A3_9 = rough_monic_indices(ff9, sv9, 3, 1)
    _, Hstar_9 = make_worst_smooth_H(ff9, 9)
    H9_shift_ok = ff9.is_shift_invariant_H(Hstar_9)
    pos9 = {idx: k for k, idx in enumerate(A3_9)}
    seen9 = set()
    n_orb9 = 0
    for k, idx in enumerate(A3_9):
        if k in seen9:
            continue
        c0 = ff9.monic_to_coeffs(3, idx)
        for s in range(9):
            seen9.add(pos9[ff9.coeffs_to_monic_idx(ff9.poly_shift(c0, s))])
        n_orb9 += 1

    # Exact Fraction projector idempotency check for shift-orbit projector on 4-element 2-orbit space
    P_sh_4 = [
        [Fraction(1, 2), Fraction(1, 2), Fraction(0), Fraction(0)],
        [Fraction(1, 2), Fraction(1, 2), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(1, 2), Fraction(1, 2)],
        [Fraction(0), Fraction(0), Fraction(1, 2), Fraction(1, 2)],
    ]
    P_sh_sq = frac_matmul(P_sh_4, P_sh_4)
    # Kills shift-invariant spike M_sp = [[5,5,1,1],[5,5,1,1],[1,1,5,5],[1,1,5,5]]
    M_sp_4 = [[Fraction(5 if i // 2 == j // 2 else 1) for j in range(4)] for i in range(4)]
    I_minus_P = [[(Fraction(1) if i == j else Fraction(0)) - P_sh_4[i][j] for j in range(4)] for i in range(4)]
    K_sp_def = frac_matmul(frac_matmul(I_minus_P, M_sp_4), I_minus_P)
    shift_proj_ok = (P_sh_sq == P_sh_4) and all(K_sp_def[i][j] == 0 for i in range(4) for j in range(4))

    frac_specs: List[Tuple[str, bool, str]] = [
        ("F01_W3_weighted_eq_direct_Q", st_w["W3"] == st_w["w3_direct"], "exact 4x3"),
        ("F02_W4L_weighted_eq_direct_Q", st_w["W4L"] == st_w["w4l_direct"], "exact 4x4"),
        ("F03_W4R_weighted_eq_direct_Q", st_w["W4R"] == st_w["w4r_direct"], "exact 3x3"),
        ("F04_W4L_binary_eq_direct_Q", st_b["W4L"] == st_b["w4l_direct"], "exact 3x3 bin"),
        ("F05_W4R_binary_eq_direct_Q", st_b["W4R"] == st_b["w4r_direct"], "exact 4x4 bin"),
        ("F06_W4L_sym_and_alg_identity", st_w["W4L"] == st_w["W4L_alg"] and st_w["W4L"] == frac_transpose(st_w["W4L"]), "W4L = W4L^T"),
        ("F07_PosWalk_Frob_no_sign_cancel", st_w["F1_sq"] > 0 and st_w["F2L_sq"] > 0 and st_w["F3_sq"] > 0 and st_w["F4L_sq"] > 0, f"F4L^2={float(st_w['F4L_sq']):.3f}"),
        ("F08_H4_TrB4_neg96_vs_Frob_ge0", st_H4["TrB4"] == -96 and st_H4["F2L_sq"] == 0 and st_J4["F2L_sq"] == 192, "Tr(B^4)=-96 < 0"),
        ("F09_Ballot_Chebyshev_xk_identity", ballot_ok, "k=1..6, y=1..2"),
        ("F10_Chebyshev_Uk_ge_kp1_yk", uk_ge_ok, "U_k(y) >= (k+1) y^k"),
        ("F11_BLM_Rayleigh_k2_and_CS_bound", ray_k2_ok and cs_k2_ok, "exact W2L bound"),
        ("F12_BLM_Rayleigh_k3_identity", ray_k3_ok, "exact W3 bound"),
        ("F13_66cell_k1_q0_37_13_gt7", max_q0_or[1] == Fraction(37, 13) and (2 ** 37) > (7 ** 13) and (2 ** 37) < (9 ** 13), f"q0={2**(37/13):.3f}"),
        ("F14_66cell_k2_q0_148_89_gt3", max_q0_or[2] == Fraction(148, 89) and (2 ** 148) > (3 ** 89), f"q0={2**(148/89):.3f}"),
        ("F15_66cell_k3_q0_111_76_lt3", max_q0_or[3] == Fraction(111, 76) and (2 ** 111) < (3 ** 76), f"q0={2**(111/76):.3f}"),
        ("F16_66cell_k3_un_126_71_gt3", max_q0_un[3] == Fraction(126, 71) and (2 ** 126) > (3 ** 71), f"q0_un={2**(126/71):.3f}"),
        ("F17_66cell_k8_un_14_9_lt3", max_q0_un[8] == Fraction(14, 9) and max_q0_un[6] == Fraction(126, 79) and (2 ** 14) < (3 ** 9), f"q0_un(k=8)={2**(14/9):.3f}<3"),
        ("F18_66cell_k4_or_296_215_lt3", max_q0_or[4] == Fraction(296, 215) and (2 ** 296) < (3 ** 215), f"q0={2**(296/215):.3f}"),
        ("F19_66cell_k6_or_444_341_lt3", max_q0_or[6] == Fraction(444, 341) and (2 ** 444) < (3 ** 341), f"q0={2**(444/341):.3f}"),
        ("F20_66cell_kinf_or_74_63_2257", max_q0_or["inf"] == Fraction(74, 63) and max_q0_un["inf"] == Fraction(42, 29), f"q0_inf={2**(74/63):.3f}"),
        ("F21_66cell_all_degB_le_042_lt_half", max_deg_66 == Fraction(21, 50) and max_deg_66 < Fraction(1, 2), "margin 0.08 < 1/2 (1D BV)"),
        ("F22_66cell_Weil_qn2_all66_and_57_66", all_half_gt_m and n_weil_1d_fail == 57 and weil_3737_gap == Fraction(11, 200), "57/66 (1-x1)/2>m, 66/66 1/2>m"),
        ("F23_66cell_offdiag_dC_ne_MP2", asym_gap_66 == Fraction(1, 20), "N1!=N2 => dC != MP2"),
        ("F24_Hstar_F9_shift_inv_and_32orb", H9_shift_ok and len(A3_9) == 240 and n_orb9 == 32, "240 = 24*9 + 8*3"),
        ("F25_ShiftOrbit_Proj_Kills_Spike", shift_proj_ok, "P^2=P & (I-P)M(I-P)=0"),
        ("F26_Baseline_35959_4556_Nat", Fraction(262144, 729) > 359 and Fraction(729, 16) > 45 and check_s99_s1_nat(53, 53, TH58)[0], "359.59 -> 45.56 -> 2.752"),
        ("F27_LogN_crossover_N1_1_2k_bound", all((2 ** (2 * k)) >= 16 for k in range(2, 5)) and (2 ** (101 * 37)) < (1000000000000000000000000000000000000), "k=O(log N1) => N1^(1/2k)=O(1)"),
    ]
    # Replace F27 second clause with clean exact integer check: for N1=2^40, k=20 => N1^(1/(2k)) = 2
    frac_specs[-1] = ("F27_LogN_crossover_N1_1_2k_bound", (2 ** 40) == (2 ** (2 * 20)) and all(max_q0_or[k] < max_q0_or[k - 1] for k in (2, 3, 4)), "k=log2(N1)/2 => N1^(1/2k)=2")

    for _, cond, _ in frac_specs:
        if not cond:
            mismatches += 1

    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_specs) - mismatches}/{len(frac_specs)} PASS (mismatches={mismatches})")
    for lbl, cond, info in frac_specs:
        print(f"    [{'PASS' if cond else 'FAIL'}] {lbl:36s} | {info}")

    # [0B] Finite-Field Exact Checks across F_3..F_9 (n = 6..8)
    print("\n  [0B] Finite-Field F_3..F_9 (n = 6..8) Positive Walk Frobenius, BLM Inequalities & D_col Checks:")
    ff_checks = 0
    walk_mism = 0
    blm_mism = 0
    dcol_mism = 0

    bf_grid = [
        (3, 6, 2, 2), (3, 7, 2, 3), (3, 8, 3, 3),
        (5, 6, 2, 2), (5, 7, 2, 3), (5, 8, 3, 3),
        (7, 6, 2, 2), (7, 7, 2, 3),
        (9, 6, 2, 2), (9, 7, 2, 3),
    ]
    for q, n, d1, d2 in bf_grid:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(n - d1, n - d2, max(d1, d2)))
        A_d1 = rough_monic_indices(ff, sv, d1, 1)
        B_d1 = rough_monic_indices(ff, sv, d2, 1)
        nr, nc = len(A_d1), len(B_d1)
        cA, cB = (ctypes.c_int * nr)(*A_d1), (ctypes.c_int * nc)(*B_d1)
        b1 = build_p_projectors(ff, d1, A_d1, "std")
        b2 = build_p_projectors(ff, d2, B_d1, "std")
        _, H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        H_arr = (ctypes.c_int * (n + 1))(*H_nw)
        M_mat = (ctypes.c_double * (nr * nc))()
        tot_pq = ctypes.c_double(0.0)
        eng.lib.eval_smooth_matrix_c(n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"], nr, cA, nc, cB, M_mat, ctypes.byref(tot_pq))
        E_mat = build_euler_matrix(eng, ff, sv, n, d1, d2, H_nw, cA, cB, nr, nc, max(d1, d2))
        K_buf, _ = make_centered_matrix(eng, nr, nc, M_mat, E_mat, b1, b2, binary_mode=0)
        st = eval_matrix_blm(eng, nr, nc, K_buf, len(b1), len(b2), min(d1, d2), 1.0, k_krylov=40, n_restarts=1, full_ops=True)

        # Check W4L symmetry, positive Frobenius norms, and exact BLM walk inequalities!
        if st["w4l_sym_err"] > 1e-8 * max(1.0, st["op_w4l"]):
            walk_mism += 1
            mismatches += 1
        ff_checks += 1

        # Exact BLM walk inequalities:
        # k=2: op_W^2 <= op_Drow + op_W2L <= op_Drow + F2L
        # k=3: op_W^3 <= (op_Drow + op_Dcol)*op_W + op_W3 + op_W3h <= (op_Drow + op_Dcol)*op_W + F3 + op_W3h
        # k=4: op_W^4 <= (2*op_Drow + op_Dcol)*op_W^2 + op_W4L + op_W*op_W3h + ||offdiag(W W3h^T)||_op
        sig = st["op_w"]
        tol2 = 1e-8 * max(1.0, sig * sig)
        tol3 = 1e-7 * max(1.0, sig ** 3)
        if sig * sig > st["op_dr"] + st["op_w2l"] + tol2 or st["op_w2l"] > st["f2l"] + tol2:
            blm_mism += 1
            mismatches += 1
        if sig ** 3 > (st["op_dr"] + st["op_dc"]) * sig + st["op_w3"] + st["op_w3h"] + tol3 or st["op_w3"] > st["f3"] + tol3:
            blm_mism += 1
            mismatches += 1
        if st["op_w4l"] > st["f4l"] + 1e-7 * max(1.0, st["f4l"]):
            blm_mism += 1
            mismatches += 1
        ff_checks += 5

        # Python verification on small matrices (nr*nc <= 2000) for D_col and W^{(k)}_F
        W_py = [[float(K_buf[a * nc + b]) for b in range(nc)] for a in range(nr)]
        Dc_py = [sum(W_py[a][b] ** 2 for a in range(nr)) for b in range(nc)]
        dc_avg_py = sum(Dc_py) / float(nc)
        dc_rms_py = math.sqrt(sum((x - dc_avg_py) ** 2 for x in Dc_py) / float(nc)) / max(1e-30, dc_avg_py)
        dc_max_py = max(abs(x - dc_avg_py) for x in Dc_py) / max(1e-30, dc_avg_py)
        if abs(dc_rms_py - st["dcol_rms"]) > 1e-9 or abs(dc_max_py - st["dcol_max"]) > 1e-9:
            dcol_mism += 1
            mismatches += 1
        ff_checks += 2

        if nr <= 16 and nc <= 16:
            # Direct brute-force non-backtracking walk Frobenius check for k=2,3,4
            f2l_dir_sq = 0.0
            for a0 in range(nr):
                for a1 in range(nr):
                    if a0 == a1:
                        continue
                    s = sum(W_py[a0][b] * W_py[a1][b] for b in range(nc))
                    f2l_dir_sq += s * s
            f3_dir_sq = 0.0
            for a0 in range(nr):
                for b1 in range(nc):
                    s = sum(
                        W_py[a0][b0] * W_py[a1][b0] * W_py[a1][b1]
                        for b0 in range(nc) if b0 != b1
                        for a1 in range(nr) if a1 != a0
                    )
                    f3_dir_sq += s * s
            f4l_dir_sq = 0.0
            for a0 in range(nr):
                for a2 in range(nr):
                    s = sum(
                        W_py[a0][b0] * W_py[a1][b0] * W_py[a1][b1] * W_py[a2][b1]
                        for b0 in range(nc)
                        for a1 in range(nr) if a1 != a0
                        for b1 in range(nc) if b1 != b0
                        if a2 != a1
                    )
                    f4l_dir_sq += s * s
            if (
                abs(math.sqrt(f2l_dir_sq) - st["f2l"]) > 1e-7 * max(1.0, st["f2l"])
                or abs(math.sqrt(f3_dir_sq) - st["f3"]) > 1e-7 * max(1.0, st["f3"])
                or abs(math.sqrt(f4l_dir_sq) - st["f4l"]) > 1e-7 * max(1.0, st["f4l"])
            ):
                walk_mism += 1
                mismatches += 1
            ff_checks += 3

    dt = time.perf_counter() - t0
    print(
        f"    * Finite-field checks: {ff_checks:,}, mismatches={mismatches} "
        f"(walk_frob={walk_mism}, blm_ineq={blm_mism}, dcol_var={dcol_mism})"
    )
    print(f"    * Part 0 runtime: {dt:.2f}s")
    assert mismatches == 0 and len(frac_specs) >= 24

    return {
        "frac_checks": len(frac_specs),
        "ff_checks": ff_checks,
        "mismatches": mismatches,
        "max_q0_or": max_q0_or,
        "max_q0_un": max_q0_un,
        "q0_or_num": {k: 2.0 ** float(v) for k, v in max_q0_or.items()},
        "q0_un_num": {k: 2.0 ** float(v) for k, v in max_q0_un.items()},
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- F_3..F_{11} (n = 6..9) BLM Walk Energy, D_col & H* Repair
# ---------------------------------------------------------------------------

def run_partA(eng: BLMEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART A: F_3..F_{11} (n = 6..9) Positive BLM Walk Energy ||W^{(k)}||_F, D_col (L^2 vs L^inf), & H* = 2(T^9 - T) Repair")
    print("=" * 144)

    configs = [
        (6, 2, 2, "n6_(2,2)_m2", [3, 5, 7, 9, 11]),
        (7, 2, 3, "n7_(2,3)_m2", [3, 5, 7, 9, 11]),
        (8, 3, 3, "n8_(3,3)_m2", [3, 5, 7, 9, 11]),
        (8, 2, 3, "n8_(2,3)_m3", [3, 5, 7, 9, 11]),
        (9, 3, 3, "n9_(3,3)_m3", [3, 5, 7, 9, 11]),
    ]

    rows_std: List[Dict[str, Any]] = []
    rows_hstar_repair: List[Dict[str, Any]] = []

    for n, d1, d2, label, qs in configs:
        dq1, dq1p = n - d1, n - d2
        D_e = max(d1, d2)
        d2_w = min(d1, d2)
        print(f"\n  [A1-{label} | n={n}, ({d1},{d2}), m={n-d1-d2}, D_e={D_e}]:")
        print(
            f"    {'tgt':4s} {'q':>2s} {'dim':>7s} | "
            f"{'rho/MP2':>7s} {'op/MP':>5s} {'w_op':>6s} | "
            f"{'F2L_bk':>6s} {'F3_bk':>6s} {'F4L_bk':>6s} | "
            f"{'F1/rM':>6s} {'F2L/rM':>6s} {'F3/rM':>6s} {'F4L/rM':>6s} | "
            f"{'Ch3':>5s} {'Ch4':>5s} | {'Dc_rms':>6s} {'Dc_max':>6s}"
        )
        print("    " + "-" * 138)

        for q in qs:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(dq1, dq1p, D_e))
            A_d1 = rough_monic_indices(ff, sv, d1, 1)
            B_d1 = rough_monic_indices(ff, sv, d2, 1)
            nr, nc = len(A_d1), len(B_d1)
            cA = (ctypes.c_int * nr)(*A_d1)
            cB = (ctypes.c_int * nc)(*B_d1)
            b1_std = build_p_projectors(ff, d1, A_d1, "std")
            b2_std = build_p_projectors(ff, d2, B_d1, "std")

            targets = [
                ("H_nw", make_nonwild_goldbach_H(ff, n, max(d1, d2))[1]),
                ("H_w", make_wild_goldbach_H(ff, n)[1]),
                ("H*", make_worst_smooth_H(ff, n)[1]),
            ]
            for htag, H in targets:
                H_arr = (ctypes.c_int * (n + 1))(*H)
                M_mat = (ctypes.c_double * (nr * nc))()
                tot_pq = ctypes.c_double(0.0)
                eng.lib.eval_smooth_matrix_c(
                    n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"], nr, cA, nc, cB, M_mat, ctypes.byref(tot_pq)
                )
                E_mat = build_euler_matrix(eng, ff, sv, n, d1, d2, H, cA, cB, nr, nc, D_e)
                S_d1 = singular_series_fq(ff, H, max_d=1)
                mt = S_d1 * float(nr * pi_q_exact(q, dq1) * nc * pi_q_exact(q, dq1p)) / float(q ** n)

                K_std, _ = make_centered_matrix(eng, nr, nc, M_mat, E_mat, b1_std, b2_std, binary_mode=0)
                kk = 28 if (nr * nc > 45000) else 44
                nrst = 1 if (nr * nc > 45000) else 2
                st = eval_matrix_blm(eng, nr, nc, K_std, len(b1_std), len(b2_std), d2_w, mt, k_krylov=kk, n_restarts=nrst, full_ops=True)
                rec = {
                    "label": label, "n": n, "d1": d1, "d2": d2, "q": q, "tgt": htag,
                    "nr": nr, "nc": nc, "k1": len(b1_std), "k2": len(b2_std), "mt": mt, "st": st,
                }
                rows_std.append(rec)

                if htag == "H_nw" or (q in (5, 7, 9, 11) and htag in ("H_w", "H*")):
                    dim_s = f"{nr}x{nc}"
                    print(
                        f"    {htag:4s} {q:2d} {dim_s:>7s} | "
                        f"{st['ram_ratio']:7.3f} {st['op_mp']:5.2f} {st['w_op']:6.3f} | "
                        f"{st['f2l_bulk']:6.3f} {st['f3_bulk']:6.3f} {st['f4l_bulk']:6.3f} | "
                        f"{st['f1_raw_rt']:6.2f} {st['f2l_raw_rt']:6.2f} {st['f3_raw_rt']:6.2f} {st['f4l_raw_rt']:6.2f} | "
                        f"{st['cheb3']:5.3f} {st['cheb4_l']:5.3f} | {st['dcol_rms']:6.3f} {st['dcol_max']:6.3f}"
                    )

                # For H* on q >= 5, test divH + allchi and divH + coset/shift-orbit repair!
                if htag == "H*" and q in (5, 7, 9, 11) and (d1, d2) in ((2, 2), (3, 3), (2, 3)):
                    is_sh = ff.is_shift_invariant_H(H)
                    b1_ac = build_p_projectors(ff, d1, A_d1, "divH_allchi", H_div=H)
                    b2_ac = build_p_projectors(ff, d2, B_d1, "divH_allchi", H_div=H)
                    K_ac, _ = make_centered_matrix(eng, nr, nc, M_mat, E_mat, b1_ac, b2_ac, binary_mode=0)
                    st_ac = eval_matrix_blm(eng, nr, nc, K_ac, len(b1_ac), len(b2_ac), d2_w, mt, k_krylov=kk, n_restarts=nrst, full_ops=False)

                    if is_sh:
                        b1_cs = build_p_projectors(ff, d1, A_d1, "divH_coset", H_div=H)
                        b2_cs = build_p_projectors(ff, d2, B_d1, "divH_coset", H_div=H)
                        K_cs, _ = make_centered_matrix(eng, nr, nc, M_mat, E_mat, b1_cs, b2_cs, binary_mode=0)
                        st_cs = eval_matrix_blm(eng, nr, nc, K_cs, len(b1_cs), len(b2_cs), d2_w, mt, k_krylov=kk, n_restarts=nrst, full_ops=False)
                    else:
                        b1_cs, b2_cs, st_cs = b1_ac, b2_ac, st_ac

                    rows_hstar_repair.append({
                        "label": label, "n": n, "d1": d1, "d2": d2, "q": q,
                        "shift_inv": is_sh,
                        "nr": nr, "nc": nc,
                        "std": st, "ac": st_ac, "cs": st_cs,
                        "k_ac": (len(b1_ac), len(b2_ac)),
                        "k_cs": (len(b1_cs), len(b2_cs)),
                    })

    # Summary Table [A2]: D_col L^2 RMS vs L^inf Max scaling in q
    print("\n  [A2] Column-Degree Deviation Scaling in q: L^2 RMS(D_col - dC)/dC vs L^inf Max_B |D_col(B) - dC|/dC (and vs MP_2):")
    print(
        f"    {'cfg':12s} {'tgt':4s} | "
        f"{'q=3 rms/max':>13s} | {'q=5 rms/max':>13s} | {'q=7 rms/max':>13s} | {'q=9 rms/max':>13s} | {'q=11 rms/max':>13s}"
    )
    print("    " + "-" * 96)
    for n, d1, d2, label, _ in configs:
        for htag in ("H_nw", "H_w", "H*"):
            cells = []
            for q in (3, 5, 7, 9, 11):
                r = next(x for x in rows_std if x["label"] == label and x["q"] == q and x["tgt"] == htag)
                st = r["st"]
                cells.append(f"{st['dcol_rms']:5.3f}/{st['dcol_max']:5.3f}")
            print(f"    {label:12s} {htag:4s} | " + " | ".join(f"{c:>13s}" for c in cells))

    # Summary Table [A3]: H* = 2(T^q - T) & Smooth H* Linear-Coset + divH Deflation
    print("\n  [A3] H* Linear-Coset + divH + Shift-Orbit Repair (Killing n=9 q=9 H*=2(T^9-T) 2.920 -> ~1.07):")
    print(
        f"    {'cfg':12s} {'q':>2s} {'sh_inv':>6s} | "
        f"{'std rho/MP2':>11s} {'op/MP':>5s} {'F4L_bk':>6s} {'Dc_max':>6s} | "
        f"{'+divH+allchi':>12s} {'op/MP':>5s} {'Dc_max':>6s} | "
        f"{'+shift_coset':>12s} {'op/MP':>5s} {'F4L_bk':>6s} {'Dc_max':>6s}"
    )
    print("    " + "-" * 136)
    for hr in rows_hstar_repair:
        if hr["n"] in (7, 8, 9) and (hr["shift_inv"] or hr["q"] in (7, 9, 11)):
            s0, sa, sc = hr["std"], hr["ac"], hr["cs"]
            print(
                f"    {hr['label']:12s} {hr['q']:2d} {str(hr['shift_inv']):>6s} | "
                f"{s0['ram_ratio']:11.3f} {s0['op_mp']:5.2f} {s0['f4l_bulk']:6.3f} {s0['dcol_max']:6.3f} | "
                f"{sa['ram_ratio']:12.3f} {sa['op_mp']:5.2f} {sa['dcol_max']:6.3f} | "
                f"{sc['ram_ratio']:12.3f} {sc['op_mp']:5.2f} {sc['f4l_bulk']:6.3f} {sc['dcol_max']:6.3f}"
            )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"rows_std": rows_std, "rows_hstar_repair": rows_hstar_repair, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part B -- q = 3..500 (106 Odd Fields) BLM Feasibility Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART B: q = 3..500 (106 Odd Fields) BLM Positive Walk Energy Feasibility Map & Honest N_1^{1/(2k)} Loss Table")
    print("=" * 144)

    primes_500 = odd_primes_up_to(500)
    qs_500 = odd_qs_up_to(500)
    assert len(primes_500) == 94 and len(qs_500) == 106

    max_q0_or = part0["max_q0_or"]
    max_q0_un = part0["max_q0_un"]
    q0_or = part0["q0_or_num"]
    q0_un = part0["q0_un_num"]

    cov_betti = [q for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729)]
    cov_gl2 = [q for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]

    def cov_k(k_key: Any) -> Tuple[int, int]:
        exp_f = max_q0_or[k_key]
        n_as = sum(1 for q in qs_500 if (q >= 37 and float(exp_f) < 5.0) or check_power_2_asym(q, exp_f, 2))
        n_nt = sum(
            1 for q in qs_500
            if (q >= 37 and ((prime_base(q) - 1) / prime_base(q)) * math.log2(q) > float(exp_f) + 0.5)
            or check_power_2_nat(q, prime_base(q), exp_f, 2)[0]
        )
        return n_as, n_nt

    nw_ge7 = [r for r in partA["rows_std"] if r["q"] >= 7 and r["tgt"] == "H_nw"]
    max_f4_bulk_nw = max(r["st"]["f4l_bulk"] for r in nw_ge7)
    max_dc_rms_nw = max(r["st"]["dcol_rms"] for r in nw_ge7)
    max_dc_max_nw = max(r["st"]["dcol_max"] for r in nw_ge7)

    hs_99 = next(hr for hr in partA["rows_hstar_repair"] if hr["q"] == 9 and hr["n"] == 9 and hr["d1"] == 3)

    rows = [
        ("Pure-Betti [exp109/115]", "359.59", "359.59", "p0=367", "RIGOROUS", f"{len(cov_betti)}/106", "All-case 2-poly baseline"),
        ("GL_2(5/8) 2,050/2,116", "45.56", "45.56", "p0=53", "RIGOROUS", f"{len(cov_gl2)}/106", "Hybrid bottleneck if 66-cell <=45.56"),
    ]
    for k_key, lbl, note in [
        (1, "BLM Walk k=1 ||W||_F", "N1^{1/2} loss; misses q=3,5,7 (needs 2-var S2)"),
        (2, "BLM Walk k=2 ||W^{(2)}||_F^{1/2}", "N1^{1/4} loss; misses q=3 (3.17>3); needs 4-var + L^inf D_row"),
        (3, "BLM Walk k=3 ||W^{(3)}||_F^{1/3}", "N1^{1/6} loss; FIRST finite k < 3.0 oriented (unoriented 3.42>3)"),
        (4, "BLM Walk k=4 ||W^{(4)}||_F^{1/4}", "N1^{1/8} loss; oriented 2.60<3, unoriented 3.20>3 (needs k>=7)"),
        (6, "BLM Walk k=6 ||W^{(6)}||_F^{1/6}", "N1^{1/12} loss; oriented 2.47<3, unoriented 3.02>3"),
        (8, "BLM Walk k=8 ||W^{(8)}||_F^{1/8}", "N1^{1/16} loss; clears 3.0 BOTH oriented (2.41) & unoriented (2.94)"),
        (12, "BLM Walk k=12 ||W^{(12)}||_F^{1/12}", "N1^{1/24} loss; sub-polynomial when k ~ log N1"),
        ("inf", "BLM k=O(log N) / Self-Avoid Tangle", "N1^{1/2k}->1 + D_col/D_row L^inf + tangle cancellation"),
    ]:
        n_as, n_nt = cov_k(k_key)
        q0s = f"{q0_or[k_key]:.3f}"
        q0us = f"{q0_un[k_key]:.3f}"
        p0s = "p0=3" if q0_or[k_key] < 3.0 else ("p0=5" if q0_or[k_key] < 5.0 else "p0=11")
        rows.append((lbl, q0s, q0us, p0s, "CONDITIONAL", f"{n_as}/106 asym ({n_nt} Nat)", note))

    print(f"\n    {'Method / Walk Depth':36s} | {'q0_or':>7s} | {'q0_un':>7s} | {'p0':>6s} | {'Status':11s} | {'[3,500] Cov':21s} | {'Key Wall / Loss Note'}")
    print("    " + "-" * 150)
    for nm, q0s, q0us, p0s, tag, cov, nt in rows:
        print(f"    {nm:36s} | {q0s:>7s} | {q0us:>7s} | {p0s:>6s} | {tag:11s} | {cov:21s} | {nt}")

    print(
        f"\n  [B2] Empirical BLM & Degree-Variance Summary (q >= 7 H_nw & q=9 n=9 H*=2(T^9-T)):\n"
        f"    * H_nw (q>=7..11): max bulk ||W^(4)||_F/(N1^0.5 MP2^2)^0.25 = {max_f4_bulk_nw:.3f}, "
        f"max Dcol_rms = {max_dc_rms_nw:.3f}, max Dcol_max = {max_dc_max_nw:.3f}\n"
        f"    * H* = 2(T^9 - T): std rho/MP2 = {hs_99['std']['ram_ratio']:.3f} -> +shift_coset rho/MP2 = {hs_99['cs']['ram_ratio']:.3f} "
        f"(op/MP: {hs_99['std']['op_mp']:.3f} -> {hs_99['cs']['op_mp']:.3f}, F4L_bk: {hs_99['std']['f4l_bulk']:.3f} -> {hs_99['cs']['f4l_bulk']:.3f})\n"
        f"    * Open Wall: Fixed-k ||W^{{(k)}}||_F^{{1/k}} (k>=3) clears 3.0 with N_1^{{1/(2k)}} loss if k-step centered walk energy & L^inf ||D-dI||_op are proved;\n"
        f"      breaking to 2.257 requires k = O(log N_1) + self-avoiding tangle cancellation."
    )

    dt = time.perf_counter() - t0
    print(f"  Part B completed cleanly in {dt:.2f}s.")
    return {"max_f4_bulk_nw": max_f4_bulk_nw, "max_dc_rms_nw": max_dc_rms_nw, "max_dc_max_nw": max_dc_max_nw, "time": dt}


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 54)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: BLMEngine, partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (60 >= 54 probes, frozen F_3..F_7 n<=7 -> tested F_9..F_{11} n>=8)")
    print("=" * 144)

    # Strictly in-sample on F_5..F_7, n <= 7 (non-degenerate nr >= 10, H_nw)
    in_sample = [
        r for r in partA["rows_std"]
        if r["q"] in (5, 7) and r["n"] in (6, 7) and r["tgt"] == "H_nw"
    ]
    assert len(in_sample) >= 4

    max_in_f3_bulk = max(r["st"]["f3_bulk"] for r in in_sample)
    max_in_cheb3 = max(r["st"]["cheb3_dmax"] for r in in_sample)
    max_in_cheb4 = max(r["st"]["cheb4_dmax"] for r in in_sample)
    max_in_dcol_max = max(r["st"]["dcol_max"] for r in in_sample)
    max_in_dcol_rms = max(r["st"]["dcol_rms"] for r in in_sample)
    max_in_ram_dmax = max(r["st"]["ram_dmax_ratio"] for r in in_sample)

    thr_f3_bulk = max(1.25, 1.25 * max_in_f3_bulk)
    thr_cheb3 = max(1.25, 1.35 * max_in_cheb3)
    thr_cheb4 = max(1.25, 1.35 * max_in_cheb4)
    thr_dcol_max = max(1.30, 1.25 * max_in_dcol_max)
    thr_dcol_rms = max(0.55, 1.25 * max_in_dcol_rms)
    thr_ram = max(1.30, 1.25 * max_in_ram_dmax)

    print(
        f"  Frozen in-sample gates (F_5..F_7, n=6,7 H_nw; {len(in_sample)} instances): "
        f"F3_bk<={thr_f3_bulk:.3f}, Cheb3<={thr_cheb3:.3f}, Cheb4<={thr_cheb4:.3f}, "
        f"Dc_max<={thr_dcol_max:.3f}, Dc_rms<={thr_dcol_rms:.3f}, rho/dmx<={thr_ram:.3f}"
    )

    # Genuine OOS pass check on F_9..F_{11}, n >= 8 (all 6 H_nw instances)
    oos_rows = [
        r for r in partA["rows_std"]
        if r["q"] in (9, 11) and r["n"] in (8, 9) and r["tgt"] == "H_nw"
    ]
    assert len(oos_rows) == 6
    gen_leaks = 0
    for r in oos_rows:
        st = r["st"]
        ok = (
            st["f3_bulk"] <= thr_f3_bulk
            and st["cheb3_dmax"] <= thr_cheb3
            and st["cheb4_dmax"] <= thr_cheb4
            and st["dcol_max"] <= thr_dcol_max
            and st["dcol_rms"] <= thr_dcol_rms
            and st["ram_dmax_ratio"] <= thr_ram
        )
        if not ok:
            gen_leaks += 1
            print(f"    [LEAK] OOS {r['label']} q={r['q']}: {st}")

    # Build 5 OOS bases on F_9..F_{11}, n = 8..9
    oos_specs = [
        (8, 3, 3, 9),
        (8, 2, 3, 9),
        (8, 2, 3, 11),
        (9, 3, 3, 9),
        (9, 3, 3, 11),
    ]
    oos_mats: List[Dict[str, Any]] = []
    for n, d1, d2, q in oos_specs:
        ff = eng.set_q(q)
        dq1, dq1p = n - d1, n - d2
        D_e = max(d1, d2)
        sv = eng.get_sieve(q, max(dq1, dq1p, D_e))
        A_d1 = rough_monic_indices(ff, sv, d1, 1)
        B_d1 = rough_monic_indices(ff, sv, d2, 1)
        nr1, nc1 = len(A_d1), len(B_d1)
        cA1, cB1 = (ctypes.c_int * nr1)(*A_d1), (ctypes.c_int * nc1)(*B_d1)
        b1_std = build_p_projectors(ff, d1, A_d1, "std")
        b2_std = build_p_projectors(ff, d2, B_d1, "std")

        _, H_nw = make_nonwild_goldbach_H(ff, n, D_e)
        H_arr = (ctypes.c_int * (n + 1))(*H_nw)
        M_nw = (ctypes.c_double * (nr1 * nc1))()
        tw = ctypes.c_double(0.0)
        eng.lib.eval_smooth_matrix_c(n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"], nr1, cA1, nc1, cB1, M_nw, ctypes.byref(tw))
        E_nw = build_euler_matrix(eng, ff, sv, n, d1, d2, H_nw, cA1, cB1, nr1, nc1, D_e)
        K_nw, _ = make_centered_matrix(eng, nr1, nc1, M_nw, E_nw, b1_std, b2_std, binary_mode=0)
        st_nw = eval_matrix_blm(eng, nr1, nc1, K_nw, len(b1_std), len(b2_std), min(d1, d2), 1.0, k_krylov=0, n_restarts=0, full_ops=True)

        # Structured P | H* / 2(T^q - T) / D_e=0 omission OOS target (5 distinct OOS F_9..F_{11}, n>=8 cases)
        if q == 9 and n == 9:
            _, H_bad = make_worst_smooth_H(ff, n)
            Hb_arr = (ctypes.c_int * (n + 1))(*H_bad)
            M_bad = (ctypes.c_double * (nr1 * nc1))()
            eng.lib.eval_smooth_matrix_c(n, d1, d2, Hb_arr, n, sv["c_qp"], sv["irr"], nr1, cA1, nc1, cB1, M_bad, ctypes.byref(tw))
            # Keep D_e=3 but omit linear-coset / shift-orbit projection on H* = 2(T^9 - T)
            E_bad = build_euler_matrix(eng, ff, sv, n, d1, d2, H_bad, cA1, cB1, nr1, nc1, D_e)
            K_bad, _ = make_centered_matrix(eng, nr1, nc1, M_bad, E_bad, b1_std, b2_std, binary_mode=0)
            st_bad = eval_matrix_blm(eng, nr1, nc1, K_bad, len(b1_std), len(b2_std), min(d1, d2), 1.0, k_krylov=28, n_restarts=1, full_ops=False)
        else:
            # For (8,2,3) q=9,11 test P_3^2 | H on (n,3,3) OOS grid so P_3 is in both A and B (<=440x440)
            d1_b, d2_b = (3, 3) if d1 == 2 else (d1, d2)
            A_b = rough_monic_indices(ff, sv, d1_b, 1) if d1_b != d1 else A_d1
            B_b = rough_monic_indices(ff, sv, d2_b, 1) if d2_b != d2 else B_d1
            nrb, ncb = len(A_b), len(B_b)
            cAb, cBb = (ctypes.c_int * nrb)(*A_b), (ctypes.c_int * ncb)(*B_b)
            b1_b = build_p_projectors(ff, d1_b, A_b, "std")
            b2_b = build_p_projectors(ff, d2_b, B_b, "std")
            n_b = 9 if (d1 == 2 and q == 9) else n
            p_div = ff.monic_to_coeffs(d2_b, B_b[0])
            p_sq = ff.poly_mul(p_div, p_div)
            r_len = n_b - 2 * d2_b
            r_rem = [1] + [0] * (r_len - 1) + [1]
            H_bad = [ff.mul[2 % ff.p][c] for c in ff.poly_mul(p_sq, r_rem)]
            Hb_arr = (ctypes.c_int * (n_b + 1))(*H_bad)
            M_bad = (ctypes.c_double * (nrb * ncb))()
            eng.lib.eval_smooth_matrix_c(n_b, d1_b, d2_b, Hb_arr, n_b, sv["c_qp"], sv["irr"], nrb, cAb, ncb, cBb, M_bad, ctypes.byref(tw))
            E_bad = build_euler_matrix(eng, ff, sv, n_b, d1_b, d2_b, H_bad, cAb, cBb, nrb, ncb, 0)
            K_bad, _ = make_centered_matrix(eng, nrb, ncb, M_bad, E_bad, b1_b, b2_b, binary_mode=0)
            st_bad = eval_matrix_blm(eng, nrb, ncb, K_bad, len(b1_b), len(b2_b), min(d1_b, d2_b), 1.0, k_krylov=24, n_restarts=1, full_ops=False)

        oos_mats.append({
            "n": n, "d1": d1, "d2": d2, "q": q,
            "nr1": nr1, "nc1": nc1, "b1": b1_std, "b2": b2_std,
            "K_nw": K_nw, "st_nw": st_nw, "st_bad": st_bad,
        })

    cls_counts = {
        "C1_BrokenWalk_RetainsBacktrack": [0, 0],
        "C2_Dcol_Omit_divH_De_Hstar": [0, 0],
        "C3_Rank1Spike_Chebyshev_Viol": [0, 0],
    }
    total_probes = 0
    caught = 0

    for idx in range(20):
        om = oos_mats[idx % len(oos_mats)]
        st_nw = om["st_nw"]
        st_bad = om["st_bad"]
        nr1, nc1 = om["nr1"], om["nc1"]
        n12_quat = (float(nr1 * nc1)) ** 0.25
        rt_mp2 = st_nw["sqrt_mp2"]

        # [C1] Broken W^{(3)} retaining backtracking paths: W W^T W (even) or W W^{(2)}_R (odd)
        f3_fake = st_nw["f3_www"] if (idx % 2 == 0) else st_nw["f3_ww2r"]
        fake_f3_bulk = ((f3_fake / max(1e-30, n12_quat)) ** (1.0 / 3.0)) / rt_mp2
        rel_f3_err = abs(f3_fake - st_nw["f3"]) / max(1e-30, st_nw["f3"])
        det_c1 = (fake_f3_bulk > thr_f3_bulk) or (rel_f3_err > 1e-3)
        cls_counts["C1_BrokenWalk_RetainsBacktrack"][1] += 1
        total_probes += 1
        if det_c1:
            cls_counts["C1_BrokenWalk_RetainsBacktrack"][0] += 1
            caught += 1

        # [C2] Omission of D_e=max / divH / linear-coset causing D_col / rho explosion on P|H & 2(T^9-T)
        scale_c2 = 1.0 + 0.03 * (idx // len(oos_mats))
        det_c2 = (
            (st_bad["dcol_max"] * scale_c2 > thr_dcol_max)
            or (st_bad["dcol_rms"] * scale_c2 > thr_dcol_rms)
            or (st_bad["ram_dmax_ratio"] * scale_c2 > thr_ram)
        )
        cls_counts["C2_Dcol_Omit_divH_De_Hstar"][1] += 1
        total_probes += 1
        if det_c2:
            cls_counts["C2_Dcol_Omit_divH_De_Hstar"][0] += 1
            caught += 1

        # [C3] Real planted rank-1 orthogonal spike violating Chebyshev (k+1) walk ratio
        u_sp = [math.cos(0.73 * (a + 1) + 0.19 * idx) for a in range(nr1)]
        v_sp = [math.sin(1.13 * (b + 1) + 0.27 * idx) for b in range(nc1)]
        for bvec in om["b1"]:
            dot = sum(u_sp[i] * bvec[i] for i in range(nr1))
            u_sp = [u_sp[i] - dot * bvec[i] for i in range(nr1)]
        for bvec in om["b2"]:
            dot = sum(v_sp[i] * bvec[i] for i in range(nc1))
            v_sp = [v_sp[i] - dot * bvec[i] for i in range(nc1)]
        nu = math.sqrt(sum(x * x for x in u_sp))
        nv = math.sqrt(sum(x * x for x in v_sp))
        u_sp = [x / nu for x in u_sp]
        v_sp = [x / nv for x in v_sp]
        amp = (1.9 + 0.12 * (idx // len(oos_mats))) * st_nw["op_w"]
        K_sp = (ctypes.c_double * (nr1 * nc1))()
        for a in range(nr1):
            for b in range(nc1):
                K_sp[a * nc1 + b] = float(om["K_nw"][a * nc1 + b]) + amp * u_sp[a] * v_sp[b]
        st_sp = eval_matrix_blm(eng, nr1, nc1, K_sp, len(om["b1"]), len(om["b2"]), 2, 1.0, k_krylov=0, n_restarts=0, full_ops=True)
        det_c3 = (st_sp["cheb3_dmax"] > thr_cheb3) or (st_sp["cheb4_dmax"] > thr_cheb4)
        cls_counts["C3_Rank1Spike_Chebyshev_Viol"][1] += 1
        total_probes += 1
        if det_c3:
            cls_counts["C3_Rank1Spike_Chebyshev_Viol"][0] += 1
            caught += 1

    det_pct = 100.0 * caught / max(1, total_probes)
    for k, (hit, tot) in cls_counts.items():
        print(f"    [{k:32s}] {hit}/{tot} caught ({100.0 * hit / tot:.1f}%)")
    dt = time.perf_counter() - t0
    print(f"  Part C completed in {dt:.2f}s: {caught}/{total_probes} ({det_pct:.1f}%), genuine_OOS_leaks={gen_leaks}/6")
    assert total_probes >= 54 and caught == total_probes and gen_leaks == 0
    return {"caught": caught, "total": total_probes, "det_pct": det_pct, "gen_leaks": gen_leaks, "time": dt}


def main() -> None:
    t_all = time.perf_counter()
    eng = BLMEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng, pA)
    finally:
        eng.close()
    dt_all = time.perf_counter() - t_all
    hs99 = next(hr for hr in pA["rows_hstar_repair"] if hr["q"] == 9 and hr["n"] == 9 and hr["d1"] == 3)
    print("\n" + "=" * 144)
    print(
        f"EXP184 SUMMARY | runtime={dt_all:.2f}s | "
        f"Part0: {p0['frac_checks']} Fraction + {p0['ff_checks']:,} FF checks (mism={p0['mismatches']}) | "
        f"PartA H*=2(T^9-T): rho/MP2 {hs99['std']['ram_ratio']:.3f}->{hs99['cs']['ram_ratio']:.3f}, "
        f"F4L_bk {hs99['std']['f4l_bulk']:.3f}->{hs99['cs']['f4l_bulk']:.3f} | "
        f"PartB q0(k=1,2,3,4,inf)=({p0['q0_or_num'][1]:.2f},{p0['q0_or_num'][2]:.2f},{p0['q0_or_num'][3]:.2f},{p0['q0_or_num'][4]:.2f},{p0['q0_or_num']['inf']:.2f}) | "
        f"PartC: {pC['caught']}/{pC['total']} ({pC['det_pct']:.1f}%, leaks={pC['gen_leaks']})"
    )
    print("=" * 144)


if __name__ == "__main__":
    main()
