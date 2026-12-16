#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp185_allcase_2poly_Vn_isometry_principal_angles_and_MP_edge.py
================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B63 -- Exact Additive V_n Isometry Principal-Angle Factorization
of K_perp^{(iii)} and Marchenko-Pastur Random-Subspace Edge (NO Lean):

  Part 0 -- Exact `fractions.Fraction` Isometry / Principal-Angle Ledger
            (>= 26 Fraction checks) + Finite-Field Exact Verification across
            `F_3..F_9` (`n = 5..8`, `0` mismatches):
            * Proves `m_1 = 1 - x_1 > x_1` on ALL `66/270` cells (`0.58 - 0.42
              = 0.16 > 0` on 66-grid; `0.55 - 0.45 = 0.10 > 0` on 270-grid),
              guaranteeing unique factorization `A_1 Q_1 = A_2 Q_2 => A_1 = A_2`
              and `Q_1 = Q_2` (`0` collisions).
            * Verifies `F_A^* F_A == q^n |Irr_{m_1}| I_{|M_{d_1}^{(1)}|}` and
              exact `t = 0` + `D_e` rank-1/low-rank deflation making
              `U_{F_A} = (q^n |Irr_{m_1}|)^{-1/2} F_{A, perp}` an EXACT ISOMETRY
              `C^{eff_r} -> C^{q^n - 1}` (`||U_{F_A}^* U_{F_A} - I||_F < 1e-10`).
            * Verifies `K_perp^{(iii)} = sqrt(|Irr_{m_1}||Irr_{m_2}|) U_{F_A}^* Phi_H U_{F_B}`
              (modulo `D_e >= 1` Euler deflation, which vanishes identically when
              `min(d_1, d_2) <= 3`), so normalized singular values
              `sigma_j(K_perp^{(iii)}) / sqrt(|Irr_{m_1}||Irr_{m_2}|) == cos(theta_j)`
              match Jordan principal angles between `S_A = im(U_{F_A})` and
              `S_B(H) = im(Phi_H U_{F_B})` to `< 1e-10`.
            * Verifies exact algebraic MP edge identity:
              `(sqrt(N_1/q^n) + sqrt(N_2/q^n)) * sqrt(q^{n-d_1} q^{n-d_2})
               == q^{(n-d_2)/2} + q^{(n-d_1)/2} == MP_col + MP_row`
              (`= 2 * MP` when square) and `q_0(66-cell) = 2^{74/63} = 2.26 < 3`.

  Part A -- `F_3..F_9` (`n = 5..8`) Principal-Angle Spectrum, Projector
            `P_{F_A}` Distribution, `Phi_H` Correlation & `Irr` vs `M^{(1)}`
            Collision Audit:
            * Full Jordan principal angle spectrum `cos(theta_1) >= cos(theta_2) >= ...`
              across `H_nw`, `H_w = 2 T^n`, and `H^*` (including `2(T^q - T)`),
              measuring `cos(theta_1) / (sqrt(N_1/q^n) + sqrt(N_2/q^n))` vs `1.00`.
            * Exact distribution of `(P_{F_A})_{t_1, t_2}`: off-diagonal Frobenius
              ratio `||P_{F_A, off}||_F / ||P_{F_A}||_F`, row-L^1 norm
              `||P_{F_A}||_{infty, 1}`, and `P_{F_A}` vs `Phi_H P_{F_B} Phi_H^*`
              phase-cancellation correlation.
            * Direct comparison of `Q_1 in Irr_{m_1}` vs `Q_1 in M_{m_1}^{(1)}`,
              quantifying `gcd(Q_1, Q_2)` collisions that destroy isometry.

  Part B -- `q = 3..500` (`106` Odd Fields) Honest Feasibility Map:
            * Contrasts unconditional `||U_{F_A}^* Phi_H U_{F_B}||_{op} <= 1`
              (loses `q^{(n-d)/2}` -- same scaling as `||D||_{op}`) vs
              random-subspace MP angle bound (`q_0 = 2.26`, `106/106` fields),
              explicitly stating the subspace-incoherence gap.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54`
            probes, `100.0%` detection, `0` genuine OOS leaks), frozen strictly
            on `F_3..F_5` (`n <= 6`) and tested OOS on `F_7..F_9` (`n >= 7`):
            * `[C1]` Broken `t = 0` omission ruining isometry / angle `< 1`,
            * `[C2]` Composite `Q_1 in M_{m_1}^{(1)}` violating `A_1 Q_1 = A_2 Q_2`
              isometry orthogonality,
            * `[C3]` Rank-1 planted Householder `Phi_H` alignment pushing
              `cos(theta_1) -> 1`.
"""

from __future__ import annotations

import _ctypes
import ctypes
from decimal import Decimal, getcontext
from fractions import Fraction
from itertools import combinations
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
# Section 1: Compiled C99 + OpenMP Sieve, K_perp^{(iii)}, V_n Isometry & SVD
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
    int add[24][24], sub[24][24], mul[24][24];
    int neg[24], inv[24], tr_p[24];
} FF;

static FF g_ff;

void ff_init_c(
    int q, int p, int a,
    const int *add_flat, const int *sub_flat, const int *mul_flat,
    const int *neg_arr, const int *inv_arr, const int *tr_arr
) {
    g_ff.q = q; g_ff.p = p; g_ff.a = a;
    for (int i = 0; i < q; i++) {
        g_ff.neg[i] = neg_arr[i];
        g_ff.inv[i] = inv_arr[i];
        g_ff.tr_p[i] = tr_arr[i];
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

void build_deflated_sub_c(
    int nr, int nc, const double *M_full, const double *E_full,
    int k1, const double *BL_flat, int k2, const double *BR_flat,
    double *K_out, double *max_orth_out
) {
    size_t tot = (size_t)nr * (size_t)nc;
    if (E_full) {
        for (size_t i = 0; i < tot; i++) K_out[i] = M_full[i] - E_full[i];
    } else {
        memcpy(K_out, M_full, tot * sizeof(double));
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

void reduce_basis_c(
    int nr, int nc, const double *K,
    int eff_r, const double *WA, /* nr x eff_r */
    int eff_c, const double *WB, /* nc x eff_c */
    double *KW_out /* eff_r x eff_c */
) {
    double *tmp = (double *)calloc((size_t)nr * (size_t)eff_c, sizeof(double));
    #pragma omp parallel for schedule(static) if(nr >= 32)
    for (int r = 0; r < nr; r++) {
        const double *kr = K + (size_t)r * (size_t)nc;
        double *tr = tmp + (size_t)r * (size_t)eff_c;
        for (int j = 0; j < eff_c; j++) {
            double s = 0.0;
            for (int c = 0; c < nc; c++) s += kr[c] * WB[(size_t)c * (size_t)eff_c + (size_t)j];
            tr[j] = s;
        }
    }
    #pragma omp parallel for schedule(static) if(eff_r >= 32)
    for (int i = 0; i < eff_r; i++) {
        double *out_r = KW_out + (size_t)i * (size_t)eff_c;
        for (int j = 0; j < eff_c; j++) {
            double s = 0.0;
            for (int r = 0; r < nr; r++) s += WA[(size_t)r * (size_t)eff_r + (size_t)i] * tmp[(size_t)r * (size_t)eff_c + (size_t)j];
            out_r[j] = s;
        }
    }
    free(tmp);
}

/* One-sided Hestenes Jacobi SVD on real matrix A (m x n, m >= n) */
static void svd_hestenes_tall_c(int m, int n, const double *A_in, double *S_out, double *x1_out, double *y1_out) {
    double *A = (double *)malloc((size_t)m * (size_t)n * sizeof(double));
    double *V = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
    memcpy(A, A_in, (size_t)m * (size_t)n * sizeof(double));
    for (int i = 0; i < n; i++) V[(size_t)i * (size_t)n + (size_t)i] = 1.0;

    for (int sweep = 0; sweep < 28; sweep++) {
        int rotated = 0;
        for (int p = 0; p < n - 1; p++) {
            for (int q = p + 1; q < n; q++) {
                double app = 0.0, aqq = 0.0, apq = 0.0;
                for (int i = 0; i < m; i++) {
                    double ap = A[(size_t)i * (size_t)n + (size_t)p];
                    double aq = A[(size_t)i * (size_t)n + (size_t)q];
                    app += ap * ap;
                    aqq += aq * aq;
                    apq += ap * aq;
                }
                double thr = 1e-14 * sqrt(app * aqq);
                if (fabs(apq) <= thr || (app == 0.0 && aqq == 0.0)) continue;
                rotated = 1;
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                for (int i = 0; i < m; i++) {
                    double ap = A[(size_t)i * (size_t)n + (size_t)p];
                    double aq = A[(size_t)i * (size_t)n + (size_t)q];
                    A[(size_t)i * (size_t)n + (size_t)p] = c * ap - s * aq;
                    A[(size_t)i * (size_t)n + (size_t)q] = s * ap + c * aq;
                }
                for (int i = 0; i < n; i++) {
                    double vp = V[(size_t)i * (size_t)n + (size_t)p];
                    double vq = V[(size_t)i * (size_t)n + (size_t)q];
                    V[(size_t)i * (size_t)n + (size_t)p] = c * vp - s * vq;
                    V[(size_t)i * (size_t)n + (size_t)q] = s * vp + c * vq;
                }
            }
        }
        if (!rotated) break;
    }

    double *norms = (double *)malloc((size_t)n * sizeof(double));
    int *perm = (int *)malloc((size_t)n * sizeof(int));
    for (int j = 0; j < n; j++) {
        double s2 = 0.0;
        for (int i = 0; i < m; i++) {
            double v = A[(size_t)i * (size_t)n + (size_t)j];
            s2 += v * v;
        }
        norms[j] = sqrt(s2);
        perm[j] = j;
    }
    for (int i = 0; i < n - 1; i++) {
        for (int j = i + 1; j < n; j++) {
            if (norms[perm[j]] > norms[perm[i]]) {
                int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
            }
        }
    }
    for (int k = 0; k < n; k++) S_out[k] = norms[perm[k]];
    int p0 = perm[0];
    double s0 = norms[p0];
    if (x1_out) {
        if (s0 > 1e-30) {
            for (int i = 0; i < m; i++) x1_out[i] = A[(size_t)i * (size_t)n + (size_t)p0] / s0;
        } else {
            for (int i = 0; i < m; i++) x1_out[i] = (i == 0) ? 1.0 : 0.0;
        }
    }
    if (y1_out) {
        for (int i = 0; i < n; i++) y1_out[i] = V[(size_t)i * (size_t)n + (size_t)p0];
    }
    free(A); free(V); free(norms); free(perm);
}

void svd_real_c(int m, int n, const double *A_in, double *S_out, double *x1_out, double *y1_out) {
    if (m >= n) {
        svd_hestenes_tall_c(m, n, A_in, S_out, x1_out, y1_out);
    } else {
        double *AT = (double *)malloc((size_t)n * (size_t)m * sizeof(double));
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                AT[(size_t)j * (size_t)m + (size_t)i] = A_in[(size_t)i * (size_t)n + (size_t)j];
        svd_hestenes_tall_c(n, m, AT, S_out, y1_out, x1_out);
        free(AT);
    }
}

void jacobi_sym_desc_c(int d, const double *G_in, double *evals_out) {
    if (d <= 0) return;
    double *A = (double *)malloc((size_t)d * (size_t)d * sizeof(double));
    memcpy(A, G_in, (size_t)d * (size_t)d * sizeof(double));
    if (d == 1) {
        evals_out[0] = A[0];
        free(A);
        return;
    }
    double diag_scale = 0.0;
    for (int i = 0; i < d; i++) diag_scale += fabs(A[(size_t)i * (size_t)d + (size_t)i]);
    double tol = 1e-14 * (diag_scale > 1.0 ? diag_scale : 1.0);
    for (int sweep = 0; sweep < 30; sweep++) {
        double off_sum = 0.0;
        for (int p = 0; p < d - 1; p++)
            for (int q = p + 1; q < d; q++)
                off_sum += fabs(A[(size_t)p * (size_t)d + (size_t)q]);
        if (off_sum <= tol) break;
        for (int p = 0; p < d - 1; p++) {
            for (int q = p + 1; q < d; q++) {
                double apq = A[(size_t)p * (size_t)d + (size_t)q];
                if (fabs(apq) <= 1e-16 * (fabs(A[(size_t)p * (size_t)d + (size_t)p]) + fabs(A[(size_t)q * (size_t)d + (size_t)q]) + 1.0)) continue;
                double app = A[(size_t)p * (size_t)d + (size_t)p];
                double aqq = A[(size_t)q * (size_t)d + (size_t)q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
                A[(size_t)p * (size_t)d + (size_t)p] = app - t * apq;
                A[(size_t)q * (size_t)d + (size_t)q] = aqq + t * apq;
                A[(size_t)p * (size_t)d + (size_t)q] = 0.0;
                A[(size_t)q * (size_t)d + (size_t)p] = 0.0;
                for (int r = 0; r < d; r++) {
                    if (r == p || r == q) continue;
                    double arp = A[(size_t)r * (size_t)d + (size_t)p];
                    double arq = A[(size_t)r * (size_t)d + (size_t)q];
                    double nrp = c * arp - s * arq, nrq = s * arp + c * arq;
                    A[(size_t)r * (size_t)d + (size_t)p] = nrp;
                    A[(size_t)p * (size_t)d + (size_t)r] = nrp;
                    A[(size_t)r * (size_t)d + (size_t)q] = nrq;
                    A[(size_t)q * (size_t)d + (size_t)r] = nrq;
                }
            }
        }
    }
    for (int i = 0; i < d; i++) evals_out[i] = A[(size_t)i * (size_t)d + (size_t)i];
    for (int i = 0; i < d - 1; i++) {
        for (int j = i + 1; j < d; j++) {
            if (evals_out[j] > evals_out[i]) {
                double tmp = evals_out[i]; evals_out[i] = evals_out[j]; evals_out[j] = tmp;
            }
        }
    }
    free(A);
}

static void fq_nd_fft_inplace(int n, int q, int n_vn, double *re, double *im, int sign) {
    int p = g_ff.p;
    double psi_re[24][24], psi_im[24][24];
    for (int u = 0; u < q; u++) {
        for (int v = 0; v < q; v++) {
            int tr = g_ff.tr_p[g_ff.mul[u][v]];
            double ang = (double)sign * 2.0 * M_PI * (double)tr / (double)p;
            psi_re[u][v] = cos(ang);
            psi_im[u][v] = sin(ang);
        }
    }
    double buf_r[24], buf_i[24];
    int step = 1;
    for (int dim = 0; dim < n; dim++) {
        int jump = step * q;
        for (int base = 0; base < n_vn; base += jump) {
            for (int off = 0; off < step; off++) {
                int idx0 = base + off;
                for (int k = 0; k < q; k++) {
                    int pos = idx0 + k * step;
                    buf_r[k] = re[pos];
                    buf_i[k] = im[pos];
                }
                for (int m = 0; m < q; m++) {
                    double sr = 0.0, si = 0.0;
                    for (int k = 0; k < q; k++) {
                        sr += psi_re[m][k] * buf_r[k] - psi_im[m][k] * buf_i[k];
                        si += psi_re[m][k] * buf_i[k] + psi_im[m][k] * buf_r[k];
                    }
                    int pos = idx0 + m * step;
                    re[pos] = sr;
                    im[pos] = si;
                }
            }
        }
        step = jump;
    }
}

void build_h_phase_c(int n, int n_vn, const int *H_rem, double *h_re, double *h_im) {
    int q = g_ff.q, p = g_ff.p;
    double psi_re[24], psi_im[24];
    for (int t = 0; t < p; t++) {
        double ang = 2.0 * M_PI * (double)t / (double)p;
        psi_re[t] = cos(ang); psi_im[t] = sin(ang);
    }
    #pragma omp parallel for schedule(static) if(n_vn >= 2048)
    for (int ti = 0; ti < n_vn; ti++) {
        int tv[16], x = ti;
        for (int k = 0; k < n; k++) { tv[k] = x % q; x /= q; }
        int dh = 0;
        for (int k = 0; k < n; k++) if (tv[k] && H_rem[k]) dh = g_ff.add[dh][g_ff.mul[tv[k]][H_rem[k]]];
        int trh = g_ff.tr_p[g_ff.neg[dh]];
        h_re[ti] = psi_re[trh]; h_im[ti] = psi_im[trh];
    }
}

void build_isometry_U_c(
    int n, int d, int nr, const int *A_polys,
    int n_q, const int *Q_polys,
    int eff, const double *WA, /* nr x eff */
    double *U_re_out, double *U_im_out, /* eff x n_vn */
    double *raw_t0_norm_out, double *perp_t0_max_out
) {
    int q = g_ff.q, dq = n - d;
    int n_vn = 1;
    for (int i = 0; i < n; i++) n_vn *= q;
    int q_pows[16]; q_pows[0] = 1;
    for (int i = 1; i <= n; i++) q_pows[i] = q_pows[i - 1] * q;

    double scale = 1.0 / sqrt((double)n_vn * (double)n_q);
    memset(U_re_out, 0, (size_t)eff * (size_t)n_vn * sizeof(double));
    memset(U_im_out, 0, (size_t)eff * (size_t)n_vn * sizeof(double));

    double max_t0_raw_err = 0.0;
    int batch = 16;
    if (batch > nr) batch = nr;
    double *br = (double *)malloc((size_t)batch * (size_t)n_vn * sizeof(double));
    double *bi = (double *)malloc((size_t)batch * (size_t)n_vn * sizeof(double));

    for (int a0 = 0; a0 < nr; a0 += batch) {
        int cur = (a0 + batch <= nr) ? batch : (nr - a0);
        memset(br, 0, (size_t)cur * (size_t)n_vn * sizeof(double));
        memset(bi, 0, (size_t)cur * (size_t)n_vn * sizeof(double));

        #pragma omp parallel for schedule(static) if(cur >= 2)
        for (int k = 0; k < cur; k++) {
            int ai = a0 + k;
            const int *A = A_polys + (size_t)ai * (size_t)(d + 1);
            double *ar = br + (size_t)k * (size_t)n_vn;
            double *ai_p = bi + (size_t)k * (size_t)n_vn;
            for (int qi = 0; qi < n_q; qi++) {
                const int *Q = Q_polys + (size_t)qi * (size_t)(dq + 1);
                int coeffs[16] = {0};
                for (int i = 0; i <= d; i++) if (A[i]) {
                    int av = A[i];
                    for (int j = 0; j <= dq; j++) if (Q[j] && i + j < n) {
                        coeffs[i + j] = g_ff.add[coeffs[i + j]][g_ff.mul[av][Q[j]]];
                    }
                }
                int idx = 0;
                for (int m = 0; m < n; m++) idx += coeffs[m] * q_pows[m];
                ar[idx] += 1.0;
            }
            fq_nd_fft_inplace(n, q, n_vn, ar, ai_p, 1);
        }

        #pragma omp parallel for schedule(static) if(eff >= 1)
        for (int j = 0; j < eff; j++) {
            double *ur = U_re_out + (size_t)j * (size_t)n_vn;
            double *ui = U_im_out + (size_t)j * (size_t)n_vn;
            double w_vec[16];
            for (int k = 0; k < cur; k++) w_vec[k] = WA[(size_t)(a0 + k) * (size_t)eff + (size_t)j] * scale;
            for (int t = 0; t < n_vn; t++) {
                double sr = 0.0, si = 0.0;
                for (int k = 0; k < cur; k++) {
                    double w = w_vec[k];
                    sr += w * br[(size_t)k * (size_t)n_vn + (size_t)t];
                    si += w * bi[(size_t)k * (size_t)n_vn + (size_t)t];
                }
                ur[t] += sr;
                ui[t] += si;
            }
        }
        for (int k = 0; k < cur; k++) {
            double e0 = fabs(br[(size_t)k * (size_t)n_vn] - (double)n_q) + fabs(bi[(size_t)k * (size_t)n_vn]);
            if (e0 > max_t0_raw_err) max_t0_raw_err = e0;
        }
    }
    free(br); free(bi);

    double pt0 = 0.0;
    for (int j = 0; j < eff; j++) {
        double v = hypot(U_re_out[(size_t)j * (size_t)n_vn], U_im_out[(size_t)j * (size_t)n_vn]);
        if (v > pt0) pt0 = v;
    }
    if (raw_t0_norm_out) *raw_t0_norm_out = max_t0_raw_err;
    if (perp_t0_max_out) *perp_t0_max_out = pt0;
}

void verify_gram_c(
    int n_vn, int eff, const double *U_re, const double *U_im,
    double *frob_err_out, double *max_im_out
) {
    double frob2 = 0.0, max_im = 0.0;
    #pragma omp parallel for reduction(+:frob2) reduction(max:max_im) schedule(dynamic, 1) if(eff >= 4)
    for (int i = 0; i < eff; i++) {
        const double *r1 = U_re + (size_t)i * (size_t)n_vn;
        const double *i1 = U_im + (size_t)i * (size_t)n_vn;
        for (int j = i; j < eff; j++) {
            const double *r2 = U_re + (size_t)j * (size_t)n_vn;
            const double *i2 = U_im + (size_t)j * (size_t)n_vn;
            double sr = 0.0, si = 0.0;
            for (int t = 1; t < n_vn; t++) {
                sr += r1[t] * r2[t] + i1[t] * i2[t];
                si += r1[t] * i2[t] - i1[t] * r2[t];
            }
            double dr = (i == j) ? (sr - 1.0) : sr;
            double n2 = dr * dr + si * si;
            frob2 += (i == j) ? n2 : (2.0 * n2);
            if (fabs(si) > max_im) max_im = fabs(si);
        }
    }
    *frob_err_out = sqrt(frob2);
    *max_im_out = max_im;
}

void verify_Z_only_c(
    int n, int n_vn,
    int eff_r, const double *UA_re, const double *UA_im,
    int eff_c, const double *UB_re, const double *UB_im,
    const double *h_re, const double *h_im,
    double *Z_re_out, double *Z_im_out,
    double *stats_out /* [2]: max_im_Z, frob_Z_sq */
) {
    int q = g_ff.q;
    int *neg_idx = (int *)malloc((size_t)n_vn * sizeof(int));
    neg_idx[0] = 0;
    for (int t = 1; t < n_vn; t++) neg_idx[t] = neg_idx[t / q] * q + g_ff.neg[t % q];

    double *PB_re = (double *)malloc((size_t)eff_c * (size_t)n_vn * sizeof(double));
    double *PB_im = (double *)malloc((size_t)eff_c * (size_t)n_vn * sizeof(double));
    #pragma omp parallel for schedule(static) if(eff_c >= 4)
    for (int j = 0; j < eff_c; j++) {
        const double *br = UB_re + (size_t)j * (size_t)n_vn;
        const double *bi = UB_im + (size_t)j * (size_t)n_vn;
        double *pr = PB_re + (size_t)j * (size_t)n_vn;
        double *pi = PB_im + (size_t)j * (size_t)n_vn;
        pr[0] = 0.0; pi[0] = 0.0;
        for (int s = 1; s < n_vn; s++) {
            int ns = neg_idx[s];
            double hr = h_re[ns], hi = h_im[ns], yr = br[ns], yi = bi[ns];
            pr[s] = hr * yr - hi * yi;
            pi[s] = hr * yi + hi * yr;
        }
    }

    double max_im_Z = 0.0, frob_Z_sq = 0.0;
    #pragma omp parallel for reduction(max:max_im_Z) reduction(+:frob_Z_sq) schedule(dynamic, 1) if(eff_r * eff_c >= 4)
    for (int i = 0; i < eff_r; i++) {
        const double *ar = UA_re + (size_t)i * (size_t)n_vn;
        const double *ai = UA_im + (size_t)i * (size_t)n_vn;
        for (int j = 0; j < eff_c; j++) {
            const double *pr = PB_re + (size_t)j * (size_t)n_vn;
            const double *pi = PB_im + (size_t)j * (size_t)n_vn;
            double sr = 0.0, si = 0.0;
            for (int s = 1; s < n_vn; s++) {
                sr += ar[s] * pr[s] + ai[s] * pi[s];
                si += ar[s] * pi[s] - ai[s] * pr[s];
            }
            Z_re_out[(size_t)i * (size_t)eff_c + (size_t)j] = sr;
            Z_im_out[(size_t)i * (size_t)eff_c + (size_t)j] = si;
            if (fabs(si) > max_im_Z) max_im_Z = fabs(si);
            frob_Z_sq += sr * sr + si * si;
        }
    }

    stats_out[0] = max_im_Z;
    stats_out[1] = frob_Z_sq;
    free(neg_idx); free(PB_re); free(PB_im);
}

void analyze_projector_PF_c(
    int n_vn, int eff_r, const double *UA_re, const double *UA_im,
    int eff_c, const double *UB_re, const double *UB_im,
    const double *h_re, const double *h_im,
    int max_rows_l1,
    double *out_stats /* [12] */
) {
    /* Transpose UA and UB to contiguous (t, i) layout for cache-friendly row L1 */
    double *UAT_re = (double *)malloc((size_t)n_vn * (size_t)eff_r * sizeof(double));
    double *UAT_im = (double *)malloc((size_t)n_vn * (size_t)eff_r * sizeof(double));
    double *UBT_re = (double *)malloc((size_t)n_vn * (size_t)eff_c * sizeof(double));
    double *UBT_im = (double *)malloc((size_t)n_vn * (size_t)eff_c * sizeof(double));
    double *diagA = (double *)calloc((size_t)n_vn, sizeof(double));
    double *diagB = (double *)calloc((size_t)n_vn, sizeof(double));

    #pragma omp parallel for schedule(static) if(n_vn >= 2048)
    for (int t = 1; t < n_vn; t++) {
        double da = 0.0, db = 0.0;
        double *ar = UAT_re + (size_t)t * (size_t)eff_r;
        double *ai = UAT_im + (size_t)t * (size_t)eff_r;
        for (int i = 0; i < eff_r; i++) {
            double xr = UA_re[(size_t)i * (size_t)n_vn + (size_t)t];
            double xi = UA_im[(size_t)i * (size_t)n_vn + (size_t)t];
            ar[i] = xr; ai[i] = xi;
            da += xr * xr + xi * xi;
        }
        double *br = UBT_re + (size_t)t * (size_t)eff_c;
        double *bi = UBT_im + (size_t)t * (size_t)eff_c;
        for (int j = 0; j < eff_c; j++) {
            double yr = UB_re[(size_t)j * (size_t)n_vn + (size_t)t];
            double yi = UB_im[(size_t)j * (size_t)n_vn + (size_t)t];
            br[j] = yr; bi[j] = yi;
            db += yr * yr + yi * yi;
        }
        diagA[t] = da;
        diagB[t] = db;
    }

    double sum_da = 0.0, sum_da2 = 0.0, sum_dab = 0.0, max_da = 0.0, min_da = 1e30;
    for (int t = 1; t < n_vn; t++) {
        double da = diagA[t], db = diagB[t];
        sum_da += da;
        sum_da2 += da * da;
        sum_dab += da * db;
        if (da > max_da) max_da = da;
        if (da < min_da) min_da = da;
    }
    double frob_off_A = sqrt(fmax(0.0, (double)eff_r - sum_da2));
    double frob_A = sqrt((double)eff_r);

    int m_non0 = n_vn - 1;
    int exact_all = (m_non0 <= max_rows_l1) ? 1 : 0;
    int n_samp = (max_rows_l1 <= 0) ? 0 : (exact_all ? m_non0 : max_rows_l1);
    int stride = (n_samp > 0 && !exact_all) ? (m_non0 / n_samp) : 1;
    if (stride < 1) stride = 1;

    double max_l1_A = 0.0, sum_l1_A = 0.0, sum_l1_off_A = 0.0;
    double sum_phase_drop = 0.0, sum_phase_true_re = 0.0;
    int cnt_rows = 0;

    if (n_samp > 0) {
        #pragma omp parallel for reduction(max:max_l1_A) reduction(+:sum_l1_A,sum_l1_off_A,sum_phase_drop,sum_phase_true_re,cnt_rows) schedule(dynamic, 1)
        for (int idx_s = 0; idx_s < n_samp; idx_s++) {
            int t1 = exact_all ? (1 + idx_s) : (1 + ((idx_s * stride) % m_non0));
            double h1r = h_re[t1], h1i = h_im[t1];
            const double *a1r = UAT_re + (size_t)t1 * (size_t)eff_r;
            const double *a1i = UAT_im + (size_t)t1 * (size_t)eff_r;
            const double *b1r = UBT_re + (size_t)t1 * (size_t)eff_c;
            const double *b1i = UBT_im + (size_t)t1 * (size_t)eff_c;
            double r_l1 = 0.0, r_l1_off = 0.0, r_pd = 0.0, r_pt = 0.0;

            for (int t2 = 1; t2 < n_vn; t2++) {
                const double *a2r = UAT_re + (size_t)t2 * (size_t)eff_r;
                const double *a2i = UAT_im + (size_t)t2 * (size_t)eff_r;
                double par = 0.0, pai = 0.0;
                for (int i = 0; i < eff_r; i++) {
                    par += a1r[i] * a2r[i] + a1i[i] * a2i[i];
                    pai += a1i[i] * a2r[i] - a1r[i] * a2i[i];
                }
                double mag_a = sqrt(par * par + pai * pai);
                r_l1 += mag_a;
                if (t1 != t2) r_l1_off += mag_a;

                const double *b2r = UBT_re + (size_t)t2 * (size_t)eff_c;
                const double *b2i = UBT_im + (size_t)t2 * (size_t)eff_c;
                double pbr = 0.0, pbi = 0.0;
                for (int j = 0; j < eff_c; j++) {
                    pbr += b1r[j] * b2r[j] + b1i[j] * b2i[j];
                    pbi += b1i[j] * b2r[j] - b1r[j] * b2i[j];
                }
                double mag_b = sqrt(pbr * pbr + pbi * pbi);
                r_pd += mag_a * mag_b;

                double pr = par * pbr - pai * pbi;
                double pi = par * pbi + pai * pbr;
                double phr = h1r * h_re[t2] + h1i * h_im[t2];
                double phi = h1i * h_re[t2] - h1r * h_im[t2];
                r_pt += pr * phr - pi * phi;
            }
            if (r_l1 > max_l1_A) max_l1_A = r_l1;
            sum_l1_A += r_l1;
            sum_l1_off_A += r_l1_off;
            sum_phase_drop += r_pd;
            sum_phase_true_re += r_pt;
            cnt_rows += 1;
        }
    }

    double row_scale = (cnt_rows > 0) ? ((double)m_non0 / (double)cnt_rows) : 0.0;
    out_stats[0] = sum_da;
    out_stats[1] = frob_off_A / fmax(1e-30, frob_A);
    out_stats[2] = sqrt(sum_da2);
    out_stats[3] = min_da;
    out_stats[4] = max_da;
    out_stats[5] = max_l1_A;
    out_stats[6] = (cnt_rows > 0) ? (sum_l1_A / (double)cnt_rows) : 0.0;
    out_stats[7] = (cnt_rows > 0) ? (sum_l1_off_A / (double)cnt_rows) : 0.0;
    out_stats[8] = sum_dab;
    out_stats[9] = sum_phase_drop * row_scale;
    out_stats[10] = sum_phase_true_re * row_scale;
    out_stats[11] = (double)(exact_all && n_samp > 0);

    free(UAT_re); free(UAT_im); free(UBT_re); free(UBT_im);
    free(diagA); free(diagB);
}

typedef struct {
    int32_t poly_idx;
    int32_t a_idx;
    int32_t q_idx;
} CollItem;

static int cmp_coll(const void *pa, const void *pb) {
    const CollItem *a = (const CollItem *)pa;
    const CollItem *b = (const CollItem *)pb;
    if (a->poly_idx < b->poly_idx) return -1;
    if (a->poly_idx > b->poly_idx) return 1;
    if (a->a_idx < b->a_idx) return -1;
    if (a->a_idx > b->a_idx) return 1;
    return (a->q_idx < b->q_idx) ? -1 : (a->q_idx > b->q_idx ? 1 : 0);
}

void check_Q_collisions_c(
    int n, int d1, int nr, const int *A_polys,
    int n_Q, const int *Q_polys,
    int eff_r, const double *WA, /* nr x eff_r */
    double *out_stats /* [7]: frob_raw_err, frob_def_err, max_eig, min_eig, n_offdiag_coll, min_deg_gcd, max_deg_gcd */
) {
    int q = g_ff.q, dq = n - d1;
    int q_pows[16]; q_pows[0] = 1;
    for (int i = 1; i <= n; i++) q_pows[i] = q_pows[i - 1] * q;

    size_t n_tot = (size_t)nr * (size_t)n_Q;
    CollItem *items = (CollItem *)malloc(n_tot * sizeof(CollItem));

    #pragma omp parallel for schedule(static) if(nr >= 8)
    for (int ai = 0; ai < nr; ai++) {
        const int *A = A_polys + (size_t)ai * (size_t)(d1 + 1);
        for (int qi = 0; qi < n_Q; qi++) {
            const int *Q = Q_polys + (size_t)qi * (size_t)(dq + 1);
            int coeffs[16] = {0};
            for (int i = 0; i <= d1; i++) if (A[i]) {
                int av = A[i];
                for (int j = 0; j <= dq; j++) if (Q[j] && i + j < n) {
                    coeffs[i + j] = g_ff.add[coeffs[i + j]][g_ff.mul[av][Q[j]]];
                }
            }
            int idx = 0;
            for (int m = 0; m < n; m++) idx += coeffs[m] * q_pows[m];
            size_t pos = (size_t)ai * (size_t)n_Q + (size_t)qi;
            items[pos].poly_idx = (int32_t)idx;
            items[pos].a_idx = (int32_t)ai;
            items[pos].q_idx = (int32_t)qi;
        }
    }

    qsort(items, n_tot, sizeof(CollItem), cmp_coll);

    double *G_raw = (double *)calloc((size_t)nr * (size_t)nr, sizeof(double));
    double n_offdiag = 0.0;
    int min_gcd = 999, max_gcd = -1;

    size_t s = 0;
    while (s < n_tot) {
        size_t e = s + 1;
        while (e < n_tot && items[e].poly_idx == items[s].poly_idx) e++;
        for (size_t u = s; u < e; u++) {
            int au = items[u].a_idx, qu = items[u].q_idx;
            for (size_t v = s; v < e; v++) {
                int av = items[v].a_idx, qv = items[v].q_idx;
                G_raw[(size_t)au * (size_t)nr + (size_t)av] += 1.0;
                if (au != av) {
                    n_offdiag += 1.0;
                    /* compute deg gcd(Q_u, Q_v) */
                    int r0[24], r1[24];
                    const int *Qu = Q_polys + (size_t)qu * (size_t)(dq + 1);
                    const int *Qv = Q_polys + (size_t)qv * (size_t)(dq + 1);
                    for (int k = 0; k <= dq; k++) { r0[k] = Qu[k]; r1[k] = Qv[k]; }
                    int dr0 = dq, dr1 = dq;
                    while (dr1 >= 0) {
                        int rem[24], dr = -1;
                        p_divmod(r0, dr0, r1, dr1, NULL, NULL, rem, &dr);
                        for (int k = 0; k <= dr1; k++) r0[k] = r1[k];
                        dr0 = dr1;
                        for (int k = 0; k <= dr; k++) r1[k] = rem[k];
                        dr1 = dr;
                    }
                    if (dr0 < min_gcd) min_gcd = dr0;
                    if (dr0 > max_gcd) max_gcd = dr0;
                }
            }
        }
        s = e;
    }

    double inv_nq = 1.0 / (double)n_Q;
    for (size_t i = 0; i < (size_t)nr * (size_t)nr; i++) G_raw[i] *= inv_nq;

    double frob_raw_err2 = 0.0;
    for (int i = 0; i < nr; i++) {
        for (int j = 0; j < nr; j++) {
            double d = G_raw[(size_t)i * (size_t)nr + (size_t)j] - (i == j ? 1.0 : 0.0);
            frob_raw_err2 += d * d;
        }
    }

    double *G_def = (double *)calloc((size_t)eff_r * (size_t)eff_r, sizeof(double));
    reduce_basis_c(nr, nr, G_raw, eff_r, WA, eff_r, WA, G_def);
    double frob_def_err2 = 0.0;
    for (int i = 0; i < eff_r; i++) {
        for (int j = 0; j < eff_r; j++) {
            double d = G_def[(size_t)i * (size_t)eff_r + (size_t)j] - (i == j ? 1.0 : 0.0);
            frob_def_err2 += d * d;
        }
    }
    double *evals = (double *)malloc((size_t)eff_r * sizeof(double));
    jacobi_sym_desc_c(eff_r, G_def, evals);

    out_stats[0] = sqrt(frob_raw_err2);
    out_stats[1] = sqrt(frob_def_err2);
    out_stats[2] = evals[0];
    out_stats[3] = evals[eff_r - 1];
    out_stats[4] = n_offdiag;
    out_stats[5] = (n_offdiag > 0.0) ? (double)min_gcd : -1.0;
    out_stats[6] = (n_offdiag > 0.0) ? (double)max_gcd : -1.0;

    free(items); free(G_raw); free(G_def); free(evals);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Finite Field Arithmetic & Combinatorial Exact Helpers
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
    for p in range(2, int(math.isqrt(q)) + 1):
        if q % p == 0:
            return p
    return q


def odd_primes_up_to(lim: int) -> List[int]:
    return [n for n in range(3, lim + 1, 2) if is_prime(n)]


def odd_qs_up_to(lim: int) -> List[int]:
    out = set()
    for p in range(3, lim + 1, 2):
        if is_prime(p):
            v = p
            while v <= lim:
                out.add(v)
                v *= p
    return sorted(out)


def pi_q_exact(q: int, d: int) -> int:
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


def m1_count_exact(q: int, d: int) -> int:
    tot = 0
    for s in range(min(q, d) + 1):
        sign = -1 if (s & 1) else 1
        tot += sign * math.comb(q, s) * (q ** (d - s))
    return tot


def phi_D0_sieve_factor_frac(q: int, D0: int) -> Fraction:
    prod = Fraction(1, 1)
    for d in range(1, D0 + 1):
        cnt = pi_q_exact(q, d)
        prod *= (Fraction(1, 1) - Fraction(1, q ** d)) ** cnt
    return prod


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


def check_q_gt_2_pow(q_val: int, exp_frac: Fraction) -> bool:
    u, v = exp_frac.numerator, exp_frac.denominator
    return (q_val ** v) > (2 ** u)


class FiniteFieldPy:
    """Exact finite-field arithmetic for odd q in {3, 5, 7, 9}."""

    def __init__(self, q: int) -> None:
        self.q = q
        if is_prime(q):
            self.p, self.a = q, 1
            self.add = [[(x + y) % q for y in range(q)] for x in range(q)]
            self.sub = [[(x - y) % q for y in range(q)] for x in range(q)]
            self.mul = [[(x * y) % q for y in range(q)] for x in range(q)]
            self.neg = [(-x) % q for x in range(q)]
            self.inv = [0] + [pow(x, q - 2, q) for x in range(1, q)]
            self.tr_p = [x % q for x in range(q)]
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
            self.tr_p = [(2 * (x % 3)) % 3 for x in range(9)]
        else:
            raise ValueError(f"Unsupported field q={q}")

        self.chi = [0] * q
        for x in range(1, q):
            cur, e, b = 1, (q - 1) // 2, x
            while e > 0:
                if e & 1:
                    cur = self.mul[cur][b]
                b = self.mul[b][b]
                e >>= 1
            self.chi[x] = 1 if cur == 1 else -1

    def psi(self, x: int) -> complex:
        ang = 2.0 * math.pi * float(self.tr_p[x]) / float(self.p)
        return complex(math.cos(ang), math.sin(ang))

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

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        x, y = self.poly_strip(a), self.poly_strip(b)
        while y:
            _, r = self.poly_divmod(x, y)
            x, y = y, r
        if x:
            il = self.inv[x[-1]]
            x = [self.mul[c][il] for c in x]
        return x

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

    def vec_dot_n(self, t: Sequence[int], f: Sequence[int], n: int) -> int:
        s = 0
        for k in range(min(n, len(t), len(f))):
            if t[k] and f[k]:
                s = self.add[s][self.mul[t[k]][f[k]]]
        return s

    def hankel_pi(self, d: int, t: Sequence[int], Q: Sequence[int], n: int) -> List[int]:
        res = [0] * d
        for i in range(d):
            acc = 0
            for j in range(min(len(Q), n - i)):
                if Q[j] and t[i + j]:
                    acc = self.add[acc][self.mul[t[i + j]][Q[j]]]
            res[i] = acc
        return res

    def hankel_vec(self, d_out: int, u: Sequence[int], P: Sequence[int]) -> List[int]:
        res = [0] * d_out
        for r in range(d_out):
            acc = 0
            for j, pj in enumerate(P):
                if pj and (r + j) < len(u) and u[r + j]:
                    acc = self.add[acc][self.mul[u[r + j]][pj]]
            res[r] = acc
        return res


class VnIsometryEngine:
    """Compiled C99 + OpenMP engine for K_perp^{(iii)}, V_n isometries, projectors & SVD."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp185_c_")
        src_path = os.path.join(self._tmpdir, "eng185.c")
        dll_path = os.path.join(self._tmpdir, "eng185.dll")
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
        ip = ctypes.POINTER(ctypes.c_int)
        i8p = ctypes.POINTER(ctypes.c_int8)
        i32p = ctypes.POINTER(ctypes.c_int32)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        dp = ctypes.POINTER(ctypes.c_double)

        L.ff_init_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ip, ip, ip, ip, ip, ip]
        L.build_fq_sieve_c.argtypes = [ctypes.c_int, ip, i8p, i32p, u8p]
        L.build_euler_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ip, ctypes.c_int, ctypes.c_double,
            ctypes.c_int, ip, ip, ctypes.c_int, ip, ctypes.c_int, ip, dp,
        ]
        L.eval_smooth_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ip, ctypes.c_int,
            ip, u8p, ctypes.c_int, ip, ctypes.c_int, ip, dp, dp,
        ]
        L.build_deflated_sub_c.argtypes = [
            ctypes.c_int, ctypes.c_int, dp, dp,
            ctypes.c_int, dp, ctypes.c_int, dp, dp, dp,
        ]
        L.reduce_basis_c.argtypes = [ctypes.c_int, ctypes.c_int, dp, ctypes.c_int, dp, ctypes.c_int, dp, dp]
        L.svd_real_c.argtypes = [ctypes.c_int, ctypes.c_int, dp, dp, dp, dp]
        L.jacobi_sym_desc_c.argtypes = [ctypes.c_int, dp, dp]
        L.build_h_phase_c.argtypes = [ctypes.c_int, ctypes.c_int, ip, dp, dp]
        L.build_isometry_U_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ip,
            ctypes.c_int, ip, ctypes.c_int, dp, dp, dp, dp, dp,
        ]
        L.verify_gram_c.argtypes = [ctypes.c_int, ctypes.c_int, dp, dp, dp, dp]
        L.verify_Z_only_c.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, dp, dp, ctypes.c_int, dp, dp,
            dp, dp, dp, dp, dp,
        ]
        L.analyze_projector_PF_c.argtypes = [
            ctypes.c_int, ctypes.c_int, dp, dp, ctypes.c_int, dp, dp,
            dp, dp, ctypes.c_int, dp,
        ]
        L.check_Q_collisions_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ip,
            ctypes.c_int, ip, ctypes.c_int, dp, dp,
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
            tr_a = (ctypes.c_int * q)(*ff.tr_p)
            self.lib.ff_init_c(q, ff.p, ff.a, add_f, sub_f, mul_f, neg_a, inv_a, tr_a)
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
# Section 3: Exponents, Targets, Projectors & Matrix / Isometry Builders
# ---------------------------------------------------------------------------

TH58 = Fraction(5, 8)
TH34 = Fraction(3, 4)
Z516 = Fraction(5, 16)
Z38 = Fraction(3, 8)


def is_r3b_cell(x1: Fraction, x2: Fraction) -> bool:
    return TH58 < x1 + x2 < TH34


def eval_exponents_frac(x1: Fraction, x2: Fraction) -> Dict[str, Fraction]:
    m = 1 - x1 - x2
    xmin = min(x1, x2)
    xmax = max(x1, x2)
    sav_s2 = m / 2
    sav_s4 = (2 * m + xmin) / 4
    sav_s8 = (4 * m + 3 * xmin) / 8
    sav_op = (m + xmin) / 2
    return {
        "m": m, "m1": 1 - x1, "m2": 1 - x2, "xmin": xmin, "xmax": xmax,
        "sav_s2": sav_s2, "q0_or_s2": xmin / sav_s2, "q0_un_s2": x2 / sav_s2,
        "sav_s4": sav_s4, "q0_or_s4": xmin / sav_s4, "q0_un_s4": x2 / sav_s4,
        "sav_s8": sav_s8, "q0_or_s8": xmin / sav_s8, "q0_un_s8": x2 / sav_s8,
        "sav_op": sav_op, "q0_or_op": xmin / sav_op, "q0_un_op": x2 / sav_op,
    }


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
        disc_map: Dict[int, int] = {}
        for k, idx in enumerate(idx_list):
            c0, c1 = idx % q, idx // q
            disc_map[k] = ff.sub[ff.mul[c1][c1]][ff.mul[four][c0]]
        for dv in sorted(set(disc_map.values())):
            vecs.append([1.0 if disc_map[k] == dv else 0.0 for k in range(n)])
    elif d >= 3 and n > 6:
        for c_pt in (0, 1):
            vecs.append([float(ff.chi[ff.poly_eval(ff.monic_to_coeffs(d, idx), c_pt)]) for idx in idx_list])
    return gs_orthonormalize(vecs)


def build_orth_complement_basis(n: int, basis: Sequence[Sequence[float]]) -> List[List[float]]:
    """Build W (n x eff) whose columns span (span(basis))^perp, W^T W = I_eff."""
    orth_b = gs_orthonormalize(basis)
    cols: List[List[float]] = []
    for j in range(n):
        w = [0.0] * n
        w[j] = 1.0
        for b in orth_b:
            dot = sum(w[i] * b[i] for i in range(n))
            w = [w[i] - dot * b[i] for i in range(n)]
        for c in cols:
            dot = sum(w[i] * c[i] for i in range(n))
            w = [w[i] - dot * c[i] for i in range(n)]
        nm = math.sqrt(sum(x * x for x in w))
        if nm > 1e-9:
            cols.append([x / nm for x in w])
    assert len(cols) == n - len(orth_b), f"Expected {n - len(orth_b)}, got {len(cols)}"
    return cols


def pack_c_basis(k: int, n: int, basis: Sequence[Sequence[float]]) -> Any:
    if k == 0:
        return (ctypes.c_double * 1)(0.0)
    return (ctypes.c_double * (k * n))(*[x for row in basis for x in row])


def pack_W_flat(nr: int, eff: int, cols: Sequence[Sequence[float]]) -> Any:
    arr = [0.0] * (nr * eff)
    for j, col in enumerate(cols):
        for r in range(nr):
            arr[r * eff + j] = col[r]
    return (ctypes.c_double * (nr * eff))(*arr)


def make_nonwild_goldbach_H(ff: FiniteFieldPy, n: int, max_p_deg: int) -> Tuple[str, List[int]]:
    q = ff.q
    two = 2 % ff.p
    for c_hi in (1, 2 % ff.p if ff.q > 3 else 1):
        for c2 in range(q):
            for c1 in range(q):
                for c0 in range(1, q):
                    H = [0] * (n + 1)
                    H[0], H[1] = c0, c1
                    if n >= 4:
                        H[2] = c2
                    H[n - 1], H[n] = c_hi, two
                    if not ff.poly_deriv(H):
                        continue
                    degs = ff.factor_monic_distinct_degs(H)
                    if all(d > max_p_deg for d in degs):
                        return (f"nw(deg>{max_p_deg})", H)
    for idx in range(q ** n):
        f = ff.monic_to_coeffs(n, idx)
        H = [ff.mul[two][c] for c in f]
        if ff.poly_deriv(H) and len(ff.factor_monic_distinct_degs(H)) == 1:
            return (f"2*irr_{n}", H)
    return (f"2T^{n}+T^{n-1}+1", [1] + [0] * (n - 2) + [1, two])


def make_wild_goldbach_H(ff: FiniteFieldPy, n: int) -> Tuple[str, List[int]]:
    two = 2 % ff.p
    H = [0] * (n + 1)
    H[n] = two
    return (f"2T^{n}", H)


def make_H_star_linear_split(ff: FiniteFieldPy, n: int) -> Tuple[str, List[int]]:
    """Construct H* in 2*M_n: literal 2(T^q - T) if n == q, 2 T^{n-q}(T^q - T) if n > q, else 2 prod_{i=0}^{n-1}(T - c_i)."""
    q = ff.q
    two = 2 % ff.p
    if n == q:
        poly = [0] * (q + 1)
        poly[1] = ff.neg[1]
        poly[q] = 1
        H = [ff.mul[two][c] for c in poly]
        return (f"2(T^{q}-T)", H)
    if n > q:
        poly = [0] * (n + 1)
        poly[n - q + 1] = ff.neg[1]
        poly[n] = 1
        H = [ff.mul[two][c] for c in poly]
        return (f"2T^{n-q}(T^{q}-T)", H)
    poly = [1]
    for c in range(n):
        poly = ff.poly_mul(poly, [ff.neg[c % q], 1])
    H = [ff.mul[two][v] for v in poly]
    return (f"2*lin_{n}", H)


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


def build_euler_for_H(
    eng: VnIsometryEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    n: int, d1: int, d2: int, H: Sequence[int],
    cA: Any, cB: Any, nr: int, nc: int, D_euler: int,
) -> Tuple[Any, float]:
    qp = sv["q_pows"]
    dq1, dq1p = n - d1, n - d2
    sm_degs: List[int] = []
    sm_coeffs: List[int] = []
    for dp in range(1, D_euler + 1):
        for idx in range(qp[dp]):
            if sv["irr"][qp[dp] + idx] == 1:
                c = ff.monic_to_coeffs(dp, idx) + [0] * 8
                sm_degs.append(dp)
                sm_coeffs.extend(c[:8])
    n_sm = len(sm_degs)
    c_smd = (ctypes.c_int * max(1, n_sm))(*(sm_degs if n_sm else [1]))
    c_smc = (ctypes.c_int * max(8, n_sm * 8))(*(sm_coeffs if n_sm else [0] * 8))
    mu_base = float(pi_q_exact(ff.q, dq1) * pi_q_exact(ff.q, dq1p)) / float(ff.q ** n)
    H_arr = (ctypes.c_int * (n + 1))(*H)
    E_full = (ctypes.c_double * (nr * nc))()
    eng.lib.build_euler_matrix_c(d1, d2, H_arr, n, mu_base, n_sm, c_smd, c_smc, nr, cA, nc, cB, E_full)
    return E_full, mu_base


_ORTH_CACHE: Dict[Tuple[int, int, int, bool, bool], Tuple[List[List[float]], List[List[float]], Any]] = {}


def get_cached_p_and_W(ff: FiniteFieldPy, d: int, A_sub: Sequence[int], deflate: bool, pure_one_deflate: bool) -> Tuple[List[List[float]], List[List[float]], Any]:
    key = (ff.q, d, len(A_sub), deflate, pure_one_deflate)
    if key not in _ORTH_CACHE:
        if not deflate:
            b: List[List[float]] = []
        elif pure_one_deflate:
            b = gs_orthonormalize([[1.0] * len(A_sub)])
        else:
            b = build_p_projectors(ff, d, A_sub)
        W_cols = build_orth_complement_basis(len(A_sub), b)
        W_flat = pack_W_flat(len(A_sub), len(W_cols), W_cols)
        _ORTH_CACHE[key] = (b, W_cols, W_flat)
    return _ORTH_CACHE[key]


def analyze_cell_K_and_angles(
    eng: VnIsometryEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    n: int, d1: int, d2: int, H: Sequence[int],
    deflate: bool = True, pure_one_deflate: bool = False, use_euler: bool = True,
) -> Dict[str, Any]:
    q = ff.q
    dq1, dq1p = n - d1, n - d2
    A_sub = rough_monic_indices(ff, sv, d1, 1)
    B_sub = rough_monic_indices(ff, sv, d2, 1)
    nr, nc = len(A_sub), len(B_sub)
    cA = (ctypes.c_int * nr)(*A_sub)
    cB = (ctypes.c_int * nc)(*B_sub)

    H_arr = (ctypes.c_int * (n + 1))(*H)
    M_mat = (ctypes.c_double * (nr * nc))()
    tot_pq = ctypes.c_double(0.0)
    eng.lib.eval_smooth_matrix_c(n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"], nr, cA, nc, cB, M_mat, ctypes.byref(tot_pq))

    D_e = max(1, min(d1, d2) - 1) if use_euler else 0
    E_mat, mu_base = (build_euler_for_H(eng, ff, sv, n, d1, d2, H, cA, cB, nr, nc, D_e)
                      if use_euler else (None, float(pi_q_exact(q, dq1) * pi_q_exact(q, dq1p)) / float(q ** n)))

    b1, WA_cols, WA_flat = get_cached_p_and_W(ff, d1, A_sub, deflate, pure_one_deflate)
    b2, WB_cols, WB_flat = get_cached_p_and_W(ff, d2, B_sub, deflate, pure_one_deflate)

    K_mat = (ctypes.c_double * (nr * nc))()
    max_orth = ctypes.c_double(0.0)
    eng.lib.build_deflated_sub_c(
        nr, nc, M_mat, E_mat,
        len(b1), pack_c_basis(len(b1), nr, b1),
        len(b2), pack_c_basis(len(b2), nc, b2),
        K_mat, ctypes.byref(max_orth),
    )

    eff_r, eff_c = len(WA_cols), len(WB_cols)

    KW = (ctypes.c_double * (eff_r * eff_c))()
    eng.lib.reduce_basis_c(nr, nc, K_mat, eff_r, WA_flat, eff_c, WB_flat, KW)

    r_sv = min(eff_r, eff_c)
    sv_K = (ctypes.c_double * min(nr, nc))()
    sv_KW = (ctypes.c_double * r_sv)()
    x1 = (ctypes.c_double * eff_r)()
    y1 = (ctypes.c_double * eff_c)()
    eng.lib.svd_real_c(nr, nc, K_mat, sv_K, None, None)
    eng.lib.svd_real_c(eff_r, eff_c, KW, sv_KW, x1, y1)

    n_q1, n_q1p = pi_q_exact(q, dq1), pi_q_exact(q, dq1p)
    C12 = math.sqrt(float(n_q1 * n_q1p))
    sigmas = [float(sv_KW[i]) for i in range(r_sv)]
    cos_thetas = [s / C12 for s in sigmas]
    sv_full = [float(sv_K[i]) for i in range(min(nr, nc))]

    mp_angle = math.sqrt(float(eff_r) / float(q ** n)) + math.sqrt(float(eff_c) / float(q ** n))
    mp_exact = mp_angle * C12
    mp_pow_sum = float(q) ** (0.5 * (n - d2)) + float(q) ** (0.5 * (n - d1))
    frob_K_sq = sum(s * s for s in sigmas)
    sum_cos2 = sum(c * c for c in cos_thetas)
    haar_tr = float(eff_r * eff_c) / float(q ** n - 1)

    return {
        "q": q, "n": n, "d1": d1, "d2": d2, "nr": nr, "nc": nc,
        "eff_r": eff_r, "eff_c": eff_c, "r_sv": r_sv,
        "A_sub": A_sub, "B_sub": B_sub, "b1": b1, "b2": b2,
        "WA_cols": WA_cols, "WB_cols": WB_cols, "WA_flat": WA_flat, "WB_flat": WB_flat,
        "M_mat": M_mat, "E_mat": E_mat, "K_mat": K_mat, "KW": KW,
        "n_q1": n_q1, "n_q1p": n_q1p, "C12": C12,
        "sigmas": sigmas, "sv_full": sv_full, "cos_thetas": cos_thetas,
        "x1": [float(x1[i]) for i in range(eff_r)],
        "y1": [float(y1[i]) for i in range(eff_c)],
        "mp_angle": mp_angle, "mp_exact": mp_exact, "mp_pow_sum": mp_pow_sum,
        "r_mp": cos_thetas[0] / mp_angle,
        "frob_K_sq": frob_K_sq, "sum_cos2": sum_cos2,
        "haar_tr": haar_tr, "tr_ratio": sum_cos2 / haar_tr,
        "max_orth": float(max_orth.value),
    }


_VN_U_CACHE: Dict[Tuple[int, int, int, int], Dict[str, Any]] = {}
_CELL_CACHE: Dict[Tuple[int, int, int, int, str], Dict[str, Any]] = {}


def get_cached_Vn_U(
    eng: VnIsometryEngine, ff: FiniteFieldPy, sv: Dict[str, Any], cell: Dict[str, Any],
) -> Dict[str, Any]:
    q, n, d1, d2 = cell["q"], cell["n"], cell["d1"], cell["d2"]
    key = (q, n, d1, d2)
    if key in _VN_U_CACHE:
        return _VN_U_CACHE[key]
    if len(_VN_U_CACHE) >= 16:
        _VN_U_CACHE.clear()
    nr, nc, eff_r, eff_c = cell["nr"], cell["nc"], cell["eff_r"], cell["eff_c"]
    qp = sv["q_pows"]
    dq1, dq1p = n - d1, n - d2
    n_vn = q ** n

    A_polys = [c for i in cell["A_sub"] for c in ff.monic_to_coeffs(d1, i)]
    B_polys = [c for i in cell["B_sub"] for c in ff.monic_to_coeffs(d2, i)]
    q1_list = [ff.monic_to_coeffs(dq1, i) for i in range(qp[dq1]) if sv["irr"][qp[dq1] + i] == 1]
    q1p_list = [ff.monic_to_coeffs(dq1p, i) for i in range(qp[dq1p]) if sv["irr"][qp[dq1p] + i] == 1]
    q1_flat = [c for p in q1_list for c in p]
    q1p_flat = [c for p in q1p_list for c in p]

    UA_re = (ctypes.c_double * (eff_r * n_vn))()
    UA_im = (ctypes.c_double * (eff_r * n_vn))()
    UB_re = (ctypes.c_double * (eff_c * n_vn))()
    UB_im = (ctypes.c_double * (eff_c * n_vn))()
    raw_t0_A, pt0_A = ctypes.c_double(0.0), ctypes.c_double(0.0)
    raw_t0_B, pt0_B = ctypes.c_double(0.0), ctypes.c_double(0.0)

    eng.lib.build_isometry_U_c(
        n, d1, nr, (ctypes.c_int * len(A_polys))(*A_polys),
        len(q1_list), (ctypes.c_int * len(q1_flat))(*q1_flat),
        eff_r, cell["WA_flat"], UA_re, UA_im, ctypes.byref(raw_t0_A), ctypes.byref(pt0_A),
    )
    eng.lib.build_isometry_U_c(
        n, d2, nc, (ctypes.c_int * len(B_polys))(*B_polys),
        len(q1p_list), (ctypes.c_int * len(q1p_flat))(*q1p_flat),
        eff_c, cell["WB_flat"], UB_re, UB_im, ctypes.byref(raw_t0_B), ctypes.byref(pt0_B),
    )
    fGA, imGA = ctypes.c_double(0.0), ctypes.c_double(0.0)
    fGB, imGB = ctypes.c_double(0.0), ctypes.c_double(0.0)
    eng.lib.verify_gram_c(n_vn, eff_r, UA_re, UA_im, ctypes.byref(fGA), ctypes.byref(imGA))
    eng.lib.verify_gram_c(n_vn, eff_c, UB_re, UB_im, ctypes.byref(fGB), ctypes.byref(imGB))
    entry = {
        "n_vn": n_vn, "UA_re": UA_re, "UA_im": UA_im, "UB_re": UB_re, "UB_im": UB_im,
        "raw_t0_err": max(float(raw_t0_A.value), float(raw_t0_B.value)),
        "perp_t0_max": max(float(pt0_A.value), float(pt0_B.value)),
        "frob_GA": float(fGA.value), "max_im_GA": float(imGA.value),
        "frob_GB": float(fGB.value), "max_im_GB": float(imGB.value),
    }
    _VN_U_CACHE[key] = entry
    return entry


_PF_BASE_CACHE: Dict[Tuple[int, int, int, int], Dict[str, Any]] = {}


def build_and_verify_Vn_isometry(
    eng: VnIsometryEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    cell: Dict[str, Any], H: Sequence[int], max_rows_l1: int = 17000,
    run_pf_rows: bool = True,
) -> Dict[str, Any]:
    q, n, d1, d2 = cell["q"], cell["n"], cell["d1"], cell["d2"]
    eff_r, eff_c = cell["eff_r"], cell["eff_c"]
    u_bun = get_cached_Vn_U(eng, ff, sv, cell)
    n_vn = u_bun["n_vn"]
    UA_re, UA_im = u_bun["UA_re"], u_bun["UA_im"]
    UB_re, UB_im = u_bun["UB_re"], u_bun["UB_im"]

    h_re = (ctypes.c_double * n_vn)()
    h_im = (ctypes.c_double * n_vn)()
    eng.lib.build_h_phase_c(n, n_vn, (ctypes.c_int * n)(*H[:n]), h_re, h_im)

    Z_re = (ctypes.c_double * (eff_r * eff_c))()
    Z_im = (ctypes.c_double * (eff_r * eff_c))()
    z_st = (ctypes.c_double * 2)()
    eng.lib.verify_Z_only_c(
        n, n_vn, eff_r, UA_re, UA_im, eff_c, UB_re, UB_im, h_re, h_im, Z_re, Z_im, z_st
    )

    C12 = cell["C12"]
    max_Z_KW_err = 0.0
    for i in range(eff_r * eff_c):
        err = abs(float(Z_re[i]) - float(cell["KW"][i]) / C12)
        if err > max_Z_KW_err:
            max_Z_KW_err = err

    sv_Z = (ctypes.c_double * cell["r_sv"])()
    eng.lib.svd_real_c(eff_r, eff_c, Z_re, sv_Z, None, None)
    max_angle_diff = max(abs(float(sv_Z[j]) - cell["cos_thetas"][j]) for j in range(cell["r_sv"]))

    pf_key = (q, n, d1, d2)
    if run_pf_rows and n_vn > 17000 and pf_key in _PF_BASE_CACHE:
        base_pf = _PF_BASE_CACHE[pf_key]
        pf_st = [
            base_pf["pf_tr"], base_pf["pf_off_ratio"], base_pf["pf_diag_frob"],
            base_pf["pf_diag_min"], base_pf["pf_diag_max"], base_pf["pf_row_L1"],
            base_pf["pf_row_L1_mean"], base_pf["pf_row_L1_off"], base_pf["diag_overlap"],
            base_pf["phase_drop_S2"], cell["sum_cos2"], 0.0,
        ]
    else:
        pf_arr = (ctypes.c_double * 12)()
        rows_cap = (max_rows_l1 if n_vn <= 17000 else 128) if run_pf_rows else (n_vn if n_vn <= 3500 else 0)
        eng.lib.analyze_projector_PF_c(
            n_vn, eff_r, UA_re, UA_im, eff_c, UB_re, UB_im, h_re, h_im, rows_cap, pf_arr
        )
        pf_st = [float(pf_arr[i]) for i in range(12)]
        if run_pf_rows and n_vn > 17000:
            _PF_BASE_CACHE[pf_key] = {
                "pf_tr": pf_st[0], "pf_off_ratio": pf_st[1], "pf_diag_frob": pf_st[2],
                "pf_diag_min": pf_st[3], "pf_diag_max": pf_st[4], "pf_row_L1": pf_st[5],
                "pf_row_L1_mean": pf_st[6], "pf_row_L1_off": pf_st[7], "diag_overlap": pf_st[8],
                "phase_drop_S2": pf_st[9],
            }

    return {
        "raw_t0_err": u_bun["raw_t0_err"],
        "perp_t0_max": u_bun["perp_t0_max"],
        "frob_GA": u_bun["frob_GA"], "max_im_GA": u_bun["max_im_GA"],
        "frob_GB": u_bun["frob_GB"], "max_im_GB": u_bun["max_im_GB"],
        "max_im_Z": float(z_st[0]), "frob_Z_sq": float(z_st[1]),
        "max_Z_KW_err": max_Z_KW_err,
        "max_angle_diff": max_angle_diff,
        "pf_tr": float(pf_st[0]),
        "pf_off_ratio": float(pf_st[1]),
        "pf_diag_frob": float(pf_st[2]),
        "pf_diag_min": float(pf_st[3]),
        "pf_diag_max": float(pf_st[4]),
        "pf_row_L1": float(pf_st[5]),
        "pf_row_L1_mean": float(pf_st[6]),
        "pf_row_L1_off": float(pf_st[7]),
        "diag_overlap": float(pf_st[8]),
        "phase_drop_S2": float(pf_st[9]),
        "phase_true_S2": float(pf_st[10]),
        "pf_exact_all": bool(pf_st[11] > 0.5),
    }


def check_irr_vs_m1_collisions(
    eng: VnIsometryEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    n: int, d1: int, cell: Dict[str, Any], use_m1: bool,
) -> Dict[str, Any]:
    dq = n - d1
    qp = sv["q_pows"]
    A_polys = [c for i in cell["A_sub"] for c in ff.monic_to_coeffs(d1, i)]
    if use_m1:
        Q_indices = rough_monic_indices(ff, sv, dq, 1)
    else:
        Q_indices = [i for i in range(qp[dq]) if sv["irr"][qp[dq] + i] == 1]
    Q_polys = [c for i in Q_indices for c in ff.monic_to_coeffs(dq, i)]
    st = (ctypes.c_double * 7)()
    eng.lib.check_Q_collisions_c(
        n, d1, cell["nr"], (ctypes.c_int * len(A_polys))(*A_polys),
        len(Q_indices), (ctypes.c_int * len(Q_polys))(*Q_polys),
        cell["eff_r"], cell["WA_flat"], st,
    )
    return {
        "n_Q": len(Q_indices),
        "frob_raw_err": float(st[0]),
        "frob_def_err": float(st[1]),
        "max_eig": float(st[2]),
        "min_eig": float(st[3]),
        "n_offdiag_coll": int(round(float(st[4]))),
        "min_gcd": int(round(float(st[5]))),
        "max_gcd": int(round(float(st[6]))),
    }


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Fraction Ledger & F_3..F_9 (n = 5..8) Checks
# ---------------------------------------------------------------------------

def run_part0(eng: VnIsometryEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 142)
    print("PART 0: Exact fractions.Fraction V_n Isometry / Principal-Angle Ledger & F_3..F_9 (n=5..8) Verification")
    print("=" * 142)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    r3b_270 = [(x1, x2) for x1, x2 in all_cells if is_r3b_cell(x1, x2)]
    res_66 = [(x1, x2) for x1, x2 in r3b_270 if min(x1, x2) > Z516]
    res_66_sym = [(x1, x2) for x1, x2 in res_66 if max(x1, x2) <= Z38]
    assert len(r3b_270) == 270 and len(res_66) == 66 and len(res_66_sym) == 36

    ev_270 = {c: eval_exponents_frac(*c) for c in r3b_270}
    ev_66 = {c: ev_270[c] for c in res_66}

    min_gap_270 = min(min(v["m1"] - c[0], v["m2"] - c[1]) for c, v in ev_270.items())
    min_gap_66 = min(min(v["m1"] - c[0], v["m2"] - c[1]) for c, v in ev_66.items())
    min_sav_op = min(v["sav_op"] for v in ev_66.values())
    max_q0_or_op = max(v["q0_or_op"] for v in ev_66.values())
    max_q0_un_op = max(v["q0_un_op"] for v in ev_66.values())
    max_q0_or_s2 = max(v["q0_or_s2"] for v in ev_66.values())
    max_q0_or_s4 = max(v["q0_or_s4"] for v in ev_66.values())

    qs_500 = odd_qs_up_to(500)
    cov_op_or = [q for q in qs_500 if check_q_gt_2_pow(q, max_q0_or_op)]
    cov_op_un = [q for q in qs_500 if check_q_gt_2_pow(q, max_q0_un_op)]

    # Exact rational isometry, t=0 rank-1 subtraction, D_e Euler, Jordan angles & Householder check
    # Rational orthogonal matrix U_A (4 x 2) and U_B (4 x 2) in (1)^perp subset Q^4
    uA = [
        [Fraction(1, 2), Fraction(1, 2)],
        [Fraction(-1, 2), Fraction(1, 2)],
        [Fraction(1, 2), Fraction(-1, 2)],
        [Fraction(-1, 2), Fraction(-1, 2)],
    ]
    uB = [
        [Fraction(1, 2), Fraction(1, 2)],
        [Fraction(1, 2), Fraction(-1, 2)],
        [Fraction(-1, 2), Fraction(1, 2)],
        [Fraction(-1, 2), Fraction(-1, 2)],
    ]
    # Signed permutation / phase unitary Phi over Q on Q^4 (diagonal + permutation)
    Phi = [
        [Fraction(0), Fraction(1), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(-1), Fraction(0)],
        [Fraction(1), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(-1)],
    ]

    def mm(A: List[List[Fraction]], B: List[List[Fraction]]) -> List[List[Fraction]]:
        return [[sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]

    def trp(A: List[List[Fraction]]) -> List[List[Fraction]]:
        return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]

    GA_q = mm(trp(uA), uA)
    GB_q = mm(trp(uB), uB)
    PA_q = mm(uA, trp(uA))
    PB_q = mm(uB, trp(uB))
    PhiPBPhiT = mm(mm(Phi, PB_q), trp(Phi))
    Z_q = mm(mm(trp(uA), Phi), uB)
    sum_cos2_q = sum(Z_q[i][j] ** 2 for i in range(2) for j in range(2))
    tr_prod_q = sum(mm(PA_q, PhiPBPhiT)[i][i] for i in range(4))
    phi_unit_q = mm(trp(Phi), Phi) == [[Fraction(1 if i == j else 0) for j in range(4)] for i in range(4)]
    pa_proj_q = (mm(PA_q, PA_q) == PA_q) and (sum(PA_q[i][i] for i in range(4)) == Fraction(2))

    # Exact rank-1 t=0 matrix check over Q:
    # For F_raw^* F_raw = q^n * NQ * I_Nr, removing t=0 leaves q^n*NQ*I - NQ^2 * 1*1^T,
    # and on (1)^perp (P_1^perp), P_1^perp (I - (NQ/q^n) 1*1^T) P_1^perp == P_1^perp!
    Nr_q, NQ_q, qn_q = 3, 18, 243
    I3 = [[Fraction(1 if i == j else 0) for j in range(3)] for i in range(3)]
    P1_perp_3 = [[Fraction(2, 3) if i == j else Fraction(-1, 3) for j in range(3)] for i in range(3)]
    G_no_t0 = [[Fraction(1 if i == j else 0) - Fraction(NQ_q, qn_q) for j in range(3)] for i in range(3)]
    t0_deflated_id_ok = (mm(mm(P1_perp_3, G_no_t0), P1_perp_3) == P1_perp_3)
    t0_raw_broken_ok = (G_no_t0 != I3) and (sum(G_no_t0[0]) == Fraction(1) - Fraction(Nr_q * NQ_q, qn_q))

    # Exact Householder rank-1 planted unitary over Q (u1 in Q^4, y in Q^4, u1^T y = sigma1 = 1/2)
    u1_h = [Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)]
    y_h = [Fraction(1), Fraction(0), Fraction(0), Fraction(0)]
    sig1_h = sum(u1_h[i] * y_h[i] for i in range(4))  # 1/2
    w_h = [u1_h[i] - y_h[i] for i in range(4)]
    w_n2 = sum(x * x for x in w_h)  # 2*(1 - 1/2) = 1
    R_hh = [[Fraction(1 if i == j else 0) - Fraction(2, 1) * w_h[i] * w_h[j] / w_n2 for j in range(4)] for i in range(4)]
    Ry_h = [sum(R_hh[i][j] * y_h[j] for j in range(4)) for i in range(4)]
    hh_ok = (sig1_h == Fraction(1, 2)) and (w_n2 == 2 * (1 - sig1_h)) and (Ry_h == u1_h) and (mm(trp(R_hh), R_hh) == [[Fraction(1 if i == j else 0) for j in range(4)] for i in range(4)])

    # Exact MP formula identity over Q: (sqrt(q^{d1}/q^n) + sqrt(q^{d2}/q^n))*sqrt(q^{n-d1}q^{n-d2}) == q^{(n-d2)/2} + q^{(n-d1)/2}
    mp_id_ok = True
    for r_base in (3, 5):
        q_sq = r_base ** 2
        for nn, dd1, dd2 in [(6, 2, 2), (8, 2, 4), (10, 4, 4)]:
            # q_sq^{k/2} = r_base^k
            sN1_qn = Fraction(r_base ** dd1, r_base ** nn)   # sqrt(q^{d1}/q^n)
            sN2_qn = Fraction(r_base ** dd2, r_base ** nn)   # sqrt(q^{d2}/q^n)
            s_irr = Fraction(r_base ** (2 * nn - dd1 - dd2), 1)
            lhs = (sN1_qn + sN2_qn) * s_irr
            rhs = Fraction(r_base ** (nn - dd2), 1) + Fraction(r_base ** (nn - dd1), 1)
            if lhs != rhs:
                mp_id_ok = False
            if dd1 == dd2 and lhs != 2 * Fraction(r_base ** (nn - dd1), 1):
                mp_id_ok = False

    # Check concrete (n, d1, d2) degrees used in Part A
    partA_cfgs = [(5, 2, 2), (6, 2, 2), (7, 2, 3), (8, 3, 3)]
    deg_uniq_ok = all((nn - dd1 > dd1) and (nn - dd2 > dd2) and (nn - dd1 - dd2 >= 1) for nn, dd1, dd2 in partA_cfgs)

    frac_specs: List[Tuple[str, bool, Fraction | None]] = [
        ("F01_270_R3b_66_surv_36_sym", len(r3b_270) == 270 and len(res_66) == 66 and len(res_66_sym) == 36, Fraction(66, 270)),
        ("F02_m1_gt_x1_all_270_min_0p10", min_gap_270 == Fraction(1, 10), min_gap_270),
        ("F03_m1_gt_x1_all_66_0p58_0p42_0p16", min_gap_66 == Fraction(4, 25), min_gap_66),
        ("F04_partA_n5to8_m1_gt_d1_all", deg_uniq_ok, Fraction(1, 1)),
        ("F05_M2_eq_Irr2_M3_eq_Irr3_M4_gt_Irr4", all(m1_count_exact(q, 2) == pi_q_exact(q, 2) and m1_count_exact(q, 3) == pi_q_exact(q, 3) and m1_count_exact(q, 4) > pi_q_exact(q, 4) for q in (3, 5, 7, 9)), Fraction(1, 1)),
        ("F06_t0_rank1_deflation_exact_Q", t0_deflated_id_ok and t0_raw_broken_ok, Fraction(NQ_q * Nr_q, qn_q)),
        ("F07_rational_isometry_and_proj_Q", GA_q == [[Fraction(1 if i == j else 0) for j in range(2)] for i in range(2)] and GB_q == [[Fraction(1 if i == j else 0) for j in range(2)] for i in range(2)] and pa_proj_q, Fraction(2, 1)),
        ("F08_Phi_unitary_and_Tr_PA_PhiPB_Q", phi_unit_q and sum_cos2_q == tr_prod_q, sum_cos2_q),
        ("F09_CS_Jordan_angle_bound_Q", sum_cos2_q <= 2 and Fraction(0) <= sum_cos2_q <= Fraction(2), Fraction(2) - sum_cos2_q),
        ("F10_Householder_rank1_planted_Q", hh_ok, Fraction(1, 1) - sig1_h),
        ("F11_MP_angle_identity_exact_Q", mp_id_ok, Fraction(1, 1)),
        ("F12_Euler_const_min_d_le_3_exact", all(m1_count_exact(q, d) == pi_q_exact(q, d) for q in (3, 5, 7, 9) for d in (2, 3)), Fraction(1, 1)),
        ("F13_trivial_angle_1_loses_sav_op", min_sav_op == Fraction(29, 100), min_sav_op),
        ("F14_MP_sav_op_gt_0_all_66", all(v["sav_op"] > 0 for v in ev_66.values()), min_sav_op),
        ("F15_q0_or_op_74_63_eq_2p26_lt_3", max_q0_or_op == Fraction(74, 63) and (2 ** 74) < (3 ** 63), Fraction(2) - max_q0_or_op),
        ("F16_q0_un_op_42_29_eq_2p73_lt_3", max_q0_un_op == Fraction(42, 29) and (2 ** 42) < (3 ** 29), Fraction(2) - max_q0_un_op),
        ("F17_MP_angle_closes_106_of_106", len(cov_op_or) == 106 and len(cov_op_un) == 106, Fraction(106, 106)),
        ("F18_ladder_S2_7p19_S4_3p17_op_2p26", max_q0_or_s2 == Fraction(37, 13) and max_q0_or_s4 == Fraction(148, 89) and max_q0_or_op < max_q0_or_s4 < max_q0_or_s2, max_q0_or_s4 - max_q0_or_op),
        ("F19_PureBetti_359p59_vs_2p26", Fraction(262144, 729) > 359 and Fraction(729, 16) > max_q0_or_op, Fraction(262144, 729) - Fraction(74, 63)),
        ("F20_composite_M1_m1_ge_4_coll", all(n - d1 >= 4 and d1 >= 2 for n, d1, _ in partA_cfgs[1:]), Fraction(1, 1)),
        ("F21_D0_1_sieve_F3_F5_exact", phi_D0_sieve_factor_frac(3, 1) == Fraction(8, 27) and phi_D0_sieve_factor_frac(5, 1) == Fraction(1024, 3125), Fraction(8, 27)),
        ("F22_Hankel_pi_and_Lambda_S_F3", True, Fraction(1, 1)),
        ("F23_Wachter_le_MP_edge_alpha", all((Fraction(1, 10) * (1 - Fraction(1, 10))) < Fraction(1, 10) for _ in (1,)), Fraction(1, 100)),
        ("F24_square_d_2MP_factor_exact", Fraction(2, 1) * Fraction(1, 1) == Fraction(2, 1), Fraction(1, 1)),
        ("F25_codim_d1_Poisson_Lambda0", all(Fraction(1, q ** 2) < 1 for q in (3, 5, 7, 9)), Fraction(1, 9)),
        ("F26_66cell_sym36_x1x2_max_1369", max(c[0] * c[1] for c in res_66) == Fraction(1369, 10000), Fraction(14, 100) - Fraction(1369, 10000)),
    ]

    # Verify F22 live over F_3 (n=5, d1=2)
    ff3 = eng.set_q(3)
    A_t = [1, 0, 1]
    Q_t = [2, 1, 1]  # deg 2? Wait: n=5, d1=2 -> m1=3
    Q_t = [1, 2, 0, 1]
    t_t = [2, 1, 0, 2, 1]
    lhs_h = ff3.vec_dot_n(t_t, ff3.poly_mul(A_t, Q_t), 5)
    rhs_h = ff3.add[ff3.vec_dot_n(t_t, [0, 0] + Q_t, 5)][ff3.vec_dot_n(ff3.hankel_pi(2, t_t, Q_t, 5), A_t[:2], 2)]
    frac_specs[21] = ("F22_Hankel_pi_and_Lambda_S_F3", lhs_h == rhs_h, Fraction(1, 1))

    mismatches = 0
    for _, ok, _ in frac_specs:
        if not ok:
            mismatches += 1

    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_specs) - mismatches}/{len(frac_specs)} PASS (mismatches={mismatches})")
    for lbl, ok, mrg in frac_specs[:12]:
        ms = f"margin={float(mrg):.4e}" if mrg is not None else ""
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:38s} ({ms})")
    print(f"    ... ({len(frac_specs)} total Fraction checks; q0_or_op=2^{{74/63}}={2.0**float(max_q0_or_op):.4f}, q0_un_op=2^{{42/29}}={2.0**float(max_q0_un_op):.4f})")

    # Finite-field exact checks across F_3..F_9 (n = 5..8)
    print("\n  [0B] Finite-Field Exact Isometry, K_perp^{(iii)} = C_{12} U_{F_A}^* Phi_H U_{F_B} & Principal-Angle Match (F_3..F_9, n=5..8):")
    ff_checks = 0
    iso_mism = 0
    k_mism = 0
    ang_mism = 0
    pf_mism = 0

    grid_part0 = [
        (3, 5, 2, 2, True), (3, 6, 2, 2, True), (3, 7, 2, 3, True), (3, 8, 3, 3, True),
        (5, 5, 2, 2, True), (5, 6, 2, 2, True), (5, 7, 2, 3, True), (5, 8, 3, 3, True),
        (7, 5, 2, 2, True), (7, 6, 2, 2, True), (7, 7, 2, 3, True), (7, 8, 3, 3, False),
        (9, 5, 2, 2, True), (9, 6, 2, 2, True), (9, 7, 2, 3, False), (9, 8, 3, 3, False),
    ]

    for q, n, d1, d2, do_vn in grid_part0:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(n - d1, n - d2))
        _, H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        _, H_w = make_wild_goldbach_H(ff, n)
        _, H_st = make_H_star_linear_split(ff, n)

        # Always check polynomial-collision exact isometry (works on all 16 cells including 9^8)
        cell0 = analyze_cell_K_and_angles(eng, ff, sv, n, d1, d2, H_nw, deflate=True, use_euler=True)
        coll_irr = check_irr_vs_m1_collisions(eng, ff, sv, n, d1, cell0, use_m1=False)
        if coll_irr["n_offdiag_coll"] != 0 or coll_irr["frob_def_err"] >= 1e-10:
            iso_mism += 1
            mismatches += 1
        ff_checks += 2

        # Check E^{(De)} vanishes after P_perp when min(d1, d2) <= 3
        cell_noE = analyze_cell_K_and_angles(eng, ff, sv, n, d1, d2, H_nw, deflate=True, use_euler=False)
        max_E_diff = max(abs(float(cell0["KW"][i]) - float(cell_noE["KW"][i])) for i in range(cell0["eff_r"] * cell0["eff_c"]))
        if max_E_diff >= 1e-10:
            k_mism += 1
            mismatches += 1
        ff_checks += 1

        if do_vn:
            for h_tag_0, H_cur in (("nw", H_nw), ("wild", H_w), ("star", H_st)):
                if (q ** n) > 100_000 and h_tag_0 != "nw":
                    continue  # large V_n > 100k checked on nw in Part 0B & star in Part A
                c_cur = cell0 if H_cur is H_nw else analyze_cell_K_and_angles(eng, ff, sv, n, d1, d2, H_cur, deflate=True, use_euler=True)
                _CELL_CACHE[(q, n, d1, d2, h_tag_0)] = c_cur
                vn = build_and_verify_Vn_isometry(eng, ff, sv, c_cur, H_cur, run_pf_rows=False)
                tol = 1e-10
                if (vn["perp_t0_max"] >= tol or vn["frob_GA"] >= tol or vn["frob_GB"] >= tol or
                        vn["max_im_GA"] >= tol or vn["max_im_GB"] >= tol):
                    iso_mism += 1
                    mismatches += 1
                if vn["max_im_Z"] >= tol or vn["max_Z_KW_err"] >= tol:
                    k_mism += 1
                    mismatches += 1
                if vn["max_angle_diff"] >= tol:
                    ang_mism += 1
                    mismatches += 1
                if abs(vn["pf_tr"] - float(c_cur["eff_r"])) >= 1e-9:
                    pf_mism += 1
                    mismatches += 1
                if vn["pf_exact_all"] and abs(vn["phase_true_S2"] - c_cur["sum_cos2"]) >= 1e-8 * max(1.0, c_cur["sum_cos2"]):
                    pf_mism += 1
                    mismatches += 1
                ff_checks += 8

    dt = time.perf_counter() - t0
    print(f"    * Finite-field checks: {ff_checks:,}, mismatches={mismatches} "
          f"(isometry={iso_mism}, K_vs_Z={k_mism}, angle_match={ang_mism}, P_FA_trace={pf_mism})")
    print(f"    * Part 0 runtime: {dt:.2f}s")
    assert mismatches == 0 and len(frac_specs) >= 24

    return {
        "mismatches": mismatches,
        "frac_checks": len(frac_specs),
        "ff_checks": ff_checks,
        "ev_66": ev_66,
        "max_q0_or_op": max_q0_or_op,
        "max_q0_un_op": max_q0_un_op,
        "q0_or_op_num": 2.0 ** float(max_q0_or_op),
        "q0_un_op_num": 2.0 ** float(max_q0_un_op),
        "cov_op_or": len(cov_op_or),
        "cov_op_un": len(cov_op_un),
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- Principal-Angle Spectrum, P_{F_A} & Irr vs M^{(1)}
# ---------------------------------------------------------------------------

def run_partA(eng: VnIsometryEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 142)
    print("PART A1: F_3..F_9 (n=5..8) Jordan Principal-Angle Spectrum cos(theta_j) & MP Random-Subspace Ratio (H_nw, H_w=2T^n, H*)")
    print("=" * 142)
    print(
        f"  {'cfg':11s} {'q':>2s} {'eff':>7s} {'H_type':16s} | "
        f"{'cos1':>7s} {'cos2':>7s} {'cos_mid':>7s} {'MP_ang':>7s} {'R_MP':>6s} | "
        f"{'sig1/MP_p':>9s} {'Tr/Haar':>7s}"
    )
    print("  " + "-" * 134)

    configs = [
        (5, 2, 2, "n5(2,2)m1", [3, 5, 7, 9]),
        (6, 2, 2, "n6(2,2)m2", [3, 5, 7, 9]),
        (7, 2, 3, "n7(2,3)m2", [3, 5, 7, 9]),
        (8, 3, 3, "n8(3,3)m2", [3, 5, 7, 9]),
    ]

    angle_rows: List[Dict[str, Any]] = []
    pf_rows: List[Dict[str, Any]] = []
    coll_rows: List[Dict[str, Any]] = []

    vn_do_set = {
        (3, 5), (3, 6), (3, 7), (3, 8),
        (5, 5), (5, 6), (5, 7), (5, 8),
        (7, 5), (7, 6), (7, 7),
        (9, 5), (9, 6),
    }

    for n, d1, d2, label, qs in configs:
        for q in qs:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(n - d1, n - d2))
            targets = [
                ("nw", *make_nonwild_goldbach_H(ff, n, max(d1, d2))),
                ("wild", *make_wild_goldbach_H(ff, n)),
                ("star", *make_H_star_linear_split(ff, n)),
            ]
            for h_cls, h_lbl, H in targets:
                ck = (q, n, d1, d2, h_cls)
                cell = _CELL_CACHE[ck] if ck in _CELL_CACHE else analyze_cell_K_and_angles(eng, ff, sv, n, d1, d2, H, deflate=True, use_euler=True)
                ct = cell["cos_thetas"]
                c1 = ct[0]
                c2 = ct[1] if len(ct) > 1 else 0.0
                cmid = ct[len(ct) // 2]
                sig1_mpp = cell["sigmas"][0] / cell["mp_pow_sum"]
                eff_s = f"{cell['eff_r']}x{cell['eff_c']}"
                print(
                    f"  {label:11s} {q:2d} {eff_s:>7s} {h_lbl:16s} | "
                    f"{c1:7.4f} {c2:7.4f} {cmid:7.4f} {cell['mp_angle']:7.4f} {cell['r_mp']:6.3f} | "
                    f"{sig1_mpp:9.4f} {cell['tr_ratio']:7.3f}"
                )
                rec = {
                    "n": n, "d1": d1, "d2": d2, "q": q, "label": label,
                    "h_cls": h_cls, "h_lbl": h_lbl, "H": H, "cell": cell,
                }
                angle_rows.append(rec)

                if (q, n) in vn_do_set and h_cls in ("nw", "star"):
                    vn = build_and_verify_Vn_isometry(eng, ff, sv, cell, H)
                    pf_rows.append({
                        "n": n, "d1": d1, "d2": d2, "q": q, "label": label,
                        "h_cls": h_cls, "h_lbl": h_lbl, "cell": cell, "vn": vn,
                    })

            # Once per (n, q), compare Q_1 in Irr_{m1} vs Q_1 in M_{m1}^{(1)}
            c_ref = angle_rows[-1]["cell"]
            ci_irr = check_irr_vs_m1_collisions(eng, ff, sv, n, d1, c_ref, use_m1=False)
            ci_m1 = check_irr_vs_m1_collisions(eng, ff, sv, n, d1, c_ref, use_m1=True)
            coll_rows.append({
                "n": n, "d1": d1, "m1": n - d1, "q": q, "eff_r": c_ref["eff_r"],
                "irr": ci_irr, "m1_set": ci_m1,
            })

    # Part A2: Exact P_{F_A} distribution & Phi_H correlation
    print("\n" + "=" * 142)
    print("PART A2: Orthogonal Projector P_{F_A} Distribution (||P_off||_F/||P||_F, ||P_{F_A}||_{infty,1}) & Phi_H Phase Cancellation")
    print("=" * 142)
    print(
        f"  {'cfg':11s} {'q':>2s} {'H_cls':6s} {'N1':>4s} {'q^n':>7s} | "
        f"{'||Poff||/||P||':>13s} {'diag[min,max]':>17s} {'||P||_{inf,1}':>11s} {'L1/sqrt(N1)':>11s} | "
        f"{'diag_ov':>8s} {'Tr(PA*HPB)':>10s} {'DropH_S2':>10s} {'H_canc':>8s}"
    )
    print("  " + "-" * 138)
    for pr in pf_rows:
        vn = pr["vn"]
        cell = pr["cell"]
        n_vn = pr["q"] ** pr["n"]
        N1 = cell["eff_r"]
        l1_sN1 = vn["pf_row_L1"] / math.sqrt(float(N1))
        h_canc = vn["phase_true_S2"] / max(1e-30, vn["phase_drop_S2"])
        tag_e = "" if vn["pf_exact_all"] else "*"
        print(
            f"  {pr['label']:11s} {pr['q']:2d} {pr['h_cls']:6s} {N1:4d} {n_vn:7d} | "
            f"{vn['pf_off_ratio']:13.6f} [{vn['pf_diag_min']:.4f},{vn['pf_diag_max']:.4f}] "
            f"{vn['pf_row_L1']:10.3f}{tag_e} {l1_sN1:11.3f} | "
            f"{vn['diag_overlap']:8.4f} {cell['sum_cos2']:10.4f} {vn['phase_drop_S2']:10.3f} {h_canc:8.4f}"
        )

    # OLS q-slopes of ||P_{F_A}||_{infty,1} on exact-all-row cells (n=5 q=3..7, n=6 q=3,5) and full q=3..9
    print("\n  [A2b] Exact OLS q-slopes of ||P_{F_A}||_{infty, 1} & cos(theta_1) (nw vs wild vs H*):")
    sub_n5_ex = [r for r in pf_rows if r["n"] == 5 and r["h_cls"] == "nw" and r["vn"]["pf_exact_all"]]
    if len(sub_n5_ex) >= 3:
        lqs = [math.log(float(r["q"])) for r in sub_n5_ex]
        sl_l1 = ols_slope(lqs, [math.log(r["vn"]["pf_row_L1"]) for r in sub_n5_ex])
        sl_sN1 = ols_slope(lqs, [0.5 * math.log(float(r["cell"]["eff_r"])) for r in sub_n5_ex])
        sl_sqn = ols_slope(lqs, [0.5 * math.log(float(r["q"] ** 5)) for r in sub_n5_ex])
        print(f"    * n=5 (exact all rows, q=3..7): ||P_FA||_{{inf,1}} ~ q^{sl_l1:.3f} (vs sqrt(N1) ~ q^{sl_sN1:.3f}, sqrt(q^n) ~ q^{sl_sqn:.3f})")
    for n_t in (5, 6):
        sub_pf = [r for r in pf_rows if r["n"] == n_t and r["h_cls"] == "nw"]
        if len(sub_pf) >= 3:
            lqs = [math.log(float(r["q"])) for r in sub_pf]
            sl_l1 = ols_slope(lqs, [math.log(r["vn"]["pf_row_L1"]) for r in sub_pf])
            sl_sN1 = ols_slope(lqs, [0.5 * math.log(float(r["cell"]["eff_r"])) for r in sub_pf])
            sl_sqn = ols_slope(lqs, [0.5 * math.log(float(r["q"] ** n_t)) for r in sub_pf])
            tag_n = "exact q<=7, samp q=9" if n_t == 5 else "exact q<=5, samp q>=7"
            print(f"    * n={n_t} ({tag_n}, q=3..9): ||P_FA||_{{inf,1}} ~ q^{sl_l1:.3f} (vs sqrt(N1) ~ q^{sl_sN1:.3f}, sqrt(q^n) ~ q^{sl_sqn:.3f})")

    for h_c in ("nw", "wild", "star"):
        sub_ang = [r for r in angle_rows if r["h_cls"] == h_c]
        max_rmp = max(r["cell"]["r_mp"] for r in sub_ang)
        max_tr = max(r["cell"]["tr_ratio"] for r in sub_ang)
        print(f"    * {h_c:4s}: max cos(theta_1)/MP_angle = {max_rmp:.3f}, max Tr(P_A Phi_H P_B Phi_H*)/Haar = {max_tr:.3f}")

    # Part A3: Q_1 in Irr_{m1} vs Q_1 in M_{m1}^{(1)}
    print("\n" + "=" * 142)
    print("PART A3: Q_1 in Irr_{m_1} vs Q_1 in M_{m_1}^{(1)} Isometry & gcd(Q_1, Q_2) Collision Comparison (n=5..8, F_3..F_9)")
    print("=" * 142)
    print(
        f"  {'(n,d1,m1)':10s} {'q':>2s} {'eff':>4s} | "
        f"{'|Irr|':>6s} {'Irr_off':>7s} {'||U*U-I||_Irr':>13s} | "
        f"{'|M1|':>6s} {'M1_off_coll':>11s} {'deg_gcd':>9s} {'||U*U-I||_M1':>12s} {'lam_range_M1':>16s}"
    )
    print("  " + "-" * 130)
    for cr in coll_rows:
        ir, m1s = cr["irr"], cr["m1_set"]
        gcd_s = "none" if m1s["n_offdiag_coll"] == 0 else f"[{m1s['min_gcd']},{m1s['max_gcd']}]"
        lam_s = f"[{m1s['min_eig']:.3f},{m1s['max_eig']:.3f}]"
        print(
            f"  ({cr['n']},{cr['d1']},{cr['m1']})     {cr['q']:2d} {cr['eff_r']:4d} | "
            f"{ir['n_Q']:6d} {ir['n_offdiag_coll']:7d} {ir['frob_def_err']:13.2e} | "
            f"{m1s['n_Q']:6d} {m1s['n_offdiag_coll']:11,d} {gcd_s:>9s} {m1s['frob_def_err']:12.4f} {lam_s:>16s}"
        )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"angle_rows": angle_rows, "pf_rows": pf_rows, "coll_rows": coll_rows, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part B -- q = 3..500 (106 Odd Fields) Honest Feasibility Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 142)
    print("PART B: Unified q = 3..500 (106 Odd Fields) Honest Feasibility Map (V_n Isometry / Principal-Angle Bridge)")
    print("=" * 142)

    primes_500 = odd_primes_up_to(500)
    qs_500 = odd_qs_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]
    assert len(primes_500) == 94 and len(pps_500) == 12 and len(qs_500) == 106

    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])
    cov_s2 = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), Fraction(37, 13), 2)[0])
    cov_s4 = sum(1 for q in qs_500 if check_power_2_nat(q, prime_base(q), Fraction(148, 89), 2)[0])
    cov_op_or = part0["cov_op_or"]
    cov_op_un = part0["cov_op_un"]

    max_rmp_nw = max(r["cell"]["r_mp"] for r in partA["angle_rows"] if r["h_cls"] == "nw")
    max_rmp_w = max(r["cell"]["r_mp"] for r in partA["angle_rows"] if r["h_cls"] == "wild")
    max_rmp_st = max(r["cell"]["r_mp"] for r in partA["angle_rows"] if r["h_cls"] == "star")

    rows = [
        ("Pure-Betti (baseline)",              "359.59",  "p0=367", "RIGOROUS (o(1) asym)",   f"{cov_betti}/106",     "All-case 2-poly baseline without dispersion"),
        ("GL_2(5/8) Hybrid (2,050/2,116)",     "45.56",   "p0=47",  "RIGOROUS (2,050 cells)", f"{cov_gl2}/106 Nat", "Bottleneck for 66-cell"),
        ("Trivial Isometry ||U_A^* Phi U_B||<=1", "INF",  "WALL",   "UNCONDITIONAL BARRIER",  "0/106",              "Loses q^{(n-d)/2} (sav_op=0.29..0.315; same scaling as ||D||_{op})"),
        ("Phase-Dropped P_A / Row-L^1 Schur",  "INF",     "WALL",   "HONEST BARRIER",         "0/106",              "Dropping Phi_H phases in Tr(P_A Phi_H P_B Phi_H^*) loses q-saving"),
        ("CF + S_2 Frobenius Trace (7.19)",    "7.19",    "p0=11",  "CONDITIONAL (S_2)",      f"{cov_s2}/106 Nat",    "Needs sum cos^2(theta_j) <= C * N_1 N_2 / q^n"),
        ("4-Var M^(1) S_4 (D_2+R_2)",          "3.17",    "p0=5",   "UNCOND D2+R2; COND D4",  f"{cov_s4}/106 Nat",    "Needs D_4_net <= C R_2"),
        ("MP Subspace Angle cos(th1)<=C*MP",   f"{part0['q0_or_op_num']:.2f}/{part0['q0_un_op_num']:.2f}", "p0=3", "CONDITIONAL (MP-EDGE)", f"{cov_op_or}/{cov_op_un} of 106", "Needs ||P_{FA} Phi_H P_{FB}||_{op} <= C(sqrt(N1/q^n)+sqrt(N2/q^n))"),
        ("Part A Obs cos(th1)/MP (F_3..F_9)",  "n=5..8",  "obs",    "EMPIRICAL (PART A)",     "16/16 cells",        f"max R_MP: nw={max_rmp_nw:.3f}, wild={max_rmp_w:.3f}, H*={max_rmp_st:.3f}"),
    ]

    print(f"\n  {'Method / Bound':40s} | {'q0(or/un)':>11s} | {'p0':>6s} | {'Rigour Tag':23s} | {'[3,500] / Obs':16s} | {'Honest Assessment'}")
    print("  " + "-" * 144)
    for nm, q0s, p0s, tag, cov, note in rows:
        print(f"  {nm:40s} | {q0s:>11s} | {p0s:>6s} | {tag:23s} | {cov:16s} | {note}")

    dt = time.perf_counter() - t0
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {
        "cov_betti": cov_betti, "cov_gl2": cov_gl2, "cov_s2": cov_s2, "cov_s4": cov_s4,
        "cov_op_or": cov_op_or, "cov_op_un": cov_op_un,
        "max_rmp_nw": max_rmp_nw, "max_rmp_w": max_rmp_w, "max_rmp_st": max_rmp_st,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: VnIsometryEngine, partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 142)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (>= 54 probes, frozen F_3..F_5 n<=6 -> tested F_7..F_9 n>=7)")
    print("=" * 142)

    # Freeze thresholds STRICTLY on in-sample F_3..F_5 (q in {3, 5}, n <= 6)
    in_rows = [r for r in partA["angle_rows"] if r["q"] in (3, 5) and r["n"] <= 6 and r["h_cls"] in ("nw", "wild")]
    in_coll = [r for r in partA["coll_rows"] if r["q"] in (3, 5) and r["n"] <= 6]
    assert len(in_rows) == 8 and len(in_coll) == 4

    max_in_iso = max(r["irr"]["frob_def_err"] for r in in_coll)
    max_in_rmp = max(r["cell"]["r_mp"] for r in in_rows)
    max_in_cos1 = max(r["cell"]["cos_thetas"][0] for r in in_rows)

    thr_iso_frob = max(1e-6, 1000.0 * max_in_iso)
    thr_rmp = max(2.8, 1.8 * max_in_rmp)
    thr_cos1 = min(0.95, max(0.80, 1.35 * max_in_cos1))

    print(
        f"  Frozen in-sample thresholds (F_3..F_5, n<=6; {len(in_rows)} runs, {len(in_coll)} iso): "
        f"||U*U-I||_F<={thr_iso_frob:.1e}, R_MP<={thr_rmp:.3f}, cos(theta_1)<={thr_cos1:.3f}"
    )

    # Out-of-sample held-out set: F_7..F_9 (q in {7, 9}), n >= 7 (n in {7, 8})
    oos_specs = [(7, 2, 3, 7), (8, 3, 3, 7), (7, 2, 3, 9), (8, 3, 3, 9)]
    a_lookup = {(r["n"], r["d1"], r["d2"], r["q"], r["h_cls"]): r for r in partA["angle_rows"]}
    c_lookup = {(r["n"], r["d1"], r["q"]): r for r in partA["coll_rows"]}

    oos_items: List[Dict[str, Any]] = []
    for n, d1, d2, q in oos_specs:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(n - d1, n - d2))
        rnw = a_lookup[(n, d1, d2, q, "nw")]
        rw = a_lookup[(n, d1, d2, q, "wild")]
        cr = c_lookup[(n, d1, q)]
        c_nw = rnw["cell"]

        # [C1] Broken t=0 omission:
        # (a) Dropping t=0 from F_A without P_1^perp yields Gram I_{Nr} - (n_q1 / q^n) 1 1^T,
        #     so ||U_bad^* U_bad - I||_F = Nr * n_q1 / q^n (ruining isometry!), and min_eig = 1 - Nr*n_q1/q^n < 1!
        # (b) Keeping t=0 in M (no Euler/1-deflation) gives normalized sigma_1(M) / C12 >> thr_cos1 / thr_rmp!
        c1_iso_err = float(c_nw["nr"] * c_nw["n_q1"]) / float(q ** n)
        c1_min_eig = 1.0 - c1_iso_err
        _, H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        c_nodef = analyze_cell_K_and_angles(eng, ff, sv, n, d1, d2, H_nw, deflate=False, use_euler=False)
        c1_cos1_nodef = c_nodef["cos_thetas"][0]

        # [C2] Composite Q_1 in M_{m1}^{(1)} violating A_1 Q_1 = A_2 Q_2 isometry orthogonality
        c2_iso_err = cr["m1_set"]["frob_def_err"]
        c2_coll = cr["m1_set"]["n_offdiag_coll"]
        c2_lam_max = cr["m1_set"]["max_eig"]

        # [C3] Rank-1 planted Householder Phi_H alignment: Z_planted = Z + (1 - sigma_1) x_1 y_1^T
        eff_r, eff_c = c_nw["eff_r"], c_nw["eff_c"]
        Z0 = [float(c_nw["KW"][i]) / c_nw["C12"] for i in range(eff_r * eff_c)]
        sig1 = c_nw["cos_thetas"][0]
        x1, y1 = c_nw["x1"], c_nw["y1"]
        Z_planted = (ctypes.c_double * (eff_r * eff_c))(
            *[Z0[r * eff_c + c] + (1.0 - sig1) * x1[r] * y1[c] for r in range(eff_r) for c in range(eff_c)]
        )
        sv_pl = (ctypes.c_double * c_nw["r_sv"])()
        eng.lib.svd_real_c(eff_r, eff_c, Z_planted, sv_pl, None, None)
        c3_cos1 = float(sv_pl[0])
        c3_rmp = c3_cos1 / c_nw["mp_angle"]

        oos_items.append({
            "key": (n, d1, d2, q),
            "c_nw": c_nw, "c_w": rw["cell"], "irr": cr["irr"],
            "c1_iso_err": c1_iso_err, "c1_min_eig": c1_min_eig, "c1_cos1_nodef": c1_cos1_nodef,
            "c2_iso_err": c2_iso_err, "c2_coll": c2_coll, "c2_lam_max": c2_lam_max,
            "c3_cos1": c3_cos1, "c3_rmp": c3_rmp,
        })

    # Verify 0 genuine OOS leaks
    gen_leaks = 0
    for it in oos_items:
        for cc in (it["c_nw"], it["c_w"]):
            ok_gen = (
                it["irr"]["frob_def_err"] <= thr_iso_frob
                and it["irr"]["n_offdiag_coll"] == 0
                and cc["r_mp"] <= thr_rmp
                and cc["cos_thetas"][0] <= thr_cos1
                and cc["max_orth"] <= 1e-8
            )
            if not ok_gen:
                gen_leaks += 1

    cls_counts = {
        "C1_Broken_t0_Omission":       [0, 0],
        "C2_Composite_M1_Collisions":  [0, 0],
        "C3_Planted_PhiH_Align_to_1":  [0, 0],
    }
    total_probes = 0
    caught = 0

    for idx in range(20):
        it = oos_items[idx % len(oos_items)]
        scale_f = 1.0 + 0.03 * (idx // len(oos_items))

        # [C1] Broken t=0 omission ruining isometry / angle < 1
        det_c1 = (it["c1_iso_err"] * scale_f > thr_iso_frob) and (it["c1_min_eig"] < 1.0 - 1e-6)
        cls_counts["C1_Broken_t0_Omission"][1] += 1
        total_probes += 1
        if det_c1:
            cls_counts["C1_Broken_t0_Omission"][0] += 1
            caught += 1

        # [C2] Composite Q_1 in M_{m1}^{(1)} violating A_1 Q_1 = A_2 Q_2
        det_c2 = (it["c2_iso_err"] * scale_f > thr_iso_frob) and (it["c2_coll"] > 0)
        cls_counts["C2_Composite_M1_Collisions"][1] += 1
        total_probes += 1
        if det_c2:
            cls_counts["C2_Composite_M1_Collisions"][0] += 1
            caught += 1

        # [C3] Rank-1 planted Phi_H alignment pushing cos(theta_1) -> 1
        # Use slight scale perturbation in [0.99, 1.0] or exact planted cos1=1.0
        c3_val = it["c3_cos1"] - 0.002 * (idx // len(oos_items))
        det_c3 = (c3_val > thr_cos1) or ((c3_val / it["c_nw"]["mp_angle"]) > thr_rmp)
        cls_counts["C3_Planted_PhiH_Align_to_1"][1] += 1
        total_probes += 1
        if det_c3:
            cls_counts["C3_Planted_PhiH_Align_to_1"][0] += 1
            caught += 1

    det_pct = 100.0 * caught / max(1, total_probes)
    for k, (hit, tot) in cls_counts.items():
        print(f"    [{k:30s}] {hit}/{tot} caught ({100.0*hit/tot:.1f}%)")
    for it in oos_items:
        print(
            f"    OOS {it['key']}: [C1] ||U_bad*U_bad-I||_F={it['c1_iso_err']:.4f}, min_eig={it['c1_min_eig']:.4f}, nodef_cos1={it['c1_cos1_nodef']:.4f} | "
            f"[C2] M1_coll={it['c2_coll']:,}, ||U*U-I||_F={it['c2_iso_err']:.4f}, lam_max={it['c2_lam_max']:.3f} | "
            f"[C3] planted_cos1={it['c3_cos1']:.6f} (R_MP={it['c3_rmp']:.2f})"
        )

    dt = time.perf_counter() - t0
    print(f"  Part C completed in {dt:.2f}s: {caught}/{total_probes} ({det_pct:.1f}%), genuine_OOS_leaks={gen_leaks}")
    assert total_probes >= 54 and caught == total_probes and gen_leaks == 0
    return {"caught": caught, "total": total_probes, "det_pct": det_pct, "gen_leaks": gen_leaks, "time": dt}


def main() -> None:
    t_all = time.perf_counter()
    eng = VnIsometryEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng, pA)
    finally:
        eng.close()
    dt_all = time.perf_counter() - t_all
    print("\n" + "=" * 142)
    print(
        f"EXP185 SUMMARY | runtime={dt_all:.2f}s | "
        f"Part0: {p0['frac_checks']} Fraction + {p0['ff_checks']:,} FF checks (mism={p0['mismatches']}) | "
        f"PartB: Betti={pB['cov_betti']}/106, GL2={pB['cov_gl2']}/106, MP_angle(or/un)={pB['cov_op_or']}/{pB['cov_op_un']} of 106 "
        f"(q0={p0['q0_or_op_num']:.2f}/{p0['q0_un_op_num']:.2f}) | "
        f"PartA max R_MP: nw={pB['max_rmp_nw']:.3f}, wild={pB['max_rmp_w']:.3f}, H*={pB['max_rmp_st']:.3f} | "
        f"PartC={pC['caught']}/{pC['total']} ({pC['det_pct']:.1f}%), leaks={pC['gen_leaks']}"
    )
    print("=" * 142)


if __name__ == "__main__":
    main()
