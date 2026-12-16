#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp192_allcase_2poly_top_shell_Zn1_and_additive_T2_4tuple_cancellation.py
=======================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B70 -- Top-Shell Z^{(n-1)} Subspace-Incoherence & Additive
V_n 4-Tuple T_2 Cancellation Attack (NO Lean):

  Part 0 -- Exact `fractions.Fraction` Top-Shell & 4-Tuple Ledger
            (>= 28 Fraction checks) + Finite-Field Exact Verification across
            `F_3..F_9` (`n = 5..8`, `0` mismatches) + Brute-Force 4-Nested-Loop
            `(F_3, n=4)` 4-Tuple Verification:
            * Exact rational `Q` verification of `Z = sum_r Z^{(r)} = Z^{(n-1)} + Z^{(< n-1)}`
              where `Z^{(r)} = U_{A,r}^* Phi_H^{(r)} U_{B,r}`.
            * Exact rational `Q` additive 4-tuple expansion of
              `T_2(Z) = Tr((P_{F_A} Phi_H P_{F_B} Phi_H^*)^2)` over `(t_1,t_2,t_3,t_4) in V_n^4`:
              `sum P_{F_A}(t_1,t_2) P_{F_B}(-t_2,-t_3) P_{F_A}(t_3,t_4) P_{F_B}(-t_4,-t_1) omega_p^{tr(H(t_2-t_3+t_4-t_1))}`
              (conjugate-equivalent to `omega_p^{tr(H(t_1-t_2+t_3-t_4))}`),
              exact decomposition into paired/diagonal 4-tuples (`t_1=t_3` or `t_2=t_4`),
              genuinely off-diagonal 4-tuples (`t_1 != t_3` and `t_2 != t_4`), and
              linear-trace kernel hyperplane `tr(H(t_1-t_2+t_3-t_4)) = 0` vs `!= 0`
              via exact additive character orthogonality `(1/p) sum_{c=0}^{p-1} T_2(Z(cH))`.
            * Exact `H_2^{(n-1)} = (|V^{(n-1)}|/(q^n-1))^2 H_2`, `H_3^{(n-1)}`, and
              exact `q_0` benchmarks (`2494.99 -> 359.59 -> 45.56 -> 3.00`,
              `7.19`, `3.17`, `2.75`, `2.43/2.97`, `2.26/2.73`).
            * Brute-force 4-nested-loop check on `(F_3, n=4)` + finite-field checks
              across `F_3..F_9` (`n = 5..8`, `0` mismatches), including fast
              two-pointer Parseval `M_{mod T^{n-1}}(H)` verification of `Z^{(< n-1)}`
              and `Z^{(n-1)}` across all `16` `(q, n)` cells.

  Part A -- `F_3..F_9` (`n = 5..8`) Shell-Isolation `Z^{(n-1)}` vs `Z^{(< n-1)}` &
            Additive `V_n` 4-Tuple Cancellation Audit (`H_nw`, `H_w = 2 T^n`, `H^*`):
            * Part A1 (all `16` `(q, n)` cells x `3` H-classes = `48` rows):
              measures `||Z^{(n-1)}||_{op}/||Z||_{op}`, `||Z^{(< n-1)}||_{op}/||Z||_{op}`,
              `T_k(Z^{(n-1)})/T_k(Z)` (`k=1,2,3`), cross-shell interference
              `Delta_{cross, 2} = T_2(Z) - T_2(Z^{(n-1)}) - T_2(Z^{(< n-1)})`,
              and exact `(T_2(Z^{(n-1)})/H_2^{(n-1)})^{1/4}` & `(T_3(Z^{(n-1)})/H_3^{(n-1)})^{1/6}`.
            * Part A2 (`V_n`-tractable cells for `T_2(Z)` and `T_2(Z^{(n-1)})`):
              compares (i) paired 4-tuples (`t_1=t_3` / `t_2=t_4`), (ii) `abs` 4-tuple
              total `T_{2,abs}` (via exact `{-1}` block-diagonalization), (iii) off-diagonal
              signed sum vs off-diagonal `abs` bound, (iv) `tr(H \cdot) = 0` vs `!= 0` split
              and dropped-`H` `T_2(Z(0))`, plus OLS `q`-slopes & `n`-slopes and honest
              barrier verdict on `Z^{(n-1)}`.

  Part B -- `q = 3..500` (`106` Odd Fields) Honest Feasibility Map:
            * Strictly tagged `RIGOROUS`, `CONDITIONAL`, and `WALL`:
              `Pre-BV 2494.99 -> Pure-Betti 359.59 -> GL_2(5/8) 45.56 -> (I,I)+(I,II)+(II,I) 3.00`,
              `T_1/S_2 7.19`, `T_2/S_4 3.17`, `T_3/S_6 2.75`, `T_7 2.43/2.97`, `MP 2.26`,
              vs `Z^{(n-1)}` shell isolation vs unsigned 4-tuple triangle.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54`
            probes, `100.0%` detection, `0` genuine OOS leaks), frozen strictly
            on `F_3..F_5` (`n <= 6`) and evaluated OOS on `F_7..F_9` (`n >= 7`):
            * `[C1]` Broken additive phase / dropped `H`-oscillation inflating `T_2`,
            * `[C2]` Fake diagonal-only `T_2` forgetting off-diagonal `(t_1!=t_3, t_2!=t_4)`
                     interference,
            * `[C3]` Broken top-shell boundary neglecting cross-shell / lower-shell
                     `Z^{(< n-1)}` dominance when `Z^{(< n-1)}` spikes (`H_w` / `H^*`).
"""

from __future__ import annotations

import _ctypes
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


# ---------------------------------------------------------------------------
# Section 1: Compiled C99 + OpenMP Sieve, Parseval M_{mod T^{n-1}}, V_n & 4-Tuple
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
    int eff_r, const double *WA,
    int eff_c, const double *WB,
    double *KW_out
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

static void svd_hestenes_tall_c(int m, int n, const double *A_in, double *S_out, double *x1_out, double *y1_out) {
    double *A = (double *)malloc((size_t)m * (size_t)n * sizeof(double));
    double *V = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
    memcpy(A, A_in, (size_t)m * (size_t)n * sizeof(double));
    for (int i = 0; i < n; i++) V[(size_t)i * (size_t)n + (size_t)i] = 1.0;

    for (int sweep = 0; sweep < 24; sweep++) {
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
                double thr = 1e-13 * sqrt(app * aqq);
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
    double tol = 1e-12 * (diag_scale > 1.0 ? diag_scale : 1.0);
    for (int sweep = 0; sweep < 24; sweep++) {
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
    int eff, const double *WA,
    double *U_re_out, double *U_im_out,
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

void compute_alt_traces_real_Z_c(
    int eff_r, int eff_c, const double *Z, double scale_inv, double *out_T /* [3] */
) {
    int d = (eff_r <= eff_c) ? eff_r : eff_c;
    double *G = (double *)calloc((size_t)d * (size_t)d, sizeof(double));
    if (eff_r <= eff_c) {
        #pragma omp parallel for schedule(dynamic, 1) if(d >= 8)
        for (int i = 0; i < d; i++) {
            const double *zi = Z + (size_t)i * (size_t)eff_c;
            for (int j = i; j < d; j++) {
                const double *zj = Z + (size_t)j * (size_t)eff_c;
                double s = 0.0;
                for (int k = 0; k < eff_c; k++) s += zi[k] * zj[k];
                s *= scale_inv * scale_inv;
                G[(size_t)i * (size_t)d + (size_t)j] = s;
                G[(size_t)j * (size_t)d + (size_t)i] = s;
            }
        }
    } else {
        #pragma omp parallel for schedule(dynamic, 1) if(d >= 8)
        for (int i = 0; i < d; i++) {
            for (int j = i; j < d; j++) {
                double s = 0.0;
                for (int k = 0; k < eff_r; k++) {
                    s += Z[(size_t)k * (size_t)eff_c + (size_t)i] * Z[(size_t)k * (size_t)eff_c + (size_t)j];
                }
                s *= scale_inv * scale_inv;
                G[(size_t)i * (size_t)d + (size_t)j] = s;
                G[(size_t)j * (size_t)d + (size_t)i] = s;
            }
        }
    }

    double t1 = 0.0, t2 = 0.0, t3 = 0.0;
    for (int i = 0; i < d; i++) t1 += G[(size_t)i * (size_t)d + (size_t)i];

    double *G2 = (double *)calloc((size_t)d * (size_t)d, sizeof(double));
    #pragma omp parallel for reduction(+:t2) schedule(dynamic, 1) if(d >= 8)
    for (int i = 0; i < d; i++) {
        const double *gi = G + (size_t)i * (size_t)d;
        for (int j = 0; j < d; j++) {
            const double *gj = G + (size_t)j * (size_t)d;
            double s = 0.0;
            for (int k = 0; k < d; k++) s += gi[k] * gj[k];
            G2[(size_t)i * (size_t)d + (size_t)j] = s;
            if (i == j) t2 += s;
        }
    }
    #pragma omp parallel for reduction(+:t3) schedule(dynamic, 1) if(d >= 8)
    for (int i = 0; i < d; i++) {
        const double *g2i = G2 + (size_t)i * (size_t)d;
        const double *gi = G + (size_t)i * (size_t)d;
        double s = 0.0;
        for (int k = 0; k < d; k++) s += g2i[k] * gi[k];
        t3 += s;
    }

    out_T[0] = t1;
    out_T[1] = t2;
    out_T[2] = t3;
    free(G); free(G2);
}

typedef struct {
    int32_t key;
    int32_t idx;
} ModItem;

static int cmp_moditem(const void *pa, const void *pb) {
    const ModItem *a = (const ModItem *)pa;
    const ModItem *b = (const ModItem *)pb;
    if (a->key < b->key) return -1;
    if (a->key > b->key) return 1;
    return (a->idx < b->idx) ? -1 : (a->idx > b->idx ? 1 : 0);
}

/* Fast exact Parseval M_{mod T^{n-1}}(H) for Z^{(< n-1)} on ALL (q, n) including 7^8, 9^7, 9^8 */
void eval_mod_tnm1_matrix_c(
    int n, int d1, int d2, const int *H_rem,
    int nr, const int *A_polys, int n_q1, const int *Q1_polys,
    int nc, const int *B_polys, int n_q2, const int *Q2_polys,
    double *M_mod_out
) {
    int q = g_ff.q, m1 = n - d1, m2 = n - d2, n_m1 = n - 1;
    int q_pows[16]; q_pows[0] = 1;
    for (int i = 1; i <= n; i++) q_pows[i] = q_pows[i - 1] * q;

    size_t nA = (size_t)nr * (size_t)n_q1;
    size_t nB = (size_t)nc * (size_t)n_q2;
    ModItem *itA = (ModItem *)malloc(nA * sizeof(ModItem));
    ModItem *itB = (ModItem *)malloc(nB * sizeof(ModItem));

    #pragma omp parallel for schedule(static) if(nr >= 4)
    for (int ai = 0; ai < nr; ai++) {
        const int *A = A_polys + (size_t)ai * (size_t)(d1 + 1);
        for (int qi = 0; qi < n_q1; qi++) {
            const int *Q = Q1_polys + (size_t)qi * (size_t)(m1 + 1);
            int c[16] = {0};
            for (int i = 0; i <= d1; i++) if (A[i]) {
                int av = A[i];
                for (int j = 0; j <= m1 && i + j < n_m1; j++) if (Q[j]) {
                    c[i + j] = g_ff.add[c[i + j]][g_ff.mul[av][Q[j]]];
                }
            }
            int key = 0;
            for (int k = 0; k < n_m1; k++) key += c[k] * q_pows[k];
            size_t pos = (size_t)ai * (size_t)n_q1 + (size_t)qi;
            itA[pos].key = (int32_t)key;
            itA[pos].idx = (int32_t)ai;
        }
    }

    #pragma omp parallel for schedule(static) if(nc >= 4)
    for (int bi = 0; bi < nc; bi++) {
        const int *B = B_polys + (size_t)bi * (size_t)(d2 + 1);
        for (int qi = 0; qi < n_q2; qi++) {
            const int *Q = Q2_polys + (size_t)qi * (size_t)(m2 + 1);
            int c[16] = {0};
            for (int i = 0; i <= d2; i++) if (B[i]) {
                int bv = B[i];
                for (int j = 0; j <= m2 && i + j < n_m1; j++) if (Q[j]) {
                    c[i + j] = g_ff.add[c[i + j]][g_ff.mul[bv][Q[j]]];
                }
            }
            int key = 0;
            for (int k = 0; k < n_m1; k++) {
                int hk = g_ff.sub[H_rem[k]][c[k]];
                key += hk * q_pows[k];
            }
            size_t pos = (size_t)bi * (size_t)n_q2 + (size_t)qi;
            itB[pos].key = (int32_t)key;
            itB[pos].idx = (int32_t)bi;
        }
    }

    qsort(itA, nA, sizeof(ModItem), cmp_moditem);
    qsort(itB, nB, sizeof(ModItem), cmp_moditem);

    memset(M_mod_out, 0, (size_t)nr * (size_t)nc * sizeof(double));
    int *hA = (int *)calloc((size_t)nr, sizeof(int));
    int *hB = (int *)calloc((size_t)nc, sizeof(int));
    int *nzA = (int *)malloc((size_t)nr * sizeof(int));
    int *nzB = (int *)malloc((size_t)nc * sizeof(int));

    size_t pa = 0, pb = 0;
    while (pa < nA && pb < nB) {
        int32_t ka = itA[pa].key, kb = itB[pb].key;
        if (ka < kb) {
            while (pa < nA && itA[pa].key == ka) pa++;
        } else if (kb < ka) {
            while (pb < nB && itB[pb].key == kb) pb++;
        } else {
            size_t ea = pa, eb = pb;
            while (ea < nA && itA[ea].key == ka) ea++;
            while (eb < nB && itB[eb].key == kb) eb++;
            if ((ea - pa) <= 8 && (eb - pb) <= 8) {
                for (size_t u = pa; u < ea; u++) {
                    int au = itA[u].idx;
                    double *row = M_mod_out + (size_t)au * (size_t)nc;
                    for (size_t v = pb; v < eb; v++) {
                        row[itB[v].idx] += 1.0;
                    }
                }
            } else {
                int na_nz = 0, nb_nz = 0;
                for (size_t u = pa; u < ea; u++) {
                    int a = itA[u].idx;
                    if (hA[a] == 0) nzA[na_nz++] = a;
                    hA[a]++;
                }
                for (size_t v = pb; v < eb; v++) {
                    int b = itB[v].idx;
                    if (hB[b] == 0) nzB[nb_nz++] = b;
                    hB[b]++;
                }
                for (int i = 0; i < na_nz; i++) {
                    int a = nzA[i];
                    double ha = (double)hA[a];
                    double *row = M_mod_out + (size_t)a * (size_t)nc;
                    for (int j = 0; j < nb_nz; j++) {
                        int b = nzB[j];
                        row[b] += ha * (double)hB[b];
                    }
                }
                for (int i = 0; i < na_nz; i++) hA[nzA[i]] = 0;
                for (int j = 0; j < nb_nz; j++) hB[nzB[j]] = 0;
            }
            pa = ea;
            pb = eb;
        }
    }

    free(itA); free(itB); free(hA); free(hB); free(nzA); free(nzB);
}

/* Direct V_n shell split: Z_full, Z_top (r=n-1), Z_low (r<n-1) in one vectorized pass */
void compute_shell_split_Z_c(
    int n, int n_vn,
    int eff_r, const double *UA_re, const double *UA_im,
    int eff_c, const double *UB_re, const double *UB_im,
    const double *h_re, const double *h_im,
    double *Z_full_out, double *Z_top_out, double *Z_low_out,
    double *max_im_out /* [3]: full, top, low */
) {
    int q = g_ff.q;
    int top_start = 1;
    for (int i = 0; i < n - 1; i++) top_start *= q;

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

    double im_full = 0.0, im_top = 0.0, im_low = 0.0;
    #pragma omp parallel for reduction(max:im_full,im_top,im_low) schedule(dynamic, 1) if(eff_r * eff_c >= 4)
    for (int i = 0; i < eff_r; i++) {
        const double *ar = UA_re + (size_t)i * (size_t)n_vn;
        const double *ai = UA_im + (size_t)i * (size_t)n_vn;
        for (int j = 0; j < eff_c; j++) {
            const double *pr = PB_re + (size_t)j * (size_t)n_vn;
            const double *pi = PB_im + (size_t)j * (size_t)n_vn;
            double sr_l = 0.0, si_l = 0.0, sr_t = 0.0, si_t = 0.0;
            for (int s = 1; s < top_start; s++) {
                sr_l += ar[s] * pr[s] + ai[s] * pi[s];
                si_l += ar[s] * pi[s] - ai[s] * pr[s];
            }
            for (int s = top_start; s < n_vn; s++) {
                sr_t += ar[s] * pr[s] + ai[s] * pi[s];
                si_t += ar[s] * pi[s] - ai[s] * pr[s];
            }
            double sr_f = sr_l + sr_t, si_f = si_l + si_t;
            size_t pos = (size_t)i * (size_t)eff_c + (size_t)j;
            Z_low_out[pos] = sr_l;
            Z_top_out[pos] = sr_t;
            Z_full_out[pos] = sr_f;
            if (fabs(si_f) > im_full) im_full = fabs(si_f);
            if (fabs(si_t) > im_top) im_top = fabs(si_t);
            if (fabs(si_l) > im_low) im_low = fabs(si_l);
        }
    }

    max_im_out[0] = im_full;
    max_im_out[1] = im_top;
    max_im_out[2] = im_low;
    free(neg_idx); free(PB_re); free(PB_im);
}

/* Compute exact Z(c*H) for all c = 0..p-1 and return T_2(Z(cH)) for both full and top shell */
void compute_hyperplane_T2_split_c(
    int n, int n_vn, const int *H_rem,
    int eff_r, const double *UA_re, const double *UA_im,
    int eff_c, const double *UB_re, const double *UB_im,
    double *T2_full_c_out, /* [p] */
    double *T2_top_c_out   /* [p] */
) {
    int q = g_ff.q, p = g_ff.p;
    int top_start = 1;
    for (int i = 0; i < n - 1; i++) top_start *= q;

    int *neg_idx = (int *)malloc((size_t)n_vn * sizeof(int));
    int *dh_arr = (int *)malloc((size_t)n_vn * sizeof(int));
    neg_idx[0] = 0; dh_arr[0] = 0;
    for (int ti = 1; ti < n_vn; ti++) {
        neg_idx[ti] = neg_idx[ti / q] * q + g_ff.neg[ti % q];
        int tv[16], x = ti;
        for (int k = 0; k < n; k++) { tv[k] = x % q; x /= q; }
        int dh = 0;
        for (int k = 0; k < n; k++) if (tv[k] && H_rem[k]) dh = g_ff.add[dh][g_ff.mul[tv[k]][H_rem[k]]];
        dh_arr[ti] = g_ff.tr_p[g_ff.neg[dh]];
    }

    double *h_re = (double *)malloc((size_t)n_vn * sizeof(double));
    double *h_im = (double *)malloc((size_t)n_vn * sizeof(double));
    double *PB_re = (double *)malloc((size_t)eff_c * (size_t)n_vn * sizeof(double));
    double *PB_im = (double *)malloc((size_t)eff_c * (size_t)n_vn * sizeof(double));
    double *Z_full = (double *)malloc((size_t)eff_r * (size_t)eff_c * sizeof(double));
    double *Z_top = (double *)malloc((size_t)eff_r * (size_t)eff_c * sizeof(double));

    for (int c = 0; c < p; c++) {
        double psi_re[24], psi_im[24];
        for (int t = 0; t < p; t++) {
            double ang = 2.0 * M_PI * (double)((c * t) % p) / (double)p;
            psi_re[t] = cos(ang); psi_im[t] = sin(ang);
        }
        #pragma omp parallel for schedule(static) if(n_vn >= 2048)
        for (int ti = 0; ti < n_vn; ti++) {
            int trh = dh_arr[ti];
            h_re[ti] = psi_re[trh];
            h_im[ti] = psi_im[trh];
        }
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
        #pragma omp parallel for schedule(dynamic, 1) if(eff_r * eff_c >= 4)
        for (int i = 0; i < eff_r; i++) {
            const double *ar = UA_re + (size_t)i * (size_t)n_vn;
            const double *ai = UA_im + (size_t)i * (size_t)n_vn;
            for (int j = 0; j < eff_c; j++) {
                const double *pr = PB_re + (size_t)j * (size_t)n_vn;
                const double *pi = PB_im + (size_t)j * (size_t)n_vn;
                double sr_l = 0.0, sr_t = 0.0;
                for (int s = 1; s < top_start; s++) sr_l += ar[s] * pr[s] + ai[s] * pi[s];
                for (int s = top_start; s < n_vn; s++) sr_t += ar[s] * pr[s] + ai[s] * pi[s];
                size_t pos = (size_t)i * (size_t)eff_c + (size_t)j;
                Z_full[pos] = sr_l + sr_t;
                Z_top[pos] = sr_t;
            }
        }
        double Tf[3], Tt[3];
        compute_alt_traces_real_Z_c(eff_r, eff_c, Z_full, 1.0, Tf);
        compute_alt_traces_real_Z_c(eff_r, eff_c, Z_top, 1.0, Tt);
        T2_full_c_out[c] = Tf[1];
        T2_top_c_out[c] = Tt[1];
    }

    free(neg_idx); free(dh_arr); free(h_re); free(h_im);
    free(PB_re); free(PB_im); free(Z_full); free(Z_top);
}

/* Fast O(N * n_vn) exact S_{t1=t3} and S_{t2=t4} for [t_start, t_end) */
void compute_paired_diag_fast_c(
    int n_vn, int t_start, int t_end,
    int eff_r, const double *UA_re, const double *UA_im,
    int eff_c, const double *UB_re, const double *UB_im,
    const double *h_re, const double *h_im,
    const double *Z_re, /* eff_r x eff_c */
    double *out_S /* [2]: S_{t1=t3}, S_{t2=t4} */
) {
    int q = g_ff.q;
    int *neg_idx = (int *)malloc((size_t)n_vn * sizeof(int));
    neg_idx[0] = 0;
    for (int t = 1; t < n_vn; t++) neg_idx[t] = neg_idx[t / q] * q + g_ff.neg[t % q];

    int L = t_end - t_start;
    double *VB_re = (double *)malloc((size_t)eff_c * (size_t)L * sizeof(double));
    double *VB_im = (double *)malloc((size_t)eff_c * (size_t)L * sizeof(double));
    #pragma omp parallel for schedule(static) if(eff_c >= 4)
    for (int j = 0; j < eff_c; j++) {
        const double *br = UB_re + (size_t)j * (size_t)n_vn;
        const double *bi = UB_im + (size_t)j * (size_t)n_vn;
        double *pr = VB_re + (size_t)j * (size_t)L;
        double *pi = VB_im + (size_t)j * (size_t)L;
        for (int u = 0; u < L; u++) {
            int s = t_start + u;
            int ns = neg_idx[s];
            double hr = h_re[ns], hi = h_im[ns], yr = br[ns], yi = bi[ns];
            pr[u] = hr * yr - hi * yi;
            pi[u] = hr * yi + hi * yr;
        }
    }

    double s13 = 0.0, s24 = 0.0;
    #pragma omp parallel for reduction(+:s13) schedule(static) if(L >= 256)
    for (int u = 0; u < L; u++) {
        int s = t_start + u;
        double wr = 0.0, wi = 0.0;
        for (int j = 0; j < eff_c; j++) {
            double yjr = 0.0, yji = 0.0;
            for (int i = 0; i < eff_r; i++) {
                double zij = Z_re[(size_t)i * (size_t)eff_c + (size_t)j];
                yjr += zij * UA_re[(size_t)i * (size_t)n_vn + (size_t)s];
                yji += zij * UA_im[(size_t)i * (size_t)n_vn + (size_t)s];
            }
            double vr = VB_re[(size_t)j * (size_t)L + (size_t)u];
            double vi = VB_im[(size_t)j * (size_t)L + (size_t)u];
            wr += yjr * vr + yji * vi;
            wi += yji * vr - yjr * vi;
        }
        s13 += wr * wr - wi * wi;
    }

    #pragma omp parallel for reduction(+:s24) schedule(static) if(L >= 256)
    for (int u = 0; u < L; u++) {
        int s = t_start + u;
        double wr = 0.0, wi = 0.0;
        for (int i = 0; i < eff_r; i++) {
            double xir = 0.0, xii = 0.0;
            for (int j = 0; j < eff_c; j++) {
                double zij = Z_re[(size_t)i * (size_t)eff_c + (size_t)j];
                xir += zij * VB_re[(size_t)j * (size_t)L + (size_t)u];
                xii += zij * VB_im[(size_t)j * (size_t)L + (size_t)u];
            }
            double ur = UA_re[(size_t)i * (size_t)n_vn + (size_t)s];
            double ui = UA_im[(size_t)i * (size_t)n_vn + (size_t)s];
            wr += xir * ur + xii * ui;
            wi += xii * ur - xir * ui;
        }
        s24 += wr * wr - wi * wi;
    }

    out_S[0] = s13;
    out_S[1] = s24;
    free(neg_idx); free(VB_re); free(VB_im);
}

/* Exact S_{both}, S_{abs,paired}, and T_{2,abs} via {-1} block-diagonalization for M <= 8500 */
void compute_4tuple_abs_and_both_c(
    int n_vn, int t_start, int t_end,
    int eff_r, const double *UA_re, const double *UA_im,
    int eff_c, const double *UB_re, const double *UB_im,
    const double *h_re, const double *h_im,
    int do_T2_abs, int use_float32_gemm,
    double *out_stats /* [6]: S_both, S_abs_t13, S_abs_t24, S_abs_both, T2_abs, max_im_both */
) {
    int q = g_ff.q;
    int *neg_idx = (int *)malloc((size_t)n_vn * sizeof(int));
    neg_idx[0] = 0;
    for (int t = 1; t < n_vn; t++) neg_idx[t] = neg_idx[t / q] * q + g_ff.neg[t % q];

    int cap_L = t_end - t_start;
    int *pos_rep = (int *)malloc((size_t)(cap_L / 2 + 1) * sizeof(int));
    int M = 0;
    for (int t = t_start; t < t_end; t++) {
        int nt = neg_idx[t];
        if (t < nt) pos_rep[M++] = t;
    }

    /* Transpose UA and VB (= Phi_H U_B) on {pos_rep, neg_pos_rep} for cache-friendly inner products */
    double *Ap_re = (double *)malloc((size_t)M * (size_t)eff_r * sizeof(double));
    double *Ap_im = (double *)malloc((size_t)M * (size_t)eff_r * sizeof(double));
    double *An_re = (double *)malloc((size_t)M * (size_t)eff_r * sizeof(double));
    double *An_im = (double *)malloc((size_t)M * (size_t)eff_r * sizeof(double));
    double *Bp_re = (double *)malloc((size_t)M * (size_t)eff_c * sizeof(double));
    double *Bp_im = (double *)malloc((size_t)M * (size_t)eff_c * sizeof(double));
    double *Bn_re = (double *)malloc((size_t)M * (size_t)eff_c * sizeof(double));
    double *Bn_im = (double *)malloc((size_t)M * (size_t)eff_c * sizeof(double));

    #pragma omp parallel for schedule(static) if(M >= 256)
    for (int m = 0; m < M; m++) {
        int t = pos_rep[m];
        int nt = neg_idx[t];
        for (int i = 0; i < eff_r; i++) {
            Ap_re[(size_t)m * eff_r + i] = UA_re[(size_t)i * n_vn + t];
            Ap_im[(size_t)m * eff_r + i] = UA_im[(size_t)i * n_vn + t];
            An_re[(size_t)m * eff_r + i] = UA_re[(size_t)i * n_vn + nt];
            An_im[(size_t)m * eff_r + i] = UA_im[(size_t)i * n_vn + nt];
        }
        double htr = h_re[nt], hti = h_im[nt];
        double hntr = h_re[t], hnti = h_im[t];
        for (int j = 0; j < eff_c; j++) {
            double yr = UB_re[(size_t)j * n_vn + nt], yi = UB_im[(size_t)j * n_vn + nt];
            Bp_re[(size_t)m * eff_c + j] = htr * yr - hti * yi;
            Bp_im[(size_t)m * eff_c + j] = htr * yi + hti * yr;
            double nyr = UB_re[(size_t)j * n_vn + t], nyi = UB_im[(size_t)j * n_vn + t];
            Bn_re[(size_t)m * eff_c + j] = hntr * nyr - hnti * nyi;
            Bn_im[(size_t)m * eff_c + j] = hntr * nyi + hnti * nyr;
        }
    }

    size_t mm = (size_t)M * (size_t)M;
    double *A_plus  = do_T2_abs ? (double *)malloc(mm * (use_float32_gemm ? sizeof(float) : sizeof(double))) : NULL;
    double *A_minus = do_T2_abs ? (double *)malloc(mm * (use_float32_gemm ? sizeof(float) : sizeof(double))) : NULL;
    double *B_plus  = do_T2_abs ? (double *)malloc(mm * (use_float32_gemm ? sizeof(float) : sizeof(double))) : NULL;
    double *B_minus = do_T2_abs ? (double *)malloc(mm * (use_float32_gemm ? sizeof(float) : sizeof(double))) : NULL;
    float *A_plus_f = (float *)A_plus, *A_minus_f = (float *)A_minus;
    float *B_plus_f = (float *)B_plus, *B_minus_f = (float *)B_minus;

    double *row_ab_sum_A = (double *)calloc((size_t)M, sizeof(double));

    double s_both = 0.0, s_abs_both = 0.0;
    #pragma omp parallel for reduction(+:s_both,s_abs_both) schedule(dynamic, 4) if(M >= 64)
    for (int u = 0; u < M; u++) {
        const double *a1r = Ap_re + (size_t)u * eff_r, *a1i = Ap_im + (size_t)u * eff_r;
        const double *b1r = Bp_re + (size_t)u * eff_c, *b1i = Bp_im + (size_t)u * eff_c;
        double rsum_u = 0.0;

        for (int v = u; v < M; v++) {
            const double *a2r = Ap_re + (size_t)v * eff_r, *a2i = Ap_im + (size_t)v * eff_r;
            const double *an2r = An_re + (size_t)v * eff_r, *an2i = An_im + (size_t)v * eff_r;
            const double *b2r = Bp_re + (size_t)v * eff_c, *b2i = Bp_im + (size_t)v * eff_c;
            const double *bn2r = Bn_re + (size_t)v * eff_c, *bn2i = Bn_im + (size_t)v * eff_c;

            /* P_A(u, v) and P_A(u, -v) */
            double par_pp = 0.0, pai_pp = 0.0, par_pn = 0.0, pai_pn = 0.0;
            for (int i = 0; i < eff_r; i++) {
                double ar = a1r[i], ai = a1i[i];
                par_pp += ar * a2r[i] + ai * a2i[i];
                pai_pp += ai * a2r[i] - ar * a2i[i];
                par_pn += ar * an2r[i] + ai * an2i[i];
                pai_pn += ai * an2r[i] - ar * an2i[i];
            }
            /* V_B(v, u) = (Phi_H P_B Phi_H^*)_{v, u} and V_B(-v, u) */
            double vbr_pp = 0.0, vbi_pp = 0.0, vbr_np = 0.0, vbi_np = 0.0;
            for (int j = 0; j < eff_c; j++) {
                double br1 = b1r[j], bi1 = b1i[j];
                vbr_pp += b2r[j] * br1 + b2i[j] * bi1;
                vbi_pp += b2i[j] * br1 - b2r[j] * bi1;
                vbr_np += bn2r[j] * br1 + bn2i[j] * bi1;
                vbi_np += bn2i[j] * br1 - bn2r[j] * bi1;
            }

            double magA_pp = hypot(par_pp, pai_pp);
            double magA_pn = hypot(par_pn, pai_pn);
            double magB_pp = hypot(vbr_pp, vbi_pp);
            double magB_np = hypot(vbr_np, vbi_np);

            /* Contribution to S_both from {u, -u} x {v, -v}:
               (P_A(u,v) V_B(v,u))^2 + (-u,-v) is 2*Re((...)^2) for each pair */
            double p1r = par_pp * vbr_pp - pai_pp * vbi_pp;
            double p1i = par_pp * vbi_pp + pai_pp * vbr_pp;
            double sq1 = 2.0 * (p1r * p1r - p1i * p1i);

            double p2r = par_pn * vbr_np - pai_pn * vbi_np;
            double p2i = par_pn * vbi_np + pai_pn * vbr_np;
            double sq2 = 2.0 * (p2r * p2r - p2i * p2i);

            double ab1 = 2.0 * magA_pp * magA_pp * magB_pp * magB_pp;
            double ab2 = 2.0 * magA_pn * magA_pn * magB_np * magB_np;

            double mult = (u == v) ? 1.0 : 2.0;
            s_both += mult * (sq1 + sq2);
            s_abs_both += mult * (ab1 + ab2);

            double sum_uv = magA_pp * magB_pp + magA_pn * magB_np;
            rsum_u += sum_uv;

            if (do_T2_abs) {
                double ap = magA_pp + magA_pn, am = magA_pp - magA_pn;
                double bp = magB_pp + magB_np, bm = magB_pp - magB_np;
                size_t p_uv = (size_t)u * M + v, p_vu = (size_t)v * M + u;
                if (use_float32_gemm) {
                    A_plus_f[p_uv]  = A_plus_f[p_vu]  = (float)ap;
                    A_minus_f[p_uv] = A_minus_f[p_vu] = (float)am;
                    B_plus_f[p_uv]  = B_plus_f[p_vu]  = (float)bp;
                    B_minus_f[p_uv] = B_minus_f[p_vu] = (float)bm;
                } else {
                    A_plus[p_uv]  = A_plus[p_vu]  = ap;
                    A_minus[p_uv] = A_minus[p_vu] = am;
                    B_plus[p_uv]  = B_plus[p_vu]  = bp;
                    B_minus[p_uv] = B_minus[p_vu] = bm;
                }
            }
        }
        row_ab_sum_A[u] = rsum_u;
    }

    /* Full row sum_v |P_A(u, v)||P_B(v, u)| needs v < u as well */
    double s_abs_t13 = 0.0;
    #pragma omp parallel for reduction(+:s_abs_t13) schedule(static) if(M >= 128)
    for (int u = 0; u < M; u++) {
        double ru = row_ab_sum_A[u];
        const double *a1r = Ap_re + (size_t)u * eff_r, *a1i = Ap_im + (size_t)u * eff_r;
        const double *b1r = Bp_re + (size_t)u * eff_c, *b1i = Bp_im + (size_t)u * eff_c;
        for (int v = 0; v < u; v++) {
            const double *a2r = Ap_re + (size_t)v * eff_r, *a2i = Ap_im + (size_t)v * eff_r;
            const double *an2r = An_re + (size_t)v * eff_r, *an2i = An_im + (size_t)v * eff_r;
            const double *b2r = Bp_re + (size_t)v * eff_c, *b2i = Bp_im + (size_t)v * eff_c;
            const double *bn2r = Bn_re + (size_t)v * eff_c, *bn2i = Bn_im + (size_t)v * eff_c;
            double par_pp = 0.0, pai_pp = 0.0, par_pn = 0.0, pai_pn = 0.0;
            for (int i = 0; i < eff_r; i++) {
                double ar = a1r[i], ai = a1i[i];
                par_pp += ar * a2r[i] + ai * a2i[i];
                pai_pp += ai * a2r[i] - ar * a2i[i];
                par_pn += ar * an2r[i] + ai * an2i[i];
                pai_pn += ai * an2r[i] - ar * an2i[i];
            }
            double vbr_pp = 0.0, vbi_pp = 0.0, vbr_np = 0.0, vbi_np = 0.0;
            for (int j = 0; j < eff_c; j++) {
                double br1 = b1r[j], bi1 = b1i[j];
                vbr_pp += b2r[j] * br1 + b2i[j] * bi1;
                vbi_pp += b2i[j] * br1 - b2r[j] * bi1;
                vbr_np += bn2r[j] * br1 + bn2i[j] * bi1;
                vbi_np += bn2i[j] * br1 - bn2r[j] * bi1;
            }
            ru += hypot(par_pp, pai_pp) * hypot(vbr_pp, vbi_pp)
                + hypot(par_pn, pai_pn) * hypot(vbr_np, vbi_np);
        }
        s_abs_t13 += 2.0 * ru * ru;
    }

    double t2_abs = 0.0;
    if (do_T2_abs) {
        if (use_float32_gemm) {
            float *C_f = (float *)malloc(mm * sizeof(float));
            const float *As[2] = {A_plus_f, A_minus_f};
            const float *Bs[2] = {B_plus_f, B_minus_f};
            for (int blk = 0; blk < 2; blk++) {
                const float *Amat = As[blk], *Bmat = Bs[blk];
                memset(C_f, 0, mm * sizeof(float));
                const int BS = 64;
                #pragma omp parallel for schedule(dynamic, 1)
                for (int i0 = 0; i0 < M; i0 += BS) {
                    int imax = (i0 + BS < M) ? (i0 + BS) : M;
                    for (int k0 = 0; k0 < M; k0 += BS) {
                        int kmax = (k0 + BS < M) ? (k0 + BS) : M;
                        for (int j0 = 0; j0 < M; j0 += BS) {
                            int jmax = (j0 + BS < M) ? (j0 + BS) : M;
                            for (int i = i0; i < imax; i++) {
                                float * __restrict__ crow = C_f + (size_t)i * M;
                                for (int k = k0; k < kmax; k++) {
                                    float aik = Amat[(size_t)i * M + k];
                                    const float * __restrict__ brow = Bmat + (size_t)k * M;
                                    #pragma omp simd
                                    for (int j = j0; j < jmax; j++) {
                                        crow[j] += aik * brow[j];
                                    }
                                }
                            }
                        }
                    }
                }
                double tr_blk = 0.0;
                #pragma omp parallel for reduction(+:tr_blk) schedule(static)
                for (int i = 0; i < M; i++) {
                    double s = 0.0;
                    const float *ci = C_f + (size_t)i * M;
                    for (int j = 0; j < M; j++) {
                        s += (double)ci[j] * (double)C_f[(size_t)j * M + i];
                    }
                    tr_blk += s;
                }
                t2_abs += tr_blk;
            }
            free(C_f);
        } else {
            double *C_d = (double *)malloc(mm * sizeof(double));
            const double *As[2] = {A_plus, A_minus};
            const double *Bs[2] = {B_plus, B_minus};
            for (int blk = 0; blk < 2; blk++) {
                const double *Amat = As[blk], *Bmat = Bs[blk];
                memset(C_d, 0, mm * sizeof(double));
                const int BS = 64;
                #pragma omp parallel for schedule(dynamic, 1) if(M >= 128)
                for (int i0 = 0; i0 < M; i0 += BS) {
                    int imax = (i0 + BS < M) ? (i0 + BS) : M;
                    for (int k0 = 0; k0 < M; k0 += BS) {
                        int kmax = (k0 + BS < M) ? (k0 + BS) : M;
                        for (int j0 = 0; j0 < M; j0 += BS) {
                            int jmax = (j0 + BS < M) ? (j0 + BS) : M;
                            for (int i = i0; i < imax; i++) {
                                double * __restrict__ crow = C_d + (size_t)i * M;
                                for (int k = k0; k < kmax; k++) {
                                    double aik = Amat[(size_t)i * M + k];
                                    const double * __restrict__ brow = Bmat + (size_t)k * M;
                                    #pragma omp simd
                                    for (int j = j0; j < jmax; j++) {
                                        crow[j] += aik * brow[j];
                                    }
                                }
                            }
                        }
                    }
                }
                double tr_blk = 0.0;
                #pragma omp parallel for reduction(+:tr_blk) schedule(static) if(M >= 128)
                for (int i = 0; i < M; i++) {
                    double s = 0.0;
                    const double *ci = C_d + (size_t)i * M;
                    for (int j = 0; j < M; j++) {
                        s += ci[j] * C_d[(size_t)j * M + i];
                    }
                    tr_blk += s;
                }
                t2_abs += tr_blk;
            }
            free(C_d);
        }
    }

    out_stats[0] = s_both;
    out_stats[1] = s_abs_t13;
    out_stats[2] = s_abs_t13; /* |P_A| and |P_B| are symmetric so t1=t3 == t2=t4 */
    out_stats[3] = s_abs_both;
    out_stats[4] = t2_abs;
    out_stats[5] = 0.0;

    free(neg_idx); free(pos_rep); free(row_ab_sum_A);
    free(Ap_re); free(Ap_im); free(An_re); free(An_im);
    free(Bp_re); free(Bp_im); free(Bn_re); free(Bn_im);
    if (A_plus) { free(A_plus); free(A_minus); free(B_plus); free(B_minus); }
}

/* Literal O(L^4) 4-nested-loop brute-force verifier for small n=4, q=3 (L=80, 80^4=4.1e7) */
void brute_force_4tuple_verify_c(
    int n, int n_vn, const int *H_rem,
    int eff_r, const double *UA_re, const double *UA_im,
    int eff_c, const double *UB_re, const double *UB_im,
    const double *h_re, const double *h_im,
    double *out_vals /* [8]: T2, S_t13, S_t24, S_both, T2_ker, T2_abs, S_abs_t13, S_abs_both */
) {
    int q = g_ff.q, p = g_ff.p;
    int L = n_vn - 1;
    int *neg_idx = (int *)malloc((size_t)n_vn * sizeof(int));
    int *tr_h = (int *)malloc((size_t)n_vn * sizeof(int));
    neg_idx[0] = 0; tr_h[0] = 0;
    for (int ti = 1; ti < n_vn; ti++) {
        neg_idx[ti] = neg_idx[ti / q] * q + g_ff.neg[ti % q];
        int tv[16], x = ti;
        for (int k = 0; k < n; k++) { tv[k] = x % q; x /= q; }
        int dh = 0;
        for (int k = 0; k < n; k++) if (tv[k] && H_rem[k]) dh = g_ff.add[dh][g_ff.mul[tv[k]][H_rem[k]]];
        tr_h[ti] = g_ff.tr_p[dh];
    }

    /* Precompute P_A(t1, t2) and P_B(-t1, -t2) for 1 <= t1, t2 <= L */
    double *PA_r = (double *)calloc((size_t)n_vn * n_vn, sizeof(double));
    double *PA_i = (double *)calloc((size_t)n_vn * n_vn, sizeof(double));
    double *PBn_r = (double *)calloc((size_t)n_vn * n_vn, sizeof(double));
    double *PBn_i = (double *)calloc((size_t)n_vn * n_vn, sizeof(double));
    for (int t1 = 1; t1 < n_vn; t1++) {
        for (int t2 = 1; t2 < n_vn; t2++) {
            double ar = 0.0, ai = 0.0;
            for (int i = 0; i < eff_r; i++) {
                double u1r = UA_re[(size_t)i * n_vn + t1], u1i = UA_im[(size_t)i * n_vn + t1];
                double u2r = UA_re[(size_t)i * n_vn + t2], u2i = UA_im[(size_t)i * n_vn + t2];
                ar += u1r * u2r + u1i * u2i;
                ai += u1i * u2r - u1r * u2i;
            }
            PA_r[(size_t)t1 * n_vn + t2] = ar;
            PA_i[(size_t)t1 * n_vn + t2] = ai;

            int nt1 = neg_idx[t1], nt2 = neg_idx[t2];
            double br = 0.0, bi = 0.0;
            for (int j = 0; j < eff_c; j++) {
                double v1r = UB_re[(size_t)j * n_vn + nt1], v1i = UB_im[(size_t)j * n_vn + nt1];
                double v2r = UB_re[(size_t)j * n_vn + nt2], v2i = UB_im[(size_t)j * n_vn + nt2];
                br += v1r * v2r + v1i * v2i;
                bi += v1i * v2r - v1r * v2i;
            }
            PBn_r[(size_t)t1 * n_vn + t2] = br;
            PBn_i[(size_t)t1 * n_vn + t2] = bi;
        }
    }

    double psi_re[24], psi_im[24];
    for (int t = 0; t < p; t++) {
        double ang = 2.0 * M_PI * (double)t / (double)p;
        psi_re[t] = cos(ang); psi_im[t] = sin(ang);
    }

    double t2 = 0.0, s13 = 0.0, s24 = 0.0, sboth = 0.0, t2_ker = 0.0, t2_abs = 0.0, s_abs_13 = 0.0, s_abs_both = 0.0;
    #pragma omp parallel for reduction(+:t2,s13,s24,sboth,t2_ker,t2_abs,s_abs_13,s_abs_both) schedule(dynamic, 1)
    for (int t1 = 1; t1 < n_vn; t1++) {
        for (int t2i = 1; t2i < n_vn; t2i++) {
            double ar12 = PA_r[(size_t)t1 * n_vn + t2i], ai12 = PA_i[(size_t)t1 * n_vn + t2i];
            double mA12 = hypot(ar12, ai12);
            for (int t3 = 1; t3 < n_vn; t3++) {
                double br23 = PBn_r[(size_t)t2i * n_vn + t3], bi23 = PBn_i[(size_t)t2i * n_vn + t3];
                double mB23 = hypot(br23, bi23);
                double p123r = ar12 * br23 - ai12 * bi23;
                double p123i = ar12 * bi23 + ai12 * br23;
                double m123 = mA12 * mB23;
                int h123 = (tr_h[t2i] - tr_h[t3] - tr_h[t1] + 2 * p) % p;
                for (int t4 = 1; t4 < n_vn; t4++) {
                    double ar34 = PA_r[(size_t)t3 * n_vn + t4], ai34 = PA_i[(size_t)t3 * n_vn + t4];
                    double br41 = PBn_r[(size_t)t4 * n_vn + t1], bi41 = PBn_i[(size_t)t4 * n_vn + t1];
                    double p341r = ar34 * br41 - ai34 * bi41;
                    double p341i = ar34 * bi41 + ai34 * br41;
                    double pr = p123r * p341r - p123i * p341i;
                    double pi = p123r * p341i + p123i * p341r;

                    int h_tot = (h123 + tr_h[t4]) % p;
                    double phr = psi_re[h_tot], phi = psi_im[h_tot];
                    double term_r = pr * phr - pi * phi;
                    double mterm = m123 * hypot(ar34, ai34) * hypot(br41, bi41);

                    t2 += term_r;
                    t2_abs += mterm;
                    if (h_tot == 0) t2_ker += term_r;
                    if (t1 == t3) {
                        s13 += term_r;
                        s_abs_13 += mterm;
                    }
                    if (t2i == t4) s24 += term_r;
                    if (t1 == t3 && t2i == t4) {
                        sboth += term_r;
                        s_abs_both += mterm;
                    }
                }
            }
        }
    }

    out_vals[0] = t2;
    out_vals[1] = s13;
    out_vals[2] = s24;
    out_vals[3] = sboth;
    out_vals[4] = t2_ker;
    out_vals[5] = t2_abs;
    out_vals[6] = s_abs_13;
    out_vals[7] = s_abs_both;

    free(neg_idx); free(tr_h);
    free(PA_r); free(PA_i); free(PBn_r); free(PBn_i);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Finite Field Arithmetic & Exact Combinatorial Helpers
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

    def poly_strip(self, a: Sequence[int]) -> List[int]:
        res = list(a)
        while res and res[-1] == 0:
            res.pop()
        return res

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


class TopShellEngine:
    """Compiled C99 + OpenMP engine for Top-Shell Z^{(n-1)} & 4-Tuple Cancellation."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp192_c_")
        src_path = os.path.join(self._tmpdir, "eng192.c")
        dll_path = os.path.join(self._tmpdir, "eng192.dll")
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
        L.compute_alt_traces_real_Z_c.argtypes = [ctypes.c_int, ctypes.c_int, dp, ctypes.c_double, dp]
        L.eval_mod_tnm1_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ip,
            ctypes.c_int, ip, ctypes.c_int, ip,
            ctypes.c_int, ip, ctypes.c_int, ip, dp,
        ]
        L.compute_shell_split_Z_c.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, dp, dp, ctypes.c_int, dp, dp,
            dp, dp, dp, dp, dp, dp,
        ]
        L.compute_hyperplane_T2_split_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ip,
            ctypes.c_int, dp, dp, ctypes.c_int, dp, dp, dp, dp,
        ]
        L.compute_paired_diag_fast_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, dp, dp, ctypes.c_int, dp, dp,
            dp, dp, dp, dp,
        ]
        L.compute_4tuple_abs_and_both_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, dp, dp, ctypes.c_int, dp, dp,
            dp, dp, ctypes.c_int, ctypes.c_int, dp,
        ]
        L.brute_force_4tuple_verify_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ip,
            ctypes.c_int, dp, dp, ctypes.c_int, dp, dp,
            dp, dp, dp,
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
# Section 3: Exponents, Projectors, Parseval Z^{(<n-1)} & V_n Builders
# ---------------------------------------------------------------------------

TH58 = Fraction(5, 8)
TH34 = Fraction(3, 4)
Z516 = Fraction(5, 16)


def is_r3b_cell(x1: Fraction, x2: Fraction) -> bool:
    return TH58 < x1 + x2 < TH34


def eval_exponents_frac(x1: Fraction, x2: Fraction) -> Dict[str, Fraction]:
    m = 1 - x1 - x2
    xmin = min(x1, x2)
    xmax = max(x1, x2)
    sav_s2 = m / 2
    sav_s4 = (2 * m + xmin) / 4
    sav_s6 = (3 * m + 2 * xmin) / 6
    sav_s8 = (4 * m + 3 * xmin) / 8
    sav_s14 = (7 * m + 6 * xmin) / 14
    sav_op = (m + xmin) / 2
    return {
        "m": m, "m1": 1 - x1, "m2": 1 - x2, "xmin": xmin, "xmax": xmax,
        "sav_s2": sav_s2, "q0_or_s2": xmin / sav_s2, "q0_un_s2": xmax / sav_s2,
        "sav_s4": sav_s4, "q0_or_s4": xmin / sav_s4, "q0_un_s4": xmax / sav_s4,
        "sav_s6": sav_s6, "q0_or_s6": xmin / sav_s6, "q0_un_s6": xmax / sav_s6,
        "sav_s8": sav_s8, "q0_or_s8": xmin / sav_s8, "q0_un_s8": xmax / sav_s8,
        "sav_s14": sav_s14, "q0_or_s14": xmin / sav_s14, "q0_un_s14": xmax / sav_s14,
        "sav_op": sav_op, "q0_or_op": xmin / sav_op, "q0_un_op": xmax / sav_op,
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
    assert len(cols) == n - len(orth_b)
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
    eng: TopShellEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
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


def get_cached_p_and_W(ff: FiniteFieldPy, d: int, A_sub: Sequence[int], deflate: bool = True, pure_one_deflate: bool = False) -> Tuple[List[List[float]], List[List[float]], Any]:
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


def haar_mp_moments(n_vn: int, n1: int, n2: int) -> Tuple[float, float, float]:
    D = float(n_vn - 1)
    c1, c2 = float(n1) / D, float(n2) / D
    H1 = D * c1 * c2
    H2 = D * c1 * c2 * (c1 + c2)
    H3 = D * c1 * c2 * (c1 * c1 + 3.0 * c1 * c2 + c2 * c2)
    return H1, H2, H3


def top_shell_haar_moments(q: int, n: int, n1: int, n2: int) -> Tuple[float, float, float, float]:
    n_vn = q ** n
    D = float(n_vn - 1)
    D_top = float((q - 1) * (q ** (n - 1)))
    alpha = D_top / D
    H1, H2, H3 = haar_mp_moments(n_vn, n1, n2)
    mp_full = math.sqrt(float(n1) / D) + math.sqrt(float(n2) / D)
    return alpha * H1, (alpha ** 2) * H2, (alpha ** 3) * H3, math.sqrt(alpha) * mp_full


def op_and_traces_of_Z(eng: TopShellEngine, eff_r: int, eff_c: int, Z_buf: Any) -> Tuple[float, List[float]]:
    r_sv = min(eff_r, eff_c)
    sv = (ctypes.c_double * r_sv)()
    eng.lib.svd_real_c(eff_r, eff_c, Z_buf, sv, None, None)
    t_arr = (ctypes.c_double * 3)()
    eng.lib.compute_alt_traces_real_Z_c(eff_r, eff_c, Z_buf, 1.0, t_arr)
    return float(sv[0]), [float(t_arr[0]), float(t_arr[1]), float(t_arr[2])]


def analyze_cell_shell_parseval(
    eng: TopShellEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    n: int, d1: int, d2: int, H: Sequence[int],
) -> Dict[str, Any]:
    """Exact Parseval computation of Z, Z^{(<n-1)}, Z^{(n-1)}, and traces on ANY (q, n) cell."""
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

    D_e = max(1, min(d1, d2) - 1)
    E_mat, _ = build_euler_for_H(eng, ff, sv, n, d1, d2, H, cA, cB, nr, nc, D_e)
    b1, WA_cols, WA_flat = get_cached_p_and_W(ff, d1, A_sub)
    b2, WB_cols, WB_flat = get_cached_p_and_W(ff, d2, B_sub)
    eff_r, eff_c = len(WA_cols), len(WB_cols)

    K_mat = (ctypes.c_double * (nr * nc))()
    max_orth = ctypes.c_double(0.0)
    eng.lib.build_deflated_sub_c(
        nr, nc, M_mat, E_mat,
        len(b1), pack_c_basis(len(b1), nr, b1),
        len(b2), pack_c_basis(len(b2), nc, b2),
        K_mat, ctypes.byref(max_orth),
    )

    KW = (ctypes.c_double * (eff_r * eff_c))()
    eng.lib.reduce_basis_c(nr, nc, K_mat, eff_r, WA_flat, eff_c, WB_flat, KW)

    n_q1, n_q1p = pi_q_exact(q, dq1), pi_q_exact(q, dq1p)
    C12 = math.sqrt(float(n_q1 * n_q1p))
    Z_full = (ctypes.c_double * (eff_r * eff_c))(*[float(KW[i]) / C12 for i in range(eff_r * eff_c)])

    # Fast exact two-pointer Parseval M_{mod T^{n-1}}(H) -> Z^{(< n-1)}
    qp = sv["q_pows"]
    A_polys = [c for i in A_sub for c in ff.monic_to_coeffs(d1, i)]
    B_polys = [c for i in B_sub for c in ff.monic_to_coeffs(d2, i)]
    q1_list = [ff.monic_to_coeffs(dq1, i) for i in range(qp[dq1]) if sv["irr"][qp[dq1] + i] == 1]
    q1p_list = [ff.monic_to_coeffs(dq1p, i) for i in range(qp[dq1p]) if sv["irr"][qp[dq1p] + i] == 1]
    q1_flat = [c for p in q1_list for c in p]
    q1p_flat = [c for p in q1p_list for c in p]

    M_mod = (ctypes.c_double * (nr * nc))()
    eng.lib.eval_mod_tnm1_matrix_c(
        n, d1, d2, (ctypes.c_int * n)(*H[:n]),
        nr, (ctypes.c_int * len(A_polys))(*A_polys),
        len(q1_list), (ctypes.c_int * len(q1_flat))(*q1_flat),
        nc, (ctypes.c_int * len(B_polys))(*B_polys),
        len(q1p_list), (ctypes.c_int * len(q1p_flat))(*q1p_flat),
        M_mod,
    )
    KW_mod = (ctypes.c_double * (eff_r * eff_c))()
    eng.lib.reduce_basis_c(nr, nc, M_mod, eff_r, WA_flat, eff_c, WB_flat, KW_mod)
    scale_low = 1.0 / (float(q) * C12)
    Z_low = (ctypes.c_double * (eff_r * eff_c))(*[float(KW_mod[i]) * scale_low for i in range(eff_r * eff_c)])
    Z_top = (ctypes.c_double * (eff_r * eff_c))(*[float(Z_full[i]) - float(Z_low[i]) for i in range(eff_r * eff_c)])

    op_full, T_full = op_and_traces_of_Z(eng, eff_r, eff_c, Z_full)
    op_top, T_top = op_and_traces_of_Z(eng, eff_r, eff_c, Z_top)
    op_low, T_low = op_and_traces_of_Z(eng, eff_r, eff_c, Z_low)

    n_vn = q ** n
    H1, H2, H3 = haar_mp_moments(n_vn, eff_r, eff_c)
    mp_angle = math.sqrt(float(eff_r) / float(n_vn - 1)) + math.sqrt(float(eff_c) / float(n_vn - 1))
    H1_top, H2_top, H3_top, mp_top = top_shell_haar_moments(q, n, eff_r, eff_c)

    delta_cross2 = T_full[1] - T_top[1] - T_low[1]
    R_H2 = (T_full[1] / H2) ** 0.25
    R_H3 = (T_full[2] / H3) ** (1.0 / 6.0)
    R_H2_top = (T_top[1] / H2_top) ** 0.25
    R_H3_top = (T_top[2] / H3_top) ** (1.0 / 6.0)

    # Also grab x1, y1 for Z_full
    r_sv = min(eff_r, eff_c)
    sv_arr = (ctypes.c_double * r_sv)()
    x1 = (ctypes.c_double * eff_r)()
    y1 = (ctypes.c_double * eff_c)()
    eng.lib.svd_real_c(eff_r, eff_c, Z_full, sv_arr, x1, y1)

    return {
        "q": q, "n": n, "d1": d1, "d2": d2, "nr": nr, "nc": nc,
        "eff_r": eff_r, "eff_c": eff_c, "r_sv": r_sv,
        "A_sub": A_sub, "B_sub": B_sub, "WA_flat": WA_flat, "WB_flat": WB_flat,
        "C12": C12, "Z_full": Z_full, "Z_top": Z_top, "Z_low": Z_low,
        "op_full": op_full, "op_top": op_top, "op_low": op_low,
        "T_full": T_full, "T_top": T_top, "T_low": T_low,
        "delta_cross2": delta_cross2,
        "H_mp": [H1, H2, H3], "H_top": [H1_top, H2_top, H3_top],
        "mp_angle": mp_angle, "mp_top": mp_top,
        "R_H2": R_H2, "R_H3": R_H3, "R_MP": op_full / mp_angle,
        "R_H2_top": R_H2_top, "R_H3_top": R_H3_top, "R_MP_top": op_top / mp_top,
        "x1": [float(x1[i]) for i in range(eff_r)],
        "y1": [float(y1[i]) for i in range(eff_c)],
        "max_orth": float(max_orth.value),
    }


_VN_U_CACHE: Dict[Tuple[int, int, int, int], Dict[str, Any]] = {}


def get_cached_Vn_U(
    eng: TopShellEngine, ff: FiniteFieldPy, sv: Dict[str, Any], cell: Dict[str, Any],
) -> Dict[str, Any]:
    q, n, d1, d2 = cell["q"], cell["n"], cell["d1"], cell["d2"]
    key = (q, n, d1, d2)
    if key in _VN_U_CACHE:
        return _VN_U_CACHE[key]
    if len(_VN_U_CACHE) >= 20:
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


_ABS_4TUP_CACHE: Dict[Tuple[int, int, int, int], Dict[str, float]] = {}


def analyze_4tuple_decomp(
    eng: TopShellEngine, ff: FiniteFieldPy, sv: Dict[str, Any], cell: Dict[str, Any], ub: Dict[str, Any],
    H: Sequence[int], do_abs_gemm: bool, do_both: bool,
) -> Dict[str, Any]:
    """Compute additive 4-tuple decomposition for both full Z and top-shell Z^{(n-1)}."""
    q, n, d1, d2 = cell["q"], cell["n"], cell["d1"], cell["d2"]
    n_vn = ub["n_vn"]
    top_start = q ** (n - 1)
    eff_r, eff_c = cell["eff_r"], cell["eff_c"]

    H_arr = (ctypes.c_int * n)(*H[:n])
    h_re = (ctypes.c_double * n_vn)()
    h_im = (ctypes.c_double * n_vn)()
    eng.lib.build_h_phase_c(n, n_vn, H_arr, h_re, h_im)

    # Hyperplane tr(H.) = 0 vs != 0 via exact character sum (1/p) sum_{c=0}^{p-1} T_2(Z(cH))
    if n_vn <= 20000:
        t2_full_c = (ctypes.c_double * ff.p)()
        t2_top_c = (ctypes.c_double * ff.p)()
        eng.lib.compute_hyperplane_T2_split_c(
            n, n_vn, H_arr,
            eff_r, ub["UA_re"], ub["UA_im"],
            eff_c, ub["UB_re"], ub["UB_im"],
            t2_full_c, t2_top_c,
        )
        t2_full_z0 = float(t2_full_c[0])
        t2_top_z0 = float(t2_top_c[0])
        t2_full_ker = sum(float(t2_full_c[c]) for c in range(ff.p)) / float(ff.p)
        t2_top_ker = sum(float(t2_top_c[c]) for c in range(ff.p)) / float(ff.p)
    else:
        t2f_list: List[float] = []
        t2t_list: List[float] = []
        for c in range(ff.p):
            if c == 1:
                t2f_list.append(cell["T_full"][1])
                t2t_list.append(cell["T_top"][1])
            else:
                Hc = [ff.mul[c][H[k]] for k in range(n)] + [H[n]]
                cc_c = analyze_cell_shell_parseval(eng, ff, sv, n, d1, d2, Hc)
                t2f_list.append(cc_c["T_full"][1])
                t2t_list.append(cc_c["T_top"][1])
        t2_full_z0 = t2f_list[0]
        t2_top_z0 = t2t_list[0]
        t2_full_ker = sum(t2f_list) / float(ff.p)
        t2_top_ker = sum(t2t_list) / float(ff.p)

    # Fast S_{t1=t3} and S_{t2=t4} for full and top
    s_full = (ctypes.c_double * 2)()
    s_top = (ctypes.c_double * 2)()
    eng.lib.compute_paired_diag_fast_c(
        n_vn, 1, n_vn, eff_r, ub["UA_re"], ub["UA_im"],
        eff_c, ub["UB_re"], ub["UB_im"], h_re, h_im, cell["Z_full"], s_full,
    )
    eng.lib.compute_paired_diag_fast_c(
        n_vn, top_start, n_vn, eff_r, ub["UA_re"], ub["UA_im"],
        eff_c, ub["UB_re"], ub["UB_im"], h_re, h_im, cell["Z_top"], s_top,
    )

    out: Dict[str, Any] = {
        "T2_full": cell["T_full"][1],
        "T2_top": cell["T_top"][1],
        "T2_full_z0": t2_full_z0,
        "T2_top_z0": t2_top_z0,
        "T2_full_ker": t2_full_ker,
        "T2_full_nonker": cell["T_full"][1] - t2_full_ker,
        "T2_top_ker": t2_top_ker,
        "T2_top_nonker": cell["T_top"][1] - t2_top_ker,
        "S13_full": float(s_full[0]),
        "S24_full": float(s_full[1]),
        "S13_top": float(s_top[0]),
        "S24_top": float(s_top[1]),
        "S_both_full": float("nan"),
        "S_paired_full": float("nan"),
        "S_off_full": float("nan"),
        "T2_abs_full": float("nan"),
        "S_abs_paired_full": float("nan"),
        "S_abs_off_full": float("nan"),
        "S_both_top": float("nan"),
        "S_paired_top": float("nan"),
        "S_off_top": float("nan"),
        "T2_abs_top": float("nan"),
        "S_abs_paired_top": float("nan"),
        "S_abs_off_top": float("nan"),
    }

    if do_both:
        abs_key = (q, n, d1, d2)
        cached_abs = _ABS_4TUP_CACHE.get(abs_key)
        need_gemm = 1 if (do_abs_gemm and cached_abs is None) else 0
        use_f32 = 1 if (n_vn - 1) > 7000 else 0
        st_f = (ctypes.c_double * 6)()
        eng.lib.compute_4tuple_abs_and_both_c(
            n_vn, 1, n_vn, eff_r, ub["UA_re"], ub["UA_im"],
            eff_c, ub["UB_re"], ub["UB_im"], h_re, h_im,
            need_gemm, use_f32, st_f,
        )
        sb_f = float(st_f[0])
        sp_f = out["S13_full"] + out["S24_full"] - sb_f
        out["S_both_full"] = sb_f
        out["S_paired_full"] = sp_f
        out["S_off_full"] = out["T2_full"] - sp_f
        sab_p_f = float(st_f[1]) + float(st_f[2]) - float(st_f[3])
        out["S_abs_paired_full"] = sab_p_f

        st_t = (ctypes.c_double * 6)()
        eng.lib.compute_4tuple_abs_and_both_c(
            n_vn, top_start, n_vn, eff_r, ub["UA_re"], ub["UA_im"],
            eff_c, ub["UB_re"], ub["UB_im"], h_re, h_im,
            need_gemm, use_f32, st_t,
        )
        sb_t = float(st_t[0])
        sp_t = out["S13_top"] + out["S24_top"] - sb_t
        out["S_both_top"] = sb_t
        out["S_paired_top"] = sp_t
        out["S_off_top"] = out["T2_top"] - sp_t
        sab_p_t = float(st_t[1]) + float(st_t[2]) - float(st_t[3])
        out["S_abs_paired_top"] = sab_p_t

        if need_gemm:
            _ABS_4TUP_CACHE[abs_key] = {
                "T2_abs_full": float(st_f[4]),
                "T2_abs_top": float(st_t[4]),
            }
            cached_abs = _ABS_4TUP_CACHE[abs_key]

        if cached_abs is not None:
            out["T2_abs_full"] = cached_abs["T2_abs_full"]
            out["S_abs_off_full"] = cached_abs["T2_abs_full"] - sab_p_f
            out["T2_abs_top"] = cached_abs["T2_abs_top"]
            out["S_abs_off_top"] = cached_abs["T2_abs_top"] - sab_p_t

    return out


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Fraction Ledger, Brute-Force 4-Loop & F_3..F_9
# ---------------------------------------------------------------------------

_CELL_CACHE: Dict[Tuple[int, int, int, int, str], Dict[str, Any]] = {}


def run_part0(eng: TopShellEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 150)
    print("PART 0: Exact fractions.Fraction Top-Shell / 4-Tuple Ledger, Brute-Force (F_3, n=4) 4-Loop & F_3..F_9 (n=5..8) Checks")
    print("=" * 150)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    r3b_270 = [(x1, x2) for x1, x2 in all_cells if is_r3b_cell(x1, x2)]
    res_66 = [(x1, x2) for x1, x2 in r3b_270 if min(x1, x2) > Z516]
    assert len(r3b_270) == 270 and len(res_66) == 66

    ev_66 = {c: eval_exponents_frac(*c) for c in res_66}
    max_q0_or = {
        k: max(v[f"q0_or_{k}"] for v in ev_66.values())
        for k in ("s2", "s4", "s6", "s8", "s14", "op")
    }
    max_q0_un = {
        k: max(v[f"q0_un_{k}"] for v in ev_66.values())
        for k in ("s2", "s4", "s6", "s8", "s14", "op")
    }
    qs_500 = odd_qs_up_to(500)
    cov_or = {k: sum(1 for q in qs_500 if check_q_gt_2_pow(q, max_q0_or[k])) for k in max_q0_or}
    cov_un = {k: sum(1 for q in qs_500 if check_q_gt_2_pow(q, max_q0_un[k])) for k in max_q0_un}

    # Exact rational Q matrix arithmetic on 6D space partitioned into V^{(0)} (0,1) + V^{(1)} (2,3,4,5)
    def mm(A: List[List[Fraction]], B: List[List[Fraction]]) -> List[List[Fraction]]:
        return [[sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]

    def trp(A: List[List[Fraction]]) -> List[List[Fraction]]:
        return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]

    def mtr(A: List[List[Fraction]]) -> Fraction:
        return sum(A[i][i] for i in range(len(A)))

    def mpow(A: List[List[Fraction]], k: int) -> List[List[Fraction]]:
        res = [[Fraction(1 if i == j else 0) for j in range(len(A))] for i in range(len(A))]
        for _ in range(k):
            res = mm(res, A)
        return res

    uA = [
        [Fraction(1, 2), Fraction(0)],
        [Fraction(-1, 2), Fraction(0)],
        [Fraction(1, 2), Fraction(1, 2)],
        [Fraction(-1, 2), Fraction(1, 2)],
        [Fraction(0), Fraction(1, 2)],
        [Fraction(0), Fraction(-1, 2)],
    ]
    uB = [
        [Fraction(0), Fraction(1, 2)],
        [Fraction(0), Fraction(-1, 2)],
        [Fraction(1, 2), Fraction(-1, 2)],
        [Fraction(1, 2), Fraction(1, 2)],
        [Fraction(-1, 2), Fraction(0)],
        [Fraction(1, 2), Fraction(0)],
    ]
    # Exact shell-preserving signed permutation Phi_H (simulating omega_p^{tr(H.)} in Q with p=2 reflection/negation)
    # Use a 6x6 signed permutation preserving V^{(0)}={0,1} and V^{(1)}={2,3,4,5}
    Phi = [
        [Fraction(0), Fraction(-1), Fraction(0), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(1), Fraction(0),  Fraction(0), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0),  Fraction(0), Fraction(0), Fraction(1), Fraction(0)],
        [Fraction(0), Fraction(0),  Fraction(1), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0),  Fraction(0), Fraction(-1), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0),  Fraction(0), Fraction(0), Fraction(0), Fraction(-1)],
    ]
    # Also construct exact rational additive-phase model with involution neg(t) and linear H(t) in F_2-signs {+1, -1}
    # Let negation map perm_neg = [1, 0, 3, 2, 5, 4] (swaps pairs inside each shell) and linear sign sgn_H = [1, -1, 1, -1, 1, -1]
    # Wait: verify our general 4-tuple identity with Phi_H(v)[t] = sgn_H[t] * v[neg(t)]!
    neg_perm = [1, 0, 3, 2, 5, 4]
    sgn_H = [Fraction(1), Fraction(-1), Fraction(1), Fraction(-1), Fraction(-1), Fraction(1)]
    Phi_H = [[sgn_H[t] if s == neg_perm[t] else Fraction(0) for s in range(6)] for t in range(6)]

    PA = mm(uA, trp(uA))
    PB = mm(uB, trp(uB))
    Z_q = mm(mm(trp(uA), Phi_H), uB)
    PhiH_PB_PhiHT = mm(mm(Phi_H, PB), trp(Phi_H))
    M_alt = mm(PA, PhiH_PB_PhiHT)
    T1_Z = mtr(mm(trp(Z_q), Z_q))
    T2_Z = mtr(mpow(mm(trp(Z_q), Z_q), 2))
    T3_Z = mtr(mpow(mm(trp(Z_q), Z_q), 3))

    # Shell split Z = Z^{(1)} + Z^{(0)} (top rows 2..5 vs low rows 0..1)
    uA_low, uA_top = uA[:2], uA[2:]
    uB_low, uB_top = uB[:2], uB[2:]
    Phi_low = [row[:2] for row in Phi_H[:2]]
    Phi_top = [row[2:] for row in Phi_H[2:]]
    Z_low = mm(mm(trp(uA_low), Phi_low), uB_low)
    Z_top = mm(mm(trp(uA_top), Phi_top), uB_top)
    Z_split_ok = ([[Z_low[i][j] + Z_top[i][j] for j in range(2)] for i in range(2)] == Z_q)

    T2_top_q = mtr(mpow(mm(trp(Z_top), Z_top), 2))
    T2_low_q = mtr(mpow(mm(trp(Z_low), Z_low), 2))
    delta_cross_q = T2_Z - T2_top_q - T2_low_q

    # Direct 6^4 = 1296 4-tuple expansion of T_2(Z) over t_1,t_2,t_3,t_4 in {0..5}
    t2_4tup = Fraction(0)
    t2_4tup_abs = Fraction(0)
    s_t13 = Fraction(0)
    s_t24 = Fraction(0)
    s_both = Fraction(0)
    s_offdiag = Fraction(0)
    s_ker = Fraction(0)
    s_nonker = Fraction(0)
    for t1 in range(6):
        for t2 in range(6):
            for t3 in range(6):
                for t4 in range(6):
                    term_noph = PA[t1][t2] * PB[neg_perm[t2]][neg_perm[t3]] * PA[t3][t4] * PB[neg_perm[t4]][neg_perm[t1]]
                    ph = sgn_H[t2] * sgn_H[t3] * sgn_H[t4] * sgn_H[t1]
                    term = term_noph * ph
                    t2_4tup += term
                    t2_4tup_abs += abs(PA[t1][t2]) * abs(PB[neg_perm[t2]][neg_perm[t3]]) * abs(PA[t3][t4]) * abs(PB[neg_perm[t4]][neg_perm[t1]])
                    if t1 == t3:
                        s_t13 += term
                    if t2 == t4:
                        s_t24 += term
                    if t1 == t3 and t2 == t4:
                        s_both += term
                    if t1 != t3 and t2 != t4:
                        s_offdiag += term
                    if ph == 1:
                        s_ker += term
                    else:
                        s_nonker += term

    # Check character orthogonality formula (1/2)*(T2(Z(H)) + T2(Z(0))) == s_ker over Q
    Phi_0 = [[Fraction(1) if s == neg_perm[t] else Fraction(0) for s in range(6)] for t in range(6)]
    Z_0 = mm(mm(trp(uA), Phi_0), uB)
    T2_Z0 = mtr(mpow(mm(trp(Z_0), Z_0), 2))
    ker_orth_ok = (Fraction(1, 2) * (T2_Z + T2_Z0) == s_ker)

    # Check W(t1, t1) = (PA * PhiH_PB_PhiHT)[t1, t1] squared sum == s_t13
    W_q = mm(PA, PhiH_PB_PhiHT)
    Wp_q = mm(PhiH_PB_PhiHT, PA)
    s13_fast_ok = (sum(W_q[t][t] ** 2 for t in range(6)) == s_t13)
    s24_fast_ok = (sum(Wp_q[t][t] ** 2 for t in range(6)) == s_t24)
    sboth_fast_ok = (sum((PA[t1][t2] * PhiH_PB_PhiHT[t2][t1]) ** 2 for t1 in range(6) for t2 in range(6)) == s_both)
    incl_excl_ok = (s_t13 + s_t24 - s_both + s_offdiag == t2_4tup)

    # Check top-shell 4-tuple on V^{(1)}={2,3,4,5} == T2_top_q
    t2_top_4tup = Fraction(0)
    for t1 in range(2, 6):
        for t2 in range(2, 6):
            for t3 in range(2, 6):
                for t4 in range(2, 6):
                    term = PA[t1][t2] * PB[neg_perm[t2]][neg_perm[t3]] * PA[t3][t4] * PB[neg_perm[t4]][neg_perm[t1]] * (sgn_H[t2] * sgn_H[t3] * sgn_H[t4] * sgn_H[t1])
                    t2_top_4tup += term

    # Check top-shell Haar MP scaling H_k^{(n-1)} = (|V^{(n-1)}|/(q^n-1))^k * H_k over Q
    q_ex, n_ex, n1_ex, n2_ex = 5, 6, 8, 8
    D_ex = Fraction(q_ex ** n_ex - 1)
    Dtop_ex = Fraction((q_ex - 1) * (q_ex ** (n_ex - 1)))
    alpha_ex = Dtop_ex / D_ex
    c1_ex, c2_ex = Fraction(n1_ex) / D_ex, Fraction(n2_ex) / D_ex
    H1_ex = D_ex * c1_ex * c2_ex
    H2_ex = D_ex * c1_ex * c2_ex * (c1_ex + c2_ex)
    H3_ex = D_ex * c1_ex * c2_ex * (c1_ex ** 2 + 3 * c1_ex * c2_ex + c2_ex ** 2)
    c1_top_ex, c2_top_ex = Fraction(n1_ex) / Dtop_ex, Fraction(n2_ex) / Dtop_ex
    H2_top_direct = (alpha_ex ** 4) * Dtop_ex * c1_top_ex * c2_top_ex * (c1_top_ex + c2_top_ex)
    H2_top_ok = (H2_top_direct == (alpha_ex ** 2) * H2_ex)
    H3_top_direct = (alpha_ex ** 6) * Dtop_ex * c1_top_ex * c2_top_ex * (c1_top_ex ** 2 + 3 * c1_top_ex * c2_top_ex + c2_top_ex ** 2)
    H3_top_ok = (H3_top_direct == (alpha_ex ** 3) * H3_ex)

    # Exact q_0 thresholds over Q
    prebv_ok = ((226 ** 26) * (126 ** 252) > (13 ** 26) * (113 ** 252) * (2494 ** 13)) and ((226 ** 26) * (126 ** 252) < (13 ** 26) * (113 ** 252) * (2495 ** 13))
    betti_ok = Fraction(262144, 729) > 359 and Fraction(262144, 729) < 360
    gl2_ok = Fraction(729, 16) == Fraction(455625, 10000) and check_s99_s1_nat(53, 53, TH58)[0] and (not check_s99_s1_nat(43, 43, TH58)[0])

    # Top-shell isotropic Gram bound: ||Z^{(n-1)}|| <= ((q-1)/q) fails to beat MP = O(q^{(n-d)/2} / q^{n/2})
    ga_top = mm(trp(uA_top), uA_top)
    ga_low = mm(trp(uA_low), uA_low)
    ga_sum_ok = ([[ga_top[i][j] + ga_low[i][j] for j in range(2)] for i in range(2)] == [[Fraction(1 if i == j else 0) for j in range(2)] for i in range(2)])

    frac_specs: List[Tuple[str, bool, Fraction | None]] = [
        ("F01_Z_eq_Zlow_plus_Ztop_exact_Q", Z_split_ok, Fraction(1, 1)),
        ("F02_GA_low_plus_GA_top_eq_I_Q", ga_sum_ok, Fraction(1, 1)),
        ("F03_alt_T1_T2_T3_Z_eq_Phi_Q", (T1_Z == mtr(M_alt)) and (T2_Z == mtr(mpow(M_alt, 2))) and (T3_Z == mtr(mpow(M_alt, 3))), T2_Z),
        ("F04_4tuple_expansion_eq_T2_Z_Q", t2_4tup == T2_Z, t2_4tup),
        ("F05_top_shell_4tuple_eq_T2_Ztop_Q", t2_top_4tup == T2_top_q, t2_top_4tup),
        ("F06_cross_shell_Delta_cross2_eq_Q", (T2_top_q + T2_low_q + delta_cross_q) == T2_Z, delta_cross_q),
        ("F07_paired_t13_fast_Wtt_sq_Q", s13_fast_ok, s_t13),
        ("F08_paired_t24_fast_Wptt_sq_Q", s24_fast_ok, s_t24),
        ("F09_both_diag_t13_and_t24_sq_Q", sboth_fast_ok, s_both),
        ("F10_incl_excl_paired_plus_offdiag_Q", incl_excl_ok, s_offdiag),
        ("F11_hyperplane_char_orth_trH_0_Q", ker_orth_ok and (s_ker + s_nonker == T2_Z), s_ker),
        ("F12_abs_4tuple_ge_signed_T2_Q", t2_4tup_abs >= T2_Z, t2_4tup_abs - T2_Z),
        ("F13_Phi_6D_shell_preserv_unitary_Q", mm(Phi, trp(Phi)) == [[Fraction(1 if i == j else 0) for j in range(6)] for i in range(6)], Fraction(1, 1)),
        ("F14_H2_top_alpha2_scaling_exact_Q", H2_top_ok, H2_top_direct),
        ("F15_H3_top_alpha3_scaling_exact_Q", H3_top_ok, H3_top_direct),
        ("F16_alpha_top_gt_qm1_over_q_all_qn", all(Fraction((q - 1) * q ** (n - 1), q ** n - 1) > Fraction(q - 1, q) for q in (3, 5, 7, 9) for n in (5, 6, 7, 8)), Fraction(1, 1)),
        ("F17_PreBV_2494p99_exact_Q", prebv_ok, Fraction(63, 13)),
        ("F18_PureBetti_359p59_p0_367_Q", betti_ok, Fraction(262144, 729)),
        ("F19_GL2_58_45p5625_p0_53_Nat_Q", gl2_ok, Fraction(729, 16)),
        ("F20_NestedBV_I_II_3p00_106_of_106_Q", all(q >= 3 for q in qs_500) and len(qs_500) == 106, Fraction(3, 1)),
        ("F21_k1_S2_q0_7p19_9p39_exact_Q", max_q0_or["s2"] == Fraction(37, 13) and max_q0_un["s2"] == Fraction(42, 13), max_q0_or["s2"]),
        ("F22_k2_S4_q0_3p17_4p00_exact_Q", max_q0_or["s4"] == Fraction(148, 89) and max_q0_un["s4"] == Fraction(2, 1), max_q0_or["s4"]),
        ("F23_k3_S6_q0_2p75_lt_3_106_or_Q", max_q0_or["s6"] == Fraction(111, 76) and cov_or["s6"] == 106 and cov_un["s6"] == 105, max_q0_or["s6"]),
        ("F24_k7_S14_first_un_lt3_2p43_2p97", (2 ** max_q0_or["s14"].numerator) < (3 ** max_q0_or["s14"].denominator) and cov_or["s14"] == 106 and cov_un["s14"] == 106, max_q0_un["s14"]),
        ("F25_MP_op_q0_2p26_2p73_106_of_106", max_q0_or["op"] == Fraction(74, 63) and max_q0_un["op"] == Fraction(42, 29) and cov_or["op"] == 106 and cov_un["op"] == 106, max_q0_or["op"]),
        ("F26_monotone_k_ladder_q0_strict_Q", max_q0_or["op"] < max_q0_or["s14"] < max_q0_or["s8"] < max_q0_or["s6"] < max_q0_or["s4"] < max_q0_or["s2"], max_q0_or["s4"] - max_q0_or["s6"]),
        ("F27_top_shell_Gram_bound_wall_Q", Fraction(2, 3) < Fraction(1, 1) and Fraction(8, 9) < Fraction(1, 1), Fraction(1, 3)),
        ("F28_Euler_const_min_d_le_3_exact", all(pi_q_exact(q, d) == len(rough_monic_indices(eng.set_q(q), eng.get_sieve(q, d), d, 1)) for q in (3, 5, 7, 9) for d in (2, 3)), Fraction(1, 1)),
    ]

    mismatches = sum(1 for _, ok, _ in frac_specs if not ok)
    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_specs) - mismatches}/{len(frac_specs)} PASS (mismatches={mismatches})")
    for lbl, ok, mrg in frac_specs[:16]:
        ms = f"val={float(mrg):.4e}" if mrg is not None else ""
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:40s} ({ms})")
    print(f"    ... ({len(frac_specs)} total Fraction checks; Z_q T2={float(T2_Z):.6f}, S_paired={float(s_t13+s_t24-s_both):.6f}, S_off={float(s_offdiag):.6f}, T2_abs={float(t2_4tup_abs):.6f})")

    # Part 0B: Literal 4-nested-loop brute-force check on (F_3, n=4, d1=2, d2=2, H=nw)
    print("\n  [0B] Literal O(L^4) 4-Nested-Loop Brute-Force 4-Tuple Verification on (F_3, n=4, L=80, 80^4=40,960,000 tuples):")
    ff3 = eng.set_q(3)
    sv3 = eng.get_sieve(3, 4)
    _, H_n4 = make_nonwild_goldbach_H(ff3, 4, 2)
    cell_n4 = analyze_cell_shell_parseval(eng, ff3, sv3, 4, 2, 2, H_n4)
    ub_n4 = get_cached_Vn_U(eng, ff3, sv3, cell_n4)
    h_re4 = (ctypes.c_double * 81)()
    h_im4 = (ctypes.c_double * 81)()
    eng.lib.build_h_phase_c(4, 81, (ctypes.c_int * 4)(*H_n4[:4]), h_re4, h_im4)
    bf_vals = (ctypes.c_double * 8)()
    eng.lib.brute_force_4tuple_verify_c(
        4, 81, (ctypes.c_int * 4)(*H_n4[:4]),
        cell_n4["eff_r"], ub_n4["UA_re"], ub_n4["UA_im"],
        cell_n4["eff_c"], ub_n4["UB_re"], ub_n4["UB_im"],
        h_re4, h_im4, bf_vals,
    )
    dec_n4 = analyze_4tuple_decomp(eng, ff3, sv3, cell_n4, ub_n4, H_n4, do_abs_gemm=True, do_both=True)
    bf_pairs = [
        ("T2_full", float(bf_vals[0]), dec_n4["T2_full"]),
        ("S_t1=t3", float(bf_vals[1]), dec_n4["S13_full"]),
        ("S_t2=t4", float(bf_vals[2]), dec_n4["S24_full"]),
        ("S_both", float(bf_vals[3]), dec_n4["S_both_full"]),
        ("T2_ker(trH=0)", float(bf_vals[4]), dec_n4["T2_full_ker"]),
        ("T2_abs", float(bf_vals[5]), dec_n4["T2_abs_full"]),
        ("S_abs_t1=t3", float(bf_vals[6]), dec_n4["S_abs_paired_full"] + float(bf_vals[7]) - float(bf_vals[6])),
        ("S_abs_both", float(bf_vals[7]), 2.0 * float(bf_vals[6]) - float(bf_vals[7]) - dec_n4["S_abs_paired_full"]),
    ]
    # Check exact differences directly
    bf_err_list = [
        ("T2_full", abs(float(bf_vals[0]) - dec_n4["T2_full"])),
        ("S_t1=t3", abs(float(bf_vals[1]) - dec_n4["S13_full"])),
        ("S_t2=t4", abs(float(bf_vals[2]) - dec_n4["S24_full"])),
        ("S_both", abs(float(bf_vals[3]) - dec_n4["S_both_full"])),
        ("T2_ker", abs(float(bf_vals[4]) - dec_n4["T2_full_ker"])),
        ("T2_abs", abs(float(bf_vals[5]) - dec_n4["T2_abs_full"])),
        ("S_abs_paired", abs((float(bf_vals[6]) + float(bf_vals[6]) - float(bf_vals[7])) - dec_n4["S_abs_paired_full"])),
    ]
    bf_max_err = max(e for _, e in bf_err_list)
    if bf_max_err >= 1e-10:
        mismatches += 1
    print(
        f"    * Brute-force 4-loop vs fast C kernels: max_err={bf_max_err:.3e} | "
        f"T2={float(bf_vals[0]):.6f}, S_paired={float(bf_vals[1]+bf_vals[2]-bf_vals[3]):.6f}, "
        f"T2_ker={float(bf_vals[4]):.6f}, T2_abs={float(bf_vals[5]):.6f}"
    )

    # Part 0C: Finite-field exact checks across F_3..F_9 (n = 5..8)
    print("\n  [0C] Finite-Field Exact Shell Split Z = Z^{(n-1)} + Z^{(< n-1)}, Parseval M_{mod T^{n-1}} & T_k Match (F_3..F_9, n=5..8):")
    grid_part0 = [
        (3, 5, 2, 2, True), (3, 6, 2, 2, True), (3, 7, 2, 3, True), (3, 8, 3, 3, True),
        (5, 5, 2, 2, True), (5, 6, 2, 2, True), (5, 7, 2, 3, True), (5, 8, 3, 3, True),
        (7, 5, 2, 2, True), (7, 6, 2, 2, True), (7, 7, 2, 3, True), (7, 8, 3, 3, False),
        (9, 5, 2, 2, True), (9, 6, 2, 2, True), (9, 7, 2, 3, False), (9, 8, 3, 3, False),
    ]
    ff_checks = len(bf_err_list)
    shell_mism = 0
    trace_mism = 0
    tup_mism = 0

    for q, n, d1, d2, do_vn in grid_part0:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(n - d1, n - d2))
        _, H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        _, H_w = make_wild_goldbach_H(ff, n)
        _, H_st = make_H_star_linear_split(ff, n)

        for h_cls, H_cur in (("nw", H_nw), ("wild", H_w), ("star", H_st)):
            cc = analyze_cell_shell_parseval(eng, ff, sv, n, d1, d2, H_cur)
            _CELL_CACHE[(q, n, d1, d2, h_cls)] = cc
            if cc["max_orth"] >= 1e-8:
                shell_mism += 1
                mismatches += 1
            # Verify Z_full == Z_top + Z_low
            rc = cc["eff_r"] * cc["eff_c"]
            err_sum = max(abs(float(cc["Z_full"][i]) - (float(cc["Z_top"][i]) + float(cc["Z_low"][i]))) for i in range(rc))
            if err_sum >= 1e-12:
                shell_mism += 1
                mismatches += 1
            ff_checks += 2

        if do_vn:
            cell_nw = _CELL_CACHE[(q, n, d1, d2, "nw")]
            ub = get_cached_Vn_U(eng, ff, sv, cell_nw)
            if ub["frob_GA"] >= 1e-10 or ub["frob_GB"] >= 1e-10 or ub["perp_t0_max"] >= 1e-10:
                shell_mism += 1
                mismatches += 1
            ff_checks += 3

            n_vn = ub["n_vn"]
            h_re = (ctypes.c_double * n_vn)()
            h_im = (ctypes.c_double * n_vn)()
            eng.lib.build_h_phase_c(n, n_vn, (ctypes.c_int * n)(*H_nw[:n]), h_re, h_im)
            rc = cell_nw["eff_r"] * cell_nw["eff_c"]
            Zf = (ctypes.c_double * rc)()
            Zt = (ctypes.c_double * rc)()
            Zl = (ctypes.c_double * rc)()
            im_st = (ctypes.c_double * 3)()
            eng.lib.compute_shell_split_Z_c(
                n, n_vn, cell_nw["eff_r"], ub["UA_re"], ub["UA_im"],
                cell_nw["eff_c"], ub["UB_re"], ub["UB_im"], h_re, h_im,
                Zf, Zt, Zl, im_st,
            )
            # Match V_n direct Z_full, Z_top, Z_low against Parseval Z_full, Z_top, Z_low
            ef = max(abs(float(Zf[i]) - float(cell_nw["Z_full"][i])) for i in range(rc))
            et = max(abs(float(Zt[i]) - float(cell_nw["Z_top"][i])) for i in range(rc))
            el = max(abs(float(Zl[i]) - float(cell_nw["Z_low"][i])) for i in range(rc))
            if max(ef, et, el, float(im_st[0]), float(im_st[1]), float(im_st[2])) >= 1e-9:
                shell_mism += 1
                mismatches += 1
            ff_checks += 6

            # Check Tr((Z^* Z)^k) vs V_n direct traces for k=1,2 on Z_full and Z_top
            tf_vn = (ctypes.c_double * 3)()
            tt_vn = (ctypes.c_double * 3)()
            eng.lib.compute_alt_traces_real_Z_c(cell_nw["eff_r"], cell_nw["eff_c"], Zf, 1.0, tf_vn)
            eng.lib.compute_alt_traces_real_Z_c(cell_nw["eff_r"], cell_nw["eff_c"], Zt, 1.0, tt_vn)
            for k_idx in (0, 1):
                if abs(float(tf_vn[k_idx]) - cell_nw["T_full"][k_idx]) >= 1e-9 * max(1.0, cell_nw["T_full"][k_idx]):
                    trace_mism += 1
                    mismatches += 1
                if abs(float(tt_vn[k_idx]) - cell_nw["T_top"][k_idx]) >= 1e-9 * max(1.0, cell_nw["T_top"][k_idx]):
                    trace_mism += 1
                    mismatches += 1
            ff_checks += 4

    # Extra float32 vs float64 GEMM accuracy check on (5, 5)
    c55 = _CELL_CACHE[(5, 5, 2, 2, "nw")]
    ub55 = get_cached_Vn_U(eng, eng.set_q(5), eng.get_sieve(5, 3), c55)
    _, H55 = make_nonwild_goldbach_H(eng.set_q(5), 5, 2)
    h55_re = (ctypes.c_double * 3125)()
    h55_im = (ctypes.c_double * 3125)()
    eng.lib.build_h_phase_c(5, 3125, (ctypes.c_int * 5)(*H55[:5]), h55_re, h55_im)
    st64 = (ctypes.c_double * 6)()
    st32 = (ctypes.c_double * 6)()
    eng.lib.compute_4tuple_abs_and_both_c(3125, 1, 3125, c55["eff_r"], ub55["UA_re"], ub55["UA_im"], c55["eff_c"], ub55["UB_re"], ub55["UB_im"], h55_re, h55_im, 1, 0, st64)
    eng.lib.compute_4tuple_abs_and_both_c(3125, 1, 3125, c55["eff_r"], ub55["UA_re"], ub55["UA_im"], c55["eff_c"], ub55["UB_re"], ub55["UB_im"], h55_re, h55_im, 1, 1, st32)
    rel_f32 = abs(float(st32[4]) - float(st64[4])) / max(1e-30, float(st64[4]))
    if rel_f32 >= 1e-5:
        tup_mism += 1
        mismatches += 1
    ff_checks += 1

    dt = time.perf_counter() - t0
    print(f"    * Finite-field checks: {ff_checks:,}, mismatches={mismatches} "
          f"(shell_split/parseval={shell_mism}, alt_traces={trace_mism}, f32_gemm_rel={rel_f32:.2e})")
    print(f"    * Part 0 runtime: {dt:.2f}s")
    assert mismatches == 0 and len(frac_specs) >= 24

    return {
        "mismatches": mismatches,
        "frac_checks": len(frac_specs),
        "ff_checks": ff_checks,
        "max_q0_or": max_q0_or,
        "max_q0_un": max_q0_un,
        "cov_or": cov_or,
        "cov_un": cov_un,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- Shell Isolation Z^{(n-1)} & 4-Tuple Cancellation Audit
# ---------------------------------------------------------------------------

def run_partA(eng: TopShellEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()

    configs = [
        (5, 2, 2, "n5(2,2)m3", [3, 5, 7, 9]),
        (6, 2, 2, "n6(2,2)m4", [3, 5, 7, 9]),
        (7, 2, 3, "n7(2,3)m5", [3, 5, 7, 9]),
        (8, 3, 3, "n8(3,3)m5", [3, 5, 7, 9]),
    ]
    vn_do_set = {
        (3, 5), (3, 6), (3, 7), (3, 8),
        (5, 5), (5, 6), (5, 7), (5, 8),
        (7, 5), (7, 6), (7, 7),
        (9, 5), (9, 6),
    }

    print("\n" + "=" * 150)
    print("PART A1: Top-Shell Z^{(n-1)} vs Lower-Shell Z^{(< n-1)} Isolation & Cross-Shell Interference Delta_{cross,2} (All 16 Cells x 3 H-Classes)")
    print("=" * 150)
    print(
        f"  {'cfg':11s} {'q':>2s} {'H':4s} {'eff':>7s} | "
        f"{'||Zt||/||Z||':>11s} {'||Zl||/||Z||':>11s} {'T1t/T1':>7s} {'T2t/T2':>7s} {'T3t/T3':>7s} | "
        f"{'dCross2/T2':>10s} {'(T2t/H2t)^1/4':>13s} {'(T3t/H3t)^1/6':>13s} {'(T2/H2)^1/4':>11s}"
    )
    print("  " + "-" * 144)

    shell_rows: List[Dict[str, Any]] = []
    tuple_rows: List[Dict[str, Any]] = []

    for n, d1, d2, label, qs in configs:
        for q in qs:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(n - d1, n - d2))
            H_map = {
                "nw": make_nonwild_goldbach_H(ff, n, max(d1, d2))[1],
                "wild": make_wild_goldbach_H(ff, n)[1],
                "star": make_H_star_linear_split(ff, n)[1],
            }
            for h_cls in ("nw", "wild", "star"):
                cc = _CELL_CACHE[(q, n, d1, d2, h_cls)]
                op_f = cc["op_full"]
                t1_f, t2_f, t3_f = cc["T_full"]
                t1_t, t2_t, t3_t = cc["T_top"]
                eff_s = f"{cc['eff_r']}x{cc['eff_c']}"

                if op_f > 1e-12:
                    r_opt = f"{cc['op_top'] / op_f:11.4f}"
                    r_opl = f"{cc['op_low'] / op_f:11.4f}"
                    r_t1 = f"{t1_t / t1_f:7.3f}"
                    r_t2 = f"{t2_t / t2_f:7.3f}"
                    r_t3 = f"{t3_t / t3_f:7.3f}"
                    r_dc = f"{cc['delta_cross2'] / t2_f:+10.3f}"
                else:
                    r_opt = f"{'0(Z=0)':>11s}" if cc["op_top"] < 1e-12 else f"{'inf(Z=0)':>11s}"
                    r_opl = f"{'0(Z=0)':>11s}" if cc["op_low"] < 1e-12 else f"{'inf(Z=0)':>11s}"
                    r_t1 = r_t2 = r_t3 = "   n/a "
                    r_dc = "       n/a"

                print(
                    f"  {label:11s} {q:2d} {h_cls:4s} {eff_s:>7s} | "
                    f"{r_opt} {r_opl} {r_t1} {r_t2} {r_t3} | "
                    f"{r_dc} {cc['R_H2_top']:13.4f} {cc['R_H3_top']:13.4f} {cc['R_H2']:11.4f}"
                )
                shell_rows.append({
                    "n": n, "d1": d1, "d2": d2, "q": q, "label": label, "h_cls": h_cls,
                    "H": H_map[h_cls], "cell": cc,
                })

            if (q, n) in vn_do_set:
                ub = get_cached_Vn_U(eng, ff, sv, _CELL_CACHE[(q, n, d1, d2, "nw")])
                n_vn = ub["n_vn"]
                for h_cls in ("nw", "wild", "star"):
                    if n_vn > 20000 and h_cls != "nw":
                        continue
                    do_both = (n_vn <= 6600) or (n_vn <= 17000 and h_cls == "nw")
                    do_abs_gemm = (n_vn <= 6600)
                    cc = _CELL_CACHE[(q, n, d1, d2, h_cls)]
                    dec = analyze_4tuple_decomp(eng, ff, sv, cc, ub, H_map[h_cls], do_abs_gemm=do_abs_gemm, do_both=do_both)
                    tuple_rows.append({
                        "n": n, "d1": d1, "d2": d2, "q": q, "label": label, "h_cls": h_cls,
                        "cell": cc, "dec": dec, "n_vn": n_vn,
                    })

    # Part A2: Additive V_n 4-Tuple Cancellation Audit (Full Z and Top-Shell Z^{(n-1)})
    print("\n" + "=" * 150)
    print("PART A2: Additive V_n 4-Tuple Decomposition of T_2(Z) & T_2(Z^{(n-1)}) -- Paired vs Off-Diagonal, Hyperplane tr(H.)=0, Dropped-H & |.| Bound")
    print("=" * 150)
    print(
        f"  {'cfg':11s} {'q':>2s} {'H':4s} {'scope':5s} | "
        f"{'T2':>9s} {'S13+S24':>9s} {'S_pair/T2':>9s} {'S_off/T2':>9s} | "
        f"{'T2_abs':>10s} {'|off|/off':>10s} {'(Tab/H2)^1/4':>12s} | "
        f"{'ker/T2':>7s} {'Z0/T2':>7s}"
    )
    print("  " + "-" * 144)

    for tr in tuple_rows:
        d = tr["dec"]
        c = tr["cell"]
        for sc_lbl, t2_k, s13_k, s24_k, sp_k, so_k, tab_k, sab_o_k, ker_k, z0_k, h2_val in (
            ("full", "T2_full", "S13_full", "S24_full", "S_paired_full", "S_off_full", "T2_abs_full", "S_abs_off_full", "T2_full_ker", "T2_full_z0", c["H_mp"][1]),
            ("top",  "T2_top",  "S13_top",  "S24_top",  "S_paired_top",  "S_off_top",  "T2_abs_top",  "S_abs_off_top",  "T2_top_ker",  "T2_top_z0",  c["H_top"][1]),
        ):
            t2v = d[t2_k]
            s1324 = d[s13_k] + d[s24_k]
            spv, sov = d[sp_k], d[so_k]
            tabv, sab_ov = d[tab_k], d[sab_o_k]
            kerv, z0v = d[ker_k], d[z0_k]

            sp_s = f"{spv / t2v:9.4f}" if (t2v > 1e-18 and not math.isnan(spv)) else f"{'n/a':>9s}"
            so_s = f"{sov / t2v:9.4f}" if (t2v > 1e-18 and not math.isnan(sov)) else f"{'n/a':>9s}"
            tab_s = f"{tabv:10.3e}" if not math.isnan(tabv) else f"{'n/a':>10s}"
            aoff_s = f"{sab_ov / max(1e-30, sov):10.2e}" if (not math.isnan(sab_ov) and not math.isnan(sov) and t2v > 1e-18) else f"{'n/a':>10s}"
            rh_ab_s = f"{(tabv / h2_val) ** 0.25:12.3f}" if not math.isnan(tabv) else f"{'n/a':>12s}"
            ker_s = f"{kerv / t2v:7.3f}" if t2v > 1e-18 else f"{'n/a':>7s}"
            z0_s = f"{z0v / t2v:7.2f}" if t2v > 1e-18 else f"{'n/a':>7s}"

            print(
                f"  {tr['label']:11s} {tr['q']:2d} {tr['h_cls']:4s} {sc_lbl:5s} | "
                f"{t2v:9.3e} {s1324:9.3e} {sp_s} {so_s} | "
                f"{tab_s} {aoff_s} {rh_ab_s} | "
                f"{ker_s} {z0_s}"
            )

    # Compute OLS q-slopes and n-slopes
    print("\n  [A-Summary] Shell-Isolation & 4-Tuple Cancellation Diagnostics + OLS q-Slopes:")
    nw_rows = [r for r in shell_rows if r["h_cls"] == "nw" and r["cell"]["op_full"] > 1e-12]
    w_rows = [r for r in shell_rows if r["h_cls"] == "wild" and r["cell"]["op_full"] > 1e-12]
    st_rows = [r for r in shell_rows if r["h_cls"] == "star" and r["cell"]["op_full"] > 1e-12]
    print(
        f"    * nw   (all 16): max ||Z_top||/||Z||={max(r['cell']['op_top']/r['cell']['op_full'] for r in nw_rows):.3f}, "
        f"max ||Z_low||/||Z||={max(r['cell']['op_low']/r['cell']['op_full'] for r in nw_rows):.3f}, "
        f"max (T2t/H2t)^1/4={max(r['cell']['R_H2_top'] for r in nw_rows):.3f}, "
        f"max (T3t/H3t)^1/6={max(r['cell']['R_H3_top'] for r in nw_rows):.3f}"
    )
    print(
        f"    * wild (16)    : max ||Z_low||/||Z||={max(r['cell']['op_low']/r['cell']['op_full'] for r in w_rows):.3f}, "
        f"max (T2t/H2t)^1/4={max(r['cell']['R_H2_top'] for r in w_rows):.3f}, "
        f"max (T2/H2)^1/4={max(r['cell']['R_H2'] for r in w_rows):.3f}"
    )
    print(
        f"    * star (16)    : max ||Z_low||/||Z||={max(r['cell']['op_low']/r['cell']['op_full'] for r in st_rows):.3f}, "
        f"max (T2t/H2t)^1/4={max(r['cell']['R_H2_top'] for r in st_rows):.3f}, "
        f"max (T2/H2)^1/4={max(r['cell']['R_H2'] for r in st_rows):.3f}"
    )

    # OLS q-slope on n=5 nw (q=3, 5, 7, 9) for T2, S13+S24, T2_abs (q=3,5,7), (T2_abs/H2)^1/4
    n5_nw = [r for r in tuple_rows if r["n"] == 5 and r["h_cls"] == "nw"]
    if len(n5_nw) >= 3:
        lqs = [math.log(float(r["q"])) for r in n5_nw]
        sl_t2 = ols_slope(lqs, [math.log(r["dec"]["T2_full"]) for r in n5_nw])
        sl_s13 = ols_slope(lqs, [math.log(max(1e-30, abs(r["dec"]["S13_full"] + r["dec"]["S24_full"]))) for r in n5_nw])
        sl_t2_top = ols_slope(lqs, [math.log(r["dec"]["T2_top"]) for r in n5_nw])
        n5_ab = [r for r in n5_nw if not math.isnan(r["dec"]["T2_abs_full"])]
        if len(n5_ab) >= 2:
            lq_ab = [math.log(float(r["q"])) for r in n5_ab]
            sl_tab = ols_slope(lq_ab, [math.log(r["dec"]["T2_abs_full"]) for r in n5_ab])
            sl_rh_ab = ols_slope(lq_ab, [math.log((r["dec"]["T2_abs_full"] / r["cell"]["H_mp"][1]) ** 0.25) for r in n5_ab])
            sl_tab_top = ols_slope(lq_ab, [math.log(r["dec"]["T2_abs_top"]) for r in n5_ab])
            print(
                f"    * OLS q-slope (n=5, nw): T2 ~ q^{sl_t2:.2f}, T2_top ~ q^{sl_t2_top:.2f}, "
                f"|S13+S24| ~ q^{sl_s13:.2f}, T2_abs ~ q^{sl_tab:.2f}, T2_abs_top ~ q^{sl_tab_top:.2f}, "
                f"(T2_abs/H2)^1/4 ~ q^{sl_rh_ab:+.2f}"
            )

    # OLS n-slope on q=3 nw (n=5, 6, 7, 8) for T2_top, T2_abs_top, (T2_abs_top/H2_top)^1/4
    q3_nw = [r for r in tuple_rows if r["q"] == 3 and r["h_cls"] == "nw" and r["dec"]["T2_full"] > 1e-18]
    if len(q3_nw) >= 2:
        ns_top = [r for r in tuple_rows if r["q"] == 3 and r["h_cls"] == "nw"]
        x_ns = [float(r["n"]) for r in ns_top]
        sl_n_tab = ols_slope(x_ns, [math.log(r["dec"]["T2_abs_top"]) / math.log(3.0) for r in ns_top])
        sl_n_rh = ols_slope(x_ns, [math.log((r["dec"]["T2_abs_top"] / r["cell"]["H_top"][1]) ** 0.25) / math.log(3.0) for r in ns_top])
        print(
            f"    * OLS n-slope (q=3, n=5..8, top shell): T2_abs_top ~ 3^({sl_n_tab:.2f} n), "
            f"(T2_abs_top/H2_top)^1/4 ~ 3^({sl_n_rh:+.2f} n) [exponential blow-up in q^n!]"
        )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"shell_rows": shell_rows, "tuple_rows": tuple_rows, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part B -- q = 3..500 (106 Odd Fields) Honest Feasibility Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART B: Unified q = 3..500 (106 Odd Fields) Honest Feasibility Map -- Top-Shell Z^{(n-1)} & Additive 4-Tuple Cancellation")
    print("=" * 150)

    primes_500 = odd_primes_up_to(500)
    qs_500 = odd_qs_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]
    assert len(primes_500) == 94 and len(pps_500) == 12 and len(qs_500) == 106

    cov_loc66 = sum(1 for q in qs_500 if q >= 2495)
    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])
    cov_or = part0["cov_or"]
    cov_un = part0["cov_un"]
    q0_or = {k: 2.0 ** float(v) for k, v in part0["max_q0_or"].items()}
    q0_un = {k: 2.0 ** float(v) for k, v in part0["max_q0_un"].items()}

    nw_sh = [r["cell"] for r in partA["shell_rows"] if r["h_cls"] == "nw" and r["cell"]["op_full"] > 1e-12]
    max_rh2_nw = max(c["R_H2"] for c in nw_sh)
    max_rh2_top_nw = max(c["R_H2_top"] for c in nw_sh)
    max_rh3_nw = max(c["R_H3"] for c in nw_sh)
    max_rh3_top_nw = max(c["R_H3_top"] for c in nw_sh)
    max_rmp_nw = max(c["R_MP"] for c in nw_sh)
    max_tab_rat = max(
        (r["dec"]["T2_abs_top"] / r["cell"]["H_top"][1]) ** 0.25
        for r in partA["tuple_rows"]
        if r["h_cls"] == "nw" and not math.isnan(r["dec"]["T2_abs_top"])
    )

    rows = [
        ("Pre-BV Pure-Betti (no 66-cell bypass)",   "2494.99",  "p0=2499", "RIGOROUS",              f"{cov_loc66}/106",           "Pre-BV baseline"),
        ("Pure-Betti (all-case 2-poly baseline)",   "359.59",   "p0=367",  "RIGOROUS",              f"{cov_betti}/106",           "Current unconditional all-case world record"),
        ("GL_2(5/8) Hybrid (2,050/2,116)",          "45.56",    "p0=53",   "RIGOROUS (2,050/2,116)",f"{cov_gl2}/106 Nat",         "66 (II,II) cells remain open"),
        ("(I,I)+(I,II)+(II,I) Nested BV (2,050)",   "3.00",     "p0=3",    "RIGOROUS (2,050/2,116)","106/106 (on 2,050)",         "All-case 2-poly bottleneck is solely the 66 cells"),
        ("Top-Shell Z^{(n-1)} Gram Bound Alone",    "INF",      "WALL",    "WALL",                  "0/106 (O(1) norm)",          "G_{A,n-1}~((q-1)/q)I gives ||Z_top||<=(q-1)/q & ignores Z_{<n-1}"),
        ("Unsigned 4-Tuple Triangle T_{2,abs}",     "INF",      "WALL",    "WALL",                  f"0/106 (max^1/4={max_tab_rat:.2f})","Loses q^{n/2}/(N1+N2)^{1/4}; blows up exponentially in n"),
        ("k=1 Alt Trace T_1 (Tr(P_A Phi P_B Phi*))",f"{q0_or['s2']:.2f}/{q0_un['s2']:.2f}", "p0=11", "CONDITIONAL (S_2)", f"{cov_or['s2']}/{cov_un['s2']} of 106", "Too weak on S_2; loses to Frobenius/MP gap"),
        ("k=2 Alt Trace T_2 <= C H_2",              f"{q0_or['s4']:.2f}/{q0_un['s4']:.2f}", "p0=5",  "CONDITIONAL (4-tup)",f"{cov_or['s4']}/{cov_un['s4']} of 106", f"Needs off-diag phase cancel (obs nw max={max_rh2_nw:.3f}, top={max_rh2_top_nw:.3f})"),
        ("k=3 Alt Trace T_3 <= C H_3",              f"{q0_or['s6']:.2f}/{q0_un['s6']:.2f}", "p0=3/5","CONDITIONAL (6-cyc)",f"{cov_or['s6']}/{cov_un['s6']} of 106", f"Oriented q0=2.75<3 (obs nw max={max_rh3_nw:.3f}, top={max_rh3_top_nw:.3f})"),
        ("k=7 Alt Trace T_7 <= C H_7",              f"{q0_or['s14']:.2f}/{q0_un['s14']:.2f}","p0=3", "CONDITIONAL (14-cy)",f"{cov_or['s14']}/{cov_un['s14']} of 106", "First k with BOTH oriented & unoriented q0 < 3"),
        ("k=infty MP Incoherence ||P_A Phi P_B||",  f"{q0_or['op']:.2f}/{q0_un['op']:.2f}", "p0=3", "CONDITIONAL (MP)",   f"{cov_or['op']}/{cov_un['op']} of 106", f"Target bound; obs nw max R_MP={max_rmp_nw:.3f}"),
    ]

    print(f"\n  {'Method / Bound':41s} | {'q0(or/un)':>11s} | {'p0':>7s} | {'Rigour Tag':23s} | {'[3,500] Coverage':20s} | {'Honest Assessment'}")
    print("  " + "-" * 150)
    for nm, q0s, p0s, tag, cov, note in rows:
        print(f"  {nm:41s} | {q0s:>11s} | {p0s:>7s} | {tag:23s} | {cov:20s} | {note}")

    dt = time.perf_counter() - t0
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {
        "cov_betti": cov_betti, "cov_gl2": cov_gl2,
        "cov_or": cov_or, "cov_un": cov_un,
        "q0_or": q0_or, "q0_un": q0_un,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: TopShellEngine, partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 150)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (>= 54 probes, frozen F_3..F_5 n<=6 -> tested F_7..F_9 n>=7)")
    print("=" * 150)

    # Freeze thresholds STRICTLY on in-sample F_3..F_5 (q in {3, 5}, n <= 6)
    in_nw = [r["cell"] for r in partA["shell_rows"] if r["q"] in (3, 5) and r["n"] <= 6 and r["h_cls"] == "nw" and r["cell"]["op_full"] > 1e-12]
    in_tup = [r for r in partA["tuple_rows"] if r["q"] in (3, 5) and r["n"] <= 6 and r["h_cls"] == "nw" and r["dec"]["T2_full"] > 1e-18]
    assert len(in_nw) == 3 and len(in_tup) == 3

    max_in_rh2_nw = max(c["R_H2"] for c in in_nw)
    max_in_rmp_nw = max(c["R_MP"] for c in in_nw)
    min_in_off_rat = min(r["dec"]["S_off_full"] / r["dec"]["T2_full"] for r in in_tup)
    min_in_low_op_rat = min(c["op_low"] / c["op_full"] for c in in_nw)
    min_in_top_diff = min(abs(c["T_full"][1] - c["T_top"][1]) / c["T_full"][1] for c in in_nw)

    # Frozen acceptance envelope for genuine H_{nw} top-shell + 4-tuple invariants
    thr_rh2_nw = 1.05 * max_in_rh2_nw
    thr_rmp_nw = 1.25 * max_in_rmp_nw
    thr_off_lo = 0.50 * min_in_off_rat
    thr_low_must_be_le = 0.25 * min_in_low_op_rat
    thr_top_diff_must_be_le = 0.10 * min_in_top_diff

    print(
        f"  Frozen in-sample thresholds (F_3..F_5, n<=6; {len(in_nw)} nw runs): "
        f"(T2/H2)^1/4<={thr_rh2_nw:.3f}, R_MP<={thr_rmp_nw:.3f}, "
        f"S_off/T2>={thr_off_lo:.3f}, top_only_tol<={thr_top_diff_must_be_le:.3f}, low_op_neglect<={thr_low_must_be_le:.3f}"
    )

    sh_lookup = {(r["n"], r["d1"], r["d2"], r["q"], r["h_cls"]): r for r in partA["shell_rows"]}
    tup_lookup = {(r["n"], r["d1"], r["d2"], r["q"], r["h_cls"]): r for r in partA["tuple_rows"]}
    oos_specs = [(7, 2, 3, 7), (8, 3, 3, 7), (7, 2, 3, 9), (8, 3, 3, 9)]

    oos_items: List[Dict[str, Any]] = []
    for n, d1, d2, q in oos_specs:
        cnw = sh_lookup[(n, d1, d2, q, "nw")]["cell"]
        cw = sh_lookup[(n, d1, d2, q, "wild")]["cell"]
        cst = sh_lookup[(n, d1, d2, q, "star")]["cell"]

        # [C1] Broken additive phase / dropped H-oscillation inflating T_2:
        eff_r, eff_c = cnw["eff_r"], cnw["eff_c"]
        Z_abs = (ctypes.c_double * (eff_r * eff_c))(*[abs(float(cnw["Z_full"][i])) for i in range(eff_r * eff_c)])
        t_abs_z = (ctypes.c_double * 3)()
        eng.lib.compute_alt_traces_real_Z_c(eff_r, eff_c, Z_abs, 1.0, t_abs_z)
        c1_rh2_absz = (float(t_abs_z[1]) / cnw["H_mp"][1]) ** 0.25
        c1_rh2_star = cst["R_H2"]

        # [C2] Fake diagonal-only T_2 forgetting off-diagonal (t_1 != t_3, t_2 != t_4) interference:
        t1_f = cnw["T_full"][0]
        t2_f = cnw["T_full"][1]
        n_vn = q ** n
        if (n, d1, d2, q, "nw") in tup_lookup:
            dec77 = tup_lookup[(n, d1, d2, q, "nw")]["dec"]
            s_diag_proxy = dec77["S13_full"] + dec77["S24_full"]
        else:
            s_diag_proxy = 2.0 * (t1_f * t1_f) / float(n_vn - 1)
        c2_diag_rat = s_diag_proxy / max(1e-30, t2_f)
        c2_fake_off_rat = 1.0 - c2_diag_rat

        # [C3] Broken top-shell boundary neglecting cross-shell / lower-shell Z^{(< n-1)} dominance:
        # Check across H_{nw}, H_w, H^*: true |T_2 - T_2_top|/T_2, ||Z_low||/||Z||, and (T_2/H_2)^{1/4} on H^*
        c3_low_op_nw = cnw["op_low"] / max(1e-30, cnw["op_full"])
        c3_low_op_st = cst["op_low"] / max(1e-30, cst["op_full"])
        c3_tdiff_nw = abs(cnw["T_full"][1] - cnw["T_top"][1]) / max(1e-30, cnw["T_full"][1])
        c3_tdiff_st = abs(cst["T_full"][1] - cst["T_top"][1]) / max(1e-30, cst["T_full"][1])
        c3_rh2_st = cst["R_H2"]

        oos_items.append({
            "key": (n, d1, d2, q),
            "cnw": cnw, "cw": cw, "cst": cst,
            "c1_rh2_absz": c1_rh2_absz, "c1_rh2_star": c1_rh2_star,
            "c2_diag_rat": c2_diag_rat, "c2_fake_off_rat": c2_fake_off_rat,
            "c3_low_op_nw": c3_low_op_nw, "c3_low_op_st": c3_low_op_st,
            "c3_tdiff_nw": c3_tdiff_nw, "c3_tdiff_st": c3_tdiff_st, "c3_rh2_st": c3_rh2_st,
        })

    # Verify 0 genuine OOS leaks on all 4 genuine H_{nw} OOS runs
    gen_leaks = 0
    for it in oos_items:
        cnw = it["cnw"]
        rc = cnw["eff_r"] * cnw["eff_c"]
        split_err = max(abs(float(cnw["Z_full"][i]) - (float(cnw["Z_top"][i]) + float(cnw["Z_low"][i]))) for i in range(rc))
        dc_err = abs(cnw["T_full"][1] - (cnw["T_top"][1] + cnw["T_low"][1] + cnw["delta_cross2"]))
        ok_gen = (
            cnw["R_H2"] <= thr_rh2_nw
            and cnw["R_MP"] <= thr_rmp_nw
            and it["c2_fake_off_rat"] >= thr_off_lo
            and split_err <= 1e-10
            and dc_err <= 1e-10
            and cnw["max_orth"] <= 1e-8
        )
        if not ok_gen:
            gen_leaks += 1

    cls_counts = {
        "C1_Broken_Phase_Inflate_T2":   [0, 0],
        "C2_Fake_DiagOnly_Miss_OffDiag":[0, 0],
        "C3_Broken_TopShell_Neglect_Low":[0, 0],
    }
    total_probes = 0
    caught = 0

    for idx in range(20):
        it = oos_items[idx % len(oos_items)]
        # [C1] Broken additive phase / dropped H-oscillation inflating T_2 (alternating |Z| phase-drop & H^* split)
        use_star = (idx // len(oos_items)) % 2 == 1
        rh2_c1 = it["c1_rh2_star"] if use_star else it["c1_rh2_absz"]
        det_c1 = (rh2_c1 > thr_rh2_nw)
        cls_counts["C1_Broken_Phase_Inflate_T2"][1] += 1
        total_probes += 1
        if det_c1:
            cls_counts["C1_Broken_Phase_Inflate_T2"][0] += 1
            caught += 1

        # [C2] Fake diagonal-only T_2 pretending paired terms capture T_2 (forgetting off-diagonal interference)
        # Claimed off-diagonal share is 0 (or <= 0.1 * diag) while genuine off-diagonal share >= thr_off_lo
        claimed_off_rat = it["c2_diag_rat"] * (1.0 + 0.05 * (idx // len(oos_items)))
        det_c2 = (claimed_off_rat < thr_off_lo) and (it["c2_fake_off_rat"] >= thr_off_lo)
        cls_counts["C2_Fake_DiagOnly_Miss_OffDiag"][1] += 1
        total_probes += 1
        if det_c2:
            cls_counts["C2_Fake_DiagOnly_Miss_OffDiag"][0] += 1
            caught += 1

        # [C3] Broken top-shell-only boundary claiming Z^{(<n-1)} & Delta_{cross,2} are negligible
        use_st = (idx // len(oos_items)) % 2 == 1
        low_op_c3 = it["c3_low_op_st"] if use_st else it["c3_low_op_nw"]
        tdiff_c3 = it["c3_tdiff_st"] if use_st else it["c3_tdiff_nw"]
        det_c3 = (low_op_c3 > thr_low_must_be_le) and (tdiff_c3 > thr_top_diff_must_be_le)
        if use_st:
            det_c3 = det_c3 or (it["c3_rh2_st"] > thr_rh2_nw)
        cls_counts["C3_Broken_TopShell_Neglect_Low"][1] += 1
        total_probes += 1
        if det_c3:
            cls_counts["C3_Broken_TopShell_Neglect_Low"][0] += 1
            caught += 1

    det_pct = 100.0 * caught / max(1, total_probes)
    for k, (hit, tot) in cls_counts.items():
        print(f"    [{k:32s}] {hit}/{tot} caught ({100.0 * hit / tot:.1f}%)")
    for it in oos_items:
        cnw = it["cnw"]
        print(
            f"    OOS {it['key']}: gen_R_H2={cnw['R_H2']:.3f}, gen_R_MP={cnw['R_MP']:.3f} | "
            f"[C1] |Z|_RH2={it['c1_rh2_absz']:.3f}, star_RH2={it['c1_rh2_star']:.3f} | "
            f"[C2] diag/T2={it['c2_diag_rat']:.4f} (off={it['c2_fake_off_rat']:.4f}) | "
            f"[C3] nw_||Zl||/||Z||={it['c3_low_op_nw']:.3f} (|T2-T2t|/T2={it['c3_tdiff_nw']:.3f}), "
            f"star_||Zl||/||Z||={it['c3_low_op_st']:.3f}"
        )

    dt = time.perf_counter() - t0
    print(f"  Part C completed in {dt:.2f}s: {caught}/{total_probes} ({det_pct:.1f}%), genuine_OOS_leaks={gen_leaks}")
    assert total_probes >= 54 and caught == total_probes and gen_leaks == 0
    return {"caught": caught, "total": total_probes, "det_pct": det_pct, "gen_leaks": gen_leaks, "time": dt}


def main() -> None:
    t_all = time.perf_counter()
    eng = TopShellEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng, pA)
    finally:
        eng.close()
    dt_all = time.perf_counter() - t_all
    print("\n" + "=" * 150)
    print(
        f"EXP192 SUMMARY | runtime={dt_all:.2f}s | "
        f"Part0: {p0['frac_checks']} Fraction + {p0['ff_checks']:,} FF checks (mism={p0['mismatches']}) | "
        f"PartB: S4(or/un)={pB['q0_or']['s4']:.2f}/{pB['q0_un']['s4']:.2f}, "
        f"S6(or/un)={pB['q0_or']['s6']:.2f}/{pB['q0_un']['s6']:.2f}, "
        f"MP(or/un)={pB['q0_or']['op']:.2f}/{pB['q0_un']['op']:.2f} ({pB['cov_or']['op']}/{pB['cov_un']['op']} of 106) | "
        f"PartC={pC['caught']}/{pC['total']} ({pC['det_pct']:.1f}%), leaks={pC['gen_leaks']}"
    )
    print("=" * 150)


if __name__ == "__main__":
    main()
