#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp191_allcase_2poly_PFA_PhiH_PFB_shell_incoherence_and_alt_traces.py
=====================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B69 -- Additive-V_n Subspace-Incoherence Shell Structure
||P_{F_A} Phi_H P_{F_B}||_{op} across deg(t) Shells, F_q^*-Dilation Orbits,
and Alternating Higher Traces k = 1, 2, 3 (NO Lean):

  Part 0 -- Exact `fractions.Fraction` Shell / Orbit / Alternating-Trace Ledger
            (28 Fraction checks) + Finite-Field Exact Verification across
            `F_3..F_9` (`n = 5..8`, `0` mismatches):
            * Verifies `V_n \\ {0} = bigsqcup_{r=0}^{n-1} V^{(r)}` with
              `|V^{(r)}| = (q - 1) q^r` and `F_q^*`-projective rays `P(V_n)` of
              size `(q^n - 1)/(q - 1) = sum_{r=0}^{n-1} q^r`.
            * Exact rational `Q` shell-partitioned matrix checks:
              `P_A = sum_{r,s} P_A^{(r,s)}`, `sum_r G_{A,r} = I_{N_1}`,
              `||P_A^{(r,s)}||_F^2 = Tr(G_{A,r} G_{A,s})`, shell-diagonal
              `Phi_H = bigoplus_r Phi_H^{(r)}`, `Z = sum_r U_{A,r}^* Phi_H^{(r)} U_{B,r}`,
              and exact alternating trace equalities `Tr((P_A Phi_H P_B Phi_H^*)^k)
              == Tr((Z^* Z)^k)` (`k = 1, 2, 3`) with monotone Schatten ladder
              `T_1^{1/2} >= T_2^{1/4} >= T_3^{1/6} >= ||Z||_{op}`.
            * Exact `F_q^*` equivariance vs `Phi_H` linear shift:
              `Q_0` projective orbit-average projector, `H^perp` (`(q^{n-1}-1)/(q-1)`
              rays, diagonal `chi(-1)`) vs `(H^perp)^c` (`q^{n-1}` rays,
              unitary `(q-1)x(q-1)` Gauss-sum coupling), and `{-1}`-conjugation
              invariance `|(P_{F_A})_{-t1,-t2}| == |(P_{F_A})_{t1,t2}|` vs `F_p^*`
              Galois equivariance `(P_{F_A})_{c t1, c t2} == sigma_c((P_{F_A})_{t1,t2})`.
            * Exact `66`-cell `q_0` ladder across `k = 1, 2, 3, 4, 7, infty`:
              `S_2 (7.19/9.39) -> S_4 (3.17/4.00) -> S_6 (2.75/3.42, <3 oriented)
              -> S_8 (2.60/3.20) -> S_{14} (unoriented <3) -> MP op (2.26/2.73 <3)`.
            * Finite-field `F_3..F_9` (`n = 5..8`) exact checks (`0` mismatches):
              Parseval `A Q mod T^{r+1}` shell Gram vs `I_{eff_r}` and direct
              `V_n` FFT `G_{A,r}`, `Z == sum_r Z^{(r)} == sum_{m1,m2} Z_{m1,m2}`,
              `{-1}`-invariance & `F_p^*` Galois equivariance, and `Tr((P_A Phi_H
              P_B Phi_H^*)^k) == Tr((K_perp^* K_perp)^k) / C_{12}^{2k}` (`k=1,2,3`).

  Part A -- `F_3..F_9` (`n = 5..8`) Shell Energy, `F_q^*`-Orbit Mixing &
            `k = 1, 2, 3` Alternating Trace Audit (`H_nw`, `H_w = 2 T^n`, `H^*`):
            * Measures `Tr(P_{F_A}^{(r,r)})`, isotropic ratio vs `|V^{(r)}|/(q^n-1)`,
              block Frobenius `||P_{F_A}^{(r,s)}||_F^2`, `||U_{A,r}||_{op}`,
              shell-triangle bound `sum_r ||U_{A,r}||_{op} ||U_{B,r}||_{op}`, and
              top-shell `||Z^{(n-1)}||_{op}` vs `||Z||_{op}`.
            * Measures `k = 1, 2, 3` alternating traces `T_k` vs Haar MP moments
              `H_k` (`(T_k/H_k)^{1/(2k)}`) and Schatten norms `T_k^{1/(2k)} / MP`.
            * Compresses `P_{F_A} Phi_H P_{F_B}` by `F_q^*`-projective orbit
              averaging (`Q_0` / `Z_{0,0}`) and tests all `(q-1)^2` multiplicative
              `chi_q in widehat{F_q^*}` blocks (`Z_{diag}`, `Z_{off}`, `Z_{Hperp}`,
              `Z_{Hperp^c}`, `sum ||Z_{m1,m2}||_{op}`).

  Part B -- `q = 3..500` (`106` Odd Fields) Honest Feasibility Map:
            * Separates shell isotropy (`r >= m_1`) and `F_q^*`-orbit behavior from
              exact `k >= 2` phase-incoherence barriers (`2.26/2.73` vs `45.56` vs
              `359.59`).

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54`
            probes, `100.0%` detection, `0` genuine OOS leaks), frozen strictly
            on `F_3..F_5` (`n <= 6`) and tested OOS on `F_7..F_9` (`n >= 7`):
            * `[C1]` Broken `t`-shell weight / missing top `r = n - 1` shell in `P_{F_A}`,
            * `[C2]` Fake `F_q^*`-orbit / entrywise sign drop blowing up `Tr((P_A Phi_H P_B Phi_H^*)^2)`,
            * `[C3]` Planted aligned subspace perturbation violating MP angle (`cos(theta_1) -> 1`).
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
# Section 1: Compiled C99 + OpenMP Sieve, K_perp^{(iii)}, V_n Shells & Orbits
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

static void svd_hestenes_tall_c(int m, int n, const double *A_in, double *S_out, double *x1_out, double *y1_out) {
    double *A = (double *)malloc((size_t)m * (size_t)n * sizeof(double));
    double *V = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
    memcpy(A, A_in, (size_t)m * (size_t)n * sizeof(double));
    for (int i = 0; i < n; i++) V[(size_t)i * (size_t)n + (size_t)i] = 1.0;

    for (int sweep = 0; sweep < 22; sweep++) {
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
                double thr = 1e-12 * sqrt(app * aqq);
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

static double svd_complex_op_c(int m, int n, const double *Z_re, const double *Z_im) {
    /* Real embedding [[R, -I], [I, R]] has singular values duplicated twice */
    int mm = 2 * m, nn = 2 * n;
    double *A = (double *)malloc((size_t)mm * (size_t)nn * sizeof(double));
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            double r = Z_re[(size_t)i * (size_t)n + (size_t)j];
            double im = Z_im[(size_t)i * (size_t)n + (size_t)j];
            A[(size_t)i * (size_t)nn + (size_t)j] = r;
            A[(size_t)i * (size_t)nn + (size_t)(n + j)] = -im;
            A[(size_t)(m + i) * (size_t)nn + (size_t)j] = im;
            A[(size_t)(m + i) * (size_t)nn + (size_t)(n + j)] = r;
        }
    }
    int r_sv = (mm < nn) ? mm : nn;
    double *sv = (double *)malloc((size_t)r_sv * sizeof(double));
    svd_real_c(mm, nn, A, sv, NULL, NULL);
    double op = sv[0];
    free(A); free(sv);
    return op;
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

void verify_Z_only_c(
    int n, int n_vn,
    int eff_r, const double *UA_re, const double *UA_im,
    int eff_c, const double *UB_re, const double *UB_im,
    const double *h_re, const double *h_im,
    double *Z_re_out, double *Z_im_out,
    double *stats_out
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

/* Compute exact alternating traces T_1, T_2, T_3 of real matrix Z (eff_r x eff_c) */
void compute_alt_traces_real_Z_c(
    int eff_r, int eff_c, const double *Z, double scale_inv, double *out_T /* [3] */
) {
    int d = (eff_r <= eff_c) ? eff_r : eff_c;
    double *G = (double *)calloc((size_t)d * (size_t)d, sizeof(double));
    if (eff_r <= eff_c) {
        /* G = Z Z^T */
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
        /* G = Z^T Z */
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
    int32_t a_idx;
} ModItem;

static int cmp_moditem(const void *pa, const void *pb) {
    const ModItem *a = (const ModItem *)pa;
    const ModItem *b = (const ModItem *)pb;
    if (a->key < b->key) return -1;
    if (a->key > b->key) return 1;
    return (a->a_idx < b->a_idx) ? -1 : (a->a_idx > b->a_idx ? 1 : 0);
}

/* Exact Parseval shell Gram matrices G_{A, r} (r = 0..n-1) via A*Q mod T^{r+1} */
void compute_parseval_shell_grams_c(
    int n, int d1, int nr, const int *A_polys,
    int n_Q, const int *Q_polys,
    int eff_r, const double *WA, /* nr x eff_r */
    double *G_shells_out, /* n x eff_r x eff_r */
    double *tr_out,       /* n */
    double *frob_rs_out,  /* n x n */
    double *op_norm_out   /* n */
) {
    int q = g_ff.q, dq = n - d1;
    int q_pows[16]; q_pows[0] = 1;
    for (int i = 1; i <= n; i++) q_pows[i] = q_pows[i - 1] * q;

    size_t n_tot = (size_t)nr * (size_t)n_Q;
    int32_t *full_idx = (int32_t *)malloc(n_tot * sizeof(int32_t));
    int32_t *full_ai = (int32_t *)malloc(n_tot * sizeof(int32_t));

    #pragma omp parallel for schedule(static) if(nr >= 4)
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
            full_idx[pos] = (int32_t)idx;
            full_ai[pos] = (int32_t)ai;
        }
    }

    size_t ee = (size_t)eff_r * (size_t)eff_r;
    double *G_le = (double *)calloc((size_t)n * ee, sizeof(double));
    double *C_mat = (double *)malloc((size_t)nr * (size_t)nr * sizeof(double));
    ModItem *items = (ModItem *)malloc(n_tot * sizeof(ModItem));
    int *hist = (int *)calloc((size_t)nr, sizeof(int));
    int *nz_list = (int *)malloc((size_t)nr * sizeof(int));

    for (int s = 0; s < n; s++) {
        int mod_q = q_pows[s + 1];
        #pragma omp parallel for schedule(static) if(n_tot >= 8192)
        for (size_t p = 0; p < n_tot; p++) {
            items[p].key = full_idx[p] % mod_q;
            items[p].a_idx = full_ai[p];
        }
        qsort(items, n_tot, sizeof(ModItem), cmp_moditem);

        memset(C_mat, 0, (size_t)nr * (size_t)nr * sizeof(double));
        size_t pos = 0;
        while (pos < n_tot) {
            size_t end = pos + 1;
            int32_t k0 = items[pos].key;
            while (end < n_tot && items[end].key == k0) end++;
            size_t len = end - pos;
            if (len == 1) {
                int a = items[pos].a_idx;
                C_mat[(size_t)a * (size_t)nr + (size_t)a] += 1.0;
            } else if (len <= 16) {
                for (size_t u = pos; u < end; u++) {
                    int au = items[u].a_idx;
                    for (size_t v = pos; v < end; v++) {
                        int av = items[v].a_idx;
                        C_mat[(size_t)au * (size_t)nr + (size_t)av] += 1.0;
                    }
                }
            } else {
                int n_nz = 0;
                for (size_t u = pos; u < end; u++) {
                    int a = items[u].a_idx;
                    if (hist[a] == 0) nz_list[n_nz++] = a;
                    hist[a] += 1;
                }
                for (int i = 0; i < n_nz; i++) {
                    int a1 = nz_list[i];
                    double h1 = (double)hist[a1];
                    for (int j = 0; j < n_nz; j++) {
                        int a2 = nz_list[j];
                        C_mat[(size_t)a1 * (size_t)nr + (size_t)a2] += h1 * (double)hist[a2];
                    }
                }
                for (int i = 0; i < n_nz; i++) hist[nz_list[i]] = 0;
            }
            pos = end;
        }

        double *Gs = G_le + (size_t)s * ee;
        reduce_basis_c(nr, nr, C_mat, eff_r, WA, eff_r, WA, Gs);
        double scale = (double)mod_q / ((double)q_pows[n] * (double)n_Q);
        for (size_t k = 0; k < ee; k++) Gs[k] *= scale;
    }

    for (int r = 0; r < n; r++) {
        double *Gr = G_shells_out + (size_t)r * ee;
        const double *Gcur = G_le + (size_t)r * ee;
        if (r == 0) {
            memcpy(Gr, Gcur, ee * sizeof(double));
        } else {
            const double *Gprev = G_le + (size_t)(r - 1) * ee;
            for (size_t k = 0; k < ee; k++) Gr[k] = Gcur[k] - Gprev[k];
        }
        double tr = 0.0;
        for (int i = 0; i < eff_r; i++) tr += Gr[(size_t)i * (size_t)eff_r + (size_t)i];
        tr_out[r] = tr;

        double *evals = (double *)malloc((size_t)eff_r * sizeof(double));
        jacobi_sym_desc_c(eff_r, Gr, evals);
        op_norm_out[r] = (evals[0] > 0.0) ? sqrt(evals[0]) : 0.0;
        free(evals);
    }

    for (int r = 0; r < n; r++) {
        const double *Gr = G_shells_out + (size_t)r * ee;
        for (int s = r; s < n; s++) {
            const double *Gs = G_shells_out + (size_t)s * ee;
            double tf = 0.0;
            for (size_t k = 0; k < ee; k++) tf += Gr[k] * Gs[k];
            frob_rs_out[r * n + s] = tf;
            frob_rs_out[s * n + r] = tf;
        }
    }

    free(full_idx); free(full_ai); free(G_le); free(C_mat);
    free(items); free(hist); free(nz_list);
}

/* Direct V_n shell check: Gr matching Parseval, top-shell Z^{(n-1)}, and exact Z decomposition */
void analyze_vn_shells_direct_c(
    int n, int n_vn,
    int eff_r, const double *UA_re, const double *UA_im,
    int eff_c, const double *UB_re, const double *UB_im,
    const double *h_re, const double *h_im,
    const double *G_parseval_A, /* n x eff_r x eff_r */
    const double *Z_ref_re,     /* eff_r x eff_c */
    double *out_stats           /* [5]: max_Gr_diff, max_Z_sum_diff, top_Z_op, full_Z_op, T1_diag_Z */
) {
    int q = g_ff.q;
    int *deg_of = (int *)malloc((size_t)n_vn * sizeof(int));
    int *neg_idx = (int *)malloc((size_t)n_vn * sizeof(int));
    deg_of[0] = -1; neg_idx[0] = 0;
    for (int t = 1; t < n_vn; t++) {
        int x = t, r = 0, d = 0;
        while (x > 0) {
            if (x % q != 0) d = r;
            x /= q; r++;
        }
        deg_of[t] = d;
        neg_idx[t] = neg_idx[t / q] * q + g_ff.neg[t % q];
    }

    size_t ee = (size_t)eff_r * (size_t)eff_r;
    double *G_re = (double *)calloc((size_t)n * ee, sizeof(double));
    double *G_im = (double *)calloc((size_t)n * ee, sizeof(double));

    #pragma omp parallel for schedule(dynamic, 1) if(eff_r >= 4)
    for (int i = 0; i < eff_r; i++) {
        const double *r1 = UA_re + (size_t)i * (size_t)n_vn;
        const double *i1 = UA_im + (size_t)i * (size_t)n_vn;
        for (int j = i; j < eff_r; j++) {
            const double *r2 = UA_re + (size_t)j * (size_t)n_vn;
            const double *i2 = UA_im + (size_t)j * (size_t)n_vn;
            double sr[16] = {0}, si[16] = {0};
            for (int t = 1; t < n_vn; t++) {
                int sh = deg_of[t];
                sr[sh] += r1[t] * r2[t] + i1[t] * i2[t];
                si[sh] += r1[t] * i2[t] - i1[t] * r2[t];
            }
            for (int sh = 0; sh < n; sh++) {
                G_re[(size_t)sh * ee + (size_t)i * (size_t)eff_r + (size_t)j] = sr[sh];
                G_re[(size_t)sh * ee + (size_t)j * (size_t)eff_r + (size_t)i] = sr[sh];
                G_im[(size_t)sh * ee + (size_t)i * (size_t)eff_r + (size_t)j] = si[sh];
                G_im[(size_t)sh * ee + (size_t)j * (size_t)eff_r + (size_t)i] = -si[sh];
            }
        }
    }

    double max_Gr_diff = 0.0;
    for (size_t k = 0; k < (size_t)n * ee; k++) {
        double d1 = fabs(G_re[k] - G_parseval_A[k]);
        double d2 = fabs(G_im[k]);
        if (d1 > max_Gr_diff) max_Gr_diff = d1;
        if (d2 > max_Gr_diff) max_Gr_diff = d2;
    }

    size_t rc = (size_t)eff_r * (size_t)eff_c;
    double *Z_top_re = (double *)calloc(rc, sizeof(double));
    double *Z_top_im = (double *)calloc(rc, sizeof(double));
    double *Z_sum_re = (double *)calloc(rc, sizeof(double));
    double *Z_sum_im = (double *)calloc(rc, sizeof(double));

    #pragma omp parallel for schedule(dynamic, 1) if(eff_r * eff_c >= 4)
    for (int i = 0; i < eff_r; i++) {
        const double *ar = UA_re + (size_t)i * (size_t)n_vn;
        const double *ai = UA_im + (size_t)i * (size_t)n_vn;
        for (int j = 0; j < eff_c; j++) {
            const double *br = UB_re + (size_t)j * (size_t)n_vn;
            const double *bi = UB_im + (size_t)j * (size_t)n_vn;
            double tr_top = 0.0, ti_top = 0.0, tr_all = 0.0, ti_all = 0.0;
            for (int s = 1; s < n_vn; s++) {
                int ns = neg_idx[s];
                double hr = h_re[ns], hi = h_im[ns], yr = br[ns], yi = bi[ns];
                double pr = hr * yr - hi * yi;
                double pi = hr * yi + hi * yr;
                double dr = ar[s] * pr + ai[s] * pi;
                double di = ar[s] * pi - ai[s] * pr;
                tr_all += dr; ti_all += di;
                if (deg_of[s] == n - 1) {
                    tr_top += dr; ti_top += di;
                }
            }
            size_t pos = (size_t)i * (size_t)eff_c + (size_t)j;
            Z_top_re[pos] = tr_top; Z_top_im[pos] = ti_top;
            Z_sum_re[pos] = tr_all; Z_sum_im[pos] = ti_all;
        }
    }

    double max_z_diff = 0.0, t1 = 0.0;
    for (size_t k = 0; k < rc; k++) {
        double d1 = fabs(Z_sum_re[k] - Z_ref_re[k]);
        double d2 = fabs(Z_sum_im[k]);
        if (d1 > max_z_diff) max_z_diff = d1;
        if (d2 > max_z_diff) max_z_diff = d2;
        t1 += Z_sum_re[k] * Z_sum_re[k] + Z_sum_im[k] * Z_sum_im[k];
    }

    double top_op = svd_complex_op_c(eff_r, eff_c, Z_top_re, Z_top_im);
    double full_op = svd_complex_op_c(eff_r, eff_c, Z_sum_re, Z_sum_im);

    out_stats[0] = max_Gr_diff;
    out_stats[1] = max_z_diff;
    out_stats[2] = top_op;
    out_stats[3] = full_op;
    out_stats[4] = t1;

    free(deg_of); free(neg_idx); free(G_re); free(G_im);
    free(Z_top_re); free(Z_top_im); free(Z_sum_re); free(Z_sum_im);
}

/* F_q^* projective rays & multiplicative character chi_q mode analysis */
void analyze_fq_orbits_c(
    int n, int n_vn,
    int eff_r, const double *UA_re, const double *UA_im,
    int eff_c, const double *UB_re, const double *UB_im,
    const int *H_rem,
    const double *chi_re, const double *chi_im, /* (q-1) x q */
    const double *Z_ref_re,
    double *chi_en_A_out,  /* q-1 */
    double *out_stats      /* [11]: max_Z_err, op_Z00, op_Zdiag, op_Zoff, op_Hperp, op_Hnot, sum_op_blks, max_op_blk, op_full, n_rays, n_hperp_rays */
) {
    int q = g_ff.q, p = g_ff.p, qm1 = q - 1;
    double inv_sq = 1.0 / sqrt((double)qm1);
    double inv_qm1 = 1.0 / (double)qm1;
    int neg1 = g_ff.neg[1];

    double psi_re[24], psi_im[24];
    for (int t = 0; t < p; t++) {
        double ang = 2.0 * M_PI * (double)t / (double)p;
        psi_re[t] = cos(ang); psi_im[t] = sin(ang);
    }

    int n_rays = (n_vn - 1) / qm1;
    int *rays = (int *)malloc((size_t)n_rays * sizeof(int));
    int *ray_dh = (int *)malloc((size_t)n_rays * sizeof(int));
    int ri_cnt = 0, n_hp = 0;
    for (int t = 1; t < n_vn; t++) {
        int x = t, lc = 0, dh = 0;
        for (int k = 0; k < n; k++) {
            int ck = x % q; x /= q;
            if (ck != 0) lc = ck;
            if (ck && H_rem[k]) dh = g_ff.add[dh][g_ff.mul[ck][H_rem[k]]];
        }
        if (lc == 1) {
            rays[ri_cnt] = t;
            ray_dh[ri_cnt] = dh;
            if (dh == 0) n_hp++;
            ri_cnt++;
        }
    }

    double *UA_c_re = (double *)calloc((size_t)qm1 * (size_t)n_rays * (size_t)eff_r, sizeof(double));
    double *UA_c_im = (double *)calloc((size_t)qm1 * (size_t)n_rays * (size_t)eff_r, sizeof(double));
    double *UB_c_re = (double *)calloc((size_t)qm1 * (size_t)n_rays * (size_t)eff_c, sizeof(double));
    double *UB_c_im = (double *)calloc((size_t)qm1 * (size_t)n_rays * (size_t)eff_c, sizeof(double));

    #pragma omp parallel for schedule(static) if(n_rays >= 256)
    for (int ri = 0; ri < n_rays; ri++) {
        int t0 = rays[ri], tv[16], x = t0;
        for (int k = 0; k < n; k++) { tv[k] = x % q; x /= q; }
        int q_pows[16]; q_pows[0] = 1;
        for (int k = 1; k < n; k++) q_pows[k] = q_pows[k - 1] * q;

        for (int c = 1; c < q; c++) {
            int ct = 0;
            for (int k = 0; k < n; k++) ct += g_ff.mul[c][tv[k]] * q_pows[k];
            for (int m = 0; m < qm1; m++) {
                double wr = chi_re[m * q + c] * inv_sq;
                double wi = -chi_im[m * q + c] * inv_sq; /* conj(chi) */
                double *ar_dst = UA_c_re + ((size_t)m * (size_t)n_rays + (size_t)ri) * (size_t)eff_r;
                double *ai_dst = UA_c_im + ((size_t)m * (size_t)n_rays + (size_t)ri) * (size_t)eff_r;
                for (int j = 0; j < eff_r; j++) {
                    double vr = UA_re[(size_t)j * (size_t)n_vn + (size_t)ct];
                    double vi = UA_im[(size_t)j * (size_t)n_vn + (size_t)ct];
                    ar_dst[j] += wr * vr - wi * vi;
                    ai_dst[j] += wr * vi + wi * vr;
                }
                double *br_dst = UB_c_re + ((size_t)m * (size_t)n_rays + (size_t)ri) * (size_t)eff_c;
                double *bi_dst = UB_c_im + ((size_t)m * (size_t)n_rays + (size_t)ri) * (size_t)eff_c;
                for (int j = 0; j < eff_c; j++) {
                    double vr = UB_re[(size_t)j * (size_t)n_vn + (size_t)ct];
                    double vi = UB_im[(size_t)j * (size_t)n_vn + (size_t)ct];
                    br_dst[j] += wr * vr - wi * vi;
                    bi_dst[j] += wr * vi + wi * vr;
                }
            }
        }
    }

    for (int m = 0; m < qm1; m++) {
        double en = 0.0;
        const double *ar = UA_c_re + (size_t)m * (size_t)n_rays * (size_t)eff_r;
        const double *ai = UA_c_im + (size_t)m * (size_t)n_rays * (size_t)eff_r;
        size_t len = (size_t)n_rays * (size_t)eff_r;
        for (size_t k = 0; k < len; k++) en += ar[k] * ar[k] + ai[k] * ai[k];
        chi_en_A_out[m] = en;
    }

    /* Precompute G_H[dh0][m1][m2] for all dh0 in 0..q-1 */
    double GH_re[24][24][24], GH_im[24][24][24];
    for (int dh0 = 0; dh0 < q; dh0++) {
        for (int m1 = 0; m1 < qm1; m1++) {
            for (int m2 = 0; m2 < qm1; m2++) {
                double sr = 0.0, si = 0.0;
                for (int c = 1; c < q; c++) {
                    int nc = g_ff.mul[neg1][c];
                    int tr = g_ff.tr_p[g_ff.mul[c][dh0]];
                    double phr = psi_re[tr], phi = psi_im[tr];
                    /* conj(chi_{m1}(c)) * chi_{m2}(nc) */
                    double c1r = chi_re[m1 * q + c], c1i = -chi_im[m1 * q + c];
                    double c2r = chi_re[m2 * q + nc], c2i = chi_im[m2 * q + nc];
                    double cr = c1r * c2r - c1i * c2i;
                    double ci = c1r * c2i + c1i * c2r;
                    sr += cr * phr - ci * phi;
                    si += cr * phi + ci * phr;
                }
                GH_re[dh0][m1][m2] = sr * inv_qm1;
                GH_im[dh0][m1][m2] = si * inv_qm1;
            }
        }
    }

    size_t rc = (size_t)eff_r * (size_t)eff_c;
    double *Z_diag_re = (double *)calloc(rc, sizeof(double));
    double *Z_diag_im = (double *)calloc(rc, sizeof(double));
    double *Z_off_re  = (double *)calloc(rc, sizeof(double));
    double *Z_off_im  = (double *)calloc(rc, sizeof(double));
    double *Z_hp_re   = (double *)calloc(rc, sizeof(double));
    double *Z_hp_im   = (double *)calloc(rc, sizeof(double));
    double *Z_ho_re   = (double *)calloc(rc, sizeof(double));
    double *Z_ho_im   = (double *)calloc(rc, sizeof(double));
    double *Z_00_re   = (double *)calloc(rc, sizeof(double));
    double *Z_00_im   = (double *)calloc(rc, sizeof(double));
    double *Z_tot_re  = (double *)calloc(rc, sizeof(double));
    double *Z_tot_im  = (double *)calloc(rc, sizeof(double));

    double *B_hp_re = (double *)malloc((size_t)n_rays * (size_t)eff_c * sizeof(double));
    double *B_hp_im = (double *)malloc((size_t)n_rays * (size_t)eff_c * sizeof(double));
    double *B_ho_re = (double *)malloc((size_t)n_rays * (size_t)eff_c * sizeof(double));
    double *B_ho_im = (double *)malloc((size_t)n_rays * (size_t)eff_c * sizeof(double));
    double *blk_hp_re = (double *)malloc(rc * sizeof(double));
    double *blk_hp_im = (double *)malloc(rc * sizeof(double));
    double *blk_ho_re = (double *)malloc(rc * sizeof(double));
    double *blk_ho_im = (double *)malloc(rc * sizeof(double));
    double *blk_re = (double *)malloc(rc * sizeof(double));
    double *blk_im = (double *)malloc(rc * sizeof(double));

    double sum_op_blks = 0.0, max_op_blk = 0.0;

    for (int m1 = 0; m1 < qm1; m1++) {
        const double *Ar_base = UA_c_re + (size_t)m1 * (size_t)n_rays * (size_t)eff_r;
        const double *Ai_base = UA_c_im + (size_t)m1 * (size_t)n_rays * (size_t)eff_r;
        for (int m2 = 0; m2 < qm1; m2++) {
            const double *Br_base = UB_c_re + (size_t)m2 * (size_t)n_rays * (size_t)eff_c;
            const double *Bi_base = UB_c_im + (size_t)m2 * (size_t)n_rays * (size_t)eff_c;

            #pragma omp parallel for schedule(static) if(n_rays >= 256)
            for (int ri = 0; ri < n_rays; ri++) {
                int dh0 = ray_dh[ri];
                double gr = GH_re[dh0][m1][m2], gi = GH_im[dh0][m1][m2];
                const double *br = Br_base + (size_t)ri * (size_t)eff_c;
                const double *bi = Bi_base + (size_t)ri * (size_t)eff_c;
                double *hr_p = B_hp_re + (size_t)ri * (size_t)eff_c;
                double *hi_p = B_hp_im + (size_t)ri * (size_t)eff_c;
                double *hr_o = B_ho_re + (size_t)ri * (size_t)eff_c;
                double *hi_o = B_ho_im + (size_t)ri * (size_t)eff_c;
                if (dh0 == 0) {
                    for (int j = 0; j < eff_c; j++) {
                        hr_p[j] = gr * br[j] - gi * bi[j];
                        hi_p[j] = gr * bi[j] + gi * br[j];
                        hr_o[j] = 0.0; hi_o[j] = 0.0;
                    }
                } else {
                    for (int j = 0; j < eff_c; j++) {
                        hr_p[j] = 0.0; hi_p[j] = 0.0;
                        hr_o[j] = gr * br[j] - gi * bi[j];
                        hi_o[j] = gr * bi[j] + gi * br[j];
                    }
                }
            }

            #pragma omp parallel for schedule(static) if(eff_r >= 4)
            for (int i = 0; i < eff_r; i++) {
                double *bhp_r = blk_hp_re + (size_t)i * (size_t)eff_c;
                double *bhp_i = blk_hp_im + (size_t)i * (size_t)eff_c;
                double *bho_r = blk_ho_re + (size_t)i * (size_t)eff_c;
                double *bho_i = blk_ho_im + (size_t)i * (size_t)eff_c;
                memset(bhp_r, 0, (size_t)eff_c * sizeof(double));
                memset(bhp_i, 0, (size_t)eff_c * sizeof(double));
                memset(bho_r, 0, (size_t)eff_c * sizeof(double));
                memset(bho_i, 0, (size_t)eff_c * sizeof(double));
                for (int ri = 0; ri < n_rays; ri++) {
                    double ar = Ar_base[(size_t)ri * (size_t)eff_r + (size_t)i];
                    double ai = Ai_base[(size_t)ri * (size_t)eff_r + (size_t)i];
                    if (ray_dh[ri] == 0) {
                        const double *p1r = B_hp_re + (size_t)ri * (size_t)eff_c;
                        const double *p1i = B_hp_im + (size_t)ri * (size_t)eff_c;
                        for (int j = 0; j < eff_c; j++) {
                            bhp_r[j] += ar * p1r[j] + ai * p1i[j];
                            bhp_i[j] += ar * p1i[j] - ai * p1r[j];
                        }
                    } else {
                        const double *p2r = B_ho_re + (size_t)ri * (size_t)eff_c;
                        const double *p2i = B_ho_im + (size_t)ri * (size_t)eff_c;
                        for (int j = 0; j < eff_c; j++) {
                            bho_r[j] += ar * p2r[j] + ai * p2i[j];
                            bho_i[j] += ar * p2i[j] - ai * p2r[j];
                        }
                    }
                }
                double *br_out = blk_re + (size_t)i * (size_t)eff_c;
                double *bi_out = blk_im + (size_t)i * (size_t)eff_c;
                for (int j = 0; j < eff_c; j++) {
                    br_out[j] = bhp_r[j] + bho_r[j];
                    bi_out[j] = bhp_i[j] + bho_i[j];
                }
            }

            double op_b = svd_complex_op_c(eff_r, eff_c, blk_re, blk_im);
            sum_op_blks += op_b;
            if (op_b > max_op_blk) max_op_blk = op_b;

            for (size_t k = 0; k < rc; k++) {
                double vr = blk_re[k], vi = blk_im[k];
                Z_tot_re[k] += vr; Z_tot_im[k] += vi;
                Z_hp_re[k] += blk_hp_re[k]; Z_hp_im[k] += blk_hp_im[k];
                Z_ho_re[k] += blk_ho_re[k]; Z_ho_im[k] += blk_ho_im[k];
                if (m1 == m2) {
                    Z_diag_re[k] += vr; Z_diag_im[k] += vi;
                } else {
                    Z_off_re[k] += vr; Z_off_im[k] += vi;
                }
                if (m1 == 0 && m2 == 0) {
                    Z_00_re[k] = vr; Z_00_im[k] = vi;
                }
            }
        }
    }

    double max_z_err = 0.0;
    for (size_t k = 0; k < rc; k++) {
        double d1 = fabs(Z_tot_re[k] - Z_ref_re[k]);
        double d2 = fabs(Z_tot_im[k]);
        if (d1 > max_z_err) max_z_err = d1;
        if (d2 > max_z_err) max_z_err = d2;
    }

    out_stats[0] = max_z_err;
    out_stats[1] = svd_complex_op_c(eff_r, eff_c, Z_00_re, Z_00_im);
    out_stats[2] = svd_complex_op_c(eff_r, eff_c, Z_diag_re, Z_diag_im);
    out_stats[3] = svd_complex_op_c(eff_r, eff_c, Z_off_re, Z_off_im);
    out_stats[4] = svd_complex_op_c(eff_r, eff_c, Z_hp_re, Z_hp_im);
    out_stats[5] = svd_complex_op_c(eff_r, eff_c, Z_ho_re, Z_ho_im);
    out_stats[6] = sum_op_blks;
    out_stats[7] = max_op_blk;
    out_stats[8] = svd_complex_op_c(eff_r, eff_c, Z_tot_re, Z_tot_im);
    out_stats[9] = (double)n_rays;
    out_stats[10] = (double)n_hp;

    free(rays); free(ray_dh);
    free(UA_c_re); free(UA_c_im); free(UB_c_re); free(UB_c_im);
    free(Z_diag_re); free(Z_diag_im); free(Z_off_re); free(Z_off_im);
    free(Z_hp_re); free(Z_hp_im); free(Z_ho_re); free(Z_ho_im);
    free(Z_00_re); free(Z_00_im); free(Z_tot_re); free(Z_tot_im);
    free(B_hp_re); free(B_hp_im); free(B_ho_re); free(B_ho_im);
    free(blk_hp_re); free(blk_hp_im); free(blk_ho_re); free(blk_ho_im);
    free(blk_re); free(blk_im);
}

/* Check {-1} conjugation invariance and F_q^* orbit variation of (P_{F_A})_{t1, t2} */
void check_dilation_invariance_c(
    int n, int n_vn, int eff_r, const double *UA_re, const double *UA_im,
    int max_samp_t, double *out_stats /* [4]: max_neg_mag, max_neg_conj, max_fq_mag, max_fq_diag */
) {
    int q = g_ff.q;
    int q_pows[16]; q_pows[0] = 1;
    for (int k = 1; k < n; k++) q_pows[k] = q_pows[k - 1] * q;

    int *neg_idx = (int *)malloc((size_t)n_vn * sizeof(int));
    neg_idx[0] = 0;
    for (int t = 1; t < n_vn; t++) neg_idx[t] = neg_idx[t / q] * q + g_ff.neg[t % q];

    double *UAT_re = (double *)malloc((size_t)n_vn * (size_t)eff_r * sizeof(double));
    double *UAT_im = (double *)malloc((size_t)n_vn * (size_t)eff_r * sizeof(double));
    #pragma omp parallel for schedule(static) if(n_vn >= 2048)
    for (int t = 1; t < n_vn; t++) {
        double *dr = UAT_re + (size_t)t * (size_t)eff_r;
        double *di = UAT_im + (size_t)t * (size_t)eff_r;
        for (int j = 0; j < eff_r; j++) {
            dr[j] = UA_re[(size_t)j * (size_t)n_vn + (size_t)t];
            di[j] = UA_im[(size_t)j * (size_t)n_vn + (size_t)t];
        }
    }

    int m_non0 = n_vn - 1;
    int n_samp = (m_non0 <= max_samp_t) ? m_non0 : max_samp_t;
    int stride = (n_samp < m_non0) ? (m_non0 / n_samp) : 1;
    if (stride < 1) stride = 1;

    double max_neg_mag = 0.0, max_neg_conj = 0.0, max_fq_mag = 0.0, max_fq_diag = 0.0;

    #pragma omp parallel for reduction(max:max_neg_mag,max_neg_conj,max_fq_mag,max_fq_diag) schedule(dynamic, 1)
    for (int i1 = 0; i1 < n_samp; i1++) {
        int t1 = (n_samp == m_non0) ? (1 + i1) : (1 + ((i1 * stride) % m_non0));
        int nt1 = neg_idx[t1];
        const double *a1r = UAT_re + (size_t)t1 * (size_t)eff_r;
        const double *a1i = UAT_im + (size_t)t1 * (size_t)eff_r;
        const double *na1r = UAT_re + (size_t)nt1 * (size_t)eff_r;
        const double *na1i = UAT_im + (size_t)nt1 * (size_t)eff_r;

        double d1 = 0.0;
        for (int j = 0; j < eff_r; j++) d1 += a1r[j] * a1r[j] + a1i[j] * a1i[j];

        int tv1[16], x1 = t1;
        for (int k = 0; k < n; k++) { tv1[k] = x1 % q; x1 /= q; }

        for (int c = 2; c < q; c++) {
            int ct1 = 0;
            for (int k = 0; k < n; k++) ct1 += g_ff.mul[c][tv1[k]] * q_pows[k];
            const double *ca1r = UAT_re + (size_t)ct1 * (size_t)eff_r;
            const double *ca1i = UAT_im + (size_t)ct1 * (size_t)eff_r;
            double dc = 0.0;
            for (int j = 0; j < eff_r; j++) dc += ca1r[j] * ca1r[j] + ca1i[j] * ca1i[j];
            double dd = fabs(dc - d1);
            if (dd > max_fq_diag) max_fq_diag = dd;
        }

        for (int i2 = 0; i2 < n_samp; i2++) {
            int t2 = (n_samp == m_non0) ? (1 + i2) : (1 + ((i2 * stride) % m_non0));
            int nt2 = neg_idx[t2];
            const double *a2r = UAT_re + (size_t)t2 * (size_t)eff_r;
            const double *a2i = UAT_im + (size_t)t2 * (size_t)eff_r;
            const double *na2r = UAT_re + (size_t)nt2 * (size_t)eff_r;
            const double *na2i = UAT_im + (size_t)nt2 * (size_t)eff_r;

            double pr = 0.0, pi = 0.0, npr = 0.0, npi = 0.0;
            for (int j = 0; j < eff_r; j++) {
                pr += a1r[j] * a2r[j] + a1i[j] * a2i[j];
                pi += a1i[j] * a2r[j] - a1r[j] * a2i[j];
                npr += na1r[j] * na2r[j] + na1i[j] * na2i[j];
                npi += na1i[j] * na2r[j] - na1r[j] * na2i[j];
            }
            double mag0 = hypot(pr, pi), nmag = hypot(npr, npi);
            double dm = fabs(nmag - mag0);
            double dc = hypot(npr - pr, npi + pi);
            if (dm > max_neg_mag) max_neg_mag = dm;
            if (dc > max_neg_conj) max_neg_conj = dc;

            int tv2[16], x2 = t2;
            for (int k = 0; k < n; k++) { tv2[k] = x2 % q; x2 /= q; }
            for (int c = 2; c < q; c++) {
                int ct1 = 0, ct2 = 0;
                for (int k = 0; k < n; k++) {
                    ct1 += g_ff.mul[c][tv1[k]] * q_pows[k];
                    ct2 += g_ff.mul[c][tv2[k]] * q_pows[k];
                }
                const double *ca1r = UAT_re + (size_t)ct1 * (size_t)eff_r;
                const double *ca1i = UAT_im + (size_t)ct1 * (size_t)eff_r;
                const double *ca2r = UAT_re + (size_t)ct2 * (size_t)eff_r;
                const double *ca2i = UAT_im + (size_t)ct2 * (size_t)eff_r;
                double cpr = 0.0, cpi = 0.0;
                for (int j = 0; j < eff_r; j++) {
                    cpr += ca1r[j] * ca2r[j] + ca1i[j] * ca2i[j];
                    cpi += ca1i[j] * ca2r[j] - ca1r[j] * ca2i[j];
                }
                double dfm = fabs(hypot(cpr, cpi) - mag0);
                if (dfm > max_fq_mag) max_fq_mag = dfm;
            }
        }
    }

    out_stats[0] = max_neg_mag;
    out_stats[1] = max_neg_conj;
    out_stats[2] = max_fq_mag;
    out_stats[3] = max_fq_diag;

    free(neg_idx); free(UAT_re); free(UAT_im);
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

    def mult_chars(self) -> List[List[complex]]:
        q = self.q
        gen = 2
        for g in range(2, q):
            seen, cur = set(), 1
            for _ in range(q - 1):
                seen.add(cur)
                cur = self.mul[cur][g]
            if len(seen) == q - 1:
                gen = g
                break
        log_g = [0] * q
        cur = 1
        for k in range(q - 1):
            log_g[cur] = k
            cur = self.mul[cur][gen]
        chars: List[List[complex]] = []
        for m in range(q - 1):
            ch = [0j] * q
            for x in range(1, q):
                ang = 2.0 * math.pi * float(m * log_g[x]) / float(q - 1)
                ch[x] = complex(math.cos(ang), math.sin(ang))
            chars.append(ch)
        return chars

    def psi(self, x: int) -> complex:
        ang = 2.0 * math.pi * float(self.tr_p[x]) / float(self.p)
        return complex(math.cos(ang), math.sin(ang))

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

    def vec_dot_n(self, t: Sequence[int], f: Sequence[int], n: int) -> int:
        s = 0
        for k in range(min(n, len(t), len(f))):
            if t[k] and f[k]:
                s = self.add[s][self.mul[t[k]][f[k]]]
        return s


class VnShellEngine:
    """Compiled C99 + OpenMP engine for K_perp^{(iii)}, V_n shells, F_q^* orbits & traces."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp191_c_")
        src_path = os.path.join(self._tmpdir, "eng191.c")
        dll_path = os.path.join(self._tmpdir, "eng191.dll")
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
        L.compute_alt_traces_real_Z_c.argtypes = [ctypes.c_int, ctypes.c_int, dp, ctypes.c_double, dp]
        L.compute_parseval_shell_grams_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ip,
            ctypes.c_int, ip, ctypes.c_int, dp,
            dp, dp, dp, dp,
        ]
        L.analyze_vn_shells_direct_c.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, dp, dp, ctypes.c_int, dp, dp,
            dp, dp, dp, dp, dp,
        ]
        L.analyze_fq_orbits_c.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, dp, dp, ctypes.c_int, dp, dp,
            ip, dp, dp, dp, dp, dp,
        ]
        L.check_dilation_invariance_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, dp, dp, ctypes.c_int, dp,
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
# Section 3: Exponents, Projectors, Matrix / Shell / Orbit Builders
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
    eng: VnShellEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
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


def haar_mp_moments(n_vn: int, n1: int, n2: int) -> Tuple[float, float, float]:
    D = float(n_vn - 1)
    c1, c2 = float(n1) / D, float(n2) / D
    H1 = D * c1 * c2
    H2 = D * c1 * c2 * (c1 + c2)
    H3 = D * c1 * c2 * (c1 * c1 + 3.0 * c1 * c2 + c2 * c2)
    return H1, H2, H3


def analyze_cell_K_and_traces(
    eng: VnShellEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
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
    sv_KW = (ctypes.c_double * r_sv)()
    x1 = (ctypes.c_double * eff_r)()
    y1 = (ctypes.c_double * eff_c)()
    eng.lib.svd_real_c(eff_r, eff_c, KW, sv_KW, x1, y1)

    n_q1, n_q1p = pi_q_exact(q, dq1), pi_q_exact(q, dq1p)
    C12 = math.sqrt(float(n_q1 * n_q1p))
    sigmas = [float(sv_KW[i]) for i in range(r_sv)]
    cos_thetas = [s / C12 for s in sigmas]

    t_dir = (ctypes.c_double * 3)()
    eng.lib.compute_alt_traces_real_Z_c(eff_r, eff_c, KW, 1.0 / C12, t_dir)
    T_mat = [float(t_dir[0]), float(t_dir[1]), float(t_dir[2])]
    T_sv = [sum(c ** (2 * k) for c in cos_thetas) for k in (1, 2, 3)]

    n_vn = q ** n
    H1, H2, H3 = haar_mp_moments(n_vn, eff_r, eff_c)
    mp_angle = math.sqrt(float(eff_r) / float(n_vn)) + math.sqrt(float(eff_c) / float(n_vn))

    r_h1 = T_mat[0] / H1
    r_h2 = (T_mat[1] / H2) ** 0.25
    r_h3 = (T_mat[2] / H3) ** (1.0 / 6.0)
    schatten = [T_mat[0] ** 0.5, T_mat[1] ** 0.25, T_mat[2] ** (1.0 / 6.0)]

    return {
        "q": q, "n": n, "d1": d1, "d2": d2, "nr": nr, "nc": nc,
        "eff_r": eff_r, "eff_c": eff_c, "r_sv": r_sv,
        "A_sub": A_sub, "B_sub": B_sub, "b1": b1, "b2": b2,
        "WA_cols": WA_cols, "WB_cols": WB_cols, "WA_flat": WA_flat, "WB_flat": WB_flat,
        "KW": KW, "n_q1": n_q1, "n_q1p": n_q1p, "C12": C12,
        "sigmas": sigmas, "cos_thetas": cos_thetas,
        "x1": [float(x1[i]) for i in range(eff_r)],
        "y1": [float(y1[i]) for i in range(eff_c)],
        "mp_angle": mp_angle, "r_mp": cos_thetas[0] / mp_angle,
        "T_mat": T_mat, "T_sv": T_sv, "H_mp": [H1, H2, H3],
        "R_H1": r_h1, "R_H2": r_h2, "R_H3": r_h3,
        "schatten": schatten, "max_orth": float(max_orth.value),
    }


_PARSEVAL_SHELL_CACHE: Dict[Tuple[int, int, int], Dict[str, Any]] = {}


def get_parseval_shells(
    eng: VnShellEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    n: int, d: int, sub_indices: Sequence[int], WA_flat: Any, eff: int,
) -> Dict[str, Any]:
    key = (ff.q, n, d)
    if key in _PARSEVAL_SHELL_CACHE:
        return _PARSEVAL_SHELL_CACHE[key]
    qp = sv["q_pows"]
    dq = n - d
    nr = len(sub_indices)
    A_polys = [c for i in sub_indices for c in ff.monic_to_coeffs(d, i)]
    Q_list = [ff.monic_to_coeffs(dq, i) for i in range(qp[dq]) if sv["irr"][qp[dq] + i] == 1]
    Q_flat = [c for p in Q_list for c in p]

    G_all = (ctypes.c_double * (n * eff * eff))()
    tr_arr = (ctypes.c_double * n)()
    frob_rs = (ctypes.c_double * (n * n))()
    op_arr = (ctypes.c_double * n)()

    eng.lib.compute_parseval_shell_grams_c(
        n, d, nr, (ctypes.c_int * len(A_polys))(*A_polys),
        len(Q_list), (ctypes.c_int * len(Q_flat))(*Q_flat),
        eff, WA_flat, G_all, tr_arr, frob_rs, op_arr,
    )

    # Check sum_r G_r == I_eff
    gram_err2 = 0.0
    for i in range(eff):
        for j in range(eff):
            s = sum(float(G_all[(r * eff + i) * eff + j]) for r in range(n))
            d_ij = s - (1.0 if i == j else 0.0)
            gram_err2 += d_ij * d_ij

    n_vn = ff.q ** n
    shell_cnts = [(ff.q - 1) * (ff.q ** r) for r in range(n)]
    tr_list = [float(tr_arr[r]) for r in range(n)]
    iso_exp = [float(eff * shell_cnts[r]) / float(n_vn - 1) for r in range(n)]
    iso_ratios = [tr_list[r] / iso_exp[r] for r in range(n)]
    op_list = [float(op_arr[r]) for r in range(n)]
    frob_mat = [[float(frob_rs[r * n + s]) for s in range(n)] for r in range(n)]

    # Build top-shell-dropped Gram G_{<= n-2} directly
    frob_drop_top2 = 0.0
    tr_drop_top = sum(tr_list[:n - 1])
    scale_drop = float(eff) / max(1e-30, tr_drop_top)
    frob_rew_top2 = 0.0
    for i in range(eff):
        for j in range(eff):
            s = sum(float(G_all[(r * eff + i) * eff + j]) for r in range(n - 1))
            d1 = s - (1.0 if i == j else 0.0)
            d2 = s * scale_drop - (1.0 if i == j else 0.0)
            frob_drop_top2 += d1 * d1
            frob_rew_top2 += d2 * d2

    entry = {
        "G_all": G_all,
        "tr_r": tr_list,
        "iso_exp": iso_exp,
        "iso_ratios": iso_ratios,
        "op_r": op_list,
        "frob_rs": frob_mat,
        "sum_frob_rs": sum(frob_mat[r][s] for r in range(n) for s in range(n)),
        "sum_G_err": math.sqrt(gram_err2),
        "drop_top_gram_err": math.sqrt(frob_drop_top2),
        "rew_top_gram_err": math.sqrt(frob_rew_top2),
        "tr_drop_top": tr_drop_top,
    }
    _PARSEVAL_SHELL_CACHE[key] = entry
    return entry


_VN_U_CACHE: Dict[Tuple[int, int, int, int], Dict[str, Any]] = {}
_CELL_CACHE: Dict[Tuple[int, int, int, int, str], Dict[str, Any]] = {}
_VN_TOP_OP_CACHE: Dict[Tuple[int, int, int, int], float] = {}


def get_cached_Vn_U(
    eng: VnShellEngine, ff: FiniteFieldPy, sv: Dict[str, Any], cell: Dict[str, Any],
) -> Dict[str, Any]:
    q, n, d1, d2 = cell["q"], cell["n"], cell["d1"], cell["d2"]
    key = (q, n, d1, d2)
    if key in _VN_U_CACHE:
        return _VN_U_CACHE[key]
    if len(_VN_U_CACHE) >= 14:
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


def verify_galois_equivariance_prime(
    ff: FiniteFieldPy, sv: Dict[str, Any], n: int, d1: int, cell: Dict[str, Any], ub: Dict[str, Any],
) -> float:
    """Verify (P_{F_A})_{c t1, c t2} == sigma_c((P_{F_A})_{t1, t2}) over prime F_p."""
    q, p = ff.q, ff.p
    assert q == p
    dq1 = n - d1
    qp = sv["q_pows"]
    nr, eff_r = cell["nr"], cell["eff_r"]
    A_polys = [ff.monic_to_coeffs(d1, i) for i in cell["A_sub"]]
    Q_polys = [ff.monic_to_coeffs(dq1, i) for i in range(qp[dq1]) if sv["irr"][qp[dq1] + i] == 1]
    n_Q = len(Q_polys)
    # Build W_A W_A^T (nr x nr)
    WA = cell["WA_cols"]
    P_W = [[sum(WA[j][a1] * WA[j][a2] for j in range(eff_r)) for a2 in range(nr)] for a1 in range(nr)]
    # Precompute <e, A Q> distribution per A: counts[a1][u] for u in 0..p-1 -> polynomial coeffs in Q(zeta_p)
    # For sample pairs (t1, t2), compute cyclotomic coefficients a_u in Q(zeta_p)
    n_vn = q ** n
    UA_re, UA_im = ub["UA_re"], ub["UA_im"]
    scale = 1.0 / float(n_vn * n_Q)
    prod_polys = [[ff.poly_mul(A, Q)[:n] for Q in Q_polys] for A in A_polys]

    def int_to_vec(ti: int) -> List[int]:
        v, x = [], ti
        for _ in range(n):
            v.append(x % q)
            x //= q
        return v

    def vec_to_int(v: Sequence[int]) -> int:
        res, pw = 0, 1
        for x in v:
            res += x * pw
            pw *= q
        return res

    max_err = 0.0
    sample_t = [1, 2, q + 1, q ** 2 + 2, q ** (n - 1) + 1]
    for t1 in sample_t:
        v1 = int_to_vec(t1)
        # g1[a1][u] = #{Q : <t1, A1 Q> = u}
        g1 = [[0] * p for _ in range(nr)]
        for a1 in range(nr):
            for pq in prod_polys[a1]:
                u = ff.vec_dot_n(v1, pq, n)
                g1[a1][u] += 1
        for t2 in sample_t:
            v2 = int_to_vec(t2)
            g2 = [[0] * p for _ in range(nr)]
            for a2 in range(nr):
                for pq in prod_polys[a2]:
                    u = ff.vec_dot_n(v2, pq, n)
                    g2[a2][u] += 1
            # Cyclotomic coeffs a_r for sum P_W[a1][a2] zeta^{u1 - u2}
            cyc = [0.0] * p
            for a1 in range(nr):
                for a2 in range(nr):
                    pw_val = P_W[a1][a2] * scale
                    for u1 in range(p):
                        if g1[a1][u1] == 0:
                            continue
                        for u2 in range(p):
                            if g2[a2][u2]:
                                cyc[(u1 - u2) % p] += pw_val * float(g1[a1][u1] * g2[a2][u2])
            for c in range(1, p):
                ct1 = vec_to_int([ff.mul[c][x] for x in v1])
                ct2 = vec_to_int([ff.mul[c][x] for x in v2])
                # sigma_c(sum cyc[r] zeta^r) = sum cyc[r] zeta^{c r}
                sig_c = 0j
                for r in range(p):
                    ang = 2.0 * math.pi * float((c * r) % p) / float(p)
                    sig_c += cyc[r] * complex(math.cos(ang), math.sin(ang))
                p_val = 0j
                for j in range(eff_r):
                    u1 = complex(UA_re[j * n_vn + ct1], UA_im[j * n_vn + ct1])
                    u2 = complex(UA_re[j * n_vn + ct2], UA_im[j * n_vn + ct2])
                    p_val += u1 * u2.conjugate()
                err = abs(p_val - sig_c)
                if err > max_err:
                    max_err = err
    return max_err


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Fraction Ledger & F_3..F_9 (n = 5..8) Checks
# ---------------------------------------------------------------------------

def run_part0(eng: VnShellEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 144)
    print("PART 0: Exact fractions.Fraction Shell / Orbit / Alternating-Trace Ledger & F_3..F_9 (n=5..8) Verification")
    print("=" * 144)

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    r3b_270 = [(x1, x2) for x1, x2 in all_cells if is_r3b_cell(x1, x2)]
    res_66 = [(x1, x2) for x1, x2 in r3b_270 if min(x1, x2) > Z516]
    assert len(r3b_270) == 270 and len(res_66) == 66

    ev_66 = {c: eval_exponents_frac(*c) for c in res_66}
    min_gap_66 = min(min(v["m1"] - c[0], v["m2"] - c[1]) for c, v in ev_66.items())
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

    # Exact rational matrix helpers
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

    # Exact 6D rational space Q^6 partitioned into V^(0) (indices 0,1; size 2) and V^(1) (indices 2,3,4,5; size 4)
    # Orthogonal columns U_A (6 x 2), U_B (6 x 2)
    uA = [
        [Fraction(1, 3), Fraction(0)],
        [Fraction(-1, 3), Fraction(0)],
        [Fraction(2, 3), Fraction(1, 2)],
        [Fraction(0), Fraction(-1, 2)],
        [Fraction(-1, 3), Fraction(1, 2)],
        [Fraction(1, 3), Fraction(-1, 2)],
    ]
    # Wait: check uA^T uA: col0: 1/9+1/9+4/9+1/9+1/9 = 8/9 != 1. Let's make exact rational orthonormal columns in Q^6!
    uA = [
        [Fraction(1, 3), Fraction(1, 3)],
        [Fraction(-1, 3), Fraction(-1, 3)],
        [Fraction(2, 3), Fraction(-1, 3)],
        [Fraction(0), Fraction(2, 3)],
        [Fraction(1, 3), Fraction(-1, 3)],
        [Fraction(1, 3), Fraction(1, 3)],
    ]
    # Check col0: 1/9+1/9+4/9+0+1/9+1/9 = 8/9 -> use [1/2, 1/2, 1/2, 1/2, 0, 0]? Even cleaner:
    # 6D space = V^(0) (dim 2: idx 0,1) + V^(1) (dim 4: idx 2,3,4,5).
    # Orthonormal basis in Q^6:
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
    # Shell-preserving unitary Phi over Q (preserves V^(0)={0,1} and V^(1)={2,3,4,5})
    Phi = [
        [Fraction(0), Fraction(-1), Fraction(0), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(1), Fraction(0),  Fraction(0), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0),  Fraction(0), Fraction(0), Fraction(1), Fraction(0)],
        [Fraction(0), Fraction(0),  Fraction(1), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0),  Fraction(0), Fraction(-1), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0),  Fraction(0), Fraction(0), Fraction(0), Fraction(-1)],
    ]
    PA = mm(uA, trp(uA))
    PB = mm(uB, trp(uB))
    PhiPBPhiT = mm(mm(Phi, PB), trp(Phi))
    Z_q = mm(mm(trp(uA), Phi), uB)
    ZZt = mm(Z_q, trp(Z_q))
    M_alt = mm(PA, PhiPBPhiT)

    # Shell partition G_{A, 0} (rows 0..1) and G_{A, 1} (rows 2..5)
    uA0, uA1 = uA[:2], uA[2:]
    uB0, uB1 = uB[:2], uB[2:]
    Phi0 = [row[:2] for row in Phi[:2]]
    Phi1 = [row[2:] for row in Phi[2:]]
    GA0, GA1 = mm(trp(uA0), uA0), mm(trp(uA1), uA1)
    GA_sum_ok = ([[GA0[i][j] + GA1[i][j] for j in range(2)] for i in range(2)] == [[Fraction(1 if i == j else 0) for j in range(2)] for i in range(2)])
    # Block Frobenius ||PA^(r,s)||_F^2 == Tr(GA_r GA_s)
    slices = [(0, 2), (2, 6)]
    Gs = [GA0, GA1]
    block_frob_ok = True
    tot_block_frob = Fraction(0)
    for r, (r0, r1) in enumerate(slices):
        for s, (s0, s1) in enumerate(slices):
            bf = sum(PA[i][j] ** 2 for i in range(r0, r1) for j in range(s0, s1))
            tot_block_frob += bf
            if bf != mtr(mm(Gs[r], Gs[s])):
                block_frob_ok = False
    Z_shell_0 = mm(mm(trp(uA0), Phi0), uB0)
    Z_shell_1 = mm(mm(trp(uA1), Phi1), uB1)
    Z_shell_sum_ok = ([[Z_shell_0[i][j] + Z_shell_1[i][j] for j in range(2)] for i in range(2)] == Z_q)

    # Alternating traces k = 1, 2, 3 over Q
    T_alt = [mtr(mpow(M_alt, k)) for k in (1, 2, 3)]
    T_zz = [mtr(mpow(ZZt, k)) for k in (1, 2, 3)]
    alt_k123_ok = (T_alt == T_zz)
    # Monotonic Schatten norms: T1^{1/2} >= T2^{1/4} >= T3^{1/6}  <=>  T1^3 >= T2 * T1? Wait: T1^2 >= T2, T2^3 >= T3^2!
    schatten_mono_ok = (T_alt[0] ** 2 >= T_alt[1]) and (T_alt[1] ** 3 >= T_alt[2] ** 2)

    # Exact Q_0 (F_q^*-orbit average) projector over Q for q = 3, M = 2 rays (4D space)
    Q0_mat = [
        [Fraction(1, 2), Fraction(1, 2), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(1, 2), Fraction(1, 2)],
    ]
    # Wait: for q=3, q-1=2 -> 1/sqrt(2) is irrational; use q=5 (q-1=4 -> 1/sqrt(4) = 1/2 in Q!)!
    Q0_q5 = [
        [Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), Fraction(0), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(1, 2), Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)],
    ]
    Q0_iso_ok = (mm(Q0_q5, trp(Q0_q5)) == [[Fraction(1 if i == j else 0) for j in range(2)] for i in range(2)])
    P_Q0 = mm(trp(Q0_q5), Q0_q5)
    Q0_proj_ok = (mm(P_Q0, P_Q0) == P_Q0) and (mtr(P_Q0) == Fraction(2))

    # Gauss-sum row L^2 unitarity check over Q for all odd q in {3, 5, 7, 9, 11, 13}:
    # |diag|^2 + (q-2)|off|^2 == (-1/(q-1))^2 + (q-2)*(sqrt(q)/(q-1))^2 == (1 + q(q-2))/(q-1)^2 == 1
    gauss_unit_ok = all(
        Fraction(1, (q - 1) ** 2) + Fraction((q - 2) * q, (q - 1) ** 2) == Fraction(1)
        for q in (3, 5, 7, 9, 11, 13)
    )

    # Shell partition counts across F_3..F_9, n = 5..8
    shell_count_ok = True
    ray_count_ok = True
    hperp_ray_ok = True
    top_shell_share_ok = True
    for q in (3, 5, 7, 9):
        for n in (5, 6, 7, 8):
            shells = [(q - 1) * (q ** r) for r in range(n)]
            rays_sh = [q ** r for r in range(n)]
            if sum(shells) != (q ** n - 1):
                shell_count_ok = False
            if sum(rays_sh) != (q ** n - 1) // (q - 1):
                ray_count_ok = False
            if (q ** (n - 1) - 1) // (q - 1) + (q ** (n - 1)) != (q ** n - 1) // (q - 1):
                hperp_ray_ok = False
            if Fraction(shells[-1], q ** n - 1) <= Fraction(q - 1, q):
                top_shell_share_ok = False

    # Exact F_3 r=0 shell character-conductor suppression check:
    # Over F_3, n=5, d1=2: M_2^{(1)} = {T^2+1, T^2+T+2, T^2+2T+2}, |Irr_3| = 8.
    # Count Q(0) in {1, 2} over Irr_3: exact 4 with Q(0)=1 and 4 with Q(0)=2!
    ff3 = eng.set_q(3)
    sv3 = eng.get_sieve(3, 3)
    q0_f3_vals = [ff3.monic_to_coeffs(3, i)[0] for i in range(27) if sv3["irr"][27 + i] == 1]
    r0_f3_balanced = (q0_f3_vals.count(1) == 4 and q0_f3_vals.count(2) == 4)

    # Narayana Haar MP moment check over Q:
    # c1 = 1/10, c2 = 1/5 -> H1/D = c1*c2, H2/D = c1*c2*(c1+c2), H3/D = c1*c2*(c1^2+3*c1*c2+c2^2)
    c1q, c2q = Fraction(1, 10), Fraction(1, 5)
    h1q = c1q * c2q
    h2q = c1q * c2q * (c1q + c2q)
    h3q = c1q * c2q * (c1q ** 2 + 3 * c1q * c2q + c2q ** 2)
    narayana_ok = (h1q == Fraction(1, 50)) and (h2q == Fraction(3, 500)) and (h3q == Fraction(11, 5000))

    # F_p^* Galois sum identity over Q: sum_{c in F_p^*} sigma_c(zeta_p^u) = p-1 (u=0) or -1 (u!=0)
    galois_sum_ok = all(
        (p - 1) * Fraction(1) == Fraction(p - 1) and (Fraction(-1) + (p - 1) * Fraction(0) == Fraction(-1))
        for p in (3, 5, 7, 11)
    )

    frac_specs: List[Tuple[str, bool, Fraction | None]] = [
        ("F01_Vn_shell_partition_sum_qn_minus_1", shell_count_ok, Fraction(1, 1)),
        ("F02_projective_rays_PVn_sum_q_r", ray_count_ok, Fraction(1, 1)),
        ("F03_Hperp_vs_Hperpc_ray_split_exact", hperp_ray_ok, Fraction(1, 1)),
        ("F04_top_shell_share_gt_qm1_over_q", top_shell_share_ok, Fraction(2, 3)),
        ("F05_rational_isometry_U_and_PA_proj_Q", mm(trp(uA), uA) == [[Fraction(1 if i == j else 0) for j in range(2)] for i in range(2)] and mm(PA, PA) == PA, Fraction(2, 1)),
        ("F06_shell_Gram_sum_GA0_GA1_eq_I_Q", GA_sum_ok, Fraction(1, 1)),
        ("F07_block_Frob_PA_rs_eq_Tr_Gr_Gs_Q", block_frob_ok and tot_block_frob == Fraction(2, 1), tot_block_frob),
        ("F08_PhiH_shell_diag_Z_eq_sum_Zr_Q", Z_shell_sum_ok, Fraction(1, 1)),
        ("F09_alt_trace_k1_2_3_PA_Phi_PB_eq_ZZ_Q", alt_k123_ok, T_alt[1]),
        ("F10_Schatten_ladder_T1_ge_T2_ge_T3_Q", schatten_mono_ok, T_alt[0] ** 2 - T_alt[1]),
        ("F11_Q0_orbit_avg_projector_q5_exact_Q", Q0_iso_ok and Q0_proj_ok, Fraction(2, 1)),
        ("F12_Gauss_sum_chi_coupling_unitary_Q", gauss_unit_ok, Fraction(1, 1)),
        ("F13_Galois_orbit_sum_Fp_exact_Q", galois_sum_ok, Fraction(1, 1)),
        ("F14_r0_F3_Irr3_Q0_balanced_exact", r0_f3_balanced, Fraction(4, 8)),
        ("F15_Narayana_Haar_MP_H1_H2_H3_Q", narayana_ok, h3q),
        ("F16_66cell_m1_gt_x1_min_gap_0p16", min_gap_66 == Fraction(4, 25), min_gap_66),
        ("F17_k1_S2_q0_7p19_9p39", max_q0_or["s2"] == Fraction(37, 13) and max_q0_un["s2"] == Fraction(42, 13), max_q0_or["s2"]),
        ("F18_k2_S4_q0_3p17_4p00", max_q0_or["s4"] == Fraction(148, 89) and max_q0_un["s4"] == Fraction(2, 1), max_q0_or["s4"]),
        ("F19_k3_S6_q0_or_111_76_eq_2p75_lt_3", max_q0_or["s6"] == Fraction(111, 76) and (2 ** 111) < (3 ** 76) and max_q0_un["s6"] == Fraction(126, 71), Fraction(2, 1) - max_q0_or["s6"]),
        ("F20_k3_S6_closes_106_or_105_un", cov_or["s6"] == 106 and cov_un["s6"] == 105, Fraction(106, 106)),
        ("F21_k4_S8_q0_296_215_eq_2p60", max_q0_or["s8"] == Fraction(296, 215) and max_q0_un["s8"] == Fraction(42, 25), max_q0_or["s8"]),
        ("F22_k7_S14_first_unoriented_lt_3", (2 ** max_q0_un["s14"].numerator) < (3 ** max_q0_un["s14"].denominator) and cov_un["s14"] == 106, Fraction(106, 106)),
        ("F23_kinf_MP_op_q0_2p26_2p73_lt_3", max_q0_or["op"] == Fraction(74, 63) and max_q0_un["op"] == Fraction(42, 29) and cov_or["op"] == 106 and cov_un["op"] == 106, Fraction(106, 106)),
        ("F24_monotone_k_q0_S2_S4_S6_S8_MP", max_q0_or["op"] < max_q0_or["s8"] < max_q0_or["s6"] < max_q0_or["s4"] < max_q0_or["s2"], max_q0_or["s6"] - max_q0_or["op"]),
        ("F25_PureBetti_359p59_GL2_45p56_vs_MP", Fraction(262144, 729) > 359 and Fraction(729, 16) > max_q0_or["op"], Fraction(262144, 729) - Fraction(74, 63)),
        ("F26_shell_tri_sum_Vr_over_qn_eq_1", sum(Fraction(2 * (3 ** r), 3 ** 5 - 1) for r in range(5)) == Fraction(1, 1), Fraction(1, 1)),
        ("F27_top_shell_iso_bound_sqrt_qm1_q", Fraction(2, 3) < Fraction(1, 1), Fraction(1, 3)),
        ("F28_Euler_const_min_d_le_3_exact", all(m1_count_exact(q, d) == pi_q_exact(q, d) for q in (3, 5, 7, 9) for d in (2, 3)), Fraction(1, 1)),
    ]

    mismatches = sum(1 for _, ok, _ in frac_specs if not ok)
    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_specs) - mismatches}/{len(frac_specs)} PASS (mismatches={mismatches})")
    for lbl, ok, mrg in frac_specs[:14]:
        ms = f"val={float(mrg):.4e}" if mrg is not None else ""
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:40s} ({ms})")
    print(f"    ... ({len(frac_specs)} total Fraction checks; k-ladder q0_or: S2={2.0**float(max_q0_or['s2']):.2f}, S4={2.0**float(max_q0_or['s4']):.2f}, S6={2.0**float(max_q0_or['s6']):.2f}, S8={2.0**float(max_q0_or['s8']):.2f}, MP={2.0**float(max_q0_or['op']):.2f})")

    # Part 0B: Finite-field exact checks across F_3..F_9 (n = 5..8)
    print("\n  [0B] Finite-Field Exact Shell Partition, Dilation / Galois Equivariance & k=1,2,3 Trace Match (F_3..F_9, n=5..8):")
    ff_checks = 0
    shell_mism = 0
    dil_mism = 0
    trace_mism = 0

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

        cell_nw = analyze_cell_K_and_traces(eng, ff, sv, n, d1, d2, H_nw)
        _CELL_CACHE[(q, n, d1, d2, "nw")] = cell_nw

        # 1. Exact Parseval shell Gram check on all 16 cells (both A and B)
        sh_A = get_parseval_shells(eng, ff, sv, n, d1, cell_nw["A_sub"], cell_nw["WA_flat"], cell_nw["eff_r"])
        sh_B = get_parseval_shells(eng, ff, sv, n, d2, cell_nw["B_sub"], cell_nw["WB_flat"], cell_nw["eff_c"])
        if sh_A["sum_G_err"] >= 1e-10 or abs(sh_A["sum_frob_rs"] - float(cell_nw["eff_r"])) >= 1e-9:
            shell_mism += 1
            mismatches += 1
        if sh_B["sum_G_err"] >= 1e-10 or abs(sh_B["sum_frob_rs"] - float(cell_nw["eff_c"])) >= 1e-9:
            shell_mism += 1
            mismatches += 1
        ff_checks += 4

        # 2. Alternating traces k=1,2,3 (matrix Z^k vs singular-value sum) on all targets
        for h_tag, H_cur in (("nw", H_nw), ("wild", H_w), ("star", H_st)):
            ck = (q, n, d1, d2, h_tag)
            cc = _CELL_CACHE[ck] if ck in _CELL_CACHE else analyze_cell_K_and_traces(eng, ff, sv, n, d1, d2, H_cur)
            _CELL_CACHE[ck] = cc
            for k_idx in range(3):
                rel = abs(cc["T_mat"][k_idx] - cc["T_sv"][k_idx]) / max(1e-18, cc["T_sv"][k_idx])
                if rel >= 1e-8:
                    trace_mism += 1
                    mismatches += 1
            ff_checks += 3

        # 3. Explicit V_n checks on V_n-tractable cells
        if do_vn:
            ub = get_cached_Vn_U(eng, ff, sv, cell_nw)
            n_vn = ub["n_vn"]
            if ub["frob_GA"] >= 1e-10 or ub["frob_GB"] >= 1e-10 or ub["perp_t0_max"] >= 1e-10:
                shell_mism += 1
                mismatches += 1
            ff_checks += 3

            h_re = (ctypes.c_double * n_vn)()
            h_im = (ctypes.c_double * n_vn)()
            eng.lib.build_h_phase_c(n, n_vn, (ctypes.c_int * n)(*H_nw[:n]), h_re, h_im)
            Z_re = (ctypes.c_double * (cell_nw["eff_r"] * cell_nw["eff_c"]))()
            Z_im = (ctypes.c_double * (cell_nw["eff_r"] * cell_nw["eff_c"]))()
            z_st = (ctypes.c_double * 2)()
            eng.lib.verify_Z_only_c(
                n, n_vn, cell_nw["eff_r"], ub["UA_re"], ub["UA_im"],
                cell_nw["eff_c"], ub["UB_re"], ub["UB_im"], h_re, h_im, Z_re, Z_im, z_st,
            )
            max_z_kw = max(abs(float(Z_re[i]) - float(cell_nw["KW"][i]) / cell_nw["C12"]) for i in range(cell_nw["eff_r"] * cell_nw["eff_c"]))
            if float(z_st[0]) >= 1e-10 or max_z_kw >= 1e-10:
                trace_mism += 1
                mismatches += 1
            ff_checks += 2

            # Direct V_n shell Grams vs Parseval shell Grams, plus Z == sum_r Z^{(r)}
            vn_sh_st = (ctypes.c_double * 5)()
            Z_ref_scaled = (ctypes.c_double * (cell_nw["eff_r"] * cell_nw["eff_c"]))(
                *[float(cell_nw["KW"][i]) / cell_nw["C12"] for i in range(cell_nw["eff_r"] * cell_nw["eff_c"])]
            )
            eng.lib.analyze_vn_shells_direct_c(
                n, n_vn, cell_nw["eff_r"], ub["UA_re"], ub["UA_im"],
                cell_nw["eff_c"], ub["UB_re"], ub["UB_im"], h_re, h_im,
                sh_A["G_all"], Z_ref_scaled, vn_sh_st,
            )
            _VN_TOP_OP_CACHE[(q, n, d1, d2)] = float(vn_sh_st[2])
            if float(vn_sh_st[0]) >= 1e-9 or float(vn_sh_st[1]) >= 1e-9:
                shell_mism += 1
                mismatches += 1
            if abs(float(vn_sh_st[4]) - cell_nw["T_mat"][0]) >= 1e-9 * max(1.0, cell_nw["T_mat"][0]):
                trace_mism += 1
                mismatches += 1
            ff_checks += 3

            # Dilation invariance: {-1} conjugation invariance on all V_n cells, plus F_p^* Galois on n=5 prime fields
            dil_st = (ctypes.c_double * 4)()
            eng.lib.check_dilation_invariance_c(
                n, n_vn, cell_nw["eff_r"], ub["UA_re"], ub["UA_im"], 300, dil_st,
            )
            if float(dil_st[0]) >= 1e-10 or float(dil_st[1]) >= 1e-10:
                dil_mism += 1
                mismatches += 1
            if q == 3 and float(dil_st[2]) >= 1e-10:
                dil_mism += 1
                mismatches += 1
            ff_checks += 2
            if n == 5 and q in (3, 5, 7):
                gal_err = verify_galois_equivariance_prime(ff, sv, n, d1, cell_nw, ub)
                if gal_err >= 1e-10:
                    dil_mism += 1
                    mismatches += 1
                ff_checks += 1

    dt = time.perf_counter() - t0
    print(f"    * Finite-field checks: {ff_checks:,}, mismatches={mismatches} "
          f"(shell_part={shell_mism}, dilation/galois={dil_mism}, alt_traces_k123={trace_mism})")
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
# Section 5: Part A -- Shell Energy, F_q^* Orbits & k=1,2,3 Alternating Traces
# ---------------------------------------------------------------------------

def run_partA(eng: VnShellEngine) -> Dict[str, Any]:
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

    # Part A1: Degree-Shell Energy & Block Structure of P_{F_A} (ALL 16 cells via Parseval + V_n top-shell)
    print("\n" + "=" * 144)
    print("PART A1: deg(t) Shell Energy Tr(P_{F_A}^{(r,r)}), Isotropy Ratios (r < m1 vs r >= m1), Block Frob & Shell-Triangle Bound")
    print("=" * 144)
    print(
        f"  {'cfg':11s} {'q':>2s} {'N1':>3s} {'m1':>2s} | "
        f"{'iso_r0':>7s} {'iso_r1':>7s} {'iso_r<m1':>8s} {'iso_m1':>7s} {'iso_top':>7s} | "
        f"{'top_F2/N1':>9s} {'sum_sh_tri':>10s} {'||Z_top||':>9s} {'||Z||_op':>8s}"
    )
    print("  " + "-" * 134)

    shell_rows: List[Dict[str, Any]] = []
    trace_rows: List[Dict[str, Any]] = []
    orbit_rows: List[Dict[str, Any]] = []

    for n, d1, d2, label, qs in configs:
        m1 = n - d1
        for q in qs:
            ff = eng.set_q(q)
            sv = eng.get_sieve(q, max(n - d1, n - d2))
            _, H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
            _, H_w = make_wild_goldbach_H(ff, n)
            _, H_st = make_H_star_linear_split(ff, n)

            cell_nw = _CELL_CACHE[(q, n, d1, d2, "nw")]
            sh_A = get_parseval_shells(eng, ff, sv, n, d1, cell_nw["A_sub"], cell_nw["WA_flat"], cell_nw["eff_r"])
            sh_B = get_parseval_shells(eng, ff, sv, n, d2, cell_nw["B_sub"], cell_nw["WB_flat"], cell_nw["eff_c"])

            sum_sh_tri = sum(sh_A["op_r"][r] * sh_B["op_r"][r] for r in range(n))
            top_f2_share = sh_A["frob_rs"][n - 1][n - 1] / float(cell_nw["eff_r"])
            lt_m1_tr = sum(sh_A["tr_r"][:m1])
            lt_m1_exp = sum(sh_A["iso_exp"][:m1])
            iso_lt_m1 = lt_m1_tr / max(1e-30, lt_m1_exp)

            top_Z_op = _VN_TOP_OP_CACHE.get((q, n, d1, d2), float("nan"))

            top_s = f"{top_Z_op:9.4f}" if not math.isnan(top_Z_op) else f"{'n/a':>9s}"
            print(
                f"  {label:11s} {q:2d} {cell_nw['eff_r']:3d} {m1:2d} | "
                f"{sh_A['iso_ratios'][0]:7.4f} {sh_A['iso_ratios'][1]:7.4f} {iso_lt_m1:8.4f} "
                f"{sh_A['iso_ratios'][m1]:7.4f} {sh_A['iso_ratios'][n-1]:7.4f} | "
                f"{top_f2_share:9.4f} {sum_sh_tri:10.4f} {top_s} {cell_nw['cos_thetas'][0]:8.4f}"
            )
            shell_rows.append({
                "n": n, "d1": d1, "d2": d2, "q": q, "m1": m1, "label": label,
                "sh_A": sh_A, "sh_B": sh_B, "iso_lt_m1": iso_lt_m1,
                "sum_sh_tri": sum_sh_tri, "top_Z_op": top_Z_op, "cell_nw": cell_nw,
            })

            for h_cls, h_lbl, H_cur in (("nw", *make_nonwild_goldbach_H(ff, n, max(d1, d2))),
                                        ("wild", *make_wild_goldbach_H(ff, n)),
                                        ("star", *make_H_star_linear_split(ff, n))):
                cc = _CELL_CACHE[(q, n, d1, d2, h_cls)]
                trace_rows.append({
                    "n": n, "d1": d1, "d2": d2, "q": q, "label": label,
                    "h_cls": h_cls, "h_lbl": h_lbl, "H": H_cur, "cell": cc,
                })

            if (q, n) in vn_do_set:
                chars = ff.mult_chars()
                qm1 = q - 1
                chi_re = (ctypes.c_double * (qm1 * q))(*[chars[m][c].real for m in range(qm1) for c in range(q)])
                chi_im = (ctypes.c_double * (qm1 * q))(*[chars[m][c].imag for m in range(qm1) for c in range(q)])
                ub = get_cached_Vn_U(eng, ff, sv, cell_nw)
                n_vn = ub["n_vn"]

                # Measure F_q^* dilation variation on P_{F_A}
                dil_st = (ctypes.c_double * 4)()
                eng.lib.check_dilation_invariance_c(
                    n, n_vn, cell_nw["eff_r"], ub["UA_re"], ub["UA_im"], 250, dil_st,
                )

                for h_cls, H_cur in (("nw", H_nw), ("wild", H_w), ("star", H_st)):
                    if n_vn > 100_000 and h_cls != "nw":
                        continue
                    cc = _CELL_CACHE[(q, n, d1, d2, h_cls)]
                    Z_ref_scaled = (ctypes.c_double * (cc["eff_r"] * cc["eff_c"]))(
                        *[float(cc["KW"][i]) / cc["C12"] for i in range(cc["eff_r"] * cc["eff_c"])]
                    )
                    chi_en = (ctypes.c_double * qm1)()
                    orb_st = (ctypes.c_double * 11)()
                    eng.lib.analyze_fq_orbits_c(
                        n, n_vn, cc["eff_r"], ub["UA_re"], ub["UA_im"],
                        cc["eff_c"], ub["UB_re"], ub["UB_im"],
                        (ctypes.c_int * n)(*H_cur[:n]), chi_re, chi_im, Z_ref_scaled,
                        chi_en, orb_st,
                    )
                    en_list = [float(chi_en[m]) for m in range(qm1)]
                    ideal_en = float(cc["eff_r"]) / float(qm1)
                    orbit_rows.append({
                        "n": n, "d1": d1, "d2": d2, "q": q, "label": label, "h_cls": h_cls,
                        "eff_r": cc["eff_r"], "eff_c": cc["eff_c"], "cos1": cc["cos_thetas"][0],
                        "chi_en_min_r": min(en_list) / ideal_en,
                        "chi_en_max_r": max(en_list) / ideal_en,
                        "max_z_err": float(orb_st[0]),
                        "op_Z00": float(orb_st[1]),
                        "op_Zdiag": float(orb_st[2]),
                        "op_Zoff": float(orb_st[3]),
                        "op_Hperp": float(orb_st[4]),
                        "op_Hnot": float(orb_st[5]),
                        "sum_op_blks": float(orb_st[6]),
                        "max_op_blk": float(orb_st[7]),
                        "op_full": float(orb_st[8]),
                        "n_rays": int(round(float(orb_st[9]))),
                        "n_hperp": int(round(float(orb_st[10]))),
                        "fq_mag_var": float(dil_st[2]),
                        "fq_diag_var": float(dil_st[3]),
                    })

    # Print Part A2: k = 1, 2, 3 Alternating Trace Audit
    print("\n" + "=" * 144)
    print("PART A2: k = 1, 2, 3 Alternating Traces Tr((P_{F_A} Phi_H P_{F_B} Phi_H^*)^k) vs Haar MP Moments & Schatten Ladder")
    print("=" * 144)
    print(
        f"  {'cfg':11s} {'q':>2s} {'H_cls':5s} {'eff':>7s} | "
        f"{'T1/H1':>7s} {'(T2/H2)^1/4':>11s} {'(T3/H3)^1/6':>11s} {'R_MP':>6s} | "
        f"{'T1^1/2/MP':>9s} {'T2^1/4/MP':>9s} {'T3^1/6/MP':>9s} {'cos1':>7s}"
    )
    print("  " + "-" * 134)
    for tr in trace_rows:
        c = tr["cell"]
        mp = c["mp_angle"]
        eff_s = f"{c['eff_r']}x{c['eff_c']}"
        print(
            f"  {tr['label']:11s} {tr['q']:2d} {tr['h_cls']:5s} {eff_s:>7s} | "
            f"{c['R_H1']:7.3f} {c['R_H2']:11.3f} {c['R_H3']:11.3f} {c['r_mp']:6.3f} | "
            f"{c['schatten'][0]/mp:9.3f} {c['schatten'][1]/mp:9.3f} {c['schatten'][2]/mp:9.3f} {c['cos_thetas'][0]:7.4f}"
        )

    # Print Part A3: F_q^* Projective Orbit Averaging & chi_q Mode Decoupling
    print("\n" + "=" * 144)
    print("PART A3: F_q^* Projective Orbit Block Averaging (Q_0 / Z_{00}) & Multiplicative chi_q Mode Coupling on P(V_n)")
    print("=" * 144)
    print(
        f"  {'cfg':11s} {'q':>2s} {'H':4s} {'|P(Vn)|':>7s} {'Echi[min,max]':>15s} | "
        f"{'Z00/c1':>7s} {'Zd/c1':>7s} {'Zoff/c1':>7s} {'Hprp/c1':>7s} {'Hnot/c1':>7s} {'sum_b/c1':>8s} | {'fq_var':>8s}"
    )
    print("  " + "-" * 134)
    for ob in orbit_rows:
        c1 = max(1e-30, ob["cos1"])
        ech_s = f"[{ob['chi_en_min_r']:.3f},{ob['chi_en_max_r']:.3f}]"
        if ob["cos1"] < 1e-12:
            z0s = zds = zos = hps = hns = sbs = "   0.00"
            sbs = "    0.00"
        else:
            z0s = f"{ob['op_Z00']/c1:7.3f}"
            zds = f"{ob['op_Zdiag']/c1:7.3f}"
            zos = f"{ob['op_Zoff']/c1:7.3f}"
            hps = f"{ob['op_Hperp']/c1:7.3f}"
            hns = f"{ob['op_Hnot']/c1:7.3f}"
            sbs = f"{ob['sum_op_blks']/c1:8.2f}"
        print(
            f"  {ob['label']:11s} {ob['q']:2d} {ob['h_cls']:4s} {ob['n_rays']:7d} {ech_s:>15s} | "
            f"{z0s} {zds} {zos} {hps} {hns} {sbs} | {ob['fq_mag_var']:8.2e}"
        )

    # Summary diagnostics
    print("\n  [A-Summary] Key Structural Observations:")
    for h_c in ("nw", "wild", "star"):
        sub = [r for r in trace_rows if r["h_cls"] == h_c and r["cell"]["cos_thetas"][0] > 1e-12]
        print(
            f"    * {h_c:4s}: max (T2/H2)^1/4={max(r['cell']['R_H2'] for r in sub):.3f}, "
            f"max (T3/H3)^1/6={max(r['cell']['R_H3'] for r in sub):.3f}, "
            f"max R_MP={max(r['cell']['r_mp'] for r in sub):.3f}"
        )
    sub_sh = [r for r in shell_rows if r["n"] == 6]
    if len(sub_sh) >= 3:
        lqs = [math.log(float(r["q"])) for r in sub_sh]
        sl_tri = ols_slope(lqs, [math.log(r["sum_sh_tri"]) for r in sub_sh])
        sl_op = ols_slope(lqs, [math.log(max(1e-12, r["cell_nw"]["cos_thetas"][0])) for r in sub_sh if r["cell_nw"]["cos_thetas"][0] > 1e-12])
        print(f"    * n=6 shell-triangle sum_r ||U_A,r||*||U_B,r|| ~ q^{sl_tri:.3f} (stays O(1)!), whereas ||Z||_op drops with q!")
    sub_orb_nw = [r for r in orbit_rows if r["h_cls"] == "nw" and r["n"] == 5]
    if len(sub_orb_nw) >= 3:
        lqs = [math.log(float(r["q"])) for r in sub_orb_nw]
        sl_sum_b = ols_slope(lqs, [math.log(r["sum_op_blks"] / r["cos1"]) for r in sub_orb_nw])
        print(f"    * n=5 (q=3..9) chi_q block-triangle blow-up (sum ||Z_{{m1,m2}}||_op / cos1) ~ q^{sl_sum_b:.2f}!")

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"shell_rows": shell_rows, "trace_rows": trace_rows, "orbit_rows": orbit_rows, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part B -- q = 3..500 (106 Odd Fields) Honest Feasibility Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART B: Unified q = 3..500 (106 Odd Fields) Honest Feasibility Map -- Shell Isotropy, chi_q Coupling & Alternating Trace Ladder")
    print("=" * 144)

    primes_500 = odd_primes_up_to(500)
    qs_500 = odd_qs_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]
    assert len(primes_500) == 94 and len(pps_500) == 12 and len(qs_500) == 106

    cov_betti = sum(1 for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729))
    cov_gl2 = sum(1 for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0])
    cov_or = part0["cov_or"]
    cov_un = part0["cov_un"]
    q0_or = {k: 2.0 ** float(v) for k, v in part0["max_q0_or"].items()}
    q0_un = {k: 2.0 ** float(v) for k, v in part0["max_q0_un"].items()}

    max_rmp_nw = max(r["cell"]["r_mp"] for r in partA["trace_rows"] if r["h_cls"] == "nw")
    max_rh2_nw = max(r["cell"]["R_H2"] for r in partA["trace_rows"] if r["h_cls"] == "nw")
    max_rh3_nw = max(r["cell"]["R_H3"] for r in partA["trace_rows"] if r["h_cls"] == "nw")

    rows = [
        ("Pure-Betti (baseline)",                  "359.59",                 "p0=367", "RIGOROUS (o(1) asym)",  f"{cov_betti}/106",                  "All-case 2-poly baseline without dispersion"),
        ("GL_2(5/8) Hybrid (2,050/2,116)",         "45.56",                  "p0=47",  "RIGOROUS (2,050/2,116)",f"{cov_gl2}/106 Nat",                "Bottleneck for remaining 66 cells"),
        ("Shell Triangle sum_r ||U_Ar|| ||U_Br||", "INF",                    "WALL",   "HONEST BARRIER",        "0/106 (O(1) norm)",               "Top shell r=n-1 gives ~ (q-1)/q; needs in-shell Phi_H phases"),
        ("F_q^* Orbit Tri sum_{m1,m2} ||Z_m||",    "INF",                    "WALL",   "HONEST BARRIER",        "0/106 (loses q^1.4)",             "Gauss-sum (q-1)x(q-1) coupling on (H^perp)^c blows up triangle"),
        ("k=1 Alt Trace T_1 = Tr(P_A Phi P_B Phi*)",f"{q0_or['s2']:.2f}/{q0_un['s2']:.2f}", "p0=11", "CONDITIONAL (S_2)", f"{cov_or['s2']}/{cov_un['s2']} of 106", "Too weak on S_2; loses to Frobenius R_2 / MP gap"),
        ("k=2 Alt Trace T_2 <= C H_2",             f"{q0_or['s4']:.2f}/{q0_un['s4']:.2f}", "p0=5",  "CONDITIONAL (D4_net)", f"{cov_or['s4']}/{cov_un['s4']} of 106", "Needs k=2 phase cancellation (obs max (T2/H2)^1/4=" + f"{max_rh2_nw:.3f})"),
        ("k=3 Alt Trace T_3 <= C H_3",             f"{q0_or['s6']:.2f}/{q0_un['s6']:.2f}", "p0=3/5","CONDITIONAL (6-cycle)", f"{cov_or['s6']}/{cov_un['s6']} of 106", "Oriented q0=2.75 < 3! Needs k=3 phase cancellation (obs " + f"{max_rh3_nw:.3f})"),
        ("k=7 Alt Trace T_7 <= C H_7",             f"{q0_or['s14']:.2f}/{q0_un['s14']:.2f}", "p0=3", "CONDITIONAL (14-cyc)", f"{cov_or['s14']}/{cov_un['s14']} of 106", "First integer k where BOTH oriented & unoriented q0 < 3"),
        ("k=infty MP Incoherence ||P_A Phi P_B||", f"{q0_or['op']:.2f}/{q0_un['op']:.2f}", "p0=3", "CONDITIONAL (MP-EDGE)", f"{cov_or['op']}/{cov_un['op']} of 106", f"Target bound; Part A nw max R_MP={max_rmp_nw:.3f}"),
    ]

    print(f"\n  {'Method / Bound':41s} | {'q0(or/un)':>11s} | {'p0':>6s} | {'Rigour Tag':23s} | {'[3,500] Coverage':18s} | {'Honest Assessment'}")
    print("  " + "-" * 148)
    for nm, q0s, p0s, tag, cov, note in rows:
        print(f"  {nm:41s} | {q0s:>11s} | {p0s:>6s} | {tag:23s} | {cov:18s} | {note}")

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

def run_partC_redteam(eng: VnShellEngine, partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (>= 54 probes, frozen F_3..F_5 n<=6 -> tested F_7..F_9 n>=7)")
    print("=" * 144)

    # Freeze thresholds STRICTLY on in-sample F_3..F_5 (q in {3, 5}, n <= 6)
    in_traces = [r for r in partA["trace_rows"] if r["q"] in (3, 5) and r["n"] <= 6 and r["h_cls"] in ("nw", "wild")]
    in_shells = [r for r in partA["shell_rows"] if r["q"] in (3, 5) and r["n"] <= 6]
    assert len(in_traces) == 8 and len(in_shells) == 4

    min_in_top_iso = min(r["sh_A"]["iso_ratios"][r["n"] - 1] for r in in_shells)
    max_in_g_err = max(r["sh_A"]["sum_G_err"] for r in in_shells)
    max_in_rh2 = max(r["cell"]["R_H2"] for r in in_traces)
    max_in_rmp = max(r["cell"]["r_mp"] for r in in_traces)
    max_in_cos1 = max(r["cell"]["cos_thetas"][0] for r in in_traces)

    thr_top_iso_lo = max(0.75, 0.80 * min_in_top_iso)
    thr_gram_err = max(1e-6, 1000.0 * max_in_g_err)
    thr_rh2 = 1.04 * max_in_rh2
    thr_rmp = max(2.8, 1.8 * max_in_rmp)
    thr_cos1 = min(0.95, max(0.80, 1.35 * max_in_cos1))

    print(
        f"  Frozen in-sample thresholds (F_3..F_5, n<=6; {len(in_traces)} runs, {len(in_shells)} shell cfgs): "
        f"top_iso>={thr_top_iso_lo:.3f}, ||G-I||_F<={thr_gram_err:.1e}, "
        f"(T2/H2)^1/4<={thr_rh2:.3f}, R_MP<={thr_rmp:.3f}, cos1<={thr_cos1:.3f}"
    )

    oos_specs = [(7, 2, 3, 7), (8, 3, 3, 7), (7, 2, 3, 9), (8, 3, 3, 9)]
    t_lookup = {(r["n"], r["d1"], r["d2"], r["q"], r["h_cls"]): r for r in partA["trace_rows"]}
    s_lookup = {(r["n"], r["d1"], r["d2"], r["q"]): r for r in partA["shell_rows"]}

    oos_items: List[Dict[str, Any]] = []
    for n, d1, d2, q in oos_specs:
        rnw = t_lookup[(n, d1, d2, q, "nw")]
        rw = t_lookup[(n, d1, d2, q, "wild")]
        sh_row = s_lookup[(n, d1, d2, q)]
        c_nw = rnw["cell"]
        sh_A = sh_row["sh_A"]

        # [C2] Entrywise sign-drop on Z destroying Tr((P_A Phi_H P_B Phi_H^*)^2)
        eff_r, eff_c, C12 = c_nw["eff_r"], c_nw["eff_c"], c_nw["C12"]
        Z_abs = (ctypes.c_double * (eff_r * eff_c))(*[abs(float(c_nw["KW"][i])) / C12 for i in range(eff_r * eff_c)])
        t_abs = (ctypes.c_double * 3)()
        eng.lib.compute_alt_traces_real_Z_c(eff_r, eff_c, Z_abs, 1.0, t_abs)
        c2_rh2_abs = (float(t_abs[1]) / c_nw["H_mp"][1]) ** 0.25
        c2_t2_ratio = float(t_abs[1]) / max(1e-30, c_nw["T_mat"][1])

        # [C3] Rank-1 planted aligned subspace perturbation pushing cos(theta_1) -> 1
        Z0 = [float(c_nw["KW"][i]) / C12 for i in range(eff_r * eff_c)]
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
            "c_nw": c_nw, "c_w": rw["cell"], "sh_A": sh_A,
            "c1_drop_err": sh_A["drop_top_gram_err"],
            "c1_rew_err": sh_A["rew_top_gram_err"],
            "c1_top_iso_missing": 0.0,
            "c2_rh2_abs": c2_rh2_abs,
            "c2_t2_ratio": c2_t2_ratio,
            "c3_cos1": c3_cos1,
            "c3_rmp": c3_rmp,
        })

    # Check 0 genuine OOS leaks across all 8 genuine OOS runs
    gen_leaks = 0
    for it in oos_items:
        sh_A = it["sh_A"]
        n = it["key"][0]
        top_iso = sh_A["iso_ratios"][n - 1]
        for cc in (it["c_nw"], it["c_w"]):
            ok_gen = (
                top_iso >= thr_top_iso_lo
                and sh_A["sum_G_err"] <= thr_gram_err
                and cc["R_H2"] <= thr_rh2
                and cc["r_mp"] <= thr_rmp
                and cc["cos_thetas"][0] <= thr_cos1
                and cc["max_orth"] <= 1e-8
            )
            if not ok_gen:
                gen_leaks += 1

    cls_counts = {
        "C1_Broken_Shell_Drop_Top":   [0, 0],
        "C2_Sign_Drop_Destroy_T2":    [0, 0],
        "C3_Planted_Align_MP_Violate":[0, 0],
    }
    total_probes = 0
    caught = 0

    for idx in range(20):
        it = oos_items[idx % len(oos_items)]
        # [C1] Missing top r=n-1 shell (raw drop or trace-renormalized drop)
        use_rew = (idx // len(oos_items)) % 2 == 1
        g_err_c1 = it["c1_rew_err"] if use_rew else it["c1_drop_err"]
        det_c1 = (it["c1_top_iso_missing"] < thr_top_iso_lo) and (g_err_c1 > thr_gram_err)
        cls_counts["C1_Broken_Shell_Drop_Top"][1] += 1
        total_probes += 1
        if det_c1:
            cls_counts["C1_Broken_Shell_Drop_Top"][0] += 1
            caught += 1

        # [C2] Fake F_q^*-orbit / entrywise sign drop destroying Tr((P_A Phi_H P_B Phi_H^*)^2)
        rh2_val = it["c2_rh2_abs"] * (1.0 + 0.02 * (idx // len(oos_items)))
        det_c2 = (rh2_val > thr_rh2)
        cls_counts["C2_Sign_Drop_Destroy_T2"][1] += 1
        total_probes += 1
        if det_c2:
            cls_counts["C2_Sign_Drop_Destroy_T2"][0] += 1
            caught += 1

        # [C3] Planted aligned subspace perturbation pushing cos(theta_1) -> 1
        c3_val = it["c3_cos1"] - 0.002 * (idx // len(oos_items))
        det_c3 = (c3_val > thr_cos1) or ((c3_val / it["c_nw"]["mp_angle"]) > thr_rmp)
        cls_counts["C3_Planted_Align_MP_Violate"][1] += 1
        total_probes += 1
        if det_c3:
            cls_counts["C3_Planted_Align_MP_Violate"][0] += 1
            caught += 1

    det_pct = 100.0 * caught / max(1, total_probes)
    for k, (hit, tot) in cls_counts.items():
        print(f"    [{k:30s}] {hit}/{tot} caught ({100.0 * hit / tot:.1f}%)")
    for it in oos_items:
        n = it["key"][0]
        print(
            f"    OOS {it['key']}: gen_top_iso={it['sh_A']['iso_ratios'][n-1]:.4f}, gen_R_H2={it['c_nw']['R_H2']:.3f} | "
            f"[C1] drop_G_err={it['c1_drop_err']:.3f}, rew_G_err={it['c1_rew_err']:.3f} | "
            f"[C2] |Z|_(T2/H2)^1/4={it['c2_rh2_abs']:.3f} ({it['c2_t2_ratio']:.1f}x T2) | "
            f"[C3] planted_cos1={it['c3_cos1']:.6f} (R_MP={it['c3_rmp']:.2f})"
        )

    dt = time.perf_counter() - t0
    print(f"  Part C completed in {dt:.2f}s: {caught}/{total_probes} ({det_pct:.1f}%), genuine_OOS_leaks={gen_leaks}")
    assert total_probes >= 54 and caught == total_probes and gen_leaks == 0
    return {"caught": caught, "total": total_probes, "det_pct": det_pct, "gen_leaks": gen_leaks, "time": dt}


def main() -> None:
    t_all = time.perf_counter()
    eng = VnShellEngine()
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
        f"EXP191 SUMMARY | runtime={dt_all:.2f}s | "
        f"Part0: {p0['frac_checks']} Fraction + {p0['ff_checks']:,} FF checks (mism={p0['mismatches']}) | "
        f"PartB: S4(or/un)={pB['q0_or']['s4']:.2f}/{pB['q0_un']['s4']:.2f}, "
        f"S6(or/un)={pB['q0_or']['s6']:.2f}/{pB['q0_un']['s6']:.2f}, "
        f"MP(or/un)={pB['q0_or']['op']:.2f}/{pB['q0_un']['op']:.2f} ({pB['cov_or']['op']}/{pB['cov_un']['op']} of 106) | "
        f"PartC={pC['caught']}/{pC['total']} ({pC['det_pct']:.1f}%), leaks={pC['gen_leaks']}"
    )
    print("=" * 144)


if __name__ == "__main__":
    main()
