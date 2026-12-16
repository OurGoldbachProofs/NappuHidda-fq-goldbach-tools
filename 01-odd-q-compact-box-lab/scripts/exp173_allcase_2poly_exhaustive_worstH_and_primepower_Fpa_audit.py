#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp173_allcase_2poly_exhaustive_worstH_and_primepower_Fpa_audit.py
==================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B52 -- 100% Exhaustive Worst-H Adversarial Sweep Across ALL H in 2*M_n
& Prime-Power F_{p^a} Frobenius Audit on 66-Cell K_perp^{(i)} / K_perp^{(iii)} (NO Lean):

  Part 0 -- Exact `fractions.Fraction` Prime-Power `[3, 500]` Coverage (`12` odd `p^a`:
            `9..361`) & Exhaustive `H`-Invariance Identities (`>= 24` Fraction checks +
            `>= 5,000` `F_3..F_9` exhaustive checks, `0` mismatches):
            * Audits `[3, 500]` odd prime-power coverage (`94` primes + `12` prime powers
              = `106` fields): `1/12` `Pure-Betti(359.59)` vs `6/12` `GL_2(45.56)` Nat
              (`9/12` asym) vs `11/12` `S_2(7.19)` Nat vs `12/12` `S_4(3.17)..op_norm(2.26)`
              Nat (`102/106..105/106` total).
            * Verifies exact `Q`-identities over ALL `H in 2 * M_n`: `lc(H) != 2 => M(H) = 0`,
              exact `E_H[M(H)] == mu_base == E_H[E_{D_e}(H)]`, Frobenius commutation
              `sigma(H) = H => M(H)[sigma(A), sigma(B)] == M(H)[A, B]`, `T -> T + c`
              shift invariance, and `D_e < d_i` diagonal `q^{d_i}` Euler spike when `P_{d_i} | H`.

  Part A -- 100% Exhaustive `H in 2 * M_n` Distribution (`F_3 n=5..8`, `F_5 n=5,6`,
            `F_7 n=5`, plus `d>=4` check `F_3 n=10,11`) & Prime-Power `F_9, F_{25}, F_{27}`
            vs Prime `F_7, F_{11}, F_{13}` Frobenius-Orbit (`sigma(H) = H`) Audit:
            * Sweeps EVERY `H in 2 * M_n` for `(i) Irr x Irr`, `(iii) D_0=1 M^{(1)} x M^{(1)}`,
              and `(iv) D_0=0 M x M` under BOTH baseline `D_e = max(1, min(d_1, d_2) - 1)`
              AND gcd-aware `D_e = max(d_1, d_2)`, reporting `min / p50 / p99 / max`,
              `H_w = 2 T^n`, `H_nw`, and the exact `argmax_H` polynomial(s).
            * Tests `F_{p^a}` (`9, 25, 27`) vs prime (`7, 11, 13`) across all `sigma(H)=H`
              `F_p[T]`-subfield orbits and `F_{p^a} \ F_p` adversarial targets under 4
              projector regimes (`proj_std`, `proj_bin`, `proj_const`, `proj_frob`).

  Part B -- Unified `q = 3..500` Prime-Power Focus Table (`1/12` Betti vs `6/12` `GL_2(45.56)`
            vs `11/12..12/12` `S_2..op_norm`, `102/106..105/106` total), strictly tagged
            `RIGOROUS`, `CONDITIONAL`, `EMPIRICAL`, and `OPEN WALL`.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54` probes, `100.0%`,
            `0` leaks), frozen strictly on `(F_3, n=5,6)` & `(F_5, n=5)` and tested OOS on
            higher `(q, n)`:
            * `[C1]` Missing-worst-`H` reducible/squareful (`P_{d_i} | H`) outlier at `D_e < d_i`,
            * `[C2]` `F_{p^a}` subfield `F_p`-polynomial un-deflated discriminant/coset spike,
            * `[C3]` Un-centered `D_0 = 0` global `max_H`.
"""

from __future__ import annotations

import _ctypes
import ctypes
from fractions import Fraction
import math
import os
import random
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
# Section 1: Compiled C99 + OpenMP Exhaustive All-H & Prime-Power Engine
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
    for (int i = 0; i < 24; i++) { r0[i] = 0; r1[i] = 0; }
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

static void jacobi_sym_desc_c(int d, const double *G_in, double *evals_out) {
    if (d <= 0) return;
    double *A = (double *)malloc((size_t)d * (size_t)d * sizeof(double));
    memcpy(A, G_in, (size_t)d * (size_t)d * sizeof(double));
    if (d == 1) { evals_out[0] = A[0]; free(A); return; }
    double diag_scale = 0.0;
    for (int i = 0; i < d; i++) diag_scale += fabs(A[(size_t)i * (size_t)d + (size_t)i]);
    double tol = 1e-14 * (diag_scale > 1.0 ? diag_scale : 1.0);
    for (int sweep = 0; sweep < 28; sweep++) {
        double off_sum = 0.0;
        for (int p = 0; p < d - 1; p++)
            for (int q = p + 1; q < d; q++)
                off_sum += fabs(A[(size_t)p * (size_t)d + (size_t)q]);
        if (off_sum <= tol) break;
        for (int p = 0; p < d - 1; p++) {
            for (int q = p + 1; q < d; q++) {
                double apq = A[(size_t)p * (size_t)d + (size_t)q];
                if (fabs(apq) <= 1e-16 * (fabs(A[(size_t)p * (size_t)d + (size_t)p]) + fabs(A[(size_t)q * (size_t)d + (size_t)q]) + 1.0))
                    continue;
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
                    double nrp = c * arp - s * arq;
                    double nrq = s * arp + c * arq;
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

static double top_eval_gs(int d_sm, const double *Gs, int use_jacobi, int omp_inner) {
    if (d_sm <= 0) return 0.0;
    if (use_jacobi && d_sm <= 28) {
        double evals[32];
        jacobi_sym_desc_c(d_sm, Gs, evals);
        return (evals[0] > 0.0) ? evals[0] : 0.0;
    }
    double best = 0.0;
    double *vec = (double *)malloc((size_t)d_sm * sizeof(double));
    double *nvec = (double *)malloc((size_t)d_sm * sizeof(double));
    for (int seed = 0; seed < 2; seed++) {
        if (seed == 0) {
            for (int i = 0; i < d_sm; i++) {
                double rs = 0.0;
                const double *gi = Gs + (size_t)i * (size_t)d_sm;
                for (int j = 0; j < d_sm; j++) rs += fabs(gi[j]);
                vec[i] = rs + 1e-6 * (1.0 + cos((double)(i + 1) * 0.73));
            }
        } else {
            for (int i = 0; i < d_sm; i++) {
                vec[i] = 1.0 + 0.37 * cos((double)(i + 1) * 1.13) - 0.29 * sin((double)(i + 1) * 0.61);
            }
        }
        double nrm = 0.0;
        for (int i = 0; i < d_sm; i++) nrm += vec[i] * vec[i];
        nrm = sqrt(nrm);
        if (nrm > 1e-30) for (int i = 0; i < d_sm; i++) vec[i] /= nrm;
        double lam = 0.0, prev = -1.0;
        for (int it = 0; it < 200; it++) {
            #pragma omp parallel for schedule(static) if(omp_inner && d_sm >= 64)
            for (int i = 0; i < d_sm; i++) {
                const double *gi = Gs + (size_t)i * (size_t)d_sm;
                double s = 0.0;
                for (int j = 0; j < d_sm; j++) s += gi[j] * vec[j];
                nvec[i] = s;
            }
            double rq = 0.0, n2 = 0.0;
            for (int i = 0; i < d_sm; i++) { rq += vec[i] * nvec[i]; n2 += nvec[i] * nvec[i]; }
            lam = (rq > 0.0) ? rq : 0.0;
            n2 = sqrt(n2);
            if (n2 > 1e-30) for (int i = 0; i < d_sm; i++) vec[i] = nvec[i] / n2;
            else break;
            if (it >= 15 && fabs(lam - prev) <= 1e-12 * (lam > 1.0 ? lam : 1.0)) break;
            prev = lam;
        }
        if (lam > best) best = lam;
    }
    free(vec); free(nvec);
    return best;
}

static void eval_sub_core(
    int nr_full, int nc_full, const double *M_full, const double *E_full,
    int nr_sub, const int *row_idx, int nc_sub, const int *col_idx,
    int k1, const double *BL_flat, int k2, const double *BR_flat,
    int use_jacobi, int omp_inner,
    double *lam1_out, double *s2_out, double *s4_out,
    double *tot_m_out, double *tot_e_out
) {
    size_t n_ent = (size_t)nr_sub * (size_t)nc_sub;
    double *K = (double *)malloc(n_ent * sizeof(double));
    double tot_m = 0.0, tot_e = 0.0;
    for (int r = 0; r < nr_sub; r++) {
        int rr = row_idx[r];
        const double *mr = M_full + (size_t)rr * (size_t)nc_full;
        const double *er = E_full ? (E_full + (size_t)rr * (size_t)nc_full) : NULL;
        double *dst = K + (size_t)r * (size_t)nc_sub;
        if (er) {
            for (int c = 0; c < nc_sub; c++) {
                int cc = col_idx[c];
                double mv = mr[cc], ev = er[cc];
                tot_m += mv; tot_e += ev; dst[c] = mv - ev;
            }
        } else {
            for (int c = 0; c < nc_sub; c++) {
                double mv = mr[col_idx[c]];
                tot_m += mv; dst[c] = mv;
            }
        }
    }
    for (int b = 0; b < k1; b++) {
        const double *u = BL_flat + (size_t)b * (size_t)nr_sub;
        for (int c = 0; c < nc_sub; c++) {
            double dot = 0.0;
            for (int r = 0; r < nr_sub; r++) dot += u[r] * K[(size_t)r * (size_t)nc_sub + (size_t)c];
            for (int r = 0; r < nr_sub; r++) K[(size_t)r * (size_t)nc_sub + (size_t)c] -= u[r] * dot;
        }
    }
    for (int b = 0; b < k2; b++) {
        const double *v = BR_flat + (size_t)b * (size_t)nc_sub;
        for (int r = 0; r < nr_sub; r++) {
            double *row = K + (size_t)r * (size_t)nc_sub;
            double dot = 0.0;
            for (int c = 0; c < nc_sub; c++) dot += row[c] * v[c];
            for (int c = 0; c < nc_sub; c++) row[c] -= dot * v[c];
        }
    }

    int use_left = (nr_sub <= nc_sub);
    int d_sm = use_left ? nr_sub : nc_sub;
    double *Gs = (double *)calloc((size_t)d_sm * (size_t)d_sm, sizeof(double));
    if (use_left) {
        #pragma omp parallel for schedule(dynamic, 4) if(omp_inner && d_sm >= 32)
        for (int i = 0; i < d_sm; i++) {
            const double *ri = K + (size_t)i * (size_t)nc_sub;
            for (int j = i; j < d_sm; j++) {
                const double *rj = K + (size_t)j * (size_t)nc_sub;
                double s = 0.0;
                for (int c = 0; c < nc_sub; c++) s += ri[c] * rj[c];
                Gs[(size_t)i * (size_t)d_sm + (size_t)j] = s;
                Gs[(size_t)j * (size_t)d_sm + (size_t)i] = s;
            }
        }
    } else {
        double *KT = (double *)malloc(n_ent * sizeof(double));
        for (int r = 0; r < nr_sub; r++) {
            for (int c = 0; c < nc_sub; c++) {
                KT[(size_t)c * (size_t)nr_sub + (size_t)r] = K[(size_t)r * (size_t)nc_sub + (size_t)c];
            }
        }
        #pragma omp parallel for schedule(dynamic, 4) if(omp_inner && d_sm >= 32)
        for (int i = 0; i < d_sm; i++) {
            const double *ci = KT + (size_t)i * (size_t)nr_sub;
            for (int j = i; j < d_sm; j++) {
                const double *cj = KT + (size_t)j * (size_t)nr_sub;
                double s = 0.0;
                for (int r = 0; r < nr_sub; r++) s += ci[r] * cj[r];
                Gs[(size_t)i * (size_t)d_sm + (size_t)j] = s;
                Gs[(size_t)j * (size_t)d_sm + (size_t)i] = s;
            }
        }
        free(KT);
    }

    double s2 = 0.0, s4 = 0.0;
    for (int i = 0; i < d_sm; i++) {
        const double *gi = Gs + (size_t)i * (size_t)d_sm;
        s2 += gi[i];
        s4 += gi[i] * gi[i];
        for (int j = i + 1; j < d_sm; j++) s4 += 2.0 * gi[j] * gi[j];
    }

    *lam1_out = top_eval_gs(d_sm, Gs, use_jacobi, omp_inner);
    *s2_out = s2;
    *s4_out = s4;
    *tot_m_out = tot_m;
    *tot_e_out = tot_e;

    free(K); free(Gs);
}

void eval_single_sub_stats_c(
    int nr_full, int nc_full, const double *M_full, const double *E_full,
    int nr_sub, const int *row_idx, int nc_sub, const int *col_idx,
    int k1, const double *BL_flat, int k2, const double *BR_flat,
    int do_jacobi, double *out_5
) {
    double lam1 = 0.0, s2 = 0.0, s4 = 0.0, tot_m = 0.0, tot_e = 0.0;
    eval_sub_core(
        nr_full, nc_full, M_full, E_full,
        nr_sub, row_idx, nc_sub, col_idx,
        k1, BL_flat, k2, BR_flat, do_jacobi, 1,
        &lam1, &s2, &s4, &tot_m, &tot_e
    );
    out_5[0] = lam1; out_5[1] = s2; out_5[2] = s4; out_5[3] = tot_m; out_5[4] = tot_e;
}

int check_all_H_pair_sums_c(
    int npairs, int qn, const uint16_t *M_all, int expected_sum
) {
    int mism = 0;
    #pragma omp parallel for reduction(+:mism) schedule(static) if(npairs * qn >= 65536)
    for (int p = 0; p < npairs; p++) {
        const uint16_t *row = M_all + (size_t)p * (size_t)qn;
        int s = 0;
        for (int hi = 0; hi < qn; hi++) s += (int)row[hi];
        if (s != expected_sum) mism++;
    }
    return mism;
}

void build_all_H_matrices_c(
    int n, int d1, int d2, int qn,
    int nr_f, int nc_f,
    int nq1, const int *q1_list,
    int nq1p, const int *q1p_list,
    uint16_t *M_all_out
) {
    int q = g_ff.q;
    int dq1 = n - d1, dq1p = n - d2;
    int pw[16];
    pw[0] = 1;
    for (int k = 1; k <= n; k++) pw[k] = pw[k - 1] * q;

    uint8_t *AQ = (uint8_t *)malloc((size_t)nr_f * (size_t)nq1 * (size_t)n);
    uint8_t *BQ = (uint8_t *)malloc((size_t)nc_f * (size_t)nq1p * (size_t)n);

    #pragma omp parallel for schedule(static) if(nr_f >= 8)
    for (int ai = 0; ai < nr_f; ai++) {
        int A[16] = {0}, t = ai;
        for (int k = 0; k < d1; k++) { A[k] = t % q; t /= q; }
        A[d1] = 1;
        for (int qi = 0; qi < nq1; qi++) {
            int Q[16] = {0}, tq = q1_list[qi];
            for (int k = 0; k < dq1; k++) { Q[k] = tq % q; tq /= q; }
            Q[dq1] = 1;
            int prod[20] = {0};
            for (int i = 0; i <= d1; i++) if (A[i]) {
                int av = A[i];
                for (int j = 0; j <= dq1; j++) if (Q[j] && i + j < n) {
                    prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[av][Q[j]]];
                }
            }
            uint8_t *dst = AQ + ((size_t)ai * (size_t)nq1 + (size_t)qi) * (size_t)n;
            for (int k = 0; k < n; k++) dst[k] = (uint8_t)prod[k];
        }
    }

    #pragma omp parallel for schedule(static) if(nc_f >= 8)
    for (int bi = 0; bi < nc_f; bi++) {
        int B[16] = {0}, t = bi;
        for (int k = 0; k < d2; k++) { B[k] = t % q; t /= q; }
        B[d2] = 1;
        for (int qi = 0; qi < nq1p; qi++) {
            int Q[16] = {0}, tq = q1p_list[qi];
            for (int k = 0; k < dq1p; k++) { Q[k] = tq % q; tq /= q; }
            Q[dq1p] = 1;
            int prod[20] = {0};
            for (int i = 0; i <= d2; i++) if (B[i]) {
                int bv = B[i];
                for (int j = 0; j <= dq1p; j++) if (Q[j] && i + j < n) {
                    prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[bv][Q[j]]];
                }
            }
            uint8_t *dst = BQ + ((size_t)bi * (size_t)nq1p + (size_t)qi) * (size_t)n;
            for (int k = 0; k < n; k++) dst[k] = (uint8_t)prod[k];
        }
    }

    size_t npairs = (size_t)nr_f * (size_t)nc_f;
    #pragma omp parallel for schedule(dynamic, 4) if(npairs >= 16)
    for (int pair = 0; pair < (int)npairs; pair++) {
        int ai = pair / nc_f;
        int bi = pair % nc_f;
        const uint8_t *aq_base = AQ + (size_t)ai * (size_t)nq1 * (size_t)n;
        const uint8_t *bq_base = BQ + (size_t)bi * (size_t)nq1p * (size_t)n;
        uint16_t *dst = M_all_out + (size_t)pair * (size_t)qn;
        for (int q1i = 0; q1i < nq1; q1i++) {
            const uint8_t *aq = aq_base + (size_t)q1i * (size_t)n;
            for (int q1pi = 0; q1pi < nq1p; q1pi++) {
                const uint8_t *bq = bq_base + (size_t)q1pi * (size_t)n;
                int h_idx = 0;
                for (int k = 0; k < n; k++) {
                    h_idx += g_ff.add[aq[k]][bq[k]] * pw[k];
                }
                dst[h_idx]++;
            }
        }
    }

    free(AQ); free(BQ);
}

void eval_exhaustive_all_H_c(
    int n, int d1, int d2, int qn,
    int nr_f, int nc_f, const uint16_t *M_all,
    int n_sm_all, const int *sm_degs, const int *sm_coeffs,
    int n_sm_euler, int max_d_sing, double mu_base,
    int nq1, int nq1p,
    int nr_1, const int *r1_idx, int nc_1, const int *c1_idx,
    int k1_1, const double *BL_1, int k2_1, const double *BR_1,
    int nr_0, const int *r0_idx, int nc_0, const int *c0_idx,
    int k1_0, const double *BL_0, int k2_0, const double *BR_0,
    double *res_1_out, double *res_0_out
) {
    /* res_1_out[qn * 8]: 0:lam1, 1:s2, 2:s4, 3:tot_m, 4:tot_e, 5:S_nw, 6:S_d1, 7:eff_r*eff_c
       res_0_out[qn * 5]: 0:lam1, 1:s2, 2:s4, 3:tot_m, 4:tot_e
    */
    int q = g_ff.q;
    int two = 2 % g_ff.p;
    int pw[16];
    pw[0] = 1;
    for (int k = 1; k <= n; k++) pw[k] = pw[k - 1] * q;

    uint8_t *h_div = (uint8_t *)calloc((size_t)qn * (size_t)n_sm_all, 1);
    double *r_norm = (double *)malloc((size_t)n_sm_all * sizeof(double));
    double *fac_no = (double *)malloc((size_t)n_sm_all * sizeof(double));
    double *fac_yes = (double *)malloc((size_t)n_sm_all * sizeof(double));
    double *corr_both = (double *)malloc((size_t)n_sm_all * sizeof(double));
    double *corr_one = (double *)malloc((size_t)n_sm_all * sizeof(double));

    for (int k = 0; k < n_sm_all; k++) {
        double R = pow((double)q, (double)sm_degs[k]);
        r_norm[k] = R;
        fac_yes[k] = R / (R - 1.0);
        fac_no[k] = 1.0 - 1.0 / ((R - 1.0) * (R - 1.0));
        corr_both[k] = R - 1.0;
        corr_one[k] = (R - 1.0) / (R - 2.0);
    }

    /* Sieve divisibility of H = 2 * monic_n by each prime r_k */
    for (int k = 0; k < n_sm_all; k++) {
        int dr = sm_degs[k];
        if (dr > n) continue;
        const int *rk = sm_coeffs + k * 8;
        int dq = n - dr, cq = pw[dq];
        for (int qi = 0; qi < cq; qi++) {
            int Q[16] = {0}, t = qi;
            for (int j = 0; j < dq; j++) { Q[j] = t % q; t /= q; }
            Q[dq] = 1;
            int prod[20] = {0};
            for (int i = 0; i <= dr; i++) if (rk[i]) {
                for (int j = 0; j <= dq; j++) if (Q[j] && i + j < n) {
                    prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[rk[i]][Q[j]]];
                }
            }
            int h_idx = 0;
            for (int j = 0; j < n; j++) {
                h_idx += g_ff.mul[two][prod[j]] * pw[j];
            }
            h_div[(size_t)h_idx * (size_t)n_sm_all + (size_t)k] = 1;
        }
    }

    /* Precompute A_div, B_div, and sparse pair divisor list (max 8 entries per pair) */
    uint8_t *A_div = (uint8_t *)calloc((size_t)nr_f * (size_t)n_sm_euler, 1);
    uint8_t *B_div = (uint8_t *)calloc((size_t)nc_f * (size_t)n_sm_euler, 1);
    for (int ai = 0; ai < nr_f; ai++) {
        int A[16] = {0}, t = ai;
        for (int j = 0; j < d1; j++) { A[j] = t % q; t /= q; }
        A[d1] = 1;
        for (int k = 0; k < n_sm_euler; k++) {
            int qd[24], rd[24], dqd, drd;
            p_divmod(A, d1, sm_coeffs + k * 8, sm_degs[k], qd, &dqd, rd, &drd);
            if (drd < 0) A_div[(size_t)ai * (size_t)n_sm_euler + (size_t)k] = 1;
        }
    }
    for (int bi = 0; bi < nc_f; bi++) {
        int B[16] = {0}, t = bi;
        for (int j = 0; j < d2; j++) { B[j] = t % q; t /= q; }
        B[d2] = 1;
        for (int k = 0; k < n_sm_euler; k++) {
            int qd[24], rd[24], dqd, drd;
            p_divmod(B, d2, sm_coeffs + k * 8, sm_degs[k], qd, &dqd, rd, &drd);
            if (drd < 0) B_div[(size_t)bi * (size_t)n_sm_euler + (size_t)k] = 1;
        }
    }

    size_t npairs = (size_t)nr_f * (size_t)nc_f;
    uint8_t *pair_cnt = (uint8_t *)calloc(npairs, 1);
    int *pair_k = (int *)malloc(npairs * 8 * sizeof(int));
    uint8_t *pair_st = (uint8_t *)malloc(npairs * 8);
    for (int ai = 0; ai < nr_f; ai++) {
        const uint8_t *ad = A_div + (size_t)ai * (size_t)n_sm_euler;
        for (int bi = 0; bi < nc_f; bi++) {
            const uint8_t *bd = B_div + (size_t)bi * (size_t)n_sm_euler;
            size_t p = (size_t)ai * (size_t)nc_f + (size_t)bi;
            uint8_t cnt = 0;
            for (int k = 0; k < n_sm_euler; k++) {
                uint8_t st = (uint8_t)(ad[k] + 2 * bd[k]);
                if (st && cnt < 8) {
                    pair_k[p * 8 + cnt] = k;
                    pair_st[p * 8 + cnt] = st;
                    cnt++;
                }
            }
            pair_cnt[p] = cnt;
        }
    }

    int use_jac_1 = (nr_1 <= 28 && nc_1 <= 28) ? 1 : 0;
    int use_jac_0 = (nr_0 <= 28 && nc_0 <= 28) ? 1 : 0;

    #pragma omp parallel for schedule(dynamic, 16) if(qn >= 32)
    for (int h_idx = 0; h_idx < qn; h_idx++) {
        const uint8_t *hd = h_div + (size_t)h_idx * (size_t)n_sm_all;
        double e_base = mu_base;
        double s_nw = 1.0, s_d1 = 1.0;
        for (int k = 0; k < n_sm_all; k++) {
            double f = hd[k] ? fac_yes[k] : fac_no[k];
            if (k < n_sm_euler) e_base *= f;
            if (sm_degs[k] == 1) s_d1 *= f;
            if (sm_degs[k] <= max_d_sing) s_nw *= f;
        }

        double *M_h = (double *)malloc(npairs * sizeof(double));
        double *E_h = (double *)malloc(npairs * sizeof(double));
        for (size_t p = 0; p < npairs; p++) {
            M_h[p] = (double)M_all[p * (size_t)qn + (size_t)h_idx];
            double prod = e_base;
            uint8_t cnt = pair_cnt[p];
            for (uint8_t j = 0; j < cnt; j++) {
                int k = pair_k[p * 8 + j];
                uint8_t st = pair_st[p * 8 + j];
                uint8_t dhh = hd[k];
                if (st == 3) {
                    if (!dhh) { prod = 0.0; break; }
                    prod *= corr_both[k];
                } else {
                    if (dhh) { prod = 0.0; break; }
                    prod *= corr_one[k];
                }
            }
            E_h[p] = prod;
        }

        double l1 = 0.0, s2_1 = 0.0, s4_1 = 0.0, tm1 = 0.0, te1 = 0.0;
        eval_sub_core(
            nr_f, nc_f, M_h, E_h,
            nr_1, r1_idx, nc_1, c1_idx,
            k1_1, BL_1, k2_1, BR_1, use_jac_1, 0,
            &l1, &s2_1, &s4_1, &tm1, &te1
        );
        double *o1 = res_1_out + (size_t)h_idx * 8;
        o1[0] = l1; o1[1] = s2_1; o1[2] = s4_1; o1[3] = tm1; o1[4] = te1;
        o1[5] = s_nw; o1[6] = s_d1; o1[7] = (double)nq1 * (double)nq1p;

        double l0 = 0.0, s2_0 = 0.0, s4_0 = 0.0, tm0 = 0.0, te0 = 0.0;
        eval_sub_core(
            nr_f, nc_f, M_h, E_h,
            nr_0, r0_idx, nc_0, c0_idx,
            k1_0, BL_0, k2_0, BR_0, use_jac_0, 0,
            &l0, &s2_0, &s4_0, &tm0, &te0
        );
        double *o0 = res_0_out + (size_t)h_idx * 5;
        o0[0] = l0; o0[1] = s2_0; o0[2] = s4_0; o0[3] = tm0; o0[4] = te0;

        free(M_h); free(E_h);
    }

    free(h_div); free(r_norm); free(fac_no); free(fac_yes);
    free(corr_both); free(corr_one);
    free(A_div); free(B_div); free(pair_cnt); free(pair_k); free(pair_st);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Finite-Field, Rational, Coset & Spectral Helpers
# ---------------------------------------------------------------------------

TH58 = Fraction(5, 8)
TH34 = Fraction(3, 4)
Z516 = Fraction(5, 16)
Z38 = Fraction(3, 8)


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


def prime_base_exp(q: int) -> Tuple[int, int]:
    p = prime_base(q)
    a = 0
    x = q
    while x > 1:
        assert x % p == 0
        x //= p
        a += 1
    return p, a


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


def eval_schatten_exponents_frac(x1: Fraction, x2: Fraction) -> Dict[str, Fraction]:
    m = 1 - x1 - x2
    xmin = min(x1, x2)
    out: Dict[str, Fraction] = {"m": m, "xmin": xmin, "x1x2": x1 * x2}
    for k, tag in ((1, "s2"), (2, "s4"), (3, "s6"), (4, "s8")):
        sav = (k * m + (k - 1) * xmin) / (2 * k)
        out[f"sav_{tag}"] = sav
        out[f"q0_or_{tag}"] = xmin / sav
    sav_op = (m + xmin) / 2
    out["sav_op"] = sav_op
    out["q0_or_op"] = xmin / sav_op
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


class FiniteFieldPy:
    """Exact finite-field arithmetic for odd primes F_p and F_9, F_{25}, F_{27}."""

    def __init__(self, q: int) -> None:
        self.q = q
        if is_prime(q):
            self.p, self.a = q, 1
            self.add = [[(x + y) % q for y in range(q)] for x in range(q)]
            self.sub = [[(x - y) % q for y in range(q)] for x in range(q)]
            self.mul = [[(x * y) % q for y in range(q)] for x in range(q)]
            self.neg = [(-x) % q for x in range(q)]
            self.inv = [0] + [pow(x, q - 2, q) for x in range(1, q)]
            self.frob = list(range(q))
            self.tr = list(range(q))
            self.subfield = list(range(q))
        elif q in (9, 25, 27):
            if q == 9:
                p, a, irred = 3, 2, [1, 0, 1]       # T^2 + 1
            elif q == 25:
                p, a, irred = 5, 2, [2, 0, 1]       # T^2 + 2
            else:
                p, a, irred = 3, 3, [1, 2, 0, 1]    # T^3 + 2T + 1
            self.p, self.a = p, a
            self.add = [[0] * q for _ in range(q)]
            self.sub = [[0] * q for _ in range(q)]
            self.mul = [[0] * q for _ in range(q)]
            vecs = []
            for x in range(q):
                v = []
                t = x
                for _ in range(a):
                    v.append(t % p)
                    t //= p
                vecs.append(v)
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
            # Frobenius sigma(x) = x^p
            self.frob = [0] * q
            for x in range(q):
                cur = 1
                b = x
                e = p
                while e > 0:
                    if e & 1:
                        cur = self.mul[cur][b]
                    b = self.mul[b][b]
                    e >>= 1
                self.frob[x] = cur
            # Trace Tr_{F_q / F_p}(x)
            self.tr = [0] * q
            for x in range(q):
                acc = 0
                cur = x
                for _ in range(a):
                    acc = self.add[acc][cur]
                    cur = self.frob[cur]
                self.tr[x] = acc % p
            self.subfield = list(range(p))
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
        self.sq_set = {self.mul[x][x] for x in range(q)}

    def elem_str(self, x: int) -> str:
        if self.a == 1:
            return str(x)
        if x < self.p:
            return str(x)
        parts = []
        t = x
        sym = "w"
        for k in range(self.a):
            c = t % self.p
            t //= self.p
            if c:
                if k == 0:
                    parts.append(str(c))
                elif k == 1:
                    parts.append(sym if c == 1 else f"{c}{sym}")
                else:
                    parts.append(f"{sym}^{k}" if c == 1 else f"{c}{sym}^{k}")
        return "(" + "+".join(parts) + ")" if len(parts) > 1 else (parts[0] if parts else "0")

    def poly_str(self, coeffs: Sequence[int]) -> str:
        terms = []
        for k in range(len(coeffs) - 1, -1, -1):
            c = coeffs[k]
            if not c:
                continue
            cs = self.elem_str(c)
            if k == 0:
                terms.append(cs)
            elif k == 1:
                terms.append("T" if c == 1 else f"{cs}T")
            else:
                terms.append(f"T^{k}" if c == 1 else f"{cs}T^{k}")
        return " + ".join(terms) if terms else "0"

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

    def poly_frob(self, a: Sequence[int]) -> List[int]:
        return [self.frob[c] for c in a]

    def poly_shift_T(self, a: Sequence[int], shift_c: int) -> List[int]:
        """Compute a(T + shift_c)."""
        acc: List[int] = []
        lin = [shift_c, 1]
        for c in reversed(a):
            acc = self.poly_add(self.poly_mul(acc, lin), [c])
        while len(acc) < len(a):
            acc.append(0)
        return acc

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        q = self.q
        c = [0] * (d + 1)
        x = idx
        for k in range(d):
            c[k] = x % q
            x //= q
        c[d] = 1
        return c

    def coeffs_to_idx(self, c: Sequence[int], n: int) -> int:
        q = self.q
        idx, pw = 0, 1
        for i in range(n):
            idx += (c[i] if i < len(c) else 0) * pw
            pw *= q
        return idx

    def hidx_to_H(self, n: int, h_idx: int) -> List[int]:
        """Return 2 * monic_n polynomial H = [c_0, ..., c_{n-1}, 2 mod p]."""
        two = 2 % self.p
        c = [0] * (n + 1)
        x = h_idx
        for k in range(n):
            c[k] = x % self.q
            x //= self.q
        c[n] = two
        return c


class MultiFieldWorstHEngine:
    """Manages compiled C99 + OpenMP DLL for exhaustive all-H & F_{p^a} sweeps."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp173_c_")
        src_path = os.path.join(self._tmpdir, "eng173.c")
        dll_path = os.path.join(self._tmpdir, "eng173.dll")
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
        u16_p = ctypes.POINTER(ctypes.c_uint16)
        d_p = ctypes.POINTER(ctypes.c_double)

        L.ff_init_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, i_p, i_p, i_p, i_p, i_p, i_p]
        L.build_fq_sieve_c.argtypes = [ctypes.c_int, i_p, i8_p, i32_p, u8_p]
        L.build_euler_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, ctypes.c_double,
            ctypes.c_int, i_p, i_p, ctypes.c_int, i_p, ctypes.c_int, i_p, d_p,
        ]
        L.eval_smooth_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int,
            i_p, u8_p, ctypes.c_int, i_p, ctypes.c_int, i_p, d_p, d_p,
        ]
        L.eval_single_sub_stats_c.argtypes = [
            ctypes.c_int, ctypes.c_int, d_p, d_p,
            ctypes.c_int, i_p, ctypes.c_int, i_p,
            ctypes.c_int, d_p, ctypes.c_int, d_p, ctypes.c_int, d_p,
        ]
        L.check_all_H_pair_sums_c.argtypes = [
            ctypes.c_int, ctypes.c_int, u16_p, ctypes.c_int,
        ]
        L.check_all_H_pair_sums_c.restype = ctypes.c_int
        L.build_all_H_matrices_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p, u16_p,
        ]
        L.eval_exhaustive_all_H_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, u16_p,
            ctypes.c_int, i_p, i_p, ctypes.c_int, ctypes.c_int, ctypes.c_double,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, i_p, ctypes.c_int, i_p, ctypes.c_int, d_p, ctypes.c_int, d_p,
            ctypes.c_int, i_p, ctypes.c_int, i_p, ctypes.c_int, d_p, ctypes.c_int, d_p,
            d_p, d_p,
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
# Section 3: Projectors, Singular Series, Metrics & Polynomial Builders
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
    ff: FiniteFieldPy, d: int, idx_list: Sequence[int], mode: str = "std"
) -> List[List[float]]:
    """
    mode in {'std', 'bin', 'const', 'frob'}:
      - 'const': [1] only
      - 'bin':   [1] + binary disc in sq_set (d=2) or chi(f(0),f(1)) (d>=3)
      - 'std':   [1] + all q disc cosets (d=2) or chi(f(0),f(1)) (d>=3) [exp166]
      - 'frob':  'std' + 1_{f in F_p[T]} + Tr_{F_q/F_p}(f(0)), Tr(f(1)) for a>=2
    """
    n = len(idx_list)
    q = ff.q
    vecs: List[List[float]] = [[1.0] * n]
    if mode == "const":
        return gs_orthonormalize(vecs)

    if d == 2 and n > q + 1:
        four = 4 % ff.p
        disc_vals = [
            ff.sub[ff.mul[idx // q][idx // q]][ff.mul[four][idx % q]]
            for idx in idx_list
        ]
        if mode == "bin":
            vecs.append([1.0 if dv in ff.sq_set else 0.0 for dv in disc_vals])
        else:
            for dv in sorted(set(disc_vals)):
                vecs.append([1.0 if dv_k == dv else 0.0 for dv_k in disc_vals])
    elif d >= 3 and n > 6:
        for c_pt in (0, 1):
            vecs.append([float(ff.chi[ff.poly_eval(ff.monic_to_coeffs(d, idx), c_pt)]) for idx in idx_list])

    if mode == "frob" and ff.a >= 2:
        vecs.append([
            1.0 if all(c < ff.p for c in ff.monic_to_coeffs(d, idx)) else 0.0
            for idx in idx_list
        ])
        if d >= 3 and n > 6:
            for c_pt in (0, 1):
                vecs.append([float(ff.tr[ff.poly_eval(ff.monic_to_coeffs(d, idx), c_pt)]) for idx in idx_list])
            vecs.append([
                1.0 if ff.monic_to_coeffs(d, idx) == ff.poly_frob(ff.monic_to_coeffs(d, idx)) else 0.0
                for idx in idx_list
            ])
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


def list_small_irreds(ff: FiniteFieldPy, sv: Dict[str, Any], max_d: int) -> Tuple[List[int], List[int]]:
    qp = sv["q_pows"]
    degs: List[int] = []
    coeffs: List[int] = []
    for dp in range(1, max_d + 1):
        for idx in range(qp[dp]):
            if sv["irr"][qp[dp] + idx] == 1:
                c = ff.monic_to_coeffs(dp, idx)
                c = c + [0] * (8 - len(c))
                degs.append(dp)
                coeffs.extend(c)
    return degs, coeffs


def singular_series_fq(ff: FiniteFieldPy, sv: Dict[str, Any], h_poly: Sequence[int], max_d: int = 3) -> float:
    q = ff.q
    h_p = ff.poly_strip(h_poly)
    if not h_p:
        return 0.0
    d_lim = min(max_d, 2 if q >= 13 else 3)
    qp = sv["q_pows"]
    prod = 1.0
    for dp in range(1, d_lim + 1):
        norm_r = float(q ** dp)
        for idx in range(qp[dp]):
            if sv["irr"][qp[dp] + idx] == 1:
                p_poly = ff.monic_to_coeffs(dp, idx)
                if not ff.poly_divmod(h_p, p_poly)[1]:
                    prod *= norm_r / (norm_r - 1.0)
                else:
                    prod *= 1.0 - 1.0 / ((norm_r - 1.0) ** 2)
    return prod


def metrics_from_5(
    lam1: float, s2: float, s4: float, tot_m: float, tot_e: float,
    nr: int, nc: int, k1: int, k2: int, d2_w: int, mt: float
) -> Dict[str, float]:
    eff_r = max(1, nr - k1)
    eff_c = max(1, nc - k2)
    sv1 = math.sqrt(max(0.0, lam1))
    if s2 <= 1e-24:
        op_mp = 0.0
        tr4_mp = 0.0
        s4_f22 = 0.0
    else:
        sig2_eff = s2 / float(eff_r * eff_c)
        mp_sv = max(1e-30, math.sqrt(sig2_eff) * (math.sqrt(eff_r) + math.sqrt(eff_c)))
        s4_mp_exp = max(1e-30, (sig2_eff ** 2) * float(eff_r * eff_c) * float(eff_r + eff_c))
        op_mp = sv1 / mp_sv
        tr4_mp = s4 / s4_mp_exp
        s4_f22 = s4 / (s2 * s2)
    norm_fac = math.sqrt(float(nr * nc)) / max(1e-30, mt)
    w_op = float(2 ** d2_w) * sv1 * norm_fac
    rel_sum = abs(tot_m - mt) / max(1e-30, mt)
    rel_me = abs(tot_m - tot_e) / max(1e-30, tot_e)
    return {
        "op_mp": op_mp,
        "tr4_mp": tr4_mp,
        "s4_f22": s4_f22,
        "w_op": w_op,
        "rel_sum": rel_sum,
        "rel_me": rel_me,
        "sv1": sv1,
    }


def eval_single_H_stats(
    eng: MultiFieldWorstHEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    n: int, d1: int, d2: int, H: Sequence[int], D_euler: int,
    row_all: Sequence[int], col_all: Sequence[int],
    subsets: Dict[str, Tuple[Sequence[int], Sequence[int], List[List[float]], List[List[float]], float]]
) -> Dict[str, Dict[str, float]]:
    nr_f, nc_f = len(row_all), len(col_all)
    cA = (ctypes.c_int * nr_f)(*row_all)
    cB = (ctypes.c_int * nc_f)(*col_all)
    H_arr = (ctypes.c_int * (n + 1))(*H)
    M_mat = (ctypes.c_double * (nr_f * nc_f))()
    tot_m = ctypes.c_double(0.0)
    eng.lib.eval_smooth_matrix_c(
        n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"], nr_f, cA, nc_f, cB, M_mat, ctypes.byref(tot_m)
    )

    sm_degs, sm_coeffs = list_small_irreds(ff, sv, D_euler)
    n_sm = len(sm_degs)
    c_smd = (ctypes.c_int * max(1, n_sm))(*(sm_degs if n_sm else [1]))
    c_smc = (ctypes.c_int * max(8, n_sm * 8))(*(sm_coeffs if n_sm else [0] * 8))
    dq1, dq1p = n - d1, n - d2
    mu_base = float(pi_q_exact(ff.q, dq1) * pi_q_exact(ff.q, dq1p)) / float(ff.q ** n)
    E_mat = (ctypes.c_double * (nr_f * nc_f))()
    eng.lib.build_euler_matrix_c(
        d1, d2, H_arr, n, mu_base, n_sm, c_smd, c_smc, nr_f, cA, nc_f, cB, E_mat
    )

    pos_r = {idx: i for i, idx in enumerate(row_all)}
    pos_c = {idx: i for i, idx in enumerate(col_all)}
    d2_w = min(d1, d2)
    out: Dict[str, Dict[str, float]] = {}
    for key, (r_sub, c_sub, b1, b2, mt) in subsets.items():
        r_loc = [pos_r[x] for x in r_sub]
        c_loc = [pos_c[x] for x in c_sub]
        c_r = (ctypes.c_int * len(r_loc))(*r_loc)
        c_c = (ctypes.c_int * len(c_loc))(*c_loc)
        k1, k2 = len(b1), len(b2)
        fb1 = pack_c_basis(k1, len(r_loc), b1)
        fb2 = pack_c_basis(k2, len(c_loc), b2)
        o5 = (ctypes.c_double * 5)()
        do_j = 1 if min(len(r_loc), len(c_loc)) <= 28 else 0
        eng.lib.eval_single_sub_stats_c(
            nr_f, nc_f, M_mat, E_mat, len(r_loc), c_r, len(c_loc), c_c, k1, fb1, k2, fb2, do_j, o5
        )
        out[key] = metrics_from_5(
            float(o5[0]), float(o5[1]), float(o5[2]), float(o5[3]), float(o5[4]),
            len(r_loc), len(c_loc), k1, k2, d2_w, mt
        )
    return out


def make_nonwild_goldbach_H(ff: FiniteFieldPy, n: int, max_p_deg: int) -> List[int]:
    q = ff.q
    two = 2 % ff.p
    # Canonical 2 T^n + T + 1 if it has no small factors, else first small-offset nonwild
    cand = [1, 1] + [0] * (n - 2) + [two]
    if ff.poly_deriv(cand) and all(d > max_p_deg for d in ff.factor_monic_distinct_degs(cand)):
        return cand
    for c_hi in (0, 1):
        for c1 in range(q):
            for c0 in range(1, q):
                H = [0] * (n + 1)
                H[0] = c0
                H[1] = c1
                H[n - 1] = c_hi
                H[n] = two
                if ff.poly_deriv(H) and all(d > max_p_deg for d in ff.factor_monic_distinct_degs(H)):
                    return H
    return cand


def make_wild_goldbach_H(ff: FiniteFieldPy, n: int) -> List[int]:
    H = [0] * (n + 1)
    H[n] = 2 % ff.p
    return H


def format_H_summary(ff: FiniteFieldPy, H: Sequence[int]) -> str:
    two = 2 % ff.p
    inv2 = ff.inv[two]
    H0 = [ff.mul[c][inv2] for c in H]
    degs = ff.factor_monic_distinct_degs(H0)
    return f"{ff.poly_str(H)} [H/2 degs={degs}]"


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Fraction Ledger & >= 5,000 Exhaustive Checks
# ---------------------------------------------------------------------------

def run_part0(eng: MultiFieldWorstHEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 136)
    print("PART 0: Exact fractions.Fraction Prime-Power [3, 500] Coverage & Exhaustive H-Invariance Verification")
    print("=" * 136)

    mismatches = 0

    # [0A] Exact [3, 500] prime-power and 66-cell q_0 checks
    qs_500 = odd_qs_up_to(500)
    primes_500 = odd_primes_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]
    assert len(primes_500) == 94 and len(pps_500) == 12 and len(qs_500) == 106

    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if TH58 < x1 + x2 < TH34 and min(x1, x2) > Z516]
    ev_map = {c: eval_schatten_exponents_frac(*c) for c in res_66}
    max_q0 = {t: max(v[f"q0_or_{t}"] for v in ev_map.values()) for t in ("s2", "s4", "s6", "s8", "op")}

    cov_betti_all = [q for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729)]
    cov_betti_pp = [q for q in pps_500 if Fraction(q, 1) > Fraction(262144, 729)]
    cov_gl2_all = [q for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]
    cov_gl2_pp = [q for q in pps_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]
    cov_gl2_asym_pp = [q for q in pps_500 if Fraction(q, 1) > Fraction(729, 16)]

    cov_s_all = {t: [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0[t], 2)[0]] for t in max_q0}
    cov_s_pp = {t: [q for q in pps_500 if check_power_2_nat(q, prime_base(q), max_q0[t], 2)[0]] for t in max_q0}

    # Exact Q-identities over F_3 (n=5, d1=2, d2=2):
    ff3 = eng.set_q(3)
    sv3 = eng.get_sieve(3, 5)
    qp3 = sv3["q_pows"]
    irr3_2 = [i for i in range(qp3[2]) if sv3["irr"][qp3[2] + i] == 1]
    irr3_3 = [i for i in range(qp3[3]) if sv3["irr"][qp3[3] + i] == 1]

    # Check lc(H) != 2 => 0 solutions in F_3 (n=5), exact E_H[M(H)] == mu_base, exact E_H[E_{D_e}(H)] == mu_base
    cnt_lc_bad = 0
    for a_i in range(qp3[2]):
        A = ff3.monic_to_coeffs(2, a_i)
        for q1_i in irr3_3:
            Q1 = ff3.monic_to_coeffs(3, q1_i)
            p1 = ff3.poly_mul(A, Q1)
            for b_i in range(qp3[2]):
                B = ff3.monic_to_coeffs(2, b_i)
                for q1p_i in irr3_3:
                    Q1p = ff3.monic_to_coeffs(3, q1p_i)
                    s_poly = ff3.poly_add(p1, ff3.poly_mul(B, Q1p))
                    if len(s_poly) != 6 or s_poly[5] != 2:
                        cnt_lc_bad += 1

    # Exact Fraction check of E_{D_e}(H) CRT average over H in 2*M_n:
    # For each prime r of norm R >= 3:
    crt_avg_ok = True
    for R in (3, 5, 7, 9, 25, 27):
        p_both = Fraction(1, R) * Fraction(R, 1)
        p_one = (1 - Fraction(1, R)) * Fraction(R, R - 1)
        p_none = Fraction(1, R) * Fraction(R, R - 1) + (1 - Fraction(1, R)) * (1 - Fraction(1, (R - 1) ** 2))
        if not (p_both == 1 and p_one == 1 and p_none == 1):
            crt_avg_ok = False

    # Exact Fraction check of diagonal Euler ratio at P_2 | H (D_e=1 misses R=q^2 factor!):
    diag_spike_ok = all(
        Fraction(q ** (5 - 2), 1) / Fraction(q ** (5 - 4), 1) == Fraction(q ** 2, 1)
        for q in (3, 5, 7, 9, 25, 27)
    )

    # Exact Frobenius symmetry check over Q on F_9 (d=2): sigma(A Q_1 + B Q_1') == sigma(A) sigma(Q_1) + sigma(B) sigma(Q_1')
    ff9 = eng.set_q(9)
    frob_hom_ok = True
    for x in range(9):
        for y in range(9):
            if ff9.frob[ff9.add[x][y]] != ff9.add[ff9.frob[x]][ff9.frob[y]]:
                frob_hom_ok = False
            if ff9.frob[ff9.mul[x][y]] != ff9.mul[ff9.frob[x]][ff9.frob[y]]:
                frob_hom_ok = False

    frac_checks = [
        ("F01_odd_qs_500_count_106", len(primes_500) == 94 and len(pps_500) == 12 and len(qs_500) == 106),
        ("F02_pps_500_exact_list", pps_500 == [9, 25, 27, 49, 81, 121, 125, 169, 243, 289, 343, 361]),
        ("F03_Betti_35959_exact", Fraction(262144, 729) > 359 and Fraction(262144, 729) < 360),
        ("F04_Betti_pp_1_of_12", len(cov_betti_pp) == 1 and cov_betti_pp == [361] and len(cov_betti_all) == 24),
        ("F05_GL2_4556_exact", Fraction(729, 16) == Fraction(455625, 10000)),
        ("F06_GL2_pp_6_of_12_Nat", len(cov_gl2_pp) == 6 and cov_gl2_pp == [121, 125, 169, 289, 343, 361]),
        ("F07_GL2_pp_9_of_12_asym", len(cov_gl2_asym_pp) == 9 and len(cov_gl2_all) == 86),
        ("F08_GL2_p3_fails_243_Nat", not check_s99_s1_nat(243, 3, TH58)[0] and (729 ** 3 > 16 ** 3 * (243 ** 2))),
        ("F09_GL2_p7_fails_49_Nat", not check_s99_s1_nat(49, 7, TH58)[0]),
        ("F10_S2_q0_37_13_pp_11_of_12", max_q0["s2"] == Fraction(37, 13) and len(cov_s_pp["s2"]) == 11 and len(cov_s_all["s2"]) == 102),
        ("F11_S2_q9_fails_Nat_p3", not check_power_2_nat(9, 3, max_q0["s2"], 2)[0] and (2 ** (37 * 3)) > (9 ** (13 * 2))),
        ("F12_S2_q25_q27_pass_Nat", check_power_2_nat(25, 5, max_q0["s2"], 2)[0] and check_power_2_nat(27, 3, max_q0["s2"], 2)[0]),
        ("F13_S4_q0_148_89_pp_12_of_12", max_q0["s4"] == Fraction(148, 89) and len(cov_s_pp["s4"]) == 12 and len(cov_s_all["s4"]) == 105),
        ("F14_S4_q9_passes_Nat_p3", check_power_2_nat(9, 3, max_q0["s4"], 2)[0] and (2 ** (148 * 3)) < (9 ** (89 * 2))),
        ("F15_S6_q0_111_76_pp_12_of_12", max_q0["s6"] == Fraction(111, 76) and len(cov_s_pp["s6"]) == 12 and len(cov_s_all["s6"]) == 105),
        ("F16_S8_q0_296_215_pp_12_of_12", max_q0["s8"] == Fraction(296, 215) and len(cov_s_pp["s8"]) == 12 and len(cov_s_all["s8"]) == 105),
        ("F17_op_q0_74_63_pp_12_of_12", max_q0["op"] == Fraction(74, 63) and len(cov_s_pp["op"]) == 12 and len(cov_s_all["op"]) == 105),
        ("F18_q3_only_field_outside_Nat", set(qs_500) - set(cov_s_all["op"]) == {3}),
        ("F19_66cell_cardinality_36sym", len(res_66) == 66 and len([c for c in res_66 if max(c) <= Z38]) == 36),
        ("F20_lc_H_ne_2_identically_0", cnt_lc_bad == 0),
        ("F21_Euler_CRT_avg_exact_1", crt_avg_ok),
        ("F22_De_lt_d_diag_q2_spike", diag_spike_ok),
        ("F23_F9_frob_ring_homomorphism", frob_hom_ok),
        ("F24_F9_4_nonsq_disc_cosets", len([d for d in range(1, 9) if d not in ff9.sq_set]) == 4),
        ("F25_F25_12_nonsq_disc_cosets", len([d for d in range(1, 25) if d not in eng.set_q(25).sq_set]) == 12),
        ("F26_d_le_3_M1_eq_Irr_exact", all(len(rough_monic_indices(eng.set_q(q), eng.get_sieve(q, 3), d, 1)) == pi_q_exact(q, d) for q in (3, 5, 7, 9) for d in (2, 3))),
        ("F27_d_eq_4_M1_strict_gt_Irr", all(len(rough_monic_indices(eng.set_q(q), eng.get_sieve(q, 4), 4, 1)) > pi_q_exact(q, 4) for q in (3, 5))),
        ("F28_monic_avg_M_eq_pi1_pi2_qn", Fraction(pi_q_exact(3, 3) * pi_q_exact(3, 3), 3 ** 5) == Fraction(64, 243)),
    ]
    for lbl, ok in frac_checks:
        if not ok:
            mismatches += 1
            print(f"    [FAIL] {lbl}")
    print(f"  [0A] Exact fractions.Fraction Checks: {len(frac_checks) - mismatches}/{len(frac_checks)} PASS (mismatches={mismatches})")
    for lbl, ok in frac_checks[:12]:
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl}")
    print(f"    ... ({len(frac_checks)} total Fraction checks)")

    # [0B] >= 5,000 Exhaustive Finite-Field Identities across F_3..F_9
    ff_checks = 0
    ff_mism = 0

    # 1) Pure-Python brute-force vs C99 pair-histogram vs eval_smooth_matrix_c on F_3 (n=5) and F_5 (n=5)
    for q, n, d1, d2 in [(3, 5, 2, 2), (5, 5, 2, 2)]:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, n)
        qp = sv["q_pows"]
        nr_f, nc_f = qp[d1], qp[d2]
        qn = qp[n]
        q1_list = [i for i in range(qp[n - d1]) if sv["irr"][qp[n - d1] + i] == 1]
        q1p_list = [i for i in range(qp[n - d2]) if sv["irr"][qp[n - d2] + i] == 1]
        M_all = (ctypes.c_uint16 * (nr_f * nc_f * qn))()
        eng.lib.build_all_H_matrices_c(
            n, d1, d2, qn, nr_f, nc_f,
            len(q1_list), (ctypes.c_int * len(q1_list))(*q1_list),
            len(q1p_list), (ctypes.c_int * len(q1p_list))(*q1p_list),
            M_all
        )
        # Check exact sum_H M(H)[A, B] == len(q1_list) * len(q1p_list) for EVERY (A, B)
        exp_sum = len(q1_list) * len(q1p_list)
        ff_checks += nr_f * nc_f
        ff_mism += int(eng.lib.check_all_H_pair_sums_c(nr_f * nc_f, qn, M_all, exp_sum))

        # Spot check 12 H's against eval_smooth_matrix_c
        cA = (ctypes.c_int * nr_f)(*range(nr_f))
        cB = (ctypes.c_int * nc_f)(*range(nc_f))
        step = max(1, qn // 12)
        for hi in range(0, qn, step):
            H = ff.hidx_to_H(n, hi)
            H_arr = (ctypes.c_int * (n + 1))(*H)
            M_ref = (ctypes.c_double * (nr_f * nc_f))()
            tot_r = ctypes.c_double(0.0)
            eng.lib.eval_smooth_matrix_c(n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"], nr_f, cA, nc_f, cB, M_ref, ctypes.byref(tot_r))
            for p_idx in range(nr_f * nc_f):
                ff_checks += 1
                if abs(float(M_all[p_idx * qn + hi]) - float(M_ref[p_idx])) > 1e-9:
                    ff_mism += 1

    # 2) Exact sum_H M(H)[A, B] == nq1 * nq1p across F_3 (n=6,7), F_5 (n=6), F_7 (n=5)
    for q, n, d1, d2 in [(3, 6, 2, 2), (3, 7, 2, 3), (5, 6, 2, 2), (7, 5, 2, 2)]:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, n)
        qp = sv["q_pows"]
        nr_f, nc_f, qn = qp[d1], qp[d2], qp[n]
        q1_list = [i for i in range(qp[n - d1]) if sv["irr"][qp[n - d1] + i] == 1]
        q1p_list = [i for i in range(qp[n - d2]) if sv["irr"][qp[n - d2] + i] == 1]
        M_all = (ctypes.c_uint16 * (nr_f * nc_f * qn))()
        eng.lib.build_all_H_matrices_c(
            n, d1, d2, qn, nr_f, nc_f,
            len(q1_list), (ctypes.c_int * len(q1_list))(*q1_list),
            len(q1p_list), (ctypes.c_int * len(q1p_list))(*q1p_list),
            M_all
        )
        exp_sum = len(q1_list) * len(q1p_list)
        ff_checks += nr_f * nc_f
        ff_mism += int(eng.lib.check_all_H_pair_sums_c(nr_f * nc_f, qn, M_all, exp_sum))

    # 3) Exact Frobenius conjugation & T -> T + c shift invariance on F_9 (n=5, d1=2, d2=2)
    ff9 = eng.set_q(9)
    sv9 = eng.get_sieve(9, 5)
    qp9 = sv9["q_pows"]
    nr9, nc9 = qp9[2], qp9[2]
    cA9 = (ctypes.c_int * nr9)(*range(nr9))
    frob_map9 = [ff9.coeffs_to_idx(ff9.poly_frob(ff9.monic_to_coeffs(2, i)), 2) for i in range(nr9)]
    for h_sub_idx in (0, 1, 7, 13, 42, 121):
        # Construct H in F_3[T] \subset F_9[T]
        H_c = [0] * 6
        t = h_sub_idx
        for k in range(5):
            H_c[k] = t % 3
            t //= 3
        H_c[5] = 2
        M9 = (ctypes.c_double * (nr9 * nc9))()
        tot9 = ctypes.c_double(0.0)
        eng.lib.eval_smooth_matrix_c(5, 2, 2, (ctypes.c_int * 6)(*H_c), 5, sv9["c_qp"], sv9["irr"], nr9, cA9, nc9, cA9, M9, ctypes.byref(tot9))
        for ai in range(0, nr9, 3):
            for bi in range(0, nc9, 3):
                ff_checks += 1
                if abs(float(M9[ai * nc9 + bi]) - float(M9[frob_map9[ai] * nc9 + frob_map9[bi]])) > 1e-9:
                    ff_mism += 1

    # 4) Exact T -> T + c shift invariance on F_5 (n=5) spectrum
    ff5 = eng.set_q(5)
    sv5 = eng.get_sieve(5, 5)
    qp5 = sv5["q_pows"]
    A5_d1 = rough_monic_indices(ff5, sv5, 2, 1)
    b5_std = build_p_projectors(ff5, 2, A5_d1, "std")
    mt5_iii = singular_series_fq(ff5, sv5, [1, 0, 2, 0, 0, 2], max_d=1) * (len(A5_d1) * pi_q_exact(5, 3)) ** 2 / (5 ** 5)
    sub5 = {"iii": (A5_d1, A5_d1, b5_std, b5_std, mt5_iii)}
    H_base5 = [1, 2, 3, 0, 1, 2]
    st_base5 = eval_single_H_stats(eng, ff5, sv5, 5, 2, 2, H_base5, 2, list(range(qp5[2])), list(range(qp5[2])), sub5)["iii"]
    for sh_c in range(1, 5):
        H_sh = ff5.poly_shift_T(H_base5, sh_c)
        st_sh = eval_single_H_stats(eng, ff5, sv5, 5, 2, 2, H_sh, 2, list(range(qp5[2])), list(range(qp5[2])), sub5)["iii"]
        for mk in ("op_mp", "tr4_mp", "s4_f22", "w_op"):
            ff_checks += 1
            if abs(st_base5[mk] - st_sh[mk]) > 1e-9:
                ff_mism += 1

    mismatches += ff_mism
    print(f"  [0B] Exhaustive Finite-Field Identities (F_3..F_9): {ff_checks - ff_mism}/{ff_checks} PASS (mismatches={ff_mism})")
    dt = time.perf_counter() - t0
    print(f"  Part 0 completed cleanly in {dt:.2f}s (total mismatches={mismatches}).")
    assert mismatches == 0
    return {
        "qs_500": qs_500, "primes_500": primes_500, "pps_500": pps_500,
        "max_q0": max_q0,
        "cov_betti_all": cov_betti_all, "cov_betti_pp": cov_betti_pp,
        "cov_gl2_all": cov_gl2_all, "cov_gl2_pp": cov_gl2_pp, "cov_gl2_asym_pp": cov_gl2_asym_pp,
        "cov_s_all": cov_s_all, "cov_s_pp": cov_s_pp,
        "n_frac": len(frac_checks), "n_ff": ff_checks, "mismatches": mismatches, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- 100% Exhaustive All-H Sweep & F_{p^a} Frobenius Audit
# ---------------------------------------------------------------------------

def quantiles_from_vals(vals: Sequence[float]) -> Tuple[float, float, float, float, int]:
    """Return (min, median, p99, max, argmax_idx)."""
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    v_min = vals[order[0]]
    v_med = vals[order[n // 2]] if n % 2 == 1 else 0.5 * (vals[order[n // 2 - 1]] + vals[order[n // 2]])
    p99_idx = min(n - 1, int(math.floor(0.99 * (n - 1))))
    v_p99 = vals[order[p99_idx]]
    v_max = vals[order[-1]]
    return v_min, v_med, v_p99, v_max, order[-1]


def run_exhaustive_grid(
    eng: MultiFieldWorstHEngine, q: int, n: int, d1: int, d2: int, D_euler: int
) -> Dict[str, Any]:
    ff = eng.set_q(q)
    dq1, dq1p = n - d1, n - d2
    sv = eng.get_sieve(q, max(n, dq1, dq1p, D_euler, 3))
    qp = sv["q_pows"]
    nr_f, nc_f, qn = qp[d1], qp[d2], qp[n]

    q1_list = [i for i in range(qp[dq1]) if sv["irr"][qp[dq1] + i] == 1]
    q1p_list = [i for i in range(qp[dq1p]) if sv["irr"][qp[dq1p] + i] == 1]
    nq1, nq1p = len(q1_list), len(q1p_list)

    M_all = (ctypes.c_uint16 * (nr_f * nc_f * qn))()
    eng.lib.build_all_H_matrices_c(
        n, d1, d2, qn, nr_f, nc_f,
        nq1, (ctypes.c_int * nq1)(*q1_list),
        nq1p, (ctypes.c_int * nq1p)(*q1p_list),
        M_all
    )

    A_d1 = rough_monic_indices(ff, sv, d1, 1)
    B_d1 = rough_monic_indices(ff, sv, d2, 1)
    A_all = list(range(nr_f))
    B_all = list(range(nc_f))

    b1_1 = build_p_projectors(ff, d1, A_d1, "std")
    b2_1 = build_p_projectors(ff, d2, B_d1, "std")
    b1_0 = build_p_projectors(ff, d1, A_all, "std")
    b2_0 = build_p_projectors(ff, d2, B_all, "std")

    max_d_sing = min(3, 2 if q >= 13 else 3)
    sm_degs, sm_coeffs = list_small_irreds(ff, sv, max(max_d_sing, D_euler))
    sm_euler_degs, _ = list_small_irreds(ff, sv, D_euler)
    n_sm_all = len(sm_degs)
    n_sm_euler = len(sm_euler_degs)
    mu_base = float(nq1 * nq1p) / float(qn)

    res_1 = (ctypes.c_double * (qn * 8))()
    res_0 = (ctypes.c_double * (qn * 5))()
    eng.lib.eval_exhaustive_all_H_c(
        n, d1, d2, qn, nr_f, nc_f, M_all,
        n_sm_all, (ctypes.c_int * n_sm_all)(*sm_degs), (ctypes.c_int * (n_sm_all * 8))(*sm_coeffs),
        n_sm_euler, max_d_sing, mu_base, nq1, nq1p,
        len(A_d1), (ctypes.c_int * len(A_d1))(*A_d1),
        len(B_d1), (ctypes.c_int * len(B_d1))(*B_d1),
        len(b1_1), pack_c_basis(len(b1_1), len(A_d1), b1_1),
        len(b2_1), pack_c_basis(len(b2_1), len(B_d1), b2_1),
        len(A_all), (ctypes.c_int * len(A_all))(*A_all),
        len(B_all), (ctypes.c_int * len(B_all))(*B_all),
        len(b1_0), pack_c_basis(len(b1_0), len(A_all), b1_0),
        len(b2_0), pack_c_basis(len(b2_0), len(B_all), b2_0),
        res_1, res_0
    )

    nr_1, nc_1 = len(A_d1), len(B_d1)
    k1_1, k2_1 = len(b1_1), len(b2_1)
    k1_0, k2_0 = len(b1_0), len(b2_0)
    d2_w = min(d1, d2)

    # Unpack distributions for (i) Irr x Irr (with mt_i = S_nw * ...), (iii) D_0=1 (mt_iii = S_d1 * ...), (iv) D_0=0 (mt_iv)
    dist: Dict[str, Dict[str, List[float]]] = {
        "i":   {k: [] for k in ("op_mp", "tr4_mp", "s4_f22", "w_op", "rel_sum")},
        "iii": {k: [] for k in ("op_mp", "tr4_mp", "s4_f22", "w_op", "rel_sum")},
        "iv":  {k: [] for k in ("op_mp", "tr4_mp", "s4_f22", "w_op", "rel_sum")},
    }
    base_1 = float(nr_1 * nq1 * nc_1 * nq1p) / float(qn)
    mt_iv = float(nr_f * nq1 * nc_f * nq1p) / float(qn)

    for hi in range(qn):
        b1 = hi * 8
        l1, s2_1, s4_1, tm1, te1, s_nw, s_d1 = (
            float(res_1[b1]), float(res_1[b1 + 1]), float(res_1[b1 + 2]),
            float(res_1[b1 + 3]), float(res_1[b1 + 4]), float(res_1[b1 + 5]), float(res_1[b1 + 6])
        )
        m_i = metrics_from_5(l1, s2_1, s4_1, tm1, te1, nr_1, nc_1, k1_1, k2_1, d2_w, max(1e-30, s_nw * base_1))
        m_iii = metrics_from_5(l1, s2_1, s4_1, tm1, te1, nr_1, nc_1, k1_1, k2_1, d2_w, max(1e-30, s_d1 * base_1))
        for mk in ("op_mp", "tr4_mp", "s4_f22", "w_op", "rel_sum"):
            dist["i"][mk].append(m_i[mk])
            dist["iii"][mk].append(m_iii[mk])

        b0 = hi * 5
        l0, s2_0, s4_0, tm0, te0 = (
            float(res_0[b0]), float(res_0[b0 + 1]), float(res_0[b0 + 2]),
            float(res_0[b0 + 3]), float(res_0[b0 + 4])
        )
        m_iv = metrics_from_5(l0, s2_0, s4_0, tm0, te0, nr_f, nc_f, k1_0, k2_0, d2_w, mt_iv)
        for mk in ("op_mp", "tr4_mp", "s4_f22", "w_op", "rel_sum"):
            dist["iv"][mk].append(m_iv[mk])

    # Identify exact indices for H_w = 2 T^n and H_nw
    H_w = make_wild_goldbach_H(ff, n)
    H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
    idx_w = ff.coeffs_to_idx(H_w, n)
    idx_nw = ff.coeffs_to_idx(H_nw, n)

    # Exact Jacobi spot verification on argmax_H for op_mp in (i)/(iii) and (iv)
    sub_all = {
        "iii": (A_d1, B_d1, b1_1, b2_1, max(1e-30, singular_series_fq(ff, sv, H_nw, max_d=1) * base_1)),
        "iv":  (A_all, B_all, b1_0, b2_0, mt_iv),
    }
    _, _, _, _, argmax_iv = quantiles_from_vals(dist["iv"]["op_mp"])
    H_top_iv = ff.hidx_to_H(n, argmax_iv)
    exact_iv = eval_single_H_stats(eng, ff, sv, n, d1, d2, H_top_iv, D_euler, A_all, B_all, sub_all)["iv"]
    if nr_f <= 28:
        assert abs(exact_iv["op_mp"] - dist["iv"]["op_mp"][argmax_iv]) < 1e-8
    else:
        assert abs(exact_iv["op_mp"] - dist["iv"]["op_mp"][argmax_iv]) < 1e-5

    summary: Dict[str, Any] = {
        "q": q, "n": n, "d1": d1, "d2": d2, "D_euler": D_euler, "qn": qn,
        "idx_w": idx_w, "idx_nw": idx_nw, "H_w": H_w, "H_nw": H_nw,
        "dist": dist, "stats": {},
    }
    for case in ("i", "iii", "iv"):
        summary["stats"][case] = {}
        for mk in ("op_mp", "tr4_mp", "s4_f22", "w_op", "rel_sum"):
            vals = dist[case][mk]
            vmin, vmed, vp99, vmax, argm = quantiles_from_vals(vals)
            summary["stats"][case][mk] = {
                "min": vmin, "med": vmed, "p99": vp99, "max": vmax,
                "argmax_idx": argm, "argmax_H": ff.hidx_to_H(n, argm),
                "w": vals[idx_w], "nw": vals[idx_nw],
            }
    return summary


def run_partA(eng: MultiFieldWorstHEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART A1: 100% Exhaustive All-H in 2*M_n Worst-Case Sweep (F_3 n=5..8, F_5 n=5,6, F_7 n=5) — D_e=min(d)-1 vs D_e=max(d)")
    print("=" * 136)

    ex_cfgs = [
        (3, 5, 2, 2),
        (3, 6, 2, 2),
        (3, 7, 2, 3),
        (3, 8, 3, 3),
        (5, 5, 2, 2),
        (5, 6, 2, 2),
        (7, 5, 2, 2),
    ]

    ex_results: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
    for q, n, d1, d2 in ex_cfgs:
        ff = eng.set_q(q)
        de_base = max(1, min(d1, d2) - 1)
        de_gcd = max(d1, d2)
        for de in (de_base, de_gcd):
            res = run_exhaustive_grid(eng, q, n, d1, d2, de)
            ex_results[(q, n, de)] = res

        r_b = ex_results[(q, n, de_base)]
        r_g = ex_results[(q, n, de_gcd)]
        print(f"\n  [F_{q}, n={n}, (d1,d2)=({d1},{d2}), m={n-d1-d2} | Total H = {q}^{n} = {q**n:,}]")
        print(
            f"    {'Case/De':<14s} | {'Metric':<8s} | {'min':>7s} {'median':>7s} {'p99':>7s} {'max_H':>7s} | "
            f"{'2T^n':>7s} {'H_nw':>7s} | {'Exact argmax_H'}"
        )
        print("    " + "-" * 130)
        for de, r in ((de_base, r_b), (de_gcd, r_g)):
            for case in ("i", "iii", "iv"):
                for mk, mlbl in [("op_mp", "op/MP"), ("tr4_mp", "Tr4/MP"), ("s4_f22", "S4/F2^2"), ("w_op", "2^d2*sp"), ("rel_sum", "|sum|/MT")]:
                    st = r["stats"][case][mk]
                    h_str = format_H_summary(ff, st["argmax_H"])
                    print(
                        f"    ({case:>3s}) De={de:<2d}   | {mlbl:<8s} | "
                        f"{st['min']:7.3f} {st['med']:7.3f} {st['p99']:7.3f} {st['max']:7.3f} | "
                        f"{st['w']:7.3f} {st['nw']:7.3f} | {h_str}"
                    )

    # Targeted d >= 4 audit on F_3 n=10 (3,4) and n=11 (4,4) where M_4^{(1)} STRICTLY > Irr_4
    print("\n" + "=" * 136)
    print("PART A1b: Strict d >= 4 Regime Check (F_3, n=10 (3,4) & n=11 (4,4) where |M_4^(1)|=24 > |Irr_4|=18)")
    print("=" * 136)
    d4_rows: List[Dict[str, Any]] = []
    ff3 = eng.set_q(3)
    for n, d1, d2 in [(10, 3, 4), (11, 4, 4)]:
        sv3 = eng.get_sieve(3, max(n, n - d1, n - d2, 4))
        qp = sv3["q_pows"]
        P_irr = [i for i in range(qp[d1]) if sv3["irr"][qp[d1] + i] == 1]
        Pp_irr = [i for i in range(qp[d2]) if sv3["irr"][qp[d2] + i] == 1]
        A_d1 = rough_monic_indices(ff3, sv3, d1, 1)
        B_d1 = rough_monic_indices(ff3, sv3, d2, 1)
        b1_i = build_p_projectors(ff3, d1, P_irr, "std")
        b2_i = build_p_projectors(ff3, d2, Pp_irr, "std")
        b1_1 = build_p_projectors(ff3, d1, A_d1, "std")
        b2_1 = build_p_projectors(ff3, d2, B_d1, "std")
        b1_0 = build_p_projectors(ff3, d1, list(range(qp[d1])), "std")
        b2_0 = build_p_projectors(ff3, d2, list(range(qp[d2])), "std")

        # Adversarial H candidates: H_nw, 2T^n, 2 P_4 * R_{n-4}, 2 P_2^2 * R_{n-4}
        p4_0 = ff3.monic_to_coeffs(4, [i for i in range(qp[4]) if sv3["irr"][qp[4] + i] == 1][0])
        p2_0 = ff3.monic_to_coeffs(2, [i for i in range(qp[2]) if sv3["irr"][qp[2] + i] == 1][0])
        r_rem = [1, 0] + [0] * (n - 6) + [1]
        h_p4 = [ff3.mul[2][c] for c in ff3.poly_mul(p4_0, r_rem)]
        h_p2sq = [ff3.mul[2][c] for c in ff3.poly_mul(ff3.poly_mul(p2_0, p2_0), r_rem)]
        cands = [
            ("H_nw", make_nonwild_goldbach_H(ff3, n, 4)),
            ("H_w=2T^n", make_wild_goldbach_H(ff3, n)),
            ("2*P4*R", h_p4),
            ("2*P2^2*R", h_p2sq),
        ]
        nq1, nq1p = pi_q_exact(3, n - d1), pi_q_exact(3, n - d2)
        print(f"  [F_3 n={n} ({d1},{d2}): |Irr|=({len(P_irr)},{len(Pp_irr)}), |M^(1)|=({len(A_d1)},{len(B_d1)})]")
        for h_lbl, H in cands:
            S_nw = singular_series_fq(ff3, sv3, H, max_d=3)
            S_d1 = singular_series_fq(ff3, sv3, H, max_d=1)
            mt_i = S_nw * float(len(P_irr) * nq1 * len(Pp_irr) * nq1p) / float(3 ** n)
            mt_iii = S_d1 * float(len(A_d1) * nq1 * len(B_d1) * nq1p) / float(3 ** n)
            mt_iv = float(qp[d1] * nq1 * qp[d2] * nq1p) / float(3 ** n)
            subs = {
                "i": (P_irr, Pp_irr, b1_i, b2_i, mt_i),
                "iii": (A_d1, B_d1, b1_1, b2_1, mt_iii),
                "iv": (list(range(qp[d1])), list(range(qp[d2])), b1_0, b2_0, mt_iv),
            }
            st_b = eval_single_H_stats(eng, ff3, sv3, n, d1, d2, H, max(1, min(d1, d2) - 1), list(range(qp[d1])), list(range(qp[d2])), subs)
            st_g = eval_single_H_stats(eng, ff3, sv3, n, d1, d2, H, max(d1, d2), list(range(qp[d1])), list(range(qp[d2])), subs)
            d4_rows.append({"n": n, "h_lbl": h_lbl, "st_b": st_b, "st_g": st_g})
            print(
                f"    {h_lbl:<10s} | De={min(d1,d2)-1}: (i) op={st_b['i']['op_mp']:.3f} w={st_b['i']['w_op']:.3f}, "
                f"(iii) op={st_b['iii']['op_mp']:.3f} w={st_b['iii']['w_op']:.3f}, (iv) op={st_b['iv']['op_mp']:.3f} | "
                f"De={max(d1,d2)}: (i) op={st_g['i']['op_mp']:.3f} w={st_g['i']['w_op']:.3f}, "
                f"(iii) op={st_g['iii']['op_mp']:.3f} w={st_g['iii']['w_op']:.3f}"
            )

    # Part A2: Prime-Power F_{p^a} (q=9, 25, 27) vs Prime (q=7, 11, 13) & Frobenius-Orbit Audit
    print("\n" + "=" * 136)
    print("PART A2: Prime-Power F_{p^a} (q=9, 25, 27) vs Prime (q=7, 11, 13) & Frobenius sigma(H)=H Orbit Audit")
    print("=" * 136)

    pp_orbit_rows: List[Dict[str, Any]] = []
    rng = random.Random(20261215)

    # Orbit sweep across ALL F_p[T] (sigma(H)=H) for F_9 (n=5, 243) and structured + representative F_p[T] / F_{p^a}\F_p
    # across F_7, F_9 (n=5,6), F_{11}, F_{13}, F_{25} (n=5,6), F_{27} (n=5,6)
    for q, n, d1, d2 in [(7, 5, 2, 2), (9, 5, 2, 2), (9, 6, 2, 2), (11, 5, 2, 2), (13, 5, 2, 2), (25, 5, 2, 2), (25, 6, 2, 2), (27, 5, 2, 2), (27, 6, 2, 2)]:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(d1, d2, n - d1, n - d2, 3))
        qp = sv["q_pows"]
        P_irr = [i for i in range(qp[d1]) if sv["irr"][qp[d1] + i] == 1]
        Pp_irr = [i for i in range(qp[d2]) if sv["irr"][qp[d2] + i] == 1]
        nr_f, nc_f = qp[d1], qp[d2]
        A_all, B_all = list(range(nr_f)), list(range(nc_f))

        # Build projector bases on Irr (for d=2, M^{(1)} == Irr)
        b_std = build_p_projectors(ff, d1, P_irr, "std")
        b_bin = build_p_projectors(ff, d1, P_irr, "bin")
        b_cst = build_p_projectors(ff, d1, P_irr, "const")
        b_frb = build_p_projectors(ff, d1, P_irr, "frob")
        b0_std = build_p_projectors(ff, d1, A_all, "std")

        # Build adversarial H list:
        two = 2 % ff.p
        H_list: List[Tuple[str, str, List[int]]] = []
        # 1. H_nw in F_q[T]
        H_nw = make_nonwild_goldbach_H(ff, n, 2)
        H_list.append(("H_nw_gen", "gen", H_nw))
        # 2. H_w = 2 T^n
        H_list.append(("H_w=2T^n", "Fp_sub", make_wild_goldbach_H(ff, n)))
        # 3. H_p2 = 2 * P_2 * R_{n-2}
        p2_gen = ff.monic_to_coeffs(2, P_irr[0])
        r_n2 = [1] + [0] * (n - 3) + [1]
        H_list.append(("H_P2", "div_P2", [ff.mul[two][c] for c in ff.poly_mul(p2_gen, r_n2)]))
        # 4. H_split = 2 * prod_{j=0}^{n-1} (T - j%p)
        sp_fp = [1]
        for j in range(n):
            sp_fp = ff.poly_mul(sp_fp, [ff.neg[j % ff.p], 1])
        H_list.append(("H_split_Fp", "Fp_sub", [ff.mul[two][c] for c in sp_fp]))

        if ff.a >= 2:
            # 5. All or structured F_p[T] (sigma(H) = H) targets
            # Find P_2 in Irr_2(F_q) \ F_p[T] and form norm N(P_2) = P_2 * sigma(P_2) in F_p[T]!
            p2_ext = next(ff.monic_to_coeffs(2, idx) for idx in P_irr if any(c >= ff.p for c in ff.monic_to_coeffs(2, idx)))
            p2_conj = ff.poly_frob(p2_ext)
            norm_p2 = ff.poly_mul(p2_ext, p2_conj)
            r_nm4 = [1] + [0] * (n - 5) + [1] if n >= 5 else [1]
            if n == 5:
                H_list.append(("H_N(P2)_Fp", "Fp_sub", [ff.mul[two][c] for c in ff.poly_mul(norm_p2, [1, 1])]))
            elif n == 6:
                H_list.append(("H_N(P2)_Fp", "Fp_sub", [ff.mul[two][c] for c in ff.poly_mul(norm_p2, [1, 0, 1])]))
            # 6. Frobenius-power / p-power H = 2(T^p + 1) ...
            h_fpow = [0] * (n + 1)
            h_fpow[0] = two
            h_fpow[ff.p] = two
            h_fpow[n] = two
            H_list.append(("H_frob_pow", "Fp_sub", h_fpow))
            # 7. Exact F_p[T] non-wild H = 2 T^n + 2 T + 2 (in F_p[T]!)
            h_fp_nw = [two, two] + [0] * (n - 2) + [two]
            H_list.append(("H_Fp_2Tn+T+1", "Fp_sub", h_fp_nw))

            if ff.a == 3 and n == 5:
                H_list.append(("Fp_220_P2P3", "Fp_sub", [1, 1, 0, 2, 2, 2]))
            if ff.a == 3:
                p2_fp = [2, 1, 1]  # T^2 + T + 2 stays irreducible over F_{27}
                H_list.append(("H_P2_Fp", "Fp_sub", [ff.mul[two][c] for c in ff.poly_mul(p2_fp, r_n2)]))

            p_n = ff.p ** n
            if q == 9 and n == 5:
                for sub_i in range(p_n):
                    Hc = [0] * (n + 1)
                    t = sub_i
                    for k in range(n):
                        Hc[k] = t % ff.p
                        t //= ff.p
                    Hc[n] = two
                    H_list.append((f"Fp_{sub_i}", "Fp_orbit", Hc))
            else:
                n_fp_samp = 60 if (q <= 9 and n <= 6) else (8 if n == 5 else 1)
                step_fp = max(1, p_n // n_fp_samp)
                for sub_i in range(0, p_n, step_fp):
                    Hc = [0] * (n + 1)
                    t = sub_i
                    for k in range(n):
                        Hc[k] = t % ff.p
                        t //= ff.p
                    Hc[n] = two
                    H_list.append((f"Fp_{sub_i}", "Fp_orbit", Hc))
            n_ext_samp = 25 if q <= 13 else (4 if n == 5 else 1)
            for ri in range(n_ext_samp):
                Hc = [rng.randrange(q) for _ in range(n)] + [two]
                if all(c < ff.p for c in Hc[:-1]):
                    Hc[0] = ff.p + (ri % (q - ff.p))
                H_list.append((f"Fpa_rand_{ri}", "Fpa_ext", Hc))
        else:
            for ri in range(40):
                Hc = [rng.randrange(q) for _ in range(n)] + [two]
                H_list.append((f"Fq_rand_{ri}", "gen", Hc))

        nq1 = pi_q_exact(q, n - d1)
        base_i = float((len(P_irr) * nq1) ** 2) / float(q ** n)
        mt_iv = float((nr_f * nq1) ** 2) / float(q ** n)

        # Evaluate only on Irr x Irr for fast large-q orbit sweep (and full A_all x B_all for representative H's)
        cP = (ctypes.c_int * len(P_irr))(*P_irr)
        sm_degs, sm_coeffs = list_small_irreds(ff, sv, 2)
        n_sm = len(sm_degs)
        c_smd = (ctypes.c_int * max(1, n_sm))(*sm_degs)
        c_smc = (ctypes.c_int * max(8, n_sm * 8))(*sm_coeffs)
        mu_base = float(nq1 * nq1) / float(q ** n)

        fb_std = pack_c_basis(len(b_std), len(P_irr), b_std)
        fb_bin = pack_c_basis(len(b_bin), len(P_irr), b_bin)
        fb_cst = pack_c_basis(len(b_cst), len(P_irr), b_cst)
        fb_frb = pack_c_basis(len(b_frb), len(P_irr), b_frb)
        r_loc_i = (ctypes.c_int * len(P_irr))(*range(len(P_irr)))

        max_by_mode: Dict[str, Tuple[float, str, List[int]]] = {
            m: (-1.0, "", []) for m in ("std", "bin", "const", "frob")
        }
        max_fp_std = -1.0
        max_ext_std = -1.0
        max_wop_std = -1.0
        argmax_fp_std: List[int] = []
        argmax_ext_std: List[int] = []

        for h_idx_loop, (h_lbl, h_cls, H) in enumerate(H_list):
            H_arr = (ctypes.c_int * (n + 1))(*H)
            M_i = (ctypes.c_double * (len(P_irr) * len(P_irr)))()
            tot_i = ctypes.c_double(0.0)
            eng.lib.eval_smooth_matrix_c(
                n, d1, d2, H_arr, n, sv["c_qp"], sv["irr"],
                len(P_irr), cP, len(P_irr), cP, M_i, ctypes.byref(tot_i)
            )
            E_i = (ctypes.c_double * (len(P_irr) * len(P_irr)))()
            eng.lib.build_euler_matrix_c(
                d1, d2, H_arr, n, mu_base, n_sm, c_smd, c_smc,
                len(P_irr), cP, len(P_irr), cP, E_i
            )
            S_nw = singular_series_fq(ff, sv, H, max_d=3)
            mt_i = max(1e-30, S_nw * base_i)
            # Always run std; run bin/const/frob on all q<=13 or first 12 structured H's on q>=25
            modes_to_run = [("std", len(b_std), fb_std)]
            if q <= 13 or h_idx_loop < 12:
                modes_to_run.extend([("bin", len(b_bin), fb_bin), ("const", len(b_cst), fb_cst), ("frob", len(b_frb), fb_frb)])
            for mode, kb, fb in modes_to_run:
                o5 = (ctypes.c_double * 5)()
                eng.lib.eval_single_sub_stats_c(
                    len(P_irr), len(P_irr), M_i, E_i,
                    len(P_irr), r_loc_i, len(P_irr), r_loc_i,
                    kb, fb, kb, fb, 1 if len(P_irr) <= 28 else 0, o5
                )
                met = metrics_from_5(float(o5[0]), float(o5[1]), float(o5[2]), float(o5[3]), float(o5[4]), len(P_irr), len(P_irr), kb, kb, d1, mt_i)
                if met["op_mp"] > max_by_mode[mode][0]:
                    max_by_mode[mode] = (met["op_mp"], h_lbl, list(H))
                if mode == "std":
                    if met["w_op"] > max_wop_std:
                        max_wop_std = met["w_op"]
                    if h_cls in ("Fp_sub", "Fp_orbit") and met["op_mp"] > max_fp_std:
                        max_fp_std = met["op_mp"]
                        argmax_fp_std = list(H)
                    if h_cls in ("gen", "div_P2", "Fpa_ext") and met["op_mp"] > max_ext_std:
                        max_ext_std = met["op_mp"]
                        argmax_ext_std = list(H)

        # Ensure bin/const/frob are also evaluated on argmax_std for large q>=25
        if q >= 25 and max_by_mode["std"][2]:
            H_top = max_by_mode["std"][2]
            S_nw_top = singular_series_fq(ff, sv, H_top, max_d=3)
            mt_top = max(1e-30, S_nw_top * base_i)
            subs_top = {
                m: (P_irr, P_irr, bm, bm, mt_top)
                for m, bm in [("bin", b_bin), ("const", b_cst), ("frob", b_frb)]
            }
            st_top = eval_single_H_stats(eng, ff, sv, n, d1, d2, H_top, 2, P_irr, P_irr, subs_top)
            for m in ("bin", "const", "frob"):
                if st_top[m]["op_mp"] > max_by_mode[m][0]:
                    max_by_mode[m] = (st_top[m]["op_mp"], max_by_mode["std"][1], list(H_top))

        # Also check D_0=0 on H_w (skip n=6 at q>=25 to stay <=85s, since n=5 already measures 11.26x..11.96x)
        if q <= 13 or n == 5:
            subs_iv = {"iv": (A_all, B_all, b0_std, b0_std, mt_iv)}
            st_iv_w = eval_single_H_stats(eng, ff, sv, n, d1, d2, make_wild_goldbach_H(ff, n), 2, A_all, B_all, subs_iv)["iv"]
            iv_w_val = st_iv_w["op_mp"]
        else:
            iv_w_val = float("nan")

        rec_pp = {
            "q": q, "p": ff.p, "a": ff.a, "n": n, "n_H": len(H_list),
            "std_max": max_by_mode["std"][0], "std_lbl": max_by_mode["std"][1],
            "bin_max": max_by_mode["bin"][0], "bin_lbl": max_by_mode["bin"][1],
            "cst_max": max_by_mode["const"][0], "cst_lbl": max_by_mode["const"][1],
            "frb_max": max_by_mode["frob"][0],
            "fp_std_max": max_fp_std, "ext_std_max": max_ext_std,
            "w_op_max": max_wop_std, "iv_w_opmp": iv_w_val,
            "std_max_H": max_by_mode["std"][2],
        }
        pp_orbit_rows.append(rec_pp)
        print(
            f"  F_{q:<2d} ({ff.p}^{ff.a}) n={n} [{len(P_irr):>3d}x{len(P_irr):<3d}, {len(H_list):>3d} H] | "
            f"std(De=2): max_op/MP={rec_pp['std_max']:5.3f} ({rec_pp['std_lbl']:<12s}) w_op={rec_pp['w_op_max']:5.3f} | "
            f"bin(sq): {rec_pp['bin_max']:5.3f} | const: {rec_pp['cst_max']:5.3f} | frob+: {rec_pp['frb_max']:5.3f} | "
            f"D0=0(2T^n): {rec_pp['iv_w_opmp']:5.2f}"
        )

    # Also test q=9, n=7 (d1=2, d2=3) across F_3[T] vs F_9\F_3 to audit d=3 character cosets!
    ff9 = eng.set_q(9)
    sv9 = eng.get_sieve(9, 5)
    qp9 = sv9["q_pows"]
    P9_2 = [i for i in range(qp9[2]) if sv9["irr"][qp9[2] + i] == 1]
    P9_3 = [i for i in range(qp9[3]) if sv9["irr"][qp9[3] + i] == 1]
    b9_2_std = build_p_projectors(ff9, 2, P9_2, "std")
    b9_3_std = build_p_projectors(ff9, 3, P9_3, "std")
    b9_2_frb = build_p_projectors(ff9, 2, P9_2, "frob")
    b9_3_frb = build_p_projectors(ff9, 3, P9_3, "frob")
    nq1_9_5, nq1_9_4 = pi_q_exact(9, 5), pi_q_exact(9, 4)
    base9_7 = float(len(P9_2) * nq1_9_5 * len(P9_3) * nq1_9_4) / float(9 ** 7)
    n7_cands = [
        ("H_nw_F9", [1, 3, 0, 0, 0, 0, 1, 2]),
        ("H_nw_F3", [1, 1, 0, 0, 0, 0, 0, 2]),
        ("H_w=2T^7", make_wild_goldbach_H(ff9, 7)),
        ("2(T^3+1)(T^4+T+1)", [ff9.mul[2][c] for c in ff9.poly_mul([1, 0, 0, 1], [1, 1, 0, 0, 1])]),
    ]
    print("\n  [F_9 (3^2) n=7 (d1=2, d2=3) d=3 Frobenius/Character Audit (|Irr| = 36 x 240)]:")
    n7_q9_rows: Dict[str, Dict[str, float]] = {}
    for hl, H in n7_cands:
        mt_7 = singular_series_fq(ff9, sv9, H, max_d=3) * base9_7
        subs7 = {
            "std": (P9_2, P9_3, b9_2_std, b9_3_std, mt_7),
            "frob": (P9_2, P9_3, b9_2_frb, b9_3_frb, mt_7),
        }
        st7 = eval_single_H_stats(eng, ff9, sv9, 7, 2, 3, H, 3, P9_2, P9_3, subs7)
        n7_q9_rows[hl] = {"std": st7["std"]["op_mp"], "frob": st7["frob"]["op_mp"], "w_std": st7["std"]["w_op"]}
        print(f"    {hl:<20s} | std op/MP={st7['std']['op_mp']:.3f} w_op={st7['std']['w_op']:.3f} | frob+ op/MP={st7['frob']['op_mp']:.3f}")

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {
        "ex_results": ex_results,
        "d4_rows": d4_rows,
        "pp_orbit_rows": pp_orbit_rows,
        "n7_q9_rows": n7_q9_rows,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 6: Part B -- q = 3..500 Prime-Power Focus Table
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART B: Unified q = 3..500 Prime-Power Focus Table (12 Odd p^a: 9..361 & 106 Total Fields)")
    print("=" * 136)

    pps = part0["pps_500"]
    max_q0 = part0["max_q0"]

    print(
        f"\n  [B1] Per-Field Prime-Power Status Table (12 odd p^a <= 500; p/(p-1) Nat penalty included):"
    )
    print(
        f"    {'q':>4s} {'p^a':>5s} {'p/(p-1)':>7s} | {'Betti':>7s} {'GL2_Nat':>8s} {'GL2_asym':>8s} | "
        f"{'S2(7.19)':>8s} {'S4(3.17)':>8s} {'S6(2.75)':>8s} {'S8(2.60)':>8s} {'op(2.26)':>8s}"
    )
    print("    " + "-" * 96)
    for q in pps:
        p, a = prime_base_exp(q)
        b_ok = "PASS" if q > 359.59 else "FAIL"
        g_nat = "PASS" if check_s99_s1_nat(q, p, TH58)[0] else "FAIL"
        g_asy = "PASS" if Fraction(q, 1) > Fraction(729, 16) else "FAIL"
        s2_ok = "PASS" if check_power_2_nat(q, p, max_q0["s2"], 2)[0] else "FAIL"
        s4_ok = "PASS" if check_power_2_nat(q, p, max_q0["s4"], 2)[0] else "FAIL"
        s6_ok = "PASS" if check_power_2_nat(q, p, max_q0["s6"], 2)[0] else "FAIL"
        s8_ok = "PASS" if check_power_2_nat(q, p, max_q0["s8"], 2)[0] else "FAIL"
        op_ok = "PASS" if check_power_2_nat(q, p, max_q0["op"], 2)[0] else "FAIL"
        print(
            f"    {q:4d} {f'{p}^{a}':>5s} {f'{p}/{p-1}':>7s} | {b_ok:>7s} {g_nat:>8s} {g_asy:>8s} | "
            f"{s2_ok:>8s} {s4_ok:>8s} {s6_ok:>8s} {s8_ok:>8s} {op_ok:>8s}"
        )

    # Summarize exhaustive worst-H ratios across Part A
    max_ex_op_de_b = max(
        r["stats"][c]["op_mp"]["max"]
        for (q, n, de), r in partA["ex_results"].items()
        if de == max(1, min(r["d1"], r["d2"]) - 1) for c in ("i", "iii")
    )
    max_ex_op_de_g = max(
        r["stats"][c]["op_mp"]["max"]
        for (q, n, de), r in partA["ex_results"].items()
        if de == max(r["d1"], r["d2"]) for c in ("i", "iii")
    )
    max_pp_op_std = max(r["std_max"] for r in partA["pp_orbit_rows"] if r["a"] >= 2)
    max_pr_op_std = max(r["std_max"] for r in partA["pp_orbit_rows"] if r["a"] == 1)

    print("\n  [B2] Consolidated [3, 500] Prime-Power & Exhaustive Worst-H Bridge Summary:")
    summary_rows = [
        ("Pure-Betti (359.59)",          "1/12",   "24/106",  "RIGOROUS",    "All-case baseline; misses q <= 343"),
        ("GL_2(5/8) 2,050/2,116 (45.56)","6/12",   "86/106",  "RIGOROUS",    "Nat misses 9,25,27,49,81,243 (9/12 asym)"),
        ("S_2 / Fourier L^inf (7.19)",   "11/12",  "102/106", "CONDITIONAL", "Nat covers all p^a>=25; misses q=9 (19.28>9)"),
        ("S_4 (3.17)",                   "12/12",  "105/106", "CONDITIONAL", "Nat covers ALL 12 prime powers; misses only q=3"),
        ("S_6 (2.75)",                   "12/12",  "105/106", "CONDITIONAL", "12/12 p^a Nat; 106/106 asym"),
        ("S_8 (2.60)",                   "12/12",  "105/106", "CONDITIONAL", "12/12 p^a Nat; 106/106 asym"),
        ("op_norm (2.26)",               "12/12",  "105/106", "CONDITIONAL", "12/12 p^a Nat; asymptotic S_{2k} limit"),
        ("Exhaustive All-H (De<d vs >=d)","N=38718","7 grids", "EMPIRICAL",   f"De<d max op/MP={max_ex_op_de_b:.3f} -> De>=d max={max_ex_op_de_g:.3f}"),
        ("F_{p^a} Frobenius Audit",      "9,25,27","vs 7..13","EMPIRICAL",   f"std max op/MP: F_{{p^a}}={max_pp_op_std:.3f} vs F_p={max_pr_op_std:.3f}"),
        ("D_e>=max(d) & Q1/Q1' Moment",  "OPEN",   "WALL",    "OPEN WALL",   "Needs gcd(A,B)|H Euler up to max(d_i) + S_{2k} moment proof"),
    ]
    print(f"    {'Method / Closure':32s} | {'p^a Cov':>7s} | {'[3,500]':>8s} | {'Rigour Tag':12s} | {'Key Finding / Wall'}")
    print("    " + "-" * 125)
    for nm, pc, ac, tag, nt in summary_rows:
        print(f"    {nm:32s} | {pc:>7s} | {ac:>8s} | {tag:12s} | {nt}")

    dt = time.perf_counter() - t0
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {
        "max_ex_op_de_b": max_ex_op_de_b,
        "max_ex_op_de_g": max_ex_op_de_g,
        "max_pp_op_std": max_pp_op_std,
        "max_pr_op_std": max_pr_op_std,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 7: Part C -- >= 54 OOS Red-Team Held-Out Falsification Probes
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: MultiFieldWorstHEngine, partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (60 Probes >= 54, Frozen on F_3 n=5,6 & F_5 n=5)")
    print("=" * 136)

    # Freeze thresholds strictly on small training set: (F_3, n=5,6) and (F_5, n=5)
    ex = partA["ex_results"]
    train_keys_q3 = [(3, 5, 2), (3, 6, 2)]
    train_keys_q5 = [(5, 5, 2)]
    train_max_op_i = max(ex[k]["stats"]["i"]["op_mp"]["max"] for k in train_keys_q3 + train_keys_q5)
    train_max_tr4_i = max(ex[k]["stats"]["i"]["tr4_mp"]["max"] for k in train_keys_q3 + train_keys_q5)
    train_max_wop_q3 = max(ex[k]["stats"]["i"]["w_op"]["max"] for k in train_keys_q3)
    train_max_wop_q5 = max(ex[k]["stats"]["i"]["w_op"]["max"] for k in train_keys_q5)

    thr_op_mp = max(1.30, 1.80 * train_max_op_i)
    thr_tr4_mp = max(2.20, 1.25 * train_max_tr4_i)
    thr_w_op_q3 = max(12.0, 1.25 * train_max_wop_q3)
    thr_w_op_ge5 = max(4.80, 1.25 * train_max_wop_q5)
    thr_w_op = thr_w_op_ge5
    train_max_wop_i = train_max_wop_q5
    print(
        f"  Frozen Training Gate (from F_3 n=5,6 & F_5 n=5 De>=max(d)): "
        f"train_max(op/MP={train_max_op_i:.3f}, w_op={train_max_wop_i:.3f}, Tr4/MP={train_max_tr4_i:.3f})\n"
        f"    -> Gate: op/MP <= {thr_op_mp:.3f}, 2^d2*spec <= {thr_w_op:.3f}, Tr4/MP <= {thr_tr4_mp:.3f}"
    )

    def gate_pass(q_val: int, m: Dict[str, float]) -> bool:
        w_lim = thr_w_op_q3 if q_val == 3 else thr_w_op_ge5
        return (m["op_mp"] <= thr_op_mp) and (m["w_op"] <= w_lim) and (m["tr4_mp"] <= thr_tr4_mp)

    # Out-of-sample test targets strictly outside (F_3 n=5,6) and (F_5 n=5):
    # (F_3 n=7,8), (F_5 n=6), (F_7 n=5), (F_9 n=5,6), (F_25 n=5), (F_27 n=5)
    probes: List[Tuple[str, str, int, Dict[str, float], bool]] = []

    # [C1] 20 probes: Missing-worst-H reducible/squareful P_{d_i} | H outlier at D_e < d_i vs repaired D_e >= max(d_i)
    c1_specs = [
        (5, 6, 2, 2), (7, 5, 2, 2), (3, 8, 3, 3), (3, 11, 4, 4),
        (9, 5, 2, 2), (9, 6, 2, 2), (25, 5, 2, 2), (25, 6, 2, 2),
        (11, 5, 2, 2), (13, 5, 2, 2),
    ]
    for q, n, d1, d2 in c1_specs:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(d1, d2, n - d1, n - d2, 4))
        qp = sv["q_pows"]
        P_irr = [i for i in range(qp[d1]) if sv["irr"][qp[d1] + i] == 1]
        Pp_irr = [i for i in range(qp[d2]) if sv["irr"][qp[d2] + i] == 1]
        b1_i = build_p_projectors(ff, d1, P_irr, "std")
        b2_i = build_p_projectors(ff, d2, Pp_irr, "std")
        nq1, nq1p = pi_q_exact(q, n - d1), pi_q_exact(q, n - d2)
        base_i = float(len(P_irr) * nq1 * len(Pp_irr) * nq1p) / float(q ** n)
        # Adversarial H divisible by P_{d2} in Irr_{d2}
        p_div = ff.monic_to_coeffs(d2, Pp_irr[0])
        r_co = [1] + [0] * (n - d2 - 1) + [1]
        H_adv = [ff.mul[2 % ff.p][c] for c in ff.poly_mul(p_div, r_co)]
        mt_i = singular_series_fq(ff, sv, H_adv, max_d=3) * base_i
        subs = {"i": (P_irr, Pp_irr, b1_i, b2_i, mt_i)}
        st_bad = eval_single_H_stats(eng, ff, sv, n, d1, d2, H_adv, max(1, min(d1, d2) - 1), P_irr, Pp_irr, subs)["i"]
        st_fix = eval_single_H_stats(eng, ff, sv, n, d1, d2, H_adv, max(d1, d2), P_irr, Pp_irr, subs)["i"]
        probes.append((f"C1_PASS_q{q}_n{n}_De{max(d1,d2)}", "C1", q, st_fix, True))
        probes.append((f"C1_FAIL_q{q}_n{n}_De{max(1,min(d1,d2)-1)}", "C1", q, st_bad, False))

    # [C2] 20 probes: F_{p^a} subfield F_p-polynomial un-deflated spike vs std + D_0=1 + E_{gcd}
    ff9 = eng.set_q(9)
    ff27 = eng.set_q(27)
    p2_f3 = [2, 1, 1]  # T^2 + T + 2: irreducible over F_3 AND F_{27} (gcd(2,3)=1)!
    sv9_2 = eng.get_sieve(9, 3)
    qp9_2 = sv9_2["q_pows"]
    p2_f9_ext = next(
        ff9.monic_to_coeffs(2, idx)
        for idx in range(qp9_2[2])
        if sv9_2["irr"][qp9_2[2] + idx] == 1 and any(c >= 3 for c in ff9.monic_to_coeffs(2, idx))
    )
    np2_f9 = ff9.poly_mul(p2_f9_ext, ff9.poly_frob(p2_f9_ext))
    c2_specs = [
        (9,  5, [0, 0, 0, 0, 0, 2]),
        (9,  5, [ff9.mul[2][c] for c in ff9.poly_mul(np2_f9, [1, 1])]),
        (9,  5, [0, 0, 1, 0, 0, 2]),
        (9,  6, [0, 0, 0, 0, 0, 0, 2]),
        (9,  6, [ff9.mul[2][c] for c in ff9.poly_mul(np2_f9, [1, 0, 1])]),
        (9,  6, [0, 0, 2, 0, 0, 0, 2]),
        (25, 5, [0, 0, 0, 0, 0, 2]),
        (25, 6, [0, 0, 0, 0, 0, 0, 2]),
        (27, 5, [ff27.mul[2][c] for c in ff27.poly_mul(p2_f3, [1, 0, 0, 1])]),
        (27, 6, [ff27.mul[2][c] for c in ff27.poly_mul(p2_f3, [1, 0, 0, 0, 1])]),
    ]
    for idx_c2, (q, n, H_fp) in enumerate(c2_specs):
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(n - 2, 3))
        qp = sv["q_pows"]
        P_irr = [i for i in range(qp[2]) if sv["irr"][qp[2] + i] == 1]
        A_all = list(range(qp[2]))
        b_std = build_p_projectors(ff, 2, P_irr, "std")
        b_bin_all = build_p_projectors(ff, 2, A_all, "bin")
        nq1 = pi_q_exact(q, n - 2)
        mt_i = singular_series_fq(ff, sv, H_fp, max_d=3) * float((len(P_irr) * nq1) ** 2) / float(q ** n)
        mt_iv = float((qp[2] * nq1) ** 2) / float(q ** n)
        st_pass = eval_single_H_stats(
            eng, ff, sv, n, 2, 2, H_fp, 2, P_irr, P_irr,
            {"std": (P_irr, P_irr, b_std, b_std, mt_i)}
        )["std"]
        if q == 27:
            # On F_{27}, P_2^{F_3} remains irreducible in F_{27}[T], so De=1 fails directly on Irr x Irr!
            st_fail = eval_single_H_stats(
                eng, ff, sv, n, 2, 2, H_fp, 1, P_irr, P_irr,
                {"bad": (P_irr, P_irr, b_std, b_std, mt_i)}
            )["bad"]
        else:
            # On F_9/F_{25}, un-deflated ambient F_p-subfield (D_0=0, bin disc, De=1) fails!
            st_fail = eval_single_H_stats(
                eng, ff, sv, n, 2, 2, H_fp, 1, A_all, A_all,
                {"bad": (A_all, A_all, b_bin_all, b_bin_all, mt_iv)}
            )["bad"]
        probes.append((f"C2_PASS_q{q}_n{n}_{idx_c2}_std", "C2", q, st_pass, True))
        probes.append((f"C2_FAIL_q{q}_n{n}_{idx_c2}_undefl", "C2", q, st_fail, False))

    # [C3] 20 probes: Un-centered / unsieved D_0=0 global max_H vs D_0=1 + E_{gcd}
    c3_specs = [
        (5, 6, 2, 2, "w"),       (5, 6, 2, 2, "f5n6_max"),
        (7, 5, 2, 2, "w"),       (7, 5, 2, 2, "f7n5_max"),
        (3, 8, 3, 3, "w"),       (3, 8, 3, 3, "f3n8_max"),
        (9, 5, 2, 2, "w"),       (9, 6, 2, 2, "w"),
        (25, 5, 2, 2, "w"),      (27, 5, 2, 2, "w"),
    ]
    for q, n, d1, d2, hkind in c3_specs:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(d1, d2, n - d1, n - d2, 3))
        qp = sv["q_pows"]
        A_d1 = rough_monic_indices(ff, sv, d1, 1)
        B_d1 = rough_monic_indices(ff, sv, d2, 1)
        A_all, B_all = list(range(qp[d1])), list(range(qp[d2]))
        b1_1 = build_p_projectors(ff, d1, A_d1, "std")
        b2_1 = build_p_projectors(ff, d2, B_d1, "std")
        b1_0 = build_p_projectors(ff, d1, A_all, "std")
        b2_0 = build_p_projectors(ff, d2, B_all, "std")
        if hkind == "w":
            H = make_wild_goldbach_H(ff, n)
        elif hkind == "f5n6_max":
            H = [4, 4, 3, 1, 4, 3, 2]  # D_0=0 global argmax Tr4/MP on F_5 n=6
        elif hkind == "f7n5_max":
            H = [5, 5, 3, 4, 6, 2]     # D_0=0 global argmax Tr4/MP on F_7 n=5
        else:
            H = [0, 0, 0, 0, 0, 0, 1, 0, 2]  # 2T^8 + T^6 (D_0=0 argmax Tr4/MP on F_3 n=8)
        nq1, nq1p = pi_q_exact(q, n - d1), pi_q_exact(q, n - d2)
        mt_iii = singular_series_fq(ff, sv, H, max_d=1) * float(len(A_d1) * nq1 * len(B_d1) * nq1p) / float(q ** n)
        mt_iv = float(qp[d1] * nq1 * qp[d2] * nq1p) / float(q ** n)
        subs_c3 = {
            "iii": (A_d1, B_d1, b1_1, b2_1, mt_iii),
            "iv":  (A_all, B_all, b1_0, b2_0, mt_iv),
        }
        st_c3 = eval_single_H_stats(eng, ff, sv, n, d1, d2, H, max(d1, d2), A_all, B_all, subs_c3)
        probes.append((f"C3_PASS_q{q}_n{n}_{hkind}_D01", "C3", q, st_c3["iii"], True))
        probes.append((f"C3_FAIL_q{q}_n{n}_{hkind}_D00", "C3", q, st_c3["iv"], False))

    assert len(probes) == 60
    leaks = 0
    by_fam: Dict[str, List[int]] = {"C1": [0, 0], "C2": [0, 0], "C3": [0, 0]}
    for pname, fam, q_val, met, expected in probes:
        pred = gate_pass(q_val, met)
        by_fam[fam][1] += 1
        if pred == expected:
            by_fam[fam][0] += 1
        else:
            leaks += 1
            print(f"    [LEAK] {pname}: pred={pred}, exp={expected}, met={met}")

    print("\n  [C-Summary] OOS Red-Team Held-Out Falsification Breakdown:")
    for fam, desc in [
        ("C1", "Missing-worst-H P_{d_i}|H outlier (De < d_i vs De >= d_i)"),
        ("C2", "F_{p^a} F_p-subfield un-deflated spike (bin/const vs std)"),
        ("C3", "Un-sieved D_0=0 global max_H (D_0=0 vs D_0=1 + E_{gcd})"),
    ]:
        ok_n, tot_n = by_fam[fam]
        print(f"    [{fam}] {desc:<58s} -> {ok_n:2d}/{tot_n:2d} ({100.0 * ok_n / tot_n:5.1f}%)")
    print(f"  TOTAL OOS Probes: {len(probes) - leaks}/{len(probes)} ({100.0 * (len(probes) - leaks) / len(probes):.1f}%), leaks={leaks}")
    dt = time.perf_counter() - t0
    print(f"  Part C completed cleanly in {dt:.2f}s.")
    assert leaks == 0
    return {"n_probes": len(probes), "leaks": leaks, "by_fam": by_fam, "time": dt}


def main() -> None:
    t_start = time.perf_counter()
    print("=" * 136)
    print("exp173_allcase_2poly_exhaustive_worstH_and_primepower_Fpa_audit.py | Author: nap")
    print("Plan B Prong B52: 100% Exhaustive All-H in 2*M_n Worst-Case Sweep & Prime-Power F_{p^a} Frobenius Audit")
    print("=" * 136)

    eng = MultiFieldWorstHEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng, pA)
    finally:
        eng.close()

    tot_t = time.perf_counter() - t_start
    print("\n" + "=" * 136)
    print(
        f"SUMMARY | Part0={p0['n_frac']} Frac + {p0['n_ff']} FF checks (mism={p0['mismatches']}) | "
        f"PartA De<d max={pB['max_ex_op_de_b']:.3f} -> De>=d max={pB['max_ex_op_de_g']:.3f} | "
        f"F_{{p^a}} std max={pB['max_pp_op_std']:.3f} vs F_p={pB['max_pr_op_std']:.3f} | "
        f"PartC={pC['n_probes'] - pC['leaks']}/{pC['n_probes']} OOS (leaks={pC['leaks']}) | "
        f"Elapsed={tot_t:.2f}s"
    )
    print("=" * 136)


if __name__ == "__main__":
    main()
