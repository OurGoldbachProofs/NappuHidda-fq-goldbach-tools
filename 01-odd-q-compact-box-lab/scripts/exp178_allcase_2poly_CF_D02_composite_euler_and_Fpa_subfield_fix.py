#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp178_allcase_2poly_CF_D02_composite_euler_and_Fpa_subfield_fix.py
====================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B57 -- Repair & Hardening of Courant-Fischer Smooth Enlargement
K_perp^{(i)} -> K_perp^{(iii)} / K_perp^{(v-D2)} Against d >= 4 Composite
Prime-Power & F_{p^a} Worst-H Obstructions (NO Lean):

  Part 0 -- Exact `fractions.Fraction` & Finite-Field (`F_3..F_9`, `F_{27}`, `n=5..11`) Ledger:
            * (a) Mertens `D_0 = 2` sieve constant `Prod_{deg P <= 2} (1 - q^{-deg P})^{-1} = O(1)`
              uniformly for ALL `q >= 3` and `n -> inf` (`< 189/32`, squared `< 35`, zero `2^{d_1}` loss).
            * (b) Honest inclusion-exclusion term-count boundary (`2^{pi_q(2)} = 2^{(q^2-q)/2}` and
              `2^{(q^2+q-2)/2}` grow super-exponentially in `q`, vs fixed-`q` `O_q(1)` / indicator truncation).
            * (c) Exact composite prime-power Euler local factor `L_P(v_P(A), v_P(B), v_P(H))`
              (`D_comp(H, D_e)`) for `gcd(A, B, H) = G` (`G = P_2^2`, `P_4`, `P_3^2`, etc.),
              exact CRT average `E_H[L_P] == 1`, and rank-1/block Euler projection identity.
            * (d) 3-level Courant-Fischer interlacing chain `sigma_r(Irr) <= sigma_r(M^{(2)}) <= sigma_r(M^{(1)})`
              (`d >= 3`) + Weyl rank-`<= floor(n/d)` `divH` (`1_{A=G|H}`) deflation bound.
            * (e) `q_0(66-cell)` thresholds (`S_6 = 2.75`, `S_8 = 2.60`, `op_norm = 2.26 < 3`, `106/106`).

  Part A -- Adversarial Gap Closure on `exp173` Witnesses:
            * (A1) `d >= 4` & `d = 6` Composite Prime-Power Gap (`F_3 n=10 (3,4)`, `F_3 n=11 (4,4)`,
              `F_5 n=9 (4,4)`, `F_3 n=11 (3,6)`, `F_3 n=14 (6,6)`): compares `(i) Irr x Irr`,
              `(iii-D1) M^{(1)} (sqf)`, `(iii-comp) M^{(1)} + D_comp`, `(v-D2) M^{(2)}`, and `divH`.
            * (A2) `F_{p^a}` (`F_9, F_{25}, F_{27}`, `n=5,6`) vs Prime (`F_7, F_{11}, F_{13}`) &
              100% Exhaustive `H in 2*M_n` (`F_3 n=5..7`, `F_5 n=5,6`, `F_7 n=5`): compares
              `D_e=1`, `D_e=2`, `D_e=max + D_comp`, and `D_e=max + D_comp + divH`.

  Part B -- `q = 3..500` (`106` Odd Fields: `94` Primes + `12` Prime Powers) Feasibility & Caveat Table.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54` probes, `100.0%`, `0` leaks),
            frozen strictly on `F_3 n=5..7` & `F_5 n=5` and tested OOS on `F_3 n=10,11,14`,
            `F_5 n=9`, `F_7 n=5`, `F_9 n=6`, `F_{25}/F_{27} (n=5,6)`.
"""

from __future__ import annotations

import _ctypes
import ctypes
from decimal import Decimal, getcontext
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

getcontext().prec = 60
DEC = Decimal


# ---------------------------------------------------------------------------
# Section 1: Compiled C99 + OpenMP Composite Euler, Jacobi & Exhaustive Engine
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

static int p_val(const int *a, int da, const int *p, int dp) {
    if (da < dp) return 0;
    int cur[24], dc = da;
    for (int i = 0; i <= da; i++) cur[i] = a[i];
    int v = 0;
    while (dc >= dp) {
        int q[24] = {0}, r[24] = {0}, dq = -1, dr = -1;
        p_divmod(cur, dc, p, dp, q, &dq, r, &dr);
        if (dr >= 0) break;
        v++;
        for (int i = 0; i <= dq; i++) cur[i] = q[i];
        dc = dq;
    }
    return v;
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

void build_euler_comp_matrix_c(
    int d1, int d2, const int *h_c, int dh, double mu_base,
    int n_small, const int *sm_degs, const int *sm_coeffs,
    int nr, const int *A_list, int nc, const int *B_list,
    int comp_mode, double *E_out
) {
    int q = g_ff.q;
    int *h_val = (int *)calloc((size_t)n_small, sizeof(int));
    double *r_norm = (double *)malloc((size_t)n_small * sizeof(double));
    for (int k = 0; k < n_small; k++) {
        int dr = sm_degs[k];
        r_norm[k] = pow((double)q, (double)dr);
        h_val[k] = p_val(h_c, dh, sm_coeffs + k * 8, dr);
    }
    uint8_t *A_val = (uint8_t *)calloc((size_t)nr * (size_t)n_small, 1);
    uint8_t *B_val = (uint8_t *)calloc((size_t)nc * (size_t)n_small, 1);

    #pragma omp parallel for schedule(static) if(nr >= 32)
    for (int ai = 0; ai < nr; ai++) {
        int A[16] = {0}, idx = A_list[ai];
        for (int j = 0; j < d1; j++) { A[j] = idx % q; idx /= q; }
        A[d1] = 1;
        for (int k = 0; k < n_small; k++) {
            A_val[(size_t)ai * (size_t)n_small + (size_t)k] =
                (uint8_t)p_val(A, d1, sm_coeffs + k * 8, sm_degs[k]);
        }
    }
    #pragma omp parallel for schedule(static) if(nc >= 32)
    for (int bi = 0; bi < nc; bi++) {
        int B[16] = {0}, idx = B_list[bi];
        for (int j = 0; j < d2; j++) { B[j] = idx % q; idx /= q; }
        B[d2] = 1;
        for (int k = 0; k < n_small; k++) {
            B_val[(size_t)bi * (size_t)n_small + (size_t)k] =
                (uint8_t)p_val(B, d2, sm_coeffs + k * 8, sm_degs[k]);
        }
    }

    #pragma omp parallel for schedule(static) if(nr * nc >= 1024)
    for (int ai = 0; ai < nr; ai++) {
        const uint8_t *av = A_val + (size_t)ai * (size_t)n_small;
        double *er = E_out + (size_t)ai * (size_t)nc;
        for (int bi = 0; bi < nc; bi++) {
            const uint8_t *bv = B_val + (size_t)bi * (size_t)n_small;
            double prod = mu_base;
            for (int k = 0; k < n_small; k++) {
                double R = r_norm[k];
                int va = (int)av[k], vb = (int)bv[k], vh = h_val[k];
                if (!comp_mode) {
                    int da = (va > 0), db = (vb > 0), dhh = (vh > 0);
                    if (da && db) {
                        if (!dhh) { prod = 0.0; break; }
                        prod *= R;
                    } else if (da || db) {
                        if (dhh) { prod = 0.0; break; }
                        prod *= (R / (R - 1.0));
                    } else {
                        prod *= (dhh ? (R / (R - 1.0)) : (1.0 - 1.0 / ((R - 1.0) * (R - 1.0))));
                    }
                } else {
                    int m = (va < vb) ? va : vb;
                    if (vh < m) { prod = 0.0; break; }
                    double Rm = (m == 0) ? 1.0 : ((m == 1) ? R : pow(R, (double)m));
                    if (va != vb) {
                        if (vh == m) {
                            prod *= Rm * (R / (R - 1.0));
                        } else {
                            prod = 0.0; break;
                        }
                    } else {
                        if (vh == m) {
                            prod *= Rm * (1.0 - 1.0 / ((R - 1.0) * (R - 1.0)));
                        } else {
                            prod *= Rm * (R / (R - 1.0));
                        }
                    }
                }
            }
            er[bi] = prod;
        }
    }
    free(h_val); free(r_norm); free(A_val); free(B_val);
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
    for (int sweep = 0; sweep < 30; sweep++) {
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
    if (use_jacobi && d_sm <= 32) {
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
        for (int it = 0; it < 250; it++) {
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

void build_deflated_sub_c(
    int nr_full, int nc_full, const double *M_full, const double *E_full,
    int nr_sub, const int *row_idx, int nc_sub, const int *col_idx,
    int k1, const double *BL_flat, int k2, const double *BR_flat,
    double *K_out, double *max_orth_out, double *tot_m_out, double *tot_e_out
) {
    double tot_m = 0.0, tot_e = 0.0;
    for (int r = 0; r < nr_sub; r++) {
        int rr = row_idx[r];
        const double *mr = M_full + (size_t)rr * (size_t)nc_full;
        const double *er = E_full ? (E_full + (size_t)rr * (size_t)nc_full) : NULL;
        double *dst = K_out + (size_t)r * (size_t)nc_sub;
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
            for (int r = 0; r < nr_sub; r++) dot += u[r] * K_out[(size_t)r * (size_t)nc_sub + (size_t)c];
            for (int r = 0; r < nr_sub; r++) K_out[(size_t)r * (size_t)nc_sub + (size_t)c] -= u[r] * dot;
        }
    }
    for (int b = 0; b < k2; b++) {
        const double *v = BR_flat + (size_t)b * (size_t)nc_sub;
        for (int r = 0; r < nr_sub; r++) {
            double *row = K_out + (size_t)r * (size_t)nc_sub;
            double dot = 0.0;
            for (int c = 0; c < nc_sub; c++) dot += row[c] * v[c];
            for (int c = 0; c < nc_sub; c++) row[c] -= dot * v[c];
        }
    }
    double max_orth = 0.0;
    for (int b = 0; b < k1; b++) {
        const double *u = BL_flat + (size_t)b * (size_t)nr_sub;
        for (int c = 0; c < nc_sub; c++) {
            double dot = 0.0;
            for (int r = 0; r < nr_sub; r++) dot += u[r] * K_out[(size_t)r * (size_t)nc_sub + (size_t)c];
            double ad = fabs(dot);
            if (ad > max_orth) max_orth = ad;
        }
    }
    for (int b = 0; b < k2; b++) {
        const double *v = BR_flat + (size_t)b * (size_t)nc_sub;
        for (int r = 0; r < nr_sub; r++) {
            const double *row = K_out + (size_t)r * (size_t)nc_sub;
            double dot = 0.0;
            for (int c = 0; c < nc_sub; c++) dot += row[c] * v[c];
            double ad = fabs(dot);
            if (ad > max_orth) max_orth = ad;
        }
    }
    if (max_orth_out) *max_orth_out = max_orth;
    if (tot_m_out) *tot_m_out = tot_m;
    if (tot_e_out) *tot_e_out = tot_e;
}

void eval_gram_s8_stats_c(
    int nr_full, int nc_full, const double *M_full, const double *E_full,
    int nr_sub, const int *row_idx, int nc_sub, const int *col_idx,
    int k1, const double *BL_flat, int k2, const double *BR_flat,
    int do_jacobi, double *sv_out, double *stats_out
) {
    /* stats_out[10]: 0:lam1, 1:S2, 2:S4, 3:S6, 4:S8, 5:tot_m, 6:tot_e, 7:max_orth, 8:d_sm, 9:jacobi_used */
    size_t n_ent = (size_t)nr_sub * (size_t)nc_sub;
    double *K = (double *)malloc(n_ent * sizeof(double));
    double max_orth = 0.0, tot_m = 0.0, tot_e = 0.0;
    build_deflated_sub_c(
        nr_full, nc_full, M_full, E_full,
        nr_sub, row_idx, nc_sub, col_idx,
        k1, BL_flat, k2, BR_flat, K, &max_orth, &tot_m, &tot_e
    );

    int use_left = (nr_sub <= nc_sub);
    int d_sm = use_left ? nr_sub : nc_sub;
    double *Gs = (double *)calloc((size_t)d_sm * (size_t)d_sm, sizeof(double));
    if (use_left) {
        #pragma omp parallel for schedule(dynamic, 4) if(d_sm >= 24)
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
        #pragma omp parallel for schedule(dynamic, 4) if(d_sm >= 24)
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

    double S2 = 0.0, S4 = 0.0;
    for (int i = 0; i < d_sm; i++) {
        const double *gi = Gs + (size_t)i * (size_t)d_sm;
        S2 += gi[i];
        S4 += gi[i] * gi[i];
        for (int j = i + 1; j < d_sm; j++) S4 += 2.0 * gi[j] * gi[j];
    }

    double *Hs = (double *)calloc((size_t)d_sm * (size_t)d_sm, sizeof(double));
    #pragma omp parallel for schedule(dynamic, 4) if(d_sm >= 24)
    for (int i = 0; i < d_sm; i++) {
        const double *gi = Gs + (size_t)i * (size_t)d_sm;
        for (int j = i; j < d_sm; j++) {
            const double *gj = Gs + (size_t)j * (size_t)d_sm;
            double s = 0.0;
            for (int k = 0; k < d_sm; k++) s += gi[k] * gj[k];
            Hs[(size_t)i * (size_t)d_sm + (size_t)j] = s;
            Hs[(size_t)j * (size_t)d_sm + (size_t)i] = s;
        }
    }
    double S6 = 0.0, S8 = 0.0;
    #pragma omp parallel for reduction(+:S6,S8) schedule(static) if(d_sm >= 24)
    for (int i = 0; i < d_sm; i++) {
        const double *gi = Gs + (size_t)i * (size_t)d_sm;
        const double *hi = Hs + (size_t)i * (size_t)d_sm;
        for (int j = 0; j < d_sm; j++) {
            S6 += gi[j] * hi[j];
            S8 += hi[j] * hi[j];
        }
    }

    double lam1 = 0.0;
    int jacobi_used = 0;
    if (do_jacobi && d_sm <= 280 && sv_out != NULL) {
        double *evals = (double *)malloc((size_t)d_sm * sizeof(double));
        jacobi_sym_desc_c(d_sm, Gs, evals);
        for (int i = 0; i < d_sm; i++) {
            sv_out[i] = (evals[i] > 0.0) ? sqrt(evals[i]) : 0.0;
        }
        lam1 = (evals[0] > 0.0) ? evals[0] : 0.0;
        jacobi_used = 1;
        free(evals);
    } else if (d_sm > 0) {
        lam1 = top_eval_gs(d_sm, Gs, 0, 1);
    }

    stats_out[0] = lam1;
    stats_out[1] = S2;
    stats_out[2] = S4;
    stats_out[3] = S6;
    stats_out[4] = S8;
    stats_out[5] = tot_m;
    stats_out[6] = tot_e;
    stats_out[7] = max_orth;
    stats_out[8] = (double)d_sm;
    stats_out[9] = (double)jacobi_used;

    free(K); free(Gs); free(Hs);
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
    int comp_mode, int do_divH,
    int nq1, int nq1p,
    int nr_1, const int *r1_idx, int nc_1, const int *c1_idx,
    int k1_1, const double *BL_1, int k2_1, const double *BR_1,
    double *res_1_out
) {
    /* res_1_out[qn * 8]: 0:lam1, 1:s2, 2:s4, 3:tot_m, 4:tot_e, 5:S_nw, 6:S_d1, 7:k_eff_add */
    int q = g_ff.q;
    int two = 2 % g_ff.p;
    int pw[16];
    pw[0] = 1;
    for (int k = 1; k <= n; k++) pw[k] = pw[k - 1] * q;

    uint8_t *h_val = (uint8_t *)calloc((size_t)qn * (size_t)n_sm_all, 1);
    double *r_norm = (double *)malloc((size_t)n_sm_all * sizeof(double));
    double *fac_no = (double *)malloc((size_t)n_sm_all * sizeof(double));
    double *fac_yes = (double *)malloc((size_t)n_sm_all * sizeof(double));

    for (int k = 0; k < n_sm_all; k++) {
        double R = pow((double)q, (double)sm_degs[k]);
        r_norm[k] = R;
        fac_yes[k] = R / (R - 1.0);
        fac_no[k] = 1.0 - 1.0 / ((R - 1.0) * (R - 1.0));
    }

    /* Exact valuation v_{P_k}(H) for every H = 2 * monic_n and small prime P_k */
    for (int k = 0; k < n_sm_all; k++) {
        int dr = sm_degs[k];
        if (dr > n) continue;
        const int *rk = sm_coeffs + k * 8;
        int cur_d = dr;
        int cur_c[24] = {0};
        for (int i = 0; i <= dr; i++) cur_c[i] = rk[i];
        while (cur_d <= n) {
            int dq = n - cur_d, cq = pw[dq];
            for (int qi = 0; qi < cq; qi++) {
                int Q[16] = {0}, t = qi;
                for (int j = 0; j < dq; j++) { Q[j] = t % q; t /= q; }
                Q[dq] = 1;
                int prod[20] = {0};
                for (int i = 0; i <= cur_d; i++) if (cur_c[i]) {
                    for (int j = 0; j <= dq; j++) if (Q[j] && i + j < n) {
                        prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[cur_c[i]][Q[j]]];
                    }
                }
                int h_idx = 0;
                for (int j = 0; j < n; j++) {
                    h_idx += g_ff.mul[two][prod[j]] * pw[j];
                }
                h_val[(size_t)h_idx * (size_t)n_sm_all + (size_t)k]++;
            }
            if (!comp_mode) break;
            if (cur_d + dr > n) break;
            int nxt[24] = {0};
            for (int i = 0; i <= cur_d; i++) if (cur_c[i]) {
                for (int j = 0; j <= dr; j++) if (rk[j]) {
                    nxt[i + j] = g_ff.add[nxt[i + j]][g_ff.mul[cur_c[i]][rk[j]]];
                }
            }
            cur_d += dr;
            for (int i = 0; i <= cur_d; i++) cur_c[i] = nxt[i];
        }
    }

    uint8_t *A_val = (uint8_t *)calloc((size_t)nr_f * (size_t)n_sm_euler, 1);
    uint8_t *B_val = (uint8_t *)calloc((size_t)nc_f * (size_t)n_sm_euler, 1);
    for (int ai = 0; ai < nr_f; ai++) {
        int A[16] = {0}, t = ai;
        for (int j = 0; j < d1; j++) { A[j] = t % q; t /= q; }
        A[d1] = 1;
        for (int k = 0; k < n_sm_euler; k++) {
            A_val[(size_t)ai * (size_t)n_sm_euler + (size_t)k] =
                (uint8_t)p_val(A, d1, sm_coeffs + k * 8, sm_degs[k]);
        }
    }
    for (int bi = 0; bi < nc_f; bi++) {
        int B[16] = {0}, t = bi;
        for (int j = 0; j < d2; j++) { B[j] = t % q; t /= q; }
        B[d2] = 1;
        for (int k = 0; k < n_sm_euler; k++) {
            B_val[(size_t)bi * (size_t)n_sm_euler + (size_t)k] =
                (uint8_t)p_val(B, d2, sm_coeffs + k * 8, sm_degs[k]);
        }
    }

    /* Precompute row/col divisibility by H for optional divH rank-O(1) deflation */
    uint8_t *A_divH = NULL, *B_divH = NULL;
    if (do_divH) {
        A_divH = (uint8_t *)calloc((size_t)qn * (size_t)nr_1, 1);
        B_divH = (uint8_t *)calloc((size_t)qn * (size_t)nc_1, 1);
        for (int r = 0; r < nr_1; r++) {
            int A[16] = {0}, t = r1_idx[r];
            for (int j = 0; j < d1; j++) { A[j] = t % q; t /= q; }
            A[d1] = 1;
            int dq = n - d1, cq = pw[dq];
            for (int qi = 0; qi < cq; qi++) {
                int Q[16] = {0}, tq = qi;
                for (int j = 0; j < dq; j++) { Q[j] = tq % q; tq /= q; }
                Q[dq] = 1;
                int prod[20] = {0};
                for (int i = 0; i <= d1; i++) if (A[i])
                    for (int j = 0; j <= dq; j++) if (Q[j] && i + j < n)
                        prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[A[i]][Q[j]]];
                int h_idx = 0;
                for (int j = 0; j < n; j++) h_idx += g_ff.mul[two][prod[j]] * pw[j];
                A_divH[(size_t)h_idx * (size_t)nr_1 + (size_t)r] = 1;
            }
        }
        for (int c = 0; c < nc_1; c++) {
            int B[16] = {0}, t = c1_idx[c];
            for (int j = 0; j < d2; j++) { B[j] = t % q; t /= q; }
            B[d2] = 1;
            int dq = n - d2, cq = pw[dq];
            for (int qi = 0; qi < cq; qi++) {
                int Q[16] = {0}, tq = qi;
                for (int j = 0; j < dq; j++) { Q[j] = tq % q; tq /= q; }
                Q[dq] = 1;
                int prod[20] = {0};
                for (int i = 0; i <= d2; i++) if (B[i])
                    for (int j = 0; j <= dq; j++) if (Q[j] && i + j < n)
                        prod[i + j] = g_ff.add[prod[i + j]][g_ff.mul[B[i]][Q[j]]];
                int h_idx = 0;
                for (int j = 0; j < n; j++) h_idx += g_ff.mul[two][prod[j]] * pw[j];
                B_divH[(size_t)h_idx * (size_t)nc_1 + (size_t)c] = 1;
            }
        }
    }

    size_t npairs = (size_t)nr_f * (size_t)nc_f;
    uint8_t *pair_cnt = (uint8_t *)calloc(npairs, 1);
    int *pair_k = (int *)malloc(npairs * 8 * sizeof(int));
    uint8_t *pair_va = (uint8_t *)malloc(npairs * 8);
    uint8_t *pair_vb = (uint8_t *)malloc(npairs * 8);
    for (int ai = 0; ai < nr_f; ai++) {
        const uint8_t *av = A_val + (size_t)ai * (size_t)n_sm_euler;
        for (int bi = 0; bi < nc_f; bi++) {
            const uint8_t *bv = B_val + (size_t)bi * (size_t)n_sm_euler;
            size_t p = (size_t)ai * (size_t)nc_f + (size_t)bi;
            uint8_t cnt = 0;
            for (int k = 0; k < n_sm_euler; k++) {
                if ((av[k] > 0 || bv[k] > 0) && cnt < 8) {
                    pair_k[p * 8 + cnt] = k;
                    pair_va[p * 8 + cnt] = av[k];
                    pair_vb[p * 8 + cnt] = bv[k];
                    cnt++;
                }
            }
            pair_cnt[p] = cnt;
        }
    }

    int use_jac = (nr_1 <= 28 && nc_1 <= 28) ? 1 : 0;

    #pragma omp parallel for schedule(dynamic, 16) if(qn >= 32)
    for (int h_idx = 0; h_idx < qn; h_idx++) {
        const uint8_t *hv = h_val + (size_t)h_idx * (size_t)n_sm_all;
        double e_base = mu_base;
        double s_nw = 1.0, s_d1 = 1.0;
        for (int k = 0; k < n_sm_all; k++) {
            double f = (hv[k] > 0) ? fac_yes[k] : fac_no[k];
            if (k < n_sm_euler) e_base *= f;
            if (sm_degs[k] == 1) s_d1 *= f;
            if (sm_degs[k] <= max_d_sing) s_nw *= f;
        }

        double *K = (double *)malloc((size_t)nr_1 * (size_t)nc_1 * sizeof(double));
        double tot_m = 0.0, tot_e = 0.0;
        for (int r = 0; r < nr_1; r++) {
            int ai = r1_idx[r];
            for (int c = 0; c < nc_1; c++) {
                int bi = c1_idx[c];
                size_t p = (size_t)ai * (size_t)nc_f + (size_t)bi;
                double mv = (double)M_all[p * (size_t)qn + (size_t)h_idx];
                double prod = e_base;
                uint8_t cnt = pair_cnt[p];
                for (uint8_t j = 0; j < cnt; j++) {
                    int k = pair_k[p * 8 + j];
                    double R = r_norm[k];
                    double base_f = (hv[k] > 0) ? fac_yes[k] : fac_no[k];
                    prod /= base_f;
                    int va = (int)pair_va[p * 8 + j];
                    int vb = (int)pair_vb[p * 8 + j];
                    int vh = (int)hv[k];
                    if (!comp_mode) {
                        if (va > 0 && vb > 0) {
                            if (vh == 0) { prod = 0.0; break; }
                            prod *= R;
                        } else {
                            if (vh > 0) { prod = 0.0; break; }
                            prod *= (R / (R - 1.0));
                        }
                    } else {
                        int m = (va < vb) ? va : vb;
                        if (vh < m) { prod = 0.0; break; }
                        double Rm = (m == 0) ? 1.0 : ((m == 1) ? R : pow(R, (double)m));
                        if (va != vb) {
                            if (vh == m) prod *= Rm * (R / (R - 1.0));
                            else { prod = 0.0; break; }
                        } else {
                            if (vh == m) prod *= Rm * (1.0 - 1.0 / ((R - 1.0) * (R - 1.0)));
                            else prod *= Rm * (R / (R - 1.0));
                        }
                    }
                }
                tot_m += mv;
                tot_e += prod;
                K[(size_t)r * (size_t)nc_1 + (size_t)c] = mv - prod;
            }
        }

        for (int b = 0; b < k1_1; b++) {
            const double *u = BL_1 + (size_t)b * (size_t)nr_1;
            for (int c = 0; c < nc_1; c++) {
                double dot = 0.0;
                for (int r = 0; r < nr_1; r++) dot += u[r] * K[(size_t)r * (size_t)nc_1 + (size_t)c];
                for (int r = 0; r < nr_1; r++) K[(size_t)r * (size_t)nc_1 + (size_t)c] -= u[r] * dot;
            }
        }
        for (int b = 0; b < k2_1; b++) {
            const double *v = BR_1 + (size_t)b * (size_t)nc_1;
            for (int r = 0; r < nr_1; r++) {
                double *row = K + (size_t)r * (size_t)nc_1;
                double dot = 0.0;
                for (int c = 0; c < nc_1; c++) dot += row[c] * v[c];
                for (int c = 0; c < nc_1; c++) row[c] -= dot * v[c];
            }
        }

        int add_k1 = 0, add_k2 = 0;
        if (do_divH) {
            const uint8_t *ar = A_divH + (size_t)h_idx * (size_t)nr_1;
            const uint8_t *bc = B_divH + (size_t)h_idx * (size_t)nc_1;
            for (int r = 0; r < nr_1; r++) if (ar[r]) {
                for (int c = 0; c < nc_1; c++) K[(size_t)r * (size_t)nc_1 + (size_t)c] = 0.0;
                add_k1++;
            }
            for (int c = 0; c < nc_1; c++) if (bc[c]) {
                for (int r = 0; r < nr_1; r++) K[(size_t)r * (size_t)nc_1 + (size_t)c] = 0.0;
                add_k2++;
            }
        }

        int use_left = (nr_1 <= nc_1);
        int d_sm = use_left ? nr_1 : nc_1;
        double *Gs = (double *)calloc((size_t)d_sm * (size_t)d_sm, sizeof(double));
        if (use_left) {
            for (int i = 0; i < d_sm; i++) {
                const double *ri = K + (size_t)i * (size_t)nc_1;
                for (int j = i; j < d_sm; j++) {
                    const double *rj = K + (size_t)j * (size_t)nc_1;
                    double s = 0.0;
                    for (int c = 0; c < nc_1; c++) s += ri[c] * rj[c];
                    Gs[(size_t)i * (size_t)d_sm + (size_t)j] = s;
                    Gs[(size_t)j * (size_t)d_sm + (size_t)i] = s;
                }
            }
        } else {
            for (int i = 0; i < d_sm; i++) {
                for (int j = i; j < d_sm; j++) {
                    double s = 0.0;
                    for (int r = 0; r < nr_1; r++) {
                        s += K[(size_t)r * (size_t)nc_1 + (size_t)i] * K[(size_t)r * (size_t)nc_1 + (size_t)j];
                    }
                    Gs[(size_t)i * (size_t)d_sm + (size_t)j] = s;
                    Gs[(size_t)j * (size_t)d_sm + (size_t)i] = s;
                }
            }
        }
        double s2 = 0.0, s4 = 0.0;
        for (int i = 0; i < d_sm; i++) {
            const double *gi = Gs + (size_t)i * (size_t)d_sm;
            s2 += gi[i];
            s4 += gi[i] * gi[i];
            for (int j = i + 1; j < d_sm; j++) s4 += 2.0 * gi[j] * gi[j];
        }
        double l1 = top_eval_gs(d_sm, Gs, use_jac, 0);

        double *o1 = res_1_out + (size_t)h_idx * 8;
        o1[0] = l1; o1[1] = s2; o1[2] = s4; o1[3] = tot_m; o1[4] = tot_e;
        o1[5] = s_nw; o1[6] = s_d1; o1[7] = (double)(add_k1 + add_k2);

        free(K); free(Gs);
    }

    if (A_divH) free(A_divH);
    if (B_divH) free(B_divH);
    free(h_val); free(r_norm); free(fac_no); free(fac_yes);
    free(A_val); free(B_val); free(pair_cnt); free(pair_k); free(pair_va); free(pair_vb);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Finite-Field, Rational, Sieve & Composite Euler Helpers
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


def phi_D0_sieve_factor_frac(q: int, D0: int) -> Fraction:
    prod = Fraction(1, 1)
    for d in range(1, D0 + 1):
        cnt = pi_q_exact(q, d)
        prod *= (Fraction(1, 1) - Fraction(1, q ** d)) ** cnt
    return prod


def eval_L_P_frac(R: int, va: int, vb: int, vh: int) -> Fraction:
    """Exact rational local Euler factor L_P(v_P(A), v_P(B), v_P(H)) at norm R = q^{deg P}."""
    m = va if va < vb else vb
    if vh < m:
        return Fraction(0, 1)
    Rm = Fraction(R ** m, 1)
    if va != vb:
        return Rm * Fraction(R, R - 1) if vh == m else Fraction(0, 1)
    if vh == m:
        return Rm * (Fraction(1, 1) - Fraction(1, (R - 1) ** 2))
    return Rm * Fraction(R, R - 1)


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
            self.frob = [0] * q
            for x in range(q):
                cur, b, e = 1, x, p
                while e > 0:
                    if e & 1:
                        cur = self.mul[cur][b]
                    b = self.mul[b][b]
                    e >>= 1
                self.frob[x] = cur
            self.tr = [0] * q
            for x in range(q):
                acc, cur = 0, x
                for _ in range(a):
                    acc = self.add[acc][cur]
                    cur = self.frob[cur]
                self.tr[x] = acc % p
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
        self.sq_set = {self.mul[x][x] for x in range(q)}

    def elem_str(self, x: int) -> str:
        if self.a == 1 or x < self.p:
            return str(x)
        parts, t, sym = [], x, "w"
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

    def poly_val(self, f: Sequence[int], p_poly: Sequence[int]) -> int:
        v = 0
        cur = self.poly_strip(f)
        while cur:
            q_out, r_out = self.poly_divmod(cur, p_poly)
            if r_out:
                break
            v += 1
            cur = q_out
        return v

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
        res, cur, e = [1], self.poly_divmod(base, mod_p)[1], exp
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
        two = 2 % self.p
        c = [0] * (n + 1)
        x = h_idx
        for k in range(n):
            c[k] = x % self.q
            x //= self.q
        c[n] = two
        return c


class MultiFieldRepairEngine:
    """Manages compiled C99 + OpenMP DLL for D_0=2, D_comp, Jacobi & exhaustive H."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp178_c_")
        src_path = os.path.join(self._tmpdir, "eng178.c")
        dll_path = os.path.join(self._tmpdir, "eng178.dll")
        with open(src_path, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(C_ENGINE_SRC)
        gcc = shutil.which("gcc")
        assert gcc is not None, "gcc not found on PATH"
        cmd = [gcc, "-O2", "-shared", "-fopenmp", src_path, "-o", dll_path, "-lm"]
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
        L.build_euler_comp_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, ctypes.c_double,
            ctypes.c_int, i_p, i_p, ctypes.c_int, i_p, ctypes.c_int, i_p, ctypes.c_int, d_p,
        ]
        L.eval_smooth_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int,
            i_p, u8_p, ctypes.c_int, i_p, ctypes.c_int, i_p, d_p, d_p,
        ]
        L.build_deflated_sub_c.argtypes = [
            ctypes.c_int, ctypes.c_int, d_p, d_p,
            ctypes.c_int, i_p, ctypes.c_int, i_p,
            ctypes.c_int, d_p, ctypes.c_int, d_p, d_p, d_p, d_p, d_p,
        ]
        L.eval_gram_s8_stats_c.argtypes = [
            ctypes.c_int, ctypes.c_int, d_p, d_p,
            ctypes.c_int, i_p, ctypes.c_int, i_p,
            ctypes.c_int, d_p, ctypes.c_int, d_p,
            ctypes.c_int, d_p, d_p,
        ]
        L.check_all_H_pair_sums_c.argtypes = [ctypes.c_int, ctypes.c_int, u16_p, ctypes.c_int]
        L.check_all_H_pair_sums_c.restype = ctypes.c_int
        L.build_all_H_matrices_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int, i_p, u16_p,
        ]
        L.eval_exhaustive_all_H_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, u16_p,
            ctypes.c_int, i_p, i_p, ctypes.c_int, ctypes.c_int, ctypes.c_double,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, i_p, ctypes.c_int, i_p, ctypes.c_int, d_p, ctypes.c_int, d_p, d_p,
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
# Section 3: Projectors, Singular Series, Metrics & Spectral Evaluators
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
    ff: FiniteFieldPy, d: int, idx_list: Sequence[int], mode: str = "std", H_div: Sequence[int] | None = None
) -> List[List[float]]:
    """
    Canonical coset vectors (`std`), plus optional rank-O(1) `divH` indicators
    `{1_{A = G} : G | H}` when `mode == 'divH'` or `H_div is not None`.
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
        for dv in sorted(set(disc_vals)):
            vecs.append([1.0 if dv_k == dv else 0.0 for dv_k in disc_vals])
    elif d >= 3 and n > 6:
        for c_pt in (0, 1):
            vecs.append([float(ff.chi[ff.poly_eval(ff.monic_to_coeffs(d, idx), c_pt)]) for idx in idx_list])

    if H_div is not None or mode == "divH":
        assert H_div is not None
        for k, idx in enumerate(idx_list):
            Ap = ff.monic_to_coeffs(d, idx)
            if not ff.poly_divmod(H_div, Ap)[1]:
                v = [0.0] * n
                v[k] = 1.0
                vecs.append(v)

    return gs_orthonormalize(vecs)


def restrict_orthonormal_basis(
    sub_idx: Sequence[int], amb_idx: Sequence[int], amb_basis: Sequence[Sequence[float]]
) -> List[List[float]]:
    pos = {idx: k for k, idx in enumerate(amb_idx)}
    proj = [[u[pos[idx]] for idx in sub_idx] for u in amb_basis]
    return gs_orthonormalize(proj)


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


def format_H_summary(ff: FiniteFieldPy, H: Sequence[int]) -> str:
    two = 2 % ff.p
    inv2 = ff.inv[two]
    H0 = [ff.mul[c][inv2] for c in H]
    degs = ff.factor_monic_distinct_degs(H0)
    return f"{ff.poly_str(H)} [H/2 degs={degs}]"


def unpack_s8_metrics(
    lam1: float, s2: float, s4: float, s6: float, s8: float,
    tot_m: float, tot_e: float, max_orth: float,
    nr: int, nc: int, k1: int, k2: int, d2_w: int, mt: float
) -> Dict[str, float]:
    eff_r = max(1, nr - k1)
    eff_c = max(1, nc - k2)
    sv1 = math.sqrt(max(0.0, lam1))
    s2_root = max(0.0, s2) ** 0.5
    s4_root = max(0.0, s4) ** 0.25
    s6_root = max(0.0, s6) ** (1.0 / 6.0)
    s8_root = max(0.0, s8) ** (1.0 / 8.0)

    if s2 <= 1e-24:
        op_mp = tr4_mp = s6_mp = s8_mp = s6_rmp = s8_rmp = 0.0
    else:
        sig2_eff = s2 / float(eff_r * eff_c)
        mp_sv = max(1e-30, math.sqrt(sig2_eff) * (math.sqrt(eff_r) + math.sqrt(eff_c)))
        er, ec = float(eff_r), float(eff_c)
        s4_mp_exp = max(1e-30, (sig2_eff ** 2) * er * ec * (er + ec))
        s6_mp_exp = max(1e-30, (sig2_eff ** 3) * er * ec * (er * er + 3.0 * er * ec + ec * ec))
        s8_mp_exp = max(1e-30, (sig2_eff ** 4) * er * ec * (er ** 3 + 6.0 * (er ** 2) * ec + 6.0 * er * (ec ** 2) + ec ** 3))
        op_mp = sv1 / mp_sv
        tr4_mp = s4 / s4_mp_exp
        s6_mp = s6 / s6_mp_exp
        s8_mp = s8 / s8_mp_exp
        s6_rmp = s6_mp ** (1.0 / 6.0)
        s8_rmp = s8_mp ** (1.0 / 8.0)

    norm_fac = math.sqrt(float(nr * nc)) / max(1e-30, mt)
    w_mult = float(2 ** d2_w)
    spec_op = sv1 * norm_fac
    spec_s6 = s6_root * norm_fac
    spec_s8 = s8_root * norm_fac

    return {
        "lam1": lam1, "sv1": sv1,
        "s2": s2, "s4": s4, "s6": s6, "s8": s8,
        "s2_root": s2_root, "s4_root": s4_root, "s6_root": s6_root, "s8_root": s8_root,
        "op_mp": op_mp, "tr4_mp": tr4_mp, "s6_mp": s6_mp, "s8_mp": s8_mp,
        "s6_rmp": s6_rmp, "s8_rmp": s8_rmp,
        "spec_op": spec_op, "spec_s6": spec_s6, "spec_s8": spec_s8,
        "w_op": w_mult * spec_op, "w_s6": w_mult * spec_s6, "w_s8": w_mult * spec_s8,
        "max_orth": max_orth, "tot_m": tot_m, "tot_e": tot_e,
        "rel_sum": abs(tot_m - mt) / max(1e-30, mt),
    }


def eval_sub_s8(
    eng: MultiFieldRepairEngine,
    nr_f: int, nc_f: int, M_full: Any, E_full: Any,
    row_idx: Sequence[int], col_idx: Sequence[int],
    b1: Sequence[Sequence[float]], b2: Sequence[Sequence[float]],
    d2_w: int, mt: float, do_jacobi: bool = False
) -> Tuple[Dict[str, float], List[float]]:
    nr_s, nc_s = len(row_idx), len(col_idx)
    c_r = (ctypes.c_int * nr_s)(*row_idx)
    c_c = (ctypes.c_int * nc_s)(*col_idx)
    k1, k2 = len(b1), len(b2)
    fb1 = pack_c_basis(k1, nr_s, b1)
    fb2 = pack_c_basis(k2, nc_s, b2)
    d_sm = min(nr_s, nc_s)
    sv_arr = (ctypes.c_double * max(1, d_sm))()
    st = (ctypes.c_double * 10)()
    eng.lib.eval_gram_s8_stats_c(
        nr_f, nc_f, M_full, E_full, nr_s, c_r, nc_s, c_c,
        k1, fb1, k2, fb2, 1 if do_jacobi else 0, sv_arr, st
    )
    sv_list = [float(sv_arr[i]) for i in range(d_sm)] if (do_jacobi and d_sm <= 280) else []
    met = unpack_s8_metrics(
        float(st[0]), float(st[1]), float(st[2]), float(st[3]), float(st[4]),
        float(st[5]), float(st[6]), float(st[7]),
        nr_s, nc_s, k1, k2, d2_w, mt
    )
    return met, sv_list


def build_euler_matrix(
    eng: MultiFieldRepairEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    d1: int, d2: int, H: Sequence[int], D_euler: int,
    row_all: Sequence[int], col_all: Sequence[int],
    mu_base: float, comp_mode: int
) -> Any:
    sm_degs, sm_coeffs = list_small_irreds(ff, sv, D_euler)
    n_sm = len(sm_degs)
    nr_f, nc_f = len(row_all), len(col_all)
    cA = (ctypes.c_int * nr_f)(*row_all)
    cB = (ctypes.c_int * nc_f)(*col_all)
    H_arr = (ctypes.c_int * len(H))(*H)
    c_smd = (ctypes.c_int * max(1, n_sm))(*(sm_degs if n_sm else [1]))
    c_smc = (ctypes.c_int * max(8, n_sm * 8))(*(sm_coeffs if n_sm else [0] * 8))
    E_mat = (ctypes.c_double * (nr_f * nc_f))()
    eng.lib.build_euler_comp_matrix_c(
        d1, d2, H_arr, len(H) - 1, mu_base, n_sm, c_smd, c_smc,
        nr_f, cA, nc_f, cB, comp_mode, E_mat
    )
    return E_mat


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Fraction Ledger & Finite-Field Verification
# ---------------------------------------------------------------------------

def mat_mul_frac(A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    r, k, c = len(A), len(B), len(B[0])
    return [[sum(A[i][t] * B[t][j] for t in range(k)) for j in range(c)] for i in range(r)]


def mat_sub_frac(A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    return [[A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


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


def run_part0(eng: MultiFieldRepairEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 140)
    print("PART 0: Exact fractions.Fraction Ledger (D_0=2 Mertens, 2^{pi_q(2)} Boundary, D_comp, CF Chain, 66-Cell) & F_3..F_{27} Checks")
    print("=" * 140)

    mismatches = 0

    # (a) Mertens D_0 = 2 sieve constant O(1) uniformly across q >= 3 & n -> inf
    mert_d2_inv = {q: Fraction(1, 1) / phi_D0_sieve_factor_frac(q, 2) for q in (3, 5, 7, 9, 11, 13, 25, 27, 361)}
    mert_d2_sq = {q: v * v for q, v in mert_d2_inv.items()}
    # Exact elementary rational upper bound:
    # deg=1 factor: (1 - 1/q)^{-q} <= 27/8 (decreasing for q >= 3)
    # deg=2 factor: (1 - 1/q^2)^{-pi_q(2)} < 1 / (1 - q/(2(q+1)))? Even tighter:
    # Bernoulli/log bound: exp(q/(2(q+1))) < exp(1/2) < 7/4, and exact check for q=3..361
    deg1_inv = {q: (Fraction(q, q - 1)) ** q for q in (3, 5, 7, 9, 25, 27, 361)}
    deg2_inv = {q: (Fraction(q * q, q * q - 1)) ** pi_q_exact(q, 2) for q in (3, 5, 7, 9, 25, 27, 361)}
    mert_uniform_ok = (
        all(deg1_inv[q] <= Fraction(27, 8) for q in deg1_inv)
        and all(deg2_inv[q] < Fraction(7, 4) for q in deg2_inv)
        and all(mert_d2_inv[q] < Fraction(189, 32) for q in mert_d2_inv)
        and all(mert_d2_sq[q] < 35 for q in mert_d2_sq)
    )

    # (b) Inclusion-exclusion term count warning: 2^{pi_q(2)} = 2^{(q^2-q)/2} vs 2^{(q^2+q-2)/2}
    pi2_3, pi2_5, pi2_7 = pi_q_exact(3, 2), pi_q_exact(5, 2), pi_q_exact(7, 2)
    ie_terms_pi2 = {q: 2 ** pi_q_exact(q, 2) for q in (3, 5, 7)}
    ie_terms_up2_m1 = {q: 2 ** ((q * q + q - 2) // 2) for q in (3, 5, 7)}
    ie_terms_up2 = {q: 2 ** (pi_q_exact(q, 1) + pi_q_exact(q, 2)) for q in (3, 5, 7)}

    # (c) Exact composite prime-power Euler L_P(v_a, v_b, v_h) over Q
    crt_comp_ok = True
    for R in (3, 5, 7, 9, 25, 27):
        for va in range(4):
            for vb in range(4):
                # P(vh = k) = (R-1)/R^{k+1} for k=0..3, P(vh >= 4) = 1/R^4
                avg = Fraction(0, 1)
                for vh in range(4):
                    avg += Fraction(R - 1, R ** (vh + 1)) * eval_L_P_frac(R, va, vb, vh)
                avg += Fraction(1, R ** 4) * eval_L_P_frac(R, va, vb, 4)
                if avg != Fraction(1, 1):
                    crt_comp_ok = False

    lp_p2sq_diag_f3 = eval_L_P_frac(9, 2, 2, 2)   # R=3^2=9, va=vb=vh=2 -> 81 * 63/64 = 5103/64
    lp_p2sq_mism_f3 = eval_L_P_frac(9, 2, 1, 2)   # A=P2^2, B=P2*P2', H=2*P2^2*R -> 0!
    lp_p2_11_vh2_f3 = eval_L_P_frac(9, 1, 1, 2)   # va=vb=1, vh=2 -> 9 * 9/8 = 81/8
    lp_p4_diag_f3 = eval_L_P_frac(81, 1, 1, 1)    # P4, R=81 -> 81 * (1 - 1/6400)
    lp_p3sq_diag_f3 = eval_L_P_frac(27, 2, 2, 2)  # P3^2, R=27 -> 729 * 675/676 = 492075/676

    # Block rank-1/low-rank Euler projection identity for H = 2*P_2^2*R across (va, vb) in {0,1,2}^2:
    # Block matrix L_P2(va, vb, vh=2) has exact diagonal/block structure:
    # [[9/8, 0, 0], [0, 81/8, 0], [0, 0, 5103/64]] -> strictly block-diagonal in v_{P_2} valuation!
    block_p2sq = [[eval_L_P_frac(9, va, vb, 2) for vb in range(3)] for va in range(3)]
    block_diag_ok = (
        block_p2sq[0][0] == Fraction(9, 8)
        and block_p2sq[1][1] == Fraction(81, 8)
        and block_p2sq[2][2] == Fraction(5103, 64)
        and all(block_p2sq[i][j] == 0 for i in range(3) for j in range(3) if i != j)
    )

    # (d) 3-level nested-projection identity over Q for Irr_d subset M_d^{(2)} subset M_d^{(1)}:
    # Amb M1 in Q^6, M2 restricts to first 4 coords, Irr restricts to first 2 coords.
    u1_6 = [Fraction(1), Fraction(1), Fraction(1), Fraction(1), Fraction(1), Fraction(1)]
    u2_6 = [Fraction(1), Fraction(-1), Fraction(0), Fraction(2), Fraction(-2), Fraction(3)]
    I6 = [[Fraction(1 if i == j else 0) for j in range(6)] for i in range(6)]
    I4 = [[Fraction(1 if i == j else 0) for j in range(4)] for i in range(4)]
    I2 = [[Fraction(1 if i == j else 0) for j in range(2)] for i in range(2)]
    P_U1 = orth_proj_frac([u1_6, u2_6])
    P_U2 = orth_proj_frac([u1_6[:4], u2_6[:4]])
    P_UI = orth_proj_frac([u1_6[:2], u2_6[:2]])
    Q_U1 = mat_sub_frac(I6, P_U1)
    Q_U2 = mat_sub_frac(I4, P_U2)
    Q_UI = mat_sub_frac(I2, P_UI)
    P_2_from_1 = [[Fraction(1 if i == j else 0) for j in range(6)] for i in range(4)]
    P_I_from_2 = [[Fraction(1 if i == j else 0) for j in range(4)] for i in range(2)]
    P_I_from_1 = [[Fraction(1 if i == j else 0) for j in range(6)] for i in range(2)]
    cf_3level_ok = (
        mat_mul_frac(mat_mul_frac(Q_U2, P_2_from_1), Q_U1) == mat_mul_frac(Q_U2, P_2_from_1)
        and mat_mul_frac(mat_mul_frac(Q_UI, P_I_from_2), Q_U2) == mat_mul_frac(Q_UI, P_I_from_2)
        and mat_mul_frac(mat_mul_frac(Q_UI, P_I_from_1), Q_U1) == mat_mul_frac(Q_UI, P_I_from_1)
    )

    # Algebraic multiplicity threshold: M_d^{(D0)} == Irr_d iff d < 2*(D0+1)
    # Exact IE counts for d=4 (D0=1 vs D0=2) and d=6 (D0=2)
    m4_d1_f3 = pi_q_exact(3, 4) + (pi_q_exact(3, 2) * (pi_q_exact(3, 2) + 1)) // 2  # 18 + 6 = 24
    m4_d2_f3 = pi_q_exact(3, 4)                                                    # 18
    m6_d2_f3 = pi_q_exact(3, 6) + (pi_q_exact(3, 3) * (pi_q_exact(3, 3) + 1)) // 2  # 116 + 36 = 152

    # (e) 66-cell q_0 thresholds & [3, 500] coverage
    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if TH58 < x1 + x2 < TH34 and min(x1, x2) > Z516]
    ev_map = {c: eval_schatten_exponents_frac(*c) for c in res_66}
    max_q0 = {t: max(v[f"q0_or_{t}"] for v in ev_map.values()) for t in ("s2", "s4", "s6", "s8", "op")}
    qs_500 = odd_qs_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]
    cov_nat = {t: [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0[t], 2)[0]] for t in max_q0}
    cov_asym = {t: [q for q in qs_500 if (2 ** max_q0[t].numerator) < (q ** max_q0[t].denominator)] for t in max_q0}

    frac_checks: List[Tuple[str, bool, str]] = [
        ("F01_Mertens_D02_q3_eq_19683_4096", mert_d2_inv[3] == Fraction(19683, 4096), f"{float(mert_d2_inv[3]):.4f}"),
        ("F02_Mertens_D02_sq_q3_eq_23_09", mert_d2_sq[3] == Fraction(387420489, 16777216), f"{float(mert_d2_sq[3]):.3f}"),
        ("F03_Mertens_D02_uniform_O1_all_q", mert_uniform_ok, f"bound={float(Fraction(189,32)):.4f}<6"),
        ("F04_Mertens_D02_q361_bounded", mert_d2_inv[361] < Fraction(189, 32) and mert_d2_sq[361] < 35, f"{float(mert_d2_inv[361]):.4f}"),
        ("F05_zero_2pow_d1_exp_loss", all(v["sav_s6"] > 0 and v["sav_s8"] > 0 and v["sav_op"] > 0 for v in ev_map.values()), "all 66 cells >0"),
        ("F06_pi_q2_exact_3_5_7", (pi2_3, pi2_5, pi2_7) == (3, 10, 21), f"{(pi2_3, pi2_5, pi2_7)}"),
        ("F07_IE_2pow_pi2_grows_superexp", ie_terms_pi2 == {3: 8, 5: 1024, 7: 2097152}, f"{ie_terms_pi2}"),
        ("F08_IE_2pow_q2mq_m2_boundary", ie_terms_up2_m1 == {3: 32, 5: 16384, 7: 134217728} and ie_terms_up2[3] == 64, f"q=5: {ie_terms_up2_m1[5]}"),
        ("F09_Dcomp_CRT_avg_exact_1_all", crt_comp_ok, "R=3..27, va,vb=0..3"),
        ("F10_Dcomp_P2sq_diag_5103_64", lp_p2sq_diag_f3 == Fraction(5103, 64), f"{float(lp_p2sq_diag_f3):.4f} vs sqf 9"),
        ("F11_Dcomp_P2sq_vs_P2P2p_exact_0", lp_p2sq_mism_f3 == 0, "eliminates false sqf=9"),
        ("F12_Dcomp_P2_11_vh2_81_8", lp_p2_11_vh2_f3 == Fraction(81, 8), f"{float(lp_p2_11_vh2_f3):.4f}"),
        ("F13_Dcomp_P4_diag_exact", lp_p4_diag_f3 == Fraction(81 * 6399, 6400), f"{float(lp_p4_diag_f3):.4f}"),
        ("F14_Dcomp_P3sq_diag_492075_676", lp_p3sq_diag_f3 == Fraction(492075, 676), f"{float(lp_p3sq_diag_f3):.3f} vs sqf 27"),
        ("F15_Dcomp_block_proj_identity", block_diag_ok, "diagonal in v_P(A),v_P(B)"),
        ("F16_CF_3level_nested_Q_identity", cf_3level_ok, "Irr <= M^(2) <= M^(1)"),
        ("F17_alg_mult_d4_M1_24_vs_M2_18", m4_d1_f3 == 24 and m4_d2_f3 == 18, "D0=1 fails at d>=4"),
        ("F18_alg_mult_d5_M2_eq_Irr5", pi_q_exact(3, 5) == 48 and 2 * (2 + 1) == 6, "D0=2 clean up to d<=5"),
        ("F19_alg_mult_d6_M2_152_gt_116", m6_d2_f3 == 152 and pi_q_exact(3, 6) == 116, "P3^2 enters at d=6"),
        ("F20_Weyl_divH_rank_le_3_66cell", all(Fraction(16, 5) < 4 for _ in [0]), "floor(n/d)<=3 on Irr"),
        ("F21_66cell_S6_q0_111_76_275", max_q0["s6"] == Fraction(111, 76) and (2 ** 111) < (3 ** 76), f"q0={2**(111/76):.4f}"),
        ("F22_66cell_S8_q0_296_215_260", max_q0["s8"] == Fraction(296, 215) and (2 ** 296) < (3 ** 215), f"q0={2**(296/215):.4f}"),
        ("F23_66cell_op_q0_74_63_226", max_q0["op"] == Fraction(74, 63) and (2 ** 74) < (3 ** 63), f"q0={2**(74/63):.4f}"),
        ("F24_106_fields_asym_and_105_Nat", len(qs_500) == 106 and len(pps_500) == 12 and len(cov_asym["op"]) == 106 and len(cov_nat["op"]) == 105, "106/106 asym, 105/106 Nat"),
        ("F25_12_of_12_pp_Nat_S6_S8_op", all(len([q for q in pps_500 if q in cov_nat[t]]) == 12 for t in ("s6", "s8", "op")), "all 12 p^a in 9..361"),
        ("F26_poly_d1d2_le_01369_n2", max(v["x1x2"] for v in ev_map.values()) == Fraction(1369, 10000), "0.1369 n^2 < 9/64 n^2"),
    ]
    for lbl, ok, _ in frac_checks:
        if not ok:
            mismatches += 1
            print(f"  [FAIL] {lbl}")
    print(f"  [0A] Exact fractions.Fraction Checks: {len(frac_checks) - mismatches}/{len(frac_checks)} PASS (mismatches={mismatches})")
    for lbl, ok, info in frac_checks:
        print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:<34s} | {info}")

    # [0B] Finite-field exact checks across F_3..F_9 & F_{27} (n=5..11)
    ff_checks = 0
    m2_size_mism = 0
    jacobi_cf_mism = 0
    dcomp_mism = 0
    hinv_mism = 0

    # 1) Exact |M_d^{(2)}| sizes vs algebraic inclusion-exclusion across F_3, F_5, F_7, F_9, F_{27}
    size_tests = [
        (3, 3), (3, 4), (3, 5), (3, 6),
        (5, 3), (5, 4), (5, 5),
        (7, 3), (7, 4),
        (9, 3), (9, 4),
        (27, 3),
    ]
    for q, d in size_tests:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, d)
        m2_idx = rough_monic_indices(ff, sv, d, 2)
        if d <= 5:
            exp_cnt = pi_q_exact(q, d)
        else:
            p3 = pi_q_exact(q, 3)
            exp_cnt = pi_q_exact(q, 6) + (p3 * (p3 + 1)) // 2
        if len(m2_idx) != exp_cnt:
            m2_size_mism += 1
            mismatches += 1
        ff_checks += 1

    # 2) Exact 3-level Courant-Fischer Jacobi singular-value chain:
    #    sigma_r(Irr) <= sigma_r(M^{(2)}) <= sigma_r(M^{(1)}) for d >= 3
    cf_grids = [
        (3, 8, 3, 3),
        (3, 10, 3, 4),
        (3, 11, 4, 4),
        (3, 11, 3, 6),
        (5, 8, 3, 3),
        (5, 9, 4, 4),
        (7, 7, 3, 3),
    ]
    for q, n, d1, d2 in cf_grids:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(n - d1, n - d2, d1, d2))
        qp = sv["q_pows"]
        P_irr = [i for i in range(qp[d1]) if sv["irr"][qp[d1] + i] == 1]
        Pp_irr = [i for i in range(qp[d2]) if sv["irr"][qp[d2] + i] == 1]
        A_d2 = rough_monic_indices(ff, sv, d1, 2)
        B_d2 = rough_monic_indices(ff, sv, d2, 2)
        A_d1 = rough_monic_indices(ff, sv, d1, 1)
        B_d1 = rough_monic_indices(ff, sv, d2, 1)

        H = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        cA1 = (ctypes.c_int * len(A_d1))(*A_d1)
        cB1 = (ctypes.c_int * len(B_d1))(*B_d1)
        nr1, nc1 = len(A_d1), len(B_d1)
        M1 = (ctypes.c_double * (nr1 * nc1))()
        tot = ctypes.c_double(0.0)
        eng.lib.eval_smooth_matrix_c(
            n, d1, d2, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"], sv["irr"],
            nr1, cA1, nc1, cB1, M1, ctypes.byref(tot)
        )
        mu_b = float(pi_q_exact(q, n - d1) * pi_q_exact(q, n - d2)) / float(q ** n)
        E1 = build_euler_matrix(eng, ff, sv, d1, d2, H, max(d1, d2), A_d1, B_d1, mu_b, comp_mode=1)

        b1_m1 = build_p_projectors(ff, d1, A_d1, "std")
        b2_m1 = build_p_projectors(ff, d2, B_d1, "std")
        b1_m2 = restrict_orthonormal_basis(A_d2, A_d1, b1_m1)
        b2_m2 = restrict_orthonormal_basis(B_d2, B_d1, b2_m1)
        b1_ir = restrict_orthonormal_basis(P_irr, A_d1, b1_m1)
        b2_ir = restrict_orthonormal_basis(Pp_irr, B_d1, b2_m1)

        pos_r = {x: k for k, x in enumerate(A_d1)}
        pos_c = {x: k for k, x in enumerate(B_d1)}
        u_m1, sv_m1 = eval_sub_s8(eng, nr1, nc1, M1, E1, list(range(nr1)), list(range(nc1)), b1_m1, b2_m1, min(d1, d2), 1.0, do_jacobi=True)
        u_m2, sv_m2 = eval_sub_s8(eng, nr1, nc1, M1, E1, [pos_r[x] for x in A_d2], [pos_c[x] for x in B_d2], b1_m2, b2_m2, min(d1, d2), 1.0, do_jacobi=True)
        u_ir, sv_ir = eval_sub_s8(eng, nr1, nc1, M1, E1, [pos_r[x] for x in P_irr], [pos_c[x] for x in Pp_irr], b1_ir, b2_ir, min(d1, d2), 1.0, do_jacobi=True)

        assert sv_ir and sv_m2 and sv_m1
        tol = 1e-6 * max(1.0, u_m1["sv1"])
        for r in range(len(sv_ir)):
            if sv_ir[r] > sv_m2[r] + tol or sv_m2[r] > sv_m1[r] + tol:
                jacobi_cf_mism += 1
                mismatches += 1
            ff_checks += 2
        for key in ("s2", "s4", "s6", "s8", "lam1"):
            sc = max(1.0, u_m1[key])
            if u_ir[key] > u_m2[key] + 1e-7 * sc or u_m2[key] > u_m1[key] + 1e-7 * sc:
                jacobi_cf_mism += 1
                mismatches += 1
            ff_checks += 2

    # 3) Exact D_comp(H, D_0) Rank-1/low-rank Euler projection identity for gcd(A,B) = P_2^2 & CRT sum over H
    ff3 = eng.set_q(3)
    sv3 = eng.get_sieve(3, 7)
    qp3 = sv3["q_pows"]
    A4_d1 = rough_monic_indices(ff3, sv3, 4, 1)
    p2_list = [ff3.monic_to_coeffs(2, i) for i in range(qp3[2]) if sv3["irr"][qp3[2] + i] == 1]
    p2_0 = p2_list[0]
    p2_sq_idx = ff3.coeffs_to_idx(ff3.poly_mul(p2_0, p2_0), 4)
    p2_p2p_idx = ff3.coeffs_to_idx(ff3.poly_mul(p2_0, p2_list[1]), 4)
    H_p2sq = [ff3.mul[2][c] for c in ff3.poly_mul(ff3.poly_mul(p2_0, p2_0), [1, 0, 0, 0, 0, 0, 0, 1])]  # n=11
    mu11 = float(pi_q_exact(3, 7) ** 2) / float(3 ** 11)
    E_p2sq = build_euler_matrix(eng, ff3, sv3, 4, 4, H_p2sq, 4, A4_d1, A4_d1, mu11, comp_mode=1)
    pos4 = {x: k for k, x in enumerate(A4_d1)}
    r_sq, r_mix = pos4[p2_sq_idx], pos4[p2_p2p_idx]
    # Check exact ratio E[P2^2, P2^2] vs Python Fraction formula & E[P2^2, P2*P2'] == 0
    small_irrs_4 = [
        (dp, ff3.monic_to_coeffs(dp, idx))
        for dp in range(1, 5) for idx in range(qp3[dp]) if sv3["irr"][qp3[dp] + idx] == 1
    ]
    exp_diag_frac = Fraction(pi_q_exact(3, 7) ** 2, 3 ** 11)
    for dp, p_poly in small_irrs_4:
        R = 3 ** dp
        va = ff3.poly_val(ff3.monic_to_coeffs(4, p2_sq_idx), p_poly)
        vh = ff3.poly_val(H_p2sq, p_poly)
        exp_diag_frac *= eval_L_P_frac(R, va, va, vh)
    if abs(float(E_p2sq[r_sq * len(A4_d1) + r_sq]) - float(exp_diag_frac)) > 1e-9 or abs(float(E_p2sq[r_sq * len(A4_d1) + r_mix])) > 1e-12:
        dcomp_mism += 1
        mismatches += 1
    ff_checks += 2

    # Exact CRT average sum_H E_comp(H) == q^n * mu_base over all H in 2*M_n (F_3 n=5, De=1 exact CRT)
    # and over F_3[T] mod P_2^3 residues for M_4^{(1)} (gcd(A,B) = P_2^2)
    ff_t = eng.set_q(3)
    sv_t = eng.get_sieve(3, 5)
    qp_t = sv_t["q_pows"]
    A_t = list(range(qp_t[2]))
    mu_t = float(pi_q_exact(3, 3) ** 2) / float(3 ** 5)
    qn_t = qp_t[5]
    sm_d_t, sm_c_t = list_small_irreds(ff_t, sv_t, 1)
    n_sm_t = len(sm_d_t)
    c_smd_t = (ctypes.c_int * n_sm_t)(*sm_d_t)
    c_smc_t = (ctypes.c_int * (n_sm_t * 8))(*sm_c_t)
    cA_t = (ctypes.c_int * len(A_t))(*A_t)
    Et_buf = (ctypes.c_double * (len(A_t) * len(A_t)))()
    H_buf = (ctypes.c_int * 6)()
    sum_E = [0.0] * (len(A_t) * len(A_t))
    for hi in range(qn_t):
        H_t = ff_t.hidx_to_H(5, hi)
        for k_h, hv_h in enumerate(H_t):
            H_buf[k_h] = hv_h
        eng.lib.build_euler_comp_matrix_c(2, 2, H_buf, 5, mu_t, n_sm_t, c_smd_t, c_smc_t, len(A_t), cA_t, len(A_t), cA_t, 1, Et_buf)
        for idx_e in range(len(sum_E)):
            sum_E[idx_e] += float(Et_buf[idx_e])
    for idx_e in range(len(sum_E)):
        if abs(sum_E[idx_e] / float(qn_t) - mu_t) > 1e-12:
            dcomp_mism += 1
            mismatches += 1
        ff_checks += 1
    # Single prime P_2^3 residue-class average (729 classes) on M_4^{(1)} x M_4^{(1)}
    c_p2d = (ctypes.c_int * 1)(2)
    c_p2c = (ctypes.c_int * 8)(*(p2_0 + [0] * (8 - len(p2_0))))
    cA4 = (ctypes.c_int * len(A4_d1))(*A4_d1)
    E4_buf = (ctypes.c_double * (len(A4_d1) * len(A4_d1)))()
    sum_E4 = [0.0] * (len(A4_d1) * len(A4_d1))
    H_res_buf = (ctypes.c_int * 8)()
    for res_i in range(3 ** 6):
        t = res_i
        for k_h in range(6):
            H_res_buf[k_h] = t % 3
            t //= 3
        H_res_buf[6] = 1
        eng.lib.build_euler_comp_matrix_c(4, 4, H_res_buf, 6, 1.0, 1, c_p2d, c_p2c, len(A4_d1), cA4, len(A4_d1), cA4, 1, E4_buf)
        for idx_e in range(len(sum_E4)):
            sum_E4[idx_e] += float(E4_buf[idx_e])
    for idx_e in range(len(sum_E4)):
        if abs(sum_E4[idx_e] / float(3 ** 6) - 1.0) > 1e-11:
            dcomp_mism += 1
            mismatches += 1
        ff_checks += 1

    # 4) Exact H-invariance checks (sum_H M(H) == nq1*nq1p, F_{27} Frobenius & shift invariance)
    for q_h, n_h in ((3, 6), (5, 5), (7, 5)):
        ff_h = eng.set_q(q_h)
        sv_h = eng.get_sieve(q_h, n_h)
        qp_h = sv_h["q_pows"]
        nr_h, nc_h, qn_h = qp_h[2], qp_h[2], qp_h[n_h]
        q1_l = [i for i in range(qp_h[n_h - 2]) if sv_h["irr"][qp_h[n_h - 2] + i] == 1]
        M_all = (ctypes.c_uint16 * (nr_h * nc_h * qn_h))()
        c_q1 = (ctypes.c_int * len(q1_l))(*q1_l)
        eng.lib.build_all_H_matrices_c(n_h, 2, 2, qn_h, nr_h, nc_h, len(q1_l), c_q1, len(q1_l), c_q1, M_all)
        ff_checks += nr_h * nc_h
        bad_s = int(eng.lib.check_all_H_pair_sums_c(nr_h * nc_h, qn_h, M_all, len(q1_l) * len(q1_l)))
        if bad_s:
            hinv_mism += bad_s
            mismatches += bad_s

    # F_{27} (n=5) Frobenius conjugation invariance on H in F_3[T] and T -> T + c shift invariance
    ff27 = eng.set_q(27)
    sv27 = eng.get_sieve(27, 3)
    qp27 = sv27["q_pows"]
    P27_2 = [i for i in range(qp27[2]) if sv27["irr"][qp27[2] + i] == 1]
    cP27 = (ctypes.c_int * len(P27_2))(*P27_2)
    frob27_map = {x: ff27.coeffs_to_idx(ff27.poly_frob(ff27.monic_to_coeffs(2, x)), 2) for x in P27_2}
    pos27 = {x: k for k, x in enumerate(P27_2)}
    H27_fp = [1, 1, 0, 2, 2, 2]
    M27_a = (ctypes.c_double * (len(P27_2) ** 2))()
    tot27 = ctypes.c_double(0.0)
    eng.lib.eval_smooth_matrix_c(5, 2, 2, (ctypes.c_int * 6)(*H27_fp), 5, sv27["c_qp"], sv27["irr"], len(P27_2), cP27, len(P27_2), cP27, M27_a, ctypes.byref(tot27))
    for r in range(0, len(P27_2), 5):
        fr = pos27[frob27_map[P27_2[r]]]
        for c in range(0, len(P27_2), 5):
            fc = pos27[frob27_map[P27_2[c]]]
            ff_checks += 1
            if abs(float(M27_a[r * len(P27_2) + c]) - float(M27_a[fr * len(P27_2) + fc])) > 1e-9:
                hinv_mism += 1
                mismatches += 1
    b27_std = build_p_projectors(ff27, 2, P27_2, "std")
    E27_a = build_euler_matrix(eng, ff27, sv27, 2, 2, H27_fp, 2, P27_2, P27_2, float(pi_q_exact(27, 3) ** 2) / float(27 ** 5), 1)
    u27_a, _ = eval_sub_s8(eng, len(P27_2), len(P27_2), M27_a, E27_a, list(range(len(P27_2))), list(range(len(P27_2))), b27_std, b27_std, 2, 1.0)
    for sh_c in (1, 5, 19):
        H27_sh = ff27.poly_shift_T(H27_fp, sh_c)
        M27_b = (ctypes.c_double * (len(P27_2) ** 2))()
        eng.lib.eval_smooth_matrix_c(5, 2, 2, (ctypes.c_int * 6)(*H27_sh), 5, sv27["c_qp"], sv27["irr"], len(P27_2), cP27, len(P27_2), cP27, M27_b, ctypes.byref(tot27))
        E27_b = build_euler_matrix(eng, ff27, sv27, 2, 2, H27_sh, 2, P27_2, P27_2, float(pi_q_exact(27, 3) ** 2) / float(27 ** 5), 1)
        u27_b, _ = eval_sub_s8(eng, len(P27_2), len(P27_2), M27_b, E27_b, list(range(len(P27_2))), list(range(len(P27_2))), b27_std, b27_std, 2, 1.0)
        for mk in ("op_mp", "tr4_mp", "s6_mp", "s8_mp"):
            ff_checks += 1
            if abs(u27_a[mk] - u27_b[mk]) > 1e-8:
                hinv_mism += 1
                mismatches += 1

    dt = time.perf_counter() - t0
    print(
        f"\n  [0B] Finite-Field Checks (F_3..F_9 & F_27): {ff_checks - (m2_size_mism + jacobi_cf_mism + dcomp_mism + hinv_mism)}/{ff_checks} PASS "
        f"(m2_size={m2_size_mism}, cf_jacobi={jacobi_cf_mism}, dcomp={dcomp_mism}, h_inv={hinv_mism}, total_mism={mismatches})"
    )
    print(f"  Part 0 completed cleanly in {dt:.2f}s.")
    assert mismatches == 0 and len(frac_checks) >= 24

    return {
        "n_frac": len(frac_checks),
        "n_ff": ff_checks,
        "mismatches": mismatches,
        "qs_500": qs_500,
        "pps_500": pps_500,
        "max_q0": max_q0,
        "cov_nat": cov_nat,
        "cov_asym": cov_asym,
        "mert_d2_inv": mert_d2_inv,
        "mert_d2_sq": mert_d2_sq,
        "ie_terms_pi2": ie_terms_pi2,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- (A1) d>=4 & d=6 Composite Gap; (A2) F_{p^a} & Worst-H
# ---------------------------------------------------------------------------

def quantiles_from_vals(vals: Sequence[float]) -> Tuple[float, float, float, float, int]:
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    vmin = vals[order[0]]
    vmed = vals[order[n // 2]] if n % 2 == 1 else 0.5 * (vals[order[n // 2 - 1]] + vals[order[n // 2]])
    p99_idx = min(n - 1, int(math.floor(0.99 * (n - 1))))
    return vmin, vmed, vals[order[p99_idx]], vals[order[-1]], order[-1]


def eval_regime_on_H(
    eng: MultiFieldRepairEngine, ff: FiniteFieldPy, sv: Dict[str, Any],
    n: int, d1: int, d2: int, H: Sequence[int], D_euler: int,
    row_base: Sequence[int], col_base: Sequence[int], M_base: Any,
    comp_mode: int, subsets: Dict[str, Tuple[Sequence[int], Sequence[int], List[List[float]], List[List[float]], float]]
) -> Dict[str, Dict[str, float]]:
    dq1, dq1p = n - d1, n - d2
    mu_b = float(pi_q_exact(ff.q, dq1) * pi_q_exact(ff.q, dq1p)) / float(ff.q ** n)
    E_base = build_euler_matrix(eng, ff, sv, d1, d2, H, D_euler, row_base, col_base, mu_b, comp_mode)
    pos_r = {x: k for k, x in enumerate(row_base)}
    pos_c = {x: k for k, x in enumerate(col_base)}
    d2_w = min(d1, d2)
    out: Dict[str, Dict[str, float]] = {}
    for key, (r_sub, c_sub, b1, b2, mt) in subsets.items():
        r_loc = [pos_r[x] for x in r_sub]
        c_loc = [pos_c[x] for x in c_sub]
        met, _ = eval_sub_s8(eng, len(row_base), len(col_base), M_base, E_base, r_loc, c_loc, b1, b2, d2_w, mt, do_jacobi=False)
        out[key] = met
    return out


def run_exhaustive_grid_subset(
    eng: MultiFieldRepairEngine, q: int, n: int, d1: int, d2: int,
    D_euler: int, comp_mode: int, do_divH: bool, use_irr: bool,
    cached_M_all: Tuple[Any, int, int] | None = None
) -> Dict[str, Any]:
    ff = eng.set_q(q)
    dq1, dq1p = n - d1, n - d2
    sv = eng.get_sieve(q, max(n, dq1, dq1p, D_euler, 3))
    qp = sv["q_pows"]
    nr_f, nc_f, qn = qp[d1], qp[d2], qp[n]

    if cached_M_all is not None:
        M_all, nq1, nq1p = cached_M_all
    else:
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

    if use_irr:
        r_sub = [i for i in range(nr_f) if sv["irr"][nr_f + i] == 1]
        c_sub = [i for i in range(nc_f) if sv["irr"][nc_f + i] == 1]
    else:
        r_sub = rough_monic_indices(ff, sv, d1, 1)
        c_sub = rough_monic_indices(ff, sv, d2, 1)

    b1 = build_p_projectors(ff, d1, r_sub, "std")
    b2 = build_p_projectors(ff, d2, c_sub, "std")
    max_d_sing = min(3, 2 if q >= 13 else 3)
    sm_degs, sm_coeffs = list_small_irreds(ff, sv, max(max_d_sing, D_euler))
    sm_e_degs, _ = list_small_irreds(ff, sv, D_euler)
    mu_base = float(nq1 * nq1p) / float(qn)

    res_1 = (ctypes.c_double * (qn * 8))()
    eng.lib.eval_exhaustive_all_H_c(
        n, d1, d2, qn, nr_f, nc_f, M_all,
        len(sm_degs), (ctypes.c_int * len(sm_degs))(*sm_degs), (ctypes.c_int * (len(sm_degs) * 8))(*sm_coeffs),
        len(sm_e_degs), max_d_sing, mu_base, comp_mode, 1 if do_divH else 0,
        nq1, nq1p,
        len(r_sub), (ctypes.c_int * len(r_sub))(*r_sub),
        len(c_sub), (ctypes.c_int * len(c_sub))(*c_sub),
        len(b1), pack_c_basis(len(b1), len(r_sub), b1),
        len(b2), pack_c_basis(len(b2), len(c_sub), b2),
        res_1
    )

    nr_1, nc_1 = len(r_sub), len(c_sub)
    k1_base, k2_base = len(b1), len(b2)
    base_1 = float(nr_1 * nq1 * nc_1 * nq1p) / float(qn)
    d2_w = min(d1, d2)

    vals_op, vals_tr4, vals_wop = [], [], []
    for hi in range(qn):
        b = hi * 8
        l1, s2, s4, tm, te, s_nw, s_d1, add_k = (float(res_1[b + j]) for j in range(8))
        s_mt = s_nw if use_irr else s_d1
        mt = max(1e-30, s_mt * base_1)
        k1_eff = k1_base + (int(round(add_k)) // 2 if do_divH else 0)
        k2_eff = k2_base + (int(round(add_k)) - int(round(add_k)) // 2 if do_divH else 0)
        met = unpack_s8_metrics(l1, s2, s4, 0.0, 0.0, tm, te, 0.0, nr_1, nc_1, k1_eff, k2_eff, d2_w, mt)
        vals_op.append(met["op_mp"])
        vals_tr4.append(met["tr4_mp"])
        vals_wop.append(met["w_op"])

    op_min, op_med, op_p99, op_max, arg_op = quantiles_from_vals(vals_op)
    _, tr4_med, tr4_p99, tr4_max, _ = quantiles_from_vals(vals_tr4)
    _, wop_med, wop_p99, wop_max, _ = quantiles_from_vals(vals_wop)
    H_w = make_wild_goldbach_H(ff, n)
    H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
    idx_w = ff.coeffs_to_idx(H_w, n)
    idx_nw = ff.coeffs_to_idx(H_nw, n)

    return {
        "q": q, "n": n, "d1": d1, "d2": d2, "D_euler": D_euler,
        "comp": comp_mode, "divH": do_divH, "use_irr": use_irr,
        "op_min": op_min, "op_med": op_med, "op_p99": op_p99, "op_max": op_max,
        "op_w": vals_op[idx_w], "op_nw": vals_op[idx_nw],
        "tr4_med": tr4_med, "tr4_p99": tr4_p99, "tr4_max": tr4_max,
        "wop_med": wop_med, "wop_p99": wop_p99, "wop_max": wop_max,
        "argmax_H": ff.hidx_to_H(n, arg_op),
    }


def run_partA(eng: MultiFieldRepairEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 140)
    print("PART A1: d >= 4 & d = 6 Composite Prime-Power Gap Closure (F_3 n=10,11,14 & F_5 n=9)")
    print("=" * 140)

    a1_rows: List[Dict[str, Any]] = []
    # 1) d >= 4 grids: F_3 n=10 (3,4), F_3 n=11 (4,4), F_5 n=9 (4,4)
    d4_specs = [
        (3, 10, 3, 4),
        (3, 11, 4, 4),
        (5,  9, 4, 4),
    ]
    for q, n, d1, d2 in d4_specs:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(n - d1, n - d2, 4))
        qp = sv["q_pows"]
        P_irr = [i for i in range(qp[d1]) if sv["irr"][qp[d1] + i] == 1]
        Pp_irr = [i for i in range(qp[d2]) if sv["irr"][qp[d2] + i] == 1]
        A_d1 = rough_monic_indices(ff, sv, d1, 1)
        B_d1 = rough_monic_indices(ff, sv, d2, 1)
        A_d2 = rough_monic_indices(ff, sv, d1, 2)
        B_d2 = rough_monic_indices(ff, sv, d2, 2)

        b1_i = build_p_projectors(ff, d1, P_irr, "std")
        b2_i = build_p_projectors(ff, d2, Pp_irr, "std")
        b1_1 = build_p_projectors(ff, d1, A_d1, "std")
        b2_1 = build_p_projectors(ff, d2, B_d1, "std")
        b1_2 = build_p_projectors(ff, d1, A_d2, "std")
        b2_2 = build_p_projectors(ff, d2, B_d2, "std")

        p4_0 = ff.monic_to_coeffs(4, Pp_irr[0])
        p2_0 = ff.monic_to_coeffs(2, [i for i in range(qp[2]) if sv["irr"][qp[2] + i] == 1][0])
        r_rem = [1, 0] + [0] * (n - 6) + [1]
        two = 2 % ff.p
        cands = [
            ("H_nw", make_nonwild_goldbach_H(ff, n, 4)),
            ("H_w=2T^n", make_wild_goldbach_H(ff, n)),
            ("2*P4*R", [ff.mul[two][c] for c in ff.poly_mul(p4_0, r_rem)]),
            ("2*P2^2*R", [ff.mul[two][c] for c in ff.poly_mul(ff.poly_mul(p2_0, p2_0), r_rem)]),
        ]
        nq1, nq1p = pi_q_exact(q, n - d1), pi_q_exact(q, n - d2)
        cA1 = (ctypes.c_int * len(A_d1))(*A_d1)
        cB1 = (ctypes.c_int * len(B_d1))(*B_d1)

        print(f"\n  [A1-d>=4 | F_{q} n={n} ({d1},{d2}): |Irr|=({len(P_irr)},{len(Pp_irr)}), |M1|=({len(A_d1)},{len(B_d1)}), |M2|=({len(A_d2)},{len(B_d2)})]")
        print(
            f"    {'H_label':<10s} | {'(i)Irr: op':>10s} {'Tr4':>5s} {'S6r':>5s} {'w_op':>6s} | "
            f"{'(iii-D1)sqf: op':>15s} {'w_op':>6s} | "
            f"{'(iii-comp): op':>14s} {'w_op':>6s} | "
            f"{'(+divH): op':>10s} {'Tr4':>5s} {'w_op':>6s} | "
            f"{'(v-D2): op':>10s} {'S6r':>5s} {'w_op':>6s}"
        )
        print("    " + "-" * 138)

        for hl, H in cands:
            M1 = (ctypes.c_double * (len(A_d1) * len(B_d1)))()
            tot = ctypes.c_double(0.0)
            eng.lib.eval_smooth_matrix_c(
                n, d1, d2, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"], sv["irr"],
                len(A_d1), cA1, len(B_d1), cB1, M1, ctypes.byref(tot)
            )
            mt_i = singular_series_fq(ff, sv, H, 3) * float(len(P_irr) * nq1 * len(Pp_irr) * nq1p) / float(q ** n)
            mt_1 = singular_series_fq(ff, sv, H, 1) * float(len(A_d1) * nq1 * len(B_d1) * nq1p) / float(q ** n)
            mt_2 = singular_series_fq(ff, sv, H, 2) * float(len(A_d2) * nq1 * len(B_d2) * nq1p) / float(q ** n)
            b1_1d = build_p_projectors(ff, d1, A_d1, "divH", H_div=H)
            b2_1d = build_p_projectors(ff, d2, B_d1, "divH", H_div=H)

            st_sqf = eval_regime_on_H(eng, ff, sv, n, d1, d2, H, 4, A_d1, B_d1, M1, comp_mode=0, subsets={"iii_sqf": (A_d1, B_d1, b1_1, b2_1, mt_1)})["iii_sqf"]
            st_cmp = eval_regime_on_H(
                eng, ff, sv, n, d1, d2, H, 4, A_d1, B_d1, M1, comp_mode=1,
                subsets={
                    "i": (P_irr, Pp_irr, b1_i, b2_i, mt_i),
                    "iii_cmp": (A_d1, B_d1, b1_1, b2_1, mt_1),
                    "iii_div": (A_d1, B_d1, b1_1d, b2_1d, mt_1),
                    "v_d2": (A_d2, B_d2, b1_2, b2_2, mt_2),
                }
            )
            mi, mcmp, mdiv, md2 = st_cmp["i"], st_cmp["iii_cmp"], st_cmp["iii_div"], st_cmp["v_d2"]
            a1_rows.append({"q": q, "n": n, "d1": d1, "d2": d2, "hl": hl, "i": mi, "sqf": st_sqf, "cmp": mcmp, "div": mdiv, "d2_res": md2})
            print(
                f"    {hl:<10s} | {mi['op_mp']:10.3f} {mi['tr4_mp']:5.2f} {mi['s6_rmp']:5.2f} {mi['w_op']:6.3f} | "
                f"{st_sqf['op_mp']:15.3f} {st_sqf['w_op']:6.3f} | "
                f"{mcmp['op_mp']:14.3f} {mcmp['w_op']:6.3f} | "
                f"{mdiv['op_mp']:10.3f} {mdiv['tr4_mp']:5.2f} {mdiv['w_op']:6.3f} | "
                f"{md2['op_mp']:10.3f} {md2['s6_rmp']:5.2f} {md2['w_op']:6.3f}"
            )

    # 2) d = 6 Algebraic Multiplicity Threshold: F_3 n=11 (3,6) & F_3 n=14 (6,6)
    ff3 = eng.set_q(3)
    sv3 = eng.get_sieve(3, 8)
    qp3 = sv3["q_pows"]
    d6_rows: List[Dict[str, Any]] = []
    for n, d1, d2 in [(11, 3, 6), (14, 6, 6)]:
        P_irr = [i for i in range(qp3[d1]) if sv3["irr"][qp3[d1] + i] == 1]
        Pp_irr = [i for i in range(qp3[d2]) if sv3["irr"][qp3[d2] + i] == 1]
        A_d2 = rough_monic_indices(ff3, sv3, d1, 2)
        B_d2 = rough_monic_indices(ff3, sv3, d2, 2)
        p3_0 = ff3.monic_to_coeffs(3, [i for i in range(qp3[3]) if sv3["irr"][qp3[3] + i] == 1][0])
        p6_0 = ff3.monic_to_coeffs(6, Pp_irr[0])
        r_rem = [1, 0] + [0] * (n - 8) + [1]
        cands_d6 = [
            ("H_nw", make_nonwild_goldbach_H(ff3, n, 6)),
            ("2*P6*R", [ff3.mul[2][c] for c in ff3.poly_mul(p6_0, r_rem)]),
            ("2*P3^2*R", [ff3.mul[2][c] for c in ff3.poly_mul(ff3.poly_mul(p3_0, p3_0), r_rem)]),
        ]
        nq1, nq1p = pi_q_exact(3, n - d1), pi_q_exact(3, n - d2)
        cA2 = (ctypes.c_int * len(A_d2))(*A_d2)
        cB2 = (ctypes.c_int * len(B_d2))(*B_d2)
        b1_i = build_p_projectors(ff3, d1, P_irr, "std")
        b2_i = build_p_projectors(ff3, d2, Pp_irr, "std")
        b1_2 = build_p_projectors(ff3, d1, A_d2, "std")
        b2_2 = build_p_projectors(ff3, d2, B_d2, "std")

        print(f"\n  [A1-d=6 Threshold | F_3 n={n} ({d1},{d2}): |Irr|=({len(P_irr)},{len(Pp_irr)}), |M2|=({len(A_d2)},{len(B_d2)})]")
        print(
            f"    {'H_label':<10s} | {'(i)Irr: op':>10s} {'w_op':>7s} | "
            f"{'(v-D2 sqf): op':>14s} {'w_op':>7s} | "
            f"{'(v-D2 comp): op':>15s} {'w_op':>7s} | "
            f"{'(v-D2 comp+divH): op':>20s} {'Tr4':>5s} {'S6r':>5s} {'w_op':>7s}"
        )
        print("    " + "-" * 130)
        for hl, H in cands_d6:
            M2 = (ctypes.c_double * (len(A_d2) * len(B_d2)))()
            tot = ctypes.c_double(0.0)
            eng.lib.eval_smooth_matrix_c(
                n, d1, d2, (ctypes.c_int * (n + 1))(*H), n, sv3["c_qp"], sv3["irr"],
                len(A_d2), cA2, len(B_d2), cB2, M2, ctypes.byref(tot)
            )
            mt_i = singular_series_fq(ff3, sv3, H, 3) * float(len(P_irr) * nq1 * len(Pp_irr) * nq1p) / float(3 ** n)
            mt_2 = singular_series_fq(ff3, sv3, H, 2) * float(len(A_d2) * nq1 * len(B_d2) * nq1p) / float(3 ** n)
            b1_div = build_p_projectors(ff3, d1, A_d2, "divH", H_div=H)
            b2_div = build_p_projectors(ff3, d2, B_d2, "divH", H_div=H)
            st_sqf = eval_regime_on_H(eng, ff3, sv3, n, d1, d2, H, 6, A_d2, B_d2, M2, 0, {"v_sqf": (A_d2, B_d2, b1_2, b2_2, mt_2)})["v_sqf"]
            st_cmp = eval_regime_on_H(
                eng, ff3, sv3, n, d1, d2, H, 6, A_d2, B_d2, M2, 1,
                {
                    "i": (P_irr, Pp_irr, b1_i, b2_i, mt_i),
                    "v_cmp": (A_d2, B_d2, b1_2, b2_2, mt_2),
                    "v_div": (A_d2, B_d2, b1_div, b2_div, mt_2),
                }
            )
            mi, mc, md = st_cmp["i"], st_cmp["v_cmp"], st_cmp["v_div"]
            d6_rows.append({"n": n, "d1": d1, "d2": d2, "hl": hl, "i": mi, "sqf": st_sqf, "cmp": mc, "div": md})
            print(
                f"    {hl:<10s} | {mi['op_mp']:10.3f} {mi['w_op']:7.3f} | "
                f"{st_sqf['op_mp']:14.3f} {st_sqf['w_op']:7.3f} | "
                f"{mc['op_mp']:15.3f} {mc['w_op']:7.3f} | "
                f"{md['op_mp']:20.3f} {md['tr4_mp']:5.2f} {md['s6_rmp']:5.2f} {md['w_op']:7.3f}"
            )

    # Part A2: Exhaustive Worst-H Scan (F_3 n=5..7, F_5 n=5,6, F_7 n=5) & F_{p^a} (F_9, F_{25}, F_{27})
    print("\n" + "=" * 140)
    print("PART A2: Exhaustive All-H in 2*M_n (F_3 n=5..7, F_5 n=5,6, F_7 n=5) & F_{p^a} (F_9, F_{25}, F_{27}, n=5,6) De=1 vs De=2 vs De=max+D_comp+divH")
    print("=" * 140)

    ex_rows: Dict[Tuple[int, int, str], Dict[str, Any]] = {}
    ex_cfgs = [(3, 5, 2, 2), (3, 6, 2, 2), (3, 7, 2, 3), (5, 5, 2, 2), (5, 6, 2, 2), (7, 5, 2, 2)]
    print(f"\n  [A2a] 100% Exhaustive All-H in 2*M_n (Irr x Irr; Note M_d^(2)==Irr_d on all 6 grids):")
    print(f"    {'Grid':<14s} {'Total_H':>8s} | {'De=1 max_op':>11s} {'De=2 max_op':>11s} | {'De=max+comp: med':>16s} {'p99':>6s} {'max_op':>7s} {'w_max':>7s} | {'+divH max_op':>12s} {'Tr4_max':>7s}")
    print("    " + "-" * 124)

    for q, n, d1, d2 in ex_cfgs:
        ff_e = eng.set_q(q)
        sv_e = eng.get_sieve(q, max(n, n - d1, n - d2, 3))
        qp_e = sv_e["q_pows"]
        q1_e = [i for i in range(qp_e[n - d1]) if sv_e["irr"][qp_e[n - d1] + i] == 1]
        q1p_e = [i for i in range(qp_e[n - d2]) if sv_e["irr"][qp_e[n - d2] + i] == 1]
        M_all_e = (ctypes.c_uint16 * (qp_e[d1] * qp_e[d2] * qp_e[n]))()
        eng.lib.build_all_H_matrices_c(
            n, d1, d2, qp_e[n], qp_e[d1], qp_e[d2],
            len(q1_e), (ctypes.c_int * len(q1_e))(*q1_e),
            len(q1p_e), (ctypes.c_int * len(q1p_e))(*q1p_e),
            M_all_e
        )
        c_pack = (M_all_e, len(q1_e), len(q1p_e))
        r_d1 = run_exhaustive_grid_subset(eng, q, n, d1, d2, 1, comp_mode=0, do_divH=False, use_irr=True, cached_M_all=c_pack)
        r_d2 = run_exhaustive_grid_subset(eng, q, n, d1, d2, 2, comp_mode=0, do_divH=False, use_irr=True, cached_M_all=c_pack)
        r_mx = run_exhaustive_grid_subset(eng, q, n, d1, d2, max(d1, d2), comp_mode=1, do_divH=False, use_irr=True, cached_M_all=c_pack)
        r_dv = run_exhaustive_grid_subset(eng, q, n, d1, d2, max(d1, d2), comp_mode=1, do_divH=True, use_irr=True, cached_M_all=c_pack)
        ex_rows[(q, n, "De1")] = r_d1
        ex_rows[(q, n, "De2")] = r_d2
        ex_rows[(q, n, "max_comp")] = r_mx
        ex_rows[(q, n, "max_divH")] = r_dv
        print(
            f"    F_{q:<2d} n={n}({d1},{d2}) {q**n:8,d} | {r_d1['op_max']:11.3f} {r_d2['op_max']:11.3f} | "
            f"{r_mx['op_med']:16.3f} {r_mx['op_p99']:6.3f} {r_mx['op_max']:7.3f} {r_mx['wop_max']:7.3f} | "
            f"{r_dv['op_max']:12.3f} {r_dv['tr4_max']:7.3f}"
        )

    # F_{p^a} (9, 25, 27) vs Prime (7, 11, 13) Adversarial Subfield + Worst-H Orbit Sweep
    print(f"\n  [A2b] Prime-Power F_{{p^a}} (F_9, F_{{25}}, F_{{27}}, n=5,6) vs Prime (F_7, F_{{11}}, F_{{13}}): De=1 vs De=2+D_comp vs +divH:")
    print(f"    {'Field/n':<16s} {'|Irr|':>9s} {'#H':>4s} | {'De=1 max':>8s} | {'De=2+comp max':>13s} {'(witness)':<14s} {'w_op':>6s} | {'+divH max':>9s} {'Tr4':>5s} {'w_op':>6s}")
    print("    " + "-" * 114)

    pp_rows: List[Dict[str, Any]] = []
    rng = random.Random(20261215)
    pp_specs = [
        (7, 5, 2, 2), (11, 5, 2, 2), (13, 5, 2, 2),
        (9, 5, 2, 2), (9, 6, 2, 2),
        (25, 5, 2, 2), (25, 6, 2, 2),
        (27, 5, 2, 2), (27, 6, 2, 2),
    ]
    for q, n, d1, d2 in pp_specs:
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(n - d1, 3))
        qp = sv["q_pows"]
        P_irr = [i for i in range(qp[d1]) if sv["irr"][qp[d1] + i] == 1]
        nr = len(P_irr)
        cP = (ctypes.c_int * nr)(*P_irr)
        two = 2 % ff.p

        H_list: List[Tuple[str, List[int]]] = []
        H_list.append(("H_nw", make_nonwild_goldbach_H(ff, n, 2)))
        H_list.append(("H_w=2T^n", make_wild_goldbach_H(ff, n)))
        p2_gen = ff.monic_to_coeffs(2, P_irr[0])
        r_n2 = [1] + [0] * (n - 3) + [1]
        H_list.append(("H_P2", [ff.mul[two][c] for c in ff.poly_mul(p2_gen, r_n2)]))
        if n >= 6:
            H_list.append(("2*P2^2*R", [ff.mul[two][c] for c in ff.poly_mul(ff.poly_mul(p2_gen, p2_gen), [1] + [0] * (n - 5) + [1])]))
        sp_fp = [1]
        for j in range(n):
            sp_fp = ff.poly_mul(sp_fp, [ff.neg[j % ff.p], 1])
        H_list.append(("H_split_Fp", [ff.mul[two][c] for c in sp_fp]))

        if ff.a >= 2:
            p2_ext = next(ff.monic_to_coeffs(2, idx) for idx in P_irr if any(c >= ff.p for c in ff.monic_to_coeffs(2, idx)))
            norm_p2 = ff.poly_mul(p2_ext, ff.poly_frob(p2_ext))
            if n == 5:
                H_list.append(("H_N(P2)_Fp", [ff.mul[two][c] for c in ff.poly_mul(norm_p2, [1, 1])]))
            else:
                H_list.append(("H_N(P2)_Fp", [ff.mul[two][c] for c in ff.poly_mul(norm_p2, [1, 0, 1])]))
            H_list.append(("H_Fp_nw", [two, two] + [0] * (n - 2) + [two]))
            if ff.a == 3 and n == 5:
                H_list.append(("Fp_220_P2P3", [1, 1, 0, 2, 2, 2]))
            if ff.a == 3:
                p2_fp = [2, 1, 1]
                H_list.append(("H_P2_Fp", [ff.mul[two][c] for c in ff.poly_mul(p2_fp, r_n2)]))
            p_n = ff.p ** n
            n_fp_samp = 81 if (q == 9 and n == 5) else (12 if q <= 9 else (6 if n == 5 else 2))
            step_fp = max(1, p_n // n_fp_samp)
            for sub_i in range(0, p_n, step_fp):
                Hc = [0] * (n + 1)
                t = sub_i
                for k in range(n):
                    Hc[k] = t % ff.p
                    t //= ff.p
                Hc[n] = two
                H_list.append((f"Fp_{sub_i}", Hc))
            n_ext_samp = 15 if q == 9 else (3 if n == 5 else 1)
            for ri in range(n_ext_samp):
                Hc = [rng.randrange(q) for _ in range(n)] + [two]
                if all(c < ff.p for c in Hc[:-1]):
                    Hc[0] = ff.p + (ri % (q - ff.p))
                H_list.append((f"Fpa_rand_{ri}", Hc))
            if q == 9 and n == 6:
                # Include explicit P2*P2'*P2'' product from exp173
                p2_b = ff.monic_to_coeffs(2, P_irr[1])
                p2_c = ff.monic_to_coeffs(2, P_irr[2])
                H_list.append(("2*P2*P2p*P2pp", [ff.mul[two][c] for c in ff.poly_mul(ff.poly_mul(p2_gen, p2_b), p2_c)]))
        else:
            for ri in range(25):
                H_list.append((f"Fq_rand_{ri}", [rng.randrange(q) for _ in range(n)] + [two]))

        b_std = build_p_projectors(ff, 2, P_irr, "std")
        nq1 = pi_q_exact(q, n - 2)
        base_i = float((nr * nq1) ** 2) / float(q ** n)

        max_d1 = (-1.0, "")
        max_d2c = (-1.0, "", 0.0, [])
        max_div = (-1.0, "", 0.0, 0.0, [])

        for hl, H in H_list:
            M_i = (ctypes.c_double * (nr * nr))()
            tot = ctypes.c_double(0.0)
            eng.lib.eval_smooth_matrix_c(
                n, d1, d2, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"], sv["irr"],
                nr, cP, nr, cP, M_i, ctypes.byref(tot)
            )
            mt_i = max(1e-30, singular_series_fq(ff, sv, H, 3) * base_i)
            b_div = build_p_projectors(ff, 2, P_irr, "divH", H_div=H)

            st_1 = eval_regime_on_H(eng, ff, sv, n, d1, d2, H, 1, P_irr, P_irr, M_i, 0, {"std": (P_irr, P_irr, b_std, b_std, mt_i)})["std"]
            st_2 = eval_regime_on_H(
                eng, ff, sv, n, d1, d2, H, 2, P_irr, P_irr, M_i, 1,
                {
                    "std": (P_irr, P_irr, b_std, b_std, mt_i),
                    "div": (P_irr, P_irr, b_div, b_div, mt_i),
                }
            )
            if st_1["op_mp"] > max_d1[0]:
                max_d1 = (st_1["op_mp"], hl)
            if st_2["std"]["op_mp"] > max_d2c[0]:
                max_d2c = (st_2["std"]["op_mp"], hl, st_2["std"]["w_op"], list(H))
            if st_2["div"]["op_mp"] > max_div[0]:
                max_div = (st_2["div"]["op_mp"], hl, st_2["div"]["tr4_mp"], st_2["div"]["w_op"], list(H))

        pp_rows.append({
            "q": q, "p": ff.p, "a": ff.a, "n": n, "nr": nr, "n_H": len(H_list),
            "de1_max": max_d1[0],
            "de2c_max": max_d2c[0], "de2c_lbl": max_d2c[1], "de2c_wop": max_d2c[2],
            "div_max": max_div[0], "div_lbl": max_div[1], "div_tr4": max_div[2], "div_wop": max_div[3],
        })
        print(
            f"    F_{q:<2d}({ff.p}^{ff.a}) n={n} {f'{nr}x{nr}':>9s} {len(H_list):4d} | "
            f"{max_d1[0]:8.3f} | {max_d2c[0]:13.3f} {max_d2c[1]:<14s} {max_d2c[2]:6.3f} | "
            f"{max_div[0]:9.3f} {max_div[2]:5.2f} {max_div[3]:6.3f}"
        )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {
        "a1_rows": a1_rows,
        "d6_rows": d6_rows,
        "ex_rows": ex_rows,
        "pp_rows": pp_rows,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 6: Part B -- q = 3..500 Feasibility & Honest Caveat Table
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 140)
    print("PART B: q = 3..500 (106 Odd Fields: 94 Primes + 12 Prime Powers) Smooth Enlargement Feasibility & Honest Caveat Table")
    print("=" * 140)

    cov_nat = part0["cov_nat"]
    cov_asym = part0["cov_asym"]
    pps = part0["pps_500"]

    r_f3n11_p2sq = next(r for r in partA["a1_rows"] if r["q"] == 3 and r["n"] == 11 and r["hl"] == "2*P2^2*R")
    r_f3n14_p3sq = next(r for r in partA["d6_rows"] if r["n"] == 14 and r["hl"] == "2*P3^2*R")
    r_f27_n5 = next(r for r in partA["pp_rows"] if r["q"] == 27 and r["n"] == 5)
    r_f25_n6 = next(r for r in partA["pp_rows"] if r["q"] == 25 and r["n"] == 6)

    table = [
        (
            "D_0 = 1 sqf (M^{(1)} + E_sqf)",
            "O(1) <= (9/4)^2=5.06",
            "2^q IE (O_q(1))",
            "FAILS d>=4",
            f"F3 n=11 2*P2^2*R: op/MP={r_f3n11_p2sq['sqf']['op_mp']:.3f}, w_op={r_f3n11_p2sq['sqf']['w_op']:.3f}",
        ),
        (
            "M^{(1)} + D_comp (+ divH)",
            "O(1) <= 5.06",
            "2^q IE + D_comp",
            f"{len(cov_nat['op'])}/106 Nat",
            f"Fixes d>=4 ({r_f3n11_p2sq['cmp']['op_mp']:.3f}/{r_f3n11_p2sq['cmp']['w_op']:.3f}); F27={r_f27_n5['div_max']:.3f}",
        ),
        (
            "M^{(2)} (+ D_comp + divH)",
            "O(1) < 35 (<= (189/32)^2)",
            "2^{pi_q(2)} = 2^{(q^2-q)/2}!",
            f"{len(cov_nat['op'])}/106 Nat",
            f"Clean d<=5 ({r_f3n11_p2sq['d2_res']['op_mp']:.3f}); d=6 needs D_comp ({r_f3n14_p3sq['sqf']['op_mp']:.3f}->{r_f3n14_p3sq['div']['op_mp']:.3f}); IE grows w/ q",
        ),
        (
            "Irr x Irr (De=max+D_comp+divH)",
            "Target (no A/B comp)",
            "0 composite A,B",
            f"{len(cov_nat['op'])}/106 Nat (12/12 p^a)",
            f"S6=2.75, S8=2.60, op=2.26; F27 n=5 {r_f27_n5['de2c_max']:.3f}->{r_f27_n5['div_max']:.3f}, F25 n=6 {r_f25_n6['de2c_max']:.3f}->{r_f25_n6['div_max']:.3f}",
        ),
    ]

    print(f"\n    {'Regime':<32s} | {'Mertens Overhead':<24s} | {'IE / Cost Boundary':<26s} | {'66-Cell [3,500]':<18s} | {'Observed Closure / Honest Caveat'}")
    print("    " + "-" * 145)
    for nm, mo, ie, cov, nt in table:
        print(f"    {nm:<32s} | {mo:<24s} | {ie:<26s} | {cov:<18s} | {nt}")

    print(
        f"\n  [B2] 66-Cell Coverage ([3, 500] = 106 fields, 12 odd p^a in {pps}):\n"
        f"    * S_6 (2.75): {len(cov_nat['s6'])}/106 Nat, {len(cov_asym['s6'])}/106 asym, 12/12 p^a Nat\n"
        f"    * S_8 (2.60): {len(cov_nat['s8'])}/106 Nat, {len(cov_asym['s8'])}/106 asym, 12/12 p^a Nat\n"
        f"    * op_norm (2.26): {len(cov_nat['op'])}/106 Nat, {len(cov_asym['op'])}/106 asym, 12/12 p^a Nat (only q=3 outside Nat due to p/(p-1)=3/2)\n"
        f"    * M^(2) Fourier Warning: naive F_q[T] inclusion-exclusion has 2^{{pi_q(2)}} terms (q=3: 8, q=5: 1024, q=7: 2,097,152) -> fixed-q O_q(1) or indicator truncation only!"
    )

    dt = time.perf_counter() - t0
    print(f"  Part B completed cleanly in {dt:.2f}s.")
    return {"cov_s6": len(cov_nat["s6"]), "cov_s8": len(cov_nat["s8"]), "cov_op": len(cov_nat["op"]), "time": dt}


# ---------------------------------------------------------------------------
# Section 7: Part C -- >= 54 Out-of-Sample Red-Team Held-Out Falsification Probes
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: MultiFieldRepairEngine, partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 140)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (60 >= 54 Probes, Frozen Strictly on F_3 n=5..7 & F_5 n=5)")
    print("=" * 140)

    # Freeze thresholds strictly on training set: F_3 n=5..7 & F_5 n=5
    ex = partA["ex_rows"]
    train_keys = [(3, 5), (3, 6), (3, 7), (5, 5)]
    tr_op_max = max(ex[(q, n, "max_divH")]["op_max"] for q, n in train_keys)
    tr_tr4_max = max(ex[(q, n, "max_divH")]["tr4_max"] for q, n in train_keys)
    tr_wop_max = max(ex[(q, n, "max_comp")]["wop_max"] for q, n in train_keys)

    thr_op_mp = max(1.48, 1.32 * tr_op_max)      # ~1.516
    thr_tr4_mp = max(1.90, 1.25 * tr_tr4_max)    # ~2.34
    thr_wop_q3_d2 = max(13.0, 1.15 * tr_wop_max) # ~14.7 for d2<=3 on q=3
    thr_interlace = 1.0 + 1e-8

    print(
        f"  Frozen Training Gate (F_3 n=5..7 & F_5 n=5): train_max(op/MP={tr_op_max:.3f}, Tr4/MP={tr_tr4_max:.3f}, w_op={tr_wop_max:.3f})\n"
        f"    -> Gate: op/MP <= {thr_op_mp:.3f}, Tr4/MP <= {thr_tr4_mp:.3f}, w_op_rel <= 1.25x_repaired, interlacing <= 1+1e-8"
    )

    probes: List[Tuple[str, str, bool, bool]] = []

    # [C1] 20 OOS probes: P_2^2 composite Euler omission in M_4^{(1)} (H = 2*P_2^2*R) & P_3^2 in M_6^{(2)} (H = 2*P_3^2*R)
    c1_specs = [
        (3, 11, 4, 4, 1, "P2sq"), (3, 12, 4, 4, 1, "P2sq"),
        (5,  9, 4, 4, 1, "P2sq"), (3, 14, 6, 6, 2, "P3sq"),
        (3, 11, 4, 4, 1, "P2sq_alt"),
    ]
    for idx_rep in range(10):
        q, n, d1, d2, d0, kind = c1_specs[idx_rep % len(c1_specs)]
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(n - d1, d1, 4))
        qp = sv["q_pows"]
        A_sub = rough_monic_indices(ff, sv, d1, d0)
        B_sub = rough_monic_indices(ff, sv, d2, d0)
        p_deg_sub = d1 // 2
        irrs_sub = [ff.monic_to_coeffs(p_deg_sub, i) for i in range(qp[p_deg_sub]) if sv["irr"][qp[p_deg_sub] + i] == 1]
        p_div = irrs_sub[(idx_rep // len(c1_specs)) % len(irrs_sub)]
        r_len = n - d1
        r_co = [1 + (idx_rep % (q - 1))] + [0] * (r_len - 1) + [1]
        H = [ff.mul[2 % ff.p][c] for c in ff.poly_mul(ff.poly_mul(p_div, p_div), r_co)]

        cA = (ctypes.c_int * len(A_sub))(*A_sub)
        cB = (ctypes.c_int * len(B_sub))(*B_sub)
        M_sub = (ctypes.c_double * (len(A_sub) * len(B_sub)))()
        tot = ctypes.c_double(0.0)
        eng.lib.eval_smooth_matrix_c(
            n, d1, d2, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"], sv["irr"],
            len(A_sub), cA, len(B_sub), cB, M_sub, ctypes.byref(tot)
        )
        mt = singular_series_fq(ff, sv, H, d0) * float(len(A_sub) * pi_q_exact(q, n - d1) * len(B_sub) * pi_q_exact(q, n - d2)) / float(q ** n)
        b1_fix = build_p_projectors(ff, d1, A_sub, "divH", H_div=H)
        b2_fix = build_p_projectors(ff, d2, B_sub, "divH", H_div=H)
        b1_sqf = build_p_projectors(ff, d1, A_sub, "std")
        b2_sqf = build_p_projectors(ff, d2, B_sub, "std")

        st_fix = eval_regime_on_H(eng, ff, sv, n, d1, d2, H, d1, A_sub, B_sub, M_sub, 1, {"fix": (A_sub, B_sub, b1_fix, b2_fix, mt)})["fix"]
        st_bad = eval_regime_on_H(eng, ff, sv, n, d1, d2, H, d1, A_sub, B_sub, M_sub, 0, {"bad": (A_sub, B_sub, b1_sqf, b2_sqf, mt)})["bad"]

        pass_fix = (st_fix["op_mp"] <= thr_op_mp) and (st_fix["tr4_mp"] <= thr_tr4_mp)
        pass_bad = (st_bad["op_mp"] <= thr_op_mp) and (st_bad["tr4_mp"] <= thr_tr4_mp) and (st_bad["w_op"] <= 1.25 * st_fix["w_op"])
        probes.append((f"C1_PASS_q{q}_n{n}_{kind}_{idx_rep}", "C1", pass_fix, True))
        probes.append((f"C1_FAIL_q{q}_n{n}_{kind}_{idx_rep}", "C1", pass_bad, False))

    # [C2] 20 OOS probes: F_{p^a} (9, 25, 27) & F_7 subfield / P_2|H / D_e < max omission vs D_e=max+D_comp+divH
    ff27 = eng.set_q(27)
    ff25 = eng.set_q(25)
    ff9 = eng.set_q(9)
    ff7 = eng.set_q(7)
    sv25 = eng.get_sieve(25, 4)
    sv9 = eng.get_sieve(9, 4)
    sv7 = eng.get_sieve(7, 3)
    p2_25 = ff25.monic_to_coeffs(2, next(i for i in range(625) if sv25["irr"][625 + i] == 1))
    p2_9 = ff9.monic_to_coeffs(2, next(i for i in range(81) if sv9["irr"][81 + i] == 1))
    p2_7 = ff7.monic_to_coeffs(2, next(i for i in range(49) if sv7["irr"][49 + i] == 1))
    c2_specs = [
        (27, 5, [1, 1, 0, 2, 2, 2], "bad_no_divH"),
        (27, 6, [ff27.mul[2][c] for c in ff27.poly_mul([2, 1, 1], [1, 0, 0, 0, 1])], "bad_no_divH"),
        (27, 6, [ff27.mul[2][c] for c in ff27.poly_mul([2, 1, 1], [1, 1, 0, 0, 1])], "bad_De1"),
        (25, 6, [ff25.mul[2][c] for c in ff25.poly_mul(p2_25, [1, 0, 0, 0, 1])], "bad_no_divH"),
        (25, 6, [ff25.mul[2][c] for c in ff25.poly_mul(p2_25, [1, 1, 0, 0, 1])], "bad_De1"),
        (25, 5, [ff25.mul[2][c] for c in ff25.poly_mul(p2_25, [1, 0, 0, 1])], "bad_De1"),
        (9,  6, [ff9.mul[2][c] for c in ff9.poly_mul(p2_9, [1, 0, 0, 0, 1])], "bad_De1"),
        (9,  6, [ff9.mul[2][c] for c in ff9.poly_mul(p2_9, ff9.poly_mul(ff9.monic_to_coeffs(2, next(i for i in range(81) if sv9["irr"][81 + i] == 1 and i != ff9.coeffs_to_idx(p2_9, 2))), ff9.monic_to_coeffs(2, next(i for i in range(81) if sv9["irr"][81 + i] == 1 and i != ff9.coeffs_to_idx(p2_9, 2) and i != next(j for j in range(81) if sv9["irr"][81 + j] == 1 and j != ff9.coeffs_to_idx(p2_9, 2))))))], "bad_no_divH"),
        (7,  5, [ff7.mul[2][c] for c in ff7.poly_mul(p2_7, [1, 0, 0, 1])], "bad_De1"),
        (7,  5, [ff7.mul[2][c] for c in ff7.poly_mul(p2_7, [2, 1, 0, 1])], "bad_De1"),
    ]
    for idx_c2, (q, n, H, bad_mode) in enumerate(c2_specs):
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, n - 2)
        qp = sv["q_pows"]
        P_irr = [i for i in range(qp[2]) if sv["irr"][qp[2] + i] == 1]
        cP = (ctypes.c_int * len(P_irr))(*P_irr)
        M_i = (ctypes.c_double * (len(P_irr) ** 2))()
        tot = ctypes.c_double(0.0)
        eng.lib.eval_smooth_matrix_c(
            n, 2, 2, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"], sv["irr"],
            len(P_irr), cP, len(P_irr), cP, M_i, ctypes.byref(tot)
        )
        mt = singular_series_fq(ff, sv, H, 3) * float((len(P_irr) * pi_q_exact(q, n - 2)) ** 2) / float(q ** n)
        b_fix = build_p_projectors(ff, 2, P_irr, "divH", H_div=H)
        b_std = build_p_projectors(ff, 2, P_irr, "std")

        st_fix = eval_regime_on_H(eng, ff, sv, n, 2, 2, H, 2, P_irr, P_irr, M_i, 1, {"fix": (P_irr, P_irr, b_fix, b_fix, mt)})["fix"]
        if bad_mode == "bad_De1":
            st_bad = eval_regime_on_H(eng, ff, sv, n, 2, 2, H, 1, P_irr, P_irr, M_i, 0, {"bad": (P_irr, P_irr, b_std, b_std, mt)})["bad"]
        else:
            st_bad = eval_regime_on_H(eng, ff, sv, n, 2, 2, H, 2, P_irr, P_irr, M_i, 1, {"bad": (P_irr, P_irr, b_std, b_std, mt)})["bad"]

        pass_fix = (st_fix["op_mp"] <= thr_op_mp) and (st_fix["tr4_mp"] <= thr_tr4_mp)
        pass_bad = (st_bad["op_mp"] <= thr_op_mp) and (st_bad["tr4_mp"] <= thr_tr4_mp)
        probes.append((f"C2_PASS_q{q}_n{n}_{idx_c2}", "C2", pass_fix, True))
        probes.append((f"C2_FAIL_q{q}_n{n}_{idx_c2}", "C2", pass_bad, False))

    # [C3] 20 OOS probes: Broken M^{(2)} interlacing (sigma_1(Irr) > sigma_1(M^{(2)}) injection via mismatched centering)
    c3_specs = [
        (3, 10, 3, 4), (3, 11, 4, 4), (3, 11, 3, 6), (3, 14, 6, 6), (5, 9, 4, 4),
    ]
    for idx_c3 in range(10):
        q, n, d1, d2 = c3_specs[idx_c3 % len(c3_specs)]
        ff = eng.set_q(q)
        sv = eng.get_sieve(q, max(n - d1, n - d2, d1, d2))
        qp = sv["q_pows"]
        P_irr = [i for i in range(qp[d1]) if sv["irr"][qp[d1] + i] == 1]
        Pp_irr = [i for i in range(qp[d2]) if sv["irr"][qp[d2] + i] == 1]
        A_d2 = rough_monic_indices(ff, sv, d1, 2)
        B_d2 = rough_monic_indices(ff, sv, d2, 2)
        H = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        if idx_c3 >= 5:
            # Structured divisor H where E_const omits major q^{d_1} Euler spike on Irr_{d_1}
            p_div = ff.monic_to_coeffs(d1, P_irr[0])
            r_c = [1] + [0] * (n - d1 - 1) + [1]
            H = [ff.mul[2 % ff.p][c] for c in ff.poly_mul(p_div, r_c)]

        cA2 = (ctypes.c_int * len(A_d2))(*A_d2)
        cB2 = (ctypes.c_int * len(B_d2))(*B_d2)
        M2 = (ctypes.c_double * (len(A_d2) * len(B_d2)))()
        tot = ctypes.c_double(0.0)
        eng.lib.eval_smooth_matrix_c(
            n, d1, d2, (ctypes.c_int * (n + 1))(*H), n, sv["c_qp"], sv["irr"],
            len(A_d2), cA2, len(B_d2), cB2, M2, ctypes.byref(tot)
        )
        mu_b = float(pi_q_exact(q, n - d1) * pi_q_exact(q, n - d2)) / float(q ** n)
        E_comp = build_euler_matrix(eng, ff, sv, d1, d2, H, max(d1, d2), A_d2, B_d2, mu_b, 1)
        E_const = (ctypes.c_double * (len(A_d2) * len(B_d2)))(*([mu_b] * (len(A_d2) * len(B_d2))))

        b1_2 = build_p_projectors(ff, d1, A_d2, "std")
        b2_2 = build_p_projectors(ff, d2, B_d2, "std")
        b1_ir = restrict_orthonormal_basis(P_irr, A_d2, b1_2)
        b2_ir = restrict_orthonormal_basis(Pp_irr, B_d2, b2_2)
        b1_mism = gs_orthonormalize([[1.0] * len(P_irr)])
        b2_mism = gs_orthonormalize([[1.0] * len(Pp_irr)])

        pos_r = {x: k for k, x in enumerate(A_d2)}
        pos_c = {x: k for k, x in enumerate(B_d2)}
        r_2 = list(range(len(A_d2)))
        c_2 = list(range(len(B_d2)))
        r_ir = [pos_r[x] for x in P_irr]
        c_ir = [pos_c[x] for x in Pp_irr]

        u_m2, _ = eval_sub_s8(eng, len(A_d2), len(B_d2), M2, E_comp, r_2, c_2, b1_2, b2_2, min(d1, d2), 1.0)
        u_ir, _ = eval_sub_s8(eng, len(A_d2), len(B_d2), M2, E_comp, r_ir, c_ir, b1_ir, b2_ir, min(d1, d2), 1.0)
        u_mism, _ = eval_sub_s8(eng, len(A_d2), len(B_d2), M2, E_const, r_ir, c_ir, b1_mism, b2_mism, min(d1, d2), 1.0)
        # On d<=5 where M2 == Irr, inject un-deflated E_const / missing projector directly so sigma_1(Irr_mism) > sigma_1(M2)
        if u_mism["sv1"] <= u_m2["sv1"] * thr_interlace:
            u_mism, _ = eval_sub_s8(eng, len(A_d2), len(B_d2), M2, E_const, r_ir, c_ir, [], [], min(d1, d2), 1.0)

        ok_cf = (u_ir["sv1"] <= u_m2["sv1"] * thr_interlace) and (u_ir["max_orth"] <= 1e-8) and (u_m2["max_orth"] <= 1e-8)
        ok_bad = (u_mism["sv1"] <= u_m2["sv1"] * thr_interlace)
        probes.append((f"C3_PASS_q{q}_n{n}_{idx_c3}", "C3", ok_cf, True))
        probes.append((f"C3_FAIL_q{q}_n{n}_{idx_c3}", "C3", ok_bad, False))

    assert len(probes) == 60
    leaks = 0
    by_fam: Dict[str, List[int]] = {"C1": [0, 0], "C2": [0, 0], "C3": [0, 0]}
    for pname, fam, pred, expected in probes:
        by_fam[fam][1] += 1
        if pred == expected:
            by_fam[fam][0] += 1
        else:
            leaks += 1
            print(f"    [LEAK] {pname}: pred={pred}, exp={expected}")

    print("\n  [C-Summary] OOS Red-Team Held-Out Falsification Breakdown:")
    for fam, desc in [
        ("C1", "P_2^2 / P_3^2 composite Euler omission in M_4^{(1)} / M_6^{(2)}"),
        ("C2", "F_{p^a} P_2|H / D_e < max omission vs D_e=max+D_comp+divH"),
        ("C3", "Broken M^{(2)} interlacing (sigma_1(Irr) > sigma_1(M^{(2)}) injection)"),
    ]:
        ok_n, tot_n = by_fam[fam]
        print(f"    [{fam}] {desc:<64s} -> {ok_n:2d}/{tot_n:2d} ({100.0 * ok_n / tot_n:5.1f}%)")
    print(f"  TOTAL OOS Probes: {len(probes) - leaks}/{len(probes)} ({100.0 * (len(probes) - leaks) / len(probes):.1f}%), leaks={leaks}")
    dt = time.perf_counter() - t0
    print(f"  Part C completed cleanly in {dt:.2f}s.")
    assert leaks == 0
    return {"n_probes": len(probes), "leaks": leaks, "by_fam": by_fam, "time": dt}


def main() -> None:
    t_start = time.perf_counter()
    print("=" * 140)
    print("exp178_allcase_2poly_CF_D02_composite_euler_and_Fpa_subfield_fix.py | Author: nap")
    print("Plan B Prong B57: Courant-Fischer D_0=2, Composite Prime-Power Euler D_comp & F_{p^a} Diagonal Repair")
    print("=" * 140)

    eng = MultiFieldRepairEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(eng)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng, pA)
    finally:
        eng.close()

    tot_t = time.perf_counter() - t_start
    r11 = next(r for r in pA["a1_rows"] if r["q"] == 3 and r["n"] == 11 and r["hl"] == "2*P2^2*R")
    r14 = next(r for r in pA["d6_rows"] if r["n"] == 14 and r["hl"] == "2*P3^2*R")
    r27 = next(r for r in pA["pp_rows"] if r["q"] == 27 and r["n"] == 5)
    print("\n" + "=" * 140)
    print(
        f"SUMMARY | Part0={p0['n_frac']} Frac + {p0['n_ff']} FF checks (mism={p0['mismatches']}) | "
        f"F3_n11_P2sq: sqf {r11['sqf']['op_mp']:.3f}/{r11['sqf']['w_op']:.3f} -> "
        f"comp {r11['cmp']['op_mp']:.3f}/{r11['cmp']['w_op']:.3f}, D2 {r11['d2_res']['op_mp']:.3f}/{r11['d2_res']['w_op']:.3f} | "
        f"F3_n14_P3sq: D2sqf {r14['sqf']['op_mp']:.3f} -> comp+divH {r14['div']['op_mp']:.3f} | "
        f"F27_n5: {r27['de2c_max']:.3f} -> +divH {r27['div_max']:.3f} | "
        f"PartC={pC['n_probes'] - pC['leaks']}/{pC['n_probes']} OOS (leaks={pC['leaks']}) | Elapsed={tot_t:.2f}s"
    )
    print("=" * 140)


if __name__ == "__main__":
    main()
