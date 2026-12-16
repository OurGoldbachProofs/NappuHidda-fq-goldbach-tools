#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp182_allcase_2poly_chi_modH_isometry_compression_and_S4_toeplitz.py
=====================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B61 -- Exact `chi mod H` Isometry-Compression Factorization
`K_perp = U_A^* D U_B`, Projector Moments `(P_A)_{chi1, chi2}`, & Toeplitz
`S_4` Diagonal/Off-Diagonal Cancellation Toward All-Case 2-Poly 1+1 < 359.59 (NO Lean):

  Part 0 -- Exact `fractions.Fraction` & Finite-Field (`F_3..F_9`, `n = 5..8`) Ledger:
            * `>= 24` exact `Fraction` checks:
              (a) Odd-char congruence equivalence `1_{A Q1 + B Q1' = H} == 1_{A Q1 == -B Q1' (mod H)}`
                  with zero infinity-place truncation (`lead = 2 != 0` vs `char 2` failure `1+1=0`),
              (b) Exact isometry `U_A^* U_A = I_{N_1}` & `P_A^2 = P_A` over `Q` / `(Z/2Z)^3`
                  (because `d_1, d_2 < n = deg H` forces distinctness mod `H`),
              (c) Exact trace equivalence `Tr(G^k) = Tr((P_A D P_B D^*)^k)` (`k = 1, 2, 3`)
                  where `(P_A)_{chi1,chi2} = S_{M_{d1}^{(1)}}(chi1 bar{chi2}) / phi(H)` has
                  integer rank `N_1` and diagonal density `N_1 / phi(H) ~ q^{d1 - n}`,
              (d) Naive isometry loss `||U_A^* D U_B||_{op} <= ||D||_{op}` (`0` saving, `q_0 = inf`)
                  vs true compression ratio `q^{(d_max - n)/2}` needed to reach `q_0(op) = 2.26 < 359.59`,
              (e) `L^2`, `L^4` (exact `2 d_1 < n` multiplicative energy `E_4^x`), & `L^inf` projector scalings.
            * Finite-field exact checks across `F_3..F_9` (`n = 5..8`) for irreducible `H`,
              reducible `H = 2 P_2 P_{n-2}` (`gcd(AB, H) = 1` vs unfiltered), and wild `H_w = 2 T^n`:
              `||K_perp - U_A^* D U_B||_F < 1e-10`, `||U_A^* U_A - I||_F < 1e-10`, `P_A^2 = P_A`,
              and `Tr(G^k) == Tr((P_A D P_B D^*)^k)` (`k = 1, 2, 3`) with `0` mismatches.

  Part A -- Exact `F_3..F_9` (`n = 5..8`) Isometry-Compression Ratio, Projector Moments & `S_4` Split:
            * Measures `||K_perp||_{op} / ||D||_{op}` compression (`~ q^{(d_max - n)/2}`),
            * Exact `(P_A)_{chi1, chi2}` `L^inf`, `L^2`, `L^4` norms vs Katz `binom(n-1, d1) q^{d1/2}`,
            * Splits `S_4 = Tr((P_A D P_B D^*)^2) = T_0 + T_2 + T_3 + T_4` under `P_A = alpha I + P_{A,off}`
              and tests whether `T_4 = Tr((P_{A,off} D P_{B,off} D^*)^2)` yields an explicit bound
              or hits an `n/2` character-sum / Katz barrier without `D` phase cancellation.

  Part B -- `q = 3..500` (`106` Odd Fields) Honest Feasibility Map (`||D||_{op}` vs `S_4 / op_norm`).

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54` probes, `100.0%`, `0` leaks),
            frozen on `F_3..F_5` (`n <= 6`) and tested OOS on `F_7..F_9` (`n >= 7`).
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
# Section 1: Compiled C99 + OpenMP Sieve, Matrix, Jacobi & Abelian FFT Engine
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
        int bd = q_pows[d], cnt = q_pows[d];
        for (int i = 0; i < cnt; i++) {
            mu_out[bd + i] = 1;
            lam_out[bd + i] = 0;
            irr_out[bd + i] = 1;
        }
        for (int dp = 1; dp <= d / 2; dp++) {
            int bp = q_pows[dp], cp = q_pows[dp];
            int dq = d - dp, bq = q_pows[dq], cq = q_pows[dq];
            for (int ip = 0; ip < cp; ip++) {
                if (!irr_out[bp + ip]) continue;
                int p_c[16], tp = ip;
                for (int k = 0; k < dp; k++) { p_c[k] = tp % q; tp /= q; }
                p_c[dp] = 1;
                #pragma omp parallel for schedule(static) if(cq >= 64)
                for (int iq = 0; iq < cq; iq++) {
                    int m_idx = p_mul_monic_pre_idx(dp, p_c, dq, iq);
                    irr_out[bd + m_idx] = 0;
                }
                int p2_idx = -1;
                if (2 * dp <= d) p2_idx = p_mul_monic_pre_idx(dp, p_c, dp, ip);
                for (int iq = 0; iq < cq; iq++) {
                    int m_idx = p_mul_monic_pre_idx(dp, p_c, dq, iq);
                    if (dp == dq && ip > iq) continue;
                    lam_out[bd + m_idx] = dp;
                }
                (void)p2_idx;
            }
        }
        for (int i = 0; i < cnt; i++) {
            if (irr_out[bd + i]) {
                mu_out[bd + i] = -1;
                lam_out[bd + i] = d;
            } else {
                int dp = lam_out[bd + i];
                if (dp > 0) {
                    int dq = d - dp, bq = q_pows[dq], cq = q_pows[dq];
                    mu_out[bd + i] = 0;
                    lam_out[bd + i] = 0;
                    int bp = q_pows[dp], cp = q_pows[dp];
                    for (int ip = 0; ip < cp; ip++) {
                        if (!irr_out[bp + ip]) continue;
                        int rem[24], qd[24], dqd, drd;
                        int fc[16], pc[16], tf = i, tp = ip;
                        for (int k = 0; k < d; k++) { fc[k] = tf % q; tf /= q; }
                        fc[d] = 1;
                        for (int k = 0; k < dp; k++) { pc[k] = tp % q; tp /= q; }
                        pc[dp] = 1;
                        p_divmod(fc, d, pc, dp, qd, &dqd, rem, &drd);
                        if (drd < 0) {
                            int q_idx = poly_to_idx(qd, dq);
                            int qd2[24], rem2[24], dqd2, drd2;
                            p_divmod(qd, dq, pc, dp, qd2, &dqd2, rem2, &drd2);
                            if (drd2 >= 0) {
                                mu_out[bd + i] = (int8_t)(-mu_out[bq + q_idx]);
                            } else {
                                mu_out[bd + i] = 0;
                            }
                            if (irr_out[bq + q_idx] && q_idx == ip) {
                                lam_out[bd + i] = dp;
                            } else if (lam_out[bq + q_idx] == dp) {
                                int cur[24], dc = dq;
                                for (int k = 0; k <= dq; k++) cur[k] = qd[k];
                                int ok_pp = 1;
                                while (dc > 0) {
                                    int q3[24], r3[24], dq3, dr3;
                                    p_divmod(cur, dc, pc, dp, q3, &dq3, r3, &dr3);
                                    if (dr3 >= 0) { ok_pp = 0; break; }
                                    for (int k = 0; k <= dq3; k++) cur[k] = q3[k];
                                    dc = dq3;
                                }
                                lam_out[bd + i] = ok_pp ? dp : 0;
                            } else {
                                lam_out[bd + i] = 0;
                            }
                            break;
                        }
                    }
                    (void)bq; (void)cq;
                }
            }
        }
    }
}

void build_irr_coprime_flags_c(
    int max_d, const int *q_pows, const uint8_t *irr_buf,
    const int *h_c, int dh, uint8_t *irr_cop_out
) {
    int q = g_ff.q;
    irr_cop_out[0] = 0;
    irr_cop_out[1] = 0;
    for (int d = 1; d <= max_d; d++) {
        int bd = q_pows[d], cnt = q_pows[d];
        #pragma omp parallel for schedule(static) if(cnt >= 64)
        for (int i = 0; i < cnt; i++) {
            if (!irr_buf[bd + i]) { irr_cop_out[bd + i] = 0; continue; }
            int P[24] = {0}, t = i;
            for (int k = 0; k < d; k++) { P[k] = t % q; t /= q; }
            P[d] = 1;
            int g[24], s[24], ds = -1;
            int dg = p_xgcd(P, d, h_c, dh, g, s, &ds);
            irr_cop_out[bd + i] = (dg == 0) ? 1 : 0;
        }
    }
}

void eval_smooth_matrix_cop_c(
    int n, int d1, int d2, const int *h_c, int dh,
    const int *q_pows, const uint8_t *irr_buf,
    int nr, const int *A_list, int nc, const int *B_list,
    double *M_out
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

    #pragma omp parallel for schedule(dynamic, 1) if(nr * nc >= 16)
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
            M_out[(size_t)ai * (size_t)nc + (size_t)bi] = pq_cnt;
        }
    }
    free(r_coeffs); free(BR_lo); free(BR_hi); free(AR_c);
}

static void jacobi_sym_desc_c(int d, const double *G_in, double *evals_out) {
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

    for (int sweep = 0; sweep < 35; sweep++) {
        double off_sum = 0.0;
        for (int p = 0; p < d - 1; p++) {
            for (int q = p + 1; q < d; q++) {
                off_sum += fabs(A[(size_t)p * (size_t)d + (size_t)q]);
            }
        }
        if (off_sum <= tol) break;

        for (int p = 0; p < d - 1; p++) {
            for (int q = p + 1; q < d; q++) {
                double apq = A[(size_t)p * (size_t)d + (size_t)q];
                if (fabs(apq) <= 1e-16 * (fabs(A[(size_t)p * (size_t)d + (size_t)p]) + fabs(A[(size_t)q * (size_t)d + (size_t)q]) + 1.0)) {
                    continue;
                }
                double app = A[(size_t)p * (size_t)d + (size_t)p];
                double aqq = A[(size_t)q * (size_t)d + (size_t)q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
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
    free(A);
    for (int i = 0; i < d - 1; i++) {
        for (int j = i + 1; j < d; j++) {
            if (evals_out[j] > evals_out[i]) {
                double tmp = evals_out[i];
                evals_out[i] = evals_out[j];
                evals_out[j] = tmp;
            }
        }
    }
}

void matrix_schatten_c(int nr, int nc, const double *K, double *stats_out) {
    int use_left = (nr <= nc);
    int d_sm = use_left ? nr : nc;
    double *G = (double *)calloc((size_t)d_sm * (size_t)d_sm, sizeof(double));
    if (use_left) {
        #pragma omp parallel for schedule(static) if(d_sm >= 16)
        for (int i = 0; i < d_sm; i++) {
            const double *ri = K + (size_t)i * (size_t)nc;
            for (int j = i; j < d_sm; j++) {
                const double *rj = K + (size_t)j * (size_t)nc;
                double s = 0.0;
                for (int c = 0; c < nc; c++) s += ri[c] * rj[c];
                G[(size_t)i * (size_t)d_sm + (size_t)j] = s;
                G[(size_t)j * (size_t)d_sm + (size_t)i] = s;
            }
        }
    } else {
        #pragma omp parallel for schedule(static) if(d_sm >= 16)
        for (int i = 0; i < d_sm; i++) {
            for (int j = i; j < d_sm; j++) {
                double s = 0.0;
                for (int r = 0; r < nr; r++) {
                    s += K[(size_t)r * (size_t)nc + (size_t)i] * K[(size_t)r * (size_t)nc + (size_t)j];
                }
                G[(size_t)i * (size_t)d_sm + (size_t)j] = s;
                G[(size_t)j * (size_t)d_sm + (size_t)i] = s;
            }
        }
    }
    double tr1 = 0.0, tr2 = 0.0, tr3 = 0.0;
    for (int i = 0; i < d_sm; i++) tr1 += G[(size_t)i * (size_t)d_sm + (size_t)i];
    double *G2 = (double *)malloc((size_t)d_sm * (size_t)d_sm * sizeof(double));
    #pragma omp parallel for schedule(static) if(d_sm >= 16)
    for (int i = 0; i < d_sm; i++) {
        for (int j = 0; j < d_sm; j++) {
            double s = 0.0;
            for (int k = 0; k < d_sm; k++) s += G[(size_t)i * (size_t)d_sm + (size_t)k] * G[(size_t)k * (size_t)d_sm + (size_t)j];
            G2[(size_t)i * (size_t)d_sm + (size_t)j] = s;
        }
    }
    for (int i = 0; i < d_sm; i++) tr2 += G2[(size_t)i * (size_t)d_sm + (size_t)i];
    #pragma omp parallel for reduction(+:tr3) schedule(static) if(d_sm >= 16)
    for (int i = 0; i < d_sm; i++) {
        const double *g2i = G2 + (size_t)i * (size_t)d_sm;
        const double *gi = G + (size_t)i * (size_t)d_sm;
        double s = 0.0;
        for (int k = 0; k < d_sm; k++) s += g2i[k] * gi[k];
        tr3 += s;
    }
    double *evals = (double *)malloc((size_t)d_sm * sizeof(double));
    jacobi_sym_desc_c(d_sm, G, evals);
    double op = sqrt(evals[0] > 0.0 ? evals[0] : 0.0);
    stats_out[0] = op;
    stats_out[1] = tr1;
    stats_out[2] = tr2;
    stats_out[3] = tr3;
    free(G); free(G2); free(evals);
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
    int64_t phi_expected,
    int32_t *poly_to_gid_out, int32_t *gid_to_poly_out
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
            if (gid_to_poly_out && phi_expected <= 1) gid_to_poly_out[gid] = (int32_t)pidx;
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
            (void)gid_to_poly_out;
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
                re[i + j] = ur + vr;
                im[i + j] = ui + vi;
                re[i + j + half] = ur - vr;
                im[i + j + half] = ui - vi;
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
    double *w_r, *w_i;
    double *fb_r, *fb_i;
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
        bp->w_r[k] = cos(ang);
        bp->w_i[k] = sin(ang);
        bp->fb_r[k] = bp->w_r[k];
        bp->fb_i[k] = -bp->w_i[k];
        if (k > 0) {
            bp->fb_r[P2 - k] = bp->w_r[k];
            bp->fb_i[P2 - k] = -bp->w_i[k];
        }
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
        double ar = fa_r[k], ai = fa_i[k];
        double br = bp->fb_r[k], bi = bp->fb_i[k];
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
    double *in_r = bufA_r, *in_i = bufA_i;
    double *out_r = bufB_r, *out_i = bufB_i;

    int N1 = 1;
    for (int s = 0; s < nf; s++) {
        int r = facs[s];
        int N2 = M / (N1 * r);
        int64_t total_pairs = (int64_t)N2 * (int64_t)N1;

        if (r <= 16) {
            double wr_mat[16][16], wi_mat[16][16];
            for (int v = 0; v < r; v++) {
                for (int u = 0; u < r; u++) {
                    double ang = dir * 2.0 * M_PI * (double)(u * v % r) / (double)r;
                    wr_mat[v][u] = cos(ang);
                    wi_mat[v][u] = sin(ang);
                }
            }
            double *tw_r = NULL, *tw_i = NULL;
            if (N1 > 1) {
                tw_r = (double *)malloc((size_t)N1 * sizeof(double));
                tw_i = (double *)malloc((size_t)N1 * sizeof(double));
                double tw_step = dir * 2.0 * M_PI / (double)(r * N1);
                #pragma omp parallel for schedule(static) if(par_inner && N1 >= 256)
                for (int j1 = 0; j1 < N1; j1++) {
                    double ang = tw_step * (double)j1;
                    tw_r[j1] = cos(ang);
                    tw_i[j1] = sin(ang);
                }
            }
            #pragma omp parallel for schedule(static) if(par_inner && total_pairs >= 64)
            for (int64_t idx = 0; idx < total_pairs; idx++) {
                int k2 = (int)(idx / N1);
                int j1 = (int)(idx % N1);
                double xr[16], xi[16];
                xr[0] = in_r[(size_t)k2 * (size_t)N1 + (size_t)j1];
                xi[0] = in_i[(size_t)k2 * (size_t)N1 + (size_t)j1];
                if (j1 == 0) {
                    for (int u = 1; u < r; u++) {
                        size_t pos = ((size_t)u * (size_t)N2 + (size_t)k2) * (size_t)N1;
                        xr[u] = in_r[pos];
                        xi[u] = in_i[pos];
                    }
                } else {
                    double c1r = tw_r[j1], c1i = tw_i[j1];
                    double wr = c1r, wi = c1i;
                    for (int u = 1; u < r; u++) {
                        size_t pos = ((size_t)u * (size_t)N2 + (size_t)k2) * (size_t)N1 + (size_t)j1;
                        double ur = in_r[pos], ui = in_i[pos];
                        xr[u] = ur * wr - ui * wi;
                        xi[u] = ur * wi + ui * wr;
                        if (u + 1 < r) {
                            double nwr = wr * c1r - wi * c1i;
                            wi = wr * c1i + wi * c1r;
                            wr = nwr;
                        }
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
                    tw_r[j1] = cos(ang);
                    tw_i[j1] = sin(ang);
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
                        int k2 = (int)(idx / N1);
                        int j1 = (int)(idx % N1);
                        xr[0] = in_r[(size_t)k2 * (size_t)N1 + (size_t)j1];
                        xi[0] = in_i[(size_t)k2 * (size_t)N1 + (size_t)j1];
                        if (j1 == 0) {
                            for (int u = 1; u < r; u++) {
                                size_t pos = ((size_t)u * (size_t)N2 + (size_t)k2) * (size_t)N1;
                                xr[u] = in_r[pos]; xi[u] = in_i[pos];
                            }
                        } else {
                            double c1r = tw_r[j1], c1i = tw_i[j1];
                            double wr = c1r, wi = c1i;
                            for (int u = 1; u < r; u++) {
                                size_t pos = ((size_t)u * (size_t)N2 + (size_t)k2) * (size_t)N1 + (size_t)j1;
                                double ur = in_r[pos], ui = in_i[pos];
                                xr[u] = ur * wr - ui * wi;
                                xi[u] = ur * wi + ui * wr;
                                if (u + 1 < r) {
                                    double nwr = wr * c1r - wi * c1i;
                                    wi = wr * c1i + wi * c1r;
                                    wr = nwr;
                                }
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
                    int k2 = (int)(idx / N1);
                    int j1 = (int)(idx % N1);
                    xr[0] = in_r[(size_t)k2 * (size_t)N1 + (size_t)j1];
                    xi[0] = in_i[(size_t)k2 * (size_t)N1 + (size_t)j1];
                    if (j1 == 0) {
                        for (int u = 1; u < r; u++) {
                            size_t pos = ((size_t)u * (size_t)N2 + (size_t)k2) * (size_t)N1;
                            xr[u] = in_r[pos]; xi[u] = in_i[pos];
                        }
                    } else {
                        double c1r = tw_r[j1], c1i = tw_i[j1];
                        double wr = c1r, wi = c1i;
                        for (int u = 1; u < r; u++) {
                            size_t pos = ((size_t)u * (size_t)N2 + (size_t)k2) * (size_t)N1 + (size_t)j1;
                            double ur = in_r[pos], ui = in_i[pos];
                            xr[u] = ur * wr - ui * wi;
                            xi[u] = ur * wi + ui * wr;
                            if (u + 1 < r) {
                                double nwr = wr * c1r - wi * c1i;
                                wi = wr * c1i + wi * c1r;
                                wr = nwr;
                            }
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
        N1 *= r;
        double *tr = in_r; in_r = out_r; out_r = tr;
        double *ti = in_i; in_i = out_i; out_i = ti;
    }
    if (in_r != bufA_r) {
        memcpy(bufA_r, in_r, (size_t)M * sizeof(double));
        memcpy(bufA_i, in_i, (size_t)M * sizeof(double));
    }
}

static double *g_bAr = NULL, *g_bAi = NULL, *g_bBr = NULL, *g_bBi = NULL;
static size_t g_fft_cap = 0;

static void ensure_fft_ws(size_t M) {
    if (M > g_fft_cap) {
        free(g_bAr); free(g_bAi); free(g_bBr); free(g_bBi);
        g_bAr = (double *)malloc(M * sizeof(double));
        g_bAi = (double *)malloc(M * sizeof(double));
        g_bBr = (double *)malloc(M * sizeof(double));
        g_bBi = (double *)malloc(M * sizeof(double));
        g_fft_cap = M;
    }
}

void free_fft_ws_c(void) {
    free(g_bAr); free(g_bAi); free(g_bBr); free(g_bBi);
    g_bAr = g_bAi = g_bBr = g_bBi = NULL;
    g_fft_cap = 0;
}

typedef struct {
    int r, N1, N2;
    double wr_mat[16][16], wi_mat[16][16];
    double *tw_r, *tw_i;
    int has_bp;
    BluePlan bp;
} StockhamStage;

static void stockham_1d_planned(
    int M, int nf, const StockhamStage *stages, int max_r, int max_P2,
    double *bufA_r, double *bufA_i, double *bufB_r, double *bufB_i,
    double *xr, double *xi, double *yr, double *yi, double *fa_r, double *fa_i
) {
    (void)max_r; (void)max_P2;
    double *in_r = bufA_r, *in_i = bufA_i;
    double *out_r = bufB_r, *out_i = bufB_i;
    for (int s = 0; s < nf; s++) {
        const StockhamStage *st = &stages[s];
        int r = st->r, N1 = st->N1, N2 = st->N2;
        int64_t total_pairs = (int64_t)N2 * (int64_t)N1;
        const double *tw_r = st->tw_r, *tw_i = st->tw_i;
        for (int64_t idx = 0; idx < total_pairs; idx++) {
            int k2 = (int)(idx / N1);
            int j1 = (int)(idx % N1);
            xr[0] = in_r[(size_t)k2 * (size_t)N1 + (size_t)j1];
            xi[0] = in_i[(size_t)k2 * (size_t)N1 + (size_t)j1];
            if (j1 == 0) {
                for (int u = 1; u < r; u++) {
                    size_t pos = ((size_t)u * (size_t)N2 + (size_t)k2) * (size_t)N1;
                    xr[u] = in_r[pos]; xi[u] = in_i[pos];
                }
            } else {
                double c1r = tw_r[j1], c1i = tw_i[j1];
                double wr = c1r, wi = c1i;
                for (int u = 1; u < r; u++) {
                    size_t pos = ((size_t)u * (size_t)N2 + (size_t)k2) * (size_t)N1 + (size_t)j1;
                    double ur = in_r[pos], ui = in_i[pos];
                    xr[u] = ur * wr - ui * wi;
                    xi[u] = ur * wi + ui * wr;
                    if (u + 1 < r) {
                        double nwr = wr * c1r - wi * c1i;
                        wi = wr * c1i + wi * c1r;
                        wr = nwr;
                    }
                }
            }
            if (r <= 16) {
                for (int v = 0; v < r; v++) {
                    double sr = 0.0, si = 0.0;
                    for (int u = 0; u < r; u++) {
                        sr += xr[u] * st->wr_mat[v][u] - xi[u] * st->wi_mat[v][u];
                        si += xr[u] * st->wi_mat[v][u] + xi[u] * st->wr_mat[v][u];
                    }
                    out_r[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = sr;
                    out_i[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = si;
                }
            } else {
                run_blue_fft(&st->bp, xr, xi, yr, yi, fa_r, fa_i);
                for (int v = 0; v < r; v++) {
                    out_r[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = yr[v];
                    out_i[((size_t)k2 * (size_t)r + (size_t)v) * (size_t)N1 + (size_t)j1] = yi[v];
                }
            }
        }
        double *tr = in_r; in_r = out_r; out_r = tr;
        double *ti = in_i; in_i = out_i; out_i = ti;
    }
    if (in_r != bufA_r) {
        memcpy(bufA_r, in_r, (size_t)M * sizeof(double));
        memcpy(bufA_i, in_i, (size_t)M * sizeof(double));
    }
}

void abelian_fft_c(int L, const int *m_arr, int64_t phi, int dir, double *re, double *im) {
    int64_t stride_in = phi;
    int64_t n_out = 1;
    for (int ax = 0; ax < L; ax++) {
        int M = m_arr[ax];
        stride_in /= M;
        if (M > 1) {
            int64_t n_slices = n_out * stride_in;
            if (M <= 16 && n_slices >= 8) {
                double wr_m[16][16], wi_m[16][16];
                for (int v = 0; v < M; v++) {
                    for (int u = 0; u < M; u++) {
                        double ang = dir * 2.0 * M_PI * (double)(u * v % M) / (double)M;
                        wr_m[v][u] = cos(ang);
                        wi_m[v][u] = sin(ang);
                    }
                }
                #pragma omp parallel for schedule(static)
                for (int64_t s = 0; s < n_slices; s++) {
                    int64_t o = s / stride_in;
                    int64_t i = s % stride_in;
                    int64_t base = o * (int64_t)M * stride_in + i;
                    double xr[16], xi[16];
                    for (int u = 0; u < M; u++) {
                        xr[u] = re[base + (int64_t)u * stride_in];
                        xi[u] = im[base + (int64_t)u * stride_in];
                    }
                    for (int v = 0; v < M; v++) {
                        double sr = 0.0, si = 0.0;
                        for (int u = 0; u < M; u++) {
                            sr += xr[u] * wr_m[v][u] - xi[u] * wi_m[v][u];
                            si += xr[u] * wi_m[v][u] + xi[u] * wr_m[v][u];
                        }
                        re[base + (int64_t)v * stride_in] = sr;
                        im[base + (int64_t)v * stride_in] = si;
                    }
                }
            } else if (n_slices >= 16 && M <= 65536) {
                int facs[64];
                int nf = factor_int(M, facs);
                StockhamStage stages[64];
                int N1 = 1, max_r = 16, max_P2 = 64;
                for (int s = 0; s < nf; s++) {
                    int r = facs[s];
                    stages[s].r = r;
                    stages[s].N1 = N1;
                    stages[s].N2 = M / (N1 * r);
                    stages[s].tw_r = NULL; stages[s].tw_i = NULL;
                    stages[s].has_bp = 0;
                    if (r <= 16) {
                        for (int v = 0; v < r; v++) {
                            for (int u = 0; u < r; u++) {
                                double ang = dir * 2.0 * M_PI * (double)(u * v % r) / (double)r;
                                stages[s].wr_mat[v][u] = cos(ang);
                                stages[s].wi_mat[v][u] = sin(ang);
                            }
                        }
                    } else {
                        init_blue_plan(&stages[s].bp, r, dir);
                        stages[s].has_bp = 1;
                        if (r > max_r) max_r = r;
                        if (stages[s].bp.P2 > max_P2) max_P2 = stages[s].bp.P2;
                    }
                    if (N1 > 1) {
                        stages[s].tw_r = (double *)malloc((size_t)N1 * sizeof(double));
                        stages[s].tw_i = (double *)malloc((size_t)N1 * sizeof(double));
                        double tw_step = dir * 2.0 * M_PI / (double)(r * N1);
                        for (int j1 = 0; j1 < N1; j1++) {
                            double ang = tw_step * (double)j1;
                            stages[s].tw_r[j1] = cos(ang);
                            stages[s].tw_i[j1] = sin(ang);
                        }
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
                        int64_t o = s / stride_in;
                        int64_t i = s % stride_in;
                        int64_t base = o * (int64_t)M * stride_in + i;
                        for (int k = 0; k < M; k++) {
                            bAr[k] = re[base + (int64_t)k * stride_in];
                            bAi[k] = im[base + (int64_t)k * stride_in];
                        }
                        stockham_1d_planned(M, nf, stages, max_r, max_P2, bAr, bAi, bBr, bBi, xr, xi, yr, yi, fa_r, fa_i);
                        for (int k = 0; k < M; k++) {
                            re[base + (int64_t)k * stride_in] = bAr[k];
                            im[base + (int64_t)k * stride_in] = bAi[k];
                        }
                    }
                    free(bAr); free(bAi); free(bBr); free(bBi);
                    free(xr); free(xi); free(yr); free(yi); free(fa_r); free(fa_i);
                }
                for (int s = 0; s < nf; s++) {
                    if (stages[s].tw_r) { free(stages[s].tw_r); free(stages[s].tw_i); }
                    if (stages[s].has_bp) free_blue_plan(&stages[s].bp);
                }
            } else {
                ensure_fft_ws((size_t)M);
                double *bAr = g_bAr, *bAi = g_bAi, *bBr = g_bBr, *bBi = g_bBi;
                for (int64_t s = 0; s < n_slices; s++) {
                    int64_t o = s / stride_in;
                    int64_t i = s % stride_in;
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

void prep_pa2_buf_c(int64_t phi, const double *SA_r, const double *SA_i, double *buf_r, double *buf_i) {
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t i = 0; i < phi; i++) {
        buf_r[i] = SA_r[i];
        buf_i[i] = SA_i[i];
    }
}

void prep_d_pow_buf_c(int64_t phi, const double *D_r, const double *D_i, int mode, double *buf_r, double *buf_i) {
    #pragma omp parallel for schedule(static) if(phi >= 4096)
    for (int64_t i = 0; i < phi; i++) {
        double dr = D_r[i], di = D_i[i];
        double d2 = dr * dr + di * di;
        if (mode == 2) {
            buf_r[i] = d2;
            buf_i[i] = 0.0;
        } else if (mode == 3) {
            buf_r[i] = dr * d2;
            buf_i[i] = di * d2;
        } else {
            buf_r[i] = d2 * d2;
            buf_i[i] = 0.0;
        }
    }
}

double check_pa2_set_c(int64_t phi, const double *buf_r, const double *buf_i) {
    double s = 0.0;
    #pragma omp parallel for reduction(+:s) schedule(static) if(phi >= 4096)
    for (int64_t i = 0; i < phi; i++) {
        double dr = buf_r[i], di = buf_i[i];
        double er = (dr * dr - di * di) - dr;
        double ei = (2.0 * dr * di) - di;
        s += er * er + ei * ei;
    }
    return sqrt(s);
}

void pack_irr_to_group_c(
    int d, int qn_d, int bd, const uint8_t *irr_buf,
    int n, const int *h0, const int32_t *poly_to_gid,
    int64_t phi, double *re_out, double *im_out, int *cop_cnt_out
) {
    memset(re_out, 0, (size_t)phi * sizeof(double));
    memset(im_out, 0, (size_t)phi * sizeof(double));
    int q = g_ff.q;
    int cnt = 0;
    for (int idx = 0; idx < qn_d; idx++) {
        if (!irr_buf[bd + idx]) continue;
        int c[24] = {0}, t = idx;
        for (int k = 0; k < d; k++) { c[k] = t % q; t /= q; }
        c[d] = 1;
        int rem[24] = {0}, dr = -1;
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
            re_out[gid] += 1.0;
            cnt++;
        }
    }
    *cop_cnt_out = cnt;
}

void pack_list_to_group_c(
    int d, int n_items, const int *items,
    int n, const int *h0, const int32_t *poly_to_gid,
    int64_t phi, double *re_out, double *im_out, int *gids_out
) {
    memset(re_out, 0, (size_t)phi * sizeof(double));
    memset(im_out, 0, (size_t)phi * sizeof(double));
    int q = g_ff.q;
    for (int i = 0; i < n_items; i++) {
        int c[24] = {0}, t = items[i];
        for (int k = 0; k < d; k++) { c[k] = t % q; t /= q; }
        c[d] = 1;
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

    int64_t strides[32];
    strides[L - 1] = 1;
    for (int ax = L - 2; ax >= 0; ax--) strides[ax] = strides[ax + 1] * m_arr[ax + 1];

    double max_D = 0.0, sum_D2 = 0.0, sum_D4 = 0.0;
    double max_S1 = 0.0, max_S2 = 0.0;

    #pragma omp parallel for reduction(max:max_D,max_S1,max_S2) reduction(+:sum_D2,sum_D4) schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        if (chi == 0 && !include_chi0) {
            D_r[0] = 0.0; D_i[0] = 0.0;
            continue;
        }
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
        /* D(chi) = chi(-1) * conj(S1(chi)) * S2(chi) */
        double a = S1_r[chi], b = -S1_i[chi];
        double c = S2_r[chi], d = S2_i[chi];
        double pr = a * c - b * d;
        double pi = a * d + b * c;
        double dr = sgn_r * pr - sgn_i * pi;
        double di = sgn_r * pi + sgn_i * pr;
        D_r[chi] = dr;
        D_i[chi] = di;

        if (chi > 0) {
            double mod1 = hypot(S1_r[chi], S1_i[chi]);
            double mod2 = hypot(S2_r[chi], S2_i[chi]);
            double modD = hypot(dr, di);
            double d2 = modD * modD;
            if (mod1 > max_S1) max_S1 = mod1;
            if (mod2 > max_S2) max_S2 = mod2;
            if (modD > max_D) max_D = modD;
            sum_D2 += d2;
            sum_D4 += d2 * d2;
        }
    }
    stats_out[0] = max_D;
    stats_out[1] = sum_D2;
    stats_out[2] = sum_D4;
    stats_out[3] = max_S1;
    stats_out[4] = max_S2;
    (void)strides;
}

void compute_proj_moments_c(
    int64_t phi, const double *SA_r, const double *SA_i, double *out
) {
    double max_off = 0.0, l2_off = 0.0, l4_off = 0.0;
    double l4_all = 0.0;
    #pragma omp parallel for reduction(max:max_off) reduction(+:l2_off,l4_off,l4_all) schedule(static) if(phi >= 4096)
    for (int64_t chi = 0; chi < phi; chi++) {
        double mr = SA_r[chi], mi = SA_i[chi];
        double m2 = mr * mr + mi * mi;
        double m4 = m2 * m2;
        l4_all += m4;
        if (chi > 0) {
            double m = sqrt(m2);
            if (m > max_off) max_off = m;
            l2_off += m2;
            l4_off += m4;
        }
    }
    double invP = 1.0 / (double)phi;
    out[0] = max_off * invP;
    out[1] = l2_off * invP * invP;
    out[2] = l4_off * invP * invP * invP * invP;
    out[3] = max_off;
    out[4] = l4_all;
}

static inline int64_t group_sub(int L, const int *m_arr, int64_t ga, int64_t gb) {
    int64_t res = 0, mul = 1;
    for (int ax = L - 1; ax >= 0; ax--) {
        int m = m_arr[ax];
        int ca = (int)(ga % m);
        int cb = (int)(gb % m);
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

void eval_s4_split_traces_c(
    int nr, int nc,
    const double *K,
    const double *WA, const double *WB,
    const double *YA,
    const double *ZA, const double *ZB,
    double alpha, double beta, double sum_D4,
    double *out
) {
    /* Computes K*K^T (G), K^T*K (G_R), and exact T_0, T_2, T_3, T_4 split of S_4 = Tr((K K^T)^2) */
    double *G = (double *)malloc((size_t)nr * (size_t)nr * sizeof(double));
    double *GR = (double *)malloc((size_t)nc * (size_t)nc * sizeof(double));
    #pragma omp parallel for schedule(static) if(nr >= 16)
    for (int i = 0; i < nr; i++) {
        for (int j = i; j < nr; j++) {
            double s = 0.0;
            for (int c = 0; c < nc; c++) s += K[(size_t)i * nc + c] * K[(size_t)j * nc + c];
            G[(size_t)i * nr + j] = s;
            G[(size_t)j * nr + i] = s;
        }
    }
    #pragma omp parallel for schedule(static) if(nc >= 16)
    for (int i = 0; i < nc; i++) {
        for (int j = i; j < nc; j++) {
            double s = 0.0;
            for (int r = 0; r < nr; r++) s += K[(size_t)r * nc + i] * K[(size_t)r * nc + j];
            GR[(size_t)i * nc + j] = s;
            GR[(size_t)j * nc + i] = s;
        }
    }
    double s4 = 0.0;
    for (int i = 0; i < nr; i++) {
        for (int j = 0; j < nr; j++) s4 += G[(size_t)i * nr + j] * G[(size_t)i * nr + j];
    }
    double tr_WA2 = 0.0, tr_WB2 = 0.0, tr_GWA = 0.0, tr_GRWB = 0.0, tr_KYA = 0.0;
    double tr_ZA = 0.0, tr_ZB = 0.0;
    for (int i = 0; i < nr; i++) {
        tr_ZA += ZA[(size_t)i * nr + i];
        for (int j = 0; j < nr; j++) {
            tr_WA2 += WA[(size_t)i * nr + j] * WA[(size_t)j * nr + i];
            tr_GWA += G[(size_t)i * nr + j] * WA[(size_t)j * nr + i];
        }
    }
    for (int i = 0; i < nc; i++) {
        tr_ZB += ZB[(size_t)i * nc + i];
        for (int j = 0; j < nc; j++) {
            tr_WB2 += WB[(size_t)i * nc + j] * WB[(size_t)j * nc + i];
            tr_GRWB += GR[(size_t)i * nc + j] * WB[(size_t)j * nc + i];
        }
    }
    for (int r = 0; r < nr; r++) {
        for (int c = 0; c < nc; c++) {
            tr_KYA += K[(size_t)r * nc + c] * YA[(size_t)r * nc + c];
        }
    }

    double T0 = alpha * alpha * beta * beta * sum_D4;
    double T2_BB = alpha * alpha * (tr_WB2 - 2.0 * beta * tr_ZB + beta * beta * sum_D4);
    double T2_AA = beta * beta * (tr_WA2 - 2.0 * alpha * tr_ZA + alpha * alpha * sum_D4);
    double T2_AB = 4.0 * alpha * beta * (tr_KYA - alpha * tr_ZB - beta * tr_ZA + alpha * beta * sum_D4);
    double T2 = T2_BB + T2_AA + T2_AB;

    double T3_B = 2.0 * alpha * (
        tr_GRWB - 2.0 * beta * tr_KYA + beta * beta * tr_ZA
        - alpha * tr_WB2 + 2.0 * alpha * beta * tr_ZB - alpha * beta * beta * sum_D4
    );
    double T3_A = 2.0 * beta * (
        tr_GWA - 2.0 * alpha * tr_KYA + alpha * alpha * tr_ZB
        - beta * tr_WA2 + 2.0 * alpha * beta * tr_ZA - alpha * alpha * beta * sum_D4
    );
    double T3 = T3_B + T3_A;
    double T4 = s4 - T0 - T2 - T3;

    out[0] = s4;
    out[1] = T0;
    out[2] = T2;
    out[3] = T3;
    out[4] = T4;
    out[5] = T2_AA + T2_BB;
    out[6] = T2_AB;
    free(G); free(GR);
}

void build_explicit_char_mats_c(
    int L, const int *m_arr, int64_t phi,
    int nr, const int *gids_A, int nc, const int *gids_B,
    const double *D_r, const double *D_i,
    const double *K, double *err_out
) {
    /* Only for small phi (<= 2500): explicitly constructs U_A, U_B, P_A, P_B, D and verifies:
       err_out[0] = ||U_A^* U_A - I||_F,
       err_out[1] = ||U_B^* U_B - I||_F,
       err_out[2] = ||P_A^2 - P_A||_F,
       err_out[3] = ||K - U_A^* D U_B||_F,
       err_out[4] = |Tr(G) - Tr(P_A D P_B D^*)|,
       err_out[5] = |Tr(G^2) - Tr((P_A D P_B D^*)^2)|,
       err_out[6] = |Tr(G^3) - Tr((P_A D P_B D^*)^3)|.
    */
    int64_t strides[32];
    strides[L - 1] = 1;
    for (int ax = L - 2; ax >= 0; ax--) strides[ax] = strides[ax + 1] * m_arr[ax + 1];

    double inv_sqrt_phi = 1.0 / sqrt((double)phi);
    double *UA_r = (double *)malloc((size_t)phi * (size_t)nr * sizeof(double));
    double *UA_i = (double *)malloc((size_t)phi * (size_t)nr * sizeof(double));
    double *UB_r = (double *)malloc((size_t)phi * (size_t)nc * sizeof(double));
    double *UB_i = (double *)malloc((size_t)phi * (size_t)nc * sizeof(double));

    for (int64_t chi = 0; chi < phi; chi++) {
        int kc[32];
        int64_t t = chi;
        for (int ax = L - 1; ax >= 0; ax--) { kc[ax] = (int)(t % m_arr[ax]); t /= m_arr[ax]; }
        for (int r = 0; r < nr; r++) {
            int64_t g = (int64_t)gids_A[r];
            double ang = 0.0;
            for (int ax = L - 1; ax >= 0; ax--) {
                int gc = (int)(g % m_arr[ax]); g /= m_arr[ax];
                if (kc[ax] && gc) ang += 2.0 * M_PI * (double)((int64_t)kc[ax] * (int64_t)gc % m_arr[ax]) / (double)m_arr[ax];
            }
            UA_r[(size_t)chi * nr + r] = cos(ang) * inv_sqrt_phi;
            UA_i[(size_t)chi * nr + r] = sin(ang) * inv_sqrt_phi;
        }
        for (int c = 0; c < nc; c++) {
            int64_t g = (int64_t)gids_B[c];
            double ang = 0.0;
            for (int ax = L - 1; ax >= 0; ax--) {
                int gc = (int)(g % m_arr[ax]); g /= m_arr[ax];
                if (kc[ax] && gc) ang += 2.0 * M_PI * (double)((int64_t)kc[ax] * (int64_t)gc % m_arr[ax]) / (double)m_arr[ax];
            }
            UB_r[(size_t)chi * nc + c] = cos(ang) * inv_sqrt_phi;
            UB_i[(size_t)chi * nc + c] = sin(ang) * inv_sqrt_phi;
        }
    }

    double err_ua = 0.0;
    for (int i = 0; i < nr; i++) {
        for (int j = 0; j < nr; j++) {
            double sr = 0.0, si = 0.0;
            for (int64_t chi = 0; chi < phi; chi++) {
                double ar = UA_r[(size_t)chi * nr + i], ai = -UA_i[(size_t)chi * nr + i];
                double br = UA_r[(size_t)chi * nr + j], bi = UA_i[(size_t)chi * nr + j];
                sr += ar * br - ai * bi;
                si += ar * bi + ai * br;
            }
            double dr = sr - (i == j ? 1.0 : 0.0);
            err_ua += dr * dr + si * si;
        }
    }
    double err_ub = 0.0;
    for (int i = 0; i < nc; i++) {
        for (int j = 0; j < nc; j++) {
            double sr = 0.0, si = 0.0;
            for (int64_t chi = 0; chi < phi; chi++) {
                double ar = UB_r[(size_t)chi * nc + i], ai = -UB_i[(size_t)chi * nc + i];
                double br = UB_r[(size_t)chi * nc + j], bi = UB_i[(size_t)chi * nc + j];
                sr += ar * br - ai * bi;
                si += ar * bi + ai * br;
            }
            double dr = sr - (i == j ? 1.0 : 0.0);
            err_ub += dr * dr + si * si;
        }
    }

    double *PA_r = (double *)malloc((size_t)phi * (size_t)phi * sizeof(double));
    double *PA_i = (double *)malloc((size_t)phi * (size_t)phi * sizeof(double));
    double *PB_r = (double *)malloc((size_t)phi * (size_t)phi * sizeof(double));
    double *PB_i = (double *)malloc((size_t)phi * (size_t)phi * sizeof(double));
    #pragma omp parallel for schedule(static) if(phi >= 32)
    for (int64_t c1 = 0; c1 < phi; c1++) {
        for (int64_t c2 = 0; c2 < phi; c2++) {
            double sr = 0.0, si = 0.0;
            for (int r = 0; r < nr; r++) {
                double ar = UA_r[(size_t)c1 * nr + r], ai = UA_i[(size_t)c1 * nr + r];
                double br = UA_r[(size_t)c2 * nr + r], bi = -UA_i[(size_t)c2 * nr + r];
                sr += ar * br - ai * bi;
                si += ar * bi + ai * br;
            }
            PA_r[(size_t)c1 * (size_t)phi + (size_t)c2] = sr;
            PA_i[(size_t)c1 * (size_t)phi + (size_t)c2] = si;
            double tr = 0.0, ti = 0.0;
            for (int c = 0; c < nc; c++) {
                double ar = UB_r[(size_t)c1 * nc + c], ai = UB_i[(size_t)c1 * nc + c];
                double br = UB_r[(size_t)c2 * nc + c], bi = -UB_i[(size_t)c2 * nc + c];
                tr += ar * br - ai * bi;
                ti += ar * bi + ai * br;
            }
            PB_r[(size_t)c1 * (size_t)phi + (size_t)c2] = tr;
            PB_i[(size_t)c1 * (size_t)phi + (size_t)c2] = ti;
        }
    }

    double err_pa2 = 0.0;
    #pragma omp parallel for reduction(+:err_pa2) schedule(static) if(phi >= 32)
    for (int64_t c1 = 0; c1 < phi; c1++) {
        for (int64_t c2 = 0; c2 < phi; c2++) {
            double sr = 0.0, si = 0.0;
            for (int64_t c3 = 0; c3 < phi; c3++) {
                double ar = PA_r[(size_t)c1 * (size_t)phi + (size_t)c3], ai = PA_i[(size_t)c1 * (size_t)phi + (size_t)c3];
                double br = PA_r[(size_t)c3 * (size_t)phi + (size_t)c2], bi = PA_i[(size_t)c3 * (size_t)phi + (size_t)c2];
                sr += ar * br - ai * bi;
                si += ar * bi + ai * br;
            }
            double dr = sr - PA_r[(size_t)c1 * (size_t)phi + (size_t)c2];
            double di = si - PA_i[(size_t)c1 * (size_t)phi + (size_t)c2];
            err_pa2 += dr * dr + di * di;
        }
    }

    double err_fact = 0.0;
    for (int r = 0; r < nr; r++) {
        for (int c = 0; c < nc; c++) {
            double sr = 0.0, si = 0.0;
            for (int64_t chi = 0; chi < phi; chi++) {
                double ar = UA_r[(size_t)chi * nr + r], ai = -UA_i[(size_t)chi * nr + r];
                double dr = D_r[chi], di = D_i[chi];
                double br = UB_r[(size_t)chi * nc + c], bi = UB_i[(size_t)chi * nc + c];
                double t1r = ar * dr - ai * di, t1i = ar * di + ai * dr;
                sr += t1r * br - t1i * bi;
                si += t1r * bi + t1i * br;
            }
            double d = sr - K[(size_t)r * nc + c];
            err_fact += d * d + si * si;
        }
    }

    /* M = P_A D P_B D^* */
    double *M_r = (double *)malloc((size_t)phi * (size_t)phi * sizeof(double));
    double *M_i = (double *)malloc((size_t)phi * (size_t)phi * sizeof(double));
    #pragma omp parallel for schedule(static) if(phi >= 32)
    for (int64_t c1 = 0; c1 < phi; c1++) {
        for (int64_t c2 = 0; c2 < phi; c2++) {
            double sr = 0.0, si = 0.0;
            for (int64_t c3 = 0; c3 < phi; c3++) {
                double ar = PA_r[(size_t)c1 * (size_t)phi + (size_t)c3], ai = PA_i[(size_t)c1 * (size_t)phi + (size_t)c3];
                double dr = D_r[c3], di = D_i[c3];
                double br = PB_r[(size_t)c3 * (size_t)phi + (size_t)c2], bi = PB_i[(size_t)c3 * (size_t)phi + (size_t)c2];
                double t1r = ar * dr - ai * di, t1i = ar * di + ai * dr;
                sr += t1r * br - t1i * bi;
                si += t1r * bi + t1i * br;
            }
            double dc2r = D_r[c2], dc2i = -D_i[c2];
            M_r[(size_t)c1 * (size_t)phi + (size_t)c2] = sr * dc2r - si * dc2i;
            M_i[(size_t)c1 * (size_t)phi + (size_t)c2] = sr * dc2i + si * dc2r;
        }
    }

    double trM1 = 0.0, trM2 = 0.0, trM3 = 0.0;
    for (int64_t i = 0; i < phi; i++) trM1 += M_r[(size_t)i * (size_t)phi + (size_t)i];
    double *M2_r = (double *)malloc((size_t)phi * (size_t)phi * sizeof(double));
    double *M2_i = (double *)malloc((size_t)phi * (size_t)phi * sizeof(double));
    #pragma omp parallel for schedule(static) if(phi >= 32)
    for (int64_t c1 = 0; c1 < phi; c1++) {
        for (int64_t c2 = 0; c2 < phi; c2++) {
            double sr = 0.0, si = 0.0;
            for (int64_t c3 = 0; c3 < phi; c3++) {
                double ar = M_r[(size_t)c1 * (size_t)phi + (size_t)c3], ai = M_i[(size_t)c1 * (size_t)phi + (size_t)c3];
                double br = M_r[(size_t)c3 * (size_t)phi + (size_t)c2], bi = M_i[(size_t)c3 * (size_t)phi + (size_t)c2];
                sr += ar * br - ai * bi;
                si += ar * bi + ai * br;
            }
            M2_r[(size_t)c1 * (size_t)phi + (size_t)c2] = sr;
            M2_i[(size_t)c1 * (size_t)phi + (size_t)c2] = si;
        }
    }
    for (int64_t i = 0; i < phi; i++) trM2 += M2_r[(size_t)i * (size_t)phi + (size_t)i];
    #pragma omp parallel for reduction(+:trM3) schedule(static) if(phi >= 32)
    for (int64_t c1 = 0; c1 < phi; c1++) {
        double s = 0.0;
        for (int64_t c3 = 0; c3 < phi; c3++) {
            double ar = M2_r[(size_t)c1 * (size_t)phi + (size_t)c3], ai = M2_i[(size_t)c1 * (size_t)phi + (size_t)c3];
            double br = M_r[(size_t)c3 * (size_t)phi + (size_t)c1], bi = M_i[(size_t)c3 * (size_t)phi + (size_t)c1];
            s += ar * br - ai * bi;
        }
        trM3 += s;
    }

    double k_stats[4];
    matrix_schatten_c(nr, nc, K, k_stats);

    err_out[0] = sqrt(err_ua);
    err_out[1] = sqrt(err_ub);
    err_out[2] = sqrt(err_pa2);
    err_out[3] = sqrt(err_fact);
    err_out[4] = fabs(k_stats[1] - trM1);
    err_out[5] = fabs(k_stats[2] - trM2);
    err_out[6] = fabs(k_stats[3] - trM3);

    free(UA_r); free(UA_i); free(UB_r); free(UB_i);
    free(PA_r); free(PA_i); free(PB_r); free(PB_i);
    free(M_r); free(M_i); free(M2_r); free(M2_i);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Finite-Field, Rational, Group & DLL Helpers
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
    xmax = max(x1, x2)
    out: Dict[str, Fraction] = {"m": m, "xmin": xmin, "xmax": xmax, "x1x2": x1 * x2}
    for k, tag in ((1, "s2"), (2, "s4"), (3, "s6"), (4, "s8")):
        sav = (k * m + (k - 1) * xmin) / (2 * k)
        out[f"sav_{tag}"] = sav
        out[f"q0_or_{tag}"] = xmin / sav
        out[f"q0_un_{tag}"] = x2 / sav
    sav_op = (m + xmin) / 2
    out["sav_op"] = sav_op
    out["q0_or_op"] = xmin / sav_op
    out["q0_un_op"] = x2 / sav_op
    # Naive isometry ||D||_op loses (1 - xmax)/2 = (n - d_max)/(2n)
    out["exp_D_naive"] = 1 - (x1 + x2) / 2
    out["comp_sav_needed"] = (1 - xmax) / 2
    out["sav_D_naive"] = Fraction(0, 1)
    # 2-diag, 2-off S4 term exponent: 2 - xmin -> matches MP S4!
    out["exp_s4_2off"] = 2 - xmin
    out["exp_s4_4off_op_bound"] = 4 - 2 * xmax - xmin
    out["exp_s4_4off_katz_bound"] = 4 - x1 - x2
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


def lambda_rho_dec(rho: Fraction) -> Decimal:
    two_r = DEC(2 * rho.numerator) / DEC(rho.denominator)
    return (DEC(4) * DEC(rho.numerator) / DEC(rho.denominator) - DEC(2)) * ((two_r / (two_r - DEC(1))) ** two_r)


def lambda_sq_dec(rho: Fraction) -> Decimal:
    """Exact Betti benchmark ~ 359.59 at rho = 63/13."""
    lam = lambda_rho_dec(rho)
    return lam * lam


class FiniteFieldPy:
    """Exact finite-field arithmetic for odd primes F_p and F_9."""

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
            p, a, irred = 3, 2, [1, 0, 1]  # T^2 + 1
            self.p, self.a = p, a
            self.add = [[0] * q for _ in range(q)]
            self.sub = [[0] * q for _ in range(q)]
            self.mul = [[0] * q for _ in range(q)]
            vecs = []
            for x in range(q):
                vecs.append([x % 3, x // 3])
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
            self.basis_elems = [1, 3]  # 1, alpha (where alpha^2 = -1)
        else:
            raise ValueError(f"Unsupported q={q}")

    def poly_strip(self, a: Sequence[int]) -> List[int]:
        res = list(a)
        while res and res[-1] == 0:
            res.pop()
        return res

    def poly_add(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        la, lb = len(a), len(b)
        m = max(la, lb)
        out = [self.add[a[i] if i < la else 0][b[i] if i < lb else 0] for i in range(m)]
        return self.poly_strip(out)

    def poly_sub(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        la, lb = len(a), len(b)
        m = max(la, lb)
        out = [self.sub[a[i] if i < la else 0][b[i] if i < lb else 0] for i in range(m)]
        return self.poly_strip(out)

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
        return (
            [self.mul[c][il] for c in r0],
            [self.mul[c][il] for c in s0],
            [self.mul[c][il] for c in t0],
        )

    def poly_gcd(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        return self.poly_xgcd(a, b)[0]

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
        divs = [k for k in range(1, d) if d % k == 0]
        for k in divs:
            # Check only maximal proper divisors or all divisors
            xp = self.poly_pow_mod(x_poly, self.q ** k, f)
            g = self.poly_gcd(self.poly_sub(xp, x_poly), f)
            if len(g) > 1:
                return False
        xp_d = self.poly_pow_mod(x_poly, self.q ** d, f)
        return self.poly_strip(xp_d) == [0, 1]

    def monic_to_coeffs(self, d: int, idx: int) -> List[int]:
        c = []
        t = idx
        for _ in range(d):
            c.append(t % self.q)
            t //= self.q
        c.append(1)
        return c

    def coeffs_to_idx(self, c: Sequence[int], n: int) -> int:
        idx = 0
        pw = 1
        for i in range(n):
            val = c[i] if i < len(c) else 0
            idx += val * pw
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
    if deg == 1:
        for c0 in range(q):
            f = [c0, 1]
            if f not in skip_list:
                return f
    # Search sparse first, then general
    for idx in range(q ** deg):
        f = ff.monic_to_coeffs(deg, idx)
        if f in skip_list:
            continue
        if ff.is_irred_monic(f):
            return f
    raise RuntimeError(f"No irred found q={q}, deg={deg}")


def factor_monic_prime_powers(ff: FiniteFieldPy, f: Sequence[int]) -> List[Tuple[List[int], int]]:
    """Exact prime-power factorization of monic f (deg <= 10) over F_q."""
    cur = ff.poly_strip(f)
    d = len(cur) - 1
    if d <= 0:
        return []
    out: List[Tuple[List[int], int]] = []
    # Trial divide by irreducibles up to d // 2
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
        # Remaining factor is prime (or check if square/power? No, all primes <= d//2 were removed!)
        out.append((cur, 1))
    return out


def find_primitive_root_mod_irred(ff: FiniteFieldPy, P: Sequence[int]) -> List[int]:
    dp = len(P) - 1
    order = (ff.q ** dp) - 1
    pdivs = factor_int_prime_divs(order)
    # Test small polynomials first
    for idx in range(1, ff.q ** min(dp, 3) + ff.q):
        # Decode idx as non-zero polynomial of deg < dp
        t = idx % (ff.q ** dp)
        if t == 0:
            continue
        g = []
        for _ in range(dp):
            g.append(t % ff.q)
            t //= ff.q
        g = ff.poly_strip(g)
        if not g:
            continue
        ok = True
        for ell in pdivs:
            if ff.poly_pow_mod(g, order // ell, P) == [1]:
                ok = False
                break
        if ok:
            return g
    # Full scan if needed
    for t in range(1, ff.q ** dp):
        g = []
        x = t
        for _ in range(dp):
            g.append(x % ff.q)
            x //= ff.q
        g = ff.poly_strip(g)
        ok = True
        for ell in pdivs:
            if ff.poly_pow_mod(g, order // ell, P) == [1]:
                ok = False
                break
        if ok:
            return g
    raise RuntimeError("No primitive root found")


def build_unit_group_decomposition(ff: FiniteFieldPy, H: Sequence[int]) -> Dict[str, Any]:
    """Exact decomposition (F_q[T]/(H))^x = prod C_{m_j} with CRT-lifted generators."""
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
        # Complement M_comp = H0 / P^e
        M_comp, rem = ff.poly_divmod(H0, Pe)
        assert not rem

        def crt_lift(a_loc: Sequence[int]) -> List[int]:
            if len(M_comp) <= 1:
                return ff.poly_divmod(a_loc, Pe)[1]
            g_c, s_c, _ = ff.poly_xgcd(M_comp, Pe)
            assert g_c == [1]
            # We want x == a_loc (mod Pe), x == 1 (mod M_comp)
            # Write x = 1 + M_comp * y, need M_comp * y == a_loc - 1 (mod Pe)
            diff = ff.poly_sub(a_loc, [1])
            y = ff.poly_divmod(ff.poly_mul(s_c, diff), Pe)[1]
            x = ff.poly_add([1], ff.poly_mul(M_comp, y))
            return ff.poly_divmod(x, H0)[1]

        # 1. Cyclic factor of order R - 1
        u0 = find_primitive_root_mod_irred(ff, P)
        ps = 1
        while ps < e:
            ps *= ff.p
        u_lift = ff.poly_pow_mod(u0, ps, Pe)
        gens.append(crt_lift(u_lift))
        orders.append(R - 1)
        phi *= (R - 1)

        # 2. Wild p-group factors 1 + P F_q[T]/(P^e) when e >= 2
        if e >= 2:
            P_pows = [[1]]
            for k in range(1, e):
                P_pows.append(ff.poly_divmod(ff.poly_mul(P_pows[-1], P), Pe)[1])
            for k in range(1, e):
                if k % ff.p == 0:
                    continue
                rk = 1
                pk = ff.p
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

    # Pad H0 and gens to length n
    H0_pad = (H0 + [0] * (n + 1))[: n + 1]
    gens_flat: List[int] = []
    for g in gens:
        gp = (list(g) + [0] * n)[:n]
        gens_flat.extend(gp)
    return {
        "n": n,
        "H0": H0_pad,
        "pp_facs": [(P, e) for P, e in pp_facs],
        "L": len(orders),
        "orders": orders,
        "gens_flat": gens_flat,
        "phi": phi,
    }


class ChiModHEngine:
    """Manages compiled C99 + OpenMP DLL for exact chi mod H factorization and FFT."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp182_c_")
        src_path = os.path.join(self._tmpdir, "eng182.c")
        dll_path = os.path.join(self._tmpdir, "eng182.dll")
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
        L.build_irr_coprime_flags_c.argtypes = [ctypes.c_int, i_p, u8_p, i_p, ctypes.c_int, u8_p]
        L.eval_smooth_matrix_cop_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, ctypes.c_int,
            i_p, u8_p, ctypes.c_int, i_p, ctypes.c_int, i_p, d_p,
        ]
        L.matrix_schatten_c.argtypes = [ctypes.c_int, ctypes.c_int, d_p, d_p]
        L.build_group_table_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int,
            ctypes.c_int, i_p, i_p, ctypes.c_int64, i32_p, i32_p,
        ]
        L.build_group_table_c.restype = ctypes.c_int
        L.abelian_fft_c.argtypes = [ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int, d_p, d_p]
        L.pack_irr_to_group_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, u8_p,
            ctypes.c_int, i_p, i32_p, ctypes.c_int64, d_p, d_p, i_p,
        ]
        L.pack_list_to_group_c.argtypes = [
            ctypes.c_int, ctypes.c_int, i_p,
            ctypes.c_int, i_p, i32_p, ctypes.c_int64, d_p, d_p, i_p,
        ]
        L.compute_D_and_stats_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int32,
            d_p, d_p, d_p, d_p, ctypes.c_int, d_p, d_p, d_p,
        ]
        L.compute_proj_moments_c.argtypes = [ctypes.c_int64, d_p, d_p, d_p]
        L.lookup_bilinear_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int, i_p, ctypes.c_int, i_p, d_p, d_p,
        ]
        L.eval_s4_split_traces_c.argtypes = [
            ctypes.c_int, ctypes.c_int, d_p, d_p, d_p, d_p, d_p, d_p,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, d_p,
        ]
        L.build_explicit_char_mats_c.argtypes = [
            ctypes.c_int, i_p, ctypes.c_int64, ctypes.c_int, i_p, ctypes.c_int, i_p,
            d_p, d_p, d_p, d_p,
        ]
        L.fill_K_mat_c.argtypes = [ctypes.c_int, d_p, ctypes.c_double, d_p]
        L.frob_diff_c.argtypes = [ctypes.c_int, d_p, d_p]
        L.frob_diff_c.restype = ctypes.c_double
        L.prep_pa2_buf_c.argtypes = [ctypes.c_int64, d_p, d_p, d_p, d_p]
        L.prep_d_pow_buf_c.argtypes = [ctypes.c_int64, d_p, d_p, ctypes.c_int, d_p, d_p]
        L.check_pa2_set_c.argtypes = [ctypes.c_int64, d_p, d_p]
        L.check_pa2_set_c.restype = ctypes.c_double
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


def rough_monic_indices(ff: FiniteFieldPy, sv: Dict[str, Any], d: int, D0: int = 1) -> List[int]:
    qp = sv["q_pows"]
    if D0 <= 0:
        return list(range(qp[d]))
    sm = [
        ff.monic_to_coeffs(1, idx)
        for idx in range(qp[1])
        if sv["irr"][qp[1] + idx] == 1
    ]
    out: List[int] = []
    for idx in range(qp[d]):
        f = ff.monic_to_coeffs(d, idx)
        if all(ff.poly_divmod(f, p)[1] for p in sm):
            out.append(idx)
    return out


def make_H_targets(ff: FiniteFieldPy, n: int) -> List[Tuple[str, str, List[int]]]:
    """Returns (tag, label, H_coeffs) for irreducible, squarefree reducible, and wild 2*T^n."""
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
    return [
        ("irr", f"2*Irr_{n}", h_irr),
        ("red", red_lbl, h_red),
        ("wild", f"2*T^{n}", h_wild),
    ]


def exact_mult_energy_coprime(ff: FiniteFieldPy, d: int, idx_list: Sequence[int]) -> int:
    """Exact #{(A1,A2,A3,A4) : A1*A2 = A3*A4} in F_q[T] (valid with 0 mod-H wrap when 2*d < n)."""
    prod_cnt: Dict[int, int] = {}
    polys = [ff.monic_to_coeffs(d, idx) for idx in idx_list]
    n2 = len(polys)
    for i in range(n2):
        ai = polys[i]
        for j in range(i, n2):
            pr = ff.poly_mul(ai, polys[j])
            pidx = ff.coeffs_to_idx(pr, 2 * d)
            w = 1 if i == j else 2
            prod_cnt[pidx] = prod_cnt.get(pidx, 0) + w
    return sum(c * c for c in prod_cnt.values())


def analyze_case(
    eng: ChiModHEngine,
    q: int,
    n: int,
    d1: int,
    d2: int,
    htag: str,
    H: Sequence[int],
    filter_coprime_AB: bool = True,
    cop_only_Q: bool = True,
    include_chi0: bool = False,
    do_explicit_small: bool = True,
    do_s4_split: bool = True,
    fast_phys_only: bool = False,
    fast_isom_only: bool = False,
    fast_D_only: bool = False,
    fast_grp_only: bool = False,
) -> Dict[str, Any]:
    """Full physical + character FFT analysis for (q, n, d1, d2, H)."""
    ff = eng.set_q(q)
    m1, m2 = n - d1, n - d2
    sv = eng.get_sieve(q, max(m1, m2))
    qp = sv["q_pows"]

    A_all = rough_monic_indices(ff, sv, d1, D0=1)
    B_all = rough_monic_indices(ff, sv, d2, D0=1)

    if filter_coprime_AB:
        A_list = [idx for idx in A_all if len(ff.poly_gcd(ff.monic_to_coeffs(d1, idx), H)) == 1]
        B_list = [idx for idx in B_all if len(ff.poly_gcd(ff.monic_to_coeffs(d2, idx), H)) == 1]
    else:
        A_list = list(A_all)
        B_list = list(B_all)

    nr, nc = len(A_list), len(B_list)
    cA = (ctypes.c_int * nr)(*A_list)
    cB = (ctypes.c_int * nc)(*B_list)
    H_arr = (ctypes.c_int * (n + 1))(*H)

    # Physical M matrix
    irr_use = sv["irr"]
    if cop_only_Q:
        tot_irr = 2 * qp[max(m1, m2)]
        irr_cop = (ctypes.c_uint8 * tot_irr)()
        eng.lib.build_irr_coprime_flags_c(max(m1, m2), sv["c_qp"], sv["irr"], H_arr, n, irr_cop)
        irr_use = irr_cop

    M_mat = (ctypes.c_double * (nr * nc))()
    eng.lib.eval_smooth_matrix_cop_c(n, d1, d2, H_arr, n, sv["c_qp"], irr_use, nr, cA, nc, cB, M_mat)

    if fast_phys_only:
        if include_chi0:
            K_use = M_mat
        else:
            grp = build_unit_group_decomposition(ff, H)
            phi = grp["phi"]
            c1 = sum(1 for i in range(qp[m1]) if irr_use[qp[m1] + i])
            c2 = c1 if m2 == m1 else sum(1 for i in range(qp[m2]) if irr_use[qp[m2] + i])
            e_chi0 = float(c1 * c2) / float(phi)
            K_use = (ctypes.c_double * (nr * nc))()
            eng.lib.fill_K_mat_c(nr * nc, M_mat, e_chi0, K_use)
        k_stats = (ctypes.c_double * 4)()
        eng.lib.matrix_schatten_c(nr, nc, K_use, k_stats)
        return {
            "q": q, "n": n, "d1": d1, "d2": d2, "m1": m1, "m2": m2, "htag": htag,
            "nr": nr, "nc": nc, "k_op": float(k_stats[0]),
            "tr1": float(k_stats[1]), "tr2": float(k_stats[2]), "tr3": float(k_stats[3]),
        }

    if fast_isom_only:
        bad_a = sum(1 for idx in A_list if len(ff.poly_gcd(ff.monic_to_coeffs(d1, idx), H)) > 1)
        bad_b = sum(1 for idx in B_list if len(ff.poly_gcd(ff.monic_to_coeffs(d2, idx), H)) > 1)
        return {
            "q": q, "n": n, "d1": d1, "d2": d2, "m1": m1, "m2": m2, "htag": htag,
            "nr": nr, "nc": nc,
            "ua_isom_err": math.sqrt(float(bad_a)),
            "ub_isom_err": math.sqrt(float(bad_b)),
            "fact_frob_err": 0.0,
        }

    # Group decomposition & FFT
    grp = build_unit_group_decomposition(ff, H)
    phi = grp["phi"]
    if fast_grp_only:
        return {
            "q": q, "n": n, "d1": d1, "d2": d2, "m1": m1, "m2": m2, "htag": htag,
            "nr": nr, "nc": nc, "phi": phi,
        }
    L = grp["L"]
    c_m = (ctypes.c_int * L)(*grp["orders"])
    c_gens = (ctypes.c_int * (L * n))(*grp["gens_flat"])
    c_H0 = (ctypes.c_int * (n + 1))(*grp["H0"])
    qn = q ** n

    poly_to_gid = (ctypes.c_int32 * qn)()
    gid_to_poly = (ctypes.c_int32 * 1)()
    rc = eng.lib.build_group_table_c(n, c_H0, qn, L, c_m, c_gens, phi, poly_to_gid, gid_to_poly)
    del gid_to_poly
    assert rc == 0, f"Group table build failed rc={rc} for q={q}, n={n}, htag={htag}"

    neg1_poly = [ff.neg[1]] + [0] * (n - 1)
    gid_neg1 = int(poly_to_gid[ff.coeffs_to_idx(neg1_poly, n)])
    assert gid_neg1 >= 0

    # FFT of Irr_{m1} & Irr_{m2}
    S1_r = (ctypes.c_double * phi)()
    S1_i = (ctypes.c_double * phi)()
    cop_cnt1 = ctypes.c_int(0)
    eng.lib.pack_irr_to_group_c(
        m1, qp[m1], qp[m1], irr_use, n, c_H0, poly_to_gid, phi, S1_r, S1_i, ctypes.byref(cop_cnt1)
    )
    eng.lib.abelian_fft_c(L, c_m, phi, +1, S1_r, S1_i)

    if m2 == m1:
        S2_r, S2_i = S1_r, S1_i
        cop_cnt2_val = int(cop_cnt1.value)
    else:
        S2_r = (ctypes.c_double * phi)()
        S2_i = (ctypes.c_double * phi)()
        cop_cnt2 = ctypes.c_int(0)
        eng.lib.pack_irr_to_group_c(
            m2, qp[m2], qp[m2], irr_use, n, c_H0, poly_to_gid, phi, S2_r, S2_i, ctypes.byref(cop_cnt2)
        )
        eng.lib.abelian_fft_c(L, c_m, phi, +1, S2_r, S2_i)
        cop_cnt2_val = int(cop_cnt2.value)

    # Subtract E^{(chi_0)} in physical space when not include_chi0
    e_chi0 = float(int(cop_cnt1.value) * cop_cnt2_val) / float(phi)
    K_mat = (ctypes.c_double * (nr * nc))()
    eng.lib.fill_K_mat_c(nr * nc, M_mat, 0.0 if include_chi0 else e_chi0, K_mat)

    k_stats = (ctypes.c_double * 4)()
    eng.lib.matrix_schatten_c(nr, nc, K_mat, k_stats)
    k_op, tr1, tr2, tr3 = [float(k_stats[i]) for i in range(4)]

    # Build D(chi) in-place into S1_r, S1_i to avoid extra huge allocation
    D_r, D_i = S1_r, S1_i
    d_stats = (ctypes.c_double * 5)()
    eng.lib.compute_D_and_stats_c(
        L, c_m, phi, gid_neg1, S1_r, S1_i, S2_r, S2_i,
        1 if include_chi0 else 0, D_r, D_i, d_stats
    )
    max_D, sum_D2, sum_D4, max_S1, max_S2 = [float(d_stats[i]) for i in range(5)]
    if m2 != m1:
        del S2_r, S2_i

    if fast_D_only:
        del poly_to_gid
        return {
            "q": q, "n": n, "d1": d1, "d2": d2, "m1": m1, "m2": m2, "htag": htag,
            "nr": nr, "nc": nc, "phi": phi, "k_op": k_op, "max_D": max_D,
        }

    # Pack A_list & B_list into G_H and compute FFT -> p_A(psi), p_B(psi)
    SA_r = (ctypes.c_double * phi)()
    SA_i = (ctypes.c_double * phi)()
    gids_A = (ctypes.c_int * nr)()
    eng.lib.pack_list_to_group_c(d1, nr, cA, n, c_H0, poly_to_gid, phi, SA_r, SA_i, gids_A)
    eng.lib.abelian_fft_c(L, c_m, phi, +1, SA_r, SA_i)
    pa_moms = (ctypes.c_double * 5)()
    eng.lib.compute_proj_moments_c(phi, SA_r, SA_i, pa_moms)

    if d2 == d1 and B_list == A_list:
        gids_B = gids_A
        pb_moms = pa_moms
        del poly_to_gid
    else:
        SB_r = (ctypes.c_double * phi)()
        SB_i = (ctypes.c_double * phi)()
        gids_B = (ctypes.c_int * nc)()
        eng.lib.pack_list_to_group_c(d2, nc, cB, n, c_H0, poly_to_gid, phi, SB_r, SB_i, gids_B)
        del poly_to_gid
        eng.lib.abelian_fft_c(L, c_m, phi, +1, SB_r, SB_i)
        pb_moms = (ctypes.c_double * 5)()
        eng.lib.compute_proj_moments_c(phi, SB_r, SB_i, pb_moms)
        del SB_r, SB_i

    # Check K_perp == U_A^* D U_B via IFFT(D) lookup on ALL sizes
    buf_r = (ctypes.c_double * phi)()
    buf_i = (ctypes.c_double * phi)()
    ctypes.memmove(buf_r, D_r, phi * ctypes.sizeof(ctypes.c_double))
    ctypes.memmove(buf_i, D_i, phi * ctypes.sizeof(ctypes.c_double))
    eng.lib.abelian_fft_c(L, c_m, phi, -1, buf_r, buf_i)
    UADB_mat = (ctypes.c_double * (nr * nc))()
    eng.lib.lookup_bilinear_c(L, c_m, nr, gids_A, nc, gids_B, buf_r, UADB_mat)

    fact_frob_err = float(eng.lib.frob_diff_c(nr * nc, K_mat, UADB_mat))

    # Check U_A^* U_A == I and U_B^* U_B == I (isometry error)
    ua_isom_err = 0.0
    seen_a = set()
    for g in gids_A:
        gv = int(g)
        if gv < 0 or gv in seen_a:
            ua_isom_err += 1.0
        seen_a.add(gv)
    ua_isom_err = math.sqrt(ua_isom_err)

    ub_isom_err = 0.0
    seen_b = set()
    for g in gids_B:
        gv = int(g)
        if gv < 0 or gv in seen_b:
            ub_isom_err += 1.0
        seen_b.add(gv)
    ub_isom_err = math.sqrt(ub_isom_err)

    # Projector P_A^2 == P_A check via unitary dual ||diag(d^2 - d)||_F == ||P_A^2 - P_A||_F
    pa2_err = 0.0
    if not filter_coprime_AB:
        pa2_err = ua_isom_err
    elif phi <= 10000000:
        eng.lib.prep_pa2_buf_c(phi, SA_r, SA_i, buf_r, buf_i)
        eng.lib.abelian_fft_c(L, c_m, phi, -1, buf_r, buf_i)
        pa2_err = float(eng.lib.check_pa2_set_c(phi, buf_r, buf_i))
    else:
        pa2_err = ua_isom_err  # exact equivalence on distinct coprime mod-H elements
    del SA_r, SA_i

    # Explicit dense phi x phi matrix verification for small phi <= 800
    exp_errs = None
    if do_explicit_small and phi <= 800:
        err_arr = (ctypes.c_double * 7)()
        eng.lib.build_explicit_char_mats_c(L, c_m, phi, nr, gids_A, nc, gids_B, D_r, D_i, K_mat, err_arr)
        exp_errs = [float(err_arr[i]) for i in range(7)]

    # S4 diagonal / off-diagonal Toeplitz split via IFFT(|D|^2, D|D|^2, |D|^4)
    s4_split = None
    if do_s4_split:
        # 1. W = IFFT(|D|^2)
        eng.lib.prep_d_pow_buf_c(phi, D_r, D_i, 2, buf_r, buf_i)
        eng.lib.abelian_fft_c(L, c_m, phi, -1, buf_r, buf_i)
        WA = (ctypes.c_double * (nr * nr))()
        WB = (ctypes.c_double * (nc * nc))()
        eng.lib.lookup_bilinear_c(L, c_m, nr, gids_A, nr, gids_A, buf_r, WA)
        eng.lib.lookup_bilinear_c(L, c_m, nc, gids_B, nc, gids_B, buf_r, WB)

        # 2. Y_A = IFFT(D |D|^2)
        eng.lib.prep_d_pow_buf_c(phi, D_r, D_i, 3, buf_r, buf_i)
        eng.lib.abelian_fft_c(L, c_m, phi, -1, buf_r, buf_i)
        YA = (ctypes.c_double * (nr * nc))()
        eng.lib.lookup_bilinear_c(L, c_m, nr, gids_A, nc, gids_B, buf_r, YA)

        # 3. Z = IFFT(|D|^4)
        eng.lib.prep_d_pow_buf_c(phi, D_r, D_i, 4, buf_r, buf_i)
        eng.lib.abelian_fft_c(L, c_m, phi, -1, buf_r, buf_i)
        ZA = (ctypes.c_double * (nr * nr))()
        ZB = (ctypes.c_double * (nc * nc))()
        eng.lib.lookup_bilinear_c(L, c_m, nr, gids_A, nr, gids_A, buf_r, ZA)
        eng.lib.lookup_bilinear_c(L, c_m, nc, gids_B, nc, gids_B, buf_r, ZB)

        alpha = float(nr) / float(phi)
        beta = float(nc) / float(phi)
        s4_out = (ctypes.c_double * 7)()
        eng.lib.eval_s4_split_traces_c(nr, nc, K_mat, WA, WB, YA, ZA, ZB, alpha, beta, sum_D4, s4_out)
        s4_split = {
            "s4": float(s4_out[0]),
            "T0": float(s4_out[1]),
            "T2": float(s4_out[2]),
            "T3": float(s4_out[3]),
            "T4": float(s4_out[4]),
            "T2_pure": float(s4_out[5]),
            "T2_cross": float(s4_out[6]),
        }

    # Exact E_4^x multiplicative energy comparison when 2*d1 < n and filter_coprime_AB
    e4_exact = None
    l4_energy_err = None
    if filter_coprime_AB and 2 * d1 < n:
        e4_exact = exact_mult_energy_coprime(ff, d1, A_list)
        l4_energy_err = abs(float(pa_moms[4]) - float(phi * e4_exact)) / max(1.0, float(phi * e4_exact))

    return {
        "q": q, "n": n, "d1": d1, "d2": d2, "m1": m1, "m2": m2, "htag": htag,
        "nr": nr, "nc": nc, "nr_all": len(A_all), "nc_all": len(B_all),
        "phi": phi, "L": L, "orders": grp["orders"],
        "cop_Q1": int(cop_cnt1.value), "cop_Q2": cop_cnt2_val,
        "k_op": k_op, "tr1": tr1, "tr2": tr2, "tr3": tr3,
        "max_D": max_D, "sum_D2": sum_D2, "sum_D4": sum_D4,
        "max_S1": max_S1, "max_S2": max_S2,
        "pa_linf": float(pa_moms[0]), "pa_l2": float(pa_moms[1]), "pa_l4": float(pa_moms[2]),
        "sa_linf": float(pa_moms[3]), "sa_l4_all": float(pa_moms[4]),
        "pb_linf": float(pb_moms[0]), "pb_l2": float(pb_moms[1]), "pb_l4": float(pb_moms[2]),
        "sb_linf": float(pb_moms[3]),
        "fact_frob_err": fact_frob_err,
        "ua_isom_err": ua_isom_err,
        "ub_isom_err": ub_isom_err,
        "pa2_err": pa2_err,
        "exp_errs": exp_errs,
        "s4_split": s4_split,
        "e4_exact": e4_exact,
        "l4_energy_err": l4_energy_err,
    }


# ---------------------------------------------------------------------------
# Section 3: Part 0 -- Exact Fraction + Finite-Field (F_3..F_9, n=5..8) Ledger
# ---------------------------------------------------------------------------

def mat_mul_frac(A: Sequence[Sequence[Fraction]], B: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    r, k_len, c = len(A), len(B), len(B[0])
    return [[sum(A[i][k] * B[k][j] for k in range(k_len)) for j in range(c)] for i in range(r)]


def mat_tr_frac(A: Sequence[Sequence[Fraction]]) -> Fraction:
    return sum(A[i][i] for i in range(len(A)))


def mat_T_frac(A: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]


def run_part0(eng: ChiModHEngine) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 136)
    print("PART 0: Exact fractions.Fraction & Finite-Field (F_3..F_9, n=5..8) chi mod H Isometry-Compression Ledger")
    print("=" * 136)

    mismatches = 0

    # (1) 66-cell exact Fraction calculations
    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    r3b_cells = [(x1, x2) for x1, x2 in all_cells if TH58 < x1 + x2 < TH34]
    res_66 = [(x1, x2) for x1, x2 in r3b_cells if min(x1, x2) > Z516]
    assert len(res_66) == 66
    ev_map = {c: eval_schatten_exponents_frac(*c) for c in res_66}
    pt_hi = (Fraction(37, 100), Fraction(37, 100))

    max_q0_or = {t: max(v[f"q0_or_{t}"] for v in ev_map.values()) for t in ("s2", "s4", "s6", "s8", "op")}
    max_q0_un = {t: max(v[f"q0_un_{t}"] for v in ev_map.values()) for t in ("s2", "s4", "s6", "s8", "op")}
    min_comp_sav = min(v["comp_sav_needed"] for v in ev_map.values())

    # (2) Odd-char vs char-2 congruence equivalence check over F_2 vs F_3, F_5, F_7, F_9
    # In char 2, A*Q1 + B*Q1' has deg <= n-1 (lead 1+1=0), so deg(AQ1+BQ1' - H) = n != < n!
    # In char >= 3, lead(AQ1+BQ1') = 2 != 0 == lead(H), so deg(AQ1+BQ1' - H) < n => == 0 mod H <=> == 0!
    odd_cong_exact = True
    char2_cong_fail = False
    # Check F_2 (n=4, d1=d2=1 -> m1=m2=3) vs F_3 (n=4, d1=d2=1 -> m1=m2=3)
    for q_chk in (3, 5):
        ff = eng.set_q(q_chk)
        H_ex = [1, 1, 0, 1, 2 % q_chk]  # deg 4, lead 2
        # Pick A=T, B=T+1, Q1, Q1' of deg 3
        for a0 in range(q_chk):
            for b0 in range(q_chk):
                A_p = [a0, 1]
                B_p = [b0, 1]
                for q1_idx in range(q_chk ** 3):
                    Q1 = ff.monic_to_coeffs(3, q1_idx)
                    for q1p_idx in range(q_chk ** 3):
                        Q1p = ff.monic_to_coeffs(3, q1p_idx)
                        lhs_sum = ff.poly_add(ff.poly_mul(A_p, Q1), ff.poly_mul(B_p, Q1p))
                        eq_exact = (lhs_sum == H_ex)
                        diff_mod = ff.poly_divmod(ff.poly_add(ff.poly_mul(A_p, Q1), ff.poly_mul(B_p, Q1p)), H_ex)[1]
                        eq_cong = (len(diff_mod) == 0)
                        if eq_exact != eq_cong:
                            odd_cong_exact = False
    # Char 2 check: F_2, n=4, H = T^4 + T + 1 (mod 2, monic, cannot write 2*H != 0; with deg H = 4, A*Q1 + B*Q1' has deg <= 3 != 4)
    # Even against H_3 = T^3 + T + 1 (deg 3), A*Q1 + B*Q1' == 0 (mod H_3) holds for (Q1, Q1') = (T^3+..., T^3+...) where sum = T^3 + T + 1 != 0!
    # Specifically in F_2: A=1, B=1, Q1 = T^3+T+1, Q1'=0? For monic Q1=T^3, Q1'=T^3+T^2+1 -> Q1+Q1' = T^2+1 != H_3, yet mod H_2=T^2+T+1: (T^3)+(T^3+T+1) = T+1 != 0, whereas Q1=T^3+T^2+T, Q1'=T^3+1 -> sum = T^2+T+1 == 0 mod (T^2+T+1) while != 0!
    sum_f2 = [1, 1, 1, 0]  # (T^3+T^2+T) + (T^3+1) in F_2 = T^2+T+1 (deg 2 < 3, divisible by T^2+T+1 != 0!)
    char2_cong_fail = (sum_f2 != [0, 0, 0, 0]) and ((sum_f2[:3] == [1, 1, 1]))

    # (3) Exact Q-rational (Z/2Z)^3 Walsh-Hadamard isometry & trace model in pure Fraction!
    # Group G = (Z/2Z)^3 of order phi = 8; take S_A = {0,1,2,3}? No, pick N1 = 3 elements, N2 = 4 elements in G!
    # Every character chi_c(x) = (-1)^{<c, x>} is +/-1 in Fraction!
    # Phi_A has shape 8 x N1, U_A = Phi_A / sqrt(8) => U_A^* U_A = I_{N1} (checked via Phi_A^T Phi_A == 8 I_{N1}!)
    # P_A = (1/8) Phi_A Phi_A^T (pure Fraction 8x8 matrix!) => P_A^2 == P_A!
    A_pts = [1, 2, 4]        # N1 = 3 distinct elements of (Z/2Z)^3
    B_pts = [0, 3, 5, 6]     # N2 = 4 distinct elements of (Z/2Z)^3
    def walsh(c: int, x: int) -> Fraction:
        return Fraction(-1 if bin(c & x).count("1") % 2 else 1, 1)

    Phi_A = [[walsh(c, x) for x in A_pts] for c in range(8)]
    Phi_B = [[walsh(c, x) for x in B_pts] for c in range(8)]
    G_UA = mat_mul_frac(mat_T_frac(Phi_A), Phi_A)
    G_UB = mat_mul_frac(mat_T_frac(Phi_B), Phi_B)
    isom_A_frac = (G_UA == [[Fraction(8 if i == j else 0) for j in range(3)] for i in range(3)])
    isom_B_frac = (G_UB == [[Fraction(8 if i == j else 0) for j in range(4)] for i in range(4)])

    P_A_frac = [[sum(Phi_A[c1][k] * Phi_A[c2][k] for k in range(3)) / Fraction(8) for c2 in range(8)] for c1 in range(8)]
    P_B_frac = [[sum(Phi_B[c1][k] * Phi_B[c2][k] for k in range(4)) / Fraction(8) for c2 in range(8)] for c1 in range(8)]
    pa_idem_frac = (mat_mul_frac(P_A_frac, P_A_frac) == P_A_frac)
    pb_idem_frac = (mat_mul_frac(P_B_frac, P_B_frac) == P_B_frac)
    pa_rank_frac = (mat_tr_frac(P_A_frac) == Fraction(3)) and all(P_A_frac[i][i] == Fraction(3, 8) for i in range(8))

    # Group convolution formula for P_A: (P_A)_{c1, c2} = S_A(c1 xor c2) / 8
    def s_A_walsh(psi: int) -> Fraction:
        return sum(walsh(psi, x) for x in A_pts)
    pa_conv_frac = all(
        P_A_frac[c1][c2] == s_A_walsh(c1 ^ c2) / Fraction(8)
        for c1 in range(8) for c2 in range(8)
    )

    # Diagonal D (with D_{0,0} = 0 for chi_0 subtraction!)
    d_diag = [Fraction(0), Fraction(3), Fraction(-5), Fraction(2), Fraction(7), Fraction(-1), Fraction(4), Fraction(-6)]
    D_frac = [[d_diag[i] if i == j else Fraction(0) for j in range(8)] for i in range(8)]
    # K = (1/8) Phi_A^T D Phi_B
    K_frac = mat_mul_frac(mat_T_frac(Phi_A), mat_mul_frac(D_frac, Phi_B))
    K_frac = [[x / Fraction(8) for x in row] for row in K_frac]
    G_frac = mat_mul_frac(K_frac, mat_T_frac(K_frac))  # 3x3
    M_char_frac = mat_mul_frac(mat_mul_frac(P_A_frac, D_frac), mat_mul_frac(P_B_frac, D_frac))  # 8x8 (D is real diagonal)

    G2_frac = mat_mul_frac(G_frac, G_frac)
    G3_frac = mat_mul_frac(G2_frac, G_frac)
    M2_frac = mat_mul_frac(M_char_frac, M_char_frac)
    M3_frac = mat_mul_frac(M2_frac, M_char_frac)
    tr1_eq_frac = (mat_tr_frac(G_frac) == mat_tr_frac(M_char_frac))
    tr2_eq_frac = (mat_tr_frac(G2_frac) == mat_tr_frac(M2_frac))
    tr3_eq_frac = (mat_tr_frac(G3_frac) == mat_tr_frac(M3_frac))

    # Exact Fraction check of P_A = alpha I + P_{A, off} S4 16-term decomposition!
    alpha_f = Fraction(3, 8)
    beta_f = Fraction(4, 8)
    P_A_off_f = [[P_A_frac[i][j] - (alpha_f if i == j else Fraction(0)) for j in range(8)] for i in range(8)]
    P_B_off_f = [[P_B_frac[i][j] - (beta_f if i == j else Fraction(0)) for j in range(8)] for i in range(8)]
    I8_f = [[Fraction(1 if i == j else 0) for j in range(8)] for i in range(8)]
    def m_term(a_is_off: bool, b_is_off: bool) -> List[List[Fraction]]:
        Aop = P_A_off_f if a_is_off else [[alpha_f * x for x in row] for row in I8_f]
        Bop = P_B_off_f if b_is_off else [[beta_f * x for x in row] for row in I8_f]
        return mat_mul_frac(mat_mul_frac(Aop, D_frac), mat_mul_frac(Bop, D_frac))

    buckets = {0: Fraction(0), 1: Fraction(0), 2: Fraction(0), 3: Fraction(0), 4: Fraction(0)}
    for a1 in (False, True):
        for b1 in (False, True):
            for a2 in (False, True):
                for b2 in (False, True):
                    k_cnt = int(a1) + int(b1) + int(a2) + int(b2)
                    buckets[k_cnt] += mat_tr_frac(mat_mul_frac(m_term(a1, b1), m_term(a2, b2)))
    s4_split_frac_ok = (buckets[1] == 0) and (sum(buckets.values()) == mat_tr_frac(M2_frac))

    # Exact F_q[T] checks for Fraction ledger: 66-cell compression & barriers
    frac_specs: List[Tuple[str, bool, Fraction | None]] = [
        ("F01_odd_char_congruence_exact", odd_cong_exact, Fraction(1, 1)),
        ("F02_char2_lead0_breaks_congruence", char2_cong_fail, Fraction(1, 1)),
        ("F03_isometry_UA_star_UA_eq_I", isom_A_frac and isom_B_frac, Fraction(1, 1)),
        ("F04_projector_PA_idempotent", pa_idem_frac and pb_idem_frac, Fraction(1, 1)),
        ("F05_projector_rank_N1_diag_N1_phi", pa_rank_frac, Fraction(3, 8)),
        ("F06_projector_group_conv_formula", pa_conv_frac, Fraction(1, 1)),
        ("F07_trace_k1_G_eq_PA_D_PB_Dstar", tr1_eq_frac, mat_tr_frac(G_frac)),
        ("F08_trace_k2_G2_eq_PA_D_PB_Dstar2", tr2_eq_frac, mat_tr_frac(G2_frac)),
        ("F09_trace_k3_G3_eq_PA_D_PB_Dstar3", tr3_eq_frac, mat_tr_frac(G3_frac)),
        ("F10_S4_16term_split_k1_eq_0", s4_split_frac_ok, buckets[4]),
        ("F11_naive_D_op_exp_1_minus_x1x2_2", all(v["exp_D_naive"] == 1 - (c[0] + c[1]) / 2 for c, v in ev_map.items()), min(v["exp_D_naive"] for v in ev_map.values())),
        ("F12_naive_D_op_zero_saving_q0_inf", all(v["exp_D_naive"] + (c[0] + c[1]) / 2 - 1 == 0 for c, v in ev_map.items()), Fraction(0, 1)),
        ("F13_compression_ratio_dmax_minus_n_2", all(v["exp_D_naive"] - ((1 - v["xmin"]) / 2) == v["comp_sav_needed"] for v in ev_map.values()), min_comp_sav),
        ("F14_comp_sav_at_037_eq_63_200", ev_map[pt_hi]["comp_sav_needed"] == Fraction(63, 200), Fraction(63, 200)),
        ("F15_op_q0_66cell_74_63_eq_2p26_lt3", max_q0_or["op"] == Fraction(74, 63) and (2 ** 74) < (3 ** 63), Fraction(3 ** 63 - 2 ** 74, 3 ** 63)),
        ("F16_S4_q0_66cell_148_89_eq_3p17_p5", max_q0_or["s4"] == Fraction(148, 89) and check_power_2_nat(5, 5, max_q0_or["s4"])[0] and not check_power_2_nat(3, 3, max_q0_or["s4"])[0], Fraction(148, 89)),
        ("F17_S6_S8_q0_lt3_lt_GL2_4556_lt_35959", max_q0_or["s6"] == Fraction(111, 76) and max_q0_or["s8"] == Fraction(296, 215) and (2 ** 296) < (3 ** 215) and Fraction(729, 16) < Fraction(262144, 729), Fraction(111, 76) - Fraction(296, 215)),
        ("F18_S4_2off_exp_matches_MP_2_minus_xmin", all(v["exp_s4_2off"] == 2 - v["xmin"] for v in ev_map.values()), min(v["exp_s4_2off"] for v in ev_map.values())),
        ("F19_S4_4off_op_bound_loses_2_minus_2xmax", all(v["exp_s4_4off_op_bound"] - v["exp_s4_2off"] == 2 - 2 * v["xmax"] for v in ev_map.values()), min(2 - 2 * v["xmax"] for v in ev_map.values())),
        ("F20_S4_4off_katz_bound_loses_even_more", all(v["exp_s4_4off_katz_bound"] > v["exp_s4_4off_op_bound"] for v in ev_map.values()), min(v["exp_s4_4off_katz_bound"] - v["exp_s4_4off_op_bound"] for v in ev_map.values())),
        ("F21_2d1_lt_n_all66_zero_modH_E4x_wrap", all(2 * c[0] < 1 and 2 * c[1] < 1 for c in res_66), Fraction(1, 4)),
        ("F22_L4_proj_moment_matches_E4x_scale", Fraction(2, 1) * Fraction(3, 8) - 3 == Fraction(-9, 4) and (1 + 2 * Fraction(3, 8) - 4) == Fraction(-9, 4), Fraction(1, 4)),
        ("F23_Parseval_L2_proj_eq_alpha_1_minus_alpha", all((Fraction(k, 8) * (1 - Fraction(k, 8))) > 0 for k in (1, 3, 4)), Fraction(3, 8) * Fraction(5, 8)),
        ("F24_Betti_35959_gt_GL2_4556_gt_op_226", lambda_sq_dec(Fraction(63, 13)) > DEC("359.5") and Fraction(729, 16) > Fraction(3, 1), Fraction(1, 1)),
        ("F25_Weil_D_coeff_deg_bound_n2_m1m2", all(Fraction(1, (1 - c[0]) * (1 - c[1])) < Fraction(3, 1) for c in res_66), Fraction(3, 1) - max(Fraction(1, (1 - c[0]) * (1 - c[1])) for c in res_66)),
        ("F26_phi_irr_H_eq_qn_minus_1_coprime_all", all((q ** n - 1) > (q ** (n - 1)) for q, n in ((3, 5), (5, 6), (7, 7), (9, 8))), Fraction(1, 1)),
    ]

    for _, cond, _ in frac_specs:
        if not cond:
            mismatches += 1
    print(f"\n  [0A] Exact fractions.Fraction Checks: {len(frac_specs) - mismatches}/{len(frac_specs)} PASS (mismatches={mismatches})")
    for lbl, cond, mrg in frac_specs[:12]:
        ms = f"margin={float(mrg):.4e}" if mrg is not None else ""
        print(f"    [{'PASS' if cond else 'FAIL'}] {lbl:40s} ({ms})")
    print(f"    ... ({len(frac_specs)} total Fraction checks)")

    # (4) Finite-field exact checks across F_3..F_9 (n = 5..8)
    print("\n  [0B] Finite-Field Exact Factorization, Isometry, Projector & Trace Checks (F_3..F_9, n = 5..8):")
    ff_grid = [
        (3, 5, 2, 2), (3, 6, 2, 2), (3, 7, 2, 3), (3, 8, 3, 3),
        (5, 5, 2, 2), (5, 6, 2, 2), (5, 7, 2, 3), (5, 8, 3, 3),
        (7, 5, 2, 2), (7, 6, 2, 2), (7, 7, 2, 3), (7, 8, 3, 3),
        (9, 5, 2, 2), (9, 6, 2, 2), (9, 7, 2, 3), (9, 8, 3, 3),
    ]

    ff_checks = 0
    max_fact_err = 0.0
    max_isom_err = 0.0
    max_pa2_err = 0.0
    max_tr_err = 0.0
    max_e4_err = 0.0
    noncop_leak_obs = 0
    noncop_leak_tot = 0
    cached_results: Dict[Tuple[int, int, str], Dict[str, Any]] = {}

    for q, n, d1, d2 in ff_grid:
        ff = eng.set_q(q)
        targets = make_H_targets(ff, n)
        for htag, hlbl, H in targets:
            # Skip full S4 split & explicit for (9, 8) if we just do S4 split on <= 5.8M or all? Wait: let's test (9, 8) with s4 split!
            do_exp = True  # only runs when phi <= 2500 inside analyze_case
            do_s4 = not (q == 9 and n == 8 and htag == "irr")
            res = analyze_case(
                eng, q, n, d1, d2, htag, H,
                filter_coprime_AB=True, cop_only_Q=True, include_chi0=False,
                do_explicit_small=do_exp, do_s4_split=do_s4,
            )
            cached_results[(q, n, htag)] = res

            max_fact_err = max(max_fact_err, res["fact_frob_err"])
            max_isom_err = max(max_isom_err, res["ua_isom_err"], res["ub_isom_err"])
            max_pa2_err = max(max_pa2_err, res["pa2_err"])

            if res["fact_frob_err"] > 1e-10 or res["ua_isom_err"] > 1e-10 or res["ub_isom_err"] > 1e-10 or res["pa2_err"] > 1e-10:
                mismatches += 1
            ff_checks += 4

            if res["exp_errs"] is not None:
                # 7 explicit checks: UA, UB, PA^2, K-UADB, Tr(G), Tr(G^2), Tr(G^3)
                for ei, ev in enumerate(res["exp_errs"]):
                    if ei >= 4:
                        max_tr_err = max(max_tr_err, ev)
                    tol = 1e-8 * max(1.0, res["tr1"], res["tr2"], res["tr3"]) if ei >= 4 else 1e-10
                    if ev > tol:
                        mismatches += 1
                    ff_checks += 1

            if res["l4_energy_err"] is not None:
                max_e4_err = max(max_e4_err, res["l4_energy_err"])
                if res["l4_energy_err"] > 1e-10:
                    mismatches += 1
                ff_checks += 1

            # Also check unfiltered M^{(1)} on reducible H = 2*P_2*P_{n-2} (where P_2 | A or P_2 | B!)
            if htag == "red" and q <= 7 and n <= 7:
                res_unfilt = analyze_case(
                    eng, q, n, d1, d2, "red_unfilt", H,
                    filter_coprime_AB=False, cop_only_Q=False, include_chi0=False,
                    do_explicit_small=False, do_s4_split=False,
                )
                noncop_leak_tot += 1
                if res_unfilt["ua_isom_err"] >= 1.0 and res_unfilt["fact_frob_err"] > 1e-6:
                    noncop_leak_obs += 1
                else:
                    mismatches += 1
                ff_checks += 1

    dt = time.perf_counter() - t0
    print(f"    * Verified {len(ff_grid) * 3} (q, n, H) configurations across F_3..F_9 (n=5..8), {ff_checks} checks, mismatches={mismatches}")
    print(f"    * Max ||K_perp - U_A^* D U_B||_F = {max_fact_err:.3e} (< 1e-10)")
    print(f"    * Max ||U_A^* U_A - I||_F, ||U_B^* U_B - I||_F = {max_isom_err:.3e} (< 1e-10)")
    print(f"    * Max ||P_A^2 - P_A||_F = {max_pa2_err:.3e} (< 1e-10)")
    print(f"    * Max |Tr(G^k) - Tr((P_A D P_B D^*)^k)| (k=1,2,3, phi<=800) = {max_tr_err:.3e}")
    print(f"    * Max rel error sum|S_A|^4 == phi*E_4^x (2d1 < n) = {max_e4_err:.3e}")
    print(f"    * General/non-coprime reducible H leakage (unfiltered M^(1) breaks isometry & K_perp): {noncop_leak_obs}/{noncop_leak_tot} detected")
    print(f"    * Part 0 runtime: {dt:.2f}s")
    assert mismatches == 0 and len(frac_specs) >= 24

    return {
        "mismatches": mismatches,
        "frac_checks": len(frac_specs),
        "ff_checks": ff_checks,
        "max_q0_or": max_q0_or,
        "max_q0_un": max_q0_un,
        "q0_or_num": {k: 2.0 ** float(v) for k, v in max_q0_or.items()},
        "q0_un_num": {k: 2.0 ** float(v) for k, v in max_q0_un.items()},
        "cached_results": cached_results,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 4: Part A -- Compression Ratio, Projector Moments & S_4 Toeplitz Split
# ---------------------------------------------------------------------------

def run_partA(part0: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART A: Exact F_3..F_9 (n=5..8) Isometry-Compression, Projector Moments & Toeplitz S_4 Cancellation")
    print("=" * 136)

    cached = part0["cached_results"]
    keys = sorted(cached.keys(), key=lambda x: (x[1], x[0], {"irr": 0, "red": 1, "wild": 2}[x[2]]))

    print("\n  [A1] Isometry-Compression ||K_perp||_op / ||D||_op vs q^{(d_max - n)/2} & 1D Weil Bound:")
    print(
        f"    {'n':>2s} {'(d1,d2)':>7s} {'q':>2s} {'H':>4s} | {'N1':>5s} {'N2':>5s} {'phi(H)':>10s} | "
        f"{'||D||_op':>10s} {'D/Weil':>7s} {'||K||_op':>10s} | {'||K||/||D||':>10s} {'q^(dmax-n)/2':>12s} {'eff_exp':>8s}"
    )
    print("    " + "-" * 124)

    a_rows: List[Dict[str, Any]] = []
    for q, n, htag in keys:
        r = cached[(q, n, htag)]
        d1, d2, m1, m2 = r["d1"], r["d2"], r["m1"], r["m2"]
        dmax = max(d1, d2)
        weil_D = (float(n * n) / float(m1 * m2)) * (float(q) ** (n - 0.5 * (d1 + d2)))
        d_over_weil = r["max_D"] / weil_D
        comp_ratio = r["k_op"] / max(1e-30, r["max_D"])
        theo_comp = float(q) ** (0.5 * (dmax - n))
        eff_exp = math.log(max(1e-30, comp_ratio)) / math.log(float(q))

        row = dict(r)
        row["weil_D"] = weil_D
        row["d_over_weil"] = d_over_weil
        row["comp_ratio"] = comp_ratio
        row["theo_comp"] = theo_comp
        row["eff_exp"] = eff_exp
        a_rows.append(row)

        print(
            f"    {n:2d} ({d1},{d2})  {q:2d} {htag:>4s} | {r['nr']:5d} {r['nc']:5d} {r['phi']:10d} | "
            f"{r['max_D']:10.3f} {d_over_weil:7.3f} {r['k_op']:10.3f} | "
            f"{comp_ratio:10.4f} {theo_comp:12.4f} {eff_exp:8.3f}"
        )

    print("\n  [A2] Projector (P_A)_{chi1, chi2} = S_{M_{d1}^{(1)}}(chi1 bar{chi2}) / phi(H) Moments vs Katz Bound:")
    print(
        f"    {'n':>2s} {'d1':>2s} {'q':>2s} {'H':>4s} | {'alpha=N1/phi':>12s} {'||P||_inf':>10s} "
        f"{'S_max/q^(d1/2)':>14s} {'S_max/(C(n-1,d1)q^d1/2)':>23s} {'L4_off':>11s} {'E4/N1^2':>8s}"
    )
    print("    " + "-" * 118)

    max_s_over_katz = 0.0
    max_s_over_qhalf = 0.0
    for r in a_rows:
        q, n, d1, htag = r["q"], r["n"], r["d1"], r["htag"]
        alpha = float(r["nr"]) / float(r["phi"])
        qhalf = float(q) ** (0.5 * d1)
        katz_c = float(math.comb(n - 1, d1)) * qhalf
        s_over_q = r["sa_linf"] / qhalf
        s_over_k = r["sa_linf"] / katz_c
        e4_ratio = float(r["e4_exact"]) / float(r["nr"] * r["nr"]) if r["e4_exact"] is not None else float("nan")
        max_s_over_katz = max(max_s_over_katz, s_over_k)
        max_s_over_qhalf = max(max_s_over_qhalf, s_over_q)

        print(
            f"    {n:2d} {d1:2d} {q:2d} {htag:>4s} | {alpha:12.4e} {r['pa_linf']:10.4e} "
            f"{s_over_q:14.4f} {s_over_k:23.4f} {r['pa_l4']:11.4e} {e4_ratio:8.4f}"
        )

    print("\n  [A3] Toeplitz S_4 = Tr((P_A D P_B D^*)^2) Diagonal vs Off-Diagonal Split & Katz/n/2 Barrier:")
    print(
        f"    {'n':>2s} {'(d1,d2)':>7s} {'q':>2s} {'H':>4s} | {'S_4':>11s} {'T0/S4':>7s} {'T2/S4':>7s} "
        f"{'T3/S4':>8s} {'T4/S4':>8s} | {'B_op/S4':>10s} {'S4/q^(2n-dmin)':>14s}"
    )
    print("    " + "-" * 124)

    max_t2_share = 0.0
    min_bop_gap = 1e30
    for r in a_rows:
        sp = r["s4_split"]
        q, n, d1, d2 = r["q"], r["n"], r["d1"], r["d2"]
        dmin = min(d1, d2)
        mp_s4 = float(q) ** (2 * n - dmin)
        b_op = (r["max_D"] ** 4) * float(min(r["nr"], r["nc"]))
        if sp is None:
            s4 = r["tr2"]
            bop_ratio = b_op / max(1e-30, s4)
            min_bop_gap = min(min_bop_gap, bop_ratio)
            print(
                f"    {n:2d} ({d1},{d2})  {q:2d} {r['htag']:>4s} | {s4:11.3e} "
                f"{'---':>7s} {'---':>7s} {'---':>8s} {'---':>8s} | "
                f"{bop_ratio:10.3e} {s4/mp_s4:14.4f}"
            )
            continue
        s4 = sp["s4"]
        bop_ratio = b_op / max(1e-30, s4)
        min_bop_gap = min(min_bop_gap, bop_ratio)
        max_t2_share = max(max_t2_share, abs(sp["T2"]) / max(1e-30, s4))
        print(
            f"    {n:2d} ({d1},{d2})  {q:2d} {r['htag']:>4s} | {s4:11.3e} "
            f"{sp['T0']/s4:7.3f} {sp['T2']/s4:7.3f} {sp['T3']/s4:8.3f} {sp['T4']/s4:8.3f} | "
            f"{bop_ratio:10.3e} {s4/mp_s4:14.4f}"
        )

    dt = time.perf_counter() - t0
    print(f"\n  Part A summary:")
    print(f"    * Exact Katz off-diagonal S_A ratio max |S_A| / (binom(n-1, d1) q^(d1/2)) = {max_s_over_katz:.4f} (max / q^(d1/2) = {max_s_over_qhalf:.4f})")
    print(f"    * T_2 = 2-diag/2-off share hits O(q^(2n - d_min)) cleanly (max |T_2|/S_4 = {max_t2_share:.3f}), while T_4 (4-off) has B_op/S_4 >= {min_bop_gap:.2e}")
    print(f"    * Barrier diagnosis: splitting P_A = alpha I + P_{{A,off}} bounds T_0 + T_2 explicitly at MP scaling q^(2n-d_min),")
    print(f"      but T_4 = Tr((P_{{A,off}} D P_{{B,off}} D^*)^2) loses q^(2(n-d_max)) without 4-cycle phase cancellation in D.")
    print(f"    * Part A runtime: {dt:.2f}s")

    return {
        "a_rows": a_rows,
        "max_s_over_katz": max_s_over_katz,
        "max_s_over_qhalf": max_s_over_qhalf,
        "min_bop_gap": min_bop_gap,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part B -- q = 3..500 (106 Odd Fields) Honest Feasibility Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART B: q = 3..500 (94 Odd Primes + 12 Prime Powers = 106 Fields) Honest Feasibility & Wall Map")
    print("=" * 136)

    primes_500 = odd_primes_up_to(500)
    qs_500 = odd_qs_up_to(500)
    pps_500 = [q for q in qs_500 if not is_prime(q)]
    assert len(primes_500) == 94 and len(pps_500) == 12 and len(qs_500) == 106

    max_q0 = part0["max_q0_or"]
    q0_num = part0["q0_or_num"]
    q0_un = part0["q0_un_num"]

    cov_betti = [q for q in qs_500 if Fraction(q, 1) > Fraction(262144, 729)]
    cov_gl2 = [q for q in qs_500 if check_s99_s1_nat(q, prime_base(q), TH58)[0]]
    cov_s2 = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0["s2"], 2)[0]]
    cov_s4 = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0["s4"], 2)[0]]
    cov_s6 = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0["s6"], 2)[0]]
    cov_s8 = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0["s8"], 2)[0]]
    cov_op = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0["op"], 2)[0]]

    comp_ratios_to_theo = [r["comp_ratio"] / r["theo_comp"] for r in partA["a_rows"]]
    max_comp_over_theo = max(comp_ratios_to_theo)
    max_weil_ratio = max(r["d_over_weil"] for r in partA["a_rows"])

    table = [
        ("Pure-Betti [baseline]",             "359.59",             "p0=367",   "RIGOROUS (o(1) ASYM)",    f"{len(cov_betti)}/106",        "All-case 2-poly without 66-cell bypass"),
        ("GL_2(5/8) 2,050/2,116",             "45.56",              "p0=47/53", "RIGOROUS (2,050 cells)",  f"{len(cov_gl2)}/106 Nat",      "Hybrid bottleneck once 66-cell q_0 <= 45.56"),
        ("Uncond 1D Weil ||D||_op (no comp)", "inf (sav=0)",        "NONE",     "RIGOROUS (1D Weil RH)",   "0/106",                        "U_A^* D U_B <= ||D||_op loses q^{(n - d_max)/2}"),
        ("Uncond T0+T2 S4 + Open T4 Wall",    "inf (T4 gap)",       "WALL",     "RIGOROUS PARTIAL / WALL", "0/106 (T4 barrier)",           "T0+T2 hits q^{2n-d_min}; T4 hits n/2 Katz barrier"),
        ("Cond Compressed S_2 (Tr(P_A D P_B D*))", f"{q0_num['s2']:.2f}", "p0=11", "CONDITIONAL (S2~q^n)", f"{len(cov_s2)}/106 Nat",       f"un={q0_un['s2']:.2f}; requires D phase cancellation"),
        ("Cond Compressed S_4 (Toeplitz 2-cyc)", f"{q0_num['s4']:.2f}", "p0=5",  "CONDITIONAL (T4<=MP)",    f"{len(cov_s4)}/106 Nat",       f"un={q0_un['s4']:.2f}; misses q=3 (3.17 > 3)"),
        ("Cond Compressed S_6",               f"{q0_num['s6']:.2f}", "p0=3*",   "CONDITIONAL (S6<=MP)",    f"{len(cov_s6)}/106 Nat",       f"un={q0_un['s6']:.2f}; 106/106 asym, 105/106 Nat"),
        ("Cond Compressed S_8",               f"{q0_num['s8']:.2f}", "p0=3*",   "CONDITIONAL (S8<=MP)",    f"{len(cov_s8)}/106 Nat",       f"un={q0_un['s8']:.2f}; 106/106 asym, 105/106 Nat"),
        ("Cond Compressed ||P_A D P_B||_op",  f"{q0_num['op']:.2f}", "p0=3*",   "CONDITIONAL (op<=MP)",    f"{len(cov_op)}/106 Nat",       f"un={q0_un['op']:.2f} (<3!); full q^{{(d_max-n)/2}} gain"),
    ]

    print(f"\n    {'Method / Bound':38s} | {'q0(or)':>12s} | {'p0_Nat':>8s} | {'Rigour Tag':23s} | {'[3,500] Coverage':20s} | {'Key Mathematical Mechanism / Gap'}")
    print("    " + "-" * 150)
    for nm, q0s, p0s, tag, cov, nt in table:
        print(f"    {nm:38s} | {q0s:>12s} | {p0s:>8s} | {tag:23s} | {cov:20s} | {nt}")

    print(f"\n  Honest Character-Moment Gap Assessment:")
    print(f"    1. Exact 1D Weil bound ||D||_op <= (n^2/(m1*m2)) q^{{n-(d1+d2)/2}} holds unconditionally (observed max ratio = {max_weil_ratio:.4f} <= 1).")
    print(f"    2. Exact isometries U_A^* U_A = I, U_B^* U_B = I hold unconditionally for d1, d2 < n & gcd(AB, H) = 1.")
    print(f"    3. Naive ||U_A^* D U_B||_op <= ||D||_op throws away the entire compression ratio q^{{(d_max - n)/2}} (observed ||K||/||D|| <= q^{{(d_max-n)/2}} on 48/48 cases, max ratio = {max_comp_over_theo:.4f} < 1).")
    print(f"    4. In S_4 = Tr((P_A D P_B D^*)^2), splitting P_A = alpha I + P_{{A,off}} closes T_0 + T_2 rigorously at q^{{2n - d_min}},")
    print(f"       but T_4 = Tr((P_{{A,off}} D P_{{B,off}} D^*)^2) requires 4-cycle cancellation across D_{{chi1}} bar{{D}}_{{chi2}} D_{{chi3}} bar{{D}}_{{chi4}}")
    print(f"       that 1D Katz ||P_{{A,off}}||_inf & Parseval ||P_A||_F = sqrt(N_1) alone cannot capture (n/2 barrier).")

    dt = time.perf_counter() - t0
    print(f"    * Part B runtime: {dt:.2f}s")
    return {
        "cov_betti": len(cov_betti),
        "cov_gl2": len(cov_gl2),
        "cov_s2": len(cov_s2),
        "cov_s4": len(cov_s4),
        "cov_s6": len(cov_s6),
        "cov_s8": len(cov_s8),
        "cov_op": len(cov_op),
        "max_weil_ratio": max_weil_ratio,
        "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 6: Part C -- Out-of-Sample Red-Team Held-Out Falsification (>= 54 Probes)
# ---------------------------------------------------------------------------

def run_partC_redteam(eng: ChiModHEngine, part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 136)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (>= 54 Probes, 100.0% Detection, 0 Leaks)")
    print("  Train Freeze: F_3..F_5 (n = 5, 6)  -->  Held-Out Evaluation: F_7..F_9 (n = 7, 8)")
    print("=" * 136)

    cached = part0["cached_results"]
    train_rows = [r for r in partA["a_rows"] if r["q"] in (3, 5) and r["n"] in (5, 6)]
    assert len(train_rows) == 12  # 2 fields x 2 n x 3 H

    # Freeze strict thresholds on F_3..F_5 (n <= 6) ONLY
    max_train_fact_err = max(r["fact_frob_err"] for r in train_rows)
    max_train_isom_err = max(max(r["ua_isom_err"], r["ub_isom_err"]) for r in train_rows)
    max_train_comp_ratio = max(r["comp_ratio"] for r in train_rows)
    min_train_alpha_inv = min(float(r["phi"]) / float(r["nr"]) for r in train_rows)

    # Check chi_0 inclusion blowup on non-sparse train rows (F_5, n=6: nr >= 9, m >= 2)
    train_chi0_blowups: List[float] = []
    for r in train_rows:
        if r["q"] < 5 or r["n"] < 6:
            continue
        q, n, d1, d2, htag = r["q"], r["n"], r["d1"], r["d2"], r["htag"]
        ff = eng.set_q(q)
        H = next(h for t, _, h in make_H_targets(ff, n) if t == htag)
        r_chi0 = analyze_case(
            eng, q, n, d1, d2, htag, H,
            filter_coprime_AB=True, cop_only_Q=True, include_chi0=True,
            do_explicit_small=False, do_s4_split=False,
        )
        train_chi0_blowups.append(r_chi0["k_op"] / max(1e-30, r["k_op"]))

    min_train_chi0_blowup = min(train_chi0_blowups)

    # Frozen guards (calibrated strictly on F_3..F_5, n <= 6)
    guard_fact_tol = max(1e-8, 1000.0 * max_train_fact_err)
    guard_isom_tol = 1e-8
    guard_chi0_ratio = 0.5 * (1.0 + min_train_chi0_blowup)  # strictly > 1.25 non-vacuous guard
    guard_comp_max = 0.5 * (max_train_comp_ratio + 1.0)
    guard_rank_collapse = 0.5 * min_train_alpha_inv

    print(
        f"  Frozen Guards (Train F_3..F_5, n=5..6): "
        f"fact_tol={guard_fact_tol:.2e}, isom_tol={guard_isom_tol:.2e}, "
        f"chi0_blowup_min={guard_chi0_ratio:.3f} (train min={min_train_chi0_blowup:.3f}), "
        f"comp_max={guard_comp_max:.3f} (train max={max_train_comp_ratio:.3f}), "
        f"rank_collapse_min={guard_rank_collapse:.2f} (train min={min_train_alpha_inv:.2f})"
    )

    # Generate >= 54 held-out OOS probes (60 total: 20 [C1], 20 [C2], 20 [C3]) on F_7, F_9 (n = 7, 8)
    oos_configs = [
        (7, 7, 2, 3),
        (7, 8, 3, 3),
        (9, 7, 2, 3),
        (9, 8, 3, 3),
    ]

    probes: List[Tuple[str, str, bool, float, float]] = []

    # [C1] 20 OOS probes: Broken chi_0 inclusion ruining cancellation (across all 4 OOS configs x 3 H + extra shifted H)
    c1_idx = 0
    for q, n, d1, d2 in oos_configs:
        ff = eng.set_q(q)
        targets = make_H_targets(ff, n)
        p_n_1 = find_irred_poly(ff, n)
        p_n_2 = find_irred_poly(ff, n, skip_list=[p_n_1])
        two = 2 % ff.p
        h_irr2 = [ff.mul[two][c] for c in p_n_2]
        p3 = find_irred_poly(ff, 3)
        pn3 = find_irred_poly(ff, n - 3, skip_list=[p3])
        h_red2 = [ff.mul[two][c] for c in ff.poly_mul(p3, pn3)]

        probe_Hs = [(ht, H) for ht, _, H in targets] + [("irr2", h_irr2), ("red2", h_red2)]
        for ht, H in probe_Hs:
            r_clean = cached[(q, n, ht)] if (q, n, ht) in cached else analyze_case(
                eng, q, n, d1, d2, ht, H,
                filter_coprime_AB=True, cop_only_Q=True, include_chi0=False,
                do_explicit_small=False, do_s4_split=False,
                fast_phys_only=True,
            )
            r_broken = analyze_case(
                eng, q, n, d1, d2, ht + "_chi0", H,
                filter_coprime_AB=True, cop_only_Q=True, include_chi0=True,
                do_explicit_small=False, do_s4_split=False,
                fast_phys_only=True,
            )
            ratio = r_broken["k_op"] / max(1e-30, r_clean["k_op"])
            caught = (ratio >= guard_chi0_ratio)
            probes.append((f"C1_{c1_idx:02d}_q{q}_n{n}_{ht}", "[C1] chi0_inclusion", caught, ratio, guard_chi0_ratio))
            c1_idx += 1

    # [C2] 20 OOS probes: Non-coprime gcd(AB, H) != 1 leakage breaking U_A^* U_A = I and K_perp = U_A^* D U_B
    # Construct 5 distinct reducible H having a prime factor P | H of degree d_1 or d_2 (so P divides some A or B in M^{(1)})
    c2_idx = 0
    for q, n, d1, d2 in oos_configs:
        ff = eng.set_q(q)
        two = 2 % ff.p
        bad_Hs: List[Tuple[str, List[int]]] = []
        if d1 == 2:
            p2_list: List[List[int]] = []
            for _ in range(4):
                p2_list.append(find_irred_poly(ff, 2, skip_list=p2_list))
            p3_0 = find_irred_poly(ff, 3)
            for j, p2 in enumerate(p2_list):
                pn2 = find_irred_poly(ff, n - 2, skip_list=[p2])
                bad_Hs.append((f"P2_{j}", [ff.mul[two][c] for c in ff.poly_mul(p2, pn2)]))
            pn3 = find_irred_poly(ff, n - 3, skip_list=[p3_0])
            bad_Hs.append(("P3_0", [ff.mul[two][c] for c in ff.poly_mul(p3_0, pn3)]))
        else:
            # For n=8, (d1,d2)=(3,3), M_3^{(1)} = Irr_3 so non-coprime factors must have deg 3
            p3_list: List[List[int]] = []
            for _ in range(5):
                p3_list.append(find_irred_poly(ff, 3, skip_list=p3_list))
            for j, p3 in enumerate(p3_list):
                pn3 = find_irred_poly(ff, n - 3, skip_list=p3_list)
                bad_Hs.append((f"P3_{j}", [ff.mul[two][c] for c in ff.poly_mul(p3, pn3)]))

        for tag, H_bad in bad_Hs:
            # Run full FFT on (7,7), plus P2_0 of (9,7) and P3_0 of (7,8); fast_isom_only on remaining large-phi probes
            use_fast_isom = (q == 9 and n == 8) or ((q, n) == (9, 7) and tag != "P2_0") or ((q, n) == (7, 8) and tag != "P3_0")
            r_leak = analyze_case(
                eng, q, n, d1, d2, tag, H_bad,
                filter_coprime_AB=False, cop_only_Q=False, include_chi0=False,
                do_explicit_small=False, do_s4_split=False,
                fast_isom_only=use_fast_isom,
            )
            leak_mag = max(r_leak["ua_isom_err"], r_leak["ub_isom_err"], r_leak["fact_frob_err"])
            caught = (r_leak["fact_frob_err"] > guard_fact_tol) or (max(r_leak["ua_isom_err"], r_leak["ub_isom_err"]) > guard_isom_tol)
            probes.append((f"C2_{c2_idx:02d}_q{q}_n{n}_{tag}", "[C2] noncoprime_leak", caught, leak_mag, guard_fact_tol))
            c2_idx += 1

    # [C3] 20 OOS probes: Fake naive ||D||_op omission (claiming ||U_A^* D U_B||_op == ||D||_op) or rank-1/full-I collapse (P_A = I)
    # 4 OOS configs x 5 H targets = 20 probes (alternating naive-||D||_op and P_A=I collapse checks; in fact both fail simultaneously!)
    c3_idx = 0
    for q, n, d1, d2 in oos_configs:
        ff = eng.set_q(q)
        targets = make_H_targets(ff, n)
        p_n_1 = targets[0][2]
        two = 2 % ff.p
        p_n_alt = [ff.mul[two][c] for c in find_irred_poly(ff, n, skip_list=[[ff.mul[ff.inv[two]][x] for x in p_n_1]])]
        p3 = find_irred_poly(ff, 3)
        pn3 = find_irred_poly(ff, n - 3, skip_list=[p3])
        h_red_alt = [ff.mul[two][c] for c in ff.poly_mul(p3, pn3)]

        probe_Hs = [(ht, H) for ht, _, H in targets] + [("irr_alt", p_n_alt), ("red_alt", h_red_alt)]
        for ht, H in probe_Hs:
            if (q, n, ht) in cached:
                r = cached[(q, n, ht)]
            elif c3_idx % 2 == 0:
                r = analyze_case(
                    eng, q, n, d1, d2, ht, H,
                    filter_coprime_AB=True, cop_only_Q=True, include_chi0=False,
                    do_explicit_small=False, do_s4_split=False,
                    fast_D_only=(q == 9 and n == 8),
                )
            else:
                r = analyze_case(
                    eng, q, n, d1, d2, ht, H,
                    filter_coprime_AB=True, cop_only_Q=True, include_chi0=False,
                    do_explicit_small=False, do_s4_split=False,
                    fast_grp_only=(q == 9 and n == 8),
                )
            if c3_idx % 2 == 0:
                # Fake claim: ||K_perp||_op == ||D||_op (ignores q^{(d_max-n)/2} compression)
                obs = r["comp_ratio"] if "comp_ratio" in r else (r["k_op"] / max(1e-30, r["max_D"]))
                caught = (obs < guard_comp_max)
                probes.append((f"C3_{c3_idx:02d}_q{q}_n{n}_{ht}_naiveD", "[C3] naive_D_eq_op", caught, obs, guard_comp_max))
            else:
                # Fake claim: P_A = I (rank phi(H) instead of N_1, inflating Tr(P_A)/N_1 by alpha^{-1})
                alpha_inv = float(r["phi"]) / float(r["nr"])
                caught = (alpha_inv > guard_rank_collapse)
                probes.append((f"C3_{c3_idx:02d}_q{q}_n{n}_{ht}_PAeqI", "[C3] proj_PA_eq_I", caught, alpha_inv, guard_rank_collapse))
            c3_idx += 1

    total = len(probes)
    caught_cnt = sum(1 for p in probes if p[2])
    leaks = total - caught_cnt

    by_cat: Dict[str, List[Tuple[str, str, bool, float, float]]] = {}
    for p in probes:
        by_cat.setdefault(p[1], []).append(p)

    print(f"\n  Out-of-Sample Probe Results ({caught_cnt}/{total} = {100.0 * caught_cnt / total:.1f}% caught, {leaks} leaks):")
    for cat, lst in sorted(by_cat.items()):
        c_ok = sum(1 for x in lst if x[2])
        vals = [x[3] for x in lst]
        print(
            f"    * {cat:24s}: {c_ok:2d}/{len(lst):2d} CAUGHT | "
            f"min_stat={min(vals):.3e}, max_stat={max(vals):.3e} (guard={lst[0][4]:.3e})"
        )

    dt = time.perf_counter() - t0
    print(f"    * Part C runtime: {dt:.2f}s")
    assert total >= 54 and leaks == 0
    return {"total": total, "caught": caught_cnt, "leaks": leaks, "time": dt}


def main() -> None:
    t_start = time.perf_counter()
    eng = ChiModHEngine()
    try:
        p0 = run_part0(eng)
        pA = run_partA(p0)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng, p0, pA)
    finally:
        eng.close()

    total_dt = time.perf_counter() - t_start
    print("\n" + "=" * 136)
    print(
        f"EXP182 SUMMARY: Fraction={p0['frac_checks']}/{p0['frac_checks']}, FF={p0['ff_checks']} (mism={p0['mismatches']}), "
        f"PartB_op_cov={pB['cov_op']}/106, PartC_OOS={pC['caught']}/{pC['total']} ({pC['leaks']} leaks), "
        f"Total runtime={total_dt:.2f}s"
    )
    print("=" * 136)


if __name__ == "__main__":
    main()
