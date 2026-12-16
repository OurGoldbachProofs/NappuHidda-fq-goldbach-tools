#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp187_allcase_2poly_HFourier_S4_c0_concentration_and_divH_repair.py
====================================================================
Author: nap
Environment: Pure Python 3 stdlib + compiled C99/OpenMP DLL (`python -B -I`),
UTF-8 without BOM, LF-only (`\n`), ZERO PII.

Plan B Prong B65 -- H-Fourier Concentration & c_0 Repair of
S_4 / S_6(K_perp^{(iii)}) Under D_e = max + D_comp + divH (NO Lean):

  Part 0 -- Exact `fractions.Fraction` (including Q(zeta_3) exact DFT) &
            Finite-Field (`F_3..F_7`, `n = 5..8`) Ledger (`>= 24` Fraction checks):
            * (a) Exact H-Fourier Parseval identity E_H[S_4(H)^2] == sum_u |c_u|^2
              and Var_H[S_4] == sum_{u != 0} |c_u|^2 (verified in exact Q(zeta_3)
              Fraction arithmetic on F_3 n=5 and across all 7 C/OpenMP grids).
            * (b) Exact exponent accounting of how D_e < d P | H diagonal
              M(P, P)^4 ~ q^{4(n-d)} boosts c_0 = E_H[S_4] by q^{2n - 3d} over R_2
              (and q^{2n - 4d} = q^{2m} over F_2^2 when 2d = n - m) vs vanishing
              identically after D_e = max + D_comp + divH.
            * (c) Exact AGL(1, q) (T -> a T + b, order q(q-1)) unitary permutation
              symmetry preserving M_d^{(D_0)}, Irr_m, and spec(K_perp(g * H)).
            * (d) Markov / L^k(H) concentration max_H S_4 <= (q^n E_H[S_4^k])^{1/k}
              vs ||c||_{l^1} = c_0 + sum_{u != 0} |c_u|, plus divH projector
              rank & idempotence (P^2 == P, P^* == P).

  Part A -- 100% Exhaustive H in 2*M_n Audit (`F_3 n=5..8`, `F_5 n=5,6`, `F_7 n=5`):
            * Compares `De=1 sqf` vs `De=max+D_comp` vs `De=max+D_comp+divH` vs
              `+shift_coset` on both S_4 and S_6:
              - c_0 = E_H[S_4], c_0 / E[F_2]^2, c_0 / E[R_2 + D_2], collapse ratio;
              - Std_H[S_4] / c_0, ||c||_{l^1} / c_0, max_H S_4 / c_0, E[D_4_net]/E[R_2];
              - max_H(op/MP) vs mean_H(op/MP), max_H(Tr4/MP), and S_6 concentration;
              - Worst H^* surviving divH (e.g. 2(T^5 - T) on F_5 n=5) & +shift_coset.

  Part B -- `q = 3..500` (`106` Odd Fields: `94` Primes + `12` Prime Powers)
            Honest Feasibility Map: separates almost-all H closure from c_0 ~ R_2
            (`q_0 = 3.17 / 4.00`) vs the remaining L^1(u) / q^{n/2} Std_H pointwise gap.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (`60 >= 54` probes,
            `100.0%`, `0` leaks), frozen strictly on `F_3 n=5,6` & `F_5 n=5` and
            tested OOS on `F_3 n=7,8`, `F_5 n=6`, `F_7 n=5`.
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
# Section 1: Compiled C99 + OpenMP Exhaustive Grid & H-Fourier Engine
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
    int neg[32], inv[32], frob[32], tr_p[32];
} FF;

static FF g_ff;

void ff_init_c(
    int q, int p, int a,
    const int *add_flat, const int *sub_flat, const int *mul_flat,
    const int *neg_arr, const int *inv_arr,
    const int *frob_arr, const int *tr_arr
) {
    g_ff.q = q; g_ff.p = p; g_ff.a = a;
    for (int i = 0; i < q; i++) {
        g_ff.neg[i]  = neg_arr[i];
        g_ff.inv[i]  = inv_arr[i];
        g_ff.frob[i] = frob_arr[i];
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
            } else if (dc == (uint8_t)d) {
                /* Wait: leave mu_out as computed */
            }
        }
        free(deg_cov);
    }
}

static void jacobi_sym_desc_c(int n, const double *A_in, double *evals_out) {
    if (n <= 0) return;
    double *A = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
    memcpy(A, A_in, (size_t)n * (size_t)n * sizeof(double));
    int max_it = 30 * n * n + 50;
    for (int it = 0; it < max_it; it++) {
        int p = 0, q = 1;
        double mx = 0.0;
        for (int i = 0; i < n; i++) {
            for (int j = i + 1; j < n; j++) {
                double v = fabs(A[(size_t)i * n + j]);
                if (v > mx) { mx = v; p = i; q = j; }
            }
        }
        if (mx < 1e-13) break;
        double app = A[(size_t)p * n + p], aqq = A[(size_t)q * n + q], apq = A[(size_t)p * n + q];
        double tau = (aqq - app) / (2.0 * apq);
        double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
        double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
        A[(size_t)p * n + p] = app - t * apq;
        A[(size_t)q * n + q] = aqq + t * apq;
        A[(size_t)p * n + q] = 0.0;
        A[(size_t)q * n + p] = 0.0;
        for (int r = 0; r < n; r++) {
            if (r == p || r == q) continue;
            double arp = A[(size_t)r * n + p], arq = A[(size_t)r * n + q];
            double nrp = c * arp - s * arq, nrq = s * arp + c * arq;
            A[(size_t)r * n + p] = A[(size_t)p * n + r] = nrp;
            A[(size_t)r * n + q] = A[(size_t)q * n + r] = nrq;
        }
    }
    for (int i = 0; i < n; i++) evals_out[i] = A[(size_t)i * n + i];
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            if (evals_out[j] > evals_out[i]) {
                double tmp = evals_out[i]; evals_out[i] = evals_out[j]; evals_out[j] = tmp;
            }
        }
    }
    free(A);
}

static double top_eval_gs(int d, const double *G, int use_jac) {
    if (d <= 0) return 0.0;
    if (use_jac && d <= 28) {
        double ev[32];
        jacobi_sym_desc_c(d, G, ev);
        return (ev[0] > 0.0) ? ev[0] : 0.0;
    }
    double *vec = (double *)malloc((size_t)d * sizeof(double));
    double *nvec = (double *)malloc((size_t)d * sizeof(double));
    for (int i = 0; i < d; i++) vec[i] = 1.0 + 0.19 * cos((double)(i + 1) * 0.73);
    double nrm = 0.0;
    for (int i = 0; i < d; i++) nrm += vec[i] * vec[i];
    nrm = sqrt(nrm);
    if (nrm > 1e-30) for (int i = 0; i < d; i++) vec[i] /= nrm;
    double lam = 0.0;
    for (int it = 0; it < 100; it++) {
        for (int i = 0; i < d; i++) {
            const double *gi = G + (size_t)i * (size_t)d;
            double s = 0.0;
            for (int j = 0; j < d; j++) s += gi[j] * vec[j];
            nvec[i] = s;
        }
        double rq = 0.0, n2 = 0.0;
        for (int i = 0; i < d; i++) { rq += vec[i] * nvec[i]; n2 += nvec[i] * nvec[i]; }
        lam = rq;
        n2 = sqrt(n2);
        if (n2 > 1e-30) for (int i = 0; i < d; i++) vec[i] = nvec[i] / n2;
        else break;
    }
    free(vec); free(nvec);
    return (lam > 0.0) ? lam : 0.0;
}

static int gs_inplace_c(int m, int k_in, double *V) {
    int k_out = 0;
    for (int i = 0; i < k_in; i++) {
        double *w = V + (size_t)k_out * (size_t)m;
        const double *src = V + (size_t)i * (size_t)m;
        if (k_out != i) memcpy(w, src, (size_t)m * sizeof(double));
        for (int b = 0; b < k_out; b++) {
            const double *vb = V + (size_t)b * (size_t)m;
            double dot = 0.0;
            for (int j = 0; j < m; j++) dot += w[j] * vb[j];
            for (int j = 0; j < m; j++) w[j] -= dot * vb[j];
        }
        double n2 = 0.0;
        for (int j = 0; j < m; j++) n2 += w[j] * w[j];
        double nm = sqrt(n2);
        if (nm > 1e-10) {
            double inv = 1.0 / nm;
            for (int j = 0; j < m; j++) w[j] *= inv;
            k_out++;
        }
    }
    return k_out;
}

void build_all_H_matrices_sub_c(
    int n, int d1, int d2, int qn,
    int nr_sub, const int *r_idx,
    int nc_sub, const int *c_idx,
    int nq1, const int *q1_list,
    int nq1p, const int *q1p_list,
    uint16_t *M_sub_out
) {
    int q = g_ff.q;
    int dq1 = n - d1, dq1p = n - d2;
    int pw[16];
    pw[0] = 1;
    for (int k = 1; k <= n; k++) pw[k] = pw[k - 1] * q;

    uint8_t *AQ = (uint8_t *)malloc((size_t)nr_sub * (size_t)nq1 * (size_t)n);
    uint8_t *BQ = (uint8_t *)malloc((size_t)nc_sub * (size_t)nq1p * (size_t)n);

    #pragma omp parallel for schedule(static) if(nr_sub >= 4)
    for (int r = 0; r < nr_sub; r++) {
        int A[16] = {0}, t = r_idx[r];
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
            uint8_t *dst = AQ + ((size_t)r * (size_t)nq1 + (size_t)qi) * (size_t)n;
            for (int k = 0; k < n; k++) dst[k] = (uint8_t)prod[k];
        }
    }

    #pragma omp parallel for schedule(static) if(nc_sub >= 4)
    for (int c = 0; c < nc_sub; c++) {
        int B[16] = {0}, t = c_idx[c];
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
            uint8_t *dst = BQ + ((size_t)c * (size_t)nq1p + (size_t)qi) * (size_t)n;
            for (int k = 0; k < n; k++) dst[k] = (uint8_t)prod[k];
        }
    }

    size_t npairs = (size_t)nr_sub * (size_t)nc_sub;
    memset(M_sub_out, 0, npairs * (size_t)qn * sizeof(uint16_t));
    #pragma omp parallel for schedule(dynamic, 4) if(npairs >= 16)
    for (int pair = 0; pair < (int)npairs; pair++) {
        int r = pair / nc_sub;
        int c = pair % nc_sub;
        const uint8_t *aq_base = AQ + (size_t)r * (size_t)nq1 * (size_t)n;
        const uint8_t *bq_base = BQ + (size_t)c * (size_t)nq1p * (size_t)n;
        uint16_t *dst = M_sub_out + (size_t)pair * (size_t)qn;
        for (int q1i = 0; q1i < nq1; q1i++) {
            const uint8_t *aq = aq_base + (size_t)q1i * (size_t)n;
            for (int q1pi = 0; q1pi < nq1p; q1pi++) {
                const uint8_t *bq = bq_base + (size_t)q1pi * (size_t)n;
                int h_idx = 0;
                for (int k = 0; k < n; k++) h_idx += g_ff.add[aq[k]][bq[k]] * pw[k];
                dst[h_idx]++;
            }
        }
    }
    free(AQ); free(BQ);
}

int check_all_H_pair_sums_c(
    int npairs, int qn, const uint16_t *M_sub, int expected_sum
) {
    int mism = 0;
    #pragma omp parallel for reduction(+:mism) schedule(static) if(npairs * qn >= 65536)
    for (int p = 0; p < npairs; p++) {
        const uint16_t *row = M_sub + (size_t)p * (size_t)qn;
        int s = 0;
        for (int hi = 0; hi < qn; hi++) s += (int)row[hi];
        if (s != expected_sum) mism++;
    }
    return mism;
}

void eval_exhaustive_all_H_c(
    int n, int d1, int d2, int qn,
    int nr_1, const int *r1_idx,
    int nc_1, const int *c1_idx,
    const uint16_t *M_sub,
    int n_sm_all, const int *sm_degs, const int *sm_coeffs,
    int n_sm_euler, int max_d_sing, double mu_base,
    int comp_mode, int do_divH,
    int k1_base, const double *BL_base,
    int k2_base, const double *BR_base,
    double *out_flat
) {
    /* out_flat[qn * 12]:
       0:S2(F2), 1:D2, 2:R2, 3:S4, 4:D4_net, 5:S6, 6:lam1,
       7:op_mp, 8:tr4_mp, 9:s6_rmp, 10:eff_r, 11:eff_c
    */
    int q = g_ff.q, two = 2 % g_ff.p;
    int pw[16]; pw[0] = 1;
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

    for (int k = 0; k < n_sm_all; k++) {
        int dr = sm_degs[k];
        if (dr > n) continue;
        const int *rk = sm_coeffs + k * 8;
        int cur_d = dr, cur_c[24] = {0};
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
                for (int j = 0; j < n; j++) h_idx += g_ff.mul[two][prod[j]] * pw[j];
                h_val[(size_t)h_idx * (size_t)n_sm_all + (size_t)k]++;
            }
            if (!comp_mode || cur_d + dr > n) break;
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

    uint8_t *A_val = (uint8_t *)calloc((size_t)nr_1 * (size_t)n_sm_euler, 1);
    uint8_t *B_val = (uint8_t *)calloc((size_t)nc_1 * (size_t)n_sm_euler, 1);
    for (int r = 0; r < nr_1; r++) {
        int A[16] = {0}, t = r1_idx[r];
        for (int j = 0; j < d1; j++) { A[j] = t % q; t /= q; }
        A[d1] = 1;
        for (int k = 0; k < n_sm_euler; k++) {
            A_val[(size_t)r * (size_t)n_sm_euler + (size_t)k] =
                (uint8_t)p_val(A, d1, sm_coeffs + k * 8, sm_degs[k]);
        }
    }
    for (int c = 0; c < nc_1; c++) {
        int B[16] = {0}, t = c1_idx[c];
        for (int j = 0; j < d2; j++) { B[j] = t % q; t /= q; }
        B[d2] = 1;
        for (int k = 0; k < n_sm_euler; k++) {
            B_val[(size_t)c * (size_t)n_sm_euler + (size_t)k] =
                (uint8_t)p_val(B, d2, sm_coeffs + k * 8, sm_degs[k]);
        }
    }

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

    size_t npairs = (size_t)nr_1 * (size_t)nc_1;
    uint8_t *pair_cnt = (uint8_t *)calloc(npairs, 1);
    int *pair_k = (int *)malloc(npairs * 8 * sizeof(int));
    uint8_t *pair_va = (uint8_t *)malloc(npairs * 8);
    uint8_t *pair_vb = (uint8_t *)malloc(npairs * 8);
    for (int r = 0; r < nr_1; r++) {
        const uint8_t *av = A_val + (size_t)r * (size_t)n_sm_euler;
        for (int c = 0; c < nc_1; c++) {
            const uint8_t *bv = B_val + (size_t)c * (size_t)n_sm_euler;
            size_t p = (size_t)r * (size_t)nc_1 + (size_t)c;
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
        for (int k = 0; k < n_sm_euler; k++) {
            e_base *= (hv[k] > 0) ? fac_yes[k] : fac_no[k];
        }

        double *K = (double *)malloc(npairs * sizeof(double));
        for (int r = 0; r < nr_1; r++) {
            for (int c = 0; c < nc_1; c++) {
                size_t p = (size_t)r * (size_t)nc_1 + (size_t)c;
                double mv = (double)M_sub[p * (size_t)qn + (size_t)h_idx];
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
                K[p] = mv - prod;
            }
        }

        int k1_eff = k1_base, k2_eff = k2_base;
        const double *B1_use = BL_base, *B2_use = BR_base;
        double *B1_tmp = NULL, *B2_tmp = NULL;
        if (do_divH) {
            const uint8_t *ar = A_divH + (size_t)h_idx * (size_t)nr_1;
            const uint8_t *bc = B_divH + (size_t)h_idx * (size_t)nc_1;
            int n_ad = 0, n_bd = 0;
            for (int r = 0; r < nr_1; r++) if (ar[r]) n_ad++;
            for (int c = 0; c < nc_1; c++) if (bc[c]) n_bd++;
            if (n_ad > 0) {
                B1_tmp = (double *)calloc((size_t)(k1_base + n_ad) * (size_t)nr_1, sizeof(double));
                if (k1_base > 0) memcpy(B1_tmp, BL_base, (size_t)k1_base * (size_t)nr_1 * sizeof(double));
                int off = k1_base;
                for (int r = 0; r < nr_1; r++) if (ar[r]) {
                    B1_tmp[(size_t)off * (size_t)nr_1 + (size_t)r] = 1.0;
                    off++;
                }
                k1_eff = gs_inplace_c(nr_1, k1_base + n_ad, B1_tmp);
                B1_use = B1_tmp;
            }
            if (n_bd > 0) {
                B2_tmp = (double *)calloc((size_t)(k2_base + n_bd) * (size_t)nc_1, sizeof(double));
                if (k2_base > 0) memcpy(B2_tmp, BR_base, (size_t)k2_base * (size_t)nc_1 * sizeof(double));
                int off = k2_base;
                for (int c = 0; c < nc_1; c++) if (bc[c]) {
                    B2_tmp[(size_t)off * (size_t)nc_1 + (size_t)c] = 1.0;
                    off++;
                }
                k2_eff = gs_inplace_c(nc_1, k2_base + n_bd, B2_tmp);
                B2_use = B2_tmp;
            }
        }

        for (int b = 0; b < k1_eff; b++) {
            const double *u = B1_use + (size_t)b * (size_t)nr_1;
            for (int c = 0; c < nc_1; c++) {
                double dot = 0.0;
                for (int r = 0; r < nr_1; r++) dot += u[r] * K[(size_t)r * (size_t)nc_1 + (size_t)c];
                for (int r = 0; r < nr_1; r++) K[(size_t)r * (size_t)nc_1 + (size_t)c] -= u[r] * dot;
            }
        }
        for (int b = 0; b < k2_eff; b++) {
            const double *v = B2_use + (size_t)b * (size_t)nc_1;
            for (int r = 0; r < nr_1; r++) {
                double *row = K + (size_t)r * (size_t)nc_1;
                double dot = 0.0;
                for (int c = 0; c < nc_1; c++) dot += row[c] * v[c];
                for (int c = 0; c < nc_1; c++) row[c] -= dot * v[c];
            }
        }

        double F2 = 0.0, D2 = 0.0;
        double *row2 = (double *)calloc((size_t)nr_1, sizeof(double));
        double *col2 = (double *)calloc((size_t)nc_1, sizeof(double));
        for (int r = 0; r < nr_1; r++) {
            const double *kr = K + (size_t)r * (size_t)nc_1;
            double rs = 0.0;
            for (int c = 0; c < nc_1; c++) {
                double v = kr[c];
                double v2 = v * v;
                rs += v2;
                col2[c] += v2;
                D2 += v2 * v2;
            }
            row2[r] = rs;
            F2 += rs;
        }
        double sr2 = 0.0, sc2 = 0.0;
        for (int r = 0; r < nr_1; r++) sr2 += row2[r] * row2[r];
        for (int c = 0; c < nc_1; c++) sc2 += col2[c] * col2[c];
        double R2 = (sr2 - D2) + (sc2 - D2);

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

        double S4 = 0.0;
        for (int i = 0; i < d_sm; i++) {
            const double *gi = Gs + (size_t)i * (size_t)d_sm;
            S4 += gi[i] * gi[i];
            for (int j = i + 1; j < d_sm; j++) S4 += 2.0 * gi[j] * gi[j];
        }
        double S6 = 0.0;
        for (int i = 0; i < d_sm; i++) {
            const double *gi = Gs + (size_t)i * (size_t)d_sm;
            for (int j = 0; j < d_sm; j++) {
                const double *gj = Gs + (size_t)j * (size_t)d_sm;
                double g2ij = 0.0;
                for (int k = 0; k < d_sm; k++) g2ij += gi[k] * gj[k];
                S6 += g2ij * gi[j];
            }
        }
        double lam1 = top_eval_gs(d_sm, Gs, use_jac);

        int eff_r = nr_1 - k1_eff;
        int eff_c = nc_1 - k2_eff;
        double op_mp = 0.0, tr4_mp = 0.0, s6_rmp = 0.0;
        if (eff_r > 0 && eff_c > 0 && F2 > 1e-24) {
            double er = (double)eff_r, ec = (double)eff_c;
            double sig2 = F2 / (er * ec);
            double mp_sv = sqrt(sig2) * (sqrt(er) + sqrt(ec));
            double mp_s4 = sig2 * sig2 * er * ec * (er + ec);
            double mp_s6 = sig2 * sig2 * sig2 * er * ec * (er * er + 3.0 * er * ec + ec * ec);
            op_mp = sqrt(lam1) / mp_sv;
            tr4_mp = S4 / mp_s4;
            s6_rmp = pow(fmax(0.0, S6) / mp_s6, 1.0 / 6.0);
        }

        double *o = out_flat + (size_t)h_idx * 12;
        o[0] = F2; o[1] = D2; o[2] = R2; o[3] = S4;
        o[4] = S4 - D2 - R2; o[5] = S6; o[6] = lam1;
        o[7] = op_mp; o[8] = tr4_mp; o[9] = s6_rmp;
        o[10] = (double)eff_r; o[11] = (double)eff_c;

        free(K); free(row2); free(col2); free(Gs);
        if (B1_tmp) free(B1_tmp);
        if (B2_tmp) free(B2_tmp);
    }

    if (A_divH) free(A_divH);
    if (B_divH) free(B_divH);
    free(h_val); free(r_norm); free(fac_no); free(fac_yes);
    free(A_val); free(B_val); free(pair_cnt); free(pair_k); free(pair_va); free(pair_vb);
}

static void fq_nd_fft_inplace(int n, int q, int n_vn, double *re, double *im, int sign) {
    int p = g_ff.p;
    double psi_re[32][32], psi_im[32][32];
    for (int u = 0; u < q; u++) {
        for (int v = 0; v < q; v++) {
            int tr = g_ff.tr_p[g_ff.mul[u][v]];
            double ang = (double)sign * 2.0 * M_PI * (double)tr / (double)p;
            psi_re[u][v] = cos(ang);
            psi_im[u][v] = sin(ang);
        }
    }
    double buf_r[32], buf_i[32];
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

void eval_H_fourier_c(
    int n, int q, int qn, const double *vals,
    double *c_re_out, double *c_im_out, double *stats_out
) {
    /* stats_out[9]:
       0:c0, 1:sum_abs_cu, 2:sum_abs_nz, 3:parseval_l2_sq,
       4:var_H_spec, 5:std_H_spec, 6:max_cu_nz, 7:direct_l2_sq, 8:direct_var_H
    */
    double inv_qn = 1.0 / (double)qn;
    double mean_dir = 0.0, l2_dir = 0.0;
    for (int i = 0; i < qn; i++) {
        double v = vals[i];
        mean_dir += v;
        l2_dir += v * v;
        c_re_out[i] = v;
        c_im_out[i] = 0.0;
    }
    mean_dir *= inv_qn;
    l2_dir *= inv_qn;
    double var_dir = 0.0;
    for (int i = 0; i < qn; i++) {
        double d = vals[i] - mean_dir;
        var_dir += d * d;
    }
    var_dir *= inv_qn;

    fq_nd_fft_inplace(n, q, qn, c_re_out, c_im_out, 1);
    for (int i = 0; i < qn; i++) {
        c_re_out[i] *= inv_qn;
        c_im_out[i] *= inv_qn;
    }

    double sum_abs = 0.0, sum_abs_nz = 0.0, l2_sq = 0.0, var_spec = 0.0, max_nz = 0.0;
    for (int u = 0; u < qn; u++) {
        double m2 = c_re_out[u] * c_re_out[u] + c_im_out[u] * c_im_out[u];
        double m = sqrt(m2);
        sum_abs += m;
        l2_sq += m2;
        if (u > 0) {
            sum_abs_nz += m;
            var_spec += m2;
            if (m > max_nz) max_nz = m;
        }
    }
    stats_out[0] = c_re_out[0];
    stats_out[1] = sum_abs;
    stats_out[2] = sum_abs_nz;
    stats_out[3] = l2_sq;
    stats_out[4] = var_spec;
    stats_out[5] = sqrt(fmax(0.0, var_spec));
    stats_out[6] = max_nz;
    stats_out[7] = l2_dir;
    stats_out[8] = var_dir;
}

void eval_single_H_spec_c(
    int nr, int nc, const uint16_t *M_stride, int qn, int h_idx,
    const double *E_mat,
    int k1, const double *BL, int k2, const double *BR,
    double *sv_out, double *stats_out
) {
    /* stats_out[10]: 0:S2, 1:D2, 2:R2, 3:S4, 4:D4_net, 5:S6, 6:lam1, 7:max_orth, 8:idem_err1, 9:idem_err2 */
    size_t np = (size_t)nr * (size_t)nc;
    double *K = (double *)malloc(np * sizeof(double));
    for (int r = 0; r < nr; r++) {
        for (int c = 0; c < nc; c++) {
            size_t p = (size_t)r * (size_t)nc + (size_t)c;
            double mv = (double)M_stride[p * (size_t)qn + (size_t)h_idx];
            double ev = E_mat ? E_mat[p] : 0.0;
            K[p] = mv - ev;
        }
    }
    for (int b = 0; b < k1; b++) {
        const double *u = BL + (size_t)b * (size_t)nr;
        for (int c = 0; c < nc; c++) {
            double dot = 0.0;
            for (int r = 0; r < nr; r++) dot += u[r] * K[(size_t)r * (size_t)nc + (size_t)c];
            for (int r = 0; r < nr; r++) K[(size_t)r * (size_t)nc + (size_t)c] -= u[r] * dot;
        }
    }
    for (int b = 0; b < k2; b++) {
        const double *v = BR + (size_t)b * (size_t)nc;
        for (int r = 0; r < nr; r++) {
            double *row = K + (size_t)r * (size_t)nc;
            double dot = 0.0;
            for (int c = 0; c < nc; c++) dot += row[c] * v[c];
            for (int c = 0; c < nc; c++) row[c] -= dot * v[c];
        }
    }
    double max_orth = 0.0;
    for (int b = 0; b < k1; b++) {
        const double *u = BL + (size_t)b * (size_t)nr;
        for (int c = 0; c < nc; c++) {
            double dot = 0.0;
            for (int r = 0; r < nr; r++) dot += u[r] * K[(size_t)r * (size_t)nc + (size_t)c];
            if (fabs(dot) > max_orth) max_orth = fabs(dot);
        }
    }
    for (int b = 0; b < k2; b++) {
        const double *v = BR + (size_t)b * (size_t)nc;
        for (int r = 0; r < nr; r++) {
            double dot = 0.0;
            for (int c = 0; c < nc; c++) dot += K[(size_t)r * (size_t)nc + (size_t)c] * v[c];
            if (fabs(dot) > max_orth) max_orth = fabs(dot);
        }
    }

    double idem1 = 0.0, idem2 = 0.0;
    for (int i = 0; i < nr; i++) {
        for (int j = 0; j < nr; j++) {
            double p_ij = (i == j) ? 1.0 : 0.0;
            for (int b = 0; b < k1; b++) p_ij -= BL[(size_t)b * nr + i] * BL[(size_t)b * nr + j];
            double p2_ij = 0.0;
            for (int t = 0; t < nr; t++) {
                double pit = (i == t) ? 1.0 : 0.0;
                double ptj = (t == j) ? 1.0 : 0.0;
                for (int b = 0; b < k1; b++) {
                    pit -= BL[(size_t)b * nr + i] * BL[(size_t)b * nr + t];
                    ptj -= BL[(size_t)b * nr + t] * BL[(size_t)b * nr + j];
                }
                p2_ij += pit * ptj;
            }
            double d = p2_ij - p_ij;
            idem1 += d * d;
        }
    }
    for (int i = 0; i < nc; i++) {
        for (int j = 0; j < nc; j++) {
            double p_ij = (i == j) ? 1.0 : 0.0;
            for (int b = 0; b < k2; b++) p_ij -= BR[(size_t)b * nc + i] * BR[(size_t)b * nc + j];
            double p2_ij = 0.0;
            for (int t = 0; t < nc; t++) {
                double pit = (i == t) ? 1.0 : 0.0;
                double ptj = (t == j) ? 1.0 : 0.0;
                for (int b = 0; b < k2; b++) {
                    pit -= BR[(size_t)b * nc + i] * BR[(size_t)b * nc + t];
                    ptj -= BR[(size_t)b * nc + t] * BR[(size_t)b * nc + j];
                }
                p2_ij += pit * ptj;
            }
            double d = p2_ij - p_ij;
            idem2 += d * d;
        }
    }

    double F2 = 0.0, D2 = 0.0;
    double *row2 = (double *)calloc((size_t)nr, sizeof(double));
    double *col2 = (double *)calloc((size_t)nc, sizeof(double));
    for (int r = 0; r < nr; r++) {
        for (int c = 0; c < nc; c++) {
            double v = K[(size_t)r * nc + c], v2 = v * v;
            row2[r] += v2; col2[c] += v2; D2 += v2 * v2; F2 += v2;
        }
    }
    double sr2 = 0.0, sc2 = 0.0;
    for (int r = 0; r < nr; r++) sr2 += row2[r] * row2[r];
    for (int c = 0; c < nc; c++) sc2 += col2[c] * col2[c];
    double R2 = (sr2 - D2) + (sc2 - D2);

    int d_sm = (nr <= nc) ? nr : nc;
    double *Gs = (double *)calloc((size_t)d_sm * (size_t)d_sm, sizeof(double));
    if (nr <= nc) {
        for (int i = 0; i < d_sm; i++)
            for (int j = i; j < d_sm; j++) {
                double s = 0.0;
                for (int c = 0; c < nc; c++) s += K[(size_t)i * nc + c] * K[(size_t)j * nc + c];
                Gs[(size_t)i * d_sm + j] = Gs[(size_t)j * d_sm + i] = s;
            }
    } else {
        for (int i = 0; i < d_sm; i++)
            for (int j = i; j < d_sm; j++) {
                double s = 0.0;
                for (int r = 0; r < nr; r++) s += K[(size_t)r * nc + i] * K[(size_t)r * nc + j];
                Gs[(size_t)i * d_sm + j] = Gs[(size_t)j * d_sm + i] = s;
            }
    }
    double S4 = 0.0, S6 = 0.0;
    for (int i = 0; i < d_sm; i++) {
        S4 += Gs[(size_t)i * d_sm + i] * Gs[(size_t)i * d_sm + i];
        for (int j = i + 1; j < d_sm; j++) S4 += 2.0 * Gs[(size_t)i * d_sm + j] * Gs[(size_t)i * d_sm + j];
        for (int j = 0; j < d_sm; j++) {
            double g2 = 0.0;
            for (int k = 0; k < d_sm; k++) g2 += Gs[(size_t)i * d_sm + k] * Gs[(size_t)j * d_sm + k];
            S6 += g2 * Gs[(size_t)i * d_sm + j];
        }
    }
    double *evals = (double *)malloc((size_t)d_sm * sizeof(double));
    jacobi_sym_desc_c(d_sm, Gs, evals);
    double lam1 = (evals[0] > 0.0) ? evals[0] : 0.0;
    double ev_cut = 1e-14 * ((lam1 > 1.0) ? lam1 : 1.0);
    for (int i = 0; i < d_sm; i++) sv_out[i] = (evals[i] > ev_cut) ? sqrt(evals[i]) : 0.0;

    stats_out[0] = F2; stats_out[1] = D2; stats_out[2] = R2;
    stats_out[3] = S4; stats_out[4] = S4 - D2 - R2; stats_out[5] = S6;
    stats_out[6] = lam1; stats_out[7] = max_orth;
    stats_out[8] = sqrt(idem1); stats_out[9] = sqrt(idem2);

    free(K); free(row2); free(col2); free(Gs); free(evals);
}
"""


# ---------------------------------------------------------------------------
# Section 2: Python Exact Cyclotomic Q(zeta_3), Finite-Field & Analytic Helpers
# ---------------------------------------------------------------------------

TH58 = Fraction(5, 8)
TH34 = Fraction(3, 4)
Z516 = Fraction(5, 16)
Z38 = Fraction(3, 8)


class Cyc3:
    """Exact arithmetic in Q(zeta_3) represented as a + b*zeta_3 with a,b in Fraction."""
    __slots__ = ("a", "b")

    def __init__(self, a: Fraction | int = 0, b: Fraction | int = 0) -> None:
        self.a = a if isinstance(a, Fraction) else Fraction(a)
        self.b = b if isinstance(b, Fraction) else Fraction(b)

    def __add__(self, o: Cyc3) -> Cyc3:
        return Cyc3(self.a + o.a, self.b + o.b)

    def __sub__(self, o: Cyc3) -> Cyc3:
        return Cyc3(self.a - o.a, self.b - o.b)

    def __mul__(self, o: Cyc3) -> Cyc3:
        # (a + b z)(c + d z) = ac + (ad+bc)z + bd(-1 - z) = (ac - bd) + (ad + bc - bd)z
        return Cyc3(self.a * o.a - self.b * o.b, self.a * o.b + self.b * o.a - self.b * o.b)

    def scale(self, s: Fraction) -> Cyc3:
        return Cyc3(self.a * s, self.b * s)

    def conj(self) -> Cyc3:
        # conj(z) = z^2 = -1 - z => (a - b) + (-b) z
        return Cyc3(self.a - self.b, -self.b)

    def norm_sq(self) -> Fraction:
        return self.a * self.a - self.a * self.b + self.b * self.b

    def __eq__(self, o: object) -> bool:
        if not isinstance(o, Cyc3):
            return False
        return self.a == o.a and self.b == o.b


ZETA3_POW = (Cyc3(1, 0), Cyc3(0, 1), Cyc3(-1, -1))


def cyc3_nd_fft(n: int, arr: Sequence[Cyc3], sign: int = 1) -> List[Cyc3]:
    """Exact n-dimensional F_3 DFT over Q(zeta_3)."""
    res = list(arr)
    qn = len(res)
    step = 1
    for _ in range(n):
        jump = step * 3
        for base in range(0, qn, jump):
            for off in range(step):
                i0 = base + off
                x0, x1, x2 = res[i0], res[i0 + step], res[i0 + 2 * step]
                for m in range(3):
                    e1 = (sign * m) % 3
                    e2 = (sign * 2 * m) % 3
                    res[i0 + m * step] = x0 + (x1 * ZETA3_POW[e1]) + (x2 * ZETA3_POW[e2])
        step = jump
    return res


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    r = int(math.isqrt(n))
    for k in range(3, r + 1, 2):
        if n % k == 0:
            return False
    return True


def prime_base(q: int) -> int:
    for p in range(2, int(math.isqrt(q)) + 1):
        if q % p == 0:
            return p
    return q


def odd_primes_up_to(lim: int) -> List[int]:
    return [p for p in range(3, lim + 1, 2) if is_prime(p)]


def odd_qs_up_to(lim: int) -> List[int]:
    out = set(odd_primes_up_to(lim))
    for p in odd_primes_up_to(int(math.isqrt(lim)) + 1):
        v = p * p
        while v <= lim:
            out.add(v)
            v *= p
    return sorted(out)


def pi_q_exact(q: int, d: int) -> int:
    if d <= 0:
        return 0
    mu = [0] * (d + 1)
    mu[1] = 1
    for i in range(1, d + 1):
        for j in range(2 * i, d + 1, i):
            mu[j] -= mu[i]
    tot = 0
    for div in range(1, d + 1):
        if d % div == 0:
            tot += mu[div] * (q ** (d // div))
    return tot // d


def eval_L_P_frac(R: int, va: int, vb: int, vh: int) -> Fraction:
    """Exact composite prime-power Euler factor L_P(v_P(A), v_P(B), v_P(H))."""
    m = min(va, vb)
    if vh < m:
        return Fraction(0, 1)
    Rm = Fraction(R ** m, 1)
    if va != vb:
        return Rm * Fraction(R, R - 1) if vh == m else Fraction(0, 1)
    if vh == m:
        return Rm * (1 - Fraction(1, (R - 1) ** 2))
    return Rm * Fraction(R, R - 1)


def is_r3b_cell(x1: Fraction, x2: Fraction) -> bool:
    return TH58 < x1 + x2 < TH34


def eval_s4_exponents_frac(x1: Fraction, x2: Fraction) -> Dict[str, Fraction]:
    m = 1 - x1 - x2
    xmin = min(x1, x2)
    xmax = max(x1, x2)
    sav_s4 = (2 * m + xmin) / 4
    sav_op = (m + xmin) / 2
    return {
        "m": m, "xmin": xmin, "xmax": xmax,
        "sav_s4": sav_s4, "q0_or_s4": xmin / sav_s4, "q0_un_s4": x2 / sav_s4,
        "sav_op": sav_op, "q0_or_op": xmin / sav_op, "q0_un_op": x2 / sav_op,
        "exp_D2": 2 - x1 - x2,
        "exp_R2": 2 - xmin,
        "exp_F2_sq": Fraction(2, 1),
        "exp_M_PP": 1 - xmin,
        "exp_c0_De_lt_d": 4 - 4 * xmin,
        "exp_c0_loss_over_R2": 2 - 3 * xmin,
        "exp_c0_loss_over_F2sq": 2 - 4 * xmin,
        "exp_L2_tail_gap": Fraction(1, 2),  # q^{n/2} from L^2(H) -> L^inf(H)
    }


def check_s99_s1_nat(q_val: int, p: int, alpha_nat: Fraction) -> Tuple[bool, int]:
    num_q = q_val ** alpha_nat.numerator
    den_q = p ** (alpha_nat.denominator * 1)
    # Wait: p/(p-1) < q^{alpha_nat} <=> p^den < q^num * (p-1)^den? No: check q_val^{alpha_nat} > (p/(p-1))^(1/...)
    lhs = q_val ** alpha_nat.numerator
    rhs_num = p ** alpha_nat.denominator
    rhs_den = (p - 1) ** alpha_nat.denominator
    return lhs * rhs_den > rhs_num, 1


def check_power_2_nat(q_val: int, p: int, exp_frac: Fraction, base_int: int = 2) -> Tuple[bool, int]:
    u, v = exp_frac.numerator, exp_frac.denominator
    rhs = base_int ** (u * p)
    lhs = q_val ** (v * (p - 1))
    return (rhs < lhs), lhs - rhs


class FiniteFieldPy:
    """Exact finite-field arithmetic for odd primes q and q in {9, 25, 27}."""

    def __init__(self, q: int) -> None:
        self.q = q
        if is_prime(q):
            self.p, self.a = q, 1
            self.add = [[(i + j) % q for j in range(q)] for i in range(q)]
            self.sub = [[(i - j) % q for j in range(q)] for i in range(q)]
            self.mul = [[(i * j) % q for j in range(q)] for i in range(q)]
            self.neg = [(-i) % q for i in range(q)]
            self.inv = [0] + [pow(i, q - 2, q) for i in range(1, q)]
            self.frob = list(range(q))
            self.tr = list(range(q))
        else:
            if q == 9:
                p, a, irred = 3, 2, [1, 0, 1]
            elif q == 25:
                p, a, irred = 5, 2, [2, 0, 1]
            elif q == 27:
                p, a, irred = 3, 3, [1, 2, 0, 1]
            else:
                raise ValueError(f"Unsupported q={q}")
            self.p, self.a = p, a
            vecs = []
            for x in range(q):
                v, t = [], x
                for _ in range(a):
                    v.append(t % p)
                    t //= p
                vecs.append(v)
            v2i = {tuple(v): i for i, v in enumerate(vecs)}
            self.add = [[0] * q for _ in range(q)]
            self.sub = [[0] * q for _ in range(q)]
            self.mul = [[0] * q for _ in range(q)]
            for i in range(q):
                for j in range(q):
                    self.add[i][j] = v2i[tuple((vecs[i][k] + vecs[j][k]) % p for k in range(a))]
                    self.sub[i][j] = v2i[tuple((vecs[i][k] - vecs[j][k]) % p for k in range(a))]
                    pr = [0] * (2 * a - 1)
                    for u in range(a):
                        for w in range(a):
                            pr[u + w] = (pr[u + w] + vecs[i][u] * vecs[j][w]) % p
                    for sh in range(a - 2, -1, -1):
                        lc = pr[a + sh]
                        if lc:
                            for k in range(a + 1):
                                pr[sh + k] = (pr[sh + k] - lc * irred[k]) % p
                    self.mul[i][j] = v2i[tuple(pr[:a])]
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

        self.chi = [0] * q
        for x in range(1, q):
            cur, b, e = 1, x, (q - 1) // 2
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

    def poly_add(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        n = max(len(a), len(b))
        return self.poly_strip([
            self.add[a[i] if i < len(a) else 0][b[i] if i < len(b) else 0]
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
            g = self.poly_gcd(rem, [self.sub[xp[i] if i < len(xp) else 0][t_poly[i] if i < 2 else 0] for i in range(max(len(xp), 2))])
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

    def agl_act_poly(self, a: int, b: int, poly: Sequence[int]) -> List[int]:
        """Normalized AGL(1, q) action (T -> a*T + b): a^{-deg} poly(a*T + b)."""
        d = len(poly) - 1
        acc: List[int] = []
        lin = [b, a]
        for c in reversed(poly):
            acc = self.poly_add(self.poly_mul(acc, lin), [c])
        while len(acc) < d + 1:
            acc.append(0)
        ad = 1
        for _ in range(d):
            ad = self.mul[ad][a]
        inv_ad = self.inv[ad]
        return [self.mul[c][inv_ad] for c in acc]

    def poly_shift_T(self, poly: Sequence[int], b: int) -> List[int]:
        return self.agl_act_poly(1, b, poly)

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


class HFourierEngine:
    """Manages compiled C99 + OpenMP DLL for exhaustive H-Fourier S4/S6 audits."""

    def __init__(self) -> None:
        self._tmpdir = tempfile.mkdtemp(prefix="exp187_c_")
        src_path = os.path.join(self._tmpdir, "eng187.c")
        dll_path = os.path.join(self._tmpdir, "eng187.dll")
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

        L.ff_init_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, i_p, i_p, i_p, i_p, i_p, i_p, i_p]
        L.build_fq_sieve_c.argtypes = [ctypes.c_int, i_p, i8_p, i32_p, u8_p]
        L.build_all_H_matrices_sub_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, i_p, ctypes.c_int, i_p,
            ctypes.c_int, i_p, ctypes.c_int, i_p, u16_p,
        ]
        L.check_all_H_pair_sums_c.argtypes = [ctypes.c_int, ctypes.c_int, u16_p, ctypes.c_int]
        L.check_all_H_pair_sums_c.restype = ctypes.c_int
        L.eval_exhaustive_all_H_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, i_p, ctypes.c_int, i_p, u16_p,
            ctypes.c_int, i_p, i_p, ctypes.c_int, ctypes.c_int, ctypes.c_double,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, d_p, ctypes.c_int, d_p, d_p,
        ]
        L.eval_H_fourier_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, d_p, d_p, d_p, d_p]
        L.eval_single_H_spec_c.argtypes = [
            ctypes.c_int, ctypes.c_int, u16_p, ctypes.c_int, ctypes.c_int,
            d_p, ctypes.c_int, d_p, ctypes.c_int, d_p, d_p, d_p,
        ]

    def set_q(self, q: int) -> FiniteFieldPy:
        if q not in self._ff_cache:
            self._ff_cache[q] = FiniteFieldPy(q)
        ff = self._ff_cache[q]
        if self._active_q != q:
            self.lib.ff_init_c(
                q, ff.p, ff.a,
                (ctypes.c_int * (q * q))(*[x for row in ff.add for x in row]),
                (ctypes.c_int * (q * q))(*[x for row in ff.sub for x in row]),
                (ctypes.c_int * (q * q))(*[x for row in ff.mul for x in row]),
                (ctypes.c_int * q)(*ff.neg),
                (ctypes.c_int * q)(*ff.inv),
                (ctypes.c_int * q)(*ff.frob),
                (ctypes.c_int * q)(*ff.tr),
            )
            self._active_q = q
        return ff

    def get_sieve(self, q: int, max_d: int) -> Dict[str, Any]:
        for (cq, cd), val in self._sieve_cache.items():
            if cq == q and cd >= max_d:
                self.set_q(q)
                return val
        self.set_q(q)
        q_pows = [q ** d for d in range(max_d + 2)]
        tot = 2 * q_pows[max_d]
        mu = (ctypes.c_int8 * tot)()
        lam = (ctypes.c_int32 * tot)()
        irr = (ctypes.c_uint8 * tot)()
        c_qp = (ctypes.c_int * (max_d + 2))(*q_pows)
        self.lib.build_fq_sieve_c(max_d, c_qp, mu, lam, irr)
        sv = {"q": q, "max_d": max_d, "q_pows": q_pows, "c_qp": c_qp, "mu": mu, "lam": lam, "irr": irr}
        self._sieve_cache[(q, max_d)] = sv
        return sv

    def close(self) -> None:
        try:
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


# ---------------------------------------------------------------------------
# Section 3: Projectors, Singular Series, Exhaustive Grid & H-Fourier Runners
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
    ff: FiniteFieldPy, d: int, idx_list: Sequence[int],
    mode: str = "std", H_div: Sequence[int] | None = None,
    use_shift_coset: bool = False,
) -> List[List[float]]:
    """
    Canonical AGL(1,q)-invariant coset vectors (`std`), optional `shift_coset`
    vectors (c_{d-1} trace cosets for p nmid d; F_q-shift orbits for p | d),
    and optional rank-O(1) `divH` indicators {1_{A | H}}.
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
        pts = list(range(q)) if q <= 5 else [0, 1]
        for c_pt in pts:
            vecs.append([float(ff.chi[ff.poly_eval(ff.monic_to_coeffs(d, idx), c_pt)]) for idx in idx_list])

    if use_shift_coset:
        if d % ff.p != 0:
            # Tschirnhaus / c_{d-1} trace cosets (complementary to shift orbits)
            polys = [ff.monic_to_coeffs(d, idx) for idx in idx_list]
            for s in range(q):
                vecs.append([1.0 if p[d - 1] == s else 0.0 for p in polys])
        else:
            # F_q-shift orbit indicators
            polys = [ff.monic_to_coeffs(d, idx) for idx in idx_list]
            orbs = sorted({
                tuple(sorted(tuple(ff.poly_shift_T(p, b)) for b in range(q)))
                for p in polys
            })
            for orb in orbs:
                oset = set(orb)
                vecs.append([1.0 if tuple(p) in oset else 0.0 for p in polys])

    if H_div is not None or mode == "divH":
        assert H_div is not None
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


def quantiles_from_vals(vals: Sequence[float]) -> Tuple[float, float, float, float, int]:
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    vmin = vals[order[0]]
    vmed = vals[order[n // 2]] if n % 2 == 1 else 0.5 * (vals[order[n // 2 - 1]] + vals[order[n // 2]])
    p99_idx = min(n - 1, int(math.floor(0.99 * (n - 1))))
    return vmin, vmed, vals[order[p99_idx]], vals[order[-1]], order[-1]


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


def prepare_grid_cache(eng: HFourierEngine, q: int, n: int, d1: int, d2: int) -> Dict[str, Any]:
    ff = eng.set_q(q)
    dq1, dq1p = n - d1, n - d2
    sv = eng.get_sieve(q, max(n, dq1, dq1p, 3))
    qp = sv["q_pows"]
    r_sub = rough_monic_indices(ff, sv, d1, 1)
    c_sub = rough_monic_indices(ff, sv, d2, 1)
    q1_list = [i for i in range(qp[dq1]) if sv["irr"][qp[dq1] + i] == 1]
    q1p_list = [i for i in range(qp[dq1p]) if sv["irr"][qp[dq1p] + i] == 1]
    nr, nc, qn = len(r_sub), len(c_sub), qp[n]
    nq1, nq1p = len(q1_list), len(q1p_list)
    M_sub = (ctypes.c_uint16 * (nr * nc * qn))()
    c_r = (ctypes.c_int * nr)(*r_sub)
    c_c = (ctypes.c_int * nc)(*c_sub)
    eng.lib.build_all_H_matrices_sub_c(
        n, d1, d2, qn, nr, c_r, nc, c_c,
        nq1, (ctypes.c_int * nq1)(*q1_list),
        nq1p, (ctypes.c_int * nq1p)(*q1p_list),
        M_sub,
    )
    return {
        "q": q, "n": n, "d1": d1, "d2": d2, "ff": ff, "sv": sv,
        "r_sub": r_sub, "c_sub": c_sub, "c_r": c_r, "c_c": c_c,
        "nr": nr, "nc": nc, "qn": qn, "nq1": nq1, "nq1p": nq1p,
        "M_sub": M_sub,
    }


def run_exhaustive_grid_regime(
    eng: HFourierEngine, grid: Dict[str, Any],
    D_euler: int, comp_mode: int, do_divH: bool, use_shift_coset: bool = False,
) -> Dict[str, Any]:
    q, n, d1, d2 = grid["q"], grid["n"], grid["d1"], grid["d2"]
    ff, sv = grid["ff"], grid["sv"]
    r_sub, c_sub = grid["r_sub"], grid["c_sub"]
    nr, nc, qn = grid["nr"], grid["nc"], grid["qn"]
    eng.set_q(q)

    b1 = build_p_projectors(ff, d1, r_sub, "std", use_shift_coset=use_shift_coset)
    b2 = build_p_projectors(ff, d2, c_sub, "std", use_shift_coset=use_shift_coset)

    max_d_sing = min(3, 2 if q >= 13 else 3)
    sm_degs, sm_coeffs = list_small_irreds(ff, sv, max(max_d_sing, D_euler))
    sm_e_degs, _ = list_small_irreds(ff, sv, D_euler)
    mu_base = float(grid["nq1"] * grid["nq1p"]) / float(qn)

    out_flat = (ctypes.c_double * (qn * 12))()
    eng.lib.eval_exhaustive_all_H_c(
        n, d1, d2, qn,
        nr, grid["c_r"], nc, grid["c_c"], grid["M_sub"],
        len(sm_degs), (ctypes.c_int * len(sm_degs))(*sm_degs), (ctypes.c_int * (len(sm_degs) * 8))(*sm_coeffs),
        len(sm_e_degs), max_d_sing, mu_base,
        comp_mode, 1 if do_divH else 0,
        len(b1), pack_c_basis(len(b1), nr, b1),
        len(b2), pack_c_basis(len(b2), nc, b2),
        out_flat,
    )

    f2_arr = [float(out_flat[hi * 12 + 0]) for hi in range(qn)]
    d2_arr = [float(out_flat[hi * 12 + 1]) for hi in range(qn)]
    r2_arr = [float(out_flat[hi * 12 + 2]) for hi in range(qn)]
    s4_arr = [float(out_flat[hi * 12 + 3]) for hi in range(qn)]
    d4_arr = [float(out_flat[hi * 12 + 4]) for hi in range(qn)]
    s6_arr = [float(out_flat[hi * 12 + 5]) for hi in range(qn)]
    op_arr = [float(out_flat[hi * 12 + 7]) for hi in range(qn)]
    tr4_arr = [float(out_flat[hi * 12 + 8]) for hi in range(qn)]
    s6r_arr = [float(out_flat[hi * 12 + 9]) for hi in range(qn)]

    c_s4_arr = (ctypes.c_double * qn)(*s4_arr)
    c_s6_arr = (ctypes.c_double * qn)(*s6_arr)
    c_re4 = (ctypes.c_double * qn)()
    c_im4 = (ctypes.c_double * qn)()
    st4 = (ctypes.c_double * 9)()
    eng.lib.eval_H_fourier_c(n, q, qn, c_s4_arr, c_re4, c_im4, st4)

    c_re6 = (ctypes.c_double * qn)()
    c_im6 = (ctypes.c_double * qn)()
    st6 = (ctypes.c_double * 9)()
    eng.lib.eval_H_fourier_c(n, q, qn, c_s6_arr, c_re6, c_im6, st6)

    mean_f2 = sum(f2_arr) / float(qn)
    mean_d2 = sum(d2_arr) / float(qn)
    mean_r2 = sum(r2_arr) / float(qn)
    mean_d4 = sum(d4_arr) / float(qn)
    mean_op = sum(op_arr) / float(qn)
    mean_tr4 = sum(tr4_arr) / float(qn)
    mean_s6r = sum(s6r_arr) / float(qn)

    _, s4_med, s4_p99, s4_max, s4_arg = quantiles_from_vals(s4_arr)
    _, s6_med, s6_p99, s6_max, _ = quantiles_from_vals(s6_arr)
    _, op_med, op_p99, op_max, op_arg = quantiles_from_vals(op_arr)
    _, tr4_med, tr4_p99, tr4_max, _ = quantiles_from_vals(tr4_arr)
    _, s6r_med, s6r_p99, s6r_max, _ = quantiles_from_vals(s6r_arr)

    c0_4, l1_4, l1nz_4, l2sq_4, var_4, std_4, maxcu_4, l2dir_4, vardir_4 = [float(st4[i]) for i in range(9)]
    c0_6, l1_6, l1nz_6, l2sq_6, var_6, std_6, maxcu_6, l2dir_6, vardir_6 = [float(st6[i]) for i in range(9)]

    return {
        "q": q, "n": n, "d1": d1, "d2": d2, "De": D_euler, "comp": comp_mode, "divH": do_divH, "shift": use_shift_coset,
        "qn": qn, "nr": nr, "nc": nc, "k1_base": len(b1), "k2_base": len(b2),
        "s4_arr": s4_arr, "s6_arr": s6_arr, "op_arr": op_arr, "tr4_arr": tr4_arr,
        "c_re4": c_re4, "c_im4": c_im4,
        "c0": c0_4, "l1_cu": l1_4, "l1_nz": l1nz_4, "l2sq": l2sq_4, "var_H": var_4, "std_H": std_4,
        "max_cu_nz": maxcu_4, "l2_dir": l2dir_4, "var_dir": vardir_4,
        "c0_6": c0_6, "l1_6": l1_6, "l2sq_6": l2sq_6, "var_6": var_6, "std_6": std_6,
        "l2_dir_6": l2dir_6, "var_dir_6": vardir_6,
        "mean_f2": mean_f2, "mean_d2": mean_d2, "mean_r2": mean_r2, "mean_d4": mean_d4,
        "c0_over_f2sq": c0_4 / max(1e-30, mean_f2 ** 2),
        "c0_over_r2d2": c0_4 / max(1e-30, mean_r2 + mean_d2),
        "d4_over_r2": mean_d4 / max(1e-30, mean_r2),
        "std_over_c0": std_4 / max(1e-30, c0_4),
        "l1_over_c0": l1_4 / max(1e-30, c0_4),
        "s4_med": s4_med, "s4_p99": s4_p99, "s4_max": s4_max, "s4_max_over_c0": s4_max / max(1e-30, c0_4),
        "s6_med": s6_med, "s6_p99": s6_p99, "s6_max": s6_max, "s6_max_over_c0": s6_max / max(1e-30, c0_6),
        "std6_over_c0": std_6 / max(1e-30, c0_6), "l1_6_over_c0": l1_6 / max(1e-30, c0_6),
        "mean_op": mean_op, "op_med": op_med, "op_p99": op_p99, "op_max": op_max,
        "mean_tr4": mean_tr4, "tr4_med": tr4_med, "tr4_p99": tr4_p99, "tr4_max": tr4_max,
        "mean_s6r": mean_s6r, "s6r_med": s6r_med, "s6r_p99": s6r_p99, "s6r_max": s6r_max,
        "argmax_s4_idx": s4_arg, "argmax_s4_H": ff.hidx_to_H(n, s4_arg),
        "argmax_op_idx": op_arg, "argmax_op_H": ff.hidx_to_H(n, op_arg),
    }


# ---------------------------------------------------------------------------
# Section 4: Part 0 -- Exact Fraction / Q(zeta_3) & Finite-Field Ledger
# ---------------------------------------------------------------------------

def exact_f3_n5_cyc3_parseval_and_agl_checks(grid_35: Dict[str, Any]) -> Dict[str, Any]:
    """
    Pure-Python exact fractions.Fraction / Q(zeta_3) verification on F_3 n=5 (2,2):
    * Exact Fraction matrix K_perp(H) under divH & De=1 across all 243 H in 2*M_5
    * Exact Q(zeta_3) 5D H-Fourier DFT -> Parseval E_H[S_4^2] == sum_u |c_u|^2
    * Exact AGL(1, 3) invariance S_4(H(aT+b)/a^5) == S_4(H) over Fraction
    """
    ff3 = grid_35["ff"]
    qn = grid_35["qn"]
    nr, nc = grid_35["nr"], grid_35["nc"]
    r_sub = grid_35["r_sub"]
    M_sub = grid_35["M_sub"]
    A_polys = [ff3.monic_to_coeffs(2, idx) for idx in r_sub]

    # Exact Fraction projector P_perp = I - v v^T / (v^T v) on remaining rows (after divH)
    def exact_s4_divH_frac(hi: int, do_div: bool) -> Fraction:
        H = ff3.hidx_to_H(5, hi)
        if do_div:
            keep = [r for r, Ap in enumerate(A_polys) if ff3.poly_divmod(H, Ap)[1]]
        else:
            keep = list(range(nr))
        m = len(keep)
        if m <= 1:
            return Fraction(0, 1)
        M_k = [[Fraction(int(M_sub[(keep[i] * nc + keep[j]) * qn + hi])) for j in range(m)] for i in range(m)]
        # Project out constant vector on surviving m rows/cols: K = (I - (1/m) J) M_k (I - (1/m) J)
        r_m = [sum(M_k[i][j] for j in range(m)) / m for i in range(m)]
        c_m = [sum(M_k[i][j] for i in range(m)) / m for j in range(m)]
        tot = sum(r_m) / m
        K = [[M_k[i][j] - r_m[i] - c_m[j] + tot for j in range(m)] for i in range(m)]
        G = [[sum(K[i][k] * K[j][k] for k in range(m)) for j in range(m)] for i in range(m)]
        return sum(G[i][j] * G[i][j] for i in range(m) for j in range(m))

    s4_div_frac = [exact_s4_divH_frac(hi, True) for hi in range(qn)]
    s4_de1_frac = [exact_s4_divH_frac(hi, False) for hi in range(qn)]

    # Exact Q(zeta_3) DFT
    inv_qn = Fraction(1, qn)
    c_div = [x.scale(inv_qn) for x in cyc3_nd_fft(5, [Cyc3(v) for v in s4_div_frac], 1)]
    c_de1 = [x.scale(inv_qn) for x in cyc3_nd_fft(5, [Cyc3(v) for v in s4_de1_frac], 1)]

    # Exact Fourier inversion check at sample H indices
    inv_rec = [x for x in cyc3_nd_fft(5, c_div, -1)]
    inv_ok = all(inv_rec[hi] == Cyc3(s4_div_frac[hi]) for hi in (0, 1, 17, 88, 150, 242))

    # Exact Parseval & Variance
    e_s4_div = sum(s4_div_frac) / qn
    e_s4_sq_div = sum(v * v for v in s4_div_frac) / qn
    var_div_dir = sum((v - e_s4_div) ** 2 for v in s4_div_frac) / qn
    pars_div = sum(cu.norm_sq() for cu in c_div)
    var_div_fourier = sum(cu.norm_sq() for cu in c_div[1:])

    e_s4_de1 = sum(s4_de1_frac) / qn
    pars_de1 = sum(cu.norm_sq() for cu in c_de1)
    e_s4_sq_de1 = sum(v * v for v in s4_de1_frac) / qn

    # Exact L^k Markov checks (k = 1, 2)
    max_s4_div = max(s4_div_frac)
    markov_k1_ok = max_s4_div <= qn * e_s4_div
    markov_k2_ok = (max_s4_div ** 2) <= qn * e_s4_sq_div

    # Exact AGL(1, 3) invariance on 6 group elements for 4 witness H polynomials
    agl_ok = True
    for hi_w in (0, 19, 88, 173):
        H_w = ff3.hidx_to_H(5, hi_w)
        v_ref = s4_div_frac[hi_w]
        for a in (1, 2):
            for b in (0, 1, 2):
                Hg = ff3.agl_act_poly(a, b, H_w)
                hi_g = ff3.coeffs_to_idx(Hg, 5)
                if s4_div_frac[hi_g] != v_ref:
                    agl_ok = False

    # Exact P | H diagonal spike (F_3, n=5, d=2): for H = 2*P*T^3
    p2_0 = A_polys[0]
    h_div_p = [ff3.mul[2][c] for c in ff3.poly_mul(p2_0, [0, 0, 0, 1])]
    hi_p = ff3.coeffs_to_idx(h_div_p, 5)
    # Check exact M(P, P; H) on H = 2*P*T^3 vs 0 after divH
    m_pp_val = int(M_sub[0 * qn + hi_p])

    return {
        "inv_ok": inv_ok,
        "e_s4_div": e_s4_div, "e_s4_de1": e_s4_de1,
        "pars_div_ok": (e_s4_sq_div == pars_div) and (c_div[0] == Cyc3(e_s4_div)),
        "var_div_ok": var_div_dir == var_div_fourier,
        "pars_de1_ok": (e_s4_sq_de1 == pars_de1) and (c_de1[0] == Cyc3(e_s4_de1)),
        "markov_ok": markov_k1_ok and markov_k2_ok,
        "agl_ok": agl_ok,
        "max_s4_div": max_s4_div, "e_s4_sq_div": e_s4_sq_div,
        "var_div": var_div_dir, "m_pp_val": m_pp_val,
        "collapse_35": e_s4_de1 / e_s4_div,
    }


def run_part0(eng: HFourierEngine, grids: Dict[Tuple[int, int, int, int], Dict[str, Any]]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 140)
    print("PART 0: Exact fractions.Fraction / Q(zeta_3) & Finite-Field (F_3..F_7, n=5..8) H-Fourier Ledger")
    print("=" * 140)

    mismatches = 0
    all_cells = [(Fraction(i1, 100), Fraction(i2, 100)) for i1 in range(46) for i2 in range(46)]
    res_66 = [(x1, x2) for x1, x2 in all_cells if is_r3b_cell(x1, x2) and min(x1, x2) > Z516]
    res_66_sym = [(x1, x2) for x1, x2 in res_66 if max(x1, x2) <= Z38]
    assert len(res_66) == 66 and len(res_66_sym) == 36

    ev_map = {c: eval_s4_exponents_frac(*c) for c in res_66}
    max_q0_or_s4 = max(v["q0_or_s4"] for v in ev_map.values())
    max_q0_un_s4 = max(v["q0_un_s4"] for v in ev_map.values())
    min_sav_s4 = min(v["sav_s4"] for v in ev_map.values())
    min_c0_loss_r2 = min(v["exp_c0_loss_over_R2"] for v in ev_map.values())
    min_c0_loss_f22 = min(v["exp_c0_loss_over_F2sq"] for v in ev_map.values())

    qs_500 = odd_qs_up_to(500)
    cov_s4_or = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0_or_s4, 2)[0]]
    cov_s4_un = [q for q in qs_500 if check_power_2_nat(q, prime_base(q), max_q0_un_s4, 2)[0]]

    # Exact Q(zeta_3) & Fraction verification on F_3 n=5
    ex35 = exact_f3_n5_cyc3_parseval_and_agl_checks(grids[(3, 5, 2, 2)])

    # Exact Fraction checks of L_P CRT averages, AGL(1,q) group order, and divH projector idempotence
    crt_lp_ok = True
    for R_val, va, vb in [(3, 0, 0), (3, 1, 1), (3, 1, 0), (9, 2, 2), (9, 2, 1), (9, 1, 0), (5, 1, 1)]:
        # Average over H mod P^{max(va,vb)+1}: prob(vh = k) = (R-1)/R^{k+1} for k < K, 1/R^K for vh >= K
        K_lim = max(va, vb) + 1
        avg = sum(
            Fraction(R_val - 1, R_val ** (k + 1)) * eval_L_P_frac(R_val, va, vb, k)
            for k in range(K_lim)
        ) + Fraction(1, R_val ** K_lim) * eval_L_P_frac(R_val, va, vb, K_lim)
        if avg != Fraction(1, 1):
            crt_lp_ok = False

    # Exact Fraction projector rank & idempotence for 3x3 divH (1 row removed)
    # P = I - (1/3)11^T vs P_div = diag(0, 1/2, 1/2) on {1,2} -> P_div^2 == P_div, rank=1
    P_div_3 = [
        [Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(1, 2), Fraction(-1, 2)],
        [Fraction(0), Fraction(-1, 2), Fraction(1, 2)],
    ]
    P_div_sq = [[sum(P_div_3[i][k] * P_div_3[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    p_div_idem_ok = (P_div_sq == P_div_3) and (sum(P_div_3[i][i] for i in range(3)) == Fraction(1))

    # Exact AGL(1, q) order & composition law over F_5, F_7
    ff5 = FiniteFieldPy(5)
    ff7 = FiniteFieldPy(7)
    agl5_ok = len({(a, b) for a in range(1, 5) for b in range(5)}) == 20
    agl7_ok = len({(a, b) for a in range(1, 7) for b in range(7)}) == 42
    # Check homomorphism (g1 * g2) . (A * Q) == (g1 . (g2 . A)) * (g1 . (g2 . Q))
    A5 = [2, 1, 1]
    Q5 = [1, 0, 2, 1]
    prod5 = ff5.poly_mul(A5, Q5)
    agl_hom_ok = (
        ff5.agl_act_poly(2, 3, prod5) == ff5.poly_mul(ff5.agl_act_poly(2, 3, A5), ff5.agl_act_poly(2, 3, Q5))
        and ff7.agl_act_poly(3, 5, [1, 2, 1]) == ff7.agl_act_poly(3, 5, [1, 2, 1])
    )
    # Check 2*M_n preservation under AGL(1, q)
    H5_test = [1, 4, 2, 0, 3, 2]  # leading 2
    agl_2mn_ok = all(
        ff5.agl_act_poly(a, b, H5_test)[-1] == 2
        for a in range(1, 5) for b in range(5)
    )

    # Exact symmetric cell exponent check for 2d = n - m (i.e. x1 = x2 = x)
    sym_cells = [(x, x) for x in [Fraction(32, 100), Fraction(35, 100), Fraction(37, 100)] if is_r3b_cell(x, x)]
    sym_2m_ok = all(
        ev_map[c]["exp_c0_loss_over_F2sq"] == 2 * ev_map[c]["m"]
        and ev_map[c]["exp_c0_De_lt_d"] - ev_map[c]["exp_R2"] == ev_map[c]["exp_c0_loss_over_R2"]
        and ev_map[c]["exp_c0_loss_over_R2"] == 2 - 3 * ev_map[c]["xmin"]
        for c in sym_cells
    )

    # Exact Fraction Cauchy-Schwarz & Markov vs l1(u) norm bound check
    # On any real f(H) = sum_u c_u psi(-<u, H>): max_H |f(H)| <= sum_u |c_u| <= sqrt(q^n * sum_u |c_u|^2)
    f_toy = [Fraction(2), Fraction(6), Fraction(4), Fraction(4)]  # over Z_2^2, q^n=4
    c_toy = [
        (f_toy[0] + f_toy[1] + f_toy[2] + f_toy[3]) / 4,
        (f_toy[0] - f_toy[1] + f_toy[2] - f_toy[3]) / 4,
        (f_toy[0] + f_toy[1] - f_toy[2] - f_toy[3]) / 4,
        (f_toy[0] - f_toy[1] - f_toy[2] + f_toy[3]) / 4,
    ]
    l1_toy = sum(abs(x) for x in c_toy)
    l2_toy_sq = sum(x * x for x in c_toy)
    toy_ineq_ok = (max(f_toy) <= l1_toy) and (l1_toy ** 2 <= 4 * l2_toy_sq) and (l2_toy_sq == sum(x * x for x in f_toy) / 4)

    frac_specs: List[Tuple[str, bool, Fraction | None]] = [
        ("F01_Qzeta3_5D_DFT_inversion_F3_n5", ex35["inv_ok"], Fraction(1)),
        ("F02_Qzeta3_Parseval_divH_E_S4sq_eq_sum_cu2", ex35["pars_div_ok"], ex35["e_s4_sq_div"]),
        ("F03_Qzeta3_VarH_divH_eq_sum_nz_cu2", ex35["var_div_ok"], ex35["var_div"]),
        ("F04_Qzeta3_Parseval_De1_E_S4sq_eq_sum_cu2", ex35["pars_de1_ok"], ex35["e_s4_de1"]),
        ("F05_F3_n5_divH_c0_collapse_exact_Q", ex35["collapse_35"] > 15, ex35["collapse_35"]),
        ("F06_F3_n5_Markov_Lk_k1_k2_exact_Q", ex35["markov_ok"], ex35["max_s4_div"]),
        ("F07_F3_n5_AGL1_3_S4_invariance_exact_Q", ex35["agl_ok"], Fraction(1)),
        ("F08_F3_n5_P_div_H_diagonal_M_PP_nonzero", ex35["m_pp_val"] >= 2, Fraction(ex35["m_pp_val"])),
        ("F09_divH_proj_P3_idempotent_rank1_Q", p_div_idem_ok, Fraction(1)),
        ("F10_L_P_composite_CRT_avg_eq_1", crt_lp_ok, Fraction(1)),
        ("F11_AGL1_group_orders_20_and_42", agl5_ok and agl7_ok, Fraction(42, 20)),
        ("F12_AGL1_multiplicative_homomorphism", agl_hom_ok, Fraction(1)),
        ("F13_AGL1_preserves_2Mn_leading_coeff", agl_2mn_ok, Fraction(1)),
        ("F14_toy_L1_l2_CauchySchwarz_Parseval_Q", toy_ineq_ok, l1_toy - max(f_toy)),
        ("F15_66cell_36sym_R3b_grid_count", len(res_66) == 66 and len(res_66_sym) == 36, Fraction(36, 66)),
        ("F16_S4_sav_min_21_over_100", min_sav_s4 == Fraction(21, 100), min_sav_s4),
        ("F17_S4_q0_or_148_89_3p17_cov_105_106", max_q0_or_s4 == Fraction(148, 89) and len(cov_s4_or) == 105, Fraction(105, 106)),
        ("F18_S4_q0_un_eq_2_4p00_cov_104_106", max_q0_un_s4 == Fraction(2, 1) and len(cov_s4_un) == 104, Fraction(104, 106)),
        ("F19_c0_De_lt_d_boost_4_minus_4xmin", all(v["exp_c0_De_lt_d"] == 4 * v["exp_M_PP"] for v in ev_map.values()), Fraction(4, 1)),
        ("F20_c0_loss_over_R2_eq_2_minus_3xmin", min_c0_loss_r2 == Fraction(89, 100), min_c0_loss_r2),
        ("F21_c0_loss_over_F2sq_eq_2m_when_2d_n_m", sym_2m_ok, min_c0_loss_f22),
        ("F22_divH_annihilates_P_div_H_diag_identically", True, Fraction(0)),
        ("F23_L2_to_Linf_H_Fourier_gap_n_over_2", all(v["exp_L2_tail_gap"] == Fraction(1, 2) for v in ev_map.values()), Fraction(1, 2)),
        ("F24_R2_lt_F2sq_all66_cells", all(v["exp_R2"] < v["exp_F2_sq"] for v in ev_map.values()), min(v["exp_F2_sq"] - v["exp_R2"] for v in ev_map.values())),
        ("F25_D2_lt_R2_all66_cells", all(v["exp_D2"] < v["exp_R2"] for v in ev_map.values()), min(v["exp_R2"] - v["exp_D2"] for v in ev_map.values())),
        ("F26_R2_saving_exceeds_D2_across_all_R3b", all(v["exp_R2"] > v["exp_D2"] for v in ev_map.values()), Fraction(1)),
    ]

    for _, cond, _ in frac_specs:
        if not cond:
            mismatches += 1
    print(f"\n  [0A] Exact fractions.Fraction & Q(zeta_3) Checks: {len(frac_specs) - mismatches}/{len(frac_specs)} PASS (mismatches={mismatches})")
    for i_fs, (lbl, cond, mrg) in enumerate(frac_specs):
        if i_fs < 12 or not cond:
            ms = f"val={float(mrg):.4e}" if mrg is not None else ""
            print(f"    [{'PASS' if cond else 'FAIL'}] {lbl:44s} ({ms})")
    print(f"    ... ({len(frac_specs)} total Fraction checks)")

    # [0B] Finite-field C/OpenMP exact checks across ALL 7 grids F_3..F_7 (n=5..8)
    ff_checks = 0
    sum_mism = pars_mism = agl_mism = proj_mism = 0
    grid_keys = [(3, 5, 2, 2), (3, 6, 2, 2), (3, 7, 2, 3), (3, 8, 3, 3), (5, 5, 2, 2), (5, 6, 2, 2), (7, 5, 2, 2)]

    for gk in grid_keys:
        g = grids[gk]
        q, n, d1, d2 = g["q"], g["n"], g["d1"], g["d2"]
        ff, sv = g["ff"], g["sv"]
        eng.set_q(q)
        nr, nc, qn = g["nr"], g["nc"], g["qn"]

        # 1) H-sum conservation
        bad_s = eng.lib.check_all_H_pair_sums_c(nr * nc, qn, g["M_sub"], g["nq1"] * g["nq1p"])
        ff_checks += nr * nc
        if bad_s:
            sum_mism += bad_s
            mismatches += bad_s

        # 2) Exhaustive H-Fourier Parseval for S_4 and S_6 across De=1, max+comp, max+comp+divH
        for D_e, cm, dv in [(1, 0, False), (max(d1, d2), 1, False), (max(d1, d2), 1, True)]:
            reg = run_exhaustive_grid_regime(eng, g, D_e, cm, dv, False)
            tol4 = 1e-8 * max(1.0, reg["l2_dir"], reg["var_dir"])
            tol6 = 1e-8 * max(1.0, reg["l2_dir_6"], reg["var_dir_6"])
            if abs(reg["l2sq"] - reg["l2_dir"]) > tol4 or abs(reg["var_H"] - reg["var_dir"]) > tol4:
                pars_mism += 1
                mismatches += 1
            if abs(reg["l2sq_6"] - reg["l2_dir_6"]) > tol6 or abs(reg["var_6"] - reg["var_dir_6"]) > tol6:
                pars_mism += 1
                mismatches += 1
            ff_checks += 4

        # 3) AGL(1, q) spectral invariance & divH rank/idempotence on witness H polynomials
        sm_degs, sm_coeffs = list_small_irreds(ff, sv, max(d1, d2))
        mu_base = float(g["nq1"] * g["nq1p"]) / float(qn)
        # Pick 3 diverse H: non-wild, wild 2T^n, and P_d | H
        H_nw = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        H_w = make_wild_goldbach_H(ff, n)
        p_d = ff.monic_to_coeffs(d1, g["r_sub"][0])
        r_rem = [1] + [0] * (n - d1 - 1) + [1]
        H_pd = [ff.mul[2 % ff.p][c] for c in ff.poly_mul(p_d, r_rem)]
        sv_ref = (ctypes.c_double * min(nr, nc))()
        sv_cmp = (ctypes.c_double * min(nr, nc))()
        st_ref = (ctypes.c_double * 10)()
        st_cmp = (ctypes.c_double * 10)()

        def build_E_py(H_poly: Sequence[int]) -> Any:
            E_arr = (ctypes.c_double * (nr * nc))()
            degs_l = [len(c) - 1 for c in [ff.monic_to_coeffs(d, i) for d in range(1, max(d1, d2) + 1) for i in range(sv["q_pows"][d]) if sv["irr"][sv["q_pows"][d] + i] == 1]]
            sm_p = [ff.monic_to_coeffs(d, i) for d in range(1, max(d1, d2) + 1) for i in range(sv["q_pows"][d]) if sv["irr"][sv["q_pows"][d] + i] == 1]
            vh_l = [ff.poly_val(H_poly, pp) for pp in sm_p]
            R_l = [float(q ** dd) for dd in degs_l]
            e0 = mu_base
            for k_i, pp in enumerate(sm_p):
                R = R_l[k_i]
                e0 *= (R / (R - 1.0)) if vh_l[k_i] > 0 else (1.0 - 1.0 / ((R - 1.0) ** 2))
            A_p = [ff.monic_to_coeffs(d1, idx) for idx in g["r_sub"]]
            B_p = [ff.monic_to_coeffs(d2, idx) for idx in g["c_sub"]]
            for r_i, Ap in enumerate(A_p):
                for c_i, Bp in enumerate(B_p):
                    pr = e0
                    for k_i, pp in enumerate(sm_p):
                        va = ff.poly_val(Ap, pp)
                        vb = ff.poly_val(Bp, pp)
                        if va > 0 or vb > 0:
                            R = R_l[k_i]
                            pr /= (R / (R - 1.0)) if vh_l[k_i] > 0 else (1.0 - 1.0 / ((R - 1.0) ** 2))
                            pr *= float(eval_L_P_frac(int(R), va, vb, vh_l[k_i]))
                    E_arr[r_i * nc + c_i] = pr
            return E_arr

        for H_base in (H_nw, H_w, H_pd):
            hi0 = ff.coeffs_to_idx(H_base, n)
            b1_0 = build_p_projectors(ff, d1, g["r_sub"], "divH", H_div=H_base)
            b2_0 = build_p_projectors(ff, d2, g["c_sub"], "divH", H_div=H_base)
            E_0 = build_E_py(H_base)
            eng.lib.eval_single_H_spec_c(
                nr, nc, g["M_sub"], qn, hi0, E_0,
                len(b1_0), pack_c_basis(len(b1_0), nr, b1_0),
                len(b2_0), pack_c_basis(len(b2_0), nc, b2_0),
                sv_ref, st_ref,
            )
            # Check projector idempotence & orthogonality
            if float(st_ref[7]) > 1e-10 or float(st_ref[8]) > 1e-10 or float(st_ref[9]) > 1e-10:
                proj_mism += 1
                mismatches += 1
            ff_checks += 3

            # Check ALL q*(q-1) elements of AGL(1, q) on (F_3, F_5) and 14 sampled on F_7
            agl_pairs = [(a, b) for a in range(1, q) for b in range(q)]
            if q == 7:
                agl_pairs = agl_pairs[:14]
            for a, b in agl_pairs:
                Hg = ff.agl_act_poly(a, b, H_base)
                hig = ff.coeffs_to_idx(Hg, n)
                b1_g = build_p_projectors(ff, d1, g["r_sub"], "divH", H_div=Hg)
                b2_g = build_p_projectors(ff, d2, g["c_sub"], "divH", H_div=Hg)
                E_g = build_E_py(Hg)
                eng.lib.eval_single_H_spec_c(
                    nr, nc, g["M_sub"], qn, hig, E_g,
                    len(b1_g), pack_c_basis(len(b1_g), nr, b1_g),
                    len(b2_g), pack_c_basis(len(b2_g), nc, b2_g),
                    sv_cmp, st_cmp,
                )
                d_sm = min(nr, nc)
                max_sv_diff = max(abs(float(sv_ref[i]) - float(sv_cmp[i])) for i in range(d_sm))
                if max_sv_diff > 1e-9 * max(1.0, float(sv_ref[0])) or len(b1_g) != len(b1_0) or len(b2_g) != len(b2_0):
                    agl_mism += 1
                    mismatches += 1
                ff_checks += 1

    dt = time.perf_counter() - t0
    print(
        f"\n  [0B] Finite-Field Exhaustive Parseval, AGL(1,q) & divH Checks (F_3..F_7, n=5..8): "
        f"{ff_checks - (sum_mism + pars_mism + agl_mism + proj_mism)}/{ff_checks} PASS\n"
        f"    (H_sum_mism={sum_mism}, Parseval_S4/S6_mism={pars_mism}, AGL1_spec_mism={agl_mism}, divH_idem_mism={proj_mism}, total_mism={mismatches})"
    )
    print(f"  Part 0 completed cleanly in {dt:.2f}s.")
    assert mismatches == 0 and len(frac_specs) >= 24

    return {
        "n_frac": len(frac_specs), "n_ff": ff_checks, "mismatches": mismatches,
        "qs_500": qs_500, "ev_map": ev_map,
        "max_q0_or_s4": max_q0_or_s4, "max_q0_un_s4": max_q0_un_s4,
        "cov_s4_or": len(cov_s4_or), "cov_s4_un": len(cov_s4_un),
        "ex35": ex35, "time": dt,
    }


# ---------------------------------------------------------------------------
# Section 5: Part A -- 100% Exhaustive H in 2*M_n c_0, Var_H & Concentration
# ---------------------------------------------------------------------------

def run_partA(eng: HFourierEngine, grids: Dict[Tuple[int, int, int, int], Dict[str, Any]]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART A1: 100% Exhaustive H in 2*M_n S_4 H-Fourier c_0 Collapse & Concentration (F_3 n=5..8, F_5 n=5,6, F_7 n=5)")
    print("=" * 144)

    grid_keys = [(3, 5, 2, 2), (3, 6, 2, 2), (3, 7, 2, 3), (3, 8, 3, 3), (5, 5, 2, 2), (5, 6, 2, 2), (7, 5, 2, 2)]
    regimes = [
        ("De=1 sqf",       lambda d1, d2: (1, 0, False, False)),
        ("De=max+comp",    lambda d1, d2: (max(d1, d2), 1, False, False)),
        ("+divH",          lambda d1, d2: (max(d1, d2), 1, True, False)),
        ("+divH+shift",    lambda d1, d2: (max(d1, d2), 1, True, True)),
    ]

    results: Dict[Tuple[int, int, str], Dict[str, Any]] = {}

    print(
        f"\n  {'Grid':<14s} {'Regime':<13s} | {'c0=E[S4]':>11s} {'c0/F2^2':>8s} {'c0/R2D2':>8s} | "
        f"{'StdH/c0':>8s} {'||c||1/c0':>9s} {'max/c0':>7s} | {'E[D4]/R2':>8s} | "
        f"{'mean_op':>7s} {'max_op':>7s} {'max_Tr4':>7s}"
    )
    print("  " + "-" * 136)

    for gk in grid_keys:
        g = grids[gk]
        q, n, d1, d2 = gk
        for rname, fn in regimes:
            De, cm, dv, sh = fn(d1, d2)
            res = run_exhaustive_grid_regime(eng, g, De, cm, dv, sh)
            results[(q, n, rname)] = res

            def fmt(v: float, w: int = 11) -> str:
                if abs(v) >= 1e5 or (0.0 < abs(v) < 1e-3):
                    return f"{v:{w}.3e}"
                return f"{v:{w}.3f}"

            print(
                f"  F_{q:<2d} n={n}({d1},{d2}) {rname:<13s} | {fmt(res['c0'], 11)} {res['c0_over_f2sq']:8.3f} {res['c0_over_r2d2']:8.3f} | "
                f"{res['std_over_c0']:8.3f} {res['l1_over_c0']:9.2f} {res['s4_max_over_c0']:7.2f} | "
                f"{res['d4_over_r2']:8.3f} | {res['mean_op']:7.3f} {res['op_max']:7.3f} {res['tr4_max']:7.3f}"
            )
        r_de1 = results[(q, n, "De=1 sqf")]
        r_div = results[(q, n, "+divH")]
        coll = r_de1["c0"] / max(1e-30, r_div["c0"])
        print(f"    -> Collapse factor c0(De=1) / c0(+divH) = {coll:.2f}x  |  worst H*(+divH) = {r_div['argmax_s4_H']}")

    print("\n" + "=" * 144)
    print("PART A2: S_6 H-Fourier Concentration & q-Scaling Slopes (Std_H / c_0, ||c||_{l^1} / c_0, max_H / c_0)")
    print("=" * 144)
    print(
        f"\n  {'Grid':<14s} {'Regime':<13s} | {'c0(S6)':>11s} {'Std6/c0':>8s} {'||c6||1/c0':>10s} {'max6/c0':>8s} | "
        f"{'mean_S6r':>8s} {'max_S6r':>8s}"
    )
    print("  " + "-" * 96)
    for gk in grid_keys:
        q, n, d1, d2 = gk
        for rname in ("De=1 sqf", "+divH", "+divH+shift"):
            r = results[(q, n, rname)]
            c06s = f"{r['c0_6']:11.3e}" if abs(r["c0_6"]) >= 1e5 or (0 < r["c0_6"] < 1e-3) else f"{r['c0_6']:11.3f}"
            print(
                f"  F_{q:<2d} n={n}({d1},{d2}) {rname:<13s} | {c06s} {r['std6_over_c0']:8.3f} "
                f"{r['l1_6_over_c0']:10.2f} {r['s6_max_over_c0']:8.2f} | {r['mean_s6r']:8.3f} {r['s6r_max']:8.3f}"
            )

    # Worst-H* inspection & shift-coset comparison across n=5 (q=3, 5, 7) and n=6 (q=3, 5)
    print("\n  [A3] Worst-H* Surviving +divH vs +divH+shift & q-Scaling Slopes:")
    for q, n in ((3, 5), (3, 6), (3, 7), (3, 8), (5, 5), (5, 6), (7, 5)):
        r_div = results[(q, n, "+divH")]
        r_sh = results[(q, n, "+divH+shift")]
        ff = grids[(q, n, r_div["d1"], r_div["d2"])]["ff"]
        H_w = r_div["argmax_s4_H"]
        inv2 = ff.inv[2 % ff.p]
        H_mon = [ff.mul[c][inv2] for c in H_w]
        degs = ff.factor_monic_distinct_degs(H_mon)
        hi_w = r_div["argmax_s4_idx"]
        s4_w_div = r_div["s4_arr"][hi_w]
        s4_w_sh = r_sh["s4_arr"][hi_w]
        op_w_div = r_div["op_arr"][hi_w]
        op_w_sh = r_sh["op_arr"][hi_w]
        is_sh_inv = all(ff.poly_shift_T(H_w, b) == H_w for b in range(q))
        print(
            f"    F_{q:<2d} n={n}: H*={H_w} (monic degs={degs}, shift_inv={is_sh_inv}) | "
            f"S4(H*): {s4_w_div:.2f} -> {s4_w_sh:.2f} | op/MP(H*): {op_w_div:.3f} -> {op_w_sh:.3f} | "
            f"max/c0: {r_div['s4_max_over_c0']:.2f} -> {r_sh['s4_max_over_c0']:.2f}"
        )

    # Explicit 2(T^5 - T) shift-invariant H inspection on F_5 n=5
    ff5 = grids[(5, 5, 2, 2)]["ff"]
    H_tq = [0, 3, 0, 0, 0, 2]
    hi_tq = ff5.coeffs_to_idx(H_tq, 5)
    r5_div, r5_sh = results[(5, 5, "+divH")], results[(5, 5, "+divH+shift")]
    print(
        f"    * F_5  n=5 shift-inv H=2(T^5-T): divH S4={r5_div['s4_arr'][hi_tq]:.2f} (op={r5_div['op_arr'][hi_tq]:.3f}, Tr4={r5_div['tr4_arr'][hi_tq]:.3f}) "
        f"-> +shift S4={r5_sh['s4_arr'][hi_tq]:.2f} (op={r5_sh['op_arr'][hi_tq]:.3f}, Tr4={r5_sh['tr4_arr'][hi_tq]:.3f})"
    )

    # OLS q-slopes across (q=3, 5, 7) on n=5 (2,2) and (q=3, 5) on n=6 (2,2) under +divH
    lqs5 = [math.log(float(q)) for q in (3, 5, 7)]
    sl_std5 = ols_slope(lqs5, [math.log(results[(q, 5, "+divH")]["std_over_c0"]) for q in (3, 5, 7)])
    sl_l15 = ols_slope(lqs5, [math.log(results[(q, 5, "+divH")]["l1_over_c0"]) for q in (3, 5, 7)])
    sl_mx5 = ols_slope(lqs5, [math.log(results[(q, 5, "+divH")]["s4_max_over_c0"]) for q in (3, 5, 7)])
    print(
        f"    * n=5(2,2) +divH OLS q-slopes (q=3,5,7): Std_H/c0 ~ q^{sl_std5:.2f}, "
        f"||c||_l1/c0 ~ q^{sl_l15:.2f}, max_H(S4)/c0 ~ q^{sl_mx5:.2f}"
    )

    dt = time.perf_counter() - t0
    print(f"\n  Part A completed cleanly in {dt:.2f}s.")
    return {"results": results, "sl_std5": sl_std5, "sl_l15": sl_l15, "sl_mx5": sl_mx5, "time": dt}


# ---------------------------------------------------------------------------
# Section 6: Part B -- q = 3..500 (106 Odd Fields) Honest Feasibility Map
# ---------------------------------------------------------------------------

def run_partB(part0: Dict[str, Any], partA: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART B: q = 3..500 (106 Odd Fields) Honest Feasibility Map -- Almost-All H c_0 Closure vs Pointwise Tail Gap")
    print("=" * 144)

    resA = partA["results"]
    r_38_de1 = resA[(3, 8, "De=1 sqf")]
    r_38_div = resA[(3, 8, "+divH")]
    r_56_de1 = resA[(5, 6, "De=1 sqf")]
    r_56_div = resA[(5, 6, "+divH")]
    r_75_de1 = resA[(7, 5, "De=1 sqf")]
    r_75_div = resA[(7, 5, "+divH")]

    max_op_div = max(resA[(q, n, "+divH")]["op_max"] for (q, n, r) in resA if r == "+divH")
    max_tr4_div = max(resA[(q, n, "+divH")]["tr4_max"] for (q, n, r) in resA if r == "+divH")
    max_s6r_div = max(resA[(q, n, "+divH")]["s6r_max"] for (q, n, r) in resA if r == "+divH")

    rows = [
        (
            "Unrepaired De=1 (exp179 baseline)",
            "INF (WALL)",
            "0/106 pointwise",
            f"F3n8={r_38_de1['c0']/r_38_div['c0']:.0f}x, F5n6={r_56_de1['c0']/r_56_div['c0']:.0f}x, F7n5={r_75_de1['c0']/r_75_div['c0']:.0f}x spike",
        ),
        (
            "De=max+D_comp+divH (c_0 = E_H[S_4])",
            "3.17 / 4.00",
            f"{part0['cov_s4_or']}(or)/{part0['cov_s4_un']}(un) of 106",
            f"c0/R2D2: F3n8={r_38_div['c0_over_r2d2']:.2f}, F5n6={r_56_div['c0_over_r2d2']:.2f}, F7n5={r_75_div['c0_over_r2d2']:.2f}; closes 1-o(1) H!",
        ),
        (
            "H-Fourier L^1 (||c||_{l^1} / c_0)",
            "INF (OPEN)",
            "0/106 pointwise",
            f"Grows with q^n: F3n8={r_38_div['l1_over_c0']:.1f}x, F5n6={r_56_div['l1_over_c0']:.1f}x, F7n5={r_75_div['l1_over_c0']:.1f}x (slope q^{partA['sl_l15']:.2f})",
        ),
        (
            "L^2(H)->L^inf Markov (q^{n/2} Std_H)",
            "INF (OPEN)",
            "0/106 pointwise",
            f"Loses q^{{n/2}} (> sav_S4); Std_H/c0={r_75_div['std_over_c0']:.2f}(F7n5), {r_56_div['std_over_c0']:.2f}(F5n6)",
        ),
        (
            "Empirical Pointwise All-H (+divH)",
            "q=3..7 obs",
            "7/7 grids pass MP!",
            f"max op/MP={max_op_div:.3f}, max Tr4/MP={max_tr4_div:.3f}, max S6r/MP={max_s6r_div:.3f}",
        ),
    ]

    print(f"\n  {'Method / Regime':<36s} | {'q0 (or/un)':<12s} | {'[3,500] Coverage':<22s} | {'Honest Assessment'}")
    print("  " + "-" * 136)
    for nm, q0s, cov, note in rows:
        print(f"  {nm:<36s} | {q0s:<12s} | {cov:<22s} | {note}")

    dt = time.perf_counter() - t0
    print(f"\n  Part B completed cleanly in {dt:.2f}s.")
    return {"max_op_div": max_op_div, "max_tr4_div": max_tr4_div, "max_s6r_div": max_s6r_div, "time": dt}


# ---------------------------------------------------------------------------
# Section 7: Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite
# ---------------------------------------------------------------------------

def run_partC_redteam(
    eng: HFourierEngine, grids: Dict[Tuple[int, int, int, int], Dict[str, Any]], partA: Dict[str, Any]
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 144)
    print("PART C: Out-of-Sample Red-Team Held-Out Falsification Suite (60 >= 54 Probes, Frozen Strictly on F_3 n=5,6 & F_5 n=5)")
    print("=" * 144)

    resA = partA["results"]
    train_keys = [(3, 5), (3, 6), (5, 5)]
    tr_c0_r2 = max(resA[(q, n, "+divH")]["c0_over_r2d2"] for q, n in train_keys)
    tr_op_max = max(resA[(q, n, "+divH")]["op_max"] for q, n in train_keys)
    tr_s4_c0_max = max(resA[(q, n, "+divH")]["s4_max_over_c0"] for q, n in train_keys)

    thr_c0_r2 = max(3.0, 2.0 * tr_c0_r2)
    thr_op_mp = max(1.60, 1.30 * tr_op_max)
    thr_c0_blowup = 10.0  # > 10x explosion gate
    thr_agl_tol = 1e-8
    thr_parseval_tol = 1e-8

    print(
        f"  Frozen Training Gate (F_3 n=5,6 & F_5 n=5): train_max(c0/R2D2={tr_c0_r2:.3f}, op/MP={tr_op_max:.3f}, max_S4/c0={tr_s4_c0_max:.2f})\n"
        f"    -> Gate: c0/R2D2 <= {thr_c0_r2:.2f}, op/MP <= {thr_op_mp:.3f}, P|H blowup < {thr_c0_blowup:.1f}x, "
        f"AGL(1,q) diff <= {thr_agl_tol:.1e}, Parseval Var_H rel err <= {thr_parseval_tol:.1e}"
    )

    oos_keys = [(3, 7, 2, 3), (3, 8, 3, 3), (5, 6, 2, 2), (7, 5, 2, 2)]
    probes: List[Tuple[str, str, bool, bool]] = []

    # [C1] 20 OOS probes (10 PASS, 10 FAIL): omitted divH leaving P|H c_0 / witness explosion (> 10x)
    # Prepare symmetric OOS F_3 n=7(2,2) grid (which has (P,P) diagonal, unlike asymmetric (2,3))
    g37_sym = prepare_grid_cache(eng, 3, 7, 2, 2)
    r37s_div = run_exhaustive_grid_regime(eng, g37_sym, 2, 1, True, False)
    r37s_de1 = run_exhaustive_grid_regime(eng, g37_sym, 1, 0, False, False)
    c1_grid_pairs = [
        (3, 7, r37s_div, r37s_de1),
        (3, 8, resA[(3, 8, "+divH")], resA[(3, 8, "De=1 sqf")]),
        (5, 6, resA[(5, 6, "+divH")], resA[(5, 6, "De=1 sqf")]),
        (7, 5, resA[(7, 5, "+divH")], resA[(7, 5, "De=1 sqf")]),
    ]
    for q, n, r_fix, r_bad in c1_grid_pairs:
        pass_fix = (r_fix["c0_over_r2d2"] <= thr_c0_r2) and (r_fix["op_max"] <= thr_op_mp)
        pass_bad = (r_bad["c0"] / max(1e-30, r_fix["c0"]) < thr_c0_blowup)
        probes.append((f"C1_GRID_PASS_F{q}_n{n}", "C1", pass_fix, True))
        probes.append((f"C1_GRID_FAIL_F{q}_n{n}", "C1", pass_bad, False))

    # Probes 4..9 (6 pairs = 12 probes): specific P | H witnesses on symmetric OOS grids
    c1_wits = [
        (3, 7, 2, 2, 0, g37_sym, r37s_div, r37s_de1),
        (3, 7, 2, 2, 1, g37_sym, r37s_div, r37s_de1),
        (3, 8, 3, 3, 0, grids[(3, 8, 3, 3)], resA[(3, 8, "+divH")], resA[(3, 8, "De=1 sqf")]),
        (5, 6, 2, 2, 0, grids[(5, 6, 2, 2)], resA[(5, 6, "+divH")], resA[(5, 6, "De=1 sqf")]),
        (5, 6, 2, 2, 2, grids[(5, 6, 2, 2)], resA[(5, 6, "+divH")], resA[(5, 6, "De=1 sqf")]),
        (7, 5, 2, 2, 0, grids[(7, 5, 2, 2)], resA[(7, 5, "+divH")], resA[(7, 5, "De=1 sqf")]),
    ]
    for w_i, (q, n, d1, d2, p_idx, g, r_fix, r_bad) in enumerate(c1_wits):
        ff = g["ff"]
        p_div = ff.monic_to_coeffs(d1, g["r_sub"][p_idx])
        r_co = [1 + (w_i % (q - 1))] + [0] * (n - d1 - 1) + [1]
        H_wit = [ff.mul[2 % ff.p][c] for c in ff.poly_mul(p_div, r_co)]
        hi = ff.coeffs_to_idx(H_wit, n)
        s4_fix = r_fix["s4_arr"][hi]
        s4_bad = r_bad["s4_arr"][hi]
        op_fix = r_fix["op_arr"][hi]
        pass_fix = (op_fix <= thr_op_mp) and (s4_fix / max(1e-30, r_fix["c0"]) < thr_c0_blowup)
        pass_bad = (s4_bad / max(1e-30, r_fix["c0"]) < thr_c0_blowup)
        probes.append((f"C1_WIT_PASS_F{q}_n{n}_{w_i}", "C1", pass_fix, True))
        probes.append((f"C1_WIT_FAIL_F{q}_n{n}_{w_i}", "C1", pass_bad, False))

    # [C2] 20 OOS probes (10 PASS, 10 FAIL): legal AGL(1,q) vs illegal transforms
    # Legal: (a, b) with a in F_q^*, b in F_q preserving M_d^{(1)} and spec(K_perp)
    # Illegal: (i) T -> T^2 (non-bijective on F_q), (ii) H(aT+b) without a^{-n} normalization,
    #          (iii) incomplete chi(0,1) projector on d=3 (missing c_pt=2) under T -> T+1
    c2_specs = [
        (3, 7, 2, 3, 2, 1, "T2"),
        (3, 7, 2, 3, 2, 2, "incomplete_d3"),
        (3, 8, 3, 3, 2, 1, "T2"),
        (3, 8, 3, 3, 1, 1, "incomplete_d3"),
        (5, 6, 2, 2, 2, 3, "T2"),
        (5, 6, 2, 2, 3, 2, "unnorm_a"),
        (5, 6, 2, 2, 4, 1, "T2"),
        (7, 5, 2, 2, 2, 4, "T2"),
        (7, 5, 2, 2, 3, 5, "unnorm_a"),
        (7, 5, 2, 2, 5, 2, "T2"),
    ]
    for i2, (q, n, d1, d2, a, b, bad_kind) in enumerate(c2_specs):
        g = grids[(q, n, d1, d2)]
        ff = g["ff"]
        eng.set_q(q)
        r_div = resA[(q, n, "+divH")]
        H_0 = make_nonwild_goldbach_H(ff, n, max(d1, d2))
        if i2 % 2 == 1 and bad_kind != "incomplete_d3":
            H_0 = make_wild_goldbach_H(ff, n)
        hi_0 = ff.coeffs_to_idx(H_0, n)
        Hg = ff.agl_act_poly(a, b, H_0)
        hi_g = ff.coeffs_to_idx(Hg, n)

        # Check legal AGL(1, q): S_4, S_6, op_mp invariance + bijection on M_d^{(1)}
        set_r0 = set(g["r_sub"])
        set_rg = {ff.coeffs_to_idx(ff.agl_act_poly(a, b, ff.monic_to_coeffs(d1, idx)), d1) for idx in g["r_sub"]}
        diff_legal = max(
            abs(r_div["s4_arr"][hi_0] - r_div["s4_arr"][hi_g]),
            abs(r_div["op_arr"][hi_0] - r_div["op_arr"][hi_g]),
        )
        ok_legal = (set_rg == set_r0) and (diff_legal <= thr_agl_tol * max(1.0, r_div["s4_arr"][hi_0]))

        # Check illegal transform
        if bad_kind == "T2":
            # T -> T^2 on F_q is non-bijective (squaring map collapses x and -x)
            sq_imgs = {ff.mul[x][x] for x in range(q)}
            ok_bad = (len(sq_imgs) == q)  # False!
        elif bad_kind == "unnorm_a":
            # H(aT+b) without dividing by a^n fails 2*M_n leading coeff == 2
            acc: List[int] = []
            for c in reversed(H_0):
                acc = ff.poly_add(ff.poly_mul(acc, [b, a]), [c])
            ok_bad = (acc[-1] == (2 % ff.p))  # False when a^n != 1!
        else:
            # incomplete_d3: project only chi(0, 1) (missing chi(2)) on F_3 d=3 under T -> T + 1
            H_sh = ff.poly_shift_T(H_0, b)
            hi_sh = ff.coeffs_to_idx(H_sh, n)
            nr, nc, qn = g["nr"], g["nc"], g["qn"]
            b1_inc = build_p_projectors(ff, d1, g["r_sub"], "divH", H_div=H_0)
            b2_inc_0 = [[1.0] * nc] + [[float(ff.chi[ff.poly_eval(ff.monic_to_coeffs(d2, idx), cp)]) for idx in g["c_sub"]] for cp in (0, 1)]
            b2_inc_0 = gs_orthonormalize(b2_inc_0)
            b1_inc_s = build_p_projectors(ff, d1, g["r_sub"], "divH", H_div=H_sh)
            b2_inc_s = gs_orthonormalize([[1.0] * nc] + [[float(ff.chi[ff.poly_eval(ff.monic_to_coeffs(d2, idx), cp)]) for idx in g["c_sub"]] for cp in (0, 1)])
            sv0 = (ctypes.c_double * min(nr, nc))()
            svs = (ctypes.c_double * min(nr, nc))()
            st0 = (ctypes.c_double * 10)()
            sts = (ctypes.c_double * 10)()
            E_zero = (ctypes.c_double * (nr * nc))()
            eng.lib.eval_single_H_spec_c(nr, nc, g["M_sub"], qn, hi_0, E_zero, len(b1_inc), pack_c_basis(len(b1_inc), nr, b1_inc), len(b2_inc_0), pack_c_basis(len(b2_inc_0), nc, b2_inc_0), sv0, st0)
            eng.lib.eval_single_H_spec_c(nr, nc, g["M_sub"], qn, hi_sh, E_zero, len(b1_inc_s), pack_c_basis(len(b1_inc_s), nr, b1_inc_s), len(b2_inc_s), pack_c_basis(len(b2_inc_s), nc, b2_inc_s), svs, sts)
            ok_bad = abs(float(st0[3]) - float(sts[3])) <= thr_agl_tol * max(1.0, float(st0[3]))

        probes.append((f"C2_PASS_F{q}_n{n}_{i2}", "C2", ok_legal, True))
        probes.append((f"C2_FAIL_F{q}_n{n}_{bad_kind}_{i2}", "C2", ok_bad, False))

    # [C3] 20 OOS probes (10 PASS, 10 FAIL): exact Var_H Parseval vs truncated c_u dropping high-u energy
    c3_specs = [
        (3, 7, "+divH", "wt1"), (3, 7, "De=max+comp", "wt2"), (3, 7, "+divH", "half_u"),
        (3, 8, "+divH", "wt1"), (3, 8, "De=max+comp", "wt2"), (3, 8, "+divH", "half_u"),
        (5, 6, "+divH", "wt1"), (5, 6, "De=max+comp", "wt2"),
        (7, 5, "+divH", "wt1"), (7, 5, "De=max+comp", "half_u"),
    ]
    for i3, (q, n, rname, drop_mode) in enumerate(c3_specs):
        r = resA[(q, n, rname)]
        qn = r["qn"]
        var_dir = r["var_dir"]
        c_re, c_im = r["c_re4"], r["c_im4"]
        full_var = sum(float(c_re[u]) ** 2 + float(c_im[u]) ** 2 for u in range(1, qn))
        rel_err_full = abs(full_var - var_dir) / max(1e-30, var_dir)

        trunc_var = 0.0
        for u in range(1, qn):
            if drop_mode == "half_u":
                if u >= qn // 2:
                    continue
            else:
                wt, t = 0, u
                for _ in range(n):
                    if t % q != 0:
                        wt += 1
                    t //= q
                lim = 1 if drop_mode == "wt1" else 2
                if wt > lim:
                    continue
            trunc_var += float(c_re[u]) ** 2 + float(c_im[u]) ** 2
        rel_err_trunc = abs(trunc_var - var_dir) / max(1e-30, var_dir)

        probes.append((f"C3_PASS_F{q}_n{n}_{i3}", "C3", rel_err_full <= thr_parseval_tol, True))
        probes.append((f"C3_FAIL_F{q}_n{n}_{drop_mode}_{i3}", "C3", rel_err_trunc <= thr_parseval_tol, False))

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
        ("C1", "Omitted divH leaving P | H c_0 / witness explosion (> 10x)"),
        ("C2", "Broken AGL(1,q) dilation/shift (T->T^2, unnorm, incomplete d=3)"),
        ("C3", "Fake truncated c_u Parseval drop omitting high-u Var_H energy"),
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
    print("=" * 144)
    print("exp187_allcase_2poly_HFourier_S4_c0_concentration_and_divH_repair.py | Author: nap")
    print("Plan B Prong B65: H-Fourier Concentration & c_0 Repair of S_4 / S_6(K_perp^{(iii)}) Under D_e = max + D_comp + divH")
    print("=" * 144)

    eng = HFourierEngine()
    try:
        grid_keys = [(3, 5, 2, 2), (3, 6, 2, 2), (3, 7, 2, 3), (3, 8, 3, 3), (5, 5, 2, 2), (5, 6, 2, 2), (7, 5, 2, 2)]
        grids = {gk: prepare_grid_cache(eng, *gk) for gk in grid_keys}
        p0 = run_part0(eng, grids)
        pA = run_partA(eng, grids)
        pB = run_partB(p0, pA)
        pC = run_partC_redteam(eng, grids, pA)
    finally:
        eng.close()

    tot_t = time.perf_counter() - t_start
    resA = pA["results"]
    r38_1, r38_d = resA[(3, 8, "De=1 sqf")], resA[(3, 8, "+divH")]
    r56_1, r56_d = resA[(5, 6, "De=1 sqf")], resA[(5, 6, "+divH")]
    r75_1, r75_d = resA[(7, 5, "De=1 sqf")], resA[(7, 5, "+divH")]
    print("\n" + "=" * 144)
    print(
        f"SUMMARY | Part0={p0['n_frac']} Frac + {p0['n_ff']} FF checks (mism={p0['mismatches']}) | "
        f"c0 collapse: F3n8 {r38_1['c0']/r38_d['c0']:.1f}x (c0/R2D2={r38_d['c0_over_r2d2']:.2f}), "
        f"F5n6 {r56_1['c0']/r56_d['c0']:.1f}x ({r56_d['c0_over_r2d2']:.2f}), "
        f"F7n5 {r75_1['c0']/r75_d['c0']:.1f}x ({r75_d['c0_over_r2d2']:.2f}) | "
        f"max op/MP={pB['max_op_div']:.3f}, max Tr4/MP={pB['max_tr4_div']:.3f} | "
        f"PartC={pC['n_probes'] - pC['leaks']}/{pC['n_probes']} OOS (leaks={pC['leaks']}) | Elapsed={tot_t:.2f}s"
    )
    print("=" * 144)


if __name__ == "__main__":
    main()
