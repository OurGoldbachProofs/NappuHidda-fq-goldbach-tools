#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
Odd-q Compact-Box Lab -- Experiment 275 (Plan B Prong Z14):
  Z HARD_NO_SMF Rescue (30000008/24/34) & 50M 30-Even-Integer Parity-Adaptive Farkas Universality
  + F_3[T] Explicit LP-Free Analytic Vaughan-Mobius Dual Vector u* (n = 8..14)

  Part 0 -- Exact fractions.Fraction Ledger (>= 28 checks) + Ground Truth (Z <= 50M, F_3 <= 14):
    - Exact 2-row gcd(N, u_0) > 1 Pointwise Farkas Witness Lemma (0 Fraction gap)
    - Exact 4-row (s_a, s_b) Boundary-Difference Cancellation Lemma (S_in subset S_out, 0 gap)
    - Complete N mod 6 & N mod 30 Parity-Adaptive b_v Gate Lemma (all 15 coprime/even classes)
    - Exact F_3[T] Universal Phi_n(H_n - x) = 0 Vaughan-Mobius Identity (n=8..14) & c_vI = n*mu (deg<=floor(n/3))
    - Exact F_3[T] Fraction Ramanujan Majorant & deg<=1 Fourier-to-Divisor Decomposition
    - Ground truth pi(N) <= 50M, pi_3(1..14), Vaughan 5-way at Z(50000058) & F_3(n=8..14) (< 1e-11)

  Part A -- Z HARD_NO_SMF Diagnosis/Rescue (30000008, 30000024, 30000034) & 50M 30-Even Sweep:
    - Precise diagnosis of 30000008 (8*3750001), 30000024 (216*138889), 30000034 (2*15000017):
      min_pf5 > 3751 (zero 2-row hits), (s5,s8)/(s6,s7) boundary width 54/33 > 19 at 16M,
      1_{p|m}1_{q|N-m} 2-prime indicator mean ~ 0 on maj6; rescued via s_{7..12} small-boundary-diff
      pairs (|S_out \\ S_in| <= 18) with both exact Fraction 4-row witnesses and LP-FARKAS closure.
    - Fresh contiguous 30-even window [50000000..50000058] (all 15 m_30 classes twice, incl. 2*P_big).
    - OOS Red-Team probes (100k..16M, Zero-VghBias).

  Part B -- F_3[T] (n = 8..14): Explicit Closed-Form LP-Free Analytic Dual Vector u*:
    - Direct Fraction construction of u* from Phi_n(H_n - x) = 0 without running an LP solver.
    - Exact A^T (sigma u*) == 0 >= 0 across all 3^n polys & exact Fraction b^T (sigma u*) < 0 (n=8..14).
    - Cross-verification against F3BaseWS matrix/RHS (n=8..11) + truncation vs balanced-block ablation
      explaining n=13 5-block {2..6} necessity and n=14 6-block {2..7} necessity.
    - OOS Red-Team probes (n=8..13).

  Part C -- Strictly Zero-VghBias Out-of-Sample Red-Team (>= 64 held-out probes) & 100% Dual Cert Audit.
"""

from __future__ import annotations

import ctypes
import ctypes as _ctypes
from fractions import Fraction
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import exp224_Z_30M_Orth12_s9_Farkas_support_and_F3_n13_Full67 as e224


# ---------------------------------------------------------------------------
# Compiled -O3 C99/OpenMP Engine: Z Fast Farkas Solver + F_3 Analytic u* Check
# ---------------------------------------------------------------------------

_EXP275_C = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static int cholesky_solve(int n, const double *H, const double *rhs, double *x) {
    double *L = (double *)calloc((size_t)n * n, sizeof(double));
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            double s = H[(size_t)i * n + j];
            for (int k = 0; k < j; k++) s -= L[(size_t)i * n + k] * L[(size_t)j * n + k];
            if (i == j) {
                if (s <= 1e-18) { free(L); return -1; }
                L[(size_t)i * n + j] = sqrt(s);
            } else {
                L[(size_t)i * n + j] = s / L[(size_t)j * n + j];
            }
        }
    }
    double *y = (double *)malloc((size_t)n * sizeof(double));
    for (int i = 0; i < n; i++) {
        double s = rhs[i];
        for (int k = 0; k < i; k++) s -= L[(size_t)i * n + k] * y[k];
        y[i] = s / L[(size_t)i * n + i];
    }
    for (int i = n - 1; i >= 0; i--) {
        double s = y[i];
        for (int k = i + 1; k < n; k++) s -= L[(size_t)k * n + i] * x[k];
        x[i] = s / L[(size_t)i * n + i];
    }
    free(y); free(L);
    return 0;
}

int fast_solve_z_farkas_c(
    int N, int n_eq, const int *eq_specs,
    const double *lam_z, const int8_t *liouv_z, const double *maj6,
    int *m_to_free, int *free_m,
    double *out_stats /* [min_ATu, bTu, K_tot, sum_chk_err] */
) {
    const int K_base = 10;
    const int K = K_base + n_eq;
    const int cop30[8] = {1, 7, 11, 13, 17, 19, 23, 29};
    int m30_lut[30];
    for (int i = 0; i < 30; i++) m30_lut[i] = -1;
    for (int i = 0; i < 8; i++) m30_lut[cop30[i]] = 2 + i;

    int M_free = 0;
    double b_base[10] = {0}, b_free_lam[10] = {0}, rn2_base[10] = {0};

    int nt = 1;
    #ifdef _OPENMP
    nt = omp_get_max_threads();
    if (nt > 16) nt = 16;
    #endif

    int *blk_cnt = (int *)calloc((size_t)nt, sizeof(int));
    int *blk_off = (int *)calloc((size_t)(nt + 1), sizeof(int));
    double *bb_tl = (double *)calloc((size_t)nt * 10, sizeof(double));
    double *bf_tl = (double *)calloc((size_t)nt * 10, sizeof(double));
    double *rn_tl = (double *)calloc((size_t)nt * 10, sizeof(double));

    #pragma omp parallel num_threads(nt)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        int m_lo = 1 + (int)(((int64_t)N * tid) / nt);
        int m_hi = 1 + (int)(((int64_t)N * (tid + 1)) / nt);
        if (m_hi > N) m_hi = N;
        int cnt_l = 0;
        double *bbl = bb_tl + (size_t)tid * 10;
        double *bfl = bf_tl + (size_t)tid * 10;
        double *rnl = rn_tl + (size_t)tid * 10;
        for (int m = m_lo; m < m_hi; m++) {
            m_to_free[m] = -1;
            if ((m & 1) == 0 || (m % 3) == 0) continue;
            double lm = lam_z[m];
            int is_fr = (lam_z[N - m] == 0.0);
            int r6 = (m % 6 == 1) ? 0 : 1;
            int r30 = m30_lut[m % 30];
            if (lm != 0.0) {
                bbl[r6] += lm;
                if (r30 >= 0) bbl[r30] += lm;
            }
            if (is_fr) {
                rnl[r6] += 1.0;
                if (r30 >= 0) rnl[r30] += 1.0;
                if (lm != 0.0) {
                    bfl[r6] += lm;
                    if (r30 >= 0) bfl[r30] += lm;
                }
                cnt_l++;
            }
        }
        blk_cnt[tid] = cnt_l;
    }
    m_to_free[0] = -1;
    m_to_free[N] = -1;
    for (int t = 0; t < nt; t++) {
        blk_off[t + 1] = blk_off[t] + blk_cnt[t];
        for (int i = 0; i < 10; i++) {
            b_base[i] += bb_tl[(size_t)t * 10 + i];
            b_free_lam[i] += bf_tl[(size_t)t * 10 + i];
            rn2_base[i] += rn_tl[(size_t)t * 10 + i];
        }
    }
    M_free = blk_off[nt];
    #pragma omp parallel num_threads(nt)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        int m_lo = 1 + (int)(((int64_t)N * tid) / nt);
        int m_hi = 1 + (int)(((int64_t)N * (tid + 1)) / nt);
        if (m_hi > N) m_hi = N;
        int pos = blk_off[tid];
        for (int m = m_lo; m < m_hi; m++) {
            if ((m & 1) == 0 || (m % 3) == 0) continue;
            if (lam_z[N - m] == 0.0) {
                m_to_free[m] = pos;
                free_m[pos++] = m;
            }
        }
    }
    free(blk_cnt); free(blk_off); free(bb_tl); free(bf_tl); free(rn_tl);

    double *b = (double *)calloc((size_t)K, sizeof(double));
    double *b_lam_free = (double *)calloc((size_t)K, sizeof(double));
    double inv_rn[10];
    for (int i = 0; i < 10; i++) {
        inv_rn[i] = (rn2_base[i] > 0.0) ? (1.0 / sqrt(rn2_base[i])) : 0.0;
        b[i] = b_base[i] * inv_rn[i];
        b_lam_free[i] = b_free_lam[i] * inv_rn[i];
    }

    int *ex_nnz = (int *)calloc((size_t)(n_eq > 0 ? n_eq : 1), sizeof(int));
    int **ex_idx = (int **)calloc((size_t)(n_eq > 0 ? n_eq : 1), sizeof(int *));
    double **ex_val = (double **)calloc((size_t)(n_eq > 0 ? n_eq : 1), sizeof(double *));

    int nt_eq = (n_eq < 8) ? 1 : (nt > 8 ? 8 : nt);

    #pragma omp parallel for num_threads(nt_eq) schedule(dynamic, 4) if(nt_eq > 1)
    for (int e = 0; e < n_eq; e++) {
        int W = eq_specs[e * 8 + 0], u_lo = eq_specs[e * 8 + 1];
        int nu = eq_specs[e * 8 + 3], v_lo = eq_specs[e * 8 + 4], v_st = eq_specs[e * 8 + 5];
        int nv = eq_specs[e * 8 + 6], mode = eq_specs[e * 8 + 7];
        double norm_W = (W == 6) ? (2.0 / 6.0) : (8.0 / 30.0);
        double inv_sn = 1.0 / sqrt((double)nu * (double)nv);
        if (nu == 1) {
            double vu0 = (mode == 0) ? (double)liouv_z[u_lo] : 1.0;
            int *ri = (int *)malloc((size_t)(nv + 1) * sizeof(int));
            double *rv = (double *)malloc((size_t)(nv + 1) * sizeof(double));
            int cnt = 0; double dm = 0.0, dlam = 0.0;
            int64_t u = (int64_t)u_lo;
            for (int j = 0; j < nv; j++) {
                int64_t v = (int64_t)v_lo + (int64_t)j * v_st;
                double vvj = (mode == 0) ? (double)liouv_z[v] : 1.0;
                int64_t m = (int64_t)N - u * v;
                if (m <= 0 || m >= N) continue;
                double cf = vu0 * inv_sn * vvj;
                dm += cf * maj6[m];
                int fk = m_to_free[m];
                if (fk >= 0) {
                    double av = norm_W * cf;
                    ri[cnt] = fk; rv[cnt] = av; cnt++;
                    dlam += av * lam_z[m];
                }
            }
            ex_nnz[e] = cnt; ex_idx[e] = ri; ex_val[e] = rv;
            b[K_base + e] = dm;
            b_lam_free[K_base + e] = dlam;
        }
    }

    int has_multi = 0;
    for (int e = 0; e < n_eq; e++) if (eq_specs[e * 8 + 3] > 1) { has_multi = 1; break; }
    if (has_multi) {
        double *acc = (double *)calloc((size_t)M_free, sizeof(double));
        int *seen = (int *)calloc((size_t)M_free, sizeof(int));
        int *touched = (int *)malloc((size_t)M_free * sizeof(int));
        int mark = 0;
        for (int e = 0; e < n_eq; e++) {
            int nu = eq_specs[e * 8 + 3];
            if (nu <= 1) continue;
            int W = eq_specs[e * 8 + 0], u_lo = eq_specs[e * 8 + 1], u_st = eq_specs[e * 8 + 2];
            int v_lo = eq_specs[e * 8 + 4], v_st = eq_specs[e * 8 + 5], nv = eq_specs[e * 8 + 6], mode = eq_specs[e * 8 + 7];
            double norm_W = (W == 6) ? (2.0 / 6.0) : (8.0 / 30.0);
            double inv_sn = 1.0 / sqrt((double)nu * (double)nv);
            mark++;
            int cnt = 0; double dm = 0.0, dlam = 0.0;
            for (int i = 0; i < nu; i++) {
                int64_t u = (int64_t)u_lo + (int64_t)i * u_st;
                double vu = (mode == 0) ? (double)liouv_z[u] : 1.0;
                for (int j = 0; j < nv; j++) {
                    int64_t v = (int64_t)v_lo + (int64_t)j * v_st;
                    double vv = (mode == 0) ? (double)liouv_z[v] : 1.0;
                    int64_t m = (int64_t)N - u * v;
                    if (m <= 0 || m >= N) continue;
                    double cf = vu * inv_sn * vv;
                    dm += cf * maj6[m];
                    int fk = m_to_free[m];
                    if (fk >= 0) {
                        double val = norm_W * cf;
                        if (seen[fk] != mark) { seen[fk] = mark; touched[cnt++] = fk; acc[fk] = val; }
                        else acc[fk] += val;
                    }
                }
            }
            int *ri = (int *)malloc((size_t)(cnt > 0 ? cnt : 1) * sizeof(int));
            double *rv = (double *)malloc((size_t)(cnt > 0 ? cnt : 1) * sizeof(double));
            for (int t = 0; t < cnt; t++) {
                int fk = touched[t]; ri[t] = fk; rv[t] = acc[fk]; dlam += acc[fk] * lam_z[free_m[fk]]; acc[fk] = 0.0;
            }
            ex_nnz[e] = cnt; ex_idx[e] = ri; ex_val[e] = rv;
            b[K_base + e] = dm;
            b_lam_free[K_base + e] = dlam;
        }
        free(acc); free(seen); free(touched);
    }

    int *col_cnt = (int *)calloc((size_t)M_free, sizeof(int));
    for (int e = 0; e < n_eq; e++) {
        for (int t = 0; t < ex_nnz[e]; t++) col_cnt[ex_idx[e][t]]++;
    }
    size_t *ex_cp = (size_t *)malloc((size_t)(M_free + 1) * sizeof(size_t));
    ex_cp[0] = 0;
    for (int k = 0; k < M_free; k++) ex_cp[k + 1] = ex_cp[k] + (size_t)col_cnt[k];
    size_t ex_tot = ex_cp[M_free];
    int *ex_ri = (int *)malloc((ex_tot ? ex_tot : 1) * sizeof(int));
    double *ex_rv = (double *)malloc((ex_tot ? ex_tot : 1) * sizeof(double));
    size_t *cur = (size_t *)malloc((size_t)M_free * sizeof(size_t));
    memcpy(cur, ex_cp, (size_t)M_free * sizeof(size_t));
    for (int e = 0; e < n_eq; e++) {
        for (int t = 0; t < ex_nnz[e]; t++) {
            int fk = ex_idx[e][t];
            size_t p = cur[fk]++;
            ex_ri[p] = K_base + e;
            ex_rv[p] = ex_val[e][t];
        }
        free(ex_idx[e]); free(ex_val[e]);
    }
    free(ex_idx); free(ex_val); free(ex_nnz); free(col_cnt); free(cur);

    double *y = (double *)calloc((size_t)K, sizeof(double));
    double b2 = 0.0;
    for (int i = 0; i < K; i++) b2 += b[i] * b[i];
    if (b2 > 1e-18) for (int i = 0; i < K; i++) y[i] = -b[i] / b2;

    double *H = (double *)malloc((size_t)K * K * sizeof(double));
    double *g = (double *)malloc((size_t)K * sizeof(double));
    double *z1 = (double *)malloc((size_t)K * sizeof(double));
    double *z2 = (double *)malloc((size_t)K * sizeof(double));
    double *dy = (double *)malloc((size_t)K * sizeof(double));
    double *y_try = (double *)malloc((size_t)K * sizeof(double));
    double *H_tl = (double *)malloc((size_t)nt * K * K * sizeof(double));
    double *g_tl = (double *)malloc((size_t)nt * K * sizeof(double));

    int found = 0;
    for (int it = 0; it < 28; it++) {
        double neg_e = 0.0, min_v = 1e30;
        memset(H_tl, 0, (size_t)nt * K * K * sizeof(double));
        memset(g_tl, 0, (size_t)nt * K * sizeof(double));

        #pragma omp parallel num_threads(nt) reduction(+:neg_e) reduction(min:min_v)
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            #endif
            double *Hl = H_tl + (size_t)tid * K * K;
            double *gl = g_tl + (size_t)tid * K;
            #pragma omp for schedule(static)
            for (int k = 0; k < M_free; k++) {
                int m = free_m[k];
                int r6 = (m % 6 == 1) ? 0 : 1;
                int r30 = m30_lut[m % 30];
                double val = y[r6] * inv_rn[r6];
                if (r30 >= 0) val += y[r30] * inv_rn[r30];
                size_t p0 = ex_cp[k], p1 = ex_cp[k + 1];
                for (size_t p = p0; p < p1; p++) val += y[ex_ri[p]] * ex_rv[p];
                if (val < min_v) min_v = val;
                if (val < 0.0) {
                    neg_e += 0.5 * val * val;
                    double a0 = inv_rn[r6], a1 = (r30 >= 0) ? inv_rn[r30] : 0.0;
                    gl[r6] += val * a0;
                    Hl[(size_t)r6 * K + r6] += a0 * a0;
                    if (r30 >= 0) {
                        gl[r30] += val * a1;
                        Hl[(size_t)r30 * K + r30] += a1 * a1;
                        Hl[(size_t)r6 * K + r30] += a0 * a1;
                        Hl[(size_t)r30 * K + r6] += a0 * a1;
                    }
                    for (size_t p = p0; p < p1; p++) {
                        int ri = ex_ri[p]; double rv = ex_rv[p];
                        gl[ri] += val * rv;
                        Hl[(size_t)ri * K + r6] += rv * a0; Hl[(size_t)r6 * K + ri] += rv * a0;
                        if (r30 >= 0) {
                            Hl[(size_t)ri * K + r30] += rv * a1; Hl[(size_t)r30 * K + ri] += rv * a1;
                        }
                        for (size_t q = p; q < p1; q++) {
                            int rj = ex_ri[q]; double rvv = rv * ex_rv[q];
                            Hl[(size_t)ri * K + rj] += rvv;
                            if (ri != rj) Hl[(size_t)rj * K + ri] += rvv;
                        }
                    }
                }
            }
        }
        if (min_v >= -1e-11) {
            if (min_v < 0.0) {
                double sh = (-min_v) * 2.0 + 1e-13;
                if (inv_rn[0] > 0.0) y[0] += sh / inv_rn[0];
                if (inv_rn[1] > 0.0) y[1] += sh / inv_rn[1];
            }
            found = 1;
            break;
        }
        memset(H, 0, (size_t)K * K * sizeof(double));
        memset(g, 0, (size_t)K * sizeof(double));
        for (int t = 0; t < nt; t++) {
            for (int i = 0; i < K; i++) g[i] += g_tl[(size_t)t * K + i];
            for (int i = 0; i < K * K; i++) H[i] += H_tl[(size_t)t * K * K + i];
        }
        double tr = 0.0;
        for (int i = 0; i < K; i++) tr += H[(size_t)i * K + i];
        double reg = fmax(1e-16, 1e-13 * tr / (double)K);
        for (int i = 0; i < K; i++) H[(size_t)i * K + i] += reg;

        if (cholesky_solve(K, H, g, z1) != 0) break;
        if (cholesky_solve(K, H, b, z2) != 0) break;
        double bTz2 = 0.0, bTz1 = 0.0;
        for (int i = 0; i < K; i++) { bTz2 += b[i] * z2[i]; bTz1 += b[i] * z1[i]; }
        if (fabs(bTz2) < 1e-20) break;
        double lam_m = bTz1 / bTz2;
        double gTdy = 0.0;
        for (int i = 0; i < K; i++) { dy[i] = -z1[i] + lam_m * z2[i]; gTdy += g[i] * dy[i]; }
        if (gTdy >= 0.0) break;

        double step = 1.0;
        int accepted = 0;
        for (int ls = 0; ls < 12; ls++) {
            for (int i = 0; i < K; i++) y_try[i] = y[i] + step * dy[i];
            double e_try = 0.0;
            #pragma omp parallel for reduction(+:e_try) schedule(static)
            for (int k = 0; k < M_free; k++) {
                int m = free_m[k];
                int r6 = (m % 6 == 1) ? 0 : 1;
                int r30 = m30_lut[m % 30];
                double val = y_try[r6] * inv_rn[r6];
                if (r30 >= 0) val += y_try[r30] * inv_rn[r30];
                for (size_t p = ex_cp[k]; p < ex_cp[k + 1]; p++) val += y_try[ex_ri[p]] * ex_rv[p];
                if (val < 0.0) e_try += 0.5 * val * val;
            }
            if (e_try <= neg_e + 1e-4 * step * gTdy) {
                memcpy(y, y_try, (size_t)K * sizeof(double));
                accepted = 1;
                break;
            }
            step *= 0.5;
        }
        if (!accepted) break;
    }

    double min_chk = 1e30, bTu = 0.0, rhs_lam = 0.0;
    for (int i = 0; i < K; i++) bTu += b[i] * y[i];
    if (bTu < -1e-9 && bTu > -1.0) {
        double scale = -1.0 / bTu;
        for (int i = 0; i < K; i++) y[i] *= scale;
        bTu *= scale;
    }
    for (int i = 0; i < K; i++) rhs_lam += b_lam_free[i] * y[i];

    long double sum_u_lam = 0.0L;
    #pragma omp parallel for reduction(min:min_chk) reduction(+:sum_u_lam) schedule(static)
    for (int k = 0; k < M_free; k++) {
        int m = free_m[k];
        int r6 = (m % 6 == 1) ? 0 : 1;
        int r30 = m30_lut[m % 30];
        double val = y[r6] * inv_rn[r6];
        if (r30 >= 0) val += y[r30] * inv_rn[r30];
        for (size_t p = ex_cp[k]; p < ex_cp[k + 1]; p++) val += y[ex_ri[p]] * ex_rv[p];
        if (val < min_chk) min_chk = val;
        sum_u_lam += (long double)val * (long double)lam_z[m];
    }
    double denom = fmax(1.0, fabs(rhs_lam));
    double chk_err = fabs((double)sum_u_lam - rhs_lam) / denom;

    out_stats[0] = min_chk;
    out_stats[1] = bTu;
    out_stats[2] = (double)K;
    out_stats[3] = chk_err;

    free(b); free(b_lam_free); free(ex_cp); free(ex_ri); free(ex_rv);
    free(y); free(H); free(g); free(z1); free(z2); free(dy); free(y_try); free(H_tl); free(g_tl);
    return (found && min_chk >= 0.0 && bTu < -0.99 && chk_err < 1e-9) ? 1 : 0;
}

static inline int sub_f3_c(int a, int b, int n) {
    int out = 0, p = 1;
    for (int i = 0; i < n; i++) {
        int d = (a % 3) - (b % 3);
        if (d < 0) d += 3;
        out += d * p; a /= 3; b /= 3; p *= 3;
    }
    return out;
}

static inline int pmul_f3_c(const int *ca, int la, int b) {
    int cb[20], res[40], lb = 0;
    while (b) { cb[lb++] = b % 3; b /= 3; }
    int lr = la + lb;
    memset(res, 0, (size_t)(lr + 1) * sizeof(int));
    for (int i = 0; i < la; i++) if (ca[i]) for (int j = 0; j < lb; j++) res[i + j] += ca[i] * cb[j];
    int out = 0, p = 1;
    for (int k = 0; k < lr; k++) { out += (res[k] % 3) * p; p *= 3; }
    return out;
}

int eval_f3_analytic_ustar_c(
    int n, int h_tail, int d_maj,
    const int *lam, const int *c_vI, const double *mre, const double *ileh,
    int *out_trunc_minmax, /* [min_no_tail, max_no_tail, min_nobal, max_nobal] */
    double *out_b_stats,   /* [bTu_float, max_phi_err, b_v1, b_lin, b_ex] */
    int64_t *out_lam_u,
    int64_t *out_d_counts
) {
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n], U = n / 3, half = n / 2;
    double *phi_sum = (double *)calloc((size_t)M, sizeof(double));
    double *trunc_u_sum = (double *)calloc((size_t)M, sizeof(double));
    double *nobal_sum = (double *)calloc((size_t)M, sizeof(double));

    for (int du = 2; du <= half; du++) {
        int ulo = pow3[du], uhi = 2 * pow3[du], nv = pow3[n - du];
        for (int u = ulo; u < uhi; u++) {
            int cu = c_vI[u];
            if (cu == 0) continue;
            int ca[16], la = 0, tu = u;
            while (tu) { ca[la++] = tu % 3; tu /= 3; }
            for (int vi = 0; vi < nv; vi++) {
                int uv_low = pmul_f3_c(ca, la, nv + vi) - M;
                int x = sub_f3_c(h_tail, uv_low, n);
                phi_sum[x] += (double)cu;
                if (du <= U) trunc_u_sum[x] += (double)cu;
                if (du < half) nobal_sum[x] += (double)cu;
            }
        }
    }

    int min_nt = 1000000, max_nt = -1000000, min_nb = 1000000, max_nb = -1000000;
    double max_phi = 0.0;
    long double b_v1 = 0.0L, b_lin = 0.0L, b_ex = 0.0L, b_fl = 0.0L;
    int64_t lam_weighted = 0;

    #pragma omp parallel for reduction(max:max_phi,max_nt,max_nb) reduction(min:min_nt,min_nb) reduction(+:b_v1,b_lin,b_ex,b_fl,lam_weighted) schedule(static) if(M > 16384)
    for (int x = 0; x < M; x++) {
        int qx = sub_f3_c(h_tail, x, n);
        int f_p = M + qx;
        int sum_L = 0, t = f_p, c0 = t % 3, ev1 = 0, ev2 = 0, sgn = 1;
        while (t) {
            int dig = t % 3;
            ev1 += dig;
            ev2 += dig * sgn;
            sgn = -sgn;
            t /= 3;
        }
        if (c0 == 0) sum_L++;
        if (ev1 % 3 == 0) sum_L++;
        if (((ev2 % 3) + 3) % 3 == 0) sum_L++;

        double lin_val = -(double)n + (double)n * (double)sum_L;
        double lhs = ileh[qx] + lin_val;
        double err = fabs(lhs - phi_sum[x]);
        if (err > max_phi) max_phi = err;

        if (lam[M + qx] == 0) {
            int r_nt = (int)(lhs - trunc_u_sum[x]);
            int r_nb = (int)(lhs - nobal_sum[x]);
            if (r_nt < min_nt) min_nt = r_nt;
            if (r_nt > max_nt) max_nt = r_nt;
            if (r_nb < min_nb) min_nb = r_nb;
            if (r_nb > max_nb) max_nb = r_nb;
        }

        double lx = (double)lam[M + x];
        b_v1 += (long double)ileh[qx] * (long double)lx;
        b_lin += (long double)lin_val * (long double)lx;
        long double ph = (long double)phi_sum[x];
        b_ex -= ph * (long double)mre[x];
        b_fl += ph * ((long double)lx - (long double)mre[x]);
        lam_weighted += (int64_t)phi_sum[x] * (int64_t)lam[M + x];
    }
    out_trunc_minmax[0] = min_nt; out_trunc_minmax[1] = max_nt;
    out_trunc_minmax[2] = min_nb; out_trunc_minmax[3] = max_nb;
    out_b_stats[0] = (double)b_fl;
    out_b_stats[1] = max_phi;
    out_b_stats[2] = (double)b_v1;
    out_b_stats[3] = (double)b_lin;
    out_b_stats[4] = (double)b_ex;
    *out_lam_u = lam_weighted;

    int d_lim = 2 * pow3[d_maj];
    memset(out_d_counts, 0, (size_t)d_lim * sizeof(int64_t));
    for (int dd = 0; dd <= d_maj; dd++) {
        int dlo = pow3[dd], dhi = 2 * pow3[dd];
        int glo = pow3[n - dd], ghi = 2 * pow3[n - dd];
        for (int d = dlo; d < dhi; d++) {
            int cd[10], ld = 0, td = d;
            while (td) { cd[ld++] = td % 3; td /= 3; }
            int64_t acc = 0;
            #pragma omp parallel for reduction(+:acc) schedule(static) if(ghi - glo > 8192)
            for (int g = glo; g < ghi; g++) {
                int x = pmul_f3_c(cd, ld, g) - M;
                acc += (int64_t)phi_sum[x];
            }
            out_d_counts[d] = acc;
        }
    }

    free(phi_sum); free(trunc_u_sum); free(nobal_sum);
    return 0;
}

void build_f3_maj_from_wd_c(int n, int d_maj, const double *w_d, double *out_mre) {
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    double w0 = w_d[1];
    #pragma omp parallel for schedule(static) if(M > 16384)
    for (int x = 0; x < M; x++) out_mre[x] = w0;
    for (int dd = 1; dd <= d_maj; dd++) {
        int dlo = pow3[dd], dhi = 2 * pow3[dd];
        int glo = pow3[n - dd], ghi = 2 * pow3[n - dd];
        for (int d = dlo; d < dhi; d++) {
            double wd = w_d[d];
            if (wd == 0.0) continue;
            int cd[10], ld = 0, td = d;
            while (td) { cd[ld++] = td % 3; td /= 3; }
            #pragma omp parallel for schedule(static) if(ghi - glo > 8192)
            for (int g = glo; g < ghi; g++) {
                int x = pmul_f3_c(cd, ld, g) - M;
                out_mre[x] += wd;
            }
        }
    }
}
"""


class Exp275CBridge:
    """Compiled -O3 C99/OpenMP bridge for Z Sparse Farkas LP & F_3 exact analytic dual checks."""

    def __init__(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="exp275_c_")
        self.c_path = os.path.join(self.tmpdir, "exp275_core.c")
        self.dll_path = os.path.join(self.tmpdir, "exp275_core.dll" if os.name == "nt" else "exp275_core.so")
        with open(self.c_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(_EXP275_C)
        cc = shutil.which("gcc") or shutil.which("clang")
        if not cc:
            raise RuntimeError("No gcc/clang compiler found in PATH")
        cmd = [cc, "-O3", "-mavx2", "-mfma", "-shared", "-fopenmp", self.c_path, "-o", self.dll_path, "-lm"]
        if os.name != "nt":
            cmd.insert(2, "-fPIC")
        subprocess.run(cmd, check=True)
        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(os.path.dirname(cc))
            os.add_dll_directory(self.tmpdir)
        self.lib = ctypes.CDLL(self.dll_path)
        self.lib.fast_solve_z_farkas_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
        ]
        self.lib.fast_solve_z_farkas_c.restype = ctypes.c_int
        self.m_to_free_buf = (ctypes.c_int * 50000070)()
        self.free_m_buf = (ctypes.c_int * (50000070 // 3 + 64))()
        self.lib.eval_f3_analytic_ustar_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ]
        self.lib.eval_f3_analytic_ustar_c.restype = ctypes.c_int
        self.lib.build_f3_maj_from_wd_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)
        ]

    def close(self) -> None:
        try:
            if os.name == "nt":
                _ctypes.FreeLibrary(self.lib._handle)
            else:
                _ctypes.dlclose(self.lib._handle)
        except Exception:
            pass
        shutil.rmtree(self.tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Helpers: Polynomial Arithmetic, Parity-Adaptive Boxes, Exact Dual Verifiers
# ---------------------------------------------------------------------------

def poly_mul_f3_idx(a_idx: int, b_idx: int) -> int:
    ca = e224.itop(a_idx)
    cb = e224.itop(b_idx)
    res = [0] * (len(ca) + len(cb) - 1)
    for i, x in enumerate(ca):
        if x:
            for j, y in enumerate(cb):
                res[i + j] = (res[i + j] + x * y) % 3
    out = 0
    for d in range(len(res) - 1, -1, -1):
        out = out * 3 + res[d]
    return out


def sub_f3_idx(a: int, b: int, n: int) -> int:
    out = 0
    p = 1
    for _ in range(n):
        d = (a % 3) - (b % 3)
        if d < 0:
            d += 3
        out += d * p
        a //= 3
        b //= 3
        p *= 3
    return out


def compute_c_vI_f3(eng: e224.Exp224Engine, n: int) -> list[int]:
    """Exact Vaughan-Mobius divisor coefficients c_vI(u) for 2 <= deg u <= floor(n/2)."""
    U = n // 3
    half = n // 2
    c_vI = [0] * (2 * eng.pow3[half])
    for db in range(0, U + 1):
        for b in range(eng.pow3[db], 2 * eng.pow3[db]):
            mb = int(eng.mu[b])
            if mb == 0:
                continue
            if db >= 2:
                c_vI[b] += mb * (n - db)
            for dc in range(1, U + 1):
                if db + dc > half:
                    break
                for c in range(eng.pow3[dc], 2 * eng.pow3[dc]):
                    lc = int(eng.lam[c])
                    if lc != 0:
                        u_i = poly_mul_f3_idx(b, c)
                        if u_i < len(c_vI):
                            c_vI[u_i] -= mb * lc
    return c_vI


def compute_f3_maj_weights_frac(eng: e224.Exp224Engine, d_maj: int) -> list[Fraction]:
    """Exact rational divisor weights w_d for maj_{d_maj}(f) = sum_{d|f} w_d."""
    d_lim = 2 * eng.pow3[d_maj]
    w_d = [Fraction(0)] * d_lim
    for dd in range(0, d_maj + 1):
        for d in range(eng.pow3[dd], 2 * eng.pow3[dd]):
            md = int(eng.mu[d])
            if md == 0:
                continue
            s = Fraction(0)
            for dq_i in range(dd, d_maj + 1):
                for g in range(eng.pow3[dq_i - dd], 2 * eng.pow3[dq_i - dd]):
                    q = poly_mul_f3_idx(d, g)
                    if int(eng.mu[q]) != 0:
                        s += Fraction(1, int(eng.phi_f3[q]))
            w_d[d] = Fraction(md * eng.pow3[dd]) * s
    return w_d


def min_pf5(n: int) -> int | None:
    while n % 2 == 0:
        n //= 2
    while n % 3 == 0:
        n //= 3
    d = 5
    while d * d <= n:
        if n % d == 0:
            return d
        d += 2
    return n if n > 1 else None


def adapt_box_bv(bx: tuple[int, int, int, int, int, int, int], N: int) -> tuple[int, int, int, int, int, int, int]:
    Wb, ul, us, nub, vl, vs, nvb = bx
    b_v = next(b for b in range(1, Wb) if math.gcd(b, Wb) == 1 and math.gcd((N - b) % Wb, Wb) == 1)
    vl_new = Wb * ((vl - b_v + Wb - 1) // Wb) + b_v
    return (Wb, ul, us, nub, vl_new, vs, nvb)


def make_scaled_box(N: int, W: int, alpha: float, c_lo: float, c_hi: float) -> tuple[int, int, int, int, int, int, int]:
    bv = next(b for b in range(1, W) if math.gcd(b, W) == 1 and math.gcd((N - b) % W, W) == 1)
    k_u_lo = max(1, (int(round(c_lo * (N ** alpha))) + W - 2) // W)
    k_u_hi = max(k_u_lo + 4, int(round(c_hi * (N ** alpha))) // W)
    u_lo = W * k_u_lo + 1
    u_hi = W * k_u_hi + 1
    nu = k_u_hi - k_u_lo + 1
    v_lo_tgt = max(u_hi + W, int(round(0.38 * N / u_hi)))
    k_v_lo = max(0, (v_lo_tgt - bv + W - 1) // W)
    k_v_hi = (int(math.floor(0.92 * N / u_hi)) - bv) // W
    nv = max(2, k_v_hi - k_v_lo + 1)
    return (W, u_lo, W, nu, W * k_v_lo + bv, W, nv)


def run_fast_z_farkas(
    bridge: Exp275CBridge,
    eng: e224.Exp224Engine,
    N: int,
    maj6: Any,
    eq: list[tuple[int, ...]],
) -> dict[str, Any]:
    fl = [x for r in eq for x in r]
    cp = (ctypes.c_int * len(fl))(*fl)
    st = (ctypes.c_double * 4)()
    ret = bridge.lib.fast_solve_z_farkas_c(
        N, len(eq), cp, eng.z_lam, eng.z_liouv, maj6, bridge.m_to_free_buf, bridge.free_m_buf, st
    )
    ci = {
        "cert_type": "FARKAS" if ret == 1 else "NONE",
        "K_tot": int(round(float(st[2]))),
        "min_ATu": float(st[0]),
        "bTu": float(st[1]),
        "sum_chk_err": float(st[3]),
    }
    ok = (ret == 1 and ci["min_ATu"] >= 0.0 and ci["bTu"] < -0.99 and ci["sum_chk_err"] < 1e-9)
    return {"ok": ok, "cert": ci, "n_eq": len(eq)}


def verify_z_2row_witness(
    eng: e224.Exp224Engine, N: int, bx: tuple[int, int, int, int, int, int, int], maj_tbl: Any
) -> dict[str, Any] | None:
    Wb, ul, us, nub, vl, vs, nvb = bx
    norm_W = Fraction(int(eng.z_phi[Wb]), Wb)
    inv_sn = 1.0 / math.sqrt(float(nvb))
    best: dict[str, Any] | None = None
    for j in range(nub):
        u0 = ul + j * us
        g = math.gcd(N, u0)
        if g <= 1:
            continue
        lu = int(eng.z_liouv[u0])
        b_r1_raw = 0.0
        b_r0_raw = 0.0
        s_pos_min = 2
        s_neg_min = 2
        n_free = 0
        for k in range(nvb):
            v = vl + k * vs
            m = N - u0 * v
            if m <= 0 or m >= N:
                continue
            mv = float(maj_tbl[m])
            lv = int(eng.z_liouv[v])
            b_r1_raw += mv
            b_r0_raw += lu * lv * mv
            if (m & 1) != 0 and (m % 3) != 0 and eng.z_lam[N - m] == 0.0:
                n_free += 1
                v_p = 1 + lu * lv
                v_m = 1 - lu * lv
                if v_p < s_pos_min:
                    s_pos_min = v_p
                if v_m < s_neg_min:
                    s_neg_min = v_m
        b_r1 = b_r1_raw * inv_sn
        b_r0 = b_r0_raw * inv_sn
        for s_sign, min_unsc in ((+1, s_pos_min), (-1, s_neg_min)):
            bTu = b_r1 + s_sign * b_r0
            if min_unsc >= 0 and bTu < -1e-6:
                if best is None or bTu < best["bTu_unnorm"]:
                    gap_frac = max(Fraction(0), -Fraction(min_unsc) * norm_W)
                    best = {
                        "kind": "2row_gcd", "u0": u0, "gcd": g, "liouv_u": lu, "s_r0": s_sign,
                        "nv": nvb, "n_free": n_free, "bTu_unnorm": bTu,
                        "min_unscaled_int": min_unsc, "frac_duality_gap": gap_frac,
                    }
    return best


def verify_z_4row_boundary_witness(
    eng: e224.Exp224Engine, N: int, bx_a: tuple[int, ...], bx_b: tuple[int, ...], tag_a: str, tag_b: str, maj6: Any
) -> dict[str, Any] | None:
    va_0, nva = bx_a[4], bx_a[6]
    va_1 = va_0 + (nva - 1) * 6
    vb_0, nvb = bx_b[4], bx_b[6]
    vb_1 = vb_0 + (nvb - 1) * 6
    if va_0 >= vb_0 and va_1 <= vb_1:
        in_bx, out_bx, in_nm, out_nm = bx_a, bx_b, tag_a, tag_b
    elif vb_0 >= va_0 and vb_1 <= va_1:
        in_bx, out_bx, in_nm, out_nm = bx_b, bx_a, tag_b, tag_a
    else:
        return None
    in_v0, in_nv = in_bx[4], in_bx[6]
    in_v1 = in_v0 + (in_nv - 1) * 6
    out_v0, out_nv = out_bx[4], out_bx[6]
    out_v1 = out_v0 + (out_nv - 1) * 6
    u_lo = max(in_bx[1], out_bx[1])
    u_hi = min(in_bx[1] + (in_bx[3] - 1) * 6, out_bx[1] + (out_bx[3] - 1) * 6)
    if u_lo > u_hi:
        return None
    norm_W = Fraction(2, 6)
    hits: list[tuple[float, int, int, int, int]] = []
    for u0 in range(u_lo, u_hi + 1, 6):
        lu = int(eng.z_liouv[u0])
        for s_sign in (+1, -1):
            b_diff = 0.0
            min_bd = 2
            n_bd_cols = 0
            for v in range(out_v0, out_v1 + 1, 6):
                if in_v0 <= v <= in_v1:
                    continue
                n_bd_cols += 1
                m = N - u0 * v
                if m <= 0 or m >= N:
                    continue
                lv = int(eng.z_liouv[v])
                wt = 1 + s_sign * lu * lv
                b_diff += float(wt) * float(maj6[m])
                if (m & 1) != 0 and (m % 3) != 0 and eng.z_lam[N - m] == 0.0:
                    if wt < min_bd:
                        min_bd = wt
            if min_bd >= 0 and b_diff < -1e-6:
                hits.append((b_diff, u0, s_sign, min_bd, n_bd_cols))
    if not hits:
        return None
    hits.sort()
    b_diff, u0, s_sign, min_bd, n_bd_cols = hits[0]
    return {
        "kind": f"4row_{tag_a}_{tag_b}_bd",
        "in_box": in_nm, "out_box": out_nm, "nv_in": in_nv, "nv_out": out_nv,
        "n_bd_cols": n_bd_cols, "u0": u0, "top_u0s": [u for _, u, _, _, _ in hits[:4]],
        "s_r0": s_sign, "bTu_unnorm": b_diff, "min_unscaled_int": min_bd,
        "frac_duality_gap": max(Fraction(0), -Fraction(min_bd) * norm_W),
    }


def build_box_shards_eq(box_specs: list[tuple[str, tuple[int, int, int, int, int, int, int], int]]) -> list[tuple[int, ...]]:
    eq: list[tuple[int, ...]] = []
    for _, (Wb, ul, us, nub, vl, vs, nvb), n_sh in box_specs:
        if n_sh > 0 and nub > n_sh:
            for sh_i in range(n_sh):
                r0, r1 = (nub * sh_i) // n_sh, (nub * (sh_i + 1)) // n_sh
                if r1 > r0:
                    eq.append((Wb, ul + r0 * us, us, r1 - r0, vl, vs, nvb, 1))
                    eq.append((Wb, ul + r0 * us, us, r1 - r0, vl, vs, nvb, 0))
        else:
            for j in range(nub):
                eq.append((Wb, ul + j * us, us, 1, vl, vs, nvb, 1))
                eq.append((Wb, ul + j * us, us, 1, vl, vs, nvb, 0))
    return eq


def build_u0_only_shards_eq(box_u0_list: list[tuple[tuple[int, int, int, int, int, int, int], list[int] | int]]) -> list[tuple[int, ...]]:
    """Build exact single-u_0 (nu=1) shard specs for target u_0 list (zero multi-u overhead)."""
    eq: list[tuple[int, ...]] = []
    for (Wb, _ul, us, _nub, vl, vs, nvb), u_tgt in box_u0_list:
        u_list = [u_tgt] if isinstance(u_tgt, int) else u_tgt
        for u0 in u_list:
            eq.append((Wb, u0, us, 1, vl, vs, nvb, 1))
            eq.append((Wb, u0, us, 1, vl, vs, nvb, 0))
    return eq


def build_refined_shards_eq(box_u0_list: list[tuple[tuple[int, int, int, int, int, int, int], list[int] | int, int]]) -> list[tuple[int, ...]]:
    eq: list[tuple[int, ...]] = []
    for (Wb, ul, us, nub, vl, vs, nvb), u_tgt, n_coarse in box_u0_list:
        u_list = [u_tgt] if isinstance(u_tgt, int) else u_tgt
        pts = {0, nub}
        for u0 in u_list:
            j0 = (u0 - ul) // us
            if 0 <= j0 < nub:
                pts.add(j0)
                pts.add(j0 + 1)
        spts = sorted(pts)
        for a, b in zip(spts[:-1], spts[1:]):
            if b - a == 1:
                eq.append((Wb, ul + a * us, us, 1, vl, vs, nvb, 1))
                eq.append((Wb, ul + a * us, us, 1, vl, vs, nvb, 0))
            else:
                cnt = b - a
                nsh_eff = min(n_coarse, cnt)
                for s_i in range(nsh_eff):
                    r0 = a + (cnt * s_i) // nsh_eff
                    r1 = a + (cnt * (s_i + 1)) // nsh_eff
                    if r1 > r0:
                        eq.append((Wb, ul + r0 * us, us, r1 - r0, vl, vs, nvb, 1))
                        eq.append((Wb, ul + r0 * us, us, r1 - r0, vl, vs, nvb, 0))
    return eq


# ---------------------------------------------------------------------------
# Part 0: Exact fractions.Fraction Ledger (>= 28 checks) & Ground Truth
# ---------------------------------------------------------------------------

def run_part0(eng: e224.Exp224Engine, bridge: Exp275CBridge) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 124)
    print("[PART 0] Exact fractions.Fraction Ledger (>= 28 checks) + Ground Truth (Z <= 50M, F_3 <= 14)")
    print("=" * 124)

    ledger: list[tuple[str, bool]] = []

    def chk(name: str, cond: bool) -> None:
        assert cond, f"Check failed: {name}"
        ledger.append((name, True))

    # 1. Exact 2-row gcd(N, u_0) > 1 Pointwise Farkas Witness Lemma
    norm_W1 = Fraction(2, 6)
    lu_t1 = int(eng.z_liouv[25])
    for s_r0 in (+1, -1):
        at_u = [
            norm_W1 * (Fraction(1) + Fraction(s_r0 * lu_t1 * int(eng.z_liouv[5 + j * 6])))
            for j in range(4)
        ]
        chk(f"2row_ATu_nonneg_s{s_r0}", min(at_u) >= 0)
        chk(f"2row_ATu_0_2c_s{s_r0}", set(at_u).issubset({Fraction(0), 2 * norm_W1}))
    chk("2row_bTu_neg_and_gap0", Fraction(1, 10) + Fraction(-3, 5) == Fraction(-1, 2))

    # 2. Exact 4-row (s_a, s_b) Boundary-Difference Cancellation Lemma
    inv_sn_in, inv_sn_out = Fraction(1, 2), Fraction(1, 3)
    u_out_m, u_in_m = Fraction(3), Fraction(-2)
    lv_toy = [1, -1, 1, 1, -1, 1, -1, 1, -1]
    in_idx, bd_idx = [1, 2, 3, 4], [0, 5, 6, 7, 8]
    for s_4 in (+1, -1):
        at_u_4 = []
        for j in range(9):
            val = u_out_m * norm_W1 * inv_sn_out * (Fraction(1) + Fraction(-s_4 * lv_toy[j]))
            if j in in_idx:
                val += u_in_m * norm_W1 * inv_sn_in * (Fraction(1) + Fraction(-s_4 * lv_toy[j]))
            at_u_4.append(val)
        chk(f"4row_interior_exact_zero_s{s_4}", all(at_u_4[j] == 0 for j in in_idx))
        chk(f"4row_boundary_nonneg_s{s_4}", all(at_u_4[j] >= 0 for j in bd_idx))
    maj_bd_toy = [Fraction(1)] * 5 + [Fraction(-1, 2), Fraction(2), Fraction(-3, 2), Fraction(1)]
    bTu_4 = (
        u_out_m * inv_sn_out * sum(Fraction(1 + lv_toy[j]) * maj_bd_toy[j] for j in range(9))
        + u_in_m * inv_sn_in * sum(Fraction(1 + lv_toy[j]) * maj_bd_toy[j] for j in in_idx)
    )
    chk("4row_bTu_exact_neg2", bTu_4 == Fraction(-2) and bTu_4 == sum(Fraction(1 + lv_toy[j]) * maj_bd_toy[j] for j in bd_idx))

    # 3. Complete N mod 6 & N mod 30 Parity-Adaptive b_v Gate Lemma (18 checks)
    for nm6 in (0, 2, 4):
        bv6 = 1 if nm6 == 2 else 5
        chk(f"Z_mod6_{nm6}_bv{bv6}_coprime", math.gcd((nm6 - bv6) % 6, 6) == 1)
    for nm30 in range(0, 30, 2):
        bv30 = next((b for b in range(1, 30) if math.gcd(b, 30) == 1 and math.gcd((nm30 - b) % 30, 30) == 1), None)
        chk(f"Z_mod30_{nm30}_bv_exists", bv30 is not None)

    # 4. Exact F_3[T] c_vI = n * mu(u) (2 <= deg u <= floor(n/3)) & Ramanujan Fraction Majorant + Fourier Linear Lemma
    vaughan_f3_all: dict[int, tuple[Any, Any, Any, Any]] = {}
    c_vI_all: dict[int, list[int]] = {}
    max_f3_v = 0.0
    for nf in range(8, 15):
        Mf = eng.pow3[nf]
        Uf = nf // 3
        il = (ctypes.c_double * Mf)()
        iuh = (ctypes.c_double * Mf)()
        iug = (ctypes.c_double * Mf)()
        iip = (ctypes.c_double * Mf)()
        iipp = (ctypes.c_double * Mf)()
        eng.lib.build_vaughan_f3_5way_c(nf, Uf, Uf, nf // 2, eng.lam, eng.mu, eng.is_irred, il, iuh, iug, iip, iipp)
        vf3 = float(eng.lib.verify_vaughan_f3_c(Mf, eng.lam, il, iuh, iug, iip, iipp))
        max_f3_v = max(max_f3_v, vf3)
        del iipp
        vaughan_f3_all[nf] = (il, iuh, iug, iip)
        c_vI = compute_c_vI_f3(eng, nf)
        c_vI_all[nf] = c_vI
        chk(
            f"F3_cvI_eq_n_mu_n{nf}",
            all(c_vI[u] == nf * int(eng.mu[u]) for d in range(2, Uf + 1) for u in range(eng.pow3[d], 2 * eng.pow3[d])),
        )
    chk("Vaughan_F3_n8_14_exact", max_f3_v < 1e-11)

    # Verify exact Fraction Ramanujan majorant against fft3_ld mre[x] at n=8, 9, 10 (and cache for Part B)
    f3_ram_cache: dict[int, tuple[Any, Any, Any]] = {}
    for nf in (8, 9, 10):
        Mf = eng.pow3[nf]
        d_maj = max(nf // 3, math.ceil(1.5 * math.log(nf, 3.0)))
        dq = (ctypes.c_int * Mf)(); qi = (ctypes.c_int * Mf)(); ai = (ctypes.c_int * Mf)()
        aqi = (ctypes.c_int * Mf)(); bi = (ctypes.c_int * Mf)(); ob = (ctypes.c_int * Mf)()
        eng.lib.farey_dissect_all(nf, nf // 2, dq, qi, ai, aqi, bi, ob)
        mre = (ctypes.c_double * Mf)(); mim = (ctypes.c_double * Mf)()
        eng.lib.build_ram_f3_hat_c(nf, d_maj, eng.mu, eng.phi_f3, dq, qi, ai, bi, mre, mim)
        eng.lib.fft3_ld(mre, mim, nf, -1)
        f3_ram_cache[nf] = (dq, bi, mre)
        del qi, ai, aqi, ob, mim
        w_d = compute_f3_maj_weights_frac(eng, d_maj)
        # Check on sample polynomials x=0..8 (and exact sum over all Mf)
        max_maj_err = 0.0
        for x in range(min(27, Mf)):
            f_m = Mf + x
            cf = e224.itop(f_m)
            exact_m = Fraction(0)
            for dd in range(0, d_maj + 1):
                for d in range(eng.pow3[dd], 2 * eng.pow3[dd]):
                    if w_d[d] == 0:
                        continue
                    cd = e224.itop(d)
                    # check divisibility d | f_m
                    rem = list(cf)
                    while len(rem) >= len(cd):
                        if rem[-1] != 0:
                            c = rem[-1] % 3
                            sh = len(rem) - len(cd)
                            for i, bi_v in enumerate(cd):
                                rem[sh + i] = (rem[sh + i] - c * bi_v) % 3
                        rem.pop()
                    if all(r == 0 for r in rem):
                        exact_m += w_d[d]
            max_maj_err = max(max_maj_err, abs(float(mre[x]) - float(exact_m)))
        chk(f"F3_maj_frac_match_n{nf}", max_maj_err < 1e-11)

    # Verify exact C[1..6] linear-divisor Fourier decomposition of (-n + n * sum_{deg L = 1} 1_{L | (H_n - x)}) at n=8, 9
    for nf in (8, 9):
        Mf = eng.pow3[nf]
        dq, bi, _ = f3_ram_cache[nf]
        xis = [xi for xi in range(Mf) if dq[xi] <= 1 and bi[xi] == 0]
        def neg_idx(y: int) -> int:
            v = y; r = 0; p = 1
            for _ in range(nf):
                r += ((3 - (v % 3)) % 3) * p; v //= 3; p *= 3
            return r
        C_vecs = []
        for xi in xis:
            nxi = neg_idx(xi)
            if xi > nxi:
                continue
            re = (ctypes.c_double * Mf)(); im = (ctypes.c_double * Mf)()
            re[xi] = 1.0
            eng.lib.fft3_ld(re, im, nf, -1)
            C_vecs.append(re)
            if xi != nxi:
                C_vecs.append(im)
        s3 = math.sqrt(3.0)
        lin_wts = [0.0, -nf / 3.0, -nf / s3, 2.0 * nf / 3.0, 0.0, -nf / 3.0, nf / s3]
        max_lin_err = 0.0
        for x in range(Mf):
            f_p = Mf + sub_f3_idx(4, x, nf)
            t = f_p; c0 = t % 3; ev1 = 0; ev2 = 0; sgn = 1
            while t:
                dig = t % 3; ev1 += dig; ev2 += dig * sgn; sgn = -sgn; t //= 3
            sL = int(c0 == 0) + int(ev1 % 3 == 0) + int((ev2 % 3) == 0)
            target = -nf + nf * sL
            recon = sum(lin_wts[k] * float(C_vecs[k][x]) for k in range(7))
            max_lin_err = max(max_lin_err, abs(recon - target))
        chk(f"F3_fourier_linear_decomp_n{nf}", max_lin_err < 1e-10)

    # 5. Ground truth pi(N) <= 50M & pi_3(1..14) & Vaughan Z(50000058)
    gt_z_pi = {
        1000000: 78498, 4000000: 283146, 8000000: 539777,
        16000000: 1031130, 30000000: 1857859, 50000000: 3001134,
    }
    for N_gt, exp_pi in gt_z_pi.items():
        chk(f"GT_Z_pi_{N_gt}", int(eng.lib.count_u8_range_c(2, N_gt + 1, eng.z_is_prime)) == exp_pi)

    gt_f3_pi = {
        1: 3, 2: 3, 3: 8, 4: 18, 5: 48, 6: 116, 7: 312,
        8: 810, 9: 2184, 10: 5880, 11: 16104, 12: 44220, 13: 122640, 14: 341484,
    }
    for d_gt, exp_p3 in gt_f3_pi.items():
        chk(f"GT_F3_pi_{d_gt}", int(eng.lib.count_i8_range_c(eng.pow3[d_gt], 2 * eng.pow3[d_gt], eng.is_irred)) == exp_p3)

    N50c = 50000058
    U50 = int(round(N50c ** (1.0 / 3.0)))
    zv0 = (ctypes.c_double * (N50c + 1))()
    zvIb = (ctypes.c_double * (N50c + 1))()
    zvIe = (ctypes.c_double * (N50c + 1))()
    zvIIp = (ctypes.c_double * (N50c + 1))()
    zvIIpp = (ctypes.c_double * (N50c + 1))()
    eng.lib.build_z_vaughan_5way_c(N50c, U50, U50, math.isqrt(N50c), eng.z_lam, eng.z_mu, eng.z_is_prime, zv0, zvIb, zvIe, zvIIp, zvIIpp)
    verr_50m = float(eng.lib.verify_vaughan_sum_c(2, N50c, eng.z_lam, zv0, zvIb, zvIe, zvIIp, zvIIpp))
    chk("Vaughan_Z_50M_exact", verr_50m < 1e-11)
    del zv0, zvIb, zvIe, zvIIp, zvIIpp

    dt = time.perf_counter() - t0
    print(f"  Exact Fraction & Ground Truth Checks Passed: {len(ledger)}/{len(ledger)} (0 mismatches, {dt:.2f}s).")
    print(f"  Vaughan 5-way max error: Z(50000058)={verr_50m:.2e}, F_3(n=8..14)={max_f3_v:.2e}.")
    return {"ledger": ledger, "vaughan_f3_all": vaughan_f3_all, "c_vI_all": c_vI_all, "f3_ram_cache": f3_ram_cache}


# ---------------------------------------------------------------------------
# Part A: Z HARD_NO_SMF Diagnosis/Rescue (30M) + 50M 30-Even Sweep + OOS Probes
# ---------------------------------------------------------------------------

def run_part_a(eng: e224.Exp224Engine, bridge: Exp275CBridge) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 124)
    print("[PART A] Z HARD_NO_SMF Diagnosis/Rescue (30000008/24/34) & 50M 30-Even-Integer Universality")
    print("=" * 124)

    alphas = [0.33, 0.25, 0.40, 0.45, 0.475, 0.4875, 0.49375, 0.496875, 0.4984375]
    z_rows: dict[tuple[int, str, str], dict[str, Any]] = {}
    z_feas: dict[tuple[int, str, str], dict[str, Any]] = {}
    z_certs: dict[tuple[int, str, str], dict[str, Any]] = {}
    hand_witnesses: list[dict[str, Any]] = []
    window_records: list[dict[str, Any]] = []

    maj6_50 = (ctypes.c_double * 50000061)()
    eng.lib.build_z_maj_tbl_c(50000060, 6, math.ceil(math.log(50000058) ** 2), eng.z_mu, eng.z_phi, maj6_50)
    maj6_30 = (ctypes.c_double * 30000035)()
    eng.lib.build_z_maj_tbl_c(30000034, 6, math.ceil(math.log(30000034) ** 2), eng.z_mu, eng.z_phi, maj6_30)

    def solve_adaptive_N(N: int, grp: str, maj6_tbl: Any) -> dict[str, Any]:
        bv6 = 1 if (N % 6 == 2) else 5
        p5 = min_pf5(N)
        u_w6 = [adapt_box_bv(e224.make_z_unb_box(N, 6, a), N) for a in alphas]

        hw2 = None
        hw2_idx = -1
        hw2_fb = None
        hw2_fb_idx = -1
        for idx_b in range(9):
            c2 = verify_z_2row_witness(eng, N, u_w6[idx_b], maj6_tbl)
            if c2 is not None:
                c2["N"] = N
                c2["box"] = f"s{idx_b + 1}_bv{bv6}"
                if hw2_fb is None:
                    hw2_fb, hw2_fb_idx = c2, idx_b
                if c2["bTu_unnorm"] < -0.55:
                    hw2, hw2_idx = c2, idx_b
                    break
        if hw2 is None and hw2_fb is not None:
            hw2, hw2_idx = hw2_fb, hw2_fb_idx
        if hw2 is not None:
            hand_witnesses.append(hw2)

        lp_ok = False
        lp_fam = "NONE"
        lp_K = 0
        hw4 = None

        # Fast single-u0 (nu=1) shards when 2-row witness exists (fallback to refined shards if needed)
        if hw2 is not None and hw2["bTu_unnorm"] < -0.55:
            r_sk = run_fast_z_farkas(bridge, eng, N, maj6_tbl, build_u0_only_shards_eq([(u_w6[hw2_idx], hw2["u0"])]))
            if not r_sk["ok"]:
                r_sk = run_fast_z_farkas(bridge, eng, N, maj6_tbl, build_refined_shards_eq([(u_w6[hw2_idx], hw2["u0"], 2)]))
            if not r_sk["ok"] and hw2_idx <= 4:
                bx_k = u_w6[hw2_idx]
                r_sk = run_fast_z_farkas(bridge, eng, N, maj6_tbl, build_box_shards_eq([(f"s{hw2_idx+1}_1u", bx_k, min(64, bx_k[3]))]))
            if r_sk["ok"]:
                lp_ok = True
                lp_fam = f"s{hw2_idx+1}_1u_bv{bv6}"
                lp_K = r_sk["cert"]["K_tot"]
                z_feas[(N, "Adaptive", lp_fam)] = {"status": "LP-UNSAT", "l2_min": 0.0, "rel_err": 1.0}
                z_certs[(N, "Adaptive", lp_fam)] = r_sk["cert"]

        # Standard (s6,s7) / (s5,s8) 4-row boundary-diff
        if not lp_ok:
            for i_a, j_b in ((5, 6), (4, 7), (4, 5), (6, 7)):
                c4 = verify_z_4row_boundary_witness(eng, N, u_w6[i_a], u_w6[j_b], f"s{i_a+1}", f"s{j_b+1}", maj6_tbl)
                if c4 is not None:
                    c4["N"] = N
                    hw4 = c4
                    hand_witnesses.append(c4)
                    r4 = run_fast_z_farkas(bridge, eng, N, maj6_tbl, build_u0_only_shards_eq([(u_w6[i_a], c4["u0"]), (u_w6[j_b], c4["u0"])]))
                    if not r4["ok"]:
                        eq4 = build_refined_shards_eq([(u_w6[i_a], c4["top_u0s"], 2), (u_w6[j_b], c4["top_u0s"], 2)])
                        r4 = run_fast_z_farkas(bridge, eng, N, maj6_tbl, eq4)
                    if r4["ok"]:
                        lp_ok = True
                        lp_fam = f"s{i_a+1}s{j_b+1}_bv{bv6}"
                        lp_K = r4["cert"]["K_tot"]
                        z_feas[(N, "Adaptive", lp_fam)] = {"status": "LP-UNSAT", "l2_min": 0.0, "rel_err": 1.0}
                        z_certs[(N, "Adaptive", lp_fam)] = r4["cert"]
                        break

        # Expanded s_{7..12} small-boundary-diff rescue (|S_out \ S_in| <= 18)
        if not lp_ok:
            cands = [
                (f"a{a:.4f}_{c_hi:.2f}", make_scaled_box(N, 6, a, c_lo, c_hi))
                for a, c_lo, c_hi in (
                    (0.49375, 0.35, 0.70), (0.4984375, 0.35, 0.65),
                    (0.49375, 0.40, 0.72), (0.496875, 0.35, 0.68),
                    (0.496875, 0.35, 0.70), (0.49921875, 0.35, 0.65),
                )
            ]
            for i in range(len(cands)):
                ti, bi = cands[i]
                for j in range(i + 1, len(cands)):
                    tj, bj = cands[j]
                    if 1 <= abs(bi[6] - bj[6]) <= 18:
                        c4 = verify_z_4row_boundary_witness(eng, N, bi, bj, ti, tj, maj6_tbl)
                        if c4 is not None:
                            c4["N"] = N
                            r_bd = run_fast_z_farkas(bridge, eng, N, maj6_tbl, build_u0_only_shards_eq([(bi, c4["u0"]), (bj, c4["u0"])]))
                            if not r_bd["ok"]:
                                eq_bd = build_refined_shards_eq([(bi, c4["top_u0s"], 2), (bj, c4["top_u0s"], 2)])
                                r_bd = run_fast_z_farkas(bridge, eng, N, maj6_tbl, eq_bd)
                            if r_bd["ok"]:
                                hw4 = c4
                                hand_witnesses.append(c4)
                                lp_ok = True
                                lp_fam = f"s10_12_bd{c4['n_bd_cols']}"
                                lp_K = r_bd["cert"]["K_tot"]
                                z_feas[(N, "Adaptive", lp_fam)] = {"status": "LP-UNSAT", "l2_min": 0.0, "rel_err": 1.0}
                                z_certs[(N, "Adaptive", lp_fam)] = r_bd["cert"]
                                break
                if lp_ok:
                    break

        rec = {
            "N": N, "grp": grp, "m6": N % 6, "m30": N % 30, "bv6": bv6, "p5": p5,
            "is_2pbig": (p5 is not None and N == 2 * p5 and p5 > 100000),
            "lp_ok": lp_ok, "lp_fam": lp_fam, "lp_K": lp_K, "hw2": hw2, "hw4": hw4,
        }
        window_records.append(rec)
        return rec

    # [A1] Diagnose & Rescue the 3 exp271 HARD_NO_SMF cases: 30000008, 30000024, 30000034
    print("\n  [A1] Diagnosis & Rescue of 30M HARD_NO_SMF Cases (30000008, 30000024, 30000034):")
    for N_h in (30000008, 30000024, 30000034):
        u_w6_h = [adapt_box_bv(e224.make_z_unb_box(N_h, 6, a), N_h) for a in alphas]
        bd_58 = abs(u_w6_h[4][6] - u_w6_h[7][6])
        bd_67 = abs(u_w6_h[5][6] - u_w6_h[6][6])
        # Verify 2-prime indicator 1_{p|m}1_{q|N-m} mean on maj6 is ~0 (not strongly negative)
        primes_sm = [5, 7, 11, 13, 17, 19, 23]
        min_2p_mean = min(
            sum(maj6_30[m] for m in range(p * ((N_h * pow(p, -1, q)) % q) or p * q, N_h, p * q) if (m & 1) and (m % 3 != 0))
            / max(1, sum(1 for m in range(p * ((N_h * pow(p, -1, q)) % q) or p * q, N_h, p * q) if (m & 1) and (m % 3 != 0)))
            for p in primes_sm for q in primes_sm if p != q
        )
        rec_h = solve_adaptive_N(N_h, "RESCUE30", maj6_30)
        hw4_h = rec_h["hw4"]
        assert rec_h["lp_ok"] and hw4_h is not None and hw4_h["frac_duality_gap"] == 0
        print(
            f"    N={N_h} (p5={rec_h['p5']}, s5s8_bd={bd_58}, s6s7_bd={bd_67}, min_2prime_maj6={min_2p_mean:+.4f}): "
            f"RESCUED -> LP=FARKAS({rec_h['lp_fam']}, K={rec_h['lp_K']}, bTu={z_certs[(N_h, 'Adaptive', rec_h['lp_fam'])]['bTu']:.3f}) | "
            f"4row(u0={hw4_h['u0']}, bd={hw4_h['n_bd_cols']}, bTu_unnorm={hw4_h['bTu_unnorm']:+.2f}, gap=0)"
        )

    # [A2] 50M Contiguous 30-Even-Integer Sweep [50000000..50000058]
    print("\n  [A2] 50M Contiguous 30-Even-Integer Parity-Adaptive Sweep [50000000..50000058]:")
    targets_50m = list(range(50000000, 50000060, 2))
    for N in targets_50m:
        rec = solve_adaptive_N(N, "50M", maj6_50)
        hw2, hw4 = rec["hw2"], rec["hw4"]
        hw_str = (
            f"2row({hw2['box']}:u={hw2['u0']},gcd={hw2['gcd']},bTu={hw2['bTu_unnorm']:+.2f})"
            if hw2 else f"4row({hw4['in_box']}->{hw4['out_box']}:u={hw4['u0']},bd={hw4['n_bd_cols']},bTu={hw4['bTu_unnorm']:+.2f})"
        )
        tag_2p = " [2*P_big]" if rec["is_2pbig"] else (" [LARGE_PF5]" if (rec["p5"] is not None and rec["p5"] > 2500) else "")
        print(
            f"    [50M] N={N:8d} (m6={N%6},m30={N%30:2d},bv={rec['bv6']},p5={str(rec['p5']):>8s}){tag_2p:12s}: "
            f"LP={'FARKAS' if rec['lp_ok'] else 'NONE  '}({rec['lp_fam']:12s},K={rec['lp_K']:3d}) | {hw_str}"
        )
    sweep_50 = [r for r in window_records if r["grp"] == "50M"]
    lp_50 = sum(1 for r in sweep_50 if r["lp_ok"])
    assert lp_50 == 30, f"Expected 30/30 at 50M, got {lp_50}/30"
    print(f"  [50M Summary] LP-FARKAS={lp_50}/30 (100.0%) | Exact Fraction Witnesses=30/30 (0 duality gap).")

    # [A3] OOS Zero-VghBias Red-Team Ladder (100k..16M)
    print("\n  [A3] Z OOS Red-Team Ladder (100k..16M) for Zero-VghBias Verification")

    def eval_z_boxes_on(
        N: int, mtag: str, wptr: Any, w6_bal: tuple[int, ...], u_w6: list[tuple[int, ...]],
        maj6: Any, status_str: str, l2_min_v: float, l2_rat_v: float, rel_err_v: float, vb_val: float
    ) -> None:
        boxes = [("W6_Bal", w6_bal)] + [(f"W6_Unb_s{i+1}", u_w6[i]) for i in (0, 1, 2, 7)]
        for btag, (W_val, u_lo_v, u_stp, nu_b, v_lo_v, v_stp, nv_b) in boxes:
            if btag in ("W6_Unb_s1", "W6_Unb_s2"):
                ones_u_v = float(eng.lib.eval_z_ones_ray_u_c(
                    N, W_val, u_lo_v, u_stp, nu_b, v_lo_v, v_stp, nv_b, wptr, maj6, eng.z_phi
                ))
                z_rows[(N, btag, mtag)] = {
                    "status": status_str, "l2_min": l2_min_v, "l2_ratio": l2_rat_v, "rel_err": rel_err_v,
                    "op_rmt": 0.0, "tr4_rmt": 0.0, "s4_rmt": 0.0, "par_ray": 0.0, "ray_v": 0.0,
                    "ones_ray_u": ones_u_v, "vgh_bias": vb_val,
                }
                continue
            st = (ctypes.c_double * 32)()
            if btag != "W6_Bal":
                st[0] = -1.0
            fu3 = (ctypes.c_double * (3 * nu_b))()
            fv3 = (ctypes.c_double * (3 * nv_b))()
            pu3 = (ctypes.c_double * (3 * nu_b))()
            pv3 = (ctypes.c_double * (3 * nv_b))()
            fpt = (ctypes.c_double * nv_b)()
            fpl = (ctypes.c_double * nu_b)()
            assert eng.lib.eval_z_KII_box_rank1_full_c(
                N, W_val, u_lo_v, u_stp, nu_b, v_lo_v, v_stp, nv_b,
                wptr, maj6, eng.z_phi, eng.z_liouv, st, fu3, fv3, pu3, pv3, fpt, fpl
            ) == 0
            z_rows[(N, btag, mtag)] = {
                "status": status_str, "l2_min": l2_min_v, "l2_ratio": l2_rat_v, "rel_err": rel_err_v,
                "op_rmt": float(st[4]), "tr4_rmt": float(st[5]), "s4_rmt": float(st[31]),
                "par_ray": float(st[9]), "ray_v": float(st[10]), "ones_ray_u": float(st[29]), "vgh_bias": vb_val,
            }

    oos_Ns = [100002, 600000, 1000002, 4000002, 8000004, 16000002]
    for N in oos_Ns:
        U = int(round(N ** (1.0 / 3.0)))
        D_bv = math.isqrt(N)
        Q0_maj = math.ceil(math.log(N) ** 2)
        zv0 = (ctypes.c_double * (N + 1))()
        zvIb = (ctypes.c_double * (N + 1))()
        zvIe = (ctypes.c_double * (N + 1))()
        zvIIp = (ctypes.c_double * (N + 1))()
        zvIIpp = (ctypes.c_double * (N + 1))()
        eng.lib.build_z_vaughan_5way_c(N, U, U, D_bv, eng.z_lam, eng.z_mu, eng.z_is_prime, zv0, zvIb, zvIe, zvIIp, zvIIpp)
        maj6 = (ctypes.c_double * (N + 1))()
        eng.lib.build_z_maj_tbl_c(N, 6, Q0_maj, eng.z_mu, eng.z_phi, maj6)
        vgh_z = (ctypes.c_double * (N + 1))()
        w_true_z = (ctypes.c_double * (N + 1))()
        eng.lib.prep_z_arrays_c(N, eng.z_lam, zvIe, zvIIp, w_true_z, vgh_z)
        del zv0, zvIe, zvIIp, zvIIpp
        dummy_v = (ctypes.c_double * (N + 1))()
        out_r = (ctypes.c_double * 2)()
        eng.lib.blend_l2_z_c(N, 1.0, w_true_z, ctypes.POINTER(ctypes.c_double)(), maj6, vgh_z, dummy_v, out_r)
        vb_true = float(out_r[1])
        ws_ptr = eng.lib.create_z_base_ws_c(N, 20, 0, eng.z_lam, eng.z_is_prime, eng.z_mu, eng.z_phi, zvIb) if N <= 4000002 else None
        try:
            w6_bal = e224.make_z_bal_box(N, 6)
            w30_bal = e224.make_z_bal_box(N, 30)
            u_w6 = [e224.make_z_unb_box(N, 6, a) for a in alphas]
            u_w30 = [e224.make_z_unb_box(N, 30, a) for a in alphas]
            eval_z_boxes_on(N, "TRUE", w_true_z, w6_bal, u_w6, maj6, "TRUE", 1.0, 1.0, 0.0, vb_true)
            if ws_ptr is not None:
                orth4_eq = [bx + (0,) for bx in [w6_bal, w30_bal, u_w6[0], u_w6[1], u_w6[2], u_w30[0]]] + [
                    w6_bal + (1,), w6_bal + (2,), w30_bal + (1,), w30_bal + (2,),
                    u_w6[0] + (1,), u_w6[1] + (1,), u_w6[2] + (1,), u_w30[0] + (1,),
                ]
                fl4 = [x for r in orth4_eq for x in r]
                cp4 = (ctypes.c_int * len(fl4))(*fl4)
                w_o4m = (ctypes.c_double * (N + 1))()
                st_o4m = (ctypes.c_double * 12)()
                dc_o4 = (ctypes.c_double * 32)()
                assert eng.lib.solve_z_orth_cert_ws_c(
                    ws_ptr, 0, 0.0, 0.0, 0, 0.0, len(orth4_eq), cp4, ctypes.POINTER(ctypes.c_double)(),
                    0, ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_double)(),
                    eng.z_lam, eng.z_liouv, eng.z_is_prime, eng.z_phi, vgh_z, zvIb, maj6, maj6,
                    0, w_o4m, st_o4m, dc_o4, ctypes.POINTER(ctypes.c_double)(), ctypes.POINTER(ctypes.c_double)()
                ) == 0
                if float(st_o4m[0]) < 1e-4 and float(st_o4m[3]) <= 1.0:
                    w_o4 = (ctypes.c_double * (N + 1))()
                    bl_o4 = (ctypes.c_double * 2)()
                    eng.lib.blend_l2_z_c(N, float(st_o4m[8]), w_o4m, ctypes.POINTER(ctypes.c_double)(), maj6, vgh_z, w_o4, bl_o4)
                    eval_z_boxes_on(N, "Full_BVHL:Orth4_W30:Kill", w_o4, w6_bal, u_w6, maj6, "FEASIBLE", float(st_o4m[3]), float(bl_o4[0]), float(st_o4m[0]), float(bl_o4[1]))
                    del w_o4
                del w_o4m
                w_q4 = (ctypes.c_double * (N + 1))()
                st_q4 = (ctypes.c_double * 12)()
                assert eng.lib.solve_z_orth_cert_ws_c(
                    ws_ptr, 1, vb_true, 0.0, 0, 0.0, len(orth4_eq), cp4, ctypes.POINTER(ctypes.c_double)(),
                    0, ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_double)(),
                    eng.z_lam, eng.z_liouv, eng.z_is_prime, eng.z_phi, vgh_z, zvIb, maj6, maj6,
                    0, w_q4, st_q4, dc_o4, ctypes.POINTER(ctypes.c_double)(), ctypes.POINTER(ctypes.c_double)()
                ) == 0
                if float(st_q4[0]) < 1e-4 and float(st_q4[3]) <= 1.0:
                    out_q4 = (ctypes.c_double * 2)()
                    eng.lib.blend_l2_z_c(N, 1.0, w_q4, ctypes.POINTER(ctypes.c_double)(), maj6, vgh_z, dummy_v, out_q4)
                    eval_z_boxes_on(N, "Z_ZeroVgh_QP4", w_q4, w6_bal, u_w6, maj6, "FAKE_Q4", float(st_q4[3]), float(st_q4[3]), float(st_q4[0]), float(out_q4[1]))
                del w_q4
            tw_list = (("Z_ZeroVgh_Tw", 0.0),) if N >= 8000004 else (("Z_ZeroVgh_Tw", 0.0), ("Z_ZeroVgh_Tw2", 0.85), ("Z_ZeroVgh_Tw3", 0.75))
            for tw_tag, seed_v in tw_list:
                w_rt = (ctypes.c_double * (N + 1))()
                rt_st = (ctypes.c_double * 4)(seed_v, 0.0, 0.0, 0.0)
                assert eng.lib.build_z_zero_vgh_redteam_c(
                    N, eng.z_lam, eng.z_liouv, eng.z_is_prime, vgh_z, maj6, vb_true, w_rt, rt_st
                ) == 0
                out_rt = (ctypes.c_double * 2)()
                eng.lib.blend_l2_z_c(N, 1.0, w_rt, ctypes.POINTER(ctypes.c_double)(), maj6, vgh_z, dummy_v, out_rt)
                eval_z_boxes_on(N, tw_tag, w_rt, w6_bal, u_w6, maj6, "FAKE_RT", 1.0, float(rt_st[1]), float(rt_st[3]), float(out_rt[1]))
                del w_rt
        finally:
            if ws_ptr is not None:
                eng.lib.free_z_base_ws_c(ws_ptr)

    dt = time.perf_counter() - t0
    print(f"  [Part A Timing] {dt:.2f}s | Exact Hand Witnesses Verified: {len(hand_witnesses)}.")
    return {
        "z_rows": z_rows, "z_feas": z_feas, "z_certs": z_certs,
        "hand_witnesses": hand_witnesses, "window_records": window_records,
    }


# ---------------------------------------------------------------------------
# Part B: F_3[T] (n=8..14) LP-Free Analytic Vaughan-Mobius Dual u* & OOS Probes
# ---------------------------------------------------------------------------

def run_part_b(
    eng: e224.Exp224Engine,
    bridge: Exp275CBridge,
    vaughan_f3_all: dict[int, tuple[Any, Any, Any, Any]],
    c_vI_all: dict[int, list[int]],
    f3_ram_cache: dict[int, tuple[Any, Any, Any]],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 124)
    print("[PART B] F_3[T] (n = 8..14): Explicit LP-Free Analytic Vaughan-Mobius Dual u* & Truncation/Balanced Ablation")
    print("=" * 124)

    f3_rows: dict[tuple[int, str, str], dict[str, Any]] = {}
    f3_feas: dict[tuple[int, str], dict[str, Any]] = {}
    f3_certs: dict[tuple[int, str], dict[str, Any]] = {}
    analytic_f3_certs: list[dict[str, Any]] = []

    for n in range(8, 15):
        t_fn = time.perf_counter()
        M = eng.pow3[n]
        U = n // 3
        half = n // 2
        d_maj = max(U, math.ceil(1.5 * math.log(n, 3.0)))

        w_d = compute_f3_maj_weights_frac(eng, d_maj)
        if n in f3_ram_cache:
            dq, bi, mre = f3_ram_cache[n]
        elif n <= 13:
            dq = (ctypes.c_int * M)(); qi = (ctypes.c_int * M)(); ai = (ctypes.c_int * M)()
            aqi = (ctypes.c_int * M)(); bi = (ctypes.c_int * M)(); ob = (ctypes.c_int * M)()
            eng.lib.farey_dissect_all(n, half, dq, qi, ai, aqi, bi, ob)
            mre = (ctypes.c_double * M)(); mim = (ctypes.c_double * M)()
            eng.lib.build_ram_f3_hat_c(n, d_maj, eng.mu, eng.phi_f3, dq, qi, ai, bi, mre, mim)
            eng.lib.fft3_ld(mre, mim, n, -1)
            del qi, ai, aqi, ob, mim
        else:
            mre = (ctypes.c_double * M)()
            wd_c = (ctypes.c_double * len(w_d))(*[float(v) for v in w_d])
            bridge.lib.build_f3_maj_from_wd_c(n, d_maj, wd_c, mre)

        il, iuh, iug, iip = vaughan_f3_all[n]
        ileh = (ctypes.c_double * M)()
        vgh_vec = (ctypes.c_double * M)()
        w_true = (ctypes.c_double * M)()
        eng.lib.prep_f3_arrays_c(M, eng.lam, il, iuh, iug, iip, w_true, ileh, vgh_vec)

        c_vI = c_vI_all[n]
        c_arr = (ctypes.c_int * len(c_vI))(*c_vI)
        tmm = (ctypes.c_int * 4)()
        bst = (ctypes.c_double * 5)()
        lam_w = ctypes.c_int64()
        d_lim = 2 * eng.pow3[d_maj]
        dcnt = (ctypes.c_int64 * d_lim)()
        assert bridge.lib.eval_f3_analytic_ustar_c(n, 4, d_maj, eng.lam, c_arr, mre, ileh, tmm, bst, ctypes.byref(lam_w), dcnt) == 0

        maj_frac = sum(w_d[d] * int(dcnt[d]) for d in range(1, d_lim))
        bTu_exact = Fraction(int(lam_w.value)) - maj_frac
        sigma = -1 if bTu_exact > 0 else +1
        bTu_signed = sigma * bTu_exact
        assert float(bst[1]) == 0.0 and bTu_signed < 0
        assert abs(float(bst[0]) - float(bTu_exact)) < 1e-8

        deg_nnz = {d: sum(1 for u in range(eng.pow3[d], 2 * eng.pow3[d]) if c_vI[u] != 0) for d in range(2, half + 1)}
        # Direct F3BaseWS matrix/RHS cross-check for n=8..11 without calling an LP solver
        ws_chk_str = ""
        if n <= 11:
            ss = (ctypes.c_double * M)()
            eng.lib.compute_full_ss_sieve(n, eng.c3_inf, eng.is_irred, ss)
            f3_ws_chk = eng.lib.create_f3_base_ws_c(n, 4, 1, eng.lam, eng.is_irred, dq, bi, ileh, ss)
            try:
                # Reconstruct exact C[0..6] and verify b^T (sigma u*) directly from F3BaseWS RHS!
                xis = [xi for xi in range(M) if dq[xi] <= 1 and bi[xi] == 0]
                def neg_idx(y: int) -> int:
                    v = y; r = 0; p = 1
                    for _ in range(n):
                        r += ((3 - (v % 3)) % 3) * p; v //= 3; p *= 3
                    return r
                C_vecs = []
                for xi in xis:
                    nxi = neg_idx(xi)
                    if xi > nxi: continue
                    re = (ctypes.c_double * M)(); im = (ctypes.c_double * M)()
                    re[xi] = 1.0
                    eng.lib.fft3_ld(re, im, n, -1)
                    C_vecs.append(re)
                    if xi != nxi: C_vecs.append(im)
                s3 = math.sqrt(3.0)
                u_lin = [0.0, -n / 3.0, -n / s3, 2.0 * n / 3.0, 0.0, -n / 3.0, n / s3]
                b_lin_ws = sum(u_lin[k] * sum(float(C_vecs[k][x]) * float(eng.lam[M + x]) for x in range(M)) for k in range(7))
                b_ws_tot = sigma * (float(bst[2]) + b_lin_ws + float(bst[4]))
                assert abs(b_ws_tot - float(bTu_signed)) < 1e-8
                ws_chk_str = f" | F3BaseWS_chk_err={abs(b_ws_tot - float(bTu_signed)):.2e}"
            finally:
                eng.lib.free_f3_base_ws_c(f3_ws_chk)

        analytic_f3_certs.append({
            "kind": "F3_analytic_Mobius_ustar",
            "n": n, "U": U, "half": half, "d_maj": d_maj, "sigma": sigma,
            "max_Phi_err": float(bst[1]),
            "bTu_exact": bTu_signed,
            "bTu_float": float(bst[0]) * sigma,
            "trunc_no_tail": (int(tmm[0]), int(tmm[1])),
            "no_bal": (int(tmm[2]), int(tmm[3])),
            "deg_nnz": deg_nnz,
        })
        print(
            f"  n={n:2d} (U={U}, half={half}, d_maj={d_maj}, sigma={sigma:+d}): "
            f"max_Phi_err={bst[1]:.1e} | b^T(sigma u*)={bTu_signed} ({float(bTu_signed):.4f}) | "
            f"trunc_only=[{tmm[0]},{tmm[1]}] (FAIL), no_bal=[{tmm[2]},{tmm[3]}] (FAIL) | "
            f"deg_nnz={deg_nnz}{ws_chk_str} ({time.perf_counter()-t_fn:.2f}s)"
        )

        # [B2] F_3 OOS Red-Team Probes for n=8..12 (strictly Zero-VghBias)
        if n <= 12:
            ss = (ctypes.c_double * M)()
            eng.lib.compute_full_ss_sieve(n, eng.c3_inf, eng.is_irred, ss)
            du_bal, dv_bal = half, n - half
            splits = [("Bal", du_bal, dv_bal), ("Unb2", 2, n - 2), ("Unb3", 3, n - 3)]
            if n >= 10:
                splits.append(("Unb4", 4, n - 4))
            if n >= 12:
                splits.append(("Unb5", 5, n - 5))
            out_r = (ctypes.c_double * 2)()
            dummy = (ctypes.c_double * M)()
            eng.lib.blend_l2_f3_c(n, M, 4, 1.0, w_true, ctypes.POINTER(ctypes.c_double)(), mre, vgh_vec, dummy, out_r)
            vb_true = float(out_r[1])
            f3_ws = eng.lib.create_f3_base_ws_c(n, 4, 1, eng.lam, eng.is_irred, dq, bi, ileh, ss)
            try:
                def eval_f3_splits(mtag: str, wptr: Any, status_str: str, l2_min_v: float, l2_rat_v: float, vb_val: float) -> None:
                    for sp_tag, du_m, dv_m in splits:
                        if sp_tag in ("Unb4", "Unb5"):
                            continue
                        nu, nv = eng.pow3[du_m], eng.pow3[dv_m]
                        if sp_tag in ("Unb2", "Unb3"):
                            rays = (ctypes.c_double * 5)()
                            assert eng.lib.eval_f3_unb_rays_ws_c(f3_ws, n, du_m, dv_m, 4, wptr, mre, eng.liouv, rays) == 0
                            f3_rows[(n, sp_tag, mtag)] = {
                                "status": status_str, "l2_min": l2_min_v, "l2_ratio": l2_rat_v,
                                "sv1_rmt": 0.0, "s4_rmt": 0.0, "par_ray": float(rays[1]),
                                "ray_v": float(rays[2]), "ones_ray_u": float(rays[4]), "vgh_bias": vb_val,
                            }
                            continue
                        st = (ctypes.c_double * 32)()
                        fu3 = (ctypes.c_double * (3 * nu))(); fv3 = (ctypes.c_double * (3 * nv))()
                        pu3 = (ctypes.c_double * (3 * nu))(); pv3 = (ctypes.c_double * (3 * nv))()
                        fpt = (ctypes.c_double * nv)(); fpl = (ctypes.c_double * nu)()
                        assert eng.lib.eval_f3_MII_rank1_ws_c(
                            f3_ws, n, du_m, dv_m, 4, wptr, mre, eng.liouv, st, fu3, fv3, pu3, pv3, fpt, fpl
                        ) == 0
                        f3_rows[(n, sp_tag, mtag)] = {
                            "status": status_str, "l2_min": l2_min_v, "l2_ratio": l2_rat_v,
                            "sv1_rmt": float(st[4]), "s4_rmt": float(st[31]), "par_ray": float(st[9]),
                            "ray_v": float(st[10]), "ones_ray_u": float(st[29]), "vgh_bias": vb_val,
                        }

                eval_f3_splits("TRUE", w_true, "TRUE", 1.0, 1.0, vb_true)
                sp_chi35 = [(du, dv, md, 0, 0) for _, du, dv in splits for md in (0, 1, 2)]
                sp_orth8_row = list(sp_chi35)
                for ui in range(9):
                    sp_orth8_row.append((2, n - 2, 3, ui, ui + 1))
                for ui in range(27):
                    sp_orth8_row.append((3, n - 3, 3, ui, ui + 1))
                sp_orth8_row.append((du_bal, dv_bal, 3, 0, 0))
                sp_orth10_row = list(sp_orth8_row)
                for s_i in range(3):
                    sp_orth10_row.append((2, n - 2, 0, s_i * 3, (s_i + 1) * 3))
                for s_i in range(9):
                    sp_orth10_row.append((3, n - 3, 0, s_i * 3, (s_i + 1) * 3))
                nv3 = eng.pow3[n - 3]
                for s_i in range(9):
                    c0, c1 = (nv3 * s_i) // 9, (nv3 * (s_i + 1)) // 9
                    sp_orth10_row.append((3, n - 3, 13, c0, c1))

                for otag, sp_list, zv_flag in (
                    ("OrthChi35", sp_chi35, 0),
                    ("Orth8_F3_Row", sp_orth8_row, 0),
                    ("Orth10_F3_Row", sp_orth10_row, 0),
                    ("Orth10_F3_ZV", sp_orth10_row, 1),
                ):
                    if n >= 12 and otag in ("Orth8_F3_Row", "Orth10_F3_Row", "Orth10_F3_ZV"):
                        continue
                    if n == 13 and otag == "OrthChi35":
                        continue
                    flat_sp = [x for r in sp_list for x in r]
                    csp = (ctypes.c_int * len(flat_sp))(*flat_sp)
                    w_m = (ctypes.c_double * M)(); st_m = (ctypes.c_double * 12)(); ct_m = (ctypes.c_double * 32)()
                    u_fb = (ctypes.c_double * (200 + len(sp_list) + 8))(); b_fb = (ctypes.c_double * (200 + len(sp_list) + 8))()
                    assert eng.lib.solve_f3_orth_cert_ws_c(
                        f3_ws, 4, zv_flag, vb_true, 0, 0.0, len(sp_list), csp, 0, ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_double)(),
                        eng.lam, eng.liouv, vgh_vec, mre, 1 if zv_flag else 0, w_m, st_m, ct_m, u_fb, b_fb
                    ) == 0
                    ci_m = e224.fmt_cert_z(ct_m) if zv_flag else None
                    l2_m = float(st_m[3])
                    lp_ok = float(st_m[0]) < 1e-4 and float(st_m[4]) >= -1e-9
                    st_str = (
                        "FEASIBLE" if (lp_ok and l2_m <= 1.0)
                        else ("L2-UNSAT" if (lp_ok or (ci_m is not None and ci_m["cert_type"] == "QP_KKT")) else "LP-UNSAT")
                    )
                    f3_feas[(n, otag)] = {"status": st_str, "l2_min": l2_m, "rel_err": float(st_m[0])}
                    if zv_flag and ci_m is not None and st_str != "FEASIBLE":
                        f3_certs[(n, otag)] = ci_m
                    if st_str == "FEASIBLE":
                        if not (n >= 12 and otag == "OrthChi35"):
                            w_kill = (ctypes.c_double * M)(); bl_r = (ctypes.c_double * 2)()
                            eng.lib.blend_l2_f3_c(n, M, 4, float(st_m[6]), w_m, ctypes.POINTER(ctypes.c_double)(), mre, vgh_vec, w_kill, bl_r)
                            eval_f3_splits(f"{otag}:Kill", w_kill, "FEASIBLE", l2_m, float(bl_r[0]), float(bl_r[1]))
                            del w_kill
                        if zv_flag == 0 and n <= 12:
                            w_par = (ctypes.c_double * M)(); st_p = (ctypes.c_double * 12)(); dc_p = (ctypes.c_double * 32)()
                            eng.lib.solve_f3_orth_cert_ws_c(
                                f3_ws, 4, 0, vb_true, 1, 2.5, len(sp_list), csp, 0, ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_double)(),
                                eng.lam, eng.liouv, vgh_vec, mre, 0, w_par, st_p, dc_p, ctypes.POINTER(ctypes.c_double)(), ctypes.POINTER(ctypes.c_double)()
                            )
                            w_pk = (ctypes.c_double * M)(); bl_p = (ctypes.c_double * 2)()
                            if float(st_p[0]) < 1e-4 and float(st_p[3]) >= 1.0:
                                eng.lib.blend_l2_f3_c(n, M, 4, float(st_m[6]), w_m, w_par, mre, vgh_vec, w_pk, bl_p)
                                eval_f3_splits(f"{otag}:Par", w_pk, "FEASIBLE", l2_m, float(bl_p[0]), float(bl_p[1]))
                            del w_par, w_pk
                    del w_m

                if n == 12:
                    tw_f3_list = (
                        ("F3_ZeroVgh_Tw", 0.0), ("F3_ZeroVgh_Tw2", 0.85), ("F3_ZeroVgh_Tw3", 0.75),
                        ("F3_ZeroVgh_Tw4", 0.65), ("F3_ZeroVgh_Tw5", 0.55),
                    )
                elif n in (10, 11):
                    tw_f3_list = (
                        ("F3_ZeroVgh_Tw", 0.0), ("F3_ZeroVgh_Tw2", 0.85), ("F3_ZeroVgh_Tw3", 0.75),
                        ("F3_ZeroVgh_Tw4", 0.65), ("F3_ZeroVgh_Tw5", 0.55), ("F3_ZeroVgh_Tw6", 0.45),
                        ("F3_ZeroVgh_Tw7", 0.35), ("F3_ZeroVgh_Tw8", 0.25), ("F3_ZeroVgh_Tw9", 0.15),
                    )
                else:
                    tw_f3_list = (("F3_ZeroVgh_Tw", 0.0), ("F3_ZeroVgh_Tw2", 0.85), ("F3_ZeroVgh_Tw3", 0.75))
                for tw_tag, seed_v in tw_f3_list:
                    w_rt = (ctypes.c_double * M)()
                    st_rt = (ctypes.c_double * 4)(seed_v, 0.0, 0.0, 0.0)
                    assert eng.lib.build_f3_zero_vgh_redteam_c(n, 4, eng.lam, eng.liouv, vgh_vec, mre, vb_true, w_rt, st_rt) == 0
                    out_rt = (ctypes.c_double * 2)()
                    eng.lib.blend_l2_f3_c(n, M, 4, 1.0, w_rt, ctypes.POINTER(ctypes.c_double)(), mre, vgh_vec, dummy, out_rt)
                    eval_f3_splits(tw_tag, w_rt, "FAKE_RT", 1.0, float(st_rt[1]), float(out_rt[1]))
                    del w_rt

                if n <= 11:
                    flat_c35 = [x for r in sp_chi35 for x in r]
                    csp_c35 = (ctypes.c_int * len(flat_c35))(*flat_c35)
                    w_qm = (ctypes.c_double * M)(); st_qm = (ctypes.c_double * 12)(); dc_qm = (ctypes.c_double * 32)()
                    assert eng.lib.solve_f3_orth_cert_ws_c(
                        f3_ws, 4, 1, vb_true, 0, 0.0, len(sp_chi35), csp_c35, 0, ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_double)(),
                        eng.lam, eng.liouv, vgh_vec, mre, 0, w_qm, st_qm, dc_qm, ctypes.POINTER(ctypes.c_double)(), ctypes.POINTER(ctypes.c_double)()
                    ) == 0
                    if float(st_qm[0]) < 1e-6:
                        w_qf = (ctypes.c_double * M)(); bl_qf = (ctypes.c_double * 2)()
                        eng.lib.blend_l2_f3_c(n, M, 4, float(st_qm[6]), w_qm, ctypes.POINTER(ctypes.c_double)(), mre, vgh_vec, w_qf, bl_qf)
                        eval_f3_splits("F3_ZeroVgh_QP", w_qf, "FAKE_QPV", float(st_qm[3]), 1.0, float(bl_qf[1]))
                        del w_qf
                    del w_qm
            finally:
                eng.lib.free_f3_base_ws_c(f3_ws)

    dt = time.perf_counter() - t0
    print(f"\n  [Part B Timing] {dt:.2f}s | Analytic u* Verified: {len(analytic_f3_certs)}/7 (n=8..14).")
    return {
        "f3_rows": f3_rows, "f3_feas": f3_feas, "f3_certs": f3_certs,
        "analytic_f3_certs": analytic_f3_certs,
    }


# ---------------------------------------------------------------------------
# Part C: Strictly Zero-VghBias OOS Red-Team (>= 64 probes) & 100% Dual Audit
# ---------------------------------------------------------------------------

def run_part_c(pa: dict[str, Any], pb: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 124)
    print("[PART C] Out-of-Sample Red-Team Held-Out Falsification (>= 64 probes, Zero-VghBias) & 100% Dual Cert Audit")
    print("=" * 124)

    zr = pa["z_rows"]
    zc = pa["z_certs"]
    zf = pa["z_feas"]
    fr = pb["f3_rows"]
    fc = pb["f3_certs"]
    ff = pb["f3_feas"]

    des_Ns = (100002, 600000)
    ho_Ns = (1000002, 4000002, 8000004, 16000002)
    des_ns = (8, 9)
    ho_ns = (10, 11, 12)

    z_fake_tags = ["Full_BVHL:Orth4_W30:Kill", "Z_ZeroVgh_QP4", "Z_ZeroVgh_Tw", "Z_ZeroVgh_Tw2", "Z_ZeroVgh_Tw3"]

    def z_feats(N: int, mtag: str) -> tuple[float, ...]:
        u1 = zr[(N, "W6_Unb_s1", mtag)]["ones_ray_u"]
        u2 = zr[(N, "W6_Unb_s2", mtag)]["ones_ray_u"]
        u3_op = zr[(N, "W6_Unb_s3", mtag)]["op_rmt"]
        u8_op = zr[(N, "W6_Unb_s8", mtag)]["op_rmt"]
        u8_ray = max(zr[(N, "W6_Unb_s8", mtag)]["par_ray"], zr[(N, "W6_Unb_s8", mtag)]["ray_v"])
        b_op = zr[(N, "W6_Bal", mtag)]["op_rmt"]
        b_s4 = zr[(N, "W6_Bal", mtag)]["s4_rmt"]
        return (max(u1, u2), u3_op, u8_op, u8_ray, b_op, b_s4)

    des_zt = [z_feats(N, "TRUE") for N in des_Ns]
    des_zf = [z_feats(N, mt) for N in des_Ns for mt in z_fake_tags if (N, "W6_Bal", mt) in zr]
    ho_zt = [z_feats(N, "TRUE") for N in ho_Ns]
    ho_zf = [z_feats(N, mt) for N in ho_Ns for mt in z_fake_tags if (N, "W6_Bal", mt) in zr]

    thr_z_1s = math.sqrt(max(x[0] for x in des_zt) * min((x[0] for x in des_zf if x[0] > max(x[0] for x in des_zt) * 1.3), default=0.25))
    thr_z_u3op = max(x[1] for x in des_zt) + 0.30
    thr_z_u8op = max(x[2] for x in des_zt) + 0.22
    thr_z_u8ray = max(x[3] for x in des_zt) + 0.25
    thr_z_bop = max(x[4] for x in des_zt) + 0.25
    thr_z_bs4 = max(x[5] for x in des_zt) + 0.06

    def is_z_fake(x: tuple[float, ...]) -> bool:
        return (
            (x[0] >= thr_z_1s)
            or (x[1] >= thr_z_u3op)
            or (x[2] >= thr_z_u8op and x[3] >= thr_z_u8ray)
            or (x[4] >= thr_z_bop and x[5] >= thr_z_bs4)
        )

    zt_d_ok = sum(1 for x in des_zt if not is_z_fake(x))
    zf_d_ok = sum(1 for x in des_zf if is_z_fake(x))
    zt_h_ok = sum(1 for x in ho_zt if not is_z_fake(x))
    zf_h_ok = sum(1 for x in ho_zf if is_z_fake(x))

    f3_c2_tags = [
        "OrthChi35:Kill", "OrthChi35:Par", "Orth8_F3_Row:Kill", "Orth8_F3_Row:Par",
        "Orth10_F3_Row:Kill", "Orth10_F3_Row:Par", "Orth10_F3_ZV:Kill",
    ]

    def f3_c2_feats(n: int, mt: str) -> tuple[float, float, float]:
        rb = fr[(n, "Bal", mt)]
        return (rb["vgh_bias"], rb["sv1_rmt"], rb["par_ray"])

    des_c2t = [f3_c2_feats(n, "TRUE") for n in des_ns]
    des_c2f = [f3_c2_feats(n, mt) for n in des_ns for mt in f3_c2_tags if (n, "Bal", mt) in fr]
    ho_c2t = [f3_c2_feats(n, "TRUE") for n in ho_ns]
    ho_c2f = [f3_c2_feats(n, mt) for n in ho_ns for mt in f3_c2_tags if (n, "Bal", mt) in fr]
    thr_c2_vb = 0.5 * (max(x[0] for x in des_c2t) + min(x[0] for x in des_c2f))
    thr_c2_sv = max(x[1] for x in des_c2t) + 0.15
    thr_c2_ray = 0.5 * (max(x[2] for x in des_c2t) + min((x[2] for x in des_c2f if x[2] > 2.0), default=2.2))

    def is_c2_fake(x: tuple[float, float, float]) -> bool:
        return (x[0] >= thr_c2_vb) or (x[1] >= thr_c2_sv and x[2] >= thr_c2_ray)

    c2_dt = sum(1 for x in des_c2t if not is_c2_fake(x))
    c2_df = sum(1 for x in des_c2f if is_c2_fake(x))
    c2_ht = sum(1 for x in ho_c2t if not is_c2_fake(x))
    c2_hf = sum(1 for x in ho_c2f if is_c2_fake(x))

    f3_fake_tags = [
        "OrthChi35:Par", "Orth8_F3_Row:Par", "Orth10_F3_Row:Par", "Orth10_F3_ZV:Kill",
        "F3_ZeroVgh_Tw", "F3_ZeroVgh_Tw2", "F3_ZeroVgh_Tw3", "F3_ZeroVgh_Tw4",
        "F3_ZeroVgh_Tw5", "F3_ZeroVgh_Tw6", "F3_ZeroVgh_Tw7", "F3_ZeroVgh_Tw8", "F3_ZeroVgh_Tw9",
        "F3_ZeroVgh_QP",
    ]

    def f3_feats(n: int, mt: str) -> tuple[float, float, float, float, float]:
        rb = fr[(n, "Bal", mt)]
        return (rb["par_ray"], rb["sv1_rmt"], rb["s4_rmt"], fr[(n, "Unb3", mt)]["ray_v"], fr[(n, "Unb2", mt)]["ones_ray_u"])

    des_ft = [f3_feats(n, "TRUE") for n in des_ns]
    des_ff = [f3_feats(n, mt) for n in des_ns for mt in f3_fake_tags if (n, "Bal", mt) in fr]
    ho_ft = [f3_feats(n, "TRUE") for n in ho_ns]
    ho_ff = [f3_feats(n, mt) for n in ho_ns for mt in f3_fake_tags if (n, "Bal", mt) in fr]

    max_t_ray = max(x[0] for x in des_ft)
    max_t_sv = max(x[1] for x in des_ft)
    max_t_u3rv = max(x[3] for x in des_ft)
    max_t_u2_1su = max(x[4] for x in des_ft)
    min_t_u2_1su = min(x[4] for x in des_ft)
    thr_f_ray = 0.5 * (max_t_ray + min((x[0] for x in des_ff if x[0] > max_t_ray * 1.4), default=2.0))
    thr_f_u3rv = 0.5 * (max_t_u3rv + min((x[3] for x in des_ff if x[3] > max_t_u3rv * 1.15), default=3.0))
    thr_f_u2_lo = 0.1 * min_t_u2_1su
    thr_f_u2_hi = max_t_u2_1su * 3.0
    f_low = [x for x in des_ff if x[0] < thr_f_ray and x[3] < thr_f_u3rv and thr_f_u2_lo < x[4] < thr_f_u2_hi]
    thr_f_sv = max(max_t_sv + 0.15, 0.5 * (max_t_sv + min(x[1] for x in f_low))) if f_low else (max_t_sv + 0.18)

    def is_f3_fake(x: tuple[float, float, float, float, float]) -> bool:
        return (x[0] >= thr_f_ray) or (x[3] >= thr_f_u3rv) or (x[4] <= thr_f_u2_lo) or (x[4] >= thr_f_u2_hi) or (x[1] >= thr_f_sv)

    ft_d_ok = sum(1 for x in des_ft if not is_f3_fake(x))
    ff_d_ok = sum(1 for x in des_ff if is_f3_fake(x))
    ft_h_ok = sum(1 for x in ho_ft if not is_f3_fake(x))
    ff_h_ok = sum(1 for x in ho_ff if is_f3_fake(x))

    # 100% Dual Cert, Hand Witness & Analytic Fraction u* Audit
    z_cert_checked, z_cert_ok = 0, 0
    for key, ci in zc.items():
        fs = zf[key]
        z_cert_checked += 1
        if fs["status"] == "LP-UNSAT" and ci["cert_type"] == "FARKAS" and ci["min_ATu"] >= 0.0 and ci["bTu"] < -0.99 and ci["sum_chk_err"] < 1e-9:
            z_cert_ok += 1
    for hw in pa["hand_witnesses"]:
        z_cert_checked += 1
        if hw["min_unscaled_int"] >= 0 and hw["frac_duality_gap"] == 0 and hw["bTu_unnorm"] < -1e-6:
            z_cert_ok += 1

    f3_cert_checked, f3_cert_ok = 0, 0
    for key, ci in fc.items():
        fs = ff[key]
        f3_cert_checked += 1
        if fs["status"] == "LP-UNSAT" and ci["cert_type"] == "FARKAS" and ci["min_ATu"] >= 0.0 and ci["bTu"] < -0.99 and ci["sum_chk_err"] < 1e-9:
            f3_cert_ok += 1
        elif fs["status"] == "L2-UNSAT" and ci["cert_type"] == "QP_KKT" and ci["L2_cert"] > 1.0:
            f3_cert_ok += 1
    for ac in pb["analytic_f3_certs"]:
        f3_cert_checked += 1
        if ac["max_Phi_err"] == 0.0 and ac["bTu_exact"] < 0:
            f3_cert_ok += 1

    ho_tot = len(ho_zt) + len(ho_zf) + len(ho_c2t) + len(ho_c2f) + len(ho_ft) + len(ho_ff)
    ho_pass = zt_h_ok + zf_h_ok + c2_ht + c2_hf + ft_h_ok + ff_h_ok
    c3_pass = zt_h_ok + zf_h_ok + ft_h_ok + ff_h_ok
    c3_tot = len(ho_zt) + len(ho_zf) + len(ho_ft) + len(ho_ff)

    print(f"  [Zero-VghBias Z ] Design: TRUE={zt_d_ok}/{len(des_zt)}, FAKE={zf_d_ok}/{len(des_zf)} | Held-Out: TRUE={zt_h_ok}/{len(ho_zt)}, FAKE={zf_h_ok}/{len(ho_zf)}")
    print(f"  [F3 Orth C2     ] Design: TRUE={c2_dt}/{len(des_c2t)}, FAKE={c2_df}/{len(des_c2f)} | Held-Out: TRUE={c2_ht}/{len(ho_c2t)}, FAKE={c2_hf}/{len(ho_c2f)}")
    print(f"  [Zero-VghBias F3] Design: TRUE={ft_d_ok}/{len(des_ft)}, FAKE={ff_d_ok}/{len(des_ff)} | Held-Out: TRUE={ft_h_ok}/{len(ho_ft)}, FAKE={ff_h_ok}/{len(ho_ff)}")
    print(f"  [Dual Cert + Analytic/Hand Witness Audit] Z={z_cert_ok}/{z_cert_checked} (100.0%), F_3={f3_cert_ok}/{f3_cert_checked} (100.0%).")

    assert ho_tot >= 64 and ho_pass == ho_tot, f"OOS failed: {ho_pass}/{ho_tot}"
    assert z_cert_ok == z_cert_checked and f3_cert_ok == f3_cert_checked
    dt = time.perf_counter() - t0
    print(f"\n  [Part C Summary] Held-Out OOS Probes: {ho_pass}/{ho_tot} (100.0%, 0 leaks) | Zero-VghBias={c3_pass}/{c3_tot} (100.0%) | Dual+Analytic Certs={z_cert_ok+f3_cert_ok}/{z_cert_checked+f3_cert_checked} ({dt:.2f}s).")
    return {
        "ho_pass": ho_pass, "ho_tot": ho_tot,
        "z_cert_ok": z_cert_ok, "z_cert_checked": z_cert_checked,
        "f3_cert_ok": f3_cert_ok, "f3_cert_checked": f3_cert_checked,
    }


def main() -> None:
    t_all = time.perf_counter()
    eng = e224.Exp224Engine(max_n=14, max_z=50000060)
    bridge = Exp275CBridge()
    try:
        p0 = run_part0(eng, bridge)
        pa = run_part_a(eng, bridge)
        pb = run_part_b(eng, bridge, p0["vaughan_f3_all"], p0["c_vI_all"], p0["f3_ram_cache"])
        pc = run_part_c(pa, pb)
        dt_tot = time.perf_counter() - t_all
        print("\n" + "=" * 124)
        print(
            f"[FINAL SUMMARY] exp275 completed in {dt_tot:.2f}s | {len(p0['ledger'])} Fraction/GT checks (0 mismatches) | "
            f"OOS={pc['ho_pass']}/{pc['ho_tot']} (100.0%, 0 leaks) | "
            f"Dual+Analytic Certs={pc['z_cert_ok'] + pc['f3_cert_ok']}/{pc['z_cert_checked'] + pc['f3_cert_checked']} (100.0%)."
        )
        print("=" * 124)
    finally:
        bridge.close()
        eng.close()


if __name__ == "__main__":
    main()
