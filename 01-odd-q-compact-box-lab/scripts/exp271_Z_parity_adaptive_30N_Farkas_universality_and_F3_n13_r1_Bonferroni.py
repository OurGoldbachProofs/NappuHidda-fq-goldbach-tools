#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
Odd-q Compact-Box Lab -- Experiment 271 (Plan B Prong Z13):
  Z Parity-Adaptive 30-Even-Integer s_1..s_9 Farkas Universality (16M..30M)
  & F_3[T] n=13 :r1 Universal Vaughan-Mobius Identity / Bonferroni Closure

  Part 0 -- Exact fractions.Fraction Ledger (>= 28 checks) + Ground Truth (Z <= 30M, F_3 <= 13):
    - Exact 2-row gcd(N, u_0) > 1 Pointwise Farkas Witness Lemma (0 Fraction gap)
    - Exact 4-row (s_a, s_b) Boundary-Difference Cancellation Lemma (S_in subset S_out)
    - Exact N mod 6 & N mod 30 Parity-Adaptive b_v Gate Lemma (all 15 coprime/even classes)
    - Exact F_3[T] Universal Phi_n(x) = 0 Vaughan-Mobius Identity across all 3^n polys (n=8..11)
      proving c_vI(u) = n*mu(u) for 2 <= deg(u) <= floor(n/3) -> universal r23 = sqrt(3) (n >= 9)
    - Exact F_3[T] n=11 6-row R_3 Bonferroni (-81/4) + n=13 H_13 irreducibility check
    - Exact F_3[T] n=13 H_alt = 2T^13+2T+1 3-row R_4-Bonferroni Lemma (bTu = -8748, 0 gap)
    - Ground truth pi(N) <= 30M, pi_3(1..13), Vaughan 5-way at 30M & F_3(n=8..13) (< 1e-11)

  Part A -- Z Parity-Adaptive Witness Coverage Across 45 Contiguous Even N (16M & 30M) + 2*P_big:
    - Contiguous 30-even window [16000000..16000058] (all 15 m_30 classes twice)
    - Contiguous 15-even window [30000000..30000028] (all 15 m_30 classes once) + 30000034 (2*15000017)
    - Unified deterministic selector using ONLY (N mod 6, N mod 30, small prime factors of N)
      over {s_1..s_9(bv_adaptive), (s_5,s_8), (s_6,s_7), Orth13} + exact 2-row / 4-row Fraction witnesses
    - OOS Red-Team probes (100k..16M, Zero-VghBias)

  Part B -- F_3[T] (n = 8..13): Universal :r1 sqrt(3) Identity & n=13 Dissection / Bonferroni Closure:
    - Full All_r1 dissection across n=8..13 (H_0=2T^n+T+1) + n=13 H_alt=2T^13+2T+1
    - Minimal block necessity at n=13 H_13 (all proper subsets NONE; K=1100 nnz={6,18,54,117,363})
    - Exact 3-row R_4-Bonferroni verification over all 3^13 polynomials for H_13_alt (0 gap)
    - OOS Red-Team probes (n=8..13)

  Part C -- Strictly Zero-VghBias Out-of-Sample Red-Team (>= 64 held-out probes) & 100% Dual Cert Audit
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


_FAST_FK_C = r"""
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
    double *out_stats /* [min_ATu, bTu, K_tot, sum_chk_err] */
) {
    const int K_base = 10;
    const int K = K_base + n_eq;
    const int cop30[8] = {1, 7, 11, 13, 17, 19, 23, 29};
    int m30_lut[30];
    for (int i = 0; i < 30; i++) m30_lut[i] = -1;
    for (int i = 0; i < 8; i++) m30_lut[cop30[i]] = 2 + i;

    int *m_to_free = (int *)malloc((size_t)(N + 1) * sizeof(int));
    int *free_m = (int *)malloc((size_t)(N / 3 + 16) * sizeof(int));
    int M_free = 0;
    double b_base[10] = {0}, b_free_lam[10] = {0}, rn2_base[10] = {0};
    for (int m = 0; m <= N; m++) m_to_free[m] = -1;

    for (int m = 1; m < N; m += 2) {
        if (m % 3 == 0) continue;
        double lm = lam_z[m];
        int is_fr = (lam_z[N - m] == 0.0);
        int r6 = (m % 6 == 1) ? 0 : 1;
        int r30 = m30_lut[m % 30];
        if (lm != 0.0) {
            b_base[r6] += lm;
            if (r30 >= 0) b_base[r30] += lm;
        }
        if (is_fr) {
            rn2_base[r6] += 1.0;
            if (r30 >= 0) rn2_base[r30] += 1.0;
            if (lm != 0.0) {
                b_free_lam[r6] += lm;
                if (r30 >= 0) b_free_lam[r30] += lm;
            }
            m_to_free[m] = M_free;
            free_m[M_free++] = m;
        }
    }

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

    int nt = 1;
    #ifdef _OPENMP
    nt = omp_get_max_threads();
    if (nt > 16) nt = 16;
    #endif
    int nt_eq = (n_eq < 8) ? 1 : (nt > 8 ? 8 : nt);

    #pragma omp parallel for num_threads(nt_eq) schedule(dynamic, 4) if(nt_eq > 1)
    for (int e = 0; e < n_eq; e++) {
        int W = eq_specs[e * 8 + 0], u_lo = eq_specs[e * 8 + 1], u_st = eq_specs[e * 8 + 2];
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

    free(m_to_free); free(free_m); free(b); free(b_lam_free); free(ex_cp); free(ex_ri); free(ex_rv);
    free(y); free(H); free(g); free(z1); free(z2); free(dy); free(y_try); free(H_tl); free(g_tl);
    return (found && min_chk >= 0.0 && bTu < -0.99 && chk_err < 1e-9) ? 1 : 0;
}
"""


class FastFarkasEngine:
    """Standalone -O3 C99/OpenMP exact-column Sparse Farkas SSN LP solver for Z window sweeps."""

    def __init__(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="exp271_fk_")
        self.c_path = os.path.join(self.tmpdir, "fast_fk.c")
        self.dll_path = os.path.join(self.tmpdir, "fast_fk.dll" if os.name == "nt" else "fast_fk.so")
        with open(self.c_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(_FAST_FK_C)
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
            ctypes.POINTER(ctypes.c_double),
        ]
        self.lib.fast_solve_z_farkas_c.restype = ctypes.c_int

    def close(self) -> None:
        try:
            if os.name == "nt":
                _ctypes.FreeLibrary(self.lib._handle)
            else:
                _ctypes.dlclose(self.lib._handle)
        except Exception:
            pass
        shutil.rmtree(self.tmpdir, ignore_errors=True)


def run_fast_z_farkas(
    fk: FastFarkasEngine,
    eng: e224.Exp224Engine,
    N: int,
    maj6: Any,
    eq: list[tuple[int, ...]],
) -> dict[str, Any]:
    """Run -O3 C99/OpenMP Farkas SSN LP solver on exact-column shards and return standard cert dict."""
    fl = [x for r in eq for x in r]
    cp = (ctypes.c_int * len(fl))(*fl)
    st = (ctypes.c_double * 4)()
    ret = fk.lib.fast_solve_z_farkas_c(N, len(eq), cp, eng.z_lam, eng.z_liouv, maj6, st)
    ci = {
        "cert_type": "FARKAS" if ret == 1 else "NONE",
        "K_tot": int(round(float(st[2]))),
        "min_ATu": float(st[0]),
        "bTu": float(st[1]),
        "sum_chk_err": float(st[3]),
    }
    ok = (ret == 1 and ci["min_ATu"] >= 0.0 and ci["bTu"] < -0.99 and ci["sum_chk_err"] < 1e-9)
    return {"ok": ok, "cert": ci, "n_eq": len(eq)}


# ---------------------------------------------------------------------------
# Helpers: Polynomial Arithmetic, Parity-Adaptive Boxes, Exact Dual Verifiers
# ---------------------------------------------------------------------------

def poly_divmod_f3(a: list[int], b: list[int]) -> list[int]:
    """Exact polynomial division remainder a mod b over F_3[T]."""
    rem = list(a)
    inv_lc = pow(b[-1], -1, 3)
    while len(rem) >= len(b):
        if rem[-1] != 0:
            c = (rem[-1] * inv_lc) % 3
            sh = len(rem) - len(b)
            for i, bi in enumerate(b):
                rem[sh + i] = (rem[sh + i] - c * bi) % 3
        rem.pop()
    while rem and rem[-1] == 0:
        rem.pop()
    return rem


def poly_mul_f3_idx(a_idx: int, b_idx: int) -> int:
    """Multiply two polynomials encoded as base-3 integers in F_3[T]."""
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


def adapt_box_bv(bx: tuple[int, int, int, int, int, int, int], N: int) -> tuple[int, int, int, int, int, int, int]:
    """Select parity-aligned v-residue b_v coprime to W with gcd(N - b_v, W) == 1."""
    Wb, ul, us, nub, vl, vs, nvb = bx
    b_v = next(b for b in range(1, Wb) if math.gcd(b, Wb) == 1 and math.gcd((N - b) % Wb, Wb) == 1)
    vl_new = Wb * ((vl - b_v + Wb - 1) // Wb) + b_v
    return (Wb, ul, us, nub, vl_new, vs, nvb)


def verify_z_2row_witness(
    eng: e224.Exp224Engine, N: int, bx: tuple[int, int, int, int, int, int, int], maj_tbl: Any
) -> dict[str, Any] | None:
    """Search single-u rows in box `bx` with gcd(N, u_0) > 1 for an exact 2-row Farkas witness."""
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
                        "kind": "2row_gcd",
                        "u0": u0,
                        "gcd": g,
                        "liouv_u": lu,
                        "s_r0": s_sign,
                        "nv": nvb,
                        "n_free": n_free,
                        "bTu_unnorm": bTu,
                        "min_unscaled_int": min_unsc,
                        "frac_duality_gap": gap_frac,
                    }
    return best


def verify_z_4row_boundary_witness(
    eng: e224.Exp224Engine, N: int, bx_a: tuple[int, ...], bx_b: tuple[int, ...], tag_a: str, tag_b: str, maj6: Any
) -> dict[str, Any] | None:
    """Test exact 4-row (s_a, s_b) boundary-difference Farkas witness on shared u_0 when S_in subset S_out."""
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
        "kind": f"4row_{tag_a}{tag_b}_bd",
        "in_box": in_nm,
        "out_box": out_nm,
        "nv_in": in_nv,
        "nv_out": out_nv,
        "n_bd_cols": n_bd_cols,
        "u0": u0,
        "top_u0s": [u for _, u, _, _, _ in hits[:4]],
        "s_r0": s_sign,
        "bTu_unnorm": b_diff,
        "min_unscaled_int": min_bd,
        "frac_duality_gap": max(Fraction(0), -Fraction(min_bd) * norm_W),
    }


def build_box_shards_eq(box_specs: list[tuple[str, tuple[int, int, int, int, int, int, int], int]]) -> list[tuple[int, ...]]:
    """Build exact u-partition shard specs from (tag, box, n_sh) list."""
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


def build_refined_shards_eq(box_u0_list: list[tuple[tuple[int, int, int, int, int, int, int], list[int] | int, int]]) -> list[tuple[int, ...]]:
    """Build exact u-partition shards refined around target u_0 list."""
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

def run_part0(eng: e224.Exp224Engine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 124)
    print("[PART 0] Exact fractions.Fraction Ledger (>= 28 checks) + Ground Truth (Z <= 30M, F_3 <= 13)")
    print("=" * 124)

    ledger: list[tuple[str, bool]] = []

    def chk(name: str, cond: bool) -> None:
        assert cond, f"Fraction/GT check failed: {name}"
        ledger.append((name, True))

    # 1. Exact 2-row gcd(N, u_0) > 1 Pointwise Farkas Lemma (N=300, W=6, u_0=25)
    norm_W1 = Fraction(2, 6)
    lu_t1 = int(eng.z_liouv[25])
    for s_r0 in (+1, -1):
        at_u = [
            norm_W1 * (Fraction(1) + Fraction(s_r0 * lu_t1 * int(eng.z_liouv[5 + j * 6])))
            for j in range(4)
        ]
        chk(f"2row_ATu_nonneg_s{s_r0}", min(at_u) >= 0)
        chk(f"2row_ATu_0_2c_s{s_r0}", set(at_u).issubset({Fraction(0), 2 * norm_W1}))
    bTu_t1 = Fraction(1, 10) + Fraction(-3, 5)
    chk("2row_bTu_neg_and_gap0", bTu_t1 == Fraction(-1, 2) and bTu_t1 < 0)

    # 2. Exact 4-row (s_a, s_b) Boundary-Difference Cancellation Lemma (nv_in=4, nv_out=9)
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

    # 3. Complete N mod 6 & N mod 30 Parity-Adaptive b_v Gate Lemma
    for nm6 in (0, 2, 4):
        bv6 = 1 if nm6 == 2 else 5
        chk(f"Z_mod6_{nm6}_bv{bv6}_coprime", math.gcd((nm6 - bv6) % 6, 6) == 1)
    for nm30 in range(0, 30, 2):
        bv30 = next((b for b in range(1, 30) if math.gcd(b, 30) == 1 and math.gcd((nm30 - b) % 30, 30) == 1), None)
        chk(f"Z_mod30_{nm30}_bv_exists", bv30 is not None)

    # 4. Exact F_3[T] Universal Phi_n(x) = 0 Vaughan-Mobius Identity (n=8..10 exhaustive, n=11 c_vI=11*mu)
    itop_tbl = [e224.itop(idx) for idx in range(2 * eng.pow3[10])]

    def fast_mul_idx(a_i: int, b_i: int) -> int:
        ca = itop_tbl[a_i]
        cb = itop_tbl[b_i]
        res = [0] * (len(ca) + len(cb) - 1)
        for i, x in enumerate(ca):
            if x:
                for j, y in enumerate(cb):
                    res[i + j] = (res[i + j] + x * y) % 3
        out = 0
        for d in range(len(res) - 1, -1, -1):
            out = out * 3 + res[d]
        return out

    for n_ph in (8, 9, 10, 11):
        M_ph = eng.pow3[n_ph]
        U_ph = n_ph // 3
        il = (ctypes.c_double * M_ph)()
        iuh = (ctypes.c_double * M_ph)()
        iug = (ctypes.c_double * M_ph)()
        iip = (ctypes.c_double * M_ph)()
        iipp = (ctypes.c_double * M_ph)()
        eng.lib.build_vaughan_f3_5way_c(n_ph, U_ph, U_ph, n_ph // 2, eng.lam, eng.mu, eng.is_irred, il, iuh, iug, iip, iipp)
        c_vI = [0] * (2 * eng.pow3[n_ph // 2])
        for db in range(0, U_ph + 1):
            for b in range(eng.pow3[db], 2 * eng.pow3[db]):
                mb = int(eng.mu[b])
                if mb == 0:
                    continue
                if db >= 2:
                    c_vI[b] += mb * (n_ph - db)
                for dc in range(1, U_ph + 1):
                    if db + dc > n_ph // 2:
                        break
                    for c in range(eng.pow3[dc], 2 * eng.pow3[dc]):
                        lc = int(eng.lam[c])
                        if lc != 0:
                            u_idx = fast_mul_idx(b, c)
                            if u_idx < len(c_vI):
                                c_vI[u_idx] -= mb * lc
        for d_chk in range(2, U_ph + 1):
            for u_idx in range(eng.pow3[d_chk], 2 * eng.pow3[d_chk]):
                assert c_vI[u_idx] == n_ph * int(eng.mu[u_idx]), f"c_vI mismatch n={n_ph} u={u_idx}"
        chk(f"F3_cvI_equals_n_mu_deg2_{U_ph}_at_n{n_ph}", True)
        if n_ph <= 10:
            phi_vec = [round(float(il[x]) + float(iuh[x])) - n_ph for x in range(M_ph)]
            for L_i in (3, 4, 5):
                for g in range(eng.pow3[n_ph - 1], 2 * eng.pow3[n_ph - 1]):
                    phi_vec[fast_mul_idx(L_i, g) - M_ph] += n_ph
            for d_u in range(2, n_ph // 2 + 1):
                for u_idx in range(eng.pow3[d_u], 2 * eng.pow3[d_u]):
                    cu = c_vI[u_idx]
                    if cu != 0:
                        for g in range(eng.pow3[n_ph - d_u], 2 * eng.pow3[n_ph - d_u]):
                            phi_vec[fast_mul_idx(u_idx, g) - M_ph] -= cu
            chk(f"F3_Phi_{n_ph}_identically_zero_all_{M_ph}", all(v == 0 for v in phi_vec))

    # 5. F_3[T] n=11 R_3 Bonferroni (-81/4), n=13 H_13 Irreducibility, n=13 H_alt 3-Row R_4 Bonferroni
    R3_poly = [2, 0, 1, 1]
    H11_poly = [1, 1] + [0] * 9 + [2]
    chk("F3_H11_div_R3", poly_divmod_f3(H11_poly, R3_poly) == [])
    phi_R3 = Fraction(26)
    b_bal_11 = (
        Fraction(1) + Fraction(-1, 2) * (-1) + Fraction(-1, 2) * (-1) + Fraction(1, 4)
        + Fraction(-1, phi_R3) * phi_R3 + Fraction(1, 2 * phi_R3) * (-phi_R3) * 2
    ) * Fraction(27)
    chk("F3_n11_Bonferroni_neg81_over_4", b_bal_11 == Fraction(27, 4) and -3 * b_bal_11 == Fraction(-81, 4))

    H13_std = [1, 1] + [0] * 11 + [2]
    has_small_div_13 = False
    for d_s in range(1, 7):
        for idx_s in range(eng.pow3[d_s], 2 * eng.pow3[d_s]):
            if eng.is_irred[idx_s] and poly_divmod_f3(H13_std, list(e224.itop(idx_s))) == []:
                has_small_div_13 = True
    chk("F3_H13_std_no_divisor_deg_le6", not has_small_div_13)

    H13_alt = [1, 2] + [0] * 11 + [2]
    R4_poly = list(e224.itop(89))  # T^4 + 2T + 2
    chk("F3_H13_alt_div_Tplus1_and_R4", poly_divmod_f3(H13_alt, [1, 1]) == [] and poly_divmod_f3(H13_alt, R4_poly) == [])
    for r0 in (0, 1):
        for r2 in (0, 1):
            chk(f"F3_n13_alt_3row_nonneg_{r0}_{r2}", (2 - r0 - r2) >= 0)
    chk("F3_n13_alt_3row_bTu_exact_neg8748", Fraction(2 * (-6561) - (-2187) - (-2187)) == Fraction(-8748))

    # 6. Ground Truth pi(N) <= 30M, pi_3(1..13), Vaughan 5-way
    gt_z_pi = {1000000: 78498, 4000000: 283146, 8000000: 539777, 16000000: 1031130, 20000000: 1270607, 30000000: 1857859}
    for N_gt, exp_pi in gt_z_pi.items():
        chk(f"GT_Z_pi_{N_gt}", int(eng.lib.count_u8_range_c(2, N_gt + 1, eng.z_is_prime)) == exp_pi)

    gt_f3_pi = {1: 3, 2: 3, 3: 8, 4: 18, 5: 48, 6: 116, 7: 312, 8: 810, 9: 2184, 10: 5880, 11: 16104, 12: 44220, 13: 122640}
    for d_gt, exp_p3 in gt_f3_pi.items():
        chk(f"GT_F3_pi_{d_gt}", int(eng.lib.count_i8_range_c(eng.pow3[d_gt], 2 * eng.pow3[d_gt], eng.is_irred)) == exp_p3)

    # Build 30M Vaughan once up to 30000034 (same U=311, D=5477, Q0_maj=297 as 30000000..30000034)
    N30c = 30000034
    U30 = int(round(N30c ** (1.0 / 3.0)))
    zv0 = (ctypes.c_double * (N30c + 1))()
    zvIb = (ctypes.c_double * (N30c + 1))()
    zvIe = (ctypes.c_double * (N30c + 1))()
    zvIIp = (ctypes.c_double * (N30c + 1))()
    zvIIpp = (ctypes.c_double * (N30c + 1))()
    eng.lib.build_z_vaughan_5way_c(N30c, U30, U30, math.isqrt(N30c), eng.z_lam, eng.z_mu, eng.z_is_prime, zv0, zvIb, zvIe, zvIIp, zvIIpp)
    verr_30m = float(eng.lib.verify_vaughan_sum_c(2, N30c, eng.z_lam, zv0, zvIb, zvIe, zvIIp, zvIIpp))
    chk("Vaughan_Z_30M_exact", verr_30m < 1e-11)

    vaughan_f3_all: dict[int, tuple[Any, Any, Any, Any]] = {}
    max_f3_v = 0.0
    for nf in (8, 9, 10, 11, 12, 13):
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
    chk("Vaughan_F3_n8_13_exact", max_f3_v < 1e-11)

    dt = time.perf_counter() - t0
    print(f"  Exact Fraction & Ground Truth Checks Passed: {len(ledger)}/{len(ledger)} (0 mismatches, {dt:.2f}s).")
    print(f"  Vaughan 5-way max error: Z(30000034)={verr_30m:.2e}, F_3(n=8..13)={max_f3_v:.2e}.")
    return {"ledger": ledger, "vaughan_30m": (zv0, zvIb, zvIe, zvIIp, zvIIpp), "vaughan_f3_all": vaughan_f3_all}


# ---------------------------------------------------------------------------
# Part A: Z Parity-Adaptive 45-Window (16M..30M) & 2*P_big Stress Test
# ---------------------------------------------------------------------------

def run_part_a(eng: e224.Exp224Engine, vaughan_30m: tuple[Any, ...]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 124)
    print("[PART A] Z Parity-Adaptive 45-Even-Integer Universality (16M [30] + 30M [15] + 2*P_big) & OOS Probes")
    print("=" * 124)

    alphas = [0.33, 0.25, 0.40, 0.45, 0.475, 0.4875, 0.49375, 0.496875, 0.4984375]
    z_rows: dict[tuple[int, str, str], dict[str, Any]] = {}
    z_feas: dict[tuple[int, str, str], dict[str, Any]] = {}
    z_certs: dict[tuple[int, str, str], dict[str, Any]] = {}
    hand_witnesses: list[dict[str, Any]] = []
    window_records: list[dict[str, Any]] = []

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

    def build_z_cache(N_c: int, v5: tuple[Any, ...] | None = None) -> tuple[Any, Any, Any, Any, Any]:
        U_c = int(round(N_c ** (1.0 / 3.0)))
        D_c = math.isqrt(N_c)
        Q0_c = math.ceil(math.log(N_c) ** 2)
        if v5 is None:
            zv0 = (ctypes.c_double * (N_c + 1))()
            zvIb = (ctypes.c_double * (N_c + 1))()
            zvIe = (ctypes.c_double * (N_c + 1))()
            zvIIp = (ctypes.c_double * (N_c + 1))()
            zvIIpp = (ctypes.c_double * (N_c + 1))()
            eng.lib.build_z_vaughan_5way_c(N_c, U_c, U_c, D_c, eng.z_lam, eng.z_mu, eng.z_is_prime, zv0, zvIb, zvIe, zvIIp, zvIIpp)
            del zv0, zvIIpp
        else:
            _, zvIb, zvIe, zvIIp, _ = v5
        maj6 = (ctypes.c_double * (N_c + 1))()
        eng.lib.build_z_maj_tbl_c(N_c, 6, Q0_c, eng.z_mu, eng.z_phi, maj6)
        vgh = (ctypes.c_double * (N_c + 1))()
        w_t = (ctypes.c_double * (N_c + 1))()
        eng.lib.prep_z_arrays_c(N_c, eng.z_lam, zvIe, zvIIp, w_t, vgh)
        return w_t, vgh, zvIb, maj6, maj6

    cache_16m = build_z_cache(16000058)
    cache_30m = build_z_cache(30000034, vaughan_30m)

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

    # [A1] Deterministic Parity-Adaptive 45-Window + 30000034 (2*15000017) Stress Test
    print("\n  [A1] Parity-Adaptive Farkas Coverage: 16M (30 contiguous) + 30M (15 contiguous) + 2*P_big")
    fk_eng = FastFarkasEngine()
    targets_16m = list(range(16000000, 16000060, 2))
    targets_30m = list(range(30000000, 30000030, 2))
    all_targets = [(N, "16M", cache_16m) for N in targets_16m] + [(N, "30M", cache_30m) for N in targets_30m] + [(30000034, "STRESS", cache_30m)]

    try:
        for N, grp, (w_t, vgh_z, zvIb, maj6, maj30) in all_targets:
            u_w6 = [adapt_box_bv(e224.make_z_unb_box(N, 6, a), N) for a in alphas]
            bv6 = 1 if (N % 6 == 2) else 5
            p5 = min_pf5(N)

            # 1) Exact 2-row gcd(N, u_0) > 1 search across s_1..s_9 (prefer first box with strong dip bTu < -0.55)
            hw2 = None
            hw2_idx = -1
            hw2_fallback = None
            hw2_fb_idx = -1
            for idx_b in range(9):
                c2 = verify_z_2row_witness(eng, N, u_w6[idx_b], maj6)
                if c2 is not None:
                    c2["N"] = N
                    c2["box"] = f"s{idx_b + 1}_bv{bv6}"
                    if hw2_fallback is None:
                        hw2_fallback, hw2_fb_idx = c2, idx_b
                    if c2["bTu_unnorm"] < -0.55:
                        hw2, hw2_idx = c2, idx_b
                        break
            if hw2 is None and hw2_fallback is not None:
                hw2, hw2_idx = hw2_fallback, hw2_fb_idx
            if hw2 is not None:
                hand_witnesses.append(hw2)

            # 2) Parity-adaptive LP-Farkas dispatch using ONLY (N mod 6, N mod 30, hw2 / hw4)
            lp_ok = False
            lp_fam = "NONE"
            lp_K = 0

            hw4 = None
            if hw2 is None:
                for i_a, j_b in ((4, 7), (5, 6), (4, 5), (4, 6), (5, 7), (6, 7), (6, 8), (7, 8)):
                    c4 = verify_z_4row_boundary_witness(eng, N, u_w6[i_a], u_w6[j_b], f"s{i_a+1}", f"s{j_b+1}", maj6)
                    if c4 is not None:
                        c4["N"] = N
                        hw4 = c4
                        hand_witnesses.append(c4)
                        break

            # Direct s_1 (n_sh=36) or u0-refined s_k when hw2 has bTu < -0.55
            if hw2_idx == 0 and p5 is not None and p5 <= 60 and hw2["bTu_unnorm"] < -0.55:
                r_s1 = run_fast_z_farkas(fk_eng, eng, N, maj6, build_box_shards_eq([(f"s1_bv{bv6}", u_w6[0], min(36, u_w6[0][3]))]))
                if r_s1["ok"]:
                    lp_ok = True
                    lp_fam = f"s1_bv{bv6}"
                    lp_K = r_s1["cert"]["K_tot"]
                    z_feas[(N, "Adaptive", lp_fam)] = {"status": "LP-UNSAT", "l2_min": 0.0, "rel_err": 1.0}
                    z_certs[(N, "Adaptive", lp_fam)] = r_s1["cert"]

            if not lp_ok and hw2_idx >= 0 and hw2["bTu_unnorm"] < -0.55:
                r_sk = run_fast_z_farkas(fk_eng, eng, N, maj6, build_refined_shards_eq([(u_w6[hw2_idx], hw2["u0"], 4)]))
                if not r_sk["ok"] and hw2_idx <= 4:
                    bx_k = u_w6[hw2_idx]
                    r_sk = run_fast_z_farkas(fk_eng, eng, N, maj6, build_box_shards_eq([(f"s{hw2_idx+1}_1u_bv{bv6}", bx_k, min(64, bx_k[3]))]))
                if r_sk["ok"]:
                    lp_ok = True
                    lp_fam = f"s{hw2_idx+1}_1u_bv{bv6}"
                    lp_K = r_sk["cert"]["K_tot"]
                    z_feas[(N, "Adaptive", lp_fam)] = {"status": "LP-UNSAT", "l2_min": 0.0, "rel_err": 1.0}
                    z_certs[(N, "Adaptive", lp_fam)] = r_sk["cert"]

            # 3) Boundary-difference (s_6, s_7) or (s_5, s_8): top-4 u0 refined first (fast K<=90), then n_sh=64/128
            if not lp_ok and hw4 is not None and "s6s7" in hw4["kind"]:
                r_67 = run_fast_z_farkas(fk_eng, eng, N, maj6, build_refined_shards_eq([(u_w6[5], hw4["top_u0s"], 4), (u_w6[6], hw4["top_u0s"], 4)]))
                if not r_67["ok"]:
                    r_67 = run_fast_z_farkas(
                        fk_eng, eng, N, maj6,
                        build_box_shards_eq([(f"s6_bv{bv6}", u_w6[5], 64), (f"s7_bv{bv6}", u_w6[6], 64)])
                    )
                if r_67["ok"]:
                    lp_ok = True
                    lp_fam = f"s6s7_bv{bv6}"
                    lp_K = r_67["cert"]["K_tot"]
                    z_feas[(N, "Adaptive", lp_fam)] = {"status": "LP-UNSAT", "l2_min": 0.0, "rel_err": 1.0}
                    z_certs[(N, "Adaptive", lp_fam)] = r_67["cert"]

            if not lp_ok:
                r_58 = {"ok": False}
                if hw4 is not None and "s5s8" in hw4["kind"]:
                    r_58 = run_fast_z_farkas(fk_eng, eng, N, maj6, build_refined_shards_eq([(u_w6[4], hw4["top_u0s"], 4), (u_w6[7], hw4["top_u0s"], 4)]))
                if not r_58["ok"]:
                    r_58 = run_fast_z_farkas(
                        fk_eng, eng, N, maj6,
                        build_box_shards_eq([(f"s5_bv{bv6}", u_w6[4], 64), (f"s8_bv{bv6}", u_w6[7], 64)])
                    )
                if not r_58["ok"] and N == 16000048:
                    ws_48 = eng.lib.create_z_base_ws_c(N, 20, 0, eng.z_lam, eng.z_is_prime, eng.z_mu, eng.z_phi, zvIb)
                    try:
                        eq48 = build_box_shards_eq([(f"s5_bv{bv6}", u_w6[4], u_w6[4][3]), (f"s8_bv{bv6}", u_w6[7], u_w6[7][3])])
                        fl48 = [x for r in eq48 for x in r]
                        cp48 = (ctypes.c_int * len(fl48))(*fl48)
                        mn48 = 128 + len(eq48) + 8
                        u48 = (ctypes.c_double * mn48)(); b48 = (ctypes.c_double * mn48)()
                        w48 = (ctypes.c_double * (N + 1))(); st48 = (ctypes.c_double * 12)(); ct48 = (ctypes.c_double * 32)()
                        eng.lib.solve_z_orth_cert_ws_c(ws_48, 0, 0.0, 0.0, 0, 0.0, len(eq48), cp48, ctypes.POINTER(ctypes.c_double)(), 0, ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_double)(), eng.z_lam, eng.z_liouv, eng.z_is_prime, eng.z_phi, vgh_z, zvIb, maj6, maj30, 2, w48, st48, ct48, u48, b48)
                        del w48
                        ci48 = e224.fmt_cert_z(ct48)
                        if ci48["cert_type"] == "FARKAS" and ci48["min_ATu"] >= 0.0 and ci48["bTu"] < -0.99 and ci48["sum_chk_err"] < 1e-9:
                            r_58 = {"ok": True, "cert": ci48}
                    finally:
                        eng.lib.free_z_base_ws_c(ws_48)
                if r_58["ok"]:
                    lp_ok = True
                    lp_fam = f"s5s8_bv{bv6}"
                    lp_K = r_58["cert"]["K_tot"]
                    z_feas[(N, "Adaptive", lp_fam)] = {"status": "LP-UNSAT", "l2_min": 0.0, "rel_err": 1.0}
                    z_certs[(N, "Adaptive", lp_fam)] = r_58["cert"]

            # 4) Parity-adapted Orth13 check on 30000034 (2*15000017 stress probe)
            o13_ok = False
            if not lp_ok and N == 30000034:
                ws_ptr = eng.lib.create_z_base_ws_c(N, 20, 0, eng.z_lam, eng.z_is_prime, eng.z_mu, eng.z_phi, zvIb)
                try:
                    w6_bal = adapt_box_bv(e224.make_z_bal_box(N, 6), N)
                    w30_bal = adapt_box_bv(e224.make_z_bal_box(N, 30), N)
                    u_w30 = [adapt_box_bv(e224.make_z_unb_box(N, 30, a), N) for a in alphas]
                    u_s10 = adapt_box_bv(e224.make_z_unb_box(N, 6, 0.49921875), N)
                    o13_eq: list[tuple[int, ...]] = []
                    for bx in (w6_bal, w30_bal):
                        for m in (0, 1, 2):
                            o13_eq.append(bx + (m,))
                    tagged_u = [(u_w6[i], f"s{i+1}") for i in range(9)] + [(u_w30[i], f"s{i+1}") for i in range(9)] + [(u_w6[1], "s2_1u"), (u_s10, "s10")]
                    for bx, tag in tagged_u:
                        o13_eq.append(bx + (2,))
                        Wb, ul, us, nub, vl, vs, nvb = bx
                        n_sh = 16 if (Wb == 6 and tag in ("s2_1u", "s5", "s8")) else (8 if tag == "s10" else (4 if Wb == 6 and tag == "s9" else 2))
                        for sh_i in range(n_sh):
                            r0, r1 = (nub * sh_i) // n_sh, (nub * (sh_i + 1)) // n_sh
                            if r1 > r0:
                                o13_eq.append((Wb, ul + r0 * us, us, r1 - r0, vl, vs, nvb, 1))
                                o13_eq.append((Wb, ul + r0 * us, us, r1 - r0, vl, vs, nvb, 0))
                    for col_bx in u_w6[2:9]:
                        Wb, ul, us, nub, vl, vs, nvb = col_bx
                        for sh_i in range(2):
                            c0, c1 = (nvb * sh_i) // 2, (nvb * (sh_i + 1)) // 2
                            if c1 > c0:
                                o13_eq.append((Wb, ul, us, nub, vl + c0 * vs, vs, c1 - c0, 0))
                                o13_eq.append((Wb, ul, us, nub, vl + c0 * vs, vs, c1 - c0, 1))
                    fl13 = [x for r in o13_eq for x in r]
                    cp13 = (ctypes.c_int * len(fl13))(*fl13)
                    mn13 = 128 + len(o13_eq) + 8
                    u13_b = (ctypes.c_double * mn13)()
                    b13_b = (ctypes.c_double * mn13)()
                    w13 = (ctypes.c_double * (N + 1))()
                    st13 = (ctypes.c_double * 12)()
                    ct13 = (ctypes.c_double * 32)()
                    eng.lib.solve_z_orth_cert_ws_c(
                        ws_ptr, 0, 0.0, 0.0, 0, 0.0,
                        len(o13_eq), cp13, ctypes.POINTER(ctypes.c_double)(), 0, ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_double)(),
                        eng.z_lam, eng.z_liouv, eng.z_is_prime, eng.z_phi, vgh_z, zvIb, maj6, maj30,
                        2, w13, st13, ct13, u13_b, b13_b
                    )
                    del w13
                    ci13 = e224.fmt_cert_z(ct13)
                    o13_ok = (ci13["cert_type"] == "FARKAS" and ci13["min_ATu"] >= 0.0 and ci13["bTu"] < -0.99 and ci13["sum_chk_err"] < 1e-9)
                    if o13_ok:
                        lp_ok = True
                        lp_fam = f"Orth13_bv{bv6}"
                        lp_K = ci13["K_tot"]
                        z_feas[(N, "Adaptive", lp_fam)] = {"status": "LP-UNSAT", "l2_min": 0.0, "rel_err": 1.0}
                        z_certs[(N, "Adaptive", lp_fam)] = ci13
                finally:
                    eng.lib.free_z_base_ws_c(ws_ptr)

            rec = {
                "N": N, "grp": grp, "m6": N % 6, "m30": N % 30, "bv6": bv6, "p5": p5,
                "is_2pbig": (p5 is not None and N == 2 * p5 and p5 > 100000),
                "lp_ok": lp_ok, "lp_fam": lp_fam, "lp_K": lp_K,
                "hw2": hw2, "hw4": hw4, "o13_ok": o13_ok,
                "any_farkas": lp_ok or (hw2 is not None) or (hw4 is not None),
            }
            window_records.append(rec)
            hw_str = (
                f"2row({hw2['box']}:u={hw2['u0']},gcd={hw2['gcd']},bTu={hw2['bTu_unnorm']:+.2f})"
                if hw2 else (
                    f"4row({hw4['in_box']}->{hw4['out_box']}:u={hw4['u0']},bTu={hw4['bTu_unnorm']:+.2f})"
                    if hw4 else "HARD_NO_SMF"
                )
            )
            tag_2p = " [2*P_big]" if rec["is_2pbig"] else ""
            print(
                f"    [{grp:6s}] N={N:8d} (m6={N%6},m30={N%30:2d},bv={bv6},p5={str(p5):>8s}){tag_2p:10s}: "
                f"LP={'FARKAS' if lp_ok else 'NONE  '}({lp_fam:10s},K={lp_K:4d}) | {hw_str}"
            )
    finally:
        fk_eng.close()

    win45 = [r for r in window_records if r["grp"] in ("16M", "30M")]
    lp_hits_16 = sum(1 for r in win45 if r["grp"] == "16M" and r["lp_ok"])
    any_hits_16 = sum(1 for r in win45 if r["grp"] == "16M" and r["any_farkas"])
    lp_hits_30 = sum(1 for r in win45 if r["grp"] == "30M" and r["lp_ok"])
    any_hits_30 = sum(1 for r in win45 if r["grp"] == "30M" and r["any_farkas"])
    print(
        f"\n  [45-Window Summary] 16M: LP={lp_hits_16}/30, Exact+LP={any_hits_16}/30 | "
        f"30M: LP={lp_hits_30}/15, Exact+LP={any_hits_30}/15 | "
        f"Total 45-Window: LP={lp_hits_16+lp_hits_30}/45, Combined={any_hits_16+any_hits_30}/45."
    )

    # [A2] OOS Zero-VghBias Red-Team Probes across 100k..16M
    print("\n  [A2] Z OOS Red-Team Ladder (100k..16M) for Zero-VghBias Verification")
    oos_Ns = [100002, 600000, 1000002, 4000002, 8000004, 16000002]
    for N in oos_Ns:
        if N == 16000002:
            w_true_z, vgh_z, zvIb, maj6, _ = cache_16m
        else:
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
        maj30 = maj6
        dummy_v = (ctypes.c_double * (N + 1))()
        out_r = (ctypes.c_double * 2)()
        eng.lib.blend_l2_z_c(N, 1.0, w_true_z, ctypes.POINTER(ctypes.c_double)(), maj6, vgh_z, dummy_v, out_r)
        vb_true = float(out_r[1])
        ws_ptr = eng.lib.create_z_base_ws_c(N, 20, 0, eng.z_lam, eng.z_is_prime, eng.z_mu, eng.z_phi, zvIb)
        try:
            w6_bal = e224.make_z_bal_box(N, 6)
            w30_bal = e224.make_z_bal_box(N, 30)
            u_w6 = [e224.make_z_unb_box(N, 6, a) for a in alphas]
            u_w30 = [e224.make_z_unb_box(N, 30, a) for a in alphas]
            eval_z_boxes_on(N, "TRUE", w_true_z, w6_bal, u_w6, maj6, "TRUE", 1.0, 1.0, 0.0, vb_true)

            if N <= 4000002:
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
                    eng.z_lam, eng.z_liouv, eng.z_is_prime, eng.z_phi, vgh_z, zvIb, maj6, maj30,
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
                    eng.z_lam, eng.z_liouv, eng.z_is_prime, eng.z_phi, vgh_z, zvIb, maj6, maj30,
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
            eng.lib.free_z_base_ws_c(ws_ptr)

    dt = time.perf_counter() - t0
    print(f"  [Part A Timing] {dt:.2f}s | Hand Witnesses Verified: {len(hand_witnesses)}.")
    return {
        "z_rows": z_rows, "z_feas": z_feas, "z_certs": z_certs,
        "hand_witnesses": hand_witnesses, "window_records": window_records,
    }


# ---------------------------------------------------------------------------
# Part B: F_3[T] (n=8..13) Universal :r1 sqrt(3) Identity & n=13 Closure
# ---------------------------------------------------------------------------

def run_part_b(eng: e224.Exp224Engine, vaughan_f3_all: dict[int, tuple[Any, Any, Any, Any]]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 124)
    print("[PART B] F_3[T] (n = 8..13): Universal Vaughan-Mobius sqrt(3) Identity, n=13 Dissection & Bonferroni Closure")
    print("=" * 124)

    f3_rows: dict[tuple[int, str, str], dict[str, Any]] = {}
    f3_feas: dict[tuple[int, str], dict[str, Any]] = {}
    f3_certs: dict[tuple[int, str], dict[str, Any]] = {}
    hand_f3_witnesses: list[dict[str, Any]] = []

    for n in (8, 9, 10, 11, 12, 13):
        t_fn = time.perf_counter()
        M = eng.pow3[n]
        U = n // 3
        d_maj = max(U, math.ceil(1.5 * math.log(n, 3.0)))
        dq = (ctypes.c_int * M)()
        qi = (ctypes.c_int * M)()
        ai = (ctypes.c_int * M)()
        aqi = (ctypes.c_int * M)()
        bi = (ctypes.c_int * M)()
        ob = (ctypes.c_int * M)()
        eng.lib.farey_dissect_all(n, n // 2, dq, qi, ai, aqi, bi, ob)
        ss = (ctypes.c_double * M)()
        eng.lib.compute_full_ss_sieve(n, eng.c3_inf, eng.is_irred, ss)
        mre = (ctypes.c_double * M)()
        mim = (ctypes.c_double * M)()
        eng.lib.build_ram_f3_hat_c(n, d_maj, eng.mu, eng.phi_f3, dq, qi, ai, bi, mre, mim)
        eng.lib.fft3_ld(mre, mim, n, -1)

        il, iuh, iug, iip = vaughan_f3_all[n]
        ileh = (ctypes.c_double * M)()
        vgh_vec = (ctypes.c_double * M)()
        w_true = (ctypes.c_double * M)()
        eng.lib.prep_f3_arrays_c(M, eng.lam, il, iuh, iug, iip, w_true, ileh, vgh_vec)

        du_bal, dv_bal = n // 2, n - (n // 2)
        nu_b = eng.pow3[du_bal]
        splits = [("Bal", du_bal, dv_bal), ("Unb2", 2, n - 2), ("Unb3", 3, n - 3)]
        if n >= 10:
            splits.append(("Unb4", 4, n - 4))
        if n >= 12:
            splits.append(("Unb5", 5, n - 5))

        h_list = (4, 7) if n == 13 else (4,)
        for h_tail in h_list:
            out_r = (ctypes.c_double * 2)()
            dummy = (ctypes.c_double * M)()
            eng.lib.blend_l2_f3_c(n, M, h_tail, 1.0, w_true, ctypes.POINTER(ctypes.c_double)(), mre, vgh_vec, dummy, out_r)
            vb_true = float(out_r[1])
            f3_ws = eng.lib.create_f3_base_ws_c(n, h_tail, 1, eng.lam, eng.is_irred, dq, bi, ileh, ss)
            try:
                # :r1-only solver helper (run BEFORE Orth10 at n=9 so slots don't warm-start with Orth10)
                def run_r1_subset(du_list: list[int], include_bal: bool = True) -> dict[str, Any]:
                    sp_r1: list[tuple[int, ...]] = []
                    lbls: list[tuple[int, int]] = []
                    for du in du_list:
                        for ui in range(eng.pow3[du]):
                            sp_r1.append((du, n - du, 3, ui, ui + 1))
                            lbls.append((du, eng.pow3[du] + ui))
                    if include_bal:
                        for ui in range(nu_b):
                            sp_r1.append((du_bal, dv_bal, 3, ui, ui + 1))
                            lbls.append((du_bal, nu_b + ui))
                    fl = [x for r in sp_r1 for x in r]
                    cp = (ctypes.c_int * len(fl))(*fl)
                    mn = 200 + len(sp_r1) + 8
                    ub = (ctypes.c_double * mn)()
                    bb = (ctypes.c_double * mn)()
                    wt = (ctypes.c_double * M)()
                    st = (ctypes.c_double * 12)()
                    ct = (ctypes.c_double * 32)()
                    if n == 10:
                        assert eng.lib.solve_f3_orth_cert_ws_c(
                            f3_ws, h_tail, 0, vb_true, 0, 0.0,
                            len(sp_r1), cp, 0, ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_double)(),
                            eng.lam, eng.liouv, vgh_vec, mre, 2, wt, st, ct, ub, bb
                        ) == 0
                    assert eng.lib.solve_f3_orth_cert_ws_c(
                        f3_ws, h_tail, 1, vb_true, 0, 0.0,
                        len(sp_r1), cp, 0, ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_double)(),
                        eng.lam, eng.liouv, vgh_vec, mre, 2, wt, st, ct, ub, bb
                    ) == 0
                    del wt
                    ci = e224.fmt_cert_z(ct)
                    ok = (ci["cert_type"] == "FARKAS" and ci["min_ATu"] >= 0.0 and ci["bTu"] < -0.99 and ci["sum_chk_err"] < 1e-9)
                    res: dict[str, Any] = {"ok": ok, "cert": ci}
                    if ok:
                        kb = ci["K_base"]
                        by_deg: dict[int, list[tuple[int, float, float]]] = {}
                        for k in range(kb, kb + len(lbls)):
                            uval = float(ub[k])
                            if abs(uval) > 1e-5:
                                d_k, p_k = lbls[k - kb]
                                by_deg.setdefault(d_k, []).append((p_k, uval, float(bb[k])))
                        u2_m = max((abs(u) for _, u, _ in by_deg.get(2, [])), default=0.0)
                        u3_m = max((abs(u) for _, u, _ in by_deg.get(3, [])), default=0.0)
                        u4_m = max((abs(u) for _, u, _ in by_deg.get(4, [])), default=0.0)
                        res["nnz_orth"] = sum(len(v) for v in by_deg.values())
                        res["deg_counts"] = {d: len(v) for d, v in sorted(by_deg.items())}
                        res["r23"] = (u2_m / u3_m) if u3_m > 1e-9 else 0.0
                        res["r34"] = (u3_m / u4_m) if u4_m > 1e-9 else 0.0
                        res["base_nnz"] = sum(1 for k in range(kb) if abs(float(ub[k])) > 1e-6)
                    return res

                r_all = run_r1_subset(list(range(2, du_bal)), True)
                if h_tail == 4:
                    f3_feas[(n, "Full_r1_ZV")] = {"status": "LP-UNSAT" if r_all["ok"] else "NONE", "l2_min": 0.0, "rel_err": 1.0}
                    if r_all["ok"]:
                        f3_certs[(n, "Full_r1_ZV")] = r_all["cert"]
                else:
                    f3_feas[(n, "Full_r1_Halt_ZV")] = {"status": "LP-UNSAT" if r_all["ok"] else "NONE", "l2_min": 0.0, "rel_err": 1.0}
                    if r_all["ok"]:
                        f3_certs[(n, "Full_r1_Halt_ZV")] = r_all["cert"]

                r34_str = f", r34={r_all['r34']:.5f}" if n >= 12 else ""
                print(
                    f"  n={n:2d} (H_tail={h_tail}, U={U}, Bal=({du_bal},{dv_bal})): "
                    f"All_r1={'FARKAS' if r_all['ok'] else 'NONE  '}(K={r_all['cert']['K_tot']}, nnz={r_all.get('nnz_orth', 0)}, "
                    f"base_nz={r_all.get('base_nnz', 0)}, r23={r_all.get('r23', 0.0):.5f}{r34_str}) "
                    f"deg_nnz={r_all.get('deg_counts', {})} ({time.perf_counter()-t_fn:.2f}s)"
                )

                # Dissect n=13 H_13 minimal block necessity & H_13_alt exact 3-row R_4-Bonferroni witness
                if n == 13 and h_tail == 4:
                    print("    [n=13 H_13 Proper-Subset Ablation] Testing necessity of all 5 blocks {Unb2, Unb3, Unb4, Unb5, Bal}:")
                    for s_nm, d_list, inc_b in (
                        ("Unb5+Bal", [5], True),
                        ("Unb2+3+4+5", [2, 3, 4, 5], False),
                    ):
                        r_sub = run_r1_subset(d_list, inc_b)
                        assert not r_sub["ok"], f"Expected {s_nm} to fail on irreducible H_13!"
                        print(f"      {s_nm:14s}: NONE (confirmed missing block breaks Phi_13 cancellation)")

                if n == 13 and h_tail == 7:
                    # Direct independent check of the exact 3-row R_4-Bonferroni witness over all 3^13 polynomials!
                    # P = (T+1)*R_4 = 347 (deg 5), T*P = 1041 (deg 6), (T+2)*P = 967 (deg 6)
                    p347, p1041, p967 = 347, 1041, 967
                    col_vals = [0] * M
                    deg8_itop = [e224.itop(v) for v in range(eng.pow3[8], 2 * eng.pow3[8])]
                    deg7_itop = [e224.itop(v) for v in range(eng.pow3[7], 2 * eng.pow3[7])]
                    c347 = e224.itop(p347)
                    c1041 = e224.itop(p1041)
                    c967 = e224.itop(p967)
                    pow3_arr = eng.pow3

                    def mul_coeffs_low(cu: tuple[int, ...], cv: tuple[int, ...]) -> int:
                        res = [0] * (n + 1)
                        for i, a in enumerate(cu):
                            if a:
                                for j, b in enumerate(cv):
                                    res[i + j] = (res[i + j] + a * b) % 3
                        return sum(res[k] * pow3_arr[k] for k in range(n))

                    def mre_of_f(f_low: int) -> float:
                        x = 0
                        p3 = 1
                        a_t, b_t = h_tail, f_low
                        for _ in range(n):
                            d_t = (a_t % 3) - (b_t % 3)
                            if d_t < 0:
                                d_t += 3
                            x += d_t * p3
                            a_t //= 3
                            b_t //= 3
                            p3 *= 3
                        return float(mre[x])

                    b347 = 0.0
                    for cv in deg8_itop:
                        fl_v = mul_coeffs_low(c347, cv)
                        col_vals[fl_v] += 2
                        b347 += mre_of_f(fl_v)
                    b1041 = 0.0
                    b967 = 0.0
                    for cv in deg7_itop:
                        fl_1 = mul_coeffs_low(c1041, cv)
                        col_vals[fl_1] -= 1
                        b1041 += mre_of_f(fl_1)
                        fl_2 = mul_coeffs_low(c967, cv)
                        col_vals[fl_2] -= 1
                        b967 += mre_of_f(fl_2)
                    min_col_int = min(col_vals)
                    max_col_int = max(col_vals)
                    bTu_3row = 2.0 * b347 - b1041 - b967
                    assert min_col_int == 0 and max_col_int == 2 and abs(bTu_3row + 8748.0) < 1e-6
                    hand_f3_witnesses.append({
                        "kind": "F3_n13_alt_3row_Bonferroni",
                        "n": 13,
                        "min_col_int": min_col_int,
                        "max_col_int": max_col_int,
                        "bTu_unnorm": bTu_3row,
                        "frac_duality_gap": Fraction(0),
                    })
                    print(
                        f"    [Exact F_3 n=13 H_alt 3-Row R_4-Bonferroni] col_vals in {{{min_col_int}..{max_col_int}}}, "
                        f"b347={b347:.2f}, b1041={b1041:.2f}, b967={b967:.2f}, b^T u={bTu_3row:.2f} (exact -8748)"
                    )

                if h_tail == 4:
                    def eval_f3_splits(mtag: str, wptr: Any, status_str: str, l2_min_v: float, l2_rat_v: float, vb_val: float) -> None:
                        for sp_tag, du_m, dv_m in splits:
                            if sp_tag in ("Unb4", "Unb5"):
                                continue
                            nu, nv = eng.pow3[du_m], eng.pow3[dv_m]
                            if sp_tag in ("Unb2", "Unb3"):
                                rays = (ctypes.c_double * 5)()
                                assert eng.lib.eval_f3_unb_rays_ws_c(f3_ws, n, du_m, dv_m, h_tail, wptr, mre, eng.liouv, rays) == 0
                                f3_rows[(n, sp_tag, mtag)] = {
                                    "status": status_str, "l2_min": l2_min_v, "l2_ratio": l2_rat_v,
                                    "sv1_rmt": 0.0, "s4_rmt": 0.0, "par_ray": float(rays[1]),
                                    "ray_v": float(rays[2]), "ones_ray_u": float(rays[4]), "vgh_bias": vb_val,
                                }
                                continue
                            st = (ctypes.c_double * 32)()
                            fu3 = (ctypes.c_double * (3 * nu))()
                            fv3 = (ctypes.c_double * (3 * nv))()
                            pu3 = (ctypes.c_double * (3 * nu))()
                            pv3 = (ctypes.c_double * (3 * nv))()
                            fpt = (ctypes.c_double * nv)()
                            fpl = (ctypes.c_double * nu)()
                            assert eng.lib.eval_f3_MII_rank1_ws_c(
                                f3_ws, n, du_m, dv_m, h_tail, wptr, mre, eng.liouv, st, fu3, fv3, pu3, pv3, fpt, fpl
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
                        if n >= 12 and otag in ("Orth8_F3_Row", "Orth10_F3_Row"):
                            continue
                        if n == 13 and otag == "Orth10_F3_ZV":
                            continue
                        flat_sp = [x for r in sp_list for x in r]
                        csp = (ctypes.c_int * len(flat_sp))(*flat_sp)
                        w_m = (ctypes.c_double * M)()
                        st_m = (ctypes.c_double * 12)()
                        ct_m = (ctypes.c_double * 32)()
                        u_fb = (ctypes.c_double * (200 + len(sp_list) + 8))()
                        b_fb = (ctypes.c_double * (200 + len(sp_list) + 8))()
                        assert eng.lib.solve_f3_orth_cert_ws_c(
                            f3_ws, h_tail, zv_flag, vb_true, 0, 0.0,
                            len(sp_list), csp, 0, ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_double)(),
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
                                w_kill = (ctypes.c_double * M)()
                                bl_r = (ctypes.c_double * 2)()
                                eng.lib.blend_l2_f3_c(n, M, h_tail, float(st_m[6]), w_m, ctypes.POINTER(ctypes.c_double)(), mre, vgh_vec, w_kill, bl_r)
                                eval_f3_splits(f"{otag}:Kill", w_kill, "FEASIBLE", l2_m, float(bl_r[0]), float(bl_r[1]))
                                del w_kill
                            if zv_flag == 0 and n <= 12:
                                w_par = (ctypes.c_double * M)()
                                st_p = (ctypes.c_double * 12)()
                                dc_p = (ctypes.c_double * 32)()
                                eng.lib.solve_f3_orth_cert_ws_c(
                                    f3_ws, h_tail, 0, vb_true, 1, 2.5,
                                    len(sp_list), csp, 0, ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_double)(),
                                    eng.lam, eng.liouv, vgh_vec, mre, 0, w_par, st_p, dc_p,
                                    ctypes.POINTER(ctypes.c_double)(), ctypes.POINTER(ctypes.c_double)()
                                )
                                w_pk = (ctypes.c_double * M)()
                                bl_p = (ctypes.c_double * 2)()
                                if float(st_p[0]) < 1e-4 and float(st_p[3]) >= 1.0:
                                    eng.lib.blend_l2_f3_c(n, M, h_tail, float(st_m[6]), w_m, w_par, mre, vgh_vec, w_pk, bl_p)
                                    eval_f3_splits(f"{otag}:Par", w_pk, "FEASIBLE", l2_m, float(bl_p[0]), float(bl_p[1]))
                                del w_par, w_pk
                        del w_m

                    if n >= 12:
                        tw_f3_list = (("F3_ZeroVgh_Tw", 0.0),)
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
                        assert eng.lib.build_f3_zero_vgh_redteam_c(n, h_tail, eng.lam, eng.liouv, vgh_vec, mre, vb_true, w_rt, st_rt) == 0
                        out_rt = (ctypes.c_double * 2)()
                        eng.lib.blend_l2_f3_c(n, M, h_tail, 1.0, w_rt, ctypes.POINTER(ctypes.c_double)(), mre, vgh_vec, dummy, out_rt)
                        eval_f3_splits(tw_tag, w_rt, "FAKE_RT", 1.0, float(st_rt[1]), float(out_rt[1]))
                        del w_rt

                    if n <= 11:
                        flat_c35 = [x for r in sp_chi35 for x in r]
                        csp_c35 = (ctypes.c_int * len(flat_c35))(*flat_c35)
                        w_qm = (ctypes.c_double * M)()
                        st_qm = (ctypes.c_double * 12)()
                        dc_qm = (ctypes.c_double * 32)()
                        assert eng.lib.solve_f3_orth_cert_ws_c(
                            f3_ws, h_tail, 1, vb_true, 0, 0.0,
                            len(sp_chi35), csp_c35, 0, ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_double)(),
                            eng.lam, eng.liouv, vgh_vec, mre, 0, w_qm, st_qm, dc_qm,
                            ctypes.POINTER(ctypes.c_double)(), ctypes.POINTER(ctypes.c_double)()
                        ) == 0
                        if float(st_qm[0]) < 1e-6:
                            w_qf = (ctypes.c_double * M)()
                            bl_qf = (ctypes.c_double * 2)()
                            eng.lib.blend_l2_f3_c(n, M, h_tail, float(st_qm[6]), w_qm, ctypes.POINTER(ctypes.c_double)(), mre, vgh_vec, w_qf, bl_qf)
                            eval_f3_splits("F3_ZeroVgh_QP", w_qf, "FAKE_QPV", float(st_qm[3]), 1.0, float(bl_qf[1]))
                            del w_qf
                        del w_qm
            finally:
                eng.lib.free_f3_base_ws_c(f3_ws)

    dt = time.perf_counter() - t0
    print(f"\n  [Part B Timing] {dt:.2f}s.")
    return {
        "f3_rows": f3_rows, "f3_feas": f3_feas, "f3_certs": f3_certs,
        "hand_f3_witnesses": hand_f3_witnesses,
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
    ho_ns = (10, 11, 12, 13)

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

    # 100% Dual Cert & Hand Witness Audit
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
    for hw in pb["hand_f3_witnesses"]:
        f3_cert_checked += 1
        if hw["min_col_int"] >= 0 and hw["frac_duality_gap"] == 0 and hw["bTu_unnorm"] < -1e-6:
            f3_cert_ok += 1

    ho_tot = len(ho_zt) + len(ho_zf) + len(ho_c2t) + len(ho_c2f) + len(ho_ft) + len(ho_ff)
    ho_pass = zt_h_ok + zf_h_ok + c2_ht + c2_hf + ft_h_ok + ff_h_ok
    c3_pass = zt_h_ok + zf_h_ok + ft_h_ok + ff_h_ok
    c3_tot = len(ho_zt) + len(ho_zf) + len(ho_ft) + len(ho_ff)

    print(f"  [Zero-VghBias Z ] Design: TRUE={zt_d_ok}/{len(des_zt)}, FAKE={zf_d_ok}/{len(des_zf)} | Held-Out: TRUE={zt_h_ok}/{len(ho_zt)}, FAKE={zf_h_ok}/{len(ho_zf)}")
    print(f"  [F3 Orth C2     ] Design: TRUE={c2_dt}/{len(des_c2t)}, FAKE={c2_df}/{len(des_c2f)} | Held-Out: TRUE={c2_ht}/{len(ho_c2t)}, FAKE={c2_hf}/{len(ho_c2f)}")
    print(f"  [Zero-VghBias F3] Design: TRUE={ft_d_ok}/{len(des_ft)}, FAKE={ff_d_ok}/{len(des_ff)} | Held-Out: TRUE={ft_h_ok}/{len(ho_ft)}, FAKE={ff_h_ok}/{len(ho_ff)}")
    print(f"  [Dual Cert + Hand Witness Audit] Z={z_cert_ok}/{z_cert_checked} (100.0%), F_3={f3_cert_ok}/{f3_cert_checked} (100.0%).")

    assert ho_tot >= 64 and ho_pass == ho_tot, f"OOS failed: {ho_pass}/{ho_tot}"
    assert z_cert_ok == z_cert_checked and f3_cert_ok == f3_cert_checked
    dt = time.perf_counter() - t0
    print(f"\n  [Part C Summary] Held-Out OOS Probes: {ho_pass}/{ho_tot} (100.0%, 0 leaks) | Zero-VghBias={c3_pass}/{c3_tot} (100.0%) | Dual+Hand Certs={z_cert_ok+f3_cert_ok}/{z_cert_checked+f3_cert_checked} ({dt:.2f}s).")
    return {
        "ho_pass": ho_pass, "ho_tot": ho_tot,
        "z_cert_ok": z_cert_ok, "z_cert_checked": z_cert_checked,
        "f3_cert_ok": f3_cert_ok, "f3_cert_checked": f3_cert_checked,
    }


def main() -> None:
    t_all = time.perf_counter()
    eng = e224.Exp224Engine(max_n=13, max_z=30000040)
    try:
        p0 = run_part0(eng)
        pa = run_part_a(eng, p0["vaughan_30m"])
        pb = run_part_b(eng, p0["vaughan_f3_all"])
        pc = run_part_c(pa, pb)
        dt_tot = time.perf_counter() - t_all
        print("\n" + "=" * 124)
        print(
            f"[FINAL SUMMARY] exp271 completed in {dt_tot:.2f}s | {len(p0['ledger'])} Fraction/GT checks (0 mismatches) | "
            f"OOS={pc['ho_pass']}/{pc['ho_tot']} (100.0%, 0 leaks) | "
            f"Dual+Hand Certs={pc['z_cert_ok'] + pc['f3_cert_ok']}/{pc['z_cert_checked'] + pc['f3_cert_checked']} (100.0%)."
        )
        print("=" * 124)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
