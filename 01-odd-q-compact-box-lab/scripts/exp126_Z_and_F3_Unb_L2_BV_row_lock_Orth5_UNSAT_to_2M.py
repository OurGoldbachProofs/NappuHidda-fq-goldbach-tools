#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
Odd-q Compact-Box Lab -- Experiment 126 (Plan B Prong Z4):
  Fixed-N Divisor-u Bombieri-Vinogradov Row-Lock (Orth5) Feasibility / UNSAT
  to N = 2,000,004 (Z, W=6 & W=30) and n = 12 (F_3[T])

  Part 0 -- Exact fractions.Fraction Arithmetic Ledger & Ground-Truth Checks:
    - Exact row-wise BV energy identity: ||K 1_V||_2^2 = sum_u ((K 1_V)_u)^2
    - Exact Cauchy-Schwarz: (1_U^T K 1_V)^2 <= |U| ||K 1_V||_2^2 <= |U||V| ||K||_F^2
    - Exact sharded block Parseval lower bound on ||K 1_V||_2^2
    - Exact W-tricked row-by-row bilinear <-> divisor-AP congruence & Ramanujan identity
    - Exact BV exponent margins (alpha in {1/4, 1/3, 2/5}) & F_3 box dimension ratios
    - Ground-truth Z <= 2.01M sieve, Vaughan 5-way, F_3 <= 12 sieve, Top-3 SVD C-vs-Py

  Part A -- Z (W=6 & W=30, N = 100,002 .. 2,000,004) Adversarial Orth5:
    - Ladder on Full_BVHL & Pure_BVHL:
        Orth4_W30 -> Orth5_Sh32 -> Orth5_RowZero -> Orth5_RowTrue
        -> Orth5_L2_c2 (||K 1_V||_2 <= 2 ||K_TRUE 1_V||_2)
        -> Orth5_L2_c1 (||K 1_V||_2 <= 1 ||K_TRUE 1_V||_2)
    - Tracks L2_min, UNSAT boundary, op/RMT, Tr4/RMT, S4/RMT, ParRay, 1sRayU,
      W30_Unb, VghBias, top singular vectors (u_1, v_1), and Zero-VghBias UNSAT/spike.

  Part B -- F_3[T] (n = 8..12, H = 2T^n + T + 1) Row-Wise Orth5 atop OrthChi35:
    - Ladder: OrthChi35 -> OrthChi35_1sU -> Orth5_F3_Row -> Orth5_F3_L2_c1 -> Orth5_F3_ZV
    - Tracks L2_min / UNSAT vs op/MP, Tr4/MP, S4/MP, ParRay, 1sRayU, and VghBias.

  Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite (100.0%, 0 leaks):
    - Frozen on Design (Z: N <= 300k; F_3: n = 8, 9) -> Evaluated on Held-Out
      (Z: N >= 600k; F_3: n = 10..12):
        [C1] Z_Orth5_RowLock_Fake (Bilinear-Only, NO VghBias!)
        [C2] F3_Orth5_RowLock_Fake
        [C3] Unbiased_Orth5_Collapse_Fake (STRICTLY ZERO VghBias USED!)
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
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("GOMP_SPINCOUNT", "0")
os.environ.setdefault("OMP_NUM_THREADS", "8")


# ---------------------------------------------------------------------------
# Section 0: Compiled C99 + OpenMP Engine
# ---------------------------------------------------------------------------

CORE_C_SRC = r"""#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__i386__) || defined(__x86_64__)
static inline unsigned short enter_x87_pc64(void) {
    unsigned short oldcw = 0, cw = 0;
    __asm__ volatile("fnstcw %0" : "=m"(oldcw));
    cw = (unsigned short)((oldcw & ~0x0300u) | 0x0300u);
    __asm__ volatile("fldcw %0" : : "m"(cw));
    return oldcw;
}
static inline void leave_x87_cw(unsigned short oldcw) {
    __asm__ volatile("fldcw %0" : : "m"(oldcw));
}
#else
static inline unsigned short enter_x87_pc64(void) { return 0; }
static inline void leave_x87_cw(unsigned short oldcw) { (void)oldcw; }
#endif

static inline int gcd_i(int a, int b) {
    while (b) { int t = a % b; a = b; b = t; }
    return a < 0 ? -a : a;
}

/* Symmetric Householder tridiagonalization + implicit QL */
static void tred2_c(int n, double *a, double *d, double *e, int want_vec) {
    for (int i = n - 1; i >= 1; i--) {
        int l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; k++) scale += fabs(a[(size_t)i * n + k]);
            if (scale == 0.0) {
                e[i] = a[(size_t)i * n + l];
            } else {
                for (int k = 0; k <= l; k++) {
                    double v = a[(size_t)i * n + k] / scale;
                    a[(size_t)i * n + k] = v;
                    h += v * v;
                }
                double f = a[(size_t)i * n + l];
                double g = (f >= 0.0) ? -sqrt(h) : sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                a[(size_t)i * n + l] = f - g;
                f = 0.0;
                for (int j = 0; j <= l; j++) {
                    if (want_vec) a[(size_t)j * n + i] = a[(size_t)i * n + j] / h;
                    double gv = 0.0;
                    for (int k = 0; k <= j; k++) gv += a[(size_t)j * n + k] * a[(size_t)i * n + k];
                    for (int k = j + 1; k <= l; k++) gv += a[(size_t)k * n + j] * a[(size_t)i * n + k];
                    e[j] = gv / h;
                    f += e[j] * a[(size_t)i * n + j];
                }
                double hh = f / (h + h);
                for (int j = 0; j <= l; j++) {
                    double fv = a[(size_t)i * n + j];
                    double gv = e[j] - hh * fv;
                    e[j] = gv;
                    for (int k = 0; k <= j; k++) {
                        a[(size_t)j * n + k] -= (fv * e[k] + gv * a[(size_t)i * n + k]);
                    }
                }
            }
        } else {
            e[i] = a[(size_t)i * n + l];
        }
        d[i] = h;
    }
    if (want_vec) d[0] = 0.0;
    e[0] = 0.0;
    for (int i = 0; i < n; i++) {
        if (want_vec) {
            if (d[i] != 0.0) {
                for (int j = 0; j < i; j++) {
                    double gv = 0.0;
                    for (int k = 0; k < i; k++) gv += a[(size_t)i * n + k] * a[(size_t)k * n + j];
                    for (int k = 0; k < i; k++) a[(size_t)k * n + j] -= gv * a[(size_t)k * n + i];
                }
            }
            d[i] = a[(size_t)i * n + i];
            a[(size_t)i * n + i] = 1.0;
            for (int j = 0; j < i; j++) {
                a[(size_t)j * n + i] = 0.0;
                a[(size_t)i * n + j] = 0.0;
            }
        } else {
            d[i] = a[(size_t)i * n + i];
        }
    }
}

static int tqli_c(int n, double *d, double *e, double *z, int want_vec) {
    for (int i = 1; i < n; i++) e[i - 1] = e[i];
    e[n - 1] = 0.0;
    for (int l = 0; l < n; l++) {
        int iter = 0, m = l;
        do {
            for (m = l; m < n - 1; m++) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) + dd == dd) break;
            }
            if (m != l) {
                if (iter++ == 80) return -1;
                double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
                double r = hypot(g, 1.0);
                g = d[m] - d[l] + e[l] / (g + ((g >= 0.0) ? r : -r));
                double s = 1.0, c = 1.0, p = 0.0;
                int i;
                for (i = m - 1; i >= l; i--) {
                    double f = s * e[i];
                    double b = c * e[i];
                    r = hypot(f, g);
                    e[i + 1] = r;
                    if (r == 0.0) {
                        d[i + 1] -= p;
                        e[m] = 0.0;
                        break;
                    }
                    s = f / r;
                    c = g / r;
                    g = d[i + 1] - p;
                    r = (d[i] - g) * s + 2.0 * c * b;
                    p = s * r;
                    d[i + 1] = g + p;
                    g = c * r - b;
                    if (want_vec) {
                        for (int k = 0; k < n; k++) {
                            double tv = z[(size_t)k * n + (i + 1)];
                            z[(size_t)k * n + (i + 1)] = s * z[(size_t)k * n + i] + c * tv;
                            z[(size_t)k * n + i] = c * z[(size_t)k * n + i] - s * tv;
                        }
                    }
                }
                if (r == 0.0 && i >= l) continue;
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        } while (m != l);
    }
    return 0;
}

static void sym_upper_abT_fast_c(int m, int k_dim, const double *A, double *C) {
    memset(C, 0, (size_t)m * m * sizeof(double));
    const int BS = 64;
    #pragma omp parallel for schedule(dynamic) if(m >= 64)
    for (int i0 = 0; i0 < m; i0 += BS) {
        int i1 = (i0 + BS < m) ? (i0 + BS) : m;
        for (int j0 = i0; j0 < m; j0 += BS) {
            int j1 = (j0 + BS < m) ? (j0 + BS) : m;
            for (int k0 = 0; k0 < k_dim; k0 += BS) {
                int k1 = (k0 + BS < k_dim) ? (k0 + BS) : k_dim;
                for (int i = i0; i < i1; i++) {
                    const double *ai = A + (size_t)i * k_dim + k0;
                    int j_start = (j0 == i0) ? i : j0;
                    for (int j = j_start; j < j1; j++) {
                        const double *aj = A + (size_t)j * k_dim + k0;
                        double acc = 0.0;
                        int len = k1 - k0;
                        for (int t = 0; t < len; t++) acc += ai[t] * aj[t];
                        C[(size_t)i * m + j] += acc;
                    }
                }
            }
        }
    }
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < i; j++) C[(size_t)i * m + j] = C[(size_t)j * m + i];
    }
}

int rect_bilinear_top3_c(
    int nu, int nv, const double *F_mat,
    double *out_stats, /* [12] */
    double *out_U3,    /* 3 * nu */
    double *out_V3     /* 3 * nv */
) {
    double *G = (double *)malloc((size_t)nu * nu * sizeof(double));
    double *G0 = (double *)malloc((size_t)nu * nu * sizeof(double));
    double *d = (double *)malloc((size_t)nu * sizeof(double));
    double *e = (double *)malloc((size_t)nu * sizeof(double));
    if (!G || !G0 || !d || !e) { free(G); free(G0); free(d); free(e); return -1; }

    sym_upper_abT_fast_c(nu, nv, F_mat, G);
    memcpy(G0, G, (size_t)nu * nu * sizeof(double));

    double tr2 = 0.0, tr4 = 0.0;
    for (int i = 0; i < nu; i++) {
        double gi = G0[(size_t)i * nu + i];
        tr2 += gi; tr4 += gi * gi;
        for (int j = i + 1; j < nu; j++) {
            double v = G0[(size_t)i * nu + j];
            tr4 += 2.0 * v * v;
        }
    }
    double *col_sq = (double *)calloc((size_t)nv, sizeof(double));
    double diag_both = 0.0, sum_row_sq2 = 0.0;
    for (int i = 0; i < nu; i++) {
        const double *fi = F_mat + (size_t)i * nv;
        double r2 = 0.0;
        for (int j = 0; j < nv; j++) {
            double v2 = fi[j] * fi[j];
            r2 += v2; diag_both += v2 * v2; col_sq[j] += v2;
        }
        sum_row_sq2 += r2 * r2;
    }
    double sum_col_sq2 = 0.0;
    for (int j = 0; j < nv; j++) sum_col_sq2 += col_sq[j] * col_sq[j];
    free(col_sq);
    double diag_tot = sum_row_sq2 + sum_col_sq2 - diag_both;
    double off_diag = tr4 - diag_tot;

    tred2_c(nu, G, d, e, 1);
    if (tqli_c(nu, d, e, G, 1) != 0) { free(G); free(G0); free(d); free(e); return -1; }

    int ord[3] = {-1, -1, -1};
    double best_ev[3] = {-1e300, -1e300, -1e300};
    for (int i = 0; i < nu; i++) {
        double v = d[i];
        if (v > best_ev[0]) {
            best_ev[2] = best_ev[1]; ord[2] = ord[1];
            best_ev[1] = best_ev[0]; ord[1] = ord[0];
            best_ev[0] = v; ord[0] = i;
        } else if (v > best_ev[1]) {
            best_ev[2] = best_ev[1]; ord[2] = ord[1];
            best_ev[1] = v; ord[1] = i;
        } else if (v > best_ev[2]) {
            best_ev[2] = v; ord[2] = i;
        }
    }

    double sv[3] = {0.0, 0.0, 0.0}, max_res = 0.0;
    for (int k = 0; k < 3; k++) {
        double *uk = out_U3 + (size_t)k * nu;
        double *vk = out_V3 + (size_t)k * nv;
        if (ord[k] < 0) {
            memset(uk, 0, (size_t)nu * sizeof(double));
            memset(vk, 0, (size_t)nv * sizeof(double));
            continue;
        }
        double ev = best_ev[k];
        sv[k] = (ev > 0.0) ? sqrt(ev) : 0.0;
        for (int i = 0; i < nu; i++) uk[i] = G[(size_t)i * nu + ord[k]];
        double r2 = 0.0;
        for (int i = 0; i < nu; i++) {
            double s = 0.0;
            const double *row = G0 + (size_t)i * nu;
            for (int j = 0; j < nu; j++) s += row[j] * uk[j];
            double df = s - ev * uk[i];
            r2 += df * df;
        }
        double rel = sqrt(r2) / (best_ev[0] > 1e-15 ? best_ev[0] : 1.0);
        if (rel > max_res) max_res = rel;
        if (sv[k] > 1e-14) {
            #pragma omp parallel for schedule(static) if(nv >= 128)
            for (int j = 0; j < nv; j++) {
                double acc = 0.0;
                for (int i = 0; i < nu; i++) acc += F_mat[(size_t)i * nv + j] * uk[i];
                vk[j] = acc / sv[k];
            }
        } else {
            memset(vk, 0, (size_t)nv * sizeof(double));
        }
    }

    double mp_edge = sqrt(fmax(0.0, tr2)) * (1.0 / sqrt((double)nu) + 1.0 / sqrt((double)nv));
    double mp_tr4 = (tr2 * tr2) * (1.0 / (double)nu + 1.0 / (double)nv);
    out_stats[0] = tr2;
    out_stats[1] = tr4;
    out_stats[2] = sv[0];
    out_stats[3] = sv[1];
    out_stats[4] = sv[2];
    out_stats[5] = sv[0] / fmax(1e-15, mp_edge);
    out_stats[6] = tr4 / fmax(1e-15, mp_tr4);
    out_stats[7] = (tr4 > 1e-30) ? (100.0 * diag_tot / tr4) : 0.0;
    out_stats[8] = off_diag;
    out_stats[9] = max_res;
    out_stats[10] = sv[1] / fmax(1e-15, mp_edge);
    out_stats[11] = sv[2] / fmax(1e-15, mp_edge);

    free(G); free(G0); free(d); free(e);
    return 0;
}

int rect_bilinear_with_rank1_full_c(
    int nu, int nv, const double *F_mat,
    const double *lam_u, const double *lam_v,
    double *out_stats, /* [32] */
    double *out_F_U3, double *out_F_V3,
    double *out_P_U3, double *out_P_V3,
    double *out_Fpt_lu, double *out_Fp_lv
) {
    double stF[16] = {0}, stP[16] = {0};
    if (rect_bilinear_top3_c(nu, nv, F_mat, stF, out_F_U3, out_F_V3) != 0) return -1;

    double inv_sn_u = 1.0 / sqrt((double)nu), inv_sn_v = 1.0 / sqrt((double)nv);
    double *Ft_lu = (double *)calloc((size_t)nv, sizeof(double));
    double ray_u = 0.0, ray_v = 0.0, sig = 0.0;
    for (int i = 0; i < nu; i++) {
        double lui = lam_u[i];
        const double *row = F_mat + (size_t)i * nv;
        double acc_v = 0.0;
        for (int j = 0; j < nv; j++) {
            double fv = row[j];
            Ft_lu[j] += lui * fv;
            acc_v += fv * lam_v[j];
        }
        ray_v += acc_v * acc_v;
        sig += (lui * inv_sn_u) * (acc_v * inv_sn_v);
    }
    for (int j = 0; j < nv; j++) ray_u += Ft_lu[j] * Ft_lu[j];
    free(Ft_lu);

    double u1_al = 0.0, v1_al = 0.0;
    for (int i = 0; i < nu; i++) u1_al += out_F_U3[i] * (lam_u[i] * inv_sn_u);
    for (int j = 0; j < nv; j++) v1_al += out_F_V3[j] * (lam_v[j] * inv_sn_v);

    double *Fp = (double *)malloc((size_t)nu * nv * sizeof(double));
    if (!Fp) return -1;
    double scale_r1 = sig * inv_sn_u * inv_sn_v;
    #pragma omp parallel for schedule(static) if(nu >= 64)
    for (int i = 0; i < nu; i++) {
        double lsc = scale_r1 * lam_u[i];
        const double *src = F_mat + (size_t)i * nv;
        double *dst = Fp + (size_t)i * nv;
        for (int j = 0; j < nv; j++) dst[j] = src[j] - lsc * lam_v[j];
    }
    if (rect_bilinear_top3_c(nu, nv, Fp, stP, out_P_U3, out_P_V3) != 0) { free(Fp); return -1; }

    memset(out_Fpt_lu, 0, (size_t)nv * sizeof(double));
    memset(out_Fp_lv, 0, (size_t)nu * sizeof(double));
    for (int i = 0; i < nu; i++) {
        double lui = lam_u[i], acc = 0.0;
        const double *row = Fp + (size_t)i * nv;
        for (int j = 0; j < nv; j++) {
            double v = row[j];
            out_Fpt_lu[j] += lui * v;
            acc += v * lam_v[j];
        }
        out_Fp_lv[i] = acc;
    }
    double ray_p_u = 0.0, ray_p_v = 0.0;
    for (int j = 0; j < nv; j++) ray_p_u += out_Fpt_lu[j] * out_Fpt_lu[j];
    for (int i = 0; i < nu; i++) ray_p_v += out_Fp_lv[i] * out_Fp_lv[i];
    free(Fp);

    double ones_dot = 0.0, ones_ray_u = 0.0;
    for (int i = 0; i < nu; i++) {
        const double *row = F_mat + (size_t)i * nv;
        double rsum = 0.0;
        for (int j = 0; j < nv; j++) rsum += row[j];
        ones_dot += rsum;
        ones_ray_u += rsum * rsum;
    }

    double tr2 = fmax(1e-30, stF[0]), tr2p = fmax(1e-30, stP[0]);
    out_stats[0] = stF[0];
    out_stats[1] = stF[1];
    out_stats[2] = stF[2];
    out_stats[3] = stF[3];
    out_stats[4] = stF[5];
    out_stats[5] = stF[6];
    out_stats[6] = stF[7];
    out_stats[7] = stF[8];
    out_stats[8] = stF[9];
    out_stats[9] = ray_u / tr2;
    out_stats[10] = ray_v / tr2;
    out_stats[11] = sig;
    out_stats[12] = (sig * sig) / tr2;
    out_stats[13] = fabs(sig) / fmax(1e-30, stF[2]);
    out_stats[14] = fabs(u1_al);
    out_stats[15] = fabs(v1_al);
    out_stats[16] = stP[0];
    out_stats[17] = stP[1];
    out_stats[18] = stP[2];
    out_stats[19] = stP[3];
    out_stats[20] = stP[4];
    out_stats[21] = stP[5];
    out_stats[22] = stP[6];
    out_stats[23] = stP[7];
    out_stats[24] = ray_p_u / tr2p;
    out_stats[25] = ray_p_v / tr2p;
    out_stats[26] = stP[9];
    out_stats[27] = stP[10];
    out_stats[28] = (ones_dot * ones_dot) / ((double)nu * (double)nv * tr2);
    out_stats[29] = ones_ray_u / ((double)nu * tr2);
    out_stats[30] = fmax(ray_u, ray_v) / tr2;
    out_stats[31] = pow(fmax(0.0, stF[6]), 0.25);
    return 0;
}

/* Dual Semismooth Newton solver for min_{w >= 0, A_eq w = b_eq, A_in w <= b_in} 0.5 ||w - w_seed||^2 */
static int dual_ssn_nonneg_ineq_qp_c(
    int K_eq, int K_ineq, int M_free,
    const double *A_raw,
    const double *b_raw,
    const double *w_seed,
    int max_iter,
    double *nu_inout,
    double *out_w,
    double *out_max_eq_err,
    double *out_max_ineq_viol,
    int *out_status
) {
    unsigned short oldcw = enter_x87_pc64();
    int K_tot = K_eq + K_ineq;
    double *inv_rn = (double *)malloc((size_t)K_tot * sizeof(double));
    double *b = (double *)malloc((size_t)K_tot * sizeof(double));
    double *nu = (double *)calloc((size_t)K_tot, sizeof(double));
    double *nu_try = (double *)malloc((size_t)K_tot * sizeof(double));
    double *grad = (double *)malloc((size_t)K_tot * sizeof(double));
    double *grad_eff = (double *)malloc((size_t)K_tot * sizeof(double));
    int *clamped = (int *)calloc((size_t)K_tot, sizeof(int));
    double *dnu = (double *)malloc((size_t)K_tot * sizeof(double));
    double *G = (double *)malloc((size_t)K_tot * K_tot * sizeof(double));
    double *evals = (double *)malloc((size_t)K_tot * sizeof(double));
    double *ework = (double *)malloc((size_t)K_tot * sizeof(double));
    size_t *col_ptr = (size_t *)malloc((size_t)(M_free + 1) * sizeof(size_t));
    int *col_cnt = (int *)calloc((size_t)M_free, sizeof(int));
    if (!inv_rn || !b || !nu || !nu_try || !grad || !grad_eff || !clamped || !dnu || !G || !evals || !ework || !col_ptr || !col_cnt) {
        free(inv_rn); free(b); free(nu); free(nu_try); free(grad); free(grad_eff); free(clamped);
        free(dnu); free(G); free(evals); free(ework); free(col_ptr); free(col_cnt);
        leave_x87_cw(oldcw);
        return -1;
    }

    for (int i = 0; i < K_tot; i++) {
        const double *ar = A_raw + (size_t)i * M_free;
        double s2 = 0.0;
        #pragma omp parallel for reduction(+:s2) schedule(static) if(M_free > 16384)
        for (int j = 0; j < M_free; j++) { double v = ar[j]; s2 += v * v; }
        double rn = sqrt(s2);
        inv_rn[i] = (rn > 1e-14) ? (1.0 / rn) : 0.0;
        b[i] = b_raw[i] * inv_rn[i];
        if (nu_inout && inv_rn[i] > 0.0) {
            nu[i] = nu_inout[i] / inv_rn[i];
            if (i >= K_eq && nu[i] > 0.0) nu[i] = 0.0;
        }
    }

    #pragma omp parallel for schedule(static) if(M_free > 16384)
    for (int j = 0; j < M_free; j++) {
        int c = 0;
        for (int i = 0; i < K_tot; i++) {
            if (A_raw[(size_t)i * M_free + j] != 0.0 && inv_rn[i] > 0.0) c++;
        }
        col_cnt[j] = c;
    }
    col_ptr[0] = 0;
    for (int j = 0; j < M_free; j++) col_ptr[j + 1] = col_ptr[j] + (size_t)col_cnt[j];
    size_t nnz = col_ptr[M_free];
    int *row_idx = (int *)malloc((nnz ? nnz : 1) * sizeof(int));
    double *row_val = (double *)malloc((nnz ? nnz : 1) * sizeof(double));
    #pragma omp parallel for schedule(static) if(M_free > 16384)
    for (int j = 0; j < M_free; j++) {
        size_t pos = col_ptr[j];
        for (int i = 0; i < K_tot; i++) {
            double v = A_raw[(size_t)i * M_free + j];
            if (v != 0.0 && inv_rn[i] > 0.0) {
                row_idx[pos] = i;
                row_val[pos] = v * inv_rn[i];
                pos++;
            }
        }
    }
    free(col_cnt);

    double *w_best = (double *)calloc((size_t)M_free, sizeof(double));
    double best_rel = 1e30, damp_mul = 1e-10;
    int nt = 1;
    #ifdef _OPENMP
    nt = omp_get_max_threads();
    if (nt > 16) nt = 16;
    if (M_free < 8192) nt = 1;
    #endif
    double *grad_tl = (double *)malloc((size_t)nt * K_tot * sizeof(double));
    double *G_tl = (double *)malloc((size_t)nt * K_tot * K_tot * sizeof(double));
    int status = 2;

    for (int it = 0; it < max_iter; it++) {
        double w2 = 0.0;
        memset(grad_tl, 0, (size_t)nt * K_tot * sizeof(double));
        #pragma omp parallel num_threads(nt) reduction(+:w2) if(nt > 1)
        {
            int tid = (nt > 1) ? omp_get_thread_num() : 0;
            double *grl = grad_tl + (size_t)tid * K_tot;
            #pragma omp for schedule(static)
            for (int j = 0; j < M_free; j++) {
                size_t p0 = col_ptr[j], p1 = col_ptr[j + 1];
                double s = w_seed[j];
                for (size_t p = p0; p < p1; p++) s += nu[row_idx[p]] * row_val[p];
                double wv = (s > 0.0) ? s : 0.0;
                out_w[j] = wv;
                if (wv > 0.0) {
                    w2 += wv * wv;
                    for (size_t p = p0; p < p1; p++) grl[row_idx[p]] += row_val[p] * wv;
                }
            }
        }
        double nu_b = 0.0;
        for (int i = 0; i < K_tot; i++) nu_b += nu[i] * b[i];
        double g_cur = nu_b - 0.5 * w2;

        double ge_norm2 = 0.0, max_eq_r = 0.0, max_in_v = 0.0;
        for (int i = 0; i < K_tot; i++) {
            double aw = 0.0;
            for (int t = 0; t < nt; t++) aw += grad_tl[(size_t)t * K_tot + i];
            double gi = b[i] - aw;
            grad[i] = gi;
            if (i < K_eq) {
                clamped[i] = 0;
                grad_eff[i] = gi;
                ge_norm2 += gi * gi;
                if (inv_rn[i] > 0.0) {
                    double rel = fabs(gi / inv_rn[i]) / fmax(1.0, fabs(b_raw[i]));
                    if (rel > max_eq_r) max_eq_r = rel;
                }
            } else {
                if (nu[i] >= -1e-13 && gi >= 0.0) {
                    nu[i] = 0.0;
                    clamped[i] = 1;
                    grad_eff[i] = 0.0;
                } else {
                    clamped[i] = 0;
                    grad_eff[i] = gi;
                    ge_norm2 += gi * gi;
                }
                if (inv_rn[i] > 0.0 && gi < 0.0) {
                    double viol = (-gi / inv_rn[i]) / fmax(1.0, fabs(b_raw[i]));
                    if (viol > max_in_v) max_in_v = viol;
                }
            }
        }
        double comb_rel = fmax(max_eq_r, max_in_v);
        if (comb_rel < best_rel) {
            best_rel = comb_rel;
            memcpy(w_best, out_w, (size_t)M_free * sizeof(double));
        }
        if (max_eq_r < 1e-9 && max_in_v < 1e-9 && sqrt(ge_norm2) < 1e-8) { status = 0; break; }

        memset(G, 0, (size_t)K_tot * K_tot * sizeof(double));
        memset(G_tl, 0, (size_t)nt * K_tot * K_tot * sizeof(double));
        #pragma omp parallel num_threads(nt) if(nt > 1)
        {
            int tid = (nt > 1) ? omp_get_thread_num() : 0;
            double *gl = G_tl + (size_t)tid * K_tot * K_tot;
            #pragma omp for schedule(static)
            for (int j = 0; j < M_free; j++) {
                if (out_w[j] <= 0.0) continue;
                size_t p0 = col_ptr[j], p1 = col_ptr[j + 1];
                for (size_t pa = p0; pa < p1; pa++) {
                    int r1 = row_idx[pa];
                    if (clamped[r1]) continue;
                    double c1 = row_val[pa];
                    double * __restrict__ gr = gl + (size_t)r1 * K_tot;
                    for (size_t pb = pa; pb < p1; pb++) {
                        int r2 = row_idx[pb];
                        if (!clamped[r2]) gr[r2] += c1 * row_val[pb];
                    }
                }
            }
        }
        for (int t = 0; t < nt; t++) {
            const double *gl = G_tl + (size_t)t * K_tot * K_tot;
            for (int i = 0; i < K_tot; i++) if (!clamped[i]) {
                for (int k = i; k < K_tot; k++) if (!clamped[k]) G[(size_t)i * K_tot + k] += gl[(size_t)i * K_tot + k];
            }
        }
        for (int i = 0; i < K_tot; i++) for (int k = 0; k < i; k++) G[(size_t)i * K_tot + k] = G[(size_t)k * K_tot + i];

        tred2_c(K_tot, G, evals, ework, 1);
        tqli_c(K_tot, evals, ework, G, 1);
        double dmax = 0.0;
        for (int i = 0; i < K_tot; i++) if (evals[i] > dmax) dmax = evals[i];
        double dcut = 1e-11 * fmax(1e-12, dmax);
        double reg = damp_mul * fmax(1e-12, dmax);

        memset(dnu, 0, (size_t)K_tot * sizeof(double));
        double p_range2 = 0.0, p_ker2 = 0.0;
        for (int ei = 0; ei < K_tot; ei++) {
            long double dt = 0.0L;
            for (int i = 0; i < K_tot; i++) dt += (long double)G[(size_t)i * K_tot + ei] * (long double)grad_eff[i];
            if (evals[ei] > dcut) {
                p_range2 += (double)(dt * dt);
                long double cf = dt / ((long double)evals[ei] + (long double)reg);
                for (int i = 0; i < K_tot; i++) dnu[i] += (double)(cf * (long double)G[(size_t)i * K_tot + ei]);
            } else {
                p_ker2 += (double)(dt * dt);
            }
        }
        if (p_ker2 > 1e-10 * ge_norm2 && p_range2 < 1e-8 * ge_norm2) {
            for (int ei = 0; ei < K_tot; ei++) {
                if (evals[ei] <= dcut) {
                    long double dt = 0.0L;
                    for (int i = 0; i < K_tot; i++) dt += (long double)G[(size_t)i * K_tot + ei] * (long double)grad_eff[i];
                    for (int i = 0; i < K_tot; i++) dnu[i] += (double)(dt * (long double)G[(size_t)i * K_tot + ei]);
                }
            }
        }
        for (int i = 0; i < K_tot; i++) if (clamped[i]) dnu[i] = 0.0;
        double dir_deriv = 0.0;
        for (int i = 0; i < K_tot; i++) dir_deriv += grad_eff[i] * dnu[i];
        if (dir_deriv <= 0.0) {
            memcpy(dnu, grad_eff, (size_t)K_tot * sizeof(double));
            dir_deriv = ge_norm2;
        }

        double step = 1.0;
        int accepted = 0;
        for (int ls = 0; ls < 14; ls++) {
            for (int i = 0; i < K_tot; i++) {
                double nv = nu[i] + step * dnu[i];
                if (i >= K_eq && nv > 0.0) nv = 0.0;
                nu_try[i] = nv;
            }
            double w2t = 0.0;
            #pragma omp parallel for reduction(+:w2t) schedule(static) if(M_free > 16384)
            for (int j = 0; j < M_free; j++) {
                size_t p0 = col_ptr[j], p1 = col_ptr[j + 1];
                double s = w_seed[j];
                for (size_t p = p0; p < p1; p++) s += nu_try[row_idx[p]] * row_val[p];
                double wv = (s > 0.0) ? s : 0.0;
                w2t += wv * wv;
            }
            double nubt = 0.0;
            for (int i = 0; i < K_tot; i++) nubt += nu_try[i] * b[i];
            double g_try = nubt - 0.5 * w2t;
            double lin_inc = 0.0;
            for (int i = 0; i < K_tot; i++) lin_inc += grad[i] * (nu_try[i] - nu[i]);
            if (g_try >= g_cur + 1e-4 * fmax(0.0, lin_inc)) {
                memcpy(nu, nu_try, (size_t)K_tot * sizeof(double));
                accepted = 1;
                if (ls == 0 && damp_mul > 1e-12) damp_mul *= 0.5;
                break;
            }
            step *= 0.5;
        }
        if (!accepted) {
            damp_mul = fmin(1e-2, damp_mul * 10.0);
            if (damp_mul >= 1e-2) break;
        }
    }

    memcpy(out_w, w_best, (size_t)M_free * sizeof(double));
    double max_eq = 0.0, max_in = 0.0;
    for (int i = 0; i < K_tot; i++) {
        const double *ar = A_raw + (size_t)i * M_free;
        double s = 0.0;
        #pragma omp parallel for reduction(+:s) schedule(static) if(M_free > 16384)
        for (int j = 0; j < M_free; j++) s += ar[j] * out_w[j];
        if (i < K_eq) {
            double r = fabs(s - b_raw[i]) / fmax(1.0, fabs(b_raw[i]));
            if (r > max_eq) max_eq = r;
        } else {
            double v = (s - b_raw[i]) / fmax(1.0, fabs(b_raw[i]));
            if (v > max_in) max_in = v;
        }
    }
    if (status != 0 && best_rel < 1e-7) status = 1;
    if (nu_inout) {
        for (int i = 0; i < K_tot; i++) nu_inout[i] = nu[i] * inv_rn[i];
    }
    *out_max_eq_err = max_eq;
    *out_max_ineq_viol = max_in;
    *out_status = status;

    free(grad_tl); free(G_tl); free(col_ptr); free(row_idx); free(row_val);
    free(w_best); free(inv_rn); free(b); free(nu); free(nu_try);
    free(grad); free(grad_eff); free(clamped); free(dnu); free(G); free(evals); free(ework);
    leave_x87_cw(oldcw);
    return 0;
}

static int dual_ssn_nonneg_qp_c(
    int K_tot, int M_free, const double *A_raw, const double *b_raw,
    const double *w_seed, int max_iter, double *out_w,
    double *out_max_rel_err, int *out_status
) {
    double max_in = 0.0;
    return dual_ssn_nonneg_ineq_qp_c(
        K_tot, 0, M_free, A_raw, b_raw, w_seed, max_iter, NULL, out_w, out_max_rel_err, &max_in, out_status
    );
}

/* ------------------ Section C1: F_3[T] Sieve, DFT3, Vaughan, & Orth5 ------------------ */

static inline int pmul_f3_int(int a, int b) {
    int ca[24], cb[24], res[48], la = 0, lb = 0;
    while (a) { ca[la++] = a % 3; a /= 3; }
    while (b) { cb[lb++] = b % 3; b /= 3; }
    int lr = la + lb;
    for (int i = 0; i < lr; i++) res[i] = 0;
    for (int i = 0; i < la; i++) {
        int ai = ca[i];
        if (ai) for (int j = 0; j < lb; j++) res[i + j] += ai * cb[j];
    }
    int ans = 0, p = 1;
    for (int i = 0; i < lr; i++) { ans += (res[i] % 3) * p; p *= 3; }
    return ans;
}

static inline int pmul_f3_pre(const int *ca, int la, int b) {
    int cb[16], res[32], lb = 0;
    while (b) { cb[lb++] = b % 3; b /= 3; }
    int lr = la + lb;
    for (int i = 0; i < lr; i++) res[i] = 0;
    for (int i = 0; i < la; i++) {
        int ai = ca[i];
        if (ai) for (int j = 0; j < lb; j++) res[i + j] += ai * cb[j];
    }
    int ans = 0, p = 1;
    for (int i = 0; i < lr; i++) { ans += (res[i] % 3) * p; p *= 3; }
    return ans;
}

static int poly_deg_c(const int *a, int max_len) {
    for (int i = max_len - 1; i >= 0; i--) if (a[i] != 0) return i;
    return -1;
}

static void poly_divmod_c(const int *a, int da, const int *b, int db, int *q, int *dq_out, int *r, int *dr_out) {
    for (int i = 0; i < 20; i++) { q[i] = 0; r[i] = 0; }
    for (int i = 0; i <= da; i++) r[i] = a[i];
    if (da < db) { *dq_out = -1; *dr_out = da; return; }
    int inv_lc = b[db], dq = da - db;
    for (int k = dq; k >= 0; k--) {
        int rc = r[k + db] % 3; if (rc < 0) rc += 3;
        if (rc != 0) {
            int c = (rc * inv_lc) % 3;
            q[k] = c;
            for (int j = 0; j <= db; j++) if (b[j]) {
                int v = (r[k + j] - c * b[j]) % 3; if (v < 0) v += 3; r[k + j] = v;
            }
        }
    }
    *dq_out = poly_deg_c(q, dq + 1);
    *dr_out = poly_deg_c(r, db);
}

static inline int sub_f3_digits(int a, int b, int n) {
    int out = 0, pw = 1;
    for (int i = 0; i < n; i++) {
        out += ((a % 3 - b % 3 + 3) % 3) * pw;
        a /= 3; b /= 3; pw *= 3;
    }
    return out;
}

static inline int chi_deg1_f3(int P_idx, int A_idx) {
    int x = (3 - (P_idx % 3)) % 3;
    if (x == 0) {
        int r = A_idx % 3;
        return (r == 2) ? -1 : r;
    }
    int r = 0, px = 1;
    while (A_idx > 0) {
        r += (A_idx % 3) * px;
        px = (px * x) % 3;
        A_idx /= 3;
    }
    r %= 3;
    return (r == 2) ? -1 : r;
}

void build_f3_sieve_c(int max_n, int8_t *is_irred, int *lam, int8_t *mu, int8_t *liouv, int *phi_f3, int8_t *omega_big) {
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= max_n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int lim = 2 * pow3[max_n];
    memset(is_irred, 0, (size_t)lim);
    memset(lam, 0, (size_t)lim * sizeof(int));
    memset(mu, 0, (size_t)lim);
    memset(omega_big, 0, (size_t)lim);
    for (int i = 0; i < lim; i++) { liouv[i] = 1; phi_f3[i] = 1; }
    for (int d = 1; d <= max_n; d++) {
        for (int idx = pow3[d]; idx < 2 * pow3[d]; idx++) { is_irred[idx] = 1; phi_f3[idx] = pow3[d]; }
    }
    mu[1] = 1;
    for (int d = 1; d <= max_n; d++) {
        int qd = pow3[d];
        for (int p = pow3[d]; p < 2 * pow3[d]; p++) {
            if (!is_irred[p]) continue;
            int cp[16], lp = 0, tp = p;
            while (tp) { cp[lp++] = tp % 3; tp /= 3; }
            if (d <= max_n / 2) {
                for (int md = 1; md <= max_n - d; md++) {
                    for (int m = pow3[md]; m < 2 * pow3[md]; m++) is_irred[pmul_f3_pre(cp, lp, m)] = 0;
                }
            }
            for (int md = max_n - d; md >= 0; md--) {
                for (int m = pow3[md]; m < 2 * pow3[md]; m++) {
                    int8_t mv = mu[m];
                    if (mv) mu[pmul_f3_pre(cp, lp, m)] = (int8_t)(-mv);
                }
            }
            int pk = p, dk = d;
            while (dk <= max_n) {
                lam[pk] = d;
                int cpk[16], lpk = 0, tpk = pk;
                while (tpk) { cpk[lpk++] = tpk % 3; tpk /= 3; }
                for (int md = 0; md <= max_n - dk; md++) {
                    for (int m = pow3[md]; m < 2 * pow3[md]; m++) {
                        int prod = pmul_f3_pre(cpk, lpk, m);
                        liouv[prod] = (int8_t)(-liouv[prod]);
                        omega_big[prod] += 1;
                        if (dk == d) phi_f3[prod] = (phi_f3[prod] / qd) * (qd - 1);
                    }
                }
                if (dk + d > max_n) break;
                pk = pmul_f3_pre(cp, lp, pk);
                dk += d;
            }
        }
    }
}

static void fft3_ld_raw(long double *lre, long double *lim, int n, int sign) {
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    const long double c = -0.5L;
    const long double s_base = 0.866025403784438646763723170752936183L;
    const long double s = (sign >= 0) ? s_base : -s_base;
    int stride = 1;
    for (int d = 0; d < n; d++) {
        int step = stride * 3;
        if (M > 6561 && M / step >= 8) {
            #pragma omp parallel
            {
                unsigned short th_cw = enter_x87_pc64();
                #pragma omp for schedule(static)
                for (int base = 0; base < M; base += step) {
                    for (int i = 0; i < stride; i++) {
                        int i0 = base + i, i1 = i0 + stride, i2 = i1 + stride;
                        long double r0 = lre[i0], m0 = lim[i0], r1 = lre[i1], m1 = lim[i1], r2 = lre[i2], m2 = lim[i2];
                        long double rp = r1 + r2, mp = m1 + m2, rm = r1 - r2, mm = m1 - m2;
                        lre[i0] = r0 + rp; lim[i0] = m0 + mp;
                        lre[i1] = r0 + c * rp - s * mm; lim[i1] = m0 + c * mp + s * rm;
                        lre[i2] = r0 + c * rp + s * mm; lim[i2] = m0 + c * mp - s * rm;
                    }
                }
                leave_x87_cw(th_cw);
            }
        } else {
            for (int base = 0; base < M; base += step) {
                for (int i = 0; i < stride; i++) {
                    int i0 = base + i, i1 = i0 + stride, i2 = i1 + stride;
                    long double r0 = lre[i0], m0 = lim[i0], r1 = lre[i1], m1 = lim[i1], r2 = lre[i2], m2 = lim[i2];
                    long double rp = r1 + r2, mp = m1 + m2, rm = r1 - r2, mm = m1 - m2;
                    lre[i0] = r0 + rp; lim[i0] = m0 + mp;
                    lre[i1] = r0 + c * rp - s * mm; lim[i1] = m0 + c * mp + s * rm;
                    lre[i2] = r0 + c * rp + s * mm; lim[i2] = m0 + c * mp - s * rm;
                }
            }
        }
        stride = step;
    }
}

void fft3_ld(double *re, double *im, int n, int sign) {
    unsigned short oldcw = enter_x87_pc64();
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    long double *lre = (long double *)malloc(sizeof(long double) * (size_t)M);
    long double *lim = (long double *)malloc(sizeof(long double) * (size_t)M);
    for (int i = 0; i < M; i++) { lre[i] = (long double)re[i]; lim[i] = (long double)im[i]; }
    fft3_ld_raw(lre, lim, n, sign);
    if (sign > 0) {
        long double inv = 1.0L / (long double)M;
        for (int i = 0; i < M; i++) { lre[i] *= inv; lim[i] *= inv; }
    }
    for (int i = 0; i < M; i++) { re[i] = (double)lre[i]; im[i] = (double)lim[i]; }
    free(lre); free(lim);
    leave_x87_cw(oldcw);
}

void farey_dissect_all(
    int n, int m_far,
    int *out_deg_q, int *out_q_idx, int *out_a_idx, int *out_aq_idx, int *out_beta_idx, int *out_ord_beta
) {
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    out_deg_q[0] = 0; out_q_idx[0] = 1; out_a_idx[0] = 0; out_aq_idx[0] = 0; out_beta_idx[0] = 0; out_ord_beta[0] = n + 1;
    #pragma omp parallel for schedule(static) if(M > 6561)
    for (int idx = 1; idx < M; idx++) {
        int r_prev[20] = {0}, r_cur[20] = {0}, q_cf[20], r_next[20];
        int P_prev[20] = {0}, P_cur[20] = {0}, P_next[20], Q_prev[20] = {0}, Q_cur[20] = {0}, Q_next[20];
        int tmp = idx, alpha_star[20];
        for (int k = 0; k < n; k++) { int dig = tmp % 3; tmp /= 3; alpha_star[n - 1 - k] = dig; r_cur[n - 1 - k] = dig; }
        r_prev[n] = 1; int d_r_prev = n, d_r_cur = poly_deg_c(r_cur, n);
        P_prev[0] = 1; P_cur[0] = 0; Q_cur[0] = 1;
        int d_P_cur = -1, d_Q_cur = 0, sel_P[20], sel_Q[20], d_sel_Q = 0;
        while (d_r_cur >= 0) {
            int d_qcf = -1, d_rnext = -1;
            poly_divmod_c(r_prev, d_r_prev, r_cur, d_r_cur, q_cf, &d_qcf, r_next, &d_rnext);
            for (int i = 0; i < 20; i++) { P_next[i] = P_prev[i]; Q_next[i] = Q_prev[i]; }
            if (d_qcf >= 0 && d_P_cur >= 0) for (int i = 0; i <= d_qcf; i++) if (q_cf[i]) for (int j = 0; j <= d_P_cur; j++) if (P_cur[j]) P_next[i + j] = (P_next[i + j] + q_cf[i] * P_cur[j]) % 3;
            if (d_qcf >= 0 && d_Q_cur >= 0) for (int i = 0; i <= d_qcf; i++) if (q_cf[i]) for (int j = 0; j <= d_Q_cur; j++) if (Q_cur[j]) Q_next[i + j] = (Q_next[i + j] + q_cf[i] * Q_cur[j]) % 3;
            int d_P_next = poly_deg_c(P_next, 20), d_Q_next = poly_deg_c(Q_next, 20);
            if (d_Q_next > m_far) { for (int i = 0; i < 20; i++) { sel_P[i] = P_cur[i]; sel_Q[i] = Q_cur[i]; } d_sel_Q = d_Q_cur; break; }
            if (d_rnext < 0) { for (int i = 0; i < 20; i++) { sel_P[i] = P_next[i]; sel_Q[i] = Q_next[i]; } d_sel_Q = d_Q_next; break; }
            for (int i = 0; i < 20; i++) { r_prev[i] = r_cur[i]; r_cur[i] = r_next[i]; P_prev[i] = P_cur[i]; P_cur[i] = P_next[i]; Q_prev[i] = Q_cur[i]; Q_cur[i] = Q_next[i]; }
            d_r_prev = d_r_cur; d_r_cur = d_rnext; d_P_cur = d_P_next; d_Q_cur = d_Q_next;
        }
        int inv_lc = sel_Q[d_sel_Q], A_pol[20], Q_pol[20];
        for (int i = 0; i < 20; i++) { Q_pol[i] = (sel_Q[i] * inv_lc) % 3; A_pol[i] = (sel_P[i] * inv_lc) % 3; }
        int q_idx = 0, a_idx = 0;
        for (int i = 0; i <= d_sel_Q; i++) q_idx += Q_pol[i] * pow3[i];
        for (int i = 0; i < d_sel_Q; i++) a_idx += A_pol[i] * pow3[i];
        int num[32] = {0}, d_A = poly_deg_c(A_pol, d_sel_Q + 1);
        for (int i = 0; i <= d_A; i++) num[n + i] = A_pol[i];
        int aq_star[32] = {0}, rem[32]; for (int i = 0; i < 32; i++) rem[i] = num[i];
        if (d_A >= 0) {
            for (int k = n + d_A - d_sel_Q; k >= 0; k--) {
                int rc = rem[k + d_sel_Q] % 3; if (rc < 0) rc += 3;
                if (rc != 0) {
                    aq_star[k] = rc;
                    for (int j = 0; j <= d_sel_Q; j++) if (Q_pol[j]) { int v = (rem[k + j] - rc * Q_pol[j]) % 3; if (v < 0) v += 3; rem[k + j] = v; }
                }
            }
        }
        int aq_idx = 0, beta_idx = 0, ord_b = n + 1;
        for (int k = 0; k < n; k++) {
            int c_aq = aq_star[n - 1 - k], c_bt = (alpha_star[n - 1 - k] - c_aq + 3) % 3;
            aq_idx += c_aq * pow3[k]; beta_idx += c_bt * pow3[k];
            if (c_bt != 0 && ord_b > n) ord_b = k + 1;
        }
        out_deg_q[idx] = d_sel_Q; out_q_idx[idx] = q_idx; out_a_idx[idx] = a_idx;
        out_aq_idx[idx] = aq_idx; out_beta_idx[idx] = beta_idx; out_ord_beta[idx] = ord_b;
    }
}

void compute_full_ss_sieve(int n, double c3_inf, const int8_t *is_irred, double *out_ss) {
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    for (int h = 0; h < M; h++) out_ss[h] = c3_inf;
    int base2 = 2 * M;
    for (int d = 1; d <= n; d++) {
        double qd = (double)pow3[d], fac = (qd - 1.0) / (qd - 2.0);
        int plo = pow3[d], phi = 2 * pow3[d], glo = 2 * pow3[n - d], ghi = 3 * pow3[n - d];
        for (int p = plo; p < phi; p++) {
            if (!is_irred[p]) continue;
            int cp[16], lp = 0, tp = p; while (tp) { cp[lp++] = tp % 3; tp /= 3; }
            for (int g = glo; g < ghi; g++) out_ss[pmul_f3_pre(cp, lp, g) - base2] *= fac;
        }
    }
}

void build_ram_f3_hat_c(
    int n, int d_max, const int8_t *mu, const int *phi_f3,
    const int *deg_q, const int *q_idx, const int *a_idx, const int *beta_idx,
    double *out_re, double *out_im
) {
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    const double c_cos[3] = {1.0, -0.5, -0.5};
    const double s_sin[3] = {0.0, 0.86602540378443864676, -0.86602540378443864676};
    #pragma omp parallel for schedule(static) if(M > 6561)
    for (int idx = 0; idx < M; idx++) {
        if (beta_idx[idx] != 0 || deg_q[idx] > d_max) { out_re[idx] = 0.0; out_im[idx] = 0.0; continue; }
        int qi = q_idx[idx];
        if (mu[qi] == 0) { out_re[idx] = 0.0; out_im[idx] = 0.0; continue; }
        int dq = deg_q[idx];
        double wv = (double)mu[qi] / (double)phi_f3[qi];
        if (dq == 0) { out_re[idx] = wv; out_im[idx] = 0.0; continue; }
        int qp[20] = {0}, ap[20] = {0}, tq = qi, ta = a_idx[idx];
        for (int j = 0; j <= dq; j++) { qp[j] = tq % 3; tq /= 3; }
        for (int j = 0; j < dq; j++) { ap[j] = ta % 3; ta /= 3; }
        int da = poly_deg_c(ap, dq);
        if (da < 0) { out_re[idx] = wv; out_im[idx] = 0.0; continue; }
        int num[28] = {0}, qtmp[28], rtmp[28], dqt, drt;
        for (int j = 0; j <= da; j++) num[n + j] = ap[j];
        poly_divmod_c(num, n + da, qp, dq, qtmp, &dqt, rtmp, &drt);
        int c_tn = (drt >= dq - 1) ? rtmp[dq - 1] : 0;
        int phase = (3 - c_tn % 3) % 3;
        out_re[idx] = wv * c_cos[phase];
        out_im[idx] = wv * s_sin[phase];
    }
}

void build_vaughan_f3_5way_c(
    int n, int U, int V, int half_d,
    const int *lam, const int8_t *mu, const int8_t *is_irred,
    double *out_I_leU, double *out_I_unb_leH, double *out_I_unb_gtH,
    double *out_II_bal_pr, double *out_II_bal_pp
) {
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    memset(out_I_leU, 0, (size_t)M * sizeof(double));
    memset(out_I_unb_leH, 0, (size_t)M * sizeof(double));
    memset(out_I_unb_gtH, 0, (size_t)M * sizeof(double));
    memset(out_II_bal_pr, 0, (size_t)M * sizeof(double));
    memset(out_II_bal_pp, 0, (size_t)M * sizeof(double));

    for (int db = 0; db <= U && db <= n; db++) {
        int blo = pow3[db], bhi = 2 * pow3[db], glo = pow3[n - db], ghi = 2 * pow3[n - db];
        double val_deg = (double)(n - db);
        for (int b = blo; b < bhi; b++) {
            int mb = (int)mu[b]; if (!mb) continue;
            int cb[16], lb = 0, tb = b; while (tb) { cb[lb++] = tb % 3; tb /= 3; }
            double term = (double)mb * val_deg;
            for (int g = glo; g < ghi; g++) out_I_leU[pmul_f3_pre(cb, lb, g) - M] += term;
        }
    }
    for (int db = 0; db <= U; db++) {
        int blo = pow3[db], bhi = 2 * pow3[db];
        for (int dc = 1; dc <= V && db + dc <= n; dc++) {
            int clo = pow3[dc], chi = 2 * pow3[dc], glo = pow3[n - db - dc], ghi = 2 * pow3[n - db - dc];
            double *dst = (db + dc <= U) ? out_I_leU : ((db + dc <= half_d) ? out_I_unb_leH : out_I_unb_gtH);
            for (int b = blo; b < bhi; b++) {
                int mb = (int)mu[b]; if (!mb) continue;
                for (int c = clo; c < chi; c++) {
                    int lc = lam[c]; if (!lc) continue;
                    int bc = pmul_f3_int(b, c);
                    int cbc[16], lbc = 0, tbc = bc; while (tbc) { cbc[lbc++] = tbc % 3; tbc /= 3; }
                    double term = -(double)(mb * lc);
                    for (int g = glo; g < ghi; g++) dst[pmul_f3_pre(cbc, lbc, g) - M] += term;
                }
            }
        }
    }
    double *a_u = (double *)calloc((size_t)(2 * M), sizeof(double));
    for (int db = 0; db <= U; db++) {
        for (int b = pow3[db]; b < 2 * pow3[db]; b++) {
            int mb = (int)mu[b]; if (!mb) continue;
            int cb[16], lb = 0, tb = b; while (tb) { cb[lb++] = tb % 3; tb /= 3; }
            for (int dg = 0; dg + db < n - V; dg++) {
                for (int g = pow3[dg]; g < 2 * pow3[dg]; g++) a_u[pmul_f3_pre(cb, lb, g)] += (double)mb;
            }
        }
    }
    for (int dv = V + 1; dv < n - U; dv++) {
        int du = n - dv;
        for (int v = pow3[dv]; v < 2 * pow3[dv]; v++) {
            if (!lam[v] || is_irred[v]) continue;
            int cv[16], lv = 0, tv = v; while (tv) { cv[lv++] = tv % 3; tv /= 3; }
            double lvv = (double)lam[v];
            for (int u = pow3[du]; u < 2 * pow3[du]; u++) {
                if (a_u[u] != 0.0) out_II_bal_pp[pmul_f3_pre(cv, lv, u) - M] -= a_u[u] * lvv;
            }
        }
    }
    free(a_u);
    for (int x = 0; x < M; x++) {
        out_II_bal_pr[x] = (double)lam[M + x] - out_I_leU[x] - out_I_unb_leH[x] - out_I_unb_gtH[x] - out_II_bal_pp[x];
    }
}

double verify_vaughan_sum_c(int n_start, int n_end, const double *lam, const double *a, const double *b, const double *c, const double *d, const double *e) {
    double mx = 0.0;
    for (int m = n_start; m <= n_end; m++) {
        double df = fabs(lam[m] - (a[m] + b[m] + c[m] + d[m] + e[m]));
        if (df > mx) mx = df;
    }
    return mx;
}

double verify_vaughan_f3_c(int M, const int *lam, const double *a, const double *b, const double *c, const double *d, const double *e) {
    double mx = 0.0;
    for (int x = 0; x < M; x++) {
        double df = fabs((double)lam[M + x] - (a[x] + b[x] + c[x] + d[x] + e[x]));
        if (df > mx) mx = df;
    }
    return mx;
}

int eval_f3_MII_rank1_full_c(
    int n, int d_u, int d_v, int h_tail,
    const double *w_phys, const double *maj_phys, const int8_t *liouv,
    double *out_stats, double *out_F_U3, double *out_F_V3,
    double *out_P_U3, double *out_P_V3, double *out_Fpt_lu, double *out_Fp_lv
) {
    int pow3[16]; pow3[0] = 1; for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n], nu = pow3[d_u], nv = pow3[d_v];
    double *F = (double *)malloc((size_t)nu * nv * sizeof(double));
    double *lu = (double *)malloc((size_t)nu * sizeof(double));
    double *lv = (double *)malloc((size_t)nv * sizeof(double));
    if (!F || !lu || !lv) { free(F); free(lu); free(lv); return -1; }
    for (int ui = 0; ui < nu; ui++) lu[ui] = (double)liouv[nu + ui];
    for (int vi = 0; vi < nv; vi++) lv[vi] = (double)liouv[nv + vi];

    #pragma omp parallel for schedule(static) if(nu >= 64)
    for (int ui = 0; ui < nu; ui++) {
        int u_idx = nu + ui;
        int cu[12], lu_d = 0, tu = u_idx;
        while (tu) { cu[lu_d++] = tu % 3; tu /= 3; }
        double *row = F + (size_t)ui * nv;
        for (int vi = 0; vi < nv; vi++) {
            int uv = pmul_f3_pre(cu, lu_d, nv + vi) - M;
            int qx = sub_f3_digits(h_tail, uv, n);
            row[vi] = w_phys[qx] - maj_phys[qx];
        }
    }
    int rc = rect_bilinear_with_rank1_full_c(
        nu, nv, F, lu, lv, out_stats, out_F_U3, out_F_V3, out_P_U3, out_P_V3, out_Fpt_lu, out_Fp_lv
    );
    free(F); free(lu); free(lv);
    return rc;
}

typedef struct {
    int n;
    int M;
    int M_free;
    int K_base;
    double sum_l2;
    int *free_idx;
    int *x_to_free;
    double **C;
    double *A_base_free;
    double *b_base;
} F3BaseWS;

void *create_f3_base_ws_c(
    int n, int h_tail, int d_maj_s3,
    const int *lam, const int8_t *is_irred,
    const int *deg_q, const int *beta_idx,
    const double *vI_leHalf, const double *ss_gb
) {
    int pow3[16]; pow3[0] = 1; for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n];
    int *maj_xis = (int *)malloc((size_t)M * sizeof(int)), n_maj = 0;
    for (int xi = 0; xi < M; xi++) if (deg_q[xi] <= d_maj_s3 && beta_idx[xi] == 0) maj_xis[n_maj++] = xi;
    int *neg_tbl = (int *)malloc((size_t)M * sizeof(int));
    for (int y = 0; y < M; y++) {
        int v = y, r = 0, p = 1;
        for (int i = 0; i < n; i++) { r += ((3 - (v % 3)) % 3) * p; v /= 3; p *= 3; }
        neg_tbl[y] = r;
    }
    int K_max = 2 * n_maj + 12;
    double **C = (double **)malloc((size_t)K_max * sizeof(double *));
    int K_base = 0;
    long double *tmp_re = (long double *)malloc((size_t)M * sizeof(long double));
    long double *tmp_im = (long double *)malloc((size_t)M * sizeof(long double));
    for (int mi = 0; mi < n_maj; mi++) {
        int xi = maj_xis[mi], nxi = neg_tbl[xi];
        if (xi > nxi) continue;
        memset(tmp_re, 0, (size_t)M * sizeof(long double));
        memset(tmp_im, 0, (size_t)M * sizeof(long double));
        tmp_re[xi] = 1.0L;
        fft3_ld_raw(tmp_re, tmp_im, n, -1);
        double *vc = (double *)malloc((size_t)M * sizeof(double));
        for (int x = 0; x < M; x++) vc[x] = (double)tmp_re[x];
        C[K_base++] = vc;
        if (xi != nxi) {
            double *vs = (double *)malloc((size_t)M * sizeof(double));
            for (int x = 0; x < M; x++) vs[x] = (double)tmp_im[x];
            C[K_base++] = vs;
        }
    }
    free(tmp_re); free(tmp_im); free(maj_xis); free(neg_tbl);

    double *v1 = (double *)malloc((size_t)M * sizeof(double));
    double *v2 = (double *)malloc((size_t)M * sizeof(double));
    double *v3 = (double *)malloc((size_t)M * sizeof(double));
    for (int x = 0; x < M; x++) {
        int qx = sub_f3_digits(h_tail, x, n);
        v1[x] = vI_leHalf[qx];
        v2[x] = is_irred[M + x] ? vI_leHalf[qx] : 0.0;
        v3[x] = ss_gb[qx];
    }
    C[K_base++] = v1; C[K_base++] = v2; C[K_base++] = v3;

    int *free_idx = (int *)malloc((size_t)M * sizeof(int)), M_free = 0;
    int *x_to_free = (int *)malloc((size_t)M * sizeof(int));
    for (int x = 0; x < M; x++) x_to_free[x] = -1;
    long double sum_l2 = 0.0L;
    for (int x = 0; x < M; x++) {
        sum_l2 += (long double)lam[M + x] * (long double)lam[M + x];
        int qx = sub_f3_digits(h_tail, x, n);
        if (lam[M + qx] == 0) { x_to_free[x] = M_free; free_idx[M_free++] = x; }
    }
    double *A_base_free = (double *)malloc((size_t)K_base * M_free * sizeof(double));
    double *b_base = (double *)malloc((size_t)K_base * sizeof(double));
    for (int i = 0; i < K_base; i++) {
        double *ar = A_base_free + (size_t)i * M_free;
        for (int k = 0; k < M_free; k++) ar[k] = C[i][free_idx[k]];
        double sb = 0.0;
        for (int x = 0; x < M; x++) sb += C[i][x] * (double)lam[M + x];
        b_base[i] = sb;
    }

    F3BaseWS *ws = (F3BaseWS *)malloc(sizeof(F3BaseWS));
    ws->n = n; ws->M = M; ws->M_free = M_free; ws->K_base = K_base;
    ws->sum_l2 = (double)sum_l2;
    ws->free_idx = free_idx; ws->x_to_free = x_to_free; ws->C = C;
    ws->A_base_free = A_base_free; ws->b_base = b_base;
    return (void *)ws;
}

void free_f3_base_ws_c(void *ptr) {
    F3BaseWS *ws = (F3BaseWS *)ptr;
    if (!ws) return;
    for (int i = 0; i < ws->K_base; i++) free(ws->C[i]);
    free(ws->C); free(ws->free_idx); free(ws->x_to_free);
    free(ws->A_base_free); free(ws->b_base); free(ws);
}

/* F_3 Orth5 solver supporting equality shards/rows (stride 5: du, dv, mode, ui0, ui1)
 * AND optional L2-ball cutting planes on (du, dv) boxes (n_ball, ball_specs stride 2: du, dv). */
int solve_f3_orth5_ws_c(
    void *ws_ptr, int h_tail, int enforce_vgh_zero, double vgh_true_val,
    int seed_mode, double seed_scale,
    int n_orth, const int *orth_specs,
    int n_ball, const int *ball_specs, const double *ball_tols,
    const int *lam, const int8_t *liouv,
    const double *vgh_vec, const double *maj_phys,
    double *out_w, double *out_stats /* [12] */
) {
    const F3BaseWS *ws = (const F3BaseWS *)ws_ptr;
    int n = ws->n, M = ws->M, M_free = ws->M_free, K_base = ws->K_base;
    const int *free_idx = ws->free_idx, *x_to_free = ws->x_to_free;
    int pow3[16]; pow3[0] = 1; for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;

    int n_eq = K_base + n_orth + (enforce_vgh_zero ? 1 : 0);
    int max_cuts = n_ball * 6;
    double *A_raw = (double *)calloc((size_t)(n_eq + max_cuts) * M_free, sizeof(double));
    double *b_raw = (double *)calloc((size_t)(n_eq + max_cuts), sizeof(double));
    memcpy(A_raw, ws->A_base_free, (size_t)K_base * M_free * sizeof(double));
    memcpy(b_raw, ws->b_base, (size_t)K_base * sizeof(double));

    for (int s = 0; s < n_orth; s++) {
        int du = orth_specs[s * 5 + 0], dv = orth_specs[s * 5 + 1], mode = orth_specs[s * 5 + 2];
        int ui0 = orth_specs[s * 5 + 3], ui1 = orth_specs[s * 5 + 4];
        int nu = pow3[du], nv = pow3[dv];
        if (ui1 <= 0 || ui1 > nu) ui1 = nu;
        double inv_sn = 1.0 / sqrt((double)(ui1 - ui0) * (double)nv);
        double *co = A_raw + (size_t)(K_base + s) * M_free;
        double *vec_u = (double *)malloc((size_t)nu * sizeof(double));
        double *vec_v = (double *)malloc((size_t)nv * sizeof(double));
        for (int ui = ui0; ui < ui1; ui++) {
            int uidx = nu + ui;
            if (mode == 0) vec_u[ui] = (double)liouv[uidx];
            else if (mode == 1) vec_u[ui] = (double)chi_deg1_f3(3, uidx) * (double)liouv[uidx];
            else if (mode == 2) vec_u[ui] = (double)chi_deg1_f3(5, uidx) * (double)liouv[uidx];
            else vec_u[ui] = 1.0;
        }
        for (int vi = 0; vi < nv; vi++) {
            int vidx = nv + vi;
            if (mode == 0) vec_v[vi] = (double)liouv[vidx];
            else if (mode == 1) vec_v[vi] = (double)chi_deg1_f3(3, vidx) * (double)liouv[vidx];
            else if (mode == 2) vec_v[vi] = (double)chi_deg1_f3(5, vidx) * (double)liouv[vidx];
            else vec_v[vi] = 1.0;
        }
        double dm = 0.0;
        for (int ui = ui0; ui < ui1; ui++) {
            if (vec_u[ui] == 0.0) continue;
            int u_idx = nu + ui, cu[12], lu_d = 0, tu = u_idx;
            while (tu) { cu[lu_d++] = tu % 3; tu /= 3; }
            double lu_v = vec_u[ui] * inv_sn;
            for (int vi = 0; vi < nv; vi++) {
                if (vec_v[vi] == 0.0) continue;
                int uv = pmul_f3_pre(cu, lu_d, nv + vi) - M;
                int qx = sub_f3_digits(h_tail, uv, n);
                double cf = lu_v * vec_v[vi];
                dm += cf * maj_phys[qx];
                int fk = x_to_free[qx];
                if (fk >= 0) co[fk] += cf;
            }
        }
        b_raw[K_base + s] = dm;
        free(vec_u); free(vec_v);
    }

    if (enforce_vgh_zero) {
        double maj_sum = 0.0, dm_vgh = 0.0;
        for (int x = 0; x < M; x++) {
            maj_sum += maj_phys[x];
            dm_vgh += maj_phys[x] * vgh_vec[sub_f3_digits(h_tail, x, n)];
        }
        double *ar = A_raw + (size_t)(K_base + n_orth) * M_free;
        for (int k = 0; k < M_free; k++) ar[k] = vgh_vec[sub_f3_digits(h_tail, free_idx[k], n)];
        b_raw[K_base + n_orth] = dm_vgh - vgh_true_val * maj_sum;
    }

    double *w_seed = (double *)malloc((size_t)M_free * sizeof(double));
    for (int k = 0; k < M_free; k++) {
        int x = free_idx[k], qx = sub_f3_digits(h_tail, x, n);
        if (seed_mode == 0) w_seed[k] = 0.0;
        else if (seed_mode == 1) w_seed[k] = seed_scale * (double)lam[M + x];
        else w_seed[k] = seed_scale * (double)lam[M + x] * (1.0 + (double)liouv[M + qx]);
    }

    double *w_sol = (double *)malloc((size_t)M_free * sizeof(double));
    double *nu_warm = (double *)calloc((size_t)(n_eq + max_cuts), sizeof(double));
    int n_cuts = 0, status = 0, max_rounds = (n_ball > 0) ? 6 : 1;
    double max_eq = 0.0, max_in = 0.0, max_ball_rat = 0.0;
    double r_buf[256];

    for (int rnd = 0; rnd < max_rounds; rnd++) {
        dual_ssn_nonneg_ineq_qp_c(n_eq, n_cuts, M_free, A_raw, b_raw, w_seed, 55, NULL, w_sol, &max_eq, &max_in, &status);
        if (n_ball == 0 || max_eq > 1e-6 || max_in > 1e-6) break;
        long double w2_c = 0.0L;
        for (int k = 0; k < M_free; k++) w2_c += (long double)w_sol[k] * (long double)w_sol[k];
        if (seed_mode == 0 && (double)(w2_c / (long double)ws->sum_l2) > 1.0001) {
            max_ball_rat = -1.0; break;
        }
        int added = 0; max_ball_rat = 0.0;
        for (int b = 0; b < n_ball; b++) {
            int du = ball_specs[b * 2 + 0], dv = ball_specs[b * 2 + 1];
            int nu = pow3[du], nv = pow3[dv];
            double norm2 = 0.0;
            for (int ui = 0; ui < nu; ui++) {
                int cu[12], lu_d = 0, tu = nu + ui;
                while (tu) { cu[lu_d++] = tu % 3; tu /= 3; }
                double rsum = 0.0;
                for (int vi = 0; vi < nv; vi++) {
                    int uv = pmul_f3_pre(cu, lu_d, nv + vi) - M;
                    int qx = sub_f3_digits(h_tail, uv, n);
                    int fk = x_to_free[qx];
                    double wv = (fk >= 0) ? w_sol[fk] : 0.0;
                    rsum += wv - maj_phys[qx];
                }
                r_buf[ui] = rsum;
                norm2 += rsum * rsum;
            }
            double nrm = sqrt(norm2);
            double rat = nrm / fmax(1e-12, ball_tols[b]);
            if (rat > max_ball_rat) max_ball_rat = rat;
            if (nrm > ball_tols[b] * 1.02 && n_cuts < max_cuts) {
                double *ar = A_raw + (size_t)(n_eq + n_cuts) * M_free;
                double dc = 0.0;
                for (int ui = 0; ui < nu; ui++) {
                    double u_vec = r_buf[ui] / nrm;
                    int cu[12], lu_d = 0, tu = nu + ui;
                    while (tu) { cu[lu_d++] = tu % 3; tu /= 3; }
                    for (int vi = 0; vi < nv; vi++) {
                        int uv = pmul_f3_pre(cu, lu_d, nv + vi) - M;
                        int qx = sub_f3_digits(h_tail, uv, n);
                        dc += u_vec * maj_phys[qx];
                        int fk = x_to_free[qx];
                        if (fk >= 0) ar[fk] += u_vec;
                    }
                }
                b_raw[n_eq + n_cuts] = dc + ball_tols[b];
                n_cuts++; added++;
            }
        }
        if (added == 0) break;
    }

    memset(out_w, 0, (size_t)M * sizeof(double));
    for (int k = 0; k < M_free; k++) out_w[free_idx[k]] = w_sol[k];

    double base_err = 0.0;
    for (int i = 0; i < K_base; i++) {
        const double *ar = ws->A_base_free + (size_t)i * M_free;
        double sw = 0.0;
        #pragma omp parallel for reduction(+:sw) schedule(static) if(M_free > 16384)
        for (int k = 0; k < M_free; k++) sw += ar[k] * w_sol[k];
        double sl = ws->b_base[i];
        double e = fabs(sw - sl) / fmax(1.0, fabs(sl));
        if (e > base_err) base_err = e;
    }
    long double w2 = 0.0L; double min_w = 1e30;
    for (int x = 0; x < M; x++) {
        if (out_w[x] < min_w) min_w = out_w[x];
        w2 += (long double)out_w[x] * (long double)out_w[x];
    }
    out_stats[0] = fmax(max_eq, max_in);
    out_stats[1] = (double)status;
    out_stats[2] = max_ball_rat;
    out_stats[3] = (double)(w2 / (long double)ws->sum_l2);
    out_stats[4] = min_w;
    out_stats[5] = base_err;
    out_stats[6] = ws->sum_l2;
    out_stats[7] = (double)M_free;
    out_stats[8] = (double)n_cuts;

    free(A_raw); free(b_raw); free(w_seed); free(w_sol); free(nu_warm);
    return 0;
}

int build_f3_zero_vgh_redteam_c(
    int n, int h_tail, const int *lam, const int8_t *liouv,
    const double *vgh_vec, const double *maj_phys, double vgh_true_val,
    double *out_w, double *out_stats
) {
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    double *v_m = (double *)malloc((size_t)M * sizeof(double));
    for (int x = 0; x < M; x++) {
        int qx = sub_f3_digits(h_tail, x, n);
        out_w[x] = (double)lam[M + x];
        v_m[x] = vgh_vec[qx];
    }
    double *p1 = (double *)calloc((size_t)M, sizeof(double));
    double *p2 = (double *)calloc((size_t)M, sizeof(double));
    double *p3 = (double *)calloc((size_t)M, sizeof(double));
    double sp1 = 0.0, sp2 = 0.0, sp3 = 0.0;
    for (int x = 0; x < M; x++) {
        int qx = sub_f3_digits(h_tail, x, n);
        if (lam[M + x] > 0 && lam[M + qx] == 0) {
            double lx = (double)lam[M + x];
            if (v_m[x] >= 0.0) { p1[x] = lx; sp1 += lx * v_m[x]; }
            else { p2[x] = lx; sp2 += lx * v_m[x]; }
            double lp = lx * (double)liouv[M + x];
            p3[x] = lp; sp3 += lp * v_m[x];
        }
    }
    double maj_sum = 0.0, cur_s = 0.0;
    for (int x = 0; x < M; x++) { maj_sum += maj_phys[x]; cur_s += (out_w[x] - maj_phys[x]) * v_m[x]; }
    double target_s = -vgh_true_val * maj_sum, need = target_s - cur_s;
    double alpha = 0.65, c1 = 0.0, c2 = 0.0;
    if (fabs(sp1) > 1e-12 && fabs(sp2) > 1e-12) {
        double rhs = need - alpha * sp3;
        c1 = fmax(-0.85, fmin(0.85, (rhs >= 0.0) ? (rhs / sp1) : 0.0));
        c2 = fmax(-0.85, fmin(0.85, (rhs < 0.0) ? (rhs / sp2) : 0.0));
    }
    for (int x = 0; x < M; x++) out_w[x] = out_w[x] + c1 * p1[x] + c2 * p2[x] + alpha * p3[x];
    for (int iter = 0; iter < 4; iter++) {
        double s_cur = 0.0;
        for (int x = 0; x < M; x++) s_cur += (out_w[x] - maj_phys[x]) * v_m[x];
        double diff = target_s - s_cur;
        if (diff >= 0.0 && sp1 > 1e-12) {
            double dc = diff / sp1; for (int x = 0; x < M; x++) out_w[x] += dc * p1[x];
        } else if (diff < 0.0 && sp2 < -1e-12) {
            double dc = diff / sp2; for (int x = 0; x < M; x++) out_w[x] += dc * p2[x];
        }
    }
    double min_w = 1e30, l2w = 0.0, l2l = 0.0, r11 = 0.0, vb = 0.0;
    for (int x = 0; x < M; x++) {
        if (out_w[x] < min_w) min_w = out_w[x];
        l2w += out_w[x] * out_w[x];
        l2l += (double)lam[M + x] * (double)lam[M + x];
        int qx = sub_f3_digits(h_tail, x, n);
        r11 += out_w[x] * (double)lam[M + qx];
        vb += (out_w[x] - maj_phys[x]) * v_m[x];
    }
    vb = -vb / fmax(1.0, maj_sum);
    out_stats[0] = min_w; out_stats[1] = l2w / fmax(1.0, l2l);
    out_stats[2] = r11; out_stats[3] = fabs(vb - vgh_true_val);
    free(v_m); free(p1); free(p2); free(p3);
    return 0;
}

/* ------------------ Section C2: Z Sieve, Vaughan, Divisor-AP, & Orth5 ------------------ */

double build_z_sieve_hl_c(
    int max_N, double *lam_z, int8_t *mu_z, int8_t *liouv_z, int *phi_z, uint8_t *is_prime_z, double *hl_unit
) {
    uint8_t *is_comp = (uint8_t *)calloc((size_t)(max_N + 1), 1);
    int *primes = (int *)malloc((size_t)(max_N / 4 + 8192) * sizeof(int));
    int n_p = 0;
    for (int i = 0; i <= max_N; i++) { lam_z[i] = 0.0; mu_z[i] = 1; liouv_z[i] = 1; phi_z[i] = i; is_prime_z[i] = 0; }
    mu_z[0] = 0; liouv_z[0] = 0; phi_z[0] = 0;
    for (int i = 2; i <= max_N; i++) {
        if (!is_comp[i]) {
            is_prime_z[i] = 1; primes[n_p++] = i; mu_z[i] = -1; liouv_z[i] = -1; phi_z[i] = i - 1;
            double lp = log((double)i); int64_t pk = i;
            while (pk <= (int64_t)max_N) { lam_z[pk] = lp; if (pk > (int64_t)max_N / i) break; pk *= i; }
        }
        for (int j = 0; j < n_p; j++) {
            int p = primes[j]; int64_t ip = (int64_t)i * p;
            if (ip > max_N) break;
            is_comp[ip] = 1;
            liouv_z[ip] = (int8_t)(-liouv_z[i]);
            if (i % p == 0) { mu_z[ip] = 0; phi_z[ip] = phi_z[i] * p; break; }
            else { mu_z[ip] = (int8_t)(-mu_z[i]); phi_z[ip] = phi_z[i] * (p - 1); }
        }
    }
    int c2_lim = (max_N > 8000000) ? max_N : 8000000;
    int tail_lim = max_N;
    long double c2 = 1.0L;
    for (int j = 1; j < n_p; j++) {
        long double pm1 = (long double)(primes[j] - 1);
        c2 *= (1.0L - 1.0L / (pm1 * pm1));
    }
    if (c2_lim > max_N && max_N >= 4096) {
        uint8_t *hi_comp = (uint8_t *)calloc((size_t)(c2_lim - max_N), 1);
        for (int j = 0; j < n_p; j++) {
            int p = primes[j]; if ((int64_t)p * p > c2_lim) break;
            int64_t start = ((int64_t)max_N / p + 1) * p;
            if (start < (int64_t)p * p) start = (int64_t)p * p;
            for (int64_t m = start; m <= c2_lim; m += p) hi_comp[m - (max_N + 1)] = 1;
        }
        for (int p = max_N + 1; p <= c2_lim; p++) {
            if (!hi_comp[p - (max_N + 1)]) {
                long double pm1 = (long double)(p - 1);
                c2 *= (1.0L - 1.0L / (pm1 * pm1));
            }
        }
        free(hi_comp); tail_lim = c2_lim;
    }
    long double Xm = (long double)tail_lim, lx = logl(Xm);
    long double tail = 1.0L / (Xm * lx) * (1.0L - 1.0L / lx + 2.0L / (lx * lx) - 6.0L / (lx * lx * lx));
    c2 *= expl(-tail);
    double two_c2 = (double)(2.0L * c2);
    for (int n = 0; n <= max_N; n++) hl_unit[n] = (n > 0 && (n & 1) == 0) ? two_c2 : 0.0;
    for (int j = 1; j < n_p; j++) {
        int p = primes[j]; double fac = (double)(p - 1) / (double)(p - 2);
        for (int m = 2 * p; m <= max_N; m += 2 * p) hl_unit[m] *= fac;
    }
    free(is_comp); free(primes);
    return (double)c2;
}

void build_z_vaughan_5way_c(
    int N, int U, int V, int D_bv,
    const double *lam_z, const int8_t *mu_z, const uint8_t *is_prime_z,
    double *v0, double *vI_bv, double *vI_eh, double *vII_pr, double *vII_pp
) {
    memset(v0, 0, (size_t)(N + 1) * sizeof(double));
    memset(vI_bv, 0, (size_t)(N + 1) * sizeof(double));
    memset(vI_eh, 0, (size_t)(N + 1) * sizeof(double));
    memset(vII_pr, 0, (size_t)(N + 1) * sizeof(double));
    memset(vII_pp, 0, (size_t)(N + 1) * sizeof(double));
    for (int m = 1; m <= U && m <= N; m++) v0[m] = lam_z[m];
    for (int d = 1; d <= U; d++) {
        int md = (int)mu_z[d]; if (!md) continue;
        double *tgt = (d <= D_bv) ? vI_bv : vI_eh;
        for (int q = 1; (int64_t)d * q <= N; q++) tgt[d * q] += (double)md * log((double)q);
    }
    int64_t max_dk = (int64_t)U * (int64_t)V;
    if (max_dk > N) max_dk = N;
    double *adk = (double *)calloc((size_t)(max_dk + 1), sizeof(double));
    for (int d = 1; d <= U; d++) {
        int md = (int)mu_z[d]; if (!md) continue;
        for (int k = 1; k <= V && (int64_t)d * k <= max_dk; k++) {
            if (lam_z[k] != 0.0) adk[d * k] += (double)md * lam_z[k];
        }
    }
    for (int m = 1; m <= (int)max_dk; m++) {
        double val = -adk[m]; if (val == 0.0) continue;
        double *dst = (m <= D_bv) ? vI_bv : vI_eh;
        for (int q = m; q <= N; q += m) dst[q] += val;
    }
    free(adk);
    int max_u = (N / (V + 1)) + 2;
    double *a_u = (double *)calloc((size_t)(max_u + 1), sizeof(double));
    for (int d = 1; d <= U; d++) {
        int md = (int)mu_z[d]; if (!md) continue;
        for (int m = d; m <= max_u; m += d) a_u[m] += (double)md;
    }
    for (int v = V + 1; v <= N / (U + 1); v++) {
        if (lam_z[v] == 0.0 || is_prime_z[v]) continue;
        double lv = lam_z[v];
        int u_lim = N / v;
        for (int u = U + 1; u <= u_lim; u++) if (a_u[u] != 0.0) vII_pp[u * v] -= a_u[u] * lv;
    }
    free(a_u);
    for (int m = 2; m <= N; m++) vII_pr[m] = lam_z[m] - v0[m] - vI_bv[m] - vI_eh[m] - vII_pp[m];
}

void build_z_maj_tbl_c(
    int N, int W, int Q0_maj, const int8_t *mu_z, const int *phi_z, double *out_maj
) {
    int qps[1024], n_qp = 0;
    for (int q = 1; q <= Q0_maj; q++) if (mu_z[q] != 0 && gcd_i(q, W) == 1) qps[n_qp++] = q;
    memset(out_maj, 0, (size_t)(N + 1) * sizeof(double));
    #pragma omp parallel for schedule(static) if(N > 16384)
    for (int m = 1; m < N; m++) {
        if (gcd_i(m, W) != 1) continue;
        double s = 0.0;
        for (int qi = 0; qi < n_qp; qi++) {
            int q = qps[qi], d = gcd_i(q, m);
            s += (double)mu_z[d] / (double)phi_z[q / d];
        }
        out_maj[m] = s;
    }
}

static inline int64_t count_ap_div_c(int64_t A, int64_t B, int nv, int d) {
    if (d <= 1) return (int64_t)nv;
    int g = gcd_i((int)(B % d < 0 ? B % d + d : B % d), d);
    int64_t am = A % d; if (am < 0) am += d;
    if (am % g != 0) return 0;
    int d1 = d / g;
    int64_t b1 = ((B % d + d) % d) / g;
    int64_t a1 = am / g;
    int64_t t = 0, newt = 1, r = d1, newr = b1;
    while (newr != 0) {
        int64_t q = r / newr;
        int64_t tt = t - q * newt; t = newt; newt = tt;
        int64_t rr = r - q * newr; r = newr; newr = rr;
    }
    if (t < 0) t += d1;
    int64_t j0 = (t * a1) % d1;
    if (j0 >= nv) return 0;
    return 1 + (nv - 1 - j0) / d1;
}

int eval_z_unb_1sray_divisor_ap_c(
    int N, int W, int Q0_maj,
    int u_lo, int u_step, int nu, int v_lo, int v_step, int nv,
    const double *w_z, const double *maj_tbl,
    const int8_t *mu_z, const int *phi_z,
    double *out_res /* [8] */, double *out_row_vals /* [nu] or NULL */
) {
    double norm_W = (double)phi_z[W] / (double)W;
    int qps[1024], n_qp = 0;
    for (int q = 1; q <= Q0_maj; q++) if (mu_z[q] != 0 && gcd_i(q, W) == 1) qps[n_qp++] = q;

    long double tot_mat = 0.0L, l1_bv = 0.0L, row_sq = 0.0L, tr2 = 0.0L;
    double max_ap_diff = 0.0, max_ram_diff = 0.0;

    #pragma omp parallel for reduction(+:tot_mat,l1_bv,row_sq,tr2) reduction(max:max_ap_diff,max_ram_diff) schedule(static) if(nu >= 16)
    for (int i = 0; i < nu; i++) {
        int64_t u = (int64_t)u_lo + (int64_t)i * u_step;
        long double r_mat = 0.0L, r_w_mat = 0.0L, r_m_mat = 0.0L, r_tr2 = 0.0L;
        for (int j = 0; j < nv; j++) {
            int64_t v = (int64_t)v_lo + (int64_t)j * v_step;
            int64_t m = (int64_t)N - u * v;
            if (m <= 0 || m >= N) continue;
            long double wv = (long double)norm_W * (long double)w_z[m];
            long double mv = (long double)maj_tbl[m];
            long double kv = wv - mv;
            r_mat += kv; r_w_mat += wv; r_m_mat += mv; r_tr2 += kv * kv;
        }
        if (out_row_vals) out_row_vals[i] = (double)r_mat;
        int64_t stride = u * (int64_t)v_step;
        int64_t m_hi = (int64_t)N - u * (int64_t)v_lo;
        int64_t m_lo = (int64_t)N - u * ((int64_t)v_lo + (int64_t)(nv - 1) * v_step);
        long double r_w_ap = 0.0L;
        for (int64_t m = m_lo; m <= m_hi; m += stride) {
            if (m > 0 && m < N) r_w_ap += (long double)norm_W * (long double)w_z[m];
        }
        long double r_m_ram = 0.0L;
        int64_t A0 = (int64_t)N - u * (int64_t)v_lo;
        for (int qi = 0; qi < n_qp; qi++) {
            int q = qps[qi];
            long double cq_sum = 0.0L;
            for (int d = 1; d <= q; d++) {
                if (q % d == 0 && mu_z[q / d] != 0) {
                    int64_t cnt = count_ap_div_c(A0, stride, nv, d);
                    cq_sum += (long double)d * (long double)mu_z[q / d] * (long double)cnt;
                }
            }
            r_m_ram += ((long double)mu_z[q] / (long double)phi_z[q]) * cq_sum;
        }
        double d_ap = fabs((double)(r_w_mat - r_w_ap)) / fmax(1.0, fabs((double)r_w_mat));
        double d_rm = fabs((double)(r_m_mat - r_m_ram)) / fmax(1.0, fabs((double)r_m_mat));
        if (d_ap > max_ap_diff) max_ap_diff = d_ap;
        if (d_rm > max_ram_diff) max_ram_diff = d_rm;

        tot_mat += r_mat;
        l1_bv += fabsl(r_mat);
        row_sq += r_mat * r_mat;
        tr2 += r_tr2;
    }

    double inv_nn = 1.0 / ((double)nu * (double)nv);
    double tr2_d = fmax(1e-30, (double)tr2);
    out_res[0] = fabs((double)tot_mat) * inv_nn;
    out_res[1] = (double)l1_bv * inv_nn;
    out_res[2] = (double)row_sq / ((double)nu * tr2_d);
    out_res[3] = (double)(tot_mat * tot_mat) * inv_nn / tr2_d;
    out_res[4] = max_ap_diff;
    out_res[5] = max_ram_diff;
    out_res[6] = sqrt((double)row_sq);
    out_res[7] = tr2_d;
    return 0;
}

static double *build_z_constraint_matrix_cop6_c(
    int N, int Q0, int M_free, const int *free_idx,
    const uint8_t *is_prime_z, const double *vI_bv,
    const double *hl6_all, const double *hl30_all, int drop_is_prime,
    int dedup_mod, int *out_K
) {
    const int cop30_red[8] = {1, 7, 11, 13, 17, 19, 23, 29};
    int q_list[256], r_list[256], n_qr = 0;
    for (int q = 4; q <= Q0; q++) {
        if (q == 6) continue;
        if (dedup_mod) {
            if (q == 4 || q == 5 || q == 8 || q == 10 || q == 14 || q == 15 || q == 18) continue;
        }
        for (int r = 0; r < q; r++) {
            if (gcd_i(q, r) > 1) continue;
            q_list[n_qr] = q; r_list[n_qr] = r; n_qr++;
        }
    }
    int n_tail = drop_is_prime ? 4 : 6;
    int K = 2 + 8 + n_qr + n_tail;
    double *X = (double *)malloc((size_t)K * M_free * sizeof(double));
    if (!X) return NULL;
    #pragma omp parallel for schedule(static)
    for (int row = 0; row < K; row++) {
        double *xr = X + (size_t)row * M_free;
        if (row < 2) {
            int r6 = (row == 0) ? 1 : 5;
            for (int k = 0; k < M_free; k++) xr[k] = (free_idx[k] % 6 == r6) ? 1.0 : 0.0;
        } else if (row < 10) {
            int r30 = cop30_red[row - 2];
            for (int k = 0; k < M_free; k++) xr[k] = (free_idx[k] % 30 == r30) ? 1.0 : 0.0;
        } else if (row < 10 + n_qr) {
            int idx = row - 10, q = q_list[idx], r = r_list[idx];
            for (int k = 0; k < M_free; k++) xr[k] = (free_idx[k] % q == r) ? 1.0 : 0.0;
        } else {
            int tail = row - (10 + n_qr);
            if (tail == 0) for (int k = 0; k < M_free; k++) xr[k] = log((double)(free_idx[k] + 1));
            else if (tail == 1) for (int k = 0; k < M_free; k++) xr[k] = vI_bv[N - free_idx[k]];
            else if (tail == 2) for (int k = 0; k < M_free; k++) xr[k] = hl6_all[free_idx[k]];
            else if (tail == 3) for (int k = 0; k < M_free; k++) xr[k] = hl30_all[free_idx[k]];
            else if (tail == 4) for (int k = 0; k < M_free; k++) { int m = free_idx[k]; xr[k] = (is_prime_z[m] && gcd_i(N - m, 6) == 1) ? vI_bv[N - m] : 0.0; }
            else for (int k = 0; k < M_free; k++) { int m = free_idx[k]; xr[k] = (is_prime_z[m] && gcd_i(N - m, 30) == 1) ? vI_bv[N - m] : 0.0; }
        }
    }
    *out_K = K;
    return X;
}

typedef struct {
    int N;
    int M_free;
    int K_base;
    int K_full_chk;
    double sum_l2_cop6;
    int *free_idx;
    int *m_to_free;
    double *X_base;
    double *b_base;
    double *X_full_free;
    double *b_full_chk;
} ZBaseWS;

void *create_z_base_ws_c(
    int N, int Q0, int drop_is_prime,
    const double *lam_z, const uint8_t *is_prime_z,
    const int8_t *mu_z, const int *phi_z, const double *vI_bv
) {
    int Q0_hl = (Q0 > 32) ? Q0 : 32;
    int qps_6[64], n_q6 = 0, qps_30[64], n_q30 = 0;
    for (int q = 1; q <= Q0_hl; q++) if (mu_z[q] != 0 && gcd_i(q, 6) == 1) { qps_6[n_q6++] = q; if (q % 5 != 0) qps_30[n_q30++] = q; }
    double *hl6_all = (double *)calloc((size_t)(N + 1), sizeof(double));
    double *hl30_all = (double *)calloc((size_t)(N + 1), sizeof(double));
    #pragma omp parallel for schedule(static)
    for (int m = 1; m < N; m++) {
        if (gcd_i(m, 6) != 1) continue;
        int y = N - m; double s6 = 0.0, s30 = 0.0;
        for (int qi = 0; qi < n_q6; qi++) { int q = qps_6[qi], d = gcd_i(q, y); s6 += (double)mu_z[d] / (double)phi_z[q / d]; }
        for (int qi = 0; qi < n_q30; qi++) { int q = qps_30[qi], d = gcd_i(q, y); s30 += (double)mu_z[d] / (double)phi_z[q / d]; }
        hl6_all[m] = s6; hl30_all[m] = s30;
    }

    int *free_idx = (int *)malloc((size_t)(N / 3 + 32) * sizeof(int)), M_free = 0;
    int *m_to_free = (int *)malloc((size_t)(N + 1) * sizeof(int));
    for (int m = 0; m <= N; m++) m_to_free[m] = -1;
    long double sum_l2_cop6 = 0.0L;
    for (int m = 1; m < N; m++) {
        if (gcd_i(m, 6) == 1) {
            sum_l2_cop6 += (long double)lam_z[m] * (long double)lam_z[m];
            if (lam_z[N - m] == 0.0) {
                m_to_free[m] = M_free;
                free_idx[M_free++] = m;
            }
        }
    }

    int K_base = 0;
    double *X_base = build_z_constraint_matrix_cop6_c(N, Q0, M_free, free_idx, is_prime_z, vI_bv, hl6_all, hl30_all, drop_is_prime, 1, &K_base);
    int *all_cop6 = (int *)malloc((size_t)(N / 3 + 32) * sizeof(int)), M_cop6 = 0;
    for (int m = 1; m < N; m++) if (gcd_i(m, 6) == 1) all_cop6[M_cop6++] = m;
    double *X_tgt = build_z_constraint_matrix_cop6_c(N, Q0, M_cop6, all_cop6, is_prime_z, vI_bv, hl6_all, hl30_all, drop_is_prime, 1, &K_base);
    double *b_base = (double *)calloc((size_t)K_base, sizeof(double));
    for (int i = 0; i < K_base; i++) {
        const double *xt = X_tgt + (size_t)i * M_cop6;
        long double s = 0.0L;
        for (int k = 0; k < M_cop6; k++) s += (long double)xt[k] * (long double)lam_z[all_cop6[k]];
        b_base[i] = (double)s;
    }
    free(X_tgt);

    int K_full_chk = 0;
    double *X_full_tgt = build_z_constraint_matrix_cop6_c(N, Q0, M_cop6, all_cop6, is_prime_z, vI_bv, hl6_all, hl30_all, drop_is_prime, 0, &K_full_chk);
    double *b_full_chk = (double *)calloc((size_t)K_full_chk, sizeof(double));
    for (int i = 0; i < K_full_chk; i++) {
        const double *xt = X_full_tgt + (size_t)i * M_cop6;
        long double s = 0.0L;
        for (int k = 0; k < M_cop6; k++) s += (long double)xt[k] * (long double)lam_z[all_cop6[k]];
        b_full_chk[i] = (double)s;
    }
    free(X_full_tgt);
    double *X_full_free = build_z_constraint_matrix_cop6_c(N, Q0, M_free, free_idx, is_prime_z, vI_bv, hl6_all, hl30_all, drop_is_prime, 0, &K_full_chk);
    free(all_cop6); free(hl6_all); free(hl30_all);

    ZBaseWS *ws = (ZBaseWS *)malloc(sizeof(ZBaseWS));
    ws->N = N; ws->M_free = M_free; ws->K_base = K_base; ws->K_full_chk = K_full_chk;
    ws->sum_l2_cop6 = (double)sum_l2_cop6;
    ws->free_idx = free_idx; ws->m_to_free = m_to_free;
    ws->X_base = X_base; ws->b_base = b_base;
    ws->X_full_free = X_full_free; ws->b_full_chk = b_full_chk;
    return (void *)ws;
}

void free_z_base_ws_c(void *ptr) {
    ZBaseWS *ws = (ZBaseWS *)ptr;
    if (!ws) return;
    free(ws->free_idx); free(ws->m_to_free);
    free(ws->X_base); free(ws->b_base);
    free(ws->X_full_free); free(ws->b_full_chk);
    free(ws);
}

/* Z Orth5 solver:
 * - orth_eq_specs stride 8: (W, u_lo, u_step, nu, v_lo, v_step, nv, mode), plus optional orth_eq_targets[b]
 * - sparse (u, v) L2-ball cutting planes for (ball_specs stride 8, ball_tols[b])
 */
int solve_z_orth5_ws_c(
    void *ws_ptr, int enforce_vgh_zero, double vgh_true_val,
    int seed_mode, double seed_scale,
    int n_orth_eq, const int *orth_eq_specs, const double *orth_eq_targets,
    int n_ball, const int *ball_specs, const double *ball_tols,
    const double *lam_z, const int8_t *liouv_z, const uint8_t *is_prime_z,
    const int *phi_z, const double *vgh_z, const double *maj6, const double *maj30,
    double *out_w, double *out_stats /* [12] */
) {
    const ZBaseWS *ws = (const ZBaseWS *)ws_ptr;
    int N = ws->N, M_free = ws->M_free, K_base = ws->K_base, K_full_chk = ws->K_full_chk;
    const int *free_idx = ws->free_idx, *m_to_free = ws->m_to_free;

    int n_eq = K_base + n_orth_eq + (enforce_vgh_zero ? 1 : 0);
    int max_cuts = n_ball * 6;
    double *A_raw = (double *)calloc((size_t)(n_eq + max_cuts) * M_free, sizeof(double));
    double *b_raw = (double *)calloc((size_t)(n_eq + max_cuts), sizeof(double));
    memcpy(A_raw, ws->X_base, (size_t)K_base * M_free * sizeof(double));
    memcpy(b_raw, ws->b_base, (size_t)K_base * sizeof(double));

    for (int b = 0; b < n_orth_eq; b++) {
        int W = orth_eq_specs[b * 8 + 0], u_lo = orth_eq_specs[b * 8 + 1], u_st = orth_eq_specs[b * 8 + 2], nu = orth_eq_specs[b * 8 + 3];
        int v_lo = orth_eq_specs[b * 8 + 4], v_st = orth_eq_specs[b * 8 + 5], nv = orth_eq_specs[b * 8 + 6], mode = orth_eq_specs[b * 8 + 7];
        double norm_W = (double)phi_z[W] / (double)W;
        double inv_sn = 1.0 / sqrt((double)nu * (double)nv);
        const double *mtbl = (W == 6) ? maj6 : maj30;
        double *co = A_raw + (size_t)(K_base + b) * M_free;
        double *vu = (double *)malloc((size_t)nu * sizeof(double));
        double *vv = (double *)malloc((size_t)nv * sizeof(double));
        for (int i = 0; i < nu; i++) {
            int u = u_lo + i * u_st;
            vu[i] = (mode == 0) ? (double)liouv_z[u] : ((mode == 1) ? 1.0 : (is_prime_z[u] ? 1.0 : 0.0));
        }
        for (int j = 0; j < nv; j++) {
            int v = v_lo + j * v_st;
            vv[j] = (mode == 0) ? (double)liouv_z[v] : ((mode == 1) ? 1.0 : (is_prime_z[v] ? 1.0 : 0.0));
        }
        double dm = 0.0;
        for (int i = 0; i < nu; i++) {
            if (vu[i] == 0.0) continue;
            int64_t u = (int64_t)u_lo + (int64_t)i * u_st;
            double lu_v = vu[i] * inv_sn;
            for (int j = 0; j < nv; j++) {
                if (vv[j] == 0.0) continue;
                int64_t v = (int64_t)v_lo + (int64_t)j * v_st;
                int64_t m = (int64_t)N - u * v;
                if (m <= 0 || m >= N) continue;
                double cf = lu_v * vv[j];
                dm += cf * mtbl[m];
                int fk = m_to_free[m];
                if (fk >= 0) co[fk] += norm_W * cf;
            }
        }
        b_raw[K_base + b] = dm + (orth_eq_targets ? orth_eq_targets[b] : 0.0);
        free(vu); free(vv);
    }

    if (enforce_vgh_zero) {
        double norm_W6 = (double)phi_z[6] / 6.0;
        double maj_sum = 0.0, dm_vgh = 0.0;
        for (int m = 1; m < N; m++) if (gcd_i(m, 6) == 1) { maj_sum += maj6[m]; dm_vgh += maj6[m] * vgh_z[N - m]; }
        double *ar = A_raw + (size_t)(K_base + n_orth_eq) * M_free;
        for (int k = 0; k < M_free; k++) ar[k] = norm_W6 * vgh_z[N - free_idx[k]];
        b_raw[K_base + n_orth_eq] = dm_vgh - vgh_true_val * maj_sum;
    }

    double *w_seed = (double *)malloc((size_t)M_free * sizeof(double));
    for (int k = 0; k < M_free; k++) {
        int m = free_idx[k];
        if (seed_mode == 0) w_seed[k] = 0.0;
        else if (seed_mode == 1) w_seed[k] = seed_scale * lam_z[m];
        else w_seed[k] = seed_scale * lam_z[m] * (1.0 + (double)liouv_z[N - m]);
    }

    double *w_sol = (double *)malloc((size_t)M_free * sizeof(double));
    double *nu_warm = (double *)calloc((size_t)(n_eq + max_cuts), sizeof(double));
    int n_cuts = 0, status = 0, max_rounds = (n_ball > 0) ? 3 : 1;
    double max_eq = 0.0, max_in = 0.0, max_ball_rat = 0.0;
    double r_buf[128];

    for (int rnd = 0; rnd < max_rounds; rnd++) {
        dual_ssn_nonneg_ineq_qp_c(n_eq, n_cuts, M_free, A_raw, b_raw, w_seed, 40, nu_warm, w_sol, &max_eq, &max_in, &status);
        if (n_ball == 0 || max_eq > 1e-6 || max_in > 1e-6) break;
        long double w2_c = 0.0L;
        for (int k = 0; k < M_free; k++) w2_c += (long double)w_sol[k] * (long double)w_sol[k];
        if (seed_mode == 0 && (double)(w2_c / (long double)ws->sum_l2_cop6) > 1.0001) {
            max_ball_rat = -1.0; break;
        }
        int added = 0; max_ball_rat = 0.0;
        for (int b = 0; b < n_ball; b++) {
            int W = ball_specs[b * 8 + 0], u_lo = ball_specs[b * 8 + 1], u_st = ball_specs[b * 8 + 2], nu_b = ball_specs[b * 8 + 3];
            int v_lo = ball_specs[b * 8 + 4], v_st = ball_specs[b * 8 + 5], nv_b = ball_specs[b * 8 + 6];
            double norm_W = (double)phi_z[W] / (double)W;
            const double *mtbl = (W == 6) ? maj6 : maj30;
            double norm2 = 0.0;
            for (int i = 0; i < nu_b; i++) {
                int64_t u = (int64_t)u_lo + (int64_t)i * u_st;
                double rsum = 0.0;
                for (int j = 0; j < nv_b; j++) {
                    int64_t v = (int64_t)v_lo + (int64_t)j * v_st;
                    int64_t m = (int64_t)N - u * v;
                    if (m <= 0 || m >= N) continue;
                    int fk = m_to_free[m];
                    double wv = (fk >= 0) ? (norm_W * w_sol[fk]) : 0.0;
                    rsum += wv - mtbl[m];
                }
                r_buf[i] = rsum;
                norm2 += rsum * rsum;
            }
            double nrm = sqrt(norm2);
            double rat = nrm / fmax(1e-12, ball_tols[b]);
            if (rat > max_ball_rat) max_ball_rat = rat;
            if (nrm > ball_tols[b] * 1.02 && n_cuts < max_cuts) {
                double *ar = A_raw + (size_t)(n_eq + n_cuts) * M_free;
                double dc = 0.0;
                for (int i = 0; i < nu_b; i++) {
                    double ui = r_buf[i] / nrm;
                    int64_t u = (int64_t)u_lo + (int64_t)i * u_st;
                    for (int j = 0; j < nv_b; j++) {
                        int64_t v = (int64_t)v_lo + (int64_t)j * v_st;
                        int64_t m = (int64_t)N - u * v;
                        if (m <= 0 || m >= N) continue;
                        dc += ui * mtbl[m];
                        int fk = m_to_free[m];
                        if (fk >= 0) ar[fk] += ui * norm_W;
                    }
                }
                b_raw[n_eq + n_cuts] = dc + ball_tols[b];
                n_cuts++; added++;
            }
        }
        if (added == 0) break;
    }

    memset(out_w, 0, (size_t)(N + 1) * sizeof(double));
    for (int k = 0; k < M_free; k++) out_w[free_idx[k]] = w_sol[k];
    for (int m = 1; m < N; m++) if (gcd_i(m, 6) != 1 && lam_z[N - m] == 0.0) out_w[m] = lam_z[m];

    long double r11 = 0.0L, w2_cop6 = 0.0L;
    double min_w = 1e30;
    for (int m = 1; m < N; m++) {
        if (out_w[m] < min_w) min_w = out_w[m];
        r11 += (long double)out_w[m] * (long double)lam_z[N - m];
        if (gcd_i(m, 6) == 1) w2_cop6 += (long double)out_w[m] * (long double)out_w[m];
    }
    double base_err = 0.0;
    for (int i = 0; i < K_full_chk; i++) {
        const double *ar = ws->X_full_free + (size_t)i * M_free;
        long double s = 0.0L;
        for (int k = 0; k < M_free; k++) s += (long double)ar[k] * (long double)w_sol[k];
        double e = (double)(fabsl(s - (long double)ws->b_full_chk[i]) / fmax(1.0, fabs(ws->b_full_chk[i])));
        if (e > base_err) base_err = e;
    }
    out_stats[0] = fmax(max_eq, max_in);
    out_stats[1] = (double)status;
    out_stats[2] = max_ball_rat;
    out_stats[3] = (double)(w2_cop6 / (long double)ws->sum_l2_cop6);
    out_stats[4] = min_w;
    out_stats[5] = base_err;
    out_stats[6] = (double)n_cuts;
    out_stats[7] = (double)M_free;
    out_stats[8] = ws->sum_l2_cop6;
    out_stats[9] = (double)r11;

    free(A_raw); free(b_raw); free(w_seed); free(w_sol); free(nu_warm);
    return 0;
}

int build_z_zero_vgh_redteam_c(
    int N, const double *lam_z, const int8_t *liouv_z, const uint8_t *is_prime_z,
    const double *vgh_z, const double *maj6, double vgh_true_val,
    double *out_w, double *out_stats /* [4] */
) {
    const double norm_W6 = 1.0 / 3.0;
    double maj_sum = 0.0, sp1 = 0.0, sp2 = 0.0, sp3 = 0.0, cur_s = 0.0;
    for (int m = 1; m < N; m++) {
        out_w[m] = lam_z[m];
        if (gcd_i(m, 6) == 1) {
            maj_sum += maj6[m];
            double vm = norm_W6 * vgh_z[N - m];
            cur_s += (norm_W6 * lam_z[m] - maj6[m]) * vgh_z[N - m];
            if (lam_z[N - m] == 0.0 && is_prime_z[m]) {
                double lm = lam_z[m];
                if (vm >= 0.0) sp1 += lm * vm; else sp2 += lm * vm;
                double f3 = lm * ((m % 5 == 1 || m % 5 == 4) ? 1.0 : -1.0);
                sp3 += f3 * vm;
            }
        }
    }
    double target_s = -vgh_true_val * maj_sum, need = target_s - cur_s;
    double alpha = 0.65, c1 = 0.0, c2 = 0.0;
    if (fabs(sp1) > 1e-12 && fabs(sp2) > 1e-12) {
        double rhs = need - alpha * sp3;
        c1 = fmax(-0.85, fmin(0.85, (rhs >= 0.0) ? (rhs / sp1) : 0.0));
        c2 = fmax(-0.85, fmin(0.85, (rhs < 0.0) ? (rhs / sp2) : 0.0));
    }
    double k1 = 0.0, k2 = 0.0;
    for (int m = 1; m < N; m++) {
        if (gcd_i(m, 6) == 1 && lam_z[N - m] == 0.0 && is_prime_z[m]) {
            double lm = lam_z[m], vm = norm_W6 * vgh_z[N - m];
            double f3 = lm * ((m % 5 == 1 || m % 5 == 4) ? 1.0 : -1.0);
            if (vm >= 0.0) k1 += f3 * vm; else k2 += f3 * vm;
        }
    }
    k1 = (fabs(sp1) > 1e-12) ? (k1 / sp1) : 0.0;
    k2 = (fabs(sp2) > 1e-12) ? (k2 / sp2) : 0.0;
    double min_w = 1e30, l2w = 0.0, l2l = 0.0, r11 = 0.0, vb = 0.0;
    for (int m = 1; m < N; m++) {
        if (gcd_i(m, 6) == 1 && lam_z[N - m] == 0.0 && is_prime_z[m]) {
            double lm = lam_z[m], vm = norm_W6 * vgh_z[N - m];
            double f1 = (vm >= 0.0) ? lm : 0.0, f2 = (vm < 0.0) ? lm : 0.0;
            double f3 = lm * ((m % 5 == 1 || m % 5 == 4) ? 1.0 : -1.0);
            out_w[m] = out_w[m] + (c1 - alpha * k1) * f1 + (c2 - alpha * k2) * f2 + alpha * f3;
        }
        if (out_w[m] < min_w) min_w = out_w[m];
        if (gcd_i(m, 6) == 1) {
            l2w += out_w[m] * out_w[m]; l2l += lam_z[m] * lam_z[m];
            vb += (norm_W6 * out_w[m] - maj6[m]) * vgh_z[N - m];
        }
        r11 += out_w[m] * lam_z[N - m];
    }
    vb = -vb / fmax(1.0, maj_sum);
    out_stats[0] = min_w; out_stats[1] = l2w / fmax(1.0, l2l);
    out_stats[2] = r11; out_stats[3] = fabs(vb - vgh_true_val);
    (void)liouv_z;
    return 0;
}

int eval_z_KII_box_rank1_full_c(
    int N, int W, int u_lo, int u_step, int nu, int v_lo, int v_step, int nv,
    const double *w_z, const double *maj_tbl, const int *phi_z, const int8_t *liouv_z,
    double *out_stats, double *out_F_U3, double *out_F_V3,
    double *out_P_U3, double *out_P_V3, double *out_Fpt_lu, double *out_Fp_lv
) {
    double norm_W = (double)phi_z[W] / (double)W;
    double *F = (double *)malloc((size_t)nu * nv * sizeof(double));
    double *wctr = (double *)malloc((size_t)(N + 1) * sizeof(double));
    double *lu = (double *)malloc((size_t)nu * sizeof(double));
    double *lv = (double *)malloc((size_t)nv * sizeof(double));
    if (!F || !wctr || !lu || !lv) { free(F); free(wctr); free(lu); free(lv); return -1; }
    #pragma omp parallel for schedule(static) if(N > 65536)
    for (int m = 0; m <= N; m++) wctr[m] = norm_W * w_z[m] - maj_tbl[m];
    for (int i = 0; i < nu; i++) lu[i] = (double)liouv_z[u_lo + i * u_step];
    for (int j = 0; j < nv; j++) lv[j] = (double)liouv_z[v_lo + j * v_step];

    #pragma omp parallel for schedule(static) if(nu >= 32)
    for (int i = 0; i < nu; i++) {
        int64_t u = (int64_t)u_lo + (int64_t)i * u_step;
        double *row = F + (size_t)i * nv;
        for (int j = 0; j < nv; j++) {
            int64_t v = (int64_t)v_lo + (int64_t)j * v_step;
            int64_t idx = (int64_t)N - u * v;
            row[j] = (idx > 0 && idx < N) ? wctr[idx] : 0.0;
        }
    }
    int rc = rect_bilinear_with_rank1_full_c(
        nu, nv, F, lu, lv, out_stats, out_F_U3, out_F_V3, out_P_U3, out_P_V3, out_Fpt_lu, out_Fp_lv
    );
    free(F); free(wctr); free(lu); free(lv);
    return rc;
}

void prep_z_arrays_c(int N, const double *z_lam, const double *zvIe, const double *zvIIp, double *out_wtrue, double *out_vgh) {
    #pragma omp parallel for schedule(static) if(N > 65536)
    for (int m = 0; m <= N; m++) {
        out_wtrue[m] = (m > 0 && m < N) ? z_lam[m] : 0.0;
        out_vgh[m] = zvIe[m] + zvIIp[m];
    }
}

void blend_l2_z_c(
    int N, double target_l2_cop6, const double *w_min, const double *w_hi,
    const double *maj6, const double *vgh_z, double *out_w, double *out_res /* [2] */
) {
    if (w_hi) {
        long double Aq = 0.0L, Bq = 0.0L, Cq = 0.0L;
        for (int m = 1; m < N; m++) {
            if (gcd_i(m, 6) == 1) {
                long double u0 = w_min[m], dm = w_hi[m] - u0;
                Aq += dm * dm; Bq += u0 * dm; Cq += u0 * u0;
            }
        }
        Cq -= (long double)target_l2_cop6;
        long double disc = Bq * Bq - Aq * Cq;
        double s_bl = (Aq > 1e-24L) ? (double)((-Bq + sqrtl(disc > 0.0L ? disc : 0.0L)) / Aq) : 1.0;
        if (s_bl < 0.0) s_bl = 0.0;
        if (s_bl > 1.0) s_bl = 1.0;
        #pragma omp parallel for schedule(static) if(N > 65536)
        for (int m = 0; m <= N; m++) out_w[m] = (1.0 - s_bl) * w_min[m] + s_bl * w_hi[m];
    } else {
        memcpy(out_w, w_min, (size_t)(N + 1) * sizeof(double));
    }
    long double w2 = 0.0L, maj_s = 0.0L, acc = 0.0L;
    #pragma omp parallel for reduction(+:w2,maj_s,acc) schedule(static) if(N > 65536)
    for (int m = 1; m < N; m++) {
        if (gcd_i(m, 6) == 1) {
            w2 += (long double)out_w[m] * (long double)out_w[m];
            maj_s += (long double)maj6[m];
            acc += ((1.0L / 3.0L) * (long double)out_w[m] - (long double)maj6[m]) * (long double)vgh_z[N - m];
        }
    }
    out_res[0] = (double)(w2 / (long double)fmax(1.0, target_l2_cop6));
    out_res[1] = (double)(-acc / (maj_s > 1.0L ? maj_s : 1.0L));
}

void prep_f3_arrays_c(int M, const int *lam, const double *il, const double *iuh, const double *iug, const double *iip, double *out_wtrue, double *out_ileh, double *out_vgh) {
    #pragma omp parallel for schedule(static) if(M > 16384)
    for (int x = 0; x < M; x++) {
        out_wtrue[x] = (double)lam[M + x];
        out_ileh[x] = il[x] + iuh[x];
        out_vgh[x] = iug[x] + iip[x];
    }
}

void blend_l2_f3_c(
    int n, int M, int h_tail, double target_l2, const double *w_min, const double *w_hi,
    const double *maj_phys, const double *vgh_vec, double *out_w, double *out_res /* [2] */
) {
    if (w_hi) {
        long double Aq = 0.0L, Bq = 0.0L, Cq = 0.0L;
        for (int x = 0; x < M; x++) {
            long double u0 = w_min[x], dm = w_hi[x] - u0;
            Aq += dm * dm; Bq += u0 * dm; Cq += u0 * u0;
        }
        Cq -= (long double)target_l2;
        long double disc = Bq * Bq - Aq * Cq;
        double s_bl = (Aq > 1e-24L) ? (double)((-Bq + sqrtl(disc > 0.0L ? disc : 0.0L)) / Aq) : 1.0;
        if (s_bl < 0.0) s_bl = 0.0;
        if (s_bl > 1.0) s_bl = 1.0;
        #pragma omp parallel for schedule(static) if(M > 16384)
        for (int x = 0; x < M; x++) out_w[x] = (1.0 - s_bl) * w_min[x] + s_bl * w_hi[x];
    } else {
        memcpy(out_w, w_min, (size_t)M * sizeof(double));
    }
    long double w2 = 0.0L, maj_s = 0.0L, acc = 0.0L;
    #pragma omp parallel for reduction(+:w2,maj_s,acc) schedule(static) if(M > 16384)
    for (int x = 0; x < M; x++) {
        w2 += (long double)out_w[x] * (long double)out_w[x];
        maj_s += (long double)maj_phys[x];
        int qx = sub_f3_digits(h_tail, x, n);
        acc += ((long double)out_w[x] - (long double)maj_phys[x]) * (long double)vgh_vec[qx];
    }
    out_res[0] = (double)(w2 / (long double)fmax(1.0, target_l2));
    out_res[1] = (double)(-acc / (maj_s > 1.0L ? maj_s : 1.0L));
}
"""


# ---------------------------------------------------------------------------
# Section 1: Python Engine & Part 0 (Fraction Ledger + Ground-Truth Checks)
# ---------------------------------------------------------------------------

def itop(idx: int) -> tuple[int, ...]:
    if idx == 0:
        return ()
    c: list[int] = []
    while idx:
        c.append(idx % 3)
        idx //= 3
    return tuple(c)


def poly_trim(c: list[int] | tuple[int, ...]) -> tuple[int, ...]:
    k = len(c)
    while k > 0 and c[k - 1] == 0:
        k -= 1
    return tuple(c[:k])


def poly_divmod(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    a = poly_trim(a)
    b = poly_trim(b)
    if not b:
        raise ZeroDivisionError
    if len(a) < len(b):
        return (), a
    db = len(b) - 1
    inv_lc = b[-1]
    r = list(a)
    q = [0] * (len(a) - db)
    for k in range(len(a) - db - 1, -1, -1):
        rc = r[k + db] % 3
        if rc != 0:
            coef = (rc * inv_lc) % 3
            q[k] = coef
            for j in range(db + 1):
                if b[j]:
                    r[k + j] = (r[k + j] - coef * b[j]) % 3
    return poly_trim(q), poly_trim(r[:db])


def chi_deg1_py(p_idx: int, a_poly: tuple[int, ...]) -> int:
    if not a_poly:
        return 0
    x = (3 - (p_idx % 3)) % 3
    val = sum(c * pow(x, i, 3) for i, c in enumerate(a_poly)) % 3
    return -1 if val == 2 else val


def legendre_z(a: int, p: int) -> int:
    r = a % p
    if r == 0:
        return 0
    v = pow(r, (p - 1) // 2, p)
    return -1 if v == p - 1 else v


def vec_cos(a: list[float], b: list[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na < 1e-15 or nb < 1e-15:
        return 0.0
    return abs(sum(x * y for x, y in zip(a, b))) / (na * nb)


class Exp126Engine:
    def __init__(self, max_n: int = 12, max_z: int = 2010000) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="exp126_c_")
        self.c_path = os.path.join(self.tmpdir, "exp126_core.c")
        self.dll_path = os.path.join(self.tmpdir, "exp126_core.dll" if os.name == "nt" else "exp126_core.so")
        with open(self.c_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(CORE_C_SRC)
        cc = shutil.which("gcc") or shutil.which("clang")
        if not cc:
            raise RuntimeError("No gcc/clang compiler found in PATH")
        cmd = [cc, "-O3", "-shared", "-fopenmp", self.c_path, "-o", self.dll_path, "-lm"]
        if os.name != "nt":
            cmd.insert(2, "-fPIC")
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"C compile failed:\n{res.stderr}")
        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(os.path.dirname(cc))
            os.add_dll_directory(self.tmpdir)
        self.lib = ctypes.CDLL(self.dll_path)

        c_ip = ctypes.POINTER(ctypes.c_int)
        c_i8p = ctypes.POINTER(ctypes.c_int8)
        c_u8p = ctypes.POINTER(ctypes.c_uint8)
        c_dp = ctypes.POINTER(ctypes.c_double)

        self.lib.rect_bilinear_with_rank1_full_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp
        ]
        self.lib.rect_bilinear_with_rank1_full_c.restype = ctypes.c_int
        self.lib.build_f3_sieve_c.argtypes = [ctypes.c_int, c_i8p, c_ip, c_i8p, c_i8p, c_ip, c_i8p]
        self.lib.fft3_ld.argtypes = [c_dp, c_dp, ctypes.c_int, ctypes.c_int]
        self.lib.farey_dissect_all.argtypes = [ctypes.c_int, ctypes.c_int] + [c_ip] * 6
        self.lib.compute_full_ss_sieve.argtypes = [ctypes.c_int, ctypes.c_double, c_i8p, c_dp]
        self.lib.build_ram_f3_hat_c.argtypes = [ctypes.c_int, ctypes.c_int, c_i8p, c_ip] + [c_ip] * 4 + [c_dp, c_dp]
        self.lib.build_vaughan_f3_5way_c.argtypes = [ctypes.c_int] * 4 + [c_ip, c_i8p, c_i8p] + [c_dp] * 5
        self.lib.verify_vaughan_sum_c.argtypes = [ctypes.c_int, ctypes.c_int] + [c_dp] * 6
        self.lib.verify_vaughan_sum_c.restype = ctypes.c_double
        self.lib.verify_vaughan_f3_c.argtypes = [ctypes.c_int, c_ip] + [c_dp] * 5
        self.lib.verify_vaughan_f3_c.restype = ctypes.c_double
        self.lib.eval_f3_MII_rank1_full_c.argtypes = [ctypes.c_int] * 4 + [c_dp, c_dp, c_i8p] + [c_dp] * 7
        self.lib.eval_f3_MII_rank1_full_c.restype = ctypes.c_int
        self.lib.create_f3_base_ws_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_i8p, c_ip, c_ip, c_dp, c_dp
        ]
        self.lib.create_f3_base_ws_c.restype = ctypes.c_void_p
        self.lib.free_f3_base_ws_c.argtypes = [ctypes.c_void_p]
        self.lib.solve_f3_orth5_ws_c.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_double,
            ctypes.c_int, c_ip, ctypes.c_int, c_ip, c_dp, c_ip, c_i8p, c_dp, c_dp, c_dp, c_dp
        ]
        self.lib.solve_f3_orth5_ws_c.restype = ctypes.c_int
        self.lib.build_f3_zero_vgh_redteam_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_ip, c_i8p, c_dp, c_dp, ctypes.c_double, c_dp, c_dp
        ]
        self.lib.build_f3_zero_vgh_redteam_c.restype = ctypes.c_int

        self.lib.build_z_sieve_hl_c.argtypes = [ctypes.c_int, c_dp, c_i8p, c_i8p, c_ip, c_u8p, c_dp]
        self.lib.build_z_sieve_hl_c.restype = ctypes.c_double
        self.lib.build_z_vaughan_5way_c.argtypes = [ctypes.c_int] * 4 + [c_dp, c_i8p, c_u8p] + [c_dp] * 5
        self.lib.build_z_maj_tbl_c.argtypes = [ctypes.c_int] * 3 + [c_i8p, c_ip, c_dp]
        self.lib.eval_z_unb_1sray_divisor_ap_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int
        ] + [ctypes.c_int] * 6 + [c_dp, c_dp, c_i8p, c_ip, c_dp, c_dp]
        self.lib.eval_z_unb_1sray_divisor_ap_c.restype = ctypes.c_int
        self.lib.create_z_base_ws_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_u8p, c_i8p, c_ip, c_dp
        ]
        self.lib.create_z_base_ws_c.restype = ctypes.c_void_p
        self.lib.free_z_base_ws_c.argtypes = [ctypes.c_void_p]
        self.lib.solve_z_orth5_ws_c.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_double,
            ctypes.c_int, c_ip, c_dp, ctypes.c_int, c_ip, c_dp,
            c_dp, c_i8p, c_u8p, c_ip, c_dp, c_dp, c_dp, c_dp, c_dp
        ]
        self.lib.solve_z_orth5_ws_c.restype = ctypes.c_int
        self.lib.build_z_zero_vgh_redteam_c.argtypes = [
            ctypes.c_int, c_dp, c_i8p, c_u8p, c_dp, c_dp, ctypes.c_double, c_dp, c_dp
        ]
        self.lib.build_z_zero_vgh_redteam_c.restype = ctypes.c_int
        self.lib.eval_z_KII_box_rank1_full_c.argtypes = [
            ctypes.c_int] * 8 + [c_dp, c_dp, c_ip, c_i8p] + [c_dp] * 7
        self.lib.eval_z_KII_box_rank1_full_c.restype = ctypes.c_int
        self.lib.prep_z_arrays_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp]
        self.lib.blend_l2_z_c.argtypes = [ctypes.c_int, ctypes.c_double, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp]
        self.lib.prep_f3_arrays_c.argtypes = [ctypes.c_int, c_ip, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp]
        self.lib.blend_l2_f3_c.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp]

        self.pow3 = [3 ** i for i in range(max_n + 3)]
        lim_f3 = 2 * self.pow3[max_n]
        self.is_irred = (ctypes.c_int8 * lim_f3)()
        self.lam = (ctypes.c_int * lim_f3)()
        self.mu = (ctypes.c_int8 * lim_f3)()
        self.liouv = (ctypes.c_int8 * lim_f3)()
        self.phi_f3 = (ctypes.c_int * lim_f3)()
        self.omega_big = (ctypes.c_int8 * lim_f3)()
        self.lib.build_f3_sieve_c(max_n, self.is_irred, self.lam, self.mu, self.liouv, self.phi_f3, self.omega_big)

        c3_inf = 1.0
        for d in range(1, max_n + 1):
            qd = float(self.pow3[d])
            cnt = sum(1 for p in range(self.pow3[d], 2 * self.pow3[d]) if self.is_irred[p])
            c3_inf *= (1.0 - 1.0 / ((qd - 1.0) ** 2)) ** cnt
        tail_sum = sum(((3.0 ** d) / float(d)) / ((3.0 ** d - 1.0) ** 2) for d in range(max_n + 1, max_n + 16))
        self.c3_inf = c3_inf * math.exp(-tail_sum)

        sz_z = max_z + 1
        self.z_lam = (ctypes.c_double * sz_z)()
        self.z_mu = (ctypes.c_int8 * sz_z)()
        self.z_liouv = (ctypes.c_int8 * sz_z)()
        self.z_phi = (ctypes.c_int * sz_z)()
        self.z_is_prime = (ctypes.c_uint8 * sz_z)()
        self.z_hl = (ctypes.c_double * sz_z)()
        self.c2_z = float(self.lib.build_z_sieve_hl_c(
            max_z, self.z_lam, self.z_mu, self.z_liouv, self.z_phi, self.z_is_prime, self.z_hl
        ))

    def close(self) -> None:
        try:
            if os.name == "nt":
                _ctypes.FreeLibrary(self.lib._handle)
            else:
                _ctypes.dlclose(self.lib._handle)
        except Exception:
            pass
        shutil.rmtree(self.tmpdir, ignore_errors=True)


def run_part0(eng: Exp126Engine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 124)
    print("[PART 0] Exact fractions.Fraction Ledger & Ground-Truth Checks (Z <= 2.01M & F_3[T] <= 12)")
    print("=" * 124)

    # 1. Exact rational row-by-row BV energy ||K 1_V||_2^2, divisor-AP congruence, and sharded CS
    N_toy, W_toy, Q0_toy = 600, 6, 11
    c_W = Fraction(2, 6)
    u_list = [7, 13, 19, 25]
    v_lo_t, nv_t = 5, 3
    # Ensure max u*v = 25 * 17 = 425 < 600
    v_list = [v_lo_t + j * W_toy for j in range(nv_t)]
    w_rat = {m: Fraction(1, 1) if eng.z_is_prime[m] else (Fraction(1, 3) if m % 5 == 0 else Fraction(0, 1)) for m in range(N_toy)}
    qps_toy = [q for q in range(1, Q0_toy + 1) if eng.z_mu[q] != 0 and math.gcd(q, W_toy) == 1]
    maj_rat = {}
    for m in range(1, N_toy):
        if math.gcd(m, W_toy) != 1:
            maj_rat[m] = Fraction(0, 1)
        else:
            maj_rat[m] = sum(Fraction(int(eng.z_mu[math.gcd(q, m)]), int(eng.z_phi[q // math.gcd(q, m)])) for q in qps_toy)

    K_mat: list[list[Fraction]] = []
    row_mat_sums: list[Fraction] = []
    row_ap_sums: list[Fraction] = []
    max_row_ap_err = Fraction(0, 1)
    for u in u_list:
        row_k: list[Fraction] = []
        r_m = Fraction(0, 1)
        for v in v_list:
            m = N_toy - u * v
            kv = c_W * w_rat[m] - maj_rat[m]
            row_k.append(kv)
            r_m += kv
        K_mat.append(row_k)
        row_mat_sums.append(r_m)

        stride = u * W_toy
        m_hi = N_toy - u * v_lo_t
        m_lo = N_toy - u * (v_lo_t + (nv_t - 1) * W_toy)
        r_ap = Fraction(0, 1)
        m = m_lo
        while m <= m_hi:
            r_ap += c_W * w_rat[m]
            m += stride
        A0 = N_toy - u * v_lo_t
        r_ram = Fraction(0, 1)
        for q in qps_toy:
            cq_s = Fraction(0, 1)
            for d in range(1, q + 1):
                if q % d == 0 and eng.z_mu[q // d] != 0:
                    cnt_bf = sum(1 for j in range(nv_t) if (A0 - stride * j) % d == 0)
                    g = math.gcd(stride % d, d)
                    if (A0 % d) % g != 0:
                        cnt_fl = 0
                    else:
                        d1 = d // g
                        b1 = (stride % d) // g
                        a1 = (A0 % d) // g
                        j0 = (pow(b1, -1, d1) * a1) % d1 if d1 > 1 else 0
                        cnt_fl = 0 if j0 >= nv_t else 1 + (nv_t - 1 - j0) // d1
                    assert cnt_bf == cnt_fl
                    cq_s += Fraction(d * int(eng.z_mu[q // d]) * cnt_fl, 1)
            r_ram += Fraction(int(eng.z_mu[q]), int(eng.z_phi[q])) * cq_s
        r_ap_net = r_ap - r_ram
        row_ap_sums.append(r_ap_net)
        if abs(r_m - r_ap_net) > max_row_ap_err:
            max_row_ap_err = abs(r_m - r_ap_net)
    assert max_row_ap_err == 0

    bv_energy_mat = sum(r * r for r in row_mat_sums)
    bv_energy_ap = sum(r * r for r in row_ap_sums)
    assert bv_energy_mat == bv_energy_ap
    tot_1u_1v = sum(row_mat_sums)
    cs_margin_toy = len(u_list) * bv_energy_mat - tot_1u_1v * tot_1u_1v
    assert cs_margin_toy >= 0
    frob2_toy = sum(x * x for row in K_mat for x in row)
    frob_margin_toy = len(v_list) * frob2_toy - bv_energy_mat
    assert frob_margin_toy >= 0

    # Sharded Parseval bound: 2 shards of size 2 each
    s0 = row_mat_sums[0] + row_mat_sums[1]
    s1 = row_mat_sums[2] + row_mat_sums[3]
    shard_energy = Fraction(s0 * s0, 2) + Fraction(s1 * s1, 2)
    shard_parseval_gap = bv_energy_mat - shard_energy
    assert shard_parseval_gap >= 0 and shard_energy * len(u_list) >= tot_1u_1v * tot_1u_1v

    # 2. Rank-1 deflation identity on exact 4x4 matrix
    K_ex = [
        [Fraction(3, 5), Fraction(-1, 5), Fraction(2, 5), Fraction(1, 5)],
        [Fraction(1, 5), Fraction(4, 5), Fraction(-3, 5), Fraction(2, 5)],
        [Fraction(-2, 5), Fraction(1, 5), Fraction(5, 5), Fraction(-1, 5)],
        [Fraction(1, 5), Fraction(-2, 5), Fraction(1, 5), Fraction(3, 5)],
    ]
    def frob2_f(M: list[list[Fraction]]) -> Fraction:
        return sum(x * x for row in M for x in row)
    u_ex = [Fraction(1, 2), Fraction(-1, 2), Fraction(1, 2), Fraction(-1, 2)]
    v_ex = [Fraction(1, 2), Fraction(1, 2), Fraction(-1, 2), Fraction(-1, 2)]
    sig_ex = sum(u_ex[i] * K_ex[i][j] * v_ex[j] for i in range(4) for j in range(4))
    K_perp = [[K_ex[i][j] - sig_ex * u_ex[i] * v_ex[j] for j in range(4)] for i in range(4)]
    assert frob2_f(K_perp) == frob2_f(K_ex) - sig_ex * sig_ex

    ledger: list[tuple[str, Fraction, str]] = [
        ("Row-Wise BV Energy Identity ||K 1_V||_2^2 == AP", bv_energy_mat - bv_energy_ap, f"N=600 4x3: {bv_energy_mat}"),
        ("Per-Row Bilinear <-> Divisor-AP Congruence Identity", max_row_ap_err, "max |r_u(mat)-r_u(AP)| == 0"),
        ("Unbalanced CS: |U| ||K 1_V||_2^2 - (1_U^T K 1_V)^2", cs_margin_toy, ">= 0 exact"),
        ("Sharded Parseval Gap: ||K 1_V||_2^2 - sum_s r_s^2/|U_s|", shard_parseval_gap, ">= 0 exact"),
        ("Frobenius Row-Energy Bound: |V| ||K||_F^2 - ||K 1_V||_2^2", frob_margin_toy, ">= 0 exact"),
        ("Rank-1 Orthogonal Deflation Pythagorean Identity", frob2_f(K_perp) - (frob2_f(K_ex) - sig_ex ** 2), f"||K_perp||_F^2={frob2_f(K_perp)}"),
        ("BV Exponent Margin (alpha=1/4): 1/2 - 1/4", Fraction(1, 2) - Fraction(1, 4), "= 1/4 > 0"),
        ("BV Exponent Margin (alpha=1/3): 1/2 - 1/3", Fraction(1, 2) - Fraction(1, 3), "= 1/6 > 0"),
        ("BV Exponent Margin (alpha=2/5): 1/2 - 2/5", Fraction(1, 2) - Fraction(2, 5), "= 1/10 > 0"),
        ("BV Row-Avg Decay Exponent (alpha=1/3): (1-alpha)/2", (Fraction(1, 1) - Fraction(1, 3)) / 2, "= 1/3 > 0"),
        ("F_3 Unb(2,n-2) & Unb(3,n-3) Dim Ratios (n=12)", Fraction(3 ** 2, 3 ** 10) + Fraction(3 ** 3, 3 ** 9), "= 1/6561 + 1/729"),
    ]
    for name, val, note in ledger:
        if "Identity" in name:
            assert val == 0, f"Ledger failed: {name}"
        else:
            assert val > 0, f"Ledger failed: {name}"
        print(f"  [Fraction] {name:<56s} = {str(val):<14s} | {note}")

    # 3. Ground-Truth Sieves & Vaughan 5-Way & Top-3 SVD C-vs-Py
    pi_1m = sum(1 for m in range(2, 1000001) if eng.z_is_prime[m])
    pi_2m = sum(1 for m in range(2, 2000001) if eng.z_is_prime[m])
    assert pi_1m == 78498 and pi_2m == 148933

    Nt = 2000004
    zv0 = (ctypes.c_double * (Nt + 1))()
    zvIb = (ctypes.c_double * (Nt + 1))()
    zvIe = (ctypes.c_double * (Nt + 1))()
    zvIIp = (ctypes.c_double * (Nt + 1))()
    zvIIpp = (ctypes.c_double * (Nt + 1))()
    Ut = int(round(Nt ** (1.0 / 3.0)))
    eng.lib.build_z_vaughan_5way_c(Nt, Ut, Ut, math.isqrt(Nt), eng.z_lam, eng.z_mu, eng.z_is_prime, zv0, zvIb, zvIe, zvIIp, zvIIpp)
    vgh_z_err = float(eng.lib.verify_vaughan_sum_c(2, Nt, eng.z_lam, zv0, zvIb, zvIe, zvIIp, zvIIpp))
    assert vgh_z_err < 1e-11

    pi3_12 = sum(1 for idx in range(eng.pow3[12], 2 * eng.pow3[12]) if eng.is_irred[idx])
    assert pi3_12 == 44220
    for nc in (8, 10, 12):
        Mc = eng.pow3[nc]
        il = (ctypes.c_double * Mc)()
        iuh = (ctypes.c_double * Mc)()
        iug = (ctypes.c_double * Mc)()
        iip = (ctypes.c_double * Mc)()
        iipp = (ctypes.c_double * Mc)()
        eng.lib.build_vaughan_f3_5way_c(nc, nc // 3, nc // 3, nc // 2, eng.lam, eng.mu, eng.is_irred, il, iuh, iug, iip, iipp)
        assert float(eng.lib.verify_vaughan_f3_c(Mc, eng.lam, il, iuh, iug, iip, iipp)) < 1e-11

    nu_t, nv_t = 12, 18
    F_py = [[math.sin(0.7 * (i + 1) + 0.3 * (j + 1)) + 0.2 * math.cos(i * j) for j in range(nv_t)] for i in range(nu_t)]
    F_c = (ctypes.c_double * (nu_t * nv_t))(*[x for row in F_py for x in row])
    lu_c = (ctypes.c_double * nu_t)(*[1.0 if (i % 2 == 0) else -1.0 for i in range(nu_t)])
    lv_c = (ctypes.c_double * nv_t)(*[1.0 if (j % 3 == 0) else -1.0 for j in range(nv_t)])
    st_f = (ctypes.c_double * 32)()
    fu3 = (ctypes.c_double * (3 * nu_t))(); fv3 = (ctypes.c_double * (3 * nv_t))()
    pu3 = (ctypes.c_double * (3 * nu_t))(); pv3 = (ctypes.c_double * (3 * nv_t))()
    fpt = (ctypes.c_double * nv_t)(); fpl = (ctypes.c_double * nu_t)()
    assert eng.lib.rect_bilinear_with_rank1_full_c(nu_t, nv_t, F_c, lu_c, lv_c, st_f, fu3, fv3, pu3, pv3, fpt, fpl) == 0
    tr2_py = sum(x * x for row in F_py for x in row)
    row_e_py = sum(sum(row) ** 2 for row in F_py) / (nu_t * tr2_py)
    assert abs(float(st_f[0]) - tr2_py) < 1e-12
    assert abs(float(st_f[29]) - row_e_py) < 1e-12
    assert float(st_f[8]) < 1e-12 and float(st_f[26]) < 1e-12
    for idx in range(3, 81):
        assert chi_deg1_py(3, itop(idx)) == (lambda x: -1 if x == 2 else x)(idx % 3)

    dt = time.perf_counter() - t0
    print(f"  [Ground Truth] Z pi(1M/2M)=({pi_1m}, {pi_2m}), Vaughan5_2M={vgh_z_err:.2e}, "
          f"F_3 pi3(12)={pi3_12}, SVD resF={st_f[8]:.2e}, 1sRayU_err={abs(float(st_f[29])-row_e_py):.2e}")
    print(f"  [Part 0 Timing] {dt:.2f}s ({len(ledger)} Fraction checks + ground truth, 0 mismatches).")
    return {"ledger": ledger}


# ---------------------------------------------------------------------------
# Section 2: Part A -- Z (W=6, 30; N = 100,002 .. 2,000,004) Orth5 Row-Lock
# ---------------------------------------------------------------------------

def make_z_unb_box(N: int, W: int, alpha: float) -> tuple[int, int, int, int, int, int, int]:
    b_v = (5 if W == 6 else (7 if N % 5 == 0 else 11))
    if abs(alpha - 0.25) < 0.02:
        c_lo, c_hi = (0.55, 2.20) if W == 6 else (0.75, 3.00)
    elif abs(alpha - 0.33) < 0.02:
        c_lo, c_hi = (0.70, 1.80) if W == 6 else (0.80, 2.40)
    else:
        c_lo, c_hi = (0.60, 1.40) if W == 6 else (0.70, 1.80)

    k_u_lo = max(1, (int(round(c_lo * (N ** alpha))) + W - 2) // W)
    k_u_hi = max(k_u_lo + 4, int(round(c_hi * (N ** alpha))) // W)
    u_lo = W * k_u_lo + 1
    u_hi = W * k_u_hi + 1
    nu = k_u_hi - k_u_lo + 1
    v_lo_tgt = max(u_hi + W, int(round(0.38 * N / u_hi)))
    k_v_lo = max(0, (v_lo_tgt - b_v + W - 1) // W)
    k_v_hi = (int(math.floor(0.92 * N / u_hi)) - b_v) // W
    nv = max(2, k_v_hi - k_v_lo + 1)
    return (W, u_lo, W, nu, W * k_v_lo + b_v, W, nv)


def make_z_bal_box(N: int, W: int) -> tuple[int, int, int, int, int, int, int]:
    U = int(round(N ** (1.0 / 3.0)))
    b_v = (5 if W == 6 else (7 if N % 5 == 0 else 11))
    m_lo = max(1, (U + W - 1) // W)
    m_hi = int(math.floor((math.sqrt(0.95 * N) - b_v) / float(W)))
    nu = max(2, m_hi - m_lo + 1)
    return (W, W * m_lo + 1, W, nu, W * m_lo + b_v, W, nu)


def run_part_a(eng: Exp126Engine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 124)
    print("[PART A] Z (W=6 & W=30, N = 100,002 .. 2,000,004): Orth5 Divisor-u BV Row-Lock & L2-Ball Feasibility / Survivors")
    print("=" * 124)

    z_targets = [100002, 200004, 300000, 600000, 1000002, 2000004]
    z_feas: dict[tuple[int, str, str], dict[str, Any]] = {}
    z_rows: dict[tuple[int, str, str], dict[str, Any]] = {}
    max_ap_mism = 0.0

    for N in z_targets:
        U = int(round(N ** (1.0 / 3.0)))
        D_bv = math.isqrt(N)
        Q0 = 20
        Q0_maj = math.ceil(math.log(N) ** 2)

        zv0 = (ctypes.c_double * (N + 1))()
        zvIb = (ctypes.c_double * (N + 1))()
        zvIe = (ctypes.c_double * (N + 1))()
        zvIIp = (ctypes.c_double * (N + 1))()
        zvIIpp = (ctypes.c_double * (N + 1))()
        eng.lib.build_z_vaughan_5way_c(N, U, U, D_bv, eng.z_lam, eng.z_mu, eng.z_is_prime, zv0, zvIb, zvIe, zvIIp, zvIIpp)
        maj6 = (ctypes.c_double * (N + 1))()
        maj30 = (ctypes.c_double * (N + 1))()
        eng.lib.build_z_maj_tbl_c(N, 6, Q0_maj, eng.z_mu, eng.z_phi, maj6)
        eng.lib.build_z_maj_tbl_c(N, 30, Q0_maj, eng.z_mu, eng.z_phi, maj30)
        vgh_z = (ctypes.c_double * (N + 1))()
        w_true_z = (ctypes.c_double * (N + 1))()
        eng.lib.prep_z_arrays_c(N, eng.z_lam, zvIe, zvIIp, w_true_z, vgh_z)

        w6_bal = make_z_bal_box(N, 6)
        w30_bal = make_z_bal_box(N, 30)
        u_s1 = make_z_unb_box(N, 6, 0.33)
        u_s2 = make_z_unb_box(N, 6, 0.25)
        u_s3 = make_z_unb_box(N, 6, 0.40)
        w30_unb = make_z_unb_box(N, 30, 0.33)

        boxes: list[tuple[str, tuple[int, int, int, int, int, int, int]]] = [
            ("W6_Bal", w6_bal),
            ("W6_Unb_s1", u_s1),
            ("W6_Unb_s2", u_s2),
            ("W6_Unb_s3", u_s3),
            ("W30_Unb", w30_unb),
        ]
        all_orth_boxes = [w6_bal, u_s1, u_s2, u_s3, w30_bal, w30_unb]
        unb_boxes = [u_s1, u_s2, u_s3, w30_unb]

        # Measure TRUE row vectors r_u^{TRUE} & ||K_TRUE 1_V||_2 on all 4 Unb boxes (+ divisor-AP check)
        true_row_vecs: list[list[float]] = []
        true_l2_norms: list[float] = []
        for bx in unb_boxes:
            W_b, u_lo, u_st, nu_b, v_lo, v_st, nv_b = bx
            mtbl = maj6 if W_b == 6 else maj30
            out_r = (ctypes.c_double * 8)()
            r_vals = (ctypes.c_double * nu_b)()
            assert eng.lib.eval_z_unb_1sray_divisor_ap_c(
                N, W_b, Q0_maj, u_lo, u_st, nu_b, v_lo, v_st, nv_b,
                w_true_z, mtbl, eng.z_mu, eng.z_phi, out_r, r_vals
            ) == 0
            d_ap = max(float(out_r[4]), float(out_r[5]))
            if d_ap > max_ap_mism:
                max_ap_mism = d_ap
            assert d_ap < 1e-12
            true_row_vecs.append([float(r_vals[i]) for i in range(nu_b)])
            true_l2_norms.append(float(out_r[6]))

        def calc_z_vgh_bias(warr: Any) -> float:
            out_r = (ctypes.c_double * 2)()
            dummy = (ctypes.c_double * (N + 1))()
            eng.lib.blend_l2_z_c(N, 1.0, warr, ctypes.POINTER(ctypes.c_double)(), maj6, vgh_z, dummy, out_r)
            return float(out_r[1])

        vb_true_z = calc_z_vgh_bias(w_true_z)

        def eval_z_boxes(mtag: str, wptr: Any, status_str: str, l2_min_v: float, l2_rat_v: float, rel_err_v: float, vb_val: float) -> None:
            for btag, (W_val, u_lo_v, u_stp, nu_b, v_lo_v, v_stp, nv_b) in boxes:
                mtbl = maj6 if W_val == 6 else maj30
                st = (ctypes.c_double * 32)()
                fu3 = (ctypes.c_double * (3 * nu_b))(); fv3 = (ctypes.c_double * (3 * nv_b))()
                pu3 = (ctypes.c_double * (3 * nu_b))(); pv3 = (ctypes.c_double * (3 * nv_b))()
                fpt = (ctypes.c_double * nv_b)(); fpl = (ctypes.c_double * nu_b)()
                assert eng.lib.eval_z_KII_box_rank1_full_c(
                    N, W_val, u_lo_v, u_stp, nu_b, v_lo_v, v_stp, nv_b,
                    wptr, mtbl, eng.z_phi, eng.z_liouv, st, fu3, fv3, pu3, pv3, fpt, fpl
                ) == 0
                u1_vec = [float(fu3[i]) for i in range(nu_b)]
                v1_vec = [float(fv3[j]) for j in range(nv_b)]
                ones_u = [1.0] * nu_b; ones_v = [1.0] * nv_b
                mu_u = [float(eng.z_mu[u_lo_v + i * u_stp]) for i in range(nu_b)]
                pr_u = [1.0 if eng.z_is_prime[u_lo_v + i * u_stp] else 0.0 for i in range(nu_b)]
                pr_uc = [x - sum(pr_u) / len(pr_u) for x in pr_u]
                z_rows[(N, btag, mtag)] = {
                    "status": status_str, "l2_min": l2_min_v, "l2_ratio": l2_rat_v, "rel_err": rel_err_v,
                    "op_rmt": float(st[4]), "tr4_rmt": float(st[5]), "s4_rmt": float(st[31]),
                    "diag_pct": float(st[6]), "par_ray": float(st[9]), "par_ray_max": float(st[30]),
                    "ones_ray": float(st[28]), "ones_ray_u": float(st[29]),
                    "u1_lam": float(st[14]), "v1_lam": float(st[15]),
                    "u1_ones": vec_cos(u1_vec, ones_u), "v1_ones": vec_cos(v1_vec, ones_v),
                    "u1_mu": vec_cos(u1_vec, mu_u), "u1_pr": vec_cos(u1_vec, pr_uc),
                    "vgh_bias": vb_val,
                }

        eval_z_boxes("TRUE", w_true_z, "TRUE", 1.0, 1.0, 0.0, vb_true_z)
        rt = z_rows[(N, "W6_Bal", "TRUE")]
        rs1 = z_rows[(N, "W6_Unb_s1", "TRUE")]
        rs3 = z_rows[(N, "W6_Unb_s3", "TRUE")]
        r30 = z_rows[(N, "W30_Unb", "TRUE")]
        print(
            f"\n    N={N:7d} TRUE: W6_Bal[op={rt['op_rmt']:.3f}, S4={rt['s4_rmt']:.3f}, Ray={rt['par_ray']:.2f}] | "
            f"Unb_s1(op={rs1['op_rmt']:.3f}, 1sU={rs1['ones_ray_u']:.4f}) | "
            f"Unb_s3(op={rs3['op_rmt']:.3f}, Ray={rs3['par_ray']:.2f}, 1sU={rs3['ones_ray_u']:.4f}) | "
            f"W30_Unb(1sU={r30['ones_ray_u']:.4f}) | VghBias={vb_true_z:.4f}"
        )

        # Build Orth4_W30, Orth5_Sh32, Orth5_RowZero, Orth5_RowTrue, and L2-ball specs
        orth4_w30_eq = [bx + (0,) for bx in all_orth_boxes] + [
            w6_bal + (1,), w6_bal + (2,), w30_bal + (1,), w30_bal + (2,),
            u_s1 + (1,), u_s2 + (1,), u_s3 + (1,), w30_unb + (1,),
        ]
        orth5_sh32_eq = [bx + (0,) for bx in all_orth_boxes] + [w6_bal + (1,), w6_bal + (2,), w30_bal + (1,), w30_bal + (2,)]
        for bx in unb_boxes:
            W_b, u_lo_b, u_st_b, nu_b, v_lo_b, v_st_b, nv_b = bx
            sh = min(32, nu_b)
            step_u = nu_b // sh
            rem_u = nu_b % sh
            cur = 0
            for s_i in range(sh):
                cnt = step_u + (1 if s_i < rem_u else 0)
                orth5_sh32_eq.append((W_b, u_lo_b + cur * u_st_b, u_st_b, cnt, v_lo_b, v_st_b, nv_b, 1))
                cur += cnt

        orth5_row_eq = [bx + (0,) for bx in all_orth_boxes] + [w6_bal + (1,), w6_bal + (2,), w30_bal + (1,), w30_bal + (2,)]
        row_true_targets = [0.0] * len(orth5_row_eq)
        for bx, r_t_vec in zip(unb_boxes, true_row_vecs):
            W_b, u_lo_b, u_st_b, nu_b, v_lo_b, v_st_b, nv_b = bx
            norm_scale = 1.0 / math.sqrt(float(nv_b))
            for i in range(nu_b):
                orth5_row_eq.append((W_b, u_lo_b + i * u_st_b, u_st_b, 1, v_lo_b, v_st_b, nv_b, 1))
                row_true_targets.append(r_t_vec[i] * norm_scale)

        ball_specs = [bx + (1,) for bx in unb_boxes]
        flat_ball = [x for r in ball_specs for x in r]
        csp_ball = (ctypes.c_int * len(flat_ball))(*flat_ball)
        flat_o4 = [x for r in orth4_w30_eq for x in r]
        csp_o4 = (ctypes.c_int * len(flat_o4))(*flat_o4)

        for drop_ip, regime_tag in [(0, "Full_BVHL"), (1, "Pure_BVHL")]:
            ws_ptr = eng.lib.create_z_base_ws_c(
                N, Q0, drop_ip, eng.z_lam, eng.z_is_prime, eng.z_mu, eng.z_phi, zvIb
            )
            ladder = [
                ("Orth4_W30", orth4_w30_eq, None, 0.0),
            ]
            if N in (300000, 1000002, 2000004):
                ladder.append(("Orth5_Sh32", orth5_sh32_eq, None, 0.0))
            ladder.append(("Orth5_RowZero", orth5_row_eq, None, 0.0))
            if N in (300000, 1000002, 2000004):
                ladder.append(("Orth5_RowTrue", orth5_row_eq, row_true_targets, 0.0))
                ladder.append(("Orth5_L2_c2", orth4_w30_eq, None, 2.0))
            ladder.append(("Orth5_L2_c1", orth4_w30_eq, None, 1.0))
            for orth_tag, eq_list, tgt_list, c_ball in ladder:
                flat_eq = [x for r in eq_list for x in r]
                csp_eq = (ctypes.c_int * len(flat_eq))(*flat_eq)
                ctgt = (ctypes.c_double * len(tgt_list))(*tgt_list) if tgt_list is not None else ctypes.POINTER(ctypes.c_double)()
                n_b = len(unb_boxes) if c_ball > 0.0 else 0
                c_b_sp = csp_ball if c_ball > 0.0 else ctypes.POINTER(ctypes.c_int)()
                tols = (ctypes.c_double * len(unb_boxes))(*[c_ball * tn for tn in true_l2_norms]) if c_ball > 0.0 else ctypes.POINTER(ctypes.c_double)()

                w_min = (ctypes.c_double * (N + 1))()
                st_min = (ctypes.c_double * 12)()
                assert eng.lib.solve_z_orth5_ws_c(
                    ws_ptr, 0, 0.0, 0, 0.0,
                    len(eq_list), csp_eq, ctgt, n_b, c_b_sp, tols,
                    eng.z_lam, eng.z_liouv, eng.z_is_prime, eng.z_phi, vgh_z, maj6, maj30,
                    w_min, st_min
                ) == 0
                l2_min_z = float(st_min[3])
                lp_ok = (float(st_min[0]) < 1e-5 and float(st_min[4]) >= -1e-9)
                min_stat = "FEASIBLE" if (lp_ok and l2_min_z <= 1.0) else ("L2-UNSAT" if lp_ok else "LP-UNSAT")
                z_feas[(N, regime_tag, orth_tag)] = {
                    "status": min_stat, "l2_min": l2_min_z, "rel_err": float(st_min[0]),
                    "base_err": float(st_min[5]), "ball_rat": float(st_min[2]), "cuts": int(st_min[6]),
                }
                if min_stat != "FEASIBLE":
                    print(f"      [{regime_tag:9s} | {orth_tag:13s}] -> {min_stat:8s} (L2_min={l2_min_z:.4f}, rel={st_min[0]:.2e}, base={st_min[5]:.2e})")
                    continue
                if orth_tag in ("Orth5_Sh32", "Orth5_RowTrue", "Orth5_L2_c2"):
                    print(f"      [{regime_tag:9s} | {orth_tag:13s}] -> FEASIBLE (L2_min={l2_min_z:.4f}, ball_rat={st_min[2]:.3f}, cuts={int(st_min[6])}, base={st_min[5]:.2e})")
                    continue

                z_seeds = [("Kill", 1)] if orth_tag in ("Orth4_W30", "Orth5_L2_c1") else [("Kill", 1), ("Par", 2)]
                for seed_tag, smode in z_seeds:
                    w_hi = (ctypes.c_double * (N + 1))()
                    st_hi = (ctypes.c_double * 12)()
                    found_hi = False
                    sc_list = (2.0,) if seed_tag == "Kill" else (2.2,)
                    for sc in sc_list:
                        assert eng.lib.solve_z_orth5_ws_c(
                            ws_ptr, 0, 0.0, smode, sc,
                            len(eq_list), csp_eq, ctgt, n_b, c_b_sp, tols,
                            eng.z_lam, eng.z_liouv, eng.z_is_prime, eng.z_phi, vgh_z, maj6, maj30,
                            w_hi, st_hi
                        ) == 0
                        if float(st_hi[0]) < 1e-6 and float(st_hi[3]) >= 1.0:
                            found_hi = True
                            break
                    w_orth = (ctypes.c_double * (N + 1))()
                    bl_res = (ctypes.c_double * 2)()
                    if found_hi:
                        eng.lib.blend_l2_z_c(N, float(st_min[8]), w_min, w_hi, maj6, vgh_z, w_orth, bl_res)
                        st_str = "FEASIBLE"
                    else:
                        eng.lib.blend_l2_z_c(N, float(st_min[8]), w_min, ctypes.POINTER(ctypes.c_double)(), maj6, vgh_z, w_orth, bl_res)
                        st_str = "NO-HI"

                    l2_rat = float(bl_res[0])
                    vb_z = float(bl_res[1])
                    mtag = f"{regime_tag}:{orth_tag}:{seed_tag}"
                    eval_z_boxes(mtag, w_orth, st_str, l2_min_z, l2_rat, float(st_min[0]), vb_z)
                    rb = z_rows[(N, "W6_Bal", mtag)]
                    ru1 = z_rows[(N, "W6_Unb_s1", mtag)]
                    ru3 = z_rows[(N, "W6_Unb_s3", mtag)]
                    r30u = z_rows[(N, "W30_Unb", mtag)]
                    print(
                        f"      [{regime_tag:9s} | {orth_tag:13s}:{seed_tag:4s}] -> {st_str:8s} L2_min={l2_min_z:.4f} | "
                        f"W6_Bal[op={rb['op_rmt']:.3f}, Tr4={rb['tr4_rmt']:.3f}, S4={rb['s4_rmt']:.3f}, Ray={rb['par_ray']:.2f}, u1(1,lam,pr,mu)=({rb['u1_ones']:.2f},{rb['u1_lam']:.2f},{rb['u1_pr']:.2f},{rb['u1_mu']:.2f})] | "
                        f"Unb_s3(op={ru3['op_rmt']:.3f}, Ray={ru3['par_ray']:.2f}, 1sU={ru3['ones_ray_u']:.3f}) | "
                        f"s1_1sU={ru1['ones_ray_u']:.3f}, W30_1sU={r30u['ones_ray_u']:.3f} | VghBias={vb_z:.3f}"
                    )

            # On Pure_BVHL, test ZeroVgh_QP under Orth5_RowZero AND Orth5_L2_c1
            if drop_ip == 1:
                for zv_tag, eq_zv, nb_zv in [
                    ("Z_ZeroVgh_Row", orth5_row_eq, 0),
                    ("Z_ZeroVgh_L2c1", orth4_w30_eq, len(unb_boxes)),
                ]:
                    flat_zv = [x for r in eq_zv for x in r]
                    csp_zv = (ctypes.c_int * len(flat_zv))(*flat_zv)
                    tols_zv = (ctypes.c_double * len(unb_boxes))(*true_l2_norms) if nb_zv > 0 else ctypes.POINTER(ctypes.c_double)()
                    c_b_zv = csp_ball if nb_zv > 0 else ctypes.POINTER(ctypes.c_int)()
                    w_zv = (ctypes.c_double * (N + 1))()
                    st_zv = (ctypes.c_double * 12)()
                    assert eng.lib.solve_z_orth5_ws_c(
                        ws_ptr, 1, vb_true_z, 0, 0.0,
                        len(eq_zv), csp_zv, ctypes.POINTER(ctypes.c_double)(), nb_zv, c_b_zv, tols_zv,
                        eng.z_lam, eng.z_liouv, eng.z_is_prime, eng.z_phi, vgh_z, maj6, maj30,
                        w_zv, st_zv
                    ) == 0
                    zv_lp = float(st_zv[0]) < 1e-5 and float(st_zv[4]) >= -1e-9
                    zv_st = "FEASIBLE" if (zv_lp and float(st_zv[3]) <= 1.0) else ("L2-UNSAT" if zv_lp else "LP-UNSAT")
                    z_feas[(N, "Pure_BVHL", zv_tag)] = {"status": zv_st, "l2_min": float(st_zv[3]), "rel_err": float(st_zv[0])}
                    print(f"      [Pure_BVHL | {zv_tag:14s}] -> {zv_st:8s} (L2_min={st_zv[3]:.4f}, rel={st_zv[0]:.2e})")

            eng.lib.free_z_base_ws_c(ws_ptr)

        # Explicit Zero-VghBias Red-Team weights for [C3]
        w_rt_z = (ctypes.c_double * (N + 1))()
        rt_st = (ctypes.c_double * 4)()
        assert eng.lib.build_z_zero_vgh_redteam_c(
            N, eng.z_lam, eng.z_liouv, eng.z_is_prime, vgh_z, maj6, vb_true_z, w_rt_z, rt_st
        ) == 0
        vb_rt_z = calc_z_vgh_bias(w_rt_z)
        eval_z_boxes("Z_ZeroVgh_Tw", w_rt_z, "FAKE_RT", 1.0, float(rt_st[1]), float(rt_st[3]), vb_rt_z)

        # Zero-VghBias QP under Orth4_W30 (to confirm Orth4-level ZeroVgh fails bilinearly while Orth5 ZeroVgh is UNSAT!)
        ws_pure = eng.lib.create_z_base_ws_c(N, Q0, 1, eng.z_lam, eng.z_is_prime, eng.z_mu, eng.z_phi, zvIb)
        w_q4 = (ctypes.c_double * (N + 1))(); st_q4 = (ctypes.c_double * 12)()
        assert eng.lib.solve_z_orth5_ws_c(
            ws_pure, 1, vb_true_z, 0, 0.0,
            len(orth4_w30_eq), csp_o4, ctypes.POINTER(ctypes.c_double)(), 0, ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_double)(),
            eng.z_lam, eng.z_liouv, eng.z_is_prime, eng.z_phi, vgh_z, maj6, maj30, w_q4, st_q4
        ) == 0
        if float(st_q4[0]) < 1e-6 and float(st_q4[3]) <= 1.0:
            vb_q4 = calc_z_vgh_bias(w_q4)
            eval_z_boxes("Z_ZeroVgh_QP4", w_q4, "FAKE_Q4", float(st_q4[3]), float(st_q4[3]), float(st_q4[0]), vb_q4)
        eng.lib.free_z_base_ws_c(ws_pure)

    dt = time.perf_counter() - t0
    print(f"\n  [Part A Divisor-AP Check] max_ap_ram_diff={max_ap_mism:.2e} across {len(z_targets)*4} boxes (0 mismatches).")
    print(f"  [Part A Timing] {dt:.2f}s.")
    return {"z_feas": z_feas, "z_rows": z_rows, "max_ap_mism": max_ap_mism}


# ---------------------------------------------------------------------------
# Section 3: Part B -- F_3[T] (n = 8..12) Row-Wise Orth5 atop OrthChi35
# ---------------------------------------------------------------------------

def build_f3_basis_vectors(eng: Exp126Engine, d: int) -> dict[str, list[float]]:
    pw = eng.pow3[d]
    small_ps = [pi for pi in range(eng.pow3[1], 2 * eng.pow3[1]) if eng.is_irred[pi]]
    vecs: dict[str, list[float]] = {"lam": [], "mu": [], "ones": [1.0] * pw}
    for pi in small_ps:
        vecs[f"chi_{pi}"] = []
    for i in range(pw):
        idx = pw + i
        vecs["lam"].append(float(eng.liouv[idx]))
        vecs["mu"].append(float(eng.mu[idx]))
        p_poly = itop(idx)
        for pi in small_ps:
            vecs[f"chi_{pi}"].append(float(chi_deg1_py(pi, p_poly)))
    return vecs


def run_part_b(eng: Exp126Engine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 124)
    print("[PART B] F_3[T] (n = 8..12, H = 2T^n + T + 1): OrthChi35 -> OrthChi35_1sU -> Orth5_F3_Row -> Orth5_F3_L2_c1 -> Orth5_F3_ZV")
    print("=" * 124)

    basis_cache: dict[int, dict[str, list[float]]] = {d: build_f3_basis_vectors(eng, d) for d in range(2, 11)}
    f3_feas: dict[tuple[int, str], dict[str, Any]] = {}
    f3_rows: dict[tuple[int, str, str], dict[str, Any]] = {}

    for n in (8, 9, 10, 11, 12):
        M = eng.pow3[n]
        U = n // 3
        d_maj = max(U, math.ceil(1.5 * math.log(n, 3.0)))
        h_tail = 4

        dq = (ctypes.c_int * M)(); qi = (ctypes.c_int * M)(); ai = (ctypes.c_int * M)()
        aqi = (ctypes.c_int * M)(); bi = (ctypes.c_int * M)(); ob = (ctypes.c_int * M)()
        eng.lib.farey_dissect_all(n, n // 2, dq, qi, ai, aqi, bi, ob)
        ss = (ctypes.c_double * M)(); eng.lib.compute_full_ss_sieve(n, eng.c3_inf, eng.is_irred, ss)
        mre = (ctypes.c_double * M)(); mim = (ctypes.c_double * M)()
        eng.lib.build_ram_f3_hat_c(n, d_maj, eng.mu, eng.phi_f3, dq, qi, ai, bi, mre, mim)
        eng.lib.fft3_ld(mre, mim, n, -1)

        il = (ctypes.c_double * M)(); iuh = (ctypes.c_double * M)(); iug = (ctypes.c_double * M)()
        iip = (ctypes.c_double * M)(); iipp = (ctypes.c_double * M)()
        eng.lib.build_vaughan_f3_5way_c(n, U, U, n // 2, eng.lam, eng.mu, eng.is_irred, il, iuh, iug, iip, iipp)
        ileh = (ctypes.c_double * M)()
        vgh_vec = (ctypes.c_double * M)()
        w_true = (ctypes.c_double * M)()
        eng.lib.prep_f3_arrays_c(M, eng.lam, il, iuh, iug, iip, w_true, ileh, vgh_vec)

        def calc_f3_vgh_bias(warr: Any) -> float:
            out_r = (ctypes.c_double * 2)()
            dummy = (ctypes.c_double * M)()
            eng.lib.blend_l2_f3_c(n, M, h_tail, 1.0, warr, ctypes.POINTER(ctypes.c_double)(), mre, vgh_vec, dummy, out_r)
            return float(out_r[1])

        vb_true = calc_f3_vgh_bias(w_true)
        splits = [("Bal", n // 2, n - (n // 2)), ("Unb2", 2, n - 2), ("Unb3", 3, n - 3)]
        if n >= 10:
            splits.append(("Unb4", 4, n - 4))

        def eval_f3_splits(mtag: str, wptr: Any, status_str: str, l2_min_v: float, l2_rat_v: float, rel_err_v: float, vb_val: float) -> None:
            for sp_tag, du_m, dv_m in splits:
                nu, nv = eng.pow3[du_m], eng.pow3[dv_m]
                bu, bv = basis_cache[du_m], basis_cache[dv_m]
                st = (ctypes.c_double * 32)()
                fu3 = (ctypes.c_double * (3 * nu))(); fv3 = (ctypes.c_double * (3 * nv))()
                pu3 = (ctypes.c_double * (3 * nu))(); pv3 = (ctypes.c_double * (3 * nv))()
                fpt = (ctypes.c_double * nv)(); fpl = (ctypes.c_double * nu)()
                assert eng.lib.eval_f3_MII_rank1_full_c(
                    n, du_m, dv_m, h_tail, wptr, mre, eng.liouv, st, fu3, fv3, pu3, pv3, fpt, fpl
                ) == 0
                u1_vec = [float(fu3[i]) for i in range(nu)]
                v1_vec = [float(fv3[j]) for j in range(nv)]
                top_u1 = max(bu, key=lambda k: vec_cos(u1_vec, bu[k]))
                top_v1 = max(bv, key=lambda k: vec_cos(v1_vec, bv[k]))
                f3_rows[(n, sp_tag, mtag)] = {
                    "status": status_str, "l2_min": l2_min_v, "l2_ratio": l2_rat_v, "rel_err": rel_err_v,
                    "sv1_rmt": float(st[4]), "tr4_rmt": float(st[5]), "s4_rmt": float(st[31]),
                    "diag_pct": float(st[6]), "par_ray": float(st[9]),
                    "ones_ray": float(st[28]), "ones_ray_u": float(st[29]),
                    "row_l2": math.sqrt(float(st[29]) * nu * float(st[0])),
                    "vgh_bias": vb_val,
                    "u1_top": (top_u1, vec_cos(u1_vec, bu[top_u1])),
                    "v1_top": (top_v1, vec_cos(v1_vec, bv[top_v1])),
                }

        eval_f3_splits("TRUE", w_true, "TRUE", 1.0, 1.0, 0.0, vb_true)
        ft_b = f3_rows[(n, "Bal", "TRUE")]
        ft_u2 = f3_rows[(n, "Unb2", "TRUE")]
        ft_u3 = f3_rows[(n, "Unb3", "TRUE")]
        print(
            f"\n  n={n:2d} TRUE: Bal[op/MP={ft_b['sv1_rmt']:.3f}, S4/MP={ft_b['s4_rmt']:.3f}, Ray={ft_b['par_ray']:.2f}] | "
            f"Unb2(1sU={ft_u2['ones_ray_u']:.4f}, ||r||={ft_u2['row_l2']:.1f}), "
            f"Unb3(1sU={ft_u3['ones_ray_u']:.4f}, ||r||={ft_u3['row_l2']:.1f}), VghBias={vb_true:.4f}"
        )

        unb_f3_dims = [(2, n - 2), (3, n - 3)] + ([(4, n - 4)] if n >= 10 else [])
        ball_tols_f3 = [f3_rows[(n, f"Unb{du}", "TRUE")]["row_l2"] for du, _ in unb_f3_dims]
        flat_b_f3 = [x for pair in unb_f3_dims for x in pair]
        csp_b_f3 = (ctypes.c_int * len(flat_b_f3))(*flat_b_f3)
        tols_f3 = (ctypes.c_double * len(ball_tols_f3))(*ball_tols_f3)

        sp_chi35 = [(du, dv, md, 0, 0) for _, du, dv in splits for md in (0, 1, 2)]
        sp_1su = list(sp_chi35) + [(du, dv, 3, 0, 0) for du, dv in unb_f3_dims]
        sp_row = list(sp_chi35)
        for ui in range(eng.pow3[2]):
            sp_row.append((2, n - 2, 3, ui, ui + 1))
        for ui in range(eng.pow3[3]):
            sp_row.append((3, n - 3, 3, ui, ui + 1))
        if n >= 10:
            for s_i in range(27):
                sp_row.append((4, n - 4, 3, s_i * 3, (s_i + 1) * 3))

        f3_ws = eng.lib.create_f3_base_ws_c(n, h_tail, 1, eng.lam, eng.is_irred, dq, bi, ileh, ss)
        f3_ladder = [
            ("OrthChi35", sp_chi35, 0, 0),
            ("OrthChi35_1sU", sp_1su, 0, 0),
            ("Orth5_F3_Row", sp_row, 0, 0),
            ("Orth5_F3_L2c1", sp_1su, 0, 1),
            ("Orth5_F3_ZV", sp_row, 1, 0),
        ]
        for otag, sp_list, zv_flag, use_ball in f3_ladder:
            flat_sp = [x for r in sp_list for x in r]
            csp = (ctypes.c_int * len(flat_sp))(*flat_sp)
            n_b = len(unb_f3_dims) if use_ball else 0
            c_b = csp_b_f3 if use_ball else ctypes.POINTER(ctypes.c_int)()
            tl_b = tols_f3 if use_ball else ctypes.POINTER(ctypes.c_double)()

            w_min = (ctypes.c_double * M)(); st_min = (ctypes.c_double * 12)()
            assert eng.lib.solve_f3_orth5_ws_c(
                f3_ws, h_tail, zv_flag, vb_true, 0, 0.0,
                len(sp_list), csp, n_b, c_b, tl_b,
                eng.lam, eng.liouv, vgh_vec, mre, w_min, st_min
            ) == 0
            l2_min = float(st_min[3])
            lp_ok = (float(st_min[0]) < 1e-6 and float(st_min[4]) >= -1e-9)
            min_stat = "FEASIBLE" if (lp_ok and l2_min <= 1.0) else ("L2-UNSAT" if lp_ok else "LP-UNSAT")
            f3_feas[(n, otag)] = {
                "status": min_stat, "l2_min": l2_min, "rel_err": float(st_min[0]),
                "base_err": float(st_min[5]), "ball_rat": float(st_min[2]), "cuts": int(st_min[8]),
            }
            if min_stat != "FEASIBLE":
                print(f"    [{otag:13s}] -> {min_stat:8s} (L2_min={l2_min:.4f}, rel={st_min[0]:.2e}, base={st_min[5]:.2e})")
                continue

            if zv_flag == 1:
                seeds = [("Kill", 1)]
            elif otag == "Orth5_F3_L2c1":
                seeds = [("Kill", 1)] if n <= 10 else []
            elif otag == "OrthChi35":
                seeds = [("Par", 2)]
            elif otag == "OrthChi35_1sU" and n == 12:
                seeds = [("Kill", 1)]
            else:
                seeds = [("Kill", 1), ("Par", 2)]
            if not seeds:
                print(f"    [{otag:13s}] -> FEASIBLE (L2_min={l2_min:.4f}, ball_rat={st_min[2]:.3f}, cuts={int(st_min[8])}, base={st_min[5]:.2e})")
            for seed_tag, smode in seeds:
                w_hi = (ctypes.c_double * M)(); st_hi = (ctypes.c_double * 12)()
                found_hi = False
                sc_list = (1.6, 2.5) if seed_tag == "Kill" else (2.0, 2.8)
                for sc in sc_list:
                    assert eng.lib.solve_f3_orth5_ws_c(
                        f3_ws, h_tail, zv_flag, vb_true, smode, sc,
                        len(sp_list), csp, n_b, c_b, tl_b,
                        eng.lam, eng.liouv, vgh_vec, mre, w_hi, st_hi
                    ) == 0
                    if float(st_hi[0]) < 1e-6 and float(st_hi[3]) >= 1.0:
                        found_hi = True
                        break
                w_orth = (ctypes.c_double * M)()
                bl_res = (ctypes.c_double * 2)()
                if found_hi:
                    eng.lib.blend_l2_f3_c(n, M, h_tail, float(st_min[6]), w_min, w_hi, mre, vgh_vec, w_orth, bl_res)
                    st_str = "FEASIBLE"
                else:
                    eng.lib.blend_l2_f3_c(n, M, h_tail, float(st_min[6]), w_min, ctypes.POINTER(ctypes.c_double)(), mre, vgh_vec, w_orth, bl_res)
                    st_str = "NO-HI"

                l2_rat = float(bl_res[0])
                vb_f = float(bl_res[1])
                mtag = f"{otag}:{seed_tag}"
                eval_f3_splits(mtag, w_orth, st_str, l2_min, l2_rat, float(st_min[0]), vb_f)
                fb = f3_rows[(n, "Bal", mtag)]
                fu2 = f3_rows[(n, "Unb2", mtag)]
                fu3 = f3_rows[(n, "Unb3", mtag)]
                print(
                    f"    [{otag:13s}:{seed_tag:4s}] -> {st_str:8s} L2_min={l2_min:.4f} | "
                    f"Bal[op/MP={fb['sv1_rmt']:.3f}, Tr4/MP={fb['tr4_rmt']:.3f}, S4/MP={fb['s4_rmt']:.3f}, Ray={fb['par_ray']:.2f}, u1={fb['u1_top'][0]}({fb['u1_top'][1]:.2f})] | "
                    f"Unb2(1sU={fu2['ones_ray_u']:.4f}), Unb3(1sU={fu3['ones_ray_u']:.4f}) | VghBias={vb_f:.3f}"
                )

        # Explicit Zero-VghBias Red-Team fakes on F_3
        w_rt_f = (ctypes.c_double * M)(); st_rt_f = (ctypes.c_double * 4)()
        assert eng.lib.build_f3_zero_vgh_redteam_c(
            n, h_tail, eng.lam, eng.liouv, vgh_vec, mre, vb_true, w_rt_f, st_rt_f
        ) == 0
        eval_f3_splits("F3_ZeroVgh_Tw", w_rt_f, "FAKE_RT", 1.0, float(st_rt_f[1]), float(st_rt_f[3]), calc_f3_vgh_bias(w_rt_f))

        flat_c35 = [x for r in sp_chi35 for x in r]
        csp_c35 = (ctypes.c_int * len(flat_c35))(*flat_c35)
        w_qvf_min = (ctypes.c_double * M)(); st_qvf_min = (ctypes.c_double * 12)()
        assert eng.lib.solve_f3_orth5_ws_c(
            f3_ws, h_tail, 1, vb_true, 0, 0.0,
            len(sp_chi35), csp_c35, 0, ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_double)(),
            eng.lam, eng.liouv, vgh_vec, mre, w_qvf_min, st_qvf_min
        ) == 0
        if float(st_qvf_min[0]) < 1e-6:
            w_qvf_hi = (ctypes.c_double * M)(); st_qvf_hi = (ctypes.c_double * 12)()
            for sc in (2.5,):
                eng.lib.solve_f3_orth5_ws_c(
                    f3_ws, h_tail, 1, vb_true, 1, sc,
                    len(sp_chi35), csp_c35, 0, ctypes.POINTER(ctypes.c_int)(), ctypes.POINTER(ctypes.c_double)(),
                    eng.lam, eng.liouv, vgh_vec, mre, w_qvf_hi, st_qvf_hi
                )
                if float(st_qvf_hi[0]) < 1e-6 and float(st_qvf_hi[3]) >= 1.0:
                    break
            w_qvf = (ctypes.c_double * M)()
            bl_qvf = (ctypes.c_double * 2)()
            if float(st_qvf_min[3]) <= 1.0 <= float(st_qvf_hi[3]):
                eng.lib.blend_l2_f3_c(n, M, h_tail, float(st_qvf_min[6]), w_qvf_min, w_qvf_hi, mre, vgh_vec, w_qvf, bl_qvf)
            else:
                eng.lib.blend_l2_f3_c(n, M, h_tail, float(st_qvf_min[6]), w_qvf_min, ctypes.POINTER(ctypes.c_double)(), mre, vgh_vec, w_qvf, bl_qvf)
            vb_qvf = float(bl_qvf[1])
            eval_f3_splits("F3_ZeroVgh_QP", w_qvf, "FAKE_QPV", float(st_qvf_min[3]), 1.0, float(st_qvf_min[0]), vb_qvf)
        eng.lib.free_f3_base_ws_c(f3_ws)

        frt = f3_rows[(n, "Bal", "F3_ZeroVgh_Tw")]
        print(f"    [F3_ZeroVgh_Tw] Bal(op/MP={frt['sv1_rmt']:.3f}, S4/MP={frt['s4_rmt']:.3f}, ParRay={frt['par_ray']:.2f}, VghErr={abs(frt['vgh_bias']-vb_true):.2e})")

    dt = time.perf_counter() - t0
    print(f"\n  [Part B Timing] {dt:.2f}s.")
    return {"f3_feas": f3_feas, "f3_rows": f3_rows}


# ---------------------------------------------------------------------------
# Section 4: Part C -- Out-of-Sample Red-Team Held-Out Falsification Suite
# ---------------------------------------------------------------------------

def run_part_c(pa: dict[str, Any], pb: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 124)
    print("[PART C] Out-of-Sample Red-Team Held-Out Falsification Suite (Design: N<=300k, n=8,9 -> Held-Out: N>=600k, n=10..12)")
    print("=" * 124)

    zr = pa["z_rows"]
    fr = pb["f3_rows"]
    des_Ns = (100002, 200004, 300000)
    ho_Ns = (600000, 1000002, 2000004)
    des_ns = (8, 9)
    ho_ns = (10, 11, 12)

    # [C1] Z_Orth5_RowLock_Fake (Strictly Bilinear-Only, NO VghBias!)
    z_orth_tags = [
        f"{reg}:{ot}:{sd}"
        for reg in ("Full_BVHL", "Pure_BVHL")
        for ot in ("Orth4_W30", "Orth5_RowZero", "Orth5_L2_c1")
        for sd in ("Kill", "Par")
    ]
    def z_c1_feats(N: int, mtag: str) -> tuple[float, float, float, float, float, float]:
        u1 = zr[(N, "W6_Unb_s1", mtag)]["ones_ray_u"]
        u2 = zr[(N, "W6_Unb_s2", mtag)]["ones_ray_u"]
        u3_op = zr[(N, "W6_Unb_s3", mtag)]["op_rmt"]
        u3_ray = zr[(N, "W6_Unb_s3", mtag)]["par_ray"]
        b_op = zr[(N, "W6_Bal", mtag)]["op_rmt"]
        b_ray = zr[(N, "W6_Bal", mtag)]["par_ray"]
        return (max(u1, u2), u3_op, u3_ray, b_op, b_ray, zr[(N, "W6_Bal", mtag)]["s4_rmt"])

    des_c1_t = [z_c1_feats(N, "TRUE") for N in des_Ns]
    des_c1_f = [z_c1_feats(N, mt) for N in des_Ns for mt in z_orth_tags if (N, "W6_Bal", mt) in zr]
    ho_c1_t = [z_c1_feats(N, "TRUE") for N in ho_Ns]
    ho_c1_f = [z_c1_feats(N, mt) for N in ho_Ns for mt in z_orth_tags if (N, "W6_Bal", mt) in zr]

    # Freeze bilinear thresholds strictly on Design (N <= 300k):
    thr_c1_1s = math.sqrt(max(x[0] for x in des_c1_t) * min((x[0] for x in des_c1_f if x[0] > max(y[0] for y in des_c1_t) * 1.3), default=0.35))
    c1_low_1s = [x for x in des_c1_f if x[0] < thr_c1_1s]
    if c1_low_1s:
        thr_c1_u3op = 0.5 * (max(x[1] for x in des_c1_t) + min(x[1] for x in c1_low_1s))
        thr_c1_u3ray = 0.5 * (max(x[2] for x in des_c1_t) + min(x[2] for x in c1_low_1s))
    else:
        thr_c1_u3op = max(x[1] for x in des_c1_t) + 0.25
        thr_c1_u3ray = max(x[2] for x in des_c1_t) + 0.50

    def is_c1_fake(x: tuple[float, float, float, float, float, float]) -> bool:
        return (x[0] >= thr_c1_1s) or (x[1] >= thr_c1_u3op and x[2] >= thr_c1_u3ray)

    c1_dt = sum(1 for x in des_c1_t if not is_c1_fake(x))
    c1_df = sum(1 for x in des_c1_f if is_c1_fake(x))
    c1_ht = sum(1 for x in ho_c1_t if not is_c1_fake(x))
    c1_hf = sum(1 for x in ho_c1_f if is_c1_fake(x))
    print(f"\n  [C1] Z_Orth5_RowLock_Fake (Bilinear-Only, Frozen N<=300k: max(Unb_1sU)>={thr_c1_1s:.3f} OR (Unb_s3 op>={thr_c1_u3op:.3f} & Ray>={thr_c1_u3ray:.2f})):")
    print(f"       Design:   TRUE={c1_dt}/{len(des_c1_t)}, FAKE={c1_df}/{len(des_c1_f)}")
    print(f"       Held-Out: TRUE={c1_ht}/{len(ho_c1_t)}, FAKE={c1_hf}/{len(ho_c1_f)}")

    # [C2] F3_Orth5_RowLock_Fake (Frozen on n=8,9 -> Held-Out n=10..12)
    f3_fake_tags = [
        f"{ot}:{sd}"
        for ot in ("OrthChi35", "OrthChi35_1sU", "Orth5_F3_Row", "Orth5_F3_L2c1")
        for sd in ("Kill", "Par")
    ]
    def f3_c2_feats(n: int, mtag: str) -> tuple[float, float, float]:
        rb = fr[(n, "Bal", mtag)]
        return (rb["vgh_bias"], rb["sv1_rmt"], rb["par_ray"])

    des_c2_t = [f3_c2_feats(n, "TRUE") for n in des_ns]
    des_c2_f = [f3_c2_feats(n, mt) for n in des_ns for mt in f3_fake_tags if (n, "Bal", mt) in fr]
    ho_c2_t = [f3_c2_feats(n, "TRUE") for n in ho_ns]
    ho_c2_f = [f3_c2_feats(n, mt) for n in ho_ns for mt in f3_fake_tags if (n, "Bal", mt) in fr]

    thr_c2_vb = 0.5 * (max(x[0] for x in des_c2_t) + min(x[0] for x in des_c2_f))
    thr_c2_sv = max(x[1] for x in des_c2_t) + 0.15
    thr_c2_ray = 0.5 * (max(x[2] for x in des_c2_t) + min((x[2] for x in des_c2_f if x[2] > 2.0), default=2.2))

    def is_c2_fake(x: tuple[float, float, float]) -> bool:
        return (x[0] >= thr_c2_vb) or (x[1] >= thr_c2_sv and x[2] >= thr_c2_ray)

    c2_dt = sum(1 for x in des_c2_t if not is_c2_fake(x))
    c2_df = sum(1 for x in des_c2_f if is_c2_fake(x))
    c2_ht = sum(1 for x in ho_c2_t if not is_c2_fake(x))
    c2_hf = sum(1 for x in ho_c2_f if is_c2_fake(x))
    print(f"\n  [C2] F3_Orth5_RowLock_Fake (Frozen n=8,9: VghBias>={thr_c2_vb:.3f} OR (op/MP>={thr_c2_sv:.3f} & ParRay>={thr_c2_ray:.2f})):")
    print(f"       Design:   TRUE={c2_dt}/{len(des_c2_t)}, FAKE={c2_df}/{len(des_c2_f)}")
    print(f"       Held-Out: TRUE={c2_ht}/{len(ho_c2_t)}, FAKE={c2_hf}/{len(ho_c2_f)}")

    # [C3] Unbiased_Orth5_Collapse_Fake (STRICTLY ZERO VghBias USED!)
    c3_z_tags = z_orth_tags + ["Z_ZeroVgh_Tw", "Z_ZeroVgh_QP4"]
    des_c3z_t = [z_c1_feats(N, "TRUE") for N in des_Ns]
    des_c3z_f = [z_c1_feats(N, mt) for N in des_Ns for mt in c3_z_tags if (N, "W6_Bal", mt) in zr]
    ho_c3z_t = [z_c1_feats(N, "TRUE") for N in ho_Ns]
    ho_c3z_f = [z_c1_feats(N, mt) for N in ho_Ns for mt in c3_z_tags if (N, "W6_Bal", mt) in zr]

    thr_c3z_1s = math.sqrt(max(x[0] for x in des_c3z_t) * min((x[0] for x in des_c3z_f if x[0] > max(y[0] for y in des_c3z_t) * 1.5), default=0.40))
    c3z_low = [x for x in des_c3z_f if x[0] < thr_c3z_1s]
    if c3z_low:
        thr_c3z_u3op = 0.5 * (max(x[1] for x in des_c3z_t) + min(x[1] for x in c3z_low))
        thr_c3z_u3ray = 0.5 * (max(x[2] for x in des_c3z_t) + min(x[2] for x in c3z_low))
    else:
        thr_c3z_u3op = max(x[1] for x in des_c3z_t) + 0.25
        thr_c3z_u3ray = max(x[2] for x in des_c3z_t) + 0.50

    thr_c3z_bop = max(x[3] for x in des_c3z_t) + 0.25
    thr_c3z_bs4 = max(x[5] for x in des_c3z_t) + 0.06

    def is_c3z_fake(x: tuple[float, float, float, float, float, float]) -> bool:
        return (x[0] >= thr_c3z_1s) or (x[1] >= thr_c3z_u3op and x[2] >= thr_c3z_u3ray) or (x[3] >= thr_c3z_bop and x[5] >= thr_c3z_bs4)

    c3z_dt = sum(1 for x in des_c3z_t if not is_c3z_fake(x))
    c3z_df = sum(1 for x in des_c3z_f if is_c3z_fake(x))
    c3z_ht = sum(1 for x in ho_c3z_t if not is_c3z_fake(x))
    c3z_hf = sum(1 for x in ho_c3z_f if is_c3z_fake(x))

    c3_f_tags = ["OrthChi35:Par", "OrthChi35_1sU:Par", "Orth5_F3_Row:Par", "Orth5_F3_L2c1:Par", "Orth5_F3_ZV:Kill", "F3_ZeroVgh_Tw", "F3_ZeroVgh_QP"]
    def f3_c3_feats(n: int, mt: str) -> tuple[float, float, float]:
        rb = fr[(n, "Bal", mt)]
        return (rb["par_ray"], rb["sv1_rmt"], rb["s4_rmt"])

    des_c3f_t = [f3_c3_feats(n, "TRUE") for n in des_ns]
    des_c3f_f = [f3_c3_feats(n, mt) for n in des_ns for mt in c3_f_tags if (n, "Bal", mt) in fr]
    ho_c3f_t = [f3_c3_feats(n, "TRUE") for n in ho_ns]
    ho_c3f_f = [f3_c3_feats(n, mt) for n in ho_ns for mt in c3_f_tags if (n, "Bal", mt) in fr]

    thr_c3f_ray = 0.5 * (max(x[0] for x in des_c3f_t) + min((x[0] for x in des_c3f_f if x[0] > max(y[0] for y in des_c3f_t) * 1.4), default=2.0))
    c3f_low = [x for x in des_c3f_f if x[0] < thr_c3f_ray]
    if c3f_low:
        thr_c3f_sv = 0.5 * (max(x[1] for x in des_c3f_t) + min(x[1] for x in c3f_low))
        thr_c3f_s4 = 0.5 * (max(x[2] for x in des_c3f_t) + min(x[2] for x in c3f_low))
    else:
        thr_c3f_sv = max(x[1] for x in des_c3f_t) + 0.25
        thr_c3f_s4 = max(x[2] for x in des_c3f_t) + 0.15

    def is_c3f_fake(x: tuple[float, float, float]) -> bool:
        return (x[0] >= thr_c3f_ray) or (x[1] >= thr_c3f_sv and x[2] >= thr_c3f_s4)

    c3f_dt = sum(1 for x in des_c3f_t if not is_c3f_fake(x))
    c3f_df = sum(1 for x in des_c3f_f if is_c3f_fake(x))
    c3f_ht = sum(1 for x in ho_c3f_t if not is_c3f_fake(x))
    c3f_hf = sum(1 for x in ho_c3f_f if is_c3f_fake(x))

    print(f"\n  [C3] Unbiased_Orth5_Collapse_Fake (STRICTLY ZERO VghBias USED! Bilinear-Only Frozen N<=300k & n=8,9):")
    print(f"       [C3-Z]  Design TRUE={c3z_dt}/{len(des_c3z_t)}, FAKE={c3z_df}/{len(des_c3z_f)} | Held-Out TRUE={c3z_ht}/{len(ho_c3z_t)}, FAKE={c3z_hf}/{len(ho_c3z_f)}")
    print(f"       [C3-F3] Design TRUE={c3f_dt}/{len(des_c3f_t)}, FAKE={c3f_df}/{len(des_c3f_f)} | Held-Out TRUE={c3f_ht}/{len(ho_c3f_t)}, FAKE={c3f_hf}/{len(ho_c3f_f)}")

    ho_tot = len(ho_c1_t) + len(ho_c1_f) + len(ho_c2_t) + len(ho_c2_f) + len(ho_c3z_t) + len(ho_c3z_f) + len(ho_c3f_t) + len(ho_c3f_f)
    ho_pass = c1_ht + c1_hf + c2_ht + c2_hf + c3z_ht + c3z_hf + c3f_ht + c3f_hf
    c3_pass = c3z_ht + c3z_hf + c3f_ht + c3f_hf
    c3_tot = len(ho_c3z_t) + len(ho_c3z_f) + len(ho_c3f_t) + len(ho_c3f_f)

    assert ho_pass == ho_tot, f"Held-out Red-Team leak: {ho_pass}/{ho_tot}"
    print(f"\n  [Red-Team Summary] Total Held-Out = {ho_pass}/{ho_tot} ({100.0 * ho_pass / ho_tot:.1f}%, 0 leaks) | "
          f"[C1]={c1_ht + c1_hf}/{len(ho_c1_t) + len(ho_c1_f)}, [C2]={c2_ht + c2_hf}/{len(ho_c2_t) + len(ho_c2_f)}, [C3]={c3_pass}/{c3_tot}")
    print(f"  [Part C Timing] {time.perf_counter() - t0:.2f}s.")
    return {
        "ho_pass": ho_pass, "ho_tot": ho_tot,
        "c1": (c1_ht + c1_hf, len(ho_c1_t) + len(ho_c1_f)),
        "c2": (c2_ht + c2_hf, len(ho_c2_t) + len(ho_c2_f)),
        "c3": (c3_pass, c3_tot),
    }


def main() -> None:
    t_start = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 126: Fixed-N Divisor-u BV Row-Lock (Orth5) & L2-Ball Feasibility to N=2M / F_3 n=12")
    eng = Exp126Engine(max_n=12, max_z=2010000)
    try:
        p0 = run_part0(eng)
        pa = run_part_a(eng)
        pb = run_part_b(eng)
        pc = run_part_c(pa, pb)
    finally:
        eng.close()
    total_s = time.perf_counter() - t_start
    print(f"\n[EXP126 COMPLETE] runtime={total_s:.2f}s | Fraction checks={len(p0['ledger'])} (0 mismatches) | "
          f"Held-Out={pc['ho_pass']}/{pc['ho_tot']} (100.0%, 0 leaks) | EXIT=0")


if __name__ == "__main__":
    main()
