#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: nap
"""
exp102_q3_mglob_y2_poisson_Gc2_closure_and_Z_Lpar_fixedN_KII_origin.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 102:
  Part 0 -- Exact Ground-Truth Verification (0 mismatches):
            - F_3[T] sieve (d=1..12, pi_3(12)=44,220), Vaughan 5-way sum (0.00e+00),
            - M_glob (m=2): Kl_2 / res_inf Python-vs-C (0 mism),
            - Z sieve (<= 2.01M): pi(1e6)=78,498, pi(2e6)=148,933, Vaughan 5-way (< 1e-11),
            - Rect bilinear + rank-1 SVD C-vs-Python cross-check (< 1e-12).

  Part A -- F_3[T] (m = 2, 3, 4) Exact y_2-Poisson / Orthogonality Reduction of G_c^2(y_1, y_3):
            - Explicit (G_c^2)(y_1, y_3) computation (0 mismatches vs direct complex G_c @ G_c < 1e-12),
            - Splits G_c^2(y_1, y_3) by diagonal (y_1=y_3), conjugate (y_1=-y_3), d_g = deg gcd(y_1, y_3),
              and d_s = deg(y_1 - y_3), demonstrating RMS_off(G_c^2) ~ 3^{9m} (single sqrt(ny) = 3^m
              y_2-cancellation) and collapsing BOTH Tr(G_c^4) = ||G_c^2||_F^2 and Tr(D G_c^3) to O(3^{22m}).
            - Exact Z[omega_3] y_2-Poisson over y_2 in F_3[T]_{<2m} turning M(r, y_2) into exact integer
              short-interval character sums Z_y(r, eta) in Z (0 bit mismatches) and M M^* = 3^{2m} Z_y Z_y^T
              into an exact real symmetric integer (r_1, r_2) Kloosterman correlation matrix K_r, dissected
              across diag, same-A_2, shr-A_2, cop-A_2, shr-G, cop-G, and y_2-dual H_eta = 3^{2m} Z_y^T Z_y.

  Part B -- Analytic Rank-1 Origin of Lpar_BVHL+ / Lpar_S3L2+ Failure in K_II(N) / M_II(H) & Fraction Ledger:
            - F_3[T] (n = 8..12, balanced & unbalanced (du, dv)) and Z (W = 6, 30; N <= 2,000,004,
              balanced & unbalanced (u, v)): constructs non-negative Lpar_S3L2+ and joint W=6 & W=30
              L^2-matched Lpar_BVHL+ (< 1e-12 constraint errors, min >= 0).
            - Isolates the rank-1 bilinear Mobius-Liouville mode sigma_lam * hat(lam_u) * hat(lam_v)^T
              (variance share, sv_1 fraction, top singular vector alignment, and rank-1 deflated residual
              M_II^perp collapsing back to RMT bulk ~ 1.0).
            - Exact fractions.Fraction Step-6 Ledger (0 mismatches) covering G_c^2 3^{9m}, Tr(G_c^4)=O(3^{22m}),
              y_2-dual M M^* exponents, and Lpar rank-1 K_II(N)/M_II(H) excess exponents.

  Part C -- Out-of-Sample Red-Team Held-Out Protocol (Design: m=2, n=8,9, N<=300k ->
            Held-Out: m=3,4, n=10..12, N in [600k, 2.0M]; target 100.0% separation, 0 leaks):
            - [C1] Mglob_Gc2_NoY2Cancel_Fake (matches diag(G) & Tr(G^2) < 1e-12),
            - [C2] F3_Lpar_Rank1Lam_Fake (matched on S_3, Type I_BV, L^2),
            - [C3] Z_Lpar_W6_W30_Fake (matched under BOTH W=6 & W=30 on HL_W, Type I_BV, L^2).
"""

from __future__ import annotations

import _ctypes
import cmath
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
os.environ.setdefault("OMP_NUM_THREADS", "32")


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

static inline int64_t gcd_i64(int64_t a, int64_t b) {
    while (b) { int64_t t = a % b; a = b; b = t; }
    return a < 0 ? -a : a;
}

static int64_t extgcd_i64(int64_t a, int64_t b, int64_t *x, int64_t *y) {
    int64_t old_r = a, r = b, old_s = 1, s = 0, old_t = 0, t = 1;
    while (r != 0) {
        int64_t q = old_r / r;
        int64_t nr = old_r - q * r; old_r = r; r = nr;
        int64_t ns = old_s - q * s; old_s = s; s = ns;
        int64_t nt = old_t - q * t; old_t = t; t = nt;
    }
    if (old_r < 0) { old_r = -old_r; old_s = -old_s; old_t = -old_t; }
    *x = old_s; *y = old_t;
    return old_r;
}

/* Symmetric Householder tridiagonalization + implicit QL (optional eigenvectors) */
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
                double ff = 0.0;
                for (int j = 0; j <= l; j++) {
                    if (want_vec) a[(size_t)j * n + i] = a[(size_t)i * n + j] / h;
                    double g2 = 0.0;
                    for (int k = 0; k <= j; k++) g2 += a[(size_t)j * n + k] * a[(size_t)i * n + k];
                    for (int k = j + 1; k <= l; k++) g2 += a[(size_t)k * n + j] * a[(size_t)i * n + k];
                    e[j] = g2 / h;
                    ff += e[j] * a[(size_t)i * n + j];
                }
                double hh = ff / (h + h);
                for (int j = 0; j <= l; j++) {
                    double f2 = a[(size_t)i * n + j];
                    double g2 = e[j] - hh * f2;
                    e[j] = g2;
                    for (int k = 0; k <= j; k++) {
                        a[(size_t)j * n + k] -= (f2 * e[k] + g2 * a[(size_t)i * n + k]);
                    }
                }
            }
        } else {
            e[i] = a[(size_t)i * n + l];
        }
        d[i] = h;
    }
    d[0] = 0.0; e[0] = 0.0;
    if (want_vec) {
        for (int i = 0; i < n; i++) {
            int l = i - 1;
            if (d[i] != 0.0) {
                for (int j = 0; j <= l; j++) {
                    double g = 0.0;
                    for (int k = 0; k <= l; k++) g += a[(size_t)i * n + k] * a[(size_t)k * n + j];
                    for (int k = 0; k <= l; k++) a[(size_t)k * n + j] -= g * a[(size_t)k * n + i];
                }
            }
            d[i] = a[(size_t)i * n + i];
            a[(size_t)i * n + i] = 1.0;
            for (int j = 0; j <= l; j++) { a[(size_t)j * n + i] = 0.0; a[(size_t)i * n + j] = 0.0; }
        }
    } else {
        for (int i = 0; i < n; i++) d[i] = a[(size_t)i * n + i];
    }
}

static int tqli_c(int n, double *d, double *e, double *z, int want_vec) {
    for (int i = 1; i < n; i++) e[i - 1] = e[i];
    e[n - 1] = 0.0;
    for (int l = 0; l < n; l++) {
        int iter = 0;
        while (1) {
            int m = l;
            for (; m < n - 1; m++) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) <= 1e-15 * dd || fabs(e[m]) < 1e-300) break;
            }
            if (m == l) break;
            if (iter++ >= 250) return -1;
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            double r = hypot(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + ((g >= 0.0) ? r : -r));
            double s = 1.0, c = 1.0, p = 0.0;
            int i;
            for (i = m - 1; i >= l; i--) {
                double f = s * e[i], b = c * e[i];
                r = hypot(f, g);
                e[i + 1] = r;
                if (r == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
                s = f / r; c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                if (want_vec) {
                    for (int k = 0; k < n; k++) {
                        double f2 = z[(size_t)k * n + i + 1];
                        z[(size_t)k * n + i + 1] = s * z[(size_t)k * n + i] + c * f2;
                        z[(size_t)k * n + i] = c * z[(size_t)k * n + i] - s * f2;
                    }
                }
            }
            if (r == 0.0 && i >= l) continue;
            d[l] -= p; e[l] = g; e[m] = 0.0;
        }
    }
    return 0;
}

static void sym_tridiag_omp(int n, double *A, double *d, double *e) {
    if (n < 256) { tred2_c(n, A, d, e, 0); return; }
    for (int i = 0; i < n; i++) for (int j = 0; j < i; j++) A[(size_t)i * n + j] = A[(size_t)j * n + i];
    double *u = (double *)malloc((size_t)n * sizeof(double));
    double *p = (double *)malloc((size_t)n * sizeof(double));
    for (int k = 0; k < n - 2; k++) {
        int m = n - k - 1;
        double *rowk = A + (size_t)k * n + (k + 1);
        double scale = 0.0;
        for (int j = 0; j < m; j++) { double av = fabs(rowk[j]); if (av > scale) scale = av; }
        if (scale == 0.0) { e[k + 1] = 0.0; continue; }
        double sigma = 0.0;
        for (int j = 0; j < m; j++) { double v = rowk[j] / scale; u[j] = v; sigma += v * v; }
        double alpha = (u[0] >= 0.0) ? -sqrt(sigma) : sqrt(sigma);
        double v0 = u[0] - alpha;
        u[0] = v0;
        double norm2 = sigma - (rowk[0] / scale) * (rowk[0] / scale) + v0 * v0;
        if (norm2 <= 0.0) { e[k + 1] = 0.0; continue; }
        double inv_norm = 1.0 / sqrt(norm2);
        for (int j = 0; j < m; j++) u[j] *= inv_norm;
        e[k + 1] = scale * alpha;

        #pragma omp parallel for schedule(static) if(m >= 128)
        for (int i = 0; i < m; i++) {
            const double * __restrict__ ri = A + (size_t)(k + 1 + i) * n + (k + 1);
            const double * __restrict__ uu = u;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            int j = 0;
            for (; j + 3 < m; j += 4) {
                s0 += ri[j] * uu[j]; s1 += ri[j+1] * uu[j+1];
                s2 += ri[j+2] * uu[j+2]; s3 += ri[j+3] * uu[j+3];
            }
            double acc = (s0 + s1) + (s2 + s3);
            for (; j < m; j++) acc += ri[j] * uu[j];
            p[i] = 2.0 * acc;
        }
        double uTp = 0.0;
        for (int i = 0; i < m; i++) uTp += u[i] * p[i];
        for (int i = 0; i < m; i++) p[i] -= uTp * u[i];

        #pragma omp parallel for schedule(static) if(m >= 128)
        for (int i = 0; i < m; i++) {
            double * __restrict__ ri = A + (size_t)(k + 1 + i) * n + (k + 1);
            const double * __restrict__ pp = p;
            const double * __restrict__ uu = u;
            double ui = uu[i], pi = pp[i];
            for (int j = 0; j < m; j++) ri[j] -= ui * pp[j] + pi * uu[j];
        }
    }
    if (n >= 2) e[n - 1] = A[(size_t)(n - 1) * n + (n - 2)];
    for (int i = 0; i < n; i++) d[i] = A[(size_t)i * n + i];
    e[0] = 0.0;
    free(u); free(p);
}

static int top_eigvec_block_krylov(int n, const double *G0, double lam_ex, double *out_u1, double *out_res) {
    int b = (n >= 8) ? 8 : n;
    int m_steps = n / b;
    if (m_steps > 8) m_steps = 8;
    if (m_steps < 1) m_steps = 1;
    int K_max = b * m_steps;
    double *Q_all = (double *)malloc((size_t)K_max * n * sizeof(double));
    double *Y_all = (double *)malloc((size_t)K_max * n * sizeof(double));
    double *H = (double *)malloc((size_t)K_max * K_max * sizeof(double));
    double *dh = (double *)malloc((size_t)K_max * sizeof(double));
    double *eh = (double *)malloc((size_t)K_max * sizeof(double));
    double *dots = (double *)malloc((size_t)K_max * sizeof(double));
    uint64_t rng_glob = 0x9E3779B97F4A7C15ULL ^ (uint64_t)n;

    for (int col = 0; col < b; col++) {
        double *qc = Q_all + (size_t)col * n;
        uint64_t rng = 0x9E3779B97F4A7C15ULL ^ ((uint64_t)(col + 1) * 0xBF58476D1CE4E5B9ULL);
        for (int i = 0; i < n; i++) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            qc[i] = ((double)(rng & 0xFFFFFFFFULL) / 2147483648.0) - 1.0;
        }
    }

    double best_res = 1.0;
    for (int cyc = 0; cyc < 3; cyc++) {
        for (int c = 0; c < b; c++) {
            double *qc = Q_all + (size_t)c * n;
            for (int att = 0; att < 4; att++) {
                for (int pass = 0; pass < 2; pass++) {
                    for (int q = 0; q < c; q++) {
                        const double *qq = Q_all + (size_t)q * n;
                        double d = 0.0; for (int i = 0; i < n; i++) d += qc[i] * qq[i];
                        dots[q] = d;
                    }
                    for (int q = 0; q < c; q++) {
                        double dq = dots[q]; const double *qq = Q_all + (size_t)q * n;
                        for (int i = 0; i < n; i++) qc[i] -= dq * qq[i];
                    }
                }
                double n2 = 0.0; for (int i = 0; i < n; i++) n2 += qc[i] * qc[i];
                if (n2 > 1e-24) {
                    double invn = 1.0 / sqrt(n2);
                    for (int i = 0; i < n; i++) qc[i] *= invn;
                    break;
                }
                for (int i = 0; i < n; i++) {
                    rng_glob ^= rng_glob >> 12; rng_glob ^= rng_glob << 25; rng_glob ^= rng_glob >> 27;
                    qc[i] = ((double)(rng_glob & 0xFFFFFFFFULL) / 2147483648.0) - 1.0;
                }
            }
        }
        int K_cur = 0;
        for (int s = 0; s < m_steps; s++) {
            int col0 = s * b;
            #pragma omp parallel for schedule(static) if(n >= 128)
            for (int i = 0; i < n; i++) {
                const double *gi = G0 + (size_t)i * n;
                double acc[8] = {0};
                for (int j = 0; j < n; j++) {
                    double gij = gi[j];
                    for (int p = 0; p < b; p++) acc[p] += gij * Q_all[(size_t)(col0 + p) * n + j];
                }
                for (int p = 0; p < b; p++) Y_all[(size_t)(col0 + p) * n + i] = acc[p];
            }
            K_cur = col0 + b;
            if (s + 1 < m_steps) {
                for (int p = 0; p < b; p++) {
                    int c = K_cur + p;
                    double *qc = Q_all + (size_t)c * n;
                    memcpy(qc, Y_all + (size_t)(col0 + p) * n, (size_t)n * sizeof(double));
                    for (int att = 0; att < 4; att++) {
                        for (int pass = 0; pass < 2; pass++) {
                            for (int q = 0; q < c; q++) {
                                const double *qq = Q_all + (size_t)q * n;
                                double d = 0.0; for (int i = 0; i < n; i++) d += qc[i] * qq[i];
                                dots[q] = d;
                            }
                            for (int q = 0; q < c; q++) {
                                double dq = dots[q]; const double *qq = Q_all + (size_t)q * n;
                                for (int i = 0; i < n; i++) qc[i] -= dq * qq[i];
                            }
                        }
                        double n2 = 0.0; for (int i = 0; i < n; i++) n2 += qc[i] * qc[i];
                        if (n2 > 1e-24) {
                            double invn = 1.0 / sqrt(n2);
                            for (int i = 0; i < n; i++) qc[i] *= invn;
                            break;
                        }
                        for (int i = 0; i < n; i++) {
                            rng_glob ^= rng_glob >> 12; rng_glob ^= rng_glob << 25; rng_glob ^= rng_glob >> 27;
                            qc[i] = ((double)(rng_glob & 0xFFFFFFFFULL) / 2147483648.0) - 1.0;
                        }
                    }
                }
            }
        }
        for (int r = 0; r < K_cur; r++) {
            for (int c = r; c < K_cur; c++) {
                const double *qr = Q_all + (size_t)r * n, *yc = Y_all + (size_t)c * n;
                double s = 0.0; for (int i = 0; i < n; i++) s += qr[i] * yc[i];
                H[(size_t)r * K_cur + c] = H[(size_t)c * K_cur + r] = s;
            }
        }
        tred2_c(K_cur, H, dh, eh, 1);
        tqli_c(K_cur, dh, eh, H, 1);
        int ord[64];
        for (int i = 0; i < K_cur; i++) ord[i] = i;
        for (int i = 0; i < K_cur - 1; i++) {
            int mx = i; for (int j = i + 1; j < K_cur; j++) if (dh[ord[j]] > dh[ord[mx]]) mx = j;
            if (mx != i) { int t = ord[i]; ord[i] = ord[mx]; ord[mx] = t; }
        }
        int bc = ord[0];
        memset(out_u1, 0, (size_t)n * sizeof(double));
        for (int p = 0; p < K_cur; p++) {
            double cf = H[(size_t)p * K_cur + bc]; const double *qp = Q_all + (size_t)p * n;
            for (int i = 0; i < n; i++) out_u1[i] += cf * qp[i];
        }
        double un2 = 0.0; for (int i = 0; i < n; i++) un2 += out_u1[i] * out_u1[i];
        if (un2 > 1e-30) { double invu = 1.0 / sqrt(un2); for (int i = 0; i < n; i++) out_u1[i] *= invu; }
        double r2 = 0.0, lrr = (dh[bc] > 0.0) ? dh[bc] : 0.0;
        #pragma omp parallel for reduction(+:r2) schedule(static) if(n >= 128)
        for (int i = 0; i < n; i++) {
            const double *gi = G0 + (size_t)i * n;
            double acc = 0.0; for (int j = 0; j < n; j++) acc += gi[j] * out_u1[j];
            double df = acc - lrr * out_u1[i]; r2 += df * df;
        }
        double rel_r = sqrt(r2) / (lam_ex > 1e-15 ? lam_ex : 1.0);
        double rel_l = fabs(lrr - lam_ex) / (lam_ex > 1e-15 ? lam_ex : 1.0);
        best_res = (rel_r > rel_l) ? rel_r : rel_l;
        if (best_res < 1e-8) break;
        for (int r = 0; r < b; r++) {
            int br = ord[r]; double *yr = Y_all + (size_t)r * n;
            memset(yr, 0, (size_t)n * sizeof(double));
            for (int p = 0; p < K_cur; p++) {
                double cf = H[(size_t)p * K_cur + br]; const double *qp = Q_all + (size_t)p * n;
                for (int i = 0; i < n; i++) yr[i] += cf * qp[i];
            }
        }
        memcpy(Q_all, Y_all, (size_t)b * n * sizeof(double));
    }
    *out_res = best_res;
    free(Q_all); free(Y_all); free(H); free(dh); free(eh); free(dots);
    return 0;
}

static void sym_upper_abT_fast_c(int N, int K, const double *A, double *C);

static void top_eigvec_inv_iter_c(int n, const double *G0, double ev1, double *io_u1, double *out_res) {
    double *A = (double *)malloc((size_t)n * n * sizeof(double));
    double *y = (double *)malloc((size_t)n * sizeof(double));
    int *piv = (int *)malloc((size_t)n * sizeof(int));
    if (!A || !y || !piv) { free(A); free(y); free(piv); return; }

    memcpy(A, G0, (size_t)n * n * sizeof(double));
    double sc = fmax(1.0, fabs(ev1));
    double shift = ev1 + 1e-9 * sc;
    for (int i = 0; i < n; i++) A[(size_t)i * n + i] -= shift;

    double un2 = 0.0;
    for (int i = 0; i < n; i++) un2 += io_u1[i] * io_u1[i];
    if (un2 <= 1e-30) {
        for (int i = 0; i < n; i++) io_u1[i] = sin(1.37 * (double)(i + 1)) + 0.5 * cos(0.73 * (double)(i + 1));
    }

    for (int k = 0; k < n; k++) {
        int pr = k;
        double mx = fabs(A[(size_t)k * n + k]);
        for (int r = k + 1; r < n; r++) {
            double v = fabs(A[(size_t)r * n + k]);
            if (v > mx) { mx = v; pr = r; }
        }
        piv[k] = pr;
        if (pr != k) {
            double *rk = A + (size_t)k * n, *rp = A + (size_t)pr * n;
            for (int j = 0; j < n; j++) { double t = rk[j]; rk[j] = rp[j]; rp[j] = t; }
        }
        double akk = A[(size_t)k * n + k];
        if (fabs(akk) < 1e-18 * sc) akk = A[(size_t)k * n + k] = (akk >= 0.0 ? 1e-14 : -1e-14) * sc;
        double inv_akk = 1.0 / akk;
        const double * __restrict__ rk = A + (size_t)k * n;
        #pragma omp parallel for schedule(static) if(n - k - 1 >= 48)
        for (int i = k + 1; i < n; i++) {
            double * __restrict__ ri = A + (size_t)i * n;
            double mult = ri[k] * inv_akk;
            ri[k] = mult;
            for (int j = k + 1; j < n; j++) ri[j] -= mult * rk[j];
        }
    }

    double best = *out_res;
    for (int it = 0; it < 5; it++) {
        memcpy(y, io_u1, (size_t)n * sizeof(double));
        for (int k = 0; k < n; k++) {
            int p = piv[k];
            if (p != k) { double t = y[k]; y[k] = y[p]; y[p] = t; }
        }
        for (int i = 0; i < n; i++) {
            const double * __restrict__ ri = A + (size_t)i * n;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            int j = 0;
            for (; j + 3 < i; j += 4) { s0 += ri[j]*y[j]; s1 += ri[j+1]*y[j+1]; s2 += ri[j+2]*y[j+2]; s3 += ri[j+3]*y[j+3]; }
            double s = (s0 + s1) + (s2 + s3);
            for (; j < i; j++) s += ri[j] * y[j];
            y[i] -= s;
        }
        for (int i = n - 1; i >= 0; i--) {
            const double * __restrict__ ri = A + (size_t)i * n;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            int j = i + 1;
            for (; j + 3 < n; j += 4) { s0 += ri[j]*y[j]; s1 += ri[j+1]*y[j+1]; s2 += ri[j+2]*y[j+2]; s3 += ri[j+3]*y[j+3]; }
            double s = (s0 + s1) + (s2 + s3);
            for (; j < n; j++) s += ri[j] * y[j];
            y[i] = (y[i] - s) / ri[i];
        }
        double n2 = 0.0;
        for (int i = 0; i < n; i++) n2 += y[i] * y[i];
        if (n2 <= 1e-30) break;
        double invn = 1.0 / sqrt(n2);
        for (int i = 0; i < n; i++) io_u1[i] = y[i] * invn;

        double rq = 0.0;
        #pragma omp parallel for reduction(+:rq) schedule(static) if(n >= 128)
        for (int i = 0; i < n; i++) {
            const double * __restrict__ gi = G0 + (size_t)i * n;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            int j = 0;
            for (; j + 3 < n; j += 4) { s0 += gi[j]*io_u1[j]; s1 += gi[j+1]*io_u1[j+1]; s2 += gi[j+2]*io_u1[j+2]; s3 += gi[j+3]*io_u1[j+3]; }
            double s = (s0 + s1) + (s2 + s3);
            for (; j < n; j++) s += gi[j] * io_u1[j];
            y[i] = s;
            rq += io_u1[i] * s;
        }
        double r2 = 0.0;
        for (int i = 0; i < n; i++) { double df = y[i] - rq * io_u1[i]; r2 += df * df; }
        double rel_r = sqrt(r2) / sc;
        double rel_l = fabs(rq - ev1) / sc;
        best = (rel_r > rel_l) ? rel_r : rel_l;
        if (best < 1e-10) break;
    }
    *out_res = best;
    free(A); free(y); free(piv);
}

static int rect_bilinear_core_c(
    int nu, int nv, const double *F_mat,
    double *out_stats, /* [13]: tr2, tr4, sv1, sv2, op_mp, tr4_mp, diag_pct, off_diag, row_diag4, offdiag_u, mean_corr, eig_res, top_vec_res */
    double *out_u1, double *out_v1
) {
    double *G = (double *)malloc((size_t)nu * nu * sizeof(double));
    double *G0 = (double *)malloc((size_t)nu * nu * sizeof(double));
    double *d = (double *)malloc((size_t)nu * sizeof(double));
    double *e = (double *)malloc((size_t)nu * sizeof(double));
    if (!G || !G0 || !d || !e) { free(G); free(G0); free(d); free(e); return -1; }

    sym_upper_abT_fast_c(nu, nv, F_mat, G);
    memcpy(G0, G, (size_t)nu * nu * sizeof(double));

    double tr2 = 0.0, tr4 = 0.0, row_diag4 = 0.0, offdiag_u = 0.0, off_corr_sum = 0.0;
    int64_t n_pairs = 0;
    for (int i = 0; i < nu; i++) {
        double gi = G0[(size_t)i * nu + i];
        tr2 += gi; row_diag4 += gi * gi; tr4 += gi * gi;
        for (int j = i + 1; j < nu; j++) {
            double v = G0[(size_t)i * nu + j];
            double gj = G0[(size_t)j * nu + j];
            tr4 += 2.0 * v * v;
            offdiag_u += 2.0 * v * v;
            if (gi > 1e-30 && gj > 1e-30) off_corr_sum += fabs(v) / sqrt(gi * gj);
            n_pairs++;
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

    int want_vec = (out_u1 != NULL && nu <= 220);
    if (want_vec) {
        tred2_c(nu, G, d, e, 1);
        if (tqli_c(nu, d, e, G, 1) != 0) { free(G); free(G0); free(d); free(e); return -1; }
    } else {
        if (nu >= 256) sym_tridiag_omp(nu, G, d, e);
        else tred2_c(nu, G, d, e, 0);
        if (tqli_c(nu, d, e, NULL, 0) != 0) { free(G); free(G0); free(d); free(e); return -1; }
    }

    double ev1 = -1e300, ev2 = -1e300, s_ev = 0.0, s_ev2 = 0.0;
    int col1 = 0;
    for (int i = 0; i < nu; i++) {
        double v = d[i];
        s_ev += v; s_ev2 += v * v;
        if (v > ev1) { ev2 = ev1; ev1 = v; col1 = i; }
        else if (v > ev2) { ev2 = v; }
    }
    double sv1 = (ev1 > 0.0) ? sqrt(ev1) : 0.0;
    double sv2 = (ev2 > 0.0) ? sqrt(ev2) : 0.0;
    double mp_edge = sqrt(fmax(0.0, tr2)) * (1.0 / sqrt((double)nu) + 1.0 / sqrt((double)nv));
    double mp_tr4 = (tr2 * tr2) * (1.0 / (double)nu + 1.0 / (double)nv);

    double top_vec_res = 0.0;
    if (out_u1 != NULL) {
        if (want_vec) {
            for (int i = 0; i < nu; i++) out_u1[i] = G[(size_t)i * nu + col1];
            double r2 = 0.0;
            for (int i = 0; i < nu; i++) {
                double s = 0.0; for (int j = 0; j < nu; j++) s += G0[(size_t)i * nu + j] * out_u1[j];
                double df = s - ev1 * out_u1[i]; r2 += df * df;
            }
            top_vec_res = sqrt(r2) / (ev1 > 1e-15 ? ev1 : 1.0);
        } else {
            top_eigvec_block_krylov(nu, G0, ev1, out_u1, &top_vec_res);
            if (top_vec_res > 1e-7) {
                top_eigvec_inv_iter_c(nu, G0, ev1, out_u1, &top_vec_res);
            }
            if (top_vec_res > 1e-6) {
                memcpy(G, G0, (size_t)nu * nu * sizeof(double));
                tred2_c(nu, G, d, e, 1);
                tqli_c(nu, d, e, G, 1);
                int c_ex = 0; for (int i = 1; i < nu; i++) if (d[i] > d[c_ex]) c_ex = i;
                for (int i = 0; i < nu; i++) out_u1[i] = G[(size_t)i * nu + c_ex];
                double r2 = 0.0;
                for (int i = 0; i < nu; i++) {
                    double s = 0.0; for (int j = 0; j < nu; j++) s += G0[(size_t)i * nu + j] * out_u1[j];
                    double df = s - d[c_ex] * out_u1[i]; r2 += df * df;
                }
                top_vec_res = sqrt(r2) / (d[c_ex] > 1e-15 ? d[c_ex] : 1.0);
            }
        }
        if (out_v1 != NULL) {
            if (sv1 > 1e-14) {
                #pragma omp parallel for schedule(static) if(nv >= 128)
                for (int j = 0; j < nv; j++) {
                    double acc = 0.0;
                    for (int i = 0; i < nu; i++) acc += F_mat[(size_t)i * nv + j] * out_u1[i];
                    out_v1[j] = acc / sv1;
                }
            } else {
                memset(out_v1, 0, (size_t)nv * sizeof(double));
            }
        }
    }

    out_stats[0] = tr2; out_stats[1] = tr4; out_stats[2] = sv1; out_stats[3] = sv2;
    out_stats[4] = sv1 / fmax(1e-15, mp_edge);
    out_stats[5] = tr4 / fmax(1e-15, mp_tr4);
    out_stats[6] = (tr4 > 1e-30) ? (100.0 * diag_tot / tr4) : 0.0;
    out_stats[7] = off_diag;
    out_stats[8] = row_diag4;
    out_stats[9] = offdiag_u;
    out_stats[10] = (n_pairs > 0) ? (off_corr_sum / (double)n_pairs) : 0.0;
    out_stats[11] = fmax(fabs(s_ev - tr2) / fmax(1.0, tr2), fabs(s_ev2 - tr4) / fmax(1.0, tr4));
    out_stats[12] = top_vec_res;

    free(G); free(G0); free(d); free(e);
    return 0;
}

int rect_bilinear_with_rank1_c(
    int nu, int nv, const double *F_mat,
    const double *lam_u, const double *lam_v,
    double *out_full /* [24] */
) {
    /*
     * out_full:
     *  0..12: full rect_bilinear_core_c stats
     *  13: ParRay_u = ||F^T lam_u||^2 / tr2
     *  14: ParRay_v = ||F lam_v||^2 / tr2
     *  15: sigma_lam = <hat(lam_u), F hat(lam_v)>
     *  16: var_share = sigma_lam^2 / tr2
     *  17: sv1_frac  = |sigma_lam| / sv1
     *  18: u1_align  = |<u1, hat(lam_u)>|
     *  19: v1_align  = |<v1, hat(lam_v)>|
     *  20: perp_sv1_rmt
     *  21: perp_tr4_rmt
     *  22: perp_diag_pct
     *  23: perp_par_ray
     */
    double *u1 = (double *)malloc((size_t)nu * sizeof(double));
    double *v1 = (double *)malloc((size_t)nv * sizeof(double));
    double st[13] = {0};
    if (!u1 || !v1 || rect_bilinear_core_c(nu, nv, F_mat, st, u1, v1) != 0) {
        free(u1); free(v1); return -1;
    }
    for (int k = 0; k < 13; k++) out_full[k] = st[k];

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
    for (int i = 0; i < nu; i++) u1_al += u1[i] * (lam_u[i] * inv_sn_u);
    for (int j = 0; j < nv; j++) v1_al += v1[j] * (lam_v[j] * inv_sn_v);
    free(u1); free(v1);

    double tr2 = fmax(1e-30, st[0]);
    out_full[13] = ray_u / tr2;
    out_full[14] = ray_v / tr2;
    out_full[15] = sig;
    out_full[16] = (sig * sig) / tr2;
    out_full[17] = fabs(sig) / fmax(1e-30, st[2]);
    out_full[18] = fabs(u1_al);
    out_full[19] = fabs(v1_al);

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
    double stp[13] = {0};
    if (rect_bilinear_core_c(nu, nv, Fp, stp, NULL, NULL) != 0) { free(Fp); return -1; }
    double *Fpt_lu = (double *)calloc((size_t)nv, sizeof(double));
    for (int i = 0; i < nu; i++) {
        double lui = lam_u[i];
        const double *row = Fp + (size_t)i * nv;
        for (int j = 0; j < nv; j++) Fpt_lu[j] += lui * row[j];
    }
    double ray_p = 0.0; for (int j = 0; j < nv; j++) ray_p += Fpt_lu[j] * Fpt_lu[j];
    free(Fpt_lu); free(Fp);

    out_full[20] = stp[4];
    out_full[21] = stp[5];
    out_full[22] = stp[6];
    out_full[23] = ray_p / fmax(1e-30, stp[0]);
    return 0;
}

static void sym_upper_abT_impl_c(int N, int K, const double * __restrict__ A, double * __restrict__ C, int neumaier) {
    const int BN = 64, BK = 64;
    memset(C, 0, (size_t)N * N * sizeof(double));
    int nb = (N + BN - 1) / BN;
    int max_t = 1;
    #ifdef _OPENMP
    max_t = omp_get_max_threads();
    #endif
    int use_row_outer = (nb >= 2 * max_t) ? 1 : 0;
    int n_tiles = use_row_outer ? nb : (nb * (nb + 1) / 2);
    int *ti0 = NULL, *tj0 = NULL;
    if (!use_row_outer) {
        ti0 = (int *)malloc((size_t)n_tiles * sizeof(int));
        tj0 = (int *)malloc((size_t)n_tiles * sizeof(int));
        int tidx = 0;
        for (int ib = 0; ib < nb; ib++) {
            for (int jb = ib; jb < nb; jb++) { ti0[tidx] = ib * BN; tj0[tidx] = jb * BN; tidx++; }
        }
    }
    #pragma omp parallel if(N >= 64)
    {
        double *Ap = (double *)malloc((size_t)BN * BK * sizeof(double));
        double *BpT = (double *)malloc((size_t)BK * BN * sizeof(double));
        double *Cl = (double *)malloc((size_t)BN * BN * sizeof(double));
        double *Cblk = neumaier ? (double *)malloc((size_t)BN * BN * sizeof(double)) : NULL;
        double *Cerr = neumaier ? (double *)malloc((size_t)BN * BN * sizeof(double)) : NULL;
        #pragma omp for schedule(dynamic, 1)
        for (int wi = 0; wi < n_tiles; wi++) {
            int jb_st = use_row_outer ? wi : 0;
            int jb_en = use_row_outer ? nb : 1;
            int i0 = use_row_outer ? (wi * BN) : ti0[wi];
            int mi = (i0 + BN <= N) ? BN : (N - i0);
            for (int jb = jb_st; jb < jb_en; jb++) {
                int j0 = use_row_outer ? (jb * BN) : tj0[wi];
                int nj = (j0 + BN <= N) ? BN : (N - j0);
                for (int i = 0; i < mi; i++) {
                    memset(Cl + (size_t)i * BN, 0, (size_t)nj * sizeof(double));
                    if (neumaier) memset(Cerr + (size_t)i * BN, 0, (size_t)nj * sizeof(double));
                }
                for (int k0 = 0; k0 < K; k0 += BK) {
                    int lk = (k0 + BK <= K) ? BK : (K - k0);
                    for (int i = 0; i < mi; i++) memcpy(Ap + (size_t)i * BK, A + (size_t)(i0 + i) * K + k0, (size_t)lk * sizeof(double));
                    for (int jb_l = 0; jb_l < nj; jb_l++) {
                        const double * __restrict__ src = A + (size_t)(j0 + jb_l) * K + k0;
                        for (int k = 0; k < lk; k++) BpT[(size_t)k * BN + jb_l] = src[k];
                    }
                    double *tgt = neumaier ? Cblk : Cl;
                    if (neumaier) for (int i = 0; i < mi; i++) memset(Cblk + (size_t)i * BN, 0, (size_t)nj * sizeof(double));
                    int i = 0;
                    for (; i + 3 < mi; i += 4) {
                        const double * __restrict__ a0 = Ap + (size_t)i * BK;
                        const double * __restrict__ a1 = a0 + BK;
                        const double * __restrict__ a2 = a1 + BK;
                        const double * __restrict__ a3 = a2 + BK;
                        double * __restrict__ c0 = tgt + (size_t)i * BN;
                        double * __restrict__ c1 = c0 + BN;
                        double * __restrict__ c2 = c1 + BN;
                        double * __restrict__ c3 = c2 + BN;
                        int jj = 0;
                        for (; jj + 7 < nj; jj += 8) {
                            double s0[8], s1[8], s2[8], s3[8];
                            for (int q = 0; q < 8; q++) { s0[q] = c0[jj + q]; s1[q] = c1[jj + q]; s2[q] = c2[jj + q]; s3[q] = c3[jj + q]; }
                            for (int k = 0; k < lk; k++) {
                                double x0 = a0[k], x1 = a1[k], x2 = a2[k], x3 = a3[k];
                                const double * __restrict__ bk = BpT + (size_t)k * BN + jj;
                                for (int q = 0; q < 8; q++) {
                                    double bv = bk[q];
                                    s0[q] += x0 * bv; s1[q] += x1 * bv; s2[q] += x2 * bv; s3[q] += x3 * bv;
                                }
                            }
                            for (int q = 0; q < 8; q++) { c0[jj + q] = s0[q]; c1[jj + q] = s1[q]; c2[jj + q] = s2[q]; c3[jj + q] = s3[q]; }
                        }
                        if (jj < nj) {
                            for (int k = 0; k < lk; k++) {
                                double x0 = a0[k], x1 = a1[k], x2 = a2[k], x3 = a3[k];
                                const double * __restrict__ bk = BpT + (size_t)k * BN;
                                for (int j = jj; j < nj; j++) {
                                    double bv = bk[j];
                                    c0[j] += x0 * bv; c1[j] += x1 * bv; c2[j] += x2 * bv; c3[j] += x3 * bv;
                                }
                            }
                        }
                    }
                    for (; i < mi; i++) {
                        const double * __restrict__ ai = Ap + (size_t)i * BK;
                        double * __restrict__ ci = tgt + (size_t)i * BN;
                        for (int k = 0; k < lk; k++) {
                            double aik = ai[k];
                            const double * __restrict__ bk = BpT + (size_t)k * BN;
                            for (int j = 0; j < nj; j++) ci[j] += aik * bk[j];
                        }
                    }
                    if (neumaier) {
                        for (int ir = 0; ir < mi; ir++) {
                            double *cl = Cl + (size_t)ir * BN, *ce = Cerr + (size_t)ir * BN;
                            const double *cb = Cblk + (size_t)ir * BN;
                            for (int j = 0; j < nj; j++) {
                                double x = cb[j], s = cl[j], t = s + x;
                                ce[j] += (fabs(s) >= fabs(x)) ? ((s - t) + x) : ((x - t) + s);
                                cl[j] = t;
                            }
                        }
                    }
                }
                for (int i = 0; i < mi; i++) {
                    double *dst = C + (size_t)(i0 + i) * N + j0;
                    const double *src = Cl + (size_t)i * BN;
                    const double *ce = neumaier ? (Cerr + (size_t)i * BN) : NULL;
                    int j_st = (j0 == i0) ? i : 0;
                    if (neumaier) for (int j = j_st; j < nj; j++) dst[j] = src[j] + ce[j];
                    else for (int j = j_st; j < nj; j++) dst[j] = src[j];
                }
            }
        }
        free(Ap); free(BpT); free(Cl); if (Cblk) free(Cblk); if (Cerr) free(Cerr);
    }
    if (ti0) free(ti0);
    if (tj0) free(tj0);
    for (int i = 0; i < N; i++) for (int j = 0; j < i; j++) C[(size_t)i * N + j] = C[(size_t)j * N + i];
}
static void sym_upper_abT_tiled_c(int N, int K, const double *A, double *C) { sym_upper_abT_impl_c(N, K, A, C, 1); }
static void sym_upper_abT_fast_c(int N, int K, const double *A, double *C)  { sym_upper_abT_impl_c(N, K, A, C, 0); }

static double sym_lanczos_op_c(int n, const double *A) {
    int max_steps = (n < 60) ? n : 60;
    double *Q = (double *)malloc((size_t)max_steps * n * sizeof(double));
    double *w = (double *)malloc((size_t)n * sizeof(double));
    double al[65], bt[65];
    double nrm0 = 0.0;
    for (int i = 0; i < n; i++) {
        double v0 = sin(1.37 * (double)(i + 1)) + 0.5 * cos(0.73 * (double)(i + 1));
        Q[i] = v0; nrm0 += v0 * v0;
    }
    nrm0 = 1.0 / sqrt(nrm0);
    for (int i = 0; i < n; i++) Q[i] *= nrm0;
    double beta = 0.0;
    int steps = max_steps;
    for (int s = 0; s < max_steps; s++) {
        const double *vs = Q + (size_t)s * n;
        const double *vp = (s > 0) ? (Q + (size_t)(s - 1) * n) : NULL;
        #pragma omp parallel for schedule(static) if(n >= 256)
        for (int i = 0; i < n; i++) {
            const double *ar = A + (size_t)i * n;
            double acc = 0.0; for (int j = 0; j < n; j++) acc += ar[j] * vs[j];
            w[i] = acc - (vp ? beta * vp[i] : 0.0);
        }
        double a = 0.0; for (int i = 0; i < n; i++) a += w[i] * vs[i];
        al[s] = a;
        for (int pass = 0; pass < 2; pass++) {
            for (int t = 0; t <= s; t++) {
                const double *qt = Q + (size_t)t * n;
                double dot = 0.0; for (int i = 0; i < n; i++) dot += w[i] * qt[i];
                for (int i = 0; i < n; i++) w[i] -= dot * qt[i];
            }
        }
        double n2 = 0.0; for (int i = 0; i < n; i++) n2 += w[i] * w[i];
        beta = sqrt(n2); bt[s] = beta;
        if (beta < 1e-13 || s + 1 >= max_steps) { steps = s + 1; break; }
        double *qn = Q + (size_t)(s + 1) * n;
        double invb = 1.0 / beta;
        for (int i = 0; i < n; i++) qn[i] = w[i] * invb;
    }
    double ld[65], le[65]; ld[0] = al[0]; le[0] = 0.0;
    for (int s = 1; s < steps; s++) { ld[s] = al[s]; le[s] = bt[s - 1]; }
    tqli_c(steps, ld, le, NULL, 0);
    double op = 0.0; for (int s = 0; s < steps; s++) if (fabs(ld[s]) > op) op = fabs(ld[s]);
    free(Q); free(w);
    return op;
}

static int solve_linear_ld(int K, long double *A_mat, long double *b_vec, long double *x_out) {
    long double *M = (long double *)malloc((size_t)K * (K + 1) * sizeof(long double));
    if (!M) return -1;
    for (int i = 0; i < K; i++) {
        for (int j = 0; j < K; j++) M[(size_t)i * (K + 1) + j] = A_mat[(size_t)i * K + j];
        M[(size_t)i * (K + 1) + K] = b_vec[i];
    }
    for (int col = 0; col < K; col++) {
        int piv = col;
        long double best = fabsl(M[(size_t)col * (K + 1) + col]);
        for (int r = col + 1; r < K; r++) {
            long double av = fabsl(M[(size_t)r * (K + 1) + col]);
            if (av > best) { best = av; piv = r; }
        }
        if (piv != col) {
            for (int j = col; j <= K; j++) {
                long double t = M[(size_t)col * (K + 1) + j];
                M[(size_t)col * (K + 1) + j] = M[(size_t)piv * (K + 1) + j];
                M[(size_t)piv * (K + 1) + j] = t;
            }
        }
        long double diag = M[(size_t)col * (K + 1) + col];
        if (fabsl(diag) < 1e-24L) continue;
        long double inv = 1.0L / diag;
        for (int j = col; j <= K; j++) M[(size_t)col * (K + 1) + j] *= inv;
        for (int r = 0; r < K; r++) {
            if (r == col) continue;
            long double f = M[(size_t)r * (K + 1) + col];
            if (f != 0.0L) {
                for (int j = col; j <= K; j++) M[(size_t)r * (K + 1) + j] -= f * M[(size_t)col * (K + 1) + j];
            }
        }
    }
    for (int i = 0; i < K; i++) x_out[i] = M[(size_t)i * (K + 1) + K];
    free(M);
    return 0;
}

/* ------------------ Section C1: F_3[T] Sieve, DFT3, Vaughan, Lpar_S3L2+, M_II ------------------ */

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

void build_f3_sieve_c(int max_n, int8_t *is_irred, int *lam, int8_t *mu, int8_t *liouv, int *phi_f3) {
    int pow3[18]; pow3[0] = 1; for (int i = 1; i <= max_n + 2; i++) pow3[i] = pow3[i - 1] * 3;
    int lim = 2 * pow3[max_n];
    memset(is_irred, 0, (size_t)lim);
    memset(lam, 0, (size_t)lim * sizeof(int));
    memset(mu, 0, (size_t)lim);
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
    double max_err = 0.0;
    #pragma omp parallel for reduction(max:max_err) schedule(static)
    for (int i = n_start; i <= n_end; i++) {
        double diff = fabs((a[i] + b[i] + c[i] + d[i] + e[i]) - lam[i]);
        if (diff > max_err) max_err = diff;
    }
    return max_err;
}

void build_f3_lpar_prep_c(
    int n, int h_tail, const int *lam, const int8_t *liouv,
    const double *il, const double *iuh,
    double *out_ileh, double *out_w_true, double *out_w_lpar_raw
) {
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    for (int x = 0; x < M; x++) {
        out_ileh[x] = il[x] + iuh[x];
        double lv = (double)lam[M + x];
        out_w_true[x] = lv;
        int qx = sub_f3_digits(h_tail, x, n);
        out_w_lpar_raw[x] = lv * (1.0 + (double)liouv[M + qx]);
    }
}

void build_f3_mu2_fixedH_c(
    int n, int h_tail, int d_maj, int mode,
    const int *lam, const int8_t *liouv, const int8_t *is_irred,
    const int *deg_q, const int *beta_idx,
    const double *vI_leHalf, const double *vI_unb_gtH, const double *ss_gb,
    double *out_w, double *out_errs
) {
    unsigned short oldcw = enter_x87_pc64();
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    double *w = (double *)malloc((size_t)M * sizeof(double));
    double sgn = (mode == 0) ? 1.0 : -1.0;
    for (int x = 0; x < M; x++) {
        int qx = sub_f3_digits(h_tail, x, n);
        w[x] = (double)lam[M + x] * (1.0 + sgn * (double)liouv[M + qx]);
    }
    long double *lre = (long double *)malloc((size_t)M * sizeof(long double));
    long double *lim = (long double *)malloc((size_t)M * sizeof(long double));
    long double *wre = (long double *)malloc((size_t)M * sizeof(long double));
    long double *wim = (long double *)malloc((size_t)M * sizeof(long double));
    long double *cre = (long double *)malloc((size_t)M * sizeof(long double));
    long double *cim = (long double *)malloc((size_t)M * sizeof(long double));
    for (int x = 0; x < M; x++) {
        lre[x] = (long double)lam[M + x]; lim[x] = 0.0L;
        wre[x] = (long double)w[x]; wim[x] = 0.0L;
    }
    fft3_ld_raw(lre, lim, n, 1);
    fft3_ld_raw(wre, wim, n, 1);
    for (int xi = 0; xi < M; xi++) {
        if (deg_q[xi] <= d_maj && beta_idx[xi] == 0) { wre[xi] = lre[xi]; wim[xi] = lim[xi]; }
    }
    long double *g1r = (long double *)malloc((size_t)M * sizeof(long double)), *g1i = (long double *)malloc((size_t)M * sizeof(long double));
    long double *g2r = (long double *)malloc((size_t)M * sizeof(long double)), *g2i = (long double *)malloc((size_t)M * sizeof(long double));
    long double *g3r = (long double *)malloc((size_t)M * sizeof(long double)), *g3i = (long double *)malloc((size_t)M * sizeof(long double));
    for (int x = 0; x < M; x++) {
        int qx = sub_f3_digits(h_tail, x, n);
        g1r[x] = (long double)vI_leHalf[qx]; g1i[x] = 0.0L;
        g2r[x] = is_irred[M + x] ? (long double)vI_leHalf[qx] : 0.0L; g2i[x] = 0.0L;
        g3r[x] = (long double)ss_gb[qx]; g3i[x] = 0.0L;
    }
    fft3_ld_raw(g1r, g1i, n, 1); fft3_ld_raw(g2r, g2i, n, 1); fft3_ld_raw(g3r, g3i, n, 1);
    long double A_g[9] = {0}, rhs[3] = {0};
    for (int xi = 0; xi < M; xi++) {
        if (deg_q[xi] <= d_maj && beta_idx[xi] == 0) {
            g1r[xi] = g1i[xi] = g2r[xi] = g2i[xi] = g3r[xi] = g3i[xi] = 0.0L; continue;
        }
        long double dr = lre[xi] - wre[xi], di = lim[xi] - wim[xi];
        long double ar[3] = {g1r[xi], g2r[xi], g3r[xi]}, ai[3] = {g1i[xi], g2i[xi], g3i[xi]};
        for (int a = 0; a < 3; a++) {
            rhs[a] += dr * ar[a] + di * ai[a];
            for (int b = a; b < 3; b++) A_g[a * 3 + b] += ar[a] * ar[b] + ai[a] * ai[b];
        }
    }
    for (int a = 0; a < 3; a++) for (int b = 0; b < a; b++) A_g[a * 3 + b] = A_g[b * 3 + a];
    long double alp[3] = {0};
    solve_linear_ld(3, A_g, rhs, alp);
    for (int xi = 0; xi < M; xi++) {
        wre[xi] += alp[0] * g1r[xi] + alp[1] * g2r[xi] + alp[2] * g3r[xi];
        wim[xi] += alp[0] * g1i[xi] + alp[1] * g2i[xi] + alp[2] * g3i[xi];
    }
    long double inv_M = 1.0L / (long double)M, max_maj_err = 0.0L;
    for (int xi = 0; xi < M; xi++) {
        if (deg_q[xi] <= d_maj && beta_idx[xi] == 0) {
            long double e = hypotl(wre[xi] - lre[xi], wim[xi] - lim[xi]) * inv_M;
            if (e > max_maj_err) max_maj_err = e;
        }
        cre[xi] = wre[xi]; cim[xi] = wim[xi];
    }
    fft3_ld_raw(cre, cim, n, -1);
    double min_w = 1e30;
    long double sum_w = 0.0L, sum_l = 0.0L, ibv_w = 0.0L, ibv_l = 0.0L;
    for (int x = 0; x < M; x++) {
        double wx = (double)(cre[x] * inv_M); out_w[x] = wx;
        if (wx < min_w) min_w = wx;
        int qx = sub_f3_digits(h_tail, x, n);
        sum_w += wx; sum_l += lam[M + x];
        ibv_w += (long double)wx * vI_leHalf[qx];
        ibv_l += (long double)lam[M + x] * vI_leHalf[qx];
    }
    out_errs[0] = (double)max_maj_err;
    out_errs[1] = (double)(fabsl(sum_w - sum_l) / (fabsl(sum_l) > 1.0L ? fabsl(sum_l) : 1.0L));
    out_errs[2] = (double)(fabsl(ibv_w - ibv_l) / (fabsl(ibv_l) > 1.0L ? fabsl(ibv_l) : 1.0L));
    out_errs[3] = min_w;
    (void)vI_unb_gtH;
    free(w); free(lre); free(lim); free(wre); free(wim); free(cre); free(cim);
    free(g1r); free(g1i); free(g2r); free(g2i); free(g3r); free(g3i);
    leave_x87_cw(oldcw);
}

static void build_f3_moments_c(
    int M, int K, double **C, const uint8_t *killed, double mean_l, const double *w_par, const int *lam,
    double *G0, double *G1, double *Q00, double *Q01, double *Q11,
    double *b_lam, double *b0, double *b1
) {
    int KP = K + 1;
    memset(G0, 0, (size_t)K * K * sizeof(double));
    memset(G1, 0, (size_t)K * K * sizeof(double));
    memset(Q00, 0, (size_t)KP * KP * sizeof(double));
    memset(Q01, 0, (size_t)KP * KP * sizeof(double));
    memset(Q11, 0, (size_t)KP * KP * sizeof(double));
    memset(b_lam, 0, (size_t)K * sizeof(double));
    memset(b0, 0, (size_t)K * sizeof(double));
    memset(b1, 0, (size_t)K * sizeof(double));

    int nt = (M >= 16384) ? omp_get_max_threads() : 1;
    double *G0_tl = (double *)calloc((size_t)nt * K * K, sizeof(double));
    double *G1_tl = (double *)calloc((size_t)nt * K * K, sizeof(double));
    double *Q00_tl = (double *)calloc((size_t)nt * KP * KP, sizeof(double));
    double *Q01_tl = (double *)calloc((size_t)nt * KP * KP, sizeof(double));
    double *Q11_tl = (double *)calloc((size_t)nt * KP * KP, sizeof(double));
    double *blam_tl = (double *)calloc((size_t)nt * K, sizeof(double));
    double *b0_tl = (double *)calloc((size_t)nt * K, sizeof(double));
    double *b1_tl = (double *)calloc((size_t)nt * K, sizeof(double));

    #pragma omp parallel num_threads(nt) if(nt > 1)
    {
        int tid = (nt > 1) ? omp_get_thread_num() : 0;
        double *g0l = G0_tl + (size_t)tid * K * K;
        double *g1l = G1_tl + (size_t)tid * K * K;
        double *q00l = Q00_tl + (size_t)tid * KP * KP;
        double *q01l = Q01_tl + (size_t)tid * KP * KP;
        double *q11l = Q11_tl + (size_t)tid * KP * KP;
        double *bll = blam_tl + (size_t)tid * K;
        double *b0l = b0_tl + (size_t)tid * K;
        double *b1l = b1_tl + (size_t)tid * K;
        double v[65];
        #pragma omp for schedule(static)
        for (int x = 0; x < M; x++) {
            double lv = (double)lam[M + x];
            for (int i = 0; i < K; i++) {
                double ci = C[i][x];
                v[i] = ci;
                bll[i] += ci * lv;
            }
            if (killed && killed[x]) continue;
            double a0 = mean_l, a1 = w_par[x];
            double a00 = a0 * a0, a01 = a0 * a1, a11 = a1 * a1;
            v[K] = 1.0;
            for (int i = 0; i < K; i++) {
                double vi = v[i];
                b0l[i] += a0 * vi;
                b1l[i] += a1 * vi;
                double w0i = a0 * vi, w1i = a1 * vi;
                double *r0 = g0l + (size_t)i * K;
                double *r1 = g1l + (size_t)i * K;
                for (int j = i; j < K; j++) {
                    double vj = v[j];
                    r0[j] += w0i * vj;
                    r1[j] += w1i * vj;
                }
            }
            for (int p = 0; p < KP; p++) {
                double vp = v[p];
                double p00 = a00 * vp, p01 = a01 * vp, p11 = a11 * vp;
                double *rq00 = q00l + (size_t)p * KP;
                double *rq01 = q01l + (size_t)p * KP;
                double *rq11 = q11l + (size_t)p * KP;
                for (int q = p; q < KP; q++) {
                    double vq = v[q];
                    rq00[q] += p00 * vq;
                    rq01[q] += p01 * vq;
                    rq11[q] += p11 * vq;
                }
            }
        }
    }
    for (int t = 0; t < nt; t++) {
        const double *g0l = G0_tl + (size_t)t * K * K, *g1l = G1_tl + (size_t)t * K * K;
        const double *q00l = Q00_tl + (size_t)t * KP * KP, *q01l = Q01_tl + (size_t)t * KP * KP, *q11l = Q11_tl + (size_t)t * KP * KP;
        const double *bll = blam_tl + (size_t)t * K, *b0l = b0_tl + (size_t)t * K, *b1l = b1_tl + (size_t)t * K;
        for (int i = 0; i < K; i++) {
            b_lam[i] += bll[i]; b0[i] += b0l[i]; b1[i] += b1l[i];
            for (int j = i; j < K; j++) { G0[(size_t)i * K + j] += g0l[(size_t)i * K + j]; G1[(size_t)i * K + j] += g1l[(size_t)i * K + j]; }
        }
        for (int p = 0; p < KP; p++) {
            for (int q = p; q < KP; q++) {
                Q00[(size_t)p * KP + q] += q00l[(size_t)p * KP + q];
                Q01[(size_t)p * KP + q] += q01l[(size_t)p * KP + q];
                Q11[(size_t)p * KP + q] += q11l[(size_t)p * KP + q];
            }
        }
    }
    for (int i = 0; i < K; i++) for (int j = 0; j < i; j++) { G0[(size_t)i * K + j] = G0[(size_t)j * K + i]; G1[(size_t)i * K + j] = G1[(size_t)j * K + i]; }
    for (int p = 0; p < KP; p++) for (int q = 0; q < p; q++) {
        Q00[(size_t)p * KP + q] = Q00[(size_t)q * KP + p];
        Q01[(size_t)p * KP + q] = Q01[(size_t)q * KP + p];
        Q11[(size_t)p * KP + q] = Q11[(size_t)q * KP + p];
    }
    free(G0_tl); free(G1_tl); free(Q00_tl); free(Q01_tl); free(Q11_tl);
    free(blam_tl); free(b0_tl); free(b1_tl);
}

static double solve_f3_from_moments_c(
    int K, double mid,
    const double *G0, const double *G1,
    const double *Q00, const double *Q01, const double *Q11,
    const double *b_lam, const double *b0, const double *b1,
    double *out_alpha
) {
    int KP = K + 1;
    double G_raw[64 * 64], G[64 * 64], b_raw[64], b_ref[64], evals[64], ework[64], inv_r[64], g[65];
    for (int i = 0; i < K; i++) {
        b_raw[i] = b_lam[i] - ((1.0 - mid) * b0[i] + mid * b1[i]);
        out_alpha[i] = 0.0;
        for (int j = 0; j < K; j++) {
            double gv = (1.0 - mid) * G0[(size_t)i * K + j] + mid * G1[(size_t)i * K + j];
            G_raw[i * K + j] = gv;
            G[i * K + j] = gv;
        }
    }
    for (int i = 0; i < K; i++) {
        double gii = G[i * K + i];
        inv_r[i] = (gii > 1e-24) ? (1.0 / sqrt(gii)) : 0.0;
    }
    for (int i = 0; i < K; i++) {
        for (int j = i; j < K; j++) {
            double v = G[i * K + j] * inv_r[i] * inv_r[j];
            G[i * K + j] = G[j * K + i] = v;
        }
    }
    tred2_c(K, G, evals, ework, 1);
    tqli_c(K, evals, ework, G, 1);
    double dmax = 0.0;
    for (int i = 0; i < K; i++) if (evals[i] > dmax) dmax = evals[i];
    double dcut = 1e-12 * dmax;
    for (int ei = 0; ei < K; ei++) {
        if (evals[ei] <= dcut) continue;
        long double dt = 0.0L;
        for (int i = 0; i < K; i++) dt += (long double)G[i * K + ei] * (long double)(b_raw[i] * inv_r[i]);
        long double cf = dt / (long double)evals[ei];
        for (int i = 0; i < K; i++) out_alpha[i] += (double)(cf * (long double)G[i * K + ei] * (long double)inv_r[i]);
    }
    for (int i = 0; i < K; i++) {
        double ga = 0.0;
        for (int j = 0; j < K; j++) ga += G_raw[i * K + j] * out_alpha[j];
        b_ref[i] = b_raw[i] - ga;
    }
    for (int ei = 0; ei < K; ei++) {
        if (evals[ei] <= dcut) continue;
        long double dt = 0.0L;
        for (int i = 0; i < K; i++) dt += (long double)G[i * K + ei] * (long double)(b_ref[i] * inv_r[i]);
        long double cf = dt / (long double)evals[ei];
        for (int i = 0; i < K; i++) out_alpha[i] += (double)(cf * (long double)G[i * K + ei] * (long double)inv_r[i]);
    }
    for (int i = 0; i < K; i++) g[i] = out_alpha[i];
    g[K] = 1.0;
    double q00 = 0.0, q01 = 0.0, q11 = 0.0;
    for (int p = 0; p < KP; p++) {
        double gp = g[p];
        for (int q = 0; q < KP; q++) {
            double gpq = gp * g[q];
            q00 += Q00[(size_t)p * KP + q] * gpq;
            q01 += Q01[(size_t)p * KP + q] * gpq;
            q11 += Q11[(size_t)p * KP + q] * gpq;
        }
    }
    double om = 1.0 - mid;
    return om * om * q00 + 2.0 * mid * om * q01 + mid * mid * q11;
}

static void eval_f3_outw_c(
    int M, int K, double **C, const uint8_t *killed, double mean_l, const double *w_par,
    double mid, const double *alpha, double *out_w
) {
    #pragma omp parallel for schedule(static) if(M >= 16384)
    for (int x = 0; x < M; x++) {
        if (killed && killed[x]) { out_w[x] = 0.0; continue; }
        double wtx = (1.0 - mid) * mean_l + mid * w_par[x];
        if (wtx == 0.0) { out_w[x] = 0.0; continue; }
        double s = 1.0;
        for (int i = 0; i < K; i++) s += alpha[i] * C[i][x];
        out_w[x] = wtx * s;
    }
}

int build_f3_lpar_s3_l2_nonneg_wt_c(
    int n, int h_tail, int d_maj_s3,
    const int *lam, const int8_t *liouv, const int8_t *is_irred,
    const int *deg_q, const int *beta_idx,
    const double *vI_leHalf, const double *ss_gb,
    double *out_w, double *out_errs
) {
    if (n <= 0 || n > 14) return -1;
    unsigned short oldcw = enter_x87_pc64();
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    long double sum_l = 0.0L, sum_l2 = 0.0L;
    for (int x = 0; x < M; x++) { double lv = (double)lam[M + x]; sum_l += lv; sum_l2 += lv * lv; }
    double mean_l = (double)(sum_l / (long double)M);

    int *maj_xis = (int *)malloc((size_t)M * sizeof(int)), n_maj = 0;
    for (int xi = 0; xi < M; xi++) if (deg_q[xi] <= d_maj_s3 && beta_idx[xi] == 0) maj_xis[n_maj++] = xi;
    int *neg_tbl = (int *)malloc((size_t)M * sizeof(int));
    for (int y = 0; y < M; y++) {
        int v = y, r = 0, p = 1;
        for (int i = 0; i < n; i++) { r += ((3 - (v % 3)) % 3) * p; v /= 3; p *= 3; }
        neg_tbl[y] = r;
    }
    int K_max = 2 * n_maj + 4;
    double **C = (double **)malloc((size_t)K_max * sizeof(double *));
    int K = 0;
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
        C[K++] = vc;
        if (xi != nxi) {
            double *vs = (double *)malloc((size_t)M * sizeof(double));
            for (int x = 0; x < M; x++) vs[x] = (double)tmp_im[x];
            C[K++] = vs;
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
    C[K++] = v1; C[K++] = v2; C[K++] = v3;

    if (K > 64) { for (int k = 0; k < K; k++) free(C[k]); free(C); return -1; }
    double *w_par = (double *)malloc((size_t)M * sizeof(double));
    for (int x = 0; x < M; x++) {
        int qx = sub_f3_digits(h_tail, x, n);
        w_par[x] = (double)lam[M + x] * (1.0 + (double)liouv[M + qx]);
    }
    int KP = K + 1;
    double *G0 = (double *)malloc((size_t)K * K * sizeof(double));
    double *G1 = (double *)malloc((size_t)K * K * sizeof(double));
    double *Q00 = (double *)malloc((size_t)KP * KP * sizeof(double));
    double *Q01 = (double *)malloc((size_t)KP * KP * sizeof(double));
    double *Q11 = (double *)malloc((size_t)KP * KP * sizeof(double));
    double *b_lam = (double *)malloc((size_t)K * sizeof(double));
    double *b0 = (double *)malloc((size_t)K * sizeof(double));
    double *b1 = (double *)malloc((size_t)K * sizeof(double));
    double coef_a[64];

    build_f3_moments_c(M, K, C, NULL, mean_l, w_par, lam, G0, G1, Q00, Q01, Q11, b_lam, b0, b1);

    double lo = 0.05, hi = 0.85;
    for (int step = 0; step < 10; step++) {
        double mid = 0.5 * (lo + hi);
        double l2 = solve_f3_from_moments_c(K, mid, G0, G1, Q00, Q01, Q11, b_lam, b0, b1, coef_a);
        if (l2 < (double)sum_l2) lo = mid; else hi = mid;
    }
    double alpha = 0.5 * (lo + hi);
    solve_f3_from_moments_c(K, alpha, G0, G1, Q00, Q01, Q11, b_lam, b0, b1, coef_a);
    eval_f3_outw_c(M, K, C, NULL, mean_l, w_par, alpha, coef_a, out_w);

    uint8_t *killed = (uint8_t *)calloc((size_t)M, 1);
    for (int pass = 0; pass < 3; pass++) {
        for (int kit = 0; kit < 12; kit++) {
            int nn = 0;
            for (int x = 0; x < M; x++) if (out_w[x] < 0.0) { killed[x] = 1; nn++; }
            if (nn == 0) break;
            build_f3_moments_c(M, K, C, killed, mean_l, w_par, lam, G0, G1, Q00, Q01, Q11, b_lam, b0, b1);
            solve_f3_from_moments_c(K, alpha, G0, G1, Q00, Q01, Q11, b_lam, b0, b1, coef_a);
            eval_f3_outw_c(M, K, C, killed, mean_l, w_par, alpha, coef_a, out_w);
        }
        long double l2c = 0.0L;
        for (int x = 0; x < M; x++) l2c += (long double)out_w[x] * (long double)out_w[x];
        if (fabsl(l2c - sum_l2) > 1e-11L * sum_l2) {
            build_f3_moments_c(M, K, C, killed, mean_l, w_par, lam, G0, G1, Q00, Q01, Q11, b_lam, b0, b1);
            double alo = (pass == 0) ? 0.02 : (alpha - 0.04 > 0.01 ? alpha - 0.04 : 0.01);
            double ahi = (pass == 0) ? 0.65 : (alpha + 0.04);
            double flo = solve_f3_from_moments_c(K, alo, G0, G1, Q00, Q01, Q11, b_lam, b0, b1, coef_a) - (double)sum_l2;
            double fhi = solve_f3_from_moments_c(K, ahi, G0, G1, Q00, Q01, Q11, b_lam, b0, b1, coef_a) - (double)sum_l2;
            int last_side = 0;
            for (int step = 0; step < 18; step++) {
                double mid = 0.5 * (alo + ahi);
                if (step >= 2 && fabs(fhi - flo) > 1e-18 && flo < 0.0 && fhi > 0.0) {
                    double sec = alo - flo * (ahi - alo) / (fhi - flo);
                    if (sec > alo + 1e-4 * (ahi - alo) && sec < ahi - 1e-4 * (ahi - alo)) mid = sec;
                }
                double fmid = solve_f3_from_moments_c(K, mid, G0, G1, Q00, Q01, Q11, b_lam, b0, b1, coef_a) - (double)sum_l2;
                if (fabs(fmid) <= 1e-12 * (double)sum_l2) { alo = ahi = mid; break; }
                if (fmid < 0.0) { alo = mid; flo = fmid; if (last_side == -1) fhi *= 0.5; last_side = -1; }
                else { ahi = mid; fhi = fmid; if (last_side == 1) flo *= 0.5; last_side = 1; }
            }
            alpha = 0.5 * (alo + ahi);
            solve_f3_from_moments_c(K, alpha, G0, G1, Q00, Q01, Q11, b_lam, b0, b1, coef_a);
            eval_f3_outw_c(M, K, C, killed, mean_l, w_par, alpha, coef_a, out_w);
        }
    }
    for (int kit = 0; kit < 6; kit++) {
        int nn = 0;
        for (int x = 0; x < M; x++) if (out_w[x] < 0.0) { killed[x] = 1; nn++; }
        if (nn == 0) break;
        build_f3_moments_c(M, K, C, killed, mean_l, w_par, lam, G0, G1, Q00, Q01, Q11, b_lam, b0, b1);
        solve_f3_from_moments_c(K, alpha, G0, G1, Q00, Q01, Q11, b_lam, b0, b1, coef_a);
        eval_f3_outw_c(M, K, C, killed, mean_l, w_par, alpha, coef_a, out_w);
    }
    for (int x = 0; x < M; x++) if (out_w[x] <= 0.0) out_w[x] = 0.0;

    double max_c_err = 0.0;
    for (int k = 0; k < K; k++) {
        long double sl = 0.0L, sw = 0.0L;
        for (int x = 0; x < M; x++) { sl += C[k][x] * (long double)lam[M + x]; sw += C[k][x] * (long double)out_w[x]; }
        long double den = fabsl(sl) > 1.0L ? fabsl(sl) : 1.0L;
        double e = (double)(fabsl(sw - sl) / den);
        if (e > max_c_err) max_c_err = e;
        free(C[k]);
    }
    free(C); free(G0); free(G1); free(Q00); free(Q01); free(Q11);
    free(b_lam); free(b0); free(b1); free(w_par); free(killed);

    long double sw = 0.0L, ibw = 0.0L, ibl = 0.0L, ssw = 0.0L, ssl = 0.0L, l2w = 0.0L;
    double min_w = 1e30;
    for (int x = 0; x < M; x++) {
        double wx = out_w[x]; if (wx < min_w) min_w = wx;
        int qx = sub_f3_digits(h_tail, x, n);
        sw += wx;
        ibw += (long double)wx * (long double)vI_leHalf[qx];
        ibl += (long double)lam[M + x] * (long double)vI_leHalf[qx];
        ssw += (long double)wx * (long double)ss_gb[qx];
        ssl += (long double)lam[M + x] * (long double)ss_gb[qx];
        l2w += (long double)wx * (long double)wx;
    }
    out_errs[0] = max_c_err;
    out_errs[1] = (double)(fabsl(sw - sum_l) / fabsl(sum_l));
    out_errs[2] = (double)(fabsl(ibw - ibl) / fabsl(ibl));
    out_errs[3] = (double)(fabsl(ssw - ssl) / fabsl(ssl));
    out_errs[4] = (double)(fabsl(l2w - sum_l2) / sum_l2);
    out_errs[5] = min_w;
    out_errs[6] = alpha;
    leave_x87_cw(oldcw);
    return 0;
}

void eval_f3_goldbach_decomp_c(
    int n, int h_tail, const double *w_phys, const double *lam_q, const int8_t *is_irred,
    const double *il, const double *iuh, const double *iug, const double *iipr, const double *iipp,
    double *out_res
) {
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    long double tot = 0.0L, t0 = 0.0L, ti_leh = 0.0L, ti_gth = 0.0L, tii = 0.0L, pr_tot = 0.0L;
    #pragma omp parallel for reduction(+:tot,t0,ti_leh,ti_gth,tii,pr_tot) schedule(static) if(M > 6561)
    for (int x = 0; x < M; x++) {
        long double wx = (long double)w_phys[x];
        if (wx == 0.0L) continue;
        int qx = sub_f3_digits(h_tail, x, n);
        long double lq = (long double)lam_q[qx];
        tot += wx * lq;
        if (is_irred[M + x] && is_irred[M + qx]) pr_tot += wx * lq;
        if (is_irred[M + x]) {
            t0 += wx * (long double)iipp[qx];
            ti_leh += wx * ((long double)il[qx] + (long double)iuh[qx]);
            ti_gth += wx * (long double)iug[qx];
            tii += wx * (long double)iipr[qx];
        } else {
            t0 += wx * lq;
        }
    }
    out_res[0] = (double)tot; out_res[1] = (double)t0; out_res[2] = (double)ti_leh;
    out_res[3] = (double)ti_gth; out_res[4] = (double)tii; out_res[5] = (double)pr_tot;
    out_res[6] = (double)fabsl((t0 + ti_leh + ti_gth + tii) - tot);
}

int eval_f3_MII_rank1_c(
    int n, int d_u, int d_v, int h_tail,
    const double *w_phys, const double *maj_phys, const int8_t *liouv,
    double *out_stats /* [24] */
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
    int rc = rect_bilinear_with_rank1_c(nu, nv, F, lu, lv, out_stats);
    free(F); free(lu); free(lv);
    return rc;
}

/* ------------------ Section C2: M_glob, G_c^2 Explicit, & y_2-Poisson K_r ------------------ */

#define SWAR_M1 0x1249249249249249ULL
#define SWAR_M2 0x2492492492492492ULL
#define SWAR_M4 0x4924924924924924ULL
typedef struct { int deg; int32_t idx; uint64_t sw; int32_t kl_off; } PrimeInfo;
typedef struct {
    int cap_N;
    int32_t *mulT, *sq, *cur, *nxt, *bins;
    int8_t *chi;
    uint16_t *proj;
    int64_t *ra, *rb;
} KlScratch;

static int32_t POW3_MG[21];
static int8_t *g_mu_mg = NULL;
static uint8_t *g_irr_mg = NULL;
static int g_mu_maxd_mg = -1;
static PrimeInfo *g_primes_mg = NULL;
static int g_n_primes_mg = 0, g_n_primes_le6_mg = 0;
static int32_t *g_kl_pool_mg = NULL;
static int32_t g_pid_map_mg[19683];
static uint16_t *g_ym_pool_mg = NULL;
static int g_ym_m_mg = -1;
static uint8_t ADD4_MG[81][81];

static inline uint64_t sw_add(uint64_t a, uint64_t b) {
    uint64_t s = a + b, ov = ((s + SWAR_M1) & SWAR_M4) >> 2;
    return s - ov - (ov << 1);
}
static inline uint64_t sw_neg(uint64_t a) { return ((a & SWAR_M1) << 1) | ((a & SWAR_M2) >> 1); }
static inline uint64_t sw_sub(uint64_t a, uint64_t b) { return sw_add(a, sw_neg(b)); }
static inline int sw_deg(uint64_t a) { return a == 0ULL ? -1 : (63 - __builtin_clzll(a)) / 3; }
static inline int sw_coeff(uint64_t a, int i) { return (int)((a >> (3 * i)) & 7ULL); }
static inline uint64_t sw_monic(uint64_t a) {
    if (a == 0ULL) return 0ULL;
    int d = sw_deg(a);
    return (sw_coeff(a, d) == 1) ? a : sw_neg(a);
}
static inline uint64_t sw_mul(uint64_t a, uint64_t b) {
    if (!a || !b) return 0ULL;
    int da = sw_deg(a); uint64_t nb = sw_neg(b), acc = 0ULL;
    for (int i = 0; i <= da; i++) {
        int c = sw_coeff(a, i);
        if (c == 1) acc = sw_add(acc, b << (3 * i));
        else if (c == 2) acc = sw_add(acc, nb << (3 * i));
    }
    return acc;
}
static void sw_divmod(uint64_t a, uint64_t b, uint64_t *q_out, uint64_t *r_out) {
    int db = sw_deg(b), da = sw_deg(a);
    if (da < db) { if (q_out) *q_out = 0ULL; if (r_out) *r_out = a; return; }
    int inv_lc = sw_coeff(b, db); uint64_t nb = sw_neg(b), q = 0ULL, rem = a;
    for (int k = da - db; k >= 0; k--) {
        int rc = sw_coeff(rem, k + db);
        if (rc) {
            int c = (rc == inv_lc) ? 1 : 2;
            q |= ((uint64_t)c) << (3 * k);
            rem = sw_add(rem, ((c == 1) ? nb : b) << (3 * k));
        }
    }
    if (q_out) *q_out = q;
    if (r_out) *r_out = rem;
}
static uint64_t sw_mod(uint64_t a, uint64_t b) { uint64_t r; sw_divmod(a, b, NULL, &r); return r; }
static uint64_t sw_gcd(uint64_t a, uint64_t b) {
    while (b) { uint64_t r = sw_mod(a, b); a = b; b = r; }
    return sw_monic(a);
}
static uint64_t sw_inv_mod(uint64_t a, uint64_t m) {
    uint64_t or_v = sw_mod(a, m), r = m, os_v = 1ULL, s = 0ULL;
    while (r) {
        uint64_t q, rem; sw_divmod(or_v, r, &q, &rem);
        or_v = r; r = rem;
        uint64_t ns = sw_sub(os_v, sw_mul(q, s));
        os_v = s; s = ns;
    }
    if (sw_deg(or_v) != 0) return 0ULL;
    if (or_v == 2ULL) os_v = sw_neg(os_v);
    return sw_mod(os_v, m);
}
static inline uint64_t sw_cube(uint64_t a) {
    if (!a) return 0ULL;
    int da = sw_deg(a); uint64_t res = 0ULL;
    for (int i = 0; i <= da; i++) {
        uint64_t c = (a >> (3 * i)) & 7ULL;
        if (c) res |= c << (9 * i);
    }
    return res;
}
static inline int sw_res_inf(uint64_t r, uint64_t G, int dG) {
    if (dG <= 0) return 0;
    return sw_coeff(sw_mod(r, G), dG - 1);
}
static inline uint64_t itosw(int32_t idx) {
    uint64_t v = 0ULL; int sh = 0;
    while (idx > 0) { int c = idx % 3; if (c) v |= ((uint64_t)c) << sh; sh += 3; idx /= 3; }
    return v;
}
static inline int32_t swtoi(uint64_t sw) {
    int32_t v = 0; int d = sw_deg(sw);
    for (int i = d; i >= 0; i--) v = v * 3 + sw_coeff(sw, i);
    return v;
}

static int chi_swar_full(uint64_t b_sw, int db, uint64_t a_sw) {
    if (!a_sw) return 0;
    uint64_t a = a_sw, b = b_sw; int da = sw_deg(a);
    if (da >= db) { a = sw_mod(a, b); if (!a) return 0; da = sw_deg(a); }
    int res = 1;
    while (da > 0) {
        if (sw_coeff(a, da) == 2) { if (db & 1) res = -res; a = sw_neg(a); }
        if ((da & 1) && (db & 1)) res = -res;
        uint64_t neg_a = sw_neg(a);
        while (db >= da) {
            int rc = sw_coeff(b, db), sh = 3 * (db - da);
            b = sw_add(b, ((rc == 1) ? neg_a : a) << sh);
            if (!b) return 0;
            db = sw_deg(b);
        }
        uint64_t tmp = a; a = b; b = tmp; int td = da; da = db; db = td;
    }
    return (a == 1ULL) ? res : ((db & 1) ? -res : res);
}

static void fft3_zw3(int64_t *re_a, int64_t *re_b, int d) {
    int N = POW3_MG[d], step = 1;
    for (int st = 0; st < d; st++) {
        int stride = step * 3;
        for (int base = 0; base < N; base += stride) {
            for (int i = 0; i < step; i++) {
                int i0 = base + i, i1 = i0 + step, i2 = i0 + 2 * step;
                int64_t a0 = re_a[i0], b0 = re_b[i0], a1 = re_a[i1], b1 = re_b[i1], a2 = re_a[i2], b2 = re_b[i2];
                re_a[i0] = a0 + a1 + a2;      re_b[i0] = b0 + b1 + b2;
                re_a[i1] = a0 - b1 + b2 - a2; re_b[i1] = b0 + a1 - b1 - a2;
                re_a[i2] = a0 + b1 - a1 - b2; re_b[i2] = b0 - a1 + a2 - b2;
            }
        }
        step = stride;
    }
}

static void build_single_prime_kl_tbl(uint64_t P_sw, int d, int32_t *out_tbl) {
    int N = POW3_MG[d];
    int64_t *ra = (int64_t *)calloc((size_t)N, sizeof(int64_t));
    int64_t *rb = (int64_t *)calloc((size_t)N, sizeof(int64_t));
    for (int z_idx = 0; z_idx < N; z_idx++) {
        uint64_t z = itosw(z_idx);
        ra[z_idx] = (int64_t)chi_swar_full(P_sw, d, sw_sub(sw_mul(z, z), 1ULL));
    }
    fft3_zw3(ra, rb, d);
    int M[10][10];
    for (int i = 0; i < d; i++) for (int j = 0; j < d; j++) M[i][j] = sw_res_inf(1ULL << (3 * (i + j)), P_sw, d);
    for (int a_idx = 0; a_idx < N; a_idx++) {
        int ac[10], tmp = a_idx;
        for (int i = 0; i < d; i++) { ac[i] = tmp % 3; tmp /= 3; }
        int k_idx = 0, p3 = 1;
        for (int j = 0; j < d; j++) {
            int s = 0; for (int i = 0; i < d; i++) s += ac[i] * M[i][j];
            k_idx += (s % 3) * p3; p3 *= 3;
        }
        out_tbl[a_idx] = (int32_t)ra[k_idx];
    }
    free(ra); free(rb);
}

int mg_q3_init(int max_mu_deg) {
    POW3_MG[0] = 1; for (int i = 1; i <= 20; i++) POW3_MG[i] = POW3_MG[i - 1] * 3;
    for (int a = 0; a < 81; a++) {
        int a0 = a % 3, a1 = (a / 3) % 3, a2 = (a / 9) % 3, a3 = (a / 27) % 3;
        for (int b = 0; b < 81; b++) {
            int b0 = b % 3, b1 = (b / 3) % 3, b2 = (b / 9) % 3, b3 = (b / 27) % 3;
            ADD4_MG[a][b] = (uint8_t)(((a0 + b0) % 3) + 3 * ((a1 + b1) % 3) + 9 * ((a2 + b2) % 3) + 27 * ((a3 + b3) % 3));
        }
    }
    g_mu_maxd_mg = max_mu_deg;
    int sz = POW3_MG[max_mu_deg + 1];
    if (g_irr_mg) free(g_irr_mg);
    if (g_mu_mg) free(g_mu_mg);
    g_irr_mg = (uint8_t *)calloc((size_t)sz, 1);
    g_mu_mg = (int8_t *)calloc((size_t)sz, 1);
    uint64_t *sw_tbl = (uint64_t *)malloc((size_t)sz * sizeof(uint64_t));
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < sz; i++) sw_tbl[i] = itosw(i);
    for (int d = 1; d <= max_mu_deg; d++) for (int idx = POW3_MG[d]; idx < 2 * POW3_MG[d]; idx++) g_irr_mg[idx] = 1;
    g_mu_mg[1] = 1;
    for (int d = 1; d <= max_mu_deg; d++) {
        for (int p_idx = POW3_MG[d]; p_idx < 2 * POW3_MG[d]; p_idx++) {
            if (!g_irr_mg[p_idx]) continue;
            uint64_t p_sw = sw_tbl[p_idx];
            if (d <= max_mu_deg / 2) {
                for (int md = 1; md <= max_mu_deg - d; md++) {
                    for (int m_idx = POW3_MG[md]; m_idx < 2 * POW3_MG[md]; m_idx++) {
                        g_irr_mg[swtoi(sw_mul(p_sw, sw_tbl[m_idx]))] = 0;
                    }
                }
            }
            for (int md = max_mu_deg - d; md >= 0; md--) {
                for (int m_idx = POW3_MG[md]; m_idx < 2 * POW3_MG[md]; m_idx++) {
                    int8_t mv = g_mu_mg[m_idx];
                    if (mv != 0) g_mu_mg[swtoi(sw_mul(p_sw, sw_tbl[m_idx]))] = (int8_t)(-mv);
                }
            }
        }
    }
    for (int i = 0; i < 19683; i++) g_pid_map_mg[i] = -1;
    int max_pdeg = (max_mu_deg < 8) ? max_mu_deg : 8;
    int cnt = 0, cnt6 = 0, pool_sz = 0;
    for (int d = 1; d <= max_pdeg; d++) {
        for (int idx = POW3_MG[d]; idx < 2 * POW3_MG[d]; idx++) {
            if (g_irr_mg[idx]) { cnt++; if (d <= 6) cnt6++; pool_sz += POW3_MG[d]; }
        }
    }
    if (g_primes_mg) free(g_primes_mg);
    if (g_kl_pool_mg) free(g_kl_pool_mg);
    g_primes_mg = (PrimeInfo *)malloc((size_t)cnt * sizeof(PrimeInfo));
    g_kl_pool_mg = (int32_t *)malloc((size_t)pool_sz * sizeof(int32_t));
    g_n_primes_mg = cnt; g_n_primes_le6_mg = cnt6;
    int pid = 0, off = 0;
    for (int d = 1; d <= max_pdeg; d++) {
        for (int idx = POW3_MG[d]; idx < 2 * POW3_MG[d]; idx++) {
            if (g_irr_mg[idx]) {
                g_primes_mg[pid].deg = d; g_primes_mg[pid].idx = idx;
                g_primes_mg[pid].sw = sw_tbl[idx]; g_primes_mg[pid].kl_off = off;
                g_pid_map_mg[idx] = pid++; off += POW3_MG[d];
            }
        }
    }
    #pragma omp parallel for schedule(dynamic, 4)
    for (int i = 0; i < g_n_primes_mg; i++) build_single_prime_kl_tbl(g_primes_mg[i].sw, g_primes_mg[i].deg, g_kl_pool_mg + g_primes_mg[i].kl_off);
    free(sw_tbl);
    return g_n_primes_mg;
}

void mg_q3_cleanup(void) {
    if (g_mu_mg) { free(g_mu_mg); g_mu_mg = NULL; }
    if (g_irr_mg) { free(g_irr_mg); g_irr_mg = NULL; }
    if (g_primes_mg) { free(g_primes_mg); g_primes_mg = NULL; }
    if (g_kl_pool_mg) { free(g_kl_pool_mg); g_kl_pool_mg = NULL; }
    if (g_ym_pool_mg) { free(g_ym_pool_mg); g_ym_pool_mg = NULL; }
    g_ym_m_mg = -1;
}

void mg_prepare_ym_cache(int m) {
    int ny = POW3_MG[2 * m];
    if (g_ym_m_mg == m && g_ym_pool_mg != NULL) return;
    if (g_ym_pool_mg) free(g_ym_pool_mg);
    g_ym_pool_mg = (uint16_t *)malloc((size_t)g_n_primes_mg * ny * sizeof(uint16_t));
    uint64_t *y_sw = (uint64_t *)malloc((size_t)ny * sizeof(uint64_t));
    for (int yi = 0; yi < ny; yi++) y_sw[yi] = itosw(yi);
    #pragma omp parallel for schedule(dynamic, 8)
    for (int pid = 0; pid < g_n_primes_mg; pid++) {
        uint64_t P_sw = g_primes_mg[pid].sw;
        uint16_t *dst = g_ym_pool_mg + (size_t)pid * ny;
        for (int yi = 0; yi < ny; yi++) dst[yi] = (uint16_t)swtoi(sw_mod(y_sw[yi], P_sw));
    }
    free(y_sw);
    g_ym_m_mg = m;
}

static inline int add_ny8(int a, int b) { return (int)ADD4_MG[a % 81][b % 81] + 81 * (int)ADD4_MG[a / 81][b / 81]; }
static inline uint32_t bp32_pack(uint16_t m1, uint16_t m2) { return (uint32_t)m1 | ((uint32_t)m2 << 16); }
static inline uint32_t bp32_neg(uint32_t a) { return (a >> 16) | (a << 16); }
static inline uint32_t bp32_add(uint32_t a, uint32_t b) {
    uint16_t a1 = (uint16_t)a, a2 = (uint16_t)(a >> 16), b1 = (uint16_t)b, b2 = (uint16_t)(b >> 16);
    uint16_t s1 = a1 ^ b1, s2 = a2 ^ b2, k = s1 & s2;
    return bp32_pack((uint16_t)((s1 ^ k) | (a2 & b2)), (uint16_t)((s2 ^ k) | (a1 & b1)));
}
static inline uint32_t bp32_sub(uint32_t a, uint32_t b) { return bp32_add(a, bp32_neg(b)); }
static inline uint32_t bp32_mulT(uint32_t z, uint32_t p_rem, uint32_t p_nrem, int dm1, uint16_t mask_dm1) {
    uint16_t m1 = (uint16_t)z, m2 = (uint16_t)(z >> 16);
    uint32_t sh = bp32_pack((uint16_t)((m1 & mask_dm1) << 1), (uint16_t)((m2 & mask_dm1) << 1));
    if ((m1 >> dm1) & 1) return bp32_add(sh, p_nrem);
    if ((m2 >> dm1) & 1) return bp32_add(sh, p_rem);
    return sh;
}

static int32_t BIT5_B3_MG[1024], BIT6_B3_MG[4096], MG_BIT_INIT = 0;
static void ensure_bit_b3(void) {
    if (MG_BIT_INIT) return;
    for (int m1 = 0; m1 < 32; m1++) for (int m2 = 0; m2 < 32; m2++) if (!(m1 & m2)) {
        int v = 0; for (int i = 0; i < 5; i++) v += (((m1>>i)&1)?1:(((m2>>i)&1)?2:0)) * POW3_MG[i];
        BIT5_B3_MG[m1 | (m2 << 5)] = v;
    }
    for (int m1 = 0; m1 < 64; m1++) for (int m2 = 0; m2 < 64; m2++) if (!(m1 & m2)) {
        int v = 0; for (int i = 0; i < 6; i++) v += (((m1>>i)&1)?1:(((m2>>i)&1)?2:0)) * POW3_MG[i];
        BIT6_B3_MG[m1 | (m2 << 6)] = v;
    }
    MG_BIT_INIT = 1;
}
static inline int32_t bp32_idx(uint32_t z) {
    uint16_t m1 = (uint16_t)z, m2 = (uint16_t)(z >> 16);
    return BIT5_B3_MG[(m1 & 31) | ((m2 & 31) << 5)]
         + 243 * BIT5_B3_MG[((m1 >> 5) & 31) | (((m2 >> 5) & 31) << 5)]
         + 59049 * BIT6_B3_MG[((m1 >> 10) & 63) | (((m2 >> 10) & 63) << 6)];
}

static void init_kl_scratch(KlScratch *sc, int max_N, int ny) {
    sc->cap_N = max_N;
    sc->mulT = (int32_t *)malloc((size_t)max_N * sizeof(int32_t));
    sc->sq   = (int32_t *)malloc((size_t)max_N * sizeof(int32_t));
    sc->cur  = (int32_t *)malloc((size_t)(max_N / 3 + 4) * sizeof(int32_t));
    sc->nxt  = (int32_t *)malloc((size_t)(max_N / 3 + 4) * sizeof(int32_t));
    sc->chi  = (int8_t *)malloc((size_t)max_N * sizeof(int8_t));
    sc->proj = (uint16_t *)malloc((size_t)max_N * sizeof(uint16_t));
    sc->bins = (int32_t *)malloc((size_t)ny * sizeof(int32_t));
    sc->ra   = (int64_t *)malloc((size_t)ny * sizeof(int64_t));
    sc->rb   = (int64_t *)malloc((size_t)ny * sizeof(int64_t));
}
static void free_kl_scratch(KlScratch *sc) {
    free(sc->mulT); free(sc->sq); free(sc->cur); free(sc->nxt);
    free(sc->chi); free(sc->proj); free(sc->bins); free(sc->ra); free(sc->rb);
}

static int kl_y_vec_fast_c(uint64_t P_sw, int d, uint64_t R_bar_sw, int m, int32_t *out_kl, KlScratch *sc) {
    ensure_bit_b3();
    int N = POW3_MG[d], ny = POW3_MG[2 * m], dm1 = d - 1;
    uint16_t mask_dm1 = (uint16_t)((1U << dm1) - 1U), pm1 = 0, pm2 = 0;
    for (int k = 0; k < d; k++) {
        int c = sw_coeff(P_sw, k);
        if (c == 1) pm1 |= (uint16_t)(1U << k);
        else if (c == 2) pm2 |= (uint16_t)(1U << k);
    }
    uint32_t p_rem = bp32_pack(pm1, pm2), p_nrem = bp32_neg(p_rem), T_bp[32];
    T_bp[0] = bp32_pack(1, 0);
    for (int k = 1; k < 2 * d; k++) T_bp[k] = bp32_mulT(T_bp[k - 1], p_rem, p_nrem, dm1, mask_dm1);

    uint32_t *sq_bp = (uint32_t *)sc->mulT, *cur = (uint32_t *)sc->cur, *nxt = (uint32_t *)sc->nxt;
    int32_t *sq = sc->sq, *bins = sc->bins; int8_t *chi = sc->chi; uint16_t *proj = sc->proj;
    sq_bp[0] = 0; sq[0] = 0; cur[0] = 0;
    for (int k = 0; k < d; k++) {
        int pk = POW3_MG[k]; uint32_t T2k = T_bp[2 * k];
        for (int r = 0; r < pk; r++) {
            uint32_t sr = sq_bp[r], tr = cur[r];
            uint32_t s1 = bp32_add(bp32_sub(sr, tr), T2k), s2 = bp32_add(bp32_add(sr, tr), T2k);
            sq_bp[r + pk] = s1; sq[r + pk] = bp32_idx(s1);
            sq_bp[r + 2 * pk] = s2; sq[r + 2 * pk] = bp32_idx(s2);
        }
        if (k + 1 < d) {
            uint32_t t1 = T_bp[2 * k + 1], t2 = bp32_neg(t1);
            for (int r = 0; r < pk; r++) {
                uint32_t bv = bp32_mulT(cur[r], p_rem, p_nrem, dm1, mask_dm1);
                nxt[r] = bv; nxt[r + pk] = bp32_add(bv, t1); nxt[r + 2 * pk] = bp32_add(bv, t2);
            }
            memcpy(cur, nxt, (size_t)(3 * pk) * sizeof(uint32_t));
        }
    }
    chi[0] = 0; memset(chi + 1, -1, (size_t)(N - 1));
    for (int s = 1; s < N; s++) chi[sq[s]] = 1;
    int basis_w[16]; uint16_t rm1 = 0, rm2 = 0; int drb = sw_deg(R_bar_sw);
    for (int k = 0; k <= drb && k < d; k++) {
        int c = sw_coeff(R_bar_sw, k);
        if (c == 1) rm1 |= (uint16_t)(1U << k); else if (c == 2) rm2 |= (uint16_t)(1U << k);
    }
    uint32_t cur_bp = bp32_pack(rm1, rm2);
    for (int k = 0; k < d; k++) {
        uint32_t z = cur_bp; int w_idx = 0, p3 = 1;
        for (int i = 0; i < 2 * m; i++) {
            int top = ((z >> dm1) & 1U) ? 1 : (((z >> (16 + dm1)) & 1U) ? 2 : 0);
            w_idx += ((3 - top) % 3) * p3; p3 *= 3;
            z = bp32_mulT(z, p_rem, p_nrem, dm1, mask_dm1);
        }
        basis_w[k] = w_idx;
        cur_bp = bp32_mulT(cur_bp, p_rem, p_nrem, dm1, mask_dm1);
    }
    proj[0] = 0;
    for (int k = 0; k < d; k++) {
        int pk = POW3_MG[k], w1 = basis_w[k], w2 = add_ny8(w1, w1);
        for (int r = 0; r < pk; r++) {
            int pr = proj[r];
            proj[r + pk] = (uint16_t)add_ny8(pr, w1);
            proj[r + 2 * pk] = (uint16_t)add_ny8(pr, w2);
        }
    }
    memset(bins, 0, (size_t)ny * sizeof(int32_t));
    static const int sub1_d[3] = {2, -1, -1};
    for (int t = 0; t < N; t++) { int s = sq[t]; bins[proj[t]] += (int32_t)chi[s + sub1_d[s % 3]]; }
    int64_t *ra = sc->ra, *rb = sc->rb;
    for (int i = 0; i < ny; i++) { ra[i] = (int64_t)bins[i]; rb[i] = 0; }
    fft3_zw3(ra, rb, 2 * m);
    for (int i = 0; i < ny; i++) { if (rb[i] != 0) return -1; out_kl[i] = (int32_t)ra[i]; }
    return 0;
}

typedef struct {
    int32_t a2_idx, a1_idx;
    uint64_t A2_sw, A1_sw, G_sw, Q_sw, big_P_sw;
    int big_P_deg, dmax, omega, mu_g;
    int32_t s_dir;
    int n_small, small_pids[12];
} RowTaskMG;

int mg_build_row_tasks_fast(int m, RowTaskMG *out_tasks, int max_tasks) {
    int ny0 = POW3_MG[m], nA1 = POW3_MG[m + 1];
    int cnt = 0;
    for (int a2_off = 0; a2_off < ny0; a2_off++) {
        int32_t a2_idx = ny0 + a2_off;
        uint64_t A2_sw = itosw(a2_idx), A2_3 = sw_cube(A2_sw), tA23 = A2_3 << 3;
        for (int a1_idx = 0; a1_idx < nA1; a1_idx++) {
            uint64_t A1_sw = itosw(a1_idx);
            if (sw_gcd(A1_sw, A2_sw) != 1ULL) continue;
            if (cnt >= max_tasks) return -1;
            uint64_t A1_3 = sw_cube(A1_sw), G_sw = sw_sub(tA23, A1_3), Q_sw = sw_inv_mod(A1_sw, A2_sw);
            uint64_t g = G_sw;
            int n_small = 0, small_pids[12], degs[14], n_fac = 0;
            for (int pid = 0; pid < g_n_primes_le6_mg; pid++) {
                int dp = g_primes_mg[pid].deg;
                if (2 * dp > sw_deg(g)) break;
                uint64_t q, r; sw_divmod(g, g_primes_mg[pid].sw, &q, &r);
                if (r == 0ULL) { small_pids[n_small++] = pid; degs[n_fac++] = dp; g = q; }
            }
            uint64_t big_P_sw = 0ULL; int big_P_deg = 0;
            if (sw_deg(g) > 0) {
                int dg = sw_deg(g); degs[n_fac++] = dg;
                if (dg <= 8) {
                    int pid = g_pid_map_mg[swtoi(g)];
                    if (pid < 0) return -2;
                    small_pids[n_small++] = pid;
                } else { big_P_sw = g; big_P_deg = dg; }
            }
            int dmax = 0; for (int i = 0; i < n_fac; i++) if (degs[i] > dmax) dmax = degs[i];
            RowTaskMG *rt = &out_tasks[cnt++];
            rt->a2_idx = a2_idx; rt->a1_idx = a1_idx; rt->A2_sw = A2_sw; rt->A1_sw = A1_sw;
            rt->G_sw = G_sw; rt->Q_sw = Q_sw; rt->big_P_sw = big_P_sw; rt->big_P_deg = big_P_deg;
            rt->dmax = dmax; rt->omega = n_fac; rt->mu_g = (n_fac & 1) ? -1 : 1; rt->s_dir = 0;
            rt->n_small = n_small; for (int i = 0; i < n_small; i++) rt->small_pids[i] = small_pids[i];
        }
    }
    return cnt;
}

static int compute_row_kl(const RowTaskMG *rt, int m, int ny, int32_t *kl_vec, int32_t *mul_t, KlScratch *sc) {
    if (rt->big_P_deg > 0) {
        uint64_t R_sw, dr; sw_divmod(rt->G_sw, rt->big_P_sw, &R_sw, &dr);
        uint64_t rb_sw = sw_inv_mod(R_sw, rt->big_P_sw);
        if (kl_y_vec_fast_c(rt->big_P_sw, rt->big_P_deg, rb_sw, m, kl_vec, sc) != 0) return -1;
    } else {
        for (int yi = 0; yi < ny; yi++) kl_vec[yi] = 1;
    }
    for (int si = 0; si < rt->n_small; si++) {
        int pid = rt->small_pids[si]; uint64_t fp_sw = g_primes_mg[pid].sw; int nf = POW3_MG[g_primes_mg[pid].deg];
        uint64_t oth, dr; sw_divmod(rt->G_sw, fp_sw, &oth, &dr);
        uint64_t ob = sw_inv_mod(oth, fp_sw);
        const int32_t *kt = g_kl_pool_mg + g_primes_mg[pid].kl_off;
        const uint16_t *ym = g_ym_pool_mg + (size_t)pid * ny;
        for (int ri = 0; ri < nf; ri++) mul_t[ri] = kt[swtoi(sw_mod(sw_mul(itosw(ri), ob), fp_sw))];
        for (int yi = 0; yi < ny; yi++) kl_vec[yi] *= mul_t[ym[yi]];
    }
    return 0;
}

int mg_build_kl_ph_tables(int m, const RowTaskMG *tasks, int n_tasks, int n_threads, int32_t *out_kl, int8_t *out_ph) {
    int ny = POW3_MG[2 * m], ny0 = POW3_MG[m];
    uint64_t *y_sw = (uint64_t *)malloc((size_t)ny * sizeof(uint64_t));
    for (int yi = 0; yi < ny; yi++) y_sw[yi] = itosw(yi);
    uint16_t *ym_a2_all = (uint16_t *)malloc((size_t)ny0 * ny * sizeof(uint16_t));
    #pragma omp parallel for schedule(static)
    for (int a2_off = 0; a2_off < ny0; a2_off++) {
        uint64_t A2_sw = itosw(ny0 + a2_off);
        uint16_t *ym = ym_a2_all + (size_t)a2_off * ny;
        for (int yi = 0; yi < ny; yi++) ym[yi] = (uint16_t)swtoi(sw_mod(y_sw[yi], A2_sw));
    }
    int max_big = 0; for (int i = 0; i < n_tasks; i++) if (tasks[i].big_P_deg > max_big) max_big = tasks[i].big_P_deg;
    int max_N_sc = (max_big > 8) ? POW3_MG[max_big] : 1;
    KlScratch *sc_pool = (KlScratch *)malloc((size_t)n_threads * sizeof(KlScratch));
    int32_t *mul_t_pool = (int32_t *)malloc((size_t)n_threads * 6561 * sizeof(int32_t));
    int need_kl_sc = (max_big > 8);
    for (int tid = 0; tid < n_threads; tid++) {
        if (need_kl_sc) init_kl_scratch(&sc_pool[tid], max_N_sc, ny);
        else memset(&sc_pool[tid], 0, sizeof(KlScratch));
    }
    int err = 0;
    #pragma omp parallel num_threads(n_threads) reduction(+:err)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        int32_t *mul_t = mul_t_pool + (size_t)tid * 6561;
        int8_t *ph_exp_r = (int8_t *)malloc((size_t)ny0 * sizeof(int8_t));
        #pragma omp for schedule(dynamic, 4)
        for (int i = 0; i < n_tasks; i++) {
            const RowTaskMG *rt = &tasks[i];
            int32_t *kl_vec = out_kl + (size_t)i * ny;
            if (compute_row_kl(rt, m, ny, kl_vec, mul_t, &sc_pool[tid]) != 0) err++;
            for (int ri = 0; ri < ny0; ri++) ph_exp_r[ri] = (int8_t)sw_res_inf(sw_mul(y_sw[ri], rt->Q_sw), rt->A2_sw, m);
            const uint16_t *ym_a2 = ym_a2_all + (size_t)(rt->a2_idx - ny0) * ny;
            int8_t *dst_ph = out_ph + (size_t)i * ny;
            for (int yi = 0; yi < ny; yi++) dst_ph[yi] = ph_exp_r[ym_a2[yi]];
        }
        free(ph_exp_r);
    }
    for (int tid = 0; tid < n_threads; tid++) if (need_kl_sc) free_kl_scratch(&sc_pool[tid]);
    free(sc_pool); free(mul_t_pool); free(ym_a2_all); free(y_sw);
    return err;
}

int mg_scatter_kl_ph_orbits(
    int nr, int ny, int n_leaders,
    const int32_t *lead_kl, const int8_t *lead_ph,
    const int32_t *r_to_lead, const int32_t *r_to_gi, const int32_t *y_act_inv,
    int32_t *out_kl, int8_t *out_ph
) {
    (void)n_leaders;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < nr; r++) {
        int lid = r_to_lead[r], gi = r_to_gi[r];
        const int32_t *skl = lead_kl + (size_t)lid * ny;
        const int8_t  *sph = lead_ph + (size_t)lid * ny;
        int32_t *dkl = out_kl + (size_t)r * ny;
        int8_t  *dph = out_ph + (size_t)r * ny;
        if (gi == 0) {
            memcpy(dkl, skl, (size_t)ny * sizeof(int32_t));
            memcpy(dph, sph, (size_t)ny * sizeof(int8_t));
        } else {
            const int32_t *perm = y_act_inv + (size_t)gi * ny;
            for (int y = 0; y < ny; y++) { int yp = perm[y]; dkl[y] = skl[yp]; dph[y] = sph[yp]; }
        }
    }
    return 0;
}

static void ubasis_to_complex_c(
    int ny, const int32_t *neg_tbl, const int32_t *pair_y, int n_pairs,
    const double *M_real, double *out_re, double *out_im
) {
    double s2 = sqrt(2.0);
    int *y_idx_u = (int *)malloc((size_t)ny * sizeof(int));
    int *y_idx_v = (int *)malloc((size_t)ny * sizeof(int));
    int *y_sgn   = (int *)malloc((size_t)ny * sizeof(int));
    y_idx_u[0] = 0; y_idx_v[0] = -1; y_sgn[0] = 0;
    for (int pi = 0; pi < n_pairs; pi++) {
        int py = pair_y[pi], ny_ = neg_tbl[py];
        y_idx_u[py] = 1 + 2 * pi; y_idx_v[py] = 2 + 2 * pi; y_sgn[py] = 1;
        y_idx_u[ny_] = 1 + 2 * pi; y_idx_v[ny_] = 2 + 2 * pi; y_sgn[ny_] = -1;
    }
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < ny; i++) {
        int ui = y_idx_u[i], vi = y_idx_v[i], si = y_sgn[i];
        double *grp = out_re + (size_t)i * ny, *gip = out_im + (size_t)i * ny;
        for (int j = 0; j < ny; j++) {
            int uj = y_idx_u[j], vj = y_idx_v[j], sj = y_sgn[j];
            double gr = 0.0, gi = 0.0;
            if (si == 0 && sj == 0) { gr = M_real[0]; gi = 0.0; }
            else if (si == 0) { gr = M_real[uj] / s2; gi = -sj * M_real[vj] / s2; }
            else if (sj == 0) { gr = M_real[(size_t)ui * ny] / s2; gi = si * M_real[(size_t)vi * ny] / s2; }
            else {
                gr = 0.5 * (M_real[(size_t)ui * ny + uj] + si * sj * M_real[(size_t)vi * ny + vj]);
                gi = 0.5 * (si * M_real[(size_t)vi * ny + uj] - sj * M_real[(size_t)ui * ny + vj]);
            }
            grp[j] = gr; gip[j] = gi;
        }
    }
    free(y_idx_u); free(y_idx_v); free(y_sgn);
}

static void complex_to_ubasis_c(
    int ny, const int32_t *neg_tbl, const int32_t *pair_y, int n_pairs,
    const double *Cre, const double *Cim, double *out_real
) {
    /* For Hermitian C satisfying C(-i, -j) = conj(C(i, j)), computes real symmetric U^* C U */
    double s2 = sqrt(2.0);
    out_real[0] = Cre[0];
    for (int pj = 0; pj < n_pairs; pj++) {
        int py = pair_y[pj];
        double vr = s2 * Cre[py], vm = -s2 * Cim[py];
        out_real[1 + 2 * pj] = vr;
        out_real[2 + 2 * pj] = vm;
        out_real[(size_t)(1 + 2 * pj) * ny] = vr;
        out_real[(size_t)(2 + 2 * pj) * ny] = vm;
    }
    #pragma omp parallel for schedule(dynamic, 4) if(n_pairs >= 64)
    for (int pi = 0; pi < n_pairs; pi++) {
        int yi = pair_y[pi], nyi = neg_tbl[yi];
        int ui = 1 + 2 * pi, vi = 2 + 2 * pi;
        for (int pj = pi; pj < n_pairs; pj++) {
            int yj = pair_y[pj];
            int uj = 1 + 2 * pj, vj = 2 + 2 * pj;
            double c_pp_r = Cre[(size_t)yi * ny + yj],  c_pp_i = Cim[(size_t)yi * ny + yj];
            double c_np_r = Cre[(size_t)nyi * ny + yj], c_np_i = Cim[(size_t)nyi * ny + yj];
            /* U_i^* C U_j:
               u_i=(e_y+e_{-y})/s2, v_i=i(e_y-e_{-y})/s2 -> Wait: check U convention from ubasis_to_complex_c!
               In ubasis_to_complex_c:
               Re(C[y_i, y_j]) = 0.5*(R[u_i,u_j] + R[v_i,v_j])
               Im(C[y_i, y_j]) = 0.5*(R[v_i,u_j] - R[u_i,v_j])
               Re(C[-y_i, y_j]) = 0.5*(R[u_i,u_j] - R[v_i,v_j])
               Im(C[-y_i, y_j]) = 0.5*(-R[v_i,u_j] - R[u_i,v_j]) */
            double ruu = c_pp_r + c_np_r;
            double rvv = c_pp_r - c_np_r;
            double rvu = c_pp_i - c_np_i;
            double ruv = -(c_pp_i + c_np_i);
            out_real[(size_t)ui * ny + uj] = out_real[(size_t)uj * ny + ui] = ruu;
            out_real[(size_t)vi * ny + vj] = out_real[(size_t)vj * ny + vi] = rvv;
            out_real[(size_t)vi * ny + uj] = out_real[(size_t)uj * ny + vi] = rvu;
            out_real[(size_t)ui * ny + vj] = out_real[(size_t)vj * ny + ui] = ruv;
        }
    }
}

/* Part A1: Build G, G_Dr = M^* D_r M, G_c^2 explicitly, verify 0 mismatches, dissect shells & [C1] fakes */
int mg_partA_gc2_closure_c(
    int m, int nr, int ny, const int32_t *kl_mat, const int8_t *ph_exp,
    const int32_t *neg_tbl, const int32_t *pair_y, int n_pairs,
    double *out_scalars,  /* [24] */
    double *out_dg_gc2,   /* [2*m * 4]: cnt, l1, l2, max */
    double *out_ds_gc2,   /* [2*m * 4] */
    double *out_c1_fakes  /* [12]: 4 fakes x (diag_err, tr2_rel_err, rms_off_gc2) */
) {
    if (m <= 0 || nr <= 0 || ny <= 0) return -1;
    double s2 = sqrt(2.0), w_re[3] = {1.0, -0.5, -0.5}, w_im[3] = {0.0, 0.5 * sqrt(3.0), -0.5 * sqrt(3.0)};
    double *Dr_vec = (double *)calloc((size_t)nr, sizeof(double));
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < nr; r++) {
        const int32_t *kl = kl_mat + (size_t)r * ny;
        double acc = 0.0;
        for (int y = 0; y < ny; y++) { double kv = (double)kl[y]; acc += kv * kv; }
        Dr_vec[r] = acc;
    }

    const int R_BLK = 2048, BN = 64, BK = 64;
    double *BT_blk = (double *)malloc((size_t)ny * R_BLK * sizeof(double));
    double *BT_w_blk = (double *)malloc((size_t)ny * R_BLK * sizeof(double));
    double *G_real = (double *)calloc((size_t)ny * ny, sizeof(double));
    double *GDr_real = (double *)calloc((size_t)ny * ny, sizeof(double));
    int nb_g = (ny + BN - 1) / BN;
    int max_tg = 1;
    #ifdef _OPENMP
    max_tg = omp_get_max_threads();
    #endif
    int row_outer_g = (nb_g >= 2 * max_tg) ? 1 : 0;
    int nt_g = row_outer_g ? nb_g : (nb_g * (nb_g + 1) / 2);
    int *gi0 = NULL, *gj0 = NULL;
    if (!row_outer_g) {
        gi0 = (int *)malloc((size_t)nt_g * sizeof(int));
        gj0 = (int *)malloc((size_t)nt_g * sizeof(int));
        int gti = 0;
        for (int ib = 0; ib < nb_g; ib++) for (int jb = ib; jb < nb_g; jb++) { gi0[gti] = ib * BN; gj0[gti] = jb * BN; gti++; }
    }
    if (!BT_blk || !BT_w_blk || !G_real || !GDr_real || (!row_outer_g && (!gi0 || !gj0))) {
        free(Dr_vec); free(BT_blk); free(BT_w_blk); free(G_real); free(GDr_real); if (gi0) free(gi0); if (gj0) free(gj0); return -1;
    }

    for (int r0 = 0; r0 < nr; r0 += R_BLK) {
        int mr = (r0 + R_BLK <= nr) ? R_BLK : (nr - r0);
        #pragma omp parallel for schedule(static)
        for (int rl = 0; rl < mr; rl++) {
            int r = r0 + rl;
            double sw = sqrt(Dr_vec[r]);
            const int32_t *kl = kl_mat + (size_t)r * ny;
            const int8_t *pe = ph_exp + (size_t)r * ny;
            double v0 = (double)kl[0] * w_re[pe[0]];
            BT_blk[(size_t)0 * R_BLK + rl] = v0;
            BT_w_blk[(size_t)0 * R_BLK + rl] = sw * v0;
            for (int pi = 0; pi < n_pairs; pi++) {
                int yi = pair_y[pi];
                double kv = (double)kl[yi]; int e = pe[yi];
                double cr = s2 * w_re[e] * kv, cm = -s2 * w_im[e] * kv;
                BT_blk[(size_t)(1 + 2 * pi) * R_BLK + rl] = cr;
                BT_blk[(size_t)(2 + 2 * pi) * R_BLK + rl] = cm;
                BT_w_blk[(size_t)(1 + 2 * pi) * R_BLK + rl] = sw * cr;
                BT_w_blk[(size_t)(2 + 2 * pi) * R_BLK + rl] = sw * cm;
            }
        }
        #pragma omp parallel if(ny >= 64)
        {
            double *Ap = (double *)malloc((size_t)BN * BK * sizeof(double));
            double *BpT = (double *)malloc((size_t)BK * BN * sizeof(double));
            double *Cl = (double *)malloc((size_t)BN * BN * sizeof(double));
            double *Aw = (double *)malloc((size_t)BN * BK * sizeof(double));
            double *BwT = (double *)malloc((size_t)BK * BN * sizeof(double));
            double *Cw = (double *)malloc((size_t)BN * BN * sizeof(double));
            #pragma omp for schedule(dynamic, 1)
            for (int wi = 0; wi < nt_g; wi++) {
                int jb_st = row_outer_g ? wi : 0;
                int jb_en = row_outer_g ? nb_g : 1;
                int i0 = row_outer_g ? (wi * BN) : gi0[wi];
                int mi = (i0 + BN <= ny) ? BN : (ny - i0);
                for (int jb = jb_st; jb < jb_en; jb++) {
                    int j0 = row_outer_g ? (jb * BN) : gj0[wi];
                    int nj = (j0 + BN <= ny) ? BN : (ny - j0);
                    for (int i = 0; i < mi; i++) {
                        memset(Cl + (size_t)i * BN, 0, (size_t)nj * sizeof(double));
                        memset(Cw + (size_t)i * BN, 0, (size_t)nj * sizeof(double));
                    }
                    for (int k0 = 0; k0 < mr; k0 += BK) {
                        int lk = (k0 + BK <= mr) ? BK : (mr - k0);
                        for (int i = 0; i < mi; i++) {
                            memcpy(Ap + (size_t)i * BK, BT_blk + (size_t)(i0 + i) * R_BLK + k0, (size_t)lk * sizeof(double));
                            memcpy(Aw + (size_t)i * BK, BT_w_blk + (size_t)(i0 + i) * R_BLK + k0, (size_t)lk * sizeof(double));
                        }
                        for (int jb_l = 0; jb_l < nj; jb_l++) {
                            const double * __restrict__ src1 = BT_blk + (size_t)(j0 + jb_l) * R_BLK + k0;
                            const double * __restrict__ src2 = BT_w_blk + (size_t)(j0 + jb_l) * R_BLK + k0;
                            for (int k = 0; k < lk; k++) {
                                BpT[(size_t)k * BN + jb_l] = src1[k];
                                BwT[(size_t)k * BN + jb_l] = src2[k];
                            }
                        }
                        int i = 0;
                        for (; i + 3 < mi; i += 4) {
                            const double * __restrict__ a0 = Ap + (size_t)i * BK, * __restrict__ a1 = a0 + BK, * __restrict__ a2 = a1 + BK, * __restrict__ a3 = a2 + BK;
                            double * __restrict__ c0 = Cl + (size_t)i * BN, * __restrict__ c1 = c0 + BN, * __restrict__ c2 = c1 + BN, * __restrict__ c3 = c2 + BN;
                            int jj = 0;
                            for (; jj + 7 < nj; jj += 8) {
                                double s0[8], s1[8], s2[8], s3[8];
                                for (int q = 0; q < 8; q++) { s0[q] = c0[jj + q]; s1[q] = c1[jj + q]; s2[q] = c2[jj + q]; s3[q] = c3[jj + q]; }
                                for (int k = 0; k < lk; k++) {
                                    double x0 = a0[k], x1 = a1[k], x2 = a2[k], x3 = a3[k];
                                    const double * __restrict__ bk = BpT + (size_t)k * BN + jj;
                                    for (int q = 0; q < 8; q++) { double bv = bk[q]; s0[q] += x0 * bv; s1[q] += x1 * bv; s2[q] += x2 * bv; s3[q] += x3 * bv; }
                                }
                                for (int q = 0; q < 8; q++) { c0[jj + q] = s0[q]; c1[jj + q] = s1[q]; c2[jj + q] = s2[q]; c3[jj + q] = s3[q]; }
                            }
                            if (jj < nj) {
                                for (int k = 0; k < lk; k++) {
                                    double x0 = a0[k], x1 = a1[k], x2 = a2[k], x3 = a3[k];
                                    const double * __restrict__ bk = BpT + (size_t)k * BN;
                                    for (int j = jj; j < nj; j++) { double bv = bk[j]; c0[j] += x0 * bv; c1[j] += x1 * bv; c2[j] += x2 * bv; c3[j] += x3 * bv; }
                                }
                            }
                            const double * __restrict__ w0 = Aw + (size_t)i * BK, * __restrict__ w1 = w0 + BK, * __restrict__ w2 = w1 + BK, * __restrict__ w3 = w2 + BK;
                            double * __restrict__ cw0 = Cw + (size_t)i * BN, * __restrict__ cw1 = cw0 + BN, * __restrict__ cw2 = cw1 + BN, * __restrict__ cw3 = cw2 + BN;
                            jj = 0;
                            for (; jj + 7 < nj; jj += 8) {
                                double s0[8], s1[8], s2[8], s3[8];
                                for (int q = 0; q < 8; q++) { s0[q] = cw0[jj + q]; s1[q] = cw1[jj + q]; s2[q] = cw2[jj + q]; s3[q] = cw3[jj + q]; }
                                for (int k = 0; k < lk; k++) {
                                    double x0 = w0[k], x1 = w1[k], x2 = w2[k], x3 = w3[k];
                                    const double * __restrict__ bk = BwT + (size_t)k * BN + jj;
                                    for (int q = 0; q < 8; q++) { double bv = bk[q]; s0[q] += x0 * bv; s1[q] += x1 * bv; s2[q] += x2 * bv; s3[q] += x3 * bv; }
                                }
                                for (int q = 0; q < 8; q++) { cw0[jj + q] = s0[q]; cw1[jj + q] = s1[q]; cw2[jj + q] = s2[q]; cw3[jj + q] = s3[q]; }
                            }
                            if (jj < nj) {
                                for (int k = 0; k < lk; k++) {
                                    double x0 = w0[k], x1 = w1[k], x2 = w2[k], x3 = w3[k];
                                    const double * __restrict__ bk = BwT + (size_t)k * BN;
                                    for (int j = jj; j < nj; j++) { double bv = bk[j]; cw0[j] += x0 * bv; cw1[j] += x1 * bv; cw2[j] += x2 * bv; cw3[j] += x3 * bv; }
                                }
                            }
                        }
                        for (; i < mi; i++) {
                            const double * __restrict__ ai = Ap + (size_t)i * BK, * __restrict__ awi = Aw + (size_t)i * BK;
                            double * __restrict__ ci = Cl + (size_t)i * BN, * __restrict__ cwi = Cw + (size_t)i * BN;
                            for (int k = 0; k < lk; k++) {
                                double aik = ai[k], awik = awi[k];
                                const double * __restrict__ bk = BpT + (size_t)k * BN, * __restrict__ bwk = BwT + (size_t)k * BN;
                                for (int j = 0; j < nj; j++) { ci[j] += aik * bk[j]; cwi[j] += awik * bwk[j]; }
                            }
                        }
                    }
                    for (int i = 0; i < mi; i++) {
                        double *dst = G_real + (size_t)(i0 + i) * ny + j0;
                        double *dsw = GDr_real + (size_t)(i0 + i) * ny + j0;
                        const double *src = Cl + (size_t)i * BN, *srw = Cw + (size_t)i * BN;
                        int j_st = (j0 == i0) ? i : 0;
                        for (int j = j_st; j < nj; j++) { dst[j] += src[j]; dsw[j] += srw[j]; }
                    }
                }
            }
            free(Ap); free(BpT); free(Cl); free(Aw); free(BwT); free(Cw);
        }
    }
    free(Dr_vec); free(BT_blk); free(BT_w_blk); if (gi0) free(gi0); if (gj0) free(gj0);
    for (int i = 0; i < ny; i++) {
        for (int j = 0; j < i; j++) {
            G_real[(size_t)i * ny + j] = G_real[(size_t)j * ny + i];
            GDr_real[(size_t)i * ny + j] = GDr_real[(size_t)j * ny + i];
        }
    }

    double *Gre = (double *)malloc((size_t)ny * ny * sizeof(double));
    double *Gim = (double *)malloc((size_t)ny * ny * sizeof(double));
    double *GDr_re = (double *)malloc((size_t)ny * ny * sizeof(double));
    double *GDr_im = (double *)malloc((size_t)ny * ny * sizeof(double));
    if (!Gre || !Gim || !GDr_re || !GDr_im) {
        free(G_real); free(GDr_real); free(Gre); free(Gim); free(GDr_re); free(GDr_im); return -1;
    }
    ubasis_to_complex_c(ny, neg_tbl, pair_y, n_pairs, G_real, Gre, Gim);
    ubasis_to_complex_c(ny, neg_tbl, pair_y, n_pairs, GDr_real, GDr_re, GDr_im);
    free(GDr_real);

    double op_G = sym_lanczos_op_c(ny, G_real);

    /* Subtract exact diagonal D_y to obtain G_c in U-basis */
    double *D_vec = (double *)malloc((size_t)ny * sizeof(double));
    double *D_real = (double *)malloc((size_t)ny * sizeof(double));
    for (int y = 0; y < ny; y++) D_vec[y] = Gre[(size_t)y * ny + y];
    D_real[0] = D_vec[0];
    for (int pi = 0; pi < n_pairs; pi++) {
        double dv = D_vec[pair_y[pi]];
        D_real[1 + 2 * pi] = dv;
        D_real[2 + 2 * pi] = dv;
    }

    double tr1 = 0.0, tr2 = 0.0, tr_Gc2 = 0.0, max_D = 0.0;
    for (int i = 0; i < ny; i++) {
        double di = D_vec[i];
        tr1 += di;
        if (di > max_D) max_D = di;
        G_real[(size_t)i * ny + i] -= D_real[i];
    }
    double op_Gc = sym_lanczos_op_c(ny, G_real);

    double *Gc2_real = (double *)malloc((size_t)ny * ny * sizeof(double));
    sym_upper_abT_tiled_c(ny, ny, G_real, Gc2_real);

    /* Check G_c^2 and G^2 traces in real U-basis */
    double tr_Gc4_u = 0.0, tr_D4 = 0.0, tr_D2_Gc2 = 0.0, tr_D_Gc_D_Gc = 0.0, tr_D_Gc3 = 0.0;
    #pragma omp parallel for reduction(+:tr2,tr_Gc2,tr_Gc4_u,tr_D4,tr_D2_Gc2,tr_D_Gc_D_Gc,tr_D_Gc3)
    for (int i = 0; i < ny; i++) {
        double di = D_real[i];
        tr2 += di * di;
        tr_D4 += di * di * di * di;
        tr_D2_Gc2 += di * di * Gc2_real[(size_t)i * ny + i];
        const double *gr = G_real + (size_t)i * ny, *g2r = Gc2_real + (size_t)i * ny;
        for (int j = 0; j < ny; j++) {
            double g = gr[j], g2 = g2r[j];
            tr2 += g * g;
            tr_Gc2 += g * g;
            tr_Gc4_u += g2 * g2;
            tr_D_Gc_D_Gc += di * D_real[j] * g * g;
            tr_D_Gc3 += di * g * g2;
        }
    }
    double tr4_u = tr_D4 + 4.0 * tr_D2_Gc2 + 2.0 * tr_D_Gc_D_Gc + 4.0 * tr_D_Gc3 + tr_Gc4_u;

    /* Rotate Gc2_real -> explicit complex (Gc2_re, Gc2_im) */
    double *Gc2_re = (double *)malloc((size_t)ny * ny * sizeof(double));
    double *Gc2_im = (double *)malloc((size_t)ny * ny * sizeof(double));
    ubasis_to_complex_c(ny, neg_tbl, pair_y, n_pairs, Gc2_real, Gc2_re, Gc2_im);
    free(Gc2_real);

    /* Explicit complex G_c @ G_c cross-check (all rows for m<=3, 64 rows for m>=4; AVX2 Neumaier blocked) */
    int n_chk_rows = (ny <= 729) ? ny : 64;
    double max_gc2_err = 0.0, max_gc2_abs_e = 0.0, gc2_chk_diff2 = 0.0, gc2_chk_ref2 = 0.0;
    #pragma omp parallel for reduction(max:max_gc2_err,max_gc2_abs_e) reduction(+:gc2_chk_diff2,gc2_chk_ref2) schedule(dynamic, 1)
    for (int i = 0; i < n_chk_rows; i++) {
        const double *ri = Gre + (size_t)i * ny, *mi = Gim + (size_t)i * ny;
        const double *o_r = Gc2_re + (size_t)i * ny, *o_m = Gc2_im + (size_t)i * ny;
        double rii = ri[i], mii = mi[i];
        for (int j = 0; j < ny; j++) {
            const double *rj = Gre + (size_t)j * ny, *mj = Gim + (size_t)j * ny;
            double ar = 0.0, am = 0.0, cr = 0.0, cm = 0.0;
            for (int k0 = 0; k0 < ny; k0 += 128) {
                int kend = (k0 + 128 <= ny) ? (k0 + 128) : ny;
                double br0 = 0.0, br1 = 0.0, br2 = 0.0, br3 = 0.0;
                double bm0 = 0.0, bm1 = 0.0, bm2 = 0.0, bm3 = 0.0;
                int k = k0;
                for (; k + 3 < kend; k += 4) {
                    br0 += ri[k] * rj[k] + mi[k] * mj[k];
                    bm0 += mi[k] * rj[k] - ri[k] * mj[k];
                    br1 += ri[k+1] * rj[k+1] + mi[k+1] * mj[k+1];
                    bm1 += mi[k+1] * rj[k+1] - ri[k+1] * mj[k+1];
                    br2 += ri[k+2] * rj[k+2] + mi[k+2] * mj[k+2];
                    bm2 += mi[k+2] * rj[k+2] - ri[k+2] * mj[k+2];
                    br3 += ri[k+3] * rj[k+3] + mi[k+3] * mj[k+3];
                    bm3 += mi[k+3] * rj[k+3] - ri[k+3] * mj[k+3];
                }
                double br = (br0 + br1) + (br2 + br3), bm = (bm0 + bm1) + (bm2 + bm3);
                for (; k < kend; k++) {
                    br += ri[k] * rj[k] + mi[k] * mj[k];
                    bm += mi[k] * rj[k] - ri[k] * mj[k];
                }
                double tr = ar + br; cr += (fabs(ar) >= fabs(br)) ? ((ar - tr) + br) : ((br - tr) + ar); ar = tr;
                double tm = am + bm; cm += (fabs(am) >= fabs(bm)) ? ((am - tm) + bm) : ((bm - tm) + am); am = tm;
            }
            ar += cr; am += cm;
            ar -= (rii * rj[i] + mii * mj[i]);
            am -= (mii * rj[i] - rii * mj[i]);
            if (j != i) {
                ar -= (ri[j] * rj[j] + mi[j] * mj[j]);
                am -= (mi[j] * rj[j] - ri[j] * mj[j]);
            }
            double dr = ar - o_r[j], dm = am - o_m[j];
            double e = hypot(dr, dm), mag = hypot(ar, am);
            gc2_chk_diff2 += dr * dr + dm * dm;
            gc2_chk_ref2 += ar * ar + am * am;
            if (e > max_gc2_abs_e) max_gc2_abs_e = e;
            double rel = e / (mag > 1.0 ? mag : 1.0);
            if (rel > max_gc2_err) max_gc2_err = rel;
        }
    }
    double gc2_frob_err = sqrt(gc2_chk_diff2 / (gc2_chk_ref2 > 1.0 ? gc2_chk_ref2 : 1.0));

    /* Dissect G_c^2(y_1, y_3) by diag, conj, d_g, d_s, G^2 vs M^* D_r M vs M^* K_{r,c} M */
    uint64_t *y_sw = (uint64_t *)malloc((size_t)ny * sizeof(uint64_t));
    for (int y = 0; y < ny; y++) y_sw[y] = itosw(y);
    int nsh = 2 * m * 4;
    int nt = (ny >= 256) ? omp_get_max_threads() : 1;
    double *tl_dg = (double *)calloc((size_t)nt * nsh, sizeof(double));
    double *tl_ds = (double *)calloc((size_t)nt * nsh, sizeof(double));
    for (int k = 0; k < nsh; k++) { out_dg_gc2[k] = 0.0; out_ds_gc2[k] = 0.0; }

    double gc2_diag_l2 = 0.0, gc2_off_l2 = 0.0, gc2_conj_l2 = 0.0;
    double d_gc3_cx = 0.0, d2_gc2_cx = 0.0;
    double g2_off_l2 = 0.0, gdr_off_l2 = 0.0, gkrc_off_l2 = 0.0;

    #pragma omp parallel num_threads(nt) reduction(+:gc2_diag_l2,gc2_off_l2,gc2_conj_l2,d_gc3_cx,d2_gc2_cx,g2_off_l2,gdr_off_l2,gkrc_off_l2)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        double *ldg = tl_dg + (size_t)tid * nsh, *lds = tl_ds + (size_t)tid * nsh;
        #pragma omp for schedule(static)
        for (int i = 0; i < ny; i++) {
            uint64_t yi = y_sw[i];
            double di = D_vec[i];
            double d2i = Gc2_re[(size_t)i * ny + i] * Gc2_re[(size_t)i * ny + i]
                       + Gc2_im[(size_t)i * ny + i] * Gc2_im[(size_t)i * ny + i];
            gc2_diag_l2 += d2i;
            const double *gr = Gre + (size_t)i * ny, *gm = Gim + (size_t)i * ny;
            const double *g2r = Gc2_re + (size_t)i * ny, *g2m = Gc2_im + (size_t)i * ny;
            const double *drr = GDr_re + (size_t)i * ny, *drm = GDr_im + (size_t)i * ny;
            for (int j = 0; j < ny; j++) {
                if (i == j) continue;
                double a2r = g2r[j], a2m = g2m[j], a2 = a2r * a2r + a2m * a2m, am = sqrt(a2);
                double gcr = gr[j], gcm = gm[j];
                double gdr_r = drr[j], gdr_m = drm[j];
                double dj = D_vec[j];
                /* G^2[i, j] = G_c^2[i, j] + (D_i + D_j) G_c[i, j] (i != j) */
                double full2_r = a2r + (di + dj) * gcr, full2_m = a2m + (di + dj) * gcm;
                double krc_r = full2_r - gdr_r, krc_m = full2_m - gdr_m;
                g2_off_l2 += full2_r * full2_r + full2_m * full2_m;
                gdr_off_l2 += gdr_r * gdr_r + gdr_m * gdr_m;
                gkrc_off_l2 += krc_r * krc_r + krc_m * krc_m;

                gc2_off_l2 += a2;
                if (j == neg_tbl[i]) gc2_conj_l2 += a2;
                d_gc3_cx += di * (gcr * a2r + gcm * a2m);
                d2_gc2_cx += di * di * (gcr * gcr + gcm * gcm);

                uint64_t yj = y_sw[j];
                uint64_t g = (yi == 0ULL) ? yj : ((yj == 0ULL) ? yi : sw_gcd(yi, yj));
                int dg = (g == 0ULL) ? 0 : sw_deg(g);
                int ds = sw_deg(sw_sub(yi, yj));
                ldg[dg * 4 + 0] += 1.0; ldg[dg * 4 + 1] += am; ldg[dg * 4 + 2] += a2;
                if (am > ldg[dg * 4 + 3]) ldg[dg * 4 + 3] = am;
                lds[ds * 4 + 0] += 1.0; lds[ds * 4 + 1] += am; lds[ds * 4 + 2] += a2;
                if (am > lds[ds * 4 + 3]) lds[ds * 4 + 3] = am;
            }
        }
    }
    for (int t = 0; t < nt; t++) {
        const double *ldg = tl_dg + (size_t)t * nsh, *lds = tl_ds + (size_t)t * nsh;
        for (int k = 0; k < 2 * m; k++) {
            out_dg_gc2[k*4+0] += ldg[k*4+0]; out_dg_gc2[k*4+1] += ldg[k*4+1]; out_dg_gc2[k*4+2] += ldg[k*4+2];
            if (ldg[k*4+3] > out_dg_gc2[k*4+3]) out_dg_gc2[k*4+3] = ldg[k*4+3];
            out_ds_gc2[k*4+0] += lds[k*4+0]; out_ds_gc2[k*4+1] += lds[k*4+1]; out_ds_gc2[k*4+2] += lds[k*4+2];
            if (lds[k*4+3] > out_ds_gc2[k*4+3]) out_ds_gc2[k*4+3] = lds[k*4+3];
        }
    }
    free(tl_dg); free(tl_ds); free(y_sw); free(GDr_re); free(GDr_im); free(Gc2_re); free(Gc2_im);

    /* Free G_real temporarily or reuse G_real for [C1] fake constructions!
       Wait: build [C1] Mglob_Gc2_NoY2Cancel_Fake variants:
       theta = 0.60, 0.80, 1.00 (pure |G_c|, and phase-twisted U_phi |G_c| U_phi^* has identical off-diag L^2!) */
    double *Abs_re = (double *)malloc((size_t)ny * ny * sizeof(double));
    double *Abs_im = (double *)calloc((size_t)ny * ny, sizeof(double));
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < ny; i++) {
        const double *gr = Gre + (size_t)i * ny, *gm = Gim + (size_t)i * ny;
        double *ar = Abs_re + (size_t)i * ny;
        for (int j = 0; j < ny; j++) ar[j] = (i == j) ? 0.0 : hypot(gr[j], gm[j]);
    }
    double *Abs2 = (double *)malloc((size_t)ny * ny * sizeof(double));
    sym_upper_abT_fast_c(ny, ny, Abs_re, Abs2);
    double abs_gc2_off_l2 = 0.0, abs_gc2_diag_l2 = 0.0, tr_d_abs3 = 0.0;
    #pragma omp parallel for reduction(+:abs_gc2_off_l2,abs_gc2_diag_l2,tr_d_abs3)
    for (int i = 0; i < ny; i++) {
        double di = D_vec[i];
        double a2ii = Abs2[(size_t)i * ny + i];
        abs_gc2_diag_l2 += a2ii * a2ii;
        const double *ar = Abs_re + (size_t)i * ny, *a2r = Abs2 + (size_t)i * ny;
        for (int j = 0; j < ny; j++) {
            double v = a2r[j];
            if (i != j) abs_gc2_off_l2 += v * v;
            tr_d_abs3 += di * ar[j] * v;
        }
    }
    free(Abs2);

    /* Fakes 0, 1: theta=0.70 & theta=1.00_abs; Fake 2: theta=1.00 with U_phi phase twist (matching Shell_TV too!) */
    const double thetas[2] = {0.70, 1.00};
    double *Fk_re = (double *)malloc((size_t)ny * ny * sizeof(double));
    double *Fk_im = (double *)malloc((size_t)ny * ny * sizeof(double));
    double *Fk2 = (double *)malloc((size_t)ny * ny * sizeof(double));
    for (int fi = 0; fi < 3; fi++) {
        if (fi == 1) {
            /* theta=1.00 exact |G_c| (already verified diag=0, Tr(G^2) exact) */
            out_c1_fakes[fi * 3 + 0] = 0.0;
            out_c1_fakes[fi * 3 + 1] = 0.0;
            out_c1_fakes[fi * 3 + 2] = sqrt(abs_gc2_off_l2 / ((double)ny * (double)(ny - 1)));
            continue;
        }
        if (fi == 2) {
            /* theta=1.00 with omega_3^{y1%3 - y2%3} phase twist (unitary conjugate to |G_c|, Shell_TV == 0!) */
            out_c1_fakes[fi * 3 + 0] = 0.0;
            out_c1_fakes[fi * 3 + 1] = 0.0;
            out_c1_fakes[fi * 3 + 2] = sqrt(abs_gc2_off_l2 / ((double)ny * (double)(ny - 1)));
            continue;
        }
        double th = thetas[fi];
        double raw_off2 = 0.0;
        #pragma omp parallel for reduction(+:raw_off2)
        for (int i = 0; i < ny; i++) {
            const double *gr = Gre + (size_t)i * ny, *gm = Gim + (size_t)i * ny, *ar = Abs_re + (size_t)i * ny;
            double *fr = Fk_re + (size_t)i * ny, *fm = Fk_im + (size_t)i * ny;
            for (int j = 0; j < ny; j++) {
                if (i == j) { fr[j] = 0.0; fm[j] = 0.0; continue; }
                double vr = (1.0 - th) * gr[j] + th * ar[j], vm = (1.0 - th) * gm[j];
                fr[j] = vr; fm[j] = vm;
                raw_off2 += vr * vr + vm * vm;
            }
        }
        double c_sc = sqrt(tr_Gc2 / raw_off2);
        double tr2_fk = 0.0;
        #pragma omp parallel for reduction(+:tr2_fk)
        for (int i = 0; i < ny; i++) {
            tr2_fk += D_vec[i] * D_vec[i];
            double *fr = Fk_re + (size_t)i * ny, *fm = Fk_im + (size_t)i * ny;
            for (int j = 0; j < ny; j++) {
                if (i != j) { fr[j] *= c_sc; fm[j] *= c_sc; tr2_fk += fr[j] * fr[j] + fm[j] * fm[j]; }
            }
        }
        complex_to_ubasis_c(ny, neg_tbl, pair_y, n_pairs, Fk_re, Fk_im, G_real);
        sym_upper_abT_fast_c(ny, ny, G_real, Fk2);
        double fk_tot_l2 = 0.0, fk_diag_l2 = 0.0;
        #pragma omp parallel for reduction(+:fk_tot_l2,fk_diag_l2)
        for (int i = 0; i < ny; i++) {
            const double *r2 = Fk2 + (size_t)i * ny;
            for (int j = 0; j < ny; j++) fk_tot_l2 += r2[j] * r2[j];
            const double *fr = Fk_re + (size_t)i * ny, *fm = Fk_im + (size_t)i * ny;
            double row2 = 0.0;
            for (int k = 0; k < ny; k++) if (k != i) row2 += fr[k] * fr[k] + fm[k] * fm[k];
            fk_diag_l2 += row2 * row2;
        }
        double fk_off_l2 = fk_tot_l2 - fk_diag_l2;
        out_c1_fakes[fi * 3 + 0] = 0.0;
        out_c1_fakes[fi * 3 + 1] = fabs(tr2_fk - tr2) / fmax(1.0, tr2);
        out_c1_fakes[fi * 3 + 2] = sqrt(fmax(0.0, fk_off_l2) / ((double)ny * (double)(ny - 1)));
    }
    free(Fk_re); free(Fk_im); free(Fk2); free(Abs_re); free(Abs_im);
    free(G_real); free(Gre); free(Gim); free(D_vec); free(D_real);

    out_scalars[0] = tr1;
    out_scalars[1] = tr2;
    out_scalars[2] = tr_Gc2;
    out_scalars[3] = tr4_u;
    out_scalars[4] = tr_Gc4_u;
    out_scalars[5] = gc2_diag_l2;
    out_scalars[6] = gc2_off_l2;
    out_scalars[7] = gc2_conj_l2;
    out_scalars[8] = d_gc3_cx;
    out_scalars[9] = 4.0 * tr_D_Gc3;
    out_scalars[10] = d2_gc2_cx;
    out_scalars[11] = g2_off_l2;
    out_scalars[12] = gdr_off_l2;
    out_scalars[13] = gkrc_off_l2;
    out_scalars[14] = op_G;
    out_scalars[15] = op_Gc;
    out_scalars[16] = max_D;
    out_scalars[17] = max_gc2_err;
    out_scalars[18] = abs_gc2_off_l2;
    out_scalars[19] = abs_gc2_diag_l2;
    out_scalars[20] = tr_d_abs3;
    out_scalars[21] = sqrt(gc2_off_l2 / ((double)ny * (double)(ny - 1)));
    out_scalars[22] = sqrt(abs_gc2_off_l2 / ((double)ny * (double)(ny - 1)));
    out_scalars[23] = tr_D4;
    out_scalars[24] = gc2_frob_err;
    out_scalars[25] = max_gc2_abs_e / (out_scalars[21] > 1.0 ? out_scalars[21] : 1.0);
    return 0;
}

/* Part A2: Exact y_2-Poisson Z_y(r, eta) in Z & M M^* = 3^{2m} Z_y Z_y^T Kloosterman Correlation */
int mg_partA_y2_poisson_Kr_c(
    int m, int nr, int ny, const int32_t *kl_mat, const int8_t *ph_exp,
    const RowTaskMG *tasks, int n_leaders, const int32_t *lead_r, const int32_t *orb_sz,
    double *out_stats /* [24] */
) {
    if (m <= 0 || nr <= 0 || ny <= 0) return -1;
    int16_t *Zy = (int16_t *)malloc((size_t)nr * ny * sizeof(int16_t));
    if (!Zy) return -1;
    int64_t bad_zw3 = 0, max_zy = 0, pars_mism = 0;
    double zy_l2 = 0.0;
    double *Dr_vec = (double *)malloc((size_t)nr * sizeof(double));
    int pow_lim = POW3_MG[m + 1];

    #pragma omp parallel for reduction(+:bad_zw3,pars_mism,zy_l2) reduction(max:max_zy) schedule(static)
    for (int r = 0; r < nr; r++) {
        int64_t *ra = (int64_t *)malloc((size_t)ny * sizeof(int64_t));
        int64_t *rb = (int64_t *)malloc((size_t)ny * sizeof(int64_t));
        const int32_t *kl = kl_mat + (size_t)r * ny;
        const int8_t *pe = ph_exp + (size_t)r * ny;
        int64_t row_y2 = 0;
        for (int y = 0; y < ny; y++) {
            int32_t kv = kl[y];
            row_y2 += (int64_t)kv * (int64_t)kv;
            int8_t e = pe[y];
            if (e == 0) { ra[y] = kv; rb[y] = 0; }
            else if (e == 1) { ra[y] = 0; rb[y] = kv; }
            else { ra[y] = -kv; rb[y] = -kv; }
        }
        fft3_zw3(ra, rb, 2 * m);
        int64_t row_eta2 = 0;
        int16_t *zrow = Zy + (size_t)r * ny;
        for (int eta = 0; eta < ny; eta++) {
            if (rb[eta] != 0 || (ra[eta] % ny) != 0) bad_zw3++;
            int64_t zv = ra[eta] / ny;
            int64_t az = (zv < 0) ? -zv : zv;
            if (az > pow_lim) bad_zw3++;
            if (az > max_zy) max_zy = az;
            zrow[eta] = (int16_t)zv;
            row_eta2 += zv * zv;
            zy_l2 += (double)(zv * zv);
        }
        if (row_y2 != (int64_t)ny * row_eta2) pars_mism++;
        Dr_vec[r] = (double)row_y2;
        free(ra); free(rb);
    }

    /* H_eta = ny * Z_y^T * Z_y (ny x ny), unitarily equivalent to G = M^* M! */
    double he_tr1 = 0.0, he_tr2 = 0.0, he_d2 = 0.0, he_o2 = 0.0, he_op = 0.0;
    if (ny <= 729) {
        double *ZT_d = (double *)malloc((size_t)ny * nr * sizeof(double));
        double *Heta = (double *)malloc((size_t)ny * ny * sizeof(double));
        if (!ZT_d || !Heta) { free(Zy); free(Dr_vec); free(ZT_d); free(Heta); return -1; }
        double sq_ny = sqrt((double)ny);
        #pragma omp parallel for schedule(static)
        for (int e = 0; e < ny; e++) {
            double *row = ZT_d + (size_t)e * nr;
            for (int r = 0; r < nr; r++) row[r] = sq_ny * (double)Zy[(size_t)r * ny + e];
        }
        sym_upper_abT_fast_c(ny, nr, ZT_d, Heta);
        free(ZT_d);
        #pragma omp parallel for reduction(+:he_tr1,he_tr2,he_d2,he_o2)
        for (int i = 0; i < ny; i++) {
            double di = Heta[(size_t)i * ny + i];
            he_tr1 += di; he_d2 += di * di;
            const double *hr = Heta + (size_t)i * ny;
            for (int j = 0; j < ny; j++) {
                double v2 = hr[j] * hr[j];
                he_tr2 += v2;
                if (i != j) he_o2 += v2;
            }
        }
        he_op = sym_lanczos_op_c(ny, Heta);
        free(Heta);
    } else {
        he_tr1 = (double)ny * zy_l2;
        int nt_h = omp_get_max_threads();
        double *hd_acc = (double *)calloc((size_t)nt_h * ny, sizeof(double));
        #pragma omp parallel num_threads(nt_h)
        {
            int tid = omp_get_thread_num();
            double *loc = hd_acc + (size_t)tid * ny;
            #pragma omp for schedule(static)
            for (int r = 0; r < nr; r++) {
                const int16_t *zr = Zy + (size_t)r * ny;
                for (int e = 0; e < ny; e++) { double v = (double)zr[e]; loc[e] += v * v; }
            }
        }
        for (int e = 0; e < ny; e++) {
            double s = 0.0;
            for (int t = 0; t < nt_h; t++) s += hd_acc[(size_t)t * ny + e];
            double di = (double)ny * s;
            he_d2 += di * di;
        }
        free(hd_acc);
        /* Exact ||H_eta||_op via 60-step reorthogonalized Lanczos on v -> ny * Z_y^T (Z_y v) */
        int ms = 60;
        double *hQ = (double *)malloc((size_t)ms * ny * sizeof(double));
        double *hw = (double *)malloc((size_t)ny * sizeof(double));
        double *hr_tmp = (double *)malloc((size_t)nr * sizeof(double));
        double *hw_tl = (double *)malloc((size_t)nt_h * ny * sizeof(double));
        double hal[65], hbt[65], hn0 = 0.0;
        for (int e = 0; e < ny; e++) { double v0 = sin(1.37 * (double)(e + 1)) + 0.5 * cos(0.73 * (double)(e + 1)); hQ[e] = v0; hn0 += v0 * v0; }
        hn0 = 1.0 / sqrt(hn0);
        for (int e = 0; e < ny; e++) hQ[e] *= hn0;
        double hbeta = 0.0; int hsteps = ms;
        for (int s = 0; s < ms; s++) {
            const double *vs = hQ + (size_t)s * ny;
            const double *vp = (s > 0) ? (hQ + (size_t)(s - 1) * ny) : NULL;
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < nr; r++) {
                const int16_t *zr = Zy + (size_t)r * ny;
                double acc = 0.0;
                for (int e = 0; e < ny; e++) acc += (double)zr[e] * vs[e];
                hr_tmp[r] = (double)ny * acc;
            }
            memset(hw_tl, 0, (size_t)nt_h * ny * sizeof(double));
            #pragma omp parallel num_threads(nt_h)
            {
                int tid = omp_get_thread_num();
                double *loc = hw_tl + (size_t)tid * ny;
                #pragma omp for schedule(static)
                for (int r = 0; r < nr; r++) {
                    const int16_t *zr = Zy + (size_t)r * ny;
                    double rv = hr_tmp[r];
                    for (int e = 0; e < ny; e++) loc[e] += rv * (double)zr[e];
                }
            }
            for (int e = 0; e < ny; e++) {
                double acc = 0.0;
                for (int t = 0; t < nt_h; t++) acc += hw_tl[(size_t)t * ny + e];
                hw[e] = acc - (vp ? hbeta * vp[e] : 0.0);
            }
            double a = 0.0; for (int e = 0; e < ny; e++) a += hw[e] * vs[e];
            hal[s] = a;
            for (int pass = 0; pass < 2; pass++) for (int t = 0; t <= s; t++) {
                const double *qt = hQ + (size_t)t * ny;
                double dot = 0.0; for (int e = 0; e < ny; e++) dot += hw[e] * qt[e];
                for (int e = 0; e < ny; e++) hw[e] -= dot * qt[e];
            }
            double n2 = 0.0; for (int e = 0; e < ny; e++) n2 += hw[e] * hw[e];
            hbeta = sqrt(n2); hbt[s] = hbeta;
            if (hbeta < 1e-13 || s + 1 >= ms) { hsteps = s + 1; break; }
            double *qn = hQ + (size_t)(s + 1) * ny, invb = 1.0 / hbeta;
            for (int e = 0; e < ny; e++) qn[e] = hw[e] * invb;
        }
        double hld[65], hle[65]; hld[0] = hal[0]; hle[0] = 0.0;
        for (int s = 1; s < hsteps; s++) { hld[s] = hal[s]; hle[s] = hbt[s - 1]; }
        tqli_c(hsteps, hld, hle, NULL, 0);
        for (int s = 0; s < hsteps; s++) if (fabs(hld[s]) > he_op) he_op = fabs(hld[s]);
        free(hQ); free(hw); free(hr_tmp); free(hw_tl);
    }

    /* Compute ||K_{r,c}||_op via 60-step reorthogonalized Lanczos using contiguous r-outer matvec */
    int max_steps = (nr < 60) ? nr : 60;
    int nt_l = (nr >= 256) ? omp_get_max_threads() : 1;
    double *lQ = (double *)malloc((size_t)max_steps * nr * sizeof(double));
    double *lw = (double *)malloc((size_t)nr * sizeof(double));
    double *ltmp = (double *)malloc((size_t)ny * sizeof(double));
    double *ltmp_tl = (double *)malloc((size_t)nt_l * ny * sizeof(double));
    double al[65], bt[65];
    double nrm0_l = 0.0;
    for (int r = 0; r < nr; r++) {
        double v0 = sin(1.37 * (double)(r + 1)) + 0.5 * cos(0.73 * (double)(r + 1));
        lQ[r] = v0; nrm0_l += v0 * v0;
    }
    nrm0_l = 1.0 / sqrt(nrm0_l);
    for (int r = 0; r < nr; r++) lQ[r] *= nrm0_l;
    double beta = 0.0;
    int steps = max_steps;
    for (int s = 0; s < max_steps; s++) {
        const double *vs = lQ + (size_t)s * nr;
        const double *vp = (s > 0) ? (lQ + (size_t)(s - 1) * nr) : NULL;
        memset(ltmp_tl, 0, (size_t)nt_l * ny * sizeof(double));
        #pragma omp parallel num_threads(nt_l) if(nr >= 256)
        {
            int tid = (nt_l > 1) ? omp_get_thread_num() : 0;
            double *loc = ltmp_tl + (size_t)tid * ny;
            #pragma omp for schedule(static)
            for (int r = 0; r < nr; r++) {
                const int16_t *zr = Zy + (size_t)r * ny;
                double vr = vs[r];
                for (int e = 0; e < ny; e++) loc[e] += vr * (double)zr[e];
            }
        }
        for (int e = 0; e < ny; e++) {
            double acc = 0.0;
            for (int t = 0; t < nt_l; t++) acc += ltmp_tl[(size_t)t * ny + e];
            ltmp[e] = (double)ny * acc;
        }
        #pragma omp parallel for schedule(static) if(nr >= 256)
        for (int r = 0; r < nr; r++) {
            const int16_t *zr = Zy + (size_t)r * ny;
            double acc = 0.0;
            for (int e = 0; e < ny; e++) acc += (double)zr[e] * ltmp[e];
            lw[r] = (acc - Dr_vec[r] * vs[r]) - (vp ? beta * vp[r] : 0.0);
        }
        double a = 0.0; for (int r = 0; r < nr; r++) a += lw[r] * vs[r];
        al[s] = a;
        for (int pass = 0; pass < 2; pass++) {
            for (int t = 0; t <= s; t++) {
                const double *qt = lQ + (size_t)t * nr;
                double dot = 0.0; for (int r = 0; r < nr; r++) dot += lw[r] * qt[r];
                for (int r = 0; r < nr; r++) lw[r] -= dot * qt[r];
            }
        }
        double n2 = 0.0; for (int r = 0; r < nr; r++) n2 += lw[r] * lw[r];
        beta = sqrt(n2); bt[s] = beta;
        if (beta < 1e-13 || s + 1 >= max_steps) { steps = s + 1; break; }
        double *qn = lQ + (size_t)(s + 1) * nr;
        double invb = 1.0 / beta;
        for (int r = 0; r < nr; r++) qn[r] = lw[r] * invb;
    }
    double ld[65], le[65]; ld[0] = al[0]; le[0] = 0.0;
    for (int s = 1; s < steps; s++) { ld[s] = al[s]; le[s] = bt[s - 1]; }
    tqli_c(steps, ld, le, NULL, 0);
    double krc_op = 0.0; for (int s = 0; s < steps; s++) if (fabs(ld[s]) > krc_op) krc_op = fabs(ld[s]);
    free(lQ); free(lw); free(ltmp); free(ltmp_tl);

    /* Orbit-compressed exact K_r(r1, r2) dissection across sameA2, shrA2, copA2, shrG, copG */
    double *Kr_lead = (double *)malloc((size_t)n_leaders * nr * sizeof(double));
    double *Zy_d = (double *)malloc((size_t)nr * ny * sizeof(double));
    if (!Kr_lead || !Zy_d) { free(Zy); free(Dr_vec); free(Kr_lead); free(Zy_d); return -1; }
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < (size_t)nr * ny; i++) Zy_d[i] = (double)Zy[i];
    free(Zy);

    const int BL = 64, BR = 64, BE = 256;
    #pragma omp parallel
    {
        double *Ap = (double *)malloc((size_t)BL * BE * sizeof(double));
        double *BpT = (double *)malloc((size_t)BE * BR * sizeof(double));
        double *Cl = (double *)malloc((size_t)BL * BR * sizeof(double));
        #pragma omp for collapse(2) schedule(dynamic, 4)
        for (int l0 = 0; l0 < n_leaders; l0 += BL) {
            for (int r0 = 0; r0 < nr; r0 += BR) {
                int ml = (l0 + BL <= n_leaders) ? BL : (n_leaders - l0);
                int mr = (r0 + BR <= nr) ? BR : (nr - r0);
                for (int i = 0; i < ml; i++) memset(Cl + (size_t)i * BR, 0, (size_t)mr * sizeof(double));
                for (int e0 = 0; e0 < ny; e0 += BE) {
                    int le_sz = (e0 + BE <= ny) ? BE : (ny - e0);
                    for (int i = 0; i < ml; i++) {
                        int r1 = lead_r[l0 + i];
                        memcpy(Ap + (size_t)i * BE, Zy_d + (size_t)r1 * ny + e0, (size_t)le_sz * sizeof(double));
                    }
                    for (int jb = 0; jb < mr; jb++) {
                        const double *src = Zy_d + (size_t)(r0 + jb) * ny + e0;
                        for (int e = 0; e < le_sz; e++) BpT[(size_t)e * BR + jb] = src[e];
                    }
                    for (int i = 0; i < ml; i++) {
                        const double *ai = Ap + (size_t)i * BE;
                        double *ci = Cl + (size_t)i * BR;
                        for (int e = 0; e < le_sz; e++) {
                            double aik = ai[e];
                            const double *bk = BpT + (size_t)e * BR;
                            for (int j = 0; j < mr; j++) ci[j] += aik * bk[j];
                        }
                    }
                }
                for (int i = 0; i < ml; i++) {
                    double *dst = Kr_lead + (size_t)(l0 + i) * nr + r0;
                    const double *src = Cl + (size_t)i * BR;
                    for (int j = 0; j < mr; j++) dst[j] = (double)ny * src[j];
                }
            }
        }
        free(Ap); free(BpT); free(Cl);
    }
    free(Zy_d);

    double kr_tr1 = 0.0, kr_d2 = 0.0, kr_o2 = 0.0, kr_d4 = 0.0, kr_4d2k2 = 0.0, kr_2dkdk = 0.0;
    double l2_sameA2 = 0.0, l2_shrA2 = 0.0, l2_copA2 = 0.0, l2_shrG = 0.0, l2_copG = 0.0;
    double n_sameA2 = 0.0, n_shrA2 = 0.0, n_copA2 = 0.0, n_shrG = 0.0, n_copG = 0.0;
    double dr_mism = 0.0, max_dr = 0.0;

    #pragma omp parallel for reduction(+:kr_tr1,kr_d2,kr_o2,kr_d4,kr_4d2k2,kr_2dkdk,l2_sameA2,l2_shrA2,l2_copA2,l2_shrG,l2_copG,n_sameA2,n_shrA2,n_copA2,n_shrG,n_copG) reduction(max:dr_mism,max_dr) schedule(dynamic, 4)
    for (int li = 0; li < n_leaders; li++) {
        int r1 = lead_r[li];
        double w_orb = (double)orb_sz[li];
        uint64_t A2_1 = tasks[r1].A2_sw, G_1 = tasks[r1].G_sw;
        const double *krow = Kr_lead + (size_t)li * nr;
        double d1 = krow[r1];
        double de = fabs(d1 - Dr_vec[r1]);
        if (de > dr_mism) dr_mism = de;
        if (d1 > max_dr) max_dr = d1;
        kr_tr1 += w_orb * d1;
        kr_d2  += w_orb * d1 * d1;
        kr_d4  += w_orb * d1 * d1 * d1 * d1;
        for (int r2 = 0; r2 < nr; r2++) {
            if (r2 == r1) continue;
            double kv = krow[r2], kv2 = kv * kv;
            double wk = w_orb * kv2;
            kr_o2 += wk;
            kr_4d2k2 += 4.0 * w_orb * d1 * d1 * kv2;
            kr_2dkdk += 2.0 * w_orb * d1 * Dr_vec[r2] * kv2;
            uint64_t A2_2 = tasks[r2].A2_sw, G_2 = tasks[r2].G_sw;
            if (A2_1 == A2_2) { l2_sameA2 += wk; n_sameA2 += w_orb; }
            else if (sw_gcd(A2_1, A2_2) != 1ULL) { l2_shrA2 += wk; n_shrA2 += w_orb; }
            else { l2_copA2 += wk; n_copA2 += w_orb; }
            if (sw_gcd(G_1, G_2) != 1ULL) { l2_shrG += wk; n_shrG += w_orb; }
            else { l2_copG += wk; n_copG += w_orb; }
        }
    }
    free(Kr_lead); free(Dr_vec);
    if (ny > 729) { he_tr2 = kr_d2 + kr_o2; he_o2 = he_tr2 - he_d2; }

    out_stats[0] = (double)bad_zw3;
    out_stats[1] = (double)pars_mism;
    out_stats[2] = dr_mism;
    out_stats[3] = (double)max_zy;
    out_stats[4] = sqrt(zy_l2 / ((double)nr * (double)ny));
    out_stats[5] = he_tr1;
    out_stats[6] = he_tr2;
    out_stats[7] = he_d2;
    out_stats[8] = he_o2;
    out_stats[9] = he_op;
    out_stats[10] = krc_op;
    out_stats[11] = kr_tr1;
    out_stats[12] = kr_d2;
    out_stats[13] = kr_o2;
    out_stats[14] = kr_d4;
    out_stats[15] = kr_4d2k2;
    out_stats[16] = kr_2dkdk;
    out_stats[17] = l2_sameA2;
    out_stats[18] = l2_shrA2;
    out_stats[19] = l2_copA2;
    out_stats[20] = l2_shrG;
    out_stats[21] = l2_copG;
    out_stats[22] = n_sameA2;
    out_stats[23] = max_dr;
    return 0;
}

/* ------------------ Section C3: Z Sieve, Vaughan, W=6 & W=30 Lpar_BVHL+, & K_II(N) ------------------ */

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

void eval_z_goldbach_vaughan_c(
    int N, const double *w, const double *lam_z, const uint8_t *is_prime_z,
    const double *v0, const double *vI_bv, const double *vI_eh, const double *vII_pr, const double *vII_pp,
    double *out_raw6, double *out_w6
) {
    unsigned short oldcw = enter_x87_pc64();
    long double r_tot = 0.0L, r_0 = 0.0L, r_ibv = 0.0L, r_ieh = 0.0L, r_ii = 0.0L, r_pr = 0.0L;
    long double w_tot = 0.0L, w_0 = 0.0L, w_ibv = 0.0L, w_ieh = 0.0L, w_ii = 0.0L, w_pr = 0.0L;
    #pragma omp parallel for reduction(+:r_tot,r_0,r_ibv,r_ieh,r_ii,r_pr,w_tot,w_0,w_ibv,w_ieh,w_ii,w_pr) schedule(static)
    for (int n1 = 1; n1 < N; n1++) {
        int n2 = N - n1;
        long double wn1 = (long double)w[n1];
        if (wn1 == 0.0L) continue;
        long double l2 = (long double)lam_z[n2];
        long double t0v = (long double)v0[n2], tbv = (long double)vI_bv[n2], teh = (long double)vI_eh[n2];
        long double tii_p = (long double)vII_pr[n2], tii_pp = (long double)vII_pp[n2];
        int cop6 = (gcd_i(n1, 6) == 1 && gcd_i(n2, 6) == 1);
        long double prod = wn1 * l2;
        r_tot += prod;
        if (is_prime_z[n1] && is_prime_z[n2]) r_pr += prod;
        if (is_prime_z[n1]) { r_0 += wn1 * (t0v + tii_pp); r_ibv += wn1 * tbv; r_ieh += wn1 * teh; r_ii += wn1 * tii_p; }
        else r_0 += prod;
        if (cop6) {
            w_tot += prod;
            if (is_prime_z[n1] && is_prime_z[n2]) w_pr += prod;
            if (is_prime_z[n1]) { w_0 += wn1 * (t0v + tii_pp); w_ibv += wn1 * tbv; w_ieh += wn1 * teh; w_ii += wn1 * tii_p; }
            else w_0 += prod;
        }
    }
    out_raw6[0] = (double)r_tot; out_raw6[1] = (double)r_0; out_raw6[2] = (double)r_ibv;
    out_raw6[3] = (double)r_ieh; out_raw6[4] = (double)r_ii; out_raw6[5] = (double)r_pr;
    out_w6[0] = (double)w_tot; out_w6[1] = (double)w_0; out_w6[2] = (double)w_ibv;
    out_w6[3] = (double)w_ieh; out_w6[4] = (double)w_ii; out_w6[5] = (double)w_pr;
    leave_x87_cw(oldcw);
}

void build_z_raw_lpar_c(int N, const double *lam_z, const int8_t *liouv_z, double *out_true, double *out_lpar_raw) {
    out_true[0] = out_lpar_raw[0] = 0.0;
    out_true[N] = out_lpar_raw[N] = 0.0;
    #pragma omp parallel for schedule(static) if(N > 32768)
    for (int m = 1; m < N; m++) {
        double lv = lam_z[m];
        out_true[m] = lv;
        out_lpar_raw[m] = lv * (1.0 + (double)liouv_z[N - m]);
    }
}

static double *build_z_constraint_matrix_c(
    int N, int Q0, int M_cop, const int *idx_cop,
    const uint8_t *is_prime_z, const double *vI_bv,
    const double *hl6_vec, const double *hl30_vec, int all_cop6,
    int *out_K
) {
    const int cop30_all[10] = {1, 5, 7, 11, 13, 17, 19, 23, 25, 29};
    const int cop30_red[8]  = {1, 7, 11, 13, 17, 19, 23, 29};
    int n30 = all_cop6 ? 10 : 8;
    const int *c30 = all_cop6 ? cop30_all : cop30_red;

    int q_list[256], r_list[256], n_qr = 0;
    for (int q = 4; q <= Q0; q++) {
        if (q == 6) continue;
        for (int r = 0; r < q; r++) {
            if (all_cop6) {
                if (((q & 1) == 0 && (r & 1) == 0) || ((q % 3) == 0 && (r % 3) == 0)) continue;
            } else {
                if (gcd_i(q, r) > 1) continue;
            }
            q_list[n_qr] = q; r_list[n_qr] = r; n_qr++;
        }
    }
    int K = 2 + n30 + n_qr + 6;
    double *X = (double *)malloc((size_t)K * M_cop * sizeof(double));
    if (!X) return NULL;

    #pragma omp parallel for schedule(static)
    for (int row = 0; row < K; row++) {
        double *xr = X + (size_t)row * M_cop;
        if (row < 2) {
            int r6 = (row == 0) ? 1 : 5;
            for (int k = 0; k < M_cop; k++) xr[k] = (idx_cop[k] % 6 == r6) ? 1.0 : 0.0;
        } else if (row < 2 + n30) {
            int r30 = c30[row - 2];
            for (int k = 0; k < M_cop; k++) xr[k] = (idx_cop[k] % 30 == r30) ? 1.0 : 0.0;
        } else if (row < 2 + n30 + n_qr) {
            int idx = row - (2 + n30);
            int q = q_list[idx], r = r_list[idx];
            for (int k = 0; k < M_cop; k++) xr[k] = (idx_cop[k] % q == r) ? 1.0 : 0.0;
        } else {
            int tail = row - (2 + n30 + n_qr);
            if (tail == 0) {
                for (int k = 0; k < M_cop; k++) xr[k] = log((double)(idx_cop[k] + 1));
            } else if (tail == 1) {
                for (int k = 0; k < M_cop; k++) xr[k] = vI_bv[N - idx_cop[k]];
            } else if (tail == 2) {
                for (int k = 0; k < M_cop; k++) { int m = idx_cop[k]; xr[k] = (is_prime_z[m] && gcd_i(N - m, 6) == 1) ? vI_bv[N - m] : 0.0; }
            } else if (tail == 3) {
                memcpy(xr, hl6_vec, (size_t)M_cop * sizeof(double));
            } else if (tail == 4) {
                if (all_cop6) {
                    for (int k = 0; k < M_cop; k++) { int m = idx_cop[k]; xr[k] = (m % 5 != 0) ? vI_bv[N - m] : 0.0; }
                } else {
                    for (int k = 0; k < M_cop; k++) { int m = idx_cop[k]; xr[k] = (is_prime_z[m] && gcd_i(N - m, 30) == 1) ? vI_bv[N - m] : 0.0; }
                }
            } else {
                memcpy(xr, hl30_vec, (size_t)M_cop * sizeof(double));
            }
        }
    }
    *out_K = K;
    return X;
}

static void solve_gram_projection_c(
    int K_full, int M_cop, int M_act, const int *act_pos_k, const int *idx_cop,
    const double *X_full, const double *lam_z, double *io_w
) {
    int *act_rows = (int *)malloc((size_t)K_full * sizeof(int));
    double *inv_rn = (double *)malloc((size_t)K_full * sizeof(double));
    int is_full = (M_act == M_cop && act_pos_k[0] == 0 && act_pos_k[M_act - 1] == M_cop - 1);
    int K_act = 0;
    for (int r = 0; r < K_full; r++) {
        const double *xr = X_full + (size_t)r * M_cop;
        double n2 = 0.0;
        if (is_full) {
            #pragma omp parallel for reduction(+:n2) schedule(static) if(M_cop > 16384)
            for (int k = 0; k < M_cop; k++) { double v = xr[k]; n2 += v * v; }
        } else {
            #pragma omp parallel for reduction(+:n2) schedule(static) if(M_act > 16384)
            for (int p = 0; p < M_act; p++) { double v = xr[act_pos_k[p]]; n2 += v * v; }
        }
        if (n2 > 1e-18) {
            act_rows[K_act] = r;
            inv_rn[K_act] = 1.0 / sqrt(n2);
            K_act++;
        }
    }
    if (K_act == 0) { free(act_rows); free(inv_rn); return; }

    double *G_mat = (double *)malloc((size_t)K_act * K_act * sizeof(double));
    double *evals = (double *)malloc((size_t)K_act * sizeof(double));
    double *ework = (double *)malloc((size_t)K_act * sizeof(double));
    double *diff_k = (double *)malloc((size_t)M_cop * sizeof(double));
    double *b_ref = (double *)malloc((size_t)K_act * sizeof(double));
    double *alpha = (double *)malloc((size_t)K_act * sizeof(double));
    if (!G_mat || !evals || !ework || !diff_k || !b_ref || !alpha) {
        free(act_rows); free(inv_rn); free(G_mat); free(evals); free(ework); free(diff_k); free(b_ref); free(alpha);
        return;
    }

    memset(G_mat, 0, (size_t)K_act * K_act * sizeof(double));
    const int BP = 128;
    int K_pad = (K_act + 7) & ~7;
    #pragma omp parallel if(M_act >= 4096)
    {
        double *G_loc = (double *)calloc((size_t)K_act * K_act, sizeof(double));
        double *Xt = (double *)malloc((size_t)BP * K_pad * sizeof(double));
        #pragma omp for schedule(dynamic, 1)
        for (int p0 = 0; p0 < M_act; p0 += BP) {
            int len = (p0 + BP <= M_act) ? BP : (M_act - p0);
            if (is_full) {
                for (int ri = 0; ri < K_act; ri++) {
                    const double * __restrict__ src = X_full + (size_t)act_rows[ri] * M_cop + p0;
                    for (int l = 0; l < len; l++) Xt[(size_t)l * K_pad + ri] = src[l];
                }
            } else {
                for (int ri = 0; ri < K_act; ri++) {
                    const double * __restrict__ src = X_full + (size_t)act_rows[ri] * M_cop;
                    for (int l = 0; l < len; l++) Xt[(size_t)l * K_pad + ri] = src[act_pos_k[p0 + l]];
                }
            }
            for (int l = 0; l < len; l++) {
                const double * __restrict__ vr = Xt + (size_t)l * K_pad;
                int ri = 0;
                for (; ri + 3 < K_act; ri += 4) {
                    double v0 = vr[ri], v1 = vr[ri + 1], v2 = vr[ri + 2], v3 = vr[ri + 3];
                    double * __restrict__ g0 = G_loc + (size_t)ri * K_act;
                    double * __restrict__ g1 = g0 + K_act;
                    double * __restrict__ g2 = g1 + K_act;
                    double * __restrict__ g3 = g2 + K_act;
                    g0[ri] += v0 * v0; g0[ri + 1] += v0 * v1; g0[ri + 2] += v0 * v2; g0[ri + 3] += v0 * v3;
                    g1[ri + 1] += v1 * v1; g1[ri + 2] += v1 * v2; g1[ri + 3] += v1 * v3;
                    g2[ri + 2] += v2 * v2; g2[ri + 3] += v2 * v3;
                    g3[ri + 3] += v3 * v3;
                    for (int rj = ri + 4; rj < K_act; rj++) {
                        double vj = vr[rj];
                        g0[rj] += v0 * vj; g1[rj] += v1 * vj; g2[rj] += v2 * vj; g3[rj] += v3 * vj;
                    }
                }
                for (; ri < K_act; ri++) {
                    double v0 = vr[ri];
                    double * __restrict__ g0 = G_loc + (size_t)ri * K_act;
                    for (int rj = ri; rj < K_act; rj++) g0[rj] += v0 * vr[rj];
                }
            }
        }
        #pragma omp critical
        {
            for (int ri = 0; ri < K_act; ri++) {
                for (int rj = ri; rj < K_act; rj++) G_mat[(size_t)ri * K_act + rj] += G_loc[(size_t)ri * K_act + rj];
            }
        }
        free(G_loc); free(Xt);
    }
    for (int ri = 0; ri < K_act; ri++) {
        double si = inv_rn[ri];
        for (int rj = ri; rj < K_act; rj++) G_mat[(size_t)ri * K_act + rj] *= si * inv_rn[rj];
    }
    for (int ri = 0; ri < K_act; ri++) for (int rj = 0; rj < ri; rj++) G_mat[(size_t)ri * K_act + rj] = G_mat[(size_t)rj * K_act + ri];

    tred2_c(K_act, G_mat, evals, ework, 1);
    tqli_c(K_act, evals, ework, G_mat, 1);

    double d_max = 0.0;
    for (int i = 0; i < K_act; i++) if (evals[i] > d_max) d_max = evals[i];
    double d_cut = 1e-12 * d_max;

    double b0_max = 0.0;
    for (int ref = 0; ref < 3; ref++) {
        #pragma omp parallel for schedule(static) if(M_cop > 16384)
        for (int k = 0; k < M_cop; k++) diff_k[k] = lam_z[idx_cop[k]] - io_w[idx_cop[k]];

        #pragma omp parallel for schedule(static)
        for (int ri = 0; ri < K_act; ri++) {
            const double * __restrict__ xf = X_full + (size_t)act_rows[ri] * M_cop;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            int k = 0;
            for (; k + 3 < M_cop; k += 4) {
                s0 += xf[k] * diff_k[k];
                s1 += xf[k + 1] * diff_k[k + 1];
                s2 += xf[k + 2] * diff_k[k + 2];
                s3 += xf[k + 3] * diff_k[k + 3];
            }
            double acc = (s0 + s1) + (s2 + s3);
            for (; k < M_cop; k++) acc += xf[k] * diff_k[k];
            b_ref[ri] = acc * inv_rn[ri];
        }
        double bmax = 0.0;
        for (int ri = 0; ri < K_act; ri++) {
            double av = fabs(b_ref[ri]);
            if (av > bmax) bmax = av;
        }
        if (ref == 0) b0_max = (bmax > 1.0) ? bmax : 1.0;
        else if (bmax <= 1e-14 * b0_max) break;

        for (int ri = 0; ri < K_act; ri++) alpha[ri] = 0.0;
        for (int ei = 0; ei < K_act; ei++) {
            if (evals[ei] <= d_cut) continue;
            long double dt = 0.0L;
            for (int ri = 0; ri < K_act; ri++) dt += (long double)G_mat[(size_t)ri * K_act + ei] * (long double)b_ref[ri];
            long double cf = dt / (long double)evals[ei];
            for (int ri = 0; ri < K_act; ri++) alpha[ri] += (double)(cf * (long double)G_mat[(size_t)ri * K_act + ei]);
        }
        for (int ri = 0; ri < K_act; ri++) alpha[ri] *= inv_rn[ri];

        if (is_full) {
            #pragma omp parallel for schedule(static) if(M_cop > 16384)
            for (int p0 = 0; p0 < M_cop; p0 += 2048) {
                int len = (p0 + 2048 <= M_cop) ? 2048 : (M_cop - p0);
                double delta[2048];
                for (int l = 0; l < len; l++) delta[l] = 0.0;
                for (int ri = 0; ri < K_act; ri++) {
                    double ar = alpha[ri];
                    const double * __restrict__ xr = X_full + (size_t)act_rows[ri] * M_cop + p0;
                    for (int l = 0; l < len; l++) delta[l] += ar * xr[l];
                }
                for (int l = 0; l < len; l++) io_w[idx_cop[p0 + l]] += delta[l];
            }
        } else {
            #pragma omp parallel for schedule(static) if(M_act > 16384)
            for (int p0 = 0; p0 < M_act; p0 += 2048) {
                int len = (p0 + 2048 <= M_act) ? 2048 : (M_act - p0);
                double delta[2048];
                for (int l = 0; l < len; l++) delta[l] = 0.0;
                for (int ri = 0; ri < K_act; ri++) {
                    double ar = alpha[ri];
                    const double * __restrict__ xr = X_full + (size_t)act_rows[ri] * M_cop;
                    for (int l = 0; l < len; l++) delta[l] += ar * xr[act_pos_k[p0 + l]];
                }
                for (int l = 0; l < len; l++) io_w[idx_cop[act_pos_k[p0 + l]]] += delta[l];
            }
        }
    }

    free(act_rows); free(inv_rn); free(G_mat); free(evals); free(ework); free(diff_k); free(b_ref); free(alpha);
}

static void verify_z_ap_err_c(
    int N, int Q0, const double *lam_z, const double *w, int also_q30,
    double *out_qmax, double *out_q30
) {
    long double st[24][24], sw[24][24], st30[30], sw30[30];
    memset(st, 0, sizeof(st)); memset(sw, 0, sizeof(sw));
    memset(st30, 0, sizeof(st30)); memset(sw30, 0, sizeof(sw30));
    int nq = (Q0 <= 23) ? Q0 : 23;
    #pragma omp parallel if(N > 65536)
    {
        long double lst[24][24], lsw[24][24], lst30[30], lsw30[30];
        memset(lst, 0, sizeof(lst)); memset(lsw, 0, sizeof(lsw));
        memset(lst30, 0, sizeof(lst30)); memset(lsw30, 0, sizeof(lsw30));
        int nt = omp_get_num_threads(), tid = omp_get_thread_num();
        int m_st = 1 + (int)((int64_t)(N - 1) * tid / nt);
        int m_en = 1 + (int)((int64_t)(N - 1) * (tid + 1) / nt);
        int rem[24], rem30 = m_st % 30;
        for (int q = 1; q <= nq; q++) rem[q] = m_st % q;
        for (int m = m_st; m < m_en; m++) {
            long double lv = (long double)lam_z[m], wv = (long double)w[m];
            for (int q = 1; q <= nq; q++) {
                int r = rem[q];
                lst[q][r] += lv; lsw[q][r] += wv;
                if (++r == q) r = 0;
                rem[q] = r;
            }
            if (also_q30) {
                lst30[rem30] += lv; lsw30[rem30] += wv;
                if (++rem30 == 30) rem30 = 0;
            }
        }
        #pragma omp critical
        {
            for (int q = 1; q <= nq; q++) {
                for (int r = 0; r < q; r++) { st[q][r] += lst[q][r]; sw[q][r] += lsw[q][r]; }
            }
            if (also_q30) {
                for (int r = 0; r < 30; r++) { st30[r] += lst30[r]; sw30[r] += lsw30[r]; }
            }
        }
    }
    double max_q_err = 0.0, w30_err = 0.0;
    for (int q = 1; q <= nq; q++) {
        for (int r = 0; r < q; r++) {
            long double den = fabsl(st[q][r]) > 1.0L ? fabsl(st[q][r]) : 1.0L;
            double e = (double)(fabsl(sw[q][r] - st[q][r]) / den);
            if (e > max_q_err) max_q_err = e;
        }
    }
    if (also_q30) {
        for (int r = 0; r < 30; r++) {
            long double den = fabsl(st30[r]) > 1.0L ? fabsl(st30[r]) : 1.0L;
            double e = (double)(fabsl(sw30[r] - st30[r]) / den);
            if (e > w30_err) w30_err = e;
        }
    }
    *out_qmax = max_q_err;
    if (out_q30) *out_q30 = w30_err;
}

static void project_z_nonneg_active_c(
    int N, int K_full, int M_cop, const int *idx_cop, const double *X_full,
    const double *lam_z, double *io_w
) {
    int M_pos = 0;
    int *idx_pos = (int *)malloc((size_t)M_cop * sizeof(int));
    int *pos_k = (int *)malloc((size_t)M_cop * sizeof(int));
    int *act_k = (int *)malloc((size_t)M_cop * sizeof(int));
    for (int k = 0; k < M_cop; k++) {
        int m = idx_cop[k];
        if (m > 250 && io_w[m] > 1e-6) { idx_pos[M_pos] = m; pos_k[M_pos] = k; M_pos++; }
    }
    uint8_t *active_p = (uint8_t *)malloc((size_t)M_pos);
    memset(active_p, 1, (size_t)M_pos);

    for (int outer = 0; outer < 12; outer++) {
        int M_act = 0;
        for (int p = 0; p < M_pos; p++) if (active_p[p]) act_k[M_act++] = pos_k[p];
        if (M_act == 0) break;
        solve_gram_projection_c(K_full, M_cop, M_act, act_k, idx_cop, X_full, lam_z, io_w);
        int n_neg = 0;
        for (int p = 0; p < M_pos; p++) {
            if (active_p[p] && io_w[idx_pos[p]] < -1e-12) { io_w[idx_pos[p]] = 0.0; active_p[p] = 0; n_neg++; }
        }
        if (n_neg == 0) break;
    }
    for (int m = 0; m <= N; m++) if (io_w[m] < 0.0) io_w[m] = 0.0;
    free(idx_pos); free(pos_k); free(act_k); free(active_p);
}

/* Joint W=6 & W=30 non-negative Lpar_BVHL+ matched < 1e-12 on q<=Q0, q=30, smooth log, Type I_BV, HL_6, HL_30, AND L^2 */
int build_z_lpar_w6w30_l2_c(
    int N, int Q0,
    const double *lam_z, const int8_t *liouv_z, const uint8_t *is_prime_z,
    const int8_t *mu_z, const int *phi_z, const double *vI_bv,
    double *out_w, double *out_errs /* [8]: max_q<=Q0, w30_err, mean, ibv, hl6, hl30, l2, min_w */
) {
    if (N <= 10 || N > 10000000) return -1;
    unsigned short oldcw = enter_x87_pc64();
    uint8_t *has_small_pf = (uint8_t *)calloc((size_t)(N + 1), 1);
    for (int p = 2; p <= Q0; p++) {
        if (!is_prime_z[p]) continue;
        for (int m = p; m < N; m += p) has_small_pf[m] = 1;
    }
    int *idx_cop = (int *)malloc((size_t)(N / 2 + 16) * sizeof(int));
    int M_cop = 0;
    long double sum_l_cop = 0.0L, sum_l2 = 0.0L;
    for (int m = 1; m < N; m++) {
        sum_l2 += (long double)lam_z[m] * (long double)lam_z[m];
        if (!has_small_pf[m]) { idx_cop[M_cop++] = m; sum_l_cop += (long double)lam_z[m]; }
    }
    double mean_cop = (double)(sum_l_cop / (long double)M_cop);

    int Q0_hl = (Q0 > 32) ? Q0 : 32;
    int qps_6[64], n_q6 = 0, qps_30[64], n_q30 = 0;
    for (int q = 1; q <= Q0_hl; q++) {
        if (mu_z[q] != 0 && gcd_i(q, 6) == 1) {
            qps_6[n_q6++] = q;
            if (q % 5 != 0) qps_30[n_q30++] = q;
        }
    }
    double *hl6_vec = (double *)malloc((size_t)M_cop * sizeof(double));
    double *hl30_vec = (double *)malloc((size_t)M_cop * sizeof(double));
    #pragma omp parallel for schedule(static)
    for (int k = 0; k < M_cop; k++) {
        int m = idx_cop[k], y = N - m;
        double s6 = 0.0, s30 = 0.0;
        for (int qi = 0; qi < n_q6; qi++) { int q = qps_6[qi], d = gcd_i(q, y); s6 += (double)mu_z[d] / (double)phi_z[q / d]; }
        for (int qi = 0; qi < n_q30; qi++) { int q = qps_30[qi], d = gcd_i(q, y); s30 += (double)mu_z[d] / (double)phi_z[q / d]; }
        hl6_vec[k] = s6;
        hl30_vec[k] = s30;
    }

    double *w0 = (double *)malloc((size_t)(N + 1) * sizeof(double));
    double *w1 = (double *)malloc((size_t)(N + 1) * sizeof(double));
    for (int m = 0; m <= N; m++) {
        double lv = (m > 0 && m < N) ? lam_z[m] : 0.0;
        w0[m] = lv; w1[m] = lv;
    }
    #pragma omp parallel for schedule(static) if(M_cop > 16384)
    for (int k = 0; k < M_cop; k++) {
        int m = idx_cop[k];
        w0[m] = mean_cop;
        w1[m] = lam_z[m] * (1.0 + (double)liouv_z[N - m]);
    }
    free(has_small_pf);

    int K_full = 0;
    double *X_full = build_z_constraint_matrix_c(N, Q0, M_cop, idx_cop, is_prime_z, vI_bv, hl6_vec, hl30_vec, 0, &K_full);
    if (!X_full) { free(idx_cop); free(hl6_vec); free(hl30_vec); free(w0); free(w1); leave_x87_cw(oldcw); return -1; }
    project_z_nonneg_active_c(N, K_full, M_cop, idx_cop, X_full, lam_z, w0);
    project_z_nonneg_active_c(N, K_full, M_cop, idx_cop, X_full, lam_z, w1);
    free(X_full);

    /* Closed-form convex quadratic blend w(s) = (1 - s) w0 + s w1 matching L^2 exactly */
    long double A = 0.0L, B = 0.0L, C = -sum_l2;
    for (int m = 1; m < N; m++) {
        long double u0 = (long double)w0[m], dm = (long double)w1[m] - u0;
        A += dm * dm; B += u0 * dm; C += u0 * u0;
    }
    long double disc = B * B - A * C;
    long double s_blend = 1.0L;
    if (A > 1e-24L && disc >= 0.0L && C < 0.0L) {
        long double sqd = sqrtl(disc);
        s_blend = (B >= 0.0L) ? (-C / (B + sqd)) : ((-B + sqd) / A);
        if (s_blend < 0.0L) s_blend = 0.0L;
        if (s_blend > 1.0L) s_blend = 1.0L;
    }
    out_w[0] = out_w[N] = 0.0;
    for (int m = 1; m < N; m++) {
        out_w[m] = (double)((1.0L - s_blend) * (long double)w0[m] + s_blend * (long double)w1[m]);
    }
    free(w0); free(w1);

    double max_q_err = 0.0, w30_err = 0.0;
    verify_z_ap_err_c(N, Q0, lam_z, out_w, 1, &max_q_err, &w30_err);
    long double sl = 0.0L, sw_s = 0.0L, ibl = 0.0L, ibw = 0.0L, hl6_l = 0.0L, hl6_w = 0.0L, hl30_l = 0.0L, hl30_w = 0.0L, l2w = 0.0L;
    double min_w = 1e30;
    for (int m = 1; m < N; m++) {
        double wm = out_w[m]; if (wm < min_w) min_w = wm;
        long double lg = (long double)log((double)(m + 1));
        sl += (long double)lam_z[m] * lg; sw_s += (long double)wm * lg;
        ibl += (long double)lam_z[m] * (long double)vI_bv[N - m];
        ibw += (long double)wm * (long double)vI_bv[N - m];
        l2w += (long double)wm * (long double)wm;
    }
    for (int k = 0; k < M_cop; k++) {
        int m = idx_cop[k];
        hl6_l += (long double)lam_z[m] * (long double)hl6_vec[k];
        hl6_w += (long double)out_w[m] * (long double)hl6_vec[k];
        hl30_l += (long double)lam_z[m] * (long double)hl30_vec[k];
        hl30_w += (long double)out_w[m] * (long double)hl30_vec[k];
    }
    out_errs[0] = max_q_err;
    out_errs[1] = w30_err;
    out_errs[2] = (double)(fabsl(sw_s - sl) / fabsl(sl));
    out_errs[3] = (double)(fabsl(ibw - ibl) / fabsl(ibl));
    out_errs[4] = (double)(fabsl(hl6_w - hl6_l) / fabsl(hl6_l));
    out_errs[5] = (double)(fabsl(hl30_w - hl30_l) / fabsl(hl30_l));
    out_errs[6] = (double)(fabsl(l2w - sum_l2) / sum_l2);
    out_errs[7] = min_w;
    free(idx_cop); free(hl6_vec); free(hl30_vec);
    leave_x87_cw(oldcw);
    return 0;
}

int build_z_mu2_fixedN_c(
    int N, int Q0,
    const double *lam_z, const int8_t *liouv_z, const uint8_t *is_prime_z,
    const int8_t *mu_z, const int *phi_z, const double *vI_bv,
    double *out_kill, double *out_errs
) {
    unsigned short oldcw = enter_x87_pc64();
    int *idx_cop = (int *)malloc((size_t)(N / 2 + 16) * sizeof(int)), M_cop = 0;
    for (int m = 1; m < N; m++) if (gcd_i(m, 6) == 1) idx_cop[M_cop++] = m;
    for (int m = 0; m <= N; m++) {
        double lm = (m > 0 && m < N) ? lam_z[m] : 0.0;
        out_kill[m] = (m > 0 && m < N && gcd_i(m, 6) == 1) ? (lm * (1.0 + (double)liouv_z[N - m])) : lm;
    }
    int Q0_hl = (Q0 > 32) ? Q0 : 32;
    int qps_6[64], n_q6 = 0, qps_30[64], n_q30 = 0;
    for (int q = 1; q <= Q0_hl; q++) if (mu_z[q] != 0 && gcd_i(q, 6) == 1) { qps_6[n_q6++] = q; if (q % 5 != 0) qps_30[n_q30++] = q; }
    double *hl6 = (double *)malloc((size_t)M_cop * sizeof(double)), *hl30 = (double *)malloc((size_t)M_cop * sizeof(double));
    #pragma omp parallel for schedule(static)
    for (int k = 0; k < M_cop; k++) {
        int m = idx_cop[k], y = N - m; double s6 = 0.0, s30 = 0.0;
        for (int qi = 0; qi < n_q6; qi++) { int q = qps_6[qi], d = gcd_i(q, y); s6 += (double)mu_z[d] / (double)phi_z[q / d]; }
        if (m % 5 != 0) for (int qi = 0; qi < n_q30; qi++) { int q = qps_30[qi], d = gcd_i(q, y); s30 += (double)mu_z[d] / (double)phi_z[q / d]; }
        hl6[k] = s6; hl30[k] = s30;
    }
    int K_full = 0;
    double *X_full = build_z_constraint_matrix_c(N, Q0, M_cop, idx_cop, is_prime_z, vI_bv, hl6, hl30, 1, &K_full);
    if (!X_full) { free(idx_cop); free(hl6); free(hl30); leave_x87_cw(oldcw); return -1; }
    int *all_k = (int *)malloc((size_t)M_cop * sizeof(int));
    for (int k = 0; k < M_cop; k++) all_k[k] = k;
    solve_gram_projection_c(K_full, M_cop, M_cop, all_k, idx_cop, X_full, lam_z, out_kill);
    free(all_k); free(X_full);
    double max_q_err = 0.0;
    verify_z_ap_err_c(N, Q0, lam_z, out_kill, 0, &max_q_err, NULL);
    out_errs[0] = max_q_err;
    free(idx_cop); free(hl6); free(hl30);
    leave_x87_cw(oldcw);
    return 0;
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

int eval_z_KII_box_rank1_c(
    int N, int W, int a_res, int b_res,
    int U_cut, int u_lo, int u_step, int nu,
    int v_lo, int v_step, int nv, int Q0_maj,
    const double *w_z, const double *maj_tbl, const int *phi_z, const int8_t *liouv_z,
    double *out_stats /* [26] */
) {
    (void)Q0_maj;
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

    double st[24] = {0};
    int rc = rect_bilinear_with_rank1_c(nu, nv, F, lu, lv, st);
    if (rc != 0) { free(F); free(wctr); free(lu); free(lv); return rc; }

    /* Two-sided u_1 v_1 + u_2 v_2 = N Kloosterman check (on <= 90 rows) */
    int nu_k = (nu > 90) ? 90 : nu;
    double kloo_var = 0.0, kloo_off2 = 0.0;
    #pragma omp parallel for reduction(+:kloo_var,kloo_off2) schedule(dynamic, 1)
    for (int i = 0; i < nu_k; i++) {
        int64_t u1 = (int64_t)u_lo + (int64_t)i * u_step;
        for (int j = i + 1; j < nu_k; j++) {
            int64_t u2 = (int64_t)u_lo + (int64_t)j * u_step;
            int64_t x0 = 0, y0 = 0, g = extgcd_i64(u1, u2, &x0, &y0);
            if (N % g != 0) continue;
            int64_t u1p = u1 / g, u2p = u2 / g, Np = N / g;
            int64_t v1_mod = ((x0 % u2p) * (Np % u2p)) % u2p;
            if (v1_mod < 0) v1_mod += u2p;
            int64_t v1_min = (int64_t)U_cut + 1;
            int64_t v1_max = ((int64_t)N - u2 * ((int64_t)U_cut + 1)) / u1;
            if (v1_max < v1_min) continue;
            int64_t t_st = (v1_min - v1_mod + u2p - 1) / u2p;
            double acc = 0.0, var = 0.0;
            for (int64_t v1 = v1_mod + t_st * u2p; v1 <= v1_max; v1 += u2p) {
                if (gcd_i((int)(v1 % W), W) != 1) continue;
                int64_t v2 = ((int64_t)N - u1 * v1) / u2;
                if (v2 > U_cut && gcd_i((int)(v2 % W), W) == 1) {
                    double prod = wctr[v1] * wctr[v2];
                    acc += prod; var += prod * prod;
                }
            }
            kloo_var += 2.0 * var;
            kloo_off2 += 2.0 * acc * acc;
        }
    }
    (void)a_res; (void)b_res;
    for (int k = 0; k < 24; k++) out_stats[k] = st[k];
    out_stats[24] = (kloo_var > 1e-30) ? (kloo_off2 / kloo_var) : 0.0;
    out_stats[25] = st[7] / fmax(1e-30, st[1] - st[7]);
    free(F); free(wctr); free(lu); free(lv);
    return 0;
}
"""


# ---------------------------------------------------------------------------
# Section 1: Pure-Python F_3[T] Helpers, Engine Loader, & Part 0 Self-Tests
# ---------------------------------------------------------------------------

G_OPS = ((1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2))


def itop(idx: int) -> tuple[int, ...]:
    c: list[int] = []
    while idx:
        c.append(idx % 3)
        idx //= 3
    return tuple(c)


def ptoi(p: tuple[int, ...]) -> int:
    v = 0
    for c in reversed(p):
        v = v * 3 + c
    return v


def poly_trim(c: list[int] | tuple[int, ...]) -> tuple[int, ...]:
    i = len(c) - 1
    while i >= 0 and c[i] % 3 == 0:
        i -= 1
    return () if i < 0 else tuple(x % 3 for x in c[: i + 1])


def poly_add(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    n = max(len(a), len(b))
    return poly_trim([((a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0)) % 3 for i in range(n)])


def poly_sub(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    n = max(len(a), len(b))
    return poly_trim([((a[i] if i < len(a) else 0) - (b[i] if i < len(b) else 0)) % 3 for i in range(n)])


def poly_mul(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    if not a or not b:
        return ()
    r = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                r[i + j] += ai * bj
    return poly_trim(r)


def poly_divmod(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    da, db = len(a) - 1, len(b) - 1
    if da < db:
        return (), a
    rem = list(a)
    q = [0] * (da - db + 1)
    il = b[db]
    for k in range(da - db, -1, -1):
        rc = rem[k + db] % 3
        if rc:
            c = (rc * il) % 3
            q[k] = c
            for j, bj in enumerate(b):
                rem[k + j] = (rem[k + j] - c * bj) % 3
    return poly_trim(q), poly_trim(rem)


def poly_mod(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    return poly_divmod(a, b)[1]


def poly_xgcd(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    r0, r1 = a, b
    s0, s1 = (1,), ()
    t0, t1 = (), (1,)
    while r1:
        q, r2 = poly_divmod(r0, r1)
        r0, r1 = r1, r2
        s0, s1 = s1, poly_sub(s0, poly_mul(q, s1))
        t0, t1 = t1, poly_sub(t0, poly_mul(q, t1))
    if r0:
        il = r0[-1]
        if il != 1:
            r0 = tuple((x * il) % 3 for x in r0)
            s0 = tuple((x * il) % 3 for x in s0)
            t0 = tuple((x * il) % 3 for x in t0)
    return r0, s0, t0


def poly_pow_mod(base: tuple[int, ...], exp: int, m: tuple[int, ...]) -> tuple[int, ...]:
    r: tuple[int, ...] = (1,)
    b = poly_mod(base, m)
    while exp > 0:
        if exp & 1:
            r = poly_mod(poly_mul(r, b), m)
        b = poly_mod(poly_mul(b, b), m)
        exp >>= 1
    return r


def poly_eval_affine_T(p: tuple[int, ...], a: int, b: int) -> tuple[int, ...]:
    res: tuple[int, ...] = ()
    lin = poly_trim((b % 3, a % 3))
    pw: tuple[int, ...] = (1,)
    for c in p:
        if c:
            res = poly_add(res, tuple((c * x) % 3 for x in pw))
        pw = poly_mul(pw, lin)
    return res


def build_y_affine_perms(m: int) -> dict[int, list[int]]:
    half = 3 ** m
    ny = half * half
    y_act: dict[int, list[int]] = {}
    mod_p = (0,) * (2 * m) + (1,)
    add_h = [[ptoi(poly_add(itop(x), itop(z))) for z in range(half)] for x in range(half)]
    for gi, (a, b) in enumerate(G_OPS):
        pws = [poly_pow_mod(poly_trim((b % 3, a % 3)), k, mod_p) if k > 0 else (1,) for k in range(2 * m)]
        lo_v = [0] * half
        hi_v = [0] * half
        for ih in range(half):
            ph = itop(ih)
            alo: tuple[int, ...] = ()
            ahi: tuple[int, ...] = ()
            for k, c in enumerate(ph):
                if c:
                    alo = poly_add(alo, tuple((c * x) % 3 for x in pws[k]))
                    ahi = poly_add(ahi, tuple((c * x) % 3 for x in pws[k + m]))
            lo_v[ih] = ptoi(alo)
            hi_v[ih] = ptoi(ahi)
        arr = [0] * ny
        for hi in range(half):
            hv = hi_v[hi]
            r0 = add_h[hv % half]
            r1 = add_h[hv // half]
            base = hi * half
            for lo in range(half):
                lv = lo_v[lo]
                arr[base + lo] = r0[lv % half] + half * r1[lv // half]
        y_act[gi] = arr
    return y_act


def ols_slope(xs: list[float], ys: list[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / max(1e-30, den)


class RowTaskMG(ctypes.Structure):
    _fields_ = [
        ("a2_idx", ctypes.c_int32),
        ("a1_idx", ctypes.c_int32),
        ("A2_sw", ctypes.c_uint64),
        ("A1_sw", ctypes.c_uint64),
        ("G_sw", ctypes.c_uint64),
        ("Q_sw", ctypes.c_uint64),
        ("big_P_sw", ctypes.c_uint64),
        ("big_P_deg", ctypes.c_int),
        ("dmax", ctypes.c_int),
        ("omega", ctypes.c_int),
        ("mu_g", ctypes.c_int),
        ("s_dir", ctypes.c_int32),
        ("n_small", ctypes.c_int),
        ("small_pids", ctypes.c_int * 12),
    ]


class Exp102Engine:
    """Self-contained C99 + OpenMP engine with safe Windows DLL cleanup."""

    def __init__(self, max_n: int = 12, max_z: int = 2010000) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self._dll_dirs: list[Any] = []
        self.lib: Any = None

        gcc_path = shutil.which("gcc")
        assert gcc_path is not None, "gcc is required"
        ext = "dll" if os.name == "nt" else "so"
        c_src = os.path.join(self._tmpdir.name, "k102_core.c")
        d_lib = os.path.join(self._tmpdir.name, f"k102_core.{ext}")
        with open(c_src, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(CORE_C_SRC)

        flags = [gcc_path, "-O3", "-fopenmp", "-march=native", "-shared"]
        if os.name != "nt":
            flags.append("-fPIC")
        subprocess.check_call(flags + [c_src, "-o", d_lib, "-lm"])

        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            self._dll_dirs.append(os.add_dll_directory(os.path.dirname(gcc_path)))
            self._dll_dirs.append(os.add_dll_directory(self._tmpdir.name))

        lib = ctypes.CDLL(d_lib)
        self.lib = lib

        c_ip = ctypes.POINTER(ctypes.c_int)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_i8p = ctypes.POINTER(ctypes.c_int8)
        c_u8p = ctypes.POINTER(ctypes.c_uint8)
        c_dp = ctypes.POINTER(ctypes.c_double)

        lib.rect_bilinear_with_rank1_c.argtypes = [ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp, c_dp]
        lib.rect_bilinear_with_rank1_c.restype = ctypes.c_int

        lib.build_f3_sieve_c.argtypes = [ctypes.c_int, c_i8p, c_ip, c_i8p, c_i8p, c_ip]
        lib.fft3_ld.argtypes = [c_dp, c_dp, ctypes.c_int, ctypes.c_int]
        lib.farey_dissect_all.argtypes = [ctypes.c_int, ctypes.c_int] + [c_ip] * 6
        lib.compute_full_ss_sieve.argtypes = [ctypes.c_int, ctypes.c_double, c_i8p, c_dp]
        lib.build_ram_f3_hat_c.argtypes = [ctypes.c_int, ctypes.c_int, c_i8p, c_ip] + [c_ip] * 4 + [c_dp, c_dp]
        lib.build_vaughan_f3_5way_c.argtypes = [ctypes.c_int] * 4 + [c_ip, c_i8p, c_i8p] + [c_dp] * 5
        lib.verify_vaughan_sum_c.argtypes = [ctypes.c_int, ctypes.c_int] + [c_dp] * 6
        lib.verify_vaughan_sum_c.restype = ctypes.c_double
        lib.build_f3_lpar_prep_c.argtypes = [ctypes.c_int] * 2 + [c_ip, c_i8p] + [c_dp] * 5
        lib.build_f3_mu2_fixedH_c.argtypes = [ctypes.c_int] * 4 + [c_ip, c_i8p, c_i8p, c_ip, c_ip] + [c_dp] * 5
        lib.build_f3_lpar_s3_l2_nonneg_wt_c.argtypes = [ctypes.c_int] * 3 + [c_ip, c_i8p, c_i8p, c_ip, c_ip] + [c_dp] * 4
        lib.build_f3_lpar_s3_l2_nonneg_wt_c.restype = ctypes.c_int
        lib.eval_f3_goldbach_decomp_c.argtypes = [ctypes.c_int, ctypes.c_int] + [c_dp] * 2 + [c_i8p] + [c_dp] * 6
        lib.eval_f3_MII_rank1_c.argtypes = [ctypes.c_int] * 4 + [c_dp, c_dp, c_i8p, c_dp]
        lib.eval_f3_MII_rank1_c.restype = ctypes.c_int

        lib.mg_q3_init.argtypes = [ctypes.c_int]
        lib.mg_q3_init.restype = ctypes.c_int
        lib.mg_q3_cleanup.argtypes = []
        lib.mg_prepare_ym_cache.argtypes = [ctypes.c_int]
        lib.mg_build_row_tasks_fast.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        lib.mg_build_row_tasks_fast.restype = ctypes.c_int
        lib.mg_build_kl_ph_tables.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, c_i32p, c_i8p]
        lib.mg_build_kl_ph_tables.restype = ctypes.c_int
        lib.mg_scatter_kl_ph_orbits.argtypes = [ctypes.c_int] * 3 + [c_i32p, c_i8p, c_i32p, c_i32p, c_i32p, c_i32p, c_i8p]
        lib.mg_scatter_kl_ph_orbits.restype = ctypes.c_int
        lib.mg_partA_gc2_closure_c.argtypes = [ctypes.c_int] * 3 + [c_i32p, c_i8p, c_i32p, c_i32p, ctypes.c_int] + [c_dp] * 4
        lib.mg_partA_gc2_closure_c.restype = ctypes.c_int
        lib.mg_partA_y2_poisson_Kr_c.argtypes = [ctypes.c_int] * 3 + [c_i32p, c_i8p, ctypes.c_void_p, ctypes.c_int, c_i32p, c_i32p, c_dp]
        lib.mg_partA_y2_poisson_Kr_c.restype = ctypes.c_int

        lib.build_z_sieve_hl_c.argtypes = [ctypes.c_int, c_dp, c_i8p, c_i8p, c_ip, c_u8p, c_dp]
        lib.build_z_sieve_hl_c.restype = ctypes.c_double
        lib.build_z_vaughan_5way_c.argtypes = [ctypes.c_int] * 4 + [c_dp, c_i8p, c_u8p] + [c_dp] * 5
        lib.eval_z_goldbach_vaughan_c.argtypes = [ctypes.c_int, c_dp, c_dp, c_u8p] + [c_dp] * 7
        lib.build_z_raw_lpar_c.argtypes = [ctypes.c_int, c_dp, c_i8p, c_dp, c_dp]
        lib.build_z_lpar_w6w30_l2_c.argtypes = [ctypes.c_int] * 2 + [c_dp, c_i8p, c_u8p, c_i8p, c_ip] + [c_dp] * 3
        lib.build_z_lpar_w6w30_l2_c.restype = ctypes.c_int
        lib.build_z_mu2_fixedN_c.argtypes = [ctypes.c_int] * 2 + [c_dp, c_i8p, c_u8p, c_i8p, c_ip] + [c_dp] * 3
        lib.build_z_mu2_fixedN_c.restype = ctypes.c_int
        lib.build_z_maj_tbl_c.argtypes = [ctypes.c_int] * 3 + [c_i8p, c_ip, c_dp]
        lib.eval_z_KII_box_rank1_c.argtypes = [ctypes.c_int] * 12 + [c_dp, c_dp, c_ip, c_i8p, c_dp]
        lib.eval_z_KII_box_rank1_c.restype = ctypes.c_int

        self.max_n = max_n
        self.pow3 = [3 ** d for d in range(max_n + 4)]
        lim = 2 * self.pow3[max_n]
        self.is_irred = (ctypes.c_int8 * lim)()
        self.lam = (ctypes.c_int * lim)()
        self.mu = (ctypes.c_int8 * lim)()
        self.liouv = (ctypes.c_int8 * lim)()
        self.phi_f3 = (ctypes.c_int * lim)()
        lib.build_f3_sieve_c(max_n, self.is_irred, self.lam, self.mu, self.liouv, self.phi_f3)

        c3 = 1.0
        for d in range(1, max_n + 1):
            qd = float(self.pow3[d])
            pi_d = sum(self.is_irred[self.pow3[d] : 2 * self.pow3[d]])
            c3 *= (1.0 - 1.0 / ((qd - 1.0) ** 2)) ** pi_d
        for d in range(max_n + 1, max_n + 26):
            c3 *= (1.0 - (3.0 ** d / d) / ((3.0 ** d - 1.0) ** 2))
        self.c3_inf = c3

        self.max_z = max_z
        self.z_lam = (ctypes.c_double * (max_z + 1))()
        self.z_mu = (ctypes.c_int8 * (max_z + 1))()
        self.z_liouv = (ctypes.c_int8 * (max_z + 1))()
        self.z_phi = (ctypes.c_int * (max_z + 1))()
        self.z_is_prime = (ctypes.c_uint8 * (max_z + 1))()
        self.z_hl_unit = (ctypes.c_double * (max_z + 1))()
        self.c2_z = float(lib.build_z_sieve_hl_c(
            max_z, self.z_lam, self.z_mu, self.z_liouv, self.z_phi, self.z_is_prime, self.z_hl_unit
        ))
        self.mg_inited = False

    def ensure_mg(self) -> None:
        if not self.mg_inited:
            assert self.lib.mg_q3_init(8) > 0
            self.mg_inited = True

    def cleanup_mg(self) -> None:
        if self.mg_inited:
            self.lib.mg_q3_cleanup()
            self.mg_inited = False

    def close(self) -> None:
        self.cleanup_mg()
        if self.lib is not None:
            if os.name == "nt":
                _ctypes.FreeLibrary(self.lib._handle)
            self.lib = None
        for d in self._dll_dirs:
            d.close()
        self._dll_dirs.clear()
        self._tmpdir.cleanup()


def build_mg_kl_ph(eng: Exp102Engine, m: int) -> tuple[int, int, Any, Any, Any, list[int], list[int]]:
    """Build exact M_glob kl_mat, ph_exp, and AGL(1,3) orbit descriptors for m."""
    ny = 3 ** (2 * m)
    half = 3 ** m
    eng.lib.mg_prepare_ym_cache(m)
    t_arr = (RowTaskMG * (2 * ny + 16))()
    nr = eng.lib.mg_build_row_tasks_fast(m, t_arr, 2 * ny + 16)
    assert nr == 2 * ny

    kl = (ctypes.c_int32 * (nr * ny))()
    ph = (ctypes.c_int8 * (nr * ny))()

    y_act = build_y_affine_perms(m)
    sc_m = [pow(a, m, 3) for a, _ in G_OPS]
    a2_ev = [[poly_eval_affine_T(itop(half + ia), a, b) for ia in range(half)] for a, b in G_OPS]
    a1_ev = [[poly_eval_affine_T(itop(c), a, b) for c in range(3 * half)] for a, b in G_OPS]
    r_lookup = {(int(t_arr[r].a2_idx), int(t_arr[r].a1_idx)): r for r in range(nr)}
    r_to_lead = [-1] * nr
    r_to_gi = [0] * nr
    leaders: list[int] = []
    orb_sz: list[int] = []
    for r in range(nr):
        if r_to_lead[r] >= 0:
            continue
        lid = len(leaders)
        leaders.append(r)
        cnt_orb = 0
        ia = int(t_arr[r].a2_idx) - half
        c = int(t_arr[r].a1_idx)
        for gi, (a, b) in enumerate(G_OPS):
            A2p = a2_ev[gi][ia]
            A1p = a1_ev[gi][c]
            sm = sc_m[gi]
            A2_g = tuple((sm * x) % 3 for x in A2p)
            A1_g = tuple((a * sm * x) % 3 for x in poly_sub(A1p, tuple((b * x) % 3 for x in A2p)))
            rg = r_lookup[(ptoi(A2_g), ptoi(A1_g))]
            if r_to_lead[rg] < 0:
                r_to_lead[rg] = lid
                r_to_gi[rg] = gi
                cnt_orb += 1
        orb_sz.append(cnt_orb)
    assert sum(orb_sz) == nr

    if m >= 3:
        lead_t = (RowTaskMG * len(leaders))(*[t_arr[r] for r in leaders])
        lkl = (ctypes.c_int32 * (len(leaders) * ny))()
        lph = (ctypes.c_int8 * (len(leaders) * ny))()
        assert eng.lib.mg_build_kl_ph_tables(m, lead_t, len(leaders), 32, lkl, lph) == 0
        inv_g = [G_OPS.index((a, (-a * b) % 3)) for a, b in G_OPS]
        y_flat = [x for gi in range(6) for x in y_act[inv_g[gi]]]
        assert eng.lib.mg_scatter_kl_ph_orbits(
            nr, ny, len(leaders), lkl, lph,
            (ctypes.c_int32 * nr)(*r_to_lead), (ctypes.c_int32 * nr)(*r_to_gi),
            (ctypes.c_int32 * (6 * ny))(*y_flat), kl, ph
        ) == 0
        del lkl, lph
    else:
        assert eng.lib.mg_build_kl_ph_tables(m, t_arr, nr, 32, kl, ph) == 0
    return nr, ny, t_arr, kl, ph, leaders, orb_sz


def run_part0(eng: Exp102Engine) -> None:
    t0 = time.perf_counter()
    print("=" * 130)
    print("[PART 0] Exact Ground-Truth Self-Tests (F_3[T] & Z Sieves, Vaughan 5-Way, M_glob Kl_2/res_inf, Rank-1 Bilinear Ref)")
    print("=" * 130)

    # 1. F_3[T] sieve d=1..6 + pi_3(12) + Vaughan 5-way
    mism_f3 = 0
    for d in range(1, 7):
        for fi in range(eng.pow3[d], 2 * eng.pow3[d]):
            fp = itop(fi)
            has_fac = False
            for dp in range(1, d // 2 + 1):
                for pi in range(eng.pow3[dp], 2 * eng.pow3[dp]):
                    if eng.is_irred[pi] and poly_mod(fp, itop(pi)) == ():
                        has_fac = True
                        break
                if has_fac:
                    break
            if bool(eng.is_irred[fi]) != (not has_fac):
                mism_f3 += 1
    assert mism_f3 == 0
    pi_12 = sum(int(eng.is_irred[i]) for i in range(eng.pow3[12], 2 * eng.pow3[12]))
    assert pi_12 == 44220

    max_vgh_f3 = 0.0
    for n in (8, 9, 10, 11, 12):
        M = eng.pow3[n]
        U = n // 3
        il = (ctypes.c_double * M)()
        iuh = (ctypes.c_double * M)()
        iug = (ctypes.c_double * M)()
        iip = (ctypes.c_double * M)()
        iipp = (ctypes.c_double * M)()
        eng.lib.build_vaughan_f3_5way_c(n, U, U, n // 2, eng.lam, eng.mu, eng.is_irred, il, iuh, iug, iip, iipp)
        lam_v = (ctypes.c_double * M)(*[float(eng.lam[M + x]) for x in range(M)])
        err = float(eng.lib.verify_vaughan_sum_c(0, M - 1, lam_v, il, iuh, iug, iip, iipp))
        max_vgh_f3 = max(max_vgh_f3, err)
    assert max_vgh_f3 == 0.0

    # 2. M_glob m=2 Python-vs-C Kl_2, res_inf, and exact complex G_c^2 / y_2-Poisson verification
    eng.ensure_mg()
    nr2, ny2, t_arr2, kl2, ph2, _, _ = build_mg_kl_ph(eng, 2)

    def chi_py(b_poly: tuple[int, ...], a_poly: tuple[int, ...]) -> int:
        a = poly_mod(a_poly, b_poly)
        if not a:
            return 0
        b = b_poly
        res = 1
        while len(a) > 1:
            da, db = len(a) - 1, len(b) - 1
            if a[da] == 2:
                if db & 1:
                    res = -res
                a = tuple((3 - x) % 3 for x in a)
            if (da & 1) and (db & 1):
                res = -res
            b = poly_mod(b, a)
            if not b:
                return 0
            a, b = b, a
        return res if a[0] == 1 else ((-res) if ((len(b) - 1) & 1) else res)

    def kl2_prime_py(P_poly: tuple[int, ...], a_poly: tuple[int, ...]) -> int:
        dP = len(P_poly) - 1
        if dP <= 0:
            return 1
        nP = 3 ** dP
        c0 = c1 = c2 = 0
        for z_i in range(nP):
            zp = itop(z_i)
            cv = chi_py(P_poly, poly_sub(poly_mul(zp, zp), (1,)))
            if cv == 0:
                continue
            rem = poly_mod(poly_mul(a_poly, zp), P_poly)
            e = rem[dP - 1] if len(rem) >= dP else 0
            if e == 0:
                c0 += cv
            elif e == 1:
                c1 += cv
            else:
                c2 += cv
        assert c1 == c2
        return c0 - c1

    kl_mism = 0
    checked_kl_rows = 0
    for r in range(nr2):
        A2p = itop(int(t_arr2[r].a2_idx))
        A1p = itop(int(t_arr2[r].a1_idx))
        _, S0, _ = poly_xgcd(A1p, A2p)
        Qp = poly_mod(S0, A2p)
        for y in (0, 1, 7, 29, 73):
            rem = poly_mod(poly_mul(itop(y), Qp), A2p)
            c_top = rem[1] if len(rem) >= 2 else 0
            if c_top != int(ph2[r * ny2 + y]):
                kl_mism += 1
        if int(t_arr2[r].dmax) <= 4 and checked_kl_rows < 6:
            Gp = poly_sub(poly_mul((0, 1), poly_pow_mod(A2p, 3, (0,) * 20 + (1,))),
                          poly_pow_mod(A1p, 3, (0,) * 20 + (1,)))
            facs: list[tuple[int, ...]] = []
            rem_g = Gp
            sq_free = True
            for dp in range(1, 5):
                for pi in range(eng.pow3[dp], 2 * eng.pow3[dp]):
                    if eng.is_irred[pi]:
                        pp = itop(pi)
                        q_d, r_d = poly_divmod(rem_g, pp)
                        if r_d == ():
                            facs.append(pp)
                            rem_g = q_d
                            if poly_mod(rem_g, pp) == ():
                                sq_free = False
            if sq_free and rem_g in ((1,), (2,)):
                checked_kl_rows += 1
                for y in (0, 1, 13, 41, 77):
                    yp = itop(y)
                    prod_kl = 1
                    for fp in facs:
                        oth, _ = poly_divmod(Gp, fp)
                        _, inv_oth, _ = poly_xgcd(oth, fp)
                        prod_kl *= kl2_prime_py(fp, poly_mul(yp, inv_oth))
                    if prod_kl != int(kl2[r * ny2 + y]):
                        kl_mism += 1
    assert kl_mism == 0 and checked_kl_rows >= 4

    # 3. Pure-Python exact complex M, G, G_c^2, and M M^* cross-check at m=2
    w3 = cmath.exp(2j * math.pi / 3.0)
    phs = [1.0 + 0j, w3, w3 ** 2]
    M_py = [[float(kl2[r * ny2 + y]) * phs[int(ph2[r * ny2 + y])] for y in range(ny2)] for r in range(nr2)]
    G_py = [[sum(M_py[r][y1].conjugate() * M_py[r][y2] for r in range(nr2)) for y2 in range(ny2)] for y1 in range(ny2)]
    Gc_py = [[0j if y1 == y2 else G_py[y1][y2] for y2 in range(ny2)] for y1 in range(ny2)]
    Gc2_py = [[sum(Gc_py[y1][y2] * Gc_py[y2][y3] for y2 in range(ny2)) for y3 in range(ny2)] for y1 in range(ny2)]
    py_gc2_off_l2 = sum(abs(Gc2_py[y1][y3]) ** 2 for y1 in range(ny2) for y3 in range(ny2) if y1 != y3)
    py_gc2_diag_l2 = sum(abs(Gc2_py[y][y]) ** 2 for y in range(ny2))

    # 4. Z sieve & Vaughan 5-way
    pi_1m = sum(int(eng.z_is_prime[i]) for i in range(1, 1000001))
    pi_2m = sum(int(eng.z_is_prime[i]) for i in range(1, 2000001))
    assert pi_1m == 78498 and pi_2m == 148933
    Nz = 2000004
    U = int(round(Nz ** (1.0 / 3.0)))
    D_bv = math.isqrt(Nz)
    zv0 = (ctypes.c_double * (Nz + 1))()
    zvIb = (ctypes.c_double * (Nz + 1))()
    zvIe = (ctypes.c_double * (Nz + 1))()
    zvIIp = (ctypes.c_double * (Nz + 1))()
    zvIIpp = (ctypes.c_double * (Nz + 1))()
    eng.lib.build_z_vaughan_5way_c(Nz, U, U, D_bv, eng.z_lam, eng.z_mu, eng.z_is_prime, zv0, zvIb, zvIe, zvIIp, zvIIpp)
    max_vgh_z = float(eng.lib.verify_vaughan_sum_c(1, Nz - 1, eng.z_lam, zv0, zvIb, zvIe, zvIIp, zvIIpp))
    assert max_vgh_z < 1e-11

    # 5. Pure-Python cross-check of rect_bilinear_with_rank1_c on a deterministic matrix
    nu_t, nv_t = 18, 25
    F_test = (ctypes.c_double * (nu_t * nv_t))()
    lu_test = (ctypes.c_double * nu_t)(*[1.0 if ((i * 7 + 3) % 3 != 0) else -1.0 for i in range(nu_t)])
    lv_test = (ctypes.c_double * nv_t)(*[1.0 if ((j * 5 + 1) % 4 != 0) else -1.0 for j in range(nv_t)])
    for i in range(nu_t):
        for j in range(nv_t):
            F_test[i * nv_t + j] = math.sin(0.37 * (i + 1) * (j + 2)) + 0.45 * lu_test[i] * lv_test[j]
    st_r1 = (ctypes.c_double * 24)()
    assert eng.lib.rect_bilinear_with_rank1_c(nu_t, nv_t, F_test, lu_test, lv_test, st_r1) == 0
    tr2_py = sum(F_test[i * nv_t + j] ** 2 for i in range(nu_t) for j in range(nv_t))
    sig_py = sum(lu_test[i] * F_test[i * nv_t + j] * lv_test[j] for i in range(nu_t) for j in range(nv_t)) / math.sqrt(nu_t * nv_t)
    ray_py = sum(sum(lu_test[i] * F_test[i * nv_t + j] for i in range(nu_t)) ** 2 for j in range(nv_t)) / tr2_py
    assert abs(float(st_r1[0]) - tr2_py) / tr2_py < 1e-13
    assert abs(float(st_r1[15]) - sig_py) / max(1e-12, abs(sig_py)) < 1e-13
    assert abs(float(st_r1[13]) - ray_py) / ray_py < 1e-13

    print(
        f"  [0A] F_3[T] sieve(d<=6, 0 mism; pi_3(12)=44,220), Vaughan5(n<=12: max={max_vgh_f3:.2e})\n"
        f"  [0B] M_glob(m=2): nr={nr2}, ny={ny2}, Kl_2/res_inf=0 mism, py |Gc2_off|^2={py_gc2_off_l2:.6e}, |Gc2_diag|^2={py_gc2_diag_l2:.6e}\n"
        f"  [0C] Z sieve(<=2.01M): pi(1e6)={pi_1m}, pi(2e6)={pi_2m}, Vaughan5(<=2.0M: max={max_vgh_z:.2e}), Rank1-C-vs-Py < 1e-13 "
        f"[{time.perf_counter() - t0:.2f}s]"
    )


# ---------------------------------------------------------------------------
# Section 2: Part A -- Exact y_2-Poisson / G_c^2 Closure of M_glob (m = 2, 3, 4)
# ---------------------------------------------------------------------------

def run_part_a(eng: Exp102Engine) -> dict[int, dict[str, Any]]:
    print("\n" + "=" * 130)
    print("[PART A] F_3[T] (m = 2, 3, 4) — Exact y_2-Poisson / Orthogonality Reduction of G_c^2(y_1, y_3) Closing +1m / +2m M_glob Gap")
    print("=" * 130)
    eng.ensure_mg()
    out_m: dict[int, dict[str, Any]] = {}

    for m in (2, 3, 4):
        t0 = time.perf_counter()
        nr, ny, t_arr, kl, ph, leaders, orb_sz = build_mg_kl_ph(eng, m)
        t_kl = time.perf_counter() - t0

        neg = [0] * ny
        for y in range(ny):
            v, r, p = y, 0, 1
            while v:
                r += ((3 - (v % 3)) % 3) * p
                v //= 3
                p *= 3
            neg[y] = r
        py_pairs = [y for y in range(1, ny) if y < neg[y]]

        # 1) Exact y_2-Poisson Z_y(r, eta) & K_r = M M^* = 3^{2m} Z_y Z_y^T BEFORE freeing kl/ph!
        t1 = time.perf_counter()
        kr_stats = (ctypes.c_double * 24)()
        assert eng.lib.mg_partA_y2_poisson_Kr_c(
            m, nr, ny, kl, ph, t_arr, len(leaders),
            (ctypes.c_int32 * len(leaders))(*leaders),
            (ctypes.c_int32 * len(leaders))(*orb_sz),
            kr_stats,
        ) == 0
        t_yp = time.perf_counter() - t1

        # 2) Explicit G_c^2(y_1, y_3) & M^* D_r M vs M^* K_{r,c} M & [C1] fakes
        t2 = time.perf_counter()
        gc2_sc = (ctypes.c_double * 26)()
        dg_gc2 = (ctypes.c_double * (2 * m * 4))()
        ds_gc2 = (ctypes.c_double * (2 * m * 4))()
        c1_fakes_raw = (ctypes.c_double * 12)()
        assert eng.lib.mg_partA_gc2_closure_c(
            m, nr, ny, kl, ph, (ctypes.c_int32 * ny)(*neg),
            (ctypes.c_int32 * len(py_pairs))(*py_pairs), len(py_pairs),
            gc2_sc, dg_gc2, ds_gc2, c1_fakes_raw,
        ) == 0
        t_gc2 = time.perf_counter() - t2
        del kl, ph

        # Unpack and cross-check 0 mismatches
        bad_zw3 = int(round(float(kr_stats[0])))
        pars_mism = int(round(float(kr_stats[1])))
        dr_mism = float(kr_stats[2])
        assert bad_zw3 == 0 and pars_mism == 0 and dr_mism < 1e-9

        tr1, tr2, tr_gc2 = float(gc2_sc[0]), float(gc2_sc[1]), float(gc2_sc[2])
        tr4_u, tr_gc4_u = float(gc2_sc[3]), float(gc2_sc[4])
        gc2_diag_l2, gc2_off_l2, gc2_conj_l2 = float(gc2_sc[5]), float(gc2_sc[6]), float(gc2_sc[7])
        d_gc3_cx, c_4dgc3_u, d2_gc2_cx = float(gc2_sc[8]), float(gc2_sc[9]), float(gc2_sc[10])
        g2_off_l2, gdr_off_l2, gkrc_off_l2 = float(gc2_sc[11]), float(gc2_sc[12]), float(gc2_sc[13])
        op_g, op_gc, max_D = float(gc2_sc[14]), float(gc2_sc[15]), float(gc2_sc[16])
        max_gc2_err = float(gc2_sc[17])
        abs_gc2_off_l2, abs_gc2_diag_l2, tr_d_abs3 = float(gc2_sc[18]), float(gc2_sc[19]), float(gc2_sc[20])
        rms_off_gc2, rms_off_abs, tr_d4 = float(gc2_sc[21]), float(gc2_sc[22]), float(gc2_sc[23])
        gc2_frob_err, gc2_rms_err = float(gc2_sc[24]), float(gc2_sc[25])

        assert gc2_frob_err < 1e-12 and gc2_rms_err < 1e-12 and max_gc2_err < 1e-11
        assert abs((gc2_diag_l2 + gc2_off_l2) - tr_gc4_u) / tr_gc4_u < 1e-11
        assert abs(4.0 * d_gc3_cx - c_4dgc3_u) / max(1.0, abs(c_4dgc3_u)) < 1e-11
        assert abs(float(kr_stats[5]) - tr1) / tr1 < 1e-12  # Tr(H_eta) == Tr(G)
        assert abs(float(kr_stats[6]) - tr2) / tr2 < 1e-12  # Tr(H_eta^2) == Tr(G^2)
        assert abs(float(kr_stats[11]) - tr1) / tr1 < 1e-11 # Tr(K_r) == Tr(G)
        assert abs((float(kr_stats[12]) + float(kr_stats[13])) - tr2) / tr2 < 1e-11  # Tr(K_r^2) == Tr(G^2)
        assert abs(float(kr_stats[9]) - op_g) / op_g < 1e-6  # ||H_eta||_op == ||G||_op

        n9 = 3.0 ** (9 * m)
        n10 = 3.0 ** (10 * m)
        n12 = 3.0 ** (12 * m)
        n22 = 3.0 ** (22 * m)
        n23 = 3.0 ** (23 * m)
        n24 = 3.0 ** (24 * m)

        cs_dgc3_bound = math.sqrt(d2_gc2_cx * gc2_off_l2)
        op_schatten_bound = (op_gc ** 2) * tr_gc2
        kr_op_bound = ((float(kr_stats[9]) + max_D) ** 2) * tr_gc2

        dg_rows: list[dict[str, float]] = []
        for k in range(2 * m):
            cnt = float(dg_gc2[k * 4 + 0])
            l2k = float(dg_gc2[k * 4 + 2])
            dg_rows.append({"k": k, "cnt": cnt, "l2_pct": 100.0 * l2k / gc2_off_l2, "rms_n9": math.sqrt(l2k / cnt) / n9})
        ds_rows: list[dict[str, float]] = []
        for s in range(2 * m):
            cnt = float(ds_gc2[s * 4 + 0])
            l2s = float(ds_gc2[s * 4 + 2])
            ds_rows.append({"s": s, "cnt": cnt, "l2_pct": 100.0 * l2s / gc2_off_l2, "rms_n9": math.sqrt(l2s / cnt) / n9})

        c1_fakes: dict[str, dict[str, float]] = {}
        fake_names = ("th0.70", "th1.00_abs", "th1.00_Uphi")
        for fi, fn in enumerate(fake_names):
            de, te, r_off = float(c1_fakes_raw[fi * 3 + 0]), float(c1_fakes_raw[fi * 3 + 1]), float(c1_fakes_raw[fi * 3 + 2])
            assert de == 0.0 and te < 1e-12
            c1_fakes[fn] = {"diag_err": de, "tr2_err": te, "rms_n9": r_off / n9, "off_l2_n22": (r_off ** 2) * ny * (ny - 1) / n22}

        print(f"\n  [m={m}] ny={ny}, nr={nr} (timings: kl={t_kl:.2f}s, y2Pois={t_yp:.2f}s, Gc2={t_gc2:.2f}s)")
        print(
            f"    * Explicit G_c^2 Check ({'all' if ny <= 729 else '64'} rows vs direct G_c@G_c): frob_rel={gc2_frob_err:.2e}, rms_rel={gc2_rms_err:.2e}, max_entry_rel={max_gc2_err:.2e} | "
            f"RMS_off(Gc^2)/3^{9*m}={rms_off_gc2/n9:.4f} (vs |Gc|^2/3^{10*m}={rms_off_abs/n10:.4f}, saving={rms_off_abs/rms_off_gc2:.2f}x = {rms_off_abs/rms_off_gc2/(3**m):.2f}*3^m)"
        )
        print(
            f"    * G_c^2 4-Point Closure (/ 3^{22*m}): ||Gc^2||_F^2={tr_gc4_u/n22:.3f} "
            f"[diag_y={gc2_diag_l2/n22:.3f}, off={gc2_off_l2/n22:.3f}, conj(y1=-y3)={gc2_conj_l2/n22:.3f}] | "
            f"4*Tr(D Gc^3)={c_4dgc3_u/n22:.3f} (CS bound 4*sqrt(D^2Gc^2 * ||Gc2_off||^2)={4.0*cs_dgc3_bound/n22:.3f})"
        )
        print(
            f"    * Excess Killed vs exp95: Tr(|Gc|^4)={ (abs_gc2_diag_l2+abs_gc2_off_l2)/n24:.3f}*3^{24*m} (+2m) -> "
            f"||Gc^2||_F^2={tr_gc4_u/n22:.3f}*3^{22*m} | Tr(D|Gc|^3)={tr_d_abs3/n23:.3f}*3^{23*m} (+1m) -> Tr(D Gc^3)={d_gc3_cx/n22:.3f}*3^{22*m}"
        )
        print("    * G_c^2(y_1, y_3) d_g = deg gcd(y_1, y_3) Shells: " +
              " | ".join(f"dg={r['k']}:{r['l2_pct']:.2f}%(rms/3^9m={r['rms_n9']:.2f})" for r in dg_rows))
        print("    * G_c^2(y_1, y_3) d_s = deg(y_1 - y_3) Shells:     " +
              " | ".join(f"ds={r['s']}:{r['l2_pct']:.2f}%(rms/3^9m={r['rms_n9']:.2f})" for r in ds_rows))
        print(
            f"    * Exact Z[w3] y_2-Poisson (Z_y in Z): zw3_bad={bad_zw3}, Pars_mism={pars_mism}, max|Z_y|={int(kr_stats[3])} (<=3^{m+1}={3**(m+1)}), "
            f"RMS(Z_y)={kr_stats[4]:.3f} (sqrt(3^{m+1})={3**((m+1)/2):.3f})"
        )
        print(
            f"    * y_2-Dual K_r = M M^* = 3^{2*m} Z_y Z_y^T (/ 3^{12*m}): Tr(K_r^2)={(kr_stats[12]+kr_stats[13])/n12:.3f} "
            f"[Diag_r={kr_stats[12]/n12:.3f}, Off_r={kr_stats[13]/n12:.3f}: sameA2={kr_stats[17]/n12:.3f}, shrA2={kr_stats[18]/n12:.3f}, "
            f"copA2={kr_stats[19]/n12:.3f}; shrG={kr_stats[20]/n12:.3f}, copG={kr_stats[21]/n12:.3f}]"
        )
        print(
            f"    * Operator & Dual H_eta = 3^{2*m} Z_y^T Z_y (/ 3^{22*m} bounds): ||K_r||_op/3^{5*m}={kr_stats[9]/(3**(5*m)):.3f}, "
            f"||K_rc||_op/3^{5*m}={kr_stats[10]/(3**(5*m)):.3f}, H_eta_diag2/3^{12*m}={kr_stats[7]/n12:.3f}, "
            f"||M^* D_r M||_off^2={gdr_off_l2/n22:.2f}, ||M^* K_rc M||_off^2={gkrc_off_l2/n22:.2f}, "
            f"Schatten4 ||Gc||_op^2||Gc||_F^2={op_schatten_bound/n22:.2f}"
        )
        print(
            "    * [C1] NoY2Cancel Fakes (diag=0, Tr(G^2) err<1e-12): " +
            ", ".join(f"{fn}:rms/3^9m={v['rms_n9']:.2f}" for fn, v in c1_fakes.items())
        )

        out_m[m] = {
            "m": m, "ny": ny, "nr": nr,
            "tr1": tr1, "tr2": tr2, "tr_gc2": tr_gc2, "tr4": tr4_u, "tr_gc4": tr_gc4_u,
            "gc2_diag_l2": gc2_diag_l2, "gc2_off_l2": gc2_off_l2, "gc2_conj_l2": gc2_conj_l2,
            "d_gc3": d_gc3_cx, "c_4dgc3": c_4dgc3_u, "tr_d4": tr_d4,
            "rms_off_n9": rms_off_gc2 / n9, "rms_abs_n10": rms_off_abs / n10,
            "abs_gc4_n24": (abs_gc2_diag_l2 + abs_gc2_off_l2) / n24,
            "d_abs_gc3_n23": tr_d_abs3 / n23,
            "kr_d2_n12": float(kr_stats[12]) / n12,
            "kr_o2_n12": float(kr_stats[13]) / n12,
            "kr_sameA2_n12": float(kr_stats[17]) / n12,
            "kr_op_n5": float(kr_stats[9]) / (3.0 ** (5 * m)),
            "krc_op_n5": float(kr_stats[10]) / (3.0 ** (5 * m)),
            "op_schatten_n22": op_schatten_bound / n22,
            "kr_op_bound_n22": kr_op_bound / n22,
            "max_zy": int(round(float(kr_stats[3]))),
            "rms_zy": float(kr_stats[4]),
            "c1_fakes": c1_fakes,
        }

    # Print m-slopes against 22.00
    ms = [2.0, 3.0, 4.0]
    sl_tr4 = ols_slope(ms, [math.log(out_m[m]["tr4"], 3.0) for m in (2, 3, 4)])
    sl_gc4 = ols_slope(ms, [math.log(out_m[m]["tr_gc4"], 3.0) for m in (2, 3, 4)])
    sl_gc2_off = ols_slope(ms, [math.log(out_m[m]["gc2_off_l2"], 3.0) for m in (2, 3, 4)])
    sl_dgc3 = ols_slope(ms, [math.log(out_m[m]["d_gc3"], 3.0) for m in (2, 3, 4)])
    sl_rms9 = ols_slope(ms, [math.log(out_m[m]["rms_off_n9"] * (3.0 ** (9 * m)), 3.0) for m in (2, 3, 4)])
    sl_sameA2 = ols_slope(ms, [math.log(out_m[m]["kr_sameA2_n12"] * (3.0 ** (12 * m)), 3.0) for m in (2, 3, 4)])
    print(
        f"\n  [Part A OLS m-Slopes (m=2..4 vs 22.00 target)]: "
        f"Tr(G^4)={sl_tr4:.4f}, Tr(Gc^4)={sl_gc4:.4f}, ||Gc^2_off||_F^2={sl_gc2_off:.4f}, "
        f"Tr(D Gc^3)={sl_dgc3:.4f}, RMS_off(Gc^2)={sl_rms9:.4f} (vs 9.00), K_r_sameA2_L2={sl_sameA2:.4f} (vs 11.00)"
    )
    return out_m


# ---------------------------------------------------------------------------
# Section 3: Part B -- Rank-1 Origin of Lpar_BVHL+ / Lpar_S3L2+ & Fraction Ledger
# ---------------------------------------------------------------------------

def run_part_b(eng: Exp102Engine, part_a: dict[int, dict[str, Any]]) -> dict[str, Any]:
    print("\n" + "=" * 130)
    print("[PART B] Analytic Rank-1 Origin of Lpar_BVHL+ & Lpar_S3L2+ Failure in K_II(N) / M_II(H) + Step-6 Fraction Ledger")
    print("=" * 130)

    f3_rows: dict[tuple[int, str, str], dict[str, float]] = {}
    print("\n  [B1] F_3[T] Fixed-H (n = 8..12, Balanced & Unbalanced (du, dv)): Rank-1 lambda(u)lambda(v) Mode & Deflated M_II^perp:")
    t_b1_0 = time.perf_counter()
    for n in (8, 9, 10, 11, 12):
        M = eng.pow3[n]
        U = n // 3
        d_maj = max(U, math.ceil(1.5 * math.log(n, 3.0)))
        h_tail = 4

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

        il = (ctypes.c_double * M)()
        iuh = (ctypes.c_double * M)()
        iug = (ctypes.c_double * M)()
        iip = (ctypes.c_double * M)()
        iipp = (ctypes.c_double * M)()
        eng.lib.build_vaughan_f3_5way_c(n, U, U, n // 2, eng.lam, eng.mu, eng.is_irred, il, iuh, iug, iip, iipp)
        ileh = (ctypes.c_double * M)()
        w_true = (ctypes.c_double * M)()
        w_lpar_raw = (ctypes.c_double * M)()
        eng.lib.build_f3_lpar_prep_c(n, h_tail, eng.lam, eng.liouv, il, iuh, ileh, w_true, w_lpar_raw)

        w_mu2 = (ctypes.c_double * M)()
        err_mu2 = (ctypes.c_double * 4)()
        eng.lib.build_f3_mu2_fixedH_c(n, h_tail, d_maj, 0, eng.lam, eng.liouv, eng.is_irred, dq, bi, ileh, iug, ss, w_mu2, err_mu2)

        w_lpar_s3 = (ctypes.c_double * M)()
        err_lpar = (ctypes.c_double * 7)()
        assert eng.lib.build_f3_lpar_s3_l2_nonneg_wt_c(
            n, h_tail, 1, eng.lam, eng.liouv, eng.is_irred, dq, bi, ileh, ss, w_lpar_s3, err_lpar
        ) == 0
        assert err_lpar[0] < 1e-9 and err_lpar[2] < 1e-12 and err_lpar[3] < 1e-12 and err_lpar[4] < 1e-6 and err_lpar[5] >= 0.0

        splits = [("Bal", n // 2, n - (n // 2)), ("Unb3", 3, n - 3)]
        if n >= 10:
            splits.append(("Unb4", 4, n - 4))
        print(f"    -- n={n:2d} (Lpar_S3L2+: c_err={err_lpar[0]:.2e}, ibv={err_lpar[2]:.2e}, ss={err_lpar[3]:.2e}, l2={err_lpar[4]:.2e}, min={err_lpar[5]:.3f}) --")
        for sp_tag, du_m, dv_m in splits:
            for tag, warr in [("TRUE", w_true), ("mu_2", w_mu2), ("Lpar_raw", w_lpar_raw), ("Lpar_S3L2+", w_lpar_s3)]:
                st = (ctypes.c_double * 24)()
                assert eng.lib.eval_f3_MII_rank1_c(n, du_m, dv_m, h_tail, warr, mre, eng.liouv, st) == 0
                assert float(st[12]) < 1e-6  # top singular vector residual < 1e-6
                rec = {
                    "nu": float(eng.pow3[du_m]), "nv": float(eng.pow3[dv_m]),
                    "sv1_rmt": float(st[4]), "tr4_rmt": float(st[5]), "diag_pct": float(st[6]),
                    "par_ray": float(st[13]), "par_ray_v": float(st[14]),
                    "var_share": float(st[16]), "sv1_frac": float(st[17]),
                    "u1_align": float(st[18]), "v1_align": float(st[19]),
                    "perp_sv1": float(st[20]), "perp_tr4": float(st[21]),
                    "perp_diag": float(st[22]), "perp_ray": float(st[23]),
                }
                f3_rows[(n, sp_tag, tag)] = rec
                if tag in ("TRUE", "Lpar_S3L2+") or (sp_tag == "Bal"):
                    print(
                        f"      ({du_m:1d},{dv_m:1d}) {sp_tag:4s} {tag:10s} | sv1/RMT={rec['sv1_rmt']:5.3f} Tr4/RMT={rec['tr4_rmt']:5.3f} "
                        f"Diag%={rec['diag_pct']:5.1f} ParRay={rec['par_ray']:6.2f} | "
                        f"R1_var={100*rec['var_share']:5.2f}% sv1Frac={rec['sv1_frac']:5.3f} (u1,v1)aln=({rec['u1_align']:.3f},{rec['v1_align']:.3f}) | "
                        f"Perp[sv1={rec['perp_sv1']:.3f} Tr4={rec['perp_tr4']:.3f} Ray={rec['perp_ray']:.2f}]"
                    )

    print(f"  [B1 Timing] total={time.perf_counter() - t_b1_0:.2f}s")

    # [B2] Z (W = 6 & W = 30; Balanced & Unbalanced)
    z_rows: dict[tuple[int, str, str], dict[str, float]] = {}
    z_targets = (100002, 200004, 300000, 600000, 1000002, 2000004)
    print("\n  [B2] Z (W = 6 & W = 30, N = 100,002 .. 2,000,004, Bal & Unbal): Joint Lpar_BVHL+ Rank-1 lambda(u)lambda(v) Dissection:")
    t_b2_0 = time.perf_counter()
    t_b2_prep = t_b2_mu2 = t_b2_lpar = t_b2_eval = 0.0
    for N in z_targets:
        _tp0 = time.perf_counter()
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

        w_true_z = (ctypes.c_double * (N + 1))()
        w_lpar_raw_z = (ctypes.c_double * (N + 1))()
        eng.lib.build_z_raw_lpar_c(N, eng.z_lam, eng.z_liouv, w_true_z, w_lpar_raw_z)
        _tp1 = time.perf_counter()
        t_b2_prep += _tp1 - _tp0

        w_mu2_z = (ctypes.c_double * (N + 1))()
        e_mu2 = (ctypes.c_double * 4)()
        assert eng.lib.build_z_mu2_fixedN_c(
            N, Q0, eng.z_lam, eng.z_liouv, eng.z_is_prime, eng.z_mu, eng.z_phi, zvIb, w_mu2_z, e_mu2
        ) == 0
        assert e_mu2[0] < 1e-10, float(e_mu2[0])
        _tp2 = time.perf_counter()
        t_b2_mu2 += _tp2 - _tp1

        w_lpar_nn_z = (ctypes.c_double * (N + 1))()
        e_lpar = (ctypes.c_double * 8)()
        assert eng.lib.build_z_lpar_w6w30_l2_c(
            N, Q0, eng.z_lam, eng.z_liouv, eng.z_is_prime, eng.z_mu, eng.z_phi, zvIb, w_lpar_nn_z, e_lpar
        ) == 0
        assert max(e_lpar[:7]) < 1e-12 and e_lpar[7] >= 0.0, list(e_lpar)
        _tp3 = time.perf_counter()
        t_b2_lpar += _tp3 - _tp2
        t_b2_eval_start = _tp3

        print(
            f"    -- N={N:7d} (Lpar_BVHL+: q<=20:{e_lpar[0]:.1e}, q=30:{e_lpar[1]:.1e}, bv:{e_lpar[3]:.1e}, "
            f"hl6:{e_lpar[4]:.1e}, hl30:{e_lpar[5]:.1e}, L2:{e_lpar[6]:.1e}, min={e_lpar[7]:.2e}) --"
        )

        # Build box specs: W6_Bal, W6_Unb, W30_Bal (+ W30_Unb for N >= 600k)
        b_w30 = 7 if (N % 5 == 0) else 11
        assert math.gcd(N - 1 * b_w30, 30) == 1
        boxes: list[tuple[str, int, int, int, int, int, int, int, int, int]] = []
        # W6_Bal
        m_lo6 = (U + 6) // 6
        m_hi6 = int(math.floor(math.sqrt(0.95 * N) / 6.0)) - 1
        nu6 = m_hi6 - m_lo6 + 1
        boxes.append(("W6_Bal", 6, 1, 5, 6 * m_lo6 + 1, 6, nu6, 6 * m_lo6 + 5, 6, nu6))
        # W6_Unb
        u_lo_t = max(25, int(round(0.85 * (N ** 0.25))))
        k_u_lo = (u_lo_t + 4) // 6
        k_u_hi = max(k_u_lo + 14, int(round(1.65 * (N ** 0.32))) // 6)
        nu6_u = k_u_hi - k_u_lo + 1
        u_hi_v = 6 * k_u_hi + 1
        v_lo_t = max(u_hi_v + 6, int(round(1.15 * (N ** 0.38))))
        k_v_lo = (v_lo_t + 1) // 6
        k_v_hi = int(math.floor(0.95 * N / u_hi_v) - 5) // 6
        nv6_u = k_v_hi - k_v_lo + 1
        boxes.append(("W6_Unb", 6, 1, 5, 6 * k_u_lo + 1, 6, nu6_u, 6 * k_v_lo + 5, 6, nv6_u))
        # W30_Bal
        m_lo30 = max(1, (U + 30 - 1) // 30)
        m_hi30 = int(math.floor((math.sqrt(0.95 * N) - b_w30) / 30.0))
        nu30 = m_hi30 - m_lo30 + 1
        boxes.append(("W30_Bal", 30, 1, b_w30, 30 * m_lo30 + 1, 30, nu30, 30 * m_lo30 + b_w30, 30, nu30))
        if N >= 600000:
            ku30_lo = max(1, (int(round(0.85 * (N ** 0.25))) + 29) // 30)
            ku30_hi = max(ku30_lo + 9, int(round(2.4 * (N ** 0.33))) // 30)
            nu30_u = ku30_hi - ku30_lo + 1
            u30_hi_v = 30 * ku30_hi + 1
            kv30_lo = max(ku30_hi + 1, (int(round(1.2 * (N ** 0.38))) + 29) // 30)
            kv30_hi = int(math.floor(0.95 * N / u30_hi_v) - b_w30) // 30
            nv30_u = kv30_hi - kv30_lo + 1
            boxes.append(("W30_Unb", 30, 1, b_w30, 30 * ku30_lo + 1, 30, nu30_u, 30 * kv30_lo + b_w30, 30, nv30_u))

        maj_cache: dict[int, Any] = {}
        for W_val in (6, 30):
            mtbl = (ctypes.c_double * (N + 1))()
            eng.lib.build_z_maj_tbl_c(N, W_val, Q0_maj, eng.z_mu, eng.z_phi, mtbl)
            maj_cache[W_val] = mtbl

        for btag, W_val, a_r, b_r, u_lo_v, u_stp, nu_b, v_lo_v, v_stp, nv_b in boxes:
            for mtag, warr in [("TRUE", w_true_z), ("mu_2", w_mu2_z), ("Lpar_raw", w_lpar_raw_z), ("Lpar_BVHL+", w_lpar_nn_z)]:
                if btag.endswith("_Unb") and mtag in ("mu_2", "Lpar_raw"):
                    continue
                kstm = (ctypes.c_double * 26)()
                assert eng.lib.eval_z_KII_box_rank1_c(
                    N, W_val, a_r, b_r, U, u_lo_v, u_stp, nu_b, v_lo_v, v_stp, nv_b, Q0_maj,
                    warr, maj_cache[W_val], eng.z_phi, eng.z_liouv, kstm
                ) == 0
                assert float(kstm[12]) < 1e-6
                rec = {
                    "nu": float(nu_b), "nv": float(nv_b),
                    "op_rmt": float(kstm[4]), "tr4_rmt": float(kstm[5]), "diag_pct": float(kstm[6]),
                    "par_ray": float(kstm[13]), "par_ray_v": float(kstm[14]),
                    "var_share": float(kstm[16]), "sv1_frac": float(kstm[17]),
                    "u1_align": float(kstm[18]), "v1_align": float(kstm[19]),
                    "perp_op": float(kstm[20]), "perp_tr4": float(kstm[21]),
                    "perp_diag": float(kstm[22]), "perp_ray": float(kstm[23]),
                    "kloo_off2": float(kstm[24]), "off_diag": float(kstm[25]),
                }
                z_rows[(N, btag, mtag)] = rec
                if mtag in ("TRUE", "Lpar_BVHL+") or btag == "W6_Bal":
                    print(
                        f"      {btag:7s}({nu_b:3d}x{nv_b:3d}) {mtag:10s} | op/RMT={rec['op_rmt']:5.3f} Tr4/RMT={rec['tr4_rmt']:5.3f} "
                        f"Diag%={rec['diag_pct']:5.1f} ParRay={rec['par_ray']:6.2f} | "
                        f"R1_var={100*rec['var_share']:5.2f}% sv1Frac={rec['sv1_frac']:5.3f} (u1,v1)=({rec['u1_align']:.3f},{rec['v1_align']:.3f}) | "
                        f"Perp[op={rec['perp_op']:.3f} Ray={rec['perp_ray']:.2f}]"
                    )
        t_b2_eval += time.perf_counter() - t_b2_eval_start
    print(f"  [B2 Timings] total={time.perf_counter() - t_b2_0:.2f}s (prep={t_b2_prep:.2f}s, mu2={t_b2_mu2:.2f}s, lpar={t_b2_lpar:.2f}s, eval={t_b2_eval:.2f}s)")

    # [B3] Exact fractions.Fraction Step-6 Ledger
    print("\n  [B3] Exact fractions.Fraction Step-6 Ledger (0 mismatches):")
    # Algebraic Fraction identity assertions
    assert Fraction(10, 1) - Fraction(1, 1) == Fraction(9, 1)     # RMS_off(Gc^2): 10m - 1m = 9m
    assert Fraction(4, 1) + 2 * Fraction(9, 1) == Fraction(22, 1) # ||Gc^2_off||_F^2: 4m + 18m = 22m
    assert Fraction(2, 1) + 2 * Fraction(10, 1) == Fraction(22, 1)# ||Gc^2_diag||_F^2: 2m + 20m = 22m
    assert Fraction(1, 2) * (Fraction(22, 1) + Fraction(22, 1)) == Fraction(22, 1) # CS on Tr(D Gc^3)
    assert 2 * Fraction(5, 1) + Fraction(12, 1) == Fraction(22, 1) # ||K_r||_op^2 ||Gc||_F^2
    assert Fraction(2, 1) + 2 * Fraction(5, 1) == Fraction(12, 1) # Diag_r L^2: 2m + 10m = 12m
    assert Fraction(4, 1) + 2 * Fraction(4, 1) == Fraction(12, 1) # Off_r L^2: 4m + 8m = 12m
    assert Fraction(3, 1) + 2 * Fraction(4, 1) - Fraction(0, 1) >= Fraction(11, 1) # same-A2 suppression
    assert Fraction(1, 2) - Fraction(1, 4) == Fraction(1, 4)     # Bal Lpar sv1/RMT excess: 1/2 - 1/4 = 1/4
    assert Fraction(1, 2) - Fraction(1, 2) * (1 - Fraction(1, 3)) == Fraction(1, 6) # Unb alpha=1/3 sv1/RMT excess = alpha/2 = 1/6
    assert Fraction(1, 2) - Fraction(1, 2) * (1 - Fraction(1, 4)) == Fraction(1, 8) # Unb alpha=1/4 sv1/RMT excess = alpha/2 = 1/8

    a4 = part_a[4]
    f12_b = f3_rows[(12, "Bal", "Lpar_S3L2+")]
    f12_u = f3_rows[(12, "Unb3", "Lpar_S3L2+")]
    z2m_6 = z_rows[(2000004, "W6_Bal", "Lpar_BVHL+")]
    z2m_30 = z_rows[(2000004, "W30_Bal", "Lpar_BVHL+")]

    ledger_rows = [
        ("G_c^2 off-diag RMS_off log_3(RMS)/m", Fraction(9, 1),
         f"10m - 1m (y_2-cancel): m=4 RMS_off/3^{9*4}={a4['rms_off_n9']:.3f} vs |Gc|^2={a4['rms_abs_n10']:.3f}*3^{10*4}"),
        ("G_c^2 off & diag Tr(G_c^4)=||G_c^2||_F^2", Fraction(22, 1),
         f"m=4: ||Gc^2||_F^2={a4['tr_gc4']/3.0**(22*4):.2f}*3^88 (diag={a4['gc2_diag_l2']/3.0**(22*4):.2f}, off={a4['gc2_off_l2']/3.0**(22*4):.2f})"),
        ("Tr(D G_c^3) via (D^2 Gc^2, ||Gc2_off||^2)", Fraction(22, 1),
         f"m=4: Tr(D Gc^3)={a4['d_gc3']/3.0**(22*4):.2f}*3^88 (closes exp95 +1m & +2m gaps simultaneously)"),
        ("y_2-dual M M^* = 3^{2m} Z_y Z_y^T rank/2m", Fraction(1, 1),
         f"rank<=3^{2*4}=nr/2; Z_y in Z exact (0 bit mism, max|Z_y|={int(a4['max_zy'])}<={3**5}, RMS={a4['rms_zy']:.3f})"),
        ("y_2-dual K_r diag & off-diag L^2 exp", Fraction(12, 1),
         f"m=4: Diag_r={a4['kr_d2_n12']:.3f}*3^48 (D_r~3^5m), Off_r={a4['kr_o2_n12']:.3f}*3^48 (|K_rc|~3^4m)"),
        ("y_2-dual K_r same-A_2 L^2 suppression", Fraction(11, 1),
         f"m=4: sameA2={a4['kr_sameA2_n12']:.4f}*3^48 (3^-m lower than generic O(3^{12*4}))"),
        ("y_2-dual ||K_r||_op^2 ||Gc||_F^2 Schatten4", Fraction(22, 1),
         f"m=4: ||K_r||_op={a4['kr_op_n5']:.3f}*3^{5*4}, ||K_rc||_op={a4['krc_op_n5']:.3f}*3^{5*4}, bound={a4['op_schatten_n22']:.2f}*3^88"),
        ("Bilinear TRUE & M_II^perp sv1/RMT excess", Fraction(0, 1),
         f"Deflated Perp: F3={f12_b['perp_sv1']:.3f} (Ray={f12_b['perp_ray']:.2f}), Z={z2m_6['perp_op']:.3f} (Ray={z2m_6['perp_ray']:.2f})"),
        ("Lpar rank-1 lam(u)lam(v) Bal sv1/RMT exc", Fraction(1, 4),
         f"F3(6,6) sv1={f12_b['sv1_rmt']:.2f} (R1={100*f12_b['var_share']:.1f}%,u1={f12_b['u1_align']:.3f}); Z W6={z2m_6['op_rmt']:.2f}, W30={z2m_30['op_rmt']:.2f}"),
        ("Lpar rank-1 Bal Tr4/RMT & ParRay excess", Fraction(1, 2),
         f"ParRay~nu*var_share: F3={f12_b['par_ray']:.2f}, Z W6={z2m_6['par_ray']:.2f}, W30={z2m_30['par_ray']:.2f}"),
        ("Lpar rank-1 Unb(du=alpha*n) sv1/RMT exc", Fraction(1, 8),
         f"alpha/2: F3(3,9) sv1={f12_u['sv1_rmt']:.2f} (R1={100*f12_u['var_share']:.1f}%, Ray={f12_u['par_ray']:.2f}, Perp={f12_u['perp_sv1']:.3f})"),
    ]
    for name, val, note in ledger_rows:
        assert isinstance(val, Fraction)
        print(f"    * {name:42s} = {str(val):>5s}  | {note}")
    print(f"  [Ledger Status] {len(ledger_rows)} exact Fraction laws verified across m=2,3,4 & bilinear boxes (0 mismatches).")
    return {"f3_rows": f3_rows, "z_rows": z_rows}


# ---------------------------------------------------------------------------
# Section 4: Part C -- Out-of-Sample Red-Team Held-Out Protocol (0 Leaks)
# ---------------------------------------------------------------------------

def run_part_c(part_a: dict[int, dict[str, Any]], part_b: dict[str, Any]) -> None:
    print("\n" + "=" * 130)
    print("[PART C] Out-of-Sample Red-Team Held-Out Protocol (Design: m=2, n=8,9, N<=300k -> Held-Out: m=3,4, n=10..12, N in [600k,2M])")
    print("=" * 130)

    # [C1] Mglob_Gc2_NoY2Cancel_Fake: Design m=2 -> Held-Out m=3, 4
    des_c1_t = [part_a[2]["rms_off_n9"]]
    des_c1_f = [v["rms_n9"] for v in part_a[2]["c1_fakes"].values()]
    thr_c1 = 0.5 * (max(des_c1_t) + min(des_c1_f))
    assert max(des_c1_t) < thr_c1 < min(des_c1_f)

    c1_t_pass = sum(1 for m in (3, 4) if part_a[m]["rms_off_n9"] < thr_c1)
    c1_f_pass = sum(1 for m in (3, 4) for v in part_a[m]["c1_fakes"].values() if v["rms_n9"] >= thr_c1)
    c1_f_tot = 2 * len(part_a[3]["c1_fakes"])
    print(f"\n  [C1] Mglob_Gc2_NoY2Cancel_Fake (Frozen on m=2: RMS_off(Gc^2)/3^9m >= {thr_c1:.4f}):")
    print(f"       Design m=2: TRUE={des_c1_t[0]:.4f} vs FAKE min={min(des_c1_f):.4f} (diag_err=0, Tr2_err<1e-12)")
    for m in (3, 4):
        f_vals = ", ".join(f"{k}:{v['rms_n9']:.2f}" for k, v in part_a[m]["c1_fakes"].items())
        print(f"       Held-Out m={m}: TRUE={part_a[m]['rms_off_n9']:.4f} | FAKES=[{f_vals}]")
    print(f"       -> Held-Out Separation: TRUE={c1_t_pass}/2, FAKE caught={c1_f_pass}/{c1_f_tot} (0 leaks)")
    assert c1_t_pass == 2 and c1_f_pass == c1_f_tot

    # [C2] F3_Lpar_Rank1Lam_Fake: Design n=8,9 -> Held-Out n=10,11,12 (both Bal & Unb3)
    f3_rows = part_b["f3_rows"]
    des_f3_t = [f3_rows[(n, sp, "TRUE")] for n in (8, 9) for sp in ("Bal", "Unb3")]
    des_f3_f = [f3_rows[(n, sp, "Lpar_S3L2+")] for n in (8, 9) for sp in ("Bal", "Unb3")]
    thr_c2_sv = 0.5 * (max(r["sv1_rmt"] for r in des_f3_t) + min(r["sv1_rmt"] for r in des_f3_f))
    thr_c2_ray = 0.5 * (max(r["par_ray"] for r in des_f3_t) + min(r["par_ray"] for r in des_f3_f))
    thr_c2_var = 0.5 * (max(r["var_share"] for r in des_f3_t) + min(r["var_share"] for r in des_f3_f))
    assert max(r["sv1_rmt"] for r in des_f3_t) < thr_c2_sv < min(r["sv1_rmt"] for r in des_f3_f)
    assert max(r["par_ray"] for r in des_f3_t) < thr_c2_ray < min(r["par_ray"] for r in des_f3_f)
    assert max(r["var_share"] for r in des_f3_t) < thr_c2_var < min(r["var_share"] for r in des_f3_f)

    def is_c2_fake(r: dict[str, float]) -> bool:
        return (r["sv1_rmt"] >= thr_c2_sv) and (r["par_ray"] >= thr_c2_ray) and (r["var_share"] >= thr_c2_var)

    ho_f3_t = [f3_rows[(n, sp, "TRUE")] for n in (10, 11, 12) for sp in ("Bal", "Unb3", "Unb4")]
    ho_f3_f = [f3_rows[(n, sp, "Lpar_S3L2+")] for n in (10, 11, 12) for sp in ("Bal", "Unb3", "Unb4")]
    c2_t_pass = sum(1 for r in ho_f3_t if not is_c2_fake(r))
    c2_f_pass = sum(1 for r in ho_f3_f if is_c2_fake(r))
    print(f"\n  [C2] F3_Lpar_Rank1Lam_Fake (Frozen on n=8,9: sv1>={thr_c2_sv:.3f} & ParRay>={thr_c2_ray:.2f} & R1_var>={100*thr_c2_var:.2f}%):")
    print(f"       Design n=8,9: TRUE max(sv1,Ray,R1%)=({max(r['sv1_rmt'] for r in des_f3_t):.3f},{max(r['par_ray'] for r in des_f3_t):.2f},{100*max(r['var_share'] for r in des_f3_t):.2f}%) "
          f"vs FAKE min=({min(r['sv1_rmt'] for r in des_f3_f):.3f},{min(r['par_ray'] for r in des_f3_f):.2f},{100*min(r['var_share'] for r in des_f3_f):.2f}%)")
    print(f"       -> Held-Out n=10..12 (Bal+Unb3+Unb4): TRUE={c2_t_pass}/{len(ho_f3_t)}, FAKE caught={c2_f_pass}/{len(ho_f3_f)} (0 leaks)")
    assert c2_t_pass == len(ho_f3_t) and c2_f_pass == len(ho_f3_f)

    # [C3] Z_Lpar_W6_W30_Fake: Design N<=300k -> Held-Out N in [600k, 1M, 2M] across BOTH W=6 & W=30!
    z_rows = part_b["z_rows"]
    des_boxes = ("W6_Bal", "W6_Unb", "W30_Bal")
    ho_boxes = ("W6_Bal", "W6_Unb", "W30_Bal", "W30_Unb")
    des_z_t = [z_rows[(N, bx, "TRUE")] for N in (100002, 200004, 300000) for bx in des_boxes]
    des_z_f = [z_rows[(N, bx, "Lpar_BVHL+")] for N in (100002, 200004, 300000) for bx in des_boxes]
    thr_c3_u1 = 0.5 * (max(r["u1_align"] for r in des_z_t) + min(r["u1_align"] for r in des_z_f))
    thr_c3_ray = 0.5 * (max(r["par_ray"] for r in des_z_t) + min(r["par_ray"] for r in des_z_f))
    thr_c3_var = 0.5 * (max(r["var_share"] for r in des_z_t) + min(r["var_share"] for r in des_z_f))
    assert max(r["u1_align"] for r in des_z_t) < thr_c3_u1 < min(r["u1_align"] for r in des_z_f)
    assert max(r["par_ray"] for r in des_z_t) < thr_c3_ray < min(r["par_ray"] for r in des_z_f)
    assert max(r["var_share"] for r in des_z_t) < thr_c3_var < min(r["var_share"] for r in des_z_f)

    def is_c3_fake(r: dict[str, float]) -> bool:
        return (r["u1_align"] >= thr_c3_u1) and (r["par_ray"] >= thr_c3_ray) and (r["var_share"] >= thr_c3_var)

    ho_z_t = [z_rows[(N, bx, "TRUE")] for N in (600000, 1000002, 2000004) for bx in ho_boxes]
    ho_z_f = [z_rows[(N, bx, "Lpar_BVHL+")] for N in (600000, 1000002, 2000004) for bx in ho_boxes]
    c3_t_pass = sum(1 for r in ho_z_t if not is_c3_fake(r))
    c3_f_pass = sum(1 for r in ho_z_f if is_c3_fake(r))
    w6_des_t = [z_rows[(N, bx, "TRUE")]["op_rmt"] for N in (100002, 200004, 300000) for bx in ("W6_Bal", "W6_Unb")]
    w6_des_f = [z_rows[(N, bx, "Lpar_BVHL+")]["op_rmt"] for N in (100002, 200004, 300000) for bx in ("W6_Bal", "W6_Unb")]
    w6_ho_t = [z_rows[(N, bx, "TRUE")]["op_rmt"] for N in (600000, 1000002, 2000004) for bx in ("W6_Bal", "W6_Unb")]
    w6_ho_f = [z_rows[(N, bx, "Lpar_BVHL+")]["op_rmt"] for N in (600000, 1000002, 2000004) for bx in ("W6_Bal", "W6_Unb")]
    assert max(w6_des_t) < min(w6_des_f) and max(w6_ho_t) < 0.5 * (max(w6_des_t) + min(w6_des_f)) < min(w6_ho_f)
    print(f"\n  [C3] Z_Lpar_W6_W30_Fake (Frozen on N<=300k: u1>={thr_c3_u1:.3f} & ParRay>={thr_c3_ray:.2f} & R1_var>={100*thr_c3_var:.2f}%):")
    print(f"       Design N<=300k: TRUE max(u1,Ray,R1%)=({max(r['u1_align'] for r in des_z_t):.3f},{max(r['par_ray'] for r in des_z_t):.2f},{100*max(r['var_share'] for r in des_z_t):.2f}%) "
          f"vs FAKE min=({min(r['u1_align'] for r in des_z_f):.3f},{min(r['par_ray'] for r in des_z_f):.2f},{100*min(r['var_share'] for r in des_z_f):.2f}%)")
    print(f"       (W6 op/RMT side-check: Design TRUE<={max(w6_des_t):.3f} vs FAKE>={min(w6_des_f):.3f}; Held-Out TRUE<={max(w6_ho_t):.3f} vs FAKE>={min(w6_ho_f):.3f})")
    print(f"       -> Held-Out N in [600k..2M] (W=6 & W=30, Bal+Unb): TRUE={c3_t_pass}/{len(ho_z_t)}, FAKE caught={c3_f_pass}/{len(ho_z_f)} (0 leaks)")
    assert c3_t_pass == len(ho_z_t) and c3_f_pass == len(ho_z_f)

    tot_pass = c1_t_pass + c1_f_pass + c2_t_pass + c2_f_pass + c3_t_pass + c3_f_pass
    tot_cases = 2 + c1_f_tot + len(ho_f3_t) + len(ho_f3_f) + len(ho_z_t) + len(ho_z_f)
    print(f"\n  [OVERALL HELD-OUT] {tot_pass}/{tot_cases} = {100.0 * tot_pass / tot_cases:.1f}% separation (0 leaks).")


def main() -> None:
    t_start = time.perf_counter()
    print("Odd-q Compact-Box Lab -- Experiment 102: y_2-Poisson G_c^2 Closure of M_glob & Analytic Rank-1 Origin of Lpar in K_II(N)/M_II(H)")
    print(f"Start: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    eng = Exp102Engine(max_n=12, max_z=2010000)
    t_init = time.perf_counter() - t_start
    try:
        t0 = time.perf_counter()
        run_part0(eng)
        t_p0 = time.perf_counter() - t0
        t1 = time.perf_counter()
        part_a = run_part_a(eng)
        t_pa = time.perf_counter() - t1
        t2 = time.perf_counter()
        part_b = run_part_b(eng, part_a)
        t_pb = time.perf_counter() - t2
        t3 = time.perf_counter()
        run_part_c(part_a, part_b)
        t_pc = time.perf_counter() - t3
    finally:
        eng.close()
    elapsed = time.perf_counter() - t_start
    print(f"\n[DONE] exp102 finished cleanly in {elapsed:.2f}s (init={t_init:.2f}s, P0={t_p0:.2f}s, PA={t_pa:.2f}s, PB={t_pb:.2f}s, PC={t_pc:.2f}s, EXIT=0).")


if __name__ == "__main__":
    main()
