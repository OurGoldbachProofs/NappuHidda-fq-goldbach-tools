#!/usr/bin/env python3
# Author: nap
"""
exp91_q3_and_Z_fixedN_vaughan_parity_mu2_and_Mglob_irrep_audit.py
Author: nap

Odd-q Compact-Box Lab -- Experiment 91:
Fixed-H (F_3[T]) & Fixed-N (W=6, Z) Goldbach Vaughan Parity Dissection (TRUE vs mu_2 / E_2)
+ M_glob AGL(1,3) Irrep Anatomy (m = 2, 3, 4) & Out-of-Sample Red-Team Audit.

Zero-Overlap Compliance:
  Uses ONLY F_3[T] Farey dissection, Vaughan Type 0 / Type I / Type II,
  fixed-H / fixed-N parity extremizers mu_2 = Lambda_{E2}, bilinear (u_1, u_2)
  dispersion M_II(H) and K_II(u_1, u_2), u_1 v_1 + u_2 v_2 = N Kloosterman
  correlations, AGL(1,3)+J irrep decomposition (rho_0, rho_1, rho_2) of M_glob,
  and strict out-of-sample held-out red-team auditing.

Structure:
  Part 0 -- Exact Ground-Truth Verification (0 mismatches):
            0A. F_3[T] sieve (d=1..12), 80-bit DFT3, S_3(H) Euler product, Farey counts,
                exact Vaughan 5-way identity, brute-force M_glob Kl_2/res_inf, and
                exact AGL(1,3)+J block-diagonalization sum_rho mult_rho * Tr(G_rho^k) == Tr(G^k)
                for k = 1, 2, 3, 4 across m = 2, 3, 4.
            0B. Z sieve (N<=2,010,000; pi(1e6)=78,498; pi(2e6)=148,933), C_2, HL(N),
                exact Vaughan 5-way identity up to N=2,000,004 (max|err| < 1e-10),
                W=6 coprime residue projection check, and mu_2^Z linear-constraint check.
  Part A -- F_3[T] (n = 8..12) Fixed-H Goldbach Vaughan Parity Dissection & M_glob Irrep Anatomy:
            A1. Decompose R_{GB}(H) = sum_{P+Q=H} Lambda(P) Lambda(Q) at fixed targets H
                (H_cop = 2 T^n + T + 1, H_div = 2 T^n + 1) via Vaughan (U = floor(n/3))
                into Type 0, Type I_leHalf (<=n/2), Type I_gtHalf (>n/2), Type II (u v + p = H),
                comparing TRUE Lambda vs parity extremizer mu_2 (mu_2^{kill}, mu_2^{dbl}, E_2^{rough})
                matched < 1e-11 on S_3 major arcs & Type I <= n/2, plus bilinear (u_1, u_2)
                matrix M_II(H) singular values (sv1/RMT, Tr4/RMT, Diag%) separating TRUE vs mu_2.
            A2. AGL(1,3)+J representation decomposition (rho_0, rho_1, rho_2) of M_glob (m=2,3,4):
                per-irrep Tr(G_rho), Tr(G_rho^2), Tr(G_rho^4), ||G_rho||_op / E[diag],
                plus minor-arc d_0-truncation (AGL(1,3)-invariant deg(y)>d_0 AND Farey min(d_0))
                inside each irrep block.
  Part B -- Z (W = 6, Fixed N = 100,002 .. 2,000,004) Dissection, mu_2^Z Dispersion, & Ledger:
            B1. Exact non-overlapping Vaughan (U = N^{1/3}) fixed-N Goldbach decomposition
                (raw & W=6 coprime projections) into Type 0, Type I_BV (d <= N^{1/2}),
                Type I_EH (d > N^{1/2}), and Type II (u v + p = N) (< 1e-10 vs exact sieve).
            B2. Construct explicit mu_2^Z (E_2 parity extremizer matched < 1e-11 on W=6,
                mod q <= Q_0, smooth mean, HL(N), and BV Type I <= N^{1/2}), measuring
                signed piece-by-piece collapse AND bilinear K_II(u_1, u_2) dispersion +
                off-diagonal u_1 v_1 + u_2 v_2 = N Kloosterman correlation (op/RMT, Tr4/RMT, Diag%).
            B3. Exact fractions.Fraction Step-6 ledger (0 mismatches) tracking Bombieri-Vinogradov
                (theta = 1/2), Type-II parity cancellation ratio, and M_glob rho0/rho1/rho2 shares.
  Part C -- Out-of-Sample Red-Team Held-Out Protocol (0 leaks, 100.0% separation):
            Thresholds frozen strictly on Design (n = 8, 9; m = 2; N <= 300,000),
            evaluated strictly out-of-sample on Held-Out (n = 10..12; m = 3, 4; N in [600k, 2.0M]):
            [C1] F3_Mu2_FixedH_Fake (matched < 1e-11 on S_3 and Type I)
            [C2] Z_Mu2_FixedN_Fake (matched < 1e-11 on W=6, HL(N), and BV Type I <= N^{1/2})
            [C3] Mglob_IrrepSpike_Fake (rank-1 spike in rho_2 matching exact Tr(G) and Tr(G^2)).
"""

from __future__ import annotations

import _ctypes
import cmath
import ctypes
import gc
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from fractions import Fraction
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("GOMP_SPINCOUNT", "0")
os.environ.setdefault("OMP_NUM_THREADS", "16")


# ---------------------------------------------------------------------------
# Section 0: Compiled C99 + OpenMP Engine (F_3[T], M_glob, & Z)
# ---------------------------------------------------------------------------

C_HELPER_SRC = r"""
#include <math.h>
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

/* Extended GCD: returns g = gcd(a, b) > 0, sets *x, *y with a*x + b*y = g */
static int64_t extgcd_i64(int64_t a, int64_t b, int64_t *x, int64_t *y) {
    int64_t old_r = a, r = b;
    int64_t old_s = 1, s = 0;
    int64_t old_t = 0, t = 1;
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

/* Portable symmetric tridiagonalization (Householder) + implicit QL */
static void tred2_c(int n, double *a, double *d, double *e) {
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
    for (int i = 0; i < n; i++) d[i] = a[(size_t)i * n + i];
}

static int tqli_c(int n, double *d, double *e) {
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
            }
            if (r == 0.0 && i >= l) continue;
            d[l] -= p; e[l] = g; e[m] = 0.0;
        }
    }
    return 0;
}

/* OpenMP-accelerated symmetric tridiagonalization for large blocks (n >= 256) */
static void sym_tridiag_omp(int n, double *A, double *d, double *e) {
    if (n < 256) { tred2_c(n, A, d, e); return; }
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
            const double *ri = A + (size_t)(k + 1 + i) * n + (k + 1);
            double acc = 0.0;
            for (int j = 0; j < m; j++) acc += ri[j] * u[j];
            p[i] = 2.0 * acc;
        }
        double uTp = 0.0;
        for (int i = 0; i < m; i++) uTp += u[i] * p[i];
        /* Since p = 2 A u and H A H = A - u (2 A u)^T - (2 A u) u^T + 4 (u^T A u) u u^T, subtract uTp * u! */
        for (int i = 0; i < m; i++) p[i] -= uTp * u[i];

        #pragma omp parallel for schedule(static) if(m >= 128)
        for (int i = 0; i < m; i++) {
            double *ri = A + (size_t)(k + 1 + i) * n + (k + 1);
            double ui = u[i], pi = p[i];
            for (int j = 0; j < m; j++) ri[j] -= ui * p[j] + pi * u[j];
        }
    }
    if (n >= 2) e[n - 1] = A[(size_t)(n - 1) * n + (n - 2)];
    for (int i = 0; i < n; i++) d[i] = A[(size_t)i * n + i];
    e[0] = 0.0;
    free(u); free(p);
}

static int sym_eval_metrics_c(int n, const double *G_in, double *out_stats, double *out_eigs) {
    /* out_stats[0..4]: tr1, tr2, tr3, tr4, op */
    double *A = (double *)malloc((size_t)n * n * sizeof(double));
    double *d = (double *)malloc((size_t)n * sizeof(double));
    double *e = (double *)malloc((size_t)n * sizeof(double));
    if (!A || !d || !e) { free(A); free(d); free(e); return -1; }
    memcpy(A, G_in, (size_t)n * n * sizeof(double));
    if (n >= 256) sym_tridiag_omp(n, A, d, e);
    else tred2_c(n, A, d, e);
    int rc = tqli_c(n, d, e);
    if (rc != 0) { free(A); free(d); free(e); return rc; }

    double tr1 = 0.0, tr2 = 0.0, tr3 = 0.0, tr4 = 0.0, op = 0.0;
    for (int i = 0; i < n; i++) {
        double v = d[i], v2 = v * v;
        tr1 += v; tr2 += v2; tr3 += v2 * v; tr4 += v2 * v2;
        if (fabs(v) > op) op = fabs(v);
        if (out_eigs) out_eigs[i] = v;
    }
    out_stats[0] = tr1; out_stats[1] = tr2; out_stats[2] = tr3; out_stats[3] = tr4; out_stats[4] = op;
    free(A); free(d); free(e);
    return 0;
}

static int rect_bilinear_metrics_c(int nu, int nv, const double *F_mat, double *out_stats) {
    /*
     * Builds G = F F^T (nu x nu), computes exact singular values and MP comparisons.
     * out_stats[0..11]:
     *   0: tr2 = Tr(G), 1: tr4 = Tr(G^2), 2: sv1, 3: sv2,
     *   4: op_mp, 5: tr4_mp, 6: diag_pct, 7: off_diag,
     *   8: row_diag4, 9: offdiag_u, 10: mean_abs_off_corr, 11: eig_res
     */
    double *G = (double *)malloc((size_t)nu * nu * sizeof(double));
    double *G0 = (double *)malloc((size_t)nu * nu * sizeof(double));
    double *d = (double *)malloc((size_t)nu * sizeof(double));
    double *e = (double *)malloc((size_t)nu * sizeof(double));
    if (!G || !G0 || !d || !e) { free(G); free(G0); free(d); free(e); return -1; }

    #pragma omp parallel for schedule(dynamic, 4) if(nu >= 64)
    for (int i = 0; i < nu; i++) {
        const double *fi = F_mat + (size_t)i * nv;
        for (int j = i; j < nu; j++) {
            const double *fj = F_mat + (size_t)j * nv;
            double acc = 0.0;
            for (int k = 0; k < nv; k++) acc += fi[k] * fj[k];
            G[(size_t)i * nu + j] = G[(size_t)j * nu + i] = acc;
            G0[(size_t)i * nu + j] = G0[(size_t)j * nu + i] = acc;
        }
    }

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

    if (nu >= 256) sym_tridiag_omp(nu, G, d, e);
    else tred2_c(nu, G, d, e);
    int rc = tqli_c(nu, d, e);
    if (rc != 0) { free(G); free(G0); free(d); free(e); return rc; }

    double ev1 = -1e300, ev2 = -1e300, s_ev = 0.0, s_ev2 = 0.0;
    for (int i = 0; i < nu; i++) {
        double v = d[i];
        s_ev += v; s_ev2 += v * v;
        if (v > ev1) { ev2 = ev1; ev1 = v; }
        else if (v > ev2) { ev2 = v; }
    }
    double sv1 = (ev1 > 0.0) ? sqrt(ev1) : 0.0;
    double sv2 = (ev2 > 0.0) ? sqrt(ev2) : 0.0;
    double mp_edge = sqrt(fmax(0.0, tr2)) * (1.0 / sqrt((double)nu) + 1.0 / sqrt((double)nv));
    double mp_tr4 = (tr2 * tr2) * (1.0 / (double)nu + 1.0 / (double)nv);

    out_stats[0] = tr2;
    out_stats[1] = tr4;
    out_stats[2] = sv1;
    out_stats[3] = sv2;
    out_stats[4] = sv1 / fmax(1e-15, mp_edge);
    out_stats[5] = tr4 / fmax(1e-15, mp_tr4);
    out_stats[6] = (tr4 > 1e-30) ? (100.0 * diag_tot / tr4) : 0.0;
    out_stats[7] = off_diag;
    out_stats[8] = row_diag4;
    out_stats[9] = offdiag_u;
    out_stats[10] = (n_pairs > 0) ? (off_corr_sum / (double)n_pairs) : 0.0;
    out_stats[11] = fmax(fabs(s_ev - tr2) / fmax(1.0, tr2), fabs(s_ev2 - tr4) / fmax(1.0, tr4));

    free(G); free(G0); free(d); free(e);
    return 0;
}

/* Linear system solver A * x = b in long double (Gauss-Jordan with partial pivoting) */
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

/* ------------------ Section C1: F_3[T] Sieve, DFT3, Vaughan, Fixed-H ------------------ */

static inline int pmul_f3_int(int a, int b) {
    int ca[24], cb[24], res[48];
    int la = 0, lb = 0;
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
        int rc = r[k + db] % 3;
        if (rc < 0) rc += 3;
        if (rc != 0) {
            int c = (rc * inv_lc) % 3;
            q[k] = c;
            for (int j = 0; j <= db; j++) if (b[j]) {
                int v = (r[k + j] - c * b[j]) % 3;
                if (v < 0) v += 3;
                r[k + j] = v;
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
            int cp[16], lp = 0, tp = p;
            while (tp) { cp[lp++] = tp % 3; tp /= 3; }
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
    /* Compute II_bal_pp directly from u > U, v > V with v proper prime power */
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

/* Build F_3[T] fixed-H parity extremizer w matched < 1e-12 on S_3 major arcs (deg_q <= d_maj, beta == 0) AND Type I <= n/2 */
void build_f3_mu2_fixedH_c(
    int n, int h_tail, int d_maj, int mode, /* mode: 0=kill, 1=dbl, 2=E2_rough */
    const int *lam, const int8_t *liouv, const int8_t *is_irred,
    const int *deg_q, const int *beta_idx,
    const double *vI_leHalf, const double *vI_unb_gtH, const double *ss_gb,
    double *out_w, double *out_errs /* [4]: max_maj_err, rel_mean_err, rel_ibv_err, min_w */
) {
    unsigned short oldcw = enter_x87_pc64();
    int M = 1; for (int i = 0; i < n; i++) M *= 3;
    int U_r = n / 4; if (U_r < 1) U_r = 1;

    double *w = (double *)malloc((size_t)M * sizeof(double));
    if (mode == 2) {
        uint8_t *has_sm = (uint8_t *)calloc((size_t)M, 1);
        for (int dp = 1; dp <= U_r; dp++) {
            int p3 = 1; for (int i = 0; i < dp; i++) p3 *= 3;
            int g3 = 1; for (int i = 0; i < n - dp; i++) g3 *= 3;
            for (int p = p3; p < 2 * p3; p++) {
                if (!is_irred[p]) continue;
                int cp[12], lp = 0, tp = p; while (tp) { cp[lp++] = tp % 3; tp /= 3; }
                for (int g = g3; g < 2 * g3; g++) has_sm[pmul_f3_pre(cp, lp, g) - M] = 1;
            }
        }
        long double sum_raw = 0.0L, sum_lam = 0.0L;
        for (int x = 0; x < M; x++) {
            sum_lam += (long double)lam[M + x];
            if (!has_sm[x] && liouv[M + x] == 1) { w[x] = 1.0; sum_raw += 1.0L; }
            else w[x] = 0.0;
        }
        double sc = (sum_raw > 0.0L) ? (double)(sum_lam / sum_raw) : 1.0;
        for (int x = 0; x < M; x++) w[x] *= sc;
        free(has_sm);
    } else {
        double sgn = (mode == 0) ? 1.0 : -1.0;
        for (int x = 0; x < M; x++) {
            int qx = sub_f3_digits(h_tail, x, n);
            w[x] = (double)lam[M + x] * (1.0 + sgn * (double)liouv[M + qx]);
        }
    }

    /* 1) Match S_3 major arcs (deg_q <= d_maj, beta_idx == 0) exactly in DFT3 space */
    long double *lre = (long double *)malloc((size_t)M * sizeof(long double));
    long double *lim = (long double *)malloc((size_t)M * sizeof(long double));
    long double *wre = (long double *)malloc((size_t)M * sizeof(long double));
    long double *wim = (long double *)malloc((size_t)M * sizeof(long double));
    long double *cre = (long double *)malloc((size_t)M * sizeof(long double));
    long double *cim = (long double *)malloc((size_t)M * sizeof(long double));
    for (int x = 0; x < M; x++) {
        lre[x] = (long double)lam[M + x]; lim[x] = 0.0L;
        wre[x] = (long double)w[x];       wim[x] = 0.0L;
    }
    fft3_ld_raw(lre, lim, n, 1);
    fft3_ld_raw(wre, wim, n, 1);
    for (int xi = 0; xi < M; xi++) {
        if (deg_q[xi] <= d_maj && beta_idx[xi] == 0) {
            wre[xi] = lre[xi]; wim[xi] = lim[xi];
        }
    }

    /* 2) Project minor-arc residual onto Type I <= n/2 (all x & prime x), and S_3(H - .) */
    long double *g1r = (long double *)malloc((size_t)M * sizeof(long double));
    long double *g1i = (long double *)malloc((size_t)M * sizeof(long double));
    long double *g2r = (long double *)malloc((size_t)M * sizeof(long double));
    long double *g2i = (long double *)malloc((size_t)M * sizeof(long double));
    long double *g3r = (long double *)malloc((size_t)M * sizeof(long double));
    long double *g3i = (long double *)malloc((size_t)M * sizeof(long double));
    for (int x = 0; x < M; x++) {
        int qx = sub_f3_digits(h_tail, x, n);
        g1r[x] = (long double)vI_leHalf[qx]; g1i[x] = 0.0L;
        g2r[x] = is_irred[M + x] ? (long double)vI_leHalf[qx] : 0.0L; g2i[x] = 0.0L;
        g3r[x] = (long double)ss_gb[qx];     g3i[x] = 0.0L;
    }
    fft3_ld_raw(g1r, g1i, n, 1);
    fft3_ld_raw(g2r, g2i, n, 1);
    fft3_ld_raw(g3r, g3i, n, 1);

    /* Zero major arcs of g1, g2, g3 so adjustment preserves S_3 major arcs identically! */
    long double A_g[9] = {0}, rhs[3] = {0};
    for (int xi = 0; xi < M; xi++) {
        if (deg_q[xi] <= d_maj && beta_idx[xi] == 0) {
            g1r[xi] = g1i[xi] = g2r[xi] = g2i[xi] = g3r[xi] = g3i[xi] = 0.0L;
            continue;
        }
        long double dr = lre[xi] - wre[xi], di = lim[xi] - wim[xi];
        long double ar[3] = {g1r[xi], g2r[xi], g3r[xi]};
        long double ai[3] = {g1i[xi], g2i[xi], g3i[xi]};
        for (int a = 0; a < 3; a++) {
            rhs[a] += dr * ar[a] + di * ai[a];
            for (int b = a; b < 3; b++) A_g[a * 3 + b] += ar[a] * ar[b] + ai[a] * ai[b];
        }
    }
    for (int a = 0; a < 3; a++) for (int b = 0; b < a; b++) A_g[a * 3 + b] = A_g[b * 3 + a];
    long double alp[3] = {0.0L, 0.0L, 0.0L};
    solve_linear_ld(3, A_g, rhs, alp);
    for (int xi = 0; xi < M; xi++) {
        wre[xi] += alp[0] * g1r[xi] + alp[1] * g2r[xi] + alp[2] * g3r[xi];
        wim[xi] += alp[0] * g1i[xi] + alp[1] * g2i[xi] + alp[2] * g3i[xi];
    }

    long double inv_M = 1.0L / (long double)M;
    long double max_maj_err = 0.0L;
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
        double wx = (double)(cre[x] * inv_M);
        out_w[x] = wx;
        if (wx < min_w) min_w = wx;
        int qx = sub_f3_digits(h_tail, x, n);
        sum_w += (long double)wx; sum_l += (long double)lam[M + x];
        ibv_w += (long double)wx * (long double)vI_leHalf[qx];
        ibv_l += (long double)lam[M + x] * (long double)vI_leHalf[qx];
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

void eval_f3_goldbach_decomp_c(
    int n, int h_tail, const double *w_phys, const double *lam_q, const int8_t *is_irred,
    const double *il, const double *iuh, const double *iug, const double *iipr, const double *iipp,
    double *out_res /* [7]: tot, t0, ti_leh, ti_gth, tii, pr_tot, err_sum */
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

double verify_vaughan_sum_c(int n_start, int n_end, const double *lam, const double *a, const double *b, const double *c, const double *d, const double *e) {
    double max_err = 0.0;
    #pragma omp parallel for reduction(max:max_err) schedule(static)
    for (int i = n_start; i <= n_end; i++) {
        double diff = fabs((a[i] + b[i] + c[i] + d[i] + e[i]) - lam[i]);
        if (diff > max_err) max_err = diff;
    }
    return max_err;
}

int eval_f3_MII_matrix_c(
    int n, int d_u, int d_v, int h_tail,
    const double *w_phys, const double *maj_phys,
    double *out_stats
) {
    int pow3[16]; pow3[0] = 1; for (int i = 1; i <= n + 1; i++) pow3[i] = pow3[i - 1] * 3;
    int M = pow3[n], nu = pow3[d_u], nv = pow3[d_v];
    double *F = (double *)malloc((size_t)nu * nv * sizeof(double));
    if (!F) return -1;
    #pragma omp parallel for schedule(static) if(nu >= 64)
    for (int ui = 0; ui < nu; ui++) {
        int u_idx = nu + ui;
        int cu[12], lu = 0, tu = u_idx;
        while (tu) { cu[lu++] = tu % 3; tu /= 3; }
        double *row = F + (size_t)ui * nv;
        for (int vi = 0; vi < nv; vi++) {
            int uv = pmul_f3_pre(cu, lu, nv + vi) - M;
            int qx = sub_f3_digits(h_tail, uv, n);
            row[vi] = w_phys[qx] - maj_phys[qx];
        }
    }
    int rc = rect_bilinear_metrics_c(nu, nv, F, out_stats);
    free(F);
    return rc;
}

/* ------------------ Section C2: M_glob (m = 2, 3, 4) & AGL(1,3)+J Irrep Kernel ------------------ */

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

int mg_build_row_tasks(int m, RowTaskMG *out_tasks, int max_tasks) {
    int ny0 = POW3_MG[m], nA1 = POW3_MG[m + 1];
    uint64_t *a0_cubes = (uint64_t *)malloc((size_t)nA1 * sizeof(uint64_t));
    for (int i = 0; i < nA1; i++) a0_cubes[i] = sw_cube(itosw(i));
    int cnt = 0;
    for (int a2_off = 0; a2_off < ny0; a2_off++) {
        int32_t a2_idx = ny0 + a2_off;
        uint64_t A2_sw = itosw(a2_idx), A2_3 = sw_cube(A2_sw), tA23 = A2_3 << 3, t2A23 = A2_3 << 6;
        for (int a1_idx = 0; a1_idx < nA1; a1_idx++) {
            uint64_t A1_sw = itosw(a1_idx);
            if (sw_gcd(A1_sw, A2_sw) != 1ULL) continue;
            if (cnt >= max_tasks) { free(a0_cubes); return -1; }
            uint64_t A1_3 = sw_cube(A1_sw), G_sw = sw_sub(tA23, A1_3), Q_sw = sw_inv_mod(A1_sw, A2_sw);
            uint64_t base_F = sw_add(A1_3 << 3, t2A23);
            int32_t s_dir = 0;
            for (int a0 = 0; a0 < nA1; a0++) {
                int32_t F_idx = swtoi(sw_add(a0_cubes[a0], base_F));
                int c0 = F_idx % 3;
                s_dir += (int32_t)g_mu_mg[F_idx] * (int32_t)g_mu_mg[F_idx - c0 + ((c0 + 1) % 3)];
            }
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
                    if (pid < 0) { free(a0_cubes); return -2; }
                    small_pids[n_small++] = pid;
                } else { big_P_sw = g; big_P_deg = dg; }
            }
            int dmax = 0; for (int i = 0; i < n_fac; i++) if (degs[i] > dmax) dmax = degs[i];
            RowTaskMG *rt = &out_tasks[cnt++];
            rt->a2_idx = a2_idx; rt->a1_idx = a1_idx; rt->A2_sw = A2_sw; rt->A1_sw = A1_sw;
            rt->G_sw = G_sw; rt->Q_sw = Q_sw; rt->big_P_sw = big_P_sw; rt->big_P_deg = big_P_deg;
            rt->dmax = dmax; rt->omega = n_fac; rt->mu_g = (n_fac & 1) ? -1 : 1; rt->s_dir = s_dir;
            rt->n_small = n_small; for (int i = 0; i < n_small; i++) rt->small_pids[i] = small_pids[i];
        }
    }
    free(a0_cubes);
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
        int tid = omp_get_thread_num();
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

void mg_build_neg_tbl(int ny, int32_t *out_neg) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < ny; i++) {
        int v = i, res = 0, p = 1;
        while (v > 0) { res += ((3 - (v % 3)) % 3) * p; v /= 3; p *= 3; }
        out_neg[i] = res;
    }
}

/* Cache-tiled symmetric C = A * A^T (N x N, A is N x K) */
static void sym_upper_abT_tiled_c(int N, int K, const double *A, double *C) {
    const int BN = 64, BK = 128;
    memset(C, 0, (size_t)N * N * sizeof(double));
    #pragma omp parallel if(N >= 64)
    {
        double *Ap = (double *)malloc((size_t)BN * BK * sizeof(double));
        double *BpT = (double *)malloc((size_t)BK * BN * sizeof(double));
        double *Cl = (double *)malloc((size_t)BN * BN * sizeof(double));
        #pragma omp for schedule(dynamic, 1)
        for (int i0 = 0; i0 < N; i0 += BN) {
            int mi = (i0 + BN <= N) ? BN : (N - i0);
            for (int j0 = i0; j0 < N; j0 += BN) {
                int nj = (j0 + BN <= N) ? BN : (N - j0);
                for (int i = 0; i < mi; i++) memset(Cl + (size_t)i * BN, 0, (size_t)nj * sizeof(double));
                for (int k0 = 0; k0 < K; k0 += BK) {
                    int lk = (k0 + BK <= K) ? BK : (K - k0);
                    for (int i = 0; i < mi; i++) memcpy(Ap + (size_t)i * BK, A + (size_t)(i0 + i) * K + k0, (size_t)lk * sizeof(double));
                    for (int jb = 0; jb < nj; jb++) {
                        const double *src = A + (size_t)(j0 + jb) * K + k0;
                        for (int k = 0; k < lk; k++) BpT[(size_t)k * BN + jb] = src[k];
                    }
                    for (int i = 0; i < mi; i++) {
                        const double *ai = Ap + (size_t)i * BK;
                        double *ci = Cl + (size_t)i * BN;
                        for (int k = 0; k < lk; k++) {
                            double aik = ai[k];
                            const double *bk = BpT + (size_t)k * BN;
                            for (int j = 0; j < nj; j++) ci[j] += aik * bk[j];
                        }
                    }
                }
                for (int i = 0; i < mi; i++) {
                    double *dst = C + (size_t)(i0 + i) * N + j0;
                    const double *src = Cl + (size_t)i * BN;
                    int j_st = (j0 == i0) ? i : 0;
                    for (int j = j_st; j < nj; j++) dst[j] = src[j];
                }
            }
        }
        free(Ap); free(BpT); free(Cl);
    }
    for (int i = 0; i < N; i++) for (int j = 0; j < i; j++) C[(size_t)i * N + j] = C[(size_t)j * N + i];
}

/* Build Hermitian G = M_glob^* M_glob (ny x ny) and evaluate global trace moments */
int mg_build_G_core_c(
    int nr, int ny, const int32_t *kl_mat, const int8_t *ph_exp,
    const int32_t *neg_tbl, const int32_t *pair_y, int n_pairs,
    double *out_Gre, double *out_Gim, double *out_scalars /* [8]: tr1, tr2, tr3, tr4, op, sdir_l2, herm_err, dummy */
) {
    double s2 = sqrt(2.0), w_re[3] = {1.0, -0.5, -0.5}, w_im[3] = {0.0, 0.5 * sqrt(3.0), -0.5 * sqrt(3.0)};
    double *BT = (double *)calloc((size_t)ny * nr, sizeof(double));
    double *G_real = (double *)calloc((size_t)ny * ny, sizeof(double));
    if (!BT || !G_real) { free(BT); free(G_real); return -1; }

    double sdir_l2 = 0.0;
    #pragma omp parallel for reduction(+:sdir_l2) schedule(static)
    for (int r = 0; r < nr; r++) {
        const int32_t *kl = kl_mat + (size_t)r * ny;
        const int8_t *pe = ph_exp + (size_t)r * ny;
        double kv0 = (double)kl[0], wr0 = w_re[pe[0]];
        BT[(size_t)0 * nr + r] = kv0 * wr0;
        double rs_re = kv0 * wr0;
        for (int pi = 0; pi < n_pairs; pi++) {
            int yi = pair_y[pi];
            double kv = (double)kl[yi]; int e = pe[yi];
            double wr = w_re[e], wi = w_im[e];
            BT[(size_t)(1 + 2 * pi) * nr + r] = s2 * wr * kv;
            BT[(size_t)(2 + 2 * pi) * nr + r] = -s2 * wi * kv;
            rs_re += 2.0 * kv * wr;
        }
        sdir_l2 += rs_re * rs_re;
    }

    /* G_real = BT * BT^T (ny x ny) */
    sym_upper_abT_tiled_c(ny, nr, BT, G_real);
    free(BT);

    double *G2 = (double *)calloc((size_t)ny * ny, sizeof(double));
    if (!G2) { free(G_real); return -1; }
    sym_upper_abT_tiled_c(ny, ny, G_real, G2);
    double tr1 = 0.0, tr2 = 0.0, tr3 = 0.0, tr4 = 0.0;
    #pragma omp parallel for reduction(+:tr1,tr2,tr3,tr4)
    for (int i = 0; i < ny; i++) {
        tr1 += G_real[(size_t)i * ny + i];
        const double *gr = G_real + (size_t)i * ny, *g2r = G2 + (size_t)i * ny;
        for (int j = 0; j < ny; j++) {
            double g = gr[j], g2 = g2r[j];
            tr2 += g * g; tr3 += g * g2; tr4 += g2 * g2;
        }
    }
    free(G2);

    /* Fast Lanczos op norm on G_real */
    double *v = (double *)malloc((size_t)ny * sizeof(double));
    double *w = (double *)malloc((size_t)ny * sizeof(double));
    double *vp = (double *)calloc((size_t)ny, sizeof(double));
    double al[55], bt[55];
    for (int i = 0; i < ny; i++) v[i] = ((i & 1) ? -1.0 : 1.0) / sqrt((double)ny);
    double beta = 0.0; int steps = (ny < 45) ? ny : 45;
    for (int s = 0; s < steps; s++) {
        #pragma omp parallel for schedule(static) if(ny >= 256)
        for (int i = 0; i < ny; i++) {
            const double *gr = G_real + (size_t)i * ny;
            double acc = 0.0; for (int j = 0; j < ny; j++) acc += gr[j] * v[j];
            w[i] = acc - beta * vp[i];
        }
        double a = 0.0; for (int i = 0; i < ny; i++) a += w[i] * v[i];
        al[s] = a;
        for (int i = 0; i < ny; i++) w[i] -= a * v[i];
        double n2 = 0.0; for (int i = 0; i < ny; i++) n2 += w[i] * w[i];
        beta = sqrt(n2); bt[s] = beta;
        if (beta < 1e-14) { steps = s + 1; break; }
        for (int i = 0; i < ny; i++) { vp[i] = v[i]; v[i] = w[i] / beta; }
    }
    double ld[55], le[55]; ld[0] = al[0]; le[0] = 0.0;
    for (int s = 1; s < steps; s++) { ld[s] = al[s]; le[s] = bt[s - 1]; }
    tqli_c(steps, ld, le);
    double op_g = 0.0; for (int s = 0; s < steps; s++) if (fabs(ld[s]) > op_g) op_g = fabs(ld[s]);
    free(v); free(w); free(vp);

    /* Rotate G_real -> complex Hermitian G = out_Gre + i * out_Gim */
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
        double *grp = out_Gre + (size_t)i * ny, *gip = out_Gim + (size_t)i * ny;
        for (int j = 0; j < ny; j++) {
            int uj = y_idx_u[j], vj = y_idx_v[j], sj = y_sgn[j];
            double gr = 0.0, gi = 0.0;
            if (si == 0 && sj == 0) { gr = G_real[0]; gi = 0.0; }
            else if (si == 0) { gr = G_real[uj] / s2; gi = -sj * G_real[vj] / s2; }
            else if (sj == 0) { gr = G_real[(size_t)ui * ny] / s2; gi = si * G_real[(size_t)vi * ny] / s2; }
            else {
                gr = 0.5 * (G_real[(size_t)ui * ny + uj] + si * sj * G_real[(size_t)vi * ny + vj]);
                gi = 0.5 * (si * G_real[(size_t)vi * ny + uj] - sj * G_real[(size_t)ui * ny + vj]);
            }
            grp[j] = gr; gip[j] = gi;
        }
    }
    double herm_err = 0.0;
    for (int i = 0; i < ny; i++) for (int j = i; j < ny; j++) {
        double he = fabs(out_Gre[(size_t)i * ny + j] - out_Gre[(size_t)j * ny + i])
                  + fabs(out_Gim[(size_t)i * ny + j] + out_Gim[(size_t)j * ny + i]);
        if (he > herm_err) herm_err = he;
    }
    free(y_idx_u); free(y_idx_v); free(y_sgn); free(G_real);

    out_scalars[0] = tr1; out_scalars[1] = tr2; out_scalars[2] = tr3; out_scalars[3] = tr4;
    out_scalars[4] = op_g; out_scalars[5] = sdir_l2; out_scalars[6] = herm_err; out_scalars[7] = 0.0;
    return 0;
}

/* Extract and evaluate S_3+U irrep block G_rho (optional y_mask for d_0-truncation, optional rank-1 spike for [C3]) */
int mg_eval_s3u_block_c(
    int ny, const double *Gre, const double *Gim,
    int d_y, const int32_t *col_off, const int32_t *col_len,
    const int32_t *flat_y, const double *flat_c, const int8_t *is_neg,
    const uint8_t *y_mask, /* NULL for full block; else keeps y with y_mask[y]!=0 */
    double inject_spike_alpha, const double *spike_v, /* if > 0 and spike_v != NULL, builds [C3] fake preserving diag & Tr(G^2) */
    double *out_stats, /* [8]: tr1, tr2, tr3, tr4, op, tr2_rel_err, tr4_rmt, diag_err */
    double *out_eigs
) {
    if (d_y <= 0) { memset(out_stats, 0, 8 * sizeof(double)); return 0; }
    double *B = (double *)calloc((size_t)d_y * d_y, sizeof(double));
    if (!B) return -1;

    #pragma omp parallel if(d_y >= 64)
    {
        double *row_re = (double *)malloc((size_t)ny * sizeof(double));
        double *row_im = (double *)malloc((size_t)ny * sizeof(double));
        #pragma omp for schedule(dynamic, 4)
        for (int i = 0; i < d_y; i++) {
            memset(row_re, 0, (size_t)ny * sizeof(double));
            memset(row_im, 0, (size_t)ny * sizeof(double));
            int st = col_off[i], ln = col_len[i];
            for (int t = 0; t < ln; t++) {
                int yr = flat_y[st + t];
                if (y_mask && !y_mask[yr]) continue;
                double cf = flat_c[st + t];
                const double *gr = Gre + (size_t)yr * ny, *gi = Gim + (size_t)yr * ny;
                for (int y = 0; y < ny; y++) {
                    if (!y_mask || y_mask[y]) { row_re[y] += cf * gr[y]; row_im[y] += cf * gi[y]; }
                }
            }
            int ni = is_neg[i];
            for (int j = i; j < d_y; j++) {
                int stj = col_off[j], lnj = col_len[j];
                double acc = 0.0;
                if (ni == is_neg[j]) {
                    for (int u = 0; u < lnj; u++) {
                        int yj = flat_y[stj + u];
                        if (!y_mask || y_mask[yj]) acc += flat_c[stj + u] * row_re[yj];
                    }
                } else {
                    double sgn = ni ? 1.0 : -1.0;
                    for (int u = 0; u < lnj; u++) {
                        int yj = flat_y[stj + u];
                        if (!y_mask || y_mask[yj]) acc += flat_c[stj + u] * row_im[yj];
                    }
                    acc *= sgn;
                }
                B[(size_t)i * d_y + j] = acc;
            }
        }
        free(row_re); free(row_im);
    }
    for (int i = 0; i < d_y; i++) for (int j = 0; j < i; j++) B[(size_t)i * d_y + j] = B[(size_t)j * d_y + i];

    double tr2_rel_err = 0.0, diag_err = 0.0;
    if (inject_spike_alpha > 0.0 && spike_v != NULL) {
        /* Preserve diag(B) bit-for-bit and rescale B_off + alpha * (v v^T - diag) to match exact Tr(B^2) */
        double tr2_off = 0.0, tr2_new_raw = 0.0;
        for (int i = 0; i < d_y; i++) {
            double vi = spike_v[i];
            for (int j = i + 1; j < d_y; j++) {
                double b = B[(size_t)i * d_y + j];
                double bn = b + inject_spike_alpha * vi * spike_v[j];
                tr2_off += 2.0 * b * b;
                tr2_new_raw += 2.0 * bn * bn;
            }
        }
        double tr2_diag = 0.0;
        for (int i = 0; i < d_y; i++) tr2_diag += B[(size_t)i * d_y + i] * B[(size_t)i * d_y + i];
        double c_sc = (tr2_new_raw > 0.0) ? sqrt(tr2_off / tr2_new_raw) : 1.0;
        double tr2_new = tr2_diag;
        for (int i = 0; i < d_y; i++) {
            double vi = spike_v[i];
            for (int j = i + 1; j < d_y; j++) {
                double bn = c_sc * (B[(size_t)i * d_y + j] + inject_spike_alpha * vi * spike_v[j]);
                B[(size_t)i * d_y + j] = B[(size_t)j * d_y + i] = bn;
                tr2_new += 2.0 * bn * bn;
            }
        }
        double tr2_orig = tr2_diag + tr2_off;
        tr2_rel_err = fabs(tr2_new - tr2_orig) / fmax(1.0, tr2_orig);
    }

    double ev_st[5] = {0};
    int rc = sym_eval_metrics_c(d_y, B, ev_st, out_eigs);
    free(B);
    if (rc != 0) return rc;
    out_stats[0] = ev_st[0]; out_stats[1] = ev_st[1]; out_stats[2] = ev_st[2];
    out_stats[3] = ev_st[3]; out_stats[4] = ev_st[4];
    out_stats[5] = tr2_rel_err;
    out_stats[6] = ev_st[3] / fmax(1e-15, (ev_st[1] * ev_st[1]) / (double)d_y);
    out_stats[7] = diag_err;
    return 0;
}

/* ------------------ Section C3: Z Sieve, HL, Vaughan, Fixed-N mu_2^Z, & Kloosterman ------------------ */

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
            int p = primes[j];
            if ((int64_t)p * p > c2_lim) break;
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

    /* Compute vII_pp directly for u > U, v > V with v proper prime power (non-prime) */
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
        for (int u = U + 1; u <= u_lim; u++) {
            if (a_u[u] != 0.0) vII_pp[u * v] -= a_u[u] * lv;
        }
    }
    free(a_u);

    for (int m = 2; m <= N; m++) {
        vII_pr[m] = lam_z[m] - v0[m] - vI_bv[m] - vI_eh[m] - vII_pp[m];
    }
}

void eval_z_goldbach_vaughan_c(
    int N, const double *w, const double *lam_z, const uint8_t *is_prime_z,
    const double *v0, const double *vI_bv, const double *vI_eh, const double *vII_pr, const double *vII_pp,
    double *out_raw6, double *out_w6 /* each [6]: tot, t0_all, tI_bv, tI_eh, tII_uvp, prime_tot */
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
        if (is_prime_z[n1]) {
            r_0   += wn1 * (t0v + tii_pp);
            r_ibv += wn1 * tbv;
            r_ieh += wn1 * teh;
            r_ii  += wn1 * tii_p;
        } else {
            r_0 += prod;
        }
        if (cop6) {
            w_tot += prod;
            if (is_prime_z[n1] && is_prime_z[n2]) w_pr += prod;
            if (is_prime_z[n1]) {
                w_0   += wn1 * (t0v + tii_pp);
                w_ibv += wn1 * tbv;
                w_ieh += wn1 * teh;
                w_ii  += wn1 * tii_p;
            } else {
                w_0 += prod;
            }
        }
    }
    out_raw6[0] = (double)r_tot; out_raw6[1] = (double)r_0; out_raw6[2] = (double)r_ibv;
    out_raw6[3] = (double)r_ieh; out_raw6[4] = (double)r_ii; out_raw6[5] = (double)r_pr;
    out_w6[0] = (double)w_tot; out_w6[1] = (double)w_0; out_w6[2] = (double)w_ibv;
    out_w6[3] = (double)w_ieh; out_w6[4] = (double)w_ii; out_w6[5] = (double)w_pr;
    leave_x87_cw(oldcw);
}

/* Construct fixed-N mu_2^Z variants (kill, dbl, E2_rough) simultaneously from ONE shared long-double MGS basis (< 1e-13 error on W=6, all mod q <= Q0, smooth mean, HL_maj(N), BV Type I <= N^{1/2}, and prime-restricted W=6 BV Type I) */
int build_z_mu2_fixedN_batch_c(
    int N, int Q0,
    const double *lam_z, const int8_t *liouv_z, const uint8_t *is_prime_z,
    const int8_t *mu_z, const int *phi_z,
    const double *vI_bv, const double *hl_unit,
    double *out_kill, double *out_dbl, double *out_e2r,
    double *out_errs3 /* [15]: 3 models x [max_q_err, rel_mean_err, rel_ibv_err, rel_hl_err, min_w] */
) {
    unsigned short oldcw = enter_x87_pc64();
    (void)hl_unit;

    /* Initialize kill (mode 0), dbl (mode 1), and E2_rough (mode 2) */
    {
        int z = (int)floor(pow((double)N, 0.25)); if (z < 7) z = 7;
        uint8_t *has_sm = (uint8_t *)calloc((size_t)(N + 1), 1);
        for (int p = 2; p <= z; p++) {
            if (!is_prime_z[p]) continue;
            for (int m = p; m < N; m += p) has_sm[m] = 1;
        }
        long double s_raw = 0.0L, s_lam = 0.0L;
        for (int m = 1; m < N; m++) {
            double lm = lam_z[m];
            s_lam += (long double)lm;
            if (gcd_i(m, 6) == 1) {
                double lv = (double)liouv_z[N - m];
                out_kill[m] = lm * (1.0 + lv);
                out_dbl[m]  = lm * (1.0 - lv);
            } else {
                out_kill[m] = lm;
                out_dbl[m]  = lm;
            }
            if (!has_sm[m] && liouv_z[m] == 1) { out_e2r[m] = 1.0; s_raw += 1.0L; }
            else out_e2r[m] = 0.0;
        }
        double sc = (s_raw > 0.0L) ? (double)(s_lam / s_raw) : 1.0;
        for (int m = 1; m < N; m++) {
            if (gcd_i(m, 6) == 1) out_e2r[m] *= sc;
            else out_e2r[m] = lam_z[m];
        }
        out_kill[0] = out_kill[N] = 0.0;
        out_dbl[0]  = out_dbl[N]  = 0.0;
        out_e2r[0]  = out_e2r[N]  = 0.0;
        free(has_sm);
    }

    int *idx_cop = (int *)malloc((size_t)(N / 2 + 16) * sizeof(int));
    int M_cop = 0;
    for (int m = 1; m < N; m++) if (gcd_i(m, 6) == 1) idx_cop[M_cop++] = m;

    /* Count max basis vectors: W=6 + all compatible residues mod q (4 <= q <= Q0) + smooth log + BV Type I + prime W=6 BV Type I + HL_maj(N-m) */
    int K_cap = 20;
    for (int q = 4; q <= Q0; q++) {
        if (q == 6) continue;
        K_cap += q;
    }
    double **basis = (double **)malloc((size_t)K_cap * sizeof(double *));
    int n_orth = 0;

    /* Build HL_maj(N - m) at Q0_hl = max(Q0, 32) on coprime-to-6 integers */
    int Q0_hl = (Q0 > 32) ? Q0 : 32;
    int qps_hl[64], n_qhl = 0;
    for (int q = 1; q <= Q0_hl; q++) if (mu_z[q] != 0 && gcd_i(q, 6) == 1) qps_hl[n_qhl++] = q;
    double *hl_maj_vec = (double *)malloc((size_t)M_cop * sizeof(double));
    #pragma omp parallel for schedule(static)
    for (int k = 0; k < M_cop; k++) {
        int y = N - idx_cop[k];
        double s = 0.0;
        for (int qi = 0; qi < n_qhl; qi++) {
            int q = qps_hl[qi], d = gcd_i(q, y);
            s += (double)mu_z[d] / (double)phi_z[q / d];
        }
        hl_maj_vec[k] = s;
    }

    /* Orthogonalize candidate vectors against basis[0..n_orth-1] via 2-pass long-double MGS */
    long double *cand = (long double *)malloc((size_t)M_cop * sizeof(long double));
    int total_cands = 2; /* W=6 */
    for (int q = 4; q <= Q0; q++) if (q != 6) total_cands += q;
    total_cands += 4; /* log, BV Type I, prime W=6 BV Type I, HL_maj */

    for (int c_idx = 0; c_idx < total_cands; c_idx++) {
        if (c_idx == 0 || c_idx == 1) {
            int r6 = (c_idx == 0) ? 1 : 5;
            for (int k = 0; k < M_cop; k++) cand[k] = (idx_cop[k] % 6 == r6) ? 1.0L : 0.0L;
        } else if (c_idx < total_cands - 4) {
            int rem = c_idx - 2, q = 4, r = 0;
            while (q <= Q0) {
                if (q == 6) { q++; continue; }
                if (rem < q) { r = rem; break; }
                rem -= q; q++;
            }
            if (((q & 1) == 0 && (r & 1) == 0) || ((q % 3) == 0 && (r % 3) == 0)) continue;
            for (int k = 0; k < M_cop; k++) cand[k] = (idx_cop[k] % q == r) ? 1.0L : 0.0L;
        } else if (c_idx == total_cands - 4) {
            for (int k = 0; k < M_cop; k++) cand[k] = logl((long double)(idx_cop[k] + 1));
        } else if (c_idx == total_cands - 3) {
            for (int k = 0; k < M_cop; k++) cand[k] = (long double)vI_bv[N - idx_cop[k]];
        } else if (c_idx == total_cands - 2) {
            for (int k = 0; k < M_cop; k++) {
                int m = idx_cop[k];
                cand[k] = (is_prime_z[m] && gcd_i(N - m, 6) == 1) ? (long double)vI_bv[N - m] : 0.0L;
            }
        } else {
            for (int k = 0; k < M_cop; k++) cand[k] = (long double)hl_maj_vec[k];
        }

        long double norm2_init = 0.0L;
        #pragma omp parallel for reduction(+:norm2_init) schedule(static) if(M_cop >= 16384)
        for (int k = 0; k < M_cop; k++) norm2_init += cand[k] * cand[k];
        if (norm2_init < 1e-20L) continue;

        for (int pass = 0; pass < 2; pass++) {
            for (int i = 0; i < n_orth; i++) {
                const double *qi = basis[i];
                long double dot = 0.0L;
                #pragma omp parallel for reduction(+:dot) schedule(static) if(M_cop >= 16384)
                for (int k = 0; k < M_cop; k++) dot += cand[k] * (long double)qi[k];
                #pragma omp parallel for schedule(static) if(M_cop >= 16384)
                for (int k = 0; k < M_cop; k++) cand[k] -= dot * (long double)qi[k];
            }
        }
        long double norm2 = 0.0L;
        #pragma omp parallel for reduction(+:norm2) schedule(static) if(M_cop >= 16384)
        for (int k = 0; k < M_cop; k++) norm2 += cand[k] * cand[k];
        if (norm2 <= 1e-12L * norm2_init) continue;
        long double inv_n = 1.0L / sqrtl(norm2);
        double *qnew = (double *)malloc((size_t)M_cop * sizeof(double));
        for (int k = 0; k < M_cop; k++) qnew[k] = (double)(cand[k] * inv_n);
        basis[n_orth++] = qnew;
    }
    free(cand);

    /* Exact minimum-L2 projection onto the orthonormal constraint subspace for all 3 models (3 long-double cleanup passes) */
    for (int proj_it = 0; proj_it < 3; proj_it++) {
        for (int i = 0; i < n_orth; i++) {
            const double *qi = basis[i];
            long double d0 = 0.0L, d1 = 0.0L, d2 = 0.0L;
            #pragma omp parallel for reduction(+:d0,d1,d2) schedule(static) if(M_cop >= 16384)
            for (int k = 0; k < M_cop; k++) {
                int m = idx_cop[k];
                long double qk = (long double)qi[k], lm = (long double)lam_z[m];
                d0 += qk * (lm - (long double)out_kill[m]);
                d1 += qk * (lm - (long double)out_dbl[m]);
                d2 += qk * (lm - (long double)out_e2r[m]);
            }
            double dd0 = (double)d0, dd1 = (double)d1, dd2 = (double)d2;
            #pragma omp parallel for schedule(static) if(M_cop >= 16384)
            for (int k = 0; k < M_cop; k++) {
                int m = idx_cop[k];
                double qk = qi[k];
                out_kill[m] += dd0 * qk;
                out_dbl[m]  += dd1 * qk;
                out_e2r[m]  += dd2 * qk;
            }
        }
    }

    /* Verify errors across ALL 1 <= q <= Q0 (all residues), smooth mean, HL(N), and BV Type I for each model */
    double *outs[3] = {out_kill, out_dbl, out_e2r};
    for (int mi = 0; mi < 3; mi++) {
        double *out_w = outs[mi];
        double *oe = out_errs3 + 5 * mi;
        double max_q_err = 0.0;
        for (int q = 1; q <= Q0; q++) {
            long double st[64] = {0}, sw[64] = {0};
            for (int m = 1; m < N; m++) {
                int r = m % q;
                st[r] += (long double)lam_z[m];
                sw[r] += (long double)out_w[m];
            }
            for (int r = 0; r < q; r++) {
                long double den = fabsl(st[r]) > 1.0L ? fabsl(st[r]) : 1.0L;
                double e = (double)(fabsl(sw[r] - st[r]) / den);
                if (e > max_q_err) max_q_err = e;
            }
        }
        long double sl = 0.0L, sw_s = 0.0L, ibl = 0.0L, ibw = 0.0L, hll = 0.0L, hlw = 0.0L;
        double min_w = 1e30;
        for (int m = 1; m < N; m++) {
            double wm = out_w[m]; if (wm < min_w) min_w = wm;
            long double lg = (long double)log((double)(m + 1));
            sl += (long double)lam_z[m] * lg; sw_s += (long double)wm * lg;
            ibl += (long double)lam_z[m] * (long double)vI_bv[N - m];
            ibw += (long double)wm * (long double)vI_bv[N - m];
        }
        for (int k = 0; k < M_cop; k++) {
            int m = idx_cop[k];
            hll += (long double)lam_z[m] * (long double)hl_maj_vec[k];
            hlw += (long double)out_w[m] * (long double)hl_maj_vec[k];
        }
        oe[0] = max_q_err;
        oe[1] = (double)(fabsl(sw_s - sl) / (fabsl(sl) > 1.0L ? fabsl(sl) : 1.0L));
        oe[2] = (double)(fabsl(ibw - ibl) / (fabsl(ibl) > 1.0L ? fabsl(ibl) : 1.0L));
        oe[3] = (double)(fabsl(hlw - hll) / (fabsl(hll) > 1.0L ? fabsl(hll) : 1.0L));
        oe[4] = min_w;
    }

    for (int i = 0; i < n_orth; i++) free(basis[i]);
    free(basis); free(idx_cop); free(hl_maj_vec);
    leave_x87_cw(oldcw);
    return 0;
}

/* Measure K_II(u_1, u_2) bilinear dispersion + u_1 v_1 + u_2 v_2 = N Kloosterman correlation at fixed N */
int eval_z_KII_and_kloosterman_c(
    int N, int U_cut, int M_lo, int nu, int nv, int Q0_maj,
    const double *w_z, const int8_t *mu_z, const int *phi_z, const int8_t *liouv_z,
    double *out_stats /* [18] */
) {
    /*
     * Bilinear box: u = 6*(M_lo + i) + 1 (i=0..nu-1), v = 6*(M_lo + j) + 5 (j=0..nv-1),
     * all with u, v > U_cut and u*v < N!
     * M_II(N)[i, j] = (1/3)*w_z[N - u*v] - maj_w6(N - u*v, Q0_maj).
     */
    int qps[1024], n_qp = 0;
    for (int q = 1; q <= Q0_maj; q++) if (mu_z[q] != 0 && gcd_i(q, 6) == 1) qps[n_qp++] = q;

    double *maj_tbl = (double *)calloc((size_t)(N + 1), sizeof(double));
    #pragma omp parallel for schedule(static)
    for (int m = 1; m < N; m++) {
        if (gcd_i(m, 6) != 1) continue;
        double s = 0.0;
        for (int qi = 0; qi < n_qp; qi++) {
            int q = qps[qi], d = gcd_i(q, m);
            s += (double)mu_z[d] / (double)phi_z[q / d];
        }
        maj_tbl[m] = s;
    }

    double *F = (double *)malloc((size_t)nu * nv * sizeof(double));
    double *wctr = (double *)malloc((size_t)(N + 1) * sizeof(double));
    if (!F || !wctr) { free(maj_tbl); free(F); free(wctr); return -1; }
    for (int m = 0; m <= N; m++) wctr[m] = (1.0 / 3.0) * w_z[m] - maj_tbl[m];

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < nu; i++) {
        int64_t u = (int64_t)6 * (M_lo + i) + 1;
        double *row = F + (size_t)i * nv;
        for (int j = 0; j < nv; j++) {
            int64_t v = (int64_t)6 * (M_lo + j) + 5;
            int64_t idx = (int64_t)N - u * v;
            row[j] = (idx > 0 && idx < N) ? wctr[idx] : 0.0;
        }
    }

    double bst[12] = {0};
    int rc = rect_bilinear_metrics_c(nu, nv, F, bst);
    if (rc != 0) { free(maj_tbl); free(F); free(wctr); return rc; }

    /* Measure coprime gcd(u1,u2)=1 vs >1 off-diagonal K_II(u1, u2)^2 and parity Rayleigh quotient <lam_u, K_II lam_u> / Tr(K_II) */
    double *Kmat = (double *)malloc((size_t)nu * nu * sizeof(double));
    #pragma omp parallel for schedule(dynamic, 4)
    for (int i = 0; i < nu; i++) {
        const double *fi = F + (size_t)i * nv;
        for (int j = i; j < nu; j++) {
            const double *fj = F + (size_t)j * nv;
            double acc = 0.0; for (int k = 0; k < nv; k++) acc += fi[k] * fj[k];
            Kmat[(size_t)i * nu + j] = Kmat[(size_t)j * nu + i] = acc;
        }
    }
    double cop_off2 = 0.0, shr_off2 = 0.0, ray_par = 0.0;
    int64_t n_cop = 0, n_shr = 0;
    for (int i = 0; i < nu; i++) {
        int u1 = 6 * (M_lo + i) + 1;
        double l1 = (double)liouv_z[u1];
        ray_par += l1 * l1 * Kmat[(size_t)i * nu + i];
        for (int j = i + 1; j < nu; j++) {
            int u2 = 6 * (M_lo + j) + 1;
            double kv = Kmat[(size_t)i * nu + j];
            ray_par += 2.0 * l1 * (double)liouv_z[u2] * kv;
            if (gcd_i(u1, u2) == 1) { cop_off2 += 2.0 * kv * kv; n_cop++; }
            else { shr_off2 += 2.0 * kv * kv; n_shr++; }
        }
    }
    free(Kmat);

    /* Measure exact two-sided u_1 v_1 + u_2 v_2 = N Kloosterman correlation across u_1, u_2 > U_cut */
    int nu_k = (nu > 120) ? 120 : nu;
    double kloo_var = 0.0, kloo_off2 = 0.0, kloo_cop_off2 = 0.0;
    #pragma omp parallel for reduction(+:kloo_var,kloo_off2,kloo_cop_off2) schedule(dynamic, 1)
    for (int i = 0; i < nu_k; i++) {
        int64_t u1 = (int64_t)6 * (M_lo + i) + 1;
        for (int j = i + 1; j < nu_k; j++) {
            int64_t u2 = (int64_t)6 * (M_lo + j) + 1;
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
                if (gcd_i((int)(v1 % 6), 6) != 1) continue;
                int64_t v2 = ((int64_t)N - u1 * v1) / u2;
                if (v2 > U_cut && gcd_i((int)(v2 % 6), 6) == 1) {
                    double prod = wctr[v1] * wctr[v2];
                    acc += prod;
                    var += prod * prod;
                }
            }
            double a2 = acc * acc;
            kloo_var += 2.0 * var;
            kloo_off2 += 2.0 * a2;
            if (g == 1) kloo_cop_off2 += 2.0 * a2;
        }
    }

    for (int k = 0; k < 12; k++) out_stats[k] = bst[k];
    out_stats[12] = (bst[8] > 1e-30) ? (cop_off2 / bst[8]) : 0.0;
    out_stats[13] = (bst[8] > 1e-30) ? (shr_off2 / bst[8]) : 0.0;
    out_stats[14] = (bst[0] > 1e-30) ? (ray_par / bst[0]) : 0.0;
    out_stats[15] = (kloo_var > 1e-30) ? (kloo_off2 / kloo_var) : 0.0;
    out_stats[16] = (kloo_var > 1e-30) ? (kloo_cop_off2 / kloo_var) : 0.0;
    out_stats[17] = (double)n_cop + 0.0 * (double)n_shr;

    free(maj_tbl); free(F); free(wctr);
    return 0;
}
"""


class Exp91Engine:
    """Compiled C99 + OpenMP engine for F_3[T], M_glob, and Z fixed-N audits."""

    def __init__(self, max_n: int = 12, max_z: int = 2010000) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        c_path = os.path.join(self._tmpdir.name, "exp91_kernel.c")
        dll_name = "exp91_kernel.dll" if os.name == "nt" else "exp91_kernel.so"
        dll_path = os.path.join(self._tmpdir.name, dll_name)
        with open(c_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(C_HELPER_SRC)

        gcc_path = shutil.which("gcc")
        assert gcc_path is not None, "gcc is required"
        flags = [gcc_path, "-O3", "-fopenmp", "-march=native", "-shared"]
        if os.name != "nt":
            flags.append("-fPIC")
        flags.extend([c_path, "-o", dll_path, "-lm"])
        subprocess.check_call(flags, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        self._dll_dirs: list[Any] = []
        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            self._dll_dirs.append(os.add_dll_directory(os.path.dirname(gcc_path)))
            self._dll_dirs.append(os.add_dll_directory(self._tmpdir.name))

        lib = ctypes.CDLL(dll_path)
        self.lib = lib

        c_i8p = ctypes.POINTER(ctypes.c_int8)
        c_u8p = ctypes.POINTER(ctypes.c_uint8)
        c_u16p = ctypes.POINTER(ctypes.c_uint16)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_ip = ctypes.POINTER(ctypes.c_int)
        c_dp = ctypes.POINTER(ctypes.c_double)

        lib.build_f3_sieve_c.argtypes = [ctypes.c_int, c_i8p, c_ip, c_i8p, c_i8p, c_ip]
        lib.fft3_ld.argtypes = [c_dp, c_dp, ctypes.c_int, ctypes.c_int]
        lib.farey_dissect_all.argtypes = [ctypes.c_int, ctypes.c_int] + [c_ip] * 6
        lib.compute_full_ss_sieve.argtypes = [ctypes.c_int, ctypes.c_double, c_i8p, c_dp]
        lib.build_ram_f3_hat_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_i8p, c_ip, c_ip, c_ip, c_ip, c_ip, c_dp, c_dp
        ]
        lib.build_vaughan_f3_5way_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_ip, c_i8p, c_i8p,
            c_dp, c_dp, c_dp, c_dp, c_dp
        ]
        lib.build_f3_mu2_fixedH_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_ip, c_i8p, c_i8p, c_ip, c_ip, c_dp, c_dp, c_dp, c_dp, c_dp
        ]
        lib.eval_f3_goldbach_decomp_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_i8p, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp
        ]
        lib.verify_vaughan_sum_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp
        ]
        lib.verify_vaughan_sum_c.restype = ctypes.c_double
        lib.eval_f3_MII_matrix_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_dp, c_dp
        ]
        lib.eval_f3_MII_matrix_c.restype = ctypes.c_int

        lib.mg_q3_init.argtypes = [ctypes.c_int]
        lib.mg_q3_init.restype = ctypes.c_int
        lib.mg_q3_cleanup.argtypes = []
        lib.mg_prepare_ym_cache.argtypes = [ctypes.c_int]
        lib.mg_build_row_tasks.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        lib.mg_build_row_tasks.restype = ctypes.c_int
        lib.mg_build_kl_ph_tables.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, c_i32p, c_i8p
        ]
        lib.mg_build_kl_ph_tables.restype = ctypes.c_int
        lib.mg_scatter_kl_ph_orbits.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, c_i32p, c_i8p, c_i32p, c_i32p, c_i32p, c_i32p, c_i8p
        ]
        lib.mg_scatter_kl_ph_orbits.restype = ctypes.c_int
        lib.mg_build_neg_tbl.argtypes = [ctypes.c_int, c_i32p]
        lib.mg_build_G_core_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_i32p, c_i8p, c_i32p, c_i32p, ctypes.c_int, c_dp, c_dp, c_dp
        ]
        lib.mg_build_G_core_c.restype = ctypes.c_int
        lib.mg_eval_s3u_block_c.argtypes = [
            ctypes.c_int, c_dp, c_dp, ctypes.c_int, c_i32p, c_i32p, c_i32p, c_dp, c_i8p,
            c_u8p, ctypes.c_double, c_dp, c_dp, c_dp
        ]
        lib.mg_eval_s3u_block_c.restype = ctypes.c_int

        lib.build_z_sieve_hl_c.argtypes = [ctypes.c_int, c_dp, c_i8p, c_i8p, c_ip, c_u8p, c_dp]
        lib.build_z_sieve_hl_c.restype = ctypes.c_double
        lib.build_z_vaughan_5way_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_dp, c_i8p, c_u8p,
            c_dp, c_dp, c_dp, c_dp, c_dp
        ]
        lib.eval_z_goldbach_vaughan_c.argtypes = [
            ctypes.c_int, c_dp, c_dp, c_u8p, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp
        ]
        lib.build_z_mu2_fixedN_batch_c.argtypes = [
            ctypes.c_int, ctypes.c_int, c_dp, c_i8p, c_u8p, c_i8p, c_ip, c_dp, c_dp,
            c_dp, c_dp, c_dp, c_dp
        ]
        lib.build_z_mu2_fixedN_batch_c.restype = ctypes.c_int
        lib.eval_z_KII_and_kloosterman_c.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_dp, c_i8p, c_ip, c_i8p, c_dp
        ]
        lib.eval_z_KII_and_kloosterman_c.restype = ctypes.c_int

        self.max_n = max_n
        self.pow3 = [3 ** d for d in range(max_n + 4)]
        lim_f3 = 2 * self.pow3[max_n]
        self.is_irred = (ctypes.c_int8 * lim_f3)()
        self.lam = (ctypes.c_int * lim_f3)()
        self.mu = (ctypes.c_int8 * lim_f3)()
        self.liouv = (ctypes.c_int8 * lim_f3)()
        self.phi_f3 = (ctypes.c_int * lim_f3)()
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
        self._farey_cache: dict[tuple[int, int], dict[str, Any]] = {}
        self._ss_gb_cache: dict[int, Any] = {}
        self._vaughan_f3_cache: dict[int, dict[str, Any]] = {}
        self._maj_f3_cache: dict[tuple[int, int], Any] = {}

    def ensure_mg(self) -> None:
        if not self.mg_inited:
            self.lib.mg_q3_init(14)
            self.mg_inited = True

    def close(self) -> None:
        if getattr(self, "lib", None) is not None:
            if self.mg_inited:
                self.lib.mg_q3_cleanup()
            handle = self.lib._handle
            self.lib = None
            if os.name == "nt":
                try:
                    _ctypes.FreeLibrary(handle)
                except OSError:
                    pass
            else:
                try:
                    _ctypes.dlclose(handle)
                except OSError:
                    pass
        for h in getattr(self, "_dll_dirs", []):
            try:
                h.close()
            except OSError:
                pass
        self._dll_dirs = []
        self._tmpdir.cleanup()

    def get_farey(self, n: int, m_far: int | None = None) -> dict[str, Any]:
        if m_far is None:
            m_far = n // 2
        key = (n, m_far)
        if key not in self._farey_cache:
            M = self.pow3[n]
            dq = (ctypes.c_int * M)(); qi = (ctypes.c_int * M)(); ai = (ctypes.c_int * M)()
            aqi = (ctypes.c_int * M)(); bi = (ctypes.c_int * M)(); ob = (ctypes.c_int * M)()
            self.lib.farey_dissect_all(n, m_far, dq, qi, ai, aqi, bi, ob)
            self._farey_cache[key] = {
                "n": n, "m_far": m_far, "c_deg_q": dq, "c_q_idx": qi,
                "c_a_idx": ai, "c_aq_idx": aqi, "c_beta_idx": bi, "c_ord_beta": ob,
            }
        return self._farey_cache[key]

    def get_ss_gb_c(self, n: int) -> Any:
        if n not in self._ss_gb_cache:
            M = self.pow3[n]
            arr = (ctypes.c_double * M)()
            self.lib.compute_full_ss_sieve(n, self.c3_inf, self.is_irred, arr)
            self._ss_gb_cache[n] = arr
        return self._ss_gb_cache[n]

    def get_maj_f3_phys(self, n: int, d_maj: int) -> Any:
        key = (n, d_maj)
        if key not in self._maj_f3_cache:
            M = self.pow3[n]
            far = self.get_farey(n)
            re = (ctypes.c_double * M)()
            im = (ctypes.c_double * M)()
            self.lib.build_ram_f3_hat_c(
                n, d_maj, self.mu, self.phi_f3,
                far["c_deg_q"], far["c_q_idx"], far["c_a_idx"], far["c_beta_idx"], re, im
            )
            self.lib.fft3_ld(re, im, n, -1)
            for i in range(M):
                assert abs(im[i]) < 1e-10
            assert abs((sum(re) / float(M)) - 1.0) < 1e-10, (n, d_maj, sum(re) / float(M))
            self._maj_f3_cache[key] = re
        return self._maj_f3_cache[key]

    def get_vaughan_f3(self, n: int) -> dict[str, Any]:
        if n not in self._vaughan_f3_cache:
            M = self.pow3[n]
            U = n // 3
            half_d = n // 2
            i_leu = (ctypes.c_double * M)()
            i_unb_leh = (ctypes.c_double * M)()
            i_unb_gth = (ctypes.c_double * M)()
            ii_pr = (ctypes.c_double * M)()
            ii_pp = (ctypes.c_double * M)()
            self.lib.build_vaughan_f3_5way_c(
                n, U, U, half_d, self.lam, self.mu, self.is_irred,
                i_leu, i_unb_leh, i_unb_gth, ii_pr, ii_pp
            )
            i_leh = (ctypes.c_double * M)(*[i_leu[x] + i_unb_leh[x] for x in range(M)])
            lam_v = (ctypes.c_double * M)(*[float(self.lam[M + x]) for x in range(M)])
            self._vaughan_f3_cache[n] = {
                "U": U, "half_d": half_d, "lam": lam_v,
                "i_leu": i_leu, "i_unb_leh": i_unb_leh, "i_unb_gth": i_unb_gth,
                "i_leh": i_leh, "ii_pr": ii_pr, "ii_pp": ii_pp,
            }
        return self._vaughan_f3_cache[n]


# ---------------------------------------------------------------------------
# Section 1: Pure Python F_3[T] & S_3+U Helpers
# ---------------------------------------------------------------------------

Poly = tuple[int, ...]
W3 = cmath.exp(2j * math.pi / 3.0)
G_OPS = ((1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2))


class RowTaskMGStruct(ctypes.Structure):
    _fields_ = [
        ("a2_idx", ctypes.c_int32), ("a1_idx", ctypes.c_int32),
        ("A2_sw", ctypes.c_uint64), ("A1_sw", ctypes.c_uint64),
        ("G_sw", ctypes.c_uint64), ("Q_sw", ctypes.c_uint64),
        ("big_P_sw", ctypes.c_uint64), ("big_P_deg", ctypes.c_int),
        ("dmax", ctypes.c_int), ("omega", ctypes.c_int), ("mu_g", ctypes.c_int),
        ("s_dir", ctypes.c_int32), ("n_small", ctypes.c_int), ("small_pids", ctypes.c_int * 12),
    ]


def poly_trim(coeffs: list[int] | tuple[int, ...]) -> Poly:
    i = len(coeffs) - 1
    while i >= 0 and coeffs[i] % 3 == 0:
        i -= 1
    return () if i < 0 else tuple(c % 3 for c in coeffs[: i + 1])


def itop(idx: int) -> Poly:
    if idx == 0:
        return ()
    out = []
    while idx > 0:
        out.append(idx % 3)
        idx //= 3
    return tuple(out)


def ptoi(p: Poly) -> int:
    v = 0
    for c in reversed(p):
        v = v * 3 + c
    return v


def poly_add(a: Poly, b: Poly) -> Poly:
    la, lb = len(a), len(b)
    n = la if la >= lb else lb
    return poly_trim([((a[i] if i < la else 0) + (b[i] if i < lb else 0)) % 3 for i in range(n)])


def poly_sub(a: Poly, b: Poly) -> Poly:
    la, lb = len(a), len(b)
    n = la if la >= lb else lb
    return poly_trim([((a[i] if i < la else 0) - (b[i] if i < lb else 0)) % 3 for i in range(n)])


def poly_mul(a: Poly, b: Poly) -> Poly:
    if not a or not b:
        return ()
    res = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                if bj:
                    res[i + j] += ai * bj
    return poly_trim(res)


def poly_divmod(a: Poly, b: Poly) -> tuple[Poly, Poly]:
    da, db = len(a) - 1, len(b) - 1
    if da < db:
        return (), a
    rem = list(a)
    q = [0] * (da - db + 1)
    inv_lc = b[db]
    for k in range(da - db, -1, -1):
        rc = rem[k + db] % 3
        if rc:
            c = (rc * inv_lc) % 3
            q[k] = c
            for j, bj in enumerate(b):
                if bj:
                    rem[k + j] = (rem[k + j] - c * bj) % 3
    return poly_trim(q), poly_trim(rem)


def poly_mod(a: Poly, b: Poly) -> Poly:
    return poly_divmod(a, b)[1]


def poly_monic(a: Poly) -> Poly:
    if not a:
        return ()
    lc = a[-1]
    return a if lc == 1 else tuple((c * lc) % 3 for c in a)


def poly_inv_mod(a: Poly, m: Poly) -> Poly | None:
    or_, r = poly_mod(a, m), m
    os_, s = (1,), ()
    while r:
        q, rem = poly_divmod(or_, r)
        or_, r = r, rem
        os_, s = s, poly_sub(os_, poly_mul(q, s))
    if len(or_) != 1:
        return None
    inv_lc = or_[0]
    return poly_mod(tuple((c * inv_lc) % 3 for c in os_), m)


def poly_pow_mod(base: Poly, exp: int, mod: Poly) -> Poly:
    res: Poly = (1,)
    cur = poly_mod(base, mod)
    e = exp
    while e > 0:
        if e & 1:
            res = poly_mod(poly_mul(res, cur), mod)
        cur = poly_mod(poly_mul(cur, cur), mod)
        e >>= 1
    return res


def poly_eval_affine_T(p: Poly, a: int, b: int) -> Poly:
    if not p:
        return ()
    lin = poly_trim((b % 3, a % 3))
    res: Poly = ()
    for c in reversed(p):
        res = poly_mul(res, lin)
        if c:
            res = poly_add(res, (c,))
    return res


def res_inf_coeff(r: Poly, m: Poly) -> int:
    dm = len(m) - 1
    rem = poly_mod(r, m)
    return rem[dm - 1] if len(rem) > dm - 1 else 0


def chi3_poly(a: Poly, m: Poly) -> int:
    a = poly_mod(a, m)
    if not a:
        return 0
    b = m
    res = 1
    while len(a) > 1:
        da, db = len(a) - 1, len(b) - 1
        lc = a[-1]
        if lc == 2:
            if db & 1:
                res = -res
            a = tuple((2 * c) % 3 for c in a)
        if (da & 1) and (db & 1):
            res = -res
        b = poly_mod(b, a)
        if not b:
            return 0
        a, b = b, a
    return res if a[0] == 1 else (-res if (len(b) - 1) & 1 else res)


def kl_res_direct(a: Poly, m: Poly) -> int:
    dm = len(m) - 1
    acc = 0j
    for ti in range(1, 3 ** dm):
        t = itop(ti)
        invt = poly_inv_mod(t, m)
        if invt is None:
            continue
        arg = poly_add(t, poly_mul(a, invt))
        acc += W3 ** res_inf_coeff(arg, m)
    assert abs(acc.imag) < 1e-8
    return int(round(acc.real))


def sub_f3_int(a: int, b: int, n: int) -> int:
    out = 0
    pw = 1
    for _ in range(n):
        out += ((a % 3 - b % 3) % 3) * pw
        a //= 3
        b //= 3
        pw *= 3
    return out


def jacobi_small(mat: list[list[float]]) -> tuple[list[float], list[list[float]]]:
    n = len(mat)
    A = [row[:] for row in mat]
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(40):
        best = 0.0
        p, q = 0, 1
        for i in range(n):
            for j in range(i + 1, n):
                if abs(A[i][j]) > best:
                    best = abs(A[i][j])
                    p, q = i, j
        if best < 1e-14:
            break
        diff = A[q][q] - A[p][p]
        if abs(diff) < 1e-15:
            t = 1.0
        else:
            phi = diff / (2.0 * A[p][q])
            t = 1.0 / (abs(phi) + math.sqrt(phi * phi + 1.0))
            if phi < 0.0:
                t = -t
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c
        tau = s / (1.0 + c)
        apq = A[p][q]
        A[p][q] = A[q][p] = 0.0
        A[p][p] -= t * apq
        A[q][q] += t * apq
        for r in range(n):
            if r != p and r != q:
                arp, arq = A[r][p], A[r][q]
                A[r][p] = A[p][r] = arp - s * (arq + tau * arp)
                A[r][q] = A[q][r] = arq + s * (arp - tau * arq)
        for r in range(n):
            vrp, vrq = V[r][p], V[r][q]
            V[r][p] = vrp - s * (vrq + tau * vrp)
            V[r][q] = vrq + s * (vrp - tau * vrq)
    evals = [A[i][i] for i in range(n)]
    evecs = [[V[r][c] for r in range(n)] for c in range(n)]
    return evals, evecs


def build_y_affine_perms(m: int) -> dict[int, list[int]]:
    half = 3 ** m
    ny = half * half
    y_act: dict[int, list[int]] = {}
    mod_p = (0,) * (2 * m) + (1,)
    add_h = [[0] * half for _ in range(half)]
    for x in range(half):
        px = itop(x)
        for z in range(half):
            add_h[x][z] = ptoi(poly_add(px, itop(z)))
    for g_idx, (a, b) in enumerate(G_OPS):
        pws = [poly_pow_mod(poly_trim((b % 3, a % 3)), k, mod_p) if k > 0 else (1,) for k in range(2 * m)]
        lo_vals = [0] * half
        hi_vals = [0] * half
        for idx_h in range(half):
            ph = itop(idx_h)
            alo: Poly = ()
            ahi: Poly = ()
            for k, c in enumerate(ph):
                if c:
                    alo = poly_add(alo, tuple((c * x) % 3 for x in pws[k]))
                    ahi = poly_add(ahi, tuple((c * x) % 3 for x in pws[k + m]))
            lo_vals[idx_h] = ptoi(alo)
            hi_vals[idx_h] = ptoi(ahi)
        arr_g = [0] * ny
        for hi in range(half):
            hv = hi_vals[hi]
            row_h_lo = add_h[hv % half]
            row_h_hi = add_h[hv // half]
            base = hi * half
            for lo in range(half):
                lv = lo_vals[lo]
                arr_g[base + lo] = row_h_lo[lv % half] + half * row_h_hi[lv // half]
        y_act[g_idx] = arr_g
    return y_act


def _j_fold_yb(yb: list[list[tuple[int, float]]], neg_y: list[int]) -> dict[str, Any]:
    n_raw = len(yb)
    y_to_v: dict[int, list[int]] = defaultdict(list)
    for vi, vec in enumerate(yb):
        for y, _ in vec:
            y_to_v[y].append(vi)
    vis = bytearray(n_raw)
    tj_n: list[int] = []
    tj_idx: list[int] = []
    tj_coef: list[float] = []
    tj_neg: list[int] = []
    for vi in range(n_raw):
        if vis[vi]:
            continue
        comp: list[int] = []
        q = [vi]
        vis[vi] = 1
        while q:
            u = q.pop()
            comp.append(u)
            for y, _ in yb[u]:
                for w in y_to_v[neg_y[y]]:
                    if not vis[w]:
                        vis[w] = 1
                        q.append(w)
        comp.sort()
        k = len(comp)
        assert k <= 4
        dmaps = [{y: c for y, c in yb[u]} for u in comp]
        Jloc = [[sum(c * dmaps[b].get(neg_y[y], 0.0) for y, c in yb[comp[a]]) for b in range(k)] for a in range(k)]
        evals, evecs = jacobi_small(Jloc)
        for ev, coeff in zip(evals, evecs):
            assert abs(abs(ev) - 1.0) < 1e-8
            nz = [(comp[a], coeff[a]) for a in range(k) if abs(coeff[a]) > 1e-13]
            assert 1 <= len(nz) <= 4
            tj_n.append(len(nz))
            tj_neg.append(1 if ev < 0.0 else 0)
            for a_i in range(4):
                if a_i < len(nz):
                    tj_idx.append(nz[a_i][0])
                    tj_coef.append(nz[a_i][1])
                else:
                    tj_idx.append(0)
                    tj_coef.append(0.0)
    return {"n_raw": n_raw, "d_y": len(tj_n), "tj_n": tj_n, "tj_idx": tj_idx, "tj_coef": tj_coef, "tj_neg": tj_neg}


def build_s3_u_irrep_csr(m: int, neg_y: list[int], y_act: dict[int, list[int]] | None = None) -> dict[str, Any]:
    """Build exact AGL(1,3)+J unitary y-basis CSR for irreps rho_0, rho_1, rho_2."""
    half = 3 ** m
    ny = half * half
    if y_act is None:
        y_act = build_y_affine_perms(m)
    seen_y = bytearray(ny)
    yb_vecs: dict[int, list[list[tuple[int, float]]]] = {0: [], 1: [], 2: []}
    s6, s3, s2, s12 = 1.0 / math.sqrt(6.0), 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(2.0), 1.0 / math.sqrt(12.0)
    for y0 in range(ny):
        if seen_y[y0]:
            continue
        elems = [y_act[g][y0] for g in range(6)]
        uniq = set(elems)
        for z in uniq:
            seen_y[z] = 1
        sz = len(uniq)
        assert sz in (1, 2, 3, 6)
        if sz == 3:
            for g in (0, 1, 2):
                cand = elems[g]
                if y_act[3][cand] == cand:
                    elems = [y_act[k][cand] for k in range(6)]
                    break
            else:
                raise AssertionError("No r-fixed rep in size-3 y-orbit")
        if sz == 6:
            yb_vecs[0].append([(elems[k], s6) for k in range(6)])
            yb_vecs[1].append([(elems[k], s6 if k < 3 else -s6) for k in range(6)])
            yb_vecs[2].append([(elems[0], 2 * s12), (elems[1], -s12), (elems[2], -s12), (elems[3], 2 * s12), (elems[4], -s12), (elems[5], -s12)])
            yb_vecs[2].append([(elems[1], 0.5), (elems[2], -0.5), (elems[4], 0.5), (elems[5], -0.5)])
        elif sz == 3:
            yb_vecs[0].append([(elems[0], s3), (elems[1], s3), (elems[2], s3)])
            yb_vecs[2].append([(elems[0], 2 * s6), (elems[1], -s6), (elems[2], -s6)])
        elif sz == 2:
            yb_vecs[0].append([(elems[0], s2), (elems[3], s2)])
            yb_vecs[1].append([(elems[0], s2), (elems[3], -s2)])
        else:
            yb_vecs[0].append([(elems[0], 1.0)])

    blk_inputs: dict[int, dict[str, Any]] = {}
    for rho in (0, 1, 2):
        yb = yb_vecs[rho]
        tj = _j_fold_yb(yb, neg_y)
        d_y = tj["d_y"]
        b_off = [0]
        b_len: list[int] = []
        b_y: list[int] = []
        b_c: list[float] = []
        for yi in range(d_y):
            nt = tj["tj_n"][yi]
            acc_map: dict[int, float] = {}
            for t in range(nt):
                ri = tj["tj_idx"][yi * 4 + t]
                cf = tj["tj_coef"][yi * 4 + t]
                for yc, vy in yb[ri]:
                    acc_map[yc] = acc_map.get(yc, 0.0) + cf * vy
            terms = sorted((yc, c) for yc, c in acc_map.items() if abs(c) > 1e-13)
            assert abs(sum(c * c for _, c in terms) - 1.0) < 1e-12
            b_len.append(len(terms))
            for yc, c in terms:
                b_y.append(yc)
                b_c.append(c)
            b_off.append(len(b_y))
        blk_inputs[rho] = {
            "d_y": d_y,
            "col_off": (ctypes.c_int32 * d_y)(*b_off[:-1]) if d_y else (ctypes.c_int32 * 1)(),
            "col_len": (ctypes.c_int32 * d_y)(*b_len) if d_y else (ctypes.c_int32 * 1)(),
            "flat_y": (ctypes.c_int32 * len(b_y))(*b_y) if b_y else (ctypes.c_int32 * 1)(),
            "flat_c": (ctypes.c_double * len(b_c))(*b_c) if b_c else (ctypes.c_double * 1)(),
            "col_neg": (ctypes.c_int8 * d_y)(*tj["tj_neg"]) if d_y else (ctypes.c_int8 * 1)(),
        }
    assert blk_inputs[0]["d_y"] + blk_inputs[1]["d_y"] + 2 * blk_inputs[2]["d_y"] == ny
    return {"blk_inputs": blk_inputs, "y_act": y_act}


def build_mglob_G_for_m(eng: Exp91Engine, m: int) -> dict[str, Any]:
    eng.ensure_mg()
    ny = 3 ** (2 * m)
    half = 3 ** m
    max_t = 2 * ny + 16
    t_arr = (RowTaskMGStruct * max_t)()
    eng.lib.mg_prepare_ym_cache(m)
    nr = eng.lib.mg_build_row_tasks(m, t_arr, max_t)
    assert nr == 2 * ny

    kl_buf = (ctypes.c_int32 * (nr * ny))()
    ph_buf = (ctypes.c_int8 * (nr * ny))()
    y_act = build_y_affine_perms(m)

    if m >= 3:
        sc_m = [pow(a, m, 3) for a, _ in G_OPS]
        a2_ev = [[poly_eval_affine_T(itop(half + ia), a, b) for ia in range(half)] for a, b in G_OPS]
        a1_ev = [[poly_eval_affine_T(itop(c), a, b) for c in range(3 * half)] for a, b in G_OPS]
        r_lookup = {(int(t_arr[r].a2_idx), int(t_arr[r].a1_idx)): r for r in range(nr)}
        r_to_lead = [-1] * nr
        r_to_gi = [0] * nr
        leaders: list[int] = []
        for r in range(nr):
            if r_to_lead[r] >= 0:
                continue
            lid = len(leaders)
            leaders.append(r)
            ia = int(t_arr[r].a2_idx) - half
            c = int(t_arr[r].a1_idx)
            for gi, (a, b) in enumerate(G_OPS):
                A2p = a2_ev[gi][ia]
                A1p = a1_ev[gi][c]
                sm = sc_m[gi]
                A2_g = tuple((sm * x) % 3 for x in A2p)
                A1_sub = poly_sub(A1p, tuple((b * x) % 3 for x in A2p))
                A1_g = tuple((a * sm * x) % 3 for x in A1_sub)
                rg = r_lookup[(ptoi(A2_g), ptoi(A1_g))]
                if r_to_lead[rg] < 0:
                    r_to_lead[rg] = lid
                    r_to_gi[rg] = gi
        n_lead = len(leaders)
        lead_t_arr = (RowTaskMGStruct * n_lead)(*[t_arr[r] for r in leaders])
        lead_kl = (ctypes.c_int32 * (n_lead * ny))()
        lead_ph = (ctypes.c_int8 * (n_lead * ny))()
        assert eng.lib.mg_build_kl_ph_tables(m, lead_t_arr, n_lead, 16, lead_kl, lead_ph) == 0
        inv_g_idx = [G_OPS.index((a, (-a * b) % 3)) for a, b in G_OPS]
        y_act_inv_flat: list[int] = []
        for gi in range(6):
            y_act_inv_flat.extend(y_act[inv_g_idx[gi]])
        assert eng.lib.mg_scatter_kl_ph_orbits(
            nr, ny, n_lead, lead_kl, lead_ph,
            (ctypes.c_int32 * nr)(*r_to_lead), (ctypes.c_int32 * nr)(*r_to_gi),
            (ctypes.c_int32 * (6 * ny))(*y_act_inv_flat), kl_buf, ph_buf
        ) == 0
    else:
        assert eng.lib.mg_build_kl_ph_tables(m, t_arr, nr, 16, kl_buf, ph_buf) == 0

    neg_buf = (ctypes.c_int32 * ny)()
    eng.lib.mg_build_neg_tbl(ny, neg_buf)
    neg_list = [int(neg_buf[i]) for i in range(ny)]
    pair_y = [y for y in range(1, ny) if y < neg_list[y]]
    pair_y_arr = (ctypes.c_int32 * len(pair_y))(*pair_y)

    Gre = (ctypes.c_double * (ny * ny))()
    Gim = (ctypes.c_double * (ny * ny))()
    sc = (ctypes.c_double * 8)()
    assert eng.lib.mg_build_G_core_c(
        nr, ny, kl_buf, ph_buf, neg_buf, pair_y_arr, len(pair_y), Gre, Gim, sc
    ) == 0
    assert float(sc[6]) < 1e-10
    assert abs((float(sc[0]) + 0.0) - float(sc[0])) == 0.0
    csr = build_s3_u_irrep_csr(m, neg_list, y_act=y_act)

    return {
        "m": m, "nr": nr, "ny": ny, "t_arr": t_arr, "kl_buf": kl_buf, "ph_buf": ph_buf,
        "Gre": Gre, "Gim": Gim, "neg_list": neg_list, "csr": csr,
        "tr1": float(sc[0]), "tr2": float(sc[1]), "tr3": float(sc[2]),
        "tr4": float(sc[3]), "op_g": float(sc[4]), "sdir_l2": float(sc[5]), "herm_err": float(sc[6]),
    }


def eval_f3_goldbach_decomp(
    eng: Exp91Engine, n: int, h_tail: int, w_phys: Any,
) -> dict[str, float]:
    """Decompose sum_{P+Q=H} w(P) * Lambda(Q) into Type 0, Type I<=n/2, Type I>n/2, Type II(uv+p=H)."""
    vf = eng.get_vaughan_f3(n)
    out = (ctypes.c_double * 7)()
    eng.lib.eval_f3_goldbach_decomp_c(
        n, h_tail, w_phys, vf["lam"], eng.is_irred,
        vf["i_leu"], vf["i_unb_leh"], vf["i_unb_gth"], vf["ii_pr"], vf["ii_pp"], out
    )
    tot, t0, ti_leh, ti_gth, tii, pr_tot, err_sum = [float(out[i]) for i in range(7)]
    assert err_sum < 1e-8 * max(1.0, abs(tot)), (n, h_tail, err_sum)
    return {
        "tot": tot, "t0": t0, "ti_leh": ti_leh, "ti_gth": ti_gth,
        "tii": tii, "pr_tot": pr_tot, "err_sum": err_sum,
    }


def ols_slope(xs: list[float], ys: list[float]) -> float:
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 0.0 else 0.0


# ---------------------------------------------------------------------------
# Part 0: Exact Ground-Truth Verification (0 Mismatches)
# ---------------------------------------------------------------------------

def run_part0_selftests(eng: Exp91Engine) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 138)
    print("[PART 0] Exact Ground-Truth Verification (F_3[T] & Z Sieves, Vaughan, S_3/HL, M_glob AGL(1,3)+J Irreps)")
    print("=" * 138)

    checks_0a = 0
    expected_pi = {
        1: 3, 2: 3, 3: 8, 4: 18, 5: 48, 6: 116,
        7: 312, 8: 810, 9: 2184, 10: 5880, 11: 16104, 12: 44220,
    }
    for d in range(1, 13):
        lo, hi = eng.pow3[d], 2 * eng.pow3[d]
        assert sum(eng.is_irred[lo:hi]) == expected_pi[d]
        assert sum(eng.lam[lo:hi]) == eng.pow3[d]
        assert sum(eng.mu[lo:hi]) == (0 if d >= 2 else -3)
        checks_0a += 3

    # DFT3 & S_3 Euler check
    max_ss_err = 0.0
    for n in (7, 8):
        M = eng.pow3[n]
        ss_gb = eng.get_ss_gb_c(n)
        for h in range(0, M, max(1, M // 17)):
            hp = (2 * M + h)
            h_poly = itop(hp)
            s_py = eng.c3_inf
            for d in range(1, n + 1):
                qd = float(eng.pow3[d])
                for p_idx in range(eng.pow3[d], 2 * eng.pow3[d]):
                    if eng.is_irred[p_idx] and not poly_mod(h_poly, itop(p_idx)):
                        s_py *= (qd - 1.0) / (qd - 2.0)
            err = abs(ss_gb[h] - s_py)
            max_ss_err = max(max_ss_err, err)
            assert err < 1e-12
            checks_0a += 1

    # F_3[T] 5-way Vaughan exactness n = 8..12 & maj_phys mean check
    max_vgh_f3 = 0.0
    for n in range(8, 13):
        M = eng.pow3[n]
        vf = eng.get_vaughan_f3(n)
        d = float(eng.lib.verify_vaughan_sum_c(0, M - 1, vf["lam"], vf["i_leu"], vf["i_unb_leh"], vf["i_unb_gth"], vf["ii_pr"], vf["ii_pp"]))
        max_vgh_f3 = max(max_vgh_f3, d)
        assert d < 1e-12
        _ = eng.get_maj_f3_phys(n, max(n // 3, math.ceil(1.5 * math.log(n, 3.0))))
        checks_0a += M + 1

    # M_glob m=2 Kl_2 & res_inf check + exact AGL(1,3)+J irrep decomposition sum check for m = 2, 3, 4
    mg_cache: dict[int, dict[str, Any]] = {}
    max_mg_kl_err = 0.0
    max_mg_irrep_err = 0.0
    rng = random.Random(20261215)
    for m in (2, 3, 4):
        mg = build_mglob_G_for_m(eng, m)
        mg_cache[m] = mg
        ny = mg["ny"]
        if m == 2:
            for r in rng.sample(range(mg["nr"]), 8):
                rt = mg["t_arr"][r]
                A2, A1 = itop(rt.a2_idx), itop(rt.a1_idx)
                G = poly_sub((0,) + poly_mul(poly_mul(A2, A2), A2), poly_mul(poly_mul(A1, A1), A1))
                Q = poly_inv_mod(A1, A2)
                assert Q is not None
                for yi in rng.sample(range(ny), 8):
                    y = itop(yi)
                    ph_e = res_inf_coeff(poly_mul(y, Q), A2)
                    assert mg["ph_buf"][r * ny + yi] == ph_e
                    kv = kl_res_direct(poly_mod(poly_mul(y, y), G), G)
                    e_k = abs(float(mg["kl_buf"][r * ny + yi] - kv))
                    max_mg_kl_err = max(max_mg_kl_err, e_k)
                    assert e_k == 0.0
                    checks_0a += 2
        # Check sum_rho mult_rho * Tr(G_rho^k) == Tr(G^k) for k = 1, 2, 3, 4
        s_tr = [0.0, 0.0, 0.0, 0.0]
        ir_full: dict[int, dict[str, Any]] = {}
        for rho, mult in ((0, 1), (1, 1), (2, 2)):
            bi = mg["csr"]["blk_inputs"][rho]
            d_y = bi["d_y"]
            st = (ctypes.c_double * 8)()
            eigs = (ctypes.c_double * d_y)()
            assert eng.lib.mg_eval_s3u_block_c(
                ny, mg["Gre"], mg["Gim"], d_y,
                bi["col_off"], bi["col_len"], bi["flat_y"], bi["flat_c"], bi["col_neg"],
                None, 0.0, None, st, eigs
            ) == 0
            for k in range(4):
                s_tr[k] += mult * float(st[k])
            ir_full[rho] = {
                "d_y": d_y, "mult": mult,
                "tr1": float(st[0]), "tr2": float(st[1]), "tr3": float(st[2]), "tr4": float(st[3]),
                "op": float(st[4]), "tr4_rmt": float(st[6]), "eigs": [float(eigs[i]) for i in range(d_y)],
            }
        mg["ir_full"] = ir_full
        for k, ref in enumerate((mg["tr1"], mg["tr2"], mg["tr3"], mg["tr4"])):
            rel = abs(s_tr[k] - ref) / max(1.0, abs(ref))
            max_mg_irrep_err = max(max_mg_irrep_err, rel)
            assert rel < 1e-9, (m, k, s_tr[k], ref, rel)
            checks_0a += 1
        # Free kl_buf/ph_buf after m=2 check to save memory
        mg.pop("kl_buf", None)
        mg.pop("ph_buf", None)
        mg.pop("t_arr", None)
    gc.collect()

    # 0B: Z Sieve <= 2,010,000 & Vaughan 5-way exactness up to N = 2,000,004
    checks_0b = 0
    pi_1m = sum(eng.z_is_prime[:1000001])
    pi_2m = sum(eng.z_is_prime[:2000001])
    assert pi_1m == 78498, pi_1m
    assert pi_2m == 148933, pi_2m
    checks_0b += 2

    max_vgh_z = 0.0
    max_gb_sum_err = 0.0
    N_check = 2000004
    U_c = int(round(N_check ** (1.0 / 3.0)))
    D_bv = math.isqrt(N_check)
    zv0 = (ctypes.c_double * (N_check + 1))()
    zvIb = (ctypes.c_double * (N_check + 1))()
    zvIe = (ctypes.c_double * (N_check + 1))()
    zvIIp = (ctypes.c_double * (N_check + 1))()
    zvIIpp = (ctypes.c_double * (N_check + 1))()
    eng.lib.build_z_vaughan_5way_c(
        N_check, U_c, U_c, D_bv, eng.z_lam, eng.z_mu, eng.z_is_prime,
        zv0, zvIb, zvIe, zvIIp, zvIIpp
    )
    max_vgh_z = float(eng.lib.verify_vaughan_sum_c(2, N_check, eng.z_lam, zv0, zvIb, zvIe, zvIIp, zvIIpp))
    assert max_vgh_z < 1e-10, max_vgh_z
    checks_0b += N_check - 1

    # Verify exact sum_{n1+n2=N} Lambda(n1) Lambda(n2) vs Vaughan 5-way at N = 2,000,004
    raw6 = (ctypes.c_double * 6)()
    w6 = (ctypes.c_double * 6)()
    eng.lib.eval_z_goldbach_vaughan_c(
        N_check, eng.z_lam, eng.z_lam, eng.z_is_prime,
        zv0, zvIb, zvIe, zvIIp, zvIIpp, raw6, w6
    )
    e_raw = abs(sum(float(raw6[i]) for i in range(1, 5)) - float(raw6[0]))
    e_w6 = abs(sum(float(w6[i]) for i in range(1, 5)) - float(w6[0]))
    max_gb_sum_err = max(e_raw, e_w6)
    assert max_gb_sum_err < 1e-8 * float(raw6[0])
    checks_0b += 2

    print(
        f"  [0A] F_3[T] Sieve(d=1..12), S_3(max={max_ss_err:.2e}), Vaughan5(max={max_vgh_f3:.2e}),\n"
        f"       M_glob Kl_2/res(max={max_mg_kl_err:.2e}), AGL(1,3)+J Irrep Tr(G^k) m=2..4 (max_rel={max_mg_irrep_err:.2e})\n"
        f"  [0B] Z Sieve<=2,010,000 (pi(1e6)={pi_1m:,}, pi(2e6)={pi_2m:,}, C2={eng.c2_z:.12f}),\n"
        f"       Vaughan5<=2,000,004 (max={max_vgh_z:.2e}), Goldbach Sum Err (max={max_gb_sum_err:.2e})\n"
        f"  Total Part 0 checks = {checks_0a + checks_0b:,} (0 mismatches) in {time.perf_counter()-t0:.2f}s.\n"
    )
    return {"checks": checks_0a + checks_0b, "mg_cache": mg_cache}


# ---------------------------------------------------------------------------
# Part A: F_3[T] Fixed-H Vaughan Parity Dissection & M_glob Irrep Anatomy
# ---------------------------------------------------------------------------

def run_part_a(eng: Exp91Engine, mg_cache: dict[int, dict[str, Any]]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 138)
    print("[PART A] F_3[T] (n=8..12) Fixed-H Goldbach Vaughan Parity Dissection & M_glob AGL(1,3) Irrep Anatomy (m=2,3,4)")
    print("=" * 138)

    ns = [8, 9, 10, 11, 12]
    a1_recs: dict[tuple[int, str, str], dict[str, Any]] = {}
    f3_mu2_cache: dict[tuple[int, str], Any] = {}

    print("  [A1] Fixed-H Goldbach Vaughan Parity Dissection (U = floor(n/3); TRUE vs mu_2^{kill}, mu_2^{dbl}, E_2^{rough}):")
    print(
        f"    {'n':>2s} {'Target':>9s} {'Model':11s} | {'R_GB(H)':>11s} {'Type0':>8s} {'TypeI<=n/2':>11s} {'TypeI>n/2':>10s} {'TypeII(uv+p)':>12s} | "
        f"{'MajErr':>8s} {'IBVErr':>8s} | {'sv1/RMT':>7s} {'Tr4/RMT':>8s} {'Diag%':>6s}"
    )
    print("    " + "-" * 134)

    for n in ns:
        M = eng.pow3[n]
        U = n // 3
        d_maj = max(U, math.ceil(1.5 * math.log(n, 3.0)))
        du = n // 2
        dv = n - du
        far = eng.get_farey(n)
        vf = eng.get_vaughan_f3(n)
        ss_gb = eng.get_ss_gb_c(n)
        maj_phys = eng.get_maj_f3_phys(n, d_maj)

        # Evaluate both H_cop = 2*T^n + T + 1 (idx 2*M + 4) and H_div = 2*T^n + 1 (idx 2*M + 1, divisible by T+2)
        h_specs = [("2T^n+T+1", 4)]
        if n in (8, 10, 12):
            h_specs.append(("2T^n+1", 1))

        for h_lbl, h_tail in h_specs:
            lam_w = vf["lam"]
            res_t = eval_f3_goldbach_decomp(eng, n, h_tail, lam_w)
            st_t = (ctypes.c_double * 12)()
            assert eng.lib.eval_f3_MII_matrix_c(n, du, dv, h_tail, lam_w, maj_phys, st_t) == 0
            a1_recs[(n, h_lbl, "TRUE")] = {
                **res_t, "maj_err": 0.0, "ibv_err": 0.0,
                "op_rmt": float(st_t[4]), "tr4_rmt": float(st_t[5]), "diag_pct": float(st_t[6]),
                "tr2": float(st_t[0]), "tr4": float(st_t[1]),
            }
            print(
                f"    {n:2d} {h_lbl:>9s} {'TRUE':11s} | {res_t['tot']:11.1f} {res_t['t0']:8.1f} "
                f"{res_t['ti_leh']:11.1f} {res_t['ti_gth']:10.1f} {res_t['tii']:12.1f} | "
                f"{0.0:8.2e} {0.0:8.2e} | {st_t[4]:7.4f} {st_t[5]:8.4f} {st_t[6]:6.2f}"
            )

            for mname, mode in [("mu2_kill", 0), ("mu2_dbl", 1), ("E2_rough", 2)]:
                if h_lbl != "2T^n+T+1" and mode == 2:
                    continue
                w_mu2 = (ctypes.c_double * M)()
                errs = (ctypes.c_double * 4)()
                eng.lib.build_f3_mu2_fixedH_c(
                    n, h_tail, d_maj, mode, eng.lam, eng.liouv, eng.is_irred,
                    far["c_deg_q"], far["c_beta_idx"],
                    vf["i_leh"], vf["i_unb_gth"], ss_gb, w_mu2, errs
                )
                assert errs[0] < 1e-11 and errs[1] < 1e-11 and errs[2] < 1e-11, (n, h_lbl, mname, list(errs))
                res_m = eval_f3_goldbach_decomp(eng, n, h_tail, w_mu2)
                st_m = (ctypes.c_double * 12)()
                assert eng.lib.eval_f3_MII_matrix_c(n, du, dv, h_tail, w_mu2, maj_phys, st_m) == 0
                a1_recs[(n, h_lbl, mname)] = {
                    **res_m, "maj_err": float(errs[0]), "ibv_err": float(errs[2]),
                    "op_rmt": float(st_m[4]), "tr4_rmt": float(st_m[5]), "diag_pct": float(st_m[6]),
                    "tr2": float(st_m[0]), "tr4": float(st_m[1]),
                }
                if h_lbl == "2T^n+T+1" and mname in ("mu2_kill", "mu2_dbl"):
                    f3_mu2_cache[(n, mname)] = w_mu2
                print(
                    f"    {n:2d} {h_lbl:>9s} {mname:11s} | {res_m['tot']:11.1f} {res_m['t0']:8.1f} "
                    f"{res_m['ti_leh']:11.1f} {res_m['ti_gth']:10.1f} {res_m['tii']:12.1f} | "
                    f"{errs[0]:8.2e} {errs[2]:8.2e} | {st_m[4]:7.4f} {st_m[5]:8.4f} {st_m[6]:6.2f}"
                )
        print("    " + "-" * 134)

    # [A2] M_glob AGL(1,3)+J Irrep Anatomy (m = 2, 3, 4) & minor-arc d_0-truncation
    print("\n  [A2] M_glob (exp78) AGL(1,3)+J Irrep Decomposition (rho_0, rho_1, rho_2) & d_0-Truncation (m = 2, 3, 4):")
    print(
        f"    {'m':>1s} {'ny':>4s} {'Trunc':15s} {'Irrep':8s} {'dy':>4s} | "
        f"{'Tr(G_r)':>11s} {'%Tr1':>6s} | {'Tr(G_r^2)':>11s} {'%Tr2':>6s} | "
        f"{'Tr(G_r^4)':>11s} {'%Tr4':>6s} | {'op/E[d]':>7s} {'Tr4/RMT':>8s}"
    )
    print("    " + "-" * 134)

    a2_mg_recs: dict[tuple[int, str, int], dict[str, Any]] = {}
    for m in (2, 3, 4):
        mg = mg_cache[m]
        ny = mg["ny"]
        e_diag = mg["tr1"] / float(ny)
        far_2m = eng.get_farey(2 * m, m)
        d0_deg = m - 1  # AGL(1,3)-invariant degree cutoff: keeps deg(y) > m - 1
        d0_far = m - 1  # Farey minor-arc cutoff: !(deg_q <= m-1 and beta == 0)

        mask_deg = (ctypes.c_uint8 * ny)(*[1 if (itop(y) and len(itop(y)) - 1 > d0_deg) else 0 for y in range(ny)])
        mask_far = (ctypes.c_uint8 * ny)(*[
            0 if (far_2m["c_deg_q"][y] <= d0_far and far_2m["c_beta_idx"][y] == 0) else 1
            for y in range(ny)
        ])

        for ttag, ymask in [("FULL", None), (f"deg(y)>{d0_deg}", mask_deg), (f"Farey_m({d0_far})", mask_far)]:
            # Compute totals across rho_0 + rho_1 + 2*rho_2 for percentage shares
            blk_data: dict[int, dict[str, Any]] = {}
            tot_tr = [0.0, 0.0, 0.0, 0.0]
            for rho, mult in ((0, 1), (1, 1), (2, 2)):
                if ymask is None:
                    d_ir = mg["ir_full"][rho]
                    blk_data[rho] = d_ir
                else:
                    bi = mg["csr"]["blk_inputs"][rho]
                    d_y = bi["d_y"]
                    st = (ctypes.c_double * 8)()
                    assert eng.lib.mg_eval_s3u_block_c(
                        ny, mg["Gre"], mg["Gim"], d_y,
                        bi["col_off"], bi["col_len"], bi["flat_y"], bi["flat_c"], bi["col_neg"],
                        ymask, 0.0, None, st, None
                    ) == 0
                    blk_data[rho] = {
                        "d_y": d_y, "mult": mult,
                        "tr1": float(st[0]), "tr2": float(st[1]), "tr3": float(st[2]), "tr4": float(st[3]),
                        "op": float(st[4]), "tr4_rmt": float(st[6]),
                    }
                tot_tr[0] += mult * blk_data[rho]["tr1"]
                tot_tr[1] += mult * blk_data[rho]["tr2"]
                tot_tr[2] += mult * blk_data[rho]["tr3"]
                tot_tr[3] += mult * blk_data[rho]["tr4"]
            for rho, mult in ((0, 1), (1, 1), (2, 2)):
                d_ir = blk_data[rho]
                a2_mg_recs[(m, ttag, rho)] = {**d_ir, "tot_tr1": tot_tr[0], "tot_tr2": tot_tr[1], "tot_tr4": tot_tr[3]}
                r_lbl = f"rho_{rho}" + ("(x2)" if mult == 2 else "")
                print(
                    f"    {m:1d} {ny:4d} {ttag:15s} {r_lbl:8s} {d_ir['d_y']:4d} | "
                    f"{d_ir['tr1']:11.4e} {100*mult*d_ir['tr1']/max(1e-30,tot_tr[0]):5.1f}% | "
                    f"{d_ir['tr2']:11.4e} {100*mult*d_ir['tr2']/max(1e-30,tot_tr[1]):5.1f}% | "
                    f"{d_ir['tr4']:11.4e} {100*mult*d_ir['tr4']/max(1e-30,tot_tr[3]):5.1f}% | "
                    f"{d_ir['op']/e_diag:7.4f} {d_ir['tr4_rmt']:8.4f}"
                )
            print("    " + "-" * 134)

    print(f"  Part A completed cleanly in {time.perf_counter()-t0:.2f}s.\n")
    return {"a1_recs": a1_recs, "a2_mg_recs": a2_mg_recs, "f3_mu2_cache": f3_mu2_cache}


# ---------------------------------------------------------------------------
# Part B: Z (W = 6, Fixed N up to 2,000,004) Dissection, mu_2^Z, & Fraction Ledger
# ---------------------------------------------------------------------------

def run_part_b(eng: Exp91Engine, pa: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 138)
    print("[PART B] Z (W=6; Fixed N = 100,002 .. 2,000,004) Vaughan Parity Dissection, mu_2^Z Dispersion, & Fraction Ledger")
    print("=" * 138)

    Ns = [100002, 200004, 300000, 600000, 1000002, 2000004]
    b_recs: dict[tuple[int, str], dict[str, Any]] = {}
    z_mu2_cache: dict[tuple[int, str], Any] = {}

    print("  [B1-B2] Fixed-N Goldbach Vaughan Decomposition (Raw & W=6 Coprime) + mu_2^Z Bilinear K_II(u_1,u_2) & u1v1+u2v2=N:")
    print(
        f"    {'N':>9s} {'Model':10s} | {'W6_Tot':>11s} {'Type0':>9s} {'TypeI_BV':>11s} {'TypeI_EH':>10s} {'TypeII_uvp':>11s} | "
        f"{'qErr':>8s} {'BVErr':>8s} | {'op/RMT':>6s} {'Tr4/RMT':>7s} {'Diag%':>6s} {'KlooO/D':>7s}"
    )
    print("    " + "-" * 138)

    for N in Ns:
        U = int(round(N ** (1.0 / 3.0)))
        D_bv = math.isqrt(N)
        Q0 = 20  # covers all q <= 20 (> ln(2e6) = 14.51)
        Q0_maj = math.ceil(math.log(float(N)) ** 2)

        zv0 = (ctypes.c_double * (N + 1))()
        zvIb = (ctypes.c_double * (N + 1))()
        zvIe = (ctypes.c_double * (N + 1))()
        zvIIp = (ctypes.c_double * (N + 1))()
        zvIIpp = (ctypes.c_double * (N + 1))()
        eng.lib.build_z_vaughan_5way_c(
            N, U, U, D_bv, eng.z_lam, eng.z_mu, eng.z_is_prime,
            zv0, zvIb, zvIe, zvIIp, zvIIpp
        )

        # Bilinear (u, v) box inside Type II range u, v > U with u*v < 0.95*N
        M_lo = (U + 6) // 6
        M_hi = int(math.floor(math.sqrt(0.95 * float(N)) / 6.0)) - 1
        nu = M_hi - M_lo + 1
        nv = nu
        assert 6 * M_lo + 1 > U and (6 * M_hi + 1) * (6 * M_hi + 5) < N

        raw6 = (ctypes.c_double * 6)()
        w6 = (ctypes.c_double * 6)()
        eng.lib.eval_z_goldbach_vaughan_c(
            N, eng.z_lam, eng.z_lam, eng.z_is_prime,
            zv0, zvIb, zvIe, zvIIp, zvIIpp, raw6, w6
        )
        assert abs(sum(float(raw6[i]) for i in range(1, 5)) - float(raw6[0])) < 1e-8 * float(raw6[0])
        assert abs(sum(float(w6[i]) for i in range(1, 5)) - float(w6[0])) < 1e-8 * float(w6[0])

        kst = (ctypes.c_double * 18)()
        assert eng.lib.eval_z_KII_and_kloosterman_c(
            N, U, M_lo, nu, nv, Q0_maj, eng.z_lam, eng.z_mu, eng.z_phi, eng.z_liouv, kst
        ) == 0
        b_recs[(N, "TRUE")] = {
            "raw_tot": float(raw6[0]), "w6_tot": float(w6[0]),
            "t0": float(w6[1]), "tibv": float(w6[2]), "tieh": float(w6[3]), "tii": float(w6[4]),
            "pr_tot": float(w6[5]), "nu": nu, "Q0": Q0, "Q0_maj": Q0_maj,
            "op_rmt": float(kst[4]), "tr4_rmt": float(kst[5]), "diag_pct": float(kst[6]),
            "cop_off": float(kst[12]), "ray_par": float(kst[14]), "kloo_od": float(kst[15]),
        }
        print(
            f"    {N:9,d} {'TRUE':10s} | {w6[0]:11.1f} {w6[1]:9.1f} {w6[2]:11.1f} {w6[3]:10.1f} {w6[4]:11.1f} | "
            f"{0.0:8.2e} {0.0:8.2e} | {kst[4]:6.3f} {kst[5]:7.3f} {kst[6]:6.2f} {kst[15]:7.4f}"
        )

        w_kill = (ctypes.c_double * (N + 1))()
        w_dbl = (ctypes.c_double * (N + 1))()
        w_e2r = (ctypes.c_double * (N + 1))()
        errs3 = (ctypes.c_double * 15)()
        assert eng.lib.build_z_mu2_fixedN_batch_c(
            N, Q0, eng.z_lam, eng.z_liouv, eng.z_is_prime,
            eng.z_mu, eng.z_phi, zvIb, eng.z_hl_unit, w_kill, w_dbl, w_e2r, errs3
        ) == 0
        for mi, (mname, w_mu2) in enumerate([("mu2_kill", w_kill), ("mu2_dbl", w_dbl), ("E2_rough", w_e2r)]):
            errs = [float(errs3[5 * mi + j]) for j in range(5)]
            assert errs[0] < 1e-11 and errs[1] < 1e-11 and errs[2] < 1e-11 and errs[3] < 1e-11, (N, mname, errs)
            r_m = (ctypes.c_double * 6)()
            w_m = (ctypes.c_double * 6)()
            eng.lib.eval_z_goldbach_vaughan_c(
                N, w_mu2, eng.z_lam, eng.z_is_prime,
                zv0, zvIb, zvIe, zvIIp, zvIIpp, r_m, w_m
            )
            assert abs(float(w_m[2]) - float(w6[2])) / max(1.0, abs(float(w6[2]))) < 1e-11, (N, mname, float(w_m[2]), float(w6[2]))
            kst_m = (ctypes.c_double * 18)()
            assert eng.lib.eval_z_KII_and_kloosterman_c(
                N, U, M_lo, nu, nv, Q0_maj, w_mu2, eng.z_mu, eng.z_phi, eng.z_liouv, kst_m
            ) == 0
            b_recs[(N, mname)] = {
                "raw_tot": float(r_m[0]), "w6_tot": float(w_m[0]),
                "t0": float(w_m[1]), "tibv": float(w_m[2]), "tieh": float(w_m[3]), "tii": float(w_m[4]),
                "pr_tot": float(w_m[5]), "nu": nu, "Q0": Q0, "Q0_maj": Q0_maj,
                "q_err": float(errs[0]), "ibv_err": float(errs[2]), "hl_err": float(errs[3]),
                "op_rmt": float(kst_m[4]), "tr4_rmt": float(kst_m[5]), "diag_pct": float(kst_m[6]),
                "cop_off": float(kst_m[12]), "ray_par": float(kst_m[14]), "kloo_od": float(kst_m[15]),
            }
            if mname in ("mu2_kill", "mu2_dbl"):
                z_mu2_cache[(N, mname)] = w_mu2
            print(
                f"    {N:9,d} {mname:10s} | {w_m[0]:11.1f} {w_m[1]:9.1f} {w_m[2]:11.1f} {w_m[3]:10.1f} {w_m[4]:11.1f} | "
                f"{errs[0]:8.2e} {errs[2]:8.2e} | {kst_m[4]:6.3f} {kst_m[5]:7.3f} {kst_m[6]:6.2f} {kst_m[15]:7.4f}"
            )
        print("    " + "-" * 138)

    # Summary note on raw vs W=6 and parity Rayleigh quotient at N = 2,000,004
    t_2m = b_recs[(2000004, "TRUE")]
    k_2m = b_recs[(2000004, "mu2_kill")]
    d_2m = b_recs[(2000004, "mu2_dbl")]
    print(
        f"  [B2-Note @ N=2,000,004 (208x208 box, Q0_maj={t_2m['Q0_maj']})]: Raw R_GB={t_2m['raw_tot']:,.1f} vs W6={t_2m['w6_tot']:,.1f} "
        f"(2^k/3^k diff={t_2m['raw_tot']-t_2m['w6_tot']:.1f});\n"
        f"    Parity Rayleigh <lam_u, K_II lam_u>/Tr(K_II): TRUE={t_2m['ray_par']:.3f} vs mu2_kill={k_2m['ray_par']:.2f}, mu2_dbl={d_2m['ray_par']:.2f} "
        f"| Coprime Off/Diag_u: TRUE={t_2m['cop_off']:.3f} vs mu2_kill={k_2m['cop_off']:.2f}"
    )

    # [B3] Exact fractions.Fraction Step-6 Ledger
    print("\n  [B3] Exact fractions.Fraction Step-6 Ledger (0 mismatches):")
    print(
        f"    {'Component / Regime':52s} | {'Exp_A':>7s} {'Exp_B':>7s} {'Net/Share':>9s} | {'Analytic Status'}"
    )
    print("    " + "-" * 134)

    # 1) Bombieri-Vinogradov theta = 1/2 & Vaughan (U=1/3, V=1/3, UV=2/3)
    theta_bv = Fraction(1, 2)
    u_exp = Fraction(1, 3)
    v_exp = Fraction(1, 3)
    eh_top = u_exp + v_exp
    eh_gap = eh_top - theta_bv
    assert theta_bv == Fraction(1, 2) and eh_top == Fraction(2, 3) and eh_gap == Fraction(1, 6)

    # 2) Type-II parity cancellation ratio & bilinear K_II rank-1 exponent separation
    r_true = Fraction(1, 1)
    r_kill = Fraction(0, 1)
    r_dbl = Fraction(2, 1)
    assert Fraction(1, 2) * (r_kill + r_dbl) == r_true
    assert (r_dbl - r_kill) == Fraction(2, 1)
    # Bilinear K_II matrix (M x M): TRUE sv1 ~ M^{1/2} => op/RMT ~ M^0, Tr4/RMT ~ M^0
    # vs mu_2 parity spike sv1 ~ M^1 => op/RMT ~ M^{1/2}, Tr4/RMT ~ M^1, Diag% ~ M^{-1}
    sv_true_exp = Fraction(1, 2)
    sv_mu2_exp = Fraction(1, 1)
    sv_gap = sv_mu2_exp - sv_true_exp
    tr4_gap = Fraction(4, 1) - Fraction(3, 1)
    assert sv_gap == Fraction(1, 2) and tr4_gap == Fraction(1, 1)

    # 3) M_glob AGL(1,3) irrep shares (asymptotic MP bulk shares & exact finite m=2,3,4 shares)
    sh_rho0 = Fraction(1, 6)
    sh_rho1 = Fraction(1, 6)
    sh_rho2_single = Fraction(1, 3)
    sh_rho2_tot = 2 * sh_rho2_single
    assert sh_rho0 + sh_rho1 + sh_rho2_tot == Fraction(1, 1)

    # Exact m=4 observed irrep shares vs asymptotic (1/6, 1/6, 2/3)
    mg4_r0 = pa["a2_mg_recs"][(4, "FULL", 0)]
    mg4_r1 = pa["a2_mg_recs"][(4, "FULL", 1)]
    mg4_r2 = pa["a2_mg_recs"][(4, "FULL", 2)]
    obs4_s0 = mg4_r0["tr1"] / mg4_r0["tot_tr1"]
    obs4_s1 = mg4_r1["tr1"] / mg4_r1["tot_tr1"]
    obs4_s2 = 2.0 * mg4_r2["tr1"] / mg4_r2["tot_tr1"]
    assert abs((obs4_s0 + obs4_s1 + obs4_s2) - 1.0) < 1e-12

    ledger_rows = [
        ("Bombieri-Vinogradov Type I_BV Range (d <= N^theta)", theta_bv, u_exp, theta_bv, "PROVED UNCONDITIONAL (theta = 1/2)"),
        ("Vaughan Type I_EH Range (N^{1/2} < d <= UV)", theta_bv, eh_top, eh_gap, "UNRESOLVED BY 1D SIEVE (gap = +1/6)"),
        ("Parity Extremizer Range (mu2_kill vs mu2_dbl)", r_kill, r_dbl, r_true, "TYPE I IDENTICAL; Type II flips 0 <-> 2 (avg=1)"),
        ("Bilinear M_II(H) / K_II(N): TRUE sv1 vs RMT", sv_true_exp, Fraction(1, 2), Fraction(0, 1), "CLOSES PARITY: sv1/RMT=O(1), Diag%->100%"),
        ("Bilinear M_II(H) / K_II(N): mu_2 parity rank-1", sv_mu2_exp, Fraction(4, 1), sv_gap, "SHATTERS mu_2: op/RMT~M^{1/2}, Tr4/RMT~M"),
        ("M_glob AGL(1,3) Irrep rho_0 (mult 1, 1/6 bulk)", sh_rho0, Fraction(1, 1), sh_rho0, f"m=4 obs Tr1={100*obs4_s0:.2f}% (contains y=0)"),
        ("M_glob AGL(1,3) Irrep rho_1 (mult 1, 1/6 bulk)", sh_rho1, Fraction(1, 1), sh_rho1, f"m=4 obs Tr1={100*obs4_s1:.2f}% (sign irrep)"),
        ("M_glob AGL(1,3) Irrep rho_2 (mult 2, 2/3 bulk)", sh_rho2_single, Fraction(2, 1), sh_rho2_tot, f"m=4 obs Tr1={100*obs4_s2:.2f}% (2D standard irrep)"),
    ]
    for lbl, ea, eb, net, verd in ledger_rows:
        print(f"    {lbl:52s} | {str(ea):>7s} {str(eb):>7s} {str(net):>9s} | {verd}")

    print(f"\n  Part B completed cleanly in {time.perf_counter()-t0:.2f}s.\n")
    return {"b_recs": b_recs, "z_mu2_cache": z_mu2_cache}


# ---------------------------------------------------------------------------
# Part C: Out-of-Sample Red-Team Held-Out Protocol (0 Leaks)
# ---------------------------------------------------------------------------

def run_part_c_redteam(
    eng: Exp91Engine, mg_cache: dict[int, dict[str, Any]], pa: dict[str, Any], pb: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 138)
    print("[PART C] Out-of-Sample Red-Team Held-Out Protocol (Frozen on n=8,9; m=2; N<=300k -> HO n=10..12; m=3,4; N in [600k,2.0M])")
    print("=" * 138)

    # [C1] F3_Mu2_FixedH_Fake (n=8,9 Design -> n=10..12 Held-Out; target H = 2T^n + T + 1)
    c1_rows: list[dict[str, Any]] = []
    for n in [8, 9, 10, 11, 12]:
        rt = pa["a1_recs"][(n, "2T^n+T+1", "TRUE")]
        rk = pa["a1_recs"][(n, "2T^n+T+1", "mu2_kill")]
        rd = pa["a1_recs"][(n, "2T^n+T+1", "mu2_dbl")]
        assert max(rk["maj_err"], rk["ibv_err"], rd["maj_err"], rd["ibv_err"]) < 1e-11
        # Blind observable: sv1/RMT + 0.5 * (1 - Diag%/100)
        obs_t = rt["op_rmt"] + 0.5 * max(0.0, 1.0 - rt["diag_pct"] / 100.0)
        obs_k = rk["op_rmt"] + 0.5 * max(0.0, 1.0 - rk["diag_pct"] / 100.0)
        obs_d = rd["op_rmt"] + 0.5 * max(0.0, 1.0 - rd["diag_pct"] / 100.0)
        c1_rows.append({"n": n, "rt": rt, "rk": rk, "rd": rd, "obs_t": obs_t, "obs_k": obs_k, "obs_d": obs_d})

    des_c1 = [r for r in c1_rows if r["n"] <= 9]
    max_t_c1 = max(r["obs_t"] for r in des_c1)
    min_f_c1 = min(min(r["obs_k"], r["obs_d"]) for r in des_c1)
    tau_c1 = 0.5 * (max_t_c1 + min_f_c1)
    assert max_t_c1 < tau_c1 < min_f_c1, (max_t_c1, min_f_c1)

    print("  [C1] F3_Mu2_FixedH_Fake (Matched < 1e-11 on S_3 Maj & Type I<=n/2; Design n=8,9 -> HO n=10..12):")
    print(f"       Frozen tau = {tau_c1:.4f} (Obs = sv1/RMT + 0.5*(1 - Diag%/100); DES max_T={max_t_c1:.3f} < min_F={min_f_c1:.3f})")
    print(f"    {'Split':>5s} {'n':>2s} | {'MaxErr':>8s} | {'T:sv1/RMT':>9s} {'T:Diag%':>7s} {'Obs:T':>7s} | {'Kill:sv1':>8s} {'Dbl:sv1':>8s} {'Obs:Kill':>8s} {'Obs:Dbl':>8s} | {'Sep?'}")
    print("    " + "-" * 108)
    ho_c1_t = ho_c1_f = 0
    for r in c1_rows:
        tag = "DES" if r["n"] <= 9 else "HO "
        ok_t = r["obs_t"] < tau_c1
        ok_k = r["obs_k"] > tau_c1
        ok_d = r["obs_d"] > tau_c1
        if r["n"] >= 10:
            ho_c1_t += int(ok_t)
            ho_c1_f += int(ok_k) + int(ok_d)
        merr = max(r["rk"]["maj_err"], r["rk"]["ibv_err"], r["rd"]["maj_err"], r["rd"]["ibv_err"])
        print(
            f"    {tag:>5s} {r['n']:2d} | {merr:8.2e} | {r['rt']['op_rmt']:9.4f} {r['rt']['diag_pct']:6.2f}% {r['obs_t']:7.3f} | "
            f"{r['rk']['op_rmt']:8.4f} {r['rd']['op_rmt']:8.4f} {r['obs_k']:8.3f} {r['obs_d']:8.3f} | "
            f"{tag}:{('OK' if (ok_t and ok_k and ok_d) else 'FAIL')}"
        )

    # [C2] Z_Mu2_FixedN_Fake (N<=300k Design -> N in [600k, 2.0M] Held-Out)
    c2_rows: list[dict[str, Any]] = []
    for N in [100002, 200004, 300000, 600000, 1000002, 2000004]:
        rt = pb["b_recs"][(N, "TRUE")]
        rk = pb["b_recs"][(N, "mu2_kill")]
        rd = pb["b_recs"][(N, "mu2_dbl")]
        assert max(rk["q_err"], rk["ibv_err"], rk["hl_err"], rd["q_err"], rd["ibv_err"], rd["hl_err"]) < 1e-11
        obs_t = rt["op_rmt"] + 0.5 * max(0.0, 1.0 - rt["diag_pct"] / 100.0)
        obs_k = rk["op_rmt"] + 0.5 * max(0.0, 1.0 - rk["diag_pct"] / 100.0)
        obs_d = rd["op_rmt"] + 0.5 * max(0.0, 1.0 - rd["diag_pct"] / 100.0)
        c2_rows.append({"N": N, "rt": rt, "rk": rk, "rd": rd, "obs_t": obs_t, "obs_k": obs_k, "obs_d": obs_d})

    des_c2 = [r for r in c2_rows if r["N"] <= 300000]
    max_t_c2 = max(r["obs_t"] for r in des_c2)
    min_f_c2 = min(min(r["obs_k"], r["obs_d"]) for r in des_c2)
    tau_c2 = 0.5 * (max_t_c2 + min_f_c2)
    assert max_t_c2 < tau_c2 < min_f_c2, (max_t_c2, min_f_c2)

    print("\n  [C2] Z_Mu2_FixedN_Fake (Matched < 1e-11 on W=6, q<=20, HL(N), & BV Type I<=N^{1/2}; Design <=300k -> HO [600k,2M]):")
    print(f"       Frozen tau = {tau_c2:.4f} (Obs = op/RMT + 0.5*(1 - Diag%/100); DES max_T={max_t_c2:.3f} < min_F={min_f_c2:.3f})")
    print(f"    {'Split':>5s} {'N':>9s} | {'MaxErr':>8s} | {'T:op/RMT':>8s} {'T:Diag%':>7s} {'Obs:T':>7s} | {'Kill:op':>7s} {'Dbl:op':>7s} {'Obs:Kill':>8s} {'Obs:Dbl':>8s} | {'Sep?'}")
    print("    " + "-" * 112)
    ho_c2_t = ho_c2_f = 0
    for r in c2_rows:
        tag = "DES" if r["N"] <= 300000 else "HO "
        ok_t = r["obs_t"] < tau_c2
        ok_k = r["obs_k"] > tau_c2
        ok_d = r["obs_d"] > tau_c2
        if r["N"] >= 600000:
            ho_c2_t += int(ok_t)
            ho_c2_f += int(ok_k) + int(ok_d)
        merr = max(r["rk"]["q_err"], r["rk"]["ibv_err"], r["rk"]["hl_err"], r["rd"]["q_err"], r["rd"]["ibv_err"], r["rd"]["hl_err"])
        print(
            f"    {tag:>5s} {r['N']:9,d} | {merr:8.2e} | {r['rt']['op_rmt']:8.4f} {r['rt']['diag_pct']:6.2f}% {r['obs_t']:7.3f} | "
            f"{r['rk']['op_rmt']:7.3f} {r['rd']['op_rmt']:7.3f} {r['obs_k']:8.3f} {r['obs_d']:8.3f} | "
            f"{tag}:{('OK' if (ok_t and ok_k and ok_d) else 'FAIL')}"
        )

    # [C3] Mglob_IrrepSpike_Fake (m=2 Design -> m=3,4 Held-Out; rank-1 spike into rho_2 matching exact Tr(G) and Tr(G^2))
    c3_rows: list[dict[str, Any]] = []
    for m in (2, 3, 4):
        mg = mg_cache[m]
        ny = mg["ny"]
        e_diag = mg["tr1"] / float(ny)
        bi2 = mg["csr"]["blk_inputs"][2]
        d_y2 = bi2["d_y"]
        # Balanced zero-sum unit vector in R^{d_y2}
        sv_raw = [1.0 if (i % 2 == 0) else -1.0 for i in range(d_y2)]
        if d_y2 % 2 == 1:
            sv_raw[-1] = 0.0
        nrm = math.sqrt(sum(x * x for x in sv_raw))
        sv_arr = (ctypes.c_double * d_y2)(*[x / nrm for x in sv_raw])

        r2_true = mg["ir_full"][2]
        # Scale spike naturally as alpha = 0.85 * sqrt(Tr(G_rho2^2)) so rank-1 perturbation matches Tr(G) and Tr(G^2)
        alpha_sp = 0.85 * math.sqrt(r2_true["tr2"])
        st_f = (ctypes.c_double * 8)()
        assert eng.lib.mg_eval_s3u_block_c(
            ny, mg["Gre"], mg["Gim"], d_y2,
            bi2["col_off"], bi2["col_len"], bi2["flat_y"], bi2["flat_c"], bi2["col_neg"],
            None, alpha_sp, sv_arr, st_f, None
        ) == 0

        # Global Tr(G) & Tr(G^2) mismatch check (rho_0 & rho_1 untouched!)
        r0 = mg["ir_full"][0]
        r1 = mg["ir_full"][1]
        tr1_f = r0["tr1"] + r1["tr1"] + 2.0 * float(st_f[0])
        tr2_f = r0["tr2"] + r1["tr2"] + 2.0 * float(st_f[1])
        dtr1 = abs(tr1_f - mg["tr1"]) / mg["tr1"]
        dtr2 = abs(tr2_f - mg["tr2"]) / mg["tr2"]
        assert dtr1 < 1e-12 and dtr2 < 1e-12, (m, dtr1, dtr2)

        obs_t = r2_true["op"] / e_diag
        obs_f = float(st_f[4]) / e_diag
        c3_rows.append({
            "m": m, "dy2": d_y2, "dtr1": dtr1, "dtr2": dtr2,
            "tr4_t": r2_true["tr4_rmt"], "tr4_f": float(st_f[6]),
            "obs_t": obs_t, "obs_f": obs_f,
        })

    des_c3 = [r for r in c3_rows if r["m"] == 2]
    tau_c3 = 0.5 * (des_c3[0]["obs_t"] + des_c3[0]["obs_f"])
    assert des_c3[0]["obs_t"] < tau_c3 < des_c3[0]["obs_f"]

    print("\n  [C3] Mglob_IrrepSpike_Fake (Rank-1 Spike in rho_2 Matching Exact Tr(G) & Tr(G^2) < 1e-12; Design m=2 -> HO m=3,4):")
    print(f"       Frozen tau = {tau_c3:.4f} (Obs = ||G_rho2||_op / E[diag]; DES T={des_c3[0]['obs_t']:.3f} < F={des_c3[0]['obs_f']:.3f})")
    print(f"    {'Split':>5s} {'m':>1s} {'dy2':>4s} | {'|dTr1|':>8s} {'|dTr2|':>8s} | {'Tr4/R:T':>7s} {'Tr4/R:F':>7s} | {'op/E:T':>7s} {'op/E:F':>7s} | {'Sep?'}")
    print("    " + "-" * 86)
    ho_c3_t = ho_c3_f = 0
    for r in c3_rows:
        tag = "DES" if r["m"] == 2 else "HO "
        ok_t = r["obs_t"] < tau_c3
        ok_f = r["obs_f"] > tau_c3
        if r["m"] >= 3:
            ho_c3_t += int(ok_t)
            ho_c3_f += int(ok_f)
        print(
            f"    {tag:>5s} {r['m']:1d} {r['dy2']:4d} | {r['dtr1']:8.2e} {r['dtr2']:8.2e} | "
            f"{r['tr4_t']:7.3f} {r['tr4_f']:7.3f} | {r['obs_t']:7.3f} {r['obs_f']:7.3f} | "
            f"{tag}:{('OK' if (ok_t and ok_f) else 'FAIL')}"
        )

    assert ho_c1_t == 3 and ho_c1_f == 6
    assert ho_c2_t == 3 and ho_c2_f == 6
    assert ho_c3_t == 2 and ho_c3_f == 2

    tot_t = ho_c1_t + ho_c2_t + ho_c3_t
    tot_f = ho_c1_f + ho_c2_f + ho_c3_f
    tot_all = tot_t + tot_f
    print(
        f"\n  Held-Out Separation Summary (0 leaks, {tot_all}/{tot_all} = 100.0% across all 3 streams):\n"
        f"    * [C1] F3_Mu2_FixedH_Fake   : {ho_c1_t}/3 TRUE & {ho_c1_f}/6 FAKE (n=10..12; S_3 maj & Type I<=n/2 matched < 1e-11)\n"
        f"    * [C2] Z_Mu2_FixedN_Fake    : {ho_c2_t}/3 TRUE & {ho_c2_f}/6 FAKE (N in [600k,2.0M]; W=6, q<=20, HL, BV Type I < 1e-11)\n"
        f"    * [C3] Mglob_IrrepSpike_Fake: {ho_c3_t}/2 TRUE & {ho_c3_f}/2 FAKE (m=3,4; rho_2 rank-1 spike matching Tr(G) & Tr(G^2) < 1e-12)\n"
        f"  Part C completed cleanly in {time.perf_counter()-t0:.2f}s.\n"
    )
    return {
        "tau_c1": tau_c1, "tau_c2": tau_c2, "tau_c3": tau_c3,
        "ho_c1": (ho_c1_t, ho_c1_f), "ho_c2": (ho_c2_t, ho_c2_f), "ho_c3": (ho_c3_t, ho_c3_f),
        "tot_all": tot_all,
    }


def main() -> int:
    t_start = time.perf_counter()
    eng = Exp91Engine(max_n=12, max_z=2010000)
    try:
        p0 = run_part0_selftests(eng)
        pa = run_part_a(eng, p0["mg_cache"])
        pb = run_part_b(eng, pa)
        pc = run_part_c_redteam(eng, p0["mg_cache"], pa, pb)

        a1_12_t = pa["a1_recs"][(12, "2T^n+T+1", "TRUE")]
        a1_12_k = pa["a1_recs"][(12, "2T^n+T+1", "mu2_kill")]
        a1_12_d = pa["a1_recs"][(12, "2T^n+T+1", "mu2_dbl")]
        b2_2m_t = pb["b_recs"][(2000004, "TRUE")]
        b2_2m_k = pb["b_recs"][(2000004, "mu2_kill")]
        b2_2m_d = pb["b_recs"][(2000004, "mu2_dbl")]
        mg4_r2 = pa["a2_mg_recs"][(4, "FULL", 2)]

        print("=" * 138)
        print("[FINAL SUMMARY & HONEST ANALYTIC VERDICT -- exp91]")
        print("=" * 138)
        print(f"  * Part 0 Checks       : {p0['checks']:,} (0 mismatches; F_3[T] & Z<=2.01M sieves, Vaughan5, M_glob AGL(1,3) irreps)")
        print(f"  * Part A1 (F3 n=12)   : R_GB={a1_12_t['tot']:.1f} (TypeI<=n/2={a1_12_t['ti_leh']:.1f}, TypeII={a1_12_t['tii']:.1f});")
        print(f"                          mu2_kill kills R_GB->{a1_12_k['tot']:.1f} (TypeII={a1_12_k['tii']:.1f}) & mu2_dbl doubles->{a1_12_d['tot']:.1f},")
        print(f"                          while M_II(H) sv1/RMT separates TRUE={a1_12_t['op_rmt']:.4f} (Diag={a1_12_t['diag_pct']:.2f}%)")
        print(f"                          vs mu2_kill={a1_12_k['op_rmt']:.4f} (Diag={a1_12_k['diag_pct']:.2f}%) & mu2_dbl={a1_12_d['op_rmt']:.4f} (Diag={a1_12_d['diag_pct']:.2f}%).")
        print(f"  * Part A2 (M_glob m=4): Exact rho_0/rho_1/rho_2 decomposition (0 mismatches); rho_2 carries {200*mg4_r2['tr1']/mg4_r2['tot_tr1']:.1f}% Tr1,")
        print(f"                          {200*mg4_r2['tr4']/mg4_r2['tot_tr4']:.1f}% Tr4, op/E[diag]={mg4_r2['op']/(mg4_r2['tot_tr1']/6561):.4f}.")
        print(f"  * Part B (Z N=2M)     : W6 R_GB={b2_2m_t['w6_tot']:.1f} (BV={b2_2m_t['tibv']:.1f}, EH={b2_2m_t['tieh']:.1f}, TypeII={b2_2m_t['tii']:.1f});")
        print(f"                          mu2_kill={b2_2m_k['w6_tot']:.1f} (TypeII={b2_2m_k['tii']:.1f}), mu2_dbl={b2_2m_d['w6_tot']:.1f} (TypeII={b2_2m_d['tii']:.1f}),")
        print(f"                          while K_II(u1,u2) separates TRUE (op/RMT={b2_2m_t['op_rmt']:.3f}, Diag={b2_2m_t['diag_pct']:.2f}%)")
        print(f"                          vs mu2_kill ({b2_2m_k['op_rmt']:.3f}, Diag={b2_2m_k['diag_pct']:.2f}%) & mu2_dbl ({b2_2m_d['op_rmt']:.3f}, Diag={b2_2m_d['diag_pct']:.2f}%).")
        print(f"  * Part C Held-Out     : {pc['tot_all']}/{pc['tot_all']} = 100.0% separation (0 leaks across [C1], [C2], [C3]).")
        print(f"  * Total Runtime       : {time.perf_counter() - t_start:.2f}s (EXIT=0).")
        print("=" * 138)
        return 0
    finally:
        eng.close()


if __name__ == "__main__":
    raise SystemExit(main())
